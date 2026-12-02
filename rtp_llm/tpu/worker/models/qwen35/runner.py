# -*- coding: utf-8 -*-
"""Qwen3.5 runner, PD KV wire mixin, MTP mixin, and step dispatch."""
from __future__ import annotations
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from rtp_llm.tpu import mamba_budget
from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY, INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_CU_SEQLENS, INPUT_LAST_TOKEN_ONLY, INPUT_MODE, INPUT_Q_LENS, INPUT_SEQ_LENS, INPUT_TOKEN_IDS,
    MODE_DECODE, MODE_PREFILL,
)
from rtp_llm.tpu.worker.modules.base import multimodal as mod_mm
from rtp_llm.tpu.worker.modules.speculative import mtp as mod_mtp
from rtp_llm.tpu.worker.runtime import (
    async_chain as rt_async, batch_meta as rt_meta, bf16_wire as rt_bf16,
    kv_pools as rt_kv, pd_wire as rt_pd, runner_base as rt_rb,
)
from rtp_llm.tpu.worker.runtime.spmd_runner import TpuSpmdRunner
from rtp_llm.tpu.worker.weights import spec_bind as w_sb
from rtp_llm.tpu.worker.models.qwen35.batching import (
    RequestOwnerMap, SpmdForwardOutput, decode_jit_enabled, resolve_decode_buckets,
)
from rtp_llm.tpu.worker.models.qwen35.config import (
    DEFAULT_DECODE_BUCKETS, DEFAULT_KV_PAGE_TOKENS, LAYER_FULL, TAG_DRAFT_KV, TAG_FULL_ATTN_KV, TAG_GDN_STATE,
    Qwen35Config, Qwen35ConfigError, check_qwen35_tp_alignment, gmm_rhs_pre_enabled, resolve_pp_stage,
    resolve_runner_mode,
)
from rtp_llm.tpu.worker.models.qwen35.exec_decode import Qwen35SpmdExecutor
from rtp_llm.tpu.worker.models.qwen35.pools import SpmdKvPool, build_spmd_kv_pool
from rtp_llm.tpu.worker.models.qwen35.weights import SpmdDraftKvPool, load_spmd_stage_weights
from rtp_llm.tpu.worker.models.qwen35.state_mtp import (
    GdnRequestStateCycle, Q35SpmdMtpProposer, _clone_arr, _save_completed_page_ckpts,
    has_block_boundary_crossing, invalidate_overwritten_blocks, load_spmd_mtp_proposer,
    plan_sequence_chunks, request_row_keys,
)

PENDING: Tuple[Any, ...] = ()
FACES: Tuple[Dict[str, str], ...] = tuple(
    {"face": n, "status": "live"}
    for n in ("spmd_executor", "gdn_request_isolation", "full_attn_kv_wire", "linear_kv_wire", "mtp_spmd_proposer")
)


def parse_qwen35_wire_tag(tag: Optional[str]) -> Tuple[str, int, int, int]:
    t = str(tag or "full").strip()
    norm = {
        "full": "full", "full_attn": "full", "full_attn_kv": "full",
        "linear": "linear", "gdn": "linear", "gdn_state": "linear",
        "draft": TAG_DRAFT_KV, "draft_kv": TAG_DRAFT_KV,
    }.get(t.split("@", 1)[0].lower())
    if norm is None:
        raise NotImplementedError(f"unknown Qwen3.5 wire tag {tag!r}")
    return (norm, *rt_pd.parse_wire_tag_modifiers([m for m in t.split("@")[1:] if m], t, "qwen35"))


class _KvWireView:
    def __init__(self, pool: SpmdKvPool, owner_map: RequestOwnerMap, blocks: Sequence[int] = ()) -> None:
        from jax.sharding import NamedSharding, PartitionSpec as P
        self._p, self._om = pool, owner_map
        self._fb = next(
            (r for b in blocks if (r := owner_map.rank_of_block(int(b))) is not None),
            (int(blocks[0]) % pool.kv_shards if blocks and pool.kv_shards > 1 else 0),
        )
        self.mesh, self.num_pages, self.num_layers = pool.decode_mesh, pool.num_blocks, len(pool.layer_indices)
        _, ps, hg, pk, da = pool.local_shape
        self.num_kv_heads, self.head_dim = pool.num_kv_heads, da
        dp_a = "dp" if (pool.kv_shards > 1 and "dp" in self.mesh.axis_names) else None
        tp_a = "tp" if (pool.tp_size > 1 and "tp" in self.mesh.axis_names) else None
        self.sharding = NamedSharding(self.mesh, P(dp_a, None, None, tp_a, None))
        self._bshp = (ps, hg * (pool.tp_size if tp_a else 1), pk, da)
        self._layers = [pool._layers[i].reshape(pool.kv_shards, pool.pages_per_rank, ps, -1, da) for i in range(self.num_layers)]

    def block_shape(self) -> Tuple[int, ...]:
        return self._bshp

    @property
    def layers(self) -> List[Any]:
        return self._layers

    def block_loc(self, b: int, allocate: bool = False) -> Tuple[int, int]:
        if self._p.kv_shards <= 1:
            return (0, int(b))
        for r in range(self._p.kv_shards):
            if int(b) in self._om._h2l[r]:
                return (r, self._om._h2l[r][int(b)])
        return (self._fb, self._om.local_page(self._fb, int(b)) if allocate else int(b) % self._p.pages_per_rank)

    def replace_layer(self, lyr: int, arr: Any) -> None:
        self._layers[int(lyr)] = arr
        self._p.replace_layer(int(lyr), arr.reshape(self._p._layers[int(lyr)].shape))


class Qwen35PdKvWireMixin(rt_pd.PdKvWireMixinBase):
    _default_kv_tag = "full"
    kv_copy_skip_reason = "requires GDN state sync alongside full-attn KV pages"

    def _req_kv_pool(self) -> SpmdKvPool:
        if self._executor is None or self.kv is None:
            raise NotImplementedError("FullAttnKvCache is not initialized; call init() first")
        return self.kv

    def _linear_geom(self) -> Tuple[Qwen35Config, Tuple[int, ...], str, str]:
        if self.qwen35_config is None:
            raise NotImplementedError("Qwen35Runner is not initialized; call init() first")
        cfg = self.qwen35_config
        lays = tuple(self._executor.stage_gdn_layers) if self._executor is not None else tuple(cfg.gdn_layers)
        sdt = str(self.config.get("ssm_state_dtype") or cfg.mamba_ssm_dtype or "float32")
        cdt = str(self.config.get("conv_state_dtype") or ("bfloat16" if str(cfg.dtype).lower() in ("bfloat16", "bf16", "float16", "fp16") else "float32"))
        return cfg, lays, sdt, cdt

    def _req_draft_pool(self) -> SpmdDraftKvPool:
        if self._mtp_proposer is None:
            raise NotImplementedError("Qwen35 MTP draft KV pool is not initialized")
        return self._mtp_proposer.pool

    def _kv_wire_layers(self, tag: Optional[str]) -> Dict[int, Any]:
        base, _, _, _ = parse_qwen35_wire_tag(tag)
        if base == TAG_DRAFT_KV:
            return {0: self._req_draft_pool().kv_pages}
        if base == "linear":
            _, lays, _, _ = self._linear_geom()
            cyc = self._gdn_cycle
            return {
                int(l): rt_pd.LayerReadyGroup(
                    [a for st in (cyc._states.values() if cyc is not None else ()) for a in (st.recurrent[li], st.conv[li]) if a is not None and rt_pd.is_jax_array(a)]
                )
                for li, l in enumerate(lays)
            }
        pool = self._req_kv_pool()
        return {int(l): pool._layers[i] for i, l in enumerate(pool.layer_indices)}

    def _kv_wire_read(self, blocks: Sequence[int], layers: Optional[Sequence[int]], tag: Optional[str]) -> bytes:
        base, tpr, tps, sb = parse_qwen35_wire_tag(tag)
        if sb != 0:
            raise NotImplementedError(f"qwen35 {base} pool has no scale plane")
        if base == TAG_DRAFT_KV:
            pool = self._req_draft_pool()
            rt_pd.validate_layer_indices(layers, (0,), base)
            return rt_pd.read_rpa_array_tp_shard(pool.kv_pages, blocks, self.qwen35_config.num_key_value_heads, tpr, tps, unique=False)
        if base == "linear":
            import numpy as np
            cfg, lays, sdt, cdt = self._linear_geom()
            nb = rt_pd.validate_linear_blocks(blocks, unique=False)
            nl, cyc = rt_pd.validate_layer_indices(layers, lays, base), self._gdn_state_cycle()
            nk, nv, dk, dv, km1, parts = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim, max(0, cfg.linear_conv_kernel_dim - 1), []
            for l in nl:
                li = lays.index(l)
                for b in nb:
                    if (sp := cyc._staged_linear.get((b, l))) is not None:
                        ssm, conv = sp[0], sp[1]
                    elif (st := cyc._states.get(cyc._blk_to_key.get(b, b))) is not None and st.recurrent[li] is not None and st.conv[li] is not None:
                        ssm, conv = _clone_arr(st.recurrent[li])[0], _clone_arr(st.conv[li])[0]
                    else:
                        ssm, conv = np.zeros((nv, dk, dv), np.float32), np.zeros((cfg.gdn_conv_dim, km1), np.float32)
                    ssm_w, conv_w = rt_pd.slice_linear_tp_shard(
                        np.ascontiguousarray(ssm.swapaxes(-1, -2)), np.ascontiguousarray(conv.T),
                        tpr, tps, num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv,
                    )
                    parts.append(rt_pd.pack_linear_block(ssm_w, conv_w, ssm_dtype=sdt, conv_dtype=cdt))
            return b"".join(parts)
        pool = self._req_kv_pool()
        lays = pool.layer_indices if layers is None else tuple(int(l) for l in layers)
        rt_pd.validate_layer_indices(lays, pool.layer_indices, "qwen35")
        return rt_pd.spmd_read_blocks(_KvWireView(pool, self._executor.owner_map, blocks), list(blocks), [pool.layer_indices.index(l) for l in lays], tp_rank=tpr, tp_size=tps, slice_heads=(tps > 1))

    def _kv_wire_write(self, blocks: Sequence[int], layers: Optional[Sequence[int]], payload: bytes, tag: Optional[str]) -> int:
        if type(payload) not in (bytes, bytearray, memoryview):
            raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
        base, tpr, tps, sb = parse_qwen35_wire_tag(tag)
        mv = memoryview(payload)
        if sb != 0:
            raise NotImplementedError(f"qwen35 {base} pool has no scale plane")
        if base == TAG_DRAFT_KV:
            pool = self._req_draft_pool()
            rt_pd.validate_layer_indices(layers, (0,), base)
            pool.kv_pages = rt_pd.write_rpa_array_tp_shard(pool.kv_pages, blocks, bytes(mv), self.qwen35_config.num_key_value_heads, tpr, tps, unique=True)
            return len(mv)
        if base == "linear":
            import numpy as np
            cfg, lays, sdt, cdt = self._linear_geom()
            nb = rt_pd.validate_linear_blocks(blocks, unique=True)
            nl = rt_pd.validate_layer_indices(layers, lays, base)
            if len(mv) % (tot := len(nl) * len(nb)) != 0:
                raise ValueError(f"linear payload size {len(mv)} not divisible by layers*blocks={tot}")
            bb = len(mv) // tot
            nk, nv, dk, dv, km1 = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim, max(0, cfg.linear_conv_kernel_dim - 1)
            lk, lv = nk // tps, nv // tps
            qkv_l = 2 * lk * dk + lv * dv
            eff_sdt = rt_pd.resolve_linear_ssm_dtype(bb, lv * dv * dk, km1 * qkv_l * rt_kv.dtype_itemsize(cdt), sdt)
            cyc, pos = self._gdn_state_cycle(), 0
            for l in nl:
                for b in nb:
                    ssm_w, conv_w = rt_pd.unpack_linear_block(mv[pos : pos + bb], ssm_shape=(lv, dv, dk), conv_shape=(km1, qkv_l), ssm_dtype=eff_sdt, conv_dtype=cdt)
                    pos += bb
                    ssm_r = np.ascontiguousarray(ssm_w.astype(np.float32).swapaxes(-1, -2))
                    conv_r = np.ascontiguousarray(conv_w.astype(np.float32).T)
                    if tps > 1:
                        cs, cc = cyc._staged_linear.get((b, l), (np.zeros((nv, dk, dv), np.float32), np.zeros((cfg.gdn_conv_dim, km1), np.float32)))
                        ssm_r, conv_r = rt_pd.reassemble_linear_tp_shard(
                            cs, cc, ssm_r, conv_r, tpr, tps, num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv, conv_channel_first=True,
                        )
                    cyc._staged_linear[(b, l)] = (ssm_r, conv_r)
            return len(mv)
        pool = self._req_kv_pool()
        lays = pool.layer_indices if layers is None else tuple(int(l) for l in layers)
        rt_pd.validate_layer_indices(lays, pool.layer_indices, "qwen35")
        return rt_pd.spmd_write_blocks(_KvWireView(pool, self._executor.owner_map, blocks), list(blocks), [pool.layer_indices.index(l) for l in lays], bytes(mv), tp_rank=tpr, tp_size=tps, slice_heads=(tps > 1))


class Qwen35MtpMixin(mod_mtp.MtpRunnerMixin):
    _mtp_proposer: Optional[Q35SpmdMtpProposer] = None

    def _init_mtp_face(self, runner: "Qwen35Runner") -> None:
        if runner.mtp_enabled and runner.draft_num_blocks is not None and runner.stage_last:
            ex = runner._executor
            self._mtp_proposer = load_spmd_mtp_proposer(
                runner.qwen35_config, str(runner.config["model_path"]), runner.mode_cfg,
                runner.draft_num_blocks, runner.kv_page_tokens,
                devices=(None if ex is None else ex.stage_devices), main_weights=(None if ex is None else ex.w),
            )

    def _mtp_round_future_map_sharding(self) -> Any:
        return None if self._executor is None else self._executor.primary_device

    def _mtp_state_extras(self, out: Dict[str, Any]) -> None:
        p = self._mtp_proposer
        out.update({
            "mtp_exec_face": ("spmd_device" if p else None), "mtp_face_ready": p is not None,
            "mtp_face_pages": (None if p is None else p.pool.num_pages),
            "mtp_weights_source": ("checkpoint" if p else None),
            "mtp_compiled_propose_buckets": ([] if p is None else list(p.compiled_propose_buckets)),
            "mtp_compiled_commit_buckets": ([] if p is None else list(p.compiled_commit_buckets)),
        })


def on_qwen35_async_reset(runner: Any, _pending_ids: Any) -> None:
    runner._gdn_cycle = runner._last_request_state_plan = runner._future_token_ids_map = None
    if (ex := runner._executor) is not None and ex.kv is not None:
        ex.owner_map = RequestOwnerMap(ex.kv.kv_shards, ex.kv.pages_per_rank)


def run_boundary_split_forward(runner: Any, inputs: Mapping[str, Any], *, hidden_in: Any = None, all_decode: bool = False) -> Dict[str, Any]:
    del hidden_in, all_decode
    import numpy as np
    sl, cu, bts = list(inputs[INPUT_SEQ_LENS]), list(inputs[INPUT_CU_SEQLENS]), list(inputs[INPUT_BLOCK_TABLES])
    rids, toks, ps = rt_meta.explicit_row_request_ids(inputs), list(inputs[INPUT_TOKEN_IDS]), int(runner.kv_page_tokens)
    cap_aux, last_only = bool(inputs.get(INPUT_CAPTURE_AUX_HIDDEN, False)), bool(inputs.get(INPUT_LAST_TOKEN_ONLY, False))
    cyc, (mmf, _), mr, cbt = runner._gdn_state_cycle(), mod_mm.decode_mm_features(inputs), mod_mm.parse_mrope_positions(inputs, int(cu[-1])), inputs.get(INPUT_CACHE_BLOCK_TABLES)
    h_ch: List[Any] = []
    a_ch: List[Any] = []
    dec = lambda w: rt_bf16.bf16_u16_to_f32(np.frombuffer(w[0], np.uint16).reshape(tuple(w[2])))
    for si, sl0 in enumerate(sl):
        c0, bt, rid = int(cu[si]), (list(bts[si]) if si < len(bts) else []), (None if rids is None else rids[si])
        sub_cbt = {k: [v[si]] for k, v in cbt.items() if type(v) in (list, tuple) and si < len(v)} if type(cbt) is dict else None
        for q0, q1, sc0, _ in plan_sequence_chunks(sl0, int(cu[si + 1]) - c0, ps):
            sub: Dict[str, Any] = {
                INPUT_TOKEN_IDS: toks[c0 + q0 : c0 + q1], INPUT_SEQ_LENS: [sc0], INPUT_CU_SEQLENS: [0, q1 - q0],
                INPUT_Q_LENS: [q1 - q0], INPUT_BLOCK_TABLES: [bt], INPUT_MODE: MODE_PREFILL, INPUT_CAPTURE_AUX_HIDDEN: cap_aux,
            }
            if rid is not None:
                sub[rt_meta.INPUT_REQUEST_IDS] = [rid]
            if sub_cbt:
                sub[INPUT_CACHE_BLOCK_TABLES] = sub_cbt
            if mmf or mr is not None:
                sub.update(mod_mm.slice_multimodal_inputs(inputs, c0 + q0, c0 + q1, total_tokens=int(cu[-1])))
            res = runner._dispatch_layers(sub)
            h_ch.append(dec(res["hidden_states"]))
            if cap_aux and AUX_HIDDEN_STATES_KEY in res:
                a_ch.append(dec(res[AUX_HIDDEN_STATES_KEY]))
            if cyc.last_plan is not None and (k := cyc.last_plan.keys[0]) is not None and (sc0 + q1 - q0) % ps == 0 and (rst := cyc.row_state(k)) is not None:
                _save_completed_page_ckpts(cyc, sc0, q1 - q0, bt, ps, rst)
    sel = [int(cu[i + 1]) - 1 for i in range(len(sl))]
    out: Dict[str, Any] = {"hidden_states": rt_bf16.encode_bf16_wire(np.concatenate(h_ch, 0)[sel] if last_only else np.concatenate(h_ch, 0))}
    if cap_aux and a_ch:
        out[AUX_HIDDEN_STATES_KEY] = rt_bf16.encode_bf16_wire(np.concatenate(a_ch, 0)[sel] if last_only else np.concatenate(a_ch, 0))
    return out


def dispatch_qwen35_step(runner: Any, inputs: Mapping[str, Any], *, hidden_in: Any = None, all_decode: bool = False) -> Tuple[rt_async.MultiTensorFuture, Any, Dict[str, Any]]:
    eff, tok_res = dict(inputs), None
    if runner.token_substitutor is not None and runner.token_substitutor.enabled and any(int(t) < 0 for t in eff[INPUT_TOKEN_IDS]):
        runner.ensure_future_token_map(runner._executor.primary_device if runner._executor is not None else None)
        tok_res = runner.resolve_device_input_ids
    sl, cu, bts, mode = list(eff[INPUT_SEQ_LENS]), list(eff[INPUT_CU_SEQLENS]), list(eff.get(INPUT_BLOCK_TABLES, ())), str(eff.get(INPUT_MODE, MODE_PREFILL))
    if runner.reuse_cache and runner._gdn_cycle is not None:
        invalidate_overwritten_blocks(runner._gdn_cycle, sl, cu, bts, runner.kv_page_tokens)
    if hidden_in is None and runner.reuse_cache and not all_decode and has_block_boundary_crossing(sl, cu, runner.kv_page_tokens, mode=mode):
        import rtp_llm.tpu.worker.models.qwen35 as _q35_pkg

        sr = _q35_pkg.run_boundary_split_forward(runner, eff)
        ha = rt_bf16.wire_to_jax(sr["hidden_states"], runner._executor.primary_device)
        aa = rt_bf16.wire_to_jax(sr[AUX_HIDDEN_STATES_KEY], runner._executor.primary_device) if AUX_HIDDEN_STATES_KEY in sr else None
        return rt_async.MultiTensorFuture(ha, aa), None, rt_async.make_forward_meta(int(ha.shape[0]), int(ha.shape[0]), int(ha.shape[1]), mode=mode, num_seqs=len(sl))
    cyc = runner._gdn_state_cycle()
    inc = cyc.incoming(eff)
    runner._last_request_state_plan = cyc.last_plan
    tot = int(cu[-1])
    mmf, mml = mod_mm.decode_mm_features(eff)
    mr = mod_mm.parse_mrope_positions(eff, tot)
    vl_kw = mod_mm.select_vl_kwargs(runner._run_executor, mm_features=mmf, mm_feature_locs=mml, mrope_positions=mr, all_decode=all_decode, seq_lens=sl, hidden_in=hidden_in)
    sks = [(k if k is not None else hk) for k, hk in zip(cyc.last_plan.keys, request_row_keys(eff))] if (cyc.last_plan is not None and len(cyc.last_plan.keys) == len(sl)) else request_row_keys(eff)
    out = runner._run_executor(
        list(eff[INPUT_TOKEN_IDS]), sl, cu, bts, all_decode=all_decode, gdn_states=inc,
        emit_pre_norm_hidden=bool(eff.get(INPUT_CAPTURE_AUX_HIDDEN, False)),
        hidden_in=hidden_in, seq_keys=sks, mode=mode, token_resolver=tok_res, **vl_kw,
    )
    cyc.outgoing(eff, out.gdn_states)
    if runner.reuse_cache and not all_decode:
        for i, k in enumerate(sks):
            if k is not None and i < len(bts) and (rst := cyc.row_state(k)) is not None:
                _save_completed_page_ckpts(cyc, sl[i], int(cu[i + 1]) - int(cu[i]), bts[i], runner.kv_page_tokens, rst)
    hid = rt_meta.maybe_slice_last_token_device(out.hidden, eff, tot)
    aux = rt_meta.maybe_slice_last_token_device(out.pre_norm_hidden, eff, tot) if (eff.get(INPUT_CAPTURE_AUX_HIDDEN, False) and out.pre_norm_hidden is not None) else None
    if all_decode and len(sl) > 0 and runner._executor is not None and runner.stage_last and runner._dec_lm_vh is not None:
        runner.update_future_map_greedy(hid[: len(sl)], runner._dec_lm_vh, eff, len(sl), sharding_or_device=runner._executor.primary_device)
    return rt_async.MultiTensorFuture(hid, aux), out.gdn_states, rt_async.make_forward_meta(int(hid.shape[0]), int(hid.shape[0]), int(hid.shape[1]), mode=mode, num_seqs=len(sl))


class Qwen35Runner(Qwen35PdKvWireMixin, Qwen35MtpMixin, TpuSpmdRunner):
    name, supports_mixed_pd_step = "qwen35_runner", True

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.qwen35_config = self.stage_selection = self.mode_cfg = self.mtp_num_blocks = self.state_slots = self.state_compact = self.state_pool_bytes = self.kv_num_blocks = self.draft_num_blocks = self._executor = self.kv = self._gdn_cycle = self._last_request_state_plan = self._dec_lm_vh = None
        self.loaded_layers: List[int] = []
        self._cudagraph_warmed: List[int] = []
        self.decode_buckets, self.stage_first, self.stage_last, self.decode_jit = DEFAULT_DECODE_BUCKETS, True, True, True
        self.tp_size, self.kv_page_tokens, self.mtp_enabled, self.reuse_cache, self._plan_ready = 1, DEFAULT_KV_PAGE_TOKENS, False, False, False

    def init_plan(self) -> None:
        cfg = self.config
        if not (mp := str(cfg.get("model_path", "") or "").strip()):
            raise Qwen35ConfigError("Qwen35Runner requires model_path")
        self.qwen35_config = Qwen35Config.from_dir(mp)
        self.stage_selection = resolve_pp_stage(cfg, self.qwen35_config.num_hidden_layers)
        self.loaded_layers = self.stage_selection.loaded_layers()
        self.stage_first, self.stage_last = self.stage_selection.is_first_stage, self.stage_selection.is_last_stage
        self.layers, self.is_first_stage, self.is_last_stage = tuple(self.loaded_layers), self.stage_first, self.stage_last
        self.mode_cfg = resolve_runner_mode(cfg, self.qwen35_config)
        self.tp_size = max(self.mode_cfg.prefill_tp_size, self.mode_cfg.decode_tp_size, max(1, int(cfg.get("tp_size") or 1)))
        if self.tp_size > 1:
            check_qwen35_tp_alignment(self.qwen35_config, self.tp_size)
        self.decode_jit = decode_jit_enabled(cfg)
        self.decode_buckets = resolve_decode_buckets(cfg, dp_size=self.mode_cfg.decode_dp_size)
        self.mtp_num_blocks = mod_mtp.parse_draft_pool_config(cfg)
        self.mtp_enabled = bool(self.qwen35_config.mtp_num_hidden_layers > 0 and self.mtp_num_blocks is not None)
        self._parse_pools()
        self.reuse_cache = bool(cfg.get("reuse_cache", False))
        self._init_async_runner(cfg, chain_name="qwen35_async_chain", capacity=64, row_width=1, reset_fn=lambda ids: on_qwen35_async_reset(self, ids))
        self._plan_ready = True

    def _parse_pools(self) -> None:
        raw = self.config.get("pools")
        if type(raw) is not dict:
            raise ValueError(f"pools 须为 dict，got {type(raw).__name__}")
        if unk := sorted(set(raw) - {TAG_GDN_STATE, TAG_FULL_ATTN_KV, TAG_DRAFT_KV}):
            raise ValueError(f"pools 未知 tag {unk}")
        if (st := raw.get(TAG_GDN_STATE)) is None:
            raise ValueError(f"pools 缺 {TAG_GDN_STATE!r}")
        self.state_slots, self.state_compact = mamba_budget.resolve_state_slots(TAG_GDN_STATE, st if type(st) is dict else {"slots": st})
        if (kv := raw.get(TAG_FULL_ATTN_KV)) is None:
            raise ValueError(f"pools 缺 {TAG_FULL_ATTN_KV!r}")
        kvd, dr = (kv if type(kv) is dict else {"num_blocks": kv}), raw.get(TAG_DRAFT_KV)
        self.kv_num_blocks = rt_rb.positive_pool_field(TAG_FULL_ATTN_KV, "num_blocks", kvd.get("num_blocks"))
        self.kv_page_tokens = self.page_size = rt_rb.positive_pool_field(TAG_FULL_ATTN_KV, "page_size", kvd.get("page_size"), DEFAULT_KV_PAGE_TOKENS)
        self.draft_num_blocks = (
            rt_rb.positive_pool_field(TAG_DRAFT_KV, "num_blocks", (dr.get("num_blocks") if type(dr) is dict else dr))
            if (dr is not None and self.mtp_enabled) else (self.mtp_num_blocks if self.mtp_enabled else None)
        )
        self.state_pool_bytes = self.qwen35_config.state_pool_bytes(self.state_slots)

    def init(self) -> None:
        if not self._plan_ready:
            self.init_plan()
        self._init_device()

    def _init_device(self) -> None:
        w_sb.require_worker_jax()
        mc, cfg, stage, mp = self.mode_cfg, self.qwen35_config, self.stage_selection, str(self.config.get("model_path", ""))
        self._arm_compile_cache(model_dir=mp, buckets=self.decode_buckets, pages_per_seq=4, num_layers=len(self.loaded_layers), page_size=self.kv_page_tokens, num_pages=self.kv_num_blocks, cfg_map=self.config)
        gmm_pre = gmm_rhs_pre_enabled(self.config)
        weights = load_spmd_stage_weights(cfg, self.config, mc, stage, gmm_rhs_pre=gmm_pre)
        self._executor = Qwen35SpmdExecutor(
            weights, build_spmd_kv_pool(cfg, self.kv_num_blocks, self.kv_page_tokens, [i for i in self.loaded_layers if cfg.layer_kind(i) == LAYER_FULL], weights),
            gmm_rhs_pre=gmm_pre, cfg_map=self.config,
        )
        self.spmd_plan, self.spmd_exec, self.kv = self._executor.spmd_plan, self._executor.step_exec, self._executor.kv
        self._gdn_cycle = self._make_gdn_cycle()
        self._layer_exec = self.layer_exec = self._executor.layer_exec
        self._init_mtp_face(self)
        self._weights_ready = True
        if self.stage_last:
            jax, _, _ = w_sb.require_worker_jax()
            lm_raw = self._executor.w.lm_head[0] if (self._executor.w.lm_head is not None and self._executor.w.lm_head[0] is not None) else None
            if lm_raw is not None:
                self._dec_lm_vh = jax.device_put(lm_raw.addressable_shards[0].data.T, self._executor.primary_device)
            elif self._executor.w.embed is not None:
                self._dec_lm_vh = jax.device_put(self._executor.w.embed.addressable_shards[0].data, self._executor.primary_device)
        if bool(self.config.get("enable_cuda_graph", False)):
            self._executor.precompile_buckets(self._executor._prefill_buckets[:1], self.decode_buckets, pps=1)
            self._cudagraph_warmed = list(self._executor.warmed_decode_buckets)

    def _make_gdn_cycle(self) -> GdnRequestStateCycle:
        jax, _, jnp = w_sb.require_worker_jax()
        ex = self._executor
        g_lays = tuple(ex.stage_gdn_layers) if ex is not None else tuple(self.qwen35_config.gdn_layers)
        t_dev, rep_sh = (None if ex is None else ex.primary_device), (None if ex is None else ex._rep_dec)
        def _cat(xs: Any, axis: int = 0) -> Any:
            tgt = rep_sh if rep_sh is not None else t_dev
            return jnp.concatenate([jnp.asarray(x) for x in xs], axis=axis) if tgt is None else jnp.concatenate([jax.device_put(jnp.asarray(x), tgt) for x in xs], axis=axis)
        return GdnRequestStateCycle(self.state_slots, max(1, len(g_lays)), _cat, jnp.zeros, allow_unseen_decode=bool(self.config.get("allow_unseen_decode_state", False)), reuse_cache=self.reuse_cache, page_size=self.kv_page_tokens, gdn_layers=g_lays or (0,))

    def _gdn_state_cycle(self) -> GdnRequestStateCycle:
        if self._gdn_cycle is None:
            self._gdn_cycle = self._make_gdn_cycle()
        return self._gdn_cycle

    def state(self) -> Dict[str, Any]:
        extra: Dict[str, Any] = {"plan_ready": self._plan_ready, "mtp_enabled": self.mtp_enabled, "faces": [dict(f) for f in FACES], "pending": [p.as_dict() for p in PENDING]}
        if self.qwen35_config is not None:
            extra.update({"config": self.qwen35_config.summary(), "loaded_layers": list(self.loaded_layers), "stage_first": self.stage_first, "stage_last": self.stage_last, "memory": self.qwen35_config.memory_summary()})
        if self.tp_size > 1:
            extra["tp_size"] = self.tp_size
        if self.mode_cfg is not None:
            extra["parallel"] = self.mode_cfg.summary()
            for k in ("pp_size", "dp_size", "cp_size", "ep_size", "tp_size"):
                if extra["parallel"].get(k, 1) > 1:
                    extra[k] = extra["parallel"][k]
        if self.state_slots is not None:
            extra["pools"] = {
                TAG_GDN_STATE: {"slots": self.state_slots, "bytes": self.state_pool_bytes, **({"compact": dict(self.state_compact)} if self.state_compact is not None else {})},
                TAG_FULL_ATTN_KV: {"num_blocks": self.kv_num_blocks, "page_tokens": self.kv_page_tokens},
                **({TAG_DRAFT_KV: {"num_blocks": self.draft_num_blocks, "page_tokens": self.kv_page_tokens}} if self.draft_num_blocks is not None else {}),
            }
        self._mtp_state_extras(extra)
        if self._executor is not None:
            extra["kv_pool"], extra["stage_executor"] = self._executor.kv.state_summary(), self._executor.state_summary()
        if self._gdn_cycle is not None:
            extra["gdn_state_isolation"] = self._gdn_cycle.state_summary()
        cc_on = self._compile_cache is not None and bool(self._compile_cache.stats().get("enabled", False))
        extra.update({
            "cudagraph_warmup": {"enabled": bool(self.config.get("enable_cuda_graph", False)), "warmed": list(self._cudagraph_warmed)},
            "aot_dispatch": extra.get("stage_executor", {}).get("aot", {"enabled": False}),
        })
        out = self.base_state_panel(extra)
        out["compile_cache"] = {"enabled": cc_on, "armed": cc_on}
        return out

    def release_request(self, request_id: int) -> bool:
        rid, cyc = int(request_id), self._gdn_cycle
        ok = cyc.release_request(rid) if cyc is not None else False
        if self._executor is not None and self._executor.owner_map is not None:
            ok = self._executor.owner_map.release_key(("rid", rid)) | self._executor.owner_map.release_key(rt_meta.rid_key(rid)) | self._executor.owner_map.release_key(("blk", rid)) | ok
        return bool(ok)

    def _validate_inputs(self, inputs: Mapping[str, Any]) -> Tuple[int, bool]:
        sl, cu = list(inputs.get(INPUT_SEQ_LENS, ())), list(inputs.get(INPUT_CU_SEQLENS, ()))
        if len(cu) != len(sl) + 1:
            raise ValueError(f"cu_seqlens {len(cu)} != len(seq_lens)+1 ({len(sl) + 1})")
        return int(cu[-1]), str(inputs.get(INPUT_MODE, MODE_PREFILL)) == MODE_DECODE

    def _run_executor(
        self, token_ids: List[int], seq_lens: List[int], cu_q: List[int], block_tables: List[List[int]], *,
        all_decode: bool = False, gdn_states: Any = None, emit_pre_norm_hidden: bool = False, hidden_in: Any = None,
        seq_keys: Any = None, mode: Optional[str] = None, mm_features: Any = None, mm_feature_locs: Any = None,
        mrope_positions: Any = None, token_resolver: Optional[Callable[[Any], Any]] = None,
    ) -> SpmdForwardOutput:
        if self._executor is None:
            raise RuntimeError("Qwen35Runner executor not initialized")
        return self._executor.forward(
            token_ids, seq_lens, cu_q, block_tables, all_decode=all_decode, gdn_states=gdn_states,
            emit_pre_norm_hidden=emit_pre_norm_hidden, cfg_map=self.config, hidden_in=hidden_in, seq_keys=seq_keys,
            mode=mode, mm_features=mm_features, mm_feature_locs=mm_feature_locs, mrope_positions=mrope_positions,
            token_resolver=token_resolver,
        )

    def _dispatch_layers(self, inputs: Mapping[str, Any], *, hidden_in: Any = None) -> Dict[str, Any]:
        _, all_dec = self._validate_inputs(inputs)
        cycle = self._gdn_state_cycle()
        incoming = cycle.incoming(inputs)
        sl, cu, bts = list(inputs[INPUT_SEQ_LENS]), list(inputs[INPUT_CU_SEQLENS]), list(inputs.get(INPUT_BLOCK_TABLES, ()))
        mmf, mml = mod_mm.decode_mm_features(inputs)
        mr = mod_mm.parse_mrope_positions(inputs, int(cu[-1]))
        vl_kw = mod_mm.select_vl_kwargs(self._run_executor, mm_features=mmf, mm_feature_locs=mml, mrope_positions=mr, all_decode=all_dec, seq_lens=sl, hidden_in=hidden_in)
        out = self._run_executor(
            list(inputs[INPUT_TOKEN_IDS]), sl, cu, bts, all_decode=all_dec, gdn_states=incoming,
            emit_pre_norm_hidden=bool(inputs.get(INPUT_CAPTURE_AUX_HIDDEN, False)),
            hidden_in=hidden_in, seq_keys=request_row_keys(inputs), mode=str(inputs.get(INPUT_MODE, MODE_PREFILL)), **vl_kw,
        )
        cycle.outgoing(inputs, out.gdn_states)
        resp: Dict[str, Any] = {"hidden_states": rt_bf16.jax_to_wire(rt_meta.maybe_slice_last_token_device(out.hidden, inputs, int(cu[-1])))}
        if inputs.get(INPUT_CAPTURE_AUX_HIDDEN, False) and out.pre_norm_hidden is not None:
            resp[AUX_HIDDEN_STATES_KEY] = rt_bf16.jax_to_wire(rt_meta.maybe_slice_last_token_device(out.pre_norm_hidden, inputs, int(cu[-1])))
        return resp

    def _dispatch_step(self, inputs: Mapping[str, Any]) -> Tuple[Any, Any, Dict[str, Any]]:
        _, all_dec = self._validate_inputs(inputs)
        fut, _, meta = dispatch_qwen35_step(self, inputs, all_decode=all_dec)
        return fut, None, meta

    def forward_stage(self, hidden_or_inputs: Any, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        req = dict(hidden_or_inputs if inputs is None else inputs)
        hr = req.get("hidden_states") if inputs is None else hidden_or_inputs
        h_in = None if hr is None else (rt_bf16.wire_to_jax(hr, self._executor.primary_device) if type(hr) is tuple else hr)
        _, all_dec = self._validate_inputs(req)
        fut, _, meta = dispatch_qwen35_step(self, req, hidden_in=h_in, all_decode=all_dec)
        return self.forward_materialize(fut, meta)


def runner_factory(config: Dict[str, Any]) -> Qwen35Runner:
    return Qwen35Runner(config)
