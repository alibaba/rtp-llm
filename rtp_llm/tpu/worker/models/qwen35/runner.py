# -*- coding: utf-8 -*-
"""Qwen3.5 runner, PD KV wire mixin, MTP mixin, and step dispatch."""
from __future__ import annotations
from contextlib import nullcontext
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from rtp_llm.tpu import mamba_budget
from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY, INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CACHE_DEVICE_HIDDEN,
    INPUT_CAPTURE_AUX_HIDDEN, INPUT_COMPUTE_LM_HEAD, INPUT_CU_SEQLENS, INPUT_IS_TARGET_VERIFY,
    INPUT_LAST_TOKEN_ONLY, INPUT_MODE, INPUT_NEED_ALL_LOGITS, INPUT_Q_LENS, INPUT_RETURN_SAMPLED_TOKENS,
    INPUT_SEQ_LENS, INPUT_TOKEN_IDS, MODE_DECODE, MODE_PREFILL,
    MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS, MTP_INPUT_NUM_TOKENS,
    MTP_INPUT_PAIRED_HIDDEN_ROWS, MTP_INPUT_PAIRED_HIDDENS, MTP_INPUT_PAIRED_HIDDENS_HANDLE,
    MTP_INPUT_REQUEST_SLOTS, MTP_INPUT_SEED_HIDDENS, MTP_INPUT_SEED_HIDDENS_HANDLE,
    MTP_INPUT_SKIP_WIRE_HIDDENS, MTP_INPUT_USE_AUX_HIDDEN, TensorPayload,
)
from rtp_llm.tpu.worker.modules.base import multimodal as mod_mm, sampling as mod_sampling
from rtp_llm.tpu.worker.modules.speculative import mtp as mod_mtp
from rtp_llm.tpu.worker.runtime import (
    async_chain as rt_async, async_spec_pipeline as rt_asp, batch_meta as rt_meta, bf16_wire as rt_bf16,
    kv_pools as rt_kv, pd_wire as rt_pd, runner_base as rt_rb, spmd_mesh as rt_mesh,
)
from rtp_llm.tpu.worker.runtime.spmd_runner import TpuSpmdRunner
from rtp_llm.tpu.worker.weights import spec_bind as w_sb
from rtp_llm.tpu.worker.models.qwen35.batching import (
    RequestOwnerMap, SpmdForwardOutput, decode_bucket_of, decode_jit_enabled, prewarm_kv_migrate,
    resolve_decode_buckets, resolve_fixed_pages_per_seq, resolve_mixed_batch_plan,
)
from rtp_llm.tpu.worker.models.qwen35.config import (
    DEFAULT_DECODE_BUCKETS, DEFAULT_KV_PAGE_TOKENS, LAYER_FULL, Q_CHUNK, TAG_DRAFT_KV, TAG_FULL_ATTN_KV, TAG_GDN_STATE,
    Qwen35Config, Qwen35ConfigError, _m, check_qwen35_tp_alignment, gmm_rhs_pre_enabled, resolve_pp_stage,
    resolve_runner_mode,
)
from rtp_llm.tpu.worker.models.qwen35.exec_decode import Qwen35SpmdExecutor
from rtp_llm.tpu.worker.models.qwen35.kv_wire_io import (
    dispatch_qwen35_lm_head, prewarm_full_kv_wire, prewarm_qwen35_lm_head, read_linear_wire_bytes,
    spmd_read_full_layers, spmd_write_full_layers,
)
from rtp_llm.tpu.worker.models.qwen35.pools import (
    GdnStackStates, LazyGdnIncoming, LazyGdnRow, SpmdKvPool, StackedGdnStates,
    build_spmd_kv_pool, extract_gdn_single_row,
)
from rtp_llm.tpu.worker.models.qwen35.weights import SpmdDraftKvPool, load_spmd_stage_weights
from rtp_llm.tpu.worker.models.qwen35.state_mtp import (
    GdnRequestStateCycle, Q35SpmdMtpProposer, _cbt_linear_raw_row, _clone_arr, _save_completed_page_ckpts,
    has_block_boundary_crossing, invalidate_overwritten_blocks, load_spmd_mtp_proposer,
    plan_sequence_chunks, request_row_keys,
)

PENDING: Tuple[Any, ...] = ()
FACES: Tuple[Dict[str, str], ...] = tuple(
    {"face": n, "status": "live"}
    for n in ("spmd_executor", "gdn_request_isolation", "full_attn_kv_wire", "linear_kv_wire", "mtp_spmd_proposer")
)


_WIRE_TAGS = {
    "full": "full", "full_attn": "full", "full_attn_kv": "full",
    "linear": "linear", "gdn": "linear", "gdn_state": "linear",
    "draft": TAG_DRAFT_KV, "draft_kv": TAG_DRAFT_KV,
}


def parse_qwen35_wire_tag(tag: Optional[str]) -> Tuple[str, int, int, int]:
    t = str(tag or "full").strip()
    norm = _m(_WIRE_TAGS, t.split("@", 1)[0].lower())
    if norm is None:
        raise NotImplementedError(f"unknown Qwen3.5 wire tag {tag!r}")
    return (norm, *rt_pd.parse_wire_tag_modifiers([m for m in t.split("@")[1:] if m], t, "qwen35"))


class _KvWireView:
    def __init__(self, pool: SpmdKvPool, owner_map: RequestOwnerMap, blocks: Sequence[int] = ()) -> None:
        from jax.sharding import NamedSharding, PartitionSpec as P
        self._p, self._om = pool, owner_map
        self._prot = tuple(int(b) for b in blocks if int(b) > 0)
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
        return (self._fb, self._om.local_page(self._fb, int(b), protected=self._prot) if allocate else int(b) % self._p.pages_per_rank)

    def replace_layer(self, lyr: int, arr: Any) -> None:
        self._layers[int(lyr)] = arr
        self._p.replace_layer(int(lyr), arr.reshape(self._p._layers[int(lyr)].shape))


_FULL_COPY_CACHE: Dict[Tuple[int, Any], Tuple[Any, Any]] = {}


def _copy_spmd_full_blocks(
    pool: SpmdKvPool, om: RequestOwnerMap, srcs: Sequence[int], dsts: Sequence[int], lyr_idxs: Sequence[int], prot: Tuple[int, ...],
) -> None:
    import jax
    import numpy as np

    pool_lock = pool._io_lock if "_io_lock" in dir(pool) else nullcontext()
    with pool_lock:
        pre_view = _KvWireView(pool, om, prot)
        src_locs = [pre_view.block_loc(s, allocate=False) for s in srcs]
        rep = jax.sharding.NamedSharding(pre_view.mesh, jax.sharding.PartitionSpec())
        ck = (id(jax), pre_view.sharding)
        if (pair := _m(_FULL_COPY_CACHE, ck)) is None:
            pair = (jax.jit(lambda a, ri, pi: a[ri, pi]), jax.jit(lambda a, ri, pi, v: a.at[ri, pi].set(v), out_shardings=pre_view.sharding))
            if len(_FULL_COPY_CACHE) < 32:
                _FULL_COPY_CACHE[ck] = pair
        gather, scatter = pair
        sr, sp = jax.device_put(np.asarray([r for r, _ in src_locs], np.int32), rep), jax.device_put(np.asarray([p for _, p in src_locs], np.int32), rep)
        snaps = [gather(pre_view.layers[li], sr, sp) for li in lyr_idxs]
        jax.block_until_ready(snaps)
        if moving := [(d, rs) for (rs, _), d in zip(src_locs, dsts) if om.rank_of_block(d) != rs]:
            om.release_blocks([d for d, _ in moving])
            for d, rs in moving:
                om.local_page(rs, d, protected=prot)
        post_view = _KvWireView(pool, om, prot)
        dst_locs = [post_view.block_loc(d, allocate=True) for d in dsts]
        dr, dp = jax.device_put(np.asarray([r for r, _ in dst_locs], np.int32), rep), jax.device_put(np.asarray([p for _, p in dst_locs], np.int32), rep)
        updated = [scatter(post_view.layers[li], dr, dp, snap) for li, snap in zip(lyr_idxs, snaps)]
        jax.block_until_ready(updated)
        for li, val in zip(lyr_idxs, updated):
            post_view.replace_layer(li, val)


class _SafeLayerReadyGroup(rt_pd.LayerReadyGroup):
    def __init__(self, arrays: Sequence[Any], refresh: Any, lock: Any) -> None:
        super().__init__(arrays)
        self._refresh, self._lock = refresh, lock

    def block_until_ready(self) -> None:
        import numpy as np

        for arr in list(self.arrays):
            if type(arr) is np.ndarray:
                continue
            try:
                arr.block_until_ready()
            except RuntimeError as exc:
                if "deleted" not in str(exc).lower():
                    raise
                with self._lock:
                    for cur in self._refresh():
                        if cur is not None and type(cur) is not np.ndarray:
                            cur.block_until_ready()
                return


class Qwen35PdKvWireMixin(rt_pd.PdKvWireMixinBase):
    _default_kv_tag = "full"

    def _draft_lock(self) -> Any:
        p = self._mtp_proposer if "_mtp_proposer" in dir(self) else None
        if p is not None and "_pool_lock" in dir(p) and p._pool_lock is not None:
            return p._pool_lock
        return self._draft_pool_lock if "_draft_pool_lock" in dir(self) else nullcontext()

    def _req_kv_pool(self) -> SpmdKvPool:
        if self._executor is None or self.kv is None:
            raise NotImplementedError("FullAttnKvCache is not initialized; call init() first")
        return self.kv

    def _linear_geom(self) -> Tuple[Qwen35Config, Tuple[int, ...], str, str]:
        if self.qwen35_config is None:
            raise NotImplementedError("Qwen35Runner is not initialized; call init() first")
        cfg = self.qwen35_config
        lays = tuple(self._executor.stage_gdn_layers) if self._executor is not None else tuple(cfg.gdn_layers)
        sdt = str(_m(self.config, "ssm_state_dtype") or cfg.mamba_ssm_dtype or "float32")
        cdt = str(_m(self.config, "conv_state_dtype") or ("bfloat16" if str(cfg.dtype).lower() in ("bfloat16", "bf16", "float16", "fp16") else "float32"))
        return cfg, lays, sdt, cdt

    def _req_draft_pool(self) -> SpmdDraftKvPool:
        if self._mtp_proposer is None:
            raise NotImplementedError("Qwen35 MTP draft KV pool is not initialized")
        return self._mtp_proposer.pool

    def _kv_wire_layers(self, tag: Optional[str]) -> Dict[int, Any]:
        base, _, _, _ = parse_qwen35_wire_tag(tag)
        if base == TAG_DRAFT_KV:
            dlk = self._draft_lock()
            with dlk:
                dp = self._req_draft_pool()
                return {0: _SafeLayerReadyGroup([dp.kv_pages], lambda _p=dp: (_p.kv_pages,), dlk)}
        if base == "linear":
            _, lays, _, _ = self._linear_geom()
            return {int(l): rt_pd.LayerReadyGroup(()) for l in lays}
        pool = self._req_kv_pool()
        klock = pool._io_lock if "_io_lock" in dir(pool) else nullcontext()
        with klock:
            return {int(l): _SafeLayerReadyGroup([pool._layers[i]], lambda _i=i, _p=pool: (_p._layers[_i],), klock) for i, l in enumerate(pool.layer_indices)}

    def _kv_wire_read(self, blocks: Sequence[int], layers: Optional[Sequence[int]], tag: Optional[str]) -> bytes:
        base, tpr, tps, sb = parse_qwen35_wire_tag(tag)
        if sb != 0:
            raise NotImplementedError(f"qwen35 {base} pool has no scale plane")
        if base == TAG_DRAFT_KV:
            pool = self._req_draft_pool()
            rt_pd.validate_layer_indices(layers, (0,), base)
            with self._draft_lock():
                return rt_pd.read_rpa_array_tp_shard(pool.kv_pages, blocks, self.qwen35_config.num_key_value_heads, tpr, tps, unique=False)
        if base == "linear":
            cfg, lays, sdt, cdt = self._linear_geom()
            glock = self._executor._gdn_pool_lock if (self._executor is not None and "_gdn_pool_lock" in dir(self._executor)) else nullcontext()
            pd_r = str(_m(self.config, "pd_role") or "").strip().lower()
            return read_linear_wire_bytes(cfg, lays, sdt, cdt, self._gdn_state_cycle(), glock, blocks, layers, tpr, tps, pd_r)
        pool = self._req_kv_pool()
        lays = pool.layer_indices if layers is None else tuple(int(l) for l in layers)
        rt_pd.validate_layer_indices(lays, pool.layer_indices, "qwen35")
        return spmd_read_full_layers(pool, self._executor.owner_map, list(blocks), [pool.layer_indices.index(l) for l in lays], tp_rank=tpr, tp_size=tps, slice_heads=(tps > 1))

    def _kv_wire_write(self, blocks: Sequence[int], layers: Optional[Sequence[int]], payload: bytes, tag: Optional[str], *, wait_for_completion: bool = False) -> int:
        if type(payload) not in (bytes, bytearray, memoryview):
            raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
        base, tpr, tps, sb = parse_qwen35_wire_tag(tag)
        mv = memoryview(payload)
        if sb != 0:
            raise NotImplementedError(f"qwen35 {base} pool has no scale plane")
        if base == TAG_DRAFT_KV:
            pool = self._req_draft_pool()
            rt_pd.validate_layer_indices(layers, (0,), base)
            with self._draft_lock():
                pool.kv_pages = rt_pd.write_rpa_array_tp_shard(pool.kv_pages, blocks, bytes(mv), self.qwen35_config.num_key_value_heads, tpr, tps, unique=True)
                if wait_for_completion and rt_pd.is_jax_array(pool.kv_pages):
                    pool.kv_pages.block_until_ready()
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
            exp_bb = (lv * dv * dk) * rt_kv.dtype_itemsize(sdt) + (km1 * qkv_l) * rt_kv.dtype_itemsize(cdt)
            if bb != exp_bb:
                raise ValueError(f"linear block byte size {bb} != expected {exp_bb} for ssm_state_dtype={sdt!r}, conv_state_dtype={cdt!r}")
            cyc, pos, parsed = self._gdn_state_cycle(), 0, []
            for l in nl:
                for b in nb:
                    ssm_w, conv_w = rt_pd.unpack_linear_block(mv[pos : pos + bb], ssm_shape=(lv, dv, dk), conv_shape=(km1, qkv_l), ssm_dtype=sdt, conv_dtype=cdt)
                    pos += bb
                    parsed.append((b, l, np.ascontiguousarray(ssm_w.astype(np.float32).swapaxes(-1, -2)), np.ascontiguousarray(conv_w.astype(np.float32).T)))
            glock = self._executor._gdn_pool_lock if (self._executor is not None and "_gdn_pool_lock" in dir(self._executor)) else nullcontext()
            with glock:
                for b in nb:
                    cyc._linear_ckpts.pop(int(b), None)
                    if (old_k := cyc._blk_to_key.pop(int(b), None)) is not None and old_k in cyc._key_to_blks:
                        cyc._key_to_blks[old_k].discard(int(b))
                for b, l, ssm_r, conv_r in parsed:
                    if tps > 1:
                        cs, cc = _m(cyc._staged_linear, (b, l), (np.zeros((nv, dk, dv), np.float32), np.zeros((cfg.gdn_conv_dim, km1), np.float32)))
                        ssm_r, conv_r = rt_pd.reassemble_linear_tp_shard(
                            cs, cc, ssm_r, conv_r, tpr, tps, num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv, conv_channel_first=True,
                        )
                    cyc._staged_linear[(b, l)] = (ssm_r, conv_r)
            return len(mv)
        pool = self._req_kv_pool()
        lays = pool.layer_indices if layers is None else tuple(int(l) for l in layers)
        rt_pd.validate_layer_indices(lays, pool.layer_indices, "qwen35")
        return spmd_write_full_layers(pool, self._executor.owner_map, list(blocks), [pool.layer_indices.index(l) for l in lays], bytes(mv), tp_rank=tpr, tp_size=tps, slice_heads=(tps > 1), stripe_cp=(self._executor._pd_role == "prefill"), wait_for_completion=wait_for_completion)

    def kv_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None, *, wait_for_completion: bool = False) -> int:
        return self._kv_wire_write(blocks, layers, payload, self._default_kv_tag if tag is None else tag, wait_for_completion=wait_for_completion)

    def kv_wait_ready(self, layers: Optional[List[int]] = None, *, tag: Optional[str] = None) -> None:
        base, _, _, _ = parse_qwen35_wire_tag(self._default_kv_tag if tag is None else tag)
        if base == TAG_DRAFT_KV and self._mtp_proposer is not None:
            rt_pd.validate_layer_indices(layers, (0,), base)
            with self._draft_lock():
                if rt_pd.is_jax_array(pgs := self._req_draft_pool().kv_pages):
                    pgs.block_until_ready()
        elif base == "linear" and self.qwen35_config is not None:
            rt_pd.validate_layer_indices(layers, self._linear_geom()[1], base)
        elif base == "full" and self._executor is not None and self.kv is not None:
            pool = self._req_kv_pool()
            lays = pool.layer_indices if layers is None else rt_pd.validate_layer_indices(layers, pool.layer_indices, "qwen35")
            with (pool._io_lock if "_io_lock" in dir(pool) else nullcontext()):
                rt_pd.LayerReadyGroup([pool._layers[pool.layer_indices.index(int(l))] for l in lays]).block_until_ready()


class Qwen35MtpMixin(mod_mtp.MtpRunnerMixin):
    _mtp_proposer: Optional[Q35SpmdMtpProposer] = None

    def _init_mtp_face(self, runner: "Qwen35Runner") -> None:
        if runner.mtp_enabled and runner.draft_num_blocks is not None and runner.stage_last:
            ex = runner._executor
            self._mtp_proposer = load_spmd_mtp_proposer(
                runner.qwen35_config, str(runner.config["model_path"]), runner.mode_cfg,
                runner.draft_num_blocks, runner.kv_page_tokens,
                devices=(None if ex is None else ex.stage_devices), main_weights=(None if ex is None else ex.w),
                pool_lock=runner._draft_pool_lock,
            )

    def _mtp_round_future_map_sharding(self) -> Any:
        return None if self._executor is None else self._executor.primary_device

    def mtp_round_dispatch(self, inputs: Mapping[str, Any]) -> Any:
        import numpy as np
        prop_obj = self._require_mtp_proposer("mtp_round_dispatch")
        acc = [[int(t) for t in r] for r in inputs[MTP_INPUT_ACCEPTED_TOKENS]]
        tables = [[int(b) for b in r] for r in inputs[MTP_INPUT_DRAFT_BLOCK_TABLES]]
        kv_lens = [int(x) for x in inputs[MTP_INPUT_DRAFT_KV_LENS]]
        num_tokens = int(inputs[MTP_INPUT_NUM_TOKENS])
        raw_p = inputs[MTP_INPUT_PAIRED_HIDDENS]
        if type(raw_p) is mod_mtp.DevicePairedHiddens or mod_mtp._is_jax_array(raw_p):
            paired: Any = raw_p
        else:
            w = TensorPayload.from_wire(raw_p)
            w.validate()
            paired = mod_mtp.mtp_hidden_from_wire(w.data, list(w.shape))
        mm_kw = mod_mtp._resolve_commit_mm_kwargs(prop_obj, inputs, "commit_and_propose")
        res = prop_obj.commit_and_propose(acc, paired, tables, kv_lens, num_tokens, defer_ids=True, **mm_kw)
        if (req_slots := _m(inputs, MTP_INPUT_REQUEST_SLOTS)) is not None and (subst := self.token_substitutor) is not None and subst.enabled and res.draft_ids_device is not None:
            import jax
            sh, slots_raw = self._mtp_round_future_map_sharding(), np.asarray(req_slots, dtype=np.int32).reshape(-1)
            b_pad = decode_bucket_of(max(1, int(slots_raw.shape[0])), self.decode_buckets)
            slots_pad = np.full((b_pad,), -1, dtype=np.int32)
            slots_pad[: len(slots_raw)] = slots_raw[:b_pad]
            ids_upd = res.draft_ids_device
            sl_dev = jax.device_put(slots_pad, sh) if sh is not None else slots_pad
            if int(ids_upd.shape[0]) == b_pad:
                if sh is not None:
                    self.update_device_future_map(sl_dev, ids_upd, sharding_or_device=sh)
                else:
                    self.update_device_future_map(sl_dev, ids_upd)
        rf = rt_async.SpecRoundFuture(
            draft_ids_device=res.draft_ids_device, kv_lens_after=res.kv_lens_after,
            hidden_lens=res.hidden_lens or [len(r) for r in acc], hiddens=res.hiddens,
            last_hidden=res.last_hidden, step_hiddens=res.step_hiddens,
            skip_wire_hiddens=bool(_m(inputs, MTP_INPUT_SKIP_WIRE_HIDDENS, True)),
            batch=len(acc),
        )
        return rt_async.SpecDispatchResult(
            round_future=rf, batch=len(acc), num_tokens=num_tokens, device_hidden=res.last_hidden, device_tokens=res.draft_ids_device,
        )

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
        reuse = runner.reuse_cache if "reuse_cache" in dir(runner) else (ex._reuse_cache if "_reuse_cache" in dir(ex) else False)
        ex.owner_map = RequestOwnerMap(ex.kv.kv_shards, ex.kv.pages_per_rank, allow_lru_evict=not bool(reuse))


def run_boundary_split_forward(
    runner: Any,
    inputs: Mapping[str, Any],
    *,
    hidden_in: Any = None,
    all_decode: bool = False,
    chunk_stride: Optional[int] = None,
) -> Dict[str, Any]:
    del hidden_in, all_decode
    import numpy as np
    sl, cu, bts = list(inputs[INPUT_SEQ_LENS]), list(inputs[INPUT_CU_SEQLENS]), list(inputs[INPUT_BLOCK_TABLES])
    rids, toks, ps = rt_meta.explicit_row_request_ids(inputs), list(inputs[INPUT_TOKEN_IDS]), int(runner.kv_page_tokens)
    max_pref = int(runner._executor.prefill_contract.q_chunk) if runner._executor is not None else Q_CHUNK
    stride = max(ps, (int(chunk_stride) // max(1, ps)) * max(1, ps) if chunk_stride is not None else max_pref)
    cap_aux = bool(_m(inputs, INPUT_CAPTURE_AUX_HIDDEN, False))
    last_only = bool(_m(inputs, INPUT_LAST_TOKEN_ONLY, False)) and not cap_aux
    cyc, (mmf, _), mr, cbt = runner._gdn_state_cycle(), mod_mm.decode_mm_features(inputs), mod_mm.parse_mrope_positions(inputs, int(cu[-1])), _m(inputs, INPUT_CACHE_BLOCK_TABLES)
    h_ch: List[Any] = []
    a_ch: List[Any] = []
    dec = lambda w: rt_bf16.bf16_u16_to_f32(np.frombuffer(w[0], np.uint16).reshape(tuple(w[2])))
    for si, sl0 in enumerate(sl):
        c0, bt, rid = int(cu[si]), (list(bts[si]) if si < len(bts) else []), (None if rids is None else rids[si])
        sub_cbt = {k: [v[si]] for k, v in cbt.items() if type(v) in (list, tuple) and si < len(v)} if type(cbt) is dict else None
        for q0, q1, sc0, _ in plan_sequence_chunks(sl0, int(cu[si + 1]) - c0, stride):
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
            if runner.reuse_cache and cyc.last_plan is not None and (k := cyc.last_plan.keys[0]) is not None and (sc0 + q1 - q0) % ps == 0 and (rst := cyc.row_state(k)) is not None:
                _save_completed_page_ckpts(cyc, sc0, q1 - q0, bt, ps, rst, linear_bt=(_cbt_linear_raw_row(sub, 0, page_size=ps) or None))
    sel = [int(cu[i + 1]) - 1 for i in range(len(sl))]
    out: Dict[str, Any] = {"hidden_states": rt_bf16.encode_bf16_wire(np.concatenate(h_ch, 0)[sel] if last_only else np.concatenate(h_ch, 0))}
    if cap_aux and a_ch:
        out[AUX_HIDDEN_STATES_KEY] = rt_bf16.encode_bf16_wire(np.concatenate(a_ch, 0)[sel] if last_only else np.concatenate(a_ch, 0))
    return out


def _linear_bts_from_inputs(inputs: Mapping[str, Any], n_seqs: int, *, page_size: Optional[int] = None) -> Optional[List[List[Optional[int]]]]:
    cbt = _m(inputs, INPUT_CACHE_BLOCK_TABLES)
    if type(cbt) is dict and type(_m(cbt, "linear")) in (list, tuple):
        return [_cbt_linear_raw_row(inputs, i, page_size=page_size) for i in range(n_seqs)]
    return None


def _persist_reuse_checkpoints(
    cyc: GdnRequestStateCycle,
    inputs: Mapping[str, Any],
    out: SpmdForwardOutput,
    sl: Sequence[int],
    cu: Sequence[int],
    bts: Sequence[Sequence[int]],
    ps: int,
    sks: Sequence[Any],
) -> None:
    if out.page_taps is not None:
        records, tap_c, tap_r = out.page_taps
        if records:
            if any(rt_pd.is_jax_array(tap_c[li]) or rt_pd.is_jax_array(tap_r[li]) for li in range(cyc.num_layers)):
                jax, _, _ = w_sb.require_worker_jax()
                tap_c_host, tap_r_host = jax.device_get((tap_c, tap_r))
            else:
                tap_c_host, tap_r_host = tap_c, tap_r
            for slot_idx, full_prefix, lin_blk, end_kv in records:
                st_s = GdnStackStates.fresh(1, cyc.num_layers)
                for li in range(cyc.num_layers):
                    st_s.conv[li], st_s.recurrent[li] = tap_c_host[li][slot_idx : slot_idx + 1], tap_r_host[li][slot_idx : slot_idx + 1]
                cyc.save_prefix_checkpoint(full_prefix, st_s)
                cyc.save_linear_checkpoint(lin_blk, end_kv, st_s)
    if ps > 0:
        for i, k in enumerate(sks):
            end_kv = int(sl[i]) + (int(cu[i + 1]) - int(cu[i]))
            if k is not None and i < len(bts) and end_kv > 0 and end_kv % ps == 0 and (end_kv // ps) > (int(sl[i]) // ps):
                if (rst := cyc.row_state(k)) is not None:
                    lbt = _cbt_linear_raw_row(inputs, i, page_size=ps)
                    _save_completed_page_ckpts(cyc, sl[i], int(cu[i + 1]) - int(cu[i]), bts[i], ps, rst, linear_bt=(lbt or None))


class _DeviceOnlyAuxFuture(rt_async.MultiTensorFuture):
    def __init__(self, hidden: Any, aux: Any, *, lt_idx: Sequence[int], total_tokens: int) -> None:
        super().__init__(hidden, aux)
        self._lt_idx, self._total_tokens = [int(i) for i in lt_idx], int(total_tokens)

    def device_get(self) -> Any:
        import numpy as np
        with self._lock:
            if self._cached_hidden is not None:
                return self._cached_hidden
        host_h = rt_bf16.as_bf16_u16(self._hidden_fut.device_get())
        if self._lt_idx and self._total_tokens > (n_lt := len(self._lt_idx)):
            if int(host_h.shape[0]) < n_lt:
                raise ValueError(f"_DeviceOnlyAuxFuture rows {int(host_h.shape[0])} < lt_idx={n_lt}")
            exp = np.zeros((self._total_tokens, int(host_h.shape[1])), np.uint16)
            exp[np.asarray(self._lt_idx, np.int64)] = host_h[:n_lt]
            host_h = exp
        with self._lock:
            self._cached_hidden = host_h
            return host_h

    def aux_wire(self, total_tokens: int) -> None:
        del total_tokens
        return None


def _stored_gdn_row(cyc: GdnRequestStateCycle, gs: Any, idx: int) -> Any:
    if not bool(gs._is_spmd_stacked):
        return gs
    cs, rs = gs.conv_stack, gs.rec_stack
    ref = cs if cs is not None else rs
    if ref is not None and int(ref[0].shape[0]) <= 1 and int(gs.rows[idx]) == 0:
        return GdnStackStates(
            1, cyc.num_layers, list(cs) if cs is not None else [None] * cyc.num_layers, list(rs) if rs is not None else [None] * cyc.num_layers
        )
    return LazyGdnRow(gs, idx, cyc.num_layers)


def dispatch_qwen35_step(runner: Any, inputs: Mapping[str, Any], *, hidden_in: Any = None, all_decode: bool = False) -> Tuple[rt_async.MultiTensorFuture, Any, rt_async.ForwardMeta]:
    eff, tok_res = dict(inputs), None
    if runner.token_substitutor is not None and runner.token_substitutor.enabled and any(int(t) < 0 for t in eff[INPUT_TOKEN_IDS]):
        runner.ensure_future_token_map(runner._executor.primary_device if runner._executor is not None else None)
        tok_res = runner.resolve_device_input_ids
    sl, cu, bts, mode = list(eff[INPUT_SEQ_LENS]), list(eff[INPUT_CU_SEQLENS]), list(_m(eff, INPUT_BLOCK_TABLES, ())), str(_m(eff, INPUT_MODE, MODE_PREFILL))
    lin_bts = _linear_bts_from_inputs(eff, len(sl), page_size=runner.kv_page_tokens)
    if runner.reuse_cache and runner._gdn_cycle is not None:
        glock = runner._executor._gdn_pool_lock if (runner._executor is not None and "_gdn_pool_lock" in dir(runner._executor)) else nullcontext()
        with glock:
            invalidate_overwritten_blocks(runner._gdn_cycle, sl, cu, bts, runner.kv_page_tokens, linear_block_tables=lin_bts)
    tot = int(cu[-1])
    max_chunk = int(runner._executor.prefill_contract.q_chunk) if runner._executor is not None else Q_CHUNK
    need_split, split_stride = tot > max_chunk, max_chunk
    if hidden_in is None and not all_decode and runner.reuse_cache and runner._executor is not None and runner._executor._p_gdn > 0:
        ex = runner._executor
        ps = max(1, int(runner.kv_page_tokens))
        cp_s = max(1, int(ex.mode_cfg.prefill_cp_size))
        if need_split:
            if ex._reuse_tap_slots_explicit is not None or lin_bts:
                k_taps_max = ex.tap_slots_for_bucket((-(-max_chunk // cp_s)) * cp_s)
                if k_taps_max > 0:
                    split_stride = min(max_chunk, max(ps, k_taps_max * ps))
        elif lin_bts:
            tb = (-(-ex.step_exec.pick_prefill_bucket(max(1, tot)) // cp_s)) * cp_s
            k_taps = ex.tap_slots_for_bucket(tb)
            if k_taps > 0:
                from rtp_llm.tpu.worker.models.qwen35.exec_prefill import collect_page_tap_cands
                if len(collect_page_tap_cands(sl, cu, bts, lin_bts, ps)) > k_taps:
                    need_split = True
                    split_stride = min(max_chunk, max(ps, k_taps * ps))
    if hidden_in is None and not all_decode and need_split:
        import numpy as np
        import rtp_llm.tpu.worker.models.qwen35 as _q35_pkg

        sr = _q35_pkg.run_boundary_split_forward(runner, eff, chunk_stride=split_stride)
        dec_w = lambda w: rt_bf16.bf16_u16_to_f32(np.frombuffer(bytes(w[0]), np.uint16).reshape(tuple(w[2])))
        ha = dec_w(sr["hidden_states"])
        aa = dec_w(sr[AUX_HIDDEN_STATES_KEY]) if AUX_HIDDEN_STATES_KEY in sr else None
        return rt_async.MultiTensorFuture(ha, aa), None, rt_async.make_forward_meta(int(ha.shape[0]), int(ha.shape[0]), int(ha.shape[1]), mode=mode, num_seqs=len(sl))
    cyc = runner._gdn_state_cycle()
    inc = cyc.incoming(eff)
    runner._last_request_state_plan = cyc.last_plan
    mmf, mml = mod_mm.decode_mm_features(eff)
    mr = mod_mm.parse_mrope_positions(eff, tot)
    vl_kw = mod_mm.select_vl_kwargs(runner._run_executor, mm_features=mmf, mm_feature_locs=mml, mrope_positions=mr, all_decode=all_decode, seq_lens=sl, hidden_in=hidden_in)
    sks = [(k if k is not None else hk) for k, hk in zip(cyc.last_plan.keys, request_row_keys(eff))] if (cyc.last_plan is not None and len(cyc.last_plan.keys) == len(sl)) else request_row_keys(eff)
    cap_aux = bool(_m(eff, INPUT_CAPTURE_AUX_HIDDEN, False))
    last_only = (not all_decode) and bool(_m(eff, INPUT_LAST_TOKEN_ONLY, False))
    is_tv = bool(_m(eff, INPUT_IS_TARGET_VERIFY, False))
    out = runner._run_executor(
        list(eff[INPUT_TOKEN_IDS]), sl, cu, bts, all_decode=all_decode, gdn_states=inc,
        emit_pre_norm_hidden=cap_aux, hidden_in=hidden_in, seq_keys=sks, mode=mode,
        token_resolver=tok_res, linear_block_tables=lin_bts, last_only=last_only,
        is_target_verify=is_tv, gdn_cycle=cyc, **vl_kw,
    )
    cyc.outgoing(eff, out.gdn_states)
    if runner.reuse_cache and not is_tv and (runner._executor is None or runner._executor._pd_role != "decode"):
        _persist_reuse_checkpoints(cyc, eff, out, sl, cu, bts, runner.kv_page_tokens, sks)
    hid = out.hidden
    aux = out.pre_norm_hidden if (cap_aux and out.pre_norm_hidden is not None) else None
    n_rows = int(out.real_seqs) if all_decode else int(out.real_seqs if out.is_last_only else out.real_tokens)
    if all_decode and len(sl) > 0 and runner._executor is not None and runner.stage_last and runner._dec_lm_vh is not None:
        runner.update_future_map_greedy(hid, runner._dec_lm_vh, eff, len(sl), sharding_or_device=runner._executor.primary_device)
    want_lm, want_sm = bool(_m(eff, INPUT_COMPUTE_LM_HEAD, False)), bool(_m(eff, INPUT_RETURN_SAMPLED_TOKENS, False))
    if (not all_decode) and out.is_last_only and cap_aux and out.pre_norm_bf16_bucket is not None and bool(_m(eff, INPUT_CACHE_DEVICE_HIDDEN)) and not (want_lm or want_sm):
        lt_idx = rt_meta.last_token_indices({**eff, INPUT_CAPTURE_AUX_HIDDEN: False}, tot)
        return (
            _DeviceOnlyAuxFuture(hid, out.pre_norm_bf16_bucket, lt_idx=lt_idx, total_tokens=tot),
            out.gdn_states, rt_async.make_forward_meta(tot, tot, int(hid.shape[1]), mode=mode, num_seqs=len(sl)),
        )
    if (want_lm or want_sm) and runner.stage_last and runner._dec_lm_vh is not None:
        return (
            dispatch_qwen35_lm_head(runner, hid, aux, eff, sl, cu, tot, mode, is_tv, all_decode, bool(out.is_last_only)),
            out.gdn_states, rt_async.make_forward_meta(n_rows, int(hid.shape[0]), int(hid.shape[1]), mode=mode, num_seqs=len(sl)),
        )
    return rt_async.MultiTensorFuture(hid, aux), out.gdn_states, rt_async.make_forward_meta(n_rows, int(hid.shape[0]), int(hid.shape[1]), mode=mode, num_seqs=len(sl))


class _BucketedSpecCache(rt_asp.DeviceSpecStateCache):
    def resolve_spec_inputs(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        out, prefer_aux = dict(inputs), bool(_m(inputs, MTP_INPUT_USE_AUX_HIDDEN, True))
        if (p_hdl := _m(out, MTP_INPUT_PAIRED_HIDDENS_HANDLE)) is not None and _m(out, MTP_INPUT_PAIRED_HIDDENS) is None:
            if (entry := self.get(int(p_hdl))) is None:
                raise KeyError(f"device_hidden_handle {p_hdl} not found in DeviceSpecStateCache")
            raw = entry.aux if (prefer_aux and entry.aux is not None) else entry.hidden
            if raw is None:
                raise KeyError(f"device_hidden_handle {p_hdl} has no cached hidden/aux tensor")
            out[MTP_INPUT_PAIRED_HIDDENS] = mod_mtp.DevicePairedHiddens(
                rt_asp._concat_device_aux(raw), rows=_m(out, MTP_INPUT_PAIRED_HIDDEN_ROWS),
            )
        if (s_hdl := _m(out, MTP_INPUT_SEED_HIDDENS_HANDLE)) is not None and _m(out, MTP_INPUT_SEED_HIDDENS) is None:
            out[MTP_INPUT_SEED_HIDDENS] = self.get_device_tensor(int(s_hdl), prefer_aux=prefer_aux, rows=_m(out, MTP_INPUT_PAIRED_HIDDEN_ROWS))
        return out


class Qwen35Runner(Qwen35PdKvWireMixin, Qwen35MtpMixin, TpuSpmdRunner):
    name, supports_mixed_pd_step, supports_copy_blocks = "qwen35_runner", True, True
    supports_concurrent_kv_io, forwards_wait_for_completion, handles_wait_for_completion = True, True, True
    supports_device_lm_head, supports_device_sampling = True, True

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self._draft_pool_lock = threading.RLock()
        self.qwen35_config = self.stage_selection = self.mode_cfg = self.mtp_num_blocks = self.state_slots = self.state_compact = self.state_pool_bytes = self.kv_num_blocks = self.draft_num_blocks = self._executor = self.kv = self._gdn_cycle = self._last_request_state_plan = self._dec_lm_vh = None
        self.loaded_layers: List[int] = []
        self._cudagraph_warmed: List[int] = []
        self.decode_buckets, self.stage_first, self.stage_last, self.decode_jit = DEFAULT_DECODE_BUCKETS, True, True, True
        self.tp_size, self.kv_page_tokens, self.mtp_enabled, self.reuse_cache, self._plan_ready = 1, DEFAULT_KV_PAGE_TOKENS, False, False, False

    def init_plan(self) -> None:
        cfg = self.config
        if not (mp := str(_m(cfg, "model_path", "") or "").strip()):
            raise Qwen35ConfigError("Qwen35Runner requires model_path")
        self.qwen35_config = Qwen35Config.from_dir(mp)
        self.stage_selection = resolve_pp_stage(cfg, self.qwen35_config.num_hidden_layers)
        self.loaded_layers = self.stage_selection.loaded_layers()
        self.stage_first, self.stage_last = self.stage_selection.is_first_stage, self.stage_selection.is_last_stage
        self.layers, self.is_first_stage, self.is_last_stage = tuple(self.loaded_layers), self.stage_first, self.stage_last
        self.mode_cfg = resolve_runner_mode(cfg, self.qwen35_config)
        self.tp_size = max(self.mode_cfg.prefill_tp_size, self.mode_cfg.decode_tp_size, max(1, int(_m(cfg, "tp_size") or 1)))
        if self.tp_size > 1:
            check_qwen35_tp_alignment(self.qwen35_config, self.tp_size)
        self.decode_jit = decode_jit_enabled(cfg)
        self.decode_buckets = resolve_decode_buckets(cfg, dp_size=self.mode_cfg.decode_dp_size)
        self.mtp_num_blocks = mod_mtp.parse_draft_pool_config(cfg)
        self.mtp_enabled = bool(self.qwen35_config.mtp_num_hidden_layers > 0 and self.mtp_num_blocks is not None)
        self._parse_pools()
        self.reuse_cache = bool(rt_meta.resolve_flag(cfg, "reuse_cache", default=False).value)
        rw = max(2, int(_m(cfg, "gen_num_per_cycle") or (self.qwen35_config.mtp_num_hidden_layers + 1))) if self.mtp_enabled else 1
        cap = max(64, int(self.state_slots or 64))
        self._init_async_runner(cfg, chain_name="qwen35_async_chain", capacity=cap, row_width=rw, reset_fn=lambda ids: on_qwen35_async_reset(self, ids))
        if self.async_chain is not None:
            sc = _BucketedSpecCache(self.async_chain._spec_cache._max_entries)
            self.async_chain._spec_cache = self.spec_cache = sc
        self._plan_ready = True

    def _parse_pools(self) -> None:
        raw = _m(self.config, "pools")
        if type(raw) is not dict:
            raise ValueError(f"pools 须为 dict，got {type(raw).__name__}")
        if unk := sorted(set(raw) - {TAG_GDN_STATE, TAG_FULL_ATTN_KV, TAG_DRAFT_KV}):
            raise ValueError(f"pools 未知 tag {unk}")
        if (st := _m(raw, TAG_GDN_STATE)) is None:
            raise ValueError(f"pools 缺 {TAG_GDN_STATE!r}")
        self.state_slots, self.state_compact = mamba_budget.resolve_state_slots(TAG_GDN_STATE, st if type(st) is dict else {"slots": st})
        if (kv := _m(raw, TAG_FULL_ATTN_KV)) is None:
            raise ValueError(f"pools 缺 {TAG_FULL_ATTN_KV!r}")
        kvd, dr = (kv if type(kv) is dict else {"num_blocks": kv}), _m(raw, TAG_DRAFT_KV)
        self.kv_num_blocks = rt_rb.positive_pool_field(TAG_FULL_ATTN_KV, "num_blocks", _m(kvd, "num_blocks"))
        self.kv_page_tokens = self.page_size = rt_rb.positive_pool_field(TAG_FULL_ATTN_KV, "page_size", _m(kvd, "page_size"), DEFAULT_KV_PAGE_TOKENS)
        self.draft_num_blocks = (
            rt_rb.positive_pool_field(TAG_DRAFT_KV, "num_blocks", (_m(dr, "num_blocks") if type(dr) is dict else dr))
            if (dr is not None and self.mtp_enabled) else (self.mtp_num_blocks if self.mtp_enabled else None)
        )
        self.state_pool_bytes = self.qwen35_config.state_pool_bytes(self.state_slots)

    def init(self) -> None:
        if not self._plan_ready:
            self.init_plan()
        self._init_device()

    def _init_device(self) -> None:
        w_sb.require_worker_jax()
        mc, cfg, stage, mp = self.mode_cfg, self.qwen35_config, self.stage_selection, str(_m(self.config, "model_path", ""))
        kv_sh = max(1, int(mc.decode_dp_size if mc.uses_dp else mc.prefill_cp_size)) if (mc.uses_dp or mc.uses_cp) else 1
        fixed_pps = resolve_fixed_pages_per_seq(cfg, self.kv_num_blocks // kv_sh, self.kv_page_tokens, self.config)
        self._arm_compile_cache(model_dir=mp, buckets=self.decode_buckets, pages_per_seq=fixed_pps, num_layers=len(self.loaded_layers), page_size=self.kv_page_tokens, num_pages=self.kv_num_blocks, cfg_map=self.config)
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
        prefill_jit_on = bool(rt_meta.resolve_flag(self.config, "prefill_jit", default=True, env_key="TPU_QWEN35_PREFILL_JIT").value)
        cg_on = bool(_m(self.config, "enable_cuda_graph", False))
        pd_role = str(_m(self.config, "pd_role") or "").strip().lower()
        pre_b = self._executor._prefill_buckets if (prefill_jit_on and (pd_role != "decode" or self.mtp_enabled)) else ()
        dec_b = self.decode_buckets if ((cg_on or (pd_role == "decode" and decode_jit_enabled(self.config))) and pd_role != "prefill") else ()
        if self.mtp_enabled and self._executor is not None:
            self._executor._warmup_capture_aux = True
        if pre_b or dec_b:
            self._executor.precompile_buckets(
                pre_b, dec_b, pps=self._executor.pages_per_seq, workers=self._executor.precompile_workers
            )
            if cg_on:
                self._cudagraph_warmed = list(self._executor.warmed_decode_buckets)
        if self.stage_last and pd_role == "prefill" and self.mtp_enabled and self._mtp_proposer is not None:
            pre_bks = tuple(sorted(set(self._executor._prefill_buckets)))
            self._mtp_proposer.prewarm_commit(
                batch_buckets=(1, 4, 16), tok_buckets=tuple(sorted({32, 128, *pre_bks, 2 * max(pre_bks)})), src_row_buckets=pre_bks,
            )
        if self.stage_last and pd_role != "prefill" and self.decode_buckets:
            _, _, jnp = w_sb.require_worker_jax()
            vq_b = {bb * q_v for bb in self.decode_buckets for q_v in self._executor._warmed_verify_qs} if self._executor is not None else set()
            res_b = tuple(sorted(set(self.decode_buckets) | set(self._executor._prefill_buckets) | vq_b))
            act_dt = (jnp.bfloat16 if (self._dec_lm_vh is not None and self._dec_lm_vh.dtype in (jnp.bfloat16, jnp.uint16)) else jnp.float32,)
            self.prewarm_sampling_and_future_map(
                self.decode_buckets, lm_head=self._dec_lm_vh, sharding_or_device=self._executor.primary_device,
                resolve_buckets=res_b, warm_rows=self.mtp_enabled, prewarm_pad_rows=False, hidden_dtypes=act_dt,
            )
            if self.mtp_enabled and self._mtp_proposer is not None:
                rw = max(2, int(_m(self.config, "gen_num_per_cycle") or (self.qwen35_config.mtp_num_hidden_layers + 1)))
                self._mtp_proposer.prewarm(
                    batch_buckets=self.decode_buckets, num_tokens=rw, src_row_buckets=res_b, pps_hint=self._executor.pages_per_seq,
                )
        if self.stage_last and self._dec_lm_vh is not None and (self.supports_device_lm_head or self.supports_device_sampling):
            prewarm_qwen35_lm_head(self, pd_role)
        if self._executor is not None and self.kv is not None:
            klock = self.kv._io_lock if "_io_lock" in dir(self.kv) else nullcontext()
            with klock, self._draft_lock():
                prewarm_full_kv_wire(self.kv, draft_pool=(None if self._mtp_proposer is None else self._mtp_proposer.pool))
            prewarm_kv_migrate(self.kv)
        if self._executor is not None and self._executor._p_gdn > 0 and dec_b:
            self._executor.prewarm_gdn_pool_decode(dec_b, self._executor._warmed_verify_qs, cfg_map=self.config)

    def _make_gdn_cycle(self) -> GdnRequestStateCycle:
        jax, _, jnp = w_sb.require_worker_jax()
        ex = self._executor
        g_lays = tuple(ex.stage_gdn_layers) if ex is not None else tuple(self.qwen35_config.gdn_layers)
        t_dev, rep_sh = (None if ex is None else ex.primary_device), (None if ex is None else ex._rep_dec)
        def _cat(xs: Any, axis: int = 0) -> Any:
            tgt = rep_sh if rep_sh is not None else t_dev
            if tgt is None:
                return jnp.concatenate([jnp.asarray(x) for x in xs], axis=axis)
            return jnp.concatenate([jnp.asarray(x) if not rt_mesh._is_host_array(x) else jax.device_put(jnp.asarray(x), tgt) for x in xs], axis=axis)
        offload_host = str(_m(self.config, "pd_role") or "").strip().lower() == "prefill"
        return GdnRequestStateCycle(
            self.state_slots, len(g_lays), _cat, jnp.zeros,
            allow_unseen_decode=bool(_m(self.config, "allow_unseen_decode_state", False)),
            reuse_cache=self.reuse_cache, page_size=self.kv_page_tokens, gdn_layers=g_lays,
            offload_to_host=offload_host,
            max_prefix_checkpoints=max(256, int(self.kv_num_blocks or 0)),
        )

    def _gdn_state_cycle(self) -> GdnRequestStateCycle:
        if self._gdn_cycle is None:
            self._gdn_cycle = self._make_gdn_cycle()
        return self._gdn_cycle

    def state(self) -> Dict[str, Any]:
        extra: Dict[str, Any] = {
            "plan_ready": self._plan_ready, "mtp_enabled": self.mtp_enabled, "reuse_cache": bool(self.reuse_cache),
            "supports_device_lm_head": self.supports_device_lm_head, "supports_device_sampling": self.supports_device_sampling,
            "faces": [dict(f) for f in FACES], "pending": [p.as_dict() for p in PENDING],
        }
        if self.qwen35_config is not None:
            extra.update({"config": self.qwen35_config.summary(), "loaded_layers": list(self.loaded_layers), "stage_first": self.stage_first, "stage_last": self.stage_last, "memory": self.qwen35_config.memory_summary()})
        if self.tp_size > 1:
            extra["tp_size"] = self.tp_size
        if self.mode_cfg is not None:
            extra["parallel"] = self.mode_cfg.summary()
            for k in ("pp_size", "dp_size", "cp_size", "ep_size", "tp_size"):
                if _m(extra["parallel"], k, 1) > 1:
                    extra[k] = extra["parallel"][k]
        if self.state_slots is not None:
            dt_info: Dict[str, Any] = {}
            if self.qwen35_config is not None:
                _, _, sdt, cdt = self._linear_geom()
                dt_info = {"ssm_state_dtype": sdt, "conv_state_dtype": cdt}
            extra["pools"] = {
                TAG_GDN_STATE: {"slots": self.state_slots, "bytes": self.state_pool_bytes, **dt_info, **({"compact": dict(self.state_compact)} if self.state_compact is not None else {})},
                TAG_FULL_ATTN_KV: {"num_blocks": self.kv_num_blocks, "page_tokens": self.kv_page_tokens},
                **({TAG_DRAFT_KV: {"num_blocks": self.draft_num_blocks, "page_tokens": self.kv_page_tokens}} if self.draft_num_blocks is not None else {}),
            }
        self._mtp_state_extras(extra)
        if self._executor is not None:
            extra["kv_pool"], extra["stage_executor"] = self._executor.kv.state_summary(), self._executor.state_summary()
        if self._gdn_cycle is not None:
            extra["gdn_state_isolation"] = self._gdn_cycle.state_summary()
        cc_on = self._compile_cache is not None and bool(_m(self._compile_cache.stats(), "enabled", False))
        extra.update({
            "cudagraph_warmup": {"enabled": bool(_m(self.config, "enable_cuda_graph", False)), "warmed": list(self._cudagraph_warmed)},
            "aot_dispatch": _m(_m(extra, "stage_executor", {}), "aot", {"enabled": False}),
        })
        out = self.base_state_panel(extra)
        out["compile_cache"] = {"enabled": cc_on, "armed": cc_on}
        return out

    def copy_blocks(
        self, source_blocks: Sequence[int], target_blocks: Sequence[int], layers: Optional[Sequence[int]] = None, *, tag: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.qwen35_config is None or self._executor is None or self.kv is None:
            raise RuntimeError("Qwen35Runner executor not initialized")
        srcs, dsts = rt_kv.norm_block_indices(list(source_blocks), "source_blocks"), rt_kv.norm_block_indices(list(target_blocks), "target_blocks")
        if len(srcs) != len(dsts):
            raise ValueError(f"source_blocks len {len(srcs)} != target_blocks len {len(dsts)}")
        if len(set(dsts)) != len(dsts):
            raise ValueError(f"target_blocks must be unique, got {dsts!r}")
        full_owned, gdn_owned = tuple(self._executor.stage_full_attn_layers), tuple(self._executor.stage_gdn_layers)
        all_owned = tuple(sorted(set(full_owned) | set(gdn_owned)))
        if tag is not None:
            base, _, _, _ = parse_qwen35_wire_tag(tag)
            if base == "full":
                sel_full, sel_gdn, sel_draft = tuple(rt_pd.validate_layer_indices(layers, full_owned, base)), (), False
            elif base == "linear":
                sel_full, sel_gdn, sel_draft = (), tuple(rt_pd.validate_layer_indices(layers, gdn_owned, base)), False
            else:
                rt_pd.validate_layer_indices(layers, (0,), base)
                sel_full, sel_gdn, sel_draft = (), (), True
        elif layers is None:
            sel_full, sel_gdn, sel_draft = full_owned, gdn_owned, False
        else:
            req_l = rt_pd.validate_layer_indices(layers, all_owned, "qwen35")
            full_s, gdn_s = set(full_owned), set(gdn_owned)
            sel_full = tuple(l for l in req_l if l in full_s)
            sel_gdn = tuple(l for l in req_l if l in gdn_s)
            sel_draft = False
            if not sel_full and not sel_gdn:
                raise ValueError("copy_blocks layers selected neither full nor linear layers")
        if sel_full:
            cap_f = int(self.kv.num_blocks)
            for b in (*srcs, *dsts):
                if not 0 <= int(b) < cap_f:
                    raise ValueError(f"full block {b} out of range [0, {cap_f})")
        if sel_gdn:
            cap_g = int(self.state_slots or 0)
            for b in (*srcs, *dsts):
                if not 0 <= int(b) < cap_g:
                    raise ValueError(f"linear block {b} out of range [0, {cap_g})")
        if sel_draft:
            dp = self._req_draft_pool()
            cap_d = int(dp.num_pages)
            for b in (*srcs, *dsts):
                if not 0 <= int(b) < cap_d:
                    raise ValueError(f"draft_kv block {b} out of range [0, {cap_d})")
        if not srcs:
            return {"copied_blocks": 0, "completed": True}
        if sel_full:
            om = self._executor.owner_map
            prot = tuple(dict.fromkeys([*srcs, *dsts]))
            lyr_idxs = [self.kv.layer_indices.index(l) for l in sel_full]
            if self.kv.kv_shards > 1:
                _copy_spmd_full_blocks(self.kv, om, srcs, dsts, lyr_idxs, prot)
            else:
                with (self.kv._io_lock if "_io_lock" in dir(self.kv) else nullcontext()):
                    view = _KvWireView(self.kv, om, prot)
                    rt_kv.copy_spmd_blocks(view, srcs, dsts, lyr_idxs)
            if self._gdn_cycle is not None:
                with (self._executor._gdn_pool_lock if "_gdn_pool_lock" in dir(self._executor) else nullcontext()):
                    self._gdn_cycle.invalidate_blocks(dsts)
        if sel_gdn:
            with (self._executor._gdn_pool_lock if "_gdn_pool_lock" in dir(self._executor) else nullcontext()):
                self._gdn_state_cycle().copy_linear_blocks(srcs, dsts, sel_gdn)
        if sel_draft:
            import jax
            import numpy as np

            dp = self._req_draft_pool()
            idx_s, idx_d = np.asarray(srcs, np.int32), np.asarray(dsts, np.int32)
            with self._draft_lock():
                dp.kv_pages = jax.jit(lambda a, si, di: a.at[di].set(a[si]), donate_argnums=(0,), out_shardings=dp.kv_pages.sharding)(dp.kv_pages, idx_s, idx_d)
        return {"copied_blocks": len(srcs), "completed": True}

    def free_blocks(self, block_ids: Sequence[int], *, tag: Optional[str] = None) -> int:
        ids = [int(b) for b in block_ids if int(b) >= 0]
        if not ids:
            return 0
        cyc, om = self._gdn_cycle, (None if self._executor is None else self._executor.owner_map)
        glock = self._executor._gdn_pool_lock if (self._executor is not None and "_gdn_pool_lock" in dir(self._executor)) else nullcontext()
        if tag is not None and parse_qwen35_wire_tag(tag)[0] == "linear":
            with glock:
                return cyc.invalidate_blocks((), linear_blocks=ids) if cyc is not None else 0
        klock = self.kv._io_lock if (self.kv is not None and "_io_lock" in dir(self.kv)) else nullcontext()
        with klock:
            freed = om.release_blocks(ids) if om is not None else 0
        with glock:
            inv = cyc.invalidate_blocks(ids) if cyc is not None else 0
        return int(freed + inv)

    def release_request(self, request_id: int) -> bool:
        rid, cyc = int(request_id), self._gdn_cycle
        glock = self._executor._gdn_pool_lock if (self._executor is not None and "_gdn_pool_lock" in dir(self._executor)) else nullcontext()
        with glock:
            ok = cyc.release_request(rid) if cyc is not None else False
        om = None if self._executor is None else self._executor.owner_map
        if om is not None:
            klock = self.kv._io_lock if (self.kv is not None and "_io_lock" in dir(self.kv)) else nullcontext()
            with klock:
                keys = (("rid", rid), rt_meta.rid_key(rid), ("blk", rid))
                rel_blks = om.blocks_for_keys(keys)
                for rk in keys:
                    ok = om.release_key(rk) | ok
                if drop := (rel_blks - om.live_blocks()):
                    om.release_blocks(sorted(drop))
        return bool(ok)

    def _validate_inputs(self, inputs: Mapping[str, Any]) -> Tuple[int, bool]:
        sl, cu = list(_m(inputs, INPUT_SEQ_LENS, ())), list(_m(inputs, INPUT_CU_SEQLENS, ()))
        if len(cu) != len(sl) + 1:
            raise ValueError(f"cu_seqlens {len(cu)} != len(seq_lens)+1 ({len(sl) + 1})")
        is_dec = str(_m(inputs, INPUT_MODE, MODE_PREFILL)) == MODE_DECODE and not bool(_m(inputs, INPUT_IS_TARGET_VERIFY, False)) and int(cu[-1]) == len(sl)
        return int(cu[-1]), is_dec

    def _run_executor(
        self, token_ids: List[int], seq_lens: List[int], cu_q: List[int], block_tables: List[List[int]], *,
        all_decode: bool = False, gdn_states: Any = None, emit_pre_norm_hidden: bool = False, hidden_in: Any = None,
        seq_keys: Any = None, mode: Optional[str] = None, mm_features: Any = None, mm_feature_locs: Any = None,
        mrope_positions: Any = None, token_resolver: Optional[Callable[[Any], Any]] = None,
        linear_block_tables: Optional[Sequence[Sequence[Optional[int]]]] = None, last_only: bool = False,
        is_target_verify: bool = False, gdn_cycle: Any = None,
    ) -> SpmdForwardOutput:
        if self._executor is None:
            raise RuntimeError("Qwen35Runner executor not initialized")
        return self._executor.forward(
            token_ids, seq_lens, cu_q, block_tables, all_decode=all_decode, gdn_states=gdn_states,
            emit_pre_norm_hidden=emit_pre_norm_hidden, cfg_map=self.config, hidden_in=hidden_in, seq_keys=seq_keys,
            mode=mode, mm_features=mm_features, mm_feature_locs=mm_feature_locs, mrope_positions=mrope_positions,
            token_resolver=token_resolver, linear_block_tables=linear_block_tables, last_only=last_only,
            is_target_verify=is_target_verify, gdn_cycle=gdn_cycle,
        )

    def _dispatch_layers(self, inputs: Mapping[str, Any], *, hidden_in: Any = None) -> Dict[str, Any]:
        _, all_dec = self._validate_inputs(inputs)
        cycle = self._gdn_state_cycle()
        incoming = cycle.incoming(inputs)
        sl, cu, bts = list(inputs[INPUT_SEQ_LENS]), list(inputs[INPUT_CU_SEQLENS]), list(_m(inputs, INPUT_BLOCK_TABLES, ()))
        lin_bts = _linear_bts_from_inputs(inputs, len(sl), page_size=self.kv_page_tokens)
        mmf, mml = mod_mm.decode_mm_features(inputs)
        mr = mod_mm.parse_mrope_positions(inputs, int(cu[-1]))
        vl_kw = mod_mm.select_vl_kwargs(self._run_executor, mm_features=mmf, mm_feature_locs=mml, mrope_positions=mr, all_decode=all_dec, seq_lens=sl, hidden_in=hidden_in)
        sks = [(k if k is not None else hk) for k, hk in zip(cycle.last_plan.keys, request_row_keys(inputs))] if (cycle.last_plan is not None and len(cycle.last_plan.keys) == len(sl)) else request_row_keys(inputs)
        cap_aux = bool(_m(inputs, INPUT_CAPTURE_AUX_HIDDEN, False))
        last_only = (not all_dec) and bool(_m(inputs, INPUT_LAST_TOKEN_ONLY, False))
        is_tv = bool(_m(inputs, INPUT_IS_TARGET_VERIFY, False))
        out = self._run_executor(
            list(inputs[INPUT_TOKEN_IDS]), sl, cu, bts, all_decode=all_dec, gdn_states=incoming,
            emit_pre_norm_hidden=cap_aux, hidden_in=hidden_in, seq_keys=sks, mode=str(_m(inputs, INPUT_MODE, MODE_PREFILL)),
            linear_block_tables=lin_bts, last_only=last_only, is_target_verify=is_tv, gdn_cycle=cycle, **vl_kw,
        )
        cycle.outgoing(inputs, out.gdn_states)
        if self.reuse_cache and not is_tv and (self._executor is None or self._executor._pd_role != "decode"):
            _persist_reuse_checkpoints(cycle, inputs, out, sl, cu, bts, self.kv_page_tokens, sks)
        jax_m = w_sb.require_worker_jax()[0]
        n_rows = int(out.real_seqs if (all_dec or out.is_last_only) else out.real_tokens)
        host_h = rt_mesh.to_host_np(jax_m, out.hidden)
        resp: Dict[str, Any] = {"hidden_states": rt_bf16.hidden_to_wire(host_h, n_rows)}
        if cap_aux and out.pre_norm_hidden is not None:
            host_a = rt_mesh.to_host_np(jax_m, out.pre_norm_hidden)
            resp[AUX_HIDDEN_STATES_KEY] = rt_bf16.hidden_to_wire(host_a, n_rows)
        return resp

    def _dispatch_step(self, inputs: Mapping[str, Any]) -> Tuple[Any, Any, rt_async.ForwardMeta]:
        _, all_dec = self._validate_inputs(inputs)
        fut, _, meta = dispatch_qwen35_step(self, inputs, all_decode=all_dec)
        return fut, None, meta

    def forward_stage(self, hidden_or_inputs: Any, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        req = dict(hidden_or_inputs if inputs is None else inputs)
        hr = _m(req, "hidden_states") if inputs is None else hidden_or_inputs
        h_in = None if hr is None else (rt_bf16.wire_to_jax(hr, self._executor.primary_device) if type(hr) is tuple else hr)
        _, all_dec = self._validate_inputs(req)
        fut, _, meta = dispatch_qwen35_step(self, req, hidden_in=h_in, all_decode=all_dec)
        return self.forward_materialize(fut, meta)


def runner_factory(config: Dict[str, Any]) -> Qwen35Runner:
    return Qwen35Runner(config)
