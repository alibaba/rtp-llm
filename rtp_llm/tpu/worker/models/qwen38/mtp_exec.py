# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next compiled MTP proposer (NVFP4/FP8 EP, MM commit, 1D YaRN RoPE, multi-host, p=5)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.modules.base import linear as lin_mod, multimodal, norms, rope as rope_mod, sampling as mod_sampling
from rtp_llm.tpu.worker.modules.hybrid import hyper_conn
from rtp_llm.tpu.worker.modules.speculative import mtp as mtp_mod
from rtp_llm.tpu.worker.runtime import aot_compile, batch_meta, layer_compile, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import quant_bind, safetensors_io as stio, spec_bind

from . import batch_types as qbt, config as qcfg, pools_store, qsa_ops, weight_patterns as qwp, weights_pools as qwl

__all__ = [
    "DeviceQsaPools", "DraftDevSeq", "MTP_SEGMENT_JIT_CONFIG_KEY", "MtpDeviceError", "MtpSegmentJitError",
    "Qwen38MtpFace", "TAG_DRAFT_KV", "_BUCKETS", "_DP_AXIS", "_PPS_GRAIN", "_Q_BUCKETS", "_load_mtp_weights",
    "_mtp_step_core", "arm_mtp_if_gated", "load_mtp_face_for_runner", "resolve_mtp_segment_jit",
]

MTP_SEGMENT_JIT_CONFIG_KEY = "qwen38_mtp_segment_jit"
_MTP_JIT_KEY, _DP_AXIS, TAG_DRAFT_KV = "mtp_jit", "b", "draft_kv"
_BUCKETS, _Q_BUCKETS, _PPS_GRAIN, _NEG, _ATOL = (1, 2, 4, 8, 16, 32, 64), (1, 2, 4, 6, 8, 16), 8, -1e9, -1e8


class MtpDeviceError(ValueError):
    """Fail-fast MTP device geometry or draft state error."""


class MtpSegmentJitError(RuntimeError):
    """Fail-fast MTP segment-JIT gate configuration error."""


@dataclass
class DraftDevSeq:
    kv_len: int
    raws: Any = field(default=None)


class DeviceQsaPools:
    def __init__(
        self, num_pages: int, page_tokens: int, kv_heads: int, head_dim: int, indexer_head_dim: int,
        compress_ratio: int, xp: Any = None, *, arrays: Optional[List[Any]] = None,
    ) -> None:
        if min(num_pages, page_tokens, kv_heads, head_dim, indexer_head_dim, compress_ratio) < 1 or page_tokens % compress_ratio:
            raise MtpDeviceError("invalid draft pool geometry")
        self.num_pages, self.page_tokens = int(num_pages), int(page_tokens)
        self.compress_ratio, self.page_blocks = int(compress_ratio), int(page_tokens) // int(compress_ratio)
        self.xp = qbt._np() if xp is None else xp
        if arrays is not None:
            self._ref = arrays
        else:
            k_arr = self.xp.zeros((self.num_pages, self.page_tokens, int(kv_heads), int(head_dim)), self.xp.float32)
            self._ref = [k_arr, self.xp.zeros_like(k_arr), self.xp.zeros((self.num_pages, self.page_blocks, int(indexer_head_dim)), self.xp.float32)]

    k = property(lambda s: s._ref[0], lambda s, v: s._ref.__setitem__(0, v))
    v = property(lambda s: s._ref[1], lambda s, v: s._ref.__setitem__(1, v))
    blocks = property(lambda s: s._ref[2], lambda s, v: s._ref.__setitem__(2, v))


def resolve_mtp_segment_jit(
    cfg_map: Optional[Mapping[str, Any]], *, device_on: bool, mtp_enabled: bool, segment_jit_on: bool,
) -> bool:
    jit_on = batch_meta.resolve_flag(cfg_map, _MTP_JIT_KEY, default=False).value
    if jit_on and not device_on:
        raise RuntimeError("mtp_jit requires mtp_device=True")
    if not batch_meta.resolve_flag(cfg_map, MTP_SEGMENT_JIT_CONFIG_KEY, default=False).value:
        return False
    if not mtp_enabled or not device_on or not segment_jit_on or (cfg_map is not None and cfg_map.get(_MTP_JIT_KEY) is not None and not jit_on):
        raise MtpSegmentJitError(f"{MTP_SEGMENT_JIT_CONFIG_KEY} invalid gate combination")
    return True


def _mtp_layout(b: int, q: int, pps: int) -> Tuple[int, ...]:
    bq = b * q
    tail = 2 * bq + 2 * b + b * pps
    return (0, bq, 2 * bq, 2 * bq + b, 2 * bq + 2 * b, tail, tail + 1, tail + 2)


def _pack_mtp_meta(
    b: int, q: int, pps: int, ids: Sequence[int], pos: Sequence[int], kv_lens: Sequence[int],
    q_lens: Sequence[int], block_tables: Sequence[Sequence[int]], freeze: int, pad_page: int,
) -> Any:
    np, n = qbt._np(), len(kv_lens)
    _, o_pos, o_kvl, o_ql, o_pi, o_fl, _, total = _mtp_layout(b, q, pps)
    meta, pi = np.zeros(total, np.int32), np.full(b * pps, int(pad_page), np.int32)
    meta[: n * q], meta[o_pos : o_pos + n * q], meta[o_kvl : o_kvl + n], meta[o_ql : o_ql + n] = ids, pos, kv_lens, q_lens
    for i, pages in enumerate(block_tables):
        take = min(len(pages), pps)
        pi[i * pps : i * pps + take] = [int(p) for p in pages[:take]]
    meta[o_pi : o_pi + b * pps], meta[o_fl], meta[o_fl + 1] = pi, int(freeze), int(pad_page)
    return meta


def _hc_obj(d: Mapping[str, Any]) -> qbt.HyperConnectionWeights:
    return qbt.HyperConnectionWeights(d["hc_norm"], d["mix_down"], d["mix_up"], None if int(d["block_inject"].shape[0]) == 0 else d["block_inject"])


def _rebuild_jw(jw_rb: Any, jw_s: Sequence[Any], ep_idxs: Set[int]) -> Dict[str, Any]:
    return jw_rb([jw_s[i].reshape(jw_s[i].shape[1:]) if i in ep_idxs else jw_s[i] for i in range(len(jw_s))])


def _merge_pools(lax: Any, n: int, old_ps: Sequence[Any], new_ps: Sequence[Any]) -> List[Any]:
    return [lax.psum(pn - po, _DP_AXIS) + po for po, pn in zip(old_ps, new_ps)] if n > 1 else list(new_ps)


def _mtp_step_core(
    jax: Any, lax: Any, jnp: Any, cfg: qcfg.Qwen38FlashNextConfig, jw: Dict[str, Any], meta: Any, multi: Any,
    topk_buf: Any, pools: Sequence[Any], *, bucket: int, q: int, pps: int, gmm_fn: Any, ep_axis: str, ep_size: int,
    mm_embeds: Any = None, mm_mask: Any = None,
) -> Tuple[Any, ...]:
    b, qq, pp = int(bucket), int(q), int(pps)
    _, o_pos, o_kvl, o_ql, o_pi, o_fl, _, _ = _mtp_layout(b, qq, pp)
    ids, pos, kvl, qlen = meta[: b * qq], meta[o_pos : o_pos + b * qq], meta[o_kvl : o_kvl + b], meta[o_ql : o_ql + b]
    pages2, freeze, pad_page = meta[o_pi : o_pi + b * pp].reshape(b, pp), meta[o_fl], meta[o_fl + 1]
    h_n, kvh, d, di, hidden, hc = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim), int(cfg.indexer_head_dim), int(cfg.hidden_size), int(cfg.hc_count)
    c, k_top, pt = int(cfg.indexer_compress_ratio), int(cfg.indexer_block_topk), int(pools[0].shape[1])
    pb, span, nb_max = pt // c, pp * pt, pp * (pt // c)
    ar_bq, head = jnp.arange(b * qq, dtype=jnp.int32), jw["head"]
    tok = jnp.where((ar_bq % qq) >= qlen[ar_bq // qq], pad_page * pt + ar_bq % pt, pages2[ar_bq // qq, pos // pt] * pt + pos % pt)

    emb_w = jw["embed"]
    emb_tok = jnp.asarray(emb_w, jnp.float32)[jnp.clip(ids, 0, max(int(emb_w.shape[0]) - 1, 0))]
    if mm_embeds is not None and mm_mask is not None:
        emb_tok = jnp.where(mm_mask.reshape(-1)[:, None], jnp.asarray(mm_embeds, jnp.float32).reshape(-1, hidden), emb_tok)
    branch = lin_mod.bf16_dot(norms.zero_centered_rms_norm(emb_tok, head["pre_fc_norm_embedding"], out_dtype=jnp.float32, jnp=jnp, lax=lax), head["fc_embedding"], lax=lax, jnp=jnp)
    h_nrm = norms.zero_centered_rms_norm(multi, head["pre_fc_norm_hidden"], out_dtype=jnp.float32, jnp=jnp, lax=lax)
    h = lin_mod.bf16_dot(h_nrm.reshape(-1, hc, hidden), head["fc_hidden"], lax=lax, jnp=jnp).reshape(-1, hc * hidden) + jnp.concatenate([branch] * hc, axis=-1)

    mixed, inj = hyper_conn.hc_before_bf16(jnp, lax, h, _hc_obj(jw["attn_hc"]), hidden, hc)
    qw = jw["qsa"]
    _, q_idx, q_attn, gate, k_n, v_n, r_n = qsa_ops._qsa_project(jax, jnp, lax, cfg, qw, mixed)
    p_k, p_v = pools[0].reshape(-1, kvh, d).at[tok].set(k_n.astype(pools[0].dtype)), pools[1].reshape(-1, kvh, d).at[tok].set(v_n.astype(pools[1].dtype))
    p_b, p_r = pools[2].reshape(-1, di), pools[3].reshape(-1, di).at[tok].set(r_n.astype(pools[3].dtype))
    cos_sp, sin_sp = qbt._cos_sin(jnp, jnp.arange(span, dtype=jnp.int32), cfg)
    ar_k, blks_all = jnp.arange(span, dtype=jnp.int32), jnp.arange(nb_max, dtype=jnp.int32)
    cap, rep, outs, tk_rows = (qq + c - 1) // c, h_n // kvh, [], []
    for s in range(b):
        lo, hi, prev, qn, pgs = s * qq, (s + 1) * qq, kvl[s], qlen[s], pages2[s]
        pos_s, now = pos[lo:hi], prev + qn
        cq, sq = qbt._cos_sin(jnp, pos_s, cfg)
        qi_r, q_r = rope_mod.apply_partial_rope(q_idx[lo:hi], cq, sq, jnp=jnp), rope_mod.apply_partial_rope(q_attn[lo:hi], cq, sq, jnp=jnp)
        b0, j_v = prev // c, jnp.arange(cap, dtype=jnp.int32)
        tj = (b0 + j_v)[:, None] * c + jnp.arange(c, dtype=jnp.int32)[None, :]
        tcl = jnp.clip(tj, 0, span - 1)
        pooled = norms.zero_centered_rms_norm(jnp.mean(p_r[pgs[tcl // pt] * pt + tcl % pt].astype(jnp.float32), axis=1), qw["indexer"]["k_layernorm"], out_dtype=jnp.float32, jnp=jnp, lax=lax)
        cb, sb = qbt._cos_sin(jnp, tj[:, 0], cfg)
        bcl = jnp.clip(b0 + j_v, 0, nb_max - 1)
        brows = pgs[bcl // pb] * pb + bcl % pb
        p_b = p_b.at[brows].set(jnp.where(((tj[:, 0] + c) <= now)[:, None], rope_mod.apply_partial_rope(pooled[:, None, :], cb, sb, jnp=jnp)[:, 0, :].astype(p_b.dtype), p_b[brows]))
        sc = jnp.sum(jnp.maximum(jnp.einsum("qhd,bd->qhb", qi_r, p_b[pgs[blks_all // pb] * pb + blks_all % pb].astype(jnp.float32)), jnp.float32(0.0)), axis=1) * jnp.float32(di**-0.5)
        k_sel = min(k_top, nb_max)
        tv, order = lax.top_k(jnp.where((blks_all * c + c - 1)[None, :] <= pos_s[:, None], sc, jnp.float32(_NEG)), k_sel)
        sel_n = jnp.where(tv > jnp.float32(_ATOL), order, jnp.int32(-1)).astype(jnp.int32)
        if k_top > k_sel:
            sel_n = jnp.pad(sel_n, ((0, 0), (0, k_top - k_sel)), constant_values=-1)
        sel = jnp.where(freeze != 0, topk_buf[lo:hi], sel_n)
        mask = (ar_k[None, :] <= pos_s[:, None]) & (jnp.any(sel[:, None, :] == blks_all[None, :, None], axis=-1)[:, ar_k // c] | (ar_k[None, :] >= ((pos_s + 1) // c * c)[:, None]))
        k_r = rope_mod.apply_partial_rope(p_k[pgs[ar_k // pt] * pt + ar_k % pt].astype(jnp.float32), cos_sp, sin_sp, jnp=jnp)
        v_r = p_v[pgs[ar_k // pt] * pt + ar_k % pt].astype(jnp.float32)
        attn = jnp.where(mask[None, :, :], jnp.einsum("qhd,khd->hqk", q_r, jnp.repeat(k_r, rep, axis=1)) * jnp.float32(d**-0.5), jnp.finfo(jnp.float32).min)
        ea = jnp.exp(attn - jnp.max(attn, axis=-1, keepdims=True)) * (ar_k[None, None, :] < jnp.maximum(now, jnp.int32(1)))
        ctx = jnp.einsum("hqk,khd->qhd", ea / jnp.maximum(jnp.sum(ea, axis=-1, keepdims=True), jnp.float32(1e-30)), jnp.repeat(v_r, rep, axis=1)).reshape(qq, h_n * d)
        outs.append(lin_mod.bf16_dot(ctx * norms.sigmoid(gate[lo:hi], jnp=jnp), qw["o_proj"], lax=lax, jnp=jnp))
        tk_rows.append(sel)

    h2 = hyper_conn.hc_combine_bf16(jnp, h, outs[0] if len(outs) == 1 else jnp.concatenate(outs, 0), inj)
    mixed2, inj2 = hyper_conn.hc_before_bf16(jnp, lax, h2, _hc_obj(jw["mlp_hc"]), hidden, hc)
    md = jw["moe"]
    s13 = None if int(md["bound"][2].shape[0]) == 0 else md["bound"][2]
    s2 = None if int(md["bound"][3].shape[0]) == 0 else md["bound"][3]
    moe_o = qbt.moe_forward_qwen38(
        jax, jnp, lax, cfg, md["gate"], md["shared"], md["shared_gate"], md["bound"][0], md["bound"][1], s13, s2, mixed2,
        ep_axis=ep_axis, ep_size=ep_size, gmm_fn=gmm_fn, quant_mode=("nvfp4" if (cfg.is_nvfp4 and s13 is not None and s2 is not None) else None), phase="mtp",
    )
    multi_out = hyper_conn.hc_combine_bf16(jnp, h2, moe_o, inj2)
    return (
        qbt.hc_final_mix(jnp, lax, multi_out, _hc_obj(head["mixer"]), hc, hidden), multi_out,
        tk_rows[0] if len(tk_rows) == 1 else jnp.concatenate(tk_rows, 0),
        p_k.reshape(pools[0].shape), p_v.reshape(pools[1].shape), p_b.reshape(pools[2].shape), p_r.reshape(pools[3].shape),
    )


class Qwen38MtpFace:
    """Compiled DP/EP MTP draft proposer supporting NVFP4/FP8, MM commit, and multi-host SPMD."""

    def __init__(
        self, cfg: qcfg.Qwen38FlashNextConfig, jw_raw: Dict[str, Any], lm_head: Any, *,
        num_pages: int, page_tokens: int, n: int = 1, ep: bool = True, gmm_fn: Any = None,
        aot_on: bool = False, buckets: Sequence[int] = _BUCKETS, q_buckets: Sequence[int] = _Q_BUCKETS,
        devices: Optional[Sequence[Any]] = None,
    ) -> None:
        if min(int(num_pages), int(page_tokens), int(n)) < 1:
            raise MtpDeviceError("invalid MTP geometry")
        jax, lax, jnp = spec_bind.require_worker_jax()
        from jax.sharding import NamedSharding, PartitionSpec as P

        self.cfg, self._jax, self._lax, self._xp, self._P = cfg, jax, lax, jnp, P
        self.num_pages, self.page_tokens, self.pad_page, self._n = int(num_pages), int(page_tokens), int(num_pages), int(n)
        self.buckets = tuple(int(b) for b in buckets if int(b) % self._n == 0) or (self._n,)
        self.q_buckets = tuple(int(q) for q in q_buckets) or _Q_BUCKETS
        self._ep_active = bool(ep) and self._n >= 2 and (int(cfg.num_experts) % self._n == 0)
        self._e_l = int(cfg.num_experts) // self._n if self._ep_active else int(cfg.num_experts)
        self._is_nvfp4 = bool(cfg.is_nvfp4) and int(jw_raw["moe"]["bound"][2].shape[0]) > 0

        devs = list(devices) if devices is not None else list(jax.devices())
        if len(devs) < self._n:
            raise RuntimeError(f"MTP needs {self._n} devices, found {len(devs)}")
        self._mesh = spmd_mesh.build_stage_mesh(devs, (self._n,), (_DP_AXIS,))
        self._devices = list(self._mesh.devices.flat)
        self._local_dev = pools_store._local_devices_for(jax, self._devices)[0]
        self._shard_b, self._repl = NamedSharding(self._mesh, P(_DP_AXIS)), NamedSharding(self._mesh, P())
        is_tpu = str(jax.default_backend()) == "tpu"
        if self._is_nvfp4:
            self._gmm_fn = None
        else:
            if gmm_fn is None and is_tpu:
                from rtp_llm.tpu.worker.kernels.gmm import fused_moe_gmm
                gmm_fn = fused_moe_gmm
            self._gmm_fn = quant_bind.make_ep_gmm(gmm_fn, jax, lax, jnp, self._n, self._e_l) if (self._ep_active and gmm_fn is not None) else gmm_fn
        self._lm_head_host = lm_head
        with jax.default_device(self._local_dev):
            self._lm_head_nk = self._place_repl(lm_head, dtype=(jnp.bfloat16 if is_tpu else jnp.float32))
            self._lm_head_t = jax.jit(lambda x: x.T, out_shardings=self._repl)(self._lm_head_nk)
            spec_bind.block_ready_tree((self._lm_head_nk, self._lm_head_t))
            self._jw_flat, self._jw_rb = qwl.flatten_segment_layer(jw_raw)
            self._place_weights(jw_raw, is_tpu)
            self._jw_flat, self._propose_stable = (), (self._jw_stable, self._lm_head_nk)
            pgs, pt, c, p_dt = self.num_pages + 1, self.page_tokens, int(cfg.indexer_compress_ratio), (jnp.bfloat16 if is_tpu else jnp.float32)
            specs = (((pgs, pt, int(cfg.num_key_value_heads), int(cfg.head_dim)), p_dt),) * 2 + (
                ((pgs, pt // c, int(cfg.indexer_head_dim)), jnp.float32), ((pgs, pt, int(cfg.indexer_head_dim)), jnp.float32),
            )
            self._pools: List[Any] = [jax.jit(lambda _sh=sh, _dt=dt: jnp.zeros(_sh, _dt), out_shardings=self._repl)() for sh, dt in specs]
        self.pool = DeviceQsaPools(self.num_pages, self.page_tokens, int(cfg.num_key_value_heads), int(cfg.head_dim), int(cfg.indexer_head_dim), int(cfg.indexer_compress_ratio), jnp, arrays=self._pools)
        self._tables, self._seqs, self._topk, self._idx_state_meta, self._staged_idx_state = {}, {}, {}, {}, {}
        self._jit_owned, self._imported_pages = set(), set()
        self._pending_idx_state_tails, self._greedy_jits, self._warmed_keys = None, {}, []
        self._aot = aot_compile.AotDispatcher() if bool(aot_on) else None
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(jax=jax, aot_dispatcher=self._aot, label="qwen38_mtp")
        self._clone_pools_fn = jax.jit(lambda *ps: tuple(jnp.array(p, copy=True) for p in ps), out_shardings=(self._repl,) * 4)
        self._zero_pools_fn = jax.jit(lambda *ps: tuple(jnp.zeros_like(p) for p in ps), out_shardings=(self._repl,) * 4)

    def _place_repl(self, leaf: Any, *, dtype: Any = None) -> Any:
        np, jax, jnp = qbt._np(), self._jax, self._xp
        if type(leaf) is np.ndarray:
            return spmd_mesh.put_host_array_to_global_sharding(jax, leaf, leaf.shape, self._repl, dtype=dtype)
        if not spmd_mesh.is_fully_addressable(leaf):
            h_np = spmd_mesh.to_host_np(jax, leaf)
            return spmd_mesh.put_host_array_to_global_sharding(jax, h_np, h_np.shape, self._repl, dtype=dtype)
        arr = jnp.asarray(leaf, dtype) if dtype is not None else jnp.asarray(leaf)
        return jax.make_array_from_single_device_arrays(tuple(arr.shape), self._repl, [jax.device_put(arr, d) for d in self._repl.addressable_devices])

    def _put_sharded(self, host_arr: Any, *, dtype: Any = None) -> Any:
        return spmd_mesh.put_host_array_to_global_sharding(self._jax, host_arr, qbt._np().shape(host_arr), self._shard_b, dtype=dtype)

    def _place_weights(self, jw_raw: Dict[str, Any], is_tpu: bool) -> None:
        np, jax, lax, jnp, P, mb = qbt._np(), self._jax, self._lax, self._xp, self._P, jw_raw["moe"]["bound"]
        nv4_q, nv4_s = ({id(mb[0]), id(mb[1])}, {id(mb[2]), id(mb[3])}) if self._is_nvfp4 else (set(), set())
        exp_ids = {id(mb[0]), id(mb[1])} | {id(mb[k]) for k in (2, 3) if int(mb[k].shape[0]) > 0}
        emb_id, sc_dt = id(jw_raw.get("embed")), (jnp.bfloat16 if is_tpu else jnp.float32)
        rank_by_id = {spmd_mesh.device_id(d, i): i for i, d in enumerate(self._devices)}
        loc_pairs = [(d, rank_by_id.get(spmd_mesh.device_id(d, i), i)) for i, d in enumerate(self._shard_b.addressable_devices)]
        addr_r = list(self._repl.addressable_devices)
        pack_nv4 = None
        if self._is_nvfp4:
            from rtp_llm.tpu.worker.kernels.nvfp4_moe.quantize import pack_nvfp4_to_tpu_rhs as pack_nv4
        placed, specs, ep_pos = [], [], []
        for idx, leaf in enumerate(self._jw_flat):
            lid = id(leaf)
            if self._ep_active and lid in exp_ids:
                lnp = np.asarray(leaf)
                st = lnp.reshape((self._n, self._e_l) + lnp.shape[1:]) if (lnp.flags.c_contiguous and int(lnp.shape[0]) == self._n * self._e_l) else quant_bind.stack_expert_leaf_host(lnp, self._n, self._e_l)
                if lid in nv4_q:
                    pcs = [pack_nv4(jax.device_put(st[r : r + 1], dev), allow_native_fp4=is_tpu) for dev, r in loc_pairs]
                    placed.append(jax.make_array_from_single_device_arrays((self._n,) + tuple(pcs[0].shape[1:]), self._shard_b, pcs))
                elif lid in nv4_s:
                    placed.append(self._put_sharded(st, dtype=sc_dt))
                elif st.dtype == np.uint8:
                    pcs = [lax.bitcast_convert_type(jax.device_put(st[r : r + 1], dev), jnp.float8_e4m3fn) for dev, r in loc_pairs]
                    placed.append(jax.make_array_from_single_device_arrays(st.shape, self._shard_b, pcs))
                else:
                    placed.append(self._put_sharded(st))
                specs.append(P(_DP_AXIS))
                ep_pos.append(idx)
            else:
                if lid in nv4_q:
                    pcs = [pack_nv4(jax.device_put(leaf, d), allow_native_fp4=is_tpu) for d in addr_r]
                    placed.append(jax.make_array_from_single_device_arrays(tuple(pcs[0].shape), self._repl, pcs))
                elif lid in nv4_s or lid == emb_id:
                    placed.append(self._place_repl(np.asarray(leaf) if lid in nv4_s else leaf, dtype=sc_dt))
                elif leaf.dtype in (np.uint8, jnp.uint8):
                    pcs = [lax.bitcast_convert_type(jax.device_put(leaf, d), jnp.float8_e4m3fn) for d in addr_r]
                    placed.append(jax.make_array_from_single_device_arrays(tuple(pcs[0].shape), self._repl, pcs))
                elif leaf.dtype.kind in ("f", "V") or str(leaf.dtype) == "bfloat16":
                    placed.append(self._place_repl(leaf, dtype=(jnp.bfloat16 if (is_tpu and int(leaf.ndim) >= 2) else jnp.float32)))
                else:
                    placed.append(self._place_repl(leaf))
                specs.append(P())
        spec_bind.block_ready_tree(placed)
        self._jw_stable, self._jw_specs, self._ep_indices = tuple(placed), tuple(specs), tuple(ep_pos)

    def release_host_lm_head(self) -> None:
        if self._lm_head_t is not None:
            self._lm_head_host = None

    def _get_idx_scatter_fn(self, c: int) -> Any:
        p3 = self._pools[3]
        key = ("idx_scatter", int(c), tuple(int(d) for d in p3.shape), p3.dtype)
        fn = self._greedy_jits.get(key)
        if fn is None:
            lax = self._lax
            fn = self._jax.jit(
                lambda a, v, pg, sl: lax.dynamic_update_slice(a, v.astype(a.dtype)[None, :, :], (pg, sl, 0)),
                donate_argnums=(0,),
                out_shardings=self._repl,
            )
            self._greedy_jits[key] = fn
        return fn

    def _materialize_staged_idx_state(self, tbl: Sequence[int], dkl: int, state_blk: Optional[int]) -> None:
        c, pt = int(self.cfg.indexer_compress_ratio), self.page_tokens
        if dkl <= 0 or not self._staged_idx_state:
            return
        if dkl % c == 0:
            if state_blk is not None:
                self._staged_idx_state.pop(int(state_blk), None)
            return
        tpg = int(tbl[(dkl - 1) // pt])
        key = int(state_blk) if (state_blk is not None and int(state_blk) in self._staged_idx_state) else (tpg if tpg in self._staged_idx_state else (next(iter(self._staged_idx_state)) if len(self._staged_idx_state) == 1 else None))
        if key is None:
            return
        np, sub_lo = qbt._np(), (((dkl - 1) % pt) // c) * c
        vals = self._place_repl(np.asarray(self._staged_idx_state.pop(key)[:c], np.float32))
        pg_d = self._place_repl(np.asarray(tpg, np.int32))
        sl_d = self._place_repl(np.asarray(sub_lo, np.int32))
        self._pools[3] = self._get_idx_scatter_fn(c)(self._pools[3], vals, pg_d, sl_d)

    def _enter(self, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int]) -> List[DraftDevSeq]:
        np = qbt._np()
        if len(block_tables) != len(draft_kv_lens) or not block_tables:
            raise MtpDeviceError("block_tables/draft_kv_lens empty or length mismatch")
        d_idx, tails, self._pending_idx_state_tails, seqs = int(self._pools[3].shape[-1]), self._pending_idx_state_tails, None, []
        for row_i, (tbl, dkl) in enumerate(zip(block_tables, draft_kv_lens)):
            if not tbl or any(not 0 <= int(b) < self.num_pages for b in tbl):
                raise MtpDeviceError("draft block_table invalid")
            root = int(tbl[0])
            st = self._seqs.get(root)
            if st is None:
                if int(dkl) != 0 and root not in self._imported_pages:
                    raise MtpDeviceError(f"new draft seq (root {root}) kv_len={dkl} != 0")
                st = self._seqs[root] = DraftDevSeq(int(dkl), np.zeros((0, d_idx), np.float32))
                if int(dkl) > 0:
                    self._materialize_staged_idx_state(tbl, int(dkl), tails[row_i] if (tails is not None and row_i < len(tails)) else None)
            elif int(dkl) > st.kv_len:
                raise MtpDeviceError(f"draft seq (root {root}) kv_len {dkl} > pool {st.kv_len}")
            elif int(dkl) < st.kv_len:
                st.kv_len = int(dkl)
            self._tables[root] = [int(b) for b in tbl]
            self._jit_owned.add(root)
            seqs.append(st)
        return seqs

    def record_idx_state_blocks(self, block_tables: Sequence[Sequence[int]], state_tails: Optional[Sequence[Optional[int]]]) -> None:
        for i, tbl in enumerate(block_tables):
            if not tbl or (st := self._seqs.get(root := int(tbl[0]))) is None:
                continue
            tpg = int(tbl[min(len(tbl) - 1, max(0, st.kv_len - 1) // self.page_tokens)])
            info = (root, tpg, int(st.kv_len))
            self._idx_state_meta[tpg] = info
            if state_tails is not None and i < len(state_tails) and state_tails[i] is not None:
                self._idx_state_meta[int(state_tails[i])] = info

    def kv_read_draft(self, blocks: Sequence[int], tag: str, *, tp_rank: int = 0, tp_size: int = 1) -> bytes:
        np, idx_np = qbt._np(), qbt._np().asarray(blocks, qbt._np().int32)
        c, di, pt = int(self.cfg.indexer_compress_ratio), int(self.cfg.indexer_head_dim), self.page_tokens
        if tag == "draft_kv":
            return pd_wire.read_mha_pair_rpa_bf16(self._pools[0], self._pools[1], idx_np, tp_rank, tp_size)
        if tag == "draft_indexer_kv":
            return pd_wire.pack_opaque_blocks(np.frombuffer(pd_wire.read_device_blocks(self._pools[2], idx_np), dtype=np.float32).reshape(len(blocks), pt // c, di), dtype="bfloat16")
        if tag != "draft_indexer_state":
            raise ValueError(f"unsupported draft kv tag {tag!r}")
        out = np.zeros((len(blocks), 2 * c, di), np.float32)
        for i, bi in enumerate(int(b) for b in blocks):
            if bi in self._staged_idx_state:
                out[i, :c] = self._staged_idx_state[bi][:c]
            elif (info := self._idx_state_meta.get(bi)) is not None and info[2] > 0 and (info[2] % c) != 0:
                sub_lo = (((info[2] - 1) % pt) // c) * c
                out[i, :c] = np.frombuffer(pd_wire.read_device_blocks(self._pools[3], np.asarray([info[1]], np.int32)), dtype=np.float32).reshape(pt, di)[sub_lo : sub_lo + c]
        return pd_wire.pack_opaque_blocks(out, dtype="float32")

    def kv_write_draft(self, blocks: Sequence[int], payload: bytes, tag: str, *, tp_rank: int = 0, tp_size: int = 1) -> int:
        np, idx_np = qbt._np(), qbt._np().asarray(blocks, qbt._np().int32)
        c, di, pt = int(self.cfg.indexer_compress_ratio), int(self.cfg.indexer_head_dim), self.page_tokens
        if tag == "draft_kv":
            self._pools[0], self._pools[1] = pd_wire.write_mha_pair_rpa_bf16(self._pools[0], self._pools[1], idx_np, payload, tp_rank, tp_size)
            self._imported_pages.update(int(b) for b in blocks)
        elif tag == "draft_indexer_kv":
            unp = pd_wire.unpack_opaque_blocks(payload, count=len(blocks), elem_shape=(pt // c, di), dtype="bfloat16")
            self._pools[2] = pd_wire.write_device_blocks(self._pools[2], idx_np, np.ascontiguousarray(unp, np.float32).tobytes(), (pt // c, di), count=len(blocks))
        elif tag == "draft_indexer_state":
            arr = pd_wire.unpack_opaque_blocks(payload, count=len(blocks), elem_shape=(2 * c, di), dtype="float32")
            for i, b in enumerate(blocks):
                self._staged_idx_state[int(b)] = np.ascontiguousarray(arr[i, :c], np.float32)
        else:
            raise ValueError(f"unsupported draft kv tag {tag!r}")
        return len(payload)

    def _call_aot(self, key: Any, fn: Any, dyn: Tuple[Any, ...], stable: Any, pools: Tuple[Any, ...]) -> Any:
        return self._aot.call(key, fn, dyn, stable, pools) if self._aot is not None else fn(*dyn, stable, *pools)

    def _step_fn(self, bucket: int, q: int, pps: int, *, with_mm: bool = False) -> Any:
        key = ("mtp_step_mm" if with_mm else "mtp_step", int(bucket), int(q), int(pps))

        def _build() -> Any:
            P, lax, jax, jnp = self._P, self._lax, self._jax, self._xp
            b_loc, qq, pp = int(bucket) // self._n, int(q), int(pps)
            ep_idxs, jw_rb, cfg, gmm, n = set(self._ep_indices), self._jw_rb, self.cfg, self._gmm_fn, self._n
            ep_ax, ep_sz = (_DP_AXIS if self._ep_active else ""), (self._n if self._ep_active else 1)

            def _exec(meta_l, multi_l, topk_l, jw_s, p0, p1, p2, p3, mm_e=None, mm_m=None):
                s_l, m_o, tk_o, *p_o = _mtp_step_core(
                    jax, lax, jnp, cfg, _rebuild_jw(jw_rb, jw_s, ep_idxs), meta_l.reshape(-1), multi_l, topk_l, (p0, p1, p2, p3),
                    bucket=b_loc, q=qq, pps=pp, gmm_fn=gmm, ep_axis=ep_ax, ep_size=ep_sz, mm_embeds=mm_e, mm_mask=mm_m,
                )
                return (s_l, m_o, tk_o, *_merge_pools(lax, n, (p0, p1, p2, p3), p_o))

            body = (lambda m, h, tk, me, mk, jw, p0, p1, p2, p3: _exec(m, h, tk, jw, p0, p1, p2, p3, me, mk)) if with_mm else (lambda m, h, tk, jw, p0, p1, p2, p3: _exec(m, h, tk, jw, p0, p1, p2, p3))
            in_sp = (P(_DP_AXIS),) * (5 if with_mm else 3) + (self._jw_specs, P(), P(), P(), P())
            return spmd_mesh.shard_map_compat(jax, body, mesh=self._mesh, in_specs=in_sp, out_specs=(P(_DP_AXIS), P(_DP_AXIS), P(_DP_AXIS), P(), P(), P(), P()))

        return self._layer_exec.get_or_build(key, _build, donate_argnums=((6, 7, 8, 9) if with_mm else (4, 5, 6, 7)))

    def _propose_fn(self, bucket: int, steps: int, pps: int, skip_topk: bool, return_logits: bool) -> Any:
        key = ("mtp_propose", int(bucket), int(steps), int(pps), bool(skip_topk), bool(return_logits))

        def _build() -> Any:
            P, lax, jax, jnp = self._P, self._lax, self._jax, self._xp
            b_loc, st_n, pp = int(bucket) // self._n, int(steps), int(pps)
            ep_idxs, jw_rb, cfg, gmm, n = set(self._ep_indices), self._jw_rb, self.cfg, self._gmm_fn, self._n
            ep_ax, ep_sz = (_DP_AXIS if self._ep_active else ""), (self._n if self._ep_active else 1)
            o_pos, o_kvl, o_ql, o_fl = b_loc, 2 * b_loc, 3 * b_loc, 4 * b_loc + b_loc * pp

            def body(meta_l, multi_l, topk_l, w_st, p0, p1, p2, p3):
                jw_s, lm_nk = w_st
                jw, meta_cur, m_cur, tk_cur = _rebuild_jw(jw_rb, jw_s, ep_idxs), meta_l.reshape(-1), multi_l, topk_l
                act = meta_cur[o_ql : o_ql + b_loc] > 0
                act_i, tok_steps, m_steps, lg_steps = act.astype(jnp.int32), [], [], []
                for si in range(st_n):
                    s_l, m_o, tk_cur, *p_o = _mtp_step_core(jax, lax, jnp, cfg, jw, meta_cur, m_cur, tk_cur, (p0, p1, p2, p3), bucket=b_loc, q=1, pps=pp, gmm_fn=gmm, ep_axis=ep_ax, ep_size=ep_sz)
                    p0, p1, p2, p3 = _merge_pools(lax, n, (p0, p1, p2, p3), p_o)
                    if return_logits:
                        lg = lax.dot_general(s_l.astype(lm_nk.dtype), lm_nk, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                        nxt_tok = jnp.argmax(lg, axis=-1).astype(jnp.int32)
                        lg_steps.append(lg)
                    else:
                        nxt_tok = mod_sampling.greedy_sample_chunked_jax(s_l, lm_nk).astype(jnp.int32)
                    tok_steps.append(nxt_tok)
                    m_steps.append(m_o)
                    if si + 1 < st_n:
                        meta_cur = meta_cur.at[:b_loc].set(jnp.where(act, nxt_tok, jnp.int32(0))).at[o_pos : o_pos + b_loc].set(meta_cur[o_pos : o_pos + b_loc] + act_i).at[o_kvl : o_kvl + b_loc].set(meta_cur[o_kvl : o_kvl + b_loc] + act_i).at[o_fl].set(jnp.int32(1 if skip_topk else 0))
                        m_cur = jnp.where(act[:, None], m_o, jnp.float32(0.0))
                return (jnp.stack(tok_steps, axis=1), jnp.stack(m_steps, axis=1), (jnp.stack(lg_steps, axis=1) if return_logits else jnp.zeros((1,), jnp.float32)), tk_cur, p0, p1, p2, p3)

            return spmd_mesh.shard_map_compat(
                jax, body, mesh=self._mesh,
                in_specs=(P(_DP_AXIS), P(_DP_AXIS), P(_DP_AXIS), (self._jw_specs, P()), P(), P(), P(), P()),
                out_specs=(P(_DP_AXIS), P(_DP_AXIS), (P(_DP_AXIS) if return_logits else P()), P(_DP_AXIS), P(), P(), P(), P()),
            )

        return self._layer_exec.get_or_build(key, _build, donate_argnums=(4, 5, 6, 7))

    def _topk_buf(self, b: int, qq: int) -> Any:
        key = (int(b), int(qq))
        if key not in self._topk:
            self._topk[key] = self._put_sharded(qbt._np().zeros((b * qq, int(self.cfg.indexer_block_topk)), qbt._np().int32))
        return self._topk[key]

    def _run(
        self, bucket: int, q: int, pps: int, meta_stack: Any, multi: Any, *,
        adopt: bool = True, pools_in: Optional[Sequence[Any]] = None, mm_embeds: Any = None, mm_mask: Any = None,
    ) -> Tuple[Any, Any, Any, Tuple[Any, ...]]:
        np, b, qq, pp = qbt._np(), int(bucket), int(q), int(pps)
        tk, mi = self._topk_buf(b, qq), self._put_sharded(meta_stack)
        hi = self._jax.device_put(multi.astype(self._xp.float32), self._shard_b) if mtp_mod._is_jax_array(multi) else self._put_sharded(np.asarray(multi, np.float32))
        p_arg = tuple(pools_in) if pools_in is not None else (tuple(self._pools) if adopt else self._clone_pools_fn(*self._pools))
        has_mm = mm_embeds is not None and mm_mask is not None
        fn = self._step_fn(b, qq, pp, with_mm=has_mm)
        dyn = (mi, hi, tk, self._put_sharded(np.asarray(mm_embeds, np.float32)), self._put_sharded(np.asarray(mm_mask, bool))) if has_mm else (mi, hi, tk)
        out = self._call_aot(("mtp_dp_ep_mm" if has_mm else "mtp_dp_ep", b, qq, pp), fn, dyn, self._jw_stable, p_arg)
        if adopt and pools_in is None:
            self._pools[:], self._topk[(b, qq)] = list(out[3:]), out[2]
        return out[0], out[1], out[2], tuple(out[3:])

    def _pack_ranks(
        self, bucket: int, q: int, pps: int, ids: Sequence[int], pos: Sequence[int], kv_lens: Sequence[int],
        q_lens: Sequence[int], tables: Sequence[Sequence[int]], freeze: int,
    ) -> Any:
        b_loc = bucket // self._n
        rows = [
            _pack_mtp_meta(b_loc, q, pps, [0] * q, [0] * q, [0], [0], [[]], freeze, self.pad_page)
            if (lo := r * b_loc) >= (hi := min((r + 1) * b_loc, len(kv_lens)))
            else _pack_mtp_meta(b_loc, q, pps, list(ids[lo * q : hi * q]), list(pos[lo * q : hi * q]), list(kv_lens[lo:hi]), list(q_lens[lo:hi]), [list(tables[s]) for s in range(lo, hi)], freeze, self.pad_page)
            for r in range(self._n)
        ]
        return qbt._np().stack(rows, axis=0)

    def _greedy(self, sample_rows: Any, *, return_logits: bool = False) -> Tuple[Any, Optional[Any]]:
        np, xp, lax, jax = qbt._np(), self._xp, self._lax, self._jax
        x_dev = self._place_repl(np.asarray(sample_rows, np.float32))
        if not return_logits:
            return spmd_mesh.to_host_np(jax, mod_sampling.compiled_greedy_sample_chunked(x_dev, self._lm_head_nk), dtype=np.int64), None
        fn = self._greedy_jits.setdefault(
            True,
            jax.jit(lambda x, w: (lambda lg: (lg, xp.argmax(lg, axis=-1)))(lax.dot_general(x.astype(w.dtype), w, (((1,), (1,)), ((), ())), preferred_element_type=xp.float32)), out_shardings=(self._repl, self._repl)),
        )
        lg, arg = fn(x_dev, self._lm_head_nk)
        return spmd_mesh.to_host_np(jax, arg, dtype=np.int64), spmd_mesh.to_host_np(jax, lg, dtype=np.float32)

    def sample_tokens(
        self, hidden_or_logits: Any, *, temperatures: Any = None, top_ks: Any = None, top_ps: Any = None,
        rng_key: Any = None, is_logits: bool = False,
    ) -> Any:
        if temperatures is None and top_ks is None and top_ps is None and not is_logits:
            return mod_sampling.compiled_greedy_sample_chunked(hidden_or_logits, self._lm_head_nk)
        return mod_sampling.compiled_sample_tokens(hidden_or_logits, None if is_logits else self._lm_head_nk, temperatures=temperatures, top_ks=top_ks, top_ps=top_ps, rng_key=rng_key)

    def _pick_bucket(self, batch: int) -> int:
        return next((b for b in self.buckets if b >= batch), ((batch + self._n - 1) // self._n) * self._n)

    def _pps_for(self, kv_lens: Sequence[int], extra: int) -> int:
        return max(_PPS_GRAIN, -(-max((k + extra + self.page_tokens - 1) // self.page_tokens for k in kv_lens) // _PPS_GRAIN) * _PPS_GRAIN)

    def _prep_commit(
        self, accepted_tokens: Sequence[Sequence[int]], block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int],
    ) -> Tuple[List[List[int]], int, int, List[int], List[List[int]], List[int], List[DraftDevSeq], List[int]]:
        acc = [[int(t) for t in r] for r in accepted_tokens]
        batch, expect, ql = len(acc), int(self.cfg.hc_dim), [len(r) for r in acc]
        if not acc or any(not r for r in acc):
            raise MtpDeviceError("invalid commit accepted_tokens")
        tables, dkl = [[int(b) for b in r] for r in block_tables], [int(k) for k in draft_kv_lens]
        seqs, seq_base, cu = self._enter(tables, dkl), [], 0
        for q_i in ql:
            seq_base.append(cu)
            cu += q_i
        return acc, batch, expect, ql, tables, dkl, seqs, seq_base

    def _next_commit_chunk(
        self, offs: Sequence[int], ql: Sequence[int], dkl: Sequence[int], tables: Sequence[Sequence[int]],
        acc: Sequence[Sequence[int]], chunk_q: int,
    ) -> Tuple[List[int], List[int], int, int, List[int], List[Sequence[int]], int, List[int], List[int]]:
        act = [s for s in range(len(ql)) if offs[s] < ql[s]]
        cql = [min(chunk_q, ql[s] - offs[s]) for s in act]
        cqb, cb = next(qb for qb in self.q_buckets if qb >= max(cql)), self._pick_bucket(len(act))
        cdkl, ctbl = [dkl[s] + offs[s] for s in act], [tables[s] for s in act]
        cpps = max(_PPS_GRAIN, -(-max((cdkl[j] + cql[j] + self.page_tokens - 1) // self.page_tokens for j in range(len(act))) // _PPS_GRAIN) * _PPS_GRAIN)
        id_p, po_p = [0] * (len(act) * cqb), [0] * (len(act) * cqb)
        for j, s in enumerate(act):
            o, qs = offs[s], cql[j]
            id_p[j * cqb : j * cqb + qs], po_p[j * cqb : j * cqb + qs] = acc[s][o : o + qs], [cdkl[j] + t for t in range(qs)]
        return act, cql, cqb, cb, cdkl, ctbl, cpps, id_p, po_p

    def _build_chunk_mm(
        self, act: Sequence[int], offs: Sequence[int], cql: Sequence[int], cqb: int, cb: int, seq_base: Sequence[int],
        mm_features: Optional[Sequence[Any]], mm_feature_locs: Optional[Sequence[int]],
    ) -> Tuple[Optional[Any], Optional[Any]]:
        if not mm_features:
            return None, None
        np, hidden, locs = qbt._np(), int(self.cfg.hidden_size), list(mm_feature_locs or ())
        if len(locs) != len(mm_features):
            raise MtpDeviceError(f"mm_feature_locs length {len(locs)} != mm_features count {len(mm_features)}")
        feats_np = [np.asarray(feat, np.float32) for feat in mm_features]
        for f_arr in feats_np:
            if f_arr.ndim != 2 or int(f_arr.shape[1]) != hidden:
                raise MtpDeviceError(f"mm_feature shape {f_arr.shape} incompatible with hidden={hidden}")
        placements = [(seq_base[s] + offs[s], seq_base[s] + offs[s] + cql[j], (j * cqb,)) for j, s in enumerate(act)]
        emb, msk = multimodal.scatter_mm_slices_np(feats_np, locs, (cb * cqb,), hidden, placements)
        return (emb, msk) if bool(msk.any()) else (None, None)

    def _exec_propose(self, bucket: int, steps: int, pps: int, mi: Any, hi: Any, skip_topk: bool, return_logits: bool) -> Any:
        tk = self._topk_buf(bucket, 1)
        fn = self._propose_fn(bucket, steps, pps, bool(skip_topk), bool(return_logits))
        out = self._call_aot(("mtp_propose", bucket, steps, pps, bool(skip_topk), bool(return_logits)), fn, (mi, hi, tk), self._propose_stable, tuple(self._pools))
        self._pools[:], self._topk[(bucket, 1)] = list(out[4:]), out[3]
        return out

    def warmup(self, pps: int = _PPS_GRAIN) -> List[Tuple[int, int, int]]:
        np, keys, cur_pools = qbt._np(), [], list(self._zero_pools_fn(*self._pools))
        for b in self.buckets:
            for q in self.q_buckets:
                ms = np.stack([_pack_mtp_meta(b // self._n, q, pps, [0] * q, [0] * q, [0], [0], [[]], 0, self.pad_page)] * self._n, 0)
                zero_h = np.zeros((b * q, int(self.cfg.hc_dim)), np.float32)
                for _ in range(2 if self._aot is not None else 1):
                    _, _, _, cur_pools = self._run(b, q, pps, ms, zero_h, adopt=False, pools_in=cur_pools)
                keys.append((b, q, int(pps)))
        self._warmed_keys = keys
        return keys

    def propose(
        self, seed_tokens: Sequence[int], kv_or_hiddens: Any = None, num_or_tables: Any = None,
        draft_kv_lens: Any = None, num_tokens: Optional[int] = None, *, seed_hiddens: Any = None,
        block_tables: Any = None, return_logits: bool = False, skip_topk: bool = True,
    ) -> mtp_mod.MtpProposalResult:
        np = qbt._np()
        if type(kv_or_hiddens) is mtp_mod.DraftKVState or (draft_kv_lens is None and block_tables is None and num_tokens is None):
            sh, bt, dkl_raw, n_tok = kv_or_hiddens.seed_hiddens, kv_or_hiddens.block_tables, kv_or_hiddens.draft_kv_lens, int(num_or_tables)
        else:
            sh, bt = (seed_hiddens if seed_hiddens is not None else kv_or_hiddens), (block_tables if block_tables is not None else num_or_tables)
            dkl_raw, n_tok = draft_kv_lens, int(num_tokens or 1)
        batch, expect, steps = len(seed_tokens), int(self.cfg.hc_dim), n_tok - 1
        seed = (spmd_mesh.to_host_np(self._jax, sh, dtype=np.float32) if mtp_mod._is_jax_array(sh) else np.asarray(sh, np.float32)).reshape(batch, -1)
        if n_tok < 1 or seed.shape != (batch, expect):
            raise MtpDeviceError("invalid propose args")
        tables, dkl = [[int(b) for b in r] for r in bt], [int(k) for k in dkl_raw]
        seqs, cur = self._enter(tables, dkl), [int(t) for t in seed_tokens]
        if steps == 0:
            return mtp_mod.MtpProposalResult(np.asarray([[t] for t in cur], np.int64), np.zeros((batch, 0, expect), np.float32), list(dkl), None)
        bucket, pps = self._pick_bucket(batch), self._pps_for(dkl, steps)
        cur_m = np.zeros((bucket, expect), np.float32)
        cur_m[:batch] = seed
        meta0 = self._pack_ranks(bucket, 1, pps, cur, dkl, dkl, [1] * batch, tables, 0)
        out = self._exec_propose(bucket, steps, pps, self._put_sharded(meta0), self._put_sharded(cur_m), skip_topk, return_logits)
        toks_np = spmd_mesh.to_host_np(self._jax, out[0], dtype=np.int64)[:batch]
        shs_np = spmd_mesh.to_host_np(self._jax, out[1], dtype=np.float32)[:batch]
        logs_np = spmd_mesh.to_host_np(self._jax, out[2], dtype=np.float32)[:batch] if return_logits else None
        for st in seqs:
            st.kv_len += steps
        return mtp_mod.MtpProposalResult(np.concatenate([np.asarray(cur, np.int64)[:, None], toks_np], axis=1), shs_np, [k + steps for k in dkl], logs_np)

    def commit(
        self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]],
        draft_kv_lens: Sequence[int], *, mm_features: Optional[Sequence[Any]] = None, mm_feature_locs: Optional[Sequence[int]] = None,
    ) -> mtp_mod.MtpCommitResult:
        np = qbt._np()
        acc, batch, expect, ql, tables, dkl, seqs, seq_base = self._prep_commit(accepted_tokens, block_tables, draft_kv_lens)
        flat_p = mtp_mod.flatten_paired_hiddens(paired_hiddens)
        paired = spmd_mesh.to_host_np(self._jax, flat_p, dtype=np.float32) if mtp_mod._is_jax_array(flat_p) else np.asarray(flat_p, np.float32)
        if paired.shape != (sum(ql), expect):
            raise MtpDeviceError("invalid commit paired_hiddens shape")
        offs, chunk_q, h_ch, m_ch = [0] * batch, max(self.q_buckets), [[] for _ in range(batch)], [[] for _ in range(batch)]
        while any(offs[s] < ql[s] for s in range(batch)):
            act, cql, cqb, cb, cdkl, ctbl, cpps, id_p, po_p = self._next_commit_chunk(offs, ql, dkl, tables, acc, chunk_q)
            mi = np.zeros((cb * cqb, expect), np.float32)
            for j, s in enumerate(act):
                mi[j * cqb : j * cqb + cql[j]] = paired[seq_base[s] + offs[s] : seq_base[s] + offs[s] + cql[j]]
            mm_emb, mm_msk = self._build_chunk_mm(act, offs, cql, cqb, cb, seq_base, mm_features, mm_feature_locs)
            samp, mout, _, _ = self._run(cb, cqb, cpps, self._pack_ranks(cb, cqb, cpps, id_p, po_p, cdkl, cql, ctbl, 0), mi, mm_embeds=mm_emb, mm_mask=mm_msk)
            snp, mnp = spmd_mesh.to_host_np(self._jax, samp), spmd_mesh.to_host_np(self._jax, mout)
            for j, s in enumerate(act):
                h_ch[s].append(snp[j * cqb : j * cqb + cql[j]])
                m_ch[s].append(mnp[j * cqb : j * cqb + cql[j]])
                offs[s] += cql[j]
        h_rows = [c[0] if len(c) == 1 else np.concatenate(c, 0) for c in h_ch]
        m_rows = [c[0] if len(c) == 1 else np.concatenate(c, 0) for c in m_ch]
        for s in range(batch):
            seqs[s].kv_len = dkl[s] + ql[s]
        return mtp_mod.MtpCommitResult(h_rows, [int(x) for x in self._greedy(np.stack([h_rows[s][-1] for s in range(batch)], 0))[0]], np.stack([m_rows[s][-1] for s in range(batch)], 0), m_rows, ql)

    def commit_and_propose_device(
        self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]],
        draft_kv_lens: Sequence[int], num_tokens: int, *, skip_topk: bool = True,
        mm_features: Optional[Sequence[Any]] = None, mm_feature_locs: Optional[Sequence[int]] = None,
    ) -> Tuple[Any, Any, Any, Any]:
        np, jax, xp = qbt._np(), self._jax, self._xp
        if int(num_tokens) < 1:
            raise MtpDeviceError("invalid commit_and_propose num_tokens")
        acc, batch, expect, ql, tables, dkl, seqs, seq_base = self._prep_commit(accepted_tokens, block_tables, draft_kv_lens)
        raw_p = mtp_mod.flatten_paired_hiddens(paired_hiddens) if type(paired_hiddens) is mtp_mod.DevicePairedHiddens else paired_hiddens
        p_dev = jax.device_put(raw_p.astype(xp.float32), self._repl) if mtp_mod._is_jax_array(raw_p) else self._place_repl(np.asarray(mtp_mod.flatten_paired_hiddens(raw_p), np.float32))
        if tuple(int(d) for d in p_dev.shape) != (sum(ql), expect):
            raise MtpDeviceError("invalid commit_and_propose paired_hiddens shape")
        offs, chunk_q = [0] * batch, max(self.q_buckets)
        last_s_dev, last_m_dev = self._place_repl(np.zeros((batch, int(self.cfg.hidden_size)), np.float32)), self._place_repl(np.zeros((batch, expect), np.float32))
        while any(offs[s] < ql[s] for s in range(batch)):
            act, cql, cqb, cb, cdkl, ctbl, cpps, id_p, po_p = self._next_commit_chunk(offs, ql, dkl, tables, acc, chunk_q)
            dst_ix = [r for j, _s in enumerate(act) for r in range(j * cqb, j * cqb + cql[j])]
            src_ix = [r for j, s in enumerate(act) for r in range(seq_base[s] + offs[s], seq_base[s] + offs[s] + cql[j])]
            pk_fn = self._greedy_jits.setdefault(("dev_pack", cb * cqb, expect, len(dst_ix)), jax.jit(lambda src, di, si, _nr=cb * cqb, _h=expect: xp.zeros((_nr, _h), xp.float32).at[di].set(src[si]), out_shardings=self._shard_b))
            mi_dev = pk_fn(p_dev, self._place_repl(np.asarray(dst_ix, np.int32)), self._place_repl(np.asarray(src_ix, np.int32)))
            mm_emb, mm_msk = self._build_chunk_mm(act, offs, cql, cqb, cb, seq_base, mm_features, mm_feature_locs)
            samp, mout, _, _ = self._run(cb, cqb, cpps, self._pack_ranks(cb, cqb, cpps, id_p, po_p, cdkl, cql, ctbl, 0), mi_dev, mm_embeds=mm_emb, mm_mask=mm_msk)
            fin: List[Tuple[int, int]] = []
            for j, s in enumerate(act):
                offs[s] += cql[j]
                if offs[s] >= ql[s]:
                    fin.append((s, j * cqb + cql[j] - 1))
            if fin:
                up_fn = self._greedy_jits.setdefault(
                    ("dev_upd_last", batch, len(fin), tuple(int(d) for d in samp.shape), tuple(int(d) for d in mout.shape)),
                    jax.jit(lambda ls, lm, sa, mo, si, ri: (ls.at[si].set(sa[ri].astype(xp.float32)), lm.at[si].set(mo[ri].astype(xp.float32))), out_shardings=(self._repl, self._repl)),
                )
                last_s_dev, last_m_dev = up_fn(last_s_dev, last_m_dev, samp, mout, self._place_repl(np.asarray([s for s, _ in fin], np.int32)), self._place_repl(np.asarray([r for _, r in fin], np.int32)))
        kvl_c, steps = [dkl[s] + ql[s] for s in range(batch)], int(num_tokens) - 1
        first_toks = mod_sampling.compiled_greedy_sample_chunked(last_s_dev, self._lm_head_nk).astype(xp.int32)
        if steps == 0:
            for s in range(batch):
                seqs[s].kv_len = kvl_c[s]
            return mtp_mod.MtpRoundResult(last_s_dev, [], last_m_dev, first_toks[:, None], None, kvl_c, hidden_lens=ql, draft_ids_device=first_toks[:, None]), first_toks, None, None
        bucket, pps = self._pick_bucket(batch), self._pps_for(kvl_c, steps)
        meta0, b_loc = self._pack_ranks(bucket, 1, pps, [0] * batch, kvl_c, kvl_c, [1] * batch, tables, 0), bucket // self._n
        inj_fn = self._greedy_jits.setdefault(("dev_inj_toks", tuple(int(d) for d in meta0.shape), batch), jax.jit(lambda m, tk, ri, ci: m.at[ri, ci].set(tk), out_shardings=self._shard_b))
        mi = inj_fn(self._put_sharded(meta0), first_toks, self._place_repl(np.asarray([s // b_loc for s in range(batch)], np.int32)), self._place_repl(np.asarray([s % b_loc for s in range(batch)], np.int32)))
        pad_fn = self._greedy_jits.setdefault(("dev_pad_h", bucket, batch, expect), jax.jit(lambda src, _b=bucket, _nb=batch, _h=expect: xp.zeros((_b, _h), xp.float32).at[:_nb].set(src), out_shardings=self._shard_b))
        out = self._exec_propose(bucket, steps, pps, mi, pad_fn(last_m_dev), skip_topk, False)
        cat_fn = self._greedy_jits.setdefault(("dev_cat_ids", batch, steps), jax.jit(lambda ft, ts, _nb=batch: xp.concatenate([ft[:, None].astype(xp.int32), ts[:_nb].astype(xp.int32)], axis=1), out_shardings=self._repl))
        draft_ids_dev = cat_fn(first_toks, out[0])
        for s in range(batch):
            seqs[s].kv_len = kvl_c[s] + steps
        return mtp_mod.MtpRoundResult(last_s_dev, [], last_m_dev, draft_ids_dev, out[1][:batch], [k + steps for k in kvl_c], hidden_lens=ql, draft_ids_device=draft_ids_dev), first_toks, None, None

    def stats(self) -> Dict[str, Any]:
        return {"dp_size": self._n, "ep_active": self._ep_active, "e_local": self._e_l, "nvfp4": self._is_nvfp4, "warmed_keys": list(self._warmed_keys), "aot": self._aot.stats() if self._aot is not None else None, "layer_compile": self._layer_exec.stats()}


def _load_mtp_weights(cfg: qcfg.Qwen38FlashNextConfig, model_dir: str, *, fp8_weights: bool, trunk_embed: Any) -> Tuple[Dict[str, Any], Any]:
    np, refs = qbt._np(), qwp.load_shard_refs(model_dir)
    keep = ("lm_head.weight",) if trunk_embed is not None else ("lm_head.weight", "model.language_model.embed_tokens.weight")
    main_refs, exp_pairs = [], {}
    nv_sufs = ((".weight_scale_2", "ws2"), (".weight_scale", "ws"), (".input_scale", "inp"), (".weight", "q"))
    for name in sorted(refs):
        if not (name.startswith("mtp.") or name in keep):
            continue
        ref, m = refs[name], qwp.map_weight_name(name, cfg)
        if ((exp_sh := m.expected_shape(cfg)) is not None and tuple(ref.shape) != tuple(exp_sh)) or ref.dtype not in m.expected_dtype:
            raise qwp.Qwen38WeightError(f"{name!r} shape/dtype mismatch")
        if m.family == "mtp_moe" and m.pattern.per_expert:
            if cfg.is_nvfp4:
                if name.endswith(".weight_scale_inv"):
                    raise qwp.Qwen38WeightError(f"NVFP4 MTP received FP8 scale {name!r}")
                if (hit := next(((name[: -len(suf)], slot) for suf, slot in nv_sufs if name.endswith(suf)), None)) is None:
                    raise qwp.Qwen38WeightError(f"unexpected NVFP4 MTP expert tensor {name!r}")
                exp_pairs.setdefault(hit[0], {})[hit[1]] = ref
            else:
                exp_pairs.setdefault(name[:-17] if name.endswith(".weight_scale_inv") else name[:-7], {})["scale" if name.endswith(".weight_scale_inv") else "q"] = ref
        else:
            main_refs.append(ref)

    brefs, req_slots = list(main_refs), (("q", "ws", "ws2", "inp") if cfg.is_nvfp4 else ("q", "scale"))
    for base, pr in sorted(exp_pairs.items()):
        if any(k not in pr for k in req_slots):
            raise qwp.Qwen38WeightError(f"MTP expert bundle incomplete for {base!r}")
        brefs.extend(pr[k] for k in req_slots)
    arrs = stio.read_tensors_batch(model_dir, brefs, native_bf16=True, allow_lru=False, error=qwp.Qwen38WeightError)
    flat = {qwp.map_weight_name(r.name, cfg).runner_key: arrs.pop(r.name) for r in main_refs}
    if cfg.is_nvfp4:
        from rtp_llm.tpu.worker.kernels.nvfp4_moe.quantize import validate_nvfp4_scales

        nv_exps: Dict[str, quant_bind.ExpertNvfp4Block] = {}
        for base, pr in sorted(exp_pairs.items()):
            q_u8, ws, ws2, inp = arrs.pop(pr["q"].name), arrs.pop(pr["ws"].name), arrs.pop(pr["ws2"].name), arrs.pop(pr["inp"].name)
            want_nk = (cfg.moe_intermediate_size, cfg.hidden_size) if base.rsplit(".", 1)[-1] in ("gate_proj", "up_proj") else (cfg.hidden_size, cfg.moe_intermediate_size)
            validate_nvfp4_scales(q_u8, ws, ws2, input_scale=inp, expected_nk=want_nk)
            nv_exps[base] = quant_bind.ExpertNvfp4Block(base, q_u8, ws, ws2, inp)
        bound = quant_bind.bind_moe_nvfp4(nv_exps, prefix="mtp.layers.0.mlp", num_experts=cfg.num_experts, inter=cfg.moe_intermediate_size, hidden=cfg.hidden_size, pop_from=nv_exps)
    else:
        fp8_exps = {base: quant_bind.ExpertFp8Block(base, arrs.pop(pr["q"].name), arrs.pop(pr["scale"].name).astype(np.float32)) for base, pr in sorted(exp_pairs.items())}
        bound = quant_bind.bind_moe_fp8(fp8_exps, prefix="mtp.layers.0.mlp", num_experts=cfg.num_experts, inter=cfg.moe_intermediate_size, hidden=cfg.hidden_size, pop_from=fp8_exps)
    if not fp8_weights:
        ref_e = quant_bind.bound_reference_experts(bound)
        bound = quant_bind.MoeFp8Bound(np.stack([np.concatenate([ref_e[e][0].T, ref_e[e][1].T], -1) for e in range(cfg.num_experts)]), np.stack([ref_e[e][2].T for e in range(cfg.num_experts)]), None, None, cfg.moe_intermediate_size, cfg.hidden_size, cfg.num_experts, fp8=False, quant_mode="bf16")

    def _take(k: str) -> Any:
        if k not in flat:
            raise qwp.Qwen38WeightError(f"MTP missing {k!r}")
        v = flat.pop(k)
        return np.asarray(v, np.float32) if v.ndim <= 1 else v

    _hc = lambda p: {"hc_norm": _take(f"{p}.hc_norm"), "mix_down": _take(f"{p}.mix_down"), "mix_up": _take(f"{p}.mix_up"), "block_inject": _take(f"{p}.block_inject") if f"{p}.block_inject" in flat else np.zeros((0,), np.float32)}
    a, m_p = "mtp.layers.0.attn", "mtp.layers.0.moe"
    jw = {
        "embed": trunk_embed if trunk_embed is not None else _take("model.embed_tokens"),
        "head": {"pre_fc_norm_embedding": _take("mtp.pre_fc_norm_embedding"), "pre_fc_norm_hidden": _take("mtp.pre_fc_norm_hidden"), "fc_embedding": _take("mtp.fc_embedding"), "fc_hidden": _take("mtp.fc_hidden"), "mixer": _hc("mtp.mixer")},
        "attn_hc": _hc("mtp.layers.0.attn_hc"), "mlp_hc": _hc("mtp.layers.0.mlp_hc"),
        "qsa": {"q_proj": _take(f"{a}.q_proj"), "k_proj": _take(f"{a}.k_proj"), "v_proj": _take(f"{a}.v_proj"), "o_proj": _take(f"{a}.o_proj"), "q_norm": _take(f"{a}.q_norm"), "k_norm": _take(f"{a}.k_norm"), "indexer": {"index_qk_proj": _take(f"{a}.indexer.index_qk"), "q_layernorm": _take(f"{a}.indexer.q_norm"), "k_layernorm": _take(f"{a}.indexer.k_norm")}},
        "moe": {"gate": _take(f"{m_p}.gate"), "shared": [_take(f"{m_p}.shared.gate_proj"), _take(f"{m_p}.shared.up_proj"), _take(f"{m_p}.shared.down_proj")], "shared_gate": _take(f"{m_p}.shared_gate"), "bound": [bound.w13_q, bound.w2_q, bound.w13_scale if bound.w13_scale is not None else np.zeros((0,), np.float32), bound.w2_scale if bound.w2_scale is not None else np.zeros((0,), np.float32)]},
    }
    return jw, _take("lm_head")


def load_mtp_face_for_runner(runner: Any, *, num_pages: int, page_tokens: int, gmm_fn: Any = None) -> Qwen38MtpFace:
    spmd, dw, rdevs, rcfg = runner._spmd_cfg, runner._device_weights, runner.devices, (runner.config or {})
    jw_raw, lm_head = _load_mtp_weights(runner.qwen38_config, runner.model_path, fp8_weights=(bool(runner.features.fp8_weights) if runner.features is not None else True), trunk_embed=(dw.main_leaf("model.embed_tokens") if (dw is not None and "model.embed_tokens" in dw) else None))
    use_dp = bool(spmd is not None and spmd.dp_decode_rs is not None and spmd.mtp_dp_ep and len(rdevs) >= int(spmd.dp_decode_rs))
    n_dp = int(spmd.dp_decode_rs) if use_dp else 1
    bks = (tuple(sorted({max(n_dp, ((int(b) + n_dp - 1) // n_dp) * n_dp) for b in rcfg["decode_buckets"] if int(b) >= 1})) or _BUCKETS) if rcfg.get("decode_buckets") else _BUCKETS
    qbks = (1, min(16, max(4, int(rcfg.get("gen_num_per_cycle") or 3) + 1))) if rcfg.get("decode_buckets") else _Q_BUCKETS
    face = Qwen38MtpFace(runner.qwen38_config, jw_raw, lm_head, num_pages=num_pages, page_tokens=page_tokens, n=n_dp, ep=bool(spmd.dp_decode_ep) if use_dp else False, gmm_fn=gmm_fn, aot_on=bool(spmd is not None and (spmd.aot_dispatch or spmd.enable_cuda_graph)), buckets=bks, q_buckets=qbks, devices=rdevs or None)
    if use_dp or (spmd is not None and (spmd.aot_dispatch or spmd.enable_cuda_graph)):
        face.warmup()
    return face


def arm_mtp_if_gated(runner: Any, *, gmm_fn: Any = None) -> bool:
    if not bool(runner.mtp_enabled) or not bool(runner.weights_ready) or not runner._mtp_device_face():
        return False
    resolve_mtp_segment_jit(runner.config, device_on=True, mtp_enabled=True, segment_jit_on=bool(runner.features.segment_jit))
    runner._mtp_device_obj = load_mtp_face_for_runner(runner, num_pages=int(runner.draft_num_blocks), page_tokens=int(runner.kv_page_tokens), gmm_fn=gmm_fn)
    return True
