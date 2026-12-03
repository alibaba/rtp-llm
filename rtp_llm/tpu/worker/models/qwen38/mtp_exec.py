# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next compiled MTP proposer (NVFP4/FP8 EP, MM commit, 1D YaRN RoPE, multi-host, p=5)."""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.modules.base import linear as lin_mod, multimodal, norms, rope as rope_mod, sampling as mod_sampling
from rtp_llm.tpu.worker.modules.hybrid import hyper_conn
from rtp_llm.tpu.worker.modules.speculative import mtp as mtp_mod
from rtp_llm.tpu.worker.runtime import aot_compile, batch_meta, layer_compile, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import ple_device, quant_bind, safetensors_io as stio, spec_bind

from . import batch_types as qbt, config as qcfg, mtp_bridge, pools_store, qsa_ops, warmup_plan, weight_patterns as qwp, weights_pools as qwl

__all__ = [
    "DeviceQsaPools", "DraftDevSeq", "MTP_SEGMENT_JIT_CONFIG_KEY", "MtpDeviceError", "MtpHcWeights",
    "MtpHeadWeights", "MtpMoeWeights", "MtpSegmentJitError", "Qwen38MtpFace", "Qwen38MtpWeights",
    "TAG_DRAFT_KV", "_BUCKETS", "_DP_AXIS", "_PPS_GRAIN", "_Q_BUCKETS", "_load_mtp_weights",
    "_mtp_step_core", "arm_mtp_if_gated", "load_mtp_face_for_runner", "resolve_mtp_segment_jit",
]


class MtpHcWeights(NamedTuple):
    hc_norm: Any
    mix_down: Any
    mix_up: Any
    block_inject: Any = None


class MtpHeadWeights(NamedTuple):
    pre_fc_norm_embedding: Any
    pre_fc_norm_hidden: Any
    fc_embedding: Any
    fc_hidden: Any
    mixer: MtpHcWeights


class MtpMoeWeights(NamedTuple):
    gate: Any
    shared: Tuple[Any, Any, Any]
    shared_gate: Any
    bound: Tuple[Any, Any, Any, Any]


class Qwen38MtpWeights(NamedTuple):
    embed: Any
    head: MtpHeadWeights
    attn_hc: MtpHcWeights
    mlp_hc: MtpHcWeights
    qsa: qbt.QsaLayerWeights
    moe: MtpMoeWeights


@dataclass
class _MtpExpertRefs:
    q: Optional[stio.TensorRef] = None
    scale: Optional[stio.TensorRef] = None
    ws: Optional[stio.TensorRef] = None
    ws2: Optional[stio.TensorRef] = None
    inp: Optional[stio.TensorRef] = None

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


def _hc_obj(d: MtpHcWeights) -> qbt.HyperConnectionWeights:
    bi = None if (d.block_inject is None or int(d.block_inject.shape[0]) == 0) else d.block_inject
    return qbt.HyperConnectionWeights(d.hc_norm, d.mix_down, d.mix_up, bi)


def _rebuild_jw(jw_rb: Any, jw_s: Sequence[Any], ep_idxs: Set[int]) -> Qwen38MtpWeights:
    return jw_rb([jw_s[i].reshape(jw_s[i].shape[1:]) if i in ep_idxs else jw_s[i] for i in range(len(jw_s))])


def _mtp_step_core(
    jax: Any, lax: Any, jnp: Any, cfg: qcfg.Qwen38FlashNextConfig, jw: Qwen38MtpWeights, meta: Any, multi: Any,
    topk_buf: Any, pools: Sequence[Any], *, bucket: int, q: int, pps: int, gmm_fn: Any, ep_axis: str, ep_size: int,
    mm_embeds: Any = None, mm_mask: Any = None, return_writes: bool = False,
) -> Tuple[Any, ...]:
    b, qq, pp = int(bucket), int(q), int(pps)
    _, o_pos, o_kvl, o_ql, o_pi, o_fl, _, _ = _mtp_layout(b, qq, pp)
    ids, pos, kvl, qlen = meta[: b * qq], meta[o_pos : o_pos + b * qq], meta[o_kvl : o_kvl + b], meta[o_ql : o_ql + b]
    pages2, freeze, pad_page = meta[o_pi : o_pi + b * pp].reshape(b, pp), meta[o_fl], meta[o_fl + 1]
    h_n, kvh, d, di, hidden, hc = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim), int(cfg.indexer_head_dim), int(cfg.hidden_size), int(cfg.hc_count)
    c, k_top, pt = int(cfg.indexer_compress_ratio), int(cfg.indexer_block_topk), int(pools[0].shape[1])
    pb, ar_bq, head = pt // c, jnp.arange(b * qq, dtype=jnp.int32), jw.head
    tok = jnp.where((ar_bq % qq) >= qlen[ar_bq // qq], pad_page * pt + ar_bq % pt, pages2[ar_bq // qq, pos // pt] * pt + pos % pt)

    emb_w = jw.embed
    emb_tok = jnp.asarray(emb_w, jnp.float32)[jnp.clip(ids, 0, max(int(emb_w.shape[0]) - 1, 0))]
    if mm_embeds is not None and mm_mask is not None:
        emb_tok = jnp.where(mm_mask.reshape(-1)[:, None], jnp.asarray(mm_embeds, jnp.float32).reshape(-1, hidden), emb_tok)
    branch = lin_mod.bf16_dot(norms.zero_centered_rms_norm(emb_tok, head.pre_fc_norm_embedding, out_dtype=jnp.float32, jnp=jnp, lax=lax), head.fc_embedding, lax=lax, jnp=jnp)
    h_nrm = norms.zero_centered_rms_norm(multi, head.pre_fc_norm_hidden, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    h = lin_mod.bf16_dot(h_nrm.reshape(-1, hc, hidden), head.fc_hidden, lax=lax, jnp=jnp).reshape(-1, hc * hidden) + jnp.concatenate([branch] * hc, axis=-1)

    mixed, inj = hyper_conn.hc_before_bf16(jnp, lax, h, _hc_obj(jw.attn_hc), hidden, hc)
    qw = jw.qsa
    _, q_idx, q_attn, gate, k_n, v_n, r_n = qsa_ops._qsa_project(jax, jnp, lax, cfg, qw, mixed)
    w_k, w_v, w_r = k_n.astype(pools[0].dtype), v_n.astype(pools[1].dtype), r_n.astype(pools[3].dtype)
    p_k, p_v = pools[0].reshape(-1, kvh, d).at[tok].set(w_k), pools[1].reshape(-1, kvh, d).at[tok].set(w_v)
    p_b, p_r = pools[2].reshape(-1, di), pools[3].reshape(-1, di).at[tok].set(w_r)
    outs, tk_rows, w_brs, w_bvs = [], [], [], []
    for s in range(b):
        lo, hi = s * qq, (s + 1) * qq
        o_s, tk_s, br_s, bv_s, p_b = mtp_bridge.mtp_seq_attn_chunked(
            lax, jnp, cfg, qw, q_idx[lo:hi], q_attn[lo:hi], gate[lo:hi], pos[lo:hi], kvl[s], qlen[s], pages2[s],
            p_k, p_v, p_b, p_r, topk_buf[lo:hi], freeze, pad_page,
            qq=qq, pp=pp, pt=pt, pb=pb, c=c, k_top=k_top, h_n=h_n, kvh=kvh, d=d, di=di, neg_val=_NEG, atol_val=_ATOL,
        )
        outs.append(o_s)
        tk_rows.append(tk_s)
        w_brs.append(br_s)
        w_bvs.append(bv_s)

    h2 = hyper_conn.hc_combine_bf16(jnp, h, outs[0] if len(outs) == 1 else jnp.concatenate(outs, 0), inj)
    mixed2, inj2 = hyper_conn.hc_before_bf16(jnp, lax, h2, _hc_obj(jw.mlp_hc), hidden, hc)
    md = jw.moe
    s13 = None if int(md.bound[2].shape[0]) == 0 else md.bound[2]
    s2 = None if int(md.bound[3].shape[0]) == 0 else md.bound[3]
    moe_o = qbt.moe_forward_qwen38(
        jax, jnp, lax, cfg, md.gate, md.shared, md.shared_gate, md.bound[0], md.bound[1], s13, s2, mixed2,
        ep_axis=ep_axis, ep_size=ep_size, gmm_fn=gmm_fn, quant_mode=("nvfp4" if (cfg.is_nvfp4 and s13 is not None and s2 is not None) else None), phase="mtp",
    )
    multi_out = hyper_conn.hc_combine_bf16(jnp, h2, moe_o, inj2)
    res = (
        qbt.hc_final_mix(jnp, lax, multi_out, _hc_obj(head.mixer), hc, hidden), multi_out,
        tk_rows[0] if len(tk_rows) == 1 else jnp.concatenate(tk_rows, 0),
        p_k.reshape(pools[0].shape), p_v.reshape(pools[1].shape), p_b.reshape(pools[2].shape), p_r.reshape(pools[3].shape),
    )
    if not return_writes:
        return res
    wb_r = w_brs[0] if len(w_brs) == 1 else jnp.concatenate(w_brs, 0)
    wb_v = w_bvs[0] if len(w_bvs) == 1 else jnp.concatenate(w_bvs, 0)
    return res + (tok, w_k, w_v, w_r, wb_r, wb_v)


class Qwen38MtpFace:
    """Compiled DP/EP MTP draft proposer supporting NVFP4/FP8, MM commit, and multi-host SPMD."""

    _err_cls = MtpDeviceError

    def __init__(
        self, cfg: qcfg.Qwen38FlashNextConfig, jw_raw: Qwen38MtpWeights, lm_head: Any, *,
        num_pages: int, page_tokens: int, n: int = 1, ep: bool = True, gmm_fn: Any = None,
        aot_on: bool = False, buckets: Sequence[int] = _BUCKETS, q_buckets: Sequence[int] = _Q_BUCKETS,
        devices: Optional[Sequence[Any]] = None, propose_steps: Optional[Sequence[int]] = None,
    ) -> None:
        if min(int(num_pages), int(page_tokens), int(n)) < 1:
            raise MtpDeviceError("invalid MTP geometry")
        jax, lax, jnp = spec_bind.require_worker_jax()
        from jax.sharding import NamedSharding, PartitionSpec as P

        self.cfg, self._jax, self._lax, self._xp, self._P = cfg, jax, lax, jnp, P
        self.num_pages, self.page_tokens, self.pad_page, self._n = int(num_pages), int(page_tokens), int(num_pages), int(n)
        self.buckets = tuple(int(b) for b in buckets if int(b) % self._n == 0) or (self._n,)
        self.q_buckets = tuple(int(q) for q in q_buckets) or _Q_BUCKETS
        self._default_propose_steps = tuple(sorted({int(s) for s in propose_steps if int(s) >= 1})) if propose_steps else ()
        self._ep_active = bool(ep) and self._n >= 2 and (int(cfg.num_experts) % self._n == 0)
        self._e_l = int(cfg.num_experts) // self._n if self._ep_active else int(cfg.num_experts)
        self._is_nvfp4 = bool(cfg.is_nvfp4) and int(jw_raw.moe.bound[2].shape[0]) > 0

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
        self._tables: Dict[int, List[int]] = {}
        self._seqs: Dict[int, DraftDevSeq] = {}
        self._topk: Dict[Tuple[int, int], Any] = {}
        self._idx_state_meta: Dict[int, Tuple[int, int, int]] = {}
        self._staged_idx_state: Dict[int, Any] = {}
        self._jit_owned: Set[int] = set()
        self._imported_pages: Set[int] = set()
        self._page_cov: Dict[int, int] = {}
        self._pending_idx_state_tails: Optional[List[Optional[int]]] = None
        self._greedy_jits: Dict[Any, Any] = {}
        self._warmed_keys: List[Tuple[int, int, int]] = []
        self._pd_role: str = "both"
        self._prefill_token_buckets: Tuple[int, ...] = ()
        self._precompile_workers: int = 0
        self._aot = aot_compile.AotDispatcher() if bool(aot_on) else None
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(jax=jax, aot_dispatcher=self._aot, label="qwen38_mtp")
        self._pool_lock = threading.RLock()
        self._clone_pools_fn = jax.jit(lambda *ps: tuple(jnp.array(p, copy=True) for p in ps), out_shardings=(self._repl,) * 4)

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

    def _place_weights(self, jw_raw: Qwen38MtpWeights, is_tpu: bool) -> None:
        np, jax, lax, jnp, P, mb = qbt._np(), self._jax, self._lax, self._xp, self._P, jw_raw.moe.bound
        nv4_q, nv4_s = ({id(mb[0]), id(mb[1])}, {id(mb[2]), id(mb[3])}) if self._is_nvfp4 else (set(), set())
        exp_ids = {id(mb[0]), id(mb[1])} | {id(mb[k]) for k in (2, 3) if int(mb[k].shape[0]) > 0}
        emb_id, sc_dt = id(jw_raw.embed), (jnp.bfloat16 if is_tpu else jnp.float32)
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

    def _record_page_cov(self, tbl: Sequence[int], dkl: int, ql: int) -> None:
        ppt = max(1, int(self.page_tokens))
        end_kv = max(0, int(dkl) + int(ql))
        end_pg = (end_kv + ppt - 1) // ppt if end_kv > 0 else 0
        for i in range(min(len(tbl), end_pg)):
            bi = int(tbl[i])
            cov = min(ppt, end_kv - i * ppt)
            if int(dkl) == 0 or cov > self._page_cov.get(bi, 0):
                self._page_cov[bi] = cov
        if int(dkl) == 0:
            for i in range(end_pg, len(tbl)):
                self._page_cov.pop(int(tbl[i]), None)

    def _is_prefix_covered(self, tbl: Sequence[int], dkl: int) -> bool:
        if dkl <= 0:
            return True
        ppt = max(1, int(self.page_tokens))
        need_pages = (dkl + ppt - 1) // ppt
        if len(tbl) < need_pages:
            return False
        for i in range(need_pages):
            need = ppt if i + 1 < need_pages else (dkl - i * ppt)
            if self._page_cov.get(int(tbl[i]), 0) < need:
                return False
        return True

    def _enter(self, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int]) -> List[DraftDevSeq]:
        with self._pool_lock:
            np = qbt._np()
            if len(block_tables) != len(draft_kv_lens) or not block_tables:
                raise MtpDeviceError("block_tables/draft_kv_lens empty or length mismatch")
            d_idx, tails, self._pending_idx_state_tails, seqs = int(self._pools[3].shape[-1]), self._pending_idx_state_tails, None, []
            for row_i, (tbl, dkl) in enumerate(zip(block_tables, draft_kv_lens)):
                if not tbl or any(not 0 <= int(b) < self.num_pages for b in tbl):
                    raise MtpDeviceError("draft block_table invalid")
                root, dkl_i = int(tbl[0]), int(dkl)
                st = self._seqs.get(root)
                all_cov = self._is_prefix_covered(tbl, dkl_i)
                tail_i = tails[row_i] if (tails is not None and row_i < len(tails)) else None
                if st is None:
                    if dkl_i != 0 and root not in self._imported_pages and not all_cov:
                        raise MtpDeviceError(f"new draft seq (root {root}) kv_len={dkl} != 0")
                    for b in tbl:
                        self._imported_pages.discard(int(b))
                    st = self._seqs[root] = DraftDevSeq(dkl_i, np.zeros((0, d_idx), np.float32))
                    if dkl_i > 0:
                        self._materialize_staged_idx_state(tbl, dkl_i, tail_i)
                elif dkl_i > st.kv_len:
                    if root not in self._imported_pages and not all_cov:
                        raise MtpDeviceError(f"draft seq (root {root}) kv_len {dkl} > pool {st.kv_len}")
                    for b in tbl:
                        self._imported_pages.discard(int(b))
                    st.kv_len = dkl_i
                    self._materialize_staged_idx_state(tbl, dkl_i, tail_i)
                elif dkl_i < st.kv_len:
                    for b in tbl:
                        self._imported_pages.discard(int(b))
                self._tables[root] = [int(b) for b in tbl]
                self._jit_owned.add(root)
                seqs.append(st)
            return seqs

    def record_idx_state_blocks(self, block_tables: Sequence[Sequence[int]], state_tails: Optional[Sequence[Optional[int]]]) -> None:
        with self._pool_lock:
            for i, tbl in enumerate(block_tables):
                if not tbl or (st := self._seqs.get(root := int(tbl[0]))) is None:
                    continue
                tpg = int(tbl[min(len(tbl) - 1, max(0, st.kv_len - 1) // self.page_tokens)])
                info = (root, tpg, int(st.kv_len))
                self._idx_state_meta[tpg] = info
                if state_tails is not None and i < len(state_tails) and state_tails[i] is not None:
                    self._idx_state_meta[int(state_tails[i])] = info

    def kv_read_draft(self, blocks: Sequence[int], tag: str, *, tp_rank: int = 0, tp_size: int = 1) -> bytes:
        with self._pool_lock:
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
        with self._pool_lock:
            np, idx_np = qbt._np(), qbt._np().asarray(blocks, qbt._np().int32)
            c, di, pt = int(self.cfg.indexer_compress_ratio), int(self.cfg.indexer_head_dim), self.page_tokens
            if tag == "draft_kv":
                self._pools[0], self._pools[1] = pd_wire.write_mha_pair_rpa_bf16(self._pools[0], self._pools[1], idx_np, payload, tp_rank, tp_size)
                for b in blocks:
                    bi = int(b)
                    self._seqs.pop(bi, None)
                    self._tables.pop(bi, None)
                    self._idx_state_meta.pop(bi, None)
                    self._imported_pages.add(bi)
                    self._page_cov[bi] = max(self._page_cov.get(bi, 0), max(1, int(self.page_tokens)))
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
        if self._aot is not None:
            return self._aot.call(key, fn, dyn, stable, pools)
        lkey = ("mtp_step", *key[1:]) if (type(key) is tuple and len(key) == 4 and key[0] == "mtp_dp_ep") else key
        if (comp := self._layer_exec._compiled.get(lkey)) is not None:
            if type(lkey) is tuple and lkey and lkey[0] == "mtp_propose":
                exp_meta = _mtp_layout(int(lkey[1]) // self._n, 1, int(lkey[3]))[-1]
                if int(dyn[0].shape[1]) != exp_meta:
                    return fn(*dyn, stable, *pools)
            return comp(*dyn, stable, *pools)
        return fn(*dyn, stable, *pools)

    def _step_fn(self, bucket: int, q: int, pps: int, *, with_mm: bool = False) -> Any:
        key = ("mtp_step_mm" if with_mm else "mtp_step", int(bucket), int(q), int(pps))

        def _build() -> Any:
            P, lax, jax, jnp = self._P, self._lax, self._jax, self._xp
            b_loc, qq, pp = int(bucket) // self._n, int(q), int(pps)
            ep_idxs, jw_rb, cfg, gmm, n = set(self._ep_indices), self._jw_rb, self.cfg, self._gmm_fn, self._n
            ep_ax, ep_sz = (_DP_AXIS if self._ep_active else ""), (self._n if self._ep_active else 1)

            def _exec(meta_l, multi_l, topk_l, jw_s, p0, p1, p2, p3, mm_e=None, mm_m=None):
                s_l, m_o, tk_o, p0o, p1o, p2o, p3o, wt, wk, wv, wr, wbr, wbv = _mtp_step_core(
                    jax, lax, jnp, cfg, _rebuild_jw(jw_rb, jw_s, ep_idxs), meta_l.reshape(-1), multi_l, topk_l, (p0, p1, p2, p3),
                    bucket=b_loc, q=qq, pps=pp, gmm_fn=gmm, ep_axis=ep_ax, ep_size=ep_sz, mm_embeds=mm_e, mm_mask=mm_m, return_writes=True,
                )
                return (s_l, m_o, tk_o, *mtp_bridge.merge_pools_slices(lax, jnp, n, (p0, p1, p2, p3), (p0o, p1o, p2o, p3o), wt, wk, wv, wr, wbr, wbv))

            body = (lambda m, h, tk, me, mk, jw, p0, p1, p2, p3: _exec(m, h, tk, jw, p0, p1, p2, p3, me, mk)) if with_mm else (lambda m, h, tk, jw, p0, p1, p2, p3: _exec(m, h, tk, jw, p0, p1, p2, p3))
            in_sp = (P(_DP_AXIS),) * (5 if with_mm else 3) + (self._jw_specs, P(), P(), P(), P())
            return spmd_mesh.shard_map_compat(jax, body, mesh=self._mesh, in_specs=in_sp, out_specs=(P(_DP_AXIS), P(_DP_AXIS), P(_DP_AXIS), P(), P(), P(), P()))

        return self._layer_exec.get_or_build(key, _build, donate_argnums=((6, 7, 8, 9) if with_mm else (4, 5, 6, 7)))

    def _propose_fn(self, bucket: int, steps: int, pps: int, skip_topk: bool, return_logits: bool, include_seed_tok: bool = False) -> Any:
        key = ("mtp_propose", int(bucket), int(steps), int(pps), bool(skip_topk), bool(return_logits), bool(include_seed_tok))

        def _build() -> Any:
            P, lax, jax, jnp = self._P, self._lax, self._jax, self._xp
            b_loc, st_n, pp = int(bucket) // self._n, int(steps), int(pps)
            ep_idxs, jw_rb, cfg, gmm, n = set(self._ep_indices), self._jw_rb, self.cfg, self._gmm_fn, self._n
            ep_ax, ep_sz = (_DP_AXIS if self._ep_active else ""), (self._n if self._ep_active else 1)
            o_pos, o_kvl, o_ql, o_fl = b_loc, 2 * b_loc, 3 * b_loc, 4 * b_loc + b_loc * pp

            def body(meta_l, multi_l, topk_l, w_st, p0, p1, p2, p3):
                jw_s, lm_nk = w_st
                jw, meta_cur, m_cur, tk_cur = _rebuild_jw(jw_rb, jw_s, ep_idxs), meta_l.reshape(-1), multi_l, topk_l
                seed_toks = meta_cur[:b_loc].astype(jnp.int32)
                act = meta_cur[o_ql : o_ql + b_loc] > 0
                act_i, tok_steps, m_steps, lg_steps = act.astype(jnp.int32), [], [], []
                for si in range(st_n):
                    s_l, m_o, tk_cur, p0o, p1o, p2o, p3o, wt, wk, wv, wr, wbr, wbv = _mtp_step_core(jax, lax, jnp, cfg, jw, meta_cur, m_cur, tk_cur, (p0, p1, p2, p3), bucket=b_loc, q=1, pps=pp, gmm_fn=gmm, ep_axis=ep_ax, ep_size=ep_sz, return_writes=True)
                    p0, p1, p2, p3 = mtp_bridge.merge_pools_slices(lax, jnp, n, (p0, p1, p2, p3), (p0o, p1o, p2o, p3o), wt, wk, wv, wr, wbr, wbv)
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
                tok_out = jnp.stack([seed_toks] + tok_steps, axis=1) if include_seed_tok else jnp.stack(tok_steps, axis=1)
                return (tok_out, jnp.stack(m_steps, axis=1), (jnp.stack(lg_steps, axis=1) if return_logits else jnp.zeros((1,), jnp.float32)), tk_cur, p0, p1, p2, p3)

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
        with self._pool_lock:
            np, b, qq, pp = qbt._np(), int(bucket), int(q), int(pps)
            tk = self._topk_buf(b, qq)
            mi = meta_stack if mtp_mod._is_jax_array(meta_stack) else self._put_sharded(meta_stack)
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
        rows_np = np.asarray(sample_rows, np.float32)
        n_r = int(rows_np.shape[0])
        b_pad = self._pick_bucket(max(1, n_r))
        if n_r < b_pad:
            pad_r = np.zeros((b_pad, int(rows_np.shape[1])), np.float32)
            pad_r[:n_r] = rows_np
            rows_np = pad_r
        x_dev = self._place_repl(rows_np)
        if not return_logits:
            return spmd_mesh.to_host_np(jax, mod_sampling.compiled_greedy_sample_chunked(x_dev, self._lm_head_nk), dtype=np.int64)[:n_r], None
        fn = self._greedy_jits.setdefault(
            (True, b_pad),
            jax.jit(lambda x, w: (lambda lg: (lg, xp.argmax(lg, axis=-1)))(lax.dot_general(x.astype(w.dtype), w, (((1,), (1,)), ((), ())), preferred_element_type=xp.float32)), out_shardings=(self._repl, self._repl)),
        )
        lg, arg = fn(x_dev, self._lm_head_nk)
        return spmd_mesh.to_host_np(jax, arg, dtype=np.int64)[:n_r], spmd_mesh.to_host_np(jax, lg, dtype=np.float32)[:n_r]

    def sample_tokens(
        self, hidden_or_logits: Any, *, temperatures: Any = None, top_ks: Any = None, top_ps: Any = None,
        rng_key: Any = None, is_logits: bool = False,
    ) -> Any:
        if temperatures is None and top_ks is None and top_ps is None and not is_logits:
            return mod_sampling.compiled_greedy_sample_chunked(hidden_or_logits, self._lm_head_nk)
        return mod_sampling.compiled_sample_tokens(hidden_or_logits, None if is_logits else self._lm_head_nk, temperatures=temperatures, top_ks=top_ks, top_ps=top_ps, rng_key=rng_key)

    def _pick_bucket(self, batch: int) -> int:
        return next((b for b in self.buckets if b >= batch), ((batch + self._n - 1) // self._n) * self._n)

    def _draft_pps_bucket(self, pages_needed: int) -> int:
        need = max(1, int(pages_needed))
        valid = self.valid_pps_buckets()
        return next((b for b in valid if need <= b), valid[-1])

    def valid_pps_buckets(self) -> Tuple[int, ...]:
        cap = max(1, int(self.num_pages))
        out = [p for p in (8, 32, 64) if p <= cap]
        p2 = 128
        while p2 <= cap:
            out.append(p2)
            p2 *= 2
        if not out:
            return (8,)
        if cap > 64 and cap not in out:
            out.append(cap)
        return tuple(out)

    def _pps_for(self, kv_lens: Sequence[int], extra: int) -> int:
        return self._draft_pps_bucket(max((int(k) + int(extra) + self.page_tokens - 1) // self.page_tokens for k in kv_lens))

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
        acc: Sequence[Sequence[int]], chunk_q: int, *, q_buckets: Optional[Sequence[int]] = None,
    ) -> Tuple[List[int], List[int], int, int, List[int], List[Sequence[int]], int, List[int], List[int]]:
        act = [s for s in range(len(ql)) if offs[s] < ql[s]]
        cql = [min(chunk_q, ql[s] - offs[s]) for s in act]
        qb_list = self.q_buckets if q_buckets is None else q_buckets
        cqb, cb = next(qb for qb in qb_list if qb >= max(cql)), self._pick_bucket(len(act))
        cdkl, ctbl = [dkl[s] + offs[s] for s in act], [tables[s] for s in act]
        cpps = self._draft_pps_bucket(max((cdkl[j] + cql[j] + self.page_tokens - 1) // self.page_tokens for j in range(len(act))))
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

    def _exec_propose(
        self, bucket: int, steps: int, pps: int, mi: Any, hi: Any, skip_topk: bool, return_logits: bool,
        *, include_seed_tok: bool = False,
    ) -> Any:
        with self._pool_lock:
            tk = self._topk_buf(bucket, 1)
            fn = self._propose_fn(bucket, steps, pps, bool(skip_topk), bool(return_logits), include_seed_tok=bool(include_seed_tok))
            out = self._call_aot(("mtp_propose", bucket, steps, pps, bool(skip_topk), bool(return_logits), bool(include_seed_tok)), fn, (mi, hi, tk), self._propose_stable, tuple(self._pools))
            self._pools[:], self._topk[(bucket, 1)] = list(out[4:]), out[3]
            return out

    def warmup(
        self, pps: Optional[int] = None, *, pps_ladder: Optional[Sequence[int]] = None,
        propose_steps: Optional[Sequence[int]] = None, include_propose_modes: Sequence[bool] = (False, True),
        workers: int = 0,
    ) -> List[Tuple[int, int, int]]:
        with self._pool_lock:
            eff_w = int(workers) if int(workers) > 0 else int(self._precompile_workers)
            return list(warmup_plan.run_mtp_warmup_plan(
                self, pps=pps, pps_ladder=pps_ladder, propose_steps=propose_steps,
                include_propose_modes=include_propose_modes, include_prefill_q_buckets=True,
                bridge_prewarm_fn=_prewarm_mtp_bridge_jobs, workers=eff_w,
            ).warmed)

    def propose(
        self, seed_tokens: Sequence[int], kv_or_hiddens: Any = None, num_or_tables: Any = None,
        draft_kv_lens: Any = None, num_tokens: Optional[int] = None, *, seed_hiddens: Any = None,
        block_tables: Any = None, return_logits: bool = False, skip_topk: bool = True,
    ) -> mtp_mod.MtpProposalResult:
        with self._pool_lock:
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
        skip_greedy: bool = False,
    ) -> mtp_mod.MtpCommitResult:
        res, _ = mtp_bridge.commit_fast(
            self, accepted_tokens, paired_hiddens, block_tables, draft_kv_lens,
            mm_features=mm_features, mm_feature_locs=mm_feature_locs, skip_greedy=skip_greedy, last_only_rows=False,
        )
        return res

    def commit_and_propose_device(
        self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]],
        draft_kv_lens: Sequence[int], num_tokens: int, *, skip_topk: bool = True,
        mm_features: Optional[Sequence[Any]] = None, mm_feature_locs: Optional[Sequence[int]] = None,
    ) -> Tuple[Any, Any, Any, Any]:
        return mtp_bridge.commit_and_propose_device(
            self, accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, num_tokens,
            skip_topk=skip_topk, mm_features=mm_features, mm_feature_locs=mm_feature_locs,
        )

    def stats(self) -> Dict[str, Any]:
        return {"dp_size": self._n, "ep_active": self._ep_active, "e_local": self._e_l, "nvfp4": self._is_nvfp4, "warmed_keys": list(self._warmed_keys), "aot": self._aot.stats() if self._aot is not None else None, "layer_compile": self._layer_exec.stats()}


def _load_mtp_weights(cfg: qcfg.Qwen38FlashNextConfig, model_dir: str, *, fp8_weights: bool, trunk_embed: Any) -> Tuple[Qwen38MtpWeights, Any]:
    np, refs = qbt._np(), qwp.load_shard_refs(model_dir)
    keep = ("lm_head.weight",) if trunk_embed is not None else ("lm_head.weight", "model.language_model.embed_tokens.weight")
    main_refs: List[stio.TensorRef] = []
    exp_pairs: Dict[str, _MtpExpertRefs] = {}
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
                er = exp_pairs.setdefault(hit[0], _MtpExpertRefs())
                if hit[1] == "ws2":
                    er.ws2 = ref
                elif hit[1] == "ws":
                    er.ws = ref
                elif hit[1] == "inp":
                    er.inp = ref
                else:
                    er.q = ref
            else:
                base_k = name[:-17] if name.endswith(".weight_scale_inv") else name[:-7]
                er = exp_pairs.setdefault(base_k, _MtpExpertRefs())
                if name.endswith(".weight_scale_inv"):
                    er.scale = ref
                else:
                    er.q = ref
        else:
            main_refs.append(ref)

    brefs = list(main_refs)
    for base, pr in sorted(exp_pairs.items()):
        if cfg.is_nvfp4:
            if pr.q is None or pr.ws is None or pr.ws2 is None or pr.inp is None:
                raise qwp.Qwen38WeightError(f"MTP expert bundle incomplete for {base!r}")
            brefs.extend((pr.q, pr.ws, pr.ws2, pr.inp))
        else:
            if pr.q is None or pr.scale is None:
                raise qwp.Qwen38WeightError(f"MTP expert bundle incomplete for {base!r}")
            brefs.extend((pr.q, pr.scale))
    arrs = stio.read_tensors_batch(model_dir, brefs, native_bf16=True, allow_lru=ple_device.resolve_ple_allow_lru(), error=qwp.Qwen38WeightError)
    flat = {qwp.map_weight_name(r.name, cfg).runner_key: arrs.pop(r.name) for r in main_refs}
    if cfg.is_nvfp4:
        from rtp_llm.tpu.worker.kernels.nvfp4_moe.quantize import validate_nvfp4_scales

        nv_exps: Dict[str, quant_bind.ExpertNvfp4Block] = {}
        for base, pr in sorted(exp_pairs.items()):
            assert pr.q is not None and pr.ws is not None and pr.ws2 is not None and pr.inp is not None
            q_u8, ws, ws2, inp = arrs.pop(pr.q.name), arrs.pop(pr.ws.name), arrs.pop(pr.ws2.name), arrs.pop(pr.inp.name)
            want_nk = (cfg.moe_intermediate_size, cfg.hidden_size) if base.rsplit(".", 1)[-1] in ("gate_proj", "up_proj") else (cfg.hidden_size, cfg.moe_intermediate_size)
            validate_nvfp4_scales(q_u8, ws, ws2, input_scale=inp, expected_nk=want_nk)
            nv_exps[base] = quant_bind.ExpertNvfp4Block(base, q_u8, ws, ws2, inp)
        bound = quant_bind.bind_moe_nvfp4(nv_exps, prefix="mtp.layers.0.mlp", num_experts=cfg.num_experts, inter=cfg.moe_intermediate_size, hidden=cfg.hidden_size, pop_from=nv_exps)
    else:
        fp8_exps: Dict[str, quant_bind.ExpertFp8Block] = {}
        for base, pr in sorted(exp_pairs.items()):
            assert pr.q is not None and pr.scale is not None
            fp8_exps[base] = quant_bind.ExpertFp8Block(base, arrs.pop(pr.q.name), arrs.pop(pr.scale.name).astype(np.float32))
        bound = quant_bind.bind_moe_fp8(fp8_exps, prefix="mtp.layers.0.mlp", num_experts=cfg.num_experts, inter=cfg.moe_intermediate_size, hidden=cfg.hidden_size, pop_from=fp8_exps)
    if not fp8_weights:
        ref_e = quant_bind.bound_reference_experts(bound)
        bound = quant_bind.MoeFp8Bound(np.stack([np.concatenate([ref_e[e][0].T, ref_e[e][1].T], -1) for e in range(cfg.num_experts)]), np.stack([ref_e[e][2].T for e in range(cfg.num_experts)]), None, None, cfg.moe_intermediate_size, cfg.hidden_size, cfg.num_experts, fp8=False, quant_mode="bf16")

    def _take(k: str) -> Any:
        if k not in flat:
            raise qwp.Qwen38WeightError(f"MTP missing {k!r}")
        v = flat.pop(k)
        return np.asarray(v, np.float32) if v.ndim <= 1 else v

    _hc = lambda p: MtpHcWeights(
        hc_norm=_take(f"{p}.hc_norm"), mix_down=_take(f"{p}.mix_down"), mix_up=_take(f"{p}.mix_up"),
        block_inject=_take(f"{p}.block_inject") if f"{p}.block_inject" in flat else np.zeros((0,), np.float32),
    )
    a, m_p = "mtp.layers.0.attn", "mtp.layers.0.moe"
    jw = Qwen38MtpWeights(
        embed=trunk_embed if trunk_embed is not None else _take("model.embed_tokens"),
        head=MtpHeadWeights(
            pre_fc_norm_embedding=_take("mtp.pre_fc_norm_embedding"),
            pre_fc_norm_hidden=_take("mtp.pre_fc_norm_hidden"),
            fc_embedding=_take("mtp.fc_embedding"),
            fc_hidden=_take("mtp.fc_hidden"),
            mixer=_hc("mtp.mixer"),
        ),
        attn_hc=_hc("mtp.layers.0.attn_hc"),
        mlp_hc=_hc("mtp.layers.0.mlp_hc"),
        qsa=qbt.QsaLayerWeights(
            q_proj=_take(f"{a}.q_proj"), k_proj=_take(f"{a}.k_proj"), v_proj=_take(f"{a}.v_proj"),
            o_proj=_take(f"{a}.o_proj"), q_norm=_take(f"{a}.q_norm"), k_norm=_take(f"{a}.k_norm"),
            indexer=qbt.QsaIndexerWeights(
                index_qk_proj=_take(f"{a}.indexer.index_qk"),
                q_layernorm=_take(f"{a}.indexer.q_norm"),
                k_layernorm=_take(f"{a}.indexer.k_norm"),
            ),
        ),
        moe=MtpMoeWeights(
            gate=_take(f"{m_p}.gate"),
            shared=(_take(f"{m_p}.shared.gate_proj"), _take(f"{m_p}.shared.up_proj"), _take(f"{m_p}.shared.down_proj")),
            shared_gate=_take(f"{m_p}.shared_gate"),
            bound=(
                bound.w13_q, bound.w2_q,
                bound.w13_scale if bound.w13_scale is not None else np.zeros((0,), np.float32),
                bound.w2_scale if bound.w2_scale is not None else np.zeros((0,), np.float32),
            ),
        ),
    )
    return jw, _take("lm_head")


def _prewarm_mtp_bridge_jobs(
    face: Any, buckets: Sequence[int], q_list: Sequence[int], pps_list: Sequence[int],
) -> List[Tuple[Any, Any, Tuple[Any, ...]]]:
    if "_lm_head_nk" not in dir(face) or "_mesh" not in dir(face) or "_greedy_jits" not in dir(face):
        return []
    jax, xp, np = face._jax, face._xp, qbt._np()
    hidden, expect = int(face.cfg.hidden_size), int(face.cfg.hc_dim)
    rep_s = lambda sh, dt=xp.float32: jax.ShapeDtypeStruct(sh, dt, sharding=face._repl)
    shb_s = lambda sh, dt=xp.int32: jax.ShapeDtypeStruct(sh, dt, sharding=face._shard_b)
    jobs: List[Tuple[Any, Any, Tuple[Any, ...]]] = []
    pf_bks = tuple(int(t) for t in face._prefill_token_buckets if int(t) > 0)
    b_list = tuple(int(b) for b in buckets)
    upd_bs = tuple(sorted(set(b_list) | {1}))
    for cb in b_list:
        for cqb in (int(q) for q in q_list):
            pk_fn = mtp_bridge.get_pack_fn(face, cb, cqb, expect)
            ix_s = rep_s((2, cb * cqb), xp.int32)
            jobs.append((("dev_pack_pad", cb, cqb, expect), pk_fn, (rep_s((cb * cqb, expect)), ix_s)))
            src_lens = [cb * cqb] + ([t for t in pf_bks if t != cb * cqb] if cqb in mtp_bridge._PREFILL_Q_BUCKETS else [])
            try:
                ix_d = face._place_repl(np.full((2, cb * cqb), -1, np.int32))
                for slen in src_lens:
                    pk_fn(face._place_repl(np.zeros((slen, expect), np.float32)), ix_d)
            except (ValueError, KeyError, IndexError):
                pass
    for cb_u in upd_bs:
        cb_samp = face._pick_bucket(cb_u)
        for cqb in (int(q) for q in q_list):
            upd_fn = mtp_bridge._get_upd_last_pad_fn(face, cb_u, cqb, hidden, expect)
            jobs.append((
                ("dev_upd_last_pad", cb_u, cqb, hidden, expect), upd_fn,
                (rep_s((cb_u, hidden)), rep_s((cb_u, expect)), shb_s((cb_samp * cqb, hidden), xp.float32), shb_s((cb_samp * cqb, expect), xp.float32), rep_s((2, cb_samp), xp.int32)),
            ))
    if face._pd_role != "prefill":
        for cb in b_list:
            b_loc = cb // face._n
            for cqb in (int(q) for q in face.q_buckets):
                for pp in (int(p) for p in pps_list):
                    m_tot = 2 * (b_loc * cqb) + 2 * b_loc + b_loc * pp + 2
                    m0_tot = 4 * b_loc + b_loc * pp + 2
                    for wp in (False, True):
                        br_fn = mtp_bridge.get_single_bridge_fn(face, cb, cqb, cb, pp, with_propose=wp)
                        jobs.append((("mtp_bridge_single", cb, cqb, cb, pp, wp), br_fn, (shb_s((cb * cqb, hidden), xp.float32), shb_s((cb * cqb, expect), xp.float32), shb_s((face._n, m_tot)), face._lm_head_nk)))
                        post_fn = mtp_bridge._get_post_bridge_fn(face, cb, cb, pp, expect, with_propose=wp)
                        m0_s = shb_s((face._n, m0_tot)) if wp else rep_s((1,), xp.int32)
                        jobs.append((("mtp_bridge_post", cb, cb, pp, expect, wp), post_fn, (rep_s((cb, hidden)), rep_s((cb, expect)), m0_s, face._lm_head_nk)))
    return jobs


def load_mtp_face_for_runner(runner: Any, *, num_pages: int, page_tokens: int, gmm_fn: Any = None) -> Qwen38MtpFace:
    spmd, dw, rdevs, rcfg = runner._spmd_cfg, runner._device_weights, runner.devices, (runner.config or {})
    jw_raw, lm_head = _load_mtp_weights(runner.qwen38_config, runner.model_path, fp8_weights=(bool(runner.features.fp8_weights) if runner.features is not None else True), trunk_embed=(dw.main_leaf("model.embed_tokens") if (dw is not None and "model.embed_tokens" in dw) else None))
    use_dp = bool(spmd is not None and spmd.dp_decode_rs is not None and spmd.mtp_dp_ep and len(rdevs) >= int(spmd.dp_decode_rs))
    n_dp = int(spmd.dp_decode_rs) if use_dp else 1
    bks = (tuple(sorted({max(n_dp, ((int(b) + n_dp - 1) // n_dp) * n_dp) for b in rcfg["decode_buckets"] if int(b) >= 1})) or _BUCKETS) if rcfg.get("decode_buckets") else _BUCKETS
    gen_n = int(rcfg.get("gen_num_per_cycle") or 3)
    qbks = (1, min(16, max(4, gen_n + 1))) if rcfg.get("decode_buckets") else _Q_BUCKETS
    face = Qwen38MtpFace(
        runner.qwen38_config, jw_raw, lm_head, num_pages=num_pages, page_tokens=page_tokens, n=n_dp,
        ep=bool(spmd.dp_decode_ep) if use_dp else False, gmm_fn=gmm_fn,
        aot_on=bool(spmd is not None and (spmd.aot_dispatch or spmd.enable_cuda_graph)),
        buckets=bks, q_buckets=qbks, devices=rdevs or None,
        propose_steps=tuple(sorted({max(1, gen_n - 1), max(1, gen_n)})),
    )
    if spmd is not None:
        face._pd_role = "prefill" if spmd.is_pd_prefill else ("decode" if spmd.is_pd_decode else "both")
        face._prefill_token_buckets = tuple(int(b) for b in spmd.prefill_token_buckets)
        face._precompile_workers = aot_compile.precompile_workers_of(spmd)
    if use_dp or (spmd is not None and (spmd.aot_dispatch or spmd.enable_cuda_graph)):
        face.warmup()
    return face


def arm_mtp_if_gated(runner: Any, *, gmm_fn: Any = None) -> bool:
    if not bool(runner.mtp_enabled) or not bool(runner.weights_ready) or not runner._mtp_device_face():
        return False
    resolve_mtp_segment_jit(runner.config, device_on=True, mtp_enabled=True, segment_jit_on=bool(runner.features.segment_jit))
    runner._mtp_device_obj = load_mtp_face_for_runner(runner, num_pages=int(runner.draft_num_blocks), page_tokens=int(runner.kv_page_tokens), gmm_fn=gmm_fn)
    return True
