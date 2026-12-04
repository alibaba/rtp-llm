# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next Regime-S DP+EP decode/verify executor (per-layer compiled, zero-copy KV)."""
from __future__ import annotations

from collections import OrderedDict
import time
import types
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.modules.attention import gdn_kda
from rtp_llm.tpu.worker.modules.base import linear as lin_mod, multimodal, norms, ple as ple_mod, rope as rope_mod
from rtp_llm.tpu.worker.modules.hybrid import hyper_conn
from rtp_llm.tpu.worker.runtime import aot_compile, layer_compile, spmd_mesh, spmd_runner
from rtp_llm.tpu.worker.weights import ple_device, quant_bind as qbind, spec_bind as sbind
from rtp_llm.tpu.worker.weights.peer_clone import SpmdScanWeightsPack

from . import pool_sharding, warmup_plan
from .batch_types import (
    QsaLayerWeights,
    SegmentBatch,
    _f8_pair_1l,
    _linear,
    _mrope_cos_sin,
    _np,
    _ple_meta_of,
    _qwen38_tpu_step_opts,
    hc_final_mix,
    moe_forward_qwen38,
    slice_batch_mm_fields,
)
from .config import Qwen38FlashNextConfig, SegmentExecError
from .qsa_ops import _qsa_project
from .rs_layout import (
    _BUCKETS, _MAX_SCORE, _MODE_SPLIT, _PAGE_KINDS, _RS_AXIS, _RsLayout, _bucket_pps,
    _build_stacked_pools, _meta_layout, _pack_ple, _pack_rs_meta, _padded_slot_rows, _pps_g, _rs_form_ok,
    _slot_rows_of, _smalls, _unstack_pool_to_table, _unstack_row_indices,
    bucket_direct_local_pages, segment_rope_meta,
)
from .rs_rollback import RsVerifyRollback, _gdn_core_step, _gdn_step, build_ragged_pad_batch, can_capture_tok0, pack_q_lens_stack
from .weights_pools import (
    _slice_per_layer_scan_weights, build_spmd_scan_weights, segment_pool_order,
    share_scan_cache_for_rs, validate_scan_build_layers,
)


class DecodeCompileKey(NamedTuple):
    phase: str
    group_sig: Tuple[Any, ...]
    bucket: int
    q_len: int
    pps: int
    p_dim: int
    s_dim: int
    has_fresh: bool = True
    capture_tok0: bool = False
    has_ragged: bool = False


def _qsa_step(
    jax: Any, jnp: Any, lax: Any, cfg: Qwen38FlashNextConfig, wq: QsaLayerWeights, mixed: Any, qk_p: Any, qv_p: Any, qi_p: Any, qr_p: Any, *,
    pos: Any, kvl: Any, pages2: Any, tok_rows: Any, slots: Any, b: int, q: int, nb_max: int, pt: int, pb: int,
    f8_qi: Any, f8_o: Any, rope_pos: Any = None, open_blk_pos0: Any = None, capture_tok0: bool = False, q_valid: Any = None,
) -> Any:
    ht, kvh, d, ni, di = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim), int(cfg.indexer_n_heads), int(cfg.indexer_head_dim)
    c, k_top = int(cfg.indexer_compress_ratio), min(int(cfg.indexer_block_topk), int(nb_max))
    _, q_idx, q_attn, gate, k_n, v_n, r_n = _qsa_project(jax, jnp, lax, cfg, wq, mixed, f8_qi, decode_fp8=True)
    pos_b = pos.reshape(b, q)
    if q_valid is not None:
        qv_32 = jnp.asarray(q_valid, jnp.int32)
        tok_mask_bq = jnp.arange(q, dtype=jnp.int32)[None, :] < qv_32[:, None]
        tok_mask = tok_mask_bq.reshape(b * q)
        tok_rows_w = jnp.where(tok_mask, tok_rows, jnp.int32((int(qk_p.shape[0]) - 1) * int(pt)))
        pos_b = jnp.where(tok_mask_bq, pos_b, jnp.int32(-1))
        now = kvl + qv_32
    else:
        tok_mask_bq, tok_rows_w, now = None, tok_rows, kvl + q
    rp_b = rope_pos.reshape(3, b, q) if rope_pos is not None else None
    cq, sq = _mrope_cos_sin(jnp, rp_b if rp_b is not None else pos_b, cfg, is_3d=(rp_b is not None))
    q_idx_r = rope_mod.apply_partial_rope(q_idx.reshape(b, q, ni, di), cq, sq, jnp=jnp)
    q_r = rope_mod.apply_partial_rope(q_attn.reshape(b, q, ht, d), cq, sq, jnp=jnp)
    k_n_rot = rope_mod.apply_partial_rope(k_n.reshape(b, q, kvh, d), cq, sq, jnp=jnp).reshape(b * q, kvh, d)
    if tok_mask_bq is not None:
        tm3 = tok_mask[:, None, None]
        k_n_rot = jnp.where(tm3, k_n_rot.astype(qk_p.dtype), jnp.zeros((), qk_p.dtype))
        v_n_w = jnp.where(tm3, v_n.astype(qv_p.dtype), jnp.zeros((), qv_p.dtype))
    else:
        k_n_rot, v_n_w = k_n_rot.astype(qk_p.dtype), v_n.astype(qv_p.dtype)
    kf_p, vf_p = qk_p.reshape(-1, kvh, d).at[tok_rows_w].set(k_n_rot), qv_p.reshape(-1, kvh, d).at[tok_rows_w].set(v_n_w)
    qk_n, qv_n = kf_p.reshape(qk_p.shape), vf_p.reshape(qv_p.shape)
    b0, cap = kvl // c, (q + c - 1) // c
    qr_prev = jnp.where((slots > 0)[:, None, None], qr_p[slots].astype(jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
    staged = jnp.concatenate([qr_prev, r_n.reshape(b, q, di).astype(jnp.bfloat16)], axis=1)
    btok = (b0[:, None, None] + jnp.arange(cap, dtype=jnp.int32)[None, :, None]) * c + jnp.arange(c, dtype=jnp.int32)[None, None, :]
    sidx = jnp.clip(jnp.where(btok < kvl[:, None, None], btok - b0[:, None, None] * c, btok - kvl[:, None, None] + c), 0, c + q - 1)
    pooled = norms.zero_centered_rms_norm(
        jnp.mean(jnp.take_along_axis(staged[:, None, :, :], jnp.broadcast_to(sidx[..., None], (b, cap, c, di)), axis=2).astype(jnp.float32), axis=2),
        wq.indexer.k_layernorm, out_dtype=jnp.float32, jnp=jnp, lax=lax,
    )
    bidx = b0[:, None] + jnp.arange(cap, dtype=jnp.int32)[None, :]
    blk_pos = bidx * c
    if rp_b is not None:
        in_step, off_in = (blk_pos >= kvl[:, None]) & (blk_pos < now[:, None]), jnp.clip(blk_pos - kvl[:, None], 0, q - 1)
        pos_step = rp_b[:, jnp.arange(b, dtype=jnp.int32)[:, None], off_in]
        ob0 = open_blk_pos0.reshape(3, b) if open_blk_pos0 is not None else rp_b[:, :, 0]
        cb, sb = _mrope_cos_sin(jnp, jnp.where(in_step[None, :, :], pos_step, ob0[:, :, None]), cfg, is_3d=True)
    else:
        cb, sb = _mrope_cos_sin(jnp, blk_pos, cfg, is_3d=False)
    prot, bf_p = rope_mod.apply_partial_rope(pooled[:, :, None, :], cb, sb, jnp=jnp)[:, :, 0, :], qi_p.reshape(-1, di)
    brows = (pages2[jnp.arange(b, dtype=jnp.int32)[:, None], bidx // pb] * pb + (bidx % pb)).reshape(-1)
    bf_p = bf_p.at[brows].set(jnp.where((((bidx * c + c) <= now[:, None]) & (slots[:, None] > 0)).reshape(-1)[:, None], prot.reshape(-1, di).astype(bf_p.dtype), bf_p[brows]))
    qi_n = bf_p.reshape(qi_p.shape)
    tail = (now // c)[:, None] * c + jnp.arange(c, dtype=jnp.int32)[None, :]
    tidx = jnp.clip(jnp.where(tail < kvl[:, None], tail - b0[:, None] * c, tail - kvl[:, None] + c), 0, c + q - 1)
    qr_n = qr_p.at[slots].set(jnp.where((tail < now[:, None])[:, :, None], jnp.take_along_axis(staged, jnp.broadcast_to(tidx[..., None], (b, c, di)), axis=1), jnp.zeros((), staged.dtype)).astype(qr_p.dtype))
    if capture_tok0:
        now0 = kvl + (jnp.minimum(qv_32, jnp.int32(1)) if q_valid is not None else 1)
        staged0 = jnp.concatenate([qr_prev, r_n.reshape(b, q, di)[:, :1].astype(jnp.bfloat16)], axis=1)
        tail0 = (now0 // c)[:, None] * c + jnp.arange(c, dtype=jnp.int32)[None, :]
        tidx0 = jnp.clip(jnp.where(tail0 < kvl[:, None], tail0 - b0[:, None] * c, tail0 - kvl[:, None] + c), 0, c)
        qr_t0 = qr_p.at[slots].set(jnp.where((tail0 < now0[:, None])[:, :, None], jnp.take_along_axis(staged0, jnp.broadcast_to(tidx0[..., None], (b, c, di)), axis=1), jnp.zeros((), staged0.dtype)).astype(qr_p.dtype))
    q_5d = jnp.asarray(q_r, jnp.bfloat16).reshape(b, q, kvh, ht // kvh, d)
    _sm = lambda a: (e := jnp.exp(a - jnp.max(a, axis=-1, keepdims=True))) / jnp.maximum(jnp.sum(e, axis=-1, keepdims=True), jnp.float32(1e-30))
    if int(nb_max) <= int(cfg.indexer_block_topk):
        w_len = int(pages2.shape[1]) * pt
        kr_raw, vs_raw, tpos = qk_n[pages2].reshape(b, w_len, kvh, d), qv_n[pages2].reshape(b, w_len, kvh, d), jnp.arange(w_len, dtype=jnp.int32)
        ok = (tpos[None, None, :] <= pos_b[:, :, None]) & (tpos[None, None, :] < now[:, None, None])
        if tok_mask_bq is not None:
            ok = ok & tok_mask_bq[:, :, None]
        ok_kv = jnp.any(ok, axis=1)[:, :, None, None]
        kr = jnp.where(ok_kv, jnp.asarray(kr_raw, jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
        vs = jnp.where(ok_kv, jnp.asarray(vs_raw, jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
        attn = jnp.where(ok[:, None, :, None, :], lax.dot_general(q_5d, kr, (((4,), (3,)), ((0, 2), (0, 2))), preferred_element_type=jnp.float32) * jnp.float32(d ** -0.5), jnp.finfo(jnp.float32).min)
        out = lax.dot_general(_sm(attn).astype(jnp.bfloat16), vs, (((4,), (1,)), ((0, 1), (0, 2))), preferred_element_type=jnp.float32).transpose(0, 2, 1, 3, 4).reshape(b * q, ht * d)
    else:
        ba, off_c = jnp.arange(int(nb_max), dtype=jnp.int32), jnp.arange(c, dtype=jnp.int32)
        ok_blk = (ba * c + c - 1)[None, None, :] <= pos_b[:, :, None]
        if tok_mask_bq is not None:
            ok_blk = ok_blk & tok_mask_bq[:, :, None]
        idx_k = bf_p[pages2[:, ba // pb] * pb + (ba % pb)].astype(jnp.bfloat16)
        idx_k = jnp.where(jnp.any(ok_blk, axis=1)[:, :, None], idx_k, jnp.zeros((), jnp.bfloat16))
        sc = jnp.sum(jnp.maximum(lax.dot_general(jnp.asarray(q_idx_r, jnp.bfloat16), idx_k, (((3,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32), jnp.float32(0.0)), axis=2) * jnp.float32(di ** -0.5)
        tv, order = lax.top_k(jnp.where(ok_blk, sc, jnp.float32(-1e9)), k_top)
        sel = jnp.where(tv > jnp.float32(-1e8), order, jnp.int32(-1))
        st_tok, tt_tok = (sel[..., None] * c + off_c[None, None, None, :]).reshape(b, q, k_top * c), ((pos_b + 1) // c * c)[:, :, None] + off_c[None, None, :]
        ok = jnp.concatenate([((sel[..., None] >= 0) & ((sel[..., None] * c + off_c) <= pos_b[:, :, None, None]) & ((sel[..., None] * c + off_c) < now[:, None, None, None])).reshape(b, q, k_top * c), (tt_tok <= pos_b[:, :, None]) & (tt_tok < now[:, None, None])], axis=-1)
        if tok_mask_bq is not None:
            ok = ok & tok_mask_bq[:, :, None]
        tok = jnp.where(ok, jnp.concatenate([st_tok, tt_tok], axis=-1), jnp.int32(0))
        pt_ix = pages2[jnp.arange(b, dtype=jnp.int32)[:, None, None], tok // pt] * pt + (tok % pt)
        ok_kv = ok[:, :, :, None, None]
        kr = jnp.where(ok_kv, jnp.asarray(kf_p[pt_ix], jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
        vs = jnp.where(ok_kv, jnp.asarray(vf_p[pt_ix], jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
        attn = jnp.where(ok[:, :, None, None, :], lax.dot_general(q_5d, kr, (((4,), (4,)), ((0, 1, 2), (0, 1, 3))), preferred_element_type=jnp.float32) * jnp.float32(d ** -0.5), jnp.finfo(jnp.float32).min)
        out = lax.dot_general(_sm(attn).astype(jnp.bfloat16), vs, (((4,), (2,)), ((0, 1, 2), (0, 1, 3))), preferred_element_type=jnp.float32).reshape(b * q, ht * d)
    has_ok = jnp.any(ok, axis=-1, keepdims=True).reshape(b * q, 1)
    out = jnp.where(has_ok, out, jnp.zeros_like(out))
    proj_o = _linear(lax, jnp, out.astype(jnp.bfloat16) * norms.sigmoid(gate, jnp=jnp).astype(jnp.bfloat16), wq.o_proj, f8_o)
    return (proj_o, qk_n, qv_n, qi_n, qr_n, qr_t0) if capture_tok0 else (proj_o, qk_n, qv_n, qi_n, qr_n)


def _pack_rs_mm(batch: Any, slots: Sequence[int], layout: _RsLayout, bucket: int, q: int, hidden: int) -> Tuple[Any, Any]:
    if not batch.mm_features:
        return None, None
    b_loc = int(bucket) // int(layout.n)
    rank_lanes = [0] * int(layout.n)
    placements: List[Tuple[int, int, Tuple[int, ...]]] = []
    for s_i in range(len(batch.seq_lens)):
        slot_r, _ = layout.slot_map[int(slots[s_i])]
        lane = rank_lanes[slot_r]
        if lane >= b_loc:
            raise ValueError(f"RS slot_map rank overflow for slot {int(slots[s_i])}: rank={slot_r} lane={lane} >= {b_loc}")
        rank_lanes[slot_r] += 1
        placements.append((int(batch.cu_q[s_i]), int(batch.cu_q[s_i + 1]), (slot_r, lane * int(q))))
    return multimodal.scatter_mm_slices_np(
        batch.mm_features, batch.mm_feature_locs, (int(layout.n), b_loc * int(q)), int(hidden), placements,
    )


class Qwen38RegimeSDecode:
    def __init__(
        self, cfg: Qwen38FlashNextConfig, store: Any, weights: Any, ple_prefix_fn: Any, *,
        n: int, kv_num_blocks: int, page_tokens: int, state_slots: int, ple_slots: int, gmm_fn: Any = None,
        ep: bool = True, alloc: bool = False, native_pool: bool = False, moe_chunk: Optional[int] = None,
        buckets: Optional[Sequence[int]] = None, aot_on: bool = False, cuda_graph_on: bool = False,
        devices: Any = None, dense_fp8_weights: Optional[bool] = None,
        ple_history: Optional[Dict[int, List[int]]] = None,
        direct_page_bucket_grain: int = 8, max_compiled_direct_shapes: int = 16,
        warmup_long_pps: Optional[Sequence[int]] = None,
    ) -> None:
        if int(n) < 1:
            raise ValueError(f"Qwen38RegimeSDecode requires n >= 1, got {n}")
        self._cfg, self._store, self._weights, self._ple_prefix = cfg, store, weights, ple_prefix_fn
        if ple_history is not None:
            self._ple_history: Optional[Dict[int, List[int]]] = ple_history
        elif type(ple_prefix_fn) is types.MethodType:
            self._ple_history = ple_prefix_fn.__self__._ple_history
        else:
            self._ple_history = None
        self._n, self._moe_chunk, self._dense_fp8_weights = int(n), moe_chunk, dense_fp8_weights
        self._kv_num_blocks, self._page_tokens = int(kv_num_blocks), int(page_tokens)
        self._state_slots, self._ple_slots, self._pad_page = int(state_slots), int(ple_slots), int(kv_num_blocks) - 1
        self._buckets = tuple(int(b) for b in buckets) if buckets is not None else _BUCKETS
        del alloc
        self._aot_on, self._cuda_graph_on, self._native_pool = (bool(aot_on) or bool(cuda_graph_on)), bool(cuda_graph_on), bool(native_pool)
        self._steps = self._disengages = 0
        self._layout: Optional[_RsLayout] = None
        self._stacked: Optional[Dict[Tuple[str, int], Any]] = None
        self._slot_rows: Optional[List[List[int]]] = None
        self._scan_pack: Optional[SpmdScanWeightsPack] = None
        self._order = segment_pool_order(cfg)
        self._layers = [weights.layer(i) for i in range(cfg.num_hidden_layers)]
        self._embed_f32, self._mixer = weights.embed(), weights.mixer()
        self._ple_layers = tuple(sorted(int(l) for l in cfg.ple_layers))
        self._ple_on_device = self._weights_ready = False
        self._ple_dev_meta: Tuple[Tuple[int, int, int, float, str], ...] = ()
        self._compiled: Dict[Tuple[int, int, int, bool], float] = {}
        self._warmed_keys: List[Tuple[int, int, int, bool]] = []
        self._page_bucket_grain = max(1, int(direct_page_bucket_grain))
        self._max_compiled_direct_shapes = max(1, int(max_compiled_direct_shapes))
        self._warmup_long_pps = tuple(sorted({int(p) for p in warmup_long_pps if int(p) > 64})) if warmup_long_pps else ()
        self._min_direct_local_pages = (
            bucket_direct_local_pages(
                min(self._kv_num_blocks, max(65, (self._kv_num_blocks + self._n - 1) // self._n)),
                grain=self._page_bucket_grain,
            )
            if self._native_pool
            else 0
        )
        self._direct_shape_lru: OrderedDict[Tuple[int, int, int, int], Set[Any]] = OrderedDict()
        self._warmed_direct_shapes: Set[Tuple[int, int, int, int]] = set()
        self._row_gather_cache: Dict[Any, Any] = {}
        self._shard_row_gather_cache: Dict[Any, Any] = {}
        self._mask_zero_cache: Dict[Any, Any] = {}
        self._verify_rb, self._ep_req = RsVerifyRollback(), (bool(ep) and self._n >= 2)
        self._layer_w: Tuple[Any, ...] = ()
        self._layer_w_specs: Tuple[Any, ...] = ()
        self._layer_sigs: Tuple[Tuple[bool, bool], ...] = ()
        self._layer_groups: Tuple[layer_compile.LayerGroupSpec, ...] = ()
        self._p_slots: Tuple[int, ...] = ()
        self._ple_tbls: Tuple[Any, ...] = ()
        self._emb_stable: Any = None
        self._m_flat_stable: Tuple[Any, ...] = ()
        self._group_meta: Tuple[Any, ...] = ()
        sc_c = weights._spmd_scan_cache
        pre_ep = int(sc_c.ep_sz) if (type(sc_c) is SpmdScanWeightsPack and sc_c.pre_stacked) else 0
        self._ep_active, self._ep_reason, self._e_total, self._e_l = qbind.resolve_ep_geometry(self._layers, self._n, False, self._ep_req, prestacked_ep_sz=pre_ep)
        jax, lax, jnp = sbind.require_worker_jax()
        from jax.sharding import NamedSharding, PartitionSpec as P

        self._jax, self._xp, self._P, self._put = jax, jnp, P, jax.device_put
        devs = list(devices) if devices is not None else list(jax.devices())
        if len(devs) < self._n:
            raise RuntimeError(f"Qwen38RegimeSDecode needs {self._n} devices, found {len(devs)}")
        self._mesh = spmd_mesh.build_stage_mesh(devs, (self._n,), (_RS_AXIS,))
        self._devices = list(self._mesh.devices.flat)
        self._shard_b, self._repl, self._gmm_fn = NamedSharding(self._mesh, P(_RS_AXIS)), NamedSharding(self._mesh, P()), gmm_fn
        if self._gmm_fn is None and str(jax.default_backend()) == "tpu" and not bool(cfg.is_nvfp4):
            from rtp_llm.tpu.worker.kernels.gmm import fused_moe_gmm
            self._gmm_fn = fused_moe_gmm
        self._ep_gmm_fn = qbind.make_ep_gmm(self._gmm_fn, jax, lax, jnp, self._n, self._e_l, is_nvfp4=bool(cfg.is_nvfp4)) if (self._ep_active and self._gmm_fn is not None) else None
        self._aot = aot_compile.AotDispatcher() if self._aot_on else None
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(jax=jax, aot_dispatcher=self._aot, extra_compiler_options=_qwen38_tpu_step_opts(jax, jnp), label="qwen38_decode")

    def _store_table(self, key: Tuple[str, int]) -> Dict[int, Any]:
        return self._store._by_kind[key[0]]

    def _effective_buckets(self) -> Tuple[int, ...]:
        return tuple(b for b in self._buckets if b % self._n == 0) or (self._n,)

    def _resolve_ple_dev(self) -> Tuple[bool, Tuple[Any, ...], Tuple[Tuple[int, int, int, float, str], ...]]:
        tbls, meta = [], []
        for lyr in self._ple_layers:
            m = _ple_meta_of(self._layers[lyr].ple_lookup)
            if m is None or type(m[0]) is not ple_device.PleTableDevice or (sh := m[0].sharded_for_mesh(self._jax, self._mesh, self._shard_b)) is None:
                return False, (), ()
            tbls.append(sh)
            meta.append((m[0].rows_per_rank, m[0].pack_rows, m[0].head_dim, float(m[0].scale), str(m[0].ple_dtype)))
        return bool(tbls), tuple(tbls), tuple(meta)

    def ensure_weights_placed(self) -> None:
        if self._weights_ready:
            return
        np, P, sh_c = _np(), self._P, self._weights._spmd_scan_cache
        dense_fp8 = bool(self._dense_fp8_weights) if self._dense_fp8_weights is not None else bool(self._weights.dw.plan.dense_fp8)
        sc = share_scan_cache_for_rs(sh_c, self, P, _RS_AXIS) if sh_c is not None else None
        if sc is None:
            validate_scan_build_layers(self._layers, SegmentExecError, "unstacked MoE buffers released and cached scan pack unavailable/topology mismatch")
            sc = build_spmd_scan_weights(
                self._cfg, self._layers, self._mixer, jax=self._jax, lax=self._jax.lax, jnp=self._xp, mesh=self._mesh,
                cp_sz=self._n, tp_sz=1, ep_sz=(self._n if self._ep_active else 1), P=P, ep_axes=(_RS_AXIS, None), dense_fp8_weights=dense_fp8,
            )
        emb = sc.embed_bf16 if sc.embed_bf16 is not None else spmd_mesh.put_host_array_to_global_sharding(self._jax, self._embed_f32, np.shape(self._embed_f32), self._repl, dtype=self._xp.bfloat16)
        self._ple_on_device, self._ple_tbls, self._ple_dev_meta = self._resolve_ple_dev()
        self._scan_pack, self._weights_ready, self._emb_stable, self._m_flat_stable = sc, True, emb, sc.m_flat
        self._layer_w, self._layer_w_specs = _slice_per_layer_scan_weights(sc, P)
        self._layer_sigs = tuple((bool(x), bool(y)) for x, y in zip(sc.is_gdn, sc.has_ple))
        self._layer_groups, self._p_slots = layer_compile.plan_layer_groups(self._layer_sigs), tuple(int(x) for x in sc.p_slots)
        self._rebuild_group_meta()

    def _rebuild_group_meta(self) -> None:
        np, P, gm = _np(), self._P, []
        for grp in self._layer_groups:
            w_l, sp_l, p_geom, p_sls, p_scs = [], [], [], [], []
            for idx in grp.layer_indices:
                _, ple_on = self._layer_sigs[idx]
                ps = self._p_slots[idx] if ple_on else 0
                p_sls.append(ps)
                if ple_on and self._ple_on_device:
                    rpr, pr_k, hd_k, sc_k, pdt_k = self._ple_dev_meta[ps]
                    ptbl, ptbl_sp = self._ple_tbls[ps], P(_RS_AXIS)
                    p_geom.append((rpr, pr_k, hd_k, pdt_k))
                    p_scs.append(float(sc_k))
                else:
                    ptbl, ptbl_sp = (), ()
                    p_scs.append(1.0)
                w_l.append(self._layer_w[idx] + (ptbl,))
                sp_l.append(self._layer_w_specs[idx] + (ptbl_sp,))
            ps_arr, psc_arr = np.asarray(p_sls, np.int32), np.asarray(p_scs, np.float32)
            gm.append((tuple(w_l), tuple(sp_l), tuple(p_geom), spmd_mesh.put_host_array_to_global_sharding(self._jax, ps_arr, ps_arr.shape, self._repl), spmd_mesh.put_host_array_to_global_sharding(self._jax, psc_arr, psc_arr.shape, self._repl)))
        self._group_meta = tuple(gm)

    def refresh_ple_tables(self) -> bool:
        if not self._weights_ready:
            return False
        self._ple_on_device, self._ple_tbls, self._ple_dev_meta = self._resolve_ple_dev()
        self._layer_exec._jitted.clear()
        self._layer_exec._compiled.clear()
        if self._aot_on:
            self._aot = self._layer_exec.aot = aot_compile.AotDispatcher()
        self._rebuild_group_meta()
        return self._ple_on_device

    def scan_pack(self) -> Optional[SpmdScanWeightsPack]:
        return self._scan_pack

    def weights_ready(self) -> bool:
        return bool(self._weights_ready)

    def embed_bf16(self) -> Any:
        return self._emb_stable if self._weights_ready else None

    def _engage(self, layout: _RsLayout) -> None:
        np = _np()
        self._slot_rows, self._layout = _slot_rows_of(layout.slot_map, layout.n, layout.local_slots), layout
        self._stacked = _build_stacked_pools(
            lambda k, l: self._store._by_kind[k][l], self._order, layout, self._slot_rows, xp=self._xp,
            shard_put=lambda st: spmd_mesh.put_host_array_to_global_sharding(self._jax, st, np.shape(st), self._shard_b),
            native=self._native_pool, jax_mod=self._jax,
            mesh=self._mesh, shard_b=self._shard_b, store_by_kind=self._store._by_kind,
        )

    def _get_embed_fn(self, bucket: int, q: int, pps: int, has_fmap: bool = False, has_mm: bool = False) -> Tuple[Tuple[Any, ...], Any]:
        key: Tuple[Any, ...] = ("decode", "embed", int(bucket), int(q), int(pps)) if (not has_fmap and not has_mm) else ("decode", "embed", int(bucket), int(q), int(pps), bool(has_fmap), bool(has_mm))

        def _build() -> Any:
            jax, xp, cfg, P, n = self._jax, self._xp, self._cfg, self._P, self._n
            b_loc, qq, pp, pt, hc, hidden = int(bucket) // n, int(q), int(pps), self._page_tokens, int(cfg.hc_count), int(cfg.hidden_size)

            def _core(meta_s: Any, fmap: Any, mm_e: Any, mm_m: Any, emb_w: Any) -> Any:
                ids = _smalls(xp, meta_s.reshape(-1), b_loc, qq, pp, pt)[0]
                if has_fmap and fmap is not None:
                    ids = xp.where(ids < 0, fmap[xp.minimum(-ids, xp.int32(int(fmap.shape[0]) - 1))], ids)
                x = xp.asarray(emb_w, xp.float32)[xp.clip(ids, 0, max(1, int(emb_w.shape[0])) - 1)]
                if has_mm and mm_e is not None and mm_m is not None:
                    x = xp.where(mm_m.reshape(-1)[:, None], mm_e.reshape(-1, hidden).astype(xp.float32), x)
                return xp.concatenate([x] * hc, axis=-1)

            if has_fmap and has_mm:
                _body, in_sp = (lambda ms, fm, me, mm, ew: _core(ms, fm, me, mm, ew)), (P(_RS_AXIS), P(), P(_RS_AXIS), P(_RS_AXIS), P())
            elif has_fmap:
                _body, in_sp = (lambda ms, fm, ew: _core(ms, fm, None, None, ew)), (P(_RS_AXIS), P(), P())
            elif has_mm:
                _body, in_sp = (lambda ms, me, mm, ew: _core(ms, None, me, mm, ew)), (P(_RS_AXIS), P(_RS_AXIS), P(_RS_AXIS), P())
            else:
                _body, in_sp = (lambda ms, ew: _core(ms, None, None, None, ew)), (P(_RS_AXIS), P())
            return spmd_mesh.shard_map_compat(jax, _body, mesh=self._mesh, in_specs=in_sp, out_specs=P(_RS_AXIS))

        return key, self._layer_exec.get_or_build(key, _build)

    def _build_group_raw(
        self, sig: Tuple[Tuple[bool, bool], ...], grp_w_specs: Tuple[Any, ...], bucket: int, q: int, pps: int, ple_geom: Tuple[Any, ...],
        *, has_fresh: bool = True, capture_tok0: bool = False, has_ragged: bool = False,
    ) -> Callable[..., Any]:
        jax, xp, lax, cfg, P, sc, n = self._jax, self._xp, self._jax.lax, self._cfg, self._P, self._scan_pack, self._n
        assert sc is not None
        b_loc, qq, pp, pt = int(bucket) // n, int(q), int(pps), self._page_tokens
        pb, ep_on, c_ep_set = pt // int(cfg.indexer_compress_ratio), int(sc.ep_sz) > 1, set(sc.c_ep_set)
        nb_max, c_rb, g_rb, q_rb, p_rb = pp * pb, sc.c_rb, sc.g_rb, sc.q_rb, sc.p_rb
        gmm, ple_on_dev, hidden, hc = (self._ep_gmm_fn if self._ep_active else self._gmm_fn), bool(self._ple_on_device), int(cfg.hidden_size), int(cfg.hc_count)
        ep_ax, ep_sz_v, has_gdn = (_RS_AXIS if self._ep_active else ""), (int(sc.ep_sz) if self._ep_active else 1), any(g for g, _ in sig)
        cap_t0 = bool(capture_tok0) and qq > 1
        _zf1 = lambda a, sl, fr, bz: a.at[0, sl].set(xp.where(fr.reshape((bz,) + (1,) * (a.ndim - 2)), xp.zeros((), a.dtype), a[0, sl]))
        st_sp = tuple((((P(_RS_AXIS),) if ple_on else ()) + ((P(_RS_AXIS), P(_RS_AXIS)) if gdn_on else (P(_RS_AXIS),) * 4)) for gdn_on, ple_on in sig)
        st0_sp = tuple((((P(_RS_AXIS),) if ple_on else ()) + ((P(_RS_AXIS), P(_RS_AXIS)) if gdn_on else (P(_RS_AXIS),))) for gdn_on, ple_on in sig)
        meta_sp = (P(_RS_AXIS), P(_RS_AXIS), P(), P(), P(_RS_AXIS)) if has_ragged else (P(_RS_AXIS), P(_RS_AXIS), P(), P())
        cpu_scan = str(jax.default_backend()) == "cpu" and b_loc > 1

        def _body(hc_c: Any, grp_st: Any, grp_w: Any, meta: Any) -> Any:
            meta_s, ple_s, p_sl_g, p_sc_g = meta[:4]
            ql_all = meta[4].reshape(-1) if has_ragged else None
            meta_l, ple_all = meta_s.reshape(-1), ple_s.reshape(ple_s.shape[1:])
            _, pos, kvl, pages2, tok_rows, slots, fresh = _smalls(xp, meta_l, b_loc, qq, pp, pt)
            rope_pos, open_blk_pos0 = segment_rope_meta(xp, meta_l, b_loc, qq, pp)

            def _run_layers(hc_in: Any, st_in: Any, pos_i: Any, kvl_i: Any, pg_i: Any, tr_i: Any, sl_i: Any, fr_i: Any, ple_i: Any, rp_i: Any, ob_i: Any, qv_i: Any, bz: int) -> Any:
                hf = xp.any(fr_i) if has_fresh else False
                gdn_meta = gdn_kda.build_gdn_decode_meta(bz, xp, slots=sl_i) if (has_gdn and qq == 1 and not has_ragged) else None
                out_st, tok0_st, p_ord = [], [], 0
                for j, (gdn_on, ple_on) in enumerate(sig):
                    wc, wa, wp, wf8c, wf8a, ptbl_j = grp_w[j]
                    st_j, s_off = st_in[j], 0
                    a_hc, m_hc, moe_w, b_l = c_rb([wc[k].reshape(wc[k].shape[2:]) if (ep_on and k in c_ep_set) else wc[k] for k in range(len(wc))])
                    ple_out: Tuple[Any, ...] = ()
                    ple_t0: Tuple[Any, ...] = ()
                    if ple_on:
                        pc_l, s_off, ps = (lax.cond(hf, lambda x: _zf1(x, sl_i, fr_i, bz), lambda x: x, st_j[0]) if has_fresh else st_j[0]), 1, p_sl_g[j]
                        if ple_on_dev:
                            rpr, pr_k, hd_k, pdt_k = ple_geom[p_ord]
                            p_ord += 1
                            pe = ple_device.sharded_ple_lookup_body(xp, lax, ptbl_j, ple_i[ps], p_sc_g[j], rows_per_rank=rpr, pack_rows=pr_k, head_dim=hd_k, axis_name=_RS_AXIS, n_ranks=n, ple_dtype=pdt_k)
                        else:
                            pe = ple_i[ps]
                        if qv_i is not None and qq > 1:
                            pe_3, hc_3, pc_cur, pc_0, hc_l = pe.reshape(bz, qq, -1), hc_in.reshape(bz, qq, -1), pc_l[0], pc_l[0], []
                            for s_t in range(qq):
                                ho_t, pc_cur = ple_mod.ple_batched_decode_step(xp, lax, cfg, p_rb(wp), hc_3[:, s_t], pe_3[:, s_t], pc_cur, xp.where(xp.int32(s_t) < qv_i, sl_i, xp.int32(0)), b=bz, q=1)
                                hc_l.append(ho_t.reshape(bz, 1, -1))
                                if s_t == 0:
                                    pc_0 = pc_cur
                            hc_in, pc_n = xp.concatenate(hc_l, axis=1).reshape(bz * qq, -1), pc_cur
                        elif cap_t0:
                            pe_3, hc_3 = pe.reshape(bz, qq, -1), hc_in.reshape(bz, qq, -1)
                            ho_0, pc_0 = ple_mod.ple_batched_decode_step(xp, lax, cfg, p_rb(wp), hc_3[:, 0], pe_3[:, 0], pc_l[0], sl_i, b=bz, q=1)
                            ho_r, pc_n = ple_mod.ple_batched_decode_step(xp, lax, cfg, p_rb(wp), hc_3[:, 1:].reshape(bz * (qq - 1), -1), pe_3[:, 1:].reshape(bz * (qq - 1), -1), pc_0, sl_i, b=bz, q=qq - 1)
                            hc_in = xp.concatenate([ho_0.reshape(bz, 1, -1), ho_r.reshape(bz, qq - 1, -1)], axis=1).reshape(bz * qq, -1)
                        else:
                            hc_in, pc_n = ple_mod.ple_batched_decode_step(xp, lax, cfg, p_rb(wp), hc_in, pe, pc_l[0], sl_i, b=bz, q=qq)
                            pc_0 = pc_n
                        ple_out, ple_t0 = (pc_n.reshape(pc_l.shape),), (pc_0.reshape(pc_l.shape),)
                    mx, inj_a = hyper_conn.hc_before_bf16(xp, lax, hc_in, a_hc, hidden, hc)
                    if gdn_on:
                        gc_l, gr_l = lax.cond(hf, lambda op: (_zf1(op[0], sl_i, fr_i, bz), _zf1(op[1], sl_i, fr_i, bz)), lambda op: op, (st_j[s_off], st_j[s_off + 1])) if has_fresh else (st_j[s_off], st_j[s_off + 1])
                        gres = _gdn_step(jax, xp, lax, cfg, g_rb(wa), mx, gc_l[0], gr_l[0], sl_i, b=bz, q=qq, f8_qz=_f8_pair_1l(wf8a, 0), f8_o=_f8_pair_1l(wf8a, 1), gdn_meta=gdn_meta, capture_tok0=cap_t0, q_valid=qv_i)
                        ao, gc_n, gr_n = gres[:3]
                        st_upd = ple_out + (gc_n.reshape(gc_l.shape), gr_n.reshape(gr_l.shape))
                        if cap_t0:
                            tok0_st.append(ple_t0 + (gres[3].reshape(gc_l.shape), gres[4].reshape(gr_l.shape)))
                    else:
                        qk_l, qv_l, qi_l = st_j[s_off], st_j[s_off + 1], st_j[s_off + 2]
                        qr_l = lax.cond(hf, lambda x: _zf1(x, sl_i, fr_i, bz), lambda x: x, st_j[s_off + 3]) if has_fresh else st_j[s_off + 3]
                        qres = _qsa_step(
                            jax, xp, lax, cfg, q_rb(wa), mx, qk_l[0], qv_l[0], qi_l[0], qr_l[0],
                            pos=pos_i, kvl=kvl_i, pages2=pg_i, tok_rows=tr_i, slots=sl_i, b=bz, q=qq,
                            nb_max=nb_max, pt=pt, pb=pb, f8_qi=_f8_pair_1l(wf8a, 0), f8_o=_f8_pair_1l(wf8a, 1), rope_pos=rp_i, open_blk_pos0=ob_i, capture_tok0=cap_t0, q_valid=qv_i,
                        )
                        ao, qk_n, qv_n, qi_n, qr_n = qres[:5]
                        st_upd = ple_out + (qk_n.reshape(qk_l.shape), qv_n.reshape(qv_l.shape), qi_n.reshape(qi_l.shape), qr_n.reshape(qr_l.shape))
                        if cap_t0:
                            tok0_st.append(ple_t0 + (qres[5].reshape(qr_l.shape),))
                    hc_in = hyper_conn.hc_combine_bf16(xp, hc_in, ao, inj_a)
                    mx_m, inj_m = hyper_conn.hc_before_bf16(xp, lax, hc_in, m_hc, hidden, hc)
                    moe_o = moe_forward_qwen38(
                        jax, xp, lax, cfg, moe_w.gate, moe_w.shared, moe_w.shared_gate, b_l.w13_q, b_l.w2_q, b_l.w13_scale, b_l.w2_scale, mx_m,
                        ep_axis=ep_ax, ep_size=ep_sz_v, gmm_fn=gmm, fp8_sgu=_f8_pair_1l(wf8c, 0), fp8_sdn=_f8_pair_1l(wf8c, 1),
                        quant_mode=b_l.quant_mode, phase="decode",
                    )
                    hc_in = hyper_conn.hc_combine_bf16(xp, hc_in, moe_o, inj_m)
                    out_st.append(st_upd)
                return (hc_in, tuple(out_st), tuple(tok0_st)) if cap_t0 else (hc_in, tuple(out_st))

            if not cpu_scan:
                return _run_layers(hc_c, grp_st, pos, kvl, pages2, tok_rows, slots, fresh, ple_all, rope_pos, open_blk_pos0, ql_all, b_loc)
            ple_seq = ple_all.reshape(ple_all.shape[0], b_loc, qq, *ple_all.shape[2:]).swapaxes(0, 1) if ple_all.ndim >= 2 else xp.zeros((b_loc, 1), ple_all.dtype)
            qv_seq = ql_all if ql_all is not None else xp.zeros((b_loc,), xp.int32)
            _t0_slice = lambda st_t: tuple(((s[0],) if pl else ()) + ((s[1 if pl else 0], s[2 if pl else 1]) if gd else (s[(1 if pl else 0) + 3],)) for s, (gd, pl) in zip(st_t, sig))

            def _scan_seq(carry: Any, seq_in: Tuple[Any, ...]) -> Tuple[Any, Any]:
                hc_1, pos_1, kvl_1, pg_1, tr_1, sl_1, fr_1, ple_1, rp_1, ob_1, qv_1 = seq_in
                qv_arg = qv_1[None] if ql_all is not None else None
                if cap_t0:
                    st_c, t0_c = carry
                    hc_out, st_out, t0_j = _run_layers(hc_1, st_c, pos_1, kvl_1[None], pg_1[None], tr_1, sl_1[None], fr_1[None], ple_1, rp_1[:, None, :], ob_1[:, None], qv_arg, 1)
                    t0_upd = tuple(tuple(ca.at[0, sl_1].set(na[0, sl_1]) for ca, na in zip(cl, nl)) for cl, nl in zip(t0_c, t0_j))
                    return (st_out, t0_upd), hc_out
                hc_out, st_out = _run_layers(hc_1, carry, pos_1, kvl_1[None], pg_1[None], tr_1, sl_1[None], fr_1[None], ple_1, rp_1[:, None, :], ob_1[:, None], qv_arg, 1)
                return st_out, hc_out

            init_c = (grp_st, _t0_slice(grp_st)) if cap_t0 else grp_st
            fin_c, hc_out = lax.scan(_scan_seq, init_c, (hc_c.reshape(b_loc, qq, -1), pos.reshape(b_loc, qq), kvl, pages2, tok_rows.reshape(b_loc, qq), slots, fresh, ple_seq, rope_pos.swapaxes(0, 1), open_blk_pos0.swapaxes(0, 1), qv_seq))
            return (hc_out.reshape(b_loc * qq, -1), fin_c[0], fin_c[1]) if cap_t0 else (hc_out.reshape(b_loc * qq, -1), fin_c)

        out_sp = (P(_RS_AXIS), st_sp, st0_sp) if cap_t0 else (P(_RS_AXIS), st_sp)
        return spmd_mesh.shard_map_compat(jax, _body, mesh=self._mesh, in_specs=(P(_RS_AXIS), st_sp, grp_w_specs, meta_sp), out_specs=out_sp)

    def _get_group_fn(
        self, sig: Tuple[Tuple[bool, bool], ...], grp_w_specs: Tuple[Any, ...], bucket: int, q: int, pps: int, p_dim: int, s_dim: int, ple_geom: Tuple[Any, ...],
        *, has_fresh: bool = True, capture_tok0: bool = False, has_ragged: bool = False,
    ) -> Tuple[Tuple[Any, ...], Any]:
        ck = DecodeCompileKey("decode", sig, int(bucket), int(q), int(pps), int(p_dim), int(s_dim), bool(has_fresh), bool(capture_tok0 and int(q) > 1), bool(has_ragged))
        key: Tuple[Any, ...] = (ck.phase, ck.group_sig, (ck.bucket, ck.q_len, ck.pps, ck.p_dim, ck.s_dim))
        if not ck.has_fresh or ck.capture_tok0 or ck.has_ragged:
            key = key + (ck.has_fresh, ck.capture_tok0, ck.has_ragged)
        return key, self._layer_exec.get_or_build(key, lambda: self._build_group_raw(sig, grp_w_specs, bucket, q, pps, ple_geom, has_fresh=ck.has_fresh, capture_tok0=ck.capture_tok0, has_ragged=ck.has_ragged), donate_argnums=(1,))

    def _get_final_fn(self, bucket: int, q: int, capture_aux: bool) -> Tuple[Tuple[Any, ...], Any]:
        key = ("decode", "final_norm", int(bucket), int(q), bool(capture_aux))

        def _build() -> Any:
            jax, xp, lax, cfg, P, sc = self._jax, self._xp, self._jax.lax, self._cfg, self._P, self._scan_pack
            assert sc is not None
            m_rb, hc, hidden, b_loc, qq = sc.m_rb, int(cfg.hc_count), int(cfg.hidden_size), int(bucket) // self._n, int(q)
            cpu_scan = str(jax.default_backend()) == "cpu" and b_loc > 1

            def _body(h: Any, m_fl: Any) -> Tuple[Any, Any]:
                mw = m_rb(m_fl)
                mixed = lax.scan(lambda c, h1: (c, hc_final_mix(xp, lax, h1, mw, hc, hidden)), None, h.reshape(b_loc, qq, -1))[1].reshape(b_loc * qq, hidden) if cpu_scan else hc_final_mix(xp, lax, h, mw, hc, hidden)
                return mixed, (h if capture_aux else xp.zeros((1,), xp.float32))

            return spmd_mesh.shard_map_compat(jax, _body, mesh=self._mesh, in_specs=(P(_RS_AXIS), sc.m_specs), out_specs=(P(_RS_AXIS), P(_RS_AXIS) if capture_aux else P()))

        return key, self._layer_exec.get_or_build(key, _build)

    def _group_state_rs(self, grp: layer_compile.LayerGroupSpec, pools_map: Mapping[Tuple[str, int], Any]) -> Tuple[Any, ...]:
        st_l = []
        for idx in grp.layer_indices:
            gdn_on, ple_on = self._layer_sigs[idx]
            p_t = (pools_map[("ple_conv", idx)],) if ple_on else ()
            st_l.append(p_t + ((pools_map[("gdn_conv", idx)], pools_map[("gdn_recurrent", idx)]) if gdn_on else (pools_map[("qsa_k", idx)], pools_map[("qsa_v", idx)], pools_map[("indexer", idx)], pools_map[("ring", idx)])))
        return tuple(st_l)

    def _put_group_state_rs(self, grp: layer_compile.LayerGroupSpec, out_st: Tuple[Any, ...], pools_map: Dict[Tuple[str, int], Any], *, non_page_only: bool = False) -> None:
        for idx, st_j in zip(grp.layer_indices, out_st):
            gdn_on, ple_on = self._layer_sigs[idx]
            s_off = 0
            if ple_on:
                pools_map[("ple_conv", idx)], s_off = st_j[0], 1
            if gdn_on:
                pools_map[("gdn_conv", idx)], pools_map[("gdn_recurrent", idx)] = st_j[s_off], st_j[s_off + 1]
            elif non_page_only:
                pools_map[("ring", idx)] = st_j[s_off]
            else:
                pools_map[("qsa_k", idx)], pools_map[("qsa_v", idx)], pools_map[("indexer", idx)], pools_map[("ring", idx)] = st_j[s_off], st_j[s_off + 1], st_j[s_off + 2], st_j[s_off + 3]

    def _evict_overflow_direct_shapes(self) -> None:
        warm_shapes = set(self._warmed_direct_shapes)
        while len(self._direct_shape_lru) > self._max_compiled_direct_shapes:
            victim = next((sk for sk in self._direct_shape_lru if sk not in warm_shapes), None)
            if victim is None:
                break
            ev_keys = self._direct_shape_lru.pop(victim)
            still_used = {k for ks in self._direct_shape_lru.values() for k in ks}
            for k in ev_keys - still_used:
                self._layer_exec._jitted.pop(k, None)
                self._layer_exec._compiled.pop(k, None)
                self._layer_exec._donated_keys.pop(k, None)
                self._layer_exec._launch_counts.pop(k, None)
                self._layer_exec._compile_secs.pop(k, None)
            self._compiled.pop((victim[0], victim[1], victim[2], False), None)
            self._compiled.pop((victim[0], victim[1], victim[2], True), None)

    def _gather_batch_rows(self, arr: Any, row_tup: Tuple[int, ...]) -> Any:
        return self._gather_pair_rows(arr, None, row_tup)[0]

    def _gather_local_shards(self, arr: Any, row_tup: Tuple[int, ...]) -> Any:
        np = _np()
        shards = list(arr.addressable_shards)
        n_rows = int(arr.shape[0])
        ranges = []
        for s_i, sh in enumerate(shards):
            sl0 = sh.index[0]
            if type(sl0) is not slice:
                return None
            st, sp, step = sl0.indices(n_rows)
            if step != 1 or sp <= st:
                return None
            ranges.append((s_i, st, sp, sh))
        by_shard: Dict[int, List[Tuple[int, int]]] = {}
        for pos, g_idx in enumerate(row_tup):
            gi = int(g_idx)
            owner = next((s_i for s_i, st, sp, _ in ranges if st <= gi < sp), -1)
            if owner < 0:
                return None
            by_shard.setdefault(owner, []).append((pos, gi - ranges[owner][1]))
        out_np = np.empty((len(row_tup),) + tuple(int(d) for d in arr.shape[1:]), dtype=np.dtype(str(arr.dtype)))
        pieces = []
        for s_i, items in by_shard.items():
            sh = ranges[s_i][3]
            dev = spmd_mesh.ensure_local_device(self._jax, sh.device)
            s_ck = (tuple(int(d) for d in sh.data.shape), str(arr.dtype), len(items), id(dev))
            s_fn = self._shard_row_gather_cache[s_ck] if s_ck in self._shard_row_gather_cache else None
            if s_fn is None:
                if len(self._shard_row_gather_cache) >= 64:
                    self._shard_row_gather_cache.clear()
                s_fn = self._jax.jit(lambda x, ix: x[ix])
                self._shard_row_gather_cache[s_ck] = s_fn
            ix_dev = self._jax.device_put(np.asarray([li for _, li in items], np.int32), dev)
            sub = s_fn(sh.data, ix_dev)
            if "copy_to_host_async" in dir(sub):
                sub.copy_to_host_async()
            pieces.append((items, sub))
        for items, sub in pieces:
            sub_np = np.asarray(self._jax.device_get(sub))
            for k, (pos, _) in enumerate(items):
                out_np[pos] = sub_np[k]
        return self._jax.device_put(out_np, self._repl)

    def _gather_pair_rows(self, arr: Any, aux: Any, row_tup: Tuple[int, ...]) -> Tuple[Any, Any]:
        has_aux = aux is not None
        if not row_tup:
            return arr[:0], (aux[:0] if has_aux else None)
        addr_ok = spmd_mesh.is_fully_addressable(arr) and (not has_aux or spmd_mesh.is_fully_addressable(aux))
        if addr_ok:
            shards = list(arr.addressable_shards)
            if len(shards) == 1:
                ck: Any = ("local1", tuple(int(d) for d in arr.shape), str(arr.dtype), (tuple(int(d) for d in aux.shape), str(aux.dtype)) if has_aux else None, len(row_tup), spmd_runner._sharding_key(arr.sharding))
                g_fn = self._row_gather_cache[ck] if ck in self._row_gather_cache else None
                if g_fn is None:
                    if len(self._row_gather_cache) >= 64:
                        self._row_gather_cache.clear()
                    g_fn = self._jax.jit((lambda x, y, ix: (x[ix], y[ix])) if has_aux else (lambda x, ix: (x[ix], None)))
                    self._row_gather_cache[ck] = g_fn
                dev = spmd_mesh.ensure_local_device(self._jax, shards[0].device)
                ix_arr = self._jax.device_put(_np().asarray(row_tup, _np().int32), dev)
                return g_fn(arr, aux, ix_arr) if has_aux else g_fn(arr, ix_arr)
            s_out = self._gather_local_shards(arr, row_tup)
            a_out = self._gather_local_shards(aux, row_tup) if has_aux else None
            if s_out is not None and (not has_aux or a_out is not None):
                ck = ("addr_n", tuple(int(d) for d in arr.shape), str(arr.dtype), (tuple(int(d) for d in aux.shape), str(aux.dtype)) if has_aux else None, len(row_tup), spmd_runner._sharding_key(arr.sharding))
                if len(self._row_gather_cache) >= 64 and ck not in self._row_gather_cache:
                    self._row_gather_cache.clear()
                self._row_gather_cache.setdefault(ck, True)
                return s_out, a_out
        out_sh = self._shard_b if len(row_tup) % self._n == 0 else self._repl
        ck = ("spmd", tuple(int(d) for d in arr.shape), str(arr.dtype), (tuple(int(d) for d in aux.shape), str(aux.dtype)) if has_aux else None, len(row_tup), spmd_runner._sharding_key(out_sh))
        g_fn = self._row_gather_cache[ck] if ck in self._row_gather_cache else None
        if g_fn is None:
            if len(self._row_gather_cache) >= 64:
                self._row_gather_cache.clear()
            g_fn = self._jax.jit((lambda x, y, ix: (x[ix], y[ix])) if has_aux else (lambda x, ix: (x[ix], None)), out_shardings=((out_sh, out_sh) if has_aux else (out_sh, None)))
            self._row_gather_cache[ck] = g_fn
        ix_arr = spmd_mesh.put_host_array_to_global_sharding(self._jax, _np().asarray(row_tup, _np().int32), (len(row_tup),), self._repl)
        return g_fn(arr, aux, ix_arr) if has_aux else g_fn(arr, ix_arr)

    def _get_mask_zero_fn(self, shape: Tuple[int, ...], dt_str: str, sh: Any) -> Any:
        ck = (tuple(int(d) for d in shape), dt_str, spmd_runner._sharding_key(sh))
        fn = self._mask_zero_cache[ck] if ck in self._mask_zero_cache else None
        if fn is None:
            xp = self._xp
            def _zmask(a: Any, m: Any) -> Any:
                return xp.where(m.reshape(m.shape + (1,) * (a.ndim - 2)), xp.zeros((), a.dtype), a)
            fn = self._jax.jit(_zmask, out_shardings=sh) if sh is not None else _zmask
            self._mask_zero_cache[ck] = fn
        return fn

    def _prewarm_mask_zero(self, pm_sds: Mapping[Tuple[str, int], Any]) -> None:
        done: Set[Any] = set()
        for k, sds in pm_sds.items():
            if k[0] in _PAGE_KINDS:
                continue
            shp, dt_s = tuple(int(d) for d in sds.shape), str(sds.dtype)
            if (shp, dt_s) in done:
                continue
            done.add((shp, dt_s))
            fn = self._get_mask_zero_fn(shp, dt_s, self._shard_b)
            if "lower" in dir(fn):
                m_sds = self._jax.ShapeDtypeStruct(shp[:2], self._xp.bool_, sharding=self._shard_b)
                fn.lower(sds, m_sds).compile()

    def _run_whole(
        self, bucket: int, q: int, pps: int, meta_stack: Any, ple_np: Any, *,
        capture_aux: bool = False, future_token_map: Any = None, mm_embeds_stack: Any = None, mm_mask_stack: Any = None,
        has_fresh: bool = True, capture_tok0: bool = False, q_lens_stack: Any = None,
    ) -> Any:
        np = _np()
        self.ensure_weights_placed()
        assert self._stacked is not None and self._scan_pack is not None
        put_b = lambda a: spmd_mesh.put_host_array_to_global_sharding(self._jax, a, np.shape(a), self._shard_b)
        m_dev, p_dev, t0 = put_b(meta_stack), put_b(ple_np), time.perf_counter()
        ql_dev = put_b(q_lens_stack) if q_lens_stack is not None else None
        cap_t0, has_rag = bool(capture_tok0 and int(q) > 1), (ql_dev is not None)
        raw_p_dim = int(self._stacked[("qsa_k", int(self._cfg.full_attn_layers[0]))].shape[1]) if self._cfg.full_attn_layers else 0
        p_dim = bucket_direct_local_pages(raw_p_dim, grain=self._page_bucket_grain) if raw_p_dim > 0 else 0
        s_dim = int(self._stacked[next(k for k in self._order if k[0] not in _PAGE_KINDS)].shape[1]) if any(k[0] not in _PAGE_KINDS for k in self._order) else 0
        has_fmap, has_mm = (future_token_map is not None), (mm_embeds_stack is not None and mm_mask_stack is not None)
        ek, _ = self._get_embed_fn(bucket, q, pps, has_fmap=has_fmap, has_mm=has_mm)
        tracked_keys: Set[Any] = {ek}
        e_head: Tuple[Any, ...] = (m_dev,)
        if has_fmap:
            e_head = e_head + (spmd_mesh.put_host_array_to_global_sharding(self._jax, future_token_map, np.shape(future_token_map), self._repl),)
        if has_mm:
            h = self._layer_exec.call_executable(ek, e_head + (put_b(mm_embeds_stack), put_b(mm_mask_stack), self._emb_stable))
        else:
            h = self._layer_exec.call_executable(ek, e_head + (self._emb_stable,), aot_head=e_head, aot_stable=self._emb_stable, aot_tail=())
        tok0_snaps: Optional[Dict[Tuple[str, int], Any]] = {} if cap_t0 else None
        for grp, (grp_w, grp_sp, p_geom, p_sl_g, p_sc_g) in zip(self._layer_groups, self._group_meta):
            gk, _ = self._get_group_fn(grp.sig, grp_sp, bucket, q, pps, p_dim, s_dim, p_geom, has_fresh=has_fresh, capture_tok0=cap_t0, has_ragged=has_rag)
            tracked_keys.add(gk)
            g_meta = (m_dev, p_dev, p_sl_g, p_sc_g, ql_dev) if has_rag else (m_dev, p_dev, p_sl_g, p_sc_g)
            gres = self._layer_exec.call_executable(gk, (h, self._group_state_rs(grp, self._stacked), grp_w, g_meta))
            h = gres[0]
            self._put_group_state_rs(grp, gres[1], self._stacked)
            if tok0_snaps is not None:
                self._put_group_state_rs(grp, gres[2], tok0_snaps, non_page_only=True)
        fk, _ = self._get_final_fn(bucket, q, capture_aux)
        tracked_keys.add(fk)
        sample, aux = self._layer_exec.call_executable(fk, (h, self._m_flat_stable), aot_head=(h,), aot_stable=self._m_flat_stable, aot_tail=())
        self._compiled.setdefault((int(bucket), int(q), int(pps), bool(capture_aux)), time.perf_counter() - t0)
        shape_key = (int(bucket), int(q), int(pps), int(p_dim))
        prev_ks = self._direct_shape_lru.pop(shape_key, set())
        self._direct_shape_lru[shape_key] = prev_ks | tracked_keys
        self._evict_overflow_direct_shapes()
        return (sample, aux, tok0_snaps) if cap_t0 else ((sample, aux) if capture_aux else sample)

    def prepare_batch(self, batch: SegmentBatch, slots: Sequence[int], *, skip_zero_slots: bool = False, spmd_prefill: Any = None, enumerating: bool = False) -> Tuple[SegmentBatch, List[int]]:
        del skip_zero_slots, spmd_prefill, enumerating
        return batch, list(slots)

    def _try_forward_ragged(self, batch: SegmentBatch, q_all: Sequence[int], slots: Sequence[int], *, capture_aux: bool, enumerating: bool, future_token_map: Any = None) -> Optional[Any]:
        q_pad, pt, c = max(int(q) for q in q_all), self._page_tokens, int(self._cfg.indexer_compress_ratio)
        pad_b = build_ragged_pad_batch(batch, q_all, q_pad, pt, c, pt // c, self._pad_page) if q_pad <= _MODE_SPLIT else None
        self._verify_rb.before_step(self, batch, slots, enumerating=enumerating)
        if pad_b is not None:
            res = self.try_forward(
                pad_b, [q_pad] * len(q_all), slots, capture_aux=capture_aux, raw_batch=pad_b, enumerating=enumerating,
                _skip_rb=True, future_token_map=future_token_map, _orig_q_all=q_all, _orig_batch=batch,
            )
            if res is not None:
                return res
        groups: Dict[int, List[int]] = {}
        eff_bks, planned = self._effective_buckets(), []
        for s, qv in enumerate(q_all):
            groups.setdefault(int(qv), []).append(s)
        for qv, idxs in groups.items():
            slens, sub_sl, slices = tuple(int(batch.seq_lens[s]) for s in idxs), [int(slots[s]) for s in idxs], [(int(batch.cu_q[s]), int(batch.cu_q[s + 1])) for s in idxs]
            mm_f = slice_batch_mm_fields(batch, slices)
            sub = SegmentBatch(
                tuple(int(t) for lo, hi in slices for t in batch.token_ids[lo:hi]), tuple(int(p) for lo, hi in slices for p in batch.positions[lo:hi]),
                slens, (qv,) * len(idxs), tuple(qv * i for i in range(len(idxs) + 1)), tuple(batch.block_tables[s] for s in idxs), batch.mode,
                rope_positions=mm_f.rope_positions, mm_features=mm_f.mm_features, mm_feature_locs=mm_f.mm_feature_locs,
                text_tokens_mask=mm_f.text_tokens_mask, mm_extra_input=mm_f.mm_extra_input,
            )
            if (str(sub.mode) == "prefill" and min(slens) == 0) or _rs_form_ok(self._cfg, sub, [qv] * len(idxs), n=self._n, slots=sub_sl, kv_num_blocks=self._kv_num_blocks, buckets=eff_bks, page_tokens=self._page_tokens, pps_grain=_pps_g(max(p + qv for p in slens), self._page_tokens), min_local_pages=self._min_direct_local_pages) is None:
                return None
            planned.append((qv, idxs, sub, [qv] * len(idxs), sub_sl))
        r_ch: List[Any] = [None] * len(q_all)
        a_ch: List[Any] = [None] * len(q_all)
        for qv, idxs, sub, ql, ssl in planned:
            if (so := self.try_forward(sub, ql, ssl, capture_aux=capture_aux, raw_batch=sub, enumerating=False, _skip_rb=True, future_token_map=future_token_map)) is None:
                return None
            ss, sa = so if capture_aux else (so, None)
            for k, s in enumerate(idxs):
                r_ch[s] = ss[k * qv : (k + 1) * qv]
                if capture_aux:
                    a_ch[s] = sa[k * qv : (k + 1) * qv]
        return (self._xp.concatenate(r_ch, axis=0), self._xp.concatenate(a_ch, axis=0)) if capture_aux else self._xp.concatenate(r_ch, axis=0)

    def _try_incremental_admit(
        self, batch: SegmentBatch, q_all: Sequence[int], slots: Sequence[int], eff_bks: Sequence[int], pps_g: int,
    ) -> Optional[Tuple[int, int, int, _RsLayout]]:
        if self._layout is None or self._stacked is None or not self._layout._is_direct:
            return None
        num_seqs, n_i = len(batch.seq_lens), self._n
        if n_i < 1 or num_seqs < 1 or len(slots) < num_seqs or len({int(q) for q in q_all}) != 1:
            return None
        q = int(q_all[0])
        bucket = next((int(b) for b in sorted(eff_bks) if int(b) >= num_seqs), None)
        if q < 1 or bucket is None or bucket > self._layout.bucket or bucket * q > _MODE_SPLIT * 16384 or (q > _MODE_SPLIT and batch.mode != "prefill"):
            return None
        if str(batch.mode) == "prefill" and min(int(p) for p in batch.seq_lens) == 0:
            return None
        pt, c, pad_page = self._page_tokens, int(self._cfg.indexer_compress_ratio), self._pad_page
        pps = _bucket_pps(max(1, -(-max(int(p) + q for p in batch.seq_lens) // pt)), pps_g, self._kv_num_blocks)
        pb, seen_p = pt // c, {}
        if pps > self._kv_num_blocks or q * int(self._cfg.indexer_n_heads) * (pps * pb) > _MAX_SCORE:
            return None
        for s, row in enumerate(batch.block_tables):
            ps, ns = int(batch.seq_lens[s]), int(batch.seq_lens[s]) + q
            lo, hi = min(ps // pt, (ps // c) // pb), max(-(-ns // pt), ((ns // c - 1) // pb) + 1)
            if any(not 0 <= int(p) < pad_page for p in row) or len(row) < hi or list(batch.positions[s * q : (s + 1) * q]) != list(range(ps, ns)):
                return None
            for idx in range(lo, hi):
                if seen_p.setdefault(int(row[idx]), s) != s:
                    return None
        raw_rs = [batch.block_tables[s][: min(len(batch.block_tables[s]), pps, max(1, -(-(int(batch.seq_lens[s]) + int(q_all[s])) // pt)))] for s in range(num_seqs)]
        seq_pages = [[int(p) for p in r if int(p) != pad_page] for r in raw_rs]
        if any(not ps_l for ps_l in seq_pages):
            return None
        write_pages = [{int(raw_rs[s][bi]) for bi in range(int(batch.seq_lens[s]) // pt, min((int(batch.seq_lens[s]) + int(q_all[s]) - 1) // pt + 1, len(raw_rs[s]))) if int(raw_rs[s][bi]) != pad_page} for s in range(num_seqs)]
        inc = pool_sharding.try_incremental_layout(self._layout, seq_pages, slots[:num_seqs], write_pages)
        if inc is None:
            return None
        new_lay, admit_pages, admit_slots = inc
        pool_sharding.incremental_admit(
            self._jax, self._mesh, self._shard_b, self._stacked, self._store._by_kind, self._order, admit_pages, admit_slots,
        )
        self._layout = new_lay
        self._slot_rows = _slot_rows_of(new_lay.slot_map, new_lay.n, new_lay.local_slots)
        return new_lay.bucket, q, pps, new_lay

    def try_forward(
        self, batch: SegmentBatch, q_all: Sequence[int], slots: Sequence[int], *, capture_aux: bool = False,
        raw_batch: Any = None, enumerating: bool = False, _skip_rb: bool = False, future_token_map: Any = None,
        _orig_q_all: Optional[Sequence[int]] = None, _orig_batch: Any = None,
    ) -> Optional[Any]:
        if not _skip_rb and len(batch.seq_lens) > 1 and len({int(q) for q in q_all}) > 1 and all(int(q) >= 1 for q in q_all):
            return self._try_forward_ragged(batch, q_all, slots, capture_aux=capture_aux, enumerating=enumerating, future_token_map=future_token_map)
        if not _skip_rb:
            self._verify_rb.before_step(self, batch, slots, enumerating=enumerating)
        pps_g, eff_bks = _pps_g(max((int(p) + int(q) for p, q in zip(batch.seq_lens, q_all)), default=1), self._page_tokens), self._effective_buckets()
        geom = _rs_form_ok(
            self._cfg, batch, q_all, n=self._n, slots=slots, kv_num_blocks=self._kv_num_blocks, buckets=eff_bks,
            page_tokens=self._page_tokens, layout=self._layout, pps_grain=pps_g,
            page_bucket_grain=self._page_bucket_grain, min_local_pages=self._min_direct_local_pages,
        )
        if geom is None and self._native_pool and self._stacked is not None and self._layout is not None:
            geom = self._try_incremental_admit(batch, q_all, slots, eff_bks, pps_g)
        if geom is None:
            prev_lay = self._layout
            self.disengage()
            rb = raw_batch if raw_batch is not None else batch
            if rb.seq_lens and (str(rb.mode) != "prefill" or min(int(p) for p in rb.seq_lens) > 0):
                batch = rb
                geom = _rs_form_ok(
                    self._cfg, rb, q_all, n=self._n, slots=slots, kv_num_blocks=self._kv_num_blocks,
                    buckets=eff_bks, page_tokens=self._page_tokens, pps_grain=pps_g,
                    prev_layout=prev_lay, page_bucket_grain=self._page_bucket_grain, min_local_pages=self._min_direct_local_pages,
                )
            if geom is None:
                return None
        bucket, q, pps, layout = geom
        if self._stacked is None:
            self._engage(layout)
        meta_s = _pack_rs_meta(layout, q, pps, batch, slots, self._pad_page, store=self._store, compress_ratio=int(self._cfg.indexer_compress_ratio), advance_store=False)
        mm_emb_s, mm_mask_s = _pack_rs_mm(batch, slots, layout, bucket, q, int(self._cfg.hidden_size))
        self.ensure_weights_placed()
        ple_np = _pack_ple(self._cfg, self._layers, self._ple_prefix, batch, slots, bucket, q, self._n, on_device=self._ple_on_device, layout=layout)
        if enumerating and q > 1:
            self._verify_rb.snapshot(self, batch, slots, layout, bucket, q, pps)
        adv_b = _orig_batch if _orig_batch is not None else batch
        for s_i in range(len(adv_b.seq_lens)):
            rp_s, _ = self._store.resolve_seq_rope_positions(adv_b, s_i, int(slots[s_i]))
            self._store.advance_seq_rope_state(adv_b, s_i, int(slots[s_i]), rp_s, compress_ratio=int(self._cfg.indexer_compress_ratio))
        has_mm = mm_emb_s is not None and mm_mask_s is not None
        has_fresh = any(int(v) == 0 for v in batch.seq_lens)
        cap_t0 = enumerating and q > 1 and _orig_q_all is None and can_capture_tok0(self._jax, self._stacked, self._n)
        ql_stack = pack_q_lens_stack(layout, slots, _orig_q_all) if _orig_q_all is not None else None
        res = self._run_whole(
            bucket, q, pps, meta_s, ple_np, capture_aux=capture_aux, future_token_map=future_token_map,
            mm_embeds_stack=(mm_emb_s if has_mm else None), mm_mask_stack=(mm_mask_s if has_mm else None),
            has_fresh=has_fresh, capture_tok0=cap_t0, q_lens_stack=ql_stack,
        )
        if cap_t0:
            sample, aux, tok0_snaps = res
            self._verify_rb.attach_post_tok0(tok0_snaps)
        else:
            sample, aux = res if capture_aux else (res, None)
        self._steps += 1
        b_loc = int(bucket) // self._n
        rank_pos = [0] * self._n
        out_seq_idxs: List[int] = []
        for sl in slots[: len(batch.seq_lens)]:
            r_s = layout.slot_map[int(sl)][0]
            out_seq_idxs.append(r_s * b_loc + rank_pos[r_s])
            rank_pos[r_s] += 1
        contiguous = out_seq_idxs == list(range(len(batch.seq_lens)))
        n_rows = len(batch.seq_lens) * q
        if _orig_q_all is not None:
            row_tup = tuple(idx * q + qi for idx, qv in zip(out_seq_idxs, _orig_q_all) for qi in range(int(qv)))
            sample, aux = self._gather_pair_rows(sample, (aux if capture_aux else None), row_tup)
        elif not contiguous:
            row_tup = tuple(idx * q + qi for idx in out_seq_idxs for qi in range(q))
            sample, aux = self._gather_pair_rows(sample, (aux if capture_aux else None), row_tup)
        elif n_rows != int(sample.shape[0]):
            sample = sample[:n_rows]
            if capture_aux and aux is not None:
                aux = aux[:n_rows]
        return (sample, aux) if capture_aux else sample

    def adopt_to_store(self) -> None:
        if self._stacked is None or self._layout is None:
            return
        srows = self._slot_rows
        assert srows is not None
        if self._native_pool:
            pool_sharding.unstack_pool_to_store_on_device(
                self._jax, self._mesh, self._stacked, self._store._by_kind,
                _unstack_row_indices(self._layout), _padded_slot_rows(srows, self._layout.local_slots), self._pad_page,
            )
            return
        for (knd, lyr), st in self._stacked.items():
            _unstack_pool_to_table(self._store._by_kind[knd], lyr, knd, st, self._layout, srows, put=self._put, device=self._weights.device_of(lyr), jax_mod=self._jax)

    def disengage(self) -> None:
        if self._stacked is not None:
            self.adopt_to_store()
            self._stacked = self._layout = None
            self._disengages += 1

    def _zero_warmup_kv_and_scratch(self) -> None:
        if self._store is None:
            return
        np = _np()
        self._store.zero_slot(0)
        n_warm, pad_p = min(32, int(self._kv_num_blocks)), int(self._pad_page)
        zc: Dict[Any, Any] = {}
        for kind in ("qsa_k", "qsa_v", "indexer"):
            tbl = self._store._by_kind[kind] if kind in self._store._by_kind else None
            if not tbl:
                continue
            for lyr, arr in list(tbl.items()):
                if type(arr) is np.ndarray:
                    if n_warm > 0:
                        arr[:n_warm] = 0
                    if 0 <= pad_p < int(arr.shape[0]):
                        arr[pad_p] = 0
                else:
                    sh = arr.sharding
                    ck = (tuple(int(d) for d in arr.shape), str(arr.dtype), spmd_runner._sharding_key(sh))
                    fn = zc[ck] if ck in zc else None
                    if fn is None:
                        def _z(a: Any, _nw: int = n_warm, _pp: int = pad_p) -> Any:
                            out = a.at[:_nw].set(0) if _nw > 0 else a
                            return out.at[_pp].set(0) if 0 <= _pp < int(a.shape[0]) else out
                        fn = self._jax.jit(_z, out_shardings=sh) if sh is not None else _z
                        zc[ck] = fn
                    tbl[lyr] = fn(arr)

    def warmup(
        self, buckets: Optional[Sequence[int]] = None, *, q_ladder: Sequence[int] = (1,),
        capture_aux_modes: Sequence[bool] = (False,), workers: int = 0, pps_ladder: Optional[Sequence[int]] = None,
    ) -> List[Tuple[int, int, int, bool]]:
        aot_compile.prewarm_tpu_wheel_imports()
        return list(warmup_plan.run_decode_rs_warmup_plan(
            self, buckets, q_ladder=q_ladder, capture_aux_modes=capture_aux_modes,
            workers=workers, pps_ladder=pps_ladder,
        ).warmed)

    def whole_stats(self) -> Dict[str, Any]:
        return {
            "whole_step": True, "ple_on_device": self._ple_on_device, "aot_dispatch": self._aot_on, "enable_cuda_graph": self._cuda_graph_on,
            "compiled_keys": sorted(self._compiled), "warmed_keys": list(self._warmed_keys),
            "aot": self._aot.stats() if self._aot is not None else None, "layer_compile": self._layer_exec.stats(),
        }

    def state(self) -> Dict[str, Any]:
        return {
            "steps": self._steps, "n": self._n, "layout": self._layout.as_dict() if self._layout else None,
            "geometries": [{"bucket": k[0], "q": k[1], "pps": k[2], "first_step_s": round(v, 1)} for k, v in sorted(self._compiled.items())],
            "backend": "jax", "native_pool": self._native_pool, "disengages": self._disengages,
            "alloc": None, "whole_step": self.whole_stats(),
            "ep": {"requested": self._ep_req, "active": self._ep_active, "reason": self._ep_reason, "e_total": self._e_total, "e_local": self._e_l, "ep_weight_layers_placed": []},
        }


__all__ = ["DecodeCompileKey", "Qwen38RegimeSDecode", "RsVerifyRollback"]
