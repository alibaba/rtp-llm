# -*- coding: utf-8 -*-
"""Unified MLA + Sparse DSA Indexer primitives (zero top-level jax/torch/numpy imports)."""
from __future__ import annotations

import functools
import math
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence, Tuple

__all__ = [
    "DEFAULT_MLA_PAGE_SIZE", "DEFAULT_MLA_TOPK", "E4M3_MAX", "E8M0_MAX_EXP", "E8M0_MIN_EXP",
    "LANE_BYTES", "MASKED_DENSE_KV_BLOCK", "MASKED_DENSE_MIN_SUFFIX_TOKENS",
    "MASKED_DENSE_MIN_TOKEN_BUCKET", "MaskedDensePrefillCostModel", "TIER_ANALYTIC",
    "TIER_BITMAP", "TIER_SPARSE", "WORD_BYTES", "decode_indexer_k_packed",
    "default_masked_dense_cost_model", "fast_indexer_scores", "fold_indexer_weights",
    "grouped_o_proj", "indexer_record_width", "mla_attention_scale", "mla_cp_gather_kv", "mla_cp_gather_kv_group",
    "mla_sparse_topk_select", "mla_split_q_dispatch",
    "pack_indexer_k_rows", "quantize_indexer_q", "quantize_mla_kv", "sc_nope_to_tc_view",
    "sc_rope_to_tc_view", "select_masked_dense_tier", "unzigzag_cp",
]

E4M3_MAX, E8M0_MIN_EXP, E8M0_MAX_EXP = 448.0, -127, 127
WORD_BYTES, LANE_BYTES = 4, 128
DEFAULT_MLA_PAGE_SIZE, DEFAULT_MLA_TOPK = 1024, 2048
MASKED_DENSE_KV_BLOCK, MASKED_DENSE_MIN_TOKEN_BUCKET, MASKED_DENSE_MIN_SUFFIX_TOKENS = 1024, 128, 512
TIER_ANALYTIC, TIER_BITMAP, TIER_SPARSE = 0, 1, 2
_DEFAULT_COST_CONSTANTS = (215_000, 245, 227_000, 451, 8_700, 259_000, 2_156)


class MaskedDensePrefillCostModel(NamedTuple):
    """Per-step integer nanosecond cost model for masked-dense vs. sparse MLA tier selection."""
    analytic_fixed_ns: int
    analytic_token_ns: int
    bitmap_fixed_ns: int
    bitmap_token_ns: int
    q_kv_block_ns: int
    sparse_fixed_ns: int
    sparse_token_ns: int


def default_masked_dense_cost_model() -> MaskedDensePrefillCostModel:
    """Return default TPU v7x cost model for masked-dense MLA tier selection."""
    return MaskedDensePrefillCostModel(*_DEFAULT_COST_CONSTANTS)


def indexer_record_width(head_dim: int = 128) -> int:
    """Return 128-byte aligned HAS indexer record width for ``head_dim``."""
    raw = int(head_dim) + max(1, int(head_dim) // 128)
    return ((raw + LANE_BYTES - 1) // LANE_BYTES) * LANE_BYTES


def quantize_indexer_q(q: Any) -> Tuple[Any, Any]:
    """Quantize indexer Q ``[T, H, D]`` f32 into ``(float8_e4m3fn [T, H, D], f32 scale [T, H])``."""
    import jax.numpy as jnp
    qf, f32 = jnp.asarray(q, jnp.float32), jnp.float32
    scale = jnp.abs(qf).max(axis=-1) * f32(1.0 / E4M3_MAX)
    inv = jnp.where(scale == 0, f32(0.0), f32(1.0) / jnp.where(scale == 0, f32(1.0), scale))
    return jnp.clip(qf * inv[..., None], -E4M3_MAX, E4M3_MAX).astype(jnp.float8_e4m3fn), scale


def fold_indexer_weights(w: Any, q_scale: Any, softmax_scale: float, n_head: int, parity: bool = True) -> Any:
    """Fold ``((w * q_scale) * softmax_scale) * n_head**-0.5`` with optional bf16-grid pinning."""
    import jax.numpy as jnp
    from rtp_llm.tpu.worker.modules.base.norms import pin_bf16
    f32 = jnp.float32
    return pin_bf16((jnp.asarray(w, f32) * jnp.asarray(q_scale, f32)) * f32(softmax_scale) * f32(float(n_head) ** -0.5), parity)


def pack_indexer_k_rows(k: Any, head_dim: int = 128) -> Any:
    """Pack indexer K ``[T, D]`` f32 into uint8 HAS records ``[T, W]`` (E4M3 + UE8M0 + zero pad)."""
    import jax, jax.numpy as jnp
    kf, hd, f32 = jnp.asarray(k, jnp.float32), int(head_dim), jnp.float32
    scale = jnp.abs(kf).max(axis=-1, keepdims=True) * f32(1.0 / E4M3_MAX)
    exp = jnp.ceil(jnp.log2(scale))
    exp = jnp.clip(jnp.where(jnp.exp2(exp) < scale, exp + f32(1.0), exp), E8M0_MIN_EXP, E8M0_MAX_EXP)
    k8 = jnp.clip(kf * (f32(1.0) / jnp.exp2(exp)), -E4M3_MAX, E4M3_MAX).astype(jnp.float8_e4m3fn)
    bits = (exp.astype(jnp.int32) - E8M0_MIN_EXP).astype(jnp.uint8)
    pad = jnp.zeros((int(kf.shape[0]), indexer_record_width(hd) - hd - 1), jnp.uint8)
    return jnp.concatenate([jax.lax.bitcast_convert_type(k8, jnp.uint8), bits, pad], axis=-1)


def decode_indexer_k_packed(flat_k: Any, head_dim: int = 128, *, as_f32: bool = False) -> Any:
    """Decode packed uint8 indexer KV records into ``(k_fp8, scale_f32)`` or fused f32."""
    import jax, jax.numpy as jnp
    hd = int(head_dim)
    k_fp8 = jax.lax.bitcast_convert_type(flat_k[..., :hd], jnp.float8_e4m3fn)
    scale = jnp.exp2((flat_k[..., hd].astype(jnp.int32) - 127).astype(jnp.float32))
    return (k_fp8.astype(jnp.float32) * scale[..., None]) if as_f32 else (k_fp8, scale)


def quantize_mla_kv(latent: Any, rope: Any, k_scale: float) -> Tuple[Any, Any]:
    """Quantize MLA ``(latent, rope)`` with a shared positive ``k_scale`` to ``float8_e4m3fn``."""
    import jax.numpy as jnp
    if not float(k_scale) > 0.0:
        raise ValueError(f"k_scale must be > 0, got {k_scale}")
    ks = jnp.float32(k_scale)
    q_fn = lambda x: jnp.clip(jnp.asarray(x, jnp.float32) / ks, -E4M3_MAX, E4M3_MAX).astype(jnp.float8_e4m3fn)
    return q_fn(latent), q_fn(rope)


def fast_indexer_scores(q_mat: Any, iw_f32: Any, km_f: Any, ksc_f: Optional[Any] = None, *, use_tpu: bool = False) -> Any:
    """Q/K-tiled ReLU-weighted indexer scoring keeping ``[q_blk, H, k_blk]`` inside VMEM on TPU."""
    import jax, jax.numpy as jnp
    t_loc, n_h, m_len, d_idx = int(q_mat.shape[0]), int(q_mat.shape[1]), int(km_f.shape[0]), int(km_f.shape[1])
    q_blk = 64 if (use_tpu and t_loc > 64 and t_loc % 64 == 0) else t_loc
    k_blk = 1024 if (use_tpu and m_len > 1024 and m_len % 1024 == 0) else (512 if (m_len > 512 and m_len % 512 == 0) else m_len)
    km_blk = None if k_blk == m_len else km_f.reshape(m_len // k_blk, k_blk, d_idx)
    ksc_blk = None if (ksc_f is None or k_blk == m_len) else ksc_f.reshape(m_len // k_blk, k_blk)
    score_tile = lambda qb, kb, ks, iwb: jnp.sum(
        jnp.maximum((sc := jax.lax.dot_general(qb, kb, (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32)) if ks is None else sc * ks[None, None, :], 0.0) * iwb[:, :, None],
        axis=1,
    )

    def _run_q(qi: Any) -> Any:
        qm_b = q_mat if q_blk == t_loc else jax.lax.dynamic_slice(q_mat, (qi * q_blk, 0, 0), (q_blk, n_h, d_idx))
        iw_b = iw_f32 if q_blk == t_loc else jax.lax.dynamic_slice(iw_f32, (qi * q_blk, 0), (q_blk, n_h))
        if km_blk is None:
            return score_tile(qm_b, km_f, ksc_f, iw_b)
        return jax.lax.map(lambda ci: score_tile(qm_b, km_blk[ci], None if ksc_blk is None else ksc_blk[ci], iw_b), jnp.arange(m_len // k_blk, dtype=jnp.int32)).transpose(1, 0, 2).reshape(q_blk, m_len)

    return _run_q(0) if q_blk == t_loc else jax.lax.map(_run_q, jnp.arange(t_loc // q_blk, dtype=jnp.int32)).reshape(t_loc, m_len)


def mla_attention_scale(
    qk_nope_or_cfg: Any, qk_rope_head_dim: Optional[int] = None, *,
    rope_scaling: Optional[Mapping[str, Any]] = None, max_position_embeddings: Optional[int] = None,
) -> float:
    """Return MLA softmax scale ``(qk_nope + qk_rope)^-0.5`` with optional YaRN mscale adjustment."""
    if qk_rope_head_dim is None:
        nope_d, rope_d = int(qk_nope_or_cfg.qk_nope_head_dim), int(qk_nope_or_cfg.qk_rope_head_dim)
        if rope_scaling is None:
            rope_scaling = qk_nope_or_cfg.rope_scaling
        if max_position_embeddings is None:
            max_position_embeddings = int(qk_nope_or_cfg.max_position_embeddings)
    else:
        nope_d, rope_d = int(qk_nope_or_cfg), int(qk_rope_head_dim)
    scale = float((nope_d + rope_d) ** -0.5)
    if rope_scaling:
        factor, mscale_val = float(rope_scaling.get("factor", 1.0)), float(rope_scaling.get("mscale", 1.0))
        orig = int(rope_scaling.get("original_max_position_embeddings", max_position_embeddings or 0))
        if int(max_position_embeddings or orig) > orig and factor > 1.0 and mscale_val != 0.0:
            ms = 0.1 * mscale_val * math.log(factor) + 1.0
            scale *= ms * ms
    return float(scale)


def _row_positions_jax(num_tokens: int, seq_lens: Any, cu_q_lens: Any) -> Tuple[Any, Any, Any]:
    import jax.numpy as jnp
    i32 = jnp.int32
    tok = jnp.arange(num_tokens, dtype=i32)
    member = (tok[:, None] >= cu_q_lens[None, :-1]) & (tok[:, None] < cu_q_lens[None, 1:])
    in_batch = jnp.any(member, axis=1)
    seq_id = jnp.where(in_batch, jnp.argmax(member, axis=1), i32(0)).astype(i32)
    pos = tok + jnp.sum(jnp.where(member, (seq_lens.astype(i32) - cu_q_lens[1:].astype(i32))[None, :], i32(0)), axis=1)
    return seq_id, pos.astype(i32), in_batch


def _pure_jax_indexer_topk(
    q: Any, indexer_weights: Any, cache_kv: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, *, topk: int, page_size: int,
) -> Any:
    import jax, jax.numpy as jnp
    f32, i32 = jnp.float32, jnp.int32
    t_len, _, d_idx = (int(x) for x in q.shape)
    s_cnt, ps, n_pages = int(seq_lens.shape[0]), int(page_size), int(cache_kv.shape[0])
    p_cnt = int(page_indices.shape[0]) // s_cnt
    m_kv, q_f32, w_f32 = p_cnt * ps, q.astype(f32), indexer_weights.astype(f32)
    seq_id, pos, in_batch = _row_positions_jax(t_len, seq_lens, cu_q_lens)
    bt, flat_cache = page_indices.reshape(s_cnt, p_cnt), cache_kv.reshape(n_pages * ps, int(cache_kv.shape[-1]))

    def _seq_body(b: Any, acc: Any) -> Any:
        safe_p = jnp.where((bt[b] >= 0) & (bt[b] < n_pages), bt[b], i32(0))
        rec = flat_cache[(safe_p[:, None] * ps + jnp.arange(ps, dtype=i32)[None, :]).reshape(m_kv)]
        keys, u_sc = jax.lax.bitcast_convert_type(rec[:, :d_idx], jnp.float8_e4m3fn).astype(f32), rec[:, d_idx].astype(jnp.uint32)
        sc_bits = jnp.where(u_sc == 0, jnp.uint32(1 << 22), jnp.where(u_sc == 255, jnp.uint32(0x7FC00000), u_sc << 23))
        k_sc = jax.lax.bitcast_convert_type(sc_bits, f32)
        sc_b = jnp.einsum("thm,th->tm", jnp.maximum(jnp.einsum("thd,md->thm", q_f32, keys), f32(0.0)), w_f32) * k_sc[None, :]
        return jnp.where((seq_id == b)[:, None], sc_b, acc)

    scores = jax.lax.fori_loop(0, s_cnt, _seq_body, jnp.zeros((t_len, m_kv), f32))
    s_idx = jnp.arange(m_kv, dtype=i32)[None, :]
    vis = in_batch[:, None] & (s_idx <= pos[:, None]) & (s_idx < seq_lens[seq_id][:, None])
    take = min(m_kv, int(topk))
    top_idx = jnp.argsort(-jnp.where(vis, scores, -jnp.inf), axis=-1, stable=True)[:, :take]
    out = jnp.where(jnp.take_along_axis(vis, top_idx, axis=-1), top_idx.astype(i32), i32(-1))
    return out if take == int(topk) else jnp.concatenate([out, jnp.full((t_len, int(topk) - take), -1, dtype=i32)], axis=-1)


def mla_sparse_topk_select(
    scores: Any = None, k: int = DEFAULT_MLA_TOPK, *, use_tpu: Optional[bool] = None,
    q: Any = None, indexer_weights: Any = None, cache_kv: Any = None, seq_lens: Any = None,
    page_indices: Any = None, cu_q_lens: Any = None, distribution: Any = None,
    page_size: int = DEFAULT_MLA_PAGE_SIZE, kernel_kwargs: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Select sparse MLA Top-K via TPU ``streamindex_topk`` / ``sparsecore_topk`` or JAX fallback."""
    import jax, jax.numpy as jnp
    on_tpu = (str(jax.default_backend()) == "tpu") if use_tpu is None else bool(use_tpu)
    if q is not None and cache_kv is not None:
        if on_tpu:
            from rtp_llm.tpu.worker.kernels.dsv4 import streamindex_topk
            kw = dict(kernel_kwargs) if kernel_kwargs else {}
            bq = min(128, max(1, int(q.shape[0])))
            if "k" not in kw:
                kw["k"] = int(k)
            if "compression_ratio" not in kw:
                kw["compression_ratio"] = 1
            if "num_kv_pages_per_block" not in kw:
                kw["num_kv_pages_per_block"] = (1, 1, 1)
            if "num_queries_per_block" not in kw:
                kw["num_queries_per_block"] = (min(16, bq), bq, bq)
            if "kv_layout" not in kw:
                kw["kv_layout"] = "head_along_sublane"
            return streamindex_topk(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens, distribution, **kw)
        return _pure_jax_indexer_topk(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens, topk=int(k), page_size=int(page_size))
    if scores is None:
        raise ValueError("mla_sparse_topk_select requires either scores or (q, cache_kv)")
    m_len, k_sel = int(scores.shape[-1]), min(int(k), int(scores.shape[-1]))
    if on_tpu and m_len > k_sel and m_len % 128 == 0 and k_sel % 128 == 0 and 0 < k_sel <= 4096:
        from rtp_llm.tpu.worker.kernels.glm53 import sparsecore_topk
        slots = sparsecore_topk(jnp.where(scores > jnp.float32(-1e29), scores, -jnp.inf), k_sel)
        return jnp.where(slots >= 0, jnp.take_along_axis(scores, jnp.maximum(slots, 0), axis=-1), jnp.float32(-1e30)), slots
    return jax.lax.top_k(scores, k_sel)


def unzigzag_cp(arr: Any, cp_size: int) -> Any:
    """Reorder all-gathered CP zigzag tensor ``[cp, 2, c, ...]`` into sequential ``[T_all, ...]``."""
    import jax.numpy as jnp
    cp = int(cp_size)
    xr = arr.reshape(cp, 2, int(arr.shape[0]) // (2 * cp), *arr.shape[1:])
    return jnp.concatenate([xr[:, 0], xr[::-1, 1]], axis=0).reshape(arr.shape)


def _cp_active_page_gather(
    flat: Any, kv_axis: str, ppr: int, run_fn: Callable[[Any], Any], zero_fn: Callable[[], Any], out_fn: Callable[[Any], Any],
    *, consume_fn: Optional[Callable[[Any, Any], Any]] = None, bt_shape: Optional[Tuple[int, int]] = None,
) -> Any:
    import jax, jax.numpy as jnp

    m = int(flat.shape[0])
    total_pages = jax.lax.axis_size(kv_axis) * int(ppr)
    valid = (flat >= 0) & (flat < total_pages)
    if m <= 8:
        if consume_fn is not None:
            assert bt_shape is not None
            return consume_fn(run_fn(flat), jnp.where(valid, jnp.arange(m, dtype=jnp.int32), jnp.int32(-1)).reshape(bt_shape))
        return out_fn(run_fn(flat))
    pos = jnp.cumsum(valid.astype(jnp.int32)) - 1
    n_act = jax.lax.pmax(jnp.sum(valid.astype(jnp.int32)), kv_axis)
    caps = tuple(b for b in ((8, 32, 128) if consume_fn is not None else (0, 8, 32, 128)) if b < m) + (m,)
    bidx = sum((n_act > b).astype(jnp.int32) for b in caps[:-1])

    def _run_cap(cap: int) -> Any:
        if cap == 0:
            return zero_fn()
        fc = jnp.full((cap,), -1, jnp.int32).at[jnp.where(valid, pos, jnp.int32(cap))].set(flat, mode="drop") if cap < m else flat
        res = run_fn(fc)
        if consume_fn is not None:
            assert bt_shape is not None
            r_idx = pos if cap < m else jnp.arange(m, dtype=jnp.int32)
            return consume_fn(res, jnp.where(valid, r_idx, jnp.int32(-1)).reshape(bt_shape))
        if cap < m:
            s_pos = jnp.where(valid, pos, jnp.int32(0))
            res = jax.tree_util.tree_map(lambda a: jnp.where(valid.reshape((-1,) + (1,) * (a.ndim - 1)), a[s_pos], jnp.zeros((), a.dtype)), res)
        return out_fn(res)

    return jax.lax.switch(bidx, [functools.partial(_run_cap, c) for c in caps])


def _cp_pool_gather_one(pool: Any, fc: Any, lo: Any, ppr: int, kv_axis: str) -> Any:
    import jax, jax.numpy as jnp

    own = (fc >= lo) & (fc < lo + int(ppr))
    vals = pool[jnp.where(own, fc - lo, 0)]
    masked = jnp.where(own.reshape((-1,) + (1,) * (pool.ndim - 1)), vals, jnp.zeros_like(vals))
    if vals.dtype == jnp.uint8 and (int(masked.shape[-1]) % 4) == 0:
        u32_m = jax.lax.bitcast_convert_type(masked.reshape(masked.shape[:-1] + (int(masked.shape[-1]) // 4, 4)), jnp.uint32)
        return jax.lax.bitcast_convert_type(jax.lax.psum(u32_m, kv_axis), jnp.uint8).reshape((int(fc.shape[0]),) + pool.shape[1:])
    return jax.lax.psum(masked.astype(jnp.int32) if vals.dtype == jnp.uint8 else masked, kv_axis).astype(vals.dtype)


def mla_cp_gather_kv(
    lat_local: Any = None, rope_local: Any = None, *, cp_axis: str = "cp", cp_size: int = 1,
    unzigzag: bool = False, pool: Any = None, page_indices: Any = None, kv_axis: Optional[str] = None, ppr: int = 0,
) -> Any:
    """Gather MLA KV across CP ranks or active sharded KV pool pages via ``lax.psum``."""
    del lat_local, rope_local, cp_axis, cp_size, unzigzag
    import jax, jax.numpy as jnp
    if pool is not None and page_indices is not None:
        n_pg, s_b, p_b, flat, tail = int(pool.shape[0]), int(page_indices.shape[0]), int(page_indices.shape[1]), page_indices.reshape(-1), (1,) * (pool.ndim - 1)
        if kv_axis is None:
            valid = (flat >= 0) & (flat < n_pg)
            vals = pool[jnp.where(valid, flat, 0)]
            return jnp.where(valid.reshape((-1,) + tail), vals, jnp.zeros_like(vals)).reshape((s_b, p_b) + pool.shape[1:])
        lo = jax.lax.axis_index(kv_axis) * int(ppr)
        return _cp_active_page_gather(
            flat, kv_axis, int(ppr), lambda fc: _cp_pool_gather_one(pool, fc, lo, int(ppr), kv_axis),
            lambda: jnp.zeros((s_b, p_b) + pool.shape[1:], pool.dtype),
            lambda a: a.reshape((s_b, p_b) + pool.shape[1:]),
        )


def mla_cp_gather_kv_group(
    pools: Sequence[Any], page_indices: Any = None, *, kv_axis: Optional[str] = None, ppr: int = 0,
    consume_fn: Optional[Callable[[Tuple[Any, ...], Any], Any]] = None,
) -> Any:
    """Gather multiple same-index KV pools in one packed active-page ``lax.psum`` along ``kv_axis``."""
    import jax, jax.numpy as jnp

    if page_indices is None:
        raise ValueError("mla_cp_gather_kv_group requires page_indices")
    if kv_axis is None or not pools:
        if consume_fn is not None:
            return consume_fn((), page_indices) if not pools else consume_fn(tuple(pools), jnp.where((page_indices >= 0) & (page_indices < int(pools[0].shape[0])), page_indices.astype(jnp.int32), jnp.int32(-1)))
        return tuple(mla_cp_gather_kv(pool=p, page_indices=page_indices, kv_axis=kv_axis, ppr=ppr) for p in pools)
    n_pg, s_b, p_b, flat = int(pools[0].shape[0]), int(page_indices.shape[0]), int(page_indices.shape[1]), page_indices.reshape(-1)
    lo, w = jax.lax.axis_index(kv_axis) * int(ppr), int(pools[0].shape[-1])
    can_pack = all(
        int(p.shape[0]) == n_pg and ((p.dtype == jnp.uint32 and p.ndim == 3 and int(p.shape[-1]) == w) or (p.dtype == jnp.uint8 and (math.prod(p.shape[1:]) % (4 * w)) == 0))
        for p in pools
    )
    if not can_pack:
        if consume_fn is None:
            return tuple(mla_cp_gather_kv(pool=p, page_indices=page_indices, kv_axis=kv_axis, ppr=ppr) for p in pools)
        return _cp_active_page_gather(flat, kv_axis, int(ppr), lambda fc: tuple(_cp_pool_gather_one(p, fc, lo, int(ppr), kv_axis) for p in pools), lambda: (), lambda res: res, consume_fn=consume_fn, bt_shape=(s_b, p_b))
    p32_list = [p if p.dtype == jnp.uint32 else jax.lax.bitcast_convert_type(p.reshape(n_pg, -1, w, 4), jnp.uint32) for p in pools]
    specs = [(int(p32.shape[1]), p.dtype, p.shape[1:]) for p, p32 in zip(pools, p32_list)]

    def _run(fc: Any) -> Tuple[Any, ...]:
        own = (fc >= lo) & (fc < lo + int(ppr))
        idx = jnp.where(own, fc - lo, 0)
        parts = [jnp.where(own[:, None, None], p32[idx], jnp.uint32(0)) for p32 in p32_list]
        gathered = jax.lax.psum(jnp.concatenate(parts, axis=1), kv_axis)
        res, off = [], 0
        for rows, dt, tail_shp in specs:
            sl = gathered[:, off : off + rows, :]
            arr = sl if dt == jnp.uint32 else jax.lax.bitcast_convert_type(sl, dt)
            res.append(arr.reshape((int(fc.shape[0]),) + tuple(tail_shp)))
            off += rows
        return tuple(res)

    return _cp_active_page_gather(
        flat, kv_axis, int(ppr), _run,
        lambda: tuple(jnp.zeros((s_b, p_b) + tuple(tail_shp), dt) for _, dt, tail_shp in specs),
        lambda res: tuple(a.reshape((s_b, p_b) + tuple(tail_shp)) for a, (_, _, tail_shp) in zip(res, specs)),
        consume_fn=consume_fn, bt_shape=(s_b, p_b),
    )


def sc_nope_to_tc_view(xp: Any, nope_u32: Any) -> Any:
    """Convert SC nope pool ``u32[P, ps, 128]`` into TC view ``u8[P, ps, 4, 128]``."""
    import jax
    return jax.lax.bitcast_convert_type(nope_u32, xp.uint8).reshape(int(nope_u32.shape[0]), int(nope_u32.shape[1]), 128, 4).swapaxes(-1, -2)


def sc_rope_to_tc_view(xp: Any, rope_u32: Any) -> Any:
    """Convert SC rope pool ``u32[P, ps//4, 128]`` into TC view ``u8[P, ps//4, 4, 128]``."""
    import jax
    pages, groups = int(rope_u32.shape[0]), int(rope_u32.shape[1])
    return jax.lax.bitcast_convert_type(rope_u32, xp.uint8).reshape(pages, groups, 4, 32, 4).transpose(0, 1, 2, 4, 3).reshape(pages, groups, 4, 128)


def _split_point(xp: Any, seq_lens: Any, distribution: Any, limit: int) -> Tuple[Any, Any]:
    seq_ids = xp.arange(seq_lens.shape[0], dtype=xp.int32)
    active = seq_ids < distribution[2]
    in_prefix = active & ((seq_ids < distribution[0]) | (seq_lens > int(limit)))
    split_seq = xp.sum(in_prefix.astype(xp.int32)).astype(xp.int32)
    return split_seq, xp.all((~active) | (in_prefix == (seq_ids < split_seq)))


def select_masked_dense_tier(
    xp: Any, seq_lens: Any, distribution: Any, cu_q_lens: Any, limits: Tuple[int, int],
    cost_model: Optional[MaskedDensePrefillCostModel] = None,
) -> Any:
    """Select per-step MLA dispatch tier (0=analytic, 1=bitmap, 2=sparse) via cost-model argmin."""
    cm, f32 = (default_masked_dense_cost_model() if cost_model is None else cost_model), xp.float32
    unavailable, max_s, num_seqs = f32(math.inf), int(seq_lens.shape[0]), distribution[2]
    seq_ids = xp.arange(max_s, dtype=xp.int32)
    active = seq_ids < num_seqs
    q_lens = cu_q_lens[1 : max_s + 1] - cu_q_lens[:max_s]
    grid_f = ((q_lens + 31) // 32).astype(f32) * ((xp.where(active, seq_lens, 0) + MASKED_DENSE_KV_BLOCK - 1) // MASKED_DENSE_KV_BLOCK).astype(f32)
    num_tokens = cu_q_lens[num_seqs]

    def _cost(limit: int, fixed_ns: int, token_ns: int, bitmap: bool) -> Any:
        if int(limit) == 0:
            return xp.array(unavailable, f32)
        split_seq, contiguous = _split_point(xp, seq_lens, distribution, int(limit))
        split_tok = cu_q_lens[split_seq]
        suffix_toks = num_tokens - split_tok
        suffix_grid = xp.sum(xp.where(active & (seq_ids >= split_seq), grid_f, f32(0.0)))
        cost = (
            f32(fixed_ns) + f32(token_ns) * (num_tokens if bitmap else suffix_toks).astype(f32) + f32(cm.q_kv_block_ns) * suffix_grid
            + xp.where(split_seq > 0, f32(cm.sparse_fixed_ns) + f32(cm.sparse_token_ns) * split_tok.astype(f32), f32(0.0))
        )
        valid = contiguous & (split_seq < num_seqs) & ((split_seq == 0) | (suffix_toks >= MASKED_DENSE_MIN_SUFFIX_TOKENS))
        return xp.where(valid, cost, unavailable)

    sparse_cost = f32(cm.sparse_fixed_ns) + f32(cm.sparse_token_ns) * num_tokens.astype(f32)
    return xp.argmin(xp.stack((_cost(limits[0], cm.analytic_fixed_ns, cm.analytic_token_ns, False), _cost(limits[1], cm.bitmap_fixed_ns, cm.bitmap_token_ns, True), sparse_cost))).astype(xp.int32)


def mla_split_q_dispatch(
    q: Any, cache_kv_nope: Any, cache_kv_rope: Any, topk_indices: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, *,
    sm_scale: float, k_scale: float = 1.0, q_pe: Any = None, seq_lens: Any = None, split_q_enabled: bool = False,
    masked_dense_enabled: bool = False, masked_dense_limits: Tuple[int, int] = (2048, 6144),
    cost_model: Optional[MaskedDensePrefillCostModel] = None, sparse_kwargs: Optional[Mapping[str, Any]] = None,
    sparse_call: Optional[Callable[..., Any]] = None, supports_split_q: Optional[Callable[[Any, Any], bool]] = None,
) -> Any:
    """Reusable split-Q and masked-dense MLA dispatcher over ``worker.kernels.glm53.mla.*``."""
    import jax, jax.numpy as jnp
    kw = dict(sparse_kwargs) if sparse_kwargs else {}
    kw.setdefault("sm_scale", float(sm_scale))
    kw.setdefault("k_scale", float(k_scale))
    q_op = q
    if q_pe is not None:
        can_split = False
        if split_q_enabled and not masked_dense_enabled:
            fn = supports_split_q
            if fn is None:
                from rtp_llm.tpu.worker.kernels.glm53.mla.sparse import kernel as sp_kernel
                fn = sp_kernel.supports_split_q
            can_split = bool(fn(q, q_pe))
        if can_split:
            kw["q_pe"] = q_pe
        else:
            q_op = jnp.concatenate([q, q_pe], axis=-1)

    def _run_sparse(q_in: Any) -> Any:
        if sparse_call is not None:
            return sparse_call(q_in, cache_kv_nope, cache_kv_rope, topk_indices, page_indices, cu_q_lens, distribution, **kw)
        from rtp_llm.tpu.worker.kernels.glm53.mla.sparse import kernel as sp_kernel
        return sp_kernel.sparse_ragged_paged_attention(q_in, cache_kv_nope, cache_kv_rope, topk_indices, page_indices, cu_q_lens, distribution, **kw)

    num_tokens, num_heads, head_dim = (int(d) for d in q_op.shape)
    page_size = int(cache_kv_nope.shape[1])
    if not (masked_dense_enabled and num_tokens >= MASKED_DENSE_MIN_TOKEN_BUCKET and int(topk_indices.shape[-1]) == DEFAULT_MLA_TOPK and page_size == DEFAULT_MLA_PAGE_SIZE and num_heads == 64 and head_dim == 576):
        return _run_sparse(q_op)
    if seq_lens is None:
        raise ValueError("masked-dense MLA dispatch requires per-sequence seq_lens")

    from rtp_llm.tpu.worker.kernels.glm53.mla.masked_dense import kernel as md_kernel
    from rtp_llm.tpu.worker.kernels.glm53.mla.sparse import kernel as sp_kernel
    chunk_size = sp_kernel.DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE

    def _tc_views() -> Tuple[Any, Any]:
        return sc_nope_to_tc_view(jnp, cache_kv_nope), sc_rope_to_tc_view(jnp, cache_kv_rope)

    def _masked_dense(max_kv_len: int, seq_start: Any = None, q_in: Any = None, tc: Optional[Tuple[Any, Any]] = None) -> Any:
        nope_tc, rope_tc = _tc_views() if tc is None else tc
        return md_kernel.masked_dense_ragged_paged_attention(
            sp_kernel.prepare_q_inputs(q_op) if q_in is None else q_in, nope_tc, rope_tc, seq_lens, topk_indices, page_indices, cu_q_lens, distribution,
            sm_scale=float(sm_scale), k_scale=float(k_scale), max_kv_len=max_kv_len,
            num_kv_pages_per_block=(1, 1, 1), num_queries_per_block=(1, 32, 32), sequence_start=seq_start,
        )

    def _md_route(limit: int, max_kv_len: int) -> Any:
        split_seq, _ = _split_point(jnp, seq_lens, distribution, limit)
        def _split(_: Any) -> Any:
            nope_tc, rope_tc = _tc_views()
            kv_lens_tok, phys_idx = sp_kernel.prepare_gather_indices(topk_indices, page_indices, cu_q_lens, page_size=page_size, total_num_pages=int(cache_kv_nope.shape[0]))
            qf, split_tok = sp_kernel.prepare_q_inputs(q_op), cu_q_lens[split_seq]
            for start_pos in range(0, num_tokens - MASKED_DENSE_MIN_SUFFIX_TOKENS, chunk_size):
                qf = jax.lax.cond(
                    start_pos < split_tok,
                    functools.partial(
                        sp_kernel.sparse_attention_chunk, cache_kv_nope=nope_tc, cache_kv_rope=rope_tc, kv_lens=kv_lens_tok,
                        physical_indices=phys_idx, lse=None, q_pe=None, start_pos=start_pos, end_pos=min(start_pos + chunk_size, num_tokens),
                        token_end=split_tok, sm_scale=float(sm_scale), k_scale=float(k_scale), preserve_suffix=True,
                    ),
                    lambda x: x, qf,
                )
            md_out = _masked_dense(max_kv_len, split_seq, qf, tc=(nope_tc, rope_tc))
            return jnp.where((jnp.arange(num_tokens, dtype=jnp.int32) < split_tok)[:, None, None], qf[..., :head_dim], md_out[..., :head_dim])
        return jax.lax.cond(split_seq > 0, _split, lambda _: _masked_dense(max_kv_len)[..., :head_dim], None)

    page_span = (int(page_indices.shape[0]) // int(seq_lens.shape[0])) * page_size
    branches, tier_limits = [], []
    for slot, limit in enumerate(masked_dense_limits):
        max_kv = min(((int(limit) + MASKED_DENSE_KV_BLOCK - 1) // MASKED_DENSE_KV_BLOCK) * MASKED_DENSE_KV_BLOCK, page_span)
        if max_kv == 0 or (slot == 0 and max_kv > int(topk_indices.shape[-1])):
            tier_limits.append(0)
        else:
            tier_limits.append(int(limit))
            branches.append(functools.partial(_md_route, int(limit), max_kv))
    branches.append(lambda: _run_sparse(q_op))
    if len(branches) == 1:
        return _run_sparse(q_op)
    tier = select_masked_dense_tier(jnp, seq_lens, distribution, cu_q_lens, (tier_limits[0], tier_limits[1]), cost_model)
    return jax.lax.cond(tier == (0 if tier_limits[0] else 1), branches[0], branches[1]) if len(branches) == 2 else jax.lax.switch(tier, branches)


def grouped_o_proj(
    attn_out: Any, attn_w: Any, cos: Any, sin: Any, *,
    rope_dim: int, o_groups: int, o_lora_rank: int, tp_axis: Optional[str] = None, tp_size: int = 1,
) -> Any:
    """DSV4.1 inverse tail-RoPE + batched grouped LoRA ``wo_a`` + ``wo_b`` O-projection."""
    from collections.abc import Mapping as AbcMapping
    from types import MappingProxyType
    import jax, jax.numpy as jnp
    from jax import lax
    from rtp_llm.tpu.worker.modules.base.linear import fast_linear_tpu, quantize_act_fp8
    from rtp_llm.tpu.worker.modules.base.rope import apply_tail_rope
    from rtp_llm.tpu.worker.runtime import spmd_mesh as sp
    t_len, f32, dn = int(attn_out.shape[0]), jnp.float32, (((2,), (2,)), ((1,), (0,)))
    x_rot = apply_tail_rope(attn_out, cos, sin, int(rope_dim), inverse=True, jnp=jnp)
    groups_div = tp_axis is not None and int(tp_size) > 1 and (int(o_groups) % int(tp_size) == 0)
    if tp_axis is not None and int(tp_size) > 1 and not groups_div:
        x_rot, local_groups = lax.all_gather(x_rot, tp_axis, axis=1, tiled=True), int(o_groups)
    else:
        local_groups = int(o_groups) // max(int(tp_size) if groups_div else 1, 1)
    x_flat = x_rot.reshape(t_len, local_groups, -1)
    aw_cls = type(attn_w)
    is_map = aw_cls is dict or aw_cls is MappingProxyType or dict in aw_cls.__mro__ or AbcMapping in aw_cls.__mro__
    wo_a = attn_w["wo_a"] if is_map else attn_w.wo_a
    wo_a_scale = attn_w.get("wo_a_scale") if is_map else attn_w.wo_a_scale
    wo_b = attn_w["wo_b"] if is_map else attn_w.wo_b
    wo_b_scale = attn_w.get("wo_b_scale") if is_map else attn_w.wo_b_scale
    groups = wo_a.reshape(local_groups, int(o_lora_rank), int(x_flat.shape[-1]))
    if wo_a_scale is not None:
        gs = wo_a_scale.astype(f32).reshape(local_groups, int(o_lora_rank))
        wf = lax.bitcast_convert_type(groups, jnp.float8_e4m3fn) if groups.dtype == jnp.uint8 else groups
        if str(jax.default_backend()) == "tpu":
            xq, xs = quantize_act_fp8(x_flat, jnp=jnp)
            lora = (jnp.transpose(lax.dot_general(xq, wf, dn, preferred_element_type=f32), (1, 0, 2)) * xs * gs[None]).astype(attn_out.dtype)
        else:
            lora = (jnp.transpose(lax.dot_general(x_flat.astype(jnp.bfloat16), wf.astype(jnp.bfloat16), dn, preferred_element_type=f32), (1, 0, 2)) * gs[None]).astype(attn_out.dtype)
    else:
        lora = jnp.transpose(lax.dot_general(x_flat.astype(groups.dtype), groups, dn, preferred_element_type=f32), (1, 0, 2)).astype(attn_out.dtype)
    out = fast_linear_tpu(lora.reshape(t_len, local_groups * int(o_lora_rank)), wo_b, wo_b_scale, out_dtype=attn_out.dtype)
    return sp.tp_row_allreduce(out, tp_axis) if groups_div else out
