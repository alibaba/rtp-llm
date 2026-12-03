# -*- coding: utf-8 -*-
"""Unified GQA/RPA paged attention, tiled Flash/SWA, and Splash/Ring-Splash Pallas kernels."""
from __future__ import annotations

import math
from typing import Any, Callable, NamedTuple, Optional, Tuple

__all__ = [
    "RpaDecodeMeta", "build_rpa_decode_meta", "causal_window_attention_tiled",
    "chunk_masked_attn_bf16", "merge_attn_states_jax", "resolve_rpa_fn",
    "rpa_paged_attention_jax", "select_topk_exact_tpu", "splash_gqa_block_sparse_chunked",
    "splash_gqa_block_sparse_pallas", "splash_gqa_causal_pallas", "splash_ring_causal_cp",
    "splash_ring_sparse_cp",
]


class RpaDecodeMeta(NamedTuple):
    """Sanitized ragged-paged-attention decode metadata tensors."""
    valid_row: Any
    n_valid: Any
    bt_safe: Any
    kvl_safe: Any
    dist_safe: Any


def build_rpa_decode_meta(page_table: Any, kv_lens: Any, total_pages: int, jnp: Any = None) -> RpaDecodeMeta:
    """Clamp invalid page-table rows and pack ``(valid_row, n_valid, bt_safe, kvl_safe, dist_safe)``."""
    if jnp is None:
        import jax.numpy as jnp
    tp, i32 = int(total_pages), jnp.int32
    pt, kvl = jnp.asarray(page_table, dtype=i32), jnp.asarray(kv_lens, dtype=i32)
    valid_row = jnp.any((pt >= 0) & (pt < tp), axis=-1)
    n_valid = jnp.sum(valid_row, dtype=i32)
    return RpaDecodeMeta(valid_row, n_valid, jnp.clip(pt, 0, max(0, tp - 1)).reshape(-1), jnp.where(valid_row, kvl, i32(0)), jnp.stack([n_valid, n_valid, n_valid]))


def select_topk_exact_tpu(scores: Any, k: int, jax: Any = None, lax: Any = None) -> Tuple[Any, Any]:
    """Select exact top-k using ``lax.approx_max_k(recall_target=1.0)`` on TPU, else ``lax.top_k``."""
    if jax is None:
        import jax
    lax = jax.lax if lax is None else lax
    kk, n_cand = int(k), int(scores.shape[-1])
    if kk < 0 or kk > n_cand:
        raise ValueError(f"k={kk} out of range for candidate width {n_cand}")
    if kk == 0:
        import jax.numpy as jnp
        sh = (*scores.shape[:-1], 0)
        return jnp.empty(sh, dtype=scores.dtype), jnp.empty(sh, dtype=jnp.int32)
    if str(jax.default_backend()) == "tpu" and n_cand > kk:
        import jax.numpy as jnp
        return lax.approx_max_k(scores if jnp.issubdtype(scores.dtype, jnp.floating) else scores.astype(jnp.float32), kk, reduction_dimension=-1, recall_target=1.0)
    return lax.top_k(scores, kk)


def rpa_paged_attention_jax(
    queries: Any, keys: Any, values: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, *,
    use_causal_mask: bool = True, update_kv_cache: bool = True, sm_scale: float = 1.0,
) -> Tuple[Any, Any]:
    """Traceable pure-JAX 5D RPA paged attention fallback (CPU-JAX / virtual SPMD)."""
    import jax, jax.numpy as jnp
    if kv_cache.dtype != keys.dtype or kv_cache.dtype != values.dtype:
        raise ValueError(
            f"Expected kv_cache.dtype={kv_cache.dtype} to equal keys.dtype={keys.dtype} and values.dtype={values.dtype}."
        )
    f32, i32 = jnp.float32, jnp.int32
    out_dtype = f32 if queries.dtype == f32 else jnp.bfloat16
    mask_value = float(jnp.finfo(out_dtype).min)
    max_tokens, q_heads, actual_hd = (int(d) for d in queries.shape[:3])
    kv_heads, bsz = int(keys.shape[1]), int(kv_lens.shape[0])
    gqa_group = q_heads // kv_heads
    total_pages, page_size, h_groups, kv_pack, aligned_hd = (int(d) for d in kv_cache.shape)
    pps, total_slots = int(page_indices.shape[0]) // bsz, total_pages * page_size
    s_idx, t_idx = jnp.arange(bsz, dtype=i32)[:, None], jnp.arange(max_tokens, dtype=i32)[None, :]
    tok_in_seq = (s_idx < distribution[2]) & (t_idx >= cu_q_lens[:bsz, None]) & (t_idx < cu_q_lens[1 : bsz + 1, None])
    any_valid, s_of_t = jnp.any(tok_in_seq, axis=0), jnp.argmax(tok_in_seq, axis=0)
    q_start_t = cu_q_lens[s_of_t]
    kv_pos_t = (kv_lens[s_of_t] - (cu_q_lens[s_of_t + 1] - q_start_t)) + (jnp.arange(max_tokens, dtype=i32) - q_start_t)
    if update_kv_cache:
        merged_kv = jnp.pad(
            jnp.concatenate([keys, values], axis=-1).reshape(max_tokens, kv_heads * 2, actual_hd),
            ((0, 0), (0, h_groups * kv_pack - kv_heads * 2), (0, aligned_hd - actual_hd)),
        ).reshape(max_tokens, h_groups, kv_pack, aligned_hd)
        blk_t, off_t = jnp.clip(kv_pos_t // page_size, 0, pps - 1), jnp.clip(kv_pos_t % page_size, 0, page_size - 1)
        raw_page_t = page_indices[s_of_t * pps + blk_t]
        flat_slot = jnp.where(any_valid & (kv_pos_t >= 0) & (raw_page_t >= 0) & (raw_page_t < total_pages), raw_page_t * page_size + off_t, total_slots)
        kv_cache = kv_cache.reshape(total_slots, h_groups, kv_pack, aligned_hd).at[flat_slot].set(merged_kv, mode="drop").reshape(kv_cache.shape)
    span = pps * page_size
    seq_kv = kv_cache[jnp.clip(page_indices.reshape(bsz, pps), 0, total_pages - 1)].reshape(bsz, span, h_groups * kv_pack, aligned_hd)[:, :, : kv_heads * 2, :].reshape(bsz, span, kv_heads, aligned_hd * 2)
    k_for_t, v_for_t = seq_kv[:, :, :, :actual_hd][s_of_t], seq_kv[:, :, :, aligned_hd : aligned_hd + actual_hd][s_of_t]
    scores = jnp.einsum("tkgd,tskd->tkgs", queries.reshape(max_tokens, kv_heads, gqa_group, actual_hd).astype(f32), k_for_t.astype(f32)) * f32(sm_scale)
    kv_idx = jnp.arange(span, dtype=i32)[None, :]
    mask = (kv_idx < kv_lens[s_of_t][:, None]) & ((kv_idx <= kv_pos_t[:, None]) if use_causal_mask else True)
    probs = jax.nn.softmax(jnp.where(mask[:, None, None, :], scores, f32(mask_value)), axis=-1).astype(v_for_t.dtype)
    out = jnp.einsum("tkgs,tskd->tkgd", probs.astype(f32), v_for_t.astype(f32)).reshape(max_tokens, q_heads, actual_hd)
    return jnp.where(any_valid[:, None, None], out, f32(0.0)).astype(out_dtype), kv_cache


def resolve_rpa_fn(rpa_fn: Optional[Callable[..., Any]] = None, *, head_dim: Optional[int] = None) -> Callable[..., Any]:
    """Resolve RPA entry: explicit override > TPU Pallas ``rpa_v3`` > pure-JAX fallback."""
    if rpa_fn is not None:
        return rpa_fn
    import jax
    if str(jax.default_backend()) == "tpu" and (head_dim is None or int(head_dim) >= 128):
        from rtp_llm.tpu.worker.kernels import rpa_v3
        return rpa_v3.ragged_paged_attention
    return rpa_paged_attention_jax


def merge_attn_states_jax(acc_o: Any, acc_lse: Any, new_o: Any, new_lse: Any) -> Tuple[Any, Any]:
    """Online LSE merge ``(acc_o, acc_lse) + (new_o, new_lse)`` with ``-inf`` / ``0/0`` guards."""
    import jax.numpy as jnp
    f32 = jnp.float32
    la, ln = acc_lse.astype(f32), new_lse.astype(f32)
    max_lse = jnp.maximum(la, ln)
    max_safe = jnp.where(jnp.isinf(max_lse), f32(0.0), max_lse)
    exp_a, exp_n = jnp.exp(la - max_safe), jnp.exp(ln - max_safe)
    denom_raw = exp_a + exp_n
    denom = jnp.where(denom_raw == 0.0, f32(1.0), denom_raw)
    merged = (acc_o.astype(f32) * exp_a[..., None] + new_o.astype(f32) * exp_n[..., None]) / denom[..., None]
    return merged, jnp.where(denom_raw == 0.0, -jnp.inf, max_safe + jnp.log(denom))


def _softmax_with_sink(scores: Any, mask: Any, valid_q: Any, sink_b: Any, out_dtype: Any) -> Any:
    import jax.numpy as jnp
    f32 = jnp.float32
    scores_m = jnp.where(mask, scores, f32(-1e9))
    m_raw = jnp.max(scores_m, axis=-1)
    sb = None if sink_b is None else sink_b.astype(f32)
    m = m_raw if sb is None else jnp.maximum(m_raw, sb)
    pw = jnp.where(mask, jnp.exp(scores_m - m[..., None]), f32(0.0))
    denom = jnp.maximum(jnp.sum(pw, axis=-1) + (f32(0.0) if sb is None else jnp.exp(sb - m)), f32(1e-12))
    return jnp.where(valid_q, pw / denom[..., None], f32(0.0)).astype(out_dtype)


def causal_window_attention_tiled(
    q: Any, k: Any, v: Any, q_pos: Any, kv_pos: Any, q_valid: Any, kv_valid: Any, swa_window: int, *, sink: Any = None,
) -> Any:
    """Vectorized / K-blocked online-softmax sliding-window causal attention with optional sink."""
    import jax, jax.numpy as jnp
    f32 = jnp.float32
    tq, n_h, hd = (int(d) for d in q.shape[:3])
    tk, win, scale = int(k.shape[0]), int(swa_window), f32(1.0 / math.sqrt(hd))
    cdt = jnp.bfloat16 if str(jax.default_backend()) == "tpu" else q.dtype
    qf = q.astype(cdt)
    if tk <= 1024:
        diff = q_pos[:, None] - kv_pos[None, :]
        mask = (diff >= 0) & q_valid[:, None] & kv_valid[None, :] & ((diff < win) if win > 0 else True)
        scores = jax.lax.dot_general(qf, k.astype(cdt), (((2,), (1,)), ((), ())), preferred_element_type=f32) * scale
        probs = _softmax_with_sink(scores, mask[:, None, :], q_valid[:, None, None], None if sink is None else sink.astype(f32)[None, :], cdt)
        return jax.lax.dot_general(probs, v.astype(cdt), (((2,), (0,)), ((), ())), preferred_element_type=f32).astype(q.dtype)
    bk = 256 if tk >= 256 else tk
    pk = (-tk) % bk
    pad2, pad1 = (lambda a: jnp.pad(a, ((0, pk), (0, 0))) if pk else a), (lambda a: jnp.pad(a, (0, pk)) if pk else a)
    kf, vf, kpf, kvf = pad2(k.astype(cdt)), pad2(v.astype(cdt)), pad1(kv_pos), pad1(kv_valid)

    def _k_step(kb_idx: Any, state: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
        mi, li, oi = state
        k0 = kb_idx * bk
        diff = q_pos[:, None] - jax.lax.dynamic_slice(kpf, (k0,), (bk,))[None, :]
        mask = (diff >= 0) & jax.lax.dynamic_slice(kvf, (k0,), (bk,))[None, :] & q_valid[:, None] & ((diff < win) if win > 0 else True)
        k_b, v_b = jax.lax.dynamic_slice(kf, (k0, 0), (bk, hd)), jax.lax.dynamic_slice(vf, (k0, 0), (bk, hd))
        s_b = jnp.where(mask[:, None, :], jax.lax.dot_general(qf, k_b, (((2,), (1,)), ((), ())), preferred_element_type=f32) * scale, f32(-1e9))
        m_new = jnp.maximum(mi, jnp.max(s_b, axis=-1))
        exp_s, alpha = jnp.where(mask[:, None, :], jnp.exp(s_b - m_new[:, :, None]), f32(0.0)), jnp.exp(mi - m_new)
        pv = jax.lax.dot_general(exp_s.astype(cdt), v_b, (((2,), (0,)), ((), ())), preferred_element_type=f32)
        return m_new, li * alpha + jnp.sum(exp_s, axis=-1), oi * alpha[:, :, None] + pv

    m_init = jnp.full((tq, n_h), -1e9, f32) if sink is None else jnp.broadcast_to(sink.astype(f32).reshape(1, n_h), (tq, n_h))
    l_init = jnp.zeros((tq, n_h), f32) if sink is None else jnp.ones((tq, n_h), f32)
    _, l_end, o_end = jax.lax.fori_loop(0, int(kf.shape[0]) // bk, _k_step, (m_init, l_init, jnp.zeros((tq, n_h, hd), f32)))
    return jnp.where(q_valid[:, None, None] & (l_end[:, :, None] > 0.0), o_end / jnp.maximum(l_end[:, :, None], f32(1e-12)), f32(0.0)).astype(q.dtype)


def chunk_masked_attn_bf16(jnp: Any, lax: Any, q_rot: Any, k_rot: Any, v_chunk: Any, mask_qk: Any) -> Tuple[Any, Any]:
    """Grouped GQA masked attention without repeating KV heads, returning ``(out_f32, lse_f32)``."""
    f32 = jnp.float32
    t_q, h, d = (int(x) for x in q_rot.shape[:3])
    t_k, kvh = int(k_rot.shape[0]), int(k_rot.shape[1])
    rep, dt = h // kvh, (jnp.bfloat16 if k_rot.dtype == jnp.bfloat16 else f32)
    logits = (lax.dot_general(jnp.asarray(q_rot, dt).reshape(t_q, kvh, rep, d), jnp.asarray(k_rot, dt), (((3,), (2,)), ((1,), (1,))), preferred_element_type=f32) * f32(d ** -0.5)).transpose(1, 0, 2, 3).reshape(t_q, h, t_k)
    has_any = jnp.any(mask_qk, axis=-1, keepdims=True)
    logits = jnp.where(mask_qk[:, None, :], logits, f32(-1e30))
    m = jnp.max(logits, axis=-1, keepdims=True)
    exp_w = jnp.where(mask_qk[:, None, :], jnp.exp(logits - m), f32(0.0))
    denom = jnp.sum(exp_w, axis=-1, keepdims=True)
    probs = jnp.where(has_any[:, None, :] & (denom > 0.0), exp_w / jnp.maximum(denom, f32(1e-30)), f32(0.0))
    out = lax.dot_general(probs.astype(dt).reshape(t_q, kvh, rep, t_k), jnp.asarray(v_chunk, dt), (((3,), (0,)), ((1,), (1,))), preferred_element_type=f32).transpose(1, 0, 2, 3).reshape(t_q, h, d)
    lse = jnp.where(has_any, m[..., 0] + jnp.log(jnp.maximum(denom[..., 0], f32(1e-30))), f32(-1e30))
    return out.astype(f32), lse.astype(f32)


def _block_stats_1d(jnp: Any, pos: Any, seq: Any, val: Any, blk_sz: int) -> Tuple[Any, ...]:
    n_blk, hi, i32 = int(pos.shape[0]) // blk_sz, jnp.int32(0x3FFFFFFF), jnp.int32
    pv, sv, vv = pos.reshape(n_blk, blk_sz), seq.reshape(n_blk, blk_sz), val.reshape(n_blk, blk_sz)
    return jnp.any(vv, axis=1).astype(i32), jnp.where(vv, pv, hi).min(axis=1), jnp.where(vv, pv, i32(-1)).max(axis=1), jnp.where(vv, sv, hi).min(axis=1), jnp.where(vv, sv, i32(-1)).max(axis=1)


def _splash_online_attend(
    jnp: Any, lax: Any, q_r: Any, k_t: Any, v_t: Any, m_ok: Any, o_acc: Any, m_acc: Any, l_acc: Any,
    rep: int, bq: int, bk: int, d: int, sm_scale: float,
) -> None:
    f32, bf16, row_has = jnp.float32, jnp.bfloat16, jnp.any(m_ok, axis=1, keepdims=True)
    for g in range(rep):
        qk = jnp.where(m_ok, lax.dot_general(q_r[0, g].astype(bf16), k_t, (((1,), (1,)), ((), ())), preferred_element_type=f32) * f32(sm_scale), f32(-1e9))
        mt = jnp.where(row_has, jnp.max(qk, axis=1, keepdims=True), f32(-1e30))
        mp = m_acc[g]
        mn = jnp.maximum(mp, jnp.broadcast_to(mt, (bq, 128)))
        a128 = jnp.exp(mp - mn)
        p = jnp.where(m_ok, jnp.exp(qk - jnp.broadcast_to(mn[:, :1], (bq, bk))), f32(0.0))
        l_acc[g] = l_acc[g] * a128 + jnp.broadcast_to(jnp.sum(p, axis=1, keepdims=True), (bq, 128))
        o_acc[g] = o_acc[g] * jnp.broadcast_to(a128[:, :1], (bq, d)) + lax.dot_general(p.astype(bf16), v_t, (((1,), (0,)), ((), ())), preferred_element_type=f32)
        m_acc[g] = mn


def _splash_pallas_exec(
    jnp: Any, lax: Any, q_gqa: Any, k_kv: Any, v_kv: Any, q_pos: Any, q_seq: Any, q_val: Any, k_pos: Any, k_seq: Any, k_val: Any, *,
    sm_scale: float, bq: int, bk: int, return_lse: bool, k_blk_ok: Any = None, compress_ratio: int = 1, blk_hit_u8: Any = None, name: str = "splash_gqa",
) -> Any:
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    kvh, rep, t_q, d = (int(x) for x in q_gqa.shape)
    t_k, c_i, is_sparse = int(k_kv.shape[1]), int(compress_ratio), blk_hit_u8 is not None
    if is_sparse and (bk // c_i) % 128 != 0 and (t_k % (c_i * 128)) == 0 and c_i <= 16:
        bk = c_i * 128
    bk_c = (bk // c_i) if is_sparse else 0
    expand_mask, use_blk_ok = is_sparse and ((bk_c % 128) != 0), (not is_sparse) and (k_blk_ok is not None) and (c_i > 1)
    n_q, n_k, rep_lanes, f32, bf16, i32 = t_q // bq, t_k // bk, bk // 128, jnp.float32, jnp.bfloat16, jnp.int32
    q_st, k_st = _block_stats_1d(jnp, q_pos, q_seq, q_val, bq), _block_stats_1d(jnp, k_pos, k_seq, k_val, bk)
    qm_all = jnp.stack([lax.broadcast_in_dim(v.astype(i32), (t_q, 128), (0,)) for v in (q_pos, q_seq, q_val)], axis=0)
    k_vecs = (k_pos, k_seq, k_val) if is_sparse else (k_pos, k_seq, k_val, k_blk_ok if use_blk_ok else jnp.ones((t_k,), i32))
    km_all = jnp.stack([lax.broadcast_in_dim(v.astype(i32), (8, t_k), (1,)) for v in k_vecs], axis=0)
    if is_sparse:
        qmin_tail = jnp.where(q_val.reshape(n_q, bq), (((q_pos + i32(1)) // i32(c_i)) * i32(c_i)).reshape(n_q, bq), i32(0x3FFFFFFF)).min(axis=1)
        tile_hit = (jnp.any(blk_hit_u8.reshape(n_q, bq, n_k, bk_c) != 0, axis=(1, 3)) | ((k_st[2][None, :] >= qmin_tail[:, None]) & (k_st[1][None, :] <= q_st[2][:, None]))).astype(i32)
        mask_in, scalars = (jnp.repeat(blk_hit_u8, c_i, axis=1).astype(jnp.int8) if expand_mask else blk_hit_u8.astype(jnp.int8)), (*q_st, *k_st, tile_hit)
    else:
        mask_in, scalars = None, (*q_st, *k_st)

    def _kernel(*refs):
        qi, ki = pl.program_id(1), pl.program_id(2)
        qhv_r, _qminp, qmaxp_r, qmins_r, qmaxs_r, khv_r, kminp_r, _kmaxp, kmins_r, kmaxs_r = refs[:10]
        off, tile_r = (11, refs[10]) if is_sparse else (10, None)
        q_r, k_r, v_r, qm_r, km_r = refs[off : off + 5]
        m_r = refs[off + 5] if is_sparse else None
        o_r, lse_r, o_acc, m_acc, l_acc = refs[off + (6 if is_sparse else 5) :]

        @pl.when(ki == 0)
        def _init():
            o_acc[...] = jnp.zeros((rep, bq, d), f32)
            m_acc[...] = jnp.full((rep, bq, 128), f32(-1e30), f32)
            l_acc[...] = jnp.zeros((rep, bq, 128), f32)

        active = (qhv_r[qi] != 0) & (khv_r[ki] != 0) & (kminp_r[ki] <= qmaxp_r[qi]) & (kmaxs_r[ki] >= qmins_r[qi]) & (kmins_r[ki] <= qmaxs_r[qi])
        if is_sparse:
            active = active & (tile_r[qi, ki] != 0)

        @pl.when(active)
        def _attend():
            qp, qs, qv = jnp.tile(qm_r[0], (1, rep_lanes)), jnp.tile(qm_r[1], (1, rep_lanes)), jnp.tile(qm_r[2], (1, rep_lanes)) != 0
            kp, ks, kv = jnp.broadcast_to(km_r[0, :1, :], (bq, bk)), jnp.broadcast_to(km_r[1, :1, :], (bq, bk)), jnp.broadcast_to(km_r[2, :1, :], (bq, bk)) != 0
            m_ok = qv & kv & (qs == ks) & (kp <= qp)
            if is_sparse or use_blk_ok:
                tail_p = ((qp + i32(1)) // i32(c_i)) * i32(c_i)
                if is_sparse:
                    mb_raw = m_r[...].astype(i32)
                    mb = (mb_raw != 0) if expand_mask else (jnp.repeat(mb_raw[:, :, None], c_i, axis=2).reshape(bq, bk) != 0)
                else:
                    mb = jnp.broadcast_to(km_r[3, :1, :], (bq, bk)) != 0
                m_ok = m_ok & (mb | (kp >= tail_p))
            _splash_online_attend(jnp, lax, q_r, k_r[0].astype(bf16), v_r[0].astype(bf16), m_ok, o_acc, m_acc, l_acc, rep, bq, bk, d, sm_scale)

        @pl.when(ki == n_k - 1)
        def _store():
            for g in range(rep):
                l1 = l_acc[g][:, :1]
                o_r[0, g] = jnp.where(jnp.broadcast_to(l1 > f32(0.0), (bq, d)), o_acc[g] / jnp.broadcast_to(jnp.maximum(l1, f32(1e-30)), (bq, d)), f32(0.0))
                lse_r[0, g] = jnp.where(l_acc[g] > f32(0.0), m_acc[g] + jnp.log(jnp.maximum(l_acc[g], f32(1e-30))), f32(-1e30))

    in_specs = [
        pl.BlockSpec((1, rep, bq, d), lambda h, qi, _ki, *_: (h, 0, qi, 0)),
        pl.BlockSpec((1, bk, d), lambda h, _qi, ki, *_: (h, ki, 0)),
        pl.BlockSpec((1, bk, d), lambda h, _qi, ki, *_: (h, ki, 0)),
        pl.BlockSpec((3, bq, 128), lambda _h, qi, _ki, *_: (0, qi, 0)),
        pl.BlockSpec((len(k_vecs), 8, bk), lambda _h, _qi, ki, *_: (0, 0, ki)),
    ]
    call_args = [*scalars, q_gqa.astype(bf16), k_kv.astype(bf16), v_kv.astype(bf16), qm_all, km_all]
    if is_sparse:
        in_specs.append(pl.BlockSpec((bq, bk if expand_mask else bk_c), lambda _h, qi, ki, *_: (qi, ki)))
        call_args.append(mask_in)
    out_o, out_lse = pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalars), grid=(kvh, n_q, n_k), in_specs=in_specs,
            out_specs=[pl.BlockSpec((1, rep, bq, d), lambda h, qi, _ki, *_: (h, 0, qi, 0)), pl.BlockSpec((1, rep, bq, 128), lambda h, qi, _ki, *_: (h, 0, qi, 0))],
            scratch_shapes=[pltpu.VMEM((rep, bq, d), f32), pltpu.VMEM((rep, bq, 128), f32), pltpu.VMEM((rep, bq, 128), f32)],
        ),
        out_shape=[jax.ShapeDtypeStruct((kvh, rep, t_q, d), f32), jax.ShapeDtypeStruct((kvh, rep, t_q, 128), f32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")), name=name,
    )(*call_args)
    return (out_o, out_lse[:, :, :, 0]) if return_lse else out_o


def splash_gqa_causal_pallas(
    jnp: Any, lax: Any, q_gqa: Any, k_kv: Any, v_kv: Any, q_pos: Any, q_seq: Any, q_val: Any, k_pos: Any, k_seq: Any, k_val: Any,
    *, sm_scale: float, bq: int = 128, bk: int = 128, return_lse: bool = False, k_blk_ok: Any = None, compress_ratio: int = 1,
) -> Any:
    """GQA causal+segmented Splash Pallas attention ``(kvh, rep, t_q, d) x (kvh, t_k, d)``."""
    return _splash_pallas_exec(jnp, lax, q_gqa, k_kv, v_kv, q_pos, q_seq, q_val, k_pos, k_seq, k_val, sm_scale=sm_scale, bq=bq, bk=bk, return_lse=return_lse, k_blk_ok=k_blk_ok, compress_ratio=compress_ratio, name="splash_gqa_causal")


def splash_gqa_block_sparse_pallas(
    jnp: Any, lax: Any, q_gqa: Any, k_kv: Any, v_kv: Any, blk_hit_u8: Any, q_pos: Any, q_seq: Any, q_val: Any, k_pos: Any, k_seq: Any, k_val: Any,
    *, c: int, sm_scale: float, bq: int = 128, bk: int = 512, return_lse: bool = False,
) -> Any:
    """GQA block-sparse Splash Pallas kernel with Mosaic-aligned compressed mask tiles."""
    return _splash_pallas_exec(jnp, lax, q_gqa, k_kv, v_kv, q_pos, q_seq, q_val, k_pos, k_seq, k_val, sm_scale=sm_scale, bq=bq, bk=bk, return_lse=return_lse, compress_ratio=c, blk_hit_u8=blk_hit_u8, name="splash_gqa_sparse")


def _sel_to_blk_hit_i8(jnp: Any, sel: Any, n_rows: int, n_blocks: int, blk_offset: Any = None) -> Any:
    i32 = jnp.int32
    nb = int(n_blocks)
    q_rng = jnp.arange(n_rows, dtype=i32)[:, None]
    if blk_offset is None:
        rel = jnp.where((sel >= 0) & (sel < nb), sel, i32(nb))
    else:
        in_sh = (sel >= blk_offset) & (sel < blk_offset + i32(nb))
        rel = jnp.where(in_sh, sel - blk_offset, i32(nb))
    return jnp.zeros((n_rows, nb + 1), jnp.int8).at[q_rng, rel].set(jnp.int8(1))[:, :nb]


def splash_gqa_block_sparse_chunked(
    jnp: Any, lax: Any, q_gqa: Any, k_kv: Any, v_kv: Any, sel: Any,
    q_pos: Any, q_seq: Any, q_val: Any, k_pos: Any, k_seq: Any, k_val: Any, *,
    n_blocks: int, c: int, sm_scale: float, bq: int = 128, bk: int = 512,
    q_chunk: int = 512, return_lse: bool = False, blk_offset: Any = None,
) -> Any:
    """Chunked Q-scan wrapper over ``splash_gqa_block_sparse_pallas`` building bounded ``(q_chunk, n_blocks)`` masks."""
    kvh, rep, t_q, d = (int(x) for x in q_gqa.shape)
    qc = int(q_chunk)
    if t_q <= qc or qc <= 0 or (t_q % qc) != 0:
        hit = _sel_to_blk_hit_i8(jnp, sel, t_q, n_blocks, blk_offset)
        return splash_gqa_block_sparse_pallas(
            jnp, lax, q_gqa, k_kv, v_kv, hit, q_pos, q_seq, q_val, k_pos, k_seq, k_val,
            c=c, sm_scale=sm_scale, bq=bq, bk=bk, return_lse=return_lse,
        )
    n_qt = t_q // qc
    q_tiles = q_gqa.reshape(kvh, rep, n_qt, qc, d).transpose(2, 0, 1, 3, 4)
    sel_tiles = sel.reshape(n_qt, qc, -1)
    pos_tiles, seq_tiles, val_tiles = q_pos.reshape(n_qt, qc), q_seq.reshape(n_qt, qc), q_val.reshape(n_qt, qc)

    def _scan_q(carry: Any, xs: Tuple[Any, ...]) -> Tuple[Any, Any]:
        q_c, sel_c, p_q, s_q, v_q = xs
        hit_c = _sel_to_blk_hit_i8(jnp, sel_c, qc, n_blocks, blk_offset)
        res = splash_gqa_block_sparse_pallas(
            jnp, lax, q_c, k_kv, v_kv, hit_c, p_q, s_q, v_q, k_pos, k_seq, k_val,
            c=c, sm_scale=sm_scale, bq=bq, bk=bk, return_lse=return_lse,
        )
        if return_lse:
            co_c, cl_c = res
            return carry, (co_c.transpose(2, 0, 1, 3), cl_c.transpose(2, 0, 1))
        return carry, res.transpose(2, 0, 1, 3)

    _, scanned = lax.scan(_scan_q, None, (q_tiles, sel_tiles, pos_tiles, seq_tiles, val_tiles))
    if return_lse:
        co_all, cl_all = scanned
        return co_all.reshape(t_q, kvh, rep, d).transpose(1, 2, 0, 3), cl_all.reshape(t_q, kvh, rep).transpose(1, 2, 0)
    return scanned.reshape(t_q, kvh, rep, d).transpose(1, 2, 0, 3)


def _splash_ring_cp(
    jnp: Any, lax: Any, q_rot: Any, k_rot_l: Any, v_new: Any, pos_l: Any, seq_l: Any, valid_l: Any, *,
    cp_axis: str, cp_size: int, extra_init: Any, step_fn: Callable[..., Tuple[Any, Any]],
) -> Any:
    f32, bf16 = jnp.float32, jnp.bfloat16
    t_l, h_tot, d = (int(x) for x in q_rot.shape)
    kvh = int(k_rot_l.shape[1])
    q_gqa = q_rot.astype(bf16).reshape(t_l, kvh, h_tot // kvh, d).transpose(1, 2, 0, 3)
    acc_o, acc_lse = jnp.zeros((t_l, h_tot, d), f32), jnp.full((t_l, h_tot), f32(-1e30), f32)
    state = (k_rot_l.astype(bf16).swapaxes(0, 1), v_new.astype(bf16).swapaxes(0, 1), pos_l, seq_l, valid_l, extra_init)
    perm = [(i, (i + 1) % int(cp_size)) for i in range(int(cp_size))]
    for step_i in range(int(cp_size)):
        co, clse = step_fn(q_gqa, *state, t_l, d)
        acc_o, acc_lse = merge_attn_states_jax(acc_o, acc_lse, co.reshape(h_tot, t_l, d).swapaxes(0, 1), clse.reshape(h_tot, t_l).swapaxes(0, 1))
        if step_i + 1 < int(cp_size):
            state = lax.ppermute(state, cp_axis, perm)
    return jnp.where(valid_l[:, None, None], acc_o, f32(0.0)).astype(f32)


def splash_ring_causal_cp(
    jnp: Any, lax: Any, q_rot: Any, k_rot_l: Any, v_new: Any, pos_l: Any, seq_l: Any, valid_l: Any, *,
    cp_axis: str, cp_size: int, k_blk_ok_l: Any = None, compress_ratio: int = 1,
) -> Any:
    """Ring CP causal GQA SplashAttention via ``ppermute`` of ``(K, V)``."""
    t_l = int(q_rot.shape[0])
    bk = 512 if (t_l % 512) == 0 else (256 if (t_l % 256) == 0 else 128)
    return _splash_ring_cp(
        jnp, lax, q_rot, k_rot_l, v_new, pos_l, seq_l, valid_l, cp_axis=cp_axis, cp_size=cp_size,
        extra_init=(k_blk_ok_l if k_blk_ok_l is not None else jnp.ones((t_l,), jnp.bool_)),
        step_fn=lambda q_g, k_c, v_c, p_c, s_c, vl_c, kb_c, _tl, d: splash_gqa_causal_pallas(
            jnp, lax, q_g, k_c, v_c, pos_l, seq_l, valid_l, p_c, s_c, vl_c,
            sm_scale=float(d ** -0.5), bq=128, bk=bk, return_lse=True,
            k_blk_ok=(kb_c if k_blk_ok_l is not None else None), compress_ratio=compress_ratio,
        ),
    )


def splash_ring_sparse_cp(
    jnp: Any, lax: Any, q_rot: Any, k_rot_l: Any, v_new: Any, blk_hit_l: Any, pos_l: Any, seq_l: Any, valid_l: Any, *,
    cp_axis: str, cp_size: int, c: int, sel: Any = None,
) -> Any:
    """Ring CP block-sparse GQA SplashAttention (streams ``K, V`` + bounded per-tile/shard ``hit``)."""
    f32, bf16, i32 = jnp.float32, jnp.bfloat16, jnp.int32
    t_l, h_tot, d = (int(x) for x in q_rot.shape)
    kvh = int(k_rot_l.shape[1])
    rep, n_blk_loc, sm_scale = h_tot // kvh, t_l // c, float(d ** -0.5)
    q_gqa = q_rot.astype(bf16).reshape(t_l, kvh, rep, d).transpose(1, 2, 0, 3)
    acc_o, acc_lse = jnp.zeros((t_l, h_tot, d), f32), jnp.full((t_l, h_tot), f32(-1e30), f32)
    k_cur, v_cur = k_rot_l.astype(bf16).swapaxes(0, 1), v_new.astype(bf16).swapaxes(0, 1)
    p_cur, s_cur, vld_cur, rank_cur = pos_l, seq_l, valid_l, lax.axis_index(cp_axis)
    perm = [(i, (i + 1) % int(cp_size)) for i in range(int(cp_size))]
    qc = 512 if (sel is not None and t_l > 1024 and (t_l % 512) == 0) else t_l
    for step_i in range(int(cp_size)):
        blk_start = rank_cur * i32(n_blk_loc)
        if sel is None:
            hit_step = lax.dynamic_slice(blk_hit_l, (0, blk_start), (t_l, n_blk_loc)).astype(jnp.int8)
            co, clse = splash_gqa_block_sparse_pallas(
                jnp, lax, q_gqa, k_cur, v_cur, hit_step, pos_l, seq_l, valid_l, p_cur, s_cur, vld_cur,
                c=c, sm_scale=sm_scale, bq=128, bk=512, return_lse=True,
            )
        else:
            co, clse = splash_gqa_block_sparse_chunked(
                jnp, lax, q_gqa, k_cur, v_cur, sel, pos_l, seq_l, valid_l, p_cur, s_cur, vld_cur,
                n_blocks=n_blk_loc, c=c, sm_scale=sm_scale, bq=128, bk=512, q_chunk=qc,
                return_lse=True, blk_offset=blk_start,
            )
        co_t, cl_t = co.reshape(h_tot, t_l, d).swapaxes(0, 1), clse.reshape(h_tot, t_l).swapaxes(0, 1)
        acc_o, acc_lse = merge_attn_states_jax(acc_o, acc_lse, co_t, cl_t)
        if step_i + 1 < int(cp_size):
            k_cur, v_cur, p_cur, s_cur, vld_cur, rank_cur = lax.ppermute(
                (k_cur, v_cur, p_cur, s_cur, vld_cur, rank_cur), cp_axis, perm,
            )
    return jnp.where(valid_l[:, None, None], acc_o, f32(0.0)).astype(f32)
