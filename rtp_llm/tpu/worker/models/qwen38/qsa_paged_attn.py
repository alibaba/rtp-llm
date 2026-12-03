# -*- coding: utf-8 -*-
"""Paged QSA sparse attention with native FP8 StreamIndex Top-K and Ring-Q Pallas FlashAttention."""
from __future__ import annotations

import os
from typing import Any, List, NamedTuple, Optional, Tuple

_NEG = -1e9
_ATOL_TOPK = -1e8
_SAL_PAGE = 128
_KV_PACKING = 4
_FP8_E4M3_MAX = 448.0


class QsaPagedAttnConfig(NamedTuple):
    num_attention_heads: int            # ht
    num_key_value_heads: int            # kvh
    head_dim: int                       # d (128)
    indexer_n_heads: int                # ni
    indexer_head_dim: int               # di (128)
    indexer_compress_ratio: int         # c_rat (16)
    indexer_block_topk: int             # k_top (128)
    page_tokens: int                    # pt (128 -> pb = 8)
    p_max: int                          # align_to(ceil(max_model_len / pt), 16)
    sm_scale: float                     # d ** -0.5
    p_buckets: Optional[Tuple[int, ...]] = None


def _cdiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _align_to(x: int, a: int) -> int:
    return _cdiv(x, a) * int(a)


def quantize_indexer_blocks_fp8(jnp: Any, lax: Any, blk_bf16_or_f32: Any) -> Tuple[Any, Any]:
    """Quantize [..., di] blocks to (float8_e4m3fn[..., di], uint8_e8m0[...])."""
    xf = jnp.asarray(blk_bf16_or_f32, jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    ratio = jnp.maximum(amax / jnp.float32(_FP8_E4M3_MAX), jnp.float32(2.0 ** -126))
    exp_i32 = jnp.clip(jnp.ceil(jnp.log2(ratio)).astype(jnp.int32) + jnp.int32(127), 1, 254)
    scale_f32 = lax.bitcast_convert_type(exp_i32.astype(jnp.uint32) << jnp.uint32(23), jnp.float32)
    q_fp8 = jnp.clip(xf / scale_f32, jnp.float32(-_FP8_E4M3_MAX), jnp.float32(_FP8_E4M3_MAX)).astype(jnp.float8_e4m3fn)
    return q_fp8, exp_i32[..., 0].astype(jnp.uint8)


def pack_page_table_to_sal(
    jnp: Any, lax: Any, qi_fp8: Any, qi_e8m0: Any, page_table_1d: Any, *, p_max: int, pb: int, di: int,
) -> Any:
    """Gather (p_max, pb, di) over static page_table and pack into KVLayout.SEQ_ALONG_LANE uint8 (p_max//16, di//4+1, 4, 128)."""
    total_blocks = int(p_max) * int(pb)
    if total_blocks % _SAL_PAGE != 0 or int(di) % _KV_PACKING != 0:
        raise ValueError(f"SEQ_ALONG_LANE requires (p_max*pb)%128==0 and di%4==0, got p_max={p_max}, pb={pb}, di={di}")
    n_sal = total_blocks // _SAL_PAGE
    n_phys = int(qi_fp8.shape[0])
    pt = page_table_1d.reshape(int(p_max)).astype(jnp.int32)
    valid_pg = (pt >= jnp.int32(0)) & (pt < jnp.int32(n_phys))
    safe_pt = jnp.where(valid_pg, pt, jnp.int32(0))
    k_u8 = lax.bitcast_convert_type(qi_fp8, jnp.uint8)[safe_pt]
    s_u8 = qi_e8m0.astype(jnp.uint8)[safe_pt]
    k_u8 = jnp.where(valid_pg[:, None, None], k_u8, jnp.uint8(0))
    s_u8 = jnp.where(valid_pg[:, None], s_u8, jnp.uint8(1))
    k_pg = k_u8.reshape(n_sal, _SAL_PAGE, int(di))
    s_pg = s_u8.reshape(n_sal, _SAL_PAGE)
    k_sal = k_pg.swapaxes(1, 2).reshape(n_sal, int(di) // _KV_PACKING, _KV_PACKING, _SAL_PAGE)
    s_sal = jnp.pad(s_pg[:, None, None, :], ((0, 0), (0, 0), (0, _KV_PACKING - 1), (0, 0)), constant_values=0)
    return jnp.concatenate([k_sal, s_sal], axis=1)


def _unpack_sal_to_f32(jnp: Any, lax: Any, ckv: Any, *, s_max: int, n_blk: int, di: int) -> Any:
    n_sal_total = int(ckv.shape[0])
    n_sal_seq = n_sal_total // int(s_max)
    k_u8 = (
        ckv[:, : int(di) // _KV_PACKING, :, :]
        .reshape(int(s_max), n_sal_seq, int(di), _SAL_PAGE)
        .swapaxes(2, 3)
        .reshape(int(s_max), int(n_blk), int(di))
    )
    k_fp8 = lax.bitcast_convert_type(k_u8, jnp.float8_e4m3fn).astype(jnp.float32)
    s_u8 = ckv[:, int(di) // _KV_PACKING, 0, :].reshape(int(s_max), int(n_blk))
    s_f32 = lax.bitcast_convert_type((s_u8.astype(jnp.uint32) & jnp.uint32(0xFF)) << jnp.uint32(23), jnp.float32)
    return k_fp8 * s_f32[..., None]


def _pad_leading(jnp: Any, arr: Any, pad: int, cv: Any = 0) -> Any:
    if pad <= 0:
        return arr
    return jnp.pad(arr, ((0, pad),) + ((0, 0),) * (arr.ndim - 1), constant_values=cv)


def _cpu_fp8_topk_from_sal(
    jnp: Any, lax: Any, q_idx_rot: Any, ckv: Any, pos_q: Any, seq_id_q: Any, valid_q: Any, kv_lens: Any, *,
    s_max: int, p_max: int, pb: int, c_rat: int, k_top: int, di: int,
) -> Any:
    t_loc, n_blk = int(q_idx_rot.shape[0]), int(p_max) * int(pb)
    k_sel = min(int(k_top), n_blk)
    k_deq = _unpack_sal_to_f32(jnp, lax, ckv, s_max=s_max, n_blk=n_blk, di=di)
    blk_ar = jnp.arange(n_blk, dtype=jnp.int32)
    kv_comp_all = kv_lens.astype(jnp.int32) // jnp.int32(c_rat)
    k_deq = jnp.where((blk_ar[None, :] < kv_comp_all[:, None])[:, :, None], k_deq, jnp.float32(0.0))
    q_clean = jnp.where(valid_q[:, None, None], q_idx_rot.astype(jnp.float32), jnp.float32(0.0))

    q_tile = min(t_loc, 128)
    b_tile = min(n_blk, 1024)
    nq, nb_t = _cdiv(t_loc, q_tile), _cdiv(n_blk, b_tile)
    pq, pb_pad = nq * q_tile - t_loc, nb_t * b_tile - n_blk
    q_pack = (
        _pad_leading(jnp, q_clean, pq).reshape(nq, q_tile, int(q_idx_rot.shape[1]), di),
        _pad_leading(jnp, pos_q.astype(jnp.int32), pq).reshape(nq, q_tile),
        _pad_leading(jnp, seq_id_q.astype(jnp.int32), pq).reshape(nq, q_tile),
        _pad_leading(jnp, valid_q.astype(jnp.bool_), pq, False).reshape(nq, q_tile),
    )
    sc_s = jnp.float32(di ** -0.5)
    k_step = min(k_sel, b_tile)

    def _score_seq(s_idx: Any, acc_sel: Any) -> Any:
        kd_s = k_deq[s_idx]
        kv_lim = kv_comp_all[s_idx]
        b_pack = (
            jnp.arange(nb_t, dtype=jnp.int32) * jnp.int32(b_tile),
            _pad_leading(jnp, kd_s, pb_pad).reshape(nb_t, b_tile, di),
            _pad_leading(jnp, blk_ar < kv_lim, pb_pad, False).reshape(nb_t, b_tile),
        )

        def _scan_q(_c: Any, qxs: Any) -> Tuple[Any, Any]:
            qt, pqt, sqt, vqt = qxs
            v_seq = vqt & (sqt == s_idx)
            caus_lim = jnp.minimum(kv_lim, (pqt + jnp.int32(1)) // jnp.int32(c_rat))

            def _scan_b(cb: Any, bxs: Any) -> Tuple[Any, Any]:
                b_base, bt, blv = bxs
                raw = lax.dot_general(qt, bt, (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                sc = jnp.sum(jnp.maximum(raw, jnp.float32(0.0)), axis=1) * sc_s
                b_pos = b_base + jnp.arange(b_tile, dtype=jnp.int32)
                ok = v_seq[:, None] & blv[None, :] & (b_pos[None, :] < caus_lim[:, None])
                tv, to = lax.top_k(jnp.where(ok, sc, jnp.float32(_NEG)), k_step)
                nv, pick = lax.top_k(jnp.concatenate([cb[0], tv], -1), k_sel)
                co = jnp.concatenate([cb[1], to.astype(jnp.int32) + b_base], -1)
                return (nv, jnp.take_along_axis(co, pick, axis=-1)), None

            init = (
                jnp.full((q_tile, k_sel), jnp.float32(_NEG), jnp.float32),
                jnp.full((q_tile, k_sel), jnp.int32(-1), jnp.int32),
            )
            (fv, fo), _ = lax.scan(_scan_b, init, b_pack)
            return None, jnp.where(fv > _ATOL_TOPK, fo, jnp.int32(-1)).astype(jnp.int32)

        sel_s = lax.scan(_scan_q, None, q_pack)[1].reshape(nq * q_tile, k_sel)[:t_loc]
        if k_sel < k_top:
            sel_s = jnp.pad(sel_s, ((0, 0), (0, int(k_top) - k_sel)), constant_values=jnp.int32(-1))
        return jnp.where((valid_q & (seq_id_q == s_idx))[:, None], sel_s, acc_sel)

    init_sel = jnp.full((t_loc, int(k_top)), jnp.int32(-1), jnp.int32)
    return lax.fori_loop(0, int(s_max), _score_seq, init_sel)


def _select_topk_blocks(
    jax: Any, jnp: Any, lax: Any, cfg: QsaPagedAttnConfig,
    q_idx_rot: Any, qi_p_fp8: Any, qi_p_scale: Any, page_table: Any,
    pos_q: Any, seq_id_q: Any, valid_q: Any, kv_lens: Any, *,
    ring_axis: Optional[str], ring_size: int,
    rank_i32: Optional[Any] = None, blocks_per_rank: Optional[int] = None,
) -> Any:
    c_rat, k_top = int(cfg.indexer_compress_ratio), int(cfg.indexer_block_topk)
    pt, di, ni = int(cfg.page_tokens), int(cfg.indexer_head_dim), int(cfg.indexer_n_heads)
    s_max, p_max = int(page_table.shape[0]), int(page_table.shape[1])
    pb = pt // c_rat
    t_loc = int(q_idx_rot.shape[0])
    max_kv = jnp.max(kv_lens.astype(jnp.int32))
    early_exit = (max_kv // jnp.int32(c_rat)) <= jnp.int32(k_top)

    def _fast_path(_: Any) -> Any:
        s_safe = jnp.clip(seq_id_q.astype(jnp.int32), 0, s_max - 1)
        kv_comp = kv_lens.astype(jnp.int32)[s_safe] // jnp.int32(c_rat)
        caus_comp = (pos_q.astype(jnp.int32) + jnp.int32(1)) // jnp.int32(c_rat)
        vis = jnp.minimum(kv_comp, caus_comp)
        ar_k = jnp.arange(k_top, dtype=jnp.int32)[None, :]
        return jnp.where(valid_q[:, None] & (ar_k < vis[:, None]), ar_k, jnp.int32(-1)).astype(jnp.int32)

    def _common_path(_: Any) -> Any:
        if ring_axis is not None and int(ring_size) > 1:
            if rank_i32 is not None and blocks_per_rank is not None and (s_max * p_max) <= 256 and (di % 4) == 0:
                bpr_i = int(blocks_per_rank)
                pt_1d = page_table.reshape(-1).astype(jnp.int32)
                n_live_pg_vec = (kv_lens.astype(jnp.int32) + jnp.int32(pt - 1)) // jnp.int32(pt)
                live_1d = jnp.tile(jnp.arange(p_max, dtype=jnp.int32), s_max) < jnp.repeat(n_live_pg_vec, p_max)
                rk_start = rank_i32.astype(jnp.int32) * jnp.int32(bpr_i)
                rk_end = rk_start + jnp.int32(bpr_i)
                valid_pg = live_1d & (pt_1d >= jnp.int32(0)) & (pt_1d < jnp.int32(int(ring_size) * bpr_i))
                is_mine = valid_pg & (pt_1d >= rk_start) & (pt_1d < rk_end)
                loc_slot = jnp.where(is_mine, pt_1d - rk_start, jnp.int32(0))
                k_u8 = lax.bitcast_convert_type(qi_p_fp8, jnp.uint8).reshape(bpr_i, pb, di)[loc_slot]
                k_u32 = lax.bitcast_convert_type(jnp.where(is_mine[:, None, None], k_u8, jnp.uint8(0)).reshape(s_max * p_max, pb, di // 4, 4), jnp.uint32)
                s_u32 = jnp.where(is_mine[:, None], qi_p_scale.astype(jnp.uint8).reshape(bpr_i, pb)[loc_slot].astype(jnp.uint32), jnp.uint32(0))
                k_sub_u8 = lax.bitcast_convert_type(lax.psum(k_u32, ring_axis), jnp.uint8).reshape(s_max * p_max, pb, di)
                qi_all_fp8 = lax.bitcast_convert_type(k_sub_u8, jnp.float8_e4m3fn)
                qi_all_scale = lax.psum(s_u32, ring_axis).astype(jnp.uint8).reshape(s_max * p_max, pb)
                pt_sal = jnp.where(valid_pg, jnp.arange(s_max * p_max, dtype=jnp.int32), jnp.int32(-1))
            else:
                qi_all_fp8 = lax.all_gather(qi_p_fp8, ring_axis, axis=0, tiled=True)
                qi_all_scale = lax.all_gather(qi_p_scale, ring_axis, axis=0, tiled=True)
                pt_sal = page_table.reshape(-1)
        else:
            qi_all_fp8, qi_all_scale, pt_sal = qi_p_fp8, qi_p_scale, page_table.reshape(-1)

        def _run_topk(_: Any) -> Any:
            ckv = pack_page_table_to_sal(
                jnp, lax, qi_all_fp8, qi_all_scale, pt_sal,
                p_max=s_max * p_max, pb=pb, di=di,
            )
            can_tpu_si = (
                str(jax.default_backend()) == "tpu"
                and (di % 128) == 0
                and (k_top % 16) == 0
                and 0 < k_top <= 4096
                and (c_rat & (c_rat - 1)) == 0
                and t_loc >= 1
            )
            if can_tpu_si:
                from rtp_llm.tpu.worker.kernels.glm53.deepseek_v4.streamindex_topk.streamindex_topk import (
                    KVLayout,
                    streamindex_topk,
                )

                s_ids = jnp.arange(s_max, dtype=jnp.int32)[:, None]
                in_s = valid_q[None, :] & (seq_id_q[None, :] == s_ids)
                q_cnt_s = jnp.sum(in_s, axis=1, dtype=jnp.int32)
                max_pos_s = jnp.max(jnp.where(in_s, pos_q[None, :], jnp.int32(-1)), axis=1)
                eff_seq_len_s = jnp.where(q_cnt_s > 0, jnp.minimum(kv_lens.astype(jnp.int32), max_pos_s + jnp.int32(1)), jnp.int32(0))
                cu_q_lens = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(q_cnt_s, dtype=jnp.int32)])
                sal_per_seq = int(ckv.shape[0]) // s_max
                pgi = jnp.arange(s_max * sal_per_seq, dtype=jnp.int32)
                bq = 128 if (t_loc % 128) == 0 else (64 if (t_loc % 64) == 0 else min(128, t_loc))
                ch_t = 256 if (t_loc % 256 == 0 and 256 % bq == 0) else (128 if (t_loc % 128 == 0 and 128 % bq == 0) else bq)
                w_idx = jnp.full((t_loc, ni), jnp.float32(di ** -0.5), jnp.bfloat16)
                lsel = streamindex_topk(
                    q_idx_rot.astype(jnp.bfloat16), w_idx, ckv, eff_seq_len_s, pgi, cu_q_lens,
                    jnp.array([0, 0, s_max], jnp.int32),
                    k=k_top, compression_ratio=c_rat,
                    num_kv_pages_per_block=(1, 1, 1),
                    num_queries_per_block=(min(16, bq), bq, bq),
                    enable_early_exit=False, kv_layout=KVLayout.SEQ_ALONG_LANE,
                    cp_size=1, chunk_tokens=ch_t,
                )
                return jnp.where(valid_q[:, None] & (lsel >= 0), lsel, jnp.int32(-1)).astype(jnp.int32)
            return _cpu_fp8_topk_from_sal(
                jnp, lax, q_idx_rot, ckv, pos_q, seq_id_q, valid_q, kv_lens,
                s_max=s_max, p_max=p_max, pb=pb, c_rat=c_rat, k_top=k_top, di=di,
            )

        return lax.cond(
            jnp.any(valid_q),
            _run_topk,
            lambda _: jnp.full((t_loc, int(k_top)), jnp.int32(-1), jnp.int32),
            None,
        )

    return lax.cond(early_exit, _fast_path, _common_path, None)


def _build_local_page_schedule(
    jnp: Any, sel_q: Any, pos_q: Any, seq_q: Any, val_q: Any, page_table: Any, kv_lens: Any, *,
    rank_i32: Any, blocks_per_rank: int, pt: int, pb: int, c_rat: int, p_max: int, bq: int, align_hit_128: bool,
) -> Tuple[Any, Any, Any]:
    s_max = int(page_table.shape[0])
    t_pad_q = int(pos_q.shape[0])
    n_qb, n_pages_flat = t_pad_q // int(bq), s_max * int(p_max)
    rank_start = rank_i32.astype(jnp.int32) * jnp.int32(blocks_per_rank)
    rank_end = rank_start + jnp.int32(blocks_per_rank)
    pt_flat = page_table.reshape(-1).astype(jnp.int32)
    s_of_pg = jnp.repeat(jnp.arange(s_max, dtype=jnp.int32), int(p_max))
    ord_of_pg = jnp.tile(jnp.arange(int(p_max), dtype=jnp.int32), s_max)
    n_live_pg = (kv_lens.astype(jnp.int32) + jnp.int32(pt - 1)) // jnp.int32(pt)
    is_local = (pt_flat >= rank_start) & (pt_flat < rank_end) & (ord_of_pg < n_live_pg[s_of_pg])
    loc_pg_all = jnp.where(is_local, pt_flat - rank_start, jnp.int32(0))

    sel_qb = sel_q.reshape(n_qb, int(bq), int(sel_q.shape[-1]))
    pos_qb = pos_q.reshape(n_qb, int(bq))
    seq_qb = seq_q.reshape(n_qb, int(bq))
    val_qb = val_q.reshape(n_qb, int(bq))

    sel_pg = sel_qb // jnp.int32(pb)
    sel_ok = val_qb[:, :, None] & (sel_qb >= jnp.int32(0)) & (sel_pg < jnp.int32(p_max))
    flat_sel = jnp.where(sel_ok, seq_qb[:, :, None] * jnp.int32(p_max) + sel_pg, jnp.int32(n_pages_flat))
    pg_hit = jnp.zeros((n_qb, n_pages_flat + 1), jnp.bool_).at[
        jnp.arange(n_qb, dtype=jnp.int32)[:, None, None], flat_sel
    ].set(True, mode="drop")[:, :n_pages_flat]

    tail_pg = (((pos_qb + jnp.int32(1)) // jnp.int32(c_rat)) * jnp.int32(c_rat)) // jnp.int32(pt)
    pos_pg = pos_qb // jnp.int32(pt)
    s_ar = jnp.arange(s_max, dtype=jnp.int32)[None, :, None]
    in_s = val_qb[:, None, :] & (seq_qb[:, None, :] == s_ar)
    has_s = jnp.any(in_s, axis=2)
    min_t = jnp.min(jnp.where(in_s, tail_pg[:, None, :], jnp.int32(p_max)), axis=2)
    max_p = jnp.max(jnp.where(in_s, pos_pg[:, None, :], jnp.int32(-1)), axis=2)
    p_ar = jnp.arange(int(p_max), dtype=jnp.int32)[None, None, :]
    tail_hit = (has_s[:, :, None] & (p_ar >= min_t[:, :, None]) & (p_ar <= max_p[:, :, None])).reshape(n_qb, n_pages_flat)

    hit_local = (pg_hit | tail_hit) & is_local[None, :]
    hit_counts = jnp.sum(hit_local.astype(jnp.int32), axis=1)
    max_hit_al = _align_to(n_pages_flat, 128) if align_hit_128 else n_pages_flat
    idx = jnp.cumsum(hit_local.astype(jnp.int32), axis=1) - jnp.int32(1)
    dst = jnp.where(hit_local, idx, jnp.int32(max_hit_al))
    q_idx_ar = jnp.arange(n_qb, dtype=jnp.int32)[:, None]
    hit_flat = jnp.zeros((n_qb, max_hit_al + 1), jnp.int32).at[q_idx_ar, dst].set(
        jnp.arange(n_pages_flat, dtype=jnp.int32)[None, :], mode="drop"
    )[:, :max_hit_al]
    hit_loc = jnp.zeros((n_qb, max_hit_al + 1), jnp.int32).at[q_idx_ar, dst].set(
        loc_pg_all[None, :], mode="drop"
    )[:, :max_hit_al]
    return hit_flat, hit_loc, hit_counts


def _paged_sparse_attn_pallas(
    jax: Any, jnp: Any, lax: Any, cfg: QsaPagedAttnConfig,
    q_cur: Any, sel_cur: Any, pos_cur: Any, seq_cur: Any, val_cur: Any,
    qk_p: Any, qv_p: Any, page_table: Any, kv_lens: Any,
    rank_i32: Any, kv_h0: Any, *,
    blocks_per_rank: int, kvh_loc: int, rep_loc: int, interpret: bool,
) -> Tuple[Any, Any]:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    t_loc, ht_loc, d = (int(x) for x in q_cur.shape)
    kvh = int(cfg.num_key_value_heads)
    pt, c_rat, p_max, k_top = int(cfg.page_tokens), int(cfg.indexer_compress_ratio), int(page_table.shape[1]), int(cfg.indexer_block_topk)
    pb, sm_scale = pt // c_rat, float(cfg.sm_scale)
    bq = 128
    t_pad_q = _align_to(t_loc, bq)
    q_pad = t_pad_q - t_loc
    q_in = _pad_leading(jnp, q_cur.astype(jnp.bfloat16), q_pad)
    q_gqa = q_in.reshape(t_pad_q, kvh_loc, rep_loc, d).transpose(1, 2, 0, 3)
    pos_pad = _pad_leading(jnp, pos_cur.astype(jnp.int32), q_pad)
    seq_pad = _pad_leading(jnp, seq_cur.astype(jnp.int32), q_pad)
    val_pad = _pad_leading(jnp, val_cur.astype(jnp.bool_), q_pad, False)
    sel_pad_q = _pad_leading(jnp, sel_cur.astype(jnp.int32), q_pad, -1)
    k_top_al = _align_to(k_top, 128)
    sel_pad = jnp.pad(sel_pad_q, ((0, 0), (0, k_top_al - k_top)), constant_values=jnp.int32(-1)) if k_top_al != k_top else sel_pad_q
    qm_all = jnp.stack([lax.broadcast_in_dim(v.astype(jnp.int32), (t_pad_q, 128), (0,)) for v in (pos_pad, seq_pad, val_pad)], axis=0)

    hit_flat, hit_loc, hit_counts = _build_local_page_schedule(
        jnp, sel_pad_q, pos_pad, seq_pad, val_pad, page_table, kv_lens,
        rank_i32=rank_i32, blocks_per_rank=blocks_per_rank, pt=pt, pb=pb, c_rat=c_rat, p_max=p_max,
        bq=bq, align_hit_128=True,
    )
    n_qb, max_hit_al = t_pad_q // bq, int(hit_flat.shape[1])
    n_hit_chunks = max_hit_al // 128
    hit_flat_3d = hit_flat.reshape(n_qb, n_hit_chunks, 128)
    hit_loc_3d = hit_loc.reshape(n_qb, n_hit_chunks, 128)
    qk_flat = qk_p.reshape(int(blocks_per_rank), pt * kvh, d)
    qv_flat = qv_p.reshape(int(blocks_per_rank), pt * kvh, d)
    shift_c = (c_rat - 1).bit_length()
    dyn_kv_head = (kvh_loc < kvh)
    rep_pt = pt // 128

    def _kernel(
        hit_cnt_ref, kv_lens_ref, kv_h0_ref,
        q_ref, sel_ref, qm_ref, hit_flat_ref, hit_loc_ref, qk_hbm_ref, qv_hbm_ref,
        out_o_ref, out_lse_ref,
        k_x2_ref, v_x2_ref, o_acc_ref, m_acc_ref, l_acc_ref, hit_flat_smem, hit_loc_smem, sems,
    ) -> None:
        qi = pl.program_id(0)
        n_steps = hit_cnt_ref[qi]
        h0 = kv_h0_ref[0]
        f32, bf16 = jnp.float32, jnp.bfloat16
        o_acc_ref[...] = jnp.zeros((kvh_loc, rep_loc, bq, d), f32)
        m_acc_ref[...] = jnp.full((kvh_loc, rep_loc, bq, 128), f32(-1e30), f32)
        l_acc_ref[...] = jnp.zeros((kvh_loc, rep_loc, bq, 128), f32)

        qp = qm_ref[0] if rep_pt == 1 else jnp.tile(qm_ref[0], (1, rep_pt))
        qs = qm_ref[1] if rep_pt == 1 else jnp.tile(qm_ref[1], (1, rep_pt))
        qv = (qm_ref[2] if rep_pt == 1 else jnp.tile(qm_ref[2], (1, rep_pt))) != 0
        tail_p = ((qp + jnp.int32(1)) // jnp.int32(c_rat)) * jnp.int32(c_rat)
        sel_qb = sel_ref[...]
        q_vmem = q_ref[...]
        lane_iota = lax.broadcasted_iota(jnp.int32, (bq, pt), 1)
        lane_blk = lax.shift_right_arithmetic(lane_iota, jnp.int32(shift_c))
        pt_iota = lax.broadcasted_iota(jnp.int32, (pt, d), 0)

        @pl.when(n_steps > 0)
        def _attend_pages() -> None:
            cp_hf0 = pltpu.make_async_copy(hit_flat_ref.at[qi, 0], hit_flat_smem.at[0], sems.at[2, 0])
            cp_hl0 = pltpu.make_async_copy(hit_loc_ref.at[qi, 0], hit_loc_smem.at[0], sems.at[3, 0])
            cp_hf0.start()
            cp_hl0.start()
            cp_hf0.wait()
            cp_hl0.wait()

            loc0 = hit_loc_smem[0, 0]
            pltpu.make_async_copy(qk_hbm_ref.at[loc0], k_x2_ref.at[0], sems.at[0, 0]).start()
            pltpu.make_async_copy(qv_hbm_ref.at[loc0], v_x2_ref.at[0], sems.at[1, 0]).start()

            def _step(step: Any, _: Any) -> None:
                slot = lax.rem(step, 2)
                next_slot = 1 - slot
                next_step = step + 1
                chunk = lax.shift_right_arithmetic(step, jnp.int32(7))
                off = step & jnp.int32(127)
                c_slot = lax.rem(chunk, 2)
                next_chunk = chunk + jnp.int32(1)
                next_c_slot = 1 - c_slot

                @pl.when((off == jnp.int32(0)) & ((next_chunk * jnp.int32(128)) < n_steps))
                def _prefetch_sched_chunk() -> None:
                    pltpu.make_async_copy(
                        hit_flat_ref.at[qi, next_chunk], hit_flat_smem.at[next_c_slot], sems.at[2, next_c_slot],
                    ).start()
                    pltpu.make_async_copy(
                        hit_loc_ref.at[qi, next_chunk], hit_loc_smem.at[next_c_slot], sems.at[3, next_c_slot],
                    ).start()

                @pl.when(next_step < n_steps)
                def _prefetch() -> None:
                    n_chunk = lax.shift_right_arithmetic(next_step, jnp.int32(7))
                    n_off = next_step & jnp.int32(127)
                    n_c_slot = lax.rem(n_chunk, 2)

                    @pl.when(n_off == jnp.int32(0))
                    def _wait_sched_chunk() -> None:
                        pltpu.make_async_copy(
                            hit_flat_smem.at[n_c_slot], hit_flat_smem.at[n_c_slot], sems.at[2, n_c_slot],
                        ).wait()
                        pltpu.make_async_copy(
                            hit_loc_smem.at[n_c_slot], hit_loc_smem.at[n_c_slot], sems.at[3, n_c_slot],
                        ).wait()

                    loc_n = hit_loc_smem[n_c_slot, n_off]
                    pltpu.make_async_copy(qk_hbm_ref.at[loc_n], k_x2_ref.at[next_slot], sems.at[0, next_slot]).start()
                    pltpu.make_async_copy(qv_hbm_ref.at[loc_n], v_x2_ref.at[next_slot], sems.at[1, next_slot]).start()

                pltpu.make_async_copy(k_x2_ref.at[slot], k_x2_ref.at[slot], sems.at[0, slot]).wait()
                pltpu.make_async_copy(v_x2_ref.at[slot], v_x2_ref.at[slot], sems.at[1, slot]).wait()

                flat_pg = hit_flat_smem[c_slot, off]
                s_pg = flat_pg // jnp.int32(p_max)
                ord_pg = flat_pg - s_pg * jnp.int32(p_max)
                kv_len_pg = kv_lens_ref[s_pg]
                kp = ord_pg * jnp.int32(pt) + lane_iota
                kv = kp < kv_len_pg
                k_blk_base = ord_pg * jnp.int32(pb)
                blk_hit_pt = jnp.zeros((bq, pt), jnp.bool_)
                for b in range(pb):
                    hb = jnp.broadcast_to(jnp.any(sel_qb == (k_blk_base + jnp.int32(b)), axis=1, keepdims=True), (bq, pt))
                    blk_hit_pt = blk_hit_pt | (hb & (lane_blk == jnp.int32(b)))
                m_ok = qv & kv & (qs == s_pg) & (kp <= qp) & (blk_hit_pt | (kp >= tail_p))
                row_has = jnp.any(m_ok, axis=1, keepdims=True)
                kv_mask_2d = (ord_pg * jnp.int32(pt) + pt_iota) < kv_len_pg

                k_all_h = k_x2_ref.at[slot][...].astype(bf16).reshape(pt, kvh, d)
                v_all_h = v_x2_ref.at[slot][...].astype(bf16).reshape(pt, kvh, d)
                for kh in range(kvh_loc):
                    if kvh == 1:
                        k_h = k_all_h[:, 0, :]
                        v_h = v_all_h[:, 0, :]
                    elif dyn_kv_head:
                        k_h = k_all_h[:, 0, :]
                        v_h = v_all_h[:, 0, :]
                        for hs in range(1, kvh):
                            pick_h = (h0 + jnp.int32(kh)) == jnp.int32(hs)
                            k_h = jnp.where(pick_h, k_all_h[:, hs, :], k_h)
                            v_h = jnp.where(pick_h, v_all_h[:, hs, :], v_h)
                    else:
                        k_h = k_all_h[:, kh, :]
                        v_h = v_all_h[:, kh, :]
                    k_h = jnp.where(kv_mask_2d, k_h, bf16(0))
                    v_h = jnp.where(kv_mask_2d, v_h, bf16(0))
                    for g in range(rep_loc):
                        qk = lax.dot_general(q_vmem[kh, g].astype(bf16), k_h, (((1,), (1,)), ((), ())), preferred_element_type=f32) * f32(sm_scale)
                        qk = jnp.where(m_ok, qk, f32(_NEG))
                        mt = jnp.where(row_has, jnp.max(qk, axis=1, keepdims=True), f32(-1e30))
                        mp = m_acc_ref[kh, g]
                        mn = jnp.maximum(mp, jnp.broadcast_to(mt, (bq, 128)))
                        a128 = jnp.exp(mp - mn)
                        p = jnp.where(m_ok, jnp.exp(qk - jnp.broadcast_to(mn[:, :1], (bq, pt))), f32(0.0))
                        l_acc_ref[kh, g] = l_acc_ref[kh, g] * a128 + jnp.broadcast_to(jnp.sum(p, axis=1, keepdims=True), (bq, 128))
                        o_acc_ref[kh, g] = o_acc_ref[kh, g] * jnp.broadcast_to(a128[:, :1], (bq, d)) + lax.dot_general(p.astype(bf16), v_h, (((1,), (0,)), ((), ())), preferred_element_type=f32)
                        m_acc_ref[kh, g] = mn
                return None

            lax.fori_loop(0, n_steps, _step, None)

        for kh in range(kvh_loc):
            for g in range(rep_loc):
                l1 = l_acc_ref[kh, g][:, :1]
                has_l = l1 > f32(0.0)
                out_o_ref[kh, g] = jnp.where(jnp.broadcast_to(has_l, (bq, d)), o_acc_ref[kh, g] / jnp.broadcast_to(jnp.maximum(l1, f32(1e-30)), (bq, d)), f32(0.0))
                out_lse_ref[kh, g] = jnp.where(l_acc_ref[kh, g] > f32(0.0), m_acc_ref[kh, g] + jnp.log(jnp.maximum(l_acc_ref[kh, g], f32(1e-30))), f32(-1e30))

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    out_o, out_lse = pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[
                pl.BlockSpec((kvh_loc, rep_loc, bq, d), lambda qi, *_: (0, 0, qi, 0)),
                pl.BlockSpec((bq, k_top_al), lambda qi, *_: (qi, 0)),
                pl.BlockSpec((3, bq, 128), lambda qi, *_: (0, qi, 0)),
                hbm,
                hbm,
                hbm,
                hbm,
            ],
            out_specs=[
                pl.BlockSpec((kvh_loc, rep_loc, bq, d), lambda qi, *_: (0, 0, qi, 0)),
                pl.BlockSpec((kvh_loc, rep_loc, bq, 128), lambda qi, *_: (0, 0, qi, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((2, pt * kvh, d), qk_p.dtype),
                pltpu.VMEM((2, pt * kvh, d), qv_p.dtype),
                pltpu.VMEM((kvh_loc, rep_loc, bq, d), jnp.float32),
                pltpu.VMEM((kvh_loc, rep_loc, bq, 128), jnp.float32),
                pltpu.VMEM((kvh_loc, rep_loc, bq, 128), jnp.float32),
                pltpu.SMEM((2, 128), jnp.int32),
                pltpu.SMEM((2, 128), jnp.int32),
                pltpu.SemaphoreType.DMA((4, 2)),
            ],
            grid=(n_qb,),
        ),
        out_shape=[
            jax.ShapeDtypeStruct((kvh_loc, rep_loc, t_pad_q, d), jnp.float32),
            jax.ShapeDtypeStruct((kvh_loc, rep_loc, t_pad_q, 128), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",), disable_bounds_checks=True),
        interpret=interpret,
        name="qsa_paged_sparse_attn",
    )(hit_counts, kv_lens.astype(jnp.int32), jnp.array([kv_h0], jnp.int32), q_gqa, sel_pad, qm_all, hit_flat_3d, hit_loc_3d, qk_flat, qv_flat)
    o_t = out_o[:, :, :t_loc, :].transpose(2, 0, 1, 3).reshape(t_loc, ht_loc, d)
    lse_t = out_lse[:, :, :t_loc, 0].transpose(2, 0, 1).reshape(t_loc, ht_loc)
    return o_t, lse_t


def _paged_sparse_attn_jax(
    jnp: Any, lax: Any, cfg: QsaPagedAttnConfig,
    q_cur: Any, sel_cur: Any, pos_cur: Any, seq_cur: Any, val_cur: Any,
    qk_p: Any, qv_p: Any, page_table: Any, kv_lens: Any,
    rank_i32: Any, kv_h0: Any, *,
    blocks_per_rank: int, kvh_loc: int, rep_loc: int,
) -> Tuple[Any, Any]:
    t_loc, ht_loc, d = (int(x) for x in q_cur.shape)
    pt, c_rat, p_max = int(cfg.page_tokens), int(cfg.indexer_compress_ratio), int(page_table.shape[1])
    pb, sm_scale = pt // c_rat, float(cfg.sm_scale)
    bq = min(128, t_loc)
    t_pad_q = _align_to(t_loc, bq)
    q_pad = t_pad_q - t_loc
    n_qb = t_pad_q // bq
    pos_pad = _pad_leading(jnp, pos_cur.astype(jnp.int32), q_pad)
    seq_pad = _pad_leading(jnp, seq_cur.astype(jnp.int32), q_pad)
    val_pad = _pad_leading(jnp, val_cur.astype(jnp.bool_), q_pad, False)
    sel_pad = _pad_leading(jnp, sel_cur.astype(jnp.int32), q_pad, -1)
    q_pad_arr = _pad_leading(jnp, q_cur.astype(jnp.bfloat16), q_pad)
    hit_flat, hit_loc, hit_counts = _build_local_page_schedule(
        jnp, sel_pad, pos_pad, seq_pad, val_pad, page_table, kv_lens,
        rank_i32=rank_i32, blocks_per_rank=blocks_per_rank, pt=pt, pb=pb, c_rat=c_rat, p_max=p_max,
        bq=bq, align_hit_128=False,
    )
    q_blk = q_pad_arr.reshape(n_qb, bq, kvh_loc, rep_loc, d)
    sel_blk = sel_pad.reshape(n_qb, bq, int(sel_cur.shape[-1]))
    pos_blk = pos_pad.reshape(n_qb, bq)
    seq_blk = seq_pad.reshape(n_qb, bq)
    val_blk = val_pad.reshape(n_qb, bq)
    ar_pt = jnp.arange(pt, dtype=jnp.int32)[None, :]
    ar_pb = jnp.arange(pb, dtype=jnp.int32)[None, None, :]
    f32, bf16 = jnp.float32, jnp.bfloat16

    def _scan_qb(_c: Any, xs: Tuple[Any, ...]) -> Tuple[Any, Tuple[Any, Any]]:
        qt, selt, pqt, sqt, vqt, h_flat, h_loc, h_cnt = xs
        tail_p = ((pqt + jnp.int32(1)) // jnp.int32(c_rat)) * jnp.int32(c_rat)
        init_o = jnp.zeros((bq, kvh_loc, rep_loc, d), f32)
        init_m = jnp.full((bq, kvh_loc, rep_loc), f32(-1e30), f32)
        init_l = jnp.zeros((bq, kvh_loc, rep_loc), f32)

        def _step(st: Any, carry: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
            oa, ma, la = carry
            fpg, lpg = h_flat[st], h_loc[st]
            s_pg = fpg // jnp.int32(p_max)
            ord_pg = fpg - s_pg * jnp.int32(p_max)
            kv_len_pg = kv_lens.astype(jnp.int32)[s_pg]
            kp = ord_pg * jnp.int32(pt) + ar_pt
            kv_1d = kp[0] < kv_len_pg
            k_pg = lax.dynamic_slice(qk_p[lpg], (0, kv_h0, 0), (pt, kvh_loc, d)).astype(bf16)
            v_pg = lax.dynamic_slice(qv_p[lpg], (0, kv_h0, 0), (pt, kvh_loc, d)).astype(bf16)
            k_pg = jnp.where(kv_1d[:, None, None], k_pg, bf16(0))
            v_pg = jnp.where(kv_1d[:, None, None], v_pg, bf16(0))
            k_blks = ord_pg * jnp.int32(pb) + ar_pb
            blk_hit_pb = jnp.any(selt[:, :, None] == k_blks, axis=1)
            blk_hit_pt = jnp.repeat(blk_hit_pb, c_rat, axis=1)
            m_ok = vqt[:, None] & kv_1d[None, :] & (sqt[:, None] == s_pg) & (kp <= pqt[:, None]) & (blk_hit_pt | (kp >= tail_p[:, None]))
            row_has = jnp.any(m_ok, axis=1)
            logits = lax.dot_general(qt, k_pg, (((3,), (2,)), ((1,), (1,))), preferred_element_type=f32).transpose(1, 0, 2, 3) * f32(sm_scale)
            logits = jnp.where(m_ok[:, None, None, :], logits, f32(_NEG))
            mt = jnp.where(row_has[:, None, None], jnp.max(logits, axis=-1), f32(-1e30))
            mn = jnp.maximum(ma, mt)
            alpha = jnp.exp(ma - mn)
            p = jnp.where(m_ok[:, None, None, :], jnp.exp(logits - mn[..., None]), f32(0.0))
            pv = lax.dot_general(p.astype(bf16), v_pg, (((3,), (0,)), ((1,), (1,))), preferred_element_type=f32).transpose(1, 0, 2, 3)
            return oa * alpha[..., None] + pv, mn, la * alpha + jnp.sum(p, axis=-1)

        o_end, m_end, l_end = lax.fori_loop(0, h_cnt, _step, (init_o, init_m, init_l))
        has_l = l_end > f32(0.0)
        o_norm = jnp.where(has_l[..., None], o_end / jnp.maximum(l_end[..., None], f32(1e-30)), f32(0.0)).reshape(bq, ht_loc, d)
        lse_norm = jnp.where(has_l, m_end + jnp.log(jnp.maximum(l_end, f32(1e-30))), f32(-1e30)).reshape(bq, ht_loc)
        return None, (o_norm, lse_norm)

    _, (o_all, lse_all) = lax.scan(_scan_qb, None, (q_blk, sel_blk, pos_blk, seq_blk, val_blk, hit_flat, hit_loc, hit_counts))
    return o_all.reshape(t_pad_q, ht_loc, d)[:t_loc], lse_all.reshape(t_pad_q, ht_loc)[:t_loc]


def _merge_attn_states(jnp: Any, acc_o: Any, acc_lse: Any, new_o: Any, new_lse: Any) -> Tuple[Any, Any]:
    la, ln = acc_lse.astype(jnp.float32), new_lse.astype(jnp.float32)
    ml = jnp.maximum(la, ln)
    ms = jnp.where(jnp.isinf(ml) | (ml < jnp.float32(-1e20)), jnp.float32(0.0), ml)
    ea = jnp.where(la > jnp.float32(-1e20), jnp.exp(la - ms), jnp.float32(0.0))
    en = jnp.where(ln > jnp.float32(-1e20), jnp.exp(ln - ms), jnp.float32(0.0))
    dr = ea + en
    dn = jnp.where(dr == jnp.float32(0.0), jnp.float32(1.0), dr)
    out_o = (acc_o.astype(jnp.float32) * ea[..., None] + new_o.astype(jnp.float32) * en[..., None]) / dn[..., None]
    out_lse = jnp.where(dr == jnp.float32(0.0), -jnp.inf, ms + jnp.log(dn))
    return out_o, out_lse


def _resolve_p_cands(cfg: QsaPagedAttnConfig, p_max: int, pb: int) -> List[int]:
    raw_env = os.environ.get("RTP_TPU_QSA_P_BUCKETS", "").strip()
    if cfg.p_buckets is not None:
        raw: Tuple[int, ...] = tuple(int(b) for b in cfg.p_buckets)
    elif raw_env:
        if raw_env.lower() in ("0", "off", "none", "false"):
            raw = ()
        else:
            raw = tuple(int(tok.strip()) for tok in raw_env.split(",") if tok.strip())
    elif p_max >= 512:
        raw = (64, 256, 1024)
    elif p_max >= 256:
        raw = (32, 128)
    else:
        raw = ()
    return [b for b in raw if 0 < b < p_max and (b * pb) % _SAL_PAGE == 0]


def qsa_paged_attn_forward(
    jax: Any, jnp: Any, lax: Any, cfg: QsaPagedAttnConfig,
    q_rot: Any, q_idx_rot: Any, qk_p: Any, qv_p: Any, qi_p_fp8: Any, qi_p_scale: Any,
    page_table: Any, pos_q: Any, seq_id_q: Any, valid_q: Any, kv_lens: Any, tr_i32: Any,
    *,
    ring_axis: Optional[str], ring_size: int, rank_i32: Any, blocks_per_rank: int,
) -> Any:
    """Zero-hist_t_pad QSA sparse attention: caller-gated streamindex_topk + Ring-Q Paged Block-Sparse Flash Pallas."""
    del tr_i32
    ht, kvh, d = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim)
    pt = int(cfg.page_tokens)
    t_loc, ht_loc = int(q_rot.shape[0]), int(q_rot.shape[1])
    r_size = max(1, int(ring_size))
    r_axis = ring_axis if (ring_axis is not None and r_size > 1) else None
    rk = jnp.asarray(rank_i32, jnp.int32) if r_axis is not None else jnp.int32(0)

    rep = ht // kvh
    if r_axis == "tp":
        if ht_loc >= rep and ht_loc % rep == 0:
            kvh_loc, rep_loc = ht_loc // rep, rep
            kv_h0_fn = lambda orig_rk: orig_rk * jnp.int32(kvh_loc)
        elif rep % ht_loc == 0:
            kvh_loc, rep_loc = 1, ht_loc
            kv_h0_fn = lambda orig_rk: (orig_rk * jnp.int32(ht_loc)) // jnp.int32(rep)
        else:
            raise ValueError(f"Incompatible TP GQA heads: ht_loc={ht_loc}, rep={rep}")
    else:
        if ht_loc != ht:
            raise ValueError(f"Expected ht_loc={ht} for ring_axis={r_axis!r}, got {ht_loc}")
        kvh_loc, rep_loc = kvh, rep
        kv_h0_fn = lambda _orig_rk: jnp.int32(0)

    is_tpu = str(jax.default_backend()) == "tpu"
    use_pallas = (d % 128) == 0 and (pt % 128) == 0 and ((pt * kvh) % 8) == 0 and (int(cfg.indexer_compress_ratio) & (int(cfg.indexer_compress_ratio) - 1)) == 0
    s_max, p_max = int(page_table.shape[0]), int(page_table.shape[1])
    pb = pt // int(cfg.indexer_compress_ratio)
    pos_i32, seq_i32, val_b = pos_q.astype(jnp.int32), seq_id_q.astype(jnp.int32), valid_q.astype(jnp.bool_)
    init_o = jnp.zeros((t_loc, ht_loc, d), jnp.float32)
    init_lse = jnp.full((t_loc, ht_loc), -jnp.inf, jnp.float32)

    def _attend_local(
        q_c: Any, s_c: Any, p_c: Any, sq_c: Any, v_c: Any, o_rk: Any,
        pt_arg: Any, kvl_arg: Any, k_arg: Any, v_arg: Any, bpr_arg: int, rk_arg: Any,
    ) -> Tuple[Any, Any]:
        kv_h0 = kv_h0_fn(o_rk)
        if use_pallas:
            return _paged_sparse_attn_pallas(
                jax, jnp, lax, cfg, q_c, s_c, p_c, sq_c, v_c, k_arg, v_arg, pt_arg, kvl_arg,
                rk_arg, kv_h0, blocks_per_rank=bpr_arg, kvh_loc=kvh_loc, rep_loc=rep_loc,
                interpret=(not is_tpu),
            )
        return _paged_sparse_attn_jax(
            jnp, lax, cfg, q_c, s_c, p_c, sq_c, v_c, k_arg, v_arg, pt_arg, kvl_arg,
            rk_arg, kv_h0, blocks_per_rank=bpr_arg, kvh_loc=kvh_loc, rep_loc=rep_loc,
        )

    def _run_bucket(s_eff: int, p_eff: int) -> Any:
        pt_sub, kvl_sub = page_table[:s_eff, :p_eff], kv_lens[:s_eff]
        sel = _select_topk_blocks(
            jax, jnp, lax, cfg, q_idx_rot, qi_p_fp8, qi_p_scale, pt_sub,
            pos_i32, seq_i32, val_b, kvl_sub,
            ring_axis=r_axis, ring_size=r_size, rank_i32=rk, blocks_per_rank=blocks_per_rank,
        )
        if r_axis is None:
            ao, _ = _attend_local(q_rot.astype(jnp.bfloat16), sel, pos_i32, seq_i32, val_b, rk, pt_sub, kvl_sub, qk_p, qv_p, blocks_per_rank, rk)
            return jnp.where(val_b[:, None, None], ao, jnp.float32(0.0)).astype(jnp.float32)

        n_sub = s_eff * p_eff
        n_live_sub = (kvl_sub.astype(jnp.int32) + jnp.int32(pt - 1)) // jnp.int32(pt)
        rank_start = rk * jnp.int32(blocks_per_rank)
        rank_end = rank_start + jnp.int32(blocks_per_rank)
        if n_sub <= 64:
            pt_1d = pt_sub.reshape(-1).astype(jnp.int32)
            live_1d = jnp.tile(jnp.arange(p_eff, dtype=jnp.int32), s_eff) < jnp.repeat(n_live_sub, p_eff)
            valid_pg = live_1d & (pt_1d >= jnp.int32(0)) & (pt_1d < jnp.int32(r_size * int(blocks_per_rank)))
            is_mine = valid_pg & (pt_1d >= rank_start) & (pt_1d < rank_end)
            loc_slot = jnp.where(is_mine, pt_1d - rank_start, jnp.int32(0))
            k_sub = lax.psum(jnp.where(is_mine[:, None, None, None], qk_p[loc_slot], jnp.zeros((), qk_p.dtype)), r_axis)
            v_sub = lax.psum(jnp.where(is_mine[:, None, None, None], qv_p[loc_slot], jnp.zeros((), qv_p.dtype)), r_axis)
            pt_map = jnp.where(valid_pg, jnp.arange(n_sub, dtype=jnp.int32), jnp.int32(-1)).reshape(s_eff, p_eff)
            ao, _ = lax.cond(
                jnp.any(val_b),
                lambda _: _attend_local(q_rot.astype(jnp.bfloat16), sel, pos_i32, seq_i32, val_b, rk, pt_map, kvl_sub, k_sub, v_sub, n_sub, jnp.int32(0)),
                lambda _: (init_o, init_lse),
                None,
            )
            return jnp.where(val_b[:, None, None], ao, jnp.float32(0.0)).astype(jnp.float32)

        p_ar = jnp.arange(p_eff, dtype=jnp.int32)[None, :]
        live_pg_per_seq = jnp.any((pt_sub >= rank_start) & (pt_sub < rank_end) & (p_ar < n_live_sub[:, None]), axis=1)
        perm = [(i, (i + 1) % r_size) for i in range(r_size)]

        def _ring_step(_step: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
            qc, sc, pc, sqc, vc, ork, oa, la = carry
            active = jnp.any(vc & live_pg_per_seq[jnp.clip(sqc, 0, max(1, s_eff) - 1)])

            def _do_local(_: Any) -> Tuple[Any, Any]:
                so, sl = _attend_local(qc, sc, pc, sqc, vc, ork, pt_sub, kvl_sub, qk_p, qv_p, blocks_per_rank, rk)
                return _merge_attn_states(jnp, oa, la, so, sl)

            no, nl = lax.cond(active, _do_local, lambda _: (oa, la), None)
            return lax.ppermute((qc, sc, pc, sqc, vc, ork, no, nl), r_axis, perm)

        init_carry = (q_rot.astype(jnp.bfloat16), sel, pos_i32, seq_i32, val_b, rk, init_o, init_lse)
        end_carry = lax.fori_loop(0, r_size, _ring_step, init_carry)
        return jnp.where(val_b[:, None, None], end_carry[6], jnp.float32(0.0)).astype(jnp.float32)

    p_cands = _resolve_p_cands(cfg, p_max, pb)
    p_buckets = tuple(sorted(set(p_cands + [p_max])))
    s_buckets = (1, s_max) if s_max > 1 else (s_max,)
    pairs = [(se, pe) for se in s_buckets for pe in p_buckets if (se * pe * pb) % _SAL_PAGE == 0]
    if (s_max, p_max) not in pairs:
        pairs.append((s_max, p_max))
    if len(pairs) == 1:
        return _run_bucket(pairs[0][0], pairs[0][1])

    kvl_i32 = kv_lens.astype(jnp.int32)
    max_live_pg = jnp.max((kvl_i32 + jnp.int32(pt - 1)) // jnp.int32(pt))
    s_live = jnp.max(jnp.where(kvl_i32 > jnp.int32(0), jnp.arange(s_max, dtype=jnp.int32) + jnp.int32(1), jnp.int32(1))) if s_max > 1 else jnp.int32(1)
    b_idx = jnp.int32(len(pairs) - 1)
    for idx in range(len(pairs) - 2, -1, -1):
        se, pe = pairs[idx]
        b_idx = jnp.where((s_live <= jnp.int32(se)) & (max_live_pg <= jnp.int32(pe)), jnp.int32(idx), b_idx)
    return lax.switch(b_idx, [lambda _, se=se, pe=pe: _run_bucket(se, pe) for se, pe in pairs], None)


__all__ = [
    "QsaPagedAttnConfig",
    "pack_page_table_to_sal",
    "qsa_paged_attn_forward",
    "quantize_indexer_blocks_fp8",
]
