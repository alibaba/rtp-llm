"""Fused Triton kernels for DSV4 FP8 decode metadata preparation."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["bs"])
def _fused_prepare_meta_kernel(
    sp_in,
    sp_out,
    c4_p,
    c128_p,
    cpt4_p,
    cpt128_p,
    s_swa_p,
    s_c4_p,
    s_c128_p,
    tw_p,
    sab_p,
    st4_p,
    st128_p,
    pi_p,
    pil_p,
    dss_p,
    tb_p,
    stw_p,
    ct4_p,
    ct128_p,
    bs,
    QL: tl.constexpr,
    W: tl.constexpr,
    IK: tl.constexpr,
    HW: tl.constexpr,
    S4: tl.constexpr,
    S128: tl.constexpr,
    BW: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
    H4: tl.constexpr,
    H128: tl.constexpr,
    HPI: tl.constexpr,
    HPL: tl.constexpr,
    HDS: tl.constexpr,
    HTB: tl.constexpr,
    HST: tl.constexpr,
    HC4: tl.constexpr,
    HC128: tl.constexpr,
    P16: tl.constexpr,
):
    r, q = tl.program_id(0), tl.program_id(1)
    if r >= bs:
        return
    sp = tl.load(sp_in + r)
    ap = sp + q
    ap1, ring, rq = ap + 1, ap % W, r * QL + q
    if HPI:
        tl.store(pi_p + rq, ap)
    if HPL:
        tl.store(pil_p + rq, ap.to(tl.int64))
        if P16 and (r == bs - 1) and (q == QL - 1):
            ta, k16 = bs * QL, tl.arange(0, 16)
            tl.store(pil_p + ta + k16, 0, mask=(ta + k16) < 16)
    if q == 0:
        tl.store(sp_out + r, sp)
        if HDS:
            tl.store(dss_p + r, sp.to(tl.int64))
        if HST:
            tl.store(stw_p + r, tl.minimum(tl.maximum(sp + QL, 0), W))
        if H4:
            l4 = (sp + QL) // 4
            tl.store(c4_p + r, l4)
            if HC4:
                tl.store(ct4_p + r, tl.minimum(l4, IK))
        if H128:
            l128 = (sp + QL) // 128
            tl.store(c128_p + r, l128)
            if HC128:
                tl.store(ct128_p + r, tl.minimum(l128, HW))
    tl.store(s_swa_p + rq, r * W + ring)
    k = tl.arange(0, BW)
    mw, ki, bw = k < W, k.to(tl.int32), rq * W
    wi = tl.where(ap >= (W - 1), (ring + 1 + ki) % W, tl.where(ki <= ap, ki, -1)).to(
        tl.int32
    )
    cand = tl.maximum(ap - W + 1, 0) + ki
    tl.store(tw_p + bw + k, wi, mask=mw)
    tl.store(sab_p + bw + k, tl.where(cand <= ap, cand, -1).to(tl.int32), mask=mw)
    if H4 or HTB:
        k2 = tl.arange(0, BK)
        mk, neg = k2 < IK, tl.full((BK,), -1, tl.int32)
    if HTB:
        tl.store(tb_p + rq * IK + k2, neg, mask=mk)
    if H4:
        cl4 = ap1 // 4
        tl.store(s_c4_p + rq, tl.where((ap1 % 4) == 0, r * S4 + cl4 - 1, -1))
        tl.store(cpt4_p + rq, cl4)
        b4 = rq * (W + IK)
        tl.store(st4_p + b4 + k, wi, mask=mw)
        tl.store(st4_p + b4 + W + k2, neg, mask=mk)
    if H128:
        cl128 = ap1 // 128
        tl.store(s_c128_p + rq, tl.where((ap1 % 128) == 0, r * S128 + cl128 - 1, -1))
        tl.store(cpt128_p + rq, cl128)
        b128 = rq * (W + HW)
        tl.store(st128_p + b128 + k, wi, mask=mw)
        if HW > 0:
            h2 = tl.arange(0, BH)
            tl.store(
                st128_p + b128 + W + h2,
                tl.where(h2.to(tl.int32) < cl128, h2.to(tl.int32), -1).to(tl.int32),
                mask=h2 < HW,
            )


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


def fused_update_decode_meta_pure(
    meta: Any,
    start_pos: torch.Tensor,
    max_seq_len: int,
    *,
    update_extra_fields: bool = False,
    update_topk_lengths: bool = False,
) -> None:
    del max_seq_len
    assert start_pos.is_cuda, f"CUDA required, got {start_pos.device}"
    for r in meta.slot_mapping_compressed:
        assert r in (4, 128), f"unsupported compress ratio={r}"
    bs, ql, win, tb = (
        int(start_pos.shape[0]),
        meta.q_len_per_req,
        meta.window_size,
        meta.topk_buffer_compressed,
    )
    ik = int(tb.shape[-1]) if tb is not None else 0
    h4, h128 = 4 in meta.slot_mapping_compressed, 128 in meta.topk_total_by_ratio
    hw = meta.topk_total_by_ratio[128].shape[-1] - win if h128 else 0
    ex = update_extra_fields
    pi, pil = (meta.position_ids if ex else None), (
        meta.position_ids_long if ex else None
    )
    dss, tb_out = (meta.decode_seq_start_per_req if ex else None), (
        tb if ex and ik > 0 else None
    )
    p16 = meta.hca_front_position_ids_16 if ex else None
    pad16 = bool(
        pil is not None
        and p16 is not None
        and p16.data_ptr() == pil.data_ptr()
        and int(p16.numel()) >= 16
        and bs * ql < 16
    )
    stw = meta.swa_topk_length if update_topk_lengths else None
    ctm = meta.compressed_topk_length_by_ratio if update_topk_lengths else {}
    ct4 = ctm[4] if (h4 and 4 in ctm) else None
    ct128 = ctm[128] if (h128 and 128 in ctm) else None
    cl4, cl128 = (meta.compressed_lens[4] if h4 else None), (
        meta.compressed_lens[128] if h128 else None
    )
    clt4, clt128 = (meta.compressed_lens_per_token[4] if h4 else None), (
        meta.compressed_lens_per_token[128] if h128 else None
    )
    sm4, sm128 = (meta.slot_mapping_compressed[4] if h4 else None), (
        meta.slot_mapping_compressed[128] if h128 else None
    )
    tt4, tt128 = (meta.topk_total_by_ratio[4] if h4 else None), (
        meta.topk_total_by_ratio[128] if h128 else None
    )
    d4 = meta.compressed_buffer_t_dim_per_ratio[4] if h4 else 1
    d128 = meta.compressed_buffer_t_dim_per_ratio[128] if h128 else 1
    k4 = (start_pos, meta.start_pos, cl4, cl128, clt4, clt128, meta.slot_mapping_swa)
    k5 = (sm4, sm128, meta.topk_window_idxs, meta.swa_abs_idx, tt4, tt128, pi, pil)
    k6 = (dss, tb_out, stw, ct4, ct128, bs, ql, win, max(ik, 1), hw, d4, d128)
    k7 = (_next_pow2(win), _next_pow2(max(ik, 1)), _next_pow2(hw), h4, h128)
    k8 = (pi is not None, pil is not None, dss is not None, tb_out is not None)
    k9 = (stw is not None, ct4 is not None, ct128 is not None, pad16)
    _fused_prepare_meta_kernel[(bs, ql)](*k4, *k5, *k6, *k7, *k8, *k9)


@triton.jit
def _compute_paged_kv_slot(r, safe_idx, skip, bt_ptr, bt_stride, tpb, e):
    bis = tl.maximum(tl.minimum(safe_idx // tpb, bt_stride - 1), 0)
    bid = tl.load(bt_ptr + r * bt_stride + bis).to(tl.int64)
    return tl.where(skip | (bid <= 0), -1, bid * e + (safe_idx % e))


@triton.jit
def _compute_ring_state_slot(abs_pos_i64, r_i64, bt_ptr, bt_stride, tpb, e):
    bid = tl.load(bt_ptr + r_i64 * bt_stride + ((abs_pos_i64 // tpb) % bt_stride)).to(
        tl.int64
    )
    return tl.where(bid <= 0, -1, bid * e + (abs_pos_i64 % e))


@triton.jit(do_not_specialize=["bs"])
def _fused_phase2b_pool_slot_mapping_kernel(
    sp_p,
    b0,
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    bs,
    QL: tl.constexpr,
    E0: tl.constexpr,
    T0: tl.constexpr,
    S0: tl.constexpr,
    E1: tl.constexpr,
    T1: tl.constexpr,
    S1: tl.constexpr,
    E2: tl.constexpr,
    T2: tl.constexpr,
    S2: tl.constexpr,
    E3: tl.constexpr,
    T3: tl.constexpr,
    S3: tl.constexpr,
    E4: tl.constexpr,
    T4: tl.constexpr,
    S4: tl.constexpr,
    E5: tl.constexpr,
    T5: tl.constexpr,
    S5: tl.constexpr,
    E6: tl.constexpr,
    T6: tl.constexpr,
    S6: tl.constexpr,
    F0: tl.constexpr,
    F1: tl.constexpr,
    F2: tl.constexpr,
    F3: tl.constexpr,
    F4: tl.constexpr,
    F5: tl.constexpr,
    F6: tl.constexpr,
    P16: tl.constexpr,
):
    r, q = tl.program_id(0), tl.program_id(1)
    if r >= bs:
        return
    ap = tl.load(sp_p + r) + q
    ap1, oi = ap + 1, r * QL + q
    if F0:
        tl.store(s0 + oi, _compute_paged_kv_slot(r, ap, 0 != 0, b0, S0, T0, E0))
    if F1 or F2:
        c4 = ap1 // 4 - 1
        k4 = ((ap1 % 4) != 0) | (c4 < 0)
        v4 = tl.where(k4, 0, c4)
    if F1:
        tl.store(s1 + oi, _compute_paged_kv_slot(r, v4, k4, b1, S1, T1, E1))
    if F2:
        tl.store(s2 + oi, _compute_paged_kv_slot(r, v4, k4, b2, S2, T2, E2))
    if F3:
        c128 = ap1 // 128 - 1
        k128 = ((ap1 % 128) != 0) | (c128 < 0)
        tl.store(
            s3 + oi,
            _compute_paged_kv_slot(r, tl.where(k128, 0, c128), k128, b3, S3, T3, E3),
        )
    if F4 or F5 or F6:
        ap64, r64 = ap.to(tl.int64), r.to(tl.int64)
    if F4:
        tl.store(s4 + oi, _compute_ring_state_slot(ap64, r64, b4, S4, T4, E4))
    if F5:
        tl.store(s5 + oi, _compute_ring_state_slot(ap64, r64, b5, S5, T5, E5))
    if F6:
        tl.store(s6 + oi, _compute_ring_state_slot(ap64, r64, b6, S6, T6, E6))
        if P16 and (r == bs - 1) and (q == QL - 1):
            ta, k16 = bs * QL, tl.arange(0, 16)
            tl.store(s6 + ta + k16, -1, mask=(ta + k16) < 16)


def fused_phase2b_pool_slot_mapping(
    meta: Any,
    start_pos: torch.Tensor,
    bs: int,
    paged_pool_entries_per_block: Any,
    paged_pool_tokens_per_block: Any,
    *,
    update_state_slots: bool = False,
) -> None:
    assert start_pos.is_cuda, f"CUDA required, got {start_pos.device}"
    from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _kv

    ql, smap = meta.q_len_per_req, (
        meta.compressor_state_slot_mappings if update_state_slots else {}
    )
    kmap, bmap = meta.pool_write_slot_mappings, meta.pool_block_tables
    defs = (
        (_kv.SWA_KV, 1, False),
        (_kv.CSA_KV, 4, False),
        (_kv.INDEXER_KV, 4, False),
        (_kv.HCA_KV, 128, False),
        (_kv.CSA_STATE, 1, True),
        (_kv.INDEXER_STATE, 1, True),
        (_kv.HCA_STATE, 1, True),
    )
    fb_bt = (
        (bmap[_kv.SWA_KV] if _kv.SWA_KV in bmap else bmap[next(iter(bmap))])
        if bmap
        else None
    )
    fb_sl = (
        (kmap[_kv.SWA_KV] if _kv.SWA_KV in kmap else kmap[next(iter(kmap))])
        if kmap
        else (smap[next(iter(smap))] if smap else None)
    )
    flags, bts, slots, ets = [], [], [], []
    for tag, ratio, is_st in defs:
        src = smap if is_st else kmap
        act = (not is_st or update_state_slots) and tag in bmap and tag in src
        flags.append(act)
        bt = bmap[tag] if tag in bmap else fb_bt
        bts.append(bt)
        slots.append(src[tag] if tag in src else fb_sl)
        e, rt = (
            (
                int(paged_pool_entries_per_block[tag]),
                int(paged_pool_tokens_per_block[tag]),
            )
            if act
            else (1, 1)
        )
        if act and ratio > 1 and rt % ratio != 0:
            raise ValueError(f"tokens={rt} % ratio={ratio} != 0")
        ets.extend((e, rt // ratio if act else 1, bt.shape[1]))
    if not any(flags):
        return
    h16 = meta.hca_front_state_rows_16 if update_state_slots else None
    p16 = bool(
        flags[6]
        and h16 is not None
        and h16.data_ptr() == slots[6].data_ptr()
        and int(h16.numel()) >= 16
        and bs * ql < 16
    )
    _fused_phase2b_pool_slot_mapping_kernel[(bs, ql)](
        start_pos, *bts, *slots, bs, ql, *ets, *flags, p16
    )
