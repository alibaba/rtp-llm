"""Fused Triton kernels for DSV4 FP8 decode metadata preparation.

Called unconditionally from ``update_decode_metadata_in_place_fp8``.
Requires CUDA tensors — no CPU/fallback path exists.

1. ``fused_update_decode_meta_pure`` — replaces the pure-``start_pos``
   arithmetic (~60 aten ops → 1 kernel). Supports compress ratio subsets
   {4,128}, {4}, {128}, or SWA-only via ``HAS_CMP_4``/``HAS_CMP_128`` constexpr.

2. ``fused_phase2b_pool_slot_mapping`` — replaces the 4×
   ``compute_kv_pool_slot_mapping`` calls for paged pool write slots.
   Handles any subset of {SWA, CSA, INDEXER, HCA} pools via constexpr flags.

3. ``packed_pool_slots_fused`` / ``packed_swa_abs_idx_fused`` /
   ``packed_valid_requests_fused`` — the request-major ("packed") target-verify
   counterpart of the above. ``packed_metadata.update_packed_decode_metadata``
   used to rebuild its SWA metadata from ~120 eager aten kernels per replay,
   all captured inside the target-verify CUDA graph. Unlike 1/2 these helpers
   are *optional*: each returns ``False`` instead of raising when the inputs
   cannot be represented exactly, and the caller falls back to the original
   eager chain (which also keeps CPU-only unit tests working without Triton).

Correctness verified by ``test/test_fused_decode_meta_comprehensive.py``
(1342 cases: bs=1-256, q_len=1-6, seqlen=1-1M, ratio=4/128 boundary
starts, and heterogeneous per-request start_pos) and by
``dsv41/fp8/test/test_v41_packed_verify.py`` for the packed helpers.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["valid_request_count"])
def _fused_prepare_meta_kernel(
    # inputs
    start_pos_in_ptr,  # [bs] i32
    # persistent outputs (max-sized; we write [:bs] prefix only)
    start_pos_out_ptr,  # [B_max] i32
    position_ids_ptr,
    position_ids_long_ptr,
    decode_seq_start_ptr,
    topk_buffer_ptr,
    cmp_len_4_ptr,  # [B_max] i32 — None when HAS_CMP_4=False
    cmp_len_128_ptr,  # [B_max] i32 — None when HAS_CMP_128=False
    cmp_len_pt_4_ptr,  # [B_max, q_len] i32
    cmp_len_pt_128_ptr,  # [B_max, q_len] i32
    slot_swa_ptr,  # [B_max * q_len] i32
    slot_cmp_4_ptr,  # [B_max * q_len] i32
    slot_cmp_128_ptr,  # [B_max * q_len] i32
    topk_window_ptr,  # [B_max, q_len, WINDOW] i32
    swa_abs_idx_ptr,  # [B_max, q_len, WINDOW] i32
    swa_plus_csa_indexer_indices_ptr,  # [B_max, q_len, WINDOW + INDEX_TOPK] i32
    swa_plus_hca_dense_indices_ptr,  # [B_max, q_len, WINDOW + HCA_DENSE_WIDTH] i32
    # runtime sizes
    bs,
    valid_requests_ptr,
    valid_request_count,
    # constants
    VALID_COUNT_ON_DEVICE: tl.constexpr,
    Q_LEN: tl.constexpr,
    WINDOW: tl.constexpr,
    INDEX_TOPK: tl.constexpr,
    HCA_DENSE_WIDTH: tl.constexpr,
    STRIDE_CMP_4: tl.constexpr,  # = max_seq_len // 4
    STRIDE_CMP_128: tl.constexpr,  # = max_seq_len // 128
    BLOCK_W: tl.constexpr,  # >= WINDOW, power of 2
    BLOCK_K: tl.constexpr,  # >= INDEX_TOPK, power of 2
    BLOCK_HCA: tl.constexpr,  # >= HCA_DENSE_WIDTH, power of 2
    POSITION_STRIDE: tl.constexpr,
    POSITION_LONG_STRIDE: tl.constexpr,
    DECODE_START_STRIDE: tl.constexpr,
    TOPK_STRIDES: tl.constexpr,
    HAS_POSITION_LONG: tl.constexpr,
    HAS_DECODE_START: tl.constexpr,
    TOPK_BUFFER_WIDTH: tl.constexpr,
    HAS_CMP_4: tl.constexpr,  # False for SWA-only (MTP draft)
    HAS_CMP_128: tl.constexpr,  # False when no HCA layers
):
    r = tl.program_id(0)
    q = tl.program_id(1)
    if VALID_COUNT_ON_DEVICE:
        valid_request_count = tl.load(valid_request_count)
    if valid_requests_ptr is not None:
        if q == 0:
            # Clear the entire capture-capacity tail, including rows that were
            # live on an earlier replay and are dummy rows on this one.
            tl.store(valid_requests_ptr + r, (r < bs) & (r < valid_request_count))
    if r >= bs:
        return

    sp = tl.load(start_pos_in_ptr + r)  # i32
    abs_pos = sp + q  # i32 scalar
    abs_pos_p1 = abs_pos + 1  # i32 scalar
    in_ring = abs_pos % WINDOW  # i32 scalar
    out_rq = r * Q_LEN + q

    tl.store(position_ids_ptr + out_rq * POSITION_STRIDE, abs_pos)
    if HAS_POSITION_LONG:
        tl.store(
            position_ids_long_ptr + out_rq * POSITION_LONG_STRIDE, abs_pos.to(tl.int64)
        )
    if TOPK_BUFFER_WIDTH > 0:
        reset = tl.arange(0, BLOCK_K)
        tl.store(
            topk_buffer_ptr
            + r * TOPK_STRIDES[0]
            + q * TOPK_STRIDES[1]
            + reset * TOPK_STRIDES[2],
            -1,
            reset < TOPK_BUFFER_WIDTH,
        )

    # ---- Scalar outputs (write once per request; gate on q==0) ----
    if q == 0:
        tl.store(start_pos_out_ptr + r, sp)
        if HAS_DECODE_START:
            tl.store(decode_seq_start_ptr + r * DECODE_START_STRIDE, sp.to(tl.int64))
        if HAS_CMP_4:
            tl.store(cmp_len_4_ptr + r, (sp + Q_LEN) // 4)
        if HAS_CMP_128:
            tl.store(cmp_len_128_ptr + r, (sp + Q_LEN) // 128)

    # ---- SWA slot mapping: r * WINDOW + (abs_pos % WINDOW) ----
    swa_slot = r * WINDOW + in_ring
    tl.store(slot_swa_ptr + out_rq, swa_slot)

    # ---- Window half (shared across topk_total_by_ratio writes below) ----
    k = tl.arange(0, BLOCK_W)
    mask_w = k < WINDOW
    k_i32 = k.to(tl.int32)

    # Full ring: (in_ring + 1 + k) % WINDOW
    ring_full = (in_ring + 1 + k_i32) % WINDOW
    # Partial (early decode): k if k <= abs_pos else -1
    partial = tl.where(k_i32 <= abs_pos, k_i32, -1)
    is_full = abs_pos >= (WINDOW - 1)
    wi = tl.where(is_full, ring_full, partial).to(tl.int32)

    base_w = r * Q_LEN * WINDOW + q * WINDOW
    tl.store(topk_window_ptr + base_w + k, wi, mask=mask_w)

    # swa_abs_idx[r, q, :] = left-aligned abs positions in
    # [max(0, abs_pos - WINDOW + 1) .. abs_pos], pad -1.
    win_start = tl.maximum(abs_pos - WINDOW + 1, 0)
    candidate = win_start + k_i32
    valid_pos = candidate <= abs_pos
    swa_abs = tl.where(valid_pos, candidate, -1).to(tl.int32)
    tl.store(swa_abs_idx_ptr + base_w + k, swa_abs, mask=mask_w)

    # ---- Per-ratio compressed work: slot mapping + per-token lens
    #      + topk_total (window half = wi, ratio-specific dense half).
    #      cmp_len_R = abs_pos_p1 // R is computed ONCE and reused for
    #      slot index (cmp_len_R - 1), per-token len, and HCA mask.
    if HAS_CMP_4:
        cmp_len_4 = abs_pos_p1 // 4
        on_b4 = (abs_pos_p1 % 4) == 0
        cmp_slot_4 = tl.where(on_b4, r * STRIDE_CMP_4 + cmp_len_4 - 1, -1)
        tl.store(slot_cmp_4_ptr + out_rq, cmp_slot_4)
        tl.store(cmp_len_pt_4_ptr + out_rq, cmp_len_4)

        WK_TOTAL_4 = WINDOW + INDEX_TOPK
        base_tt_4 = r * Q_LEN * WK_TOTAL_4 + q * WK_TOTAL_4
        tl.store(swa_plus_csa_indexer_indices_ptr + base_tt_4 + k, wi, mask=mask_w)
        # CSA dense half: all -1 (indexer fills per-call)
        k2 = tl.arange(0, BLOCK_K)
        mask_k = k2 < INDEX_TOPK
        tl.store(
            swa_plus_csa_indexer_indices_ptr + base_tt_4 + WINDOW + k2,
            tl.full((BLOCK_K,), -1, tl.int32),
            mask=mask_k,
        )

    if HAS_CMP_128:
        cmp_len_128 = abs_pos_p1 // 128
        on_b128 = (abs_pos_p1 % 128) == 0
        cmp_slot_128 = tl.where(on_b128, r * STRIDE_CMP_128 + cmp_len_128 - 1, -1)
        tl.store(slot_cmp_128_ptr + out_rq, cmp_slot_128)
        tl.store(cmp_len_pt_128_ptr + out_rq, cmp_len_128)

        WK_TOTAL_128 = WINDOW + HCA_DENSE_WIDTH
        base_tt_128 = r * Q_LEN * WK_TOTAL_128 + q * WK_TOTAL_128
        tl.store(swa_plus_hca_dense_indices_ptr + base_tt_128 + k, wi, mask=mask_w)
        # HCA dense half is causal per query token: a speculative
        # multi-token step must not let earlier q positions see the
        # HCA block completed by a later q in the same step.
        # When max_seq_len < 128 the dense width is 0 and the destination
        # tensor has shape ``[..., WINDOW]`` — skip the dense write
        # entirely to avoid OOB on ``base + WINDOW + 0``.
        if HCA_DENSE_WIDTH > 0:
            h2 = tl.arange(0, BLOCK_HCA)
            mask_h = h2 < HCA_DENSE_WIDTH
            h2_i32 = h2.to(tl.int32)
            valid_h = h2_i32 < cmp_len_128
            dense_h = tl.where(valid_h, h2_i32, -1).to(tl.int32)
            tl.store(
                swa_plus_hca_dense_indices_ptr + base_tt_128 + WINDOW + h2,
                dense_h,
                mask=mask_h,
            )


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def fused_update_decode_meta_pure(
    meta: Any,
    start_pos: torch.Tensor,
    max_seq_len: int,
    *,
    valid_request_count: int | torch.Tensor | None = None,
) -> None:
    """Fuse the pure-start_pos metadata preparation into a single Triton kernel.

    Requirements:
      - All tensors on CUDA
      - Supported ratio subsets: {4,128}, {4}, {128}, or {} (SWA-only)

    Writes start_pos, slot_mapping_swa, slot_mapping_compressed,
    compressed_lens, compressed_lens_per_token, topk_window_idxs,
    topk_total_by_ratio, swa_abs_idx, position buffers and topk reset.
    Callers handle pool_write_slot_mappings, swa_global_slots,
    and hca_cmp_global_slots separately.
    """
    bs = int(start_pos.shape[0])
    try:
        valid_requests = meta.valid_requests
    except AttributeError:
        valid_requests = None
    live_requests = bs if valid_request_count is None else valid_request_count
    count_on_device = torch.is_tensor(live_requests)
    if count_on_device:
        if not (
            live_requests.numel() == 1
            and live_requests.dtype == torch.int32
            and live_requests.device == start_pos.device
            and live_requests.is_contiguous()
        ):
            raise ValueError(
                "Decode live request count must be one contiguous device int32"
            )
    elif not 0 <= live_requests <= bs:
        raise ValueError("Invalid decode live request count")
    if valid_requests is not None and not (
        valid_requests.ndim == 1
        and valid_requests.numel() >= bs
        and valid_requests.dtype == torch.bool
        and valid_requests.device == start_pos.device
        and valid_requests.is_contiguous()
    ):
        raise ValueError(
            "Decode validity must be contiguous bool storage covering the prepared batch"
        )
    q_len = meta.q_len_per_req
    window_size = meta.window_size
    index_topk = meta.topk_buffer_compressed.shape[-1]

    has_4 = 4 in meta.slot_mapping_compressed
    has_128 = 128 in meta.topk_total_by_ratio
    hca_dense_width = (
        meta.topk_total_by_ratio[128].shape[-1] - window_size if has_128 else 0
    )
    # When a ratio is absent (SWA-only MTP draft: compress_ratios=[0]),
    # the corresponding kernel pointer is None — Triton lowers it to a
    # null pointer, and the HAS_CMP_* constexpr gates eliminate any
    # load/store referencing it at compile time.
    slot_cmp_4 = meta.slot_mapping_compressed[4] if has_4 else None
    cmp_len_4 = meta.compressed_lens[4] if has_4 else None
    cmp_len_pt_4 = meta.compressed_lens_per_token[4] if has_4 else None
    topk_total_4 = meta.topk_total_by_ratio[4] if has_4 else None
    stride_cmp_4 = meta.compressed_buffer_t_dim_per_ratio[4] if has_4 else 1

    slot_cmp_128 = meta.slot_mapping_compressed[128] if has_128 else None
    cmp_len_128 = meta.compressed_lens[128] if has_128 else None
    cmp_len_pt_128 = meta.compressed_lens_per_token[128] if has_128 else None
    topk_total_128 = meta.topk_total_by_ratio[128] if has_128 else None
    stride_cmp_128 = meta.compressed_buffer_t_dim_per_ratio[128] if has_128 else 1

    BLOCK_W = _next_pow2(window_size)
    BLOCK_K = _next_pow2(max(index_topk, 1))
    # Pass the real ``hca_dense_width`` as the HCA_DENSE_WIDTH constexpr
    # (may be 0); the kernel's ``if HCA_DENSE_WIDTH > 0`` gate elides the
    # whole dense write at compile time, so BLOCK_HCA (=_next_pow2(0)==1)
    # is never actually consumed by ``tl.arange`` on the width=0 path.
    BLOCK_HCA = _next_pow2(hca_dense_width)

    grid = (bs if valid_requests is None else valid_requests.numel(), q_len)
    _fused_prepare_meta_kernel[grid](
        start_pos,
        meta.start_pos,
        meta.position_ids,
        meta.position_ids_long,
        meta.decode_seq_start_per_req,
        meta.topk_buffer_compressed,
        cmp_len_4,
        cmp_len_128,
        cmp_len_pt_4,
        cmp_len_pt_128,
        meta.slot_mapping_swa,
        slot_cmp_4,
        slot_cmp_128,
        meta.topk_window_idxs,
        meta.swa_abs_idx,
        topk_total_4,
        topk_total_128,
        bs,
        valid_requests,
        live_requests,
        VALID_COUNT_ON_DEVICE=count_on_device,
        Q_LEN=q_len,
        WINDOW=window_size,
        INDEX_TOPK=max(index_topk, 1),
        HCA_DENSE_WIDTH=hca_dense_width,
        STRIDE_CMP_4=stride_cmp_4,
        STRIDE_CMP_128=stride_cmp_128,
        BLOCK_W=BLOCK_W,
        BLOCK_K=BLOCK_K,
        BLOCK_HCA=BLOCK_HCA,
        POSITION_STRIDE=meta.position_ids.stride(0),
        POSITION_LONG_STRIDE=(
            meta.position_ids_long.stride(0)
            if meta.position_ids_long is not None
            else 1
        ),
        DECODE_START_STRIDE=(
            meta.decode_seq_start_per_req.stride(0)
            if meta.decode_seq_start_per_req is not None
            else 1
        ),
        TOPK_STRIDES=meta.topk_buffer_compressed.stride(),
        HAS_POSITION_LONG=meta.position_ids_long is not None,
        HAS_DECODE_START=meta.decode_seq_start_per_req is not None,
        TOPK_BUFFER_WIDTH=index_topk,
        HAS_CMP_4=has_4,
        HAS_CMP_128=has_128,
    )


# ---------------------------------------------------------------------------
# Phase 2b: fused pool_write_slot_mapping.
# ---------------------------------------------------------------------------
# Before fusion, each prepare call invoked ``compute_kv_pool_slot_mapping``
# four times (once per pool: SWA / CSA / INDEXER / HCA).  Each call expanded
# to ~15 eager aten ops (arange/expand/to/where/floor_div/mul/sub/clamp_/
# index/...), plus per-ratio ``on_boundary`` / ``cmp_idx`` prep in the
# caller — ~60 small ops total for ~1.4ms per prepare at bs=128/64K.
#
# This kernel replaces all 4 calls with one grid of (bs, q_len) programs,
# each of which:
#   1. loads start_pos[r], derives abs_pos and abs_pos+1
#   2. for each pool, computes the per-pool abs_pos (token pos for SWA;
#      compressed index with -1 skip for CSA/INDEXER/HCA), gathers
#      block_id from the pool's block_table, and writes the int64 slot
#      (``block_id * E + in_block``, or ``-1`` sentinel when skipped)
#
# Ratio constants are hard-coded to V4-Flash values (CSA/INDEXER=4,
# HCA=128). Pool existence is controlled by HAS_SWA/HAS_CSA/HAS_IDX/HAS_HCA.
# ---------------------------------------------------------------------------


@triton.jit
def _fused_phase2b_pool_slot_mapping_kernel(
    # start_pos
    start_pos_ptr,  # [bs] i32
    # per-pool block tables (i32, [B_max, BT_STRIDE_*])
    bt_swa_ptr,
    bt_csa_ptr,
    bt_idx_ptr,
    bt_hca_ptr,
    # per-pool output slot buffers (i64, [B_max * q_len])
    slot_swa_ptr,
    slot_csa_ptr,
    slot_idx_ptr,
    slot_hca_ptr,
    # runtime
    bs,
    # compile-time constants
    Q_LEN: tl.constexpr,
    # per-pool entries_per_block (E) + block_table row stride (max_blocks_per_req)
    SWA_E: tl.constexpr,
    SWA_TOKENS_PER_BLOCK: tl.constexpr,
    SWA_BT_STRIDE: tl.constexpr,
    CSA_E: tl.constexpr,
    CSA_TOKENS_PER_BLOCK: tl.constexpr,
    CSA_BT_STRIDE: tl.constexpr,
    IDX_E: tl.constexpr,
    IDX_TOKENS_PER_BLOCK: tl.constexpr,
    IDX_BT_STRIDE: tl.constexpr,
    HCA_E: tl.constexpr,
    HCA_TOKENS_PER_BLOCK: tl.constexpr,
    HCA_BT_STRIDE: tl.constexpr,
    # pool existence flags — skip store when pool absent
    HAS_SWA: tl.constexpr,
    HAS_CSA: tl.constexpr,
    HAS_IDX: tl.constexpr,
    HAS_HCA: tl.constexpr,
):
    r = tl.program_id(0)
    q = tl.program_id(1)
    if r >= bs:
        return

    sp = tl.load(start_pos_ptr + r)  # i32 scalar
    abs_pos = sp + q  # token abs pos
    abs_pos_p1 = abs_pos + 1  # used by compressed pools
    out_idx = r * Q_LEN + q

    # ---------- SWA: ratio=1, every token writes ----------
    if HAS_SWA:
        bis_swa_raw = abs_pos // SWA_TOKENS_PER_BLOCK
        in_blk_swa = abs_pos % SWA_E
        bis_swa = tl.maximum(tl.minimum(bis_swa_raw, SWA_BT_STRIDE - 1), 0)
        bid_swa = tl.load(bt_swa_ptr + r * SWA_BT_STRIDE + bis_swa).to(tl.int64)
        slot_swa = tl.where(bid_swa <= 0, -1, bid_swa * SWA_E + in_blk_swa)
        tl.store(slot_swa_ptr + out_idx, slot_swa)

    # ---------- CSA: ratio=4, boundary tokens only ----------
    if HAS_CSA or HAS_IDX:
        on_b4 = (abs_pos_p1 % 4) == 0
        cmp_idx_4 = abs_pos_p1 // 4 - 1
        skip_4 = (on_b4 == 0) | (cmp_idx_4 < 0)
        safe_4 = tl.where(skip_4, 0, cmp_idx_4)

    if HAS_CSA:
        bis_csa_raw = safe_4 // CSA_TOKENS_PER_BLOCK
        in_blk_csa = safe_4 % CSA_E
        bis_csa = tl.maximum(tl.minimum(bis_csa_raw, CSA_BT_STRIDE - 1), 0)
        bid_csa = tl.load(bt_csa_ptr + r * CSA_BT_STRIDE + bis_csa).to(tl.int64)
        skip_csa = skip_4 | (bid_csa <= 0)
        slot_csa = tl.where(skip_csa, -1, bid_csa * CSA_E + in_blk_csa)
        tl.store(slot_csa_ptr + out_idx, slot_csa)

    # ---------- INDEXER: ratio=4, shares boundary with CSA ----------
    if HAS_IDX:
        bis_idx_raw = safe_4 // IDX_TOKENS_PER_BLOCK
        in_blk_idx = safe_4 % IDX_E
        bis_idx = tl.maximum(tl.minimum(bis_idx_raw, IDX_BT_STRIDE - 1), 0)
        bid_idx = tl.load(bt_idx_ptr + r * IDX_BT_STRIDE + bis_idx).to(tl.int64)
        skip_idx = skip_4 | (bid_idx <= 0)
        slot_idx = tl.where(skip_idx, -1, bid_idx * IDX_E + in_blk_idx)
        tl.store(slot_idx_ptr + out_idx, slot_idx)

    # ---------- HCA: ratio=128, boundary tokens only ----------
    if HAS_HCA:
        on_b128 = (abs_pos_p1 % 128) == 0
        cmp_idx_128 = abs_pos_p1 // 128 - 1
        skip_128 = (on_b128 == 0) | (cmp_idx_128 < 0)
        safe_128 = tl.where(skip_128, 0, cmp_idx_128)
        bis_hca_raw = safe_128 // HCA_TOKENS_PER_BLOCK
        in_blk_hca = safe_128 % HCA_E
        bis_hca = tl.maximum(tl.minimum(bis_hca_raw, HCA_BT_STRIDE - 1), 0)
        bid_hca = tl.load(bt_hca_ptr + r * HCA_BT_STRIDE + bis_hca).to(tl.int64)
        skip_hca = skip_128 | (bid_hca <= 0)
        slot_hca = tl.where(skip_hca, -1, bid_hca * HCA_E + in_blk_hca)
        tl.store(slot_hca_ptr + out_idx, slot_hca)


def fused_phase2b_pool_slot_mapping(
    meta: Any,
    start_pos: torch.Tensor,
    bs: int,
    paged_pool_entries_per_block: Any,
    paged_pool_tokens_per_block: Any,
) -> None:
    """Fuse paged pool write slot mapping for all pools into one Triton kernel.

    Requirements:
      - All tensors on CUDA
      - Pool subset from {SWA, CSA, INDEXER, HCA} (any combination)

    Writes pool_write_slot_mappings[:bs*q_len] for present pools.
    Absent pools are compile-time eliminated via constexpr flags.
    """
    from rtp_llm.models_py.modules.dsv41.attn_type import (
        CSA_KV,
        HCA_KV,
        INDEXER_KV,
        SWA_KV,
    )

    q_len = meta.q_len_per_req

    has_swa = (
        SWA_KV in meta.pool_block_tables and SWA_KV in meta.pool_write_slot_mappings
    )
    has_csa = (
        CSA_KV in meta.pool_block_tables and CSA_KV in meta.pool_write_slot_mappings
    )
    has_idx = (
        INDEXER_KV in meta.pool_block_tables
        and INDEXER_KV in meta.pool_write_slot_mappings
    )
    has_hca = (
        HCA_KV in meta.pool_block_tables and HCA_KV in meta.pool_write_slot_mappings
    )

    if not (has_swa or has_csa or has_idx or has_hca):
        return

    # For absent pools, pass the SWA buffer as a dummy (kernel won't touch it)
    bt_swa = meta.pool_block_tables.get(
        SWA_KV, meta.pool_block_tables.get(next(iter(meta.pool_block_tables)))
    )
    bt_csa = meta.pool_block_tables.get(CSA_KV, bt_swa)
    bt_idx = meta.pool_block_tables.get(INDEXER_KV, bt_swa)
    bt_hca = meta.pool_block_tables.get(HCA_KV, bt_swa)

    slot_swa = meta.pool_write_slot_mappings.get(
        SWA_KV,
        meta.pool_write_slot_mappings.get(next(iter(meta.pool_write_slot_mappings))),
    )
    slot_csa = meta.pool_write_slot_mappings.get(CSA_KV, slot_swa)
    slot_idx = meta.pool_write_slot_mappings.get(INDEXER_KV, slot_swa)
    slot_hca = meta.pool_write_slot_mappings.get(HCA_KV, slot_swa)

    swa_e = int(paged_pool_entries_per_block[SWA_KV]) if has_swa else 1
    csa_e = int(paged_pool_entries_per_block[CSA_KV]) if has_csa else 1
    idx_e = int(paged_pool_entries_per_block[INDEXER_KV]) if has_idx else 1
    hca_e = int(paged_pool_entries_per_block[HCA_KV]) if has_hca else 1

    def _raw_tokens(attn_type: int) -> int:
        return int(paged_pool_tokens_per_block[attn_type])

    def _compressed_tokens(raw_tokens_per_block: int, ratio: int) -> int:
        return raw_tokens_per_block // ratio

    swa_tokens = _raw_tokens(SWA_KV) if has_swa else 1
    csa_tokens = _compressed_tokens(_raw_tokens(CSA_KV), 4) if has_csa else 1
    idx_tokens = _compressed_tokens(_raw_tokens(INDEXER_KV), 4) if has_idx else 1
    hca_tokens = _compressed_tokens(_raw_tokens(HCA_KV), 128) if has_hca else 1

    grid = (bs, q_len)
    _fused_phase2b_pool_slot_mapping_kernel[grid](
        start_pos,
        bt_swa,
        bt_csa,
        bt_idx,
        bt_hca,
        slot_swa,
        slot_csa,
        slot_idx,
        slot_hca,
        bs,
        Q_LEN=q_len,
        SWA_E=swa_e,
        SWA_TOKENS_PER_BLOCK=swa_tokens,
        SWA_BT_STRIDE=bt_swa.shape[1],
        CSA_E=csa_e,
        CSA_TOKENS_PER_BLOCK=csa_tokens,
        CSA_BT_STRIDE=bt_csa.shape[1],
        IDX_E=idx_e,
        IDX_TOKENS_PER_BLOCK=idx_tokens,
        IDX_BT_STRIDE=bt_idx.shape[1],
        HCA_E=hca_e,
        HCA_TOKENS_PER_BLOCK=hca_tokens,
        HCA_BT_STRIDE=bt_hca.shape[1],
        HAS_SWA=has_swa,
        HAS_CSA=has_csa,
        HAS_IDX=has_idx,
        HAS_HCA=has_hca,
    )


@triton.jit
def _state_pool_slots_kernel(
    table,
    positions,
    requests,
    output,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    REQUEST_STRIDE: tl.constexpr,
    OUTPUT_STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    ENTRIES: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < N
    position = tl.load(positions + index * POSITION_STRIDE, mask, 0).to(tl.int64)
    request = tl.load(requests + index * REQUEST_STRIDE, mask, 0).to(tl.int64)
    request = tl.where(request < 0, request + ROWS, request)
    # Explicit floor division/modulo also preserves the eager signed case.
    page = position // TOKENS - (position % TOKENS < 0)
    page = (page % COLS + COLS) % COLS
    offset = (position % ENTRIES + ENTRIES) % ENTRIES
    block = tl.load(table + request * ROW_STRIDE + page * COL_STRIDE, mask, 0).to(
        tl.int64
    )
    tl.store(
        output + index * OUTPUT_STRIDE,
        tl.where(block > 0, block * ENTRIES + offset, -1),
        mask,
    )


def fill_state_pool_slots(table, positions, requests, output, entries, tokens):
    """Write cyclic state slots directly into the graph's persistent buffer."""
    count = positions.numel()
    if (
        table.ndim != 2
        or any(t.ndim != 1 for t in (positions, requests, output))
        or not table.is_cuda
        or any(t.device != table.device for t in (positions, requests, output))
        or any(
            t.dtype not in (torch.int32, torch.int64)
            for t in (table, positions, requests, output)
        )
        or requests.numel() < count
        or output.numel() < count
        or table.shape[1] == 0
        or entries <= 0
        or tokens <= 0
        or any(
            t.untyped_storage().data_ptr() == output.untyped_storage().data_ptr()
            for t in (table, positions, requests)
        )
    ):
        return False
    if count:
        with torch.cuda.device(table.device):
            _state_pool_slots_kernel[(triton.cdiv(count, 256),)](
                table,
                positions,
                requests,
                output,
                N=count,
                ROWS=table.shape[0],
                COLS=table.shape[1],
                POSITION_STRIDE=positions.stride(0),
                REQUEST_STRIDE=requests.stride(0),
                OUTPUT_STRIDE=output.stride(0),
                ROW_STRIDE=table.stride(0),
                COL_STRIDE=table.stride(1),
                ENTRIES=entries,
                TOKENS=tokens,
                BLOCK=256,
            )
    return True


@triton.jit
def _snapshot_block_tables_kernel(
    sources,
    destinations,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    SOURCE_STRIDES: tl.constexpr,
    DEST_STRIDES: tl.constexpr,
    DEST_COLS: tl.constexpr,
    SIZES: tl.constexpr,
    OFFSETS: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    for table in tl.static_range(len(SIZES)):
        if program >= OFFSETS[table] and program < OFFSETS[table + 1]:
            index = (program - OFFSETS[table]) * BLOCK + tl.arange(0, BLOCK)
            valid = index < SIZES[table]
            row, col = index // DEST_COLS[table], index % DEST_COLS[table]
            copy = valid & (row < ROWS[table]) & (col < COLS[table])
            value = tl.load(
                sources[table]
                + row * SOURCE_STRIDES[table][0]
                + col * SOURCE_STRIDES[table][1],
                copy,
                0,
            )
            # Match zero tail -> copy rectangle -> zero right padding order.
            write = valid & ((row >= BATCH) | (row < ROWS[table]))
            tl.store(
                destinations[table]
                + row * DEST_STRIDES[table][0]
                + col * DEST_STRIDES[table][1],
                value,
                write,
            )


def try_snapshot_block_tables(destinations, sources, batch):
    """Batch independent graph-table copies, preserving padding and storage."""
    pairs = [
        (src, destinations[key])
        for key, src in sources.items()
        if key in destinations and destinations[key].numel()
    ]
    if not pairs:
        return True
    if any(
        src.ndim != 2
        or dst.ndim != 2
        or not src.is_cuda
        or src.device != dst.device
        or dst.device != pairs[0][1].device
        or src.dtype != torch.int32
        or dst.dtype != torch.int32
        for src, dst in pairs
    ):
        return False
    # Parallel copies must have independent outputs and no read-after-write
    # dependency between tables. Preserve the original loop for aliased views.
    output_storage = [dst.untyped_storage().data_ptr() for _, dst in pairs]
    if len(set(output_storage)) != len(output_storage) or any(
        src.untyped_storage().data_ptr() in output_storage for src, _ in pairs
    ):
        return False
    offsets = [0]
    for _, dst in pairs:
        offsets.append(offsets[-1] + triton.cdiv(dst.numel(), 256))
    with torch.cuda.device(pairs[0][1].device):
        _snapshot_block_tables_kernel[(offsets[-1],)](
            tuple(src for src, _ in pairs),
            tuple(dst for _, dst in pairs),
            ROWS=tuple(min(src.shape[0], dst.shape[0]) for src, dst in pairs),
            COLS=tuple(min(src.shape[1], dst.shape[1]) for src, dst in pairs),
            SOURCE_STRIDES=tuple(src.stride() for src, _ in pairs),
            DEST_STRIDES=tuple(dst.stride() for _, dst in pairs),
            DEST_COLS=tuple(dst.shape[1] for _, dst in pairs),
            SIZES=tuple(dst.numel() for _, dst in pairs),
            OFFSETS=tuple(offsets),
            BATCH=batch,
            BLOCK=256,
        )
    return True


# ---------------------------------------------------------------------------
# Packed (request-major) target-verify metadata.
# ---------------------------------------------------------------------------
# ``packed_metadata.update_packed_decode_metadata`` builds its SWA metadata
# from a long chain of eager aten kernels (arange / sub / clamp_min / add /
# where / index_select / full_like / copy_ ...).  They are captured inside the
# target-verify CUDA graph, so every replay pays for them again.  The three
# helpers below collapse the three hottest groups into one kernel each:
#
#   * ``packed_pool_slots_fused``     — ``packed_pool_slots`` for both the
#     write map (1-D request/position) and the read map ([rows, window]).
#   * ``packed_swa_abs_idx_fused``    — the ``[rows, window]`` absolute index
#     window that is copied into ``meta.swa_abs_idx``.
#   * ``packed_valid_requests_fused`` — ``arange(batch) < live``.
#
# The per-tag ``dst.zero_(); dst[:, :w].copy_(src)`` pair is already covered by
# ``try_snapshot_block_tables`` above, so the packed path reuses it.
#
# Every helper returns ``False`` instead of raising when the inputs are not
# something the kernel can reproduce exactly (CPU tensors, unsupported dtypes,
# mismatched shapes, aliased storage).  The caller then runs the original eager
# chain, which is also what keeps CPU-only unit tests working without Triton.
# ---------------------------------------------------------------------------


@triton.jit
def _packed_pool_slots_kernel(
    table_ptr,
    request_ptr,
    positions_ptr,
    out_ptr,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr,
    TABLE_COL_STRIDE: tl.constexpr,
    REQUEST_ROW_STRIDE: tl.constexpr,
    REQUEST_COL_STRIDE: tl.constexpr,
    POSITION_ROW_STRIDE: tl.constexpr,
    POSITION_COL_STRIDE: tl.constexpr,
    OUTPUT_ROW_STRIDE: tl.constexpr,
    OUTPUT_COL_STRIDE: tl.constexpr,
    ENTRIES: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < N
    row = index // WIDTH
    column = index % WIDTH
    position = tl.load(
        positions_ptr + row * POSITION_ROW_STRIDE + column * POSITION_COL_STRIDE,
        mask,
        0,
    ).to(tl.int64)
    request = tl.load(
        request_ptr + row * REQUEST_ROW_STRIDE + column * REQUEST_COL_STRIDE,
        mask,
        0,
    ).to(tl.int64)
    # Eager advanced indexing wraps negative requests; clamping afterwards only
    # keeps a malformed map from forming an out-of-range address.
    request = tl.where(request < 0, request + ROWS, request)
    request = tl.minimum(tl.maximum(request, 0), ROWS - 1)
    page = tl.maximum(position, 0) // TOKENS
    valid = (position >= 0) & (page < COLS)
    block = tl.load(
        table_ptr
        + request * TABLE_ROW_STRIDE
        + tl.minimum(page, COLS - 1) * TABLE_COL_STRIDE,
        mask,
        0,
    ).to(tl.int64)
    # Explicit floor modulo keeps the eager signed ``remainder`` semantics.
    offset = (position % ENTRIES + ENTRIES) % ENTRIES
    slot = block * ENTRIES + offset
    tl.store(
        out_ptr + row * OUTPUT_ROW_STRIDE + column * OUTPUT_COL_STRIDE,
        tl.where(valid & (block > 0), slot, -1),
        mask,
    )


def _packed_2d_geometry(tensor):
    """Return ``(rows, width, row_stride, col_stride)`` for a 1-D/2-D map."""
    if tensor.ndim == 1:
        return tensor.numel(), 1, tensor.stride(0), 0
    if tensor.ndim == 2:
        return tensor.shape[0], tensor.shape[1], tensor.stride(0), tensor.stride(1)
    return None


def packed_pool_slots_fused(
    table, request, positions, entries, tokens_per_block, out=None
):
    """Write ``packed_pool_slots`` results with a single Triton kernel.

    ``request``/``positions`` may be 1-D (the per-token write map) or 2-D (the
    per-token × window read map, whose request axis is a zero-stride expand).
    ``out`` receives the int64 slots — or the int32 ``swa_global_slots`` buffer
    directly, which also removes the eager ``.int()`` pass.

    Returns ``False`` (leaving ``out`` untouched) when the launch would not
    reproduce the eager result exactly; the caller then runs the eager chain.
    """
    entries = int(entries)
    tokens_per_block = int(tokens_per_block)
    if out is None:
        if not positions.is_cuda:
            return False
        out = torch.empty(positions.shape, dtype=torch.int64, device=positions.device)
    request_geometry = _packed_2d_geometry(request)
    position_geometry = _packed_2d_geometry(positions)
    output_geometry = _packed_2d_geometry(out)
    if (
        request_geometry is None
        or position_geometry is None
        or output_geometry is None
        or table.ndim != 2
        or not table.is_cuda
        or table.shape[0] == 0
        or table.shape[1] == 0
        or entries <= 0
        or tokens_per_block <= 0
        or request_geometry[:2] != position_geometry[:2]
        or position_geometry[:2] != output_geometry[:2]
        or any(t.device != table.device for t in (request, positions, out))
        or any(
            t.dtype not in (torch.int32, torch.int64)
            for t in (table, request, positions, out)
        )
    ):
        return False
    output_storage = out.untyped_storage().data_ptr()
    if any(
        t.untyped_storage().data_ptr() == output_storage
        for t in (table, request, positions)
    ):
        return False
    rows, width = position_geometry[:2]
    count = rows * width
    if not count:
        return True
    with torch.cuda.device(table.device):
        _packed_pool_slots_kernel[(triton.cdiv(count, 256),)](
            table,
            request,
            positions,
            out,
            N=count,
            WIDTH=width,
            ROWS=table.shape[0],
            COLS=table.shape[1],
            TABLE_ROW_STRIDE=table.stride(0),
            TABLE_COL_STRIDE=table.stride(1),
            REQUEST_ROW_STRIDE=request_geometry[2],
            REQUEST_COL_STRIDE=request_geometry[3],
            POSITION_ROW_STRIDE=position_geometry[2],
            POSITION_COL_STRIDE=position_geometry[3],
            OUTPUT_ROW_STRIDE=output_geometry[2],
            OUTPUT_COL_STRIDE=output_geometry[3],
            ENTRIES=entries,
            TOKENS=tokens_per_block,
            BLOCK=256,
        )
    return True


@triton.jit
def _packed_swa_abs_idx_kernel(
    positions_ptr,
    out_ptr,
    WINDOW: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    OUTPUT_ROW_STRIDE: tl.constexpr,
    OUTPUT_COL_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK)
    mask = column < WINDOW
    position = tl.load(positions_ptr + row * POSITION_STRIDE).to(tl.int64)
    start = tl.maximum(position - WINDOW + 1, 0)
    candidate = start + column.to(tl.int64)
    value = tl.where(candidate <= position, candidate, -1)
    tl.store(
        out_ptr + row * OUTPUT_ROW_STRIDE + column * OUTPUT_COL_STRIDE, value, mask
    )


def packed_swa_abs_idx_fused(positions, out, window_size):
    """Fill the ``[rows, window]`` absolute index window with one kernel.

    Replaces ``arange(win)`` + broadcast sub/clamp_min/add + ``where`` + the
    ``copy_`` into the graph-stable ``swa_abs_idx`` buffer.  ``out`` must be
    contiguous and hold exactly ``rows * window_size`` elements.
    """
    window_size = int(window_size)
    if (
        positions.ndim != 1
        or not positions.is_cuda
        or not out.is_cuda
        or positions.device != out.device
        or positions.dtype not in (torch.int32, torch.int64)
        or out.dtype not in (torch.int32, torch.int64)
        or not out.is_contiguous()
        or window_size <= 0
        or out.numel() != positions.numel() * window_size
    ):
        return False
    if out.untyped_storage().data_ptr() == positions.untyped_storage().data_ptr():
        return False
    rows = positions.numel()
    if not rows:
        return True
    with torch.cuda.device(out.device):
        _packed_swa_abs_idx_kernel[(rows,)](
            positions,
            out,
            WINDOW=window_size,
            POSITION_STRIDE=positions.stride(0),
            OUTPUT_ROW_STRIDE=window_size,
            OUTPUT_COL_STRIDE=1,
            BLOCK=_next_pow2(window_size),
        )
    return True


@triton.jit(do_not_specialize=["live"])
def _packed_valid_requests_kernel(
    out_ptr,
    live_ptr,
    live,
    N: tl.constexpr,
    LIVE_ON_DEVICE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if LIVE_ON_DEVICE:
        live = tl.load(live_ptr)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + index, index < live, mask=index < N)


def packed_valid_requests_fused(out, live):
    """Fill the boolean request-validity mask without a host scalar readback.

    ``live`` is either a Python ``int`` or the runner's persistent 0-dim int32
    device counter, matching ``update_packed_decode_metadata``.
    """
    on_device = isinstance(live, torch.Tensor)
    if on_device:
        if not (
            live.numel() == 1
            and live.dtype == torch.int32
            and live.device == out.device
            and live.is_contiguous()
        ):
            return False
        live_ptr = live
    else:
        if not 0 <= int(live) <= out.numel():
            return False
        live_ptr = None
    if (
        not out.is_cuda
        or out.dtype != torch.bool
        or out.ndim != 1
        or not out.is_contiguous()
    ):
        return False
    count = out.numel()
    if not count:
        return True
    with torch.cuda.device(out.device):
        _packed_valid_requests_kernel[(triton.cdiv(count, 256),)](
            out,
            live_ptr,
            live,
            N=count,
            LIVE_ON_DEVICE=on_device,
            BLOCK=256,
        )
    return True
