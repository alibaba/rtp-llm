"""ERNIE-5.5 D-layer paged FP8 DSA indexer and fused LN+RoPE+Hadamard+quant+cache kernels."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_scoring import (
    _run_sm10x_zero_offset_topk,
    _score_and_select_remote_topk_impl,
    _select_remote_topk,
    flashindexer_select_heads_fused,
    flashindexer_select_indices,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.nvfp4_kv_kernels import (
    gather_d_nvfp4_to_bf16,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.sparse_mla_dispatch import (
    _RTP_DSV4_PERSISTENT_TOPK,
    FP8_E4M3_MAX,
    _align_sparse_k,
    _align_up,
    _can_use_sm10x_topk_v3,
    _get_sm120_topk_workspace,
    _get_sm_count,
    _had128_inline_1d,
    _pow2_shift,
    get_sm,
    is_sm12x,
    rtp_llm_ops,
)

_DG_PAGED_MQA = None


def _dg_paged_mqa_symbols():
    # Resolve DeepGEMM's paged MQA-logits entry points once (module cache).
    global _DG_PAGED_MQA
    if _DG_PAGED_MQA is None:
        if not torch.cuda.is_available():
            _DG_PAGED_MQA = (False, False, None)
            return _DG_PAGED_MQA
        try:
            import deep_gemm as _dg

            has_fp8 = False
            has_meta = False
            try:
                has_fp8 = callable(_dg.fp8_paged_mqa_logits)
            except AttributeError:
                has_fp8 = False
            try:
                has_meta = callable(_dg.get_legacy_paged_mqa_logits_metadata)
            except AttributeError:
                try:
                    has_meta = callable(_dg.get_paged_mqa_logits_metadata)
                except AttributeError:
                    has_meta = False
            _DG_PAGED_MQA = (has_fp8, has_meta, _dg)
        except Exception:
            _DG_PAGED_MQA = (False, False, None)
    return _DG_PAGED_MQA


def can_use_dg_paged_indexer(
    num_idx_heads: int,
    idx_eb: int,
    idx_entry_bytes: int,
    idx_block_stride_bytes: int,
    device: torch.device,
) -> bool:
    """Return True iff DeepGEMM's paged FP8 MQA logits kernel can score this indexer pool."""
    dg_ok, dg_meta_ok, _ = _dg_paged_mqa_symbols()
    return bool(
        dg_ok
        and dg_meta_ok
        and int(num_idx_heads) in (32, 64)
        and int(idx_eb) > 0
        and int(idx_eb) % 64 == 0
        and int(idx_entry_bytes) == 132
        and int(idx_block_stride_bytes) == int(idx_eb) * int(idx_entry_bytes)
        and device.type == "cuda"
        and get_sm(device)[0] in (9, 10)
    )


@triton.jit(
    do_not_specialize=[
        "rows",
        "mb",
        "sub",
        "bt_stride",
        "out_stride",
    ]
)
def _expand_bt_subpages_indexer_kernel(
    bt_ptr,
    doc_ids_ptr,
    out_ptr,
    rows,
    mb,
    sub,
    bt_stride,
    out_stride,
    BLOCK_C: tl.constexpr,
    USE_DOC_IDS: tl.constexpr = True,
):
    # Expand a framework block table (``mb`` entries, ``sub`` 64-entry
    # DeepGEMM pages per entry) into the per-row paged table the DeepGEMM
    # kernel walks: ``out[r, j] = bt[doc, j // sub] * sub + j % sub``.
    r = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    valid = offs < mb * sub
    src_col = offs // sub
    doc = tl.load(doc_ids_ptr + r).to(tl.int64) if USE_DOC_IDS else r
    phys = tl.load(bt_ptr + doc * bt_stride + src_col, mask=valid, other=0).to(tl.int64)
    tl.store(
        out_ptr + r * out_stride + offs,
        phys * sub + offs % sub,
        mask=valid,
    )


def prepare_d_indexer_dg_paged_step(
    idx_bt: torch.Tensor,
    doc_ids_i32: torch.Tensor,
    remote_lens_i32: torch.Tensor,
    idx_eb: int,
    *,
    batch_size: int = 0,
    q_len_per_req: int = 1,
    is_draft_prefill: bool = False,
    dg_bt_buf: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Build step-shared ``(dg_bt, schedule_meta, dg_next_n)`` once per decode step.

    Batches multi-token MTP verify steps (``q_len_per_req > 1``,
    ``not is_draft_prefill``) with ``next_n = q_len_per_req`` so DeepGEMM loads
    each paged KV subpage once across all ``q_len`` query tokens of a request.
    Computes live schedule metadata from ``remote_lens_i32`` (100% CUDA-graph
    capture + replay safe, never stale across growing context lengths).
    """
    _, _, dg_mod = _dg_paged_mqa_symbols()
    assert dg_mod is not None
    device = remote_lens_i32.device
    num_q = int(remote_lens_i32.shape[0])
    use_batched_next_n = (
        (not is_draft_prefill)
        and int(q_len_per_req) > 1
        and int(batch_size) > 0
        and num_q == int(batch_size) * int(q_len_per_req)
    )
    if use_batched_next_n:
        dg_rows = int(batch_size)
        dg_next_n = int(q_len_per_req)
    else:
        dg_rows = num_q
        dg_next_n = 1

    sub = int(idx_eb) // 64
    mb = int(idx_bt.shape[1])
    out_cols = mb * sub
    if (
        dg_bt_buf is not None
        and int(dg_bt_buf.shape[0]) >= dg_rows
        and int(dg_bt_buf.shape[1]) == out_cols
    ):
        dg_bt = dg_bt_buf[:dg_rows]
    else:
        dg_bt = torch.empty((dg_rows, out_cols), dtype=torch.int32, device=device)

    if dg_rows > 0 and out_cols > 0:
        _expand_bt_subpages_indexer_kernel[(dg_rows, triton.cdiv(out_cols, 256))](
            idx_bt,
            doc_ids_i32,
            dg_bt,
            dg_rows,
            mb,
            sub,
            idx_bt.stride(0),
            dg_bt.stride(0),
            BLOCK_C=256,
            USE_DOC_IDS=not use_batched_next_n,
            num_warps=4,
        )

    context_lens = remote_lens_i32.view(dg_rows, dg_next_n)
    if not context_lens.is_contiguous():
        context_lens = context_lens.contiguous()
    num_sms = _get_sm_count(device)
    try:
        meta_fn = dg_mod.get_legacy_paged_mqa_logits_metadata
    except AttributeError:
        meta_fn = dg_mod.get_paged_mqa_logits_metadata
    schedule = meta_fn(context_lens, 64, num_sms)
    return dg_bt, schedule, dg_next_n


@triton.jit(
    do_not_specialize=[
        "num_q",
        "max_ctx_len",
        "logits_stride_t",
        "idx_bt_stride_b",
        "idx_mb",
        "idx_tpb",
        "idx_eb",
        "idx_block_stride_bytes",
        "idx_entry_bytes",
    ]
)
def _ernie_d_paged_indexer_score_kernel(
    q_fp8_ptr,
    w_fold_ptr,
    idx_pool_fp8_ptr,
    idx_pool_f32_ptr,
    idx_bt_ptr,
    doc_ids_ptr,
    remote_lens_ptr,
    logits_ptr,
    num_q,
    max_ctx_len,
    logits_stride_t,
    idx_bt_stride_b,
    idx_mb,
    idx_tpb,
    idx_eb,
    idx_block_stride_bytes,
    idx_entry_bytes,
    NUM_IDX_HEADS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BH: tl.constexpr = 64,
):
    q_row = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    if q_row >= num_q:
        return

    kv_start = pid_n * BLOCK_N
    rem_len = tl.load(remote_lens_ptr + q_row).to(tl.int64)
    if kv_start >= rem_len:
        return

    h_offs = tl.arange(0, BH)
    h_mask = h_offs < NUM_IDX_HEADS
    d_offs = tl.arange(0, 128)
    q_tile = tl.load(
        q_fp8_ptr
        + q_row * (NUM_IDX_HEADS * 128)
        + h_offs[:, None] * 128
        + d_offs[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    w_vec = tl.load(
        w_fold_ptr + q_row * NUM_IDX_HEADS + h_offs,
        mask=h_mask,
        other=0.0,
    ).to(tl.float32)

    doc_id = tl.load(doc_ids_ptr + q_row).to(tl.int64)
    n_offs = kv_start + tl.arange(0, BLOCK_N).to(tl.int64)
    valid_n = n_offs < rem_len
    idx_ratio = idx_tpb // idx_eb
    col = n_offs // idx_tpb
    ent = (n_offs % idx_tpb) // idx_ratio
    in_bt = valid_n & (col >= 0) & (col < idx_mb)
    safe_col = tl.where(in_bt, col, 0)
    phys_blk = tl.load(
        idx_bt_ptr + doc_id * idx_bt_stride_b + safe_col,
        mask=in_bt,
        other=0,
    ).to(tl.int64)
    valid_slot = in_bt & (phys_blk > 0)
    # Subpage-64 block-split layout (DeepGEMM paged-mqa compatible).
    is_sp64 = (idx_eb >= 64) & ((idx_eb % 64) == 0) & (idx_entry_bytes == 132)
    sp_eb = tl.where(is_sp64, 64, idx_eb)
    sp_idx = ent // sp_eb
    sp_ent = ent % sp_eb
    sp_base = phys_blk * idx_block_stride_bytes + sp_idx * (64 * 132)
    val_base = tl.where(valid_slot, sp_base + sp_ent * 128, 0)
    sf_base = tl.where(valid_slot, sp_base + sp_eb * 128 + sp_ent * 4, 0)

    k_tile = tl.load(
        idx_pool_fp8_ptr + val_base[:, None] + d_offs[None, :],
        mask=valid_slot[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    k_sc = tl.load(
        idx_pool_f32_ptr + (sf_base >> 2),
        mask=valid_slot,
        other=0.0,
    ).to(tl.float32)

    dots = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
    scores = tl.sum(w_vec[:, None] * (tl.maximum(dots, 0.0) * k_sc[None, :]), axis=0)
    scores = tl.where(valid_slot, scores, -float("inf"))
    tl.store(
        logits_ptr + q_row * logits_stride_t + n_offs,
        scores,
        mask=n_offs < max_ctx_len,
    )


@triton.jit(
    do_not_specialize=[
        "total_kv",
        "aligned_kv",
        "num_docs",
        "idx_bt_stride_b",
        "idx_mb",
        "idx_tpb",
        "idx_eb",
        "idx_block_stride_bytes",
        "idx_entry_bytes",
    ]
)
def _ernie_d_indexer_gather_k_kernel(
    idx_pool_fp8_ptr,
    idx_pool_f32_ptr,
    idx_bt_ptr,
    cu_kv_ptr,
    k_fp8_out_ptr,
    k_scale_out_ptr,
    total_kv,
    aligned_kv,
    num_docs,
    idx_bt_stride_b,
    idx_mb,
    idx_tpb,
    idx_eb,
    idx_block_stride_bytes,
    idx_entry_bytes,
    SINGLE_DOC: tl.constexpr = False,
    BLOCK_R: tl.constexpr = 32,
):
    pid_blk = tl.program_id(0).to(tl.int64)
    row0 = pid_blk * BLOCK_R
    if row0 >= aligned_kv:
        return

    offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
    pids = row0 + offs_r
    d_offs = tl.arange(0, 128).to(tl.int64)
    idx_ratio = idx_tpb // idx_eb
    is_sp64 = (idx_eb >= 64) & ((idx_eb % 64) == 0) & (idx_entry_bytes == 132)
    sp_eb = tl.where(is_sp64, 64, idx_eb).to(tl.int64)

    # Fast contiguous path: all BLOCK_R rows fall inside one doc and one subpage.
    if row0 + BLOCK_R <= total_kv:
        if SINGLE_DOC:
            doc0 = tl.zeros((), dtype=tl.int64)
            s_rel0 = row0
            same_doc = 1
        else:
            lo0 = tl.zeros((), dtype=tl.int32)
            hi0 = num_docs.to(tl.int32)
            while lo0 + 1 < hi0:
                mid = (lo0 + hi0) >> 1
                mid_kv = tl.load(cu_kv_ptr + mid).to(tl.int64)
                if row0 < mid_kv:
                    hi0 = mid
                else:
                    lo0 = mid
            doc0 = lo0.to(tl.int64)
            kv_start0 = tl.load(cu_kv_ptr + doc0).to(tl.int64)
            kv_end0 = tl.load(cu_kv_ptr + doc0 + 1).to(tl.int64)
            s_rel0 = row0 - kv_start0
            same_doc = tl.where(row0 + BLOCK_R <= kv_end0, 1, 0)

        col0 = s_rel0 // idx_tpb
        ent0 = (s_rel0 % idx_tpb) // idx_ratio
        sp_ent0 = ent0 % sp_eb
        contig_tile = (
            (same_doc == 1)
            & (idx_ratio == 1)
            & (s_rel0 >= 0)
            & (col0 < idx_mb)
            & (ent0 + BLOCK_R <= idx_eb)
            & (sp_ent0 + BLOCK_R <= sp_eb)
        )
        if contig_tile:
            phys_blk0 = tl.load(idx_bt_ptr + doc0 * idx_bt_stride_b + col0).to(tl.int64)
            if phys_blk0 > 0:
                sp_idx0 = ent0 // sp_eb
                sp_base0 = phys_blk0 * idx_block_stride_bytes + sp_idx0 * (64 * 132)
                val_base0 = sp_base0 + sp_ent0 * 128
                sf_base0 = sp_base0 + sp_eb * 128 + sp_ent0 * 4
                k_tile = tl.load(
                    idx_pool_fp8_ptr
                    + val_base0
                    + offs_r[:, None] * 128
                    + d_offs[None, :]
                )
                sc_vec = tl.load(idx_pool_f32_ptr + (sf_base0 >> 2) + offs_r)
            else:
                k_tile = tl.zeros((BLOCK_R, 128), dtype=tl.float8e4nv)
                sc_vec = tl.zeros((BLOCK_R,), dtype=tl.float32)
            tl.store(k_fp8_out_ptr + pids[:, None] * 128 + d_offs[None, :], k_tile)
            tl.store(k_scale_out_ptr + pids, sc_vec)
            return

    in_aligned = pids < aligned_kv
    in_valid = pids < total_kv
    if SINGLE_DOC:
        doc_ids = tl.zeros((BLOCK_R,), dtype=tl.int64)
        s_rels = pids
    else:
        lo = tl.zeros((BLOCK_R,), dtype=tl.int32)
        hi = tl.full((BLOCK_R,), num_docs, dtype=tl.int32)
        while tl.sum(tl.where(in_valid & (lo + 1 < hi), 1, 0), axis=0) > 0:
            mid = (lo + hi) >> 1
            mid_kv = tl.load(cu_kv_ptr + mid, mask=in_valid, other=total_kv).to(
                tl.int64
            )
            go_left = pids < mid_kv
            hi = tl.where(go_left, mid, hi)
            lo = tl.where(go_left, lo, mid)
        doc_ids = lo.to(tl.int64)
        kv_starts = tl.load(cu_kv_ptr + doc_ids, mask=in_valid, other=0).to(tl.int64)
        s_rels = pids - kv_starts

    cols = s_rels // idx_tpb
    ents = (s_rels % idx_tpb) // idx_ratio
    in_bt = in_valid & (s_rels >= 0) & (cols < idx_mb)
    phys_blks = tl.load(
        idx_bt_ptr + doc_ids * idx_bt_stride_b + cols, mask=in_bt, other=0
    ).to(tl.int64)
    ok_blk = in_valid & (phys_blks > 0)

    sp_idxs = ents // sp_eb
    sp_ents = ents % sp_eb
    sp_bases = phys_blks * idx_block_stride_bytes + sp_idxs * (64 * 132)
    val_bases = sp_bases + sp_ents * 128
    sf_bases = sp_bases + sp_eb * 128 + sp_ents * 4
    k_tile = tl.load(
        idx_pool_fp8_ptr + val_bases[:, None] + d_offs[None, :],
        mask=ok_blk[:, None],
        other=0.0,
    )
    sc_vec = tl.load(idx_pool_f32_ptr + (sf_bases >> 2), mask=ok_blk, other=0.0)
    tl.store(
        k_fp8_out_ptr + pids[:, None] * 128 + d_offs[None, :],
        k_tile,
        mask=in_valid[:, None],
    )
    tl.store(
        k_scale_out_ptr + pids,
        tl.where(in_valid, sc_vec, 0.0),
        mask=in_aligned,
    )


@triton.jit(
    do_not_specialize=[
        "num_q",
        "window_size",
        "top_remote_stride_t",
        "out_stride_t",
        "d_bt_stride_b",
        "d_mb",
        "d_tpb",
        "d_eb",
        "d_phys_stride_slots",
    ]
)
def _d_indexer_pack_phys_indices_kernel(
    top_remote_ptr,
    ks_ptr,
    pos_ptr,
    doc_ids_ptr,
    req_seq_end_ptr,
    remote_lens_ptr,
    d_bt_ptr,
    out_indices_ptr,
    topk_len_ptr,
    num_q,
    window_size,
    top_remote_stride_t,
    out_stride_t,
    d_bt_stride_b,
    d_mb,
    d_tpb,
    d_eb,
    d_phys_stride_slots,
    TOPK: tl.constexpr,
    K_PAD64: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_KS: tl.constexpr,
    DIRECT_ALL_REMOTE: tl.constexpr,
    TRANSLATE_TO_PHYS: tl.constexpr,
    IS_PREFILL: tl.constexpr,
    REM_IS_DOC_REL: tl.constexpr = False,
    D_RATIO_ONE: tl.constexpr = False,
    D_TPB_SHIFT: tl.constexpr = -1,
):
    q_row = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    if q_row >= num_q:
        return

    doc_id = tl.load(doc_ids_ptr + q_row).to(tl.int64)
    seq_end = tl.load(req_seq_end_ptr + doc_id).to(tl.int32)
    out_row = out_indices_ptr + q_row * out_stride_t
    idx = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = idx < K_PAD64

    if seq_end <= 0:
        if pid_k == 0:
            tl.store(topk_len_ptr + q_row, 0)
        tl.store(out_row + idx, -1, mask=mask)
        return

    p = tl.load(pos_ptr + q_row).to(tl.int32)
    rem_len = tl.load(remote_lens_ptr + q_row).to(tl.int32)
    n_rem = tl.minimum(rem_len, TOPK)
    win_lo = tl.maximum(0, p - window_size + 1)
    win_hi = tl.minimum(p, seq_end - 1)
    win_len = tl.maximum(0, win_hi - win_lo + 1)
    total_valid = n_rem + win_len
    if pid_k == 0:
        tl.store(topk_len_ptr + q_row, total_valid)

    need_ks: tl.constexpr = HAS_KS and (
        (not REM_IS_DOC_REL) or (IS_PREFILL and (not TRANSLATE_TO_PHYS))
    )
    ks_val = tl.load(ks_ptr + q_row).to(tl.int32) if need_ks else 0
    rem_row = top_remote_ptr + q_row * top_remote_stride_t
    use_direct_rem = DIRECT_ALL_REMOTE or (rem_len <= TOPK)

    if use_direct_rem:
        rem_s = idx.to(tl.int32)
    else:
        raw_rem = tl.load(
            rem_row + idx,
            mask=(idx < n_rem) & mask,
            other=-1,
        ).to(tl.int32)
        if HAS_KS and (not REM_IS_DOC_REL):
            rem_s = tl.where(raw_rem >= 0, raw_rem - ks_val, -1)
        else:
            rem_s = raw_rem

    win_s = win_lo + (idx.to(tl.int32) - n_rem)
    s_rel = tl.where(
        idx < n_rem,
        rem_s,
        tl.where(idx < total_valid, win_s, -1),
    )

    if TRANSLATE_TO_PHYS:
        valid_s = (s_rel >= 0) & mask
        if D_TPB_SHIFT >= 0:
            col = tl.where(valid_s, s_rel >> D_TPB_SHIFT, 0)
            rem_in_blk = s_rel & ((1 << D_TPB_SHIFT) - 1)
        else:
            col = tl.where(valid_s, s_rel // d_tpb, 0)
            rem_in_blk = s_rel % d_tpb
        in_bt = valid_s & (col < d_mb)
        safe_col = tl.where(in_bt, col, 0)
        phys_blk = tl.load(
            d_bt_ptr + doc_id * d_bt_stride_b + safe_col,
            mask=in_bt,
            other=0,
        ).to(tl.int32)
        if D_RATIO_ONE:
            ent = tl.where(valid_s, rem_in_blk, 0)
        else:
            d_ratio = d_tpb // d_eb
            ent = tl.where(valid_s, rem_in_blk // d_ratio, 0)
        out_val = tl.where(
            in_bt & (phys_blk > 0),
            phys_blk * d_phys_stride_slots + ent,
            -1,
        )
    elif IS_PREFILL:
        out_val = tl.where(s_rel >= 0, ks_val + s_rel, -1)
    else:
        out_val = s_rel

    tl.store(out_row + idx, out_val.to(tl.int32), mask=mask)


@triton.jit(
    do_not_specialize=[
        "total_kv",
        "num_docs",
        "d_bt_stride_b",
        "d_mb",
        "d_tpb",
        "d_eb",
        "d_blk_stride_bf16",
    ]
)
def _ernie_d_attn_gather_kv_kernel(
    d_pool_bf16_ptr,
    d_bt_ptr,
    cu_kv_ptr,
    kv_out_ptr,
    total_kv,
    num_docs,
    d_bt_stride_b,
    d_mb,
    d_tpb,
    d_eb,
    d_blk_stride_bf16,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= total_kv:
        return

    lo = tl.zeros((), dtype=tl.int32)
    hi = num_docs.to(tl.int32)
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        mid_kv = tl.load(cu_kv_ptr + mid).to(tl.int64)
        if pid < mid_kv:
            hi = mid
        else:
            lo = mid
    doc_id = lo.to(tl.int64)
    s_rel = pid - tl.load(cu_kv_ptr + doc_id).to(tl.int64)

    d_ratio = d_tpb // d_eb
    col = s_rel // d_tpb
    ent = (s_rel % d_tpb) // d_ratio
    in_bt = (s_rel >= 0) & (col < d_mb)
    phys_blk = (
        tl.load(d_bt_ptr + doc_id * d_bt_stride_b + col).to(tl.int64)
        if in_bt
        else tl.zeros((), dtype=tl.int64)
    )

    c_offs = tl.arange(0, 512)
    r_offs = 512 + tl.arange(0, 64)
    out_base = kv_out_ptr + pid * 576
    if phys_blk > 0:
        src_base = d_pool_bf16_ptr + phys_blk * d_blk_stride_bf16 + ent * 576
        tl.store(out_base + c_offs, tl.load(src_base + c_offs))
        tl.store(out_base + r_offs, tl.load(src_base + r_offs))
    else:
        tl.store(out_base + c_offs, tl.zeros((512,), dtype=tl.bfloat16))
        tl.store(out_base + r_offs, tl.zeros((64,), dtype=tl.bfloat16))


@triton.jit(
    do_not_specialize=[
        "total_kv",
        "num_docs",
        "d_bt_stride_b",
        "d_bt_stride_k",
        "d_mb",
        "d_tpb",
        "d_eb",
        "d_blk_stride_bytes",
    ]
)
def _ernie_d_attn_gather_fp8_to_bf16_kv_kernel(
    d_pool_fp8_ptr,
    d_pool_f32_ptr,
    d_pool_bf16_ptr,
    d_bt_ptr,
    cu_kv_ptr,
    kv_out_ptr,
    total_kv,
    num_docs,
    d_bt_stride_b,
    d_bt_stride_k,
    d_mb,
    d_tpb,
    d_eb,
    d_blk_stride_bytes,
):
    """Fallback gather+upconvert from packed 656B FP8 D-pool to flat [total_kv, 576] BF16."""
    pid = tl.program_id(0).to(tl.int64)
    if pid >= total_kv:
        return

    lo = tl.zeros((), dtype=tl.int32)
    hi = num_docs.to(tl.int32)
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        mid_kv = tl.load(cu_kv_ptr + mid).to(tl.int64)
        if pid < mid_kv:
            hi = mid
        else:
            lo = mid
    doc_id = lo.to(tl.int64)
    s_rel = pid - tl.load(cu_kv_ptr + doc_id).to(tl.int64)

    d_ratio = d_tpb // d_eb
    col = s_rel // d_tpb
    ent = (s_rel % d_tpb) // d_ratio
    in_bt = (s_rel >= 0) & (col < d_mb)
    phys_blk = (
        tl.load(d_bt_ptr + doc_id * d_bt_stride_b + col * d_bt_stride_k).to(tl.int64)
        if in_bt
        else tl.zeros((), dtype=tl.int64)
    )

    out_base = kv_out_ptr + pid * 576
    r_offs = tl.arange(0, 64)
    c_128 = tl.arange(0, 128)
    if phys_blk > 0:
        byte_base = phys_blk * d_blk_stride_bytes + ent * 656
        for g in tl.static_range(0, 4):
            sc = tl.load(d_pool_f32_ptr + (byte_base + 512) // 4 + g)
            q_val = tl.load(d_pool_fp8_ptr + byte_base + g * 128 + c_128).to(tl.float32)
            tl.store(out_base + g * 128 + c_128, (q_val * sc).to(tl.bfloat16))
        rope_vals = tl.load(d_pool_bf16_ptr + (byte_base + 528) // 2 + r_offs)
        tl.store(out_base + 512 + r_offs, rope_vals)
    else:
        c_offs = tl.arange(0, 512)
        tl.store(out_base + c_offs, tl.zeros((512,), dtype=tl.bfloat16))
        tl.store(out_base + 512 + r_offs, tl.zeros((64,), dtype=tl.bfloat16))


@triton.jit(
    do_not_specialize=[
        "num_q",
        "indices_stride_t",
        "d_bt_stride_b",
        "d_mb",
        "d_tpb",
        "d_eb",
        "d_blk_stride_bf16",
    ]
)
def _ernie_d_attn_gather_selected_kv_kernel(
    d_pool_bf16_ptr,
    d_bt_ptr,
    doc_ids_ptr,
    indices_ptr,
    topk_len_ptr,
    selected_kv_ptr,
    num_q,
    indices_stride_t,
    d_bt_stride_b,
    d_mb,
    d_tpb,
    d_eb,
    d_blk_stride_bf16,
    K_PAD64: tl.constexpr,
):
    q_row = tl.program_id(0).to(tl.int64)
    k_idx = tl.program_id(1).to(tl.int64)
    if q_row >= num_q or k_idx >= K_PAD64:
        return

    valid_cnt = tl.load(topk_len_ptr + q_row).to(tl.int64)
    idx_addr = indices_ptr + q_row * indices_stride_t + k_idx
    if k_idx >= valid_cnt:
        tl.store(idx_addr, -1)
        return

    s_rel = tl.load(idx_addr).to(tl.int64)
    if s_rel < 0:
        tl.store(idx_addr, -1)
        return

    doc_id = tl.load(doc_ids_ptr + q_row).to(tl.int64)
    d_ratio = d_tpb // d_eb
    col = s_rel // d_tpb
    if col >= d_mb:
        tl.store(idx_addr, -1)
        return
    phys_blk = tl.load(d_bt_ptr + doc_id * d_bt_stride_b + col).to(tl.int64)
    if phys_blk <= 0:
        tl.store(idx_addr, -1)
        return

    ent = (s_rel % d_tpb) // d_ratio
    dst_slot = q_row * K_PAD64 + k_idx
    src_base = d_pool_bf16_ptr + phys_blk * d_blk_stride_bf16 + ent * 576
    dst_base = selected_kv_ptr + dst_slot * 576
    c_offs = tl.arange(0, 512)
    r_offs = 512 + tl.arange(0, 64)
    tl.store(dst_base + c_offs, tl.load(src_base + c_offs))
    tl.store(dst_base + r_offs, tl.load(src_base + r_offs))
    tl.store(idx_addr, dst_slot.to(tl.int32))


@triton.jit
def _indexer_rope_had_quant_2d_jit(
    first,
    second,
    rest,
    cos_v,
    sin_v,
    had_0_32,
    had_32_64,
    had_64_128,
    HAD_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    out_first = (first * cos_v - second * sin_v).to(tl.bfloat16)
    out_second = (second * cos_v + first * sin_v).to(tl.bfloat16)

    acc = tl.dot(out_first, had_0_32, out_dtype=tl.float32)
    acc = tl.dot(out_second, had_32_64, acc, out_dtype=tl.float32)
    acc = tl.dot(rest, had_64_128, acc, out_dtype=tl.float32)
    had_bf16 = (acc * HAD_SCALE).to(tl.bfloat16)
    f32 = had_bf16.to(tl.float32)

    absmax = tl.max(tl.abs(f32), axis=1)
    scale = tl.maximum(absmax * (1.0 / FP8_MAX), 1e-12)
    q = tl.clamp(f32 / scale[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    return q, scale


@triton.jit
def _indexer_k_branch_blocked_jit(
    idx_kw_raw_ptr,
    ln_w_ptr,
    ln_b_ptr,
    pos_ptr,
    doc_ids_ptr,
    freqs_ri_ptr,
    idx_pool_fp8_ptr,
    idx_pool_f32_ptr,
    idx_bt_ptr,
    k_fp8_out_ptr,
    k_scale_out_ptr,
    had_0_32,
    had_32_64,
    had_64_128,
    half_offs,
    tail_offs,
    d128,
    t_base,
    num_tokens,
    idx_kw_stride_t,
    rope_max_len,
    norm_eps,
    idx_bt_stride_b,
    idx_mb,
    idx_tpb,
    idx_eb,
    idx_block_stride_bytes,
    idx_entry_bytes,
    k_fp8_stride_t,
    k_scale_stride_t,
    HAD_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    WRITE_PAGED: tl.constexpr,
    EMIT_K_OUT: tl.constexpr,
):
    t_offs = t_base + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < num_tokens
    p = tl.load(pos_ptr + t_offs, mask=t_mask, other=-1).to(tl.int64)
    safe_p = tl.maximum(0, tl.minimum(p, rope_max_len - 1))
    cos_v = tl.load(
        freqs_ri_ptr + safe_p[:, None] * 64 + half_offs[None, :] * 2,
        mask=t_mask[:, None],
        other=1.0,
    )
    sin_v = tl.load(
        freqs_ri_ptr + safe_p[:, None] * 64 + half_offs[None, :] * 2 + 1,
        mask=t_mask[:, None],
        other=0.0,
    )

    kw_base = idx_kw_raw_ptr + t_offs[:, None] * idx_kw_stride_t
    xf_first = tl.load(
        kw_base + half_offs[None, :], mask=t_mask[:, None], other=0.0
    ).to(tl.float32)
    xf_second = tl.load(
        kw_base + 32 + half_offs[None, :], mask=t_mask[:, None], other=0.0
    ).to(tl.float32)
    xf_rest = tl.load(
        kw_base + 64 + tail_offs[None, :], mask=t_mask[:, None], other=0.0
    ).to(tl.float32)

    mean = (
        tl.sum(xf_first, axis=1) + tl.sum(xf_second, axis=1) + tl.sum(xf_rest, axis=1)
    ) * (1.0 / 128.0)
    sq = (
        tl.sum(xf_first * xf_first, axis=1)
        + tl.sum(xf_second * xf_second, axis=1)
        + tl.sum(xf_rest * xf_rest, axis=1)
    ) * (1.0 / 128.0)
    rstd = tl.rsqrt(tl.maximum(sq - mean * mean, 0.0) + norm_eps)

    w_first = tl.load(ln_w_ptr + half_offs).to(tl.float32)[None, :]
    b_first = tl.load(ln_b_ptr + half_offs).to(tl.float32)[None, :]
    w_second = tl.load(ln_w_ptr + 32 + half_offs).to(tl.float32)[None, :]
    b_second = tl.load(ln_b_ptr + 32 + half_offs).to(tl.float32)[None, :]
    w_rest = tl.load(ln_w_ptr + 64 + tail_offs).to(tl.float32)[None, :]
    b_rest = tl.load(ln_b_ptr + 64 + tail_offs).to(tl.float32)[None, :]

    k_ln_first = (
        ((xf_first - mean[:, None]) * rstd[:, None] * w_first + b_first)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    k_ln_second = (
        ((xf_second - mean[:, None]) * rstd[:, None] * w_second + b_second)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    k_rest = ((xf_rest - mean[:, None]) * rstd[:, None] * w_rest + b_rest).to(
        tl.bfloat16
    )

    k_q, k_scale = _indexer_rope_had_quant_2d_jit(
        k_ln_first,
        k_ln_second,
        k_rest,
        cos_v,
        sin_v,
        had_0_32,
        had_32_64,
        had_64_128,
        HAD_SCALE=HAD_SCALE,
        FP8_MAX=FP8_MAX,
    )

    if EMIT_K_OUT:
        tl.store(
            k_fp8_out_ptr + t_offs[:, None] * k_fp8_stride_t + d128[None, :],
            k_q,
            mask=t_mask[:, None],
        )
        tl.store(k_scale_out_ptr + t_offs * k_scale_stride_t, k_scale, mask=t_mask)

    if WRITE_PAGED:
        doc_ids = tl.load(doc_ids_ptr + t_offs, mask=t_mask, other=0).to(tl.int64)
        cols = p // idx_tpb
        col_ok = t_mask & (p >= 0) & (cols < idx_mb)
        phys_blks = tl.load(
            idx_bt_ptr + doc_ids * idx_bt_stride_b + tl.where(col_ok, cols, 0),
            mask=col_ok,
            other=0,
        ).to(tl.int64)
        write_ok = col_ok & (phys_blks > 0)
        idx_ratio = idx_tpb // idx_eb
        ents = (p % idx_tpb) // idx_ratio
        is_sp64 = (idx_eb >= 64) & ((idx_eb % 64) == 0) & (idx_entry_bytes == 132)
        sp_eb = tl.where(is_sp64, 64, idx_eb)
        sp_idx = ents // sp_eb
        sp_ent = ents % sp_eb
        sp_base = phys_blks * idx_block_stride_bytes + sp_idx * (64 * 132)
        val_base = sp_base + sp_ent * 128
        sf_base = sp_base + sp_eb * 128 + sp_ent * 4
        tl.store(
            idx_pool_fp8_ptr + val_base[:, None] + d128[None, :],
            k_q,
            mask=write_ok[:, None],
        )
        tl.store(idx_pool_f32_ptr + (sf_base >> 2), k_scale, mask=write_ok)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "q_idx_stride_t",
        "idx_kw_stride_t",
        "rope_max_len",
        "w_total_scale",
        "idx_bt_stride_b",
        "idx_mb",
        "idx_tpb",
        "idx_eb",
        "idx_block_stride_bytes",
        "idx_entry_bytes",
        "k_fp8_stride_t",
        "k_scale_stride_t",
    ]
)
def _ernie_d_indexer_ln_rope_had_quant_cache_kernel(
    q_idx_raw_ptr,
    idx_kw_raw_ptr,
    ln_w_ptr,
    ln_b_ptr,
    pos_ptr,
    doc_ids_ptr,
    freqs_ri_ptr,
    had_mat_ptr,
    q_fp8_ptr,
    w_fold_ptr,
    idx_pool_fp8_ptr,
    idx_pool_f32_ptr,
    idx_bt_ptr,
    k_fp8_out_ptr,
    k_scale_out_ptr,
    num_tokens,
    q_idx_stride_t,
    idx_kw_stride_t,
    rope_max_len,
    norm_eps,
    w_total_scale,
    idx_bt_stride_b,
    idx_mb,
    idx_tpb,
    idx_eb,
    idx_block_stride_bytes,
    idx_entry_bytes,
    k_fp8_stride_t,
    k_scale_stride_t,
    NUM_IDX_HEADS: tl.constexpr,
    HAD_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    WRITE_PAGED: tl.constexpr = True,
    EMIT_K_OUT: tl.constexpr = False,
    SKIP_K: tl.constexpr = False,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_blk = tl.program_id(1).to(tl.int64)
    if pid_t >= num_tokens:
        return

    p = tl.load(pos_ptr + pid_t).to(tl.int64)
    safe_p = tl.maximum(0, tl.minimum(p, rope_max_len - 1))
    r16 = tl.arange(0, 16).to(tl.int64)
    half_offs = tl.arange(0, 32).to(tl.int64)
    tail_offs = tl.arange(0, 64).to(tl.int64)
    d128 = tl.arange(0, 128).to(tl.int64)

    cos_v = tl.load(freqs_ri_ptr + safe_p * 64 + half_offs * 2)
    sin_v = tl.load(freqs_ri_ptr + safe_p * 64 + half_offs * 2 + 1)

    num_q_blks: tl.constexpr = (NUM_IDX_HEADS + 15) // 16
    if pid_blk < num_q_blks:
        had_0_32 = tl.load(had_mat_ptr + half_offs[:, None] * 128 + d128[None, :])
        had_32_64 = tl.load(
            had_mat_ptr + (32 + half_offs)[:, None] * 128 + d128[None, :]
        )
        had_64_128 = tl.load(
            had_mat_ptr + (64 + tail_offs)[:, None] * 128 + d128[None, :]
        )
        h_offs = pid_blk * 16 + r16
        h_mask = h_offs < NUM_IDX_HEADS
        q_base = q_idx_raw_ptr + pid_t * q_idx_stride_t + h_offs[:, None] * 128
        first = tl.load(
            q_base + half_offs[None, :], mask=h_mask[:, None], other=0.0
        ).to(tl.float32)
        second = tl.load(
            q_base + 32 + half_offs[None, :], mask=h_mask[:, None], other=0.0
        ).to(tl.float32)
        rest = tl.load(
            q_base + 64 + tail_offs[None, :], mask=h_mask[:, None], other=0.0
        ).to(tl.bfloat16)

        q_q, q_scale = _indexer_rope_had_quant_2d_jit(
            first,
            second,
            rest,
            cos_v[None, :],
            sin_v[None, :],
            had_0_32,
            had_32_64,
            had_64_128,
            HAD_SCALE=HAD_SCALE,
            FP8_MAX=FP8_MAX,
        )
        tl.store(
            q_fp8_ptr + (pid_t * NUM_IDX_HEADS + h_offs[:, None]) * 128 + d128[None, :],
            q_q,
            mask=h_mask[:, None],
        )

        w_f32 = tl.load(
            idx_kw_raw_ptr + pid_t * idx_kw_stride_t + 128 + h_offs,
            mask=h_mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            w_fold_ptr + pid_t * NUM_IDX_HEADS + h_offs,
            w_f32 * q_scale * w_total_scale,
            mask=h_mask,
        )
    elif not SKIP_K:
        if WRITE_PAGED and not EMIT_K_OUT:
            if p < 0:
                return
            doc_id = tl.load(doc_ids_ptr + pid_t).to(tl.int64)
            col = p // idx_tpb
            if col >= idx_mb:
                return
            phys_blk = tl.load(idx_bt_ptr + doc_id * idx_bt_stride_b + col).to(tl.int64)
            if phys_blk <= 0:
                return

        kw_base = idx_kw_raw_ptr + pid_t * idx_kw_stride_t
        xf_first = tl.load(kw_base + half_offs).to(tl.float32)
        xf_second = tl.load(kw_base + 32 + half_offs).to(tl.float32)
        xf_rest = tl.load(kw_base + 64 + tail_offs).to(tl.float32)
        mean = (
            tl.sum(xf_first, axis=0)
            + tl.sum(xf_second, axis=0)
            + tl.sum(xf_rest, axis=0)
        ) * (1.0 / 128.0)
        sq = (
            tl.sum(xf_first * xf_first, axis=0)
            + tl.sum(xf_second * xf_second, axis=0)
            + tl.sum(xf_rest * xf_rest, axis=0)
        ) * (1.0 / 128.0)
        rstd = tl.rsqrt(tl.maximum(sq - mean * mean, 0.0) + norm_eps)

        w_first = tl.load(ln_w_ptr + half_offs).to(tl.float32)
        b_first = tl.load(ln_b_ptr + half_offs).to(tl.float32)
        w_second = tl.load(ln_w_ptr + 32 + half_offs).to(tl.float32)
        b_second = tl.load(ln_b_ptr + 32 + half_offs).to(tl.float32)
        w_rest = tl.load(ln_w_ptr + 64 + tail_offs).to(tl.float32)
        b_rest = tl.load(ln_b_ptr + 64 + tail_offs).to(tl.float32)

        k_ln_first = (
            ((xf_first - mean) * rstd * w_first + b_first)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        k_ln_second = (
            ((xf_second - mean) * rstd * w_second + b_second)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        k_rest = ((xf_rest - mean) * rstd * w_rest + b_rest).to(tl.bfloat16)

        k_out_first = (k_ln_first * cos_v - k_ln_second * sin_v).to(tl.bfloat16)
        k_out_second = (k_ln_second * cos_v + k_ln_first * sin_v).to(tl.bfloat16)

        k_0_64 = tl.permute(
            tl.join(k_out_first.to(tl.float32), k_out_second.to(tl.float32)), (1, 0)
        ).reshape(64)
        k_128 = tl.permute(tl.join(k_0_64, k_rest.to(tl.float32)), (1, 0)).reshape(128)
        k_had_bf16 = (_had128_inline_1d(k_128) * HAD_SCALE).to(tl.bfloat16)
        k_f32 = k_had_bf16.to(tl.float32)

        k_absmax = tl.max(tl.abs(k_f32), axis=0)
        k_scale = tl.maximum(k_absmax * (1.0 / FP8_MAX), 1e-12)
        k_q = tl.clamp(k_f32 / k_scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)

        if EMIT_K_OUT:
            tl.store(k_fp8_out_ptr + pid_t * k_fp8_stride_t + d128, k_q)
            tl.store(k_scale_out_ptr + pid_t * k_scale_stride_t, k_scale)

        if WRITE_PAGED:
            if p < 0:
                return
            doc_id = tl.load(doc_ids_ptr + pid_t).to(tl.int64)
            col = p // idx_tpb
            if col >= idx_mb:
                return
            phys_blk = tl.load(idx_bt_ptr + doc_id * idx_bt_stride_b + col).to(tl.int64)
            if phys_blk <= 0:
                return
            idx_ratio = idx_tpb // idx_eb
            ent = (p % idx_tpb) // idx_ratio
            # Subpage-64 block-split layout (DeepGEMM paged-mqa compatible).
            is_sp64 = (idx_eb >= 64) & ((idx_eb % 64) == 0) & (idx_entry_bytes == 132)
            sp_eb = tl.where(is_sp64, 64, idx_eb)
            sp_idx = ent // sp_eb
            sp_ent = ent % sp_eb
            sp_base = phys_blk * idx_block_stride_bytes + sp_idx * (64 * 132)
            val_base = sp_base + sp_ent * 128
            sf_base = sp_base + sp_eb * 128 + sp_ent * 4
            tl.store(idx_pool_fp8_ptr + val_base + d128, k_q)
            tl.store(idx_pool_f32_ptr + (sf_base >> 2), k_scale)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "q_idx_stride_t",
        "idx_kw_stride_t",
        "rope_max_len",
        "idx_bt_stride_b",
        "idx_mb",
        "idx_tpb",
        "idx_eb",
        "idx_block_stride_bytes",
        "idx_entry_bytes",
        "k_fp8_stride_t",
        "k_scale_stride_t",
    ]
)
def _ernie_d_indexer_ln_rope_had_quant_cache_blocked_kernel(
    q_idx_raw_ptr,
    idx_kw_raw_ptr,
    ln_w_ptr,
    ln_b_ptr,
    pos_ptr,
    doc_ids_ptr,
    freqs_ri_ptr,
    had_mat_ptr,
    q_fp8_ptr,
    w_fold_ptr,
    idx_pool_fp8_ptr,
    idx_pool_f32_ptr,
    idx_bt_ptr,
    k_fp8_out_ptr,
    k_scale_out_ptr,
    num_tokens,
    q_idx_stride_t,
    idx_kw_stride_t,
    rope_max_len,
    norm_eps,
    w_total_scale,
    idx_bt_stride_b,
    idx_mb,
    idx_tpb,
    idx_eb,
    idx_block_stride_bytes,
    idx_entry_bytes,
    k_fp8_stride_t,
    k_scale_stride_t,
    NUM_IDX_HEADS: tl.constexpr,
    HAD_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    WRITE_PAGED: tl.constexpr = True,
    EMIT_K_OUT: tl.constexpr = False,
    SKIP_K: tl.constexpr = False,
):
    """Prefill blocked-T variant: loads hadamard_128_bf16 once per BLOCK_T tokens
    (16x fewer Hadamard loads) and batches all BLOCK_T K rows into one tl.dot."""
    pid_tb = tl.program_id(0).to(tl.int64)
    pid_blk = tl.program_id(1).to(tl.int64)
    t_base = pid_tb * BLOCK_T
    if t_base >= num_tokens:
        return

    half_offs = tl.arange(0, 32).to(tl.int64)
    tail_offs = tl.arange(0, 64).to(tl.int64)
    d128 = tl.arange(0, 128).to(tl.int64)

    had_0_32 = tl.load(had_mat_ptr + half_offs[:, None] * 128 + d128[None, :])
    had_32_64 = tl.load(had_mat_ptr + (32 + half_offs)[:, None] * 128 + d128[None, :])
    had_64_128 = tl.load(had_mat_ptr + (64 + tail_offs)[:, None] * 128 + d128[None, :])

    num_q_blks: tl.constexpr = (NUM_IDX_HEADS + 15) // 16
    if pid_blk < num_q_blks:
        r16 = tl.arange(0, 16).to(tl.int64)
        h_offs = pid_blk * 16 + r16
        h_mask = h_offs < NUM_IDX_HEADS
        for dt in range(0, BLOCK_T):
            t = t_base + dt
            if t < num_tokens:
                p = tl.load(pos_ptr + t).to(tl.int64)
                safe_p = tl.maximum(0, tl.minimum(p, rope_max_len - 1))
                cos_v = tl.load(freqs_ri_ptr + safe_p * 64 + half_offs * 2)
                sin_v = tl.load(freqs_ri_ptr + safe_p * 64 + half_offs * 2 + 1)

                q_base = q_idx_raw_ptr + t * q_idx_stride_t + h_offs[:, None] * 128
                first = tl.load(
                    q_base + half_offs[None, :], mask=h_mask[:, None], other=0.0
                ).to(tl.float32)
                second = tl.load(
                    q_base + 32 + half_offs[None, :], mask=h_mask[:, None], other=0.0
                ).to(tl.float32)
                rest = tl.load(
                    q_base + 64 + tail_offs[None, :], mask=h_mask[:, None], other=0.0
                ).to(tl.bfloat16)

                q_q, q_scale = _indexer_rope_had_quant_2d_jit(
                    first,
                    second,
                    rest,
                    cos_v[None, :],
                    sin_v[None, :],
                    had_0_32,
                    had_32_64,
                    had_64_128,
                    HAD_SCALE=HAD_SCALE,
                    FP8_MAX=FP8_MAX,
                )
                tl.store(
                    q_fp8_ptr
                    + (t * NUM_IDX_HEADS + h_offs[:, None]) * 128
                    + d128[None, :],
                    q_q,
                    mask=h_mask[:, None],
                )

                w_f32 = tl.load(
                    idx_kw_raw_ptr + t * idx_kw_stride_t + 128 + h_offs,
                    mask=h_mask,
                    other=0.0,
                ).to(tl.float32)
                tl.store(
                    w_fold_ptr + t * NUM_IDX_HEADS + h_offs,
                    w_f32 * q_scale * w_total_scale,
                    mask=h_mask,
                )
    elif not SKIP_K:
        _indexer_k_branch_blocked_jit(
            idx_kw_raw_ptr,
            ln_w_ptr,
            ln_b_ptr,
            pos_ptr,
            doc_ids_ptr,
            freqs_ri_ptr,
            idx_pool_fp8_ptr,
            idx_pool_f32_ptr,
            idx_bt_ptr,
            k_fp8_out_ptr,
            k_scale_out_ptr,
            had_0_32,
            had_32_64,
            had_64_128,
            half_offs,
            tail_offs,
            d128,
            t_base,
            num_tokens,
            idx_kw_stride_t,
            rope_max_len,
            norm_eps,
            idx_bt_stride_b,
            idx_mb,
            idx_tpb,
            idx_eb,
            idx_block_stride_bytes,
            idx_entry_bytes,
            k_fp8_stride_t,
            k_scale_stride_t,
            HAD_SCALE=HAD_SCALE,
            FP8_MAX=FP8_MAX,
            BLOCK_T=BLOCK_T,
            WRITE_PAGED=WRITE_PAGED,
            EMIT_K_OUT=EMIT_K_OUT,
        )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "q_idx_stride_t",
        "idx_kw_stride_t",
        "rope_max_len",
        "idx_bt_stride_b",
        "idx_mb",
        "idx_tpb",
        "idx_eb",
        "idx_block_stride_bytes",
        "idx_entry_bytes",
        "k_fp8_stride_t",
        "k_scale_stride_t",
    ]
)
def _ernie_d_indexer_ln_rope_had_quant_cache_flashidx_kernel(
    q_idx_raw_ptr,
    idx_kw_raw_ptr,
    ln_w_ptr,
    ln_b_ptr,
    pos_ptr,
    doc_ids_ptr,
    freqs_ri_ptr,
    had_mat_ptr,
    top_idx_ptr,
    top_gates_ptr,
    q_fp8_ptr,
    w_fold_ptr,
    idx_pool_fp8_ptr,
    idx_pool_f32_ptr,
    idx_bt_ptr,
    k_fp8_out_ptr,
    k_scale_out_ptr,
    num_tokens,
    q_idx_stride_t,
    idx_kw_stride_t,
    rope_max_len,
    norm_eps,
    w_total_scale,
    idx_bt_stride_b,
    idx_mb,
    idx_tpb,
    idx_eb,
    idx_block_stride_bytes,
    idx_entry_bytes,
    k_fp8_stride_t,
    k_scale_stride_t,
    TOPK_H: tl.constexpr,
    SUB_T: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAD_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    WRITE_PAGED: tl.constexpr = True,
    EMIT_K_OUT: tl.constexpr = False,
    SKIP_Q: tl.constexpr = False,
    SKIP_K: tl.constexpr = False,
):
    """Pre-quant FlashIndexer fused kernel: runs Q RoPE + Hadamard + FP8 quant ONLY on
    the top-TOPK_H selected heads (8x fewer Q FLOPs/HBM traffic, bit-exact parity) in
    vectorized M_TILE=64 tensor-core tiles, and caches K in the companion CTA."""
    pid_tb = tl.program_id(0).to(tl.int64)
    pid_blk = tl.program_id(1).to(tl.int64)
    t_base = pid_tb * BLOCK_T
    if t_base >= num_tokens:
        return

    half_offs = tl.arange(0, 32).to(tl.int64)
    tail_offs = tl.arange(0, 64).to(tl.int64)
    d128 = tl.arange(0, 128).to(tl.int64)

    had_0_32 = tl.load(had_mat_ptr + half_offs[:, None] * 128 + d128[None, :])
    had_32_64 = tl.load(had_mat_ptr + (32 + half_offs)[:, None] * 128 + d128[None, :])
    had_64_128 = tl.load(had_mat_ptr + (64 + tail_offs)[:, None] * 128 + d128[None, :])

    if (not SKIP_Q) and (pid_blk == 0):
        m_tile: tl.constexpr = SUB_T * TOPK_H
        row_offs = tl.arange(0, m_tile).to(tl.int64)
        t_local = row_offs // TOPK_H
        k_local = row_offs % TOPK_H
        for sub in range(0, BLOCK_T, SUB_T):
            t_offs = t_base + sub + t_local
            t_mask = t_offs < num_tokens
            h_sel = tl.load(
                top_idx_ptr + t_offs * TOPK_H + k_local,
                mask=t_mask,
                other=0,
            ).to(tl.int64)
            g_sel = tl.load(
                top_gates_ptr + t_offs * TOPK_H + k_local,
                mask=t_mask,
                other=0.0,
            ).to(tl.float32)
            p = tl.load(pos_ptr + t_offs, mask=t_mask, other=0).to(tl.int64)
            safe_p = tl.maximum(0, tl.minimum(p, rope_max_len - 1))
            cos_v = tl.load(
                freqs_ri_ptr + safe_p[:, None] * 64 + half_offs[None, :] * 2,
                mask=t_mask[:, None],
                other=1.0,
            )
            sin_v = tl.load(
                freqs_ri_ptr + safe_p[:, None] * 64 + half_offs[None, :] * 2 + 1,
                mask=t_mask[:, None],
                other=0.0,
            )

            q_base = (
                q_idx_raw_ptr + t_offs[:, None] * q_idx_stride_t + h_sel[:, None] * 128
            )
            first = tl.load(
                q_base + half_offs[None, :], mask=t_mask[:, None], other=0.0
            ).to(tl.float32)
            second = tl.load(
                q_base + 32 + half_offs[None, :], mask=t_mask[:, None], other=0.0
            ).to(tl.float32)
            rest = tl.load(
                q_base + 64 + tail_offs[None, :], mask=t_mask[:, None], other=0.0
            ).to(tl.bfloat16)

            q_q, q_scale = _indexer_rope_had_quant_2d_jit(
                first,
                second,
                rest,
                cos_v,
                sin_v,
                had_0_32,
                had_32_64,
                had_64_128,
                HAD_SCALE=HAD_SCALE,
                FP8_MAX=FP8_MAX,
            )
            tl.store(
                q_fp8_ptr
                + (t_offs[:, None] * TOPK_H + k_local[:, None]) * 128
                + d128[None, :],
                q_q,
                mask=t_mask[:, None],
            )

            w_f32 = tl.load(
                idx_kw_raw_ptr + t_offs * idx_kw_stride_t + 128 + h_sel,
                mask=t_mask,
                other=0.0,
            ).to(tl.float32)
            tl.store(
                w_fold_ptr + t_offs * TOPK_H + k_local,
                (w_f32 * q_scale * w_total_scale) * g_sel,
                mask=t_mask,
            )
    elif not SKIP_K:
        _indexer_k_branch_blocked_jit(
            idx_kw_raw_ptr,
            ln_w_ptr,
            ln_b_ptr,
            pos_ptr,
            doc_ids_ptr,
            freqs_ri_ptr,
            idx_pool_fp8_ptr,
            idx_pool_f32_ptr,
            idx_bt_ptr,
            k_fp8_out_ptr,
            k_scale_out_ptr,
            had_0_32,
            had_32_64,
            had_64_128,
            half_offs,
            tail_offs,
            d128,
            t_base,
            num_tokens,
            idx_kw_stride_t,
            rope_max_len,
            norm_eps,
            idx_bt_stride_b,
            idx_mb,
            idx_tpb,
            idx_eb,
            idx_block_stride_bytes,
            idx_entry_bytes,
            k_fp8_stride_t,
            k_scale_stride_t,
            HAD_SCALE=HAD_SCALE,
            FP8_MAX=FP8_MAX,
            BLOCK_T=BLOCK_T,
            WRITE_PAGED=WRITE_PAGED,
            EMIT_K_OUT=EMIT_K_OUT,
        )


def ernie_d_indexer_fused_ln_rope_had_quant_cache(
    q_idx_raw: torch.Tensor,
    idx_kw_raw: torch.Tensor,
    ln_w_f32: torch.Tensor,
    ln_b_f32: torch.Tensor,
    pos_i32: torch.Tensor,
    doc_ids_i32: torch.Tensor,
    freqs_ri: torch.Tensor,
    hadamard_128_bf16: torch.Tensor,
    idx_pool_fp8: torch.Tensor,
    idx_pool_f32: torch.Tensor,
    idx_bt: torch.Tensor,
    idx_block_stride_bytes: int,
    idx_entry_bytes: int,
    idx_tpb: int,
    idx_eb: int,
    *,
    norm_eps: float = 1e-6,
    w_total_scale: float = 1.0 / 1024.0,
    num_idx_heads: Optional[int] = None,
    k_fp8_out: Optional[torch.Tensor] = None,
    k_scale_out: Optional[torch.Tensor] = None,
    write_paged: bool = True,
    flashindexer_gate_w: Optional[torch.Tensor] = None,
    flashindexer_bias: Optional[torch.Tensor] = None,
    hidden_2d: Optional[torch.Tensor] = None,
    flashindexer_topk_heads: int = 8,
    need_q_score: bool = True,
    skip_k: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused D-indexer LN + half-split RoPE + Hadamard + FP8 quant + paged cache write.

    When ``flashindexer_gate_w/bias/hidden_2d`` are provided (prefill with
    ``flashindexer_topk_heads < num_idx_heads``), top-k head selection executes
    **before** Q RoPE + Hadamard + FP8 quantization so only the selected heads
    are transformed and quantized (8x fewer Q FLOPs/HBM writes with exact parity).
    When ``need_q_score=False``, skips Q work entirely and only caches K.
    """
    num_tokens = int(q_idx_raw.shape[0])
    if num_idx_heads is None:
        if q_idx_raw.ndim == 3:
            num_idx_heads = int(q_idx_raw.shape[1])
        else:
            num_idx_heads = int(q_idx_raw.shape[1]) // 128
    num_idx_heads_i = int(num_idx_heads)
    if num_idx_heads_i not in (8, 32, 64):
        raise ValueError(
            f"num_idx_heads must be 8, 32, or 64, got {num_idx_heads_i} (q_idx_raw.shape={tuple(q_idx_raw.shape)})"
        )

    use_flashidx = (
        flashindexer_gate_w is not None
        and flashindexer_bias is not None
        and hidden_2d is not None
        and int(flashindexer_topk_heads) < num_idx_heads_i
    )
    topk_h = int(flashindexer_topk_heads) if use_flashidx else num_idx_heads_i
    if use_flashidx and topk_h not in (8, 32):
        raise ValueError(
            f"flashindexer_topk_heads must be 8 or 32 when selecting < {num_idx_heads_i} heads, got {topk_h}"
        )
    out_heads = topk_h if use_flashidx else num_idx_heads_i

    if need_q_score:
        q_fp8 = torch.empty(
            (num_tokens, out_heads, 128),
            dtype=torch.float8_e4m3fn,
            device=q_idx_raw.device,
        )
        w_fold = torch.empty(
            (num_tokens, out_heads), dtype=torch.float32, device=q_idx_raw.device
        )
    else:
        # SKIP_Q=True never reads or writes q_fp8/w_fold; 1-element expanded views
        # satisfy downstream num_idx_heads == 8 contracts with zero HBM waste.
        q_fp8 = torch.empty(
            (1, 1, 1), dtype=torch.float8_e4m3fn, device=q_idx_raw.device
        ).expand(num_tokens, 8, 128)
        w_fold = torch.empty(
            (1, 1), dtype=torch.float32, device=q_idx_raw.device
        ).expand(num_tokens, 8)
    if num_tokens == 0:
        return q_fp8, w_fold

    emit_k = (k_fp8_out is not None) and (k_scale_out is not None)
    k_fp8_arg = k_fp8_out if k_fp8_out is not None else q_fp8
    k_scale_arg = k_scale_out if k_scale_out is not None else w_fold
    k_fp8_stride_t = int(k_fp8_out.stride(0)) if k_fp8_out is not None else 128
    k_scale_stride_t = int(k_scale_out.stride(0)) if k_scale_out is not None else 1

    if not need_q_score:
        if skip_k:
            return q_fp8, w_fold
        block_t = 16
        _ernie_d_indexer_ln_rope_had_quant_cache_flashidx_kernel[
            (triton.cdiv(num_tokens, block_t), 1)
        ](
            q_idx_raw,
            idx_kw_raw,
            ln_w_f32,
            ln_b_f32,
            pos_i32,
            doc_ids_i32,
            freqs_ri,
            hadamard_128_bf16,
            pos_i32,
            w_fold,
            q_fp8,
            w_fold,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            k_fp8_arg,
            k_scale_arg,
            num_tokens,
            q_idx_raw.stride(0),
            idx_kw_raw.stride(0),
            int(freqs_ri.shape[0]),
            float(norm_eps),
            float(w_total_scale),
            idx_bt.stride(0),
            int(idx_bt.shape[1]),
            int(idx_tpb),
            int(idx_eb),
            int(idx_block_stride_bytes),
            int(idx_entry_bytes),
            k_fp8_stride_t,
            k_scale_stride_t,
            TOPK_H=8,
            SUB_T=8,
            BLOCK_T=block_t,
            HAD_SCALE=128.0**-0.5,
            FP8_MAX=FP8_E4M3_MAX,
            WRITE_PAGED=bool(write_paged),
            EMIT_K_OUT=bool(emit_k),
            SKIP_Q=True,
            num_warps=4,
        )
        return q_fp8, w_fold

    if use_flashidx and topk_h in (8, 32):
        assert (
            flashindexer_gate_w is not None
            and flashindexer_bias is not None
            and hidden_2d is not None
        )
        top_idx, top_gates = flashindexer_select_indices(
            flashindexer_gate_w,
            flashindexer_bias,
            hidden_2d,
            topk_heads=topk_h,
        )
        block_t = 16
        sub_t = max(1, 16 // topk_h)
        k_blocks = 1 if skip_k else 2
        _ernie_d_indexer_ln_rope_had_quant_cache_flashidx_kernel[
            (triton.cdiv(num_tokens, block_t), k_blocks)
        ](
            q_idx_raw,
            idx_kw_raw,
            ln_w_f32,
            ln_b_f32,
            pos_i32,
            doc_ids_i32,
            freqs_ri,
            hadamard_128_bf16,
            top_idx,
            top_gates,
            q_fp8,
            w_fold,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            k_fp8_arg,
            k_scale_arg,
            num_tokens,
            q_idx_raw.stride(0),
            idx_kw_raw.stride(0),
            int(freqs_ri.shape[0]),
            float(norm_eps),
            float(w_total_scale),
            idx_bt.stride(0),
            int(idx_bt.shape[1]),
            int(idx_tpb),
            int(idx_eb),
            int(idx_block_stride_bytes),
            int(idx_entry_bytes),
            k_fp8_stride_t,
            k_scale_stride_t,
            TOPK_H=topk_h,
            SUB_T=sub_t,
            BLOCK_T=block_t,
            HAD_SCALE=128.0**-0.5,
            FP8_MAX=FP8_E4M3_MAX,
            WRITE_PAGED=bool(write_paged) and (not bool(skip_k)),
            EMIT_K_OUT=bool(emit_k) and (not bool(skip_k)),
            SKIP_Q=False,
            SKIP_K=bool(skip_k),
            num_warps=4,
        )
        return q_fp8, w_fold

    q_fp8_full = (
        torch.empty(
            (num_tokens, num_idx_heads_i, 128),
            dtype=torch.float8_e4m3fn,
            device=q_idx_raw.device,
        )
        if use_flashidx
        else q_fp8
    )
    w_fold_full = (
        torch.empty(
            (num_tokens, num_idx_heads_i),
            dtype=torch.float32,
            device=q_idx_raw.device,
        )
        if use_flashidx
        else w_fold
    )
    num_q_blks = (num_idx_heads_i + 15) // 16
    grid_blks = num_q_blks if skip_k else (num_q_blks + 1)
    if num_tokens >= 1024:
        block_t = 16
        _ernie_d_indexer_ln_rope_had_quant_cache_blocked_kernel[
            (triton.cdiv(num_tokens, block_t), grid_blks)
        ](
            q_idx_raw,
            idx_kw_raw,
            ln_w_f32,
            ln_b_f32,
            pos_i32,
            doc_ids_i32,
            freqs_ri,
            hadamard_128_bf16,
            q_fp8_full,
            w_fold_full,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            k_fp8_arg,
            k_scale_arg,
            num_tokens,
            q_idx_raw.stride(0),
            idx_kw_raw.stride(0),
            int(freqs_ri.shape[0]),
            float(norm_eps),
            float(w_total_scale),
            idx_bt.stride(0),
            int(idx_bt.shape[1]),
            int(idx_tpb),
            int(idx_eb),
            int(idx_block_stride_bytes),
            int(idx_entry_bytes),
            k_fp8_stride_t,
            k_scale_stride_t,
            NUM_IDX_HEADS=num_idx_heads_i,
            HAD_SCALE=128.0**-0.5,
            FP8_MAX=FP8_E4M3_MAX,
            BLOCK_T=block_t,
            WRITE_PAGED=bool(write_paged) and (not bool(skip_k)),
            EMIT_K_OUT=bool(emit_k) and (not bool(skip_k)),
            SKIP_K=bool(skip_k),
            num_warps=4,
        )
    else:
        _ernie_d_indexer_ln_rope_had_quant_cache_kernel[(num_tokens, grid_blks)](
            q_idx_raw,
            idx_kw_raw,
            ln_w_f32,
            ln_b_f32,
            pos_i32,
            doc_ids_i32,
            freqs_ri,
            hadamard_128_bf16,
            q_fp8_full,
            w_fold_full,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            k_fp8_arg,
            k_scale_arg,
            num_tokens,
            q_idx_raw.stride(0),
            idx_kw_raw.stride(0),
            int(freqs_ri.shape[0]),
            float(norm_eps),
            float(w_total_scale),
            idx_bt.stride(0),
            int(idx_bt.shape[1]),
            int(idx_tpb),
            int(idx_eb),
            int(idx_block_stride_bytes),
            int(idx_entry_bytes),
            k_fp8_stride_t,
            k_scale_stride_t,
            NUM_IDX_HEADS=num_idx_heads_i,
            HAD_SCALE=128.0**-0.5,
            FP8_MAX=FP8_E4M3_MAX,
            WRITE_PAGED=bool(write_paged) and (not bool(skip_k)),
            EMIT_K_OUT=bool(emit_k) and (not bool(skip_k)),
            SKIP_K=bool(skip_k),
            num_warps=4,
        )
    if use_flashidx:
        assert (
            flashindexer_gate_w is not None
            and flashindexer_bias is not None
            and hidden_2d is not None
        )
        return flashindexer_select_heads_fused(
            q_fp8_full,
            w_fold_full,
            flashindexer_gate_w,
            flashindexer_bias,
            hidden_2d,
            topk_heads=topk_h,
        )
    return q_fp8_full, w_fold_full


@triton.jit(do_not_specialize=["num_docs"])
def _indexer_cu_diff_i32_kernel(
    cu_ptr,
    out_ptr,
    num_docs,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_docs
    cur = tl.load(cu_ptr + offs, mask=mask, other=0).to(tl.int32)
    nxt = tl.load(cu_ptr + offs + 1, mask=mask, other=0).to(tl.int32)
    tl.store(out_ptr + offs, nxt - cur, mask=mask)


def ernie_d_paged_fp8_indexer(
    q_fp8: torch.Tensor,
    w_fold: torch.Tensor,
    pos_i32: torch.Tensor,
    doc_ids_i32: torch.Tensor,
    req_seq_end_i32: torch.Tensor,
    remote_lens_i32: torch.Tensor,
    idx_pool_fp8: torch.Tensor,
    idx_pool_f32: torch.Tensor,
    idx_bt: torch.Tensor,
    idx_block_stride_bytes: int,
    idx_entry_bytes: int,
    idx_tpb: int,
    idx_eb: int,
    d_pool_bf16: torch.Tensor,
    d_bt: torch.Tensor,
    d_blk_stride_bf16: int,
    d_num_blocks: int,
    d_tpb: int,
    d_eb: int,
    *,
    is_prefill: bool,
    window_size: int = 128,
    topk: int = 2048,
    # Prefill-only arguments:
    total_d_kv: int = 0,
    max_seqlen_k: int = 0,
    cu_kv_i32: Optional[torch.Tensor] = None,
    ks_i32: Optional[torch.Tensor] = None,
    ke_i32: Optional[torch.Tensor] = None,
    force_score: bool = False,
    score_chunk_q: Optional[int] = None,
    # Decode / CUDA-graph workspace arguments:
    max_ctx_len: int = 4096,
    zero_offsets_i32: Optional[torch.Tensor] = None,
    logits_buf: Optional[torch.Tensor] = None,
    top_remote_buf: Optional[torch.Tensor] = None,
    out_indices_buf: Optional[torch.Tensor] = None,
    topk_len_buf: Optional[torch.Tensor] = None,
    selected_kv_buf: Optional[torch.Tensor] = None,
    topk_workspace_buf: Optional[torch.Tensor] = None,
    # Step-shared DeepGEMM paged MQA metadata (hoisted 6x -> 1x/step):
    batch_size: int = 0,
    q_len_per_req: int = 1,
    is_draft_prefill: bool = False,
    dg_bt_buf: Optional[torch.Tensor] = None,
    dg_bt_precomputed: Optional[torch.Tensor] = None,
    dg_schedule_precomputed: Optional[torch.Tensor] = None,
    dg_next_n_precomputed: int = 0,
    # FlashIndexer prefill head selection (unused in decode):
    flashindexer_gate_w: Optional[torch.Tensor] = None,
    flashindexer_bias: Optional[torch.Tensor] = None,
    hidden_2d: Optional[torch.Tensor] = None,
    flashindexer_topk_heads: int = 8,
    # Zero-prefix prefill bypass tensors produced directly in write kernels:
    pregathered_k_fp8: Optional[torch.Tensor] = None,
    pregathered_k_scale: Optional[torch.Tensor] = None,
    pregathered_d_kv_mla: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Paged FP8 DSA indexer returning ``(d_kv_for_mla, phys_indices_i32, topk_len_i32)``."""
    num_q = int(q_fp8.shape[0])
    num_idx_heads = int(q_fp8.shape[1])
    if num_idx_heads not in (8, 32, 64):
        raise ValueError(
            f"q_fp8 num_idx_heads must be 8, 32, or 64, got {num_idx_heads}"
        )
    device = q_fp8.device
    k_pad64 = (
        int(out_indices_buf.shape[-1])
        if out_indices_buf is not None
        else _align_sparse_k(int(topk) + int(window_size), device)
    )
    d_latent = 576
    # FP8 pool (uint8, 656 B/token container): the attention reads the pool
    # directly via flash_mla_with_kvcache — expose the flat [S_kv, 656] view
    # (d_sparse_attn's FP8 branch) instead of the bf16 gather semantics.
    d_fp8_pool = False
    d_nvfp4_pool = False
    if d_pool_bf16.dtype == torch.uint8 and d_pool_bf16.dim() == 2:
        d_entry_elems = int(d_pool_bf16.shape[1]) // max(1, int(d_eb))
        if d_entry_elems == 656:
            d_fp8_pool = True
            d_latent = 656
        elif d_entry_elems == 416:
            d_nvfp4_pool = True
    zero_copy_d_kv = (not d_nvfp4_pool) and ((int(d_blk_stride_bf16) % d_latent) == 0)

    if d_fp8_pool:
        if int(d_blk_stride_bf16) % 656 != 0:
            raise RuntimeError(
                f"ernie55-d-fp8: d_kv block stride {int(d_blk_stride_bf16)} "
                "not divisible by the 656 B container (the fp8 spec pins "
                "mla_align=False so the stride is exactly eb*656)"
            )
        if not is_prefill:
            d_phys_stride_slots = int(d_blk_stride_bf16) // 656
            total_phys_slots = max(
                1, (int(d_num_blocks) - 1) * d_phys_stride_slots + int(d_eb)
            )
            d_kv_mla = d_pool_bf16.as_strided(
                (total_phys_slots, 656),
                (656, 1),
                d_pool_bf16.storage_offset(),
            )
            zero_copy_d_kv = True
        else:
            # Prefill FP8-KV path: gather & upconvert 656 B pool -> [total_d_kv, 1, 576] BF16
            # so ernie_d_sparse_attn uses flash_mla_sparse_fwd (SM100 sparse prefill)
            # instead of flash_mla_with_kvcache (whose get_decoding_sched_meta kernel
            # fails with invalid argument above ~11.6K batch rows).
            d_phys_stride_slots = 0
            d_kv_mla = d_pool_bf16  # replaced below with [kv_alloc, 1, 576] bf16
            zero_copy_d_kv = False
    elif zero_copy_d_kv:
        d_phys_stride_slots = int(d_blk_stride_bf16) // d_latent
        total_phys_slots = max(
            1, (int(d_num_blocks) - 1) * d_phys_stride_slots + int(d_eb)
        )
        d_kv_mla = d_pool_bf16.as_strided(
            (total_phys_slots, 1, d_latent),
            (d_latent, d_latent, 1),
            d_pool_bf16.storage_offset(),
        )
    else:
        d_phys_stride_slots = 0
        d_kv_mla = d_pool_bf16  # replaced below

    out_indices = (
        out_indices_buf
        if out_indices_buf is not None
        else torch.empty((num_q, 1, k_pad64), dtype=torch.int32, device=device)
    )
    topk_len = (
        topk_len_buf
        if topk_len_buf is not None
        else torch.empty((num_q,), dtype=torch.int32, device=device)
    )
    if num_q == 0:
        d_out_dim = 576 if d_fp8_pool else d_latent
        return (
            torch.empty((0, 1, d_out_dim), dtype=torch.bfloat16, device=device),
            out_indices,
            topk_len,
        )

    block_k = 256 if k_pad64 >= 256 else (128 if k_pad64 >= 128 else 64)
    num_k_tiles = triton.cdiv(k_pad64, block_k)
    d_ratio_one = int(d_tpb) == int(d_eb)
    d_tpb_shift = _pow2_shift(int(d_tpb))

    if not is_prefill:
        ctx_cap = max(128, _align_up(int(max_ctx_len), 128))
        use_dg_paged = q_fp8.is_contiguous() and can_use_dg_paged_indexer(
            num_idx_heads,
            idx_eb,
            idx_entry_bytes,
            idx_block_stride_bytes,
            device,
        )
        if use_dg_paged:
            _, _, dg_mod = _dg_paged_mqa_symbols()
            assert dg_mod is not None
            # DeepGEMM paged + SM-scheduled MQA logits: the kernel walks the
            # pool's block table in place (no gather), splits work across
            # SMs via the live metadata schedule, and reads per-K fp32 scales
            # from the subpage-64 block-split layout.  A 256-aligned ctx_cap
            # keeps DG's internally allocated output contiguous ([num_q,
            # ctx_cap], stride == size) so downstream topk stride assumptions
            # hold.
            ctx_cap = max(256, _align_up(int(max_ctx_len), 256))
            pool_u8 = idx_pool_fp8.view(torch.uint8)
            kv_4d = pool_u8.view(-1, 64, 1, 132)
            if (
                dg_bt_precomputed is not None
                and dg_schedule_precomputed is not None
                and dg_next_n_precomputed > 0
                and num_q % dg_next_n_precomputed == 0
                and int(dg_bt_precomputed.shape[0]) == num_q // dg_next_n_precomputed
            ):
                dg_bt = dg_bt_precomputed
                schedule = dg_schedule_precomputed
                dg_next_n = int(dg_next_n_precomputed)
            else:
                dg_bt, schedule, dg_next_n = prepare_d_indexer_dg_paged_step(
                    idx_bt,
                    doc_ids_i32,
                    remote_lens_i32,
                    idx_eb,
                    batch_size=batch_size,
                    q_len_per_req=q_len_per_req,
                    is_draft_prefill=is_draft_prefill,
                    dg_bt_buf=dg_bt_buf,
                )
            dg_rows = num_q // dg_next_n
            context_lens = remote_lens_i32.view(dg_rows, dg_next_n)
            if not context_lens.is_contiguous():
                context_lens = context_lens.contiguous()
            logits = dg_mod.fp8_paged_mqa_logits(
                q_fp8.view(dg_rows, dg_next_n, num_idx_heads, 128),
                kv_4d,
                w_fold,
                context_lens,
                dg_bt,
                schedule,
                ctx_cap,
                False,
            )
        else:
            logits = (
                logits_buf
                if logits_buf is not None
                else torch.empty((num_q, ctx_cap), dtype=torch.float32, device=device)
            )
            bh_pad = max(16, triton.next_power_of_2(num_idx_heads))
            _ernie_d_paged_indexer_score_kernel[(num_q, triton.cdiv(ctx_cap, 128))](
                q_fp8,
                w_fold,
                idx_pool_fp8,
                idx_pool_f32,
                idx_bt,
                doc_ids_i32,
                remote_lens_i32,
                logits,
                num_q,
                ctx_cap,
                logits.stride(0),
                idx_bt.stride(0),
                int(idx_bt.shape[1]),
                int(idx_tpb),
                int(idx_eb),
                int(idx_block_stride_bytes),
                int(idx_entry_bytes),
                NUM_IDX_HEADS=num_idx_heads,
                BLOCK_N=128,
                BH=bh_pad,
                num_warps=4,
            )

        assert (
            zero_offsets_i32 is not None
        ), "decode ernie_d_paged_fp8_indexer requires pre-zeroed zero_offsets_i32"
        topk_i = int(topk)
        if is_sm12x(device):
            if topk_i in (512, 1024, 2048) and _RTP_DSV4_PERSISTENT_TOPK is not None:
                top_remote = (
                    top_remote_buf
                    if top_remote_buf is not None
                    else torch.empty((num_q, topk_i), dtype=torch.int32, device=device)
                )
                ws = (
                    topk_workspace_buf
                    if topk_workspace_buf is not None
                    else _get_sm120_topk_workspace(device, num_rows=num_q)
                )
                rtp_llm_ops.dsv4_persistent_topk(
                    logits,
                    remote_lens_i32,
                    top_remote,
                    ws,
                    topk_i,
                    int(logits.size(1)),
                )
            else:
                top_remote = _select_remote_topk(
                    logits,
                    zero_offsets_i32,
                    remote_lens_i32,
                    remote_lens_i32,
                    topk_i,
                    out=top_remote_buf,
                    topk_workspace=topk_workspace_buf,
                )
        elif (
            topk_i in (512, 1024, 2048)
            and int(logits.size(1)) > 0
            and _can_use_sm10x_topk_v3(device)
        ):
            top_remote = (
                top_remote_buf
                if top_remote_buf is not None
                else torch.empty((num_q, topk_i), dtype=torch.int32, device=device)
            )
            _run_sm10x_zero_offset_topk(
                logits,
                remote_lens_i32,
                top_remote,
                topk_i,
                int(logits.size(1)),
                topk_workspace=topk_workspace_buf,
            )
        elif topk_i == 2048:
            top_remote = (
                top_remote_buf
                if top_remote_buf is not None
                else torch.empty((num_q, 2048), dtype=torch.int32, device=device)
            )
            rtp_llm_ops.fast_topk_transform_ragged_fused(
                logits,
                remote_lens_i32,
                top_remote,
                zero_offsets_i32,
                zero_offsets_i32,
            )
        else:
            top_remote = _select_remote_topk(
                logits,
                zero_offsets_i32,
                remote_lens_i32,
                remote_lens_i32,
                topk_i,
                out=top_remote_buf,
            )

        _d_indexer_pack_phys_indices_kernel[(num_q, num_k_tiles)](
            top_remote,
            zero_offsets_i32,
            pos_i32,
            doc_ids_i32,
            req_seq_end_i32,
            remote_lens_i32,
            d_bt,
            out_indices,
            topk_len,
            num_q,
            int(window_size),
            top_remote.stride(0),
            out_indices.stride(0),
            d_bt.stride(0),
            int(d_bt.shape[1]),
            int(d_tpb),
            int(d_eb),
            d_phys_stride_slots,
            TOPK=topk_i,
            K_PAD64=k_pad64,
            BLOCK_K=block_k,
            HAS_KS=False,
            DIRECT_ALL_REMOTE=False,
            TRANSLATE_TO_PHYS=zero_copy_d_kv,
            IS_PREFILL=False,
            REM_IS_DOC_REL=True,
            D_RATIO_ONE=d_ratio_one,
            D_TPB_SHIFT=d_tpb_shift,
            num_warps=4,
        )
        if not zero_copy_d_kv:
            sel_kv = (
                selected_kv_buf
                if selected_kv_buf is not None
                else torch.empty(
                    (num_q * k_pad64, 1, d_latent),
                    dtype=torch.bfloat16,
                    device=device,
                )
            )
            if d_nvfp4_pool:
                gather_d_nvfp4_to_bf16(
                    d_pool_bf16,
                    d_bt,
                    doc_ids_i32,
                    sel_kv,
                    num_q,
                    out_indices.stride(0),
                    int(d_tpb),
                    int(d_eb),
                    int(d_blk_stride_bf16),
                    indices=out_indices,
                    topk_len=topk_len,
                    k_pad64=k_pad64,
                )
            else:
                _ernie_d_attn_gather_selected_kv_kernel[(num_q, k_pad64)](
                    d_pool_bf16,
                    d_bt,
                    doc_ids_i32,
                    out_indices,
                    topk_len,
                    sel_kv,
                    num_q,
                    out_indices.stride(0),
                    d_bt.stride(0),
                    int(d_bt.shape[1]),
                    int(d_tpb),
                    int(d_eb),
                    int(d_blk_stride_bf16),
                    K_PAD64=k_pad64,
                    num_warps=2,
                )
            d_kv_mla = sel_kv
        return d_kv_mla, out_indices, topk_len

    # Prefill path
    assert cu_kv_i32 is not None and ks_i32 is not None and ke_i32 is not None
    num_docs = int(cu_kv_i32.numel()) - 1
    need_score = (int(max_seqlen_k) > int(topk) + int(window_size)) or bool(force_score)

    rem_is_doc_rel = False
    if need_score and int(total_d_kv) > 0:
        total_d_kv_i = int(total_d_kv)
        use_pregathered_k = (
            pregathered_k_fp8 is not None
            and pregathered_k_scale is not None
            and tuple(pregathered_k_fp8.shape) == (total_d_kv_i, 128)
            and pregathered_k_fp8.dtype == torch.float8_e4m3fn
            and pregathered_k_fp8.is_contiguous()
            and int(pregathered_k_scale.ndim) == 1
            and int(pregathered_k_scale.shape[0]) >= total_d_kv_i
            and pregathered_k_scale.dtype == torch.float32
            and pregathered_k_scale.is_contiguous()
        )
        if use_pregathered_k:
            assert pregathered_k_fp8 is not None and pregathered_k_scale is not None
            k_fp8 = pregathered_k_fp8
            k_scale = pregathered_k_scale[:total_d_kv_i]
            k_scale_aligned = None
        else:
            aligned_kv = _align_up(total_d_kv_i, 4)
            k_fp8 = torch.empty(
                (total_d_kv_i, 128), dtype=torch.float8_e4m3fn, device=device
            )
            k_scale_aligned = torch.empty(
                (aligned_kv,), dtype=torch.float32, device=device
            )
            _ernie_d_indexer_gather_k_kernel[(triton.cdiv(aligned_kv, 32),)](
                idx_pool_fp8,
                idx_pool_f32,
                idx_bt,
                cu_kv_i32,
                k_fp8,
                k_scale_aligned,
                total_d_kv_i,
                aligned_kv,
                num_docs,
                idx_bt.stride(0),
                int(idx_bt.shape[1]),
                int(idx_tpb),
                int(idx_eb),
                int(idx_block_stride_bytes),
                int(idx_entry_bytes),
                SINGLE_DOC=(num_docs == 1),
                BLOCK_R=32,
                num_warps=4,
            )
            k_scale = k_scale_aligned[:total_d_kv_i]
        q_score, w_score = q_fp8, w_fold
        if (
            flashindexer_gate_w is not None
            and flashindexer_bias is not None
            and hidden_2d is not None
            and int(flashindexer_topk_heads) < num_idx_heads
        ):
            q_score, w_score = flashindexer_select_heads_fused(
                q_fp8,
                w_fold,
                flashindexer_gate_w,
                flashindexer_bias,
                hidden_2d,
                topk_heads=int(flashindexer_topk_heads),
            )
        top_remote, rem_is_doc_rel = _score_and_select_remote_topk_impl(
            q_score,
            k_fp8,
            k_scale,
            w_score,
            ks_i32,
            ke_i32,
            remote_lens_i32,
            int(topk),
            score_chunk_q=score_chunk_q,
            ks_is_zero=(num_docs == 1),
            max_doc_kv=int(max_seqlen_k),
            allow_doc_relative=True,
        )
        del k_fp8, k_scale, q_score, w_score
        if k_scale_aligned is not None:
            del k_scale_aligned
        top_remote_stride = top_remote.stride(0)
        direct_all_remote = False
    else:
        top_remote = ks_i32
        top_remote_stride = 0
        direct_all_remote = True

    if not zero_copy_d_kv:
        kv_alloc = max(int(total_d_kv), 1)
        d_out_dim = 576 if d_fp8_pool else d_latent
        if (
            pregathered_d_kv_mla is not None
            and int(total_d_kv) > 0
            and int(pregathered_d_kv_mla.ndim) == 3
            and int(pregathered_d_kv_mla.shape[0]) >= int(total_d_kv)
            and tuple(pregathered_d_kv_mla.shape[1:]) == (1, d_out_dim)
            and pregathered_d_kv_mla.dtype == torch.bfloat16
            and pregathered_d_kv_mla.is_contiguous()
        ):
            d_kv_mla = pregathered_d_kv_mla[: int(total_d_kv)]
        else:
            d_kv_mla = torch.empty(
                (kv_alloc, 1, d_out_dim), dtype=torch.bfloat16, device=device
            )
            if int(total_d_kv) > 0:
                if d_fp8_pool:
                    can_cuda_upconvert = (
                        d_ratio_one
                        and num_docs >= 1
                        and d_bt.is_cuda
                        and d_bt.dtype == torch.int32
                        and d_bt.stride(1) == 1
                        and int(d_bt.shape[0]) >= num_docs
                        and cu_kv_i32.is_cuda
                        and cu_kv_i32.numel() == num_docs + 1
                        and int(d_num_blocks) >= 1
                        and int(d_eb) >= 1
                        and int(d_blk_stride_bf16) >= int(d_eb) * 656
                    )
                    if can_cuda_upconvert:
                        src_cache = d_pool_bf16.as_strided(
                            (int(d_num_blocks), int(d_eb), 656),
                            (int(d_blk_stride_bf16), 656, 1),
                            d_pool_bf16.storage_offset(),
                        )
                        if cu_kv_i32.dtype == torch.int32 and cu_kv_i32.is_contiguous():
                            seq_lens_kv = torch.empty(
                                (int(num_docs),),
                                dtype=torch.int32,
                                device=cu_kv_i32.device,
                            )
                            _indexer_cu_diff_i32_kernel[
                                (triton.cdiv(int(num_docs), 128),)
                            ](
                                cu_kv_i32,
                                seq_lens_kv,
                                int(num_docs),
                                BLOCK=128,
                                num_warps=2,
                            )
                            ws_starts_kv = cu_kv_i32[:-1]
                        else:
                            seq_lens_kv = (
                                (cu_kv_i32[1:] - cu_kv_i32[:-1])
                                .to(torch.int32)
                                .contiguous()
                            )
                            ws_starts_kv = cu_kv_i32[:-1].to(torch.int32).contiguous()
                        rtp_llm_ops.cp_gather_and_upconvert_fp8_kv_cache_v2(
                            src_cache,
                            d_kv_mla.view(kv_alloc, 576),
                            d_bt,
                            seq_lens_kv,
                            ws_starts_kv,
                            int(num_docs),
                            int(total_d_kv),
                        )
                    else:
                        _ernie_d_attn_gather_fp8_to_bf16_kv_kernel[(int(total_d_kv),)](
                            d_pool_bf16.view(torch.float8_e4m3fn),
                            d_pool_bf16.view(torch.float32),
                            d_pool_bf16.view(torch.bfloat16),
                            d_bt,
                            cu_kv_i32,
                            d_kv_mla,
                            int(total_d_kv),
                            num_docs,
                            d_bt.stride(0),
                            d_bt.stride(1),
                            int(d_bt.shape[1]),
                            int(d_tpb),
                            int(d_eb),
                            int(d_blk_stride_bf16),
                            num_warps=4,
                        )
                elif d_nvfp4_pool:
                    gather_d_nvfp4_to_bf16(
                        d_pool_bf16,
                        d_bt,
                        cu_kv_i32,
                        d_kv_mla,
                        int(total_d_kv),
                        num_docs,
                        int(d_tpb),
                        int(d_eb),
                        int(d_blk_stride_bf16),
                    )
                else:
                    _ernie_d_attn_gather_kv_kernel[(int(total_d_kv),)](
                        d_pool_bf16,
                        d_bt,
                        cu_kv_i32,
                        d_kv_mla,
                        int(total_d_kv),
                        num_docs,
                        d_bt.stride(0),
                        int(d_bt.shape[1]),
                        int(d_tpb),
                        int(d_eb),
                        int(d_blk_stride_bf16),
                        num_warps=4,
                    )

    if num_q >= 256 and k_pad64 >= 512:
        pack_block_k = 1024 if k_pad64 >= 1024 else 512
        pack_warps = 8
    else:
        pack_block_k = block_k
        pack_warps = 4
    pack_num_k_tiles = triton.cdiv(k_pad64, pack_block_k)
    _d_indexer_pack_phys_indices_kernel[(num_q, pack_num_k_tiles)](
        top_remote,
        ks_i32,
        pos_i32,
        doc_ids_i32,
        req_seq_end_i32,
        remote_lens_i32,
        d_bt,
        out_indices,
        topk_len,
        num_q,
        int(window_size),
        top_remote_stride,
        out_indices.stride(0),
        d_bt.stride(0),
        int(d_bt.shape[1]),
        int(d_tpb),
        int(d_eb),
        d_phys_stride_slots,
        TOPK=int(topk),
        K_PAD64=k_pad64,
        BLOCK_K=pack_block_k,
        HAS_KS=(num_docs > 1),
        DIRECT_ALL_REMOTE=direct_all_remote,
        TRANSLATE_TO_PHYS=zero_copy_d_kv,
        IS_PREFILL=True,
        REM_IS_DOC_REL=rem_is_doc_rel,
        D_RATIO_ONE=d_ratio_one,
        D_TPB_SHIFT=d_tpb_shift,
        num_warps=pack_warps,
    )
    return d_kv_mla, out_indices, topk_len
