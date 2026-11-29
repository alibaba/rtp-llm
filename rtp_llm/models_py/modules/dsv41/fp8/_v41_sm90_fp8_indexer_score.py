"""SM90 DeepGEMM FP8 V4.1 indexer logits from the primary FP8 K cache."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ._indexer_q_quant_triton import indexer_q_rope_fp8_quant_fold_indexed
from ._indexer_score import _get_num_sms


@dataclass(frozen=True)
class PagedFP8Scores:
    logits: torch.Tensor
    lengths: torch.Tensor
    query_len: int
    padded_query_len: int
    token_out_idx: torch.Tensor | None = None
    compact_pages: torch.Tensor | None = None
    compact_next_n: int = 1
    actual_lengths: torch.Tensor | None = None
    subblock_mask: torch.Tensor | None = None
    compact_num_pages: torch.Tensor | None = None

    def compact_selected(self, selected: torch.Tensor) -> torch.Tensor:
        if self.compact_pages is not None:
            selected = remap_compact_topk(
                selected,
                self.compact_pages,
                self.compact_next_n,
                actual_lengths=self.actual_lengths,
                subblock_mask=self.subblock_mask,
                compact_num_pages=self.compact_num_pages,
                logits=self.logits,
            )
        if self.token_out_idx is not None:
            return selected.index_select(0, self.token_out_idx).contiguous()
        batch = selected.shape[0] // self.padded_query_len
        return selected.view(batch, self.padded_query_len, -1)[:, :self.query_len].reshape(
            batch * self.query_len, -1
        ).contiguous()


@triton.jit(do_not_specialize=["T"])
def _build_packed_pairs_kernel(
    req_ids_ptr,
    src_idx_ptr,
    pair_req_ptr,
    token_out_idx_ptr,
    T,
):
    """Group consecutive packed tokens with the same request_id into next_n=2 pairs."""
    g = 0
    t = 0
    while t < T:
        r0 = tl.load(req_ids_ptr + t)
        tl.store(pair_req_ptr + g, r0)
        tl.store(src_idx_ptr + g * 2, t)
        tl.store(token_out_idx_ptr + t, g * 2)
        if t + 1 < T:
            r1 = tl.load(req_ids_ptr + t + 1)
            if r1 == r0:
                tl.store(src_idx_ptr + g * 2 + 1, t + 1)
                tl.store(token_out_idx_ptr + t + 1, g * 2 + 1)
                t += 2
            else:
                tl.store(src_idx_ptr + g * 2 + 1, -1)
                t += 1
        else:
            tl.store(src_idx_ptr + g * 2 + 1, -1)
            t += 1
        g += 1
    while g < T:
        tl.store(pair_req_ptr + g, 0)
        tl.store(src_idx_ptr + g * 2, -1)
        tl.store(src_idx_ptr + g * 2 + 1, -1)
        g += 1


def _build_packed_pairs(request_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = request_ids.shape[0]
    device = request_ids.device
    src_idx = torch.empty((t, 2), dtype=torch.int32, device=device)
    pair_req = torch.empty((t,), dtype=torch.int32, device=device)
    token_out_idx = torch.empty((t,), dtype=torch.int32, device=device)
    _build_packed_pairs_kernel[(1,)](
        request_ids.to(torch.int32).contiguous(),
        src_idx,
        pair_req,
        token_out_idx,
        t,
        num_warps=1,
    )
    return src_idx, pair_req, token_out_idx


@triton.jit(do_not_specialize=["stride_c_row", "stride_m_row", "K_cand", "max_pages"])
def _scatter_candidate_subblocks_kernel(
    cand_ptr,
    lengths_ptr,
    subblock_full_ptr,
    stride_c_row,
    stride_m_row,
    K_cand,
    max_pages,
    BLOCK_K: tl.constexpr,
    src_idx_ptr=None,
    USE_SRC_IDX: tl.constexpr = False,
):
    q = tl.program_id(0).to(tl.int64)
    k_block = tl.program_id(1)
    seq_len = tl.load(lengths_ptr + q)
    if seq_len <= 0:
        return
    if USE_SRC_IDX:
        src = tl.load(src_idx_ptr + q).to(tl.int64)
        if src < 0:
            return
    else:
        src = q
    offs = k_block * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < K_cand
    c = tl.load(cand_ptr + src * stride_c_row + offs, mask=mask, other=-1)
    valid = mask & (c >= 0) & (c * 8 < seq_len)
    page = c // 8
    valid = valid & (page < max_pages)
    sub = c & 7
    bit = tl.where(valid, 1 << sub, 0)
    tl.atomic_or(subblock_full_ptr + q * stride_m_row + page, bit, mask=valid)


@triton.jit(
    do_not_specialize=[
        "stride_q_src",
        "stride_w_src",
        "stride_q_dst",
        "stride_w_dst",
    ]
)
def _pack_paged_qwl_kernel(
    src_idx_ptr,
    q_src_ptr,
    w_src_ptr,
    l_src_ptr,
    q_dst_ptr,
    w_dst_ptr,
    l_dst_ptr,
    sched_len_ptr,
    stride_q_src,
    stride_w_src,
    stride_q_dst,
    stride_w_dst,
    WRITE_SCHED_LEN: tl.constexpr,
):
    pair = tl.program_id(0).to(tl.int64)
    slot = tl.program_id(1).to(tl.int64)
    q_row = pair * 2 + slot
    src = tl.load(src_idx_ptr + q_row).to(tl.int64)
    valid = src >= 0

    # Copy 32 * 128 = 4096 uint8 bytes per query row in 8 chunks of 512 bytes.
    d_offs = tl.arange(0, 512)
    for c in tl.static_range(8):
        byte_offs = c * 512 + d_offs
        q_val = tl.load(q_src_ptr + src * stride_q_src + byte_offs, mask=valid, other=0)
        tl.store(q_dst_ptr + q_row * stride_q_dst + byte_offs, q_val)

    h_offs = tl.arange(0, 32)
    w_val = tl.load(w_src_ptr + src * stride_w_src + h_offs, mask=valid, other=0.0)
    tl.store(w_dst_ptr + q_row * stride_w_dst + h_offs, w_val)

    l_val = tl.load(l_src_ptr + src, mask=valid, other=0)
    tl.store(l_dst_ptr + q_row, l_val)

    if WRITE_SCHED_LEN and slot == 0:
        src1 = tl.load(src_idx_ptr + pair * 2 + 1).to(tl.int64)
        l1 = tl.load(l_src_ptr + src1, mask=(src1 >= 0), other=0)
        tl.store(sched_len_ptr + pair * 2, l_val)
        tl.store(sched_len_ptr + pair * 2 + 1, tl.maximum(l_val, l1))


@triton.jit(
    do_not_specialize=[
        "stride_full_row",
        "stride_cc_row",
        "max_pages",
        "num_chunks",
    ]
)
def _compact_count_pages_kernel(
    subblock_full_ptr,
    actual_lengths_ptr,
    chunk_counts_ptr,
    stride_full_row,
    stride_cc_row,
    max_pages,
    num_chunks,
    next_n: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pair_idx = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    q0 = pair_idx * next_n
    l0 = tl.load(actual_lengths_ptr + q0)
    if next_n == 2:
        l1 = tl.load(actual_lengths_ptr + q0 + 1)
        max_len = tl.maximum(l0, l1)
    else:
        max_len = l0
    pair_max_pages = tl.minimum(max_pages, (max_len + 63) // 64)
    if chunk * BLOCK_P >= pair_max_pages:
        tl.store(chunk_counts_ptr + pair_idx * stride_cc_row + chunk, 0)
        return
    p_offs = chunk * BLOCK_P + tl.arange(0, BLOCK_P)
    p_valid = p_offs < pair_max_pages
    m0 = tl.load(subblock_full_ptr + q0 * stride_full_row + p_offs, mask=p_valid, other=0)
    if next_n == 2:
        m1 = tl.load(subblock_full_ptr + (q0 + 1) * stride_full_row + p_offs, mask=p_valid, other=0)
        has_any = (m0 | m1) != 0
    else:
        has_any = m0 != 0
    cnt = tl.sum(has_any.to(tl.int32), axis=0)
    tl.store(chunk_counts_ptr + pair_idx * stride_cc_row + chunk, cnt)


@triton.jit(
    do_not_specialize=[
        "stride_full_row",
        "stride_bt_row",
        "stride_cp_row",
        "stride_sm_row",
        "stride_cc_row",
        "max_pages",
        "max_compact_pages",
        "num_chunks",
    ]
)
def _compact_write_pages_kernel(
    subblock_full_ptr,
    block_table_ptr,
    pair_req_ptr,
    actual_lengths_ptr,
    chunk_counts_ptr,
    compact_pages_ptr,
    compact_table_ptr,
    subblock_mask_ptr,
    compact_num_pages_ptr,
    context_lens_ptr,
    topk_lengths_ptr,
    stride_full_row,
    stride_bt_row,
    stride_cp_row,
    stride_sm_row,
    stride_cc_row,
    max_pages,
    max_compact_pages,
    num_chunks,
    next_n: tl.constexpr,
    BLOCK_P: tl.constexpr,
    CHUNK_PAD: tl.constexpr,
):
    pair_idx = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    q0 = pair_idx * next_n
    c_offs = tl.arange(0, CHUNK_PAD)
    all_cnts = tl.load(
        chunk_counts_ptr + pair_idx * stride_cc_row + c_offs,
        mask=c_offs < num_chunks,
        other=0,
    )
    if chunk == 0:
        total = tl.minimum(tl.sum(all_cnts, axis=0), max_compact_pages)
        tl.store(compact_num_pages_ptr + pair_idx, total)
        clen = total * 64
        tl.store(context_lens_ptr + q0, clen)
        l0 = tl.load(actual_lengths_ptr + q0)
        tl.store(topk_lengths_ptr + q0, tl.where(l0 > 0, clen, 0))
        if next_n == 2:
            tl.store(context_lens_ptr + q0 + 1, clen)
            l1 = tl.load(actual_lengths_ptr + q0 + 1)
            tl.store(topk_lengths_ptr + q0 + 1, tl.where(l1 > 0, clen, 0))

    my_cnt = tl.load(chunk_counts_ptr + pair_idx * stride_cc_row + chunk)
    if my_cnt == 0:
        return
    out_base = tl.sum(tl.where(c_offs < chunk, all_cnts, 0), axis=0)
    if out_base >= max_compact_pages:
        return

    req_id = tl.load(pair_req_ptr + pair_idx).to(tl.int64)
    l0 = tl.load(actual_lengths_ptr + q0)
    if next_n == 2:
        l1 = tl.load(actual_lengths_ptr + q0 + 1)
        max_len = tl.maximum(l0, l1)
    else:
        max_len = l0
    pair_max_pages = tl.minimum(max_pages, (max_len + 63) // 64)
    p_offs = chunk * BLOCK_P + tl.arange(0, BLOCK_P)
    p_valid = p_offs < pair_max_pages
    m0 = tl.load(subblock_full_ptr + q0 * stride_full_row + p_offs, mask=p_valid, other=0)
    if next_n == 2:
        m1 = tl.load(subblock_full_ptr + (q0 + 1) * stride_full_row + p_offs, mask=p_valid, other=0)
        has_any = (m0 | m1) != 0
    else:
        m1 = 0
        has_any = m0 != 0
    csum = tl.cumsum(has_any.to(tl.int32), axis=0)
    k_idx = out_base + csum - 1
    write_mask = has_any & (k_idx < max_compact_pages)
    tl.store(compact_pages_ptr + pair_idx * stride_cp_row + k_idx, p_offs, mask=write_mask)
    phys = tl.load(block_table_ptr + req_id * stride_bt_row + p_offs, mask=write_mask, other=0)
    tl.store(compact_table_ptr + pair_idx * stride_cp_row + k_idx, phys, mask=write_mask)
    tl.store(subblock_mask_ptr + q0 * stride_sm_row + k_idx, m0.to(tl.uint8), mask=write_mask)
    if next_n == 2:
        tl.store(subblock_mask_ptr + (q0 + 1) * stride_sm_row + k_idx, m1.to(tl.uint8), mask=write_mask)


@triton.jit(
    do_not_specialize=[
        "stride_l_row",
        "stride_sm_row",
        "stride_cp_row",
        "max_compact_pages",
    ]
)
def _mask_compact_logits_kernel(
    logits_ptr,
    subblock_mask_ptr,
    compact_pages_ptr,
    actual_lengths_ptr,
    compact_num_pages_ptr,
    stride_l_row,
    stride_sm_row,
    stride_cp_row,
    max_compact_pages,
    next_n: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    q = tl.program_id(0).to(tl.int64)
    t_block = tl.program_id(1)
    pair_idx = q // next_n
    num_pages = tl.load(compact_num_pages_ptr + pair_idx)
    if t_block * BLOCK_T >= num_pages * 64:
        return
    seq_len = tl.load(actual_lengths_ptr + q)
    offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    max_tokens = max_compact_pages * 64
    in_bounds = offs < max_tokens
    k = offs // 64
    in_page = offs & 63
    sub = in_page >> 3
    k_safe = tl.minimum(k, max_compact_pages - 1)
    sm = tl.load(subblock_mask_ptr + q * stride_sm_row + k_safe, mask=in_bounds, other=0).to(tl.int32)
    orig_page = tl.load(compact_pages_ptr + pair_idx * stride_cp_row + k_safe, mask=in_bounds, other=0)
    orig_pos = orig_page * 64 + in_page
    valid = in_bounds & (k < num_pages) & (((sm >> sub) & 1) != 0) & (orig_pos < seq_len)
    val = tl.load(logits_ptr + q * stride_l_row + offs, mask=in_bounds, other=-float("inf"))
    val = tl.where(valid, val, -float("inf"))
    tl.store(logits_ptr + q * stride_l_row + offs, val, mask=in_bounds)


@triton.jit(
    do_not_specialize=[
        "stride_sel_row",
        "stride_cp_row",
        "stride_sm_row",
        "stride_l_row",
        "K_topk",
    ]
)
def _remap_compact_topk_kernel(
    sel_ptr,
    compact_pages_ptr,
    out_ptr,
    actual_lengths_ptr,
    subblock_mask_ptr,
    compact_num_pages_ptr,
    logits_ptr,
    stride_sel_row,
    stride_cp_row,
    stride_sm_row,
    stride_l_row,
    K_topk,
    next_n: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_FILTER: tl.constexpr,
):
    q = tl.program_id(0).to(tl.int64)
    pair_idx = q // next_n
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K_topk
    idx = tl.load(sel_ptr + q * stride_sel_row + offs, mask=mask, other=-1)
    if HAS_FILTER:
        num_pages = tl.load(compact_num_pages_ptr + pair_idx)
        seq_len = tl.load(actual_lengths_ptr + q)
        valid = mask & (idx >= 0) & (seq_len > 0)
        k = idx // 64
        in_page = idx & 63
        sub = in_page >> 3
        in_pages = valid & (k < num_pages)
        k_safe = tl.where(in_pages, k, 0).to(tl.int64)
        sm = tl.load(subblock_mask_ptr + q * stride_sm_row + k_safe, mask=in_pages, other=0).to(tl.int32)
        orig_page = tl.load(compact_pages_ptr + pair_idx * stride_cp_row + k_safe, mask=in_pages, other=0)
        orig_pos = orig_page * 64 + in_page
        idx_safe = tl.where(in_pages, idx, 0).to(tl.int64)
        val = tl.load(logits_ptr + q * stride_l_row + idx_safe, mask=in_pages, other=float("inf"))
        logit_ok = (seq_len <= K_topk) | (tl.abs(val) < float("inf"))
        keep = in_pages & (((sm >> sub) & 1) != 0) & (orig_pos < seq_len) & logit_ok
        orig_pos = tl.where(keep, orig_pos, -1)
    else:
        valid = mask & (idx >= 0)
        k = tl.maximum(idx // 64, 0)
        orig_page = tl.load(compact_pages_ptr + pair_idx * stride_cp_row + k, mask=valid, other=0)
        orig_pos = tl.where(valid, orig_page * 64 + (idx & 63), -1)
    tl.store(out_ptr + q * stride_sel_row + offs, orig_pos, mask=mask)


def remap_compact_topk(
    selected: torch.Tensor,
    compact_pages: torch.Tensor,
    next_n: int,
    *,
    actual_lengths: torch.Tensor | None = None,
    subblock_mask: torch.Tensor | None = None,
    compact_num_pages: torch.Tensor | None = None,
    logits: torch.Tensor | None = None,
) -> torch.Tensor:
    num_q, k_topk = selected.shape
    out = torch.empty_like(selected)
    block_k = triton.next_power_of_2(k_topk)
    has_filter = (
        actual_lengths is not None
        and subblock_mask is not None
        and compact_num_pages is not None
        and logits is not None
    )
    _remap_compact_topk_kernel[(num_q,)](
        selected,
        compact_pages,
        out,
        actual_lengths if has_filter else selected,
        subblock_mask if has_filter else selected,
        compact_num_pages if has_filter else selected,
        logits if has_filter else selected,
        selected.stride(0),
        compact_pages.stride(0),
        subblock_mask.stride(0) if has_filter else 0,
        logits.stride(0) if has_filter else 0,
        k_topk,
        next_n=next_n,
        BLOCK_K=block_k,
        HAS_FILTER=has_filter,
    )
    return out


def score_paged_fp8_indexer(
    q: torch.Tensor,
    weights: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    pages: torch.Tensor,
    block_table: torch.Tensor,
    lengths: torch.Tensor,
    *,
    max_ctx_len: int,
    rope_head_dim: int,
    request_ids: torch.Tensor | None = None,
    candidate_blocks: torch.Tensor | None = None,
    candidate_size: int = 8,
    min_compact_ctx: int = 512,
) -> PagedFP8Scores:
    """Return native FP32 logits and lengths for arbitrary speculative S.

    S>1 uses two-query K reuse per request, padding one query for odd S.
    Packed verify (request_ids != None) groups consecutive same-request tokens
    into next_n=2 pairs. When candidate_blocks is provided, scores only the
    compact union of candidate 64-token pages.
    All operations are safe during CUDA graph capture.
    """
    import deep_gemm

    b, s, h, d = q.shape
    if s < 1 or h != 32 or d != 128:
        raise ValueError("unsupported V4.1 FP8 Q shape")
    if pages.dtype != torch.uint8 or pages.shape[1:] != (64, 132):
        raise ValueError("DeepGEMM FP8 indexer pages must be uint8 [P,64,132]")
    if block_table.dtype != torch.int32 or (request_ids is None and block_table.shape[0] != b):
        raise ValueError("DeepGEMM indexer table must be int32 [B,P]")
    if max_ctx_len > 64 * block_table.shape[1]:
        raise ValueError("FP8 indexer context exceeds the page table")

    lengths = lengths.to(torch.int32).contiguous().clamp(0, max_ctx_len)
    q_fp8, w_fold = indexer_q_rope_fp8_quant_fold_indexed(
        q, weights, freqs_cis, positions, rope_head_dim
    )

    token_out_idx: torch.Tensor | None = None
    src_idx_flat: torch.Tensor | None = None
    will_compact = (
        candidate_blocks is not None
        and candidate_size == 8
        and candidate_blocks.shape[1] > 0
        and min(block_table.shape[1], (1 if (request_ids is None and s == 1) else 2) * candidate_blocks.shape[1]) < block_table.shape[1]
        and min(block_table.shape[1], (1 if (request_ids is None and s == 1) else 2) * candidate_blocks.shape[1]) * 64 >= min_compact_ctx
    )
    schedule_lengths: torch.Tensor | None = None
    if request_ids is not None:
        t = b * s
        src_idx, pair_req, token_out_idx = _build_packed_pairs(request_ids.reshape(t))
        src_idx_flat = src_idx.view(-1)
        q_flat = q_fp8.reshape(t, h, d).contiguous()
        w_flat = w_fold.reshape(t, h).contiguous()
        l_flat = lengths.reshape(t).contiguous()
        next_n = 2
        rows = t
        padded_s = 2
        q_dg = torch.empty((rows, 2, h, d), dtype=q_fp8.dtype, device=q.device)
        w_dg = torch.empty((rows * 2, h), dtype=w_fold.dtype, device=q.device)
        actual_lengths = torch.empty((rows * 2,), dtype=torch.int32, device=q.device)
        if not will_compact:
            schedule_lengths = torch.empty((rows * 2,), dtype=torch.int32, device=q.device)
        _pack_paged_qwl_kernel[(rows, 2)](
            src_idx_flat,
            q_flat.view(torch.uint8),
            w_flat,
            l_flat,
            q_dg.view(torch.uint8),
            w_dg,
            actual_lengths,
            schedule_lengths if schedule_lengths is not None else actual_lengths,
            q_flat.stride(0),
            w_flat.stride(0),
            q_dg.view(rows * 2, h, d).stride(0),
            w_dg.stride(0),
            WRITE_SCHED_LEN=not will_compact,
            num_warps=4,
        )
    else:
        next_n = 1 if s == 1 else 2
        groups = (s + next_n - 1) // next_n
        padded_s = groups * next_n
        if padded_s != s:
            q_padded = torch.zeros((b, padded_s, h, d), dtype=q_fp8.dtype, device=q.device)
            w_padded = torch.zeros((b, padded_s, h), dtype=w_fold.dtype, device=q.device)
            lengths_padded = torch.zeros((b, padded_s), dtype=torch.int32, device=q.device)
            q_padded[:, :s] = q_fp8
            w_padded[:, :s] = w_fold
            lengths_padded[:, :s] = lengths
        else:
            q_padded = q_fp8
            w_padded = w_fold
            lengths_padded = lengths
        rows = b * groups
        q_dg = q_padded.view(rows, next_n, h, d)
        w_dg = w_padded.view(b * padded_s, h)
        actual_lengths = lengths_padded.contiguous().view(-1)
        pair_req = torch.arange(b, dtype=torch.int32, device=q.device).repeat_interleave(groups)

    cand_src: torch.Tensor | None = None
    use_cand_src_idx = False
    if candidate_blocks is not None and candidate_size == 8:
        k_cand = candidate_blocks.shape[1]
        if candidate_blocks.shape[0] == rows * next_n:
            cand_src = candidate_blocks
        elif request_ids is not None and candidate_blocks.shape[0] == b * s:
            cand_src = candidate_blocks
            use_cand_src_idx = True
        elif request_ids is None and padded_s != s and candidate_blocks.shape[0] == b * s:
            cand_padded = torch.full(
                (b, padded_s, k_cand), -1, dtype=candidate_blocks.dtype, device=q.device
            )
            cand_padded[:, :s] = candidate_blocks.reshape(b, s, k_cand)
            cand_src = cand_padded.view(rows * next_n, k_cand)

    compact_pages: torch.Tensor | None = None
    if (
        cand_src is not None
        and cand_src.shape[1] > 0
        and min(block_table.shape[1], next_n * cand_src.shape[1]) < block_table.shape[1]
        and min(block_table.shape[1], next_n * cand_src.shape[1]) * 64 >= min_compact_ctx
    ):
        cand_src = cand_src.to(torch.int32).contiguous()
        k_cand = cand_src.shape[1]
        max_pages = block_table.shape[1]
        max_compact_pages = min(max_pages, next_n * k_cand)
        num_q = rows * next_n
        subblock_full = torch.zeros((num_q, max_pages), dtype=torch.int32, device=q.device)
        block_k = 256
        _scatter_candidate_subblocks_kernel[(num_q, triton.cdiv(k_cand, block_k))](
            cand_src,
            actual_lengths,
            subblock_full,
            cand_src.stride(0),
            subblock_full.stride(0),
            k_cand,
            max_pages,
            BLOCK_K=block_k,
            src_idx_ptr=src_idx_flat if use_cand_src_idx else actual_lengths,
            USE_SRC_IDX=use_cand_src_idx,
        )
        compact_pages = torch.empty((rows, max_compact_pages), dtype=torch.int32, device=q.device)
        table = torch.empty((rows, max_compact_pages), dtype=torch.int32, device=q.device)
        subblock_mask = torch.empty((num_q, max_compact_pages), dtype=torch.uint8, device=q.device)
        compact_num_pages = torch.empty((rows,), dtype=torch.int32, device=q.device)
        context_lens = torch.empty((rows, next_n), dtype=torch.int32, device=q.device)
        topk_lengths = torch.empty((num_q,), dtype=torch.int32, device=q.device)
        block_p = 256
        num_chunks = triton.cdiv(max_pages, block_p)
        chunk_pad = max(64, triton.next_power_of_2(num_chunks))
        chunk_counts = torch.empty((rows, num_chunks), dtype=torch.int32, device=q.device)
        _compact_count_pages_kernel[(rows, num_chunks)](
            subblock_full,
            actual_lengths,
            chunk_counts,
            subblock_full.stride(0),
            chunk_counts.stride(0),
            max_pages=max_pages,
            num_chunks=num_chunks,
            next_n=next_n,
            BLOCK_P=block_p,
        )
        _compact_write_pages_kernel[(rows, num_chunks)](
            subblock_full,
            block_table,
            pair_req,
            actual_lengths,
            chunk_counts,
            compact_pages,
            table,
            subblock_mask,
            compact_num_pages,
            context_lens.view(-1),
            topk_lengths,
            subblock_full.stride(0),
            block_table.stride(0),
            compact_pages.stride(0),
            subblock_mask.stride(0),
            chunk_counts.stride(0),
            max_pages=max_pages,
            max_compact_pages=max_compact_pages,
            num_chunks=num_chunks,
            next_n=next_n,
            BLOCK_P=block_p,
            CHUNK_PAD=chunk_pad,
        )
        score_max_ctx = max_compact_pages * 64
        metadata = deep_gemm.get_paged_mqa_logits_metadata(
            context_lens, 64, _get_num_sms(q.device)
        )
        logits = deep_gemm.fp8_fp4_paged_mqa_logits(
            (q_dg, None), pages.unsqueeze(2), w_dg, context_lens,
            table, metadata, score_max_ctx,
        )
        _mask_compact_logits_kernel[(num_q, triton.cdiv(score_max_ctx, 512))](
            logits,
            subblock_mask,
            compact_pages,
            actual_lengths,
            compact_num_pages,
            logits.stride(0),
            subblock_mask.stride(0),
            compact_pages.stride(0),
            max_compact_pages=max_compact_pages,
            next_n=next_n,
            BLOCK_T=512,
        )
        return PagedFP8Scores(
            logits,
            topk_lengths,
            s,
            padded_s,
            token_out_idx=token_out_idx,
            compact_pages=compact_pages,
            compact_next_n=next_n,
            actual_lengths=actual_lengths,
            subblock_mask=subblock_mask,
            compact_num_pages=compact_num_pages,
        )

    if schedule_lengths is None:
        schedule_lengths = actual_lengths.clone()
        if next_n == 2:
            # SM90 metadata schedules each Q2 atom from its last query's length.
            # Cover the first query even for odd tails or nonmonotonic lengths.
            # TopK below retains the original per-query visible lengths.
            pairs = schedule_lengths.view(rows, 2)
            pairs[:, 1] = torch.maximum(pairs[:, 0], pairs[:, 1])
    context_lens = schedule_lengths.view(rows, next_n)
    table = block_table.index_select(0, pair_req.long()).contiguous()
    metadata = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens, 64, _get_num_sms(q.device)
    )
    logits = deep_gemm.fp8_fp4_paged_mqa_logits(
        (q_dg, None), pages.unsqueeze(2), w_dg, context_lens,
        table, metadata, max_ctx_len,
    )
    return PagedFP8Scores(logits, actual_lengths, s, padded_s, token_out_idx=token_out_idx)
