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
):
    q = tl.program_id(0).to(tl.int64)
    k_block = tl.program_id(1)
    seq_len = tl.load(lengths_ptr + q)
    if seq_len <= 0:
        return
    offs = k_block * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < K_cand
    c = tl.load(cand_ptr + q * stride_c_row + offs, mask=mask, other=-1)
    valid = mask & (c >= 0) & (c * 8 < seq_len)
    page = c // 8
    valid = valid & (page < max_pages)
    sub = c & 7
    bit = tl.where(valid, 1 << sub, 0)
    tl.atomic_or(subblock_full_ptr + q * stride_m_row + page, bit, mask=valid)


@triton.jit(
    do_not_specialize=[
        "stride_full_row",
        "stride_bt_row",
        "stride_cp_row",
        "stride_sm_row",
        "max_pages",
        "max_compact_pages",
    ]
)
def _compact_candidate_pages_kernel(
    subblock_full_ptr,
    block_table_ptr,
    pair_req_ptr,
    compact_pages_ptr,
    compact_table_ptr,
    subblock_mask_ptr,
    compact_num_pages_ptr,
    stride_full_row,
    stride_bt_row,
    stride_cp_row,
    stride_sm_row,
    max_pages,
    max_compact_pages,
    next_n: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pair_idx = tl.program_id(0).to(tl.int64)
    req_id = tl.load(pair_req_ptr + pair_idx).to(tl.int64)
    q0 = pair_idx * next_n
    out_k = 0
    for p_start in tl.range(0, max_pages, BLOCK_P):
        p_offs = p_start + tl.arange(0, BLOCK_P)
        p_valid = p_offs < max_pages
        m0 = tl.load(subblock_full_ptr + q0 * stride_full_row + p_offs, mask=p_valid, other=0)
        if next_n == 2:
            m1 = tl.load(subblock_full_ptr + (q0 + 1) * stride_full_row + p_offs, mask=p_valid, other=0)
            has_any = (m0 | m1) != 0
        else:
            m1 = 0
            has_any = m0 != 0
        csum = tl.cumsum(has_any.to(tl.int32), axis=0)
        k_idx = out_k + csum - 1
        write_mask = has_any & (k_idx < max_compact_pages)
        tl.store(compact_pages_ptr + pair_idx * stride_cp_row + k_idx, p_offs, mask=write_mask)
        phys = tl.load(block_table_ptr + req_id * stride_bt_row + p_offs, mask=write_mask, other=0)
        tl.store(compact_table_ptr + pair_idx * stride_cp_row + k_idx, phys, mask=write_mask)
        tl.store(subblock_mask_ptr + q0 * stride_sm_row + k_idx, m0.to(tl.uint8), mask=write_mask)
        if next_n == 2:
            tl.store(subblock_mask_ptr + (q0 + 1) * stride_sm_row + k_idx, m1.to(tl.uint8), mask=write_mask)
        out_k += tl.sum(has_any.to(tl.int32), axis=0)
    if out_k > max_compact_pages:
        out_k = max_compact_pages
    tl.store(compact_num_pages_ptr + pair_idx, out_k)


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
    if request_ids is not None:
        t = b * s
        src_idx, pair_req, token_out_idx = _build_packed_pairs(request_ids.reshape(t))
        q_flat = q_fp8.reshape(t, h, d)
        w_flat = w_fold.reshape(t, h)
        l_flat = lengths.reshape(t)
        valid_src = src_idx >= 0
        safe_src = src_idx.clamp(min=0).long()
        q_dg = torch.where(
            valid_src[:, :, None, None],
            q_flat.view(torch.uint8)[safe_src],
            0,
        ).view(q_flat.dtype)
        w_dg = torch.where(valid_src[:, :, None], w_flat[safe_src], 0.0).view(t * 2, h)
        lengths_padded = torch.where(valid_src, l_flat[safe_src], 0)
        next_n = 2
        rows = t
        padded_s = 2
        actual_lengths = lengths_padded.contiguous().view(-1)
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

    cand_aligned: torch.Tensor | None = None
    if candidate_blocks is not None and candidate_size == 8:
        k_cand = candidate_blocks.shape[1]
        if candidate_blocks.shape[0] == rows * next_n:
            cand_aligned = candidate_blocks
        elif request_ids is not None and candidate_blocks.shape[0] == b * s:
            cand_aligned = torch.where(
                valid_src[:, :, None],
                candidate_blocks[safe_src],
                -1,
            ).reshape(rows * 2, k_cand)
        elif request_ids is None and padded_s != s and candidate_blocks.shape[0] == b * s:
            cand_padded = torch.full(
                (b, padded_s, k_cand), -1, dtype=candidate_blocks.dtype, device=q.device
            )
            cand_padded[:, :s] = candidate_blocks.reshape(b, s, k_cand)
            cand_aligned = cand_padded.view(rows * next_n, k_cand)

    compact_pages: torch.Tensor | None = None
    if (
        cand_aligned is not None
        and cand_aligned.shape[1] > 0
        and min(block_table.shape[1], next_n * cand_aligned.shape[1]) < block_table.shape[1]
        and min(block_table.shape[1], next_n * cand_aligned.shape[1]) * 64 >= min_compact_ctx
    ):
        cand_aligned = cand_aligned.to(torch.int32).contiguous()
        k_cand = cand_aligned.shape[1]
        max_pages = block_table.shape[1]
        max_compact_pages = min(max_pages, next_n * k_cand)
        num_q = rows * next_n
        subblock_full = torch.zeros((num_q, max_pages), dtype=torch.int32, device=q.device)
        block_k = 256
        _scatter_candidate_subblocks_kernel[(num_q, triton.cdiv(k_cand, block_k))](
            cand_aligned,
            actual_lengths,
            subblock_full,
            cand_aligned.stride(0),
            subblock_full.stride(0),
            k_cand,
            max_pages,
            BLOCK_K=block_k,
        )
        compact_pages = torch.empty((rows, max_compact_pages), dtype=torch.int32, device=q.device)
        table = torch.empty((rows, max_compact_pages), dtype=torch.int32, device=q.device)
        subblock_mask = torch.empty((num_q, max_compact_pages), dtype=torch.uint8, device=q.device)
        compact_num_pages = torch.empty((rows,), dtype=torch.int32, device=q.device)
        _compact_candidate_pages_kernel[(rows,)](
            subblock_full,
            block_table,
            pair_req,
            compact_pages,
            table,
            subblock_mask,
            compact_num_pages,
            subblock_full.stride(0),
            block_table.stride(0),
            compact_pages.stride(0),
            subblock_mask.stride(0),
            max_pages=max_pages,
            max_compact_pages=max_compact_pages,
            next_n=next_n,
            BLOCK_P=256,
        )
        compact_len = compact_num_pages * 64
        context_lens = compact_len.unsqueeze(1).expand(rows, next_n).contiguous()
        score_max_ctx = max_compact_pages * 64
        metadata = deep_gemm.get_paged_mqa_logits_metadata(
            context_lens, 64, _get_num_sms(q.device)
        )
        logits = deep_gemm.fp8_fp4_paged_mqa_logits(
            (q_dg, None), pages.unsqueeze(2), w_dg, context_lens,
            table, metadata, score_max_ctx,
        )
        _mask_compact_logits_kernel[(num_q, triton.cdiv(score_max_ctx, 256))](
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
            BLOCK_T=256,
        )
        topk_lengths = torch.where(actual_lengths > 0, context_lens.view(-1), 0)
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

    schedule_lengths = lengths_padded.clone()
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
