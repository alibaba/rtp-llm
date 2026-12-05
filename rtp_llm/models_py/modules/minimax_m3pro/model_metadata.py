"""Packed query metadata shared by MiniMax M4 Main KV and Index K."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class M3ProQueryMetadata(NamedTuple):
    batch_ids: torch.Tensor
    positions: torch.Tensor
    sequence_lengths: torch.Tensor
    main_slots: torch.Tensor
    index_slots: torch.Tensor


@triton.jit
def _cache_slots(table, request, page, position, live, width: tl.constexpr,
                 row_stride: tl.constexpr, col_stride: tl.constexpr,
                 page_size: tl.constexpr):
    page_valid = live & (position >= 0) & (page < width)
    physical = tl.load(table + request * row_stride + page * col_stride, page_valid, -1)
    slot = physical.to(tl.int64) * page_size + position % page_size
    return tl.where(page_valid & (physical >= 0), slot, -1)


@triton.jit
def _query_metadata(
    cu_query, positions, main_table, index_table, batch_ids, main_slots, index_slots,
    count, cu_stride: tl.constexpr, position_stride: tl.constexpr,
    batch: tl.constexpr, search_steps: tl.constexpr, page_size: tl.constexpr,
    main_width: tl.constexpr, main_row_stride: tl.constexpr, main_col_stride: tl.constexpr,
    index_width: tl.constexpr, index_row_stride: tl.constexpr, index_col_stride: tl.constexpr,
    block: tl.constexpr,
):
    rows = tl.program_id(0) * block + tl.arange(0, block)
    live = rows < count
    # Upper bound on query ends, clamped to the last request for padded graph rows.
    lo = tl.full((block,), 0, tl.int32)
    hi = tl.full((block,), batch - 1, tl.int32)
    for _ in tl.static_range(search_steps):
        mid = (lo + hi) // 2
        end = tl.load(cu_query + (mid + 1) * cu_stride, live, 0)
        right = rows >= end
        lo = tl.where((lo < hi) & right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    position = tl.load(positions + rows * position_stride, live, 0).to(tl.int64)
    page = position // page_size
    main = _cache_slots(main_table, lo, page, position, live, main_width,
                        main_row_stride, main_col_stride, page_size)
    index = _cache_slots(index_table, lo, page, position, live, index_width,
                         index_row_stride, index_col_stride, page_size)
    tl.store(batch_ids + rows, lo, live)
    tl.store(main_slots + rows, main, live)
    tl.store(index_slots + rows, index, live)


def build_query_metadata(
    main_table: torch.Tensor,
    index_table: torch.Tensor,
    cu_query_lengths: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    page_size: int,
) -> M3ProQueryMetadata:
    """Resolve both physical slots with one packed-query lookup per token."""
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    if main_table.ndim != 2 or index_table.ndim != 2:
        raise ValueError("block tables must be rank 2")
    batch = main_table.shape[0]
    if batch == 0 or index_table.shape[0] != batch or min(main_table.shape[1], index_table.shape[1]) <= 0:
        raise ValueError("block tables must contain the same requests and at least one page")
    if cu_query_lengths.shape != (batch + 1,):
        raise ValueError("cumulative lengths must contain one entry per request plus one")
    if query_positions.ndim != 1:
        raise ValueError("query_positions must be rank 1")
    if sequence_lengths.shape != (batch,):
        raise ValueError("sequence_lengths must contain one entry per request")

    device = main_table.device
    for tensor in (main_table, index_table, cu_query_lengths, query_positions, sequence_lengths):
        if not tensor.is_cuda or tensor.device != device:
            raise ValueError("metadata inputs must be CUDA tensors on one device")
        if tensor.dtype not in (torch.int32, torch.int64):
            raise TypeError("metadata inputs must be int32 or int64")

    count = query_positions.numel()
    batch_ids = torch.empty(count, dtype=torch.int32, device=device)
    main_slots = torch.empty(count, dtype=torch.int64, device=device)
    index_slots = torch.empty_like(main_slots)
    if count:
        _query_metadata[(triton.cdiv(count, 128),)](
            cu_query_lengths, query_positions, main_table, index_table,
            batch_ids, main_slots, index_slots, count,
            cu_query_lengths.stride(0), query_positions.stride(0),
            batch, (batch - 1).bit_length(), page_size,
            main_table.shape[1], *main_table.stride(),
            index_table.shape[1], *index_table.stride(), 128,
        )
    return M3ProQueryMetadata(
        batch_ids, query_positions.to(torch.int32), sequence_lengths.to(torch.int32),
        main_slots, index_slots,
    )
