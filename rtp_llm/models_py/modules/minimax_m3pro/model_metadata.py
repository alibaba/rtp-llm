"""CUDA-capture-safe query metadata for MiniMax-M3Pro paged caches.

The framework supplies packed query and full-KV cumulative lengths.  Keeping
the conversion here makes the two M3Pro cache writers and sparse attention
consume one identical definition of request id, absolute position and physical
slot.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


class M3ProQueryMetadata(NamedTuple):
    batch_ids: torch.Tensor
    positions: torch.Tensor
    sequence_lengths: torch.Tensor
    slot_mapping: torch.Tensor


def build_query_metadata(
    block_table: torch.Tensor,
    cu_query_lengths: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    page_size: int,
) -> M3ProQueryMetadata:
    """Map packed queries to paged-cache slots without a host synchronization.

    Absolute positions and final per-request sequence lengths come from the
    framework's model/attention inputs.  They must not be reconstructed from a
    rank-local KV span because context parallelism can make that span differ
    from the model-global token position.
    """
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    if block_table.ndim != 2:
        raise ValueError("block_table must be rank 2")
    if block_table.shape[0] == 0 or block_table.shape[1] == 0:
        raise ValueError("block_table must contain at least one request and page")
    if cu_query_lengths.ndim != 1:
        raise ValueError("cumulative query lengths must be rank 1")
    if cu_query_lengths.shape[0] != block_table.shape[0] + 1:
        raise ValueError("cumulative lengths must contain one entry per request plus one")
    if query_positions.ndim != 1:
        raise ValueError("query_positions must be rank 1")
    if sequence_lengths.shape != (block_table.shape[0],):
        raise ValueError("sequence_lengths must contain one entry per request")
    device = block_table.device
    if (
        not block_table.is_cuda
        or not cu_query_lengths.is_cuda
        or not query_positions.is_cuda
        or not sequence_lengths.is_cuda
        or cu_query_lengths.device != device
        or query_positions.device != device
        or sequence_lengths.device != device
    ):
        raise ValueError("metadata inputs must be CUDA tensors on one device")
    if block_table.dtype not in (torch.int32, torch.int64):
        raise TypeError("block_table must be int32 or int64")
    if cu_query_lengths.dtype not in (torch.int32, torch.int64):
        raise TypeError("cu_query_lengths must be int32 or int64")
    if query_positions.dtype not in (torch.int32, torch.int64):
        raise TypeError("query_positions must be int32 or int64")
    if sequence_lengths.dtype not in (torch.int32, torch.int64):
        raise TypeError("sequence_lengths must be int32 or int64")

    num_queries = query_positions.shape[0]
    token_ids = torch.arange(num_queries, dtype=torch.int64, device=device)
    query_ends = cu_query_lengths[1:].to(torch.int64)
    batch_ids = torch.searchsorted(query_ends, token_ids, right=True)
    batch_ids = batch_ids.clamp_max(block_table.shape[0] - 1)

    positions = query_positions.to(torch.int64)

    logical_pages = torch.div(positions, page_size, rounding_mode="floor")
    in_page = positions.remainder(page_size)
    safe_pages = logical_pages.clamp(0, block_table.shape[1] - 1)
    physical_pages = block_table.to(torch.int64)[batch_ids, safe_pages]
    valid = (
        (positions >= 0)
        & (logical_pages < block_table.shape[1])
        & (physical_pages >= 0)
    )
    slots = physical_pages * page_size + in_page
    slots = torch.where(valid, slots, torch.full_like(slots, -1))

    return M3ProQueryMetadata(
        batch_ids.to(torch.int32),
        positions.to(torch.int32),
        sequence_lengths.to(torch.int32),
        slots,
    )
