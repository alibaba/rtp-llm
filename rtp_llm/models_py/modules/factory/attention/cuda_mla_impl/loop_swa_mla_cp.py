"""Assemble the two GLM loop banks for sharded CP BF16 sparse attention."""

from functools import lru_cache
from typing import NamedTuple

import torch
import torch.distributed as dist

_SELECTED_KV_BUFFER_BYTES = 192 * 1024**2
_SELECTED_KV_PLAN_BYTES = 16 * 1024**2
# A long chunk can amortize a single all-gather over thousands of local
# queries. Bound both KV banks and the local gather scratch for this route.
_LONG_CHUNK_DENSE_KV_BYTES = 640 * 1024**2
# Fit 32 fully distinct TopK=2048 queries while the separate exchange
# guard below still limits owner-skewed payloads.
_SELECTED_G_WORKSPACE_BYTES = 72 * 1024**2
MAX_SELECTED_QUERY_ROWS = 256
_MAX_LOOKAHEAD_ENTRIES = 512 * 1024


class CpKvSelection(NamedTuple):
    indices: torch.Tensor
    rank_major_rows: torch.Tensor
    ask_sizes: list[int]
    serve_sizes: list[int]
    max_ask: int
    max_serve: int
    remote_rows: int


class CpKvExchange(NamedTuple):
    indices: torch.Tensor
    owned_rows: torch.Tensor
    ask_sizes: list[int]
    serve_sizes: list[int]


def selected_g_workspace_rows(dense_rows: int, bf16_row_bytes: int) -> int:
    return min(dense_rows, _SELECTED_G_WORKSPACE_BYTES // bf16_row_bytes)


def selected_cp_tile_fits(
    selection: CpKvSelection,
    max_routing_entries: int,
    g_capacity: int,
    packed_row_bytes: int,
    bf16_row_bytes: int,
    lookahead_bytes: int = 0,
) -> bool:
    """All ranks see the same bound before allocating payload tensors."""
    payload_and_owner_indices = (selection.max_ask + selection.max_serve) * (
        packed_row_bytes + 64
    )
    routing_bytes = 64 * max_routing_entries
    total = (
        g_capacity * bf16_row_bytes
        + payload_and_owner_indices
        + routing_bytes
        + _SELECTED_KV_PLAN_BYTES
        + lookahead_bytes
    )
    return selection.max_ask <= g_capacity and total <= _SELECTED_KV_BUFFER_BYTES


def reuse_cp_plan_fits(bytes_: int) -> bool:
    return bytes_ <= _SELECTED_KV_PLAN_BYTES


def prefer_dense_loop_history(query_bound: int, workspace_bytes: int, cp_size: int) -> bool:
    """Avoid selection traffic for four or more tiles when both banks fit."""
    budget = 896 * 1024**2 if cp_size == 8 else _LONG_CHUNK_DENSE_KV_BYTES
    return query_bound >= 4 * MAX_SELECTED_QUERY_ROWS and workspace_bytes <= budget


def choose_dense_cp_kv(
    selection: CpKvSelection,
    query_bound: int,
    probed_queries: int,
    row_bytes: int,
    dense_workspace_bytes: int,
    dense_remote_bytes: int,
    *,
    topk: int = 0,
    swa_workspace_bytes: int = 0,
) -> bool:
    """Gather history once if the projected remote traffic justifies it."""
    if dense_workspace_bytes + swa_workspace_bytes > _LONG_CHUNK_DENSE_KV_BYTES:
        return False
    if dense_workspace_bytes > _SELECTED_KV_BUFFER_BYTES:
        # The int32 inverse map alone would exceed the retained-plan budget.
        # In this regime each layer otherwise rebuilds and exchanges its tiles.
        if reuse_cp_plan_fits(query_bound * topk * 4):
            return False
    # For dense unions, one regular collective can beat variable exchanges
    # even when compressed payload is slightly smaller. Compare a projection
    # based on the first actual query tile, with a 25% exchange headroom.
    return (
        4 * selection.remote_rows * row_bytes * query_bound
        >= 3 * dense_remote_bytes * probed_queries
    )


def _read_owned_packed_rows(
    packed_pages: torch.Tensor,
    block_table: torch.Tensor,
    padded_starts: torch.Tensor,
    owner_rows: torch.Tensor,
) -> torch.Tensor:
    # Each owner row is in the padded rank-local gather coordinate space.
    # Only valid rows from the global restore map reach this lookup. In
    # particular, request padding never indexes the compact local block table.
    if packed_pages.is_cuda:
        from rtp_llm.models_py.triton_kernels.sparse_mla.cp_cache_fusion import (
            try_gather_owned_packed_rows,
        )

        outgoing = try_gather_owned_packed_rows(
            packed_pages, block_table, padded_starts, owner_rows
        )
        if outgoing is not None:
            return outgoing
    request = torch.searchsorted(padded_starts, owner_rows, right=True) - 1
    offset = owner_rows - padded_starts[request]
    page_size = packed_pages.size(1)
    block = block_table[request, offset // page_size]
    return packed_pages[block.long(), (offset % page_size).long()]


def _compact_cp_kv_indices(rank_major_indices, padded_rows_per_rank, cp_size):
    flat = rank_major_indices.reshape(-1).to(torch.int32)
    unique, inverse = torch.unique(
        torch.cat((flat.new_full((1,), -1), flat)), sorted=True, return_inverse=True
    )
    selected = unique[1:]
    indices = (inverse[1:].to(torch.int32) - 1).view_as(rank_major_indices)
    boundaries = torch.arange(cp_size + 1, dtype=torch.int32, device=flat.device)
    boundaries *= padded_rows_per_rank
    starts = torch.searchsorted(selected, boundaries, out_int32=True)
    return indices, selected, starts.diff()


def _cp_selection_from_counts(indices, selected, matrix, cp_rank):
    sender_counts = [sum(rows) for rows in matrix]
    receivers = [list(column) for column in zip(*matrix)]
    receiver_counts = [sum(rows) for rows in receivers]
    return CpKvSelection(
        indices,
        selected,
        matrix[cp_rank],
        receivers[cp_rank],
        max(sender_counts),
        max(receiver_counts),
        sum(sender_counts) - sum(row[rank] for rank, row in enumerate(matrix)),
    )


def prepare_cp_kv_selection(
    rank_major_indices: torch.Tensor,
    padded_rows_per_rank: int,
    group: dist.ProcessGroup,
) -> CpKvSelection:
    """Compact each rank's TopK and agree on counts, including on empty ranks."""
    cp_size = dist.get_world_size(group)
    cp_rank = dist.get_rank(group)
    indices, selected, ask = _compact_cp_kv_indices(
        rank_major_indices, padded_rows_per_rank, cp_size
    )
    counts = ask.new_empty(cp_size * cp_size)
    dist.all_gather_into_tensor(counts, ask, group=group)
    matrix = counts.reshape(cp_size, cp_size).tolist()
    return _cp_selection_from_counts(indices, selected, matrix, cp_rank)


def cp_kv_lookahead_bytes(query_rows: int, topk: int) -> int:
    entries = query_rows * topk
    # At most one extra int32 inverse map and one unique array with its sentinel.
    return (2 * entries + 1) * 4 if 0 < entries <= _MAX_LOOKAHEAD_ENTRIES else 0


def prepare_cp_kv_selection_pair(first, second, padded_rows_per_rank, group):
    """Share a count collective while retaining each tile's KV and memory bound."""
    cp_size = dist.get_world_size(group)
    cp_rank = dist.get_rank(group)
    first_indices, first_ids, first_ask = _compact_cp_kv_indices(
        first, padded_rows_per_rank, cp_size
    )
    next_indices, next_ids, next_ask = _compact_cp_kv_indices(
        second, padded_rows_per_rank, cp_size
    )
    asks = torch.cat((first_ask, next_ask))
    counts = asks.new_empty(cp_size * asks.numel())
    dist.all_gather_into_tensor(counts, asks, group=group)
    count_matrices = counts.view(cp_size, 2, cp_size).transpose(0, 1).tolist()
    first_counts, next_counts = count_matrices
    return (
        _cp_selection_from_counts(first_indices, first_ids, first_counts, cp_rank),
        _cp_selection_from_counts(next_indices, next_ids, next_counts, cp_rank),
    )


def prepare_cp_kv_exchange(
    selection: CpKvSelection, padded_rows_per_rank: int, group: dist.ProcessGroup
) -> CpKvExchange:
    owned = selection.rank_major_rows.new_empty(sum(selection.serve_sizes))
    dist.all_to_all_single(
        owned,
        selection.rank_major_rows.remainder(padded_rows_per_rank),
        output_split_sizes=selection.serve_sizes,
        input_split_sizes=selection.ask_sizes,
        group=group,
    )
    return CpKvExchange(
        selection.indices, owned, selection.ask_sizes, selection.serve_sizes
    )


def exchange_selected_cp_kv(
    exchange: CpKvExchange,
    packed_pages: torch.Tensor,
    block_table: torch.Tensor,
    padded_starts: torch.Tensor,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Serve the requested FP8 rows in the same order as the compact map."""
    outgoing = _read_owned_packed_rows(
        packed_pages, block_table, padded_starts, exchange.owned_rows
    )
    incoming = packed_pages.new_empty((sum(exchange.ask_sizes), packed_pages.size(-1)))
    dist.all_to_all_single(
        incoming,
        outgoing,
        output_split_sizes=exchange.ask_sizes,
        input_split_sizes=exchange.serve_sizes,
        group=group,
    )
    return incoming


def join_loop_cp_indices(
    global_indices: torch.Tensor, swa_indices: torch.Tensor, swa_offset: int
) -> torch.Tensor:
    """Offset only valid SWA rows in the appended workspace."""
    if global_indices.is_cuda:
        from rtp_llm.models_py.triton_kernels.sparse_mla.cp_cache_fusion import (
            try_join_loop_indices,
        )

        joined = try_join_loop_indices(global_indices, swa_indices, swa_offset)
        if joined is not None:
            return joined
    shifted = (swa_indices + swa_offset).masked_fill(swa_indices < 0, -1)
    return torch.cat((global_indices, shifted), dim=1).unsqueeze(1)


@lru_cache(maxsize=8)
def _linear_upconvert_metadata(
    pages: int, device: torch.device, stream: torch.cuda.Stream
):
    # The native kernel launches exactly total_tokens rows and checks that row
    # against seq_lens[0]. All staged rows belong to this single sequence, so
    # a fixed upper bound works for every tail sharing this identity page table.
    # A stream-keyed entry never races its asynchronous initialization.
    options = dict(device=device, dtype=torch.int32)
    return (
        torch.arange(pages, **options).unsqueeze(0),
        torch.full((1,), torch.iinfo(torch.int32).max, **options),
        torch.zeros((1,), **options),
    )


def upconvert_contiguous_mla_rows(packed: torch.Tensor, target: torch.Tensor) -> None:
    """Upconvert staged pages directly into a slice of the joint workspace."""
    from rtp_llm.ops.compute_ops import rtp_llm_ops

    rows = target.size(0)
    if not rows:
        return
    if (
        packed.is_cuda
        and packed.size(0) <= 4096
        and rows <= 2**31 - 1
        and not torch.cuda.is_current_stream_capturing()
    ):
        table, lengths, starts = _linear_upconvert_metadata(
            packed.size(0), packed.device, torch.cuda.current_stream(packed.device)
        )
    else:
        metadata = dict(device=packed.device, dtype=torch.int32)
        table = torch.arange(packed.size(0), **metadata).unsqueeze(0)
        lengths = torch.full((1,), rows, **metadata)
        starts = torch.zeros_like(lengths)
    rtp_llm_ops.cp_gather_and_upconvert_fp8_kv_cache_v2(
        packed, target, table, lengths, starts, 1, rows
    )
