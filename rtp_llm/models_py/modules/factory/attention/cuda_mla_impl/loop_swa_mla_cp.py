"""Assemble the two GLM loop banks for sharded CP BF16 sparse attention."""

from typing import NamedTuple

import torch
import torch.distributed as dist

_SELECTED_KV_BUFFER_BYTES = 192 * 1024**2
_SELECTED_KV_PLAN_BYTES = 16 * 1024**2
# Fit 32 fully distinct TopK=2048 queries while the separate exchange
# guard below still limits owner-skewed payloads.
_SELECTED_G_WORKSPACE_BYTES = 72 * 1024**2
MAX_SELECTED_QUERY_ROWS = 256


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
    )
    return selection.max_ask <= g_capacity and total <= _SELECTED_KV_BUFFER_BYTES


def reuse_cp_plan_fits(bytes_: int) -> bool:
    return bytes_ <= _SELECTED_KV_PLAN_BYTES


def choose_dense_cp_kv(
    selection: CpKvSelection,
    query_bound: int,
    probed_queries: int,
    row_bytes: int,
    dense_workspace_bytes: int,
    dense_remote_bytes: int,
) -> bool:
    """Fall back for a dense sampled union only when the full workspace fits."""
    if dense_workspace_bytes > _SELECTED_KV_BUFFER_BYTES:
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
    request = torch.searchsorted(padded_starts, owner_rows, right=True) - 1
    offset = owner_rows - padded_starts[request]
    page_size = packed_pages.size(1)
    block = block_table[request, offset // page_size]
    return packed_pages[block.long(), (offset % page_size).long()]


def prepare_cp_kv_selection(
    rank_major_indices: torch.Tensor,
    padded_rows_per_rank: int,
    group: dist.ProcessGroup,
) -> CpKvSelection:
    """Compact each rank's TopK, then agree on all ranks' exchange counts.

    A tiny all-gather makes the memory fit and fallback decisions identical
    on active and idle ranks. Unique IDs are sorted in owner-major order.
    """
    cp_size = dist.get_world_size(group)
    cp_rank = dist.get_rank(group)
    flat = rank_major_indices.reshape(-1).to(torch.int32)
    unique, inverse = torch.unique(
        torch.cat((flat.new_full((1,), -1), flat)), sorted=True, return_inverse=True
    )
    selected = unique[1:]
    indices = (inverse[1:].to(torch.int32) - 1).view_as(rank_major_indices)

    boundaries = torch.arange(cp_size + 1, dtype=torch.int32, device=flat.device)
    boundaries *= padded_rows_per_rank
    starts = torch.searchsorted(selected, boundaries, out_int32=True)
    ask = starts.diff()
    counts = torch.empty(cp_size * cp_size, dtype=torch.int32, device=flat.device)
    dist.all_gather_into_tensor(counts, ask, group=group)
    matrix = counts.reshape(cp_size, cp_size).tolist()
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
    shifted = (swa_indices + swa_offset).masked_fill(swa_indices < 0, -1)
    return torch.cat((global_indices, shifted), dim=1).unsqueeze(1)


def upconvert_contiguous_mla_rows(packed: torch.Tensor, target: torch.Tensor) -> None:
    """Upconvert staged pages directly into a slice of the joint workspace."""
    from rtp_llm.ops.compute_ops import rtp_llm_ops

    rows = target.size(0)
    metadata = dict(device=packed.device, dtype=torch.int32)
    table = torch.arange(packed.size(0), **metadata).unsqueeze(0)
    lengths = torch.full((1,), rows, **metadata)
    starts = torch.zeros_like(lengths)
    rtp_llm_ops.cp_gather_and_upconvert_fp8_kv_cache_v2(
        packed, target, table, lengths, starts, 1, rows
    )
