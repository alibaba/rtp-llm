"""Produce the target's per-query position geometry from live device prefixes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _target_metadata(
    PREFIX,
    VISIBLE,
    COMPRESSED,
    QUERY,
    START,
    N: tl.constexpr,
    Q: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    prefix = tl.load(PREFIX + row // Q, row < N, other=0)
    visible = (prefix + row % Q + 1).to(tl.int32)
    query = (visible - 1).to(tl.int32).to(tl.int64)
    tl.store(VISIBLE + row, visible, row < N)
    tl.store(COMPRESSED + row, visible >> 2, row < N)
    tl.store(QUERY + row, query, row < N)
    tl.store(START + row, query - (query & 3), row < N)


def try_target_metadata(prefixes, query_len, ratio):
    if not (
        prefixes.is_cuda
        and torch.version.hip is None
        and torch.cuda.get_device_capability(prefixes.device) == (12, 0)
        and prefixes.dtype == torch.int32
        and prefixes.ndim == 1
        and prefixes.is_contiguous()
        and prefixes.numel() > 0
        and 1 <= query_len <= 4
        and ratio == 4
        and prefixes.numel() * query_len <= 128
    ):
        return None
    shape = (prefixes.numel(), query_len)
    visible = torch.empty(shape, device=prefixes.device, dtype=torch.int32)
    compressed = torch.empty_like(visible)
    query = torch.empty(shape, device=prefixes.device, dtype=torch.int64)
    starts = torch.empty_like(query)
    _target_metadata[(triton.cdiv(visible.numel(), 128),)](
        prefixes,
        visible,
        compressed,
        query,
        starts,
        N=visible.numel(),
        Q=query_len,
        BLOCK=128,
        num_warps=4,
    )
    return visible, compressed, query.reshape(-1), starts.reshape(-1)


@triton.jit
def _mask_paged_lengths(
    VISIBLE,
    COMPRESSED,
    TABLE,
    SECOND,
    ACTIVE,
    OUT,
    OUT_COMPRESSED,
    Q: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH2: tl.constexpr,
    ROW: tl.constexpr,
    COL: tl.constexpr,
    ROW2: tl.constexpr,
    COL2: tl.constexpr,
    BLOCK: tl.constexpr,
    BQ: tl.constexpr,
    HAS_COMPRESSED: tl.constexpr,
):
    request = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    present = tl.load(TABLE + request * ROW + col * COL, col < WIDTH, other=0) != 0
    if WIDTH2:
        present |= (
            tl.load(SECOND + request * ROW2 + col * COL2, col < WIDTH2, other=0) != 0
        )
    active = tl.max(present.to(tl.int32), 0) != 0
    step = tl.arange(0, BQ)
    offset = request * Q + step
    visible = tl.load(VISIBLE + offset, step < Q, other=0)
    tl.store(OUT + offset, tl.where(active, visible, 0), step < Q)
    if HAS_COMPRESSED:
        tl.store(ACTIVE + request, active)
        compressed = tl.load(COMPRESSED + offset, step < Q, other=0)
        tl.store(OUT_COMPRESSED + offset, tl.where(active, compressed, 0), step < Q)


def try_mask_paged_lengths(visible, table, *, second=None, compressed=None):
    """Reduce the current page tables and mask all query steps in one launch."""
    if not (
        visible.is_cuda
        and torch.version.hip is None
        and visible.dtype == torch.int32
        and visible.ndim == 2
        and visible.is_contiguous()
        and 0 < visible.shape[0] <= 128
        and 0 < visible.shape[1] <= 4
    ):
        return None
    tables = (table,) if second is None else (table, second)
    if not all(
        t.device == visible.device
        and t.dtype == torch.int32
        and t.ndim == 2
        and t.shape[0] == visible.shape[0]
        and 0 < t.shape[1] <= 1024
        for t in tables
    ):
        return None
    if compressed is not None and not (
        compressed.device == visible.device
        and compressed.dtype == visible.dtype
        and compressed.shape == visible.shape
        and compressed.is_contiguous()
    ):
        return None
    masked = torch.empty_like(visible)
    masked_compressed = torch.empty_like(compressed) if compressed is not None else None
    active = (
        torch.empty((visible.shape[0], 1), device=visible.device, dtype=torch.bool)
        if compressed is not None
        else None
    )
    other_rows, other_cols = second.stride() if second is not None else (0, 0)
    _mask_paged_lengths[(visible.shape[0],)](
        visible,
        compressed,
        table,
        second,
        active,
        masked,
        masked_compressed,
        visible.shape[1],
        table.shape[1],
        second.shape[1] if second is not None else 0,
        *table.stride(),
        other_rows,
        other_cols,
        triton.next_power_of_2(max(t.shape[1] for t in tables)),
        triton.next_power_of_2(visible.shape[1]),
        compressed is not None,
        num_warps=4,
    )
    return active, masked, masked_compressed
