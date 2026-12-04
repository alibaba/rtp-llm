"""Build GLM54 Decode SWA page addresses in one kernel."""

import torch
import triton
import triton.language as tl


@triton.jit
def _plan(
    Table,
    Requests,
    Offsets,
    Lengths,
    Writes,
    Indices,
    Active,
    TABLE_STRIDE: tl.constexpr,
    TABLE_COL_STRIDE: tl.constexpr,
    REQUEST_STRIDE: tl.constexpr,
    OFFSET_STRIDE: tl.constexpr,
    LENGTH_STRIDE: tl.constexpr,
    PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(Requests + row * REQUEST_STRIDE)
    start = tl.load(Offsets + request * OFFSET_STRIDE)
    end = tl.load(Offsets + (request + 1) * OFFSET_STRIDE)
    length = tl.load(Lengths + request * LENGTH_STRIDE)
    position = length - (end - start) + row - start
    active = (row < end) & (position >= 0)
    page = position // PAGE_SIZE
    block = tl.load(
        Table
        + request * TABLE_STRIDE
        + tl.minimum(tl.maximum(page, 0), PAGES - 1) * TABLE_COL_STRIDE
    )
    valid = active & (page >= 0) & (page < PAGES) & (block > 0)
    # Original int32 address arithmetic is retained before the int64 write cast.
    write = block * PAGE_SIZE + position % PAGE_SIZE
    tl.store(Writes + row, tl.where(valid, write, -1).to(tl.int64))
    tl.store(Active + row, active)
    lane = tl.arange(0, BLOCK)
    local = position - (WINDOW - 1) + lane
    page = local // PAGE_SIZE
    block = tl.load(
        Table
        + request * TABLE_STRIDE
        + tl.minimum(tl.maximum(page, 0), PAGES - 1) * TABLE_COL_STRIDE,
        mask=lane < WINDOW,
        other=0,
    )
    valid = active & (local >= 0) & (page < PAGES) & (block > 0)
    index = block * PAGE_SIZE + local % PAGE_SIZE
    tl.store(
        Indices + row * WINDOW + lane, tl.where(valid, index, -1), mask=lane < WINDOW
    )


def plan_decode(table, requests, offsets, lengths, page_size, window):
    rows = requests.numel()
    writes = torch.empty(rows, dtype=torch.int64, device=table.device)
    indices = torch.empty((rows, window), dtype=torch.int32, device=table.device)
    active = torch.empty(rows, dtype=torch.bool, device=table.device)
    if rows:
        _plan[(rows,)](
            table,
            requests,
            offsets,
            lengths,
            writes,
            indices,
            active,
            table.stride(0),
            table.stride(1),
            requests.stride(0),
            offsets.stride(0),
            lengths.stride(0),
            table.shape[1],
            page_size,
            window,
            triton.next_power_of_2(window),
            num_warps=4,
        )
    return writes, indices, active


@triton.jit
def _mask_inactive_rows(
    Indices, Active, Output,
    ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr,
    ACTIVE_STRIDE: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    active = tl.load(Active + row * ACTIVE_STRIDE)
    values = tl.load(
        Indices + row * ROW_STRIDE + column * COL_STRIDE,
        mask=(column < WIDTH) & active, other=-1,
    )
    tl.store(Output + row * WIDTH + column, values, mask=column < WIDTH)


def mask_inactive_rows(indices, active):
    """Copy active index rows and fill inactive rows with -1 in one launch.

    Never modify the input: pinned groups reuse their physical index mapping
    across loop passes. Strides are retained for graph-padding views.
    """
    if indices.ndim != 2 or active.ndim != 1 or active.numel() != indices.shape[0]:
        raise ValueError("Expected one active flag per index row")
    if (
        not indices.is_cuda or indices.dtype != torch.int32
        or active.dtype != torch.bool or active.device != indices.device
    ):
        return indices.masked_fill(~active[:, None], -1)
    rows, width = indices.shape
    output = torch.empty((rows, width), dtype=indices.dtype, device=indices.device)
    if rows and width:
        _mask_inactive_rows[(rows, triton.cdiv(width, 256))](
            indices, active, output,
            indices.stride(0), indices.stride(1), active.stride(0), width, 256,
            num_warps=4,
        )
    return output
