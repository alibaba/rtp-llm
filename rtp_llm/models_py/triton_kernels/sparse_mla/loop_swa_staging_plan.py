"""Fused integer addressing for the GLM54 prefill/target-verify SWA bank."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prefix(
    Table,
    Offsets,
    Lengths,
    Prefix,
    TS: tl.constexpr,
    CS: tl.constexpr,
    OS: tl.constexpr,
    LS: tl.constexpr,
    PAGES: tl.constexpr,
    PAGE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    length = tl.load(Lengths + request * LS)
    start = tl.load(Offsets + request * OS)
    end = tl.load(Offsets + (request + 1) * OS)
    position = length - (end - start) - WIDTH + lane
    page = position // PAGE
    block = tl.load(
        Table + request * TS + tl.minimum(tl.maximum(page, 0), PAGES - 1) * CS,
        mask=lane < WIDTH,
        other=0,
    )
    valid = (position >= 0) & (page < PAGES) & (block > 0)
    slot = block * PAGE + position % PAGE
    tl.store(
        Prefix + request * WIDTH + lane, tl.where(valid, slot, -1), mask=lane < WIDTH
    )


@triton.jit
def _staging(
    Table,
    Requests,
    Offsets,
    Lengths,
    Prefix,
    Writes,
    Indices,
    Active,
    Fresh,
    TS: tl.constexpr,
    CS: tl.constexpr,
    RS: tl.constexpr,
    OS: tl.constexpr,
    LS: tl.constexpr,
    PAGES: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    REQUEST_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(Requests + row * RS)
    start = tl.load(Offsets + request * OS)
    end = tl.load(Offsets + (request + 1) * OS)
    prefix_length = tl.load(Lengths + request * LS) - (end - start)
    position = prefix_length + row - start
    active = (row < end) & (position >= 0)
    page = position // PAGE
    block = tl.load(
        Table + request * TS + tl.minimum(tl.maximum(page, 0), PAGES - 1) * CS
    )
    valid = active & (page >= 0) & (page < PAGES) & (block > 0)
    tl.store(
        Writes + row, tl.where(valid, block * PAGE + position % PAGE, -1).to(tl.int64)
    )
    tl.store(Active + row, active)
    tl.store(Fresh + row, REQUEST_COUNT * (WINDOW - 1) + row.to(tl.int64))
    lane = tl.arange(0, BLOCK)
    local = position - (WINDOW - 1) + lane
    safe = tl.minimum(tl.maximum(local - prefix_length + WINDOW - 1, 0), WINDOW - 2)
    cached = tl.load(
        Prefix + request * (WINDOW - 1) + safe, mask=lane < WINDOW, other=-1
    )
    prefix_index = tl.where(
        (cached >= 0) & (local >= 0), request * (WINDOW - 1) + safe, -1
    )
    fresh_index = REQUEST_COUNT * (WINDOW - 1) + start + local - prefix_length
    index = tl.where(local >= prefix_length, fresh_index, prefix_index)
    tl.store(
        Indices + row * WINDOW + lane, tl.where(active, index, -1), mask=lane < WINDOW
    )


def plan_staging(table, requests, offsets, lengths, page_size, window):
    rows, count = requests.numel(), table.shape[0]
    writes = torch.empty(rows, dtype=torch.int64, device=table.device)
    indices = torch.empty((rows, window), dtype=torch.int32, device=table.device)
    active = torch.empty(rows, dtype=torch.bool, device=table.device)
    prefix = torch.empty(count * (window - 1), dtype=torch.int32, device=table.device)
    fresh = torch.empty(rows, dtype=torch.int64, device=table.device)
    if count:
        _prefix[(count,)](
            table,
            offsets,
            lengths,
            prefix,
            table.stride(0),
            table.stride(1),
            offsets.stride(0),
            lengths.stride(0),
            table.shape[1],
            page_size,
            window - 1,
            triton.next_power_of_2(window - 1),
            num_warps=4,
        )
    if rows:
        _staging[(rows,)](
            table,
            requests,
            offsets,
            lengths,
            prefix,
            writes,
            indices,
            active,
            fresh,
            table.stride(0),
            table.stride(1),
            requests.stride(0),
            offsets.stride(0),
            lengths.stride(0),
            table.shape[1],
            page_size,
            window,
            count,
            triton.next_power_of_2(window),
            num_warps=4,
        )
    return writes, indices, active, prefix, fresh
