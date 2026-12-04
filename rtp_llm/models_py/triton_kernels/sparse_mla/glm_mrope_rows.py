"""Prepare axial rotary rows directly into CUDA graph-owned storage."""

import triton as tr
import triton.language as tl


@tr.jit
def _prepare_rows(
    cache,
    positions,
    axes,
    output,
    CACHE_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    OS0: tl.constexpr,
    OS1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    axis = tl.load(axes + lane, lane < WIDTH, other=0)
    coordinate = tl.load(positions + row * PS0 + axis * PS1).to(tl.int64)
    # The caller validates coordinates. Mask invalid values here as well so
    # an asynchronous assertion cannot race an out-of-bounds cache access.
    value = tl.load(
        cache + coordinate * CS0 + lane * CS1,
        (lane < WIDTH) & (coordinate >= 0) & (coordinate < CACHE_ROWS),
        other=0,
    ).to(tl.float32)
    tl.store(output + row * OS0 + lane * OS1, value, lane < WIDTH)


def prepare_rows(cache, positions, axes, output):
    if output.size(0):
        _prepare_rows[(output.size(0),)](
            cache,
            positions,
            axes,
            output,
            cache.size(0),
            cache.size(1),
            *cache.stride(),
            *positions.stride(),
            *output.stride(),
            BLOCK=tr.next_power_of_2(cache.size(1)),
        )


@tr.jit
def _prepare_rows_checked(
    cache,
    positions,
    axes,
    output,
    valid,
    ROWS: tl.constexpr,
    CACHE_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    OS0: tl.constexpr,
    OS1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.arange(0, BLOCK)
    row, lane = offset // WIDTH, offset % WIDTH
    active = row < ROWS
    axis = tl.load(axes + lane)
    coordinate = tl.load(positions + row * PS0 + axis * PS1, active, other=0).to(
        tl.int64
    )
    inside = (coordinate >= 0) & (coordinate < CACHE_ROWS)
    value = tl.load(
        cache + coordinate * CS0 + lane * CS1,
        active & inside,
        other=0,
    ).to(tl.float32)
    tl.store(output + row * OS0 + lane * OS1, value, active)
    # Every axis occurs in the validated, positive MRoPE sections. Thus all
    # three input coordinates are checked, including axes repeated per lane.
    tl.store(valid, tl.min((inside | ~active).to(tl.int32), 0) != 0)


def prepare_rows_checked(cache, positions, axes, output, valid):
    """Single-CTA gather + bounds check for small Decode batches."""
    elements = output.size(0) * output.size(1)
    if elements > 16384:
        raise ValueError("checked rotary gather is limited to small batches")
    block = tr.next_power_of_2(max(1, elements))
    _prepare_rows_checked[(1,)](
        cache,
        positions,
        axes,
        output,
        valid,
        output.size(0),
        cache.size(0),
        cache.size(1),
        *cache.stride(),
        *positions.stride(),
        *output.stride(),
        BLOCK=block,
        num_warps=8 if block > 4096 else 4,
    )
