"""Fixed-shape masked stores and geometry for the model's int32 MRoPE coordinate ring."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _store(
    pool, slots, values, count: tl.constexpr, stride: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots + row, row < count, -1)
    for axis in tl.static_range(3):
        value = tl.load(values + row * stride + axis, row < count, 0)
        tl.store(pool + slot * 3 + axis, value, (row < count) & (slot >= 0))


def store_positions(pool, slots, values):
    _store[(triton.cdiv(slots.numel(), 128),)](
        pool,
        slots,
        values,
        slots.numel(),
        values.stride(0),
        BLOCK=128,
    )


@triton.jit
def _position_axis(pair, H_PAIRS: tl.constexpr, W_PAIRS: tl.constexpr):
    return tl.where(
        (pair % 3 == 1) & (pair < 3 * H_PAIRS),
        1,
        tl.where((pair % 3 == 2) & (pair < 3 * W_PAIRS), 2, 0),
    )


@triton.jit
def group_position_angle(
    pool,
    slots,
    in_current,
    current,
    frequency,
    row,
    pair,
    H_PAIRS: tl.constexpr,
    W_PAIRS: tl.constexpr,
):
    axis = _position_axis(pair, H_PAIRS, W_PAIRS)
    fresh = tl.load(in_current + row)
    slot = tl.load(slots + row)
    new = tl.load(current + row * 3 + axis, mask=fresh, other=0)
    saved = tl.load(pool + slot * 3 + axis, mask=~fresh, other=0)
    position = tl.where(fresh, new, saved).to(tl.float32)
    return position * tl.load(frequency + pair)


@triton.jit
def _store_pair_coefficients(cos, sin, row, pair, angle):
    c = libdevice.cos(angle)
    s = libdevice.sin(angle)
    tl.store(cos + row * 64 + pair, c)
    tl.store(cos + row * 64 + pair + 32, c)
    tl.store(sin + row * 64 + pair, s)
    tl.store(sin + row * 64 + pair + 32, s)


@triton.jit
def _query_position_rope(
    positions,
    frequency,
    cos,
    sin,
    STRIDE: tl.constexpr,
    H_PAIRS: tl.constexpr,
    W_PAIRS: tl.constexpr,
):
    row = tl.program_id(0)
    pair = tl.arange(0, 32)
    axis = _position_axis(pair, H_PAIRS, W_PAIRS)
    coordinate = tl.load(positions + row * STRIDE + axis).to(tl.float32)
    angle = coordinate * tl.load(frequency + pair)
    _store_pair_coefficients(cos, sin, row, pair, angle)


@triton.jit
def _group_position_rope(
    pool,
    slots,
    in_current,
    current,
    frequency,
    cos,
    sin,
    H_PAIRS: tl.constexpr,
    W_PAIRS: tl.constexpr,
):
    row = tl.program_id(0)
    pair = tl.arange(0, 32)
    angle = group_position_angle(
        pool, slots, in_current, current, frequency, row, pair, H_PAIRS, W_PAIRS
    )
    _store_pair_coefficients(cos, sin, row, pair, angle)


def query_position_rope(positions, frequency, h_pairs, w_pairs):
    rows = positions.shape[0]
    cos = torch.empty((rows, 64), dtype=torch.bfloat16, device=positions.device)
    sin = torch.empty_like(cos)
    _query_position_rope[(rows,)](
        positions,
        frequency,
        cos,
        sin,
        STRIDE=positions.stride(0),
        H_PAIRS=h_pairs,
        W_PAIRS=w_pairs,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return cos, sin


def group_position_rope(pool, slots, in_current, current, frequency, h_pairs, w_pairs):
    rows = slots.numel()
    cos = torch.empty((rows, 64), dtype=torch.bfloat16, device=pool.device)
    sin = torch.empty_like(cos)
    _group_position_rope[(rows,)](
        pool,
        slots,
        in_current,
        current,
        frequency,
        cos,
        sin,
        H_PAIRS=h_pairs,
        W_PAIRS=w_pairs,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return cos, sin


@triton.jit
def _position_geometry(
    POSITIONS,
    PREFIXES,
    CU,
    TABLE,
    REQUESTS,
    LOGICAL,
    ENDS,
    VALID,
    SLOTS,
    UNDO,
    GROUP_SLOTS,
    GROUP_CURRENT,
    CURRENT_POSITIONS,
    N: tl.constexpr,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    POOL_BLOCKS: tl.constexpr,
    PAGE: tl.constexpr,
    ROWS: tl.constexpr,
    REQUEST_BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    seq = tl.arange(0, REQUEST_BLOCK)
    cut = tl.load(CU + seq + 1, seq < BATCH, other=0)
    request = tl.minimum(
        tl.sum(
            ((row[:, None] >= cut[None, :]) & (seq[None, :] < BATCH)).to(tl.int32), 1
        ),
        BATCH - 1,
    )
    prefix = tl.load(PREFIXES + request)
    begin = tl.load(CU + request)
    finish = tl.load(CU + request + 1)
    logical = prefix + row - begin
    end = prefix + finish - begin - 1
    page = tl.maximum(logical, 0) // PAGE
    block = tl.load(TABLE + request * WIDTH + tl.minimum(page, WIDTH - 1)).to(tl.int64)
    slot = tl.minimum(tl.maximum(block, 0), POOL_BLOCKS - 1) * 8 + (logical & 7)
    valid = (
        (row < tl.load(CU + BATCH))
        & (logical >= 0)
        & (page < WIDTH)
        & (block > 0)
        & (block < POOL_BLOCKS)
    )
    write = valid & (logical + 8 > tl.minimum((page + 1) * PAGE - 1, end))
    start = logical - (logical & 3)
    source = tl.minimum(tl.maximum(begin + start - prefix, 0), N - 1)
    group_page = tl.maximum(start, 0) // PAGE
    group_block = tl.load(
        TABLE + request * WIDTH + tl.minimum(group_page, WIDTH - 1)
    ).to(tl.int64)
    group_slot = tl.minimum(tl.maximum(group_block, 0), POOL_BLOCKS - 1) * 8 + (
        start & 7
    )
    tl.store(REQUESTS + row, request, row < N)
    tl.store(LOGICAL + row, logical, row < N)
    tl.store(ENDS + row, end, row < N)
    tl.store(VALID + row, valid, row < N)
    tl.store(SLOTS + row, slot, row < N)
    tl.store(UNDO + row, tl.where(write, slot, -1), row < N)
    tl.store(GROUP_SLOTS + row, group_slot, row < N)
    tl.store(GROUP_CURRENT + row, start >= prefix, row < N)
    for axis in tl.static_range(3):
        v = tl.load(POSITIONS + source * 3 + axis)
        tl.store(CURRENT_POSITIONS + row * 3 + axis, v, row < N)


def position_geometry(positions, prefixes, cu, table, pool_blocks, page_size):
    rows = positions.shape[0]
    batch = prefixes.numel()
    if not (
        1 <= rows <= 128
        and 1 <= batch <= 32
        and table.ndim == 2
        and table.shape[0] == batch
        and table.shape[1] > 0
        and cu.shape == (batch + 1,)
        and positions.shape == (rows, 3)
        and all(t.is_contiguous() for t in (positions, prefixes, cu, table))
    ):
        return None
    requests = torch.empty(rows, device=positions.device, dtype=torch.int64)
    logical, ends, slots, undo, group_slots = (
        torch.empty_like(requests) for _ in range(5)
    )
    valid = torch.empty(rows, device=positions.device, dtype=torch.bool)
    in_current = torch.empty_like(valid)
    current = torch.empty_like(positions)
    _position_geometry[(triton.cdiv(rows, 16),)](
        positions,
        prefixes,
        cu,
        table,
        requests,
        logical,
        ends,
        valid,
        slots,
        undo,
        group_slots,
        in_current,
        current,
        N=rows,
        BATCH=batch,
        WIDTH=table.shape[1],
        POOL_BLOCKS=pool_blocks,
        PAGE=page_size,
        ROWS=16,
        REQUEST_BLOCK=triton.next_power_of_2(batch),
        num_warps=4,
    )
    return (
        requests,
        logical,
        ends,
        valid,
        slots,
        undo,
        (group_slots, in_current, current),
    )


@triton.jit
def _snapshot_and_store_single_cta(
    pool,
    read_slots,
    undo_slots,
    values,
    original,
    count: tl.constexpr,
    val_stride: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    in_row = row < count
    rslot = tl.load(read_slots + row, mask=in_row, other=0)
    wslot = tl.load(undo_slots + row, mask=in_row, other=-1)
    o0 = tl.load(pool + rslot * 3 + 0, mask=in_row, other=0)
    o1 = tl.load(pool + rslot * 3 + 1, mask=in_row, other=0)
    o2 = tl.load(pool + rslot * 3 + 2, mask=in_row, other=0)
    v0 = tl.load(values + row * val_stride + 0, mask=in_row, other=0)
    v1 = tl.load(values + row * val_stride + 1, mask=in_row, other=0)
    v2 = tl.load(values + row * val_stride + 2, mask=in_row, other=0)
    # All threads in the single CTA must finish reading original values before
    # any write mutates the pool (safe even if two rows alias a physical slot).
    tl.debug_barrier()
    tl.store(original + row * 3 + 0, o0, mask=in_row)
    tl.store(original + row * 3 + 1, o1, mask=in_row)
    tl.store(original + row * 3 + 2, o2, mask=in_row)
    do_write = in_row & (wslot >= 0)
    tl.store(pool + wslot * 3 + 0, v0, mask=do_write)
    tl.store(pool + wslot * 3 + 1, v1, mask=do_write)
    tl.store(pool + wslot * 3 + 2, v2, mask=do_write)


def try_snapshot_and_store_positions(pool, read_slots, undo_slots, values):
    """Single-CTA snapshot of pool[read_slots] followed by masked store to undo_slots."""
    count = int(read_slots.numel())
    if not (
        pool.is_cuda
        and torch.version.hip is None
        and torch.cuda.get_device_capability(pool.device) == (12, 0)
        and 0 < count <= 128
        and pool.ndim == 3
        and pool.shape[2] == 3
        and pool.is_contiguous()
        and pool.dtype == torch.int32
        and read_slots.is_cuda
        and undo_slots.is_cuda
        and values.is_cuda
        and read_slots.device == undo_slots.device == values.device == pool.device
        and read_slots.dtype == undo_slots.dtype == torch.int64
        and read_slots.is_contiguous()
        and undo_slots.is_contiguous()
        and undo_slots.shape == read_slots.shape
        and values.shape == (count, 3)
        and values.dtype == torch.int32
        and values.stride(1) == 1
    ):
        return None
    original = torch.empty((count, 3), dtype=torch.int32, device=pool.device)
    _snapshot_and_store_single_cta[(1,)](
        pool,
        read_slots,
        undo_slots,
        values,
        original,
        count=count,
        val_stride=values.stride(0),
        BLOCK=128,
        num_warps=4,
    )
    return original


@triton.jit
def _target_position_geometry(
    POS,
    PREFIXES,
    CU,
    TABLE,
    SLOTS,
    GROUP_SLOTS,
    IN_CURRENT,
    CURRENT,
    UNDO_SLOTS,
    COUNT: tl.constexpr,
    BATCH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    RING_SIZE: tl.constexpr,
    POOL_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_row = row < COUNT
    # Match bucketize(rows, cu[1:], right=True). Graph replay can change
    # request boundaries and leave unused rows at the end of the buffer.
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), BATCH - 1, tl.int32)
    for _ in tl.static_range(SEARCH_STEPS):
        mid = (lo + hi) // 2
        advance = row >= tl.load(CU + mid + 1)
        lo = tl.where((lo < hi) & advance, mid + 1, lo)
        hi = tl.where(~advance, mid, hi)
    req = lo
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    prefix = tl.load(PREFIXES + req, mask=in_row, other=0).to(tl.int64)
    logical = prefix + row - begin
    ends = prefix + end - begin - 1
    # Non-negative floor division for page lookup
    nonneg_logical = tl.maximum(logical, 0)
    pages = nonneg_logical // PAGE_SIZE
    clamped_page = tl.minimum(pages, TABLE_WIDTH - 1)
    blocks = tl.load(
        TABLE + req * TABLE_STRIDE + clamped_page, mask=in_row, other=0
    ).to(tl.int64)
    valid = (
        in_row
        & (row < tl.load(CU + BATCH))
        & (logical >= 0)
        & (pages < TABLE_WIDTH)
        & (blocks > 0)
        & (blocks < POOL_BLOCKS)
    )
    clamped_blocks = tl.minimum(tl.maximum(blocks, 0), POOL_BLOCKS - 1)
    # RING_SIZE = 2 * RATIO is a power of two (8), so bitmask matches Python remainder.
    slots = clamped_blocks * RING_SIZE + (logical & (RING_SIZE - 1))
    tl.store(SLOTS + row, slots, mask=in_row)

    # Group lookup: start of compression group containing logical
    starts = logical - (logical & (RATIO - 1))
    in_current = starts >= prefix
    source = begin + starts - prefix
    clamped_source = tl.minimum(tl.maximum(source, 0), COUNT - 1)
    g_pages = tl.maximum(starts, 0) // PAGE_SIZE
    g_clamped_page = tl.minimum(g_pages, TABLE_WIDTH - 1)
    g_blocks = tl.load(
        TABLE + req * TABLE_STRIDE + g_clamped_page, mask=in_row, other=0
    ).to(tl.int64)
    g_clamped_blocks = tl.minimum(tl.maximum(g_blocks, 0), POOL_BLOCKS - 1)
    group_slots = g_clamped_blocks * RING_SIZE + (starts & (RING_SIZE - 1))
    tl.store(GROUP_SLOTS + row, group_slots, mask=in_row)
    tl.store(IN_CURRENT + row, in_current, mask=in_row)
    for axis in tl.static_range(3):
        cval = tl.load(POS + clamped_source * POS_STRIDE + axis, mask=in_row, other=0)
        tl.store(CURRENT + row * 3 + axis, cval, mask=in_row)

    # Undo slots for stage()
    page_floor = tl.where(
        logical >= 0,
        logical // PAGE_SIZE,
        (logical - PAGE_SIZE + 1) // PAGE_SIZE,
    )
    page_ends = tl.minimum((page_floor + 1) * PAGE_SIZE - 1, ends)
    write = valid & (logical + RING_SIZE > page_ends)
    undo_slots = tl.where(write, slots, -1)
    tl.store(UNDO_SLOTS + row, undo_slots, mask=in_row)


def try_build_target_position_geometry(
    positions, prefixes, table, *, cu_seqlens, query_len, page_size, ratio, pool_blocks
):
    """Build all target-verify graph QSAPositionState lookup tensors in one launch."""
    ring_size = 2 * ratio
    if not (
        positions.is_cuda
        and prefixes.is_cuda
        and table.is_cuda
        and positions.device == prefixes.device == table.device
        and torch.version.hip is None
        and torch.cuda.get_device_capability(positions.device) == (12, 0)
        and positions.ndim == 2
        and positions.shape[1] == 3
        and positions.dtype == torch.int32
        and positions.stride(1) == 1
        and prefixes.ndim == 1
        and prefixes.is_contiguous()
        and prefixes.dtype in (torch.int32, torch.int64)
        and cu_seqlens is not None
        and cu_seqlens.device == positions.device
        and cu_seqlens.dtype in (torch.int32, torch.int64)
        and cu_seqlens.shape == (prefixes.numel() + 1,)
        and cu_seqlens.is_contiguous()
        and table.ndim == 2
        and table.dtype == torch.int32
        and table.stride(1) == 1
        and table.shape[0] == prefixes.numel()
        and table.shape[1] > 0
        and 1 <= query_len <= 4
        and positions.shape[0] == prefixes.numel() * query_len
        and 0 < positions.shape[0] <= 128
        and ratio > 0
        and (ratio & (ratio - 1)) == 0
        and page_size > 0
        and pool_blocks > 0
    ):
        return None
    count = int(positions.shape[0])
    device = positions.device
    slots = torch.empty(count, dtype=torch.int64, device=device)
    group_slots = torch.empty(count, dtype=torch.int64, device=device)
    in_current = torch.empty(count, dtype=torch.bool, device=device)
    current = torch.empty((count, 3), dtype=torch.int32, device=device)
    undo_slots = torch.empty(count, dtype=torch.int64, device=device)
    _target_position_geometry[(triton.cdiv(count, 128),)](
        positions,
        prefixes,
        cu_seqlens,
        table,
        slots,
        group_slots,
        in_current,
        current,
        undo_slots,
        COUNT=count,
        BATCH=prefixes.numel(),
        SEARCH_STEPS=(prefixes.numel() - 1).bit_length(),
        POS_STRIDE=positions.stride(0),
        TABLE_STRIDE=table.stride(0),
        TABLE_WIDTH=table.shape[1],
        PAGE_SIZE=page_size,
        RATIO=ratio,
        RING_SIZE=ring_size,
        POOL_BLOCKS=pool_blocks,
        BLOCK=128,
        num_warps=4,
    )
    return slots, (group_slots, in_current, current), undo_slots
