"""Integer-only draft lane mapping and pre-replay validation.

The validation flag is consumed on the host before any cache writer runs.
Host-derived expected positions remain independent of the device metadata.
"""

import torch
import triton as tr
import triton.language as tl


def is_supported(*tensors):
    return bool(tensors) and all(
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.is_contiguous()
        and t.dtype in (torch.int32, torch.int64)
        and t.device == tensors[0].device
        for t in tensors
    )


@tr.jit
def _draft_rows(
    lengths,
    prefixes,
    cu,
    sources,
    inverse,
    valid,
    positions,
    visible,
    BATCH: tl.constexpr,
    LANES: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
    REQUEST_BLOCK: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    request = row // LANES
    lane = row % LANES
    length = tl.load(lengths + request, row < CAPACITY, other=0)
    prefix = tl.load(prefixes + request, row < CAPACITY, other=0)
    begin = tl.load(cu + request, row < CAPACITY, other=0).to(tl.int64)
    active = (row < CAPACITY) & (lane < length)
    tl.store(sources + row, tl.where(active, begin + lane, 0), row < CAPACITY)
    tl.store(visible + row, tl.where(active, prefix + lane + 1, 0), row < CAPACITY)

    batch_id = tl.arange(0, REQUEST_BLOCK)
    ends = tl.load(cu + batch_id + 1, batch_id < BATCH, other=2147483647)
    owner = tl.sum(
        ((row[:, None] >= ends[None, :]) & (batch_id[None, :] < BATCH)).to(tl.int32),
        axis=1,
    )
    owner = tl.minimum(owner, BATCH - 1)
    packed_begin = tl.load(cu + owner).to(tl.int64)
    local = row.to(tl.int64) - packed_begin
    total = tl.load(cu + BATCH)
    packed_valid = row < total
    packed_prefix = tl.load(prefixes + owner).to(tl.int64)
    tl.store(
        inverse + row, tl.where(packed_valid, owner * LANES + local, 0), row < CAPACITY
    )
    tl.store(valid + row, packed_valid, row < CAPACITY)
    tl.store(
        positions + row,
        tl.where(packed_valid, packed_prefix + local, 0),
        row < CAPACITY,
    )


def draft_rows(lengths, prefixes, cu, token_capacity):
    batch = lengths.numel()
    if (
        not is_supported(lengths, prefixes, cu)
        or lengths.ndim != 1
        or prefixes.shape != lengths.shape
        or cu.shape != (batch + 1,)
        or not 1 <= batch <= 32
        or token_capacity % batch
        or not 1 <= token_capacity // batch <= 4
    ):
        return None
    lanes = token_capacity // batch
    sources = torch.empty(token_capacity, device=cu.device, dtype=torch.int64)
    inverse = torch.empty_like(sources)
    valid = torch.empty(token_capacity, device=cu.device, dtype=torch.bool)
    positions = torch.empty_like(sources)
    visible = torch.empty((batch, lanes), device=cu.device, dtype=torch.int32)
    _draft_rows[(1,)](
        lengths,
        prefixes,
        cu,
        sources,
        inverse,
        valid,
        positions,
        visible,
        batch,
        lanes,
        token_capacity,
        tr.next_power_of_2(token_capacity),
        tr.next_power_of_2(batch),
        num_warps=4,
    )
    return sources, inverse, valid, positions, visible


@tr.jit
def _host_prefix_invalid(
    lengths,
    prefixes,
    table,
    records,
    generations,
    invalid,
    row_errors,
    COLUMNS: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(lengths + row)
    prefix = tl.load(prefixes + row)
    end = (prefix + length + (1 << PAGE_SHIFT) - 1) >> PAGE_SHIFT
    # Only whole pages strictly before the write start may live on Host: the
    # page holding position `prefix` still receives this step's writes, so it
    # must stay resident even though the pages before it are sealed.
    write_page = prefix >> PAGE_SHIFT
    col = tl.arange(0, TILE)
    visible = (length > 0) & (col < end) & (col < COLUMNS)
    page = tl.load(table + row * COLUMNS + col, visible, other=1)
    generation = tl.load(generations + row)
    record = records + (row.to(tl.int64) * COLUMNS + col) * 4
    address = tl.load(record, visible, other=0)
    version = tl.load(record + 1, visible, other=0)
    size = tl.load(record + 2, visible, other=0)
    directory = tl.load(record + 3, visible, other=0)
    sealable = visible & (col < write_page)
    cleared = visible & (page <= 0)
    resident = visible & (page > 0) & (page < POOL_SIZE)
    present = (address != 0) | (version != 0) | (directory != 0)
    current = (address != 0) & (version > 0) & (size > 0) & (directory == generation)
    # Geometry: a cleared slot outside the sealable prefix, or a non-resident
    # page inside the write window, is a replay bug and fails the whole entry.
    geometry = tl.sum((cleared & ~sealable).to(tl.int32), axis=0) + tl.sum(
        (visible & ~cleared & ~resident).to(tl.int32), axis=0
    )
    # Sealed pages are a prefix: no resident page may precede a sealed column.
    first_resident = tl.min(tl.where(resident, col, COLUMNS), axis=0)
    last_sealed = tl.max(tl.where(cleared & sealable, col, -1), axis=0)
    tl.store(invalid + row, (geometry != 0) | (last_sealed >= first_resident))
    # A missing or stale lease is a liveness fact about this request, not a
    # replay bug: record it as this row's verdict so siblings still replay.
    stale = cleared & sealable & present & ~current
    broken = cleared & sealable & ~present
    verdict = tl.max(tl.where(broken, 3, tl.where(stale, 2, 0)), axis=0)
    tl.atomic_max(row_errors + row, verdict.to(tl.int32), mask=verdict != 0, sem="relaxed")


def host_prefix_invalid(
    lengths, prefixes, table, records, generations, row_errors, *, pool_size, page_size
):
    """Accept sealed Host prefix pages only with a current directory record."""
    batch = lengths.numel()
    if (
        not is_supported(lengths, prefixes, table, records, generations, row_errors)
        or lengths.ndim != 1
        or prefixes.shape != lengths.shape
        or lengths.dtype != torch.int32
        or prefixes.dtype != torch.int32
        or row_errors.shape != lengths.shape
        or row_errors.dtype != torch.int32
        or table.ndim != 2
        or table.shape[0] != batch
        or records.ndim != 3
        or records.shape[0] != batch
        or records.shape[1] != table.shape[1]
        or records.shape[2] != 4
        or records.dtype != torch.int64
        or generations.shape != lengths.shape
        or not 1 <= batch <= 32
        or not 0 < table.shape[1] <= 8192
        or page_size <= 0
        or page_size > 1 << 30
        or page_size & (page_size - 1)
        or pool_size <= 0
    ):
        return None
    invalid = torch.empty(batch, device=lengths.device, dtype=torch.bool)
    _host_prefix_invalid[(batch,)](
        lengths,
        prefixes,
        table,
        records,
        generations,
        invalid,
        row_errors,
        table.shape[1],
        pool_size,
        page_size.bit_length() - 1,
        tr.next_power_of_2(table.shape[1]),
        num_warps=4,
    )
    return invalid


@tr.jit
def _replay_invalid(
    lengths,
    prefixes,
    table,
    transported,
    expected,
    invalid,
    BATCH: tl.constexpr,
    COLUMNS: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    LIVE_TOKENS: tl.constexpr,
    FACTOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    length = tl.load(lengths + row, row < BATCH, other=0)
    prefix = tl.load(prefixes + row, row < BATCH, other=0)
    active = (row < BATCH) & (length > 0)
    # Arithmetic shifts match floor division, including invalid negative IDs.
    aligned = (prefix >> 2) << 2
    first = aligned >> PAGE_SHIFT
    last = (prefix + length - 1) >> PAGE_SHIFT
    first_col = tl.minimum(tl.maximum(first, 0), COLUMNS - 1)
    last_col = tl.minimum(tl.maximum(last, 0), COLUMNS - 1)
    first_page = tl.load(table + row * COLUMNS + first_col, row < BATCH, other=0)
    last_page = tl.load(table + row * COLUMNS + last_col, row < BATCH, other=0)
    bad_state = active & (
        (first < 0)
        | (last >= COLUMNS)
        | (first_page <= 0)
        | (first_page >= POOL_SIZE)
        | (last_page <= 0)
        | (last_page >= POOL_SIZE)
    )
    actual = tl.load(transported + row, row < LIVE_TOKENS * FACTOR, other=0)
    wanted = tl.load(expected + row // FACTOR, row < LIVE_TOKENS * FACTOR, other=0)
    bad_position = (row < LIVE_TOKENS * FACTOR) & (actual != wanted)
    tl.store(invalid, tl.sum((bad_state | bad_position).to(tl.int32), 0) != 0)


def replay_invalid(
    lengths,
    prefixes,
    table,
    transported,
    expected,
    *,
    pool_size,
    page_size,
    token_capacity,
    position_factor,
):
    batch = lengths.numel()
    if (
        not is_supported(lengths, prefixes, table, transported, expected)
        or lengths.ndim != 1
        or prefixes.shape != lengths.shape
        or lengths.dtype != torch.int32
        or prefixes.dtype != torch.int32
        or table.ndim != 2
        or table.shape[0] != batch
        or table.shape[1] <= 0
        or not 1 <= batch <= 32
        or not 0 <= expected.numel() <= token_capacity <= 128
        or expected.ndim != 1
        or position_factor not in (1, 3)
        or transported.numel() != token_capacity * position_factor
        or page_size <= 0
        or page_size > 1 << 30
        or page_size & (page_size - 1)
        or pool_size <= 0
    ):
        return None
    invalid = torch.empty((), device=lengths.device, dtype=torch.bool)
    _replay_invalid[(1,)](
        lengths,
        prefixes,
        table,
        transported,
        expected,
        invalid,
        batch,
        table.shape[1],
        pool_size,
        page_size.bit_length() - 1,
        expected.numel(),
        position_factor,
        tr.next_power_of_2(max(batch, expected.numel() * position_factor)),
        num_warps=4,
    )
    return invalid
