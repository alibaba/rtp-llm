"""Integer-only draft lane mapping and pre-replay validation.

The validation flag is consumed on the host before any cache writer runs.
Host-derived references remain independent of the device metadata.
"""

import torch
import triton as tr
import triton.language as tl


def is_supported(*tensors):
    return bool(tensors) and all(
        torch.is_tensor(t)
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


def _supports_request_layout(lengths, prefixes, cu, token_capacity):
    batch = lengths.numel()
    return (
        lengths.ndim == 1
        and prefixes.shape == lengths.shape
        and cu.shape == (batch + 1,)
        and 1 <= batch <= 32
        and token_capacity % batch == 0
        and 1 <= token_capacity // batch <= 4
    )


def draft_rows(lengths, prefixes, cu, token_capacity):
    if not (
        is_supported(lengths, prefixes, cu)
        and _supports_request_layout(lengths, prefixes, cu, token_capacity)
    ):
        return None
    batch = lengths.numel()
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
def _prepare_replay_metadata(
    lengths,
    prefixes,
    cu,
    table,
    transported,
    reference,
    invalid,
    padding_offset,
    BATCH: tl.constexpr,
    LANES: tl.constexpr,
    COLUMNS: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    CAPACITY: tl.constexpr,
    FACTOR: tl.constexpr,
    OUTPUT_INT32: tl.constexpr,
    WRITE_PADDING_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
    REQUEST_BLOCK: tl.constexpr,
):
    request = tl.arange(0, REQUEST_BLOCK)
    in_batch = request < BATCH
    length = tl.load(lengths + request, in_batch, other=0).to(tl.int64)
    prefix = tl.load(prefixes + request, in_batch, other=0).to(tl.int64)
    host_length = tl.load(reference + request, in_batch, other=0)
    host_prefix = tl.load(reference + BATCH + request, in_batch, other=0)
    active = in_batch & (length > 0)
    bad_request = in_batch & (
        (length != host_length)
        | (length < 0)
        | (length > LANES)
        | (active & (prefix != host_prefix))
    )

    # The reference is copied from this prepare's CPU metadata, independently
    # of the device CU table and the positions produced below.
    host_end = tl.cumsum(host_length, 0)
    actual_end = tl.load(cu + request + 1, in_batch, other=0).to(tl.int64)
    bad_cu = in_batch & (actual_end != host_end)
    bad_start = tl.load(cu).to(tl.int64) != 0

    # Cast before arithmetic: an invalid int32 prefix/length must not wrap into
    # a valid page. Clamp every gather even when the verdict will reject it.
    first = ((prefix >> 2) << 2) >> PAGE_SHIFT
    last = (prefix + length - 1) >> PAGE_SHIFT
    first_col = tl.minimum(tl.maximum(first, 0), COLUMNS - 1)
    last_col = tl.minimum(tl.maximum(last, 0), COLUMNS - 1)
    table_row = request.to(tl.int64) * COLUMNS
    first_page = tl.load(table + table_row + first_col, in_batch, other=0)
    last_page = tl.load(table + table_row + last_col, in_batch, other=0)
    bad_state = active & (
        (first < 0)
        | (last >= COLUMNS)
        | (first_page <= 0)
        | (first_page >= POOL_SIZE)
        | (last_page <= 0)
        | (last_page >= POOL_SIZE)
    )

    element = tl.arange(0, BLOCK)
    in_capacity = element < CAPACITY * FACTOR
    token = element // FACTOR
    owner = tl.sum(
        ((token[:, None] >= actual_end[None, :]) & in_batch[None, :]).to(tl.int32),
        axis=1,
    )
    owner = tl.minimum(owner, BATCH - 1)
    packed_begin = tl.load(cu + owner, in_capacity, other=0).to(tl.int64)
    packed_prefix = tl.load(prefixes + owner, in_capacity, other=0).to(tl.int64)
    total = tl.load(cu + BATCH).to(tl.int64)
    live = in_capacity & (token < total)
    position = packed_prefix + token.to(tl.int64) - packed_begin
    bad_position = tl.full((BLOCK,), False, tl.int1)
    if OUTPUT_INT32:
        bad_position = live & ((position < -2147483648) | (position > 2147483647))
    tl.store(
        transported + element,
        tl.where(live & ~bad_position, position, 0),
        in_capacity,
    )
    if WRITE_PADDING_OFFSET:
        tl.store(
            padding_offset + token,
            tl.where(live, owner.to(tl.int64) * LANES - packed_begin, 0),
            in_capacity & (element % FACTOR == 0),
        )
    tl.store(
        invalid,
        bad_start
        | (tl.sum((bad_request | bad_cu | bad_state).to(tl.int32), 0) != 0)
        | (tl.sum(bad_position.to(tl.int32), 0) != 0),
    )


def supports_replay_metadata(
    lengths,
    prefixes,
    cu,
    table,
    transported,
    *,
    pool_size,
    page_size,
    token_capacity,
    position_factor,
):
    """Return whether the fused kernel can prepare this replay layout."""
    return (
        is_supported(lengths, prefixes, cu, table, transported)
        and _supports_request_layout(lengths, prefixes, cu, token_capacity)
        and all(t.dtype == torch.int32 for t in (lengths, prefixes, cu, table))
        and table.ndim == 2
        and table.shape[0] == lengths.shape[0]
        and table.shape[1] > 0
        and position_factor in (1, 3)
        and transported.numel() == token_capacity * position_factor
        and 4 <= page_size <= 1 << 30
        and page_size & (page_size - 1) == 0
        and pool_size > 0
    )


def prepare_replay_metadata(
    lengths,
    prefixes,
    cu,
    table,
    transported,
    reference,
    invalid=None,
    *,
    pool_size,
    page_size,
    token_capacity,
    position_factor,
    padding_offset=None,
):
    """Fill logical positions and optional fixed-stride RoPE offsets.

    ``reference`` contains this prepare's host lengths/prefixes as two int64
    rows. Omit ``invalid`` on the first supported call, then reuse the returned
    verdict buffer. Unsupported inputs leave any supplied outputs untouched.
    """
    if not supports_replay_metadata(
        lengths,
        prefixes,
        cu,
        table,
        transported,
        pool_size=pool_size,
        page_size=page_size,
        token_capacity=token_capacity,
        position_factor=position_factor,
    ):
        return None
    batch = lengths.numel()
    if (
        not torch.is_tensor(reference)
        or reference.device != lengths.device
        or reference.shape != (2, batch)
        or reference.dtype != torch.int64
        or not reference.is_contiguous()
    ):
        return None
    if invalid is None:
        invalid = torch.empty((), dtype=torch.bool, device=lengths.device)
    elif (
        not torch.is_tensor(invalid)
        or invalid.device != lengths.device
        or invalid.dtype != torch.bool
        or invalid.ndim != 0
    ):
        return None
    if padding_offset is not None and (
        padding_offset.shape != (token_capacity,)
        or padding_offset.dtype != torch.int32
        or padding_offset.device != lengths.device
        or not padding_offset.is_contiguous()
    ):
        return None
    _prepare_replay_metadata[(1,)](
        lengths,
        prefixes,
        cu,
        table,
        transported,
        reference,
        invalid,
        padding_offset,
        batch,
        token_capacity // batch,
        table.shape[1],
        pool_size,
        page_size.bit_length() - 1,
        token_capacity,
        position_factor,
        transported.dtype == torch.int32,
        padding_offset is not None,
        tr.next_power_of_2(token_capacity * position_factor),
        tr.next_power_of_2(batch),
        num_warps=4,
    )
    return invalid
