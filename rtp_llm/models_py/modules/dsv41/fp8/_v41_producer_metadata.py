"""Forward-local integers for global raw source tiles."""

from bisect import bisect_right
from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    if error.name not in ("triton", "triton.language"):
        raise
    triton = None


_MAX_METADATA_BYTES = 16 * 1024**2
_RAW_TILE_ROWS = 65536
_MAX_REQUESTS = 1024


def _slice_rows(tensor, start, end):
    return tensor if start == 0 and end == tensor.shape[0] else tensor[start:end]


@dataclass(frozen=True)
class SlotLayout:
    table: torch.Tensor
    entries_per_block: int
    tokens_per_block: int
    owner_tokens_per_block: int
    cp_size: int
    cp_rank: int

    def supports(
        self, ratio: int, batch: int, device: torch.device, *, state_table: bool
    ) -> bool:
        table = self.table
        return (
            torch.is_tensor(table)
            and table.layout == torch.strided
            and not table.is_nested
            and table.device == device
            and table.ndim == 2
            and table.shape[0] == batch
            and table.shape[1] > 0
            and table.dtype in (torch.int32, torch.int64)
            and table.stride(1) == 1
            and table.stride(0) >= table.shape[1]
            and all(
                type(v) is int and v > 0
                for v in (
                    self.entries_per_block,
                    self.tokens_per_block,
                    self.owner_tokens_per_block,
                    self.cp_size,
                )
            )
            and type(self.cp_rank) is int
            and 0 <= self.cp_rank < self.cp_size
            and (
                state_table
                or (
                    self.owner_tokens_per_block % self.tokens_per_block == 0
                    and self.tokens_per_block % ratio == 0
                    and self.entries_per_block >= self.tokens_per_block // ratio
                )
            )
        )


@dataclass(frozen=True)
class ProducerMetadata:
    segments: dict
    indices: tuple
    positions: torch.Tensor
    requests: torch.Tensor
    main_slots: torch.Tensor
    index_slots: torch.Tensor
    state_slots: torch.Tensor | None
    seq_ends: torch.Tensor
    raw_indices: torch.Tensor | None = None
    key_counts: torch.Tensor | None = None
    previous_slots: torch.Tensor | None = None
    starts: torch.Tensor | None = None
    lengths: torch.Tensor | None = None
    cohort_indices: bool = False

    def tile(self, start, end):
        planned_end, first, stop, phase = self.segments[start]
        if planned_end != end:
            raise ValueError("producer tile does not match its plan")
        indices = (
            _slice_rows(self.raw_indices, first, stop)
            if self.raw_indices is not None
            else _slice_rows(self.indices[phase], 0, stop - first)
        )
        if self.cohort_indices and start % _RAW_TILE_ROWS:
            indices = (indices - start % _RAW_TILE_ROWS) % _RAW_TILE_ROWS
        return (
            indices,
            _slice_rows(self.positions, first, stop),
            _slice_rows(self.requests, first, stop),
            _slice_rows(self.main_slots, first, stop),
            _slice_rows(self.index_slots, first, stop),
            (
                _slice_rows(self.state_slots, start, end)
                if self.state_slots is not None
                else None
            ),
        )


HostRows = tuple[int, ...] | list[int]


def _valid_request_spans(
    lengths: HostRows | None, prefixes: HostRows | None, min_count: int, max_count: int
) -> bool:
    # Only host-owned builtins may be measured or iterated. An arbitrary
    # sequence can read device storage even in len() or the first iteration.
    if type(lengths) not in (tuple, list) or type(prefixes) not in (tuple, list):
        return False
    if not min_count <= len(lengths) == len(prefixes) <= max_count:
        return False
    return all(
        type(n) is int and type(p) is int and n > 0 and 0 <= p <= 2**63 - 1 - n
        for n, p in zip(lengths, prefixes)
    )


def _raw_plan(cp, ratio, tile_rows=_RAW_TILE_ROWS, ranges=None):
    if (
        cp is None
        or cp.cp_size < 1
        or type(tile_rows) is not int
        or tile_rows != _RAW_TILE_ROWS
        or ratio not in (1, 2)
    ):
        return None
    lengths = cp.input_lengths_global_host
    starts = cp.prefix_lengths_host
    if not _valid_request_spans(lengths, starts, 2, 128):
        return None
    rows = sum(lengths)
    count = sum((n + p % ratio) // ratio for p, n in zip(starts, lengths))
    required = 8 * (5 * count + (rows if ratio == 2 else 0) + len(lengths))
    if required > _MAX_METADATA_BYTES:
        return None
    segments = {}
    first = 0
    if ranges is None:
        ranges = (
            (start, min(start + tile_rows, rows)) for start in range(0, rows, tile_rows)
        )
    previous_end = 0
    for start, end in ranges:
        if start != previous_end or not start < end <= min(start + tile_rows, rows):
            return None
        offset = completed = 0
        for prefix, size in zip(starts, lengths):
            left, right = max(start, offset), min(end, offset + size)
            if right > left:
                phase = (ratio - 1 - (prefix + left - offset)) % ratio
                completed += (right - left + ratio - 1 - phase) // ratio
            offset += size
        segments[start] = (end, first, first + completed, 0)
        first += completed
        previous_end = end
    if previous_end != rows:
        return None
    return segments, rows, count


def raw_tile_geometry_supported(
    lengths: HostRows | None,
    prefixes: HostRows | None,
    ratio,
    cp_size,
    cp_rank,
    owner_tokens_per_block,
    tile_rows=_RAW_TILE_ROWS,
):
    return (
        ratio in (1, 2)
        and tile_rows == _RAW_TILE_ROWS
        and cp_size >= 1
        and 0 <= cp_rank < cp_size
        and owner_tokens_per_block > 0
        and owner_tokens_per_block % ratio == 0
        and _valid_request_spans(lengths, prefixes, 1, _MAX_REQUESTS)
    )


def raw_tile_plan(
    lengths: HostRows,
    prefixes: HostRows,
    ratio,
    cp_size,
    cp_rank,
    owner_tokens_per_block,
    tile_rows=_RAW_TILE_ROWS,
    ranges=None,
):
    """Yield raw row tiles and the number of entries written by this rank."""
    if not raw_tile_geometry_supported(
        lengths, prefixes, ratio, cp_size, cp_rank, owner_tokens_per_block, tile_rows
    ):
        raise ValueError("invalid producer tile geometry")
    owner_entries = owner_tokens_per_block // ratio
    cycle = cp_size * owner_entries

    def owned_before(entry):
        whole, tail = divmod(entry, cycle)
        return whole * owner_entries + min(
            owner_entries, max(0, tail - cp_rank * owner_entries)
        )

    row_ends = [0]
    owned_ends = [0]
    for length, prefix in zip(lengths, prefixes):
        row_ends.append(row_ends[-1] + length)
        owned_ends.append(
            owned_ends[-1]
            + owned_before((prefix + length) // ratio)
            - owned_before(prefix // ratio)
        )

    def count_before(row):
        request = bisect_right(row_ends, row) - 1
        if request == len(lengths):
            return owned_ends[-1]
        prefix = prefixes[request]
        return (
            owned_ends[request]
            + owned_before((prefix + row - row_ends[request]) // ratio)
            - owned_before(prefix // ratio)
        )

    if ranges is None:
        ranges = (
            (start, min(start + tile_rows, row_ends[-1]))
            for start in range(0, row_ends[-1], tile_rows)
        )
    previous_end = 0
    for start, end in ranges:
        if start != previous_end or not start < end <= min(
            start + tile_rows, row_ends[-1]
        ):
            raise ValueError("source tile ranges must cover the rows in order")
        yield start, end, count_before(end) - count_before(start)
        previous_end = end
    if previous_end != row_ends[-1]:
        raise ValueError("source tile ranges must cover the rows in order")


def _slot_layouts_supported(
    layouts: tuple[SlotLayout, ...], ratio: int, batch: int, device: torch.device
) -> bool:
    if ratio not in (1, 2) or type(layouts) is not tuple or len(layouts) != ratio + 1:
        return False
    for index, layout in enumerate(layouts):
        if type(layout) is not SlotLayout or not layout.supports(
            ratio, batch, device, state_table=index == 2
        ):
            return False
    main, indexer = layouts[:2]
    return main.owner_tokens_per_block == indexer.owner_tokens_per_block and all(
        layout.cp_size == main.cp_size
        and layout.cp_rank == main.cp_rank
        and layout.table.dtype == main.table.dtype
        for layout in layouts[1:]
    )


def restore_projected_cohort(
    gathered, restore, global_start, local_start, full_local_rows, local_rows, rows
):
    """Restore one rank-major CP cohort to global token order."""
    if triton is None:
        raise RuntimeError("Triton is required for CP source restoration")
    width = gathered.shape[1]
    output = torch.empty((rows, width), device=gathered.device, dtype=gathered.dtype)
    if rows:
        _restore_projected_cohort_kernel[(rows,)](
            gathered,
            restore,
            output,
            global_start,
            local_start,
            full_local_rows,
            local_rows,
            rows,
            width,
            triton.next_power_of_2(width),
            num_warps=4,
        )
    return output


if triton is not None:

    @triton.jit
    def _restore_projected_cohort_kernel(
        gathered,
        restore,
        output,
        global_start,
        local_start,
        full_local_rows,
        local_rows,
        rows,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        col = tl.arange(0, BLOCK)
        index = tl.load(restore + global_start + row, row < rows, other=0)
        source = (
            (index // full_local_rows) * local_rows
            + index % full_local_rows
            - local_start
        ) * WIDTH
        value = tl.load(gathered + source + col, (row < rows) & (col < WIDTH), other=0)
        tl.store(output + row * WIDTH + col, value, (row < rows) & (col < WIDTH))

    @triton.jit
    def _raw_slot(
        pos,
        req,
        table,
        valid,
        cols,
        stride,
        end,
        EB: tl.constexpr,
        TPB: tl.constexpr,
        OWNER: tl.constexpr,
        CP: tl.constexpr,
        RANK: tl.constexpr,
        RATIO: tl.constexpr,
        STATE: tl.constexpr,
        HAS_END: tl.constexpr,
    ):
        # Same owner/page and STATE ring arithmetic as _prefill_slots_kernel.
        valid &= pos >= 0
        pos = tl.maximum(pos, 0)
        if STATE:
            raw_column = pos // TPB
            column = raw_column % cols
            offset = pos % (EB * CP)
            valid &= offset // EB == RANK
            offset %= EB
            if HAS_END:
                valid &= pos + EB * CP >= tl.minimum((raw_column + 1) * TPB, end)
        else:
            owner = pos // OWNER
            column = owner // CP * (OWNER // TPB) + pos % OWNER // TPB
            offset = pos % TPB // RATIO
            valid &= (owner % CP == RANK) & (column < cols)
            valid &= (pos + 1) % RATIO == 0
        block = tl.load(table + req * stride + column, valid, other=0).to(tl.int64)
        return tl.where(valid & (block > 0), block * EB + offset, -1)

    @triton.jit(
        do_not_specialize=[
            "BATCH",
            "ROW_START",
            "ROWS",
            "ENTRIES",
            "SS",
            "LS",
            "MC",
            "IC",
            "SC",
            "MS",
            "IS",
            "TS",
        ],
        do_not_specialize_on_alignment=[
            "starts",
            "lengths",
            "scratch",
            "main_table",
            "index_table",
            "state_table",
        ],
    )
    def _fused_raw_tile_metadata_kernel(
        starts,
        lengths,
        scratch,
        main_table,
        index_table,
        state_table,
        BATCH,
        ROW_START,
        ROWS,
        ENTRIES,
        SS,
        LS,
        MC,
        IC,
        SC,
        MS,
        IS,
        TS,
        M: tl.constexpr,
        I: tl.constexpr,
        S: tl.constexpr,
        RATIO: tl.constexpr,
        CAPACITY: tl.constexpr,
        REQUEST_BLOCK: tl.constexpr,
        REQUEST_STEPS: tl.constexpr,
    ):
        lane = tl.arange(0, 128)
        request_lane = tl.arange(0, REQUEST_BLOCK)
        prefix = tl.load(starts + request_lane * SS, request_lane < BATCH, other=0).to(
            tl.int64
        )
        size = tl.load(lengths + request_lane * LS, request_lane < BATCH, other=0).to(
            tl.int64
        )
        row_end = tl.cumsum(size)
        row_begin = row_end - size
        left = tl.maximum(row_begin, ROW_START)
        right = tl.minimum(row_end, ROW_START + ROWS)
        first_entry = (prefix + left - row_begin) // RATIO
        last_entry = (prefix + right - row_begin) // RATIO
        owner_entries = M[2] // RATIO
        cycle = owner_entries * M[3]
        first_owned = (first_entry // cycle) * owner_entries + tl.minimum(
            tl.maximum(first_entry % cycle - M[4] * owner_entries, 0), owner_entries
        )
        last_owned = (last_entry // cycle) * owner_entries + tl.minimum(
            tl.maximum(last_entry % cycle - M[4] * owner_entries, 0), owner_entries
        )
        owned_count = tl.where(right > left, last_owned - first_owned, 0)
        owned_end = tl.cumsum(owned_count)
        owned_begin = owned_end - owned_count
        pid = tl.program_id(0)
        entry_blocks = tl.cdiv(ENTRIES, 128)

        if pid < entry_blocks:
            local_entry = pid * 128 + lane
            lo = tl.full((128,), 0, tl.int32)
            hi = tl.full((128,), REQUEST_BLOCK, tl.int32)
            for _ in range(REQUEST_STEPS):
                mid = (lo + hi) // 2
                stop = tl.gather(owned_end, tl.minimum(mid, REQUEST_BLOCK - 1), 0)
                advance = (mid < REQUEST_BLOCK) & (local_entry >= stop)
                lo = tl.where(advance, mid + 1, lo)
                hi = tl.where(advance, hi, mid)
            request = tl.minimum(lo, REQUEST_BLOCK - 1)
            ordinal = (
                tl.gather(first_owned, request, 0)
                + local_entry
                - tl.gather(owned_begin, request, 0)
            )
            entry = (
                (ordinal // owner_entries) * cycle
                + M[4] * owner_entries
                + ordinal % owner_entries
            )
            position = (entry + 1) * RATIO - 1
            row = (
                tl.gather(row_begin, request, 0)
                + position
                - tl.gather(prefix, request, 0)
            )
            local_row = row - ROW_START
            valid = local_entry < ENTRIES
            main = _raw_slot(
                position,
                request,
                main_table,
                valid,
                MC,
                MS,
                0,
                M[0],
                M[1],
                M[2],
                M[3],
                M[4],
                RATIO,
                False,
                False,
            )
            index = _raw_slot(
                position,
                request,
                index_table,
                valid,
                IC,
                IS,
                0,
                I[0],
                I[1],
                I[2],
                I[3],
                I[4],
                RATIO,
                False,
                False,
            )
            tl.store(scratch + 2 * CAPACITY + local_entry, local_row, valid)
            tl.store(scratch + 3 * CAPACITY + local_entry, position, valid)
            tl.store(scratch + 4 * CAPACITY + local_entry, request, valid)
            tl.store(scratch + 5 * CAPACITY + local_entry, main, valid)
            tl.store(scratch + 6 * CAPACITY + local_entry, index, valid)
        else:
            local_row = ((pid - entry_blocks) * 128 + lane).to(tl.int64)
            row = ROW_START + local_row
            lo = tl.full((128,), 0, tl.int32)
            hi = tl.full((128,), REQUEST_BLOCK, tl.int32)
            for _ in range(REQUEST_STEPS):
                mid = (lo + hi) // 2
                stop = tl.gather(row_end, tl.minimum(mid, REQUEST_BLOCK - 1), 0)
                advance = (mid < REQUEST_BLOCK) & (row >= stop)
                lo = tl.where(advance, mid + 1, lo)
                hi = tl.where(advance, hi, mid)
            request = tl.minimum(lo, REQUEST_BLOCK - 1)
            position = (
                tl.gather(prefix, request, 0) + row - tl.gather(row_begin, request, 0)
            )
            valid = local_row < ROWS
            tl.store(scratch + local_row, position, valid)
            tl.store(scratch + CAPACITY + local_row, request, valid)
            if RATIO == 2:
                end = tl.gather(prefix, request, 0) + tl.gather(size, request, 0)
                state = _raw_slot(
                    position,
                    request,
                    state_table,
                    valid,
                    SC,
                    TS,
                    end,
                    S[0],
                    S[1],
                    S[2],
                    S[3],
                    S[4],
                    RATIO,
                    True,
                    True,
                )
                tl.store(scratch + 7 * CAPACITY + local_row, state, valid)

    @triton.jit(
        do_not_specialize=[
            "BATCH",
            "ROWS",
            "COUNT",
            "PS",
            "RS",
            "SS",
            "LS",
            "MC",
            "IC",
            "SC",
            "MS",
            "IS",
            "TS",
        ],
        do_not_specialize_on_alignment=[
            "positions",
            "requests",
            "starts",
            "lengths",
            "indices",
            "boundary_pos",
            "boundary_req",
            "main_table",
            "index_table",
            "state_table",
            "main_slots",
            "index_slots",
            "state_slots",
            "previous_slots",
            "small_long",
            "key_counts",
        ],
    )
    def _fused_raw_metadata_kernel(
        positions,
        requests,
        starts,
        lengths,
        indices,
        boundary_pos,
        boundary_req,
        main_table,
        index_table,
        state_table,
        main_slots,
        index_slots,
        state_slots,
        previous_slots,
        small_long,
        key_counts,
        BATCH,
        ROWS,
        COUNT,
        PS,
        RS,
        SS,
        LS,
        MC,
        IC,
        SC,
        MS,
        IS,
        TS,
        M: tl.constexpr,
        I: tl.constexpr,
        S: tl.constexpr,
        RATIO: tl.constexpr,
        TILE_ROWS: tl.constexpr,
    ):
        ids = tl.arange(0, 128)
        prefix = tl.load(starts + ids * SS, ids < BATCH, other=0).to(tl.int64)
        size = tl.load(lengths + ids * LS, ids < BATCH, other=0).to(tl.int64)
        pid = tl.program_id(0)
        if pid == 0:
            tl.store(small_long + ids, prefix + size, ids < BATCH)
            tl.store(small_long + BATCH + ids, prefix, ids < BATCH)
            tl.store(small_long + 2 * BATCH + ids, size, ids < BATCH)
            tl.store(
                key_counts + ids, ((prefix + size) // RATIO).to(tl.int32), ids < BATCH
            )
            if RATIO == 2:
                previous = _raw_slot(
                    tl.maximum(prefix - 1, 0),
                    ids,
                    state_table,
                    ids < BATCH,
                    SC,
                    TS,
                    0,
                    S[0],
                    S[1],
                    S[2],
                    S[3],
                    S[4],
                    RATIO,
                    True,
                    False,
                )
                tl.store(previous_slots + ids, previous, ids < BATCH)
        if pid < tl.cdiv(COUNT, 128):
            row = pid * 128 + ids
            if RATIO == 1:
                # No compact search or redundant position/request copies.
                global_index = row
            else:
                offset = tl.cumsum(size) - size
                compact = (size + prefix % RATIO) // RATIO
                compact_end = tl.cumsum(compact)
                compact_start = compact_end - compact
                lo = tl.full((128,), 0, tl.int32)
                hi = tl.full((128,), 128, tl.int32)
                for _ in range(8):
                    mid = (lo + hi) // 2
                    end = tl.gather(compact_end, tl.minimum(mid, 127), 0)
                    advance = (mid < 128) & (row >= end)
                    lo = tl.where(advance, mid + 1, lo)
                    hi = tl.where(advance, hi, mid)
                req = tl.minimum(lo, 127)
                global_index = (
                    tl.gather(offset, req, 0)
                    + 1
                    - tl.gather(prefix, req, 0) % 2
                    + 2 * (row - tl.gather(compact_start, req, 0))
                )
            pos = tl.load(positions + global_index * PS, row < COUNT, other=0).to(
                tl.int64
            )
            req = tl.load(requests + global_index * RS, row < COUNT, other=0).to(
                tl.int64
            )
            valid = (row < COUNT) & (req >= 0) & (req < BATCH)
            main = _raw_slot(
                pos,
                req,
                main_table,
                valid,
                MC,
                MS,
                0,
                M[0],
                M[1],
                M[2],
                M[3],
                M[4],
                RATIO,
                False,
                False,
            )
            index = _raw_slot(
                pos,
                req,
                index_table,
                valid,
                IC,
                IS,
                0,
                I[0],
                I[1],
                I[2],
                I[3],
                I[4],
                RATIO,
                False,
                False,
            )
            tl.store(indices + row, global_index % TILE_ROWS, row < COUNT)
            tl.store(main_slots + row, main, row < COUNT)
            tl.store(index_slots + row, index, row < COUNT)
            if RATIO == 2:
                tl.store(boundary_pos + row, pos, row < COUNT)
                tl.store(boundary_req + row, req, row < COUNT)
        elif RATIO == 2:
            row = (pid - tl.cdiv(COUNT, 128)) * 128 + ids
            pos = tl.load(positions + row * PS, row < ROWS, other=0).to(tl.int64)
            req = tl.load(requests + row * RS, row < ROWS, other=0).to(tl.int64)
            valid = (row < ROWS) & (req >= 0) & (req < BATCH)
            # Read caller inputs, never CTA0's newly published seq_ends.
            end = tl.load(starts + req * SS, valid, other=0).to(tl.int64) + tl.load(
                lengths + req * LS, valid, other=0
            ).to(tl.int64)
            state = _raw_slot(
                pos,
                req,
                state_table,
                valid,
                SC,
                TS,
                end,
                S[0],
                S[1],
                S[2],
                S[3],
                S[4],
                RATIO,
                True,
                True,
            )
            tl.store(state_slots + row, state, row < ROWS)

    @triton.jit(do_not_specialize=["BATCH", "COUNT", "PS", "RS", "SS", "LS"])
    def _raw_boundaries_kernel(
        positions,
        requests,
        starts,
        lengths,
        indices,
        boundary_pos,
        boundary_req,
        seq_ends,
        BATCH,
        COUNT,
        PS,
        RS,
        SS,
        LS,
        RATIO: tl.constexpr,
        TILE_ROWS: tl.constexpr,
    ):
        ids = tl.arange(0, 128)
        prefix = tl.load(starts + ids * SS, ids < BATCH, other=0).to(tl.int64)
        size = tl.load(lengths + ids * LS, ids < BATCH, other=0).to(tl.int64)
        offset = tl.cumsum(size) - size
        compact = (size + prefix % RATIO) // RATIO
        compact_end = tl.cumsum(compact)
        compact_start = compact_end - compact
        row = tl.program_id(0) * 128 + ids
        # Upper-bound search skips requests with zero closed pairs. Every output
        # row maps to its original full-stream index, including request crossings.
        lo = tl.full((128,), 0, tl.int32)
        hi = tl.full((128,), 128, tl.int32)
        for _ in range(8):
            mid = (lo + hi) // 2
            end = tl.gather(compact_end, tl.minimum(mid, 127), 0)
            advance = (mid < 128) & (row >= end)
            lo = tl.where(advance, mid + 1, lo)
            hi = tl.where(advance, hi, mid)
        req = tl.minimum(lo, 127)
        phase = RATIO - 1 - tl.gather(prefix, req, 0) % RATIO
        global_index = (
            tl.gather(offset, req, 0)
            + phase
            + RATIO * (row - tl.gather(compact_start, req, 0))
        )
        valid = row < COUNT
        pos = tl.load(positions + global_index * PS, valid, other=0)
        request = tl.load(requests + global_index * RS, valid, other=0)
        tl.store(indices + row, global_index % TILE_ROWS, valid)
        tl.store(boundary_pos + row, pos, valid)
        tl.store(boundary_req + row, request, valid)
        if tl.program_id(0) == 0:
            tl.store(seq_ends + ids, prefix + size, ids < BATCH)


def prepare_raw(
    cp,
    positions,
    requests,
    starts,
    lengths,
    ratio,
    slots,
    regions,
    *,
    tile_rows=_RAW_TILE_ROWS,
    slot_layouts: tuple[SlotLayout, ...] | None = None,
    ranges=None,
):
    """Metadata for global raw tiles, including request crossings.

    Host mirrors must describe the supplied GPU lengths/prefixes.
    Returns the same tile() tuple; never repartitions GEMMs or compressor rows.
    One integer launch builds compact boundaries/relative indices/sequence ends;
    existing slot callbacks run once per region. No H2D row table or retained cache.
    Each tile spans at most 65536 rows; supplied ranges cover all rows in order.
    Warm reachable tile sizes, ratios and slot layouts before graph capture.
    Positive-stride int64 vectors are supported; unsupported inputs return None
    before allocation or launch.

    Optional slot_layouts replaces callbacks with one fused launch. Positions
    and requests stay int64; starts/lengths share int32 or int64 dtype, and all
    tables share int32 or int64 dtype. Fused pointers do not specialize on
    alignment. Each descriptor retains its own physical entries/page geometry.
    """
    plan = _raw_plan(cp, ratio, tile_rows, ranges)
    if plan is None or triton is None or not torch.is_tensor(positions):
        return None
    segments, rows, count = plan
    batch = len(cp.input_lengths_global_host)
    if (
        not positions.is_cuda
        or torch.version.hip is not None
        or len(regions) != 3
        or not callable(slots)
        or any(
            not torch.is_tensor(t)
            or t.shape != (n,)
            or t.dtype
            not in (
                (torch.int32, torch.int64)
                if slot_layouts is not None
                else (torch.int64,)
            )
            or t.device != positions.device
            or t.stride(0) <= 0
            for t, n in (
                (positions, rows),
                (requests, rows),
                (starts, batch),
                (lengths, batch),
            )
        )
    ):
        return None
    if slot_layouts is not None:
        if (
            positions.dtype != torch.int64
            or requests.dtype != torch.int64
            or starts.dtype != lengths.dtype
        ):
            return None
        if not _slot_layouts_supported(slot_layouts, ratio, batch, positions.device):
            return None
        required = (
            8
            * ((5 * count + rows + 4 * batch) if ratio == 2 else (3 * rows + 3 * batch))
            + 4 * batch
        )
        if required > _MAX_METADATA_BYTES:
            return None
        return _prepare_fused_raw(
            plan,
            positions,
            requests,
            starts,
            lengths,
            ratio,
            slot_layouts,
            tile_rows,
            ranges is not None,
        )
    boundaries = torch.empty((3, count), device=positions.device, dtype=torch.int64)
    indices, boundary_pos, boundary_req = boundaries.unbind(0)
    seq_ends = torch.empty((batch,), device=positions.device, dtype=torch.int64)
    _raw_boundaries_kernel[(max(1, triton.cdiv(count, 128)),)](
        positions,
        requests,
        starts,
        lengths,
        indices,
        boundary_pos,
        boundary_req,
        seq_ends,
        batch,
        count,
        positions.stride(0),
        requests.stride(0),
        starts.stride(0),
        lengths.stride(0),
        ratio,
        tile_rows,
        num_warps=4,
    )
    # Empty compact output is valid (e.g. all length-one even-prefix requests).
    # The existing slot fast path rejects empty vectors, so avoid calling it.
    main_slots = slots(regions[0], boundary_pos, boundary_req) if count else indices
    index_slots = slots(regions[1], boundary_pos, boundary_req) if count else indices
    state_slots = (
        slots(regions[2], positions, requests, state_end=seq_ends)
        if ratio == 2
        else None
    )
    if (
        main_slots is None
        or index_slots is None
        or (ratio == 2 and state_slots is None)
    ):
        return None
    return ProducerMetadata(
        segments,
        (),
        boundary_pos,
        boundary_req,
        main_slots,
        index_slots,
        state_slots,
        seq_ends,
        indices,
        cohort_indices=ranges is not None,
    )


def _prepare_fused_raw(
    plan,
    positions,
    requests,
    starts,
    lengths,
    ratio,
    layouts,
    tile_rows,
    cohort_indices,
):
    segments, rows, count = plan
    batch, device = starts.numel(), positions.device
    # key_counts has independent small storage: caching it cannot retain row buffers.
    key_counts = torch.empty(batch, dtype=torch.int32, device=device)
    small_long = torch.empty((3, batch), dtype=torch.int64, device=device)
    data = torch.empty(
        (5 if ratio == 2 else 3, count), dtype=torch.int64, device=device
    )
    if ratio == 2:
        indices, boundary_pos, boundary_req, main, index = data.unbind(0)
        state = torch.empty(rows, dtype=torch.int64, device=device)
        previous = torch.empty(batch, dtype=torch.int64, device=device)
    else:
        indices, main, index = data.unbind(0)
        boundary_pos, boundary_req = positions, requests
        state, previous = None, None
    m, i = layouts[:2]
    s = layouts[2] if ratio == 2 else m

    def constants(layout):
        return (
            layout.entries_per_block,
            layout.tokens_per_block,
            layout.owner_tokens_per_block,
            layout.cp_size,
            layout.cp_rank,
        )

    grid = max(
        1, triton.cdiv(count, 128) + (triton.cdiv(rows, 128) if ratio == 2 else 0)
    )
    _fused_raw_metadata_kernel[(grid,)](
        positions,
        requests,
        starts,
        lengths,
        indices,
        boundary_pos,
        boundary_req,
        m.table,
        i.table,
        s.table,
        main,
        index,
        state if state is not None else main,
        previous if previous is not None else main,
        small_long,
        key_counts,
        batch,
        rows,
        count,
        positions.stride(0),
        requests.stride(0),
        starts.stride(0),
        lengths.stride(0),
        m.table.shape[1],
        i.table.shape[1],
        s.table.shape[1],
        m.table.stride(0),
        i.table.stride(0),
        s.table.stride(0),
        constants(m),
        constants(i),
        constants(s),
        ratio,
        tile_rows,
        num_warps=4,
    )
    return ProducerMetadata(
        segments,
        (),
        boundary_pos,
        boundary_req,
        main,
        index,
        state,
        small_long[0],
        indices,
        key_counts,
        previous,
        small_long[1],
        small_long[2],
        cohort_indices,
    )


def prepare_fused_tile(
    starts, lengths, ratio, slot_layouts: tuple[SlotLayout, ...], tile, scratch
):
    """Generate one bounded source tile's row and pool metadata."""
    if triton is None:
        raise RuntimeError("Triton is required for fused source tile metadata")
    row_start, row_end, entries = tile
    rows = row_end - row_start
    if (
        starts.ndim != 1
        or lengths.shape != starts.shape
        or starts.dtype != torch.int64
        or lengths.dtype not in (torch.int32, torch.int64)
        or starts.device != lengths.device
        or not starts.is_cuda
        or not _slot_layouts_supported(slot_layouts, ratio, len(starts), starts.device)
        or scratch.dtype != torch.int64
        or scratch.device != starts.device
        or scratch.shape != (8, _RAW_TILE_ROWS)
        or not scratch.is_contiguous()
        or not 0 < rows <= _RAW_TILE_ROWS
        or not 0 <= entries <= rows
        or row_start < 0
    ):
        raise ValueError("invalid fused source tile")
    m, i = slot_layouts[:2]
    state = slot_layouts[2] if ratio == 2 else m
    request_block = max(128, triton.next_power_of_2(len(starts)))

    def constants(layout):
        return (
            layout.entries_per_block,
            layout.tokens_per_block,
            layout.owner_tokens_per_block,
            layout.cp_size,
            layout.cp_rank,
        )

    _fused_raw_tile_metadata_kernel[
        (triton.cdiv(entries, 128) + triton.cdiv(rows, 128),)
    ](
        starts,
        lengths,
        scratch,
        m.table,
        i.table,
        state.table,
        len(starts),
        row_start,
        rows,
        entries,
        starts.stride(0),
        lengths.stride(0),
        m.table.shape[1],
        i.table.shape[1],
        state.table.shape[1],
        m.table.stride(0),
        i.table.stride(0),
        state.table.stride(0),
        constants(m),
        constants(i),
        constants(state),
        ratio,
        _RAW_TILE_ROWS,
        request_block,
        request_block.bit_length(),
        num_warps=4,
    )
    state_slots = scratch[7, :rows] if ratio == 2 else None
    return (
        scratch[0, :rows],
        scratch[1, :rows],
        scratch[2, :entries],
        scratch[3, :entries],
        scratch[4, :entries],
        scratch[5, :entries],
        scratch[6, :entries],
        state_slots,
    )
