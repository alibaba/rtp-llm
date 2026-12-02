"""Fixed-shape device addressing for the native V4.1 packed cache pools.

The Triton launch geometry depends only on captured tensor shapes. Negative
slots are padding and never read or write the reserved native block zero.
The CPU implementations are format oracles for contract tests.
"""

from __future__ import annotations

import os
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from threading import Lock
from types import SimpleNamespace

import torch


_EARLY_PUBLICATION_WAKE = os.environ.get("RTP_V41_PPU_DSPARK_EARLY_PUBLICATION_WAKE") == "1"
_VERIFY_PAIR_WIDTH = 4
_VERIFY_PAIR_COUNT_WORD_ROWS = 16
_VERIFY_PAIR_BATCH_CAPACITY = 2 * _VERIFY_PAIR_COUNT_WORD_ROWS
_VERIFY_PAIR_TABLE_BLOCK = 256


def supports_verify_pair_layout(batch, width):
    # The device planner uses a power-of-two row block. Two scalar words
    # carry the accepted counts without an additional host-to-device copy.
    return (
        width == _VERIFY_PAIR_WIDTH
        and 0 < batch <= _VERIFY_PAIR_BATCH_CAPACITY
        and (batch & (batch - 1)) == 0
    )


@lru_cache(maxsize=1)
def _verify_table_check():
    import triton
    import triton.language as tl

    @triton.jit
    def verify_table_tile_mismatch(
        captured, live, tile, BATCH: tl.constexpr, COLUMNS,
        CAPTURED_STRIDE_ROW, CAPTURED_STRIDE_COL,
        LIVE_STRIDE_ROW, LIVE_STRIDE_COL,
        BLOCK: tl.constexpr,
    ):
        index = tile * BLOCK + tl.arange(0, BLOCK)
        row, column = index // COLUMNS, index % COLUMNS
        valid = row < BATCH
        original = tl.load(
            captured + row * CAPTURED_STRIDE_ROW + column * CAPTURED_STRIDE_COL,
            valid, other=0,
        )
        current = tl.load(
            live + row * LIVE_STRIDE_ROW + column * LIVE_STRIDE_COL,
            valid, other=0,
        )
        return tl.max((original != current).to(tl.int32), axis=0)

    # Live table widths/strides grow at page boundaries. Specializing on
    # them compiled three new kernels per boundary in DP8 Decode (~570ms).
    # Keep the exact comparison, but reuse its code across live geometry.
    @triton.jit(do_not_specialize=[
        "COLUMNS", "CAPTURED_STRIDE_ROW", "CAPTURED_STRIDE_COL",
        "LIVE_STRIDE_ROW", "LIVE_STRIDE_COL",
    ], do_not_specialize_on_alignment=["captured", "live", "flags"])
    def verify_table_mismatch(
        captured, live, flags, BATCH: tl.constexpr, COLUMNS,
        CAPTURED_STRIDE_ROW, CAPTURED_STRIDE_COL,
        LIVE_STRIDE_ROW, LIVE_STRIDE_COL,
        BLOCK: tl.constexpr,
    ):
        tile = tl.program_id(0)
        mismatch = verify_table_tile_mismatch(
            captured, live, tile, BATCH, COLUMNS, CAPTURED_STRIDE_ROW,
            CAPTURED_STRIDE_COL, LIVE_STRIDE_ROW, LIVE_STRIDE_COL, BLOCK,
        )
        tl.store(flags + tile, mismatch)

    # Triton 3.7 does not propagate do_not_specialize into tuple elements.
    # Flatten the bounded (at most eight) table arguments at the launch
    # boundary, then reconstruct tuples inside the kernel. This also keeps
    # pointer alignment from creating variants for sliced native tables.
    @triton.jit(
        do_not_specialize=[f"{field}{i}" for i in range(8)
                           for field in ("C", "AR", "AC", "BR", "BC", "END")],
        do_not_specialize_on_alignment=["flags"] + [f"{field}{i}" for i in range(8)
                                                     for field in ("A", "B")],
    )
    def verify_tables_mismatch(
        flags, BATCH: tl.constexpr, BLOCK: tl.constexpr, TABLES: tl.constexpr,
        A0, B0, C0, AR0, AC0, BR0, BC0, END0,
        A1, B1, C1, AR1, AC1, BR1, BC1, END1,
        A2, B2, C2, AR2, AC2, BR2, BC2, END2,
        A3, B3, C3, AR3, AC3, BR3, BC3, END3,
        A4, B4, C4, AR4, AC4, BR4, BC4, END4,
        A5, B5, C5, AR5, AC5, BR5, BC5, END5,
        A6, B6, C6, AR6, AC6, BR6, BC6, END6,
        A7, B7, C7, AR7, AC7, BR7, BC7, END7,
    ):
        captured = (A0, A1, A2, A3, A4, A5, A6, A7)
        live = (B0, B1, B2, B3, B4, B5, B6, B7)
        geometry = ((C0, AR0, AC0, BR0, BC0), (C1, AR1, AC1, BR1, BC1),
                    (C2, AR2, AC2, BR2, BC2), (C3, AR3, AC3, BR3, BC3),
                    (C4, AR4, AC4, BR4, BC4), (C5, AR5, AC5, BR5, BC5),
                    (C6, AR6, AC6, BR6, BC6), (C7, AR7, AC7, BR7, BC7))
        offsets = (0, END0, END1, END2, END3, END4, END5, END6, END7)
        tile = tl.program_id(0)
        for table in tl.static_range(TABLES):
            if tile >= offsets[table] and tile < offsets[table + 1]:
                mismatch = verify_table_tile_mismatch(
                    captured[table], live[table], tile - offsets[table], BATCH,
                    geometry[table][0], geometry[table][1], geometry[table][2],
                    geometry[table][3], geometry[table][4], BLOCK,
                )
                tl.store(flags + tile, mismatch)

    return verify_table_mismatch, verify_tables_mismatch, triton.cdiv


class _PendingVerifyTableCheck:
    def __init__(self, event, flags, host_flags, checks, counts):
        self._event = event
        self._flags = flags
        self._host_flags = host_flags
        self._checks = checks
        self._counts = counts

    def validate(self):
        self._event.synchronize()
        flags = self._host_flags.tolist()
        start = 0
        for (key, _, _), count in zip(self._checks, self._counts):
            if any(flags[start:start + count]):
                raise RuntimeError(f"verify journal native block table changed for {key}")
            start += count

    def device_flags(self, stream):
        self._event.wait(stream)
        self._flags.record_stream(stream)
        return self._flags


def try_enqueue_verify_table_check(checks, batch):
    """Compare exact page tables and queue one pinned host receipt."""
    if not checks or batch < 1:
        return None
    device = checks[0][1].device
    if device.type != "cuda" or any(
        a.ndim != 2 or b.ndim != 2 or a.device != device or b.device != device
        or a.dtype != b.dtype or a.dtype not in (torch.int32, torch.int64)
        or min(a.size(0), b.size(0)) < batch or not 0 < b.size(1) <= a.size(1)
        for _, a, b in checks
    ):
        return None
    try:
        single, batched, cdiv = _verify_table_check()
    except ImportError:
        return None
    block = 256
    captured = tuple(snapshot for _, snapshot, _ in checks)
    live = tuple(current for _, _, current in checks)
    geometry = tuple(
        (current.size(1), *snapshot.stride(), *current.stride())
        for snapshot, current in zip(captured, live)
    )
    counts = [cdiv(batch * current.size(1), block) for current in live]
    offsets = tuple(accumulate(counts, initial=0))
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            host_flags = torch.empty(offsets[-1], dtype=torch.int32, device="cpu", pin_memory=True)
        except RuntimeError:
            return None
        flags = torch.empty_like(host_flags, device=device)
        stream = torch.cuda.current_stream(device)
        # Reuse the exact device comparison and owner retention of joint
        # publication, including its fallback for more than eight tables.
        _launch_joint_table_checks(single, batched, captured, live, geometry, offsets, flags, batch, block, stream)
        host_flags.copy_(flags, non_blocking=True)
        event = torch.cuda.Event()
        event.record(stream)
    return _PendingVerifyTableCheck(event, flags, host_flags, checks, counts)


@lru_cache(maxsize=1)
def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def physical_slot(
        position, table, request, active,
        table_columns: tl.constexpr, table_stride_row: tl.constexpr,
        table_stride_column: tl.constexpr, span: tl.constexpr,
        entries: tl.constexpr, ratio: tl.constexpr, full: tl.constexpr,
        pool_blocks: tl.constexpr,
    ):
        logical_block = position // span
        present = active & (position >= 0) & (logical_block < table_columns)
        block = tl.load(
            table + request * table_stride_row + logical_block * table_stride_column,
            present,
            other=0,
        ).to(tl.int64)
        if full:
            offset = (position % span) // ratio
        else:
            offset = position % entries
        valid = present & (block > 0) & (block < pool_blocks) & (offset < entries)
        return tl.where(valid, block * entries + offset, -1)

    @triton.jit
    def position_slots(
        positions,
        table,
        output,
        count: tl.constexpr,
        columns_per_request: tl.constexpr,
        table_rows: tl.constexpr,
        table_columns: tl.constexpr,
        table_stride_row: tl.constexpr,
        table_stride_column: tl.constexpr,
        span: tl.constexpr,
        entries: tl.constexpr,
        ratio: tl.constexpr,
        full: tl.constexpr,
        pool_blocks: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        position = tl.load(positions + index, index < count, other=-1).to(tl.int64)
        request = index // columns_per_request
        slot = physical_slot(
            position, table, request, (index < count) & (request < table_rows),
            table_columns, table_stride_row, table_stride_column, span,
            entries, ratio, full, pool_blocks,
        )
        tl.store(output + index, slot, index < count)

    @triton.jit
    def verify_publication_plan(
        raw, requests, prefixes, ends, valid, table, output,
        request_count, table_rows, table_columns, table_stride_row, table_stride_column,
        span, entries, ratio, full, trim_csa, pool_blocks,
        count: tl.constexpr, BLOCK: tl.constexpr, REQUEST_TABLE: tl.constexpr,
    ):
        row = tl.arange(0, BLOCK)
        position = tl.load(raw + row, row < count, other=-1)
        request = tl.load(requests + row, row < count, other=0)
        bound = (request >= 0) & (request < request_count)
        base = tl.load(prefixes + request, (row < count) & bound, other=0)
        end = tl.load(ends + request, (row < count) & bound, other=0)
        keep = bound & (position >= 0) & tl.load(valid + row, row < count, other=False)
        if full:
            # Prefix lengths are nonnegative. Explicit floor also matches the
            # torch interval if a padding row carries a negative prefix.
            base = (base - tl.where(base < 0, ratio - 1, 0)) // ratio
            end = (end - tl.where(end < 0, ratio - 1, 0)) // ratio
            keep = keep & (position // ratio >= base) & (position // ratio < end)
        else:
            keep = keep & (position >= base) & (position < end)
            if trim_csa:
                keep = keep & (position >= end - entries)
        table_row = request if REQUEST_TABLE else row
        logical = position // span
        present = keep & (table_row < table_rows) & (logical < table_columns)
        physical = tl.load(
            table + table_row * table_stride_row + logical * table_stride_column,
            present, other=0,
        )
        offset = tl.where(full, (position % span) // ratio, position % entries)
        exists = present & (physical > 0) & (physical < pool_blocks) & (offset < entries)
        slot = tl.where(exists, physical.to(tl.int64) * entries + offset, -1)
        # Stable sort in the reference keeps the last row in request-major
        # order for a physical slot. Bounded Verify rows need no sort.
        later = (slot[:, None] == slot[None, :]) & (row[:, None] < row[None, :])
        shadowed = tl.max(later.to(tl.int32), axis=1) != 0
        tl.store(output + row, tl.where(shadowed, -1, slot), row < count)
        tl.store(output + count, tl.sum(keep.to(tl.int32), axis=0))
        invalid = (keep & (slot < 0)) | ((row < count) & ~bound)
        tl.store(output + count + 1, tl.max(invalid.to(tl.int32), axis=0))

    @triton.jit
    def plan_verify_publication(
        raw, requests, prefixes, ends, valid, table, output,
        count: tl.constexpr, request_count: tl.constexpr, table_columns: tl.constexpr,
        table_stride_row: tl.constexpr, table_stride_column: tl.constexpr,
        span: tl.constexpr, entries: tl.constexpr, ratio: tl.constexpr,
        full: tl.constexpr, trim_csa: tl.constexpr, pool_blocks: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        output += tl.program_id(0) * (count + 2)
        verify_publication_plan(
            raw, requests, prefixes, ends, valid, table, output, request_count, count,
            table_columns, table_stride_row, table_stride_column,
            span, entries, ratio, full, trim_csa, pool_blocks, count, BLOCK, False,
        )

    @triton.jit
    def plan_verify_publication_pool(
        descriptors, requests, prefixes, ends, valid, output, pool,
        REQUESTS: tl.constexpr, ROWS: tl.constexpr, FIELDS: tl.constexpr,
    ):
        desc = descriptors + pool * FIELDS
        raw = tl.load(desc).to(tl.pointer_type(tl.int64))
        table = tl.load(desc + 1).to(tl.pointer_type(tl.int32))
        table_rows = tl.load(desc + 2).to(tl.int32)
        table_columns = tl.load(desc + 3).to(tl.int32)
        table_stride_row = tl.load(desc + 4)
        table_stride_column = tl.load(desc + 5)
        span = tl.load(desc + 6).to(tl.int32)
        entries = tl.load(desc + 7).to(tl.int32)
        ratio = tl.load(desc + 8).to(tl.int32)
        full = tl.load(desc + 9) != 0
        trim_csa = tl.load(desc + 10) != 0
        blocks = tl.load(desc + 11).to(tl.int32)
        verify_publication_plan(
            raw, requests, prefixes, ends, valid, table, output,
            REQUESTS, table_rows, table_columns, table_stride_row, table_stride_column,
            span, entries, ratio, full, trim_csa, blocks, ROWS, ROWS, True,
        )

    @triton.jit
    def plan_verify_publication_batch(
        descriptors, requests, prefixes, ends, valid, output,
        REQUESTS: tl.constexpr, ROWS: tl.constexpr, FIELDS: tl.constexpr,
    ):
        pool = tl.program_id(0)
        plan_verify_publication_pool(
            descriptors, requests, prefixes, ends, valid, output + pool * (ROWS + 2),
            pool, REQUESTS, ROWS, FIELDS,
        )

    @triton.jit
    def plan_verify_publication_pair(
        target_desc, target_requests, target_prefixes, target_valid,
        draft_desc, draft_requests, draft_prefixes, draft_valid, ends, output,
        TARGET_POOLS: tl.constexpr, BATCH: tl.constexpr, ROWS: tl.constexpr, FIELDS: tl.constexpr,
    ):
        pool = tl.program_id(0)
        output += pool * (ROWS + 2)
        if pool < TARGET_POOLS:
            plan_verify_publication_pool(
                target_desc, target_requests, target_prefixes, ends, target_valid,
                output, pool, BATCH, ROWS, FIELDS,
            )
        else:
            plan_verify_publication_pool(
                draft_desc, draft_requests, draft_prefixes, ends, draft_valid,
                output, pool - TARGET_POOLS, BATCH, ROWS, FIELDS,
            )

    @triton.jit
    def unpack_verify_counts(row, packed_counts, WORD_ROWS: tl.constexpr):
        word = tl.where(row < WORD_ROWS, packed_counts[0], packed_counts[1]).to(tl.int64)
        return (word >> (3 * (row % WORD_ROWS))) & 7

    @triton.jit(do_not_specialize=["packed_counts", "expected_prefixes"])
    def prepare_verify_pair(
        supplied, target, draft, lengths, output, packed_counts, expected_prefixes,
        BATCH: tl.constexpr, WIDTH: tl.constexpr, WORD_ROWS: tl.constexpr,
    ):
        row = tl.arange(0, BATCH)
        prefix = tl.load(supplied + row).to(tl.int64)
        target_prefix = tl.load(target + row).to(tl.int64)
        draft_prefix = tl.load(draft + row).to(tl.int64)
        draft_length = tl.load(lengths + row)
        packed = tl.full((BATCH,), 0, tl.int64)
        for group in tl.static_range(len(expected_prefixes)):
            packed = tl.where(row // 3 == group, expected_prefixes[group], packed)
        expected = (packed >> (21 * (row % 3))) & ((1 << 21) - 1)
        target_bad = tl.max(((prefix != target_prefix) | (prefix != expected)).to(tl.int32), 0)
        draft_bad = tl.max(((prefix != draft_prefix) | (draft_length != WIDTH)).to(tl.int32), 0)
        counts = unpack_verify_counts(row, packed_counts, WORD_ROWS)
        tl.store(output + row, prefix + counts)
        tl.store(output + BATCH, tl.where(target_bad != 0, 1, tl.where(draft_bad != 0, 2, 0)))

    @triton.jit(do_not_specialize=[
        "packed_counts", "generation_floor", "table_flags", "max_seq_len", "live_limit",
    ])
    def prepare_verify_pair_from_receipt(
        supplied, target, draft, lengths, receipt, initial_flags, output,
        accepted_counts, accepted_tokens, vocab_size, lookahead_eos: tl.constexpr,
        generation_floor, table_flags, max_seq_len, live_limit,
        BATCH: tl.constexpr, WIDTH: tl.constexpr, WORD_ROWS: tl.constexpr, FLAG_BLOCK: tl.constexpr,
        WINDOW_WIDTH: tl.constexpr, WINDOW_BLOCK: tl.constexpr, DEVICE_COUNTS: tl.constexpr,
    ):
        row = tl.arange(0, BATCH)
        prefix = tl.load(supplied + row).to(tl.int64)
        packet_bad = tl.full((BATCH,), False, tl.int1)
        if DEVICE_COUNTS:
            counts = tl.load(accepted_counts + row)
            columns = tl.arange(0, WIDTH)
            tokens = tl.load(accepted_tokens + row[:, None] * WIDTH + columns[None, :])
            invalid = (tokens < 0) | (tokens >= vocab_size)
            if lookahead_eos >= 0:
                invalid |= tokens == lookahead_eos
            invalid &= columns[None, :] < counts[:, None]
            packet_bad = (counts <= 0) | (counts > WIDTH) | (tl.max(invalid.to(tl.int32), 1) != 0)
        else:
            counts = unpack_verify_counts(row, accepted_counts, WORD_ROWS)
        ends = prefix + counts
        replay_prefix = tl.load(receipt + 2 + BATCH + row)
        replay_width = tl.load(receipt + 2 + row)
        target_bad = (
            (prefix != replay_prefix) | (prefix != tl.load(target + row))
            | (replay_width != WIDTH) | (prefix < 0) | (prefix >= (1 << 21))
            | (prefix + WIDTH > max_seq_len) | ((counts != 0) & (ends > live_limit))
            | packet_bad
        )
        draft_bad = (prefix != tl.load(draft + row)) | (tl.load(lengths + row) != WIDTH)
        mismatch = (tl.load(receipt + 1) != 0) | (tl.load(receipt) <= generation_floor)
        flag = tl.arange(0, FLAG_BLOCK)
        mismatch |= tl.max(tl.load(initial_flags + flag, flag < table_flags, other=0), 0) != 0
        if WINDOW_WIDTH:
            # Match the history check in SharedVerifyTransaction. The first
            # row starts from the scheduler-provided history. Every other row
            # shifts that history by exactly one accepted input token.
            word = tl.arange(0, WINDOW_BLOCK)
            token_row, column = word // WINDOW_WIDTH, word % WINDOW_WIDTH
            token_base: tl.constexpr = 2 + 2 * BATCH
            window_base: tl.constexpr = token_base + BATCH * WIDTH
            live = word < BATCH * WIDTH * WINDOW_WIDTH
            window = tl.load(receipt + window_base + word, live, other=0)
            token = tl.load(receipt + token_base + token_row, live, other=0)
            shifted = live & (column != 0) & (token_row % WIDTH != 0)
            previous = tl.load(receipt + window_base + word - WINDOW_WIDTH - 1, shifted, other=0)
            history_bad = (live & (column == 0) & (window != token)) | (shifted & (window != previous))
            mismatch |= tl.max(history_bad.to(tl.int32), 0) != 0
        target_status = mismatch | (tl.max(target_bad.to(tl.int32), 0) != 0)
        draft_status = tl.max(draft_bad.to(tl.int32), 0) != 0
        tl.store(output + row, ends)
        tl.store(output + BATCH, tl.where(target_status, 1, tl.where(draft_status, 2, 0)))

    @triton.jit
    def validate_verify_pair(
        layout, target_plans, draft_plans, flags, status,
        BATCH: tl.constexpr, ROWS: tl.constexpr, FLAGS: tl.constexpr,
        TARGET_POOLS: tl.constexpr, DRAFT_POOLS: tl.constexpr, BLOCK: tl.constexpr,
    ):
        lane = tl.arange(0, BLOCK)
        layout_status = tl.load(layout + BATCH).to(tl.int32)
        table_mismatch = tl.load(flags + lane, lane < FLAGS, other=0)
        first = tl.min(tl.where(table_mismatch != 0, lane, FLAGS), 0)
        offset = lane * (ROWS + 2) + ROWS + 1
        target_bad = tl.max(tl.load(target_plans + offset, lane < TARGET_POOLS, other=0), 0)
        draft_bad = tl.max(tl.load(draft_plans + offset, lane < DRAFT_POOLS, other=0), 0)
        slot_status = tl.where(target_bad != 0, 3, tl.where(draft_bad != 0, 4, 0))
        checked = tl.where(first < FLAGS, first + 5, slot_status)
        tl.store(status, tl.where(layout_status != 0, layout_status, checked))

    @triton.jit
    def copy_verify_publication_row(
        desc, slot, backup, status, row,
        BLOCK: tl.constexpr, WRITE: tl.constexpr, RESTORE: tl.constexpr, CHECKED: tl.constexpr,
    ):
        ready = slot >= 0
        if CHECKED:
            ready = ready & (tl.load(status) == 0)
        if ready:
            native = tl.load(desc).to(tl.pointer_type(tl.int32))
            payload = tl.load(desc + 1).to(tl.pointer_type(tl.int32))
            entries = tl.load(desc + 2).to(tl.int32)
            stride = tl.load(desc + 3)
            width = tl.load(desc + 4).to(tl.int32)
            planar = tl.load(desc + 5) != 0
            backup_start = tl.load(desc + 6)
            column = tl.arange(0, BLOCK)
            block, offset = slot // entries, slot % entries
            physical = tl.where(
                planar,
                tl.where(column < 16, offset * 16 + column, entries * 16 + offset),
                offset * width + column,
            )
            native = native + block * stride + physical
            saved = backup + backup_start + row * width + column
            if WRITE:
                source = saved if RESTORE else payload + row * width + column
                value = tl.load(source, column < width, other=0)
                tl.store(native, value, column < width)
            else:
                value = tl.load(native, column < width, other=0)
                tl.store(saved, value, column < width)

    @triton.jit
    def copy_verify_publication_batch(
        descriptors, plans, backup, status, ROWS: tl.constexpr, FIELDS: tl.constexpr,
        BLOCK: tl.constexpr, WRITE: tl.constexpr, RESTORE: tl.constexpr, CHECKED: tl.constexpr,
    ):
        pool, row = tl.program_id(0), tl.program_id(1)
        slot = tl.load(plans + pool * (ROWS + 2) + row)
        copy_verify_publication_row(
            descriptors + pool * FIELDS, slot, backup, status, row,
            BLOCK, WRITE, RESTORE, CHECKED,
        )

    @triton.jit
    def copy_verify_publication_pair(
        target_desc, draft_desc, plans, backup, status,
        TARGET_POOLS: tl.constexpr, TARGET_WORDS: tl.constexpr,
        ROWS: tl.constexpr, FIELDS: tl.constexpr,
        TARGET_BLOCK: tl.constexpr, DRAFT_BLOCK: tl.constexpr, WRITE: tl.constexpr,
    ):
        pool, row = tl.program_id(0), tl.program_id(1)
        slot = tl.load(plans + pool * (ROWS + 2) + row)
        if pool < TARGET_POOLS:
            copy_verify_publication_row(
                target_desc + pool * FIELDS, slot, backup, status, row,
                TARGET_BLOCK, WRITE, False, True,
            )
        else:
            copy_verify_publication_row(
                draft_desc + (pool - TARGET_POOLS) * FIELDS, slot, backup + TARGET_WORDS, status,
                row, DRAFT_BLOCK, WRITE, False, True,
            )

    @triton.jit
    def packed_rows(
        pool,
        slots,
        rows,
        count: tl.constexpr,
        width: tl.constexpr,
        entries: tl.constexpr,
        pool_blocks: tl.constexpr,
        pool_stride: tl.constexpr,
        planar: tl.constexpr,
        write: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        slot = tl.load(slots + row).to(tl.int64)
        block, offset = slot // entries, slot % entries
        if planar:
            physical_column = tl.where(
                column < 64,
                offset * 64 + column,
                entries * 64 + offset * 4 + column - 64,
            )
        else:
            physical_column = offset * width + column
        valid = (slot >= 0) & (block > 0) & (block < pool_blocks)
        pool_ptr = pool + block * pool_stride + physical_column
        rows_ptr = rows + row * width + column
        if write:
            value = tl.load(rows_ptr, column < width, other=0)
            tl.store(pool_ptr, value, valid & (column < width))
        else:
            value = tl.load(pool_ptr, valid & (column < width), other=0)
            tl.store(rows_ptr, value, column < width)

    @triton.jit
    def store_cp_prefill_rows(
        pool, table, rows, start, first,
        POOL_STRIDE: tl.constexpr, TABLE_STRIDE: tl.constexpr, WIDTH: tl.constexpr,
        ENTRIES: tl.constexpr, PAGE: tl.constexpr, OWNER: tl.constexpr,
        CP: tl.constexpr, RANK: tl.constexpr, PLANAR: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        owned = first + tl.program_id(0).to(tl.int64)
        logical = (owned // OWNER * CP + RANK) * OWNER + owned % OWNER
        block = tl.load(table + (owned // PAGE) * TABLE_STRIDE).to(tl.int64)
        offset = owned % PAGE
        column = tl.arange(0, BLOCK)
        if PLANAR:
            target = tl.where(column < 64, offset * 64 + column,
                              ENTRIES * 64 + offset * 4 + column - 64)
        else:
            target = offset * WIDTH + column
        value = tl.load(rows + (logical - start) * WIDTH + column, column < WIDTH, other=0)
        tl.store(pool + block * POOL_STRIDE + target, value, column < WIDTH)

    @triton.jit
    def store_local_prefill_segments(
        pool, packed, plan, stride, WIDTH: tl.constexpr, ENTRIES: tl.constexpr,
        PLANAR: tl.constexpr, TILE: tl.constexpr,
    ):
        segment = tl.program_id(0)
        block = tl.load(plan + 4 * segment).to(tl.int64)
        entry = tl.load(plan + 4 * segment + 1)
        count = tl.load(plan + 4 * segment + 2)
        start = tl.load(plan + 4 * segment + 3)
        word = tl.program_id(1) * TILE + tl.arange(0, TILE)
        row, col = word // WIDTH, word % WIDTH
        ring = (entry + row) % ENTRIES
        if PLANAR:
            target = tl.where(col < 16, ring * 16 + col, ENTRIES * 16 + ring)
        else:
            target = ring * WIDTH + col
        value = tl.load(packed + start.to(tl.int64) * WIDTH + word, row < count, other=0)
        tl.store(pool + block * stride + target, value, row < count)

    @triton.jit
    def store_prefill_csa(pool, plan, rows, scores, WIDTH: tl.constexpr, SEPARATE: tl.constexpr):
        item = tl.program_id(0).to(tl.int64)
        target = tl.load(plan + 2 * item)
        source = tl.load(plan + 2 * item + 1)
        if SEPARATE:
            column = tl.arange(0, WIDTH // 2)
            value = tl.load(rows + source * (WIDTH // 2) + column)
            score = tl.load(scores + source * (WIDTH // 2) + column)
            tl.store(pool + target + column, value)
            tl.store(pool + target + WIDTH // 2 + column, score)
        else:
            column = tl.arange(0, WIDTH)
            value = tl.load(rows + source * WIDTH + column)
            tl.store(pool + target + column, value)

    @triton.jit
    def assemble_cp_prefill_indices(
        metadata, positions, selected, indices, lengths, position_stride,
        selected_row_stride, selected_col_stride,
        TOPK: tl.constexpr, RATIO: tl.constexpr, WINDOW: tl.constexpr,
        WIDTH: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        column = tl.arange(0, BLOCK)
        position = tl.load(positions + row * position_stride)
        swa_base = tl.load(metadata + row * 4 + 2)
        swa_first = tl.load(metadata + row * 4 + 3)
        swa_position = position - WINDOW + 1 + column - TOPK
        swa_live = (column >= TOPK) & (column < TOPK + WINDOW) & (swa_position >= swa_first)
        values = tl.where(swa_live, swa_base + swa_position - swa_first, -1)
        if TOPK:
            global_base = tl.load(metadata + row * 4)
            count = tl.load(metadata + row * 4 + 1)
            entry = tl.load(selected + row * selected_row_stride + column * selected_col_stride,
                            column < TOPK, other=-1)
            global_live = (column < TOPK) & (column < (position + 1) // RATIO) & (entry >= 0) & (entry < count)
            values = tl.where(global_live, global_base + entry, values)
        values = values.to(tl.int32)
        live = values >= 0
        rank = tl.cumsum(live.to(tl.int32))
        length = tl.sum(live.to(tl.int32), 0)
        destination = tl.where(live, rank - 1, length + column - rank)
        tl.store(indices + row * WIDTH + destination, values, column < TOPK + WINDOW)
        tl.store(indices + row * WIDTH + column, -1, (column >= TOPK + WINDOW) & (column < WIDTH))
        tl.store(lengths + row, length)

    return SimpleNamespace(
        triton=triton, position_slots=position_slots, packed_rows=packed_rows,
        plan_verify_publication=plan_verify_publication,
        plan_verify_publication_batch=plan_verify_publication_batch,
        plan_verify_publication_pair=plan_verify_publication_pair,
        prepare_verify_pair=prepare_verify_pair,
        prepare_verify_pair_from_receipt=prepare_verify_pair_from_receipt,
        validate_verify_pair=validate_verify_pair,
        copy_verify_publication_batch=copy_verify_publication_batch,
        copy_verify_publication_pair=copy_verify_publication_pair,
        store_cp_prefill_rows=store_cp_prefill_rows, store_prefill_csa=store_prefill_csa,
        store_local_prefill_segments=store_local_prefill_segments,
        assemble_cp_prefill_indices=assemble_cp_prefill_indices,
    )


def write_local_prefill_segments(pool, packed, segments, *, planar=False):
    """Launch once for validated, nonoverlapping native page segments."""
    from rtp_llm.models_py.modules.dsv41.fp8._v41_swa_metadata import _upload

    kernels = _kernels()
    width = packed.shape[1] // 4
    plan = _upload(segments, packed.device, torch.int32)
    tile = 256
    columns = kernels.triton.cdiv(max(segment[2] for segment in segments) * width, tile)
    kernels.store_local_prefill_segments[(len(segments), columns)](
        pool.tensor.view(torch.int32), packed.view(torch.int32), plan, pool.tensor.stride(0) // 4,
        width, pool.entries, planar, tile, num_warps=4,
    )


def _owned_before(end, span, owned_start, owned_count):
    cycles, tail = divmod(end, span)
    return cycles * owned_count + min(max(tail - owned_start, 0), owned_count)


def try_assemble_cp_prefill_indices(metadata, positions, selected, ratio, window, width):
    """Assemble and compact the stable global-then-SWA sparse row in one launch."""
    rows = positions.numel()
    if not (
        positions.is_cuda and positions.ndim == 1 and positions.dtype == torch.int64
        and metadata.shape == (rows, 4) and metadata.is_contiguous()
        and metadata.dtype == torch.int64 and metadata.device == positions.device
    ):
        return None
    topk = 0
    selected_strides = (0, 0)
    if selected is not None:
        if not (selected.ndim == 2 and selected.shape[0] == rows and ratio > 0
                and selected.device == positions.device and selected.dtype in (torch.int32, torch.int64)):
            return None
        topk = selected.shape[1]
        selected_strides = selected.stride()
    if not 0 < window <= topk + window <= width:
        return None
    indices = torch.empty((rows, 1, width), dtype=torch.int32, device=positions.device)
    lengths = torch.empty(rows, dtype=torch.int32, device=positions.device)
    if rows:
        kernels = _kernels()
        kernels.assemble_cp_prefill_indices[(rows,)](
            metadata, positions, selected, indices, lengths, positions.stride(0),
            *selected_strides, topk, ratio, window, width, kernels.triton.next_power_of_2(width),
        )
    return indices, lengths


def try_write_cp_prefill_rows(pool, placement, host_table, request, start, rows, *, planar):
    """Store locally owned entries directly into the scheduler's kernel pages."""
    ratio = placement.ratio
    if start % ratio or pool.span % ratio:
        return None
    start //= ratio
    page = pool.span // ratio
    owner = placement.physical_span // ratio
    if page > pool.entries or owner % page:
        return None
    cycle = owner * placement.size
    rank_start = owner * placement.rank
    first = _owned_before(start, cycle, rank_start, owner)
    stop = _owned_before(start + rows.shape[0], cycle, rank_start, owner)
    if first == stop:
        return 0
    page_end = (stop - 1) // page + 1
    if page_end > host_table.shape[1]:
        return None
    blocks = host_table[request, first // page:page_end].tolist()
    if len(set(blocks)) != len(blocks) or any(not 0 <= block < pool.tensor.shape[0] for block in blocks):
        return None
    kernels = _kernels()
    kernels.store_cp_prefill_rows[(stop - first,)](
        pool.tensor, pool.table[request], rows, start, first, pool.tensor.stride(0),
        pool.table.stride(1), rows.shape[1], pool.entries, page, owner, placement.size,
        placement.rank, planar, kernels.triton.next_power_of_2(rows.shape[1]),
    )
    return stop - first


def try_write_prefill_csa(pool, placement, host_table, request, start, length, rows, *, scores=None):
    """Deduplicate latest raw states by physical address on the host."""
    end = start + rows.shape[0]
    last_page = (end - 1) // pool.span + 1
    if end > length or last_page > host_table.shape[1]:
        return None
    entries = pool.entries
    owned_start = placement.rank * entries
    cycle = placement.full_entries
    first_page = start // pool.span
    width = rows.shape[1] if scores is None else 2 * rows.shape[1]
    plan = {}
    for page, block in enumerate(host_table[request, first_page:last_page].tolist(), first_page):
        begin = max(start, page * pool.span)
        stop = min(end, (page + 1) * pool.span)
        if block == -1 and stop <= length - length % 2:
            continue
        if not 0 <= block < pool.tensor.shape[0]:
            return None
        for offset in range(entries):
            last = stop - 1 - (stop - 1 - owned_start - offset) % cycle
            if last >= begin:
                target = block * pool.tensor.stride(0) + offset * width
                plan[target] = last - start
    if plan:
        indices = torch.tensor(tuple(plan.items()), dtype=torch.int64).to(pool.tensor.device, non_blocking=True)
        _kernels().store_prefill_csa[(len(plan),)](pool.tensor, indices, rows, scores, width, scores is not None)
    owned = _owned_before(end, cycle, owned_start, entries) - _owned_before(start, cycle, owned_start, entries)
    return owned, len(plan)


def position_slots(
    positions: torch.Tensor,
    table: torch.Tensor,
    *,
    span: int,
    entries: int,
    ratio: int,
    full: bool,
    pool_blocks: int,
) -> torch.Tensor:
    """Map batch-major raw token positions to packed-entry physical slots."""
    if positions.ndim < 1 or positions.shape[0] > table.shape[0]:
        raise ValueError("Graph positions must have a batch axis covered by the table")
    positions = positions.to(dtype=torch.int64).contiguous()
    result = torch.empty_like(positions)
    count = positions.numel()
    if count == 0:
        return result
    columns = count // positions.shape[0]
    if positions.device.type == "cuda":
        kernels = _kernels()
        kernels.position_slots[(kernels.triton.cdiv(count, 128),)](
            positions,
            table,
            result,
            count,
            columns,
            table.shape[0],
            table.shape[1],
            table.stride(0),
            table.stride(1),
            span,
            entries,
            ratio,
            full,
            pool_blocks,
            BLOCK=128,
            num_warps=4,
        )
        return result
    flat = positions.reshape(positions.shape[0], columns)
    logical = flat.div(span, rounding_mode="floor")
    requests = torch.arange(flat.shape[0], device=table.device)[:, None]
    block = table[requests, logical.clamp(0, table.shape[1] - 1)].long()
    offset = (
        flat.remainder(span).div(ratio, rounding_mode="floor")
        if full
        else flat.remainder(entries)
    )
    valid = (
        (flat >= 0)
        & (logical < table.shape[1])
        & (block > 0)
        & (block < pool_blocks)
        & (offset < entries)
    )
    result.copy_(torch.where(valid, block * entries + offset, -1).reshape_as(result))
    return result


def try_plan_verify_publication(
    raw, requests, prefixes, ends, valid, table, output, *,
    span, entries, ratio, full, trim_csa, pool_blocks,
):
    """Write unique physical slots, accepted count, and an invalid-slot flag."""
    count = raw.numel()
    if (
        not raw.is_cuda or not 0 < count <= 64 or raw.shape != (count,)
        or valid.shape != raw.shape or valid.dtype != torch.bool
        or requests.shape != raw.shape or prefixes.ndim != 1
        or ends.shape != prefixes.shape or output.shape != (count + 2,)
        or output.dtype != torch.int64 or table.ndim != 2
        or table.shape[0] < count or table.dtype not in (torch.int32, torch.int64)
        or ratio not in (1, 2) or span <= 0 or entries <= 0
        or any(t.dtype not in (torch.int32, torch.int64) for t in (raw, requests, prefixes, ends))
        or any(
            t.device != raw.device or not t.is_contiguous()
            for t in (raw, requests, prefixes, ends, valid, output)
        )
        or table.device != raw.device
    ):
        return False
    kernels = _kernels()
    kernels.plan_verify_publication[(1,)](
        raw, requests, prefixes, ends, valid, table, output, count,
        prefixes.numel(), table.shape[1], *table.stride(), span, entries, ratio, full, trim_csa,
        pool_blocks, kernels.triton.next_power_of_2(count), num_warps=4,
    )
    return True


class BatchedVerifyPublication:
    """Static pool descriptors for a Verify journal and its native cache."""

    @classmethod
    def try_create(cls, pools, rows, device, *, async_descriptors=False):
        if rows <= 0 or rows & (rows - 1) or device.type != "cuda":
            return None
        plan, transfer, storage, ranges = [], [], [], []
        words_per_row = max_words = 0
        for raw, payload, pool, table, span, entries, ratio, full, trim, planar in pools:
            if (
                any(t.device != device or t.data_ptr() % 4 for t in (raw, payload, pool, table))
                or raw.shape != (rows,) or raw.dtype != torch.int64 or not raw.is_contiguous()
                or payload.ndim != 2 or payload.shape[0] != rows or not payload.is_contiguous()
                or pool.ndim != 2 or pool.dtype != payload.dtype or not pool.is_contiguous()
                or pool.dtype not in (torch.uint8, torch.float32) or pool.shape[0] <= 1
                or table.ndim != 2 or min(table.shape) <= 0 or table.dtype != torch.int32
                or span <= 0 or entries <= 0 or ratio not in (1, 2)
            ):
                return None
            element_bytes = pool.element_size()
            width = payload.shape[1] * element_bytes
            stride = pool.stride(0) * element_bytes
            if (
                not 0 < width <= 4096 or width % 4 or stride % 4
                or pool.shape[1] < payload.shape[1] * entries
                or (planar and (pool.dtype != torch.uint8 or width != 68))
            ):
                return None
            width_words = width // 4
            plan.append((
                raw.data_ptr(), table.data_ptr(), *table.shape, *table.stride(),
                span, entries, ratio, full, trim, pool.shape[0],
            ))
            transfer.append((
                pool.data_ptr(), payload.data_ptr(), entries, stride // 4,
                width_words, planar, words_per_row * rows,
            ))
            words_per_row += width_words
            max_words = max(max_words, width_words)
            storage.extend((raw, payload, pool, table))
            ranges.append((pool.data_ptr(), pool.data_ptr() + pool.numel() * element_bytes))
        ranges.sort()
        # Pool-level launch ordering matters if a native allocation aliases
        # another pool. Keep the ordered fallback for those layouts.
        if not plan or any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
            return None
        return cls(
            plan, transfer, storage, ranges, rows, words_per_row, max_words, device,
            async_descriptors=async_descriptors,
        )

    def __init__(self, plan, transfer, storage, ranges, rows, words_per_row, max_words, device, *, async_descriptors):
        def descriptor(values):
            if async_descriptors:
                return torch.tensor(values, dtype=torch.int64).pin_memory().to(device, non_blocking=True)
            return torch.tensor(values, dtype=torch.int64, device=device)

        self.plan = descriptor(plan)
        self.transfer = descriptor(transfer)
        # Integer descriptors borrow addresses. Keep the referenced tensors
        # alive for at least as long as the descriptors.
        self._storage = storage
        self._native_ranges = ranges
        self._table_layouts = frozenset(
            (table.data_ptr(), table.shape, table.stride()) for table in storage[3::4]
        )
        self._joint_stream = None
        self._joint_workspace_lock = Lock()
        self._joint_workspace = None
        self.rows = rows
        self.backup_words = rows * words_per_row
        self.max_words = max_words

    def _record_joint_use(self, stream):
        if stream != self._joint_stream:
            for tensor in (self.plan, self.transfer, *self._storage):
                tensor.record_stream(stream)
            self._joint_stream = stream

    def _copy(self, plans, backup, *, write=False, restore=False, status=None):
        kernels = _kernels()
        kernels.copy_verify_publication_batch[(plans.shape[0], self.rows)](
            self.transfer, plans, backup, plans if status is None else status,
            self.rows, self.transfer.shape[1],
            BLOCK=kernels.triton.next_power_of_2(self.max_words),
            WRITE=write, RESTORE=restore, CHECKED=status is not None, num_warps=4,
        )

    def _plan(self, requests, prefixes, ends, valid):
        kernels = _kernels()
        pools = self.plan.shape[0]
        plans = self.plan.new_empty((pools, self.rows + 2))
        kernels.plan_verify_publication_batch[(pools,)](
            self.plan, requests, prefixes, ends, valid, plans,
            prefixes.numel(), self.rows, self.plan.shape[1], num_warps=4,
        )
        return plans

    def publish(self, requests, prefixes, ends, valid):
        if (
            requests.shape != (self.rows,) or requests.dtype != torch.int64
            or valid.shape != requests.shape or valid.dtype != torch.bool
            or prefixes.ndim != 1 or ends.shape != prefixes.shape
            or prefixes.dtype not in (torch.int32, torch.int64) or ends.dtype != prefixes.dtype
            or any(
                t.device != self.plan.device or not t.is_contiguous()
                for t in (requests, prefixes, ends, valid)
            )
        ):
            return None
        plans = self._plan(requests, prefixes, ends, valid)
        count, invalid = plans[:, self.rows:].sum(dim=0).tolist()
        if invalid:
            raise RuntimeError("accepted verify journal row has no native slot")
        if count:
            backup = torch.empty(self.backup_words, dtype=torch.int32, device=plans.device)
            self._copy(plans, backup)
            try:
                self._copy(plans, backup, write=True)
            except Exception:
                self._copy(plans, backup, write=True, restore=True)
                raise
        return count


def _verify_pair_inputs_supported(side, batch, rows, device):
    publisher, requests, prefixes, valid, checks = side[:5]
    return (
        isinstance(publisher, BatchedVerifyPublication)
        and publisher.rows == rows and publisher.plan.device == device
        and all(isinstance(t, torch.Tensor) for t in (requests, prefixes, valid))
        and requests.shape == (rows,) and requests.dtype == torch.int64
        and valid.shape == (rows,) and valid.dtype == torch.bool
        and prefixes.shape == (batch,) and prefixes.dtype in (torch.int32, torch.int64)
        and all(t.device == device and t.is_contiguous() for t in (requests, prefixes, valid))
        and isinstance(checks, tuple) and bool(checks)
        and all(
            isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
            and a.ndim == 2 and b.ndim == 2 and a.device == device and b.device == device
            and a.dtype == b.dtype and a.dtype in (torch.int32, torch.int64)
            and min(a.size(0), b.size(0)) >= batch and 0 < b.size(1) <= a.size(1)
            for _, a, b in checks
        )
        and publisher._table_layouts == {
            (captured.data_ptr(), captured.shape, captured.stride()) for _, captured, _ in checks
        }
    )


def _launch_joint_table_checks(single, batched, captured, live, geometry, offsets, flags, batch, block, stream):
    for snapshot, current in zip(captured, live):
        snapshot.record_stream(stream)
        current.record_stream(stream)
    if len(captured) <= 8:
        args = [value for snapshot, current, shape, end in zip(captured, live, geometry, offsets[1:])
                for value in (snapshot, current, *shape, end)]
        args += [captured[0], live[0], *geometry[0], offsets[-1]] * (8 - len(captured))
        batched[(offsets[-1],)](
            flags, batch, block, len(captured), *args, num_warps=4,
        )
        return
    for snapshot, current, shape, start, end in zip(captured, live, geometry, offsets, offsets[1:]):
        single[(end - start,)](
            snapshot, current, flags[start:end], batch, *shape, block, num_warps=4,
        )

def _copy_verify_pair(kernels, target, draft, plans, backup, status, *, write=False):
    kernels.copy_verify_publication_pair[(plans.shape[0], target.rows)](
        target.transfer, draft.transfer, plans, backup, status,
        target.plan.shape[0], target.backup_words, target.rows, target.transfer.shape[1],
        TARGET_BLOCK=kernels.triton.next_power_of_2(target.max_words),
        DRAFT_BLOCK=kernels.triton.next_power_of_2(draft.max_words),
        WRITE=write, num_warps=4,
    )


class _JointVerifyWorkspace:
    @classmethod
    def try_create(cls, target, draft, stream, batch, flag_capacity):
        try:
            host_status = torch.empty(1, dtype=torch.int32, device="cpu", pin_memory=True)
        except RuntimeError:
            return None
        return cls(target, draft, stream, batch, flag_capacity, host_status)

    def __init__(self, target, draft, stream, batch, flag_capacity, host_status):
        self.peer = weakref.ref(draft)
        self.stream = stream
        self.host_status = host_status
        device = target.plan.device
        target_pools = target.plan.shape[0]
        total_pools = target_pools + draft.plan.shape[0]
        self.layout = torch.empty(batch + 1, dtype=torch.int64, device=device)
        self.status = torch.empty_like(host_status, device=device)
        self.flags = torch.empty(flag_capacity, dtype=torch.int32, device=device)
        self.plans = target.plan.new_empty((total_pools, target.rows + 2))
        self.target_plans = self.plans[:target_pools]
        self.draft_plans = self.plans[target_pools:]
        self.ready = torch.cuda.Event()
        self.status_copy_stream = None
        self.mapped_receipt = None
        self.validated = None
        self.backup = None
        self.backup_words = target.backup_words + draft.backup_words

    def get_backup(self):
        if self.backup is None:
            self.backup = torch.empty(self.backup_words, dtype=torch.int32, device=self.plans.device)
        return self.backup


@contextmanager
def _borrow_joint_workspace(target, draft, stream, batch, flag_count):
    lock = target._joint_workspace_lock
    if lock.acquire(blocking=False):
        try:
            workspace = target._joint_workspace
            if workspace is None:
                workspace = _JointVerifyWorkspace.try_create(target, draft, stream, batch, 1024)
                target._joint_workspace = workspace
            if workspace is None or (workspace.peer() is draft and workspace.stream == stream):
                # Hold the lease until the host has read the pinned result.
                # Prior writes and exception rollback are ordered on this stream.
                yield workspace
                return
        finally:
            lock.release()
    yield _JointVerifyWorkspace.try_create(target, draft, stream, batch, flag_count)


def _verify_tensor_layout(tensor):
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device


@dataclass(frozen=True)
class VerifyPublicationReceipt:
    replay: object
    bindings: _PendingVerifyTableCheck
    staged_completion: int
    max_seq_len: int
    live_limit: int
    engram_width: int


def _wait_for_joint_publication_status(ready, replay_check, mapped_receipt=None):
    if mapped_receipt is not None:
        mapped_receipt.wait()
        return
    if replay_check is not None and _EARLY_PUBLICATION_WAKE:
        # All publication work is already queued. Wake on the earlier replay
        # receipt so host scheduling can overlap the remaining GPU work.
        replay_check.replay.ready.synchronize()
        deadline = time.perf_counter_ns() + 400_000
        while not ready.query():
            if time.perf_counter_ns() >= deadline:
                ready.synchronize()
                break
        return
    ready.synchronize()


class _PreparedVerifyPair:
    def __init__(self, target, draft, prefixes, stream, kernels, tables, table_args, block):
        self.target, self.draft, self.prefixes = target, draft, prefixes
        self.device = prefixes.device
        self.stream = stream
        self.kernels, self.tables = kernels, tables
        self.table_args, self.block = table_args, block
        self.layouts = tuple(
            (tensor, _verify_tensor_layout(tensor))
            for tensor in (prefixes, *table_args[0], *table_args[1])
        )
        self.target_pools, self.draft_pools = target[0].plan.shape[0], draft[0].plan.shape[0]

    def publish(
        self, counts, expected_prefixes=None, *, replay_check=None, accepted_tokens=None,
        vocab_size=0, on_publication_enqueued=None, lookahead_eos=-1, on_publication_validated=None,
        write_draft=None,
    ) -> bool:
        """Validate and publish both KV journals on the bound stream."""
        batch, width, rows = self.prefixes.numel(), _VERIFY_PAIR_WIDTH, self.target[0].rows
        word_rows = _VERIFY_PAIR_COUNT_WORD_ROWS
        device_counts = accepted_tokens is not None
        if on_publication_validated is not None and on_publication_enqueued is not None:
            raise ValueError("select a single KV publication callback")
        if (on_publication_enqueued is not None or on_publication_validated is not None) and not device_counts:
            raise ValueError("publication enqueue callback requires device acceptance")
        if device_counts:
            if replay_check is None or not 0 < vocab_size < (1 << 31):
                return False
            for tensor, shape in ((counts, (batch,)), (accepted_tokens, (batch, width))):
                if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.device != self.device
                        or tensor.dtype != torch.int32 or not tensor.is_contiguous()):
                    return False
            count_args = counts
        else:
            if (not isinstance(counts, tuple) or len(counts) != batch
                    or any(type(count) is not int or not 0 <= count <= width for count in counts)):
                return False
            # Reserve bit 63 so the scalar ABI is always signed i64.
            count_args = tuple(
                sum(count << (3 * index) for index, count in enumerate(counts[start:start + word_rows])) - (1 << 63)
                for start in (0, word_rows)
            )
        if replay_check is None:
            if (
                not isinstance(expected_prefixes, tuple) or len(expected_prefixes) != batch
                or any(type(prefix) is not int or not 0 <= prefix < (1 << 21) for prefix in expected_prefixes)
            ):
                return False
            expected = []
            for start in range(0, batch, 3):
                word = sum(prefix << (21 * offset) for offset, prefix in enumerate(expected_prefixes[start:start + 3]))
                # Keep small words in the signed i64 ABI. The decoder masks out bit 63.
                expected.append(word if word >= (1 << 32) else word - (1 << 63))
        prefixes = self.prefixes
        device = self.device
        stream = self.stream
        kernels = self.kernels
        target_pub, target_requests, target_prefixes, target_valid, target_checks = self.target
        draft_pub, draft_requests, draft_prefixes, draft_valid, draft_checks, lengths = self.draft
        target_pools, draft_pools = self.target_pools, self.draft_pools
        offsets = self.table_args[-1]
        flag_count = offsets[-1]
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.current_stream(device) != stream:
                return False
            if any(_verify_tensor_layout(tensor) != layout for tensor, layout in self.layouts):
                return False
            with _borrow_joint_workspace(target_pub, draft_pub, stream, batch, flag_count) as workspace:
                if workspace is None:
                    return False
                target_pub._record_joint_use(stream)
                draft_pub._record_joint_use(stream)
                for value in (
                    prefixes, lengths, target_requests, target_prefixes, target_valid,
                    draft_requests, draft_prefixes, draft_valid,
                ):
                    value.record_stream(stream)
                layout, status, flags, plans = workspace.layout, workspace.status, workspace.flags, workspace.plans
                target_plans, draft_plans = workspace.target_plans, workspace.draft_plans
                if replay_check is None:
                    kernels.prepare_verify_pair[(1,)](
                        prefixes, target_prefixes, draft_prefixes, lengths, layout, count_args,
                        tuple(expected), batch, width, word_rows, num_warps=1,
                    )
                else:
                    gpu_receipt = replay_check.replay.device_result(stream)
                    initial_flags = replay_check.bindings.device_flags(stream)
                    if initial_flags.numel() > 1024:
                        return False
                    kernels.prepare_verify_pair_from_receipt[(1,)](
                        prefixes, target_prefixes, draft_prefixes, lengths, gpu_receipt, initial_flags, layout,
                        count_args, accepted_tokens, vocab_size, lookahead_eos,
                        replay_check.staged_completion, initial_flags.numel(),
                        replay_check.max_seq_len, replay_check.live_limit,
                        batch, width, word_rows, 1024, replay_check.engram_width,
                        kernels.triton.next_power_of_2(max(1, rows * replay_check.engram_width)),
                        device_counts, num_warps=4,
                    )
                kernels.plan_verify_publication_pair[(target_pools + draft_pools,)](
                    target_pub.plan, target_requests, target_prefixes, target_valid,
                    draft_pub.plan, draft_requests, draft_prefixes, draft_valid, layout, plans,
                    target_pools, batch, rows, target_pub.plan.shape[1], num_warps=4,
                )
                _launch_joint_table_checks(
                    *self.tables, *self.table_args, flags, batch, _VERIFY_PAIR_TABLE_BLOCK, stream,
                )
                kernels.validate_verify_pair[(1,)](
                    layout, target_plans, draft_plans, flags, status, batch, rows, flag_count,
                    target_pools, draft_pools, self.block, num_warps=4,
                )
                zero_overhead = os.environ.get("RTP_V41_PPU_ZERO_OVERHEAD_SCHEDULER") == "1"
                overlap_status = on_publication_validated is not None or (on_publication_enqueued is not None and zero_overhead)
                if overlap_status:
                    if workspace.status_copy_stream is None:
                        workspace.status_copy_stream = torch.cuda.Stream(device=device)
                        workspace.validated = torch.cuda.Event()
                    workspace.validated.record(stream)
                else:
                    workspace.host_status.copy_(status, non_blocking=True)
                    workspace.ready.record(stream)
                writes_enqueued = False

                def enqueue_writes():
                    nonlocal writes_enqueued
                    if writes_enqueued:
                        return
                    writes_enqueued = True
                    if not device_counts and not any(counts):
                        return
                    target_words = target_pub.backup_words
                    backup = workspace.get_backup()
                    _copy_verify_pair(kernels, target_pub, draft_pub, plans, backup, status)
                    try:
                        if write_draft is None:
                            _copy_verify_pair(kernels, target_pub, draft_pub, plans, backup, status, write=True)
                        else:
                            target_pub._copy(target_plans, backup[:target_words], write=True, status=status)
                            write_draft(draft_plans, status)
                    except Exception:
                        rollback_error = None
                        # A combined launch may have reached both journals. Restore
                        # both saved ranges in reverse order on the same stream.
                        for pub, side_plan, saved in (
                            (draft_pub, draft_plans, backup[target_words:]),
                            (target_pub, target_plans, backup[:target_words]),
                        ):
                            try:
                                pub._copy(side_plan, saved, write=True, restore=True, status=status)
                            except Exception as error:
                                rollback_error = error
                        if rollback_error is not None:
                            raise RuntimeError("joint Verify KV publication rollback failed") from rollback_error
                        raise
                # Submit the backup and direct KV writes before the next Proposal queues its EP vote.
                # The Proposal's replay event then covers the writes already queued on this stream.
                if on_publication_validated is None or write_draft is not None:
                    enqueue_writes()
                if overlap_status:
                    # Arm the status copy before the submitter prepares and queues
                    # the next Draft, so the host receipt can overlap that work.
                    try:
                        with torch.cuda.stream(workspace.status_copy_stream):
                            workspace.status_copy_stream.wait_event(workspace.validated)
                            workspace.host_status.copy_(status, non_blocking=True)
                            if zero_overhead:
                                if workspace.mapped_receipt is None:
                                    from librtp_compute_ops import _PpuPublicationReceipt

                                    workspace.mapped_receipt = _PpuPublicationReceipt()
                                workspace.mapped_receipt.record()
                            else:
                                workspace.ready.record(workspace.status_copy_stream)
                        if on_publication_validated is not None:
                            # The submitter can overlap the real EP decision with the two device copies.
                            # Its Draft stream fences these writes before its first model kernel.
                            on_publication_validated(status, enqueue_writes)
                            enqueue_writes()
                        else:
                            on_publication_enqueued(status)
                        _wait_for_joint_publication_status(
                            workspace.ready, replay_check, workspace.mapped_receipt if zero_overhead else None,
                        )
                    except BaseException:
                        workspace.status_copy_stream.synchronize()
                        raise
                else:
                    if on_publication_enqueued is not None:
                        on_publication_enqueued(status)
                    _wait_for_joint_publication_status(workspace.ready, replay_check)
                outcome = int(workspace.host_status.item())
        if replay_check is not None and outcome:
            # No rows are copied on a nonzero device result. Read the original
            # receipts with the ordinary host validator to preserve its errors.
            return False
        if outcome == 1:
            raise ValueError("stale acceptance: scheduler request/order/prefix mismatch")
        if outcome == 2:
            raise ValueError("private Draft KV acceptance does not match the replay layout")
        if outcome in (3, 4):
            side = "verify journal" if outcome == 3 else "private Draft KV journal"
            raise RuntimeError(f"accepted {side} row has no native slot")
        if outcome >= 5:
            first = outcome - 5
            for (key, _, _), end in zip((*target_checks, *draft_checks), offsets[1:]):
                if first < end:
                    raise RuntimeError(f"verify journal native block table changed for {key}")
        return True


def prepare_verify_pair(target, draft, prefixes) -> _PreparedVerifyPair | None:
    """Prepare fixed host metadata without submitting device work."""
    if not isinstance(prefixes, torch.Tensor) or prefixes.ndim != 1:
        return None
    batch = prefixes.numel()
    if not supports_verify_pair_layout(batch, _VERIFY_PAIR_WIDTH):
        return None
    rows = batch * _VERIFY_PAIR_WIDTH
    device = prefixes.device
    if (
        device.type != "cuda" or not prefixes.is_contiguous()
        or prefixes.dtype not in (torch.int32, torch.int64)
        or not isinstance(target, tuple) or len(target) != 5
        or not isinstance(draft, tuple) or len(draft) != 6
        or not _verify_pair_inputs_supported(target, batch, rows, device)
        or not _verify_pair_inputs_supported(draft, batch, rows, device)
    ):
        return None
    lengths = draft[5]
    if (
        not isinstance(lengths, torch.Tensor)
        or lengths.shape != (batch,) or lengths.dtype not in (torch.int32, torch.int64)
        or lengths.device != device or not lengths.is_contiguous()
    ):
        return None
    target_pub, draft_pub = target[0], draft[0]
    if (
        target_pub.plan.shape[1] != draft_pub.plan.shape[1]
        or target_pub.transfer.shape[1] != draft_pub.transfer.shape[1]
    ):
        return None
    ranges = sorted(target_pub._native_ranges + draft_pub._native_ranges)
    if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
        return None
    try:
        table_kernel, batch_tables, cdiv = _verify_table_check()
        kernels = _kernels()
    except ImportError:
        return None
    checks = (*target[4], *draft[4])
    geometry = tuple(
        (live.size(1), *captured.stride(), *live.stride()) for _, captured, live in checks
    )
    offsets = [0]
    for columns, *_ in geometry:
        offsets.append(offsets[-1] + cdiv(batch * columns, _VERIFY_PAIR_TABLE_BLOCK))
    block = kernels.triton.next_power_of_2(
        max(offsets[-1], target_pub.plan.shape[0], draft_pub.plan.shape[0])
    )
    if block > 1024:
        return None
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return None
        stream = torch.cuda.current_stream(device)
    table_args = (
        tuple(captured for _, captured, _ in checks),
        tuple(live for _, _, live in checks),
        geometry,
        tuple(offsets),
    )
    return _PreparedVerifyPair(
        target, draft, prefixes, stream, kernels,
        (table_kernel, batch_tables), table_args, block,
    )


def try_publish_verify_pair(target, draft, prefixes, counts, expected_prefixes) -> bool:
    """Validate both dense Q4 journals once and publish them on the current stream."""
    prepared = prepare_verify_pair(target, draft, prefixes)
    return prepared is not None and prepared.publish(counts, expected_prefixes)

def read_packed_rows(
    pool: torch.Tensor,
    slots: torch.Tensor,
    *,
    width: int,
    entries: int,
    planar: bool,
) -> torch.Tensor:
    """Gather rows without changing native physical stride or planar layout."""
    slots = slots.to(dtype=torch.int64).contiguous()
    rows = torch.empty((*slots.shape, width), dtype=pool.dtype, device=pool.device)
    if not slots.numel():
        return rows
    if pool.device.type == "cuda":
        kernels = _kernels()
        kernels.packed_rows[(slots.numel(), kernels.triton.cdiv(width, 128))](
            pool, slots, rows, slots.numel(), width, entries, pool.shape[0],
            pool.stride(0), planar, False, BLOCK=128, num_warps=4,
        )
        return rows
    flat = slots.reshape(-1)
    block, offset = flat.div(entries, rounding_mode="floor"), flat.remainder(entries)
    column = torch.arange(width, device=pool.device)[None, :]
    if planar:
        physical = torch.where(
            column < 64, offset[:, None] * 64 + column,
            entries * 64 + offset[:, None] * 4 + column - 64,
        )
    else:
        physical = offset[:, None] * width + column
    values = pool[block.clamp(0, pool.shape[0] - 1)[:, None], physical]
    valid = (flat >= 0) & (block > 0) & (block < pool.shape[0])
    rows.copy_(torch.where(valid[:, None], values, 0).reshape_as(rows))
    return rows


def write_packed_rows(
    pool: torch.Tensor,
    slots: torch.Tensor,
    rows: torch.Tensor,
    *,
    width: int,
    entries: int,
    planar: bool,
) -> None:
    """Scatter rows; negative slots and block zero have no side effects."""
    if tuple(rows.shape) != (*slots.shape, width):
        raise ValueError("Graph cache row shape does not match slots and packed width")
    slots = slots.to(dtype=torch.int64).contiguous()
    rows = rows.to(dtype=pool.dtype).contiguous()
    if not slots.numel():
        return
    if pool.device.type == "cuda":
        kernels = _kernels()
        kernels.packed_rows[(slots.numel(), kernels.triton.cdiv(width, 128))](
            pool, slots, rows, slots.numel(), width, entries, pool.shape[0],
            pool.stride(0), planar, True, BLOCK=128, num_warps=4,
        )
        return
    flat = slots.reshape(-1)
    block, offset = flat.div(entries, rounding_mode="floor"), flat.remainder(entries)
    valid = (flat >= 0) & (block > 0) & (block < pool.shape[0])
    column = torch.arange(width, device=pool.device)[None, :]
    off = offset[valid, None]
    physical = (
        torch.where(column < 64, off * 64 + column, entries * 64 + off * 4 + column - 64)
        if planar else off * width + column
    )
    pool[block[valid, None], physical] = rows.reshape(-1, width)[valid]
