"""MSA2 Index K compression and speculative-window state."""

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import _quantize_index_row

WINDOW_SIZE = 4
WINDOWS_PER_PAGE = 4
WINDOW_KEY_BYTES = 72
INDEX_PAGE_BYTES = WINDOWS_PER_PAGE * WINDOW_KEY_BYTES
INDEX_DIM = 128


@triton.jit
def _write_window(cache, slot, payload, scales):
    page = cache + slot // 16 * 288
    window = slot % 16 // 4
    tl.store(page + window * 64 + tl.arange(0, 64), payload)
    tl.store(page + 256 + window * 8 + tl.arange(0, 8), scales.to(tl.uint8, bitcast=True))


@triton.jit
def _seal_windows(
    keys, positions, requests, starts, row_starts, write_slots,
    tail_blocks, tail, pooling_query, cache, reader_slots, reader,
    has_reader: tl.constexpr,
    tail_entries: tl.constexpr, tail_tokens_per_block: tl.constexpr,
    tail_width: tl.constexpr, tail_stride: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(positions + row)
    slot = tl.load(write_slots + row).to(tl.int64)
    if has_reader:
        reader_slot = tl.load(reader_slots + row).to(tl.int64)
    else:
        reader_slot = tl.full((), -1, tl.int64)
    if ((slot >= 0) | (reader_slot >= 0)) & (pos >= 0) & (pos % 4 == 3):
        request = tl.load(requests + row)
        start = tl.load(starts + request)
        row_start = tl.load(row_starts + request)
        offsets = pos - 3 + tl.arange(0, 4)
        channels = tl.arange(0, 128)
        fresh = offsets >= start
        key_rows = (row_start + offsets - start).to(tl.int64)
        new = tl.load(keys + key_rows[:, None] * 128 + channels[None, :], fresh[:, None], 0)
        tail_col = offsets // tail_tokens_per_block % tail_width
        tail_block = tl.load(tail_blocks + request * tail_stride + tail_col, ~fresh, 0)
        tail_rows = tail_block.to(tl.int64) * tail_entries + offsets % tail_tokens_per_block % tail_entries
        old = tl.load(
            tail + tail_rows[:, None] * 128 + channels[None, :],
            (~fresh & (tail_block > 0))[:, None], 0,
        )
        x = tl.where(fresh[:, None], new, old).to(tl.float32)
        q = tl.load(pooling_query + channels).to(tl.float32)
        score = tl.sum(x * q[None, :], axis=1) * 0.08838834764831845
        weight = tl.exp(score - tl.max(score, axis=0))
        pooled = tl.sum(x * weight[:, None], axis=0) / tl.sum(weight, axis=0)
        payload, scales = _quantize_index_row(pooled)

        if slot >= 0:
            _write_window(cache, slot, payload, scales)
        if has_reader:
            if reader_slot >= 0:
                _write_window(reader, reader_slot, payload, scales)


@triton.jit
def _retain_tail(
    keys, positions, requests, ends, tail_blocks, tail,
    tail_entries: tl.constexpr, tail_tokens_per_block: tl.constexpr,
    tail_width: tl.constexpr, tail_stride: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(positions + row)
    request = tl.load(requests + row)
    if (pos >= 0) & (request >= 0):
        seq_end = tl.load(ends + request)
        block_end = (pos // tail_tokens_per_block + 1) * tail_tokens_per_block
        # Keep the ending ring of each resident block. Such a block may be
        # handed off, reused, or become the last block after speculative rejection.
        if (pos < seq_end) & (pos + tail_entries >= tl.minimum(seq_end, block_end)):
            col = pos // tail_tokens_per_block % tail_width
            block = tl.load(tail_blocks + request * tail_stride + col).to(tl.int64)
            if block > 0:
                offset = pos % tail_tokens_per_block % tail_entries
                channels = tl.arange(0, 128)
                value = tl.load(keys + row.to(tl.int64) * 128 + channels)
                tl.store(tail + (block * tail_entries + offset) * 128 + channels, value)


def write_compressed_index_k(
    keys: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    row_starts: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    tail_blocks: torch.Tensor,
    tail: torch.Tensor,
    tail_tokens_per_block: int,
    pooling_query: torch.Tensor,
    *,
    reader_slots: torch.Tensor | None = None,
    reader_cache: torch.Tensor | None = None,
) -> None:
    """Seal fresh windows, then retain original keys needed after rollback.

    Rows are request-major and chronological, after any CP restore. The tail
    table is scheduler-owned and uses the same physical block lease across
    verify, commit, prefix reuse, and transport.
    """
    if not keys.shape[0]:
        return
    if (
        keys.shape != (positions.numel(), INDEX_DIM)
        or not keys.is_contiguous()
        or cache.shape[1:] != (WINDOWS_PER_PAGE, WINDOW_KEY_BYTES)
        or tail.shape[-1] != INDEX_DIM
        or tail_tokens_per_block % WINDOW_SIZE
        or not tail_blocks.shape[1]
    ):
        raise ValueError("invalid M4 Index K writer geometry")
    args = dict(
        tail_entries=tail.shape[1],
        tail_tokens_per_block=tail_tokens_per_block,
        tail_width=tail_blocks.shape[1],
        tail_stride=tail_blocks.stride(0),
        num_warps=4,
    )
    grid = (keys.shape[0],)
    _seal_windows[grid](
        keys, positions, requests, starts, row_starts, slots, tail_blocks,
        tail, pooling_query, cache, reader_slots, reader_cache,
        has_reader=reader_slots is not None, **args,
    )
    _retain_tail[grid](keys, positions, requests, ends, tail_blocks, tail, **args)
