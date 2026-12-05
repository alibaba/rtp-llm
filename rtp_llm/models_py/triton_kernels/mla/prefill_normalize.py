# SPDX-License-Identifier: Apache-2.0
"""Normalize FlashInfer ragged prefill output and natural-log LSE for empty KV sequences."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["ROWS", "BATCH"])
def _normalize_prefill_output(
    output,
    lse,
    qo_indptr,
    kv_lengths,
    ROWS,
    BATCH,
    HEADS: tl.constexpr,
    HAS_LSE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    live = row < ROWS
    token = row // HEADS
    # upper_bound on Q offsets skips empty Q sequences without host reads.
    lo = tl.full((BLOCK_ROWS,), 0, tl.int32)
    hi = tl.where(live, BATCH, 0)
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        searching = lo < hi
        mid = (lo + hi) // 2
        end = tl.load(qo_indptr + mid + 1, searching, other=0)
        before = token < end
        hi = tl.where(searching & before, mid, hi)
        lo = tl.where(searching & ~before, mid + 1, lo)
    empty = tl.load(kv_lengths + lo, live, other=0) == 0
    if HAS_LSE:
        # Native zero-KV sequences leave output/statistics unspecified. Do not
        # read that storage; publish RTP's identity and natural-log contract.
        value = tl.load(lse + row, live & ~empty, other=0.0)
        tl.store(
            lse + row, tl.where(empty, -float("inf"), value * 0.6931471805599453), live
        )
    if tl.sum((live & empty).to(tl.int32), 0) > 0:
        column = tl.arange(0, 128)
        tl.store(
            output + row.to(tl.int64)[:, None] * 128 + column[None, :],
            0.0,
            live[:, None] & empty[:, None],
        )
