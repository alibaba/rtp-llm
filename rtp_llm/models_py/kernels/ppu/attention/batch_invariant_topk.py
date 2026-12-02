"""Short-row TopK for batch-invariant PPU prefill."""

import triton
import triton.language as tl

from rtp_llm.models_py.kernels.ppu.attention.ppu_bf16_radix_topk import _keys


@triton.jit
def bounded_indices(Starts, Ends, Out, Stride, Width, K: tl.constexpr):
    row = tl.program_id(0)
    col = tl.maximum(tl.load(Starts + row), 0) + tl.arange(0, K)
    limit = tl.minimum(tl.load(Ends + row), Width)
    tl.store(Out + row.to(tl.int64) * Stride + tl.arange(0, K), tl.where(col < limit, col, -1))


@triton.jit
def compact_topk(Scores, Starts, Ends, Out, Stride, OutStride, Width,
                  K: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, Block)
    lo = tl.maximum(tl.load(Starts + row), 0)
    hi = tl.minimum(tl.load(Ends + row), Width)
    dest = Out + row.to(tl.int64) * OutStride
    if hi - lo <= K:
        tl.store(dest + col, tl.where(lo + col < hi, lo + col, -1), col < K)
    else:
        valid = (col >= lo) & (col < hi)
        value = tl.load(Scores + row.to(tl.int64) * Stride + col, valid, 0)
        # The low bits break score ties in favor of the lower logical column.
        key = tl.where(valid, _keys(value) * Block + (Block - 1 - col), -1)
        ordered = tl.sort(key, descending=True)
        threshold = tl.min(tl.where(col < K, ordered, 2147483647), 0)
        take = key >= threshold
        rank = tl.cumsum(take.to(tl.int32), 0) - 1
        tl.store(dest + rank, col, take)
