import torch
import triton
import triton.language as tl


@triton.jit
def _indexer_key_kernel(
    X,
    W,
    Y,
    rows,
    K: tl.constexpr,
    N: tl.constexpr,
    weight_row_stride: tl.constexpr,
    weight_col_stride: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K).to(tl.int64)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for start in range(0, K, BLOCK_K):
        x = tl.load(
            X + row[:, None] * K + start + inner[None, :],
            mask=row[:, None] < rows,
            other=0.0,
        )
        w = tl.load(
            W
            + col[None, :] * weight_row_stride
            + (start + inner[:, None]) * weight_col_stride
        )
        acc = tl.dot(x, w, acc)
    tl.store(Y + row[:, None] * N + col[None, :], acc, mask=row[:, None] < rows)


def glm54_indexer_key(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project GLM-5.4 index keys with the same BF16 rounding at any row count.

    One program accumulates the entire K dimension in FP32 in a fixed order.
    A change in rounding can change a cached FP8 key and the DSA TopK set.
    """
    rows, hidden = x.shape
    width = weight.shape[0]
    assert weight.shape == (128, 6144) and hidden == 6144
    assert x.dtype == weight.dtype == torch.bfloat16
    out = x.new_empty((rows, width))
    if rows:
        _indexer_key_kernel[(triton.cdiv(rows, 32), width // 64)](
            x.contiguous(),
            weight,
            out,
            rows,
            hidden,
            width,
            weight.stride(0),
            weight.stride(1),
            32,
            64,
            64,
            num_warps=4,
            num_stages=3,
        )
    return out
