"""Pre-projection MTP RMSNorm with FP32 gains and the native CUDA mean order."""

import math

import torch
import triton
import triton.language as tl

_TORCH_GIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"


@triton.jit
def _mtp_embedding_rms_norm(
    X,
    G,
    Y,
    V,
    L: tl.constexpr,
    EPS: tl.constexpr,
    WRITE_VARIANCE: tl.constexpr = False,
):
    row = tl.program_id(0)
    lane = tl.arange(0, L)
    a = tl.full((L,), 0, tl.float32)
    b = tl.full((L,), 0, tl.float32)
    c = tl.full((L,), 0, tl.float32)
    d = tl.full((L,), 0, tl.float32)
    for block in tl.static_range(triton.cdiv(2560, L * 4)):
        col = block * L * 4 + lane * 4
        x0 = tl.load(X + row * 2560 + col, col < 2560, other=0.0).to(tl.float32)
        x1 = tl.load(X + row * 2560 + col + 1, col + 1 < 2560, other=0.0).to(tl.float32)
        x2 = tl.load(X + row * 2560 + col + 2, col + 2 < 2560, other=0.0).to(tl.float32)
        x3 = tl.load(X + row * 2560 + col + 3, col + 3 < 2560, other=0.0).to(tl.float32)
        a += x0 * x0
        b += x1 * x1
        c += x2 * x2
        d += x3 * x3
    sums = ((a + b) + c) + d
    if L > 32:
        sums = tl.sum(sums.reshape(L // 32, 32), 0)
    variance = tl.sum(sums, 0) * (1.0 / 2560.0)
    if WRITE_VARIANCE:
        tl.store(V + row, variance)
    inverse = tl.rsqrt(variance + EPS)
    columns = tl.arange(0, 4096)
    values = tl.load(X + row * 2560 + columns, columns < 2560, other=0.0).to(tl.float32)
    gain = 1.0 + tl.load(G + columns, columns < 2560, other=0.0).to(tl.float32)
    tl.store(Y + row * 2560 + columns, (values * inverse) * gain, columns < 2560)


def _supports_mtp_norm(x, gamma, eps, width, max_rows):
    return (
        x.is_cuda
        and torch.version.hip is None
        and torch.version.git_version == _TORCH_GIT
        and not torch.are_deterministic_algorithms_enabled()
        and x.ndim == 2
        and x.shape[1] == width
        and 1 <= x.shape[0] <= max_rows
        and x.dtype == torch.bfloat16
        and gamma.shape == (width,)
        and gamma.dtype in (torch.bfloat16, torch.float32)
        and gamma.device == x.device
        and x.is_contiguous()
        and gamma.is_contiguous()
        and not (x.requires_grad or gamma.requires_grad)
        and isinstance(eps, (float, int))
        and math.isfinite(eps)
        and eps >= 0
        and torch.cuda.get_device_capability(x.device) == (12, 0)
    )


def try_mtp_embedding_rms_norm(x, gamma, eps):
    if not _supports_mtp_norm(x, gamma, eps, 2560, 32768):
        return None
    rows = x.shape[0]
    # CUDA uses four input elements per lane and up to 512 threads. Output
    # rows select its x/y block dimensions; preserve that reduction order.
    lanes = max(32, 512 // (1 << (rows.bit_length() - 1)))
    output = torch.empty_like(x)
    _mtp_embedding_rms_norm[(rows,)](
        x,
        gamma,
        output,
        output,
        L=lanes,
        EPS=eps,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _mtp_hidden_square(X, Squares, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offset).to(tl.float32)
    tl.store(Squares + offset, x * x)


@triton.jit
def _mtp_hidden_apply(X, Variance, Gamma, Y, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * 10240 + col
    x = tl.load(X + offset).to(tl.float32)
    gain = 1.0 + tl.load(Gamma + col).to(tl.float32)
    inverse = tl.rsqrt(tl.load(Variance + row) + EPS)
    tl.store(Y + offset, (x * inverse) * gain)


def try_mtp_hidden_rms_norm(x, gamma, eps):
    if not _supports_mtp_norm(x, gamma, eps, 10240, 64):
        return None
    # Keep the native reduction tree for the full HC width. Both tokenwise
    # elementwise passes use contiguous tiles; 512 divides each 10240-wide row.
    block = 512
    squares = torch.empty_like(x, dtype=torch.float32)
    _mtp_hidden_square[(x.numel() // block,)](x, squares, BLOCK=block)
    variance = squares.mean(dim=-1)
    output = torch.empty_like(x)
    _mtp_hidden_apply[(x.shape[0], x.shape[1] // block)](
        x, variance, gamma, output, EPS=eps, BLOCK=block, enable_fp_fusion=False
    )
    return output
