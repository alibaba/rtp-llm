"""Pinned CUDA mean order for the Qwen4 MTP input RMSNorms."""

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
    WIDTH: tl.constexpr = 2560,
    TORCH_BLOCK_X: tl.constexpr = 0,
):
    row = tl.program_id(0)
    lane = tl.arange(0, L)
    a = tl.full((L,), 0, tl.float32)
    b = tl.full((L,), 0, tl.float32)
    c = tl.full((L,), 0, tl.float32)
    d = tl.full((L,), 0, tl.float32)
    for block in tl.static_range(triton.cdiv(WIDTH, L * 4)):
        col = block * L * 4 + lane * 4
        x0 = tl.load(X + row * WIDTH + col, col < WIDTH, other=0.0).to(tl.float32)
        x1 = tl.load(X + row * WIDTH + col + 1, col + 1 < WIDTH, other=0.0).to(
            tl.float32
        )
        x2 = tl.load(X + row * WIDTH + col + 2, col + 2 < WIDTH, other=0.0).to(
            tl.float32
        )
        x3 = tl.load(X + row * WIDTH + col + 3, col + 3 < WIDTH, other=0.0).to(
            tl.float32
        )
        a += x0 * x0
        b += x1 * x1
        c += x2 * x2
        d += x3 * x3
    sums = ((a + b) + c) + d
    if 0 < TORCH_BLOCK_X and L > TORCH_BLOCK_X:
        sums = sums.reshape(L // TORCH_BLOCK_X, TORCH_BLOCK_X)
        if TORCH_BLOCK_X > 32:
            sums = tl.sum(sums.reshape(L // TORCH_BLOCK_X, TORCH_BLOCK_X // 32, 32), 1)
        total = tl.sum(tl.sum(sums, 1), 0)
    else:
        if L > 32:
            sums = tl.sum(sums.reshape(L // 32, 32), 0)
        total = tl.sum(sums, 0)
    variance = total * (1.0 / WIDTH)
    if WRITE_VARIANCE:
        tl.store(V + row, variance)
    inverse = tl.rsqrt(variance + EPS)
    columns = tl.arange(0, triton.next_power_of_2(WIDTH))
    values = tl.load(X + row * WIDTH + columns, columns < WIDTH, other=0.0).to(
        tl.float32
    )
    gain = 1.0 + tl.load(G + columns, columns < WIDTH, other=0.0).to(tl.float32)
    tl.store(Y + row * WIDTH + columns, (values * inverse) * gain, columns < WIDTH)


def _try_mtp_rms_norm(x, gamma, eps, width, max_rows):
    if not (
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
    ):
        return None
    rows = x.shape[0]
    # CUDA uses four input elements per lane and up to 512 threads. Output
    # rows select its x/y block dimensions; preserve that reduction order.
    block_x = max(32, 512 // (1 << (rows.bit_length() - 1)))
    # Torch splits the wider reduction across block.y after reducing block.x.
    lanes = 512 if width == 10240 else block_x
    output = torch.empty_like(x)
    _mtp_embedding_rms_norm[(rows,)](
        x,
        gamma,
        output,
        output,
        L=lanes,
        EPS=eps,
        WIDTH=width,
        TORCH_BLOCK_X=block_x,
        num_warps=8 if width == 10240 else 4,
        enable_fp_fusion=False,
    )
    return output


def try_mtp_embedding_rms_norm(x, gamma, eps):
    return _try_mtp_rms_norm(x, gamma, eps, width=2560, max_rows=32768)


def try_mtp_hidden_rms_norm(x, gamma, eps):
    return _try_mtp_rms_norm(x, gamma, eps, width=10240, max_rows=64)
