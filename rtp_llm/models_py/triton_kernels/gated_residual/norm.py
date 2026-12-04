"""Graph-safe grouped RMSNorm for the Qwen4 hyperconnection stream."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_rms_norm_kernel(
    x_ptr,
    gamma_ptr,
    out_ptr,
    amax_ptr,
    WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    COLLECT_AMAX: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    offsets = tl.arange(0, BLOCK)
    columns = group * GROUP_SIZE + offsets
    values = tl.load(
        x_ptr + row * WIDTH + columns, mask=offsets < GROUP_SIZE, other=0
    ).to(tl.float32)
    gamma = tl.load(gamma_ptr + columns, mask=offsets < GROUP_SIZE, other=0).to(
        tl.float32
    )
    inv_rms = tl.rsqrt(tl.sum(values * values, axis=0) / GROUP_SIZE + EPS)
    result = values * inv_rms * (1.0 + gamma)
    tl.store(out_ptr + row * WIDTH + columns, result, mask=offsets < GROUP_SIZE)
    if COLLECT_AMAX:
        # The quantizer observes the materialized BF16 norm, not its FP32 value.
        absolute = tl.abs(result.to(tl.bfloat16).to(tl.float32))
        absolute = tl.where(
            (offsets < GROUP_SIZE) & (absolute == absolute), absolute, 0.0
        )
        tl.store(amax_ptr + row * (WIDTH // GROUP_SIZE) + group, tl.max(absolute, 0))


def is_supported(x: torch.Tensor, gamma: torch.Tensor, group_size: int) -> bool:
    return (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype == torch.bfloat16
        and gamma.dtype == torch.bfloat16
        and gamma.device == x.device
        and x.is_contiguous()
        and gamma.is_contiguous()
        and x.dim() >= 2
        and gamma.dim() == 1
        and group_size > 0
        and group_size <= 8192
        and x.shape[-1] == gamma.numel()
        and x.shape[-1] % group_size == 0
    )


def grouped_rms_norm_triton(
    x: torch.Tensor, gamma: torch.Tensor, group_size: int, eps: float
) -> torch.Tensor:
    """Match the upstream FP32 gain and return BF16 in the input layout."""
    if not is_supported(x, gamma, group_size):
        raise ValueError("unsupported Qwen4 grouped RMSNorm layout")
    width = int(x.shape[-1])
    groups = width // group_size
    rows = x.numel() // width
    result = torch.empty_like(x)
    block = triton.next_power_of_2(group_size)
    _grouped_rms_norm_kernel[(rows, groups)](
        x,
        gamma,
        result,
        result,
        WIDTH=width,
        GROUP_SIZE=group_size,
        EPS=eps,
        BLOCK=block,
        num_warps=8 if block >= 4096 else 4,
    )
    return result


@triton.jit
def _norm_fp8_scale(AMAX, SCALE, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    maximum = tl.max(tl.load(AMAX + offsets, offsets < N, other=0.0), 0)
    # Match the CUDA per-tensor quantizer's constant reciprocal multiplication.
    scale = maximum * (1.0 / 448.0)
    scale = tl.where(scale < 1.1754943508222875e-38, 0.0, scale)
    tl.store(SCALE, scale)


def try_grouped_rms_norm_with_fp8_scale(x, gamma, group_size, eps):
    if not (
        is_supported(x, gamma, group_size)
        and torch.cuda.get_device_capability(x.device) == (12, 0)
        and x.shape[-1] == 10240
        and group_size == 2560
        and 256 <= x.numel() // 10240 <= 12288
        and not (x.requires_grad or gamma.requires_grad)
        and isinstance(eps, (float, int))
        and math.isfinite(eps)
        and eps >= 0
    ):
        return None
    rows = x.numel() // 10240
    result = torch.empty_like(x)
    partial = torch.empty(rows * 4, device=x.device, dtype=torch.float32)
    scale = torch.empty(1, device=x.device, dtype=torch.float32)
    _grouped_rms_norm_kernel[(rows, 4)](
        x,
        gamma,
        result,
        partial,
        WIDTH=10240,
        GROUP_SIZE=2560,
        EPS=eps,
        BLOCK=4096,
        COLLECT_AMAX=True,
        num_warps=4,
    )
    _norm_fp8_scale[(1,)](
        partial,
        scale,
        N=rows * 4,
        BLOCK=triton.next_power_of_2(rows * 4),
        num_warps=4 if rows < 4096 else 16,
    )
    return result, scale


@triton.jit
def _inject_grouped_rms_norm_kernel(
    hyper_ptr,
    sublayer_ptr,
    gate_ptr,
    gamma_ptr,
    residual_ptr,
    normed_ptr,
    WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BRANCHES: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    valid = offsets < GROUP_SIZE
    columns = group * GROUP_SIZE + offsets

    hyper = tl.load(hyper_ptr + row * WIDTH + columns, mask=valid, other=0).to(
        tl.float32
    )
    sublayer = tl.load(
        sublayer_ptr + row * GROUP_SIZE + offsets, mask=valid, other=0
    ).to(tl.float32)
    gate = tl.load(gate_ptr + row * BRANCHES + group).to(tl.float32)
    gamma = tl.load(gamma_ptr + columns, mask=valid, other=0).to(tl.float32)

    # Match eager inject_into_residual BF16 rounding before RMSNorm.
    injection = (sublayer * gate).to(tl.bfloat16).to(tl.float32)
    residual = (hyper + injection).to(tl.bfloat16)
    tl.store(residual_ptr + row * WIDTH + columns, residual, mask=valid)

    values = residual.to(tl.float32)
    # The ordinary grouped norm fuses the mean's reciprocal multiply and epsilon
    # addition. Preserve that rounding while keeping injection's BF16 boundaries.
    inv_rms = tl.rsqrt(tl.fma(tl.sum(values * values, axis=0), 1.0 / GROUP_SIZE, EPS))
    normed = values * inv_rms * (1.0 + gamma)
    tl.store(normed_ptr + row * WIDTH + columns, normed, mask=valid)


def try_fused_inject_grouped_rms_norm(
    hyper_input: torch.Tensor,
    sublayer_out: torch.Tensor,
    inject_weights: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
):
    """Fuse BF16 residual injection with the next mixer's grouped RMSNorm."""
    if not (
        hyper_input.is_cuda
        and torch.version.hip is None
        and hyper_input.dtype
        == sublayer_out.dtype
        == inject_weights.dtype
        == gamma.dtype
        == torch.bfloat16
        and hyper_input.device
        == sublayer_out.device
        == inject_weights.device
        == gamma.device
        and hyper_input.is_contiguous()
        and sublayer_out.is_contiguous()
        and inject_weights.is_contiguous()
        and gamma.is_contiguous()
        and hyper_input.dim() >= 2
        and sublayer_out.dim() == inject_weights.dim() == hyper_input.dim()
        and gamma.dim() == 1
        and hyper_input.shape[:-1]
        == sublayer_out.shape[:-1]
        == inject_weights.shape[:-1]
        and inject_weights.shape[-1] == 4
        and hyper_input.shape[-1] == 4 * sublayer_out.shape[-1]
        and gamma.numel() == hyper_input.shape[-1]
        and 0 < sublayer_out.shape[-1] <= 8192
    ):
        return None
    width = int(hyper_input.shape[-1])
    group_size = int(sublayer_out.shape[-1])
    rows = hyper_input.numel() // width
    residual = torch.empty_like(hyper_input)
    normed = torch.empty_like(hyper_input)
    if rows:
        block = triton.next_power_of_2(group_size)
        _inject_grouped_rms_norm_kernel[(rows, 4)](
            hyper_input,
            sublayer_out,
            inject_weights,
            gamma,
            residual,
            normed,
            WIDTH=width,
            GROUP_SIZE=group_size,
            BRANCHES=4,
            EPS=eps,
            BLOCK=block,
            num_warps=8 if block >= 4096 else 4,
            enable_fp_fusion=False,
        )
    return residual, normed


def try_grouped_rms_norm(x, gamma, group_size, eps):
    if not is_supported(x, gamma, group_size):
        return None
    return grouped_rms_norm_triton(x, gamma, group_size, eps)
