"""Fused Gemma RMSNorm kernels for MiniMax-M3Pro."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gemma_rms_norm_kernel(
    values,
    raw_weight,
    output,
    width: tl.constexpr,
    eps: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, block_size)
    mask = offsets < width
    values_fp32 = tl.load(values + row * width + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    raw_weight_fp32 = tl.load(raw_weight + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    inverse_rms = tl.rsqrt(tl.sum(values_fp32 * values_fp32, axis=0) / width + eps)
    normed = values_fp32 * inverse_rms * (1.0 + raw_weight_fp32)
    tl.store(output + row * width + offsets, normed, mask=mask)


@triton.jit
def _gemma_rms_res_norm_kernel(
    hidden_states,
    residual,
    raw_weight,
    output,
    residual_output,
    router_output,
    capture_output,
    EMIT_ROUTER_FP32: tl.constexpr,
    CAPTURE_ROW_STRIDE: tl.constexpr,
    width: tl.constexpr,
    eps: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, block_size)
    mask = offsets < width
    hidden_fp32 = tl.load(
        hidden_states + row * width + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    residual_fp32 = tl.load(
        residual + row * width + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    # The reference adds BF16 tensors before converting the residual to FP32.
    added = (hidden_fp32 + residual_fp32).to(tl.bfloat16)
    tl.store(residual_output + row * width + offsets, added, mask=mask)
    if CAPTURE_ROW_STRIDE:
        tl.store(capture_output + row * CAPTURE_ROW_STRIDE + offsets, added, mask=mask)
    added_fp32 = added.to(tl.float32)
    raw_weight_fp32 = tl.load(raw_weight + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    inverse_rms = tl.rsqrt(tl.sum(added_fp32 * added_fp32, axis=0) / width + eps)
    normed = added_fp32 * inverse_rms * (1.0 + raw_weight_fp32)
    tl.store(output + row * width + offsets, normed, mask=mask)
    if EMIT_ROUTER_FP32:
        tl.store(router_output + row * width + offsets,
                 normed.to(tl.bfloat16).to(tl.float32), mask=mask)


def _can_use_fused(values: torch.Tensor, raw_weight: torch.Tensor) -> bool:
    return (
        values.is_cuda
        and raw_weight.is_cuda
        and values.dtype == torch.bfloat16
        and raw_weight.dtype == torch.bfloat16
        and values.is_contiguous()
        and raw_weight.is_contiguous()
        and values.shape[-1] == raw_weight.numel()
    )


def _launch_config(width: int) -> tuple[int, int]:
    block_size = triton.next_power_of_2(width)
    if block_size > 65536:
        raise ValueError(f"Gemma RMSNorm width {width} exceeds the fused kernel limit")
    return block_size, 8 if block_size >= 2048 else 4


def gemma_rms_norm(
    values: torch.Tensor, raw_weight: torch.Tensor, eps: float
) -> torch.Tensor:
    if not _can_use_fused(values, raw_weight):
        values_fp32 = values.float()
        inverse_rms = torch.rsqrt(
            values_fp32.square().mean(dim=-1, keepdim=True) + eps
        )
        return (values_fp32 * inverse_rms * (1.0 + raw_weight.float())).to(
            values.dtype
        )

    width = values.shape[-1]
    rows = values.numel() // width
    output = torch.empty_like(values)
    block_size, num_warps = _launch_config(width)
    _gemma_rms_norm_kernel[(rows,)](
        values,
        raw_weight,
        output,
        width=width,
        eps=eps,
        block_size=block_size,
        num_warps=num_warps,
    )
    return output


def gemma_rms_res_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    raw_weight: torch.Tensor,
    eps: float,
    *,
    router_input: torch.Tensor | None = None,
    capture_residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if capture_residual is not None and (
        capture_residual.shape != hidden_states.shape
        or capture_residual.ndim != 2
        or capture_residual.dtype != hidden_states.dtype
        or capture_residual.device != hidden_states.device
        or capture_residual.stride(1) != 1
        or capture_residual.stride(0) < hidden_states.shape[-1]
    ):
        raise ValueError(
            "capture_residual must match the activation and use non-overlapping"
            " row-major storage"
        )
    if router_input is not None and (
        router_input.dtype != torch.float32
        or router_input.device != hidden_states.device
        or router_input.shape != hidden_states.shape
        or not router_input.is_contiguous()
    ):
        raise ValueError("router_input must match the activation shape and be contiguous FP32")
    if not (
        _can_use_fused(hidden_states, raw_weight)
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and residual.shape == hidden_states.shape
    ):
        residual_output = (hidden_states + residual).to(hidden_states.dtype)
        if capture_residual is not None:
            capture_residual.copy_(residual_output)
        residual_fp32 = residual_output.float()
        inverse_rms = torch.rsqrt(
            residual_fp32.square().mean(dim=-1, keepdim=True) + eps
        )
        output = (
            residual_fp32 * inverse_rms * (1.0 + raw_weight.float())
        ).to(hidden_states.dtype)
        if router_input is not None:
            router_input.copy_(output)
        return output, residual_output

    width = hidden_states.shape[-1]
    rows = hidden_states.numel() // width
    output = torch.empty_like(hidden_states)
    residual_output = torch.empty_like(residual)
    block_size, num_warps = _launch_config(width)
    _gemma_rms_res_norm_kernel[(rows,)](
        hidden_states,
        residual,
        raw_weight,
        output,
        residual_output,
        router_input,
        capture_residual,
        EMIT_ROUTER_FP32=router_input is not None,
        CAPTURE_ROW_STRIDE=(
            capture_residual.stride(0) if capture_residual is not None else 0
        ),
        width=width,
        eps=eps,
        block_size=block_size,
        num_warps=num_warps,
    )
    return output, residual_output
