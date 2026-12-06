"""Triton fused RVQ embedding sum + LayerNorm for LongCat-VL bridge."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


def is_supported(
    indices: torch.Tensor,
    stacked_embed_weights: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: Optional[torch.Tensor] = None,
) -> bool:
    """Return True when fused RVQ lookup + LayerNorm Triton kernel supports inputs."""
    if not (indices.is_cuda and stacked_embed_weights.is_cuda and ln_weight.is_cuda):
        return False
    if indices.dim() != 2 or stacked_embed_weights.dim() != 3 or ln_weight.dim() != 1:
        return False
    depth, _, hidden_size = stacked_embed_weights.shape
    if indices.shape[1] != depth or ln_weight.shape[0] != hidden_size:
        return False
    if depth <= 0 or depth > 16 or hidden_size <= 0:
        return False
    if ln_bias is not None and (not ln_bias.is_cuda or ln_bias.shape != (hidden_size,)):
        return False
    if stacked_embed_weights.stride(-1) != 1:
        return False
    return True


@triton.jit
def _rvq_embed_layernorm_kernel(
    indices_ptr,
    emb_ptr,
    ln_w_ptr,
    ln_b_ptr,
    out_norm_ptr,
    out_res_ptr,
    stride_in_n: tl.constexpr,
    stride_in_d: tl.constexpr,
    stride_ed: tl.constexpr,
    stride_ec: tl.constexpr,
    stride_on: tl.constexpr,
    stride_rn: tl.constexpr,
    depth: tl.constexpr,
    hidden_size: tl.constexpr,
    eps,
    HAS_BIAS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n_idx = tl.program_id(0).to(tl.int64)

    sum_x = tl.zeros((), dtype=tl.float32)
    sum_x2 = tl.zeros((), dtype=tl.float32)

    for start in range(0, hidden_size, BLOCK_H):
        offs = start + tl.arange(0, BLOCK_H)
        mask = offs < hidden_size
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for d in tl.static_range(depth):
            code_idx = tl.load(indices_ptr + n_idx * stride_in_n + d * stride_in_d).to(
                tl.int64
            )
            e_tile = tl.load(
                emb_ptr + d * stride_ed + code_idx * stride_ec + offs,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            acc += e_tile

        res_tile = acc.to(out_res_ptr.dtype.element_ty)
        tl.store(out_res_ptr + n_idx * stride_rn + offs, res_tile, mask=mask)
        res_f32 = res_tile.to(tl.float32)
        sum_x += tl.sum(res_f32, axis=0)
        sum_x2 += tl.sum(res_f32 * res_f32, axis=0)

    mean = sum_x / hidden_size
    var = tl.maximum(sum_x2 / hidden_size - mean * mean, 0.0)
    rstd = tl.rsqrt(var + eps)

    for start in range(0, hidden_size, BLOCK_H):
        offs = start + tl.arange(0, BLOCK_H)
        mask = offs < hidden_size
        res_f32 = tl.load(
            out_res_ptr + n_idx * stride_rn + offs, mask=mask, other=0.0
        ).to(tl.float32)
        w = tl.load(ln_w_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        y = (res_f32 - mean) * rstd * w
        if HAS_BIAS:
            b = tl.load(ln_b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y + b
        tl.store(
            out_norm_ptr + n_idx * stride_on + offs,
            y.to(out_norm_ptr.dtype.element_ty),
            mask=mask,
        )


def _eager_rvq_embed_layernorm(
    indices: torch.Tensor,
    stacked_embed_weights: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: Optional[torch.Tensor],
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    depth, _, hidden_size = stacked_embed_weights.shape
    n_tokens = indices.shape[0]
    if n_tokens == 0:
        dtype = stacked_embed_weights.dtype
        return (
            torch.empty((0, hidden_size), device=indices.device, dtype=dtype),
            torch.empty((0, hidden_size), device=indices.device, dtype=dtype),
        )

    idx_i64 = indices.to(torch.int64)
    acc = stacked_embed_weights[0, idx_i64[:, 0]].float()
    for d in range(1, depth):
        acc = acc + stacked_embed_weights[d, idx_i64[:, d]].float()
    residual = acc.to(stacked_embed_weights.dtype)
    normed = torch.nn.functional.layer_norm(
        residual,
        (hidden_size,),
        weight=ln_weight.to(residual.dtype),
        bias=ln_bias.to(residual.dtype) if ln_bias is not None else None,
        eps=eps,
    )
    return normed, residual


def fused_rvq_embed_layernorm(
    indices: torch.Tensor,
    stacked_embed_weights: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sum ``depth`` RVQ embedding tables and apply full LayerNorm in one kernel.

    Args:
        indices: Codebook indices ``[N, depth]``.
        stacked_embed_weights: Stacked codebook tables ``[depth, codebook_size, H]``.
        ln_weight: LayerNorm scale weight ``[H]``.
        ln_bias: Optional LayerNorm bias ``[H]``.
        eps: LayerNorm epsilon.

    Returns:
        ``(normed [N, H], residual [N, H])`` in ``stacked_embed_weights.dtype``.
    """
    n_tokens = indices.shape[0]
    depth, _, hidden_size = stacked_embed_weights.shape
    if n_tokens == 0:
        dtype = stacked_embed_weights.dtype
        return (
            torch.empty((0, hidden_size), device=indices.device, dtype=dtype),
            torch.empty((0, hidden_size), device=indices.device, dtype=dtype),
        )

    if not is_supported(indices, stacked_embed_weights, ln_weight, ln_bias):
        return _eager_rvq_embed_layernorm(
            indices, stacked_embed_weights, ln_weight, ln_bias, eps
        )

    dtype = stacked_embed_weights.dtype
    out_norm = torch.empty((n_tokens, hidden_size), device=indices.device, dtype=dtype)
    out_res = torch.empty((n_tokens, hidden_size), device=indices.device, dtype=dtype)
    block_h = (
        2048
        if hidden_size >= 2048
        else (1024 if hidden_size >= 1024 else triton.next_power_of_2(hidden_size))
    )
    num_warps = 8 if block_h >= 2048 else 4
    has_bias = ln_bias is not None
    bias_ptr = ln_bias if has_bias else ln_weight

    _rvq_embed_layernorm_kernel[(n_tokens,)](
        indices,
        stacked_embed_weights,
        ln_weight,
        bias_ptr,
        out_norm,
        out_res,
        indices.stride(0),
        indices.stride(1),
        stacked_embed_weights.stride(0),
        stacked_embed_weights.stride(1),
        out_norm.stride(0),
        out_res.stride(0),
        depth=depth,
        hidden_size=hidden_size,
        eps=float(eps),
        HAS_BIAS=has_bias,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )
    return out_norm, out_res
