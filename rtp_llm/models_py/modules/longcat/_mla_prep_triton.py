"""Triton fused MLA split + Q/KV RMSNorm + scale kernel for LongCat-2.5."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_MAX_BLOCK_DIM = 8192


def _get_block_dims(
    fused_qkv: torch.Tensor,
    q_ln_weight: torch.Tensor,
    kv_ln_weight: torch.Tensor,
    q_lora_rank: int,
    kv_lora_rank: int,
    rope_dim: int,
) -> Optional[Tuple[int, int, int, int]]:
    if not (fused_qkv.is_cuda and q_ln_weight.is_cuda and kv_ln_weight.is_cuda):
        return None
    if not (fused_qkv.device == q_ln_weight.device == kv_ln_weight.device):
        return None
    if fused_qkv.dim() != 2 or q_ln_weight.dim() != 1 or kv_ln_weight.dim() != 1:
        return None
    if q_lora_rank <= 0 or kv_lora_rank <= 0 or rope_dim <= 0:
        return None
    if fused_qkv.shape[1] != q_lora_rank + kv_lora_rank + rope_dim:
        return None
    if q_ln_weight.shape[0] != q_lora_rank or kv_ln_weight.shape[0] != kv_lora_rank:
        return None
    if (
        fused_qkv.stride(1) != 1
        or q_ln_weight.stride(0) != 1
        or kv_ln_weight.stride(0) != 1
    ):
        return None
    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if (
        fused_qkv.dtype not in supported_dtypes
        or q_ln_weight.dtype not in supported_dtypes
        or kv_ln_weight.dtype not in supported_dtypes
    ):
        return None
    block_q = triton.next_power_of_2(q_lora_rank)
    block_kv = triton.next_power_of_2(kv_lora_rank)
    block_r = triton.next_power_of_2(rope_dim)
    max_block = max(block_q, block_kv, block_r)
    if max_block > _MAX_BLOCK_DIM:
        return None
    return block_q, block_kv, block_r, max_block


def is_supported(
    fused_qkv: torch.Tensor,
    q_ln_weight: torch.Tensor,
    kv_ln_weight: torch.Tensor,
    q_lora_rank: int,
    kv_lora_rank: int,
    rope_dim: int,
) -> bool:
    """Return True when the Triton fused MLA split + Q/KV RMSNorm kernel is supported."""
    return (
        _get_block_dims(
            fused_qkv, q_ln_weight, kv_ln_weight, q_lora_rank, kv_lora_rank, rope_dim
        )
        is not None
    )


@triton.jit
def _split_qk_rmsnorm_kernel(
    fused_qkv_ptr,
    q_ln_w_ptr,
    kv_ln_w_ptr,
    q_scaled_ptr,
    q_unscaled_ptr,
    compressed_kv_ptr,
    k_pe_ptr,
    stride_in_t,
    stride_qs_t: tl.constexpr,
    stride_qu_t: tl.constexpr,
    stride_kv_t: tl.constexpr,
    stride_pe_t: tl.constexpr,
    q_lora_rank: tl.constexpr,
    kv_lora_rank: tl.constexpr,
    rope_dim: tl.constexpr,
    eps,
    q_scale,
    kv_scale,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_R: tl.constexpr,
    RETURN_UNSCALED_Q: tl.constexpr,
    WRITE_SCALED_Q: tl.constexpr,
    HAS_Q_SCALE: tl.constexpr,
    HAS_KV_SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    in_row = fused_qkv_ptr + row * stride_in_t

    offs_q = tl.arange(0, BLOCK_Q)
    mask_q = offs_q < q_lora_rank
    x_q = tl.load(in_row + offs_q, mask=mask_q, other=0.0).to(tl.float32)
    w_q = tl.load(q_ln_w_ptr + offs_q, mask=mask_q, other=0.0).to(tl.float32)
    rstd_q = tl.rsqrt(tl.sum(x_q * x_q, axis=0) / q_lora_rank + eps)
    q_norm = x_q * rstd_q * w_q

    if RETURN_UNSCALED_Q:
        tl.store(
            q_unscaled_ptr + row * stride_qu_t + offs_q,
            q_norm.to(q_unscaled_ptr.dtype.element_ty),
            mask=mask_q,
        )
    if WRITE_SCALED_Q:
        q_scaled = q_norm * q_scale if HAS_Q_SCALE else q_norm
        tl.store(
            q_scaled_ptr + row * stride_qs_t + offs_q,
            q_scaled.to(q_scaled_ptr.dtype.element_ty),
            mask=mask_q,
        )

    offs_kv = tl.arange(0, BLOCK_KV)
    mask_kv = offs_kv < kv_lora_rank
    x_kv = tl.load(in_row + q_lora_rank + offs_kv, mask=mask_kv, other=0.0).to(
        tl.float32
    )
    w_kv = tl.load(kv_ln_w_ptr + offs_kv, mask=mask_kv, other=0.0).to(tl.float32)
    rstd_kv = tl.rsqrt(tl.sum(x_kv * x_kv, axis=0) / kv_lora_rank + eps)
    kv_norm = x_kv * rstd_kv * w_kv
    if HAS_KV_SCALE:
        kv_norm = kv_norm * kv_scale
    tl.store(
        compressed_kv_ptr + row * stride_kv_t + offs_kv,
        kv_norm.to(compressed_kv_ptr.dtype.element_ty),
        mask=mask_kv,
    )

    offs_r = tl.arange(0, BLOCK_R)
    mask_r = offs_r < rope_dim
    x_pe = tl.load(in_row + q_lora_rank + kv_lora_rank + offs_r, mask=mask_r, other=0.0)
    tl.store(
        k_pe_ptr + row * stride_pe_t + offs_r,
        x_pe,
        mask=mask_r,
    )


def _eager_split_qk_rmsnorm(
    fused_qkv: torch.Tensor,
    q_ln_weight: torch.Tensor,
    kv_ln_weight: torch.Tensor,
    q_lora_rank: int,
    kv_lora_rank: int,
    rope_dim: int,
    eps: float,
    q_scale: float,
    kv_scale: float,
    return_unscaled_q: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    q_raw, kv_raw, k_pe = torch.split(
        fused_qkv, [q_lora_rank, kv_lora_rank, rope_dim], dim=-1
    )

    q_f = q_raw.float()
    q_rstd = torch.rsqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    q_norm_f = q_f * q_rstd * q_ln_weight.float()
    q_unscaled = q_norm_f.to(fused_qkv.dtype) if return_unscaled_q else None
    if float(q_scale) == 1.0:
        q_scaled = (
            q_unscaled if q_unscaled is not None else q_norm_f.to(fused_qkv.dtype)
        )
    else:
        q_scaled = (q_norm_f * float(q_scale)).to(fused_qkv.dtype)

    kv_f = kv_raw.float()
    kv_rstd = torch.rsqrt(kv_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    kv_norm_f = kv_f * kv_rstd * kv_ln_weight.float()
    if float(kv_scale) != 1.0:
        kv_norm_f = kv_norm_f * float(kv_scale)
    compressed_kv = kv_norm_f.to(fused_qkv.dtype)

    return q_scaled, q_unscaled, compressed_kv, k_pe.contiguous()


def fused_split_qk_rmsnorm(
    fused_qkv: torch.Tensor,  # [T, q_lora_rank + kv_lora_rank + rope_dim]
    q_ln_weight: torch.Tensor,  # [q_lora_rank]
    kv_ln_weight: torch.Tensor,  # [kv_lora_rank] (already scale-folded if desired)
    q_lora_rank: int,
    kv_lora_rank: int,
    rope_dim: int,
    eps: float = 1e-5,
    q_scale: float = 1.0,
    kv_scale: float = 1.0,
    return_unscaled_q: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Return ``(q_scaled, q_unscaled_or_None, compressed_kv, k_pe)``."""
    q_scale_f = float(q_scale)
    kv_scale_f = float(kv_scale)
    eps_f = float(eps)

    if fused_qkv.dim() == 2 and fused_qkv.shape[0] == 0:
        q_scaled = torch.empty(
            (0, q_lora_rank), device=fused_qkv.device, dtype=fused_qkv.dtype
        )
        if return_unscaled_q:
            q_unscaled: Optional[torch.Tensor] = (
                q_scaled
                if q_scale_f == 1.0
                else torch.empty(
                    (0, q_lora_rank), device=fused_qkv.device, dtype=fused_qkv.dtype
                )
            )
        else:
            q_unscaled = None
        compressed_kv = torch.empty(
            (0, kv_lora_rank), device=fused_qkv.device, dtype=fused_qkv.dtype
        )
        k_pe = torch.empty(
            (0, rope_dim), device=fused_qkv.device, dtype=fused_qkv.dtype
        )
        return q_scaled, q_unscaled, compressed_kv, k_pe

    blocks = _get_block_dims(
        fused_qkv, q_ln_weight, kv_ln_weight, q_lora_rank, kv_lora_rank, rope_dim
    )
    if blocks is None:
        return _eager_split_qk_rmsnorm(
            fused_qkv,
            q_ln_weight,
            kv_ln_weight,
            q_lora_rank,
            kv_lora_rank,
            rope_dim,
            eps_f,
            q_scale_f,
            kv_scale_f,
            return_unscaled_q,
        )

    t_tokens = fused_qkv.shape[0]
    has_q_scale = q_scale_f != 1.0
    has_kv_scale = kv_scale_f != 1.0
    write_scaled_q = (not return_unscaled_q) or has_q_scale

    if return_unscaled_q and not has_q_scale:
        q_unscaled = torch.empty(
            (t_tokens, q_lora_rank), device=fused_qkv.device, dtype=fused_qkv.dtype
        )
        q_scaled = q_unscaled
    elif return_unscaled_q:
        q_unscaled = torch.empty(
            (t_tokens, q_lora_rank), device=fused_qkv.device, dtype=fused_qkv.dtype
        )
        q_scaled = torch.empty(
            (t_tokens, q_lora_rank), device=fused_qkv.device, dtype=fused_qkv.dtype
        )
    else:
        q_unscaled = None
        q_scaled = torch.empty(
            (t_tokens, q_lora_rank), device=fused_qkv.device, dtype=fused_qkv.dtype
        )

    compressed_kv = torch.empty(
        (t_tokens, kv_lora_rank), device=fused_qkv.device, dtype=fused_qkv.dtype
    )
    k_pe = torch.empty(
        (t_tokens, rope_dim), device=fused_qkv.device, dtype=fused_qkv.dtype
    )

    block_q, block_kv, block_r, max_block = blocks
    num_warps = 4 if max_block <= 2048 else (8 if max_block <= 4096 else 16)

    q_unscaled_ptr = q_unscaled if q_unscaled is not None else q_scaled

    _split_qk_rmsnorm_kernel[(t_tokens,)](
        fused_qkv,
        q_ln_weight,
        kv_ln_weight,
        q_scaled,
        q_unscaled_ptr,
        compressed_kv,
        k_pe,
        fused_qkv.stride(0),
        q_scaled.stride(0),
        q_unscaled_ptr.stride(0),
        compressed_kv.stride(0),
        k_pe.stride(0),
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        rope_dim=rope_dim,
        eps=eps_f,
        q_scale=q_scale_f,
        kv_scale=kv_scale_f,
        BLOCK_Q=block_q,
        BLOCK_KV=block_kv,
        BLOCK_R=block_r,
        RETURN_UNSCALED_Q=return_unscaled_q,
        WRITE_SCALED_Q=write_scaled_q,
        HAS_Q_SCALE=has_q_scale,
        HAS_KV_SCALE=has_kv_scale,
        num_warps=num_warps,
    )
    return q_scaled, q_unscaled, compressed_kv, k_pe
