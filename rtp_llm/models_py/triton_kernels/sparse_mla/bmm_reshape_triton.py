"""Fused per-head BMM + transpose + reshape for MLA attention output.

Replaces ``torch.bmm(attn.transpose(0,1), v_weight).transpose(0,1)`` followed
by ``.reshape(t, heads*dim)`` — the bmm produces ``[heads, t, dim]`` and the
transpose back to ``[t, heads, dim]`` is a non-contiguous view, so the caller's
reshape must copy. This kernel writes the final contiguous layout directly.
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_reshape_kernel(
    attn_ptr,
    w_ptr,
    out_ptr,
    T,
    stride_at,
    stride_ah,
    stride_ak,
    stride_wh,
    stride_wk,
    stride_wd,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)
    h = tl.program_id(2).to(tl.int64)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    t_mask = offs_t < T
    d_mask = offs_d < D

    acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    for k_start in tl.static_range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        attn = tl.load(
            attn_ptr
            + offs_t[:, None] * stride_at
            + h * stride_ah
            + offs_k[None, :] * stride_ak,
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            w_ptr
            + h * stride_wh
            + offs_k[:, None] * stride_wk
            + offs_d[None, :] * stride_wd,
            mask=k_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        acc += tl.dot(attn, w)

    # Output layout: [T, HEADS, D] contiguous (zero-copy view as [T, HEADS*D])
    out_offs = offs_t[:, None] * (HEADS * D) + h * D + offs_d[None, :]
    tl.store(
        out_ptr + out_offs,
        acc.to(out_ptr.dtype.element_ty),
        mask=t_mask[:, None] & d_mask[None, :],
    )


def fused_bmm_reshape(
    attn: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute ``attn[t,h,k] @ weight[h,k,d] -> out[t, h*D+d]`` in one kernel.

    Args:
        attn: [T, HEADS, K] (kv_lora_rank per head per token).
        weight: [HEADS, K, D] per-head output projection.
        out: optional pre-allocated [T, HEADS*D] or [T, HEADS, D].

    Returns:
        [T, HEADS*D] contiguous tensor (matching ``o_proj`` input layout).
    """
    T, HEADS, K = attn.shape
    D = weight.shape[-1]
    if out is None:
        out = torch.empty((T, HEADS * D), device=attn.device, dtype=attn.dtype)
    if T == 0:
        return out

    BLOCK_T = 64 if T >= 128 else 32
    BLOCK_K = max(16, min(128, triton.next_power_of_2(K)))
    BLOCK_D = max(16, min(128, triton.next_power_of_2(D)))
    num_warps = 8 if BLOCK_T >= 64 else 4
    num_stages = 4 if BLOCK_T >= 64 else 3
    grid = (triton.cdiv(T, BLOCK_T), triton.cdiv(D, BLOCK_D), HEADS)

    _bmm_reshape_kernel[grid](
        attn,
        weight,
        out,
        T,
        attn.stride(0),
        attn.stride(1),
        attn.stride(2),
        weight.stride(0),
        weight.stride(1),
        weight.stride(2),
        HEADS=HEADS,
        D=D,
        K=K,
        BLOCK_T=BLOCK_T,
        BLOCK_K=BLOCK_K,
        BLOCK_D=BLOCK_D,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


__all__ = ["fused_bmm_reshape"]
