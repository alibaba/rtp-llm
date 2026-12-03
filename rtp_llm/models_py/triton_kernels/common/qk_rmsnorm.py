"""Fused split + Q/K RMSNorm Triton kernels for attention projections."""

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.triton_kernels.common.offset import linear_offset_64


@triton.jit
def _fused_split_qk_rmsnorm_kernel(
    src_ptr,
    out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    stride_src_m: tl.int64,
    stride_out_m: tl.int64,
    eps,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)
    head_offset = h * HEAD_DIM + cols
    src_row_ptr = src_ptr + linear_offset_64(m, stride_src_m) + head_offset
    dst_row_ptr = out_ptr + linear_offset_64(m, stride_out_m) + head_offset

    x = tl.load(src_row_ptr)

    if h < Q_HEADS + KV_HEADS:
        xf = x.to(tl.float32)
        var = tl.sum(xf * xf, axis=0) / HEAD_DIM
        rstd = tl.rsqrt(var + eps)
        w_ptr = tl.where(h < Q_HEADS, q_weight_ptr, k_weight_ptr) + cols
        w = tl.load(w_ptr).to(tl.float32)
        y = (xf * rstd * w).to(dst_row_ptr.dtype.element_ty)
        tl.store(dst_row_ptr, y)
    else:
        tl.store(dst_row_ptr, x)


def _validate_head_dim(head_dim: int) -> None:
    if head_dim <= 0 or head_dim > 512 or head_dim != triton.next_power_of_2(head_dim):
        raise ValueError(f"head_dim must be a power of 2 in (0, 512], got {head_dim}")


def can_use_fused_qk_rmsnorm(
    x: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    head_dim: int,
    allow_strided_rows: bool = False,
) -> bool:
    """Return True if Triton fused Q/K RMSNorm supports the tensor layout and device."""
    return (
        torch.version.hip is None
        and x.is_cuda
        and x.dim() == 2
        and x.stride(1) == 1
        and (allow_strided_rows or x.is_contiguous())
        and x.dtype in (torch.bfloat16, torch.float16)
        and 0 < head_dim <= 512
        and head_dim == triton.next_power_of_2(head_dim)
        and q_weight.device == x.device == k_weight.device
        and q_weight.dtype == x.dtype == k_weight.dtype
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and q_weight.numel() == head_dim == k_weight.numel()
    )


def fused_split_qk_rmsnorm(
    qkv_source: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    head_num: int,
    kv_head_num: int,
    head_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Extract QKV from a strided 2D buffer while applying Q and K RMSNorm in one kernel."""
    _validate_head_dim(head_dim)
    qkv_size = (head_num + 2 * kv_head_num) * head_dim
    if qkv_source.shape[1] < qkv_size:
        raise ValueError(f"qkv_source width {qkv_source.shape[1]} < expected qkv_size {qkv_size}")
    m = qkv_source.shape[0]
    out = torch.empty((m, qkv_size), dtype=qkv_source.dtype, device=qkv_source.device)
    if m > 0:
        _fused_split_qk_rmsnorm_kernel[(m, head_num + 2 * kv_head_num)](
            qkv_source, out, q_weight, k_weight, qkv_source.stride(0), out.stride(0), eps,
            Q_HEADS=head_num, KV_HEADS=kv_head_num, HEAD_DIM=head_dim, num_warps=4,
        )
    return out
