# adpated from vllm: https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_next.py

from typing import Optional

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.triton_kernels.common.offset import linear_offset_64
from rtp_llm.models_py.triton_kernels.fla.index import (
    fast_launch_triton_kernel,
    prepare_chunk_indices,
)
from rtp_llm.models_py.triton_kernels.fla.utils import is_amd


@triton.jit(do_not_specialize=["seq_len", "stride_ab"])
def fused_gdn_gating_kernel(
    g,
    beta_output,
    A_log,
    a,
    b,
    dt_bias,
    seq_len,
    NUM_HEADS: tl.constexpr,
    stride_ab: tl.int64,  # stride for a and b batch dimension
    beta: tl.constexpr,
    threshold: tl.constexpr,
    BLK_HEADS: tl.constexpr,
):
    i_b, i_s, i_d = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    head_off = i_d * BLK_HEADS + tl.arange(0, BLK_HEADS)

    row_idx = tl.cast(i_b, tl.int64) * seq_len + i_s
    off = linear_offset_64(row_idx, NUM_HEADS) + head_off
    ba_off = linear_offset_64(row_idx, stride_ab) + head_off
    mask = head_off < NUM_HEADS
    blk_A_log = tl.load(A_log + head_off, mask=mask)
    blk_a = tl.load(a + ba_off, mask=mask)
    blk_b = tl.load(b + ba_off, mask=mask)
    blk_bias = tl.load(dt_bias + head_off, mask=mask)
    # If the model is loaded in fp16, without the .float() here, A might be -inf
    x = blk_a.to(tl.float32) + blk_bias.to(tl.float32)
    softplus_x = tl.where(
        beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
    )
    blk_g = -tl.exp(blk_A_log.to(tl.float32)) * softplus_x
    tl.store(g + off, blk_g.to(g.dtype.element_ty), mask=mask)
    # compute beta_output = sigmoid(b)
    blk_beta_output = tl.sigmoid(blk_b.to(tl.float32))
    tl.store(
        beta_output + off, blk_beta_output.to(beta_output.dtype.element_ty), mask=mask
    )


@triton.jit(do_not_specialize=["T", "stride_ab", "scale"])
def fused_gdn_gating_chunk_cumsum_kernel(
    g_out,
    beta_out,
    A_log,
    a,
    b,
    dt_bias,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    stride_ab: tl.int64,
    H: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    beta_val: tl.constexpr,
    threshold: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0)
    i_hb = tl.program_id(1)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_chunk = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        seq_len = eos - bos
    else:
        i_chunk = i_t
        bos = 0
        seq_len = T

    bos64 = tl.cast(bos, tl.int64)
    t_offs = tl.cast(i_chunk, tl.int64) * BT + tl.arange(0, BT).to(tl.int64)
    t_mask = t_offs < seq_len

    h_offs = tl.cast(i_hb, tl.int64) * BH + tl.arange(0, BH).to(tl.int64)
    h_mask = h_offs < H
    mask_2d = t_mask[:, None] & h_mask[None, :]

    blk_A_log = tl.load(A_log + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    blk_bias = tl.load(dt_bias + h_offs, mask=h_mask, other=0.0).to(tl.float32)

    ab_offs = (bos64 + t_offs[:, None]) * stride_ab + h_offs[None, :]
    blk_a = tl.load(a + ab_offs, mask=mask_2d, other=0.0).to(tl.float32)
    blk_b = tl.load(b + ab_offs, mask=mask_2d, other=0.0).to(tl.float32)

    x = blk_a + blk_bias[None, :]
    softplus_x = tl.where(
        beta_val * x <= threshold,
        (1.0 / beta_val) * tl.log(1.0 + tl.exp(beta_val * x)),
        x,
    )
    blk_g = tl.where(mask_2d, -tl.exp(blk_A_log[None, :]) * softplus_x, 0.0)
    blk_g_cumsum = tl.cumsum(blk_g, axis=0)
    if HAS_SCALE:
        blk_g_cumsum *= scale

    out_offs = (bos64 + t_offs[:, None]) * H + h_offs[None, :]
    tl.store(g_out + out_offs, blk_g_cumsum, mask=mask_2d)

    blk_beta = tl.sigmoid(blk_b)
    tl.store(
        beta_out + out_offs,
        blk_beta.to(beta_out.dtype.element_ty),
        mask=mask_2d,
    )


def fused_gdn_gating_chunk_cumsum(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: Optional[float] = None,
    block_h: int = 16,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GDN gating + chunk-local cumsum producing (g_cumsum, beta_output)."""
    batch, num_heads = a.shape
    assert b.shape == (batch, num_heads)
    if a.stride(1) != 1 or b.stride(1) != 1 or a.stride(0) != b.stride(0):
        a = a.contiguous()
        b = b.contiguous()
    assert chunk_size == 2 ** (chunk_size.bit_length() - 1)

    beta_dtype = torch.float32 if is_amd else b.dtype
    g_cumsum = torch.empty(1, batch, num_heads, dtype=torch.float32, device=a.device)
    beta_output = torch.empty(1, batch, num_heads, dtype=beta_dtype, device=b.device)
    if batch == 0:
        return g_cumsum, beta_output

    is_varlen = cu_seqlens is not None
    if is_varlen:
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        nt = chunk_indices.shape[0]
        if nt == 0:
            return g_cumsum, beta_output
    else:
        chunk_indices = None
        nt = (batch + chunk_size - 1) // chunk_size

    bh = min(block_h, triton.next_power_of_2(num_heads))
    gy = (num_heads + bh - 1) // bh
    dev = a.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(dev_idx).cuda_stream
    ptr_or = (
        g_cumsum.data_ptr()
        | beta_output.data_ptr()
        | A_log.data_ptr()
        | a.data_ptr()
        | b.data_ptr()
        | dt_bias.data_ptr()
    )
    if cu_seqlens is not None:
        ptr_or |= cu_seqlens.data_ptr() | chunk_indices.data_ptr()
    aligned = (ptr_or & 15) == 0
    has_scale = scale is not None
    cache_key = (
        "fused_gdn_gating_chunk_cumsum",
        dev_idx,
        A_log.dtype,
        a.dtype,
        b.dtype,
        dt_bias.dtype,
        cu_seqlens.dtype if cu_seqlens is not None else None,
        chunk_indices.dtype if chunk_indices is not None else None,
        num_heads,
        chunk_size,
        bh,
        beta,
        threshold,
        has_scale,
        is_varlen,
        num_warps,
        aligned,
    )
    fast_launch_triton_kernel(
        fused_gdn_gating_chunk_cumsum_kernel,
        cache_key,
        nt,
        gy,
        1,
        stream,
        (
            g_cumsum,
            beta_output,
            A_log,
            a,
            b,
            dt_bias,
            cu_seqlens,
            chunk_indices,
            scale,
            batch,
            a.stride(0),
            num_heads,
            chunk_size,
            bh,
            beta,
            threshold,
            has_scale,
            is_varlen,
        ),
        num_warps=num_warps,
        num_stages=1,
    )
    return g_cumsum, beta_output


def fused_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused computation of g and beta for Gated Delta Net.

    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
    beta_output = sigmoid(b)

    Returns:
        g: always fp32 (gate values).
        beta_output: fp32 on ROCm (avoids lossy sigmoid→bf16 truncation before
            the FlyDSL megakernel re-casts to bf16 internally); preserves
            b.dtype (typically bf16) on CUDA to keep the original contract.
    """
    batch, num_heads = a.shape
    seq_len = 1

    # Get strides for a and b to support non-contiguous tensors
    # Expected shape: [batch, num_heads]
    stride_ab = a.stride(0)  # batch dimension stride
    stride_ah = a.stride(1)  # heads dimension stride
    stride_bb = b.stride(0)
    stride_bh = b.stride(1)

    assert (
        stride_ah == 1 and stride_bh == 1
    ), f"stride_ah must be 1 and stride_bh must be 1"
    assert stride_ab == stride_bb, f"stride_ab must be equal to stride_bb"

    gz = triton.cdiv(num_heads, 8)
    g = torch.empty(1, batch, num_heads, dtype=torch.float32, device=a.device)
    # On ROCm the FlyDSL megakernel internally casts beta to bf16, so keeping
    # fp32 here avoids lossy sigmoid→bf16 truncation before the cast.
    # On CUDA the downstream chunk/recurrent kernels consume beta in its
    # original dtype (bf16), so we preserve it to avoid breaking the contract.
    beta_dtype = torch.float32 if is_amd else b.dtype
    beta_output = torch.empty(1, batch, num_heads, dtype=beta_dtype, device=b.device)
    if batch == 0:
        return g, beta_output
    dev = a.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(dev_idx).cuda_stream
    aligned = (
        (
            g.data_ptr()
            | beta_output.data_ptr()
            | A_log.data_ptr()
            | a.data_ptr()
            | b.data_ptr()
            | dt_bias.data_ptr()
        )
        & 15
    ) == 0
    cache_key = (
        "fused_gdn_gating",
        dev_idx,
        g.dtype,
        beta_output.dtype,
        A_log.dtype,
        a.dtype,
        b.dtype,
        dt_bias.dtype,
        num_heads,
        beta,
        threshold,
        8,
        aligned,
    )
    fast_launch_triton_kernel(
        fused_gdn_gating_kernel,
        cache_key,
        batch,
        seq_len,
        gz,
        stream,
        (
            g,
            beta_output,
            A_log,
            a,
            b,
            dt_bias,
            seq_len,
            num_heads,
            stride_ab,
            beta,
            threshold,
            8,
        ),
        num_warps=1,
    )
    return g, beta_output
