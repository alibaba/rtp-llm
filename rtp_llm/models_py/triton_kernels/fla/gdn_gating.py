# adpated from vllm: https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_next.py

from typing import Optional

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.triton_kernels.common.offset import linear_offset_64
from rtp_llm.models_py.triton_kernels.fla.index import fast_launch_triton_kernel, prepare_chunk_indices
from rtp_llm.models_py.triton_kernels.fla.utils import is_amd


def _dev_stream(device: torch.device):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return dev_idx, torch.cuda.current_stream(dev_idx).cuda_stream


@triton.jit(do_not_specialize=["seq_len", "stride_ab"])
def fused_gdn_gating_kernel(
    g, beta_output, A_log, a, b, dt_bias, seq_len, NUM_HEADS: tl.constexpr,
    stride_ab: tl.int64, beta: tl.constexpr, threshold: tl.constexpr, BLK_HEADS: tl.constexpr,
):
    i_b, i_s, i_d = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    head_off = i_d * BLK_HEADS + tl.arange(0, BLK_HEADS)
    row_idx = tl.cast(i_b, tl.int64) * seq_len + i_s
    off, ba_off, mask = linear_offset_64(row_idx, NUM_HEADS) + head_off, linear_offset_64(row_idx, stride_ab) + head_off, head_off < NUM_HEADS
    blk_A_log = tl.load(A_log + head_off, mask=mask)
    blk_a, blk_b, blk_bias = tl.load(a + ba_off, mask=mask), tl.load(b + ba_off, mask=mask), tl.load(dt_bias + head_off, mask=mask)
    x = blk_a.to(tl.float32) + blk_bias.to(tl.float32)
    softplus_x = tl.where(beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x)
    tl.store(g + off, (-tl.exp(blk_A_log.to(tl.float32)) * softplus_x).to(g.dtype.element_ty), mask=mask)
    tl.store(beta_output + off, tl.sigmoid(blk_b.to(tl.float32)).to(beta_output.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["T", "stride_ab", "scale"])
def fused_gdn_gating_chunk_cumsum_kernel(
    g_out, beta_out, A_log, a, b, dt_bias, cu_seqlens, chunk_indices, scale, T, stride_ab: tl.int64,
    H: tl.constexpr, BT: tl.constexpr, BH: tl.constexpr, beta_val: tl.constexpr, threshold: tl.constexpr,
    HAS_SCALE: tl.constexpr, IS_VARLEN: tl.constexpr,
):
    i_t, i_hb = tl.program_id(0), tl.program_id(1)
    if IS_VARLEN:
        i_n, i_chunk = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        seq_len = eos - bos
    else:
        i_chunk, bos, seq_len = i_t, 0, T

    bos64 = tl.cast(bos, tl.int64)
    t_offs = tl.cast(i_chunk, tl.int64) * BT + tl.arange(0, BT).to(tl.int64)
    h_offs = tl.cast(i_hb, tl.int64) * BH + tl.arange(0, BH).to(tl.int64)
    h_mask = h_offs < H
    mask_2d = (t_offs < seq_len)[:, None] & h_mask[None, :]
    blk_A_log, blk_bias = tl.load(A_log + h_offs, mask=h_mask, other=0.0).to(tl.float32), tl.load(dt_bias + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    ab_offs = (bos64 + t_offs[:, None]) * stride_ab + h_offs[None, :]
    blk_a, blk_b = tl.load(a + ab_offs, mask=mask_2d, other=0.0).to(tl.float32), tl.load(b + ab_offs, mask=mask_2d, other=0.0).to(tl.float32)
    x = blk_a + blk_bias[None, :]
    softplus_x = tl.where(beta_val * x <= threshold, (1.0 / beta_val) * tl.log(1.0 + tl.exp(beta_val * x)), x)
    blk_g_cumsum = tl.cumsum(tl.where(mask_2d, -tl.exp(blk_A_log[None, :]) * softplus_x, 0.0), axis=0)
    if HAS_SCALE:
        blk_g_cumsum *= scale
    out_offs = (bos64 + t_offs[:, None]) * H + h_offs[None, :]
    tl.store(g_out + out_offs, blk_g_cumsum, mask=mask_2d)
    tl.store(beta_out + out_offs, tl.sigmoid(blk_b).to(beta_out.dtype.element_ty), mask=mask_2d)


def fused_gdn_gating_chunk_cumsum(
    A_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor] = None, chunk_indices: Optional[torch.Tensor] = None,
    chunk_size: int = 64, beta: float = 1.0, threshold: float = 20.0, scale: Optional[float] = None,
    block_h: int = 16, num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GDN gating + chunk-local cumsum producing (g_cumsum, beta_output)."""
    batch, num_heads = a.shape
    assert b.shape == (batch, num_heads) and chunk_size == 2 ** (chunk_size.bit_length() - 1)
    if a.stride(1) != 1 or b.stride(1) != 1 or a.stride(0) != b.stride(0):
        a, b = a.contiguous(), b.contiguous()
    g_cumsum = torch.empty(1, batch, num_heads, dtype=torch.float32, device=a.device)
    beta_output = torch.empty(1, batch, num_heads, dtype=(torch.float32 if is_amd else b.dtype), device=b.device)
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
        chunk_indices, nt = None, (batch + chunk_size - 1) // chunk_size
    bh = min(block_h, triton.next_power_of_2(num_heads))
    dev_idx, stream = _dev_stream(a.device)
    ptr_or = g_cumsum.data_ptr() | beta_output.data_ptr() | A_log.data_ptr() | a.data_ptr() | b.data_ptr() | dt_bias.data_ptr()
    if cu_seqlens is not None:
        ptr_or |= cu_seqlens.data_ptr() | chunk_indices.data_ptr()
    has_scale = scale is not None
    cache_key = (
        "fused_gdn_gating_chunk_cumsum", dev_idx, A_log.dtype, a.dtype, b.dtype, dt_bias.dtype,
        cu_seqlens.dtype if cu_seqlens is not None else None, chunk_indices.dtype if chunk_indices is not None else None,
        num_heads, chunk_size, bh, beta, threshold, has_scale, is_varlen, num_warps, (ptr_or & 15) == 0,
    )
    fast_launch_triton_kernel(
        fused_gdn_gating_chunk_cumsum_kernel, cache_key, nt, (num_heads + bh - 1) // bh, 1, stream,
        (g_cumsum, beta_output, A_log, a, b, dt_bias, cu_seqlens, chunk_indices, scale, batch, a.stride(0),
         num_heads, chunk_size, bh, beta, threshold, has_scale, is_varlen),
        num_warps=num_warps, num_stages=1,
    )
    return g_cumsum, beta_output


def fused_gdn_gating(
    A_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor, beta: float = 1.0, threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused computation of g (fp32) and beta (fp32 on ROCm, b.dtype on CUDA) for GDN."""
    batch, num_heads = a.shape
    stride_ab = a.stride(0)
    assert a.stride(1) == 1 and b.stride(1) == 1 and stride_ab == b.stride(0)
    g = torch.empty(1, batch, num_heads, dtype=torch.float32, device=a.device)
    beta_output = torch.empty(1, batch, num_heads, dtype=(torch.float32 if is_amd else b.dtype), device=b.device)
    if batch == 0:
        return g, beta_output
    dev_idx, stream = _dev_stream(a.device)
    ptr_or = g.data_ptr() | beta_output.data_ptr() | A_log.data_ptr() | a.data_ptr() | b.data_ptr() | dt_bias.data_ptr()
    cache_key = ("fused_gdn_gating", dev_idx, g.dtype, beta_output.dtype, A_log.dtype, a.dtype, b.dtype, dt_bias.dtype, num_heads, beta, threshold, 8, (ptr_or & 15) == 0)
    fast_launch_triton_kernel(
        fused_gdn_gating_kernel, cache_key, batch, 1, triton.cdiv(num_heads, 8), stream,
        (g, beta_output, A_log, a, b, dt_bias, 1, num_heads, stride_ab, beta, threshold, 8), num_warps=1,
    )
    return g, beta_output
