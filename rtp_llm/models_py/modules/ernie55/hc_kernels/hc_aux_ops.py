"""Auxiliary ERNIE-5.5 Triton ops (stream expand, MultiMax, MTP fusion, aux capture, FP32->BF16 cast)."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    allocate_contiguous_fp8_scale,
)


def _validate_aux_out(
    aux_out: torch.Tensor,
    T: int,
    dim: int,
    aux_col_offset: int,
    device: torch.device,
) -> None:
    if aux_out.ndim != 2 or aux_out.stride(1) != 1:
        raise ValueError(
            f"aux_out must be 2D with unit inner stride, got shape={tuple(aux_out.shape)} stride={aux_out.stride()}"
        )
    if aux_out.device != device:
        raise ValueError(f"aux_out device {aux_out.device} != stream device {device}")
    if int(aux_out.shape[0]) < T:
        raise ValueError(f"aux_out rows {int(aux_out.shape[0])} < T={T}")
    if aux_col_offset < 0 or int(aux_out.shape[1]) < aux_col_offset + dim:
        raise ValueError(
            f"aux_out cols {int(aux_out.shape[1])} cannot hold [{aux_col_offset}:{aux_col_offset + dim}]"
        )


def _flatten_streams_2d(
    x: torch.Tensor, n: int, dim: int
) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    """View ``[..., n*dim]`` or ``[..., n, dim]`` streams as ``[T, n*dim]`` without copying."""
    width = n * dim
    if x.ndim >= 2 and x.shape[-2:] == (n, dim):
        if x.stride(-1) != 1 or x.stride(-2) != dim:
            raise ValueError(
                f"Expected contiguous stream dims (stride ({dim}, 1)), got {x.stride()}"
            )
        # Leading dims must be contiguous among themselves: the [T, width]
        # row stride below is ``stride(-3)``, which only addresses leading
        # dims correctly when every outer stride equals the product of the
        # inner extents.  A gapped leading dim (e.g. a padded 4D parent)
        # would silently mis-flatten rows.
        expected = width
        for ax in range(x.ndim - 3, -1, -1):
            if x.stride(ax) != expected:
                raise ValueError(
                    f"Gapped leading-dim stride at dim {ax}: stride {x.stride(ax)} "
                    f"!= {expected} (streams must be leading-contiguous, got {x.stride()})"
                )
            expected *= x.shape[ax]
        lead_shape = tuple(x.shape[:-2])
        T = math.prod(lead_shape)
        x_2d = x.as_strided((T, width), (x.stride(-3) if x.ndim >= 3 else width, 1))
        return x_2d, lead_shape
    if x.shape[-1] != width:
        raise ValueError(
            f"Expected trailing width {width} or ({n}, {dim}), got shape {tuple(x.shape)}"
        )
    if x.stride(-1) != 1:
        raise ValueError(f"Expected unit inner stride, got {x.stride()}")
    lead_shape = tuple(x.shape[:-1])
    if x.ndim == 2:
        return x, lead_shape
    x_2d = x.view(-1, width)
    return x_2d, lead_shape


@triton.jit
def _fmul_rn(a, b):
    ab, bb = tl.broadcast(a, b)
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [ab, bb],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _fadd_rn(a, b):
    ab, bb = tl.broadcast(a, b)
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [ab, bb],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _ernie_embed_stream_expand_kernel(
    ids_ptr,
    embed_ptr,
    pos_ptr,
    out_ptr,
    vocab_size,
    embed_stride_v,
    out_stride_t,
    N: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_POS_MASK: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < DIM

    tok_id = tl.load(ids_ptr + pid_t).to(tl.int64)
    if HAS_POS_MASK:
        pos_val = tl.load(pos_ptr + pid_t)
        valid_tok = (pos_val != 0) & (tok_id >= 0) & (tok_id < vocab_size)
    else:
        valid_tok = (tok_id >= 0) & (tok_id < vocab_size)

    safe_tok = tl.where(valid_tok, tok_id, 0)
    emb = tl.load(
        embed_ptr + safe_tok * embed_stride_v + c_offs,
        mask=c_mask & valid_tok,
        other=0.0,
    ).to(out_ptr.dtype.element_ty)

    out_base = out_ptr + pid_t * out_stride_t
    for j in tl.static_range(N):
        tl.store(out_base + j * DIM + c_offs, emb, mask=c_mask)


def ernie_embed_stream_expand(
    input_ids: torch.Tensor,
    embed_weight: torch.Tensor,
    n: int = 4,
    out_dtype: torch.dtype = torch.float32,
    mask_pos0_positions: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused embedding gather + ``n``-stream replication (with optional pos==0 masking)."""
    vocab_size, dim = embed_weight.shape
    width = n * dim
    lead_shape = tuple(input_ids.shape)
    ids_1d = input_ids.view(-1)
    T = ids_1d.shape[0]

    if out is None:
        out_2d = torch.empty((T, width), dtype=out_dtype, device=embed_weight.device)
    else:
        if out.shape != (*lead_shape, width) or out.dtype != out_dtype:
            raise ValueError(
                f"out ({tuple(out.shape)}, {out.dtype}) != {(*lead_shape, width)}, {out_dtype}"
            )
        out_2d = out.view(T, width)

    if T == 0:
        return out_2d.view(*lead_shape, width)

    has_pos_mask = mask_pos0_positions is not None
    pos_1d = mask_pos0_positions.view(-1) if has_pos_mask else ids_1d

    block_c = 256 if dim >= 256 else max(16, triton.next_power_of_2(dim))
    grid = (T, triton.cdiv(dim, block_c))

    _ernie_embed_stream_expand_kernel[grid](
        ids_1d,
        embed_weight,
        pos_1d,
        out_2d,
        vocab_size,
        embed_weight.stride(0),
        out_2d.stride(0),
        N=n,
        DIM=dim,
        BLOCK_C=block_c,
        HAS_POS_MASK=has_pos_mask,
        num_warps=2,
    )
    return out_2d.view(*lead_shape, width)


@triton.jit(do_not_specialize=["num_tokens"])
def _ernie_multimax_1d_kernel(
    x_ptr,
    ranges_ptr,
    ts_ptr,
    out_ptr,
    num_tokens,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    n_elements = num_tokens.to(tl.int64) * vocab_size.to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < n_elements

    r0 = tl.load(ranges_ptr + 0).to(tl.float32)
    r1 = tl.load(ranges_ptr + 1).to(tl.float32)
    r2 = tl.load(ranges_ptr + 2).to(tl.float32)
    r3 = tl.load(ranges_ptr + 3).to(tl.float32)
    t0 = tl.load(ts_ptr + 0).to(tl.float32)
    t1 = tl.load(ts_ptr + 1).to(tl.float32)
    t2 = tl.load(ts_ptr + 2).to(tl.float32)
    t3 = tl.load(ts_ptr + 3).to(tl.float32)

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u0 = tl.maximum(_fadd_rn(r0, -x), 0.0)
    u1 = tl.maximum(_fadd_rn(x, -r1), 0.0)
    u2 = tl.maximum(_fadd_rn(r2, -x), 0.0)
    u3 = tl.maximum(_fadd_rn(x, -r3), 0.0)
    y = _fadd_rn(x, _fmul_rn(t0, u0))
    y = _fadd_rn(y, _fmul_rn(t1, u1))
    y = _fadd_rn(y, _fmul_rn(t2, _fmul_rn(u2, u2)))
    y = _fadd_rn(y, _fmul_rn(t3, _fmul_rn(u3, u3)))
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ernie_multimax_2d_kernel(
    x_ptr,
    ranges_ptr,
    ts_ptr,
    out_ptr,
    vocab_size,
    x_stride_t,
    out_stride_t,
    BLOCK_V: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_v = tl.program_id(1).to(tl.int64)
    v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
    mask = v_offs < vocab_size

    r0 = tl.load(ranges_ptr + 0).to(tl.float32)
    r1 = tl.load(ranges_ptr + 1).to(tl.float32)
    r2 = tl.load(ranges_ptr + 2).to(tl.float32)
    r3 = tl.load(ranges_ptr + 3).to(tl.float32)
    t0 = tl.load(ts_ptr + 0).to(tl.float32)
    t1 = tl.load(ts_ptr + 1).to(tl.float32)
    t2 = tl.load(ts_ptr + 2).to(tl.float32)
    t3 = tl.load(ts_ptr + 3).to(tl.float32)

    x = tl.load(x_ptr + pid_t * x_stride_t + v_offs, mask=mask, other=0.0).to(
        tl.float32
    )
    u0 = tl.maximum(_fadd_rn(r0, -x), 0.0)
    u1 = tl.maximum(_fadd_rn(x, -r1), 0.0)
    u2 = tl.maximum(_fadd_rn(r2, -x), 0.0)
    u3 = tl.maximum(_fadd_rn(x, -r3), 0.0)
    y = _fadd_rn(x, _fmul_rn(t0, u0))
    y = _fadd_rn(y, _fmul_rn(t1, u1))
    y = _fadd_rn(y, _fmul_rn(t2, _fmul_rn(u2, u2)))
    y = _fadd_rn(y, _fmul_rn(t3, _fmul_rn(u3, u3)))
    tl.store(
        out_ptr + pid_t * out_stride_t + v_offs,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def ernie_multimax(
    logits_f32: torch.Tensor,
    ranges_f32: torch.Tensor,
    ts_f32: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused ERNIE MultiMax logits correction over ``[T, V]`` (supports ``out=logits_f32``)."""
    vocab_size = logits_f32.shape[-1]
    lead_shape = tuple(logits_f32.shape[:-1])
    T = math.prod(lead_shape) if lead_shape else 1

    if out is None:
        out = torch.empty_like(logits_f32)
    elif out.shape != logits_f32.shape or out.dtype != logits_f32.dtype:
        raise ValueError(
            f"out ({tuple(out.shape)}, {out.dtype}) must match logits ({tuple(logits_f32.shape)}, {logits_f32.dtype})"
        )

    if T == 0 or vocab_size == 0:
        return out

    block_size = 1024
    if logits_f32.is_contiguous() and out.is_contiguous():
        grid_1d = (triton.cdiv(T * vocab_size, block_size),)
        _ernie_multimax_1d_kernel[grid_1d](
            logits_f32,
            ranges_f32,
            ts_f32,
            out,
            T,
            vocab_size,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
    else:
        if logits_f32.stride(-1) != 1 or out.stride(-1) != 1:
            raise ValueError("ernie_multimax requires unit inner stride")
        x_2d = logits_f32.view(T, vocab_size)
        out_2d = out.view(T, vocab_size)
        grid_2d = (T, triton.cdiv(vocab_size, block_size))
        _ernie_multimax_2d_kernel[grid_2d](
            x_2d,
            ranges_f32,
            ts_f32,
            out_2d,
            vocab_size,
            x_2d.stride(0),
            out_2d.stride(0),
            BLOCK_V=block_size,
            num_warps=4,
        )
    return out


@triton.jit(do_not_specialize=["stride_scale_k"])
def _ernie_mtp_embed_enorm_fp8_quant_kernel(
    ids_ptr,
    embed_ptr,
    enorm_ptr,
    pos_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    vocab_size,
    stride_ids_t,
    stride_pos_t,
    stride_emb_v,
    stride_out_m,
    stride_scale_m,
    stride_scale_k,
    size_d,
    num_groups,
    num_packed,
    norm_eps,
    quant_eps,
    HAS_POS_MASK: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
    NUM_PACKED_PAD: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    tok_id = tl.load(ids_ptr + m * tl.cast(stride_ids_t, tl.int64)).to(tl.int64)
    if HAS_POS_MASK:
        pos_val = tl.load(pos_ptr + m * tl.cast(stride_pos_t, tl.int64))
        valid_tok = (pos_val != 0) & (tok_id >= 0) & (tok_id < vocab_size)
    else:
        valid_tok = (tok_id >= 0) & (tok_id < vocab_size)
    safe_tok = tl.where(valid_tok, tok_id, 0)

    gp_offs = tl.arange(0, NUM_PACKED_PAD)[:, None, None]
    g4_offs = tl.arange(0, 4)[None, :, None]
    d128_offs = tl.arange(0, 128)[None, None, :]
    col_offs = gp_offs * 512 + g4_offs * 128 + d128_offs
    col_mask = col_offs < size_d

    emb_row_ptr = embed_ptr + safe_tok * tl.cast(stride_emb_v, tl.int64)
    xf = tl.load(emb_row_ptr + col_offs, mask=col_mask & valid_tok, other=0.0).to(
        tl.float32
    )

    sum_sq = tl.sum(tl.sum(tl.sum(xf * xf, axis=2), axis=1), axis=0)
    rstd = tl.rsqrt(sum_sq / tl.cast(size_d, tl.float32) + norm_eps)
    wf = tl.load(enorm_ptr + col_offs, mask=col_mask, other=0.0).to(tl.float32)
    # Match ErnieRMSNorm single rounding to enorm_weight dtype (bf16) before quant.
    vals = (xf * rstd * wf).to(enorm_ptr.dtype.element_ty).to(tl.float32)
    vals = tl.where(col_mask, vals, 0.0)

    amax = tl.max(tl.abs(vals), axis=2)
    raw_s = tl.maximum(amax, quant_eps) * (1.0 / 448.0)

    stride_out_m_i64 = tl.cast(stride_out_m, tl.int64)
    stride_scale_m_i64 = tl.cast(stride_scale_m, tl.int64)
    stride_scale_k_i64 = tl.cast(stride_scale_k, tl.int64)

    if SCALE_UE8M0:
        s_bits = raw_s.to(tl.int32, bitcast=True)
        s_exp = (s_bits >> 23) & 0xFF
        s_mant = (s_bits & 0x7FFFFF) != 0
        ue8m0_exp = tl.minimum(tl.maximum(s_exp + s_mant.to(tl.int32), 1), 254)
        scale_inv = (ue8m0_exp << 23).to(tl.float32, bitcast=True)
        q = tl.clamp(vals / scale_inv[:, :, None], -448.0, 448.0).to(
            out_fp8_ptr.dtype.element_ty
        )
        tl.store(out_fp8_ptr + m * stride_out_m_i64 + col_offs, q, mask=col_mask)

        g_idx = tl.arange(0, NUM_PACKED_PAD)[:, None] * 4 + tl.arange(0, 4)[None, :]
        exp_valid = tl.where(g_idx < num_groups, ue8m0_exp, 0)
        shifts = tl.arange(0, 4)[None, :] * 8
        packed = tl.sum(exp_valid << shifts, axis=1).to(tl.int32)
        gp_1d = tl.arange(0, NUM_PACKED_PAD)
        tl.store(
            out_scale_ptr + m * stride_scale_m_i64 + gp_1d * stride_scale_k_i64,
            packed,
            mask=gp_1d < num_packed,
        )
    else:
        q = tl.clamp(vals / raw_s[:, :, None], -448.0, 448.0).to(
            out_fp8_ptr.dtype.element_ty
        )
        tl.store(out_fp8_ptr + m * stride_out_m_i64 + col_offs, q, mask=col_mask)
        g_idx = tl.arange(0, NUM_PACKED_PAD)[:, None] * 4 + tl.arange(0, 4)[None, :]
        tl.store(
            out_scale_ptr + m * stride_scale_m_i64 + g_idx * stride_scale_k_i64,
            raw_s,
            mask=g_idx < num_groups,
        )


def ernie_mtp_embed_enorm_fp8_quant(
    input_ids: torch.Tensor,
    embed_weight: torch.Tensor,
    enorm_weight: torch.Tensor,
    norm_eps: float = 1e-6,
    *,
    positions: Optional[torch.Tensor] = None,
    scale_ue8m0: Optional[bool] = None,
    quant_eps: float = 1e-10,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel MTP ``embed[input_ids]`` + ``ErnieRMSNorm`` + ``1x128`` FP8 quant."""
    vocab_size, dim = embed_weight.shape
    if dim % 128 != 0:
        raise ValueError(
            f"ernie_mtp_embed_enorm_fp8_quant requires dim % 128 == 0, got {dim}"
        )
    if enorm_weight.shape != (dim,) or not enorm_weight.is_contiguous():
        raise ValueError(
            f"enorm_weight must be contiguous ({dim},), got {tuple(enorm_weight.shape)}"
        )

    ids_1d = input_ids.view(-1) if input_ids.is_contiguous() else input_ids.reshape(-1)
    T = ids_1d.shape[0]
    use_ue8m0 = is_deep_gemm_e8m0_used() if scale_ue8m0 is None else bool(scale_ue8m0)

    if out_fp8 is None:
        out_fp8 = torch.empty(
            (T, dim), device=embed_weight.device, dtype=torch.float8_e4m3fn
        )
    if out_scale is None:
        out_scale = allocate_contiguous_fp8_scale(
            T, dim, embed_weight.device, 128, scale_ue8m0=use_ue8m0
        )
    if T == 0:
        return out_fp8, out_scale

    has_pos_mask = positions is not None
    if has_pos_mask:
        assert positions is not None
        pos_1d = (
            positions.view(-1) if positions.is_contiguous() else positions.reshape(-1)
        )
        if pos_1d.shape[0] != T:
            raise ValueError(f"positions length {pos_1d.shape[0]} != T={T}")
    else:
        pos_1d = ids_1d

    num_groups = dim // 128
    num_packed = triton.cdiv(num_groups, 4)
    num_packed_pad = triton.next_power_of_2(max(num_packed, 1))
    num_warps = 8 if dim >= 4096 else 4

    _ernie_mtp_embed_enorm_fp8_quant_kernel[(T,)](
        ids_1d,
        embed_weight,
        enorm_weight,
        pos_1d,
        out_fp8,
        out_scale,
        vocab_size,
        ids_1d.stride(0),
        pos_1d.stride(0),
        embed_weight.stride(0),
        out_fp8.stride(0),
        out_scale.stride(0),
        out_scale.stride(1),
        dim,
        num_groups,
        num_packed,
        float(norm_eps),
        float(quant_eps),
        HAS_POS_MASK=has_pos_mask,
        SCALE_UE8M0=use_ue8m0,
        NUM_PACKED_PAD=num_packed_pad,
        num_warps=num_warps,
    )
    return out_fp8, out_scale


@triton.jit
def _ernie_mtp_broadcast_add_kernel(
    e_ptr,
    h_ptr,
    out_ptr,
    e_stride_t,
    h_stride_t,
    h_stride_s,
    out_stride_t,
    N: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < DIM

    e_val = tl.load(
        e_ptr + pid_t * tl.cast(e_stride_t, tl.int64) + c_offs,
        mask=c_mask,
        other=0.0,
    ).to(tl.float32)

    h_base = h_ptr + pid_t * tl.cast(h_stride_t, tl.int64)
    out_base = out_ptr + pid_t * tl.cast(out_stride_t, tl.int64)
    h_s_stride = tl.cast(h_stride_s, tl.int64)

    for j in tl.static_range(N):
        h_val = tl.load(h_base + j * h_s_stride + c_offs, mask=c_mask, other=0.0).to(
            tl.float32
        )
        s_val = _fadd_rn(e_val, h_val).to(out_ptr.dtype.element_ty)
        tl.store(out_base + j * DIM + c_offs, s_val, mask=c_mask)


def ernie_mtp_broadcast_add(
    e_proj_bf16: torch.Tensor,
    h_proj_bf16: torch.Tensor,
    *,
    n: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-kernel ``(e_proj_bf16[:, None, :] + h_proj_bf16.view(T, n, dim)).reshape(T, n*dim)``."""
    if e_proj_bf16.dim() != 2 or e_proj_bf16.stride(-1) != 1:
        raise ValueError(
            f"e_proj_bf16 must be 2D [T, dim] with unit inner stride, got {tuple(e_proj_bf16.shape)}"
        )
    if h_proj_bf16.stride(-1) != 1:
        raise ValueError(
            f"h_proj_bf16 must have unit inner stride, got stride {h_proj_bf16.stride()}"
        )

    T, dim = e_proj_bf16.shape
    if h_proj_bf16.dim() == 3:
        if h_proj_bf16.shape[0] != T or h_proj_bf16.shape[2] != dim:
            raise ValueError(
                f"3D h_proj_bf16 shape {tuple(h_proj_bf16.shape)} incompatible with (T={T}, dim={dim})"
            )
        n_streams = h_proj_bf16.shape[1]
        if n is not None and n_streams != n:
            raise ValueError(f"h_proj_bf16 n={n_streams} != expected n={n}")
        h_stride_t = h_proj_bf16.stride(0)
        h_stride_s = h_proj_bf16.stride(1)
    elif h_proj_bf16.dim() == 2:
        if n is not None:
            n_streams = int(n)
            if h_proj_bf16.shape == (T * n_streams, dim):
                h_stride_t = n_streams * h_proj_bf16.stride(0)
                h_stride_s = h_proj_bf16.stride(0)
            elif h_proj_bf16.shape == (T, n_streams * dim):
                h_stride_t = h_proj_bf16.stride(0)
                h_stride_s = dim
            else:
                raise ValueError(
                    f"h_proj_bf16 shape {tuple(h_proj_bf16.shape)} != {(T * n_streams, dim)} or {(T, n_streams * dim)}"
                )
        elif h_proj_bf16.shape[1] == dim:
            if T > 0:
                if h_proj_bf16.shape[0] % T != 0:
                    raise ValueError(
                        f"h_proj_bf16 rows {h_proj_bf16.shape[0]} not divisible by T={T}"
                    )
                n_streams = h_proj_bf16.shape[0] // T
            else:
                n_streams = 4
            h_stride_t = n_streams * h_proj_bf16.stride(0)
            h_stride_s = h_proj_bf16.stride(0)
        else:
            if h_proj_bf16.shape[0] != T or h_proj_bf16.shape[1] % dim != 0:
                raise ValueError(
                    f"h_proj_bf16 shape {tuple(h_proj_bf16.shape)} incompatible with (T={T}, dim={dim})"
                )
            n_streams = h_proj_bf16.shape[1] // dim
            h_stride_t = h_proj_bf16.stride(0)
            h_stride_s = dim
    else:
        raise ValueError(
            f"Expected 2D or 3D h_proj_bf16, got shape {tuple(h_proj_bf16.shape)}"
        )

    width = n_streams * dim
    if out is None:
        out = torch.empty(
            (T, width), dtype=e_proj_bf16.dtype, device=e_proj_bf16.device
        )
    else:
        if (
            out.shape != (T, width)
            or out.dtype != e_proj_bf16.dtype
            or out.stride(-1) != 1
        ):
            raise ValueError(
                f"out ({tuple(out.shape)}, {out.dtype}) must match ({(T, width)}, {e_proj_bf16.dtype})"
            )

    if T == 0:
        return out

    block_c = 256 if dim >= 256 else max(16, triton.next_power_of_2(dim))
    grid = (T, triton.cdiv(dim, block_c))
    _ernie_mtp_broadcast_add_kernel[grid](
        e_proj_bf16,
        h_proj_bf16,
        out,
        e_proj_bf16.stride(0),
        h_stride_t,
        h_stride_s,
        out.stride(0),
        N=n_streams,
        DIM=dim,
        BLOCK_C=block_c,
        num_warps=2,
    )
    return out


@triton.jit(do_not_specialize=["num_elements"])
def _ernie_cast_f32_to_bf16_kernel(
    src_ptr,
    dst_ptr,
    num_elements,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offs < num_elements
    vals = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.bfloat16)
    tl.store(dst_ptr + offs, vals, mask=mask)


def cast_f32_to_bf16_triton(x: torch.Tensor) -> torch.Tensor:
    """Zero-ATen contiguous cast ``x -> bfloat16`` for MTP ``return_pre_hc=True``."""
    if x.dtype == torch.bfloat16 and x.is_contiguous():
        return x
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty(x_c.shape, dtype=torch.bfloat16, device=x_c.device)
    n = int(x_c.numel())
    if n > 0:
        _ernie_cast_f32_to_bf16_kernel[(triton.cdiv(n, 1024),)](
            x_c, out, n, BLOCK_N=1024, num_warps=4
        )
    return out


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "x_stride_t",
        "aux_stride_t",
        "aux_col_offset",
    ]
)
def _ernie_capture_aux_hidden_n4_kernel(
    x_ptr,
    aux_ptr,
    num_tokens,
    x_stride_t,
    aux_stride_t,
    aux_col_offset,
    DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-launch mean over 4 streams + cast + strided copy into aux_buf."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    if pid_t >= num_tokens:
        return
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < DIM

    x_base = x_ptr + pid_t * tl.cast(x_stride_t, tl.int64)
    x0 = tl.load(x_base + 0 * DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_base + 1 * DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + 2 * DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    x3 = tl.load(x_base + 3 * DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    acc = _fadd_rn(_fadd_rn(_fadd_rn(x0, x1), x2), x3)
    avg = (acc * 0.25).to(aux_ptr.dtype.element_ty)

    aux_base = (
        aux_ptr
        + pid_t * tl.cast(aux_stride_t, tl.int64)
        + tl.cast(aux_col_offset, tl.int64)
    )
    tl.store(aux_base + c_offs, avg, mask=c_mask)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "x_stride_t",
        "aux_stride_t",
        "aux_col_offset",
    ]
)
def _ernie_capture_aux_hidden_generic_kernel(
    x_ptr,
    aux_ptr,
    num_tokens,
    x_stride_t,
    aux_stride_t,
    aux_col_offset,
    N: tl.constexpr,
    INV_N: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-launch mean over N streams + cast + strided copy into aux_buf."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    if pid_t >= num_tokens:
        return
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < DIM

    x_base = x_ptr + pid_t * tl.cast(x_stride_t, tl.int64)
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for i in tl.static_range(N):
        xi = tl.load(x_base + i * DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        acc = _fadd_rn(acc, xi)
    avg = (acc * INV_N).to(aux_ptr.dtype.element_ty)

    aux_base = (
        aux_ptr
        + pid_t * tl.cast(aux_stride_t, tl.int64)
        + tl.cast(aux_col_offset, tl.int64)
    )
    tl.store(aux_base + c_offs, avg, mask=c_mask)


def ernie_capture_aux_hidden(
    h_streams: torch.Tensor,
    aux_buf: torch.Tensor,
    *,
    aux_col_offset: int = 0,
    n: int = 4,
    dim: int = 4096,
) -> torch.Tensor:
    """Fused 1-launch stream-mean + cast + strided write into ``aux_buf[:T, offset:offset+dim]``.

    Replaces the 3-kernel ATen sequence ``view -> mean(dim=1) -> to(dtype) -> copy_``
    with a single zero-allocation, CUDA-Graph-safe Triton launch.
    """
    x_2d, _ = _flatten_streams_2d(h_streams, n, dim)
    T = int(x_2d.shape[0])
    _validate_aux_out(aux_buf, T, dim, int(aux_col_offset), x_2d.device)
    if T == 0:
        return aux_buf

    block_c = 256 if dim >= 256 else max(16, triton.next_power_of_2(dim))
    grid = (T, triton.cdiv(dim, block_c))
    if n == 4:
        _ernie_capture_aux_hidden_n4_kernel[grid](
            x_2d,
            aux_buf,
            T,
            x_2d.stride(0),
            aux_buf.stride(0),
            int(aux_col_offset),
            DIM=dim,
            BLOCK_C=block_c,
            num_warps=2,
        )
    else:
        _ernie_capture_aux_hidden_generic_kernel[grid](
            x_2d,
            aux_buf,
            T,
            x_2d.stride(0),
            aux_buf.stride(0),
            int(aux_col_offset),
            N=n,
            INV_N=1.0 / float(n),
            DIM=dim,
            BLOCK_C=block_c,
            num_warps=2,
        )
    return aux_buf
