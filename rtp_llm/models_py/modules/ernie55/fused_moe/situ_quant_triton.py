"""Triton fused ERNIE-5.5 SiTU-GLU + routing-prob scale + 1x128 UE8M0 FP8 quant.

Implements exact ERNIE-5.5 SiTU-GLU arithmetic (moe.py:189-198, quant.py:99-112):
    act = (beta * tanh(gf / beta)) * sigmoid(gf)
          * (beta_lin * tanh(uf / beta_lin) if beta_lin is not None else uf)
with ``gate = gate_up[..., :N]`` and ``up = gate_up[..., N:2*N]`` (matching stacked
``[w1; w3]``).

For routed experts, ERNIE multiplies by per-row FP32 routing probability ``p``
before ``w2``. Performing ``act * p`` and dynamic ``1x128`` UE8M0 FP8 quantization
in a single fused Triton kernel absorbs ``p`` directly into the UE8M0 block
exponent and FP8 mantissa with zero extra HBM round-trips and zero specialization
on ``M`` / sequence length.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used

try:
    from rtp_llm.ops.compute_ops import (
        ernie55_situ_glu_prob_fp8_quant_2d as _CPP_SITU_GLU_QUANT_2D,
    )
    from rtp_llm.ops.compute_ops import (
        ernie55_situ_glu_prob_fp8_quant_masked as _CPP_SITU_GLU_QUANT_MASKED,
    )
except Exception:
    _CPP_SITU_GLU_QUANT_2D = None
    _CPP_SITU_GLU_QUANT_MASKED = None

_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0
_GROUP_SIZE = 128


def _ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def _ceil_align(x: int, y: int) -> int:
    return _ceil_div(x, y) * y


def allocate_contiguous_fp8_scale(
    num_rows: int,
    hidden_dim: int,
    device: torch.device,
    group_size: int = _GROUP_SIZE,
    scale_ue8m0: Optional[bool] = None,
) -> torch.Tensor:
    """Allocate 2D TMA-aligned MN-major activation scale for DeepGEMM."""
    assert (
        hidden_dim > 0 and hidden_dim % 16 == 0
    ), f"hidden_dim={hidden_dim} must be positive and 16-byte aligned"
    use_ue8m0 = is_deep_gemm_e8m0_used() if scale_ue8m0 is None else scale_ue8m0
    num_groups = _ceil_div(hidden_dim, group_size)
    if use_ue8m0:
        num_packed = _ceil_div(num_groups, 4)
        if num_rows == 0:
            return torch.empty((0, num_packed), device=device, dtype=torch.int32)
        aligned_m = (num_rows + 3) & ~3
        t = torch.empty(
            (num_packed, aligned_m), device=device, dtype=torch.int32
        ).transpose(0, 1)
        return t if num_rows == aligned_m else t[:num_rows, :]
    if num_rows == 0:
        return torch.empty((0, num_groups), device=device, dtype=torch.float32)
    aligned_m = (num_rows + 3) & ~3
    t = torch.empty(
        (num_groups, aligned_m), device=device, dtype=torch.float32
    ).transpose(0, 1)
    return t if num_rows == aligned_m else t[:num_rows, :]


def allocate_masked_fp8_scale(
    num_experts: int,
    max_tokens: int,
    hidden_dim: int,
    device: torch.device,
    group_size: int = _GROUP_SIZE,
    scale_ue8m0: Optional[bool] = None,
) -> torch.Tensor:
    """Allocate 3D TMA-aligned MN-major activation scale for masked DeepGEMM."""
    assert (
        hidden_dim > 0 and hidden_dim % 16 == 0
    ), f"hidden_dim={hidden_dim} must be positive and 16-byte aligned"
    use_ue8m0 = is_deep_gemm_e8m0_used() if scale_ue8m0 is None else scale_ue8m0
    num_groups = _ceil_div(hidden_dim, group_size)
    aligned_m = _ceil_align(max_tokens, 4)
    if use_ue8m0:
        num_packed = _ceil_div(num_groups, 4)
        storage = torch.empty(
            (num_experts, num_packed, aligned_m), device=device, dtype=torch.int32
        )
        return storage.transpose(1, 2)[:, :max_tokens, :]
    storage = torch.empty(
        (num_experts, num_groups, aligned_m), device=device, dtype=torch.float32
    )
    return storage.transpose(1, 2)[:, :max_tokens, :]


@triton.jit
def _situ_glu_eval(
    gate_f32,
    up_f32,
    beta,
    beta_lin,
    HAS_BETA_LIN: tl.constexpr,
):
    situ_g = (beta * libdevice.tanh(gate_f32 / beta)) * (
        1.0 / (1.0 + libdevice.exp(-gate_f32))
    )
    if HAS_BETA_LIN:
        u_term = beta_lin * libdevice.tanh(up_f32 / beta_lin)
    else:
        u_term = up_f32
    return situ_g * u_term


@triton.jit
def _quant_4x128_row_block(
    vals_4x128,
    gp,
    num_groups,
    eps,
    SCALE_UE8M0: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    amax = tl.max(tl.abs(vals_4x128), axis=1)
    raw_s = tl.maximum(tl.maximum(amax, eps) * (1.0 / 448.0), 1e-30)
    if SCALE_UE8M0:
        s_bits = raw_s.to(tl.int32, bitcast=True)
        s_exp = (s_bits >> 23) & 0xFF
        s_mant = (s_bits & 0x7FFFFF) != 0
        ue8m0_exp = tl.minimum(tl.maximum(s_exp + s_mant.to(tl.int32), 1), 254)
        scale_inv = (ue8m0_exp << 23).to(tl.float32, bitcast=True)
        q = tl.clamp(vals_4x128 / scale_inv[:, None], -448.0, 448.0).to(OUT_DTYPE)
        group_valid = (gp * 4 + tl.arange(0, 4)) < num_groups
        exp_valid = tl.where(group_valid, ue8m0_exp, 0)
        shifts = tl.arange(0, 4) * 8
        packed_scale = tl.sum(exp_valid << shifts, axis=0).to(tl.int32)
        return q, packed_scale, raw_s
    q = tl.clamp(vals_4x128 / raw_s[:, None], -448.0, 448.0).to(OUT_DTYPE)
    return q, 0, raw_s


@triton.jit
def _quant_bx4x128_row_block(
    vals_bx4x128,
    gp,
    num_groups,
    eps,
    SCALE_UE8M0: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    amax = tl.max(tl.abs(vals_bx4x128), axis=2)
    raw_s = tl.maximum(tl.maximum(amax, eps) * (1.0 / 448.0), 1e-30)
    if SCALE_UE8M0:
        s_bits = raw_s.to(tl.int32, bitcast=True)
        s_exp = (s_bits >> 23) & 0xFF
        s_mant = (s_bits & 0x7FFFFF) != 0
        ue8m0_exp = tl.minimum(tl.maximum(s_exp + s_mant.to(tl.int32), 1), 254)
        scale_inv = (ue8m0_exp << 23).to(tl.float32, bitcast=True)
        q = tl.clamp(vals_bx4x128 / scale_inv[:, :, None], -448.0, 448.0).to(OUT_DTYPE)
        group_valid = (gp * 4 + tl.arange(0, 4)) < num_groups
        exp_valid = tl.where(group_valid[None, :], ue8m0_exp, 0)
        shifts = tl.arange(0, 4)[None, :] * 8
        packed_scale = tl.sum(exp_valid << shifts, axis=1).to(tl.int32)
        return q, packed_scale, raw_s
    q = tl.clamp(vals_bx4x128 / raw_s[:, :, None], -448.0, 448.0).to(OUT_DTYPE)
    return q, tl.zeros([BLOCK_M], dtype=tl.int32), raw_s


@triton.jit(do_not_specialize=["num_rows", "stride_scale_k"])
def _situ_glu_prob_fp8_quant_2d_kernel(
    gate_up_ptr,
    probs_ptr,
    valid_m_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    num_rows,
    stride_in_m,
    stride_out_m,
    stride_scale_m,
    stride_scale_k,
    size_n,
    up_offset,
    num_groups,
    beta,
    beta_lin,
    eps,
    HAS_PROB: tl.constexpr,
    HAS_VALID_M: tl.constexpr,
    HAS_BETA_LIN: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    stride_grid_m = tl.num_programs(0).to(tl.int64)
    num_rows_i64 = tl.cast(num_rows, tl.int64)
    if HAS_VALID_M:
        limit_m = tl.minimum(tl.load(valid_m_ptr).to(tl.int64), num_rows_i64)
    else:
        limit_m = num_rows_i64
    if pid_m * BLOCK_M >= limit_m:
        return
    gp = tl.program_id(1)

    offs_512 = gp * 512 + tl.arange(0, 512)
    col_mask = offs_512 < size_n
    g_offs = gp * 4 + tl.arange(0, 4)
    g_valid = g_offs < num_groups

    stride_in_m_i64 = tl.cast(stride_in_m, tl.int64)
    stride_out_m_i64 = tl.cast(stride_out_m, tl.int64)
    stride_scale_m_i64 = tl.cast(stride_scale_m, tl.int64)
    stride_scale_k_i64 = tl.cast(stride_scale_k, tl.int64)

    if HAS_PROB:
        z_raw_val = eps * (1.0 / 448.0)
        if SCALE_UE8M0:
            z_bits = tl.full([4], z_raw_val, dtype=tl.float32).to(
                tl.int32, bitcast=True
            )
            z_s_exp = (z_bits >> 23) & 0xFF
            z_s_mant = (z_bits & 0x7FFFFF) != 0
            z_ue8m0 = tl.minimum(tl.maximum(z_s_exp + z_s_mant.to(tl.int32), 1), 254)
            z_pack = tl.sum(
                tl.where(g_valid, z_ue8m0, 0) << (tl.arange(0, 4) * 8), axis=0
            ).to(tl.int32)

    m_step = stride_grid_m * BLOCK_M
    for m_base in range(pid_m * BLOCK_M, limit_m, m_step):
        offs_m = m_base + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < limit_m
        if HAS_PROB:
            probs = tl.load(probs_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            row_active = mask_m & (probs != 0.0)
            any_active = tl.max(row_active.to(tl.int32), axis=0) != 0
        else:
            probs = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
            row_active = mask_m
            any_active = True

        out_mask = mask_m[:, None] & col_mask[None, :]
        if HAS_PROB and (not any_active):
            zero_q = tl.zeros([BLOCK_M, 512], dtype=out_fp8_ptr.dtype.element_ty)
            tl.store(
                out_fp8_ptr + offs_m[:, None] * stride_out_m_i64 + offs_512[None, :],
                zero_q,
                mask=out_mask,
            )
            if SCALE_UE8M0:
                tl.store(
                    out_scale_ptr
                    + offs_m * stride_scale_m_i64
                    + gp * stride_scale_k_i64,
                    tl.full([BLOCK_M], z_pack, dtype=tl.int32),
                    mask=mask_m,
                )
            else:
                z_raw_s = tl.full([BLOCK_M, 4], eps * (1.0 / 448.0), dtype=tl.float32)
                tl.store(
                    out_scale_ptr
                    + offs_m[:, None] * stride_scale_m_i64
                    + g_offs[None, :] * stride_scale_k_i64,
                    z_raw_s,
                    mask=mask_m[:, None] & g_valid[None, :],
                )
        else:
            load_mask = row_active[:, None] & col_mask[None, :]
            in_ptrs = (
                gate_up_ptr + offs_m[:, None] * stride_in_m_i64 + offs_512[None, :]
            )
            gate = tl.load(
                in_ptrs, mask=load_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            up = tl.load(
                in_ptrs + up_offset,
                mask=load_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            act = _situ_glu_eval(gate, up, beta, beta_lin, HAS_BETA_LIN)
            if HAS_PROB:
                act = act * probs[:, None]
            act = tl.where(load_mask, act, 0.0)
            act_3d = tl.reshape(act, [BLOCK_M, 4, 128])
            q_3d, packed_scale, raw_s = _quant_bx4x128_row_block(
                act_3d,
                gp,
                num_groups,
                eps,
                SCALE_UE8M0=SCALE_UE8M0,
                OUT_DTYPE=out_fp8_ptr.dtype.element_ty,
                BLOCK_M=BLOCK_M,
            )
            q_2d = tl.reshape(q_3d, [BLOCK_M, 512])
            tl.store(
                out_fp8_ptr + offs_m[:, None] * stride_out_m_i64 + offs_512[None, :],
                q_2d,
                mask=out_mask,
            )
            if SCALE_UE8M0:
                tl.store(
                    out_scale_ptr
                    + offs_m * stride_scale_m_i64
                    + gp * stride_scale_k_i64,
                    packed_scale,
                    mask=mask_m,
                )
            else:
                tl.store(
                    out_scale_ptr
                    + offs_m[:, None] * stride_scale_m_i64
                    + g_offs[None, :] * stride_scale_k_i64,
                    raw_s,
                    mask=mask_m[:, None] & g_valid[None, :],
                )


@triton.jit(
    do_not_specialize=[
        "stride_prob_e",
        "stride_prob_m",
        "stride_scale_e",
        "stride_scale_m",
        "stride_scale_k",
    ]
)
def _situ_glu_prob_fp8_quant_masked_kernel(
    gate_up_ptr,
    probs_ptr,
    masked_m_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    stride_in_e,
    stride_in_m,
    stride_prob_e,
    stride_prob_m,
    stride_out_e,
    stride_out_m,
    stride_scale_e,
    stride_scale_m,
    stride_scale_k,
    size_n,
    up_offset,
    num_groups,
    beta,
    beta_lin,
    eps,
    HAS_BETA_LIN: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    worker_m = tl.program_id(1)
    gp = tl.program_id(2)
    num_workers_m = tl.num_programs(1)

    valid_m = tl.load(masked_m_ptr + e)
    if worker_m >= valid_m:
        return

    offs_4 = tl.arange(0, 4)[:, None]
    offs_128 = tl.arange(0, 128)[None, :]
    col_offs = gp * 512 + offs_4 * 128 + offs_128
    col_mask = col_offs < size_n

    in_e_ptr = gate_up_ptr + e * tl.cast(stride_in_e, tl.int64)
    prob_e_ptr = probs_ptr + e * tl.cast(stride_prob_e, tl.int64)
    out_e_ptr = out_fp8_ptr + e * tl.cast(stride_out_e, tl.int64)
    scale_e_ptr = out_scale_ptr + e * tl.cast(stride_scale_e, tl.int64)

    stride_in_m_i64 = tl.cast(stride_in_m, tl.int64)
    stride_prob_m_i64 = tl.cast(stride_prob_m, tl.int64)
    stride_out_m_i64 = tl.cast(stride_out_m, tl.int64)
    stride_scale_m_i64 = tl.cast(stride_scale_m, tl.int64)
    stride_scale_k_i64 = tl.cast(stride_scale_k, tl.int64)
    g_offs = gp * 4 + tl.arange(0, 4)

    for m_idx in range(worker_m, valid_m, num_workers_m):
        m = tl.cast(m_idx, tl.int64)
        prob = tl.load(prob_e_ptr + m * stride_prob_m_i64).to(tl.float32)
        if prob == 0.0:
            zero_q = tl.zeros([4, 128], dtype=out_fp8_ptr.dtype.element_ty)
            tl.store(out_e_ptr + m * stride_out_m_i64 + col_offs, zero_q, mask=col_mask)
            z_raw_val = eps * (1.0 / 448.0)
            if SCALE_UE8M0:
                z_bits = tl.full([4], z_raw_val, dtype=tl.float32).to(
                    tl.int32, bitcast=True
                )
                z_s_exp = (z_bits >> 23) & 0xFF
                z_s_mant = (z_bits & 0x7FFFFF) != 0
                z_ue8m0 = tl.minimum(
                    tl.maximum(z_s_exp + z_s_mant.to(tl.int32), 1), 254
                )
                z_pack = tl.sum(
                    tl.where(g_offs < num_groups, z_ue8m0, 0) << (tl.arange(0, 4) * 8),
                    axis=0,
                ).to(tl.int32)
                tl.store(
                    scale_e_ptr + m * stride_scale_m_i64 + gp * stride_scale_k_i64,
                    z_pack,
                )
            else:
                z_raw_s = tl.full([4], z_raw_val, dtype=tl.float32)
                tl.store(
                    scale_e_ptr + m * stride_scale_m_i64 + g_offs * stride_scale_k_i64,
                    z_raw_s,
                    mask=g_offs < num_groups,
                )
        else:
            row_ptr = in_e_ptr + m * stride_in_m_i64
            gate = tl.load(row_ptr + col_offs, mask=col_mask, other=0.0).to(tl.float32)
            up = tl.load(row_ptr + up_offset + col_offs, mask=col_mask, other=0.0).to(
                tl.float32
            )
            act = _situ_glu_eval(gate, up, beta, beta_lin, HAS_BETA_LIN) * prob
            act = tl.where(col_mask, act, 0.0)

            q, packed_scale, raw_s = _quant_4x128_row_block(
                act,
                gp,
                num_groups,
                eps,
                SCALE_UE8M0=SCALE_UE8M0,
                OUT_DTYPE=out_fp8_ptr.dtype.element_ty,
            )
            tl.store(out_e_ptr + m * stride_out_m_i64 + col_offs, q, mask=col_mask)

            if SCALE_UE8M0:
                tl.store(
                    scale_e_ptr + m * stride_scale_m_i64 + gp * stride_scale_k_i64,
                    packed_scale,
                )
            else:
                tl.store(
                    scale_e_ptr + m * stride_scale_m_i64 + g_offs * stride_scale_k_i64,
                    raw_s,
                    mask=g_offs < num_groups,
                )


@triton.jit(do_not_specialize=["stride_scale_k"])
def _fp8_group_quant_2d_kernel(
    in_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    stride_in_m,
    stride_out_m,
    stride_scale_m,
    stride_scale_k,
    size_k,
    num_groups,
    eps,
    SCALE_UE8M0: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    gp = tl.program_id(1)

    offs_4 = tl.arange(0, 4)[:, None]
    offs_128 = tl.arange(0, 128)[None, :]
    col_offs = gp * 512 + offs_4 * 128 + offs_128
    col_mask = col_offs < size_k

    stride_in_m_i64 = tl.cast(stride_in_m, tl.int64)
    stride_out_m_i64 = tl.cast(stride_out_m, tl.int64)
    stride_scale_m_i64 = tl.cast(stride_scale_m, tl.int64)
    stride_scale_k_i64 = tl.cast(stride_scale_k, tl.int64)

    vals = tl.load(
        in_ptr + m * stride_in_m_i64 + col_offs, mask=col_mask, other=0.0
    ).to(tl.float32)
    q, packed_scale, raw_s = _quant_4x128_row_block(
        vals,
        gp,
        num_groups,
        eps,
        SCALE_UE8M0=SCALE_UE8M0,
        OUT_DTYPE=out_fp8_ptr.dtype.element_ty,
    )
    tl.store(out_fp8_ptr + m * stride_out_m_i64 + col_offs, q, mask=col_mask)
    if SCALE_UE8M0:
        tl.store(
            out_scale_ptr + m * stride_scale_m_i64 + gp * stride_scale_k_i64,
            packed_scale,
        )
    else:
        g_offs = gp * 4 + tl.arange(0, 4)
        tl.store(
            out_scale_ptr + m * stride_scale_m_i64 + g_offs * stride_scale_k_i64,
            raw_s,
            mask=g_offs < num_groups,
        )


@triton.jit(do_not_specialize=["stride_scale_k"])
def _rmsnorm_fp8_quant_2d_kernel(
    x_ptr,
    weight_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    stride_x_m,
    stride_out_m,
    stride_scale_m,
    stride_scale_k,
    size_d,
    num_groups,
    num_packed,
    norm_eps,
    quant_eps,
    HAS_WEIGHT: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
    NUM_PACKED_PAD: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    gp_offs = tl.arange(0, NUM_PACKED_PAD)[:, None, None]
    g4_offs = tl.arange(0, 4)[None, :, None]
    d128_offs = tl.arange(0, 128)[None, None, :]
    col_offs = gp_offs * 512 + g4_offs * 128 + d128_offs
    col_mask = col_offs < size_d

    xf = tl.load(
        x_ptr + m * tl.cast(stride_x_m, tl.int64) + col_offs, mask=col_mask, other=0.0
    ).to(tl.float32)

    if HAS_WEIGHT:
        sum_sq = tl.sum(tl.sum(tl.sum(xf * xf, axis=2), axis=1), axis=0)
        rstd = tl.rsqrt(sum_sq / tl.cast(size_d, tl.float32) + norm_eps)
        wf = tl.load(weight_ptr + col_offs, mask=col_mask, other=0.0).to(tl.float32)
        # Match ErnieRMSNorm single rounding to weight dtype (bf16) before quant.
        vals = (xf * rstd * wf).to(tl.bfloat16).to(tl.float32)
        vals = tl.where(col_mask, vals, 0.0)
    else:
        vals = xf

    amax = tl.max(tl.abs(vals), axis=2)
    raw_s = tl.maximum(tl.maximum(amax, quant_eps) * (1.0 / 448.0), 1e-30)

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


def _resolve_situ_layout(
    two_n: int,
    up_col_offset: int,
    size_n: Optional[int],
    out_tensor: Optional[torch.Tensor],
    *,
    require_16b_align: bool = True,
) -> Tuple[int, int]:
    if size_n is not None:
        resolved_n = int(size_n)
    elif out_tensor is not None:
        resolved_n = int(out_tensor.shape[-1])
    elif up_col_offset > 0:
        resolved_n = two_n - int(up_col_offset)
    else:
        assert two_n % 2 == 0, f"2*N={two_n} must be even when size_n is omitted"
        resolved_n = two_n // 2
    up_eff = int(up_col_offset) if up_col_offset > 0 else resolved_n
    if require_16b_align:
        assert (
            resolved_n > 0 and resolved_n % 16 == 0
        ), f"size_n={resolved_n} must be positive and 16-byte aligned"
    else:
        assert resolved_n > 0, f"size_n={resolved_n} must be positive"
    assert (
        up_eff >= resolved_n and up_eff + resolved_n <= two_n
    ), f"Invalid gate_up layout: two_n={two_n}, size_n={resolved_n}, up_col_offset={up_eff}"
    return resolved_n, up_eff


def _launch_situ_quant_2d(
    gate_up_bf16: torch.Tensor,
    row_probs_f32: Optional[torch.Tensor],
    beta: float,
    beta_lin: Optional[float],
    eps: float,
    out_fp8: Optional[torch.Tensor],
    out_scale: Optional[torch.Tensor],
    scale_ue8m0: Optional[bool],
    valid_m: Optional[torch.Tensor] = None,
    up_col_offset: int = 0,
    size_n: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert gate_up_bf16.dim() == 2, f"expected 2D gate_up, got {gate_up_bf16.shape}"
    assert gate_up_bf16.stride(-1) == 1, "gate_up inner dim must be contiguous"
    num_rows, two_n = gate_up_bf16.shape
    resolved_n, up_eff = _resolve_situ_layout(two_n, up_col_offset, size_n, out_fp8)
    num_groups = _ceil_div(resolved_n, _GROUP_SIZE)
    num_packed = _ceil_div(num_groups, 4)
    use_ue8m0 = is_deep_gemm_e8m0_used() if scale_ue8m0 is None else scale_ue8m0

    if out_fp8 is None:
        out_fp8 = torch.empty(
            (num_rows, resolved_n), device=gate_up_bf16.device, dtype=_FP8_DTYPE
        )
    else:
        assert out_fp8.shape == (num_rows, resolved_n) and out_fp8.stride(-1) == 1

    if out_scale is None:
        out_scale = allocate_contiguous_fp8_scale(
            num_rows,
            resolved_n,
            gate_up_bf16.device,
            _GROUP_SIZE,
            scale_ue8m0=use_ue8m0,
        )

    if num_rows == 0:
        return out_fp8, out_scale

    has_prob = row_probs_f32 is not None
    if has_prob:
        assert row_probs_f32 is not None
        assert row_probs_f32.shape == (num_rows,) and row_probs_f32.is_contiguous()
        probs_arg = row_probs_f32
    else:
        probs_arg = gate_up_bf16

    if (
        _CPP_SITU_GLU_QUANT_2D is not None
        and use_ue8m0
        and _CPP_SITU_GLU_QUANT_2D(
            gate_up_bf16,
            row_probs_f32,
            valid_m,
            out_fp8,
            out_scale,
            float(beta),
            float(beta_lin) if beta_lin is not None else None,
            float(eps),
            True,
            up_eff,
            resolved_n,
            False,
        )
    ):
        return out_fp8, out_scale

    has_valid_m = valid_m is not None
    valid_m_arg = valid_m if has_valid_m else gate_up_bf16

    has_beta_lin = beta_lin is not None
    beta_lin_val = float(beta_lin) if has_beta_lin else 1.0

    # Unified BLOCK_M=1 (num_warps=4, num_stages=2) avoids M-dependent Triton
    # specializations while keeping decode/verify batches (M <= 64) well distributed
    # across SM103's 148 SMs (2.88-2.94 us vs 4.71-4.89 us with BLOCK_M=8).
    block_m, num_warps, num_stages = 1, 4, 2
    grid = (min(triton.cdiv(num_rows, block_m), 4096), num_packed)
    _situ_glu_prob_fp8_quant_2d_kernel[grid](
        gate_up_bf16,
        probs_arg,
        valid_m_arg,
        out_fp8,
        out_scale,
        num_rows,
        gate_up_bf16.stride(0),
        out_fp8.stride(0),
        out_scale.stride(0),
        out_scale.stride(1),
        resolved_n,
        up_eff,
        num_groups,
        float(beta),
        beta_lin_val,
        float(eps),
        HAS_PROB=has_prob,
        HAS_VALID_M=has_valid_m,
        HAS_BETA_LIN=has_beta_lin,
        SCALE_UE8M0=use_ue8m0,
        BLOCK_M=block_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out_fp8, out_scale


def fused_situ_glu_prob_fp8_quant_contiguous(
    gate_up_bf16: torch.Tensor,
    row_probs_f32: torch.Tensor,
    beta: float = 4.0,
    beta_lin: Optional[float] = 25.0,
    eps: float = 1e-10,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    scale_ue8m0: Optional[bool] = None,
    valid_m: Optional[torch.Tensor] = None,
    up_col_offset: int = 0,
    size_n: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SiTU-GLU * p + 1x128 FP8 quant for ``[M_padded, 2*N]``."""
    if row_probs_f32.dtype != torch.float32:
        row_probs_f32 = row_probs_f32.to(torch.float32)
    if not row_probs_f32.is_contiguous():
        row_probs_f32 = row_probs_f32.contiguous()
    return _launch_situ_quant_2d(
        gate_up_bf16=gate_up_bf16,
        row_probs_f32=row_probs_f32,
        beta=beta,
        beta_lin=beta_lin,
        eps=eps,
        out_fp8=out_fp8,
        out_scale=out_scale,
        scale_ue8m0=scale_ue8m0,
        valid_m=valid_m,
        up_col_offset=up_col_offset,
        size_n=size_n,
    )


def fused_situ_glu_fp8_quant(
    gate_up_bf16: torch.Tensor,
    beta: float = 4.0,
    beta_lin: Optional[float] = 25.0,
    eps: float = 1e-10,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    scale_ue8m0: Optional[bool] = None,
    up_col_offset: int = 0,
    size_n: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SiTU-GLU (p=1) + 1x128 FP8 quant for shared expert & dense MLP."""
    return _launch_situ_quant_2d(
        gate_up_bf16=gate_up_bf16,
        row_probs_f32=None,
        beta=beta,
        beta_lin=beta_lin,
        eps=eps,
        out_fp8=out_fp8,
        out_scale=out_scale,
        scale_ue8m0=scale_ue8m0,
        up_col_offset=up_col_offset,
        size_n=size_n,
    )


def fused_situ_glu_prob_fp8_quant_masked(
    gate_up_bf16: torch.Tensor,
    probs_masked_f32: torch.Tensor,
    masked_m_i32: torch.Tensor,
    beta: float = 4.0,
    beta_lin: Optional[float] = 25.0,
    eps: float = 1e-10,
    expected_m: Optional[int] = None,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    scale_ue8m0: Optional[bool] = None,
    up_col_offset: int = 0,
    size_n: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CUDA-graph-safe fused SiTU-GLU * p + 1x128 FP8 quant for ``[E, M_max, 2*N]``."""
    assert gate_up_bf16.dim() == 3, f"expected 3D gate_up, got {gate_up_bf16.shape}"
    assert gate_up_bf16.stride(-1) == 1, "gate_up inner dim must be contiguous"
    num_experts, max_m, two_n = gate_up_bf16.shape
    resolved_n, up_eff = _resolve_situ_layout(two_n, up_col_offset, size_n, out_fp8)
    num_groups = _ceil_div(resolved_n, _GROUP_SIZE)
    num_packed = _ceil_div(num_groups, 4)

    assert probs_masked_f32.shape == (num_experts, max_m)
    assert masked_m_i32.shape == (num_experts,) and masked_m_i32.is_contiguous()
    assert masked_m_i32.dtype == torch.int32

    use_ue8m0 = is_deep_gemm_e8m0_used() if scale_ue8m0 is None else scale_ue8m0
    if out_fp8 is None:
        out_fp8 = torch.empty(
            (num_experts, max_m, resolved_n),
            device=gate_up_bf16.device,
            dtype=_FP8_DTYPE,
        )
    else:
        assert out_fp8.shape == (num_experts, max_m, resolved_n)
        assert out_fp8.stride(-1) == 1

    if out_scale is None:
        out_scale = allocate_masked_fp8_scale(
            num_experts, max_m, resolved_n, gate_up_bf16.device, _GROUP_SIZE, use_ue8m0
        )

    if (
        _CPP_SITU_GLU_QUANT_MASKED is not None
        and use_ue8m0
        and _CPP_SITU_GLU_QUANT_MASKED(
            gate_up_bf16,
            probs_masked_f32,
            masked_m_i32,
            out_fp8,
            out_scale,
            float(beta),
            float(beta_lin) if beta_lin is not None else None,
            float(eps),
            True,
            up_eff,
            resolved_n,
            int(expected_m) if expected_m is not None else 0,
            False,
        )
    ):
        return out_fp8, out_scale

    if expected_m is None:
        workers_m = min(max_m, 8 if num_experts >= 64 else 32)
    else:
        workers_m = min(
            max_m, max(1, min(16, triton.next_power_of_2(max(expected_m * 2, 1))))
        )

    has_beta_lin = beta_lin is not None
    beta_lin_val = float(beta_lin) if has_beta_lin else 1.0

    grid = (num_experts, workers_m, num_packed)
    _situ_glu_prob_fp8_quant_masked_kernel[grid](
        gate_up_bf16,
        probs_masked_f32,
        masked_m_i32,
        out_fp8,
        out_scale,
        gate_up_bf16.stride(0),
        gate_up_bf16.stride(1),
        probs_masked_f32.stride(0),
        probs_masked_f32.stride(1),
        out_fp8.stride(0),
        out_fp8.stride(1),
        out_scale.stride(0),
        out_scale.stride(1),
        out_scale.stride(2),
        resolved_n,
        up_eff,
        num_groups,
        float(beta),
        beta_lin_val,
        float(eps),
        HAS_BETA_LIN=has_beta_lin,
        SCALE_UE8M0=use_ue8m0,
        num_warps=4,
    )
    return out_fp8, out_scale


def fp8_group_quant_1x128(
    x: torch.Tensor,
    eps: float = 1e-10,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    scale_ue8m0: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strided-input-capable 1x128 FP8 quantizer (no M specialization, zero copy)."""
    assert x.dim() == 2 and x.stride(-1) == 1
    num_rows, size_k = x.shape
    assert size_k > 0 and size_k % 16 == 0
    num_groups = _ceil_div(size_k, _GROUP_SIZE)
    num_packed = _ceil_div(num_groups, 4)
    use_ue8m0 = is_deep_gemm_e8m0_used() if scale_ue8m0 is None else scale_ue8m0

    if out_fp8 is None:
        out_fp8 = torch.empty((num_rows, size_k), device=x.device, dtype=_FP8_DTYPE)
    if out_scale is None:
        out_scale = allocate_contiguous_fp8_scale(
            num_rows, size_k, x.device, _GROUP_SIZE, scale_ue8m0=use_ue8m0
        )
    if num_rows == 0:
        return out_fp8, out_scale

    grid = (num_rows, num_packed)
    _fp8_group_quant_2d_kernel[grid](
        x,
        out_fp8,
        out_scale,
        x.stride(0),
        out_fp8.stride(0),
        out_scale.stride(0),
        out_scale.stride(1),
        size_k,
        num_groups,
        float(eps),
        SCALE_UE8M0=use_ue8m0,
        num_warps=4,
    )
    return out_fp8, out_scale


def fused_rmsnorm_fp8_quant_1x128(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    norm_eps: float = 1e-6,
    quant_eps: float = 1e-10,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    scale_ue8m0: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused ErnieRMSNorm + 1x128 UE8M0 FP8 quant writing directly into target slices."""
    assert x.dim() == 2 and x.stride(-1) == 1
    num_rows, size_d = x.shape
    assert size_d > 0 and size_d % 16 == 0
    num_groups = _ceil_div(size_d, _GROUP_SIZE)
    num_packed = _ceil_div(num_groups, 4)
    use_ue8m0 = is_deep_gemm_e8m0_used() if scale_ue8m0 is None else scale_ue8m0

    if out_fp8 is None:
        out_fp8 = torch.empty((num_rows, size_d), device=x.device, dtype=_FP8_DTYPE)
    if out_scale is None:
        out_scale = allocate_contiguous_fp8_scale(
            num_rows, size_d, x.device, _GROUP_SIZE, scale_ue8m0=use_ue8m0
        )
    if num_rows == 0:
        return out_fp8, out_scale

    has_weight = weight is not None
    if has_weight:
        assert (
            weight is not None and weight.shape == (size_d,) and weight.is_contiguous()
        )
        weight_arg = weight
    else:
        weight_arg = x

    num_packed_pad = triton.next_power_of_2(max(num_packed, 1))
    num_warps = 8 if size_d >= 4096 else 4
    grid = (num_rows,)
    _rmsnorm_fp8_quant_2d_kernel[grid](
        x,
        weight_arg,
        out_fp8,
        out_scale,
        x.stride(0),
        out_fp8.stride(0),
        out_scale.stride(0),
        out_scale.stride(1),
        size_d,
        num_groups,
        num_packed,
        float(norm_eps),
        float(quant_eps),
        HAS_WEIGHT=has_weight,
        SCALE_UE8M0=use_ue8m0,
        NUM_PACKED_PAD=num_packed_pad,
        num_warps=num_warps,
        num_stages=2,
    )
    return out_fp8, out_scale
