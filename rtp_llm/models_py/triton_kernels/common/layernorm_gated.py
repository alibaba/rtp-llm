# Adapted from https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/ops/triton/layernorm_gated.py
# Copyright (c) 2024, Tri Dao.
# Based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
# For the backward pass, we keep weight_grad and bias_grad in registers and accumulate.
# This backward pass is faster for dimensions up to 8k, but after that it's much slower due to register spilling.
# The models we train have hidden dim up to 8k anyway (e.g. Llama 70B), so this is fine.

from typing import Optional

import torch
import triton
import triton.language as tl
from rtp_llm.models_py.triton_kernels.common.offset import linear_offset_64
from rtp_llm.models_py.utils.arch import is_cuda

if is_cuda():
    try:
        import rtp_llm.ops.compute_ops as _compute_ops
        from rtp_llm.ops.compute_ops import (
            rms_norm_gated_ue8m0_quant as _rms_norm_gated_ue8m0_quant_cuda,
        )
        from rtp_llm.ops.compute_ops import (
            rms_res_norm_ue8m0_quant as _rms_res_norm_ue8m0_quant_cuda,
        )

        _rms_norm_gated_fp8_quant_cuda = getattr(
            _compute_ops, "rms_norm_gated_fp8_quant", None
        )
    except ImportError:
        _rms_norm_gated_ue8m0_quant_cuda = None
        _rms_res_norm_ue8m0_quant_cuda = None
        _rms_norm_gated_fp8_quant_cuda = None
else:
    _rms_norm_gated_ue8m0_quant_cuda = None
    _rms_res_norm_ue8m0_quant_cuda = None
    _rms_norm_gated_fp8_quant_cuda = None


@triton.heuristics({"HAS_RSTD": lambda args: args["Rstd"] is not None})
@triton.heuristics({"HAS_BIAS": lambda args: args["B"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["Z"] is not None})
@triton.jit
def _layer_norm_fwd_1pass_kernel(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Z,  # pointer to the other branch
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride_x_row,  # how much to increase the pointer when moving by 1 row
    stride_y_row,
    stride_z_row,
    M,  # number of rows in X
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    SHARED_WEIGHT: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_RSTD: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    X += linear_offset_64(row, stride_x_row) + group * N
    Y += linear_offset_64(row, stride_y_row) + group * N
    if HAS_Z:
        Z += linear_offset_64(row, stride_z_row) + group * N
    if not IS_RMS_NORM:
        Mean += linear_offset_64(group, M)
    if HAS_RSTD:
        Rstd += linear_offset_64(group, M)
    if not SHARED_WEIGHT:
        W += group * N
        if HAS_BIAS:
            B += group * N
    # Compute mean and variance
    cols = tl.arange(0, BLOCK_N)
    x = tl.load(X + cols, mask=cols < N, other=0.0).to(tl.float32)
    if HAS_Z and not NORM_BEFORE_GATE:
        z = tl.load(Z + cols, mask=cols < N).to(tl.float32)
        if ACTIVATION == "sigmoid":
            x *= tl.sigmoid(z)
        else:
            x *= z * tl.sigmoid(z)
    if not IS_RMS_NORM:
        mean = tl.sum(x, axis=0) / N
        tl.store(Mean + row, mean)
        xbar = tl.where(cols < N, x - mean, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
    else:
        xbar = tl.where(cols < N, x, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
    rstd = 1 / tl.sqrt(var + eps)
    if HAS_RSTD:
        tl.store(Rstd + row, rstd)
    # Normalize and apply linear transformation
    mask = cols < N
    w = tl.load(W + cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B + cols, mask=mask).to(tl.float32)
    x_hat = (x - mean) * rstd if not IS_RMS_NORM else x * rstd
    y = x_hat * w + b if HAS_BIAS else x_hat * w
    if HAS_Z and NORM_BEFORE_GATE:
        z = tl.load(Z + cols, mask=mask).to(tl.float32)
        if ACTIVATION == "sigmoid":
            y *= tl.sigmoid(z)
        else:
            y *= z * tl.sigmoid(z)
    # Write output
    tl.store(Y + cols, y, mask=mask)


@triton.jit
def _rms_norm_gated_ue8m0_quant_kernel(
    X,
    Z,
    W,
    Y_fp8,
    Scales_u8,
    Scales_i32,
    stride_x_row,
    stride_z_row,
    stride_y_row,
    stride_s_b4,
    stride_s_i32,
    eps,
    BLOCK_N: tl.constexpr,
    GROUPS_PER_CTA: tl.constexpr,
    HAS_NORM: tl.constexpr,
    SHARED_WEIGHT: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g_tile = tl.program_id(1).to(tl.int64)
    groups = g_tile * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    offsets = groups[:, None] * BLOCK_N + cols[None, :]
    x = tl.load(X + linear_offset_64(row, stride_x_row) + offsets).to(tl.float32)
    z = tl.load(Z + linear_offset_64(row, stride_z_row) + offsets).to(tl.float32)
    if HAS_NORM:
        var = tl.sum(x * x, axis=1) / BLOCK_N
        rstd = 1.0 / tl.sqrt(var + eps)
        if SHARED_WEIGHT:
            w = tl.load(W + cols).to(tl.float32)[None, :]
        else:
            w = tl.load(W + offsets).to(tl.float32)
        y = x * rstd[:, None] * w
        if ACTIVATION == "sigmoid":
            y = y * tl.sigmoid(z)
        else:
            y = y * (z * tl.sigmoid(z))
    else:
        if ACTIVATION == "sigmoid":
            y = x * tl.sigmoid(z).to(tl.bfloat16).to(tl.float32)
        else:
            y = x * (z * tl.sigmoid(z)).to(tl.bfloat16).to(tl.float32)
    y = y.to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-4)
    sf_bits = tl.cast(amax / 448.0, tl.uint32, bitcast=True)
    exp_u8 = ((sf_bits + 0x007FFFFF) >> 23) & 0xFF
    inv_scale = tl.cast((254 - exp_u8) << 23, tl.float32, bitcast=True)
    y_fp8 = tl.clamp(y * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Y_fp8 + linear_offset_64(row, stride_y_row) + offsets, y_fp8)
    if GROUPS_PER_CTA == 4:
        # Pack 4 consecutive group exponents along K into one aligned int32 word
        # so scales_u8 writes avoid sub-word byte RMW traffic.
        shifts = tl.arange(0, 4).to(tl.int64) * 8
        packed_u32 = tl.sum(exp_u8.to(tl.int64) << shifts, axis=0).to(tl.uint32)
        packed_i32 = tl.cast(packed_u32, tl.int32, bitcast=True)
        tl.store(
            Scales_i32 + linear_offset_64(g_tile, stride_s_i32) + row,
            packed_i32,
        )
    else:
        exp_scalar = tl.sum(exp_u8, axis=0).to(tl.uint8)
        tl.store(
            Scales_u8
            + linear_offset_64(g_tile // 4, stride_s_b4)
            + row * 4
            + (g_tile % 4),
            exp_scalar,
        )


@triton.jit
def _rms_res_norm_ue8m0_quant_kernel(
    H,
    R,
    W,
    Y_fp8,
    Scales_u8,
    Scales_i32,
    Y_bf16,
    stride_h_row,
    stride_r_row,
    stride_y_row,
    stride_s_b4,
    stride_s_i32,
    stride_yb_row,
    eps,
    N: tl.constexpr,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    G_PAD: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    STORE_BF16: tl.constexpr,
    PACK_SCALES_I32: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.arange(0, G_PAD)
    c = tl.arange(0, GROUP_SIZE)
    mask_g = g < N_GROUPS
    mask = mask_g[:, None]
    off = g[:, None] * GROUP_SIZE + c[None, :]

    h = tl.load(H + linear_offset_64(row, stride_h_row) + off, mask=mask, other=0.0).to(
        tl.float32
    )
    if HAS_RESIDUAL:
        # Fused residual add: res = h + r, then write the updated residual in-place.
        r = tl.load(
            R + linear_offset_64(row, stride_r_row) + off, mask=mask, other=0.0
        ).to(tl.float32)
        res = h + r
    else:
        # No residual: R is a freshly allocated output buffer, so just pass h through.
        res = h
    res_bf16 = res.to(tl.bfloat16)
    tl.store(R + linear_offset_64(row, stride_r_row) + off, res_bf16, mask=mask)

    var = tl.sum(res * res) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + off, mask=mask, other=0.0).to(tl.float32)
    y_bf16 = (res * rstd * w).to(tl.bfloat16)
    yf = y_bf16.to(tl.float32)
    if STORE_BF16:
        tl.store(Y_bf16 + linear_offset_64(row, stride_yb_row) + off, y_bf16, mask=mask)

    amax = tl.maximum(tl.max(tl.abs(yf), axis=1), 1e-4)
    sf_bits = tl.cast(amax / 448.0, tl.uint32, bitcast=True)
    exp_u8 = ((sf_bits + 0x007FFFFF) >> 23) & 0xFF
    inv_scale = tl.cast((254 - exp_u8) << 23, tl.float32, bitcast=True)
    y_fp8 = tl.clamp(yf * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Y_fp8 + linear_offset_64(row, stride_y_row) + off, y_fp8, mask=mask)
    if PACK_SCALES_I32:
        exp_masked = tl.where(mask_g, exp_u8, 0)
        exp_4 = tl.reshape(exp_masked, [G_PAD // 4, 4])
        shifts = (tl.arange(0, 4).to(tl.int64) * 8)[None, :]
        packed_u32 = tl.sum(exp_4.to(tl.int64) << shifts, axis=1).to(tl.uint32)
        packed_i32 = tl.cast(packed_u32, tl.int32, bitcast=True)
        g4 = tl.arange(0, G_PAD // 4).to(tl.int64)
        tl.store(
            Scales_i32 + linear_offset_64(g4, stride_s_i32) + row,
            packed_i32,
            mask=g4 < (N_GROUPS // 4),
        )
    else:
        tl.store(
            Scales_u8 + linear_offset_64(g // 4, stride_s_b4) + row * 4 + (g % 4),
            exp_u8.to(tl.uint8),
            mask=mask_g,
        )


def layer_norm_fwd(
    x,
    weight,
    bias,
    eps,
    z=None,
    out=None,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation="silu",
    return_rstd=True,
):
    M, N = x.shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size
    assert x.stride(-1) == 1
    if z is not None:
        assert z.stride(-1) == 1
        assert z.shape == (M, N)
    shared_weight = weight.shape == (group_size,)
    assert shared_weight or weight.shape == (N,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == weight.shape
    # allocate output
    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty_like(x)
    assert out.stride(-1) == 1
    mean = (
        torch.empty((ngroups * M,), dtype=torch.float32, device=x.device)
        if not is_rms_norm
        else None
    )
    rstd = (
        torch.empty((ngroups * M,), dtype=torch.float32, device=x.device)
        if return_rstd
        else None
    )
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
    if group_size > BLOCK_N:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    # heuristics for number of warps
    num_warps = min(max(BLOCK_N // 256, 1), 8)
    grid = (M, ngroups)
    with torch.cuda.device(x.device.index):
        _layer_norm_fwd_1pass_kernel[grid](
            x,
            out,
            weight,
            bias,
            z,
            mean,
            rstd,
            x.stride(0),
            out.stride(0),
            z.stride(0) if z is not None else 0,
            M,
            group_size,
            eps,
            BLOCK_N=BLOCK_N,
            SHARED_WEIGHT=shared_weight,
            NORM_BEFORE_GATE=norm_before_gate,
            IS_RMS_NORM=is_rms_norm,
            ACTIVATION=activation,
            num_warps=num_warps,
        )
    return out, mean, rstd


def _resolve_gate_quant_project_mode(
    x: torch.Tensor,
    gate: torch.Tensor,
    proj,
    group_size: int = 128,
    weight: Optional[torch.Tensor] = None,
    has_norm: bool = False,
    shared_weight: bool = True,
    activation: str = "sigmoid",
) -> Optional[bool]:
    """Return True for UE8M0 fusion, False for SM90 FP32 fusion, or None."""
    if (
        not x.is_cuda
        or x.ndim != 2
        or gate.shape != x.shape
        or x.shape[0] <= 0
        or group_size != 128
        or x.shape[1] % group_size != 0
        or x.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or x.stride(-1) != 1
        or gate.stride(-1) != 1
        or activation not in ("silu", "sigmoid")
    ):
        return None
    supports_ue8m0 = getattr(proj, "supports_forward_quantized_ue8m0", None)
    if callable(supports_ue8m0):
        if supports_ue8m0(x.shape[0], x.shape[1]):
            return True
    elif (
        getattr(proj, "scale_ue8m0", False)
        and hasattr(proj, "forward_quantized")
        and getattr(proj, "K", None) == x.shape[1]
    ):
        return True

    if _rms_norm_gated_fp8_quant_cuda is not None:
        supports_fp32 = getattr(proj, "supports_forward_quantized_fp32", None)
        if (
            callable(supports_fp32)
            and supports_fp32(x.shape[0], x.shape[1])
            and _can_use_cuda_rms_norm_gated_quant(
                x,
                gate,
                weight,
                has_norm,
                shared_weight,
                activation,
                require_cuda_op=_rms_norm_gated_fp8_quant_cuda,
            )
        ):
            return False
    return None


def _can_fuse_ue8m0_project(
    x: torch.Tensor, gate: torch.Tensor, proj, group_size: int = 128
) -> bool:
    return _resolve_gate_quant_project_mode(x, gate, proj, group_size) is True


def _alloc_fp8_ue8m0_buffers(
    m: int, n: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    group_size = 128
    ngroups = n // group_size
    aligned_m = (m + 3) // 4 * 4
    aligned_k = (ngroups + 3) // 4 * 4
    y_fp8 = torch.empty((m, n), device=device, dtype=torch.float8_e4m3fn)
    base_i32 = torch.empty(
        (aligned_k // 4, aligned_m), device=device, dtype=torch.int32
    )
    scales_u8 = base_i32.view(torch.uint8)
    scales = base_i32.transpose(0, 1)[:m, :]
    return y_fp8, scales, scales_u8, base_i32


def _can_use_cuda_rms_norm_gated_quant(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: Optional[torch.Tensor],
    has_norm: bool,
    shared_weight: bool,
    activation: str,
    require_cuda_op: Optional[object] = _rms_norm_gated_ue8m0_quant_cuda,
) -> bool:
    if (
        require_cuda_op is None
        or not is_cuda()
        or activation not in ("silu", "sigmoid")
        or not x.is_cuda
        or not gate.is_cuda
        or x.device != gate.device
        or x.ndim != 2
        or gate.shape != x.shape
        or x.shape[0] <= 0
        or x.shape[1] <= 0
        or x.shape[1] % 128 != 0
        or x.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or x.stride(1) != 1
        or gate.stride(1) != 1
        or x.stride(0) % 8 != 0
        or gate.stride(0) % 8 != 0
        or x.data_ptr() % 16 != 0
        or gate.data_ptr() % 16 != 0
        or x.requires_grad
        or gate.requires_grad
    ):
        return False
    if has_norm:
        if (
            weight is None
            or not weight.is_cuda
            or weight.device != x.device
            or weight.dtype != torch.bfloat16
            or weight.ndim != 1
            or weight.stride(0) != 1
            or weight.data_ptr() % 16 != 0
            or weight.requires_grad
        ):
            return False
        expected_w = 128 if shared_weight else x.shape[1]
        if weight.shape[0] != expected_w and weight.shape[0] != x.shape[1]:
            return False
    return True


def _can_use_cuda_rms_norm_gated_ue8m0_quant(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: Optional[torch.Tensor],
    has_norm: bool,
    shared_weight: bool,
    activation: str,
) -> bool:
    return _can_use_cuda_rms_norm_gated_quant(
        x,
        gate,
        weight,
        has_norm,
        shared_weight,
        activation,
        require_cuda_op=_rms_norm_gated_ue8m0_quant_cuda,
    )


def rms_norm_gated_fp8_quant(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float = 1e-6,
    has_norm: bool = True,
    shared_weight: bool = False,
    activation: str = "silu",
    scale_ue8m0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if scale_ue8m0:
        return rms_norm_gated_ue8m0_quant(
            x,
            gate,
            weight,
            eps=eps,
            has_norm=has_norm,
            shared_weight=shared_weight,
            activation=activation,
        )
    if not _can_use_cuda_rms_norm_gated_quant(
        x,
        gate,
        weight,
        has_norm,
        shared_weight,
        activation,
        require_cuda_op=_rms_norm_gated_fp8_quant_cuda,
    ):
        raise RuntimeError(
            "rms_norm_gated_fp8_quant requires CUDA op and 16-byte aligned BF16 tensors"
        )
    assert _rms_norm_gated_fp8_quant_cuda is not None
    w_arg = (
        weight[:128]
        if (
            has_norm and shared_weight and weight is not None and weight.shape[0] != 128
        )
        else weight
    )
    return _rms_norm_gated_fp8_quant_cuda(
        x,
        gate,
        w_arg if has_norm else None,
        eps,
        has_norm,
        activation == "sigmoid",
        False,
    )


def rms_norm_gated_ue8m0_quant(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float = 1e-6,
    has_norm: bool = True,
    shared_weight: bool = False,
    activation: str = "silu",
) -> tuple[torch.Tensor, torch.Tensor]:
    if _can_use_cuda_rms_norm_gated_ue8m0_quant(
        x, gate, weight, has_norm, shared_weight, activation
    ):
        w_arg = (
            weight[:128]
            if (
                has_norm
                and shared_weight
                and weight is not None
                and weight.shape[0] != 128
            )
            else weight
        )
        return _rms_norm_gated_ue8m0_quant_cuda(
            x,
            gate,
            w_arg if has_norm else None,
            eps,
            has_norm,
            activation == "sigmoid",
        )

    m, n = x.shape
    group_size = 128
    ngroups = n // group_size
    y_fp8, scales, scales_u8, base_i32 = _alloc_fp8_ue8m0_buffers(m, n, x.device)
    if ngroups % 4 == 0:
        groups_per_cta = 4
        grid_g = ngroups // 4
        num_warps = 4
    else:
        groups_per_cta = 1
        grid_g = ngroups
        num_warps = 1
    w_triton = weight if weight is not None else x
    with torch.cuda.device(x.device.index):
        _rms_norm_gated_ue8m0_quant_kernel[(m, grid_g)](
            x,
            gate,
            w_triton,
            y_fp8,
            scales_u8,
            base_i32,
            x.stride(0),
            gate.stride(0),
            y_fp8.stride(0),
            scales_u8.stride(0),
            base_i32.stride(0),
            eps,
            BLOCK_N=group_size,
            GROUPS_PER_CTA=groups_per_cta,
            HAS_NORM=has_norm,
            SHARED_WEIGHT=shared_weight,
            ACTIVATION=activation,
            num_warps=num_warps,
        )
    return y_fp8, scales


def _launch_gate_quant_project(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: Optional[torch.Tensor],
    proj,
    eps: float,
    has_norm: bool,
    shared_weight: bool,
    activation: str,
    scale_ue8m0: bool,
) -> torch.Tensor:
    y_fp8, scales = rms_norm_gated_fp8_quant(
        x,
        gate,
        weight if has_norm else None,
        eps=eps,
        has_norm=has_norm,
        shared_weight=shared_weight,
        activation=activation,
        scale_ue8m0=scale_ue8m0,
    )
    return proj.forward_quantized(y_fp8, scales)


def _launch_gate_ue8m0_quant_project(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    proj,
    eps: float,
    has_norm: bool,
    shared_weight: bool,
    activation: str,
) -> torch.Tensor:
    return _launch_gate_quant_project(
        x,
        gate,
        weight,
        proj,
        eps,
        has_norm=has_norm,
        shared_weight=shared_weight,
        activation=activation,
        scale_ue8m0=True,
    )


def _can_use_cuda_rms_res_norm_ue8m0_quant(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
) -> bool:
    if (
        _rms_res_norm_ue8m0_quant_cuda is None
        or not is_cuda()
        or hidden_states.device != weight.device
        or hidden_states.stride(0) % 8 != 0
        or hidden_states.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
        or hidden_states.requires_grad
        or weight.requires_grad
    ):
        return False
    if residual is not None and (
        residual.device != hidden_states.device
        or residual.stride(0) % 8 != 0
        or residual.data_ptr() % 16 != 0
        or residual.requires_grad
    ):
        return False
    return True


def rms_res_norm_ue8m0_quant(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float = 1e-6,
    return_bf16: bool = False,
) -> Optional[tuple[torch.Tensor, ...]]:
    """Fuse residual add, RMSNorm, and UE8M0 group quantization; update residual in-place.

    When ``residual`` is None, no residual add is performed and the (unmodified)
    hidden states are stored into a newly allocated ``residual_out`` buffer, so
    the caller always receives a residual output.

    Returns ``(y_fp8, scales, residual_out)``; when ``return_bf16`` is True, a
    bf16 copy of the normalized output is also produced, giving
    ``(y_fp8, scales, y_bf16, residual_out)``.
    """
    group_size = 128
    if (
        not hidden_states.is_cuda
        or not weight.is_cuda
        or hidden_states.ndim != 2
        or hidden_states.shape[0] <= 0
        or hidden_states.shape[1] % group_size != 0
        or hidden_states.shape[1] > 8192
        or weight.shape != (hidden_states.shape[1],)
        or hidden_states.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or hidden_states.stride(-1) != 1
        or weight.stride(-1) != 1
    ):
        return None
    if residual is not None and (
        not residual.is_cuda
        or residual.shape != hidden_states.shape
        or residual.dtype != torch.bfloat16
        or residual.stride(-1) != 1
    ):
        return None

    if _can_use_cuda_rms_res_norm_ue8m0_quant(hidden_states, residual, weight):
        y_fp8, scales, y_bf16, residual_out = _rms_res_norm_ue8m0_quant_cuda(
            hidden_states, residual, weight, eps, return_bf16
        )
        final_residual = residual if residual is not None else residual_out
        if return_bf16:
            return y_fp8, scales, y_bf16, final_residual
        return y_fp8, scales, final_residual

    if residual is None:
        has_residual = False
        # R serves as a pure output buffer here: the kernel stores the bf16
        # (un-added) hidden states into it without loading from it.
        residual_out = torch.empty_like(hidden_states)
        residual_arg = residual_out
    else:
        has_residual = True
        residual_out = residual
        residual_arg = residual
    m, n = hidden_states.shape
    ngroups = n // group_size
    g_pad = max(1, triton.next_power_of_2(ngroups))
    y_fp8, scales, scales_u8, base_i32 = _alloc_fp8_ue8m0_buffers(
        m, n, hidden_states.device
    )
    elems_per_cta = g_pad * group_size
    target_threads = elems_per_cta // (16 if m <= 256 else 32)
    num_warps = max(2, min(16, target_threads // 32))
    pack_scales_i32 = (ngroups % 4 == 0) and (g_pad >= 4)
    if return_bf16:
        y_bf16 = torch.empty((m, n), device=hidden_states.device, dtype=torch.bfloat16)
        y_bf16_arg = y_bf16
        stride_yb_row = y_bf16.stride(0)
    else:
        y_bf16 = None
        y_bf16_arg = hidden_states
        stride_yb_row = 0
    with torch.cuda.device(hidden_states.device.index):
        _rms_res_norm_ue8m0_quant_kernel[(m,)](
            hidden_states,
            residual_arg,
            weight,
            y_fp8,
            scales_u8,
            base_i32,
            y_bf16_arg,
            hidden_states.stride(0),
            residual_arg.stride(0),
            y_fp8.stride(0),
            scales_u8.stride(0),
            base_i32.stride(0),
            stride_yb_row,
            eps,
            N=n,
            N_GROUPS=ngroups,
            GROUP_SIZE=group_size,
            G_PAD=g_pad,
            HAS_RESIDUAL=has_residual,
            STORE_BF16=return_bf16,
            PACK_SCALES_I32=pack_scales_i32,
            num_warps=num_warps,
        )
    if return_bf16:
        return y_fp8, scales, y_bf16, residual_out
    return y_fp8, scales, residual_out


@triton.jit
def _dual_rms_norm_cat_bf16_kernel(
    E,
    H,
    E_W,
    H_W,
    Out,
    stride_e,
    stride_h,
    stride_out,
    eps,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Grid is (m, 2): program_id(1) selects which input feeds which output half
    # (0: E -> Out[:, :N]; 1: H -> Out[:, N:]), so both rows are RMS-normalized
    # in one launch and their results concatenated along the feature dim.
    row = tl.program_id(0).to(tl.int64)
    half = tl.program_id(1)  # 0: E -> Out[:, :N]; 1: H -> Out[:, N:]
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    if half == 0:
        src, wgt, stride = E, E_W, stride_e
    else:
        src, wgt, stride = H, H_W, stride_h
    x = tl.load(src + linear_offset_64(row, stride) + cols, mask=mask, other=0.0)
    w = tl.load(wgt + cols, mask=mask, other=0.0)
    x_f32 = x.to(tl.float32)
    w_f32 = w.to(tl.float32)
    var = tl.sum(x_f32 * x_f32) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (x_f32 * rstd * w_f32).to(tl.bfloat16)
    tl.store(Out + linear_offset_64(row, stride_out) + half * N + cols, y, mask=mask)


def dual_rms_norm_cat_bf16(
    emb: torch.Tensor,
    hid: torch.Tensor,
    emb_w: torch.Tensor,
    hid_w: torch.Tensor,
    eps: float = 1e-6,
) -> Optional[torch.Tensor]:
    """RMSNorm two same-width bf16 tensors independently, concatenated along dim -1.

    Returns ``out`` of shape ``(m, 2 * n)`` where ``out[:, :n] = rmsnorm(emb)``
    and ``out[:, n:] = rmsnorm(hid)``, or None if the inputs don't qualify.
    """
    if (
        not emb.is_cuda
        or not hid.is_cuda
        or not emb_w.is_cuda
        or not hid_w.is_cuda
        or emb.ndim != 2
        or hid.shape != emb.shape
        or emb_w.shape != (emb.shape[1],)
        or hid_w.shape != (hid.shape[1],)
    ):
        return None
    m, n = emb.shape
    if (
        m <= 0
        or emb.dtype != torch.bfloat16
        or hid.dtype != torch.bfloat16
        or emb_w.dtype != torch.bfloat16
        or hid_w.dtype != torch.bfloat16
        or emb.stride(-1) != 1
        or hid.stride(-1) != 1
        or emb_w.stride(-1) != 1
        or hid_w.stride(-1) != 1
    ):
        return None
    BLOCK_N = triton.next_power_of_2(n)
    if BLOCK_N > 65536 // emb.element_size():
        return None
    out = torch.empty((m, 2 * n), device=emb.device, dtype=torch.bfloat16)
    with torch.cuda.device(emb.device.index):
        _dual_rms_norm_cat_bf16_kernel[(m, 2)](
            emb,
            hid,
            emb_w,
            hid_w,
            out,
            emb.stride(0),
            hid.stride(0),
            out.stride(0),
            eps,
            N=n,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
    return out


class RmsNormGated(torch.nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        group_size: Optional[int] = None,
        eps: float = 1e-6,
        activation: str = "silu",
    ):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.eps = eps
        self.activation = activation
        if group_size is None:
            self.group_size = self.weight.shape[-1]
        else:
            self.group_size = group_size
        if self.bias is not None:
            assert (
                self.bias.shape[-1] == self.weight.shape[-1]
            ), "Bias dimension must be equal to weight dimension, weight_shape: {}, bias_shape: {}".format(
                self.weight.shape, self.bias.shape
            )
        assert (
            self.weight.shape[-1] % self.group_size == 0
        ), "Weight dimension must be divisible by group size, weight_shape: {}, group_size: {}".format(
            self.weight.shape, self.group_size
        )

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        assert (
            self.weight.shape[-1] == self.group_size
            or x.shape[-1] == self.weight.shape[-1]
        ), "Weight must match input or group size, input_shape: {}, weight_shape: {}".format(
            x.shape, self.weight.shape
        )

        return layer_norm_fwd(
            x,
            self.weight,
            self.bias,
            self.eps,
            z=gate,
            out=None,
            group_size=self.group_size,
            norm_before_gate=True,
            is_rms_norm=True,
            activation=self.activation,
            return_rstd=False,
        )[0]

    def forward_project(
        self, x: torch.Tensor, gate: torch.Tensor, proj
    ) -> torch.Tensor:
        assert (
            self.weight.shape[-1] == self.group_size
            or x.shape[-1] == self.weight.shape[-1]
        ), "Weight must match input or group size, input_shape: {}, weight_shape: {}".format(
            x.shape, self.weight.shape
        )
        can_fuse = (
            self.bias is None
            and self.activation in ("silu", "sigmoid")
            and not torch.nn.modules.module._global_forward_pre_hooks
            and not torch.nn.modules.module._global_forward_hooks
            and not self._forward_hooks
            and not self._forward_pre_hooks
            and "forward" not in self.__dict__
            and type(self).forward is _ORIG_RMS_NORM_GATED_FORWARD
            and not getattr(proj, "_forward_hooks", None)
            and not getattr(proj, "_forward_pre_hooks", None)
            and "forward" not in getattr(proj, "__dict__", {})
            and "forward_quantized" not in getattr(proj, "__dict__", {})
        )
        if can_fuse:
            shared_weight = self.weight.shape == (self.group_size,)
            scale_ue8m0 = _resolve_gate_quant_project_mode(
                x,
                gate,
                proj,
                self.group_size,
                weight=self.weight,
                has_norm=True,
                shared_weight=shared_weight,
                activation=self.activation,
            )
            if scale_ue8m0 is not None:
                return _launch_gate_quant_project(
                    x,
                    gate,
                    self.weight,
                    proj,
                    self.eps,
                    has_norm=True,
                    shared_weight=shared_weight,
                    activation=self.activation,
                    scale_ue8m0=scale_ue8m0,
                )
        return proj(self(x, gate))


_ORIG_RMS_NORM_GATED_FORWARD = RmsNormGated.forward


def fused_gate_ue8m0_quant_project(
    x: torch.Tensor, gate: torch.Tensor, proj, activation: str = "sigmoid"
) -> torch.Tensor:
    if activation in ("sigmoid", "silu"):
        scale_ue8m0 = _resolve_gate_quant_project_mode(
            x,
            gate,
            proj,
            128,
            weight=None,
            has_norm=False,
            shared_weight=True,
            activation=activation,
        )
        if scale_ue8m0 is not None:
            return _launch_gate_quant_project(
                x,
                gate,
                None,
                proj,
                1e-6,
                has_norm=False,
                shared_weight=True,
                activation=activation,
                scale_ue8m0=scale_ue8m0,
            )
    if activation == "sigmoid":
        return proj(fused_sigmoid_mul(x, gate))
    return proj(x * torch.nn.functional.silu(gate))


@triton.jit
def _sigmoid_mul_bf16_kernel(
    X,
    Gate,
    Out,
    stride_x_row,
    stride_g_row,
    stride_out_row,
    D,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < D
    xv = tl.load(
        X + linear_offset_64(row, stride_x_row) + cols, mask=mask, other=0.0
    ).to(tl.float32)
    gv = tl.load(
        Gate + linear_offset_64(row, stride_g_row) + cols, mask=mask, other=0.0
    ).to(tl.float32)
    out = (xv * tl.sigmoid(gv)).to(Out.dtype.element_ty)
    tl.store(Out + linear_offset_64(row, stride_out_row) + cols, out, mask=mask)


def fused_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if (
        torch.version.hip is not None
        or not x.is_cuda
        or not gate.is_cuda
        or x.ndim != 2
        or gate.shape != x.shape
        or x.dtype != gate.dtype
        or x.dtype not in (torch.bfloat16, torch.float16)
        or x.stride(-1) != 1
        or gate.stride(-1) != 1
    ):
        return x * torch.sigmoid(gate)

    m, d = x.shape
    out = torch.empty((m, d), device=x.device, dtype=x.dtype)
    if m == 0 or d == 0:
        return out

    BLOCK_D = 1024
    grid = (m, triton.cdiv(d, BLOCK_D))
    with torch.cuda.device(x.device.index):
        _sigmoid_mul_bf16_kernel[grid](
            x,
            gate,
            out,
            x.stride(0),
            gate.stride(0),
            out.stride(0),
            d,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
    return out
