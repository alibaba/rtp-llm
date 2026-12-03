"""MI308X activation fusion for the FNUZ per-token, per-channel GEMM path."""

from typing import Optional, Tuple

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout


@gluon.jit
def _ptpc_codes(values, scale, dtype: gl.constexpr):
    inverse = gl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [scale], gl.float32, True, 1
    )
    scaled = values * inverse
    # Match AITER's operand order. A NaN (including 0 * inf for a zero
    # row) selects -240 and converts to FNUZ byte 0xff.
    clamped = gl.inline_asm_elementwise(
        "v_med3_f32 $0, $1, $2, $3",
        "=v,v,v,v",
        [scaled, -240.0, 240.0],
        gl.float32,
        True,
        1,
    )
    return clamped.to(dtype)


@gluon.jit
def _rms_norm_ptpc(
    q, scales, residual_out, x, residual, weight, eps: gl.constexpr, add: gl.constexpr
):
    row = gl.program_id(0)
    layout: gl.constexpr = BlockedLayout([1, 8], [64, 1], [2, 1], [1, 0])
    lane = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(1, layout)))
    element = gl.arange(0, 8, layout=gl.constexpr(SliceLayout(0, layout)))
    col = 8 * lane[:, None] + element[None, :]
    values = gl.load(x + row * 1024 + col).to(gl.float32)
    if add:
        skip = gl.load(residual + row * 1024 + col).to(gl.float32)
        summed = values + skip
        bits = summed.to(gl.bfloat16).to(gl.uint16, bitcast=True)
        # torch's BF16 add emits the canonical quiet NaN (0x7fc0).
        residual_bf16 = (
            gl.where(summed != summed, 0x7FC0, bits)
            .to(gl.uint16)
            .to(gl.bfloat16, bitcast=True)
        )
        gl.store(residual_out + row * 1024 + col, residual_bf16)
        values = residual_bf16.to(gl.float32)
    # The gfx942 AITER arithmetic flushes BF16/FP32 denormal operands.
    values = gl.where(gl.abs(values) < 1.1754943508222875e-38, 0.0, values)

    # AITER accumulates eight consecutive BF16 values per lane, then
    # reduces adjacent groups of 2, 4, ..., 64 lanes followed by two waves.
    squares = gl.full(
        (128,), 0, gl.float32, layout=gl.constexpr(SliceLayout(1, layout))
    )
    for i in gl.static_range(8):
        value = gl.sum(gl.where(element[None, :] == i, values, 0.0), 1)
        squares = gl.fma(value, value, squares)
    for i in gl.static_range(6):
        other = gl.inline_asm_elementwise(
            "ds_bpermute_b32 $0, $1, $2\ns_waitcnt lgkmcnt(0)",
            "=v,v,v",
            [(lane ^ (1 << i)) * 4, squares],
            gl.float32,
            True,
            1,
        )
        squares += other
    total = gl.sum(gl.where((lane & 63) == 0, squares, 0.0), 0)
    gamma = gl.load(weight + col).to(gl.float32)
    gamma = gl.where(gl.abs(gamma) < 1.1754943508222875e-38, 0.0, gamma)
    normalized = (values * gl.rsqrt(total * (1.0 / 1024.0) + eps)) * gamma
    # The gfx942 AITER BF16 RMSNorm output truncates the normalized float.
    normalized = (normalized.to(gl.uint32, bitcast=True) & 0xFFFF0000).to(
        gl.float32, bitcast=True
    )
    normalized = gl.where(gl.abs(normalized) < 1.1754943508222875e-38, 0.0, normalized)
    magnitude = gl.where(normalized != normalized, 0.0, gl.abs(normalized))
    scale = gl.max(gl.max(magnitude, 1), 0) * (1.0 / 240.0)
    scale = gl.where(scale < 1.1754943508222875e-38, 0.0, scale)
    gl.store(q + row * 1024 + col, _ptpc_codes(normalized, scale, q.dtype.element_ty))
    gl.store(scales + row, scale)


def rms_norm_ptpc(
    x: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    residual: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    q = torch.empty_like(x, dtype=torch.float8_e4m3fnuz)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    add = residual is not None
    residual_out = torch.empty_like(x) if add else x
    if rows:
        _rms_norm_ptpc[(rows,)](
            q,
            scales,
            residual_out,
            x,
            residual if add else x,
            weight,
            epsilon,
            add,
            num_warps=2,
        )
    return q, scales, residual_out


@gluon.jit
def _aiter_exp_neg(gate):
    # Range reduction and explicit rounding match the gfx942 pack8 SiLU
    # kernel. A generic exp differs at BF16 output boundaries.
    hi = -1.4426950216293335
    lo = -1.925962855864327e-08
    exponent = gate * hi
    integral = gl.inline_asm_elementwise(
        "v_rndne_f32 $0, $1", "=v,v", [exponent], gl.float32, True, 1
    )
    residue = gl.fma(gate, hi, -exponent)
    residue = gl.fma(gate, lo, residue)
    fraction = gl.fma(gate, hi, -integral) + residue
    mantissa = gl.inline_asm_elementwise(
        "v_exp_f32 $0, $1", "=v,v", [fraction], gl.float32, True, 1
    )
    result = gl.inline_asm_elementwise(
        "v_ldexp_f32 $0, $1, $2",
        "=v,v,v",
        [mantissa, integral.to(gl.int32)],
        gl.float32,
        True,
        1,
    )
    return gl.where(gate > 103.2789306640625, 0.0, result)


@gluon.jit
def _silu_ptpc(q, scales, x):
    row = gl.program_id(0)
    layout: gl.constexpr = BlockedLayout([4], [64], [2], [0])
    lane = gl.arange(0, 512, layout=gl.constexpr(layout))
    intermediate = ()
    maxima = gl.full((512,), 0.0, gl.float32, layout=gl.constexpr(layout))
    for tile in gl.static_range(6):
        col = tile * 512 + lane
        gate = gl.load(x + row * 6144 + col).to(gl.float32)
        up = gl.load(x + row * 6144 + 3072 + col).to(gl.float32)
        sigmoid = gl.inline_asm_elementwise(
            "v_rcp_f32 $0, $1",
            "=v,v",
            [1.0 + _aiter_exp_neg(gate)],
            gl.float32,
            True,
            1,
        )
        value = (gate * sigmoid) * up
        value = (value.to(gl.uint32, bitcast=True) & 0xFFFF0000).to(
            gl.float32, bitcast=True
        )
        value = gl.where(gl.abs(value) < 1.1754943508222875e-38, 0.0, value)
        intermediate += (value,)
        maxima = gl.maximum(maxima, gl.abs(value))
    scale = gl.max(maxima, 0) * (1.0 / 240.0)
    for tile in gl.static_range(6):
        gl.store(
            q + row * 3072 + tile * 512 + lane,
            _ptpc_codes(intermediate[tile], scale, q.dtype.element_ty),
        )
    gl.store(scales + row, scale)


def silu_and_mul_ptpc(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    q = torch.empty((rows, 3072), dtype=torch.float8_e4m3fnuz, device=x.device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows:
        _silu_ptpc[(rows,)](q, scales, x, num_warps=2)
    return q, scales
