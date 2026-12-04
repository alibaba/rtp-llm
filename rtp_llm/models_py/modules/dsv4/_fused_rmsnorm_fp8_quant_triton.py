"""Fused RMSNorm + DeepGEMM UE8M0 FP8 quantizer (single pass)."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_FP8_E4M3_MAX = tl.constexpr(float(torch.finfo(torch.float8_e4m3fn).max))
_FP8_E4M3_MIN = tl.constexpr(float(torch.finfo(torch.float8_e4m3fn).min))


@triton.jit(do_not_specialize=["M", "xs0", "ns0", "qs0", "ssk"])
def _rmsnorm_fp8_quant_kernel(
    xp,
    wp,
    np_,
    qp,
    sp,
    M,
    xs0,
    ns0,
    qs0,
    ssk,
    EPS: tl.constexpr,
    CEPS: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    GS: tl.constexpr,
    SP: tl.constexpr,
):
    pm = tl.program_id(0).to(tl.int64)
    if pm >= M:
        return
    xr = xp + pm * xs0.to(tl.int64)
    nr = np_ + pm * ns0.to(tl.int64)
    qr = qp + pm * qs0.to(tl.int64)
    c = tl.arange(0, BN)
    xv = tl.load(xr + c, mask=c < N, other=0.0).to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(xv * xv, axis=0) / N + EPS)
    go = tl.arange(0, GS)
    for pid in tl.static_range(SP):
        pk = tl.zeros((), dtype=tl.int32)
        for pi in tl.static_range(4):
            col_base = (pid * 4 + pi) * GS
            if col_base < N:
                cols = col_base + go
                m = cols < N
                y = (
                    tl.load(xr + cols, mask=m, other=0.0).to(tl.float32)
                    * inv
                    * tl.load(wp + cols, mask=m, other=0.0).to(tl.float32)
                ).to(tl.bfloat16)
                tl.store(nr + cols, y, mask=m)
                yf = y.to(tl.float32)
                ex = tl.ceil(
                    tl.log2(
                        tl.maximum(tl.max(tl.abs(yf), axis=0), CEPS) / _FP8_E4M3_MAX
                    )
                )
                tl.store(
                    qr + cols,
                    tl.clamp(yf / tl.math.exp2(ex), _FP8_E4M3_MIN, _FP8_E4M3_MAX).to(
                        qp.dtype.element_ty
                    ),
                    mask=m,
                )
                pk = pk | (tl.clamp(ex + 127.0, 0.0, 255.0).to(tl.int32) << (pi * 8))
        tl.store(sp + pid * ssk.to(tl.int64) + pm, pk)


def rmsnorm_fp8_quant_ue8m0(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float,
    group_size: int = 128,
    clamp_eps: float = 1.0e-4,
    out_norm: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(norm_bf16, fp8, packed_ue8m0_scale)`` for a 2D BF16 input."""
    if not (x.is_cuda and weight.is_cuda):
        raise RuntimeError("rmsnorm_fp8_quant_ue8m0 requires CUDA tensors")
    if (
        x.dim() != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise ValueError(
            f"expected contiguous [M, N] bf16 x and bf16 weight, got {tuple(x.shape)} / {x.dtype}"
        )
    m, n = x.shape
    if weight.shape != (n,) or not weight.is_contiguous() or n % group_size != 0:
        raise ValueError(
            f"invalid weight {tuple(weight.shape)} or N={n} % group_size={group_size} != 0"
        )
    if out_norm is None:
        out_norm = torch.empty_like(x)
    elif (
        out_norm.shape != x.shape
        or out_norm.dtype != torch.bfloat16
        or out_norm.device != x.device
        or not out_norm.is_contiguous()
    ):
        raise ValueError(
            f"out_norm must be contiguous bf16 {tuple(x.shape)} on {x.device}"
        )
    oq = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    os_ = torch.empty(
        (triton.cdiv(n // group_size, 4), triton.cdiv(m, 4) * 4),
        device=x.device,
        dtype=torch.int32,
    ).transpose(-1, -2)[:m, :]
    if m > 0:
        bn = triton.next_power_of_2(n)
        _rmsnorm_fp8_quant_kernel[(m,)](
            x,
            weight,
            out_norm,
            oq,
            os_,
            m,
            x.stride(0),
            out_norm.stride(0),
            oq.stride(0),
            os_.stride(1),
            EPS=eps,
            CEPS=clamp_eps,
            N=n,
            BN=bn,
            GS=group_size,
            SP=(n // group_size + 3) // 4,
            num_warps=8 if bn >= 4096 else 4,
            num_stages=2,
        )
    return out_norm, oq, os_
