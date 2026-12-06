"""Fused DSV4 Q LoRA RMSNorm + FP8 E4M3 UE8M0 group-128 quantization."""

from __future__ import annotations

import torch

from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import fast_launch

try:
    import triton
    import triton.language as tl
except Exception:
    triton = tl = None

_UE8M0_GS, _DEF_CEPS, _FP8_DT = 128, 1.0e-4, torch.float8_e4m3fn
_FMAX, _FMIN = float(torch.finfo(_FP8_DT).max), float(torch.finfo(_FP8_DT).min)


if triton is not None:
    _K_GS = tl.constexpr(_UE8M0_GS)
    _K_FMAX, _K_FMIN = tl.constexpr(_FMAX), tl.constexpr(_FMIN)

    @triton.jit(do_not_specialize=["M", "xs0", "ns0", "qs0", "ss1"])
    def _fused_qnorm_fp8_ue8m0_kernel(
        xp,
        wp,
        np_,
        qp,
        sp,
        M,
        xs0,
        ns0,
        qs0,
        ss1,
        EPS: tl.constexpr,
        CEPS: tl.constexpr,
        D: tl.constexpr,
        TD: tl.constexpr,
        NC: tl.constexpr,
        BM: tl.constexpr,
        EMIT: tl.constexpr,
    ):
        PK: tl.constexpr = TD // (4 * _K_GS)
        AG: tl.constexpr = D // _K_GS
        AP: tl.constexpr = (AG + 3) // 4
        rb = tl.program_id(0).to(tl.int64) * BM
        om, ot = rb + tl.arange(0, BM), tl.arange(0, TD)
        rm = om < M
        xb, nb, qb = (
            xp + om[:, None] * xs0,
            np_ + om[:, None] * ns0,
            qp + om[:, None] * qs0,
        )
        if NC == 1:
            m0 = rm[:, None] & (ot < D)[None, :]
            x0 = tl.load(xb + ot[None, :], mask=m0, other=0.0).to(tl.float32)
            inv = tl.rsqrt(tl.sum(x0 * x0, axis=1) / D + EPS)
        else:
            var = tl.zeros((BM, TD), dtype=tl.float32)
            for cid in range(0, NC):
                c = cid * TD + ot
                m_c = rm[:, None] & (c < D)[None, :]
                xv = tl.load(xb + c[None, :], mask=m_c, other=0.0).to(tl.float32)
                var += xv * xv
            inv = tl.rsqrt(tl.sum(var, axis=1) / D + EPS)
        for cid in range(0, NC):
            c = cid * TD + ot
            cm = c < D
            m = rm[:, None] & cm[None, :]
            xc = (
                x0
                if NC == 1
                else tl.load(xb + c[None, :], mask=m, other=0.0).to(tl.float32)
            )
            wt = tl.load(wp + c, mask=cm, other=0.0).to(tl.float32)[None, :]
            y = (xc * inv[:, None] * wt).to(tl.bfloat16)
            if EMIT:
                tl.store(nb + c[None, :], y, mask=m)
            yg = tl.reshape(y.to(tl.float32), (BM, PK, 4, _K_GS))
            mx = tl.maximum(tl.max(tl.abs(yg), axis=3), CEPS) * (1.0 / _K_FMAX)
            b = mx.to(tl.int32, bitcast=True)
            ex = ((b >> 23) & 0xFF) + ((b & 0x7FFFFF) != 0)
            eb = tl.minimum(tl.maximum(ex, 1), 253)
            sf = ((254 - eb) << 23).to(tl.float32, bitcast=True)[:, :, :, None]
            q = tl.clamp(yg * sf, _K_FMIN, _K_FMAX).to(qp.dtype.element_ty)
            tl.store(qb + c[None, :], tl.reshape(q, (BM, TD)), mask=m)
            pb, ao = cid * PK, tl.arange(0, PK)
            if (NC * TD) != D:
                gi = ((pb + ao)[:, None] * 4 + tl.arange(0, 4)[None, :])[None, :, :]
                eb = tl.where(gi < AG, eb, 0)
            pk = tl.sum(eb << (tl.arange(0, 4)[None, None, :] * 8), axis=2)
            osp = pb + ao
            if BM == 1:
                tl.store(
                    sp + osp.to(tl.int64) * ss1 + rb,
                    tl.reshape(pk, (PK,)),
                    mask=osp < AP,
                )
            else:
                sm = (osp[:, None] < AP) & rm[None, :]
                tl.store(
                    sp + osp[:, None].to(tl.int64) * ss1 + om[None, :],
                    tl.trans(pk),
                    mask=sm,
                )


def _rc(t: torch.Tensor) -> bool:
    if t.dim() != 2:
        return t.is_contiguous()
    return t.stride(-1) == 1 and (t.shape[0] <= 1 or t.stride(0) >= t.shape[1])


def _span(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        return 0, 0
    s = int(t.data_ptr())
    n = (
        ((t.shape[0] - 1) * t.stride(0) + (t.shape[1] - 1) * t.stride(1) + 1)
        if t.dim() == 2
        else t.numel()
    )
    return s, s + int(n) * t.element_size()


def _chk(x: torch.Tensor, w: torch.Tensor, gs: int) -> str | None:
    if triton is None:
        return "rt:triton is unavailable"
    if not (torch.is_tensor(x) and torch.is_tensor(w)):
        return "val:expected tensor inputs"
    if not (x.is_cuda and w.is_cuda and x.device == w.device):
        return "rt:fused_rmsnorm_fp8_ue8m0_quant requires CUDA tensors on one device"
    d = int(x.shape[-1]) if x.dim() >= 1 else 0
    ok = gs == _UE8M0_GS and x.dim() >= 2 and x.dtype == w.dtype == torch.bfloat16
    if (
        not ok
        or not (_rc(x) and w.is_contiguous())
        or d <= 0
        or d % gs != 0
        or tuple(w.shape) != (d,)
    ):
        return f"val:invalid x={tuple(x.shape)} w={tuple(w.shape)} gs={gs}"
    return None


def can_fuse_qnorm_fp8_ue8m0_quant(
    x: torch.Tensor, weight: torch.Tensor, *, group_size: int = _UE8M0_GS
) -> bool:
    """Return True when fused RMSNorm + UE8M0 group quantization supports ``x``."""
    grad_blk = torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)
    if _chk(x, weight, group_size) is not None or grad_blk:
        return False
    w = int(x.shape[-1])
    s0 = int(x.stride(0) if x.dim() == 2 else w) * 2
    ok_d = (x.numel() // w) == 0 or int(x.data_ptr()) % 16 == 0
    return s0 % 16 == 0 and int(weight.data_ptr()) % 16 == 0 and ok_d


def fused_rmsnorm_fp8_ue8m0_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float,
    group_size: int = _UE8M0_GS,
    clamp_eps: float = _DEF_CEPS,
    emit_norm: bool = False,
    out_norm: torch.Tensor | None = None,
    out_q: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    _block_m: int | None = None,
    _chunk_d: int | None = None,
    _num_warps: int | None = None,
) -> tuple[torch.Tensor | None, tuple[torch.Tensor, torch.Tensor]]:
    """Fuse RMSNorm + DeepGEMM UE8M0 group-128 FP8 quantization for ``[..., D]``."""
    if (err := _chk(x, weight, group_size)) is not None:
        raise (RuntimeError if err.startswith("rt:") else ValueError)(err[3:])
    bad_b = _block_m is not None and int(_block_m) <= 0
    bad_w = _num_warps is not None and int(_num_warps) <= 0
    if (out_norm is not None and not emit_norm) or bad_b or bad_w:
        raise ValueError("invalid optional args for fused_rmsnorm_fp8_ue8m0_quant")
    w = int(x.shape[-1])
    fx = x if x.dim() == 2 else x.view(-1, w)
    rows, ap = int(fx.shape[0]), (w // group_size + 3) // 4

    def _out(t, nm, dt):
        if t is None:
            return torch.empty(x.shape, device=x.device, dtype=dt)
        if t.shape != x.shape or t.dtype != dt or t.device != x.device or not _rc(t):
            raise ValueError(f"{nm} must be row-contiguous {dt} {tuple(x.shape)}")
        return t

    out_norm = _out(out_norm, "out_norm", torch.bfloat16) if emit_norm else None
    out_q = _out(out_q, "out_q", _FP8_DT)
    if out_scale is None:
        raw_s = torch.empty(
            (ap, ((rows + 3) // 4) * 4), device=x.device, dtype=torch.int32
        )
        out_scale = raw_s.transpose(-1, -2)[:rows, :]
    else:
        bad_st = rows > 0 and (out_scale.stride(0) != 1 or out_scale.stride(1) % 4 != 0)
        ok_s = tuple(out_scale.shape) == (rows, ap) and out_scale.dtype == torch.int32
        if not ok_s or out_scale.device != x.device or bad_st:
            m = f"out_scale must be column-major int32 {(rows, ap)} with stride(1)%4==0"
            raise ValueError(m)
    if rows == 0:
        return out_norm, (out_q, out_scale)
    ov = lambda a, b: a[0] != a[1] and b[0] != b[1] and a[0] < b[1] and b[0] < a[1]
    xs, ws, qs, ss = _span(x), _span(weight), _span(out_q), _span(out_scale)
    if any(ov(a, b) for a, b in ((qs, xs), (qs, ws), (ss, xs), (ss, ws), (qs, ss))):
        raise ValueError("out_q/out_scale must not overlap x, weight, or each other")
    if out_norm is not None:
        ns = _span(out_norm)
        if any(ov(ns, b) for b in (ws, qs, ss)):
            raise ValueError("out_norm must not overlap weight, out_q, or out_scale")
        rs_n = out_norm.stride(0) if out_norm.dim() == 2 else w
        rs_x = x.stride(0) if x.dim() == 2 else w
        if ov(ns, xs) and not (
            out_norm.data_ptr() == x.data_ptr() and (rows <= 1 or rs_n == rs_x)
        ):
            raise ValueError("out_norm overlapping x must be an exact in-place alias")
    fq = out_q if out_q.dim() == 2 else out_q.view(rows, w)
    fn = (
        (out_norm if out_norm.dim() == 2 else out_norm.view(rows, w))
        if emit_norm
        else fq
    )
    lim = 8192 if rows <= 768 else (4096 if rows <= 1536 else 2048)
    if _chunk_d is None and w <= lim:
        td, nc = max(4 * group_size, triton.next_power_of_2(w)), 1
        warps = (
            (8 if td >= 4096 else (4 if td >= 1024 else 2))
            if rows <= 64
            else (1 if td <= 1024 else (2 if td <= 4096 else (4 if rows <= 384 else 2)))
        )
    else:
        td = 1024 if _chunk_d is None else int(_chunk_d)
        if td <= 0 or td % (4 * group_size) != 0:
            raise ValueError(
                f"chunk_d must be a positive multiple of {4 * group_size}, got {td}"
            )
        nc = (w + td - 1) // td
        warps = 4 if rows <= 64 else (1 if td <= 1024 else 2)
    bm, ns0 = _block_m or 1, int(fn.stride(0)) if emit_norm else 0
    fast_launch(
        _fused_qnorm_fp8_ue8m0_kernel,
        (triton.cdiv(rows, bm),),
        fx,
        weight,
        fn,
        fq,
        out_scale,
        rows,
        int(fx.stride(0)),
        ns0,
        int(fq.stride(0)),
        int(out_scale.stride(1)),
        EPS=float(eps),
        CEPS=float(clamp_eps),
        D=w,
        TD=td,
        NC=nc,
        BM=bm,
        EMIT=emit_norm,
        num_warps=_num_warps or warps,
        num_stages=2,
    )
    return out_norm, (out_q, out_scale)


__all__ = ["can_fuse_qnorm_fp8_ue8m0_quant", "fused_rmsnorm_fp8_ue8m0_quant"]
