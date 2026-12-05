"""Fused DeepSeek-V4 mHC pre + RMSNorm (+ optional FP8 UE8M0 quant) & copy kernels."""

from __future__ import annotations

import functools
from typing import Any, Optional

import torch

try:
    import triton
    import triton.language as tl
except Exception:
    triton = tl = None

try:
    from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm
except Exception:
    RMSNorm = None  # type: ignore[assignment]

from rtp_llm.models_py.modules.dsv4.hc.base import HCUnitBase
from rtp_llm.models_py.modules.dsv4.hc.tilelang_impl import TileLangHCUnit

try:
    from rtp_llm.models_py.triton_kernels.fast_launch import fast_launch
except ImportError:  # pragma: no cover

    def fast_launch(jit_fn: Any, grid: Any, *args: Any, **kwargs: Any) -> Any:
        return jit_fn[grid](*args, **kwargs)


_MHC_MULT, _MHC_MULT2, _MHC_MULT3, _MHC_POST_MULT = 4, 16, 24, 2.0
_MAX_FUSED_HIDDEN, _UE8M0_GROUP_SIZE, _FUSE_MIN_TOKENS = 8192, 128, 256
_FINFO = torch.finfo(torch.float8_e4m3fn)
_FP8_E4M3_MIN, _FP8_E4M3_MAX = float(_FINFO.min), float(_FINFO.max)


@functools.lru_cache(maxsize=1)
def _get_deepgemm_wrapper():
    from rtp_llm.models_py.kernels.cuda import deepgemm_wrapper

    return deepgemm_wrapper


@functools.cache
def _is_sm100_device_index(idx: int) -> bool:
    return torch.cuda.get_device_capability(idx)[0] == 10


def _is_sm100_device(dev: torch.device) -> bool:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return dev.type == "cuda" and _is_sm100_device_index(idx)


@functools.cache
def _has_tf32_hc_prenorm_gemm() -> bool:
    dg = _get_deepgemm_wrapper()
    if not dg.has_deep_gemm():
        return False
    if dg._tf32_hc_prenorm_gemm_impl is None:
        try:
            dg._lazy_init_deep_gemm(["tf32_hc_prenorm_gemm"])
        except Exception:
            return False
    return dg._tf32_hc_prenorm_gemm_impl is not None


@functools.cache
def _device_sm_count(idx: int) -> int:
    return int(torch.cuda.get_device_properties(idx).multi_processor_count)


def _compute_num_split(bk: int, k: int, grid: int, dev: torch.device) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return max(min(_device_sm_count(idx) // max(grid, 1), ((k + bk - 1) // bk) // 4), 1)


def _make_ue8m0_scale_like(
    m: int, n: int, *, device: torch.device, group_size: int = _UE8M0_GROUP_SIZE
) -> torch.Tensor:
    am, ak = ((m + 3) // 4) * 4, (((n // group_size) + 3) // 4) * 4
    s = torch.empty((ak // 4, am), device=device, dtype=torch.int32)
    return s.transpose(-1, -2)[:m, :]


if triton is not None:

    @triton.jit
    def _tload_f32(ptr, mask, AL: tl.constexpr, EV: tl.constexpr = None):
        if AL:
            return tl.load(ptr, eviction_policy=EV).to(tl.float32)
        else:
            return tl.load(ptr, mask=mask, other=0.0, eviction_policy=EV).to(tl.float32)

    @triton.jit
    def _tstore(ptr, val, mask, AL: tl.constexpr):
        if AL:
            tl.store(ptr, val)
        else:
            tl.store(ptr, val, mask=mask)

    @triton.jit
    def _load_mix_4lanes(rb, cols, p0, p1, p2, p3, HS: tl.constexpr, AL: tl.constexpr):
        m = None if AL else cols < HS
        x0 = _tload_f32(rb + cols, m, AL, "evict_first")
        x1 = _tload_f32(rb + HS + cols, m, AL, "evict_first")
        x2 = _tload_f32(rb + 2 * HS + cols, m, AL, "evict_first")
        x3 = _tload_f32(rb + 3 * HS + cols, m, AL, "evict_first")
        return ((p0 * x0 + p1 * x1) + p2 * x2) + p3 * x3

    @triton.jit
    def _store_ue8m0(
        y,
        q_p,
        os_p,
        cols,
        pid,
        osk,
        pb,
        HS: tl.constexpr,
        CH: tl.constexpr,
        AL: tl.constexpr,
        CE: tl.constexpr,
        FMIN: tl.constexpr,
        FMAX: tl.constexpr,
        GS: tl.constexpr,
        PPC: tl.constexpr,
        AG: tl.constexpr,
        ASP: tl.constexpr,
        HTP: tl.constexpr,
    ):
        yg = tl.reshape(y.to(tl.float32), (PPC, 4, GS))
        r = tl.maximum(tl.max(tl.abs(yg), axis=2), CE) * (1.0 / FMAX)
        rb = r.to(tl.int32, bitcast=True)
        sh = tl.where((rb & 0x7FFFFF) != 0, 1, 0)
        eb = tl.minimum(tl.maximum(((rb >> 23) & 0xFF) + sh, 1), 253)
        sc = ((254 - eb) << 23).to(tl.float32, bitcast=True)[:, :, None]
        q = tl.clamp(yg * sc, FMIN, FMAX).to(q_p.dtype.element_ty)
        _tstore(q_p + cols, tl.reshape(q, (CH,)), cols < HS, AL)
        if HTP:
            gp = (pb + tl.arange(0, PPC))[:, None] * 4 + tl.arange(0, 4)[None, :]
            eb = tl.where(gp < AG, eb, 0)
        osp = pb + tl.arange(0, PPC)
        packed = tl.sum(eb << (tl.arange(0, 4)[None, :] * 8), axis=1)
        tl.store(os_p + osp.to(tl.int64) * osk + pid, packed, mask=osp < ASP)

    @triton.jit(do_not_specialize=["M", "n_splits", "sr", "osk"])
    def _mhc_pre_big_fuse_rmsnorm_kernel(
        gm_p,
        gs_p,
        sc_p,
        bs_p,
        res_p,
        nw_p,
        pm_p,
        cm_p,
        on_p,
        oq_p,
        os_p,
        M,
        n_splits,
        sr,
        osk,
        HS: tl.constexpr,
        CH: tl.constexpr,
        NC: tl.constexpr,
        AL: tl.constexpr,
        MM: tl.constexpr,
        MM3: tl.constexpr,
        MNE: tl.constexpr,
        MPE: tl.constexpr,
        MSE: tl.constexpr,
        MPM: tl.constexpr,
        RE: tl.constexpr,
        QU: tl.constexpr,
        CE: tl.constexpr,
        FMN: tl.constexpr,
        FMX: tl.constexpr,
        GS: tl.constexpr,
        PPC: tl.constexpr,
        AG: tl.constexpr,
        ASP: tl.constexpr,
        HTP: tl.constexpr,
    ):
        pid, M64 = tl.program_id(0).to(tl.int64), M.to(tl.int64)
        if pid >= M64:
            return
        o4 = tl.arange(0, 4)
        o42 = o4[:, None] * 4 + o4[None, :]
        sqr, mpre = 0.0, tl.zeros((4,), dtype=tl.float32)
        mpost = tl.zeros((4,), dtype=tl.float32)
        mcomb = tl.zeros((4, 4), dtype=tl.float32)
        for i_s in range(n_splits):
            si = i_s.to(tl.int64)
            sqr += tl.load(gs_p + si * M64 + pid)
            mb = gm_p + (si * M64 + pid) * MM3
            mpre += tl.load(mb + o4)
            mpost += tl.load(mb + 4 + o4)
            mcomb += tl.load(mb + 8 + o42)
        inv = tl.rsqrt(sqr / (MM * HS) + MNE)
        s0, s1, s2 = tl.load(sc_p), tl.load(sc_p + 1), tl.load(sc_p + 2)
        pmix = tl.sigmoid((mpre * inv) * s0 + tl.load(bs_p + o4)) + MPE
        p0 = tl.sum(tl.where(o4 == 0, pmix, 0.0), axis=0)
        p1 = tl.sum(tl.where(o4 == 1, pmix, 0.0), axis=0)
        p2 = tl.sum(tl.where(o4 == 2, pmix, 0.0), axis=0)
        p3 = tl.sum(tl.where(o4 == 3, pmix, 0.0), axis=0)
        pv = tl.sigmoid((mpost * inv) * s1 + tl.load(bs_p + 4 + o4)) * MPM
        tl.store(pm_p + pid * MM + o4, pv)
        cm = (mcomb * inv) * s2 + tl.load(bs_p + 8 + o42)
        cm = tl.exp(cm - tl.max(cm, axis=1)[:, None])
        cm = cm / tl.sum(cm, axis=1)[:, None] + MSE
        cm = cm / (tl.sum(cm, axis=0)[None, :] + MSE)
        for _ in range(sr - 1):
            cm = cm / (tl.sum(cm, axis=1)[:, None] + MSE)
            cm = cm / (tl.sum(cm, axis=0)[None, :] + MSE)
        tl.store(cm_p + pid * 16 + o42, cm)

        rb, nr_p = res_p + pid * (MM * HS), on_p + pid * HS
        qr_p, oc = oq_p + pid * HS, tl.arange(0, CH)
        if NC == 1:
            cmk = None if AL else oc < HS
            ol = _load_mix_4lanes(rb, oc, p0, p1, p2, p3, HS, AL)
            ol = ol.to(tl.bfloat16).to(tl.float32)
            if not AL:
                ol = tl.where(cmk, ol, 0.0)
            rsq = tl.rsqrt(tl.sum(ol * ol, axis=0) / HS + RE)
            y = (ol * rsq * _tload_f32(nw_p + oc, cmk, AL)).to(tl.bfloat16)
            _tstore(nr_p + oc, y, cmk, AL)
            if QU:
                _store_ue8m0(
                    y,
                    qr_p,
                    os_p,
                    oc,
                    pid,
                    osk,
                    0,
                    HS,
                    CH,
                    AL,
                    CE,
                    FMN,
                    FMX,
                    GS,
                    PPC,
                    AG,
                    ASP,
                    HTP,
                )
        else:
            vv = tl.zeros((CH,), dtype=tl.float32)
            for cid in range(0, NC):
                cols = cid * CH + oc
                cmk = None if AL else cols < HS
                ob = _load_mix_4lanes(rb, cols, p0, p1, p2, p3, HS, AL).to(tl.bfloat16)
                _tstore(nr_p + cols, ob, cmk, AL)
                of = ob.to(tl.float32)
                if not AL:
                    of = tl.where(cmk, of, 0.0)
                vv += of * of
            rrms = tl.rsqrt(tl.sum(vv, axis=0) / HS + RE)
            for cid in range(0, NC):
                cols = cid * CH + oc
                cmk = None if AL else cols < HS
                yf = _tload_f32(nr_p + cols, cmk, AL) * rrms
                yc = (yf * _tload_f32(nw_p + cols, cmk, AL)).to(tl.bfloat16)
                _tstore(nr_p + cols, yc, cmk, AL)
                if QU:
                    _store_ue8m0(
                        yc,
                        qr_p,
                        os_p,
                        cols,
                        pid,
                        osk,
                        cid * PPC,
                        HS,
                        CH,
                        AL,
                        CE,
                        FMN,
                        FMX,
                        GS,
                        PPC,
                        AG,
                        ASP,
                        HTP,
                    )

    @triton.jit(do_not_specialize=["rows", "in_rs", "in_hs", "out_rs", "co"])
    def _mhc_mean_copy_kernel(
        hp, op, rows, dim, in_rs, in_hs, out_rs, co, MM: tl.constexpr, BN: tl.constexpr
    ):
        pm, pn = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        if pm >= rows:
            return
        cols = pn * BN + tl.arange(0, BN)
        mask, ib = cols < dim, hp + pm * in_rs + cols
        acc = tl.zeros((BN,), dtype=tl.float32)
        for lane in tl.static_range(MM):
            acc += tl.load(ib + lane * in_hs, mask=mask, other=0.0).to(tl.float32)
        val = (acc * 0.25).to(hp.dtype.element_ty).to(op.dtype.element_ty)
        tl.store(op + pm * out_rs + co + cols, val, mask=mask)

    @triton.jit(do_not_specialize=["rows", "sr", "dr"])
    def _triton_copy_2d_kernel(sp, dp, rows, dim, sr, dr, BN: tl.constexpr):
        pm, pn = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        if pm >= rows:
            return
        cols = pn * BN + tl.arange(0, BN)
        mask = cols < dim
        val = tl.load(sp + pm * sr + cols, mask=mask, other=0.0)
        tl.store(dp + pm * dr + cols, val, mask=mask)


def _check_unit_and_norm_unpatched(hcu: Any, norm: Any) -> bool:
    from rtp_llm.models_py.modules.dsv4.hc.utils import (
        is_unpatched_rmsnorm,
        is_unpatched_tilelang_unit,
    )

    if RMSNorm is None:
        return False
    if not is_unpatched_tilelang_unit(hcu, "pre", TileLangHCUnit, HCUnitBase):
        return False
    if not bool(hcu.use_fused_hc_pre_norm):
        return False
    return is_unpatched_rmsnorm(norm, check_module=True)


def can_use_fused_mhc_pre_norm(
    x: torch.Tensor,
    hcu: Any,
    norm: Any,
    *,
    quant_ue8m0: bool = False,
    min_tokens: int = _FUSE_MIN_TOKENS,
) -> bool:
    if triton is None or torch.is_grad_enabled() or not torch.is_tensor(x):
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.numel() == 0
        or not x.is_contiguous()
    ):
        return False
    dim_ok = x.dim() == 3 if quant_ue8m0 else x.dim() in (3, 4)
    if not dim_ok or not _check_unit_and_norm_unpatched(hcu, norm):
        return False
    if int(hcu.hc_mult) != _MHC_MULT or int(hcu.hc_sinkhorn_iters) < 1:
        return False
    dim = int(hcu.dim)
    tok_ok = min_tokens <= 0 or x.numel() // (_MHC_MULT * dim) >= min_tokens
    align_ok = (_MHC_MULT * dim) % 256 == 0 and dim <= _MAX_FUSED_HIDDEN
    if (
        int(x.shape[-2]) != _MHC_MULT
        or int(x.shape[-1]) != dim
        or not tok_ok
        or not align_ok
    ):
        return False
    if quant_ue8m0 and dim % _UE8M0_GROUP_SIZE != 0:
        return False
    w = norm.weight.data if norm.weight is not None else None
    if w is None:
        return False
    specs = (
        (hcu.fn, torch.float32, (_MHC_MULT3, _MHC_MULT * dim)),
        (hcu.base, torch.float32, (_MHC_MULT3,)),
        (hcu.scale, torch.float32, (3,)),
        (w, torch.bfloat16, (dim,)),
    )
    for t, dt, shp in specs:
        ok = torch.is_tensor(t) and t.device == x.device and t.dtype == dt
        if not ok or not t.is_contiguous() or tuple(t.shape) != shp:
            return False
    return _is_sm100_device(x.device) and _has_tf32_hc_prenorm_gemm()


def _run_fused_mhc_pre_norm(
    x: torch.Tensor,
    hcu: TileLangHCUnit,
    norm: Any,
    *,
    quant_ue8m0: bool,
    group_size: int = _UE8M0_GROUP_SIZE,
    clamp_eps: float = 1.0e-4,
    out_gemm_mul=None,
    out_gemm_sqrsum=None,
    out_post_mix=None,
    out_comb_mix=None,
    out_norm=None,
    out_q=None,
    out_scale=None,
):
    if triton is None:
        raise RuntimeError("triton is unavailable")
    dg, outer, hs, dev = _get_deepgemm_wrapper(), x.shape[:-2], int(hcu.dim), x.device
    mhs, rf = _MHC_MULT * hs, x.reshape(-1, _MHC_MULT, hs)
    nt = int(rf.shape[0])
    buf = lambda t, shp, dt: (
        t.view(*shp) if t is not None else torch.empty(shp, dtype=dt, device=dev)
    )
    ns = _compute_num_split(64, mhs, (nt + 63) // 64, dev)
    gm = buf(out_gemm_mul, (ns, nt, _MHC_MULT3), torch.float32)
    gs = buf(out_gemm_sqrsum, (ns, nt), torch.float32)
    dg.tf32_hc_prenorm_gemm(rf.view(nt, mhs), hcu.fn, gm, gs, ns)
    pm = buf(out_post_mix, (nt, _MHC_MULT), torch.float32)
    cm = buf(out_comb_mix, (nt, _MHC_MULT2), torch.float32)
    onb = buf(out_norm, (nt, hs), torch.bfloat16)
    base_ch = 4 * group_size if quant_ue8m0 else 256
    ch = max(base_ch, triton.next_power_of_2(hs)) if hs <= 512 else 512
    nc, ppc, ag = (hs + ch - 1) // ch, max(1, ch // (4 * group_size)), hs // group_size
    if nc == 1:
        nw = 8 if ch >= 2048 else (4 if ch >= 1024 else 1)
    else:
        nw = 2 if quant_ue8m0 or ch > 512 else 1
    if quant_ue8m0:
        oqb = buf(out_q, (nt, hs), torch.float8_e4m3fn)
        osb = (
            out_scale
            if out_scale is not None
            else _make_ue8m0_scale_like(nt, hs, device=dev, group_size=group_size)
        )
        osk, asp, fmn, fmx = (
            int(osb.stride(1)),
            (ag + 3) // 4,
            _FP8_E4M3_MIN,
            _FP8_E4M3_MAX,
        )
    else:
        oqb, osb, osk, asp, fmn, fmx = onb, pm, 1, 1, -448.0, 448.0
    ce = float(hcu.hc_eps)
    ptrs = (gm, gs, hcu.scale, hcu.base, rf, norm.weight.data, pm, cm, onb, oqb, osb)
    sargs = (nt, ns, int(hcu.hc_sinkhorn_iters), osk)
    cargs = dict(HS=hs, CH=ch, NC=nc, AL=(hs % ch == 0), MM=_MHC_MULT, MM3=_MHC_MULT3)
    cargs.update(MNE=float(hcu.norm_eps), MPE=ce, MSE=ce, MPM=_MHC_POST_MULT)
    cargs.update(RE=float(norm.variance_epsilon), QU=quant_ue8m0, CE=float(clamp_eps))
    cargs.update(FMN=fmn, FMX=fmx, GS=group_size, PPC=ppc, AG=ag, ASP=asp)
    cargs.update(HTP=(nc * ch) != hs, num_warps=nw, num_stages=1 if nc == 1 else 2)
    fast_launch(_mhc_pre_big_fuse_rmsnorm_kernel, (nt,), *ptrs, *sargs, **cargs)
    ov, pv = onb.view(*outer, hs), pm.view(*outer, _MHC_MULT, 1)
    cv = cm.view(*outer, _MHC_MULT, _MHC_MULT)
    return (ov, pv, cv, (oqb, osb)) if quant_ue8m0 else (ov, pv, cv)


def fused_mhc_pre_norm(
    x: torch.Tensor, hc_unit: TileLangHCUnit, norm: Any, **kwargs: Any
):
    return _run_fused_mhc_pre_norm(x, hc_unit, norm, quant_ue8m0=False, **kwargs)


def fused_mhc_pre_norm_quant(
    x: torch.Tensor, hc_unit: TileLangHCUnit, norm: Any, **kwargs: Any
):
    return _run_fused_mhc_pre_norm(x, hc_unit, norm, quant_ue8m0=True, **kwargs)


def mhc_mean_copy(
    hidden: torch.Tensor,
    buf: torch.Tensor,
    *,
    col_offset: int,
    rows: Optional[int] = None,
    dim: Optional[int] = None,
) -> None:
    dim = int(hidden.shape[-1]) if dim is None else dim
    if rows is None:
        rows = int(hidden.numel() // max(int(hidden.shape[-2]) * dim, 1))
    if rows == 0 or dim == 0:
        return
    tri_ok = (
        triton is not None and hidden.is_cuda and buf.is_cuda and hidden.dim() in (3, 4)
    )
    shp_ok = (
        int(hidden.shape[-2]) == _MHC_MULT
        and int(hidden.shape[-1]) == dim
        and hidden.is_contiguous()
    )
    if tri_ok and shp_ok and buf.dim() == 2 and buf.stride(1) == 1:
        bn = 1024
        args = (hidden, buf, rows, dim, _MHC_MULT * dim, dim, buf.stride(0), col_offset)
        grid = (rows, triton.cdiv(dim, bn))
        fast_launch(
            _mhc_mean_copy_kernel, grid, *args, MM=_MHC_MULT, BN=bn, num_warps=4
        )
        return
    buf[:rows, col_offset : col_offset + dim].copy_(
        hidden.mean(dim=-2).reshape(-1, dim)
    )


def copy_2d_buffer(flat: torch.Tensor, buf: torch.Tensor, *, rows: int) -> None:
    if rows == 0:
        return
    dim = int(flat.size(1))
    tri_ok = dim != 0 and triton is not None and flat.is_cuda and buf.is_cuda
    lay_ok = (
        flat.dim() == 2
        and buf.dim() == 2
        and flat.stride(1) == 1
        and buf.stride(1) == 1
        and flat.dtype == buf.dtype
    )
    if tri_ok and lay_ok:
        if flat.data_ptr() == buf.data_ptr() and flat.stride(0) == buf.stride(0):
            return
        bn = 1024
        args = (flat, buf, rows, dim, flat.stride(0), buf.stride(0))
        fast_launch(
            _triton_copy_2d_kernel,
            (rows, triton.cdiv(dim, bn)),
            *args,
            BN=bn,
            num_warps=4,
        )
        return
    buf[:rows].copy_(flat)


__all__ = [
    "can_use_fused_mhc_pre_norm",
    "copy_2d_buffer",
    "fused_mhc_pre_norm",
    "fused_mhc_pre_norm_quant",
    "mhc_mean_copy",
]
