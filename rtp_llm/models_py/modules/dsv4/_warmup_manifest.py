"""Manifest collectors, SM100 layout heuristics, and dummy launchers for DSV4 JIT warmup."""

from __future__ import annotations

import itertools
from functools import lru_cache, partial
from importlib import import_module
from typing import Any, Optional

import torch

from . import _warmup_triton as _wt

_DENSE_GEMM_FALLBACK_M_GRID = sorted(
    {1, 2, 4, 8, *(b << k for k in range(17) for b in (16, 24) if (b << k) <= 1048576)}
)
_SM100_BLOCK_M = tuple(range(16, 257, 16))
_SM100_BLOCK_N = (16,) + tuple(range(32, 257, 32))
_I32, _I64, _F32, _BF, _FP8 = _wt._I32, _wt._I64, _wt._F32, _wt._BF, _wt._FP8
_z, _e, _o, _fl = _wt._z, _wt._e, _wt._o, _wt._fl
_cdiv, _ts = _wt._cdiv, _wt._ts

_WARMUP_SPECS = {
    "dense_gemm": ("DSV4 DenseGEMM", "dense"),
    "batched_fp8_einsum": ("DSV4 BatchedFP8Einsum", "einsum"),
    "mhc_prenorm": ("DSV4 mHC", "mhc"),
    "mhc_head_fused": ("DSV4 mHCHeadFused", "unit"),
    "mega_mhc": ("DSV4 MegaMHC", "mega"),
    "fp8_mqa_logits": ("DSV4 FP8MQALogits", "unit"),
}


def _c_dense(name: str, m: Any, out: dict) -> None:
    cls_name = m.__class__.__name__
    if cls_name == "CudaFp8DeepGEMMLinear":
        w, s = m.weight, m.weight_scales
        if w is not None and s is not None:
            nk = (int(m.N or 0), int(m.K or 0))
            d = {
                "name": name,
                "module": m,
                "weight": w,
                "scale": s,
                "scale_ue8m0": bool(m.scale_ue8m0),
            }
            out.setdefault(("fp8", *nk), d)
        return
    if cls_name == "QuantizedLinear":
        if m.storage == "fp4" and m.weight is not None and m.scale_gemm is not None:
            k = ("fp8_fp4", int(m.out_features), int(m.in_features))
            out.setdefault(k, {"name": name, "weight": m.weight, "scale": m.scale_gemm})
        return
    if cls_name in ("GroupedFp4Executor", "LocalLoopExecutor"):
        for wn, ws, ss in m.dense_gemm_warmup_weights():
            if _ts(ws) and _ts(ss) and ws.dim() == 3:
                s0 = torch.index_select(ss, 0, _z(ws.device, 1, dt=_I64))[0].T
                w0 = ws[0]
                k = ("fp8_fp4", int(w0.shape[0]), int(w0.shape[1]) * 2)
                out.setdefault(k, {"name": f"{name}.{wn}", "weight": w0, "scale": s0})


def _c_hc(name: str, m: Any, out: dict, cls_name: str, is_head: bool) -> None:
    if m.__class__.__name__ != cls_name:
        return
    fn = m.fn
    if not (_ts(fn, _F32) and fn.dim() == 2):
        return
    hm, d0 = int(m.hc_mult), int(m.dim or 0)
    r, c = int(fn.shape[0]), int(fn.shape[1])
    dim = d0 or (c // max(hm, 1))
    if is_head and (hm <= 0 or dim <= 0 or r != hm or c != hm * dim):
        return
    if not is_head and min(r, c) <= 0:
        return
    s = m.scale if _ts(m.scale) else None
    b = m.base if _ts(m.base) else None
    ne, he = float(m.norm_eps), float(m.hc_eps)
    info = {"name": name, "fn": fn, "norm_eps": ne, "hc_eps": he, "scale": s, "base": b}
    if not is_head:
        info |= {
            "dim": d0,
            "hc_mult": hm,
            "hc_sinkhorn_iters": int(m.hc_sinkhorn_iters),
        }
    out.setdefault((hm, dim) if is_head else (r, c), info)


def _c_einsum(name: str, m: Any, out: dict) -> None:
    if m.__class__.__name__ not in ("AttentionFP8", "Attention"):
        return
    try:
        w, s = m._wo_a_stk_w, m._wo_a_stk_s
    except AttributeError:
        return
    if _ts(w) and _ts(s) and w.dim() == 3 and s.dim() == 3:
        g, n, k = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
        if min(g, n, k) > 0 and int(s.shape[0]) == g and int(s.shape[1]) >= n:
            out.setdefault((g, n, k), {"name": name, "weight": w, "scale": s})


def _c_mqa(name: str, m: Any, out: dict) -> None:
    if m.__class__.__name__ == "IndexerFP8":
        nh, hd = int(m.n_heads or 0), int(m.head_dim or 0)
        if nh > 0 and hd > 0:
            out.setdefault((nh, hd), {"name": name})


def _mega_pair(prev: Any, nxt: Any, norm: Any, pname: str):
    c3 = ("TileLangHCUnit", "TileLangHCUnit", "RMSNorm")
    if tuple(x.__class__.__name__ for x in (prev, nxt, norm)) != c3:
        return None
    hm, pm = int(nxt.hc_mult or 0), int(prev.hc_mult or 0)
    dim, pd = int(nxt.dim or 0), int(prev.dim or 0)
    sh, ne, he = nxt.hc_sinkhorn_iters, nxt.norm_eps, nxt.hc_eps
    f, s, b = nxt.fn, nxt.scale, nxt.base
    re, w = norm.variance_epsilon, norm.weight
    if None in (sh, ne, he, re, f, s, b, w) or int(sh or 0) < 1:
        return None
    if hm != 4 or pm != 4 or dim <= 0 or pd != dim or dim % 1024 != 0:
        return None
    ck = ((f, _F32, (24, 4 * dim)), (s, _F32, (3,)), (b, _F32, (24,)), (w, _BF, (dim,)))
    if not all(_ts(*t) for t in ck):
        return None
    sh_i, ne_f, he_f, re_f = int(sh), float(ne), float(he), float(re)
    info = {"name": pname, "dim": dim, "hc_mult": hm, "hc_sinkhorn_iters": sh_i}
    info |= {"norm_eps": ne_f, "hc_eps": he_f, "rmsnorm_eps": re_f}
    return (dim, hm, sh_i, ne_f, he_f, re_f), info


def _collect_dsv4_mega_mhc_pairs(model: Any) -> dict:
    pairs: dict = {}
    try:
        ls = list(model.layers or ())
    except AttributeError:
        ls = [m for _, m in model.named_modules() if m.__class__.__name__ == "Block"]
    for i, layer in enumerate(ls):
        ah, fh, fn_ = layer.attn_hc, layer.ffn_hc, layer.ffn_norm
        if (p := _mega_pair(ah, fh, fn_, f"layer_{i}_attn_to_ffn")) is not None:
            pairs.setdefault(*p)
        if i + 1 < len(ls):
            nl = ls[i + 1]
            if nl._mega_csa_adapter is None and nl._mega_hca_adapter is None:
                if (
                    c := _mega_pair(fh, nl.attn_hc, nl.attn_norm, f"layer_{i}_to_{i+1}")
                ) is not None:
                    pairs.setdefault(*c)
    return pairs


_COLLECTOR_SPECS = {
    "dense_gemm": _c_dense,
    "mhc_prenorm": partial(_c_hc, cls_name="TileLangHCUnit", is_head=False),
    "mhc_head_fused": partial(_c_hc, cls_name="TileLangHCHead", is_head=True),
    "batched_fp8_einsum": _c_einsum,
    "fp8_mqa_logits": _c_mqa,
}


def collect_warmup_manifest(
    model: Any, kinds: Optional[tuple[str, ...]] = None
) -> dict[str, dict]:
    wanted = set(kinds) if kinds is not None else (set(_COLLECTOR_SPECS) | {"mega_mhc"})
    out: dict[str, dict] = {k: {} for k in wanted}
    if ms := [(k, fn) for k, fn in _COLLECTOR_SPECS.items() if k in wanted]:
        for name, m in model.named_modules():
            [fn(name, m, out[k]) for k, fn in ms]
    if "mega_mhc" in wanted:
        out["mega_mhc"] = _collect_dsv4_mega_mhc_pairs(model)
    return out


@lru_cache(maxsize=4096)
def _sm100_dense_layout_signature(
    mv: int, nv: int, kv: int, kind: str, nsms: int, num_groups: int = 1
) -> tuple[int, ...]:
    ng, bk, cands = max(int(num_groups), 1), 128, []
    bm0 = (32,) if mv <= 32 else ((64,) if mv <= 64 else (128,))
    bn0 = tuple(n for n in _SM100_BLOCK_N if n <= (128 if kv <= 256 else 256))
    for sab in (0, 1):
        bms, bns = (_SM100_BLOCK_M, (128,)) if sab else (bm0, bn0)
        for cm, cn in ((1, 1), (1, 2)) if sab else ((1, 1), (2, 1)):
            if nsms % (cm * cn) != 0:
                continue
            for bm, bn in itertools.product(bms, bns):
                b = bm if sab else bn
                d0 = (bm // cn) % 8 == 0 and _cdiv(mv, bm) % cm == 0
                d1 = (bn // cm) % 8 == 0 and _cdiv(nv, bn) % cn == 0
                ok_m = 2 * b + (_cdiv(bm, 128) + _cdiv(bn, 128)) * 4 <= 512
                if d0 and d1 and not (sab and bn != 128) and ok_m:
                    cands.append((sab, bm, bn, bk, cm, cn))
    if not cands:
        return (0, 128, 128, bk, 1, 1)

    def _rk(c):
        nb = _cdiv(mv, c[1]) * _cdiv(nv, c[2]) * ng
        wv, tl = _cdiv(nb, nsms), (nsms if nb % nsms == 0 else nb % nsms)
        return (wv > 1, -(c[4] * c[5]), wv, -tl, c[1] + c[2], c[1] * c[2])

    b = min(cands, key=_rk)
    sab, bm, bn, _, cm, cn = b
    lm, ln, sm, sn = bm // cn, bn // cm, (16 if sab else min(128, bm)), bn
    sw_cd = next(m for m in (128, 64, 32, 16) if (sn * 2) % m == 0)
    smem = ((sm * sn * 4) if sab else (sm * sw_cd * 2)) + 292
    c128 = (_cdiv(bm, 128) + _cdiv(bn, 128)) * 512
    st = min((232448 - smem) // (lm * bk + ln * bk + c128), 32)
    tail = (lm, ln, sm, sn, 128, 128, sw_cd, st, ng, int(str(kind) == "fp8_batched"))
    return b + tail


@lru_cache(maxsize=1024)
def _generate_dense_gemm_warmup_m_grid(
    max_m: int, nv: int, kv: int, kind: str, nsms: int, num_groups: int = 1
) -> tuple[int, ...]:
    mm, ng = max(int(max_m), 0), max(int(num_groups), 1)
    if mm <= 0:
        return ()
    vals = set(range(1, min(mm, 64) + 1)) | set(range(80, min(mm, 32768) + 1, 16))
    vals.update(m for m in _DENSE_GEMM_FALLBACK_M_GRID if m <= mm)
    for k in range(16, 21):
        vals.update((1 << k) + d for d in (-1, 0, 1) if 0 < (1 << k) + d <= mm)
    max_w = max(10, _cdiv(mm * max(1, _cdiv(nv, 128)) * ng, 16 * max(nsms, 1)))
    waves, w = set(range(1, 11)), 16
    while w <= max_w:
        waves.update((w, max(1, w - 1)))
        w *= 2
    for bm in _SM100_BLOCK_M:
        for bn in range(16, min(256, max(nv, 16)) + 1, 16):
            nb = max(1, _cdiv(nv, bn))
            for wv in waves:
                mc = wv * nsms * bm // (nb * ng)
                for rm in (mc - 1, mc, mc + 1):
                    if rm > 0:
                        b0, b1 = _cdiv(rm, 16) * 16, _cdiv(rm, bm) * bm
                        c4 = (rm, b0, max(1, b1 - bm + 1), b1)
                        vals.update(m for m in c4 if 0 < m <= mm)
    reps: dict[tuple[int, ...], int] = {}
    for mv in sorted(vals):
        reps.setdefault(_sm100_dense_layout_signature(mv, nv, kv, kind, nsms, ng), mv)
    return tuple(sorted(reps.values()))


def _compute_mhc_prenorm_num_split(mv: int, kv: int, ns: int) -> int:
    d = max(_cdiv(max(int(mv), 1), 64), 1)
    return max(min(max(int(ns), 1) // d, _cdiv(int(kv), 64) // 4), 1)


@lru_cache(maxsize=1024)
def _generate_mhc_prenorm_warmup_specs(max_m: int, k_value: int, num_sms: int) -> tuple:
    max_m, reps = max(int(max_m), 0), {}
    for gs in range(1, _cdiv(max_m, 64) + 1) if max_m > 0 else ():
        mv = (gs - 1) * 64 + 1
        ns = _compute_mhc_prenorm_num_split(mv, k_value, num_sms)
        reps.setdefault(ns, mv)
        if ns == 1:
            break
    return tuple((s, reps[s]) for s in sorted(reps))


def _f32(info: dict, key: str, shape: tuple[int, ...], dev: Any, ones: bool = False):
    t = info[key] if key in info else None
    if _ts(t):
        if tuple(t.shape) == shape:
            return t.to(device=dev, dtype=_F32)
        if shape == (1,) and t.numel() == 1:
            return t.to(device=dev, dtype=_F32).reshape(1)
    return (_o if ones else _z)(dev, *shape, dt=_F32)


def _hc_meta(info: dict) -> tuple[int, float, float, int]:
    hm = int((info["hc_mult"] if "hc_mult" in info else 4) or 4)
    sh = int((info["hc_sinkhorn_iters"] if "hc_sinkhorn_iters" in info else 20) or 20)
    ne = float(info["norm_eps"] if "norm_eps" in info else 1e-6)
    he = float(info["hc_eps"] if "hc_eps" in info else 1e-6)
    return hm, ne, he, sh


def _launch_dummy_mhc_prenorm_gemm(*, key, info, m_value, num_splits, device) -> None:
    from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import tf32_hc_prenorm_gemm

    nv, kv, ns = *key, int(num_splits)
    o, sq = _e(device, ns, m_value, nv, dt=_F32), _e(device, ns, m_value, dt=_F32)
    tf32_hc_prenorm_gemm(_z(device, m_value, kv, dt=_BF), info["fn"], o, sq, ns)


def _launch_dummy_mhc_pre_big_fuse(*, key, info, m_value, num_splits, device) -> None:
    from . import tilelang_kernels  # noqa: F401

    p = "rtp_llm.models_py.3rdparty.tile_kernels.mhc.pre_big_fuse_kernel"
    mod = import_module(p)
    nv, kv = key
    hm, ne, he, sh = _hc_meta(info)
    hid = int((info["dim"] if "dim" in info else 0) or 0) or (int(kv) // max(hm, 1))
    ns, m, d = int(num_splits), m_value, device
    fn = mod._mhc_pre_big_fuse(hid, ne, he, he, 2.0, sh, n_splits=ns, mhc_mult=hm)
    sc, bs = _f32(info, "scale", (3,), d, True), _f32(info, "base", (nv,), d)
    post_mix = _e(d, m, hm, dt=_F32)
    b0 = (_z(d, ns, m, nv, dt=_F32), _o(d, ns, m, dt=_F32), sc, bs)
    b1 = (
        _z(d, m, hm, hid, dt=_BF),
        post_mix,
        post_mix,
        post_mix,
        _e(d, m, hm * hm, dt=_F32),
    )
    fn(*b0, *b1, _e(d, m, hid, dt=_BF))


def _launch_dummy_mhc_head_fused(*, key, info, token_values, device) -> None:
    from .hc.mhc_tilelang import tk_mhc_head_fused

    hm, hid = key
    _, ne, he, _ = _hc_meta(info)
    fn = _f32(info, "fn", (hm, hm * hid), device)
    sc, bs = _f32(info, "scale", (1,), device, True), _f32(info, "base", (hm,), device)
    for tc in token_values:
        x = _z(device, 1, max(int(tc), 1), hm, hid, dt=_BF)
        tk_mhc_head_fused(x, fn, sc, bs, norm_eps=ne, pre_eps=he, hc_mult=hm)


def _launch_dummy_mega_mhc(*, info, m_value, device) -> None:
    from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm

    from .hc import mega_mhc as _mm
    from .hc.tilelang_impl import TileLangHCUnit

    dim, toks, d = int(info["dim"]), max(int(m_value), 1), device
    hm, ne, he, sh = _hc_meta(info)
    uk = {"dim": dim, "hc_mult": hm, "hc_sinkhorn_iters": sh}
    uk |= {"norm_eps": ne, "hc_eps": he}
    us = []
    for n in ("warmup_prev", "warmup_next"):
        u0, u1 = _z(d, 24, hm * dim, dt=_F32), _z(d, 24, dt=_F32)
        us.append(TileLangHCUnit(u0, u1, _o(d, 3, dt=_F32), **uk, name=n))
    norm = RMSNorm(_o(d, dim, dt=_BF), eps=float(info["rmsnorm_eps"]))
    s0 = (((dim,), _BF), ((hm, dim), _BF), ((hm, 1), _F32), ((hm, hm), _F32))
    ts = [_z(d, toks, *s, dt=dt) for s, dt in s0]
    if _mm.try_fused_post_pre(*ts, previous=us[0], next_hc=us[1], norm=norm) is None:
        msg = f"mega_mhc warmup returned None for dim={dim}, tokens={toks}"
        raise RuntimeError(msg)


def _dg_call(kind: str, k: Any, info: dict, v: Any, dev: Any) -> None:
    if kind == "dense_gemm":
        from rtp_llm.models_py.kernels.cuda import deepgemm_wrapper as dw
        from rtp_llm.models_py.kernels.cuda import fp8_kernel as fk

        kd, nv, kv = k
        ue = (
            bool(info["scale_ue8m0"] if "scale_ue8m0" in info else True)
            if kd == "fp8"
            else True
        )
        a = _z(dev, v, kv, dt=_FP8)
        qf = fk.create_per_token_group_quant_fp8_output_scale
        s = qf(a.shape, dev, 128, True, True, scale_ue8m0=ue)
        s.fill_(0x7F7F7F7F if s.dtype == _I32 else 1.0)
        out, rhs = _e(dev, v, nv), (info["weight"], info["scale"])
        if kd == "fp8":
            dw.fp8_gemm_nt((a, s), rhs, out, c=None, disable_ue8m0_cast=not ue)
        else:
            dw.fp8_fp4_gemm_nt((a, s), rhs, out, recipe_a=(1, 128), recipe_b=(1, 32))
        return
    import deep_gemm

    if kind == "batched_fp8_einsum":
        gg, nv, kv = k
        psk, tm = _cdiv(kv, 512), _cdiv(v, 4) * 4
        sg = _e(dev, gg * psk * tm, dt=_I32).as_strided((gg, v, psk), (psk * tm, 1, tm))
        sg.fill_(0x7F7F7F7F)
        lhs = (_z(dev, v, gg, kv, dt=_FP8), sg.transpose(0, 1))
        rhs, out = (info["weight"], info["scale"]), _e(dev, v, gg, nv)
        deep_gemm.fp8_einsum("bhr,hdr->bhd", lhs, rhs, out, recipe=(1, 1, 128))
    else:
        nh, hd = k
        sl, skv = max(1, 128 // int(nh)), 256
        kvt = (_z(dev, skv, hd, dt=_FP8), _o(dev, skv, dt=_F32))
        q, lgs = _z(dev, sl, nh, hd, dt=_FP8), _z(dev, sl, nh, dt=_F32)
        fl = _fl(dev, (sl,), skv)
        deep_gemm.fp8_mqa_logits(q, kvt, lgs, _z(dev, sl), fl, False, 0)


def _step_warmup(kind: str, k: Any, info: dict, v: Any, dev: Any, retry: Any) -> None:
    lbl = _WARMUP_SPECS[kind][0]
    if kind == "mhc_prenorm":
        ns, mv = v
        kw = {"key": k, "info": info, "m_value": mv, "num_splits": ns, "device": dev}
        det = f"{k} ns={ns} m={mv}"
        retry(
            "deepgemm",
            "DSV4 mHC DeepGEMM",
            det,
            partial(_launch_dummy_mhc_prenorm_gemm, **kw),
            dev,
        )
        retry(
            "tilelang",
            "DSV4 mHC TileLangFuse",
            det,
            partial(_launch_dummy_mhc_pre_big_fuse, **kw),
            dev,
        )
    elif kind == "mhc_head_fused":
        kw = {"key": k, "info": info, "token_values": (2,), "device": dev}
        retry("tilelang", lbl, f"{k}", partial(_launch_dummy_mhc_head_fused, **kw), dev)
    elif kind == "mega_mhc":
        fn = partial(_launch_dummy_mega_mhc, info=info, m_value=v, device=dev)
        retry("deepgemm", lbl, f"d={info['dim']} t={v}", fn, dev)
    else:
        det = f"{k}" if kind == "fp8_mqa_logits" else f"{k} m={v}"
        retry("deepgemm", lbl, det, partial(_dg_call, kind, k, info, v, dev), dev)
