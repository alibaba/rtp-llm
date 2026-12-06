"""DeepGEMM fused post+pre+norm (``deep_gemm.mega_mhc``) adapter for DSV4 mHC."""

from __future__ import annotations

import functools
from typing import Any, NamedTuple, Optional, Tuple

import torch

from rtp_llm.config.cuda_graph import register_pre_capture_hook
from rtp_llm.models_py.modules.dsv4 import _profiler
from rtp_llm.models_py.modules.dsv4.hc.tilelang_impl import TileLangHCUnit
from rtp_llm.models_py.modules.dsv4.hc.utils import is_unpatched_rmsnorm
from rtp_llm.models_py.triton_kernels.fast_launch import is_cuda_stream_capturing

_HC_MULT, _HC_MIX_COUNT, _HC_POST_SCALE, _RMSNORM_SCALE = 4, 24, 2.0, 1.0
_BLOCK_M, _BLOCK_K, _MIN_SPLITS, _MAX_SPLITS = 64, 64, 16, 64
_HIDDEN_ALIGNMENT, _MAX_MEGA_MHC_TOKENS = 1024, 1 << 20


class _MegaMhcSpec(NamedTuple):
    dim: int
    hc_mult: int
    hc_sinkhorn_iters: int
    norm_eps: float
    hc_eps: float
    rmsnorm_eps: float


class _MegaMhcState:
    def __init__(self) -> None:
        self.warmed_streams: set[Tuple[int, int]] = set()
        self.last_spec_by_device: dict[int, _MegaMhcSpec] = {}
        self.profile_range_names: dict[Tuple[int, str], str] = {}

    def clear(self) -> None:
        self.warmed_streams.clear()
        self.last_spec_by_device.clear()


_STATE = _MegaMhcState()


def _get_mega_mhc() -> Optional[Any]:
    import importlib

    try:
        import deep_gemm
    except ImportError:
        return None
    try:
        mm = deep_gemm.mega_mhc
    except AttributeError:
        mm = None
    if mm is not None:
        return mm
    try:
        return importlib.import_module("deep_gemm.mega_mhc")
    except ImportError:
        return None


def _cdiv(n: int, d: int) -> int:
    return (n + d - 1) // d


def _mega_num_splits(tokens: int, num_sms: int, hidden: int) -> int:
    if tokens <= 0 or num_sms <= 0 or hidden <= 0:
        return _MIN_SPLITS
    nk = _cdiv(int(hidden), _BLOCK_K)
    ms = min(
        _MAX_SPLITS, max(_MIN_SPLITS, int(num_sms) // _cdiv(int(tokens), _BLOCK_M))
    )
    return _cdiv(nk, _cdiv(nk, ms))


def representative_tokens(
    max_m: int, num_sms: int, *, hidden: int = 4096
) -> Tuple[int, ...]:
    mm, sms, hid = int(max_m), int(num_sms), int(hidden)
    if mm <= 0 or sms <= 0 or hid <= 0:
        return ()
    seen, reps = set(), []
    for mb in range(1, min(_cdiv(mm, _BLOCK_M), (sms // _MIN_SPLITS) + 1) + 1):
        t = (mb - 1) * _BLOCK_M + 1
        if t > mm:
            break
        sp = _mega_num_splits(t, sms, hid)
        if sp not in seen:
            seen.add(sp)
            reps.append(t)
    return tuple(reps)


def _normalize_cuda_device(device: Any) -> Optional[torch.device]:
    if device is None:
        return None
    try:
        dev = torch.device(device)
    except (TypeError, ValueError, RuntimeError):
        return None
    return dev if dev.type == "cuda" else None


def _dev_idx(device: torch.device) -> int:
    return (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )


@functools.cache
def _is_sm10x_idx(idx: int) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return int(torch.cuda.get_device_capability(idx)[0]) == 10
    except Exception:
        return False


def _is_sm10x_device(device: torch.device) -> bool:
    return device.type == "cuda" and _is_sm10x_idx(_dev_idx(device))


def _stream_key(device: torch.device) -> Tuple[int, int]:
    idx = _dev_idx(device)
    return (idx, int(torch.cuda.current_stream(idx).cuda_stream))


def _can_use_on_current_stream(device: Any) -> bool:
    dev = _normalize_cuda_device(device)
    if dev is None or _get_mega_mhc() is None or not _is_sm10x_device(dev):
        return False
    return (
        (_stream_key(dev) in _STATE.warmed_streams)
        if is_cuda_stream_capturing()
        else True
    )


def _is_unpatched_unit(unit: Any, method: str) -> bool:
    from rtp_llm.models_py.modules.dsv4.hc.base import HCUnitBase
    from rtp_llm.models_py.modules.dsv4.hc.utils import is_unpatched_tilelang_unit

    if not is_unpatched_tilelang_unit(unit, method, TileLangHCUnit, HCUnitBase):
        return False
    return bool(unit.use_mega_mhc)


def _check_all(items, dev: torch.device) -> bool:
    di = _dev_idx(dev)
    for t, shp, dt in items:
        ok = torch.is_tensor(t) and not t.requires_grad and t.device.type == "cuda"
        if (
            not ok
            or int(t.device.index) != di
            or t.dtype != dt
            or tuple(t.shape) != shp
            or not t.is_contiguous()
        ):
            return False
    return True


def _is_unit_pair_supported(
    previous: Any, next_hc: Any, norm: Any, device: Any
) -> bool:
    dev = _normalize_cuda_device(device)
    if dev is None or not _is_sm10x_device(dev):
        return False
    if not (
        _is_unpatched_unit(previous, "post")
        and _is_unpatched_unit(next_hc, "pre")
        and is_unpatched_rmsnorm(norm)
    ):
        return False
    dim = int(next_hc.dim)
    bad_dim = (
        int(previous.hc_mult) != _HC_MULT
        or int(next_hc.hc_mult) != _HC_MULT
        or int(previous.dim) != dim
    )
    if (
        bad_dim
        or dim <= 0
        or dim % _HIDDEN_ALIGNMENT != 0
        or int(next_hc.hc_sinkhorn_iters) < 1
    ):
        return False
    f32, bf = torch.float32, torch.bfloat16
    items = (
        (next_hc.fn, (_HC_MIX_COUNT, _HC_MULT * dim), f32),
        (next_hc.scale, (3,), f32),
        (next_hc.base, (_HC_MIX_COUNT,), f32),
        (norm.weight, (dim,), bf),
    )
    return _check_all(items, dev)


def is_supported(previous: Any, next_hc: Any, norm: Any, device: Any) -> bool:
    return _is_unit_pair_supported(
        previous, next_hc, norm, device
    ) and _can_use_on_current_stream(device)


def _validate_runtime_inputs(
    x_sub: Any, residual: Any, post: Any, comb: Any, dim: int, dev: torch.device
):
    if not torch.is_tensor(residual) or residual.dim() not in (3, 4):
        return None
    lead, bf, f32 = (
        tuple(int(v) for v in residual.shape[:-2]),
        torch.bfloat16,
        torch.float32,
    )
    items = (
        (residual, lead + (_HC_MULT, dim), bf),
        (x_sub, lead + (dim,), bf),
        (post, lead + (_HC_MULT, 1), f32),
        (comb, lead + (_HC_MULT, _HC_MULT), f32),
    )
    if not _check_all(items, dev):
        return None
    toks = 1
    for ext in lead:
        toks *= ext
    return (lead, toks) if 0 < toks <= _MAX_MEGA_MHC_TOKENS else None


def _profile_label(next_hc: Any) -> str:
    k = (int(next_hc.layer_id), next_hc.name or "unit")
    if k not in _STATE.profile_range_names:
        tag = f"L{k[0]:02d}" if k[0] >= 0 else "Lxx"
        _STATE.profile_range_names[k] = f"dsv4.hc.{tag}.{k[1]}.mega_mhc"
    return _STATE.profile_range_names[k]


def _alloc_out(
    out: Optional[torch.Tensor],
    shape: Tuple[int, ...],
    dt: torch.dtype,
    dev: torch.device,
):
    return (
        out.reshape(shape)
        if out is not None
        else torch.empty(shape, dtype=dt, device=dev)
    )


def _call_op(fn_op, x, res, p, c, w_fn, w_sc, w_bs, nw, cfg, nr, np_, nc, yb) -> None:
    ne, he, sh, re = cfg
    a0 = (x, res, None, p, c, w_fn, w_sc, w_bs, _HC_MULT, ne, he, _HC_POST_SCALE)
    fn_op(*a0, he, sh, nw, re, _RMSNORM_SCALE, nr, None, np_, nc, y_bf16=yb)


def try_fused_post_pre(
    x_sub,
    residual,
    post,
    comb,
    *,
    previous,
    next_hc,
    norm,
    out_residual=None,
    out_y=None,
    out_post=None,
    out_comb=None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    mega_mhc = _get_mega_mhc()
    if mega_mhc is None or not torch.is_tensor(residual):
        return None
    dev = _normalize_cuda_device(residual.device)
    if dev is None or not is_supported(previous, next_hc, norm, dev):
        return None
    dim = int(next_hc.dim)
    if (val := _validate_runtime_inputs(x_sub, residual, post, comb, dim, dev)) is None:
        return None
    lead, toks = val
    res3 = residual.reshape(toks, _HC_MULT, dim)
    if out_residual is not None:
        new_res = out_residual.reshape(toks, _HC_MULT, dim)
        if new_res.data_ptr() == res3.data_ptr():
            raise ValueError("out_residual must not alias residual")
    else:
        new_res = torch.empty_like(res3)
    rd, f32, bf = res3.device, torch.float32, torch.bfloat16
    new_p = _alloc_out(out_post, (toks, _HC_MULT, 1), f32, rd)
    new_c = _alloc_out(out_comb, (toks, _HC_MULT, _HC_MULT), f32, rd)
    norm2 = _alloc_out(out_y, (toks, dim), bf, rd)
    ne, he = float(next_hc.norm_eps), float(next_hc.hc_eps)
    cfg = (ne, he, int(next_hc.hc_sinkhorn_iters), float(norm.variance_epsilon))
    p_r, c_r = post.reshape(toks, _HC_MULT, 1), comb.reshape(toks, _HC_MULT, _HC_MULT)
    tensors = (x_sub.reshape(toks, dim), res3, p_r, c_r)
    weights = (next_hc.fn, next_hc.scale, next_hc.base, norm.weight)
    with _profiler.record_function_range(
        _profile_label(next_hc)
    ), torch.inference_mode():
        _call_op(mega_mhc, *tensors, *weights, cfg, new_res, new_p, new_c, norm2)
    if not is_cuda_stream_capturing():
        _STATE.warmed_streams.add(_stream_key(dev))
    sp = _MegaMhcSpec(dim, int(next_hc.hc_mult), cfg[2], cfg[0], cfg[1], cfg[3])
    _STATE.last_spec_by_device[_dev_idx(dev)] = sp
    r_res, r_y = new_res.reshape(*lead, _HC_MULT, dim), norm2.reshape(*lead, dim)
    r_p, r_c = new_p.reshape(*lead, _HC_MULT, 1), new_c.reshape(
        *lead, _HC_MULT, _HC_MULT
    )
    return r_res, r_y, r_p, r_c


def _launch_capture_warmup(fn_op: Any, spec: _MegaMhcSpec, dev: torch.device) -> None:
    d, hm = spec.dim, spec.hc_mult
    z = lambda *s, dt=torch.float32: torch.zeros(s, dtype=dt, device=dev)
    x, res = z(1, d, dt=torch.bfloat16), z(1, hm, d, dt=torch.bfloat16)
    pm, cm = z(1, hm, 1), z(1, hm, hm)
    cfg = (spec.norm_eps, spec.hc_eps, spec.hc_sinkhorn_iters, spec.rmsnorm_eps)
    sc = torch.ones((3,), dtype=torch.float32, device=dev)
    nw = torch.ones((d,), dtype=torch.bfloat16, device=dev)
    wa = (z(_HC_MIX_COUNT, hm * d), sc, z(_HC_MIX_COUNT), nw)
    outs = (
        torch.empty_like(res),
        torch.empty_like(pm),
        torch.empty_like(cm),
        torch.empty_like(x),
    )
    _call_op(fn_op, x, res, pm, cm, *wa, cfg, *outs)


@torch.inference_mode()
def prepare_capture_stream(
    device=None,
    *,
    dim=None,
    hc_mult: int = _HC_MULT,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1.0e-6,
    hc_eps: float = 1.0e-6,
    rmsnorm_eps: float = 1.0e-6,
) -> bool:
    fn_op = _get_mega_mhc()
    if fn_op is None:
        return False
    cur = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else None
    )
    dev = cur if device is None else _normalize_cuda_device(device)
    if dev is None or not _is_sm10x_device(dev) or is_cuda_stream_capturing():
        return False
    di, key = _dev_idx(dev), _stream_key(dev)
    if key in _STATE.warmed_streams:
        return False
    if dim is not None:
        rd = int(dim)
        bad_s = rd <= 0 or rd % _HIDDEN_ALIGNMENT != 0
        if bad_s or int(hc_mult) != _HC_MULT or int(hc_sinkhorn_iters) < 1:
            return False
        args = (rd, int(hc_mult), int(hc_sinkhorn_iters), float(norm_eps))
        spec: Optional[_MegaMhcSpec] = _MegaMhcSpec(
            *args, float(hc_eps), float(rmsnorm_eps)
        )
    else:
        if di not in _STATE.last_spec_by_device:
            return False
        spec = _STATE.last_spec_by_device[di]
    with torch.cuda.device(di):
        _launch_capture_warmup(fn_op, spec, torch.device("cuda", di))
        torch.cuda.current_stream(di).synchronize()
    _STATE.warmed_streams.add(key)
    _STATE.last_spec_by_device.setdefault(di, spec)
    return True


register_pre_capture_hook(prepare_capture_stream)

__all__ = [
    "_STATE",
    "_get_mega_mhc",
    "_mega_num_splits",
    "is_supported",
    "prepare_capture_stream",
    "representative_tokens",
    "try_fused_post_pre",
]
