"""TileLang-backed mHC entry points (pre / post / fused head)."""

from __future__ import annotations

import functools
import importlib
from typing import NoReturn, Tuple

import torch


@functools.lru_cache(maxsize=1)
def _import_tk():
    from rtp_llm.models_py.modules.dsv4 import tilelang_kernels  # noqa: F401

    mod = importlib.import_module(
        "rtp_llm.models_py.3rdparty.tile_kernels.modeling.mhc.functional"
    )
    try:
        hf = mod.mhc_head_fuse
    except AttributeError:
        hf = None
    return mod.mhc_pre, mod.mhc_post, hf


def _shape_ctx(t: torch.Tensor, hc_mult: int, extra: str = "") -> str:
    b = f"shape={tuple(t.shape)}, stride={tuple(t.stride())}, dtype={t.dtype}, device={t.device}, hc_mult={hc_mult}"
    return f"{b}, {extra}" if extra else b


def _raise_hf(
    res: torch.Tensor, hm: int, reason: str, cause: BaseException | None = None
) -> NoReturn:
    err = RuntimeError(
        f"TileLang fused mHC head unavailable: {reason}; {_shape_ctx(res, hm)}."
    )
    raise err from cause if cause is not None else err


def _can_use_tk(r: torch.Tensor, hm: int) -> bool:
    ok = (
        hm == 4
        and r.dtype == torch.bfloat16
        and r.is_cuda
        and not torch.is_grad_enabled()
    )
    return (
        ok
        and r.numel() > 0
        and r.is_contiguous()
        and (int(r.shape[-1]) * int(r.shape[-2])) % 256 == 0
    )


def tk_mhc_head_fused(
    residual: torch.Tensor,
    fn,
    scale,
    base,
    *,
    norm_eps: float,
    pre_eps: float,
    hc_mult: int = 4,
) -> torch.Tensor | None:
    if not _can_use_tk(residual, hc_mult):
        _raise_hf(
            residual, hc_mult, "input does not satisfy TileLang fused mHC head gates"
        )
    try:
        _, _, fused = _import_tk()
    except Exception as e:
        _raise_hf(residual, hc_mult, "import failure", e)
    if fused is None:
        _raise_hf(residual, hc_mult, "vendored TileKernels has no mhc_head_fuse")
    try:
        return fused(
            residual, fn, scale.reshape(1), base, rms_eps=norm_eps, mhc_pre_eps=pre_eps
        )
    except Exception as e:
        _raise_hf(residual, hc_mult, "JIT / kernel failure", e)


def tk_mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    norm_eps: float,
    pre_eps: float,
    sinkhorn_eps: float,
    sinkhorn_iters: int,
    hc_mult: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if not _can_use_tk(residual, hc_mult):
        return None
    try:
        pre_fn, _, _ = _import_tk()
        kw = dict(
            norm_weight=None, norm_eps=norm_eps, mhc_mult=hc_mult, post_mult_value=2.0
        )
        kw.update(
            pre_eps=pre_eps, sinkhorn_eps=sinkhorn_eps, sinkhorn_repeat=sinkhorn_iters
        )
        out, (pm, cm) = pre_fn(residual, fn, scale, base, **kw)
        return out, pm, cm
    except Exception as e:
        raise RuntimeError(
            "TileLang mhc_pre failed: " + _shape_ctx(residual, hc_mult)
        ) from e


def tk_mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix,
    comb_mix,
    hc_mult: int = 4,
    out=None,
) -> torch.Tensor | None:
    if not _can_use_tk(residual, hc_mult):
        return None
    if x.dtype != torch.bfloat16:
        raise RuntimeError(
            f"TileLang mhc_post requires bfloat16 sublayer output x, got {x.dtype}, {_shape_ctx(residual, hc_mult)}"
        )
    try:
        _, post_fn, _ = _import_tk()
        return post_fn(x, residual, post_mix, comb_mix, out=out)
    except Exception as e:
        raise RuntimeError(
            "TileLang mhc_post failed: "
            + _shape_ctx(residual, hc_mult, f"x.shape={tuple(x.shape)}")
        ) from e
