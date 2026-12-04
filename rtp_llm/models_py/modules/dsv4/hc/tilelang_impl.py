"""TileLang implementation for DeepSeek-V4 Hyper-Connections."""

from __future__ import annotations

import functools
from typing import NoReturn

import torch

from rtp_llm.models_py.modules.dsv4.hc.base import HCHeadBase, HCUnitBase
from rtp_llm.models_py.modules.dsv4.hc.mhc_tilelang import (
    tk_mhc_head_fused,
    tk_mhc_post,
    tk_mhc_pre,
)
from rtp_llm.models_py.modules.dsv4.hc.utils import squeeze_hc_batch, wrap_hc_batch

_DEFAULT_TK_MHC_POST = tk_mhc_post


@functools.lru_cache(maxsize=1)
def _get_cuda_mhc_post_op():
    if torch.version.cuda is None or torch.version.hip is not None:
        return None
    try:
        from rtp_llm.ops import rtp_llm_ops
    except ImportError:
        return None
    try:
        return rtp_llm_ops.dsv4_mhc_post_fwd
    except AttributeError:
        return None


def _can_use_cuda_mhc_post(x, r, p, c, hm: int) -> bool:
    if (
        tk_mhc_post is not _DEFAULT_TK_MHC_POST
        or _get_cuda_mhc_post_op() is None
        or hm != 4
    ):
        return False
    dev, bf = r.device, torch.bfloat16
    if any(t.requires_grad or not t.is_cuda or t.device != dev for t in (x, r, p, c)):
        return False
    dt_ok = (
        r.dtype == bf
        and x.dtype == bf
        and p.dtype in (torch.float32, bf)
        and c.dtype in (torch.float32, bf)
    )
    return (
        dt_ok
        and r.numel() > 0
        and x.numel() > 0
        and (int(r.shape[-1]) * int(r.shape[-2])) % 256 == 0
    )


def _require_contiguous(t: torch.Tensor, *, name: str) -> torch.Tensor:
    if not t.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous: shape={tuple(t.shape)} stride={tuple(t.stride())}"
        )
    return t


def _raise_unavailable(
    op: str, x: torch.Tensor, hc_mult: int, hint: str | None = None
) -> NoReturn:
    h = hint or "Need bf16 contiguous CUDA, hc_mult=4, (hc*dim)%256==0."
    raise RuntimeError(
        f"TileLang mHC {op} unavailable: shape={tuple(x.shape)} dtype={x.dtype} dev={x.device} hc={hc_mult}. {h}"
    )


class TileLangHCUnit(HCUnitBase):
    def _pre_impl(self, x: torch.Tensor, dbg_tag=None):
        del dbg_tag
        tk_x, wrapped = wrap_hc_batch(x, 4, name="mhc_pre residual")
        tk_x = _require_contiguous(tk_x, name="mhc_pre residual")
        kw = dict(norm_eps=self.norm_eps, pre_eps=self.hc_eps, sinkhorn_eps=self.hc_eps)
        kw.update(sinkhorn_iters=self.hc_sinkhorn_iters, hc_mult=self.hc_mult)
        with torch.inference_mode():
            out = tk_mhc_pre(tk_x, self.fn, self.scale, self.base, **kw)
        if out is None:
            _raise_unavailable("pre", x, self.hc_mult)
        names = ("mhc_pre y", "mhc_pre post", "mhc_pre comb")
        return tuple(squeeze_hc_batch(t, wrapped, name=n) for t, n in zip(out, names))

    def _post_impl(self, x, residual, post, comb) -> torch.Tensor:
        tk_x, wrapped = wrap_hc_batch(x, 3, name="mhc_post x")
        tk_x = _require_contiguous(tk_x, name="mhc_post x")
        ns = ("mhc_post residual", "mhc_post post", "mhc_post comb")
        tk_r, tk_p, tk_c = (
            _require_contiguous(wrap_hc_batch(t, 4, name=n)[0], name=n)
            for t, n in zip((residual, post, comb), ns)
        )
        with torch.inference_mode():
            if _can_use_cuda_mhc_post(tk_x, tk_r, tk_p, tk_c, self.hc_mult):
                op = _get_cuda_mhc_post_op()
                assert op is not None
                op(tk_x, tk_r, tk_p, tk_c, tk_r)
                out = tk_r
            else:
                out = tk_mhc_post(
                    tk_x, tk_r, tk_p, tk_c, hc_mult=self.hc_mult, out=tk_r
                )
        if out is None:
            _raise_unavailable("post", residual, self.hc_mult)
        return squeeze_hc_batch(out, wrapped, name="mhc_post output")


class TileLangHCHead(HCHeadBase):
    def _head_impl(self, x: torch.Tensor) -> torch.Tensor:
        tk_x, wrapped = wrap_hc_batch(x, 4, name="mhc_head residual")
        tk_x = _require_contiguous(tk_x, name="mhc_head residual")
        kw = dict(norm_eps=self.norm_eps, pre_eps=self.hc_eps, hc_mult=self.hc_mult)
        with torch.inference_mode():
            out = tk_mhc_head_fused(tk_x, self.fn, self.scale, self.base, **kw)
            if out is None:
                _raise_unavailable(
                    "head_fused", x, self.hc_mult, "fused head must succeed."
                )
        return squeeze_hc_batch(out, wrapped, name="mhc_head output")
