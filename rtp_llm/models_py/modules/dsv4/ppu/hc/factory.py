"""PPU factory for DeepSeek-V4 Hyper-Connection implementations."""

from __future__ import annotations

import torch

from rtp_llm.models_py.modules.dsv4.hc.base import HCHeadBase, HCUnitBase
from rtp_llm.models_py.modules.dsv4.hc.utils import maybe_squeeze_hc_1d


def _dispatch(
    fn, base, scale, builder, is_unit: bool, tp_size: int, tp_rank: int, **kw
):
    scale = maybe_squeeze_hc_1d(scale)
    if builder is not None:
        return builder(fn, base, scale, tp_size=tp_size, tp_rank=tp_rank, **kw)
    from rtp_llm.models_py.modules.dsv4.ppu.hc import tilelang_impl as _tl

    cls = _tl.TileLangHCUnit if is_unit else _tl.TileLangHCHead
    obj = cls(fn, base, scale, **kw)
    obj.tp_size, obj.tp_rank = int(tp_size), int(tp_rank)
    return obj


def build_hc_unit(
    fn: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    *,
    dim: int,
    hc_mult: int,
    hc_sinkhorn_iters: int,
    norm_eps: float,
    hc_eps: float,
    layer_id: int = -1,
    name: str = "",
    tp_size: int = 1,
    tp_rank: int = 0,
    platform_provider=None,
) -> HCUnitBase:
    b = None if platform_provider is None else platform_provider.build_hc_unit
    kw = dict(dim=dim, hc_mult=hc_mult, hc_sinkhorn_iters=hc_sinkhorn_iters)
    kw.update(norm_eps=norm_eps, hc_eps=hc_eps, layer_id=layer_id, name=name)
    return _dispatch(fn, base, scale, b, True, tp_size, tp_rank, **kw)


def build_hc_head(
    fn: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    *,
    dim: int,
    hc_mult: int,
    norm_eps: float,
    hc_eps: float,
    tp_size: int = 1,
    tp_rank: int = 0,
    platform_provider=None,
) -> HCHeadBase:
    b = None if platform_provider is None else platform_provider.build_hc_head
    kw = dict(dim=dim, hc_mult=hc_mult, norm_eps=norm_eps, hc_eps=hc_eps)
    return _dispatch(fn, base, scale, b, False, tp_size, tp_rank, **kw)
