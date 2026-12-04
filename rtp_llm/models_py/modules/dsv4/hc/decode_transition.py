"""Cross-layer DSV4 decode post+pre+norm deferral using ``deep_gemm.mega_mhc``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union

import torch

from rtp_llm.models_py.modules.dsv4.hc import mega_mhc as _mm


@dataclass(frozen=True)
class PendingDecodePost:
    sublayer_out: torch.Tensor
    residual: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    hc_unit: Any

    def materialize(self) -> torch.Tensor:
        return self.hc_unit.post(self.sublayer_out, self.residual, self.post, self.comb)


def _is_blk(layer: Any) -> bool:
    from rtp_llm.models_py.modules.dsv4.block import Block

    return type(layer) is Block


def _has_ma(layer: Any) -> bool:
    return layer._mega_csa_adapter is not None or layer._mega_hca_adapter is not None


def can_defer_decode_post(
    layer: Any,
    next_layer: Optional[Any],
    *,
    device: Optional[torch.device] = None,
    preserve_output: bool = False,
) -> bool:
    if (
        preserve_output
        or next_layer is None
        or not (_is_blk(layer) and _is_blk(next_layer))
        or _has_ma(next_layer)
    ):
        return False
    if device is None:
        an = next_layer.attn_norm
        w = an.weight if an is not None else None
        if w is None:
            return False
        device = w.device
    return _mm.is_supported(
        layer.ffn_hc, next_layer.attn_hc, next_layer.attn_norm, device
    )


def forward_decode_layer(
    layer: Any,
    hidden: Union[torch.Tensor, PendingDecodePost],
    attn_metadata: Any,
    input_ids: torch.Tensor,
    *,
    kv_cache: Any = None,
    defer_post: bool = False,
    expert_load: Optional[Any] = None,
) -> Union[torch.Tensor, PendingDecodePost]:
    pa, is_blk = None, _is_blk(layer)
    if type(hidden) is PendingDecodePost:
        h = hidden
        fused = (
            _mm.try_fused_post_pre(
                h.sublayer_out,
                h.residual,
                h.post,
                h.comb,
                previous=h.hc_unit,
                next_hc=layer.attn_hc,
                norm=layer.attn_norm,
            )
            if is_blk and not _has_ma(layer)
            else None
        )
        if fused is not None:
            li, xp, po, co = fused
            pa = (xp, po, co)
        else:
            li = h.materialize()
    else:
        li = hidden
    if is_blk and (pa is not None or defer_post):
        kw = dict(
            kv_cache=kv_cache,
            _prepared_attn=pa,
            _defer_ffn_post=bool(defer_post),
            expert_load=expert_load,
        )
        return layer.forward_decode(li, attn_metadata, input_ids, **kw)
    return layer.forward_decode(
        li, attn_metadata, input_ids, kv_cache=kv_cache, expert_load=expert_load
    )


__all__ = ["PendingDecodePost", "can_defer_decode_post", "forward_decode_layer"]
