"""Forward-local delayed-HC transitions between decode blocks."""

from __future__ import annotations

import os
from typing import Callable, NamedTuple

import torch

from rtp_llm.models_py.modules.dsv41.hc.delayed import DelayedHCUnit
from rtp_llm.models_py.modules.dsv41.hc.v41_mega_mhc import try_fused_post_pre


class PendingDecodePost(NamedTuple):
    output: torch.Tensor
    residual: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    previous: DelayedHCUnit

    def materialize(self) -> torch.Tensor:
        return self.previous.post(self.output, self.residual, self.post, self.comb)


def cross_layer_mhc_enabled() -> bool:
    return (
        os.environ.get("DSV41_FUSED_CROSS_LAYER_MHC", "1") == "1"
        and os.environ.get("DSV41_MEGA_MHC", "1") != "0"
    )


def _plain_decode_block(layer) -> bool:
    from rtp_llm.models_py.modules.dsv41.block import Block

    cls = type(layer)
    # The direct checkpoint block replaces construction, not execution. Don't
    # inherit this opt-in into further subclasses that can override semantics.
    cls_dict = cls.__dict__
    return cls is Block or (
        "_dsv41_native_decode_block" in cls_dict
        and cls_dict["_dsv41_native_decode_block"] is Block
        and Block in cls.__bases__
        and cls.forward_decode is Block.forward_decode
    )


def has_delayed_post_connection(layer, next_layer) -> bool:
    if (
        next_layer.engram is not None
        or type(layer.ffn_hc) is not DelayedHCUnit
        or type(next_layer.attn_hc) is not DelayedHCUnit
    ):
        return False
    previous = next_layer.attn_hc._previous_ref
    return previous is not None and previous() is layer.ffn_hc


def can_defer_decode_post(layer, next_layer, preserve_output: bool) -> bool:
    return (
        not preserve_output
        and cross_layer_mhc_enabled()
        and _plain_decode_block(layer)
        and _plain_decode_block(next_layer)
        and has_delayed_post_connection(layer, next_layer)
    )


def _plain_v41_attention(attn, attention_cls) -> bool:
    cls = type(attn)
    cls_dict = cls.__dict__
    return cls is attention_cls or (
        "_dsv41_native_attention" in cls_dict
        and cls_dict["_dsv41_native_attention"] is attention_cls
        and attention_cls in cls.__bases__
        and cls.forward_decode is attention_cls.forward_decode
        and cls._try_fused_qr_kv is attention_cls._try_fused_qr_kv
    )


def _can_quantize_attention_input(layer, x, attn_fn) -> bool:
    if attn_fn is not None:
        return False
    from rtp_llm.models_py.modules.dsv41._v41_fused_qkv import is_supported
    from rtp_llm.models_py.modules.dsv41.fp8.attention_v41 import AttentionV41FP8

    attn = layer.attn
    if not _plain_v41_attention(attn, AttentionV41FP8):
        return False
    try:
        projection = attn.wq_a_wkv
    except AttributeError:
        projection = None
    return is_supported(projection, x, attn.q_norm, attn.q_lora_rank)


def forward_decode_layer(
    layer,
    hidden: torch.Tensor | PendingDecodePost,
    attn_metadata,
    input_ids: torch.Tensor,
    expert_load,
    next_layer=None,
    preserve_output: bool = False,
    kv_cache=None,
    attn_fn=None,
    routing_metadata=None,
    capture_input: Callable[[torch.Tensor], None] | None = None,
) -> torch.Tensor | PendingDecodePost:
    """Resolve the layer entry, optionally capture it, then run the block.

    Pending tensors live in this invocation's layer loop. Graph capture records
    their producer and consumer on the current stream; replay does not reuse a
    Python cache of values computed by a preceding forward.
    """
    prepared = None
    if isinstance(hidden, PendingDecodePost):
        if (
            cross_layer_mhc_enabled()
            and _plain_decode_block(layer)
            and layer.engram is None
        ):
            prepared = try_fused_post_pre(
                hidden.output,
                hidden.residual,
                hidden.post,
                hidden.comb,
                hidden.previous,
                layer.attn_hc,
                layer.attn_norm,
                use_prepared=True,
                output_fp8=_can_quantize_attention_input(layer, hidden.output, attn_fn),
            )
        hidden = hidden.materialize() if prepared is None else prepared[0]
    # MegaMHC already produces the same layer-entry residual needed by aux
    # capture. Observe it before forward_decode can inject Engram or reuse it.
    if capture_input is not None:
        capture_input(hidden)
    defer_post = can_defer_decode_post(layer, next_layer, preserve_output)
    kwargs = {"kv_cache": kv_cache}
    if routing_metadata is not None:
        kwargs["routing_metadata"] = routing_metadata
    if attn_fn is not None:
        kwargs["attn_fn"] = attn_fn
    if prepared is not None or defer_post:
        kwargs["_prepared_attn"] = prepared
        kwargs["_defer_ffn_post"] = defer_post
    return layer.forward_decode(
        hidden, attn_metadata, input_ids, expert_load=expert_load, **kwargs
    )
