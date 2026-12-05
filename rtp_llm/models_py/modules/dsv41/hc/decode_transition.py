"""Forward-local delayed-HC transitions between decode blocks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, NamedTuple, Sequence

import torch

from rtp_llm.models_py.modules.dsv41.hc.delayed import DelayedHCUnit
from rtp_llm.models_py.modules.dsv41.hc.v41_mega_mhc import try_fused_post_pre

if TYPE_CHECKING:
    from rtp_llm.models_py.modules.dsv41.block import Block


class PendingDecodePost(NamedTuple):
    output: torch.Tensor
    residual: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    previous: DelayedHCUnit

    def materialize(self) -> torch.Tensor:
        return self.previous.post(self.output, self.residual, self.post, self.comb)


@dataclass(slots=True)
class DecodePostState:
    """One decode forward owns its pending FFN post until the next block consumes it."""

    pending: PendingDecodePost | None = None
    native_blocks: Sequence[Block] = ()
    layer_index: int = 0

    def native_pair(self, layer, next_layer) -> tuple[Block | None, Block | None]:
        index = self.layer_index
        self.layer_index += 1
        if index >= len(self.native_blocks) or self.native_blocks[index] is not layer:
            return None, None
        block = self.native_blocks[index]
        if (
            index + 1 >= len(self.native_blocks)
            or self.native_blocks[index + 1] is not next_layer
        ):
            return block, None
        return block, self.native_blocks[index + 1]


def cross_layer_mhc_enabled() -> bool:
    return (
        os.environ.get("DSV41_FUSED_CROSS_LAYER_MHC", "1") == "1"
        and os.environ.get("DSV41_MEGA_MHC", "1") != "0"
    )


def has_delayed_post_connection(layer: Block, next_layer: Block) -> bool:
    return next_layer.accepts_delayed_post(layer.delayed_ffn_hc)


def can_defer_decode_post(
    layer: Block | None, next_layer: Block | None, preserve_output: bool
) -> bool:
    return (
        not preserve_output
        and layer is not None
        and next_layer is not None
        and cross_layer_mhc_enabled()
        and has_delayed_post_connection(layer, next_layer)
    )


def _can_quantize_attention_input(layer: Block, x, attn_fn) -> bool:
    return attn_fn is None and layer.supports_delayed_decode_quant(x)


def forward_decode_layer(
    layer,
    hidden: torch.Tensor,
    attn_metadata,
    input_ids: torch.Tensor,
    expert_load,
    next_layer=None,
    preserve_output: bool = False,
    kv_cache=None,
    attn_fn=None,
    routing_metadata=None,
    capture_input: Callable[[torch.Tensor], None] | None = None,
    post_state: DecodePostState | None = None,
) -> torch.Tensor:
    """Resolve the layer entry, optionally capture it, then run the block.

    Pending tensors live in this invocation's layer loop. Graph capture records
    their producer and consumer on the current stream; replay does not reuse a
    Python cache of values computed by a preceding forward.
    """
    native, successor = (
        post_state.native_pair(layer, next_layer)
        if post_state is not None
        else (None, None)
    )
    prepared = None
    if post_state is not None and post_state.pending is not None:
        pending = post_state.pending
        post_state.pending = None
        if (
            cross_layer_mhc_enabled()
            and native is not None
            and native.accepts_delayed_post(pending.previous)
        ):
            prepared = try_fused_post_pre(
                pending.output,
                pending.residual,
                pending.post,
                pending.comb,
                pending.previous,
                layer.attn_hc,
                layer.attn_norm,
                use_prepared=True,
                output_fp8=_can_quantize_attention_input(
                    native, pending.output, attn_fn
                ),
            )
        hidden = pending.materialize() if prepared is None else prepared[0]
    # MegaMHC already produces the same layer-entry residual needed by aux
    # capture. Observe it before forward_decode can inject Engram or reuse it.
    if capture_input is not None:
        capture_input(hidden)
    defer_post = can_defer_decode_post(native, successor, preserve_output)
    kwargs = {"kv_cache": kv_cache}
    if routing_metadata is not None:
        kwargs["routing_metadata"] = routing_metadata
    if attn_fn is not None:
        kwargs["attn_fn"] = attn_fn
    if prepared is not None or defer_post:
        kwargs["_prepared_attn"] = prepared
        kwargs["_post_state"] = post_state if defer_post else None
    return layer.forward_decode(
        hidden, attn_metadata, input_ids, expert_load=expert_load, **kwargs
    )
