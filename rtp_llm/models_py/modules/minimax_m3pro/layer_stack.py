"""Eager MiniMax-M3Pro layer loop and its two-layer indexer schedule."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, MutableMapping, Sequence

import torch

from rtp_llm.models_py.modules.minimax_m3pro.lookahead import (
    LOOKAHEAD_DISTANCE,
    LOOKAHEAD_START_LAYER,
    EagerLookaheadSelectionRing,
)
from rtp_llm.models_py.modules.minimax_m3pro.model_attention import (
    M3ProAttentionMetadata,
)
from rtp_llm.models_py.modules.minimax_m3pro.moe import M3ProMoeLayer

_EMIT_ROUTER_FP32 = os.environ.get("RTP_LLM_M3PRO_PREFILL_ROUTER_FP32_FROM_NORM") == "1"


def run_m3pro_layer_stack(
    layers: Sequence,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    metadata: Sequence[M3ProAttentionMetadata],
    ring: EagerLookaheadSelectionRing,
    *,
    forward_epoch: int,
    cache_epoch: int,
    score_after_cache_write: bool = False,
    after_layer: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
    input_capture: Callable[[int], torch.Tensor | None] | None = None,
    layer_ids: Sequence[int] | None = None,
    lookahead_in: Mapping[int, torch.Tensor] | None = None,
    lookahead_out: MutableMapping[int, torch.Tensor] | None = None,
    total_layers: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project lookahead Index Q from the pre-FFN activations two layers earlier.

    Prefill scores after the consumer writes its Index K, including the current
    suffix in the causal selection. Every layer shares the same RoPE positions.

    ``layer_ids`` maps each local layer to its global id for cross-layer
    scheduling. When a pipeline split falls between a producer and its consumer,
    ``lookahead_in`` supplies the upstream producer's pre-FFN activation per
    consumer id, and ``lookahead_out`` collects the activations this stage owes
    to later stages. The consumer's own projection weights build the selection,
    so only the activation crosses the stage boundary.
    """
    if len(layers) != len(metadata):
        raise ValueError("every M3Pro layer requires its own cache metadata")
    if not layers:
        return hidden_states, residual
    ids = list(layer_ids) if layer_ids is not None else list(range(len(layers)))
    if len(ids) != len(layers):
        raise ValueError("layer_ids must align one global id with every local layer")
    stage_begin = ids[0]
    stage_end = ids[-1]
    global_total = int(total_layers) if total_layers is not None else stage_end + 1
    rope_freqs = layers[0].self_attn.rope_freqs(metadata[0].query_positions)
    ring.begin_forward(forward_epoch=forward_epoch, cache_epoch=cache_epoch)
    pending_index_q: list[tuple[torch.Tensor, torch.Tensor] | None] = [
        None
    ] * LOOKAHEAD_DISTANCE
    # Continue the upstream stage's two pending selections: project their
    # crossed pre-FFN activations with this stage's consumer weights.
    if lookahead_in:
        for consumer_id, source_hidden in lookahead_in.items():
            consumer_local = consumer_id - stage_begin
            if (
                not 0 <= consumer_local < len(layers)
                or consumer_id < LOOKAHEAD_START_LAYER
                or consumer_id - LOOKAHEAD_DISTANCE >= stage_begin
            ):
                raise RuntimeError(
                    f"M3Pro lookahead activation for consumer {consumer_id} "
                    "does not belong to a cross-stage selection"
                )
            consumer_attn = layers[consumer_local].self_attn
            if score_after_cache_write:
                pending_index_q[consumer_id % LOOKAHEAD_DISTANCE] = (
                    consumer_attn.prepare_index_q(
                        source_hidden, metadata[consumer_local], rope_freqs
                    )
                )
            else:
                pages = consumer_attn.select_for_this_layer(
                    source_hidden, metadata[consumer_local], rope_freqs
                )
                if not ring.produce(consumer_id - LOOKAHEAD_DISTANCE, pages):
                    raise RuntimeError("seeded M3Pro lookahead selection was discarded")
    try:
        for local_idx, layer in enumerate(layers):
            layer_id = ids[local_idx]
            capture_residual = (
                input_capture(local_idx) if input_capture is not None else None
            )
            attn_input, residual = layer.prepare_attention(
                hidden_states, residual, capture_residual=capture_residual
            )
            if score_after_cache_write:
                slot = layer_id % LOOKAHEAD_DISTANCE
                if layer_id < LOOKAHEAD_START_LAYER:
                    selected = layer.self_attn.prepare_index_q(
                        attn_input, metadata[local_idx], rope_freqs
                    )
                else:
                    selected = pending_index_q[slot]
                    if selected is None:
                        raise RuntimeError("missing M3Pro lookahead Index Q")
                    pending_index_q[slot] = None
            elif layer_id < LOOKAHEAD_START_LAYER:
                selected = layer.self_attn.select_for_this_layer(
                    attn_input, metadata[local_idx], rope_freqs
                )
            else:
                selected = ring.consume(layer_id)
            attention_output = layer.run_attention(
                attn_input, metadata[local_idx], selected, rope_freqs
            )
            router_input = None
            if (
                _EMIT_ROUTER_FP32
                and score_after_cache_write
                and metadata[local_idx].cp_context is not None
                and isinstance(layer.mlp, M3ProMoeLayer)
                and attention_output.dtype == torch.bfloat16
            ):
                router_input = torch.empty_like(attention_output, dtype=torch.float32)
                pre_ffn_norm, residual = layer.prepare_ffn(
                    attention_output, residual, router_input=router_input
                )
            else:
                pre_ffn_norm, residual = layer.prepare_ffn(attention_output, residual)

            consumer_id = layer_id + LOOKAHEAD_DISTANCE
            consumer_local = consumer_id - stage_begin
            if consumer_local < len(layers):
                attention = layers[consumer_local].self_attn
                if score_after_cache_write:
                    pending_index_q[consumer_id % LOOKAHEAD_DISTANCE] = (
                        attention.prepare_index_q(
                            pre_ffn_norm, metadata[consumer_local], rope_freqs
                        )
                    )
                else:
                    future_selected = attention.select_for_this_layer(
                        pre_ffn_norm, metadata[consumer_local], rope_freqs
                    )
                    if not ring.produce(layer_id, future_selected):
                        raise RuntimeError(
                            "valid M3Pro lookahead selection was discarded"
                        )
            elif consumer_id < global_total and consumer_id >= LOOKAHEAD_START_LAYER:
                if lookahead_out is None:
                    raise RuntimeError(
                        "M3Pro layer stack crossed a PP boundary without a "
                        "lookahead spill destination"
                    )
                lookahead_out[consumer_id] = pre_ffn_norm

            if router_input is None:
                hidden_states = layer.run_ffn(pre_ffn_norm)
            else:
                hidden_states = layer.run_ffn(pre_ffn_norm, router_input=router_input)
            if after_layer is not None:
                after_layer(local_idx, hidden_states, residual)
        return hidden_states, residual
    except BaseException:
        ring.abort_forward()
        raise
