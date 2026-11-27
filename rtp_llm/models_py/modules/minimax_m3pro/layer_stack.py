"""Eager MiniMax-M3Pro layer loop and its two-layer indexer schedule."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import os

import torch

from rtp_llm.models_py.modules.minimax_m3pro.lookahead import (
    EagerLookaheadSelectionRing,
    LOOKAHEAD_DISTANCE,
    LOOKAHEAD_START_LAYER,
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project lookahead Index Q from the pre-FFN activations two layers earlier.

    Prefill scores after the consumer writes its Index K, including the current
    suffix in the causal selection. Every layer shares the same RoPE positions.
    """
    if len(layers) != len(metadata):
        raise ValueError("every M3Pro layer requires its own cache metadata")
    if not layers:
        return hidden_states, residual
    rope_freqs = layers[0].self_attn.rope_freqs(metadata[0].query_positions)
    ring.begin_forward(forward_epoch=forward_epoch, cache_epoch=cache_epoch)
    pending_index_q: list[tuple[torch.Tensor, torch.Tensor] | None] = [
        None
    ] * LOOKAHEAD_DISTANCE
    try:
        for layer_idx, layer in enumerate(layers):
            capture_residual = (
                input_capture(layer_idx) if input_capture is not None else None
            )
            attn_input, residual = layer.prepare_attention(
                hidden_states, residual, capture_residual=capture_residual
            )
            if score_after_cache_write:
                slot = layer_idx % LOOKAHEAD_DISTANCE
                if layer_idx < LOOKAHEAD_START_LAYER:
                    selected = layer.self_attn.prepare_index_q(
                        attn_input, metadata[layer_idx], rope_freqs
                    )
                else:
                    selected = pending_index_q[slot]
                    if selected is None:
                        raise RuntimeError("missing M3Pro lookahead Index Q")
                    pending_index_q[slot] = None
            elif layer_idx < LOOKAHEAD_START_LAYER:
                selected = layer.self_attn.select_for_this_layer(
                    attn_input, metadata[layer_idx], rope_freqs
                )
            else:
                selected = ring.consume(layer_idx)
            attention_output = layer.run_attention(
                attn_input, metadata[layer_idx], selected, rope_freqs
            )
            router_input = None
            if (
                _EMIT_ROUTER_FP32
                and score_after_cache_write
                and metadata[layer_idx].cp_context is not None
                and isinstance(layer.mlp, M3ProMoeLayer)
                and attention_output.dtype == torch.bfloat16
            ):
                router_input = torch.empty_like(attention_output, dtype=torch.float32)
                pre_ffn_norm, residual = layer.prepare_ffn(
                    attention_output, residual, router_input=router_input
                )
            else:
                pre_ffn_norm, residual = layer.prepare_ffn(attention_output, residual)

            consumer_idx = layer_idx + LOOKAHEAD_DISTANCE
            if consumer_idx < len(layers):
                attention = layers[consumer_idx].self_attn
                if score_after_cache_write:
                    pending_index_q[consumer_idx % LOOKAHEAD_DISTANCE] = (
                        attention.prepare_index_q(
                            pre_ffn_norm, metadata[consumer_idx], rope_freqs
                        )
                    )
                else:
                    future_selected = attention.select_for_this_layer(
                        pre_ffn_norm, metadata[consumer_idx], rope_freqs
                    )
                    if not ring.produce(layer_idx, future_selected):
                        raise RuntimeError("valid M3Pro lookahead selection was discarded")

            if router_input is None:
                hidden_states = layer.run_ffn(pre_ffn_norm)
            else:
                hidden_states = layer.run_ffn(pre_ffn_norm, router_input=router_input)
            if after_layer is not None:
                after_layer(layer_idx, hidden_states, residual)
        return hidden_states, residual
    except BaseException:
        ring.abort_forward()
        raise
