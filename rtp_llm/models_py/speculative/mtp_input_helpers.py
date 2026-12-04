"""Pure-PyTorch MTP input-preparation and CP hidden-handoff helpers.

Keep this module free of ``rtp_llm.ops.compute_ops`` imports so both CPU unit
tests and PPU targets can reuse these helpers cleanly.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch


def resolve_positions_from_fmha_or_inputs(
    inputs: Any = None, fmha_impl: Any = None
) -> Optional[torch.Tensor]:
    """Resolve token positions from ``fmha_impl.fmha_params.positions_d`` or ``inputs``."""
    try:
        positions = fmha_impl.fmha_params.positions_d
    except AttributeError:
        positions = None
    if torch.is_tensor(positions) and positions.numel() > 0:
        return positions
    if inputs is None:
        return None
    try:
        candidate = inputs.combo_position_ids
    except AttributeError:
        candidate = None
    if torch.is_tensor(candidate) and candidate.numel() > 0:
        return candidate
    try:
        attn_candidate = inputs.attention_inputs.combo_position_ids
    except AttributeError:
        attn_candidate = None
    if torch.is_tensor(attn_candidate) and attn_candidate.numel() > 0:
        return attn_candidate
    return None


def mask_position_zero_embeddings(
    inputs_embeds: torch.Tensor, positions: Optional[torch.Tensor]
) -> torch.Tensor:
    """Zero out token embeddings at position 0 (MTP prefill boundary mask)."""
    if positions is None or not torch.is_tensor(positions) or positions.numel() == 0:
        return inputs_embeds
    flat_pos = positions.reshape(-1)
    if flat_pos.size(0) != inputs_embeds.size(0):
        return inputs_embeds
    if flat_pos.device != inputs_embeds.device:
        flat_pos = flat_pos.to(device=inputs_embeds.device)
    return torch.where(flat_pos.unsqueeze(-1) == 0, 0, inputs_embeds)


def gather_cp_last_hidden_by_request(
    hidden_states: torch.Tensor,
    cp_info: Any,
    tp_rank: int,
    all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
) -> Optional[torch.Tensor]:
    """Gather each request's final sequence hidden row across CP ranks."""
    if cp_info is None:
        return None
    try:
        actual_lengths = cp_info.prefill_actual_input_lengths_cpu
    except AttributeError:
        actual_lengths = None
    if not torch.is_tensor(actual_lengths) or actual_lengths.numel() == 0:
        return None
    if hidden_states.dim() != 2:
        raise ValueError(
            f"hidden_states must be 2D [tokens, hidden], got {tuple(hidden_states.shape)}"
        )

    batch_size = int(actual_lengths.numel())
    hidden_dim = int(hidden_states.size(1))
    out = torch.zeros(
        (batch_size, hidden_dim),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )

    # Zigzag CP layout stores two chunks per rank:
    #   chunk 0 (prefix) at rank r, chunk 1 (tail) at rank (tp_size - 1 - r) or
    #   explicit owner rank tables if provided by cp_info.
    try:
        last_local_indices = cp_info.last_token_local_indices
    except AttributeError:
        last_local_indices = None
    try:
        last_token_ranks = cp_info.last_token_ranks
    except AttributeError:
        last_token_ranks = None

    if torch.is_tensor(last_token_ranks) and torch.is_tensor(last_local_indices):
        for req_idx in range(batch_size):
            if int(last_token_ranks[req_idx].item()) == int(tp_rank):
                local_idx = int(last_local_indices[req_idx].item())
                if 0 <= local_idx < hidden_states.size(0):
                    out[req_idx].copy_(hidden_states[local_idx])
        return all_reduce_fn(out)

    # Fallback: determine local chunk token span per request if explicit metadata is absent.
    try:
        cu_lengths = cp_info.prefill_cu_seqlens_cpu
    except AttributeError:
        cu_lengths = None
    if torch.is_tensor(cu_lengths) and cu_lengths.numel() >= batch_size + 1:
        for req_idx in range(batch_size):
            end_idx = int(cu_lengths[req_idx + 1].item()) - 1
            if 0 <= end_idx < hidden_states.size(0):
                out[req_idx].copy_(hidden_states[end_idx])
        return all_reduce_fn(out)

    if hidden_states.size(0) >= batch_size:
        offsets = actual_lengths.to(torch.long).cumsum(0) - 1
        for req_idx in range(batch_size):
            idx = int(offsets[req_idx].item())
            if 0 <= idx < hidden_states.size(0):
                out[req_idx].copy_(hidden_states[idx])
    return all_reduce_fn(out)


__all__ = [
    "gather_cp_last_hidden_by_request",
    "mask_position_zero_embeddings",
    "resolve_positions_from_fmha_or_inputs",
]
