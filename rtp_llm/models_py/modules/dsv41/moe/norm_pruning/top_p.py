"""Contribution-mass top-p pruning of native top-k routes."""

from __future__ import annotations

import torch

# DeepGEMM mega-MoE skips negative expert ids on both dispatch and combine,
# and ``EplbLayer.map_ids`` preserves them.
INVALID_EXPERT_ID = -1


def select_top_p_mask(mass: torch.Tensor, top_p: float) -> torch.Tensor:
    """Keep the smallest descending prefix whose exclusive mass stays below ``top_p``.

    ``stable=True`` pins the tie order to slot order so the Triton prune kernel
    (which ranks by value then slot) shares one deterministic definition.
    """
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    sorted_mass, order = mass.sort(dim=-1, descending=True, stable=True)
    exclusive_prefix = sorted_mass.cumsum(dim=-1) - sorted_mass
    keep_sorted = exclusive_prefix < top_p
    return torch.zeros_like(keep_sorted).scatter_(-1, order, keep_sorted)


def prune_routes(
    weights: torch.Tensor,
    indices: torch.Tensor,
    predicted_norms: torch.Tensor,
    top_p: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prune routes whose predicted contribution falls outside the top-p mass.

    Kept weights are left untouched (no renormalization); pruned slots get
    weight 0 and expert id ``-1``.
    """
    if weights.shape != indices.shape:
        raise ValueError(
            f"weights shape {tuple(weights.shape)} != indices shape {tuple(indices.shape)}"
        )
    if weights.dim() != 2:
        raise ValueError(f"expected [tokens, top_k] routes, got {tuple(weights.shape)}")
    valid = indices >= 0
    selected_norms = predicted_norms.gather(1, indices.clamp_min(0).long())
    contribution = (weights * selected_norms).clamp_min(0)
    contribution = torch.where(valid, contribution, torch.zeros_like(contribution))
    contribution_sum = contribution.sum(dim=-1, keepdim=True)

    fallback = weights.clamp_min(0)
    tiny = torch.finfo(fallback.dtype).tiny
    fallback_mass = fallback / fallback.sum(dim=-1, keepdim=True).clamp_min(tiny)
    mass = torch.where(
        contribution_sum > 0,
        contribution / contribution_sum.clamp_min(tiny),
        fallback_mass,
    )

    keep_mask = select_top_p_mask(mass, top_p) & valid
    pruned_weights = torch.where(keep_mask, weights, torch.zeros_like(weights))
    pruned_indices = torch.where(
        keep_mask, indices, torch.full_like(indices, INVALID_EXPERT_ID)
    )
    return pruned_weights, pruned_indices
