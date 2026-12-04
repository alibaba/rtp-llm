"""CP-sharded attention output merge via per-shard LSE."""

from __future__ import annotations

from typing import Tuple

import torch


def merge_lse_output(
    local_outs: torch.Tensor,
    local_lse: torch.Tensor,
    dim: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Merge partial attention outputs using their per-shard log-sum-exp."""
    if local_outs.dim() < 1:
        raise ValueError("local_outs must have at least one dimension")
    if local_lse.dim() < 1:
        raise ValueError("local_lse must have at least one dimension")
    if local_outs.size(dim) != local_lse.size(dim):
        raise ValueError(
            f"rank dimension mismatch: local_outs.size({dim})="
            f"{local_outs.size(dim)} != local_lse.size({dim})={local_lse.size(dim)}"
        )

    dim = dim % local_outs.dim()
    if dim != dim % local_lse.dim():
        raise ValueError(
            "dim must refer to the same positive axis in local_outs and local_lse"
        )

    lse_f = local_lse.float()
    out_f = local_outs.float()
    merged_lse = torch.logsumexp(lse_f, dim=dim)

    weights = torch.exp(lse_f - merged_lse.unsqueeze(dim))
    # All-empty rows produce exp(-inf - -inf) = NaN; zero output while keeping -inf LSE.
    weights = torch.where(torch.isfinite(weights), weights, torch.zeros_like(weights))
    while weights.dim() < out_f.dim():
        weights = weights.unsqueeze(-1)

    merged_out = torch.sum(weights * out_f, dim=dim)
    return merged_out.to(dtype=local_outs.dtype), merged_lse
