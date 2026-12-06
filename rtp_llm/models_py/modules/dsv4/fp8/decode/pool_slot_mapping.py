"""Compute global pool-slot indices from per-request block tables."""

from __future__ import annotations

import torch


def compute_kv_pool_slot_mapping(
    block_table: torch.Tensor,
    abs_pos: torch.Tensor,
    pool_entries_per_block: int,
    pool_tokens_per_block: int,
    ring_entries: int,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if abs_pos.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=abs_pos.device)
    eb, tpb, ring, B, T = (
        int(pool_entries_per_block),
        int(pool_tokens_per_block),
        int(ring_entries),
        block_table.shape[0],
        abs_pos.shape[0],
    )
    assert eb > 0 and tpb > 0 and ring > 0 and T % B == 0
    p64 = abs_pos.to(torch.long)
    req_idx = (
        torch.arange(B, device=abs_pos.device, dtype=torch.long)
        .view(B, 1)
        .expand(B, T // B)
        .reshape(-1)
    )
    skip = (
        (p64 < 0) if valid_mask is None else ((p64 < 0) | (~valid_mask.to(torch.bool)))
    )
    sp = torch.where(skip, 0, p64)
    bid = block_table.to(torch.long)[
        req_idx, (sp // tpb).clamp_(0, block_table.shape[1] - 1)
    ]
    gs = bid * eb + (sp % ring)
    return torch.where(skip | (bid <= 0), torch.full_like(gs, -1), gs)
