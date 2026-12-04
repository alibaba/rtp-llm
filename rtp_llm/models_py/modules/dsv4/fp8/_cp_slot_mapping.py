"""CP-aware slot mapping builder for DSV4 prefill writer."""

from __future__ import annotations

import torch


def cp_kv_slot_mapping(
    positions: torch.Tensor,
    block_table_local: torch.Tensor,
    b_idx: torch.Tensor,
    tokens_per_block: int,
    kv_eb: int,
    ratio: int,
    cp_size: int,
    cp_rank: int,
    owner_tokens_per_block: int | None = None,
) -> torch.Tensor:
    """CP-aware KV-pool slot mapping for compressor write path."""
    tpb, otpb = int(tokens_per_block), int(owner_tokens_per_block or tokens_per_block)
    if (
        ratio <= 0
        or kv_eb <= 0
        or otpb <= 0
        or otpb % tpb != 0
        or int(block_table_local.shape[1]) <= 0
    ):
        return torch.full_like(positions, -1, dtype=torch.int64)
    positions = (
        positions if positions.dtype == torch.int64 else positions.to(torch.int64)
    )
    b_idx = b_idx if b_idx.dtype == torch.int64 else b_idx.to(torch.int64)
    bt = (
        block_table_local
        if block_table_local.dtype == torch.int64
        else block_table_local.to(torch.int64)
    )
    ob = positions // otpb
    lb = (ob // int(cp_size)) * (otpb // tpb) + (positions % otpb) // tpb
    owned = ((ob % int(cp_size)) == int(cp_rank)) & (lb < int(bt.shape[1]))
    bid = bt[b_idx, torch.where(owned, lb, 0)]
    slot = bid * kv_eb + (positions % tpb) // ratio
    return torch.where(owned & (((positions + 1) % ratio) == 0) & (bid > 0), slot, -1)


def cp_state_slot_mapping(
    positions: torch.Tensor,
    block_table_local: torch.Tensor,
    b_idx: torch.Tensor,
    state_eb: int,
    tokens_per_block: int,
    cp_size: int,
    cp_rank: int,
    seq_end_per_req: torch.Tensor | None = None,
) -> torch.Tensor:
    """CP-aware fixed STATE slot mapping for intra-block slices."""
    if (
        state_eb <= 0
        or tokens_per_block <= 0
        or cp_size <= 0
        or int(block_table_local.shape[1]) <= 0
    ):
        return torch.full_like(positions, -1, dtype=torch.int64)
    positions = (
        positions if positions.dtype == torch.int64 else positions.to(torch.int64)
    )
    b_idx = b_idx if b_idx.dtype == torch.int64 else b_idx.to(torch.int64)
    bt = (
        block_table_local
        if block_table_local.dtype == torch.int64
        else block_table_local.to(torch.int64)
    )
    eb, tpb, feb, mb = (
        int(state_eb),
        int(tokens_per_block),
        int(state_eb) * int(cp_size),
        int(block_table_local.shape[1]),
    )
    bis, loff = positions // tpb, positions % feb
    own = loff // eb
    bid = bt[b_idx, bis % mb]
    valid = (own == int(cp_rank)) & (bid > 0)
    if seq_end_per_req is not None:
        se = seq_end_per_req.to(device=positions.device, dtype=torch.int64)[b_idx]
        valid = valid & ((positions + feb) >= torch.minimum((bis + 1) * tpb, se))
    return torch.where(valid, bid * eb + (loff - own * eb), -1)
