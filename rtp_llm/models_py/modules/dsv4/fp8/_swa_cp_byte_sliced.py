"""Shared CP byte-sliced SWA slot compaction metadata."""

from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

import torch


class CPByteSlicedSlotCompaction(NamedTuple):
    unique_blocks: torch.Tensor
    compact_slots: torch.Tensor
    gather_lens_cpu: Tuple[int, ...] = ()
    contiguous_block_start: int = -1
    gather_lens: Optional[torch.Tensor] = None


def build_cp_byte_sliced_slot_compaction(
    slot_mapping: torch.Tensor,
    full_entries_per_block: int,
    num_blocks: int,
    validation_site: str,
    negative_mode: str,
    gather_lens: Optional[torch.Tensor] = None,
) -> CPByteSlicedSlotCompaction:
    """Precompute the block compaction used by CP byte-sliced SWA kernels."""
    del num_blocks, validation_site, negative_mode
    feb = int(full_entries_per_block)
    slots = (
        slot_mapping.reshape(-1)
        .to(dtype=torch.int64, device=slot_mapping.device)
        .contiguous()
    )
    gl_saved = (
        gather_lens.detach()
        .reshape(-1)
        .to(device=slots.device, dtype=torch.int32)
        .contiguous()
        .clone()
        if gather_lens is not None
        else None
    )
    gl_cpu = (
        tuple(int(v) for v in gl_saved.cpu().tolist()) if gl_saved is not None else ()
    )
    valid = slots >= 0
    vslots = slots[valid]
    if vslots.numel() == 0:
        return CPByteSlicedSlotCompaction(
            torch.empty((0,), dtype=torch.long, device=slots.device),
            torch.full_like(slot_mapping, -1, dtype=torch.long),
            gl_cpu,
            -1,
            gl_saved,
        )
    ub, inv = torch.unique(vslots // feb, sorted=True, return_inverse=True)
    cf = torch.full_like(slots, -1)
    cf[valid] = inv.to(torch.long) * feb + (vslots % feb)
    cstart = -1
    if gl_saved is not None:
        ub_cpu = ub.detach().cpu().tolist()
        cstart = (
            int(ub_cpu[0])
            if int(ub_cpu[-1]) - int(ub_cpu[0]) + 1 == len(ub_cpu)
            else -1
        )
    return CPByteSlicedSlotCompaction(
        ub, cf.view_as(slot_mapping).contiguous(), gl_cpu, cstart, gl_saved
    )
