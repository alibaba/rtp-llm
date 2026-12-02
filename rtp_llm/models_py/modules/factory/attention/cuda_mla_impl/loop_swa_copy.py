"""Commit already quantized SWA rows without changing their FP8 scale."""

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.loop_swa_mla import (
    PACKED_MLA_ROW_BYTES,
)


@triton.jit(do_not_specialize=["source_offset", "destination_rows"])
def _copy_staged_rows(
    source,
    destination,
    slots,
    source_offset,
    destination_rows,
    row_bytes: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    offsets = tl.arange(0, block)
    valid = (offsets < row_bytes) & (slot >= 0) & (slot < destination_rows)
    values = tl.load(source + (source_offset + row) * row_bytes + offsets, mask=valid)
    tl.store(destination + slot * row_bytes + offsets, values, mask=valid)


def copy_staged_swa_rows(
    source: torch.Tensor,
    destination: torch.Tensor,
    write_slots: torch.Tensor,
    source_offset: int,
) -> None:
    """Copy each fresh row to its resident slot; -1 denotes an unretained row.

    The caller supplies distinct valid resident slots and disjoint staging
    storage. All 656 bytes (FP8 values, FP32 scales and BF16 RoPE) are copied.
    Device-side masks are evaluated again on every CUDA graph replay.
    """
    if (
        source.dtype != torch.uint8
        or destination.dtype != torch.uint8
        or not source.is_cuda
        or source.device != destination.device
        or source.device != write_slots.device
        or not source.is_contiguous()
        or not destination.is_contiguous()
        or source.ndim != 3
        or destination.ndim != 3
        or source.shape[-1] != PACKED_MLA_ROW_BYTES
        or destination.shape[-1] != PACKED_MLA_ROW_BYTES
        or write_slots.ndim != 1
        or not write_slots.is_contiguous()
        or write_slots.dtype not in (torch.int32, torch.int64)
        or source_offset < 0
        or source_offset + write_slots.numel() > source.shape[0] * source.shape[1]
    ):
        raise ValueError("SWA row copy requires contiguous packed CUDA banks and slots")
    if not write_slots.numel():
        return
    _copy_staged_rows[(write_slots.numel(),)](
        source,
        destination,
        write_slots,
        source_offset,
        destination.shape[0] * destination.shape[1],
        PACKED_MLA_ROW_BYTES,
        triton.next_power_of_2(PACKED_MLA_ROW_BYTES),
    )
