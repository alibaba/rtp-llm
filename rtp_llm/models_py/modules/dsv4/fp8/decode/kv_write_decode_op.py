"""DSV4 FP8 decode-path paged KV/state write op."""

from __future__ import annotations

import torch


def write_kv_to_pool(
    k_state: torch.Tensor,
    slot_mapping: torch.Tensor,
    pool_view: torch.Tensor,
    *,
    mask_negative: bool,
) -> None:
    """In-place paged scatter into ``pool_view`` (skips ``-1`` slots when ``mask_negative=True``)."""
    if k_state.numel() == 0 or slot_mapping.numel() == 0:
        return
    if k_state.dtype != pool_view.dtype:
        k_state = k_state.to(pool_view.dtype)
    from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import row_scatter

    row_scatter(pool_view, slot_mapping, k_state, mask_negative=mask_negative)
