"""Request-local addressing for GLM5.4's independent second-pass SWA.

The cache allocator can drop pages early in a prefill chunk. Attention still
needs those newly projected rows, so prefill attends to a temporary bank of
fresh rows plus up to 127 cached prefix rows per request. Decode can read the
resident SWA pages directly. Both paths feed the same FlashMLA extra bank.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from rtp_llm.utils.glm5_layer_repeat import GLM5_LOOP_SWA_WINDOW as LOOP_SWA_WINDOW

PACKED_MLA_ROW_BYTES = 656


def view_loop_swa_pages(cache: torch.Tensor, page_size: int) -> torch.Tensor:
    """Alias the raw non-FULL cache binding as native paged MLA storage."""
    if (
        cache.ndim < 2
        or page_size <= 0
        or cache.numel() != cache.shape[0] * page_size * PACKED_MLA_ROW_BYTES
    ):
        raise RuntimeError("GLM loop SWA blocks must hold packed FP8 MLA rows")
    return cache.view(cache.shape[0], page_size, PACKED_MLA_ROW_BYTES)


def paged_token_slots(
    table: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    """Translate logical token positions, retaining the missing-slot sentinel."""
    pages = positions.div(page_size, rounding_mode="floor")
    valid = (pages >= 0) & (pages < table.shape[1])
    blocks = table[requests, pages.clamp(0, table.shape[1] - 1)]
    return (blocks * page_size + positions.remainder(page_size)).masked_fill(
        ~valid | (blocks <= 0), -1
    )


@dataclass(frozen=True)
class LoopSwaPlan:
    write_slots: torch.Tensor
    attention_indices: torch.Tensor
    active_queries: torch.Tensor
    prefix_slots: torch.Tensor | None = None
    fresh_slots: torch.Tensor | None = None


@contextmanager
def loop_swa_forward_scope(attention):
    """Share address work only inside one eager forward or graph capture.

    Reset at the model boundary, even when warmup and capture use the same
    metadata tensors. Graph capture must record its own address operations;
    replay then recomputes them from the current device metadata.
    """
    previous = getattr(attention, "_loop_swa_plan_cache", None)
    attention._loop_swa_plan_cache = {}
    try:
        yield
    finally:
        attention._loop_swa_plan_cache = previous


def shared_loop_swa_plan(attention, table, params, page_size, *, stage_prefill):
    """Reuse a plan across layers with the same forward-owned metadata."""
    cache = getattr(attention, "_loop_swa_plan_cache", None)
    tensors = (table, params.batch_indice_d, params.qo_indptr_d, params.kvlen_d)
    key = (tuple(id(tensor) for tensor in tensors), page_size, stage_prefill)
    if cache is not None and key in cache:
        return cache[key][1]
    plan = plan_loop_swa(*tensors, page_size, stage_prefill=stage_prefill)
    if cache is not None:
        # Hold the input tensors too: a layer must not recycle an identity
        # while another layer can still reuse this entry.
        cache[key] = (tensors, plan)
    return plan


def plan_loop_swa(
    table: torch.Tensor,
    requests: torch.Tensor,
    query_offsets: torch.Tensor,
    kv_lengths: torch.Tensor,
    page_size: int,
    *,
    stage_prefill: bool,
) -> LoopSwaPlan:
    """Build device-only slots for flattened queries in request order."""
    if (
        table.is_cuda
        and table.shape[1] > 0
        and page_size > 0
        and all(
            tensor.dtype == torch.int32 and tensor.device == table.device
            for tensor in (table, requests, query_offsets, kv_lengths)
        )
    ):
        if stage_prefill:
            from rtp_llm.models_py.triton_kernels.sparse_mla.loop_swa_staging_plan import (
                plan_staging,
            )

            return LoopSwaPlan(
                *plan_staging(
                    table,
                    requests,
                    query_offsets,
                    kv_lengths,
                    page_size,
                    LOOP_SWA_WINDOW,
                )
            )
        from rtp_llm.models_py.triton_kernels.sparse_mla.loop_swa_decode_plan import (
            plan_decode,
        )

        return LoopSwaPlan(
            *plan_decode(
                table, requests, query_offsets, kv_lengths, page_size, LOOP_SWA_WINDOW
            )
        )
    request_count = table.shape[0]
    query_counts = query_offsets[1:] - query_offsets[:-1]
    prefix_lengths = kv_lengths - query_counts
    query_rows = torch.arange(requests.numel(), device=table.device, dtype=torch.int32)
    query_positions = prefix_lengths[requests] + query_rows - query_offsets[requests]
    # Graph replay keeps a fixed row count. The target-verify metadata maps
    # unused rows to request 0 after query_offsets[-1], and ordinary decode
    # can contain a request with kv_length=0. Neither may overwrite its cache.
    active_queries = (query_rows < query_offsets[requests + 1]) & (query_positions >= 0)
    write_slots = paged_token_slots(table, query_positions, requests, page_size)
    write_slots = write_slots.masked_fill(~active_queries, -1).to(torch.int64)
    window = torch.arange(LOOP_SWA_WINDOW, device=table.device, dtype=torch.int32)
    local_positions = query_positions[:, None] - (LOOP_SWA_WINDOW - 1) + window
    if not stage_prefill:
        indices = paged_token_slots(
            table, local_positions, requests[:, None], page_size
        )
        return LoopSwaPlan(
            write_slots,
            indices.masked_fill(~active_queries[:, None], -1),
            active_queries,
        )

    # Every request owns a fixed-size prefix segment in the staged bank. The
    # remaining rows are the newly projected batch in flattened query order.
    prefix_width = LOOP_SWA_WINDOW - 1
    prefix_start = prefix_lengths - prefix_width
    prefix_positions = prefix_start[:, None] + window[:prefix_width]
    prefix_requests = torch.arange(request_count, device=table.device)[:, None]
    prefix_slots = paged_token_slots(
        table, prefix_positions, prefix_requests, page_size
    )
    prefix_index = local_positions - prefix_start[requests, None]
    safe_index = prefix_index.clamp(0, prefix_width - 1)
    prefix_is_cached = prefix_slots[requests[:, None], safe_index] >= 0
    prefix_indices = (requests[:, None] * prefix_width + safe_index).masked_fill(
        ~prefix_is_cached | (local_positions < 0), -1
    )
    fresh_index = (
        request_count * prefix_width
        + query_offsets[requests, None]
        + local_positions
        - prefix_lengths[requests, None]
    )
    indices = torch.where(
        local_positions >= prefix_lengths[requests, None], fresh_index, prefix_indices
    )
    return LoopSwaPlan(
        write_slots,
        indices.masked_fill(~active_queries[:, None], -1),
        active_queries,
        prefix_slots.flatten(),
        torch.arange(
            request_count * prefix_width,
            request_count * prefix_width + requests.numel(),
            device=table.device,
            dtype=torch.int64,
        ),
    )
