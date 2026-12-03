"""Shared request layout for paged Indexer logits and its scheduler."""

import functools
import os
from typing import Any

import torch

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import mqa_uses_mxfp8

_MIN_CACHED_QUERY_INDICES = 4096
_QUERY_INDICES_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_RETIRED_QUERY_INDICES: list[torch.Tensor] = []


@functools.cache
def _is_sm100_device(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device)[0] == 10


def _make_query_indices(
    num_groups: int, group_size: int, device: torch.device
) -> torch.Tensor:
    base = torch.arange(num_groups, dtype=torch.int32, device=device)
    if group_size == 1:
        return base
    return base.repeat_interleave(group_size)


def _cached_query_indices(
    total_tokens: int, group_size: int, device: torch.device
) -> torch.Tensor:
    """Return an 8-byte-aligned contiguous int32 request-ID vector.

    DeepGEMM 2.8+ SM100 paged MQA groups consecutive equal IDs into one
    request, sharing page-table reads and KV TMA loads across the group while
    retaining per-token causal context_lens. The last token in each group sets
    the group's KV split count.
    """
    key = (device, group_size)
    cached = _QUERY_INDICES_CACHE.get(key)
    if cached is not None and cached.numel() >= total_tokens:
        return cached[:total_tokens]
    if torch.cuda.is_current_stream_capturing():
        return _make_query_indices(total_tokens // group_size, group_size, device)
    min_tokens = max(total_tokens, _MIN_CACHED_QUERY_INDICES)
    if cached is not None:
        min_tokens = max(min_tokens, cached.numel() * 2)
        # Retain prior buffers so already-captured CUDA graphs never dangle.
        _RETIRED_QUERY_INDICES.append(cached)
    cap_groups = (min_tokens + group_size - 1) // group_size
    init_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(init_stream):
        buf = _make_query_indices(cap_groups, group_size, device)
    init_stream.synchronize()
    _QUERY_INDICES_CACHE[key] = buf
    return buf[:total_tokens]


def physical_block_table(attention_inputs: Any) -> torch.Tensor:
    # The kernel table has a stable device address across CUDA graph replays.
    kernel = getattr(attention_inputs, "kv_cache_kernel_block_id_device", None)
    if isinstance(kernel, torch.Tensor) and kernel.numel() > 0:
        return kernel
    return attention_inputs.kv_cache_block_id_device


def paged_mqa_context_lens(attention_inputs: Any, fmha_params: Any) -> torch.Tensor:
    """Return logical [B, next_n] context lengths for MTP on Blackwell.

    Each query retains its own causal length, including padded rows. Callers
    pass through ``paged_mqa_schedule_inputs`` so DeepGEMM 2.8+ SM100 receives
    ``[total_q, 1]`` lengths paired with a request-ID ``query_indices`` vector.
    """
    multi_token = bool(getattr(attention_inputs, "is_target_verify", False)) or bool(
        getattr(attention_inputs, "is_draft_extend", False)
    )
    if not multi_token:
        return fmha_params.kvlen_d.reshape(-1, 1)

    lengths = fmha_params.expanded_seq_lens
    if adaptive_target_layout(attention_inputs):
        return lengths.reshape(-1, 1)
    if (
        lengths.numel() > 0
        and os.environ.get("RTP_LLM_INDEXER_NATIVE_MTP", "1") != "0"
        and lengths.is_cuda
        and _is_sm100_device(lengths.device)
    ):
        batch_size = physical_block_table(attention_inputs).shape[0]
        if batch_size == 0 or lengths.numel() % batch_size:
            raise ValueError("MTP query lengths must contain equal rows per request")
        return lengths.view(batch_size, -1)
    return lengths.reshape(-1, 1)


def paged_mqa_schedule_inputs(
    attention_inputs: Any, fmha_params: Any
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build matching context lengths and query mapping for paged MQA."""
    lengths_2d = paged_mqa_context_lens(attention_inputs, fmha_params)
    if lengths_2d.is_cuda and mqa_uses_mxfp8():
        # DeepGEMM 2.8+ SM100 requires [total_q, 1] context_lens plus a 1D
        # int32 request-ID vector; consecutive equal IDs share KV reads.
        group_size = int(lengths_2d.shape[1])
        total_tokens = int(lengths_2d.numel())
        return (
            lengths_2d.reshape(-1, 1),
            _cached_query_indices(total_tokens, group_size, lengths_2d.device),
        )
    return lengths_2d, None


def adaptive_target_layout(attention_inputs: Any) -> bool:
    return bool(getattr(attention_inputs, "is_target_verify", False)) and (
        os.environ.get("RTP_LLM_ADAPTIVE_VERIFICATION", "0") == "1"
    )
