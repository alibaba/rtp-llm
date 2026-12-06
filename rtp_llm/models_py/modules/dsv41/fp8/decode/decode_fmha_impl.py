"""Phase 3 — DSv4 decode FMHA impl for CUDA graph capture/replay.

The C++ ``CudaGraphRunner`` (``cpp/cuda_graph/cuda_graph_runner.cc``)
expects:

* ``model.prepare_fmha_impl(inputs, is_cuda_graph=True)`` to return an
  object whose ``support_cuda_graph()`` is ``True`` (which it is iff
  ``prepare_cuda_graph`` is callable on the object).
* The captured ``forward`` to read its decode metadata from this impl
  rather than building fresh metadata each call. Replay re-fires the
  exact same kernel launches with frozen pointers — the only way to
  get different behavior across replays is to update the buffers
  ``forward`` reads from BEFORE replay. That update is
  ``prepare_cuda_graph(attn_inputs, valid_request_count=...)``. This backend
  opts in to the runner's live request count; padded tensor shapes alone
  cannot distinguish live requests from CUDA Graph padding.

This impl is **DSv4-specific** and intentionally does not inherit
``MlaImplBase`` because DSv4's attention does not use the standard MLA
FMHA pipeline (custom CSA / HCA / SWA + TileLang sparse attention).
The impl only carries:

  * Pre-allocated ``DSv4DecodeAttnMetadataFP8`` (sized for the captured BS).
  * A ``prepare_cuda_graph`` method that updates metadata and selection
    validity in place, without changing the original MTP/KV-write lengths.

``DeepSeekV4Model._forward_decode`` reads the metadata off the impl
when one is supplied; otherwise it builds inline (Phase 2 eager path).
The eager path is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from rtp_llm.models_py.modules.dsv41.fp8.decode.decode_attn_metadata import (
    DSv4DecodeAttnMetadataFP8,
    allocate_decode_metadata_fp8,
    update_decode_metadata_in_place_fp8,
)
from rtp_llm.models_py.modules.dsv41.kv_cache_utils import as_tagged_attention_inputs


@dataclass
class DSv4DecodeFmhaImplConfigFP8:
    """Geometry the impl needs at construction. Comes from V4Args via
    ``DeepSeekV4Model.prepare_fmha_impl``."""

    max_batch_size: int
    q_len: int
    window_size: int
    head_dim: int
    max_seq_len: int
    compress_ratios: List[int]
    index_topk: int

    # Phase 2 paged-decode wiring. When provided, the impl pre-allocates
    # per-attn_type block_table + slot_mapping buffers in the metadata
    # and ``prepare`` populates them from
    # ``attention_inputs[tag].kv_cache_kernel_block_id_device``.
    #
    # ``paged_pool_specs[attn_type]`` is
    # ``(entries_per_block, tokens_per_block, max_blocks_per_req)``.
    paged_pool_specs: Dict[int, Tuple[int, int, int]] = field(default_factory=dict)

    # Snapshot of ``kv_cache.group_tags`` (framework-owned group
    # ordering, one attn_type per entry). Position = group id. ``prepare``
    # iterates this to index ``attention_inputs[tag].kv_cache_kernel_block_id_device``
    # without needing a live ``kv_cache`` (the CUDA-graph replay path
    # doesn't hand one in). Static for the allocator's lifetime, so
    # snapshot-at-construct is safe.
    group_tags: List[int] = field(default_factory=list)
    packed_target_verify: bool = False
    packed_request_capacity: int | None = None


class DSv4DecodeFmhaImplFP8:
    """CUDA-graph-friendly DSv4 decode "FMHA impl".

    Owns persistent metadata buffers. The model graph updates them from
    stable device inputs before executing its layers.
    """

    # CudaGraphRunner can leave captured host mirrors untouched for this
    # backend. Preparation consumes only device lengths / block tables, and
    # replay reads the persistent device buffers built from them. The runner
    # preserves stream dependencies and padding of those device inputs.
    cuda_graph_uses_device_metadata = True
    cuda_graph_uses_valid_request_count = True
    # CudaGraphRunner supplies this callback only during target-verify capture.
    _cuda_graph_engram_forked = None

    @property
    def cuda_graph_preparation_in_graph(self) -> bool:
        return self._metadata_in_graph

    def __init__(
        self,
        config: DSv4DecodeFmhaImplConfigFP8,
        device: torch.device,
        attn_inputs: Any,
    ) -> None:
        self.config = config
        self.device = device
        allocator = allocate_decode_metadata_fp8
        allocation_kwargs = {}
        if config.packed_target_verify:
            from .packed_metadata import allocate_packed_decode_metadata

            allocator = allocate_packed_decode_metadata
            allocation_kwargs["request_capacity"] = config.packed_request_capacity
            allocation_kwargs["paged_block_tables"] = self._extract_paged_block_tables(
                attn_inputs
            )
        self.metadata: DSv4DecodeAttnMetadataFP8 = allocator(
            max_batch_size=config.max_batch_size,
            q_len=config.q_len,
            window_size=config.window_size,
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            compress_ratios=config.compress_ratios,
            index_topk=config.index_topk,
            device=device,
            paged_pool_specs=config.paged_pool_specs,
            **allocation_kwargs,
        )
        self._paged_entries_per_block: Dict[int, int] = {
            at: spec[0] for at, spec in config.paged_pool_specs.items()
        }
        self._paged_tokens_per_block: Dict[int, int] = {
            at: spec[1] for at, spec in config.paged_pool_specs.items()
        }
        request_capacity = config.packed_request_capacity or config.max_batch_size
        self.cuda_graph_valid_request_count_device = torch.full(
            (), request_capacity, dtype=torch.int32, device=device
        )
        self._metadata_in_graph = False
        self.prepare(attn_inputs, forbid_realloc=True)

    def support_cuda_graph(self) -> bool:
        # Always True for this impl class — the legacy ``callable(getattr(...))``
        # check was a copy of MlaImplBase's pattern that never evaluated to
        # False here (prepare_cuda_graph is hardcoded on the class).
        return True

    def _extract_paged_block_tables(self, attn_inputs):
        from rtp_llm.models_py.modules.dsv41.kv_cache_utils import (
            build_block_tables_for_tags,
        )

        return build_block_tables_for_tags(
            None, attn_inputs, self.config.paged_pool_specs
        )

    def prepare(self, attn_inputs: Any, forbid_realloc: bool = False) -> None:
        """Update persistent metadata and paged block-table snapshots.

        Called once at construction (before the capture harness runs its two
        warmup forwards + the captured forward). FlashMLA freezes its sparse
        tile schedule on the first warmup forward keyed on the ``topk_length``
        VALUES present now, and that schedule is reused for every replay. So we
        write FULL-WIDTH effective lengths here (``capture_full_width_lengths``)
        to max-provision the frozen schedule; the real per-request lengths are
        written before each replay by :meth:`prepare_cuda_graph`. See
        ``opt_flash_mla/design/01_cuda_graph_sched_meta_freeze.md``.
        """
        paged_block_tables = self._extract_paged_block_tables(attn_inputs)
        if self.config.packed_target_verify:
            self._prepare_packed(
                attn_inputs, paged_block_tables, capture_full_width_lengths=True
            )
            return
        update_decode_metadata_in_place_fp8(
            self.metadata,
            as_tagged_attention_inputs(attn_inputs),
            forbid_realloc=forbid_realloc,
            paged_block_tables=paged_block_tables,
            paged_pool_entries_per_block=self._paged_entries_per_block,
            paged_pool_tokens_per_block=self._paged_tokens_per_block,
            capture_full_width_lengths=True,
        )

    def prepare_cuda_graph(
        self,
        attn_inputs: Any,
        *,
        valid_request_count: int | None = None,
        valid_request_count_device: torch.Tensor | None = None,
    ) -> None:
        """Refresh standalone metadata or the captured graph's live-row input."""
        try:
            resources = self.metadata._engram_decode_tables
        except AttributeError:
            resources = None
        if resources is not None:
            resources.validate()
        if valid_request_count is None and valid_request_count_device is None:
            raise ValueError(
                "CUDA Graph replay requires the live request count from the matching C++ runner"
            )
        count = self.cuda_graph_valid_request_count_device
        if valid_request_count_device is not None:
            if valid_request_count is not None:
                raise ValueError("Specify only one decode live request count")
            if not (
                valid_request_count_device.numel() == 1
                and valid_request_count_device.dtype == torch.int32
                and valid_request_count_device.device == count.device
                and valid_request_count_device.is_contiguous()
            ):
                raise ValueError(
                    "Decode live request count must be one contiguous device int32"
                )
        elif (
            not 0
            <= valid_request_count
            <= (self.config.packed_request_capacity or self.config.max_batch_size)
        ):
            raise ValueError("Decode valid request count must fit the captured batch")
        if not self._metadata_in_graph:
            self._update_replay_metadata(
                attn_inputs, valid_request_count, valid_request_count_device
            )
        # The C++ runner passes this same storage after its fused fill, so the
        # normal replay path needs no additional copy or kernel launch here.
        if valid_request_count_device is not None:
            if valid_request_count_device.data_ptr() != count.data_ptr():
                count.copy_(valid_request_count_device.reshape(()))
        else:
            count.fill_(valid_request_count)

    def prepare_in_graph(self, attn_inputs: Any) -> None:
        # Keep the full-width warmup schedule; replay reads a device count
        # written by the runner's existing preparation node before this model.
        if torch.cuda.is_current_stream_capturing():
            self._update_replay_metadata(
                attn_inputs, None, self.cuda_graph_valid_request_count_device
            )
            self._metadata_in_graph = True

    def _update_replay_metadata(
        self,
        attn_inputs: Any,
        valid_request_count: int | None,
        valid_request_count_device: torch.Tensor | None,
    ) -> None:
        paged_block_tables = self._extract_paged_block_tables(attn_inputs)
        if self.config.packed_target_verify:
            self._prepare_packed(
                attn_inputs,
                paged_block_tables,
                valid_request_count=valid_request_count,
                valid_request_count_device=valid_request_count_device,
            )
            return
        update_decode_metadata_in_place_fp8(
            self.metadata,
            as_tagged_attention_inputs(attn_inputs),
            forbid_realloc=True,
            paged_block_tables=paged_block_tables,
            paged_pool_entries_per_block=self._paged_entries_per_block,
            paged_pool_tokens_per_block=self._paged_tokens_per_block,
            require_device_metadata=True,
            valid_request_count=valid_request_count,
            valid_request_count_device=valid_request_count_device,
        )

    def _prepare_packed(self, attn_inputs, block_tables, **kwargs):
        from .packed_metadata import update_packed_decode_metadata

        update_packed_decode_metadata(
            self.metadata,
            as_tagged_attention_inputs(attn_inputs),
            block_tables,
            self._paged_entries_per_block,
            self._paged_tokens_per_block,
            **kwargs,
        )
