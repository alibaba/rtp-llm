"""DSv4 FP8 decode FMHA impl owning persistent CUDA-graph metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

from rtp_llm.models_py.modules.dsv4.decode.decode_fmha_impl import (
    DSv4DecodeFmhaImpl,
    DSv4DecodeFmhaImplConfig,
)
from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_attn_metadata import (
    DSv4DecodeAttnMetadataFP8,
    _read_attn_pos_source,
    allocate_decode_metadata_fp8,
    update_decode_metadata_in_place_fp8,
)
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import primary_attention_inputs


@dataclass
class DSv4DecodeFmhaImplConfigFP8(DSv4DecodeFmhaImplConfig):
    """Geometry for ``DSv4DecodeFmhaImplFP8``."""


class DSv4DecodeFmhaImplFP8(DSv4DecodeFmhaImpl):
    """CUDA-graph-friendly DSv4 FP8 decode FMHA impl."""

    is_dsv4_fp8_decode_fmha: bool = True

    def __init__(
        self,
        config: DSv4DecodeFmhaImplConfigFP8,
        device: torch.device,
        attn_inputs: Any,
    ) -> None:
        self.config, self.device, c = config, device, config
        self.metadata: DSv4DecodeAttnMetadataFP8 = allocate_decode_metadata_fp8(  # type: ignore[assignment]
            c.max_batch_size,
            c.q_len,
            c.window_size,
            c.head_dim,
            c.max_seq_len,
            c.compress_ratios,
            c.index_topk,
            device,
            c.paged_pool_specs,
        )
        self._paged_entries_per_block = {t: s[0] for t, s in c.paged_pool_specs.items()}
        self._paged_tokens_per_block = {t: s[1] for t, s in c.paged_pool_specs.items()}
        self._uses_in_graph_prepare = False
        self._alias_pool_block_tables(attn_inputs, c.max_batch_size)
        self.prepare(attn_inputs, forbid_realloc=True)

    def _alias_pool_block_tables(self, attn_inputs: Any, max_batch_size: int) -> None:
        for tag, src in (self._extract_paged_block_tables(attn_inputs) or {}).items():
            if tag not in self.metadata.pool_block_tables:
                continue
            dst = self.metadata.pool_block_tables[tag]
            if (
                dst is not None
                and src.is_cuda
                and src.dtype == torch.int32
                and src.is_contiguous()
                and src.dim() == 2
                and int(src.shape[0]) >= max_batch_size
                and int(src.shape[1]) >= int(dst.shape[1])
            ):
                self.metadata.pool_block_tables[tag] = src[:max_batch_size]

    def _can_use_in_graph_prepare(self, attn_inputs: Any) -> bool:
        if (
            type(self).prepare_cuda_graph
            is not DSv4DecodeFmhaImplFP8.prepare_cuda_graph
            or self.device.type != "cuda"
        ):
            return False
        primary = primary_attention_inputs(attn_inputs)
        if primary is None or type(primary) is torch.Tensor:
            return False
        _, _, _, dev_src = _read_attn_pos_source(primary, self.config.q_len)
        if dev_src is None or not dev_src.is_cuda or dev_src.numel() <= 0:
            return False
        if self._paged_entries_per_block:
            paged_bt = self._extract_paged_block_tables(attn_inputs)
            if not paged_bt or not all(bt.is_cuda for bt in paged_bt.values()):
                return False
        return all(r in (4, 128) for r in self.metadata.slot_mapping_compressed)

    def uses_in_graph_prepare(self) -> bool:
        return self._uses_in_graph_prepare

    def requires_host_attention_inputs(self) -> bool:
        return False

    def _update_metadata(
        self,
        attn_inputs: Any,
        *,
        forbid_realloc: bool,
        capture_full_width_lengths: bool,
        require_block_tables: Optional[str] = None,
    ) -> None:
        paged_bt = self._extract_paged_block_tables(attn_inputs)
        if require_block_tables and self._paged_entries_per_block and paged_bt is None:
            raise RuntimeError(
                f"{require_block_tables}: paged_pool_specs configured but paged_block_tables is empty"
            )
        update_decode_metadata_in_place_fp8(
            self.metadata,
            primary_attention_inputs(attn_inputs),
            forbid_realloc=forbid_realloc,
            paged_block_tables=paged_bt,
            paged_pool_entries_per_block=self._paged_entries_per_block,
            paged_pool_tokens_per_block=self._paged_tokens_per_block,
            capture_full_width_lengths=capture_full_width_lengths,
        )

    def prepare(self, attn_inputs: Any, forbid_realloc: bool = False) -> None:
        self._uses_in_graph_prepare = self._can_use_in_graph_prepare(attn_inputs)
        self._update_metadata(
            attn_inputs, forbid_realloc=forbid_realloc, capture_full_width_lengths=True
        )

    def update_on_device(self, attn_inputs: Any) -> None:
        self._update_metadata(
            attn_inputs,
            forbid_realloc=False,
            capture_full_width_lengths=False,
            require_block_tables="update_on_device",
        )

    def prepare_cuda_graph(self, attn_inputs: Any) -> None:
        self._update_metadata(
            attn_inputs,
            forbid_realloc=True,
            capture_full_width_lengths=False,
            require_block_tables="prepare_cuda_graph",
        )
