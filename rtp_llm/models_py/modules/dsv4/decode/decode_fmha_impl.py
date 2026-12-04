"""DSv4 decode FMHA impl for CUDA graph capture/replay."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from rtp_llm.models_py.modules.dsv4.decode.decode_attn_metadata import (
    DSv4DecodeAttnMetadata,
    allocate_decode_metadata,
    update_decode_metadata_in_place,
)
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
    as_attention_inputs_by_tag,
    primary_attention_inputs,
)


@dataclass
class DSv4DecodeFmhaImplConfig:
    """Geometry for ``DSv4DecodeFmhaImpl``."""

    max_batch_size: int
    q_len: int
    window_size: int
    head_dim: int
    max_seq_len: int
    compress_ratios: List[int]
    index_topk: int
    paged_pool_specs: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)
    group_tags: List[str] = field(default_factory=list)


def extract_paged_block_tables(
    attn_inputs: Any, specs: Dict[str, Tuple[int, int, int]], group_tags: List[str]
) -> Optional[Dict[str, torch.Tensor]]:
    if not specs:
        return None
    by_tag = as_attention_inputs_by_tag(attn_inputs)
    if not by_tag:
        return None
    if len(by_tag) == 1 and len(group_tags) == 1:
        by_tag = {group_tags[0]: next(iter(by_tag.values()))}
    out: Dict[str, torch.Tensor] = {}
    for tag, ti in by_tag.items():
        if tag not in specs:
            continue
        bt = ti.kv_cache_kernel_block_id_device
        if bt is not None and bt.numel() > 0:
            out[tag] = bt
    return out or None


class DSv4DecodeFmhaImpl:
    """CUDA-graph-friendly DSv4 decode FMHA impl owning persistent metadata."""

    is_dsv4_fmha: bool = True
    is_dsv4_fp8_decode_fmha: bool = False

    def __init__(
        self, config: DSv4DecodeFmhaImplConfig, device: torch.device, attn_inputs=None
    ) -> None:
        self.config, self.device = config, device
        self._paged_entries_per_block = {
            t: s[0] for t, s in config.paged_pool_specs.items()
        }
        c = config
        self.metadata: DSv4DecodeAttnMetadata = allocate_decode_metadata(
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
        if attn_inputs is not None:
            self.prepare(attn_inputs, forbid_realloc=True)

    def _extract_paged_block_tables(
        self, attn_inputs: Any
    ) -> Optional[Dict[str, torch.Tensor]]:
        return (
            extract_paged_block_tables(
                attn_inputs, self.config.paged_pool_specs, self.config.group_tags
            )
            if self._paged_entries_per_block
            else None
        )

    def uses_in_graph_prepare(self) -> bool:
        return False

    def support_cuda_graph(self) -> bool:
        return True

    def prepare(self, attn_inputs, forbid_realloc: bool = False) -> None:
        attn = primary_attention_inputs(attn_inputs)
        if attn is None:
            raise RuntimeError(
                "DSv4DecodeFmhaImpl.prepare received no attention inputs"
            )
        sp = torch.clamp(
            attn.sequence_lengths.to(self.device, dtype=torch.int32),
            min=0,
            max=max(0, self.config.max_seq_len - 1),
        )
        update_decode_metadata_in_place(
            self.metadata,
            sp,
            forbid_realloc=forbid_realloc,
            paged_block_tables=self._extract_paged_block_tables(attn_inputs),
            paged_pool_entries_per_block=self._paged_entries_per_block,
        )

    def prepare_cuda_graph(self, attn_inputs) -> None:
        self.prepare(attn_inputs, forbid_realloc=True)
