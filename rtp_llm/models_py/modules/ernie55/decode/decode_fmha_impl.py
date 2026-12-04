"""ERNIE-5.5 decode & target-verify FMHA impl for CUDA Graph capture and replay.

Mirrors ``DSv4DecodeFmhaImplFP8``:
  * ``support_cuda_graph()`` returns ``True``.
  * Pre-allocates fixed-address GPU metadata & workspace buffers in ``self.meta``
    sized for ``(max_batch_size, q_len)``.
  * ``prepare_cuda_graph(attn_inputs)`` updates ``self.meta`` in place via a
    single Triton kernel reading ONLY device tensors (``prefix_lengths_device``
    when ``is_target_verify`` else ``sequence_lengths_plus_1_device - 1``, plus
    per-tag ``kv_cache_kernel_block_id_device``) with 0 host syncs, 0
    reallocations, 0 ``cudaMemcpy``, and 0 ``at::native`` ops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch

from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
    as_attention_inputs_by_tag,
    primary_attention_inputs,
)
from rtp_llm.models_py.modules.ernie55.paged_pools import D_KV_TAG, HCA_KV_TAG
from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
    ALL_ERNIE55_TAGS,
    ErnieAttnStepMeta,
    allocate_decode_graph_meta,
    update_decode_graph_meta_in_place,
)

_ERNIE55_CG_META_COLLECTING = False
_ERNIE55_CG_META_BUFFER: list[dict] = []


def begin_cg_meta_collection() -> None:
    global _ERNIE55_CG_META_COLLECTING
    _ERNIE55_CG_META_BUFFER.clear()
    _ERNIE55_CG_META_COLLECTING = True


def consume_cg_meta_collection() -> list[dict]:
    global _ERNIE55_CG_META_COLLECTING
    out = list(_ERNIE55_CG_META_BUFFER)
    _ERNIE55_CG_META_BUFFER.clear()
    _ERNIE55_CG_META_COLLECTING = False
    return out


def _maybe_record_ernie55_cg_meta(impl: "Ernie55DecodeFmhaImpl") -> None:
    if not _ERNIE55_CG_META_COLLECTING:
        return
    meta = impl.meta
    cfg = impl.config
    k_h_pad64 = (
        int(meta.h_indices_i32.shape[-1]) if meta.h_indices_i32 is not None else 64
    )
    _ERNIE55_CG_META_BUFFER.append(
        {
            "max_batch_size": int(cfg.max_batch_size),
            "q_len": int(cfg.q_len),
            "is_target_verify": bool(cfg.is_target_verify),
            "is_draft_prefill": bool(cfg.is_draft_prefill),
            "h_win_cap": int(meta.h_win_cap),
            "h_req_kv_stride": int(meta.h_req_kv_stride),
            "k_h_pad64": k_h_pad64,
            "primary_live_tag": str(impl._primary_live_tag),
            "tags": list(ALL_ERNIE55_TAGS),
            "dst_bts": [
                meta.block_tables[tag] if tag in meta.block_tables else None
                for tag in ALL_ERNIE55_TAGS
            ],
            "positions_i32": meta.positions_i32,
            "doc_ids_i32": meta.doc_ids_i32,
            "req_start_q_i32": meta.req_start_q_i32,
            "req_len_q_i32": meta.req_len_q_i32,
            "req_prefix_i32": meta.req_prefix_i32,
            "req_seq_end_i32": meta.req_seq_end_i32,
            "h_indices_i32": meta.h_indices_i32,
            "h_topk_len_i32": meta.h_topk_len_i32,
            "d_remote_lens_i32": meta.d_remote_lens_i32,
            "d_zero_offsets_i32": meta.d_zero_offsets_i32,
        }
    )


@dataclass
class Ernie55DecodeFmhaImplConfig:
    """Static geometry for one captured ``(max_batch_size, q_len)`` graph."""

    max_batch_size: int
    q_len: int
    is_target_verify: bool
    max_generate_batch_size: int
    is_draft_prefill: bool = False
    group_tags: List[str] = field(default_factory=list)


class Ernie55DecodeFmhaImpl:
    """CUDA-graph-safe decode/target-verify metadata holder for ERNIE-5.5."""

    cuda_graph_uses_device_metadata = True
    skip_host_block_table_mirror_d2h = True

    def __init__(
        self,
        config: Ernie55DecodeFmhaImplConfig,
        args: Any,
        kv_cache: Any,
        device: torch.device,
        attn_inputs: Any,
        on_prepare: Any = None,
    ) -> None:
        self.config = config
        self.device = device
        self._on_prepare = on_prepare
        src_bts = self._extract_paged_block_tables(attn_inputs)
        bt_caps = {tag: int(bt.shape[1]) for tag, bt in src_bts.items()}
        self.meta: ErnieAttnStepMeta = allocate_decode_graph_meta(
            args=args,
            kv_cache=kv_cache,
            max_batch_size=config.max_batch_size,
            q_len=config.q_len,
            is_target_verify=config.is_target_verify,
            device=device,
            block_table_caps=bt_caps,
            is_draft_prefill=config.is_draft_prefill,
        )
        if D_KV_TAG in self.meta.block_tables:
            self._primary_live_tag = D_KV_TAG
        elif HCA_KV_TAG in self.meta.block_tables:
            self._primary_live_tag = HCA_KV_TAG
        elif self.config.group_tags:
            self._primary_live_tag = self.config.group_tags[0]
        else:
            self._primary_live_tag = D_KV_TAG
        _maybe_record_ernie55_cg_meta(self)
        self.prepare_cuda_graph(attn_inputs)

    def support_cuda_graph(self) -> bool:
        return True

    def _extract_paged_block_tables(self, attn_inputs: Any) -> Dict[str, torch.Tensor]:
        by_tag = as_attention_inputs_by_tag(attn_inputs)
        if not by_tag:
            return {}
        if len(by_tag) == 1 and len(self.config.group_tags) == 1:
            by_tag = {self.config.group_tags[0]: next(iter(by_tag.values()))}
        out: Dict[str, torch.Tensor] = {}
        for tag, tagged in by_tag.items():
            if tag not in ALL_ERNIE55_TAGS:
                continue
            bt = tagged.kv_cache_kernel_block_id_device
            if bt is not None and bt.is_cuda and bt.numel() > 0:
                out[tag] = bt
        return out

    def prepare(self, attn_inputs: Any) -> None:
        self.prepare_cuda_graph(attn_inputs)

    def prepare_cuda_graph(self, attn_inputs: Any) -> None:
        """Update persistent ``self.meta`` in place (0 host syncs, 0 reallocs, 0 ATen)."""
        if self._on_prepare is not None:
            self._on_prepare()
        primary = primary_attention_inputs(attn_inputs)
        if primary is None:
            raise RuntimeError(
                "Ernie55DecodeFmhaImpl.prepare_cuda_graph received empty attention_inputs"
            )
        src_bts = self._extract_paged_block_tables(attn_inputs)
        for tag, bt in src_bts.items():
            dst = self.meta.block_tables[tag] if tag in self.meta.block_tables else None
            if dst is not None and int(bt.shape[1]) > int(dst.shape[1]):
                raise RuntimeError(
                    f"Ernie55DecodeFmhaImpl: block_table width {bt.shape[1]} for tag={tag} "
                    f"exceeds pre-allocated capacity {dst.shape[1]}"
                )
        if self.config.is_draft_prefill:
            pl_dev = primary.prefix_lengths_device
            il_dev = primary.input_lengths_device
            if (
                pl_dev is None
                or not pl_dev.is_cuda
                or pl_dev.numel() == 0
                or il_dev is None
                or not il_dev.is_cuda
                or il_dev.numel() == 0
            ):
                raise RuntimeError(
                    "Ernie55DecodeFmhaImpl.prepare_cuda_graph(is_draft_prefill=True) "
                    "requires CUDA prefix_lengths_device and input_lengths_device"
                )
            update_decode_graph_meta_in_place(
                self.meta,
                pl_dev,
                src_bts,
                primary_live_tag=self._primary_live_tag,
                src_input_lengths_dev=il_dev,
                is_draft_prefill=True,
            )
            return
        lengths_dev = (
            primary.prefix_lengths_device
            if self.config.is_target_verify
            else primary.sequence_lengths_plus_1_device
        )
        if lengths_dev is None or not lengths_dev.is_cuda or lengths_dev.numel() == 0:
            raise RuntimeError(
                "Ernie55DecodeFmhaImpl.prepare_cuda_graph requires CUDA "
                + (
                    "prefix_lengths_device"
                    if self.config.is_target_verify
                    else "sequence_lengths_plus_1_device"
                )
            )
        update_decode_graph_meta_in_place(
            self.meta,
            lengths_dev,
            src_bts,
            primary_live_tag=self._primary_live_tag,
        )
