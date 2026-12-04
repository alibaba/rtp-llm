"""NVFP4 MLA FlashMLA execution helper shared by non-CP and CP NVFP4 operators."""

from typing import Optional

import torch

from .cp_topk_offsets_triton import offset_cp_topk
from .flashmla_sparse_impl import (
    _topk_2d,
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
    get_mla_metadata,
)
from .nvfp4_mla_cache import (
    gather_selected_mla_fp8,
    transcode_flat_nvfp4_mla_to_bf16,
    transcode_paged_nvfp4_mla_to_bf16,
)

MAX_NVFP4_MLA_SELECTED_ROWS = 128 * 1024


class Nvfp4MlaExecutor:
    """Executes NVFP4 MLA attention for both prefill (BF16) and decode (FP8).

    Shared via composition by ``SparseMlaNvfp4Op`` and ``SparseMlaNvfp4CPOp`` so
    FP8 operators stay free of NVFP4 state and CP avoids diamond inheritance:
    - Prefill unique-row paths (``forward_unique_paged``, ``forward_flat_unique``)
      decode each unique NVFP4 row once into layer-local BF16 ``[N, 576]`` (with
      QAD FP8-group128 Q/DQ on ``kv_c``) and run ``flash_mla_sparse_fwd``.
    - Decode / selected-row path (``forward_selected``) transcodes addressed rows
      in chunks into layer-local 656B FP8 pages (reused by the PyTorch CUDA
      caching allocator / CUDA graph pool) and runs
      ``flash_mla_with_kvcache(is_fp8_kvcache=True)``.
    """

    def __init__(
        self,
        kv_lora_rank: int,
        scale: float,
        *,
        deinterleave_rope: bool = True,
    ) -> None:
        self.kv_lora_rank = kv_lora_rank
        self.scale = scale
        self.deinterleave_rope = deinterleave_rope
        self._chunk_sched_metas: dict[tuple[int, int, int], object] = {}
        self._graph_sched_shape: Optional[tuple[int, int, int]] = None

    def validate_graph_shape(
        self, q_len: int, padded_heads: int, topk: int
    ) -> None:
        """Record or verify CUDA graph shape and pre-populate chunk metadata in plan()."""
        graph_shape = (int(q_len), int(padded_heads), int(topk))
        if self._graph_sched_shape is None:
            self._graph_sched_shape = graph_shape
        elif self._graph_sched_shape != graph_shape:
            raise ValueError(
                "NVFP4 sparse MLA CUDA graph replay changed scheduler shape: "
                f"captured={self._graph_sched_shape}, current={graph_shape}"
            )
        if q_len > 0 and topk > 0:
            chunk_rows = max(1, MAX_NVFP4_MLA_SELECTED_ROWS // int(topk))
            for start in range(0, int(q_len), chunk_rows):
                self.get_chunk_sched_meta(
                    min(chunk_rows, int(q_len) - start),
                    int(padded_heads),
                    int(topk),
                )

    def get_chunk_sched_meta(
        self,
        chunk_q_len: int,
        padded_heads: int,
        topk: int,
    ):
        # With cache_seqlens=None, num_heads_k=1, is_fp8_kvcache=True, scheduler
        # metadata depends solely on (chunk_q_len, padded_heads, topk) and is
        # immutable once initialized; never wipe it mid-forward across chunks.
        key = (chunk_q_len, padded_heads, topk)
        meta = self._chunk_sched_metas.get(key)
        if meta is None:
            meta, _ = get_mla_metadata(
                cache_seqlens=None,
                num_q_tokens_per_head_k=chunk_q_len * padded_heads,
                topk=topk,
                num_heads_q=padded_heads,
                num_heads_k=1,
                is_fp8_kvcache=True,
            )
            self._chunk_sched_metas[key] = meta
        return meta

    def _run_flash_mla_fp8(
        self,
        q: torch.Tensor,
        fp8_cache: torch.Tensor,
        indices: torch.Tensor,
        actual_heads: int,
        attn_sink: Optional[torch.Tensor],
    ) -> torch.Tensor:
        sched_meta = self.get_chunk_sched_meta(
            int(q.size(0)),
            int(q.size(1)),
            int(indices.size(1)),
        )
        sink_kwargs = {} if attn_sink is None else {"attn_sink": attn_sink}
        result, _ = flash_mla_with_kvcache(
            q=q.unsqueeze(0),
            k_cache=fp8_cache,
            block_table=None,
            head_dim_v=self.kv_lora_rank,
            cache_seqlens=None,
            tile_scheduler_metadata=sched_meta,
            is_fp8_kvcache=True,
            indices=indices.unsqueeze(0),
            softmax_scale=self.scale,
            **sink_kwargs,
        )
        return result.squeeze(0)[:, :actual_heads]

    def _run_flash_mla_bf16(
        self,
        q: torch.Tensor,
        bf16_kv: torch.Tensor,
        indices_2d: torch.Tensor,
        actual_heads: int,
        attn_sink: Optional[torch.Tensor],
    ) -> torch.Tensor:
        sink_kwargs = {} if attn_sink is None else {"attn_sink": attn_sink}
        out, _, _ = flash_mla_sparse_fwd(
            q,
            bf16_kv.unsqueeze(1),
            indices_2d.unsqueeze(1),
            self.scale,
            d_v=self.kv_lora_rank,
            **sink_kwargs,
        )
        return out[:, :actual_heads]

    def forward_selected(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        physical_indices: torch.Tensor,
        *,
        actual_heads: int,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode / selected-row path: transcode addressed rows to FP8 pages."""
        if q.size(0) == 0:
            return q.new_empty((0, actual_heads, self.kv_lora_rank))
        indices = _topk_2d(physical_indices)
        topk = int(indices.size(1))
        chunk_rows = max(1, MAX_NVFP4_MLA_SELECTED_ROWS // topk)
        # Every chunk gets its own scheduler metadata because the last chunk
        # may use a different query length.
        output = (
            q.new_empty((q.size(0), actual_heads, self.kv_lora_rank))
            if q.size(0) > chunk_rows
            else None
        )
        for start in range(0, q.size(0), chunk_rows):
            end = min(start + chunk_rows, q.size(0))
            fp8_cache, remapped = gather_selected_mla_fp8(
                kv,
                indices[start:end],
                deinterleave_rope=self.deinterleave_rope,
            )
            result = self._run_flash_mla_fp8(
                q[start:end],
                fp8_cache,
                remapped,
                actual_heads,
                attn_sink,
            )
            if output is None:
                return result
            output[start:end].copy_(result)
            del fp8_cache, remapped, result
        return output

    def forward_unique_paged(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk_2d: torch.Tensor,
        block_table: torch.Tensor,
        workspace_starts: torch.Tensor,
        kv_offsets: torch.Tensor,
        total_kv_len: int,
        *,
        actual_heads: int,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Prefill path: decode unique paged NVFP4 rows to BF16 and run sparse_fwd."""
        # Layer-local BF16 buffer mirrors SparseMlaFp8Op._forward_gather so the
        # CUDA caching allocator reuses Indexer logits storage without pinning.
        bf16_kv = transcode_paged_nvfp4_mla_to_bf16(
            kv,
            block_table,
            workspace_starts,
            total_kv_len,
            deinterleave_rope=self.deinterleave_rope,
        )
        remapped = offset_cp_topk(topk_2d, kv_offsets)
        return self._run_flash_mla_bf16(q, bf16_kv, remapped, actual_heads, attn_sink)

    def forward_flat_unique(
        self,
        q: torch.Tensor,
        packed_rows: torch.Tensor,
        physical_indices: torch.Tensor,
        *,
        actual_heads: int,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """CP sharded prefill path: decode dense [N, 1, 336] rows to BF16."""
        indices = _topk_2d(physical_indices)
        bf16_kv = transcode_flat_nvfp4_mla_to_bf16(
            packed_rows,
            deinterleave_rope=self.deinterleave_rope,
        )
        return self._run_flash_mla_bf16(q, bf16_kv, indices, actual_heads, attn_sink)
