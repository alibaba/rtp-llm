"""
Sparse MLA implementation for prefill and decode.

Three operators:
- SparseMlaOp:      BF16 KV cache → flash_mla_sparse_fwd
- SparseMlaFp8Op:   FP8 paged KV cache. Two paths controlled by USE_GATHER_PATH env:
    * USE_GATHER_PATH=1 (prefill): gather + upconvert FP8 → BF16 workspace,
      then flash_mla_sparse_fwd. ~1.7x faster than with_kvcache for large s_q.
    * Otherwise: flash_mla_with_kvcache directly on FP8 paged cache.
- SparseMlaNvfp4Op: NVFP4 paged KV cache:
    * Eager prefill (non-multi-token-decode): decode unique rows to BF16
      (with QAD FP8-group128 Q/DQ on kv_c) → flash_mla_sparse_fwd.
    * Decode / multi-token decode / CUDA graph: stage selected rows
      to 656B FP8 → flash_mla_with_kvcache.
"""

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    get_paged_mqa_logits_metadata,
    has_paged_mqa_logits_metadata,
)
from rtp_llm.models_py.modules.base.cuda.paged_mqa import paged_mqa_schedule_inputs
from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
    MlaKVCacheWriteOp,
)
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import MlaImplBase
from rtp_llm.models_py.triton_kernels.common.strided_slice_copy import (
    strided_slice_copy_,
)
from rtp_llm.models_py.triton_kernels.sparse_mla.block_index_to_global import (
    triton_convert_req_index_to_global_index,
)
from rtp_llm.models_py.triton_kernels.sparse_mla.fused_qk_rope_cat_cache_mla import (
    fused_qk_rope_cat_cache_mla,
    validate_mla_cache_device,
)
from rtp_llm.models_py.triton_kernels.sparse_mla.pad_query_heads import (
    maybe_pad_query_heads,
)
from rtp_llm.models_py.utils.fuse_config import fuse_kernels_enabled
from rtp_llm.ops import (
    AttentionConfigs,
    FMHAConfig,
    FMHAType,
    KvCacheDataType,
    ParallelismConfig,
)
from rtp_llm.ops.compute_ops import (
    KVCache,
    LayerKVCache,
    PyAttentionInputs,
    rtp_llm_ops,
)
from rtp_llm.utils.model_weight import W

from .rope_emb_new import NewMlaRotaryEmbeddingOp

# flash_mla requires CUDA >= 12.9. On unsupported envs the symbols stay None
# and any caller using sparse MLA will fail fast at use time.
flash_mla_sparse_fwd = None
flash_mla_with_kvcache = None
get_mla_metadata = None
try:
    cuda_ver = torch.version.cuda or ""
    _major, _minor = (int(x) for x in (cuda_ver.split(".") + ["0", "0"])[:2])
    if (_major, _minor) >= (12, 9):
        from flash_mla import (
            flash_mla_sparse_fwd,
            flash_mla_with_kvcache,
            get_mla_metadata,
        )
except (ImportError, AttributeError, ValueError) as _e:
    logging.warning(f"flash_mla not available: {_e}. Requires CUDA >= 12.9")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _topk_2d(topk_indices: torch.Tensor) -> torch.Tensor:
    """[T, topk] or [T, h_kv, topk] -> [T, topk]. MLA always has h_kv=1."""
    return topk_indices if topk_indices.dim() == 2 else topk_indices[:, 0, :]


def _as_uint8(kv: torch.Tensor) -> torch.Tensor:
    """Reinterpret an FP8 tensor as uint8 (no-op if already uint8)."""
    return kv.view(torch.uint8) if kv.dtype != torch.uint8 else kv


def _is_multi_token_decode(attn_inputs: PyAttentionInputs) -> bool:
    return bool(getattr(attn_inputs, "is_target_verify", False)) or bool(
        getattr(attn_inputs, "is_draft_extend", False)
    )


def _allocate_prefill_fused_kv(
    total_kv_len: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    """Allocate the layer-local BF16 gather destination after Indexer."""
    return torch.empty((total_kv_len, width), dtype=torch.bfloat16, device=device)


def _fp8_sparse_padded_heads(num_heads: int) -> int:
    """Return the 64/128-head envelope accepted by FP8 sparse FlashMLA."""
    return 64 if num_heads <= 64 else 128


@dataclass
class _GatherWorkspace:
    """Metadata for the gather + sparse_fwd prefill path.

    plan() only records the layout. The large BF16 fused-KV tensor is allocated
    in forward(), after the indexer logits have gone out of scope, so the CUDA
    caching allocator can reuse that block instead of keeping both active.
    """

    workspace_starts: torch.Tensor  # [batch_size], int32, indptr[:-1]
    seq_lens: torch.Tensor  # [batch_size], int32, indptr diff
    total_kv_len: int
    batch_size: int


def _use_fp8_gather_path() -> bool:
    return os.environ.get("USE_GATHER_PATH", "0") == "1"


def _is_eager_prefill(
    attn_inputs: Optional[PyAttentionInputs], use_cuda_graph: bool
) -> bool:
    return (
        attn_inputs is not None
        and getattr(attn_inputs, "is_prefill", False)
        and not _is_multi_token_decode(attn_inputs)
        and not use_cuda_graph
    )


def _build_gather_workspace(
    mla_params: rtp_llm_ops.FlashInferMlaAttnParams,
    block_table: torch.Tensor,
    *,
    use_host: bool = False,
) -> Optional[_GatherWorkspace]:
    """Slice prefill_ragged_kv_len_indptr_d and record the gather layout.

    Returns None if total_kv_len == 0 (no prefill tokens).
    """
    batch_size = int(block_table.shape[0])
    indptr = mla_params.prefill_ragged_kv_len_indptr_d[: batch_size + 1]
    host_indptr = (
        getattr(mla_params, "prefill_ragged_kv_len_indptr_h", None)
        if use_host
        else None
    )
    if (
        isinstance(host_indptr, torch.Tensor)
        and host_indptr.device.type == "cpu"
        and host_indptr.ndim == 1
        and host_indptr.numel() >= batch_size + 1
    ):
        total_kv_len = int(host_indptr[batch_size].item())
    else:
        total_kv_len = int(indptr[batch_size].item())
    if total_kv_len == 0:
        return None
    return _GatherWorkspace(
        workspace_starts=indptr[:batch_size],
        seq_lens=indptr[1:] - indptr[:batch_size],
        total_kv_len=total_kv_len,
        batch_size=batch_size,
    )


# ---------------------------------------------------------------------------
# Shared base + non-CP BF16 sparse MLA operator
# ---------------------------------------------------------------------------


class _SparseMlaOpBase(object):
    """Shared parameters and head/sink padding for non-CP and CP sparse MLA ops."""

    # Sub-classes that consume KV in paged layout override this to True.
    expects_paged_kv: bool = False

    def __init__(
        self,
        num_heads: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        qk_nope_head_dim: int,
        page_size: int,
        softmax_extra_scale: float,
        top_k: int,
        parallelism_config: Optional[ParallelismConfig] = None,
    ):
        self.num_heads = num_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.token_per_block = page_size
        self.softmax_extra_scale = softmax_extra_scale
        self.scale = (self.qk_head_dim**-0.5) * softmax_extra_scale
        self.top_k = top_k

        # Filled by plan() each forward
        self.block_table: Optional[torch.Tensor] = None
        self.mla_params: Optional[rtp_llm_ops.FlashInferMlaAttnParams] = None

    def _pad_query_and_sink(
        self,
        q: torch.Tensor,
        attn_sink: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], int]:
        """Pad HY V4 TP-local heads to FlashMLA's 64/128-head ABI.

        Padded sinks are ``-inf`` so they add exactly zero to the softmax
        denominator. A zero sink would incorrectly create an extra exp(0).
        """
        actual_heads = q.size(1)
        if actual_heads > self.num_heads:
            raise ValueError(
                f"query has {actual_heads} heads but FlashMLA was planned for "
                f"{self.num_heads}"
            )
        if attn_sink is not None and attn_sink.numel() != actual_heads:
            raise ValueError(
                f"attention sink has {attn_sink.numel()} heads, expected {actual_heads}"
            )
        if attn_sink is not None and attn_sink.device != q.device:
            raise ValueError(
                "attention sink and query must be on the same device, got "
                f"{attn_sink.device} and {q.device}"
            )
        if actual_heads == self.num_heads:
            return q, attn_sink, actual_heads
        q_padded = (
            maybe_pad_query_heads(q, self.num_heads)
            if fuse_kernels_enabled()
            else None
        )
        if q_padded is None:
            q_padded = q.new_zeros((q.size(0), self.num_heads, q.size(2)))
            q_padded[:, :actual_heads].copy_(q)
        if attn_sink is not None:
            sink_padded = torch.full(
                (self.num_heads,),
                -torch.inf,
                dtype=torch.float32,
                device=attn_sink.device,
            )
            sink_padded[:actual_heads].copy_(attn_sink)
            attn_sink = sink_padded
        return q_padded, attn_sink, actual_heads


class SparseMlaOp(_SparseMlaOpBase):
    """Non-CP sparse MLA base and BF16 flat-KV operator."""

    def plan(
        self,
        mla_params: rtp_llm_ops.FlashInferMlaAttnParams,
        block_table: torch.Tensor,
        attn_inputs: Optional[PyAttentionInputs] = None,
    ) -> None:
        self.block_table = block_table
        self.mla_params = mla_params

    def _convert_topk_indices_to_global(
        self, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        """Request-local topk → physical positions in the flat paged cache.

        Returns [T, 1, topk]. h_kv=1 for MLA — heads share indices.
        """
        assert self.block_table is not None and self.mla_params is not None
        topk_2d = _topk_2d(topk_indices)
        topk = topk_2d.shape[1]
        assert topk == self.top_k, f"topk {topk} != top_k {self.top_k}"
        wide_tile = (
            topk_2d.shape[0] >= 128
            and topk % 512 == 0
            and os.environ.get("RTP_LLM_DSA_WIDE_INDEX_MAP", "1") != "0"
            and torch.cuda.get_device_capability(topk_2d.device)[0] == 10
        )
        global_2d = triton_convert_req_index_to_global_index(
            req_id=self.mla_params.batch_indice_d,
            block_table=self.block_table,
            # REBASE CONFLICT CONTEXT(e2e00e570): source branch passed
            # `token_indices=topk_2d, BLOCK_SIZE=self.token_per_block`; new
            # base renamed the kernel parameters to separate block-table tokens
            # from physical cache entries. Keep the new API and the source
            # branch's 2D topk normalization.
            token_indices=topk_2d,
            TOKENS_PER_BLOCK_FOR_BLOCK_TABLE=self.token_per_block,
            ENTRIES_PER_BLOCK=self.token_per_block,
            NUM_TOPK_TOKENS=topk,
            BLOCK_N=min(512 if wide_tile else 128, topk),
            HAS_PREFILL_WORKSPACE=False,
        )
        return global_2d.unsqueeze(1)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk_indices: torch.Tensor,
        kv_scale: Optional[torch.Tensor] = None,
        layer_id: int = 0,
        physical_indices: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """q: [T, H, qk_head_dim], kv: [total_kv_len, 1, kv_lora_rank+rope].

        Returns [T, H, kv_lora_rank].
        """
        q, attn_sink, actual_heads = self._pad_query_and_sink(q, attn_sink)
        global_indices = (
            self._convert_topk_indices_to_global(topk_indices)
            if physical_indices is None
            else physical_indices
        )
        sink_kwargs = {} if attn_sink is None else {"attn_sink": attn_sink}
        out, _, _ = flash_mla_sparse_fwd(
            q,
            kv,
            global_indices,
            self.scale,
            d_v=self.kv_lora_rank,
            **sink_kwargs,
        )
        return out[:, :actual_heads]


# ---------------------------------------------------------------------------
# FP8 sparse MLA operator (gather path + with_kvcache fallback)
# ---------------------------------------------------------------------------


class SparseMlaFp8DecodeParams(object):
    """Wraps the (sched_meta, num_splits) returned by get_mla_metadata.

    Kept as a plain class (not a dataclass) for backwards compatibility — the
    CP variant in flashmla_sparse_cp_impl.py imports this name.
    """

    def __init__(self, tile_scheduler_metadata, num_splits):
        self.tile_scheduler_metadata = tile_scheduler_metadata
        self.num_splits = num_splits


class SparseMlaFp8Op(SparseMlaOp):
    """FP8 sparse MLA. See module docstring for path selection."""

    expects_paged_kv = True

    def __init__(
        self,
        *args,
        use_cuda_graph: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.use_cuda_graph = use_cuda_graph
        # Gather workspace (None when path is disabled / no work to do)
        self._gather: Optional[_GatherWorkspace] = None
        # In CUDA graph mode the captured kernels keep the scheduler storage
        # address. Replacing this object during replay leaves the graph with a
        # dangling/stale pointer, so plan() must refresh it in place.
        self._sched_meta = None
        self._sched_meta_key = None

    def _reset_sched_meta(self, num_q_tokens_per_head_k: int) -> None:
        key = (
            int(num_q_tokens_per_head_k),
            int(self.top_k),
            int(self.num_heads),
            1,
            True,
        )
        if self._sched_meta is None or (
            not self.use_cuda_graph and self._sched_meta_key != key
        ):
            self._sched_meta, _ = get_mla_metadata(
                cache_seqlens=None,
                num_q_tokens_per_head_k=num_q_tokens_per_head_k,
                topk=self.top_k,
                num_heads_q=self.num_heads,
                num_heads_k=1,
                is_fp8_kvcache=True,
            )
            self._sched_meta_key = key
        elif self.use_cuda_graph and self._sched_meta_key != key:
            raise ValueError(
                "Sparse MLA FP8 CUDA graph replay changed scheduler shape: "
                f"captured={self._sched_meta_key}, current={key}"
            )

        if (
            self.use_cuda_graph
            and self._sched_meta_key == key
            and getattr(self._sched_meta, "tile_scheduler_metadata", None) is not None
            and getattr(self._sched_meta, "num_splits", None) is not None
        ):
            return

        self._sched_meta.tile_scheduler_metadata = None
        self._sched_meta.num_splits = None

    def plan(
        self,
        mla_params: rtp_llm_ops.FlashInferMlaAttnParams,
        block_table: torch.Tensor,
        attn_inputs: Optional[PyAttentionInputs] = None,
    ) -> None:
        super().plan(mla_params, block_table, attn_inputs)

        # get_mla_metadata returns an empty FlashMLASchedMeta; the kernel fills
        # it on first call, then reuses it for the rest of the forward.
        self._reset_sched_meta(int(mla_params.batch_indice_h.shape[0]) * self.num_heads)

        # Gather path: only for eager prefill, gated by env var.
        use_gather = _use_fp8_gather_path() and _is_eager_prefill(
            attn_inputs, self.use_cuda_graph
        )
        self._gather = (
            _build_gather_workspace(mla_params, block_table) if use_gather else None
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk_indices: torch.Tensor,
        kv_scale: Optional[torch.Tensor] = None,
        layer_id: int = 0,
        physical_indices: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._gather is not None and physical_indices is None:
            return self._forward_gather(q, kv, topk_indices, attn_sink)
        return self._forward_with_kvcache(
            q, kv, topk_indices, layer_id, physical_indices, attn_sink
        )

    def _forward_gather(
        self,
        q: torch.Tensor,
        kv_cache_fp8: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """gather + flash_mla_sparse_fwd (prefill fast path)."""
        q, attn_sink, actual_heads = self._pad_query_and_sink(q, attn_sink)
        ws = self._gather
        assert (
            ws is not None
            and self.mla_params is not None
            and self.block_table is not None
        )

        # Layer-local lifetime lets the caching allocator reuse indexer logits
        # storage. No synchronize/empty_cache is needed (or desirable).
        fused_kv = _allocate_prefill_fused_kv(
            ws.total_kv_len,
            self.kv_lora_rank + self.qk_rope_head_dim,
            self.block_table.device,
        )

        # Cache as uint8, drop head dim if present → [num_blocks, block_size, 656]
        src = _as_uint8(kv_cache_fp8)
        if src.ndim == 4:
            src = src.squeeze(2)

        # FP8 paged → BF16 contiguous workspace
        rtp_llm_ops.cp_gather_and_upconvert_fp8_kv_cache_v2(
            src,
            fused_kv,
            self.block_table.to(torch.int32),
            ws.seq_lens,
            ws.workspace_starts,
            ws.batch_size,
            ws.total_kv_len,
        )

        # Request-local topk → workspace offset (ws_starts[req] + local_pos)
        offsets = ws.workspace_starts[self.mla_params.batch_indice_d]
        topk_2d = _topk_2d(topk_indices)
        padding_mask = topk_2d < 0
        raw_global = topk_2d + offsets.unsqueeze(1)
        global_indices = raw_global.masked_fill(padding_mask, -1).unsqueeze(1)

        sink_kwargs = {} if attn_sink is None else {"attn_sink": attn_sink}
        out, _, _ = flash_mla_sparse_fwd(
            q,
            fused_kv.unsqueeze(1),  # [total_kv_len, 1, dim]
            global_indices,
            self.scale,
            d_v=self.kv_lora_rank,
            **sink_kwargs,
        )
        return out[:, :actual_heads]

    def _forward_with_kvcache(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk_indices: torch.Tensor,
        layer_id: int = 0,
        physical_indices: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """flash_mla_with_kvcache directly on FP8 paged cache."""
        q, attn_sink, actual_heads = self._pad_query_and_sink(q, attn_sink)
        assert self._sched_meta is not None
        if layer_id == 0:
            self._sched_meta.tile_scheduler_metadata = None
            self._sched_meta.num_splits = None
        # Cache layout: (num_blocks, block_size, num_heads_k=1, dim)
        kv_cache = _as_uint8(kv)
        if kv_cache.ndim == 3:
            kv_cache = kv_cache.unsqueeze(-2)

        # Indices: [T, 1, topk] → [1, T, topk] (kernel expects batched layout)
        global_indices = (
            (
                self._convert_topk_indices_to_global(topk_indices)
                if physical_indices is None
                else physical_indices
            )
            .squeeze(1)
            .unsqueeze(0)
        )

        sink_kwargs = {} if attn_sink is None else {"attn_sink": attn_sink}
        attn_out, _ = flash_mla_with_kvcache(
            q=q.unsqueeze(0),
            k_cache=kv_cache,
            block_table=self.block_table,
            head_dim_v=self.kv_lora_rank,
            cache_seqlens=None,
            tile_scheduler_metadata=self._sched_meta,
            num_splits=None,
            is_fp8_kvcache=True,
            indices=global_indices,
            softmax_scale=self.scale,
            **sink_kwargs,
        )
        return attn_out.squeeze(0)[:, :actual_heads]


# ---------------------------------------------------------------------------
# NVFP4 sparse MLA operator (BF16 sparse_fwd prefill + FP8 with_kvcache decode)
# ---------------------------------------------------------------------------


MAX_NVFP4_MLA_SELECTED_ROWS = 128 * 1024


def _nvfp4_get_chunk_sched_meta(
    chunk_metas: Dict[tuple[int, int, int], object],
    chunk_q_len: int,
    padded_heads: int,
    topk: int,
):
    # With cache_seqlens=None, num_heads_k=1, is_fp8_kvcache=True, scheduler
    # metadata depends solely on (chunk_q_len, padded_heads, topk) and is
    # immutable once initialized; never wipe it mid-forward across chunks.
    key = (chunk_q_len, padded_heads, topk)
    meta = chunk_metas.get(key)
    if meta is None:
        meta, _ = get_mla_metadata(
            cache_seqlens=None,
            num_q_tokens_per_head_k=chunk_q_len * padded_heads,
            topk=topk,
            num_heads_q=padded_heads,
            num_heads_k=1,
            is_fp8_kvcache=True,
        )
        chunk_metas[key] = meta
    return meta


def _nvfp4_validate_graph_shape(op, q_len: int) -> None:
    graph_shape = (int(q_len), int(op.num_heads), int(op.top_k))
    if op._graph_sched_shape is None:
        op._graph_sched_shape = graph_shape
    elif op._graph_sched_shape != graph_shape:
        raise ValueError(
            "NVFP4 sparse MLA CUDA graph replay changed scheduler shape: "
            f"captured={op._graph_sched_shape}, current={graph_shape}"
        )
    chunk_rows = max(1, MAX_NVFP4_MLA_SELECTED_ROWS // int(op.top_k))
    for start in range(0, int(q_len), chunk_rows):
        _nvfp4_get_chunk_sched_meta(
            op._chunk_sched_metas,
            min(chunk_rows, int(q_len) - start),
            int(op.num_heads),
            int(op.top_k),
        )


def _nvfp4_forward_selected(
    op,
    q: torch.Tensor,
    kv: torch.Tensor,
    physical_indices: torch.Tensor,
    attn_sink: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Decode / CUDA-graph path: stage selected NVFP4 rows to 656B FP8 pages."""
    from . import nvfp4_mla_cache

    q_pad, sink_pad, actual_heads = op._pad_query_and_sink(q, attn_sink)
    indices = _topk_2d(physical_indices)
    chunk_rows = max(1, MAX_NVFP4_MLA_SELECTED_ROWS // int(indices.size(1)))
    sink_kwargs = {} if sink_pad is None else {"attn_sink": sink_pad}

    def run_chunk(q_chunk: torch.Tensor, idx_chunk: torch.Tensor) -> torch.Tensor:
        fp8_cache, remapped = nvfp4_mla_cache.gather_selected_mla_fp8(
            kv,
            idx_chunk,
            deinterleave_rope=op.deinterleave_rope,
        )
        sched_meta = _nvfp4_get_chunk_sched_meta(
            op._chunk_sched_metas,
            int(q_chunk.size(0)),
            int(q_chunk.size(1)),
            int(idx_chunk.size(1)),
        )
        result, _ = flash_mla_with_kvcache(
            q=q_chunk.unsqueeze(0),
            k_cache=fp8_cache,
            block_table=None,
            head_dim_v=op.kv_lora_rank,
            cache_seqlens=None,
            tile_scheduler_metadata=sched_meta,
            is_fp8_kvcache=True,
            indices=remapped.unsqueeze(0),
            softmax_scale=op.scale,
            **sink_kwargs,
        )
        return result.squeeze(0)[:, :actual_heads]

    if q_pad.size(0) <= chunk_rows:
        return run_chunk(q_pad, indices)
    output = q_pad.new_empty((q_pad.size(0), actual_heads, op.kv_lora_rank))
    for start in range(0, q_pad.size(0), chunk_rows):
        end = min(start + chunk_rows, q_pad.size(0))
        output[start:end].copy_(run_chunk(q_pad[start:end], indices[start:end]))
    return output


class SparseMlaNvfp4Op(SparseMlaOp):
    """NVFP4 paged KV cache operator.

    - Eager prefill (non-multi-token-decode): decodes unique KV rows once into
      BF16 ``[N, 576]`` (with QAD FP8-group128 Q/DQ on ``kv_c``) and runs
      ``flash_mla_sparse_fwd``.
    - Decode, multi-token decode, CUDA graph, or caller-supplied
      ``physical_indices``: stages selected rows to 656B FP8 and runs
      ``flash_mla_with_kvcache(is_fp8_kvcache=True)``.
    """

    expects_paged_kv = True

    def __init__(
        self,
        *args,
        use_cuda_graph: bool = False,
        deinterleave_rope: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.use_cuda_graph = use_cuda_graph
        self._gather: Optional[_GatherWorkspace] = None
        self.deinterleave_rope = deinterleave_rope
        self._chunk_sched_metas: Dict[tuple[int, int, int], object] = {}
        self._graph_sched_shape: Optional[tuple[int, int, int]] = None

    def plan(
        self,
        mla_params: rtp_llm_ops.FlashInferMlaAttnParams,
        block_table: torch.Tensor,
        attn_inputs: Optional[PyAttentionInputs] = None,
    ) -> None:
        super().plan(mla_params, block_table, attn_inputs)
        if self.use_cuda_graph:
            _nvfp4_validate_graph_shape(self, int(mla_params.batch_indice_h.shape[0]))
        self._gather = (
            _build_gather_workspace(mla_params, block_table)
            if _is_eager_prefill(attn_inputs, self.use_cuda_graph)
            else None
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk_indices: torch.Tensor,
        kv_scale: Optional[torch.Tensor] = None,
        layer_id: int = 0,
        physical_indices: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if physical_indices is None and self._gather is not None:
            return self._forward_unique_paged(
                q,
                kv,
                _topk_2d(topk_indices),
                self.mla_params.batch_indice_d,
                self._gather,
                attn_sink,
            )
        if physical_indices is None:
            physical_indices = self._convert_topk_indices_to_global(topk_indices)
        return _nvfp4_forward_selected(self, q, kv, physical_indices, attn_sink)

    def _forward_unique_paged(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk_2d: torch.Tensor,
        req_ids: torch.Tensor,
        ws: _GatherWorkspace,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from .cp_topk_offsets_triton import offset_cp_topk
        from .nvfp4_mla_cache import transcode_paged_nvfp4_mla_to_bf16

        q, attn_sink, actual_heads = self._pad_query_and_sink(q, attn_sink)
        assert self.block_table is not None
        # Layer-local BF16 buffer mirrors SparseMlaFp8Op._forward_gather so the
        # CUDA caching allocator reuses Indexer logits storage without pinning.
        bf16_kv = transcode_paged_nvfp4_mla_to_bf16(
            kv,
            self.block_table,
            ws.workspace_starts,
            ws.total_kv_len,
            deinterleave_rope=self.deinterleave_rope,
        )
        remapped = offset_cp_topk(topk_2d, ws.workspace_starts[req_ids])
        sink_kwargs = {} if attn_sink is None else {"attn_sink": attn_sink}
        out, _, _ = flash_mla_sparse_fwd(
            q,
            bf16_kv.unsqueeze(1),
            remapped.unsqueeze(1),
            self.scale,
            d_v=self.kv_lora_rank,
            **sink_kwargs,
        )
        return out[:, :actual_heads]


# ---------------------------------------------------------------------------
# MLA layer wrapper: RoPE + KV write + input/output BMM + the operator above
# ---------------------------------------------------------------------------


class SparseMlaImpl(MlaImplBase):
    """Wraps a SparseMlaOp / SparseMlaFp8Op / SparseMlaNvfp4Op with rope, KV write, and absorbed BMMs."""

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        weights: List[Dict[str, torch.Tensor]],
        cos_sin_cache: torch.Tensor,
        fmha_config: Optional[FMHAConfig] = None,
        use_trt_fmha: bool = False,
        quant_config: Optional[object] = None,
        max_seq_len: int = 0,
        is_cuda_graph: bool = False,
        parallelism_config: Optional[ParallelismConfig] = None,
        fmha_impl: Optional[type] = None,
    ) -> None:
        super().__init__(
            attn_configs=attn_configs,
            attn_inputs=attn_inputs,
            weights=weights,
            cos_sin_cache=cos_sin_cache,
            fmha_config=fmha_config,
            use_trt_fmha=use_trt_fmha,
            quant_config=quant_config,
            max_seq_len=max_seq_len,
            is_cuda_graph=is_cuda_graph,
            parallelism_config=parallelism_config,
        )
        self.seq_size_per_block = attn_configs.kernel_tokens_per_block
        self.num_heads = attn_configs.head_num
        self.kv_lora_rank = attn_configs.kv_lora_rank
        self.rope_head_dim = attn_configs.rope_head_dim
        self.nope_head_dim = attn_configs.nope_head_dim
        self.is_prefill = attn_inputs.is_prefill
        self.parallelism_config = parallelism_config

        self.use_nvfp4_cache = attn_configs.kv_cache_dtype == KvCacheDataType.NVFP4
        # Pick the right op class
        if fmha_impl is not None:
            op_cls = fmha_impl
        elif attn_configs.kv_cache_dtype == KvCacheDataType.BASE:
            op_cls = SparseMlaOp
        elif attn_configs.kv_cache_dtype == KvCacheDataType.FP8:
            op_cls = SparseMlaFp8Op
        elif self.use_nvfp4_cache:
            op_cls = SparseMlaNvfp4Op
        else:
            raise ValueError(
                f"Unsupported kv_cache_dtype: {attn_configs.kv_cache_dtype}"
            )
        op_kwargs = {"parallelism_config": parallelism_config}
        if op_cls.expects_paged_kv:
            op_kwargs["use_cuda_graph"] = is_cuda_graph
        deinterleave_rope = not attn_configs.rope_config.is_neox_style
        if self.use_nvfp4_cache:
            op_kwargs["deinterleave_rope"] = deinterleave_rope
        has_hy4_sink = any(W.hy4_attn_sink in layer for layer in weights)
        kernel_num_heads = attn_configs.head_num
        if has_hy4_sink:
            # HY4's SM100 FlashMLA wheel has native h64/d576/sink kernels.
            # Avoid the compatibility h128 lanes; the h64 specialization is
            # mathematically equivalent within BF16 rounding error.
            kernel_num_heads = _fp8_sparse_padded_heads(kernel_num_heads)
        self.fmha_impl: _SparseMlaOpBase = op_cls(
            kernel_num_heads,
            attn_configs.kv_lora_rank,
            attn_configs.rope_head_dim,
            attn_configs.nope_head_dim,
            attn_configs.kernel_tokens_per_block,
            attn_configs.softmax_extra_scale,
            attn_configs.indexer_topk,
            **op_kwargs,
        )

        self.rope_impl = NewMlaRotaryEmbeddingOp(
            cos_sin_cache=cos_sin_cache,
            is_neox_style=self.attn_configs.rope_config.is_neox_style,
        )
        self.kv_cache_write_op = MlaKVCacheWriteOp(
            kv_cache_dtype=attn_configs.kv_cache_dtype,
            deinterleave_rope=deinterleave_rope,
        )

        self._fuse_qk_rope_cat_cache_mla = (
            not self.use_nvfp4_cache and fuse_kernels_enabled()
        )
        self._kv_cache_type = self.kv_cache_write_op.kv_cache_type
        self._cos_sin_cache = cos_sin_cache
        self._is_neox_style = attn_configs.rope_config.is_neox_style
        self._cuda_dag_indexer_metadata = None

        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

        # create_params is a hook subclasses (e.g. SparseMlaCpImpl) override
        # to attach CP-specific state after the base prepare(). Keep the call
        # — do not inline.
        self.create_params(attn_inputs)

    def create_params(self, attn_inputs: PyAttentionInputs) -> None:
        """Allocate fmha_params and run the first prepare(). Override hook."""
        self.fmha_params = rtp_llm_ops.SparseMlaParams()
        self.rope_params = self.fmha_params
        self.prepare(attn_inputs)
        if self.is_cuda_graph:
            # Warmup and capture share dummy block tables. Disable their writes;
            # prepare_cuda_graph restores live slots in this buffer before replay.
            self.fmha_params.slot_mapping.fill_(-1)

    def _refresh_paged_mqa_schedule_metadata(
        self, attn_inputs: PyAttentionInputs, forbid_realloc: bool
    ) -> None:
        """Refresh DeepGEMM paged-MQA schedule metadata for graph replay.

        The target-verify DSA indexer uses the paged logits kernel even though
        the outer attention input is prefill-shaped. CUDA graph replay must keep
        the captured schedule tensor address stable, so replay updates it in
        place instead of replacing the tensor object.
        """
        if not (
            _is_multi_token_decode(attn_inputs)
            or not bool(getattr(attn_inputs, "is_prefill", False))
        ):
            return
        if not has_paged_mqa_logits_metadata():
            return

        if _is_multi_token_decode(attn_inputs):
            lengths = self.fmha_params.expanded_seq_lens
        else:
            lengths = self.fmha_params.kvlen_d
        if not isinstance(lengths, torch.Tensor) or lengths.numel() == 0:
            return
        lengths_2d, query_indices = paged_mqa_schedule_inputs(
            attn_inputs, self.fmha_params
        )
        new_schedule = get_paged_mqa_logits_metadata(
            lengths_2d,
            self.seq_size_per_block,
            query_indices=query_indices,
        )

        current = getattr(self.fmha_params, "schedule_metadata", None)
        has_current = False
        if isinstance(current, torch.Tensor):
            try:
                has_current = current.numel() > 0
            except RuntimeError:
                has_current = False
        if has_current:
            if tuple(current.shape) != tuple(new_schedule.shape):
                if forbid_realloc:
                    raise RuntimeError(
                        "Sparse MLA paged-MQA schedule metadata shape changed "
                        f"during CUDA graph replay: captured={tuple(current.shape)}, "
                        f"current={tuple(new_schedule.shape)}"
                    )
                self.fmha_params.schedule_metadata = new_schedule
            else:
                current.copy_(new_schedule)
        else:
            if forbid_realloc:
                raise RuntimeError(
                    "Sparse MLA paged-MQA schedule metadata was not captured before "
                    "CUDA graph replay"
                )
            self.fmha_params.schedule_metadata = new_schedule

    # -- Hooks expected by MlaImplBase --------------------------------------

    @staticmethod
    def fmha_type() -> FMHAType:
        return FMHAType.SPARSE_FLASHMLA

    @staticmethod
    def is_sparse() -> bool:
        return True

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        return (
            attn_configs.is_sparse
            and attn_configs.use_mla
            and attn_configs.kv_cache_dtype
            in (
                KvCacheDataType.BASE,
                KvCacheDataType.FP8,
                KvCacheDataType.NVFP4,
            )
        )

    def prepare(
        self, attn_inputs: PyAttentionInputs, forbid_realloc: bool = False
    ) -> None:
        """Refresh per-forward params + plan. forbid_realloc=True under cuda graph replay."""
        self.fmha_params.fill_params(
            attn_inputs, self.seq_size_per_block, forbid_realloc
        )
        self._refresh_paged_mqa_schedule_metadata(attn_inputs, forbid_realloc)
        block_table = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
        if not isinstance(block_table, torch.Tensor) or block_table.numel() == 0:
            block_table = attn_inputs.kv_cache_block_id_device
        self.fmha_impl.plan(
            self.fmha_params,
            block_table,
            attn_inputs=attn_inputs,
        )

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs) -> None:
        if (
            _is_multi_token_decode(attn_inputs)
            and self.fmha_impl.expects_paged_kv
            and attn_inputs.kv_cache_kernel_block_id_device is not None
            and self.fmha_params.multi_token_decode_total_tokens > 0
        ):
            block_table = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
            if not isinstance(block_table, torch.Tensor) or block_table.numel() == 0:
                block_table = attn_inputs.kv_cache_block_id_device
            self.fmha_params.fill_multi_token_decode_cuda_graph_params(
                attn_inputs.input_lengths,
                attn_inputs.prefix_lengths,
                block_table,
                self.seq_size_per_block,
            )
            self._refresh_paged_mqa_schedule_metadata(attn_inputs, forbid_realloc=True)
            self.fmha_impl.plan(self.fmha_params, block_table, attn_inputs=attn_inputs)
        # Decode fast path (draft model): SparseMlaImpl handles decode for sparse
        # configs because MlaFlashInferDecodeImpl rejects when is_sparse=True.
        # fillParams' 3 toHostContiguousI32 D2H syncs go away by delegating to
        # the device-only fillDecodeCudaGraphParams kernel.
        elif (
            not getattr(attn_inputs, "is_prefill", True)
            and isinstance(self.fmha_impl, SparseMlaOp)
            and attn_inputs.sequence_lengths_plus_1_d is not None
            and attn_inputs.kv_cache_kernel_block_id_device is not None
        ):
            block_table = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
            if not isinstance(block_table, torch.Tensor) or block_table.numel() == 0:
                block_table = attn_inputs.kv_cache_block_id_device
            self.fmha_params.fill_sparse_mla_decode_cuda_graph_params(
                attn_inputs.sequence_lengths_plus_1_d,
                block_table,
                self.seq_size_per_block,
            )
            self._refresh_paged_mqa_schedule_metadata(attn_inputs, forbid_realloc=True)
            self.fmha_impl.plan(self.fmha_params, block_table, attn_inputs=attn_inputs)
        elif (
            getattr(attn_inputs, "is_prefill", False)
            and not _is_multi_token_decode(attn_inputs)
            and self.fmha_impl.expects_paged_kv
            and attn_inputs.kv_cache_kernel_block_id_device is not None
            and self.fmha_params.prefill_tokens_per_batch > 0
        ):
            block_table = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
            if not isinstance(block_table, torch.Tensor) or block_table.numel() == 0:
                block_table = attn_inputs.kv_cache_block_id_device
            self.fmha_params.fill_target_verify_cuda_graph_params(
                attn_inputs.input_lengths,
                attn_inputs.prefix_lengths,
                block_table,
                self.seq_size_per_block,
            )
            self._refresh_paged_mqa_schedule_metadata(attn_inputs, forbid_realloc=True)
            self.fmha_impl.plan(self.fmha_params, block_table, attn_inputs=attn_inputs)
        else:
            self.prepare(attn_inputs, forbid_realloc=True)

        if self._cuda_dag_indexer_metadata is not None:
            self._cuda_dag_indexer_metadata.prepare()

    # -- BMMs ----------------------------------------------------------------

    def _apply_input_bmm(
        self,
        q: torch.Tensor,
        layer_id: int,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project q_nope @ W_kc to kv_lora_rank, assemble [T, H, kv_lora_rank|rope].

        q_pe is a strided view from torch.split — calling .contiguous() here would
        re-introduce the very copy the strided triton kernel is replacing.
        """
        q_nope, q_pe = q.view(
            -1, self.num_heads, self.nope_head_dim + self.rope_head_dim
        ).split([self.nope_head_dim, self.rope_head_dim], dim=-1)

        expected_shape = (
            q_nope.shape[0],
            self.num_heads,
            self.kv_lora_rank + self.rope_head_dim,
        )
        if out is None:
            q_transformed = torch.empty(
                expected_shape,
                dtype=q.dtype,
                device=q.device,
            )
        elif (
            tuple(out.shape) != expected_shape
            or out.dtype != q.dtype
            or out.device != q.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "SparseMLA input BMM out must be contiguous and match q: "
                f"expected shape/dtype/device={expected_shape}/{q.dtype}/{q.device}, "
                f"got {tuple(out.shape)}/{out.dtype}/{out.device}, "
                f"contiguous={out.is_contiguous()}"
            )
        else:
            q_transformed = out
        strided_slice_copy_(q_transformed, q_pe, self.kv_lora_rank)

        if q_nope.shape[0] > 0:
            k_weight = self.weights[layer_id][W.mla_kc]
            out_nope = q_transformed[..., : self.kv_lora_rank].transpose(0, 1)
            torch.bmm(q_nope.transpose(0, 1), k_weight, out=out_nope)  # type: ignore
        return q_transformed

    def _apply_output_bmm(
        self, attn_output: torch.Tensor, layer_id: int
    ) -> torch.Tensor:
        """Project [T, H, kv_lora_rank] @ W_vc → [T, H, v_head_dim].

        Allocates contiguous [T, H, V] and asks cuBLAS to write a transposed
        [H, T, V] view via strideC, eliminating a post-bmm .contiguous() copy.
        """
        v_weight = self.weights[layer_id][W.mla_vc]
        output = torch.empty(
            attn_output.shape[0],
            self.num_heads,
            v_weight.shape[-1],
            dtype=attn_output.dtype,
            device=attn_output.device,
        )
        torch.bmm(attn_output.transpose(0, 1), v_weight, out=output.transpose(0, 1))
        return output

    # -- Main forward --------------------------------------------------------

    def prefetch_kv(self, layer_id: int, topk_indices: torch.Tensor) -> None:
        working, group_layer = self.pinned_mla_groups[layer_id]
        if group_layer == 0:
            working.begin(self.fmha_impl._convert_topk_indices_to_global(topk_indices))

    def forward(
        self,
        q: torch.Tensor,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: Optional[KVCache],
        layer_id: int,
        topk_indices: Optional[torch.Tensor] = None,
        kv_prefetched: bool = False,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sparse MLA forward. q: [T, H, qk_head_dim], topk: [T, (H,) topk] (req-local).
        Returns [T, H, nope_head_dim]."""
        assert topk_indices is not None and kv_cache is not None

        working_entry = getattr(self, "pinned_mla_groups", {}).get(layer_id)
        cache_target = kv_cache
        write_slots = self.rope_params.slot_mapping
        if working_entry is not None:
            working, group_layer = working_entry
            if not kv_prefetched:
                self.prefetch_kv(layer_id, topk_indices)
            # Produce exactly the original cache bytes in a small GPU scratch
            # buffer while historical KV prefetch proceeds on its own stream.
            cache_target = LayerKVCache()
            cache_target.kv_cache_base = torch.empty(
                (q.shape[0], 1, kv_cache.kv_cache_base.shape[-1]),
                dtype=kv_cache.kv_cache_base.dtype,
                device=q.device,
            )
            write_slots = torch.arange(q.shape[0], dtype=torch.int64, device=q.device)

        validate_mla_cache_device(cache_target.kv_cache_base, q.device)

        # 1. RoPE on q_pe and k_pe; write KV to cache + optional store
        q_pe = q[:, :, self.nope_head_dim :]
        if self._fuse_qk_rope_cat_cache_mla and kv_cache is not None:
            fused_qk_rope_cat_cache_mla(
                q=q,
                compressed_kv=compressed_kv,
                k_pe=k_pe,
                kv_cache=cache_target.kv_cache_base,
                slot_mapping=write_slots,
                positions=self.rope_params.positions_d,
                cos_sin_cache=self._cos_sin_cache,
                kv_lora_rank=self.kv_lora_rank,
                rope_head_dim=self.rope_head_dim,
                is_neox_style=self._is_neox_style,
                kv_cache_type=self._kv_cache_type,
            )
        else:
            self.rope_impl.forward(q_pe, k_pe, self.rope_params)
            self.kv_cache_write_op.forward(
                compressed_kv,
                k_pe,
                cache_target,
                self.rope_params,
                slot_mapping_override=write_slots,
            )

        if working_entry is not None:
            # Q projection overlaps admission and H2D before joining prefetch.
            q_transformed = self._apply_input_bmm(q, layer_id)
            working.write(
                group_layer,
                self.rope_params.slot_mapping,
                cache_target.kv_cache_base.flatten(0, 1),
            )
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )
        if working_entry is None:
            q_transformed = self._apply_input_bmm(q, layer_id)

        # 3. Sparse attention. FP8 op consumes paged shape; BF16 op wants flat.
        kv_input = (
            working.resident[group_layer]
            if working_entry is not None
            else kv_cache.kv_cache_base
        )
        if not self.fmha_impl.expects_paged_kv:
            kv_input = kv_input.view(-1, 1, kv_input.size(-1))
        attention_kwargs = {}
        if working_entry is not None:
            attention_kwargs["physical_indices"] = working.physical_indices
        attn_output = self.fmha_impl.forward(
            q_transformed,
            kv_input,
            topk_indices,
            layer_id=layer_id,
            **attention_kwargs,
            **({"attn_sink": attn_sink} if attn_sink is not None else {}),
        )

        # 4. Project attention output via W_vc → final output
        return self._apply_output_bmm(attn_output, layer_id)
