"""
Sparse MLA implementation for prefill and decode.

Two operators:
- SparseMlaOp:    BF16 KV cache → flash_mla_sparse_fwd
- SparseMlaFp8Op: flash_mla_with_kvcache on an FP8 paged KV cache.
  Sharded context-parallel prefill can instead gather into BF16 for
  flash_mla_sparse_fwd when required by its cache layout.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

# flash_mla requires CUDA >= 12.9. On unsupported envs the symbols stay
# undefined and any caller using sparse MLA will fail fast at use time.
try:
    if torch.version.cuda:
        major, minor = map(int, torch.version.cuda.split(".")[:2])
        if (major, minor) >= (12, 9):
            from rtp_llm.models_py.utils.flash_mla_legacy import (
                flash_mla_sparse_fwd,
                flash_mla_with_kvcache,
                get_mla_metadata,
            )

            _FLASH_MLA_AVAILABLE = True
except (ImportError, AttributeError, ValueError) as e:
    logging.warning(f"flash_mla not available: {e}. Requires CUDA >= 12.9")

from rtp_llm.config.cuda_graph import GenerationPrefillCudaGraphUnsupportedBackend
from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm54_packed_attention import (
    Glm54PackedAttention,
    flashmla_bf16_bank,
    fresh_mla_indices,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.loop_swa_copy import (
    copy_staged_swa_rows,
    gather_swa_prefix_rows,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.loop_swa_mla import (
    PACKED_MLA_ROW_BYTES,
    LoopSwaPlan,
    shared_loop_swa_plan,
    view_loop_swa_pages,
)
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
    round_mla_query_to_unit_fp8_,
)
from rtp_llm.models_py.utils.arch import is_sm10x
from rtp_llm.models_py.utils.flash_mla_v32 import (
    load_v32_sparse_decode,
    run_v32_sparse_decode,
)
from rtp_llm.models_py.utils.fuse_config import fuse_kernels_enabled
from rtp_llm.ops import (
    AttentionConfigs,
    FMHAConfig,
    FMHAType,
    KvCacheDataType,
    ParallelismConfig,
)
from rtp_llm.ops.compute_ops import LayerKVCache, PyAttentionInputs, rtp_llm_ops
from rtp_llm.utils.model_weight import W

from .rope_emb_new import NewMlaRotaryEmbeddingOp

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _topk_2d(topk_indices: torch.Tensor) -> torch.Tensor:
    """[T, topk] or [T, h_kv, topk] → [T, topk]. MLA always has h_kv=1."""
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


# ---------------------------------------------------------------------------
# BF16 sparse MLA operator
# ---------------------------------------------------------------------------


class SparseMlaOp(object):
    """BF16 sparse MLA: flash_mla_sparse_fwd on a flat KV buffer."""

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

    # Sub-classes that consume KV in paged layout override this to True.
    expects_paged_kv: bool = False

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
        global_2d = triton_convert_req_index_to_global_index(
            req_id=self.mla_params.batch_indice_d,
            block_table=self.block_table,
            token_indices=topk_2d,
            TOKENS_PER_BLOCK_FOR_BLOCK_TABLE=self.token_per_block,
            ENTRIES_PER_BLOCK=self.token_per_block,
            NUM_TOPK_TOKENS=topk,
            BLOCK_N=min(128, topk),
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
    ) -> torch.Tensor:
        """q: [T, H, qk_head_dim], kv: [total_kv_len, 1, kv_lora_rank+rope].

        Returns [T, H, kv_lora_rank].
        """
        global_indices = (
            self._convert_topk_indices_to_global(topk_indices)
            if physical_indices is None
            else physical_indices
        )
        out, _, _ = flash_mla_sparse_fwd(
            q, kv, global_indices, self.scale, d_v=self.kv_lora_rank
        )
        return out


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


class SparseMlaFp8Op(SparseMlaOp):
    """FP8 sparse MLA. See module docstring for path selection."""

    expects_paged_kv = True
    glm54_v32_decode = None
    glm54_packed_attention = None
    glm54_fresh_prefill = False

    def __init__(self, *args, **kwargs):
        self.use_cuda_graph = bool(kwargs.pop("use_cuda_graph", False))
        self._deterministic_decode = bool(kwargs.pop("deterministic_decode", False))
        super().__init__(*args, **kwargs)
        # In CUDA graph mode the captured kernels keep the scheduler storage
        # address. Replacing this object during replay leaves the graph with a
        # dangling/stale pointer, so plan() must refresh it in place.
        self._sched_meta = None
        self._sched_meta_key = None
        self._decode_phase = False
        self._chunk_sched_meta = {}
        # Gather workspace (None when path is disabled / no work to do)
        self._gather: Optional[_GatherWorkspace] = None

    def _reset_sched_meta(self, num_q_tokens_per_head_k: int) -> None:
        key = (
            int(num_q_tokens_per_head_k),
            self._decode_phase,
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
        self._decode_phase = (
            attn_inputs is None
            or not attn_inputs.is_prefill
            or _is_multi_token_decode(attn_inputs)
        )

        if self.glm54_packed_attention is not None:
            self.glm54_fresh_prefill = False
            if not self._decode_phase:
                if self.use_cuda_graph:
                    raise GenerationPrefillCudaGraphUnsupportedBackend(
                        "GLM5.4 packed attention uses eager ordinary Prefill"
                    )
                self.glm54_fresh_prefill = not bool(attn_inputs.prefix_lengths.any())
            return

        # get_mla_metadata returns an empty FlashMLASchedMeta; the kernel fills
        # it on first call, then reuses it for the rest of the forward.
        self._reset_sched_meta(int(mla_params.batch_indice_h.shape[0]) * self.num_heads)

        # Replicated caches use paged attention directly. Sharded CP caches
        # override this choice when their layout requires gathering.
        self._gather = None

    def _build_gather_workspace(self) -> Optional[_GatherWorkspace]:
        """Slice the prefill indptr and record the gather layout.

        prefill_ragged_kv_len_indptr_d = [0, kv_len_0, kv_len_0+kv_len_1, ...].
        The buffer can be longer than the actual batch, hence the [:batch+1] slice.
        Returns None if total_kv_len == 0 (no prefill tokens).
        """
        assert self.mla_params is not None and self.block_table is not None
        batch_size = int(self.block_table.shape[0])
        indptr = self.mla_params.prefill_ragged_kv_len_indptr_d[: batch_size + 1]
        total_kv_len = int(indptr[batch_size].item())
        if total_kv_len == 0:
            return None
        return _GatherWorkspace(
            workspace_starts=indptr[:batch_size],
            seq_lens=indptr[1:] - indptr[:batch_size],
            total_kv_len=total_kv_len,
            batch_size=batch_size,
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk_indices: torch.Tensor,
        kv_scale: Optional[torch.Tensor] = None,
        layer_id: int = 0,
        physical_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.glm54_packed_attention is not None:
            slots = (
                self._convert_topk_indices_to_global(topk_indices)
                if physical_indices is None
                else physical_indices
            )
            return self.glm54_packed_attention.attend(
                q, kv, _topk_2d(slots), self.scale, decode_phase=self._decode_phase
            )
        if self._gather is not None:
            if physical_indices is not None:
                raise RuntimeError("decode working set cannot use the prefill gather")
            return self._forward_gather(q, kv, topk_indices)
        return self._forward_with_kvcache(
            q, kv, topk_indices, layer_id, physical_indices
        )

    def _forward_gather(
        self,
        q: torch.Tensor,
        kv_cache_fp8: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        """gather + flash_mla_sparse_fwd (prefill fast path)."""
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

        out, _, _ = flash_mla_sparse_fwd(
            q,
            fused_kv.unsqueeze(1),  # [total_kv_len, 1, dim]
            global_indices,
            self.scale,
            d_v=self.kv_lora_rank,
        )
        return out

    def _forward_with_kvcache(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk_indices: torch.Tensor,
        layer_id: int = 0,
        physical_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """flash_mla_with_kvcache directly on FP8 paged cache."""
        assert self._sched_meta is not None
        if layer_id == 0:
            self._sched_meta.tile_scheduler_metadata = None
            self._sched_meta.num_splits = None
            for meta in self._chunk_sched_meta.values():
                meta.tile_scheduler_metadata = None
                meta.num_splits = None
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

        if q.shape[0] == 0:
            return q.new_empty((0, q.shape[1], self.kv_lora_rank))

        # Bound decode query width to keep FlashMLA's BF16 rounding consistent
        # with small batches; even one ULP can change sparse routing.
        chunk_size = (
            1 if self._deterministic_decode and self._decode_phase else q.shape[0]
        )
        outputs = []
        for begin in range(0, q.shape[0], chunk_size):
            end = min(begin + chunk_size, q.shape[0])
            meta = self._sched_meta
            if chunk_size < q.shape[0]:
                size = end - begin
                if size not in self._chunk_sched_meta:
                    self._chunk_sched_meta[size] = get_mla_metadata()[0]
                meta = self._chunk_sched_meta[size]
            q_chunk = q[begin:end].unsqueeze(0)
            indices = global_indices[:, begin:end]
            if self.glm54_v32_decode is not None:
                output = run_v32_sparse_decode(
                    self.glm54_v32_decode,
                    q_chunk,
                    kv_cache,
                    indices,
                    meta,
                    self.kv_lora_rank,
                    self.scale,
                )
            else:
                output, _ = flash_mla_with_kvcache(
                    q=q_chunk,
                    k_cache=kv_cache,
                    block_table=self.block_table,
                    head_dim_v=self.kv_lora_rank,
                    cache_seqlens=None,
                    tile_scheduler_metadata=meta,
                    num_splits=None,
                    is_fp8_kvcache=True,
                    indices=indices,
                    softmax_scale=self.scale,
                )
            outputs.append(output.squeeze(0))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


# ---------------------------------------------------------------------------
# MLA layer wrapper: RoPE + KV write + input/output BMM + the operator above
# ---------------------------------------------------------------------------


class SparseMlaImpl(MlaImplBase):
    """Wraps a SparseMlaOp / SparseMlaFp8Op with rope, KV write, and absorbed BMMs."""

    _indexer_native_mtp = True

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

        # Pick the right op class
        if fmha_impl is not None:
            op_cls = fmha_impl
        elif attn_configs.kv_cache_dtype == KvCacheDataType.BASE:
            op_cls = SparseMlaOp
        elif attn_configs.kv_cache_dtype == KvCacheDataType.FP8:
            op_cls = SparseMlaFp8Op
        else:
            raise ValueError(
                f"Unsupported kv_cache_dtype: {attn_configs.kv_cache_dtype}"
            )
        op_kwargs = {"parallelism_config": parallelism_config}
        if issubclass(op_cls, SparseMlaFp8Op):
            op_kwargs["use_cuda_graph"] = is_cuda_graph
            op_kwargs["deterministic_decode"] = bool(
                getattr(fmha_config, "deterministic_gemm", False)
            )
        self.fmha_impl: SparseMlaOp = op_cls(
            attn_configs.head_num,
            attn_configs.kv_lora_rank,
            attn_configs.rope_head_dim,
            attn_configs.nope_head_dim,
            attn_configs.kernel_tokens_per_block,
            attn_configs.softmax_extra_scale,
            attn_configs.indexer_topk,
            **op_kwargs,
        )
        if (
            isinstance(self.fmha_impl, SparseMlaFp8Op)
            and getattr(attn_configs, "mla_fp8_glm54_v32_scales", False)
        ):
            self.fmha_impl.glm54_v32_decode = load_v32_sparse_decode(
                self.num_heads
            )

        if getattr(attn_configs, "mla_fp8_glm54_packed_sparse", False):
            if not isinstance(self.fmha_impl, SparseMlaFp8Op):
                raise ValueError("GLM5.4 packed attention requires FP8 MLA KV on workers")
            if not is_sm10x() or self.num_heads != 64 or attn_configs.indexer_topk != 2048:
                raise ValueError("GLM5.4 packed attention requires SM10x, 64 local heads and TopK 2048")
            self.fmha_impl.glm54_packed_attention = Glm54PackedAttention()
        self.rope_impl = NewMlaRotaryEmbeddingOp(
            cos_sin_cache=cos_sin_cache,
            is_neox_style=self.attn_configs.rope_config.is_neox_style,
        )
        self.kv_cache_write_op = MlaKVCacheWriteOp(
            kv_cache_dtype=attn_configs.kv_cache_dtype,
            power_of_two_scales=attn_configs.mla_fp8_power_of_two_scales,
            unit_fp8_scales=attn_configs.mla_fp8_glm54_unit_scales,
        )

        self._fuse_qk_rope_cat_cache_mla = fuse_kernels_enabled()
        self._kv_cache_type = (
            "fp8_ds_mla"
            if attn_configs.kv_cache_dtype == KvCacheDataType.FP8
            else "auto"
        )
        self._cos_sin_cache = cos_sin_cache
        self._is_neox_style = attn_configs.rope_config.is_neox_style
        self._cuda_dag_indexer_metadata = None
        self._loop_bank_sched_meta = {}

        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

        # create_params is a hook subclasses (e.g. SparseMlaCpImpl) override
        # to attach CP-specific state after the base prepare(). Keep the call
        # — do not inline.
        self._indexer_native_mtp = fmha_config is None or fmha_config.indexer_native_mtp
        self.create_params(attn_inputs)

    def configure_glm_mrope(self, sections, attn_inputs):
        from .glm_mrope import GlmMropeRows

        self.glm_mrope = GlmMropeRows(self._cos_sin_cache, sections)
        self.rope_impl.glm_mrope = self.glm_mrope
        self._refresh_glm_mrope(attn_inputs)

    def _refresh_glm_mrope(self, attn_inputs, forbid_realloc=False):
        context = getattr(self, "glm_mrope", None)
        if context is None:
            return
        from .glm_mrope import normalize_glm_position_rows

        scalar_positions = getattr(self.fmha_impl, "full_rope_pos_ids", None)
        if scalar_positions is None:
            scalar_positions = self.fmha_params.positions_d
        positions = normalize_glm_position_rows(
            attn_inputs.combo_position_ids, scalar_positions
        )
        context.prepare(positions, forbid_realloc=forbid_realloc)

    def configure_fusion(self, hw_kernel_config) -> None:
        """Use the same resolved fusion policy as the model's MLA/Indexer layers."""
        self._fuse_qk_rope_cat_cache_mla = fuse_kernels_enabled(hw_kernel_config)

    def create_params(self, attn_inputs: PyAttentionInputs) -> None:
        """Allocate fmha_params and run the first prepare(). Override hook."""
        self.fmha_params = rtp_llm_ops.SparseMlaParams()
        self.rope_params = self.fmha_params
        self.prepare(attn_inputs)

    def _refresh_paged_mqa_schedule_metadata(
        self, attn_inputs: PyAttentionInputs, forbid_realloc: bool
    ) -> None:
        """Refresh DeepGEMM paged-MQA schedule metadata for graph replay.

        The target-verify DSA indexer uses the paged logits kernel even though
        the outer attention input is prefill-shaped. CUDA graph replay must keep
        the captured schedule tensor address stable, so replay updates it in
        place instead of replacing the tensor object.
        """
        # Other architectures use the legacy/shape-probing indexer entry.
        if not is_sm10x():
            return
        if not (
            _is_multi_token_decode(attn_inputs)
            or not bool(getattr(attn_inputs, "is_prefill", False))
        ):
            return
        try:
            import deep_gemm
        except Exception:
            return
        if not hasattr(deep_gemm, "get_paged_mqa_logits_metadata"):
            return

        if _is_multi_token_decode(attn_inputs):
            lengths = self.fmha_params.expanded_seq_lens
        else:
            lengths = self.fmha_params.kvlen_d
        if not isinstance(lengths, torch.Tensor) or lengths.numel() == 0:
            return
        from rtp_llm.models_py.modules.base.cuda.indexer_op import (
            _get_paged_mqa_logits_metadata_compat,
            _paged_mqa_context_lens_dim,
            _physical_block_table,
        )

        if not forbid_realloc:
            next_n = 1
            host = attn_inputs.input_lengths
            if (
                self._indexer_native_mtp
                and _paged_mqa_context_lens_dim == 2
                and _is_multi_token_decode(attn_inputs)
                and isinstance(host, torch.Tensor)
                and host.numel() > 0
            ):
                width, remainder = divmod(lengths.numel(), host.numel())
                fixed = attn_inputs.uniform_verify_lengths
                # Draft-extend capture can replay with ragged request lengths.
                allow = not attn_inputs.is_cuda_graph or attn_inputs.is_target_verify
                block_table = _physical_block_table(attn_inputs)
                if (
                    allow
                    and block_table.shape[0] == host.numel()
                    and width > 1
                    and not remainder
                    and (
                        fixed
                        or (host.device.type == "cpu" and bool((host == width).all()))
                    )
                ):
                    next_n = width
            self.fmha_params.schedule_next_n = next_n
        next_n = self.fmha_params.schedule_next_n
        planned_lengths = lengths.reshape(-1, next_n) if next_n > 1 else lengths
        new_schedule = _get_paged_mqa_logits_metadata_compat(
            planned_lengths, self.seq_size_per_block, deep_gemm.get_num_sms()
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
            in (KvCacheDataType.BASE, KvCacheDataType.FP8)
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

        self._refresh_glm_mrope(attn_inputs, forbid_realloc)

    def _device_graph_prepare_kind(self, attn_inputs):
        def device_tensor(name):
            value = getattr(attn_inputs, name, None)
            return isinstance(value, torch.Tensor) and value.is_cuda and value.numel() > 0

        if not device_tensor("kv_cache_kernel_block_id_device"):
            return None
        if (
            _is_multi_token_decode(attn_inputs)
            and isinstance(self.fmha_impl, SparseMlaFp8Op)
            and self.fmha_params.multi_token_decode_total_tokens > 0
            and device_tensor("input_lengths_device")
            and device_tensor("prefix_lengths_device")
        ):
            return "multi_token"
        if (
            not getattr(attn_inputs, "is_prefill", True)
            and isinstance(self.fmha_impl, SparseMlaOp)
            and device_tensor("sequence_lengths_plus_1_device")
        ):
            return "decode"
        return None

    def requires_cuda_graph_host_metadata(self, attn_inputs) -> bool:
        # CP/subclass planners may consume host lengths/tables. Opt in only
        # this implementation's audited device-only decode branches, including
        # paged-MQA schedule refresh and MRoPE. Eager/capture still build hosts.
        return type(self) is not SparseMlaImpl or self._device_graph_prepare_kind(attn_inputs) is None

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs) -> None:
        prepared_by_fallback = False
        device_kind = self._device_graph_prepare_kind(attn_inputs)
        if device_kind == "multi_token":
            block_table = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
            if not isinstance(block_table, torch.Tensor) or block_table.numel() == 0:
                block_table = attn_inputs.kv_cache_block_id_device
            self.fmha_params.fill_multi_token_decode_cuda_graph_params(
                attn_inputs.input_lengths_device,
                attn_inputs.prefix_lengths_device,
                block_table,
                self.seq_size_per_block,
            )
            self._refresh_paged_mqa_schedule_metadata(attn_inputs, forbid_realloc=True)
            self.fmha_impl.plan(self.fmha_params, block_table, attn_inputs=attn_inputs)
        # Decode fast path (draft model): SparseMlaImpl handles decode for sparse
        # configs because MlaFlashInferDecodeImpl rejects when is_sparse=True.
        # fillParams' 3 toHostContiguousI32 D2H syncs go away by delegating to
        # the device-only fillDecodeCudaGraphParams kernel.
        elif device_kind == "decode":
            block_table = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
            if not isinstance(block_table, torch.Tensor) or block_table.numel() == 0:
                block_table = attn_inputs.kv_cache_block_id_device
            self.fmha_params.fill_sparse_mla_decode_cuda_graph_params(
                attn_inputs.sequence_lengths_plus_1_device,
                block_table,
                self.seq_size_per_block,
            )
            self._refresh_paged_mqa_schedule_metadata(attn_inputs, forbid_realloc=True)
            self.fmha_impl.plan(self.fmha_params, block_table, attn_inputs=attn_inputs)
        elif (
            getattr(attn_inputs, "is_prefill", False)
            and not _is_multi_token_decode(attn_inputs)
            and isinstance(self.fmha_impl, SparseMlaFp8Op)
            and attn_inputs.kv_cache_kernel_block_id_device is not None
            and self.fmha_params.prefill_tokens_per_batch > 0
        ):
            block_table = getattr(attn_inputs, "kv_cache_kernel_block_id_device", None)
            if not isinstance(block_table, torch.Tensor) or block_table.numel() == 0:
                block_table = attn_inputs.kv_cache_block_id_device
            self.fmha_params.fill_target_verify_cuda_graph_params(
                attn_inputs.input_lengths_device,
                attn_inputs.prefix_lengths_device,
                block_table,
                self.seq_size_per_block,
            )
            self._refresh_paged_mqa_schedule_metadata(attn_inputs, forbid_realloc=True)
            self.fmha_impl.plan(self.fmha_params, block_table, attn_inputs=attn_inputs)
        else:
            self.prepare(attn_inputs, forbid_realloc=True)
            prepared_by_fallback = True

        if not prepared_by_fallback:
            self._refresh_glm_mrope(attn_inputs, forbid_realloc=True)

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
        if getattr(self.attn_configs, "mla_fp8_glm54_unit_scales", False):
            round_mla_query_to_unit_fp8_(q_transformed)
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
        entry = getattr(self, "pinned_mla_groups", {}).get(layer_id)
        if entry is not None:
            working, group_layer = entry
            if group_layer == 0:
                working.begin(
                    self.fmha_impl._convert_topk_indices_to_global(topk_indices)
                )

    def _prepare_loop_swa_bank(
        self,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        swa_cache: LayerKVCache,
        swa_inputs: PyAttentionInputs,
        *,
        packed_fresh: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, LoopSwaPlan]:
        """Write resident SWA, returning the read bank and query indices."""
        swa = view_loop_swa_pages(
            _as_uint8(swa_cache.kv_cache_base), swa_cache.seq_size_per_block
        )
        if not swa.is_cuda:
            raise RuntimeError("GLM loop two-bank attention requires resident CUDA KV")
        params = self.fmha_params
        table = swa_inputs.kv_cache_kernel_block_id_device
        if table is None or table.numel() == 0 or not table.is_cuda:
            raise RuntimeError("GLM loop requires its own device SWA page table")
        if table.shape[0] != params.kvlen_d.numel():
            raise RuntimeError(
                "GLM loop SWA and global banks address different batches"
            )
        if compressed_kv.shape[0] != params.batch_indice_d.numel():
            raise RuntimeError("GLM loop SWA projections and query metadata disagree")
        plan = shared_loop_swa_plan(
            self,
            table,
            params,
            swa.shape[1],
            stage_prefill=self.attn_inputs.is_prefill,
        )
        extra_cache = swa
        if plan.prefix_slots is not None:
            prefix_rows = plan.prefix_slots.numel()
            page_size = swa.shape[1]
            fresh_rows = compressed_kv.shape[0]
            pages = (prefix_rows + fresh_rows + page_size - 1) // page_size
            extra_cache = swa.new_empty((pages, page_size, swa.shape[-1]))
            gather_swa_prefix_rows(swa, extra_cache, plan.prefix_slots)
            if packed_fresh is not None:
                copy_staged_swa_rows(packed_fresh, extra_cache, plan.fresh_slots, 0)
            else:
                staged = LayerKVCache()
                staged.kv_cache_base = extra_cache
                self.kv_cache_write_op.forward(
                    compressed_kv,
                    k_pe,
                    staged,
                    self.rope_params,
                    slot_mapping_override=plan.fresh_slots,
                )
            # Quantize fresh rows once. Preserve values, scales and RoPE bytes
            # in both banks; missing resident slots remain untouched.
            copy_staged_swa_rows(extra_cache, swa, plan.write_slots, prefix_rows)
        elif packed_fresh is not None:
            copy_staged_swa_rows(packed_fresh, swa, plan.write_slots, 0)
        else:
            write_cache = LayerKVCache()
            write_cache.kv_cache_base = swa
            self.kv_cache_write_op.forward(
                compressed_kv,
                k_pe,
                write_cache,
                self.rope_params,
                slot_mapping_override=plan.write_slots,
            )
        # Publish the original handle so its logical group/layer is preserved.
        if (
            swa_inputs.is_prefill
            and swa_inputs.cache_store_writer is not None
            and swa_inputs.cache_store_inputs is not None
        ):
            swa_inputs.cache_store_writer.write(
                swa_inputs.cache_store_inputs, swa_cache
            )
        return extra_cache, plan

    def _attend_loop_banks(
        self,
        q: torch.Tensor,
        prefix: torch.Tensor,
        extra_cache: torch.Tensor,
        global_indices: torch.Tensor,
        local_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Run one FlashMLA softmax over both banks for each query."""
        if prefix.ndim != 3 or prefix.shape[-1] != PACKED_MLA_ROW_BYTES:
            raise RuntimeError("GLM loop needs two paged 656-byte MLA cache banks")
        if not prefix.is_cuda:
            raise RuntimeError("GLM loop two-bank attention requires resident CUDA KV")
        packed_attention = getattr(self.fmha_impl, "glm54_packed_attention", None)
        if packed_attention is not None:
            return packed_attention.attend(
                q,
                prefix,
                global_indices,
                self.fmha_impl.scale,
                decode_phase=self.fmha_impl._decode_phase,
                window_cache=extra_cache,
                window_slots=local_indices,
            )
        # Metadata belongs to this distinct two-bank geometry. The regular
        # single-bank FlashMLA plan cannot be reused. Bound per-call query
        # width for prefill without materializing a dense attention matrix.
        chunk_size = (
            1
            if self.fmha_impl._deterministic_decode and self.fmha_impl._decode_phase
            else 128
        )
        outputs = []
        for begin in range(0, q.shape[0], chunk_size):
            end = min(begin + chunk_size, q.shape[0])
            width = end - begin
            key = (width, prefix.shape[1], extra_cache.shape[1])
            if key not in self._loop_bank_sched_meta:
                self._loop_bank_sched_meta[key] = get_mla_metadata()[0]
            q_chunk = q[begin:end].unsqueeze(0)
            prefix_indices = global_indices[begin:end].unsqueeze(0)
            extra_indices = local_indices[begin:end].unsqueeze(0)
            meta = self._loop_bank_sched_meta[key]
            if self.fmha_impl.glm54_v32_decode is not None:
                result = run_v32_sparse_decode(
                    self.fmha_impl.glm54_v32_decode,
                    q_chunk,
                    prefix.unsqueeze(-2),
                    prefix_indices,
                    meta,
                    self.kv_lora_rank,
                    self.fmha_impl.scale,
                    extra_cache.unsqueeze(-2),
                    extra_indices,
                )
            else:
                result, _ = flash_mla_with_kvcache(
                    q=q_chunk,
                    k_cache=prefix.unsqueeze(-2),
                    block_table=None,
                    cache_seqlens=None,
                    head_dim_v=self.kv_lora_rank,
                    tile_scheduler_metadata=meta,
                    softmax_scale=self.fmha_impl.scale,
                    is_fp8_kvcache=True,
                    indices=prefix_indices,
                    extra_k_cache=extra_cache.unsqueeze(-2),
                    extra_indices_in_kvcache=extra_indices,
                )
            outputs.append(result.squeeze(0))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def _forward_loop_swa(
        self,
        q: torch.Tensor,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        swa_cache: LayerKVCache,
        pass1_cache: LayerKVCache,
        swa_inputs: PyAttentionInputs,
        layer_id: int,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Attend once to pass 1's selected rows and pass 2's own window."""
        if not isinstance(self.fmha_impl, SparseMlaFp8Op):
            raise RuntimeError("GLM loop two-bank attention requires packed FP8 MLA KV")
        if not q.shape[0]:
            return self._apply_output_bmm(
                q.new_empty((0, q.shape[1], self.kv_lora_rank)), layer_id
            )
        self.rope_impl.forward(q[:, :, self.nope_head_dim :], k_pe, self.rope_params)
        extra_cache, plan = self._prepare_loop_swa_bank(
            compressed_kv, k_pe, swa_cache, swa_inputs
        )
        q_transformed = self._apply_input_bmm(q, layer_id)
        attn_output = self._attend_prepared_loop_banks(
            q_transformed, pass1_cache, topk_indices, extra_cache, plan
        )
        return self._apply_output_bmm(attn_output, layer_id)

    def _attend_prepared_loop_banks(self, query, pass1_cache, topk_indices, extra_cache, plan):
        """Attend with an already rotated/absorbed query; return latent values."""
        entry = getattr(self, "pinned_mla_groups", {}).get(pass1_cache.layer_id)
        if entry is None:
            prefix = _as_uint8(pass1_cache.kv_cache_base)
            global_indices = self.fmha_impl._convert_topk_indices_to_global(
                topk_indices
            )
        else:
            # Pass 1 staged its own selection into this group's working set.
            # The interval remains resident while other groups use their own
            # physical slots. Use the stored remapping, not the host table.
            working, group_layer = entry
            prefix = _as_uint8(working.layer_cache(group_layer))
            global_indices = working.physical_indices
        from rtp_llm.models_py.triton_kernels.sparse_mla.loop_swa_decode_plan import (
            mask_inactive_rows,
        )

        global_indices = mask_inactive_rows(
            global_indices.squeeze(1), plan.active_queries
        )
        attn_output = self._attend_loop_banks(
            query,
            prefix,
            extra_cache,
            global_indices,
            plan.attention_indices,
        )
        return attn_output

    def forward(
        self,
        q: torch.Tensor,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_id: int,
        topk_indices: Optional[torch.Tensor] = None,
        *,
        kv_prefetched: bool = False,
        loop_pass1_cache: Optional[LayerKVCache] = None,
        loop_swa_inputs: Optional[PyAttentionInputs] = None,
    ) -> torch.Tensor:
        """Sparse MLA forward. q: [T, H, qk_head_dim], topk: [T, (H,) topk] (req-local).
        Returns [T, H, nope_head_dim]."""
        assert topk_indices is not None and kv_cache is not None
        if loop_pass1_cache is not None or loop_swa_inputs is not None:
            if loop_pass1_cache is None or loop_swa_inputs is None:
                raise RuntimeError("GLM loop needs the pass-1 cache and SWA metadata")
            return self._forward_loop_swa(
                q,
                compressed_kv,
                k_pe,
                kv_cache,
                loop_pass1_cache,
                loop_swa_inputs,
                layer_id,
                topk_indices,
            )
        entry = getattr(self, "pinned_mla_groups", {}).get(layer_id)
        cache_target = kv_cache
        write_slots = self.rope_params.slot_mapping
        if entry is not None:
            working, group_layer = entry
            if not kv_prefetched:
                self.prefetch_kv(layer_id, topk_indices)
            # Generate the normal cache bytes on CUDA while the historical
            # rows are loading into the working set on the transfer stream.
            cache_target = LayerKVCache()
            cache_target.kv_cache_base = torch.empty(
                (q.shape[0], 1, kv_cache.kv_cache_base.shape[-1]),
                dtype=kv_cache.kv_cache_base.dtype,
                device=q.device,
            )
            # The fused kernel derives contiguous temporary slots from its
            # token index. Only the unfused writer needs an explicit tensor.
            if not self._fuse_qk_rope_cat_cache_mla:
                write_slots = torch.arange(
                    q.shape[0], device=q.device, dtype=write_slots.dtype
                )

        # 1. RoPE on q_pe and k_pe; write KV to cache + optional store
        q_pe = q[:, :, self.nope_head_dim :]
        if self._fuse_qk_rope_cat_cache_mla and kv_cache is not None:
            fused_qk_rope_cat_cache_mla(
                q=q,
                compressed_kv=compressed_kv,
                k_pe=k_pe,
                kv_cache=cache_target.kv_cache_base,
                slot_mapping=write_slots,
                contiguous_write_slots=entry is not None,
                positions=(
                    self.glm_mrope.row_ids
                    if getattr(self, "glm_mrope", None) is not None
                    else self.rope_params.positions_d
                ),
                cos_sin_cache=(
                    self.glm_mrope.rows
                    if getattr(self, "glm_mrope", None) is not None
                    else self._cos_sin_cache
                ),
                kv_lora_rank=self.kv_lora_rank,
                rope_head_dim=self.rope_head_dim,
                is_neox_style=self._is_neox_style,
                kv_cache_type=self._kv_cache_type,
                power_of_two_scales=self.kv_cache_write_op.power_of_two_scales,
                unit_fp8_scales=self.kv_cache_write_op.unit_fp8_scales,
            )
        else:
            self.rope_impl.forward(q_pe, k_pe, self.rope_params)
            self.kv_cache_write_op.forward(
                compressed_kv,
                k_pe,
                cache_target,
                self.rope_params,
                slot_mapping_override=write_slots if entry is not None else None,
            )

        if entry is not None:
            q_transformed = self._apply_input_bmm(q, layer_id)
            working.write(
                group_layer,
                self.rope_params.slot_mapping,
                cache_target.kv_cache_base.flatten(0, 1),
            )
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )
        if entry is None:
            q_transformed = self._apply_input_bmm(q, layer_id)

        # 3. Sparse attention. FP8 op consumes paged shape; BF16 op wants flat.
        kv_input = (
            kv_cache.kv_cache_base
            if entry is None
            else working.layer_cache(group_layer)
        )
        if entry is None and getattr(self.fmha_impl, "glm54_fresh_prefill", False):
            slots = fresh_mla_indices(
                _topk_2d(topk_indices),
                self.fmha_params.batch_indice_d,
                self.fmha_params.qo_indptr_d,
            )
            fresh_kv = torch.cat((compressed_kv, k_pe), dim=-1).unsqueeze(1)
            out, _ = flashmla_bf16_bank(q_transformed, fresh_kv, slots, self.fmha_impl.scale)
            return self._apply_output_bmm(out, layer_id)
        if not self.fmha_impl.expects_paged_kv:
            kv_input = kv_input.view(-1, 1, kv_input.size(-1))
        attention_kwargs = (
            {"physical_indices": working.physical_indices} if entry is not None else {}
        )
        attn_output = self.fmha_impl.forward(
            q_transformed, kv_input, topk_indices, layer_id=layer_id, **attention_kwargs
        )

        # 4. Project attention output via W_vc → final output
        return self._apply_output_bmm(attn_output, layer_id)
