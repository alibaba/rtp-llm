from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm_mrope import (
    resolve_rotary_inputs,
)

"""CUDA-specific indexer operations for DeepSeek-V3.2 DSA mechanism."""

from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.distributed.pynccl_cp import (
    all_gather,
    all_gather_indexer_overlap,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.utils.arch import is_sm10x
from rtp_llm.ops.compute_ops import LayerKVCache, rtp_llm_ops

# Try to import CUDA dependencies, but don't fail if running on CPU
try:
    import deep_gemm
except Exception as e:
    print(f"Warning: Failed to import deep_gemm (likely running on CPU): {e}")
    deep_gemm = None

try:
    import flashinfer.rope as rope
except Exception as e:
    print(f"Warning: Failed to import flashinfer.rope (likely running on CPU): {e}")
    rope = None


from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
    legacy_fp8_mqa_logits,
    legacy_fp8_paged_mqa_logits,
)


def _fp8_mqa_logits_compat(*args, **kwargs):
    if deep_gemm is not None and hasattr(deep_gemm, "fp8_mqa_logits"):
        return deep_gemm.fp8_mqa_logits(*args, **kwargs)
    return legacy_fp8_mqa_logits(*args, **kwargs)


_paged_mqa_context_lens_dim: Optional[int] = None


def _get_paged_mqa_logits_metadata_compat(
    context_lens: torch.Tensor, block_kv: int, num_sms: int
) -> torch.Tensor:
    """Prepare a schedule before the logits call has resolved the vendor ABI."""
    flat = context_lens.reshape(-1).contiguous()
    cached_dim = _paged_mqa_context_lens_dim
    lengths = (
        flat
        if cached_dim == 1
        else (context_lens if context_lens.ndim == 2 else flat.view(-1, 1))
    )
    # Metadata acceptance alone does not establish the logits ABI. Only the
    # complete logits call below may publish _paged_mqa_context_lens_dim.
    try:
        return deep_gemm.get_paged_mqa_logits_metadata(lengths, block_kv, num_sms)
    except (AssertionError, RuntimeError) as error:
        if cached_dim is not None:
            raise
        try:
            return deep_gemm.get_paged_mqa_logits_metadata(flat, block_kv, num_sms)
        except (AssertionError, RuntimeError) as fallback_error:
            raise error from fallback_error


def _fp8_paged_mqa_logits_compat(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    block_kv: int,
    max_context_len: int,
    *,
    schedule_metadata: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Call paged MQA with the context shape accepted by DeepGEMM.

    DeepGEMM releases before the NextN interface consume ``[batch]`` while
    newer releases require ``[batch, next_n]``. Decode uses ``next_n == 1``,
    so both layouts describe the same data. Probe once and cache the accepted
    rank only after the complete logits call succeeds, instead of coupling
    RTP-LLM to a vendor package version string.
    """
    if deep_gemm is None or not hasattr(deep_gemm, "fp8_paged_mqa_logits"):
        return legacy_fp8_paged_mqa_logits(
            q, kv_cache, weights, context_lens, block_table, max_context_len
        )

    global _paged_mqa_context_lens_dim

    # Keep this call's probing decision stable if another call populates the cache.
    cached_dim = _paged_mqa_context_lens_dim
    flat_context_lens = context_lens.reshape(-1).contiguous()
    candidates = (cached_dim,) if cached_dim is not None else (2, 1)
    first_error: Optional[Exception] = None
    for context_lens_dim in candidates:
        adapted_context_lens = (
            context_lens.reshape(q.size(0), q.size(1))
            if context_lens_dim == 2
            else flat_context_lens
        )
        try:
            metadata = schedule_metadata
            if metadata is None:
                metadata = deep_gemm.get_paged_mqa_logits_metadata(
                    adapted_context_lens,
                    block_kv,
                    deep_gemm.get_num_sms(),
                )
            logits = deep_gemm.fp8_paged_mqa_logits(
                q,
                kv_cache,
                weights,
                adapted_context_lens,
                block_table,
                metadata,
                max_context_len,
                clean_logits=False,
            )
        except (AssertionError, RuntimeError) as error:
            if cached_dim is not None:
                raise
            if first_error is None:
                first_error = error
                continue
            raise first_error from error
        _paged_mqa_context_lens_dim = context_lens_dim
        return logits

    raise RuntimeError("DeepGEMM paged MQA context-lens probing failed")


_persistent_topk_workspace: Dict[torch.device, torch.Tensor] = {}


def _get_topk_workspace(device: torch.device) -> torch.Tensor:
    ws = _persistent_topk_workspace.get(device)
    if ws is None:
        ws = torch.empty(1 << 20, dtype=torch.uint8, device=device)
        _persistent_topk_workspace[device] = ws
    return ws


def _fp8_mqa_logits_chunk_rows(
    num_rows: int,
    num_keys: int,
    topk: int = 0,
    heads: int = 1,
    *,
    canonicalize: bool = True,
    physical_tiles: bool = False,
    score_dtype: torch.dtype = torch.float32,
) -> int:
    """Fit padded DeepGEMM scores, indices and writer scratch into 256 MiB."""
    tile = max(1, 128 // heads)
    stride = ((num_keys + 256) * score_dtype.itemsize + 1023) // 1024 * 1024
    if not num_rows:
        return 0
    row_bytes = max(stride + topk * 4, topk * (64 if canonicalize else 32))
    if physical_tiles:
        # DeepGEMM allocates an entire Q tile even when it receives fewer rows.
        tiles = max(1, (256 << 20) // (tile * row_bytes))
        return min(num_rows, tile * tiles)
    budget_rows = max(1, (256 << 20) // row_bytes)
    # Keep normal chunks tile-aligned. For very long contexts a complete
    # query tile can exceed the logical score budget even for a single head.
    if budget_rows >= tile:
        budget_rows = (budget_rows // tile) * tile
    return min(max(num_rows, 1), budget_rows)


def _canonicalize_topk_indices(indices: torch.Tensor) -> torch.Tensor:
    """Sort valid token indices while preserving trailing ``-1`` padding."""
    sentinel = torch.iinfo(indices.dtype).max
    sortable = torch.where(indices >= 0, indices, torch.full_like(indices, sentinel))
    sorted_indices = torch.sort(sortable, dim=-1).values
    return torch.where(
        sorted_indices == sentinel,
        torch.full_like(sorted_indices, -1),
        sorted_indices,
    )


def _physical_block_table(attention_inputs: Any) -> torch.Tensor:
    """Return the paged-cache block table for indexer KV reads.

    Prefer ``kv_cache_kernel_block_id_device`` (published by the input gatherer
    via publishInt32ToCuda — stable device pointer).  ``kv_cache_block_id_device``
    is an ad-hoc per-step copy whose host counterpart can be reclaimed when
    buffer_holder_ is released, leading to slot_mapping / page_indice
    corruption.  When ``kernel_seq_size_per_block == seq_size_per_block`` the
    two tables have identical shape and values, so preferring kernel_block_id
    is safe; the legacy physical_block_id stays as fallback.
    """
    kernel = getattr(attention_inputs, "kv_cache_kernel_block_id_device", None)
    if isinstance(kernel, torch.Tensor) and kernel.numel() > 0:
        return kernel
    return attention_inputs.kv_cache_block_id_device


def _prefill_physical_block_table(attention_inputs: Any) -> torch.Tensor:
    return _physical_block_table(attention_inputs)


def _unpack_ue8m0_scale(sf_packed: torch.Tensor) -> torch.Tensor:
    """
    Unpack UE8M0 scale format.

    Args:
        sf_packed: Packed scale tensor (..., num_scales), dtype=int32

    Returns:
        Unpacked scale tensor in float32
    """
    # Extract the lowest byte via bitwise ops to avoid view.
    sf_u8 = (sf_packed & 0xFF).to(torch.int32)  # extract lowest byte
    # Shift left to float32 exponent position (bits 23-30).
    sf_i32 = sf_u8 << 23
    # Reinterpret as float32.
    sf_fp32 = sf_i32.view(torch.float32)
    return sf_fp32


def _rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """
    Hadamard transform for activation rotation.

    Args:
        x: Input tensor in bfloat16

    Returns:
        Rotated activation tensor
    """
    assert x.dtype == torch.bfloat16
    from fast_hadamard_transform import hadamard_transform

    hidden_size = x.size(-1)
    assert (
        hidden_size & (hidden_size - 1)
    ) == 0, "Hidden size must be a power of 2 for Hadamard transform."

    return hadamard_transform(x, scale=hidden_size**-0.5)


def _try_fused_prefill_rope_hadamard_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: Optional[torch.Tensor],
    cos_sin_cache: Optional[torch.Tensor],
    rope_head_dim: int,
    is_neox_style: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Try to use the fused prefill kernel; return None if not applicable.

    Fast-path conditions:
      - head_dim == 128 (kernel hardcoded for 7-stage butterfly)
      - cos_sin_cache is not None and dtype is fp32 (flashinfer convention)
      - positions is not None
      - rope_head_dim == 64 and the head count is a positive power of two
    Otherwise returns None and caller falls back to the unfused 4-op chain.

    Supports both NeOX (half-split) and interleaved (even/odd) RoPE styles.
    Yields ~2.35x at T=4096, up to 4.2x at T=16384 on DSV3.2 (B300, eager mode).
    """
    if cos_sin_cache is None or positions is None:
        return None
    if (
        cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.dim() != 2
        or cos_sin_cache.shape[-1] != rope_head_dim
    ):
        return None
    if q.dim() != 3 or k.dim() != 2:
        return None
    if q.shape[-1] != 128 or k.shape[-1] != 128:
        return None
    if (
        rope_head_dim != q.shape[-1] // 2
        or q.shape[1] <= 0
        or q.shape[1] & (q.shape[1] - 1)
    ):
        return None

    from rtp_llm.models_py.triton_kernels.sparse_mla.fused_prefill_rope_hadamard import (
        fused_prefill_rope_hadamard_qk,
    )

    return fused_prefill_rope_hadamard_qk(
        q,
        k,
        positions,
        cos_sin_cache,
        rope_head_dim,
        is_neox_style=is_neox_style,
    )


class IndexerOp(nn.Module):
    """
    Indexer operations for DeepSeek-V3.2 DSA mechanism.
    Provides low-level operations for quantization and TopK computation.
    """

    def __init__(
        self,
        index_n_heads: int,
        index_head_dim: int,
        index_topk: int,
        rope_head_dim: int,
        cos_sin_cache: Optional[torch.Tensor] = None,
        blocksize: int = 64,
        block_size: int = 128,
        scale_fmt: str = "ue8m0",
        is_neox_style: bool = True,
        stable_topk: bool = False,
        enable_fuse_kernels: bool = True,
        indexer_fused_topk: bool = False,
        schedule_cp_logits: bool = False,
    ):
        """
        Initialize IndexerOp.

        Args:
            index_n_heads: Number of indexer heads
            index_head_dim: Dimension of indexer heads
            index_topk: TopK value for sparse attention
            rope_head_dim: Dimension of RoPE embeddings
            cos_sin_cache: Precomputed cos/sin cache for RoPE (optional)
            blocksize: Page size (default: 64)
            block_size: Quantization block size (default: 128)
            scale_fmt: FP8 quantization format (default: "ue8m0")
        """
        super().__init__()
        self.schedule_cp_logits = (
            schedule_cp_logits
            and hasattr(deep_gemm, "get_mqa_logits_metadata")
            and hasattr(deep_gemm, "fp8_fp4_mqa_logits")
        )
        self.indexer_fused_topk = indexer_fused_topk
        self.glm5_prefill_topk = stable_topk and indexer_fused_topk
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        self.rope_head_dim = rope_head_dim
        self.cos_sin_cache = cos_sin_cache
        self.blocksize = blocksize
        self.block_size = block_size
        self.scale_fmt = scale_fmt
        self.is_neox_style = is_neox_style
        self.enable_fuse_kernels = enable_fuse_kernels

        # The stable TopK kernel is compiled for SM10x only. Other architectures
        # retain the existing paged and prefill backends.
        stable_topk = stable_topk and is_sm10x()
        self._paged_topk_backend = (
            "topk_v3_tie_break" if stable_topk else "dsv4_persistent"
        )
        self._paged_topk_op = rtp_llm_ops.dsv4_persistent_topk
        self._prefill_topk_backend = (
            "topk_v3_tie_break" if stable_topk else "dsv4_per_row"
        )

    def _indexer_cache_view(self, kv_cache: LayerKVCache) -> torch.Tensor:
        entry_elems = self.index_head_dim + self.index_head_dim // self.block_size * 4
        if kv_cache.seq_size_per_block != self.blocksize:
            raise RuntimeError(
                "indexer cache page geometry mismatch: "
                f"cache page={kv_cache.seq_size_per_block}, kernel page={self.blocksize}"
            )

        cache = kv_cache.kv_cache_base
        expected_page_elems = self.blocksize * entry_elems
        if (
            cache.dtype != torch.uint8
            or not cache.is_contiguous()
            or cache.dim() != 2
            or cache.size(1) != expected_page_elems
        ):
            raise RuntimeError(
                "indexer cache kernel-page layout mismatch: expected contiguous uint8 "
                f"[pages, {expected_page_elems}], got dtype={cache.dtype}, "
                f"shape={tuple(cache.shape)}"
            )
        return cache.view(cache.size(0), self.blocksize, entry_elems)

    def _run_stable_topk(
        self,
        logits: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        output: torch.Tensor,
        max_seq_len: int,
        *,
        canonicalize: bool = True,
        prefer_streaming: bool = False,
    ) -> None:
        # A stable selected set and order both matter for sparse attention.
        rtp_llm_ops.topk_v3_tie_break(
            logits,
            row_starts,
            row_ends,
            output,
            self.index_topk,
            min(max(int(max_seq_len), 1), logits.shape[1]),
            prefer_streaming,
        )
        if canonicalize:
            if self.indexer_fused_topk:
                from .indexer_launch_fusion import try_canonicalize_topk_

                if try_canonicalize_topk_(output):
                    return
            output.copy_(_canonicalize_topk_indices(output))

    def _run_prefill_topk(
        self,
        logits: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        output: torch.Tensor,
        max_seq_len: int,
        *,
        prefer_streaming: bool = False,
    ) -> None:
        if self._prefill_topk_backend == "topk_v3_tie_break":
            self._run_stable_topk(
                logits,
                row_starts,
                row_ends,
                output,
                max_seq_len,
                canonicalize=False,
                prefer_streaming=prefer_streaming,
            )
            return
        rtp_llm_ops.dsv4_top_k_per_row_prefill(
            logits,
            row_starts,
            row_ends,
            output,
            logits.shape[0],
            logits.stride(0),
            logits.stride(1),
            self.index_topk,
            True,  # force radix sort
        )

    def _write_prefill_topk(self, indices, offsets, output):
        canonicalize = (
            self.glm5_prefill_topk or self._prefill_topk_backend == "topk_v3_tie_break"
        )
        if indices.is_cuda and self.indexer_fused_topk:
            from .indexer_launch_fusion import try_write_topk

            if try_write_topk(indices, offsets, output, canonicalize):
                return
        if canonicalize:
            indices = _canonicalize_topk_indices(indices)
        output.copy_(torch.where(indices >= 0, indices + offsets.unsqueeze(1), indices))

    def apply_rope_and_rotate_q_k(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply RoPE and Hadamard transform to query and key tensors.

        Args:
            q: Query tensor [num_tokens, index_n_heads, index_head_dim]
            k: Key tensor [num_tokens, index_head_dim]
            positions: Position IDs for RoPE

        Returns:
            Tuple of (rotated_query, rotated_key)
        """
        rotary_cache, positions = resolve_rotary_inputs(positions, self.cos_sin_cache)
        # Fast path: fused Triton kernel + cuBLAS GEMM (2 launches instead of 4)
        # Empirical: 2.35x at T=4096, up to 4.2x at T=16384 on DSV3.2 (eager mode).
        fused = (
            _try_fused_prefill_rope_hadamard_qk(
                q,
                k,
                positions,
                rotary_cache,
                self.rope_head_dim,
                self.is_neox_style,
            )
            if self.enable_fuse_kernels
            else None
        )
        if fused is not None:
            return fused

        # Fallback: unfused 4-op chain (rope_q + rope_k + had_q + had_k)
        # Extract position embedding part (exclude rope_head_dim from the end)
        q_pe = q[:, :, : self.index_head_dim - self.rope_head_dim]
        k_pe = k[:, : self.index_head_dim - self.rope_head_dim]

        # Apply RoPE (same as vllm indexer rope)
        if rotary_cache is not None:
            rope._apply_rope_pos_ids_cos_sin_cache(
                q=q_pe,
                k=k_pe.unsqueeze(1),
                q_rope=q_pe,
                k_rope=k_pe.unsqueeze(1),
                cos_sin_cache=rotary_cache,
                pos_ids=positions,
                interleave=not self.is_neox_style,
            )

        query = _rotate_activation(q)
        key = _rotate_activation(k)

        return query, key

    def apply_rope_and_rotate_q_k_cp(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        full_rope_pos_ids: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        CP variant of apply_rope_and_rotate_q_k.

        Uses ``full_rope_pos_ids`` (length = num_tokens) so RoPE runs on the
        entire buffer in-place, eliminating the per-layer gather/scatter EW
        kernels.  Padding rows receive pos=0 and produce garbage, but they are
        never consumed downstream (everything selects by ``total_local_ids``).

        Args:
            q: Query tensor [num_tokens, index_n_heads, index_head_dim]
            k: Key tensor [num_tokens, index_head_dim]
            full_rope_pos_ids: Full-length position IDs [num_tokens], built
                in plan() via ``full[total_local_ids] = positions_d[total_global_ids]``.
                None when no valid tokens exist (n_q == 0).

        Returns:
            Tuple of (rotated_query, rotated_key)
        """
        rotary_cache, full_rope_pos_ids = resolve_rotary_inputs(
            full_rope_pos_ids, self.cos_sin_cache
        )
        # Fast path: fused Triton kernel + cuBLAS GEMM (2 launches instead of 4)
        # Skips when full_rope_pos_ids is None (CP edge case: n_q == 0).
        fused = (
            _try_fused_prefill_rope_hadamard_qk(
                q,
                k,
                full_rope_pos_ids,
                rotary_cache,
                self.rope_head_dim,
                self.is_neox_style,
            )
            if self.enable_fuse_kernels
            else None
        )
        if fused is not None:
            return fused

        # Fallback: unfused 4-op chain
        q_pe = q[:, :, : self.index_head_dim - self.rope_head_dim]
        k_pe = k[:, : self.index_head_dim - self.rope_head_dim]

        if rotary_cache is not None and full_rope_pos_ids is not None:
            rope._apply_rope_pos_ids_cos_sin_cache(
                q=q_pe,
                k=k_pe.unsqueeze(1),
                q_rope=q_pe,
                k_rope=k_pe.unsqueeze(1),
                cos_sin_cache=rotary_cache,
                pos_ids=full_rope_pos_ids,
                interleave=not self.is_neox_style,
            )

        query = _rotate_activation(q)
        key = _rotate_activation(k)

        return query, key

    def apply_rope_and_rotate_k(
        self,
        k: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply RoPE and Hadamard transform to key tensor only.

        Args:
            k: Key tensor [num_tokens, index_head_dim]
            positions: Position IDs for RoPE

        Returns:
            Rotated key tensor
        """
        rotary_cache, positions = resolve_rotary_inputs(positions, self.cos_sin_cache)
        # Extract position embedding part (exclude rope_head_dim from the end)
        k_pe = k[:, : self.index_head_dim - self.rope_head_dim]

        if rotary_cache is not None:
            rope._apply_rope_pos_ids_cos_sin_cache(
                q=k_pe.unsqueeze(1),
                k=k_pe.unsqueeze(1),
                q_rope=k_pe.unsqueeze(1),
                k_rope=k_pe.unsqueeze(1),
                cos_sin_cache=rotary_cache,
                pos_ids=positions,
                interleave=not self.is_neox_style,
            )

        key = _rotate_activation(k)

        return key

    def quant_k_only(
        self,
        key: torch.Tensor,
        kv_cache: LayerKVCache,
        slot_mapping: torch.Tensor,
    ) -> None:
        """
        Quantize and cache only the key tensor (fast path for decode).

        Args:
            key: Key tensor in BF16/FP16 [num_tokens, index_head_dim]
            kv_cache: Opaque indexer cache for the current layer
            slot_mapping: Physical slot indices [num_tokens]
        """
        assert kv_cache is not None, "kv_cache is required"
        rtp_llm_ops.indexer_k_quant_and_cache(
            key,  # Original key in BF16/FP16 [num_tokens, index_head_dim]
            self._indexer_cache_view(kv_cache),
            slot_mapping,  # [num_tokens] physical slot indices
            self.block_size,  # quantization block size (128)
            self.scale_fmt,  # "ue8m0" for power-of-2 scaling
        )

    def quant_k_cp_only(
        self,
        key: torch.Tensor,
        kv_cache: LayerKVCache,
        slot_mapping: torch.Tensor,
        kv_restore_unpad_indices: torch.Tensor,
        overlap=False,
    ) -> None:
        assert kv_cache is not None, "kv_cache is required"
        gathered_key = (
            all_gather_indexer_overlap(key.contiguous(), Group.TP)
            if overlap
            else all_gather(key.contiguous(), group=Group.TP, role="indexer_k_bf16")
        ).reshape(-1, key.size(-1))
        restored_key = gathered_key[kv_restore_unpad_indices]
        rtp_llm_ops.indexer_k_quant_and_cache(
            restored_key,
            self._indexer_cache_view(kv_cache),
            slot_mapping,
            self.block_size,
            self.scale_fmt,
        )

    def quant_q_k(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        kv_cache: LayerKVCache,
        slot_mapping: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize query and key tensors, and cache the key.

        Args:
            query: Query tensor [num_tokens, index_n_heads, index_head_dim]
            key: Key tensor [num_tokens, index_head_dim]
            kv_cache: KV cache object
            slot_mapping: Physical slot indices [num_tokens]

        Returns:
            Tuple of (q_fp8, q_scale) where:
            - q_fp8: Quantized query [num_tokens, index_n_heads, index_head_dim]
            - q_scale: Query scale [num_tokens, index_n_heads, 1]
        """
        # Quantize query
        query_flat = query.view(-1, self.index_head_dim)
        q_fp8, q_scale = sgl_per_token_group_quant_fp8(
            query_flat,
            group_size=self.block_size,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=(self.scale_fmt == "ue8m0"),
        )
        q_fp8 = q_fp8.view(-1, self.index_n_heads, self.index_head_dim)

        if self.scale_fmt == "ue8m0":
            q_scale = _unpack_ue8m0_scale(q_scale)
        q_scale = q_scale.view(-1, self.index_n_heads, 1)

        # Cache key
        assert kv_cache is not None, "kv_cache is required"
        rtp_llm_ops.indexer_k_quant_and_cache(
            key,  # Original key in BF16/FP16 [num_tokens, index_head_dim]
            self._indexer_cache_view(kv_cache),
            slot_mapping,  # [num_tokens] physical slot indices
            self.block_size,  # quantization block size (128)
            self.scale_fmt,  # "ue8m0" for power-of-2 scaling
        )

        return q_fp8, q_scale

    def quant_q_only(
        self,
        query: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize query only (no key caching). Used by dual-stream path."""
        query_flat = query.view(-1, self.index_head_dim)
        q_fp8, q_scale = sgl_per_token_group_quant_fp8(
            query_flat,
            group_size=self.block_size,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=(self.scale_fmt == "ue8m0"),
        )
        q_fp8 = q_fp8.view(-1, self.index_n_heads, self.index_head_dim)
        if self.scale_fmt == "ue8m0":
            q_scale = _unpack_ue8m0_scale(q_scale)
        q_scale = q_scale.view(-1, self.index_n_heads, 1)
        return q_fp8, q_scale

    def fused_rope_quant_q(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused RoPE + Hadamard + FP8 quantization for Q.

        Replaces separate apply_rope + rotate_activation + quant_q_only
        with a single Triton kernel.

        Args:
            q: Pre-RoPE query [num_tokens, index_n_heads, index_head_dim]
            positions: Position IDs [num_tokens]

        Returns:
            (q_fp8, q_scale) same as quant_q_only output.
        """
        rotary_cache, positions = resolve_rotary_inputs(positions, self.cos_sin_cache)
        from rtp_llm.models_py.triton_kernels.sparse_mla.fused_q_rope_quant import (
            fused_q_rope_quant,
        )

        # RoPE is applied to first (index_head_dim - rope_head_dim) dims
        actual_rot_dim = self.index_head_dim - self.rope_head_dim
        return fused_q_rope_quant(
            q,
            positions,
            rotary_cache,
            self.index_n_heads,
            self.index_head_dim,
            actual_rot_dim,
            is_neox_style=self.is_neox_style,
            scale_fmt=self.scale_fmt,
        )

    def fused_rope_hadamard_k(self, k, positions):
        rotary_cache, positions = resolve_rotary_inputs(positions, self.cos_sin_cache)
        from rtp_llm.models_py.triton_kernels.sparse_mla.fused_q_rope_quant import (
            fused_k_rope_hadamard,
        )

        return fused_k_rope_hadamard(
            k,
            positions,
            rotary_cache,
            self.index_head_dim,
            self.index_head_dim - self.rope_head_dim,
            self.is_neox_style,
        )

    def fused_rope_quant_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused QK: K(RoPE+Hadamard→bf16) + Q(RoPE+Hadamard+FP8) in one kernel.

        Args:
            q: Pre-RoPE query [num_tokens, index_n_heads, index_head_dim]
            k: Pre-RoPE key [num_tokens, index_head_dim] (after k_norm)
            positions: Position IDs [num_tokens]

        Returns:
            (q_fp8, q_scale, k_out):
                q_fp8: [num_tokens, index_n_heads, index_head_dim] float8_e4m3fn
                q_scale: [num_tokens, index_n_heads, 1] float32
                k_out: [num_tokens, index_head_dim] bf16
        """
        rotary_cache, positions = resolve_rotary_inputs(positions, self.cos_sin_cache)
        from rtp_llm.models_py.triton_kernels.sparse_mla.fused_q_rope_quant import (
            fused_qk_rope_quant,
        )

        actual_rot_dim = self.index_head_dim - self.rope_head_dim
        return fused_qk_rope_quant(
            q,
            k,
            positions,
            rotary_cache,
            self.index_n_heads,
            self.index_head_dim,
            actual_rot_dim,
            is_neox_style=self.is_neox_style,
            scale_fmt=self.scale_fmt,
        )

    def quant_q_k_cp(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        kv_cache: LayerKVCache,
        slot_mapping: torch.Tensor,
        kv_restore_unpad_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Context-parallel variant: all-gather only K from all CP ranks, restore to logical
        order and write to KV cache; quantize Q locally (no all_gather of Q).

        Each rank keeps its local query and only quantizes it; all ranks all-gather
        key so that full K is written to cache once per rank, ensuring decode and
        indexer topk see the same full K.

        Args:
            query: Local query tensor [local_tokens, index_n_heads, index_head_dim]
            key: Local key tensor [local_tokens, index_head_dim]
            kv_cache: KV cache object
            slot_mapping: Physical slot indices [total_tokens] for full context
            kv_restore_unpad_indices: Index tensor mapping all-gathered key rows to logical order.

        Returns:
            Tuple of (q_fp8, q_scale) for local context only, shapes [local_tokens, ...].
        """
        assert kv_cache is not None, "kv_cache is required"
        gathered_key = all_gather(
            key.contiguous(), group=Group.TP, role="indexer_k_bf16"
        )
        gathered_key = gathered_key.reshape(-1, key.size(-1))
        restored_key = gathered_key[kv_restore_unpad_indices]  # element wise

        rtp_llm_ops.indexer_k_quant_and_cache(
            restored_key,
            self._indexer_cache_view(kv_cache),
            slot_mapping,
            self.block_size,
            self.scale_fmt,
        )
        query_flat = query.view(-1, self.index_head_dim)
        q_fp8, q_scale = sgl_per_token_group_quant_fp8(
            query_flat,
            group_size=self.block_size,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=(self.scale_fmt == "ue8m0"),
        )
        q_fp8 = q_fp8.view(-1, self.index_n_heads, self.index_head_dim)
        if self.scale_fmt == "ue8m0":
            q_scale = _unpack_ue8m0_scale(q_scale)
        q_scale = q_scale.view(-1, self.index_n_heads, 1)
        return q_fp8, q_scale

    def _get_topk_paged(
        self,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        kv_cache: LayerKVCache,
        fmha_params: Any,
        attention_inputs: Any,
    ) -> torch.Tensor:
        """
        Compute TopK indices for paged attention (decode phase).

        Decode reads kv_cache_kernel_block_id at kernel granularity (block_size =
        self.blocksize = kernel_tokens_per_block) by design: the decode role runs
        tp_size=1 so KVCacheManager builds no CPSlotMapper and the block table is
        the full (non-sharded) kernel block table for the request. The owner-grain
        RR machinery only applies on the prefill side where the cache is sharded.

        Args:
            q_fp8: Quantized query [num_tokens, index_n_heads, index_head_dim]
            weights: Weights tensor [num_tokens, index_n_heads, 1]
            kv_cache: KV cache object
            fmha_params: FMHA parameters with expanded_seq_lens, etc.
            attention_inputs: Attention inputs with decode_cu_seqlens_device, kv_cache_kernel_block_id_device

        Returns:
            TopK indices tensor
        """
        if q_fp8.size(0) == 0:
            return torch.empty(
                (0, self.index_topk), dtype=torch.int32, device=q_fp8.device
            )
        weights = weights.view(-1, self.index_n_heads)
        kv_cache_fp8 = self._indexer_cache_view(kv_cache).unsqueeze(2)
        is_target_verify = bool(getattr(attention_inputs, "is_target_verify", False))
        is_draft_extend = bool(getattr(attention_inputs, "is_draft_extend", False))
        is_multi_token_decode = is_target_verify or is_draft_extend

        block_table = _physical_block_table(attention_inputs)
        lengths = fmha_params.expanded_seq_lens

        native_next_n = 1
        if is_multi_token_decode:
            # Target verify and draft extend have multiple query tokens per
            # request. Treat either phase as flattened decode: each token gets
            # its own context length and the same block-table row as its parent
            # request. This matches the paged DSA path used by SGLang/vLLM and
            # avoids the ragged fp8_mqa_logits path under CUDA graph replay.
            num_tokens = q_fp8.shape[0]
            batch_indices = fmha_params.batch_indice_d
            if batch_indices.numel() != num_tokens:
                raise RuntimeError(
                    f"multi-token indexer mapping rows={batch_indices.numel()} "
                    f"does not match query rows={num_tokens}"
                )
            # The attention planner already owns the token-to-request map.
            # Draft-extend lengths can vary and include empty padded requests.
            native_next_n = fmha_params.schedule_next_n
            if native_next_n == 1:
                block_table = torch.index_select(block_table, 0, batch_indices)
            kvlen_2d = lengths.reshape(-1, native_next_n)
        else:
            # deep_gemm 2.5.0 expects context_lens as [batch_size, next_n].
            # fmha_params.kvlen_d is 1D [B]; unsqueeze(1) -> [B, 1] for next_n=1.
            kvlen_2d = fmha_params.kvlen_d.unsqueeze(1)

        max_seq_len = block_table.shape[1] * self.blocksize
        schedule_metadata = getattr(fmha_params, "schedule_metadata", None)
        has_schedule_metadata = False
        if isinstance(schedule_metadata, torch.Tensor):
            try:
                has_schedule_metadata = schedule_metadata.numel() > 0
            except RuntimeError:
                has_schedule_metadata = False
        # SM10x can also run CUDA12 wheels with the older 1D context ABI.
        # Keep the shared shape probe while reusing graph-owned metadata.
        logits = _fp8_paged_mqa_logits_compat(
            (
                q_fp8.reshape(
                    -1, native_next_n, self.index_n_heads, self.index_head_dim
                )
                if native_next_n > 1
                else q_fp8.unsqueeze(1)
            ),
            kv_cache_fp8.view(dtype=torch.uint8),
            weights,
            kvlen_2d,
            block_table,
            self.blocksize,
            max_seq_len,
            schedule_metadata=(
                schedule_metadata if has_schedule_metadata and is_sm10x() else None
            ),
        )

        assert (
            fmha_params.expanded_seq_lens.device == logits.device
        ), "expanded_seq_lens must be on the same device as logits"

        topk_result = logits.new_empty(
            (logits.shape[0], self.index_topk), dtype=torch.int32
        )
        if self._paged_topk_backend == "topk_v3_tie_break":
            self._run_stable_topk(
                logits, torch.zeros_like(lengths), lengths, topk_result, max_seq_len
            )
        else:
            self._paged_topk_op(
                logits,
                lengths,
                topk_result,
                _get_topk_workspace(logits.device),
                self.index_topk,
                max_seq_len,
            )

        return topk_result

    def _get_topk_ragged(
        self,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        kv_cache: LayerKVCache,
        fmha_params: Any,
        attention_inputs: Any,
    ) -> torch.Tensor:
        """
        Compute TopK indices for ragged attention (prefill phase).
        This method handles gathering quantized keys from cache and computing TopK.

        Args:
            q_fp8: Quantized query [num_tokens, index_n_heads, index_head_dim]
            weights: Weights tensor [num_tokens, index_n_heads, 1]
            kv_cache: KV cache object
            fmha_params: FMHA parameters with ks, ke, expanded_seq_lens, topk_indices_offset
            attention_inputs: Attention inputs with kv_cache_kernel_block_id_device, cu_kv_seqlens_device

        Returns:
            TopK indices tensor
        """
        assert not (
            bool(getattr(attention_inputs, "is_target_verify", False))
            or bool(getattr(attention_inputs, "is_draft_extend", False))
        ), (
            "multi-token decode must use paged DSA topk; ragged fp8_mqa_logits is "
            "not CUDA-graph safe"
        )

        # The shared attention metadata includes history before this chunk;
        # Q contains only the current window.
        total_kv_tokens = attention_inputs.context_total_kv_length
        k_fp8 = torch.empty(
            (total_kv_tokens, self.index_head_dim),
            dtype=torch.float8_e4m3fn,
            device=q_fp8.device,
        )
        k_scale = torch.empty(
            (total_kv_tokens, self.index_head_dim // self.block_size * 4),
            dtype=torch.uint8,
            device=q_fp8.device,
        )

        block_table = _prefill_physical_block_table(attention_inputs)
        rtp_llm_ops.cp_gather_indexer_k_quant_cache(
            self._indexer_cache_view(
                kv_cache
            ),  # [num_blocks, block_size, cache_stride]
            k_fp8,  # output [num_tokens, index_head_dim]
            k_scale,  # output [num_tokens, scale_size]
            block_table,  # [batch_size, physical_blocks]
            attention_inputs.cu_kv_seqlens_device,
        )

        # Compute logits
        weights = weights.squeeze(-1)
        kv_fp8 = (k_fp8, k_scale.view(torch.float32).squeeze(-1))

        assert (
            fmha_params.ks is not None and fmha_params.ke is not None
        ), "ks/ke must be prepared in prefill"

        num_rows = q_fp8.shape[0]
        topk_result = torch.empty(
            (num_rows, self.index_topk), dtype=torch.int32, device=q_fp8.device
        )
        if num_rows == 0:
            return topk_result
        chunk_rows = _fp8_mqa_logits_chunk_rows(
            num_rows,
            total_kv_tokens,
            self.index_topk,
            self.index_n_heads,
            canonicalize=self.glm5_prefill_topk
            or self._prefill_topk_backend == "topk_v3_tie_break",
            physical_tiles=self.glm5_prefill_topk,
        )
        prefill_max_kv_len = int(
            getattr(fmha_params, "prefill_max_kv_len", total_kv_tokens)
        )
        row_start = 0
        while row_start < num_rows:
            row_end = min(row_start + chunk_rows, num_rows)
            logits = _fp8_mqa_logits_compat(
                q_fp8[row_start:row_end],
                kv_fp8,
                weights[row_start:row_end],
                fmha_params.ks[row_start:row_end],
                fmha_params.ke[row_start:row_end],
                clean_logits=False,
            )
            topk_part = logits.new_empty(
                (logits.shape[0], self.index_topk), dtype=torch.int32
            )
            self._run_prefill_topk(
                logits,
                fmha_params.ks[row_start:row_end],
                fmha_params.ke[row_start:row_end],
                topk_part,
                prefill_max_kv_len,
            )
            del logits
            self._write_prefill_topk(
                topk_part,
                fmha_params.topk_indices_offset[row_start:row_end],
                topk_result[row_start:row_end],
            )
            del topk_part
            row_start = row_end

        return topk_result

    def prepare_cp_history(self, kv_cache, attention_inputs, cp_params):
        from rtp_llm.models_py.triton_kernels.sparse_mla.fused_indexer_cp_assemble import (
            _gather_restore_fused_kernel,
        )
        from rtp_llm.models_py.triton_kernels.sparse_mla.indexer_early_history import (
            pack_prefix,
        )

        plan = cp_params.indexer_cp_plan
        cache = self._indexer_cache_view(kv_cache).view(torch.uint8)
        table = _prefill_physical_block_table(attention_inputs)
        metadata, new_slots = plan.early_history
        stream = torch.cuda.current_stream(cache.device)
        for tensor in (cache, table, metadata, new_slots, plan.restore_indices):
            tensor.record_stream(stream)
        payload = pack_prefix(cache, table, plan, metadata)
        gathered = all_gather_indexer_overlap(payload, Group.TP)
        k = torch.empty(
            (cp_params.total_kv_len, 128),
            dtype=torch.float8_e4m3fn,
            device=cache.device,
        )
        scale = torch.empty(
            (cp_params.total_kv_len, 4), dtype=torch.uint8, device=cache.device
        )
        if k.shape[0]:
            _gather_restore_fused_kernel[(k.shape[0],)](
                gathered,
                k.view(torch.uint8),
                scale,
                plan.restore_indices,
                132,
                128,
                4,
                k.shape[0],
                128,
                4,
            )
        return k, scale

    def finish_cp_history(self, key, kv_cache, slots, restore, cp_params, prepared_k):
        from rtp_llm.models_py.triton_kernels.sparse_mla.indexer_early_history import (
            patch_new,
        )

        gathered = all_gather_indexer_overlap(key.contiguous(), Group.TP)
        restored = gathered.reshape(-1, key.size(-1))[restore]
        metadata, new_slots = cp_params.indexer_cp_plan.early_history
        if restored.size(0) != new_slots.numel():
            raise ValueError("early history new K rows do not match current plan")
        # Use the SAME quantization kernel and scale format as the cache writer.
        # Block size one gives [K bytes | float scale bytes] for each new row.
        temporary = torch.empty(
            (restored.size(0), 1, 132), dtype=torch.uint8, device=key.device
        )
        if restored.size(0):
            rtp_llm_ops.indexer_k_quant_and_cache(
                restored, temporary, new_slots, self.block_size, self.scale_fmt
            )
        patch_new(
            temporary,
            self._indexer_cache_view(kv_cache).view(torch.uint8),
            slots,
            metadata,
            *prepared_k,
        )

    def gather_cp_keys(
        self,
        kv_cache,
        attention_inputs,
        total_kv_tokens,
        device,
        sharded_cp_kv,
        cu_kv_seqlens_global,
        indexer_cp_plan,
        indexer_cp_local_cu,
        indexer_copy_dst_idx,
        indexer_src_for_padded,
        overlap_gather=None,
    ):
        # Full KV from cache (KV not split).
        k_fp8 = torch.empty(
            (total_kv_tokens, self.index_head_dim),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        k_scale = torch.empty(
            (total_kv_tokens, self.index_head_dim // self.block_size * 4),
            dtype=torch.uint8,
            device=device,
        )
        block_table = _prefill_physical_block_table(attention_inputs)
        if sharded_cp_kv:
            from rtp_llm.models_py.triton_kernels.sparse_mla.fused_indexer_cp_assemble import (
                fused_copy_and_assemble_indexer_k,
            )

            assert (
                indexer_cp_plan is not None
            ), "sharded_cp_kv requires indexer_cp_plan precomputed in prepare()"
            assert indexer_cp_local_cu is not None
            plan = indexer_cp_plan
            actual_cu = indexer_cp_local_cu
            if plan.total_actual_local_T > 0:
                actual_k = torch.empty(
                    (plan.total_actual_local_T, self.index_head_dim),
                    dtype=k_fp8.dtype,
                    device=device,
                )
                actual_s = torch.empty(
                    (plan.total_actual_local_T, k_scale.shape[-1]),
                    dtype=k_scale.dtype,
                    device=device,
                )
                rtp_llm_ops.cp_gather_indexer_k_quant_cache(
                    self._indexer_cache_view(kv_cache),
                    actual_k,
                    actual_s,
                    block_table,
                    actual_cu,
                )
            else:
                actual_k = torch.empty(
                    (0, self.index_head_dim), dtype=k_fp8.dtype, device=device
                )
                actual_s = torch.empty(
                    (0, k_scale.shape[-1]), dtype=k_scale.dtype, device=device
                )
            fused_copy_and_assemble_indexer_k(
                plan=plan,
                actual_k_quant=actual_k,
                actual_k_scale=actual_s,
                out_k_quant=k_fp8,
                out_k_scale=k_scale,
                copy_dst_idx=indexer_copy_dst_idx,
                src_for_padded=indexer_src_for_padded,
                overlap_gather=overlap_gather,
            )
            # The assembled full-K tensors are the only inputs needed by the
            # logits loop. Drop rank-local gather storages now; same-stream
            # allocator reuse is ordered after the assemble kernel and needs no
            # synchronize/empty_cache on the hot path.
            del actual_k, actual_s
        else:
            rtp_llm_ops.cp_gather_indexer_k_quant_cache(
                self._indexer_cache_view(kv_cache),
                k_fp8,
                k_scale,
                block_table,
                cu_kv_seqlens_global,
            )
        return k_fp8, k_scale

    def _get_topk_ragged_cp(
        self,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        kv_cache: LayerKVCache,
        fmha_params: Any,
        attention_inputs: Any,
        total_local_ids: torch.Tensor,
        cu_kv_seqlens_global: torch.Tensor,
        num_kv_tokens: int,
        precomputed_ks: torch.Tensor,
        precomputed_ke: torch.Tensor,
        precomputed_lengths: torch.Tensor,
        precomputed_topk_off: torch.Tensor,
        kv_cache_sharded: bool = False,
        cp_size: int = 1,
        cp_rank: int = 0,
        kv_owner_tokens_per_block: int = 0,
        indexer_cp_plan: Optional[Any] = None,
        indexer_cp_local_cu: Optional[torch.Tensor] = None,
        indexer_copy_dst_idx: Optional[torch.Tensor] = None,
        indexer_src_for_padded: Optional[torch.Tensor] = None,
        total_local_ids_is_identity: bool = False,
        prepared_keys=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute TopK indices for ragged attention (prefill phase) with context parallel
        chunking. Splits q by CP chunk indices, runs fp8_mqa_logits + topk per chunk,
        and returns (topk0, topk1) for the two CP chunks so the caller can use them directly.

        Full KV for logits: deep_gemm.fp8_mqa_logits requires full kv_fp8 for mathematical
        correctness. Each row i uses K[ks[i]:ke[i]] (ragged); we only chunk the q dimension,
        so we still pass the full gathered kv_fp8 and per-chunk ks/ke for each chunk.

        Args:
            q_fp8: Local quantized query for this CP rank [local_tokens, ...].
            weights: Weights tensor for this rank, shape [local_tokens, ...].
            kv_cache: KV cache object
            fmha_params: FMHA parameters (ks/ke/etc. on the full tensor; not used for indexing).
            attention_inputs: Attention inputs with kv_cache_kernel_block_id_device.
            total_local_ids: Rows of ``q_fp8`` / ``weights`` to participate in logits.
            cu_kv_seqlens_global: Cumulative KV lengths for the full (gathered) sequence.
            num_kv_tokens: Full KV token count (length of logical KV after restore).
            precomputed_ks: ``fmha_params.ks[total_global_ids]``, precomputed in plan().
            precomputed_ke: ``fmha_params.ke[total_global_ids]``, precomputed in plan().
            precomputed_lengths: ``fmha_params.expanded_seq_lens[total_global_ids]``, precomputed in plan().
            precomputed_topk_off: ``fmha_params.topk_indices_offset[total_global_ids]``, precomputed in plan().

        Returns:
            TopK indices for this CP rank, shape [len(total_local_ids), index_topk].
            Ranks with no local query tokens return an empty tensor instead of
            ``None`` so shared DSA layers can keep propagating the last full
            layer's top-k object.
        """
        device = q_fp8.device
        has_local_ids = total_local_ids is not None and int(total_local_ids.numel()) > 0
        sharded_cp_kv = kv_cache_sharded and int(cp_size) > 1
        if not has_local_ids and not sharded_cp_kv:
            return torch.empty((0, self.index_topk), dtype=torch.int32, device=device)

        total_kv_tokens = num_kv_tokens
        assert total_kv_tokens > 0, "num_kv_tokens must be positive"

        weights_sq = weights.squeeze(-1)

        if has_local_ids:
            if total_local_ids_is_identity:
                n_local = int(total_local_ids.numel())
                q0 = q_fp8[:n_local]
                weights_sq0 = weights_sq[:n_local]
            else:
                q0 = q_fp8[total_local_ids].contiguous()
                weights_sq0 = weights_sq[total_local_ids].contiguous()
        else:
            q0 = q_fp8[:0]
            weights_sq0 = weights_sq[:0]

        if prepared_keys is None:
            prepared_keys = self.gather_cp_keys(
                kv_cache,
                attention_inputs,
                total_kv_tokens,
                device,
                sharded_cp_kv,
                cu_kv_seqlens_global,
                indexer_cp_plan,
                indexer_cp_local_cu,
                indexer_copy_dst_idx,
                indexer_src_for_padded,
            )
        k_fp8, k_scale = prepared_keys
        if not has_local_ids:
            return torch.empty((0, self.index_topk), dtype=torch.int32, device=device)
        kv_fp8_full = (k_fp8, k_scale.view(torch.float32).squeeze(-1))
        prefill_max_kv_len = int(
            getattr(fmha_params, "prefill_max_kv_len", total_kv_tokens)
        )

        def run_part_logits_topk(
            q_part: torch.Tensor,
            weights_part: torch.Tensor,
            ks: torch.Tensor,
            ke: torch.Tensor,
            topk_off: torch.Tensor,
        ) -> torch.Tensor:
            nr = q_part.shape[0]
            topk_result = torch.empty(
                (nr, self.index_topk), dtype=torch.int32, device=q_part.device
            )
            if nr == 0:
                return topk_result
            chunk_rows = _fp8_mqa_logits_chunk_rows(
                nr,
                total_kv_tokens,
                self.index_topk,
                self.index_n_heads,
                canonicalize=self.glm5_prefill_topk
                or self._prefill_topk_backend == "topk_v3_tie_break",
                physical_tiles=self.glm5_prefill_topk,
            )
            # A default CTA owns a Q tile and walks its entire KV interval.
            # Under the score workspace limit, long contexts can leave most
            # SMs idle. The explicit schedule shares KV tiles across CTAs while
            # keeping the same FP32 score and stable Top-K for each query.
            split_kv = (
                self.schedule_cp_logits
                and sharded_cp_kv
                and cp_size == 8
                and chunk_rows < nr
                and not torch.cuda.is_current_stream_capturing()
                and chunk_rows * self.index_n_heads < 128 * deep_gemm.get_num_sms()
            )
            # Full long-context chunks benefit from streaming stable selection;
            # short tail chunks retain the cooperative multi-CTA selector.
            stream_full_chunk = (
                split_kv and prefill_max_kv_len >= 614_400 and 96 <= chunk_rows <= 144
            )
            row_start = 0
            while row_start < nr:
                row_end = min(row_start + chunk_rows, nr)
                row_slice = slice(row_start, row_end)
                q = q_part[row_slice]
                w = weights_part[row_slice]
                starts, ends = ks[row_slice], ke[row_slice]
                if split_kv:
                    schedule = deep_gemm.get_mqa_logits_metadata(
                        starts, ends, total_kv_tokens, self.index_n_heads
                    )
                    logits_p = deep_gemm.fp8_fp4_mqa_logits(
                        (q, None), kv_fp8_full, w, starts, ends,
                        clean_logits=False, schedule_meta=schedule,
                    )
                else:
                    logits_p = _fp8_mqa_logits_compat(
                        q, kv_fp8_full, w, starts, ends, clean_logits=False
                    )
                topk_part = logits_p.new_empty(
                    (logits_p.shape[0], self.index_topk), dtype=torch.int32
                )
                self._run_prefill_topk(
                    logits_p,
                    ks[row_start:row_end],
                    ke[row_start:row_end],
                    topk_part,
                    prefill_max_kv_len,
                    prefer_streaming=stream_full_chunk and row_end - row_start == chunk_rows,
                )
                del logits_p
                self._write_prefill_topk(
                    topk_part,
                    topk_off[row_start:row_end],
                    topk_result[row_start:row_end],
                )
                del topk_part
                row_start = row_end
            return topk_result

        return run_part_logits_topk(
            q0,
            weights_sq0,
            precomputed_ks,
            precomputed_ke,
            precomputed_topk_off,
        )
