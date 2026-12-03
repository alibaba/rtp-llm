"""Single-layer MiniMax-M3Pro sparse attention composition."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Dict, Optional

import torch
from torch import nn

from rtp_llm.models.minimax_m3pro_weights import (
    IDX_K_NORM,
    IDX_K_SCALE,
    IDX_K_WEIGHT,
    IDX_Q_NORM,
    IDX_Q_SCALE,
    IDX_Q_WEIGHT,
    INDEX_COMPRESS_QUERY,
    MAIN_K_SCALE,
    MAIN_K_WEIGHT,
    MAIN_O_SCALE,
    MAIN_O_WEIGHT,
    MAIN_Q_SCALE,
    MAIN_Q_WEIGHT,
    RAW_K_NORM,
    RAW_Q_NORM,
)
from rtp_llm.models_py.modules.dsv41._rope_only_triton import (
    rope_only_inplace,
    rope_prefix_reorder_inplace,
)
from rtp_llm.models_py.modules.dsv41.rope import precompute_freqs_cis
from rtp_llm.models_py.modules.minimax_m3pro.attention import (
    _validate_attention_inputs,
    m3pro_sparse_attention,
)
from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import (
    PAGE_SIZE,
    can_fuse_main_q,
    can_prepare_index_k,
    can_prepare_packed_kv,
    fuse_main_q,
    main_k_views,
    pack_kv_rows_for_cp,
    prepare_and_store_main_k,
    quantize_main_q,
    write_index_k,
    write_main_k,
    write_packed_kv_rows,
)
from rtp_llm.models_py.modules.minimax_m3pro.gemma_norm import (
    gemma_rms_norm,
    gemma_rms_res_norm,
)
from rtp_llm.models_py.modules.minimax_m3pro.indexer import (
    index_score_topk_shared,
    quantize_index_q,
    quantize_pooled_index_q,
    softmax_pool_index_heads_out,
)
from rtp_llm.models_py.modules.minimax_m3pro.mxfp8_linear import (
    M3ProMXFP8Linear,
    mxfp8_gemm,
    pack_weight_scale,
    quantize_activation,
)

if TYPE_CHECKING:
    from rtp_llm.models_py.modules.minimax_m3pro.cp_cache import (
        M3ProShardedPrefillCache,
    )


_CP_FUSED_MAIN_Q = os.environ.get("M3PRO_CP_FUSED_MAIN_Q") == "1"
_CP_PREFILL_PAIR_QUERY_ORDER = (
    os.environ.get("M3PRO_CP_PREFILL_PAIR_QUERY_ORDER") == "1"
)
_CP_NATIVE_INDEX_SCORE = os.environ.get("M3PRO_CP_NATIVE_INDEX_SCORE")
_CP_PACKED_KV = os.environ.get("M3PRO_CP_PACKED_KV") == "1"
_FUSED_INDEX_POOL_QUANTIZE = os.environ.get("RTP_LLM_M3PRO_FUSED_INDEX_POOL_Q4") == "1"
_DECODE_FUSED_MAIN_Q = os.environ.get("RTP_LLM_M3PRO_DECODE_FUSED_MAIN_Q") == "1"
_DECODE_FUSED_MAIN_K = os.environ.get("RTP_LLM_M3PRO_DECODE_FUSED_MAIN_K") == "1"
_DECODE_HEAD_TILE_16_ENABLED = (
    os.environ.get("RTP_LLM_M3PRO_DECODE_HEAD_TILE_16") == "1"
)
_DECODE_PREFETCH_PAGE_IDS = (
    os.environ.get("RTP_LLM_M3PRO_DECODE_PREFETCH_PAGE_IDS") == "1"
)
_DECODE_SHARED_ATTN_QUANT = (
    os.environ.get("RTP_LLM_M3PRO_DECODE_SHARED_ATTN_QUANT") == "1"
)
_PREFILL_SHARED_ATTN_QUANT = (
    os.environ.get("RTP_LLM_M3PRO_PREFILL_SHARED_ATTN_QUANT") == "1"
)
_DECODE_FUSED_QKK_GEMM = os.environ.get("RTP_LLM_M3PRO_DECODE_FUSED_QKK_GEMM") == "1"
_QKK_WEIGHT_KEYS = (MAIN_Q_WEIGHT, MAIN_K_WEIGHT, IDX_K_WEIGHT)
_QKK_SCALE_KEYS = (MAIN_Q_SCALE, MAIN_K_SCALE, IDX_K_SCALE)
_QKK_WIDTHS = (128 * 256, 256, 128)


def _merge_qkk_checkpoint_weights(weights: Dict[str, torch.Tensor]) -> bool:
    """Pack output-channel rows once and rebind the checkpoint's owning views."""
    matrices = tuple(weights[key] for key in _QKK_WEIGHT_KEYS)
    scales = tuple(weights[key] for key in _QKK_SCALE_KEYS)
    q_weight = matrices[0]
    if q_weight.ndim != 2 or not q_weight.is_cuda:
        return False
    width = q_weight.shape[1]
    if width == 0 or width % 128:
        return False
    if not all(
        matrix.shape == (rows, width)
        and matrix.dtype == torch.float8_e4m3fn
        and scale.shape == (rows, width // 32)
        and scale.dtype == torch.uint8
        and matrix.device == scale.device == q_weight.device
        and matrix.is_contiguous()
        and scale.is_contiguous()
        for matrix, scale, rows in zip(matrices, scales, _QKK_WIDTHS)
    ):
        return False
    if torch.cuda.get_device_capability(q_weight.device) != (10, 3):
        return False
    merged = torch.cat(tuple(matrix.view(torch.uint8) for matrix in matrices), dim=0)
    merged_scales = torch.cat(scales, dim=0)
    weights.update(
        zip(_QKK_WEIGHT_KEYS, merged.view(q_weight.dtype).split(_QKK_WIDTHS))
    )
    weights.update(zip(_QKK_SCALE_KEYS, merged_scales.split(_QKK_WIDTHS)))
    return True


def _joined_projection_rows(parts: tuple[torch.Tensor, ...]) -> torch.Tensor | None:
    """Recover a packed view only when separate checkpoint rows still alias it."""
    first = parts[0]
    storage = first.untyped_storage().data_ptr()
    offset = first.storage_offset()
    for part in parts:
        if (
            part.untyped_storage().data_ptr() != storage
            or part.storage_offset() != offset
            or part.device != first.device
            or part.dtype != first.dtype
            or not part.is_contiguous()
            or part.ndim != 2
            or part.shape[1] != first.shape[1]
        ):
            return None
        offset += part.numel()
    return first.as_strided(
        (sum(part.shape[0] for part in parts), first.shape[1]), first.stride()
    )


@dataclass(frozen=True)
class M3ProAttentionMetadata:
    query_batch_ids: torch.Tensor
    query_positions: torch.Tensor
    sequence_lengths: torch.Tensor
    main_block_table: torch.Tensor
    index_block_table: torch.Tensor
    main_slots: torch.Tensor
    index_slots: torch.Tensor
    main_cache: torch.Tensor
    index_cache: torch.Tensor
    cp_context: Optional[object] = None
    is_decode: bool = False
    sharded_cache: Optional[M3ProShardedPrefillCache] = None


class M3ProGemmaRMSNorm(nn.Module):
    """Apply the Gemma unit offset without rounding ``raw + 1`` to BF16."""

    def __init__(self, raw_weight: torch.Tensor, eps: float):
        super().__init__()
        self.raw_weight = raw_weight
        self.eps = eps

    def _effective_weight(self) -> torch.Tensor:
        return 1.0 + self.raw_weight.float()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return gemma_rms_norm(values, self.raw_weight, self.eps)


class M3ProGemmaRMSResNorm(nn.Module):
    """Residual add followed by Gemma RMSNorm with an FP32 unit offset."""

    def __init__(self, raw_weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = raw_weight
        self.variance_epsilon = eps

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        *,
        router_input: torch.Tensor | None = None,
        capture_residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return gemma_rms_res_norm(
            hidden_states,
            residual,
            self.weight,
            self.variance_epsilon,
            router_input=router_input,
            capture_residual=capture_residual,
        )


class M3ProModelAttention(nn.Module):
    """Compose the already validated M3Pro operators for one decoder layer."""

    def __init__(
        self,
        weights: Dict[str, torch.Tensor],
        *,
        layernorm_eps: float,
        max_seq_len: int,
        original_seq_len: int,
        rope_theta: float,
        rope_factor: float,
        beta_fast: int,
        beta_slow: int,
        rotary_dim: int = 64,
        init_blocks: int = 1,
        local_blocks: int = 8,
    ) -> None:
        super().__init__()
        if rotary_dim != 64:
            raise ValueError("MiniMax-M3Pro requires rotary_dim=64")
        if max_seq_len <= 0 or original_seq_len <= 0:
            raise ValueError("RoPE sequence lengths must be positive")
        self._qkk_weights_merged = (
            _DECODE_FUSED_QKK_GEMM
            and _DECODE_FUSED_MAIN_Q
            and _DECODE_FUSED_MAIN_K
            and _merge_qkk_checkpoint_weights(weights)
        )
        self.register_buffer("_packed_qkk_scale", None, persistent=False)
        self.q_proj = M3ProMXFP8Linear(weights[MAIN_Q_WEIGHT], weights[MAIN_Q_SCALE])
        self.k_proj = M3ProMXFP8Linear(weights[MAIN_K_WEIGHT], weights[MAIN_K_SCALE])
        self.o_proj = M3ProMXFP8Linear(weights[MAIN_O_WEIGHT], weights[MAIN_O_SCALE])
        self.index_q_proj = M3ProMXFP8Linear(
            weights[IDX_Q_WEIGHT], weights[IDX_Q_SCALE]
        )
        self.index_k_proj = M3ProMXFP8Linear(
            weights[IDX_K_WEIGHT], weights[IDX_K_SCALE]
        )
        # Keep raw BF16 checkpoint deltas and add the Gemma unit offset in
        # FP32. Materializing BF16(raw + 1) destroys sub-ULP learned deltas.
        self.q_norm = M3ProGemmaRMSNorm(weights[RAW_Q_NORM], layernorm_eps)
        self.k_norm = M3ProGemmaRMSNorm(weights[RAW_K_NORM], layernorm_eps)
        self.index_q_norm = M3ProGemmaRMSNorm(weights[IDX_Q_NORM], layernorm_eps)
        self.index_k_norm = M3ProGemmaRMSNorm(weights[IDX_K_NORM], layernorm_eps)
        self.register_buffer(
            "index_compress_query", weights[INDEX_COMPRESS_QUERY], persistent=False
        )
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(
                rotary_dim,
                max_seq_len,
                original_seq_len,
                rope_theta,
                rope_factor,
                beta_fast,
                beta_slow,
                device=weights[MAIN_Q_WEIGHT].device,
            ),
            persistent=False,
        )
        self.rotary_dim = rotary_dim
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks

    @staticmethod
    def _norm_heads(norm: nn.Module, values: torch.Tensor) -> torch.Tensor:
        shape = values.shape
        return norm(values.reshape(-1, shape[-1])).view(shape)

    def _apply_main_rope_and_reorder(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
        freqs: torch.Tensor | None = None,
    ) -> None:
        if freqs is None:
            freqs = self.rope_freqs(positions)
        # Checkpoint physical layout is [RoPE64, value192]. The cache ABI is
        # [value192, RoPE64], so rotate the prefix and then reorder Q and K.
        rope_prefix_reorder_inplace(q, freqs, self.rotary_dim)
        rope_prefix_reorder_inplace(k, freqs, self.rotary_dim)

    def _apply_index_rope(
        self,
        values: torch.Tensor,
        positions: torch.Tensor,
        freqs: torch.Tensor | None = None,
    ) -> None:
        if freqs is None:
            freqs = self.rope_freqs(positions)
        rope_only_inplace(
            values[..., : self.rotary_dim],
            freqs,
            group_heads=8,
            interleave=False,
        )

    def rope_freqs(self, positions: torch.Tensor) -> torch.Tensor:
        return self.freqs_cis.index_select(0, positions.to(torch.long)).contiguous()

    def prepare_index_q(
        self,
        source_hidden: torch.Tensor,
        meta: M3ProAttentionMetadata,
        rope_freqs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = source_hidden.shape[0]
        index_q = self.index_q_proj(source_hidden).view(tokens, 16, 128)
        index_q = self._norm_heads(self.index_q_norm, index_q).contiguous()
        self._apply_index_rope(index_q, meta.query_positions, rope_freqs)
        compress_query = self.index_compress_query
        if (
            _FUSED_INDEX_POOL_QUANTIZE
            and tokens > 0
            and index_q.is_cuda
            and index_q.dtype == torch.bfloat16
            and compress_query.shape == (128,)
            and compress_query.is_contiguous()
            and compress_query.device == index_q.device
            and compress_query.dtype in (torch.bfloat16, torch.float32)
            and torch.cuda.get_device_capability(index_q.device) == (10, 3)
        ):
            return quantize_pooled_index_q(index_q, compress_query)

        centroids = torch.empty(
            (tokens, 4, 128), dtype=index_q.dtype, device=index_q.device
        )
        softmax_pool_index_heads_out(index_q, compress_query, centroids)
        return quantize_index_q(centroids)

    def score_index_q(
        self,
        index_q: tuple[torch.Tensor, torch.Tensor],
        meta: M3ProAttentionMetadata,
    ) -> torch.Tensor:
        payload, scales = index_q
        return index_score_topk_shared(
            payload,
            scales,
            meta.index_cache,
            meta.index_block_table,
            meta.query_batch_ids,
            meta.query_positions,
            meta.sequence_lengths,
            topk=128,
            init_blocks=self.init_blocks,
            local_blocks=self.local_blocks,
            is_decode=meta.is_decode,
            native_prefill=(
                not meta.is_decode
                and meta.cp_context is not None
                and meta.cp_context.cp_size in (4, 8)
                and (
                    _CP_NATIVE_INDEX_SCORE == "1"
                    or (
                        _CP_NATIVE_INDEX_SCORE is None
                        and meta.sharded_cache is not None
                    )
                )
            ),
        ).block_indices

    def select_for_this_layer(
        self,
        source_hidden: torch.Tensor,
        meta: M3ProAttentionMetadata,
        rope_freqs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.score_index_q(
            self.prepare_index_q(source_hidden, meta, rope_freqs), meta
        )

    def _project_fused_decode_qkk(
        self,
        attn_input: torch.Tensor,
        meta: M3ProAttentionMetadata,
        freqs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        tokens = attn_input.shape[0]
        if not (
            getattr(self, "_qkk_weights_merged", False)
            and meta.is_decode
            and meta.cp_context is None
            and 0 < tokens <= 256
            and attn_input.ndim == 2
            and attn_input.is_cuda
            and attn_input.dtype == torch.bfloat16
            and freqs is not None
            and freqs.shape == (tokens, 32)
            and freqs.dtype == torch.complex64
            and freqs.device == attn_input.device
            and freqs.is_contiguous()
        ):
            return None
        norms = (self.q_norm, self.k_norm, self.index_k_norm)
        if not all(
            isinstance(norm, M3ProGemmaRMSNorm)
            and norm.raw_weight.numel() == width
            and norm.raw_weight.dtype == torch.bfloat16
            and norm.raw_weight.device == attn_input.device
            and norm.raw_weight.is_contiguous()
            for norm, width in zip(norms, (256, 256, 128))
        ):
            return None
        projections = (self.q_proj, self.k_proj, self.index_k_proj)
        weight = _joined_projection_rows(tuple(proj.weight for proj in projections))
        scales = _joined_projection_rows(tuple(proj.scale_u8 for proj in projections))
        if (
            weight is None
            or scales is None
            or weight.device != attn_input.device
            or attn_input.shape[1] != weight.shape[1]
            or weight.shape[0] != sum(_QKK_WIDTHS)
            or scales.shape != (weight.shape[0], weight.shape[1] // 32)
            or torch.cuda.get_device_capability(attn_input.device) != (10, 3)
        ):
            return None
        if self._packed_qkk_scale is None:
            self._packed_qkk_scale = pack_weight_scale(weight, scales)
        quantized, packed = quantize_activation(attn_input.contiguous())
        qkk = mxfp8_gemm(quantized, packed, weight, self._packed_qkk_scale)
        q, k, index_k = qkk.split(_QKK_WIDTHS, dim=1)
        return (
            q.view(tokens, 128, 256),
            k.view(tokens, 1, 256),
            index_k.view(tokens, 1, 128),
        )

    def _project_main_and_index_inputs(
        self, attn_input: torch.Tensor, meta: M3ProAttentionMetadata
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = attn_input.shape[0]
        if meta.is_decode:
            share_quantization = (
                _DECODE_SHARED_ATTN_QUANT and meta.cp_context is None and tokens <= 256
            )
        else:
            share_quantization = _PREFILL_SHARED_ATTN_QUANT
        if (
            share_quantization
            and tokens > 0
            and attn_input.ndim == 2
            and attn_input.is_cuda
            and attn_input.dtype == torch.bfloat16
            and all(
                proj.weight.shape[1] == attn_input.shape[1]
                and proj.weight.device == attn_input.device
                and proj.weight.dtype == torch.float8_e4m3fn
                for proj in (self.q_proj, self.k_proj, self.index_k_proj)
            )
            and torch.cuda.get_device_capability(attn_input.device) == (10, 3)
        ):
            # Index Q can use an earlier layer's pre-FFN state. Only main Q,
            # main K and index K are guaranteed to see this same activation.
            quantized = quantize_activation(attn_input.contiguous())
            q = self.q_proj.forward_quantized(*quantized)
            k = self.k_proj.forward_quantized(*quantized)
            index_k = self.index_k_proj.forward_quantized(*quantized)
        else:
            q = self.q_proj(attn_input)
            k = self.k_proj(attn_input)
            index_k = self.index_k_proj(attn_input)
        return (
            q.view(tokens, 128, 256),
            k.view(tokens, 1, 256),
            index_k.view(tokens, 1, 128),
        )

    def forward(
        self,
        attn_input: torch.Tensor,
        meta: M3ProAttentionMetadata,
        selected_blocks: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        rope_freqs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = attn_input.shape[0]
        sharded = meta.sharded_cache
        history_transfers = ()
        if sharded is not None:
            if not isinstance(selected_blocks, tuple):
                raise RuntimeError(
                    "M3Pro sharded prefill must score after the cache write"
                )
            history_transfers = sharded.gather_history_async(
                meta.main_cache, meta.index_cache
            )
        fused_qkk = (
            self._project_fused_decode_qkk(attn_input, meta, rope_freqs)
            if _DECODE_FUSED_QKK_GEMM
            else None
        )
        if fused_qkk is None:
            q, k, index_k = self._project_main_and_index_inputs(attn_input, meta)
        else:
            q, k, index_k = fused_qkk
        cp = meta.cp_context
        fuse_q = fused_qkk is not None or (
            (
                (
                    _DECODE_FUSED_MAIN_Q
                    and meta.is_decode
                    and cp is None
                    and 0 < tokens <= 256
                )
                or (
                    _CP_FUSED_MAIN_Q
                    and isinstance(selected_blocks, tuple)
                    and cp is not None
                    and cp.cp_size in (4, 8)
                    and tokens > 0
                )
            )
            and self.rotary_dim == 64
            and rope_freqs is not None
            and can_fuse_main_q(q, self.q_norm.raw_weight, rope_freqs)
            and torch.cuda.get_device_capability(q.device) == (10, 3)
        )
        fuse_k = fused_qkk is not None or (
            _DECODE_FUSED_MAIN_K
            and meta.is_decode
            and cp is None
            and tokens > 0
            and self.rotary_dim == 64
            and k.is_cuda
            and k.dtype == torch.bfloat16
            and k.is_contiguous()
            and isinstance(self.k_norm, M3ProGemmaRMSNorm)
            and self.k_norm.raw_weight.dtype == torch.bfloat16
            and self.k_norm.raw_weight.is_contiguous()
            and self.k_norm.raw_weight.device == k.device
            and rope_freqs is not None
            and rope_freqs.dtype == torch.complex64
            and rope_freqs.shape == (tokens, 32)
            and rope_freqs.is_contiguous()
            and rope_freqs.device == k.device
            and torch.cuda.get_device_capability(k.device) == (10, 3)
        )
        fuse_kv_pack = (
            sharded is not None
            and 0 < tokens <= 16384
            and self.rotary_dim == 64
            and rope_freqs is not None
            and isinstance(self.k_norm, M3ProGemmaRMSNorm)
            and isinstance(self.index_k_norm, M3ProGemmaRMSNorm)
            and can_prepare_packed_kv(
                k[:, 0],
                index_k[:, 0],
                self.k_norm.raw_weight,
                self.index_k_norm.raw_weight,
                rope_freqs,
            )
            and torch.cuda.get_device_capability(k.device) == (10, 3)
        )
        fuse_index_k = fused_qkk is not None or (
            meta.is_decode
            and cp is None
            and 0 < tokens <= 160
            and rope_freqs is not None
            and isinstance(self.index_k_norm, M3ProGemmaRMSNorm)
            and can_prepare_index_k(
                index_k[:, 0], self.index_k_norm.raw_weight, rope_freqs
            )
            and torch.cuda.get_device_capability(index_k.device) == (10, 3)
        )
        if not fuse_q:
            q = self._norm_heads(self.q_norm, q)
        if fuse_kv_pack:
            if not fuse_q:
                rope_prefix_reorder_inplace(q, rope_freqs, self.rotary_dim)
        else:
            if not fuse_k:
                k = self._norm_heads(self.k_norm, k)
            if not fuse_index_k:
                index_k = self._norm_heads(self.index_k_norm, index_k)
                self._apply_index_rope(index_k, meta.query_positions, rope_freqs)
                index_k = index_k.contiguous()
            if fuse_q:
                if not fuse_k:
                    rope_prefix_reorder_inplace(k, rope_freqs, self.rotary_dim)
            elif fuse_k:
                rope_prefix_reorder_inplace(q, rope_freqs, self.rotary_dim)
            else:
                self._apply_main_rope_and_reorder(
                    q, k, meta.query_positions, rope_freqs
                )
            if not fuse_k:
                k = k.contiguous()
        if not fuse_q:
            q = q.contiguous()

        if sharded is not None:
            from rtp_llm.models_py.distributed.collective_torch import Group
            from rtp_llm.models_py.modules.dsv41.cp import _cp_all_gather_into_empty

            if fuse_kv_pack:
                packed = pack_kv_rows_for_cp(
                    k[:, 0],
                    index_k[:, 0],
                    main_norm=(self.k_norm.raw_weight, self.k_norm.eps),
                    index_norm=(self.index_k_norm.raw_weight, self.index_k_norm.eps),
                    freqs=rope_freqs,
                )
            else:
                packed = pack_kv_rows_for_cp(k[:, 0], index_k[:, 0])
            with torch.profiler.record_function("m3pro.cp.sharded.fresh"):
                gathered = _cp_all_gather_into_empty(packed, Group.TP)
            for transfer in history_transfers:
                transfer.wait()
            if cp.unpad_restore_is_prefix:
                gathered = gathered[: cp.seq_len_full]
                restore_rows = None
            else:
                restore_rows = cp.unpad_restore
            write_packed_kv_rows(
                gathered,
                meta.main_slots,
                meta.index_slots,
                meta.main_cache,
                meta.index_cache,
                restore_rows=restore_rows,
                reader=(sharded.reader_slots, sharded.main_cache, sharded.index_cache),
            )
            meta = replace(
                meta,
                main_block_table=sharded.block_table,
                index_block_table=sharded.block_table,
                main_cache=sharded.main_cache,
                index_cache=sharded.index_cache,
            )
        elif (
            _CP_PACKED_KV
            and isinstance(selected_blocks, tuple)
            and cp is not None
            and cp.cp_size in (4, 8)
            and cp.gather_restore_positions is None
            and k.dtype == index_k.dtype == torch.bfloat16
        ):
            from rtp_llm.models_py.modules.dsv41.cp import cp_all_gather_rank_major

            packed = pack_kv_rows_for_cp(k[:, 0], index_k[:, 0])
            gathered = cp_all_gather_rank_major(
                packed, cp, profile_name="m3pro.cp.packed_kv"
            )
            if cp.unpad_restore_is_prefix:
                gathered = gathered[: cp.seq_len_full]
                restore_rows = None
            else:
                restore_rows = cp.unpad_restore
            write_packed_kv_rows(
                gathered,
                meta.main_slots,
                meta.index_slots,
                meta.main_cache,
                meta.index_cache,
                restore_rows=restore_rows,
            )
        else:
            if cp is not None:
                from rtp_llm.models_py.modules.dsv41.cp import cp_all_gather_full

                k = cp_all_gather_full(
                    k.view(tokens, -1), cp, profile_name="m3pro.cp.main_k"
                ).view(-1, 1, 256)
                index_k = cp_all_gather_full(
                    index_k.view(tokens, -1), cp, profile_name="m3pro.cp.index_k"
                ).view(-1, 1, 128)
            if fuse_k:
                prepare_and_store_main_k(
                    k[:, 0],
                    self.k_norm.raw_weight,
                    self.k_norm.eps,
                    rope_freqs,
                    meta.main_slots,
                    meta.main_cache,
                )
            else:
                write_main_k(k[:, 0], meta.main_slots, meta.main_cache)
            if fuse_index_k:
                write_index_k(
                    index_k[:, 0],
                    meta.index_slots,
                    meta.index_cache,
                    norm=(self.index_k_norm.raw_weight, self.index_k_norm.eps),
                    freqs=rope_freqs,
                )
            else:
                write_index_k(index_k[:, 0], meta.index_slots, meta.index_cache)
        if isinstance(selected_blocks, tuple):
            selected_blocks = self.score_index_q(selected_blocks, meta)
        if fuse_q:
            q_fp8, q_scale = fuse_main_q(
                q, self.q_norm.raw_weight, self.q_norm.eps, rope_freqs
            )
        else:
            q_fp8, q_scale = quantize_main_q(q)
        main_k, main_scale = main_k_views(meta.main_cache)
        attention_args = (
            q_fp8,
            main_k,
            meta.main_block_table,
            selected_blocks,
            meta.query_batch_ids,
            meta.query_positions,
            meta.sequence_lengths,
        )
        attention_kwargs = dict(
            page_size=PAGE_SIZE, query_scale=q_scale, key_scale_cache=main_scale
        )
        head_tile_16 = meta.is_decode and _DECODE_HEAD_TILE_16_ENABLED
        context = None
        if (
            tokens > 0
            and q_fp8.is_cuda
            and torch.version.cuda is not None
            and torch.version.cuda.startswith("13.")
            and torch.cuda.get_device_capability(q_fp8.device) in ((10, 0), (10, 3))
        ):
            if (
                meta.is_decode
                and tokens <= 1024
                and selected_blocks.ndim in (2, 3)
                and selected_blocks.shape[-1] == 128
            ):
                from fmha_sm100 import sparse_main_decode_func

                # The MSA decode kernel expects prevalidated input metadata.
                _validate_attention_inputs(*attention_args, page_size=PAGE_SIZE)
                context = sparse_main_decode_func(
                    *attention_args,
                    **attention_kwargs,
                    enable_decode_head_tile_16=head_tile_16,
                )
            elif not meta.is_decode:
                # The public MSA prefill entry requires eager execution.
                with torch.cuda.device(q_fp8.device):
                    capturing = torch.cuda.is_current_stream_capturing()
                if not capturing:
                    from fmha_sm100 import sparse_main_prefill_func

                    context = sparse_main_prefill_func(
                        *attention_args, **attention_kwargs
                    )

        if context is None:
            context = m3pro_sparse_attention(
                *attention_args,
                **attention_kwargs,
                enable_decode_head_tile_16=head_tile_16,
                prefetch_decode_page_ids=_DECODE_PREFETCH_PAGE_IDS,
                enable_prefill_pair_query_order=(
                    _CP_PREFILL_PAIR_QUERY_ORDER
                    and not meta.is_decode
                    and cp is not None
                    and cp.cp_size == 8
                ),
            )
        return self.o_proj(context.reshape(tokens, 128 * 192).contiguous())
