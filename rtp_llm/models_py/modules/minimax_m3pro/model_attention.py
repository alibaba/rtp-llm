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
    MAIN_Q_HEADS,
    MAIN_V_DIM,
    M3ProSparseAttentionWorkspace,
    _validate_attention_inputs,
    m3pro_sparse_attention,
    m3pro_sparse_attention_workspace,
)
from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import (
    PAGE_SIZE,
    can_fuse_main_q,
    fuse_main_q,
    main_k_views,
    pack_main_k_rows,
    prepare_and_store_main_k,
    quantize_main_q,
    write_main_k,
    write_packed_main_k_rows,
)
from rtp_llm.models_py.modules.minimax_m3pro.index_cache import write_compressed_index_k
from rtp_llm.models_py.modules.minimax_m3pro.host_main_kv import (
    HostMainKVHotPages,
    HostMainKVPrefetch,
    begin_host_main_kv,
    stage_host_main_kv,
)
from rtp_llm.models_py.modules.minimax_m3pro.gemma_norm import (
    gemma_rms_norm,
    gemma_rms_res_norm,
)
from rtp_llm.models_py.modules.minimax_m3pro.indexer import (
    index_score_topk_shared,
    quantize_index_q,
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
_DECODE_FUSED_QK_GEMM = os.environ.get("RTP_LLM_M3PRO_DECODE_FUSED_QKK_GEMM") == "1"
_QK_WEIGHT_KEYS = (MAIN_Q_WEIGHT, MAIN_K_WEIGHT)
_QK_SCALE_KEYS = (MAIN_Q_SCALE, MAIN_K_SCALE)
_QK_WIDTHS = (128 * 256, 256)


def _merge_qk_checkpoint_weights(weights: Dict[str, torch.Tensor]) -> bool:
    """Pack output-channel rows once and rebind the checkpoint's owning views."""
    matrices = tuple(weights[key] for key in _QK_WEIGHT_KEYS)
    scales = tuple(weights[key] for key in _QK_SCALE_KEYS)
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
        for matrix, scale, rows in zip(matrices, scales, _QK_WIDTHS)
    ):
        return False
    if torch.cuda.get_device_capability(q_weight.device) != (10, 3):
        return False
    merged = torch.cat(tuple(matrix.view(torch.uint8) for matrix in matrices), dim=0)
    merged_scales = torch.cat(scales, dim=0)
    weights.update(
        zip(_QK_WEIGHT_KEYS, merged.view(q_weight.dtype).split(_QK_WIDTHS))
    )
    weights.update(zip(_QK_SCALE_KEYS, merged_scales.split(_QK_WIDTHS)))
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
    index_tail: Optional[torch.Tensor] = None
    tail_block_table: Optional[torch.Tensor] = None
    tail_tokens_per_block: int = 0
    write_positions: Optional[torch.Tensor] = None
    write_requests: Optional[torch.Tensor] = None
    write_starts: Optional[torch.Tensor] = None
    write_row_starts: Optional[torch.Tensor] = None
    cp_context: Optional[object] = None
    is_decode: bool = False
    sharded_cache: Optional[M3ProShardedPrefillCache] = None
    split_attention_buffers: Optional[
        Dict[torch.cuda.Stream, tuple[M3ProSparseAttentionWorkspace, torch.Tensor]]
    ] = None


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
        self._qk_weights_merged = (
            _DECODE_FUSED_QK_GEMM
            and _DECODE_FUSED_MAIN_Q
            and _DECODE_FUSED_MAIN_K
            and _merge_qk_checkpoint_weights(weights)
        )
        self.register_buffer("_packed_qk_scale", None, persistent=False)
        self.q_proj = M3ProMXFP8Linear(weights[MAIN_Q_WEIGHT], weights[MAIN_Q_SCALE])
        self.k_proj = M3ProMXFP8Linear(weights[MAIN_K_WEIGHT], weights[MAIN_K_SCALE])
        self.o_proj = M3ProMXFP8Linear(weights[MAIN_O_WEIGHT], weights[MAIN_O_SCALE])
        self.index_q_proj = M3ProMXFP8Linear(
            weights[IDX_Q_WEIGHT], weights[IDX_Q_SCALE]
        )
        self._host_main_hot_pages = HostMainKVHotPages(capacity=256)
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

    def select_for_this_layer(
        self,
        index_input: torch.Tensor,
        meta: M3ProAttentionMetadata,
        rope_freqs: torch.Tensor,
    ) -> torch.Tensor:
        tokens = index_input.shape[0]
        if tokens and index_input.is_cuda and isinstance(self.index_q_proj, M3ProMXFP8Linear):
            quantized = quantize_activation(index_input.contiguous())
            q = self.index_q_proj.forward_quantized(*quantized)
            k = self.index_k_proj.forward_quantized(*quantized)
        else:
            q = self.index_q_proj(index_input)
            k = self.index_k_proj(index_input)
        q = q.view(tokens, 16, 128)
        k = k.view(tokens, 1, 128)
        q = self._norm_heads(self.index_q_norm, q).contiguous()
        k = self._norm_heads(self.index_k_norm, k).contiguous()
        self._apply_index_rope(q, meta.query_positions, rope_freqs)
        self._apply_index_rope(k, meta.query_positions, rope_freqs)
        q_payload, q_scales = quantize_index_q(q)

        keys = k[:, 0].contiguous()
        sharded = meta.sharded_cache
        reader_slots = reader_cache = None
        score_cache, score_table = meta.index_cache, meta.index_block_table
        if sharded is not None:
            from rtp_llm.models_py.modules.dsv41.cp import cp_all_gather_full

            history = sharded.gather_index_history_async(meta.index_cache)
            keys = cp_all_gather_full(keys, meta.cp_context, profile_name="m4.cp.index_k")
            if history is not None:
                history.wait()
            reader_slots, reader_cache = sharded.reader_slots, sharded.index_cache
            score_cache, score_table = reader_cache, sharded.block_table

        write_compressed_index_k(
            keys, meta.write_positions, meta.write_requests, meta.write_starts,
            meta.sequence_lengths, meta.write_row_starts, meta.index_slots,
            meta.index_cache, meta.tail_block_table, meta.index_tail,
            meta.tail_tokens_per_block, self.index_compress_query,
            reader_slots=reader_slots, reader_cache=reader_cache,
        )
        return index_score_topk_shared(
            q_payload, q_scales, score_cache, score_table, meta.query_batch_ids,
            meta.query_positions, meta.sequence_lengths, topk=128,
            init_blocks=self.init_blocks, local_blocks=self.local_blocks,
        ).block_indices

    def _project_fused_decode_qk(
        self,
        attn_input: torch.Tensor,
        meta: M3ProAttentionMetadata,
        freqs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        tokens = attn_input.shape[0]
        if not (
            getattr(self, "_qk_weights_merged", False)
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
        norms = (self.q_norm, self.k_norm)
        if not all(
            isinstance(norm, M3ProGemmaRMSNorm)
            and norm.raw_weight.numel() == width
            and norm.raw_weight.dtype == torch.bfloat16
            and norm.raw_weight.device == attn_input.device
            and norm.raw_weight.is_contiguous()
            for norm, width in zip(norms, (256, 256))
        ):
            return None
        projections = (self.q_proj, self.k_proj)
        weight = _joined_projection_rows(tuple(proj.weight for proj in projections))
        scales = _joined_projection_rows(tuple(proj.scale_u8 for proj in projections))
        if (
            weight is None
            or scales is None
            or weight.device != attn_input.device
            or attn_input.shape[1] != weight.shape[1]
            or weight.shape[0] != sum(_QK_WIDTHS)
            or scales.shape != (weight.shape[0], weight.shape[1] // 32)
            or torch.cuda.get_device_capability(attn_input.device) != (10, 3)
        ):
            return None
        if self._packed_qk_scale is None:
            self._packed_qk_scale = pack_weight_scale(weight, scales)
        quantized, packed = quantize_activation(attn_input.contiguous())
        qk = mxfp8_gemm(quantized, packed, weight, self._packed_qk_scale)
        q, k = qk.split(_QK_WIDTHS, dim=1)
        return (
            q.view(tokens, 128, 256),
            k.view(tokens, 1, 256),
        )

    def _project_main_inputs(
        self, attn_input: torch.Tensor, meta: M3ProAttentionMetadata
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
                for proj in (self.q_proj, self.k_proj)
            )
            and torch.cuda.get_device_capability(attn_input.device) == (10, 3)
        ):
            quantized = quantize_activation(attn_input.contiguous())
            q = self.q_proj.forward_quantized(*quantized)
            k = self.k_proj.forward_quantized(*quantized)
        else:
            q = self.q_proj(attn_input)
            k = self.k_proj(attn_input)
        return (
            q.view(tokens, 128, 256),
            k.view(tokens, 1, 256),
        )

    def prefetch_main_kv(
        self, meta: M3ProAttentionMetadata, selected: torch.Tensor,
    ) -> HostMainKVPrefetch | None:
        if meta.main_cache.device.type != "cpu" or meta.sharded_cache is not None:
            return None
        return begin_host_main_kv(
            meta.main_cache, meta.main_slots, selected.device,
            block_table=meta.main_block_table, selected=selected,
            query_batch_ids=meta.query_batch_ids,
            hot_pages=self._host_main_hot_pages if meta.is_decode else None,
            query_positions=meta.query_positions,
            init_blocks=self.init_blocks, local_blocks=self.local_blocks,
        )

    def forward(
        self,
        attn_input: torch.Tensor,
        meta: M3ProAttentionMetadata,
        selected_blocks: torch.Tensor,
        rope_freqs: torch.Tensor | None = None,
        *,
        host_prefetch: HostMainKVPrefetch | None = None,
    ) -> torch.Tensor:
        tokens = attn_input.shape[0]
        cp = meta.cp_context
        sharded = meta.sharded_cache
        history = sharded.gather_main_history_async(meta.main_cache) if sharded else None
        fused_qk = (
            self._project_fused_decode_qk(attn_input, meta, rope_freqs)
            if _DECODE_FUSED_QK_GEMM
            else None
        )
        q, k = self._project_main_inputs(attn_input, meta) if fused_qk is None else fused_qk
        fuse_q = fused_qk is not None or (
            (
                (
                    _DECODE_FUSED_MAIN_Q
                    and meta.is_decode
                    and cp is None
                    and 0 < tokens <= 256
                )
                or (
                    _CP_FUSED_MAIN_Q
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
        fuse_k = fused_qk is not None or (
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
        if not fuse_q:
            q = self._norm_heads(self.q_norm, q)
        if not fuse_k:
            k = self._norm_heads(self.k_norm, k)
        if fuse_k and not fuse_q:
            rope_prefix_reorder_inplace(q, rope_freqs, self.rotary_dim)
        elif not fuse_k and fuse_q:
            rope_prefix_reorder_inplace(k, rope_freqs, self.rotary_dim)
        elif not fuse_k:
            self._apply_main_rope_and_reorder(q, k, meta.query_positions, rope_freqs)
        q = q.contiguous()
        keys = k[:, 0].contiguous()
        if sharded is not None:
            from rtp_llm.models_py.modules.dsv41.cp import cp_all_gather_full

            packed = cp_all_gather_full(pack_main_k_rows(keys), cp, profile_name="m4.cp.main_k")
            if history is not None:
                history.wait()
            if meta.main_cache.device.type == "cpu":
                with stage_host_main_kv(meta.main_cache, meta.main_slots, keys.device) as stage:
                    write_packed_main_k_rows(
                        packed, stage.write_slots, stage.cache,
                        reader_slots=sharded.reader_slots, reader=sharded.main_cache,
                    )
            else:
                write_packed_main_k_rows(
                    packed, meta.main_slots, meta.main_cache,
                    reader_slots=sharded.reader_slots, reader=sharded.main_cache,
                )
            meta = replace(meta, main_block_table=sharded.block_table, main_cache=sharded.main_cache)
        elif meta.main_cache.device.type != "cpu":
            self._store_main_k(keys, meta.main_slots, meta.main_cache, fuse_k, rope_freqs)
        if fuse_q:
            q_fp8, q_scale = fuse_main_q(
                q, self.q_norm.raw_weight, self.q_norm.eps, rope_freqs
            )
        else:
            q_fp8, q_scale = quantize_main_q(q)
        if meta.main_cache.device.type == "cpu":
            stage_request = host_prefetch or self.prefetch_main_kv(meta, selected_blocks)
            if stage_request is None:
                raise RuntimeError("Host-backed Main KV requires a staging request")
            with stage_request.consume() as stage:
                self._store_main_k(keys, stage.write_slots, stage.cache, fuse_k, rope_freqs)
                staged = replace(meta, main_cache=stage.cache, main_block_table=stage.block_table)
                context = self._attend(q_fp8, q_scale, staged, selected_blocks)
        else:
            context = self._attend(q_fp8, q_scale, meta, selected_blocks)
        return self.o_proj(context.reshape(tokens, 128 * 192).contiguous())

    def _store_main_k(self, keys, slots, cache, fuse_k, freqs):
        if fuse_k:
            prepare_and_store_main_k(
                keys, self.k_norm.raw_weight, self.k_norm.eps, freqs, slots, cache,
            )
        else:
            write_main_k(keys, slots, cache)

    def _attend(self, q_fp8, q_scale, meta, selected_blocks):
        tokens = q_fp8.shape[0]
        cp = meta.cp_context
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
            workspace = output = None
            scratch = meta.split_attention_buffers
            if scratch is not None and q_fp8.is_cuda and selected_blocks.shape[-1] == 128:
                with torch.cuda.device(q_fp8.device):
                    if not torch.cuda.is_current_stream_capturing():
                        stream = torch.cuda.current_stream()
                        buffers = scratch.get(stream)
                        if buffers is None:
                            workspace = m3pro_sparse_attention_workspace(q_fp8, selected_blocks)
                            if workspace is not None:
                                output = torch.empty(
                                    (tokens, MAIN_Q_HEADS, MAIN_V_DIM),
                                    dtype=torch.bfloat16,
                                    device=q_fp8.device,
                                )
                                scratch[stream] = (workspace, output)
                        elif buffers[1].shape[0] == tokens:
                            workspace, output = buffers
            context = m3pro_sparse_attention(
                *attention_args,
                **attention_kwargs,
                workspace=workspace,
                output=output,
                enable_decode_head_tile_16=head_tile_16,
                prefetch_decode_page_ids=_DECODE_PREFETCH_PAGE_IDS,
            )
        return context
