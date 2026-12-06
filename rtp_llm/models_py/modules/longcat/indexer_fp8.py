"""LongCat-2.5 FP8 DSA Indexer module (DeepGEMM MQA logits, sm90+).

Same module interface and window semantics as :class:`LongCatBf16Indexer`,
but the indexer KV cache is FP8-packed (132B/token: 128 FP8 + 4B fp32 scale)
and the score path runs ``deep_gemm.fp8_paged_mqa_logits`` /
``fp8_mqa_logits``.

On by default wherever deep_gemm is available on sm90+ with a supported shape
(see :func:`use_fp8_indexer`); :class:`LongCatBf16Indexer` remains the fallback
for unsupported shapes or SM<90.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import nn

from rtp_llm.models_py.distributed.collective_torch import Group, all_gather
from rtp_llm.models_py.modules.factory import LinearFactory
from rtp_llm.models_py.modules.longcat._indexer_common_triton import (
    _get_fast_topk_v2,
    can_use_mm_out_fp32,
    fused_indexer_q_k_norm_rope,
    fused_indexer_weights_proj,
    resolve_cp_max_kv_len,
    resolve_prefill_length_meta,
    split_fp32_weights_proj_triplet_t,
)
from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import (
    build_ragged_score_prep,
    fill_causal_topk_indices,
    fp8_indexer_paged_score_topk,
    fp8_indexer_ragged_score_topk,
    fused_indexer_qk_norm_rope_fp8_quant_cache,
    gather_full_k_fp8,
    packed_kv_view,
    quantize_k_into_cache,
    quantize_k_rows,
    quantize_q_fold,
)
from rtp_llm.ops import AttentionConfigs, HWKernelConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache
from rtp_llm.utils.model_weight import W


class LongCatFp8Indexer(nn.Module):
    """FP8 DeepSeek-style Sparse Attention Indexer for LongCat-2.5."""

    def __init__(
        self,
        attn_config: AttentionConfigs,
        weights: Dict[str, torch.Tensor],
        global_weights: Dict[str, torch.Tensor],
        layer_idx: int,
        layernorm_eps: float,
        quant_config: object,
        hw_kernel_config: Optional[HWKernelConfig] = None,
        parallelism_config: Optional[ParallelismConfig] = None,
        index_init_tokens: int = 16,
        index_local_tokens: int = 1024,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.index_n_heads = int(attn_config.indexer_head_num)
        self.index_head_dim = int(attn_config.indexer_head_dim)
        self.index_topk = int(attn_config.indexer_topk)
        self.rope_head_dim = int(attn_config.rope_head_dim)
        self.is_neox_style = bool(attn_config.rope_config.indexer_is_neox_style)
        self.eps = float(layernorm_eps)
        self.parallelism_config = parallelism_config
        self.num_init_tokens = int(index_init_tokens)
        self.num_local_tokens = int(index_local_tokens)
        self.head_gate_scale = (self.index_n_heads**-0.5) * (self.index_head_dim**-0.5)

        self.wq_b = LinearFactory.create_linear_from_weights(
            weights,
            W.mla_indexer_qb_w,
            W.mla_indexer_qb_s,
            None,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
        )
        self.wk = LinearFactory.create_linear_from_weights(
            weights,
            W.mla_indexer_k_w,
            W.mla_indexer_k_s,
            None,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
        )
        self.k_norm_weight = weights[W.mla_indexer_k_norm_w]

        wp = weights[W.mla_indexer_weights_proj_w]
        self.weights_proj_w = (wp.T.float() * self.head_gate_scale).contiguous()
        self._wp_src: Optional[torch.Tensor] = None
        self._wp_ver: int = -1
        self._wp_triplet_t: Optional[torch.Tensor] = None
        if self.weights_proj_w.is_cuda and can_use_mm_out_fp32():
            self._wp_src = self.weights_proj_w
            self._wp_ver = self.weights_proj_w._version
            self._wp_triplet_t = split_fp32_weights_proj_triplet_t(self.weights_proj_w)

        self.cos_sin_cache = global_weights[W.rope_cos_sin_cache]

    def _prefill_cp_enabled(self) -> bool:
        if self.parallelism_config is None:
            return False
        return bool(self.parallelism_config.prefill_cp_config.is_enabled())

    def _indexer_kv_view(self, kv_cache: LayerKVCache) -> torch.Tensor:
        return packed_kv_view(kv_cache)

    def _compute_weights(self, x: torch.Tensor) -> torch.Tensor:
        return fused_indexer_weights_proj(x, self.weights_proj_w)

    def _compute_weights_or_triplet(
        self, x: torch.Tensor
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if (
            int(x.shape[0]) >= 9
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.stride(-1) == 1
            and self.weights_proj_w.is_cuda
            and self.weights_proj_w.dtype == torch.float32
            and self.weights_proj_w.is_contiguous()
            and can_use_mm_out_fp32()
        ):
            wp = self.weights_proj_w
            if (
                self._wp_triplet_t is None
                or self._wp_src is not wp
                or self._wp_triplet_t.device != wp.device
                or self._wp_ver != wp._version
            ):
                self._wp_src = wp
                self._wp_ver = wp._version
                self._wp_triplet_t = split_fp32_weights_proj_triplet_t(wp)
            return None, torch.mm(x, self._wp_triplet_t, out_dtype=torch.float32)
        return fused_indexer_weights_proj(x, self.weights_proj_w), None

    def _apply_q_k_norm_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        q_positions: torch.Tensor,
        k_positions: Optional[torch.Tensor] = None,
    ):
        """RMSNorm + interleaved RoPE; K stays bf16 here (no cache write)."""
        max_pos = self.cos_sin_cache.shape[0] - 1
        q_pos_safe = q_positions.clamp(min=0, max=max_pos)
        k_pos_safe = (
            k_positions.clamp(min=0, max=max_pos) if k_positions is not None else None
        )
        return fused_indexer_q_k_norm_rope(
            q,
            k,
            self.k_norm_weight,
            self.cos_sin_cache,
            q_pos_safe,
            eps=self.eps,
            k_positions=k_pos_safe,
        )

    def _write_k_to_cache(
        self,
        packed_view: torch.Tensor,
        k_out: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if k_out.shape[0] > 0 and slot_mapping is not None:
            quantize_k_into_cache(k_out, slot_mapping, packed_view)

    @staticmethod
    def _get_prefill_kv_lens(
        attention_inputs: Any,
        shared_cache: Optional[Dict[str, Any]],
    ) -> torch.Tensor:
        cu_kv = attention_inputs.cu_kv_seqlens_device
        if shared_cache is not None:
            key = ("prefill_kv_lens", id(cu_kv))
            if key in shared_cache:
                return shared_cache[key]
            kv_lens = cu_kv[1:] - cu_kv[:-1]
            shared_cache[key] = kv_lens
            return kv_lens
        return cu_kv[1:] - cu_kv[:-1]

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        fmha_params: Any,
        attention_inputs: Any,
        use_fast_path: bool = False,
        cp_params: Any = None,
        is_cuda_graph: bool = False,
        indexer_shared_cache: Optional[Dict[str, Any]] = None,
    ) -> Optional[torch.Tensor]:
        if kv_cache is None:
            return None

        packed_view = self._indexer_kv_view(kv_cache)
        self._engine_block_size = int(kv_cache.seq_size_per_block)
        cuda_graph_safe = is_cuda_graph or torch.cuda.is_current_stream_capturing()

        if use_fast_path:
            k = self.wk(hidden_states)
            fused_indexer_qk_norm_rope_fp8_quant_cache(
                q=None,
                k=k,
                k_norm_weight=self.k_norm_weight,
                cos_sin_cache=self.cos_sin_cache,
                q_positions=None,
                weights=None,
                packed_cache=packed_view,
                slot_mapping=fmha_params.slot_mapping,
                eps=self.eps,
                k_positions=fmha_params.positions_d,
                return_contig_k=False,
            )
            return None

        is_prefill = bool(attention_inputs.is_prefill)
        prefill_cp = is_prefill and self._prefill_cp_enabled()
        prefill_meta: Optional[tuple[bool, int]] = None
        if (
            is_prefill
            and not prefill_cp
            and not cuda_graph_safe
            and not bool(attention_inputs.is_target_verify)
        ):
            has_prefix, max_kv = resolve_prefill_length_meta(
                attention_inputs,
                fallback_max_input=int(hidden_states.shape[0]),
                shared_cache=indexer_shared_cache,
            )
            prefill_meta = (has_prefix, max_kv)
            t_tok = int(hidden_states.shape[0])
            if (
                not has_prefix
                and self.index_topk == 2048
                and 0 < max_kv <= 2048
                and _get_fast_topk_v2() is not None
            ):
                k = self.wk(hidden_states)
                fused_indexer_qk_norm_rope_fp8_quant_cache(
                    q=None,
                    k=k,
                    k_norm_weight=self.k_norm_weight,
                    cos_sin_cache=self.cos_sin_cache,
                    q_positions=None,
                    weights=None,
                    packed_cache=packed_view,
                    slot_mapping=fmha_params.slot_mapping,
                    eps=self.eps,
                    k_positions=fmha_params.positions_d,
                    return_contig_k=False,
                )
                if t_tok == 0:
                    return torch.empty(
                        (0, self.index_topk), device=k.device, dtype=torch.int32
                    )
                _, _, _, _, eff_valid_lengths, eff_max_kv = build_ragged_score_prep(
                    t_tok,
                    int(k.shape[0]),
                    k.device,
                    attention_inputs.cu_kv_seqlens_device,
                    attention_inputs.cu_seqlens_device,
                    None,
                    max_kv,
                    None,
                    None,
                    fmha_params.expanded_seq_lens,
                    shared_cache=indexer_shared_cache,
                )
                if eff_max_kv == 0 or int(k.shape[0]) == 0:
                    return torch.full(
                        (t_tok, self.index_topk),
                        -1,
                        device=k.device,
                        dtype=torch.int32,
                    )
                return fill_causal_topk_indices(eff_valid_lengths, 2048)

        q = self.wq_b(q_lora).view(-1, self.index_n_heads, self.index_head_dim)
        k = self.wk(hidden_states)

        if prefill_cp:
            assert cp_params is not None, "cp_params is required for CP prefill indexer"
            local_ids = cp_params.total_local_ids
            if (
                cp_params.full_rope_pos_ids is not None
                and cp_params.full_rope_pos_ids.shape[0] == q.shape[0]
            ):
                pos = cp_params.full_rope_pos_ids
            elif cp_params.full_rope_pos_ids is not None and local_ids.numel() > 0:
                pos = q.new_zeros(
                    (q.shape[0],), dtype=cp_params.full_rope_pos_ids.dtype
                )
                pos[local_ids] = cp_params.full_rope_pos_ids[local_ids]
            else:
                pos = q.new_zeros((q.shape[0],), dtype=torch.int32)
            q_out, k_out = self._apply_q_k_norm_rope(q, k, q_positions=pos)
            gathered_k = all_gather(k_out.contiguous(), group=Group.TP).reshape(
                -1, self.index_head_dim
            )
            restored_k = gathered_k[cp_params.kv_restore_unpad_indices]
            self._write_k_to_cache(
                packed_view, restored_k.contiguous(), fmha_params.slot_mapping
            )

            if local_ids.numel() == 0:
                return None

            weights = self._compute_weights(hidden_states)
            q0 = q_out[local_ids].contiguous()
            w0 = weights[local_ids].contiguous()
            q_pos0 = pos[local_ids].contiguous()
            q_req0 = cp_params.precomputed_req_ids.contiguous()

            if restored_k.shape[0] == cp_params.total_kv_len:
                k_fp8, k_scale = quantize_k_rows(restored_k.contiguous())
            else:
                k_fp8, k_scale = self._gather_full_k_fp8(
                    packed_view,
                    attention_inputs.kv_cache_kernel_block_id_device,
                    cp_params.cu_kv_seqlens_global,
                    cp_params.total_kv_len,
                )
            q_fp8, w_fold = quantize_q_fold(q0, w0)
            cp_max_kv = resolve_cp_max_kv_len(
                attention_inputs, cp_params, indexer_shared_cache
            )
            return fp8_indexer_ragged_score_topk(
                q_fp8,
                w_fold,
                k_fp8,
                k_scale,
                k_cu_seqlens=cp_params.cu_kv_seqlens_global,
                q_cu_seqlens=None,
                index_topk=self.index_topk,
                num_init_tokens=self.num_init_tokens,
                num_local_tokens=self.num_local_tokens,
                prefix_lens=None,
                max_kv_len=cp_max_kv,
                q_req_ids=q_req0,
                q_positions=q_pos0,
                valid_lengths=cp_params.precomputed_lengths,
                shared_cache=indexer_shared_cache,
            )

        if is_prefill:
            weights, weights_triplet = self._compute_weights_or_triplet(hidden_states)

            if cuda_graph_safe or bool(attention_inputs.is_target_verify):
                q_fp8, w_fold, _, _ = fused_indexer_qk_norm_rope_fp8_quant_cache(
                    q=q,
                    k=k,
                    k_norm_weight=self.k_norm_weight,
                    cos_sin_cache=self.cos_sin_cache,
                    q_positions=fmha_params.positions_d,
                    weights=weights,
                    packed_cache=packed_view,
                    slot_mapping=fmha_params.slot_mapping,
                    eps=self.eps,
                    return_contig_k=False,
                    weights_triplet=weights_triplet,
                )
                assert q_fp8 is not None and w_fold is not None
                block_table = attention_inputs.kv_cache_kernel_block_id_device
                kv_lens = self._get_prefill_kv_lens(
                    attention_inputs, indexer_shared_cache
                )
                return fp8_indexer_paged_score_topk(
                    q_fp8,
                    w_fold,
                    packed_view,
                    kv_lens=kv_lens,
                    block_table=block_table,
                    index_topk=self.index_topk,
                    cu_seqlens_q=attention_inputs.cu_seqlens_device,
                    num_init_tokens=self.num_init_tokens,
                    num_local_tokens=self.num_local_tokens,
                    is_cuda_graph=cuda_graph_safe,
                    engine_block_size=self._engine_block_size,
                    valid_lengths=fmha_params.expanded_seq_lens,
                    shared_cache=indexer_shared_cache,
                )

            assert prefill_meta is not None
            has_prefix, max_kv = prefill_meta
            if not has_prefix:
                q_fp8, w_fold, k_fp8, k_scale = (
                    fused_indexer_qk_norm_rope_fp8_quant_cache(
                        q=q,
                        k=k,
                        k_norm_weight=self.k_norm_weight,
                        cos_sin_cache=self.cos_sin_cache,
                        q_positions=fmha_params.positions_d,
                        weights=weights,
                        packed_cache=packed_view,
                        slot_mapping=fmha_params.slot_mapping,
                        eps=self.eps,
                        return_contig_k=True,
                        weights_triplet=weights_triplet,
                    )
                )
                assert (
                    q_fp8 is not None
                    and w_fold is not None
                    and k_fp8 is not None
                    and k_scale is not None
                )
                return fp8_indexer_ragged_score_topk(
                    q_fp8,
                    w_fold,
                    k_fp8,
                    k_scale,
                    k_cu_seqlens=attention_inputs.cu_kv_seqlens_device,
                    q_cu_seqlens=attention_inputs.cu_seqlens_device,
                    index_topk=self.index_topk,
                    num_init_tokens=self.num_init_tokens,
                    num_local_tokens=self.num_local_tokens,
                    prefix_lens=None,
                    max_kv_len=max_kv,
                    valid_lengths=fmha_params.expanded_seq_lens,
                    shared_cache=indexer_shared_cache,
                )

            q_fp8, w_fold, _, _ = fused_indexer_qk_norm_rope_fp8_quant_cache(
                q=q,
                k=k,
                k_norm_weight=self.k_norm_weight,
                cos_sin_cache=self.cos_sin_cache,
                q_positions=fmha_params.positions_d,
                weights=weights,
                packed_cache=packed_view,
                slot_mapping=fmha_params.slot_mapping,
                eps=self.eps,
                return_contig_k=False,
                weights_triplet=weights_triplet,
            )
            assert q_fp8 is not None and w_fold is not None
            kv_lens = self._get_prefill_kv_lens(attention_inputs, indexer_shared_cache)
            return fp8_indexer_paged_score_topk(
                q_fp8,
                w_fold,
                packed_view,
                kv_lens=kv_lens,
                block_table=attention_inputs.kv_cache_kernel_block_id_device,
                index_topk=self.index_topk,
                cu_seqlens_q=attention_inputs.cu_seqlens_device,
                num_init_tokens=self.num_init_tokens,
                num_local_tokens=self.num_local_tokens,
                is_cuda_graph=cuda_graph_safe,
                engine_block_size=self._engine_block_size,
                valid_lengths=fmha_params.expanded_seq_lens,
                shared_cache=indexer_shared_cache,
            )

        # Single-token decode path: strictly zero host synchronizations
        # (CUDA Graph safe).
        weights, weights_triplet = self._compute_weights_or_triplet(hidden_states)
        q_fp8, w_fold, _, _ = fused_indexer_qk_norm_rope_fp8_quant_cache(
            q=q,
            k=k,
            k_norm_weight=self.k_norm_weight,
            cos_sin_cache=self.cos_sin_cache,
            q_positions=fmha_params.positions_d,
            weights=weights,
            packed_cache=packed_view,
            slot_mapping=fmha_params.slot_mapping,
            eps=self.eps,
            return_contig_k=False,
            weights_triplet=weights_triplet,
        )
        assert q_fp8 is not None and w_fold is not None
        block_table = attention_inputs.kv_cache_kernel_block_id_device
        kv_lens = attention_inputs.sequence_lengths_plus_1_device

        return fp8_indexer_paged_score_topk(
            q_fp8,
            w_fold,
            packed_view,
            kv_lens=kv_lens,
            block_table=block_table,
            index_topk=self.index_topk,
            cu_seqlens_q=None,
            num_init_tokens=self.num_init_tokens,
            num_local_tokens=self.num_local_tokens,
            is_cuda_graph=cuda_graph_safe,
            engine_block_size=self._engine_block_size,
            valid_lengths=kv_lens,
            shared_cache=indexer_shared_cache,
        )

    def _gather_full_k_fp8(
        self,
        packed_view: torch.Tensor,
        block_table: torch.Tensor,
        cu_kv_seqlens: torch.Tensor,
        total_kv_len: int,
    ):
        """Gather ``(k_fp8 [T, 128], k_scale [T])`` from the sub-block-grouped cache."""
        return gather_full_k_fp8(
            packed_view,
            block_table,
            cu_kv_seqlens,
            total_kv_len,
            self._engine_block_size,
        )
