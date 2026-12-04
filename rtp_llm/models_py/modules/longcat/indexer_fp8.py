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

from rtp_llm.models_py.modules.factory import LinearFactory
from rtp_llm.models_py.modules.longcat._indexer_common_triton import (
    _get_fast_topk_v2,
    fused_indexer_weights_proj,
    resolve_prefill_length_meta,
)
from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import (
    build_ragged_score_prep,
    fill_causal_topk_indices,
    fp8_indexer_paged_score_topk,
    fp8_indexer_ragged_score_topk,
    fused_indexer_qk_norm_rope_fp8_quant_cache,
    packed_kv_view,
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
        self.cos_sin_cache = global_weights[W.rope_cos_sin_cache]

    def _indexer_kv_view(self, kv_cache: LayerKVCache) -> torch.Tensor:
        return packed_kv_view(kv_cache)

    def _compute_weights(self, x: torch.Tensor) -> torch.Tensor:
        return fused_indexer_weights_proj(x, self.weights_proj_w)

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

    def _paged_score_topk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        packed_view: torch.Tensor,
        fmha_params: Any,
        kv_lens: torch.Tensor,
        block_table: torch.Tensor,
        cu_seqlens_q: Optional[torch.Tensor],
        valid_lengths: torch.Tensor,
        cuda_graph_safe: bool,
        shared_cache: Optional[Dict[str, Any]],
    ) -> torch.Tensor:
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
        )
        assert q_fp8 is not None and w_fold is not None
        return fp8_indexer_paged_score_topk(
            q_fp8,
            w_fold,
            packed_view,
            kv_lens=kv_lens,
            block_table=block_table,
            index_topk=self.index_topk,
            cu_seqlens_q=cu_seqlens_q,
            num_init_tokens=self.num_init_tokens,
            num_local_tokens=self.num_local_tokens,
            is_cuda_graph=cuda_graph_safe,
            engine_block_size=self._engine_block_size,
            valid_lengths=valid_lengths,
            shared_cache=shared_cache,
        )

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
        del cp_params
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
        prefill_meta: Optional[tuple[bool, int]] = None
        if (
            is_prefill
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
        weights = self._compute_weights(hidden_states)

        if is_prefill:
            if cuda_graph_safe or bool(attention_inputs.is_target_verify):
                kv_lens = self._get_prefill_kv_lens(
                    attention_inputs, indexer_shared_cache
                )
                return self._paged_score_topk(
                    q,
                    k,
                    weights,
                    packed_view,
                    fmha_params,
                    kv_lens,
                    attention_inputs.kv_cache_kernel_block_id_device,
                    attention_inputs.cu_seqlens_device,
                    fmha_params.expanded_seq_lens,
                    cuda_graph_safe,
                    indexer_shared_cache,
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

            kv_lens = self._get_prefill_kv_lens(attention_inputs, indexer_shared_cache)
            return self._paged_score_topk(
                q,
                k,
                weights,
                packed_view,
                fmha_params,
                kv_lens,
                attention_inputs.kv_cache_kernel_block_id_device,
                attention_inputs.cu_seqlens_device,
                fmha_params.expanded_seq_lens,
                cuda_graph_safe,
                indexer_shared_cache,
            )

        kv_lens = attention_inputs.sequence_lengths_plus_1_device
        return self._paged_score_topk(
            q,
            k,
            weights,
            packed_view,
            fmha_params,
            kv_lens,
            attention_inputs.kv_cache_kernel_block_id_device,
            None,
            kv_lens,
            cuda_graph_safe,
            indexer_shared_cache,
        )
