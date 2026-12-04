"""LongCat-2.5 MLA attention module supporting dual-lane ScMoE and scaled q/kv LoRA."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.factory import LinearFactory
from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.attn_factory import MlaImplBase
from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import use_fp8_indexer
from rtp_llm.models_py.modules.longcat._mla_prep_triton import fused_split_qk_rmsnorm
from rtp_llm.models_py.modules.longcat.indexer_bf16 import LongCatBf16Indexer
from rtp_llm.models_py.modules.longcat.indexer_fp8 import LongCatFp8Indexer
from rtp_llm.ops import (
    AttentionConfigs,
    HWKernelConfig,
    KvCacheDataType,
    ParallelismConfig,
)
from rtp_llm.ops.compute_ops import LayerKVCache
from rtp_llm.utils.model_weight import W


class LongCatMlaAttention(nn.Module):
    """MLA attention for LongCat-2.5 Lane 0 (with DSA indexer) and Lane 1 (reused top-k).

    Key semantics matching LongCat-2.5 / SGLang reference:
      - ``q_lora`` passed to the indexer is **unscaled** (post-``q_a_layernorm``).
      - If ``mla_scale_q_lora`` is enabled, ``q_b_proj`` receives
        ``q_c * (hidden_size / q_lora_rank) ** 0.5``.
      - If ``mla_scale_kv_lora`` is enabled, ``compressed_kv`` is scaled by
        ``(hidden_size / kv_lora_rank) ** 0.5`` after ``kv_a_layernorm``.
      - Lane 1 (``has_indexer=False``) wraps opaque ``"attn1_kv"`` uint8 storage as a
        typed BF16 or FP8 ``LayerKVCache`` so standard MLA/Sparse-MLA ops and ``WriteCacheStoreOp``
        operate without C++ modifications.
    """

    def __init__(
        self,
        attn_config: AttentionConfigs,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        layer_idx: int,
        hidden_size: int,
        layernorm_eps: float,
        quant_config: object,
        hw_kernel_config: Optional[HWKernelConfig] = None,
        global_weights: Optional[Dict[str, torch.Tensor]] = None,
        *,
        lane: int = 0,
        mla_scale_q_lora: bool = False,
        mla_scale_kv_lora: bool = False,
        index_init_tokens: int = 16,
        index_local_tokens: int = 1024,
    ):
        super().__init__()
        self.attn_config = attn_config
        self.parallelism_config = parallelism_config
        self.layer_idx = layer_idx
        self.lane = lane
        self.hidden_size = int(hidden_size)
        self.num_heads = (
            attn_config.head_num // self.parallelism_config.get_attn_tp_size()
        )
        self.qk_nope_head_dim = attn_config.nope_head_dim
        self.qk_rope_head_dim = attn_config.rope_head_dim
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.kv_lora_rank = attn_config.kv_lora_rank
        self.v_head_dim = attn_config.v_head_dim
        self.q_lora_rank = attn_config.q_lora_rank

        self.q_lora_scale = (
            (self.hidden_size / self.q_lora_rank) ** 0.5
            if (mla_scale_q_lora and self.q_lora_rank > 0)
            else 1.0
        )
        self.kv_lora_scale = (
            (self.hidden_size / self.kv_lora_rank) ** 0.5
            if (mla_scale_kv_lora and self.kv_lora_rank > 0)
            else 1.0
        )

        if lane == 0:
            fused_w_k, fused_s_k = W.mla_fusedqkrope_w, W.mla_fusedqkrope_s
            q_a_ln_k = W.mla_q_a_ln_gamma
            q_b_w_k, q_b_s_k = W.mla_q_b_w, W.mla_q_b_s
            kv_a_ln_k = W.mla_kv_a_ln_gamma
            o_w_k, o_s_k, o_b_k = W.attn_o_w, W.attn_o_s, W.attn_o_b
            self.kv_tag = "default"
        else:
            fused_w_k, fused_s_k = W.lc_attn1_fusedqkrope_w, W.lc_attn1_fusedqkrope_s
            q_a_ln_k = W.lc_attn1_q_a_ln_gamma
            q_b_w_k, q_b_s_k = W.lc_attn1_q_b_w, W.lc_attn1_q_b_s
            kv_a_ln_k = W.lc_attn1_kv_a_ln_gamma
            o_w_k, o_s_k, o_b_k = W.lc_attn1_o_w, W.lc_attn1_o_s, None
            self.kv_tag = "attn1_kv"

        self.has_indexer = lane == 0 and bool(attn_config.is_sparse)
        if self.has_indexer:
            assert global_weights is not None
            indexer_cls = (
                LongCatFp8Indexer
                if use_fp8_indexer(attn_config)
                else LongCatBf16Indexer
            )
            self.indexer: Optional[Any] = indexer_cls(
                attn_config=attn_config,
                weights=weights,
                global_weights=global_weights,
                layer_idx=layer_idx,
                layernorm_eps=layernorm_eps,
                quant_config=quant_config,
                hw_kernel_config=hw_kernel_config,
                parallelism_config=parallelism_config,
                index_init_tokens=index_init_tokens,
                index_local_tokens=index_local_tokens,
            )
        else:
            self.indexer = None

        self.fused_qkv_a_proj = LinearFactory.create_linear_from_weights(
            weights,
            fused_w_k,
            fused_s_k,
            None,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
        )
        self.q_a_layernorm = RMSNorm(weights[q_a_ln_k], eps=layernorm_eps)
        self.q_b_proj = LinearFactory.create_linear_from_weights(
            weights,
            q_b_w_k,
            q_b_s_k,
            None,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
        )
        self.kv_a_layernorm = RMSNorm(weights[kv_a_ln_k], eps=layernorm_eps)
        self.layernorm_eps = float(layernorm_eps)
        self._norm_cache: Dict[
            str, tuple[torch.Tensor, int, int, torch.device, torch.dtype, torch.Tensor]
        ] = {}
        self._opaque_attn1_cache: Optional[
            tuple[LayerKVCache, torch.Tensor, int, int, LayerKVCache]
        ] = None
        self._get_effective_ln_weight(
            self.kv_a_layernorm.weight, self.kv_lora_scale, "kv"
        )
        if not self.has_indexer:
            self._get_effective_ln_weight(
                self.q_a_layernorm.weight, self.q_lora_scale, "q"
            )
        self.o_proj = LinearFactory.create_linear_from_weights(
            weights,
            o_w_k,
            o_s_k,
            o_b_k,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
        )

    def _get_effective_ln_weight(
        self,
        norm_weight: torch.Tensor,
        scale: float,
        cache_key: str,
    ) -> torch.Tensor:
        if scale == 1.0:
            return norm_weight
        ver = 0 if norm_weight.is_inference() else norm_weight._version
        ptr = norm_weight.data_ptr()
        dev = norm_weight.device
        dtype = norm_weight.dtype
        cached = self._norm_cache[cache_key] if cache_key in self._norm_cache else None
        if (
            cached is not None
            and cached[0] is norm_weight
            and cached[1] == ptr
            and cached[2] == ver
            and cached[3] == dev
            and cached[4] == dtype
        ):
            return cached[5]
        effective = (norm_weight.detach().float() * scale).contiguous()
        self._norm_cache[cache_key] = (norm_weight, ptr, ver, dev, dtype, effective)
        return effective

    def _wrap_opaque_attn1_cache(
        self, raw_cache: Optional[LayerKVCache]
    ) -> Optional[LayerKVCache]:
        if raw_cache is None:
            return None
        base = raw_cache.kv_cache_base
        if base.dtype == torch.uint8:
            blk_sz = raw_cache.seq_size_per_block
            base_ptr = base.data_ptr()
            cached = self._opaque_attn1_cache
            if (
                cached is not None
                and cached[0] is raw_cache
                and cached[1] is base
                and cached[2] == base_ptr
                and cached[3] == blk_sz
            ):
                return cached[4]
            if self.attn_config.kv_cache_dtype == KvCacheDataType.FP8:
                fp8_entry_dim = (
                    self.kv_lora_rank
                    + (self.kv_lora_rank // 128) * 4
                    + self.qk_rope_head_dim * 2
                )
                if (
                    base.dim() == 3
                    and base.shape[1] == blk_sz
                    and base.shape[2] == fp8_entry_dim
                ):
                    typed_base = base
                else:
                    flat = base.reshape(base.shape[0], -1)
                    typed_base = flat[:, : blk_sz * fp8_entry_dim].view(
                        -1, blk_sz, fp8_entry_dim
                    )
            else:
                bf16_entry_dim = self.kv_lora_rank + self.qk_rope_head_dim
                if (
                    base.dim() == 3
                    and base.shape[1] == blk_sz
                    and base.shape[2] == bf16_entry_dim * 2
                ):
                    typed_base = base.view(torch.bfloat16)
                else:
                    flat = base.reshape(base.shape[0], -1)
                    typed_base = (
                        flat[:, : blk_sz * bf16_entry_dim * 2]
                        .view(torch.bfloat16)
                        .view(-1, blk_sz, bf16_entry_dim)
                    )
            wrapped = LayerKVCache(
                typed_base,
                blk_sz,
                raw_cache.layer_id,
                raw_cache.tag,
                raw_cache.kv_scale_base,
            )
            self._opaque_attn1_cache = (raw_cache, base, base_ptr, blk_sz, wrapped)
            return wrapped
        return raw_cache

    def _run_indexer(
        self,
        hidden_states: torch.Tensor,
        q_c_unscaled: torch.Tensor,
        indexer_kv_cache: Optional[LayerKVCache],
        indexer_fmha_impl: MlaImplBase,
        indexer_shared_cache: Optional[Dict[str, Any]] = None,
    ) -> Optional[torch.Tensor]:
        if self.indexer is None or indexer_kv_cache is None:
            return None
        topk_indices = self.indexer(
            hidden_states=hidden_states,
            q_lora=q_c_unscaled,
            kv_cache=indexer_kv_cache,
            fmha_params=indexer_fmha_impl.fmha_params,
            attention_inputs=indexer_fmha_impl.attn_inputs,
            use_fast_path=not indexer_fmha_impl.is_sparse(),
            cp_params=indexer_fmha_impl.cp_params,
            is_cuda_graph=bool(indexer_fmha_impl.is_cuda_graph),
            indexer_shared_cache=indexer_shared_cache,
        )
        attn_inputs = indexer_fmha_impl.attn_inputs
        write_store = indexer_fmha_impl.write_cache_store_impl
        if attn_inputs.is_prefill and write_store is not None:
            common.apply_write_cache_store(write_store, attn_inputs, indexer_kv_cache)
        elif (
            attn_inputs.is_prefill
            and attn_inputs.cache_store_inputs is not None
            and attn_inputs.cache_store_writer is not None
        ):
            attn_inputs.cache_store_writer.write(
                attn_inputs.cache_store_inputs, indexer_kv_cache
            )
        return topk_indices

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: Mapping[str, MlaImplBase],
        kv_cache: Optional[Mapping[str, Optional[LayerKVCache]]] = None,
        shared_topk_indices: Optional[torch.Tensor] = None,
        indexer_shared_cache: Optional[Dict[str, Any]] = None,
        *,
        skip_allreduce: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.has_indexer:
            assert "default" in fmha_impl and "indexer_kv" in fmha_impl
            default_fmha_impl = fmha_impl["default"]
            indexer_fmha_impl = fmha_impl["indexer_kv"]
            if kv_cache is None:
                default_kv_cache = None
                indexer_kv_cache = None
            else:
                default_kv_cache = kv_cache["default"]
                indexer_kv_cache = kv_cache["indexer_kv"]
        else:
            default_fmha_impl = fmha_impl[self.kv_tag]
            raw_kv = (
                kv_cache[self.kv_tag]
                if (kv_cache is not None and self.kv_tag in kv_cache)
                else None
            )
            default_kv_cache = (
                self._wrap_opaque_attn1_cache(raw_kv) if self.lane == 1 else raw_kv
            )
            indexer_fmha_impl = None
            indexer_kv_cache = None

        input_shape = hidden_states.shape[:-1]
        fused_qkv = self.fused_qkv_a_proj(hidden_states)
        kv_ln_w = self._get_effective_ln_weight(
            self.kv_a_layernorm.weight, self.kv_lora_scale, "kv"
        )
        if self.has_indexer:
            q_for_b, q_c, compressed_kv, k_pe = fused_split_qk_rmsnorm(
                fused_qkv,
                q_ln_weight=self.q_a_layernorm.weight,
                kv_ln_weight=kv_ln_w,
                q_lora_rank=self.q_lora_rank,
                kv_lora_rank=self.kv_lora_rank,
                rope_dim=self.qk_rope_head_dim,
                eps=self.layernorm_eps,
                q_scale=self.q_lora_scale,
                kv_scale=1.0,
                return_unscaled_q=True,
            )
        else:
            q_ln_w = self._get_effective_ln_weight(
                self.q_a_layernorm.weight, self.q_lora_scale, "q"
            )
            q_for_b, q_c, compressed_kv, k_pe = fused_split_qk_rmsnorm(
                fused_qkv,
                q_ln_weight=q_ln_w,
                kv_ln_weight=kv_ln_w,
                q_lora_rank=self.q_lora_rank,
                kv_lora_rank=self.kv_lora_rank,
                rope_dim=self.qk_rope_head_dim,
                eps=self.layernorm_eps,
                q_scale=1.0,
                kv_scale=1.0,
                return_unscaled_q=False,
            )
        q_view = self.q_b_proj(q_for_b).reshape(-1, self.num_heads, self.q_head_dim)

        topk_indices = shared_topk_indices
        if self.has_indexer and indexer_fmha_impl is not None:
            assert q_c is not None
            topk_indices = self._run_indexer(
                hidden_states=hidden_states,
                q_c_unscaled=q_c,
                indexer_kv_cache=indexer_kv_cache,
                indexer_fmha_impl=indexer_fmha_impl,
                indexer_shared_cache=indexer_shared_cache,
            )

        fmha_topk = topk_indices if default_fmha_impl.is_sparse() else None
        attn_output = default_fmha_impl.forward(
            q_view,
            compressed_kv,
            k_pe,
            default_kv_cache,
            self.layer_idx,
            fmha_topk,
        )

        if attn_output is not None:
            attn_output = attn_output.reshape(
                *input_shape, self.num_heads * self.v_head_dim
            )
        else:
            attn_output = torch.zeros(
                (*input_shape, self.num_heads * self.v_head_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )

        attn_output = self.o_proj(attn_output)
        if not skip_allreduce and self.parallelism_config.get_attn_tp_size() > 1:
            attn_output = all_reduce(attn_output, group=Group.TP)
        return attn_output, topk_indices
