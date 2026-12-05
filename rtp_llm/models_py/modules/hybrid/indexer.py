from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from rtp_llm.device.device_type import DeviceType, get_device_type
from rtp_llm.models_py.distributed import pynccl_cp
from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.modules import IndexerOp, LayerNorm
from rtp_llm.models_py.modules.factory import LinearFactory
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm_mrope import (
    RotaryParamsView,
)
from rtp_llm.ops import AttentionConfigs, HWKernelConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache
from rtp_llm.utils.model_weight import W

_DEVICE_TYPE = get_device_type()
if _DEVICE_TYPE == DeviceType.Cuda:
    from rtp_llm.models_py.modules.factory.linear.impl.cuda.glm54_source_fp32_linear import (
        CudaGlm54SourceFp32Linear,
        Glm54SourceFp32Input,
    )
    from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
        CudaFp8GEMMLinear,
    )
    from rtp_llm.models_py.triton_kernels.sparse_mla.fused_logits_head_gate import (
        fused_logits_head_gate,
        normalize_projected_key,
    )
else:
    CudaGlm54SourceFp32Linear = None  # type: ignore
    Glm54SourceFp32Input = None  # type: ignore
    CudaFp8GEMMLinear = None  # type: ignore
    fused_logits_head_gate = None  # type: ignore


def _is_decode_phase(attention_inputs: Any) -> bool:
    return (
        not attention_inputs.is_prefill
        or bool(getattr(attention_inputs, "is_target_verify", False))
        or bool(getattr(attention_inputs, "is_draft_extend", False))
    )


class Indexer(nn.Module):
    """
    Indexer for DeepSeek-V3.2 DSA (DeepSeek Sparse Attention) mechanism.
    Adapted from sglang's Indexer implementation.
    """

    def __init__(
        self,
        attn_config: AttentionConfigs,
        weights: Dict[str, torch.Tensor],
        global_weights: Dict[str, torch.Tensor],
        layer_idx: int,
        layernorm_eps: float,
        quant_config: object,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
        parallelism_config: Optional[ParallelismConfig] = None,
        scale_fmt: Optional[str] = "none",
        stable_topk: bool = False,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        from rtp_llm.models_py.utils.fuse_config import fuse_kernels_enabled

        # Resolve the fusion policy once so forward does not read the config.
        self._fuse_kernels_enabled = fuse_kernels_enabled(hw_kernel_config)
        self._fuse_logits_head_gate = (
            self._fuse_kernels_enabled and fused_logits_head_gate is not None
        )

        self.index_n_heads = attn_config.indexer_head_num
        self.index_head_dim = attn_config.indexer_head_dim
        self.index_topk = attn_config.indexer_topk

        self.rope_head_dim = attn_config.rope_head_dim
        self.block_size = 128  # quantization block size (128)
        self.head_kv = 1
        self.scale_fmt = scale_fmt  # FP8 quantization format
        self.softmax_scale = self.index_head_dim**-0.5
        self.weights_scale = self.index_n_heads**-0.5
        self.blocksize = attn_config.kernel_tokens_per_block  # page size, typically 64
        # Owner (physical) block size used by the C++ KVCacheAllocator / CPSlotMapper
        # to decide page-RR ownership. bpk = owner_tpb / kernel_tpb >= 1. Mirrors the
        # DSV4 indexer's _kv_owner_tokens_per_block contract; threaded into
        # _get_topk_ragged_cp so build_indexer_cp_chunk_plan computes per-rank padded
        # local KV lens and restore indices at the owner granularity that matches
        # how prefill writes were laid out via cp_params.sharded_slot_mapping.
        kernel_tpb = int(attn_config.kernel_tokens_per_block)
        owner_tpb = int(getattr(attn_config, "tokens_per_block", kernel_tpb))
        if owner_tpb <= 0 or kernel_tpb <= 0 or owner_tpb % kernel_tpb != 0:
            owner_tpb = kernel_tpb
        self._kv_owner_tokens_per_block = owner_tpb
        self.indexer_size = self.index_head_dim / 2 + self.index_head_dim / 128 * 2
        self.is_neox_style = attn_config.rope_config.indexer_is_neox_style
        self.parallelism_config = parallelism_config

        self.wq_b = LinearFactory.create_linear_from_weights(
            weights,
            W.mla_indexer_qb_w,
            W.mla_indexer_qb_s,
            None,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
        )

        self.k_norm = LayerNorm(
            weights[W.mla_indexer_k_norm_w],
            weights[W.mla_indexer_k_norm_b],
            eps=layernorm_eps,
        )

        self.bf16_indexer_key = weights.get(W.mla_indexer_k_bf16_w)
        if self.bf16_indexer_key is None and W.mla_indexer_k_gate_w in weights:
            # Older preprocessed checkpoints stored K and gate in a single BF16
            # matrix. Recover their stored values and run the gate GEMM in FP32.
            self.bf16_indexer_key, old_gate = weights[W.mla_indexer_k_gate_w].split(
                (self.index_head_dim, self.index_n_heads), dim=0
            )
            if W.mla_indexer_weights_proj_w not in weights:
                weights = {**weights, W.mla_indexer_weights_proj_w: old_gate.T.float()}
        if self.bf16_indexer_key is None:
            self.wk = LinearFactory.create_linear_from_weights(
                weights,
                W.mla_indexer_k_w,
                W.mla_indexer_k_s,
                None,
                quant_config=quant_config,
                hw_kernel_config=hw_kernel_config,
            )

        self.weights_proj = LinearFactory.create_linear_from_weights(
            weights,
            W.mla_indexer_weights_proj_w,
            None,
            None,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
        )
        # Pre-contiguify weight for the fused Triton kernel (one-time init
        # copy). Production weight is often a transposed view [N, K] of
        # underlying [K, N] storage; the small-T per-(t,n) kernel needs
        # contiguous weight for coalesced 1D loads. Use plain attribute
        # reassignment (not `.data = ...`) — the latter does an in-place
        # `set_` of the underlying storage that leaves the tensor in a
        # state where `F.linear` under cuda-graph capture + inference_mode
        # trips PyTorch's version-counter check.
        if (
            self._fuse_logits_head_gate
            and hasattr(self.weights_proj, "weight")
            and not self.weights_proj.weight.is_contiguous()
        ):
            self.weights_proj.weight = self.weights_proj.weight.contiguous()
        self.cos_sin_cache = global_weights[W.rope_cos_sin_cache]

        # Fused RoPE kernels use equal rotary/non-rotary halves and power-of-2
        # tiles. Other supported indexer geometries retain the unfused path.
        self._fuse_kernels_enabled = self._fuse_kernels_enabled and (
            self.index_head_dim == 128
            and self.rope_head_dim == 64
            and self.index_n_heads > 0
            and self.index_n_heads & (self.index_n_heads - 1) == 0
            and self.cos_sin_cache.shape[-1] == self.rope_head_dim
        )

        self.indexer_op = IndexerOp(
            index_n_heads=self.index_n_heads,
            index_head_dim=self.index_head_dim,
            index_topk=self.index_topk,
            rope_head_dim=self.rope_head_dim,
            cos_sin_cache=self.cos_sin_cache,
            blocksize=self.blocksize,
            block_size=self.block_size,
            scale_fmt=self.scale_fmt,
            is_neox_style=self.is_neox_style,
            stable_topk=stable_topk,
            enable_fuse_kernels=self._fuse_kernels_enabled,
            schedule_cp_logits=(
                getattr(attn_config, "glm54_indexer_source_semantics", False)
                and self.cos_sin_cache.is_cuda
                and torch.cuda.get_device_capability(self.cos_sin_cache.device) == (10, 3)
            ),
            indexer_fused_topk=self._fuse_kernels_enabled
            and hw_kernel_config is not None
            and (
                hw_kernel_config.indexer_fused_topk
                or (stable_topk and hw_kernel_config.glm5_cp_opt)
            ),
        )

    def _prefill_cp_enabled(self) -> bool:
        if self.parallelism_config is None:
            return False
        return self.parallelism_config.prefill_cp_config.is_enabled()

    def _prefill_cp_fused_quant_enabled(self) -> bool:
        return self._fuse_kernels_enabled

    def _is_sparse_prefill_cp(self, attention_inputs: Any) -> bool:
        return not _is_decode_phase(attention_inputs) and self._prefill_cp_enabled()

    def _project_normalized_index_k(self, x, x_fp8=None, x_scale=None):
        if self.bf16_indexer_key is not None:
            key = torch.nn.functional.linear(x, self.bf16_indexer_key)
            if self._fuse_kernels_enabled and _DEVICE_TYPE == DeviceType.Cuda:
                return normalize_projected_key(key, self.k_norm)
        else:
            key = self._project_with_fp8(self.wk, x, x_fp8, x_scale)
        return self.k_norm(key)

    def _get_logits_head_gate(
        self, x: torch.Tensor, q_scale: torch.Tensor
    ) -> torch.Tensor:
        scale = self.softmax_scale * self.weights_scale
        if self._fuse_logits_head_gate and x.is_contiguous():
            return fused_logits_head_gate(
                x,
                q_scale,
                self.weights_proj.weight,
                scale,
                fallback_proj=self.weights_proj,
            )
        weights = self.weights_proj(x.float())
        return (weights * q_scale.reshape_as(weights) * scale).unsqueeze(-1)

    @staticmethod
    def _project_with_fp8(
        projection: nn.Module,
        activation: torch.Tensor,
        fp8_activation: Optional[torch.Tensor | Glm54SourceFp32Input],
        scales: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if Glm54SourceFp32Input is not None and isinstance(fp8_activation, Glm54SourceFp32Input):
            if isinstance(projection, CudaGlm54SourceFp32Linear):
                return projection(activation, source_quantized=fp8_activation)
            return projection(activation)
        # The MLA projections that produced these activations may use a
        # different backend or scale format than the indexer's projections.
        if (
            fp8_activation is not None
            and scales is not None
            and CudaFp8GEMMLinear is not None
            and isinstance(projection, CudaFp8GEMMLinear)
            and scales.dtype
            == (torch.int32 if projection.scale_ue8m0 else torch.float32)
        ):
            return projection(fp8_activation, input_scales=scales)
        return projection(activation)

    def _project_q_k(
        self,
        q_lora: torch.Tensor,
        x: torch.Tensor,
        x_fp8: Optional[torch.Tensor],
        x_scale: Optional[torch.Tensor],
        q_c_fp8: Optional[torch.Tensor | Glm54SourceFp32Input],
        q_c_scale: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self._project_with_fp8(self.wq_b, q_lora, q_c_fp8, q_c_scale)
        k = self._project_normalized_index_k(x, x_fp8, x_scale)
        return q.view(-1, self.index_n_heads, self.index_head_dim), k

    def _fused_forward_decode(
        self,
        q_lora: torch.Tensor,
        x: torch.Tensor,
        kv_cache: LayerKVCache,
        fmha_params: Any,
        x_fp8: Optional[torch.Tensor] = None,
        x_scale: Optional[torch.Tensor] = None,
        q_c_fp8: Optional[torch.Tensor | Glm54SourceFp32Input] = None,
        q_c_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fused decode: QK kernel does K(RoPE+Had→bf16) + Q(RoPE+Had+FP8).

        Returns (q_fp8, q_scale).
        """
        q, k = self._project_q_k(q_lora, x, x_fp8, x_scale, q_c_fp8, q_c_scale)

        q_fp8, q_scale, key = self.indexer_op.fused_rope_quant_qk(
            q, k, fmha_params.positions_d
        )
        self.indexer_op.quant_k_only(key, kv_cache, fmha_params.slot_mapping)

        return q_fp8, q_scale

    def _fused_forward_prefill_cp(
        self,
        q_lora: torch.Tensor,
        x: torch.Tensor,
        kv_cache: LayerKVCache,
        fmha_params: Any,
        cp_params: Any,
        x_fp8: Optional[torch.Tensor] = None,
        x_scale: Optional[torch.Tensor] = None,
        q_c_fp8: Optional[torch.Tensor | Glm54SourceFp32Input] = None,
        q_c_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q, k = self._project_q_k(q_lora, x, x_fp8, x_scale, q_c_fp8, q_c_scale)

        q_fp8, q_scale, key = self.indexer_op.fused_rope_quant_qk(
            q,
            k,
            cp_params.full_rope_pos_ids,
        )
        slot_mapping = (
            cp_params.sharded_slot_mapping
            if cp_params.kv_cache_sharded
            else fmha_params.slot_mapping
        )
        self.indexer_op.quant_k_cp_only(
            key,
            kv_cache,
            slot_mapping,
            cp_params.kv_restore_unpad_indices,
        )
        return q_fp8, q_scale

    def _get_q_k_bf16(
        self,
        q_lora: torch.Tensor,
        x: torch.Tensor,
        flashmla_params: Any,
        cp_params: Optional[Any],
        x_fp8: Optional[torch.Tensor] = None,
        x_scale: Optional[torch.Tensor] = None,
        q_c_fp8: Optional[torch.Tensor | Glm54SourceFp32Input] = None,
        q_c_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q, k = self._project_q_k(q_lora, x, x_fp8, x_scale, q_c_fp8, q_c_scale)

        if cp_params is not None:
            query, key = self.indexer_op.apply_rope_and_rotate_q_k_cp(
                q,
                k,
                cp_params.full_rope_pos_ids,
            )
        else:
            positions = flashmla_params.positions_d
            query, key = self.indexer_op.apply_rope_and_rotate_q_k(q, k, positions)

        return query, key

    def _get_k_bf16(
        self,
        x: torch.Tensor,
        flashmla_params: Any,
    ) -> torch.Tensor:
        k = self._project_normalized_index_k(x)
        return self.indexer_op.apply_rope_and_rotate_k(k, flashmla_params.positions_d)

    def _quantize_q_k(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        kv_cache: LayerKVCache,
        fmha_params: Any,
        attention_inputs: Any,
        cp_params: Optional[Any],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._is_sparse_prefill_cp(attention_inputs):
            assert cp_params is not None
            slot_mapping = (
                cp_params.sharded_slot_mapping
                if cp_params.kv_cache_sharded
                else fmha_params.slot_mapping
            )
            return self.indexer_op.quant_q_k_cp(
                query,
                key,
                kv_cache,
                slot_mapping,
                cp_params.kv_restore_unpad_indices,
            )
        return self.indexer_op.quant_q_k(query, key, kv_cache, fmha_params.slot_mapping)

    def _compute_topk(
        self,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        kv_cache: LayerKVCache,
        fmha_params: Any,
        attention_inputs: Any,
        cp_params: Optional[Any],
        prepared_keys=None,
    ) -> torch.Tensor:
        if _is_decode_phase(attention_inputs):
            return self.indexer_op._get_topk_paged(
                q_fp8, weights, kv_cache, fmha_params, attention_inputs
            )
        if self._prefill_cp_enabled():
            assert cp_params is not None
            return self.indexer_op._get_topk_ragged_cp(
                q_fp8,
                weights,
                kv_cache,
                fmha_params,
                attention_inputs,
                cp_params.total_local_ids,
                cp_params.cu_kv_seqlens_global,
                cp_params.total_kv_len,
                cp_params.precomputed_ks,
                cp_params.precomputed_ke,
                cp_params.precomputed_lengths,
                cp_params.precomputed_topk_off,
                cp_params.kv_cache_sharded,
                cp_params.cp_size,
                cp_params.cp_rank,
                prepared_keys=prepared_keys,
                kv_owner_tokens_per_block=self._kv_owner_tokens_per_block,
                indexer_cp_plan=cp_params.indexer_cp_plan,
                indexer_cp_local_cu=cp_params.indexer_cp_local_cu,
                indexer_copy_dst_idx=cp_params.indexer_copy_dst_idx,
                indexer_src_for_padded=cp_params.indexer_src_for_padded,
                total_local_ids_is_identity=cp_params.total_local_ids_is_identity,
            )
        return self.indexer_op._get_topk_ragged(
            q_fp8, weights, kv_cache, fmha_params, attention_inputs
        )

    @contextmanager
    def prefetch_cp_k(self, hidden, kv_cache, fmha, x_fp8, x_scale):
        cp = fmha.cp_params
        if not (
            cp is not None
            and cp.kv_cache_sharded
            and cp.cp_size > 1
            and self._is_sparse_prefill_cp(fmha.attn_inputs)
            and self._prefill_cp_fused_quant_enabled()
            and cp.full_rope_pos_ids is not None
            and hidden.is_cuda
            and pynccl_cp.enabled()
            and not torch.cuda.is_current_stream_capturing()
        ):
            yield None
            return
        side = pynccl_cp.indexer_overlap_stream(Group.TP, hidden.device)
        if side is None:
            yield None
            return
        compute = torch.cuda.current_stream(hidden.device)
        try:
            early = (
                cp.indexer_cp_plan is not None
                and cp.indexer_cp_plan.early_history is not None
                and self.index_head_dim == self.block_size == 128
            )
            if early:
                side.wait_stream(compute)
                with torch.cuda.stream(side):
                    keys = self.indexer_op.prepare_cp_history(
                        kv_cache, fmha.attn_inputs, cp
                    )
            k = self._project_normalized_index_k(hidden, x_fp8, x_scale)
            key = self.indexer_op.fused_rope_hadamard_k(
                k, getattr(fmha, "glm_mrope", None) or cp.full_rope_pos_ids
            )
            del k
            side.wait_stream(compute)
            key.record_stream(side)
            with torch.cuda.stream(side):
                if early:
                    self.indexer_op.finish_cp_history(
                        key,
                        kv_cache,
                        cp.sharded_slot_mapping,
                        cp.kv_restore_unpad_indices,
                        cp,
                        keys,
                    )
                else:
                    self.indexer_op.quant_k_cp_only(
                        key,
                        kv_cache,
                        cp.sharded_slot_mapping,
                        cp.kv_restore_unpad_indices,
                        overlap=True,
                    )
                    keys = self.indexer_op.gather_cp_keys(
                        kv_cache,
                        fmha.attn_inputs,
                        cp.total_kv_len,
                        hidden.device,
                        True,
                        cp.cu_kv_seqlens_global,
                        cp.indexer_cp_plan,
                        cp.indexer_cp_local_cu,
                        cp.indexer_copy_dst_idx,
                        cp.indexer_src_for_padded,
                        pynccl_cp.all_gather_indexer_overlap,
                    )
                ready = side.record_event()
            yield keys, ready
        finally:
            compute.wait_stream(side)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        kv_cache: LayerKVCache,
        fmha_params: Any,
        attention_inputs: Any,
        use_fast_path: bool,
        cp_params: Any = None,
        x_fp8: Optional[torch.Tensor] = None,
        x_scale: Optional[torch.Tensor] = None,
        q_c_fp8: Optional[torch.Tensor | Glm54SourceFp32Input] = None,
        q_c_scale: Optional[torch.Tensor] = None,
        prepared_cp_k=None,
        rope_context=None,
    ) -> torch.Tensor:
        rotary_fmha = (
            RotaryParamsView(fmha_params, rope_context)
            if rope_context is not None
            else fmha_params
        )
        rotary_cp = (
            RotaryParamsView(cp_params, rope_context)
            if rope_context is not None and cp_params is not None
            else cp_params
        )
        if prepared_cp_k is not None:
            keys, ready = prepared_cp_k
            q = self._project_with_fp8(self.wq_b, q_lora, q_c_fp8, q_c_scale)
            q_fp8, scale = self.indexer_op.fused_rope_quant_q(
                q.view(-1, self.index_n_heads, self.index_head_dim),
                rotary_cp.full_rope_pos_ids,
            )
            weights = self._get_logits_head_gate(hidden_states, scale)
            compute = torch.cuda.current_stream(hidden_states.device)
            compute.wait_event(ready)
            for tensor in keys:
                tensor.record_stream(compute)
            return self._compute_topk(
                q_fp8,
                weights,
                kv_cache,
                fmha_params,
                attention_inputs,
                cp_params,
                prepared_keys=keys,
            )

        if use_fast_path:
            key = self._get_k_bf16(hidden_states, rotary_fmha)
            self.indexer_op.quant_k_only(key, kv_cache, fmha_params.slot_mapping)
            return None

        sparse_prefill_cp = self._is_sparse_prefill_cp(attention_inputs)
        if sparse_prefill_cp:
            assert cp_params is not None, "cp_params is required for sparse prefill CP"

        # Fused Q-RoPE-Hadamard-Quant path: single Triton kernel does
        # RoPE + 128-pt Hadamard + ue8m0 FP8 quant for Q (decode only).
        if (
            sparse_prefill_cp
            and self._prefill_cp_fused_quant_enabled()
            and cp_params.full_rope_pos_ids is not None
        ):
            q_fp8, q_scale = self._fused_forward_prefill_cp(
                q_lora,
                hidden_states,
                kv_cache,
                rotary_fmha,
                rotary_cp,
                x_fp8,
                x_scale,
                q_c_fp8,
                q_c_scale,
            )
        elif (
            self._fuse_logits_head_gate
            and self._fuse_kernels_enabled
            and _is_decode_phase(attention_inputs)
            and cp_params is None
        ):
            q_fp8, q_scale = self._fused_forward_decode(
                q_lora,
                hidden_states,
                kv_cache,
                rotary_fmha,
                x_fp8,
                x_scale,
                q_c_fp8,
                q_c_scale,
            )
        else:
            query, key = self._get_q_k_bf16(
                q_lora,
                hidden_states,
                rotary_fmha,
                rotary_cp,
                x_fp8,
                x_scale,
                q_c_fp8,
                q_c_scale,
            )
            q_fp8, q_scale = self._quantize_q_k(
                query, key, kv_cache, fmha_params, attention_inputs, cp_params
            )

        if (
            sparse_prefill_cp
            and cp_params.kv_cache_sharded
            and cp_params.cp_size > 1
            and pynccl_cp.enabled()
            and hidden_states.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        ):
            device = hidden_states.device
            compute = torch.cuda.current_stream(device)
            side = pynccl_cp.warmup_kv_overlap(Group.TP, device)
            side.wait_stream(compute)
            try:
                with torch.cuda.stream(side):
                    keys = self.indexer_op.gather_cp_keys(
                        kv_cache,
                        attention_inputs,
                        cp_params.total_kv_len,
                        device,
                        True,
                        cp_params.cu_kv_seqlens_global,
                        cp_params.indexer_cp_plan,
                        cp_params.indexer_cp_local_cu,
                        cp_params.indexer_copy_dst_idx,
                        cp_params.indexer_src_for_padded,
                        pynccl_cp.all_gather_kv_overlap,
                    )
                    ready = side.record_event()
                weights = self._get_logits_head_gate(hidden_states, q_scale)
            except BaseException:
                compute.wait_stream(side)
                raise
            compute.wait_event(ready)
            for key_tensor in keys:
                key_tensor.record_stream(compute)
            return self._compute_topk(
                q_fp8,
                weights,
                kv_cache,
                fmha_params,
                attention_inputs,
                cp_params,
                prepared_keys=keys,
            )

        weights = self._get_logits_head_gate(hidden_states, q_scale)
        return self._compute_topk(
            q_fp8, weights, kv_cache, fmha_params, attention_inputs, cp_params
        )
