from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, nullcontext
from typing import Dict, Optional, Tuple, Union, cast

import torch
from torch import nn

from rtp_llm.device.device_type import DeviceType, get_device_type
from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce
from rtp_llm.models_py.kernels.cuda.mtp_frontend import no_module_hooks
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.factory import LinearFactory
from rtp_llm.models_py.modules.factory.attention.attn_factory import MlaImplBase
from rtp_llm.models_py.modules.hybrid.cmp_moe_streams import CmpMoeStreams
from rtp_llm.models_py.modules.hybrid.indexer import Indexer
from rtp_llm.ops import AttentionConfigs, HWKernelConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, PyAttentionInputs
from rtp_llm.utils.model_weight import W

# CUDA-only fused strided RMSNorm (replaces .contiguous() + RMSNorm). When
# q_b_proj is fp8, we additionally emit fp8+scale to skip a separate
# per-token-group fp8 quant launch. ROCm path falls back to the unfused chain.
_DEVICE_TYPE = get_device_type()
if _DEVICE_TYPE == DeviceType.Cuda:
    from rtp_llm.models_py.modules.factory.linear.impl.cuda.glm54_source_fp32_linear import (
        CudaGlm54SourceFp32Linear,
        Glm54SourceFp32Input,
    )
    from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
        CudaFp8GEMMLinear,
    )
    from rtp_llm.models_py.triton_kernels.common.fused_strided_rmsnorm import (
        fused_strided_rmsnorm,
        fused_strided_rmsnorm_per_token_fp8_quant_with_bf16_output,
    )
else:
    CudaGlm54SourceFp32Linear = None  # type: ignore
    Glm54SourceFp32Input = None  # type: ignore
    CudaFp8GEMMLinear = None  # type: ignore
    fused_strided_rmsnorm = None  # type: ignore
    fused_strided_rmsnorm_per_token_fp8_quant_with_bf16_output = None  # type: ignore


class MlaAttention(nn.Module):
    """MLA attention. Supports both dense and sparse (indexer/top-k) modes.
    Whether to use Indexer is determined by attn_config.is_sparse.
    """

    def __init__(
        self,
        attn_config: AttentionConfigs,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        layer_idx: int,
        layernorm_eps: float,
        quant_config: object,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
        global_weights: Optional[Dict[str, torch.Tensor]] = None,
        has_indexer: Optional[bool] = None,
        reuse_topk_indices: bool = False,
        stable_topk: bool = False,
    ):
        super().__init__()
        self.attn_config = attn_config
        self.parallelism_config = parallelism_config
        self.num_heads = (
            attn_config.head_num // self.parallelism_config.get_attn_tp_size()
        )
        self.qk_nope_head_dim = attn_config.nope_head_dim
        self.qk_rope_head_dim = attn_config.rope_head_dim
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.kv_lora_rank = attn_config.kv_lora_rank
        self.v_head_dim = attn_config.v_head_dim
        self.q_lora_rank = attn_config.q_lora_rank
        self.softmax_scale = self.q_head_dim ** (-0.5)
        self.layer_idx = layer_idx
        self.token_per_block = attn_config.kernel_tokens_per_block
        self.has_indexer = (
            bool(attn_config.is_sparse) if has_indexer is None else has_indexer
        )
        self.reuse_topk_indices = bool(reuse_topk_indices)
        self._glm54_projection_streams = (
            CmpMoeStreams()
            if getattr(hw_kernel_config, "enable_glm5_cmp", False)
            and getattr(attn_config, "glm54_indexer_source_semantics", False)
            and parallelism_config.get_attn_tp_size() == 1
            else None
        )

        if self.has_indexer:
            source_indexer = bool(
                getattr(attn_config, "glm54_indexer_source_semantics", False)
            )
            self.indexer = Indexer(
                attn_config,
                weights,
                global_weights,
                layer_idx,
                1e-6 if source_indexer else layernorm_eps,
                quant_config,
                hw_kernel_config,
                parallelism_config,
                scale_fmt="ue8m0" if source_indexer else "none",
                stable_topk=stable_topk,
            )
        else:
            self.indexer = None

        if self.q_lora_rank > 0:
            self.fused_qkv_a_proj = LinearFactory.create_linear_from_weights(
                weights,
                W.mla_fusedqkrope_w,
                W.mla_fusedqkrope_s,
                None,
                quant_config=quant_config,
                hw_kernel_config=hw_kernel_config,
            )
            self.q_a_layernorm = RMSNorm(
                weights.get(W.mla_q_a_ln_gamma, None), eps=layernorm_eps
            )
            self.q_b_proj = LinearFactory.create_linear_from_weights(
                weights,
                W.mla_q_b_w,
                W.mla_q_b_s,
                None,
                quant_config=quant_config,
                hw_kernel_config=hw_kernel_config,
            )
        else:
            self.fused_qkv_proj = LinearFactory.create_linear_from_weights(
                weights,
                W.mla_fusedqkrope_no_lora_w,
                W.mla_fusedqkrope_no_lora_s,
                None,
                quant_config=quant_config,
                hw_kernel_config=hw_kernel_config,
            )

        self.kv_a_layernorm = RMSNorm(
            weights.get(W.mla_kv_a_ln_gamma, None), eps=layernorm_eps
        )

        self.o_proj = LinearFactory.create_linear_from_weights(
            weights,
            W.attn_o_w,
            W.attn_o_s,
            W.attn_o_b,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
        )

        # ------------------------------------------------------------------
        # Fusion detection (DSV3.2 MLA path).
        #
        # F2  : kv_a_layernorm receives a strided slice from torch.split. We
        #       always try the fused_strided_rmsnorm path; the wrapper falls
        #       back to .contiguous() + flashinfer.norm.rmsnorm when the input
        #       isn't compatible (H>8192 or last-dim stride != 1).
        # F1a : q_a_layernorm with bf16 q_b_proj — same as F2 (bf16 output).
        # F1b : q_a_layernorm with fp8 q_b_proj — produces dual output
        #       (bf16 for the indexer wq_b consumer, fp8 + scale for q_b_proj).
        # ------------------------------------------------------------------
        from rtp_llm.models_py.utils.fuse_config import fuse_kernels_enabled

        _fuse_on = fuse_kernels_enabled(hw_kernel_config)
        self.fuse_kernels_enabled = _fuse_on
        self._fuse_kv_a_norm = (
            _fuse_on
            and _DEVICE_TYPE == DeviceType.Cuda
            and fused_strided_rmsnorm is not None
        )

        # q-path fusion mode: "fp8_dual" (F1b), "bf16" (F1a), or "off" (fallback)
        self._fuse_q_a_norm_mode = "off"
        if _fuse_on and self.q_lora_rank > 0 and _DEVICE_TYPE == DeviceType.Cuda:
            q_b_is_fp8 = (
                CudaFp8GEMMLinear is not None
                and isinstance(self.q_b_proj, CudaFp8GEMMLinear)
                and self.q_lora_rank % 128 == 0
            )
            if q_b_is_fp8:
                # UE8M0 needs num_groups % 4 == 0
                if self.q_b_proj.scale_ue8m0:
                    if (self.q_lora_rank // 128) % 4 == 0:
                        self._fuse_q_a_norm_mode = "fp8_dual"
                else:
                    self._fuse_q_a_norm_mode = "fp8_dual"
            elif fused_strided_rmsnorm is not None:
                self._fuse_q_a_norm_mode = "bf16"

    def _expand_query(self, q_c, q_c_fp8, q_c_scale):
        if Glm54SourceFp32Input is not None and isinstance(q_c_fp8, Glm54SourceFp32Input):
            return self.q_b_proj(q_c, source_quantized=q_c_fp8)
        if q_c_fp8 is not None:
            return self.q_b_proj(q_c_fp8, input_scales=q_c_scale)
        return self.q_b_proj(q_c)

    def _run_sparse_indexer(
        self,
        hidden_states: torch.Tensor,
        q_c: Optional[torch.Tensor],
        q_view: Optional[torch.Tensor],
        kv_cache: Optional[LayerKVCache],
        fmha_impl: MlaImplBase,
        x_fp8: Optional[torch.Tensor] = None,
        x_scale: Optional[torch.Tensor] = None,
        q_c_fp8: Optional[torch.Tensor | Glm54SourceFp32Input] = None,
        q_c_scale: Optional[torch.Tensor] = None,
        prev_topk_indices: Optional[torch.Tensor] = None,
        force_reuse_topk_indices: bool = False,
        prepared_cp_k=None,
    ) -> Optional[torch.Tensor]:
        if self.reuse_topk_indices or force_reuse_topk_indices:
            if not fmha_impl.is_sparse():
                return None
            if prev_topk_indices is None:
                raise RuntimeError(
                    f"DSA shared layer {self.layer_idx} needs previous top-k "
                    "indices, but none were provided"
                )
            return prev_topk_indices

        if self.indexer is None or kv_cache is None:
            return None
        q_for_indexer = q_c if self.q_lora_rank > 0 else q_view
        topk_indices = self.indexer(
            hidden_states,
            q_for_indexer,
            kv_cache,
            fmha_impl.fmha_params,
            fmha_impl.attn_inputs,
            prepared_cp_k=prepared_cp_k,
            rope_context=getattr(fmha_impl, "glm_mrope", None),
            use_fast_path=not fmha_impl.is_sparse(),
            cp_params=fmha_impl.cp_params,
            x_fp8=x_fp8,
            x_scale=x_scale,
            q_c_fp8=q_c_fp8,
            q_c_scale=q_c_scale,
        )
        attn_inputs = fmha_impl.attn_inputs
        if (
            attn_inputs.is_prefill
            and attn_inputs.cache_store_inputs is not None
            and attn_inputs.cache_store_writer is not None
        ):
            attn_inputs.cache_store_writer.write(
                attn_inputs.cache_store_inputs, kv_cache
            )
        return topk_indices

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: MlaImplBase | Mapping[str, MlaImplBase],
        kv_cache: Optional[LayerKVCache] | Mapping[str, Optional[LayerKVCache]] = None,
        x_fp8: Optional[torch.Tensor] = None,
        x_scale: Optional[torch.Tensor] = None,
        prev_topk_indices: Optional[torch.Tensor] = None,
        force_reuse_topk_indices: bool = False,
        return_topk: bool = False,
        *,
        loop_pass1_cache: Optional[LayerKVCache] = None,
        loop_swa_inputs: Optional[PyAttentionInputs] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        indexer_fmha_impl = indexer_kv_cache = None
        if self.attn_config.is_sparse:
            required_tags = {"default", "indexer_kv"}
            if not isinstance(fmha_impl, Mapping) or set(fmha_impl) != required_tags:
                raise RuntimeError(
                    "sparse MLA requires exactly the default and indexer_kv FMHA routes"
                )
            default_fmha_impl = fmha_impl["default"]
            indexer_fmha_impl = fmha_impl["indexer_kv"]
            if not isinstance(default_fmha_impl, MlaImplBase) or not isinstance(
                indexer_fmha_impl, MlaImplBase
            ):
                raise RuntimeError("sparse MLA FMHA routes must contain MlaImplBase")
            if kv_cache is None:
                default_kv_cache = None
                indexer_kv_cache = None
            elif isinstance(kv_cache, Mapping) and (
                set(kv_cache) == required_tags
                or (
                    (self.reuse_topk_indices or loop_pass1_cache is not None)
                    and set(kv_cache) == {"default"}
                )
            ):
                default_kv_cache = kv_cache["default"]
                indexer_kv_cache = kv_cache.get("indexer_kv")
                if not isinstance(default_kv_cache, LayerKVCache) or (
                    indexer_kv_cache is not None
                    and not isinstance(indexer_kv_cache, LayerKVCache)
                ):
                    raise RuntimeError(
                        "sparse MLA cache routes must contain LayerKVCache"
                    )
            else:
                raise RuntimeError(
                    "sparse MLA requires exactly the default and indexer_kv "
                    "KV-cache routes when cache is initialized"
                )
        else:
            if isinstance(fmha_impl, Mapping) or isinstance(kv_cache, Mapping):
                raise RuntimeError("dense MLA does not accept tagged cache routes")
            default_fmha_impl = cast(MlaImplBase, fmha_impl)
            default_kv_cache = cast(Optional[LayerKVCache], kv_cache)

        attention_kwargs = {}
        if loop_pass1_cache is not None or loop_swa_inputs is not None:
            if (
                loop_pass1_cache is None
                or loop_swa_inputs is None
                or default_kv_cache is None
                or prev_topk_indices is None
                or not force_reuse_topk_indices
            ):
                raise RuntimeError(
                    "GLM loop pass 2 needs pass-1 indices and both KV banks"
                )
            if not self.attn_config.is_sparse:
                raise RuntimeError(
                    "GLM loop two-bank attention requires paged sparse MLA"
                )
            attention_kwargs = dict(
                loop_pass1_cache=loop_pass1_cache, loop_swa_inputs=loop_swa_inputs
            )

        prefetch = nullcontext(None)
        if (
            self.indexer is not None
            and indexer_kv_cache is not None
            and indexer_fmha_impl.is_sparse()
            and indexer_fmha_impl.cp_params is not None
            and not self.reuse_topk_indices
            and not force_reuse_topk_indices
        ):
            prefetch = self.indexer.prefetch_cp_k(
                hidden_states, indexer_kv_cache, indexer_fmha_impl, x_fp8, x_scale
            )
        with prefetch as prepared_cp_k:
            return self._forward_projections(
                hidden_states,
                default_fmha_impl,
                default_kv_cache,
                indexer_fmha_impl,
                indexer_kv_cache,
                x_fp8,
                x_scale,
                prev_topk_indices,
                force_reuse_topk_indices,
                return_topk,
                prepared_cp_k,
                attention_kwargs,
            )

    def _forward_projections(
        self,
        hidden_states,
        fmha_impl,
        kv_cache,
        indexer_fmha_impl,
        indexer_kv_cache,
        x_fp8,
        x_scale,
        prev_topk_indices,
        force_reuse_topk_indices,
        return_topk,
        prepared_cp_k,
        attention_kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        early_prefetch = (
            self.q_lora_rank > 0
            and not attention_kwargs
            and self.layer_idx in getattr(fmha_impl, "pinned_mla_groups", {})
        )
        # Loop pass two can gather the fresh projection while computing Q.
        # It stages its old SWA tail before writing any new cache rows.
        defer_q_projection = (
            kv_cache is not None
            and not early_prefetch
            and getattr(fmha_impl, "overlap_kv_projections", False)
            and (
                not attention_kwargs
                or getattr(fmha_impl, "overlap_loop_kv_projections", False)
            )
        )
        topk_indices = None
        indexer_complete = False
        q_c = None
        q_c_fp8 = None
        q_c_scale = None
        if self.q_lora_rank > 0:
            if x_fp8 is not None and x_scale is not None:
                fused_qkv = self.fused_qkv_a_proj(x_fp8, input_scales=x_scale)
            else:
                fused_qkv = self.fused_qkv_a_proj(hidden_states)
            kv_offset = self.q_lora_rank
            q, compressed_kv = torch.split(
                fused_qkv,
                [
                    kv_offset,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                ],
                dim=-1,
            )
            # F1a/F1b: fused strided RMSNorm (skip .contiguous() copy). When
            # q_b_proj is fp8 we additionally emit fp8+scale (F1b dual output)
            # so q_b_proj can use input_scales= and skip its internal quant.
            if self._fuse_q_a_norm_mode == "fp8_dual":
                q_c, q_c_fp8, q_c_scale = (
                    fused_strided_rmsnorm_per_token_fp8_quant_with_bf16_output(
                        q,
                        self.q_a_layernorm.weight.data,
                        self.q_a_layernorm.variance_epsilon,
                        group_size=128,
                        scale_ue8m0=self.q_b_proj.scale_ue8m0,
                    )
                )
            elif self._fuse_q_a_norm_mode == "bf16":
                q_c = fused_strided_rmsnorm(
                    q,
                    self.q_a_layernorm.weight.data,
                    self.q_a_layernorm.variance_epsilon,
                )
            else:
                q_c = self.q_a_layernorm(q.contiguous())
            inputs = fmha_impl.attn_inputs
            overlap_decode = (
                self._glm54_projection_streams is not None
                and self.indexer is not None
                and no_module_hooks(self.q_b_proj)
                and all(no_module_hooks(module) for module in self.indexer.modules())
                and indexer_kv_cache is not None
                and not self.reuse_topk_indices
                and not force_reuse_topk_indices
                and not defer_q_projection
                and not attention_kwargs
                and (
                    not inputs.is_prefill
                    or getattr(inputs, "is_target_verify", False)
                    or getattr(inputs, "is_draft_extend", False)
                )
            )
            source_q_quantized = None
            if (
                self.fuse_kernels_enabled
                and CudaGlm54SourceFp32Linear is not None
                and isinstance(self.q_b_proj, CudaGlm54SourceFp32Linear)
                and self.indexer is not None
                and isinstance(self.indexer.wq_b, CudaGlm54SourceFp32Linear)
                # Indexer and projection hooks can replace or mutate Q-LoRA
                # after a shared quantization would have been prepared.
                and no_module_hooks(self.q_b_proj)
                and no_module_hooks(self.indexer.wq_b)
                and no_module_hooks(self.indexer)
                and indexer_kv_cache is not None
                and not self.reuse_topk_indices
                and not force_reuse_topk_indices
                and not attention_kwargs
                and not defer_q_projection
                and (not inputs.is_prefill or getattr(inputs, "is_target_verify", False)
                     or getattr(inputs, "is_draft_extend", False))
            ):
                source_q_quantized = Glm54SourceFp32Input.prepare(q_c)
                q_c_fp8 = source_q_quantized
                q_c_scale = None

            def index_and_prefetch():
                indices = self._run_sparse_indexer(
                    hidden_states,
                    q_c,
                    None,
                    indexer_kv_cache,
                    indexer_fmha_impl,
                    x_fp8,
                    x_scale,
                    q_c_fp8,
                    q_c_scale,
                    prev_topk_indices,
                    force_reuse_topk_indices,
                    prepared_cp_k,
                )
                if early_prefetch:
                    if indices is None:
                        raise RuntimeError("decode working set requires Indexer TopK")
                    fmha_impl.prefetch_kv(self.layer_idx, indices)
                return indices

            if overlap_decode:
                # The indexer reads normalized Q-LoRA, independently of Q-B.
                # Keep source-precision projection and cache writers intact.
                topk_indices, q = self._glm54_projection_streams.run(
                    index_and_prefetch,
                    lambda: self._expand_query(q_c, q_c_fp8, q_c_scale),
                    (q_c, source_q_quantized.values, source_q_quantized.scales)
                    if source_q_quantized is not None
                    else (q_c, q_c_fp8, q_c_scale),
                )
                indexer_complete = True
            elif not defer_q_projection:
                if early_prefetch:
                    topk_indices = index_and_prefetch()
                q = self._expand_query(q_c, q_c_fp8, q_c_scale)
        else:
            if x_fp8 is not None and x_scale is not None:
                fused_qkv = self.fused_qkv_proj(x_fp8, input_scales=x_scale)
            else:
                fused_qkv = self.fused_qkv_proj(hidden_states)
            kv_offset = self.num_heads * self.attn_config.size_per_head
            q, compressed_kv = torch.split(
                fused_qkv,
                [
                    kv_offset,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                ],
                dim=-1,
            )
        compressed_kv, k_pe = torch.split(
            compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )

        # F2: fused strided RMSNorm on compressed_kv (skip .contiguous() copy)
        if self._fuse_kv_a_norm:
            compressed_kv = fused_strided_rmsnorm(
                compressed_kv,
                self.kv_a_layernorm.weight.data,
                self.kv_a_layernorm.variance_epsilon,
            )
        else:
            compressed_kv = self.kv_a_layernorm(compressed_kv.contiguous())

        layered_cache = getattr(fmha_impl, "layered_prefill_cache", None)
        prepare_cache = (
            defer_q_projection
            and not attention_kwargs
            and layered_cache is not None
            and fmha_impl.overlap_cache_before_q
        )
        cache_context = (
            layered_cache.attention(
                self.layer_idx,
                fmha_impl,
                kv_cache,
                ready_stream=fmha_impl.kv_overlap_stream() if prepare_cache else None,
            )
            if layered_cache is not None and not attention_kwargs
            else nullcontext(kv_cache)
        )
        with ExitStack() as attention_scope:
            if defer_q_projection:
                attention_scope.enter_context(
                    fmha_impl.prefetch_kv_projections(compressed_kv, k_pe)
                    if attention_kwargs or layered_cache is not None
                    else fmha_impl.prefetch_resident_kv_projections(
                        compressed_kv, k_pe, kv_cache
                    )
                )
                if prepare_cache:
                    attention_cache = attention_scope.enter_context(cache_context)
                    fmha_impl.prepare_cache_before_q(
                        self.layer_idx, attention_cache, k_pe.size(-1)
                    )
                q = self._expand_query(q_c, q_c_fp8, q_c_scale)
            q_view = q.reshape(-1, self.num_heads, self.q_head_dim)
            if (
                self.attn_config.is_sparse
                and not early_prefetch
                and not indexer_complete
            ):
                topk_indices = self._run_sparse_indexer(
                    hidden_states,
                    q_c,
                    q_view,
                    indexer_kv_cache,
                    indexer_fmha_impl,
                    x_fp8,
                    x_scale,
                    q_c_fp8,
                    q_c_scale,
                    prev_topk_indices,
                    force_reuse_topk_indices,
                    prepared_cp_k,
                )
            # q_c and its quantized representation are Indexer-only. Releasing
            # the local references here lets SparseMLA reuse their blocks;
            # q_view, compressed_kv and k_pe must stay live through attention.
            del q_c, q_c_fp8, q_c_scale
            if not prepare_cache:
                attention_cache = attention_scope.enter_context(cache_context)
            if layered_cache is not None and attention_kwargs:
                attention_kwargs["loop_pass1_cache"] = attention_scope.enter_context(
                    layered_cache.read(fmha_impl, attention_kwargs["loop_pass1_cache"])
                )
            attn_output = fmha_impl.forward(
                q_view,
                compressed_kv,
                k_pe,
                attention_cache,
                self.layer_idx,
                topk_indices,
                **attention_kwargs,
                **({"kv_prefetched": True} if early_prefetch else {}),
            )

        # The sparse-attention launch has consumed these projections. PyTorch's
        # stream-aware allocator delays physical reuse until the launch is safe.
        del q_view, compressed_kv, k_pe, fused_qkv, q

        if attn_output is not None:
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        else:
            attn_output = torch.zeros(
                (*input_shape, self.num_heads * self.v_head_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
        attn_output = self.o_proj(attn_output)
        if self.parallelism_config.get_attn_tp_size() > 1:
            attn_output = all_reduce(attn_output, group=Group.TP)
        if return_topk:
            return attn_output, topk_indices
        return attn_output
