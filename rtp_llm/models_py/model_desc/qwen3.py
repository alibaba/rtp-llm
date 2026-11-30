from typing import Any, Dict, Optional

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.block_map import select_fmha_impl_for_layer
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import (
    CausalAttention,
    DenseMLP,
    Embedding,
    FMHAImplBase,
    RMSNorm,
)
from rtp_llm.models_py.utils.fuse_config import fuse_kernels_enabled
from rtp_llm.ops import HWKernelConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        layer_idx: int,
        weights: Dict[str, torch.Tensor],
        quant_config: Optional[object] = None,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
    ):
        super().__init__()
        attn_configs = config.getAttentionConfigs(parallelism_config.get_attn_tp_size())
        self.self_attn = CausalAttention(
            attn_configs,
            parallelism_config,
            weights,
            config.layernorm_eps,
            quant_config,
            hw_kernel_config,
            layer_idx,
        )
        self.mlp = DenseMLP(
            config.activation_type,
            parallelism_config,
            weights,
            quant_config,
            hw_kernel_config,
        )
        self.input_layernorm = RMSNorm(
            weights[W.pre_ln_gamma], eps=config.layernorm_eps
        )
        self.post_attention_layernorm = RMSNorm(
            weights[W.post_ln_gamma], eps=config.layernorm_eps
        )
        self._use_ptpc_norm = (
            fuse_kernels_enabled(hw_kernel_config)
            and self.mlp.is_gated
            and getattr(self.self_attn.qkv_proj, "supports_mi308_ptpc_fusion", False)
            and getattr(self.mlp.up_proj, "supports_mi308_ptpc_fusion", False)
            and all(
                norm.weight.shape == (1024,)
                and norm.weight.dtype == torch.bfloat16
                and norm.weight.is_contiguous()
                for norm in (self.input_layernorm, self.post_attention_layernorm)
            )
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache] = None,
    ) -> torch.Tensor:
        if (
            self._use_ptpc_norm
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == 1024
            and hidden_states.is_contiguous()
            and hidden_states.dtype == torch.bfloat16
        ):
            from rtp_llm.models_py.kernels.rocm.fused_ptpc import rms_norm_ptpc

            normalized, scales, residual = rms_norm_ptpc(
                hidden_states,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
            )
            attention = self.self_attn(
                normalized, fmha_impl, kv_cache, ptpc_scales=scales
            )
            normalized, scales, residual = rms_norm_ptpc(
                attention.contiguous(),
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
                residual,
            )
            return residual + self.mlp(normalized, ptpc_scales=scales)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            fmha_impl=fmha_impl,
            kv_cache=kv_cache,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Qwen3Model(GptModelBase):
    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: ModelWeights,
        max_generate_batch_size: int,
        quant_config: Optional[object] = None,
        fmha_config=None,
        py_hw_kernel_config=None,
    ):
        """Build owned decoder layers with global weight IDs and local cache IDs."""
        super().__init__(
            config,
            parallelism_config,
            weights,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )

        layer_ids = self.layer_ids()
        self.embed_tokens = (
            Embedding(
                config, parallelism_config, weights.get_global_weight(W.embedding)
            )
            if 0 in layer_ids
            else None
        )
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    config,
                    parallelism_config,
                    idx,
                    weights.weights[idx],
                    quant_config,
                    py_hw_kernel_config,
                )
                for idx in layer_ids
            ]
        )
        self.norm = (
            RMSNorm(
                weights.get_global_weight(W.final_ln_gamma), eps=config.layernorm_eps
            )
            if self.layer_num - 1 in layer_ids
            else None
        )
        self._init_capture_context(
            self._capture_canonical_layer,
            self._capture_canonical_final,
        )

    def _capture_canonical_layer(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        return hidden_states

    def _capture_canonical_final(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        return self.norm(hidden_states)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        """Embed at the model entry or resume the upstream PP hidden states.

        The first target stage and a complete draft own their embedding.
        Later target stages require the hidden-state boundary supplied by
        the upstream stage; stage-local warmup supplies the same boundary with zeros.
        """
        if self.embed_tokens is not None:
            hidden_states = self.embed_tokens(inputs.input_ids)
        else:
            hidden_states = inputs.pp_intermediates["hidden_states"]
        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)
        capture = self.capture_context(inputs.capture_hidden_states)
        layer_ids = self.layer_ids()
        # Cache surfaces are indexed by model-local layer ids (the C++ layout is projected to this stage).
        for local_idx, decoder_layer in enumerate(self.layers):
            layer_fmha_impl = select_fmha_impl_for_layer(
                fmha_impl, self.kv_cache, local_idx
            )
            hidden_states = decoder_layer(
                hidden_states,
                layer_fmha_impl,
                kv_cache=(
                    self.kv_cache.get_layer_cache(local_idx) if self.kv_cache else None
                ),
            )
            capture.capture_layer(layer_ids[local_idx], hidden_states)
        if self.norm is not None:
            return capture.finalize(hidden_states)
        # Non-last stage: emit the single boundary tensor (fused-residual models emit two, see qwen3_next).
        outputs = PyModelOutputs(hidden_states)
        outputs.pp_intermediates = {"hidden_states": hidden_states}
        return outputs


__all__ = [
    "Qwen3Model",
]
