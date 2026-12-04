"""MiniMax-M3Pro decoder layer with an explicit lookahead boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.modules.minimax_m3pro.dense_mlp import M3ProDenseMLP
from rtp_llm.models_py.modules.minimax_m3pro.model_attention import (
    HostMainKVPrefetch,
    M3ProAttentionMetadata,
    M3ProGemmaRMSResNorm,
    M3ProModelAttention,
)
from rtp_llm.models_py.modules.minimax_m3pro.gemma_norm import gemma_rms_norm
from rtp_llm.models_py.modules.minimax_m3pro.moe import M3ProMoeLayer
from rtp_llm.ops import HWKernelConfig, MoeConfig, ParallelismConfig
from rtp_llm.utils.model_weight import W


@dataclass(frozen=True)
class M3ProDecoderLayerOutput:
    hidden_states: torch.Tensor
    residual: torch.Tensor
    pre_ffn_norm: torch.Tensor


class M3ProDecoderLayer(nn.Module):
    """One decoder layer, split where the two-layer indexer consumes state."""

    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        layer_idx: int,
        moe_config: MoeConfig,
        max_generate_batch_size: int = 0,
        enable_cuda_graph: bool = False,
        hw_kernel_config: Optional[HWKernelConfig] = None,
        gc_workspaces: Optional[dict] = None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        sparse = config.m3pro_sparse_config
        rope = config.attn_config.rope_config
        self.self_attn = M3ProModelAttention(
            weights,
            layernorm_eps=config.layernorm_eps,
            max_seq_len=config.max_seq_len,
            original_seq_len=rope.max_pos,
            rope_theta=rope.base,
            rope_factor=rope.scale,
            beta_fast=int(rope.factor2),
            beta_slow=int(rope.factor1),
            rotary_dim=rope.dim,
            init_blocks=sparse["init_blocks"],
            local_blocks=sparse["local_blocks"],
        )
        if layer_idx in config.moe_layer_index:
            self.mlp = M3ProMoeLayer(
                config,
                parallelism_config,
                weights,
                moe_config,
                max_generate_batch_size,
                enable_cuda_graph=enable_cuda_graph,
                hw_kernel_config=hw_kernel_config,
                gc_workspaces=gc_workspaces,
            )
        else:
            self.mlp = M3ProDenseMLP(
                weights,
                config.inter_size,
                config.swiglu_alpha,
                config.swiglu_limit,
            )
        self.input_layernorm = M3ProGemmaRMSResNorm(
            weights[W.pre_ln_gamma], eps=config.layernorm_eps
        )
        self.post_attention_layernorm = M3ProGemmaRMSResNorm(
            weights[W.post_ln_gamma], eps=config.layernorm_eps
        )

    def prepare_attention(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        *,
        capture_residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.input_layernorm(
            hidden_states, residual, capture_residual=capture_residual
        )

    def normalize_index_input(self, residual: torch.Tensor) -> torch.Tensor:
        return gemma_rms_norm(
            residual, self.input_layernorm.weight, self.input_layernorm.variance_epsilon
        )

    def run_attention(
        self,
        attn_input: torch.Tensor,
        metadata: M3ProAttentionMetadata,
        selected_blocks: torch.Tensor,
        rope_freqs: torch.Tensor | None = None,
        *,
        host_prefetch: HostMainKVPrefetch | None = None,
    ) -> torch.Tensor:
        return self.self_attn(
            attn_input, metadata, selected_blocks, rope_freqs, host_prefetch=host_prefetch
        )

    def prepare_ffn(
        self,
        attention_output: torch.Tensor,
        residual: torch.Tensor,
        *,
        router_input: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.post_attention_layernorm(
            attention_output, residual, router_input=router_input
        )

    def run_ffn(
        self, pre_ffn_norm: torch.Tensor, *, router_input: torch.Tensor | None = None
    ) -> torch.Tensor:
        if router_input is not None:
            return self.mlp.forward_with_router_input(pre_ffn_norm, router_input)
        return self.mlp(pre_ffn_norm)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        metadata: M3ProAttentionMetadata,
        selected_blocks: torch.Tensor,
    ) -> M3ProDecoderLayerOutput:
        attn_input, residual = self.prepare_attention(hidden_states, residual)
        attention_output = self.run_attention(attn_input, metadata, selected_blocks)
        pre_ffn_norm, residual = self.prepare_ffn(attention_output, residual)
        hidden_states = self.run_ffn(pre_ffn_norm)
        return M3ProDecoderLayerOutput(hidden_states, residual, pre_ffn_norm)
