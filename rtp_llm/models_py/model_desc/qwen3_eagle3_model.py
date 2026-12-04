from typing import Any, Optional

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.block_map import select_fmha_impl_for_layer
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.model_desc.qwen3 import Qwen3DecoderLayer
from rtp_llm.models_py.modules import Embedding, LinearFactory, RMSNorm
from rtp_llm.models_py.speculative.draft_interface import (
    DraftInputPolicy,
    MultimodalShiftMode,
    SpeculativeCapabilities,
)
from rtp_llm.ops import ParallelismConfig
from rtp_llm.ops.compute_ops import PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W


class Qwen3Eagle3Model(GptModelBase):
    """Python EAGLE-3 draft model consuming ``W.eagle3_*`` layer weights."""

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
        super().__init__(
            config,
            parallelism_config,
            weights,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )

        self.embed_tokens = Embedding(
            config, parallelism_config, weights.get_global_weight(W.embedding)
        )
        layer_ws = weights.weights[0]
        self.input_norm = RMSNorm(
            layer_ws[W.eagle3_input_norm_gamma], eps=config.layernorm_eps
        )
        self.fc_norm = RMSNorm(
            layer_ws[W.eagle3_fc_norm_gamma], eps=config.layernorm_eps
        )
        self.fc_proj = LinearFactory.create_linear_from_weights(
            layer_ws,
            W.eagle3_fc_proj,
            quant_config=quant_config,
            hw_kernel_config=py_hw_kernel_config,
        )
        try:
            fc_proj_in_features = self.fc_proj.in_features
        except AttributeError:
            fc_proj_in_features = None
        if type(fc_proj_in_features) is int and fc_proj_in_features > 0:
            self._fc_proj_in_features = fc_proj_in_features
        else:
            fc_proj_raw = layer_ws[W.eagle3_fc_proj]
            self._fc_proj_in_features = (
                int(fc_proj_raw.shape[0])
                if torch.is_tensor(fc_proj_raw) and fc_proj_raw.dim() == 2
                else int(config.hidden_size)
            )

        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    config,
                    parallelism_config,
                    idx,
                    weights.weights[idx],
                    quant_config=quant_config,
                    hw_kernel_config=py_hw_kernel_config,
                )
                for idx in range(self.layer_num)
            ]
        )
        self.norm = (
            RMSNorm(weights.global_weights[W.final_ln_gamma], eps=config.layernorm_eps)
            if W.final_ln_gamma in weights.global_weights
            else None
        )

    def get_speculative_capabilities(self) -> SpeculativeCapabilities:
        caps = super().get_speculative_capabilities()
        caps.propose_method = "forward"
        caps.commit_method = None
        caps.owns_draft_sampling = False
        caps.skips_lm_head_on_propose = False
        caps.cuda_graph_input_hidden_size = self._warmup_hidden_width()
        caps.keep_full_model_config_in_init = False
        caps.single_module_only_in_init = True
        return caps

    def get_draft_input_policy(self) -> DraftInputPolicy:
        return DraftInputPolicy(
            shift_prefill_tokens=True,
            shift_prefill_positions=True,
            multimodal_shift_mode=MultimodalShiftMode.NONE,
            has_prepare_draft_prefill_hook=False,
        )

    def _warmup_hidden_width(self) -> int:
        try:
            return int(self._fc_proj_in_features)
        except AttributeError:
            pass
        try:
            fc_proj = self.fc_proj
        except AttributeError:
            fc_proj = None
        try:
            fc_proj_in_features = fc_proj.in_features
        except AttributeError:
            fc_proj_in_features = None
        if type(fc_proj_in_features) is int and fc_proj_in_features > 0:
            return fc_proj_in_features
        try:
            weight = fc_proj.weight
        except AttributeError:
            weight = None
        if torch.is_tensor(weight) and weight.dim() == 2:
            return int(weight.size(1))
        return int(self.config.hidden_size)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        inputs_embeds = self.embed_tokens(inputs.input_ids)
        last_hidden_states = inputs.input_hiddens
        if last_hidden_states is None or last_hidden_states.numel() == 0:
            if self.kv_cache is not None:
                raise RuntimeError(
                    "Qwen3Eagle3Model expected target hidden states in inputs.input_hiddens"
                )
            last_hidden_states = torch.zeros(
                (inputs_embeds.shape[0], self._warmup_hidden_width()),
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )

        e_norm = self.input_norm(inputs_embeds)
        h_norm = self.fc_norm(self.fc_proj(last_hidden_states))
        hidden_states = e_norm + h_norm

        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)
        for i, decoder_layer in enumerate(self.layers[: self.layer_num]):
            layer_fmha_impl = select_fmha_impl_for_layer(fmha_impl, self.kv_cache, i)
            hidden_states = decoder_layer(
                hidden_states,
                layer_fmha_impl,
                kv_cache=self.kv_cache.get_layer_cache(i) if self.kv_cache else None,
            )
        if self.norm is not None:
            hidden_states = self.norm(hidden_states)
        return PyModelOutputs(hidden_states)


__all__ = [
    "Qwen3Eagle3Model",
]
