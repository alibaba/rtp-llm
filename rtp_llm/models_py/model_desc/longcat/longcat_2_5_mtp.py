"""Python model descriptor for LongCat-2.5 single-layer dense MTP draft model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Optional, cast

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.block_map import (
    get_attention_inputs_value,
    select_attention_inputs_for_tag,
)
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import AttnImplFactory, Embedding, LinearFactory, RMSNorm
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import MlaImplBase
from rtp_llm.models_py.modules.longcat import (
    LongCatDecoderLayer,
    fused_mtp_enorm_hnorm_cat,
)
from rtp_llm.ops import MoeConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W


class LongCat25MtpModel(GptModelBase):
    """LongCat-2.5 single-layer dense MTP draft model."""

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: ModelWeights,
        moe_config: MoeConfig,
        max_generate_batch_size: int,
        fmha_config=None,
        py_hw_kernel_config=None,
    ):
        super().__init__(
            model_config,
            parallelism_config,
            weights,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        self.eps = float(model_config.layernorm_eps)
        self.is_sparse = bool(model_config.attn_config.is_sparse)

        self.embed_tokens = Embedding(
            model_config, parallelism_config, weights.get_global_weight(W.embedding)
        )
        layer_w = weights.weights[0]
        self.enorm_weight = layer_w[W.multi_tokens_predict_enorm]
        self.hnorm_weight = layer_w[W.multi_tokens_predict_hnorm]
        self.eh_proj = LinearFactory.create_linear_from_weights(
            layer_w,
            W.multi_tokens_predict_eh_proj,
            quant_config=model_config.quant_config,
            hw_kernel_config=py_hw_kernel_config,
        )

        enable_cuda_graph = (
            py_hw_kernel_config.enable_cuda_graph
            if py_hw_kernel_config is not None
            else False
        )
        self.layers = nn.ModuleList(
            [
                LongCatDecoderLayer(
                    config=model_config,
                    parallelism_config=parallelism_config,
                    weights=layer_w,
                    global_weights=weights.global_weights,
                    layer_idx=idx,
                    moe_config=moe_config,
                    enable_cuda_graph=enable_cuda_graph,
                    hw_kernel_config=py_hw_kernel_config,
                    alt_stream=None,
                )
                for idx in range(self.layer_num)
            ]
        )
        self.norm = RMSNorm(weights.get_global_weight(W.final_ln_gamma), eps=self.eps)

    def _get_fmha_group_tags(self) -> list[str]:
        return ["default", "indexer_kv"] if self.is_sparse else ["default"]

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> dict[str, MlaImplBase]:
        attention_inputs = get_attention_inputs_value(inputs)
        default_inputs = select_attention_inputs_for_tag(attention_inputs, "default")
        default_impl = cast(
            MlaImplBase,
            AttnImplFactory.get_fmha_impl(
                self.config,
                self.parallelism_config,
                self.weight,
                default_inputs,
                self.fmha_config,
                is_cuda_graph,
                cuda_graph_selection_mode,
            ),
        )
        impls: dict[str, MlaImplBase] = {"default": default_impl}
        if self.is_sparse:
            indexer_inputs = select_attention_inputs_for_tag(
                attention_inputs, "indexer_kv"
            )
            impls["indexer_kv"] = (
                default_impl
                if indexer_inputs is default_inputs
                else cast(
                    MlaImplBase,
                    AttnImplFactory.get_fmha_impl(
                        self.config,
                        self.parallelism_config,
                        self.weight,
                        indexer_inputs,
                        self.fmha_config,
                        is_cuda_graph,
                        cuda_graph_selection_mode,
                    ),
                )
            )
        return impls

    def _get_layer_kv_map(self, layer_idx: int) -> Optional[Dict[str, LayerKVCache]]:
        if self.kv_cache is None:
            return None
        return {
            str(cache.tag): cache
            for cache in self.kv_cache.get_layer_cache_groups(layer_idx)
        }

    def forward(
        self, inputs: PyModelInputs, fmha_impl: Optional[Mapping[str, MlaImplBase]] = None
    ) -> PyModelOutputs:
        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)

        input_ids: torch.Tensor = inputs.input_ids
        if (
            input_ids.shape[0] == 0
            and self.parallelism_config.get_attn_tp_size() == 1
        ):
            return PyModelOutputs(
                torch.empty(
                    (0, self.config.hidden_size),
                    dtype=self.embed_tokens.weight.dtype,
                    device=input_ids.device,
                )
            )

        raw_ids = (
            input_ids if input_ids.dtype == torch.int32 else input_ids.to(torch.int32)
        )
        vocab_limit = int(self.embed_tokens.weight.size(0))
        emb_input_ids = raw_ids.clamp(min=0, max=max(vocab_limit - 1, 0))
        embed = self.embed_tokens(emb_input_ids)
        target_h = inputs.input_hiddens[: embed.shape[0]]
        cat_eh = fused_mtp_enorm_hnorm_cat(
            embed,
            target_h,
            self.enorm_weight,
            self.hnorm_weight,
            eps=self.eps,
            raw_ids=raw_ids,
            vocab_limit=vocab_limit,
        )
        hidden_states = self.eh_proj(cat_eh)

        indexer_shared_cache: Dict[str, Any] = {}
        active_layers = self.layers[: self.layer_num]
        prenormed_h0: Optional[torch.Tensor] = None
        for idx, decoder_layer in enumerate(active_layers):
            next_norm = (
                active_layers[idx + 1].input_layernorm_0
                if idx + 1 < len(active_layers)
                else self.norm
            )
            hidden_states, prenormed_h0 = decoder_layer(
                hidden_states,
                fmha_impl=fmha_impl,
                kv_cache=self._get_layer_kv_map(idx),
                indexer_shared_cache=indexer_shared_cache,
                prenormed_h0=prenormed_h0,
                next_norm_weight=next_norm.weight,
                next_norm_eps=self.eps,
            )
        hidden_states = (
            prenormed_h0 if prenormed_h0 is not None else self.norm(hidden_states)
        )
        return PyModelOutputs(hidden_states)


__all__ = ["LongCat25MtpModel"]
