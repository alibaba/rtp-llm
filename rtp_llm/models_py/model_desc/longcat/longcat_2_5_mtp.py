"""Python model descriptor for LongCat-2.5 single-layer dense MTP draft model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Optional, cast

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce
from rtp_llm.models_py.model_desc.block_map import (
    get_attention_inputs_value,
    get_primary_attention_inputs,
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
        self._mtp_last_hidden_states: Optional[torch.Tensor] = None

    def has_mtp_hidden_buffer(self) -> bool:
        return bool(self.parallelism_config.prefill_cp_config.is_enabled())

    def get_mtp_last_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        if self._mtp_last_hidden_states is None:
            return None
        if int(num_tokens) < 0:
            return self._mtp_last_hidden_states
        return self._mtp_last_hidden_states[: int(num_tokens)]

    def _gather_cp_last_hidden_by_request(
        self, hidden_states: torch.Tensor, cp_info: Any
    ) -> torch.Tensor:
        lengths = cp_info.prefill_actual_input_lengths_cpu.to(dtype=torch.long).reshape(
            -1
        )
        batch_size = int(lengths.numel())
        if batch_size == 0 or hidden_states.size(0) == 0:
            return hidden_states.new_zeros((0, hidden_states.size(-1)))
        mask = cp_info.prefill_qkv_padding_mask
        lm_last = (lengths.cumsum(0) - 1).to(device=mask.device, dtype=torch.long)
        valid_indices = torch.searchsorted(mask.cumsum(0), lm_last + 1, right=False)
        sel = (
            cp_info.prefill_qkv_restore_indice.to(device=mask.device)
            .index_select(0, valid_indices)
            .to(device=hidden_states.device, dtype=torch.long)
        )
        chunk_len = int(hidden_states.size(0))
        owner = torch.div(sel, chunk_len, rounding_mode="floor")
        local_off = sel - owner * chunk_len
        mine = (owner == int(self.parallelism_config.tp_rank)).unsqueeze(-1)
        local_sel = torch.where(
            mine,
            hidden_states.index_select(0, local_off),
            hidden_states.new_zeros((batch_size, hidden_states.size(1))),
        )
        return all_reduce(local_sel, group=Group.TP)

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
        self,
        inputs: PyModelInputs,
        fmha_impl: Optional[Mapping[str, MlaImplBase]] = None,
    ) -> PyModelOutputs:
        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)

        input_ids: torch.Tensor = inputs.input_ids
        if (
            input_ids.shape[0] == 0
            and not self.parallelism_config.prefill_cp_config.is_enabled()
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
        primary_attn = get_primary_attention_inputs(inputs, self.kv_cache)
        if self.parallelism_config.prefill_cp_config.is_enabled() and bool(
            primary_attn.is_prefill
        ):
            cp_info = primary_attn.context_parallel_info
            if (
                cp_info is not None
                and cp_info.prefill_qkv_restore_indice is not None
                and cp_info.prefill_qkv_restore_indice.numel() > 0
            ):
                self._mtp_last_hidden_states = self._gather_cp_last_hidden_by_request(
                    hidden_states, cp_info
                )
        return PyModelOutputs(hidden_states)


__all__ = ["LongCat25MtpModel"]
