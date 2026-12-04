"""Python model descriptor for LongCat-2.5 (dual-lane ScMoE + DSA + OE)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Optional, cast

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.distributed.collective_torch import Group, all_gather
from rtp_llm.models_py.model_desc.block_map import (
    AttentionInputs,
    get_attention_inputs_value,
    get_primary_attention_inputs,
    select_attention_inputs_for_tag,
)
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import AttnImplFactory, Embedding, RMSNorm
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import MlaImplBase
from rtp_llm.models_py.modules.longcat import FusedOverEmbedding, LongCatDecoderLayer
from rtp_llm.models_py.modules.longcat._over_embedding_triton import (
    resolve_oe_placement,
)
from rtp_llm.ops import MoeConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import (
    LayerKVCache,
    PyAttentionInputs,
    PyModelInputs,
    PyModelOutputs,
)
from rtp_llm.utils.model_weight import W


def _select_optional_tag(
    attention_inputs: AttentionInputs, tag: str
) -> Optional[PyAttentionInputs]:
    try:
        return attention_inputs[tag]  # type: ignore[index]
    except (KeyError, TypeError):
        return None


def _build_lane1_weights_view(weights: ModelWeights) -> ModelWeights:
    """Create a zero-copy ``ModelWeights`` view mapping Lane-1 keys to ``W.mla_*``."""
    view = ModelWeights(len(weights.weights), weights.device, weights._dtype)
    view.global_weights = weights.global_weights
    remap = (
        (W.mla_kc, W.lc_attn1_kc),
        (W.mla_kc_s, W.lc_attn1_kc_s),
        (W.mla_vc, W.lc_attn1_vc),
        (W.mla_vc_s, W.lc_attn1_vc_s),
        (W.mla_kv_b_w, W.lc_attn1_kv_b_w),
        (W.mla_kv_b_s, W.lc_attn1_kv_b_s),
        (W.mla_q_b_w, W.lc_attn1_q_b_w),
        (W.mla_q_b_s, W.lc_attn1_q_b_s),
        (W.mla_fusedqkrope_w, W.lc_attn1_fusedqkrope_w),
        (W.mla_fusedqkrope_s, W.lc_attn1_fusedqkrope_s),
        (W.mla_q_a_ln_gamma, W.lc_attn1_q_a_ln_gamma),
        (W.mla_kv_a_ln_gamma, W.lc_attn1_kv_a_ln_gamma),
        (W.attn_o_w, W.lc_attn1_o_w),
        (W.attn_o_s, W.lc_attn1_o_s),
    )
    for idx, lw in enumerate(weights.weights):
        alias = dict(lw)
        for dst_k, src_k in remap:
            if src_k in lw:
                alias[dst_k] = lw[src_k]
        view.weights[idx] = alias
    return view


class LongCat25Model(GptModelBase):
    """LongCat-2.5 Python inference model."""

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
        extra = model_config.longcat_extra_config or {}
        self.is_sparse = bool(model_config.attn_config.is_sparse)
        self.has_lane1 = ("use_scmoe" in extra and bool(extra["use_scmoe"])) and (
            len(weights.weights) > 0 and W.lc_attn1_fusedqkrope_w in weights.weights[0]
        )
        self.has_oe = (
            ("enable_over_embedding" in extra and bool(extra["enable_over_embedding"]))
            and W.lc_oe_proj_stacked in weights.global_weights
        )

        if self.has_oe:
            world_size = int(parallelism_config.world_size or 1)
            oe_gpu_shard_arg: Optional[bool] = None
            if W.lc_oe_embed_merged not in weights.global_weights:
                oe_n = int(extra["oe_neighbor_num"] if "oe_neighbor_num" in extra else 5)
                oe_k = int(extra["oe_split_num"] if "oe_split_num" in extra else 4)
                oe_num = max(1, (oe_n - 1) * oe_k)
                oe_ratio = float(extra["oe_vocab_size_ratio"] if "oe_vocab_size_ratio" in extra else 0.0)
                oe_dim = int(weights.global_weights[W.lc_oe_proj_stacked].shape[1])
                est_oe_bytes = (
                    int(model_config.vocab_size * oe_ratio) * oe_dim * 2 * oe_num
                )
                _, shard_flag = resolve_oe_placement(
                    world_size=world_size,
                    oe_num=oe_num,
                    est_table_bytes=est_oe_bytes,
                )
                if shard_flag:
                    oe_gpu_shard_arg = True
            self.embed_tokens: nn.Module = FusedOverEmbedding(
                model_config,
                parallelism_config,
                weights.global_weights,
                shard_group=Group.STAGE if world_size > 1 else Group.TP,
                oe_gpu_shard=oe_gpu_shard_arg,
            )
            if (
                self.embed_tokens.oe_embed_merged is None
                and W.lc_oe_embed_merged in weights.global_weights
            ):
                weights.global_weights.pop(W.lc_oe_embed_merged, None)
        else:
            self.embed_tokens = Embedding(
                model_config, parallelism_config, weights.get_global_weight(W.embedding)
            )

        enable_cuda_graph = (
            py_hw_kernel_config.enable_cuda_graph
            if py_hw_kernel_config is not None
            else False
        )
        can_alt_stream = (
            torch.cuda.is_available()
            and self.has_lane1
            and parallelism_config.get_ffn_tp_size() == 1
        )
        self._alt_stream = torch.cuda.Stream() if can_alt_stream else None

        self._attn1_weights_view = (
            _build_lane1_weights_view(weights) if self.has_lane1 else None
        )

        self.layers = nn.ModuleList(
            [
                LongCatDecoderLayer(
                    config=model_config,
                    parallelism_config=parallelism_config,
                    weights=weights.weights[idx],
                    global_weights=weights.global_weights,
                    layer_idx=idx,
                    moe_config=moe_config,
                    enable_cuda_graph=enable_cuda_graph,
                    hw_kernel_config=py_hw_kernel_config,
                    alt_stream=self._alt_stream,
                )
                for idx in range(self.layer_num)
            ]
        )
        self._ll_max_tokens = 0
        self._dp_capture_pad_tokens = 0
        self._synced_moe_max_tokens: Optional[int] = None
        self._has_dp_ep_moe = False
        self._dp_ep_chunk_tokens = 0
        for layer in self.layers:
            if layer.moe is not None:
                if self._ll_max_tokens <= 0 and layer.moe.ll_max_tokens > 0:
                    self._ll_max_tokens = int(layer.moe.ll_max_tokens)
                if layer.moe._dp_ep_moe is not None:
                    self._has_dp_ep_moe = True
                    self._dp_ep_chunk_tokens = max(
                        self._dp_ep_chunk_tokens,
                        int(layer.moe._dp_ep_moe._PREFILL_CHUNK_TOKENS),
                    )
        self.norm = RMSNorm(
            weights.get_global_weight(W.final_ln_gamma),
            eps=model_config.layernorm_eps,
        )

    def set_dp_capture_pad_tokens(self, pad_tokens: int) -> None:
        pad = int(pad_tokens)
        if pad <= 0:
            return
        self._dp_capture_pad_tokens = pad
        if self.has_oe:
            cast(FusedOverEmbedding, self.embed_tokens)._dp_capture_pad_tokens = pad
        for layer in self.layers:
            if layer.moe is not None:
                layer.moe.set_dp_capture_pad_tokens(pad)

    def _get_fmha_group_tags(self) -> list[str]:
        tags = ["default"]
        if self.is_sparse:
            tags.append("indexer_kv")
        if self.has_lane1:
            tags.append("attn1_kv")
        return tags

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> dict[str, MlaImplBase]:
        if (
            is_cuda_graph
            and int(self.parallelism_config.dp_size) > 1
            and inputs.input_ids is not None
        ):
            cur = int(inputs.input_ids.shape[0])
            if cur > self._dp_capture_pad_tokens:
                self.set_dp_capture_pad_tokens(cur)
        attention_inputs = get_attention_inputs_value(inputs)
        default_inputs = select_attention_inputs_for_tag(attention_inputs, "default")
        impls: dict[str, MlaImplBase] = {}
        for tag in self._get_fmha_group_tags():
            group_inputs = select_attention_inputs_for_tag(attention_inputs, tag)
            if tag == "indexer_kv" and group_inputs is default_inputs:
                impls[tag] = impls["default"]
                continue
            weight_obj = (
                self._attn1_weights_view
                if (tag == "attn1_kv" and self._attn1_weights_view is not None)
                else self.weight
            )
            impls[tag] = cast(
                MlaImplBase,
                AttnImplFactory.get_fmha_impl(
                    self.config,
                    self.parallelism_config,
                    weight_obj,
                    group_inputs,
                    self.fmha_config,
                    is_cuda_graph,
                    cuda_graph_selection_mode,
                ),
            )
        return impls

    def _get_layer_kv_map(self, layer_idx: int) -> Optional[Dict[str, LayerKVCache]]:
        if self.kv_cache is None:
            return None
        return {
            str(cache.tag): cache
            for cache in self.kv_cache.get_layer_cache_groups(layer_idx)
        }

    def _sync_device(self) -> torch.device:
        if torch.cuda.is_available():
            try:
                if (
                    not torch.distributed.is_initialized()
                    or torch.distributed.get_backend() != "gloo"
                ):
                    return torch.device("cuda", torch.cuda.current_device())
            except (ValueError, RuntimeError):
                return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def prepare_moe_forward(self, tokens: int, is_prefill: bool) -> bool:
        """Synchronize EP/DP phase and token ceiling before graph vs eager selection."""
        self._synced_moe_max_tokens = None
        for layer in self.layers:
            if layer.moe is not None and layer.moe._dp_ep_moe is not None:
                layer.moe._dp_ep_moe._synced_t_pad = None
        if int(self.parallelism_config.dp_size) <= 1 or (
            self._ll_max_tokens <= 0 and not self._has_dp_ep_moe
        ):
            return True
        sync_dev = self._sync_device()
        local_meta = torch.tensor(
            [int(tokens), int(bool(is_prefill))],
            device=sync_dev,
            dtype=torch.int64,
        )
        gathered = all_gather(local_meta, group=Group.STAGE).view(-1, 2)
        max_tokens = int(gathered[:, 0].max().item())
        any_prefill = bool(gathered[:, 1].max().item())
        self._synced_moe_max_tokens = max_tokens
        for layer in self.layers:
            if layer.moe is not None and layer.moe._dp_ep_moe is not None:
                layer.moe._dp_ep_moe._synced_t_pad = max_tokens
        within_ll = self._ll_max_tokens <= 0 or max_tokens <= self._ll_max_tokens
        within_dp_ep = (
            self._dp_ep_chunk_tokens <= 0 or max_tokens <= self._dp_ep_chunk_tokens
        )
        return (not any_prefill) and within_ll and within_dp_ep

    def _resolve_moe_token_chunks(
        self,
        local_tokens: int,
        device: torch.device,
        synced_max_tokens: Optional[int] = None,
    ) -> int:
        if self._ll_max_tokens <= 0 or (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        ):
            return 1
        if synced_max_tokens is not None:
            max_n = int(synced_max_tokens)
        elif int(self.parallelism_config.dp_size) > 1:
            n_t = torch.tensor([int(local_tokens)], device=device, dtype=torch.int64)
            max_n = int(all_gather(n_t, group=Group.STAGE).max().item())
        else:
            max_n = int(local_tokens)
        return max(1, (max_n + self._ll_max_tokens - 1) // self._ll_max_tokens)

    def forward(
        self, inputs: PyModelInputs, fmha_impl: Optional[Mapping[str, MlaImplBase]] = None
    ) -> PyModelOutputs:
        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)

        attention_inputs = get_attention_inputs_value(inputs)
        primary_attn = get_primary_attention_inputs(inputs, self.kv_cache)
        indexer_shared_cache: Dict[str, Any] = {}

        synced_max = self._synced_moe_max_tokens
        self._synced_moe_max_tokens = None

        input_ids: torch.Tensor = inputs.input_ids
        moe_token_chunks = self._resolve_moe_token_chunks(
            int(input_ids.shape[0]), input_ids.device, synced_max_tokens=synced_max
        )
        if (
            input_ids.shape[0] == 0
            and self.parallelism_config.get_attn_tp_size() == 1
        ):
            if (
                self.has_oe
                and cast(FusedOverEmbedding, self.embed_tokens)._needs_gather_scatter_sharded()
            ):
                _ = self.embed_tokens(input_ids)
            hidden_states = torch.empty(
                (0, self.config.hidden_size),
                dtype=self.weight.get_global_weight(W.final_ln_gamma).dtype,
                device=input_ids.device,
            )
            for idx, decoder_layer in enumerate(self.layers[: self.layer_num]):
                hidden_states = decoder_layer(
                    hidden_states,
                    fmha_impl=fmha_impl,
                    kv_cache=self._get_layer_kv_map(idx),
                    moe_token_chunks=moe_token_chunks,
                    indexer_shared_cache=indexer_shared_cache,
                )
            return PyModelOutputs(hidden_states)

        position_ids = inputs.combo_position_ids
        token_type_ids = inputs.embedding_inputs.combo_tokens_type_ids
        text_tokens_mask = inputs.embedding_inputs.text_tokens_mask

        if self.has_oe:
            layer0_kv = self._get_layer_kv_map(0) if self.layer_num > 0 else None
            oe_kv_cache = layer0_kv["oe_token_kv"] if (layer0_kv and "oe_token_kv" in layer0_kv) else None
            oe_attn_inputs = (
                _select_optional_tag(attention_inputs, "oe_token_kv")
                if oe_kv_cache is not None
                else None
            )
            hidden_states = self.embed_tokens(
                input_ids,
                oe_kv_cache=oe_kv_cache,
                oe_attn_inputs=oe_attn_inputs,
                position_ids=position_ids,
                token_type_ids=token_type_ids,
                text_tokens_mask=text_tokens_mask,
            )
        else:
            hidden_states = self.embed_tokens(
                input_ids, position_ids, token_type_ids, text_tokens_mask
            )

        self.begin_aux_hidden_capture(
            hidden_states, bool(primary_attn.is_target_verify)
        )
        active_layers = self.layers[: self.layer_num]
        prenormed_h0: Optional[torch.Tensor] = None
        norm_eps = float(self.config.layernorm_eps)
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
                moe_token_chunks=moe_token_chunks,
                indexer_shared_cache=indexer_shared_cache,
                prenormed_h0=prenormed_h0,
                next_norm_weight=next_norm.weight,
                next_norm_eps=norm_eps,
            )
            self.capture_aux_hidden(idx, hidden_states)
        self.finish_aux_hidden_capture()

        hidden_states = (
            prenormed_h0 if prenormed_h0 is not None else self.norm(hidden_states)
        )
        return PyModelOutputs(hidden_states)


__all__ = ["LongCat25Model"]
