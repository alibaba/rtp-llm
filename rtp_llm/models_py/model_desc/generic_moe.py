import logging
from collections.abc import Mapping
from typing import Any, Dict, Optional

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce
from rtp_llm.models_py.model_desc.block_map import (
    get_attention_inputs_value,
    get_layer_caches_for_groups,
    select_fmha_impl_for_group,
    select_fmha_impl_for_layer,
)
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import (
    CausalAttention,
    DenseMLP,
    Embedding,
    FakeBalanceExpert,
    FusedMoeFactory,
    GroupTopK,
    LinearFactory,
    MlaAttention,
    MultimodalEmbeddingInjector,
    RMSNorm,
    RMSResNorm,
    SelectTopk,
    SigmoidGateScaleAdd,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import ExpertGatePayload
from rtp_llm.ops import HWKernelConfig, MoeConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W

logger = logging.getLogger(__name__)


class GenericMoeLayer(nn.Module):
    """Generic MoE layer supporting both Qwen3 and internal model."""

    _shared_mlp_cls = None
    # Set when a model records the logical router's top-k (R3 route capture).
    # The fused gate pack computes top-k inside the expert kernel and would
    # bypass that record, so it is disabled for capturing layers.
    route_capture = False

    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        moe_config: MoeConfig,
        max_generate_batch_size: int = 0,
        enable_cuda_graph: bool = False,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
        linear_factory=None,
        layer_id: int = -1,
    ):
        super().__init__()
        self.linear_factory = linear_factory or LinearFactory
        self.config = config
        self.parallelism_config = parallelism_config
        self.batch_invariant = (
            getattr(hw_kernel_config, "batch_invariant", False) is True
        )
        self.ffn_tp_size = parallelism_config.get_ffn_tp_size()
        self.ep_size = parallelism_config.ep_size

        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.inter_size
        self.num_experts = config.eplb_config.phy_exp_num(config.expert_num)
        self.top_k = config.moe_k

        # Get quant_config from model_config
        quant_config = config.quant_config
        self.gate = self.linear_factory.create_linear_from_weights(
            weights, W.moe_gate, None, None, quant_config, hw_kernel_config
        )
        self.select_topk = SelectTopk(config=config)
        if moe_config.fake_balance_expert:
            if W.log2phy in weights:
                raise ValueError("fake_balance_expert cannot be combined with EPLB")
            self.fake_balance_expert = FakeBalanceExpert(
                expert_num=config.expert_num,
                moe_k=config.moe_k,
                dp_rank=parallelism_config.dp_rank,
                dp_size=parallelism_config.dp_size,
                ep_size=parallelism_config.ep_size,
            )
        else:
            self.fake_balance_expert = None
        config_adapter = MoEConfigAdapter(
            model_config=config,
            parallelism_config=parallelism_config,
            moe_config=moe_config,
            quant_config=quant_config,
            enable_cuda_graph=enable_cuda_graph,
            batch_invariant=self.batch_invariant,
        )
        config_adapter.layer_id = layer_id
        config_adapter.has_shared_expert_gate = W.shared_expert_gate in weights
        self.fused_moe = FusedMoeFactory().create_fused_moe(config_adapter, weights)
        self._uses_shared_expert_gates = getattr(
            getattr(self.fused_moe, "fused_experts", None),
            "uses_shared_expert_gates",
            False,
        )
        router = self.fused_moe.router
        router_tp_size = router.tp_collective_size

        self.num_local_experts = self.num_experts // max(self.ep_size, 1)
        self.add_shared_expert = (
            config.moe_style == 2 and not self.fused_moe.includes_shared_expert
        )
        if self.add_shared_expert:
            self.shared_expert = (self._shared_mlp_cls or DenseMLP)(
                config.activation_type,
                parallelism_config,
                weights,
                quant_config,
                hw_kernel_config=hw_kernel_config,
                linear_factory=self.linear_factory,
            )
        else:
            self.shared_expert = None
        if weights.get(W.shared_expert_gate, None) is not None:
            self.shared_expert_gate = self.linear_factory.create_linear_from_weights(
                weights,
                W.shared_expert_gate,
                None,
                None,
                quant_config=quant_config,
                # For ROCm devices shared_expert_gate is not pre-swizzled during weight
                # loading and its single output column does not satisfy the SwizzleA
                # layout. Keep this scalar projection on the no-swizzle backend.
                hw_kernel_config=hw_kernel_config if self.batch_invariant else None,
            )
            self.sigmoid_gate_scale_add = SigmoidGateScaleAdd()
        else:
            self.shared_expert_gate = None
            self.sigmoid_gate_scale_add = None

        self.use_ep_shared_allreduce = (
            self.shared_expert is not None and self.ffn_tp_size > 1 and self.ep_size > 1
        )
        self.use_unified_tp_allreduce = (
            self.shared_expert is not None
            and self.ffn_tp_size > 1
            and self.ep_size == 1
            and self.ffn_tp_size == router_tp_size
            and router.supports_skip_tp_allreduce
        )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "GenericMoE unified TP all-reduce %s "
                "(router=%s, ffn_tp_size=%d, router_tp_size=%d, ep_size=%d)",
                "enabled" if self.use_unified_tp_allreduce else "disabled",
                type(router).__name__,
                self.ffn_tp_size,
                router_tp_size,
                self.ep_size,
            )

        # for group topk
        self.correction_bias = weights.get(W.e_score_correction_b, None)

    def _merge_shared_expert_output(
        self,
        hidden_states: torch.Tensor,
        experts_output: torch.Tensor,
        shared_expert_output: torch.Tensor,
        gate_output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.shared_expert_gate is not None:
            if (
                gate_output is None
                and not self.batch_invariant
                and hidden_states.is_cuda
                and torch.version.hip is None
                and hidden_states.ndim == 2
                and 1 <= hidden_states.shape[0] <= 128
                and hidden_states.shape[1] <= 4096
                and hidden_states.dtype in (torch.bfloat16, torch.float16)
                and hidden_states.stride(-1) == 1
                and shared_expert_output.stride(-1) == 1
                and experts_output.stride(-1) == 1
                and getattr(self.shared_expert_gate, "bias", None) is None
                and getattr(self.shared_expert_gate, "weight_scales", None) is None
                and isinstance(getattr(self.shared_expert_gate, "weight", None), torch.Tensor)
                and self.shared_expert_gate.weight.dtype == hidden_states.dtype
                and self.shared_expert_gate.weight.shape == (1, hidden_states.shape[1])
                and self.shared_expert_gate.weight.is_contiguous()
            ):
                from rtp_llm.models_py.triton_kernels.common.moe_gating import (
                    fused_linear_sigmoid_gate_scale_add_triton,
                )

                return fused_linear_sigmoid_gate_scale_add_triton(
                    hidden_states,
                    self.shared_expert_gate.weight,
                    shared_expert_output,
                    experts_output,
                )
            if gate_output is None:
                gate_output = self.shared_expert_gate(hidden_states)  # [T, 1]
            self.sigmoid_gate_scale_add(
                gate_output, shared_expert_output, experts_output
            )
            return experts_output
        return experts_output + shared_expert_output

    def _gate_shared_expert_output(
        self,
        hidden_states: torch.Tensor,
        shared_expert_output: torch.Tensor,
        gate_output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.shared_expert_gate is not None:
            if gate_output is None:
                gate_output = self.shared_expert_gate(hidden_states)  # [T, 1]
            return torch.sigmoid(gate_output) * shared_expert_output
        return shared_expert_output

    def _routed_shared_gates(
        self, hidden_states: torch.Tensor, *, use_static_buffer: bool = True
    ) -> torch.Tensor:
        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.shared_inputs import (
            shared_expert_sigmoid,
        )

        if self.shared_expert_gate is None or self.ffn_tp_size != 1:
            raise ValueError("Gated MegaMoE requires a complete gated shared expert")
        # Preserve the original linear output dtype/rounding before FP32 sigmoid.
        return shared_expert_sigmoid(
            self.shared_expert_gate(hidden_states), use_static_buffer=use_static_buffer
        )

    def _uses_fused_gate_pack(self, router_logits: torch.Tensor) -> bool:
        return (
            not self.route_capture
            and self.fused_moe.supports_gate_pack is True
            and (
                self._uses_shared_expert_gates
                # Preserve the explicit batch-invariant router in routed-only MoE.
                or (
                    not self.batch_invariant
                    and not self.fused_moe.includes_shared_expert
                )
            )
            and router_logits.dtype == torch.bfloat16
            and router_logits.stride(-1) == 1
            and self.config.scoring_func == 0
            and self.config.has_moe_norm
            and float(self.config.routed_scaling_factor or 1.0) == 1.0
            and self.correction_bias is None
            and self.fake_balance_expert is None
        )

    def _forward_gate_pack(self, hidden_states, router_logits, expert_args):
        return self.fused_moe.forward_gate_pack(
            hidden_states=hidden_states,
            gate_payload=ExpertGatePayload(
                scores=router_logits,
                topk=self.top_k,
                score_func="softmax",
                route_scale=1.0,
                norm_eps=0.0,
            ),
            activation="SiGLU",
            extra_expert_args=expert_args,
        )

    def _select_routing(self, router_logits: torch.Tensor):
        num_tokens = router_logits.size(0)
        topk_weights = torch.empty(
            (num_tokens, self.top_k),
            dtype=torch.float32,
            device=router_logits.device,
        )
        # different executor may need different topk_ids dtype
        topk_ids_dtype = self.fused_moe.topk_ids_dtype
        topk_ids = torch.empty(
            (num_tokens, self.top_k),
            dtype=topk_ids_dtype,
            device=router_logits.device,
        )
        if num_tokens == 0:
            return topk_weights, topk_ids
        if self.correction_bias is not None:
            self.group_topk = GroupTopK()
            self.renormalize = self.config.has_moe_norm
            self.num_expert_group = self.config.moe_n_group

            self.topk_group = self.config.moe_topk_group
            self.n_routed_experts = self.config.expert_num  # config.n_routed_experts
            self.routed_scaling_factor = self.config.routed_scaling_factor
            self.group_topk(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                scores=router_logits,
                correction_bias=self.correction_bias,
                n_group=self.num_expert_group,
                topk_group=self.topk_group,
                topk=self.top_k,
                renormalize=self.renormalize,
                routed_scaling_factor=self.routed_scaling_factor,
            )
        else:
            self.select_topk(router_logits, topk_ids, topk_weights)

        if self.fake_balance_expert is not None:
            self.fake_balance_expert(topk_ids, topk_weights)
        return topk_weights, topk_ids

    def _forward_with_routing(self, hidden_states, topk_weights, topk_ids, expert_args):
        # In pure-TP mode both the routed experts and the shared expert produce
        # TP-partial outputs.  Reduce their sum once instead of reducing each
        # path separately.  This is especially important for decode, where the
        # hidden dimension is small enough that collective launch latency
        # dominates the payload transfer.
        return self.fused_moe(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation="SiGLU",
            skip_tp_allreduce=self.use_unified_tp_allreduce,
            extra_expert_args=expert_args,
        )

    def _forward_routed(self, hidden_states: torch.Tensor) -> torch.Tensor:
        router_logits = self.gate(hidden_states)
        expert_args = None
        if self._uses_shared_expert_gates:
            expert_args = {
                "shared_expert_gates": self._routed_shared_gates(hidden_states)
            }
        if self._uses_fused_gate_pack(router_logits):
            return self._forward_gate_pack(hidden_states, router_logits, expert_args)
        topk_weights, topk_ids = self._select_routing(router_logits)
        return self._forward_with_routing(
            hidden_states, topk_weights, topk_ids, expert_args
        )

    def _finish_forward(self, hidden_states, experts_output, shared_gate_logits=None):
        if self.shared_expert is not None:
            shared_expert_output = self.shared_expert(
                hidden_states,
                skip_allreduce=(
                    self.use_ep_shared_allreduce or self.use_unified_tp_allreduce
                ),
            )
            if self.use_unified_tp_allreduce:
                # Both paths are still TP-partial.  The shared-expert gate is
                # rank-consistent because hidden_states are replicated across
                # TP ranks, so it is safe to apply it before the single
                # all-reduce.
                experts_output = self._merge_shared_expert_output(
                    hidden_states,
                    experts_output,
                    shared_expert_output,
                    shared_gate_logits,
                )
                experts_output = getattr(self, "tp_all_reduce", all_reduce)(
                    experts_output, group=Group.TP
                )
            elif self.use_ep_shared_allreduce:
                # EP mode: routed expert output is already complete
                # (EP combine via all_to_all / all_gather aggregated across ranks).
                # Only the shared expert output is TP-partial and needs all_reduce.
                shared_expert_output = self._gate_shared_expert_output(
                    hidden_states, shared_expert_output, shared_gate_logits
                )
                shared_expert_output = getattr(self, "tp_all_reduce", all_reduce)(
                    shared_expert_output, group=Group.TP
                )
                experts_output = experts_output + shared_expert_output
            else:
                # Fallback path: each path is already complete independently.
                # This includes ffn_tp_size == 1 and routers that retain their
                # own finalize reduction, so only local merging remains.
                experts_output = self._merge_shared_expert_output(
                    hidden_states,
                    experts_output,
                    shared_expert_output,
                    shared_gate_logits,
                )

        return experts_output

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._finish_forward(hidden_states, self._forward_routed(hidden_states))


class DecodeLayerOutput:
    def __init__(self, hidden_states: torch.Tensor, residual: torch.Tensor):
        self.hidden_states = hidden_states
        self.residual = residual


class GenericMoeDecoderLayer(nn.Module):
    """Generic MoE decoder layer supporting Dense/MoE hybrid and shared experts."""

    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        global_weights: Dict[str, torch.Tensor],
        layer_idx: int,
        moe_config: MoeConfig,
        max_generate_batch_size: int = 0,
        enable_cuda_graph: bool = False,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx

        # Get quant_config from model_config
        quant_config = config.quant_config
        if config.attn_config.use_mla:
            self.self_attn = MlaAttention(
                config.attn_config,
                parallelism_config,
                weights,
                layer_idx,
                config.layernorm_eps,
                quant_config,
                hw_kernel_config,
                global_weights=global_weights,
            )
        else:
            attn_configs = config.getAttentionConfigs(
                parallelism_config.get_attn_tp_size()
            )
            self.self_attn = CausalAttention(
                attn_configs,
                parallelism_config,
                weights,
                config.layernorm_eps,
                quant_config,
                hw_kernel_config,
                layer_idx,
            )

        # Determine if this is a Dense layer (before first MoE layer or dense only)
        if layer_idx not in config.moe_layer_index:
            self.mlp = DenseMLP(
                config.activation_type,
                parallelism_config,
                weights,
                quant_config,
                hw_kernel_config=hw_kernel_config,
            )
        else:
            self.mlp = GenericMoeLayer(
                config,
                parallelism_config,
                weights,
                moe_config,
                max_generate_batch_size,
                enable_cuda_graph=enable_cuda_graph,
                hw_kernel_config=hw_kernel_config,
                layer_id=layer_idx,
            )

        # 使用 RMSResNorm 来 fuse residual add 和 layernorm
        self.input_layernorm = RMSResNorm(
            weights[W.pre_ln_gamma], eps=config.layernorm_eps
        )
        self.post_attention_layernorm = RMSResNorm(
            weights[W.post_ln_gamma], eps=config.layernorm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        fmha_impl: Any,
        kv_cache: Optional[LayerKVCache] | Mapping[str, Optional[LayerKVCache]] = None,
    ) -> DecodeLayerOutput:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            fmha_impl=fmha_impl,
            kv_cache=kv_cache,
        )

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)

        hidden_states = self.mlp(hidden_states)

        return DecodeLayerOutput(hidden_states, residual)


class GenericMoeModel(GptModelBase):
    """Generic MoE model supporting Qwen3-MoE, internal model, and other MoE architectures."""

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
        # Determine attention_type from model_config.attn_config.use_mla
        self.embed_tokens = Embedding(
            model_config, parallelism_config, weights.get_global_weight(W.embedding)
        )
        self.multimodal_embedding_injector = (
            MultimodalEmbeddingInjector()
            if model_config.mm_model_config.is_multimodal
            else None
        )
        # Get enable_cuda_graph from py_hw_kernel_config
        enable_cuda_graph = (
            py_hw_kernel_config.enable_cuda_graph
            if py_hw_kernel_config is not None
            else False
        )
        self.layers = nn.ModuleList(
            [
                GenericMoeDecoderLayer(
                    model_config,
                    parallelism_config,
                    weights.weights[idx],
                    weights.global_weights,
                    idx,
                    moe_config,
                    max_generate_batch_size,
                    enable_cuda_graph=enable_cuda_graph,
                    hw_kernel_config=py_hw_kernel_config,
                )
                for idx in range(self.layer_num)
            ]
        )
        self.norm = RMSResNorm(
            weights.get_global_weight(W.final_ln_gamma), eps=model_config.layernorm_eps
        )
        self._init_capture_context(
            self._capture_canonical_layer,
            self._capture_canonical_final,
        )

    def _capture_canonical_layer(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        if residual is None:
            raise ValueError("residual capture requires a residual tensor")
        return hidden_states + residual

    def _capture_canonical_final(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        if residual is None:
            raise ValueError("residual finalization requires a residual tensor")
        return self.norm(hidden_states, residual)[0]

    def _uses_sparse_mla(self) -> bool:
        return bool(
            self.config.attn_config.use_mla and self.config.attn_config.is_sparse
        )

    def _get_fmha_group_tags(self) -> Optional[list[str]]:
        if self._uses_sparse_mla():
            return ["default", "indexer_kv"]
        return None

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> Any:
        if self._uses_sparse_mla():
            attention_inputs = get_attention_inputs_value(inputs)
            if not isinstance(attention_inputs, Mapping) and self.kv_cache is None:
                # Cacheless warmup shares one input and skips the indexer.
                fmha_impl = super().prepare_fmha_impl(
                    inputs, is_cuda_graph, cuda_graph_selection_mode
                )
                return {"default": fmha_impl, "indexer_kv": fmha_impl}
            raw_tags = (
                list(attention_inputs) if isinstance(attention_inputs, Mapping) else []
            )
            required_tags = {"default", "indexer_kv"}
            if len(raw_tags) != len(required_tags) or set(raw_tags) != required_tags:
                raise RuntimeError(
                    "sparse MLA requires exactly attention input tags "
                    f"{sorted(required_tags)}; available tags={raw_tags}"
                )
        return super().prepare_fmha_impl(
            inputs, is_cuda_graph, cuda_graph_selection_mode
        )

    def embedding(self, inputs: PyModelInputs) -> torch.Tensor:
        """Build token embeddings and inject features for an MM request.

        The model-level flag controls whether the injector is constructed;
        the request-level feature list controls whether this invocation uses
        the multimodal path. This keeps text-only requests on the original
        embedding kernel even when a VL model serves a mixed workload.
        """
        multimodal_inputs = getattr(inputs, "multimodal_inputs", None)
        multimodal_features = getattr(multimodal_inputs, "multimodal_features", None)
        injector = getattr(self, "multimodal_embedding_injector", None)
        if injector is None or not multimodal_features:
            return self.embed_tokens(inputs.input_ids)

        inputs_embeds = self.embed_tokens(
            inputs.input_ids,
            inputs.combo_position_ids,
            inputs.embedding_inputs.combo_tokens_type_ids,
            inputs.embedding_inputs.text_tokens_mask,
        )
        return injector(
            inputs_embeds,
            multimodal_features,
            multimodal_inputs.mm_features_locs,
        )

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        hidden_states = self.embedding(inputs)
        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(
                inputs
            )  # pyright: ignore[reportUnreachable]
        capture = self.capture_context(inputs.capture_hidden_states)
        residual = torch.zeros_like(hidden_states)
        is_sparse_mla = self._uses_sparse_mla()
        if is_sparse_mla:
            required_tags = {"default", "indexer_kv"}
            if not isinstance(fmha_impl, Mapping) or set(fmha_impl) != required_tags:
                available_tags = (
                    list(fmha_impl) if isinstance(fmha_impl, Mapping) else []
                )
                raise RuntimeError(
                    "sparse MLA requires exactly FMHA tags "
                    f"{sorted(required_tags)}; available tags={available_tags}"
                )
            sparse_fmha_impl = {
                group_tag: select_fmha_impl_for_group(fmha_impl, group_tag)
                for group_tag in ("default", "indexer_kv")
            }
        for i, decoder_layer in enumerate(self.layers[: self.layer_num]):
            if is_sparse_mla:
                layer_fmha_impl = sparse_fmha_impl
                layer_kv_cache = (
                    get_layer_caches_for_groups(
                        self.kv_cache, i, ("default", "indexer_kv")
                    )
                    if self.kv_cache is not None
                    else None
                )
            else:
                layer_fmha_impl = select_fmha_impl_for_layer(
                    fmha_impl, self.kv_cache, i
                )
                layer_kv_cache = (
                    self.kv_cache.get_layer_cache(i) if self.kv_cache else None
                )
            output = decoder_layer(
                hidden_states,
                residual,
                layer_fmha_impl,
                kv_cache=layer_kv_cache,
            )
            hidden_states = output.hidden_states
            residual = output.residual
            capture.capture_layer(i, hidden_states, residual)

        return capture.finalize(hidden_states, residual)


__all__ = [
    "GenericMoeLayer",
    "GenericMoeDecoderLayer",
    "GenericMoeModel",
]
