import copy
from collections import deque
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F

from rtp_llm.config.cuda_graph import GenerationPrefillCudaGraphUnsupportedBackend
from rtp_llm.config.mega_moe import MegaMoeExecutionPolicy, is_mega_moe_strategy
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.kernels.cuda.mtp_frontend import no_module_hooks
from rtp_llm.models_py.model_desc.block_map import (
    get_attention_inputs_value,
    get_layer_cache_for_group,
    get_layer_caches_for_groups,
)
from rtp_llm.models_py.model_desc.cp_mtp_hidden_handoff import CpMtpHiddenHandoff
from rtp_llm.models_py.model_desc.generic_moe import GenericMoeLayer, GenericMoeModel
from rtp_llm.models_py.model_desc.hidden_state_capture import CaptureContext
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import (
    AttnImplFactory,
    CausalAttention,
    DenseMLP,
    Embedding,
    FMHAImplBase,
    MlaAttention,
    MultimodalEmbeddingInjector,
    RMSResNorm,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.loop_swa_mla import (
    loop_swa_forward_scope,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.factory.fused_moe.factory import FusedMoeFactory
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    moe_decode_forward,
    synchronize_moe_forward_plan,
    synchronized_moe_chunk_plan,
)
from rtp_llm.models_py.modules.factory.linear.fixed_m_linear import fixed_m_linear
from rtp_llm.models_py.modules.hybrid.cmp_moe_streams import CmpMoeStreams
from rtp_llm.models_py.modules.hybrid.glm5_cmp import (
    Glm5Cmp,
    resolve_glm5_cmp_enabled,
    should_enable_glm5_cmp,
)
from rtp_llm.models_py.utils.fuse_config import fuse_kernels_enabled
from rtp_llm.ops import (
    HWKernelConfig,
    KvCacheDataType,
    MoeConfig,
    ParallelismConfig,
    RoleType,
)
from rtp_llm.ops.compute_ops import (
    LayerKVCache,
    PyAttentionInputs,
    PyModelInitResources,
    PyModelInputs,
    PyModelOutputs,
)
from rtp_llm.utils.dsa_indexing import dsa_layer_has_indexer, dsa_layer_skips_topk
from rtp_llm.utils.glm5_layer_repeat import GLM5_LOOP_SWA_TAG, build_execution_layers
from rtp_llm.utils.model_weight import W

try:
    from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
        CudaFp8GEMMLinear,
    )
    from rtp_llm.models_py.triton_kernels.common.fused_add_rmsnorm_fp8_quant import (
        fused_add_rmsnorm_fp8_quant,
        fused_add_rmsnorm_fp8_quant_with_bf16_output,
    )
except ImportError:
    CudaFp8GEMMLinear = None
    fused_add_rmsnorm_fp8_quant = None
    fused_add_rmsnorm_fp8_quant_with_bf16_output = None


class Glm54ResidualRMSNorm(RMSResNorm):
    """Normalize the rounded residual sum used by the GLM5.4 checkpoint."""

    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden_states.numel() == 0:
            return hidden_states, residual
        residual.add_(hidden_states)
        if (
            hidden_states.is_cuda
            and torch.version.cuda is not None
            and hidden_states.dim() == 2
        ):
            import flashinfer

            flashinfer.norm.rmsnorm(
                residual,
                self.weight.data,
                eps=self.variance_epsilon,
                out=hidden_states,
            )
        else:
            hidden_states.copy_(
                F.rms_norm(
                    residual,
                    (residual.shape[-1],),
                    self.weight.data,
                    self.variance_epsilon,
                )
            )
        return hidden_states, residual


class Glm5LoopDampGate(nn.Module):
    """Apply one learned, scalar-per-token residual update after a loop pass."""

    def __init__(self, norm: torch.Tensor, projection: torch.Tensor, eps: float):
        super().__init__()
        if norm.dim() != 1 or projection.shape != (1, norm.numel()):
            raise ValueError(
                "GLM5 loop gate requires norm [hidden] and projection [1, hidden]"
            )
        self.register_buffer("norm", norm.float(), persistent=False)
        self.register_buffer("projection", projection.float(), persistent=False)
        self.eps = eps

    def forward(self, previous: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        previous_fp32 = previous.float()
        normalized = F.rms_norm(
            previous_fp32, (self.norm.numel(),), self.norm, self.eps
        )
        beta = torch.sigmoid(F.linear(normalized, self.projection))
        updated = previous_fp32 + beta * (candidate.float() - previous_fp32)
        return updated.to(previous.dtype)


class Glm5CheckpointDampGate(nn.Module):
    """Calibrated damp gate without a learned normalization scale."""

    def __init__(self, projection: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        if projection.ndim != 2 or projection.size(0) != 1 or bias.shape != (1,):
            raise ValueError(
                "GLM5 checkpoint loop gate requires weight [1, hidden] and bias [1]"
            )
        self.register_buffer("projection", projection, persistent=False)
        self.register_buffer("bias", bias, persistent=False)

    def forward(self, previous: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        # The checkpoint uses activation-dtype intermediates and PyTorch's
        # default RMSNorm epsilon, independently of the decoder norm.
        normalized = F.rms_norm(previous, (previous.size(-1),))
        beta = torch.sigmoid(F.linear(normalized, self.projection, self.bias))
        return previous + beta * (candidate - previous)


class Glm5MoeLayer(GenericMoeLayer):
    """Common MoE execution with GLM5 gate sizing and graph/prepacked support."""

    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        moe_config: MoeConfig,
        max_generate_batch_size: int = 0,
        enable_cuda_graph: bool = False,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
        layer_idx: int = 0,
    ):
        self.layer_idx = layer_idx
        cp_prefill_enabled = (
            parallelism_config.role_type != RoleType.DECODE
            and parallelism_config.prefill_cp_config.is_enabled()
        )
        self.fuse_router_pad = fuse_kernels_enabled(hw_kernel_config) and (
            hw_kernel_config is None or hw_kernel_config.fused_router_pad
        )
        self.gate_chunk_rows = (
            8192 if config.model_type == "glm_5" and cp_prefill_enabled else 0
        )
        super().__init__(
            config,
            parallelism_config,
            weights,
            moe_config,
            max_generate_batch_size,
            enable_cuda_graph,
            hw_kernel_config,
        )

        self._glm54_cmp_moe = bool(
            getattr(config, "_glm_loop_checkpoint", False)
            and resolve_glm5_cmp_enabled(hw_kernel_config)
        )
        self._cmp_moe_streams = None
        if (
            (parallelism_config.role_type == RoleType.DECODE or self._glm54_cmp_moe)
            and parallelism_config.get_attn_tp_size() == 1
            and self.ffn_tp_size == 1
            and (hw_kernel_config is None or hw_kernel_config.glm5_cmp_moe_dual_stream)
            and moe_config.moe_strategy in ("mega_moe", "mega_moe_fp8", "gc_moe")
            and self.shared_expert is not None
            and self.shared_expert_gate is None
        ):
            self._cmp_moe_streams = CmpMoeStreams()

    def _create_fused_moe(
        self,
        weights: Dict[str, torch.Tensor],
        moe_config: MoeConfig,
        max_generate_batch_size: int,
        enable_cuda_graph: bool,
    ):
        if not is_mega_moe_strategy(moe_config.moe_strategy):
            return super()._create_fused_moe(
                weights, moe_config, max_generate_batch_size, enable_cuda_graph
            )
        adapter = MoEConfigAdapter(
            self.config,
            self.parallelism_config,
            moe_config,
            quant_config=self.config.quant_config,
            enable_cuda_graph=enable_cuda_graph,
            layer_id=self.layer_idx,
            max_generate_batch_size=max_generate_batch_size,
            mega_moe_policy=MegaMoeExecutionPolicy(
                activation_clamp=(
                    float(self.config.swiglu_limit)
                    if self.config.swiglu_limit > 0
                    else None
                ),
            ),
        )
        adapter.has_shared_expert_gate = weights.get(W.shared_expert_gate) is not None
        return FusedMoeFactory().create_fused_moe(adapter, weights)

    def _route(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            moe_decode_forward()
            and self.fuse_router_pad
            and hidden_states.is_cuda
            and torch.version.hip is None
            and self.correction_bias is not None
            and self.group_topk is not None
            and no_module_hooks(self.group_topk)
            and self.top_k == 8
            and self.config.moe_n_group == self.config.moe_topk_group == 1
        ):
            from rtp_llm.models_py.triton_kernels.moe.router_single_group import (
                try_single_group_router,
            )

            # Keep the source gate projection; fuse only sigmoid, bias and
            # expert selection with the existing CUDA-compatible router.
            logits = self._gate_logits(hidden_states)
            shape = (logits.size(0), self.top_k)
            weights = logits.new_empty(shape, dtype=torch.float32)
            ids = logits.new_empty(shape, dtype=self.fused_moe.topk_ids_dtype)
            if not try_single_group_router(
                logits,
                self.correction_bias,
                weights,
                ids,
                1,
                1,
                self.top_k,
                self.config.has_moe_norm,
                self.config.routed_scaling_factor,
            ):
                self.group_topk(
                    weights,
                    ids,
                    logits,
                    self.correction_bias,
                    1,
                    1,
                    self.top_k,
                    self.config.has_moe_norm,
                    self.config.routed_scaling_factor,
                )
            if self.fake_balance_expert is not None:
                self.fake_balance_expert(ids, weights)
            return ids, weights
        if (
            self.gate_chunk_rows
            and self.fuse_router_pad
            and hidden_states.is_cuda
            and torch.version.hip is None
            and not moe_decode_forward()
        ):
            from rtp_llm.models_py.modules.hybrid.glm5_router import try_route
            from rtp_llm.models_py.triton_kernels.moe.router_single_group import (
                try_single_group_router,
            )

            routing = try_route(self, hidden_states)
            if routing is not None:
                weights, ids = routing
            elif (
                self.correction_bias is not None
                and self.group_topk is not None
                and no_module_hooks(self.group_topk)
                and self.top_k == 8
                and self.config.moe_n_group == self.config.moe_topk_group == 1
            ):
                logits = fixed_m_linear(
                    self.gate, hidden_states, self.gate_chunk_rows, fuse_pad=True
                )
                shape = (logits.size(0), self.top_k)
                weights = logits.new_empty(shape, dtype=torch.float32)
                ids = logits.new_empty(shape, dtype=self.fused_moe.topk_ids_dtype)
                if not try_single_group_router(
                    logits,
                    self.correction_bias,
                    weights,
                    ids,
                    1,
                    1,
                    self.top_k,
                    self.config.has_moe_norm,
                    self.config.routed_scaling_factor,
                ):
                    self.group_topk(
                        weights,
                        ids,
                        logits.float(),
                        self.correction_bias,
                        1,
                        1,
                        self.top_k,
                        self.config.has_moe_norm,
                        self.config.routed_scaling_factor,
                    )
            else:
                return super()._route(hidden_states)
            if self.fake_balance_expert is not None:
                self.fake_balance_expert(ids, weights)
            return ids, weights
        return super()._route(hidden_states)

    def _gate_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            self.gate_chunk_rows > 0
            and hidden_states.shape[0] > 0
            and not moe_decode_forward()
        ):
            return fixed_m_linear(
                self.gate,
                hidden_states,
                self.gate_chunk_rows,
                fuse_pad=self.fuse_router_pad,
            ).float()
        return self.gate(hidden_states).float()

    def clone_for_cuda_graph(self, *, share_mega_buf: bool = False) -> "Glm5MoeLayer":
        clone = object.__new__(type(self))
        nn.Module.__init__(clone)
        clone.config = self.config
        clone.parallelism_config = self.parallelism_config
        clone.layer_idx = self.layer_idx
        clone.hidden_dim = self.hidden_dim
        clone._cmp_moe_streams = self._cmp_moe_streams
        clone._glm54_cmp_moe = getattr(self, "_glm54_cmp_moe", False)
        clone.ffn_dim = self.ffn_dim
        clone.num_experts = self.num_experts
        clone.top_k = self.top_k
        clone.fuse_router_pad = self.fuse_router_pad
        clone.gate_chunk_rows = self.gate_chunk_rows
        clone.gate = self.gate
        clone.select_topk = self.select_topk
        clone.fake_balance_expert = self.fake_balance_expert
        if self.fused_moe.supports_cuda_graph_clone:
            clone.fused_moe = self.fused_moe.clone_for_cuda_graph(
                share_mega_buf=share_mega_buf
            )
        elif share_mega_buf:
            raise RuntimeError(
                "MoE implementation does not support shared MegaMoE buffers"
            )
        else:
            clone.fused_moe = self.fused_moe
        clone.num_local_experts = self.num_local_experts
        clone.add_shared_expert = self.add_shared_expert
        clone.ffn_tp_size = self.ffn_tp_size
        clone.ep_size = self.ep_size
        clone.shared_expert = self.shared_expert
        clone.shared_expert_gate = self.shared_expert_gate
        clone.sigmoid_gate_scale_add = self.sigmoid_gate_scale_add
        clone.correction_bias = self.correction_bias
        clone.group_topk = self.group_topk
        clone.use_ep_shared_allreduce = self.use_ep_shared_allreduce
        clone.use_unified_tp_allreduce = self.use_unified_tp_allreduce
        return clone

    def forward(
        self,
        hidden_states: torch.Tensor,
        x_fp8: Optional[torch.Tensor] = None,
        x_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # GLM5.4 retains its residual and MLA operators. Its independent
        # routed/shared experts can still use the GLM5 CMP fork/join.
        if (
            getattr(self, "_glm54_cmp_moe", False)
            and self._cmp_moe_streams is not None
            and moe_decode_forward()
            and not torch.is_grad_enabled()
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and 0 < hidden_states.size(0) <= 128
            and not self.use_ep_shared_allreduce
            and not self.use_unified_tp_allreduce
            and all(no_module_hooks(module) for module in self.modules())
        ):
            kwargs = {}
            if x_fp8 is not None and x_scale is not None:
                kwargs.update(x_fp8=x_fp8, x_scale=x_scale)
            routed, shared = self._cmp_moe_streams.run(
                lambda: self._forward_routed(hidden_states),
                lambda: self.shared_expert(hidden_states, **kwargs),
                (hidden_states, x_fp8, x_scale),
            )
            return routed + shared
        return super().forward(hidden_states, x_fp8=x_fp8, x_scale=x_scale)

    def forward_prepacked(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Consume router/quant resources already prepared by GLM5 CMP."""
        if self.fake_balance_expert is not None:
            self.fake_balance_expert(topk_ids, topk_weights)
        if (
            self._cmp_moe_streams is not None
            and not torch.is_grad_enabled()
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and 0 < hidden_states.size(0) <= 128
            and no_module_hooks(self)
            and no_module_hooks(self.fused_moe)
            and all(no_module_hooks(module) for module in self.shared_expert.modules())
        ):
            routed, shared = self._cmp_moe_streams.run(
                lambda: self.fused_moe.forward_prepacked(hidden_states),
                lambda: self.shared_expert(hidden_states),
                (hidden_states, topk_ids, topk_weights),
            )
            return routed + shared
        return self._add_shared_expert(
            hidden_states, self.fused_moe.forward_prepacked(hidden_states)
        )


@dataclass(slots=True)
class DecodeLayerOutput:
    hidden_states: torch.Tensor
    residual: torch.Tensor
    topk_indices: Optional[torch.Tensor] = None


class Glm5MoeDecoderLayer(nn.Module):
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
        self._drain_kv_prefetch_before_moe = (
            layer_idx in config.moe_layer_index
            and is_mega_moe_strategy(moe_config.moe_strategy)
        )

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
                has_indexer=dsa_layer_has_indexer(config, layer_idx),
                reuse_topk_indices=dsa_layer_skips_topk(config, layer_idx),
                stable_topk=True,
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
        elif is_mega_moe_strategy(moe_config.moe_strategy):
            self.mlp = Glm5MoeLayer(
                config,
                parallelism_config,
                weights,
                moe_config,
                max_generate_batch_size,
                enable_cuda_graph=enable_cuda_graph,
                hw_kernel_config=hw_kernel_config,
                layer_idx=layer_idx,
            )
        else:
            # Retain main's auto dispatch, fused shared-expert ownership and
            # unified TP all-reduce for strategies outside the GLM wrappers.
            self.mlp = GenericMoeLayer(
                config,
                parallelism_config,
                weights,
                moe_config,
                max_generate_batch_size,
                enable_cuda_graph=enable_cuda_graph,
                hw_kernel_config=hw_kernel_config,
            )

        residual_norm = (
            Glm54ResidualRMSNorm
            if getattr(config, "_glm_loop_checkpoint", False)
            else RMSResNorm
        )
        self.input_layernorm = residual_norm(
            weights[W.pre_ln_gamma], eps=config.layernorm_eps
        )
        self.post_attention_layernorm = residual_norm(
            weights[W.post_ln_gamma], eps=config.layernorm_eps
        )
        self.cmp = (
            Glm5Cmp(
                layer_idx=layer_idx,
                config=config,
                parallelism_config=parallelism_config,
                self_attn=self.self_attn,
                input_layernorm=self.input_layernorm,
                mlp=self.mlp,
                post_attention_layernorm=self.post_attention_layernorm,
            )
            if resolve_glm5_cmp_enabled(hw_kernel_config)
            else None
        )

        # Fuse input_layernorm + fp8_quant → pass fp8 directly to first linear,
        # AND emit a bf16 normed output so downstream consumers (e.g. Indexer)
        # still see the normed feature vector. Single-output variant cannot be
        # used here because Indexer reads hidden_states directly.

        _fuse_on = fuse_kernels_enabled(hw_kernel_config)
        self._fuse_input_norm_quant = False
        self._fuse_input_scale_ue8m0 = False
        if _fuse_on and (
            fused_add_rmsnorm_fp8_quant_with_bf16_output is not None
            and CudaFp8GEMMLinear is not None
        ):
            if isinstance(self.self_attn, CausalAttention):
                _qkv = getattr(self.self_attn, "qkv_proj", None)
                if isinstance(_qkv, CudaFp8GEMMLinear):
                    self._fuse_input_norm_quant = True
                    self._fuse_input_scale_ue8m0 = _qkv.scale_ue8m0
            elif isinstance(self.self_attn, MlaAttention):
                _proj = getattr(self.self_attn, "fused_qkv_a_proj", None) or getattr(
                    self.self_attn, "fused_qkv_proj", None
                )
                if isinstance(_proj, CudaFp8GEMMLinear):
                    self._fuse_input_norm_quant = True
                    self._fuse_input_scale_ue8m0 = _proj.scale_ue8m0

        # Fuse post_attention_layernorm + fp8_quant for DenseMLP
        self._fuse_post_norm_quant = (
            _fuse_on
            and fused_add_rmsnorm_fp8_quant is not None
            and isinstance(self.mlp, DenseMLP)
            and self.mlp.accepts_fp8_input
        )

        # Fuse post_attention_layernorm + dual output (bf16+fp8) for MoE
        self._fuse_post_norm_quant_moe = (
            _fuse_on
            and fused_add_rmsnorm_fp8_quant_with_bf16_output is not None
            and isinstance(self.mlp, Glm5MoeLayer)
            and self.mlp.shared_expert is not None
            and self.mlp.shared_expert.accepts_fp8_input
        )
        # UE8M0 packs four 128-column scales per int32. Preserve the ordinary
        # normalization/quantization path for hidden sizes outside that tile.
        hidden_size = int(config.hidden_size)
        self._fuse_input_norm_quant &= (
            hidden_size % (512 if self._fuse_input_scale_ue8m0 else 128) == 0
        )
        if self._fuse_post_norm_quant:
            self._fuse_post_norm_quant = (
                hidden_size % (512 if self.mlp.up_proj.scale_ue8m0 else 128) == 0
            )
        if self._fuse_post_norm_quant_moe:
            self._fuse_post_norm_quant_moe = (
                hidden_size
                % (512 if self.mlp.shared_expert.up_proj.scale_ue8m0 else 128)
                == 0
            )

    def clone_for_cuda_graph(
        self, *, draft_prefill: bool = False, share_mega_buf: bool = False
    ) -> "Glm5MoeDecoderLayer":
        clone = object.__new__(type(self))
        nn.Module.__init__(clone)
        clone.layer_idx = self.layer_idx
        clone._drain_kv_prefetch_before_moe = self._drain_kv_prefetch_before_moe
        clone.self_attn = self.self_attn
        if share_mega_buf:
            if not isinstance(self.mlp, Glm5MoeLayer):
                raise RuntimeError("Shared MegaMoE buffers require a MoE layer")
            clone.mlp = self.mlp.clone_for_cuda_graph(share_mega_buf=True)
        elif hasattr(self.mlp, "clone_for_cuda_graph"):
            clone.mlp = self.mlp.clone_for_cuda_graph()
        else:
            clone.mlp = self.mlp
        clone.input_layernorm = self.input_layernorm
        clone.post_attention_layernorm = self.post_attention_layernorm
        clone._fuse_input_norm_quant = self._fuse_input_norm_quant
        clone._fuse_input_scale_ue8m0 = self._fuse_input_scale_ue8m0
        clone._fuse_post_norm_quant = self._fuse_post_norm_quant
        clone._fuse_post_norm_quant_moe = self._fuse_post_norm_quant_moe
        clone.cmp = (
            None
            if self.cmp is None
            else self.cmp.clone_for_cuda_graph(
                mlp=clone.mlp,
                draft_prefill=draft_prefill,
            )
        )
        return clone

    def clone_for_layer_repeat(self, layer_idx: int) -> "Glm5MoeDecoderLayer":
        """Share initialized weights and write only the second-pass window."""

        def shallow_module(module):
            clone = copy.copy(module)
            # nn.Module's shallow copy otherwise shares its child registry;
            # replacing self_attn would also overwrite the source layer.
            clone._modules = module._modules.copy()
            clone._parameters = module._parameters.copy()
            clone._buffers = module._buffers.copy()
            return clone

        clone = shallow_module(self)
        clone.layer_idx = layer_idx
        clone.self_attn = shallow_module(self.self_attn)
        clone.self_attn.layer_idx = layer_idx
        clone.self_attn.indexer = None
        clone.self_attn.has_indexer = False
        clone.cmp = (
            self.cmp.clone_for_layer_repeat(layer_idx, clone.self_attn)
            if self.cmp is not None else None
        )
        return clone

    def _wait_kv_prefetch_before_moe(self, fmha_impl) -> None:
        if not getattr(self, "_drain_kv_prefetch_before_moe", False):
            return
        default = fmha_impl["default"] if isinstance(fmha_impl, Mapping) else fmha_impl
        wait_cp_overlap = getattr(default, "wait_kv_overlap_before_moe", None)
        if wait_cp_overlap is not None:
            wait_cp_overlap()
        entry = getattr(default, "pinned_mla_groups", {}).get(self.layer_idx)
        if entry is not None:
            working, _ = entry
            working.wait_prefetch_complete()

    def _fwd_mlp_or_moe(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run residual add, RMSNorm, then the dense MLP or MoE."""
        # Dense MLP: fuse add + RMSNorm + FP8 quant; up_proj consumes FP8 directly.
        if self._fuse_post_norm_quant and hidden_states.dim() == 2:
            fp8_hs, scale = fused_add_rmsnorm_fp8_quant(
                hidden_states,
                residual,
                self.post_attention_layernorm.weight.data,
                self.post_attention_layernorm.variance_epsilon,
                group_size=128,
                scale_ue8m0=self.mlp.up_proj.scale_ue8m0,
                round_residual=isinstance(
                    self.post_attention_layernorm, Glm54ResidualRMSNorm
                ),
            )
            hidden_states = self.mlp(hidden_states, x_fp8=fp8_hs, x_scale=scale)
        # MoE: keep BF16 for routing/routed experts and FP8 for the shared expert.
        elif self._fuse_post_norm_quant_moe and hidden_states.dim() == 2:
            bf16_hs, fp8_hs, scale = fused_add_rmsnorm_fp8_quant_with_bf16_output(
                hidden_states,
                residual,
                self.post_attention_layernorm.weight.data,
                self.post_attention_layernorm.variance_epsilon,
                group_size=128,
                scale_ue8m0=self.mlp.shared_expert.up_proj.scale_ue8m0,
                round_residual=isinstance(
                    self.post_attention_layernorm, Glm54ResidualRMSNorm
                ),
            )
            hidden_states = self.mlp(bf16_hs, x_fp8=fp8_hs, x_scale=scale)
        # Fallback: use the standard norm path and let MLP/MoE prepare its inputs.
        else:
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )
            hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

    def _forward_cmp(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache],
        prev_topk_indices: Optional[torch.Tensor],
        force_reuse_topk_indices: bool = False,
        loop_pass1_cache: Optional[LayerKVCache] = None,
        loop_swa_inputs: Optional[PyAttentionInputs] = None,
    ) -> DecodeLayerOutput:
        """Run the GLM5 CMP attention and MoE preparation path."""
        cmp = self.cmp
        if cmp is None:
            raise RuntimeError("GLM5 CMP execution was not initialized")
        default_fmha = (
            fmha_impl["default"] if isinstance(fmha_impl, Mapping) else fmha_impl
        )
        default_cache = (
            kv_cache["default"] if isinstance(kv_cache, Mapping) else kv_cache
        )
        # Prepare MLA inputs with internal streams and PDL. MTP reuse layers
        # consume the TopK indices produced by the seed model.
        if loop_pass1_cache is not None or loop_swa_inputs is not None:
            if loop_pass1_cache is None or loop_swa_inputs is None or not force_reuse_topk_indices:
                raise RuntimeError("loop CMP requires both banks and reused Pass1 TopK")
        prologue = cmp.mla_prologue(
            hidden_states,
            residual,
            default_fmha,
            default_cache,
            prev_topk_indices,
            reuse_topk_indices=force_reuse_topk_indices,
            loop_swa_inputs=loop_swa_inputs,
            indexer_fmha_impl=fmha_impl["indexer_kv"],
            indexer_kv_cache=(
                kv_cache.get("indexer_kv") if kv_cache is not None else None
            ),
        )

        if loop_pass1_cache is not None:
            output_residual, mla_query, topk_indices, (extra_cache, plan) = prologue
            implementation = cmp._attention_impl(default_fmha)
            mla_output = implementation._attend_prepared_loop_banks(
                mla_query, loop_pass1_cache, topk_indices, extra_cache, plan
            )
        else:
            output_residual, mla_query, topk_indices = prologue
            mla_output = cmp.sparse_mla(
                mla_query, topk_indices, default_fmha, default_cache
            )

        # Dense or unsupported MoE prepacking returns four None values and
        # falls back to the regular MLP/MoE path below.
        moe_activation, moe_scale, routed_indices, routed_weights = (
            cmp.moe_prepacked_input_views(int(mla_output.size(0)))
        )
        # Project attention output and prepare routed MoE input only when its
        # stable buffers match RTP-kernel's FP8/group-32 input ABI.
        mla_post = cmp.mla_post_moe_pre(
            mla_output,
            output_residual,
            default_fmha,
            moe_activation=moe_activation,
            moe_scale=moe_scale,
            routed_indices=routed_indices,
            routed_weights=routed_weights,
        )
        self._wait_kv_prefetch_before_moe(default_fmha)
        if moe_activation is not None:
            moe_hidden_states, output_residual, routed_indices, routed_weights = (
                mla_post
            )
            hidden_states = self.mlp.forward_prepacked(
                moe_hidden_states,
                routed_indices,
                routed_weights,
            )
        else:
            # Dense layers and unsupported MoE strategies use RTP's MLP path.
            hidden_states, output_residual = mla_post
            hidden_states, output_residual = self._fwd_mlp_or_moe(
                hidden_states, output_residual
            )

        return DecodeLayerOutput(hidden_states, output_residual, topk_indices)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache] = None,
        prev_topk_indices: Optional[torch.Tensor] = None,
        enable_cmp: bool = False,
        force_reuse_topk_indices: bool = False,
        loop_pass1_cache: Optional[LayerKVCache] = None,
        loop_swa_inputs: Optional[PyAttentionInputs] = None,
    ) -> DecodeLayerOutput:
        if enable_cmp:
            return self._forward_cmp(
                hidden_states,
                residual,
                fmha_impl,
                kv_cache,
                prev_topk_indices,
                force_reuse_topk_indices=force_reuse_topk_indices,
                loop_pass1_cache=loop_pass1_cache,
                loop_swa_inputs=loop_swa_inputs,
            )

        quantized_input = {}
        if self._fuse_input_norm_quant and hidden_states.dim() == 2:
            hidden_states, fp8_hs, scale = fused_add_rmsnorm_fp8_quant_with_bf16_output(
                hidden_states,
                residual,
                self.input_layernorm.weight.data,
                self.input_layernorm.variance_epsilon,
                group_size=128,
                scale_ue8m0=self._fuse_input_scale_ue8m0,
                round_residual=isinstance(self.input_layernorm, Glm54ResidualRMSNorm),
            )
            quantized_input = {"x_fp8": fp8_hs, "x_scale": scale}
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        topk_indices = None
        if isinstance(self.self_attn, MlaAttention):
            if loop_pass1_cache is not None:
                quantized_input.update(
                    loop_pass1_cache=loop_pass1_cache,
                    loop_swa_inputs=loop_swa_inputs,
                )
            hidden_states, topk_indices = self.self_attn(
                hidden_states=hidden_states,
                fmha_impl=fmha_impl,
                kv_cache=kv_cache,
                prev_topk_indices=prev_topk_indices,
                force_reuse_topk_indices=force_reuse_topk_indices,
                return_topk=True,
                **quantized_input,
            )
        else:
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                fmha_impl=fmha_impl,
                kv_cache=kv_cache,
                **quantized_input,
            )

        self._wait_kv_prefetch_before_moe(fmha_impl)
        hidden_states, residual = self._fwd_mlp_or_moe(hidden_states, residual)

        return DecodeLayerOutput(hidden_states, residual, topk_indices)


class Glm5ModelBase(CpMtpHiddenHandoff, GenericMoeModel):
    """Share main's FMHA contract while constructing GLM decoder layers."""

    def cuda_graph_uses_glm5_buckets(self) -> bool:
        return self.config.model_type in ("glm_5", "glm_5_mtp")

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
        # GenericMoeModel's constructor builds different decoder layers.
        GptModelBase.__init__(
            self,
            model_config,
            parallelism_config,
            weights,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        self._configure_glm_loop_graph_positions()
        self.moe_config = moe_config
        self.max_generate_batch_size = max_generate_batch_size
        self.embed_tokens = Embedding(
            model_config, parallelism_config, weights.get_global_weight(W.embedding)
        )

    def _configure_glm_loop_graph_positions(self):
        # Base RoPE still produces the frequency table. Explicit three-axis
        # positions are transported separately, including capture/replay.
        # Install the C++ hook only for formal Loop checkpoints so legacy GLM
        # keeps its existing graph contract (no explicit position transport).
        if getattr(self.config, "_glm_loop_checkpoint", False):
            self.cuda_graph_position_id_len_factor = self._glm_loop_graph_factor

    def _glm_loop_graph_factor(self):
        return 3

    def _initialize_decoder_layers(self) -> None:
        self.layers = nn.ModuleList(
            build_execution_layers(
                self.config,
                lambda idx: Glm5MoeDecoderLayer(
                    self.config,
                    self.parallelism_config,
                    self.weight.weights[idx],
                    self.weight.global_weights,
                    idx,
                    self.moe_config,
                    self.max_generate_batch_size,
                    enable_cuda_graph=(
                        self.py_hw_kernel_config.enable_cuda_graph
                        if self.py_hw_kernel_config is not None
                        else False
                    ),
                    hw_kernel_config=self.py_hw_kernel_config,
                ),
                lambda source, idx: source.clone_for_layer_repeat(idx),
            )
        )
        # Layers execute sequentially and each projection fork joins before
        # returning. Reuse one model-owned side stream so graph allocations
        # can be recycled across layers instead of belonging to many streams.
        projection_streams = None
        moe_streams = None
        for layer in self.layers:
            if getattr(getattr(layer, "mlp", None), "_glm54_cmp_moe", False):
                streams = getattr(layer.mlp, "_cmp_moe_streams", None)
                if streams is not None:
                    if moe_streams is None:
                        moe_streams = streams
                    layer.mlp._cmp_moe_streams = moe_streams
            attention = layer.self_attn
            streams = getattr(attention, "_glm54_projection_streams", None)
            if streams is not None:
                if projection_streams is None:
                    projection_streams = streams
                attention._glm54_projection_streams = projection_streams
        if getattr(self.config, "_glm5_loop_allow_eager_decode_chunking", False):
            capacities = []
            for layer in self.layers:
                fused_moe = getattr(layer.mlp, "fused_moe", None)
                executor = getattr(fused_moe, "fused_experts", None)
                if getattr(executor, "_allow_eager_decode_chunking", False):
                    capacities.append(executor._mega_buf.num_max_tokens_per_rank)
            self._eager_decode_moe_capacity = min(capacities, default=None)

    def initialize(self, init_resource) -> bool:
        initialized = super().initialize(init_resource)
        cache = self.kv_cache
        layer = (
            cache.get_layer_cache(0, "default")
            if cache is not None and getattr(cache, "layer_count", 0)
            else None
        )
        if (
            getattr(layer, "kv_host_base", None) is None
            or layer.kv_host_base.numel() == 0
        ):
            self._pinned_mla_state = None
            return initialized

        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.pinned_mla_cache import (
            make_working_sets,
        )

        self._pinned_mla_state = make_working_sets(
            self.kv_cache, self.config, getattr(self, "_pinned_mla_state", None)
        )
        return initialized

    def prepare_fmha_impl(
        self, inputs, is_cuda_graph: bool = False, cuda_graph_selection_mode=None
    ):
        state = getattr(self, "_pinned_mla_state", None)
        config = getattr(self, "config", None)
        loop_draft = getattr(config, "_glm_loop_checkpoint", False) and getattr(
            config, "is_mtp", False
        )
        if state is None:
            if loop_draft:
                attention = get_attention_inputs_value(inputs)
                # The graph runner shares the target's tagged input map with
                # MTP. Draft owns only default/indexer caches, not loop SWA.
                # Accept that one known target-only tag without mutating the
                # shared inputs; unknown or missing tags still fail below.
                draft_tags = {"default", "indexer_kv"}
                if isinstance(attention, Mapping) and set(attention) in (
                    draft_tags,
                    draft_tags | {"loop_swa_kv"},
                ):
                    return self._create_tagged_fmha(
                        attention,
                        force_sparse_prefill=True,
                        is_cuda_graph=is_cuda_graph,
                        cuda_graph_selection_mode=cuda_graph_selection_mode,
                    )
                # Let the base handle cacheless warmup and validate tags.
            return super().prepare_fmha_impl(
                inputs, is_cuda_graph, cuda_graph_selection_mode
            )
        attention = get_attention_inputs_value(inputs)
        default_inputs = attention["default"]
        force_sparse_prefill = (
            getattr(self, "_loop_gates", None) is not None or loop_draft
        )
        if (
            default_inputs.is_prefill
            and not default_inputs.is_target_verify
            and not default_inputs.is_draft_extend
        ):
            if is_cuda_graph:
                raise GenerationPrefillCudaGraphUnsupportedBackend(
                    "tiered MLA decode requires eager execution for context"
                )
            from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.pinned_mla_cache import (
                PinnedMlaContextCache,
            )

            staging = PinnedMlaContextCache.from_attention(
                default_inputs, state[1][0][0]
            )
            if staging is None:
                if force_sparse_prefill:
                    return self._create_tagged_fmha(
                        attention, force_sparse_prefill=True
                    )
                return super().prepare_fmha_impl(inputs)
            fmha = self._create_tagged_fmha(
                {"default": staging.inputs, "indexer_kv": attention["indexer_kv"]},
                force_sparse_prefill=force_sparse_prefill,
            )
            default = fmha["default"]
            staging.writer = default.write_cache_store_impl
            default.write_cache_store_impl = None
            default.pinned_mla_context = staging
            return fmha

        if force_sparse_prefill:
            fmha = self._create_tagged_fmha(
                attention,
                force_sparse_prefill=True,
                is_cuda_graph=is_cuda_graph,
                cuda_graph_selection_mode=cuda_graph_selection_mode,
            )
        else:
            fmha = super().prepare_fmha_impl(
                inputs, is_cuda_graph, cuda_graph_selection_mode
            )
        default = fmha["default"] if isinstance(fmha, Mapping) else fmha
        if not hasattr(default, "prefetch_kv"):
            raise RuntimeError("tiered MLA decode requires the sparse MLA backend")
        default.pinned_mla_groups = state[1]
        return fmha

    def _create_tagged_fmha(
        self,
        attention_inputs,
        *,
        force_sparse_prefill=False,
        is_cuda_graph=False,
        cuda_graph_selection_mode=None,
    ):
        return {
            tag: AttnImplFactory.get_fmha_impl(
                model_config=self.config,
                parallelism_config=self.parallelism_config,
                weight=self.weight,
                attn_inputs=attention_inputs[tag],
                fmha_config=self.fmha_config,
                hw_kernel_config=self.py_hw_kernel_config,
                is_cuda_graph=is_cuda_graph,
                cuda_graph_selection_mode=cuda_graph_selection_mode,
                force_sparse_prefill=force_sparse_prefill
                and attention_inputs[tag].is_prefill,
            )
            for tag in ("default", "indexer_kv")
        }

    def needs_ep_chunk_plan_for_decode(self) -> bool:
        return getattr(self, "_eager_decode_moe_capacity", None) is not None

    def prepare_moe_forward(self, tokens: int, is_prefill: bool) -> bool:
        """Resolve the EP-wide phase and capacity before graph selection."""
        self._moe_forward_plan = None
        if (
            not is_mega_moe_strategy(self.moe_config.moe_strategy)
            and self.moe_config.moe_strategy != "glm54_source_fp32_moe"
        ):
            return True
        backend = torch.distributed.get_backend()
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if backend == "nccl"
            else torch.device("cpu")
        )
        self._moe_forward_plan = synchronize_moe_forward_plan(
            tokens, is_prefill, device
        )
        max_tokens, any_prefill = self._moe_forward_plan
        capacity = getattr(self, "_eager_decode_moe_capacity", None)
        # A peer that splits a wide eager decode must not overlap a replay
        # issuing only one collective invocation per layer on another rank.
        return not any_prefill and (capacity is None or max_tokens <= capacity)

    def _forward_decoder_layers(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: Any,
        prev_topk_indices: Optional[torch.Tensor] = None,
        *,
        force_reuse_topk_indices: bool = False,
        capture: Optional[CaptureContext] = None,
        residual: Optional[torch.Tensor] = None,
        layer_progress=None,
        loop_swa_inputs: Optional[PyAttentionInputs] = None,
    ) -> DecodeLayerOutput:
        default_fmha = (
            fmha_impl["default"] if isinstance(fmha_impl, Mapping) else fmha_impl
        )
        attention_inputs = getattr(default_fmha, "attn_inputs", None)
        is_decode = attention_inputs is not None and (
            not attention_inputs.is_prefill
            or bool(getattr(attention_inputs, "is_target_verify", False))
            or bool(getattr(attention_inputs, "is_draft_extend", False))
        )
        forward_plan = getattr(self, "_moe_forward_plan", None)
        self._moe_forward_plan = None
        allow_eager_decode_chunking = self.needs_ep_chunk_plan_for_decode()
        synchronized_tokens = forward_plan[0] if forward_plan is not None else None
        if (
            forward_plan is not None
            and forward_plan[1]
            and self.moe_config.moe_strategy == "glm54_source_fp32_moe"
            and self.parallelism_config.prefill_cp_config.is_enabled()
        ):
            # Plan uses rows before ZigZag slicing; resync actual CP-local rows.
            synchronized_tokens = None
        if allow_eager_decode_chunking:
            # With CP, the engine's mixed-phase plan counts rows before
            # ZigZag padding. Plan on actual rank-local hidden rows instead.
            if (
                forward_plan is not None
                and forward_plan[1]
                and self.parallelism_config.prefill_cp_config.is_enabled()
            ):
                synchronized_tokens = None
        elif forward_plan is not None:
            # Decode attention stays decode; only the MoE invocation count
            # follows the EP-wide plan when a peer is processing prefill.
            is_decode = not forward_plan[1]
        loop_gates = getattr(self, "_loop_gates", None)
        loop_topk = deque()
        loop_input = None
        coda_reuses_topk = False
        if loop_gates is not None:
            if loop_swa_inputs is None or self.kv_cache is None:
                raise RuntimeError(
                    "GLM5 loop requires global and sliding-window KV caches"
                )
            loop_start, pass2_start = self.config._glm5_loop_layer_range
            loop_depth = pass2_start - loop_start
            pass2_end = pass2_start + loop_depth
            coda_reuses_topk = (
                pass2_end < self.layer_num
                and not self.layers[pass2_end].self_attn.has_indexer
            )
        layered_cache = getattr(self, "_layered_prefill_cache", None)
        staging = (
            layered_cache.forward(default_fmha) if layered_cache else nullcontext()
        )
        swa_scope = (
            loop_swa_forward_scope(default_fmha)
            if loop_gates is not None
            else nullcontext()
        )
        with staging, swa_scope, synchronized_moe_chunk_plan(
            self.layers[: self.layer_num],
            hidden_states.size(0),
            hidden_states.device,
            is_decode_forward=is_decode,
            synchronized_tokens=synchronized_tokens,
            allow_eager_decode_chunking=allow_eager_decode_chunking,
        ):
            # CMP bypasses the standard MLA staging and writeback context.
            pinned_context = getattr(default_fmha, "pinned_mla_context", None)
            cmp_available = layered_cache is None and pinned_context is None
            enable_cmp = cmp_available and should_enable_glm5_cmp(
                self.layers,
                pass2_start if loop_gates is not None else self.layer_num,
                hidden_states,
                default_fmha,
                self.kv_cache,
                force_reuse_topk_indices=force_reuse_topk_indices,
            )
            if (
                residual is None
                or residual.shape != hidden_states.shape
                or residual.dtype != hidden_states.dtype
                or residual.device != hidden_states.device
            ):
                residual = torch.zeros_like(hidden_states)
            if layer_progress is not None:
                layer_progress(-1)
            for idx, layer in enumerate(self.layers[: self.layer_num]):
                layer_topk = prev_topk_indices
                layer_reuses_topk = force_reuse_topk_indices
                loop_attention = {}
                in_pass2 = loop_gates is not None and pass2_start <= idx < pass2_end
                if in_pass2 and idx == pass2_start:
                    enable_cmp = cmp_available and should_enable_glm5_cmp(
                        self.layers, pass2_end, hidden_states, default_fmha,
                        self.kv_cache, force_reuse_topk_indices=True,
                        first_layer_idx=idx, cache_tag=GLM5_LOOP_SWA_TAG,
                    )
                if loop_gates is not None and idx == pass2_end:
                    # Coda evaluates CMP separately from the loop region.
                    enable_cmp = cmp_available and should_enable_glm5_cmp(
                        self.layers,
                        self.layer_num,
                        hidden_states,
                        default_fmha,
                        self.kv_cache,
                        force_reuse_topk_indices=force_reuse_topk_indices,
                        first_layer_idx=idx,
                    )
                if loop_gates is not None and idx in (loop_start, pass2_start):
                    loop_input = hidden_states + residual

                caches = None
                if in_pass2:
                    pass1_layer = idx - loop_depth
                    layer_topk = loop_topk.popleft()
                    layer_reuses_topk = True
                    pass1_cache = get_layer_cache_for_group(
                        self.kv_cache, pass1_layer, "default"
                    )
                    if pinned_context is not None:
                        # The primary table already maps into this staging slab.
                        # Load the historical bank without writing it back.
                        pass1_cache = pinned_context.read(pass1_cache)
                    loop_attention = {
                        "loop_pass1_cache": pass1_cache,
                        "loop_swa_inputs": loop_swa_inputs,
                    }
                    # The existing MLA writer reads the primary entry. It is
                    # redirected to the independent second-pass window here.
                    caches = {
                        "default": get_layer_cache_for_group(
                            self.kv_cache, idx, GLM5_LOOP_SWA_TAG
                        )
                    }
                elif self.kv_cache is not None:
                    tags = (
                        ("default", "indexer_kv")
                        if isinstance(layer.self_attn, MlaAttention)
                        and layer.self_attn.has_indexer
                        else ("default",)
                    )
                    caches = get_layer_caches_for_groups(self.kv_cache, idx, tags)
                context = (
                    pinned_context.attention(
                        caches["default"], self._pinned_mla_state[1][idx]
                    )
                    if pinned_context is not None and not in_pass2
                    else nullcontext(None)
                )
                with context as staged_cache:
                    if staged_cache is not None:
                        caches["default"] = staged_cache
                    result = layer(
                        hidden_states,
                        residual,
                        fmha_impl,
                        kv_cache=caches,
                        prev_topk_indices=layer_topk,
                        enable_cmp=enable_cmp,
                        force_reuse_topk_indices=layer_reuses_topk,
                        **loop_attention,
                    )
                hidden_states, residual = result.hidden_states, result.residual
                # Each Pass 2 layer consumes its own saved selection. If the
                # Coda starts with a shared indexer, its predecessor is the
                # physical layer paired with the last Pass 2 layer.
                if in_pass2:
                    prev_topk_indices = (
                        layer_topk
                        if coda_reuses_topk and idx + 1 == pass2_end
                        else None
                    )
                else:
                    prev_topk_indices = result.topk_indices
                del layer_topk, result
                if loop_gates is not None and loop_start <= idx < pass2_start:
                    if prev_topk_indices is None:
                        raise RuntimeError(
                            "GLM5 loop pass 1 did not produce top-k indices"
                        )
                    if layer.self_attn.has_indexer or not loop_topk:
                        # Copy the new selection or the prelude's selection
                        # inherited by the first layer of this pass.
                        loop_topk.append(prev_topk_indices.clone())
                    else:
                        loop_topk.append(loop_topk[-1])
                if loop_gates is not None and idx + 1 in (pass2_start, pass2_end):
                    step = 0 if idx + 1 == pass2_start else 1
                    hidden_states = loop_gates[step](
                        loop_input, hidden_states + residual
                    )
                    residual = torch.zeros_like(hidden_states)
                    loop_input = None
                if layer_progress is not None:
                    layer_progress(idx)
                if capture is not None:
                    capture.capture_layer(idx, hidden_states, residual)
            return DecodeLayerOutput(hidden_states, residual, prev_topk_indices)


class Glm5MoeModel(Glm5ModelBase):
    """GLM5 model with shared DSA selection and optional CMP execution."""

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
        if (
            getattr(model_config, "_glm5_layer_source_ids", None)
            and model_config.attn_config.kv_cache_dtype != KvCacheDataType.FP8
        ):
            raise ValueError(
                "GLM5.4 Loop attention requires FP8 KV cache (--fp8_kv_cache 1)"
            )
        super().__init__(
            model_config,
            parallelism_config,
            weights,
            moe_config,
            max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        self._initialize_decoder_layers()
        self._loop_gates = None
        if getattr(model_config, "_glm5_layer_source_ids", None):
            loop_projection = weights.get_global_weight(W.glm5_loop_gate_weight)
            hidden_size = model_config.hidden_size
            if loop_projection.shape != (2, 1, hidden_size):
                raise ValueError(
                    "GLM5 loop requires two checkpoint damp gate projections"
                )
            if getattr(model_config, "_glm_loop_checkpoint", False):
                loop_bias = weights.get_global_weight(W.glm5_loop_gate_bias)
                if loop_bias.shape != (2, 1):
                    raise ValueError(
                        "GLM5 loop requires two checkpoint damp gate biases"
                    )
                gate_dtype = model_config.compute_dtype
                self._loop_gates = nn.ModuleList(
                    Glm5CheckpointDampGate(proj, bias)
                    for proj, bias in zip(
                        loop_projection.to(gate_dtype), loop_bias.to(gate_dtype)
                    )
                )
            else:
                loop_norm = weights.get_global_weight(W.glm5_loop_gate_norm)
                if loop_norm.shape != (2, hidden_size):
                    raise ValueError("GLM5 loop requires two damp gate norm weights")
                self._loop_gates = nn.ModuleList(
                    Glm5LoopDampGate(norm, proj, model_config.layernorm_eps)
                    for norm, proj in zip(loop_norm, loop_projection)
                )
        residual_norm = (
            Glm54ResidualRMSNorm
            if getattr(model_config, "_glm_loop_checkpoint", False)
            else RMSResNorm
        )
        self.norm = residual_norm(
            weights.get_global_weight(W.final_ln_gamma), eps=model_config.layernorm_eps
        )
        self.multimodal_embedding_injector = (
            MultimodalEmbeddingInjector()
            if model_config.mm_model_config.is_multimodal
            else None
        )
        self._init_capture_context(
            self._capture_canonical_layer,
            self._capture_canonical_final,
        )

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        initialized = super().initialize(init_resource)
        if initialized:
            from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.layered_prefill_cache import (
                ContiguousPrefillCache,
            )

            self._layered_prefill_cache = ContiguousPrefillCache.from_kv_cache(
                self.kv_cache,
                self.layer_num,
                loop_range=(
                    getattr(self.config, "_glm5_loop_layer_range", None)
                    if getattr(self, "_loop_gates", None) is not None
                    else None
                ),
            )
        return initialized

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> Any:
        if getattr(self, "_loop_gates", None) is not None:
            if (
                is_cuda_graph
                and getattr(self, "_layered_prefill_cache", None) is not None
            ):
                raise GenerationPrefillCudaGraphUnsupportedBackend(
                    "layered GLM5 requires eager attention"
                )
            attention_inputs = get_attention_inputs_value(inputs)
            if not isinstance(attention_inputs, Mapping) or set(attention_inputs) != {
                "default",
                "indexer_kv",
                GLM5_LOOP_SWA_TAG,
            }:
                raise RuntimeError(
                    "GLM5 loop requires default, indexer_kv and loop_swa_kv"
                )
            if getattr(self, "_pinned_mla_state", None) is not None:
                return super().prepare_fmha_impl(
                    inputs, is_cuda_graph, cuda_graph_selection_mode
                )
            fmha = self._create_tagged_fmha(
                attention_inputs,
                force_sparse_prefill=True,
                is_cuda_graph=is_cuda_graph,
                cuda_graph_selection_mode=cuda_graph_selection_mode,
            )
            return fmha
        if getattr(self, "_layered_prefill_cache", None) is None:
            return super().prepare_fmha_impl(
                inputs, is_cuda_graph, cuda_graph_selection_mode
            )
        attention_inputs = get_attention_inputs_value(inputs)
        if not isinstance(attention_inputs, Mapping) or set(attention_inputs) != {
            "default",
            "indexer_kv",
        }:
            raise RuntimeError(
                "layered GLM5 requires default and indexer_kv cache inputs"
            )
        if is_cuda_graph:
            raise GenerationPrefillCudaGraphUnsupportedBackend(
                "layered GLM5 requires eager attention"
            )
        # The dense short-prefill route has no sparse page-table remap. Sparse
        # TopK covers every valid token when the sequence is shorter than TopK.
        return self._create_tagged_fmha(attention_inputs, force_sparse_prefill=True)

    def _capture_canonical_final(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        hidden_states = super()._capture_canonical_final(hidden_states, residual)
        self.capture_cp_mtp_hidden(hidden_states)
        return hidden_states

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        if getattr(self.config, "_glm_loop_checkpoint", False) and getattr(
            getattr(inputs, "multimodal_inputs", None), "multimodal_features", None
        ):
            if fmha_impl is None:
                fmha_impl = self.prepare_fmha_impl(inputs)
            default_fmha = (
                fmha_impl["default"] if isinstance(fmha_impl, Mapping) else fmha_impl
            )
            if getattr(default_fmha, "glm_mrope", None) is None:
                raise RuntimeError(
                    "GLM Loop multimodal forward requires GLM interleaved MRoPE "
                    "support in sparse MLA and the indexer"
                )
        hidden_states = self.embedding(inputs)
        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)
        if not isinstance(fmha_impl, Mapping) or set(fmha_impl) != {
            "default",
            "indexer_kv",
        }:
            raise RuntimeError("GLM5 requires default and indexer_kv attention routes")
        capture = self.capture_context(inputs.capture_hidden_states)
        loop_swa_inputs = None
        if getattr(self, "_loop_gates", None) is not None:
            loop_swa_inputs = get_attention_inputs_value(inputs)[GLM5_LOOP_SWA_TAG]
        result = self._forward_decoder_layers(
            hidden_states,
            fmha_impl,
            capture=capture,
            layer_progress=inputs.prefill_layer_progress,
            loop_swa_inputs=loop_swa_inputs,
        )
        return capture.finalize(result.hidden_states, result.residual)


__all__ = [
    "Glm5MoeLayer",
    "Glm5MoeDecoderLayer",
    "Glm5MoeModel",
]
