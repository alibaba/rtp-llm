"""K3 latent and shared branches composed with RTP's fused-MoE factory."""

import torch
from torch import nn
from torch.nn import functional as F

from rtp_llm.models.kimi_k3.kimi_k3_weight import KimiK3WeightNames as K3W
from rtp_llm.models.kimi_k3.kimi_k3_weight import shared_expert_weight_shard_enabled
from rtp_llm.models_py.distributed.collective_torch import Group, all_gather
from rtp_llm.models_py.modules.base import RMSNorm
from rtp_llm.models_py.modules.factory.fused_moe import FusedMoeFactory
from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
    FusedMoEQuantConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe_k3 import (
    MegaMoeK3SEExecutor,
)
from rtp_llm.models_py.modules.factory.linear import LinearFactory
from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import (
    linear_add_inplace,
)
from rtp_llm.models_py.triton_kernels.moe.activation import situ_and_mul
from rtp_llm.ops import MoeConfig
from rtp_llm.utils.model_weight import W

from .router import KimiK3Router


class KimiK3LatentMoE(nn.Module):
    def __init__(
        self,
        config,
        parallelism,
        weights,
        layer_idx,
        moe_config,
        hardware,
        moe_capacity,
    ):
        super().__init__()
        moe_config = moe_config or MoeConfig()
        runtime = config.k3_runtime_config
        self.beta, self.linear_beta = (
            runtime.activation_situ_beta,
            runtime.activation_situ_linear_beta,
        )
        self.router = KimiK3Router(
            weights[K3W.MOE_GATE],
            weights[K3W.MOE_CORRECTION_BIAS],
            top_k=config.moe_k,
            groups=config.moe_n_group,
            top_groups=config.moe_topk_group,
            renormalize=config.has_moe_norm,
            scale=config.routed_scaling_factor,
        )
        # The router prepares a second layout for GEMM. Keep the prepared
        # storage in ModelWeights so the original layout can be released.
        weights[K3W.MOE_GATE] = self.router.weight
        if any(
            weights[key].dtype == torch.float8_e4m3fn
            for key in (K3W.MOE_ROUTED_DOWN, K3W.MOE_ROUTED_UP, K3W.MOE_SHARED_DOWN)
        ):
            raise ValueError("K3 latent MoE projections require unquantized weights")
        self.down = LinearFactory.create_linear_from_weights(
            weights, K3W.MOE_ROUTED_DOWN, hw_kernel_config=hardware
        )
        self.up = LinearFactory.create_linear_from_weights(
            weights, K3W.MOE_ROUTED_UP, hw_kernel_config=hardware
        )
        self.shared_gate_up = weights[K3W.MOE_SHARED_GATE_UP]
        self.shared_expert_weight_shard = shared_expert_weight_shard_enabled(
            moe_config.shared_expert_weight_shard,
            parallelism.role_type,
            is_draft=config.is_mtp,
        )
        self.shared_weight_tp_size = int(parallelism.tp_size)
        if self.shared_expert_weight_shard:
            if self.shared_weight_tp_size <= 0 or self.shared_weight_tp_size % 2:
                raise ValueError("shared expert sharding requires an even TP size")
            if config.inter_size % self.shared_weight_tp_size:
                raise ValueError("shared expert intermediate size must divide TP")
            expected_gate_up = (
                2 * config.inter_size // self.shared_weight_tp_size,
                config.hidden_size,
            )
            expected_down = (
                config.inter_size // self.shared_weight_tp_size,
                config.hidden_size,
            )
            self.shared_down_weight = weights[K3W.MOE_SHARED_DOWN]
            self.shared_down = None
        else:
            expected_gate_up = (2 * config.inter_size, config.hidden_size)
            expected_down = (config.inter_size, config.hidden_size)
            self.shared_down_weight = None
            self.shared_down = LinearFactory.create_linear_from_weights(
                weights, K3W.MOE_SHARED_DOWN, hw_kernel_config=hardware
            )
        if (
            self.shared_gate_up.shape != expected_gate_up
            or weights[K3W.MOE_SHARED_DOWN].shape != expected_down
        ):
            raise ValueError(
                "K3 shared projection layout does not match the FFN TP placement: "
                f"gate/up={tuple(self.shared_gate_up.shape)} expected={expected_gate_up}, "
                f"down={tuple(weights[K3W.MOE_SHARED_DOWN].shape)} expected={expected_down}"
            )
        cfg = MoEConfigAdapter(
            config,
            parallelism,
            moe_config,
            enable_cuda_graph=bool(hardware and hardware.enable_cuda_graph),
            activation_type="situ",
            activation_beta=self.beta,
            activation_linear_beta=self.linear_beta,
        )
        if cfg.moe_strategy not in (
            "auto",
            "mega_moe",
            "mega_moe_se",
        ):
            raise ValueError("K3 native MXFP4 requires the MegaMoE executor")
        fused_shared = cfg.moe_strategy == "mega_moe_se"
        self.fuses_layer_residual = fused_shared
        if fused_shared and self.shared_expert_weight_shard:
            raise ValueError(
                "BF16 fused shared expert requires full shared-expert weights on every rank; "
                "set --shared_expert_weight_shard 0"
            )
        self.norm = (
            RMSNorm(weights[K3W.MOE_ROUTED_NORM], config.layernorm_eps)
            if runtime.latent_moe_use_norm
            else None
        )
        cfg.moe_strategy = "mega_moe"
        cfg.max_tokens_per_rank = max(int(moe_capacity), 1)
        cfg.moe_quant_method = "FP8_FP4"
        cfg.dim = cfg.hidden_size = runtime.routed_expert_hidden_size
        cfg.layer_id = layer_idx
        cfg.moe_w1_layout = "gate_up"
        packed = {
            W.moe_w1: torch.cat(
                (weights.pop(K3W.MOE_W1_PACKED), weights.pop(K3W.MOE_W3_PACKED)), dim=1
            ).view(torch.int8),
            W.moe_s1: torch.cat(
                (weights.pop(K3W.MOE_W1_SCALE), weights.pop(K3W.MOE_W3_SCALE)), dim=1
            ).view(torch.float8_e8m0fnu),
            W.moe_w2: weights.pop(K3W.MOE_W2_PACKED).view(torch.int8),
            W.moe_s2: weights.pop(K3W.MOE_W2_SCALE).view(torch.float8_e8m0fnu),
        }
        if fused_shared:
            self.experts = MegaMoeK3SEExecutor(
                cfg,
                FusedMoEQuantConfig(quant_dtype="fp8_fp4", block_shape=[128, 32]),
                packed,
                shared_gate_up=self.shared_gate_up,
                shared_down=weights[K3W.MOE_SHARED_DOWN],
                shared_hidden=config.hidden_size,
            )
            # The transformed weights own the only live copies on Decode.
            weights.pop(K3W.MOE_SHARED_GATE_UP)
            weights.pop(K3W.MOE_SHARED_DOWN)
            self.shared_gate_up = None
            self.shared_down = None
            self.expert_step = self._fused_expert_step
            self.mask_routes = self._keep_routes
        else:
            self.experts = FusedMoeFactory().create_fused_moe(cfg, packed)
            self.expert_step = self._separate_expert_step
            self.mask_routes = self._mask_routes

    @staticmethod
    def _keep_routes(routing, ids, valid_mask):
        return routing, ids

    @staticmethod
    def _mask_routes(routing, ids, valid_mask):
        if valid_mask is None:
            return routing, ids
        return (
            torch.where(valid_mask[:, None], routing, 0),
            torch.where(valid_mask[:, None], ids, -1),
        )

    def _fused_expert_step(self, hidden, routed_input, routing, ids, valid_mask):
        return self.experts(hidden, routed_input, routing, ids, valid_mask)

    def _separate_expert_step(self, hidden, routed_input, routing, ids, valid_mask):
        routed = self.experts(routed_input, routing, ids, activation="situ")
        gate_up_weight = self.shared_gate_up
        if self.shared_expert_weight_shard:
            gate_up_weight = all_gather(gate_up_weight.contiguous(), group=Group.TP)
        gate_up = F.linear(hidden, gate_up_weight)
        if self.shared_expert_weight_shard:
            del gate_up_weight
        gate, up = gate_up.chunk(2, dim=-1)
        shared_input = situ_and_mul(gate, up, self.beta, self.linear_beta)
        del gate, up, gate_up
        if self.shared_expert_weight_shard:
            down_weight = all_gather(
                self.shared_down_weight.contiguous(), group=Group.TP
            )
            shared = torch.matmul(shared_input, down_weight)
            del down_weight
        else:
            shared = self.shared_down(shared_input)
        del shared_input
        return routed, shared

    def forward(
        self, hidden, valid_mask=None, residual=None, *, defer_output_add=False
    ):
        routing, ids = self.router(hidden)
        routing, ids = self.mask_routes(routing, ids, valid_mask)
        routed_input = self.down(hidden)
        routed, shared = self.expert_step(
            hidden, routed_input, routing, ids, valid_mask
        )
        if self.norm is not None:
            routed = self.norm(routed.contiguous())
        bf16_up = (
            self.up.is_f16_linear
            and self.up.weight.is_cuda
            and self.up.weight.dtype == torch.bfloat16
        )
        if residual is not None or defer_output_add:
            if not self.fuses_layer_residual or not bf16_up:
                raise ValueError(
                    "MoE residual fusion requires the BF16 Decode shared expert"
                )
            from rtp_llm.models_py.triton_kernels.moe.output_add import add_moe_output

            routed_up = self.up(routed)
            if defer_output_add:
                return routed_up, shared
            return add_moe_output(routed_up, shared, residual)
        if bf16_up:
            # Match native K3: combine the routed projection and shared
            # output in a single addmm GEMM call.
            if (
                routed.is_cuda
                and routed.ndim == 2
                and routed.shape[0] >= 4096
                and routed.dtype
                == self.up.weight.dtype
                == shared.dtype
                == torch.bfloat16
                and shared.is_contiguous()
                and self.up.bias is None
                and not torch.cuda.is_current_stream_capturing()
            ):
                return linear_add_inplace(routed, self.up.weight, shared)
            return self.up(routed, residual=shared)
        routed_up = self.up(routed)
        return routed_up + shared
