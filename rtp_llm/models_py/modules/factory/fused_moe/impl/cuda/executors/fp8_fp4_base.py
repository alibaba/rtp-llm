"""Base contract for FP8-activation/FP4-weight fused-MoE executors."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import torch

from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    CombineForwardPayload,
    ExpertForwardPayload,
    ExpertGatePayload,
    FusedMoeExpertExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
    FusedMoEQuantConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.type import ExecutorType
from rtp_llm.models_py.utils.expert_load_monitor import ExpertLoadContext


def split_moe_w13_gate_up(
    w13: torch.Tensor,
    inter_dim: int,
    layout: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return gate/up views from an explicitly declared W.moe_w1 layout."""

    if w13.size(-2) != 2 * inter_dim:
        raise ValueError(f"W.moe_w1 has {w13.size(-2)} rows, expected {2 * inter_dim}")
    first = w13[..., :inter_dim, :]
    second = w13[..., inter_dim:, :]
    if layout == "gate_up":
        return first, second
    if layout == "up_gate":
        return second, first
    raise ValueError(f"moe_w1_layout must be 'gate_up' or 'up_gate', got {layout!r}")


def normalize_moe_w13_gate_up(
    w13: torch.Tensor,
    s13: torch.Tensor,
    inter_dim: int,
    layout: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return weight/scale tensors in the gate|up order required by DeepGEMM."""

    if layout == "gate_up":
        # Validate both tensors even when no reorder is needed.
        split_moe_w13_gate_up(w13, inter_dim, layout)
        split_moe_w13_gate_up(s13, inter_dim, layout)
        return w13, s13
    gate_w, up_w = split_moe_w13_gate_up(w13, inter_dim, layout)
    gate_s, up_s = split_moe_w13_gate_up(s13, inter_dim, layout)
    return (
        torch.cat((gate_w, up_w), dim=-2),
        # UE8M0 scales are stored as uint8 or float8_e8m0fnu. Reorder their
        # bytes because torch.cat does not support the latter CUDA dtype.
        torch.cat((gate_s.view(torch.uint8), up_s.view(torch.uint8)), dim=-2).view(
            s13.dtype
        ),
    )


def local_expert_config(config):
    """Return a copy of ``config`` describing only this rank's experts."""
    n_local = int(config.n_local_experts)
    local = copy.copy(config)
    local.ep_size = 1
    local.ep_rank = 0
    local.dp_size = 1
    local.dp_rank = 0
    local.expert_num = n_local
    local.n_routed_experts = n_local
    local.physical_expert_num = n_local
    local.has_redundant_experts = False
    local.n_local_experts = n_local
    local.local_expert_start = 0
    local.local_expert_end = n_local
    return local


class Fp8Fp4ExecutorBase(FusedMoeExpertExecutor, torch.nn.Module):
    """Adapt an FP8/FP4 backend to the common fused-MoE executor API."""

    includes_shared_expert = False
    single_round_dispatch: bool = False
    preserve_output_dtype: bool = False
    requires_oom_defrag_retry: bool = False
    defrag_on_large_prefill: bool = False
    use_batch_invariant_cp_gate: bool = False

    def __init__(
        self,
        config: MoEConfigAdapter,
        quant_config: FusedMoEQuantConfig,
        weights: Dict[str, torch.Tensor],
    ) -> None:
        torch.nn.Module.__init__(self)
        super().__init__(config, quant_config, weights)
        self.cfg = config
        self.setup_weights(weights)

    @classmethod
    def executor_type(cls) -> ExecutorType:
        return ExecutorType.FP8_FP4

    @classmethod
    def check_conditions(cls, checker: Any, config: MoEConfigAdapter) -> None:
        checker.check(config.moe_quant_method == "FP8_FP4")

    def setup_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        raise NotImplementedError

    def forward(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_load: Optional[ExpertLoadContext],
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward_gate_pack(
        self,
        x: torch.Tensor,
        gate_payload: ExpertGatePayload,
        expert_load: Optional[ExpertLoadContext],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return output plus the packed top-k weights and ids."""

        raise NotImplementedError(
            f"{type(self).__name__} does not support fused gate packing"
        )

    def _restore_output_dtype(
        self,
        payload: ExpertForwardPayload,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if self.preserve_output_dtype:
            return output
        output_dtype = payload.expert_x_origin_dtype or payload.expert_x.dtype
        if output.dtype == output_dtype:
            return output
        return output.to(dtype=output_dtype)

    def _forward_routed(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        extra_expert_args: Optional[dict[str, Any]],
        *,
        expert_load: Optional[ExpertLoadContext] = None,
    ) -> torch.Tensor:
        del extra_expert_args
        return self.forward(x, topk_weights, topk_ids, expert_load=expert_load)

    def execute(
        self,
        payload: ExpertForwardPayload,
        activation: str,
        expert_map: Optional[torch.Tensor],
        a2_scale: Optional[torch.Tensor],
        apply_router_weight_on_input: bool,
        extra_expert_args: Optional[dict[str, Any]],
    ) -> CombineForwardPayload:
        if activation.lower() not in ("silu", "siglu", "swiglu"):
            raise ValueError(
                f"FP8/FP4 MoE requires SiLU activation, got {activation!r}"
            )
        if expert_map is not None:
            raise ValueError("FP8/FP4 MoE does not support expert_map")
        if a2_scale is not None:
            raise ValueError("FP8/FP4 MoE does not accept an external a2_scale")
        if apply_router_weight_on_input:
            raise ValueError("FP8/FP4 MoE applies router weights during output combine")
        if payload.gate_payload is not None:
            output, topk_weights, topk_ids = self.forward_gate_pack(
                payload.expert_x,
                payload.gate_payload,
                expert_load=payload.expert_load,
            )
            payload.expert_topk_weights = topk_weights
            payload.expert_topk_ids = topk_ids
            return CombineForwardPayload(
                fused_expert_output=self._restore_output_dtype(payload, output)
            )
        topk_weights = payload.expert_topk_weights
        topk_ids = payload.expert_topk_ids
        if topk_weights is None or topk_ids is None:
            raise ValueError("FP8/FP4 MoE requires routed top-k weights and ids")
        return CombineForwardPayload(
            fused_expert_output=self._restore_output_dtype(
                payload,
                self._forward_routed(
                    payload.expert_x,
                    topk_weights,
                    topk_ids,
                    extra_expert_args,
                    expert_load=payload.expert_load,
                ),
            )
        )
