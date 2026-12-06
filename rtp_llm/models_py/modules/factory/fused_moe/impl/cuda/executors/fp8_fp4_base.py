"""Base contract for FP8-activation/FP4-weight fused-MoE executors."""

from __future__ import annotations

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
from rtp_llm.ops import ActivationType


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


def _normalize_activation(activation: str | ActivationType | None) -> str:
    if activation is None:
        return "swiglu"
    if type(activation) is ActivationType:
        activation = activation.name
    activation = activation.lower()
    return "swiglu" if activation in ("silu", "siglu") else activation


class Fp8Fp4ExecutorBase(FusedMoeExpertExecutor, torch.nn.Module):
    """Adapt an FP8/FP4 backend to the common fused-MoE executor API."""

    includes_shared_expert = False
    supported_activations = ("swiglu",)

    def __init__(
        self,
        config: MoEConfigAdapter,
        quant_config: FusedMoEQuantConfig,
        weights: Dict[str, torch.Tensor],
    ) -> None:
        torch.nn.Module.__init__(self)
        super().__init__(config, quant_config, weights)
        self.cfg = config
        self.activation = _normalize_activation(config.activation_type)
        if self.activation not in self.supported_activations:
            raise ValueError(
                f"{type(self).__name__} supports activations "
                f"{self.supported_activations}, got {config.activation_type!r}"
            )
        self.setup_weights(weights)

    @classmethod
    def executor_type(cls) -> ExecutorType:
        return ExecutorType.FP8_FP4

    @classmethod
    def check_conditions(cls, checker: Any, config: MoEConfigAdapter) -> None:
        checker.check(config.moe_quant_method == "FP8_FP4")
        try:
            activation_type = config.activation_type
        except AttributeError:
            activation_type = "swiglu"
        checker.check(
            _normalize_activation(activation_type) in cls.supported_activations
        )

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

    @staticmethod
    def _restore_output_dtype(
        payload: ExpertForwardPayload, output: torch.Tensor
    ) -> torch.Tensor:
        output_dtype = payload.expert_x_origin_dtype or payload.expert_x.dtype
        if output.dtype == output_dtype:
            return output
        return output.to(dtype=output_dtype)

    def execute(
        self,
        payload: ExpertForwardPayload,
        activation: str,
        expert_map: Optional[torch.Tensor],
        a2_scale: Optional[torch.Tensor],
        apply_router_weight_on_input: bool,
        extra_expert_args: Optional[dict[str, Any]],
    ) -> CombineForwardPayload:
        if _normalize_activation(activation) != self.activation:
            raise ValueError(
                f"{type(self).__name__} was initialized with activation "
                f"{self.activation!r}, got {activation!r}"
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
                self.forward(
                    payload.expert_x,
                    topk_weights,
                    topk_ids,
                    expert_load=payload.expert_load,
                ),
            )
        )
