"""Shared FlashInfer MXFP8 x MXFP4 weight and decode execution helpers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any, Callable, Dict, Optional

import torch

from rtp_llm.models_py.kernels.cuda.quant_layouts import FP4_BLOCK
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_base import (
    split_moe_w13_gate_up,
)
from rtp_llm.models_py.utils.arch import is_sm120
from rtp_llm.resident_weights import resident_init_tensors, resident_weights_of


def _import_mxfp8_ops():
    from flashinfer import block_scale_interleave, mxfp8_quantize

    return block_scale_interleave, mxfp8_quantize


@dataclass(frozen=True)
class _GraphMoeOps:
    """Bind FlashInfer's workspace query and execution into one pair."""

    workspace_size: Callable[..., int]
    _execute: Callable[..., object]

    def run(self, *, output: torch.Tensor, **kwargs) -> torch.Tensor:
        self._execute(output=output, **kwargs)
        return output


@cache
def _bind_graph_moe(device_index: int) -> _GraphMoeOps:
    if not is_sm120(device_index):
        raise ValueError(
            "SM120 graph MoE requires an SM120 (compute capability 12.0) device"
        )
    from flashinfer.fused_moe import cutlass_fused_moe, cutlass_fused_moe_workspace_size

    return _GraphMoeOps(cutlass_fused_moe_workspace_size, cutlass_fused_moe)


def bind_graph_moe(device: torch.device) -> _GraphMoeOps:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("SM120 graph MoE requires a CUDA device")
    index = torch.cuda.current_device() if device.index is None else device.index
    return _bind_graph_moe(index)


def run_flashinfer_cutlass_moe(
    graph_moe: _GraphMoeOps,
    *,
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    s13_sm120: torch.Tensor,
    s2_sm120: torch.Tensor,
    fake_input_scale: torch.Tensor,
    swiglu_limit: Optional[torch.Tensor],
    output: torch.Tensor,
    workspace_buffer: torch.Tensor,
    tune_max_num_tokens: int,
    swizzled_input_sf: Optional[bool] = None,
    enable_pdl: bool = False,
    ep_size: Optional[int] = None,
    ep_rank: Optional[int] = None,
) -> torch.Tensor:
    """Invoke FlashInfer ``cutlass_fused_moe`` for MXFP8 x MXFP4 experts."""
    from flashinfer.tllm_enums import ActivationType

    kwargs: dict[str, Any] = dict(
        input=x_q,
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        fc1_expert_weights=w13.view(torch.uint8).view(torch.long),
        fc2_expert_weights=w2.view(torch.uint8).view(torch.long),
        output_dtype=torch.bfloat16,
        quant_scales=[
            s13_sm120.view(torch.int32),
            fake_input_scale,
            s2_sm120.view(torch.int32),
            fake_input_scale,
        ],
        input_sf=x_sf,
        swiglu_limit=swiglu_limit,
        output=output,
        use_mxfp8_act_scaling=True,
        use_fused_finalize=False,
        enable_pdl=enable_pdl,
        workspace_buffer=workspace_buffer,
        tune_max_num_tokens=tune_max_num_tokens,
        activation_type=ActivationType.Swiglu,
    )
    if swizzled_input_sf is not None:
        kwargs["swizzled_input_sf"] = swizzled_input_sf
    if ep_size is not None:
        kwargs["ep_size"] = ep_size
    if ep_rank is not None:
        kwargs["ep_rank"] = ep_rank
    return graph_moe.run(**kwargs)


def require_flashinfer_decode_providers(
    device: torch.device | None = None,
) -> None:
    """Validate FlashInfer MXFP8 + CUTLASS grouped MoE providers."""
    try:
        from flashinfer.tllm_enums import ActivationType

        block_scale_interleave, mxfp8_quantize = _import_mxfp8_ops()
        bind_graph_moe(device or torch.device("cuda"))
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            "SM120 FlashInfer DP/EP decode requires FlashInfer MXFP8 and "
            "cutlass_fused_moe providers on CUDA 13"
        ) from error
    try:
        _ = ActivationType.Swiglu
        has_swiglu = True
    except AttributeError:
        has_swiglu = False
    if not (
        callable(mxfp8_quantize) and callable(block_scale_interleave) and has_swiglu
    ):
        raise RuntimeError(
            "SM120 FlashInfer DP/EP decode requires callable mxfp8_quantize, "
            "block_scale_interleave, and ActivationType.Swiglu"
        )


def flashinfer_decode_available(device: torch.device | None = None) -> bool:
    """Return True when FlashInfer fixed-EP decode providers are available."""
    if not torch.cuda.is_available() or not is_sm120(device):
        return False
    try:
        require_flashinfer_decode_providers(device)
    except RuntimeError:
        return False
    return True


def _swap_halves_(tensor: torch.Tensor, inter_dim: int) -> None:
    """Swap rows ``[:inter]`` and ``[inter:]`` along dim -2 in place."""
    first = tensor[..., :inter_dim, :]
    second = tensor[..., inter_dim:, :]
    saved = first.clone()
    first.copy_(second)
    second.copy_(saved)


def build_flashinfer_fp4_weights(
    cfg: Any,
    layer_weights: Dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``[up|gate]`` weights and interleaved scales without resident lookup."""
    from flashinfer import block_scale_interleave

    from rtp_llm.utils.model_weight import W

    e, d, inter = cfg.n_routed_experts, cfg.dim, cfg.moe_inter_dim
    w13 = layer_weights.pop(W.moe_w1)
    s13 = layer_weights.pop(W.moe_s1)
    split_moe_w13_gate_up(w13, inter, cfg.moe_w1_layout)
    split_moe_w13_gate_up(s13, inter, cfg.moe_w1_layout)
    if not is_sm120(w13.device):
        raise RuntimeError(
            "SM120 grouped FP4 weights require an SM120 (compute capability 12.0) device"
        )
    if cfg.moe_w1_layout == "gate_up":
        if resident_weights_of(w13) is not None:
            # Resident inputs may point to read-only VMM storage; build a
            # fresh reordered tensor rather than mutating in place.
            w13 = torch.cat(
                (w13[..., inter:, :], w13[..., :inter, :]), dim=-2
            ).contiguous()
        else:
            _swap_halves_(w13, inter)
        s13 = s13.view(torch.uint8).clone()
        _swap_halves_(s13, inter)
    w2 = layer_weights.pop(W.moe_w2)
    s2 = layer_weights.pop(W.moe_s2)
    s13_sm120 = block_scale_interleave(s13.view(torch.uint8)).reshape(
        e, 2 * inter, d // FP4_BLOCK
    )
    s2_sm120 = block_scale_interleave(s2.view(torch.uint8)).reshape(
        e, d, inter // FP4_BLOCK
    )
    del s13, s2
    return w13, w2, s13_sm120, s2_sm120


def prepare_flashinfer_fp4_weights(
    cfg: Any,
    layer_weights: Dict,
    *,
    transform_prefix: str,
    builder=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack canonical ``W.moe_*`` stacks into FlashInfer ``[up|gate]`` + interleaved scales.

    Resident VMM tensors are never mutated in place. The transform key binds
    the provider family, FlashInfer version, and rank-local expert count.
    """
    import flashinfer

    from rtp_llm.utils.model_weight import W

    try:
        fi_ver = flashinfer.__version__
    except AttributeError:
        fi_ver = "unknown"
    group = (
        f"{transform_prefix}:fi_{fi_ver}"
        f":e{cfg.n_routed_experts}:d{cfg.dim}"
        f":i{cfg.moe_inter_dim}:w1_{cfg.moe_w1_layout}"
    )
    w13, w2, s13_sm120, s2_sm120 = resident_init_tensors(
        layer_weights,
        transform_key=group,
        output_names=(
            f"{group}.w13",
            f"{group}.w2",
            f"{group}.s13_sm120",
            f"{group}.s2_sm120",
        ),
        consumed_names=(W.moe_w1, W.moe_s1, W.moe_w2, W.moe_s2),
        builder=builder or (lambda: build_flashinfer_fp4_weights(cfg, layer_weights)),
    )
    if not is_sm120(w13.device):
        raise RuntimeError(
            "SM120 grouped FP4 weights require an SM120 (compute capability 12.0) device"
        )
    return w13, w2, s13_sm120, s2_sm120
