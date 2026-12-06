"""Strongly typed per-layer quantization state containers.

Keeping method-specific transient/runtime state in a dedicated dataclass stored
on ``layer._quant_state`` prevents ``LinearBase`` and ``BaseMoEExperts`` from
accumulating dozens of scheme-specific private attributes.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

import torch

_LinearStateT = TypeVar("_LinearStateT", bound="LinearQuantState")
_StateT = TypeVar("_StateT")


@dataclass
class LinearQuantState:
    """Base container for linear-layer quantization private state."""

    startup_lora_update: Any = None


@dataclass
class DenseLinearState(LinearQuantState):
    """Runtime executor & layout state for ``UnquantizedLinearMethod``."""

    runtime_executor: Any = None
    runtime_signature: Optional[Tuple[Any, ...]] = None
    runtime_device: Optional[torch.device] = None
    swizzled: bool = False
    layout_dtype: Optional[torch.dtype] = None


@dataclass
class Fp8LinearState(LinearQuantState):
    """Checkpoint & runtime layout state for FP8 linear quant methods."""

    cpu_weight_prepared: bool = False
    logical_input_size: Optional[int] = None
    logical_output_size: Optional[int] = None


@dataclass
class GroupwiseLinearState(LinearQuantState):
    """Checkpoint staging & runtime executor state for AWQ/GPTQ/WO-INT8 linear."""

    runtime: Any = None
    runtime_metadata: Any = None
    checkpoint_layout: Any = None
    layout: Any = None
    seen: Any = None
    sources: Any = None


@dataclass
class Fp8MoEState:
    """Checkpoint staging & runtime layout state for ``Fp8MoEMethod``."""

    gate_first: bool = False
    cpu_weight_prepared: bool = False
    weight_block_size: Optional[List[int]] = None
    source_grid_shapes: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None
    source_grids: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    n_scale_blocks_per_proj: Optional[int] = None
    k_scale_blocks_per_proj: Optional[int] = None


@dataclass
class GroupwiseMoEState:
    """Checkpoint staging & runtime executor state for groupwise/WO-INT8 MoE."""

    runtime: Any = None
    runtime_metadata: Any = None
    checkpoint_layouts: Any = None
    layout: Any = None


@dataclass
class Nvfp4MoEState:
    """Checkpoint staging state for ``ModelOptFp4MoEMethod``."""

    pending_float: Any = None
    pending_source: Any = None
    pending_source_scale: Any = None
    weight_scale_2_pieces: Dict[Tuple[int, str], torch.Tensor] = field(
        default_factory=dict
    )


def ensure_linear_quant_state(
    layer: Any, state_cls: Type[_LinearStateT]
) -> _LinearStateT:
    """Return ``layer._quant_state`` as ``state_cls``, initializing if needed."""
    state = layer._quant_state
    if issubclass(type(state), state_cls):
        return state
    new_state = state_cls()
    if (
        issubclass(type(state), LinearQuantState)
        and state.startup_lora_update is not None
    ):
        new_state.startup_lora_update = state.startup_lora_update
    layer._quant_state = new_state
    return new_state


def ensure_moe_quant_state(layer: Any, state_cls: Type[_StateT]) -> _StateT:
    """Return ``layer._quant_state`` as ``state_cls``, initializing if needed."""
    state = layer._quant_state
    if issubclass(type(state), state_cls):
        return state
    new_state = state_cls()
    layer._quant_state = new_state
    return new_state
