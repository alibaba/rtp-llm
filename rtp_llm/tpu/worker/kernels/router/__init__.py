# SPDX-License-Identifier: Apache-2.0
"""MoE router top-k selection facade backed by ``tokamax`` wheel."""

import dataclasses
from typing import Any

from .._whl_loader import import_tokamax

NEG = -3.0e38

__all__ = [
    "NEG",
    "configure",
    "router_topk",
    "rowmax_topk",
    "select",
]


@dataclasses.dataclass
class _RouterTopkState:
    topk_weights_float32: bool = False


_STATE = _RouterTopkState()


def configure(*, topk_weights_f32: Any = None) -> bool:
    """Configure whether ``rowmax_topk`` preserves float32 routing weights."""
    if topk_weights_f32 is None:
        return _STATE.topk_weights_float32
    if topk_weights_f32 is True or topk_weights_f32 is False:
        _STATE.topk_weights_float32 = topk_weights_f32
        return _STATE.topk_weights_float32
    norm = str(topk_weights_f32).strip().lower()
    if not norm:
        return _STATE.topk_weights_float32
    if norm in ("0", "false", "no", "off"):
        _STATE.topk_weights_float32 = False
    elif norm in ("1", "true", "yes", "on"):
        _STATE.topk_weights_float32 = True
    else:
        raise ValueError(
            f"router_topk_weights_f32 must be bool or 0/1/true/false/yes/no/on/off, got {topk_weights_f32!r}"
        )
    return _STATE.topk_weights_float32


def select(
    scores: Any,
    topk: int,
    interpret: bool = False,
) -> Any:
    """Pallas top-k over ``[rows, experts]`` scores via ``tokamax``."""
    kernel_mod = import_tokamax("_src.ops.router_topk.pallas_mosaic_tpu_kernel")
    return kernel_mod.select(scores, topk, interpret=interpret)


def rowmax_topk(scores: Any, k: int) -> Any:
    """Sort-free top-k in pure JAX via ``tokamax`` with optional f32 weight gate."""
    import jax.numpy as jnp

    ref_mod = import_tokamax("_src.ops.router_topk.reference")
    weights, ids = ref_mod.rowmax_topk(scores, k)
    out_dtype = jnp.float32 if _STATE.topk_weights_float32 else scores.dtype
    return weights.astype(out_dtype), ids


def router_topk(scores: Any, k: int) -> Any:
    """Sort-free router top-k entry point."""
    return rowmax_topk(scores, k)
