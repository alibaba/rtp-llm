"""DSV4 Torch profiler ranges."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, ContextManager

import torch

from rtp_llm.models_py.utils.profiler import (
    _NOOP_RECORD_FUNCTION_RANGE,
    active_layer_forward_range,
    disable_record_function_ranges,
)
from rtp_llm.models_py.utils.profiler import (
    record_function_ranges_enabled as _generic_ranges_enabled,
)

# record_function ranges are always on; the generic DSV4 switch
# (``_generic_ranges_enabled``) and the ``disable_record_function_ranges``
# context still apply.
_RANGES_ENABLED = True

LayerForwardRange = Callable[[int], ContextManager[Any]]


def record_function_ranges_enabled() -> bool:
    return _RANGES_ENABLED and _generic_ranges_enabled()


def record_function_range(name: str):
    if not record_function_ranges_enabled():
        return _NOOP_RECORD_FUNCTION_RANGE
    return torch.profiler.record_function(name)


def _noop_layer_forward_range(_layer_idx: int) -> ContextManager[Any]:
    return _NOOP_RECORD_FUNCTION_RANGE


def make_layer_forward_range() -> LayerForwardRange:
    """Capture profiler state before the fast path suppresses nested ranges."""
    if not record_function_ranges_enabled():
        return _noop_layer_forward_range
    try:
        profiler_enabled = torch.autograd._profiler_enabled
    except AttributeError:
        profiler_enabled = None
    if profiler_enabled is not None and not profiler_enabled():
        return _noop_layer_forward_range
    return active_layer_forward_range()


@contextmanager
def moe_record_function_scope():
    """Propagate the DSV4 profiler switch into the generic MoE call."""
    if _RANGES_ENABLED:
        yield
        return
    with disable_record_function_ranges():
        yield
