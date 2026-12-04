# SPDX-License-Identifier: Apache-2.0
"""Fused MoE decode kernel family facade backed by ``tokamax`` wheel + native lowtok."""

import importlib
import sys
from typing import Any

from .._whl_loader import import_tokamax

_TOKAMAX_MOD = "_src.ops.experimental.fused_moe_decode.fused_moe_decode_kernel"


def _lowtok_opts() -> Any:
    return importlib.import_module(".lowtok_opts", __name__)


def _lowtok_slots() -> Any:
    return importlib.import_module(".lowtok_slots", __name__)


def _lowtok_fused() -> Any:
    return importlib.import_module(".lowtok_fused", __name__)


_LOADERS = {
    "moe_decode": lambda: sys.modules[__name__],
    "plan_weight_ring": lambda: import_tokamax(_TOKAMAX_MOD).plan_weight_ring,
    "vmem_bytes": lambda: import_tokamax(_TOKAMAX_MOD).vmem_bytes,
    "LowtokDecodeOpts": lambda: _lowtok_opts().LowtokDecodeOpts,
    "MOE_DECODE_LOWTOK_OPTS_ENV": lambda: _lowtok_opts().MOE_DECODE_LOWTOK_OPTS_ENV,
    "MOE_LOWTOK_DEFAULT_MAX_TOKENS": lambda: _lowtok_opts().MOE_LOWTOK_DEFAULT_MAX_TOKENS,
    "align_rows": lambda: _lowtok_opts().align_rows,
    "lowtok_opts_enabled": lambda: _lowtok_opts().lowtok_opts_enabled,
    "lowtok_vmem_budget": lambda: _lowtok_opts().lowtok_vmem_budget,
    "resolve_lowtok_opts": lambda: _lowtok_opts().resolve_lowtok_opts,
    "resolve_w13_parts": lambda: _lowtok_opts().resolve_w13_parts,
    "ring_units_for_w13_parts": lambda: _lowtok_opts().ring_units_for_w13_parts,
    "select_topk_table": lambda: _lowtok_opts().select_topk_table,
    "vmem_budget_limit": lambda: _lowtok_opts().vmem_budget_limit,
    "MAX_WEIGHT_PREFETCH_DISTANCE": lambda: _lowtok_slots().MAX_WEIGHT_PREFETCH_DISTANCE,
    "WeightSlots": lambda: _lowtok_slots().WeightSlots,
    "fit_weight_slots": lambda: _lowtok_slots().fit_weight_slots,
    "nbuf_for": lambda: _lowtok_slots().nbuf_for,
    "plan_lowtok_decode_ring": lambda: _lowtok_slots().plan_lowtok_decode_ring,
    "fused_moe_decode_lowtok": lambda: _lowtok_fused().fused_moe_decode_lowtok,
}

__all__ = sorted(_LOADERS)


def __getattr__(name: str) -> Any:
    """Lazy re-export: nothing imports jax or tokamax until an entry is touched."""
    if name in _LOADERS:
        return _LOADERS[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
