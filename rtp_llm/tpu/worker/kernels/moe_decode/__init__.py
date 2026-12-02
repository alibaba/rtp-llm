# SPDX-License-Identifier: Apache-2.0
"""Fused MoE decode kernel family facade backed by ``tokamax`` wheel + native lowtok."""

import importlib
import sys
from typing import Any

from .._whl_loader import import_tokamax

_UNSET = object()
_TOKAMAX_MOD = "_src.ops.experimental.fused_moe_decode.fused_moe_decode_kernel"


def _lowtok_opts() -> Any:
    return importlib.import_module(".lowtok_opts", __name__)


def _lowtok_slots() -> Any:
    return importlib.import_module(".lowtok_slots", __name__)


def _lowtok_kernel() -> Any:
    return importlib.import_module(".lowtok_kernel", __name__)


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
    "fused_moe_decode_cpu_twin": lambda: _lowtok_opts().fused_moe_decode_cpu_twin,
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
    "moe_lowtok": lambda: _lowtok_kernel().moe_lowtok,
    "fused_moe_decode_lowtok": lambda: _lowtok_fused().fused_moe_decode_lowtok,
}

__all__ = sorted(tuple(_LOADERS) + ("fused_moe_decode",))


def fused_moe_decode(
    rank: Any, hidden: Any, w1: Any, w2: Any, w1_scale: Any, w2_scale: Any,
    shared_w1: Any, shared_w1_scale: Any, shared_w2: Any, shared_w2_scale: Any,
    shared_gate_weight: Any, topk_weights: Any = None, topk_ids: Any = None, *,
    n_ranks: int, expert_start: Any = None, scatter_rows: bool = False,
    routed_scale: float = 1.0, i_block: Any = None, n_chunk: Any = _UNSET,
    num_buffers: Any = _UNSET, q_block: Any = _UNSET, router_logits: Any = None,
    topk: Any = None, lowtok_opts: Any = None, w13_parts: Any = None,
    vmem_fraction: Any = None, interpret: bool = False,
) -> Any:
    """Dispatch fused MoE decode to native ``lowtok_fused`` (U-M6) or ``tokamax`` wheel."""
    from .lowtok_opts import lowtok_opts_enabled

    pos = (
        rank, hidden, w1, w2, w1_scale, w2_scale, shared_w1, shared_w1_scale,
        shared_w2, shared_w2_scale, shared_gate_weight, topk_weights, topk_ids,
    )
    common = dict(
        n_ranks=n_ranks, expert_start=expert_start, scatter_rows=scatter_rows,
        routed_scale=routed_scale, i_block=i_block,
    )
    use_lowtok = lowtok_opts_enabled() if lowtok_opts is None else bool(lowtok_opts)
    if use_lowtok or router_logits is not None or w13_parts is not None or vmem_fraction is not None:
        from .lowtok_fused import fused_moe_decode_lowtok

        return fused_moe_decode_lowtok(
            *pos, **common, n_chunk=512 if n_chunk is _UNSET else n_chunk,
            q_block=512 if q_block is _UNSET else q_block,
            router_logits=router_logits, topk=topk, w13_parts=w13_parts,
            vmem_fraction=vmem_fraction, interpret=interpret,
        )
    if topk_weights is None or topk_ids is None:
        raise ValueError("topk_weights and topk_ids are required when router_logits is not set")
    tok_mod = import_tokamax("_src.ops.experimental.fused_moe_decode.fused_moe_decode_kernel")
    extra: dict[str, Any] = {}
    if n_chunk is not _UNSET:
        extra["n_chunk"] = n_chunk
    if num_buffers is not _UNSET:
        extra["num_buffers"] = num_buffers
    if q_block is not _UNSET:
        extra["q_block"] = q_block
    return tok_mod.fused_moe_decode(*pos, **common, **extra)


def __getattr__(name: str) -> Any:
    """Lazy re-export: nothing imports jax or tokamax until an entry is touched."""
    loader = _LOADERS.get(name)
    if loader is not None:
        return loader()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
