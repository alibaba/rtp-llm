# -*- coding: utf-8 -*-
"""Stdlib-only compact Mamba/recurrent-state pool budget math and handshake checks (L0)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

__all__ = [
    "DEFAULT_MAMBA_CACHE_MULTIPLIER",
    "CompactBudgetError",
    "mamba_blocks_per_request",
    "mamba_pool_size",
    "resolve_state_slots",
    "check_compact_mamba_echo",
]

DEFAULT_MAMBA_CACHE_MULTIPLIER = 8


class CompactBudgetError(ValueError):
    """Raised when compact Mamba/recurrent-state budget parameters are invalid."""


def _strict_int(name: str, value: Any, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise CompactBudgetError(f"{name} must be int >= {minimum}, got {value!r}")
    return value


def _positive_pool_field(tag: str, key: str, value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"pools[{tag!r}].{key} must be positive int, got {value!r}")
    return value


def mamba_blocks_per_request(
    num_speculative_tokens: int = 0,
    align_mode: bool = False,
    multiplier: Optional[int] = None,
) -> Tuple[int, int]:
    """Compute ``(min_blocks_per_req, blocks_per_req)`` for Mamba/recurrent state."""
    num_spec = _strict_int("num_speculative_tokens", num_speculative_tokens, minimum=0)
    if type(align_mode) is not bool:
        raise CompactBudgetError(f"align_mode must be bool, got {align_mode!r}")
    min_blocks = num_spec + 1 + (1 if align_mode else 0)
    if not align_mode:
        if multiplier is not None:
            raise CompactBudgetError(
                f"multiplier={multiplier!r} is only valid when align_mode=True"
            )
        return min_blocks, min_blocks
    eff = (
        DEFAULT_MAMBA_CACHE_MULTIPLIER
        if multiplier is None
        else _strict_int("multiplier", multiplier, minimum=1)
    )
    return min_blocks, max(eff, min_blocks)


def mamba_pool_size(max_num_reqs: int, blocks_per_req: int, divisor: int = 1) -> int:
    """Compute ``max_num_reqs * blocks_per_req + 1`` rounded up to ``divisor``."""
    reqs = _strict_int("max_num_reqs", max_num_reqs, minimum=1)
    bpr = _strict_int("blocks_per_req", blocks_per_req, minimum=1)
    div = _strict_int("divisor", divisor, minimum=1)
    blocks = reqs * bpr + 1
    return ((blocks + div - 1) // div) * div


_COMPACT_KEYS = ("max_num_reqs", "num_spec", "align_mode", "multiplier", "divisor")


def resolve_state_slots(
    tag: str, state_raw: Dict[str, Any]
) -> Tuple[int, Optional[Dict[str, Any]]]:
    """Resolve state pool slots from explicit ``slots`` or ``compact`` declaration."""
    compact = state_raw["compact"] if "compact" in state_raw else None
    if compact is None:
        return _positive_pool_field(tag, "slots", state_raw["slots"] if "slots" in state_raw else None), None
    if "slots" in state_raw:
        raise ValueError(f"pools[{tag!r}]: 'slots' and 'compact' are mutually exclusive")
    if type(compact) is not dict:
        raise ValueError(
            f"pools[{tag!r}].compact must be a dict, got {type(compact).__name__}"
        )
    unknown = sorted(set(compact) - set(_COMPACT_KEYS))
    if unknown:
        raise ValueError(
            f"pools[{tag!r}].compact has unknown keys {unknown} (valid: {list(_COMPACT_KEYS)})"
        )
    try:
        max_num_reqs = _strict_int("max_num_reqs", compact["max_num_reqs"] if "max_num_reqs" in compact else None, minimum=1)
        num_spec = _strict_int("num_spec", compact["num_spec"] if "num_spec" in compact else 0, minimum=0)
        align_mode = compact["align_mode"] if "align_mode" in compact else False
        multiplier = compact["multiplier"] if "multiplier" in compact else None
        divisor = _strict_int("divisor", compact["divisor"] if "divisor" in compact else 1, minimum=1)
        min_bpr, bpr = mamba_blocks_per_request(num_spec, align_mode, multiplier)
    except CompactBudgetError as exc:
        raise ValueError(f"pools[{tag!r}].compact invalid: {exc}") from exc
    slots = mamba_pool_size(max_num_reqs, bpr, divisor)
    echo = {
        "max_num_reqs": max_num_reqs,
        "num_spec": num_spec,
        "align_mode": align_mode,
        "multiplier": multiplier,
        "divisor": divisor,
        "min_blocks_per_req": min_bpr,
        "blocks_per_req": bpr,
    }
    return slots, echo


def check_compact_mamba_echo(tag: str, pool: Dict[str, Any]) -> bool:
    """Verify worker-reported ``pools.<tag>.compact`` echo during engine handshake."""
    compact = pool["compact"] if "compact" in pool else None
    if compact is None:
        return False
    if type(compact) is not dict:
        raise RuntimeError(
            f"worker pools.{tag}.compact must be a dict, got {type(compact).__name__}"
        )
    try:
        max_num_reqs = compact["max_num_reqs"]
        num_spec = compact["num_spec"]
        align_mode = compact["align_mode"]
        multiplier = compact["multiplier"]
        divisor = compact["divisor"]
        min_bpr = compact["min_blocks_per_req"]
        bpr = compact["blocks_per_req"]
    except KeyError as exc:
        raise RuntimeError(f"worker pools.{tag}.compact missing key {exc}") from exc
    try:
        want_min, want_bpr = mamba_blocks_per_request(num_spec, align_mode, multiplier)
        want_slots = mamba_pool_size(max_num_reqs, want_bpr, divisor)
    except ValueError as exc:
        raise RuntimeError(f"worker pools.{tag}.compact invalid: {exc}") from exc
    if min_bpr != want_min or bpr != want_bpr:
        raise RuntimeError(
            f"worker pools.{tag}.compact bpr mismatch: worker=({min_bpr}, {bpr}), "
            f"expected=({want_min}, {want_bpr})"
        )
    got_slots = pool["slots"] if "slots" in pool else None
    if got_slots != want_slots:
        raise RuntimeError(
            f"worker pools.{tag} slots mismatch: worker={got_slots}, expected={want_slots} "
            f"(max_num_reqs={max_num_reqs} bpr={want_bpr} divisor={divisor})"
        )
    return True
