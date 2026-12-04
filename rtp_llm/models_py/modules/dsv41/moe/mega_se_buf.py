"""Dedicated symmetric-buffer cache and capability gates for Mega MoE SE.

DeepGEMM 2.6 exposes fused shared-expert execution through optional arguments
on ``fp8_fp4_mega_moe``.  Its symmetric buffer must be allocated with
``num_shared_experts=1``; the resulting layout is not compatible with the
routed-only buffer cached by :mod:`mega_buf`.
"""

from __future__ import annotations

import inspect
import logging
import os
import weakref

import torch

from .mega_buf import _mega_moe_unavailable_reason

_MEGA_SE_BUF_CACHE: dict = {}
_MEGA_SE_OUTPUT_CACHE: dict[tuple[torch.device, int, torch.dtype], torch.Tensor] = {}
_MEGA_SE_STRATEGY_REGISTRY: weakref.WeakSet = weakref.WeakSet()
_USE_MEGA_MOE_SE_ENV = "DSV4_USE_MEGA_MOE_SE"
_NUM_SHARED_EXPERTS = 1
_MMA_TYPE = "fp8xfp4"


def mega_moe_se_requested() -> bool:
    """Return whether fused SE execution is enabled (on by default)."""
    value = os.environ.get(_USE_MEGA_MOE_SE_ENV, "1").strip()
    if value not in ("0", "1"):
        raise ValueError(f"{_USE_MEGA_MOE_SE_ENV} must be 0 or 1, got {value!r}")
    return value == "1"


def estimate_mega_moe_se_symm_buffer_bytes(
    group_size: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    activation: str = "swiglu",
) -> int | None:
    """Best-effort estimate using the DeepGEMM 2.6 private API."""
    try:
        import deep_gemm

        return int(
            deep_gemm._C.get_symm_buffer_size_for_mega_moe(
                group_size,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                _MMA_TYPE,
                activation,
                _NUM_SHARED_EXPERTS,
            )[0]
        )
    except Exception:
        return None


def _get_or_create_mega_se_buf(
    group,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    activation: str,
):
    """Collectively allocate/cache the expanded Mega-SE symmetric buffer."""
    import deep_gemm

    key = (
        id(group),
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        _NUM_SHARED_EXPERTS,
        _MMA_TYPE,
        activation,
    )
    try:
        buf = _MEGA_SE_BUF_CACHE[key]
    except KeyError:
        buf = None
    if buf is not None:
        return buf
    try:
        group_size = int(group.size())
    except Exception:
        group_size = 0
    estimated_bytes = (
        estimate_mega_moe_se_symm_buffer_bytes(
            group_size=group_size,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            activation=activation,
        )
        if group_size > 0
        else None
    )
    buf = deep_gemm.get_symm_buffer_for_mega_moe(
        group=group,
        num_experts=num_experts,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_topk=num_topk,
        hidden=hidden,
        intermediate_hidden=intermediate_hidden,
        num_shared_experts=_NUM_SHARED_EXPERTS,
        mma_type=_MMA_TYPE,
        activation=activation,
    )
    try:
        shared_sf = buf.shared_l1_acts_sf
    except AttributeError:
        shared_sf = None
    if shared_sf is None:
        raise RuntimeError(
            "DeepGEMM returned a Mega-SE buffer without shared_l1_acts_sf"
        )
    actual_bytes = None
    try:
        actual_bytes = int(buf.buffer.numel() * buf.buffer.element_size())
    except Exception:
        pass
    details = (
        group_size,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
    )
    if actual_bytes is not None and estimated_bytes is not None:
        logging.info(
            "[DSV4 MegaMoE-SE] allocated symm buffer: group_size=%d num_experts=%d max_tokens_per_rank=%d topk=%d hidden=%d intermediate=%d shared=1 actual=%.3f GiB estimated=%.3f GiB",
            *details,
            actual_bytes / 1024**3,
            estimated_bytes / 1024**3,
        )
    elif actual_bytes is not None:
        logging.info(
            "[DSV4 MegaMoE-SE] allocated symm buffer: group_size=%d num_experts=%d max_tokens_per_rank=%d topk=%d hidden=%d intermediate=%d shared=1 actual=%.3f GiB",
            *details,
            actual_bytes / 1024**3,
        )
    elif estimated_bytes is not None:
        logging.info(
            "[DSV4 MegaMoE-SE] allocated symm buffer: group_size=%d num_experts=%d max_tokens_per_rank=%d topk=%d hidden=%d intermediate=%d shared=1 actual=unavailable estimated=%.3f GiB",
            *details,
            estimated_bytes / 1024**3,
        )
    _MEGA_SE_BUF_CACHE[key] = buf
    return buf


def _get_or_create_mega_se_output(
    capacity: int, hidden: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Return a stable BF16 output allocation dedicated to the SE path."""
    key = (device, hidden, dtype)
    if key in _MEGA_SE_OUTPUT_CACHE:
        cached = _MEGA_SE_OUTPUT_CACHE[key]
        if cached.size(0) >= capacity:
            return cached
    cached = torch.empty((max(capacity, 1), hidden), dtype=dtype, device=device)
    _MEGA_SE_OUTPUT_CACHE[key] = cached
    return cached


def _signature_has(callable_obj, required: tuple[str, ...]) -> str | None:
    try:
        parameters = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError) as exc:
        return f"cannot inspect DeepGEMM API signature: {exc}"
    missing = [name for name in required if name not in parameters]
    if missing:
        return f"DeepGEMM API is missing parameters: {missing}"
    return None


def mega_moe_se_shared_recipe_kwargs(
    kernel, shared_recipe: tuple[int, int, int]
) -> dict:
    """Resolve the shared-weight API once, before warmup or graph capture.

    DeepGEMM's standard API uses fixed per-row K32 shared-weight scales. The
    extended API also accepts block-128 scales through ``shared_recipe``.
    Omitting that argument is valid only for the native K32 layout.
    """
    if shared_recipe not in ((1, 1, 32), (1, 128, 128)):
        raise ValueError(f"Unsupported MegaMoE-SE shared recipe {shared_recipe}")
    if "shared_recipe" in inspect.signature(kernel).parameters:
        return {"shared_recipe": shared_recipe}
    if shared_recipe == (1, 1, 32):
        return {}
    raise RuntimeError(
        "MegaMoE-SE shared block-128 weights require the DeepGEMM "
        "shared_recipe parameter; the installed API only supports K32"
    )


def _mega_moe_se_unavailable_reason(shared_fp8_block_size: int = 128) -> str | None:
    """Return ``None`` only when the installed Mega API supports fused SE."""
    base = _mega_moe_unavailable_reason()
    if base is not None:
        return base
    if os.environ.get("DSV4_USE_MEGA_MOE", "1") == "0":
        return "DSV4_USE_MEGA_MOE=0 disables the Mega MoE family"
    try:
        import deep_gemm

        reason = _signature_has(
            deep_gemm.fp8_fp4_mega_moe,
            ("shared_l1_weights", "shared_l2_weights"),
        )
        if reason is not None:
            return reason
        recipes = {32: (1, 1, 32), 128: (1, 128, 128)}
        if shared_fp8_block_size not in recipes:
            return f"Unsupported MegaMoE-SE shared block size {shared_fp8_block_size}"
        shared_recipe = recipes[shared_fp8_block_size]
        mega_moe_se_shared_recipe_kwargs(deep_gemm.fp8_fp4_mega_moe, shared_recipe)
        reason = _signature_has(
            deep_gemm.get_symm_buffer_for_mega_moe, ("num_shared_experts",)
        )
        if reason is not None:
            return reason
        try:
            deep_gemm.get_block_m_for_mega_moe
        except AttributeError:
            return "deep_gemm.get_block_m_for_mega_moe is missing"
        try:
            deep_gemm.transform_weights_for_mega_moe
        except AttributeError:
            return "deep_gemm.transform_weights_for_mega_moe is missing"
        try:
            deep_gemm.transform_sf_into_required_layout
        except AttributeError:
            return "deep_gemm.transform_sf_into_required_layout is missing"
    except Exception as exc:
        return f"failed to inspect DeepGEMM Mega-SE capability: {exc}"
    return None


def _mega_moe_se_available(shared_fp8_block_size: int = 128) -> bool:
    return _mega_moe_se_unavailable_reason(shared_fp8_block_size) is None


def _mega_moe_se_enabled(shared_fp8_block_size: int = 128) -> bool:
    return mega_moe_se_requested() and _mega_moe_se_available(shared_fp8_block_size)


def _mega_moe_se_disabled_or_unavailable_reason(
    shared_fp8_block_size: int = 128,
) -> str:
    if not mega_moe_se_requested():
        return f"{_USE_MEGA_MOE_SE_ENV} is not set to 1"
    return (
        _mega_moe_se_unavailable_reason(shared_fp8_block_size)
        or "unknown Mega MoE fused-SE availability failure"
    )
