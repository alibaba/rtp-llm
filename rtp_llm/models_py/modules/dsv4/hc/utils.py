"""Small shape helpers shared by DSV4 HC implementations."""

from __future__ import annotations

import types
from typing import Any

import torch


def is_unpatched_method(obj: Any, cls_attr: Any, obj_attr: Any) -> bool:
    if obj_attr is cls_attr:
        return True
    return (
        type(cls_attr) is types.FunctionType
        and types.MethodType(cls_attr, obj) == obj_attr
    )


def is_unpatched_rmsnorm(norm: Any, *, check_module: bool = False) -> bool:
    try:
        from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm
    except ImportError:
        return False
    if type(norm) is not RMSNorm:
        return False
    if (
        check_module
        and RMSNorm.__module__ != "rtp_llm.models_py.modules.base.cuda.norm"
    ):
        return False
    return is_unpatched_method(norm, RMSNorm.forward, norm.forward)


def is_unpatched_tilelang_unit(
    unit: Any, method: str, tilelang_cls: type, base_cls: type
) -> bool:
    if type(unit) is not tilelang_cls:
        return False
    if method == "pre":
        return (
            unit._pre_impl_prefill_fast is None
            and is_unpatched_method(unit, base_cls.pre, unit.pre)
            and is_unpatched_method(unit, tilelang_cls._pre_impl, unit._pre_impl)
        )
    if method == "post":
        return (
            unit._post_impl_prefill_fast is None
            and is_unpatched_method(unit, base_cls.post, unit.post)
            and is_unpatched_method(unit, tilelang_cls._post_impl, unit._post_impl)
        )
    raise ValueError(f"unsupported HC method {method!r}")


def maybe_squeeze_hc_1d(t: torch.Tensor) -> torch.Tensor:
    return t.squeeze(-1) if t.dim() == 2 and t.shape[-1] == 1 else t


def wrap_hc_batch(
    t: torch.Tensor, batched_dims: int, *, name: str
) -> tuple[torch.Tensor, bool]:
    assert batched_dims in (3, 4), f"{name}: unsupported batched_dims={batched_dims}"
    if t.dim() == batched_dims - 1:
        return t.unsqueeze(0), True
    assert (
        t.dim() == batched_dims
    ), f"{name}: expected rank {batched_dims - 1} or {batched_dims}, got shape={tuple(t.shape)}"
    return t, False


def squeeze_hc_batch(t: torch.Tensor, wrapped: bool, *, name: str) -> torch.Tensor:
    if not wrapped:
        return t
    assert t.dim() >= 1 and int(t.shape[0]) == 1, (
        f"{name}: expected synthetic leading batch of size 1 before squeeze, "
        f"got shape={tuple(t.shape)}"
    )
    return t.squeeze(0)
