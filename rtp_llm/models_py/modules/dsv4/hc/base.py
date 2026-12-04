"""Common interfaces for DeepSeek-V4 mHC modules ([T, hc, dim] or [B, S, hc, dim])."""

from __future__ import annotations

from typing import Any, ClassVar, Optional, Tuple

import torch
import torch.nn as nn

from rtp_llm.models_py.modules.dsv4._profiler import record_function_range


def _check_shape(msg: str, t: torch.Tensor, expected: Tuple[int, ...]) -> None:
    if tuple(t.shape) != expected:
        raise ValueError(f"{msg} shape={tuple(t.shape)}, expected {expected}")


class _HCBase(nn.Module):
    def __init__(
        self, fn, base, scale, *, dim: int, hc_mult: int, norm_eps: float, hc_eps: float
    ) -> None:
        super().__init__()
        self.fn, self.base, self.scale = fn, base, scale
        self.dim, self.hc_mult, self.norm_eps, self.hc_eps = (
            dim,
            hc_mult,
            norm_eps,
            hc_eps,
        )

    def _check_residual_shape(self, x: torch.Tensor, arg_name: str) -> Tuple[int, ...]:
        bad = (
            x.dim() not in (3, 4)
            or int(x.shape[-2]) != self.hc_mult
            or int(x.shape[-1]) != self.dim
        )
        if bad:
            raise ValueError(
                f"{type(self).__name__}.{arg_name} expected [*, {self.hc_mult}, {self.dim}], got {tuple(x.shape)}"
            )
        return tuple(int(v) for v in x.shape[:-2])


class HCUnitBase(_HCBase):
    use_fused_hc_pre_norm: ClassVar[bool] = True
    use_mega_mhc: ClassVar[bool] = True
    _pre_impl_prefill_fast: ClassVar[Optional[Any]] = None
    _post_impl_prefill_fast: ClassVar[Optional[Any]] = None

    def __init__(
        self,
        fn: torch.Tensor,
        base: torch.Tensor,
        scale: torch.Tensor,
        *,
        dim: int,
        hc_mult: int,
        hc_sinkhorn_iters: int,
        norm_eps: float,
        hc_eps: float,
        layer_id: int = -1,
        name: str = "",
    ) -> None:
        super().__init__(
            fn, base, scale, dim=dim, hc_mult=hc_mult, norm_eps=norm_eps, hc_eps=hc_eps
        )
        self.hc_sinkhorn_iters, self.layer_id, self.name = (
            hc_sinkhorn_iters,
            layer_id,
            name,
        )
        tag, un = (f"L{layer_id:02d}" if layer_id >= 0 else "Lxx"), (name or "unit")
        self._profile_pre_name = f"dsv4.hc.{tag}.{un}.pre"
        self._profile_post_name = f"dsv4.hc.{tag}.{un}.post"

    def pre(
        self, x: torch.Tensor, dbg_tag: Optional[str] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead, cls = self._check_residual_shape(x, "pre input"), self.__class__.__name__
        with record_function_range(self._profile_pre_name):
            y, post, comb = self._pre_impl(x, dbg_tag=dbg_tag)
        _check_shape(f"{cls}.pre returned y", y, lead + (self.dim,))
        _check_shape(f"{cls}.pre returned post", post, lead + (self.hc_mult, 1))
        _check_shape(
            f"{cls}.pre returned comb", comb, lead + (self.hc_mult, self.hc_mult)
        )
        return y, post, comb

    def _pre_impl(self, x: torch.Tensor, dbg_tag: Optional[str] = None):
        raise NotImplementedError

    def post(self, x, residual, post, comb) -> torch.Tensor:
        lead = self._check_residual_shape(residual, "post residual")
        cls = self.__class__.__name__
        _check_shape(f"{cls}.post expected x", x, lead + (self.dim,))
        _check_shape(f"{cls}.post expected post", post, lead + (self.hc_mult, 1))
        _check_shape(
            f"{cls}.post expected comb", comb, lead + (self.hc_mult, self.hc_mult)
        )
        with record_function_range(self._profile_post_name):
            out = self._post_impl(x, residual, post, comb)
        _check_shape(f"{cls}.post returned", out, tuple(residual.shape))
        return out

    def _post_impl(self, x, residual, post, comb) -> torch.Tensor:
        raise NotImplementedError

    def can_fuse_pre_quant(self, x: Any, norm: Any) -> bool:
        del x, norm
        return False


class HCHeadBase(_HCBase):
    def head(self, x: torch.Tensor) -> torch.Tensor:
        lead = self._check_residual_shape(x, "head input")
        with record_function_range("dsv4.hc.head"):
            out = self._head_impl(x)
        _check_shape(
            f"{self.__class__.__name__}.head returned", out, lead + (self.dim,)
        )
        return out

    def _head_impl(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
