"""PPU TileLang HC unit with instance-overridable pre/post operator hooks."""

from __future__ import annotations

import torch

from rtp_llm.models_py.modules.dsv4.hc.mhc_tilelang import tk_mhc_post, tk_mhc_pre
from rtp_llm.models_py.modules.dsv4.hc.tilelang_impl import (  # noqa: F401
    TileLangHCHead,
)
from rtp_llm.models_py.modules.dsv4.hc.tilelang_impl import (
    TileLangHCUnit as _BaseTileLangHCUnit,
)
from rtp_llm.models_py.modules.dsv4.hc.tilelang_impl import (
    _raise_unavailable,
    _require_contiguous,
)
from rtp_llm.models_py.modules.dsv4.hc.utils import squeeze_hc_batch, wrap_hc_batch


class TileLangHCUnit(_BaseTileLangHCUnit):
    _pre_operator = staticmethod(tk_mhc_pre)
    _post_operator = staticmethod(tk_mhc_post)

    def prefill_fast_pre_norm(self, x, norm, *, tp_size, tp_rank):
        return None

    def prefill_fast_pre_norm_quantized(self, x, norm, *, tp_size, tp_rank):
        return None

    def _pre_impl(self, x: torch.Tensor, dbg_tag=None):
        del dbg_tag
        tk_x, wrapped = wrap_hc_batch(x, 4, name="mhc_pre residual")
        tk_x = _require_contiguous(tk_x, name="mhc_pre residual")
        kw = dict(norm_eps=self.norm_eps, pre_eps=self.hc_eps, sinkhorn_eps=self.hc_eps)
        kw.update(sinkhorn_iters=self.hc_sinkhorn_iters, hc_mult=self.hc_mult)
        with torch.inference_mode():
            out = self._pre_operator(tk_x, self.fn, self.scale, self.base, **kw)
        if out is None:
            _raise_unavailable("pre", x, self.hc_mult)
        names = ("mhc_pre y", "mhc_pre post", "mhc_pre comb")
        return tuple(squeeze_hc_batch(t, wrapped, name=n) for t, n in zip(out, names))

    def _post_impl(self, x, residual, post, comb) -> torch.Tensor:
        tk_x, wrapped = wrap_hc_batch(x, 3, name="mhc_post x")
        tk_x = _require_contiguous(tk_x, name="mhc_post x")
        ns = ("mhc_post residual", "mhc_post post", "mhc_post comb")
        tk_r, tk_p, tk_c = (
            _require_contiguous(wrap_hc_batch(t, 4, name=n)[0], name=n)
            for t, n in zip((residual, post, comb), ns)
        )
        with torch.inference_mode():
            # Reuse the dead residual buffer in-place for the output.
            out = self._post_operator(
                tk_x, tk_r, tk_p, tk_c, hc_mult=self.hc_mult, out=tk_r
            )
        if out is None:
            _raise_unavailable("post", residual, self.hc_mult)
        return squeeze_hc_batch(out, wrapped, name="mhc_post output")
