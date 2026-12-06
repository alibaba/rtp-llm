"""M890P grouped-MXFP4 routed experts for DSV4."""

from __future__ import annotations

import logging
import math
import os
from typing import Dict

import torch

from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_deepep_fp4 import (
    _eager_swiglu_mxfp4,
    prepare_routed_mxfp4_weights,
)
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_moe_config import PpuMoeConfig as MoeCfg

logger = logging.getLogger(__name__)


class PpuGroupedFP4Strategy(torch.nn.Module):
    """Strict M890P packed-MXFP4 strategy for DSV4."""

    name = "ppu_grouped_fp4"
    route_weight_contract = "post_w2_normalized_then_scale_v1"
    routed_tp_size = 1

    def __init__(
        self,
        cfg: MoeCfg,
        *,
        sglang_moe=None,
        fused_gather=None,
        fused_scale_gather=None,
    ):
        super().__init__()
        self.cfg = cfg
        self.sglang_moe = (
            os.environ.get("DSV4_PPU_SGLANG_MOE", "0") == "1"
            if sglang_moe is None
            else bool(sglang_moe)
        )
        self.inter_local, self._grouped_gemm = 0, None
        self._fused_gather, self._fused_scale_gather = fused_gather, fused_scale_gather

    @classmethod
    def can_handle(cls, cfg: MoeCfg) -> bool:
        from rtp_llm.device.device_type import is_ppu

        if (
            int(cfg.tp_size) <= 0
            or int(cfg.ep_size) <= 0
            or not torch.cuda.is_available()
            or not is_ppu()
        ):
            return False
        try:
            import deep_gemm
        except (ImportError, RuntimeError):
            return False
        return callable(deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_nopad)

    def setup_weights(self, layer_weights: Dict) -> None:
        from rtp_llm.utils.model_weight import W

        tp, ep = int(self.cfg.tp_size), int(self.cfg.ep_size)
        if tp <= 0 or ep <= 0:
            raise RuntimeError(
                "ppu_grouped_fp4 setup requires positive TP and EP sizes"
            )
        if int(self.cfg.n_local_experts) != int(self.cfg.n_routed_experts):
            raise ValueError("Local grouped MXFP4 must bind every routed expert")
        w1 = (
            layer_weights[W.v4_routed_w1_w]
            if W.v4_routed_w1_w in layer_weights
            else None
        )
        if w1 is None or w1.ndim != 3:
            raise ValueError("ppu_grouped_fp4 requires rank-3 packed routed weights")
        dim, inter, full = (
            int(self.cfg.dim),
            int(w1.shape[1]),
            int(self.cfg.moe_inter_dim),
        )
        if dim <= 0 or dim % 512 or inter <= 0 or inter % 64:
            raise ValueError(
                "PPU grouped MXFP4 requires dim%512==0 and inter_local%64==0"
            )
        if inter != full and inter * tp != full:
            raise ValueError(
                "routed intermediate is neither full nor a pure TP preshard"
            )

        import deep_gemm

        gemm = deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_nopad
        if not callable(gemm):
            raise RuntimeError(
                "PPU deep_gemm lacks m_grouped_gemm_fp4_fp4_bf16_nt_nopad"
            )
        bufs = prepare_routed_mxfp4_weights(
            self.cfg, layer_weights, inter_local=inter, require_contiguous=True
        )
        for name, buf in zip(("_ppu_w13", "_ppu_s13", "_ppu_w2", "_ppu_s2"), bufs):
            self.register_buffer(name, buf, persistent=False)
        self.inter_local, self.routed_tp_size, self._grouped_gemm = (
            inter,
            (1 if inter == full else tp),
            gemm,
        )
        if self.cfg.layer_id == 0:
            logger.info(
                "DSV4_PPU_GROUPED_OPERATOR_PATH module=%s sglang=%s",
                deep_gemm.__file__ or deep_gemm.__name__,
                self.sglang_moe,
            )

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        *,
        shared: torch.Tensor | None = None,
        route_scale: float | None = None,
        shared_schedule=None,
    ) -> torch.Tensor:
        if self.inter_local <= 0 or self._grouped_gemm is None:
            raise RuntimeError("ppu_grouped_fp4 weights/GEMM were not bound by setup")
        if (shared is None) != (route_scale is None):
            raise ValueError("shared and route_scale must be provided together")
        if shared is not None and not math.isfinite(float(route_scale)):
            raise ValueError("route_scale must be finite")
        n, d = x.shape
        if n == 0:
            dt = torch.bfloat16 if shared is not None else torch.float32
            return torch.zeros((0, d), dtype=dt, device=x.device)

        from rtp_llm.models_py.kernels.ppu.moe.ppu_moe_exact_gather import (
            gather_and_combine_local_loop_compatible as gather_combine,
        )
        from rtp_llm.models_py.kernels.ppu.moe.ppu_moe_exact_gather import (
            gather_local_loop_compatible as gather_local,
        )
        from rtp_llm.models_py.kernels.ppu.moe.ppu_moe_nopad import (
            compact_mxfp4_routes_nopad,
        )
        from rtp_llm.models_py.kernels.ppu.moe.ppu_mxfp4 import downcast_to_mxfp4

        ids, ss = indices.contiguous(), shared_schedule
        x_fp4, x_sc = downcast_to_mxfp4(x.contiguous())
        c_fp4, c_sc, eids, oidx, ec = compact_mxfp4_routes_nopad(
            x_fp4,
            x_sc,
            ids,
            int(self.cfg.n_local_experts),
            fused_scale_gather=self._fused_scale_gather,
        )
        total, gemm = n * indices.size(1), self._grouped_gemm
        gu = x.new_empty((total, 2 * self.inter_local), dtype=torch.bfloat16)
        if ss is not None:
            ss.before_up()
        gemm((c_fp4, c_sc), (self._ppu_w13, self._ppu_s13), None, gu, eids, ec)
        if ss is not None:
            ss.after_up()
        if self.sglang_moe:
            from rtp_llm.ops.compute_ops import rtp_llm_ops

            lim = float(self.cfg.swiglu_limit)
            h_fp4, h_sc = rtp_llm_ops.ppu_silu_and_mul_post_quant_mxfp4(
                gu, lim if lim > 0 else None
            )
        else:
            h_fp4, h_sc = _eager_swiglu_mxfp4(
                gu, self.inter_local, self.cfg.swiglu_limit
            )
        down = x.new_empty((total, d), dtype=torch.bfloat16)
        if ss is not None:
            ss.before_down()
        gemm((h_fp4, h_sc), (self._ppu_w2, self._ppu_s2), None, down, eids, ec)
        if shared is not None:
            loc = torch.empty_like(shared)
            gather_combine(
                down, ids, weights.contiguous(), oidx, shared, loc, float(route_scale)
            )
            return loc
        out = x.new_empty((n, d), dtype=torch.float32)
        gather_local(
            down, ids, weights.contiguous(), oidx, out, fused=self._fused_gather
        )
        return out


__all__ = ["PpuGroupedFP4Strategy"]
