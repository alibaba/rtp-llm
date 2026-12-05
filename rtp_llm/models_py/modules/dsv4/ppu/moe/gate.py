"""PPU routing arithmetic over the shared gate weight and payload contract."""

from functools import partial
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import (
    _GATE_FUSED_OK,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import (
    Gate as BaseGate,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import (
    _select_routes_with_nonfinite_fallback,
    fused_sqrtsoftplus_gate,
    fused_sqrtsoftplus_hash_gate,
)
from rtp_llm.utils.model_weight import W


def _use_fused_gate(score_func: str, x_size_0: int, topk: int, *, enabled=None) -> bool:
    """Return whether the fused router-gate Triton kernel applies."""
    if (
        enabled is False
        or score_func != "sqrtsoftplus"
        or x_size_0 == 0
        or not 1 <= topk <= 32
    ):
        return False
    if not _GATE_FUSED_OK or fused_sqrtsoftplus_gate is None:
        raise RuntimeError("The fused MoE gate is enabled by default but unavailable")
    return True


class Gate(BaseGate):
    def __init__(self, *args, linear=None, fp32_gemm=None, fused_gate=None, **kwargs):
        super().__init__(
            *args,
            fp32_gemm=False if fp32_gemm is None else bool(fp32_gemm),
            fused_gate=True if fused_gate is None else bool(fused_gate),
            **kwargs,
        )
        self._bf16_fp32_linear = F.linear if linear is None else linear

    def _bf16_scores(self, x: torch.Tensor) -> torch.Tensor:
        xb = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        return self._bf16_fp32_linear(xb, self._weight_bf16())

    def can_prepare_gate_payload(
        self, x: torch.Tensor, input_ids: Optional[torch.Tensor] = None
    ) -> bool:
        if (
            x.size(0) == 0
            or self._fp32_gemm
            or not _use_fused_gate(
                self.score_func, x.size(0), self.topk, enabled=self._fused_gate
            )
        ):
            return False
        if self.hash and input_ids is None:
            raise ValueError("hash-routed MoE requires input_ids")
        return True

    def forward(
        self,
        x: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        *,
        include_route_scale: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.size(0) == 0:
            return x.new_zeros((0, self.topk), dtype=torch.float32), x.new_zeros(
                (0, self.topk), dtype=torch.long
            )
        scale = float(self.route_scale) if include_route_scale else 1.0
        use_fused = _use_fused_gate(
            self.score_func, x.size(0), self.topk, enabled=self._fused_gate
        )
        if self._fp32_gemm:
            scores = F.linear(x.float(), self.weight.float())
        else:
            scores = self._bf16_scores(x)
            if self.hash and self.fuse_hash_gate and use_fused:
                assert input_ids is not None
                return fused_sqrtsoftplus_hash_gate(
                    scores.contiguous(),
                    input_ids.reshape(-1).contiguous(),
                    self.tid2eid.contiguous(),
                    route_scale=scale,
                    norm_eps=1e-12,
                )
            scores = scores.float()
        if not self.hash and self.bias is not None and use_fused:
            return fused_sqrtsoftplus_gate(
                scores.contiguous(),
                self.bias.contiguous(),
                topk=self.topk,
                route_scale=scale,
                norm_eps=1e-12,
            )
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        original = scores if self.bias is None else scores
        ranked = scores if self.bias is None else scores + self.bias
        idx = self.tid2eid[input_ids].long() if self.hash else None
        return _select_routes_with_nonfinite_fallback(
            original, ranked, self.topk, scale, self.score_func != "softmax", idx
        )


class PpuGate(Gate):
    def __init__(
        self, *args, layer_weights, platform_provider, fuse_padding=False, **kwargs
    ):
        if platform_provider is None:
            raise ValueError("PPU Gate requires an instance-owned operator adapter")
        keys = {
            W.v4_router_w: W.moe_gate,
            W.v4_router_bias: W.moe_gate_bias,
            W.v4_router_tid2eid: W.moe_gate_tid2eid,
        }
        opts = platform_provider.execution_options
        super().__init__(
            *args,
            layer_weights={
                dst: layer_weights[s] for s, dst in keys.items() if s in layer_weights
            },
            linear=partial(platform_provider.run_bf16_fp32_linear, F.linear),
            fp32_gemm=(opts["DSV4_GATE_FP32"] if "DSV4_GATE_FP32" in opts else "0")
            == "1",
            fused_gate=(opts["DSV4_GATE_FUSED"] if "DSV4_GATE_FUSED" in opts else "1")
            != "0",
            **kwargs,
        )
        self._fuse_padding = bool(fuse_padding)

    def forward(self, x, input_ids=None, *, include_route_scale=True):
        out = self._fused_forward(x, input_ids, include_route_scale, None)
        return (
            out
            if out is not None
            else super().forward(x, input_ids, include_route_scale=include_route_scale)
        )

    def forward_with_mask(self, x, input_ids, active_token_mask):
        out = self._fused_forward(x, input_ids, True, active_token_mask)
        return (
            (*out, None)
            if out is not None
            else (*super().forward(x, input_ids), active_token_mask)
        )

    def _fused_forward(self, x, input_ids, include_route_scale, active_token_mask):
        if not (
            self._fuse_padding
            and not (self.hash and self.fuse_hash_gate)
            and not self._fp32_gemm
            and self._fused_gate
            and self.score_func == "sqrtsoftplus"
            and (self.hash or self.bias is not None)
            and 1 <= self.topk <= 16
            and x.is_cuda
            and x.shape[0]
        ):
            return None
        from rtp_llm.models_py.kernels.ppu.moe.ppu_gate_padding import gate_with_padding

        scores, scale = self._bf16_scores(x).float(), (
            float(self.route_scale) if include_route_scale else 1.0
        )
        if self.hash:
            from rtp_llm.models_py.kernels.ppu.moe.ppu_hash_gate import (
                hash_gate_with_padding,
                is_supported,
            )

            if not is_supported(scores, input_ids, self.tid2eid):
                return None
            return hash_gate_with_padding(
                scores,
                input_ids,
                self.tid2eid,
                scale,
                active_token_mask=active_token_mask,
            )
        return gate_with_padding(
            scores.contiguous(),
            self.bias.contiguous(),
            self.topk,
            scale,
            active_token_mask=active_token_mask,
        )
