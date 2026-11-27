"""M3Pro dense and shared expert MLP over checkpoint MXFP8 projections."""

import os

import torch
import triton
import triton.language as tl
from torch import nn
from triton.language.extra.cuda import libdevice

from rtp_llm.models_py.modules.minimax_m3pro.mxfp8_linear import M3ProMXFP8Linear


_FUSED_DENSE_SWIGLU = os.environ.get("RTP_LLM_M3PRO_FUSED_DENSE_SWIGLU") == "1"


@triton.jit
def _m3pro_dense_swiglu_kernel(
    gate_ptr, up_ptr, out_ptr, n, ALPHA: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = i < n
    gate = tl.load(gate_ptr + i, live, 0).to(tl.float32)
    up = tl.load(up_ptr + i, live, 0).to(tl.float32)

    # Preserve the intermediate BF16 rounding of the eager expression.
    gate = tl.where(gate > LIMIT, LIMIT, gate).to(tl.bfloat16).to(tl.float32)
    up = tl.where(up > LIMIT, LIMIT, up)
    up = tl.where(up < -LIMIT, -LIMIT, up).to(tl.bfloat16).to(tl.float32)
    scaled = (gate * ALPHA).to(tl.bfloat16).to(tl.float32)
    sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-scaled)).to(tl.bfloat16).to(tl.float32)
    activation = (gate * sigmoid).to(tl.bfloat16).to(tl.float32)
    biased_up = (up + 1.0).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + i, activation * biased_up, live)


def _m3pro_dense_swiglu(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    out = torch.empty_like(gate)
    n = gate.numel()
    if n:
        _m3pro_dense_swiglu_kernel[(triton.cdiv(n, 1024),)](
            gate, up, out, n, ALPHA=alpha, LIMIT=limit, BLOCK=1024, enable_fp_fusion=False
        )
    return out


class M3ProDenseMLP(nn.Module):
    def __init__(
        self,
        weights: dict,
        intermediate_size: int,
        alpha: float,
        limit: float,
    ):
        super().__init__()
        if alpha <= 0 or limit <= 0:
            raise ValueError("M3Pro SwiGLU requires positive alpha and limit")
        self.gate = M3ProMXFP8Linear(
            weights["minimax_m3pro.dense_gate_weight"],
            weights["minimax_m3pro.dense_gate_scale"],
        )
        self.up = M3ProMXFP8Linear(
            weights["minimax_m3pro.dense_up_weight"],
            weights["minimax_m3pro.dense_up_scale"],
        )
        self.down = M3ProMXFP8Linear(
            weights["minimax_m3pro.dense_down_weight"],
            weights["minimax_m3pro.dense_down_scale"],
        )
        if (
            self.gate.weight.shape != self.up.weight.shape
            or self.gate.weight.shape[0] != intermediate_size
            or self.down.weight.shape != (self.gate.weight.shape[1], intermediate_size)
        ):
            raise ValueError("M3Pro dense/shared projection dimensions do not match")
        self.alpha = alpha
        self.limit = limit

    def forward(
        self, x: torch.Tensor, skip_allreduce: bool = False
    ) -> torch.Tensor:
        # These checkpoint tensors are currently replicated, not TP-sharded.
        # Accept GenericMoe's interface but never reduce identical full outputs.
        del skip_allreduce
        if _FUSED_DENSE_SWIGLU and x.is_cuda:
            gate = self.gate(x)
            up = self.up(x)
            return self.down(_m3pro_dense_swiglu(gate, up, self.alpha, self.limit))
        gate = self.gate(x).clamp(max=self.limit)
        up = self.up(x).clamp(min=-self.limit, max=self.limit)
        return self.down(gate * torch.sigmoid(gate * self.alpha) * (up + 1))
