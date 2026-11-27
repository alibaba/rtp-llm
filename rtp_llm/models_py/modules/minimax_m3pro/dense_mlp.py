"""M3Pro dense and shared expert MLP over checkpoint MXFP8 projections."""

import torch
from torch import nn

from rtp_llm.models_py.modules.minimax_m3pro.mxfp8_linear import M3ProMXFP8Linear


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
        gate = self.gate(x).clamp(max=self.limit)
        up = self.up(x).clamp(min=-self.limit, max=self.limit)
        # These checkpoint tensors are currently replicated, not TP-sharded.
        # Accept GenericMoe's interface but never reduce identical full outputs.
        del skip_allreduce
        return self.down(gate * torch.sigmoid(gate * self.alpha) * (up + 1))
