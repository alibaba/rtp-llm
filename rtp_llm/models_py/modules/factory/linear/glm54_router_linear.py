"""GLM Loop routing preserves FP32 logits before sigmoid and expert selection."""

import torch
from torch import nn
from torch.nn import functional as F

_MM_OUT_DTYPE = hasattr(torch.ops.aten.mm, "dtype")


class Glm54RouterLinear(nn.Module):
    def __init__(self, weight, bias=None):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)

    def forward(self, inputs):
        if (
            _MM_OUT_DTYPE
            and inputs.is_cuda
            and torch.version.hip is None
            and inputs.dtype in (torch.float16, torch.bfloat16)
            and self.weight.dtype == inputs.dtype
        ):
            # Accumulate and retain FP32; casting an already rounded BF16
            # projection changes expert choices near the Top-K boundary.
            logits = torch.mm(inputs, self.weight.T, out_dtype=torch.float32)
            if self.bias is not None:
                logits = logits + self.bias.float()
            return logits
        return F.linear(
            inputs.float(),
            self.weight.float(),
            self.bias.float() if self.bias is not None else None,
        )
