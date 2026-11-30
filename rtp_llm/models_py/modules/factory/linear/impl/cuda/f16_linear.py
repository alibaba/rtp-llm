"""CUDA F16 (non-quantized) Linear implementation."""

from typing import Optional

import torch
from torch.nn import functional as F

from rtp_llm.models_py.modules.factory.linear import LinearBase
from rtp_llm.models_py.utils.arch import get_sm, is_cuda, is_sm90
from rtp_llm.ops import HWKernelConfig

if is_cuda():
    try:
        from rtp_llm.ops.compute_ops import skinny_bf16_gemm as _skinny_bf16_gemm
    except ImportError:
        _skinny_bf16_gemm = None
else:
    _skinny_bf16_gemm = None


class CudaF16Linear(LinearBase):
    """CUDA F16 (non-quantized) Linear"""

    @classmethod
    def can_handle(
        cls,
        quant_config: object,
        weight: torch.Tensor,
        weight_scales: Optional[torch.Tensor],
        hw_kernel_config: Optional["HWKernelConfig"] = None,
        weight_scale_2: Optional[torch.Tensor] = None,
        input_scale: Optional[torch.Tensor] = None,
    ) -> bool:
        if weight_scales is not None:
            return False
        return True

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scales: Optional[torch.Tensor] = None,
        input_scales: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        quant_config: object = None,
        weight_scale_2: Optional[torch.Tensor] = None,
    ):
        super().__init__(
            weight, weight_scales, input_scales, bias, quant_config, weight_scale_2
        )
        self.weight = weight.T
        self.bias = bias
        self._use_skinny_gemm = False

    def enable_skinny_gemm(self) -> None:
        self._use_skinny_gemm = (
            _skinny_bf16_gemm is not None
            and is_cuda()
            and self.bias is None
            and self.weight.is_cuda
            and get_sm(self.weight.device)[0] >= 8
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if (
            self._use_skinny_gemm
            and _skinny_bf16_gemm is not None
            and input.ndim == 2
            and 1 <= input.shape[0] <= 160
            and input.dtype == torch.bfloat16
            and self.weight.dtype == torch.bfloat16
            and input.is_cuda
            and self.weight.is_cuda
            and input.device == self.weight.device
            and 16 <= self.weight.shape[0] <= 128
            and self.weight.shape[0] % 8 == 0
            and input.shape[1] >= 2048
            and input.shape[1] % 64 == 0
            and input.shape[1] == self.weight.shape[1]
            and input.is_contiguous()
            and input.data_ptr() % 16 == 0
            and self.weight.data_ptr() % 16 == 0
            and (
                (self.weight.stride(1) == 1 and self.weight.stride(0) == self.weight.shape[1])
                or (self.weight.stride(0) == 1 and self.weight.stride(1) == self.weight.shape[0])
            )
            and not input.requires_grad
            and not self.weight.requires_grad
        ):
            if is_sm90(self.weight.device):
                return _skinny_bf16_gemm(input, self.weight, 1)
            return _skinny_bf16_gemm(input, self.weight)
        return F.linear(input, self.weight, self.bias)
