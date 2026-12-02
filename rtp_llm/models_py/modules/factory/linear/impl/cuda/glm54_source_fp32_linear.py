"""Formal GLM5.4 block-FP8 linear using the original FP32 scales."""

import torch

from rtp_llm.models_py.modules.factory.linear import LinearBase


class CudaGlm54SourceFp32Linear(LinearBase):
    @classmethod
    def can_handle(
        cls, quant_config, weight, weight_scales, hw_kernel_config=None,
        weight_scale_2=None, input_scale=None,
    ):
        return (
            getattr(quant_config, "glm54_source_fp32_linear", False)
            and weight.is_cuda
            and weight.dtype == torch.float8_e4m3fn
            and weight.ndim == 2
            and weight_scales is not None
            and weight_scales.dtype == torch.float32
            and weight_scale_2 is None
            and input_scale is None
        )

    def __init__(
        self, weight, weight_scales=None, input_scales=None, bias=None,
        quant_config=None, weight_scale_2=None,
    ):
        super().__init__(
            weight, weight_scales, input_scales, bias, quant_config, weight_scale_2
        )
        if torch.cuda.get_device_capability(weight.device) != (10, 3):
            raise ValueError("GLM5.4 source-scale FP8 linear requires SM103")
        self.N, self.K = weight.shape
        if (
            self.N <= 0
            or self.K < 256
            or self.K % 128
            or weight_scales is None
            or weight_scales.shape != ((self.N + 127) // 128, self.K // 128)
            or weight_scales.device != weight.device
            or not weight.is_contiguous()
            or not weight_scales.is_contiguous()
        ):
            raise ValueError(
                "GLM5.4 source-scale FP8 requires a contiguous block grid "
                "with activation width at least 256"
            )
        self.weight = weight
        self.weight_scales = weight_scales
        self.bias = bias

    @torch.inference_mode()
    def forward(self, input, out=None, input_scales=None):
        if input_scales is not None or input.dtype != torch.bfloat16:
            raise ValueError("GLM5.4 source-scale FP8 linear expects unquantized BF16 input")
        from rtp_llm.models_py.triton_kernels.common.glm54_fp8_linear import (
            glm54_source_fp32_linear,
        )

        return glm54_source_fp32_linear(
            input, self.weight, self.weight_scales, out=out, bias=self.bias
        )
