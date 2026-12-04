"""Formal GLM5.4 block-FP8 linear using the original FP32 scales."""

from dataclasses import dataclass

import torch

from rtp_llm.models_py.modules.factory.linear import LinearBase


@dataclass(frozen=True)
class Glm54SourceFp32Input:
    """A forward-local source quantization, never a generic FP8 scale pair.

    Consumers must use the same unchanged activation object. No cross-forward
    cache is retained, including during CUDA Graph capture/replay.
    """

    source: torch.Tensor
    values: torch.Tensor
    scales: torch.Tensor

    @classmethod
    def prepare(cls, activation):
        from rtp_llm.models_py.triton_kernels.common.glm54_fp8_linear import (
            quantize_glm54_source_fp32,
        )

        values, scales = quantize_glm54_source_fp32(activation)
        return cls(activation, values, scales)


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
    def forward(self, input, out=None, input_scales=None, *, source_quantized=None):
        if input_scales is not None or input.dtype != torch.bfloat16:
            raise ValueError("GLM5.4 source-scale FP8 linear expects unquantized BF16 input")
        if source_quantized is not None:
            if out is not None:
                raise ValueError("Shared source quantization does not accept an output override")
            return self.forward_source_quantized(input, source_quantized)
        from rtp_llm.models_py.triton_kernels.common.glm54_fp8_linear import (
            glm54_source_fp32_linear,
        )

        return glm54_source_fp32_linear(
            input, self.weight, self.weight_scales, out=out, bias=self.bias
        )

    @torch.inference_mode()
    def forward_source_quantized(self, activation, prepared):
        if (
            not isinstance(prepared, Glm54SourceFp32Input)
            or prepared.source is not activation
            or activation.dtype != torch.bfloat16
        ):
            raise ValueError("Source quantization must belong to this BF16 activation")
        from rtp_llm.models_py.triton_kernels.common.glm54_fp8_linear import (
            glm54_source_fp32_linear,
        )

        return glm54_source_fp32_linear(
            activation, self.weight, self.weight_scales, bias=self.bias,
            prepared=(prepared.values, prepared.scales),
        )
