"""CUDA FP4 quantized Linear implementation using flashinfer mm_fp4 operator"""

import inspect
import logging
import os
from typing import Optional

import torch

from rtp_llm.models_py.modules.factory.linear import LinearBase

logger = logging.getLogger(__name__)

from flashinfer import fp4_quantize, mm_fp4

from rtp_llm.models_py.kernels.cuda.fp4_kernel import (
    cutlass_scaled_fp4_mm_wrapper,
    is_fused_nvfp4_quant_available,
    silu_and_mul_scaled_fp4_quant_wrapper,
)
from rtp_llm.models_py.kernels.cuda.fp4_kernel.fp4_kernel import (
    apply_hadamard_16,
    hadamard_16_matrix,
)
from rtp_llm.ops import HWKernelConfig


class CudaFp4GEMMLinear(LinearBase):
    """CUDA FP4 quantized Linear"""

    supports_fused_silu_quant = True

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
        """Check if this strategy can handle the given configuration"""
        if (
            weight_scales is None
            or quant_config is None
            or weight_scale_2 is None
            or input_scale is None
        ):
            return False

        # Check quantization method
        quant_method = quant_config.get_method()
        return quant_method == "modelopt_fp4"

    @torch.inference_mode()
    def __init__(
        self,
        weight: torch.Tensor,
        weight_scales: Optional[torch.Tensor] = None,
        input_scales: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        quant_config: object = None,
        weight_scale_2: Optional[torch.Tensor] = None,
        hadamard_16: bool = False,
    ):
        super().__init__(
            weight, weight_scales, input_scales, bias, quant_config, weight_scale_2
        )
        # [n, k // 2]
        self.hidden_size = weight.shape[1] * 2  # k
        self.output_size = weight.shape[0]  # n
        self.K = self.hidden_size
        self.N = self.output_size
        self.weight = weight
        self.weight_scales = weight_scales
        self.weight_scale_2 = self._normalize_scalar_scale(
            weight_scale_2, weight.device
        )
        self.input_scale = self._normalize_scalar_scale(input_scales, weight.device)
        self.bias = bias
        self.hadamard_16 = False
        self.set_hadamard_16(hadamard_16)
        # CUDA12 pins FlashInfer 0.6.0, which has no quantization backend
        # argument or CuTe GEMM. Resolve this once, outside graph capture.
        self._quantize_kwargs = (
            {"backend": "cute-dsl"}
            if "backend" in inspect.signature(fp4_quantize).parameters
            else {}
        )
        default_backend = "cute-dsl" if self._quantize_kwargs else "cutlass"
        self.backend = os.getenv("RTP_LLM_FP4_GEMM_BACKEND", default_backend)
        self.alpha = (self.weight_scale_2 * self.input_scale).contiguous()
        self.input_scale_inv = (1.0 / self.input_scale).contiguous()

        self._cached_weight_ref: Optional[torch.Tensor] = weight
        self._cached_weight_t: torch.Tensor = weight.T
        self._cached_scales_ref: Optional[torch.Tensor] = weight_scales
        self._cached_scales_t: torch.Tensor = weight_scales.T
        self._cached_bias_ref: Optional[torch.Tensor] = None
        self._cached_bias_dtype: Optional[torch.dtype] = None
        self._cached_bias_tensor: Optional[torch.Tensor] = None

    def set_hadamard_16(self, enabled: bool) -> None:
        self.hadamard_16 = bool(enabled)
        if self.hadamard_16:
            if self.K % 16 != 0:
                raise ValueError(
                    f"CudaFp4GEMMLinear with hadamard_16=True requires K divisible by 16, got {self.K}"
                )
            if self.weight.is_cuda:
                device_str = str(self.weight.device)
                hadamard_16_matrix(device_str, torch.bfloat16)
                hadamard_16_matrix(device_str, torch.float16)

    @staticmethod
    def _normalize_scalar_scale(
        scale: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        if scale.numel() != 1:
            raise ValueError(
                f"Expected scalar/1-element scale tensor, got shape {tuple(scale.shape)}"
            )
        return scale.to(device=device, dtype=torch.float32).reshape(1).contiguous()

    def _get_transposed_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.weight is not self._cached_weight_ref:
            self._cached_weight_ref = self.weight
            self._cached_weight_t = self.weight.T
        if self.weight_scales is not self._cached_scales_ref:
            self._cached_scales_ref = self.weight_scales
            self._cached_scales_t = self.weight_scales.T
        return self._cached_weight_t, self._cached_scales_t

    def _get_bias(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        assert self.bias is not None
        if (
            self._cached_bias_ref is not self.bias
            or self._cached_bias_dtype != dtype
            or self._cached_bias_tensor is None
            or self._cached_bias_tensor.device != device
        ):
            self._cached_bias_ref = self.bias
            self._cached_bias_dtype = dtype
            self._cached_bias_tensor = self.bias.to(device=device, dtype=dtype)
        return self._cached_bias_tensor

    def _validate_output_dtype(self, output_dtype: torch.dtype) -> None:
        if output_dtype not in (torch.bfloat16, torch.float16):
            error_msg = (
                f"CudaFp4GEMMLinear accepts bfloat16 and float16 input, but got {output_dtype}. "
                "Please convert input to bfloat16 or float16 before calling CudaFp4GEMMLinear."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        if self.backend == "trtllm" and output_dtype == torch.float16:
            error_msg = (
                "CudaFp4GEMMLinear with trtllm backend only supoorts bfloat16 input, "
                f"but got {output_dtype}. Please convert input to bfloat16 with trtllm backend."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

    @staticmethod
    def _validate_out_buffer(
        out: Optional[torch.Tensor],
        expected_out_shape: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> None:
        if out is None:
            return
        if tuple(out.shape) != tuple(expected_out_shape):
            raise ValueError(
                f"Expected out shape {expected_out_shape}, got {tuple(out.shape)}"
            )
        if out.dtype != output_dtype:
            raise ValueError(f"Expected out dtype {output_dtype}, got {out.dtype}")
        if not out.is_contiguous():
            raise ValueError("out buffer must be contiguous")

    def _gemm_fp4(
        self,
        input_fp4: torch.Tensor,
        input_scale_interleaved: torch.Tensor,
        output_dtype: torch.dtype,
        out_2d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.backend == "sgl_cutlass":
            output_2d = cutlass_scaled_fp4_mm_wrapper(
                input_fp4,
                self.weight,
                input_scale_interleaved.view(torch.float8_e4m3fn),
                self.weight_scales.view(torch.float8_e4m3fn),
                self.alpha,
                output_dtype,
            )
            if out_2d is not None:
                out_2d.copy_(output_2d)
                output_2d = out_2d
        else:
            # Honor the caller's FlashInfer autotune context.
            weight_t, weight_scales_t = self._get_transposed_weights()
            output_2d = mm_fp4(
                input_fp4,
                weight_t,
                input_scale_interleaved,
                weight_scales_t,
                self.alpha,
                output_dtype,
                block_size=16,
                use_nvfp4=True,
                out=out_2d,
                backend=self.backend,
            )

        if self.bias is not None:
            output_2d.add_(self._get_bias(output_dtype, output_2d.device))
        return output_2d

    def supports_forward_quantized_nvfp4(self, m: int, k: int) -> bool:
        return (
            m > 0 and k == self.hidden_size and self.K % 16 == 0 and self.weight.is_cuda
        )

    def forward_quantized(
        self,
        input_fp4: torch.Tensor,
        input_scales: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        output_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Execute NVFP4 GEMM from caller-quantized FP4 activations and swizzled scales."""
        if input_fp4.dim() != 2 or input_fp4.dtype != torch.uint8:
            raise ValueError(
                f"Expected 2D uint8 quantized input_fp4, got shape={tuple(input_fp4.shape)} dtype={input_fp4.dtype}"
            )
        expected_packed_k = self.hidden_size // 2
        if input_fp4.shape[1] != expected_packed_k:
            raise ValueError(
                f"CudaFp4GEMMLinear expects packed last dim {expected_packed_k}, got {input_fp4.shape[1]}"
            )

        resolved_dtype = (
            output_dtype
            if output_dtype is not None
            else (out.dtype if out is not None else torch.bfloat16)
        )
        self._validate_output_dtype(resolved_dtype)

        input_m = input_fp4.shape[0]
        expected_out_shape = (input_m, self.output_size)
        self._validate_out_buffer(out, expected_out_shape, resolved_dtype)

        if input_m == 0:
            if out is not None:
                return out
            return torch.empty(
                expected_out_shape, dtype=resolved_dtype, device=input_fp4.device
            )

        return self._gemm_fp4(input_fp4, input_scales, resolved_dtype, out_2d=out)

    def forward_silu_and_mul_quantized(
        self, gate_up: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """Fuse SiLU+mul + NVFP4 quantization directly into NVFP4 GEMM."""
        if (
            is_fused_nvfp4_quant_available is None
            or not is_fused_nvfp4_quant_available()
            or not gate_up.is_cuda
            or gate_up.dim() != 2
            or gate_up.shape[1] != 2 * self.hidden_size
            or gate_up.dtype not in (torch.bfloat16, torch.float16)
            or (self.backend == "trtllm" and gate_up.dtype == torch.float16)
            or self.K <= 0
            or self.K % 16 != 0
            or not self.input_scale_inv.is_cuda
            or self.input_scale_inv.device != gate_up.device
        ):
            return None

        if (
            gate_up.stride(1) != 1
            or gate_up.stride(0) % 8 != 0
            or (gate_up.shape[0] > 0 and gate_up.data_ptr() % 16 != 0)
        ):
            gate_up = gate_up.contiguous()

        input_fp4, input_scale_interleaved = silu_and_mul_scaled_fp4_quant_wrapper(
            gate_up, self.input_scale_inv, hadamard_16=self.hadamard_16
        )
        return self.forward_quantized(
            input_fp4,
            input_scale_interleaved,
            out=out,
            output_dtype=gate_up.dtype,
        )

    def forward(
        self, input: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Check input dtype - accept BF16 and FP16
        self._validate_output_dtype(input.dtype)

        input_shape = input.shape
        if input_shape[-1] != self.hidden_size:
            raise ValueError(
                f"CudaFp4GEMMLinear expects last dim {self.hidden_size}, got {input_shape[-1]}"
            )

        output_n = self.output_size
        output_dtype = input.dtype
        expected_out_shape = (*input_shape[:-1], output_n)

        input_2d = input.reshape(-1, self.hidden_size) if input.dim() != 2 else input
        if not input_2d.is_contiguous():
            input_2d = input_2d.contiguous()
        input_m = input_2d.shape[0]

        self._validate_out_buffer(out, expected_out_shape, output_dtype)

        if input_m == 0:
            if out is not None:
                return out
            return torch.empty(
                expected_out_shape, dtype=output_dtype, device=input.device
            )

        out_2d = (
            out.reshape(input_m, output_n)
            if (out is not None and out.dim() != 2)
            else out
        )

        if self.hadamard_16:
            input_2d = apply_hadamard_16(input_2d)

        # Quantize BF16 or FP16 input to (FP4 and interleaved block scale)
        input_fp4, input_scale_interleaved = fp4_quantize(
            input_2d, self.input_scale_inv, **self._quantize_kwargs
        )
        assert input_fp4.dtype == torch.uint8

        output_2d = self._gemm_fp4(
            input_fp4, input_scale_interleaved, output_dtype, out_2d=out_2d
        )

        if len(input_shape) != 2:
            return output_2d.reshape(expected_out_shape)
        return output_2d
