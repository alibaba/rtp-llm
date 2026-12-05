"""CUDA FP4 quantized Linear implementation using flashinfer mm_fp4 operator"""

import inspect
import logging
import os
from functools import partial
from typing import NamedTuple, Optional

import flashinfer
import torch

from rtp_llm.models_py.modules.factory.linear import LinearBase

logger = logging.getLogger(__name__)

from rtp_llm.models_py.kernels.cuda.fp4_kernel import cutlass_scaled_fp4_mm_wrapper
from rtp_llm.models_py.utils.arch import get_sm
from rtp_llm.ops import HWKernelConfig


class Fp4Activation(NamedTuple):
    values: torch.Tensor
    block_scales: torch.Tensor
    scale: torch.Tensor


def _uses_rtp_nvfp4(input: torch.Tensor) -> bool:
    return (
        input.is_cuda
        and torch.version.cuda is not None
        and int(torch.version.cuda.split(".")[0]) >= 13
        and get_sm(input.device) in ((10, 0), (10, 3))
    )


def _quantize_with_scale(input: torch.Tensor, inverse_scale: torch.Tensor, **kwargs):
    if _uses_rtp_nvfp4(input):
        from rtp_llm.models_py.triton_kernels.common.nvfp4 import (
            quantize_nvfp4_with_scale,
        )

        return quantize_nvfp4_with_scale(input, inverse_scale)
    # Retain the existing backend for CUDA12/other GPU architectures. K3.1's
    # CUDA13 SM100/SM103 path must never fall back to FlashInfer quantization.
    return flashinfer.fp4_quantize(input, inverse_scale, **kwargs)


class CudaFp4GEMMLinear(LinearBase):
    """CUDA FP4 quantized Linear"""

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
        if weight_scales is None or quant_config is None or weight_scale_2 is None:
            return False
        activation_scheme = quant_config.activation_scheme
        if input_scale is None and activation_scheme != "dynamic":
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
    ):
        super().__init__(
            weight, weight_scales, input_scales, bias, quant_config, weight_scale_2
        )
        # [n, k // 2]
        self.hidden_size = weight.shape[1] * 2  # k
        self.output_size = weight.shape[0]  # n
        self.weight = weight
        self.weight_scales = weight_scales
        self.weight_scale_2 = weight_scale_2
        self.input_scale = input_scales
        self.bias = bias
        self.quant_config = quant_config
        activation_scheme = (
            quant_config.activation_scheme if quant_config is not None else "static"
        )
        self.dynamic_input_scale = activation_scheme == "dynamic"
        self._quantize_kwargs = (
            {"backend": "cute-dsl"}
            if "backend" in inspect.signature(flashinfer.fp4_quantize).parameters
            else {}
        )
        default_backend = (
            "cute-dsl"
            if self._quantize_kwargs and not self.dynamic_input_scale
            else "cutlass"
        )
        self.backend = os.getenv("RTP_LLM_FP4_GEMM_BACKEND", default_backend)
        if self.dynamic_input_scale:
            if self.backend != "cutlass":
                raise ValueError("Dynamic NVFP4 Linear requires the cutlass backend")
        else:
            self.alpha = self.weight_scale_2 * self.input_scale
            self.input_scale_inv = 1 / self.input_scale

    @staticmethod
    def quantize_dynamic(input: torch.Tensor) -> Fp4Activation:
        # One native entry owns calibration and layout handling for all row
        # counts. Prequantized producer inputs bypass this method entirely.
        if (
            _uses_rtp_nvfp4(input)
            and input.dtype == torch.bfloat16
            and input.shape[1] % 64 == 0
        ):
            from rtp_llm.models_py.triton_kernels.common.nvfp4 import (
                quantize_dynamic_nvfp4,
            )

            return quantize_dynamic_nvfp4(input)
        input = input.contiguous()
        # Singleton row slices can be contiguous with a misaligned storage offset.
        if input.data_ptr() % 16:
            input = input.clone(memory_format=torch.contiguous_format)
        scale = input.abs().amax().float().clamp_min(1e-8).reshape(1) / (6.0 * 448.0)
        values, block_scales = _quantize_with_scale(input, scale.reciprocal())
        return Fp4Activation(values, block_scales, scale)

    def prepare_quantized_gemms(self, activation: Fp4Activation, out, *, num_streams):
        """Reuse the CUTLASS dispatch for same-shape shards, with one workspace per stream."""
        from flashinfer.gemm import gemm_base

        from rtp_llm.models_py.kernels.cuda.fp4_kernel.flashinfer_dual_scale import (
            select_runner,
        )

        if not self.dynamic_input_scale or self.bias is not None:
            raise ValueError(
                "Prepared NVFP4 GEMMs require a dynamic projection without bias"
            )
        if _uses_rtp_nvfp4(activation.values):
            from rtp_llm.models_py.kernels.cuda.nvfp4_gemm_sm103_splitk import (
                can_run_nvfp4_splitk,
                run_nvfp4_splitk_gemm,
            )

            if can_run_nvfp4_splitk(
                activation.values,
                self.weight,
                activation.block_scales,
                self.weight_scales,
                activation.scale,
                self.weight_scale_2,
                out,
            ):
                def launch_splitk(a, target):
                    res = run_nvfp4_splitk_gemm(
                        a.values,
                        self.weight,
                        a.block_scales,
                        self.weight_scales,
                        a.scale,
                        self.weight_scale_2,
                        target,
                    )
                    if res is not None:
                        return res
                    return self._dynamic_gemm(a, target)

                return tuple(launch_splitk for _ in range(num_streams))
        device = activation.values.device
        workspaces = [
            torch.empty(
                gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device=device
            )
            for _ in range(num_streams)
        ]

        def operands(a, target, workspace):
            return [
                a.values,
                self.weight,
                a.block_scales,
                self.weight_scales,
                a.scale,
                torch.bfloat16,
                target,
                16,
                True,
                workspace,
                self.weight_scale_2,
            ]

        runner, tactic = select_runner(
            operands(activation, out, workspaces[0]),
            row_scale=activation.scale.numel() != 1,
        )

        def launch(a, target, *, workspace):
            runner(inputs=operands(a, target, workspace), tactic=tactic)
            return target

        return tuple(partial(launch, workspace=workspace) for workspace in workspaces)

    def forward_quantized(self, activation: Fp4Activation, *, out=None, gemm=None):
        return self(activation, out=out, gemm=gemm)

    def _dynamic_gemm(self, activation: Fp4Activation, out, gemm=None):
        values, block_scales, scale = activation
        if (
            not self.dynamic_input_scale
            or values.ndim != 2
            or values.shape[1] * 2 != self.hidden_size
            or values.dtype != torch.uint8
            or scale.shape not in ((1,), (values.shape[0],))
            or scale.dtype != torch.float32
            or not scale.is_contiguous()
            or scale.device != values.device
        ):
            raise ValueError(
                "Prequantized NVFP4 GEMM requires packed values and scalar or row FP32 scales"
            )
        shape = (values.shape[0], self.output_size)
        if out is not None and (
            out.shape != shape
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
            or out.device != values.device
            or self.bias is not None
        ):
            raise ValueError(
                "Preallocated NVFP4 output requires contiguous BF16 and no bias"
            )
        if not values.shape[0]:
            return (
                out
                if out is not None
                else values.new_empty(shape, dtype=torch.bfloat16)
            )
        if gemm is not None:
            if out is None:
                raise ValueError("Prepared NVFP4 GEMM requires a caller-owned output")
            return gemm(activation, out)
        from flashinfer.gemm import gemm_base
        from flashinfer.utils import _get_stream_cache_buf

        from rtp_llm.models_py.kernels.cuda.fp4_kernel.flashinfer_dual_scale import (
            select_runner,
        )

        if out is None:
            out = values.new_empty(shape, dtype=torch.bfloat16)
        if _uses_rtp_nvfp4(values):
            from rtp_llm.models_py.kernels.cuda.nvfp4_gemm_sm103_splitk import (
                run_nvfp4_splitk_gemm,
            )

            fast_out = run_nvfp4_splitk_gemm(
                values,
                self.weight,
                block_scales,
                self.weight_scales,
                scale,
                self.weight_scale_2,
                out,
            )
            if fast_out is not None:
                return (
                    fast_out
                    if self.bias is None
                    else fast_out + self.bias.to(fast_out.dtype)
                )
        workspace = _get_stream_cache_buf(
            "rtp_nvfp4_workspace", gemm_base.DEFAULT_WORKSPACE_SIZE, values.device
        )
        inputs = [
            values,
            self.weight,
            block_scales,
            self.weight_scales,
            scale,
            torch.bfloat16,
            out,
            16,
            True,
            workspace,
            self.weight_scale_2,
        ]
        runner, tactic = select_runner(inputs, row_scale=scale.numel() != 1)
        output = runner(inputs=inputs, tactic=tactic)
        return output if self.bias is None else output + self.bias.to(output.dtype)

    def forward(
        self, input: torch.Tensor | Fp4Activation, *, out=None, gemm=None
    ) -> torch.Tensor:
        if type(input) is Fp4Activation:
            return self._dynamic_gemm(input, out, gemm)
        if out is not None or gemm is not None:
            raise ValueError(
                "A preallocated output or prepared GEMM requires prequantized NVFP4 input"
            )
        if self.dynamic_input_scale and (
            input.ndim != 2 or input.shape[1] != self.hidden_size
        ):
            raise ValueError(
                f"Dynamic FP4 GEMM expects [M,{self.hidden_size}], got {tuple(input.shape)}"
            )
        # Get input dimensions
        input_m = input.shape[0]
        output_n = self.output_size
        output_dtype = torch.bfloat16 if self.dynamic_input_scale else input.dtype
        output_shape = [input_m, output_n]

        # Check input dtype - accept BF16 and FP16
        if input.dtype not in (torch.bfloat16, torch.float16):
            error_msg = (
                f"CudaFp4GEMMLinear accepts bfloat16 and float16 input, but got {input.dtype}. "
                "Please convert input to bfloat16 or float16 before calling CudaFp4GEMMLinear."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        if self.backend == "trtllm" and input.dtype == torch.float16:
            error_msg = (
                "CudaFp4GEMMLinear with trtllm backend only supoorts bfloat16 input, "
                f"but got {input.dtype}. Please convert input to bfloat16 with trtllm backend."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        if self.dynamic_input_scale:
            if input_m == 0:
                return input.new_empty(output_shape, dtype=output_dtype)
            return self._dynamic_gemm(self.quantize_dynamic(input), None)

        input_scale_inv, alpha = self.input_scale_inv, self.alpha

        # Quantize BF16 or FP16 input to (FP4 and interleaved block scale)
        input_fp4, input_scale_interleaved = flashinfer.fp4_quantize(
            input, input_scale_inv, **self._quantize_kwargs
        )
        assert input_fp4.dtype == torch.uint8

        if self.backend == "sgl_cutlass":
            output = cutlass_scaled_fp4_mm_wrapper(
                input_fp4,
                self.weight,
                input_scale_interleaved.view(torch.float8_e4m3fn),
                self.weight_scales.view(torch.float8_e4m3fn),
                self.alpha,
                output_dtype,
            ).view(*output_shape)
        else:
            # Honor the caller's FlashInfer autotune context.
            output = flashinfer.mm_fp4(
                input_fp4,
                self.weight.T,
                input_scale_interleaved,
                self.weight_scales.T,
                alpha,
                output_dtype,
                block_size=16,
                use_nvfp4=True,
                backend=self.backend,
            ).view(*output_shape)

        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output
