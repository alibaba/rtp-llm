"""CUDA FP8 GEMM wrapper that dispatches between flashinfer and DeepGEMM."""

from typing import Optional

import torch

from rtp_llm.models_py.modules.factory.linear import LinearBase
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
    CudaFp8DeepGEMMLinear,
    _fused_silu_mul_quant_fp8_op,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_flashinfer_linear import (
    CudaFp8FlashinferLinear,
    _get_dummy_workspace as _get_fi_dummy_workspace,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_sm90_lmhead_splitk import (
    init_sm90_lmhead_splitk_config,
    try_forward_sm90_lmhead_splitk,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_sm90_smallm_splitk import (
    try_forward_sm90_smallm,
)
from rtp_llm.models_py.utils.arch import is_sm90
from rtp_llm.ops import HWKernelConfig


class CudaFp8GEMMLinear(LinearBase):
    """CUDA FP8 GEMM wrapper."""

    FLASHINFER_M_THRESHOLD = CudaFp8FlashinferLinear.FLASHINFER_M_THRESHOLD
    supports_fused_silu_quant = True
    supports_quantized_forward = True
    N: int = 0
    K: int = 0
    _flashinfer_m_threshold: int = 0
    _smallm_sm_count: Optional[int] = None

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
        if weight_scales is None or quant_config is None:
            return False
        if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            return False
        method = quant_config.get_method()
        if method == "FP8_PER_BLOCK":
            return True
        if (
            method in ("modelopt_fp4", "W4A8_MXFP4")
            and quant_config.hybrid_attn_quant_method == "FP8_PER_BLOCK"
            and weight_scale_2 is None
            and input_scale is None
        ):
            return True
        return False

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
        self._deepgemm_linear = CudaFp8DeepGEMMLinear(
            weight=weight,
            weight_scales=weight_scales,
            input_scales=input_scales,
            bias=bias,
            quant_config=quant_config,
            weight_scale_2=weight_scale_2,
        )
        self._flashinfer_linear = self._create_flashinfer_backend(
            weight=weight,
            weight_scales=weight_scales,
            input_scales=input_scales,
            bias=bias,
            quant_config=quant_config,
            weight_scale_2=weight_scale_2,
        )

        self.weight = self._deepgemm_linear.weight
        self.weight_scales = self._deepgemm_linear.weight_scales
        self.input_scales = input_scales
        self.bias = self._deepgemm_linear.bias
        self.K = self._deepgemm_linear.K
        self.N = self._deepgemm_linear.N
        self.scale_ue8m0 = self._deepgemm_linear.scale_ue8m0
        self.cached_scales = self._deepgemm_linear.cached_scales
        self.cached_scales_max_len = self._deepgemm_linear.cached_scales_max_len
        self._lmhead_splitk_config = init_sm90_lmhead_splitk_config(
            self.weight, self.weight_scales, self.N, self.K, self.scale_ue8m0
        )
        self._flashinfer_m_threshold = (
            (32 if self.N >= 32768 else (65 if self.N >= 8192 else 129))
            if is_sm90()
            else self.FLASHINFER_M_THRESHOLD
        )
        self._smallm_sm_count = None

    def _create_flashinfer_backend(
        self,
        weight: torch.Tensor,
        weight_scales: Optional[torch.Tensor],
        input_scales: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        quant_config: object,
        weight_scale_2: Optional[torch.Tensor],
    ) -> Optional[CudaFp8FlashinferLinear]:
        if not CudaFp8FlashinferLinear.can_handle(
            quant_config, weight, weight_scales, None, weight_scale_2, input_scales
        ):
            return None
        return CudaFp8FlashinferLinear(
            weight=weight,
            weight_scales=weight_scales,
            input_scales=input_scales,
            bias=bias,
            quant_config=quant_config,
            weight_scale_2=weight_scale_2,
        )

    def maybe_cache_quant_scale(self, max_len: int) -> None:
        self._deepgemm_linear.maybe_cache_quant_scale(max_len)
        self.cached_scales = self._deepgemm_linear.cached_scales
        self.cached_scales_max_len = self._deepgemm_linear.cached_scales_max_len

    def _should_use_flashinfer(self, input: torch.Tensor) -> bool:
        if self._flashinfer_linear is None or input.dim() != 2:
            return False
        m, k = input.shape
        if m >= self._flashinfer_m_threshold or k != self.K:
            return False
        if input.dtype == torch.bfloat16:
            return True
        return bool(
            input.dtype == torch.float8_e4m3fn
            and self.input_scales is not None
            and self.input_scales.dtype == torch.float32
        )

    def _can_use_flashinfer_quantized(self, x: torch.Tensor, x_scales: Optional[torch.Tensor], out: Optional[torch.Tensor]) -> bool:
        return bool(
            out is None and x_scales is not None and self._flashinfer_linear is not None and not self.scale_ue8m0
            and x.dim() == 2 and x.shape[0] < self._flashinfer_m_threshold and x.shape[1] == self.K
            and x.dtype == torch.float8_e4m3fn and x_scales.dtype == torch.float32
        )

    def forward(
        self,
        input: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        input_scales: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        is_gemm = type(self) is CudaFp8GEMMLinear
        if is_gemm:
            res = try_forward_sm90_smallm(self, input, out, input_scales, _get_fi_dummy_workspace)
            if res is not None:
                return res
            if self._can_use_flashinfer_quantized(input, input_scales, out):
                return self._flashinfer_linear.forward_quantized(input, input_scales)
        if out is not None or input_scales is not None or not self._should_use_flashinfer(input):
            if is_gemm:
                res = try_forward_sm90_lmhead_splitk(self, input, out=out, input_scales=input_scales)
                if res is not None:
                    return res
            if out is None and input_scales is None:
                return self._deepgemm_linear(input)
            return self._deepgemm_linear(input, out=out, input_scales=input_scales)
        return self._flashinfer_linear(input)

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return bool(self.scale_ue8m0 and k == self.K and (self._flashinfer_linear is None or m >= self._flashinfer_m_threshold))

    def supports_forward_quantized_fp32(self, m: int, k: int) -> bool:
        return bool(not self.scale_ue8m0 and m > 0 and k == self.K and self.weight_scales.dtype == torch.float32)

    def quantize_input(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._deepgemm_linear.quantize_input(input)

    def forward_quantized(self, input_fp8: torch.Tensor, input_scales: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if type(self) is CudaFp8GEMMLinear and input_fp8.dtype == torch.float8_e4m3fn:
            res = try_forward_sm90_smallm(self, input_fp8, out, input_scales, _get_fi_dummy_workspace)
            if res is not None:
                return res
        if self._can_use_flashinfer_quantized(input_fp8, input_scales, out):
            return self._flashinfer_linear.forward_quantized(input_fp8, input_scales)
        if input_fp8.dtype == torch.float8_e4m3fn:
            res = try_forward_sm90_lmhead_splitk(self, input_fp8, out=out, input_scales=input_scales)
            if res is not None:
                return res
        return self._deepgemm_linear.forward_quantized(input_fp8, input_scales, out=out)

    def forward_silu_and_mul_quantized(self, gate_up: torch.Tensor) -> Optional[torch.Tensor]:
        if gate_up.dim() != 2 or gate_up.shape[1] != 2 * self.K:
            return None
        if (
            _fused_silu_mul_quant_fp8_op is not None
            and not self.scale_ue8m0
            and self.weight_scales is not None
            and self.weight_scales.dtype == torch.float32
            and is_sm90()
            and gate_up.is_cuda
            and gate_up.dtype == torch.bfloat16
            and gate_up.is_contiguous()
            and self.K % 128 == 0
            and (gate_up.shape[0] == 0 or gate_up.data_ptr() % 16 == 0)
            and ((gate_up.shape[0] <= 160 and self.N < 32768) or self._should_use_flashinfer(gate_up[:, : self.K]))
        ):
            if gate_up.shape[0] == 0:
                return torch.empty(0, self.N, dtype=torch.bfloat16, device=gate_up.device)
            input_fp8, input_scales = _fused_silu_mul_quant_fp8_op(gate_up, 1e-4, False)
            return self.forward_quantized(input_fp8, input_scales)
        if self._should_use_flashinfer(gate_up[:, : self.K]):
            return None
        return self._deepgemm_linear.forward_silu_and_mul_quantized(gate_up)
