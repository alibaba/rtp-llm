"""CUDA FP8 GEMM wrapper that dispatches between flashinfer and DeepGEMM."""

from typing import Optional

import torch

from rtp_llm.models_py.modules.factory.linear import LinearBase
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
    CudaFp8DeepGEMMLinear,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_flashinfer_linear import (
    CudaFp8FlashinferLinear,
)
from rtp_llm.ops import HWKernelConfig


class CudaFp8GEMMLinear(LinearBase):
    """CUDA FP8 GEMM wrapper."""

    FLASHINFER_M_THRESHOLD = CudaFp8FlashinferLinear.FLASHINFER_M_THRESHOLD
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
        if weight_scales is None or quant_config is None:
            return False
        if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            return False
        method = quant_config.get_method()
        if method == "FP8_PER_BLOCK":
            return True
        # MODELOPT_FP4 hybrid: attention/non-MoE atomic weights are stored as FP8
        # per-block; FP4-only weights have weight_scale_2/input_scale set, so they
        # still go to the FP4 dispatch path.
        if (
            method == "modelopt_fp4"
            and getattr(quant_config, "hybrid_attn_quant_method", None)
            == "FP8_PER_BLOCK"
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
        self.scale_ue8m0 = getattr(self._deepgemm_linear, "scale_ue8m0", False)
        self.cached_scales = getattr(self._deepgemm_linear, "cached_scales", None)
        self.cached_scales_max_len = getattr(
            self._deepgemm_linear, "cached_scales_max_len", 0
        )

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
            quant_config,
            weight,
            weight_scales,
            None,
            weight_scale_2,
            input_scales,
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
        self.cached_scales = getattr(self._deepgemm_linear, "cached_scales", None)
        self.cached_scales_max_len = getattr(
            self._deepgemm_linear, "cached_scales_max_len", 0
        )

    def _should_use_flashinfer(self, input: torch.Tensor) -> bool:
        if self._flashinfer_linear is None:
            return False
        if input.dim() != 2:
            return False

        m, k = input.shape
        if m >= self.FLASHINFER_M_THRESHOLD or k != self.K:
            return False
        if input.dtype == torch.bfloat16:
            return True
        if (
            input.dtype == torch.float8_e4m3fn
            and self.input_scales is not None
            and self.input_scales.dtype == torch.float32
        ):
            return True
        return False

    def forward(
        self,
        input: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        input_scales: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # DeepGEMM supports caller-provided output buffers; the small-M
        # FlashInfer path currently does not.
        if out is not None or input_scales is not None:
            return self._deepgemm_linear(input, out=out, input_scales=input_scales)
        if not self._should_use_flashinfer(input):
            return self._deepgemm_linear(input)
        return self._flashinfer_linear(input)

    def forward_quantized(
        self,
        input_fp8: torch.Tensor,
        input_scales: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Delegate pre-quantized FP8 group128 GEMM to the DeepGEMM backend."""
        return self._deepgemm_linear.forward_quantized(input_fp8, input_scales, out=out)

    def forward_quantized_all_reduce(
        self,
        input_fp8: torch.Tensor,
        input_scales: torch.Tensor,
        group,
        *,
        out: Optional[torch.Tensor] = None,
        fallback_all_reduce=None,
    ) -> torch.Tensor:
        """Delegate pre-quantized FP8 group128 GEMM + TP AllReduce with outer/inner hook consensus."""
        return self._deepgemm_linear.forward_quantized_all_reduce(
            input_fp8,
            input_scales,
            group=group,
            out=out,
            fallback_all_reduce=fallback_all_reduce,
            outer_module=self,
            fallback_gemm=lambda: self(input_fp8, out=out, input_scales=input_scales),
        )

    def forward_all_reduce(
        self,
        input: torch.Tensor,
        group,
        *,
        out: Optional[torch.Tensor] = None,
        input_scales: Optional[torch.Tensor] = None,
        fallback_all_reduce=None,
    ) -> torch.Tensor:
        """Run FP8 GEMM + TP AllReduce via SM120 fused path when agreed, else pristine __call__ fallback."""
        from rtp_llm.models_py.distributed.rank_layout import Group
        from rtp_llm.models_py.distributed.sm120_fused_gemm_allreduce import (
            _reduce_into,
            get_sm120_fused_gemm_allreduce,
            has_linear_hooks,
        )

        comm = get_sm120_fused_gemm_allreduce()
        if comm is not None and group == Group.TP:
            local_ok = False
            input_fp8 = None
            resolved_scales = None
            use_deepgemm = (
                out is not None
                or input_scales is not None
                or not self._should_use_flashinfer(input)
            )
            dg = self._deepgemm_linear
            if (
                use_deepgemm
                and dg.scale_ue8m0
                and dg.bias is None
                and not has_linear_hooks(self)
            ):
                dg._validate_input(input)
                input_fp8, resolved_scales = dg.quantize_input(input, input_scales)
                local_ok = comm.can_fuse(
                    input_fp8,
                    resolved_scales,
                    dg.weight,
                    dg.weight_scales,
                    out=out,
                )
            if comm.agree_fuse(local_ok):
                return comm.fused_gemm_allreduce(
                    input_fp8,
                    resolved_scales,
                    dg.weight,
                    dg.weight_scales,
                    out=out,
                )

        output = self(input, out=out, input_scales=input_scales)
        return _reduce_into(
            output, group, out=out, fallback_all_reduce=fallback_all_reduce
        )

    def forward_silu_and_mul_quantized(
        self, gate_up: torch.Tensor
    ) -> Optional[torch.Tensor]:
        if gate_up.dim() != 2 or gate_up.shape[1] != 2 * self.K:
            return None
        # Dispatch sees the activation's [M, K] shape, not the producer's
        # [M, 2K] shape. Preserve the existing small-M FlashInfer route.
        if self._should_use_flashinfer(gate_up[:, : self.K]):
            return None
        return self._deepgemm_linear.forward_silu_and_mul_quantized(gate_up)

    def forward_silu_and_mul_quantized_all_reduce(
        self,
        gate_up: torch.Tensor,
        group,
        *,
        fallback_all_reduce=None,
    ) -> Optional[torch.Tensor]:
        if (
            not self.scale_ue8m0
            or gate_up.dim() != 2
            or gate_up.shape[1] != 2 * self.K
            or self.K % 512 != 0
        ):
            return None
        allow_local = not self._should_use_flashinfer(gate_up[:, : self.K])
        return self._deepgemm_linear.forward_silu_and_mul_quantized_all_reduce(
            gate_up,
            group=group,
            fallback_all_reduce=fallback_all_reduce,
            outer_module=self,
            allow_local=allow_local,
        )
