"""CUDA FP8 GEMM wrapper that dispatches between flashinfer and DeepGEMM."""

from typing import Optional

import torch

from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.modules.factory.linear import LinearBase
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
    CudaFp8DeepGEMMLinear,
    _fused_silu_mul_quant_fp8_op,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_flashinfer_linear import (
    CudaFp8FlashinferLinear,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_flashinfer_linear import (
    _get_dummy_workspace as _get_fi_dummy_workspace,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_sm90_lmhead_splitk import (
    Sm90TailSplitConfig,
    is_sm90_lmhead_splitk_available,
    is_winning_lmhead_splitk_m,
    run_sm90_lmhead_splitk,
    select_sm90_tail_split_config,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_sm90_smallm_splitk import (
    Sm90SmallmPlan,
    is_sm90_smallm_splitk_available,
    run_sm90_smallm_fp8,
    run_sm90_smallm_gemv_bf16,
    select_sm90_smallm_plan,
    should_prefer_deepgemm_over_flashinfer,
    should_use_smallm_flashinfer_out,
)
from rtp_llm.models_py.utils.arch import is_sm90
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
            method in ("modelopt_fp4", "W4A8_MXFP4")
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
        self._lmhead_splitk_config = self._init_lmhead_splitk_config()
        if is_sm90():
            # Empirical H20 SM90 crossover (N=62080, K=5120 in CUDAGraph): FlashInfer
            # beats DeepGEMM for M<=31 and crosses at M=32, M<=64 at N>=8192, and M<=128 below.
            if self.N >= 32768:
                self._flashinfer_m_threshold = 32
            elif self.N >= 8192:
                self._flashinfer_m_threshold = 65
            else:
                self._flashinfer_m_threshold = 129
        else:
            self._flashinfer_m_threshold = self.FLASHINFER_M_THRESHOLD

    def _init_lmhead_splitk_config(self) -> Optional[Sm90TailSplitConfig]:
        if (
            self.scale_ue8m0
            or not isinstance(self.weight, torch.Tensor)
            or not self.weight.is_cuda
            or self.weight.dtype != torch.float8_e4m3fn
            or self.weight.dim() != 2
            or self.weight.shape != (self.N, self.K)
            or not self.weight.is_contiguous()
            or self.weight.data_ptr() % 16 != 0
            or not isinstance(self.weight_scales, torch.Tensor)
            or not self.weight_scales.is_cuda
            or self.weight_scales.dtype != torch.float32
            or self.weight_scales.dim() != 2
            or self.weight_scales.shape != (self.N // 128, self.K // 128)
            or not self.weight_scales.is_contiguous()
            or self.weight_scales.data_ptr() % 16 != 0
            or not is_sm90_lmhead_splitk_available()
        ):
            return None
        sm_count = torch.cuda.get_device_properties(
            self.weight.device
        ).multi_processor_count
        return select_sm90_tail_split_config(self.N, self.K, sm_count)

    def _try_forward_sm90_lmhead_splitk(
        self,
        input: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        input_scales: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        cfg = self._lmhead_splitk_config
        if cfg is None:
            return None
        if not input.is_cuda or input.dim() != 2 or not input.is_contiguous():
            return None
        m, k = input.shape
        if k != self.K or not is_winning_lmhead_splitk_m(m):
            return None
        if self.bias is not None and (
            not self.bias.is_cuda
            or self.bias.dtype != torch.bfloat16
            or not self.bias.is_contiguous()
            or self.bias.numel() != self.N
            or self.bias.data_ptr() % 16 != 0
        ):
            return None

        if input.dtype == torch.float8_e4m3fn:
            if (
                input_scales is None
                or input.data_ptr() % 16 != 0
                or not input_scales.is_cuda
                or input_scales.dim() != 2
                or input_scales.dtype != torch.float32
                or input_scales.shape != (m, self.K // 128)
                or input_scales.stride(0) != 1
                or input_scales.stride(1) < m
                or (input_scales.stride(1) * 4) % 16 != 0
                or input_scales.data_ptr() % 16 != 0
            ):
                return None
            output = self._deepgemm_linear._prepare_output(input, m, out)
            if output.data_ptr() % 16 != 0:
                return None
            return run_sm90_lmhead_splitk(
                weight=self.weight,
                weight_scales=self.weight_scales,
                input_fp8=input,
                input_scales=input_scales,
                output=output,
                cfg=cfg,
                bias=self.bias,
            )

        if input.dtype == torch.bfloat16:
            output = self._deepgemm_linear._prepare_output(input, m, out)
            if output.data_ptr() % 16 != 0:
                return None
            input_fp8, q_scales = sgl_per_token_group_quant_fp8(
                input,
                group_size=128,
                eps=1e-4,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=False,
            )
            if input_fp8.data_ptr() % 16 != 0 or q_scales.data_ptr() % 16 != 0:
                return None
            return run_sm90_lmhead_splitk(
                weight=self.weight,
                weight_scales=self.weight_scales,
                input_fp8=input_fp8,
                input_scales=q_scales,
                output=output,
                cfg=cfg,
                bias=self.bias,
            )

        return None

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

    def _can_use_flashinfer_quantized(
        self,
        input_fp8: torch.Tensor,
        input_scales: Optional[torch.Tensor],
        out: Optional[torch.Tensor],
    ) -> bool:
        return bool(
            out is None
            and input_scales is not None
            and self._flashinfer_linear is not None
            and not self.scale_ue8m0
            and input_fp8.dim() == 2
            and input_fp8.shape[0] < self._flashinfer_m_threshold
            and input_fp8.shape[1] == self.K
            and input_fp8.dtype == torch.float8_e4m3fn
            and input_scales.dtype == torch.float32
        )

    def _should_use_flashinfer(self, input: torch.Tensor) -> bool:
        if self._flashinfer_linear is None:
            return False
        if input.dim() != 2:
            return False

        m, k = input.shape
        if m >= self._flashinfer_m_threshold or k != self.K:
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

    def _get_smallm_sm_count(self, device: torch.device) -> int:
        sm_count = getattr(self, "_smallm_sm_count", None)
        if sm_count is None:
            sm_count = int(
                torch.cuda.get_device_properties(device).multi_processor_count
            )
            if isinstance(self, CudaFp8GEMMLinear):
                self._smallm_sm_count = sm_count
        return sm_count

    def _can_use_smallm_fp8_scales(
        self, scales: Optional[torch.Tensor], m: int, *, needs_tma: bool
    ) -> bool:
        if (
            scales is None
            or not isinstance(scales, torch.Tensor)
            or not scales.is_cuda
            or scales.dim() != 2
            or scales.dtype != torch.float32
            or scales.shape != (m, self.K // 128)
            or scales.data_ptr() % 16 != 0
        ):
            return False
        if not needs_tma:
            return True
        return bool(
            scales.stride(0) == 1
            and scales.stride(1) >= m
            and (scales.stride(1) * 4) % 16 == 0
        )

    def _are_smallm_weights_valid(self, n: int, k: int) -> bool:
        weight = getattr(self, "weight", None)
        weight_scales = getattr(self, "weight_scales", None)
        bias = getattr(self, "bias", None)
        if (
            not isinstance(weight, torch.Tensor)
            or not weight.is_cuda
            or weight.dtype != torch.float8_e4m3fn
            or weight.dim() != 2
            or weight.shape != (n, k)
            or not weight.is_contiguous()
            or weight.data_ptr() % 16 != 0
        ):
            return False
        if (
            not isinstance(weight_scales, torch.Tensor)
            or not weight_scales.is_cuda
            or weight_scales.dtype != torch.float32
            or weight_scales.dim() != 2
            or weight_scales.shape != (n // 128, k // 128)
            or not weight_scales.is_contiguous()
            or weight_scales.data_ptr() % 16 != 0
        ):
            return False
        if bias is not None and (
            not isinstance(bias, torch.Tensor)
            or not bias.is_cuda
            or bias.dtype != torch.bfloat16
            or not bias.is_contiguous()
            or bias.numel() != n
            or bias.data_ptr() % 16 != 0
        ):
            return False
        return True

    def _quantize_fp32_tma(
        self, input_bf16: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return sgl_per_token_group_quant_fp8(
            input_bf16,
            group_size=128,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=False,
        )

    def _try_run_smallm_plan(
        self,
        input: torch.Tensor,
        out: Optional[torch.Tensor],
        input_scales: Optional[torch.Tensor],
        m: int,
        n: int,
        k: int,
        plan: Sm90SmallmPlan,
    ) -> Optional[torch.Tensor]:
        if not self._are_smallm_weights_valid(n, k):
            return None
        if input.dtype == torch.bfloat16:
            return self._try_run_smallm_bf16_plan(input, out, m, plan)
        scales = (
            input_scales
            if input_scales is not None
            else getattr(self, "input_scales", None)
        )
        if input.data_ptr() % 16 != 0 or not self._can_use_smallm_fp8_scales(
            scales, m, needs_tma=plan.needs_tma_scales
        ):
            return None
        output = self._deepgemm_linear._prepare_output(input, m, out)
        if output.data_ptr() % 16 != 0:
            return None
        return run_sm90_smallm_fp8(
            weight=self.weight,
            weight_scales=self.weight_scales,
            input_fp8=input,
            input_scales=scales,
            output=output,
            plan=plan,
            bias=self.bias,
        )

    def _try_run_smallm_bf16_plan(
        self,
        input_bf16: torch.Tensor,
        out: Optional[torch.Tensor],
        m: int,
        plan: Sm90SmallmPlan,
    ) -> Optional[torch.Tensor]:
        if plan.kind == "gemv_bf16":
            if input_bf16.data_ptr() % 16 != 0:
                return None
            output = self._deepgemm_linear._prepare_output(input_bf16, m, out)
            if output.data_ptr() % 16 != 0:
                return None
            return run_sm90_smallm_gemv_bf16(
                weight=self.weight,
                weight_scales=self.weight_scales,
                input_bf16=input_bf16,
                output=output,
                plan=plan,
                bias=self.bias,
            )
        output = self._deepgemm_linear._prepare_output(input_bf16, m, out)
        if output.data_ptr() % 16 != 0:
            return None
        input_fp8, q_scales = self._quantize_fp32_tma(input_bf16)
        if (
            not input_fp8.is_contiguous()
            or input_fp8.data_ptr() % 16 != 0
            or not self._can_use_smallm_fp8_scales(
                q_scales, m, needs_tma=plan.needs_tma_scales
            )
        ):
            return None
        return run_sm90_smallm_fp8(
            weight=self.weight,
            weight_scales=self.weight_scales,
            input_fp8=input_fp8,
            input_scales=q_scales,
            output=output,
            plan=plan,
            bias=self.bias,
        )

    def _try_run_smallm_flashinfer_out(
        self,
        input: torch.Tensor,
        out: torch.Tensor,
        input_scales: Optional[torch.Tensor],
        m: int,
    ) -> Optional[torch.Tensor]:
        fi_linear = getattr(self, "_flashinfer_linear", None)
        runner = (
            getattr(fi_linear, "_fi_runner", None) if fi_linear is not None else None
        )
        if runner is None or not should_use_smallm_flashinfer_out(
            getattr(self, "N", 0),
            getattr(self, "K", 0),
            m,
            getattr(self, "_flashinfer_m_threshold", 0),
            is_bf16=(input.dtype == torch.bfloat16),
        ):
            return None
        fi_w = getattr(fi_linear, "weight", None)
        fi_ws = getattr(fi_linear, "weight_scales", None)
        if (
            not isinstance(fi_w, torch.Tensor)
            or not isinstance(fi_ws, torch.Tensor)
            or fi_w.dtype != torch.float8_e4m3fn
            or fi_ws.dtype != torch.float32
        ):
            return None
        scales = (
            None
            if input.dtype == torch.bfloat16
            else (
                input_scales
                if input_scales is not None
                else getattr(self, "input_scales", None)
            )
        )
        if input.dtype != torch.bfloat16 and not self._can_use_smallm_fp8_scales(
            scales, m, needs_tma=True
        ):
            return None
        output = self._deepgemm_linear._prepare_output(input, m, out)
        if output.data_ptr() % 16 != 0:
            return None
        if input.dtype == torch.bfloat16:
            input_fp8, scales = self._quantize_fp32_tma(input)
        else:
            input_fp8 = input
        if (
            not input_fp8.is_contiguous()
            or input_fp8.data_ptr() % 16 != 0
            or not self._can_use_smallm_fp8_scales(scales, m, needs_tma=True)
        ):
            return None
        dummy_ws = _get_fi_dummy_workspace(input_fp8.device)
        runner.configure_workspace(dummy_ws)
        runner.run_gemm(input_fp8, fi_w, output, scales, fi_ws)
        bias = getattr(self, "bias", None)
        if bias is not None:
            output.add_(bias.to(output.dtype))
        return output

    def _try_forward_sm90_smallm(
        self,
        input: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        input_scales: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if (
            getattr(self, "scale_ue8m0", False)
            or not is_sm90()
            or not isinstance(input, torch.Tensor)
            or not input.is_cuda
            or input.dim() != 2
            or not input.is_contiguous()
            or input.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        ):
            return None
        m, k = input.shape
        n = getattr(self, "N", 0)
        deepgemm_linear = getattr(self, "_deepgemm_linear", None)
        if (
            deepgemm_linear is None
            or m <= 0
            or m > 160
            or k != getattr(self, "K", -1)
            or n <= 0
            or n >= 32768
            or n % 128 != 0
            or k % 128 != 0
        ):
            return None

        sm_count = self._get_smallm_sm_count(input.device)
        if should_prefer_deepgemm_over_flashinfer(n, k, m, sm_count):
            scales_arg = (
                input_scales
                if input_scales is not None
                else getattr(self, "input_scales", None)
            )
            if input.dtype == torch.float8_e4m3fn and scales_arg is not None:
                return deepgemm_linear.forward_quantized(input, scales_arg, out=out)
            return deepgemm_linear(input, out=out, input_scales=scales_arg)

        if is_sm90_smallm_splitk_available():
            plan = select_sm90_smallm_plan(
                n,
                k,
                m,
                sm_count,
                is_bf16=(input.dtype == torch.bfloat16),
                has_out=(out is not None),
            )
            if plan is not None:
                res = self._try_run_smallm_plan(input, out, input_scales, m, n, k, plan)
                if res is not None:
                    return res

        if out is not None:
            return self._try_run_smallm_flashinfer_out(input, out, input_scales, m)
        return None

    def _can_use_sm90_smallm_fused_silu_quant(self, gate_up: torch.Tensor) -> bool:
        return bool(
            _fused_silu_mul_quant_fp8_op is not None
            and not getattr(self, "scale_ue8m0", False)
            and getattr(getattr(self, "weight_scales", None), "dtype", None)
            == torch.float32
            and getattr(self, "N", 0) < 32768
            and is_sm90()
            and gate_up.is_cuda
            and gate_up.dtype == torch.bfloat16
            and gate_up.is_contiguous()
            and getattr(self, "K", -1) % 128 == 0
            and gate_up.shape[0] <= 160
            and (gate_up.shape[0] == 0 or gate_up.data_ptr() % 16 == 0)
        )

    def forward(
        self,
        input: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        input_scales: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        is_gemm_linear = isinstance(self, CudaFp8GEMMLinear)
        if is_gemm_linear:
            smallm_out = self._try_forward_sm90_smallm(
                input, out=out, input_scales=input_scales
            )
            if smallm_out is not None:
                return smallm_out
        if is_gemm_linear and self._can_use_flashinfer_quantized(
            input, input_scales, out
        ):
            return self._flashinfer_linear.forward_quantized(input, input_scales)
        # DeepGEMM supports caller-provided output buffers; the small-M
        # FlashInfer path currently does not.
        if out is not None or input_scales is not None:
            if is_gemm_linear:
                lmhead_out = self._try_forward_sm90_lmhead_splitk(
                    input, out=out, input_scales=input_scales
                )
                if lmhead_out is not None:
                    return lmhead_out
            return self._deepgemm_linear(input, out=out, input_scales=input_scales)
        if not self._should_use_flashinfer(input):
            if is_gemm_linear:
                lmhead_out = self._try_forward_sm90_lmhead_splitk(input)
                if lmhead_out is not None:
                    return lmhead_out
            return self._deepgemm_linear(input)
        return self._flashinfer_linear(input)

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return bool(
            self.scale_ue8m0
            and k == self.K
            and (self._flashinfer_linear is None or m >= self._flashinfer_m_threshold)
        )

    def supports_forward_quantized_fp32(self, m: int, k: int) -> bool:
        return bool(
            not self.scale_ue8m0
            and m > 0
            and k == self.K
            and self.weight_scales.dtype == torch.float32
        )

    def quantize_input(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize a 2D BF16 input once for reuse across compatible UE8M0 FP8 GEMMs."""
        return self._deepgemm_linear.quantize_input(input)

    def forward_quantized(
        self,
        input_fp8: torch.Tensor,
        input_scales: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute FlashInfer on small-M FP32-scale SM90 tensors or DeepGEMM otherwise."""
        if (
            isinstance(self, CudaFp8GEMMLinear)
            and input_fp8.dtype == torch.float8_e4m3fn
        ):
            smallm_out = self._try_forward_sm90_smallm(
                input_fp8, out=out, input_scales=input_scales
            )
            if smallm_out is not None:
                return smallm_out
        if self._can_use_flashinfer_quantized(input_fp8, input_scales, out):
            return self._flashinfer_linear.forward_quantized(input_fp8, input_scales)
        if input_fp8.dtype == torch.float8_e4m3fn:
            lmhead_out = self._try_forward_sm90_lmhead_splitk(
                input_fp8, out=out, input_scales=input_scales
            )
            if lmhead_out is not None:
                return lmhead_out
        return self._deepgemm_linear.forward_quantized(input_fp8, input_scales, out=out)

    def forward_silu_and_mul_quantized(
        self, gate_up: torch.Tensor
    ) -> Optional[torch.Tensor]:
        if gate_up.dim() != 2 or gate_up.shape[1] != 2 * self.K:
            return None
        if self._can_use_sm90_smallm_fused_silu_quant(gate_up):
            if gate_up.shape[0] == 0:
                return torch.empty(
                    0, self.N, dtype=torch.bfloat16, device=gate_up.device
                )
            input_fp8, input_scales = _fused_silu_mul_quant_fp8_op(gate_up, 1e-4, False)
            return self.forward_quantized(input_fp8, input_scales)
        if self._should_use_flashinfer(gate_up[:, : self.K]):
            if (
                is_sm90()
                and _fused_silu_mul_quant_fp8_op is not None
                and not self.scale_ue8m0
                and self.weight_scales.dtype == torch.float32
                and gate_up.is_cuda
                and gate_up.dtype == torch.bfloat16
                and gate_up.is_contiguous()
                and self.K % 128 == 0
                and (gate_up.shape[0] == 0 or gate_up.data_ptr() % 16 == 0)
            ):
                if gate_up.shape[0] == 0:
                    return torch.empty(
                        0, self.N, dtype=torch.bfloat16, device=gate_up.device
                    )
                input_fp8, input_scales = _fused_silu_mul_quant_fp8_op(
                    gate_up, 1e-4, False
                )
                return self._flashinfer_linear.forward_quantized(
                    input_fp8, input_scales
                )
            return None
        return self._deepgemm_linear.forward_silu_and_mul_quantized(gate_up)
