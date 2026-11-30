"""CUDA FP8 DeepGEMM quantized Linear implementation"""

import logging
from typing import TYPE_CHECKING, Optional

import torch

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    fp8_gemm_nt,
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    create_per_token_group_quant_fp8_output_scale,
    requant_weight_ue8m0,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.modules.factory.linear import LinearBase

try:
    from rtp_llm.ops.compute_ops import (
        fused_silu_mul_per_token_group_quant_fp8_ue8m0 as _fused_silu_mul_quant_op,
    )
except ImportError:
    _fused_silu_mul_quant_op = None

try:
    from rtp_llm.ops.compute_ops import (
        fused_silu_mul_per_token_group_quant_fp8 as _fused_silu_mul_quant_fp8_op,
    )
except ImportError:
    _fused_silu_mul_quant_fp8_op = None

try:
    from rtp_llm.ops.compute_ops import (
        splitk_bf16_reduce as _splitk_bf16_reduce_op,
        splitk_repack_ue8m0_scales as _splitk_repack_ue8m0_scales_op,
    )
except ImportError:
    _splitk_bf16_reduce_op = None
    _splitk_repack_ue8m0_scales_op = None


def _get_deepgemm_fp8_einsum():
    try:
        import deep_gemm

        return getattr(deep_gemm, "fp8_einsum", None)
    except ImportError:
        return None


if TYPE_CHECKING:
    from rtp_llm.ops import HWKernelConfig

logger = logging.getLogger(__name__)


class CudaFp8DeepGEMMLinear(LinearBase):
    """CUDA FP8 DeepGEMM quantized Linear"""

    supports_fused_silu_quant = True

    # 全局共享的 scale cache，key = (device, K, max_len)
    _global_scale_cache: dict = {}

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
        """Handle other FP8 methods (FP8, FP8_PER_BLOCK, etc.)"""
        if weight_scales is None or quant_config is None:
            return False

        # Check if weight is FP8 format
        if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            return False

        # Check quantization method - handle all other FP8 methods
        quant_method = quant_config.get_method()
        if quant_method == "FP8_PER_BLOCK":
            return True
        # MODELOPT_FP4 hybrid: attention/non-MoE atomic weights are FP8 per-block.
        if (
            quant_method in ("modelopt_fp4", "W4A8_MXFP4")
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
        # Initialize parameters
        self.weight = weight
        self.weight_scales = weight_scales
        self.input_scales = input_scales
        self.bias = bias

        # Check if DeepGEMM is available
        if not has_deep_gemm():
            error_msg = "DeepGEMM is not available. Please install the `deep_gemm` package to enable DeepGEMM kernels."
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        # Check weight and weight scale dimensions
        if self.weight.dim() != 2 or self.weight_scales.dim() != 2:
            error_msg = f"Weight and weight scale must be 2D tensors, but got weight dim: {self.weight.dim()} and weight scale dim: {self.weight_scales.dim()}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        # e8m0 load not need reshape
        if is_deep_gemm_e8m0_used():
            self.N, self.K = self.weight.shape
            self.scale_N, self.scale_K = self.weight_scales.shape
        else:
            # Reshape weight and weight scale
            self.K, self.N = self.weight.shape
            self.scale_K, self.scale_N = self.weight_scales.shape
            self.weight = self.weight.reshape(self.N, self.K)
            self.weight_scales = self.weight_scales.reshape(self.scale_N, self.scale_K)
        # Check weight scale sizes
        if self.weight_scales.dtype is torch.float32 and (
            (self.N + 127) // 128 != self.scale_N
            or (self.K + 127) // 128 != self.scale_K
        ):
            error_msg = f"Weight scale dimension mismatch! float scale N: {self.N}, scale_N: {self.scale_N}, K: {self.K}, scale_K: {self.scale_K}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        if self.weight_scales.dtype is torch.int32 and (
            self.N != self.scale_N or (self.K + 511) // 512 != self.scale_K
        ):
            error_msg = f"Weight scale dimension mismatch! int32 e8m0 scale N: {self.N}, scale_N: {self.scale_N}, K: {self.K}, scale_K: {self.scale_K}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        # Check weight and weight scale dtypes
        if self.weight.dtype != torch.float8_e4m3fn:
            error_msg = f"Weight dtype must be float8_e4m3fn, got {self.weight.dtype}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        if self.weight_scales.dtype not in (torch.float32, torch.int32):
            error_msg = f"Weight scale dtype must be float32 or int32, got {self.weight_scales.dtype}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        # Check bias
        if self.bias is not None:
            if self.bias.dim() != 1 and self.bias.dim() != 2:
                error_msg = f"Bias dimension must be 1 or 2, got {self.bias.dim()}"
                logger.error(error_msg)
                raise ValueError(error_msg)
            if self.bias.shape[-1] != self.N:
                error_msg = (
                    f"Bias last dimension must be {self.N}, got {self.bias.shape[-1]}"
                )
                logger.error(error_msg)
                raise ValueError(error_msg)
            if self.bias.dim() == 2 and self.bias.shape[0] != 1:
                error_msg = f"Bias first dimension must be 1, got {self.bias.shape[0]}"
                logger.error(error_msg)
                raise ValueError(error_msg)
            if self.bias.dtype != torch.bfloat16:
                error_msg = f"Bias dtype must be bfloat16, got {self.bias.dtype}"
                logger.error(error_msg)
                raise ValueError(error_msg)
        # requant_weight_ue8m0 is applied at weight load time in _postprocess;
        # detect whether UE8M0 format was applied by checking scale dtype.
        self.scale_ue8m0 = self.weight_scales.dtype == torch.int32
        # Initialize cached scales attributes
        self.cached_scales = None
        self.cached_scales_max_len = 0

    def maybe_cache_quant_scale(self, max_len: int) -> None:
        if not self.scale_ue8m0:
            return

        # 使用 (device, K, max_len) 作为 cache key
        cache_key = (str(self.weight.device), self.K, max_len)

        if cache_key not in CudaFp8DeepGEMMLinear._global_scale_cache:
            cache_shape = [max_len, self.K]
            cached_scales = create_per_token_group_quant_fp8_output_scale(
                x_shape=cache_shape,
                device=self.weight.device,
                group_size=128,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=self.scale_ue8m0,
            )
            cached_scales.fill_(0x7F7F7F7F)
            CudaFp8DeepGEMMLinear._global_scale_cache[cache_key] = cached_scales
            logging.info(
                f"Created global cached scales for key {cache_key}, shape: {cached_scales.shape}"
            )

        # 引用全局 cache
        self.cached_scales = CudaFp8DeepGEMMLinear._global_scale_cache[cache_key]
        self.cached_scales_max_len = self.cached_scales.shape[0]
        logging.info(
            f"successfully cached {self.cached_scales_max_len} scales, shape: {self.cached_scales.shape}"
        )

    def _validate_input(self, input: torch.Tensor) -> tuple[int, int]:
        # Check input dtype - only accept bfloat16
        if input.dtype != torch.bfloat16 and input.dtype != torch.float8_e4m3fn:
            error_msg = f"Input tensor dtype must be bfloat16 or float8_e4m3fn, got {input.dtype}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        # Check input tensor dimension
        if input.dim() != 2:
            error_msg = f"Input tensor dimension must be 2, got {input.dim()}D tensor"
            logger.error(error_msg)
            raise ValueError(error_msg)
        M, K = input.shape
        # Check input tensor inner dimension expected to be K
        if K != self.K:
            error_msg = f"Input tensor inner dimension expected to be {self.K}, got {K}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        return M, K

    def _prepare_output(
        self, input: torch.Tensor, M: int, out: Optional[torch.Tensor]
    ) -> torch.Tensor:
        output = None
        if out is not None:
            if out.shape != (M, self.N):
                error_msg = (
                    f"Output tensor shape must be {(M, self.N)}, got {tuple(out.shape)}"
                )
                logger.error(error_msg)
                raise ValueError(error_msg)
            if out.dtype != torch.bfloat16:
                error_msg = f"Output tensor dtype must be bfloat16, got {out.dtype}"
                logger.error(error_msg)
                raise ValueError(error_msg)
            if out.device != input.device:
                error_msg = (
                    f"Output tensor device must match input device {input.device}, "
                    f"got {out.device}"
                )
                logger.error(error_msg)
                raise ValueError(error_msg)
            if not out.is_contiguous():
                error_msg = "Output tensor must be contiguous"
                logger.error(error_msg)
                raise ValueError(error_msg)
            output = out
        if output is None:
            output = torch.empty(M, self.N, dtype=torch.bfloat16, device=input.device)
        return output

    def quantize_input(
        self, input: torch.Tensor, input_scales: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize a 2D BF16 input once for reuse across compatible FP8 GEMMs."""
        M, _ = self._validate_input(input)
        if input.dtype == torch.float8_e4m3fn:
            input_fp8 = input
            if input_scales is not None:
                expected_dtype = torch.int32 if self.scale_ue8m0 else torch.float32
                if input_scales.dtype != expected_dtype:
                    raise ValueError(
                        f"input_scales.dtype={input_scales.dtype} but "
                        f"scale_ue8m0={self.scale_ue8m0} expects {expected_dtype}"
                    )
            elif not self.scale_ue8m0:
                # Legacy "fp8 in, no scale" path is only defined for UE8M0
                # builds (where the cached_scales fill_(0x7F7F7F7F) means
                # "scale = 1.0"). For fp32 builds there is no equivalent.
                error_msg = (
                    "fp8 input without input_scales requires UE8M0 build "
                    "(int32 cached scales)"
                )
                logger.error(error_msg)
                raise ValueError(error_msg)
            elif self.cached_scales is not None and self.cached_scales_max_len >= M:
                aligned_M = (M + 3) // 4 * 4  # ceil_align(M, 4)
                K_scaled = self.cached_scales.shape[1]  # K // 128 维度
                input_scales = self.cached_scales[:M, :].as_strided(
                    (M, K_scaled), (1, aligned_M)
                )
            else:
                input_scales = create_per_token_group_quant_fp8_output_scale(
                    x_shape=input.shape,
                    device=input.device,
                    group_size=128,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=self.scale_ue8m0,
                )
                # filling with ue8m0 encoded ones, skip actual quantizing
                input_scales.fill_(0x7F7F7F7F)

        else:
            # Quantize x to FP8
            input_fp8, input_scales = sgl_per_token_group_quant_fp8(
                input,
                group_size=128,
                eps=1e-4,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=self.scale_ue8m0,
            )
        return input_fp8, input_scales

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return bool(self.scale_ue8m0 and m > 0 and k == self.K)

    def supports_forward_quantized_fp32(self, m: int, k: int) -> bool:
        return bool(
            not self.scale_ue8m0
            and m > 0
            and k == self.K
            and self.weight_scales.dtype == torch.float32
        )

    def _select_sm103_splitk(self, M: int) -> int:
        # Gate strictly to empirical SM103 winning (N, K, M) buckets:
        # - K=6144, N=5120 is 0.76x-0.97x E2E across S=2..4 so keep fp8_gemm_nt.
        # - K=17408, N=5120 beats fp8_gemm_nt across 1<=M<=72:
        #   S=2 wins 1<=M<=16 (1.16x-1.20x), S=4 wins 32<=M<=72 (1.36x-1.39x).
        if self.N == 5120 and self.K == 17408 and 1 <= M <= 72:
            return 2 if M <= 16 else 4
        return 0

    def _get_splitk_weight_entry(
        self, split_k: int
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, object]]:
        if _splitk_repack_ue8m0_scales_op is None or _splitk_bf16_reduce_op is None:
            return None
        einsum_fn = _get_deepgemm_fp8_einsum()
        if einsum_fn is None:
            return None
        ptrs = (self.weight.data_ptr(), self.weight_scales.data_ptr())
        cache = getattr(self, "_splitk_weight_cache", None)
        cache_ptrs = getattr(self, "_splitk_weight_cache_ptrs", None)
        if cache is None or cache_ptrs != ptrs:
            cache = {}
            self._splitk_weight_cache = cache
            self._splitk_weight_cache_ptrs = ptrs
        entry = cache.get(split_k)
        if entry is None:
            k_slice = self.K // split_k
            w_grp_zc = self.weight.view(self.N, split_k, k_slice).permute(1, 0, 2)
            w_s_grp = _splitk_repack_ue8m0_scales_op(
                self.weight_scales, split_k, self.K // 128
            ).permute(1, 0, 2)
            entry = (w_grp_zc, w_s_grp, einsum_fn)
            cache[split_k] = entry
        return entry

    def _try_forward_splitk_ue8m0(
        self,
        input_fp8: torch.Tensor,
        input_scales: torch.Tensor,
        M: int,
    ) -> Optional[torch.Tensor]:
        split_k = self._select_sm103_splitk(M)
        if (
            split_k == 0
            or not self.scale_ue8m0
            or _splitk_repack_ue8m0_scales_op is None
            or _splitk_bf16_reduce_op is None
            or not has_deep_gemm()
            or not is_deep_gemm_e8m0_used()
        ):
            return None
        if not (
            input_fp8.is_cuda
            and input_fp8.is_contiguous()
            and input_scales.is_cuda
            and input_scales.dim() == 2
            and input_scales.dtype == torch.int32
            and input_scales.stride(0) == 1
            and self.weight.is_cuda
            and self.weight.dtype == torch.float8_e4m3fn
            and self.weight.is_contiguous()
            and self.weight_scales.is_cuda
            and self.weight_scales.dim() == 2
            and self.weight_scales.dtype == torch.int32
            and self.weight_scales.stride(0) == 1
        ):
            return None

        is_sm103 = getattr(self, "_is_sm103_splitk_device", None)
        if is_sm103 is None:
            is_sm103 = torch.cuda.get_device_capability(input_fp8.device) == (10, 3)
            self._is_sm103_splitk_device = is_sm103
        if not is_sm103:
            return None

        entry = self._get_splitk_weight_entry(split_k)
        if entry is None:
            return None
        w_grp_zc, w_s_grp, einsum_fn = entry

        bias_bf16: Optional[torch.Tensor] = None
        if self.bias is not None:
            if self.bias.dtype == torch.bfloat16 and self.bias.is_contiguous():
                bias_bf16 = self.bias
            else:
                bias_bf16 = self.bias.to(torch.bfloat16).contiguous()

        k_slice = self.K // split_k
        a_ein = input_fp8.view(M, split_k, k_slice)
        as_ein = _splitk_repack_ue8m0_scales_op(input_scales, split_k, self.K // 128)
        d_ein = torch.empty(
            (M, split_k, self.N), device=input_fp8.device, dtype=torch.bfloat16
        )
        einsum_fn(
            "bhr,hdr->bhd",
            (a_ein, as_ein),
            (w_grp_zc, w_s_grp),
            d_ein,
            recipe=(1, 1, 128),
        )
        return _splitk_bf16_reduce_op(d_ein, bias_bf16)

    def forward_quantized(
        self,
        input_fp8: torch.Tensor,
        input_scales: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run DeepGEMM with a caller-provided FP8 input and matching scales."""
        if input_fp8.dtype != torch.float8_e4m3fn:
            error_msg = (
                f"Quantized input dtype must be float8_e4m3fn, got {input_fp8.dtype}"
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        M, _ = self._validate_input(input_fp8)
        if out is None:
            splitk_out = self._try_forward_splitk_ue8m0(input_fp8, input_scales, M)
            if splitk_out is not None:
                return splitk_out
        output = self._prepare_output(input_fp8, M, out)
        fp8_gemm_nt(
            (input_fp8, input_scales),
            (self.weight, self.weight_scales),
            output,
            c=None,
            disable_ue8m0_cast=not self.scale_ue8m0,
        )
        if self.bias is not None:
            output.add_(self.bias.to(output.dtype))
        return output

    def forward(
        self,
        input: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        input_scales: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        M, _ = self._validate_input(input)
        input_fp8, input_scales = self.quantize_input(input, input_scales)

        # Prepare output tensor
        return self.forward_quantized(input_fp8, input_scales, out=out)

    def forward_silu_and_mul_quantized(
        self, gate_up: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Consume dense SwiGLU input without materializing its BF16 output.

        The fused quantizer preserves the separate activation's single BF16
        rounding after FP32 SiLU and multiplication. Other quantization
        formats retain the existing activation + Linear path.
        """
        if (
            not gate_up.is_cuda
            or gate_up.dtype != torch.bfloat16
            or gate_up.dim() != 2
            or gate_up.shape[-1] != 2 * self.K
            or not gate_up.is_contiguous()
            or self.K % 128 != 0
            or (gate_up.shape[0] > 0 and gate_up.data_ptr() % 16 != 0)
        ):
            return None
        if self.scale_ue8m0:
            if _fused_silu_mul_quant_op is not None:
                input_fp8, input_scales = _fused_silu_mul_quant_op(gate_up, 1e-4)
            else:
                input_fp8, input_scales = sgl_per_token_group_quant_fp8(
                    gate_up,
                    group_size=128,
                    eps=1e-4,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                    fuse_silu_and_mul=True,
                    preserve_silu_mul_rounding=True,
                )
            return self.forward_quantized(input_fp8, input_scales)

        if _fused_silu_mul_quant_fp8_op is None:
            return None
        input_fp8, input_scales = _fused_silu_mul_quant_fp8_op(gate_up, 1e-4, False)
        return self.forward_quantized(input_fp8, input_scales)
