"""ROCm FP8 DeepGEMM quantized Linear implementation"""

import logging
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from typing import Optional

import aiter
import torch

from rtp_llm.models_py.modules.factory.linear import LinearBase

logger = logging.getLogger(__name__)

from rtp_llm.models_py.kernels.rocm.fp8_kernel import rocm_per_token_group_quant_fp8
from rtp_llm.ops import HWKernelConfig


@lru_cache(maxsize=None)
def _needs_mi308_blockscale_workaround(device: torch.device) -> bool:
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(":")[0] != "gfx942" or props.multi_processor_count != 80:
        return False
    try:
        return version("amd-aiter") == "0.1.23.dev134+g8449f416b"
    except PackageNotFoundError:
        return False


_MI308_OPUS_KERNEL = (
    "opus_gemm_gfx942_a8w8_bs_bpreshuf_sb_tailm_v16_"
    "512x128x128x128_4x2_16x16x32_1x128x128"
)
_MISSING_MI308_CK_KERNELS: set[str] = set()


@lru_cache(maxsize=512)
def _mi308_tuned_kernel(m: int) -> tuple[str, str]:
    from aiter.ops.gemm_op_a8w8 import AITER_CONFIGS, get_CKGEMM_config

    config = get_CKGEMM_config(
        m, 4096, 1024, AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE
    )
    return (config["libtype"], str(config["kernelName"])) if config else ("", "")


def _mi308_blockscale_gemm(x, weight, x_scales, w_scales):
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle_ck

    family, name = _mi308_tuned_kernel(x.shape[0])
    if family == "ck" and name not in _MISSING_MI308_CK_KERNELS:
        try:
            return aiter.gemm_a8w8_blockscale_bpreshuffle(x, weight, x_scales, w_scales)
        except RuntimeError as exc:
            if f"kernel '{name}' is not present in the compiled registry" not in str(exc):
                raise
            _MISSING_MI308_CK_KERNELS.add(name)
    elif family != "ck" and (family != "opus" or name != _MI308_OPUS_KERNEL):
        return aiter.gemm_a8w8_blockscale_bpreshuffle(x, weight, x_scales, w_scales)

    # The pinned Opus kernel can return incorrect values on the 80-CU gfx942.
    # Use the compiled CK default, preserving FP8 inputs and FP32 block scales.
    out = x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)
    return gemm_a8w8_blockscale_bpreshuffle_ck(x, weight, x_scales, w_scales, out)


class RocmFp8DeepGEMMLinear(LinearBase):
    """ROCm FP8 DeepGEMM quantized Linear"""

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
        """Handle other FP8 methods (not PTPC)"""
        if weight_scales is None or quant_config is None:
            return False

        # Check if weight is FP8 format
        if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            return False

        # Check quantization method - handle FP8 methods that are NOT PTPC
        quant_method = quant_config.get_method()
        return quant_method in ("FP8_PER_BLOCK", "FP8_PER_BLOCK_QUARK")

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
        self.hidden_size = weight.shape[0]  # k
        self.output_size = weight.shape[1]  # n
        self.weight = weight.reshape([weight.shape[1], weight.shape[0]])
        self.weight_scales = weight_scales.reshape(
            [weight_scales.shape[1], weight_scales.shape[0]]
        )
        self.bias = bias
        self.blockscale_gemm = aiter.gemm_a8w8_blockscale_bpreshuffle
        if (
            self.weight.shape == (4096, 1024)
            and self.weight.dtype == torch.float8_e4m3fnuz
            and self.weight.is_cuda
            and _needs_mi308_blockscale_workaround(self.weight.device)
        ):
            self.blockscale_gemm = _mi308_blockscale_gemm

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        original_dtype = input.dtype
        # Convert to BF16 if needed
        if input.dtype != torch.bfloat16:
            input_bf16 = input.to(torch.bfloat16)
        else:
            input_bf16 = input

        quantization_eps = 1e-4
        input_fp8, input_scales = rocm_per_token_group_quant_fp8(
            input_bf16,
            group_size=128,
            eps=quantization_eps,
            column_major_scales=False,
            scale_tma_aligned=False,
        )

        # Clamp scales to avoid numerical issues
        FP8_E4M3_MAX = 448.0
        min_scale_threshold = 1e-4 / FP8_E4M3_MAX
        input_scales = torch.clamp(input_scales, min=min_scale_threshold)
        input_scales = input_scales.to(torch.float32)

        # bpreshuffle kernel
        x_scales = input_scales.transpose(0, 1).contiguous().view(*input_scales.shape)
        w_scales = self.weight_scales

        output = self.blockscale_gemm(
            input_fp8,  # XQ
            self.weight,  # WQ (pre-shuffled layout)
            x_scales,  # x_scale (bpreshuffle layout)
            w_scales,  # w_scale
        )

        # Add bias if present
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)

        # Convert back to original dtype if needed
        if output.dtype != original_dtype:
            output = output.to(original_dtype)

        return output
