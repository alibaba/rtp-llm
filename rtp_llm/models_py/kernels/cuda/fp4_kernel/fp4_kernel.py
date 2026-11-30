import functools
import logging
from typing import Optional, Tuple

import torch

from rtp_llm.models_py.utils.arch import get_sm, is_cuda

logger = logging.getLogger(__name__)

_NVFP4_READY = False
_NVFP4_IMPORT_ERROR = None
_SILU_AND_MUL_SCALED_FP4_QUANT_OP = None
_RMS_RES_NORM_SCALED_FP4_QUANT_OP = None

if is_cuda() and get_sm()[0] >= 10:
    try:
        from rtp_kernel.nvfp4 import cutlass_scaled_fp4_mm, scaled_fp4_quant

        _NVFP4_READY = True
    except ImportError as exc:
        # `rtp_kernel.nvfp4` only ships in the cuda13 rtp-kernel wheel pinned
        # by deps/requirements_lock_torch_gpu_cuda13.txt.  A stale wheel stays
        # importable (`import rtp_kernel` succeeds) while missing the
        # submodule, and the CUDA linear registration imports fp4_linear
        # *before* registering the FP8 backends -- so an eager failure here
        # silently unregisters FP8 as well.  Keep this module importable and
        # raise a clear error from the wrappers instead.
        _NVFP4_IMPORT_ERROR = exc
        logging.warning(
            "rtp_kernel.nvfp4 unavailable (%s); FP4 kernels will raise on use",
            exc,
        )

    try:
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        _SILU_AND_MUL_SCALED_FP4_QUANT_OP = getattr(
            rtp_llm_ops, "silu_and_mul_scaled_fp4_quant", None
        )
        _RMS_RES_NORM_SCALED_FP4_QUANT_OP = getattr(
            rtp_llm_ops, "rms_res_norm_scaled_fp4_quant", None
        )
    except ImportError as exc:
        logging.debug("librtp_compute_ops fused NVFP4 ops unavailable: %s", exc)
else:
    logging.info("skip import fp4 kernel from rtp_kernel.nvfp4 for non cuda platform")


def _require_nvfp4() -> None:
    if _NVFP4_READY:
        return
    if _NVFP4_IMPORT_ERROR is not None:
        raise RuntimeError(
            "rtp_kernel.nvfp4 is unavailable in this environment "
            f"({_NVFP4_IMPORT_ERROR}); install the cuda13 rtp-kernel wheel "
            "pinned by deps/requirements_lock_torch_gpu_cuda13.txt"
        )
    raise RuntimeError(
        "rtp_kernel.nvfp4 is only available on CUDA devices with sm >= 10"
    )


def is_fused_nvfp4_quant_available() -> bool:
    """Return True when fused SM100+ NVFP4 activation/norm quant ops are bound."""
    return (
        _SILU_AND_MUL_SCALED_FP4_QUANT_OP is not None
        and _RMS_RES_NORM_SCALED_FP4_QUANT_OP is not None
    )


def cutlass_scaled_fp4_mm_wrapper(
    a: torch.Tensor,
    b: torch.Tensor,
    block_scale_a: torch.Tensor,
    block_scale_b: torch.Tensor,
    alpha: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    _require_nvfp4()
    return cutlass_scaled_fp4_mm(a, b, block_scale_a, block_scale_b, alpha, out_dtype)


def scaled_fp4_quant_wrapper(
    input: torch.Tensor, input_global_scale: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last dim to NVFP4 with swizzled UE4M3 scales."""
    _require_nvfp4()
    return scaled_fp4_quant(input, input_global_scale)


@functools.lru_cache(maxsize=16)
def hadamard_16_matrix(device_str: str, dtype: torch.dtype) -> torch.Tensor:
    """Return normalized 16x16 Sylvester Walsh-Hadamard matrix (H_16^T = H_16, H_16^2 = I)."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h * 0.25).to(device=torch.device(device_str), dtype=dtype).contiguous()


def apply_hadamard_16(x: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal normalized 16-point Walsh-Hadamard transform along last dim."""
    if x.shape[-1] % 16 != 0:
        raise ValueError(
            f"Last dim must be divisible by 16 for H_16 transform, got {x.shape[-1]}"
        )
    h = hadamard_16_matrix(str(x.device), x.dtype)
    return (x.reshape(-1, 16) @ h).reshape_as(x)


def silu_and_mul_scaled_fp4_quant_wrapper(
    gate_up: torch.Tensor,
    input_global_scale: torch.Tensor,
    hadamard_16: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SiLU+mul and NVFP4 quantization with 128x4 swizzled scales."""
    if _SILU_AND_MUL_SCALED_FP4_QUANT_OP is None:
        raise RuntimeError(
            "silu_and_mul_scaled_fp4_quant op is only available on CUDA sm >= 10 with ENABLE_FP4"
        )
    if hadamard_16:
        return _SILU_AND_MUL_SCALED_FP4_QUANT_OP(gate_up, input_global_scale, True)
    return _SILU_AND_MUL_SCALED_FP4_QUANT_OP(gate_up, input_global_scale)


def rms_res_norm_scaled_fp4_quant_wrapper(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    input_global_scale: torch.Tensor,
    eps: float = 1e-6,
    return_bf16: bool = False,
    hadamard_16: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Fused residual add + RMSNorm + NVFP4 quantization with swizzled scales."""
    if _RMS_RES_NORM_SCALED_FP4_QUANT_OP is None:
        raise RuntimeError(
            "rms_res_norm_scaled_fp4_quant op is only available on CUDA sm >= 10 with ENABLE_FP4"
        )
    if hadamard_16:
        return _RMS_RES_NORM_SCALED_FP4_QUANT_OP(
            hidden_states,
            residual,
            weight,
            input_global_scale,
            eps,
            return_bf16,
            True,
        )
    return _RMS_RES_NORM_SCALED_FP4_QUANT_OP(
        hidden_states,
        residual,
        weight,
        input_global_scale,
        eps,
        return_bf16,
    )
