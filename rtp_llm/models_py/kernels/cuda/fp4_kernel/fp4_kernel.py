import logging
import threading
from typing import Tuple

import torch

from rtp_llm.models_py.utils.arch import is_cuda, is_sm10x

logger = logging.getLogger(__name__)

_NVFP4_READY = False
_NVFP4_LOAD_ATTEMPTED = False
_NVFP4_IMPORT_ERROR = None
_NVFP4_LOCK = threading.Lock()
cutlass_scaled_fp4_mm = None
scaled_fp4_quant = None


def _ensure_nvfp4_loaded(device=None) -> bool:
    """Lazily import ``rtp_kernel.nvfp4`` once an SM10x CUDA device is active."""
    global _NVFP4_READY, _NVFP4_LOAD_ATTEMPTED, _NVFP4_IMPORT_ERROR
    global cutlass_scaled_fp4_mm, scaled_fp4_quant
    if _NVFP4_READY:
        return True
    if not (is_cuda() and torch.cuda.is_available() and is_sm10x(device)):
        return False
    with _NVFP4_LOCK:
        if _NVFP4_READY:
            return True
        if _NVFP4_LOAD_ATTEMPTED:
            return False
        _NVFP4_LOAD_ATTEMPTED = True
        try:
            from rtp_kernel.nvfp4 import cutlass_scaled_fp4_mm as _mm
            from rtp_kernel.nvfp4 import scaled_fp4_quant as _quant

            cutlass_scaled_fp4_mm = _mm
            scaled_fp4_quant = _quant
            _NVFP4_READY = True
            return True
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
            return False


def _require_nvfp4(device=None) -> None:
    if _ensure_nvfp4_loaded(device):
        return
    if _NVFP4_IMPORT_ERROR is not None:
        raise RuntimeError(
            "rtp_kernel.nvfp4 is unavailable in this environment "
            f"({_NVFP4_IMPORT_ERROR}); install the cuda13 rtp-kernel wheel "
            "pinned by deps/requirements_lock_torch_gpu_cuda13.txt"
        )
    raise RuntimeError("rtp_kernel.nvfp4 is only available on CUDA devices with SM10x")


def is_legacy_cutlass_fp4_available(device=None) -> bool:
    """Whether the CUTLASS FP4 provider used by sgl_cutlass is available."""
    return (
        _ensure_nvfp4_loaded(device)
        and is_cuda()
        and torch.cuda.is_available()
        and is_sm10x(device)
        and callable(cutlass_scaled_fp4_mm)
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
