"""Shared small helpers and availability predicates for hy4flash modules."""

from __future__ import annotations

from typing import Dict, Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only pools
    _HAS_TRITON = False

try:
    from triton.language.extra.cuda import (  # noqa: F401
        gdc_launch_dependents as _gdc_launch_dependents,
    )

    _HAS_GDC = True
except ImportError:  # pragma: no cover - CPU or older Triton
    _HAS_GDC = False

_PDL_CACHE: dict[int, bool] = {}
_CUDA_OPS = None
_CUDA_AVAIL_CACHE: dict[tuple[int, str], bool] = {}


def _next_pow2(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()


def _ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def _ceil_align(x: int, y: int) -> int:
    return _ceil_div(x, y) * y


def _can_use_ihc(t: torch.Tensor, hc_mult: int) -> bool:
    """Activation gate for the hy4 iHC kernels (bf16 CUDA non-HIP,
    hc_mult == 4, shape[-2] == hc_mult, no-grad, numel > 0, contiguous,
    (N*C) % 256 == 0)."""
    if hc_mult != 4:
        return False
    if t.dim() < 2 or int(t.shape[-2]) != hc_mult:
        return False
    if t.dtype != torch.bfloat16:
        return False
    if not t.is_cuda:
        return False
    if torch.version.hip is not None:
        return False
    if torch.is_grad_enabled():
        return False
    if t.numel() == 0:
        return False
    if not t.is_contiguous():
        return False
    if (int(t.shape[-1]) * int(t.shape[-2])) % 256 != 0:
        return False
    return True


def _supports_pdl(device: torch.device) -> bool:
    """SM90+ Hopper/Blackwell supports Programmatic Dependent Launch (PDL)."""
    if not _HAS_GDC or device.type != "cuda" or torch.version.hip is not None:
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _PDL_CACHE[idx] if idx in _PDL_CACHE else None
    if cached is None:
        try:
            cached = int(torch.cuda.get_device_capability(idx)[0]) >= 9
        except Exception:
            cached = False
        _PDL_CACHE[idx] = cached
    return cached


def _get_cuda_ops():
    global _CUDA_OPS
    if _CUDA_OPS is None:
        try:
            from rtp_llm.ops.compute_ops import rtp_llm_ops

            _CUDA_OPS = rtp_llm_ops
        except ImportError:
            _CUDA_OPS = False
    return _CUDA_OPS if _CUDA_OPS is not False else None


def _supports_hy4_cuda(device: torch.device, avail_attr: str) -> bool:
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, avail_attr)
    cached = _CUDA_AVAIL_CACHE[key] if key in _CUDA_AVAIL_CACHE else None
    if cached is None:
        ops = _get_cuda_ops()
        if ops is None:
            cached = False
        else:
            try:
                avail_fn = ops.__dict__[avail_attr]
                cached = bool(avail_fn(int(idx)))
            except Exception:
                cached = False
        _CUDA_AVAIL_CACHE[key] = cached
    return cached


def _get_ihc_cuda_ops():
    return _get_cuda_ops()


def _supports_hy4_ihc_cuda(device: torch.device) -> bool:
    return _supports_hy4_cuda(device, "hy4_ihc_cuda_available")


def _get_score_cuda_ops():
    return _get_cuda_ops()


def _supports_hy4_score_cuda(device: torch.device) -> bool:
    return _supports_hy4_cuda(device, "hy4_indexer_cuda_available")


def _get_idx_cuda_ops():
    return _get_cuda_ops()


def _supports_hy4_idx_cuda(device: torch.device) -> bool:
    return _supports_hy4_cuda(device, "hy4_indexer_cuda_available")


if _HAS_TRITON:

    @triton.jit
    def _hy4_fill_1d_kernel(
        ptr,
        n_elems,
        fill_val,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        val = tl.full((BLOCK,), fill_val, dtype=ptr.dtype.element_ty)
        tl.store(ptr + offs, val, mask=mask)

    @triton.jit
    def _hy4_fill_i32_kernel(out_ptr, val, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        tl.store(out_ptr + offs, val, mask=offs < N)


def fill_1d_triton(tensor: torch.Tensor, value: int) -> None:
    """Zero-``at::native`` 1D Triton fill for uint8/int32 backing buffers."""
    n = int(tensor.numel())
    if n == 0:
        return
    block = 1024
    _hy4_fill_1d_kernel[(triton.cdiv(n, block),)](
        tensor, n, int(value), BLOCK=block, num_warps=4
    )


def fill_i32_triton(n: int, val: int, device: torch.device) -> torch.Tensor:
    """Zero-at::native constant int32 1-D fill via Triton."""
    dev = torch.device(device)
    if _HAS_TRITON and not torch.is_grad_enabled() and dev.type == "cuda":
        out = torch.empty((n,), dtype=torch.int32, device=dev)
        if n > 0:
            block = 1024
            _hy4_fill_i32_kernel[(triton.cdiv(n, block),)](
                out, int(val), int(n), BLOCK=block, num_warps=4
            )
        return out
    return torch.full((n,), int(val), dtype=torch.int32, device=dev)


class _OverlapStreamState:
    """Per-device reusable side stream and fork/join events for intra-layer overlap."""

    __slots__ = ("stream", "fork_event", "join_event")

    def __init__(self, device: torch.device):
        self.stream = torch.cuda.Stream(device=device)
        self.fork_event = torch.cuda.Event()
        self.join_event = torch.cuda.Event()


_OVERLAP_STATES: Dict[torch.device, _OverlapStreamState] = {}


def _normalize_cuda_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def prewarm_overlap_stream_state(
    device: torch.device,
) -> Optional[_OverlapStreamState]:
    """Allocate the per-device overlap stream/events outside CUDA Graph capture."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return None
    dev = _normalize_cuda_device(torch.device(device))
    if dev.type != "cuda":
        return None
    state = _OVERLAP_STATES[dev] if dev in _OVERLAP_STATES else None
    if state is not None:
        return state
    if torch.cuda.is_current_stream_capturing():
        return None
    state = _OverlapStreamState(dev)
    _OVERLAP_STATES[dev] = state
    return state


def get_overlap_stream_state(device: torch.device) -> Optional[_OverlapStreamState]:
    """Return cached overlap stream/events, creating lazily outside graph capture."""
    return prewarm_overlap_stream_state(device)
