"""Inkling-2 Mixed NVFP4 + MXFP8 Sparse MoE with SiTU Activation (SM103 Blackwell).

Supports both Inkling-2-Small (384E top-8, H=4608, I=2304; L0-39 NVFP4 / L40-47 MXFP8)
and Inkling-2-Mini (128E top-8, H=2304, I=1152; L0-19 NVFP4 / L20-23 MXFP8):

- Exact FP32 sigmoid top-k routing (BF16 Tensor-Core GEMM with FP32 accumulation +
  fused Triton ``tl.topk`` sigmoid/bias-only selection/unbiased renorm*route_scale/
  EP slot assignment with zero-atomic B=1 fast path).
- Exact FP32 Softcapped SwiGLU ("SiTU") directly on interleaved ``[g0, u0, g1, u1, ...]``
  gate_up rows: ``(4*tanh(g/4)) * sigmoid(g) * (25*tanh(u/25))`` (sigmoid sees raw ``g``).
- Native SM100/SM103 Blackwell block-scaled grouped GEMMs via FlashInfer CuteDSL
  ``grouped_gemm_nt_masked`` (direct ``capi_func`` launcher, tcgen05 UMMA, Blackwell MMA
  ``(rm, rk, 32, 4, 4)`` SF layout):
  - NVFP4: hardware PTX ``cvt.rn.satfinite.e2m1x2.f32`` + ``fouroversix_mae`` block-16
    scale selection, packed ``int32`` swizzled SF stores, single-pass active-slot SiTU+quant,
    FP32 L1 accumulator.
  - MXFP8: wide-tile block-32 UE8M0 quant, active-slot full-row SiTU+quant, FP32 L1
    accumulator.
- Reusable single-slab per-(device, stream) workspace with disjoint-lifetime buffer aliasing
  in eager mode and single-slab private-pool allocation in CUDA Graph capture; zero host
  syncs for all decode / capture and prefill T<=128.
"""

from __future__ import annotations

import ctypes
import inspect
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.rank_layout import Group

from .sconv import get_cuda_launch_ctx, launch_triton_fast, stride_spec, triton_ptr_spec

try:
    from rtp_llm.models_py.utils.cutlass import setup_cutlass_import_path

    setup_cutlass_import_path()
except Exception:
    pass

try:
    from flashinfer.cute_dsl.utils import get_cutlass_dtype as _get_cutlass_dtype
    from flashinfer.cute_dsl.utils import get_num_sm as _get_num_sm
    from flashinfer.gemm.kernels.grouped_gemm_masked_blackwell import (
        get_cute_dsl_compiled_masked_gemm_kernel as _get_compiled_masked_gemm,
    )
    from flashinfer.gemm.kernels.grouped_gemm_masked_blackwell import (
        grouped_gemm_nt_masked as _flashinfer_grouped_gemm_nt_masked,
    )

    _MASKED_GEMM_HAS_NUM_RANKS = (
        "num_ranks" in inspect.signature(_get_compiled_masked_gemm).parameters
    )
    _HAS_FLASHINFER_GROUPED_GEMM = True
except Exception:
    _get_compiled_masked_gemm = None
    _flashinfer_grouped_gemm_nt_masked = None
    _get_cutlass_dtype = None
    _get_num_sm = None
    _MASKED_GEMM_HAS_NUM_RANKS = False
    _HAS_FLASHINFER_GROUPED_GEMM = False


_NVFP4_MAX = 6.0
_FP8_E4M3_MAX = 448.0
_NVFP4_GLOBAL_DENOM = _NVFP4_MAX * _FP8_E4M3_MAX  # 2688.0
_TOPK_NORM_EPS = 1e-20
_WORKSPACE_ALIGN = 256

_FP4_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

# Discrete m_cap buckets minimize CuteDSL JIT compilation count while bounding
# workspace size across decode (B<=64) and prefill (T up to 4096+).
_M_CAP_BUCKETS = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
)
_PREFILL_MOE_CHUNK = 4096


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _align_up(n: int, align: int = _WORKSPACE_ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def _bucket_m_cap(m: int) -> int:
    for b in _M_CAP_BUCKETS:
        if m <= b:
            return b
    return _ceil_div(m, 512) * 512


def _is_blackwell_sm100_sm103(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return major == 10 and minor in (0, 3, 7)


# ---------------------------------------------------------------------------
# Reusable single-slab workspace (eager per-(device, stream) / graph private)
# ---------------------------------------------------------------------------


class _EagerSlabPool:
    """Grow-only reusable raw uint8 slab pool + view cache for eager sequential execution."""

    __slots__ = (
        "route_slab",
        "assign_slab",
        "compute_slab",
        "route_views",
        "assign_views",
        "compute_views",
    )

    def __init__(self) -> None:
        self.route_slab: Optional[torch.Tensor] = None
        self.assign_slab: Optional[torch.Tensor] = None
        self.compute_slab: Optional[torch.Tensor] = None
        self.route_views: Dict[Tuple[Any, ...], Tuple[torch.Tensor, ...]] = {}
        self.assign_views: Dict[Tuple[int, int, int], Tuple[torch.Tensor, ...]] = {}
        self.compute_views: Dict[
            Tuple[str, int, int, int, int], Tuple[torch.Tensor, ...]
        ] = {}

    def get_route_slab(self, nbytes: int, device: torch.device) -> torch.Tensor:
        if self.route_slab is None or self.route_slab.numel() < nbytes:
            self.route_slab = torch.empty((nbytes,), dtype=torch.uint8, device=device)
            self.route_views.clear()
        return self.route_slab

    def get_assign_slab(self, nbytes: int, device: torch.device) -> torch.Tensor:
        if self.assign_slab is None or self.assign_slab.numel() < nbytes:
            self.assign_slab = torch.empty((nbytes,), dtype=torch.uint8, device=device)
            self.assign_views.clear()
        return self.assign_slab

    def get_compute_slab(self, nbytes: int, device: torch.device) -> torch.Tensor:
        if self.compute_slab is None or self.compute_slab.numel() < nbytes:
            self.compute_slab = torch.empty((nbytes,), dtype=torch.uint8, device=device)
            self.compute_views.clear()
        return self.compute_slab


_EAGER_SLAB_POOLS: Dict[Tuple[int, int], _EagerSlabPool] = {}


def _get_eager_pool(device: torch.device, stream_ptr: int) -> _EagerSlabPool:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, stream_ptr)
    if key not in _EAGER_SLAB_POOLS:
        _EAGER_SLAB_POOLS[key] = _EagerSlabPool()
    return _EAGER_SLAB_POOLS[key]


def _slice_tensor(
    slab: torch.Tensor, offset: int, shape: Tuple[int, ...], dtype: torch.dtype
) -> Tuple[torch.Tensor, int]:
    numel = 1
    for d in shape:
        numel *= d
    nbytes = numel * dtype.itemsize
    t = slab[offset : offset + nbytes].view(dtype).view(shape)
    return t, _align_up(offset + nbytes)


# ---------------------------------------------------------------------------
# Fast direct-launcher cache for Triton kernels (skips JITFunction.run overhead)
# ---------------------------------------------------------------------------

# Maps (kernel, dev_idx, constexpr_vals, spec_key, num_warps, launch_pdl) ->
#   (launch_fn, fn_handle, coop, pdl, packed_metadata) or None if unsupported.
_launch_triton_fast = launch_triton_fast


# ---------------------------------------------------------------------------
# Fast direct-capi_func CuteDSL masked grouped GEMM launcher
# ---------------------------------------------------------------------------


class _FastCuteGemmLauncher:
    """Zero-overhead CuteDSL grouped GEMM launcher bypassing Python pointer wrapping.

    Lazily binds ``executor.capi_func`` after the first warm invocation through
    FlashInfer's ``tensor_api`` (which initializes the CUDA module on the active
    device). Subsequent eager and CUDA Graph launches write only raw device
    pointer ints into a pre-allocated ``ctypes`` argument array and invoke
    ``capi_func`` directly (~3x lower CPU dispatch overhead, 100% CUDA Graph safe).
    """

    __slots__ = (
        "_tensor_api",
        "_has_alpha",
        "_capi_func",
        "_val_bufs",
        "_packed_args",
        "_cuda_result",
        "_has_cuda_result",
        "_bound",
        "_bind_failed",
    )

    def __init__(self, tensor_api: Callable, has_alpha: bool) -> None:
        self._tensor_api = tensor_api
        self._has_alpha = has_alpha
        self._capi_func = None
        self._val_bufs = None
        self._packed_args = None
        self._cuda_result = None
        self._has_cuda_result = False
        self._bound = False
        self._bind_failed = False

    def _try_bind(self) -> None:
        if self._bound or self._bind_failed:
            return
        try:
            closure = self._tensor_api.__closure__
            freevars = self._tensor_api.__code__.co_freevars
            if closure is None:
                self._bind_failed = True
                return
            kernel_obj = None
            for cell, name in zip(closure, freevars):
                if name == "kernel":
                    kernel_obj = cell.cell_contents
                    break
            if kernel_obj is None:
                self._bind_failed = True
                return
            executor = kernel_obj._default_executor
            if executor is None:
                return  # Wait until first tensor_api call initializes _default_executor.
            capacity = executor._tls.capacity
            num_extra = executor._num_extra_args
            expected_base = 8 if self._has_alpha else 7
            if capacity - num_extra != expected_base:
                self._bind_failed = True
                return

            val_bufs = [ctypes.c_void_p(0) for _ in range(expected_base)]
            packed_args = (ctypes.c_void_p * capacity)()
            for i in range(expected_base):
                packed_args[i] = ctypes.addressof(val_bufs[i])
            idx = expected_base
            has_cuda_result = bool(executor._has_cuda_result)
            if has_cuda_result:
                packed_args[idx] = executor._cuda_result_addr
                idx += 1
            kernel_ptrs = executor._kernel_ptrs
            if kernel_ptrs is not None:
                for kp in kernel_ptrs:
                    packed_args[idx] = kp
                    idx += 1

            self._capi_func = executor.capi_func
            self._val_bufs = val_bufs
            self._packed_args = packed_args
            self._cuda_result = executor.cuda_result if has_cuda_result else None
            self._has_cuda_result = has_cuda_result
            self._bound = True
        except Exception:
            self._bind_failed = True

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        sfa: torch.Tensor,
        sfb: torch.Tensor,
        c: torch.Tensor,
        masked_m: torch.Tensor,
        alpha: Optional[torch.Tensor] = None,
        stream_ptr: int = 0,
    ) -> None:
        if self._bound:
            if stream_ptr == 0:
                _, stream_ptr, _ = get_cuda_launch_ctx(a.device)
            bufs = self._val_bufs
            bufs[0].value = a.data_ptr()
            bufs[1].value = b.data_ptr()
            bufs[2].value = sfa.data_ptr()
            bufs[3].value = sfb.data_ptr()
            bufs[4].value = c.data_ptr()
            bufs[5].value = masked_m.data_ptr()
            if self._has_alpha:
                bufs[6].value = alpha.data_ptr()
                bufs[7].value = stream_ptr
            else:
                bufs[6].value = stream_ptr
            self._capi_func(self._packed_args)
            if self._has_cuda_result and self._cuda_result.value != 0:
                raise RuntimeError(
                    f"FlashInfer CuteDSL grouped_gemm_nt_masked failed with CUDA error {self._cuda_result.value}"
                )
            return

        # First call (or fallback): invoke FlashInfer's tensor_api, then bind direct launcher.
        self._tensor_api(
            a_tensor_gpu=a.permute(1, 2, 0),
            b_tensor_gpu=b.permute(1, 2, 0),
            sfa_tensor_gpu=sfa.permute(3, 4, 1, 5, 2, 0),
            sfb_tensor_gpu=sfb.permute(3, 4, 1, 5, 2, 0),
            masked_m_tensor_gpu=masked_m,
            dst_signals_tensor_gpu=None,
            c_tensor_gpu=c.permute(1, 2, 0),
            alpha_tensor_gpu=alpha,
        )
        if not torch.cuda.is_current_stream_capturing():
            self._try_bind()


# ---------------------------------------------------------------------------
# Blackwell MMA block scale swizzle helpers
# ---------------------------------------------------------------------------


def swizzle_blackwell_block_scale(scale: torch.Tensor) -> torch.Tensor:
    """Convert linear block scales ``[L, MN, Kb]`` to Blackwell MMA swizzled layout.

    Returns a contiguous tensor of physical shape ``[L, rm, rk, 32, 4, 4]`` where
    ``rm = ceil(MN / 128)`` and ``rk = ceil(Kb / 4)``. Passing
    ``.permute(3, 4, 1, 5, 2, 0)`` yields the logical ``(32, 4, rm, 4, rk, L)``
    view expected by FlashInfer ``grouped_gemm_nt_masked``.
    """
    assert (
        scale.dim() == 3
    ), f"Expected 3D scale tensor [L, MN, Kb], got {tuple(scale.shape)}"
    l, mn, kb = scale.shape
    rm = _ceil_div(mn, 128)
    rk = _ceil_div(kb, 4)
    pad_mn = rm * 128 - mn
    pad_kb = rk * 4 - kb
    if pad_mn or pad_kb:
        scale_pad = F.pad(scale, (0, pad_kb, 0, pad_mn), value=0)
    else:
        scale_pad = scale
    return scale_pad.reshape(l, rm, 4, 32, rk, 4).permute(0, 1, 4, 3, 2, 5).contiguous()


def unswizzle_blackwell_block_scale(
    swizzled: torch.Tensor, mn: int, kb: int
) -> torch.Tensor:
    """Inverse of ``swizzle_blackwell_block_scale``: ``[L, rm, rk, 32, 4, 4]`` -> ``[L, mn, kb]``."""
    l, rm, rk, m32, m4, k4 = swizzled.shape
    assert (m32, m4, k4) == (32, 4, 4)
    linear = swizzled.permute(0, 1, 4, 3, 2, 5).reshape(l, rm * 128, rk * 4)
    return linear[:, :mn, :kb].contiguous()


# ---------------------------------------------------------------------------
# Pure-PyTorch dequantization and exact reference functions
# ---------------------------------------------------------------------------


def dequantize_inkling2_nvfp4(
    weight_u8: torch.Tensor,
    scale_e4m3: torch.Tensor,
    amax: torch.Tensor,
    denom: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize Inkling-2 NVFP4 weight ``[E, N, K//2]`` uint8 -> ``[E, N, K]``.

    Even elements occupy the low nibble (``b & 0xF``) and odd elements occupy the
    high nibble (``(b >> 4) & 0xF``). Per-expert global scale is ``amax / denom``.
    """
    assert weight_u8.dtype == torch.uint8
    lut = torch.tensor(_FP4_E2M1_LUT, device=weight_u8.device, dtype=torch.float32)
    lo = lut[(weight_u8 & 0x0F).long()]
    hi = lut[((weight_u8 >> 4) & 0x0F).long()]
    unpacked = torch.stack((lo, hi), dim=-1).reshape(
        *weight_u8.shape[:-1], weight_u8.shape[-1] * 2
    )
    sf = scale_e4m3.to(torch.float32).repeat_interleave(16, dim=-1)
    if denom is not None:
        scale2 = amax.to(torch.float32) / denom.to(
            device=amax.device, dtype=torch.float32
        )
    else:
        scale2 = amax.to(torch.float32) / _NVFP4_GLOBAL_DENOM
    while scale2.dim() < unpacked.dim():
        scale2 = scale2.unsqueeze(-1)
    return (unpacked * sf * scale2).to(dtype)


def dequantize_inkling2_mxfp8(
    weight_fp8: torch.Tensor,
    scale_u8: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize Inkling-2 MXFP8 weight ``[E, N, K]`` FP8 + ``[E, N, K//32]`` UE8M0 -> ``[E, N, K]``."""
    assert weight_fp8.dtype == torch.float8_e4m3fn
    assert scale_u8.dtype == torch.uint8
    sf_f32 = (scale_u8.to(torch.int32) << 23).view(torch.float32)
    sf = sf_f32.repeat_interleave(32, dim=-1)
    return (weight_fp8.to(torch.float32) * sf).to(dtype)


def _fake_quant_nvfp4_fouroversix_mae(x: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch reference for per-token NVFP4 block-16 ``fouroversix_mae`` quantization."""
    x_f32 = x.to(torch.float32)
    rows, k = x_f32.shape
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    v = torch.where(
        amax > 0.0, x_f32 * (_NVFP4_GLOBAL_DENOM / amax.clamp(min=1e-30)), 0.0
    )
    vb = v.reshape(rows, k // 16, 16)
    bmax = vb.abs().amax(dim=-1, keepdim=True)
    lut = torch.tensor(_FP4_E2M1_LUT[:8], device=x.device, dtype=torch.float32)

    def _q_e2m1(u: torch.Tensor) -> torch.Tensor:
        ax = u.abs()
        code = (
            (ax > 0.25).long()
            + (ax >= 0.75).long()
            + (ax > 1.25).long()
            + (ax >= 1.75).long()
            + (ax > 2.5).long()
            + (ax >= 3.5).long()
            + (ax > 5.0).long()
        )
        return torch.where(u < 0.0, -lut[code], lut[code])

    s6 = (bmax / 6.0).clamp(max=_FP8_E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)
    q6 = _q_e2m1(torch.where(s6 > 0.0, vb / s6.clamp(min=1e-30), 0.0)) * s6
    err6 = (vb - q6).abs().sum(dim=-1, keepdim=True)

    s4 = (
        (bmax * 0.25).clamp(max=_FP8_E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)
    )
    q4 = _q_e2m1(torch.where(s4 > 0.0, vb / s4.clamp(min=1e-30), 0.0)) * s4
    err4 = (vb - q4).abs().sum(dim=-1, keepdim=True)

    q = torch.where(err4 < err6, q4, q6)
    return q.reshape(rows, k) * (amax / _NVFP4_GLOBAL_DENOM)


def _fake_quant_mxfp8(x: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch reference for MXFP8 block-32 UE8M0 quantization."""
    x_f32 = x.to(torch.float32)
    rows, k = x_f32.shape
    xb = x_f32.reshape(rows, k // 32, 32)
    bmax = xb.abs().amax(dim=-1, keepdim=True)
    s_raw = (bmax / _FP8_E4M3_MAX).clamp(min=1e-30)
    bits = s_raw.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = torch.where(bmax > 0.0, exp.clamp(1, 253), torch.full_like(exp, 127))
    s = (exp << 23).view(torch.float32)
    xq = (xb / s).to(torch.float8_e4m3fn).to(torch.float32) * s
    return xq.reshape(rows, k)


def inkling2_router_reference(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor] = None,
    top_k: int = 8,
    route_scale: float = 8.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 sigmoid top-k router matching ``modeling_inkling2.py``.

    Returns ``(topk_weights [T, top_k] fp32, topk_indices [T, top_k] int64)``.
    Bias is used ONLY for top-k selection, never added to the output weights.
    """
    logits = F.linear(x.to(torch.float32), gate_weight.to(torch.float32))
    scores = torch.sigmoid(logits)
    biased = scores + gate_bias.to(torch.float32) if gate_bias is not None else scores
    topk_idx = torch.topk(biased, k=top_k, dim=-1).indices
    topk_w = scores.gather(1, topk_idx)
    topk_w = (
        topk_w / (topk_w.sum(dim=-1, keepdim=True) + _TOPK_NORM_EPS)
    ) * route_scale
    return topk_w, topk_idx


def inkling2_situ_reference(
    gate_up: torch.Tensor,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
) -> torch.Tensor:
    """Exact FP32 Softcapped SwiGLU (SiTU) on interleaved ``[..., 2*I]`` input.

    ``g = gate_up[..., 0::2]``, ``u = gate_up[..., 1::2]``.
    ``SiTU(g, u) = (gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))``.
    Note: ``sigmoid`` receives UNCAPPED ``g``.
    """
    orig_dtype = gate_up.dtype
    g = gate_up[..., 0::2].to(torch.float32)
    u = gate_up[..., 1::2].to(torch.float32)
    sig_g = torch.sigmoid(g)
    g_cap = gate_softcap * torch.tanh(g / gate_softcap) if gate_softcap > 0 else g
    u_cap = up_softcap * torch.tanh(u / up_softcap) if up_softcap > 0 else u
    return (g_cap * sig_g * u_cap).to(orig_dtype)


def inkling2_moe_reference(
    x: torch.Tensor,
    scheme: str,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_amax: Optional[torch.Tensor] = None,
    w13_denom: Optional[torch.Tensor] = None,
    w2_amax: Optional[torch.Tensor] = None,
    w2_denom: Optional[torch.Tensor] = None,
    top_k: int = 8,
    route_scale: float = 8.0,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
    ep_rank: int = 0,
    ep_size: int = 1,
    quantize_activations: bool = False,
    topk_w: Optional[torch.Tensor] = None,
    topk_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pure-PyTorch reference for Inkling-2 NVFP4/MXFP8 Sparse MoE.

    - ``quantize_activations=False`` (default): dequantized BF16 reference (W4A16/W8A16)
      matching ``modeling_inkling2.py``.
    - ``quantize_activations=True``: exact FP32 fake-quantized W4A4 (``fouroversix_mae``)
      or W8A8 (MXFP8) reference matching ``hf_quant_config.json`` activation quantization.
    """
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1])
    num_tokens, hidden_size = x_2d.shape
    if num_tokens == 0:
        return x.new_empty(orig_shape)

    if topk_w is None or topk_idx is None:
        topk_w, topk_idx = inkling2_router_reference(
            x_2d, gate_weight, gate_bias, top_k=top_k, route_scale=route_scale
        )

    num_local_experts = w13_weight.shape[0]
    ep_start = ep_rank * num_local_experts
    ep_end = ep_start + num_local_experts
    scheme_l = scheme.lower()

    out_f32 = torch.zeros(
        (num_tokens, hidden_size), dtype=torch.float32, device=x.device
    )

    flat_idx = topk_idx.reshape(-1)
    flat_w = topk_w.reshape(-1)
    token_ids = torch.arange(num_tokens, device=x.device).repeat_interleave(top_k)

    local_mask = (flat_idx >= ep_start) & (flat_idx < ep_end)
    if not bool(local_mask.any()):
        return out_f32.to(x.dtype).reshape(orig_shape)

    local_e = flat_idx[local_mask] - ep_start
    local_t = token_ids[local_mask]
    local_w = flat_w[local_mask]

    unique_experts = torch.unique(local_e).tolist()

    if quantize_activations:
        compute_dtype = torch.float32
        x_in = (
            _fake_quant_nvfp4_fouroversix_mae(x_2d)
            if scheme_l == "nvfp4"
            else _fake_quant_mxfp8(x_2d)
        )
    else:
        compute_dtype = torch.bfloat16
        x_in = x_2d.to(torch.bfloat16)

    for e in unique_experts:
        sel = local_e == e
        t_sel = local_t[sel]
        w_sel = local_w[sel]
        xe = x_in[t_sel]

        if scheme_l == "nvfp4":
            assert w13_amax is not None and w2_amax is not None
            w13_e = dequantize_inkling2_nvfp4(
                w13_weight[e : e + 1],
                w13_scale[e : e + 1],
                w13_amax[e : e + 1],
                denom=w13_denom,
                dtype=compute_dtype,
            )[0]
            w2_e = dequantize_inkling2_nvfp4(
                w2_weight[e : e + 1],
                w2_scale[e : e + 1],
                w2_amax[e : e + 1],
                denom=w2_denom,
                dtype=compute_dtype,
            )[0]
        elif scheme_l == "mxfp8":
            w13_e = dequantize_inkling2_mxfp8(
                w13_weight[e : e + 1], w13_scale[e : e + 1], dtype=compute_dtype
            )[0]
            w2_e = dequantize_inkling2_mxfp8(
                w2_weight[e : e + 1], w2_scale[e : e + 1], dtype=compute_dtype
            )[0]
        else:
            raise ValueError(f"Unsupported Inkling-2 MoE scheme: {scheme!r}")

        gate_up = F.linear(xe, w13_e)
        act = inkling2_situ_reference(
            gate_up, gate_softcap=gate_softcap, up_softcap=up_softcap
        )
        if quantize_activations:
            act = (
                _fake_quant_nvfp4_fouroversix_mae(act)
                if scheme_l == "nvfp4"
                else _fake_quant_mxfp8(act)
            )
        down = F.linear(act, w2_e).to(torch.float32)
        out_f32.index_add_(0, t_sel, down * w_sel.unsqueeze(-1))

    return out_f32.to(x.dtype).reshape(orig_shape)


# ---------------------------------------------------------------------------
# Triton kernels: Fused tl.topk Router + Slot Assignment, SM103 PTX NVFP4
# fouroversix_mae, Wide-Tile MXFP8, Single-Pass Active-Slot SiTU + Quant,
# and Streaming FP32 Combine
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=("B",))
def _decode_router_gemm_pdl_kernel(
    x_ptr,  # [1, H] BF16
    w_ptr,  # [E, H] BF16 row-major
    out_ptr,  # [1, E] FP32
    stride_x_b: tl.int64,
    stride_w_e: tl.int64,
    stride_o_b: tl.int64,
    B,
    E,
    H,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """High-parallel BF16->FP32 decode router GEMV (eliminates cublasLt splitKreduce) + PDL."""
    pid_e = tl.program_id(0)
    e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    k_offs = tl.arange(0, BLOCK_K)
    acc = tl.zeros([BLOCK_E], dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        ks = k0 + k_offs
        km = ks < H
        xv = tl.load(x_ptr + ks, mask=km, other=0.0).to(tl.float32)
        wv = tl.load(
            w_ptr + e_offs[:, None] * stride_w_e + ks[None, :],
            mask=e_mask[:, None] & km[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    tl.store(out_ptr + e_offs, acc, mask=e_mask)
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=("route_scale", "ep_start", "num_local_experts"))
def _fused_sigmoid_topk_assign_kernel(
    logits_ptr,
    bias_ptr,
    topk_idx_ptr,
    topk_w_ptr,
    slot_map_ptr,
    masked_m_ptr,
    route_scale,
    ep_start,
    num_local_experts,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_POW2: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ASSIGN_SLOTS: tl.constexpr,
    SINGLE_TOKEN: tl.constexpr,
    USE_PDL: tl.constexpr,
    WAIT_PDL: tl.constexpr = False,
):
    """Fused FP32 sigmoid + bias-only ``tl.topk`` + unbiased renorm*scale (+ EP slot assign)."""
    if WAIT_PDL:
        tl.extra.cuda.gdc_wait()
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < NUM_EXPERTS
    row_ptr = logits_ptr + t * NUM_EXPERTS

    logits = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
    scores = tl.sigmoid(logits)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        biased = scores + bias
    else:
        biased = scores
    biased = tl.where(mask, biased, -float("inf"))

    # Order-preserving IEEE-754 float32 -> uint32 key (smaller expert index wins ties).
    b_u32 = biased.to(tl.uint32, bitcast=True)
    b_key = tl.where((b_u32 & 0x80000000) == 0, b_u32 | 0x80000000, ~b_u32)
    packed = (b_key.to(tl.uint64) << 32) | (65535 - offs.to(tl.uint64))
    top_packed = tl.topk(packed, TOP_K_POW2)
    top_idx = (65535 - (top_packed & 65535)).to(tl.int32)

    k_offs = tl.arange(0, TOP_K_POW2)
    k_mask = k_offs < TOP_K

    # Single vectorized load of the selected logits; normalize unbiased weights in registers.
    safe_idx = tl.where(k_mask, top_idx, 0)
    top_logits = tl.load(row_ptr + safe_idx, mask=k_mask, other=0.0).to(tl.float32)
    top_scores = tl.where(k_mask, tl.sigmoid(top_logits), 0.0)
    w_sum = tl.sum(top_scores, axis=0)
    top_w = top_scores * (route_scale / (w_sum + 1e-20))

    out_base = t * TOP_K
    tl.store(topk_idx_ptr + out_base + k_offs, top_idx, mask=k_mask)
    tl.store(topk_w_ptr + out_base + k_offs, top_w, mask=k_mask)

    if ASSIGN_SLOTS:
        e_local = top_idx - ep_start
        is_local = k_mask & (e_local >= 0) & (e_local < num_local_experts)
        if SINGLE_TOKEN:
            # Write 0/1 to ALL masked_m[0:num_local_experts] directly — eliminates masked_m.zero_()!
            m_hit = tl.sum(
                (offs[:, None] == e_local[None, :]) & is_local[None, :], axis=1
            ).to(tl.int32)
            tl.store(masked_m_ptr + offs, m_hit, mask=offs < num_local_experts)
            slot = tl.where(is_local, 0, -1)
            tl.store(slot_map_ptr + out_base + k_offs, slot.to(tl.int32), mask=k_mask)
        else:
            slot = tl.atomic_add(masked_m_ptr + e_local, 1, mask=is_local)
            slot = tl.where(is_local, slot, -1)
            tl.store(slot_map_ptr + out_base + k_offs, slot.to(tl.int32), mask=k_mask)


@triton.jit(do_not_specialize=("ep_start", "num_local_experts"))
def _assign_ep_slots_kernel(
    topk_idx_ptr,
    slot_map_ptr,
    masked_m_ptr,
    ep_start,
    num_local_experts,
    TOP_K: tl.constexpr,
    TOP_K_POW2: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Assign local-expert slots from gathered ``topk_idx [N, K]`` (skips ``-1`` padding)."""
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0).to(tl.int64)
    k_offs = tl.arange(0, TOP_K_POW2)
    k_mask = k_offs < TOP_K
    base = t * TOP_K
    top_idx = tl.load(topk_idx_ptr + base + k_offs, mask=k_mask, other=-1)
    e_local = top_idx - ep_start
    is_local = k_mask & (top_idx >= 0) & (e_local >= 0) & (e_local < num_local_experts)
    slot = tl.atomic_add(masked_m_ptr + e_local, 1, mask=is_local)
    slot = tl.where(is_local, slot, -1)
    tl.store(slot_map_ptr + base + k_offs, slot.to(tl.int32), mask=k_mask)


@triton.jit
def _ptx_tanh_f32(x):
    """Hardware SFU PTX ``tanh.approx.f32`` (max error ~7.6e-6, cos=0.99999988 vs FP32 tanh)."""
    return tl.inline_asm_elementwise(
        asm="tanh.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _ptx_fp4_quant_dequant_pair(lo_f32, hi_f32):
    """Hardware SM100/SM103 PTX: 2x FP32 -> packed E2M1x2 uint8 + 2x dequantized FP32."""
    # cvt.rn.satfinite.e2m1x2.f32 d, a, b packs b into low nibble (0..3) and a into high nibble (4..7).
    packed_u8, deq_lo_f16, deq_hi_f16 = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b8 p;
            .reg .b32 h2;
            .reg .b16 h0, h1;
            cvt.rn.satfinite.e2m1x2.f32 p, $4, $3;
            cvt.rn.f16x2.e2m1x2 h2, p;
            mov.b32 {h0, h1}, h2;
            cvt.u32.u8 $0, p;
            mov.b16 $1, h0;
            mov.b16 $2, h1;
        }
        """,
        constraints="=r,=h,=h,f,f",
        args=[lo_f32, hi_f32],
        dtype=(tl.uint32, tl.float16, tl.float16),
        is_pure=True,
        pack=1,
    )
    return packed_u8.to(tl.uint8), deq_lo_f16.to(tl.float32), deq_hi_f16.to(tl.float32)


@triton.jit
def _nvfp4_fouroversix_ptx_block16(v_blocks):
    """Hardware-accelerated SM100/SM103 block-16 NVFP4 ``fouroversix_mae`` quantization.

    Args:
        v_blocks: FP32 tensor ``(N_BLK, 16)`` pre-normalized to ``[-2688, 2688]``.

    Returns:
        packed_u8: ``(N_BLK * 8,)`` uint8 (even elem in low nibble, odd in high nibble).
        sf_e4m3: ``(N_BLK,)`` float8e4nv block scale factors.
    """
    b_max = tl.max(tl.abs(v_blocks), axis=1)
    v_lo, v_hi = tl.split(tl.reshape(v_blocks, (v_blocks.shape[0], 8, 2)))

    # Candidate 6: standard NVFP4 scaling block max to 6.0
    s6_fp8 = tl.minimum(b_max * (1.0 / 6.0), 448.0).to(tl.float8e4nv)
    s6_f32 = s6_fp8.to(tl.float32)
    inv_s6 = tl.where(s6_f32 > 0.0, 1.0 / s6_f32, 0.0)
    p6_u8, d6_lo, d6_hi = _ptx_fp4_quant_dequant_pair(
        v_lo * inv_s6[:, None], v_hi * inv_s6[:, None]
    )
    err6 = tl.sum(
        tl.abs(v_lo - d6_lo * s6_f32[:, None]) + tl.abs(v_hi - d6_hi * s6_f32[:, None]),
        axis=1,
    )

    # Candidate 4: Four-Over-Six scaling block max to 4.0 (clamped to E4M3 max 448.0)
    s4_fp8 = tl.minimum(b_max * 0.25, 448.0).to(tl.float8e4nv)
    s4_f32 = s4_fp8.to(tl.float32)
    inv_s4 = tl.where(s4_f32 > 0.0, 1.0 / s4_f32, 0.0)
    p4_u8, d4_lo, d4_hi = _ptx_fp4_quant_dequant_pair(
        v_lo * inv_s4[:, None], v_hi * inv_s4[:, None]
    )
    err4 = tl.sum(
        tl.abs(v_lo - d4_lo * s4_f32[:, None]) + tl.abs(v_hi - d4_hi * s4_f32[:, None]),
        axis=1,
    )

    use_4 = err4 < err6
    sf_e4m3 = tl.where(use_4, s4_fp8, s6_fp8)
    packed = tl.where(use_4[:, None], p4_u8, p6_u8)
    return tl.reshape(packed, (v_blocks.shape[0] * 8,)), sf_e4m3


@triton.jit
def _row_amax_kernel(
    x_ptr,
    amax_ptr,
    H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Per-token abs-max reduction used ahead of 2D parallel NVFP4 quant for wide H small-B."""
    t = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + t * H
    NUM_TILES: tl.constexpr = (H + BLOCK_K - 1) // BLOCK_K
    a_max = tl.zeros((), dtype=tl.float32)
    k_base = tl.arange(0, BLOCK_K)
    for tile in tl.static_range(NUM_TILES):
        k_offs = tile * BLOCK_K + k_base
        vals = tl.load(x_row + k_offs, mask=k_offs < H, other=0.0).to(tl.float32)
        a_max = tl.maximum(a_max, tl.max(tl.abs(vals), axis=0))
    if USE_PDL:
        # Ensure preceding router kernel completes before chaining 2D quant+scatter.
        tl.extra.cuda.gdc_wait()
    tl.store(amax_ptr + t, a_max)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=("m_cap", "rm", "rk", "ep_start"))
def _quant_scatter_nvfp4_2d_kernel(
    x_ptr,
    tok_amax_ptr,
    topk_idx_ptr,
    slot_map_ptr,
    a_q_ptr,
    a_sf_i32_ptr,
    a_amax_ptr,
    m_cap,
    rm,
    rk,
    ep_start,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_BLOCKS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """2D K-parallel SM103 PTX NVFP4 quant + scatter for wide-H small-batch decode."""
    t = tl.program_id(0).to(tl.int64)
    k_tile = tl.program_id(1).to(tl.int64)
    BLOCK_K: tl.constexpr = BLOCK_BLOCKS * 16
    K_BLOCKS: tl.constexpr = H // 16
    H_HALF: tl.constexpr = H // 2
    I32_PER_TILE: tl.constexpr = BLOCK_BLOCKS // 4

    k_offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    vals = tl.load(x_ptr + t * H + k_offs, mask=k_offs < H, other=0.0).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    a_max = tl.load(tok_amax_ptr + t)
    inv_amax = tl.where(a_max > 0.0, 2688.0 / a_max, 0.0)
    packed_u8, sf_e4m3 = _nvfp4_fouroversix_ptx_block16(
        tl.reshape(vals * inv_amax, (BLOCK_BLOCKS, 16))
    )

    byte_offs = k_tile * (BLOCK_BLOCKS * 8) + tl.arange(0, BLOCK_BLOCKS * 8)
    byte_mask = byte_offs < H_HALF
    kb_offs = k_tile * BLOCK_BLOCKS + tl.arange(0, BLOCK_BLOCKS)
    sf_u8 = tl.where(
        kb_offs < K_BLOCKS,
        sf_e4m3.to(tl.uint8, bitcast=True),
        tl.zeros((BLOCK_BLOCKS,), dtype=tl.uint8),
    )
    packed_sf = tl.sum(
        tl.reshape(sf_u8, (I32_PER_TILE, 4)).to(tl.int32)
        << (tl.arange(0, 4)[None, :] * 8),
        axis=1,
    )
    rk_offs = k_tile * I32_PER_TILE + tl.arange(0, I32_PER_TILE)
    rk_mask = rk_offs < rk

    top_base = t * TOP_K
    for tk in tl.static_range(TOP_K):
        slot = tl.load(slot_map_ptr + top_base + tk)
        if slot >= 0:
            e_local = tl.load(topk_idx_ptr + top_base + tk) - ep_start
            e64 = e_local.to(tl.int64)
            em = e64 * m_cap + slot
            if k_tile == 0:
                tl.store(a_amax_ptr + em, a_max)
            tl.store(a_q_ptr + em * H_HALF + byte_offs, packed_u8, mask=byte_mask)
            r_m = slot // 128
            m_rem = slot % 128
            sf_i32_base = (
                (e64 * rm + r_m) * (rk * 128) + (m_rem % 32) * 4 + (m_rem // 32)
            )
            tl.store(
                a_sf_i32_ptr + sf_i32_base + rk_offs * 128, packed_sf, mask=rk_mask
            )


@triton.jit(do_not_specialize=("m_cap", "rm", "rk", "ep_start"))
def _quant_scatter_nvfp4_kernel(
    x_ptr,
    topk_idx_ptr,
    slot_map_ptr,
    a_q_ptr,
    a_sf_i32_ptr,
    a_amax_ptr,
    m_cap,
    rm,
    rk,
    ep_start,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_BLOCKS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Per-token SM103 PTX NVFP4 fouroversix_mae quant + scatter + packed int32 swizzled SF."""
    t = tl.program_id(0).to(tl.int64)
    BLOCK_K: tl.constexpr = BLOCK_BLOCKS * 16
    K_BLOCKS: tl.constexpr = H // 16
    H_HALF: tl.constexpr = H // 2
    NUM_TILES: tl.constexpr = (H + BLOCK_K - 1) // BLOCK_K
    I32_PER_TILE: tl.constexpr = BLOCK_BLOCKS // 4

    x_row = x_ptr + t * H
    top_base = t * TOP_K

    if NUM_TILES == 1:
        k_offs = tl.arange(0, BLOCK_K)
        vals = tl.load(x_row + k_offs, mask=k_offs < H, other=0.0).to(tl.float32)
        vals = tl.where(k_offs < H, vals, 0.0)
        a_max = tl.max(tl.abs(vals), axis=0)
        inv_amax = tl.where(a_max > 0.0, 2688.0 / a_max, 0.0)
        packed_u8, sf_e4m3 = _nvfp4_fouroversix_ptx_block16(
            tl.reshape(vals * inv_amax, (BLOCK_BLOCKS, 16))
        )

        kb_offs = tl.arange(0, BLOCK_BLOCKS)
        sf_u8 = tl.where(
            kb_offs < K_BLOCKS,
            sf_e4m3.to(tl.uint8, bitcast=True),
            tl.zeros((BLOCK_BLOCKS,), dtype=tl.uint8),
        )
        packed_sf = tl.sum(
            tl.reshape(sf_u8, (I32_PER_TILE, 4)).to(tl.int32)
            << (tl.arange(0, 4)[None, :] * 8),
            axis=1,
        )

        byte_offs = tl.arange(0, BLOCK_BLOCKS * 8)
        byte_mask = byte_offs < H_HALF
        rk_offs = tl.arange(0, I32_PER_TILE)
        rk_mask = rk_offs < rk

        if USE_PDL:
            tl.extra.cuda.gdc_wait()

        for tk in tl.static_range(TOP_K):
            slot = tl.load(slot_map_ptr + top_base + tk)
            if slot >= 0:
                e_local = tl.load(topk_idx_ptr + top_base + tk) - ep_start
                e64 = e_local.to(tl.int64)
                em = e64 * m_cap + slot
                tl.store(a_amax_ptr + em, a_max)
                tl.store(a_q_ptr + em * H_HALF + byte_offs, packed_u8, mask=byte_mask)
                r_m = slot // 128
                m_rem = slot % 128
                sf_i32_base = (
                    (e64 * rm + r_m) * (rk * 128) + (m_rem % 32) * 4 + (m_rem // 32)
                )
                tl.store(
                    a_sf_i32_ptr + sf_i32_base + rk_offs * 128, packed_sf, mask=rk_mask
                )
    else:
        a_max = tl.zeros((), dtype=tl.float32)
        k_base = tl.arange(0, BLOCK_K)
        for tile in tl.static_range(NUM_TILES):
            k_offs = tile * BLOCK_K + k_base
            vals = tl.load(x_row + k_offs, mask=k_offs < H, other=0.0).to(tl.float32)
            a_max = tl.maximum(a_max, tl.max(tl.abs(vals), axis=0))

        if USE_PDL:
            tl.extra.cuda.gdc_wait()

        inv_amax = tl.where(a_max > 0.0, 2688.0 / a_max, 0.0)
        for tk in tl.static_range(TOP_K):
            slot = tl.load(slot_map_ptr + top_base + tk)
            if slot >= 0:
                e_local = tl.load(topk_idx_ptr + top_base + tk) - ep_start
                tl.store(a_amax_ptr + e_local.to(tl.int64) * m_cap + slot, a_max)

        byte_base = tl.arange(0, BLOCK_BLOCKS * 8)
        kb_base = tl.arange(0, BLOCK_BLOCKS)
        rk_base = tl.arange(0, I32_PER_TILE)
        shifts = tl.arange(0, 4)[None, :] * 8
        for tile in tl.static_range(NUM_TILES):
            k_offs = tile * BLOCK_K + k_base
            vals = tl.load(x_row + k_offs, mask=k_offs < H, other=0.0).to(tl.float32)
            packed_u8, sf_e4m3 = _nvfp4_fouroversix_ptx_block16(
                tl.reshape(vals * inv_amax, (BLOCK_BLOCKS, 16))
            )

            byte_offs = tile * (BLOCK_BLOCKS * 8) + byte_base
            byte_mask = byte_offs < H_HALF
            kb_offs = tile * BLOCK_BLOCKS + kb_base
            sf_u8 = tl.where(
                kb_offs < K_BLOCKS,
                sf_e4m3.to(tl.uint8, bitcast=True),
                tl.zeros((BLOCK_BLOCKS,), dtype=tl.uint8),
            )
            packed_sf = tl.sum(
                tl.reshape(sf_u8, (I32_PER_TILE, 4)).to(tl.int32) << shifts, axis=1
            )
            rk_offs = tile * I32_PER_TILE + rk_base
            rk_mask = rk_offs < rk

            for tk in tl.static_range(TOP_K):
                slot = tl.load(slot_map_ptr + top_base + tk)
                if slot >= 0:
                    e_local = tl.load(topk_idx_ptr + top_base + tk) - ep_start
                    e64 = e_local.to(tl.int64)
                    em = e64 * m_cap + slot
                    tl.store(
                        a_q_ptr + em * H_HALF + byte_offs, packed_u8, mask=byte_mask
                    )
                    r_m = slot // 128
                    m_rem = slot % 128
                    sf_i32_base = (
                        (e64 * rm + r_m) * (rk * 128) + (m_rem % 32) * 4 + (m_rem // 32)
                    )
                    tl.store(
                        a_sf_i32_ptr + sf_i32_base + rk_offs * 128,
                        packed_sf,
                        mask=rk_mask,
                    )


@triton.jit(
    do_not_specialize=("m_cap", "rm", "rk", "ep_start", "gate_softcap", "up_softcap")
)
def _fused_situ_nvfp4_quant_kernel(
    gate_up_ptr,
    masked_m_ptr,
    topk_idx_ptr,
    slot_map_ptr,
    a1_amax_ptr,
    a2_q_ptr,
    a2_sf_i32_ptr,
    a2_amax_ptr,
    m_cap,
    rm,
    rk,
    ep_start,
    gate_softcap,
    up_softcap,
    INTER: tl.constexpr,
    BLOCK_BLOCKS: tl.constexpr,
    USE_SLOT_MAP: tl.constexpr,
):
    """Single-pass (when INTER<=4096) active-slot interleaved SiTU + SM103 PTX NVFP4 quant."""
    pid = tl.program_id(0).to(tl.int64)
    if USE_SLOT_MAP:
        slot = tl.load(slot_map_ptr + pid)
        if slot < 0:
            return
        e = tl.load(topk_idx_ptr + pid) - ep_start
        m = slot
    else:
        e = pid // m_cap
        m = pid % m_cap
        if m >= tl.load(masked_m_ptr + e):
            return

    BLOCK_N: tl.constexpr = BLOCK_BLOCKS * 16
    K_BLOCKS: tl.constexpr = INTER // 16
    INTER_HALF: tl.constexpr = INTER // 2
    NUM_TILES: tl.constexpr = (INTER + BLOCK_N - 1) // BLOCK_N
    I32_PER_TILE: tl.constexpr = BLOCK_BLOCKS // 4

    e64 = e.to(tl.int64)
    em = e64 * m_cap + m
    a1_amax = tl.load(a1_amax_ptr + em)
    gu_row = gate_up_ptr + em * (2 * INTER)
    inv_gate_cap = 1.0 / gate_softcap
    inv_up_cap = 1.0 / up_softcap

    r_m = m // 128
    m_rem = m % 128
    sf_i32_base = (e64 * rm + r_m) * (rk * 128) + (m_rem % 32) * 4 + (m_rem // 32)
    q_base = em * INTER_HALF

    if NUM_TILES == 1:
        raw_offs = tl.arange(0, 2 * BLOCK_N)
        raw = tl.load(gu_row + raw_offs, mask=raw_offs < (2 * INTER), other=0.0).to(
            tl.float32
        )
        g, u = tl.split(tl.reshape(raw, (BLOCK_N, 2)))
        g = g * a1_amax
        u = u * a1_amax
        h = (
            (gate_softcap * _ptx_tanh_f32(g * inv_gate_cap))
            * tl.sigmoid(g)
            * (up_softcap * _ptx_tanh_f32(u * inv_up_cap))
        )
        h = tl.where(tl.arange(0, BLOCK_N) < INTER, h, 0.0)

        h_amax = tl.max(tl.abs(h), axis=0)
        tl.store(a2_amax_ptr + em, h_amax)
        inv_hamax = tl.where(h_amax > 0.0, 2688.0 / h_amax, 0.0)

        packed_u8, sf_e4m3 = _nvfp4_fouroversix_ptx_block16(
            tl.reshape(h * inv_hamax, (BLOCK_BLOCKS, 16))
        )

        byte_offs = tl.arange(0, BLOCK_BLOCKS * 8)
        tl.store(a2_q_ptr + q_base + byte_offs, packed_u8, mask=byte_offs < INTER_HALF)

        kb_offs = tl.arange(0, BLOCK_BLOCKS)
        sf_u8 = tl.where(
            kb_offs < K_BLOCKS,
            sf_e4m3.to(tl.uint8, bitcast=True),
            tl.zeros((BLOCK_BLOCKS,), dtype=tl.uint8),
        )
        packed_sf = tl.sum(
            tl.reshape(sf_u8, (I32_PER_TILE, 4)).to(tl.int32)
            << (tl.arange(0, 4)[None, :] * 8),
            axis=1,
        )
        rk_offs = tl.arange(0, I32_PER_TILE)
        tl.store(
            a2_sf_i32_ptr + sf_i32_base + rk_offs * 128, packed_sf, mask=rk_offs < rk
        )
    else:
        h_amax = tl.zeros((), dtype=tl.float32)
        raw_base = tl.arange(0, 2 * BLOCK_N)
        for tile in tl.static_range(NUM_TILES):
            raw_offs = tile * (2 * BLOCK_N) + raw_base
            raw = tl.load(gu_row + raw_offs, mask=raw_offs < (2 * INTER), other=0.0).to(
                tl.float32
            )
            g, u = tl.split(tl.reshape(raw, (BLOCK_N, 2)))
            g = g * a1_amax
            u = u * a1_amax
            h = (
                (gate_softcap * _ptx_tanh_f32(g * inv_gate_cap))
                * tl.sigmoid(g)
                * (up_softcap * _ptx_tanh_f32(u * inv_up_cap))
            )
            h_amax = tl.maximum(h_amax, tl.max(tl.abs(h), axis=0))

        tl.store(a2_amax_ptr + em, h_amax)
        inv_hamax = tl.where(h_amax > 0.0, 2688.0 / h_amax, 0.0)

        byte_base = tl.arange(0, BLOCK_BLOCKS * 8)
        kb_base = tl.arange(0, BLOCK_BLOCKS)
        rk_base = tl.arange(0, I32_PER_TILE)
        shifts = tl.arange(0, 4)[None, :] * 8
        for tile in tl.static_range(NUM_TILES):
            raw_offs = tile * (2 * BLOCK_N) + raw_base
            raw = tl.load(gu_row + raw_offs, mask=raw_offs < (2 * INTER), other=0.0).to(
                tl.float32
            )
            g, u = tl.split(tl.reshape(raw, (BLOCK_N, 2)))
            g = g * a1_amax
            u = u * a1_amax
            h = (
                (gate_softcap * _ptx_tanh_f32(g * inv_gate_cap))
                * tl.sigmoid(g)
                * (up_softcap * _ptx_tanh_f32(u * inv_up_cap))
            )
            packed_u8, sf_e4m3 = _nvfp4_fouroversix_ptx_block16(
                tl.reshape(h * inv_hamax, (BLOCK_BLOCKS, 16))
            )

            byte_offs = tile * (BLOCK_BLOCKS * 8) + byte_base
            tl.store(
                a2_q_ptr + q_base + byte_offs, packed_u8, mask=byte_offs < INTER_HALF
            )

            kb_offs = tile * BLOCK_BLOCKS + kb_base
            sf_u8 = tl.where(
                kb_offs < K_BLOCKS,
                sf_e4m3.to(tl.uint8, bitcast=True),
                tl.zeros((BLOCK_BLOCKS,), dtype=tl.uint8),
            )
            packed_sf = tl.sum(
                tl.reshape(sf_u8, (I32_PER_TILE, 4)).to(tl.int32) << shifts, axis=1
            )
            rk_offs = tile * I32_PER_TILE + rk_base
            tl.store(
                a2_sf_i32_ptr + sf_i32_base + rk_offs * 128,
                packed_sf,
                mask=rk_offs < rk,
            )


@triton.jit(
    do_not_specialize=("m_cap", "rm", "rk", "ep_start", "gate_softcap", "up_softcap")
)
def _fused_situ_nvfp4_quant_2seg_kernel(
    gate_up_ptr,
    masked_m_ptr,
    topk_idx_ptr,
    slot_map_ptr,
    a1_amax_ptr,
    a2_q_ptr,
    a2_sf_i32_ptr,
    a2_amax_ptr,
    m_cap,
    rm,
    rk,
    ep_start,
    gate_softcap,
    up_softcap,
    INTER: tl.constexpr,
    H_MAIN: tl.constexpr,
    H_TAIL: tl.constexpr,
    USE_SLOT_MAP: tl.constexpr,
):
    """Exact-fit 2-segment active-slot interleaved SiTU + SM103 PTX NVFP4 quant."""
    pid = tl.program_id(0).to(tl.int64)
    if USE_SLOT_MAP:
        slot = tl.load(slot_map_ptr + pid)
        if slot < 0:
            return
        e = tl.load(topk_idx_ptr + pid) - ep_start
        m = slot
    else:
        e = pid // m_cap
        m = pid % m_cap
        if m >= tl.load(masked_m_ptr + e):
            return

    e64 = e.to(tl.int64)
    em = e64 * m_cap + m
    a1_amax = tl.load(a1_amax_ptr + em)
    gu_row = gate_up_ptr + em * (2 * INTER)
    inv_gate_cap = 1.0 / gate_softcap
    inv_up_cap = 1.0 / up_softcap

    r_m = m // 128
    m_rem = m % 128
    sf_i32_base = (e64 * rm + r_m) * (rk * 128) + (m_rem % 32) * 4 + (m_rem // 32)
    q_base = em * (INTER // 2)

    o1 = tl.arange(0, 2 * H_MAIN)
    r1 = tl.load(gu_row + o1, eviction_policy="evict_first").to(tl.float32)
    g1, u1 = tl.split(tl.reshape(r1, (H_MAIN, 2)))
    g1 = g1 * a1_amax
    u1 = u1 * a1_amax
    h1 = (
        (gate_softcap * _ptx_tanh_f32(g1 * inv_gate_cap))
        * tl.sigmoid(g1)
        * (up_softcap * _ptx_tanh_f32(u1 * inv_up_cap))
    )

    o2 = 2 * H_MAIN + tl.arange(0, 2 * H_TAIL)
    r2 = tl.load(
        gu_row + o2, mask=o2 < (2 * INTER), other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    g2, u2 = tl.split(tl.reshape(r2, (H_TAIL, 2)))
    g2 = g2 * a1_amax
    u2 = u2 * a1_amax
    h2 = (
        (gate_softcap * _ptx_tanh_f32(g2 * inv_gate_cap))
        * tl.sigmoid(g2)
        * (up_softcap * _ptx_tanh_f32(u2 * inv_up_cap))
    )
    t_idx = H_MAIN + tl.arange(0, H_TAIL)
    h2 = tl.where(t_idx < INTER, h2, 0.0)

    h_amax = tl.maximum(tl.max(tl.abs(h1), axis=0), tl.max(tl.abs(h2), axis=0))
    tl.store(a2_amax_ptr + em, h_amax)
    inv_hamax = tl.where(h_amax > 0.0, 2688.0 / h_amax, 0.0)

    B1: tl.constexpr = H_MAIN // 16
    B2: tl.constexpr = H_TAIL // 16
    q1_u8, sf1 = _nvfp4_fouroversix_ptx_block16(tl.reshape(h1 * inv_hamax, (B1, 16)))
    q2_u8, sf2 = _nvfp4_fouroversix_ptx_block16(tl.reshape(h2 * inv_hamax, (B2, 16)))
    tl.store(a2_q_ptr + q_base + tl.arange(0, B1 * 8), q1_u8)
    b2_offs = tl.arange(0, B2 * 8)
    tl.store(
        a2_q_ptr + q_base + B1 * 8 + b2_offs,
        q2_u8,
        mask=b2_offs < (INTER // 2 - B1 * 8),
    )

    shifts = tl.arange(0, 4)[None, :] * 8
    p_sf1 = tl.sum(
        tl.reshape(sf1.to(tl.uint8, bitcast=True), (B1 // 4, 4)).to(tl.int32) << shifts,
        axis=1,
    )
    tl.store(a2_sf_i32_ptr + sf_i32_base + tl.arange(0, B1 // 4) * 128, p_sf1)
    kb2 = B1 + tl.arange(0, B2)
    sf2_u8 = tl.where(
        kb2 < (INTER // 16),
        sf2.to(tl.uint8, bitcast=True),
        tl.zeros((B2,), dtype=tl.uint8),
    )
    p_sf2 = tl.sum(
        tl.reshape(sf2_u8, (B2 // 4, 4)).to(tl.int32) << shifts,
        axis=1,
    )
    rk1_i32: tl.constexpr = B1 // 4
    rk2_offs = rk1_i32 + tl.arange(0, B2 // 4)
    tl.store(
        a2_sf_i32_ptr + sf_i32_base + rk2_offs * 128,
        p_sf2,
        mask=rk2_offs < rk,
    )


@triton.jit(do_not_specialize=("m_cap", "rm", "rk", "ep_start"))
def _quant_scatter_mxfp8_kernel(
    x_ptr,
    topk_idx_ptr,
    slot_map_ptr,
    a_q_ptr,
    a_sf_i32_ptr,
    m_cap,
    rm,
    rk,
    ep_start,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Wide-tile MXFP8 block-32 quant + direct scatter into [E_local, m_cap, H] & swizzled SF."""
    t = tl.program_id(0).to(tl.int64)
    k_tile = tl.program_id(1).to(tl.int64)

    BLOCKS_32: tl.constexpr = BLOCK_K // 32
    I32_PER_TILE: tl.constexpr = BLOCK_K // 128

    k_offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < H
    vals = tl.load(x_ptr + t * H + k_offs, mask=k_mask, other=0.0).to(tl.float32)

    x_blk = tl.reshape(vals, (BLOCKS_32, 32))
    b_amax = tl.max(tl.abs(x_blk), axis=1)
    s_raw = b_amax * (1.0 / 448.0)
    s_safe = tl.maximum(s_raw, 1e-30)
    bits = s_safe.to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
    exp = tl.minimum(tl.maximum(exp, 1), 253)
    exp = tl.where(b_amax > 0.0, exp, 127)
    inv_scale = ((254 - exp) << 23).to(tl.float32, bitcast=True)
    x_fp8 = tl.reshape((x_blk * inv_scale[:, None]).to(tl.float8e4nv), (BLOCK_K,))

    packed_sf = tl.sum(
        tl.reshape(exp & 0xFF, (I32_PER_TILE, 4)) << (tl.arange(0, 4)[None, :] * 8),
        axis=1,
    )
    rk_offs = k_tile * I32_PER_TILE + tl.arange(0, I32_PER_TILE)
    rk_mask = rk_offs < rk

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    top_base = t * TOP_K
    for tk in tl.static_range(TOP_K):
        slot = tl.load(slot_map_ptr + top_base + tk)
        if slot >= 0:
            e_local = tl.load(topk_idx_ptr + top_base + tk) - ep_start
            e64 = e_local.to(tl.int64)
            em = e64 * m_cap + slot
            tl.store(a_q_ptr + em * H + k_offs, x_fp8, mask=k_mask)

            r_m = slot // 128
            m_rem = slot % 128
            sf_i32_base = (
                (e64 * rm + r_m) * (rk * 128) + (m_rem % 32) * 4 + (m_rem // 32)
            )
            tl.store(
                a_sf_i32_ptr + sf_i32_base + rk_offs * 128, packed_sf, mask=rk_mask
            )


@triton.jit(
    do_not_specialize=("m_cap", "rm", "rk", "ep_start", "gate_softcap", "up_softcap")
)
def _fused_situ_mxfp8_quant_kernel(
    gate_up_ptr,
    masked_m_ptr,
    topk_idx_ptr,
    slot_map_ptr,
    a2_q_ptr,
    a2_sf_i32_ptr,
    m_cap,
    rm,
    rk,
    ep_start,
    gate_softcap,
    up_softcap,
    INTER: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_SLOT_MAP: tl.constexpr,
):
    """Active-slot full-row interleaved SiTU + MXFP8 block-32 quant -> A2_q & swizzled SF."""
    pid = tl.program_id(0).to(tl.int64)
    if USE_SLOT_MAP:
        slot = tl.load(slot_map_ptr + pid)
        if slot < 0:
            return
        e = tl.load(topk_idx_ptr + pid) - ep_start
        m = slot
    else:
        e = pid // m_cap
        m = pid % m_cap
        if m >= tl.load(masked_m_ptr + e):
            return

    e64 = e.to(tl.int64)
    em = e64 * m_cap + m
    gu_row = gate_up_ptr + em * (2 * INTER)
    q_row = a2_q_ptr + em * INTER
    r_m = m // 128
    m_rem = m % 128
    sf_i32_base = (e64 * rm + r_m) * (rk * 128) + (m_rem % 32) * 4 + (m_rem // 32)

    NUM_TILES: tl.constexpr = (INTER + BLOCK_K - 1) // BLOCK_K
    BLOCKS_32: tl.constexpr = BLOCK_K // 32
    I32_PER_TILE: tl.constexpr = BLOCK_K // 128

    raw_base = tl.arange(0, 2 * BLOCK_K)
    col_base = tl.arange(0, BLOCK_K)
    rk_base = tl.arange(0, I32_PER_TILE)
    shifts = tl.arange(0, 4)[None, :] * 8
    inv_gate_cap = 1.0 / gate_softcap
    inv_up_cap = 1.0 / up_softcap

    for tile in tl.static_range(NUM_TILES):
        raw_offs = tile * (2 * BLOCK_K) + raw_base
        raw = tl.load(gu_row + raw_offs, mask=raw_offs < (2 * INTER), other=0.0).to(
            tl.float32
        )
        g, u = tl.split(tl.reshape(raw, (BLOCK_K, 2)))
        h = (
            (gate_softcap * _ptx_tanh_f32(g * inv_gate_cap))
            * tl.sigmoid(g)
            * (up_softcap * _ptx_tanh_f32(u * inv_up_cap))
        )

        h_blk = tl.reshape(h, (BLOCKS_32, 32))
        b_amax = tl.max(tl.abs(h_blk), axis=1)
        s_raw = b_amax * (1.0 / 448.0)
        s_safe = tl.maximum(s_raw, 1e-30)
        bits = s_safe.to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        exp = tl.minimum(tl.maximum(exp, 1), 253)
        exp = tl.where(b_amax > 0.0, exp, 127)
        inv_scale = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        h_fp8 = tl.reshape((h_blk * inv_scale[:, None]).to(tl.float8e4nv), (BLOCK_K,))

        col_offs = tile * BLOCK_K + col_base
        tl.store(q_row + col_offs, h_fp8, mask=col_offs < INTER)

        packed_sf = tl.sum(tl.reshape(exp & 0xFF, (I32_PER_TILE, 4)) << shifts, axis=1)
        rk_offs = tile * I32_PER_TILE + rk_base
        tl.store(
            a2_sf_i32_ptr + sf_i32_base + rk_offs * 128, packed_sf, mask=rk_offs < rk
        )


@triton.jit(do_not_specialize=("m_cap", "ep_start"))
def _combine_topk_kernel(
    down_ptr,
    topk_idx_ptr,
    topk_w_ptr,
    slot_map_ptr,
    a2_amax_ptr,
    out_ptr,
    m_cap,
    ep_start,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_A2_AMAX: tl.constexpr,
):
    """Fused deterministic streaming FP32 top-k weighted combine (with NVFP4 a2_amax rescaling)."""
    t = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    top_base = t * TOP_K
    for tk in tl.static_range(TOP_K):
        slot = tl.load(slot_map_ptr + top_base + tk)
        if slot >= 0:
            e_local = tl.load(topk_idx_ptr + top_base + tk) - ep_start
            w = tl.load(topk_w_ptr + top_base + tk).to(tl.float32)
            em = e_local.to(tl.int64) * m_cap + slot
            if HAS_A2_AMAX:
                w = w * tl.load(a2_amax_ptr + em).to(tl.float32)
            v = tl.load(
                down_ptr + em * H + h_offs,
                mask=h_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            acc += v * w

    tl.store(out_ptr + t * H + h_offs, acc.to(tl.bfloat16), mask=h_mask)


# ---------------------------------------------------------------------------
# Inkling2SparseMoe Module
# ---------------------------------------------------------------------------


class Inkling2SparseMoe(nn.Module):
    """Inkling-2 Mixed NVFP4 + MXFP8 Sparse MoE layer with SiTU activation.

    Weight contract (matches ``models/inkling2/weight.py``):
      - ``gate_weight``: BF16/F32 ``[E, H]``, ``gate_bias``: F32 ``[E]``
      - NVFP4 (``scheme == "nvfp4"``):
        - ``w13_weight``: uint8 ``[E_local, 2*inter, H//2]`` (interleaved ``[g0, u0, ...]``)
        - ``w13_scale``: float8_e4m3fn ``[E_local, 2*inter, H//16]``
        - ``w13_amax``: float32 ``[E_local]``, ``w13_denom``: float32 ``[1]`` (= 2688.0)
        - ``w2_weight``: uint8 ``[E_local, H, inter//2]``
        - ``w2_scale``: float8_e4m3fn ``[E_local, H, inter//16]``
        - ``w2_amax``: float32 ``[E_local]``, ``w2_denom``: float32 ``[1]`` (= 2688.0)
      - MXFP8 (``scheme == "mxfp8"``):
        - ``w13_weight``: float8_e4m3fn ``[E_local, 2*inter, H]`` (interleaved ``[g0, u0, ...]``)
        - ``w13_scale``: uint8 ``[E_local, 2*inter, H//32]`` (UE8M0)
        - ``w2_weight``: float8_e4m3fn ``[E_local, H, inter]``
        - ``w2_scale``: uint8 ``[E_local, H, inter//32]`` (UE8M0)
    """

    def __init__(
        self,
        *,
        scheme: Optional[str] = None,
        gate_weight: torch.Tensor,
        gate_bias: Optional[torch.Tensor],
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_amax: Optional[torch.Tensor] = None,
        w13_denom: Optional[torch.Tensor] = None,
        w2_amax: Optional[torch.Tensor] = None,
        w2_denom: Optional[torch.Tensor] = None,
        top_k: int = 8,
        route_scale: float = 8.0,
        gate_softcap: float = 4.0,
        up_softcap: float = 25.0,
        ep_rank: int = 0,
        ep_size: int = 1,
        tp_rank: int = 0,
        tp_size: int = 1,
        dp_rank: int = 0,
        dp_size: int = 1,
        cp_enabled: bool = False,
        reduce_group: Optional[Group] = None,
    ) -> None:
        super().__init__()

        if scheme is None:
            scheme = "nvfp4" if w13_weight.dtype == torch.uint8 else "mxfp8"
        self.scheme = scheme.lower()
        if self.scheme not in ("nvfp4", "mxfp8"):
            raise ValueError(f"Unsupported Inkling-2 MoE scheme: {scheme!r}")

        self.num_experts = int(gate_weight.shape[0])
        self.hidden_size = int(gate_weight.shape[1])
        self.top_k = int(top_k)
        self.route_scale = float(route_scale)
        self.gate_softcap = float(gate_softcap)
        self.up_softcap = float(up_softcap)

        self.ep_rank = int(ep_rank)
        self.ep_size = int(ep_size)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.dp_rank = int(dp_rank)
        self.dp_size = int(dp_size)
        self.cp_enabled = bool(cp_enabled)

        if self.num_experts % self.ep_size != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) must be divisible by ep_size ({self.ep_size})"
            )
        self.num_local_experts = self.num_experts // self.ep_size
        self.ep_start = self.ep_rank * self.num_local_experts
        if w13_weight.shape[0] != self.num_local_experts:
            raise ValueError(
                f"w13_weight dim 0 ({w13_weight.shape[0]}) != num_local_experts ({self.num_local_experts})"
            )

        self.intermediate_size = int(w13_weight.shape[1] // 2)
        if w13_weight.shape[1] != 2 * self.intermediate_size:
            raise ValueError(
                f"w13_weight dim 1 must be even, got {w13_weight.shape[1]}"
            )
        if (
            w2_weight.shape[0] != self.num_local_experts
            or w2_weight.shape[1] != self.hidden_size
        ):
            raise ValueError(
                f"w2_weight shape {tuple(w2_weight.shape)} incompatible with "
                f"num_local_experts={self.num_local_experts}, hidden_size={self.hidden_size}"
            )

        self._reduce_group = reduce_group if reduce_group is not None else Group.TP
        self._block_e = _next_pow2(self.num_experts)
        self._top_k_pow2 = max(2, _next_pow2(self.top_k))
        self._router_warps = 2 if self._block_e <= 128 else 4

        # Keep BF16 router weight for 10x faster BF16->FP32 Tensor-Core GEMM on CUDA,
        # and FP32 copy for FP32 inputs / CPU fallback.
        self.register_buffer(
            "gate_weight_bf16",
            gate_weight.contiguous() if gate_weight.dtype == torch.bfloat16 else None,
            persistent=False,
        )
        self.register_buffer(
            "gate_weight_f32",
            gate_weight.to(torch.float32).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "gate_bias_f32",
            gate_bias.to(torch.float32).contiguous() if gate_bias is not None else None,
            persistent=False,
        )

        self.register_buffer("w13_weight", w13_weight.contiguous(), persistent=False)
        self.register_buffer("w2_weight", w2_weight.contiguous(), persistent=False)

        on_blackwell = _is_blackwell_sm100_sm103(w13_weight.device)
        self._gemm_kernel_cache: Dict[Tuple[bool, int], _FastCuteGemmLauncher] = {}

        if on_blackwell and _HAS_FLASHINFER_GROUPED_GEMM:
            major, minor = torch.cuda.get_device_capability(w13_weight.device)
            self._sm_version = f"sm_{major}{minor}"
            self._sm_count = _get_num_sm(w13_weight.device)
        else:
            self._sm_version = ""
            self._sm_count = 0

        if self.scheme == "nvfp4":
            if w13_weight.dtype != torch.uint8 or w2_weight.dtype != torch.uint8:
                raise ValueError("NVFP4 scheme requires uint8 packed weights")
            if (
                w13_scale.dtype != torch.float8_e4m3fn
                or w2_scale.dtype != torch.float8_e4m3fn
            ):
                raise ValueError("NVFP4 scheme requires float8_e4m3fn block scales")
            if w13_amax is None or w2_amax is None:
                raise ValueError("NVFP4 scheme requires w13_amax and w2_amax")

            w13_denom_t = (
                w13_denom.to(device=w13_amax.device, dtype=torch.float32)
                if w13_denom is not None
                else torch.tensor(
                    _NVFP4_GLOBAL_DENOM,
                    device=w13_amax.device,
                    dtype=torch.float32,
                )
            )
            w2_denom_t = (
                w2_denom.to(device=w2_amax.device, dtype=torch.float32)
                if w2_denom is not None
                else torch.tensor(
                    _NVFP4_GLOBAL_DENOM,
                    device=w2_amax.device,
                    dtype=torch.float32,
                )
            )
            self.register_buffer(
                "w13_amax", w13_amax.to(torch.float32).contiguous(), persistent=False
            )
            self.register_buffer(
                "w13_denom", w13_denom_t.reshape(1).contiguous(), persistent=False
            )
            self.register_buffer(
                "w2_amax", w2_amax.to(torch.float32).contiguous(), persistent=False
            )
            self.register_buffer(
                "w2_denom", w2_denom_t.reshape(1).contiguous(), persistent=False
            )

            # Precompute alpha[e] = (amax[e] / denom) / 2688.0 so L1/L2 outputs stay O(10)
            # independent of token amax, preventing overflow/underflow.
            w13_alpha = (
                (self.w13_amax / (self.w13_denom * _NVFP4_GLOBAL_DENOM))
                .reshape(1, 1, self.num_local_experts)
                .contiguous()
            )
            w2_alpha = (
                (self.w2_amax / (self.w2_denom * _NVFP4_GLOBAL_DENOM))
                .reshape(1, 1, self.num_local_experts)
                .contiguous()
            )
            self.register_buffer("w13_alpha", w13_alpha, persistent=False)
            self.register_buffer("w2_alpha", w2_alpha, persistent=False)

            # Pre-swizzle weight scales once at startup into Blackwell MMA [L, rn, rk, 32, 4, 4].
            self.register_buffer(
                "w13_scale_swizzled",
                swizzle_blackwell_block_scale(w13_scale),
                persistent=False,
            )
            self.register_buffer(
                "w2_scale_swizzled",
                swizzle_blackwell_block_scale(w2_scale),
                persistent=False,
            )

            can_flashinfer = (
                on_blackwell
                and _HAS_FLASHINFER_GROUPED_GEMM
                and self.hidden_size % 32 == 0
                and self.intermediate_size % 32 == 0
                and (2 * self.intermediate_size) % 8 == 0
                and self.hidden_size % 8 == 0
            )
            self._backend = "flashinfer_nvfp4" if can_flashinfer else "reference"

        else:  # mxfp8
            if (
                w13_weight.dtype != torch.float8_e4m3fn
                or w2_weight.dtype != torch.float8_e4m3fn
            ):
                raise ValueError("MXFP8 scheme requires float8_e4m3fn weights")
            if w13_scale.dtype != torch.uint8 or w2_scale.dtype != torch.uint8:
                raise ValueError("MXFP8 scheme requires uint8 UE8M0 block scales")

            self.register_buffer("w13_amax", None, persistent=False)
            self.register_buffer("w13_denom", None, persistent=False)
            self.register_buffer("w2_amax", None, persistent=False)
            self.register_buffer("w2_denom", None, persistent=False)
            self.register_buffer("w13_alpha", None, persistent=False)
            self.register_buffer("w2_alpha", None, persistent=False)

            # Pre-swizzle UE8M0 scales once at startup into Blackwell MMA [L, rn, rk, 32, 4, 4].
            self.register_buffer(
                "w13_scale_swizzled",
                swizzle_blackwell_block_scale(w13_scale),
                persistent=False,
            )
            self.register_buffer(
                "w2_scale_swizzled",
                swizzle_blackwell_block_scale(w2_scale),
                persistent=False,
            )

            can_flashinfer = (
                on_blackwell
                and _HAS_FLASHINFER_GROUPED_GEMM
                and self.hidden_size % 32 == 0
                and self.intermediate_size % 32 == 0
            )
            self._backend = "flashinfer_mxfp8" if can_flashinfer else "reference"

        # Lazily refreshed zero-overhead tensor views (identity-checked for .to() safety).
        self._cached_gw_bf16_src: Optional[torch.Tensor] = None
        self._cached_gw_bf16_t: Optional[torch.Tensor] = None
        self._cached_gw_f32_src: Optional[torch.Tensor] = None
        self._cached_gw_f32_t: Optional[torch.Tensor] = None
        self._cached_w13_sf_src: Optional[torch.Tensor] = None
        self._cached_w13_sf_e8m0: Optional[torch.Tensor] = None
        self._cached_w2_sf_src: Optional[torch.Tensor] = None
        self._cached_w2_sf_e8m0: Optional[torch.Tensor] = None

    @classmethod
    def from_layer_weights(
        cls,
        layer_weights: Dict[str, torch.Tensor],
        *,
        scheme: Optional[str] = None,
        top_k: int = 8,
        route_scale: float = 8.0,
        gate_softcap: float = 4.0,
        up_softcap: float = 25.0,
        ep_rank: int = 0,
        ep_size: int = 1,
        tp_rank: int = 0,
        tp_size: int = 1,
        dp_rank: int = 0,
        dp_size: int = 1,
        cp_enabled: bool = False,
        reduce_group: Optional[Group] = None,
    ) -> "Inkling2SparseMoe":
        """Construct ``Inkling2SparseMoe`` from a layer weight dictionary."""
        return cls(
            scheme=scheme,
            gate_weight=layer_weights["gate_weight"],
            gate_bias=(
                layer_weights["gate_bias"] if "gate_bias" in layer_weights else None
            ),
            w13_weight=layer_weights["w13_weight"],
            w13_scale=layer_weights["w13_scale"],
            w2_weight=layer_weights["w2_weight"],
            w2_scale=layer_weights["w2_scale"],
            w13_amax=layer_weights["w13_amax"] if "w13_amax" in layer_weights else None,
            w13_denom=(
                layer_weights["w13_denom"] if "w13_denom" in layer_weights else None
            ),
            w2_amax=layer_weights["w2_amax"] if "w2_amax" in layer_weights else None,
            w2_denom=layer_weights["w2_denom"] if "w2_denom" in layer_weights else None,
            top_k=top_k,
            route_scale=route_scale,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            ep_rank=ep_rank,
            ep_size=ep_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            dp_rank=dp_rank,
            dp_size=dp_size,
            cp_enabled=cp_enabled,
            reduce_group=reduce_group,
        )

    def _get_compiled_gemm(self, is_l1: bool, m_cap: int) -> _FastCuteGemmLauncher:
        """Return cached direct-capi_func FlashInfer CuteDSL masked grouped GEMM launcher."""
        key = (is_l1, m_cap)
        launcher = (
            self._gemm_kernel_cache[key] if key in self._gemm_kernel_cache else None
        )
        if launcher is not None:
            return launcher

        if is_l1:
            n = 2 * self.intermediate_size
            k = self.hidden_size
            c_dtype_str = "float32"
        else:
            n = self.hidden_size
            k = self.intermediate_size
            c_dtype_str = "bfloat16"

        if self.scheme == "nvfp4":
            ab_dtype = _get_cutlass_dtype("float4_e2m1fn")
            sf_dtype = _get_cutlass_dtype("float8_e4m3fn")
            alpha_dtype = _get_cutlass_dtype("float32")
            sf_vec_size = 16
            has_alpha = True
        else:
            ab_dtype = _get_cutlass_dtype("float8_e4m3fn")
            sf_dtype = _get_cutlass_dtype("float8_e8m0fnu")
            alpha_dtype = None
            sf_vec_size = 32
            has_alpha = False

        gemm_kwargs = dict(
            m=m_cap,
            n=n,
            k=k,
            l=self.num_local_experts,
            a_major="k",
            b_major="k",
            c_major="n",
            ab_dtype=ab_dtype,
            sf_dtype=sf_dtype,
            c_dtype=_get_cutlass_dtype(c_dtype_str),
            alpha_dtype=alpha_dtype,
            sf_vec_size=sf_vec_size,
            mma_tiler_mn=(128, 128),
            cluster_shape_mn=(1, 1),
            sm_count=self._sm_count,
            sm_version=self._sm_version,
            enable_dst_signals=False,
        )
        if _MASKED_GEMM_HAS_NUM_RANKS:
            gemm_kwargs["num_ranks"] = 0
        tensor_api = _get_compiled_masked_gemm(**gemm_kwargs)
        launcher = _FastCuteGemmLauncher(tensor_api, has_alpha=has_alpha)
        self._gemm_kernel_cache[key] = launcher
        return launcher

    def _get_gate_weight_t(self, use_bf16: bool) -> torch.Tensor:
        if use_bf16:
            src = self.gate_weight_bf16
            if self._cached_gw_bf16_src is not src:
                self._cached_gw_bf16_src = src
                self._cached_gw_bf16_t = src.T
            return self._cached_gw_bf16_t
        src = self.gate_weight_f32
        if self._cached_gw_f32_src is not src:
            self._cached_gw_f32_src = src
            self._cached_gw_f32_t = src.T
        return self._cached_gw_f32_t

    def _get_mxfp8_weight_scales_e8m0(self) -> Tuple[torch.Tensor, torch.Tensor]:
        s13 = self.w13_scale_swizzled
        if self._cached_w13_sf_src is not s13:
            self._cached_w13_sf_src = s13
            self._cached_w13_sf_e8m0 = s13.view(torch.float8_e8m0fnu)
        s2 = self.w2_scale_swizzled
        if self._cached_w2_sf_src is not s2:
            self._cached_w2_sf_src = s2
            self._cached_w2_sf_e8m0 = s2.view(torch.float8_e8m0fnu)
        return self._cached_w13_sf_e8m0, self._cached_w2_sf_e8m0

    def _alloc_route_buffers(
        self, num_tokens: int, device: torch.device, stream_ptr: int, capturing: bool
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Slice routing workspace (cached views in eager mode; private slab in capture)."""
        e_tot = self.num_experts
        e_loc = self.num_local_experts
        tk = self.top_k
        nbytes = (
            _align_up(num_tokens * e_tot * 4)
            + _align_up(num_tokens * tk * 4) * 3
            + _align_up(e_loc * 4)
            + _align_up(num_tokens * 4)
        )
        if capturing:
            slab = torch.empty((nbytes,), dtype=torch.uint8, device=device)
            off = 0
            logits, off = _slice_tensor(slab, off, (num_tokens, e_tot), torch.float32)
            topk_idx, off = _slice_tensor(slab, off, (num_tokens, tk), torch.int32)
            topk_w, off = _slice_tensor(slab, off, (num_tokens, tk), torch.float32)
            slot_map, off = _slice_tensor(slab, off, (num_tokens, tk), torch.int32)
            masked_m, off = _slice_tensor(slab, off, (e_loc,), torch.int32)
            tok_amax, _ = _slice_tensor(slab, off, (num_tokens,), torch.float32)
            return logits, topk_idx, topk_w, slot_map, masked_m, tok_amax

        pool = _get_eager_pool(device, stream_ptr)
        slab = pool.get_route_slab(nbytes, device)
        vkey = (num_tokens, e_tot, e_loc, tk)
        if vkey in pool.route_views:
            return pool.route_views[vkey]  # type: ignore[return-value]
        if len(pool.route_views) >= 64:
            pool.route_views.clear()
        off = 0
        logits, off = _slice_tensor(slab, off, (num_tokens, e_tot), torch.float32)
        topk_idx, off = _slice_tensor(slab, off, (num_tokens, tk), torch.int32)
        topk_w, off = _slice_tensor(slab, off, (num_tokens, tk), torch.float32)
        slot_map, off = _slice_tensor(slab, off, (num_tokens, tk), torch.int32)
        masked_m, off = _slice_tensor(slab, off, (e_loc,), torch.int32)
        tok_amax, _ = _slice_tensor(slab, off, (num_tokens,), torch.float32)
        views = (logits, topk_idx, topk_w, slot_map, masked_m, tok_amax)
        pool.route_views[vkey] = views
        return views

    def _alloc_assign_buffers(
        self, num_tokens: int, device: torch.device, stream_ptr: int, capturing: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Slice EP slot-assignment workspace (cached views in eager mode; private slab in capture)."""
        e_loc = self.num_local_experts
        tk = self.top_k
        nbytes = (
            _align_up(num_tokens * tk * 4)
            + _align_up(e_loc * 4)
            + _align_up(num_tokens * 4)
        )
        if capturing:
            slab = torch.empty((nbytes,), dtype=torch.uint8, device=device)
            off = 0
            slot_map, off = _slice_tensor(slab, off, (num_tokens, tk), torch.int32)
            masked_m, off = _slice_tensor(slab, off, (e_loc,), torch.int32)
            tok_amax, _ = _slice_tensor(slab, off, (num_tokens,), torch.float32)
            return slot_map, masked_m, tok_amax

        pool = _get_eager_pool(device, stream_ptr)
        slab = pool.get_assign_slab(nbytes, device)
        vkey = (num_tokens, e_loc, tk)
        if vkey in pool.assign_views:
            return pool.assign_views[vkey]
        if len(pool.assign_views) >= 64:
            pool.assign_views.clear()
        off = 0
        slot_map, off = _slice_tensor(slab, off, (num_tokens, tk), torch.int32)
        masked_m, off = _slice_tensor(slab, off, (e_loc,), torch.int32)
        tok_amax, _ = _slice_tensor(slab, off, (num_tokens,), torch.float32)
        views = (slot_map, masked_m, tok_amax)
        pool.assign_views[vkey] = views
        return views

    def _route_tokens(
        self,
        x_2d: torch.Tensor,
        stream_ptr: int,
        dev_idx: int,
        capturing: bool = False,
        use_pdl: bool = False,
        assign_slots: bool = True,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        torch.Tensor,
    ]:
        """Fused BF16->FP32 router GEMM + ``tl.topk`` sigmoid/bias-only selection (+ optional EP slot assign)."""
        num_tokens = x_2d.shape[0]
        logits, topk_idx, topk_w, slot_map, masked_m, tok_amax = (
            self._alloc_route_buffers(num_tokens, x_2d.device, stream_ptr, capturing)
        )
        single_token = num_tokens == 1
        use_bf16_cuda = (
            x_2d.dtype == torch.bfloat16
            and self.gate_weight_bf16 is not None
            and x_2d.is_cuda
        )
        use_gemv_pdl = (
            use_bf16_cuda
            and single_token
            and self.num_experts <= 512
            and self.gate_weight_bf16.is_contiguous()
        )

        if use_gemv_pdl:
            w_bf16 = self.gate_weight_bf16
            be = 1 if self.num_experts <= 192 else 4
            _launch_triton_fast(
                _decode_router_gemm_pdl_kernel,
                (_ceil_div(self.num_experts, be),),
                (
                    x_2d,
                    w_bf16,
                    logits,
                    x_2d.stride(0),
                    w_bf16.stride(0),
                    logits.stride(0),
                    num_tokens,
                    self.num_experts,
                    self.hidden_size,
                ),
                {"BLOCK_E": be, "BLOCK_K": 1024},
                num_warps=8,
                stream_ptr=stream_ptr,
                dev_idx=dev_idx,
                capturing=capturing,
                launch_pdl=False,
                spec_key=(
                    triton_ptr_spec(x_2d, w_bf16, logits),
                    stride_spec(
                        x_2d.stride(0),
                        w_bf16.stride(0),
                        logits.stride(0),
                        self.num_experts,
                        self.hidden_size,
                    ),
                ),
            )
            wait_pdl = True
        else:
            if use_bf16_cuda:
                torch.mm(
                    x_2d,
                    self._get_gate_weight_t(True),
                    out_dtype=torch.float32,
                    out=logits,
                )
            else:
                torch.mm(
                    x_2d.to(torch.float32), self._get_gate_weight_t(False), out=logits
                )
            if assign_slots and not single_token:
                masked_m.zero_()
            wait_pdl = False

        has_bias = self.gate_bias_f32 is not None
        _launch_triton_fast(
            _fused_sigmoid_topk_assign_kernel,
            (num_tokens,),
            (
                logits,
                self.gate_bias_f32 if has_bias else topk_idx,
                topk_idx,
                topk_w,
                slot_map,
                masked_m,
                self.route_scale,
                self.ep_start,
                self.num_local_experts,
            ),
            {
                "NUM_EXPERTS": self.num_experts,
                "TOP_K": self.top_k,
                "TOP_K_POW2": self._top_k_pow2,
                "BLOCK_E": self._block_e,
                "HAS_BIAS": has_bias,
                "ASSIGN_SLOTS": assign_slots,
                "SINGLE_TOKEN": assign_slots and single_token,
                "USE_PDL": use_pdl and assign_slots,
                "WAIT_PDL": wait_pdl,
            },
            num_warps=self._router_warps,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            launch_pdl=wait_pdl,
        )
        if not assign_slots:
            return topk_w, topk_idx, None, None, tok_amax
        return topk_w, topk_idx, slot_map, masked_m, tok_amax

    def _route_and_assign(
        self,
        x_2d: torch.Tensor,
        stream_ptr: int,
        dev_idx: int,
        capturing: bool = False,
        use_pdl: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        topk_w, topk_idx, slot_map, masked_m, tok_amax = self._route_tokens(
            x_2d, stream_ptr, dev_idx, capturing, use_pdl=use_pdl, assign_slots=True
        )
        assert slot_map is not None and masked_m is not None
        return topk_w, topk_idx, slot_map, masked_m, tok_amax

    def _assign_ep_slots(
        self,
        topk_idx: torch.Tensor,
        stream_ptr: int,
        dev_idx: int,
        capturing: bool = False,
        use_pdl: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assign local-expert slots from gathered ``topk_idx [N, K]`` (skips ``-1``)."""
        num_tokens = topk_idx.shape[0]
        slot_map, masked_m, tok_amax = self._alloc_assign_buffers(
            num_tokens, topk_idx.device, stream_ptr, capturing
        )
        masked_m.zero_()
        _launch_triton_fast(
            _assign_ep_slots_kernel,
            (num_tokens,),
            (topk_idx, slot_map, masked_m, self.ep_start, self.num_local_experts),
            {
                "TOP_K": self.top_k,
                "TOP_K_POW2": self._top_k_pow2,
                "USE_PDL": use_pdl,
            },
            num_warps=1,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
        )
        return slot_map, masked_m, tok_amax

    @staticmethod
    def _resolve_stage_pad_tokens(
        local_tokens: int,
        device: torch.device,
        stage_max_tokens: Optional[int],
        capturing: bool,
    ) -> int:
        """Resolve per-rank padded token count across ``Group.STAGE`` (zero D2H sync in graph)."""
        if stage_max_tokens is not None:
            return int(stage_max_tokens)
        if not torch.distributed.is_initialized():
            return int(local_tokens)
        gloo_pg = collective_torch._stage_gloo_group
        if gloo_pg is not None:
            t = torch.tensor([local_tokens], dtype=torch.int64, device="cpu")
            torch.distributed.all_reduce(
                t, op=torch.distributed.ReduceOp.MAX, group=gloo_pg
            )
            return int(t.item())
        if capturing:
            return int(local_tokens)
        if collective_torch._initialized:
            pg = collective_torch._get_group(Group.STAGE)
            backend = torch.distributed.get_backend(pg)
            t_dev = device if backend != "gloo" else torch.device("cpu")
            t = torch.tensor([local_tokens], dtype=torch.int64, device=t_dev)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=pg)
            return int(t.item())
        backend = torch.distributed.get_backend()
        t_dev = device if backend != "gloo" else torch.device("cpu")
        t = torch.tensor([local_tokens], dtype=torch.int64, device=t_dev)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
        return int(t.item())

    @staticmethod
    def _stage_all_gather_packed(
        tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if collective_torch._initialized:
            outs = collective_torch.all_gather_packed(tensors, Group.STAGE)
            return outs[0], outs[1], outs[2]
        world_size = torch.distributed.get_world_size()
        outs = []
        for t in tensors:
            src = t if t.is_contiguous() else t.contiguous()
            out = torch.empty(
                (world_size * src.shape[0], *src.shape[1:]),
                device=src.device,
                dtype=src.dtype,
            )
            torch.distributed.all_gather_into_tensor(out, src)
            outs.append(out)
        return outs[0], outs[1], outs[2]

    @staticmethod
    def _stage_reduce_scatter(tensor: torch.Tensor) -> torch.Tensor:
        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        if collective_torch._initialized:
            nvlink_comm = collective_torch.get_nvlink_comm(Group.STAGE)
            nv_out = collective_torch.nvlink_reduce_scatter(nvlink_comm, src)
            if nv_out is not None:
                return nv_out
            if src.dtype in (torch.bfloat16, torch.float16):
                return collective_torch.reduce_scatter(src.float(), Group.STAGE).to(
                    src.dtype
                )
            return collective_torch.reduce_scatter(src, Group.STAGE)
        world_size = torch.distributed.get_world_size()
        chunk = src.shape[0] // world_size
        out = torch.empty((chunk, *src.shape[1:]), device=src.device, dtype=src.dtype)
        torch.distributed.reduce_scatter_tensor(
            out, src, op=torch.distributed.ReduceOp.SUM
        )
        return out

    def _select_m_cap(
        self, num_tokens: int, masked_m: torch.Tensor, capturing: bool
    ) -> int:
        """Select bucketized per-expert row capacity ``m_cap`` (zero D2H sync when workspace fits)."""
        # For T<=128 (rm=1, single MMA M-tile) and CUDA Graph capture, never sync D2H:
        # distinct top-k experts guarantee masked_m[e] <= num_tokens <= m_cap.
        if num_tokens <= 128 or capturing:
            return _bucket_m_cap(num_tokens)
        m_upper = _bucket_m_cap(num_tokens)
        if masked_m.is_cuda:
            est_bytes = (
                self.num_local_experts
                * m_upper
                * (2 * self.intermediate_size * 4 + self.hidden_size // 2)
            )
            if est_bytes <= 256 * (1024**2):
                return m_upper
        actual_max = int(masked_m.max().item())
        if actual_max == 0:
            return 0
        return _bucket_m_cap(actual_max)

    def _alloc_nvfp4_compute_buffers(
        self,
        m_cap: int,
        rm: int,
        rk1: int,
        rk2: int,
        device: torch.device,
        stream_ptr: int,
        capturing: bool,
    ):
        """Slice disjoint-lifetime aliased NVFP4 compute buffers (cached views in eager)."""
        e_loc = self.num_local_experts
        h = self.hidden_size
        inter = self.intermediate_size

        # Region 1: per-slot amax (live across stages)
        amax_bytes = _align_up(e_loc * m_cap * 4)
        # Region 2: (a1_q, a1_sf) aliased with (a2_q, a2_sf) (disjoint lifetimes)
        a1_bytes = _align_up(e_loc * m_cap * (h // 2)) + _align_up(
            e_loc * rm * rk1 * 512
        )
        a2_bytes = _align_up(e_loc * m_cap * (inter // 2)) + _align_up(
            e_loc * rm * rk2 * 512
        )
        reg2_bytes = max(a1_bytes, a2_bytes)
        # Region 3: gate_up FP32 aliased with down BF16 (disjoint lifetimes)
        gu_bytes = _align_up(e_loc * m_cap * (2 * inter) * 4)
        down_bytes = _align_up(e_loc * m_cap * h * 2)
        reg3_bytes = max(gu_bytes, down_bytes)

        total_bytes = amax_bytes * 2 + reg2_bytes + reg3_bytes
        if not capturing:
            pool = _get_eager_pool(device, stream_ptr)
            slab = pool.get_compute_slab(total_bytes, device)
            vkey = ("nvfp4", e_loc, m_cap, h, inter)
            if vkey in pool.compute_views:
                return pool.compute_views[vkey]
            if len(pool.compute_views) >= 64:
                pool.compute_views.clear()
        else:
            slab = torch.empty((total_bytes,), dtype=torch.uint8, device=device)
            pool = None
            vkey = None

        off = 0
        a1_amax, off = _slice_tensor(slab, off, (e_loc, m_cap), torch.float32)
        a2_amax, off = _slice_tensor(slab, off, (e_loc, m_cap), torch.float32)

        reg2_off = off
        a1_q, r2 = _slice_tensor(slab, reg2_off, (e_loc, m_cap, h // 2), torch.uint8)
        a1_sf, _ = _slice_tensor(
            slab, r2, (e_loc, rm, rk1, 32, 4, 4), torch.float8_e4m3fn
        )
        a1_sf_i32 = a1_sf.view(torch.int32)
        a2_q, r2b = _slice_tensor(
            slab, reg2_off, (e_loc, m_cap, inter // 2), torch.uint8
        )
        a2_sf, _ = _slice_tensor(
            slab, r2b, (e_loc, rm, rk2, 32, 4, 4), torch.float8_e4m3fn
        )
        a2_sf_i32 = a2_sf.view(torch.int32)

        reg3_off = reg2_off + reg2_bytes
        gate_up, _ = _slice_tensor(
            slab, reg3_off, (e_loc, m_cap, 2 * inter), torch.float32
        )
        down, _ = _slice_tensor(slab, reg3_off, (e_loc, m_cap, h), torch.bfloat16)
        views = (
            a1_q,
            a1_sf,
            a1_sf_i32,
            a1_amax,
            gate_up,
            a2_q,
            a2_sf,
            a2_sf_i32,
            a2_amax,
            down,
        )
        if pool is not None and vkey is not None:
            pool.compute_views[vkey] = views
        return views

    def _alloc_mxfp8_compute_buffers(
        self,
        m_cap: int,
        rm: int,
        rk1: int,
        rk2: int,
        device: torch.device,
        stream_ptr: int,
        capturing: bool,
    ):
        """Slice disjoint-lifetime aliased MXFP8 compute buffers (cached views in eager)."""
        e_loc = self.num_local_experts
        h = self.hidden_size
        inter = self.intermediate_size

        a1_bytes = _align_up(e_loc * m_cap * h) + _align_up(e_loc * rm * rk1 * 512)
        a2_bytes = _align_up(e_loc * m_cap * inter) + _align_up(e_loc * rm * rk2 * 512)
        reg2_bytes = max(a1_bytes, a2_bytes)

        gu_bytes = _align_up(e_loc * m_cap * (2 * inter) * 4)
        down_bytes = _align_up(e_loc * m_cap * h * 2)
        reg3_bytes = max(gu_bytes, down_bytes)

        total_bytes = reg2_bytes + reg3_bytes
        if not capturing:
            pool = _get_eager_pool(device, stream_ptr)
            slab = pool.get_compute_slab(total_bytes, device)
            vkey = ("mxfp8", e_loc, m_cap, h, inter)
            if vkey in pool.compute_views:
                return pool.compute_views[vkey]
            if len(pool.compute_views) >= 64:
                pool.compute_views.clear()
        else:
            slab = torch.empty((total_bytes,), dtype=torch.uint8, device=device)
            pool = None
            vkey = None

        a1_q, r2 = _slice_tensor(slab, 0, (e_loc, m_cap, h), torch.float8_e4m3fn)
        a1_sf, _ = _slice_tensor(slab, r2, (e_loc, rm, rk1, 32, 4, 4), torch.uint8)
        a1_sf_i32 = a1_sf.view(torch.int32)
        a1_sf_e8m0 = a1_sf.view(torch.float8_e8m0fnu)
        a2_q, r2b = _slice_tensor(slab, 0, (e_loc, m_cap, inter), torch.float8_e4m3fn)
        a2_sf, _ = _slice_tensor(slab, r2b, (e_loc, rm, rk2, 32, 4, 4), torch.uint8)
        a2_sf_i32 = a2_sf.view(torch.int32)
        a2_sf_e8m0 = a2_sf.view(torch.float8_e8m0fnu)

        gate_up, _ = _slice_tensor(
            slab, reg2_bytes, (e_loc, m_cap, 2 * inter), torch.float32
        )
        down, _ = _slice_tensor(slab, reg2_bytes, (e_loc, m_cap, h), torch.bfloat16)
        views = (
            a1_q,
            a1_sf_i32,
            a1_sf_e8m0,
            gate_up,
            a2_q,
            a2_sf_i32,
            a2_sf_e8m0,
            down,
        )
        if pool is not None and vkey is not None:
            pool.compute_views[vkey] = views
        return views

    def _forward_blackwell_local(self, x_2d: torch.Tensor) -> torch.Tensor:
        num_tokens = int(x_2d.shape[0])
        device = x_2d.device
        dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(device)
        x_contig = x_2d.contiguous()
        use_pdl = (num_tokens <= 128) or capturing
        if capturing or num_tokens <= _PREFILL_MOE_CHUNK:
            topk_w, topk_idx, slot_map, masked_m, tok_amax = self._route_and_assign(
                x_contig, stream_ptr, dev_idx, capturing, use_pdl=use_pdl
            )
            if self._backend == "flashinfer_nvfp4":
                return self._forward_nvfp4_from_routing(
                    x_contig,
                    topk_w,
                    topk_idx,
                    slot_map,
                    masked_m,
                    tok_amax,
                    x_2d.dtype,
                    device,
                    dev_idx,
                    stream_ptr,
                    capturing,
                    use_pdl,
                )
            return self._forward_mxfp8_from_routing(
                x_contig,
                topk_w,
                topk_idx,
                slot_map,
                masked_m,
                x_2d.dtype,
                device,
                dev_idx,
                stream_ptr,
                capturing,
                use_pdl,
            )

        topk_w, topk_idx, _, _, _ = self._route_tokens(
            x_contig,
            stream_ptr,
            dev_idx,
            capturing=False,
            use_pdl=False,
            assign_slots=False,
        )
        return self._forward_blackwell_from_routing(
            x_contig,
            topk_w,
            topk_idx,
            x_2d.dtype,
            device,
            dev_idx,
            stream_ptr,
            capturing=False,
        )

    def _forward_blackwell_from_routing(
        self,
        x_contig: torch.Tensor,
        topk_w: torch.Tensor,
        topk_idx: torch.Tensor,
        out_dtype: torch.dtype,
        device: torch.device,
        dev_idx: int,
        stream_ptr: int,
        capturing: bool,
    ) -> torch.Tensor:
        total_tokens = int(x_contig.shape[0])
        is_nvfp4 = self._backend == "flashinfer_nvfp4"
        if capturing or total_tokens <= _PREFILL_MOE_CHUNK:
            use_pdl = (total_tokens <= 128) or capturing
            slot_map, masked_m, tok_amax = self._assign_ep_slots(
                topk_idx, stream_ptr, dev_idx, capturing, use_pdl=use_pdl
            )
            if is_nvfp4:
                return self._forward_nvfp4_from_routing(
                    x_contig,
                    topk_w,
                    topk_idx,
                    slot_map,
                    masked_m,
                    tok_amax,
                    out_dtype,
                    device,
                    dev_idx,
                    stream_ptr,
                    capturing,
                    use_pdl,
                )
            return self._forward_mxfp8_from_routing(
                x_contig,
                topk_w,
                topk_idx,
                slot_map,
                masked_m,
                out_dtype,
                device,
                dev_idx,
                stream_ptr,
                capturing,
                use_pdl,
            )

        out_bf16 = torch.empty(
            (total_tokens, self.hidden_size), dtype=torch.bfloat16, device=device
        )
        for start in range(0, total_tokens, _PREFILL_MOE_CHUNK):
            end = min(start + _PREFILL_MOE_CHUNK, total_tokens)
            x_chunk = x_contig[start:end]
            w_chunk = topk_w[start:end]
            idx_chunk = topk_idx[start:end]
            out_chunk = out_bf16[start:end]
            slot_chunk, masked_m_chunk, tok_amax_chunk = self._assign_ep_slots(
                idx_chunk, stream_ptr, dev_idx, capturing=False, use_pdl=False
            )
            if is_nvfp4:
                self._forward_nvfp4_from_routing(
                    x_chunk,
                    w_chunk,
                    idx_chunk,
                    slot_chunk,
                    masked_m_chunk,
                    tok_amax_chunk,
                    torch.bfloat16,
                    device,
                    dev_idx,
                    stream_ptr,
                    False,
                    False,
                    out_buf=out_chunk,
                )
            else:
                self._forward_mxfp8_from_routing(
                    x_chunk,
                    w_chunk,
                    idx_chunk,
                    slot_chunk,
                    masked_m_chunk,
                    torch.bfloat16,
                    device,
                    dev_idx,
                    stream_ptr,
                    False,
                    False,
                    out_buf=out_chunk,
                )
        return out_bf16.to(out_dtype) if out_dtype != torch.bfloat16 else out_bf16

    def _forward_nvfp4_from_routing(
        self,
        x_contig: torch.Tensor,
        topk_w: torch.Tensor,
        topk_idx: torch.Tensor,
        slot_map: torch.Tensor,
        masked_m: torch.Tensor,
        tok_amax: torch.Tensor,
        out_dtype: torch.dtype,
        device: torch.device,
        dev_idx: int,
        stream_ptr: int,
        capturing: bool,
        use_pdl: bool,
        out_buf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_tokens = x_contig.shape[0]
        e_loc = self.num_local_experts
        h = self.hidden_size
        inter = self.intermediate_size
        x_spec = (x_contig.dtype, (x_contig.data_ptr() & 15) == 0)

        m_cap = self._select_m_cap(num_tokens, masked_m, capturing)
        if m_cap == 0:
            if out_buf is not None:
                out_buf.zero_()
                return out_buf.to(out_dtype) if out_dtype != out_buf.dtype else out_buf
            return torch.zeros((num_tokens, h), dtype=out_dtype, device=device)

        rm = _ceil_div(m_cap, 128)
        rk1 = _ceil_div(h // 16, 4)
        rk2 = _ceil_div(inter // 16, 4)

        (
            a1_q,
            a1_sf,
            a1_sf_i32,
            a1_amax,
            gate_up,
            a2_q,
            a2_sf,
            a2_sf_i32,
            a2_amax,
            down,
        ) = self._alloc_nvfp4_compute_buffers(
            m_cap, rm, rk1, rk2, device, stream_ptr, capturing
        )

        # 1) Fused per-token SM103 PTX NVFP4 fouroversix_mae quant + scatter + packed int32 SF
        if h > 4096 and num_tokens <= 64:
            # 2D K-split saturates SMs for wide-H small-batch decode (e.g. Small H=4608 B=1..64).
            _launch_triton_fast(
                _row_amax_kernel,
                (num_tokens,),
                (x_contig, tok_amax),
                {"H": h, "BLOCK_K": 1024, "USE_PDL": use_pdl},
                num_warps=4,
                stream_ptr=stream_ptr,
                dev_idx=dev_idx,
                capturing=capturing,
                launch_pdl=use_pdl,
                spec_key=x_spec,
            )
            _launch_triton_fast(
                _quant_scatter_nvfp4_2d_kernel,
                (num_tokens, _ceil_div(h, 256)),
                (
                    x_contig,
                    tok_amax,
                    topk_idx,
                    slot_map,
                    a1_q,
                    a1_sf_i32,
                    a1_amax,
                    m_cap,
                    rm,
                    rk1,
                    self.ep_start,
                ),
                {"H": h, "TOP_K": self.top_k, "BLOCK_BLOCKS": 16, "USE_PDL": use_pdl},
                num_warps=4,
                stream_ptr=stream_ptr,
                dev_idx=dev_idx,
                capturing=capturing,
                launch_pdl=use_pdl,
                spec_key=x_spec,
            )
        else:
            q1_blocks = max(4, _next_pow2(h // 16)) if h <= 4096 else 64
            _launch_triton_fast(
                _quant_scatter_nvfp4_kernel,
                (num_tokens,),
                (
                    x_contig,
                    topk_idx,
                    slot_map,
                    a1_q,
                    a1_sf_i32,
                    a1_amax,
                    m_cap,
                    rm,
                    rk1,
                    self.ep_start,
                ),
                {
                    "H": h,
                    "TOP_K": self.top_k,
                    "BLOCK_BLOCKS": q1_blocks,
                    "USE_PDL": use_pdl,
                },
                num_warps=8 if (q1_blocks >= 128 and num_tokens <= 64) else 4,
                stream_ptr=stream_ptr,
                dev_idx=dev_idx,
                capturing=capturing,
                launch_pdl=use_pdl,
                spec_key=x_spec,
            )

        # 2) L1 NVFP4 grouped GEMM -> FP32 [E_local, m_cap, 2*inter]
        l1_gemm = self._get_compiled_gemm(is_l1=True, m_cap=m_cap)
        l1_gemm(
            a1_q,
            self.w13_weight,
            a1_sf,
            self.w13_scale_swizzled,
            gate_up,
            masked_m,
            self.w13_alpha,
            stream_ptr=stream_ptr,
        )

        # 3) Single-pass active-slot interleaved SiTU + SM103 PTX NVFP4 quant + packed int32 SF
        total_slots = num_tokens * self.top_k
        use_slot_map = total_slots <= (e_loc * m_cap)
        situ_grid = total_slots if use_slot_map else (e_loc * m_cap)
        h_pow2_i = 1 << (inter.bit_length() - 1) if inter > 0 else 0
        tail_i = inter - h_pow2_i
        use_situ_2seg = (
            num_tokens > 64
            and h_pow2_i >= 512
            and h_pow2_i <= 2048
            and tail_i > 0
            and tail_i <= (h_pow2_i // 2)
        )
        if use_situ_2seg:
            situ_args = (
                gate_up,
                masked_m,
                topk_idx,
                slot_map,
                a1_amax,
                a2_q,
                a2_sf_i32,
                a2_amax,
                m_cap,
                rm,
                rk2,
                self.ep_start,
                self.gate_softcap,
                self.up_softcap,
            )
            _launch_triton_fast(
                _fused_situ_nvfp4_quant_2seg_kernel,
                (situ_grid,),
                situ_args,
                {
                    "INTER": inter,
                    "H_MAIN": h_pow2_i,
                    "H_TAIL": max(64, _next_pow2(tail_i)),
                    "USE_SLOT_MAP": use_slot_map,
                },
                num_warps=2,
                stream_ptr=stream_ptr,
                dev_idx=dev_idx,
                capturing=capturing,
            )
        else:
            situ_blocks = max(4, _next_pow2(inter // 16)) if inter <= 4096 else 64
            situ_warps = 8 if num_tokens <= 64 else (2 if situ_blocks <= 128 else 4)
            _launch_triton_fast(
                _fused_situ_nvfp4_quant_kernel,
                (situ_grid,),
                (
                    gate_up,
                    masked_m,
                    topk_idx,
                    slot_map,
                    a1_amax,
                    a2_q,
                    a2_sf_i32,
                    a2_amax,
                    m_cap,
                    rm,
                    rk2,
                    self.ep_start,
                    self.gate_softcap,
                    self.up_softcap,
                ),
                {
                    "INTER": inter,
                    "BLOCK_BLOCKS": situ_blocks,
                    "USE_SLOT_MAP": use_slot_map,
                },
                num_warps=situ_warps,
                stream_ptr=stream_ptr,
                dev_idx=dev_idx,
                capturing=capturing,
            )

        # 4) L2 NVFP4 grouped GEMM -> BF16 [E_local, m_cap, H]
        l2_gemm = self._get_compiled_gemm(is_l1=False, m_cap=m_cap)
        l2_gemm(
            a2_q,
            self.w2_weight,
            a2_sf,
            self.w2_scale_swizzled,
            down,
            masked_m,
            self.w2_alpha,
            stream_ptr=stream_ptr,
        )

        # 5) Fused deterministic streaming FP32 top-k weighted combine with a2_amax rescaling
        out = (
            out_buf
            if out_buf is not None
            else torch.empty((num_tokens, h), dtype=torch.bfloat16, device=device)
        )
        block_h = (
            1024
            if (h >= 1024 and num_tokens >= 256)
            else (256 if (num_tokens <= 64 or h < 512) else 512)
        )
        _launch_triton_fast(
            _combine_topk_kernel,
            (num_tokens, _ceil_div(h, block_h)),
            (down, topk_idx, topk_w, slot_map, a2_amax, out, m_cap, self.ep_start),
            {"H": h, "TOP_K": self.top_k, "BLOCK_H": block_h, "HAS_A2_AMAX": True},
            num_warps=4 if num_tokens <= 64 else 2,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
        )
        return out.to(out_dtype) if out_dtype != torch.bfloat16 else out

    def _forward_mxfp8_from_routing(
        self,
        x_contig: torch.Tensor,
        topk_w: torch.Tensor,
        topk_idx: torch.Tensor,
        slot_map: torch.Tensor,
        masked_m: torch.Tensor,
        out_dtype: torch.dtype,
        device: torch.device,
        dev_idx: int,
        stream_ptr: int,
        capturing: bool,
        use_pdl: bool,
        out_buf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_tokens = x_contig.shape[0]
        e_loc = self.num_local_experts
        h = self.hidden_size
        inter = self.intermediate_size
        x_spec = (x_contig.dtype, (x_contig.data_ptr() & 15) == 0)

        m_cap = self._select_m_cap(num_tokens, masked_m, capturing)
        if m_cap == 0:
            if out_buf is not None:
                out_buf.zero_()
                return out_buf.to(out_dtype) if out_dtype != out_buf.dtype else out_buf
            return torch.zeros((num_tokens, h), dtype=out_dtype, device=device)

        rm = _ceil_div(m_cap, 128)
        rk1 = _ceil_div(h // 32, 4)
        rk2 = _ceil_div(inter // 32, 4)

        a1_q, a1_sf_i32, a1_sf_e8m0, gate_up, a2_q, a2_sf_i32, a2_sf_e8m0, down = (
            self._alloc_mxfp8_compute_buffers(
                m_cap, rm, rk1, rk2, device, stream_ptr, capturing
            )
        )
        w13_sf_e8m0, w2_sf_e8m0 = self._get_mxfp8_weight_scales_e8m0()

        # 1) Wide-tile MXFP8 block-32 quant + scatter into swizzled Blackwell MMA SF
        q1_block_k = 512 if num_tokens <= 32 else 1024
        if h < q1_block_k:
            q1_block_k = max(128, _next_pow2(h))
        _launch_triton_fast(
            _quant_scatter_mxfp8_kernel,
            (num_tokens, _ceil_div(h, q1_block_k)),
            (
                x_contig,
                topk_idx,
                slot_map,
                a1_q,
                a1_sf_i32,
                m_cap,
                rm,
                rk1,
                self.ep_start,
            ),
            {"H": h, "TOP_K": self.top_k, "BLOCK_K": q1_block_k, "USE_PDL": use_pdl},
            num_warps=4 if num_tokens <= 128 else 2,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            launch_pdl=use_pdl,
            spec_key=x_spec,
        )

        # 2) L1 MXFP8 grouped GEMM -> FP32 [E_local, m_cap, 2*inter]
        l1_gemm = self._get_compiled_gemm(is_l1=True, m_cap=m_cap)
        l1_gemm(
            a1_q,
            self.w13_weight,
            a1_sf_e8m0,
            w13_sf_e8m0,
            gate_up,
            masked_m,
            None,
            stream_ptr=stream_ptr,
        )

        # 3) Active-slot full-row interleaved SiTU + MXFP8 block-32 quant into swizzled SF
        total_slots = num_tokens * self.top_k
        use_slot_map = total_slots <= (e_loc * m_cap)
        situ_grid = total_slots if use_slot_map else (e_loc * m_cap)
        situ_block_k = 512 if inter >= 512 else max(128, _next_pow2(inter))
        _launch_triton_fast(
            _fused_situ_mxfp8_quant_kernel,
            (situ_grid,),
            (
                gate_up,
                masked_m,
                topk_idx,
                slot_map,
                a2_q,
                a2_sf_i32,
                m_cap,
                rm,
                rk2,
                self.ep_start,
                self.gate_softcap,
                self.up_softcap,
            ),
            {"INTER": inter, "BLOCK_K": situ_block_k, "USE_SLOT_MAP": use_slot_map},
            num_warps=4 if num_tokens <= 64 else 2,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
        )

        # 4) L2 MXFP8 grouped GEMM -> BF16 [E_local, m_cap, H]
        l2_gemm = self._get_compiled_gemm(is_l1=False, m_cap=m_cap)
        l2_gemm(
            a2_q,
            self.w2_weight,
            a2_sf_e8m0,
            w2_sf_e8m0,
            down,
            masked_m,
            None,
            stream_ptr=stream_ptr,
        )

        # 5) Fused deterministic streaming FP32 top-k weighted combine
        out = (
            out_buf
            if out_buf is not None
            else torch.empty((num_tokens, h), dtype=torch.bfloat16, device=device)
        )
        block_h = (
            1024
            if (h >= 1024 and num_tokens >= 256)
            else (256 if (num_tokens <= 64 or h < 512) else 512)
        )
        _launch_triton_fast(
            _combine_topk_kernel,
            (num_tokens, _ceil_div(h, block_h)),
            (down, topk_idx, topk_w, slot_map, out, out, m_cap, self.ep_start),
            {"H": h, "TOP_K": self.top_k, "BLOCK_H": block_h, "HAS_A2_AMAX": False},
            num_warps=4 if num_tokens <= 64 else 2,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
        )
        return out.to(out_dtype) if out_dtype != torch.bfloat16 else out

    def _forward_reference_from_routing(
        self,
        x_2d: torch.Tensor,
        topk_w: Optional[torch.Tensor] = None,
        topk_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        block_size = 16 if self.scheme == "nvfp4" else 32
        w13_scale = unswizzle_blackwell_block_scale(
            self.w13_scale_swizzled,
            2 * self.intermediate_size,
            self.hidden_size // block_size,
        )
        w2_scale = unswizzle_blackwell_block_scale(
            self.w2_scale_swizzled,
            self.hidden_size,
            self.intermediate_size // block_size,
        )
        return inkling2_moe_reference(
            x_2d,
            scheme=self.scheme,
            gate_weight=self.gate_weight_f32,
            gate_bias=self.gate_bias_f32,
            w13_weight=self.w13_weight,
            w13_scale=w13_scale,
            w2_weight=self.w2_weight,
            w2_scale=w2_scale,
            w13_amax=self.w13_amax,
            w13_denom=self.w13_denom,
            w2_amax=self.w2_amax,
            w2_denom=self.w2_denom,
            top_k=self.top_k,
            route_scale=self.route_scale,
            gate_softcap=self.gate_softcap,
            up_softcap=self.up_softcap,
            ep_rank=self.ep_rank,
            ep_size=self.ep_size,
            topk_w=topk_w,
            topk_idx=topk_idx,
        )

    def _forward_reference(self, x_2d: torch.Tensor) -> torch.Tensor:
        return self._forward_reference_from_routing(x_2d)

    def _uses_stage_ep_dispatch(self, dispatch_stage_ep: Optional[bool]) -> bool:
        if dispatch_stage_ep is not None:
            return (
                bool(dispatch_stage_ep)
                and self.ep_size > 1
                and torch.distributed.is_initialized()
            )
        return (
            self.ep_size > 1
            and (self.dp_size > 1 or self.cp_enabled)
            and torch.distributed.is_initialized()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        reduce_output: bool = True,
        dispatch_stage_ep: Optional[bool] = None,
        stage_max_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        """Run Inkling-2 Sparse MoE forward on ``[..., H]`` tensor."""
        orig_shape = hidden_states.shape
        x_2d = hidden_states.reshape(-1, self.hidden_size)
        local_tokens = int(x_2d.shape[0])

        if self._uses_stage_ep_dispatch(dispatch_stage_ep):
            device = x_2d.device
            if x_2d.is_cuda:
                dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(device)
            else:
                dev_idx, stream_ptr, capturing = 0, 0, False

            pad_tokens = self._resolve_stage_pad_tokens(
                local_tokens, device, stage_max_tokens, capturing
            )
            if pad_tokens == 0:
                return hidden_states.new_empty(orig_shape)

            use_fast_cuda = (
                self._backend in ("flashinfer_nvfp4", "flashinfer_mxfp8")
                and x_2d.is_cuda
            )
            if local_tokens == 0:
                x_pad = torch.zeros(
                    (pad_tokens, self.hidden_size), dtype=x_2d.dtype, device=device
                )
                topk_idx_pad = torch.full(
                    (pad_tokens, self.top_k), -1, dtype=torch.int32, device=device
                )
                topk_w_pad = torch.zeros(
                    (pad_tokens, self.top_k), dtype=torch.float32, device=device
                )
            else:
                x_contig_loc = x_2d.contiguous()
                if use_fast_cuda:
                    use_pdl_loc = (local_tokens <= 128) or capturing
                    topk_w_loc, topk_idx_loc, _, _, _ = self._route_tokens(
                        x_contig_loc,
                        stream_ptr,
                        dev_idx,
                        capturing,
                        use_pdl=use_pdl_loc,
                        assign_slots=False,
                    )
                else:
                    topk_w_loc, topk_idx_loc = inkling2_router_reference(
                        x_contig_loc,
                        self.gate_weight_f32,
                        self.gate_bias_f32,
                        top_k=self.top_k,
                        route_scale=self.route_scale,
                    )
                    topk_idx_loc = topk_idx_loc.to(torch.int32)

                if local_tokens < pad_tokens:
                    x_pad = torch.zeros(
                        (pad_tokens, self.hidden_size),
                        dtype=x_contig_loc.dtype,
                        device=device,
                    )
                    x_pad[:local_tokens].copy_(x_contig_loc)
                    topk_idx_pad = torch.full(
                        (pad_tokens, self.top_k), -1, dtype=torch.int32, device=device
                    )
                    topk_idx_pad[:local_tokens].copy_(topk_idx_loc)
                    topk_w_pad = torch.zeros(
                        (pad_tokens, self.top_k), dtype=torch.float32, device=device
                    )
                    topk_w_pad[:local_tokens].copy_(topk_w_loc)
                else:
                    x_pad = x_contig_loc
                    topk_idx_pad = topk_idx_loc
                    topk_w_pad = topk_w_loc

            x_all, topk_idx_all, topk_w_all = self._stage_all_gather_packed(
                (x_pad, topk_idx_pad, topk_w_pad)
            )

            if use_fast_cuda:
                out_all = self._forward_blackwell_from_routing(
                    x_all,
                    topk_w_all,
                    topk_idx_all,
                    x_2d.dtype,
                    device,
                    dev_idx,
                    stream_ptr,
                    capturing,
                )
            else:
                out_all = self._forward_reference_from_routing(
                    x_all, topk_w=topk_w_all, topk_idx=topk_idx_all
                )

            out_local = self._stage_reduce_scatter(out_all)
            return out_local[:local_tokens].reshape(orig_shape)

        if local_tokens == 0:
            return hidden_states.new_empty(orig_shape)

        if self._backend in ("flashinfer_nvfp4", "flashinfer_mxfp8") and x_2d.is_cuda:
            out = self._forward_blackwell_local(x_2d)
        else:
            out = self._forward_reference(x_2d)

        if reduce_output and self.ep_size > 1 and torch.distributed.is_initialized():
            out = collective_torch.all_reduce(out, self._reduce_group)

        return out.reshape(orig_shape)
