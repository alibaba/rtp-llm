# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

"""DeepGEMM producer epilogues with V4.1's original quantization boundaries."""

from __future__ import annotations

import os
import threading
from functools import lru_cache

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.dsv41._v41_fused_qkv import is_supported
from rtp_llm.models_py.modules.dsv41.utils import V41MXFP8Linear
from rtp_llm.models_py.modules.dsv41.sm90_deepgemm_dense import native_mn_major_scales


class _NativePrepared(threading.local):
    def __init__(self):
        self.keys = set()


_NATIVE_PREPARED = _NativePrepared()
_DEEP_GEMM = None
_CUTE_MODULE = None


@lru_cache(maxsize=16)
def _device_capability(device_index: int):
    return torch.cuda.get_device_capability(device_index)


def _get_deep_gemm():
    global _DEEP_GEMM
    if _DEEP_GEMM is None:
        import deep_gemm

        _DEEP_GEMM = deep_gemm
    return _DEEP_GEMM


def _get_cute_module():
    global _CUTE_MODULE
    if _CUTE_MODULE is None:
        from rtp_llm.models_py.modules.dsv41 import _v41_query_quant_cute

        _CUTE_MODULE = _v41_query_quant_cute
    return _CUTE_MODULE


def _native_signature(api, operation, x, rows):
    from rtp_llm.models_py.modules.dsv41.fp8._v41_wo_a_quant import _context

    return (
        operation,
        x.device.index,
        _context(),
        rows,
        api.get_jit_config_fingerprint(),
    )


def try_project_indexer_q(linear, qr, freqs, positions, quantized_input=None):
    """Project directly into RoPE/FP4 query storage; leave other linears unchanged."""
    if (
        not isinstance(linear, V41MXFP8Linear)
        or not qr.is_cuda
        or qr.dtype != torch.bfloat16
        or (linear.N, linear.K) != (4096, 1280)
        or freqs.ndim != 2
        or freqs.shape[1] != 32
        or torch.cuda.get_device_capability(qr.device)[0] != 10
    ):
        return None
    import deep_gemm

    if not callable(getattr(deep_gemm, "fp8_indexer_q_rope_fp4", None)):
        return None
    rows = qr.numel() // 1280
    with torch.cuda.device(qr.device):
        capturing = torch.cuda.is_current_stream_capturing()
        key = _native_signature(deep_gemm, "indexer_q", qr, rows)
        if capturing and key not in _NATIVE_PREPARED.keys:
            return None
        pair = (
            linear._quantize_input(qr) if quantized_input is None else quantized_input
        )
        payload = torch.empty((rows, 32, 64), device=qr.device, dtype=torch.int8)
        scales = torch.empty((rows, 32), device=qr.device, dtype=torch.int32)
        deep_gemm.fp8_indexer_q_rope_fp4(
            (pair[0].reshape(rows, 1280), pair[1]),
            (linear.weight, linear.weight_scales),
            freqs,
            positions.reshape(rows).to(torch.int64).contiguous(),
            payload,
            scales,
        )
        if not capturing:
            _NATIVE_PREPARED.keys.add(key)
    return payload, scales


def try_project_qkv_to_cache(attn, x, freqs, cache, slots, quantized_input=None):
    """Use the native producer when its complete Q/SWA contract is supported.

    Other shapes retain the existing model path. Capture accepts only an
    eagerly prepared configuration on the same host thread and CUDA context.
    """
    linear = getattr(attn, "wq_a_wkv", None)
    if (
        os.environ.get("DSV41_FUSED_QUERY_QUANT", "1") != "1"
        or os.environ.get("DSV41_FUSED_QKV_ROPE_CACHE", "1") != "1"
        or os.environ.get("DSV4_FP8_QUANT_KERNEL", "auto").strip().lower()
        not in ("auto", "legacy")
        or not isinstance(attn.wq_b, V41MXFP8Linear)
        or not isinstance(linear, V41MXFP8Linear)
        or not is_supported(linear, x, attn.q_norm, attn.q_lora_rank)
        or (linear.N, linear.K, attn.q_lora_rank) != (1792, 5120, 1280)
        or not 0 < x.numel() // 5120 <= 512
        or not getattr(attn, "skip_post_q_norm", False)
        or attn.rope_head_dim != 64
        or attn.kv_norm.dtype != torch.bfloat16
        or cache is None
        or slots is None
        or cache.dtype != torch.uint8
        or cache.ndim != 3
        or cache.shape[-1] != 528
        or cache.stride(1) != 528
        or cache.stride(2) != 1
        or cache.stride(0) % 8
        or torch.cuda.get_device_capability(x.device)[0] != 10
    ):
        return None
    import deep_gemm

    if not callable(getattr(deep_gemm, "dsv41_qkv", None)):
        return None
    if deep_gemm.get_num_sms() < 14 * triton.cdiv(x.numel() // 5120, 80):
        return None
    from rtp_llm.models_py.modules.dsv41.fp8._trap_utils import (
        trap_invalid_kv_access_enabled,
    )

    rows = x.numel() // 5120
    with torch.cuda.device(x.device):
        capturing = torch.cuda.is_current_stream_capturing()
        key = _native_signature(deep_gemm, "qkv", x, rows)
        if capturing and key not in _NATIVE_PREPARED.keys:
            return None
        pair = linear._quantize_input(x) if quantized_input is None else quantized_input
        pair = (pair[0].reshape(rows, 5120), pair[1])
        qr = torch.empty((rows, 1280), device=x.device, dtype=torch.bfloat16)
        q8 = torch.empty_like(qr, dtype=torch.float8_e4m3fn)
        sf = torch.empty(
            (10, (rows + 3) // 4 * 4), device=x.device, dtype=torch.int32
        ).T[:rows]
        kv = torch.empty((rows, 512), device=x.device, dtype=torch.bfloat16)
        deep_gemm.dsv41_qkv(
            pair,
            (linear.weight, linear.weight_scales),
            attn.q_norm,
            attn.kv_norm,
            freqs,
            cache,
            slots.to(torch.int64).contiguous(),
            qr,
            q8,
            sf,
            kv,
            eps=attn.eps,
            trap_invalid_slots=trap_invalid_kv_access_enabled(),
        )
        if not capturing:
            _NATIVE_PREPARED.keys.add(key)
    return (
        qr.view(*x.shape[:-1], 1280),
        kv.view(*x.shape[:-1], 512),
        (q8.view(*x.shape[:-1], 1280), sf),
    )


@triton.jit
def _query_norm_quant_kernel(
    X,
    W,
    Y,
    Q,
    SF,
    stride_x,
    stride_sf,
    D: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr = False,
    EMIT_NORM: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    # Immutable weights may be loaded while QA is still producing activations.
    w = tl.load(W + cols, cols < D, 0).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(X + row * stride_x + cols, cols < D, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    # Match the existing strided norm's materialized BF16 boundary.
    y = (x * inv * w).to(tl.bfloat16)
    if EMIT_NORM:
        tl.store(Y + row * D + cols, y, cols < D)
    groups = tl.reshape(y.to(tl.float32), (BLOCK // 32, 32))
    amax = tl.max(tl.abs(groups), 1)
    # The legacy CUDA producer clamps the scale itself to 1e-10.
    raw = tl.maximum(tl.div_rn(amax, 448.0), 1.0e-10)
    bits = raw.to(tl.uint32, bitcast=True)
    exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    quant = tl.div_rn(groups, scale[:, None])
    quant = tl.minimum(tl.maximum(quant, -448.0), 448.0)
    tl.store(Q + row * D + cols, tl.reshape(quant, (BLOCK,)), cols < D)
    if PDL:
        # QB may initialize during scale packing, but must wait before reads.
        tl.extra.cuda.gdc_launch_dependents()
    group_ids = tl.arange(0, BLOCK // 32)
    exponent = tl.where(group_ids < D // 32, exponent, 0)
    packed = tl.sum(
        tl.reshape(exponent, (BLOCK // 128, 4)) << (tl.arange(0, 4)[None, :] * 8),
        1,
    )
    packs = tl.arange(0, BLOCK // 128)
    tl.store(SF + packs * stride_sf + row, packed, packs < triton.cdiv(D, 128))


def query_norm_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    pdl: bool = False,
    emit_norm: bool = True,
):
    """Return BF16 Q (or None when emit_norm=False) plus FP8 Q and packed UE8M0 scales."""
    cap = _device_capability(x.device.index) if x.is_cuda else (0, 0)
    pdl = pdl or (cap[0] >= 9 and _get_deep_gemm().get_pdl())
    flat = x.view(-1, x.shape[-1])
    rows, width = flat.shape
    if width == 1280 and x.is_cuda and x.dtype == torch.bfloat16 and cap == (10, 0):
        cute_mod = _get_cute_module()
        result = (
            cute_mod.try_query_norm_quant(x, weight, eps, pdl=pdl)
            if emit_norm
            else cute_mod.try_query_norm_quant(x, weight, eps, pdl=pdl, emit_norm=False)
        )
        if result is not None:
            return result
    normalized = (
        torch.empty(x.shape, device=x.device, dtype=x.dtype) if emit_norm else None
    )
    quantized = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    padded_rows = (rows + 3) // 4 * 4
    scale_packs = triton.cdiv(width // 32, 4)
    scales = torch.empty_strided(
        (padded_rows, scale_packs),
        (1, padded_rows or 1),
        device=x.device,
        dtype=torch.int32,
    )
    if padded_rows != rows:
        scales = scales[:rows]
    if rows:
        _query_norm_quant_kernel[(rows,)](
            flat,
            weight,
            normalized if emit_norm else quantized,
            quantized,
            scales,
            flat.stride(0),
            scales.stride(1),
            width,
            eps,
            triton.next_power_of_2(width),
            PDL=pdl,
            launch_pdl=pdl,
            EMIT_NORM=emit_norm,
            num_warps=8 if width > 1024 else 4,
            enable_fp_fusion=False,
        )
    return normalized, (quantized, scales)


def try_project_quantized_qkv(attn, x, quantized_input=None, *, pdl: bool = False):
    """Decode-only projection with an explicit, forward-local quantized Q."""
    if os.environ.get("DSV41_FUSED_QUERY_QUANT", "1") != "1":
        return None
    linear = getattr(attn, "wq_a_wkv", None)
    if not isinstance(attn.wq_b, V41MXFP8Linear):
        return None
    if not is_supported(linear, x, attn.q_norm, attn.q_lora_rank):
        return None
    if attn.q_lora_rank % 32 or attn.q_lora_rank < 128:
        return None
    quant_kernel = os.environ.get("DSV4_FP8_QUANT_KERNEL", "auto").strip().lower()
    elements = (x.numel() // x.shape[-1]) * attn.q_lora_rank
    # Preserve the existing fusion range; large auto inputs use the original
    # norm path and public quantization entry, which also follows legacy rules.
    # Explicit v2 and unknown settings are handled by the original consumer.
    if quant_kernel not in ("auto", "legacy") or (
        quant_kernel == "auto" and elements >= 4 * 1024 * 1024
    ):
        return None
    projected = (
        linear(x)
        if quantized_input is None
        else linear.forward_quantized(*quantized_input).view(*x.shape[:-1], linear.N)
    )
    # Every decode consumer of this one quantization must accept the native
    # FP32 MN-major layout before it can be emitted. ``wq_b`` is the SM90
    # adapter on SM90; the SM10x merged Q-B linear (which needs packed words)
    # only exists where ``wq_b`` is not, so the two can never both apply.
    index_wq = getattr(attn, "index_wq", None)
    fp32_scales = uses_native_mn_major_scales(attn)
    quantize = query_norm_quant_mn_major if fp32_scales else query_norm_quant
    qr, quantized = quantize(
        projected[..., : attn.q_lora_rank], attn.q_norm, attn.eps, pdl=pdl
    )
    return qr, projected[..., attn.q_lora_rank :], quantized


def try_project_prefill_quantized_qkv(
    attn,
    x,
    quantized_input=None,
    *,
    quant_kernel: str = "auto",
    emit_norm: bool = False,
    pdl: bool = False,
):
    """Prefill Q/KV projection with fused strided Q RMSNorm + group32 MXFP8 quant.

    V4.1 dense group32 quantization uses legacy scale semantics at all prefill
    row counts when ``quant_kernel`` is ``auto`` or ``legacy``.
    """
    linear = getattr(attn, "wq_a_wkv", None)
    if not isinstance(getattr(attn, "wq_b", None), V41MXFP8Linear):
        return None
    if getattr(attn, "is_index_source", False) and not isinstance(
        getattr(attn, "index_wq", None), V41MXFP8Linear
    ):
        return None
    if not is_supported(linear, x, attn.q_norm, attn.q_lora_rank):
        return None
    if torch.version.hip is not None or _device_capability(x.device.index)[0] not in (9, 10):
        return None
    if attn.q_lora_rank % 128 != 0:
        return None
    if quant_kernel.strip().lower() not in ("auto", "legacy"):
        return None
    projected = (
        linear(x)
        if quantized_input is None
        else linear.forward_quantized(*quantized_input).view(*x.shape[:-1], linear.N)
    )
    fp32_scales = uses_native_mn_major_scales(attn)
    quantize = query_norm_quant_mn_major if fp32_scales else query_norm_quant
    qr, quantized = quantize(
        projected[..., : attn.q_lora_rank],
        attn.q_norm,
        attn.eps,
        pdl=pdl,
        emit_norm=emit_norm,
    )
    return qr, projected[..., attn.q_lora_rank :], quantized


def query_norm_quant_mn_major(x, weight, eps, *, pdl=False, emit_norm=True):
    """SM90 native-scale producer; keep the packed SM100 kernel unchanged."""
    from rtp_llm.models_py.modules.dsv41._sm90_v41_query_quant import (
        query_norm_quant_mn_major as sm90_quantize,
    )

    return sm90_quantize(x, weight, eps, pdl=pdl, emit_norm=emit_norm)


def uses_native_mn_major_scales(attn) -> bool:
    """Return whether all quantized-query consumers on ``attn`` use FP32 MN-major scales."""
    if not native_mn_major_scales(getattr(attn, "wq_b", None)):
        return False
    index_wq = getattr(attn, "index_wq", None)
    if index_wq is None or not getattr(attn, "is_index_source", True):
        return True
    return native_mn_major_scales(index_wq)


def repack_mn_major_scales(sf_rm: torch.Tensor) -> torch.Tensor:
    """Repack row-major or sliced scales into contiguous TMA MN-major layout."""
    t_c, cols = sf_rm.shape
    if sf_rm.dtype == torch.float32:
        from rtp_llm.models_py.modules.dsv41._sm90_quant_scale_fused import (
            mn_major_scale_output,
        )

        c_sf = mn_major_scale_output(t_c, cols, sf_rm.device)
        if t_c:
            c_sf.copy_(sf_rm)
        return c_sf
    padded_t = (t_c + 3) // 4 * 4
    c_sf = torch.empty_strided(
        (padded_t, cols),
        (1, padded_t or 1),
        device=sf_rm.device,
        dtype=sf_rm.dtype,
    )
    if padded_t != t_c:
        c_sf = c_sf[:t_c]
    if t_c:
        c_sf.copy_(sf_rm)
    return c_sf


def split_quantized_query(qr_q, rows: int, chunk: int):
    """Split ``(q8, sf)`` into ``chunk``-sized pairs, repacking FP32 MN-major scales."""
    if rows <= chunk:
        return (qr_q,)
    q8, sf = qr_q
    q8_chunks = q8.split(chunk)
    if sf.dtype != torch.float32:
        return tuple(
            (q8_c, sf[s : s + q8_c.shape[0]])
            for s, q8_c in zip(range(0, rows, chunk), q8_chunks)
        )
    return tuple(
        (q8_c, repack_mn_major_scales(sf[s : s + q8_c.shape[0]]))
        for s, q8_c in zip(range(0, rows, chunk), q8_chunks)
    )
