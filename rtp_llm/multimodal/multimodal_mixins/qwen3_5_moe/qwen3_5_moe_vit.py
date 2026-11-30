import logging
import threading
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    from flashinfer.prefill import trtllm_fmha_v2_prefill

    from rtp_llm.models_py.modules.factory.attention.cuda_impl.trt import (
        _TRTLLM_FMHA_V2_MIN_SEQ_LEN,
        _get_trtllm_fmha_v2_workspace,
        _trtllm_fmha_v2_workspace_size_bytes,
    )
except Exception:
    trtllm_fmha_v2_prefill = None
    _TRTLLM_FMHA_V2_MIN_SEQ_LEN = 16
    _get_trtllm_fmha_v2_workspace = None
    _trtllm_fmha_v2_workspace_size_bytes = None

_VIT_CACHE_LOCK = threading.Lock()
_VIT_TRTLLM_WORKSPACE_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_RETIRED_VIT_WORKSPACES: list[torch.Tensor] = []
_VIT_TRTLLM_AMAX_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_VIT_TRTLLM_AMAX_CPU_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_VIT_TRTLLM_AMAX_GPU_EVENT_CACHE: dict[tuple[int, int], Any] = {}
_VIT_TRTLLM_AMAX_D2H_EVENT_CACHE: dict[tuple[int, int], Any] = {}
_VIT_TRTLLM_COPY_STREAM_CACHE: dict[tuple[int, int], Any] = {}
_VIT_DEVICE_CAP_CACHE: dict[int, tuple[int, int]] = {}
_VIT_FP8_LINEAR_SKIP_LAYERS = frozenset({0, 26})
_VIT_FP8_ATTN_SKIP_LAYERS = frozenset(range(6))


def _normalize_vit_device_index(device: Any) -> int:
    if device is not None and getattr(device, "index", None) is not None:
        return int(device.index)
    if torch.cuda.is_available():
        return int(torch.cuda.current_device())
    return 0


def _normalize_vit_device_and_stream(device: Any) -> tuple[int, int]:
    dev_idx = _normalize_vit_device_index(device)
    stream_id = 0
    if torch.cuda.is_available() and getattr(device, "type", "cuda") == "cuda":
        stream_id = int(torch.cuda.current_stream(dev_idx).cuda_stream)
    return dev_idx, stream_id


def _vit_fp8_enabled(enable_vit_fp8: Optional[bool] = None) -> bool:
    if enable_vit_fp8 is not None:
        return bool(enable_vit_fp8)
    return False


def _get_vit_device_capability(device: Any) -> tuple[int, int]:
    if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return (0, 0)
    dev_idx = _normalize_vit_device_index(device)
    with _VIT_CACHE_LOCK:
        cap = _VIT_DEVICE_CAP_CACHE.get(dev_idx)
        if cap is None:
            cap = torch.cuda.get_device_capability(device)
            _VIT_DEVICE_CAP_CACHE[dev_idx] = cap
    return cap


def _resolve_vit_attn_backend(
    attn_mod: Any,
    *,
    device: Optional[torch.device] = None,
) -> str:
    enable_vit_fp8 = getattr(getattr(attn_mod, "config", None), "enable_vit_fp8", None)
    cap = _get_vit_device_capability(device) if device is not None else (0, 0)
    if (
        _vit_fp8_enabled(enable_vit_fp8)
        and device is not None
        and cap == (9, 0)
        and getattr(attn_mod, "_layer_idx", 0) not in _VIT_FP8_ATTN_SKIP_LAYERS
    ):
        return "trtllm_fp8"
    head_dim = int(getattr(attn_mod, "head_dim", 0) or 0)
    # NOTE: FlashInfer trtllm_fmha_v2_prefill only supports head_dim <= 80 BF16
    # on SM90 and head_dim == 64 on SM120.
    if (
        trtllm_fmha_v2_prefill is not None
        and device is not None
        and not getattr(attn_mod, "_trtllm_bf16_failed", False)
        and head_dim > 0
        and head_dim % 2 == 0
        and (
            (cap == (9, 0) and 32 <= head_dim <= 80)
            or (cap[0] == 12 and head_dim == 64)
        )
    ):
        return "trtllm_bf16"
    return "sdpa"


try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None


def _get_vit_trtllm_workspace(
    device: torch.device, batch_size: int, max_q_len: int, num_heads: int
) -> Optional[torch.Tensor]:
    if (
        _get_trtllm_fmha_v2_workspace is None
        or _trtllm_fmha_v2_workspace_size_bytes is None
    ):
        return None
    key = _normalize_vit_device_and_stream(device)
    dev_idx, _ = key
    req_bytes = _trtllm_fmha_v2_workspace_size_bytes(batch_size, max_q_len, num_heads)
    capturing = bool(
        hasattr(torch.cuda, "is_current_stream_capturing")
        and torch.cuda.is_current_stream_capturing()
    )
    with _VIT_CACHE_LOCK:
        buf = _VIT_TRTLLM_WORKSPACE_CACHE.get(key)
        if buf is not None and buf.numel() * buf.element_size() >= req_bytes:
            return buf
        if capturing:
            for (cached_dev, _), candidate in _VIT_TRTLLM_WORKSPACE_CACHE.items():
                if (
                    cached_dev == dev_idx
                    and candidate.numel() * candidate.element_size() >= req_bytes
                ):
                    _VIT_TRTLLM_WORKSPACE_CACHE[key] = candidate
                    return candidate
            raise RuntimeError(
                f"[ViT] trtllm workspace ({req_bytes} B) requested during CUDA graph capture without warmup"
            )
        old_buf = buf
        with torch.inference_mode(False):
            buf = _get_trtllm_fmha_v2_workspace(device, req_bytes)
        if old_buf is not None:
            _RETIRED_VIT_WORKSPACES.append(old_buf)
        _VIT_TRTLLM_WORKSPACE_CACHE[key] = buf
        return buf


def _get_vit_amax_buffer(
    device: torch.device, *, zero_init: bool = True
) -> torch.Tensor:
    key = _normalize_vit_device_and_stream(device)
    dev_idx, _ = key
    capturing = bool(
        hasattr(torch.cuda, "is_current_stream_capturing")
        and torch.cuda.is_current_stream_capturing()
    )
    with _VIT_CACHE_LOCK:
        buf = _VIT_TRTLLM_AMAX_CACHE.get(key)
        if buf is None:
            if capturing:
                if not zero_init:
                    for (cached_dev, _), candidate in _VIT_TRTLLM_AMAX_CACHE.items():
                        if cached_dev == dev_idx:
                            _VIT_TRTLLM_AMAX_CACHE[key] = candidate
                            return candidate
                raise RuntimeError(
                    "[ViT] amax buffer requested during CUDA graph capture without warmup"
                )
            with torch.inference_mode(False):
                buf = torch.zeros(3, dtype=torch.float32, device=device)
            _VIT_TRTLLM_AMAX_CACHE[key] = buf
        elif zero_init:
            with torch.inference_mode(False):
                buf.zero_()
        return buf


def _get_vit_amax_async_state(
    device: torch.device,
) -> tuple[torch.Tensor, Any, Any, Any]:
    key = _normalize_vit_device_and_stream(device)
    with _VIT_CACHE_LOCK:
        cpu_buf = _VIT_TRTLLM_AMAX_CPU_CACHE.get(key)
        if cpu_buf is None:
            with torch.inference_mode(False):
                cpu_buf = torch.empty(3, dtype=torch.float32, pin_memory=True)
            _VIT_TRTLLM_AMAX_CPU_CACHE[key] = cpu_buf
        gpu_ev = _VIT_TRTLLM_AMAX_GPU_EVENT_CACHE.get(key)
        if gpu_ev is None:
            gpu_ev = torch.cuda.Event()
            _VIT_TRTLLM_AMAX_GPU_EVENT_CACHE[key] = gpu_ev
        d2h_ev = _VIT_TRTLLM_AMAX_D2H_EVENT_CACHE.get(key)
        if d2h_ev is None:
            d2h_ev = torch.cuda.Event()
            _VIT_TRTLLM_AMAX_D2H_EVENT_CACHE[key] = d2h_ev
        copy_stream = _VIT_TRTLLM_COPY_STREAM_CACHE.get(key)
        if copy_stream is None:
            copy_stream = torch.cuda.Stream(device=device)
            _VIT_TRTLLM_COPY_STREAM_CACHE[key] = copy_stream
        return cpu_buf, gpu_ev, d2h_ev, copy_stream


if triton is not None and tl is not None:

    @triton.jit
    def _vit_qkv_rope_pad_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        total_sh,
        stride_qs,
        stride_qk,
        stride_qh,
        stride_cs,
        stride_os,
        stride_ok,
        stride_oh,
        NUM_HEADS: tl.constexpr,
        HALF_DIM: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_DIM_PAD: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_ctas = tl.num_programs(0)
        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_DIM
        offs1 = HALF_DIM + offs
        pad_count = HEAD_DIM_PAD - HEAD_DIM
        pad_mask = offs < pad_count

        for idx in range(pid, total_sh, num_ctas):
            s = idx // NUM_HEADS
            h = idx % NUM_HEADS
            cs_off = s * stride_cs
            c0 = tl.load(cos_ptr + cs_off + offs, mask=mask, other=0.0).to(tl.float32)
            c1 = tl.load(cos_ptr + cs_off + offs1, mask=mask, other=0.0).to(tl.float32)
            s0 = tl.load(sin_ptr + cs_off + offs, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + cs_off + offs1, mask=mask, other=0.0).to(tl.float32)

            in_base = s * stride_qs + h * stride_qh
            out_base = s * stride_os + h * stride_oh

            q0_raw = tl.load(qkv_ptr + in_base + offs, mask=mask, other=0.0)
            q1_raw = tl.load(qkv_ptr + in_base + offs1, mask=mask, other=0.0)
            q0 = q0_raw.to(tl.float32)
            q1 = q1_raw.to(tl.float32)
            out_dtype = q0_raw.dtype
            tl.store(
                out_ptr + out_base + offs, (q0 * c0 - q1 * s0).to(out_dtype), mask=mask
            )
            tl.store(
                out_ptr + out_base + offs1, (q1 * c1 + q0 * s1).to(out_dtype), mask=mask
            )

            k_in = in_base + stride_qk
            k_out = out_base + stride_ok
            k0 = tl.load(qkv_ptr + k_in + offs, mask=mask, other=0.0).to(tl.float32)
            k1 = tl.load(qkv_ptr + k_in + offs1, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                out_ptr + k_out + offs, (k0 * c0 - k1 * s0).to(out_dtype), mask=mask
            )
            tl.store(
                out_ptr + k_out + offs1, (k1 * c1 + k0 * s1).to(out_dtype), mask=mask
            )

            v_in = in_base + 2 * stride_qk
            v_out = out_base + 2 * stride_ok
            v0 = tl.load(qkv_ptr + v_in + offs, mask=mask, other=0.0)
            v1 = tl.load(qkv_ptr + v_in + offs1, mask=mask, other=0.0)
            tl.store(out_ptr + v_out + offs, v0, mask=mask)
            tl.store(out_ptr + v_out + offs1, v1, mask=mask)

            if pad_count > 0:
                zero_pad = tl.zeros([BLOCK_HALF], dtype=tl.float32).to(out_dtype)
                tl.store(out_ptr + out_base + HEAD_DIM + offs, zero_pad, mask=pad_mask)
                tl.store(out_ptr + k_out + HEAD_DIM + offs, zero_pad, mask=pad_mask)
                tl.store(out_ptr + v_out + HEAD_DIM + offs, zero_pad, mask=pad_mask)

    @triton.jit
    def _vit_qkv_rope_amax_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        amax_ptr,
        total_sh,
        stride_qs,
        stride_qk,
        stride_qh,
        stride_cs,
        NUM_HEADS: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_ctas = tl.num_programs(0)
        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_DIM
        offs1 = HALF_DIM + offs

        vec_q = tl.zeros([BLOCK_HALF], dtype=tl.float32)
        vec_k = tl.zeros([BLOCK_HALF], dtype=tl.float32)
        vec_v = tl.zeros([BLOCK_HALF], dtype=tl.float32)

        for idx in range(pid, total_sh, num_ctas):
            s = idx // NUM_HEADS
            h = idx % NUM_HEADS
            cs_off = s * stride_cs
            c0 = tl.load(cos_ptr + cs_off + offs, mask=mask, other=0.0).to(tl.float32)
            c1 = tl.load(cos_ptr + cs_off + offs1, mask=mask, other=0.0).to(tl.float32)
            s0 = tl.load(sin_ptr + cs_off + offs, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + cs_off + offs1, mask=mask, other=0.0).to(tl.float32)

            in_base = s * stride_qs + h * stride_qh
            q0 = tl.load(qkv_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
            q1 = tl.load(qkv_ptr + in_base + offs1, mask=mask, other=0.0).to(tl.float32)
            vec_q = tl.maximum(
                vec_q,
                tl.maximum(tl.abs(q0 * c0 - q1 * s0), tl.abs(q1 * c1 + q0 * s1)),
            )

            k_in = in_base + stride_qk
            k0 = tl.load(qkv_ptr + k_in + offs, mask=mask, other=0.0).to(tl.float32)
            k1 = tl.load(qkv_ptr + k_in + offs1, mask=mask, other=0.0).to(tl.float32)
            vec_k = tl.maximum(
                vec_k,
                tl.maximum(tl.abs(k0 * c0 - k1 * s0), tl.abs(k1 * c1 + k0 * s1)),
            )

            v_in = in_base + 2 * stride_qk
            v0 = tl.load(qkv_ptr + v_in + offs, mask=mask, other=0.0).to(tl.float32)
            v1 = tl.load(qkv_ptr + v_in + offs1, mask=mask, other=0.0).to(tl.float32)
            vec_v = tl.maximum(vec_v, tl.maximum(tl.abs(v0), tl.abs(v1)))

        tl.atomic_max(amax_ptr + 0, tl.max(vec_q, axis=0))
        tl.atomic_max(amax_ptr + 1, tl.max(vec_k, axis=0))
        tl.atomic_max(amax_ptr + 2, tl.max(vec_v, axis=0))

    @triton.jit
    def _vit_qkv_rope_pad_quant_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        amax_ptr,
        out_ptr,
        total_sh,
        stride_qs,
        stride_qk,
        stride_qh,
        stride_cs,
        stride_os,
        stride_ok,
        stride_oh,
        NUM_HEADS: tl.constexpr,
        HALF_DIM: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_DIM_PAD: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_ctas = tl.num_programs(0)
        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_DIM
        offs1 = HALF_DIM + offs
        pad_count = HEAD_DIM_PAD - HEAD_DIM
        pad_mask = offs < pad_count

        inv_sq = 1.0 / tl.maximum(tl.load(amax_ptr + 0) / 448.0, 1e-6)
        inv_sk = 1.0 / tl.maximum(tl.load(amax_ptr + 1) / 448.0, 1e-6)
        inv_sv = 1.0 / tl.maximum(tl.load(amax_ptr + 2) / 448.0, 1e-6)
        zero_fp8 = tl.zeros([BLOCK_HALF], dtype=tl.float32).to(tl.float8e4nv)

        for idx in range(pid, total_sh, num_ctas):
            s = idx // NUM_HEADS
            h = idx % NUM_HEADS
            cs_off = s * stride_cs
            c0 = tl.load(cos_ptr + cs_off + offs, mask=mask, other=0.0).to(tl.float32)
            c1 = tl.load(cos_ptr + cs_off + offs1, mask=mask, other=0.0).to(tl.float32)
            s0 = tl.load(sin_ptr + cs_off + offs, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + cs_off + offs1, mask=mask, other=0.0).to(tl.float32)

            in_base = s * stride_qs + h * stride_qh
            out_base = s * stride_os + h * stride_oh

            q0 = tl.load(qkv_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
            q1 = tl.load(qkv_ptr + in_base + offs1, mask=mask, other=0.0).to(tl.float32)
            rq0 = tl.minimum(
                tl.maximum((q0 * c0 - q1 * s0) * inv_sq, -448.0), 448.0
            ).to(tl.float8e4nv)
            rq1 = tl.minimum(
                tl.maximum((q1 * c1 + q0 * s1) * inv_sq, -448.0), 448.0
            ).to(tl.float8e4nv)
            tl.store(out_ptr + out_base + offs, rq0, mask=mask)
            tl.store(out_ptr + out_base + offs1, rq1, mask=mask)

            k_in = in_base + stride_qk
            k_out = out_base + stride_ok
            k0 = tl.load(qkv_ptr + k_in + offs, mask=mask, other=0.0).to(tl.float32)
            k1 = tl.load(qkv_ptr + k_in + offs1, mask=mask, other=0.0).to(tl.float32)
            rk0 = tl.minimum(
                tl.maximum((k0 * c0 - k1 * s0) * inv_sk, -448.0), 448.0
            ).to(tl.float8e4nv)
            rk1 = tl.minimum(
                tl.maximum((k1 * c1 + k0 * s1) * inv_sk, -448.0), 448.0
            ).to(tl.float8e4nv)
            tl.store(out_ptr + k_out + offs, rk0, mask=mask)
            tl.store(out_ptr + k_out + offs1, rk1, mask=mask)

            v_in = in_base + 2 * stride_qk
            v_out = out_base + 2 * stride_ok
            v0 = tl.load(qkv_ptr + v_in + offs, mask=mask, other=0.0).to(tl.float32)
            v1 = tl.load(qkv_ptr + v_in + offs1, mask=mask, other=0.0).to(tl.float32)
            rv0 = tl.minimum(tl.maximum(v0 * inv_sv, -448.0), 448.0).to(tl.float8e4nv)
            rv1 = tl.minimum(tl.maximum(v1 * inv_sv, -448.0), 448.0).to(tl.float8e4nv)
            tl.store(out_ptr + v_out + offs, rv0, mask=mask)
            tl.store(out_ptr + v_out + offs1, rv1, mask=mask)

            if pad_count > 0:
                tl.store(out_ptr + out_base + HEAD_DIM + offs, zero_fp8, mask=pad_mask)
                tl.store(out_ptr + k_out + HEAD_DIM + offs, zero_fp8, mask=pad_mask)
                tl.store(out_ptr + v_out + HEAD_DIM + offs, zero_fp8, mask=pad_mask)

    @triton.jit
    def _vit_per_token_quant_fp8_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        M,
        stride_xm,
        stride_qm,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_q = q_ptr + pid * stride_qm
        if pid >= M:
            tl.store(s_ptr + pid, 1.0)
            zeros = tl.zeros([BLOCK_K], dtype=tl.float32).to(tl.float8e4nv)
            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                tl.store(row_q + offs, zeros, mask=offs < K)
            return

        row_x = x_ptr + pid * stride_xm
        vec_max = tl.zeros([BLOCK_K], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            vals = tl.load(row_x + offs, mask=offs < K, other=0.0).to(tl.float32)
            vec_max = tl.maximum(vec_max, tl.abs(vals))
        scale = tl.maximum(tl.max(vec_max, axis=0) / 448.0, 1e-6)
        inv_scale = 1.0 / scale
        tl.store(s_ptr + pid, scale)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            vals = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
            q = tl.minimum(tl.maximum(vals * inv_scale, -448.0), 448.0).to(
                tl.float8e4nv
            )
            tl.store(row_q + offs, q, mask=mask)

    @triton.jit
    def _vit_qkv_rope_amax_turbo_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        amax_ptr,
        S,
        stride_qs,
        stride_qk,
        stride_qh,
        stride_cs,
        NUM_HEADS: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_ctas = tl.num_programs(0)
        h_offs = tl.arange(0, BLOCK_H)[:, None]
        d_offs = tl.arange(0, BLOCK_HALF)[None, :]
        h_mask = h_offs < NUM_HEADS
        d_mask = h_mask & (d_offs < HALF_DIM)
        c_offs = tl.arange(0, BLOCK_HALF)
        c_mask = c_offs < HALF_DIM

        vec_q = tl.zeros([BLOCK_H, BLOCK_HALF], dtype=tl.float32)
        vec_k = tl.zeros([BLOCK_H, BLOCK_HALF], dtype=tl.float32)
        vec_v = tl.zeros([BLOCK_H, BLOCK_HALF], dtype=tl.float32)

        for s in range(pid, S, num_ctas):
            cs_base = cos_ptr + s * stride_cs
            ss_base = sin_ptr + s * stride_cs
            c0 = tl.load(cs_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)[
                None, :
            ]
            c1 = tl.load(cs_base + HALF_DIM + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )[None, :]
            s0 = tl.load(ss_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)[
                None, :
            ]
            s1 = tl.load(ss_base + HALF_DIM + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )[None, :]

            base = qkv_ptr + s * stride_qs + h_offs * stride_qh
            q0 = tl.load(base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q1 = tl.load(base + HALF_DIM + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            vec_q = tl.maximum(
                vec_q,
                tl.maximum(tl.abs(q0 * c0 - q1 * s0), tl.abs(q1 * c1 + q0 * s1)),
            )

            k0 = tl.load(base + stride_qk + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            k1 = tl.load(
                base + stride_qk + HALF_DIM + d_offs, mask=d_mask, other=0.0
            ).to(tl.float32)
            vec_k = tl.maximum(
                vec_k,
                tl.maximum(tl.abs(k0 * c0 - k1 * s0), tl.abs(k1 * c1 + k0 * s1)),
            )

            v0 = tl.load(base + 2 * stride_qk + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            v1 = tl.load(
                base + 2 * stride_qk + HALF_DIM + d_offs, mask=d_mask, other=0.0
            ).to(tl.float32)
            vec_v = tl.maximum(vec_v, tl.maximum(tl.abs(v0), tl.abs(v1)))

        tl.atomic_max(amax_ptr + 0, tl.max(vec_q))
        tl.atomic_max(amax_ptr + 1, tl.max(vec_k))
        tl.atomic_max(amax_ptr + 2, tl.max(vec_v))

    @triton.jit
    def _vit_qkv_rope_pad_turbo_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        amax_ptr,
        out_ptr,
        S,
        stride_qs,
        stride_qk,
        stride_qh,
        stride_cs,
        stride_os,
        stride_ok,
        stride_oh,
        NUM_HEADS: tl.constexpr,
        HALF_DIM: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_DIM_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_PAD: tl.constexpr,
        QUANT_FP8: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_ctas = tl.num_programs(0)
        h_offs = tl.arange(0, BLOCK_H)[:, None]
        d_offs = tl.arange(0, BLOCK_HALF)[None, :]
        h_mask = h_offs < NUM_HEADS
        d_mask = h_mask & (d_offs < HALF_DIM)
        c_offs = tl.arange(0, BLOCK_HALF)
        c_mask = c_offs < HALF_DIM
        pad_count: tl.constexpr = HEAD_DIM_PAD - HEAD_DIM
        p_offs = tl.arange(0, BLOCK_PAD)[None, :]
        p_mask = h_mask & (p_offs < pad_count)

        if QUANT_FP8:
            inv_sq = 1.0 / tl.maximum(tl.load(amax_ptr + 0) / 448.0, 1e-6)
            inv_sk = 1.0 / tl.maximum(tl.load(amax_ptr + 1) / 448.0, 1e-6)
            inv_sv = 1.0 / tl.maximum(tl.load(amax_ptr + 2) / 448.0, 1e-6)
            zp_fp8 = tl.zeros([BLOCK_H, BLOCK_PAD], dtype=tl.float8e4nv)
        else:
            inv_sq = 1.0
            inv_sk = 1.0
            inv_sv = 1.0
            zp_fp8 = tl.zeros([BLOCK_H, BLOCK_PAD], dtype=tl.float32)

        for s in range(pid, S, num_ctas):
            cs_base = cos_ptr + s * stride_cs
            ss_base = sin_ptr + s * stride_cs
            c0 = tl.load(cs_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)[
                None, :
            ]
            c1 = tl.load(cs_base + HALF_DIM + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )[None, :]
            s0 = tl.load(ss_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)[
                None, :
            ]
            s1 = tl.load(ss_base + HALF_DIM + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )[None, :]

            in_base = qkv_ptr + s * stride_qs + h_offs * stride_qh
            out_base = out_ptr + s * stride_os + h_offs * stride_oh

            q0_r = tl.load(in_base + d_offs, mask=d_mask, other=0.0)
            q1_r = tl.load(in_base + HALF_DIM + d_offs, mask=d_mask, other=0.0)
            q0 = q0_r.to(tl.float32)
            q1 = q1_r.to(tl.float32)
            k0 = tl.load(in_base + stride_qk + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            k1 = tl.load(
                in_base + stride_qk + HALF_DIM + d_offs, mask=d_mask, other=0.0
            ).to(tl.float32)
            v0 = tl.load(in_base + 2 * stride_qk + d_offs, mask=d_mask, other=0.0)
            v1 = tl.load(
                in_base + 2 * stride_qk + HALF_DIM + d_offs, mask=d_mask, other=0.0
            )

            rq0 = q0 * c0 - q1 * s0
            rq1 = q1 * c1 + q0 * s1
            rk0 = k0 * c0 - k1 * s0
            rk1 = k1 * c1 + k0 * s1

            if QUANT_FP8:
                tl.store(
                    out_base + d_offs,
                    tl.minimum(tl.maximum(rq0 * inv_sq, -448.0), 448.0).to(
                        tl.float8e4nv
                    ),
                    mask=d_mask,
                )
                tl.store(
                    out_base + HALF_DIM + d_offs,
                    tl.minimum(tl.maximum(rq1 * inv_sq, -448.0), 448.0).to(
                        tl.float8e4nv
                    ),
                    mask=d_mask,
                )
                tl.store(
                    out_base + stride_ok + d_offs,
                    tl.minimum(tl.maximum(rk0 * inv_sk, -448.0), 448.0).to(
                        tl.float8e4nv
                    ),
                    mask=d_mask,
                )
                tl.store(
                    out_base + stride_ok + HALF_DIM + d_offs,
                    tl.minimum(tl.maximum(rk1 * inv_sk, -448.0), 448.0).to(
                        tl.float8e4nv
                    ),
                    mask=d_mask,
                )
                tl.store(
                    out_base + 2 * stride_ok + d_offs,
                    tl.minimum(
                        tl.maximum(v0.to(tl.float32) * inv_sv, -448.0), 448.0
                    ).to(tl.float8e4nv),
                    mask=d_mask,
                )
                tl.store(
                    out_base + 2 * stride_ok + HALF_DIM + d_offs,
                    tl.minimum(
                        tl.maximum(v1.to(tl.float32) * inv_sv, -448.0), 448.0
                    ).to(tl.float8e4nv),
                    mask=d_mask,
                )
                if pad_count > 0:
                    tl.store(out_base + HEAD_DIM + p_offs, zp_fp8, mask=p_mask)
                    tl.store(
                        out_base + stride_ok + HEAD_DIM + p_offs, zp_fp8, mask=p_mask
                    )
                    tl.store(
                        out_base + 2 * stride_ok + HEAD_DIM + p_offs,
                        zp_fp8,
                        mask=p_mask,
                    )
            else:
                dt = q0_r.dtype
                tl.store(out_base + d_offs, rq0.to(dt), mask=d_mask)
                tl.store(out_base + HALF_DIM + d_offs, rq1.to(dt), mask=d_mask)
                tl.store(out_base + stride_ok + d_offs, rk0.to(dt), mask=d_mask)
                tl.store(
                    out_base + stride_ok + HALF_DIM + d_offs, rk1.to(dt), mask=d_mask
                )
                tl.store(out_base + 2 * stride_ok + d_offs, v0, mask=d_mask)
                tl.store(out_base + 2 * stride_ok + HALF_DIM + d_offs, v1, mask=d_mask)
                if pad_count > 0:
                    zp_dt = zp_fp8.to(dt)
                    tl.store(out_base + HEAD_DIM + p_offs, zp_dt, mask=p_mask)
                    tl.store(
                        out_base + stride_ok + HEAD_DIM + p_offs, zp_dt, mask=p_mask
                    )
                    tl.store(
                        out_base + 2 * stride_ok + HEAD_DIM + p_offs, zp_dt, mask=p_mask
                    )

    @triton.jit
    def _vit_qkv_rope_nhd_split_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        S,
        stride_qs,
        stride_qk,
        stride_qh,
        stride_cs,
        stride_os,
        stride_oh,
        NUM_HEADS: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_ctas = tl.num_programs(0)
        h_offs = tl.arange(0, BLOCK_H)[:, None]
        d_offs = tl.arange(0, BLOCK_HALF)[None, :]
        h_mask = h_offs < NUM_HEADS
        d_mask = h_mask & (d_offs < HALF_DIM)
        c_offs = tl.arange(0, BLOCK_HALF)
        c_mask = c_offs < HALF_DIM

        for s in range(pid, S, num_ctas):
            cs_base = cos_ptr + s * stride_cs
            ss_base = sin_ptr + s * stride_cs
            c0 = tl.load(cs_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)[
                None, :
            ]
            c1 = tl.load(cs_base + HALF_DIM + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )[None, :]
            s0 = tl.load(ss_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)[
                None, :
            ]
            s1 = tl.load(ss_base + HALF_DIM + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )[None, :]

            in_base = qkv_ptr + s * stride_qs + h_offs * stride_qh
            q0_r = tl.load(in_base + d_offs, mask=d_mask, other=0.0)
            q1_r = tl.load(in_base + HALF_DIM + d_offs, mask=d_mask, other=0.0)
            dt = q0_r.dtype
            q0 = q0_r.to(tl.float32)
            q1 = q1_r.to(tl.float32)
            k0 = tl.load(in_base + stride_qk + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            k1 = tl.load(
                in_base + stride_qk + HALF_DIM + d_offs, mask=d_mask, other=0.0
            ).to(tl.float32)
            v0 = tl.load(in_base + 2 * stride_qk + d_offs, mask=d_mask, other=0.0)
            v1 = tl.load(
                in_base + 2 * stride_qk + HALF_DIM + d_offs, mask=d_mask, other=0.0
            )

            out_base = s * stride_os + h_offs * stride_oh
            tl.store(
                q_out_ptr + out_base + d_offs, (q0 * c0 - q1 * s0).to(dt), mask=d_mask
            )
            tl.store(
                q_out_ptr + out_base + HALF_DIM + d_offs,
                (q1 * c1 + q0 * s1).to(dt),
                mask=d_mask,
            )
            tl.store(
                k_out_ptr + out_base + d_offs, (k0 * c0 - k1 * s0).to(dt), mask=d_mask
            )
            tl.store(
                k_out_ptr + out_base + HALF_DIM + d_offs,
                (k1 * c1 + k0 * s1).to(dt),
                mask=d_mask,
            )
            tl.store(v_out_ptr + out_base + d_offs, v0, mask=d_mask)
            tl.store(v_out_ptr + out_base + HALF_DIM + d_offs, v1, mask=d_mask)

    @triton.jit
    def _vit_layernorm_quant_fp8_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        q_ptr,
        s_ptr,
        M,
        stride_xm,
        stride_qm,
        eps,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_q = q_ptr + pid * stride_qm
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        if pid >= M:
            tl.store(s_ptr + pid, 1.0)
            tl.store(row_q + offs, tl.zeros([BLOCK_K], dtype=tl.float8e4nv), mask=mask)
            return
        x = tl.load(x_ptr + pid * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / K
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / K
        rstd = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = diff * rstd * w
        if HAS_BIAS:
            b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y + b
        scale = tl.maximum(tl.max(tl.abs(y), axis=0) / 448.0, 1e-6)
        tl.store(s_ptr + pid, scale)
        q = tl.minimum(tl.maximum(y / scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(row_q + offs, q, mask=mask)

    @triton.jit
    def _vit_res_layernorm_quant_fp8_kernel(
        res_ptr,
        delta_ptr,
        out_res_ptr,
        w_ptr,
        b_ptr,
        q_ptr,
        s_ptr,
        M,
        stride_rm,
        stride_dm,
        stride_orm,
        stride_qm,
        eps,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_q = q_ptr + pid * stride_qm
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        if pid >= M:
            tl.store(s_ptr + pid, 1.0)
            tl.store(row_q + offs, tl.zeros([BLOCK_K], dtype=tl.float8e4nv), mask=mask)
            return
        r = tl.load(res_ptr + pid * stride_rm + offs, mask=mask, other=0.0)
        d = tl.load(delta_ptr + pid * stride_dm + offs, mask=mask, other=0.0)
        upd = (r.to(tl.float32) + d.to(tl.float32)).to(r.dtype)
        tl.store(out_res_ptr + pid * stride_orm + offs, upd, mask=mask)
        x = upd.to(tl.float32)
        mean = tl.sum(x, axis=0) / K
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / K
        rstd = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = diff * rstd * w
        if HAS_BIAS:
            b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y + b
        scale = tl.maximum(tl.max(tl.abs(y), axis=0) / 448.0, 1e-6)
        tl.store(s_ptr + pid, scale)
        q = tl.minimum(tl.maximum(y / scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(row_q + offs, q, mask=mask)

    @triton.jit
    def _vit_res_layernorm_bf16_kernel(
        res_ptr,
        delta_ptr,
        out_res_ptr,
        w_ptr,
        b_ptr,
        out_ln_ptr,
        stride_rm,
        stride_dm,
        stride_orm,
        stride_olm,
        eps,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        r = tl.load(res_ptr + pid * stride_rm + offs, mask=mask, other=0.0)
        d = tl.load(delta_ptr + pid * stride_dm + offs, mask=mask, other=0.0)
        upd = (r.to(tl.float32) + d.to(tl.float32)).to(r.dtype)
        tl.store(out_res_ptr + pid * stride_orm + offs, upd, mask=mask)
        x = upd.to(tl.float32)
        mean = tl.sum(x, axis=0) / K
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / K
        rstd = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = diff * rstd * w
        if HAS_BIAS:
            b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y + b
        tl.store(out_ln_ptr + pid * stride_olm + offs, y.to(r.dtype), mask=mask)

    @triton.jit
    def _vit_gelu_quant_1pass_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        M,
        stride_xm,
        stride_qm,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_q = q_ptr + pid * stride_qm
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        if pid >= M:
            tl.store(s_ptr + pid, 1.0)
            tl.store(row_q + offs, tl.zeros([BLOCK_K], dtype=tl.float8e4nv), mask=mask)
            return
        SQRT_2_OVER_PI: tl.constexpr = 0.7978845608028654
        COEFF: tl.constexpr = 0.044715
        x = tl.load(x_ptr + pid * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        u = SQRT_2_OVER_PI * (x + COEFF * x * x * x)
        e = tl.exp(-2.0 * tl.abs(u))
        t = tl.where(u >= 0.0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
        g = 0.5 * x * (1.0 + t)
        scale = tl.maximum(tl.max(tl.abs(g), axis=0) / 448.0, 1e-6)
        tl.store(s_ptr + pid, scale)
        q = tl.minimum(tl.maximum(g / scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(row_q + offs, q, mask=mask)

    @triton.jit
    def _vit_gelu_quant_4304_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        M,
        stride_xm,
        stride_qm,
        K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_q = q_ptr + pid * stride_qm
        o0 = tl.arange(0, 2048)
        o1 = 2048 + tl.arange(0, 2048)
        o2 = 4096 + tl.arange(0, 256)
        m2 = o2 < K
        if pid >= M:
            tl.store(s_ptr + pid, 1.0)
            z2048 = tl.zeros([2048], dtype=tl.float8e4nv)
            z256 = tl.zeros([256], dtype=tl.float8e4nv)
            tl.store(row_q + o0, z2048)
            tl.store(row_q + o1, z2048)
            tl.store(row_q + o2, z256, mask=m2)
            return
        SQRT_2_OVER_PI: tl.constexpr = 0.7978845608028654
        COEFF: tl.constexpr = 0.044715
        row_x = x_ptr + pid * stride_xm

        x0 = tl.load(row_x + o0).to(tl.float32)
        u0 = SQRT_2_OVER_PI * (x0 + COEFF * x0 * x0 * x0)
        e0 = tl.exp(-2.0 * tl.abs(u0))
        t0 = tl.where(u0 >= 0.0, (1.0 - e0) / (1.0 + e0), -(1.0 - e0) / (1.0 + e0))
        g0 = 0.5 * x0 * (1.0 + t0)

        x1 = tl.load(row_x + o1).to(tl.float32)
        u1 = SQRT_2_OVER_PI * (x1 + COEFF * x1 * x1 * x1)
        e1 = tl.exp(-2.0 * tl.abs(u1))
        t1 = tl.where(u1 >= 0.0, (1.0 - e1) / (1.0 + e1), -(1.0 - e1) / (1.0 + e1))
        g1 = 0.5 * x1 * (1.0 + t1)

        x2 = tl.load(row_x + o2, mask=m2, other=0.0).to(tl.float32)
        u2 = SQRT_2_OVER_PI * (x2 + COEFF * x2 * x2 * x2)
        e2 = tl.exp(-2.0 * tl.abs(u2))
        t2 = tl.where(u2 >= 0.0, (1.0 - e2) / (1.0 + e2), -(1.0 - e2) / (1.0 + e2))
        g2 = 0.5 * x2 * (1.0 + t2)

        mx = tl.maximum(tl.max(tl.abs(g0), axis=0), tl.max(tl.abs(g1), axis=0))
        mx = tl.maximum(mx, tl.max(tl.abs(g2), axis=0))
        scale = tl.maximum(mx / 448.0, 1e-6)
        inv_scale = 1.0 / scale
        tl.store(s_ptr + pid, scale)
        tl.store(
            row_q + o0,
            tl.minimum(tl.maximum(g0 * inv_scale, -448.0), 448.0).to(tl.float8e4nv),
        )
        tl.store(
            row_q + o1,
            tl.minimum(tl.maximum(g1 * inv_scale, -448.0), 448.0).to(tl.float8e4nv),
        )
        tl.store(
            row_q + o2,
            tl.minimum(tl.maximum(g2 * inv_scale, -448.0), 448.0).to(tl.float8e4nv),
            mask=m2,
        )

    @triton.jit
    def _vit_gelu_quant_2pass_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        M,
        stride_xm,
        stride_qm,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_q = q_ptr + pid * stride_qm
        if pid >= M:
            tl.store(s_ptr + pid, 1.0)
            zeros = tl.zeros([BLOCK_K], dtype=tl.float8e4nv)
            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                tl.store(row_q + offs, zeros, mask=offs < K)
            return
        SQRT_2_OVER_PI: tl.constexpr = 0.7978845608028654
        COEFF: tl.constexpr = 0.044715
        row_x = x_ptr + pid * stride_xm
        vec_max = tl.zeros([BLOCK_K], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(row_x + offs, mask=offs < K, other=0.0).to(tl.float32)
            u = SQRT_2_OVER_PI * (x + COEFF * x * x * x)
            e = tl.exp(-2.0 * tl.abs(u))
            t = tl.where(u >= 0.0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
            g = 0.5 * x * (1.0 + t)
            vec_max = tl.maximum(vec_max, tl.abs(g))
        scale = tl.maximum(tl.max(vec_max, axis=0) / 448.0, 1e-6)
        inv_scale = 1.0 / scale
        tl.store(s_ptr + pid, scale)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            x = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
            u = SQRT_2_OVER_PI * (x + COEFF * x * x * x)
            e = tl.exp(-2.0 * tl.abs(u))
            t = tl.where(u >= 0.0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
            g = 0.5 * x * (1.0 + t)
            tl.store(
                row_q + offs,
                tl.minimum(tl.maximum(g * inv_scale, -448.0), 448.0).to(tl.float8e4nv),
                mask=mask,
            )

    @triton.jit
    def _vit_unpad_quant_fp8_kernel(
        attn_ptr,
        q_ptr,
        s_ptr,
        M,
        stride_as,
        stride_ah,
        stride_qm,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        h_offs = tl.arange(0, BLOCK_H)[:, None]
        d_offs = tl.arange(0, BLOCK_D)[None, :]
        mask = (h_offs < NUM_HEADS) & (d_offs < HEAD_DIM)
        out_offs = h_offs * HEAD_DIM + d_offs
        if pid >= M:
            tl.store(s_ptr + pid, 1.0)
            tl.store(
                q_ptr + pid * stride_qm + out_offs,
                tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float8e4nv),
                mask=mask,
            )
            return
        x = tl.load(
            attn_ptr + pid * stride_as + h_offs * stride_ah + d_offs,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x)) / 448.0, 1e-6)
        tl.store(s_ptr + pid, scale)
        q = tl.minimum(tl.maximum(x / scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + pid * stride_qm + out_offs, q, mask=mask)


def _triton_per_token_quant_fp8(
    x: torch.Tensor, m_pad: int
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = int(x.shape[0]), int(x.shape[1])
    x_fp8 = torch.empty((m_pad, k), dtype=torch.float8_e4m3fn, device=x.device)
    scale_a = torch.empty((m_pad, 1), dtype=torch.float32, device=x.device)
    _vit_per_token_quant_fp8_kernel[(m_pad,)](
        x,
        x_fp8,
        scale_a,
        m,
        x.stride(0),
        x_fp8.stride(0),
        K=k,
        BLOCK_K=1024,
        num_warps=4,
    )
    return x_fp8, scale_a


def fused_vit_layernorm_quant_fp8(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
    m_pad: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = int(x.shape[0]), int(x.shape[1])
    if m_pad is None:
        m_pad = ((m + 15) // 16) * 16
    if m == 0:
        return (
            torch.empty((0, k), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((0, 1), dtype=torch.float32, device=x.device),
        )
    if triton is not None and x.is_cuda and weight is not None and k <= 2048:
        x_in = x if x.stride(-1) == 1 else x.contiguous()
        w_in = weight if weight.is_contiguous() else weight.contiguous()
        has_bias = bias is not None
        b_in = (
            (bias if bias.is_contiguous() else bias.contiguous()) if has_bias else w_in
        )
        x_fp8 = torch.empty((m_pad, k), dtype=torch.float8_e4m3fn, device=x.device)
        scale_a = torch.empty((m_pad, 1), dtype=torch.float32, device=x.device)
        block_k = max(16, triton.next_power_of_2(k))
        _vit_layernorm_quant_fp8_kernel[(m_pad,)](
            x_in,
            w_in,
            b_in,
            x_fp8,
            scale_a,
            m,
            x_in.stride(0),
            x_fp8.stride(0),
            float(eps),
            K=k,
            BLOCK_K=block_k,
            HAS_BIAS=has_bias,
            num_warps=4,
        )
        return x_fp8, scale_a
    y = F.layer_norm(x, (k,), weight, bias, eps)
    return _triton_per_token_quant_fp8(y, m_pad)


def fused_vit_res_layernorm_quant_fp8(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
    m_pad: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = int(residual.shape[0]), int(residual.shape[1])
    if m_pad is None:
        m_pad = ((m + 15) // 16) * 16
    if m == 0:
        return (
            torch.empty_like(residual),
            torch.empty((0, k), dtype=torch.float8_e4m3fn, device=residual.device),
            torch.empty((0, 1), dtype=torch.float32, device=residual.device),
        )
    if (
        triton is not None
        and residual.is_cuda
        and delta.is_cuda
        and residual.dtype == delta.dtype
        and weight is not None
        and k <= 2048
    ):
        r_in = residual if residual.stride(-1) == 1 else residual.contiguous()
        d_in = delta if delta.stride(-1) == 1 else delta.contiguous()
        w_in = weight if weight.is_contiguous() else weight.contiguous()
        has_bias = bias is not None
        b_in = (
            (bias if bias.is_contiguous() else bias.contiguous()) if has_bias else w_in
        )
        out_res = torch.empty((m, k), dtype=r_in.dtype, device=r_in.device)
        x_fp8 = torch.empty((m_pad, k), dtype=torch.float8_e4m3fn, device=r_in.device)
        scale_a = torch.empty((m_pad, 1), dtype=torch.float32, device=r_in.device)
        block_k = max(16, triton.next_power_of_2(k))
        _vit_res_layernorm_quant_fp8_kernel[(m_pad,)](
            r_in,
            d_in,
            out_res,
            w_in,
            b_in,
            x_fp8,
            scale_a,
            m,
            r_in.stride(0),
            d_in.stride(0),
            out_res.stride(0),
            x_fp8.stride(0),
            float(eps),
            K=k,
            BLOCK_K=block_k,
            HAS_BIAS=has_bias,
            num_warps=4,
        )
        return out_res, x_fp8, scale_a
    out_res = residual + delta
    y = F.layer_norm(out_res, (k,), weight, bias, eps)
    x_fp8, scale_a = _triton_per_token_quant_fp8(y, m_pad)
    return out_res, x_fp8, scale_a


def fused_vit_res_layernorm_bf16(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = int(residual.shape[0]), int(residual.shape[1])
    if m == 0:
        return torch.empty_like(residual), torch.empty_like(residual)
    if (
        triton is not None
        and residual.is_cuda
        and delta.is_cuda
        and residual.dtype == delta.dtype
        and weight is not None
        and k <= 2048
    ):
        r_in = residual if residual.stride(-1) == 1 else residual.contiguous()
        d_in = delta if delta.stride(-1) == 1 else delta.contiguous()
        w_in = weight if weight.is_contiguous() else weight.contiguous()
        has_bias = bias is not None
        b_in = (
            (bias if bias.is_contiguous() else bias.contiguous()) if has_bias else w_in
        )
        out_res = torch.empty((m, k), dtype=r_in.dtype, device=r_in.device)
        out_ln = torch.empty((m, k), dtype=r_in.dtype, device=r_in.device)
        block_k = max(16, triton.next_power_of_2(k))
        _vit_res_layernorm_bf16_kernel[(m,)](
            r_in,
            d_in,
            out_res,
            w_in,
            b_in,
            out_ln,
            r_in.stride(0),
            d_in.stride(0),
            out_res.stride(0),
            out_ln.stride(0),
            float(eps),
            K=k,
            BLOCK_K=block_k,
            HAS_BIAS=has_bias,
            num_warps=4,
        )
        return out_res, out_ln
    out_res = residual + delta
    return out_res, F.layer_norm(out_res, (k,), weight, bias, eps)


def fused_vit_gelu_quant_fp8(
    x: torch.Tensor,
    m_pad: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = int(x.shape[0]), int(x.shape[1])
    if m_pad is None:
        m_pad = ((m + 15) // 16) * 16
    if m == 0:
        return (
            torch.empty((0, k), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((0, 1), dtype=torch.float32, device=x.device),
        )
    if triton is not None and x.is_cuda:
        x_in = x if x.stride(-1) == 1 else x.contiguous()
        x_fp8 = torch.empty((m_pad, k), dtype=torch.float8_e4m3fn, device=x.device)
        scale_a = torch.empty((m_pad, 1), dtype=torch.float32, device=x.device)
        if k <= 2048:
            block_k = max(16, triton.next_power_of_2(k))
            _vit_gelu_quant_1pass_kernel[(m_pad,)](
                x_in,
                x_fp8,
                scale_a,
                m,
                x_in.stride(0),
                x_fp8.stride(0),
                K=k,
                BLOCK_K=block_k,
                num_warps=4,
            )
        elif k == 4304:
            _vit_gelu_quant_4304_kernel[(m_pad,)](
                x_in,
                x_fp8,
                scale_a,
                m,
                x_in.stride(0),
                x_fp8.stride(0),
                K=k,
                num_warps=4,
            )
        else:
            _vit_gelu_quant_2pass_kernel[(m_pad,)](
                x_in,
                x_fp8,
                scale_a,
                m,
                x_in.stride(0),
                x_fp8.stride(0),
                K=k,
                BLOCK_K=2048,
                num_warps=4,
            )
        return x_fp8, scale_a
    y = F.gelu(x, approximate="tanh")
    return _triton_per_token_quant_fp8(y, m_pad)


def fused_vit_unpad_quant_fp8(
    attn_out: torch.Tensor,
    head_dim: int,
    m_pad: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, num_heads = int(attn_out.shape[0]), int(attn_out.shape[1])
    k = num_heads * head_dim
    if m_pad is None:
        m_pad = ((m + 15) // 16) * 16
    if m == 0:
        return (
            torch.empty((0, k), dtype=torch.float8_e4m3fn, device=attn_out.device),
            torch.empty((0, 1), dtype=torch.float32, device=attn_out.device),
        )
    if triton is not None and attn_out.is_cuda and attn_out.stride(-1) == 1:
        block_h = max(1, triton.next_power_of_2(num_heads))
        block_d = max(1, triton.next_power_of_2(head_dim))
        if block_h * block_d <= 2048:
            x_fp8 = torch.empty(
                (m_pad, k), dtype=torch.float8_e4m3fn, device=attn_out.device
            )
            scale_a = torch.empty(
                (m_pad, 1), dtype=torch.float32, device=attn_out.device
            )
            _vit_unpad_quant_fp8_kernel[(m_pad,)](
                attn_out,
                x_fp8,
                scale_a,
                m,
                attn_out.stride(0),
                attn_out.stride(1),
                x_fp8.stride(0),
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                BLOCK_H=block_h,
                BLOCK_D=block_d,
                num_warps=4,
            )
            return x_fp8, scale_a
    if attn_out.shape[-1] > head_dim:
        attn_out = attn_out[..., :head_dim]
    flat = attn_out.reshape(m, k).contiguous()
    return _triton_per_token_quant_fp8(flat, m_pad)


def _fused_vit_qkv_rope_nhd_split(
    qkv_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = int(qkv_raw.shape[0])
    qkv = qkv_raw.view(seq_len, 3, num_heads, head_dim)
    if qkv.stride(-1) != 1:
        qkv = qkv.contiguous()
    cos2 = cos.reshape(seq_len, head_dim)
    if cos2.dtype != qkv.dtype or cos2.stride(-1) != 1:
        cos2 = cos2.to(dtype=qkv.dtype).contiguous()
    sin2 = sin.reshape(seq_len, head_dim)
    if sin2.dtype != qkv.dtype or sin2.stride(-1) != 1:
        sin2 = sin2.to(dtype=qkv.dtype).contiguous()

    if (
        triton is not None
        and qkv.is_cuda
        and not qkv.requires_grad
        and seq_len > 0
        and head_dim % 2 == 0
    ):
        half_dim = head_dim // 2
        block_half = triton.next_power_of_2(half_dim)
        block_h = triton.next_power_of_2(num_heads)
        if block_h * block_half <= 2048:
            q_out = torch.empty(
                (seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device
            )
            k_out = torch.empty(
                (seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device
            )
            v_out = torch.empty(
                (seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device
            )
            ctas = min(seq_len, 1024)
            nw = 8 if block_h * block_half >= 512 else 4
            _vit_qkv_rope_nhd_split_kernel[(ctas,)](
                qkv,
                cos2,
                sin2,
                q_out,
                k_out,
                v_out,
                seq_len,
                qkv.stride(0),
                qkv.stride(1),
                qkv.stride(2),
                cos2.stride(0),
                q_out.stride(0),
                q_out.stride(1),
                NUM_HEADS=num_heads,
                HALF_DIM=half_dim,
                BLOCK_H=block_h,
                BLOCK_HALF=block_half,
                num_warps=nw,
            )
            return q_out, k_out, v_out

    q, k, v = qkv.permute(1, 0, 2, 3).unbind(0)
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
    return q.contiguous(), k.contiguous(), v.contiguous()


def _fused_vit_qkv_rope_pad_launch(
    qkv_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
    head_dim_pad: int,
    quantize_fp8: bool,
) -> tuple[torch.Tensor, Any]:
    """Launch Vision RoPE, head padding, and optional FP8 quant, deferring D2H read."""
    seq_len = qkv_raw.shape[0]
    qkv = qkv_raw.view(seq_len, 3, num_heads, head_dim)
    if qkv.stride(-1) != 1:
        qkv = qkv.contiguous()
    cos2 = cos.reshape(seq_len, head_dim)
    if cos2.dtype != qkv.dtype or cos2.stride(-1) != 1:
        cos2 = cos2.to(dtype=qkv.dtype).contiguous()
    sin2 = sin.reshape(seq_len, head_dim)
    if sin2.dtype != qkv.dtype or sin2.stride(-1) != 1:
        sin2 = sin2.to(dtype=qkv.dtype).contiguous()

    use_triton = (
        triton is not None
        and qkv.is_cuda
        and not qkv.requires_grad
        and seq_len > 0
        and head_dim % 2 == 0
    )
    if use_triton:
        half_dim = head_dim // 2
        block_half = triton.next_power_of_2(half_dim)
        block_h = triton.next_power_of_2(num_heads)
        pad_count = head_dim_pad - head_dim
        if block_h * block_half <= 2048:
            out_dtype = torch.float8_e4m3fn if quantize_fp8 else qkv.dtype
            out = torch.empty(
                (seq_len, 3, num_heads, head_dim_pad),
                dtype=out_dtype,
                device=qkv.device,
            )
            block_pad = (
                max(1, triton.next_power_of_2(pad_count)) if pad_count > 0 else 1
            )
            nw = 8 if block_h * block_half >= 512 else 4
            pq_ctas = min(seq_len, 1024)
            if quantize_fp8:
                amax_buf = _get_vit_amax_buffer(qkv.device)
                amax_ctas = min(seq_len, 312)
                _vit_qkv_rope_amax_turbo_kernel[(amax_ctas,)](
                    qkv,
                    cos2,
                    sin2,
                    amax_buf,
                    seq_len,
                    qkv.stride(0),
                    qkv.stride(1),
                    qkv.stride(2),
                    cos2.stride(0),
                    NUM_HEADS=num_heads,
                    HALF_DIM=half_dim,
                    BLOCK_H=block_h,
                    BLOCK_HALF=block_half,
                    num_warps=nw,
                )
                amax_cpu, gpu_ev, d2h_ev, copy_stream = _get_vit_amax_async_state(
                    qkv.device
                )
                curr_stream = torch.cuda.current_stream(qkv.device)
                gpu_ev.record(curr_stream)
                _vit_qkv_rope_pad_turbo_kernel[(pq_ctas,)](
                    qkv,
                    cos2,
                    sin2,
                    amax_buf,
                    out,
                    seq_len,
                    qkv.stride(0),
                    qkv.stride(1),
                    qkv.stride(2),
                    cos2.stride(0),
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    NUM_HEADS=num_heads,
                    HALF_DIM=half_dim,
                    HEAD_DIM=head_dim,
                    HEAD_DIM_PAD=head_dim_pad,
                    BLOCK_H=block_h,
                    BLOCK_HALF=block_half,
                    BLOCK_PAD=block_pad,
                    QUANT_FP8=True,
                    num_warps=nw,
                )
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(gpu_ev)
                    amax_cpu.copy_(amax_buf, non_blocking=True)
                    d2h_ev.record(copy_stream)

                def _read_async_scales() -> tuple[float, float, float]:
                    d2h_ev.synchronize()
                    s0, s1, s2 = [float(v) / 448.0 for v in amax_cpu.tolist()]
                    return (
                        s0 if s0 > 1e-6 else 1e-6,
                        s1 if s1 > 1e-6 else 1e-6,
                        s2 if s2 > 1e-6 else 1e-6,
                    )

                return out, _read_async_scales

            amax_dummy = _get_vit_amax_buffer(qkv.device, zero_init=False)
            _vit_qkv_rope_pad_turbo_kernel[(pq_ctas,)](
                qkv,
                cos2,
                sin2,
                amax_dummy,
                out,
                seq_len,
                qkv.stride(0),
                qkv.stride(1),
                qkv.stride(2),
                cos2.stride(0),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                NUM_HEADS=num_heads,
                HALF_DIM=half_dim,
                HEAD_DIM=head_dim,
                HEAD_DIM_PAD=head_dim_pad,
                BLOCK_H=block_h,
                BLOCK_HALF=block_half,
                BLOCK_PAD=block_pad,
                QUANT_FP8=False,
                num_warps=nw,
            )
            return out, (1.0, 1.0, 1.0)

        if head_dim_pad - head_dim <= block_half:
            out_dtype = torch.float8_e4m3fn if quantize_fp8 else qkv.dtype
            out = torch.empty(
                (seq_len, 3, num_heads, head_dim_pad),
                dtype=out_dtype,
                device=qkv.device,
            )
            total_sh = seq_len * num_heads
            grid = (min(total_sh, 512),)
            if quantize_fp8:
                amax_buf = _get_vit_amax_buffer(qkv.device)
                _vit_qkv_rope_amax_kernel[grid](
                    qkv,
                    cos2,
                    sin2,
                    amax_buf,
                    total_sh,
                    qkv.stride(0),
                    qkv.stride(1),
                    qkv.stride(2),
                    cos2.stride(0),
                    NUM_HEADS=num_heads,
                    HALF_DIM=half_dim,
                    BLOCK_HALF=block_half,
                )
                _vit_qkv_rope_pad_quant_kernel[grid](
                    qkv,
                    cos2,
                    sin2,
                    amax_buf,
                    out,
                    total_sh,
                    qkv.stride(0),
                    qkv.stride(1),
                    qkv.stride(2),
                    cos2.stride(0),
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    NUM_HEADS=num_heads,
                    HALF_DIM=half_dim,
                    HEAD_DIM=head_dim,
                    HEAD_DIM_PAD=head_dim_pad,
                    BLOCK_HALF=block_half,
                )
                sq, sk, sv = [
                    float(v) for v in (amax_buf / 448.0).clamp(min=1e-6).tolist()
                ]
                return out, (sq, sk, sv)
            _vit_qkv_rope_pad_kernel[grid](
                qkv,
                cos2,
                sin2,
                out,
                total_sh,
                qkv.stride(0),
                qkv.stride(1),
                qkv.stride(2),
                cos2.stride(0),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                NUM_HEADS=num_heads,
                HALF_DIM=half_dim,
                HEAD_DIM=head_dim,
                HEAD_DIM_PAD=head_dim_pad,
                BLOCK_HALF=block_half,
            )
            return out, (1.0, 1.0, 1.0)

    # Pure PyTorch fallback
    q, k, v = qkv.permute(1, 0, 2, 3).unbind(0)
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
    qkv_3 = torch.stack((q, k, v), dim=1)
    head_pad = head_dim_pad - head_dim
    qkv_pad = F.pad(qkv_3, (0, head_pad)) if head_pad > 0 else qkv_3
    if not quantize_fp8:
        return qkv_pad, (1.0, 1.0, 1.0)
    amax_3 = qkv_3.detach().float().abs().amax(dim=(0, 2, 3))
    sq, sk, sv = [float(x) for x in (amax_3 / 448.0).clamp(min=1e-6).tolist()]
    inv_scales = torch.tensor(
        [1.0 / sq, 1.0 / sk, 1.0 / sv], dtype=torch.float32, device=qkv.device
    ).view(1, 3, 1, 1)
    qkv_fp8 = (
        (qkv_pad.float() * inv_scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    )
    return qkv_fp8, (sq, sk, sv)


def _fused_vit_qkv_rope_pad(
    qkv_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
    head_dim_pad: int,
    quantize_fp8: bool,
) -> tuple[torch.Tensor, float, float, float]:
    """Compute Vision RoPE, head padding, and optional dynamic FP8 E4M3 quant."""
    out, scales = _fused_vit_qkv_rope_pad_launch(
        qkv_raw,
        cos,
        sin,
        num_heads,
        head_dim,
        head_dim_pad,
        quantize_fp8,
    )
    if callable(scales):
        sq, sk, sv = scales()
    else:
        sq, sk, sv = scales
    return out, sq, sk, sv


from transformers import PretrainedConfig
from transformers.activations import ACT2FN
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs

from rtp_llm.utils.flash_attn_utils import can_use_flash_attn

default_attn_impl = "sdpa"
try:
    if can_use_flash_attn():
        from flash_attn import flash_attn_varlen_func  # noqa: F401

        default_attn_impl = "flash_attention_2"
except Exception as e:
    logging.info(
        f"initialize flash_attn failed, exception {e}, using sdpa attention in qwen3_5_moe vit"
    )


class Qwen3_5MoeVisionConfig(PretrainedConfig):
    model_type = "qwen3_5_moe"
    base_config_key = "vision_config"

    def __init__(
        self,
        depth=27,
        hidden_size=1152,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=4304,
        num_heads=16,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=3584,
        num_position_embeddings=2304,
        initializer_range=0.02,
        enable_vit_fp8: Optional[bool] = False,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.depth = depth
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.out_hidden_size = out_hidden_size
        self.num_position_embeddings = num_position_embeddings
        self.initializer_range = initializer_range
        self.enable_vit_fp8 = enable_vit_fp8


class Qwen3_5MoeVisionRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(
            seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype
        )
        freqs = torch.outer(seq, self.inv_freq)
        return freqs


def _vit_can_fuse_quant_linear(mod: nn.Module, expected_in: int) -> bool:
    return (
        triton is not None
        and isinstance(mod, _VitScaledMmLinear)
        and bool(getattr(mod, "per_token", False))
        and int(getattr(mod, "_pad_in", -1)) == 0
        and int(getattr(mod, "in_features", -1)) == expected_in
    )


class Qwen3_5MoeVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]
        self._is_gelu_pytorch_tanh = config.hidden_act == "gelu_pytorch_tanh"

    def forward(
        self,
        hidden_state: torch.Tensor,
        fc1_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        if fc1_fp8 is not None and _vit_can_fuse_quant_linear(
            self.linear_fc1, self.hidden_size
        ):
            m = int(hidden_state.shape[0])
            h = self.linear_fc1.forward_quantized(
                fc1_fp8[0], fc1_fp8[1], m, out_dtype=hidden_state.dtype
            )
        else:
            h = self.linear_fc1(hidden_state)

        if (
            getattr(self, "_is_gelu_pytorch_tanh", False)
            and type(self.act_fn).__name__ in ("PytorchGELUTanh", "GELUTanh")
            and h.is_cuda
            and not h.requires_grad
            and h.dim() == 2
            and h.shape[0] > 0
            and _vit_can_fuse_quant_linear(self.linear_fc2, self.intermediate_size)
        ):
            m = int(h.shape[0])
            m_pad = ((m + 15) // 16) * 16
            act_fp8, scale_a = fused_vit_gelu_quant_fp8(h, m_pad)
            return self.linear_fc2.forward_quantized(
                act_fp8, scale_a, m, out_dtype=h.dtype
            )
        return self.linear_fc2(self.act_fn(h))


class Qwen3_5MoeVisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(
            self.in_channels,
            self.embed_dim,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        if (
            tuple(self.proj.kernel_size) == tuple(self.proj.stride)
            and tuple(self.proj.padding) == (0, 0, 0)
            and tuple(self.proj.dilation) == (1, 1, 1)
            and self.proj.groups == 1
        ):
            in_flat = (
                self.in_channels
                * self.temporal_patch_size
                * self.patch_size
                * self.patch_size
            )
            return F.linear(
                hidden_states.reshape(-1, in_flat).to(dtype=target_dtype),
                self.proj.weight.view(self.embed_dim, -1),
                self.proj.bias,
            )
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(
            -1, self.embed_dim
        )
        return hidden_states


class Qwen3_5MoeVisionPatchMerger(nn.Module):
    def __init__(
        self, config: Qwen3_5MoeVisionConfig, use_postshuffle_norm=False
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(
            self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6
        )
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(
            x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x
        ).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        query.dtype
    )
    attn_weights = nn.functional.dropout(
        attn_weights, p=dropout, training=module.training
    )
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if cos.ndim == 2:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    if cos.dtype != q.dtype:
        cos = cos.to(q.dtype)
        sin = sin.to(q.dtype)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen3_5MoeVisionAttention(nn.Module):
    def __init__(self, config: Qwen3_5MoeVisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None,
        uniform_bs_seq: tuple[int, int] | None = None,
        qkv_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        if qkv_fp8 is not None and _vit_can_fuse_quant_linear(self.qkv, self.dim):
            qkv_raw = self.qkv.forward_quantized(
                qkv_fp8[0], qkv_fp8[1], seq_length, out_dtype=hidden_states.dtype
            )
        else:
            qkv_raw = self.qkv(hidden_states)
        cos, sin = position_embeddings

        seq_lens = kwargs.pop("seq_lens", None)
        frame_lens = kwargs.pop("frame_lens", None)
        cu_seqlens_cpu = kwargs.pop("cu_seqlens_cpu", None)

        if max_seqlen is None:
            if uniform_bs_seq is not None:
                max_seqlen = int(uniform_bs_seq[1])
            elif frame_lens is not None and len(frame_lens) > 0:
                max_seqlen = int(max(frame_lens))

        attn_backend = _resolve_vit_attn_backend(self, device=hidden_states.device)
        capturing = bool(
            hasattr(torch.cuda, "is_current_stream_capturing")
            and torch.cuda.is_current_stream_capturing()
        )

        if (
            attn_backend in ("trtllm_bf16", "trtllm_fp8")
            and trtllm_fmha_v2_prefill is not None
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and not hidden_states.requires_grad
            and 32 <= self.head_dim <= 128
            and self.head_dim % 2 == 0
            and seq_length > 0
        ):
            is_fp8_attn = attn_backend == "trtllm_fp8"
            if is_fp8_attn and capturing:
                raise RuntimeError(
                    "[ViT] trtllm_fp8 uses D2H amax sync + host scales and cannot run inside "
                    "CUDA graph capture"
                )
            if seq_lens is None:
                seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int32)
            if max_seqlen is None:
                max_seqlen = int(seq_lens.max().item())
            batch_size = int(seq_lens.numel())
            max_q_len = max(int(max_seqlen), _TRTLLM_FMHA_V2_MIN_SEQ_LEN)
            ws = _get_vit_trtllm_workspace(
                hidden_states.device, batch_size, max_q_len, self.num_heads
            )
            if ws is not None:
                head_pad = ((self.head_dim + 15) // 16 * 16) - self.head_dim
                head_dim_pad = self.head_dim + head_pad
                qkv_in, scales_or_fn = _fused_vit_qkv_rope_pad_launch(
                    qkv_raw,
                    cos,
                    sin,
                    self.num_heads,
                    self.head_dim,
                    head_dim_pad,
                    quantize_fp8=is_fp8_attn,
                )
                cu_i32 = (
                    cu_seqlens
                    if cu_seqlens.dtype == torch.int32
                    else cu_seqlens.to(torch.int32)
                )
                if callable(scales_or_fn):
                    scale_q, scale_k, scale_v = scales_or_fn()
                else:
                    scale_q, scale_k, scale_v = scales_or_fn
                # FlashInfer trtllm_fmha_v2_prefill C++ binding requires host float
                # scales (encoded via set_alpha), not device tensors. That API constraint
                # keeps FP8 ViT attention eager and requires per-call host readback.
                bmm1_scale = float(self.scaling) * scale_q * scale_k
                bmm2_scale = scale_v
                attn_out: Optional[torch.Tensor] = None
                try:
                    attn_out = trtllm_fmha_v2_prefill(
                        qkv=qkv_in,
                        input_layout="PACKED_QKV",
                        workspace_buffer=ws,
                        seq_lens=seq_lens,
                        max_q_len=max_q_len,
                        max_kv_len=max_q_len,
                        bmm1_scale=bmm1_scale,
                        bmm2_scale=bmm2_scale,
                        batch_size=batch_size,
                        cum_seq_lens_q=cu_i32,
                        cum_seq_lens_kv=cu_i32,
                        out_dtype=hidden_states.dtype,
                        mask_mode="padding",
                    )
                except Exception as exc:
                    if is_fp8_attn or capturing:
                        raise
                    self._trtllm_bf16_failed = True
                    logging.warning(
                        "[ViT] trtllm BF16 fallback to NHD RoPE+SDPA: %s", exc
                    )
                if attn_out is not None:
                    if (
                        not attn_out.requires_grad
                        and attn_out.stride(-1) == 1
                        and _vit_can_fuse_quant_linear(self.proj, self.dim)
                    ):
                        m_pad = ((seq_length + 15) // 16) * 16
                        p_fp8, p_s = fused_vit_unpad_quant_fp8(
                            attn_out, self.head_dim, m_pad
                        )
                        return self.proj.forward_quantized(
                            p_fp8, p_s, seq_length, out_dtype=hidden_states.dtype
                        )
                    if head_pad > 0:
                        attn_out = attn_out[..., : self.head_dim]
                    attn_out = attn_out.reshape(seq_length, -1).contiguous()
                    return self.proj(attn_out)

        if (
            hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and not hidden_states.requires_grad
            and self.head_dim % 2 == 0
            and seq_length > 0
        ):
            query_states, key_states, value_states = _fused_vit_qkv_rope_nhd_split(
                qkv_raw, cos, sin, self.num_heads, self.head_dim
            )
        else:
            query_states, key_states, value_states = (
                qkv_raw.reshape(seq_length, 3, self.num_heads, -1)
                .permute(1, 0, 2, 3)
                .unbind(0)
            )
            query_states, key_states = apply_rotary_pos_emb_vision(
                query_states, key_states, cos, sin
            )

        if (
            uniform_bs_seq is not None
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
        ):
            bs_img, seq_len_img = uniform_bs_seq
            q = query_states.view(
                bs_img, seq_len_img, self.num_heads, self.head_dim
            ).transpose(1, 2)
            k = key_states.view(
                bs_img, seq_len_img, self.num_heads, self.head_dim
            ).transpose(1, 2)
            v = value_states.view(
                bs_img, seq_len_img, self.num_heads, self.head_dim
            ).transpose(1, 2)
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]):
                attn_output = F.scaled_dot_product_attention(
                    q, k, v, is_causal=False, scale=self.scaling
                )
            attn_output = (
                attn_output.transpose(1, 2).reshape(seq_length, -1).contiguous()
            )
            return self.proj(attn_output)

        if (
            self.config._attn_implementation == "flash_attention_2"
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
        ):
            if max_seqlen is None:
                max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
            attn_output = flash_attn_varlen_func(
                query_states.contiguous(),
                key_states.contiguous(),
                value_states.contiguous(),
                cu_seqlens,
                cu_seqlens,
                max_seqlen,
                max_seqlen,
                causal=False,
                softmax_scale=self.scaling,
            )
            attn_output = attn_output.reshape(seq_length, -1).contiguous()
            return self.proj(attn_output)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get(
            self.config._attn_implementation, eager_attention_forward
        )

        if self.config._attn_implementation == "flash_attention_2":
            if max_seqlen is None:
                max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )
        else:
            # Other implementations: Process each chunk separately
            if frame_lens is not None:
                split_lens = list(frame_lens)
            else:
                lengths = cu_seqlens[1:] - cu_seqlens[:-1]
                split_lens = lengths.tolist()
            splits = [
                torch.split(tensor, split_lens, dim=2)
                for tensor in (query_states, key_states, value_states)
            ]

            attn_outputs = [
                attention_interface(
                    self,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                    **kwargs,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output


class Qwen3_5MoeVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3_5MoeVisionAttention(config=config)
        self.mlp = Qwen3_5MoeVisionMLP(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        residual: torch.Tensor | None = None,
        return_residual: bool = False,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if (
            hidden_states.is_cuda
            and not hidden_states.requires_grad
            and hidden_states.dim() == 2
            and hidden_states.shape[0] > 0
            and triton is not None
        ):
            m = int(hidden_states.shape[0])
            m_pad = ((m + 15) // 16) * 16
            can_qkv_quant = (
                _vit_can_fuse_quant_linear(self.attn.qkv, self.attn.dim)
                and isinstance(self.norm1, nn.LayerNorm)
                and self.norm1.elementwise_affine
                and tuple(self.norm1.normalized_shape) == (self.attn.dim,)
                and self.attn.dim <= 2048
            )
            if can_qkv_quant:
                if residual is not None:
                    hidden_states, n1_fp8, n1_s = fused_vit_res_layernorm_quant_fp8(
                        residual,
                        hidden_states,
                        self.norm1.weight,
                        self.norm1.bias,
                        self.norm1.eps,
                        m_pad=m_pad,
                    )
                else:
                    n1_fp8, n1_s = fused_vit_layernorm_quant_fp8(
                        hidden_states,
                        self.norm1.weight,
                        self.norm1.bias,
                        self.norm1.eps,
                        m_pad=m_pad,
                    )
                attn_out = self.attn(
                    hidden_states,
                    cu_seqlens=cu_seqlens,
                    rotary_pos_emb=rotary_pos_emb,
                    position_embeddings=position_embeddings,
                    qkv_fp8=(n1_fp8, n1_s),
                    **kwargs,
                )
            else:
                if (
                    residual is not None
                    and isinstance(self.norm1, nn.LayerNorm)
                    and self.norm1.elementwise_affine
                    and tuple(self.norm1.normalized_shape) == (self.attn.dim,)
                    and self.attn.dim <= 2048
                ):
                    hidden_states, n1_bf16 = fused_vit_res_layernorm_bf16(
                        residual,
                        hidden_states,
                        self.norm1.weight,
                        self.norm1.bias,
                        self.norm1.eps,
                    )
                else:
                    if residual is not None:
                        hidden_states = residual + hidden_states
                    n1_bf16 = self.norm1(hidden_states)
                attn_out = self.attn(
                    n1_bf16,
                    cu_seqlens=cu_seqlens,
                    rotary_pos_emb=rotary_pos_emb,
                    position_embeddings=position_embeddings,
                    **kwargs,
                )

            can_fc1_quant = (
                _vit_can_fuse_quant_linear(self.mlp.linear_fc1, self.mlp.hidden_size)
                and isinstance(self.norm2, nn.LayerNorm)
                and self.norm2.elementwise_affine
                and tuple(self.norm2.normalized_shape) == (self.mlp.hidden_size,)
                and self.mlp.hidden_size <= 2048
            )
            if can_fc1_quant:
                hidden_states, n2_fp8, n2_s = fused_vit_res_layernorm_quant_fp8(
                    hidden_states,
                    attn_out,
                    self.norm2.weight,
                    self.norm2.bias,
                    self.norm2.eps,
                    m_pad=m_pad,
                )
                mlp_out = self.mlp(hidden_states, fc1_fp8=(n2_fp8, n2_s))
            else:
                if (
                    isinstance(self.norm2, nn.LayerNorm)
                    and self.norm2.elementwise_affine
                    and tuple(self.norm2.normalized_shape) == (self.mlp.hidden_size,)
                    and self.mlp.hidden_size <= 2048
                ):
                    hidden_states, n2_bf16 = fused_vit_res_layernorm_bf16(
                        hidden_states,
                        attn_out,
                        self.norm2.weight,
                        self.norm2.bias,
                        self.norm2.eps,
                    )
                else:
                    hidden_states = hidden_states + attn_out
                    n2_bf16 = self.norm2(hidden_states)
                mlp_out = self.mlp(n2_bf16)

            if return_residual:
                return mlp_out, hidden_states
            return hidden_states + mlp_out

        if residual is not None:
            hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        attn_res = hidden_states
        mlp_out = self.mlp(self.norm2(attn_res))
        if return_residual:
            return mlp_out, attn_res
        return attn_res + mlp_out


class _VitScaledMmLinear(nn.Module):
    """16-aligned SM90 FP8 linear via native ATen torch._scaled_mm."""

    def __init__(self, orig: nn.Linear, per_token: bool = True) -> None:
        super().__init__()
        out_f, in_f = orig.weight.shape
        in_pad = ((in_f + 15) // 16) * 16
        out_pad = ((out_f + 15) // 16) * 16
        self.in_features = in_f
        self.out_features = out_f
        self.in_pad = in_pad
        self.out_pad = out_pad
        self._pad_in = in_pad - in_f
        self._pad_out = out_pad - out_f
        self.per_token = per_token

        w = orig.weight.data
        if self._pad_in or self._pad_out:
            w = F.pad(w, (0, self._pad_in, 0, self._pad_out))
        w_f32 = w.to(torch.float32)
        if per_token:
            amax = w_f32.abs().amax(dim=1, keepdim=True)
            s_w = (amax / 448.0).clamp(min=1e-8)
            w_q = (
                (w_f32 / s_w).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            )
            s_b = s_w.reshape(1, out_pad).contiguous()
        else:
            amax = w_f32.abs().amax()
            s_w = (amax / 448.0).clamp(min=1e-8)
            w_q = (
                (w_f32 / s_w).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            )
            s_b = s_w.reshape(1).contiguous()

        self.register_buffer("weight_fp8", w_q)
        self.register_buffer("weight_scale", s_b)
        if orig.bias is not None:
            bias_bf16 = orig.bias.data.to(torch.bfloat16).contiguous()
            self.register_buffer("bias", bias_bf16)
            if self._pad_out:
                self.register_buffer(
                    "bias_pad", F.pad(bias_bf16, (0, self._pad_out)).contiguous()
                )
            else:
                self.bias_pad = None
        else:
            self.bias = None
            self.bias_pad = None
        self.train(orig.training)

    def _scaled_mm_cuda(
        self,
        x_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        m: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        use_fused_bias = self.bias is not None and getattr(
            self, "_scaled_mm_bias_supported", True
        )
        bias_in: Optional[torch.Tensor] = None
        if use_fused_bias:
            bias_in = getattr(self, "bias_pad", None) if self._pad_out else self.bias
            if bias_in is None and self._pad_out and self.bias is not None:
                bias_in = F.pad(self.bias, (0, self._pad_out)).contiguous()
            if bias_in is not None and bias_in.dtype != out_dtype:
                bias_in = bias_in.to(out_dtype)

        bias_applied = False
        if use_fused_bias and bias_in is not None:
            try:
                y = torch._scaled_mm(
                    x_fp8,
                    self.weight_fp8.t(),
                    scale_a=scale_a,
                    scale_b=self.weight_scale,
                    bias=bias_in,
                    out_dtype=out_dtype,
                    use_fast_accum=True,
                )
                bias_applied = True
            except (RuntimeError, TypeError):
                self._scaled_mm_bias_supported = False
                y = torch._scaled_mm(
                    x_fp8,
                    self.weight_fp8.t(),
                    scale_a=scale_a,
                    scale_b=self.weight_scale,
                    out_dtype=out_dtype,
                    use_fast_accum=True,
                )
        else:
            y = torch._scaled_mm(
                x_fp8,
                self.weight_fp8.t(),
                scale_a=scale_a,
                scale_b=self.weight_scale,
                out_dtype=out_dtype,
                use_fast_accum=True,
            )
        if isinstance(y, tuple):
            y = y[0]
        y = y[:m, : self.out_features] if self._pad_out else y[:m]
        if not bias_applied and self.bias is not None:
            bias = self.bias if self.bias.dtype == y.dtype else self.bias.to(y.dtype)
            y = y + bias
        return y

    def forward_quantized(
        self,
        x_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        m: int,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        if m == 0:
            return x_fp8.new_empty((0, self.out_features), dtype=out_dtype)
        if x_fp8.is_cuda:
            out_dt = (
                out_dtype
                if out_dtype in (torch.bfloat16, torch.float16)
                else torch.bfloat16
            )
            return _VitScaledMmLinear._scaled_mm_cuda(self, x_fp8, scale_a, m, out_dt)
        x_deq = x_fp8[:m].to(torch.float32) * (
            scale_a[:m] if self.per_token else scale_a
        )
        w_sub = self.weight_fp8[: self.out_features, : self.in_pad]
        w_s = (
            self.weight_scale[:, : self.out_features]
            if self.per_token
            else self.weight_scale
        )
        w_deq = w_sub.to(torch.float32) * (w_s.t() if self.per_token else w_s)
        out_dt = (
            out_dtype
            if out_dtype in (torch.float32, torch.bfloat16, torch.float16)
            else torch.bfloat16
        )
        y = torch.matmul(x_deq, w_deq.t()).to(out_dt)
        if self.bias is not None:
            bias = self.bias if self.bias.dtype == y.dtype else self.bias.to(y.dtype)
            y = y + bias
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x if x.dim() == 2 else x.reshape(-1, self.in_features)
        m = x2.shape[0]
        if m == 0:
            return x.new_empty((*orig_shape[:-1], self.out_features))
        if self._pad_in:
            x2 = F.pad(x2, (0, self._pad_in))
        elif not x2.is_contiguous():
            x2 = x2.contiguous()

        m_pad = ((m + 15) // 16) * 16
        use_triton_quant = triton is not None and self.per_token and x2.is_cuda
        if use_triton_quant:
            x_fp8, scale_a = _triton_per_token_quant_fp8(x2, m_pad)
        else:
            pad_m = (-m) % 16
            x_in = F.pad(x2, (0, 0, 0, pad_m))
            x_f32 = x_in.float()
            if self.per_token:
                scale_a = (x_f32.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(
                    min=1e-6
                )
            else:
                scale_a = (x_f32.abs().amax() / 448.0).clamp(min=1e-6).reshape(1)
            x_fp8 = (x_f32 / scale_a).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

        if x_fp8.is_cuda:
            out_dtype = (
                x.dtype
                if x.dtype in (torch.bfloat16, torch.float16)
                else torch.bfloat16
            )
            y = _VitScaledMmLinear._scaled_mm_cuda(self, x_fp8, scale_a, m, out_dtype)
        else:
            # CPU reference path (mirrors exact E4M3 quantization + scaling).
            y = self.forward_quantized(x_fp8, scale_a, m, out_dtype=x.dtype)
        if len(orig_shape) == 2:
            return y
        return y.reshape(*orig_shape[:-1], self.out_features)


def _apply_vit_fp8_linears(
    model: nn.Module,
    *,
    skip_layers: frozenset[int] = _VIT_FP8_LINEAR_SKIP_LAYERS,
    skip_merger: bool = True,
) -> dict[str, int]:
    """Quantize ViT block and merger linears with per-token FP8 scaled_mm."""
    quant_blocks = 0
    skipped_blocks = 0
    with torch.no_grad():
        for _vi, blk in enumerate(model.blocks):
            if _vi in skip_layers:
                skipped_blocks += 1
                continue
            quant_blocks += 1
            blk.mlp.linear_fc1 = _VitScaledMmLinear(blk.mlp.linear_fc1, per_token=True)
            blk.mlp.linear_fc2 = _VitScaledMmLinear(blk.mlp.linear_fc2, per_token=True)
            blk.attn.qkv = _VitScaledMmLinear(blk.attn.qkv, per_token=True)
            blk.attn.proj = _VitScaledMmLinear(blk.attn.proj, per_token=True)
        if not skip_merger:
            model.merger.linear_fc1 = _VitScaledMmLinear(
                model.merger.linear_fc1, per_token=True
            )
            model.merger.linear_fc2 = _VitScaledMmLinear(
                model.merger.linear_fc2, per_token=True
            )
    return {
        "quant_blocks": quant_blocks,
        "skipped_blocks": skipped_blocks,
        "merger_quantized": int(not skip_merger),
    }


class Qwen3_5MoeVisionModel(PreTrainedModel):
    _supports_flash_attn = True
    _supports_sdpa = True
    config: Qwen3_5MoeVisionConfig
    _no_split_modules = ["Qwen3_5MoeVisionBlock"]
    _can_record_outputs = {
        "hidden_states": Qwen3_5MoeVisionBlock,
        "attentions": Qwen3_5MoeVisionAttention,
    }

    def __init__(self, config, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen3_5MoeVisionPatchEmbed(
            config=config,
        )

        self.pos_embed = nn.Embedding(
            config.num_position_embeddings, config.hidden_size
        )
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen3_5MoeVisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.ModuleList(
            [Qwen3_5MoeVisionBlock(config) for _ in range(config.depth)]
        )
        self.merger = Qwen3_5MoeVisionPatchMerger(
            config=config,
            use_postshuffle_norm=False,
        )

        self.gradient_checkpointing = False

        self.post_init()

    def rot_pos_emb(
        self,
        grid_thw: torch.Tensor,
        grid_thw_list: Optional[list[list[int]]] = None,
    ) -> torch.Tensor:
        merge_size = self.spatial_merge_size
        if grid_thw_list is None:
            grid_thw_list = grid_thw.tolist()

        max_hw = max(max(h, w) for _, h, w in grid_thw_list)
        freq_table = self.rotary_pos_emb(max_hw)  # (max_hw, dim // 2)
        device = freq_table.device

        total_tokens = sum(t * h * w for t, h, w in grid_thw_list)
        pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)

        offset = 0
        for num_frames, height, width in grid_thw_list:
            merged_h, merged_w = height // merge_size, width // merge_size

            block_rows = torch.arange(merged_h, device=device)  # block row indices
            block_cols = torch.arange(merged_w, device=device)  # block col indices
            intra_row = torch.arange(
                merge_size, device=device
            )  # intra-block row offsets
            intra_col = torch.arange(
                merge_size, device=device
            )  # intra-block col offsets

            # Compute full-resolution positions
            row_idx = (
                block_rows[:, None, None, None] * merge_size
                + intra_row[None, None, :, None]
            )
            col_idx = (
                block_cols[None, :, None, None] * merge_size
                + intra_col[None, None, None, :]
            )

            row_idx = row_idx.expand(
                merged_h, merged_w, merge_size, merge_size
            ).reshape(-1)
            col_idx = col_idx.expand(
                merged_h, merged_w, merge_size, merge_size
            ).reshape(-1)

            coords = torch.stack((row_idx, col_idx), dim=-1)

            if num_frames > 1:
                coords = coords.repeat(num_frames, 1)

            num_tokens = coords.shape[0]
            pos_ids[offset : offset + num_tokens] = coords
            offset += num_tokens

        embeddings = freq_table[pos_ids]  # lookup rotary embeddings
        embeddings = embeddings.flatten(1)
        return embeddings

    def fast_pos_embed_interpolate(
        self,
        grid_thw,
        grid_thw_list: Optional[list[list[int]]] = None,
    ):
        if grid_thw_list is None:
            grid_thw_list = grid_thw.tolist()
        weight = self.pos_embed.weight
        device = weight.device
        weight_dtype = weight.dtype
        if not grid_thw_list:
            return weight.new_empty((0, weight.shape[1]))

        num_side = self.num_grid_per_side
        merge_size = self.config.spatial_merge_size
        hw_cache: dict[
            tuple[int, int], tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]
        ] = {}
        idx_chunks: list[list[torch.Tensor]] = [[], [], [], []]
        weight_chunks: list[list[torch.Tensor]] = [[], [], [], []]
        grid_ts: list[int] = []
        grid_hs: list[int] = []
        grid_ws: list[int] = []

        for t, h, w in grid_thw_list:
            t_i, h_i, w_i = int(t), int(h), int(w)
            grid_ts.append(t_i)
            grid_hs.append(h_i)
            grid_ws.append(w_i)
            hw_key = (h_i, w_i)
            cached_hw = hw_cache.get(hw_key)
            if cached_hw is None:
                h_idxs = torch.linspace(
                    0, num_side - 1, h_i, device=device, dtype=torch.float32
                )
                w_idxs = torch.linspace(
                    0, num_side - 1, w_i, device=device, dtype=torch.float32
                )
                h_floor = h_idxs.to(torch.int64)
                w_floor = w_idxs.to(torch.int64)
                h_ceil = (h_floor + 1).clamp(max=num_side - 1)
                w_ceil = (w_floor + 1).clamp(max=num_side - 1)
                dh = (h_idxs - h_floor.to(torch.float32))[:, None]
                dw = (w_idxs - w_floor.to(torch.float32))[None, :]
                omh = 1.0 - dh
                omw = 1.0 - dw

                base_h = h_floor[:, None] * num_side
                base_h_ceil = h_ceil[:, None] * num_side
                w_f_row = w_floor[None, :]
                w_c_row = w_ceil[None, :]

                cached_hw = (
                    (
                        (base_h + w_f_row).reshape(-1),
                        (base_h + w_c_row).reshape(-1),
                        (base_h_ceil + w_f_row).reshape(-1),
                        (base_h_ceil + w_c_row).reshape(-1),
                    ),
                    (
                        (omh * omw).to(dtype=weight_dtype).reshape(-1),
                        (omh * dw).to(dtype=weight_dtype).reshape(-1),
                        (dh * omw).to(dtype=weight_dtype).reshape(-1),
                        (dh * dw).to(dtype=weight_dtype).reshape(-1),
                    ),
                )
                hw_cache[hw_key] = cached_hw
            ic, wc = cached_hw
            for i in range(4):
                idx_chunks[i].append(ic[i])
                weight_chunks[i].append(wc[i])

        if len(grid_thw_list) == 1:
            idx_tensor = torch.stack([ic[0] for ic in idx_chunks], dim=0)
            weight_tensor = torch.stack([wc[0] for wc in weight_chunks], dim=0)
        else:
            idx_tensor = torch.stack([torch.cat(ic, dim=0) for ic in idx_chunks], dim=0)
            weight_tensor = torch.stack(
                [torch.cat(wc, dim=0) for wc in weight_chunks], dim=0
            )
        pos_embeds = self.pos_embed(idx_tensor) * weight_tensor[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

        t0, h0, w0 = grid_ts[0], grid_hs[0], grid_ws[0]
        if all(
            t == t0 and h == h0 and w == w0
            for t, h, w in zip(grid_ts, grid_hs, grid_ws)
        ):
            n_img = len(grid_ts)
            pe_u = patch_pos_embeds.view(n_img, 1, h0, w0, -1)
            if t0 > 1:
                pe_u = pe_u.expand(n_img, t0, h0, w0, -1)
            return (
                pe_u.reshape(
                    n_img * t0,
                    h0 // merge_size,
                    merge_size,
                    w0 // merge_size,
                    merge_size,
                    -1,
                )
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(-1, pe_u.shape[-1])
            )

        patch_pos_embeds_list = patch_pos_embeds.split(
            [h * w for h, w in zip(grid_hs, grid_ws)]
        )
        patch_pos_embeds_permute = []
        for pos_embed, t, h, w in zip(patch_pos_embeds_list, grid_ts, grid_hs, grid_ws):
            if t > 1:
                pos_embed = pos_embed.repeat(t, 1)
            pos_embed = (
                pos_embed.view(
                    t, h // merge_size, merge_size, w // merge_size, merge_size, -1
                )
                .permute(0, 1, 3, 2, 4, 5)
                .flatten(0, 4)
            )
            patch_pos_embeds_permute.append(pos_embed)
        return torch.cat(patch_pos_embeds_permute, dim=0)

    def _resolve_vit_geometry(
        self,
        grid_thw: torch.Tensor,
        grid_thw_list: Optional[list[list[int]]],
        *,
        seq_len: int,
        device: torch.device,
        target_dtype: torch.dtype,
        requires_grad: bool,
    ) -> tuple[
        tuple[tuple[int, int, int], ...],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        Optional[tuple[int, int]],
        tuple[int, ...],
        torch.Tensor,
    ]:
        if grid_thw_list is None:
            grid_thw_list = grid_thw.tolist()
        grid_thw_tuple = tuple((int(t), int(h), int(w)) for t, h, w in grid_thw_list)

        use_geom_cache = (
            not self.training and not requires_grad and not torch.jit.is_tracing()
        )
        cache = getattr(self, "_geom_cache", None) if use_geom_cache else None
        if use_geom_cache and cache is None:
            cache = {}
            self._geom_cache = cache

        cached = None
        cache_key = None
        if use_geom_cache:
            cache_key = (
                grid_thw_tuple,
                seq_len,
                str(device),
                str(target_dtype),
                int(self.pos_embed.weight.data_ptr()),
                int(self.rotary_pos_emb.inv_freq.data_ptr()),
            )
            cached = cache.get(cache_key)
        if cached is not None:
            return (grid_thw_tuple, *cached)

        def _compute_geom():
            pos_embeds = self.fast_pos_embed_interpolate(
                grid_thw, grid_thw_list=grid_thw_list
            )
            rotary_pos_emb = self.rot_pos_emb(
                grid_thw, grid_thw_list=grid_thw_list
            ).reshape(seq_len, -1)
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos_unsq = emb.cos().to(target_dtype).unsqueeze(-2).contiguous()
            sin_unsq = emb.sin().to(target_dtype).unsqueeze(-2).contiguous()

            frame_lens = [
                int(h) * int(w) for t, h, w in grid_thw_tuple for _ in range(int(t))
            ]
            frame_lens_tuple = tuple(frame_lens)
            max_seqlen = max(frame_lens) if frame_lens else 0
            uniform_bs_seq = (
                (len(frame_lens), frame_lens[0])
                if frame_lens and all(x == frame_lens[0] for x in frame_lens)
                else None
            )
            cu_dtype = grid_thw.dtype if torch.jit.is_tracing() else torch.int32
            cu_seqlens_cpu = torch.tensor(
                [0] + frame_lens, device="cpu", dtype=torch.int32
            ).cumsum(dim=0, dtype=torch.int32)
            if device.type == "cpu" and cu_dtype == torch.int32:
                cu_seqlens = cu_seqlens_cpu
            else:
                cu_seqlens = cu_seqlens_cpu.to(device=device, dtype=cu_dtype)
            seq_lens = torch.tensor(frame_lens, device=device, dtype=torch.int32)
            entry = (
                pos_embeds,
                cos_unsq,
                sin_unsq,
                cu_seqlens,
                seq_lens,
                max_seqlen,
                uniform_bs_seq,
                frame_lens_tuple,
                cu_seqlens_cpu,
            )
            if use_geom_cache:
                entry = tuple(
                    t.clone() if isinstance(t, torch.Tensor) and t.is_inference() else t
                    for t in entry
                )
            return entry

        if use_geom_cache:
            # Keep cached geometry tensors as normal (non-inference) tensors so
            # downstream CUDA graph setup and FlashInfer planning under
            # inference_mode(False) never inherit inference tensors.
            with torch.inference_mode(False), torch.no_grad():
                geom_entry = _compute_geom()
        else:
            geom_entry = _compute_geom()
        if use_geom_cache and cache is not None and cache_key is not None:
            if len(cache) >= 64:
                cache.pop(next(iter(cache)))
            cache[cache_key] = geom_entry
        return (grid_thw_tuple, *geom_entry)

    def _forward_cuda_body(
        self,
        hidden_states: torch.Tensor,
        *,
        pos_embeds: torch.Tensor,
        cos_unsq: torch.Tensor,
        sin_unsq: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seqlen: int,
        uniform_bs_seq: Optional[tuple[int, int]],
        frame_lens: tuple[int, ...],
        cu_seqlens_cpu: torch.Tensor,
        seq_len: int,
        extra_kwargs: Optional[dict[str, Any]] = None,
    ) -> BaseModelOutputWithPooling:
        hidden_states = self.patch_embed(hidden_states)
        hidden_states = (hidden_states + pos_embeds).reshape(seq_len, -1)
        position_embeddings = (cos_unsq, sin_unsq)

        fwd_kwargs = dict(extra_kwargs) if extra_kwargs else {}
        use_res_threading = (
            hidden_states.is_cuda
            and not self.gradient_checkpointing
            and not self.training
            and not fwd_kwargs.get("output_hidden_states", False)
            and all(type(blk) is Qwen3_5MoeVisionBlock for blk in self.blocks)
        )
        if use_res_threading:
            residual = None
            for blk in self.blocks:
                hidden_states, residual = blk(
                    hidden_states,
                    cu_seqlens=cu_seqlens,
                    position_embeddings=position_embeddings,
                    max_seqlen=max_seqlen,
                    uniform_bs_seq=uniform_bs_seq,
                    seq_lens=seq_lens,
                    frame_lens=frame_lens,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                    residual=residual,
                    return_residual=True,
                    **fwd_kwargs,
                )
            if residual is not None:
                if (
                    triton is not None
                    and hidden_states.dim() == 2
                    and hidden_states.shape[0] > 0
                    and not getattr(self.merger, "use_postshuffle_norm", False)
                    and isinstance(self.merger.norm, nn.LayerNorm)
                    and self.merger.norm.elementwise_affine
                    and tuple(self.merger.norm.normalized_shape)
                    == (self.merger.norm.weight.shape[0],)
                    and self.merger.norm.weight.shape[0] <= 2048
                ):
                    hidden_states, norm_x = fused_vit_res_layernorm_bf16(
                        residual,
                        hidden_states,
                        self.merger.norm.weight,
                        self.merger.norm.bias,
                        self.merger.norm.eps,
                    )
                    merged_hidden_states = self.merger.linear_fc2(
                        self.merger.act_fn(
                            self.merger.linear_fc1(
                                norm_x.view(-1, self.merger.hidden_size)
                            )
                        )
                    )
                    return BaseModelOutputWithPooling(
                        last_hidden_state=hidden_states,
                        pooler_output=merged_hidden_states,
                    )
                hidden_states = residual + hidden_states
        else:
            for blk in self.blocks:
                hidden_states = blk(
                    hidden_states,
                    cu_seqlens=cu_seqlens,
                    position_embeddings=position_embeddings,
                    max_seqlen=max_seqlen,
                    uniform_bs_seq=uniform_bs_seq,
                    seq_lens=seq_lens,
                    frame_lens=frame_lens,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                    **fwd_kwargs,
                )

        merged_hidden_states = self.merger(hidden_states)

        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        grid_thw_list: Optional[list[list[int]]] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `torch.Tensor`: hidden_states.
        """
        if hidden_states.is_cuda and not getattr(self, "_vit_runtime_opts_done", False):
            self._apply_vit_runtime_opts()

        pe_weight = self.patch_embed.proj.weight
        target_dtype = pe_weight.dtype
        in_flat = (
            self.patch_embed.in_channels
            * self.patch_embed.temporal_patch_size
            * self.patch_embed.patch_size
            * self.patch_embed.patch_size
        )
        seq_len = (
            int(hidden_states.numel()) // in_flat if hidden_states.numel() > 0 else 0
        )
        device = hidden_states.device

        (
            _grid_thw_tuple,
            pos_embeds,
            cos_unsq,
            sin_unsq,
            cu_seqlens,
            seq_lens,
            max_seqlen,
            uniform_bs_seq,
            frame_lens_tuple,
            cu_seqlens_cpu,
        ) = self._resolve_vit_geometry(
            grid_thw,
            grid_thw_list,
            seq_len=seq_len,
            device=device,
            target_dtype=target_dtype,
            requires_grad=bool(hidden_states.requires_grad),
        )

        return self._forward_cuda_body(
            hidden_states,
            pos_embeds=pos_embeds,
            cos_unsq=cos_unsq,
            sin_unsq=sin_unsq,
            cu_seqlens=cu_seqlens,
            seq_lens=seq_lens,
            max_seqlen=max_seqlen,
            uniform_bs_seq=uniform_bs_seq,
            frame_lens=frame_lens_tuple,
            cu_seqlens_cpu=cu_seqlens_cpu,
            seq_len=seq_len,
            extra_kwargs=kwargs,
        )

    def _apply_vit_runtime_opts(self) -> None:
        for _vi, _blk in enumerate(self.blocks):
            _blk.attn._layer_idx = _vi
        enable_vit_fp8 = getattr(getattr(self, "config", None), "enable_vit_fp8", None)
        if _vit_fp8_enabled(enable_vit_fp8) and _get_vit_device_capability(
            self.pos_embed.weight.device
        ) == (9, 0):
            quant_stats = _apply_vit_fp8_linears(self)
            logging.info(
                "[ViT] enabled SM90 scaled_mm FP8 linears (quant_blocks=%d, skipped_blocks=%d, merger=%d)",
                quant_stats["quant_blocks"],
                quant_stats["skipped_blocks"],
                quant_stats["merger_quantized"],
            )
        if not self.training:
            self.eval()
        self._vit_runtime_opts_done = True
