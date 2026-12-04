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
_VIT_FP8_LINEAR_SKIP_LAYERS, _VIT_FP8_ATTN_SKIP_LAYERS = frozenset({0, 26}), frozenset(range(6))


def _normalize_vit_device_index(device: Any) -> int:
    return int(device.index) if (device is not None and device.index is not None) else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)


def _normalize_vit_device_and_stream(device: Any) -> tuple[int, int]:
    dev_idx = _normalize_vit_device_index(device)
    return dev_idx, (int(torch.cuda.current_stream(dev_idx).cuda_stream) if torch.cuda.is_available() and (device is None or device.type == "cuda") else 0)


def _vit_fp8_enabled(enable_vit_fp8: Optional[bool] = None) -> bool:
    return bool(enable_vit_fp8) if enable_vit_fp8 is not None else False


def _get_vit_device_capability(device: Any) -> tuple[int, int]:
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return (0, 0)
    dev_idx = _normalize_vit_device_index(device)
    with _VIT_CACHE_LOCK:
        cap = _VIT_DEVICE_CAP_CACHE[dev_idx] if dev_idx in _VIT_DEVICE_CAP_CACHE else None
        if cap is None:
            cap = _VIT_DEVICE_CAP_CACHE[dev_idx] = torch.cuda.get_device_capability(device)
    return cap


def _resolve_vit_attn_backend(attn_mod: Any, *, device: Optional[torch.device] = None) -> str:
    cap = _get_vit_device_capability(device) if device is not None else (0, 0)
    if _vit_fp8_enabled(attn_mod.config.enable_vit_fp8 if attn_mod.config is not None else None) and device is not None and cap == (9, 0) and attn_mod._layer_idx not in _VIT_FP8_ATTN_SKIP_LAYERS:
        return "trtllm_fp8"
    head_dim = int(attn_mod.head_dim or 0)
    if trtllm_fmha_v2_prefill is not None and device is not None and not attn_mod._trtllm_bf16_failed and head_dim > 0 and head_dim % 2 == 0 and ((cap == (9, 0) and 32 <= head_dim <= 80) or (cap[0] == 12 and head_dim == 64)):
        return "trtllm_bf16"
    return "sdpa"


try:
    import triton
    import triton.language as tl
except Exception:
    triton = tl = None


def _get_vit_trtllm_workspace(device: torch.device, batch_size: int, max_q_len: int, num_heads: int) -> Optional[torch.Tensor]:
    if _get_trtllm_fmha_v2_workspace is None or _trtllm_fmha_v2_workspace_size_bytes is None:
        return None
    key, req_bytes, capturing = _normalize_vit_device_and_stream(device), _trtllm_fmha_v2_workspace_size_bytes(batch_size, max_q_len, num_heads), torch.cuda.is_current_stream_capturing()
    with _VIT_CACHE_LOCK:
        buf = (
            _VIT_TRTLLM_WORKSPACE_CACHE[key]
            if key in _VIT_TRTLLM_WORKSPACE_CACHE
            else None
        )
        if buf is not None and buf.numel() * buf.element_size() >= req_bytes:
            return buf
        if capturing:
            for (cached_dev, _), candidate in _VIT_TRTLLM_WORKSPACE_CACHE.items():
                if cached_dev == key[0] and candidate.numel() * candidate.element_size() >= req_bytes:
                    _VIT_TRTLLM_WORKSPACE_CACHE[key] = candidate
                    return candidate
            raise RuntimeError(f"[ViT] trtllm workspace ({req_bytes} B) requested during CUDA graph capture without warmup")
        with torch.inference_mode(False):
            new_buf = _get_trtllm_fmha_v2_workspace(device, req_bytes)
        if buf is not None:
            _RETIRED_VIT_WORKSPACES.append(buf)
        _VIT_TRTLLM_WORKSPACE_CACHE[key] = new_buf
        return new_buf


def _get_vit_amax_buffer(device: torch.device, *, zero_init: bool = True) -> torch.Tensor:
    key, capturing = _normalize_vit_device_and_stream(device), torch.cuda.is_current_stream_capturing()
    with _VIT_CACHE_LOCK:
        buf = (
            _VIT_TRTLLM_AMAX_CACHE[key]
            if key in _VIT_TRTLLM_AMAX_CACHE
            else None
        )
        if buf is None:
            if capturing:
                if not zero_init:
                    for (cached_dev, _), candidate in _VIT_TRTLLM_AMAX_CACHE.items():
                        if cached_dev == key[0]:
                            _VIT_TRTLLM_AMAX_CACHE[key] = candidate
                            return candidate
                raise RuntimeError("[ViT] amax buffer requested during CUDA graph capture without warmup")
            with torch.inference_mode(False):
                buf = _VIT_TRTLLM_AMAX_CACHE[key] = torch.zeros(3, dtype=torch.float32, device=device)
        elif zero_init:
            with torch.inference_mode(False):
                buf.zero_()
        return buf


def _get_vit_amax_async_state(device: torch.device) -> tuple[torch.Tensor, Any, Any, Any]:
    key = _normalize_vit_device_and_stream(device)
    with _VIT_CACHE_LOCK:
        cpu_buf = (
            _VIT_TRTLLM_AMAX_CPU_CACHE[key]
            if key in _VIT_TRTLLM_AMAX_CPU_CACHE
            else None
        )
        if cpu_buf is None:
            with torch.inference_mode(False):
                cpu_buf = _VIT_TRTLLM_AMAX_CPU_CACHE[key] = torch.empty(3, dtype=torch.float32, pin_memory=True)
        gpu_ev = _VIT_TRTLLM_AMAX_GPU_EVENT_CACHE.setdefault(key, torch.cuda.Event())
        d2h_ev = _VIT_TRTLLM_AMAX_D2H_EVENT_CACHE.setdefault(key, torch.cuda.Event())
        copy_stream = (
            _VIT_TRTLLM_COPY_STREAM_CACHE[key]
            if key in _VIT_TRTLLM_COPY_STREAM_CACHE
            else None
        )
        if copy_stream is None:
            copy_stream = _VIT_TRTLLM_COPY_STREAM_CACHE[key] = torch.cuda.Stream(device=device)
        return cpu_buf, gpu_ev, d2h_ev, copy_stream


if triton is not None and tl is not None:

    @triton.jit
    def _vit_per_token_quant_fp8_kernel(
        x_ptr, q_ptr, s_ptr, M, stride_xm, stride_qm, K: tl.constexpr, BLOCK_K: tl.constexpr,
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
            vec_max = tl.maximum(vec_max, tl.abs(tl.load(row_x + offs, mask=offs < K, other=0.0).to(tl.float32)))
        scale = tl.maximum(tl.max(vec_max, axis=0) / 448.0, 1e-6)
        inv_scale = 1.0 / scale
        tl.store(s_ptr + pid, scale)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            vals = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(row_q + offs, tl.minimum(tl.maximum(vals * inv_scale, -448.0), 448.0).to(tl.float8e4nv), mask=mask)

    @triton.jit
    def _vit_qkv_rope_amax_turbo_kernel(
        qkv_ptr, cos_ptr, sin_ptr, amax_ptr, S, stride_qs, stride_qk, stride_qh, stride_cs,
        NUM_HEADS: tl.constexpr, HALF_DIM: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_HALF: tl.constexpr,
    ):
        pid, num_ctas = tl.program_id(0), tl.num_programs(0)
        h_offs, d_offs = tl.arange(0, BLOCK_H)[:, None], tl.arange(0, BLOCK_HALF)[None, :]
        d_mask, c_offs = (h_offs < NUM_HEADS) & (d_offs < HALF_DIM), tl.arange(0, BLOCK_HALF)
        c_mask = c_offs < HALF_DIM
        vec_q = tl.zeros([BLOCK_H, BLOCK_HALF], dtype=tl.float32)
        vec_k = tl.zeros([BLOCK_H, BLOCK_HALF], dtype=tl.float32)
        vec_v = tl.zeros([BLOCK_H, BLOCK_HALF], dtype=tl.float32)
        for s in range(pid, S, num_ctas):
            cs_b, ss_b = cos_ptr + s * stride_cs, sin_ptr + s * stride_cs
            c0, c1 = tl.load(cs_b + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :], tl.load(cs_b + HALF_DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :]
            s0, s1 = tl.load(ss_b + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :], tl.load(ss_b + HALF_DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :]
            base = qkv_ptr + s * stride_qs + h_offs * stride_qh
            q0, q1 = tl.load(base + d_offs, mask=d_mask, other=0.0).to(tl.float32), tl.load(base + HALF_DIM + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            k0, k1 = tl.load(base + stride_qk + d_offs, mask=d_mask, other=0.0).to(tl.float32), tl.load(base + stride_qk + HALF_DIM + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            v0, v1 = tl.load(base + 2 * stride_qk + d_offs, mask=d_mask, other=0.0).to(tl.float32), tl.load(base + 2 * stride_qk + HALF_DIM + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            vec_q = tl.maximum(vec_q, tl.maximum(tl.abs(q0 * c0 - q1 * s0), tl.abs(q1 * c1 + q0 * s1)))
            vec_k = tl.maximum(vec_k, tl.maximum(tl.abs(k0 * c0 - k1 * s0), tl.abs(k1 * c1 + k0 * s1)))
            vec_v = tl.maximum(vec_v, tl.maximum(tl.abs(v0), tl.abs(v1)))
        tl.atomic_max(amax_ptr + 0, tl.max(vec_q))
        tl.atomic_max(amax_ptr + 1, tl.max(vec_k))
        tl.atomic_max(amax_ptr + 2, tl.max(vec_v))

    @triton.jit
    def _vit_qkv_rope_pad_turbo_kernel(
        qkv_ptr, cos_ptr, sin_ptr, amax_ptr, out_ptr, S, stride_qs, stride_qk, stride_qh, stride_cs, stride_os, stride_ok, stride_oh,
        NUM_HEADS: tl.constexpr, HALF_DIM: tl.constexpr, HEAD_DIM: tl.constexpr, HEAD_DIM_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_HALF: tl.constexpr, BLOCK_PAD: tl.constexpr, QUANT_FP8: tl.constexpr,
    ):
        pid, num_ctas = tl.program_id(0), tl.num_programs(0)
        h_offs, d_offs = tl.arange(0, BLOCK_H)[:, None], tl.arange(0, BLOCK_HALF)[None, :]
        h_mask, c_offs = h_offs < NUM_HEADS, tl.arange(0, BLOCK_HALF)
        d_mask, c_mask = h_mask & (d_offs < HALF_DIM), c_offs < HALF_DIM
        pad_count: tl.constexpr = HEAD_DIM_PAD - HEAD_DIM
        p_offs = tl.arange(0, BLOCK_PAD)[None, :]
        p_mask = h_mask & (p_offs < pad_count)
        if QUANT_FP8:
            inv_sq = 1.0 / tl.maximum(tl.load(amax_ptr + 0) / 448.0, 1e-6)
            inv_sk = 1.0 / tl.maximum(tl.load(amax_ptr + 1) / 448.0, 1e-6)
            inv_sv = 1.0 / tl.maximum(tl.load(amax_ptr + 2) / 448.0, 1e-6)
            zp = tl.zeros([BLOCK_H, BLOCK_PAD], dtype=tl.float8e4nv)
        else:
            inv_sq = 1.0
            inv_sk = 1.0
            inv_sv = 1.0
            zp = tl.zeros([BLOCK_H, BLOCK_PAD], dtype=tl.float32)
        for s in range(pid, S, num_ctas):
            cs_b, ss_b = cos_ptr + s * stride_cs, sin_ptr + s * stride_cs
            c0, c1 = tl.load(cs_b + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :], tl.load(cs_b + HALF_DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :]
            s0, s1 = tl.load(ss_b + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :], tl.load(ss_b + HALF_DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :]
            in_b, out_b = qkv_ptr + s * stride_qs + h_offs * stride_qh, out_ptr + s * stride_os + h_offs * stride_oh
            q0_r, q1_r = tl.load(in_b + d_offs, mask=d_mask, other=0.0), tl.load(in_b + HALF_DIM + d_offs, mask=d_mask, other=0.0)
            q0, q1 = q0_r.to(tl.float32), q1_r.to(tl.float32)
            k0, k1 = tl.load(in_b + stride_qk + d_offs, mask=d_mask, other=0.0).to(tl.float32), tl.load(in_b + stride_qk + HALF_DIM + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            v0, v1 = tl.load(in_b + 2 * stride_qk + d_offs, mask=d_mask, other=0.0), tl.load(in_b + 2 * stride_qk + HALF_DIM + d_offs, mask=d_mask, other=0.0)
            rq0, rq1, rk0, rk1 = q0 * c0 - q1 * s0, q1 * c1 + q0 * s1, k0 * c0 - k1 * s0, k1 * c1 + k0 * s1
            if QUANT_FP8:
                tl.store(out_b + 0 + d_offs, tl.minimum(tl.maximum(rq0 * inv_sq, -448.0), 448.0).to(tl.float8e4nv), mask=d_mask)
                tl.store(out_b + HALF_DIM + d_offs, tl.minimum(tl.maximum(rq1 * inv_sq, -448.0), 448.0).to(tl.float8e4nv), mask=d_mask)
                tl.store(out_b + stride_ok + d_offs, tl.minimum(tl.maximum(rk0 * inv_sk, -448.0), 448.0).to(tl.float8e4nv), mask=d_mask)
                tl.store(out_b + stride_ok + HALF_DIM + d_offs, tl.minimum(tl.maximum(rk1 * inv_sk, -448.0), 448.0).to(tl.float8e4nv), mask=d_mask)
                tl.store(out_b + 2 * stride_ok + d_offs, tl.minimum(tl.maximum(v0.to(tl.float32) * inv_sv, -448.0), 448.0).to(tl.float8e4nv), mask=d_mask)
                tl.store(out_b + 2 * stride_ok + HALF_DIM + d_offs, tl.minimum(tl.maximum(v1.to(tl.float32) * inv_sv, -448.0), 448.0).to(tl.float8e4nv), mask=d_mask)
                if pad_count > 0:
                    tl.store(out_b + 0 + HEAD_DIM + p_offs, zp, mask=p_mask)
                    tl.store(out_b + stride_ok + HEAD_DIM + p_offs, zp, mask=p_mask)
                    tl.store(out_b + 2 * stride_ok + HEAD_DIM + p_offs, zp, mask=p_mask)
            else:
                dt = q0_r.dtype
                tl.store(out_b + 0 + d_offs, rq0.to(dt), mask=d_mask)
                tl.store(out_b + HALF_DIM + d_offs, rq1.to(dt), mask=d_mask)
                tl.store(out_b + stride_ok + d_offs, rk0.to(dt), mask=d_mask)
                tl.store(out_b + stride_ok + HALF_DIM + d_offs, rk1.to(dt), mask=d_mask)
                tl.store(out_b + 2 * stride_ok + d_offs, v0, mask=d_mask)
                tl.store(out_b + 2 * stride_ok + HALF_DIM + d_offs, v1, mask=d_mask)
                if pad_count > 0:
                    zp_dt = zp.to(dt)
                    tl.store(out_b + 0 + HEAD_DIM + p_offs, zp_dt, mask=p_mask)
                    tl.store(out_b + stride_ok + HEAD_DIM + p_offs, zp_dt, mask=p_mask)
                    tl.store(out_b + 2 * stride_ok + HEAD_DIM + p_offs, zp_dt, mask=p_mask)

    @triton.jit
    def _vit_qkv_rope_nhd_split_kernel(
        qkv_ptr, cos_ptr, sin_ptr, q_out_ptr, k_out_ptr, v_out_ptr, S, stride_qs, stride_qk, stride_qh, stride_cs, stride_os, stride_oh,
        NUM_HEADS: tl.constexpr, HALF_DIM: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_HALF: tl.constexpr,
    ):
        pid, num_ctas = tl.program_id(0), tl.num_programs(0)
        h_offs, d_offs = tl.arange(0, BLOCK_H)[:, None], tl.arange(0, BLOCK_HALF)[None, :]
        d_mask, c_offs = (h_offs < NUM_HEADS) & (d_offs < HALF_DIM), tl.arange(0, BLOCK_HALF)
        c_mask = c_offs < HALF_DIM
        for s in range(pid, S, num_ctas):
            cs_b, ss_b = cos_ptr + s * stride_cs, sin_ptr + s * stride_cs
            c0, c1 = tl.load(cs_b + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :], tl.load(cs_b + HALF_DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :]
            s0, s1 = tl.load(ss_b + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :], tl.load(ss_b + HALF_DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)[None, :]
            in_b, out_b = qkv_ptr + s * stride_qs + h_offs * stride_qh, s * stride_os + h_offs * stride_oh
            q0_r, q1_r = tl.load(in_b + d_offs, mask=d_mask, other=0.0), tl.load(in_b + HALF_DIM + d_offs, mask=d_mask, other=0.0)
            dt = q0_r.dtype
            q0, q1 = q0_r.to(tl.float32), q1_r.to(tl.float32)
            k0, k1 = tl.load(in_b + stride_qk + d_offs, mask=d_mask, other=0.0).to(tl.float32), tl.load(in_b + stride_qk + HALF_DIM + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            v0, v1 = tl.load(in_b + 2 * stride_qk + d_offs, mask=d_mask, other=0.0), tl.load(in_b + 2 * stride_qk + HALF_DIM + d_offs, mask=d_mask, other=0.0)
            tl.store(q_out_ptr + out_b + d_offs, (q0 * c0 - q1 * s0).to(dt), mask=d_mask)
            tl.store(q_out_ptr + out_b + HALF_DIM + d_offs, (q1 * c1 + q0 * s1).to(dt), mask=d_mask)
            tl.store(k_out_ptr + out_b + d_offs, (k0 * c0 - k1 * s0).to(dt), mask=d_mask)
            tl.store(k_out_ptr + out_b + HALF_DIM + d_offs, (k1 * c1 + k0 * s1).to(dt), mask=d_mask)
            tl.store(v_out_ptr + out_b + d_offs, v0, mask=d_mask)
            tl.store(v_out_ptr + out_b + HALF_DIM + d_offs, v1, mask=d_mask)

    @triton.jit
    def _vit_layernorm_kernel(
        res_ptr, delta_ptr, out_res_ptr, w_ptr, b_ptr, out_ptr, s_ptr, M, stride_rm, stride_dm, stride_orm, stride_om, eps,
        K: tl.constexpr, BLOCK_K: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_RESIDUAL: tl.constexpr, QUANT_FP8: tl.constexpr,
    ):
        pid, offs = tl.program_id(0), tl.arange(0, BLOCK_K)
        mask, row_out = offs < K, out_ptr + pid * stride_om
        if QUANT_FP8 and pid >= M:
            tl.store(s_ptr + pid, 1.0)
            tl.store(row_out + offs, tl.zeros([BLOCK_K], dtype=tl.float8e4nv), mask=mask)
            return
        r = tl.load(res_ptr + pid * stride_rm + offs, mask=mask, other=0.0)
        if HAS_RESIDUAL:
            upd = (r.to(tl.float32) + tl.load(delta_ptr + pid * stride_dm + offs, mask=mask, other=0.0).to(tl.float32)).to(r.dtype)
            tl.store(out_res_ptr + pid * stride_orm + offs, upd, mask=mask)
            x = upd.to(tl.float32)
        else:
            x = r.to(tl.float32)
        diff = tl.where(mask, x - tl.sum(x, axis=0) / K, 0.0)
        y = diff * tl.rsqrt(tl.sum(diff * diff, axis=0) / K + eps) * tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            y = y + tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if QUANT_FP8:
            scale = tl.maximum(tl.max(tl.abs(y), axis=0) / 448.0, 1e-6)
            tl.store(s_ptr + pid, scale)
            tl.store(row_out + offs, tl.minimum(tl.maximum(y / scale, -448.0), 448.0).to(tl.float8e4nv), mask=mask)
        else:
            tl.store(row_out + offs, y.to(r.dtype), mask=mask)

    @triton.jit
    def _vit_gelu_quant_kernel(x_ptr, q_ptr, s_ptr, M, stride_xm, stride_qm, K: tl.constexpr, BLOCK_K: tl.constexpr, ONE_PASS: tl.constexpr):
        pid = tl.program_id(0)
        row_q = q_ptr + pid * stride_qm
        if pid >= M:
            tl.store(s_ptr + pid, 1.0)
            zeros = tl.zeros([BLOCK_K], dtype=tl.float8e4nv)
            if ONE_PASS:
                for k0 in tl.static_range(0, K, BLOCK_K):
                    offs = k0 + tl.arange(0, BLOCK_K)
                    tl.store(row_q + offs, zeros, mask=offs < K)
            else:
                for k0 in range(0, K, BLOCK_K):
                    offs = k0 + tl.arange(0, BLOCK_K)
                    tl.store(row_q + offs, zeros, mask=offs < K)
            return
        row_x = x_ptr + pid * stride_xm
        if ONE_PASS:
            offs = tl.arange(0, BLOCK_K)
            mask = offs < K
            x = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
            u = 0.7978845608028654 * (x + 0.044715 * x * x * x)
            e = tl.exp(-2.0 * tl.abs(u))
            g = 0.5 * x * (1.0 + tl.where(u >= 0.0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e)))
            scale = tl.maximum(tl.max(tl.abs(g), axis=0) / 448.0, 1e-6)
            tl.store(s_ptr + pid, scale)
            tl.store(row_q + offs, tl.minimum(tl.maximum(g / scale, -448.0), 448.0).to(tl.float8e4nv), mask=mask)
            return
        vec_max = tl.zeros([BLOCK_K], dtype=tl.float32)
        for pass_idx in tl.static_range(0, 2):
            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                x = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
                u = 0.7978845608028654 * (x + 0.044715 * x * x * x)
                e = tl.exp(-2.0 * tl.abs(u))
                g = 0.5 * x * (1.0 + tl.where(u >= 0.0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e)))
                if pass_idx == 0:
                    vec_max = tl.maximum(vec_max, tl.abs(g))
                else:
                    tl.store(row_q + offs, tl.minimum(tl.maximum(g / scale, -448.0), 448.0).to(tl.float8e4nv), mask=mask)
            if pass_idx == 0:
                scale = tl.maximum(tl.max(vec_max, axis=0) / 448.0, 1e-6)
                tl.store(s_ptr + pid, scale)

    @triton.jit
    def _vit_unpad_quant_fp8_kernel(
        attn_ptr, q_ptr, s_ptr, M, stride_as, stride_ah, stride_qm,
        NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        h_offs, d_offs = tl.arange(0, BLOCK_H)[:, None], tl.arange(0, BLOCK_D)[None, :]
        mask, out_offs = (h_offs < NUM_HEADS) & (d_offs < HEAD_DIM), h_offs * HEAD_DIM + d_offs
        if pid >= M:
            tl.store(s_ptr + pid, 1.0)
            tl.store(q_ptr + pid * stride_qm + out_offs, tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float8e4nv), mask=mask)
            return
        x = tl.load(attn_ptr + pid * stride_as + h_offs * stride_ah + d_offs, mask=mask, other=0.0).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x)) / 448.0, 1e-6)
        tl.store(s_ptr + pid, scale)
        tl.store(q_ptr + pid * stride_qm + out_offs, tl.minimum(tl.maximum(x / scale, -448.0), 448.0).to(tl.float8e4nv), mask=mask)


def _triton_per_token_quant_fp8(x: torch.Tensor, m_pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = int(x.shape[0]), int(x.shape[1])
    x_fp8, scale_a = torch.empty((m_pad, k), dtype=torch.float8_e4m3fn, device=x.device), torch.empty((m_pad, 1), dtype=torch.float32, device=x.device)
    _vit_per_token_quant_fp8_kernel[(m_pad,)](x, x_fp8, scale_a, m, x.stride(0), x_fp8.stride(0), K=k, BLOCK_K=1024, num_warps=4)
    return x_fp8, scale_a


def _launch_vit_layernorm(
    x_or_res: torch.Tensor, delta: Optional[torch.Tensor], weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor], eps: float, m_pad: Optional[int], quant_fp8: bool,
) -> tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    m, k, has_res = int(x_or_res.shape[0]), int(x_or_res.shape[1]), delta is not None
    grid_m = (((m + 15) // 16) * 16 if m_pad is None else m_pad) if quant_fp8 else m
    if m == 0:
        out_res = torch.empty_like(x_or_res) if has_res else None
        if quant_fp8:
            return out_res, torch.empty((0, k), dtype=torch.float8_e4m3fn, device=x_or_res.device), torch.empty((0, 1), dtype=torch.float32, device=x_or_res.device)
        return out_res, torch.empty_like(x_or_res), None
    if triton is not None and x_or_res.is_cuda and weight is not None and k <= 2048 and (not has_res or (delta.is_cuda and x_or_res.dtype == delta.dtype)):
        r_in = x_or_res if x_or_res.stride(-1) == 1 else x_or_res.contiguous()
        d_in = (delta if delta.stride(-1) == 1 else delta.contiguous()) if has_res else r_in
        w_in = weight if weight.is_contiguous() else weight.contiguous()
        b_in = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else w_in
        out_res = torch.empty((m, k), dtype=r_in.dtype, device=r_in.device) if has_res else r_in
        out_buf = torch.empty((grid_m, k), dtype=torch.float8_e4m3fn if quant_fp8 else r_in.dtype, device=r_in.device)
        scale_a = torch.empty((grid_m, 1), dtype=torch.float32, device=r_in.device) if quant_fp8 else r_in
        _vit_layernorm_kernel[(grid_m,)](
            r_in, d_in, out_res, w_in, b_in, out_buf, scale_a, m, r_in.stride(0), d_in.stride(0), out_res.stride(0), out_buf.stride(0),
            float(eps), K=k, BLOCK_K=max(16, triton.next_power_of_2(k)), HAS_BIAS=(bias is not None), HAS_RESIDUAL=has_res, QUANT_FP8=quant_fp8, num_warps=4,
        )
        return (out_res if has_res else None), out_buf, (scale_a if quant_fp8 else None)
    out_res = (x_or_res + delta) if has_res else None
    y = F.layer_norm(out_res if has_res else x_or_res, (k,), weight, bias, eps)
    return (out_res, *_triton_per_token_quant_fp8(y, grid_m)) if quant_fp8 else (out_res, y, None)


def fused_vit_layernorm_quant_fp8(x: torch.Tensor, weight: Optional[torch.Tensor], bias: Optional[torch.Tensor], eps: float, m_pad: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_vit_layernorm(x, None, weight, bias, eps, m_pad, True)[1:]  # type: ignore[return-value]


def fused_vit_res_layernorm_quant_fp8(residual: torch.Tensor, delta: torch.Tensor, weight: Optional[torch.Tensor], bias: Optional[torch.Tensor], eps: float, m_pad: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_vit_layernorm(residual, delta, weight, bias, eps, m_pad, True)  # type: ignore[return-value]


def fused_vit_res_layernorm_bf16(residual: torch.Tensor, delta: torch.Tensor, weight: Optional[torch.Tensor], bias: Optional[torch.Tensor], eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_vit_layernorm(residual, delta, weight, bias, eps, None, False)[:2]  # type: ignore[return-value]


def fused_vit_gelu_quant_fp8(x: torch.Tensor, m_pad: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = int(x.shape[0]), int(x.shape[1])
    m_pad = ((m + 15) // 16) * 16 if m_pad is None else m_pad
    if m == 0:
        return torch.empty((0, k), dtype=torch.float8_e4m3fn, device=x.device), torch.empty((0, 1), dtype=torch.float32, device=x.device)
    if triton is not None and x.is_cuda:
        x_in = x if x.stride(-1) == 1 else x.contiguous()
        x_fp8, scale_a = torch.empty((m_pad, k), dtype=torch.float8_e4m3fn, device=x.device), torch.empty((m_pad, 1), dtype=torch.float32, device=x.device)
        one_pass = k <= 2048
        _vit_gelu_quant_kernel[(m_pad,)](x_in, x_fp8, scale_a, m, x_in.stride(0), x_fp8.stride(0), K=k, BLOCK_K=(max(16, triton.next_power_of_2(k)) if one_pass else 2048), ONE_PASS=one_pass, num_warps=4)
        return x_fp8, scale_a
    return _triton_per_token_quant_fp8(F.gelu(x, approximate="tanh"), m_pad)


def fused_vit_unpad_quant_fp8(attn_out: torch.Tensor, head_dim: int, m_pad: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
    m, num_heads = int(attn_out.shape[0]), int(attn_out.shape[1])
    k, m_pad = num_heads * head_dim, (((m + 15) // 16) * 16 if m_pad is None else m_pad)
    if m == 0:
        return torch.empty((0, k), dtype=torch.float8_e4m3fn, device=attn_out.device), torch.empty((0, 1), dtype=torch.float32, device=attn_out.device)
    if triton is not None and attn_out.is_cuda and attn_out.stride(-1) == 1:
        bh, bd = max(1, triton.next_power_of_2(num_heads)), max(1, triton.next_power_of_2(head_dim))
        if bh * bd <= 2048:
            x_fp8, scale_a = torch.empty((m_pad, k), dtype=torch.float8_e4m3fn, device=attn_out.device), torch.empty((m_pad, 1), dtype=torch.float32, device=attn_out.device)
            _vit_unpad_quant_fp8_kernel[(m_pad,)](attn_out, x_fp8, scale_a, m, attn_out.stride(0), attn_out.stride(1), x_fp8.stride(0), NUM_HEADS=num_heads, HEAD_DIM=head_dim, BLOCK_H=bh, BLOCK_D=bd, num_warps=4)
            return x_fp8, scale_a
    return _triton_per_token_quant_fp8((attn_out[..., :head_dim] if attn_out.shape[-1] > head_dim else attn_out).reshape(m, k).contiguous(), m_pad)


def _prep_vit_qkv_rope_inputs(qkv_raw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, num_heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = int(qkv_raw.shape[0])
    qkv = qkv_raw.view(seq_len, 3, num_heads, head_dim)
    qkv = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
    c, s = cos.reshape(seq_len, head_dim), sin.reshape(seq_len, head_dim)
    return (
        qkv,
        c if (c.dtype == qkv.dtype and c.stride(-1) == 1) else c.to(dtype=qkv.dtype).contiguous(),
        s if (s.dtype == qkv.dtype and s.stride(-1) == 1) else s.to(dtype=qkv.dtype).contiguous(),
    )


def _fused_vit_qkv_rope_nhd_split(qkv_raw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, num_heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len, (qkv, cos2, sin2) = int(qkv_raw.shape[0]), _prep_vit_qkv_rope_inputs(qkv_raw, cos, sin, num_heads, head_dim)
    if triton is not None and qkv.is_cuda and not qkv.requires_grad and seq_len > 0 and head_dim % 2 == 0:
        half_dim = head_dim // 2
        bh, bhalf = triton.next_power_of_2(num_heads), triton.next_power_of_2(half_dim)
        if bh * bhalf <= 2048:
            qo, ko, vo = (torch.empty((seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device) for _ in range(3))
            _vit_qkv_rope_nhd_split_kernel[(min(seq_len, 1024),)](
                qkv, cos2, sin2, qo, ko, vo, seq_len, qkv.stride(0), qkv.stride(1), qkv.stride(2), cos2.stride(0), qo.stride(0), qo.stride(1),
                NUM_HEADS=num_heads, HALF_DIM=half_dim, BLOCK_H=bh, BLOCK_HALF=bhalf, num_warps=8 if bh * bhalf >= 512 else 4,
            )
            return qo, ko, vo
    q, k, v = qkv.permute(1, 0, 2, 3).unbind(0)
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
    return q.contiguous(), k.contiguous(), v.contiguous()


def _fused_vit_qkv_rope_pad_launch(
    qkv_raw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, num_heads: int, head_dim: int, head_dim_pad: int, quantize_fp8: bool,
) -> tuple[torch.Tensor, Any]:
    seq_len, (qkv, cos2, sin2) = int(qkv_raw.shape[0]), _prep_vit_qkv_rope_inputs(qkv_raw, cos, sin, num_heads, head_dim)
    if triton is not None and qkv.is_cuda and not qkv.requires_grad and seq_len > 0 and head_dim % 2 == 0:
        half_dim, pad_count = head_dim // 2, head_dim_pad - head_dim
        bh, bhalf = triton.next_power_of_2(num_heads), triton.next_power_of_2(half_dim)
        if bh * bhalf <= 2048:
            out = torch.empty((seq_len, 3, num_heads, head_dim_pad), dtype=torch.float8_e4m3fn if quantize_fp8 else qkv.dtype, device=qkv.device)
            bpad, nw = (max(1, triton.next_power_of_2(pad_count)) if pad_count > 0 else 1), (8 if bh * bhalf >= 512 else 4)
            if quantize_fp8:
                amax_buf = _get_vit_amax_buffer(qkv.device)
                _vit_qkv_rope_amax_turbo_kernel[(min(seq_len, 312),)](
                    qkv, cos2, sin2, amax_buf, seq_len, qkv.stride(0), qkv.stride(1), qkv.stride(2), cos2.stride(0),
                    NUM_HEADS=num_heads, HALF_DIM=half_dim, BLOCK_H=bh, BLOCK_HALF=bhalf, num_warps=nw,
                )
                amax_cpu, gpu_ev, d2h_ev, copy_stream = _get_vit_amax_async_state(qkv.device)
                gpu_ev.record(torch.cuda.current_stream(qkv.device))
            else:
                amax_buf = _get_vit_amax_buffer(qkv.device, zero_init=False)
            _vit_qkv_rope_pad_turbo_kernel[(min(seq_len, 1024),)](
                qkv, cos2, sin2, amax_buf, out, seq_len, qkv.stride(0), qkv.stride(1), qkv.stride(2), cos2.stride(0), out.stride(0), out.stride(1), out.stride(2),
                NUM_HEADS=num_heads, HALF_DIM=half_dim, HEAD_DIM=head_dim, HEAD_DIM_PAD=head_dim_pad, BLOCK_H=bh, BLOCK_HALF=bhalf, BLOCK_PAD=bpad, QUANT_FP8=quantize_fp8, num_warps=nw,
            )
            if not quantize_fp8:
                return out, (1.0, 1.0, 1.0)
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(gpu_ev)
                amax_cpu.copy_(amax_buf, non_blocking=True)
                d2h_ev.record(copy_stream)
            return out, lambda: (d2h_ev.synchronize(), tuple(max(float(v) / 448.0, 1e-6) for v in amax_cpu.tolist()))[1]
    q, k, v = qkv.permute(1, 0, 2, 3).unbind(0)
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
    qkv_3 = torch.stack((q, k, v), dim=1)
    qkv_pad = F.pad(qkv_3, (0, head_dim_pad - head_dim)) if head_dim_pad > head_dim else qkv_3
    if not quantize_fp8:
        return qkv_pad, (1.0, 1.0, 1.0)
    sq, sk, sv = [float(x) for x in (qkv_3.detach().float().abs().amax(dim=(0, 2, 3)) / 448.0).clamp(min=1e-6).tolist()]
    inv_s = torch.tensor([1.0 / sq, 1.0 / sk, 1.0 / sv], dtype=torch.float32, device=qkv.device).view(1, 3, 1, 1)
    return (qkv_pad.float() * inv_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), (sq, sk, sv)


def _fused_vit_qkv_rope_pad(qkv_raw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, num_heads: int, head_dim: int, head_dim_pad: int, quantize_fp8: bool) -> tuple[torch.Tensor, float, float, float]:
    out, scales = _fused_vit_qkv_rope_pad_launch(qkv_raw, cos, sin, num_heads, head_dim, head_dim_pad, quantize_fp8)
    sq, sk, sv = scales() if callable(scales) else scales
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
flash_attn_varlen_func = None
try:
    if can_use_flash_attn():
        from flash_attn import flash_attn_varlen_func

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
        and type(mod) is _VitScaledMmLinear
        and bool(mod.per_token)
        and int(mod._pad_in) == 0
        and int(mod.in_features) == expected_in
    )


class Qwen3_5MoeVisionMLP(nn.Module):
    _is_gelu_pytorch_tanh: bool = False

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
            self._is_gelu_pytorch_tanh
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


def _is_vit_triton_ln(norm: nn.Module, dim: int) -> bool:
    return (
        triton is not None and type(norm) is nn.LayerNorm and norm.elementwise_affine
        and tuple(norm.normalized_shape) == (dim,) and dim <= 2048
    )


class Qwen3_5MoeVisionAttention(nn.Module):
    _layer_idx: int = 0
    _trtllm_bf16_failed: bool = False

    def __init__(self, config: Qwen3_5MoeVisionConfig) -> None:
        super().__init__()
        self.dim, self.num_heads = config.hidden_size, config.num_heads
        self.head_dim, self.num_key_value_groups = self.dim // self.num_heads, 1
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling, self.config, self.attention_dropout, self.is_causal = self.head_dim**-0.5, config, 0.0, False
        self._layer_idx, self._trtllm_bf16_failed = 0, False

    def forward(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None, position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None, uniform_bs_seq: tuple[int, int] | None = None,
        qkv_fp8: tuple[torch.Tensor, torch.Tensor] | None = None, **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        qkv_raw = self.qkv.forward_quantized(qkv_fp8[0], qkv_fp8[1], seq_length, out_dtype=hidden_states.dtype) if (qkv_fp8 is not None and _vit_can_fuse_quant_linear(self.qkv, self.dim)) else self.qkv(hidden_states)
        cos, sin = position_embeddings
        seq_lens, frame_lens = kwargs.pop("seq_lens", None), kwargs.pop("frame_lens", None)
        kwargs.pop("cu_seqlens_cpu", None)
        if max_seqlen is None:
            max_seqlen = int(uniform_bs_seq[1]) if uniform_bs_seq is not None else (int(max(frame_lens)) if frame_lens else None)

        attn_backend, capturing = _resolve_vit_attn_backend(self, device=hidden_states.device), torch.cuda.is_current_stream_capturing()
        if (
            attn_backend in ("trtllm_bf16", "trtllm_fp8") and trtllm_fmha_v2_prefill is not None
            and hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and not hidden_states.requires_grad and 32 <= self.head_dim <= 128 and self.head_dim % 2 == 0 and seq_length > 0
        ):
            is_fp8_attn = attn_backend == "trtllm_fp8"
            if is_fp8_attn and capturing:
                raise RuntimeError("[ViT] trtllm_fp8 uses D2H amax sync + host scales and cannot run inside CUDA graph capture")
            if seq_lens is None:
                seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int32)
            if max_seqlen is None:
                max_seqlen = int(seq_lens.max().item())
            batch_size, max_q_len = int(seq_lens.numel()), max(int(max_seqlen), _TRTLLM_FMHA_V2_MIN_SEQ_LEN)
            ws = _get_vit_trtllm_workspace(hidden_states.device, batch_size, max_q_len, self.num_heads)
            if ws is not None:
                head_pad = ((self.head_dim + 15) // 16 * 16) - self.head_dim
                qkv_in, scales_or_fn = _fused_vit_qkv_rope_pad_launch(qkv_raw, cos, sin, self.num_heads, self.head_dim, self.head_dim + head_pad, quantize_fp8=is_fp8_attn)
                cu_i32 = cu_seqlens if cu_seqlens.dtype == torch.int32 else cu_seqlens.to(torch.int32)
                sq, sk, sv = scales_or_fn() if callable(scales_or_fn) else scales_or_fn
                attn_out: Optional[torch.Tensor] = None
                try:
                    attn_out = trtllm_fmha_v2_prefill(
                        qkv=qkv_in, input_layout="PACKED_QKV", workspace_buffer=ws, seq_lens=seq_lens,
                        max_q_len=max_q_len, max_kv_len=max_q_len, bmm1_scale=float(self.scaling) * sq * sk, bmm2_scale=sv,
                        batch_size=batch_size, cum_seq_lens_q=cu_i32, cum_seq_lens_kv=cu_i32, out_dtype=hidden_states.dtype, mask_mode="padding",
                    )
                except Exception as exc:
                    if is_fp8_attn or capturing:
                        raise
                    self._trtllm_bf16_failed = True
                    logging.warning("[ViT] trtllm BF16 fallback to NHD RoPE+SDPA: %s", exc)
                if attn_out is not None:
                    if not attn_out.requires_grad and attn_out.stride(-1) == 1 and _vit_can_fuse_quant_linear(self.proj, self.dim):
                        p_fp8, p_s = fused_vit_unpad_quant_fp8(attn_out, self.head_dim, ((seq_length + 15) // 16) * 16)
                        return self.proj.forward_quantized(p_fp8, p_s, seq_length, out_dtype=hidden_states.dtype)
                    return self.proj((attn_out[..., : self.head_dim] if head_pad > 0 else attn_out).reshape(seq_length, -1).contiguous())

        if hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16) and not hidden_states.requires_grad and self.head_dim % 2 == 0 and seq_length > 0:
            query_states, key_states, value_states = _fused_vit_qkv_rope_nhd_split(qkv_raw, cos, sin, self.num_heads, self.head_dim)
        else:
            query_states, key_states, value_states = qkv_raw.reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        if uniform_bs_seq is not None and hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16):
            bs_img, seq_len_img = uniform_bs_seq
            q, k, v = [t.view(bs_img, seq_len_img, self.num_heads, self.head_dim).transpose(1, 2) for t in (query_states, key_states, value_states)]
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]):
                attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=self.scaling)
            return self.proj(attn_output.transpose(1, 2).reshape(seq_length, -1).contiguous())

        if self.config._attn_implementation == "flash_attention_2" and flash_attn_varlen_func is not None and hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16):
            if max_seqlen is None:
                max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
            attn_output = flash_attn_varlen_func(query_states.contiguous(), key_states.contiguous(), value_states.contiguous(), cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=False, softmax_scale=self.scaling)
            return self.proj(attn_output.reshape(seq_length, -1).contiguous())

        query_states, key_states, value_states = [t.transpose(0, 1).unsqueeze(0) for t in (query_states, key_states, value_states)]
        try:
            attention_interface: Callable = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        except KeyError:
            attention_interface = eager_attention_forward
        drop = 0.0 if not self.training else self.attention_dropout
        if self.config._attn_implementation == "flash_attention_2":
            if max_seqlen is None:
                max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
            attn_output, _ = attention_interface(
                self, query_states, key_states, value_states, attention_mask=None, scaling=self.scaling, dropout=drop,
                cu_seq_lens_q=cu_seqlens, cu_seq_lens_k=cu_seqlens, max_length_q=max_seqlen, max_length_k=max_seqlen, is_causal=False, **kwargs,
            )
        else:
            split_lens = list(frame_lens) if frame_lens is not None else (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
            attn_output = torch.cat(
                [attention_interface(self, q, k, v, attention_mask=None, scaling=self.scaling, dropout=drop, is_causal=False, **kwargs)[0]
                 for q, k, v in zip(*[torch.split(t, split_lens, dim=2) for t in (query_states, key_states, value_states)])], dim=1,
            )
        return self.proj(attn_output.reshape(seq_length, -1).contiguous())


class Qwen3_5MoeVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6), nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn, self.mlp = Qwen3_5MoeVisionAttention(config=config), Qwen3_5MoeVisionMLP(config=config)

    def forward(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None, position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        residual: torch.Tensor | None = None, return_residual: bool = False, **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if hidden_states.is_cuda and not hidden_states.requires_grad and hidden_states.dim() == 2 and hidden_states.shape[0] > 0 and triton is not None:
            m_pad = ((int(hidden_states.shape[0]) + 15) // 16) * 16
            if _vit_can_fuse_quant_linear(self.attn.qkv, self.attn.dim) and _is_vit_triton_ln(self.norm1, self.attn.dim):
                if residual is not None:
                    hidden_states, n1_fp8, n1_s = fused_vit_res_layernorm_quant_fp8(residual, hidden_states, self.norm1.weight, self.norm1.bias, self.norm1.eps, m_pad=m_pad)
                else:
                    n1_fp8, n1_s = fused_vit_layernorm_quant_fp8(hidden_states, self.norm1.weight, self.norm1.bias, self.norm1.eps, m_pad=m_pad)
                attn_out = self.attn(hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb, position_embeddings=position_embeddings, qkv_fp8=(n1_fp8, n1_s), **kwargs)
            else:
                if residual is not None and _is_vit_triton_ln(self.norm1, self.attn.dim):
                    hidden_states, n1_bf16 = fused_vit_res_layernorm_bf16(residual, hidden_states, self.norm1.weight, self.norm1.bias, self.norm1.eps)
                else:
                    if residual is not None:
                        hidden_states = residual + hidden_states
                    n1_bf16 = self.norm1(hidden_states)
                attn_out = self.attn(n1_bf16, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb, position_embeddings=position_embeddings, **kwargs)

            if _vit_can_fuse_quant_linear(self.mlp.linear_fc1, self.mlp.hidden_size) and _is_vit_triton_ln(self.norm2, self.mlp.hidden_size):
                hidden_states, n2_fp8, n2_s = fused_vit_res_layernorm_quant_fp8(hidden_states, attn_out, self.norm2.weight, self.norm2.bias, self.norm2.eps, m_pad=m_pad)
                mlp_out = self.mlp(hidden_states, fc1_fp8=(n2_fp8, n2_s))
            else:
                if _is_vit_triton_ln(self.norm2, self.mlp.hidden_size):
                    hidden_states, n2_bf16 = fused_vit_res_layernorm_bf16(hidden_states, attn_out, self.norm2.weight, self.norm2.bias, self.norm2.eps)
                else:
                    hidden_states = hidden_states + attn_out
                    n2_bf16 = self.norm2(hidden_states)
                mlp_out = self.mlp(n2_bf16)
            return (mlp_out, hidden_states) if return_residual else (hidden_states + mlp_out)

        if residual is not None:
            hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb, position_embeddings=position_embeddings, **kwargs)
        mlp_out = self.mlp(self.norm2(hidden_states))
        return (mlp_out, hidden_states) if return_residual else (hidden_states + mlp_out)


class _VitScaledMmLinear(nn.Module):
    """16-aligned SM90 FP8 linear via native ATen torch._scaled_mm."""
    _scaled_mm_bias_supported: bool = True

    def __init__(self, orig: nn.Linear, per_token: bool = True) -> None:
        super().__init__()
        self._scaled_mm_bias_supported, self.per_token = True, per_token
        out_f, in_f = orig.weight.shape
        in_pad, out_pad = ((in_f + 15) // 16) * 16, ((out_f + 15) // 16) * 16
        self.in_features, self.out_features, self.in_pad, self.out_pad = in_f, out_f, in_pad, out_pad
        self._pad_in, self._pad_out = in_pad - in_f, out_pad - out_f
        w_f32 = (F.pad(orig.weight.data, (0, self._pad_in, 0, self._pad_out)) if (self._pad_in or self._pad_out) else orig.weight.data).to(torch.float32)
        s_w = ((w_f32.abs().amax(dim=1, keepdim=True) if per_token else w_f32.abs().amax()) / 448.0).clamp(min=1e-8)
        self.register_buffer("weight_fp8", (w_f32 / s_w).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous())
        self.register_buffer("weight_scale", (s_w.reshape(1, out_pad) if per_token else s_w.reshape(1)).contiguous())
        if orig.bias is not None:
            b = orig.bias.data.to(torch.bfloat16).contiguous()
            self.register_buffer("bias", b)
            self.register_buffer("bias_pad", F.pad(b, (0, self._pad_out)).contiguous() if self._pad_out else None)
        else:
            self.register_buffer("bias", None)
            self.register_buffer("bias_pad", None)
        self.train(orig.training)

    def _scaled_mm_cuda(self, x_fp8: torch.Tensor, scale_a: torch.Tensor, m: int, out_dtype: torch.dtype) -> torch.Tensor:
        mm_kw = {"scale_a": scale_a, "scale_b": self.weight_scale, "out_dtype": out_dtype, "use_fast_accum": True}
        if self.bias is not None and self._scaled_mm_bias_supported:
            bias_in = (self.bias_pad if self.bias_pad is not None else F.pad(self.bias, (0, self._pad_out)).contiguous()) if self._pad_out else self.bias
        else:
            bias_in = None
        if bias_in is not None and bias_in.dtype != out_dtype:
            bias_in = bias_in.to(out_dtype)
        bias_applied = False
        if bias_in is not None:
            try:
                y, bias_applied = torch._scaled_mm(x_fp8, self.weight_fp8.t(), bias=bias_in, **mm_kw), True
            except (RuntimeError, TypeError):
                self._scaled_mm_bias_supported = False
                y = torch._scaled_mm(x_fp8, self.weight_fp8.t(), **mm_kw)
        else:
            y = torch._scaled_mm(x_fp8, self.weight_fp8.t(), **mm_kw)
        y = y[:m, : self.out_features] if self._pad_out else y[:m]
        if not bias_applied and self.bias is not None:
            y = y + (self.bias if self.bias.dtype == y.dtype else self.bias.to(y.dtype))
        return y

    def forward_quantized(self, x_fp8: torch.Tensor, scale_a: torch.Tensor, m: int, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if m == 0:
            return x_fp8.new_empty((0, self.out_features), dtype=out_dtype)
        if x_fp8.is_cuda:
            return _VitScaledMmLinear._scaled_mm_cuda(self, x_fp8, scale_a, m, out_dtype if out_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16)
        w_s = self.weight_scale[:, : self.out_features] if self.per_token else self.weight_scale
        w_deq = self.weight_fp8[: self.out_features, : self.in_pad].to(torch.float32) * (w_s.t() if self.per_token else w_s)
        y = torch.matmul(x_fp8[:m].to(torch.float32) * (scale_a[:m] if self.per_token else scale_a), w_deq.t()).to(out_dtype if out_dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.bfloat16)
        return y + (self.bias if self.bias.dtype == y.dtype else self.bias.to(y.dtype)) if self.bias is not None else y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape, x2 = x.shape, (x if x.dim() == 2 else x.reshape(-1, self.in_features))
        m = x2.shape[0]
        if m == 0:
            return x.new_empty((*orig_shape[:-1], self.out_features))
        x2 = F.pad(x2, (0, self._pad_in)) if self._pad_in else (x2 if x2.is_contiguous() else x2.contiguous())
        m_pad = ((m + 15) // 16) * 16
        if triton is not None and self.per_token and x2.is_cuda:
            x_fp8, scale_a = _triton_per_token_quant_fp8(x2, m_pad)
        else:
            x_f32 = F.pad(x2, (0, 0, 0, (-m) % 16)).float()
            scale_a = (x_f32.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-6) if self.per_token else (x_f32.abs().amax() / 448.0).clamp(min=1e-6).reshape(1)
            x_fp8 = (x_f32 / scale_a).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        y = _VitScaledMmLinear._scaled_mm_cuda(self, x_fp8, scale_a, m, x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16) if x_fp8.is_cuda else self.forward_quantized(x_fp8, scale_a, m, out_dtype=x.dtype)
        return y if len(orig_shape) == 2 else y.reshape(*orig_shape[:-1], self.out_features)


def _apply_vit_fp8_linears(model: nn.Module, *, skip_layers: frozenset[int] = _VIT_FP8_LINEAR_SKIP_LAYERS, skip_merger: bool = True) -> dict[str, int]:
    quant_blocks = skipped_blocks = 0
    with torch.no_grad():
        for _vi, blk in enumerate(model.blocks):
            if _vi in skip_layers:
                skipped_blocks += 1
                continue
            quant_blocks += 1
            blk.mlp.linear_fc1, blk.mlp.linear_fc2 = _VitScaledMmLinear(blk.mlp.linear_fc1), _VitScaledMmLinear(blk.mlp.linear_fc2)
            blk.attn.qkv, blk.attn.proj = _VitScaledMmLinear(blk.attn.qkv), _VitScaledMmLinear(blk.attn.proj)
        if not skip_merger:
            model.merger.linear_fc1, model.merger.linear_fc2 = _VitScaledMmLinear(model.merger.linear_fc1), _VitScaledMmLinear(model.merger.linear_fc2)
    return {"quant_blocks": quant_blocks, "skipped_blocks": skipped_blocks, "merger_quantized": int(not skip_merger)}


class Qwen3_5MoeVisionModel(PreTrainedModel):
    _supports_flash_attn = True
    _supports_sdpa = True
    config: Qwen3_5MoeVisionConfig
    _geom_cache: Optional[dict] = None
    _vit_runtime_opts_done: bool = False
    _no_split_modules = ["Qwen3_5MoeVisionBlock"]
    _can_record_outputs = {
        "hidden_states": Qwen3_5MoeVisionBlock,
        "attentions": Qwen3_5MoeVisionAttention,
    }

    def __init__(self, config, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        self._geom_cache = None
        self._vit_runtime_opts_done = False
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

    def fast_pos_embed_interpolate(self, grid_thw, grid_thw_list: Optional[list[list[int]]] = None):
        if grid_thw_list is None:
            grid_thw_list = grid_thw.tolist()
        weight = self.pos_embed.weight
        device, wtype = weight.device, weight.dtype
        if not grid_thw_list:
            return weight.new_empty((0, weight.shape[1]))
        num_side, merge_size = self.num_grid_per_side, self.config.spatial_merge_size
        hw_cache, idx_chunks, weight_chunks, grid_ts, grid_hs, grid_ws = {}, [[], [], [], []], [[], [], [], []], [], [], []
        for t, h, w in grid_thw_list:
            t_i, h_i, w_i = int(t), int(h), int(w)
            grid_ts.append(t_i)
            grid_hs.append(h_i)
            grid_ws.append(w_i)
            cached_hw = hw_cache[(h_i, w_i)] if (h_i, w_i) in hw_cache else None
            if cached_hw is None:
                hi, wi = torch.linspace(0, num_side - 1, h_i, device=device, dtype=torch.float32), torch.linspace(0, num_side - 1, w_i, device=device, dtype=torch.float32)
                hf, wf = hi.to(torch.int64), wi.to(torch.int64)
                hc, wc_i = (hf + 1).clamp(max=num_side - 1), (wf + 1).clamp(max=num_side - 1)
                dh, dw = (hi - hf.to(torch.float32))[:, None], (wi - wf.to(torch.float32))[None, :]
                bh, bhc, wfr, wcr = hf[:, None] * num_side, hc[:, None] * num_side, wf[None, :], wc_i[None, :]
                cached_hw = (
                    ((bh + wfr).reshape(-1), (bh + wcr).reshape(-1), (bhc + wfr).reshape(-1), (bhc + wcr).reshape(-1)),
                    tuple((x * y).to(dtype=wtype).reshape(-1) for x in (1.0 - dh, dh) for y in (1.0 - dw, dw)),
                )
                hw_cache[(h_i, w_i)] = cached_hw
            for i in range(4):
                idx_chunks[i].append(cached_hw[0][i])
                weight_chunks[i].append(cached_hw[1][i])
        join = (lambda xs: xs[0]) if len(grid_thw_list) == 1 else (lambda xs: torch.cat(xs, dim=0))
        pos_embeds = self.pos_embed(torch.stack([join(ic) for ic in idx_chunks], dim=0)) * torch.stack([join(wc) for wc in weight_chunks], dim=0)[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
        t0, h0, w0 = grid_ts[0], grid_hs[0], grid_ws[0]
        if all(t == t0 and h == h0 and w == w0 for t, h, w in zip(grid_ts, grid_hs, grid_ws)):
            n_img = len(grid_ts)
            pe_u = patch_pos_embeds.view(n_img, 1, h0, w0, -1)
            if t0 > 1:
                pe_u = pe_u.expand(n_img, t0, h0, w0, -1)
            return pe_u.reshape(n_img * t0, h0 // merge_size, merge_size, w0 // merge_size, merge_size, -1).permute(0, 1, 3, 2, 4, 5).reshape(-1, pe_u.shape[-1])
        return torch.cat([
            (pe.repeat(t, 1) if t > 1 else pe).view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1).permute(0, 1, 3, 2, 4, 5).flatten(0, 4)
            for pe, t, h, w in zip(patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)]), grid_ts, grid_hs, grid_ws)
        ], dim=0)

    def _resolve_vit_geometry(self, grid_thw: torch.Tensor, grid_thw_list: Optional[list[list[int]]], *, seq_len: int, device: torch.device, target_dtype: torch.dtype, requires_grad: bool):
        if grid_thw_list is None:
            grid_thw_list = grid_thw.tolist()
        grid_thw_tuple = tuple((int(t), int(h), int(w)) for t, h, w in grid_thw_list)
        use_cache = not self.training and not requires_grad and not torch.jit.is_tracing()
        cache = (self._geom_cache if self._geom_cache is not None else {}) if use_cache else None
        if use_cache and self._geom_cache is None:
            self._geom_cache = cache
        ck = (grid_thw_tuple, seq_len, str(device), str(target_dtype), int(self.pos_embed.weight.data_ptr()), int(self.rotary_pos_emb.inv_freq.data_ptr())) if use_cache else None
        if cache is not None and ck in cache:
            return (grid_thw_tuple, *cache[ck])

        def _compute_geom():
            pos_embeds = self.fast_pos_embed_interpolate(grid_thw, grid_thw_list=grid_thw_list)
            rot = self.rot_pos_emb(grid_thw, grid_thw_list=grid_thw_list).reshape(seq_len, -1)
            emb = torch.cat((rot, rot), dim=-1)
            cos_u, sin_u = emb.cos().to(target_dtype).unsqueeze(-2).contiguous(), emb.sin().to(target_dtype).unsqueeze(-2).contiguous()
            frame_lens = [int(h) * int(w) for t, h, w in grid_thw_tuple for _ in range(int(t))]
            cu_dtype = grid_thw.dtype if torch.jit.is_tracing() else torch.int32
            cu_cpu = torch.tensor([0] + frame_lens, device="cpu", dtype=torch.int32).cumsum(dim=0, dtype=torch.int32)
            cu_dev = cu_cpu if (device.type == "cpu" and cu_dtype == torch.int32) else cu_cpu.to(device=device, dtype=cu_dtype)
            entry = (pos_embeds, cos_u, sin_u, cu_dev, torch.tensor(frame_lens, device=device, dtype=torch.int32), max(frame_lens) if frame_lens else 0, (len(frame_lens), frame_lens[0]) if frame_lens and all(x == frame_lens[0] for x in frame_lens) else None, tuple(frame_lens), cu_cpu)
            return tuple(t.clone() if torch.Tensor in type(t).__mro__ and t.is_inference() else t for t in entry) if use_cache else entry

        if use_cache:
            with torch.inference_mode(False), torch.no_grad():
                geom_entry = _compute_geom()
            if len(cache) >= 64:
                cache.pop(next(iter(cache)))
            cache[ck] = geom_entry
        else:
            geom_entry = _compute_geom()
        return (grid_thw_tuple, *geom_entry)

    def _forward_cuda_body(
        self, hidden_states: torch.Tensor, *, pos_embeds: torch.Tensor, cos_unsq: torch.Tensor, sin_unsq: torch.Tensor,
        cu_seqlens: torch.Tensor, seq_lens: torch.Tensor, max_seqlen: int, uniform_bs_seq: Optional[tuple[int, int]],
        frame_lens: tuple[int, ...], cu_seqlens_cpu: torch.Tensor, seq_len: int, extra_kwargs: Optional[dict[str, Any]] = None,
    ) -> BaseModelOutputWithPooling:
        hidden_states = (self.patch_embed(hidden_states) + pos_embeds).reshape(seq_len, -1)
        fwd_kw = dict(extra_kwargs) if extra_kwargs else {}
        common = dict(cu_seqlens=cu_seqlens, position_embeddings=(cos_unsq, sin_unsq), max_seqlen=max_seqlen, uniform_bs_seq=uniform_bs_seq, seq_lens=seq_lens, frame_lens=frame_lens, cu_seqlens_cpu=cu_seqlens_cpu, **fwd_kw)
        if hidden_states.is_cuda and not self.gradient_checkpointing and not self.training and not ("output_hidden_states" in fwd_kw and fwd_kw["output_hidden_states"]) and all(type(blk) is Qwen3_5MoeVisionBlock for blk in self.blocks):
            residual = None
            for blk in self.blocks:
                hidden_states, residual = blk(hidden_states, residual=residual, return_residual=True, **common)
            if residual is not None:
                if hidden_states.dim() == 2 and hidden_states.shape[0] > 0 and not self.merger.use_postshuffle_norm and _is_vit_triton_ln(self.merger.norm, self.merger.norm.weight.shape[0]):
                    hidden_states, norm_x = fused_vit_res_layernorm_bf16(residual, hidden_states, self.merger.norm.weight, self.merger.norm.bias, self.merger.norm.eps)
                    return BaseModelOutputWithPooling(last_hidden_state=hidden_states, pooler_output=self.merger.linear_fc2(self.merger.act_fn(self.merger.linear_fc1(norm_x.view(-1, self.merger.hidden_size)))))
                hidden_states = residual + hidden_states
        else:
            for blk in self.blocks:
                hidden_states = blk(hidden_states, **common)
        return BaseModelOutputWithPooling(last_hidden_state=hidden_states, pooler_output=self.merger(hidden_states))

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, grid_thw_list: Optional[list[list[int]]] = None, **kwargs) -> torch.Tensor:
        if hidden_states.is_cuda and not self._vit_runtime_opts_done:
            self._apply_vit_runtime_opts()
        in_flat = self.patch_embed.in_channels * self.patch_embed.temporal_patch_size * (self.patch_embed.patch_size**2)
        seq_len = int(hidden_states.numel()) // in_flat if hidden_states.numel() > 0 else 0
        _grid, pos_embeds, cos_unsq, sin_unsq, cu_seqlens, seq_lens, max_seqlen, uniform_bs_seq, frame_lens_tuple, cu_seqlens_cpu = self._resolve_vit_geometry(
            grid_thw, grid_thw_list, seq_len=seq_len, device=hidden_states.device, target_dtype=self.patch_embed.proj.weight.dtype, requires_grad=bool(hidden_states.requires_grad),
        )
        return self._forward_cuda_body(
            hidden_states, pos_embeds=pos_embeds, cos_unsq=cos_unsq, sin_unsq=sin_unsq, cu_seqlens=cu_seqlens, seq_lens=seq_lens,
            max_seqlen=max_seqlen, uniform_bs_seq=uniform_bs_seq, frame_lens=frame_lens_tuple, cu_seqlens_cpu=cu_seqlens_cpu, seq_len=seq_len, extra_kwargs=kwargs,
        )

    def _apply_vit_runtime_opts(self) -> None:
        for _vi, _blk in enumerate(self.blocks):
            _blk.attn._layer_idx = _vi
        if _vit_fp8_enabled(self.config.enable_vit_fp8 if self.config is not None else None) and _get_vit_device_capability(self.pos_embed.weight.device) == (9, 0):
            qs = _apply_vit_fp8_linears(self)
            logging.info("[ViT] enabled SM90 scaled_mm FP8 linears (quant_blocks=%d, skipped_blocks=%d, merger=%d)", qs["quant_blocks"], qs["skipped_blocks"], qs["merger_quantized"])
        if not self.training:
            self.eval()
        self._vit_runtime_opts_done = True
