"""Inkling-2 Relative-Bias + Per-Token Sink + SWA-1024 / Global Log-Scaled Attention.

SM103 (Blackwell B300) Triton kernels and PyTorch module supporting both
Inkling-2-Small (48Q/8KV, 4608H) and Inkling-2-Mini (24Q/8KV, 2304H) across
TP sizes {1, 2, 4, 8}.

Key mathematical features (zero approximations vs HuggingFace reference):
  - No RoPE in Inkling-2 text attention.
  - Packed BF16 input projections (no bias):
      * Single-stream (local layers / Mini pass 0): 1 cuBLAS GEMM for all 6
        projections [wk_dv, wv_dv, wq_du, wr_du, gate_attn, attn_sink_proj]
        padded to a multiple of 16 rows for Blackwell Tensor Core alignment.
      * Three-stream (global layers & Mini loop passes 1-2): zero-copy views
        of the same backing weight buffer giving 1 Q-stream GEMM
        [wq_du, wr_du, gate_attn, attn_sink_proj] on q_h plus wk_dv(k_h) and
        wv_dv(v_h), with zero wasted FLOPs and zero weight duplication.
  - Pluggable K/V short convolution hook (accepts identity, HF-style, or Lane B
    short-conv modules with zero per-forward reflection overhead).
  - Fused Attention Prologue + Paged KV Scatter-Write Triton kernel
    (`fused_qkrv_prep_and_kv_write`): FP32 L2Clip / global log-scaling tau /
    unweighted RMSNorm on V, casting once to BF16 and scatter-writing K/V into
    RTP-LLM's paged KV cache (HND or NHD, including 2D packed hybrid buffers).
  - Two SM103-tuned Triton paged relative-bias attention paths (100% CUDA-Graph
    safe, zero host `.item()` syncs in decode):
      1. `inkling2_paged_prefill_attn`: varlen / chunked-prefill / prefix-cache
         tiled FlashAttention with SWA-1024 block-skipping, 3-phase unmasked/
         zero-bias inner loop splitting, reverse causal CTA scheduling, and GQA
         L2-friendly head grouping.
      2. `inkling2_paged_decode_attn`: Split-KV GQA-packed decode & multi-token
         verify attention with SM wave-fill split selection and fused on-the-fly
         `r @ rel_logits_proj` inside the inner loop (eliminating the decode
         `rel_logits` GEMM + HBM materialization) plus optional fused
         reduction + sink-gate epilogue.
  - Standalone `fused_sink_gate_epilogue` Triton kernel computing
    `O_gated = O_raw * sigmoid(LSE_natural - sink) * sigmoid(gate)` in FP32
    and casting to BF16.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from rtp_llm.ops.compute_ops import LayerKVCache
except ImportError:  # pragma: no cover - CPU-only import safety

    class LayerKVCache:  # type: ignore[no-redef]
        pass


try:
    import triton
    import triton.language as tl

    from .sconv import (
        Inkling2DynamicShortConvolution,
        Inkling2SconvCaller,
        get_cuda_launch_ctx,
        launch_triton_fast,
    )
    from .sconv import stride_spec as _stride_spec
    from .sconv import triton_ptr_spec

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only import safety
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    get_cuda_launch_ctx = None  # type: ignore[assignment]
    launch_triton_fast = None  # type: ignore[assignment]
    triton_ptr_spec = None  # type: ignore[assignment]

    class Inkling2SconvCaller:  # type: ignore[no-redef]
        sconv_caps: Tuple[bool, bool, bool] = (False, True, False)

        def unwrap_dynamic(self) -> None:
            return None

    class Inkling2DynamicShortConvolution:  # type: ignore[no-redef]
        pass

    _HAS_TRITON = False

    def _stride_spec(*vals: int) -> int:
        m = 0
        for v in vals:
            m = (m << 2) | (2 if v == 1 else (0 if (v & 15) else 1))
        return m


# Default Inkling-2 constants (Small & Mini text config)
DEFAULT_QK_L2_CLIP_THRESHOLD: float = 22.627416997969522  # 16 * sqrt(2)
DEFAULT_REL_L2_CLIP_THRESHOLD: float = 8.0
DEFAULT_LOG_SCALING_N_FLOOR: int = 8192
DEFAULT_LOG_SCALING_ALPHA: float = 0.1
DEFAULT_RMS_NORM_EPS: float = 1e-6
DEFAULT_SLIDING_WINDOW_SIZE: int = 1024
DEFAULT_REL_EXTENT: int = 1024
DEFAULT_D_REL: int = 16
DEFAULT_HEAD_DIM: int = 128

_LOG2E: float = 1.4426950408889634
_LN2: float = 0.6931471805599453
_PACK_ROW_ALIGN: int = 16

_DEVICE_SM_COUNT_CACHE: Dict[int, int] = {}


def _get_device_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _DEVICE_SM_COUNT_CACHE:
        _DEVICE_SM_COUNT_CACHE[idx] = int(
            torch.cuda.get_device_properties(idx).multi_processor_count
        )
    return _DEVICE_SM_COUNT_CACHE[idx]


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def select_decode_num_splits(
    num_tokens: int,
    num_kv_heads: int,
    *,
    is_local: bool,
    sliding_window_size: int = DEFAULT_SLIDING_WINDOW_SIZE,
    max_kv_len: Optional[int] = None,
    block_n: int = 64,
    device: Optional[torch.device] = None,
) -> int:
    """Host-only split-KV count heuristic tuned for SM103 (148 SMs), 100% CUDA-Graph safe."""
    if num_tokens <= 0 or num_kv_heads <= 0:
        return 1
    num_sms = (
        _get_device_sm_count(device)
        if (device is not None and device.type == "cuda")
        else 148
    )
    tiles = num_tokens * num_kv_heads

    if is_local:
        eff_max_kv = (
            min(sliding_window_size, max_kv_len)
            if max_kv_len is not None
            else sliding_window_size
        )
        max_kv_tiles = max(1, (eff_max_kv + block_n - 1) // block_n)
        if tiles >= 512 or max_kv_tiles <= 1:
            return 1
        if tiles <= 16:
            return max(1, min(max_kv_tiles, 32))
        cap = min(max(1, max_kv_tiles // 2), 16)
        if tiles >= 256:
            # 256 tiles * 2 splits = 512 CTAs (fits cleanly under 4*148=592 with zero tail!)
            return min(cap, 2)
        # Floor under 4*num_sms (592 CTAs) avoids partial occupancy-wave spillover
        return max(1, min(cap, (num_sms * 4) // tiles))

    eff_max_kv = max_kv_len if max_kv_len is not None else 16384
    max_kv_tiles = max(1, (eff_max_kv + block_n - 1) // block_n)
    if max_kv_tiles <= 1:
        return 1

    # On B300 (148 SMs) with BN=64, nw=2 (~4-6 resident CTAs/SM):
    # Flooring splits under k * 4 * num_sms (592 / 1184 CTAs) prevents partial-wave spillover
    # (e.g., tiles=32 -> S=18 gives 576<=592 CTAs vs S=19's 608>592 spillover!).
    min_tiles_per_split = (
        1 if (tiles <= 16 and max_kv_tiles < 8) else (4 if tiles >= 128 else 2)
    )
    max_split_cap = 74 if tiles <= 16 else (64 if tiles <= 64 else 16)
    cap = min(max(1, max_kv_tiles // min_tiles_per_split), max_split_cap)
    if cap <= 1:
        return 1

    if tiles >= 512:
        if eff_max_kv >= 8192 and cap >= 4:
            return min(cap, 8 if eff_max_kv >= 12288 else 4)
        return 1

    if tiles >= 256:
        if eff_max_kv >= 16384:
            return min(cap, 16)
        if eff_max_kv >= 8192:
            return min(cap, 8)
        if eff_max_kv >= 4096:
            return min(cap, 2)
        return 1

    if eff_max_kv >= 16384:
        # tiles=64 -> S=18 (1152<=1184 CTAs, 6.75 TB/s); tiles=32 -> S=18 (576<=592);
        # tiles=16 -> S=37 (592); tiles=8 -> S=74 (592).
        target_ctas = num_sms * 8 if tiles >= 64 else num_sms * 4
    elif eff_max_kv >= 4096:
        target_ctas = num_sms * 4
    else:
        target_ctas = num_sms * 2

    if tiles == 64 and 4096 <= eff_max_kv <= 8192 and cap >= 8:
        return 8

    splits = max(1, target_ctas // tiles)
    return max(1, min(splits, cap))


@functools.singledispatch
def _extract_kv_cache_source(
    kv_cache: Any, block_size: Optional[int]
) -> Tuple[
    Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[int]
]:
    raise TypeError(f"Unsupported kv_cache type: {type(kv_cache).__name__}")


@_extract_kv_cache_source.register(LayerKVCache)
def _extract_layer_kv_cache(
    kv_cache: LayerKVCache, block_size: Optional[int]
) -> Tuple[
    Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[int]
]:
    bs = (
        int(kv_cache.seq_size_per_block)
        if (block_size is None and kv_cache.seq_size_per_block > 0)
        else block_size
    )
    return kv_cache.kv_cache_base, None, bs


@_extract_kv_cache_source.register(torch.Tensor)
def _extract_tensor_kv_cache(
    kv_cache: torch.Tensor, block_size: Optional[int]
) -> Tuple[
    Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[int]
]:
    return kv_cache, None, block_size


@_extract_kv_cache_source.register(tuple)
def _extract_tuple_kv_cache(
    kv_cache: tuple, block_size: Optional[int]
) -> Tuple[
    Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[int]
]:
    if len(kv_cache) == 2:
        return None, (kv_cache[0], kv_cache[1]), block_size
    raise TypeError(f"Unsupported kv_cache type: {type(kv_cache).__name__}")


def _unpack_with_inferred_heads(
    kv_cache: Any,
    head_dim: int,
    block_size: Optional[int],
    kv_layout: str,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    base, pair, _ = _extract_kv_cache_source(kv_cache, block_size)
    layout_u = kv_layout.upper()
    if pair is not None:
        raw_k = pair[0]
        num_kv_heads = int(raw_k.shape[1] if layout_u == "HND" else raw_k.shape[2])
    elif base is not None and base.dim() == 5:
        num_kv_heads = int(base.shape[2] if layout_u == "HND" else base.shape[3])
    else:
        raise ValueError(
            "For 2D packed kv_cache, call via Inkling2Attention or unpack first"
        )
    return unpack_paged_kv_cache(
        kv_cache, num_kv_heads, head_dim, block_size=block_size, kv_layout=kv_layout
    )


def unpack_paged_kv_cache(
    kv_cache: Any,
    num_kv_heads: int,
    head_dim: int,
    block_size: Optional[int] = None,
    kv_layout: str = "HND",
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Normalize RTP-LLM LayerKVCache / 5D / 2D / (K, V) tuple into 4D HND views.

    Returns `(k_cache, v_cache, resolved_block_size)` where both views have shape
    `[num_blocks, num_kv_heads, block_size, head_dim]` (zero-copy via strides
    even when backing storage is NHD).
    """
    base, pair, block_size = _extract_kv_cache_source(kv_cache, block_size)
    if pair is not None:
        k_raw, v_raw = pair
        if k_raw.dim() != 4 or v_raw.dim() != 4:
            raise ValueError(
                f"Expected 4D (k_cache, v_cache) tensors, got {k_raw.shape} and {v_raw.shape}"
            )
        if kv_layout == "HND":
            k_view, v_view = k_raw, v_raw
        else:
            layout_u = kv_layout.upper()
            if layout_u == "HND":
                k_view, v_view = k_raw, v_raw
            elif layout_u == "NHD":
                k_view = k_raw.transpose(1, 2)
                v_view = v_raw.transpose(1, 2)
            else:
                raise ValueError(
                    f"Unsupported kv_layout={kv_layout!r}; expected 'HND' or 'NHD'"
                )
        resolved_bs = int(k_view.shape[2])
        if int(k_view.shape[1]) != num_kv_heads or int(k_view.shape[3]) != head_dim:
            raise ValueError(
                f"KV cache shape {tuple(k_view.shape)} mismatches "
                f"(num_kv_heads={num_kv_heads}, head_dim={head_dim})"
            )
        return k_view, v_view, resolved_bs

    if not torch.is_tensor(base):
        raise TypeError(f"Unsupported kv_cache type: {type(kv_cache).__name__}")

    if base.dim() == 2:
        if block_size is None or block_size <= 0:
            elems = int(base.shape[1])
            denom = 2 * num_kv_heads * head_dim
            if elems % denom != 0:
                raise ValueError(
                    f"2D packed kv_cache_base shape {tuple(base.shape)} requires explicit block_size"
                )
            block_size = elems // denom
        expected = 2 * num_kv_heads * block_size * head_dim
        if int(base.shape[1]) < expected:
            raise ValueError(
                f"Packed kv_cache_base row stride {base.shape[1]} < required {expected}"
            )
        base = base[:, :expected].reshape(
            base.shape[0], 2, num_kv_heads, block_size, head_dim
        )
        kv_layout = "HND"

    if base.dim() != 5 or int(base.shape[1]) != 2:
        raise ValueError(
            f"Expected 5D paged KV cache [num_blocks, 2, ...], got shape {tuple(base.shape)}"
        )

    k_raw = base[:, 0]
    v_raw = base[:, 1]
    layout_u = kv_layout.upper()
    if layout_u == "HND":
        k_view, v_view = k_raw, v_raw
    elif layout_u == "NHD":
        k_view, v_view = k_raw.transpose(1, 2), v_raw.transpose(1, 2)
    else:
        raise ValueError(
            f"Unsupported kv_layout={kv_layout!r}; expected 'HND' or 'NHD'"
        )

    resolved_bs = int(k_view.shape[2])
    if int(k_view.shape[1]) != num_kv_heads or int(k_view.shape[3]) != head_dim:
        raise ValueError(
            f"Paged KV cache shape {tuple(k_view.shape)} mismatches "
            f"(num_kv_heads={num_kv_heads}, head_dim={head_dim}) under layout={kv_layout}"
        )
    return k_view, v_view, resolved_bs


# =============================================================================
# Triton Kernels (SM103 Blackwell-Tuned)
# =============================================================================

if _HAS_TRITON:
    _TL_LOG2E = tl.constexpr(_LOG2E)
    _TL_LN2 = tl.constexpr(_LN2)

    @triton.jit(
        do_not_specialize=(
            "num_tokens",
            "qk_thresh",
            "rel_thresh",
            "clip_eps",
            "rms_eps",
            "inv_log_floor",
            "log_alpha",
        )
    )
    def _fused_qkrv_prep_and_kv_write_kernel(
        q_in_ptr,
        k_in_ptr,
        v_in_ptr,
        r_in_ptr,
        q_scale_ptr,
        r_scale_ptr,
        positions_ptr,
        batch_idx_ptr,
        block_table_ptr,
        slot_mapping_ptr,
        q_out_ptr,
        r_out_ptr,
        k_cache_ptr,
        v_cache_ptr,
        k_out_ptr,
        v_out_ptr,
        # Input row/head/dim strides (supports direct strided packed-GEMM views)
        stride_qin_t: tl.int64,
        stride_qin_h: tl.int64,
        stride_kin_t: tl.int64,
        stride_kin_h: tl.int64,
        stride_vin_t: tl.int64,
        stride_vin_h: tl.int64,
        stride_rin_t: tl.int64,
        stride_rin_h: tl.int64,
        stride_qs_h: tl.int64,
        stride_rs_h: tl.int64,
        # Output strides
        stride_qout_t: tl.int64,
        stride_qout_h: tl.int64,
        stride_rout_t: tl.int64,
        stride_rout_h: tl.int64,
        stride_kout_t: tl.int64,
        stride_kout_h: tl.int64,
        stride_vout_t: tl.int64,
        stride_vout_h: tl.int64,
        # Paged KV cache strides (int64 for >4 GiB B300 KV pools)
        stride_kc_b: tl.int64,
        stride_kc_h: tl.int64,
        stride_kc_t: tl.int64,
        stride_vc_b: tl.int64,
        stride_vc_h: tl.int64,
        stride_vc_t: tl.int64,
        stride_bt_b: tl.int64,
        # Runtime numeric constants
        num_tokens,
        qk_thresh,
        rel_thresh,
        clip_eps,
        rms_eps,
        inv_log_floor,
        log_alpha,
        # Compile-time constants
        H_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        D_REL: tl.constexpr,
        D_REL_PAD: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        USE_LOG_SCALE: tl.constexpr,
        WRITE_KV_CACHE: tl.constexpr,
        USE_SLOT_MAPPING: tl.constexpr,
        SINGLE_BATCH: tl.constexpr,
        HAS_BATCH_IDX: tl.constexpr,
        WRITE_KV_OUT: tl.constexpr,
        BLOCK_T: tl.constexpr,
        PREP_MODE: tl.constexpr = 0,
    ):
        pid_t = tl.program_id(0)
        h_idx = tl.program_id(1)
        t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_offs < num_tokens
        t_i64 = t_offs.to(tl.int64)

        if (PREP_MODE == 1) or ((PREP_MODE == 0) and (h_idx < H_Q)):
            h_q = h_idx.to(tl.int64)
            if USE_LOG_SCALE:
                pos_f = tl.load(positions_ptr + t_i64, mask=t_mask, other=0).to(
                    tl.float32
                )
                ratio = (pos_f + 1.0) * inv_log_floor
                tau = tl.where(ratio > 1.0, 1.0 + log_alpha * tl.math.log(ratio), 1.0)
            else:
                tau = 1.0

            offs_d = tl.arange(0, HEAD_DIM)
            q_sc = tl.load(q_scale_ptr + h_q * stride_qs_h + offs_d).to(tl.float32)
            q_val = tl.load(
                q_in_ptr
                + t_i64[:, None] * stride_qin_t
                + h_q * stride_qin_h
                + offs_d[None, :],
                mask=t_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            q_val = q_val * q_sc[None, :]
            q_norm = tl.sqrt(tl.sum(q_val * q_val, axis=1))
            q_mult = tl.minimum(1.0, qk_thresh / (q_norm + clip_eps)) * tau
            tl.store(
                q_out_ptr
                + t_i64[:, None] * stride_qout_t
                + h_q * stride_qout_h
                + offs_d[None, :],
                (q_val * q_mult[:, None]).to(tl.bfloat16),
                mask=t_mask[:, None],
            )

            offs_r = tl.arange(0, D_REL_PAD)
            r_col_mask = offs_r < D_REL
            r_mask = t_mask[:, None] & r_col_mask[None, :]
            r_sc = tl.load(
                r_scale_ptr + h_q * stride_rs_h + offs_r,
                mask=r_col_mask,
                other=0.0,
            ).to(tl.float32)
            r_val = tl.load(
                r_in_ptr
                + t_i64[:, None] * stride_rin_t
                + h_q * stride_rin_h
                + offs_r[None, :],
                mask=r_mask,
                other=0.0,
            ).to(tl.float32)
            r_val = r_val * r_sc[None, :]
            r_norm = tl.sqrt(tl.sum(r_val * r_val, axis=1))
            r_mult = tl.minimum(1.0, rel_thresh / (r_norm + clip_eps)) * tau
            tl.store(
                r_out_ptr
                + t_i64[:, None] * stride_rout_t
                + h_q * stride_rout_h
                + offs_r[None, :],
                (r_val * r_mult[:, None]).to(tl.bfloat16),
                mask=r_mask,
            )
        if (PREP_MODE == 2) or ((PREP_MODE == 0) and (h_idx >= H_Q)):
            h_kv = h_idx.to(tl.int64) if PREP_MODE == 2 else (h_idx - H_Q).to(tl.int64)
            offs_d = tl.arange(0, HEAD_DIM)

            k_val = tl.load(
                k_in_ptr
                + t_i64[:, None] * stride_kin_t
                + h_kv * stride_kin_h
                + offs_d[None, :],
                mask=t_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            k_norm = tl.sqrt(tl.sum(k_val * k_val, axis=1))
            k_mult = tl.minimum(1.0, qk_thresh / (k_norm + clip_eps))
            k_bf16 = (k_val * k_mult[:, None]).to(tl.bfloat16)

            v_val = tl.load(
                v_in_ptr
                + t_i64[:, None] * stride_vin_t
                + h_kv * stride_vin_h
                + offs_d[None, :],
                mask=t_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            v_var = tl.sum(v_val * v_val, axis=1) * (1.0 / HEAD_DIM)
            v_bf16 = (v_val * tl.math.rsqrt(v_var + rms_eps)[:, None]).to(tl.bfloat16)

            if WRITE_KV_OUT:
                tl.store(
                    k_out_ptr
                    + t_i64[:, None] * stride_kout_t
                    + h_kv * stride_kout_h
                    + offs_d[None, :],
                    k_bf16,
                    mask=t_mask[:, None],
                )
                tl.store(
                    v_out_ptr
                    + t_i64[:, None] * stride_vout_t
                    + h_kv * stride_vout_h
                    + offs_d[None, :],
                    v_bf16,
                    mask=t_mask[:, None],
                )

            if WRITE_KV_CACHE:
                if USE_SLOT_MAPPING:
                    slot = tl.load(slot_mapping_ptr + t_i64, mask=t_mask, other=-1).to(
                        tl.int64
                    )
                    valid_slot = t_mask & (slot >= 0)
                    slot_safe = tl.where(valid_slot, slot, 0)
                    phys_blk = slot_safe // PAGE_SIZE
                    blk_off = slot_safe - phys_blk * PAGE_SIZE
                else:
                    pos = tl.load(positions_ptr + t_i64, mask=t_mask, other=-1).to(
                        tl.int64
                    )
                    if SINGLE_BATCH:
                        valid_slot = t_mask & (pos >= 0)
                        pos_safe = tl.where(valid_slot, pos, 0)
                        blk_idx = pos_safe // PAGE_SIZE
                        blk_off = pos_safe - blk_idx * PAGE_SIZE
                        phys_blk = tl.load(
                            block_table_ptr + blk_idx,
                            mask=valid_slot,
                            other=-1,
                        ).to(tl.int64)
                    else:
                        if HAS_BATCH_IDX:
                            b_id = tl.load(
                                batch_idx_ptr + t_i64, mask=t_mask, other=-1
                            ).to(tl.int64)
                        else:
                            b_id = t_i64
                        valid_slot = t_mask & (pos >= 0) & (b_id >= 0)
                        pos_safe = tl.where(valid_slot, pos, 0)
                        b_safe = tl.where(valid_slot, b_id, 0)
                        blk_idx = pos_safe // PAGE_SIZE
                        blk_off = pos_safe - blk_idx * PAGE_SIZE
                        phys_blk = tl.load(
                            block_table_ptr + b_safe * stride_bt_b + blk_idx,
                            mask=valid_slot,
                            other=-1,
                        ).to(tl.int64)
                    valid_slot = valid_slot & (phys_blk >= 0)

                phys_blk_safe = tl.where(valid_slot, phys_blk, 0)
                tl.store(
                    k_cache_ptr
                    + phys_blk_safe[:, None] * stride_kc_b
                    + h_kv * stride_kc_h
                    + blk_off[:, None] * stride_kc_t
                    + offs_d[None, :],
                    k_bf16,
                    mask=valid_slot[:, None],
                )
                tl.store(
                    v_cache_ptr
                    + phys_blk_safe[:, None] * stride_vc_b
                    + h_kv * stride_vc_h
                    + blk_off[:, None] * stride_vc_t
                    + offs_d[None, :],
                    v_bf16,
                    mask=valid_slot[:, None],
                )

    @triton.jit
    def _fused_sink_gate_epilogue_kernel(
        o_raw_ptr,
        lse_ptr,
        gate_ptr,
        sinks_ptr,
        out_ptr,
        stride_oraw_t: tl.int64,
        stride_oraw_h: tl.int64,
        stride_lse_t: tl.int64,
        stride_lse_h: tl.int64,
        stride_g_t: tl.int64,
        stride_g_h: tl.int64,
        stride_s_t: tl.int64,
        stride_s_h: tl.int64,
        stride_out_t: tl.int64,
        stride_out_h: tl.int64,
        HEAD_DIM: tl.constexpr,
    ):
        t_idx = tl.program_id(0).to(tl.int64)
        h_q = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM)

        lse_val = tl.load(lse_ptr + t_idx * stride_lse_t + h_q * stride_lse_h).to(
            tl.float32
        )
        s_val = tl.load(sinks_ptr + t_idx * stride_s_t + h_q * stride_s_h).to(
            tl.float32
        )
        sink_scale = tl.where(
            lse_val == float("-inf"), 0.0, tl.sigmoid(lse_val - s_val)
        )

        o_val = tl.load(
            o_raw_ptr + t_idx * stride_oraw_t + h_q * stride_oraw_h + offs_d
        ).to(tl.float32)
        g_val = tl.load(gate_ptr + t_idx * stride_g_t + h_q * stride_g_h + offs_d).to(
            tl.float32
        )
        out_bf16 = (o_val * sink_scale * tl.sigmoid(g_val)).to(tl.bfloat16)
        tl.store(out_ptr + t_idx * stride_out_t + h_q * stride_out_h + offs_d, out_bf16)

    @triton.jit(do_not_specialize=("T",))
    def _shear_rel_logits_kernel(
        src_ptr,  # [H_q, T, REL_EXTENT] bf16
        pos_ptr,  # [T] int32/int64
        dst_ptr,  # [H_q, REL_EXTENT, T] bf16
        stride_sh: tl.int64,
        stride_st: tl.int64,
        stride_dh: tl.int64,
        stride_ds: tl.int64,
        T,
        REL_EXTENT: tl.constexpr,
        REL_EXTENT_POW2: tl.constexpr,
        BT: tl.constexpr,
        BS: tl.constexpr,
    ):
        # Grid: (cdiv(T, BT), cdiv(REL_EXTENT, BS), H_q)
        # Shears rel_logits from [H_q, T, d] -> [H_q, s, T] where s = (pos[t] - d) mod REL_EXTENT,
        # so d = (pos[t] - s) mod REL_EXTENT. For any key position k, all 32 warp lanes in
        # Blackwell tcgen05's 1-thread-per-row layout read consecutive tokens t at the SAME s = k mod REL_EXTENT!
        pid_t = tl.program_id(0)
        pid_s = tl.program_id(1)
        h_q = tl.program_id(2).to(tl.int64)

        offs_t = pid_t * BT + tl.arange(0, BT)
        offs_s = pid_s * BS + tl.arange(0, BS)
        t_mask = offs_t < T
        s_mask = offs_s < REL_EXTENT

        pos_t = tl.load(pos_ptr + offs_t, mask=t_mask, other=0).to(tl.int32)
        if REL_EXTENT_POW2:
            d_mat = (pos_t[None, :] - offs_s[:, None]) & (REL_EXTENT - 1)
        else:
            diff = pos_t[None, :] - offs_s[:, None]
            d_mat = ((diff % REL_EXTENT) + REL_EXTENT) % REL_EXTENT

        mask_2d = s_mask[:, None] & t_mask[None, :]
        src_ptrs = (
            src_ptr
            + h_q * stride_sh
            + offs_t[None, :].to(tl.int64) * stride_st
            + d_mat.to(tl.int64)
        )
        val = tl.load(src_ptrs, mask=mask_2d, other=0.0)

        dst_ptrs = (
            dst_ptr
            + h_q * stride_dh
            + offs_s[:, None].to(tl.int64) * stride_ds
            + offs_t[None, :].to(tl.int64)
        )
        # Destination is allocated with T_pad = cdiv(T, BT) * BT columns, so every
        # offs_t in [0, T_pad) is strictly in-bounds and [T, T_pad) is zero-filled
        # in the same write to enable unmasked cp.async bias loads in prefill!
        tl.store(dst_ptrs, val, mask=s_mask[:, None])

    @triton.jit
    def _load_kv_tile(
        cache_ptr,
        bt_row_ptr,
        k_n,
        offs_n,
        offs_d,
        kv_len,
        stride_c_b: tl.int64,
        stride_c_t: tl.int64,
        PAGE_SIZE: tl.constexpr,
        SINGLE_PAGE_PER_TILE: tl.constexpr,
        TWO_PAGES_PER_TILE: tl.constexpr,
        MASK_K: tl.constexpr,
    ):
        """Load a [BLOCK_N, HEAD_DIM] KV tile from paged HND/strided cache."""
        if SINGLE_PAGE_PER_TILE:
            page_idx = k_n // PAGE_SIZE
            in_page_base = k_n - page_idx * PAGE_SIZE
            phys_blk = tl.load(bt_row_ptr + page_idx).to(tl.int64)
            valid_blk = phys_blk >= 0
            phys_safe = tl.where(valid_blk, phys_blk, 0)
            ptrs = (
                cache_ptr
                + phys_safe * stride_c_b
                + (in_page_base + offs_n[:, None]).to(tl.int64) * stride_c_t
                + offs_d[None, :]
            )
            if MASK_K:
                k_mask = valid_blk & ((k_n + offs_n) < kv_len)
                return tl.load(ptrs, mask=k_mask[:, None], other=0.0)
            res = tl.load(ptrs)
            return tl.where(valid_blk, res, 0.0)
        elif TWO_PAGES_PER_TILE:
            # BLOCK_N == 2 * PAGE_SIZE (e.g. BLOCK_N=128, PAGE_SIZE=64):
            # k_n is aligned to BLOCK_N so it starts on a page boundary; only 2
            # scalar page-table lookups instead of 128 indirect vector gathers!
            p0 = k_n // PAGE_SIZE
            b0 = tl.load(bt_row_ptr + p0).to(tl.int64)
            if MASK_K:
                b1 = tl.load(
                    bt_row_ptr + p0 + 1, mask=(k_n + PAGE_SIZE) < kv_len, other=-1
                ).to(tl.int64)
            else:
                b1 = tl.load(bt_row_ptr + p0 + 1).to(tl.int64)
            in_first = offs_n < PAGE_SIZE
            phys_blks = tl.where(in_first, b0, b1)
            valid_blks = phys_blks >= 0
            phys_safe = tl.where(valid_blks, phys_blks, 0)
            in_page = tl.where(in_first, offs_n, offs_n - PAGE_SIZE)
            ptrs = (
                cache_ptr
                + phys_safe[:, None] * stride_c_b
                + in_page[:, None].to(tl.int64) * stride_c_t
                + offs_d[None, :]
            )
            if MASK_K:
                k_mask = valid_blks & ((k_n + offs_n) < kv_len)
                return tl.load(ptrs, mask=k_mask[:, None], other=0.0)
            return tl.load(ptrs, mask=valid_blks[:, None], other=0.0)
        else:
            offs_k = k_n + offs_n
            if MASK_K:
                k_mask = offs_k < kv_len
                k_safe = tl.where(k_mask, offs_k, 0)
            else:
                k_safe = offs_k
            page_ids = k_safe // PAGE_SIZE
            in_page = k_safe - page_ids * PAGE_SIZE
            phys_blks = tl.load(bt_row_ptr + page_ids).to(tl.int64)
            valid_blks = phys_blks >= 0
            phys_safe = tl.where(valid_blks, phys_blks, 0)
            ptrs = (
                cache_ptr
                + phys_safe[:, None] * stride_c_b
                + in_page[:, None].to(tl.int64) * stride_c_t
                + offs_d[None, :]
            )
            if MASK_K:
                return tl.load(ptrs, mask=(k_mask & valid_blks)[:, None], other=0.0)
            return tl.load(ptrs, mask=valid_blks[:, None], other=0.0)

    @triton.jit
    def _load_prefill_kv_tile(
        cache_ptr,
        cur_ptr,
        bt_row_ptr,
        k_n,
        offs_n,
        offs_d,
        kv_len,
        kv_prefix_len,
        kv_start,
        stride_c_b: tl.int64,
        stride_c_t: tl.int64,
        stride_cur_t: tl.int64,
        PAGE_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SINGLE_PAGE_PER_TILE: tl.constexpr,
        TWO_PAGES_PER_TILE: tl.constexpr,
        MASK_K: tl.constexpr,
        HAS_CUR_KV: tl.constexpr,
    ):
        """Load a [BLOCK_N, HEAD_DIM] KV tile during prefill.

        When ``HAS_CUR_KV`` is enabled (used for SWA local layers whose
        ``SWACacheManager`` only allocates the trailing ``active_tail_blocks``
        physical pages and marks earlier slots ``NULL_BLOCK_IDX == -1``), keys
        at positions ``>= kv_prefix_len`` are read directly from contiguous
        current-chunk ``(k_cur, v_cur)`` while reused prefix keys
        ``< kv_prefix_len`` are read from the paged cache.
        """
        if not HAS_CUR_KV:
            return _load_kv_tile(
                cache_ptr,
                bt_row_ptr,
                k_n,
                offs_n,
                offs_d,
                kv_len,
                stride_c_b,
                stride_c_t,
                PAGE_SIZE,
                SINGLE_PAGE_PER_TILE,
                TWO_PAGES_PER_TILE,
                MASK_K,
            )
        if k_n >= kv_prefix_len:
            cur_offs = kv_start.to(tl.int64) + (k_n - kv_prefix_len + offs_n).to(
                tl.int64
            )
            cur_mask = (k_n + offs_n) < kv_len
            tile = tl.load(
                cur_ptr + cur_offs[:, None] * stride_cur_t + offs_d[None, :],
                mask=cur_mask[:, None],
                other=0.0,
            )
        elif (k_n + BLOCK_N) <= kv_prefix_len:
            tile = _load_kv_tile(
                cache_ptr,
                bt_row_ptr,
                k_n,
                offs_n,
                offs_d,
                kv_prefix_len,
                stride_c_b,
                stride_c_t,
                PAGE_SIZE,
                SINGLE_PAGE_PER_TILE,
                TWO_PAGES_PER_TILE,
                MASK_K,
            )
        else:
            offs_k = k_n + offs_n
            in_prefix = offs_k < kv_prefix_len
            in_cur = (~in_prefix) & (offs_k < kv_len)
            p_tile = _load_kv_tile(
                cache_ptr,
                bt_row_ptr,
                k_n,
                offs_n,
                offs_d,
                kv_prefix_len,
                stride_c_b,
                stride_c_t,
                PAGE_SIZE,
                SINGLE_PAGE_PER_TILE,
                TWO_PAGES_PER_TILE,
                True,
            )
            cur_offs = kv_start.to(tl.int64) + tl.where(
                in_cur, (offs_k - kv_prefix_len).to(tl.int64), 0
            )
            c_tile = tl.load(
                cur_ptr + cur_offs[:, None] * stride_cur_t + offs_d[None, :],
                mask=in_cur[:, None],
                other=0.0,
            )
            tile = tl.where(in_prefix[:, None], p_tile, c_tile)
        return tile

    @triton.jit(do_not_specialize=("qk_scale_log2",))
    def _inkling2_paged_prefill_attn_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        k_cur_ptr,
        v_cur_ptr,
        rel_logits_ptr,
        cu_seqlens_q_ptr,
        cu_seqlens_kv_ptr,
        kv_lens_ptr,
        block_table_ptr,
        gate_ptr,
        sinks_ptr,
        out_ptr,
        lse_ptr,
        q_pos_ptr,
        stride_q_t: tl.int64,
        stride_q_h: tl.int64,
        stride_kv_b: tl.int64,
        stride_kv_h: tl.int64,
        stride_kv_t: tl.int64,
        stride_kcur_t: tl.int64,
        stride_kcur_h: tl.int64,
        stride_vcur_t: tl.int64,
        stride_vcur_h: tl.int64,
        stride_rl_0: tl.int64,
        stride_rl_1: tl.int64,
        stride_bt_b: tl.int64,
        stride_g_t: tl.int64,
        stride_g_h: tl.int64,
        stride_s_t: tl.int64,
        stride_s_h: tl.int64,
        stride_o_t: tl.int64,
        stride_o_h: tl.int64,
        stride_lse_t: tl.int64,
        stride_lse_h: tl.int64,
        qk_scale_log2,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        REL_EXTENT_POW2: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        IS_LOCAL: tl.constexpr,
        SINGLE_PAGE_PER_TILE: tl.constexpr,
        TWO_PAGES_PER_TILE: tl.constexpr,
        REL_SHEARED: tl.constexpr,
        BIAS_UNMASKED: tl.constexpr,
        SINGLE_SEQ: tl.constexpr,
        FUSE_SINK_GATE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_Q_POSITIONS: tl.constexpr = False,
        HAS_CUR_KV: tl.constexpr = False,
    ):
        # Grid: (H_q, max_m_blocks, B). Scheduling h_q on pid_x groups all Q heads
        # sharing h_kv onto simultaneous SM waves for L2 KV cache reuse.
        h_q = tl.program_id(0).to(tl.int64)
        m_block_rev = tl.program_id(1)
        b_id = tl.program_id(2).to(tl.int64)
        h_kv = h_q // GQA_GROUP

        if SINGLE_SEQ:
            q_start = 0
            q_len = tl.load(cu_seqlens_q_ptr + 1)
        else:
            q_start = tl.load(cu_seqlens_q_ptr + b_id)
            q_end = tl.load(cu_seqlens_q_ptr + b_id + 1)
            q_len = q_end - q_start
        if q_len <= 0:
            return
        num_m_this_b = (q_len + BLOCK_M - 1) // BLOCK_M
        if m_block_rev >= num_m_this_b:
            return

        # Launch heaviest (longest causal KV) query tiles first to eliminate wave tail.
        m_block = num_m_this_b - 1 - m_block_rev
        m_start = m_block * BLOCK_M
        kv_len = tl.load(kv_lens_ptr + b_id)
        prefix_len = kv_len - q_len

        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n = tl.arange(0, BLOCK_N)

        q_mask_init = offs_m < q_len
        q_idx_init = (q_start + offs_m).to(tl.int64)
        q_tile = tl.load(
            q_ptr
            + q_idx_init[:, None] * stride_q_t
            + h_q * stride_q_h
            + offs_d[None, :],
            mask=q_mask_init[:, None],
            other=0.0,
        )

        k_cache_h = k_cache_ptr + h_kv * stride_kv_h
        v_cache_h = v_cache_ptr + h_kv * stride_kv_h
        bt_row_ptr = block_table_ptr + (0 if SINGLE_SEQ else b_id * stride_bt_b)
        if HAS_CUR_KV:
            if SINGLE_SEQ:
                kv_start = 0
                kv_cur_len = tl.load(cu_seqlens_kv_ptr + 1)
            else:
                kv_start = tl.load(cu_seqlens_kv_ptr + b_id)
                kv_end = tl.load(cu_seqlens_kv_ptr + b_id + 1)
                kv_cur_len = kv_end - kv_start
            kv_prefix_len = kv_len - kv_cur_len
            k_cur_h = k_cur_ptr + h_kv * stride_kcur_h
            v_cur_h = v_cur_ptr + h_kv * stride_vcur_h
        else:
            kv_start = 0
            kv_prefix_len = kv_len
            k_cur_h = k_cache_h
            v_cur_h = v_cache_h

        if HAS_Q_POSITIONS:
            p_q_init = tl.load(q_pos_ptr + q_idx_init, mask=q_mask_init, other=0).to(
                tl.int32
            )
            p_q_min = tl.min(tl.where(q_mask_init, p_q_init, kv_len), axis=0)
            p_q_max = tl.max(tl.where(q_mask_init, p_q_init, -1), axis=0)
        else:
            p_q_min = prefix_len + m_start
            p_q_max = prefix_len + tl.minimum(m_start + BLOCK_M, q_len) - 1
        k_hi = tl.minimum(p_q_max + 1, kv_len)
        if IS_LOCAL:
            k_lo_raw = tl.maximum(0, p_q_min - (SLIDING_WINDOW - 1))
        else:
            k_lo_raw = 0
        k_lo = (k_lo_raw // BLOCK_N) * BLOCK_N

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        # Clean 2-phase split (eliminates duplicate loop bloat & register pressure!):
        #   Phase 1 (Global ONLY): [0, phase1_end) where d >= REL_EXTENT -> pure FlashAttention
        #                          at ~795 TFLOPS (zero bias loads, zero masks!).
        #   Phase 2 (Rel-bias + causal/window): [loop_start, k_hi) using sheared rel_logits
        #                          [H_q, REL_EXTENT, T] (100% coalesced with Blackwell tcgen05's
        #                          1-thread-per-row TMEM layout!) or standard [T, H_q, REL_EXTENT].
        phase1_end = 0
        if not IS_LOCAL:
            p1_end_raw = p_q_min - REL_EXTENT + 1
            p2_cap_raw = tl.minimum(p_q_min + 1, kv_len)
            p2_cap = tl.where(p2_cap_raw > 0, (p2_cap_raw // BLOCK_N) * BLOCK_N, 0)
            phase1_end = tl.where(p1_end_raw > 0, (p1_end_raw // BLOCK_N) * BLOCK_N, 0)
            phase1_end = tl.minimum(tl.maximum(k_lo, phase1_end), p2_cap)

            for k_n in range(k_lo, phase1_end, BLOCK_N):
                k_tile = _load_prefill_kv_tile(
                    k_cache_h,
                    k_cur_h,
                    bt_row_ptr,
                    k_n,
                    offs_n,
                    offs_d,
                    kv_len,
                    kv_prefix_len,
                    kv_start,
                    stride_kv_b,
                    stride_kv_t,
                    stride_kcur_t,
                    PAGE_SIZE,
                    BLOCK_N,
                    SINGLE_PAGE_PER_TILE,
                    TWO_PAGES_PER_TILE,
                    False,
                    HAS_CUR_KV,
                )
                scores = (
                    tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
                    * qk_scale_log2
                )
                m_new = tl.maximum(m_i, tl.max(scores, axis=1))
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(scores - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                v_tile = _load_prefill_kv_tile(
                    v_cache_h,
                    v_cur_h,
                    bt_row_ptr,
                    k_n,
                    offs_n,
                    offs_d,
                    kv_len,
                    kv_prefix_len,
                    kv_start,
                    stride_kv_b,
                    stride_kv_t,
                    stride_vcur_t,
                    PAGE_SIZE,
                    BLOCK_N,
                    SINGLE_PAGE_PER_TILE,
                    TWO_PAGES_PER_TILE,
                    False,
                    HAS_CUR_KV,
                )
                acc = tl.dot(p.to(tl.bfloat16), v_tile, acc, out_dtype=tl.float32)
                m_i = m_new

        # Compute rel_base_q and p_q right before Phase 2 (not kept live across Phase 1!)
        if HAS_Q_POSITIONS:
            p_q = tl.load(
                q_pos_ptr + (q_start + offs_m).to(tl.int64),
                mask=(offs_m < q_len),
                other=-1,
            ).to(tl.int32)
        else:
            p_q = prefix_len + offs_m
        if REL_SHEARED:
            # rel_logits has shape [H_q, REL_EXTENT, T] -> stride_rl_0=H stride, stride_rl_1=S stride
            if SINGLE_SEQ:
                rel_base_q = (
                    rel_logits_ptr + h_q * stride_rl_0 + offs_m[:, None].to(tl.int64)
                )
            else:
                rel_base_q = (
                    rel_logits_ptr
                    + h_q * stride_rl_0
                    + (q_start + m_start).to(tl.int64)
                ) + tl.arange(0, BLOCK_M)[:, None]
        else:
            # rel_logits has shape [T, H_q, REL_EXTENT] -> stride_rl_0=T stride, stride_rl_1=H stride
            rel_base_q = (
                rel_logits_ptr
                + (q_start + offs_m)[:, None].to(tl.int64) * stride_rl_0
                + h_q * stride_rl_1
            )

        loop_start = k_lo if IS_LOCAL else phase1_end
        for k_n in range(loop_start, k_hi, BLOCK_N):
            # When SINGLE_PAGE_PER_TILE is True, k_n is page-aligned and < kv_len so the
            # whole physical page is in-bounds; scores for offs_k >= kv_len are replaced
            # with -inf via tl.where(valid_pair, ...), allowing unmasked cp.async K loads!
            # V keeps MASK_K=True for 100% NaN-safety on uninitialized tail page slots.
            k_tile = _load_prefill_kv_tile(
                k_cache_h,
                k_cur_h,
                bt_row_ptr,
                k_n,
                offs_n,
                offs_d,
                kv_len,
                kv_prefix_len,
                kv_start,
                stride_kv_b,
                stride_kv_t,
                stride_kcur_t,
                PAGE_SIZE,
                BLOCK_N,
                SINGLE_PAGE_PER_TILE,
                TWO_PAGES_PER_TILE,
                not SINGLE_PAGE_PER_TILE,
                HAS_CUR_KV,
            )
            scores = (
                tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * qk_scale_log2
            )
            offs_k = k_n + offs_n[None, :]
            d = p_q[:, None] - offs_k
            if IS_LOCAL:
                valid_pair = (offs_k < kv_len) & (d >= 0) & (d < SLIDING_WINDOW)
            else:
                valid_pair = (offs_k < kv_len) & (d >= 0)

            if REL_SHEARED:
                if REL_EXTENT_POW2:
                    s_k = (k_n + offs_n) & (REL_EXTENT - 1)
                else:
                    s_k = (k_n + offs_n) % REL_EXTENT
                if BIAS_UNMASKED:
                    bias = tl.load(
                        rel_base_q + s_k[None, :].to(tl.int64) * stride_rl_1
                    ).to(tl.float32)
                else:
                    bias = tl.load(
                        rel_base_q + s_k[None, :].to(tl.int64) * stride_rl_1,
                        mask=(offs_m < q_len)[:, None],
                        other=0.0,
                    ).to(tl.float32)
                if IS_LOCAL and SLIDING_WINDOW <= REL_EXTENT:
                    scores = tl.where(
                        valid_pair, scores + bias * _TL_LOG2E, float("-inf")
                    )
                else:
                    scores = scores + tl.where(
                        (d >= 0) & (d < REL_EXTENT), bias * _TL_LOG2E, 0.0
                    )
                    scores = tl.where(valid_pair, scores, float("-inf"))
            else:
                valid_d = (offs_m < q_len)[:, None] & valid_pair & (d < REL_EXTENT)
                d_safe = tl.where(valid_d, d, 0).to(tl.int64)
                bias = tl.load(rel_base_q + d_safe, mask=valid_d, other=0.0).to(
                    tl.float32
                )
                scores = tl.where(valid_pair, scores + bias * _TL_LOG2E, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.math.exp2(m_i - m_safe)
            p = tl.math.exp2(scores - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v_tile = _load_prefill_kv_tile(
                v_cache_h,
                v_cur_h,
                bt_row_ptr,
                k_n,
                offs_n,
                offs_d,
                kv_len,
                kv_prefix_len,
                kv_start,
                stride_kv_b,
                stride_kv_t,
                stride_vcur_t,
                PAGE_SIZE,
                BLOCK_N,
                SINGLE_PAGE_PER_TILE,
                TWO_PAGES_PER_TILE,
                True,
                HAS_CUR_KV,
            )
            acc = tl.dot(p.to(tl.bfloat16), v_tile, acc, out_dtype=tl.float32)
            m_i = m_new

        # Epilogue: recompute q_idx_ep and q_mask here so zero epilogue state lives across loops!
        q_mask_ep = offs_m < q_len
        q_idx_ep = (q_start + offs_m).to(tl.int64)
        valid_row = q_mask_ep & (l_i > 0.0)
        inv_l = tl.where(valid_row, 1.0 / tl.where(valid_row, l_i, 1.0), 0.0)
        o_fp32 = acc * inv_l[:, None]
        lse_nat = tl.where(
            valid_row,
            (m_i + tl.math.log2(tl.where(valid_row, l_i, 1.0))) * _TL_LN2,
            float("-inf"),
        )

        if FUSE_SINK_GATE:
            s_val = tl.load(
                sinks_ptr + q_idx_ep * stride_s_t + h_q * stride_s_h,
                mask=q_mask_ep,
                other=0.0,
            ).to(tl.float32)
            sink_scale = tl.where(valid_row, tl.sigmoid(lse_nat - s_val), 0.0)
            g_val = tl.load(
                gate_ptr
                + q_idx_ep[:, None] * stride_g_t
                + h_q * stride_g_h
                + offs_d[None, :],
                mask=q_mask_ep[:, None],
                other=0.0,
            ).to(tl.float32)
            out_val = (o_fp32 * sink_scale[:, None] * tl.sigmoid(g_val)).to(tl.bfloat16)
            tl.store(
                out_ptr
                + q_idx_ep[:, None] * stride_o_t
                + h_q * stride_o_h
                + offs_d[None, :],
                out_val,
                mask=q_mask_ep[:, None],
            )
        else:
            tl.store(
                out_ptr
                + q_idx_ep[:, None] * stride_o_t
                + h_q * stride_o_h
                + offs_d[None, :],
                o_fp32.to(out_ptr.dtype.element_ty),
                mask=q_mask_ep[:, None],
            )
            tl.store(
                lse_ptr + q_idx_ep * stride_lse_t + h_q * stride_lse_h,
                lse_nat,
                mask=q_mask_ep,
            )

    @triton.jit(do_not_specialize=("qk_scale_log2", "num_splits"))
    def _inkling2_paged_decode_splitk_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        r_ptr,
        rel_proj_ptr,
        rel_logits_ptr,
        kv_lens_ptr,
        block_table_ptr,
        batch_idx_ptr,
        q_pos_ptr,
        gate_ptr,
        sinks_ptr,
        o_part_ptr,
        lse_part_ptr,
        stride_q_t: tl.int64,
        stride_q_h: tl.int64,
        stride_kv_b: tl.int64,
        stride_kv_h: tl.int64,
        stride_kv_t: tl.int64,
        stride_r_t: tl.int64,
        stride_r_h: tl.int64,
        stride_rp_r: tl.int64,
        stride_rl_t: tl.int64,
        stride_rl_h: tl.int64,
        stride_bt_b: tl.int64,
        stride_g_t: tl.int64,
        stride_g_h: tl.int64,
        stride_s_t: tl.int64,
        stride_s_h: tl.int64,
        stride_op_t: tl.int64,
        stride_op_h: tl.int64,
        stride_op_s: tl.int64,
        stride_lp_t: tl.int64,
        stride_lp_h: tl.int64,
        stride_lp_s: tl.int64,
        qk_scale_log2,
        num_splits,
        GQA_GROUP: tl.constexpr,
        G_PAD: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        D_REL: tl.constexpr,
        D_REL_PAD: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        IS_LOCAL: tl.constexpr,
        SINGLE_PAGE_PER_TILE: tl.constexpr,
        TWO_PAGES_PER_TILE: tl.constexpr,
        REL_REVERSED: tl.constexpr,
        USE_FUSED_REL_PROJ: tl.constexpr,
        HAS_BATCH_IDX: tl.constexpr,
        HAS_Q_POS: tl.constexpr,
        NUM_SPLITS_IS_ONE: tl.constexpr,
        FUSE_SINK_GATE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Grid: (T, H_kv, num_splits)
        t_idx = tl.program_id(0).to(tl.int64)
        h_kv = tl.program_id(1).to(tl.int64)
        split_id = tl.program_id(2)

        if HAS_BATCH_IDX:
            b_id = tl.load(batch_idx_ptr + t_idx).to(tl.int64)
        else:
            b_id = t_idx

        kv_len = tl.load(kv_lens_ptr + b_id)
        if HAS_Q_POS:
            p_q = tl.load(q_pos_ptr + t_idx)
        else:
            p_q = kv_len - 1

        eff_kv_len = tl.minimum(kv_len, p_q + 1)
        if IS_LOCAL:
            win_lo = tl.maximum(0, p_q - (SLIDING_WINDOW - 1))
        else:
            win_lo = 0

        tile_lo = win_lo // BLOCK_N
        tile_hi = (eff_kv_len + BLOCK_N - 1) // BLOCK_N
        num_tiles = tl.maximum(tile_hi - tile_lo, 0)

        if NUM_SPLITS_IS_ONE:
            s_tile_start = tile_lo
            s_tile_end = tile_hi
        else:
            tiles_per_split = (num_tiles + num_splits - 1) // num_splits
            s_tile_start = tile_lo + split_id * tiles_per_split
            s_tile_end = tl.minimum(s_tile_start + tiles_per_split, tile_hi)

        offs_g = tl.arange(0, G_PAD)
        g_mask = offs_g < GQA_GROUP
        h_q_offs = (h_kv * GQA_GROUP + offs_g).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM)

        # Empty / inactive split (e.g. shorter sequence in batch or padded slot)
        if (eff_kv_len <= 0) | (p_q < 0) | (s_tile_start >= s_tile_end):
            if NUM_SPLITS_IS_ONE:
                zeros_o = tl.zeros([G_PAD, HEAD_DIM], dtype=tl.float32)
                tl.store(
                    o_part_ptr
                    + t_idx * stride_op_t
                    + h_q_offs[:, None] * stride_op_h
                    + offs_d[None, :],
                    zeros_o.to(o_part_ptr.dtype.element_ty),
                    mask=g_mask[:, None],
                )
                if not FUSE_SINK_GATE:
                    neg_inf = tl.full([G_PAD], float("-inf"), dtype=tl.float32)
                    tl.store(
                        lse_part_ptr + t_idx * stride_lp_t + h_q_offs * stride_lp_h,
                        neg_inf,
                        mask=g_mask,
                    )
            else:
                neg_inf = tl.full([G_PAD], float("-inf"), dtype=tl.float32)
                tl.store(
                    lse_part_ptr
                    + t_idx * stride_lp_t
                    + h_q_offs * stride_lp_h
                    + split_id.to(tl.int64) * stride_lp_s,
                    neg_inf,
                    mask=g_mask,
                )
            return

        # Load all G Q heads sharing this KV head ONCE into registers (GQA packing!)
        q_tile = tl.load(
            q_ptr
            + t_idx * stride_q_t
            + h_q_offs[:, None] * stride_q_h
            + offs_d[None, :],
            mask=g_mask[:, None],
            other=0.0,
        )

        k_cache_h = k_cache_ptr + h_kv * stride_kv_h
        v_cache_h = v_cache_ptr + h_kv * stride_kv_h
        bt_row_ptr = block_table_ptr + b_id * stride_bt_b
        offs_n = tl.arange(0, BLOCK_N)

        m_i = tl.full([G_PAD], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([G_PAD], dtype=tl.float32)
        acc = tl.zeros([G_PAD, HEAD_DIM], dtype=tl.float32)

        # Clean 2-phase split for Global long-context decode:
        #   Phase 1: [s_tile_start, p1_end) where d >= REL_EXTENT AND tile is 100% full
        #            -> pure unmasked FlashDecoding (zero r_tile, zero rel_proj, zero masks!).
        #            90-97% of long-context splits execute ONLY Phase 1 at up to 7.16 TB/s!
        #   Phase 2: [p1_end, s_tile_end) where rel_bias or partial tail applies.
        if IS_LOCAL:
            p1_end = s_tile_start
        else:
            rel_start_k = tl.maximum(0, p_q - REL_EXTENT + 1)
            rel_tile_start = rel_start_k // BLOCK_N
            full_tile_cap = eff_kv_len // BLOCK_N
            p1_end = tl.maximum(
                s_tile_start,
                tl.minimum(s_tile_end, tl.minimum(rel_tile_start, full_tile_cap)),
            )

        if not IS_LOCAL:
            for tile_idx in range(s_tile_start, p1_end):
                k_n = tile_idx * BLOCK_N
                k_tile = _load_kv_tile(
                    k_cache_h,
                    bt_row_ptr,
                    k_n,
                    offs_n,
                    offs_d,
                    eff_kv_len,
                    stride_kv_b,
                    stride_kv_t,
                    PAGE_SIZE,
                    SINGLE_PAGE_PER_TILE,
                    TWO_PAGES_PER_TILE,
                    False,
                )
                scores = (
                    tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
                    * qk_scale_log2
                )
                m_new = tl.maximum(m_i, tl.max(scores, axis=1))
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(scores - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                v_tile = _load_kv_tile(
                    v_cache_h,
                    bt_row_ptr,
                    k_n,
                    offs_n,
                    offs_d,
                    eff_kv_len,
                    stride_kv_b,
                    stride_kv_t,
                    PAGE_SIZE,
                    SINGLE_PAGE_PER_TILE,
                    TWO_PAGES_PER_TILE,
                    False,
                )
                acc = tl.dot(p.to(tl.bfloat16), v_tile, acc, out_dtype=tl.float32)
                m_i = m_new

        if p1_end < s_tile_end:
            if USE_FUSED_REL_PROJ:
                offs_r = tl.arange(0, D_REL_PAD)
                r_mask = g_mask[:, None] & (offs_r[None, :] < D_REL)
                r_tile = tl.load(
                    r_ptr
                    + t_idx * stride_r_t
                    + h_q_offs[:, None] * stride_r_h
                    + offs_r[None, :],
                    mask=r_mask,
                    other=0.0,
                )

            for tile_idx in range(p1_end, s_tile_end):
                k_n = tile_idx * BLOCK_N
                k_tile = _load_kv_tile(
                    k_cache_h,
                    bt_row_ptr,
                    k_n,
                    offs_n,
                    offs_d,
                    eff_kv_len,
                    stride_kv_b,
                    stride_kv_t,
                    PAGE_SIZE,
                    SINGLE_PAGE_PER_TILE,
                    TWO_PAGES_PER_TILE,
                    not SINGLE_PAGE_PER_TILE,
                )
                scores = (
                    tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
                    * qk_scale_log2
                )

                offs_k = k_n + offs_n
                d = p_q - offs_k
                valid_d = (d >= 0) & (d < REL_EXTENT)
                if REL_REVERSED:
                    # col = (REL_EXTENT - 1) - d = (REL_EXTENT - 1 - p_q + k_n) + offs_n (+1 stride!)
                    c0 = (REL_EXTENT - 1) - p_q + k_n
                    if USE_FUSED_REL_PROJ:
                        proj_ptrs = (
                            rel_proj_ptr
                            + offs_r.to(tl.int64) * stride_rp_r
                            + c0.to(tl.int64)
                        )[:, None] + offs_n[None, :]
                        proj_tile = tl.load(
                            proj_ptrs,
                            mask=(offs_r[:, None] < D_REL) & valid_d[None, :],
                            other=0.0,
                            eviction_policy="evict_last",
                        )
                        bias = tl.dot(r_tile, proj_tile, out_dtype=tl.float32)
                    else:
                        rl_ptrs = (
                            rel_logits_ptr
                            + t_idx * stride_rl_t
                            + h_q_offs * stride_rl_h
                            + c0.to(tl.int64)
                        )[:, None] + offs_n[None, :]
                        bias = tl.load(
                            rl_ptrs,
                            mask=g_mask[:, None] & valid_d[None, :],
                            other=0.0,
                        ).to(tl.float32)
                else:
                    d_safe = tl.where(valid_d, d, 0).to(tl.int64)
                    if USE_FUSED_REL_PROJ:
                        proj_tile = tl.load(
                            rel_proj_ptr
                            + offs_r[:, None].to(tl.int64) * stride_rp_r
                            + d_safe[None, :],
                            mask=(offs_r[:, None] < D_REL) & valid_d[None, :],
                            other=0.0,
                            eviction_policy="evict_last",
                        )
                        bias = tl.dot(r_tile, proj_tile, out_dtype=tl.float32)
                    else:
                        bias = tl.load(
                            rel_logits_ptr
                            + t_idx * stride_rl_t
                            + h_q_offs[:, None] * stride_rl_h
                            + d_safe[None, :],
                            mask=g_mask[:, None] & valid_d[None, :],
                            other=0.0,
                        ).to(tl.float32)
                scores = scores + bias * _TL_LOG2E

                valid_k = (offs_k >= win_lo) & (offs_k < eff_kv_len)
                scores = tl.where(valid_k[None, :], scores, float("-inf"))

                m_new = tl.maximum(m_i, tl.max(scores, axis=1))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.math.exp2(m_i - m_safe)
                p = tl.math.exp2(scores - m_safe[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]

                v_tile = _load_kv_tile(
                    v_cache_h,
                    bt_row_ptr,
                    k_n,
                    offs_n,
                    offs_d,
                    eff_kv_len,
                    stride_kv_b,
                    stride_kv_t,
                    PAGE_SIZE,
                    SINGLE_PAGE_PER_TILE,
                    TWO_PAGES_PER_TILE,
                    True,
                )
                acc = tl.dot(p.to(tl.bfloat16), v_tile, acc, out_dtype=tl.float32)
                m_i = m_new

        valid_row = g_mask & (l_i > 0.0)
        inv_l = tl.where(valid_row, 1.0 / tl.where(valid_row, l_i, 1.0), 0.0)
        o_fp32 = acc * inv_l[:, None]
        lse_nat = tl.where(
            valid_row,
            (m_i + tl.math.log2(tl.where(valid_row, l_i, 1.0))) * _TL_LN2,
            float("-inf"),
        )

        if NUM_SPLITS_IS_ONE:
            if FUSE_SINK_GATE:
                s_val = tl.load(
                    sinks_ptr + t_idx * stride_s_t + h_q_offs * stride_s_h,
                    mask=g_mask,
                    other=0.0,
                ).to(tl.float32)
                sink_scale = tl.where(valid_row, tl.sigmoid(lse_nat - s_val), 0.0)
                g_val = tl.load(
                    gate_ptr
                    + t_idx * stride_g_t
                    + h_q_offs[:, None] * stride_g_h
                    + offs_d[None, :],
                    mask=g_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                out_val = (o_fp32 * sink_scale[:, None] * tl.sigmoid(g_val)).to(
                    tl.bfloat16
                )
                tl.store(
                    o_part_ptr
                    + t_idx * stride_op_t
                    + h_q_offs[:, None] * stride_op_h
                    + offs_d[None, :],
                    out_val,
                    mask=g_mask[:, None],
                )
            else:
                tl.store(
                    o_part_ptr
                    + t_idx * stride_op_t
                    + h_q_offs[:, None] * stride_op_h
                    + offs_d[None, :],
                    o_fp32.to(o_part_ptr.dtype.element_ty),
                    mask=g_mask[:, None],
                )
                tl.store(
                    lse_part_ptr + t_idx * stride_lp_t + h_q_offs * stride_lp_h,
                    lse_nat,
                    mask=g_mask,
                )
        else:
            s_i64 = split_id.to(tl.int64)
            tl.store(
                o_part_ptr
                + t_idx * stride_op_t
                + h_q_offs[:, None] * stride_op_h
                + s_i64 * stride_op_s
                + offs_d[None, :],
                o_fp32,
                mask=g_mask[:, None],
            )
            tl.store(
                lse_part_ptr
                + t_idx * stride_lp_t
                + h_q_offs * stride_lp_h
                + s_i64 * stride_lp_s,
                lse_nat,
                mask=g_mask,
            )

    @triton.jit(do_not_specialize=("num_splits",))
    def _inkling2_paged_decode_reduce_kernel(
        o_part_ptr,
        lse_part_ptr,
        gate_ptr,
        sinks_ptr,
        out_ptr,
        lse_out_ptr,
        stride_op_t: tl.int64,
        stride_op_h: tl.int64,
        stride_op_s: tl.int64,
        stride_lp_t: tl.int64,
        stride_lp_h: tl.int64,
        stride_lp_s: tl.int64,
        stride_g_t: tl.int64,
        stride_g_h: tl.int64,
        stride_s_t: tl.int64,
        stride_s_h: tl.int64,
        stride_out_t: tl.int64,
        stride_out_h: tl.int64,
        stride_lse_t: tl.int64,
        stride_lse_h: tl.int64,
        num_splits,
        HEAD_DIM: tl.constexpr,
        MAX_SPLITS_PAD: tl.constexpr,
        SPLIT_CHUNK: tl.constexpr,
        FUSE_SINK_GATE: tl.constexpr,
    ):
        # Grid: (T, H_q)
        t_idx = tl.program_id(0).to(tl.int64)
        h_q = tl.program_id(1).to(tl.int64)

        offs_s = tl.arange(0, MAX_SPLITS_PAD)
        s_mask = offs_s < num_splits
        lp_base = lse_part_ptr + t_idx * stride_lp_t + h_q * stride_lp_h
        lse_s = tl.load(
            lp_base + offs_s.to(tl.int64) * stride_lp_s,
            mask=s_mask,
            other=float("-inf"),
        )

        lse_max = tl.max(lse_s, axis=0)
        has_any = lse_max > float("-inf")
        lse_max_safe = tl.where(has_any, lse_max, 0.0)
        valid_s = s_mask & (lse_s > float("-inf"))
        exp_s = tl.where(valid_s, tl.math.exp(lse_s - lse_max_safe), 0.0)
        sum_exp = tl.sum(exp_s, axis=0)
        inv_sum = tl.where(has_any, 1.0 / tl.where(has_any, sum_exp, 1.0), 0.0)
        lse_nat = tl.where(
            has_any,
            lse_max_safe + tl.math.log(tl.where(has_any, sum_exp, 1.0)),
            float("-inf"),
        )

        offs_d = tl.arange(0, HEAD_DIM)
        op_base = o_part_ptr + t_idx * stride_op_t + h_q * stride_op_h

        if MAX_SPLITS_PAD <= SPLIT_CHUNK:
            w_s = exp_s * inv_sum
            o_s = tl.load(
                op_base + offs_s[:, None].to(tl.int64) * stride_op_s + offs_d[None, :],
                mask=valid_s[:, None],
                other=0.0,
            )
            o_acc = tl.sum(w_s[:, None] * o_s, axis=0)
        else:
            o_acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
            offs_c = tl.arange(0, SPLIT_CHUNK)
            for s0 in range(0, num_splits, SPLIT_CHUNK):
                s_idx = s0 + offs_c
                c_mask = s_idx < num_splits
                lse_c = tl.load(
                    lp_base + s_idx.to(tl.int64) * stride_lp_s,
                    mask=c_mask,
                    other=float("-inf"),
                )
                if tl.max(lse_c, axis=0) > float("-inf"):
                    valid_c = c_mask & (lse_c > float("-inf"))
                    w_c = tl.where(
                        valid_c, tl.math.exp(lse_c - lse_max_safe) * inv_sum, 0.0
                    )
                    o_c = tl.load(
                        op_base
                        + s_idx[:, None].to(tl.int64) * stride_op_s
                        + offs_d[None, :],
                        mask=valid_c[:, None],
                        other=0.0,
                    )
                    o_acc += tl.sum(w_c[:, None] * o_c, axis=0)

        if FUSE_SINK_GATE:
            s_val = tl.load(sinks_ptr + t_idx * stride_s_t + h_q * stride_s_h).to(
                tl.float32
            )
            sink_scale = tl.where(has_any, tl.sigmoid(lse_nat - s_val), 0.0)
            g_val = tl.load(
                gate_ptr + t_idx * stride_g_t + h_q * stride_g_h + offs_d
            ).to(tl.float32)
            out_bf16 = (o_acc * sink_scale * tl.sigmoid(g_val)).to(tl.bfloat16)
            tl.store(
                out_ptr + t_idx * stride_out_t + h_q * stride_out_h + offs_d, out_bf16
            )
        else:
            tl.store(
                out_ptr + t_idx * stride_out_t + h_q * stride_out_h + offs_d,
                o_acc.to(out_ptr.dtype.element_ty),
            )
            tl.store(lse_out_ptr + t_idx * stride_lse_t + h_q * stride_lse_h, lse_nat)


# =============================================================================
# Python Wrappers for Standalone & Module Use
# =============================================================================


def _require_triton() -> None:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for Inkling-2 CUDA attention kernels")


def fused_qkrv_prep_and_kv_write(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    q_l2_clip_scale: torch.Tensor,
    rel_l2_clip_scale: torch.Tensor,
    positions: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int = DEFAULT_HEAD_DIM,
    d_rel: int = DEFAULT_D_REL,
    is_local: bool = True,
    qk_l2_clip_threshold: float = DEFAULT_QK_L2_CLIP_THRESHOLD,
    rel_l2_clip_threshold: float = DEFAULT_REL_L2_CLIP_THRESHOLD,
    clip_eps: float = DEFAULT_RMS_NORM_EPS,
    rms_norm_eps: float = DEFAULT_RMS_NORM_EPS,
    log_scaling_n_floor: Optional[int] = DEFAULT_LOG_SCALING_N_FLOOR,
    log_scaling_alpha: float = DEFAULT_LOG_SCALING_ALPHA,
    kv_cache: Optional[Any] = None,
    block_size: Optional[int] = None,
    kv_layout: str = "HND",
    block_table: Optional[torch.Tensor] = None,
    batch_indices: Optional[torch.Tensor] = None,
    slot_mapping: Optional[torch.Tensor] = None,
    return_kv: bool = False,
    r_layout: str = "thd",
    single_batch: bool = False,
    prep_mode: str = "qkrv",
) -> Union[
    None,
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Fused FP32 L2Clip + global log-scaling + V unweighted RMSNorm + paged KV scatter-write.

    Accepts either 2D `[T, H*D]` (including direct strided slices of packed GEMM
    outputs) or 3D `[T, H, D]` BF16 inputs. ``prep_mode`` may be ``"qkrv"``,
    ``"qr_only"``, or ``"kv_only"`` (used when CP splits Q/R vs full KV tokens).
    """
    _require_triton()
    mode_map = {"qkrv": 0, "qr_only": 1, "kv_only": 2}
    if prep_mode not in mode_map:
        raise ValueError(f"Unsupported prep_mode={prep_mode!r}")
    prep_mode_id = mode_map[prep_mode]
    need_qr = prep_mode_id != 2
    need_kv = prep_mode_id != 1

    ref_t = q if need_qr else k
    num_tokens = ref_t.shape[0]
    device = ref_t.device

    def _row_head_strides(t: torch.Tensor, n_heads: int, dim: int) -> Tuple[int, int]:
        if t.dim() == 2:
            assert (
                t.stride(1) == 1
            ), f"Last dim must be contiguous, got stride {t.stride()}"
            return int(t.stride(0)), dim
        if t.dim() == 3:
            assert (
                t.stride(2) == 1
            ), f"Last dim must be contiguous, got stride {t.stride()}"
            return int(t.stride(0)), int(t.stride(1))
        raise ValueError(f"Expected 2D or 3D tensor, got {t.shape}")

    if need_qr:
        stride_qin_t, stride_qin_h = _row_head_strides(q, num_heads, head_dim)
        stride_rin_t, stride_rin_h = _row_head_strides(r, num_heads, d_rel)
        q_out = torch.empty(
            (num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        if r_layout == "thd":
            r_out = torch.empty(
                (num_tokens, num_heads, d_rel), dtype=torch.bfloat16, device=device
            )
            stride_rout_t, stride_rout_h = r_out.stride(0), r_out.stride(1)
        elif r_layout == "htd":
            r_out = torch.empty(
                (num_heads, num_tokens, d_rel), dtype=torch.bfloat16, device=device
            )
            stride_rout_t, stride_rout_h = r_out.stride(1), r_out.stride(0)
        else:
            raise ValueError(
                f"Unsupported r_layout={r_layout!r}; expected 'thd' or 'htd'"
            )
        qo_s0, qo_s1 = q_out.stride(0), q_out.stride(1)
        qs_s0 = q_l2_clip_scale.stride(0)
        rs_s0 = rel_l2_clip_scale.stride(0)
    else:
        q = k
        r = k
        q_l2_clip_scale = k
        rel_l2_clip_scale = k
        q_out = k
        r_out = k
        stride_qin_t = stride_qin_h = stride_rin_t = stride_rin_h = 0
        stride_rout_t = stride_rout_h = qo_s0 = qo_s1 = qs_s0 = rs_s0 = 0

    if need_kv:
        stride_kin_t, stride_kin_h = _row_head_strides(k, num_kv_heads, head_dim)
        stride_vin_t, stride_vin_h = _row_head_strides(v, num_kv_heads, head_dim)
    else:
        k = q
        v = q
        stride_kin_t = stride_kin_h = stride_vin_t = stride_vin_h = 0

    need_kv_out = need_kv and (return_kv or (kv_cache is None))
    if need_kv_out:
        k_out = torch.empty(
            (num_tokens, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        v_out = torch.empty(
            (num_tokens, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        stride_kout_t, stride_kout_h = k_out.stride(0), k_out.stride(1)
        stride_vout_t, stride_vout_h = v_out.stride(0), v_out.stride(1)
    else:
        k_out = q_out
        v_out = q_out
        stride_kout_t = stride_kout_h = stride_vout_t = stride_vout_h = 0

    write_kv_cache = need_kv and (kv_cache is not None)
    if write_kv_cache:
        k_cache, v_cache, resolved_bs = unpack_paged_kv_cache(
            kv_cache, num_kv_heads, head_dim, block_size=block_size, kv_layout=kv_layout
        )
        assert k_cache.stride(3) == 1 and v_cache.stride(3) == 1
        stride_kc_b, stride_kc_h, stride_kc_t = (
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
        )
        stride_vc_b, stride_vc_h, stride_vc_t = (
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
        )
        use_slot_mapping = slot_mapping is not None
        if not use_slot_mapping and block_table is None:
            raise ValueError(
                "kv_cache write requires either slot_mapping or block_table"
            )
        bt_tensor = block_table if block_table is not None else positions
        stride_bt_b = (
            bt_tensor.stride(0)
            if (block_table is not None and block_table.dim() == 2)
            else 0
        )
        sm_tensor = slot_mapping if slot_mapping is not None else positions
        has_batch_idx = (not use_slot_mapping) and (batch_indices is not None)
        bi_tensor = batch_indices if batch_indices is not None else positions
    else:
        k_cache = q_out
        v_cache = q_out
        resolved_bs = 64
        stride_kc_b = stride_kc_h = stride_kc_t = 0
        stride_vc_b = stride_vc_h = stride_vc_t = 0
        use_slot_mapping = False
        bt_tensor = positions
        stride_bt_b = 0
        sm_tensor = positions
        has_batch_idx = False
        bi_tensor = positions

    use_log_scale = (
        need_qr
        and (not is_local)
        and (log_scaling_n_floor is not None)
        and (log_scaling_n_floor > 0)
        and (log_scaling_alpha != 0.0)
    )
    inv_log_floor = (1.0 / float(log_scaling_n_floor)) if use_log_scale else 0.0

    d_rel_pad = max(16, _next_power_of_2(d_rel))

    if num_tokens > 0:
        if num_tokens >= 256:
            block_t = 8
        elif num_tokens >= 32:
            block_t = 4
        elif num_tokens >= 4:
            block_t = 2
        else:
            block_t = 1
        use_single_batch = single_batch and write_kv_cache and (not use_slot_mapping)
        grid_heads = (
            (num_heads + num_kv_heads)
            if prep_mode_id == 0
            else (num_heads if prep_mode_id == 1 else num_kv_heads)
        )
        grid = ((num_tokens + block_t - 1) // block_t, grid_heads)
        dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(device)
        launch_triton_fast(
            _fused_qkrv_prep_and_kv_write_kernel,
            grid,
            (
                q,
                k,
                v,
                r,
                q_l2_clip_scale,
                rel_l2_clip_scale,
                positions,
                bi_tensor,
                bt_tensor,
                sm_tensor,
                q_out,
                r_out,
                k_cache,
                v_cache,
                k_out,
                v_out,
                stride_qin_t,
                stride_qin_h,
                stride_kin_t,
                stride_kin_h,
                stride_vin_t,
                stride_vin_h,
                stride_rin_t,
                stride_rin_h,
                qs_s0,
                rs_s0,
                qo_s0,
                qo_s1,
                stride_rout_t,
                stride_rout_h,
                stride_kout_t,
                stride_kout_h,
                stride_vout_t,
                stride_vout_h,
                stride_kc_b,
                stride_kc_h,
                stride_kc_t,
                stride_vc_b,
                stride_vc_h,
                stride_vc_t,
                stride_bt_b,
                num_tokens,
                float(qk_l2_clip_threshold),
                float(rel_l2_clip_threshold),
                float(clip_eps),
                float(rms_norm_eps),
                float(inv_log_floor),
                float(log_scaling_alpha),
            ),
            {
                "H_Q": num_heads,
                "HEAD_DIM": head_dim,
                "D_REL": d_rel,
                "D_REL_PAD": d_rel_pad,
                "PAGE_SIZE": resolved_bs,
                "USE_LOG_SCALE": use_log_scale,
                "WRITE_KV_CACHE": write_kv_cache,
                "USE_SLOT_MAPPING": use_slot_mapping,
                "SINGLE_BATCH": use_single_batch,
                "HAS_BATCH_IDX": has_batch_idx,
                "WRITE_KV_OUT": need_kv_out,
                "BLOCK_T": block_t,
                "PREP_MODE": prep_mode_id,
            },
            num_warps=1,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            num_stages=2,
            spec_key=(
                triton_ptr_spec(
                    q,
                    k,
                    v,
                    r,
                    q_l2_clip_scale,
                    rel_l2_clip_scale,
                    positions,
                    bi_tensor,
                    bt_tensor,
                    sm_tensor,
                    q_out,
                    r_out,
                    k_cache,
                    v_cache,
                    k_out,
                    v_out,
                ),
                _stride_spec(
                    stride_qin_t,
                    stride_qin_h,
                    stride_kin_t,
                    stride_kin_h,
                    stride_vin_t,
                    stride_vin_h,
                    stride_rin_t,
                    stride_rin_h,
                    qs_s0,
                    rs_s0,
                    qo_s0,
                    qo_s1,
                    stride_rout_t,
                    stride_rout_h,
                    stride_kout_t,
                    stride_kout_h,
                    stride_vout_t,
                    stride_vout_h,
                    stride_kc_b,
                    stride_kc_h,
                    stride_kc_t,
                    stride_vc_b,
                    stride_vc_h,
                    stride_vc_t,
                    stride_bt_b,
                ),
            ),
        )

    if prep_mode_id == 2:
        return (k_out, v_out) if need_kv_out else None
    if prep_mode_id == 0 and need_kv_out:
        return q_out, k_out, v_out, r_out
    return q_out, r_out


def fused_sink_gate_epilogue(
    o_raw: torch.Tensor,
    lse: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute `O_gated = O_raw * sigmoid(LSE_natural - sink) * sigmoid(gate)` in FP32 -> BF16.

    Args:
        o_raw: `[T, H_q, D]` (BF16 or FP32)
        lse: `[T, H_q]` (FP32 natural-log LSE)
        gate: `[T, H_q * D]` or `[T, H_q, D]` (BF16, arbitrary row stride allowed)
        sinks: `[T, H_q]` (BF16 or FP32, arbitrary row stride allowed)
        out: Optional pre-allocated `[T, H_q * D]` BF16 output tensor.

    Returns:
        `o_gated`: `[T, H_q * D]` contiguous BF16 tensor ready for `wo_ud`.
    """
    _require_triton()
    num_tokens, num_heads, head_dim = o_raw.shape
    if gate.dim() == 2:
        assert gate.stride(1) == 1
        stride_g_t, stride_g_h = int(gate.stride(0)), head_dim
    elif gate.dim() == 3:
        assert gate.stride(2) == 1
        stride_g_t, stride_g_h = int(gate.stride(0)), int(gate.stride(1))
    else:
        raise ValueError(f"Expected 2D or 3D gate tensor, got {gate.shape}")

    if out is None:
        out = torch.empty(
            (num_tokens, num_heads * head_dim),
            dtype=torch.bfloat16,
            device=o_raw.device,
        )
    out_3d = out.view(num_tokens, num_heads, head_dim)

    if num_tokens > 0:
        grid = (num_tokens, num_heads)
        dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(o_raw.device)
        launch_triton_fast(
            _fused_sink_gate_epilogue_kernel,
            grid,
            (
                o_raw,
                lse,
                gate,
                sinks,
                out_3d,
                o_raw.stride(0),
                o_raw.stride(1),
                lse.stride(0),
                lse.stride(1),
                stride_g_t,
                stride_g_h,
                sinks.stride(0),
                sinks.stride(1),
                out_3d.stride(0),
                out_3d.stride(1),
            ),
            {"HEAD_DIM": head_dim},
            num_warps=1,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            num_stages=2,
            spec_key=(
                triton_ptr_spec(o_raw, lse, gate, sinks, out_3d),
                _stride_spec(
                    o_raw.stride(0),
                    o_raw.stride(1),
                    lse.stride(0),
                    lse.stride(1),
                    stride_g_t,
                    stride_g_h,
                    sinks.stride(0),
                    sinks.stride(1),
                    out_3d.stride(0),
                    out_3d.stride(1),
                ),
            ),
        )
    return out


def shear_rel_logits(
    rel_ht: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Shear `[H_q, T, rel_extent]` relative bias into `[H_q, rel_extent, T]` for SM103 tcgen05.

    Maps `(h_q, t, d) -> (h_q, s, t)` with `s = (positions[t] - d) mod rel_extent`,
    aligning consecutive query tokens `t` contiguously along the last dimension so
    Blackwell tcgen05's 1-thread-per-row TMEM layout achieves 100% coalesced reads
    at key slot `s = p_k mod rel_extent`.

    Allocates backing stride `T_pad = cdiv(T, BT) * BT` (zero-filled in `[T, T_pad)`)
    and returns the `[H_q, rel_extent, T]` slice so prefill can issue unmasked 16-byte
    aligned `cp.async` bias loads even for non-multiple-of-128 `T` and inside CUDA Graphs.
    """
    _require_triton()
    num_heads, num_tokens, rel_extent = rel_ht.shape
    if num_tokens == 0:
        return torch.empty(
            (num_heads, rel_extent, 0), dtype=rel_ht.dtype, device=rel_ht.device
        )
    bt = 128 if num_tokens > 64 else 64
    bs = 32
    t_pad = ((num_tokens + bt - 1) // bt) * bt
    buf = torch.empty(
        (num_heads, rel_extent, t_pad), dtype=rel_ht.dtype, device=rel_ht.device
    )
    rel_pow2 = (rel_extent & (rel_extent - 1)) == 0
    grid = (t_pad // bt, (rel_extent + bs - 1) // bs, num_heads)
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(rel_ht.device)
    rel_s0, rel_s1 = rel_ht.stride(0), rel_ht.stride(1)
    buf_s0, buf_s1 = buf.stride(0), buf.stride(1)
    launch_triton_fast(
        _shear_rel_logits_kernel,
        grid,
        (
            rel_ht,
            positions,
            buf,
            rel_s0,
            rel_s1,
            buf_s0,
            buf_s1,
            num_tokens,
        ),
        {
            "REL_EXTENT": rel_extent,
            "REL_EXTENT_POW2": rel_pow2,
            "BT": bt,
            "BS": bs,
        },
        num_warps=4,
        stream_ptr=stream_ptr,
        dev_idx=dev_idx,
        capturing=capturing,
        num_stages=2,
        spec_key=(
            triton_ptr_spec(rel_ht, positions, buf),
            _stride_spec(rel_s0, rel_s1, buf_s0, buf_s1),
        ),
    )
    return buf[:, :, :num_tokens]


def inkling2_paged_prefill_attn(
    q: torch.Tensor,
    kv_cache: Any,
    rel_logits: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    is_local: bool,
    sliding_window_size: int = DEFAULT_SLIDING_WINDOW_SIZE,
    rel_extent: int = DEFAULT_REL_EXTENT,
    scale: Optional[float] = None,
    block_size: Optional[int] = None,
    kv_layout: str = "HND",
    max_q_len: Optional[int] = None,
    out_dtype: torch.dtype = torch.float32,
    gate: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    rel_sheared: bool = False,
    q_positions: Optional[torch.Tensor] = None,
    k_cur: Optional[torch.Tensor] = None,
    v_cur: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    block_m: Optional[int] = None,
    block_n: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """SM103 Blackwell-tuned varlen/chunked-prefill paged relative-bias attention.

    Args:
        q: `[T, H_q, D]` BF16 query states.
        kv_cache: RTP-LLM `LayerKVCache`, 5D/2D paged buffer, or `(k_cache, v_cache)`.
        rel_logits: Either standard `[T, H_q, rel_extent]` (`rel_sheared=False`) or
            presheared `[H_q, rel_extent, T]` (`rel_sheared=True`, ~4x faster Local &
            ~2.3x faster Global on Blackwell SM103).
        cu_seqlens_q: `[B + 1]` int32 cumulative query lengths.
        kv_lens: `[B]` int32 total KV lengths (prefix + current chunk) per request.
        block_table: `[B, max_blocks]` int32 physical page table.
        is_local: True for SWA-1024 local layers, False for full causal global layers.
        gate, sinks: Optional; when BOTH are provided, fuses the per-token sink +
            output-gate epilogue directly into the kernel store and returns
            `o_gated: [T, H_q * D]` BF16 (saving a full HBM round-trip!).

    Returns:
        - `(o_raw [T, H_q, D], lse_natural [T, H_q] fp32)` when `gate is None`.
        - `o_gated [T, H_q * D]` BF16 when both `gate` and `sinks` are provided.
    """
    _require_triton()
    num_tokens, num_heads, head_dim = q.shape
    batch_size = int(kv_lens.shape[0])

    k_cache, v_cache, page_size = _unpack_with_inferred_heads(
        kv_cache, head_dim, block_size, kv_layout
    )
    num_kv_heads = int(k_cache.shape[1])
    if (
        k_cache.stride(0) != v_cache.stride(0)
        or k_cache.stride(1) != v_cache.stride(1)
        or k_cache.stride(2) != v_cache.stride(2)
        or k_cache.stride(3) != 1
        or v_cache.stride(3) != 1
    ):
        raise ValueError(
            "k_cache and v_cache must have matching unit-last-dim strides, "
            f"got {k_cache.stride()} vs {v_cache.stride()}"
        )
    assert num_heads % num_kv_heads == 0
    gqa_group = num_heads // num_kv_heads

    if scale is None:
        scale = head_dim**-0.5
    qk_scale_log2 = float(scale * _LOG2E)

    is_capturing = torch.cuda.is_current_stream_capturing()
    if max_q_len is None:
        if batch_size == 1 or is_capturing:
            max_q_len = num_tokens
        else:
            max_q_len = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item())

    # SM103-tuned tile selection:
    # - Tiny chunks (max_q_len <= 128): BM=32 fills SMs (2-2.4x faster at T=128!).
    # - Sheared with low CTA count (< 2 SM waves at BM=128, e.g. Mini T=1024 or TP4/TP8 T=4096):
    #   BM=64 doubles CTA parallelism and eliminates causal wave-tail (1.4-1.55x faster!).
    # - Standard large sheared prefill: BM=128, BN=64, warps=4, stages=2 hits 2 concurrent
    #   CTAs/SM on B300 (~780 TFLOPS Global, ~329 TFLOPS Local!).
    if block_m is None:
        if max_q_len <= 128:
            eff_block_m = 32
        elif is_local and not rel_sheared:
            eff_block_m = 64
        elif rel_sheared:
            num_sms = _get_device_sm_count(q.device) if q.device.type == "cuda" else 148
            ctas_128 = num_heads * batch_size * ((max_q_len + 127) // 128)
            eff_block_m = 64 if ctas_128 < (num_sms * 2) else 128
        else:
            eff_block_m = 128
    else:
        eff_block_m = int(block_m)
    eff_block_n = block_n
    eff_warps = num_warps
    single_page_per_tile = (page_size % eff_block_n) == 0
    two_pages_per_tile = (not single_page_per_tile) and (eff_block_n == 2 * page_size)
    rel_extent_pow2 = (rel_extent & (rel_extent - 1)) == 0
    # cu_seqlens_q[0] is always 0 for batch_size == 1 (even under CUDA Graph capture),
    # and q_len is still loaded dynamically from cu_seqlens_q[1] on device.
    single_seq = batch_size == 1

    # Unmasked 16-byte aligned cp.async bias load is safe iff SINGLE_SEQ (q_start=0)
    # and rel_logits has padded stride_1 >= ceil(max_q_len / BM) * BM with backing storage.
    aligned_m = ((max_q_len + eff_block_m - 1) // eff_block_m) * eff_block_m
    bias_unmasked = False
    if rel_sheared and single_seq and num_tokens > 0 and max_q_len > 0:
        req_elems = (
            rel_logits.storage_offset()
            + (num_heads - 1) * rel_logits.stride(0)
            + (rel_extent - 1) * rel_logits.stride(1)
            + aligned_m
        )
        bias_unmasked = (
            (rel_logits.stride(2) == 1)
            and (rel_logits.stride(1) >= aligned_m)
            and ((rel_logits.stride(1) % 8) == 0)
            and ((rel_logits.stride(0) % 8) == 0)
            and ((rel_logits.storage_offset() % 8) == 0)
            and (
                rel_logits.untyped_storage().size()
                >= req_elems * rel_logits.element_size()
            )
        )

    fuse_sink_gate = (gate is not None) and (sinks is not None)
    if fuse_sink_gate:
        assert gate is not None and sinks is not None
        out_2d = torch.empty(
            (num_tokens, num_heads * head_dim), dtype=torch.bfloat16, device=q.device
        )
        out_3d = out_2d.view(num_tokens, num_heads, head_dim)
        lse = q  # unused placeholder
        stride_lse_t = stride_lse_h = 0
        if gate.dim() == 2:
            stride_g_t, stride_g_h = int(gate.stride(0)), head_dim
        else:
            stride_g_t, stride_g_h = int(gate.stride(0)), int(gate.stride(1))
        stride_s_t, stride_s_h = int(sinks.stride(0)), int(sinks.stride(1))
        gate_t, sinks_t = gate, sinks
    else:
        out_3d = torch.empty(
            (num_tokens, num_heads, head_dim), dtype=out_dtype, device=q.device
        )
        lse = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=q.device)
        stride_lse_t, stride_lse_h = lse.stride(0), lse.stride(1)
        stride_g_t = stride_g_h = stride_s_t = stride_s_h = 0
        gate_t = sinks_t = q

    has_cur_kv = (k_cur is not None) and (v_cur is not None)
    if (k_cur is None) != (v_cur is None):
        raise ValueError("k_cur and v_cur must either both be provided or both be None")
    if has_cur_kv:
        assert k_cur is not None and v_cur is not None
        if k_cur.stride(2) != 1 or v_cur.stride(2) != 1:
            raise ValueError(
                f"k_cur and v_cur must have unit last-dim stride, got {k_cur.stride()} and {v_cur.stride()}"
            )
        k_cur_t, v_cur_t = k_cur, v_cur
        cu_kv_t = cu_seqlens_kv if cu_seqlens_kv is not None else cu_seqlens_q
        skc0, skc1 = int(k_cur.stride(0)), int(k_cur.stride(1))
        svc0, svc1 = int(v_cur.stride(0)), int(v_cur.stride(1))
    else:
        k_cur_t, v_cur_t = k_cache, v_cache
        cu_kv_t = cu_seqlens_q
        skc0 = skc1 = svc0 = svc1 = 0

    if num_tokens > 0 and max_q_len > 0:
        max_m_blocks = (max_q_len + eff_block_m - 1) // eff_block_m
        grid = (num_heads, max_m_blocks, batch_size)
        dev_idx, stream_ptr, _ = get_cuda_launch_ctx(q.device)
        sq0, sq1 = q.stride(0), q.stride(1)
        sk0, sk1, sk2 = k_cache.stride(0), k_cache.stride(1), k_cache.stride(2)
        sr0, sr1 = rel_logits.stride(0), rel_logits.stride(1)
        sbt0 = block_table.stride(0)
        so0, so1 = out_3d.stride(0), out_3d.stride(1)
        has_q_positions = q_positions is not None
        q_pos_tensor = q_positions if q_positions is not None else kv_lens
        launch_triton_fast(
            _inkling2_paged_prefill_attn_kernel,
            grid,
            (
                q,
                k_cache,
                v_cache,
                k_cur_t,
                v_cur_t,
                rel_logits,
                cu_seqlens_q,
                cu_kv_t,
                kv_lens,
                block_table,
                gate_t,
                sinks_t,
                out_3d,
                lse,
                q_pos_tensor,
                sq0,
                sq1,
                sk0,
                sk1,
                sk2,
                skc0,
                skc1,
                svc0,
                svc1,
                sr0,
                sr1,
                sbt0,
                stride_g_t,
                stride_g_h,
                stride_s_t,
                stride_s_h,
                so0,
                so1,
                stride_lse_t,
                stride_lse_h,
                qk_scale_log2,
            ),
            {
                "GQA_GROUP": gqa_group,
                "HEAD_DIM": head_dim,
                "PAGE_SIZE": page_size,
                "REL_EXTENT": rel_extent,
                "REL_EXTENT_POW2": rel_extent_pow2,
                "SLIDING_WINDOW": sliding_window_size,
                "IS_LOCAL": is_local,
                "SINGLE_PAGE_PER_TILE": single_page_per_tile,
                "TWO_PAGES_PER_TILE": two_pages_per_tile,
                "REL_SHEARED": rel_sheared,
                "BIAS_UNMASKED": bias_unmasked,
                "SINGLE_SEQ": single_seq,
                "FUSE_SINK_GATE": fuse_sink_gate,
                "BLOCK_M": eff_block_m,
                "BLOCK_N": eff_block_n,
                "HAS_Q_POSITIONS": has_q_positions,
                "HAS_CUR_KV": has_cur_kv,
            },
            num_warps=eff_warps,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=is_capturing,
            num_stages=num_stages,
            spec_key=(
                triton_ptr_spec(
                    q,
                    k_cache,
                    v_cache,
                    k_cur_t,
                    v_cur_t,
                    rel_logits,
                    cu_seqlens_q,
                    cu_kv_t,
                    kv_lens,
                    block_table,
                    gate_t,
                    sinks_t,
                    out_3d,
                    lse,
                    q_pos_tensor,
                ),
                _stride_spec(
                    sq0,
                    sq1,
                    sk0,
                    sk1,
                    sk2,
                    skc0,
                    skc1,
                    svc0,
                    svc1,
                    sr0,
                    sr1,
                    sbt0,
                    stride_g_t,
                    stride_g_h,
                    stride_s_t,
                    stride_s_h,
                    so0,
                    so1,
                    stride_lse_t,
                    stride_lse_h,
                ),
            ),
        )

    if fuse_sink_gate:
        return out_2d
    return out_3d, lse


def inkling2_paged_decode_attn(
    q: torch.Tensor,
    kv_cache: Any,
    kv_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    is_local: bool,
    r: Optional[torch.Tensor] = None,
    rel_logits_proj: Optional[torch.Tensor] = None,
    rel_logits: Optional[torch.Tensor] = None,
    batch_indices: Optional[torch.Tensor] = None,
    q_positions: Optional[torch.Tensor] = None,
    sliding_window_size: int = DEFAULT_SLIDING_WINDOW_SIZE,
    rel_extent: int = DEFAULT_REL_EXTENT,
    scale: Optional[float] = None,
    block_size: Optional[int] = None,
    kv_layout: str = "HND",
    num_splits: Optional[int] = None,
    max_kv_len: Optional[int] = None,
    out_dtype: torch.dtype = torch.float32,
    gate: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    rel_reversed: bool = False,
    block_n: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: int = 2,
) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """SM103 Blackwell-tuned Split-KV GQA-packed paged decode & multi-token verify attention.

    100% CUDA-Graph safe (zero host `.item()` syncs, zero dynamic host branching).

    Relative bias can be supplied EITHER:
      - Fused on-the-fly: `(r [T, H_q, 16], rel_logits_proj [16, 1024])` — zero
        decode `rel_logits` GEMM launch and zero `[T, H_q, 1024]` HBM allocation!
      - Precomputed: `rel_logits [T, H_q, 1024]`.

    Args:
        q: `[T, H_q, D]` BF16 query states (`T == B` for decode, `T == sum(q_lens)` for verify).
        kv_cache: RTP-LLM `LayerKVCache`, 5D paged buffer, or `(k_cache, v_cache)`.
        kv_lens: `[B]` int32 total KV lengths per request.
        block_table: `[B, max_blocks]` int32 physical page table.
        batch_indices: Optional `[T]` int32 mapping token `t -> request b` (omit if `T == B`).
        q_positions: Optional `[T]` int32 query position per token (omit for `p_q = kv_len - 1`).
        gate, sinks: Optional; when BOTH are provided, fuses per-token sink + gate
            directly into Stage 1 (`num_splits == 1`) or Stage 2 reduction (`num_splits > 1`)
            and returns `o_gated: [T, H_q * D]` BF16.

    Returns:
        - `(o_raw [T, H_q, D], lse_natural [T, H_q] fp32)` when `gate is None`.
        - `o_gated [T, H_q * D]` BF16 when both `gate` and `sinks` are provided.
    """
    _require_triton()
    num_tokens, num_heads, head_dim = q.shape

    use_fused_rel_proj = (r is not None) and (rel_logits_proj is not None)
    if not use_fused_rel_proj and rel_logits is None:
        raise ValueError("Must supply either (r, rel_logits_proj) or rel_logits")

    k_cache, v_cache, page_size = _unpack_with_inferred_heads(
        kv_cache, head_dim, block_size, kv_layout
    )
    num_kv_heads = int(k_cache.shape[1])
    if (
        k_cache.stride(0) != v_cache.stride(0)
        or k_cache.stride(1) != v_cache.stride(1)
        or k_cache.stride(2) != v_cache.stride(2)
        or k_cache.stride(3) != 1
        or v_cache.stride(3) != 1
    ):
        raise ValueError(
            "k_cache and v_cache must have matching unit-last-dim strides, "
            f"got {k_cache.stride()} vs {v_cache.stride()}"
        )
    assert num_heads % num_kv_heads == 0
    gqa_group = num_heads // num_kv_heads
    g_pad = max(16, _next_power_of_2(gqa_group))

    if scale is None:
        scale = head_dim**-0.5
    qk_scale_log2 = float(scale * _LOG2E)

    # Derive static max_kv_len upper bound from block_table width (no GPU sync!).
    table_cap = int(block_table.shape[1]) * page_size
    eff_max_kv = min(max_kv_len, table_cap) if max_kv_len is not None else table_cap

    # SM103-tuned BLOCK_N & num_warps selection (pure host metadata, 100% CUDA-Graph safe):
    # - BN=64 matches PAGE_SIZE=64 1-to-1 (SINGLE_PAGE_PER_TILE, ~36 KB SMEM).
    # - Phase-2 rel-bias-dominated regimes (is_local or eff_max_kv <= 1024) prefer nw=4
    #   for 3x tl.dot throughput; long Global Phase-1 bandwidth regimes prefer nw=2 (up to
    #   6 resident CTAs/SM -> 6.4-7.16 TB/s HBM3e!).
    eff_block_n = 64 if block_n is None else int(block_n)
    if num_warps is None:
        tiles = num_tokens * num_kv_heads
        if is_local:
            eff_local_kv = min(sliding_window_size, eff_max_kv)
            eff_warps = (
                2 if (tiles >= 256 or (tiles <= 16 and eff_local_kv <= 1024)) else 4
            )
        else:
            eff_warps = (
                4 if (eff_max_kv <= 1024 or (tiles <= 64 and eff_max_kv <= 8192)) else 2
            )
    else:
        eff_warps = int(num_warps)

    if num_splits is None:
        num_splits = select_decode_num_splits(
            num_tokens,
            num_kv_heads,
            is_local=is_local,
            sliding_window_size=sliding_window_size,
            max_kv_len=eff_max_kv,
            block_n=eff_block_n,
            device=q.device,
        )
    num_splits = max(1, int(num_splits))

    single_page_per_tile = (page_size % eff_block_n) == 0
    two_pages_per_tile = (not single_page_per_tile) and (eff_block_n == 2 * page_size)
    fuse_sink_gate = (gate is not None) and (sinks is not None)

    if use_fused_rel_proj:
        assert r is not None and rel_logits_proj is not None
        d_rel = int(r.shape[2])
        d_rel_pad = max(16, _next_power_of_2(d_rel))
        r_t, rp_t, rl_t = r, rel_logits_proj, q
        stride_r_t, stride_r_h = r.stride(0), r.stride(1)
        stride_rp_r = rel_logits_proj.stride(0)
        stride_rl_t = stride_rl_h = 0
    else:
        assert rel_logits is not None
        d_rel = DEFAULT_D_REL
        d_rel_pad = 16
        r_t, rp_t, rl_t = q, q, rel_logits
        stride_r_t = stride_r_h = stride_rp_r = 0
        stride_rl_t, stride_rl_h = rel_logits.stride(0), rel_logits.stride(1)

    has_batch_idx = batch_indices is not None
    bi_t = batch_indices if batch_indices is not None else kv_lens
    has_q_pos = q_positions is not None
    qp_t = q_positions if q_positions is not None else kv_lens

    if fuse_sink_gate:
        assert gate is not None and sinks is not None
        out_2d = torch.empty(
            (num_tokens, num_heads * head_dim), dtype=torch.bfloat16, device=q.device
        )
        out_3d = out_2d.view(num_tokens, num_heads, head_dim)
        lse_out = q  # unused
        stride_lse_t = stride_lse_h = 0
        if gate.dim() == 2:
            stride_g_t, stride_g_h = int(gate.stride(0)), head_dim
        else:
            stride_g_t, stride_g_h = int(gate.stride(0)), int(gate.stride(1))
        stride_s_t, stride_s_h = int(sinks.stride(0)), int(sinks.stride(1))
        gate_t, sinks_t = gate, sinks
    else:
        out_3d = torch.empty(
            (num_tokens, num_heads, head_dim), dtype=out_dtype, device=q.device
        )
        lse_out = torch.empty(
            (num_tokens, num_heads), dtype=torch.float32, device=q.device
        )
        stride_lse_t, stride_lse_h = lse_out.stride(0), lse_out.stride(1)
        stride_g_t = stride_g_h = stride_s_t = stride_s_h = 0
        gate_t = sinks_t = q

    if num_tokens == 0:
        return out_2d if fuse_sink_gate else (out_3d, lse_out)

    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(q.device)
    sq0, sq1 = q.stride(0), q.stride(1)
    sk0, sk1, sk2 = k_cache.stride(0), k_cache.stride(1), k_cache.stride(2)
    sbt0 = block_table.stride(0)

    def _splitk_launch(
        dst_o,
        dst_lse,
        dst_s0,
        dst_s1,
        dst_s2,
        l_s0,
        l_s1,
        l_s2,
        splits_val,
        one_split,
        fuse_sg,
    ):
        launch_triton_fast(
            _inkling2_paged_decode_splitk_kernel,
            (num_tokens, num_kv_heads, splits_val),
            (
                q,
                k_cache,
                v_cache,
                r_t,
                rp_t,
                rl_t,
                kv_lens,
                block_table,
                bi_t,
                qp_t,
                gate_t,
                sinks_t,
                dst_o,
                dst_lse,
                sq0,
                sq1,
                sk0,
                sk1,
                sk2,
                stride_r_t,
                stride_r_h,
                stride_rp_r,
                stride_rl_t,
                stride_rl_h,
                sbt0,
                stride_g_t,
                stride_g_h,
                stride_s_t,
                stride_s_h,
                dst_s0,
                dst_s1,
                dst_s2,
                l_s0,
                l_s1,
                l_s2,
                qk_scale_log2,
                splits_val,
            ),
            {
                "GQA_GROUP": gqa_group,
                "G_PAD": g_pad,
                "HEAD_DIM": head_dim,
                "D_REL": d_rel,
                "D_REL_PAD": d_rel_pad,
                "PAGE_SIZE": page_size,
                "REL_EXTENT": rel_extent,
                "SLIDING_WINDOW": sliding_window_size,
                "IS_LOCAL": is_local,
                "SINGLE_PAGE_PER_TILE": single_page_per_tile,
                "TWO_PAGES_PER_TILE": two_pages_per_tile,
                "REL_REVERSED": rel_reversed,
                "USE_FUSED_REL_PROJ": use_fused_rel_proj,
                "HAS_BATCH_IDX": has_batch_idx,
                "HAS_Q_POS": has_q_pos,
                "NUM_SPLITS_IS_ONE": one_split,
                "FUSE_SINK_GATE": fuse_sg,
                "BLOCK_N": eff_block_n,
            },
            num_warps=eff_warps,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            num_stages=num_stages,
            spec_key=(
                triton_ptr_spec(
                    q,
                    k_cache,
                    v_cache,
                    r_t,
                    rp_t,
                    rl_t,
                    kv_lens,
                    block_table,
                    bi_t,
                    qp_t,
                    gate_t,
                    sinks_t,
                    dst_o,
                    dst_lse,
                ),
                _stride_spec(
                    sq0,
                    sq1,
                    sk0,
                    sk1,
                    sk2,
                    stride_r_t,
                    stride_r_h,
                    stride_rp_r,
                    stride_rl_t,
                    stride_rl_h,
                    sbt0,
                    stride_g_t,
                    stride_g_h,
                    stride_s_t,
                    stride_s_h,
                    dst_s0,
                    dst_s1,
                    dst_s2,
                    l_s0,
                    l_s1,
                    l_s2,
                ),
            ),
        )

    if num_splits == 1:
        _splitk_launch(
            out_3d,
            lse_out,
            out_3d.stride(0),
            out_3d.stride(1),
            0,
            stride_lse_t,
            stride_lse_h,
            0,
            1,
            True,
            fuse_sink_gate,
        )
    else:
        o_part = torch.empty(
            (num_tokens, num_heads, num_splits, head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        lse_part = torch.empty(
            (num_tokens, num_heads, num_splits), dtype=torch.float32, device=q.device
        )

        op0, op1, op2 = o_part.stride(0), o_part.stride(1), o_part.stride(2)
        lp0, lp1, lp2 = lse_part.stride(0), lse_part.stride(1), lse_part.stride(2)
        _splitk_launch(
            o_part,
            lse_part,
            op0,
            op1,
            op2,
            lp0,
            lp1,
            lp2,
            num_splits,
            False,
            False,
        )

        max_splits_pad = _next_power_of_2(num_splits)
        grid2 = (num_tokens, num_heads)
        launch_triton_fast(
            _inkling2_paged_decode_reduce_kernel,
            grid2,
            (
                o_part,
                lse_part,
                gate_t,
                sinks_t,
                out_3d,
                lse_out,
                op0,
                op1,
                op2,
                lp0,
                lp1,
                lp2,
                stride_g_t,
                stride_g_h,
                stride_s_t,
                stride_s_h,
                out_3d.stride(0),
                out_3d.stride(1),
                stride_lse_t,
                stride_lse_h,
                num_splits,
            ),
            {
                "HEAD_DIM": head_dim,
                "MAX_SPLITS_PAD": max_splits_pad,
                "SPLIT_CHUNK": 32,
                "FUSE_SINK_GATE": fuse_sink_gate,
            },
            num_warps=1,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            num_stages=2,
            spec_key=(
                triton_ptr_spec(o_part, lse_part, gate_t, sinks_t, out_3d, lse_out),
                _stride_spec(
                    op0,
                    op1,
                    op2,
                    lp0,
                    lp1,
                    lp2,
                    stride_g_t,
                    stride_g_h,
                    stride_s_t,
                    stride_s_h,
                    out_3d.stride(0),
                    out_3d.stride(1),
                    stride_lse_t,
                    stride_lse_h,
                ),
            ),
        )

    if fuse_sink_gate:
        return out_2d
    return out_3d, lse_out


# =============================================================================
# Inkling2Attention Module
# =============================================================================


@functools.singledispatch
def _inspect_sconv_target(fn: Any) -> Any:
    return fn


@_inspect_sconv_target.register(nn.Module)
def _inspect_sconv_nn_module(fn: nn.Module) -> Any:
    return fn.forward


@functools.singledispatch
def _inspect_sconv_callable(fn: Any) -> Tuple[bool, bool, bool]:
    if fn is None:
        return False, False, False
    target = _inspect_sconv_target(fn)
    try:
        sig = inspect.signature(target)
        params = sig.parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        has_dyn = ("dynamic_input" in params) or has_var_kw
        has_dyn_w = "dyn_w" in params
        return has_dyn, has_var_kw, has_dyn_w
    except (TypeError, ValueError):
        return False, False, False


@_inspect_sconv_callable.register(Inkling2SconvCaller)
def _inspect_sconv_caller_caps(fn: Inkling2SconvCaller) -> Tuple[bool, bool, bool]:
    return fn.sconv_caps


@functools.singledispatch
def _unwrap_dyn_sconv_dispatch(fn: Any) -> Optional[Inkling2DynamicShortConvolution]:
    return None


@_unwrap_dyn_sconv_dispatch.register(Inkling2DynamicShortConvolution)
def _unwrap_dyn_sconv_direct(
    fn: Inkling2DynamicShortConvolution,
) -> Optional[Inkling2DynamicShortConvolution]:
    return fn


@_unwrap_dyn_sconv_dispatch.register(Inkling2SconvCaller)
def _unwrap_dyn_sconv_caller(
    fn: Inkling2SconvCaller,
) -> Optional[Inkling2DynamicShortConvolution]:
    return fn.unwrap_dynamic()


class Inkling2Attention(nn.Module):
    """Inkling-2 Attention Layer (Local SWA-1024 and Global Log-Scaled).

    Supports both Inkling-2-Small (48Q/8KV, 4608H) and Inkling-2-Mini (24Q/8KV,
    2304H), single-stream (1 packed GEMM) and 3-stream (Q-packed + K + V GEMMs),
    pluggable K/V short convolution, TP in {1, 2, 4, 8}, paged KV cache, and
    100% CUDA-Graph capturable decode/verify.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        *,
        is_local: bool,
        head_dim: int = DEFAULT_HEAD_DIM,
        d_rel: int = DEFAULT_D_REL,
        rel_extent: int = DEFAULT_REL_EXTENT,
        sliding_window_size: int = DEFAULT_SLIDING_WINDOW_SIZE,
        qk_l2_clip_threshold: float = DEFAULT_QK_L2_CLIP_THRESHOLD,
        rel_l2_clip_threshold: float = DEFAULT_REL_L2_CLIP_THRESHOLD,
        log_scaling_n_floor: Optional[int] = DEFAULT_LOG_SCALING_N_FLOOR,
        log_scaling_alpha: float = DEFAULT_LOG_SCALING_ALPHA,
        rms_norm_eps: float = DEFAULT_RMS_NORM_EPS,
        tp_size: int = 1,
        tp_rank: int = 0,
        reduce_results: bool = True,
        k_sconv: Optional[Callable] = None,
        v_sconv: Optional[Callable] = None,
        layer_idx: int = 0,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if tp_size not in (1, 2, 4, 8):
            raise ValueError(
                f"Unsupported tp_size={tp_size}; expected one of {{1, 2, 4, 8}}"
            )
        if num_heads % tp_size != 0 or num_kv_heads % tp_size != 0:
            raise ValueError(
                f"tp_size={tp_size} must divide num_heads={num_heads} and num_kv_heads={num_kv_heads}"
            )
        if not (0 <= tp_rank < tp_size):
            raise ValueError(f"tp_rank={tp_rank} out of range for tp_size={tp_size}")

        self.hidden_size = int(hidden_size)
        self.num_total_heads = int(num_heads)
        self.num_total_kv_heads = int(num_kv_heads)
        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        self.reduce_results = bool(reduce_results)
        self.num_heads = self.num_total_heads // self.tp_size
        self.num_kv_heads = self.num_total_kv_heads // self.tp_size
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.d_rel = int(d_rel)
        self.is_local = bool(is_local)
        self.layer_idx = int(layer_idx)
        self.sliding_window_size = int(sliding_window_size)
        self.rel_extent = int(sliding_window_size if is_local else rel_extent)
        self.scaling = self.head_dim**-0.5
        self.qk_l2_clip_threshold = float(qk_l2_clip_threshold)
        self.rel_l2_clip_threshold = float(rel_l2_clip_threshold)
        self.log_scaling_n_floor = log_scaling_n_floor
        self.log_scaling_alpha = float(log_scaling_alpha)
        self.rms_norm_eps = float(rms_norm_eps)

        # Packed input projection layout (ONE backing buffer, zero duplicate weight memory!):
        #   [wk_dv | wv_dv | wq_du | wr_du | gate_attn | attn_sink_proj | tail_pad]
        # - Single-stream (1 GEMM): full buffer (multiple of 16 rows, 256B aligned)
        # - 3-stream (3 GEMMs, 0 wasted FLOPs):
        #     w_k = w_packed[0 : k_dim]
        #     w_v = w_packed[k_dim : k_dim + v_dim]
        #     w_q_packed = w_packed[k_dim + v_dim :]   (256-row aligned start, 16-row aligned size!)
        self.k_dim = self.num_kv_heads * self.head_dim
        self.v_dim = self.num_kv_heads * self.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.r_dim = self.num_heads * self.d_rel
        self.gate_dim = self.num_heads * self.head_dim
        self.sink_dim = self.num_heads
        self.kv_dim = self.k_dim + self.v_dim
        raw_total = (
            self.kv_dim + self.q_dim + self.r_dim + self.gate_dim + self.sink_dim
        )
        self.pack_pad = (-raw_total) % _PACK_ROW_ALIGN
        self.packed_total_dim = raw_total + self.pack_pad

        # Precomputed slice boundaries for zero-overhead slicing in forward()
        self._off_k0 = 0
        self._off_k1 = self.k_dim
        self._off_v1 = self.kv_dim
        self._off_q1 = self.kv_dim + self.q_dim
        self._off_r1 = self._off_q1 + self.r_dim
        self._off_g1 = self._off_r1 + self.gate_dim
        self._off_s1 = self._off_g1 + self.sink_dim

        # Offsets within Q-stream packed GEMM output [wq, wr, gate, sink, pad]
        self._q_off_q1 = self.q_dim
        self._q_off_r1 = self.q_dim + self.r_dim
        self._q_off_g1 = self._q_off_r1 + self.gate_dim
        self._q_off_s1 = self._q_off_g1 + self.sink_dim

        factory = {"dtype": dtype, "device": device}
        self.w_packed = nn.Parameter(
            torch.zeros((self.packed_total_dim, self.hidden_size), **factory),
            requires_grad=False,
        )
        self.wo_ud = nn.Parameter(
            torch.empty((self.hidden_size, self.q_dim), **factory),
            requires_grad=False,
        )
        self.q_l2_clip_scale = nn.Parameter(
            torch.ones((self.num_heads, self.head_dim), **factory),
            requires_grad=False,
        )
        self.rel_l2_clip_scale = nn.Parameter(
            torch.ones((self.num_heads, self.d_rel), **factory),
            requires_grad=False,
        )
        self.rel_logits_proj = nn.Parameter(
            torch.zeros((self.d_rel, self.rel_extent), **factory),
            requires_grad=False,
        )
        # Pre-reversed copy of rel_logits_proj along distance axis (32 KB) so both
        # prefill rel_logits and decode rel_logits_proj loads have ascending +1 stride
        # (128-bit LDG.E.128) while keeping K/V loads ascending (0 spills, tcgen05!).
        self.register_buffer(
            "rel_logits_proj_rev",
            torch.zeros((self.d_rel, self.rel_extent), **factory),
            persistent=False,
        )
        # Contiguous [2, H, k_dim] BMM layout for 3-stream Global layers (saves ~2-9 us/layer
        # on B300 by dispatching cuBLAS NN strided-batched GEMM instead of 2x splitK F.linear!).
        if not self.is_local:
            self.register_buffer(
                "w_kv_bmm",
                torch.zeros((2, self.hidden_size, self.k_dim), **factory),
                persistent=False,
            )
        else:
            self.register_buffer("w_kv_bmm", None, persistent=False)
        self._w_kv_bmm_valid: bool = False

        # Register optional K/V short convolution hooks
        self.k_sconv: Optional[Callable] = None
        self.v_sconv: Optional[Callable] = None
        self._k_sconv_caps: Tuple[bool, bool, bool] = (False, False, False)
        self._v_sconv_caps: Tuple[bool, bool, bool] = (False, False, False)
        self._dyn_sconv_pair: Optional[Tuple[Any, Any]] = None
        self._dyn_sconv_pack: Optional[torch.Tensor] = None
        self._dyn_sconv_bmm: Optional[torch.Tensor] = None
        self._dyn_sconv_vers: Tuple[int, int] = (-1, -1)
        self.set_sconv(k_sconv, v_sconv)

    def _sync_dyn_sconv_proj(self) -> None:
        if self._dyn_sconv_pair is None:
            self._dyn_sconv_pack = None
            self._dyn_sconv_bmm = None
            self._dyn_sconv_vers = (-1, -1)
            return
        kc, vc = self._dyn_sconv_pair
        wk = kc.weight_proj.data
        wv = vc.weight_proj.data
        if wk.shape != wv.shape or wk.dtype != wv.dtype or wk.device != wv.device:
            self._dyn_sconv_pack = None
            self._dyn_sconv_bmm = None
            return
        self._dyn_sconv_pack = torch.cat((wk, wv), dim=0).contiguous()
        self._dyn_sconv_bmm = torch.stack((wk, wv), dim=0).transpose(1, 2).contiguous()
        self._dyn_sconv_vers = (wk._version, wv._version)

    def set_sconv(
        self,
        k_sconv: Optional[Callable],
        v_sconv: Optional[Callable],
    ) -> None:
        """Bind or replace K/V short-convolution modules/callables."""
        self.k_sconv = k_sconv
        self.v_sconv = v_sconv
        self._k_sconv_caps = _inspect_sconv_callable(k_sconv)
        self._v_sconv_caps = _inspect_sconv_callable(v_sconv)
        kc = self._unwrap_dyn_sconv(k_sconv)
        vc = self._unwrap_dyn_sconv(v_sconv)
        if (
            self._k_sconv_caps[2]
            and self._v_sconv_caps[2]
            and kc is not None
            and vc is not None
        ):
            self._dyn_sconv_pair = (kc, vc)
        else:
            self._dyn_sconv_pair = None
        self._sync_dyn_sconv_proj()

    @staticmethod
    def _unwrap_dyn_sconv(
        fn: Optional[Callable],
    ) -> Optional[Inkling2DynamicShortConvolution]:
        if fn is None:
            return None
        return _unwrap_dyn_sconv_dispatch(fn)

    def _shard_row(self, w: torch.Tensor, local_rows: int) -> torch.Tensor:
        if int(w.shape[0]) == local_rows:
            return w
        if int(w.shape[0]) == local_rows * self.tp_size:
            return w.narrow(0, self.tp_rank * local_rows, local_rows)
        raise ValueError(
            f"Weight dim-0 {w.shape[0]} matches neither local={local_rows} nor "
            f"global={local_rows * self.tp_size}"
        )

    def _shard_col(self, w: torch.Tensor, local_cols: int) -> torch.Tensor:
        if int(w.shape[1]) == local_cols:
            return w
        if int(w.shape[1]) == local_cols * self.tp_size:
            return w.narrow(1, self.tp_rank * local_cols, local_cols)
        raise ValueError(
            f"Weight dim-1 {w.shape[1]} matches neither local={local_cols} nor "
            f"global={local_cols * self.tp_size}"
        )

    @torch.no_grad()
    def load_weights(
        self,
        *,
        wq_du: torch.Tensor,
        wk_dv: torch.Tensor,
        wv_dv: torch.Tensor,
        wr_du: torch.Tensor,
        gate_attn: torch.Tensor,
        attn_sink_proj: torch.Tensor,
        wo_ud: torch.Tensor,
        q_l2_clip_scale: torch.Tensor,
        rel_l2_clip_scale: torch.Tensor,
        rel_logits_proj: torch.Tensor,
    ) -> None:
        """Load (and auto-shard for TP if full tensors are supplied) all attention weights."""
        self.w_packed.data.zero_()
        self.w_packed.data[self._off_k0 : self._off_k1].copy_(
            self._shard_row(wk_dv, self.k_dim)
        )
        self.w_packed.data[self._off_k1 : self._off_v1].copy_(
            self._shard_row(wv_dv, self.v_dim)
        )
        self.w_packed.data[self._off_v1 : self._off_q1].copy_(
            self._shard_row(wq_du, self.q_dim)
        )
        self.w_packed.data[self._off_q1 : self._off_r1].copy_(
            self._shard_row(wr_du, self.r_dim)
        )
        self.w_packed.data[self._off_r1 : self._off_g1].copy_(
            self._shard_row(gate_attn, self.gate_dim)
        )
        self.w_packed.data[self._off_g1 : self._off_s1].copy_(
            self._shard_row(attn_sink_proj, self.sink_dim)
        )
        self.wo_ud.data.copy_(self._shard_col(wo_ud, self.q_dim))
        self.q_l2_clip_scale.data.copy_(
            self._shard_row(q_l2_clip_scale, self.num_heads)
        )
        self.rel_l2_clip_scale.data.copy_(
            self._shard_row(rel_l2_clip_scale, self.num_heads)
        )
        self.rel_logits_proj.data.copy_(rel_logits_proj)
        self.sync_rel_proj_rev()

    @torch.no_grad()
    def sync_rel_proj_rev(self) -> None:
        """Refresh derived buffers (rel_logits_proj_rev & w_kv_bmm) after direct weight edits."""
        self.rel_logits_proj_rev.copy_(self.rel_logits_proj.flip(-1))
        if self.w_kv_bmm is not None:
            self.w_kv_bmm.copy_(
                self.w_packed.data[0 : self._off_v1]
                .view(2, self.k_dim, self.hidden_size)
                .transpose(1, 2)
            )
            self._w_kv_bmm_valid = True

    def _project_inputs(
        self,
        q_h: torch.Tensor,
        k_h: Optional[torch.Tensor],
        v_h: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        single_stream = (k_h is None or k_h is q_h) and (v_h is None or v_h is q_h)
        if single_stream:
            # 1 single cuBLAS BF16 GEMM for all 6 projections!
            proj = F.linear(q_h, self.w_packed)
            k = proj[:, self._off_k0 : self._off_k1]
            v = proj[:, self._off_k1 : self._off_v1]
            q = proj[:, self._off_v1 : self._off_q1]
            r = proj[:, self._off_q1 : self._off_r1]
            gate = proj[:, self._off_r1 : self._off_g1]
            sinks = proj[:, self._off_g1 : self._off_s1]
            return q, k, v, r, gate, sinks

        # 3-stream mode (Global layers & Mini loop passes 1-2): zero wasted FLOPs!
        k_src = q_h if k_h is None else k_h
        v_src = q_h if v_h is None else v_h
        q_packed = F.linear(q_h, self.w_packed[self._off_v1 :])
        q = q_packed[:, 0 : self._q_off_q1]
        r = q_packed[:, self._q_off_q1 : self._q_off_r1]
        gate = q_packed[:, self._q_off_r1 : self._q_off_g1]
        sinks = q_packed[:, self._q_off_g1 : self._q_off_s1]
        if k_src is v_src:
            kv = F.linear(k_src, self.w_packed[0 : self._off_v1])
            k = kv[:, 0 : self._off_k1]
            v = kv[:, self._off_k1 : self._off_v1]
        else:
            # Merge k_proj + v_proj into 1 strided-batched cuBLAS GEMM when faster on SM103:
            # - Contiguous w_kv_bmm [2, H, k_dim] dispatches fast cuBLAS NN bmm (1.1-2.8x faster!).
            # - Zero-copy [2, T, H] view when k_src & v_src are adjacent slices of AttnRes [3, T, H].
            use_contig_w = (self.w_kv_bmm is not None) and self._w_kv_bmm_valid
            adjacent_kv = (
                k_src.is_contiguous()
                and v_src.is_contiguous()
                and k_src.untyped_storage().data_ptr()
                == v_src.untyped_storage().data_ptr()
                and v_src.storage_offset() >= k_src.storage_offset() + k_src.numel()
            )
            if adjacent_kv and (
                use_contig_w or k_src.shape[0] >= 32 or self.hidden_size <= 2304
            ):
                w_kv_t = (
                    self.w_kv_bmm
                    if use_contig_w
                    else self.w_packed[0 : self._off_v1]
                    .view(2, self.k_dim, self.hidden_size)
                    .transpose(1, 2)
                )
                batch_stride = v_src.storage_offset() - k_src.storage_offset()
                kv_in = torch.as_strided(
                    k_src,
                    (2, k_src.shape[0], k_src.shape[1]),
                    (batch_stride, k_src.stride(0), k_src.stride(1)),
                )
                kv_out = torch.bmm(kv_in, w_kv_t)
                k, v = kv_out[0], kv_out[1]
            elif use_contig_w and k_src.shape[0] <= 128 and self.k_dim >= 512:
                kv_in = torch.stack((k_src, v_src), dim=0)
                kv_out = torch.bmm(kv_in, self.w_kv_bmm)
                k, v = kv_out[0], kv_out[1]
            else:
                k = F.linear(k_src, self.w_packed[0 : self._off_k1])
                v = F.linear(v_src, self.w_packed[self._off_k1 : self._off_v1])
        return q, k, v, r, gate, sinks

    def _run_sconv(
        self,
        sconv: Optional[Callable],
        caps: Tuple[bool, bool, bool],
        x: torch.Tensor,
        dynamic_input: Optional[torch.Tensor],
        sconv_kwargs: Optional[Dict[str, Any]],
        dyn_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if sconv is None:
            return x
        accepts_dyn, accepts_kw, accepts_dyn_w = caps
        # Production sconv Triton kernels consume strided [T, D] views directly when
        # stride(-1) == 1 (saving 2 full HBM copy kernels/layer!). Only materialize
        # contiguous layout for multi-token verify view(-1, q_len, D) or unknown callers.
        if sconv_kwargs is not None and accepts_kw:
            is_prefill_kw = (
                sconv_kwargs["is_prefill"] if "is_prefill" in sconv_kwargs else True
            )
            q_len_kw = (
                int(sconv_kwargs["q_len_per_req"])
                if "q_len_per_req" in sconv_kwargs
                else 1
            )
            needs_contig = (x.stride(-1) != 1) or (not is_prefill_kw and q_len_kw > 1)
            if needs_contig and not x.is_contiguous():
                x = x.contiguous()
            if accepts_dyn_w and dyn_w is not None:
                return sconv(
                    x, dynamic_input=dynamic_input, dyn_w=dyn_w, **sconv_kwargs
                )
            if accepts_dyn:
                return sconv(x, dynamic_input=dynamic_input, **sconv_kwargs)
            return sconv(x, **sconv_kwargs)
        if not x.is_contiguous():
            x = x.contiguous()
        if accepts_dyn:
            return sconv(x, dynamic_input=dynamic_input)
        return sconv(x)

    def _all_reduce_if_needed(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_size <= 1 or not self.reduce_results:
            return x
        from rtp_llm.models_py.distributed import collective_torch
        from rtp_llm.models_py.distributed.rank_layout import Group

        return collective_torch.all_reduce(x, group=Group.TP)

    def _compute_dyn_kv_weights(
        self,
        dyn_k: Optional[torch.Tensor],
        dyn_v: Optional[torch.Tensor],
        num_tokens: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        dw_k: Optional[torch.Tensor] = None
        dw_v: Optional[torch.Tensor] = None
        if (
            self._dyn_sconv_pack is not None
            and dyn_k is not None
            and dyn_v is not None
            and num_tokens > 0
        ):
            kc, vc = self._dyn_sconv_pair
            if (
                (
                    kc.weight_proj.data._version,
                    vc.weight_proj.data._version,
                )
                != self._dyn_sconv_vers
                and not torch.cuda.is_current_stream_capturing()
            ):
                self._sync_dyn_sconv_proj()
            w_pack = self._dyn_sconv_pack
            w_bmm = self._dyn_sconv_bmm
            if w_pack is not None and w_bmm is not None:
                w_dim = w_bmm.shape[2]
                if dyn_k is dyn_v:
                    dyn_in = (
                        dyn_k if dyn_k.dtype == w_pack.dtype else dyn_k.to(w_pack.dtype)
                    )
                    dw_kv = F.linear(dyn_in, w_pack)
                    dw_k = dw_kv[:, :w_dim]
                    dw_v = dw_kv[:, w_dim:]
                elif dyn_k.is_contiguous() and dyn_v.is_contiguous():
                    dk_in = (
                        dyn_k if dyn_k.dtype == w_bmm.dtype else dyn_k.to(w_bmm.dtype)
                    )
                    dv_in = (
                        dyn_v if dyn_v.dtype == w_bmm.dtype else dyn_v.to(w_bmm.dtype)
                    )
                    if (
                        dk_in.untyped_storage().data_ptr()
                        == dv_in.untyped_storage().data_ptr()
                        and dv_in.storage_offset()
                        >= dk_in.storage_offset() + dk_in.numel()
                    ):
                        kv_in = torch.as_strided(
                            dk_in,
                            (2, num_tokens, dk_in.shape[1]),
                            (
                                dv_in.storage_offset() - dk_in.storage_offset(),
                                dk_in.stride(0),
                                dk_in.stride(1),
                            ),
                        )
                    else:
                        kv_in = torch.stack((dk_in, dv_in), dim=0)
                    dw_kv = torch.bmm(kv_in, w_bmm)
                    dw_k = dw_kv[0]
                    dw_v = dw_kv[1]
        return dw_k, dw_v

    def _finish_prefill_attention(
        self,
        q_prep: torch.Tensor,
        r_prep: torch.Tensor,
        gate: torch.Tensor,
        sinks: torch.Tensor,
        kv_pair: Tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        kv_lens: torch.Tensor,
        block_table: torch.Tensor,
        resolved_bs: int,
        max_q_len: Optional[int],
        use_sheared_prefill: bool,
        fuse_epilogue: bool,
        q_positions_for_attn: Optional[torch.Tensor] = None,
        k_cur: Optional[torch.Tensor] = None,
        v_cur: Optional[torch.Tensor] = None,
        cu_seqlens_kv: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_tokens = int(q_prep.shape[0])
        if use_sheared_prefill:
            rel_ht = torch.bmm(
                r_prep,
                self.rel_logits_proj.unsqueeze(0).expand(self.num_heads, -1, -1),
            )
            rel_logits = shear_rel_logits(rel_ht, positions)
            del rel_ht
        else:
            rel_logits = torch.matmul(
                r_prep.reshape(-1, self.d_rel), self.rel_logits_proj
            ).view(num_tokens, self.num_heads, self.rel_extent)

        if fuse_epilogue:
            return inkling2_paged_prefill_attn(
                q_prep,
                kv_pair,
                rel_logits,
                cu_seqlens_q,
                kv_lens,
                block_table,
                is_local=self.is_local,
                sliding_window_size=self.sliding_window_size,
                rel_extent=self.rel_extent,
                scale=self.scaling,
                block_size=resolved_bs,
                kv_layout="HND",
                max_q_len=max_q_len,
                gate=gate,
                sinks=sinks,
                rel_sheared=use_sheared_prefill,
                q_positions=q_positions_for_attn,
                k_cur=k_cur,
                v_cur=v_cur,
                cu_seqlens_kv=cu_seqlens_kv,
            )
        o_raw, lse = inkling2_paged_prefill_attn(
            q_prep,
            kv_pair,
            rel_logits,
            cu_seqlens_q,
            kv_lens,
            block_table,
            is_local=self.is_local,
            sliding_window_size=self.sliding_window_size,
            rel_extent=self.rel_extent,
            scale=self.scaling,
            block_size=resolved_bs,
            kv_layout="HND",
            max_q_len=max_q_len,
            rel_sheared=use_sheared_prefill,
            q_positions=q_positions_for_attn,
            k_cur=k_cur,
            v_cur=v_cur,
            cu_seqlens_kv=cu_seqlens_kv,
        )
        return fused_sink_gate_epilogue(o_raw, lse, gate, sinks)

    def forward_cp_prefill(
        self,
        q_h: torch.Tensor,
        *,
        cp_gather_fn: Callable[[torch.Tensor], torch.Tensor],
        q_positions: torch.Tensor,
        cu_seqlens_q_local: torch.Tensor,
        max_q_len_local: int,
        kv_positions_global: torch.Tensor,
        kv_batch_idx_global: Optional[torch.Tensor],
        kv_cache: Any,
        block_table: torch.Tensor,
        kv_lens_global: torch.Tensor,
        cu_seqlens_kv_global: Optional[torch.Tensor] = None,
        sconv_kwargs_global: Optional[Dict[str, Any]],
        k_h: Optional[torch.Tensor] = None,
        v_h: Optional[torch.Tensor] = None,
        local_is_real: Optional[torch.Tensor] = None,
        block_size: Optional[int] = None,
        kv_layout: str = "HND",
        fuse_epilogue: bool = True,
    ) -> torch.Tensor:
        """Context-Parallel prefill forward (1/CP Q against full gathered KV + sconv).

        Note: ``attn_tp_size == 1`` under CP prefill, so ``self.tp_size == 1`` and no
        output TP all-reduce is needed.
        """
        num_tokens_loc = int(q_h.shape[0])
        batch_size = int(kv_lens_global.shape[0])

        q, k, v, r, gate, sinks = self._project_inputs(q_h, k_h, v_h)

        dw_k_loc: Optional[torch.Tensor] = None
        dw_v_loc: Optional[torch.Tensor] = None
        dyn_k = None if self.is_local else (q_h if k_h is None else k_h)
        dyn_v = None if self.is_local else (q_h if v_h is None else v_h)
        if sconv_kwargs_global is not None and not self.is_local:
            dw_k_loc, dw_v_loc = self._compute_dyn_kv_weights(
                dyn_k, dyn_v, num_tokens_loc
            )

        if dw_k_loc is not None and dw_v_loc is not None:
            dw_dim = int(dw_k_loc.shape[1])
            packed_loc = torch.cat([k, v, dw_k_loc, dw_v_loc], dim=-1)
            packed_full = cp_gather_fn(packed_loc)
            k_full = packed_full[:, : self.k_dim]
            v_full = packed_full[:, self.k_dim : 2 * self.k_dim]
            dw_k_full = packed_full[:, 2 * self.k_dim : 2 * self.k_dim + dw_dim]
            dw_v_full = packed_full[:, 2 * self.k_dim + dw_dim :]
            dyn_k_full: Optional[torch.Tensor] = None
            dyn_v_full: Optional[torch.Tensor] = None
        elif self.k_sconv is not None and not self.is_local:
            # Fallback if _dyn_sconv_pack is unavailable: gather dyn streams too.
            assert dyn_k is not None and dyn_v is not None
            h_dim = int(dyn_k.shape[1])
            packed_loc = torch.cat([k, v, dyn_k, dyn_v], dim=-1)
            packed_full = cp_gather_fn(packed_loc)
            k_full = packed_full[:, : self.k_dim]
            v_full = packed_full[:, self.k_dim : 2 * self.k_dim]
            dyn_k_full = packed_full[:, 2 * self.k_dim : 2 * self.k_dim + h_dim]
            dyn_v_full = packed_full[:, 2 * self.k_dim + h_dim :]
            dw_k_full = None
            dw_v_full = None
        else:
            packed_loc = torch.cat([k, v], dim=-1)
            packed_full = cp_gather_fn(packed_loc)
            k_full = packed_full[:, : self.k_dim]
            v_full = packed_full[:, self.k_dim :]
            dw_k_full = None
            dw_v_full = None
            dyn_k_full = None
            dyn_v_full = None

        if self.k_sconv is not None:
            k_full = self._run_sconv(
                self.k_sconv,
                self._k_sconv_caps,
                k_full,
                dyn_k_full,
                sconv_kwargs_global,
                dyn_w=dw_k_full,
            )
        if self.v_sconv is not None:
            v_full = self._run_sconv(
                self.v_sconv,
                self._v_sconv_caps,
                v_full,
                dyn_v_full,
                sconv_kwargs_global,
                dyn_w=dw_v_full,
            )

        k_cache, v_cache, resolved_bs = unpack_paged_kv_cache(
            kv_cache,
            self.num_kv_heads,
            self.head_dim,
            block_size=block_size,
            kv_layout=kv_layout,
        )
        kv_pair = (k_cache, v_cache)

        single_batch_kv = batch_size == 1
        kv_prep_res = fused_qkrv_prep_and_kv_write(
            k_full,
            k_full,
            v_full,
            k_full,
            self.q_l2_clip_scale,
            self.rel_l2_clip_scale,
            kv_positions_global,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            d_rel=self.d_rel,
            is_local=self.is_local,
            qk_l2_clip_threshold=self.qk_l2_clip_threshold,
            rel_l2_clip_threshold=self.rel_l2_clip_threshold,
            clip_eps=self.rms_norm_eps,
            rms_norm_eps=self.rms_norm_eps,
            log_scaling_n_floor=self.log_scaling_n_floor,
            log_scaling_alpha=self.log_scaling_alpha,
            kv_cache=kv_pair,
            block_size=resolved_bs,
            kv_layout="HND",
            block_table=block_table,
            batch_indices=None if single_batch_kv else kv_batch_idx_global,
            return_kv=self.is_local,
            single_batch=single_batch_kv,
            prep_mode="kv_only",
        )
        k_cur_full: Optional[torch.Tensor] = None
        v_cur_full: Optional[torch.Tensor] = None
        if self.is_local:
            assert kv_prep_res is not None
            k_cur_full, v_cur_full = kv_prep_res  # type: ignore[misc]
            if cu_seqlens_kv_global is None:
                if batch_size != 1:
                    raise ValueError(
                        "cu_seqlens_kv_global is required for multi-request CP SWA prefill"
                    )
                cu_seqlens_kv_global = torch.tensor(
                    [0, int(k_full.shape[0])], dtype=torch.int32, device=q_h.device
                )

        use_sheared_prefill = num_tokens_loc > 128
        q_prep, r_prep = fused_qkrv_prep_and_kv_write(  # type: ignore[misc]
            q,
            q,
            q,
            r,
            self.q_l2_clip_scale,
            self.rel_l2_clip_scale,
            q_positions,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            d_rel=self.d_rel,
            is_local=self.is_local,
            qk_l2_clip_threshold=self.qk_l2_clip_threshold,
            rel_l2_clip_threshold=self.rel_l2_clip_threshold,
            clip_eps=self.rms_norm_eps,
            rms_norm_eps=self.rms_norm_eps,
            log_scaling_n_floor=self.log_scaling_n_floor,
            log_scaling_alpha=self.log_scaling_alpha,
            r_layout="htd" if use_sheared_prefill else "thd",
            prep_mode="qr_only",
        )

        o_gated = self._finish_prefill_attention(
            q_prep,
            r_prep,
            gate,
            sinks,
            kv_pair,
            q_positions,
            cu_seqlens_q_local,
            kv_lens_global,
            block_table,
            resolved_bs,
            max_q_len_local,
            use_sheared_prefill,
            fuse_epilogue,
            q_positions_for_attn=q_positions,
            k_cur=k_cur_full,
            v_cur=v_cur_full,
            cu_seqlens_kv=cu_seqlens_kv_global,
        )
        out = F.linear(o_gated, self.wo_ud)
        if local_is_real is not None:
            out = out.masked_fill(~local_is_real[:, None], 0)
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: Any,
        block_table: torch.Tensor,
        kv_lens: torch.Tensor,
        *,
        is_prefill: bool,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        batch_indices: Optional[torch.Tensor] = None,
        slot_mapping: Optional[torch.Tensor] = None,
        k_hidden_states: Optional[torch.Tensor] = None,
        v_hidden_states: Optional[torch.Tensor] = None,
        block_size: Optional[int] = None,
        kv_layout: str = "HND",
        max_q_len: Optional[int] = None,
        max_kv_len: Optional[int] = None,
        num_splits: Optional[int] = None,
        sconv_kwargs: Optional[Dict[str, Any]] = None,
        fuse_epilogue: bool = True,
    ) -> torch.Tensor:
        """Execute Inkling-2 attention with paged KV cache.

        Args:
            hidden_states: `[T, H]` (or `[B, S, H]`) query stream (and K/V stream
                when `k_hidden_states` / `v_hidden_states` are omitted).
            positions: `[T]` int32/int64 token positions.
            kv_cache: RTP-LLM `LayerKVCache`, 5D/2D paged buffer, or `(k_cache, v_cache)`.
            block_table: `[B, max_blocks]` int32 physical block table.
            kv_lens: `[B]` int32 total KV lengths (including current tokens).
            is_prefill: True -> prefill / chunked-prefill / prefix-cache kernel;
                False -> Split-KV decode / multi-token verify kernel.
            cu_seqlens_q: `[B + 1]` int32 cumulative query lengths (required when
                `is_prefill=True` and `B > 1`).
            batch_indices: `[T]` int32 request index per token (required for multi-token
                batches unless `slot_mapping` is provided; optional when `T == B`).
            slot_mapping: Optional `[T]` int32/int64 flat KV write slot per token.
            k_hidden_states, v_hidden_states: Optional separate K/V streams for
                global layers and Mini loop passes 1-2.
        """
        orig_ndim = hidden_states.dim()
        orig_shape = hidden_states.shape
        if orig_ndim == 3:
            q_h = hidden_states.reshape(-1, self.hidden_size)
            k_h = (
                None
                if k_hidden_states is None
                else k_hidden_states.reshape(-1, self.hidden_size)
            )
            v_h = (
                None
                if v_hidden_states is None
                else v_hidden_states.reshape(-1, self.hidden_size)
            )
        elif orig_ndim == 2:
            q_h = hidden_states
            k_h = k_hidden_states
            v_h = v_hidden_states
        else:
            raise ValueError(
                f"Expected 2D or 3D hidden_states, got {hidden_states.shape}"
            )

        num_tokens = int(q_h.shape[0])
        batch_size = int(kv_lens.shape[0])

        # 1. Packed BF16 input projections
        q, k, v, r, gate, sinks = self._project_inputs(q_h, k_h, v_h)

        # 2. Optional K/V short convolution hook (batched Global weight_proj when paired)
        dw_k: Optional[torch.Tensor] = None
        dw_v: Optional[torch.Tensor] = None
        dyn_k = None if self.is_local else (q_h if k_h is None else k_h)
        dyn_v = None if self.is_local else (q_h if v_h is None else v_h)
        if sconv_kwargs is not None:
            dw_k, dw_v = self._compute_dyn_kv_weights(dyn_k, dyn_v, num_tokens)
        if self.k_sconv is not None:
            k = self._run_sconv(
                self.k_sconv, self._k_sconv_caps, k, dyn_k, sconv_kwargs, dyn_w=dw_k
            )
        if self.v_sconv is not None:
            v = self._run_sconv(
                self.v_sconv, self._v_sconv_caps, v, dyn_v, sconv_kwargs, dyn_w=dw_v
            )

        # Unpack KV cache once so both prologue and attention share resolved 4D HND views
        k_cache, v_cache, resolved_bs = unpack_paged_kv_cache(
            kv_cache,
            self.num_kv_heads,
            self.head_dim,
            block_size=block_size,
            kv_layout=kv_layout,
        )
        kv_pair = (k_cache, v_cache)

        # For single-request prefill with no batch_indices/slot_mapping, use SINGLE_BATCH=True
        # directly inside the prologue kernel (zero torch.zeros alloc, zero HBM index reads!).
        prologue_batch_idx = batch_indices
        single_batch_prologue = False
        if is_prefill and slot_mapping is None and prologue_batch_idx is None:
            if batch_size == 1:
                single_batch_prologue = True
            elif cu_seqlens_q is not None:
                q_lens = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
                prologue_batch_idx = torch.repeat_interleave(
                    torch.arange(batch_size, dtype=torch.int32, device=q_h.device),
                    q_lens,
                )
            else:
                raise ValueError(
                    "Multi-request prefill requires cu_seqlens_q and either slot_mapping or batch_indices"
                )

        # 3. Fused Attention Prologue + Paged KV Scatter-Write
        # For T <= 128, unsheared BM=32 skips shear_rel_logits and runs 2-2.4x faster!
        # Local SWA prefill returns contiguous (k_cur, v_cur) so queries can read
        # current-chunk KV directly even when SWACacheManager leaves leading prefix
        # block_table slots unallocated (NULL_BLOCK_IDX == -1) outside active_tail_blocks.
        use_sheared_prefill = is_prefill and (num_tokens > 128)
        need_cur_kv = is_prefill and self.is_local
        prep_res = fused_qkrv_prep_and_kv_write(
            q,
            k,
            v,
            r,
            self.q_l2_clip_scale,
            self.rel_l2_clip_scale,
            positions,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            d_rel=self.d_rel,
            is_local=self.is_local,
            qk_l2_clip_threshold=self.qk_l2_clip_threshold,
            rel_l2_clip_threshold=self.rel_l2_clip_threshold,
            clip_eps=self.rms_norm_eps,
            rms_norm_eps=self.rms_norm_eps,
            log_scaling_n_floor=self.log_scaling_n_floor,
            log_scaling_alpha=self.log_scaling_alpha,
            kv_cache=kv_pair,
            block_size=resolved_bs,
            kv_layout="HND",
            block_table=block_table,
            batch_indices=prologue_batch_idx,
            slot_mapping=slot_mapping,
            return_kv=need_cur_kv,
            r_layout="htd" if use_sheared_prefill else "thd",
            single_batch=single_batch_prologue,
        )
        assert prep_res is not None
        if need_cur_kv:
            q_prep, k_cur, v_cur, r_prep = prep_res  # type: ignore[misc]
        else:
            q_prep, r_prep = prep_res  # type: ignore[misc]
            k_cur = None
            v_cur = None

        # 4. Core Paged Relative-Bias Attention + Sink/Gate Epilogue
        if is_prefill:
            if cu_seqlens_q is None:
                if batch_size != 1:
                    raise ValueError(
                        "cu_seqlens_q is required for multi-request prefill"
                    )
                cu_seqlens_q = torch.tensor(
                    [0, num_tokens], dtype=torch.int32, device=q_h.device
                )
            o_gated = self._finish_prefill_attention(
                q_prep,
                r_prep,
                gate,
                sinks,
                kv_pair,
                positions,
                cu_seqlens_q,
                kv_lens,
                block_table,
                resolved_bs,
                max_q_len,
                use_sheared_prefill,
                fuse_epilogue,
                k_cur=k_cur,
                v_cur=v_cur,
                cu_seqlens_kv=cu_seqlens_q,
            )
        else:
            # Decode / Multi-Token Verify: fused on-the-fly r @ proj_rev (zero rel_logits GEMM!)
            is_verify = (batch_indices is not None) or (num_tokens != batch_size)
            q_pos_arg = positions if is_verify else None
            if fuse_epilogue:
                o_gated = inkling2_paged_decode_attn(
                    q_prep,
                    kv_pair,
                    kv_lens,
                    block_table,
                    is_local=self.is_local,
                    r=r_prep,
                    rel_logits_proj=self.rel_logits_proj_rev,
                    batch_indices=batch_indices,
                    q_positions=q_pos_arg,
                    sliding_window_size=self.sliding_window_size,
                    rel_extent=self.rel_extent,
                    scale=self.scaling,
                    block_size=resolved_bs,
                    kv_layout="HND",
                    num_splits=num_splits,
                    max_kv_len=max_kv_len,
                    gate=gate,
                    sinks=sinks,
                    rel_reversed=True,
                )
            else:
                o_raw, lse = inkling2_paged_decode_attn(
                    q_prep,
                    kv_pair,
                    kv_lens,
                    block_table,
                    is_local=self.is_local,
                    r=r_prep,
                    rel_logits_proj=self.rel_logits_proj_rev,
                    batch_indices=batch_indices,
                    q_positions=q_pos_arg,
                    sliding_window_size=self.sliding_window_size,
                    rel_extent=self.rel_extent,
                    scale=self.scaling,
                    block_size=resolved_bs,
                    kv_layout="HND",
                    num_splits=num_splits,
                    max_kv_len=max_kv_len,
                    rel_reversed=True,
                )
                o_gated = fused_sink_gate_epilogue(o_raw, lse, gate, sinks)

        # 5. Output projection + TP all-reduce
        out = F.linear(o_gated, self.wo_ud)
        out = self._all_reduce_if_needed(out)

        if orig_ndim == 3:
            return out.view(orig_shape)
        return out


__all__ = [
    "DEFAULT_D_REL",
    "DEFAULT_HEAD_DIM",
    "DEFAULT_LOG_SCALING_ALPHA",
    "DEFAULT_LOG_SCALING_N_FLOOR",
    "DEFAULT_QK_L2_CLIP_THRESHOLD",
    "DEFAULT_REL_EXTENT",
    "DEFAULT_REL_L2_CLIP_THRESHOLD",
    "DEFAULT_RMS_NORM_EPS",
    "DEFAULT_SLIDING_WINDOW_SIZE",
    "Inkling2Attention",
    "fused_qkrv_prep_and_kv_write",
    "fused_sink_gate_epilogue",
    "inkling2_paged_decode_attn",
    "inkling2_paged_prefill_attn",
    "select_decode_num_splits",
    "shear_rel_logits",
    "unpack_paged_kv_cache",
]
