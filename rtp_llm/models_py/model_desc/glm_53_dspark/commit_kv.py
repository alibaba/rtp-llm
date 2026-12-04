"""Fused cross-layer K-RMSNorm + RoPE + paged KV cache write for GLM 5.3 DSpark."""

from __future__ import annotations

from typing import Sequence

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _fused_commit_kv_kernel(
        all_kv_ptr,
        k_norm_gammas_ptr,
        cos_sin_ptr,
        cache_ptrs_ptr,
        block_table_ptr,
        req_ids_ptr,
        rope_positions_ptr,
        write_positions_ptr,
        kv_row_stride,
        kv_layer_stride,
        kv_plane_stride,
        kv_head_stride,
        cos_sin_row_stride,
        table_row_stride,
        table_col_stride,
        cache_block_stride,
        cache_plane_stride,
        cache_head_stride,
        cache_slot_stride,
        BATCH,
        TABLE_COLS,
        CACHE_BLOCKS,
        NUM_LAYERS: tl.constexpr,
        KV_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        ROPE_HALF: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        EPS: tl.constexpr,
        IS_FP8: tl.constexpr,
        FP8_MAX: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        layer_head = tl.program_id(1).to(tl.int64)
        layer = layer_head // KV_HEADS
        head = layer_head % KV_HEADS

        req = tl.load(req_ids_ptr + row).to(tl.int64)
        rope_pos = tl.load(rope_positions_ptr + row).to(tl.int64)
        write_pos = tl.load(write_positions_ptr + row).to(tl.int64)
        if req < 0 or req >= BATCH or rope_pos < 0 or write_pos < 0:
            return

        page_idx = write_pos // PAGE_SIZE
        slot = write_pos % PAGE_SIZE
        if page_idx >= TABLE_COLS:
            return
        page_id = tl.load(
            block_table_ptr + req * table_row_stride + page_idx * table_col_stride
        ).to(tl.int64)
        if page_id < 0 or page_id >= CACHE_BLOCKS:
            return

        cache_addr = tl.load(cache_ptrs_ptr + layer)
        if IS_FP8:
            cache_ptr = cache_addr.to(tl.pointer_type(tl.float8e4nv))
        else:
            cache_ptr = cache_addr.to(tl.pointer_type(tl.bfloat16))

        base_kv = row * kv_row_stride + layer * kv_layer_stride + head * kv_head_stride
        d = tl.arange(0, HEAD_DIM)
        k_raw = tl.load(all_kv_ptr + base_kv + d).to(tl.float32)
        gamma = tl.load(k_norm_gammas_ptr + layer * HEAD_DIM + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) / HEAD_DIM + EPS)
        # Match standalone RMSNorm BF16 output rounding before RoPE.
        k_norm = (k_raw * inv_rms * gamma).to(tl.bfloat16).to(tl.float32)

        # Apply non-interleaved (LLaMA/Qwen) RoPE to leading [0, 2 * ROPE_HALF).
        # Compute paired indices directly in registers without extra memory trips.
        half_idx = tl.arange(0, ROPE_HALF)
        cos = tl.load(cos_sin_ptr + rope_pos * cos_sin_row_stride + half_idx).to(
            tl.float32
        )
        sin = tl.load(
            cos_sin_ptr + rope_pos * cos_sin_row_stride + ROPE_HALF + half_idx
        ).to(tl.float32)

        k_first_src = tl.load(all_kv_ptr + base_kv + half_idx).to(tl.float32)
        g_first = tl.load(k_norm_gammas_ptr + layer * HEAD_DIM + half_idx).to(
            tl.float32
        )
        k_first = (k_first_src * inv_rms * g_first).to(tl.bfloat16).to(tl.float32)

        k_second_src = tl.load(all_kv_ptr + base_kv + ROPE_HALF + half_idx).to(
            tl.float32
        )
        g_second = tl.load(
            k_norm_gammas_ptr + layer * HEAD_DIM + ROPE_HALF + half_idx
        ).to(tl.float32)
        k_second = (k_second_src * inv_rms * g_second).to(tl.bfloat16).to(tl.float32)

        rot_first = k_first * cos - k_second * sin
        rot_second = k_second * cos + k_first * sin

        v_raw = tl.load(all_kv_ptr + base_kv + kv_plane_stride + d).to(tl.float32)

        cache_k_base = (
            page_id * cache_block_stride
            + head * cache_head_stride
            + slot * cache_slot_stride
        )
        cache_v_base = cache_k_base + cache_plane_stride

        if IS_FP8:
            rot_first = tl.minimum(
                tl.maximum(rot_first.to(tl.bfloat16).to(tl.float32), -FP8_MAX), FP8_MAX
            )
            rot_second = tl.minimum(
                tl.maximum(rot_second.to(tl.bfloat16).to(tl.float32), -FP8_MAX),
                FP8_MAX,
            )
            k_tail = tl.minimum(tl.maximum(k_norm, -FP8_MAX), FP8_MAX)
            v_out = tl.minimum(tl.maximum(v_raw, -FP8_MAX), FP8_MAX)
            if 2 * ROPE_HALF < HEAD_DIM:
                tl.store(cache_ptr + cache_k_base + d, k_tail.to(tl.float8e4nv))
            tl.store(cache_ptr + cache_k_base + half_idx, rot_first.to(tl.float8e4nv))
            tl.store(
                cache_ptr + cache_k_base + ROPE_HALF + half_idx,
                rot_second.to(tl.float8e4nv),
            )
            tl.store(cache_ptr + cache_v_base + d, v_out.to(tl.float8e4nv))
        else:
            if 2 * ROPE_HALF < HEAD_DIM:
                tl.store(cache_ptr + cache_k_base + d, k_norm.to(tl.bfloat16))
            tl.store(cache_ptr + cache_k_base + half_idx, rot_first.to(tl.bfloat16))
            tl.store(
                cache_ptr + cache_k_base + ROPE_HALF + half_idx,
                rot_second.to(tl.bfloat16),
            )
            tl.store(cache_ptr + cache_v_base + d, v_raw.to(tl.bfloat16))


def can_use_fused_commit_kv(
    all_kv: torch.Tensor,
    k_norm_gammas: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    caches: Sequence[torch.Tensor],
    block_table: torch.Tensor,
    req_ids: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
    write_positions: torch.Tensor | None = None,
) -> bool:
    if (
        triton is None
        or torch.version.hip is not None
        or k_norm_gammas is None
        or cos_sin_cache is None
        or not caches
        or all_kv.ndim != 5
        or not all_kv.is_cuda
        or all_kv.dtype != torch.bfloat16
        or not all_kv.is_contiguous()
    ):
        return False
    _, num_layers, planes, kv_heads, head_dim = all_kv.shape
    if (
        planes != 2
        or num_layers != len(caches)
        or head_dim <= 0
        or (head_dim & (head_dim - 1)) != 0
        or rope_dim <= 0
        or rope_dim > head_dim
        or rope_dim % 2 != 0
    ):
        return False
    rope_half = rope_dim // 2
    if (rope_half & (rope_half - 1)) != 0:
        return False
    if write_positions is None:
        write_positions = positions
    if (
        k_norm_gammas.device != all_kv.device
        or not k_norm_gammas.is_contiguous()
        or tuple(k_norm_gammas.shape) != (num_layers, head_dim)
        or cos_sin_cache.device != all_kv.device
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] < rope_dim
        or block_table.device != all_kv.device
        or block_table.ndim != 2
        or req_ids.device != all_kv.device
        or positions.device != all_kv.device
        or write_positions.device != all_kv.device
        or not req_ids.is_contiguous()
        or not positions.is_contiguous()
        or not write_positions.is_contiguous()
    ):
        return False
    ref = caches[0]
    if (
        ref.ndim != 5
        or ref.shape[1] != 2
        or ref.shape[2] != kv_heads
        or ref.shape[4] != head_dim
        or ref.device != all_kv.device
        or ref.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or not ref.is_contiguous()
    ):
        return False
    expected_shape = ref.shape[1:]
    expected_strides = ref.stride()
    for cache in caches[1:]:
        if (
            cache.device != ref.device
            or cache.dtype != ref.dtype
            or cache.shape[1:] != expected_shape
            or cache.stride() != expected_strides
            or not cache.is_contiguous()
        ):
            return False
    return True


def fused_commit_kv(
    all_kv: torch.Tensor,
    k_norm_gammas: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    cache_ptrs: torch.Tensor,
    ref_cache: torch.Tensor,
    block_table: torch.Tensor,
    req_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    rope_dim: int,
    eps: float,
    write_positions: torch.Tensor | None = None,
) -> None:
    rows, num_layers, _, kv_heads, head_dim = all_kv.shape
    if rows == 0:
        return
    if write_positions is None:
        write_positions = positions
    is_fp8 = ref_cache.dtype == torch.float8_e4m3fn
    fp8_max = float(torch.finfo(ref_cache.dtype).max) if is_fp8 else 0.0
    _fused_commit_kv_kernel[(rows, num_layers * kv_heads)](
        all_kv,
        k_norm_gammas,
        cos_sin_cache,
        cache_ptrs,
        block_table,
        req_ids,
        positions,
        write_positions,
        all_kv.stride(0),
        all_kv.stride(1),
        all_kv.stride(2),
        all_kv.stride(3),
        cos_sin_cache.stride(0),
        block_table.stride(0),
        block_table.stride(1),
        ref_cache.stride(0),
        ref_cache.stride(1),
        ref_cache.stride(2),
        ref_cache.stride(3),
        block_table.shape[0],
        block_table.shape[1],
        ref_cache.shape[0],
        NUM_LAYERS=num_layers,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        ROPE_HALF=rope_dim // 2,
        PAGE_SIZE=ref_cache.shape[3],
        EPS=float(eps),
        IS_FP8=is_fp8,
        FP8_MAX=fp8_max,
        num_warps=4,
    )
