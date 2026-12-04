"""ERNIE-5.5 FP8 DeepGEMM linears, horizontal GEMM merge, and grouped FP8 einsum.

ERNIE checkpoints store blockwise FP8 weights ``float8_e4m3fn [N, K]`` alongside
``float32 [ceil(N/128), ceil(K/128)]`` block scales holding exact powers of two
(UE8M0 semantics).
  * On SM100/SM120 GPUs, DeepGEMM requires MN-major TMA-aligned packed ``int32``
    UE8M0 scales of shape ``[N, ceil(K/512)]`` (or ``[G, R, ceil(K/512)]``).
  * On SM90 GPUs, DeepGEMM consumes ``float32`` block scales directly (with
    ``N % 64 == 0`` for ``sm90_fp8_gemm_1d2d``) and TMA-aligned MN-major
    ``float32`` activation scales.
  * On SM120 GPUs, grouped ``o_group`` executes via
    ``m_grouped_fp8_gemm_nt_masked`` (``sm120_m_grouped_fp8_gemm_masked_1d1d``)
    with ``M_buf >= max(64, align(T, 64))`` and static CUDA-Graph-safe workspaces,
    avoiding ``deep_gemm.fp8_einsum`` and ``transform_grouped_sf``.
"""

from __future__ import annotations

import functools
import math
from contextlib import nullcontext
from typing import Dict, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    configure_deep_gemm_mk_alignment,
    fp8_gemm_nt,
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
    m_grouped_fp8_gemm_nt_masked,
)
from rtp_llm.models_py.modules.ernie55.args import is_sm103_device as _is_sm103
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    allocate_masked_fp8_scale,
)
from rtp_llm.models_py.modules.ernie55.quant import Fp8BlockLinear
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
    CudaFp8DeepGEMMLinear,
)

_BLOCK = 128
_PACKED_BLOCK_K = 512
_FP8_E4M3_MAX = 448.0
_SM120_STATIC_M_MAX = 256
_ERNIE_FP8_BLOCK_CFG = Fp8BlockWiseQuantConfig()


@functools.cache
def _get_cuda_arch_major(device_index: int) -> int:
    return int(torch.cuda.get_device_capability(device_index)[0])


def _device_arch_major(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _get_cuda_arch_major(idx)


def _build_sm103_linear_n_chunks(
    scale_dev: torch.Tensor, n: int, k: int, chunk_n: int = 8192
) -> Tuple[Tuple[int, int, torch.Tensor], ...]:
    chunks = []
    c0 = 0
    packed_k = math.ceil(k / _PACKED_BLOCK_K)
    while c0 < n:
        step = min(chunk_n, n - c0)
        if step % _BLOCK != 0 and c0 + step < n:
            step = (step // _BLOCK) * _BLOCK
        c1 = c0 + step
        if scale_dev.dtype == torch.int32:
            tma_c = ((step + 3) // 4) * 4
            storage = torch.zeros(
                (packed_k, tma_c), dtype=torch.int32, device=scale_dev.device
            )
            s_chunk = storage.transpose(0, 1)[:step, :]
            s_chunk.copy_(scale_dev[c0:c1])
        else:
            s_chunk = repack_ernie_fp8_scale_to_int32(
                scale_dev[c0 // _BLOCK : (c1 + _BLOCK - 1) // _BLOCK], step, k
            )
        chunks.append((c0, c1, s_chunk))
        c0 = c1
    return tuple(chunks)


def _can_use_cuda_deepgemm(
    weight: torch.Tensor,
    scale: Optional[torch.Tensor],
    n: int,
    k: int,
    require_n_block_aligned_on_sm90: bool = True,
) -> bool:
    if scale is None or weight.dtype != torch.float8_e4m3fn:
        return False
    if not weight.is_cuda or not torch.cuda.is_available():
        return False
    major = _device_arch_major(weight.device)
    if major < 9:
        return False
    if not has_deep_gemm():
        if major in (9, 10, 12):
            raise RuntimeError(
                f"DeepGEMM is required for CUDA FP8 weights on SM{major}x, "
                "but deep_gemm is unavailable"
            )
        return False
    if k <= 0 or n <= 0 or k % 16 != 0:
        if major in (9, 10, 12):
            raise RuntimeError(
                f"Illegal CUDA FP8 DeepGEMM shape (N={n}, K={k}) on SM{major}x: "
                "requires positive dimensions and K % 16 == 0"
            )
        return False
    if major == 9 and require_n_block_aligned_on_sm90 and n % 64 != 0:
        raise RuntimeError(
            f"Illegal CUDA FP8 DeepGEMM shape (N={n}, K={k}) on SM90: "
            "requires N % 64 == 0"
        )
    if major in (10, 12) and n % 8 != 0:
        raise RuntimeError(
            f"Illegal CUDA FP8 DeepGEMM shape (N={n}, K={k}) on SM{major}x: "
            "requires N % 8 == 0 for 16B TMA output alignment"
        )
    return True


def _pack_f32_scale_3d_to_tma_ue8m0(
    scale_3d: torch.Tensor, num_groups: int, mn: int, k: int
) -> torch.Tensor:
    """Pack ``[G, ceil(MN/128), ceil(K/128)]`` F32 scales into TMA MN-major ``int32``."""
    packed_k = math.ceil(k / _PACKED_BLOCK_K)
    k_blocks = math.ceil(k / _BLOCK)
    tma_mn = ((mn + 3) // 4) * 4

    s_bits = scale_3d.to(torch.float32).contiguous().view(torch.int32)
    exp = ((s_bits >> 23) & 0xFF) + ((s_bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = exp.clamp(1, 254)

    idx = torch.arange(mn, device=scale_3d.device, dtype=torch.long) // _BLOCK
    exp_rep = exp.index_select(-2, idx)
    pad_k = packed_k * 4 - k_blocks
    if pad_k > 0:
        exp_rep = torch.nn.functional.pad(exp_rep, (0, pad_k), value=0)
    exp_4 = exp_rep.reshape(num_groups, mn, packed_k, 4)
    shifts = torch.tensor([0, 8, 16, 24], device=scale_3d.device, dtype=torch.int32)
    packed_gmk = ((exp_4 & 0xFF) << shifts).sum(dim=-1).to(torch.int32)

    storage = torch.zeros(
        (num_groups, packed_k, tma_mn), dtype=torch.int32, device=scale_3d.device
    )
    out = storage.transpose(1, 2)[:, :mn, :]
    out.copy_(packed_gmk)
    return out


def repack_ernie_fp8_scale_to_int32(
    scale_f32: torch.Tensor, n: int, k: int
) -> torch.Tensor:
    """Repack ERNIE ``[ceil(N/128), ceil(K/128)]`` F32 UE8M0 scales to DeepGEMM ``int32``.

    Row-repeats block scales along dim 0 via ``arange(n) // 128`` so non-128-multiple
    output dimensions (such as ``kv_a`` with ``N=576`` and ``ceil(576/128)=5``)
    yield exact ``[N, ceil(K/128)]`` before TMA-aligned MN-major UE8M0 packing into
    ``[N, ceil(K/512)]`` ``int32`` with stride ``(1, align(N, 4))``.
    """
    if n <= 0 or k <= 0:
        raise ValueError(f"Expected positive (n, k), got {(n, k)}")
    if not scale_f32.is_cuda:
        raise ValueError("repack_ernie_fp8_scale_to_int32 requires a CUDA scale tensor")
    if scale_f32.dim() != 2:
        raise ValueError(
            f"Expected 2D scale tensor, got dim={scale_f32.dim()} shape={tuple(scale_f32.shape)}"
        )

    packed_k = math.ceil(k / _PACKED_BLOCK_K)
    tma_n = ((n + 3) // 4) * 4
    if scale_f32.dtype == torch.int32:
        if scale_f32.shape != (n, packed_k) or scale_f32.stride() != (1, tma_n):
            raise ValueError(
                f"Pre-packed int32 scale shape/stride {tuple(scale_f32.shape)}/{scale_f32.stride()} "
                f"does not match expected {(n, packed_k)}/{(1, tma_n)}"
            )
        return scale_f32

    expected_shape = (math.ceil(n / _BLOCK), math.ceil(k / _BLOCK))
    if scale_f32.shape != expected_shape:
        raise ValueError(
            f"Scale shape {tuple(scale_f32.shape)} does not match weight {(n, k)} "
            f"(expected {expected_shape})"
        )

    packed_3d = _pack_f32_scale_3d_to_tma_ue8m0(scale_f32.unsqueeze(0), 1, n, k)
    return packed_3d.squeeze(0)


def _resolve_grouped_weight_dims(
    weight: torch.Tensor, num_groups: int
) -> Tuple[int, int]:
    if num_groups <= 0:
        raise ValueError(f"num_groups must be positive, got {num_groups}")
    if weight.dim() == 2:
        total_r, k = int(weight.shape[0]), int(weight.shape[1])
        if total_r % num_groups != 0:
            raise ValueError(
                f"Weight rows {total_r} not divisible by num_groups={num_groups}"
            )
        return total_r // num_groups, k
    if weight.dim() == 3:
        g_dim, r, k = (
            int(weight.shape[0]),
            int(weight.shape[1]),
            int(weight.shape[2]),
        )
        if g_dim != num_groups:
            raise ValueError(f"3D weight group dim {g_dim} != num_groups={num_groups}")
        return r, k
    raise ValueError(
        f"Expected 2D [G*R, K] or 3D [G, R, K] weight, got {tuple(weight.shape)}"
    )


def _reshape_grouped_scale_f32(
    scale_f32: torch.Tensor, num_groups: int, r: int, k: int
) -> torch.Tensor:
    k_blocks = math.ceil(k / _BLOCK)
    r_blocks = math.ceil(r / _BLOCK)
    if scale_f32.dim() == 2:
        if r % _BLOCK != 0 and num_groups > 1:
            raise ValueError(
                f"2D grouped scale requires R={r} divisible by {_BLOCK} when num_groups > 1"
            )
        expected_2d = (num_groups * r_blocks, k_blocks)
        if scale_f32.shape != expected_2d:
            raise ValueError(
                f"Scale shape {tuple(scale_f32.shape)} != expected {expected_2d}"
            )
        return scale_f32.float().reshape(num_groups, r_blocks, k_blocks)
    if scale_f32.dim() == 3:
        expected_3d = (num_groups, r_blocks, k_blocks)
        if scale_f32.shape != expected_3d:
            raise ValueError(
                f"Scale shape {tuple(scale_f32.shape)} != expected {expected_3d}"
            )
        return scale_f32.float()
    raise ValueError(
        f"Expected 2D or 3D scale tensor, got shape {tuple(scale_f32.shape)}"
    )


def prepare_ernie_grouped_fp8_weight(
    weight_fp8: torch.Tensor,
    scale_f32: torch.Tensor,
    num_groups: int = 8,
    *,
    scale_ue8m0: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prepare grouped ``[G, R, K]`` FP8 weight and architecture-matched scale tensor.

    * ``scale_ue8m0=True`` (SM100/SM120): returns ``int32 [G, R, ceil(K/512)]`` with
      TMA MN-major strides ``(ceil(K/512) * align(R, 4), 1, align(R, 4))``.
    * ``scale_ue8m0=False`` (SM90): returns contiguous ``float32 [G, ceil(R/128), K//128]``.
    """
    r, k = _resolve_grouped_weight_dims(weight_fp8, num_groups)
    if not weight_fp8.is_cuda or not scale_f32.is_cuda:
        raise ValueError("prepare_ernie_grouped_fp8_weight requires CUDA tensors")
    if weight_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Expected float8_e4m3fn weight, got {weight_fp8.dtype}")
    if k % _BLOCK != 0:
        raise ValueError(f"K={k} must be a multiple of {_BLOCK}")

    use_ue8m0 = is_deep_gemm_e8m0_used() if scale_ue8m0 is None else bool(scale_ue8m0)
    w_stk = weight_fp8.reshape(num_groups, r, k).contiguous()

    if not use_ue8m0:
        s_stk_f32 = _reshape_grouped_scale_f32(scale_f32, num_groups, r, k).contiguous()
        return w_stk, s_stk_f32

    packed_k = math.ceil(k / _PACKED_BLOCK_K)
    tma_r = ((r + 3) // 4) * 4
    expected_strides = (packed_k * tma_r, 1, tma_r)
    if scale_f32.dtype == torch.int32:
        if scale_f32.shape != (num_groups, r, packed_k):
            raise ValueError(
                f"Pre-packed 3D scale shape {tuple(scale_f32.shape)} != {(num_groups, r, packed_k)}"
            )
        if scale_f32.stride() == expected_strides:
            return w_stk, scale_f32
        storage = torch.zeros(
            (num_groups, packed_k, tma_r), dtype=torch.int32, device=scale_f32.device
        )
        view = storage.transpose(1, 2)[:, :r, :]
        view.copy_(scale_f32)
        return w_stk, view

    scale_3d = _reshape_grouped_scale_f32(scale_f32, num_groups, r, k)
    s_stk = _pack_f32_scale_3d_to_tma_ue8m0(scale_3d, num_groups, r, k)
    return w_stk, s_stk


@triton.jit(do_not_specialize=["num_tokens", "scale_stride_k"])
def _grouped_bf16_to_fp8_contig_kernel(
    x_ptr,
    fp8_ptr,
    scale_ptr,
    num_tokens,
    scale_stride_k,
    G: tl.constexpr,
    K: tl.constexpr,
    PACKED_SF_K: tl.constexpr,
    PACKS_PER_CTA: tl.constexpr,
    FP8_MAX: tl.constexpr,
    EPS: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_gp = tl.program_id(1).to(tl.int64)
    num_pack_tiles: tl.constexpr = PACKED_SF_K // PACKS_PER_CTA
    pid_g = pid_gp // num_pack_tiles
    pack_base = (pid_gp % num_pack_tiles) * PACKS_PER_CTA

    offs_512 = tl.arange(0, 512)
    sub_blocks = tl.arange(0, 4)
    row_base = (pid_t * G + pid_g) * K

    for pack_step in tl.static_range(PACKS_PER_CTA):
        k4 = pack_base + pack_step
        if pid_t >= num_tokens:
            if SCALE_UE8M0:
                scale_addr = (
                    scale_ptr + (pid_g * PACKED_SF_K + k4) * scale_stride_k + pid_t
                )
                tl.store(scale_addr, tl.zeros((), dtype=tl.int32))
            else:
                blk_idx = (k4 * 4 + sub_blocks).to(tl.int64)
                scale_addrs = (
                    scale_ptr
                    + (pid_g * (PACKED_SF_K * 4) + blk_idx) * scale_stride_k
                    + pid_t
                )
                tl.store(scale_addrs, tl.zeros((4,), dtype=tl.float32))
        else:
            cols = k4 * 512 + offs_512
            x_vals = tl.load(x_ptr + row_base + cols).to(tl.float32)

            x_2d = tl.reshape(x_vals, (4, 128))
            block_absmax = tl.maximum(tl.max(tl.abs(x_2d), axis=1), EPS)
            scale_raw = block_absmax * (1.0 / FP8_MAX)

            if SCALE_UE8M0:
                scale_raw_bits = scale_raw.to(tl.int32, bitcast=True)
                exp = ((scale_raw_bits >> 23) & 0xFF) + (
                    (scale_raw_bits & 0x7FFFFF) != 0
                )
                exp = tl.minimum(tl.maximum(exp, 1), 254)
                scales = (exp << 23).to(tl.float32, bitcast=True)
                scales_exp = tl.reshape(
                    tl.broadcast_to(tl.reshape(scales, (4, 1)), (4, 128)),
                    (512,),
                )
                x_quant = tl.clamp(x_vals / scales_exp, -FP8_MAX, FP8_MAX).to(
                    tl.float8e4nv
                )
                tl.store(fp8_ptr + row_base + cols, x_quant)

                packed_val = tl.sum(exp << (sub_blocks * 8), axis=0).to(tl.int32)
                scale_addr = (
                    scale_ptr + (pid_g * PACKED_SF_K + k4) * scale_stride_k + pid_t
                )
                tl.store(scale_addr, packed_val)
            else:
                scales_exp = tl.reshape(
                    tl.broadcast_to(tl.reshape(scale_raw, (4, 1)), (4, 128)),
                    (512,),
                )
                x_quant = tl.clamp(x_vals / scales_exp, -FP8_MAX, FP8_MAX).to(
                    tl.float8e4nv
                )
                tl.store(fp8_ptr + row_base + cols, x_quant)

                blk_idx = (k4 * 4 + sub_blocks).to(tl.int64)
                scale_addrs = (
                    scale_ptr
                    + (pid_g * (PACKED_SF_K * 4) + blk_idx) * scale_stride_k
                    + pid_t
                )
                tl.store(scale_addrs, scale_raw)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "x_stride_t",
        "x_stride_g",
        "fp8_stride_t",
        "fp8_stride_g",
        "scale_stride_g",
        "scale_stride_k",
    ]
)
def _grouped_bf16_to_fp8_strided_kernel(
    x_ptr,
    fp8_ptr,
    scale_ptr,
    num_tokens,
    x_stride_t,
    x_stride_g,
    x_stride_k,
    fp8_stride_t,
    fp8_stride_g,
    scale_stride_g,
    scale_stride_k,
    K: tl.constexpr,
    NUM_K_BLOCKS: tl.constexpr,
    PACKS_PER_CTA: tl.constexpr,
    FP8_MAX: tl.constexpr,
    EPS: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1).to(tl.int64)
    pid_pack_tile = tl.program_id(2).to(tl.int64)
    pack_base = pid_pack_tile * PACKS_PER_CTA

    offs_512 = tl.arange(0, 512)
    sub_blocks = tl.arange(0, 4)

    for pack_step in tl.static_range(PACKS_PER_CTA):
        k4 = pack_base + pack_step
        blk_idx = k4 * 4 + sub_blocks
        valid_blk = blk_idx < NUM_K_BLOCKS
        if pid_t >= num_tokens:
            if SCALE_UE8M0:
                scale_addr = (
                    scale_ptr + pid_g * scale_stride_g + pid_t + k4 * scale_stride_k
                )
                tl.store(scale_addr, tl.zeros((), dtype=tl.int32))
            else:
                scale_addrs = (
                    scale_ptr
                    + pid_g * scale_stride_g
                    + pid_t
                    + blk_idx.to(tl.int64) * scale_stride_k
                )
                tl.store(
                    scale_addrs,
                    tl.zeros((4,), dtype=tl.float32),
                    mask=valid_blk,
                )
        else:
            cols = k4 * 512 + offs_512
            col_mask = cols < K
            x_addrs = (
                x_ptr
                + pid_t * x_stride_t
                + pid_g * x_stride_g
                + cols.to(tl.int64) * x_stride_k
            )
            x_vals = tl.load(x_addrs, mask=col_mask, other=0.0).to(tl.float32)

            x_2d = tl.reshape(x_vals, (4, 128))
            block_absmax = tl.maximum(tl.max(tl.abs(x_2d), axis=1), EPS)
            scale_raw = block_absmax * (1.0 / FP8_MAX)

            fp8_addrs = (
                fp8_ptr
                + pid_t * fp8_stride_t
                + pid_g * fp8_stride_g
                + cols.to(tl.int64)
            )
            if SCALE_UE8M0:
                scale_raw_bits = scale_raw.to(tl.int32, bitcast=True)
                exp = ((scale_raw_bits >> 23) & 0xFF) + (
                    (scale_raw_bits & 0x7FFFFF) != 0
                )
                exp = tl.minimum(tl.maximum(exp, 1), 254)

                exp_masked = tl.where(valid_blk, exp, 0)
                scale_bits = tl.where(valid_blk, exp << 23, 0x3F800000)
                scales = scale_bits.to(tl.float32, bitcast=True)

                scales_exp = tl.reshape(
                    tl.broadcast_to(tl.reshape(scales, (4, 1)), (4, 128)),
                    (512,),
                )
                x_quant = tl.clamp(x_vals / scales_exp, -FP8_MAX, FP8_MAX).to(
                    tl.float8e4nv
                )
                tl.store(fp8_addrs, x_quant, mask=col_mask)

                packed_val = tl.sum(exp_masked << (sub_blocks * 8), axis=0).to(tl.int32)
                scale_addr = (
                    scale_ptr + pid_g * scale_stride_g + pid_t + k4 * scale_stride_k
                )
                tl.store(scale_addr, packed_val)
            else:
                scales = tl.where(valid_blk, scale_raw, 1.0)
                scales_exp = tl.reshape(
                    tl.broadcast_to(tl.reshape(scales, (4, 1)), (4, 128)),
                    (512,),
                )
                x_quant = tl.clamp(x_vals / scales_exp, -FP8_MAX, FP8_MAX).to(
                    tl.float8e4nv
                )
                tl.store(fp8_addrs, x_quant, mask=col_mask)

                scale_addrs = (
                    scale_ptr
                    + pid_g * scale_stride_g
                    + pid_t
                    + blk_idx.to(tl.int64) * scale_stride_k
                )
                tl.store(scale_addrs, scale_raw, mask=valid_blk)


@triton.jit(do_not_specialize=["M", "stride_in_m", "stride_out_m", "stride_scale_k"])
def _ernie_tail_k_fp8_quant_2d_kernel(
    in_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    M,
    stride_in_m,
    stride_out_m,
    stride_scale_k,
    K: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    FP8_MAX: tl.constexpr,
    EPS: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_pack = tl.program_id(1).to(tl.int64)

    g_idx = tl.arange(0, 4)
    group_ids = pid_pack * 4 + g_idx
    valid_group = group_ids < NUM_GROUPS

    if pid_m >= M:
        if SCALE_UE8M0:
            tl.store(
                out_scale_ptr + pid_m + pid_pack * stride_scale_k,
                tl.zeros((), dtype=tl.int32),
            )
        else:
            tl.store(
                out_scale_ptr + pid_m + group_ids.to(tl.int64) * stride_scale_k,
                tl.zeros((4,), dtype=tl.float32),
                mask=valid_group,
            )
        return

    d_idx = tl.arange(0, 128)
    cols = group_ids[:, None] * 128 + d_idx[None, :]
    col_mask = cols < K

    vals = tl.load(in_ptr + pid_m * stride_in_m + cols, mask=col_mask, other=0.0).to(
        tl.float32
    )
    absmax = tl.maximum(tl.max(tl.abs(vals), axis=1), EPS)
    scale_raw = absmax * (1.0 / FP8_MAX)

    if SCALE_UE8M0:
        s_bits = scale_raw.to(tl.int32, bitcast=True)
        exp = ((s_bits >> 23) & 0xFF) + ((s_bits & 0x7FFFFF) != 0)
        exp = tl.minimum(tl.maximum(exp, 1), 254)
        scale_bits = tl.where(valid_group, exp << 23, 0x3F800000)
        scales = scale_bits.to(tl.float32, bitcast=True)
        q = tl.clamp(vals / scales[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + pid_m * stride_out_m + cols, q, mask=col_mask)

        exp_masked = tl.where(valid_group, exp, 0)
        packed = tl.sum(exp_masked << (g_idx * 8)).to(tl.int32)
        tl.store(out_scale_ptr + pid_m + pid_pack * stride_scale_k, packed)
    else:
        scales = tl.where(valid_group, scale_raw, 1.0)
        q = tl.clamp(vals / scales[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + pid_m * stride_out_m + cols, q, mask=col_mask)
        tl.store(
            out_scale_ptr + pid_m + group_ids.to(tl.int64) * stride_scale_k,
            scale_raw,
            mask=valid_group,
        )


def _quantize_2d_bf16_to_fp8_tail_k(
    x_2d: torch.Tensor, scale_ue8m0: bool, eps: float = 1e-4
) -> Tuple[torch.Tensor, torch.Tensor]:
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    num_groups = math.ceil(k / _BLOCK)
    num_packed = math.ceil(num_groups / 4)
    x_fp8 = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x_2d.device)
    if m == 0:
        s_cols = num_packed if scale_ue8m0 else num_groups
        s_dtype = torch.int32 if scale_ue8m0 else torch.float32
        return x_fp8, torch.empty((0, s_cols), dtype=s_dtype, device=x_2d.device)

    aligned_m = ((m + 3) // 4) * 4
    if scale_ue8m0:
        s_storage = torch.empty(
            (num_packed, aligned_m), dtype=torch.int32, device=x_2d.device
        )
    else:
        s_storage = torch.empty(
            (num_groups, aligned_m), dtype=torch.float32, device=x_2d.device
        )
    x_scales = s_storage.transpose(0, 1)[:m, :]
    _ernie_tail_k_fp8_quant_2d_kernel[(aligned_m, num_packed)](
        x_2d,
        x_fp8,
        x_scales,
        m,
        x_2d.stride(0),
        x_fp8.stride(0),
        aligned_m,
        K=k,
        NUM_GROUPS=num_groups,
        FP8_MAX=_FP8_E4M3_MAX,
        EPS=eps,
        SCALE_UE8M0=scale_ue8m0,
        num_warps=4,
    )
    return x_fp8, x_scales


@triton.jit(do_not_specialize=["val"])
def _ernie_attn_fill_masked_m_kernel(
    ptr,
    val,
    G: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_G)
    tl.store(ptr + offs, val.to(tl.int32), mask=offs < G)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "in_fp8_stride_t",
        "in_fp8_stride_g",
        "in_s_stride_t",
        "in_s_stride_g",
        "in_s_stride_k",
        "out_fp8_stride_g",
        "out_fp8_stride_m",
        "out_s_stride_g",
        "out_s_stride_k",
    ]
)
def _ernie_attn_tgk_to_gmk_fp8_kernel(
    in_u8_ptr,
    in_s_ptr,
    out_u8_ptr,
    out_s_ptr,
    num_tokens,
    in_fp8_stride_t,
    in_fp8_stride_g,
    in_s_stride_t,
    in_s_stride_g,
    in_s_stride_k,
    out_fp8_stride_g,
    out_fp8_stride_m,
    out_s_stride_g,
    out_s_stride_k,
    K: tl.constexpr,
    PACKED_SF_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_SK: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1).to(tl.int64)
    pid_kb = tl.program_id(2).to(tl.int64)

    if pid_kb == 0:
        sk_offs = tl.arange(0, BLOCK_SK).to(tl.int64)
        sk_mask = sk_offs < PACKED_SF_K
        out_s_addrs = (
            out_s_ptr + pid_g * out_s_stride_g + pid_m + sk_offs * out_s_stride_k
        )
        if pid_m < num_tokens:
            in_s_addrs = (
                in_s_ptr
                + pid_m * in_s_stride_t
                + pid_g * in_s_stride_g
                + sk_offs * in_s_stride_k
            )
            s_vals = tl.load(in_s_addrs, mask=sk_mask, other=0)
            tl.store(out_s_addrs, s_vals, mask=sk_mask)
        else:
            tl.store(
                out_s_addrs,
                tl.zeros((BLOCK_SK,), dtype=tl.int32),
                mask=sk_mask,
            )

    if pid_m >= num_tokens:
        return

    k_offs = pid_kb * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    k_mask = k_offs < K
    in_addrs = in_u8_ptr + pid_m * in_fp8_stride_t + pid_g * in_fp8_stride_g + k_offs
    out_addrs = (
        out_u8_ptr + pid_g * out_fp8_stride_g + pid_m * out_fp8_stride_m + k_offs
    )
    vals = tl.load(in_addrs, mask=k_mask, other=0)
    tl.store(out_addrs, vals, mask=k_mask)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "z_stride_g",
        "z_stride_m",
        "out_stride_t",
        "out_stride_g",
    ]
)
def _ernie_attn_gmr_to_tgr_bf16_kernel(
    z_ptr,
    out_ptr,
    num_tokens,
    z_stride_g,
    z_stride_m,
    out_stride_t,
    out_stride_g,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1).to(tl.int64)
    pid_rb = tl.program_id(2).to(tl.int64)
    if pid_t >= num_tokens:
        return

    r_offs = pid_rb * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    r_mask = r_offs < R
    vals = tl.load(
        z_ptr + pid_g * z_stride_g + pid_t * z_stride_m + r_offs,
        mask=r_mask,
        other=0.0,
    )
    tl.store(
        out_ptr + pid_t * out_stride_t + pid_g * out_stride_g + r_offs,
        vals,
        mask=r_mask,
    )


def _select_packs_per_cta(tma_tokens: int, num_groups: int, packed_sf_k: int) -> int:
    if tma_tokens * num_groups < 256:
        return 1
    return 2 if packed_sf_k % 2 == 0 else 1


def quantize_grouped_bf16_to_fp8(
    x: torch.Tensor,
    eps: Optional[float] = None,
    *,
    scale_ue8m0: Optional[bool] = None,
    group_major_m_buf: int = 0,
    out_gmk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[T, G, K]`` BF16 activations into grouped FP8 + TMA-aligned scales.

    * ``group_major_m_buf == 0`` (default):
      - ``use_ue8m0=True`` (SM100): returns ``(x_fp8 [T, G, K], x_scale [T, G, ceil(K/512)] int32)``
        with strides ``(1, ceil(K/512) * align(T, 4), align(T, 4))``.
      - ``use_ue8m0=False`` (SM90): allocates ``(G, K//128, align(T, 4))`` ``float32`` storage
        and returns ``(x_fp8 [T, G, K], storage.permute(2, 0, 1)[:T, :, :])`` so
        ``deep_gemm.fp8_einsum`` sees MN-major TMA strides with zero extra transpose.
    * ``group_major_m_buf > 0`` (SM120, ``use_ue8m0=True``):
      writes ``(x_fp8_gmk [G, M_buf, K], x_scale_gmk [G, M_buf, ceil(K/512)] int32)``
      directly (into ``out_gmk`` if supplied for zero-allocation CUDA Graph execution).
    """
    if x.dim() != 3:
        raise ValueError(f"Expected 3D [T, G, K] tensor, got shape {tuple(x.shape)}")
    if not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError(
            f"Expected CUDA bfloat16 tensor, got device={x.device} dtype={x.dtype}"
        )
    t, g, k = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if k <= 0 or k % _BLOCK != 0:
        raise ValueError(f"K={k} must be a positive multiple of {_BLOCK}")

    use_ue8m0 = is_deep_gemm_e8m0_used() if scale_ue8m0 is None else bool(scale_ue8m0)
    eff_eps = float(eps) if eps is not None else (1e-10 if use_ue8m0 else 1e-4)
    packed_sf_k = (k + _PACKED_BLOCK_K - 1) // _PACKED_BLOCK_K
    num_k_blocks = k // _BLOCK
    m_buf = int(group_major_m_buf)

    if m_buf > 0:
        if not use_ue8m0:
            raise ValueError("group_major_m_buf > 0 requires scale_ue8m0=True")
        min_m_buf = max(64, ((t + 63) // 64) * 64)
        if m_buf < min_m_buf or m_buf % 4 != 0:
            raise ValueError(
                f"group_major_m_buf={m_buf} must be >= {min_m_buf} and divisible by 4 for T={t}"
            )
        if out_gmk is not None:
            fp8_gmk, scale_gmk = out_gmk
            if (
                fp8_gmk.shape != (g, m_buf, k)
                or fp8_gmk.dtype != torch.float8_e4m3fn
                or not fp8_gmk.is_contiguous()
            ):
                raise ValueError(
                    f"out_gmk[0] must be contiguous float8_e4m3fn {(g, m_buf, k)}, "
                    f"got {tuple(fp8_gmk.shape)} {fp8_gmk.dtype}"
                )
            if (
                scale_gmk.shape != (g, m_buf, packed_sf_k)
                or scale_gmk.dtype != torch.int32
                or scale_gmk.stride(1) != 1
                or scale_gmk.stride(2) != m_buf
            ):
                raise ValueError(
                    f"out_gmk[1] must be TMA-aligned int32 {(g, m_buf, packed_sf_k)}, "
                    f"got {tuple(scale_gmk.shape)} stride={scale_gmk.stride()}"
                )
        else:
            fp8_gmk = torch.empty(
                (g, m_buf, k), dtype=torch.float8_e4m3fn, device=x.device
            )
            scale_gmk = allocate_masked_fp8_scale(
                g, m_buf, k, device=x.device, scale_ue8m0=True
            )

        if t == 0:
            return fp8_gmk, scale_gmk

        packs_per_cta = _select_packs_per_cta(m_buf, g, packed_sf_k)
        grid_3d = (m_buf, g, packed_sf_k // packs_per_cta)
        _grouped_bf16_to_fp8_strided_kernel[grid_3d](
            x,
            fp8_gmk,
            scale_gmk,
            t,
            x_stride_t=x.stride(0),
            x_stride_g=x.stride(1),
            x_stride_k=x.stride(2),
            fp8_stride_t=fp8_gmk.stride(1),
            fp8_stride_g=fp8_gmk.stride(0),
            scale_stride_g=scale_gmk.stride(0),
            scale_stride_k=m_buf,
            K=k,
            NUM_K_BLOCKS=num_k_blocks,
            PACKS_PER_CTA=packs_per_cta,
            FP8_MAX=_FP8_E4M3_MAX,
            EPS=eff_eps,
            SCALE_UE8M0=True,
            num_warps=4,
            num_stages=1,
        )
        return fp8_gmk, scale_gmk

    tma_t = ((t + 3) // 4) * 4
    x_fp8 = torch.empty((t, g, k), dtype=torch.float8_e4m3fn, device=x.device)

    if use_ue8m0:
        scale_work = torch.empty(
            g * packed_sf_k * tma_t, dtype=torch.int32, device=x.device
        ).as_strided(
            (g, t, packed_sf_k),
            (packed_sf_k * tma_t, 1, tma_t),
        )
        if t == 0:
            return x_fp8, scale_work.transpose(0, 1)
        scale_stride_g = scale_work.stride(0)
        scale_ptr_tensor = scale_work
        scale_ret = scale_work.transpose(0, 1)
    else:
        if t == 0:
            return x_fp8, torch.empty(
                (0, g, num_k_blocks), dtype=torch.float32, device=x.device
            )
        scale_storage = torch.empty(
            (g, num_k_blocks, tma_t), dtype=torch.float32, device=x.device
        )
        scale_stride_g = num_k_blocks * tma_t
        scale_ptr_tensor = scale_storage
        scale_ret = scale_storage.permute(2, 0, 1)[:t, :, :]

    packs_per_cta = _select_packs_per_cta(tma_t, g, packed_sf_k)
    if x.is_contiguous() and k % _PACKED_BLOCK_K == 0:
        grid_2d = (tma_t, g * (packed_sf_k // packs_per_cta))
        _grouped_bf16_to_fp8_contig_kernel[grid_2d](
            x,
            x_fp8,
            scale_ptr_tensor,
            t,
            tma_t,
            G=g,
            K=k,
            PACKED_SF_K=packed_sf_k,
            PACKS_PER_CTA=packs_per_cta,
            FP8_MAX=_FP8_E4M3_MAX,
            EPS=eff_eps,
            SCALE_UE8M0=use_ue8m0,
            num_warps=4,
            num_stages=1,
        )
    else:
        grid_3d = (tma_t, g, packed_sf_k // packs_per_cta)
        _grouped_bf16_to_fp8_strided_kernel[grid_3d](
            x,
            x_fp8,
            scale_ptr_tensor,
            t,
            x_stride_t=x.stride(0),
            x_stride_g=x.stride(1),
            x_stride_k=x.stride(2),
            fp8_stride_t=x_fp8.stride(0),
            fp8_stride_g=x_fp8.stride(1),
            scale_stride_g=scale_stride_g,
            scale_stride_k=tma_t,
            K=k,
            NUM_K_BLOCKS=num_k_blocks,
            PACKS_PER_CTA=packs_per_cta,
            FP8_MAX=_FP8_E4M3_MAX,
            EPS=eff_eps,
            SCALE_UE8M0=use_ue8m0,
            num_warps=4,
            num_stages=1,
        )
    return x_fp8, scale_ret


def _dequantize_fp8_activation_eager(
    x_fp8: torch.Tensor, x_scales: torch.Tensor, k: int, dtype: torch.dtype
) -> torch.Tensor:
    m = x_fp8.shape[0]
    k_blocks = math.ceil(k / _BLOCK)
    if x_scales.dtype == torch.int32:
        shifts = torch.tensor([0, 8, 16, 24], device=x_scales.device, dtype=torch.int32)
        exp_bytes = (x_scales.contiguous().unsqueeze(-1) >> shifts) & 0xFF
        sf_f32 = (exp_bytes << 23).view(torch.float32).reshape(m, -1)[:, :k_blocks]
    else:
        sf_f32 = x_scales.float().reshape(m, -1)[:, :k_blocks]
    sf_cols = sf_f32.repeat_interleave(_BLOCK, dim=-1)[:, :k]
    return (x_fp8.float() * sf_cols).to(dtype)


class ErnieFp8Linear(torch.nn.Module):
    """Drop-in replacement for ``Fp8BlockLinear`` keeping FP8 weights on GPU."""

    def __init__(
        self, weight: torch.Tensor, scale: Optional[torch.Tensor] = None
    ) -> None:
        super().__init__()
        if weight.dim() != 2:
            raise ValueError(
                f"Expected 2D weight [N, K], got shape {tuple(weight.shape)}"
            )
        self.out_features, self.in_features = int(weight.shape[0]), int(weight.shape[1])
        self.N, self.K = self.out_features, self.in_features

        if _can_use_cuda_deepgemm(weight, scale, self.N, self.K):
            assert scale is not None
            scale_dev = (
                scale if scale.device == weight.device else scale.to(weight.device)
            )
            if is_deep_gemm_e8m0_used():
                w_fp8 = weight.contiguous()
                s_ready = repack_ernie_fp8_scale_to_int32(scale_dev, self.N, self.K)
            else:
                expected_s = (math.ceil(self.N / _BLOCK), math.ceil(self.K / _BLOCK))
                if scale_dev.shape != expected_s:
                    raise ValueError(
                        f"Scale shape {tuple(scale_dev.shape)} != expected {expected_s}"
                    )
                w_fp8 = weight.contiguous().view(self.K, self.N)
                s_f32 = scale_dev.float().contiguous()
                s_ready = s_f32.view(s_f32.shape[1], s_f32.shape[0])

            self._deepgemm: Optional[CudaFp8DeepGEMMLinear] = CudaFp8DeepGEMMLinear(
                weight=w_fp8,
                weight_scales=s_ready,
                quant_config=_ERNIE_FP8_BLOCK_CFG,
            )
            self._eager: Optional[Fp8BlockLinear] = None
            self.weight = self._deepgemm.weight
            self.weight_scales: Optional[torch.Tensor] = self._deepgemm.weight_scales
            self.is_deepgemm = True
            self.scale_ue8m0: bool = bool(self._deepgemm.scale_ue8m0)
            self._sm103_n_chunks: Optional[
                Tuple[Tuple[int, int, torch.Tensor], ...]
            ] = (
                _build_sm103_linear_n_chunks(scale_dev, self.N, self.K)
                if (
                    is_deep_gemm_e8m0_used()
                    and _is_sm103(weight.device)
                    and self.N > 8192
                    and self.K <= 1024
                    and self.N % _BLOCK == 0
                )
                else None
            )
        else:
            self._deepgemm = None
            self._eager = Fp8BlockLinear(weight, scale)
            self.weight = self._eager.weight
            self.weight_scales = None
            self.is_deepgemm = False
            self.scale_ue8m0 = False
            self._sm103_n_chunks = None

    def maybe_cache_quant_scale(self, max_len: int) -> None:
        if self._deepgemm is not None:
            self._deepgemm.maybe_cache_quant_scale(max_len)

    def quantize_input(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize ``[..., K]`` BF16 input into ``(x_fp8 [M, K], x_scales)``."""
        if x.shape[-1] != self.K:
            raise ValueError(
                f"Input last dim {x.shape[-1]} != expected in_features={self.K}"
            )
        x_2d = x.reshape(-1, self.K).contiguous()
        if self._deepgemm is not None:
            if self.K % _BLOCK == 0:
                return self._deepgemm.quantize_input(x_2d)
            return _quantize_2d_bf16_to_fp8_tail_k(
                x_2d, scale_ue8m0=self._deepgemm.scale_ue8m0
            )
        if self.K % _BLOCK != 0:
            raise RuntimeError(
                f"Fallback quantize_input requires K divisible by {_BLOCK}, got {self.K}"
            )
        m = x_2d.shape[0]
        x_view = x_2d.float().view(m, self.K // _BLOCK, _BLOCK)
        sf = (x_view.abs().amax(dim=-1).clamp(min=1e-4)) / 448.0
        sf = torch.pow(2.0, torch.ceil(torch.log2(sf)))
        x_q = (x_view / sf.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return x_q.view(m, self.K).contiguous(), sf

    def forward_quantized(
        self,
        x_fp8: torch.Tensor,
        x_scales: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run GEMM on pre-quantized ``x_fp8`` (``[..., K]``) and ``x_scales``."""
        if x_fp8.shape[-1] != self.K:
            raise ValueError(
                f"Quantized input last dim {x_fp8.shape[-1]} != expected {self.K}"
            )
        lead_shape = x_fp8.shape[:-1]
        x_fp8_2d = x_fp8.reshape(-1, self.K)
        if self._deepgemm is not None:
            out_2d = out.view(-1, self.N) if out is not None else None
            if self._sm103_n_chunks is not None and int(x_fp8_2d.shape[0]) >= 4096:
                m_rows = int(x_fp8_2d.shape[0])
                dst = (
                    out_2d
                    if out_2d is not None
                    else torch.empty(
                        (m_rows, self.N), dtype=torch.bfloat16, device=x_fp8.device
                    )
                )
                for c0, c1, s_chunk in self._sm103_n_chunks:
                    fp8_gemm_nt(
                        (x_fp8_2d, x_scales),
                        (self.weight[c0:c1], s_chunk),
                        dst[:, c0:c1],
                        c=None,
                        disable_ue8m0_cast=False,
                    )
                return out if out is not None else dst.view(*lead_shape, self.N)
            y_2d = self._deepgemm.forward_quantized(x_fp8_2d, x_scales, out=out_2d)
            return out if out is not None else y_2d.view(*lead_shape, self.N)

        assert self._eager is not None
        x_deq = _dequantize_fp8_activation_eager(
            x_fp8_2d, x_scales, self.K, self._eager.weight.dtype
        )
        y = self._eager(x_deq).view(*lead_shape, self.N)
        if out is not None:
            out.copy_(y)
            return out
        return y

    def forward(
        self, x: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute ``x @ W^T`` accepting arbitrary leading dimensions ``[..., K]``."""
        if x.shape[-1] != self.K:
            raise ValueError(
                f"Input last dim {x.shape[-1]} != expected in_features={self.K}"
            )
        if self._deepgemm is None:
            assert self._eager is not None
            y = self._eager(x)
            if out is not None:
                out.copy_(y)
                return out
            return y

        lead_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.K).contiguous()
        out_2d = out.view(-1, self.N) if out is not None else None
        if self.K % _BLOCK == 0:
            y_2d = self._deepgemm(x_2d, out=out_2d)
        else:
            x_fp8, x_scales = _quantize_2d_bf16_to_fp8_tail_k(
                x_2d, scale_ue8m0=self._deepgemm.scale_ue8m0
            )
            y_2d = self._deepgemm.forward_quantized(x_fp8, x_scales, out=out_2d)
        return out if out is not None else y_2d.view(*lead_shape, self.N)


def _validate_merged_slices(
    slices: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]],
) -> Tuple[Tuple[int, ...], int, bool]:
    if not slices:
        raise ValueError(
            "ErnieMergedFp8Linear requires at least one (weight, scale) slice"
        )

    first_w, first_s = slices[0]
    if first_w.dim() != 2:
        raise ValueError(
            f"Slice 0 weight must be 2D [N_0, K], got shape {tuple(first_w.shape)}"
        )
    k = int(first_w.shape[1])
    w_dtype = first_w.dtype
    w_device = first_w.device
    has_scales = first_s is not None

    out_sizes = []
    num_slices = len(slices)
    for idx, (w_i, s_i) in enumerate(slices):
        if w_i.dim() != 2:
            raise ValueError(
                f"Slice {idx} weight must be 2D, got shape {tuple(w_i.shape)}"
            )
        n_i, k_i = int(w_i.shape[0]), int(w_i.shape[1])
        if n_i <= 0 or k_i != k:
            raise ValueError(
                f"Slice {idx} weight shape {(n_i, k_i)} incompatible with K={k}"
            )
        if w_i.dtype != w_dtype or w_i.device != w_device:
            raise ValueError(
                f"Slice {idx} dtype/device ({w_i.dtype}, {w_i.device}) != ({w_dtype}, {w_device})"
            )
        if idx < num_slices - 1 and n_i % _BLOCK != 0:
            raise ValueError(
                f"Non-final slice {idx} N={n_i} must be divisible by {_BLOCK} "
                "so 128-row scale blocks do not straddle slice boundaries"
            )
        if (s_i is not None) != has_scales:
            raise ValueError("All slices must either all provide scales or all be None")
        if s_i is not None:
            expected_s = (math.ceil(n_i / _BLOCK), math.ceil(k / _BLOCK))
            if s_i.dim() != 2 or s_i.shape != expected_s:
                raise ValueError(
                    f"Slice {idx} scale shape {tuple(s_i.shape)} != expected {expected_s}"
                )
        out_sizes.append(n_i)

    return tuple(out_sizes), k, has_scales


class ErnieMergedFp8Linear(torch.nn.Module):
    """Horizontal GEMM merge (``G-X`` / ``G-QR``) returning zero-copy ``.split`` views."""

    def __init__(
        self, slices: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]]
    ) -> None:
        super().__init__()
        out_sizes, k, has_scales = _validate_merged_slices(slices)
        self.out_sizes: Tuple[int, ...] = out_sizes
        self.in_features = self.K = k
        self.out_features = self.N = sum(out_sizes)

        w_cat = torch.cat([w for w, _ in slices], dim=0).contiguous()
        s_cat = (
            torch.cat(
                [
                    s.to(device=w_cat.device, dtype=torch.float32)
                    for _, s in slices
                    if s is not None
                ],
                dim=0,
            ).contiguous()
            if has_scales
            else None
        )
        self.merged_linear = ErnieFp8Linear(w_cat, s_cat)
        self.weight = self.merged_linear.weight
        self.weight_scales = self.merged_linear.weight_scales
        self.is_deepgemm = self.merged_linear.is_deepgemm
        self.scale_ue8m0: bool = self.merged_linear.scale_ue8m0

    def quantize_input(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.merged_linear.quantize_input(x)

    def forward_quantized(
        self, x_fp8: torch.Tensor, x_scales: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        merged = self.merged_linear.forward_quantized(x_fp8, x_scales)
        return merged.split(self.out_sizes, dim=-1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        merged = self.merged_linear(x)
        return merged.split(self.out_sizes, dim=-1)


# Module-level shared SM120 workspace caches (see the comment at their
# per-instance binding site for the sharing rationale).
_SM120_Z_CACHE_SHARED: Dict[Tuple[torch.device, int], torch.Tensor] = {}
_SM120_MASKED_M_CACHE_SHARED: Dict[torch.device, torch.Tensor] = {}
_SM120_GMK_CACHE_SHARED: Dict[
    Tuple[torch.device, int], Tuple[torch.Tensor, torch.Tensor]
] = {}


class ErnieGroupedFp8Einsum(torch.nn.Module):
    """Grouped FP8 output projection (H-layer ``o_group``) across SM90/SM100/SM120."""

    def __init__(
        self,
        weight: torch.Tensor,
        scale: Optional[torch.Tensor] = None,
        num_groups: int = 8,
    ) -> None:
        super().__init__()
        r, k = _resolve_grouped_weight_dims(weight, num_groups)

        self.num_groups = self.G = num_groups
        self.out_features_per_group = self.R = r
        self.in_features_per_group = self.K = k

        # SM120 static workspaces are shared module-level: every layer of a
        # homogeneous model has the same (G, K, R) geometry, and layers
        # execute sequentially (also inside a captured CUDA graph), so the
        # buffers are dead between layers.  Per-instance caches duplicated
        # ~0.6 GB/rank across the 43 layers for identical buffers.
        self._sm120_z_cache = _SM120_Z_CACHE_SHARED
        self._sm120_masked_m_cache = _SM120_MASKED_M_CACHE_SHARED
        self._sm120_gmk_cache = _SM120_GMK_CACHE_SHARED

        base_can_use = _can_use_cuda_deepgemm(
            weight,
            scale,
            num_groups * r,
            k,
            require_n_block_aligned_on_sm90=True,
        )
        if base_can_use:
            assert scale is not None
            major = _device_arch_major(weight.device)
            if k % _BLOCK != 0:
                raise RuntimeError(
                    f"Illegal grouped FP8 shape (G={num_groups}, R={r}, K={k}) on SM{major}x: "
                    f"requires K divisible by {_BLOCK}"
                )
            if r % _BLOCK != 0 and scale.dim() != 3:
                raise RuntimeError(
                    f"Illegal grouped FP8 shape (G={num_groups}, R={r}, K={k}) on SM{major}x: "
                    f"2D scale requires R divisible by {_BLOCK}"
                )
            if major == 9 and r % 64 != 0:
                raise RuntimeError(
                    f"Illegal grouped FP8 shape (G={num_groups}, R={r}, K={k}) on SM90: "
                    "requires R % 64 == 0"
                )
            if major in (10, 12) and r % 8 != 0:
                raise RuntimeError(
                    f"Illegal grouped FP8 shape (G={num_groups}, R={r}, K={k}) on SM{major}x: "
                    "requires R % 8 == 0"
                )

            scale_dev = (
                scale if scale.device == weight.device else scale.to(weight.device)
            )
            use_ue8m0 = is_deep_gemm_e8m0_used()
            self.w_stk, self.s_stk = prepare_ernie_grouped_fp8_weight(
                weight,
                scale_dev,
                num_groups=num_groups,
                scale_ue8m0=use_ue8m0,
            )
            self._w_bf16: Optional[torch.Tensor] = None
            self.is_deepgemm = True
            self.scale_ue8m0 = use_ue8m0
            self.is_sm120_grouped_gemm = bool(major == 12)
            if self.is_sm120_grouped_gemm:
                self._sm120_masked_m_cache[weight.device] = torch.empty(
                    (num_groups,), dtype=torch.int32, device=weight.device
                )
        else:
            flat_w = weight.reshape(num_groups * r, k)
            flat_s = (
                scale.reshape(math.ceil(num_groups * r / _BLOCK), math.ceil(k / _BLOCK))
                if scale is not None
                else None
            )
            eager_lin = Fp8BlockLinear(flat_w, flat_s)
            self.w_stk = None
            self.s_stk = None
            self._w_bf16 = eager_lin.weight.view(num_groups, r, k)
            self.is_deepgemm = False
            self.scale_ue8m0 = False
            self.is_sm120_grouped_gemm = False

    def _get_sm120_masked_m(self, device: torch.device) -> torch.Tensor:
        if device not in self._sm120_masked_m_cache:
            self._sm120_masked_m_cache[device] = torch.empty(
                (self.G,), dtype=torch.int32, device=device
            )
        return self._sm120_masked_m_cache[device]

    def _get_sm120_gmk_workspace(
        self, device: torch.device, m_buf: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if m_buf <= _SM120_STATIC_M_MAX:
            key = (device, m_buf)
            if key in self._sm120_gmk_cache:
                return self._sm120_gmk_cache[key]
            # A first-time allocation while a CUDA graph is capturing would
            # be served from the graph's private pool and then be reused
            # outside it (or across replays with stale addresses).  The
            # model prewarms these caches before capture; fail loud here so
            # a missed prewarm cannot silently corrupt the graph.
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "ernie55 SM120 GMK workspace cache is empty during CUDA graph "
                    "capture; prewarm the layer before capture (see "
                    "_maybe_prewarm_sm120_sparse_mla / model prewarm path)"
                )
            fp8_gmk = torch.empty(
                (self.G, m_buf, self.K), dtype=torch.float8_e4m3fn, device=device
            )
            scale_gmk = allocate_masked_fp8_scale(
                self.G, m_buf, self.K, device=device, scale_ue8m0=True
            )
            self._sm120_gmk_cache[key] = (fp8_gmk, scale_gmk)
            return fp8_gmk, scale_gmk
        fp8_gmk = torch.empty(
            (self.G, m_buf, self.K), dtype=torch.float8_e4m3fn, device=device
        )
        scale_gmk = allocate_masked_fp8_scale(
            self.G, m_buf, self.K, device=device, scale_ue8m0=True
        )
        return fp8_gmk, scale_gmk

    def _permute_gmr_to_tgr(
        self,
        z_gmr: torch.Tensor,
        actual_t: int,
        out_3d: torch.Tensor,
    ) -> torch.Tensor:
        if actual_t == 0:
            return out_3d
        block_r = 256 if self.R >= 256 else max(16, triton.next_power_of_2(self.R))
        grid = (actual_t, self.G, triton.cdiv(self.R, block_r))
        _ernie_attn_gmr_to_tgr_bf16_kernel[grid](
            z_gmr,
            out_3d,
            actual_t,
            z_gmr.stride(0),
            z_gmr.stride(1),
            out_3d.stride(0),
            out_3d.stride(1),
            R=self.R,
            BLOCK_R=block_r,
            num_warps=4,
        )
        return out_3d

    def forward_quantized_sm120_gmr(
        self,
        x_fp8_gmk: torch.Tensor,
        x_scale_gmk: torch.Tensor,
        actual_t: int,
        *,
        masked_m_buf: Optional[torch.Tensor] = None,
        out_gmr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run SM120 ``m_grouped_fp8_gemm_nt_masked`` returning ``z_buf [G, M_buf, R]``."""
        if not self.is_sm120_grouped_gemm:
            raise RuntimeError(
                "forward_quantized_sm120_gmr is only supported when is_sm120_grouped_gemm=True"
            )
        assert self.w_stk is not None and self.s_stk is not None

        if x_fp8_gmk.dtype != torch.float8_e4m3fn or x_fp8_gmk.dim() != 3:
            raise ValueError(
                f"Expected 3D float8_e4m3fn x_fp8_gmk [G, M_buf, K], got {tuple(x_fp8_gmk.shape)} {x_fp8_gmk.dtype}"
            )
        g_in, m_buf, k_in = (
            int(x_fp8_gmk.shape[0]),
            int(x_fp8_gmk.shape[1]),
            int(x_fp8_gmk.shape[2]),
        )
        if g_in != self.G or k_in != self.K:
            raise ValueError(
                f"Expected x_fp8_gmk shape ({self.G}, M_buf, {self.K}), got {tuple(x_fp8_gmk.shape)}"
            )
        if actual_t < 0 or actual_t > m_buf:
            raise ValueError(f"Invalid actual_t={actual_t} for M_buf={m_buf}")

        min_m_buf = max(64, ((actual_t + 63) // 64) * 64)
        if m_buf < min_m_buf or m_buf % 64 != 0:
            raise ValueError(
                f"SM120 grouped GEMM requires M_buf={m_buf} >= {min_m_buf} and divisible by 64 "
                f"for actual_t={actual_t} (prevents kEpiSubM=64 TMA cross-group overwrite)"
            )

        packed_sf_k = math.ceil(self.K / _PACKED_BLOCK_K)
        if (
            x_scale_gmk.dtype != torch.int32
            or x_scale_gmk.shape != (self.G, m_buf, packed_sf_k)
            or x_scale_gmk.stride(1) != 1
            or x_scale_gmk.stride(2) != m_buf
        ):
            raise ValueError(
                f"Expected TMA-aligned int32 x_scale_gmk {(self.G, m_buf, packed_sf_k)}, "
                f"got {tuple(x_scale_gmk.shape)} dtype={x_scale_gmk.dtype} stride={x_scale_gmk.stride()}"
            )

        if out_gmr is not None:
            if (
                out_gmr.shape != (self.G, m_buf, self.R)
                or out_gmr.dtype != torch.bfloat16
                or not out_gmr.is_contiguous()
            ):
                raise ValueError(
                    f"out_gmr must be contiguous bfloat16 {(self.G, m_buf, self.R)}, "
                    f"got {tuple(out_gmr.shape)} {out_gmr.dtype}"
                )
            z_buf = out_gmr
        elif actual_t <= _SM120_STATIC_M_MAX and m_buf <= _SM120_STATIC_M_MAX:
            z_key = (x_fp8_gmk.device, m_buf)
            z_cached = (
                self._sm120_z_cache[z_key] if z_key in self._sm120_z_cache else None
            )
            if z_cached is None:
                # Same graph-private-pool hazard as _get_sm120_gmk_workspace.
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "ernie55 SM120 Z workspace cache is empty during CUDA graph "
                        "capture; prewarm the layer before capture"
                    )
                z_cached = torch.empty(
                    (self.G, m_buf, self.R),
                    dtype=torch.bfloat16,
                    device=x_fp8_gmk.device,
                )
                self._sm120_z_cache[z_key] = z_cached
            z_buf = z_cached
        else:
            z_buf = torch.empty(
                (self.G, m_buf, self.R),
                dtype=torch.bfloat16,
                device=x_fp8_gmk.device,
            )

        if actual_t == 0:
            return z_buf

        if masked_m_buf is not None:
            if (
                masked_m_buf.shape != (self.G,)
                or masked_m_buf.dtype != torch.int32
                or not masked_m_buf.is_contiguous()
            ):
                raise ValueError(
                    f"masked_m_buf must be contiguous int32 ({self.G},), got {tuple(masked_m_buf.shape)}"
                )
            masked_m = masked_m_buf
        else:
            masked_m = self._get_sm120_masked_m(x_fp8_gmk.device)
            _ernie_attn_fill_masked_m_kernel[(1,)](
                masked_m,
                int(actual_t),
                G=self.G,
                BLOCK_G=max(16, triton.next_power_of_2(self.G)),
                num_warps=1,
            )

        # Force BLOCK_M=64 whenever M_buf is an odd multiple of 64 (e.g. 64, 192)
        # so SM120's BLOCK_M=128 epilogue (2x kEpiSubM=64 TMA stores) never writes
        # past M_buf into the next group's slice.
        align_ctx = (
            configure_deep_gemm_mk_alignment(64)
            if (m_buf % 128 != 0)
            else nullcontext()
        )
        with align_ctx:
            m_grouped_fp8_gemm_nt_masked(
                (x_fp8_gmk, x_scale_gmk),
                (self.w_stk, self.s_stk),
                z_buf,
                masked_m,
                max(1, int(actual_t)),
                disable_ue8m0_cast=False,
            )
        return z_buf

    def quantize_input(self, x_bge: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize ``[..., G, K]`` BF16 activation to ``([T, G, K], x_scale)``."""
        if x_bge.dim() < 3 or x_bge.shape[-2:] != (self.G, self.K):
            raise ValueError(
                f"Expected input [..., {self.G}, {self.K}], got {tuple(x_bge.shape)}"
            )
        x_3d = x_bge.reshape(-1, self.G, self.K)
        use_ue8m0 = self.scale_ue8m0 if self.is_deepgemm else is_deep_gemm_e8m0_used()
        return quantize_grouped_bf16_to_fp8(x_3d, scale_ue8m0=use_ue8m0)

    def forward_quantized(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run grouped FP8 projection on pre-quantized ``[T, G, K]`` input."""
        if x_fp8.dtype != torch.float8_e4m3fn:
            raise ValueError(f"Expected float8_e4m3fn x_fp8, got {x_fp8.dtype}")
        if x_fp8.dim() < 3 or x_fp8.shape[-2:] != (self.G, self.K):
            raise ValueError(
                f"Expected x_fp8 [..., {self.G}, {self.K}], got {tuple(x_fp8.shape)}"
            )
        lead_shape = x_fp8.shape[:-2]
        t = int(math.prod(lead_shape))
        x_fp8_3d = x_fp8 if x_fp8.dim() == 3 else x_fp8.reshape(t, self.G, self.K)

        if not self.is_deepgemm:
            assert self._w_bf16 is not None
            flat_deq = _dequantize_fp8_activation_eager(
                x_fp8_3d.contiguous().view(t * self.G, self.K),
                x_scale.contiguous().view(t * self.G, -1),
                self.K,
                self._w_bf16.dtype,
            ).view(t, self.G, self.K)
            y = torch.einsum("tgk,grk->tgr", flat_deq, self._w_bf16).view(
                *lead_shape, self.G, self.R
            )
            if out is not None:
                out.copy_(y)
                return out
            return y

        out_3d = (
            out.view(t, self.G, self.R)
            if out is not None
            else torch.empty(
                (t, self.G, self.R), dtype=torch.bfloat16, device=x_fp8.device
            )
        )
        if t == 0:
            return out if out is not None else out_3d.view(*lead_shape, self.G, self.R)

        if self.is_sm120_grouped_gemm:
            if x_fp8_3d.stride(-1) != 1:
                raise ValueError("x_fp8 inner dimension must have unit stride")
            packed_sf_k = math.ceil(self.K / _PACKED_BLOCK_K)
            x_scale_3d = x_scale.reshape(t, self.G, packed_sf_k)
            m_buf = max(64, ((t + 63) // 64) * 64)
            fp8_gmk, scale_gmk = self._get_sm120_gmk_workspace(x_fp8.device, m_buf)

            block_k = 512
            block_sk = max(16, triton.next_power_of_2(packed_sf_k))
            grid_pack = (m_buf, self.G, triton.cdiv(self.K, block_k))
            _ernie_attn_tgk_to_gmk_fp8_kernel[grid_pack](
                x_fp8_3d.view(torch.uint8),
                x_scale_3d,
                fp8_gmk.view(torch.uint8),
                scale_gmk,
                t,
                x_fp8_3d.stride(0),
                x_fp8_3d.stride(1),
                x_scale_3d.stride(0),
                x_scale_3d.stride(1),
                x_scale_3d.stride(2),
                fp8_gmk.stride(0),
                fp8_gmk.stride(1),
                scale_gmk.stride(0),
                scale_gmk.stride(2),
                K=self.K,
                PACKED_SF_K=packed_sf_k,
                BLOCK_K=block_k,
                BLOCK_SK=block_sk,
                num_warps=4,
            )
            z_gmr = self.forward_quantized_sm120_gmr(fp8_gmk, scale_gmk, t)
            self._permute_gmr_to_tgr(z_gmr, t, out_3d)
            return out if out is not None else out_3d.view(*lead_shape, self.G, self.R)

        import deep_gemm

        assert self.w_stk is not None and self.s_stk is not None
        recipe = (1, 1, 128) if self.scale_ue8m0 else (1, 128, 128)
        deep_gemm.fp8_einsum(
            "bhr,hdr->bhd",
            (x_fp8_3d, x_scale),
            (self.w_stk, self.s_stk),
            out_3d,
            recipe=recipe,
        )
        return out if out is not None else out_3d.view(*lead_shape, self.G, self.R)

    def forward(
        self, x_bge: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Project ``[..., G, K] -> [..., G, R]`` across SM90, SM100, and SM120."""
        if x_bge.dim() < 3 or x_bge.shape[-2:] != (self.G, self.K):
            raise ValueError(
                f"Expected input [..., {self.G}, {self.K}], got {tuple(x_bge.shape)}"
            )
        lead_shape = x_bge.shape[:-2]
        t = int(math.prod(lead_shape))
        if not self.is_deepgemm:
            assert self._w_bf16 is not None
            x_3d = x_bge.reshape(t, self.G, self.K).to(self._w_bf16.dtype)
            y = torch.einsum("tgk,grk->tgr", x_3d, self._w_bf16).view(
                *lead_shape, self.G, self.R
            )
            if out is not None:
                out.copy_(y)
                return out
            return y

        if t == 0:
            if out is not None:
                return out
            return torch.empty(
                (*lead_shape, self.G, self.R),
                dtype=torch.bfloat16,
                device=x_bge.device,
            )

        x_3d = x_bge.reshape(t, self.G, self.K)
        if self.is_sm120_grouped_gemm:
            m_buf = max(64, ((t + 63) // 64) * 64)
            gmk_ws = self._get_sm120_gmk_workspace(x_bge.device, m_buf)
            fp8_gmk, scale_gmk = quantize_grouped_bf16_to_fp8(
                x_3d,
                scale_ue8m0=True,
                group_major_m_buf=m_buf,
                out_gmk=gmk_ws,
            )
            z_gmr = self.forward_quantized_sm120_gmr(fp8_gmk, scale_gmk, t)
            out_3d = (
                out.view(t, self.G, self.R)
                if out is not None
                else torch.empty(
                    (t, self.G, self.R), dtype=torch.bfloat16, device=x_bge.device
                )
            )
            self._permute_gmr_to_tgr(z_gmr, t, out_3d)
            return out if out is not None else out_3d.view(*lead_shape, self.G, self.R)

        x_fp8, x_scale = quantize_grouped_bf16_to_fp8(
            x_3d, scale_ue8m0=self.scale_ue8m0
        )
        out_3d = out.view(t, self.G, self.R) if out is not None else None
        y_3d = self.forward_quantized(x_fp8, x_scale, out=out_3d)
        return out if out is not None else y_3d.view(*lead_shape, self.G, self.R)
