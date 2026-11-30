"""SM90 TMA+WGMMA SwapAB tail-split FP8 GEMM for tall-N LM heads.

For tall-N FP8 per-block weights on SM90 GPUs whose final N-tile wave only
partially fills the GPU (for example ``N=62080, K=5120`` -> ``485`` N-tiles
of 128 on 78 H20 SMs = ``6 * 78 + 17``), standard persistent SwapAB leaves
61 SMs idle on the final 17-tile tail wave. This kernel runs full K-reductions
for the balanced main blocks across all SMs, splits only the leftover tail
N-tiles along K across idle SMs into a tiny BF16 partial buffer, and reduces
only those tail columns (optionally fusing bias).
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from typing import Optional

import torch

from rtp_llm.models_py.utils.arch import is_sm90

logger = logging.getLogger(__name__)

_KERNEL_CACHE_VERSION = "v1"
_MAX_SM90_SHARED_MEM_BYTES = 232448
_DEFAULT_TMA_REGS = 40
_DEFAULT_MATH_REGS = 232
_SINGLE_CHUNK_MAX_M = 120
_TWO_CHUNK_MIN_M = 129
_TWO_CHUNK_MAX_M = 240

_COMPILE_LOCK = threading.Lock()
_LOADED_KERNEL_CACHE: dict[tuple, tuple[object, object, object]] = {}
_CUBIN_MEM_CACHE: dict[tuple, bytes] = {}
_AVAILABILITY_LOCK = threading.Lock()
_CACHED_INCLUDE_DIRS: Optional[tuple[str, str]] = None
_INCLUDE_CHECKED = False


@dataclass(frozen=True)
class Sm90TailSplitConfig:
    """Resolved geometry and tail-split parameters for a tall-N FP8 GEMM."""

    n: int
    k: int
    sm_count: int
    main_blocks: int
    tail_blocks: int
    tail_split: int
    k_per_split: int
    tail_cols: int
    col_offset: int


_CUDA_KERNEL_SRC = r"""
#ifndef NVRTC_JIT_COMPILATION
#define NVRTC_JIT_COMPILATION
#endif
#include <deep_gemm/nvrtc_std.cuh>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <deep_gemm/nvrtc_cutlass.cuh>
#include <deep_gemm/tma_utils.cuh>
#include <deep_gemm/mma_utils.cuh>
#include <deep_gemm/utils.cuh>

using namespace deep_gemm;

// SwapAB mapping: A is Weight [SHAPE_M (N), SHAPE_K], B is Activation [shape_n (M), SHAPE_K].
template <uint32_t SHAPE_M, uint32_t SHAPE_K, uint32_t BLOCK_M, uint32_t BLOCK_N,
          uint32_t kNumStages, uint32_t kMainBlocks, uint32_t kTailSplit,
          int TMA_REGS, int MATH_REGS>
__global__ void __launch_bounds__(384, 1)
swapab_tail_split_kernel(
    __nv_bfloat16* gmem_d,
    __nv_bfloat16* gmem_tail_partial,
    const float* __restrict__ scales_a,
    const __nv_bfloat16* __restrict__ bias_ptr,
    const __grid_constant__ CUtensorMap tensor_map_a,
    const __grid_constant__ CUtensorMap tensor_map_b,
    const __grid_constant__ CUtensorMap tensor_map_scales_b,
    const __grid_constant__ CUtensorMap tensor_map_d,
    const __grid_constant__ CUtensorMap tensor_map_tail,
    uint32_t shape_n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr uint32_t BLOCK_K = 128;
  constexpr uint32_t K_BLOCKS = SHAPE_K / BLOCK_K;
  constexpr uint32_t kNumMBlocks = SHAPE_M / BLOCK_M;
  constexpr uint32_t kTailOrigBlocks = kNumMBlocks - kMainBlocks;
  constexpr uint32_t kTailTasks = kTailOrigBlocks * kTailSplit;
  constexpr uint32_t kKPerSplit = K_BLOCKS / kTailSplit;
  constexpr uint32_t kNumIterations = K_BLOCKS / kNumStages;
  constexpr uint32_t kTailFullIters = kKPerSplit / kNumStages;
  constexpr uint32_t kTailRemStages = kKPerSplit % kNumStages;
  constexpr uint32_t kNumTMAThreads = 128;
  constexpr uint32_t kNumMathThreads = 256;

  using WGMMA = typename FP8MMASelector<BLOCK_N>::type;
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  constexpr uint32_t SMEM_D_SIZE = BLOCK_N * BLOCK_M * sizeof(__nv_bfloat16);
  constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(__nv_fp8_e4m3);
  constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K * sizeof(__nv_fp8_e4m3);
  constexpr uint32_t SMEM_SCALES_B_SIZE_PER_STAGE = BLOCK_N * sizeof(float);
  constexpr uint32_t SMEM_SCALES_B_SIZE_PER_STAGE_PADDED =
      ((SMEM_SCALES_B_SIZE_PER_STAGE + 127u) / 128u) * 128u;
  constexpr uint32_t SMEM_SCALES_A_SIZE =
      (((K_BLOCKS * sizeof(float)) + sizeof(Barrier) - 1) / sizeof(Barrier)) * sizeof(Barrier);

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();

  if (threadIdx.x == kNumMathThreads) {
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_a));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_b));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_scales_b));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_tail));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto smem_d = reinterpret_cast<__nv_bfloat16*>(smem_buffer);
  __nv_fp8_e4m3* smem_a[kNumStages];
  __nv_fp8_e4m3* smem_b[kNumStages];
  float* smem_scales_b[kNumStages];
  float* smem_scales_a;
  Barrier* full_barriers[kNumStages];
  Barrier* empty_barriers[kNumStages];

  #pragma unroll
  for (int i = 0; i < kNumStages; ++i) {
    smem_a[i] = reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    smem_b[i] = reinterpret_cast<__nv_fp8_e4m3*>(
        smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    smem_scales_b[i] = reinterpret_cast<float*>(
        smem_buffer + SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE) +
        i * SMEM_SCALES_B_SIZE_PER_STAGE_PADDED);
  }
  smem_scales_a = reinterpret_cast<float*>(
      smem_buffer + SMEM_D_SIZE +
      kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SCALES_B_SIZE_PER_STAGE_PADDED));
  auto barrier_start_ptr =
      reinterpret_cast<Barrier*>(reinterpret_cast<uint8_t*>(smem_scales_a) + SMEM_SCALES_A_SIZE);
  #pragma unroll
  for (int i = 0; i < kNumStages; ++i) {
    full_barriers[i] = barrier_start_ptr + i;
    empty_barriers[i] = barrier_start_ptr + kNumStages + i;
  }

  if (threadIdx.x == kNumMathThreads) {
    #pragma unroll
    for (int i = 0; i < kNumStages; ++i) {
      full_barriers[i]->init(1);
      empty_barriers[i]->init(kNumMathThreads / 32);
    }
    cutlass::arch::fence_view_async_shared();
  }
  __syncthreads();

  if (threadIdx.x >= kNumMathThreads) {
    cutlass::arch::warpgroup_reg_dealloc<TMA_REGS>();
    if (threadIdx.x == kNumMathThreads) {
      uint32_t iter_base = 0;
      auto tma_issue = [&](uint32_t s, uint32_t phase, uint32_t k_blk, uint32_t m_global) {
        empty_barriers[s]->wait(phase);
        auto& full_barrier = *full_barriers[s];
        int k_idx = static_cast<int>(k_blk * BLOCK_K);
        tma_copy(&tensor_map_a, reinterpret_cast<uint64_t*>(&full_barrier), smem_a[s], k_idx, m_global);
        tma_copy<1>(&tensor_map_b, reinterpret_cast<uint64_t*>(&full_barrier), smem_b[s], k_idx, 0);
        tma_copy<1>(&tensor_map_scales_b, reinterpret_cast<uint64_t*>(&full_barrier), smem_scales_b[s], 0, k_blk);
        full_barrier.arrive_and_expect_tx(
            SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SCALES_B_SIZE_PER_STAGE);
      };

      for (uint32_t m_block_idx = blockIdx.x; m_block_idx < kMainBlocks; m_block_idx += gridDim.x) {
        uint32_t m_global = m_block_idx * BLOCK_M;
        for (uint32_t k_iter = 0; k_iter < kNumIterations; ++k_iter, ++iter_base) {
          uint32_t phase = (iter_base + 1u) & 1u;
          #pragma unroll
          for (uint32_t s = 0; s < kNumStages; ++s) {
            tma_issue(s, phase, k_iter * kNumStages + s, m_global);
          }
        }
      }
      if (blockIdx.x < kTailTasks) {
        uint32_t tail_blk = blockIdx.x;
        uint32_t split_idx = tail_blk / kTailOrigBlocks;
        uint32_t m_block_idx = kMainBlocks + (tail_blk - split_idx * kTailOrigBlocks);
        uint32_t m_global = m_block_idx * BLOCK_M;
        uint32_t k_blk_start = split_idx * kKPerSplit;
        for (uint32_t k_iter = 0; k_iter < kTailFullIters; ++k_iter, ++iter_base) {
          uint32_t phase = (iter_base + 1u) & 1u;
          #pragma unroll
          for (uint32_t s = 0; s < kNumStages; ++s) {
            tma_issue(s, phase, k_blk_start + k_iter * kNumStages + s, m_global);
          }
        }
        if constexpr (kTailRemStages > 0) {
          uint32_t phase = (iter_base + 1u) & 1u;
          #pragma unroll
          for (uint32_t s = 0; s < kTailRemStages; ++s) {
            tma_issue(s, phase, k_blk_start + kTailFullIters * kNumStages + s, m_global);
          }
          ++iter_base;
        }
      }
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<MATH_REGS>();
    const uint32_t math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
    const uint32_t scale_offset = (lane_idx % 4) * 2;
    uint32_t iter_base = 0;

    auto empty_barrier_arrive = [&](int s) {
      if (lane_idx == 0) empty_barriers[s]->arrive();
    };

    auto store_tile = [&](float (&final_accum)[WGMMA::kNumAccum], const CUtensorMap* tmap_ptr,
                          uint32_t x_coord, uint32_t y_coord) {
      int tid = 0;
      if (lane_idx < 8) tid = lane_idx * BLOCK_M;
      else if (lane_idx < 16) tid = (lane_idx - 8) * BLOCK_M + 8;
      else if (lane_idx < 24) tid = (lane_idx - 8) * BLOCK_M;
      else tid = (lane_idx - 16) * BLOCK_M + 8;

      #pragma unroll
      for (int i = 0; i < WGMMA::kNumAccum / 8; ++i) {
        SM90_U32x4_STSM_T<nv_bfloat162>::copy(
            __float22bfloat162_rn({final_accum[i * 8 + 0], final_accum[i * 8 + 1]}),
            __float22bfloat162_rn({final_accum[i * 8 + 2], final_accum[i * 8 + 3]}),
            __float22bfloat162_rn({final_accum[i * 8 + 4], final_accum[i * 8 + 5]}),
            __float22bfloat162_rn({final_accum[i * 8 + 6], final_accum[i * 8 + 7]}),
            smem_d + warp_idx * 16 + i * 16 * BLOCK_M + tid);
      }
      if constexpr (WGMMA::kNumAccum % 8 != 0) {
        SM90_U32x2_STSM_T<nv_bfloat162>::copy(
            __float22bfloat162_rn({final_accum[WGMMA::kNumAccum / 8 * 8 + 0],
                                   final_accum[WGMMA::kNumAccum / 8 * 8 + 1]}),
            __float22bfloat162_rn({final_accum[WGMMA::kNumAccum / 8 * 8 + 2],
                                   final_accum[WGMMA::kNumAccum / 8 * 8 + 3]}),
            smem_d + warp_idx * 16 + WGMMA::kNumAccum / 8 * 16 * BLOCK_M + tid);
      }
      cute::tma_store_fence();
      cutlass::arch::NamedBarrier(kNumMathThreads).sync();
      if (threadIdx.x == 0) {
        cute::SM90_TMA_STORE_2D::copy(tmap_ptr, smem_d, x_coord, y_coord);
        cute::tma_store_arrive();
        cute::tma_store_wait<0>();
      }
      __syncwarp();
    };

    auto math_step = [&](uint32_t s, uint32_t phase, uint32_t k_blk,
                         float (&accum)[WGMMA::kNumAccum], float (&final_accum)[WGMMA::kNumAccum]) {
      float scale_a_0 = ld_shared(smem_scales_a + k_blk);
      full_barriers[s]->wait(phase);
      float scale_0_0[WGMMA::kNumAccum / 4], scale_0_1[WGMMA::kNumAccum / 4];
      #pragma unroll
      for (int i = 0; i < WGMMA::kNumAccum / 4; ++i) {
        float2 sb = ld_shared(reinterpret_cast<const float2*>(smem_scales_b[s] + i * 8 + scale_offset));
        scale_0_0[i] = scale_a_0 * sb.x;
        scale_0_1[i] = scale_a_0 * sb.y;
      }
      #pragma unroll
      for (int i = 0; i < WGMMA::kNumAccum; ++i) warpgroup_fence_operand(accum[i]);
      warpgroup_arrive();
      #pragma unroll
      for (int k = 0; k < BLOCK_K / WGMMA::K; ++k) {
        auto desc_a = make_smem_desc(smem_a[s] + math_wg_idx * WGMMA::M * BLOCK_K + k * WGMMA::K, 1);
        auto desc_b = make_smem_desc(smem_b[s] + k * WGMMA::K, 1);
        WGMMA::wgmma(desc_a, desc_b, accum, k);
      }
      warpgroup_commit_batch();
      #pragma unroll
      for (int i = 0; i < WGMMA::kNumAccum; ++i) warpgroup_fence_operand(accum[i]);
      warpgroup_wait<0>();
      empty_barrier_arrive(s);
      #pragma unroll
      for (int i = 0; i < WGMMA::kNumAccum / 4; ++i) {
        final_accum[i * 4 + 0] += scale_0_0[i] * accum[i * 4 + 0];
        final_accum[i * 4 + 1] += scale_0_1[i] * accum[i * 4 + 1];
        final_accum[i * 4 + 2] += scale_0_0[i] * accum[i * 4 + 2];
        final_accum[i * 4 + 3] += scale_0_1[i] * accum[i * 4 + 3];
      }
    };

    for (uint32_t m_block_idx = blockIdx.x; m_block_idx < kMainBlocks; m_block_idx += gridDim.x) {
      if (threadIdx.x >= 32) {
        const float* local_scales_a = scales_a + m_block_idx * K_BLOCKS;
        #pragma unroll
        for (uint32_t i = threadIdx.x - 32; i < K_BLOCKS; i += (kNumMathThreads - 32)) {
          st_shared(smem_scales_a + i, __ldg(local_scales_a + i));
        }
      }
      cutlass::arch::NamedBarrier(kNumMathThreads).sync();

      float accum[WGMMA::kNumAccum], final_accum[WGMMA::kNumAccum] = {0.0f};
      for (uint32_t k_iter = 0; k_iter < kNumIterations; ++k_iter, ++iter_base) {
        uint32_t phase = iter_base & 1u;
        #pragma unroll
        for (uint32_t s = 0; s < kNumStages; ++s) {
          math_step(s, phase, k_iter * kNumStages + s, accum, final_accum);
        }
      }
      if (bias_ptr != nullptr) {
        uint32_t n_row0 = m_block_idx * BLOCK_M + warp_idx * 16u + (lane_idx >> 2);
        float b0 = __bfloat162float(__ldg(bias_ptr + n_row0));
        float b1 = __bfloat162float(__ldg(bias_ptr + n_row0 + 8u));
        #pragma unroll
        for (int i = 0; i < WGMMA::kNumAccum / 4; ++i) {
          final_accum[i * 4 + 0] += b0;
          final_accum[i * 4 + 1] += b0;
          final_accum[i * 4 + 2] += b1;
          final_accum[i * 4 + 3] += b1;
        }
      }
      store_tile(final_accum, &tensor_map_d, m_block_idx * BLOCK_M, 0);
    }

    if (blockIdx.x < kTailTasks) {
      uint32_t tail_blk = blockIdx.x;
      uint32_t split_idx = tail_blk / kTailOrigBlocks;
      uint32_t tail_local_m = tail_blk - split_idx * kTailOrigBlocks;
      uint32_t m_block_idx = kMainBlocks + tail_local_m;
      uint32_t k_blk_start = split_idx * kKPerSplit;

      if (threadIdx.x >= 32) {
        const float* local_scales_a = scales_a + m_block_idx * K_BLOCKS;
        #pragma unroll
        for (uint32_t i = threadIdx.x - 32; i < K_BLOCKS; i += (kNumMathThreads - 32)) {
          st_shared(smem_scales_a + i, __ldg(local_scales_a + i));
        }
      }
      cutlass::arch::NamedBarrier(kNumMathThreads).sync();

      float accum[WGMMA::kNumAccum], final_accum[WGMMA::kNumAccum] = {0.0f};
      for (uint32_t k_iter = 0; k_iter < kTailFullIters; ++k_iter, ++iter_base) {
        uint32_t phase = iter_base & 1u;
        #pragma unroll
        for (uint32_t s = 0; s < kNumStages; ++s) {
          math_step(s, phase, k_blk_start + k_iter * kNumStages + s, accum, final_accum);
        }
      }
      if constexpr (kTailRemStages > 0) {
        uint32_t phase = iter_base & 1u;
        #pragma unroll
        for (uint32_t s = 0; s < kTailRemStages; ++s) {
          math_step(s, phase, k_blk_start + kTailFullIters * kNumStages + s, accum, final_accum);
        }
        ++iter_base;
      }
      store_tile(final_accum, &tensor_map_tail, tail_local_m * BLOCK_M, split_idx * shape_n);
    }
  }
#endif
}

template <uint32_t kTailSplit>
__global__ void tail_reduce_bf16_k(
    const __nv_bfloat16* __restrict__ tail,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ bias_ptr,
    uint32_t shape_m,
    uint32_t out_n,
    uint32_t tail_cols,
    uint32_t col_offset) {
  uint32_t row = blockIdx.y;
  uint32_t col = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
  if (row >= shape_m || col + 7u >= tail_cols) return;
  uint32_t tail_plane = shape_m * tail_cols;
  uint32_t tail_off = row * tail_cols + col;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (uint32_t s = 0; s < kTailSplit; ++s) {
    uint4 v = *reinterpret_cast<const uint4*>(tail + s * tail_plane + tail_off);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(b2[i]);
      acc[i * 2 + 0] += f.x;
      acc[i * 2 + 1] += f.y;
    }
  }
  if (bias_ptr != nullptr) {
    uint4 bv = *reinterpret_cast<const uint4*>(bias_ptr + col_offset + col);
    const __nv_bfloat162* bb2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 bf = __bfloat1622float2(bb2[i]);
      acc[i * 2 + 0] += bf.x;
      acc[i * 2 + 1] += bf.y;
    }
  }
  uint4 out_v;
  __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    ob2[i] = __float22bfloat162_rn({acc[i * 2 + 0], acc[i * 2 + 1]});
  }
  *reinterpret_cast<uint4*>(out + row * out_n + col_offset + col) = out_v;
}
"""


def _resolve_include_dirs() -> Optional[tuple[str, str]]:
    global _CACHED_INCLUDE_DIRS, _INCLUDE_CHECKED
    if _INCLUDE_CHECKED:
        return _CACHED_INCLUDE_DIRS
    with _AVAILABILITY_LOCK:
        if _INCLUDE_CHECKED:
            return _CACHED_INCLUDE_DIRS
        dg_dir: Optional[str] = None
        cuda_inc: Optional[str] = None
        try:
            import flashinfer

            candidate_dg = os.path.join(
                os.path.dirname(flashinfer.__file__),
                "data",
                "csrc",
                "nv_internal",
                "tensorrt_llm",
            )
            if os.path.isfile(os.path.join(candidate_dg, "deep_gemm", "mma_utils.cuh")):
                dg_dir = candidate_dg
        except Exception:
            dg_dir = None

        cuda_inc_candidates: list[str] = []
        try:
            from torch.utils.cpp_extension import CUDA_HOME as torch_cuda_home
        except Exception:
            torch_cuda_home = None
        if torch_cuda_home:
            cuda_inc_candidates.append(os.path.join(torch_cuda_home, "include"))
        cuda_inc_candidates.extend(
            (
                "/usr/local/cuda/include",
                "/usr/local/cuda-13.2/include",
                "/usr/local/cuda-13/include",
            )
        )
        for p in cuda_inc_candidates:
            if os.path.isfile(os.path.join(p, "cuda_bf16.h")):
                cuda_inc = p
                break

        try:
            from cuda.bindings import driver as _drv  # noqa: F401
            from cuda.bindings import nvrtc as _nvrtc  # noqa: F401
        except Exception:
            dg_dir = None
            cuda_inc = None

        if dg_dir is not None and cuda_inc is not None:
            _CACHED_INCLUDE_DIRS = (dg_dir, cuda_inc)
        else:
            _CACHED_INCLUDE_DIRS = None
        _INCLUDE_CHECKED = True
        return _CACHED_INCLUDE_DIRS


def is_sm90_lmhead_splitk_available() -> bool:
    """Return True when SM90 hardware, CUDA NVRTC bindings, and headers exist."""
    if not torch.cuda.is_available() or not is_sm90():
        return False
    return _resolve_include_dirs() is not None


def _shared_mem_bytes(k_blocks: int, num_stages: int, bn: int) -> int:
    smem_d = bn * 128 * 2
    smem_a_per_stage = 128 * 128
    smem_b_per_stage = bn * 128
    smem_sb_per_stage = ((bn * 4 + 127) // 128) * 128
    smem_sa = ((k_blocks * 4 + 7) // 8) * 8
    smem_barriers = num_stages * 16
    return (
        smem_d
        + num_stages * (smem_a_per_stage + smem_b_per_stage + smem_sb_per_stage)
        + smem_sa
        + smem_barriers
    )


def _select_num_stages(k_blocks: int, bn: int) -> Optional[int]:
    for st in (8, 6, 5, 4):
        if (
            k_blocks % st == 0
            and _shared_mem_bytes(k_blocks, st, bn) <= _MAX_SM90_SHARED_MEM_BYTES
        ):
            return st
    return None


def select_sm90_tail_split_config(
    n: int, k: int, sm_count: int
) -> Optional[Sm90TailSplitConfig]:
    """Return SM90 tail-split parameters for eligible tall-N GEMM shapes."""
    if n < 32768 or n % 128 != 0 or k % 128 != 0 or sm_count <= 0:
        return None
    n_blocks = n // 128
    k_blocks = k // 128
    rem = n_blocks % sm_count
    main_blocks = n_blocks - rem
    if rem == 0 or main_blocks <= 0:
        return None
    tail_split = 0
    for cand in (4, 3, 2):
        if rem * cand <= sm_count and k_blocks % cand == 0:
            tail_split = cand
            break
    if tail_split == 0:
        return None
    # Verify main-loop stage counts exist for both small and large chunks.
    if (
        _select_num_stages(k_blocks, 32) is None
        or _select_num_stages(k_blocks, 120) is None
    ):
        return None
    return Sm90TailSplitConfig(
        n=n,
        k=k,
        sm_count=sm_count,
        main_blocks=main_blocks,
        tail_blocks=rem,
        tail_split=tail_split,
        k_per_split=k_blocks // tail_split,
        tail_cols=rem * 128,
        col_offset=main_blocks * 128,
    )


def is_winning_lmhead_splitk_m(m: int) -> bool:
    """Empirical SM90 H20 winning batch sizes where tail-split beats DeepGEMM."""
    if m <= 0 or m > _TWO_CHUNK_MAX_M:
        return False
    if m <= 56:
        return True
    if 65 <= m <= _SINGLE_CHUNK_MAX_M:
        return True
    if _TWO_CHUNK_MIN_M <= m <= _TWO_CHUNK_MAX_M:
        return True
    return False


def _disk_cache_dir() -> str:
    return os.path.join(
        os.path.realpath(tempfile.gettempdir()),
        f"rtp-llm-{os.getuid()}",
        "sm90_lmhead_splitk",
    )


def _compile_cubin(
    n: int,
    k: int,
    bn: int,
    st: int,
    main_blocks: int,
    tail_split: int,
    dg_dir: str,
    cuda_inc: str,
) -> bytes:
    from cuda.bindings import nvrtc

    err, major, minor = nvrtc.nvrtcVersion()
    nvrtc_ver = (major, minor) if err == nvrtc.nvrtcResult.NVRTC_SUCCESS else (0, 0)
    key = (
        _KERNEL_CACHE_VERSION,
        n,
        k,
        bn,
        st,
        main_blocks,
        tail_split,
        _DEFAULT_TMA_REGS,
        _DEFAULT_MATH_REGS,
        nvrtc_ver,
    )
    if key in _CUBIN_MEM_CACHE:
        return _CUBIN_MEM_CACHE[key]

    key_hash = hashlib.sha256(
        f"{key}:{dg_dir}:{_CUDA_KERNEL_SRC}".encode("utf-8")
    ).hexdigest()[:32]
    cache_dir = _disk_cache_dir()
    cubin_path = os.path.join(cache_dir, f"tail_split_{key_hash}.cubin")
    if os.path.isfile(cubin_path):
        try:
            with open(cubin_path, "rb") as f:
                data = f.read()
            if data:
                _CUBIN_MEM_CACHE[key] = data
                return data
        except OSError:
            pass

    inst = f"""
{_CUDA_KERNEL_SRC}
__global__ void _anchor() {{
  void* p0 = (void*)&swapab_tail_split_kernel<{n}, {k}, 128, {bn}, {st}, {main_blocks}, {tail_split}, {_DEFAULT_TMA_REGS}, {_DEFAULT_MATH_REGS}>;
  void* p1 = (void*)&tail_reduce_bf16_k<{tail_split}>;
}}
"""
    opts = [
        b"-std=c++17",
        b"--gpu-architecture=sm_90a",
        b"-default-device",
        b"-D__FORCE_INCLUDE_CUDA_FP16_HPP_FROM_FP16_H__=1",
        b"-D__FORCE_INCLUDE_CUDA_BF16_HPP_FROM_BF16_H__=1",
        b"--diag-suppress=161,174,177,940",
        f"-I{dg_dir}".encode("utf-8"),
        f"-I{cuda_inc}".encode("utf-8"),
    ]
    err, prog = nvrtc.nvrtcCreateProgram(
        inst.encode("utf-8"), b"lmhead_splitk.cu", 0, [], []
    )
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"nvrtcCreateProgram failed: {err}")
    try:
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, lsz = nvrtc.nvrtcGetProgramLogSize(prog)
            buf = bytearray(lsz)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(
                f"NVRTC compilation failed ({err}): {buf.decode(errors='replace')}"
            )
        _, csz = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = bytearray(csz)
        nvrtc.nvrtcGetCUBIN(prog, cubin)
    finally:
        nvrtc.nvrtcDestroyProgram(prog)

    data = bytes(cubin)
    _CUBIN_MEM_CACHE[key] = data
    try:
        os.makedirs(cache_dir, exist_ok=True)
        tmp_path = f"{cubin_path}.tmp.{os.getpid()}.{threading.get_ident()}"
        with open(tmp_path, "wb") as f:
            f.write(data)
        os.replace(tmp_path, cubin_path)
    except OSError:
        pass
    return data


def _get_loaded_kernels(
    device: torch.device,
    cfg: Sm90TailSplitConfig,
    bn: int,
    st: int,
    smem_bytes: int,
) -> tuple[object, object]:
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, cfg.n, cfg.k, bn, st, cfg.main_blocks, cfg.tail_split)
    cached = _LOADED_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached[1], cached[2]

    dirs = _resolve_include_dirs()
    if dirs is None:
        raise RuntimeError("SM90 LM head split-K NVRTC headers are unavailable")
    dg_dir, cuda_inc = dirs

    from cuda.bindings import driver

    with _COMPILE_LOCK:
        cached = _LOADED_KERNEL_CACHE.get(key)
        if cached is not None:
            return cached[1], cached[2]

        (err,) = driver.cuInit(0)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuInit failed: {err}")

        cubin = _compile_cubin(
            cfg.n,
            cfg.k,
            bn,
            st,
            cfg.main_blocks,
            cfg.tail_split,
            dg_dir,
            cuda_inc,
        )
        with torch.cuda.device(dev_idx):
            # Ensure the device primary context is active before cuLibraryLoadData.
            err, lib = driver.cuLibraryLoadData(cubin, [], [], 0, [], [], 0)
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuLibraryLoadData failed: {err}")
            err, count = driver.cuLibraryGetKernelCount(lib)
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuLibraryGetKernelCount failed: {err}")
            err, kernels = driver.cuLibraryEnumerateKernels(count, lib)
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuLibraryEnumerateKernels failed: {err}")
            gemm_fn = None
            reduce_fn = None
            for k in kernels:
                _, name = driver.cuKernelGetName(k)
                s = name.decode() if isinstance(name, bytes) else name
                _, fn = driver.cuKernelGetFunction(k)
                if "swapab_tail_split_kernel" in s:
                    gemm_fn = fn
                elif "tail_reduce_bf16_k" in s:
                    reduce_fn = fn
            if gemm_fn is None or reduce_fn is None:
                raise RuntimeError("Failed to resolve compiled tail-split kernels")
            (err,) = driver.cuFuncSetAttribute(
                gemm_fn,
                driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem_bytes,
            )
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuFuncSetAttribute failed: {err}")
        _LOADED_KERNEL_CACHE[key] = (lib, gemm_fn, reduce_fn)
        return gemm_fn, reduce_fn


def _make_tma_2d(
    driver,
    dtype,
    addr: int,
    gmem_dim: list[int],
    stride_bytes: int,
    smem_dim: list[int],
    swizzle,
):
    err, tmap = driver.cuTensorMapEncodeTiled(
        dtype,
        2,
        addr,
        [driver.cuuint64_t(x) for x in gmem_dim],
        [driver.cuuint64_t(stride_bytes)],
        [driver.cuuint32_t(x) for x in smem_dim],
        [driver.cuuint32_t(1), driver.cuuint32_t(1)],
        driver.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle,
        driver.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        driver.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
    return tmap


def _launch_chunk(
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    input_fp8_chunk: torch.Tensor,
    input_scales: torch.Tensor,
    output_chunk: torch.Tensor,
    tail_buf: torch.Tensor,
    bias_ptr_val: int,
    cfg: Sm90TailSplitConfig,
    m_offset: int,
    tma_a,
    ctypes,
    driver,
) -> None:
    chunk_m = input_fp8_chunk.shape[0]
    k_blocks = cfg.k // 128
    bn = max(16, ((chunk_m + 7) // 8) * 8)
    st = _select_num_stages(k_blocks, bn)
    if st is None:
        raise RuntimeError(f"No valid stage count for N={cfg.n}, K={cfg.k}, bn={bn}")
    smem_bytes = _shared_mem_bytes(k_blocks, st, bn)
    gemm_fn, reduce_fn = _get_loaded_kernels(weight.device, cfg, bn, st, smem_bytes)

    stream = torch.cuda.current_stream(weight.device).cuda_stream

    tma_b = _make_tma_2d(
        driver,
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        input_fp8_chunk.data_ptr(),
        [cfg.k, chunk_m],
        cfg.k,
        [128, bn],
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
    )
    am = input_scales.stride(1)
    xs_addr = input_scales.data_ptr() + m_offset * 4
    tma_sb = _make_tma_2d(
        driver,
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        xs_addr,
        [chunk_m, k_blocks],
        am * 4,
        [bn, 1],
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
    )
    tma_d = _make_tma_2d(
        driver,
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        output_chunk.data_ptr(),
        [cfg.n, chunk_m],
        cfg.n * 2,
        [128, min(bn, chunk_m)],
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
    )
    tma_tail = _make_tma_2d(
        driver,
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        tail_buf.data_ptr(),
        [cfg.tail_cols, cfg.tail_split * chunk_m],
        cfg.tail_cols * 2,
        [128, min(bn, chunk_m)],
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
    )

    lcfg = driver.CUlaunchConfig()
    lcfg.gridDimX, lcfg.gridDimY, lcfg.gridDimZ = cfg.sm_count, 1, 1
    lcfg.blockDimX, lcfg.blockDimY, lcfg.blockDimZ = 384, 1, 1
    lcfg.sharedMemBytes, lcfg.hStream = smem_bytes, stream
    lcfg.attrs, lcfg.numAttrs = [], 0
    pd = ctypes.c_void_p(output_chunk.data_ptr())
    pt = ctypes.c_void_p(tail_buf.data_ptr())
    ps = ctypes.c_void_p(weight_scales.data_ptr())
    pb = ctypes.c_void_p(bias_ptr_val)
    pm = ctypes.c_uint32(chunk_m)
    ptrs = (ctypes.c_void_p * 10)(
        ctypes.addressof(pd),
        ctypes.addressof(pt),
        ctypes.addressof(ps),
        ctypes.addressof(pb),
        tma_a.getPtr(),
        tma_b.getPtr(),
        tma_sb.getPtr(),
        tma_d.getPtr(),
        tma_tail.getPtr(),
        ctypes.addressof(pm),
    )
    (err,) = driver.cuLaunchKernelEx(lcfg, gemm_fn, ctypes.addressof(ptrs), 0)
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernelEx(swapab_tail_split) failed: {err}")

    rcfg = driver.CUlaunchConfig()
    rcfg.gridDimX = (cfg.tail_cols + 8 * 256 - 1) // (8 * 256)
    rcfg.gridDimY, rcfg.gridDimZ = chunk_m, 1
    rcfg.blockDimX, rcfg.blockDimY, rcfg.blockDimZ = 256, 1, 1
    rcfg.sharedMemBytes, rcfg.hStream = 0, stream
    rcfg.attrs, rcfg.numAttrs = [], 0
    p_m = ctypes.c_uint32(chunk_m)
    p_n = ctypes.c_uint32(cfg.n)
    p_tc = ctypes.c_uint32(cfg.tail_cols)
    p_co = ctypes.c_uint32(cfg.col_offset)
    rptrs = (ctypes.c_void_p * 7)(
        ctypes.addressof(pt),
        ctypes.addressof(pd),
        ctypes.addressof(pb),
        ctypes.addressof(p_m),
        ctypes.addressof(p_n),
        ctypes.addressof(p_tc),
        ctypes.addressof(p_co),
    )
    (err,) = driver.cuLaunchKernelEx(rcfg, reduce_fn, ctypes.addressof(rptrs), 0)
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernelEx(tail_reduce_bf16_k) failed: {err}")


def run_sm90_lmhead_splitk(
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    input_fp8: torch.Tensor,
    input_scales: torch.Tensor,
    output: torch.Tensor,
    cfg: Sm90TailSplitConfig,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute SM90 SwapAB tail-split FP8 GEMM into contiguous BF16 ``output``."""
    import ctypes

    from cuda.bindings import driver

    m = input_fp8.shape[0]
    if m <= _SINGLE_CHUNK_MAX_M:
        chunks = ((0, m),)
    else:
        m0 = ((m // 2 + 7) // 8) * 8
        m1 = m - m0
        chunks = ((0, m0), (m0, m1))

    max_chunk_m = max(cm for _, cm in chunks)
    tail_ws = torch.empty(
        cfg.tail_split * max_chunk_m * cfg.tail_cols,
        dtype=torch.bfloat16,
        device=output.device,
    )
    bias_ptr_val = 0 if bias is None else bias.data_ptr()

    tma_a = _make_tma_2d(
        driver,
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        weight.data_ptr(),
        [cfg.k, cfg.n],
        cfg.k,
        [128, 128],
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
    )

    for m_offset, chunk_m in chunks:
        tbuf = tail_ws[: cfg.tail_split * chunk_m * cfg.tail_cols]
        _launch_chunk(
            weight=weight,
            weight_scales=weight_scales,
            input_fp8_chunk=input_fp8[m_offset : m_offset + chunk_m],
            input_scales=input_scales,
            output_chunk=output[m_offset : m_offset + chunk_m],
            tail_buf=tbuf,
            bias_ptr_val=bias_ptr_val,
            cfg=cfg,
            m_offset=m_offset,
            tma_a=tma_a,
            ctypes=ctypes,
            driver=driver,
        )
    return output
