"""SM90 small-M FP8 GEMM/GEMV optimization kernels for H20-scale TP linear ops.

Combines three SM90 primitives calibrated against FlashInfer SM90 and DeepGEMM
inside CUDAGraph on 78-SM H20:

1. ``M=1`` warp-reduced E4M3-to-F16x2 vector-matrix GEMVs (plus SMEM-cached
   BF16 activation GEMV for ``N=5120, K=1536``).
2. Non-multicast (``mc=1``) TMA+WGMMA SwapAB kernels (``BM=64/128``,
   ``BN=16..56``, single- and multi-pass, optional ``SPLIT_K=2`` + BF16 reduce)
   avoiding FlashInfer's 7% cluster multicast slowdown at tiny N.
3. Self-resetting 78-CTA Stream-K TMA+WGMMA SwapAB kernel (``lmem=0``) for high-K
   or wave-imbalanced shapes (e.g. ``(5120, 4352)`` and ``(5120, 10240)``).
"""

from __future__ import annotations

import ctypes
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
_H20_SM_COUNT = 78

_COMPILE_LOCK = threading.Lock()
_LOADED_KERNEL_CACHE: dict[tuple, tuple[object, object, Optional[object]]] = {}
_CUBIN_MEM_CACHE: dict[tuple, bytes] = {}
_AVAILABILITY_LOCK = threading.Lock()
_CACHED_INCLUDE_DIRS: Optional[tuple[str, str]] = None
_INCLUDE_CHECKED = False
_WORKSPACE_LOCK = threading.Lock()
_WORKSPACES_BY_DEVICE: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
_RETIRED_WORKSPACES: list[torch.Tensor] = []
_SM_COUNTS_BY_DEVICE: dict[int, int] = {}


@dataclass(frozen=True)
class Sm90SmallmPlan:
    """Resolved SM90 small-M dispatch plan for an exact (N, K, M, dtype)."""

    kind: str  # "gemv_u4", "gemv_bf16", "mc1", "streamk"
    bm: int = 128
    bn: int = 16
    mp: int = 1
    stages: int = 8
    split_k: int = 1
    max_ctas_per_sm: int = 1
    rows_per_warp: int = 2
    num_warps: int = 4
    occ: int = 4

    @property
    def needs_tma_scales(self) -> bool:
        return self.kind in ("mc1", "streamk")

    @property
    def needs_fp8_input(self) -> bool:
        return self.kind != "gemv_bf16"


_CUDA_KERNEL_SRC = r"""
#ifndef NVRTC_JIT_COMPILATION
#define NVRTC_JIT_COMPILATION
#endif
#include <deep_gemm/nvrtc_std.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <deep_gemm/nvrtc_cutlass.cuh>
#include <deep_gemm/tma_utils.cuh>
#include <deep_gemm/mma_utils.cuh>
#include <deep_gemm/utils.cuh>

using namespace deep_gemm;

__device__ __forceinline__ float4 ld_global_cg_f4(const float4* ptr) {
  float4 r;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
               : "l"(ptr));
  return r;
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr));
  return r;
}

__device__ __forceinline__ uint4 ld_global_nc_u4(const uint4* ptr) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr));
  return r;
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint32_t x16_packed) {
  uint16_t v = static_cast<uint16_t>(x16_packed);
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}

__device__ __forceinline__ uint32_t h2_mul_u32(uint32_t a, uint32_t b) {
  __half2 ha = *reinterpret_cast<const __half2*>(&a);
  __half2 hb = *reinterpret_cast<const __half2*>(&b);
  __half2 hr = __hmul2(ha, hb);
  return *reinterpret_cast<const uint32_t*>(&hr);
}

__device__ __forceinline__ uint32_t h2_fma_u32(uint32_t a, uint32_t b, uint32_t c) {
  __half2 ha = *reinterpret_cast<const __half2*>(&a);
  __half2 hb = *reinterpret_cast<const __half2*>(&b);
  __half2 hc = *reinterpret_cast<const __half2*>(&c);
  __half2 hr = __hfma2(ha, hb, hc);
  return *reinterpret_cast<const uint32_t*>(&hr);
}

__device__ __forceinline__ uint32_t atom_acq_rel_gpu_add(uint32_t* addr) {
  uint32_t prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(addr) : "memory");
  return prev;
}

// Non-multicast (mc=1) SwapAB TMA+WGMMA kernel with optional SPLIT_K & NUM_M_PASSES.
template <uint32_t SHAPE_M, uint32_t SHAPE_K,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t NUM_M_PASSES,
          uint32_t kNumStages, uint32_t SPLIT_K, int MAX_CTAS_PER_SM>
__global__ void __launch_bounds__((BLOCK_M == 64 ? 128 : 256) + 128, MAX_CTAS_PER_SM)
swapab_mc1_kernel(
    const float* __restrict__ scales_a,
    const __nv_bfloat16* __restrict__ bias_ptr,
    const __grid_constant__ CUtensorMap tensor_map_a,
    const __grid_constant__ CUtensorMap tensor_map_b,
    const __grid_constant__ CUtensorMap tensor_map_scales_b,
    const __grid_constant__ CUtensorMap tensor_map_d,
    uint32_t shape_m_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr uint32_t BLOCK_K = 128;
  constexpr uint32_t K_BLOCKS = SHAPE_K / BLOCK_K;
  constexpr uint32_t kNumTMAThreads = 128;
  constexpr uint32_t kNumMathThreads = (BLOCK_M == 64 ? 128 : 256);

  using WGMMA = typename FP8MMASelector<BLOCK_N>::type;
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  constexpr uint32_t kGroups = WGMMA::kNumAccum / 4u;

  constexpr uint32_t SMEM_D_SIZE = BLOCK_N * BLOCK_M * sizeof(__nv_bfloat16);
  constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(__nv_fp8_e4m3);
  constexpr uint32_t SMEM_B_SIZE_PER_PASS = BLOCK_N * BLOCK_K * sizeof(__nv_fp8_e4m3);
  constexpr uint32_t SMEM_B_SIZE_PER_STAGE = NUM_M_PASSES * SMEM_B_SIZE_PER_PASS;
  constexpr uint32_t SMEM_SB_SIZE_PER_PASS = ((BLOCK_N * sizeof(float) + 127u) / 128u) * 128u;
  constexpr uint32_t SMEM_SB_SIZE_PER_STAGE = NUM_M_PASSES * SMEM_SB_SIZE_PER_PASS;
  constexpr uint32_t SMEM_SB_TX_BYTES = BLOCK_N * sizeof(float);
  constexpr uint32_t SMEM_SCALES_A_SIZE =
      (((K_BLOCKS * sizeof(float)) + sizeof(Barrier) - 1u) / sizeof(Barrier)) * sizeof(Barrier);

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();

  if (threadIdx.x == kNumMathThreads) {
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_a));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_b));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_scales_b));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto smem_d = reinterpret_cast<__nv_bfloat16*>(smem_buffer);
  uint8_t* pipe_base = smem_buffer + SMEM_D_SIZE;
  constexpr uint32_t SMEM_PIPE_A_BYTES = kNumStages * SMEM_A_SIZE_PER_STAGE;
  constexpr uint32_t SMEM_PIPE_B_BYTES = kNumStages * SMEM_B_SIZE_PER_STAGE;
  constexpr uint32_t SMEM_PIPE_SB_BYTES = kNumStages * SMEM_SB_SIZE_PER_STAGE;
  float* smem_scales_a = reinterpret_cast<float*>(
      pipe_base + SMEM_PIPE_A_BYTES + SMEM_PIPE_B_BYTES + SMEM_PIPE_SB_BYTES);
  Barrier* barrier_base =
      reinterpret_cast<Barrier*>(reinterpret_cast<uint8_t*>(smem_scales_a) + SMEM_SCALES_A_SIZE);

  if (threadIdx.x == kNumMathThreads) {
    #pragma unroll
    for (int i = 0; i < kNumStages; ++i) {
      barrier_base[i].init(1);
      barrier_base[kNumStages + i].init(kNumMathThreads / 32);
    }
    cutlass::arch::fence_view_async_shared();
  }
  __syncthreads();

  constexpr uint32_t kSliceKBlocks = (SPLIT_K == 1) ? K_BLOCKS : (K_BLOCKS / SPLIT_K);
  constexpr uint32_t kNumIters = (kSliceKBlocks + kNumStages - 1u) / kNumStages;
  constexpr uint32_t kRemStages = kSliceKBlocks % kNumStages;
  constexpr uint32_t kLastStages = (kRemStages == 0u) ? kNumStages : kRemStages;
  const uint32_t n_blk = blockIdx.x;
  const uint32_t split_id = (SPLIT_K > 1) ? blockIdx.y : 0u;
  const uint32_t k_begin = (SPLIT_K > 1) ? (split_id * kSliceKBlocks) : 0u;

  if (threadIdx.x >= kNumMathThreads) {
    if constexpr (MAX_CTAS_PER_SM == 1) cutlass::arch::warpgroup_reg_dealloc<40>();
    if (threadIdx.x == kNumMathThreads) {
      uint32_t iter_base = 0;
      const uint32_t m_global = n_blk * BLOCK_M;
      auto load_stage = [&](uint32_t s, uint32_t phase, uint32_t kb) {
        barrier_base[kNumStages + s].wait(phase);
        Barrier& fb = barrier_base[s];
        int k_idx = static_cast<int>(kb * BLOCK_K);
        __nv_fp8_e4m3* a_ptr = reinterpret_cast<__nv_fp8_e4m3*>(pipe_base + s * SMEM_A_SIZE_PER_STAGE);
        __nv_fp8_e4m3* b_base = reinterpret_cast<__nv_fp8_e4m3*>(
            pipe_base + SMEM_PIPE_A_BYTES + s * SMEM_B_SIZE_PER_STAGE);
        uint8_t* sb_base = pipe_base + SMEM_PIPE_A_BYTES + SMEM_PIPE_B_BYTES + s * SMEM_SB_SIZE_PER_STAGE;
        tma_copy(&tensor_map_a, reinterpret_cast<uint64_t*>(&fb), a_ptr, k_idx, m_global);
        #pragma unroll
        for (uint32_t p = 0; p < NUM_M_PASSES; ++p) {
          tma_copy<1>(&tensor_map_b, reinterpret_cast<uint64_t*>(&fb),
                      b_base + p * SMEM_B_SIZE_PER_PASS, k_idx, static_cast<int>(p * BLOCK_N));
          tma_copy<1>(&tensor_map_scales_b, reinterpret_cast<uint64_t*>(&fb),
                      reinterpret_cast<float*>(sb_base + p * SMEM_SB_SIZE_PER_PASS),
                      static_cast<int>(p * BLOCK_N), static_cast<int>(kb));
        }
        fb.arrive_and_expect_tx(
            SMEM_A_SIZE_PER_STAGE + NUM_M_PASSES * (SMEM_B_SIZE_PER_PASS + SMEM_SB_TX_BYTES));
      };
      for (uint32_t k_iter = 0; k_iter < kNumIters; ++k_iter, ++iter_base) {
        const uint32_t phase = (iter_base + 1u) & 1u;
        if (kRemStages == 0u || k_iter < kNumIters - 1u) {
          #pragma unroll
          for (uint32_t s = 0; s < kNumStages; ++s) {
            load_stage(s, phase, k_begin + k_iter * kNumStages + s);
          }
        } else {
          #pragma unroll
          for (uint32_t s = 0; s < kLastStages; ++s) {
            load_stage(s, phase, k_begin + k_iter * kNumStages + s);
          }
          #pragma unroll
          for (uint32_t s = kLastStages; s < kNumStages; ++s) {
            barrier_base[kNumStages + s].wait(phase);
            barrier_base[s].arrive();
          }
        }
      }
    }
  } else {
    if constexpr (MAX_CTAS_PER_SM == 1) cutlass::arch::warpgroup_reg_alloc<232>();
    const uint32_t math_wg_idx = (BLOCK_M == 64) ? 0u : __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
    const uint32_t scale_offset = (lane_idx % 4) * 2;
    uint32_t iter_base = 0;

    if (threadIdx.x >= 32) {
      const uint32_t scale_a_row = (BLOCK_M == 64) ? (n_blk >> 1) : n_blk;
      const float* local_scales_a = scales_a + scale_a_row * K_BLOCKS;
      #pragma unroll
      for (uint32_t i = threadIdx.x - 32; i < kSliceKBlocks; i += (kNumMathThreads - 32)) {
        st_shared(smem_scales_a + i, __ldg(local_scales_a + k_begin + i));
      }
    }
    cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();

    float accum[WGMMA::kNumAccum];
    float final_accum[NUM_M_PASSES][WGMMA::kNumAccum];
    #pragma unroll
    for (uint32_t p = 0; p < NUM_M_PASSES; ++p) {
      #pragma unroll
      for (uint32_t j = 0; j < WGMMA::kNumAccum; ++j) final_accum[p][j] = 0.0f;
    }

    auto run_stage = [&](uint32_t s, uint32_t phase, uint32_t local_k_idx) {
      float scale_a_0 = ld_shared(smem_scales_a + local_k_idx);
      barrier_base[s].wait(phase);
      const __nv_fp8_e4m3* a_ptr =
          reinterpret_cast<const __nv_fp8_e4m3*>(pipe_base + s * SMEM_A_SIZE_PER_STAGE);
      const __nv_fp8_e4m3* b_base = reinterpret_cast<const __nv_fp8_e4m3*>(
          pipe_base + SMEM_PIPE_A_BYTES + s * SMEM_B_SIZE_PER_STAGE);
      const uint8_t* sb_base =
          pipe_base + SMEM_PIPE_A_BYTES + SMEM_PIPE_B_BYTES + s * SMEM_SB_SIZE_PER_STAGE;
      #pragma unroll
      for (uint32_t p = 0; p < NUM_M_PASSES; ++p) {
        const float* sb_ptr = reinterpret_cast<const float*>(sb_base + p * SMEM_SB_SIZE_PER_PASS);
        float scale_0_0[kGroups], scale_0_1[kGroups];
        #pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          float2 sb = ld_shared(reinterpret_cast<const float2*>(sb_ptr + j * 8 + scale_offset));
          scale_0_0[j] = scale_a_0 * sb.x;
          scale_0_1[j] = scale_a_0 * sb.y;
        }
        #pragma unroll
        for (int j = 0; j < WGMMA::kNumAccum; ++j) warpgroup_fence_operand(accum[j]);
        warpgroup_arrive();
        const __nv_fp8_e4m3* b_ptr = b_base + p * SMEM_B_SIZE_PER_PASS;
        #pragma unroll
        for (int k = 0; k < BLOCK_K / WGMMA::K; ++k) {
          auto desc_a = make_smem_desc(a_ptr + math_wg_idx * WGMMA::M * BLOCK_K + k * WGMMA::K, 1);
          auto desc_b = make_smem_desc(b_ptr + k * WGMMA::K, 1);
          WGMMA::wgmma(desc_a, desc_b, accum, k);
        }
        warpgroup_commit_batch();
        #pragma unroll
        for (int j = 0; j < WGMMA::kNumAccum; ++j) warpgroup_fence_operand(accum[j]);
        warpgroup_wait<0>();
        #pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          final_accum[p][j * 4 + 0] += scale_0_0[j] * accum[j * 4 + 0];
          final_accum[p][j * 4 + 1] += scale_0_1[j] * accum[j * 4 + 1];
          final_accum[p][j * 4 + 2] += scale_0_0[j] * accum[j * 4 + 2];
          final_accum[p][j * 4 + 3] += scale_0_1[j] * accum[j * 4 + 3];
        }
      }
      if (lane_idx == 0) barrier_base[kNumStages + s].arrive();
    };

    for (uint32_t k_iter = 0; k_iter < kNumIters; ++k_iter, ++iter_base) {
      const uint32_t phase = iter_base & 1u;
      if (kRemStages == 0u || k_iter < kNumIters - 1u) {
        #pragma unroll
        for (uint32_t s = 0; s < kNumStages; ++s) run_stage(s, phase, k_iter * kNumStages + s);
      } else {
        #pragma unroll
        for (uint32_t s = 0; s < kLastStages; ++s) run_stage(s, phase, k_iter * kNumStages + s);
        #pragma unroll
        for (uint32_t s = kLastStages; s < kNumStages; ++s) {
          barrier_base[s].wait(phase);
          if (lane_idx == 0) barrier_base[kNumStages + s].arrive();
        }
      }
    }

    float b0 = 0.0f, b1 = 0.0f;
    if constexpr (SPLIT_K == 1) {
      if (bias_ptr != nullptr) {
        uint32_t n_row0 = n_blk * BLOCK_M + warp_idx * 16u + (lane_idx >> 2);
        b0 = __bfloat162float(__ldg(bias_ptr + n_row0));
        b1 = __bfloat162float(__ldg(bias_ptr + n_row0 + 8u));
      }
    }
    int tid = (lane_idx < 8) ? lane_idx * BLOCK_M
            : (lane_idx < 16 ? (lane_idx - 8) * BLOCK_M + 8
            : (lane_idx < 24 ? (lane_idx - 8) * BLOCK_M : (lane_idx - 16) * BLOCK_M + 8));

    #pragma unroll
    for (uint32_t p = 0; p < NUM_M_PASSES; ++p) {
      if constexpr (SPLIT_K == 1) {
        if (bias_ptr != nullptr) {
          #pragma unroll
          for (int i = 0; i < kGroups; ++i) {
            final_accum[p][i * 4 + 0] += b0;
            final_accum[p][i * 4 + 1] += b0;
            final_accum[p][i * 4 + 2] += b1;
            final_accum[p][i * 4 + 3] += b1;
          }
        }
      }
      #pragma unroll
      for (int i = 0; i < WGMMA::kNumAccum / 8; ++i) {
        SM90_U32x4_STSM_T<nv_bfloat162>::copy(
            __float22bfloat162_rn({final_accum[p][i * 8 + 0], final_accum[p][i * 8 + 1]}),
            __float22bfloat162_rn({final_accum[p][i * 8 + 2], final_accum[p][i * 8 + 3]}),
            __float22bfloat162_rn({final_accum[p][i * 8 + 4], final_accum[p][i * 8 + 5]}),
            __float22bfloat162_rn({final_accum[p][i * 8 + 6], final_accum[p][i * 8 + 7]}),
            smem_d + warp_idx * 16 + i * 16 * BLOCK_M + tid);
      }
      if constexpr (WGMMA::kNumAccum % 8 != 0) {
        SM90_U32x2_STSM_T<nv_bfloat162>::copy(
            __float22bfloat162_rn({final_accum[p][WGMMA::kNumAccum / 8 * 8 + 0],
                                   final_accum[p][WGMMA::kNumAccum / 8 * 8 + 1]}),
            __float22bfloat162_rn({final_accum[p][WGMMA::kNumAccum / 8 * 8 + 2],
                                   final_accum[p][WGMMA::kNumAccum / 8 * 8 + 3]}),
            smem_d + warp_idx * 16 + WGMMA::kNumAccum / 8 * 16 * BLOCK_M + tid);
      }
      cute::tma_store_fence();
      cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();
      if (threadIdx.x == 0) {
        cute::SM90_TMA_STORE_2D::copy(
            &tensor_map_d, smem_d, n_blk * BLOCK_M, split_id * shape_m_stride + p * BLOCK_N);
        cute::tma_store_arrive();
        cute::tma_store_wait<0>();
      }
      if constexpr (NUM_M_PASSES > 1) cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();
    }
  }
#endif
}

// Persistent self-resetting Stream-K TMA+WGMMA SwapAB kernel (0 local-memory spill).
template <uint32_t SHAPE_M, uint32_t SHAPE_K,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t NUM_M_PASSES,
          uint32_t kNumStages, int MAX_CTAS_PER_SM>
__global__ void __launch_bounds__((BLOCK_M == 64 ? 128 : 256) + 128, MAX_CTAS_PER_SM)
streamk_swapab_opt_kernel(
    float4* __restrict__ partial_buf,
    uint32_t* __restrict__ sem_buf,
    const float* __restrict__ scales_a,
    const __nv_bfloat16* __restrict__ bias_ptr,
    const __grid_constant__ CUtensorMap tensor_map_a,
    const __grid_constant__ CUtensorMap tensor_map_b,
    const __grid_constant__ CUtensorMap tensor_map_scales_b,
    const __grid_constant__ CUtensorMap tensor_map_d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr uint32_t BLOCK_K = 128;
  constexpr uint32_t K_BLOCKS = SHAPE_K / BLOCK_K;
  constexpr uint32_t kNumMBlocks = SHAPE_M / BLOCK_M;
  constexpr uint32_t TOTAL_WORK = kNumMBlocks * K_BLOCKS;
  constexpr uint32_t kNumTMAThreads = 128;
  constexpr uint32_t kNumMathThreads = (BLOCK_M == 64 ? 128 : 256);
  constexpr uint32_t kNumWGs = kNumMathThreads / 128u;

  using WGMMA = typename FP8MMASelector<BLOCK_N>::type;
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  constexpr uint32_t kGroups = WGMMA::kNumAccum / 4u;

  constexpr uint32_t SMEM_D_SIZE = BLOCK_N * BLOCK_M * sizeof(__nv_bfloat16);
  constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(__nv_fp8_e4m3);
  constexpr uint32_t SMEM_B_SIZE_PER_PASS = BLOCK_N * BLOCK_K * sizeof(__nv_fp8_e4m3);
  constexpr uint32_t SMEM_B_SIZE_PER_STAGE = NUM_M_PASSES * SMEM_B_SIZE_PER_PASS;
  constexpr uint32_t SMEM_SB_SIZE_PER_PASS = ((BLOCK_N * sizeof(float) + 127u) / 128u) * 128u;
  constexpr uint32_t SMEM_SB_SIZE_PER_STAGE = NUM_M_PASSES * SMEM_SB_SIZE_PER_PASS;
  constexpr uint32_t SMEM_SB_TX_BYTES = BLOCK_N * sizeof(float);
  constexpr uint32_t SMEM_PIPE_A_BYTES = kNumStages * SMEM_A_SIZE_PER_STAGE;
  constexpr uint32_t SMEM_PIPE_B_BYTES = kNumStages * SMEM_B_SIZE_PER_STAGE;
  constexpr uint32_t SMEM_PIPE_SB_BYTES = kNumStages * SMEM_SB_SIZE_PER_STAGE;
  constexpr uint32_t SMEM_SCALES_A_SIZE =
      (((K_BLOCKS * sizeof(float)) + sizeof(Barrier) - 1u) / sizeof(Barrier)) * sizeof(Barrier);

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();

  if (threadIdx.x == kNumMathThreads) {
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_a));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_b));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_scales_b));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto smem_d = reinterpret_cast<__nv_bfloat16*>(smem_buffer);
  uint8_t* pipe_base = smem_buffer + SMEM_D_SIZE;
  float* smem_scales_a = reinterpret_cast<float*>(
      pipe_base + SMEM_PIPE_A_BYTES + SMEM_PIPE_B_BYTES + SMEM_PIPE_SB_BYTES);
  Barrier* barrier_base =
      reinterpret_cast<Barrier*>(reinterpret_cast<uint8_t*>(smem_scales_a) + SMEM_SCALES_A_SIZE);
  __shared__ uint32_t s_is_last;

  if (threadIdx.x == kNumMathThreads) {
    #pragma unroll
    for (int i = 0; i < kNumStages; ++i) {
      barrier_base[i].init(1);
      barrier_base[kNumStages + i].init(kNumMathThreads / 32);
    }
    cutlass::arch::fence_view_async_shared();
  }
  __syncthreads();

  const uint32_t cta_id = blockIdx.x;
  const uint32_t num_ctas = gridDim.x;
  const uint32_t start_w = (cta_id * TOTAL_WORK) / num_ctas;
  const uint32_t end_w = ((cta_id + 1u) * TOTAL_WORK) / num_ctas;
  if (start_w >= end_w) return;
  const uint32_t n_start = start_w / K_BLOCKS;
  const uint32_t n_last = (end_w - 1u) / K_BLOCKS;

  if (threadIdx.x >= kNumMathThreads) {
    if constexpr (MAX_CTAS_PER_SM == 1) cutlass::arch::warpgroup_reg_dealloc<40>();
    if (threadIdx.x == kNumMathThreads) {
      uint32_t s = 0, phase = 1;
      for (uint32_t n_blk = n_start; n_blk <= n_last; ++n_blk) {
        const uint32_t tile_w0 = n_blk * K_BLOCKS;
        const uint32_t k_begin = (start_w > tile_w0 ? start_w : tile_w0) - tile_w0;
        const uint32_t k_end = ((end_w < tile_w0 + K_BLOCKS) ? end_w : (tile_w0 + K_BLOCKS)) - tile_w0;
        const uint32_t m_global = n_blk * BLOCK_M;
        for (uint32_t kb = k_begin; kb < k_end; ++kb) {
          barrier_base[kNumStages + s].wait(phase);
          Barrier& fb = barrier_base[s];
          int k_idx = static_cast<int>(kb * BLOCK_K);
          __nv_fp8_e4m3* a_ptr = reinterpret_cast<__nv_fp8_e4m3*>(pipe_base + s * SMEM_A_SIZE_PER_STAGE);
          __nv_fp8_e4m3* b_base = reinterpret_cast<__nv_fp8_e4m3*>(
              pipe_base + SMEM_PIPE_A_BYTES + s * SMEM_B_SIZE_PER_STAGE);
          uint8_t* sb_base = pipe_base + SMEM_PIPE_A_BYTES + SMEM_PIPE_B_BYTES + s * SMEM_SB_SIZE_PER_STAGE;
          tma_copy(&tensor_map_a, reinterpret_cast<uint64_t*>(&fb), a_ptr, k_idx, m_global);
          #pragma unroll
          for (uint32_t p = 0; p < NUM_M_PASSES; ++p) {
            tma_copy<1>(&tensor_map_b, reinterpret_cast<uint64_t*>(&fb),
                        b_base + p * SMEM_B_SIZE_PER_PASS, k_idx, static_cast<int>(p * BLOCK_N));
            tma_copy<1>(&tensor_map_scales_b, reinterpret_cast<uint64_t*>(&fb),
                        reinterpret_cast<float*>(sb_base + p * SMEM_SB_SIZE_PER_PASS),
                        static_cast<int>(p * BLOCK_N), static_cast<int>(kb));
          }
          fb.arrive_and_expect_tx(
              SMEM_A_SIZE_PER_STAGE + NUM_M_PASSES * (SMEM_B_SIZE_PER_PASS + SMEM_SB_TX_BYTES));
          if (++s == kNumStages) { s = 0; phase ^= 1u; }
        }
      }
    }
  } else {
    if constexpr (MAX_CTAS_PER_SM == 1) cutlass::arch::warpgroup_reg_alloc<232>();
    const uint32_t math_wg_idx = (BLOCK_M == 64) ? 0u : __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
    const uint32_t scale_offset = (lane_idx % 4) * 2;
    const uint32_t wg_tid = threadIdx.x & 127u;
    uint32_t s = 0, phase = 0;

    for (uint32_t n_blk = n_start; n_blk <= n_last; ++n_blk) {
      const uint32_t tile_w0 = n_blk * K_BLOCKS;
      const uint32_t k_begin = (start_w > tile_w0 ? start_w : tile_w0) - tile_w0;
      const uint32_t k_end = ((end_w < tile_w0 + K_BLOCKS) ? end_w : (tile_w0 + K_BLOCKS)) - tile_w0;
      const uint32_t k_cnt = k_end - k_begin;

      if (threadIdx.x >= 32) {
        const uint32_t scale_a_row = (BLOCK_M == 64) ? (n_blk >> 1) : n_blk;
        const float* local_scales_a = scales_a + scale_a_row * K_BLOCKS;
        for (uint32_t i = threadIdx.x - 32; i < k_cnt; i += (kNumMathThreads - 32)) {
          st_shared(smem_scales_a + i, __ldg(local_scales_a + k_begin + i));
        }
      }
      cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();

      float accum[WGMMA::kNumAccum];
      float final_accum[NUM_M_PASSES][WGMMA::kNumAccum];
      #pragma unroll
      for (uint32_t p = 0; p < NUM_M_PASSES; ++p) {
        #pragma unroll
        for (uint32_t j = 0; j < WGMMA::kNumAccum; ++j) final_accum[p][j] = 0.0f;
      }

      for (uint32_t i = 0; i < k_cnt; ++i) {
        float scale_a_0 = ld_shared(smem_scales_a + i);
        barrier_base[s].wait(phase);
        const __nv_fp8_e4m3* a_ptr =
            reinterpret_cast<const __nv_fp8_e4m3*>(pipe_base + s * SMEM_A_SIZE_PER_STAGE);
        const __nv_fp8_e4m3* b_base = reinterpret_cast<const __nv_fp8_e4m3*>(
            pipe_base + SMEM_PIPE_A_BYTES + s * SMEM_B_SIZE_PER_STAGE);
        const uint8_t* sb_base =
            pipe_base + SMEM_PIPE_A_BYTES + SMEM_PIPE_B_BYTES + s * SMEM_SB_SIZE_PER_STAGE;

        #pragma unroll
        for (uint32_t p = 0; p < NUM_M_PASSES; ++p) {
          const float* sb_ptr = reinterpret_cast<const float*>(sb_base + p * SMEM_SB_SIZE_PER_PASS);
          float scale_0_0[kGroups], scale_0_1[kGroups];
          #pragma unroll
          for (int j = 0; j < kGroups; ++j) {
            float2 sb = ld_shared(reinterpret_cast<const float2*>(sb_ptr + j * 8 + scale_offset));
            scale_0_0[j] = scale_a_0 * sb.x;
            scale_0_1[j] = scale_a_0 * sb.y;
          }
          #pragma unroll
          for (int j = 0; j < WGMMA::kNumAccum; ++j) warpgroup_fence_operand(accum[j]);
          warpgroup_arrive();
          const __nv_fp8_e4m3* b_ptr = b_base + p * SMEM_B_SIZE_PER_PASS;
          #pragma unroll
          for (int k = 0; k < BLOCK_K / WGMMA::K; ++k) {
            auto desc_a = make_smem_desc(a_ptr + math_wg_idx * WGMMA::M * BLOCK_K + k * WGMMA::K, 1);
            auto desc_b = make_smem_desc(b_ptr + k * WGMMA::K, 1);
            WGMMA::wgmma(desc_a, desc_b, accum, k);
          }
          warpgroup_commit_batch();
          #pragma unroll
          for (int j = 0; j < WGMMA::kNumAccum; ++j) warpgroup_fence_operand(accum[j]);
          warpgroup_wait<0>();
          #pragma unroll
          for (int j = 0; j < kGroups; ++j) {
            final_accum[p][j * 4 + 0] += scale_0_0[j] * accum[j * 4 + 0];
            final_accum[p][j * 4 + 1] += scale_0_1[j] * accum[j * 4 + 1];
            final_accum[p][j * 4 + 2] += scale_0_0[j] * accum[j * 4 + 2];
            final_accum[p][j * 4 + 3] += scale_0_1[j] * accum[j * 4 + 3];
          }
        }
        if (lane_idx == 0) barrier_base[kNumStages + s].arrive();
        if (++s == kNumStages) { s = 0; phase ^= 1u; }
      }

      const uint32_t c_first = ((n_blk * K_BLOCKS + 1u) * num_ctas - 1u) / TOTAL_WORK;
      const uint32_t c_last = (((n_blk + 1u) * K_BLOCKS) * num_ctas - 1u) / TOTAL_WORK;
      const uint32_t num_splits = c_last - c_first + 1u;

      bool do_epilogue = true;
      if (num_splits > 1u) {
        const uint32_t my_slot = 2u * cta_id + (n_blk > n_start ? 1u : 0u);
        #pragma unroll
        for (uint32_t p = 0; p < NUM_M_PASSES; ++p) {
          const uint32_t slot_base = (((my_slot * NUM_M_PASSES + p) * kNumWGs + math_wg_idx) * kGroups);
          #pragma unroll
          for (uint32_t g = 0; g < kGroups; ++g) {
            partial_buf[(slot_base + g) * 128u + wg_tid] = float4{
                final_accum[p][g * 4 + 0],
                final_accum[p][g * 4 + 1],
                final_accum[p][g * 4 + 2],
                final_accum[p][g * 4 + 3],
            };
          }
        }
        __threadfence();
        cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();
        if (threadIdx.x == 0) {
          uint32_t prev = atom_acq_rel_gpu_add(sem_buf + n_blk);
          if (prev == num_splits - 1u) {
            asm volatile("st.global.u32 [%0], 0;" :: "l"(sem_buf + n_blk) : "memory");
            s_is_last = 1u;
          } else {
            s_is_last = 0u;
          }
        }
        cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();
        if (s_is_last == 0u) {
          do_epilogue = false;
        } else {
          for (uint32_t oc = c_first; oc <= c_last; ++oc) {
            if (oc == cta_id) continue;
            uint32_t oc_n_start = ((oc * TOTAL_WORK) / num_ctas) / K_BLOCKS;
            uint32_t oc_slot = 2u * oc + (n_blk > oc_n_start ? 1u : 0u);
            #pragma unroll
            for (uint32_t p = 0; p < NUM_M_PASSES; ++p) {
              uint32_t oc_base = (((oc_slot * NUM_M_PASSES + p) * kNumWGs + math_wg_idx) * kGroups);
              #pragma unroll
              for (uint32_t g = 0; g < kGroups; ++g) {
                float4 ov = ld_global_cg_f4(&partial_buf[(oc_base + g) * 128u + wg_tid]);
                final_accum[p][g * 4 + 0] += ov.x;
                final_accum[p][g * 4 + 1] += ov.y;
                final_accum[p][g * 4 + 2] += ov.z;
                final_accum[p][g * 4 + 3] += ov.w;
              }
            }
          }
        }
      }

      if (do_epilogue) {
        float b0 = 0.0f, b1 = 0.0f;
        if (bias_ptr != nullptr) {
          uint32_t n_row0 = n_blk * BLOCK_M + warp_idx * 16u + (lane_idx >> 2);
          b0 = __bfloat162float(__ldg(bias_ptr + n_row0));
          b1 = __bfloat162float(__ldg(bias_ptr + n_row0 + 8u));
        }
        int tid = (lane_idx < 8) ? lane_idx * BLOCK_M
                : (lane_idx < 16 ? (lane_idx - 8) * BLOCK_M + 8
                : (lane_idx < 24 ? (lane_idx - 8) * BLOCK_M : (lane_idx - 16) * BLOCK_M + 8));

        #pragma unroll
        for (uint32_t p = 0; p < NUM_M_PASSES; ++p) {
          if (bias_ptr != nullptr) {
            #pragma unroll
            for (int i = 0; i < kGroups; ++i) {
              final_accum[p][i * 4 + 0] += b0;
              final_accum[p][i * 4 + 1] += b0;
              final_accum[p][i * 4 + 2] += b1;
              final_accum[p][i * 4 + 3] += b1;
            }
          }
          #pragma unroll
          for (int i = 0; i < WGMMA::kNumAccum / 8; ++i) {
            SM90_U32x4_STSM_T<nv_bfloat162>::copy(
                __float22bfloat162_rn({final_accum[p][i * 8 + 0], final_accum[p][i * 8 + 1]}),
                __float22bfloat162_rn({final_accum[p][i * 8 + 2], final_accum[p][i * 8 + 3]}),
                __float22bfloat162_rn({final_accum[p][i * 8 + 4], final_accum[p][i * 8 + 5]}),
                __float22bfloat162_rn({final_accum[p][i * 8 + 6], final_accum[p][i * 8 + 7]}),
                smem_d + warp_idx * 16 + i * 16 * BLOCK_M + tid);
          }
          if constexpr (WGMMA::kNumAccum % 8 != 0) {
            SM90_U32x2_STSM_T<nv_bfloat162>::copy(
                __float22bfloat162_rn({final_accum[p][WGMMA::kNumAccum / 8 * 8 + 0],
                                       final_accum[p][WGMMA::kNumAccum / 8 * 8 + 1]}),
                __float22bfloat162_rn({final_accum[p][WGMMA::kNumAccum / 8 * 8 + 2],
                                       final_accum[p][WGMMA::kNumAccum / 8 * 8 + 3]}),
                smem_d + warp_idx * 16 + WGMMA::kNumAccum / 8 * 16 * BLOCK_M + tid);
          }
          cute::tma_store_fence();
          cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();
          if (threadIdx.x == 0) {
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d, n_blk * BLOCK_M, p * BLOCK_N);
            cute::tma_store_arrive();
            cute::tma_store_wait<0>();
          }
          cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();
        }
      }
    }
  }
#endif
}

template <uint32_t SPLIT_K>
__global__ void __launch_bounds__(256)
splitk_reduce_bf16_k(
    const __nv_bfloat16* __restrict__ partial,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ bias_ptr,
    uint32_t shape_m,
    uint32_t shape_n,
    uint32_t m_stride) {
  uint32_t row = blockIdx.y;
  uint32_t col = (blockIdx.x * 256u + threadIdx.x) * 8u;
  if (row >= shape_m || col + 7u >= shape_n) return;
  uint64_t plane = static_cast<uint64_t>(m_stride) * shape_n;
  uint64_t in_off = static_cast<uint64_t>(row) * shape_n + col;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (uint32_t s = 0; s < SPLIT_K; ++s) {
    uint4 v = *reinterpret_cast<const uint4*>(partial + s * plane + in_off);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(b2[i]);
      acc[i * 2 + 0] += f.x;
      acc[i * 2 + 1] += f.y;
    }
  }
  if (bias_ptr != nullptr) {
    uint4 bv = *reinterpret_cast<const uint4*>(bias_ptr + col);
    const __nv_bfloat162* bb2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(bb2[i]);
      acc[i * 2 + 0] += f.x;
      acc[i * 2 + 1] += f.y;
    }
  }
  uint4 out_v;
  __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
  #pragma unroll
  for (int i = 0; i < 4; ++i) ob2[i] = __float22bfloat162_rn({acc[i * 2 + 0], acc[i * 2 + 1]});
  *reinterpret_cast<uint4*>(out + static_cast<uint64_t>(row) * shape_n + col) = out_v;
}

template <int M_VAL, int K_VAL, int ROWS_PER_WARP, int NUM_WARPS, int OCC>
__global__ void __launch_bounds__(NUM_WARPS * 32, OCC)
gemv_u4_occ_kernel(
    const uint8_t* __restrict__ weight,
    const float* __restrict__ weight_scales,
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scales,
    __nv_bfloat16* __restrict__ out_bf16,
    const __nv_bfloat16* __restrict__ bias_ptr,
    int shape_n,
    int xs_stride0,
    int xs_stride1) {
  constexpr int K_BLOCKS = K_VAL / 128;
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int row_base = (blockIdx.x * NUM_WARPS + warp_id) * ROWS_PER_WARP;
  if (row_base >= shape_n) return;
  const int sub_k = lane >> 3;
  const int lane_k = lane & 7;
  const uint32_t scale_h2_const = 0x24002400u;

  float acc[ROWS_PER_WARP][M_VAL];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[r][m] = 0.0f;
  }
  const float* ws_row = weight_scales + (row_base >> 7) * K_BLOCKS;
  for (int kb = sub_k; kb < K_BLOCKS; kb += 4) {
    const float ws = __ldg(ws_row + kb);
    const int k_byte_off = kb * 128 + lane_k * 16;
    uint32_t x_h2[M_VAL][8];
    float xs_vec[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      uint4 x_raw = ld_global_nc_u4(reinterpret_cast<const uint4*>(x_fp8 + m * K_VAL + k_byte_off));
      xs_vec[m] = ws * __ldg(x_scales + m * xs_stride0 + kb * xs_stride1);
      x_h2[m][0] = h2_mul_u32(cvt_e4m3x2_to_f16x2(x_raw.x), scale_h2_const);
      x_h2[m][1] = h2_mul_u32(cvt_e4m3x2_to_f16x2(x_raw.x >> 16), scale_h2_const);
      x_h2[m][2] = h2_mul_u32(cvt_e4m3x2_to_f16x2(x_raw.y), scale_h2_const);
      x_h2[m][3] = h2_mul_u32(cvt_e4m3x2_to_f16x2(x_raw.y >> 16), scale_h2_const);
      x_h2[m][4] = h2_mul_u32(cvt_e4m3x2_to_f16x2(x_raw.z), scale_h2_const);
      x_h2[m][5] = h2_mul_u32(cvt_e4m3x2_to_f16x2(x_raw.z >> 16), scale_h2_const);
      x_h2[m][6] = h2_mul_u32(cvt_e4m3x2_to_f16x2(x_raw.w), scale_h2_const);
      x_h2[m][7] = h2_mul_u32(cvt_e4m3x2_to_f16x2(x_raw.w >> 16), scale_h2_const);
    }
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      uint4 w_raw = ld_global_cs_u4(
          reinterpret_cast<const uint4*>(weight + (row_base + r) * size_t(K_VAL) + k_byte_off));
      uint32_t w_h2[8];
      w_h2[0] = cvt_e4m3x2_to_f16x2(w_raw.x);
      w_h2[1] = cvt_e4m3x2_to_f16x2(w_raw.x >> 16);
      w_h2[2] = cvt_e4m3x2_to_f16x2(w_raw.y);
      w_h2[3] = cvt_e4m3x2_to_f16x2(w_raw.y >> 16);
      w_h2[4] = cvt_e4m3x2_to_f16x2(w_raw.z);
      w_h2[5] = cvt_e4m3x2_to_f16x2(w_raw.z >> 16);
      w_h2[6] = cvt_e4m3x2_to_f16x2(w_raw.w);
      w_h2[7] = cvt_e4m3x2_to_f16x2(w_raw.w >> 16);
      #pragma unroll
      for (int m = 0; m < M_VAL; ++m) {
        uint32_t a0 = h2_mul_u32(w_h2[0], x_h2[m][0]);
        uint32_t a1 = h2_mul_u32(w_h2[1], x_h2[m][1]);
        uint32_t a2 = h2_mul_u32(w_h2[2], x_h2[m][2]);
        uint32_t a3 = h2_mul_u32(w_h2[3], x_h2[m][3]);
        a0 = h2_fma_u32(w_h2[4], x_h2[m][4], a0);
        a1 = h2_fma_u32(w_h2[5], x_h2[m][5], a1);
        a2 = h2_fma_u32(w_h2[6], x_h2[m][6], a2);
        a3 = h2_fma_u32(w_h2[7], x_h2[m][7], a3);
        __half2 s01 = __hadd2(
            *reinterpret_cast<const __half2*>(&a0), *reinterpret_cast<const __half2*>(&a1));
        __half2 s23 = __hadd2(
            *reinterpret_cast<const __half2*>(&a2), *reinterpret_cast<const __half2*>(&a3));
        float2 f2 = __half22float2(__hadd2(s01, s23));
        acc[r][m] += (f2.x + f2.y) * (64.0f * xs_vec[m]);
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      float v = acc[r][m];
      v += __shfl_down_sync(0xffffffff, v, 16);
      v += __shfl_down_sync(0xffffffff, v, 8);
      v += __shfl_down_sync(0xffffffff, v, 4);
      v += __shfl_down_sync(0xffffffff, v, 2);
      v += __shfl_down_sync(0xffffffff, v, 1);
      acc[r][m] = v;
    }
  }
  if (lane == 0) {
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      float bval = (bias_ptr != nullptr) ? __bfloat162float(__ldg(bias_ptr + row_base + r)) : 0.0f;
      #pragma unroll
      for (int m = 0; m < M_VAL; ++m) {
        out_bf16[m * size_t(shape_n) + row_base + r] = __float2bfloat16_rn(acc[r][m] + bval);
      }
    }
  }
}

template <int K_VAL, int ROWS_PER_WARP, int NUM_WARPS>
__global__ void __launch_bounds__(NUM_WARPS * 32, 4)
gemv_smem_bf16_k(
    const uint8_t* __restrict__ weight,
    const float* __restrict__ weight_scales,
    const __nv_bfloat16* __restrict__ x_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    const __nv_bfloat16* __restrict__ bias_ptr,
    int shape_n) {
  constexpr int K_BLOCKS = K_VAL / 128;
  __shared__ __nv_bfloat16 smem_x[K_VAL];
  for (int i = threadIdx.x * 8; i < K_VAL; i += NUM_WARPS * 32 * 8) {
    *reinterpret_cast<uint4*>(smem_x + i) = *reinterpret_cast<const uint4*>(x_bf16 + i);
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int row_base = (blockIdx.x * NUM_WARPS + warp_id) * ROWS_PER_WARP;
  if (row_base >= shape_n) return;
  const int sub_k = lane >> 3;
  const int lane_k = lane & 7;

  float acc[ROWS_PER_WARP];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;
  const float* ws_row = weight_scales + (row_base >> 7) * K_BLOCKS;
  for (int kb = sub_k; kb < K_BLOCKS; kb += 4) {
    const float ws = __ldg(ws_row + kb);
    const int k_off = kb * 128 + lane_k * 16;
    const uint4 xb0 = *reinterpret_cast<const uint4*>(smem_x + k_off);
    const uint4 xb1 = *reinterpret_cast<const uint4*>(smem_x + k_off + 8);
    const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xb0);
    const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xb1);
    float2 xf[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      xf[i] = __bfloat1622float2(x2_0[i]);
      xf[i + 4] = __bfloat1622float2(x2_1[i]);
    }
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      uint4 w_raw = ld_global_cs_u4(
          reinterpret_cast<const uint4*>(weight + (row_base + r) * size_t(K_VAL) + k_off));
      uint32_t w0 = cvt_e4m3x2_to_f16x2(w_raw.x), w1 = cvt_e4m3x2_to_f16x2(w_raw.x >> 16);
      uint32_t w2 = cvt_e4m3x2_to_f16x2(w_raw.y), w3 = cvt_e4m3x2_to_f16x2(w_raw.y >> 16);
      uint32_t w4 = cvt_e4m3x2_to_f16x2(w_raw.z), w5 = cvt_e4m3x2_to_f16x2(w_raw.z >> 16);
      uint32_t w6 = cvt_e4m3x2_to_f16x2(w_raw.w), w7 = cvt_e4m3x2_to_f16x2(w_raw.w >> 16);
      float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&w0));
      float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&w1));
      float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&w2));
      float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&w3));
      float2 wf4 = __half22float2(*reinterpret_cast<const __half2*>(&w4));
      float2 wf5 = __half22float2(*reinterpret_cast<const __half2*>(&w5));
      float2 wf6 = __half22float2(*reinterpret_cast<const __half2*>(&w6));
      float2 wf7 = __half22float2(*reinterpret_cast<const __half2*>(&w7));
      float dot = 0.0f;
      dot += wf0.x * xf[0].x + wf0.y * xf[0].y;
      dot += wf1.x * xf[1].x + wf1.y * xf[1].y;
      dot += wf2.x * xf[2].x + wf2.y * xf[2].y;
      dot += wf3.x * xf[3].x + wf3.y * xf[3].y;
      dot += wf4.x * xf[4].x + wf4.y * xf[4].y;
      dot += wf5.x * xf[5].x + wf5.y * xf[5].y;
      dot += wf6.x * xf[6].x + wf6.y * xf[6].y;
      dot += wf7.x * xf[7].x + wf7.y * xf[7].y;
      acc[r] += dot * ws;
    }
  }
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    float v = acc[r];
    v += __shfl_down_sync(0xffffffff, v, 16);
    v += __shfl_down_sync(0xffffffff, v, 8);
    v += __shfl_down_sync(0xffffffff, v, 4);
    v += __shfl_down_sync(0xffffffff, v, 2);
    v += __shfl_down_sync(0xffffffff, v, 1);
    acc[r] = v;
  }
  if (lane == 0) {
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      float bval = (bias_ptr != nullptr) ? __bfloat162float(__ldg(bias_ptr + row_base + r)) : 0.0f;
      out_bf16[row_base + r] = __float2bfloat16_rn(acc[r] + bval);
    }
  }
}
"""


def _find_flashinfer_deepgemm_dir() -> Optional[str]:
    try:
        import flashinfer

        candidate = os.path.join(
            os.path.dirname(flashinfer.__file__),
            "data",
            "csrc",
            "nv_internal",
            "tensorrt_llm",
        )
        if os.path.isfile(os.path.join(candidate, "deep_gemm", "mma_utils.cuh")):
            return candidate
    except Exception:
        return None
    return None


def _find_cuda_include_dir() -> Optional[str]:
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
    for inc in cuda_inc_candidates:
        if os.path.isfile(os.path.join(inc, "cuda_bf16.h")):
            return inc
    return None


def _has_cuda_nvrtc_bindings() -> bool:
    try:
        from cuda.bindings import driver as _drv  # noqa: F401
        from cuda.bindings import nvrtc as _nvrtc  # noqa: F401

        return True
    except Exception:
        return False


def _resolve_include_dirs() -> Optional[tuple[str, str]]:
    global _CACHED_INCLUDE_DIRS, _INCLUDE_CHECKED
    if _INCLUDE_CHECKED:
        return _CACHED_INCLUDE_DIRS
    with _AVAILABILITY_LOCK:
        if _INCLUDE_CHECKED:
            return _CACHED_INCLUDE_DIRS
        dg_dir = _find_flashinfer_deepgemm_dir()
        cuda_inc = _find_cuda_include_dir()
        if dg_dir is not None and cuda_inc is not None and _has_cuda_nvrtc_bindings():
            _CACHED_INCLUDE_DIRS = (dg_dir, cuda_inc)
        else:
            _CACHED_INCLUDE_DIRS = None
        _INCLUDE_CHECKED = True
        return _CACHED_INCLUDE_DIRS


def is_sm90_smallm_splitk_available() -> bool:
    """Return True when SM90 hardware, CUDA NVRTC bindings, and headers exist."""
    if not torch.cuda.is_available() or not is_sm90():
        return False
    return _resolve_include_dirs() is not None


def should_prefer_deepgemm_over_flashinfer(
    n: int, k: int, m: int, sm_count: int
) -> bool:
    """Empirical SM90 H20 shapes where DeepGEMM beats FlashInfer at M < threshold."""
    if sm_count != _H20_SM_COUNT:
        return False
    return n == 3584 and k == 5120 and 41 <= m <= 64


def should_use_smallm_flashinfer_out(
    n: int, k: int, m: int, fi_threshold: int, *, is_bf16: bool
) -> bool:
    """Return True when SM90 FlashInfer runner into preallocated out beats DeepGEMM."""
    if m <= 0 or m >= fi_threshold:
        return False
    if n == 5120 and k == 1536 and not is_bf16 and m > 64:
        return False
    return True


_M1_GEMV_U4_PLANS: dict[tuple[int, int], Sm90SmallmPlan] = {
    (8704, 5120): Sm90SmallmPlan(kind="gemv_u4", rows_per_warp=4, num_warps=4, occ=8),
    (5120, 4352): Sm90SmallmPlan(kind="gemv_u4", rows_per_warp=2, num_warps=4, occ=4),
    (4096, 5120): Sm90SmallmPlan(kind="gemv_u4", rows_per_warp=2, num_warps=4, occ=8),
    (5120, 1536): Sm90SmallmPlan(kind="gemv_u4", rows_per_warp=2, num_warps=4, occ=4),
    (3584, 5120): Sm90SmallmPlan(kind="gemv_u4", rows_per_warp=2, num_warps=8, occ=4),
    (5120, 10240): Sm90SmallmPlan(kind="gemv_u4", rows_per_warp=2, num_warps=4, occ=8),
}

_SMALLM_SWAPAB_PLANS: dict[
    tuple[int, int], tuple[tuple[int, int, Sm90SmallmPlan], ...]
] = {
    # Shape (8704, 5120): mlp_up (68 CTAs at BM=128)
    (8704, 5120): (
        (
            2,
            16,
            Sm90SmallmPlan(
                "mc1", bm=128, bn=16, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            17,
            24,
            Sm90SmallmPlan(
                "mc1", bm=128, bn=24, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            25,
            32,
            Sm90SmallmPlan(
                "mc1", bm=128, bn=32, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            33,
            40,
            Sm90SmallmPlan(
                "mc1", bm=128, bn=40, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            41,
            48,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=48, mp=1, stages=6, split_k=1, max_ctas_per_sm=2
            ),
        ),
        (
            49,
            56,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=56, mp=1, stages=6, split_k=1, max_ctas_per_sm=2
            ),
        ),
        (
            65,
            80,
            Sm90SmallmPlan(
                "mc1", bm=128, bn=40, mp=2, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            81,
            96,
            Sm90SmallmPlan(
                "mc1", bm=128, bn=48, mp=2, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            129,
            144,
            Sm90SmallmPlan(
                "mc1", bm=128, bn=48, mp=3, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            145,
            160,
            Sm90SmallmPlan(
                "mc1", bm=128, bn=40, mp=4, stages=5, split_k=1, max_ctas_per_sm=1
            ),
        ),
    ),
    # Shape (5120, 4352): mlp_down (40 N-blocks, KB=34)
    (5120, 4352): (
        (
            25,
            32,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=32, mp=1, stages=6, split_k=1, max_ctas_per_sm=2
            ),
        ),
        (
            33,
            40,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=40, mp=1, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            65,
            80,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=40, mp=2, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            129,
            144,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=48, mp=3, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            145,
            160,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=40, mp=4, stages=5, split_k=1, max_ctas_per_sm=1
            ),
        ),
    ),
    # Shape (4096, 5120): gdn_in (64 CTAs at BM=64; 1-wave 64 CTAs at sk2 BM=128)
    (4096, 5120): (
        (
            2,
            16,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=16, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            17,
            24,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=24, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            32,
            32,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=32, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            33,
            40,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=40, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            41,
            48,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=48, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            65,
            80,
            Sm90SmallmPlan(
                "mc1", bm=128, bn=40, mp=2, stages=6, split_k=2, max_ctas_per_sm=1
            ),
        ),
    ),
    # Shape (5120, 1536): attn_o / gdn_out (KB=12; FlashInfer wins M=2 directly)
    (5120, 1536): (
        (
            3,
            16,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=16, mp=1, stages=6, split_k=1, max_ctas_per_sm=2
            ),
        ),
        (
            17,
            24,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=24, mp=1, stages=6, split_k=1, max_ctas_per_sm=2
            ),
        ),
        (
            25,
            32,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=32, mp=1, stages=6, split_k=1, max_ctas_per_sm=2
            ),
        ),
    ),
    # Shape (3584, 5120): attn_qkvg (56 CTAs at BM=64)
    (3584, 5120): (
        (
            2,
            16,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=16, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            17,
            24,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=24, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            32,
            32,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=32, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            33,
            40,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=40, mp=1, stages=8, split_k=1, max_ctas_per_sm=1
            ),
        ),
    ),
    # Shape (5120, 10240): mtp_fc (40 N-blocks, KB=80 -> Stream-K shines)
    (5120, 10240): (
        (
            17,
            24,
            Sm90SmallmPlan(
                "mc1", bm=64, bn=24, mp=1, stages=6, split_k=2, max_ctas_per_sm=2
            ),
        ),
        (
            25,
            32,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=32, mp=1, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            33,
            40,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=40, mp=1, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            41,
            48,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=48, mp=1, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            49,
            56,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=56, mp=1, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            65,
            80,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=40, mp=2, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            81,
            96,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=48, mp=2, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            97,
            112,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=56, mp=2, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            129,
            144,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=48, mp=3, stages=6, split_k=1, max_ctas_per_sm=1
            ),
        ),
        (
            145,
            160,
            Sm90SmallmPlan(
                "streamk", bm=128, bn=40, mp=4, stages=5, split_k=1, max_ctas_per_sm=1
            ),
        ),
    ),
}


def select_sm90_smallm_plan(
    n: int,
    k: int,
    m: int,
    sm_count: int,
    *,
    is_bf16: bool,
    has_out: bool = False,
) -> Optional[Sm90SmallmPlan]:
    """Select an empirically verified H20 SM90 small-M custom kernel plan."""
    if (
        sm_count != _H20_SM_COUNT
        or m <= 0
        or m > 160
        or n >= 32768
        or n % 128 != 0
        or k % 128 != 0
    ):
        return None
    if m == 1:
        if n == 5120 and k == 1536 and is_bf16:
            return Sm90SmallmPlan(kind="gemv_bf16", rows_per_warp=4, num_warps=4, occ=4)
        return _M1_GEMV_U4_PLANS.get((n, k))
    if n == 4096 and k == 5120 and m == 3 and is_bf16 and not has_out:
        return None
    for lo, hi, plan in _SMALLM_SWAPAB_PLANS.get((n, k), ()):
        if lo <= m <= hi:
            return plan
    return None


def _swapab_smem_bytes(k: int, plan: Sm90SmallmPlan) -> int:
    kb = k // 128
    sb_per_pass = ((plan.bn * 4 + 127) // 128) * 128
    smem_d = plan.bn * plan.bm * 2
    smem_pipe = plan.stages * (
        plan.bm * 128 + plan.mp * plan.bn * 128 + plan.mp * sb_per_pass
    )
    smem_sa = ((kb * 4 + 7) // 8) * 8
    smem_bar = plan.stages * 16
    return smem_d + smem_pipe + smem_sa + smem_bar


def _disk_cache_dir() -> str:
    return os.path.join(
        os.path.realpath(tempfile.gettempdir()),
        f"rtp-llm-{os.getuid()}",
        "sm90_smallm_splitk",
    )


def _plan_spec(n: int, k: int, plan: Sm90SmallmPlan) -> tuple[str, Optional[str], int]:
    if plan.kind == "gemv_u4":
        main_sp = f"gemv_u4_occ_kernel<1, {k}, {plan.rows_per_warp}, {plan.num_warps}, {plan.occ}>"
        return main_sp, None, 0
    if plan.kind == "gemv_bf16":
        main_sp = f"gemv_smem_bf16_k<{k}, {plan.rows_per_warp}, {plan.num_warps}>"
        return main_sp, None, 0
    smem_bytes = _swapab_smem_bytes(k, plan)
    if plan.kind == "mc1":
        main_sp = (
            f"swapab_mc1_kernel<{n}, {k}, {plan.bm}, {plan.bn}, {plan.mp}, "
            f"{plan.stages}, {plan.split_k}, {plan.max_ctas_per_sm}>"
        )
        red_sp = f"splitk_reduce_bf16_k<{plan.split_k}>" if plan.split_k > 1 else None
        return main_sp, red_sp, smem_bytes
    if plan.kind == "streamk":
        main_sp = (
            f"streamk_swapab_opt_kernel<{n}, {k}, {plan.bm}, {plan.bn}, {plan.mp}, "
            f"{plan.stages}, {plan.max_ctas_per_sm}>"
        )
        return main_sp, None, smem_bytes
    raise ValueError(f"Unsupported plan kind: {plan.kind}")


def _nvrtc_compile_source(
    main_sp: str, red_sp: Optional[str], dg_dir: str, cuda_inc: str
) -> bytes:
    from cuda.bindings import nvrtc

    anchor_lines = [f"  void* p0 = (void*)&{main_sp};"]
    if red_sp is not None:
        anchor_lines.append(f"  void* p1 = (void*)&{red_sp};")
    inst = f"""{_CUDA_KERNEL_SRC}
__global__ void _anchor() {{
{chr(10).join(anchor_lines)}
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
        inst.encode("utf-8"), b"smallm_splitk.cu", 0, [], []
    )
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"nvrtcCreateProgram failed: {err}")
    try:
        nvrtc.nvrtcAddNameExpression(prog, main_sp.encode("utf-8"))
        if red_sp is not None:
            nvrtc.nvrtcAddNameExpression(prog, red_sp.encode("utf-8"))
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
        return bytes(cubin)
    finally:
        nvrtc.nvrtcDestroyProgram(prog)


def _compile_cubin(
    main_sp: str, red_sp: Optional[str], dg_dir: str, cuda_inc: str
) -> bytes:
    from cuda.bindings import nvrtc

    err, major, minor = nvrtc.nvrtcVersion()
    nvrtc_ver = (major, minor) if err == nvrtc.nvrtcResult.NVRTC_SUCCESS else (0, 0)
    key = (_KERNEL_CACHE_VERSION, main_sp, red_sp, nvrtc_ver)
    cached = _CUBIN_MEM_CACHE.get(key)
    if cached is not None:
        return cached

    key_hash = hashlib.sha256(
        f"{key}:{dg_dir}:{_CUDA_KERNEL_SRC}".encode("utf-8")
    ).hexdigest()[:32]
    cache_dir = _disk_cache_dir()
    cubin_path = os.path.join(cache_dir, f"smallm_{key_hash}.cubin")
    if os.path.isfile(cubin_path):
        try:
            with open(cubin_path, "rb") as f:
                data = f.read()
            if data:
                _CUBIN_MEM_CACHE[key] = data
                return data
        except OSError:
            pass

    data = _nvrtc_compile_source(main_sp, red_sp, dg_dir, cuda_inc)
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


def _load_kernels_from_cubin(
    driver,
    dev_idx: int,
    cubin: bytes,
    main_sp: str,
    red_sp: Optional[str],
    smem_bytes: int,
) -> tuple[object, object, Optional[object]]:
    main_prefix = main_sp.split("<", 1)[0]
    with torch.cuda.device(dev_idx):
        err, lib = driver.cuLibraryLoadData(cubin, [], [], 0, [], [], 0)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLibraryLoadData failed: {err}")
        err, count = driver.cuLibraryGetKernelCount(lib)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLibraryGetKernelCount failed: {err}")
        err, kernels = driver.cuLibraryEnumerateKernels(count, lib)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLibraryEnumerateKernels failed: {err}")
        main_fn = None
        red_fn = None
        for kern in kernels:
            _, name = driver.cuKernelGetName(kern)
            s = name.decode() if isinstance(name, bytes) else name
            _, fn = driver.cuKernelGetFunction(kern)
            if main_prefix in s and "_anchor" not in s:
                main_fn = fn
            elif red_sp is not None and "splitk_reduce_bf16_k" in s:
                red_fn = fn
        if main_fn is None or (red_sp is not None and red_fn is None):
            raise RuntimeError(
                f"Failed to resolve compiled kernels for {main_sp}, {red_sp}"
            )
        if smem_bytes > 0:
            (err,) = driver.cuFuncSetAttribute(
                main_fn,
                driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem_bytes,
            )
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuFuncSetAttribute failed: {err}")
    return lib, main_fn, red_fn


def _get_loaded_kernels(
    device: torch.device, n: int, k: int, plan: Sm90SmallmPlan
) -> tuple[object, Optional[object], int]:
    dev_idx = 0 if device.index is None else int(device.index)
    main_sp, red_sp, smem_bytes = _plan_spec(n, k, plan)
    key = (dev_idx, main_sp, red_sp, smem_bytes)
    cached = _LOADED_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached[1], cached[2], smem_bytes

    dirs = _resolve_include_dirs()
    if dirs is None:
        raise RuntimeError("SM90 small-M split-K NVRTC headers are unavailable")
    dg_dir, cuda_inc = dirs

    from cuda.bindings import driver

    with _COMPILE_LOCK:
        cached = _LOADED_KERNEL_CACHE.get(key)
        if cached is not None:
            return cached[1], cached[2], smem_bytes
        (err,) = driver.cuInit(0)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuInit failed: {err}")
        cubin = _compile_cubin(main_sp, red_sp, dg_dir, cuda_inc)
        loaded = _load_kernels_from_cubin(
            driver, dev_idx, cubin, main_sp, red_sp, smem_bytes
        )
        _LOADED_KERNEL_CACHE[key] = loaded
        return loaded[1], loaded[2], smem_bytes


def _get_sm_count_locked(dev_idx: int) -> int:
    sm_count = _SM_COUNTS_BY_DEVICE.get(dev_idx)
    if sm_count is None:
        sm_count = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _SM_COUNTS_BY_DEVICE[dev_idx] = sm_count
    return sm_count


def _get_sm_count(device: torch.device) -> int:
    dev_idx = 0 if device.index is None else int(device.index)
    sm_count = _SM_COUNTS_BY_DEVICE.get(dev_idx)
    if sm_count is not None:
        return sm_count
    with _WORKSPACE_LOCK:
        return _get_sm_count_locked(dev_idx)


def _get_or_create_workspace_locked(
    device: torch.device, dev_idx: int, stream: int
) -> dict[str, torch.Tensor]:
    key = (dev_idx, int(stream))
    ws = _WORKSPACES_BY_DEVICE.get(key)
    if ws is not None:
        return ws
    if torch.cuda.is_current_stream_capturing():
        for (d, _), existing in _WORKSPACES_BY_DEVICE.items():
            if d == dev_idx:
                return existing
        raise RuntimeError(
            "SM90 small-M Split-K workspace must be warmed up before CUDA graph capture"
        )
    sm_count = _get_sm_count_locked(dev_idx)
    # partial_bf16 max needed: split_k=2, m_stride=160, n=8704 (or grows safely outside capture).
    # partial_sk max needed: 2 * sm_count * max(mp*groups=24) * 2 WGs * 128 threads * 4 floats.
    ws = {
        "partial_bf16": torch.empty(
            (2 * 160 * 8704,), dtype=torch.bfloat16, device=device
        ),
        "partial_sk": torch.empty(
            (2 * sm_count * 4 * 2 * 8 * 128 * 4,),
            dtype=torch.float32,
            device=device,
        ),
        "sem_buf": torch.zeros(
            (max(512, sm_count),), dtype=torch.uint32, device=device
        ),
    }
    _WORKSPACES_BY_DEVICE[key] = ws
    return ws


def _get_device_workspace(
    device: torch.device, stream: Optional[int] = None
) -> dict[str, torch.Tensor]:
    dev_idx = 0 if device.index is None else int(device.index)
    stream_id = (
        int(torch.cuda.current_stream(dev_idx).cuda_stream)
        if stream is None
        else int(stream)
    )
    key = (dev_idx, stream_id)
    ws = _WORKSPACES_BY_DEVICE.get(key)
    if ws is not None:
        return ws
    with _WORKSPACE_LOCK:
        return _get_or_create_workspace_locked(device, dev_idx, stream_id)


def _ensure_partial_bf16_buf(
    device: torch.device, stream: int, needed_bf16: int
) -> torch.Tensor:
    dev_idx = 0 if device.index is None else int(device.index)
    with _WORKSPACE_LOCK:
        ws = _get_or_create_workspace_locked(device, dev_idx, stream)
        pbuf = ws["partial_bf16"]
        if pbuf.numel() < needed_bf16:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "SM90 small-M Split-K partial_bf16 buffer cannot reallocate during CUDA graph capture"
                )
            _RETIRED_WORKSPACES.append(pbuf)
            pbuf = torch.empty((needed_bf16,), dtype=torch.bfloat16, device=device)
            ws["partial_bf16"] = pbuf
        return pbuf


def _ensure_streamk_bufs(
    device: torch.device,
    stream: int,
    needed_sk_floats: int,
    needed_sem: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = 0 if device.index is None else int(device.index)
    with _WORKSPACE_LOCK:
        ws = _get_or_create_workspace_locked(device, dev_idx, stream)
        sk_buf = ws["partial_sk"]
        if sk_buf.numel() < needed_sk_floats:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "SM90 small-M Stream-K partial_sk buffer cannot reallocate during CUDA graph capture"
                )
            _RETIRED_WORKSPACES.append(sk_buf)
            sk_buf = torch.empty(
                (needed_sk_floats,), dtype=torch.float32, device=device
            )
            ws["partial_sk"] = sk_buf
        sem_buf = ws["sem_buf"]
        if sem_buf.numel() < needed_sem:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "SM90 small-M Stream-K sem_buf cannot reallocate during CUDA graph capture"
                )
            _RETIRED_WORKSPACES.append(sem_buf)
            sem_buf = torch.zeros((needed_sem,), dtype=torch.uint32, device=device)
            ws["sem_buf"] = sem_buf
        return sk_buf, sem_buf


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


def run_sm90_smallm_gemv_bf16(
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    input_bf16: torch.Tensor,
    output: torch.Tensor,
    plan: Sm90SmallmPlan,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute SM90 M=1 BF16-activation GEMV directly into BF16 ``output``."""
    from cuda.bindings import driver

    n, k = weight.shape
    main_fn, _, _ = _get_loaded_kernels(weight.device, n, k, plan)
    stream = torch.cuda.current_stream(weight.device).cuda_stream

    lcfg = driver.CUlaunchConfig()
    lcfg.gridDimX, lcfg.gridDimY, lcfg.gridDimZ = (
        n // (plan.rows_per_warp * plan.num_warps),
        1,
        1,
    )
    lcfg.blockDimX, lcfg.blockDimY, lcfg.blockDimZ = plan.num_warps * 32, 1, 1
    lcfg.sharedMemBytes, lcfg.hStream = 0, stream
    lcfg.attrs, lcfg.numAttrs = [], 0

    pw = ctypes.c_void_p(weight.data_ptr())
    pws = ctypes.c_void_p(weight_scales.data_ptr())
    px = ctypes.c_void_p(input_bf16.data_ptr())
    po = ctypes.c_void_p(output.data_ptr())
    pb = ctypes.c_void_p(0 if bias is None else bias.data_ptr())
    pn = ctypes.c_int(n)
    ptrs = (ctypes.c_void_p * 6)(
        ctypes.addressof(pw),
        ctypes.addressof(pws),
        ctypes.addressof(px),
        ctypes.addressof(po),
        ctypes.addressof(pb),
        ctypes.addressof(pn),
    )
    (err,) = driver.cuLaunchKernelEx(lcfg, main_fn, ctypes.addressof(ptrs), 0)
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernelEx(gemv_smem_bf16) failed: {err}")
    return output


def _run_gemv_u4(
    driver,
    main_fn: object,
    stream: int,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    input_fp8: torch.Tensor,
    input_scales: torch.Tensor,
    output: torch.Tensor,
    plan: Sm90SmallmPlan,
    bias_ptr_val: int,
) -> torch.Tensor:
    n = weight.shape[0]
    lcfg = driver.CUlaunchConfig()
    lcfg.gridDimX, lcfg.gridDimY, lcfg.gridDimZ = (
        n // (plan.rows_per_warp * plan.num_warps),
        1,
        1,
    )
    lcfg.blockDimX, lcfg.blockDimY, lcfg.blockDimZ = plan.num_warps * 32, 1, 1
    lcfg.sharedMemBytes, lcfg.hStream = 0, stream
    lcfg.attrs, lcfg.numAttrs = [], 0

    pw = ctypes.c_void_p(weight.data_ptr())
    pws = ctypes.c_void_p(weight_scales.data_ptr())
    px = ctypes.c_void_p(input_fp8.data_ptr())
    pxs = ctypes.c_void_p(input_scales.data_ptr())
    po = ctypes.c_void_p(output.data_ptr())
    pb = ctypes.c_void_p(bias_ptr_val)
    pn = ctypes.c_int(n)
    ps0 = ctypes.c_int(input_scales.stride(0))
    ps1 = ctypes.c_int(input_scales.stride(1))
    ptrs = (ctypes.c_void_p * 9)(
        ctypes.addressof(pw),
        ctypes.addressof(pws),
        ctypes.addressof(px),
        ctypes.addressof(pxs),
        ctypes.addressof(po),
        ctypes.addressof(pb),
        ctypes.addressof(pn),
        ctypes.addressof(ps0),
        ctypes.addressof(ps1),
    )
    (err,) = driver.cuLaunchKernelEx(lcfg, main_fn, ctypes.addressof(ptrs), 0)
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernelEx(gemv_u4) failed: {err}")
    return output


def _encode_swapab_tma_inputs(
    driver,
    weight: torch.Tensor,
    input_fp8: torch.Tensor,
    input_scales: torch.Tensor,
    plan: Sm90SmallmPlan,
):
    m, k = input_fp8.shape
    n = weight.shape[0]
    k_blocks = k // 128
    tma_a = _make_tma_2d(
        driver,
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        weight.data_ptr(),
        [k, n],
        k,
        [128, plan.bm],
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
    )
    tma_b = _make_tma_2d(
        driver,
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        input_fp8.data_ptr(),
        [k, m],
        k,
        [128, plan.bn],
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
    )
    am = input_scales.stride(1)
    tma_sb = _make_tma_2d(
        driver,
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        input_scales.data_ptr(),
        [am, k_blocks],
        am * 4,
        [plan.bn, 1],
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
    )
    return tma_a, tma_b, tma_sb


def _run_mc1(
    driver,
    main_fn: object,
    red_fn: Optional[object],
    smem_bytes: int,
    stream: int,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    input_fp8: torch.Tensor,
    input_scales: torch.Tensor,
    output: torch.Tensor,
    plan: Sm90SmallmPlan,
    bias_ptr_val: int,
) -> torch.Tensor:
    m = input_fp8.shape[0]
    n = weight.shape[0]
    tma_a, tma_b, tma_sb = _encode_swapab_tma_inputs(
        driver, weight, input_fp8, input_scales, plan
    )
    m_stride = max(m, plan.mp * plan.bn)
    if plan.split_k == 1:
        dst_ptr = output.data_ptr()
        dst_m_dim = m
    else:
        needed_bf16 = plan.split_k * m_stride * n
        pbuf = _ensure_partial_bf16_buf(weight.device, stream, needed_bf16)
        dst_ptr = pbuf.data_ptr()
        dst_m_dim = plan.split_k * m_stride

    tma_d = _make_tma_2d(
        driver,
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        dst_ptr,
        [n, dst_m_dim],
        n * 2,
        [plan.bm, min(plan.bn, m)],
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
    )
    block_threads = (128 if plan.bm == 64 else 256) + 128
    lcfg = driver.CUlaunchConfig()
    lcfg.gridDimX, lcfg.gridDimY, lcfg.gridDimZ = n // plan.bm, plan.split_k, 1
    lcfg.blockDimX, lcfg.blockDimY, lcfg.blockDimZ = block_threads, 1, 1
    lcfg.sharedMemBytes, lcfg.hStream = smem_bytes, stream
    lcfg.attrs, lcfg.numAttrs = [], 0
    pb = ctypes.c_void_p(bias_ptr_val)
    pws = ctypes.c_void_p(weight_scales.data_ptr())
    pms = ctypes.c_uint32(m_stride)
    ptrs = (ctypes.c_void_p * 7)(
        ctypes.addressof(pws),
        ctypes.addressof(pb),
        tma_a.getPtr(),
        tma_b.getPtr(),
        tma_sb.getPtr(),
        tma_d.getPtr(),
        ctypes.addressof(pms),
    )
    (err,) = driver.cuLaunchKernelEx(lcfg, main_fn, ctypes.addressof(ptrs), 0)
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernelEx(swapab_mc1) failed: {err}")

    if plan.split_k > 1:
        assert red_fn is not None
        rcfg = driver.CUlaunchConfig()
        rcfg.gridDimX, rcfg.gridDimY, rcfg.gridDimZ = (n + 2047) // 2048, m, 1
        rcfg.blockDimX, rcfg.blockDimY, rcfg.blockDimZ = 256, 1, 1
        rcfg.sharedMemBytes, rcfg.hStream = 0, stream
        rcfg.attrs, rcfg.numAttrs = [], 0
        pp = ctypes.c_void_p(dst_ptr)
        po = ctypes.c_void_p(output.data_ptr())
        pm_val = ctypes.c_uint32(m)
        pn_val = ctypes.c_uint32(n)
        pms_val = ctypes.c_uint32(m_stride)
        rptrs = (ctypes.c_void_p * 6)(
            ctypes.addressof(pp),
            ctypes.addressof(po),
            ctypes.addressof(pb),
            ctypes.addressof(pm_val),
            ctypes.addressof(pn_val),
            ctypes.addressof(pms_val),
        )
        (err,) = driver.cuLaunchKernelEx(rcfg, red_fn, ctypes.addressof(rptrs), 0)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernelEx(splitk_reduce_bf16_k) failed: {err}")
    return output


def _run_streamk(
    driver,
    main_fn: object,
    smem_bytes: int,
    stream: int,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    input_fp8: torch.Tensor,
    input_scales: torch.Tensor,
    output: torch.Tensor,
    plan: Sm90SmallmPlan,
    bias_ptr_val: int,
) -> torch.Tensor:
    m = input_fp8.shape[0]
    n = weight.shape[0]
    sm_count = _get_sm_count(weight.device)
    if (n // plan.bm) > sm_count:
        raise RuntimeError(
            f"Stream-K slot limit exceeded for n={n}, bm={plan.bm}, SMs={sm_count}"
        )
    k_wgs = 1 if plan.bm == 64 else 2
    k_groups = plan.bn // 8
    needed_sk_floats = 2 * sm_count * plan.mp * k_wgs * k_groups * 128 * 4
    sk_buf, sem_buf = _ensure_streamk_bufs(
        weight.device, stream, needed_sk_floats, n // plan.bm
    )

    tma_a, tma_b, tma_sb = _encode_swapab_tma_inputs(
        driver, weight, input_fp8, input_scales, plan
    )
    tma_d = _make_tma_2d(
        driver,
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        output.data_ptr(),
        [n, m],
        n * 2,
        [plan.bm, min(plan.bn, m)],
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
    )
    block_threads = (128 if plan.bm == 64 else 256) + 128
    lcfg = driver.CUlaunchConfig()
    lcfg.gridDimX, lcfg.gridDimY, lcfg.gridDimZ = sm_count, 1, 1
    lcfg.blockDimX, lcfg.blockDimY, lcfg.blockDimZ = block_threads, 1, 1
    lcfg.sharedMemBytes, lcfg.hStream = smem_bytes, stream
    lcfg.attrs, lcfg.numAttrs = [], 0
    pp_sk = ctypes.c_void_p(sk_buf.data_ptr())
    psem = ctypes.c_void_p(sem_buf.data_ptr())
    pws = ctypes.c_void_p(weight_scales.data_ptr())
    pb = ctypes.c_void_p(bias_ptr_val)
    ptrs = (ctypes.c_void_p * 8)(
        ctypes.addressof(pp_sk),
        ctypes.addressof(psem),
        ctypes.addressof(pws),
        ctypes.addressof(pb),
        tma_a.getPtr(),
        tma_b.getPtr(),
        tma_sb.getPtr(),
        tma_d.getPtr(),
    )
    (err,) = driver.cuLaunchKernelEx(lcfg, main_fn, ctypes.addressof(ptrs), 0)
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernelEx(streamk_swapab) failed: {err}")
    return output


def run_sm90_smallm_fp8(
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    input_fp8: torch.Tensor,
    input_scales: torch.Tensor,
    output: torch.Tensor,
    plan: Sm90SmallmPlan,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute SM90 small-M FP8 GEMV / SwapAB / Stream-K into BF16 ``output``."""
    from cuda.bindings import driver

    n, k = weight.shape
    main_fn, red_fn, smem_bytes = _get_loaded_kernels(weight.device, n, k, plan)
    stream = torch.cuda.current_stream(weight.device).cuda_stream
    bias_ptr_val = 0 if bias is None else bias.data_ptr()

    if plan.kind == "gemv_u4":
        return _run_gemv_u4(
            driver,
            main_fn,
            stream,
            weight,
            weight_scales,
            input_fp8,
            input_scales,
            output,
            plan,
            bias_ptr_val,
        )
    if plan.kind == "mc1":
        return _run_mc1(
            driver,
            main_fn,
            red_fn,
            smem_bytes,
            stream,
            weight,
            weight_scales,
            input_fp8,
            input_scales,
            output,
            plan,
            bias_ptr_val,
        )
    if plan.kind == "streamk":
        return _run_streamk(
            driver,
            main_fn,
            smem_bytes,
            stream,
            weight,
            weight_scales,
            input_fp8,
            input_scales,
            output,
            plan,
            bias_ptr_val,
        )
    raise ValueError(f"Unsupported plan kind: {plan.kind}")
