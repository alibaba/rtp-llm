"""SM90 small-M FP8 GEMM/GEMV optimization kernels and shared NVRTC/TMA helpers."""

from __future__ import annotations

import ctypes
import hashlib
import os
import tempfile
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.utils.arch import is_sm90

_KERNEL_CACHE_VERSION = "v1"
_MAX_SM90_SHARED_MEM_BYTES = 232448
_H20_SM_COUNT = 78

_COMPILE_LOCK = threading.Lock()
_LOADED_KERNEL_CACHE: dict[tuple, tuple] = {}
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


_COMMON_CUDA_HDR = r"""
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
__device__ __forceinline__ float4 ld_global_cg_f4(const float4* p) { float4 r; asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w):"l"(p)); return r; }
__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* p) { uint4 r; asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p)); return r; }
__device__ __forceinline__ uint4 ld_global_nc_u4(const uint4* p) { uint4 r; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p)); return r; }
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint32_t x16) { uint16_t v = static_cast<uint16_t>(x16); uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(r):"h"(v)); return r; }
__device__ __forceinline__ uint32_t h2_mul_u32(uint32_t a, uint32_t b) { __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b)); return *reinterpret_cast<const uint32_t*>(&r); }
__device__ __forceinline__ uint32_t h2_fma_u32(uint32_t a, uint32_t b, uint32_t c) { __half2 r = __hfma2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b), *reinterpret_cast<const __half2*>(&c)); return *reinterpret_cast<const uint32_t*>(&r); }
__device__ __forceinline__ uint32_t atom_acq_rel_gpu_add(uint32_t* a) { uint32_t prev; asm volatile("atom.acq_rel.gpu.global.add.u32 %0,[%1],1;":"=r"(prev):"l"(a):"memory"); return prev; }
template <uint32_t kNumStages, uint32_t kNumMathThreads>
__device__ __forceinline__ void swapab_init_barriers(cutlass::arch::ClusterTransactionBarrier* bar) {
  if (threadIdx.x == kNumMathThreads) {
    #pragma unroll
    for (int i = 0; i < kNumStages; ++i) { bar[i].init(1); bar[kNumStages + i].init(kNumMathThreads / 32); }
    cutlass::arch::fence_view_async_shared();
  }
  __syncthreads();
}
template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K, uint32_t NUM_M_PASSES, uint32_t SMEM_A_SIZE, uint32_t SMEM_B_SIZE, uint32_t SMEM_B_PASS, uint32_t SMEM_SB_SIZE, uint32_t SMEM_SB_PASS, uint32_t SMEM_PIPE_A, uint32_t SMEM_PIPE_B>
__device__ __forceinline__ void swapab_tma_issue(cutlass::arch::ClusterTransactionBarrier* bar, uint32_t kNumStages, uint8_t* pipe_base, const CUtensorMap& tma_a, const CUtensorMap& tma_b, const CUtensorMap& tma_sb, uint32_t s, uint32_t ph, uint32_t kb, uint32_t m_glob) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  bar[kNumStages + s].wait(ph); auto& fb = bar[s]; int k_idx = static_cast<int>(kb * BLOCK_K);
  uint8_t *bp = pipe_base + SMEM_PIPE_A + s * SMEM_B_SIZE, *sbp = pipe_base + SMEM_PIPE_A + SMEM_PIPE_B + s * SMEM_SB_SIZE;
  tma_copy(&tma_a, reinterpret_cast<uint64_t*>(&fb), reinterpret_cast<__nv_fp8_e4m3*>(pipe_base + s * SMEM_A_SIZE), k_idx, m_glob);
  #pragma unroll
  for (uint32_t p = 0; p < NUM_M_PASSES; ++p) { tma_copy<1>(&tma_b, reinterpret_cast<uint64_t*>(&fb), reinterpret_cast<__nv_fp8_e4m3*>(bp + p * SMEM_B_PASS), k_idx, static_cast<int>(p * BLOCK_N)); tma_copy<1>(&tma_sb, reinterpret_cast<uint64_t*>(&fb), reinterpret_cast<float*>(sbp + p * SMEM_SB_PASS), static_cast<int>(p * BLOCK_N), static_cast<int>(kb)); }
  fb.arrive_and_expect_tx(SMEM_A_SIZE + NUM_M_PASSES * (SMEM_B_PASS + BLOCK_N * sizeof(float)));
#endif
}
template <typename WGMMA, uint32_t BLOCK_K, uint32_t kGroups>
__device__ __forceinline__ void swapab_wgmma_step(const __nv_fp8_e4m3* ap, const __nv_fp8_e4m3* bp, const float* sbp, float sa0, uint32_t s_off, uint32_t wg, float (&accum)[WGMMA::kNumAccum], float (&fa)[WGMMA::kNumAccum]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  float s0[kGroups], s1[kGroups];
  #pragma unroll
  for (int j = 0; j < kGroups; ++j) { float2 sb = ld_shared(reinterpret_cast<const float2*>(sbp + j * 8 + s_off)); s0[j] = sa0 * sb.x; s1[j] = sa0 * sb.y; }
  #pragma unroll
  for (int j = 0; j < WGMMA::kNumAccum; ++j) warpgroup_fence_operand(accum[j]);
  warpgroup_arrive();
  #pragma unroll
  for (int k = 0; k < BLOCK_K / WGMMA::K; ++k) WGMMA::wgmma(make_smem_desc(ap + wg * WGMMA::M * BLOCK_K + k * WGMMA::K, 1), make_smem_desc(bp + k * WGMMA::K, 1), accum, k);
  warpgroup_commit_batch();
  #pragma unroll
  for (int j = 0; j < WGMMA::kNumAccum; ++j) warpgroup_fence_operand(accum[j]);
  warpgroup_wait<0>();
  #pragma unroll
  for (int j = 0; j < kGroups; ++j) { fa[j*4+0]+=s0[j]*accum[j*4+0]; fa[j*4+1]+=s1[j]*accum[j*4+1]; fa[j*4+2]+=s0[j]*accum[j*4+2]; fa[j*4+3]+=s1[j]*accum[j*4+3]; }
#endif
}
template <typename WGMMA, uint32_t BLOCK_M, uint32_t kNumMathThreads, int BARRIER_ID>
__device__ __forceinline__ void swapab_store_tile(float (&fa)[WGMMA::kNumAccum], __nv_bfloat16* smem_d, const CUtensorMap* tmap_d, uint32_t x_coord, uint32_t y_coord, uint32_t warp_idx, uint32_t lane_idx) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  int tid = (lane_idx < 8) ? lane_idx * BLOCK_M : (lane_idx < 16 ? (lane_idx - 8) * BLOCK_M + 8 : (lane_idx < 24 ? (lane_idx - 8) * BLOCK_M : (lane_idx - 16) * BLOCK_M + 8));
  #pragma unroll
  for (int i = 0; i < WGMMA::kNumAccum / 8; ++i) SM90_U32x4_STSM_T<nv_bfloat162>::copy(__float22bfloat162_rn({fa[i*8+0], fa[i*8+1]}), __float22bfloat162_rn({fa[i*8+2], fa[i*8+3]}), __float22bfloat162_rn({fa[i*8+4], fa[i*8+5]}), __float22bfloat162_rn({fa[i*8+6], fa[i*8+7]}), smem_d + warp_idx * 16 + i * 16 * BLOCK_M + tid);
  if constexpr (WGMMA::kNumAccum % 8 != 0) {
    constexpr int b = WGMMA::kNumAccum / 8 * 8;
    SM90_U32x2_STSM_T<nv_bfloat162>::copy(__float22bfloat162_rn({fa[b+0], fa[b+1]}), __float22bfloat162_rn({fa[b+2], fa[b+3]}), smem_d + warp_idx * 16 + WGMMA::kNumAccum / 8 * 16 * BLOCK_M + tid);
  }
  cute::tma_store_fence(); cutlass::arch::NamedBarrier(kNumMathThreads, BARRIER_ID).sync();
  if (threadIdx.x == 0) { cute::SM90_TMA_STORE_2D::copy(tmap_d, smem_d, x_coord, y_coord); cute::tma_store_arrive(); cute::tma_store_wait<0>(); }
#endif
}
template <uint32_t SPLIT_K>
__device__ __forceinline__ void bf16_split_reduce_vec8(const __nv_bfloat16* __restrict__ src, uint64_t plane, __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ bias_ptr) {
  float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
  #pragma unroll
  for (uint32_t s = 0; s < SPLIT_K; ++s) {
    uint4 v = *reinterpret_cast<const uint4*>(src + s * plane); const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(b2[i]); acc[i*2+0]+=f.x; acc[i*2+1]+=f.y; }
  }
  if (bias_ptr != nullptr) {
    uint4 bv = *reinterpret_cast<const uint4*>(bias_ptr); const __nv_bfloat162* bb2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(bb2[i]); acc[i*2+0]+=f.x; acc[i*2+1]+=f.y; }
  }
  uint4 out_v; __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
  #pragma unroll
  for (int i = 0; i < 4; ++i) ob2[i] = __float22bfloat162_rn({acc[i*2+0], acc[i*2+1]});
  *reinterpret_cast<uint4*>(dst) = out_v;
}
"""

_SMALLM_CUDA_SRC = _COMMON_CUDA_HDR + r"""
#define SWAPAB_COMMON_SETUP(SD) \
  constexpr uint32_t BLOCK_K = 128, K_BLOCKS = SHAPE_K / BLOCK_K; \
  using WGMMA = typename FP8MMASelector<BLOCK_N>::type; \
  using Barrier = cutlass::arch::ClusterTransactionBarrier; \
  constexpr uint32_t kGroups = WGMMA::kNumAccum / 4u, SMEM_D_SIZE = BLOCK_N * BLOCK_M * sizeof(__nv_bfloat16); \
  constexpr uint32_t SMEM_A_SIZE = BLOCK_M * BLOCK_K * sizeof(__nv_fp8_e4m3), SMEM_B_PASS = BLOCK_N * BLOCK_K * sizeof(__nv_fp8_e4m3), SMEM_B_SIZE = NUM_M_PASSES * SMEM_B_PASS; \
  constexpr uint32_t SMEM_SB_PASS = ((BLOCK_N * sizeof(float) + 127u) / 128u) * 128u, SMEM_SB_SIZE = NUM_M_PASSES * SMEM_SB_PASS; \
  constexpr uint32_t SMEM_PIPE_A = kNumStages * SMEM_A_SIZE, SMEM_PIPE_B = kNumStages * SMEM_B_SIZE, SMEM_SA_SIZE = (((K_BLOCKS * sizeof(float)) + sizeof(Barrier) - 1u) / sizeof(Barrier)) * sizeof(Barrier); \
  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0), lane_idx = get_lane_id(); \
  if (threadIdx.x == kNumMathThreads) { cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_a)); cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_b)); cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_scales_b)); cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d)); } \
  __syncwarp(); \
  extern __shared__ __align__(1024) uint8_t smem_buffer[]; \
  auto smem_d = reinterpret_cast<__nv_bfloat16*>(smem_buffer); \
  uint8_t* pipe_base = smem_buffer + SMEM_D_SIZE; \
  float* smem_scales_a = reinterpret_cast<float*>(pipe_base + SMEM_PIPE_A + SMEM_PIPE_B + kNumStages * SMEM_SB_SIZE); \
  Barrier* bar = reinterpret_cast<Barrier*>(reinterpret_cast<uint8_t*>(smem_scales_a) + SMEM_SA_SIZE); SD \
  swapab_init_barriers<kNumStages, kNumMathThreads>(bar);
template <uint32_t SHAPE_M, uint32_t SHAPE_K, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t NUM_M_PASSES, uint32_t kNumStages, uint32_t SPLIT_K, int MAX_CTAS_PER_SM>
__global__ void __launch_bounds__((BLOCK_M == 64 ? 128 : 256) + 128, MAX_CTAS_PER_SM)
swapab_mc1_kernel(const float* __restrict__ scales_a, const __nv_bfloat16* __restrict__ bias_ptr, const __grid_constant__ CUtensorMap tensor_map_a, const __grid_constant__ CUtensorMap tensor_map_b, const __grid_constant__ CUtensorMap tensor_map_scales_b, const __grid_constant__ CUtensorMap tensor_map_d, uint32_t shape_m_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr uint32_t kNumMathThreads = (BLOCK_M == 64 ? 128 : 256);
  SWAPAB_COMMON_SETUP(;)
  constexpr uint32_t kSliceK = (SPLIT_K == 1) ? K_BLOCKS : (K_BLOCKS / SPLIT_K), kIters = (kSliceK + kNumStages - 1u) / kNumStages, kRem = kSliceK % kNumStages, kLast = (kRem == 0u) ? kNumStages : kRem;
  const uint32_t n_blk = blockIdx.x, split_id = (SPLIT_K > 1) ? blockIdx.y : 0u, k_begin = (SPLIT_K > 1) ? (split_id * kSliceK) : 0u;
  if (threadIdx.x >= kNumMathThreads) {
    if constexpr (MAX_CTAS_PER_SM == 1) cutlass::arch::warpgroup_reg_dealloc<40>();
    if (threadIdx.x == kNumMathThreads) for (uint32_t ki = 0; ki < kIters; ++ki) {
      const uint32_t ph = (ki + 1u) & 1u, cnt = (kRem == 0u || ki < kIters - 1u) ? kNumStages : kLast;
      #pragma unroll
      for (uint32_t s = 0; s < kNumStages; ++s) { if (s < cnt) swapab_tma_issue<BLOCK_M, BLOCK_N, BLOCK_K, NUM_M_PASSES, SMEM_A_SIZE, SMEM_B_SIZE, SMEM_B_PASS, SMEM_SB_SIZE, SMEM_SB_PASS, SMEM_PIPE_A, SMEM_PIPE_B>(bar, kNumStages, pipe_base, tensor_map_a, tensor_map_b, tensor_map_scales_b, s, ph, k_begin + ki * kNumStages + s, n_blk * BLOCK_M); else { bar[kNumStages + s].wait(ph); bar[s].arrive(); } }
    }
  } else {
    if constexpr (MAX_CTAS_PER_SM == 1) cutlass::arch::warpgroup_reg_alloc<232>();
    const uint32_t wg = (BLOCK_M == 64) ? 0u : __shfl_sync(0xffffffff, threadIdx.x / 128, 0), s_off = (lane_idx % 4) * 2;
    if (threadIdx.x >= 32) { const float* lsa = scales_a + ((BLOCK_M == 64) ? (n_blk >> 1) : n_blk) * K_BLOCKS; for (uint32_t i = threadIdx.x - 32; i < kSliceK; i += (kNumMathThreads - 32)) st_shared(smem_scales_a + i, __ldg(lsa + k_begin + i)); }
    cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();
    float accum[WGMMA::kNumAccum], fa[NUM_M_PASSES][WGMMA::kNumAccum];
    #pragma unroll
    for (uint32_t p = 0; p < NUM_M_PASSES; ++p) for (uint32_t j = 0; j < WGMMA::kNumAccum; ++j) fa[p][j] = 0.0f;
    for (uint32_t ki = 0; ki < kIters; ++ki) {
      const uint32_t ph = ki & 1u, cnt = (kRem == 0u || ki < kIters - 1u) ? kNumStages : kLast;
      #pragma unroll
      for (uint32_t s = 0; s < kNumStages; ++s) {
        if (s < cnt) { float sa0 = ld_shared(smem_scales_a + ki * kNumStages + s); bar[s].wait(ph); const auto *ap = reinterpret_cast<const __nv_fp8_e4m3*>(pipe_base + s * SMEM_A_SIZE), *bp = reinterpret_cast<const __nv_fp8_e4m3*>(pipe_base + SMEM_PIPE_A + s * SMEM_B_SIZE); const uint8_t* sbp = pipe_base + SMEM_PIPE_A + SMEM_PIPE_B + s * SMEM_SB_SIZE; for (uint32_t p = 0; p < NUM_M_PASSES; ++p) swapab_wgmma_step<WGMMA, BLOCK_K, kGroups>(ap, bp + p * SMEM_B_PASS, reinterpret_cast<const float*>(sbp + p * SMEM_SB_PASS), sa0, s_off, wg, accum, fa[p]); if (lane_idx == 0) bar[kNumStages + s].arrive(); }
        else { bar[s].wait(ph); if (lane_idx == 0) bar[kNumStages + s].arrive(); }
      }
    }
    float b0 = 0.f, b1 = 0.f;
    if constexpr (SPLIT_K == 1) if (bias_ptr != nullptr) { uint32_t nr = n_blk * BLOCK_M + warp_idx * 16u + (lane_idx >> 2); b0 = __bfloat162float(__ldg(bias_ptr + nr)); b1 = __bfloat162float(__ldg(bias_ptr + nr + 8u)); }
    #pragma unroll
    for (uint32_t p = 0; p < NUM_M_PASSES; ++p) {
      if constexpr (SPLIT_K == 1) if (bias_ptr != nullptr) for (int i = 0; i < kGroups; ++i) { fa[p][i*4+0]+=b0; fa[p][i*4+1]+=b0; fa[p][i*4+2]+=b1; fa[p][i*4+3]+=b1; }
      swapab_store_tile<WGMMA, BLOCK_M, kNumMathThreads, 1>(fa[p], smem_d, &tensor_map_d, n_blk * BLOCK_M, split_id * shape_m_stride + p * BLOCK_N, warp_idx, lane_idx);
      if constexpr (NUM_M_PASSES > 1) cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();
    }
  }
#endif
}
template <uint32_t SHAPE_M, uint32_t SHAPE_K, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t NUM_M_PASSES, uint32_t kNumStages, int MAX_CTAS_PER_SM>
__global__ void __launch_bounds__((BLOCK_M == 64 ? 128 : 256) + 128, MAX_CTAS_PER_SM)
streamk_swapab_opt_kernel(float4* __restrict__ partial_buf, uint32_t* __restrict__ sem_buf, const float* __restrict__ scales_a, const __nv_bfloat16* __restrict__ bias_ptr, const __grid_constant__ CUtensorMap tensor_map_a, const __grid_constant__ CUtensorMap tensor_map_b, const __grid_constant__ CUtensorMap tensor_map_scales_b, const __grid_constant__ CUtensorMap tensor_map_d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr uint32_t kNumMathThreads = (BLOCK_M == 64 ? 128 : 256), kNumWGs = kNumMathThreads / 128u;
  SWAPAB_COMMON_SETUP(__shared__ uint32_t s_is_last;)
  constexpr uint32_t kNumMBlocks = SHAPE_M / BLOCK_M, TOTAL_WORK = kNumMBlocks * K_BLOCKS;
  const uint32_t cta_id = blockIdx.x, num_ctas = gridDim.x, start_w = (cta_id * TOTAL_WORK) / num_ctas, end_w = ((cta_id + 1u) * TOTAL_WORK) / num_ctas;
  if (start_w >= end_w) return;
  const uint32_t n_start = start_w / K_BLOCKS, n_last = (end_w - 1u) / K_BLOCKS;
  if (threadIdx.x >= kNumMathThreads) {
    if constexpr (MAX_CTAS_PER_SM == 1) cutlass::arch::warpgroup_reg_dealloc<40>();
    if (threadIdx.x == kNumMathThreads) {
      uint32_t s = 0, ph = 1;
      for (uint32_t n_blk = n_start; n_blk <= n_last; ++n_blk) {
        const uint32_t tw0 = n_blk * K_BLOCKS, kb0 = (start_w > tw0 ? start_w : tw0) - tw0, kb1 = ((end_w < tw0 + K_BLOCKS) ? end_w : (tw0 + K_BLOCKS)) - tw0;
        for (uint32_t kb = kb0; kb < kb1; ++kb) { swapab_tma_issue<BLOCK_M, BLOCK_N, BLOCK_K, NUM_M_PASSES, SMEM_A_SIZE, SMEM_B_SIZE, SMEM_B_PASS, SMEM_SB_SIZE, SMEM_SB_PASS, SMEM_PIPE_A, SMEM_PIPE_B>(bar, kNumStages, pipe_base, tensor_map_a, tensor_map_b, tensor_map_scales_b, s, ph, kb, n_blk * BLOCK_M); if (++s == kNumStages) { s = 0; ph ^= 1u; } }
      }
    }
  } else {
    if constexpr (MAX_CTAS_PER_SM == 1) cutlass::arch::warpgroup_reg_alloc<232>();
    const uint32_t wg = (BLOCK_M == 64) ? 0u : __shfl_sync(0xffffffff, threadIdx.x / 128, 0), s_off = (lane_idx % 4) * 2, wg_tid = threadIdx.x & 127u;
    uint32_t s = 0, ph = 0;
    for (uint32_t n_blk = n_start; n_blk <= n_last; ++n_blk) {
      const uint32_t tw0 = n_blk * K_BLOCKS, kb0 = (start_w > tw0 ? start_w : tw0) - tw0, kb1 = ((end_w < tw0 + K_BLOCKS) ? end_w : (tw0 + K_BLOCKS)) - tw0, k_cnt = kb1 - kb0;
      if (threadIdx.x >= 32) { const float* lsa = scales_a + ((BLOCK_M == 64) ? (n_blk >> 1) : n_blk) * K_BLOCKS; for (uint32_t i = threadIdx.x - 32; i < k_cnt; i += (kNumMathThreads - 32)) st_shared(smem_scales_a + i, __ldg(lsa + kb0 + i)); }
      cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();
      float accum[WGMMA::kNumAccum], fa[NUM_M_PASSES][WGMMA::kNumAccum];
      #pragma unroll
      for (uint32_t p = 0; p < NUM_M_PASSES; ++p) for (uint32_t j = 0; j < WGMMA::kNumAccum; ++j) fa[p][j] = 0.0f;
      for (uint32_t i = 0; i < k_cnt; ++i) {
        float sa0 = ld_shared(smem_scales_a + i); bar[s].wait(ph);
        const auto *ap = reinterpret_cast<const __nv_fp8_e4m3*>(pipe_base + s * SMEM_A_SIZE), *bp = reinterpret_cast<const __nv_fp8_e4m3*>(pipe_base + SMEM_PIPE_A + s * SMEM_B_SIZE);
        const uint8_t* sbp = pipe_base + SMEM_PIPE_A + SMEM_PIPE_B + s * SMEM_SB_SIZE;
        #pragma unroll
        for (uint32_t p = 0; p < NUM_M_PASSES; ++p) swapab_wgmma_step<WGMMA, BLOCK_K, kGroups>(ap, bp + p * SMEM_B_PASS, reinterpret_cast<const float*>(sbp + p * SMEM_SB_PASS), sa0, s_off, wg, accum, fa[p]);
        if (lane_idx == 0) bar[kNumStages + s].arrive();
        if (++s == kNumStages) { s = 0; ph ^= 1u; }
      }
      const uint32_t c_first = ((n_blk * K_BLOCKS + 1u) * num_ctas - 1u) / TOTAL_WORK, c_last = (((n_blk + 1u) * K_BLOCKS) * num_ctas - 1u) / TOTAL_WORK, num_splits = c_last - c_first + 1u;
      bool do_epilogue = true;
      if (num_splits > 1u) {
        const uint32_t my_slot = 2u * cta_id + (n_blk > n_start ? 1u : 0u);
        #pragma unroll
        for (uint32_t p = 0; p < NUM_M_PASSES; ++p) { const uint32_t sb = (((my_slot * NUM_M_PASSES + p) * kNumWGs + wg) * kGroups); for (uint32_t g = 0; g < kGroups; ++g) partial_buf[(sb + g) * 128u + wg_tid] = float4{fa[p][g*4+0], fa[p][g*4+1], fa[p][g*4+2], fa[p][g*4+3]}; }
        __threadfence(); cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();
        if (threadIdx.x == 0) { uint32_t prev = atom_acq_rel_gpu_add(sem_buf + n_blk); if (prev == num_splits - 1u) { asm volatile("st.global.u32 [%0], 0;"::"l"(sem_buf + n_blk):"memory"); s_is_last = 1u; } else s_is_last = 0u; }
        cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync();
        if (s_is_last == 0u) do_epilogue = false;
        else for (uint32_t oc = c_first; oc <= c_last; ++oc) if (oc != cta_id) {
          uint32_t oc_ns = ((oc * TOTAL_WORK) / num_ctas) / K_BLOCKS, oc_slot = 2u * oc + (n_blk > oc_ns ? 1u : 0u);
          #pragma unroll
          for (uint32_t p = 0; p < NUM_M_PASSES; ++p) { uint32_t ob = (((oc_slot * NUM_M_PASSES + p) * kNumWGs + wg) * kGroups); for (uint32_t g = 0; g < kGroups; ++g) { float4 ov = ld_global_cg_f4(&partial_buf[(ob + g) * 128u + wg_tid]); fa[p][g*4+0]+=ov.x; fa[p][g*4+1]+=ov.y; fa[p][g*4+2]+=ov.z; fa[p][g*4+3]+=ov.w; } }
        }
      }
      if (do_epilogue) {
        float b0 = 0.f, b1 = 0.f;
        if (bias_ptr != nullptr) { uint32_t nr = n_blk * BLOCK_M + warp_idx * 16u + (lane_idx >> 2); b0 = __bfloat162float(__ldg(bias_ptr + nr)); b1 = __bfloat162float(__ldg(bias_ptr + nr + 8u)); }
        #pragma unroll
        for (uint32_t p = 0; p < NUM_M_PASSES; ++p) { if (bias_ptr != nullptr) for (int i = 0; i < kGroups; ++i) { fa[p][i*4+0]+=b0; fa[p][i*4+1]+=b0; fa[p][i*4+2]+=b1; fa[p][i*4+3]+=b1; } swapab_store_tile<WGMMA, BLOCK_M, kNumMathThreads, 1>(fa[p], smem_d, &tensor_map_d, n_blk * BLOCK_M, p * BLOCK_N, warp_idx, lane_idx); cutlass::arch::NamedBarrier(kNumMathThreads, 1).sync(); }
      }
    }
  }
#endif
}
template <uint32_t SPLIT_K>
__global__ void __launch_bounds__(256)
splitk_reduce_bf16_k(const __nv_bfloat16* __restrict__ partial, __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ bias_ptr, uint32_t shape_m, uint32_t shape_n, uint32_t m_stride) {
  uint32_t row = blockIdx.y, col = (blockIdx.x * 256u + threadIdx.x) * 8u;
  if (row < shape_m && col + 7u < shape_n) bf16_split_reduce_vec8<SPLIT_K>(partial + static_cast<uint64_t>(row) * shape_n + col, static_cast<uint64_t>(m_stride) * shape_n, out + static_cast<uint64_t>(row) * shape_n + col, bias_ptr != nullptr ? bias_ptr + col : nullptr);
}
template <int M_VAL, int K_VAL, int ROWS_PER_WARP, int NUM_WARPS, int OCC>
__global__ void __launch_bounds__(NUM_WARPS * 32, OCC)
gemv_u4_occ_kernel(const uint8_t* __restrict__ weight, const float* __restrict__ weight_scales, const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scales, __nv_bfloat16* __restrict__ out_bf16, const __nv_bfloat16* __restrict__ bias_ptr, int shape_n, int xs_stride0, int xs_stride1) {
  constexpr int K_BLOCKS = K_VAL / 128; const int lane = threadIdx.x & 31, warp_id = threadIdx.x >> 5, row_base = (blockIdx.x * NUM_WARPS + warp_id) * ROWS_PER_WARP;
  if (row_base >= shape_n) return;
  const int sub_k = lane >> 3, lane_k = lane & 7; const uint32_t scale_h2 = 0x24002400u; float acc[ROWS_PER_WARP][M_VAL];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) for (int m = 0; m < M_VAL; ++m) acc[r][m] = 0.0f;
  const float* ws_row = weight_scales + (row_base >> 7) * K_BLOCKS;
  for (int kb = sub_k; kb < K_BLOCKS; kb += 4) {
    const float ws = __ldg(ws_row + kb); const int k_off = kb * 128 + lane_k * 16; uint32_t x_h2[M_VAL][8]; float xs_vec[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) { uint4 xr = ld_global_nc_u4(reinterpret_cast<const uint4*>(x_fp8 + m * K_VAL + k_off)); xs_vec[m] = ws * __ldg(x_scales + m * xs_stride0 + kb * xs_stride1); const uint32_t xv[4] = {xr.x, xr.y, xr.z, xr.w}; for (int i = 0; i < 4; ++i) { x_h2[m][i*2] = h2_mul_u32(cvt_e4m3x2_to_f16x2(xv[i]), scale_h2); x_h2[m][i*2+1] = h2_mul_u32(cvt_e4m3x2_to_f16x2(xv[i] >> 16), scale_h2); } }
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      uint4 wr = ld_global_cs_u4(reinterpret_cast<const uint4*>(weight + (row_base + r) * size_t(K_VAL) + k_off)); const uint32_t wv[4] = {wr.x, wr.y, wr.z, wr.w}; uint32_t wh2[8];
      for (int i = 0; i < 4; ++i) { wh2[i*2] = cvt_e4m3x2_to_f16x2(wv[i]); wh2[i*2+1] = cvt_e4m3x2_to_f16x2(wv[i] >> 16); }
      for (int m = 0; m < M_VAL; ++m) {
        uint32_t a0 = h2_mul_u32(wh2[0], x_h2[m][0]), a1 = h2_mul_u32(wh2[1], x_h2[m][1]), a2 = h2_mul_u32(wh2[2], x_h2[m][2]), a3 = h2_mul_u32(wh2[3], x_h2[m][3]);
        a0 = h2_fma_u32(wh2[4], x_h2[m][4], a0); a1 = h2_fma_u32(wh2[5], x_h2[m][5], a1); a2 = h2_fma_u32(wh2[6], x_h2[m][6], a2); a3 = h2_fma_u32(wh2[7], x_h2[m][7], a3);
        float2 f2 = __half22float2(__hadd2(__hadd2(*reinterpret_cast<const __half2*>(&a0), *reinterpret_cast<const __half2*>(&a1)), __hadd2(*reinterpret_cast<const __half2*>(&a2), *reinterpret_cast<const __half2*>(&a3))));
        acc[r][m] += (f2.x + f2.y) * (64.0f * xs_vec[m]);
      }
    }
  }
  for (int r = 0; r < ROWS_PER_WARP; ++r) for (int m = 0; m < M_VAL; ++m) { float v = acc[r][m]; for (int off = 16; off >= 1; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off); acc[r][m] = v; }
  if (lane == 0) for (int r = 0; r < ROWS_PER_WARP; ++r) { float bval = (bias_ptr != nullptr) ? __bfloat162float(__ldg(bias_ptr + row_base + r)) : 0.0f; for (int m = 0; m < M_VAL; ++m) out_bf16[m * size_t(shape_n) + row_base + r] = __float2bfloat16_rn(acc[r][m] + bval); }
}
template <int K_VAL, int ROWS_PER_WARP, int NUM_WARPS>
__global__ void __launch_bounds__(NUM_WARPS * 32, 4)
gemv_smem_bf16_k(const uint8_t* __restrict__ weight, const float* __restrict__ weight_scales, const __nv_bfloat16* __restrict__ x_bf16, __nv_bfloat16* __restrict__ out_bf16, const __nv_bfloat16* __restrict__ bias_ptr, int shape_n) {
  constexpr int K_BLOCKS = K_VAL / 128; __shared__ __nv_bfloat16 smem_x[K_VAL];
  for (int i = threadIdx.x * 8; i < K_VAL; i += NUM_WARPS * 32 * 8) *reinterpret_cast<uint4*>(smem_x + i) = *reinterpret_cast<const uint4*>(x_bf16 + i);
  __syncthreads();
  const int lane = threadIdx.x & 31, warp_id = threadIdx.x >> 5, row_base = (blockIdx.x * NUM_WARPS + warp_id) * ROWS_PER_WARP;
  if (row_base >= shape_n) return;
  const int sub_k = lane >> 3, lane_k = lane & 7; float acc[ROWS_PER_WARP];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;
  const float* ws_row = weight_scales + (row_base >> 7) * K_BLOCKS;
  for (int kb = sub_k; kb < K_BLOCKS; kb += 4) {
    const float ws = __ldg(ws_row + kb); const int k_off = kb * 128 + lane_k * 16;
    const uint4 xb0 = *reinterpret_cast<const uint4*>(smem_x + k_off), xb1 = *reinterpret_cast<const uint4*>(smem_x + k_off + 8);
    const auto *x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xb0), *x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xb1); float2 xf[8];
    for (int i = 0; i < 4; ++i) { xf[i] = __bfloat1622float2(x2_0[i]); xf[i + 4] = __bfloat1622float2(x2_1[i]); }
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      uint4 wr = ld_global_cs_u4(reinterpret_cast<const uint4*>(weight + (row_base + r) * size_t(K_VAL) + k_off)); const uint32_t wv[4] = {wr.x, wr.y, wr.z, wr.w}; float dot = 0.0f;
      for (int i = 0; i < 4; ++i) { uint32_t u0 = cvt_e4m3x2_to_f16x2(wv[i]), u1 = cvt_e4m3x2_to_f16x2(wv[i] >> 16); float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&u0)), wf1 = __half22float2(*reinterpret_cast<const __half2*>(&u1)); dot += wf0.x * xf[i*2].x + wf0.y * xf[i*2].y + wf1.x * xf[i*2+1].x + wf1.y * xf[i*2+1].y; }
      acc[r] += dot * ws;
    }
  }
  for (int r = 0; r < ROWS_PER_WARP; ++r) { float v = acc[r]; for (int off = 16; off >= 1; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off); acc[r] = v; }
  if (lane == 0) for (int r = 0; r < ROWS_PER_WARP; ++r) { float bval = (bias_ptr != nullptr) ? __bfloat162float(__ldg(bias_ptr + row_base + r)) : 0.0f; out_bf16[row_base + r] = __float2bfloat16_rn(acc[r] + bval); }
}
"""


def _resolve_include_dirs() -> Optional[tuple[str, str]]:
    global _CACHED_INCLUDE_DIRS, _INCLUDE_CHECKED
    if _INCLUDE_CHECKED:
        return _CACHED_INCLUDE_DIRS
    with _AVAILABILITY_LOCK:
        if _INCLUDE_CHECKED:
            return _CACHED_INCLUDE_DIRS
        dg_dir = cuda_inc = None
        try:
            import flashinfer
            cand = os.path.join(os.path.dirname(flashinfer.__file__), "data", "csrc", "nv_internal", "tensorrt_llm")
            dg_dir = cand if os.path.isfile(os.path.join(cand, "deep_gemm", "mma_utils.cuh")) else None
        except Exception:
            pass
        cands = ["/usr/local/cuda/include", "/usr/local/cuda-13.2/include", "/usr/local/cuda-13/include"]
        try:
            from torch.utils.cpp_extension import CUDA_HOME
            if CUDA_HOME:
                cands.insert(0, os.path.join(CUDA_HOME, "include"))
        except Exception:
            pass
        cuda_inc = next((inc for inc in cands if os.path.isfile(os.path.join(inc, "cuda_bf16.h"))), None)
        try:
            from cuda.bindings import driver as _drv, nvrtc as _nvrtc  # noqa: F401
            has_bindings = True
        except Exception:
            has_bindings = False
        _CACHED_INCLUDE_DIRS, _INCLUDE_CHECKED = ((dg_dir, cuda_inc) if (dg_dir and cuda_inc and has_bindings) else None), True
        return _CACHED_INCLUDE_DIRS


def _compile_and_load_kernels(
    cache_subdir: str, cu_name: bytes, src: str, anchor_lines: list[str], name_exprs: list[str],
    key: tuple, dev_idx: int, resolve_fn: Callable[[list[tuple[str, object]]], tuple], smem_target_idx: int, smem_bytes: int,
) -> tuple:
    cached = _LOADED_KERNEL_CACHE[key] if key in _LOADED_KERNEL_CACHE else None
    if cached is not None:
        return cached
    if (dirs := _resolve_include_dirs()) is None:
        raise RuntimeError(f"{cache_subdir} NVRTC headers are unavailable")
    dg_dir, cuda_inc = dirs
    from cuda.bindings import driver, nvrtc

    def _chk(res, msg):
        if res != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"{msg} failed: {res}")

    with _COMPILE_LOCK:
        cached = _LOADED_KERNEL_CACHE[key] if key in _LOADED_KERNEL_CACHE else None
        if cached is not None:
            return cached
        _chk(driver.cuInit(0)[0], "cuInit")
        err, maj, min_v = nvrtc.nvrtcVersion()
        ckey = (cache_subdir, key[1:], (maj, min_v) if err == nvrtc.nvrtcResult.NVRTC_SUCCESS else (0, 0))
        cubin = _CUBIN_MEM_CACHE[ckey] if ckey in _CUBIN_MEM_CACHE else None
        if cubin is None:
            h = hashlib.sha256(f"{ckey}:{dg_dir}:{src}".encode("utf-8")).hexdigest()[:32]
            cdir = os.path.join(os.path.realpath(tempfile.gettempdir()), f"rtp-llm-{os.getuid()}", cache_subdir)
            cpath = os.path.join(cdir, f"{h}.cubin")
            if os.path.isfile(cpath):
                try:
                    cubin = open(cpath, "rb").read() or None
                except OSError:
                    cubin = None
            if cubin is None:
                inst = f"{src}\n__global__ void _anchor() {{\n" + "\n".join(anchor_lines) + "\n}\n"
                opts = [b"-std=c++17", b"--gpu-architecture=sm_90a", b"-default-device", b"-D__FORCE_INCLUDE_CUDA_FP16_HPP_FROM_FP16_H__=1", b"-D__FORCE_INCLUDE_CUDA_BF16_HPP_FROM_BF16_H__=1", b"--diag-suppress=161,174,177,940", f"-I{dg_dir}".encode("utf-8"), f"-I{cuda_inc}".encode("utf-8")]
                err, prog = nvrtc.nvrtcCreateProgram(inst.encode("utf-8"), cu_name, 0, [], [])
                if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                    raise RuntimeError(f"nvrtcCreateProgram failed: {err}")
                try:
                    for expr in name_exprs:
                        nvrtc.nvrtcAddNameExpression(prog, expr.encode("utf-8"))
                    if (err := nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                        buf = bytearray(nvrtc.nvrtcGetProgramLogSize(prog)[1])
                        nvrtc.nvrtcGetProgramLog(prog, buf)
                        raise RuntimeError(f"NVRTC failed ({err}): {buf.decode(errors='replace')}")
                    buf = bytearray(nvrtc.nvrtcGetCUBINSize(prog)[1])
                    nvrtc.nvrtcGetCUBIN(prog, buf)
                    cubin = bytes(buf)
                finally:
                    nvrtc.nvrtcDestroyProgram(prog)
                try:
                    os.makedirs(cdir, exist_ok=True)
                    tmp = f"{cpath}.tmp.{os.getpid()}.{threading.get_ident()}"
                    open(tmp, "wb").write(cubin)
                    os.replace(tmp, cpath)
                except OSError:
                    pass
            _CUBIN_MEM_CACHE[ckey] = cubin
        with torch.cuda.device(dev_idx):
            err, lib = driver.cuLibraryLoadData(cubin, [], [], 0, [], [], 0)
            _chk(err, "cuLibraryLoadData")
            err, count = driver.cuLibraryGetKernelCount(lib)
            _chk(err, "cuLibraryGetKernelCount")
            err, kernels = driver.cuLibraryEnumerateKernels(count, lib)
            _chk(err, "cuLibraryEnumerateKernels")
            resolved = resolve_fn([((n.decode() if type(n) is bytes else n), driver.cuKernelGetFunction(k)[1]) for k in kernels for _, n in (driver.cuKernelGetName(k),)])
            if smem_bytes > 0:
                _chk(driver.cuFuncSetAttribute(resolved[smem_target_idx], driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes)[0], "cuFuncSetAttribute")
        return _LOADED_KERNEL_CACHE.setdefault(key, (lib, *resolved))


def _make_tma_2d(driver, dtype, addr: int, gmem_dim: list[int], stride_bytes: int, smem_dim: list[int], swizzle):
    err, tmap = driver.cuTensorMapEncodeTiled(
        dtype, 2, addr, [driver.cuuint64_t(x) for x in gmem_dim], [driver.cuuint64_t(stride_bytes)],
        [driver.cuuint32_t(x) for x in smem_dim], [driver.cuuint32_t(1), driver.cuuint32_t(1)],
        driver.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
        driver.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B, driver.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
    return tmap


def _launch_kernel_ex(driver, fn: object, grid: tuple[int, int, int], block: tuple[int, int, int], smem: int, stream: int, arg_ptrs: list[int], label: str) -> None:
    cfg = driver.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ, cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ, cfg.sharedMemBytes, cfg.hStream, cfg.attrs, cfg.numAttrs = (*grid, *block, smem, stream, [], 0)
    arr = (ctypes.c_void_p * len(arg_ptrs))(*arg_ptrs)
    if (err := driver.cuLaunchKernelEx(cfg, fn, ctypes.addressof(arr), 0)[0]) != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernelEx({label}) failed: {err}")


def is_sm90_smallm_splitk_available() -> bool:
    return bool(torch.cuda.is_available() and is_sm90() and _resolve_include_dirs() is not None)


def should_prefer_deepgemm_over_flashinfer(n: int, k: int, m: int, sm_count: int) -> bool:
    return sm_count == _H20_SM_COUNT and n == 3584 and k == 5120 and 41 <= m <= 64


def should_use_smallm_flashinfer_out(n: int, k: int, m: int, fi_threshold: int, *, is_bf16: bool) -> bool:
    return 0 < m < fi_threshold and not (n == 5120 and k == 1536 and not is_bf16 and m > 64)


_M1_GEMV_U4_PLANS: dict[tuple[int, int], Sm90SmallmPlan] = {
    (8704, 5120): Sm90SmallmPlan(kind="gemv_u4", rows_per_warp=4, num_warps=4, occ=8),
    (5120, 4352): Sm90SmallmPlan(kind="gemv_u4", rows_per_warp=2, num_warps=4, occ=4),
    (4096, 5120): Sm90SmallmPlan(kind="gemv_u4", rows_per_warp=2, num_warps=4, occ=8),
    (5120, 1536): Sm90SmallmPlan(kind="gemv_u4", rows_per_warp=2, num_warps=4, occ=4),
    (3584, 5120): Sm90SmallmPlan(kind="gemv_u4", rows_per_warp=2, num_warps=8, occ=4),
    (5120, 10240): Sm90SmallmPlan(kind="gemv_u4", rows_per_warp=2, num_warps=4, occ=8),
}

_SMALLM_SWAPAB_TABLE: dict[tuple[int, int], tuple[tuple[int, int, str, int, int, int, int, int, int], ...]] = {
    (8704, 5120): ((2,16,"mc1",128,16,1,8,1,1),(17,24,"mc1",128,24,1,8,1,1),(25,32,"mc1",128,32,1,8,1,1),(33,40,"mc1",128,40,1,8,1,1),(41,48,"mc1",64,48,1,6,1,2),(49,56,"mc1",64,56,1,6,1,2),(65,80,"mc1",128,40,2,6,1,1),(81,96,"mc1",128,48,2,6,1,1),(129,144,"mc1",128,48,3,6,1,1),(145,160,"mc1",128,40,4,5,1,1)),
    (5120, 4352): ((25,32,"mc1",64,32,1,6,1,2),(33,40,"streamk",128,40,1,6,1,1),(65,80,"streamk",128,40,2,6,1,1),(129,144,"streamk",128,48,3,6,1,1),(145,160,"streamk",128,40,4,5,1,1)),
    (4096, 5120): ((2,16,"mc1",64,16,1,8,1,1),(17,24,"mc1",64,24,1,8,1,1),(32,32,"mc1",64,32,1,8,1,1),(33,40,"mc1",64,40,1,8,1,1),(41,48,"mc1",64,48,1,8,1,1),(65,80,"mc1",128,40,2,6,2,1)),
    (5120, 1536): ((3,16,"mc1",64,16,1,6,1,2),(17,24,"mc1",64,24,1,6,1,2),(25,32,"mc1",64,32,1,6,1,2)),
    (3584, 5120): ((2,16,"mc1",64,16,1,8,1,1),(17,24,"mc1",64,24,1,8,1,1),(32,32,"mc1",64,32,1,8,1,1),(33,40,"mc1",64,40,1,8,1,1)),
    (5120, 10240): ((17,24,"mc1",64,24,1,6,2,2),(25,32,"streamk",128,32,1,6,1,1),(33,40,"streamk",128,40,1,6,1,1),(41,48,"streamk",128,48,1,6,1,1),(49,56,"streamk",128,56,1,6,1,1),(65,80,"streamk",128,40,2,6,1,1),(81,96,"streamk",128,48,2,6,1,1),(97,112,"streamk",128,56,2,6,1,1),(129,144,"streamk",128,48,3,6,1,1),(145,160,"streamk",128,40,4,5,1,1)),
}


def select_sm90_smallm_plan(n: int, k: int, m: int, sm_count: int, *, is_bf16: bool, has_out: bool = False) -> Optional[Sm90SmallmPlan]:
    if sm_count != _H20_SM_COUNT or m <= 0 or m > 160 or n >= 32768 or n % 128 != 0 or k % 128 != 0:
        return None
    if m == 1:
        if n == 5120 and k == 1536 and is_bf16:
            return Sm90SmallmPlan(kind="gemv_bf16", rows_per_warp=4, num_warps=4, occ=4)
        return _M1_GEMV_U4_PLANS[(n, k)] if (n, k) in _M1_GEMV_U4_PLANS else None
    if n == 4096 and k == 5120 and m == 3 and is_bf16 and not has_out:
        return None
    for lo, hi, kind, bm, bn, mp, stages, split_k, max_ctas in (
        _SMALLM_SWAPAB_TABLE[(n, k)] if (n, k) in _SMALLM_SWAPAB_TABLE else ()
    ):
        if lo <= m <= hi:
            return Sm90SmallmPlan(kind=kind, bm=bm, bn=bn, mp=mp, stages=stages, split_k=split_k, max_ctas_per_sm=max_ctas)
    return None


def _swapab_smem_bytes(k: int, plan: Sm90SmallmPlan) -> int:
    sb_pass = ((plan.bn * 4 + 127) // 128) * 128
    return plan.bn * plan.bm * 2 + plan.stages * (plan.bm * 128 + plan.mp * plan.bn * 128 + plan.mp * sb_pass) + (((k // 128) * 4 + 7) // 8) * 8 + plan.stages * 16


def _get_loaded_kernels(device: torch.device, n: int, k: int, plan: Sm90SmallmPlan) -> tuple[object, Optional[object], int]:
    dev_idx = 0 if device.index is None else int(device.index)
    if plan.kind == "gemv_u4":
        main_sp, red_sp, smem = f"gemv_u4_occ_kernel<1, {k}, {plan.rows_per_warp}, {plan.num_warps}, {plan.occ}>", None, 0
    elif plan.kind == "gemv_bf16":
        main_sp, red_sp, smem = f"gemv_smem_bf16_k<{k}, {plan.rows_per_warp}, {plan.num_warps}>", None, 0
    elif plan.kind == "mc1":
        main_sp = f"swapab_mc1_kernel<{n}, {k}, {plan.bm}, {plan.bn}, {plan.mp}, {plan.stages}, {plan.split_k}, {plan.max_ctas_per_sm}>"
        red_sp, smem = (f"splitk_reduce_bf16_k<{plan.split_k}>" if plan.split_k > 1 else None), _swapab_smem_bytes(k, plan)
    elif plan.kind == "streamk":
        main_sp, red_sp, smem = f"streamk_swapab_opt_kernel<{n}, {k}, {plan.bm}, {plan.bn}, {plan.mp}, {plan.stages}, {plan.max_ctas_per_sm}>", None, _swapab_smem_bytes(k, plan)
    else:
        raise ValueError(f"Unsupported plan kind: {plan.kind}")
    prefix = main_sp.split("<", 1)[0]
    anchors = [f"  void* p0 = (void*)&{main_sp};"] + ([f"  void* p1 = (void*)&{red_sp};"] if red_sp else [])
    exprs = [main_sp] + ([red_sp] if red_sp else [])

    def _resolve(named_fns: list[tuple[str, object]]) -> tuple:
        main_fn = next((fn for s, fn in named_fns if prefix in s and "_anchor" not in s), None)
        red_fn = next((fn for s, fn in named_fns if red_sp and "splitk_reduce_bf16_k" in s), None) if red_sp else None
        if main_fn is None or (red_sp and red_fn is None):
            raise RuntimeError(f"Failed to resolve compiled kernels for {main_sp}, {red_sp}")
        return main_fn, red_fn

    entry = _compile_and_load_kernels("sm90_smallm_splitk", b"smallm_splitk.cu", _SMALLM_CUDA_SRC, anchors, exprs, ("smallm", dev_idx, main_sp, red_sp, smem, _KERNEL_CACHE_VERSION), dev_idx, _resolve, 0, smem)
    return entry[1], entry[2], smem


def _get_sm_count(device: torch.device) -> int:
    dev_idx = 0 if device.index is None else int(device.index)
    sm_count = _SM_COUNTS_BY_DEVICE[dev_idx] if dev_idx in _SM_COUNTS_BY_DEVICE else None
    if sm_count is None:
        with _WORKSPACE_LOCK:
            sm_count = _SM_COUNTS_BY_DEVICE.setdefault(dev_idx, int(torch.cuda.get_device_properties(dev_idx).multi_processor_count))
    return sm_count


def _ensure_workspace(device: torch.device, stream: int, needed_bf16: int = 0, needed_sk: int = 0, needed_sem: int = 0) -> dict[str, torch.Tensor]:
    dev_idx, key = (0 if device.index is None else int(device.index)), (0 if device.index is None else int(device.index), int(stream))
    with _WORKSPACE_LOCK:
        ws = _WORKSPACES_BY_DEVICE[key] if key in _WORKSPACES_BY_DEVICE else None
        if ws is None:
            if torch.cuda.is_current_stream_capturing():
                if (ws := next((v for (d, _), v in _WORKSPACES_BY_DEVICE.items() if d == dev_idx), None)) is None:
                    raise RuntimeError("SM90 small-M Split-K workspace must be warmed up before CUDA graph capture")
            else:
                sm_count = _get_sm_count(device)
                ws = _WORKSPACES_BY_DEVICE.setdefault(key, {
                    "partial_bf16": torch.empty((2 * 160 * 8704,), dtype=torch.bfloat16, device=device),
                    "partial_sk": torch.empty((2 * sm_count * 4 * 2 * 8 * 128 * 4,), dtype=torch.float32, device=device),
                    "sem_buf": torch.zeros((max(512, sm_count),), dtype=torch.uint32, device=device),
                })
        for name, needed, dtype, zero in (("partial_bf16", needed_bf16, torch.bfloat16, False), ("partial_sk", needed_sk, torch.float32, False), ("sem_buf", needed_sem, torch.uint32, True)):
            if needed > 0 and ws[name].numel() < needed:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(f"SM90 small-M {name} cannot reallocate during CUDA graph capture")
                _RETIRED_WORKSPACES.append(ws[name])
                ws[name] = (torch.zeros if zero else torch.empty)((needed,), dtype=dtype, device=device)
        return ws


def run_sm90_smallm_gemv_bf16(weight: torch.Tensor, weight_scales: torch.Tensor, input_bf16: torch.Tensor, output: torch.Tensor, plan: Sm90SmallmPlan, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    from cuda.bindings import driver
    n, k = weight.shape
    main_fn, _, _ = _get_loaded_kernels(weight.device, n, k, plan)
    args = [ctypes.c_void_p(weight.data_ptr()), ctypes.c_void_p(weight_scales.data_ptr()), ctypes.c_void_p(input_bf16.data_ptr()), ctypes.c_void_p(output.data_ptr()), ctypes.c_void_p(0 if bias is None else bias.data_ptr()), ctypes.c_int(n)]
    _launch_kernel_ex(driver, main_fn, (n // (plan.rows_per_warp * plan.num_warps), 1, 1), (plan.num_warps * 32, 1, 1), 0, torch.cuda.current_stream(weight.device).cuda_stream, [ctypes.addressof(a) for a in args], "gemv_smem_bf16")
    return output


def run_sm90_smallm_fp8(weight: torch.Tensor, weight_scales: torch.Tensor, input_fp8: torch.Tensor, input_scales: torch.Tensor, output: torch.Tensor, plan: Sm90SmallmPlan, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    from cuda.bindings import driver
    m, (n, k) = input_fp8.shape[0], weight.shape
    main_fn, red_fn, smem_bytes = _get_loaded_kernels(weight.device, n, k, plan)
    stream, bias_ptr = torch.cuda.current_stream(weight.device).cuda_stream, (0 if bias is None else bias.data_ptr())
    if plan.kind == "gemv_u4":
        args = [ctypes.c_void_p(weight.data_ptr()), ctypes.c_void_p(weight_scales.data_ptr()), ctypes.c_void_p(input_fp8.data_ptr()), ctypes.c_void_p(input_scales.data_ptr()), ctypes.c_void_p(output.data_ptr()), ctypes.c_void_p(bias_ptr), ctypes.c_int(n), ctypes.c_int(input_scales.stride(0)), ctypes.c_int(input_scales.stride(1))]
        _launch_kernel_ex(driver, main_fn, (n // (plan.rows_per_warp * plan.num_warps), 1, 1), (plan.num_warps * 32, 1, 1), 0, stream, [ctypes.addressof(a) for a in args], "gemv_u4")
        return output
    am, block_threads = input_scales.stride(1), (128 if plan.bm == 64 else 256) + 128
    tma_a = _make_tma_2d(driver, driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8, weight.data_ptr(), [k, n], k, [128, plan.bm], driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B)
    tma_b = _make_tma_2d(driver, driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8, input_fp8.data_ptr(), [k, m], k, [128, plan.bn], driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B)
    tma_sb = _make_tma_2d(driver, driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32, input_scales.data_ptr(), [am, k // 128], am * 4, [plan.bn, 1], driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE)
    pws, pb = ctypes.c_void_p(weight_scales.data_ptr()), ctypes.c_void_p(bias_ptr)
    if plan.kind == "mc1":
        m_stride = max(m, plan.mp * plan.bn)
        dst_ptr, dst_m_dim = (output.data_ptr(), m) if plan.split_k == 1 else (_ensure_workspace(weight.device, stream, needed_bf16=plan.split_k * m_stride * n)["partial_bf16"].data_ptr(), plan.split_k * m_stride)
        tma_d = _make_tma_2d(driver, driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst_ptr, [n, dst_m_dim], n * 2, [plan.bm, min(plan.bn, m)], driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE)
        pms = ctypes.c_uint32(m_stride)
        _launch_kernel_ex(driver, main_fn, (n // plan.bm, plan.split_k, 1), (block_threads, 1, 1), smem_bytes, stream, [ctypes.addressof(pws), ctypes.addressof(pb), tma_a.getPtr(), tma_b.getPtr(), tma_sb.getPtr(), tma_d.getPtr(), ctypes.addressof(pms)], "swapab_mc1")
        if plan.split_k > 1:
            assert red_fn is not None
            pp, po, pm_v, pn_v, pms_v = ctypes.c_void_p(dst_ptr), ctypes.c_void_p(output.data_ptr()), ctypes.c_uint32(m), ctypes.c_uint32(n), ctypes.c_uint32(m_stride)
            _launch_kernel_ex(driver, red_fn, ((n + 2047) // 2048, m, 1), (256, 1, 1), 0, stream, [ctypes.addressof(pp), ctypes.addressof(po), ctypes.addressof(pb), ctypes.addressof(pm_v), ctypes.addressof(pn_v), ctypes.addressof(pms_v)], "splitk_reduce_bf16_k")
        return output
    if plan.kind == "streamk":
        if (n // plan.bm) > (sm_count := _get_sm_count(weight.device)):
            raise RuntimeError(f"Stream-K slot limit exceeded for n={n}, bm={plan.bm}, SMs={sm_count}")
        ws = _ensure_workspace(weight.device, stream, needed_sk=2 * sm_count * plan.mp * (1 if plan.bm == 64 else 2) * (plan.bn // 8) * 128 * 4, needed_sem=n // plan.bm)
        tma_d = _make_tma_2d(driver, driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, output.data_ptr(), [n, m], n * 2, [plan.bm, min(plan.bn, m)], driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE)
        pp_sk, psem = ctypes.c_void_p(ws["partial_sk"].data_ptr()), ctypes.c_void_p(ws["sem_buf"].data_ptr())
        _launch_kernel_ex(driver, main_fn, (sm_count, 1, 1), (block_threads, 1, 1), smem_bytes, stream, [ctypes.addressof(pp_sk), ctypes.addressof(psem), ctypes.addressof(pws), ctypes.addressof(pb), tma_a.getPtr(), tma_b.getPtr(), tma_sb.getPtr(), tma_d.getPtr()], "streamk_swapab")
        return output
    raise ValueError(f"Unsupported plan kind: {plan.kind}")


def _valid_fp32_scales(s: Optional[torch.Tensor], m: int, k: int, needs_tma: bool) -> bool:
    return bool(torch.is_tensor(s) and s.is_cuda and s.dim() == 2 and s.dtype == torch.float32 and s.shape == (m, k // 128) and s.data_ptr() % 16 == 0 and (not needs_tma or (s.stride(0) == 1 and s.stride(1) >= m and (s.stride(1) * 4) % 16 == 0)))


def _valid_smallm_weights(w: torch.Tensor, ws: torch.Tensor, bias: Optional[torch.Tensor], n: int, k: int) -> bool:
    return bool(torch.is_tensor(w) and w.is_cuda and w.dtype == torch.float8_e4m3fn and w.shape == (n, k) and w.is_contiguous() and w.data_ptr() % 16 == 0 and torch.is_tensor(ws) and ws.is_cuda and ws.dtype == torch.float32 and ws.shape == (n // 128, k // 128) and ws.is_contiguous() and ws.data_ptr() % 16 == 0 and (bias is None or (torch.is_tensor(bias) and bias.is_cuda and bias.dtype == torch.bfloat16 and bias.is_contiguous() and bias.numel() == n and bias.data_ptr() % 16 == 0)))


def try_forward_sm90_smallm(linear, input: torch.Tensor, out: Optional[torch.Tensor], input_scales: Optional[torch.Tensor], dummy_ws_fn: Callable[[torch.device], torch.Tensor]) -> Optional[torch.Tensor]:
    if linear.scale_ue8m0 or not is_sm90() or not torch.is_tensor(input) or not input.is_cuda or input.dim() != 2 or not input.is_contiguous() or input.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return None
    (m, k), n, dg = input.shape, linear.N, linear._deepgemm_linear
    if dg is None or m <= 0 or m > 160 or k != linear.K or n <= 0 or n >= 32768 or n % 128 != 0 or k % 128 != 0:
        return None
    if (sm_count := linear._smallm_sm_count) is None:
        sm_count = linear._smallm_sm_count = _get_sm_count(input.device)
    scales_arg = input_scales if input_scales is not None else linear.input_scales
    if should_prefer_deepgemm_over_flashinfer(n, k, m, sm_count):
        return dg.forward_quantized(input, scales_arg, out=out) if (input.dtype == torch.float8_e4m3fn and scales_arg is not None) else dg(input, out=out, input_scales=scales_arg)
    if is_sm90_smallm_splitk_available() and (plan := select_sm90_smallm_plan(n, k, m, sm_count, is_bf16=(input.dtype == torch.bfloat16), has_out=(out is not None))) is not None and _valid_smallm_weights(linear.weight, linear.weight_scales, linear.bias, n, k):
        if (output := dg._prepare_output(input, m, out)).data_ptr() % 16 == 0:
            if plan.kind == "gemv_bf16" and input.dtype == torch.bfloat16 and input.data_ptr() % 16 == 0:
                return run_sm90_smallm_gemv_bf16(weight=linear.weight, weight_scales=linear.weight_scales, input_bf16=input, output=output, plan=plan, bias=linear.bias)
            x_fp8, x_s = sgl_per_token_group_quant_fp8(input, group_size=128, eps=1e-4, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=False) if input.dtype == torch.bfloat16 else (input, scales_arg)
            if x_fp8.is_contiguous() and x_fp8.data_ptr() % 16 == 0 and _valid_fp32_scales(x_s, m, k, plan.needs_tma_scales):
                return run_sm90_smallm_fp8(weight=linear.weight, weight_scales=linear.weight_scales, input_fp8=x_fp8, input_scales=x_s, output=output, plan=plan, bias=linear.bias)
    fi = linear._flashinfer_linear
    if out is not None and fi is not None and fi._fi_runner is not None and should_use_smallm_flashinfer_out(n, k, m, linear._flashinfer_m_threshold, is_bf16=(input.dtype == torch.bfloat16)):
        fi_w, fi_ws = fi.weight, fi.weight_scales
        if torch.is_tensor(fi_w) and torch.is_tensor(fi_ws) and fi_w.dtype == torch.float8_e4m3fn and fi_ws.dtype == torch.float32:
            x_fp8, x_s = sgl_per_token_group_quant_fp8(input, group_size=128, eps=1e-4, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=False) if input.dtype == torch.bfloat16 else (input, scales_arg)
            if x_fp8.is_contiguous() and x_fp8.data_ptr() % 16 == 0 and _valid_fp32_scales(x_s, m, k, True) and (output := dg._prepare_output(input, m, out)).data_ptr() % 16 == 0:
                fi._fi_runner.configure_workspace(dummy_ws_fn(x_fp8.device))
                fi._fi_runner.run_gemm(x_fp8, fi_w, output, x_s, fi_ws)
                if linear.bias is not None:
                    output.add_(linear.bias.to(output.dtype))
                return output
    return None
