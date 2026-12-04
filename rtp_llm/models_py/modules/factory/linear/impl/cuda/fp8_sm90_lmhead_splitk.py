"""SM90 TMA+WGMMA SwapAB tail-split FP8 GEMM for tall-N LM heads."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Optional

import torch

from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_sm90_smallm_splitk import (
    _COMMON_CUDA_HDR,
    _compile_and_load_kernels,
    _launch_kernel_ex,
    _make_tma_2d,
    _resolve_include_dirs,
    _valid_fp32_scales,
    _valid_smallm_weights,
)
from rtp_llm.models_py.utils.arch import is_sm90

_KERNEL_CACHE_VERSION = "v1"
_MAX_SM90_SHARED_MEM_BYTES = 232448
_DEFAULT_TMA_REGS = 40
_DEFAULT_MATH_REGS = 232
_SINGLE_CHUNK_MAX_M = 120
_TWO_CHUNK_MIN_M = 129
_TWO_CHUNK_MAX_M = 240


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


_LMHEAD_CUDA_SRC = _COMMON_CUDA_HDR + r"""
template <uint32_t SHAPE_M, uint32_t SHAPE_K, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumStages, uint32_t kMainBlocks, uint32_t kTailSplit, int TMA_REGS, int MATH_REGS>
__global__ void __launch_bounds__(384, 1)
swapab_tail_split_kernel(__nv_bfloat16* gmem_d, __nv_bfloat16* gmem_tail_partial, const float* __restrict__ scales_a, const __nv_bfloat16* __restrict__ bias_ptr, const __grid_constant__ CUtensorMap tensor_map_a, const __grid_constant__ CUtensorMap tensor_map_b, const __grid_constant__ CUtensorMap tensor_map_scales_b, const __grid_constant__ CUtensorMap tensor_map_d, const __grid_constant__ CUtensorMap tensor_map_tail, uint32_t shape_n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr uint32_t BLOCK_K = 128, K_BLOCKS = SHAPE_K / BLOCK_K, kNumMBlocks = SHAPE_M / BLOCK_M, kTailOrig = kNumMBlocks - kMainBlocks, kTailTasks = kTailOrig * kTailSplit;
  constexpr uint32_t kKPerSplit = K_BLOCKS / kTailSplit, kNumIters = K_BLOCKS / kNumStages, kTailFull = kKPerSplit / kNumStages, kTailRem = kKPerSplit % kNumStages, kNumMathThreads = 256;
  using WGMMA = typename FP8MMASelector<BLOCK_N>::type; using Barrier = cutlass::arch::ClusterTransactionBarrier;
  constexpr uint32_t kGroups = WGMMA::kNumAccum / 4u, SMEM_D_SIZE = BLOCK_N * BLOCK_M * sizeof(__nv_bfloat16), SMEM_A_SIZE = BLOCK_M * BLOCK_K * sizeof(__nv_fp8_e4m3), SMEM_B_SIZE = BLOCK_N * BLOCK_K * sizeof(__nv_fp8_e4m3);
  constexpr uint32_t SMEM_SB_PAD = ((BLOCK_N * sizeof(float) + 127u) / 128u) * 128u, SMEM_PIPE_A = kNumStages * SMEM_A_SIZE, SMEM_PIPE_B = kNumStages * SMEM_B_SIZE, SMEM_SA_SIZE = (((K_BLOCKS * sizeof(float)) + sizeof(Barrier) - 1) / sizeof(Barrier)) * sizeof(Barrier);
  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0), lane_idx = get_lane_id();
  if (threadIdx.x == kNumMathThreads) { cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_a)); cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_b)); cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_scales_b)); cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d)); cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_tail)); }
  __syncwarp();
  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto smem_d = reinterpret_cast<__nv_bfloat16*>(smem_buffer); uint8_t* pipe_base = smem_buffer + SMEM_D_SIZE;
  float* smem_scales_a = reinterpret_cast<float*>(pipe_base + SMEM_PIPE_A + SMEM_PIPE_B + kNumStages * SMEM_SB_PAD);
  Barrier* bar = reinterpret_cast<Barrier*>(reinterpret_cast<uint8_t*>(smem_scales_a) + SMEM_SA_SIZE);
  swapab_init_barriers<kNumStages, kNumMathThreads>(bar);
  if (threadIdx.x >= kNumMathThreads) {
    cutlass::arch::warpgroup_reg_dealloc<TMA_REGS>();
    if (threadIdx.x == kNumMathThreads) {
      uint32_t iter_base = 0;
      auto issue = [&](uint32_t s, uint32_t ph, uint32_t kb, uint32_t mb) { swapab_tma_issue<BLOCK_M, BLOCK_N, BLOCK_K, 1, SMEM_A_SIZE, SMEM_B_SIZE, SMEM_B_SIZE, SMEM_SB_PAD, SMEM_SB_PAD, SMEM_PIPE_A, SMEM_PIPE_B>(bar, kNumStages, pipe_base, tensor_map_a, tensor_map_b, tensor_map_scales_b, s, ph, kb, mb * BLOCK_M); };
      for (uint32_t mb = blockIdx.x; mb < kMainBlocks; mb += gridDim.x) for (uint32_t ki = 0; ki < kNumIters; ++ki, ++iter_base) for (uint32_t s = 0; s < kNumStages; ++s) issue(s, (iter_base + 1u) & 1u, ki * kNumStages + s, mb);
      if (blockIdx.x < kTailTasks) {
        uint32_t split_idx = blockIdx.x / kTailOrig, mb = kMainBlocks + (blockIdx.x - split_idx * kTailOrig), ks = split_idx * kKPerSplit;
        for (uint32_t ki = 0; ki < kTailFull; ++ki, ++iter_base) for (uint32_t s = 0; s < kNumStages; ++s) issue(s, (iter_base + 1u) & 1u, ks + ki * kNumStages + s, mb);
        if constexpr (kTailRem > 0) { uint32_t ph = (iter_base + 1u) & 1u; for (uint32_t s = 0; s < kTailRem; ++s) issue(s, ph, ks + kTailFull * kNumStages + s, mb); ++iter_base; }
      }
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<MATH_REGS>();
    const uint32_t wg = __shfl_sync(0xffffffff, threadIdx.x / 128, 0), s_off = (lane_idx % 4) * 2; uint32_t iter_base = 0;
    auto run_s = [&](uint32_t s, uint32_t ph, uint32_t kb, float (&accum)[WGMMA::kNumAccum], float (&fa)[WGMMA::kNumAccum]) {
      float sa0 = ld_shared(smem_scales_a + kb); bar[s].wait(ph);
      swapab_wgmma_step<WGMMA, BLOCK_K, kGroups>(reinterpret_cast<const __nv_fp8_e4m3*>(pipe_base + s * SMEM_A_SIZE), reinterpret_cast<const __nv_fp8_e4m3*>(pipe_base + SMEM_PIPE_A + s * SMEM_B_SIZE), reinterpret_cast<const float*>(pipe_base + SMEM_PIPE_A + SMEM_PIPE_B + s * SMEM_SB_PAD), sa0, s_off, wg, accum, fa);
      if (lane_idx == 0) bar[kNumStages + s].arrive();
    };
    auto load_sa = [&](uint32_t mb) { if (threadIdx.x >= 32) for (uint32_t i = threadIdx.x - 32; i < K_BLOCKS; i += (kNumMathThreads - 32)) st_shared(smem_scales_a + i, __ldg(scales_a + mb * K_BLOCKS + i)); cutlass::arch::NamedBarrier(kNumMathThreads, 0).sync(); };
    for (uint32_t mb = blockIdx.x; mb < kMainBlocks; mb += gridDim.x) {
      load_sa(mb); float accum[WGMMA::kNumAccum], fa[WGMMA::kNumAccum] = {0.0f};
      for (uint32_t ki = 0; ki < kNumIters; ++ki, ++iter_base) for (uint32_t s = 0; s < kNumStages; ++s) run_s(s, iter_base & 1u, ki * kNumStages + s, accum, fa);
      if (bias_ptr != nullptr) { uint32_t nr = mb * BLOCK_M + warp_idx * 16u + (lane_idx >> 2); float b0 = __bfloat162float(__ldg(bias_ptr + nr)), b1 = __bfloat162float(__ldg(bias_ptr + nr + 8u)); for (int i = 0; i < kGroups; ++i) { fa[i*4+0]+=b0; fa[i*4+1]+=b0; fa[i*4+2]+=b1; fa[i*4+3]+=b1; } }
      swapab_store_tile<WGMMA, BLOCK_M, kNumMathThreads, 0>(fa, smem_d, &tensor_map_d, mb * BLOCK_M, 0, warp_idx, lane_idx); __syncwarp();
    }
    if (blockIdx.x < kTailTasks) {
      uint32_t split_idx = blockIdx.x / kTailOrig, tloc = blockIdx.x - split_idx * kTailOrig, ks = split_idx * kKPerSplit;
      load_sa(kMainBlocks + tloc); float accum[WGMMA::kNumAccum], fa[WGMMA::kNumAccum] = {0.0f};
      for (uint32_t ki = 0; ki < kTailFull; ++ki, ++iter_base) for (uint32_t s = 0; s < kNumStages; ++s) run_s(s, iter_base & 1u, ks + ki * kNumStages + s, accum, fa);
      if constexpr (kTailRem > 0) { uint32_t ph = iter_base & 1u; for (uint32_t s = 0; s < kTailRem; ++s) run_s(s, ph, ks + kTailFull * kNumStages + s, accum, fa); ++iter_base; }
      swapab_store_tile<WGMMA, BLOCK_M, kNumMathThreads, 0>(fa, smem_d, &tensor_map_tail, tloc * BLOCK_M, split_idx * shape_n, warp_idx, lane_idx); __syncwarp();
    }
  }
#endif
}
template <uint32_t kTailSplit>
__global__ void tail_reduce_bf16_k(const __nv_bfloat16* __restrict__ tail, __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ bias_ptr, uint32_t shape_m, uint32_t out_n, uint32_t tail_cols, uint32_t col_offset) {
  uint32_t row = blockIdx.y, col = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
  if (row < shape_m && col + 7u < tail_cols) bf16_split_reduce_vec8<kTailSplit>(tail + row * tail_cols + col, static_cast<uint64_t>(shape_m) * tail_cols, out + row * out_n + col_offset + col, bias_ptr != nullptr ? bias_ptr + col_offset + col : nullptr);
}
"""


def is_sm90_lmhead_splitk_available() -> bool:
    return bool(torch.cuda.is_available() and is_sm90() and _resolve_include_dirs() is not None)


def _shared_mem_bytes(k_blocks: int, num_stages: int, bn: int) -> int:
    return bn * 128 * 2 + num_stages * (128 * 128 + bn * 128 + ((bn * 4 + 127) // 128) * 128) + ((k_blocks * 4 + 7) // 8) * 8 + num_stages * 16


def _select_num_stages(k_blocks: int, bn: int) -> Optional[int]:
    return next((st for st in (8, 6, 5, 4) if k_blocks % st == 0 and _shared_mem_bytes(k_blocks, st, bn) <= _MAX_SM90_SHARED_MEM_BYTES), None)


def select_sm90_tail_split_config(n: int, k: int, sm_count: int) -> Optional[Sm90TailSplitConfig]:
    if n < 32768 or n % 128 != 0 or k % 128 != 0 or sm_count <= 0:
        return None
    n_blocks, k_blocks = n // 128, k // 128
    rem = n_blocks % sm_count
    main_blocks = n_blocks - rem
    if rem == 0 or main_blocks <= 0:
        return None
    tail_split = next((c for c in (4, 3, 2) if rem * c <= sm_count and k_blocks % c == 0), 0)
    if tail_split == 0 or _select_num_stages(k_blocks, 32) is None or _select_num_stages(k_blocks, 120) is None:
        return None
    return Sm90TailSplitConfig(n=n, k=k, sm_count=sm_count, main_blocks=main_blocks, tail_blocks=rem, tail_split=tail_split, k_per_split=k_blocks // tail_split, tail_cols=rem * 128, col_offset=main_blocks * 128)


def is_winning_lmhead_splitk_m(m: int) -> bool:
    return 0 < m <= _TWO_CHUNK_MAX_M and (m <= 56 or 65 <= m <= _SINGLE_CHUNK_MAX_M or _TWO_CHUNK_MIN_M <= m <= _TWO_CHUNK_MAX_M)


def _get_loaded_kernels(device: torch.device, cfg: Sm90TailSplitConfig, bn: int, st: int, smem_bytes: int) -> tuple[object, object]:
    dev_idx = 0 if device.index is None else int(device.index)
    anchors = [f"  void* p0 = (void*)&swapab_tail_split_kernel<{cfg.n}, {cfg.k}, 128, {bn}, {st}, {cfg.main_blocks}, {cfg.tail_split}, {_DEFAULT_TMA_REGS}, {_DEFAULT_MATH_REGS}>;", f"  void* p1 = (void*)&tail_reduce_bf16_k<{cfg.tail_split}>;"]
    def _resolve(named_fns: list[tuple[str, object]]) -> tuple:
        g, r = next((fn for s, fn in named_fns if "swapab_tail_split_kernel" in s), None), next((fn for s, fn in named_fns if "tail_reduce_bf16_k" in s), None)
        if g is None or r is None:
            raise RuntimeError("Failed to resolve compiled tail-split kernels")
        return g, r
    entry = _compile_and_load_kernels("sm90_lmhead_splitk", b"lmhead_splitk.cu", _LMHEAD_CUDA_SRC, anchors, [], ("lmhead", dev_idx, cfg.n, cfg.k, bn, st, cfg.main_blocks, cfg.tail_split, _KERNEL_CACHE_VERSION), dev_idx, _resolve, 0, smem_bytes)
    return entry[1], entry[2]


def run_sm90_lmhead_splitk(weight: torch.Tensor, weight_scales: torch.Tensor, input_fp8: torch.Tensor, input_scales: torch.Tensor, output: torch.Tensor, cfg: Sm90TailSplitConfig, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    from cuda.bindings import driver
    m, k_blocks = input_fp8.shape[0], cfg.k // 128
    chunks = ((0, m),) if m <= _SINGLE_CHUNK_MAX_M else ((0, ((m // 2 + 7) // 8) * 8), (((m // 2 + 7) // 8) * 8, m - ((m // 2 + 7) // 8) * 8))
    tail_ws = torch.empty(cfg.tail_split * max(cm for _, cm in chunks) * cfg.tail_cols, dtype=torch.bfloat16, device=output.device)
    tma_a = _make_tma_2d(driver, driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8, weight.data_ptr(), [cfg.k, cfg.n], cfg.k, [128, 128], driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B)
    stream, am, pws, pb = torch.cuda.current_stream(weight.device).cuda_stream, input_scales.stride(1), ctypes.c_void_p(weight_scales.data_ptr()), ctypes.c_void_p(0 if bias is None else bias.data_ptr())
    for m_offset, chunk_m in chunks:
        bn = max(16, ((chunk_m + 7) // 8) * 8)
        if (st := _select_num_stages(k_blocks, bn)) is None:
            raise RuntimeError(f"No valid stage count for N={cfg.n}, K={cfg.k}, bn={bn}")
        smem_bytes = _shared_mem_bytes(k_blocks, st, bn)
        gemm_fn, red_fn = _get_loaded_kernels(weight.device, cfg, bn, st, smem_bytes)
        in_c, out_c, tbuf = input_fp8[m_offset : m_offset + chunk_m], output[m_offset : m_offset + chunk_m], tail_ws[: cfg.tail_split * chunk_m * cfg.tail_cols]
        tma_b = _make_tma_2d(driver, driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8, in_c.data_ptr(), [cfg.k, chunk_m], cfg.k, [128, bn], driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B)
        tma_sb = _make_tma_2d(driver, driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32, input_scales.data_ptr() + m_offset * 4, [chunk_m, k_blocks], am * 4, [bn, 1], driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE)
        tma_d = _make_tma_2d(driver, driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, out_c.data_ptr(), [cfg.n, chunk_m], cfg.n * 2, [128, min(bn, chunk_m)], driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE)
        tma_tail = _make_tma_2d(driver, driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, tbuf.data_ptr(), [cfg.tail_cols, cfg.tail_split * chunk_m], cfg.tail_cols * 2, [128, min(bn, chunk_m)], driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE)
        pd, pt, pm, p_n, p_tc, p_co = ctypes.c_void_p(out_c.data_ptr()), ctypes.c_void_p(tbuf.data_ptr()), ctypes.c_uint32(chunk_m), ctypes.c_uint32(cfg.n), ctypes.c_uint32(cfg.tail_cols), ctypes.c_uint32(cfg.col_offset)
        _launch_kernel_ex(driver, gemm_fn, (cfg.sm_count, 1, 1), (384, 1, 1), smem_bytes, stream, [ctypes.addressof(pd), ctypes.addressof(pt), ctypes.addressof(pws), ctypes.addressof(pb), tma_a.getPtr(), tma_b.getPtr(), tma_sb.getPtr(), tma_d.getPtr(), tma_tail.getPtr(), ctypes.addressof(pm)], "swapab_tail_split")
        _launch_kernel_ex(driver, red_fn, ((cfg.tail_cols + 2047) // 2048, chunk_m, 1), (256, 1, 1), 0, stream, [ctypes.addressof(pt), ctypes.addressof(pd), ctypes.addressof(pb), ctypes.addressof(pm), ctypes.addressof(p_n), ctypes.addressof(p_tc), ctypes.addressof(p_co)], "tail_reduce_bf16_k")
    return output


def init_sm90_lmhead_splitk_config(weight: torch.Tensor, weight_scales: torch.Tensor, n: int, k: int, scale_ue8m0: bool) -> Optional[Sm90TailSplitConfig]:
    if scale_ue8m0 or not _valid_smallm_weights(weight, weight_scales, None, n, k) or not is_sm90_lmhead_splitk_available():
        return None
    return select_sm90_tail_split_config(n, k, torch.cuda.get_device_properties(weight.device).multi_processor_count)


def try_forward_sm90_lmhead_splitk(linear, input: torch.Tensor, out: Optional[torch.Tensor] = None, input_scales: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    if (cfg := linear._lmhead_splitk_config) is None or not input.is_cuda or input.dim() != 2 or not input.is_contiguous() or input.dtype not in (torch.float8_e4m3fn, torch.bfloat16):
        return None
    (m, k), bias = input.shape, linear.bias
    if k != linear.K or not is_winning_lmhead_splitk_m(m) or (bias is not None and (not bias.is_cuda or bias.dtype != torch.bfloat16 or not bias.is_contiguous() or bias.numel() != linear.N or bias.data_ptr() % 16 != 0)):
        return None
    x_fp8, x_scales = (input, input_scales) if input.dtype == torch.float8_e4m3fn else sgl_per_token_group_quant_fp8(input, group_size=128, eps=1e-4, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=False)
    if x_fp8.data_ptr() % 16 != 0 or not _valid_fp32_scales(x_scales, m, k, True):
        return None
    output = linear._deepgemm_linear._prepare_output(input, m, out)
    return run_sm90_lmhead_splitk(weight=linear.weight, weight_scales=linear.weight_scales, input_fp8=x_fp8, input_scales=x_scales, output=output, cfg=cfg, bias=bias) if output.data_ptr() % 16 == 0 else None
