// Adapted from https://github.com/sgl-project/sglang/blob/main/sgl-kernel/csrc/elementwise/topk.cu
// Licensed under the Apache License, Version 2.0
/**
 * @NOTE: This file is adapted from
 * https://github.com/tile-ai/tilelang/blob/main/examples/deepseek_v32/topk_selector.py
 * We:
 * 1. adapt from tilelang to pure cuda
 * 2. optimize the performance a little
 * 3. fix the potential illegal memory access
 */
#include "fast_topk.h"
#include <ATen/core/TensorBase.h>
#include <ATen/core/TensorBody.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/macros/Macros.h>
#include <c10/util/Exception.h>
#include <cuda.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>

namespace rtp_llm {

constexpr int TopK             = 2048;
constexpr int kThreadsPerBlock = 1024;

#ifdef USE_ROCM
// On ROCm, the per-workgroup LDS budget depends on the target arch, so we inject a
// per-arch value from `setup_rocm.py` via `-DSGL_TOPK_DYNAMIC_SMEM_BYTES=...`.
#ifdef SGL_TOPK_DYNAMIC_SMEM_BYTES
constexpr size_t kSmem = static_cast<size_t>(SGL_TOPK_DYNAMIC_SMEM_BYTES);
#else
constexpr size_t kSmem = 48 * 1024;  // bytes
#endif
#else
constexpr size_t kSmem = 32 * 1024 * sizeof(uint32_t);  // 128KB (bytes)
#endif

struct FastTopKParams {
    const float* __restrict__ input;         // [B, input_stride]
    const int32_t* __restrict__ row_starts;  // [B]
    int32_t* __restrict__ indices;           // [B, TopK]
    int32_t* __restrict__ lengths;           // [B]
    int64_t input_stride;
};

// when length <= top-k, we can directly write the indices
template<int kTopK>
__device__ void naive_topk_cuda(const float* __restrict__ score, int32_t* __restrict__ indice, int32_t length) {
    const auto tid = threadIdx.x;
    for (int i = tid; i < kTopK; i += kThreadsPerBlock) {
        indice[i] = (i < length) ? i : -1;
    }
}

// keep the first `length` entries, set others to -1
__device__ void naive_topk_transform(const float* __restrict__ score,
                                     int32_t length,
                                     int32_t* __restrict__ dst_page_table,
                                     const int32_t* __restrict__ src_page_table) {
    const auto tid = threadIdx.x;
    for (auto i = tid; i < TopK; i += kThreadsPerBlock) {
        dst_page_table[i] = (i < length) ? src_page_table[i] : -1;
    }
}

// not use src_page_table, use index directly
__device__ void
naive_topk_transform_decode(const float* __restrict__ score, int32_t length, int32_t* __restrict__ dst_page_table) {
    const auto tid = threadIdx.x;
    for (auto i = tid; i < TopK; i += kThreadsPerBlock) {
        dst_page_table[i] = (i < length) ? i : -1;
    }
}

// keep the first `length` entries, set others to -1
__device__ void naive_topk_transform_ragged(const float* __restrict__ score,
                                            int32_t length,
                                            int32_t* __restrict__ topk_indices_ragged,
                                            int32_t offset) {
    const auto tid = threadIdx.x;
    for (auto i = tid; i < TopK; i += kThreadsPerBlock) {
        topk_indices_ragged[i] = (i < length) ? static_cast<int32_t>(i) + offset : -1;
    }
}

#ifdef USE_ROCM
constexpr int      kWarpSize       = 64;
using              WarpMask        = uint64_t;
constexpr int      kStage1Bits     = 10;  // 1024 bins = 4 KB LDS (fits 64 KB LDS with kSmem=48 KB)
constexpr int      kStage1Radix    = 1 << kStage1Bits;
constexpr int      kStage1Shift    = 32 - kStage1Bits;  // 22
constexpr int      kStage2Round0Radix = 256;            // 10 + 8 + 7 + 7 = 32 bits
#else
constexpr int      kWarpSize       = 32;
using              WarpMask        = uint32_t;
constexpr int      kStage1Bits     = 11;  // 2048 bins = 8 KB SMEM (sign + 8 exp + 2 mantissa)
constexpr int      kStage1Radix    = 1 << kStage1Bits;
constexpr int      kStage1Shift    = 32 - kStage1Bits;  // 21
constexpr int      kStage2Round0Radix = 128;            // 11 + 7 + 7 + 7 = 32 bits
#endif
constexpr int kNumWarps = kThreadsPerBlock / kWarpSize;

__device__ __forceinline__ constexpr int stage2_shift(int round) {
    return (round == 0) ? 14 : ((round == 1) ? 7 : 0);
}

__device__ __forceinline__ constexpr int stage2_radix(int round) {
    return (round == 0) ? kStage2Round0Radix : 128;
}

__device__ __forceinline__ constexpr uint32_t stage2_mask(int round) {
    return static_cast<uint32_t>(stage2_radix(round) - 1);
}

__device__ __forceinline__ auto convert_to_uint32(float x) -> uint32_t {
    uint32_t bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ WarpMask warp_ballot(bool pred) {
#ifdef USE_ROCM
    return __ballot(pred);
#else
    return __ballot_sync(0xffffffffu, pred);
#endif
}

__device__ __forceinline__ int warp_popc(WarpMask mask) {
#ifdef USE_ROCM
    return __popcll(mask);
#else
    return __popc(mask);
#endif
}

__device__ __forceinline__ WarpMask warp_lane_mask_lt(int lane) {
    return (WarpMask{1} << lane) - WarpMask{1};
}

__device__ __forceinline__ int warp_shfl_up(int v, int delta) {
#ifdef USE_ROCM
    return __shfl_up(v, delta);
#else
    return __shfl_up_sync(0xffffffffu, v, delta);
#endif
}

__device__ __forceinline__ int warp_shfl_down(int v, int delta) {
#ifdef USE_ROCM
    return __shfl_down(v, delta);
#else
    return __shfl_down_sync(0xffffffffu, v, delta);
#endif
}

__device__ __forceinline__ uint32_t warp_shfl_xor_u32(uint32_t v, int mask) {
#ifdef USE_ROCM
    return __shfl_xor(v, mask);
#else
    return __shfl_xor_sync(0xffffffffu, v, mask);
#endif
}

/// Warp-shuffle 2-level inclusive suffix sum over `s_hist[0..N_BINS)`, setting
/// `s_hist[N_BINS] = 0`. Uses 2 __syncthreads() instead of log2(N_BINS)
/// Hillis-Steele barriers.
template <int N_BINS>
__device__ __forceinline__ void suffix_sum_histogram(int* s_hist, int* s_warp_buf, int tx) {
    const int warp_id = tx / kWarpSize;
    const int lane    = tx & (kWarpSize - 1);

    if constexpr (N_BINS == 2 * kThreadsPerBlock) {
        const int b0 = 2 * tx;
        const int b1 = b0 + 1;
        const int v0 = s_hist[b0];
        const int v1 = s_hist[b1];
        int       s  = v0 + v1;
#pragma unroll
        for (int d = 1; d < kWarpSize; d <<= 1) {
            const int other = warp_shfl_down(s, d);
            if (lane + d < kWarpSize) {
                s += other;
            }
        }
        if (lane == 0) {
            s_warp_buf[warp_id] = s;
        }
        __syncthreads();
        if (warp_id == 0) {
            const int wv = (lane < kNumWarps) ? s_warp_buf[lane] : 0;
            int       ws = wv;
#pragma unroll
            for (int d = 1; d < kNumWarps; d <<= 1) {
                const int wn = warp_shfl_down(ws, d);
                if (lane + d < kNumWarps) {
                    ws += wn;
                }
            }
            if (lane < kNumWarps) {
                s_warp_buf[lane] = ws - wv;
            }
        }
        __syncthreads();
        const int add = s_warp_buf[warp_id];
        s_hist[b0]    = s + add;
        s_hist[b1]    = (s - v0) + add;
        if (tx == 0) {
            s_hist[N_BINS] = 0;
        }
        __syncthreads();
    } else {
        static_assert(N_BINS <= kThreadsPerBlock && (N_BINS % kWarpSize) == 0);
        constexpr int kActiveWarps = N_BINS / kWarpSize;
        int           s            = 0;
        if (tx < N_BINS) {
            s = s_hist[tx];
#pragma unroll
            for (int d = 1; d < kWarpSize; d <<= 1) {
                const int other = warp_shfl_down(s, d);
                if (lane + d < kWarpSize) {
                    s += other;
                }
            }
            if (lane == 0) {
                s_warp_buf[warp_id] = s;
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            const int wv = (lane < kActiveWarps) ? s_warp_buf[lane] : 0;
            int       ws = wv;
#pragma unroll
            for (int d = 1; d < kActiveWarps; d <<= 1) {
                const int wn = warp_shfl_down(ws, d);
                if (lane + d < kActiveWarps) {
                    ws += wn;
                }
            }
            if (lane < kActiveWarps) {
                s_warp_buf[lane] = ws - wv;
            }
        }
        __syncthreads();
        if (tx < N_BINS) {
            s_hist[tx] = s + s_warp_buf[warp_id];
        }
        if (tx == 0) {
            s_hist[N_BINS] = 0;
        }
        __syncthreads();
    }
}

/// Warp-tiled coalesced deterministic compaction over [0, n).
/// Each warp owns a contiguous kWarpSize-aligned slice and steps across it in
/// coalesced kWarpSize-element tiles, using ballot+popc + 2-barrier warp prefix
/// sum so outputs land in globally ascending index order (matching torch.topk's
/// lowest-index tie-breaking rule) with 100% coalesced loads.
template <typename Filter, typename Emit>
__device__ __forceinline__ int warp_tiled_compact(int    n,
                                                  int    tx,
                                                  int*   s_warp_cnt,
                                                  int    base,
                                                  int    cap,
                                                  Filter filter,
                                                  Emit   emit) {
    const int warp_id    = tx / kWarpSize;
    const int lane       = tx & (kWarpSize - 1);
    const int raw_chunk  = (n + kNumWarps - 1) / kNumWarps;
    const int warp_chunk = (raw_chunk + kWarpSize - 1) & ~(kWarpSize - 1);
    const int warp_start = warp_id * warp_chunk;
    const int warp_end   = min(warp_start + warp_chunk, n);

    int warp_count = 0;
    for (int tile = warp_start; tile < warp_end; tile += kWarpSize) {
        const int  idx = tile + lane;
        const bool hit = (idx < warp_end) && filter(idx);
        warp_count += warp_popc(warp_ballot(hit));
    }
    if (lane == 0) {
        s_warp_cnt[warp_id] = warp_count;
    }
    __syncthreads();
    if (warp_id == 0) {
        const int val = (lane < kNumWarps) ? s_warp_cnt[lane] : 0;
        int       inc = val;
#pragma unroll
        for (int d = 1; d < kNumWarps; d <<= 1) {
            const int other = warp_shfl_up(inc, d);
            if (lane >= d) {
                inc += other;
            }
        }
        if (lane < kNumWarps) {
            s_warp_cnt[lane] = inc - val;
        }
        if (lane == kNumWarps - 1) {
            s_warp_cnt[kNumWarps] = inc;
        }
    }
    __syncthreads();

    const int      total    = s_warp_cnt[kNumWarps];
    int            warp_pos = s_warp_cnt[warp_id];
    const int      rel_cap  = cap - base;
    const WarpMask lt_mask  = warp_lane_mask_lt(lane);
    if (warp_count > 0 && warp_pos < rel_cap) {
        for (int tile = warp_start; tile < warp_end; tile += kWarpSize) {
            const int      idx  = tile + lane;
            const bool     hit  = (idx < warp_end) && filter(idx);
            const WarpMask mask = warp_ballot(hit);
            if (hit) {
                const int rel_pos = warp_pos + warp_popc(mask & lt_mask);
                if (rel_pos < rel_cap) {
                    emit(idx, base + rel_pos);
                }
            }
            warp_pos += warp_popc(mask);
            if (warp_pos >= rel_cap) {
                break;
            }
        }
    }
    __syncthreads();
    return total;
}

/// Fused single-scan warp-tiled split compaction: classifies each index in
/// [0, n) into strict-above (`bin > thr`) or threshold-equal (`bin == thr`) in
/// ONE count pass and ONE coalesced emit pass (halving global reads & barriers).
/// Tracks `s_min_eq_key`/`s_max_eq_key` and invokes `observe_eq(key32)` across
/// ALL matching `eq` entries in Pass 1 (before any `eq_cap` truncation) so
/// subsequent stages always see exact histograms and true tie status even when
/// `out_total_eq > smem_input_size`.
template <bool CHECK_PREFIX, typename KeyFn, typename ObserveEq, typename EmitAbove, typename EmitEq>
__device__ __forceinline__ void warp_tiled_split_compact(int       n,
                                                         int       tx,
                                                         int*      s_warp_above,
                                                         int*      s_warp_eq,
                                                         uint32_t& s_min_eq_key,
                                                         uint32_t& s_max_eq_key,
                                                         int       above_base,
                                                         int       above_cap,
                                                         int       eq_base,
                                                         int       eq_cap,
                                                         int       prefix_shift,
                                                         uint32_t  prefix_val,
                                                         int       bin_shift,
                                                         uint32_t  bin_mask,
                                                         int       threshold_bin,
                                                         KeyFn     key_of,
                                                         ObserveEq observe_eq,
                                                         EmitAbove emit_above,
                                                         EmitEq    emit_eq,
                                                         int&      out_total_above,
                                                         int&      out_total_eq) {
    if (tx == 0) {
        s_min_eq_key = 0xffffffffu;
        s_max_eq_key = 0u;
    }
    __syncthreads();

    const int warp_id    = tx / kWarpSize;
    const int lane       = tx & (kWarpSize - 1);
    const int raw_chunk  = (n + kNumWarps - 1) / kNumWarps;
    const int warp_chunk = (raw_chunk + kWarpSize - 1) & ~(kWarpSize - 1);
    const int warp_start = warp_id * warp_chunk;
    const int warp_end   = min(warp_start + warp_chunk, n);

    int      above_cnt = 0;
    int      eq_cnt    = 0;
    uint32_t w_min_key = 0xffffffffu;
    uint32_t w_max_key = 0u;
    bool     saw_eq    = false;
    for (int tile = warp_start; tile < warp_end; tile += kWarpSize) {
        const int idx   = tile + lane;
        bool      above = false;
        bool      eq    = false;
        if (idx < warp_end) {
            const uint32_t key32  = key_of(idx);
            const bool     active = !CHECK_PREFIX || ((key32 >> prefix_shift) == prefix_val);
            if (active) {
                const int bin = static_cast<int>((key32 >> bin_shift) & bin_mask);
                above         = bin > threshold_bin;
                eq            = bin == threshold_bin;
                if (eq) {
                    observe_eq(key32);
                    w_min_key = min(w_min_key, key32);
                    w_max_key = max(w_max_key, key32);
                    saw_eq    = true;
                }
            }
        }
        above_cnt += warp_popc(warp_ballot(above));
        eq_cnt += warp_popc(warp_ballot(eq));
    }
    if (warp_ballot(saw_eq) != 0) {
#pragma unroll
        for (int d = kWarpSize >> 1; d > 0; d >>= 1) {
            w_min_key = min(w_min_key, warp_shfl_xor_u32(w_min_key, d));
            w_max_key = max(w_max_key, warp_shfl_xor_u32(w_max_key, d));
        }
        if (lane == 0) {
            ::atomicMin(&s_min_eq_key, w_min_key);
            ::atomicMax(&s_max_eq_key, w_max_key);
        }
    }
    if (lane == 0) {
        s_warp_above[warp_id] = above_cnt;
        s_warp_eq[warp_id]    = eq_cnt;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int a_val = (lane < kNumWarps) ? s_warp_above[lane] : 0;
        const int e_val = (lane < kNumWarps) ? s_warp_eq[lane] : 0;
        int       a_inc = a_val;
        int       e_inc = e_val;
#pragma unroll
        for (int d = 1; d < kNumWarps; d <<= 1) {
            const int a_other = warp_shfl_up(a_inc, d);
            const int e_other = warp_shfl_up(e_inc, d);
            if (lane >= d) {
                a_inc += a_other;
                e_inc += e_other;
            }
        }
        if (lane < kNumWarps) {
            s_warp_above[lane] = a_inc - a_val;
            s_warp_eq[lane]    = e_inc - e_val;
        }
        if (lane == kNumWarps - 1) {
            s_warp_above[kNumWarps] = a_inc;
            s_warp_eq[kNumWarps]    = e_inc;
        }
    }
    __syncthreads();

    out_total_above     = s_warp_above[kNumWarps];
    out_total_eq        = s_warp_eq[kNumWarps];
    int       above_pos = s_warp_above[warp_id];
    int       eq_pos    = s_warp_eq[warp_id];
    const int above_rel = above_cap - above_base;
    const int eq_rel    = eq_cap - eq_base;

    const bool need_above = above_cnt > 0 && above_pos < above_rel;
    const bool need_eq    = eq_cnt > 0 && eq_pos < eq_rel;
    if (need_above || need_eq) {
        const WarpMask lt_mask = warp_lane_mask_lt(lane);
        for (int tile = warp_start; tile < warp_end; tile += kWarpSize) {
            const int idx   = tile + lane;
            uint32_t  key32 = 0u;
            bool      above = false;
            bool      eq    = false;
            if (idx < warp_end) {
                key32             = key_of(idx);
                const bool active = !CHECK_PREFIX || ((key32 >> prefix_shift) == prefix_val);
                if (active) {
                    const int bin = static_cast<int>((key32 >> bin_shift) & bin_mask);
                    above         = bin > threshold_bin;
                    eq            = bin == threshold_bin;
                }
            }
            const WarpMask above_mask = warp_ballot(above);
            const WarpMask eq_mask    = warp_ballot(eq);
            if (above) {
                const int rel_pos = above_pos + warp_popc(above_mask & lt_mask);
                if (rel_pos < above_rel) {
                    emit_above(idx, above_base + rel_pos);
                }
            }
            if (eq) {
                const int rel_pos = eq_pos + warp_popc(eq_mask & lt_mask);
                if (rel_pos < eq_rel) {
                    emit_eq(idx, eq_base + rel_pos, key32);
                }
            }
            above_pos += warp_popc(above_mask);
            eq_pos += warp_popc(eq_mask);
            if ((above_pos >= above_rel || !need_above) && (eq_pos >= eq_rel || !need_eq)) {
                break;
            }
        }
    }
    __syncthreads();
}

template<int kTopK>
__device__ void fast_topk_cuda_tl(const float* __restrict__ input,
                                  int* __restrict__ index,
                                  int row_start,
                                  int length,
                                  int smem_input_size) {
    // Assumes length > kTopK.
    int            topk       = kTopK;
    constexpr auto BLOCK_SIZE = kThreadsPerBlock;

    alignas(128) __shared__ int s_histogram[kStage1Radix + 1];
    alignas(128) __shared__ int s_warp_above[kNumWarps + 1];
    alignas(128) __shared__ int s_warp_eq[kNumWarps + 1];
    __shared__ int              s_counter;
    __shared__ int              s_threshold_bin_id;
    __shared__ int              s_num_input[2];
    __shared__ uint32_t         s_min_eq_key;
    __shared__ uint32_t         s_max_eq_key;

    extern __shared__ int s_dyn_smem[];
    int*                  s_input_idx[2] = {s_dyn_smem, s_dyn_smem + smem_input_size};

    const int tx = threadIdx.x;

    // Stage 1: FP32 top-bit histogram (11-bit / 2048 bins on CUDA, 10-bit / 1024 on ROCm).
    // Uses full FP32 ordering so values <= -65504 and -inf stay in distinct bins.
    for (int i = tx; i <= kStage1Radix; i += BLOCK_SIZE) {
        s_histogram[i] = 0;
    }
    __syncthreads();

    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
        const uint32_t bin = convert_to_uint32(input[idx + row_start]) >> kStage1Shift;
        ::atomicAdd(&s_histogram[bin], 1);
    }
    __syncthreads();

    suffix_sum_histogram<kStage1Radix>(s_histogram, s_warp_above, tx);
    if constexpr (kStage1Radix == 2 * BLOCK_SIZE) {
        const int b0 = 2 * tx;
        const int b1 = b0 + 1;
        if (s_histogram[b0] > topk && s_histogram[b0 + 1] <= topk) {
            s_threshold_bin_id = b0;
            s_num_input[0]     = 0;
            s_counter          = 0;
        } else if (s_histogram[b1] > topk && s_histogram[b1 + 1] <= topk) {
            s_threshold_bin_id = b1;
            s_num_input[0]     = 0;
            s_counter          = 0;
        }
    } else {
        if (tx < kStage1Radix && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
            s_threshold_bin_id = tx;
            s_num_input[0]     = 0;
            s_counter          = 0;
        }
    }
    __syncthreads();

    const int stage1_thr = s_threshold_bin_id;
    topk -= s_histogram[stage1_thr + 1];

    if (topk == 0) {
        warp_tiled_compact(
            length,
            tx,
            s_warp_above,
            /*base=*/0,
            /*cap=*/kTopK,
            [&](int idx) {
                return static_cast<int>(convert_to_uint32(input[idx + row_start]) >> kStage1Shift) > stage1_thr;
            },
            [&](int idx, int pos) { index[pos] = idx; });
        return;
    }

    // Ensure all threads have read s_histogram[stage1_thr + 1] before clearing
    // the sub-histogram for Stage 2 Round 0.
    __syncthreads();
    if (tx <= kStage2Round0Radix) {
        s_histogram[tx] = 0;
    }
    __syncthreads();

    int total_above = 0;
    int total_thr   = 0;
    warp_tiled_split_compact</*CHECK_PREFIX=*/false>(
        length,
        tx,
        s_warp_above,
        s_warp_eq,
        s_min_eq_key,
        s_max_eq_key,
        /*above_base=*/0,
        /*above_cap=*/kTopK,
        /*eq_base=*/0,
        /*eq_cap=*/smem_input_size,
        /*prefix_shift=*/0,
        /*prefix_val=*/0u,
        /*bin_shift=*/kStage1Shift,
        /*bin_mask=*/static_cast<uint32_t>(kStage1Radix - 1),
        /*threshold_bin=*/stage1_thr,
        [&](int idx) { return convert_to_uint32(input[idx + row_start]); },
        [&](uint32_t key32) { ::atomicAdd(&s_histogram[(key32 >> stage2_shift(0)) & stage2_mask(0)], 1); },
        [&](int idx, int pos) { index[pos] = idx; },
        [&](int idx, int pos, uint32_t) { s_input_idx[0][pos] = idx; },
        total_above,
        total_thr);

    if (tx == 0) {
        s_counter      = total_above;
        s_num_input[0] = total_thr;
    }
    __syncthreads();

    // Exact-tie fast exit: Pass 1 verified min==max across ALL matching entries,
    // and s_input_idx[0] holds at least the first min(total_thr, smem_input_size) >= kTopK indices.
    if (s_min_eq_key == s_max_eq_key) {
        const int base = s_counter;
        for (int i = tx; i < topk; i += BLOCK_SIZE) {
            index[base + i] = s_input_idx[0][i];
        }
        __syncthreads();
        return;
    }

    int      prefix_shift = kStage1Shift;
    uint32_t prefix_val   = static_cast<uint32_t>(stage1_thr);

    // Stage 2: 3 radix refinement passes covering the remaining 21 (CUDA) / 22 (ROCm) bits.
#pragma unroll 3
    for (int round = 0; round < 3; ++round) {
        const int      r_idx     = round & 1;
        const int      shift     = stage2_shift(round);
        const uint32_t bin_mask  = stage2_mask(round);
        const int      raw_count = s_num_input[r_idx];
        const bool     overflow  = raw_count > smem_input_size;

        if constexpr (kStage2Round0Radix == 256) {
            if (round == 0) {
                suffix_sum_histogram<256>(s_histogram, s_warp_above, tx);
            } else {
                suffix_sum_histogram<128>(s_histogram, s_warp_above, tx);
            }
        } else {
            suffix_sum_histogram<128>(s_histogram, s_warp_above, tx);
        }

        const int cur_radix = stage2_radix(round);
        if (tx < cur_radix && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
            s_threshold_bin_id     = tx;
            s_num_input[r_idx ^ 1] = 0;
        }
        __syncthreads();

        const int threshold_bin = s_threshold_bin_id;
        topk -= s_histogram[threshold_bin + 1];

        const int* src = s_input_idx[r_idx];
        if (topk == 0) {
            if (!overflow) {
                warp_tiled_compact(
                    raw_count,
                    tx,
                    s_warp_above,
                    /*base=*/s_counter,
                    /*cap=*/kTopK,
                    [&](int i) {
                        return static_cast<int>((convert_to_uint32(input[src[i] + row_start]) >> shift) & bin_mask)
                               > threshold_bin;
                    },
                    [&](int i, int pos) { index[pos] = src[i]; });
            } else {
                warp_tiled_compact(
                    length,
                    tx,
                    s_warp_above,
                    /*base=*/s_counter,
                    /*cap=*/kTopK,
                    [&](int idx) {
                        const uint32_t k = convert_to_uint32(input[idx + row_start]);
                        return ((k >> prefix_shift) == prefix_val)
                               && (static_cast<int>((k >> shift) & bin_mask) > threshold_bin);
                    },
                    [&](int idx, int pos) { index[pos] = idx; });
            }
            break;
        }

        if (round == 2) {
            // Final pass: all entries matching `threshold_bin` have identical 32-bit
            // keys. Emit strict-above at `s_counter` and the first `topk` ties at
            // `kTopK - topk` in one fused pass.
            int final_above = 0;
            int final_eq    = 0;
            if (!overflow) {
                warp_tiled_split_compact</*CHECK_PREFIX=*/false>(
                    raw_count,
                    tx,
                    s_warp_above,
                    s_warp_eq,
                    s_min_eq_key,
                    s_max_eq_key,
                    /*above_base=*/s_counter,
                    /*above_cap=*/kTopK,
                    /*eq_base=*/kTopK - topk,
                    /*eq_cap=*/kTopK,
                    /*prefix_shift=*/0,
                    /*prefix_val=*/0u,
                    /*bin_shift=*/shift,
                    /*bin_mask=*/bin_mask,
                    /*threshold_bin=*/threshold_bin,
                    [&](int i) { return convert_to_uint32(input[src[i] + row_start]); },
                    [&](uint32_t) {},
                    [&](int i, int pos) { index[pos] = src[i]; },
                    [&](int i, int pos, uint32_t) { index[pos] = src[i]; },
                    final_above,
                    final_eq);
            } else {
                warp_tiled_split_compact</*CHECK_PREFIX=*/true>(
                    length,
                    tx,
                    s_warp_above,
                    s_warp_eq,
                    s_min_eq_key,
                    s_max_eq_key,
                    /*above_base=*/s_counter,
                    /*above_cap=*/kTopK,
                    /*eq_base=*/kTopK - topk,
                    /*eq_cap=*/kTopK,
                    /*prefix_shift=*/prefix_shift,
                    /*prefix_val=*/prefix_val,
                    /*bin_shift=*/shift,
                    /*bin_mask=*/bin_mask,
                    /*threshold_bin=*/threshold_bin,
                    [&](int idx) { return convert_to_uint32(input[idx + row_start]); },
                    [&](uint32_t) {},
                    [&](int idx, int pos) { index[pos] = idx; },
                    [&](int idx, int pos, uint32_t) { index[pos] = idx; },
                    final_above,
                    final_eq);
            }
            break;
        }

        // Ensure all threads have read s_histogram[threshold_bin + 1] before
        // clearing next round's 128-bin sub-histogram.
        __syncthreads();
        if (tx <= 128) {
            s_histogram[tx] = 0;
        }
        __syncthreads();

        const int      next_shift = stage2_shift(round + 1);
        const uint32_t next_mask  = stage2_mask(round + 1);
        int            rnd_above  = 0;
        int            rnd_thr    = 0;
        if (!overflow) {
            warp_tiled_split_compact</*CHECK_PREFIX=*/false>(
                raw_count,
                tx,
                s_warp_above,
                s_warp_eq,
                s_min_eq_key,
                s_max_eq_key,
                /*above_base=*/s_counter,
                /*above_cap=*/kTopK,
                /*eq_base=*/0,
                /*eq_cap=*/smem_input_size,
                /*prefix_shift=*/0,
                /*prefix_val=*/0u,
                /*bin_shift=*/shift,
                /*bin_mask=*/bin_mask,
                /*threshold_bin=*/threshold_bin,
                [&](int i) { return convert_to_uint32(input[src[i] + row_start]); },
                [&](uint32_t key32) { ::atomicAdd(&s_histogram[(key32 >> next_shift) & next_mask], 1); },
                [&](int i, int pos) { index[pos] = src[i]; },
                [&](int i, int pos, uint32_t) { s_input_idx[r_idx ^ 1][pos] = src[i]; },
                rnd_above,
                rnd_thr);
        } else {
            warp_tiled_split_compact</*CHECK_PREFIX=*/true>(
                length,
                tx,
                s_warp_above,
                s_warp_eq,
                s_min_eq_key,
                s_max_eq_key,
                /*above_base=*/s_counter,
                /*above_cap=*/kTopK,
                /*eq_base=*/0,
                /*eq_cap=*/smem_input_size,
                /*prefix_shift=*/prefix_shift,
                /*prefix_val=*/prefix_val,
                /*bin_shift=*/shift,
                /*bin_mask=*/bin_mask,
                /*threshold_bin=*/threshold_bin,
                [&](int idx) { return convert_to_uint32(input[idx + row_start]); },
                [&](uint32_t key32) { ::atomicAdd(&s_histogram[(key32 >> next_shift) & next_mask], 1); },
                [&](int idx, int pos) { index[pos] = idx; },
                [&](int idx, int pos, uint32_t) { s_input_idx[r_idx ^ 1][pos] = idx; },
                rnd_above,
                rnd_thr);
        }

        if (tx == 0) {
            s_counter += rnd_above;
            s_num_input[r_idx ^ 1] = rnd_thr;
        }
        __syncthreads();

        if (s_min_eq_key == s_max_eq_key) {
            const int base = s_counter;
            for (int i = tx; i < topk; i += BLOCK_SIZE) {
                index[base + i] = s_input_idx[r_idx ^ 1][i];
            }
            __syncthreads();
            break;
        }

        const int round_bits = prefix_shift - shift;
        prefix_shift         = shift;
        prefix_val           = (prefix_val << round_bits) | static_cast<uint32_t>(threshold_bin);
    }
}

__global__ __launch_bounds__(kThreadsPerBlock)  // topk
    void topk_kernel(const FastTopKParams params, int smem_input_size) {
    const auto& [input, row_starts, indices, lengths, input_stride] = params;
    const auto bid                                                  = static_cast<uint64_t>(blockIdx.x);
    const auto row_start                                            = row_starts == nullptr ? 0 : row_starts[bid];
    const auto length                                               = lengths[bid];
    const auto indice                                               = indices + bid * TopK;
    const auto score                                                = input + bid * input_stride;
    if (length <= TopK) {
        return naive_topk_cuda<TopK>(score, indice, length);
    } else {
        return fast_topk_cuda_tl<TopK>(score, indice, row_start, length, smem_input_size);
    }
}

template<int kTopK>
__global__ __launch_bounds__(kThreadsPerBlock) void topk_variable_kernel(const FastTopKParams params,
                                                                        int                  smem_input_size) {
    const auto& [input, row_starts, indices, lengths, input_stride] = params;
    const auto bid                                                  = static_cast<uint64_t>(blockIdx.x);
    const auto row_start                                            = row_starts == nullptr ? 0 : row_starts[bid];
    const auto length                                               = lengths[bid];
    const auto indice                                               = indices + bid * kTopK;
    const auto score                                                = input + bid * input_stride;
    if (length <= kTopK) {
        return naive_topk_cuda<kTopK>(score, indice, length);
    } else {
        return fast_topk_cuda_tl<kTopK>(score, indice, row_start, length, smem_input_size);
    }
}

__global__ __launch_bounds__(kThreadsPerBlock)  // decode
    void topk_transform_decode_kernel(const FastTopKParams params,
                                      int32_t* __restrict__ dst_page_table,
                                      int smem_input_size) {
    const auto& [input, _1, _2, lengths, input_stride] = params;
    const auto bid                                     = static_cast<uint64_t>(blockIdx.x);
    const auto tid                                     = threadIdx.x;
    const auto row_start                               = 0;
    const auto length                                  = lengths[bid];
    const auto dst_page_entry                          = dst_page_table + bid * TopK;
    const auto score                                   = input + bid * input_stride;
    if (length <= TopK) {
        return naive_topk_transform_decode(score, length, dst_page_entry);
    } else {
        __shared__ int s_indices[TopK];
        fast_topk_cuda_tl<TopK>(score, s_indices, row_start, length, smem_input_size);
        // copy src[s_indices] to dst, we manually unroll here
        static_assert(TopK % kThreadsPerBlock == 0);
        static_assert(TopK / kThreadsPerBlock == 2);
        const auto idx_0      = tid;
        const auto pos_0      = s_indices[idx_0];
        dst_page_entry[idx_0] = pos_0;
        const auto idx_1      = tid + kThreadsPerBlock;
        const auto pos_1      = s_indices[idx_1];
        dst_page_entry[idx_1] = pos_1;
    }
}

__global__ __launch_bounds__(kThreadsPerBlock)  // prefill
    void topk_transform_prefill_kernel(const FastTopKParams params,
                                       int32_t* __restrict__ dst_page_table,
                                       const int32_t* __restrict__ src_page_table,
                                       const int64_t src_stride,
                                       const int32_t* __restrict__ cu_seqlens_q,
                                       const int64_t prefill_bs,
                                       int           smem_input_size) {
    const auto& [input, row_starts, _, lengths, input_stride] = params;
    const auto bid                                            = static_cast<uint64_t>(blockIdx.x);
    const auto tid                                            = threadIdx.x;
    const auto length                                         = lengths[bid];
    const auto row_start                                      = row_starts == nullptr ? 0 : row_starts[bid];
    const auto dst_page_entry                                 = dst_page_table + bid * TopK;
    const auto score                                          = input + bid * input_stride;

    /// NOTE: prefill bs is usually small, we can just use a simple loop here
    /// We ensure that last cu_seqlens is equal to number of blocks launched
    __shared__ const int32_t* s_src_page_entry;
    if (C10_LIKELY(prefill_bs <= kThreadsPerBlock)) {
        if (tid < prefill_bs) {
            if (bid >= cu_seqlens_q[tid] && bid < cu_seqlens_q[tid + 1]) {
                s_src_page_entry = src_page_table + tid * src_stride;
            }
        }
    } else {
        for (int64_t i = tid; i < prefill_bs; i += kThreadsPerBlock) {
            if (bid >= cu_seqlens_q[i] && bid < cu_seqlens_q[i + 1]) {
                s_src_page_entry = src_page_table + i * src_stride;
            }
        }
    }
    __syncthreads();
    const auto src_page_entry = s_src_page_entry;

    if (length <= TopK) {
        return naive_topk_transform(score, length, dst_page_entry, src_page_entry);
    } else {
        __shared__ int s_indices[TopK];
        fast_topk_cuda_tl<TopK>(score, s_indices, row_start, length, smem_input_size);
        // copy src[s_indices] to dst, we manually unroll here
        static_assert(TopK % kThreadsPerBlock == 0);
        static_assert(TopK / kThreadsPerBlock == 2);
        const auto idx_0      = tid;
        const auto pos_0      = s_indices[idx_0];
        dst_page_entry[idx_0] = src_page_entry[pos_0];
        const auto idx_1      = tid + kThreadsPerBlock;
        const auto pos_1      = s_indices[idx_1];
        dst_page_entry[idx_1] = src_page_entry[pos_1];
    }
}

__global__ __launch_bounds__(kThreadsPerBlock)  // prefill, ragged kv
    void topk_transform_prefill_ragged_kernel(const FastTopKParams params,
                                              int32_t* __restrict__ topk_indices_ragged,
                                              const int32_t* __restrict__ topk_indices_offset,
                                              int smem_input_size) {
    const auto& [input, row_starts, _, lengths, input_stride] = params;
    const auto bid                                            = static_cast<uint64_t>(blockIdx.x);
    const auto tid                                            = threadIdx.x;
    const auto row_start                                      = row_starts == nullptr ? 0 : row_starts[bid];
    const auto length                                         = lengths[bid];
    const auto dst_indices_entry                              = topk_indices_ragged + bid * TopK;
    const auto score                                          = input + bid * input_stride;
    const auto offset                                         = topk_indices_offset[bid];

    if (length <= TopK) {
        return naive_topk_transform_ragged(score, length, dst_indices_entry, offset);
    } else {
        __shared__ int s_indices[TopK];
        fast_topk_cuda_tl<TopK>(score, s_indices, row_start, length, smem_input_size);
        // copy src[s_indices] to dst, we manually unroll here
        static_assert(TopK % kThreadsPerBlock == 0);
        static_assert(TopK / kThreadsPerBlock == 2);
        const auto idx_0         = tid;
        const auto pos_0         = s_indices[idx_0];
        dst_indices_entry[idx_0] = pos_0 + offset;
        const auto idx_1         = tid + kThreadsPerBlock;
        const auto pos_1         = s_indices[idx_1];
        dst_indices_entry[idx_1] = pos_1 + offset;
    }
}

auto get_params(const at::Tensor&         score,
                const at::Tensor&         lengths,
                std::optional<at::Tensor> row_starts_opt = std::nullopt,
                std::optional<at::Tensor> indices_opt    = std::nullopt) -> FastTopKParams {
    const auto B = score.size(0);
    TORCH_CHECK(score.dim() == 2 && score.stride(1) == 1);
    if (row_starts_opt.has_value()) {
        const auto& row_starts = row_starts_opt.value();
        TORCH_CHECK(row_starts.dim() == 1);
        TORCH_CHECK(row_starts.size(0) == B);
    }
    TORCH_CHECK(lengths.dim() == 1 && lengths.is_contiguous());
    TORCH_CHECK(lengths.size(0) == B);
    int32_t* indices_data_ptr = nullptr;
    if (indices_opt.has_value()) {
        const auto& indices = indices_opt.value();
        TORCH_CHECK(indices.dim() == 2 && indices.is_contiguous());
        TORCH_CHECK(indices.size(0) == B);
        TORCH_CHECK(indices.size(1) == TopK);
        indices_data_ptr = indices.data_ptr<int32_t>();
    }

    return FastTopKParams{
        .input        = score.data_ptr<float>(),
        .row_starts   = row_starts_opt.has_value() ? row_starts_opt->data_ptr<int32_t>() : nullptr,
        .indices      = indices_data_ptr,
        .lengths      = lengths.data_ptr<int32_t>(),
        .input_stride = score.stride(0),
    };
}

auto get_params_for_topk(const at::Tensor&         score,
                         const at::Tensor&         lengths,
                         std::optional<at::Tensor> row_starts_opt,
                         const at::Tensor&         indices,
                         int64_t                   top_k) -> FastTopKParams {
    const auto B = score.size(0);
    TORCH_CHECK(score.dim() == 2 && score.stride(1) == 1);
    if (row_starts_opt.has_value()) {
        const auto& row_starts = row_starts_opt.value();
        TORCH_CHECK(row_starts.dim() == 1);
        TORCH_CHECK(row_starts.size(0) == B);
    }
    TORCH_CHECK(lengths.dim() == 1 && lengths.is_contiguous());
    TORCH_CHECK(lengths.size(0) == B);
    TORCH_CHECK(indices.dim() == 2 && indices.is_contiguous());
    TORCH_CHECK(indices.size(0) == B);
    TORCH_CHECK(indices.size(1) == top_k);

    return FastTopKParams{
        .input        = score.data_ptr<float>(),
        .row_starts   = row_starts_opt.has_value() ? row_starts_opt->data_ptr<int32_t>() : nullptr,
        .indices      = indices.data_ptr<int32_t>(),
        .lengths      = lengths.data_ptr<int32_t>(),
        .input_stride = score.stride(0),
    };
}

template<auto* f, int kMinTopK>
size_t resolve_kernel_smem(int device) {
    constexpr int kMaxFastDevices = 64;
    static std::array<std::atomic<size_t>, kMaxFastDevices> cached_smem{};
    static std::mutex                                      init_mu;
    if (device >= 0 && device < kMaxFastDevices) {
        const size_t cached = cached_smem[device].load(std::memory_order_acquire);
        if (cached != 0) {
            return cached;
        }
    }
    std::lock_guard<std::mutex> lock(init_mu);
    if (device >= 0 && device < kMaxFastDevices) {
        const size_t cached = cached_smem[device].load(std::memory_order_relaxed);
        if (cached != 0) {
            return cached;
        }
    }
    size_t dyn_smem = kSmem;
#ifdef USE_ROCM
    // hipify will turn cudaFuncSetAttribute -> hipFuncSetAttribute. On ROCm,
    // hipFuncSetAttribute expects `const void*` and hipcc does not accept passing
    // a function pointer directly, so cast explicitly.
    const auto result = ::cudaFuncSetAttribute(
        reinterpret_cast<const void*>(f), ::cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dyn_smem));
    TORCH_CHECK(result == cudaSuccess, "set_up_kernel_once failed:", ::cudaGetErrorString(result));
#else
    cudaFuncAttributes attr{};
    const auto         attr_res = ::cudaFuncGetAttributes(&attr, f);
    TORCH_CHECK(attr_res == cudaSuccess, "cudaFuncGetAttributes failed:", ::cudaGetErrorString(attr_res));
    int        max_optin_smem = 0;
    const auto dev_res =
        ::cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    TORCH_CHECK(dev_res == cudaSuccess, "cudaDeviceGetAttribute failed:", ::cudaGetErrorString(dev_res));
    TORCH_CHECK(static_cast<size_t>(max_optin_smem) > attr.sharedSizeBytes,
                "Insufficient opt-in shared memory on device ",
                device);
    const size_t avail_smem = static_cast<size_t>(max_optin_smem) - attr.sharedSizeBytes;
    const size_t usable     = std::min(kSmem, avail_smem);
    const size_t input_cap  = usable / (2 * sizeof(int));
    dyn_smem                = input_cap * (2 * sizeof(int));
    TORCH_CHECK(input_cap >= static_cast<size_t>(kMinTopK),
                "Insufficient dynamic shared memory for fast_topk: input_cap=",
                input_cap);
    const auto result =
        ::cudaFuncSetAttribute(f, ::cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dyn_smem));
    TORCH_CHECK(result == cudaSuccess, "set_up_kernel_once failed:", ::cudaGetErrorString(result));
#endif
    if (device >= 0 && device < kMaxFastDevices) {
        cached_smem[device].store(dyn_smem, std::memory_order_release);
    }
    return dyn_smem;
}

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_SAME_DEVICE(x, ref) TORCH_CHECK((x).device() == (ref).device(), #x " must be on same CUDA device")

void fast_topk_v2(const at::Tensor&         score,
                  at::Tensor&               indices,
                  const at::Tensor&         lengths,
                  std::optional<at::Tensor> row_starts_opt) {
    CHECK_CUDA(score);
    CHECK_CUDA(indices);
    CHECK_CUDA(lengths);
    CHECK_SAME_DEVICE(indices, score);
    CHECK_SAME_DEVICE(lengths, score);
    if (row_starts_opt.has_value()) {
        CHECK_CUDA(row_starts_opt.value());
        CHECK_SAME_DEVICE(row_starts_opt.value(), score);
    }
    const auto params = get_params(score, lengths, row_starts_opt, indices);
    const auto B      = score.size(0);
    if (B == 0) {
        return;
    }
    const c10::cuda::CUDAGuard device_guard(score.device());
    const int                  device          = score.get_device();
    const size_t               dyn_smem        = resolve_kernel_smem<topk_kernel, TopK>(device);
    const int                  smem_input_size = static_cast<int>(dyn_smem / (2 * sizeof(int)));
    const auto                 stream          = at::cuda::getCurrentCUDAStream().stream();
    const auto                 grid            = dim3{static_cast<uint32_t>(B)};
    const auto                 block           = dim3{kThreadsPerBlock};
    topk_kernel<<<grid, block, dyn_smem, stream>>>(params, smem_input_size);
    const auto result = cudaGetLastError();
    TORCH_CHECK(result == cudaSuccess, "topk kernel failed:", ::cudaGetErrorString(result));
}

void fast_topk_v2_variable(const at::Tensor&         score,
                           at::Tensor&               indices,
                           const at::Tensor&         lengths,
                           std::optional<at::Tensor> row_starts_opt,
                           int64_t                   top_k) {
    CHECK_CUDA(score);
    CHECK_CUDA(indices);
    CHECK_CUDA(lengths);
    CHECK_SAME_DEVICE(indices, score);
    CHECK_SAME_DEVICE(lengths, score);
    if (row_starts_opt.has_value()) {
        CHECK_CUDA(row_starts_opt.value());
        CHECK_SAME_DEVICE(row_starts_opt.value(), score);
    }
    const auto params = get_params_for_topk(score, lengths, row_starts_opt, indices, top_k);
    const auto B      = score.size(0);
    if (B == 0) {
        TORCH_CHECK(top_k == 512 || top_k == 1024 || top_k == 2048,
                    "fast_topk_v2_variable only supports top_k in {512, 1024, 2048}");
        return;
    }
    const c10::cuda::CUDAGuard device_guard(score.device());
    const int                  device = score.get_device();
    const auto                 stream = at::cuda::getCurrentCUDAStream().stream();
    const auto                 grid   = dim3{static_cast<uint32_t>(B)};
    const auto                 block  = dim3{kThreadsPerBlock};

    switch (top_k) {
        case 512: {
            const size_t dyn_smem        = resolve_kernel_smem<topk_variable_kernel<512>, 512>(device);
            const int    smem_input_size = static_cast<int>(dyn_smem / (2 * sizeof(int)));
            topk_variable_kernel<512><<<grid, block, dyn_smem, stream>>>(params, smem_input_size);
            break;
        }
        case 1024: {
            const size_t dyn_smem        = resolve_kernel_smem<topk_variable_kernel<1024>, 1024>(device);
            const int    smem_input_size = static_cast<int>(dyn_smem / (2 * sizeof(int)));
            topk_variable_kernel<1024><<<grid, block, dyn_smem, stream>>>(params, smem_input_size);
            break;
        }
        case 2048: {
            const size_t dyn_smem        = resolve_kernel_smem<topk_kernel, TopK>(device);
            const int    smem_input_size = static_cast<int>(dyn_smem / (2 * sizeof(int)));
            topk_kernel<<<grid, block, dyn_smem, stream>>>(params, smem_input_size);
            break;
        }
        default:
            TORCH_CHECK(false, "fast_topk_v2_variable only supports top_k in {512, 1024, 2048}");
    }

    const auto result = cudaGetLastError();
    TORCH_CHECK(result == cudaSuccess, "topk variable kernel failed:", ::cudaGetErrorString(result));
}

void fast_topk_transform_fused(const at::Tensor&         score,
                               const at::Tensor&         lengths,
                               at::Tensor&               dst_page_table,
                               std::optional<at::Tensor> src_page_table_opt,
                               const at::Tensor&         cu_seqlens_q,
                               std::optional<at::Tensor> row_starts_opt) {
    CHECK_CUDA(score);
    CHECK_CUDA(lengths);
    CHECK_CUDA(dst_page_table);
    CHECK_CUDA(cu_seqlens_q);
    CHECK_SAME_DEVICE(lengths, score);
    CHECK_SAME_DEVICE(dst_page_table, score);
    CHECK_SAME_DEVICE(cu_seqlens_q, score);
    if (row_starts_opt.has_value()) {
        CHECK_CUDA(row_starts_opt.value());
        CHECK_SAME_DEVICE(row_starts_opt.value(), score);
    }
    const auto params = get_params(score, lengths, row_starts_opt);
    const auto B      = score.size(0);
    TORCH_CHECK(dst_page_table.dim() == 2 && dst_page_table.is_contiguous());
    TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous() && cu_seqlens_q.size(0) >= 1);
    const auto prefill_bs = cu_seqlens_q.size(0) - 1;
    TORCH_CHECK(dst_page_table.size(0) == B);
    TORCH_CHECK(dst_page_table.size(1) == TopK);
    TORCH_CHECK(prefill_bs <= B);  // prefill_bs should be smaller than expanded bs
    if (B == 0) {
        return;
    }

    // launch kernel
    const c10::cuda::CUDAGuard device_guard(score.device());
    const int                  device = score.get_device();
    const auto                 stream = at::cuda::getCurrentCUDAStream().stream();
    const auto                 grid   = dim3{static_cast<uint32_t>(B)};
    const auto                 block  = dim3{kThreadsPerBlock};

    // dispatch to decode or prefill
    // extend and draft extend: row_starts_opt is not null, invokes the prefill kernel
    // decode: row_starts_opt is null, invokes the decode kernel
    // target verify: row_starts_opt is null, invokes the prefill kernel
    const auto is_decode = !row_starts_opt.has_value() && prefill_bs == B;
    if (is_decode) {
        TORCH_CHECK(!src_page_table_opt.has_value());
        const size_t dyn_smem        = resolve_kernel_smem<topk_transform_decode_kernel, TopK>(device);
        const int    smem_input_size = static_cast<int>(dyn_smem / (2 * sizeof(int)));
        topk_transform_decode_kernel<<<grid, block, dyn_smem, stream>>>(
            params, dst_page_table.data_ptr<int32_t>(), smem_input_size);
    } else {
        TORCH_CHECK(src_page_table_opt.has_value());
        auto src_page_table = src_page_table_opt.value();
        CHECK_CUDA(src_page_table);
        CHECK_SAME_DEVICE(src_page_table, score);
        TORCH_CHECK(src_page_table.dim() == 2 && src_page_table.stride(1) == 1);
        const auto   src_stride      = src_page_table.stride(0);
        const size_t dyn_smem        = resolve_kernel_smem<topk_transform_prefill_kernel, TopK>(device);
        const int    smem_input_size = static_cast<int>(dyn_smem / (2 * sizeof(int)));
        topk_transform_prefill_kernel<<<grid, block, dyn_smem, stream>>>(params,
                                                                          dst_page_table.data_ptr<int32_t>(),
                                                                          src_page_table.data_ptr<int32_t>(),
                                                                          src_stride,
                                                                          cu_seqlens_q.data_ptr<int32_t>(),
                                                                          prefill_bs,
                                                                          smem_input_size);
    }

    const auto result = cudaGetLastError();
    TORCH_CHECK(result == cudaSuccess, "topk kernel failed:", ::cudaGetErrorString(result));
}

void fast_topk_transform_ragged_fused(const at::Tensor&         score,
                                      const at::Tensor&         lengths,
                                      at::Tensor&               topk_indices_ragged,
                                      const at::Tensor&         topk_indices_offset,
                                      std::optional<at::Tensor> row_starts_opt) {
    CHECK_CUDA(score);
    CHECK_CUDA(lengths);
    CHECK_CUDA(topk_indices_ragged);
    CHECK_CUDA(topk_indices_offset);
    CHECK_SAME_DEVICE(lengths, score);
    CHECK_SAME_DEVICE(topk_indices_ragged, score);
    CHECK_SAME_DEVICE(topk_indices_offset, score);
    if (row_starts_opt.has_value()) {
        CHECK_CUDA(row_starts_opt.value());
        CHECK_SAME_DEVICE(row_starts_opt.value(), score);
    }

    const auto params = get_params(score, lengths, row_starts_opt);
    const auto B      = score.size(0);
    TORCH_CHECK(topk_indices_ragged.dim() == 2 && topk_indices_ragged.is_contiguous());
    TORCH_CHECK(topk_indices_offset.dim() == 1);

    TORCH_CHECK(topk_indices_ragged.size(0) == B);
    TORCH_CHECK(topk_indices_ragged.size(1) == TopK);
    TORCH_CHECK(topk_indices_offset.size(0) == B);
    if (B == 0) {
        return;
    }

    // launch kernel
    const c10::cuda::CUDAGuard device_guard(score.device());
    const int                  device          = score.get_device();
    const size_t               dyn_smem        = resolve_kernel_smem<topk_transform_prefill_ragged_kernel, TopK>(device);
    const int                  smem_input_size = static_cast<int>(dyn_smem / (2 * sizeof(int)));
    const auto                 stream          = at::cuda::getCurrentCUDAStream().stream();
    const auto                 grid            = dim3{static_cast<uint32_t>(B)};
    const auto                 block           = dim3{kThreadsPerBlock};

    topk_transform_prefill_ragged_kernel<<<grid, block, dyn_smem, stream>>>(
        params, topk_indices_ragged.data_ptr<int32_t>(), topk_indices_offset.data_ptr<int32_t>(), smem_input_size);

    const auto result = cudaGetLastError();
    TORCH_CHECK(result == cudaSuccess, "topk kernel failed:", ::cudaGetErrorString(result));
}

}  // namespace rtp_llm
