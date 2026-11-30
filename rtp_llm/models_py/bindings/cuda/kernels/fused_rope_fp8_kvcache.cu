#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/fused_rope_fp8_kvcache.h"
#include "rtp_llm/models_py/bindings/cuda/launch_utils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace rtp_llm {
namespace {

__device__ __forceinline__ void pdl_grid_dependency_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger_launch_completion() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

constexpr int    ROPE_STYLE_BASE  = 1;
constexpr int    ROPE_STYLE_YARN  = 5;
constexpr int    ROPE_STYLE_MROPE = 7;
constexpr int    kMaxFreqPairs    = 64;
constexpr int    kWarpSize        = 32;
constexpr int    kCtaThreads      = 128;
constexpr int    kNoSyncHeadsCta  = 4;
constexpr int    kSharedHeadsCta  = 8;
constexpr double kInvTwoPi        = 0.15915494309189533576888376337251;
constexpr float  kTwoPiF          = 6.28318530718f;

struct InvFreqTableF2 {
    float hi[kMaxFreqPairs];
    float lo[kMaxFreqPairs];
};

static InvFreqTableF2 buildInvFreqTable(int rope_dim, double rope_base, double rope_scale) {
    struct CachedEntry {
        int            rope_dim   = -1;
        double         rope_base  = 0.0;
        double         rope_scale = 0.0;
        InvFreqTableF2 table{};
    };
    thread_local CachedEntry cache;
    if (cache.rope_dim == rope_dim && cache.rope_base == rope_base && cache.rope_scale == rope_scale) {
        return cache.table;
    }

    InvFreqTableF2 tbl{};
    const int      half_rope = rope_dim >> 1;
    const int      limit     = half_rope < kMaxFreqPairs ? half_rope : kMaxFreqPairs;
    for (int p = 0; p < limit; ++p) {
        const double v = pow(rope_base, -2.0 * static_cast<double>(p) / static_cast<double>(rope_dim)) / rope_scale
                         * kInvTwoPi;
        tbl.hi[p] = static_cast<float>(v);
        tbl.lo[p] = static_cast<float>(v - static_cast<double>(tbl.hi[p]));
    }
    cache.rope_dim   = rope_dim;
    cache.rope_base  = rope_base;
    cache.rope_scale = rope_scale;
    cache.table      = tbl;
    return tbl;
}

template<typename scalar_t>
struct Vec2Traits;

template<>
struct Vec2Traits<__nv_bfloat16> {
    using vec2_t = __nv_bfloat162;

    static __device__ __forceinline__ float to_float(const __nv_bfloat16 v) {
        return __bfloat162float(v);
    }

    static __device__ __forceinline__ float2 to_float2(const vec2_t v2) {
        return __bfloat1622float2(v2);
    }

    static __device__ __forceinline__ __nv_fp8x2_e4m3 to_fp8x2(const vec2_t v2) {
        return __nv_fp8x2_e4m3(v2);
    }
};

template<>
struct Vec2Traits<__half> {
    using vec2_t = __half2;

    static __device__ __forceinline__ float to_float(const __half v) {
        return __half2float(v);
    }

    static __device__ __forceinline__ float2 to_float2(const vec2_t v2) {
        return __half22float2(v2);
    }

    static __device__ __forceinline__ __nv_fp8x2_e4m3 to_fp8x2(const vec2_t v2) {
        return __nv_fp8x2_e4m3(v2);
    }
};

__device__ __forceinline__ void find_req_and_tok_idx(
    int64_t t, const int32_t* __restrict__ cu_seqlens, int batch_size, int64_t uniform_q_len, int& req_idx, int& tok_in_req) {
    if (uniform_q_len > 0) {
        req_idx    = static_cast<int>(t / uniform_q_len);
        tok_in_req = static_cast<int>(t % uniform_q_len);
        return;
    }
    int lo = 0;
    int hi = batch_size;
    while (lo + 1 < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (cu_seqlens[mid] <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    req_idx    = lo;
    tok_in_req = static_cast<int>(t - cu_seqlens[lo]);
}

__device__ __forceinline__ int resolve_rope_pos(int64_t                       t,
                                                 int                           pair_idx,
                                                 int                           kv_pos,
                                                 const int32_t* __restrict__   position_ids,
                                                 int                           rope_style,
                                                 int64_t                       rope_offset,
                                                 int                           rope_index_factor,
                                                 int                           rope_mrope_dim1,
                                                 int                           rope_mrope_dim2,
                                                 int                           rope_mrope_dim3,
                                                 bool                          mrope_interleaved,
                                                 bool                          use_cached_decode_kv_pos) {
    if (use_cached_decode_kv_pos || position_ids == nullptr) {
        return kv_pos + static_cast<int>(rope_offset);
    }
    if (rope_style == ROPE_STYLE_MROPE && rope_index_factor == 3) {
        int axis = 0;
        if (mrope_interleaved) {
            const int mod3 = pair_idx % 3;
            if (mod3 == 1 && pair_idx < 3 * rope_mrope_dim2) {
                axis = 1;
            } else if (mod3 == 2 && pair_idx < 3 * rope_mrope_dim3) {
                axis = 2;
            }
        } else {
            if (pair_idx < rope_mrope_dim1) {
                axis = 0;
            } else if (pair_idx < rope_mrope_dim1 + rope_mrope_dim2) {
                axis = 1;
            } else {
                axis = 2;
            }
        }
        return position_ids[t * 3 + axis] + static_cast<int>(rope_offset);
    }
    if (rope_index_factor > 0) {
        return position_ids[t * rope_index_factor] + static_cast<int>(rope_offset);
    }
    return kv_pos + static_cast<int>(rope_offset);
}

__device__ __forceinline__ void eval_cos_sin(int                       pos,
                                             int                       pair_idx,
                                             int                       rope_dim,
                                             double                    rope_base,
                                             double                    rope_scale,
                                             const InvFreqTableF2&     freq_tbl,
                                             const float* __restrict__ rope_cache,
                                             int64_t                   rope_cache_len,
                                             float&                    c,
                                             float&                    s) {
    if (rope_cache != nullptr && pos >= 0 && pos < rope_cache_len) {
        const int64_t base = static_cast<int64_t>(pos) * rope_dim + pair_idx * 2;
        c                  = rope_cache[base];
        s                  = rope_cache[base + 1];
        return;
    }
    if (pair_idx < kMaxFreqPairs) {
        // Pure-FP32 Dekker TwoProd range reduction keeps < 1e-8 phase error up to 260K+
        // without touching SM103 1:64 FP64 hardware units.
        const float pf       = __int2float_rn(pos);
        const float prod_hi  = pf * freq_tbl.hi[pair_idx];
        const float prod_err = fmaf(pf, freq_tbl.hi[pair_idx], -prod_hi);
        const float k        = rintf(prod_hi);
        const float frac     = (prod_hi - k) + (prod_err + pf * freq_tbl.lo[pair_idx]);
        __sincosf(frac * kTwoPiF, &s, &c);
        return;
    }
    constexpr double kTwoPiD = 6.283185307179586476925286766559;
    const double     inv_freq =
        pow(rope_base, -2.0 * static_cast<double>(pair_idx) / static_cast<double>(rope_dim)) / rope_scale;
    const double cycles = static_cast<double>(pos) * inv_freq * kInvTwoPi;
    const double frac   = cycles - rint(cycles);
    __sincosf(static_cast<float>(frac * kTwoPiD), &s, &c);
}

__device__ __forceinline__ void resolve_token_kv_slot(int64_t                      t,
                                                      const int32_t* __restrict__  block_tables,
                                                      const int32_t* __restrict__  seq_lens,
                                                      const int32_t* __restrict__  cu_seqlens,
                                                      int64_t                      bt_stride,
                                                      int                          batch_size,
                                                      int64_t                      num_pages,
                                                      int                          max_blocks,
                                                      int                          page_size,
                                                      bool                         is_prefill,
                                                      int64_t                      uniform_q_len,
                                                      int&                         req_idx,
                                                      int&                         kv_pos,
                                                      int64_t&                     page_id,
                                                      int&                         blk_off) {
    int tok_in_req = 0;
    if (is_prefill) {
        find_req_and_tok_idx(t, cu_seqlens, batch_size, uniform_q_len, req_idx, tok_in_req);
    } else {
        req_idx = static_cast<int>(t);
    }
    if (req_idx < 0 || req_idx >= batch_size) {
        kv_pos  = -1;
        page_id = -1;
        blk_off = 0;
        return;
    }
    const int base_seq = (seq_lens != nullptr) ? seq_lens[req_idx] : 0;
    kv_pos             = is_prefill ? (base_seq + tok_in_req) : base_seq;
    page_id            = -1;
    blk_off            = 0;
    if (kv_pos >= 0) {
        const int blk_idx = kv_pos / page_size;
        if (blk_idx < max_blocks) {
            const int64_t pid =
                static_cast<int64_t>(block_tables[static_cast<int64_t>(req_idx) * bt_stride + blk_idx]);
            if (pid >= 0 && pid < num_pages) {
                page_id = pid;
                blk_off = kv_pos % page_size;
            }
        }
    }
}

template<typename scalar_t, bool CAN_VEC8>
__device__ __forceinline__ void copy_non_rope_tail_to_fp8(
    const scalar_t* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst, int lane, int start_elem, int head_dim) {
    using traits = Vec2Traits<scalar_t>;
    using vec2_t = typename traits::vec2_t;
    if constexpr (CAN_VEC8) {
        const int v_start = start_elem >> 3;
        const int v_end   = head_dim >> 3;
        for (int vi = v_start + lane; vi < v_end; vi += kWarpSize) {
            const int    d   = vi << 3;
            const uint4  v16 = *reinterpret_cast<const uint4*>(src + d);
            const vec2_t* b2 = reinterpret_cast<const vec2_t*>(&v16);
            __nv_fp8x2_e4m3 p2[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                p2[k] = traits::to_fp8x2(b2[k]);
            }
            *reinterpret_cast<uint2*>(dst + d) = *reinterpret_cast<const uint2*>(p2);
        }
    } else {
        const int p_start = start_elem >> 1;
        const int p_end   = head_dim >> 1;
        for (int p = p_start + lane; p < p_end; p += kWarpSize) {
            const int    d  = p << 1;
            const vec2_t v2 = *reinterpret_cast<const vec2_t*>(src + d);
            *reinterpret_cast<__nv_fp8x2_e4m3*>(dst + d) = traits::to_fp8x2(v2);
        }
    }
}

template<typename scalar_t, bool CAN_VEC8, bool PLUS_ONE, bool USE_SHARED_TRIG>
__device__ __forceinline__ void qk_norm_rope_tail_to_fp8(const scalar_t* __restrict__ src,
                                                          const scalar_t* __restrict__ gamma,
                                                          __nv_fp8_e4m3* __restrict__  dst,
                                                          const float* __restrict__    s_cos,
                                                          const float* __restrict__    s_sin,
                                                          int64_t                      t,
                                                          int                          kv_pos,
                                                          const int32_t* __restrict__  position_ids,
                                                          const float* __restrict__    rope_cache,
                                                          int64_t                      rope_cache_len,
                                                          const InvFreqTableF2&        freq_tbl,
                                                          int                          head_dim,
                                                          bool                         is_prefill,
                                                          int                          rope_style,
                                                          int                          rope_dim,
                                                          double                       rope_base,
                                                          double                       rope_scale,
                                                          int64_t                      rope_offset,
                                                          int                          rope_index_factor,
                                                          int                          rope_mrope_dim1,
                                                          int                          rope_mrope_dim2,
                                                          int                          rope_mrope_dim3,
                                                          bool                         mrope_interleaved,
                                                          float                        qk_norm_eps,
                                                          int                          lane) {
    using traits      = Vec2Traits<scalar_t>;
    using vec2_t      = typename traits::vec2_t;
    const int half_rope = rope_dim >> 1;
    const bool use_cached_decode_kv_pos =
        (!is_prefill && rope_cache != nullptr && (rope_style == ROPE_STYLE_BASE || rope_style == ROPE_STYLE_YARN));

    if constexpr (CAN_VEC8) {
        if (head_dim <= 256 && (rope_dim & 15) == 0 && half_rope <= 64) {
            const int vecs_per_head = head_dim >> 3;
            float     x_f[8];
            float     y_f[8];
            float     sum_sq = 0.0f;
            if (lane < vecs_per_head) {
                const int   d   = lane << 3;
                const uint4 v_x = *reinterpret_cast<const uint4*>(src + d);
                const uint4 v_g = *reinterpret_cast<const uint4*>(gamma + d);
                const auto* bx2 = reinterpret_cast<const vec2_t*>(&v_x);
                const auto* bg2 = reinterpret_cast<const vec2_t*>(&v_g);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 fx2 = traits::to_float2(bx2[k]);
                    const float2 fg2 = traits::to_float2(bg2[k]);
                    const float  g0  = PLUS_ONE ? (1.0f + fg2.x) : fg2.x;
                    const float  g1  = PLUS_ONE ? (1.0f + fg2.y) : fg2.y;
                    x_f[2 * k]       = fx2.x;
                    x_f[2 * k + 1]   = fx2.y;
                    y_f[2 * k]       = g0;
                    y_f[2 * k + 1]   = g1;
                    sum_sq           = fmaf(fx2.x, fx2.x, sum_sq);
                    sum_sq           = fmaf(fx2.y, fx2.y, sum_sq);
                }
            }
#pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
                sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
            }
            const float rstd = rsqrtf(sum_sq / static_cast<float>(head_dim) + qk_norm_eps);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                y_f[i] = x_f[i] * rstd * y_f[i];
            }

            const int hr_v = half_rope >> 3;
            if (hr_v > 0) {
                float c0 = 0.0f, s0 = 0.0f;
                float c1 = 0.0f, s1 = 0.0f;
                if constexpr (!USE_SHARED_TRIG) {
                    if (lane < half_rope) {
                        const int pos0 = resolve_rope_pos(t,
                                                          lane,
                                                          kv_pos,
                                                          position_ids,
                                                          rope_style,
                                                          rope_offset,
                                                          rope_index_factor,
                                                          rope_mrope_dim1,
                                                          rope_mrope_dim2,
                                                          rope_mrope_dim3,
                                                          mrope_interleaved,
                                                          use_cached_decode_kv_pos);
                        eval_cos_sin(
                            pos0, lane, rope_dim, rope_base, rope_scale, freq_tbl, rope_cache, rope_cache_len, c0, s0);
                        if (half_rope > 32 && (lane + 32) < half_rope) {
                            const int pos1 = resolve_rope_pos(t,
                                                              lane + 32,
                                                              kv_pos,
                                                              position_ids,
                                                              rope_style,
                                                              rope_offset,
                                                              rope_index_factor,
                                                              rope_mrope_dim1,
                                                              rope_mrope_dim2,
                                                              rope_mrope_dim3,
                                                              mrope_interleaved,
                                                              use_cached_decode_kv_pos);
                            eval_cos_sin(pos1,
                                         lane + 32,
                                         rope_dim,
                                         rope_base,
                                         rope_scale,
                                         freq_tbl,
                                         rope_cache,
                                         rope_cache_len,
                                         c1,
                                         s1);
                        }
                    }
                }
                const bool in_rope = (lane < 2 * hr_v);
                const bool first_h = (lane < hr_v);
                const int  partner = in_rope ? (first_h ? (lane + hr_v) : (lane - hr_v)) : lane;
                const int  p_base  = in_rope ? ((first_h ? lane : (lane - hr_v)) << 3) : 0;
                float      rot_f[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float y_other  = __shfl_sync(0xffffffffu, y_f[k], partner);
                    const int   freq_idx = p_base + k;
                    float       c        = 0.0f;
                    float       s        = 0.0f;
                    if constexpr (USE_SHARED_TRIG) {
                        if (in_rope) {
                            c = s_cos[freq_idx];
                            s = s_sin[freq_idx];
                        }
                    } else {
                        c = __shfl_sync(0xffffffffu, c0, freq_idx & 31);
                        s = __shfl_sync(0xffffffffu, s0, freq_idx & 31);
                        if (half_rope > 32) {
                            const float ck1 = __shfl_sync(0xffffffffu, c1, freq_idx & 31);
                            const float sk1 = __shfl_sync(0xffffffffu, s1, freq_idx & 31);
                            if (freq_idx >= 32) {
                                c = ck1;
                                s = sk1;
                            }
                        }
                    }
                    if (in_rope) {
                        rot_f[k] = first_h ? (y_f[k] * c - y_other * s) : (y_f[k] * c + y_other * s);
                    }
                }
                if (in_rope) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        y_f[k] = rot_f[k];
                    }
                }
            }

            if (lane < vecs_per_head) {
                __nv_fp8x2_storage_t out_fp8x2[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    out_fp8x2[k] =
                        __nv_cvt_float2_to_fp8x2(make_float2(y_f[2 * k], y_f[2 * k + 1]), __NV_SATFINITE, __NV_E4M3);
                }
                uint2 out_u2;
                std::memcpy(&out_u2, out_fp8x2, sizeof(out_u2));
                *reinterpret_cast<uint2*>(dst + (lane << 3)) = out_u2;
            }
            return;
        }
    }

    float sum_sq = 0.0f;
    for (int d = lane; d < head_dim; d += kWarpSize) {
        const float xv = traits::to_float(src[d]);
        sum_sq         = fmaf(xv, xv, sum_sq);
    }
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    }
    const float rstd = rsqrtf(sum_sq / static_cast<float>(head_dim) + qk_norm_eps);

    for (int p = lane; p < half_rope; p += kWarpSize) {
        float c, s;
        if constexpr (USE_SHARED_TRIG) {
            c = s_cos[p];
            s = s_sin[p];
        } else {
            const int pos = resolve_rope_pos(t,
                                             p,
                                             kv_pos,
                                             position_ids,
                                             rope_style,
                                             rope_offset,
                                             rope_index_factor,
                                             rope_mrope_dim1,
                                             rope_mrope_dim2,
                                             rope_mrope_dim3,
                                             mrope_interleaved,
                                             use_cached_decode_kv_pos);
            eval_cos_sin(pos, p, rope_dim, rope_base, rope_scale, freq_tbl, rope_cache, rope_cache_len, c, s);
        }
        const float g1 = PLUS_ONE ? (1.0f + traits::to_float(gamma[p])) : traits::to_float(gamma[p]);
        const float g2 =
            PLUS_ONE ? (1.0f + traits::to_float(gamma[p + half_rope])) : traits::to_float(gamma[p + half_rope]);
        const float x1     = traits::to_float(src[p]) * rstd * g1;
        const float x2     = traits::to_float(src[p + half_rope]) * rstd * g2;
        dst[p]             = __nv_fp8_e4m3(x1 * c - x2 * s);
        dst[p + half_rope] = __nv_fp8_e4m3(x2 * c + x1 * s);
    }
    for (int d = rope_dim + lane; d < head_dim; d += kWarpSize) {
        const float g = PLUS_ONE ? (1.0f + traits::to_float(gamma[d])) : traits::to_float(gamma[d]);
        dst[d]        = __nv_fp8_e4m3(traits::to_float(src[d]) * rstd * g);
    }
}

template<typename scalar_t, bool CAN_VEC8, bool HAS_QK_NORM = false, bool PLUS_ONE = false>
__global__ void fusedRopeFp8WarpNoSyncKernel(const scalar_t* __restrict__      qkv,
                                             __nv_fp8_e4m3* __restrict__       q_out,
                                             __nv_fp8_e4m3* __restrict__       kv_cache,
                                             const int32_t* __restrict__       block_tables,
                                             const int32_t* __restrict__       seq_lens,
                                             const int32_t* __restrict__       cu_seqlens,
                                             const int32_t* __restrict__       position_ids,
                                             const float* __restrict__         rope_cache,
                                             int64_t                           rope_cache_len,
                                             const __grid_constant__ InvFreqTableF2 freq_tbl,
                                             int64_t                           qkv_stride,
                                             int64_t                           q_out_stride,
                                             int64_t                           kv_page_stride,
                                             int64_t                           kv_kv_stride,
                                             int64_t                           kv_h_stride,
                                             int64_t                           kv_pos_stride,
                                             int64_t                           bt_stride,
                                             int                               batch_size,
                                             int64_t                           num_pages,
                                             int                               max_blocks,
                                             int                               head_num,
                                             int                               kv_head_num,
                                             int                               head_dim,
                                             int                               page_size,
                                             bool                              is_prefill,
                                             int64_t                           uniform_q_len,
                                             int                               rope_style,
                                             int                               rope_dim,
                                             double                            rope_base,
                                             double                            rope_scale,
                                             int64_t                           rope_offset,
                                             int                               rope_index_factor,
                                             int                               rope_mrope_dim1,
                                             int                               rope_mrope_dim2,
                                             int                               rope_mrope_dim3,
                                             bool                              mrope_interleaved,
                                             const scalar_t* __restrict__      q_ln_gamma,
                                             const scalar_t* __restrict__      k_ln_gamma,
                                             float                             qk_norm_eps) {
    using traits = Vec2Traits<scalar_t>;
    const int64_t t             = blockIdx.x;
    const int     warp_in_cta   = threadIdx.x >> 5;
    const int     lane          = threadIdx.x & 31;
    const int     warps_per_cta = blockDim.x >> 5;
    const int     h             = static_cast<int>(blockIdx.y) * warps_per_cta + warp_in_cta;
    if (h >= head_num + 2 * kv_head_num) {
        return;
    }

    pdl_grid_dependency_sync();

    int     req_idx = 0;
    int     kv_pos  = 0;
    int64_t page_id = -1;
    int     blk_off = 0;
    resolve_token_kv_slot(t,
                          block_tables,
                          seq_lens,
                          cu_seqlens,
                          bt_stride,
                          batch_size,
                          num_pages,
                          max_blocks,
                          page_size,
                          is_prefill,
                          uniform_q_len,
                          req_idx,
                          kv_pos,
                          page_id,
                          blk_off);
    if (req_idx < 0 || req_idx >= batch_size) {
        return;
    }

    const scalar_t* src        = qkv + t * qkv_stride + static_cast<int64_t>(h) * head_dim;
    __nv_fp8_e4m3*  dst        = nullptr;
    bool            apply_rope = false;
    bool            apply_norm = false;
    const scalar_t* norm_gamma = nullptr;
    if (h < head_num) {
        dst        = q_out + t * q_out_stride + static_cast<int64_t>(h) * head_dim;
        apply_rope = true;
        if constexpr (HAS_QK_NORM) {
            apply_norm = true;
            norm_gamma = q_ln_gamma;
        }
    } else {
        if (page_id < 0) {
            return;
        }
        const int kv_type = (h < head_num + kv_head_num) ? 0 : 1;
        const int kv_h    = (kv_type == 0) ? (h - head_num) : (h - head_num - kv_head_num);
        dst               = kv_cache + page_id * kv_page_stride + kv_type * kv_kv_stride
              + static_cast<int64_t>(kv_h) * kv_h_stride + static_cast<int64_t>(blk_off) * kv_pos_stride;
        apply_rope = (kv_type == 0);
        if constexpr (HAS_QK_NORM) {
            if (kv_type == 0) {
                apply_norm = true;
                norm_gamma = k_ln_gamma;
            }
        }
    }

    if constexpr (HAS_QK_NORM) {
        if (apply_norm) {
            qk_norm_rope_tail_to_fp8<scalar_t, CAN_VEC8, PLUS_ONE, false>(src,
                                                                           norm_gamma,
                                                                           dst,
                                                                           nullptr,
                                                                           nullptr,
                                                                           t,
                                                                           kv_pos,
                                                                           position_ids,
                                                                           rope_cache,
                                                                           rope_cache_len,
                                                                           freq_tbl,
                                                                           head_dim,
                                                                           is_prefill,
                                                                           rope_style,
                                                                           rope_dim,
                                                                           rope_base,
                                                                           rope_scale,
                                                                           rope_offset,
                                                                           rope_index_factor,
                                                                           rope_mrope_dim1,
                                                                           rope_mrope_dim2,
                                                                           rope_mrope_dim3,
                                                                           mrope_interleaved,
                                                                           qk_norm_eps,
                                                                           lane);
            pdl_trigger_launch_completion();
            return;
        }
    }

    if (apply_rope) {
        const int  half_rope = rope_dim >> 1;
        const bool use_cached_decode_kv_pos =
            (!is_prefill && rope_cache != nullptr && (rope_style == ROPE_STYLE_BASE || rope_style == ROPE_STYLE_YARN));
        for (int p = lane; p < half_rope; p += kWarpSize) {
            const int pos = resolve_rope_pos(t,
                                             p,
                                             kv_pos,
                                             position_ids,
                                             rope_style,
                                             rope_offset,
                                             rope_index_factor,
                                             rope_mrope_dim1,
                                             rope_mrope_dim2,
                                             rope_mrope_dim3,
                                             mrope_interleaved,
                                             use_cached_decode_kv_pos);
            float c, s;
            eval_cos_sin(pos, p, rope_dim, rope_base, rope_scale, freq_tbl, rope_cache, rope_cache_len, c, s);
            const float x1     = traits::to_float(src[p]);
            const float x2     = traits::to_float(src[p + half_rope]);
            dst[p]             = __nv_fp8_e4m3(x1 * c - x2 * s);
            dst[p + half_rope] = __nv_fp8_e4m3(x2 * c + x1 * s);
        }
    }
    copy_non_rope_tail_to_fp8<scalar_t, CAN_VEC8>(src, dst, lane, apply_rope ? rope_dim : 0, head_dim);
    pdl_trigger_launch_completion();
}

template<typename scalar_t, bool CAN_VEC8, bool HAS_QK_NORM = false, bool PLUS_ONE = false>
__global__ void fusedRopeFp8SharedTrigKernel(const scalar_t* __restrict__      qkv,
                                             __nv_fp8_e4m3* __restrict__       q_out,
                                             __nv_fp8_e4m3* __restrict__       kv_cache,
                                             const int32_t* __restrict__       block_tables,
                                             const int32_t* __restrict__       seq_lens,
                                             const int32_t* __restrict__       cu_seqlens,
                                             const int32_t* __restrict__       position_ids,
                                             const float* __restrict__         rope_cache,
                                             int64_t                           rope_cache_len,
                                             const __grid_constant__ InvFreqTableF2 freq_tbl,
                                             int64_t                           qkv_stride,
                                             int64_t                           q_out_stride,
                                             int64_t                           kv_page_stride,
                                             int64_t                           kv_kv_stride,
                                             int64_t                           kv_h_stride,
                                             int64_t                           kv_pos_stride,
                                             int64_t                           bt_stride,
                                             int                               batch_size,
                                             int64_t                           num_pages,
                                             int                               max_blocks,
                                             int                               head_num,
                                             int                               kv_head_num,
                                             int                               head_dim,
                                             int                               page_size,
                                             bool                              is_prefill,
                                             int64_t                           uniform_q_len,
                                             int                               rope_style,
                                             int                               rope_dim,
                                             double                            rope_base,
                                             double                            rope_scale,
                                             int64_t                           rope_offset,
                                             int                               rope_index_factor,
                                             int                               rope_mrope_dim1,
                                             int                               rope_mrope_dim2,
                                             int                               rope_mrope_dim3,
                                             bool                              mrope_interleaved,
                                             int                               heads_per_cta,
                                             const scalar_t* __restrict__      q_ln_gamma,
                                             const scalar_t* __restrict__      k_ln_gamma,
                                             float                             qk_norm_eps) {
    using traits = Vec2Traits<scalar_t>;
    const int64_t t           = blockIdx.x;
    const int     h_start     = static_cast<int>(blockIdx.y) * heads_per_cta;
    const int     total_heads = head_num + 2 * kv_head_num;
    const int     h_end       = min(h_start + heads_per_cta, total_heads);
    const int     tid         = threadIdx.x;
    const int     warp_id     = tid >> 5;
    const int     lane        = tid & 31;
    const int     num_warps   = blockDim.x >> 5;

    __shared__ int     s_req_idx;
    __shared__ int     s_kv_pos;
    __shared__ int64_t s_page_id;
    __shared__ int     s_blk_off;
    __shared__ float   s_cos[kMaxFreqPairs];
    __shared__ float   s_sin[kMaxFreqPairs];

    pdl_grid_dependency_sync();

    if (tid == 0) {
        int     req_idx = 0;
        int     kv_pos  = 0;
        int64_t page_id = -1;
        int     blk_off = 0;
        resolve_token_kv_slot(t,
                              block_tables,
                              seq_lens,
                              cu_seqlens,
                              bt_stride,
                              batch_size,
                              num_pages,
                              max_blocks,
                              page_size,
                              is_prefill,
                              uniform_q_len,
                              req_idx,
                              kv_pos,
                              page_id,
                              blk_off);
        s_req_idx = req_idx;
        s_kv_pos  = kv_pos;
        s_page_id = page_id;
        s_blk_off = blk_off;
    }
    __syncthreads();
    if (s_req_idx < 0 || s_req_idx >= batch_size) {
        return;
    }

    const int half_rope = rope_dim >> 1;
    if (tid < half_rope && h_start < head_num + kv_head_num) {
        const bool use_cached_decode_kv_pos =
            (!is_prefill && rope_cache != nullptr && (rope_style == ROPE_STYLE_BASE || rope_style == ROPE_STYLE_YARN));
        const int pos = resolve_rope_pos(t,
                                         tid,
                                         s_kv_pos,
                                         position_ids,
                                         rope_style,
                                         rope_offset,
                                         rope_index_factor,
                                         rope_mrope_dim1,
                                         rope_mrope_dim2,
                                         rope_mrope_dim3,
                                         mrope_interleaved,
                                         use_cached_decode_kv_pos);
        float c, s;
        eval_cos_sin(pos, tid, rope_dim, rope_base, rope_scale, freq_tbl, rope_cache, rope_cache_len, c, s);
        s_cos[tid] = c;
        s_sin[tid] = s;
    }
    __syncthreads();

    const int64_t page_id = s_page_id;
    const int     blk_off = s_blk_off;
    for (int h = h_start + warp_id; h < h_end; h += num_warps) {
        const scalar_t* src        = qkv + t * qkv_stride + static_cast<int64_t>(h) * head_dim;
        __nv_fp8_e4m3*  dst        = nullptr;
        bool            apply_rope = false;
        bool            apply_norm = false;
        const scalar_t* norm_gamma = nullptr;
        if (h < head_num) {
            dst        = q_out + t * q_out_stride + static_cast<int64_t>(h) * head_dim;
            apply_rope = true;
            if constexpr (HAS_QK_NORM) {
                apply_norm = true;
                norm_gamma = q_ln_gamma;
            }
        } else {
            if (page_id < 0) {
                continue;
            }
            const int kv_type = (h < head_num + kv_head_num) ? 0 : 1;
            const int kv_h    = (kv_type == 0) ? (h - head_num) : (h - head_num - kv_head_num);
            dst               = kv_cache + page_id * kv_page_stride + kv_type * kv_kv_stride
                  + static_cast<int64_t>(kv_h) * kv_h_stride + static_cast<int64_t>(blk_off) * kv_pos_stride;
            apply_rope = (kv_type == 0);
            if constexpr (HAS_QK_NORM) {
                if (kv_type == 0) {
                    apply_norm = true;
                    norm_gamma = k_ln_gamma;
                }
            }
        }

        if constexpr (HAS_QK_NORM) {
            if (apply_norm) {
                qk_norm_rope_tail_to_fp8<scalar_t, CAN_VEC8, PLUS_ONE, true>(src,
                                                                              norm_gamma,
                                                                              dst,
                                                                              s_cos,
                                                                              s_sin,
                                                                              t,
                                                                              s_kv_pos,
                                                                              position_ids,
                                                                              rope_cache,
                                                                              rope_cache_len,
                                                                              freq_tbl,
                                                                              head_dim,
                                                                              is_prefill,
                                                                              rope_style,
                                                                              rope_dim,
                                                                              rope_base,
                                                                              rope_scale,
                                                                              rope_offset,
                                                                              rope_index_factor,
                                                                              rope_mrope_dim1,
                                                                              rope_mrope_dim2,
                                                                              rope_mrope_dim3,
                                                                              mrope_interleaved,
                                                                              qk_norm_eps,
                                                                              lane);
                continue;
            }
        }

        if (apply_rope) {
            for (int p = lane; p < half_rope; p += kWarpSize) {
                const float x1     = traits::to_float(src[p]);
                const float x2     = traits::to_float(src[p + half_rope]);
                const float c      = s_cos[p];
                const float s      = s_sin[p];
                dst[p]             = __nv_fp8_e4m3(x1 * c - x2 * s);
                dst[p + half_rope] = __nv_fp8_e4m3(x2 * c + x1 * s);
            }
        }
        copy_non_rope_tail_to_fp8<scalar_t, CAN_VEC8>(src, dst, lane, apply_rope ? rope_dim : 0, head_dim);
    }
    __syncthreads();
    if (tid == 0) {
        pdl_trigger_launch_completion();
    }
}

template<typename scalar_t, bool CAN_VEC8, bool HAS_QK_NORM, bool PLUS_ONE>
void launch_fused_rope_fp8(const scalar_t*         qkv_ptr,
                           __nv_fp8_e4m3*          q_out_ptr,
                           __nv_fp8_e4m3*          kv_cache_ptr,
                           const int32_t*          block_tables_ptr,
                           const int32_t*          seq_lens_ptr,
                           const int32_t*          cu_seqlens_ptr,
                           const int32_t*          position_ids_ptr,
                           const float*            rope_cache_ptr,
                           int64_t                 rope_cache_len,
                           const InvFreqTableF2&   freq_tbl,
                           int64_t                 total_tokens,
                           int64_t                 qkv_stride,
                           int64_t                 q_out_stride,
                           int64_t                 kv_page_stride,
                           int64_t                 kv_kv_stride,
                           int64_t                 kv_h_stride,
                           int64_t                 kv_pos_stride,
                           int64_t                 bt_stride,
                           int                     batch_size,
                           int64_t                 num_pages,
                           int                     max_blocks,
                           int                     head_num,
                           int                     kv_head_num,
                           int                     head_dim,
                           int                     page_size,
                           bool                    is_prefill,
                           int64_t                 uniform_q_len,
                           int                     rope_style,
                           int                     rope_dim,
                           double                  rope_base,
                           double                  rope_scale,
                           int64_t                 rope_offset,
                           int                     rope_index_factor,
                           int                     rope_mrope_dim1,
                           int                     rope_mrope_dim2,
                           int                     rope_mrope_dim3,
                           bool                    mrope_interleaved,
                           const scalar_t*         q_ln_gamma_ptr,
                           const scalar_t*         k_ln_gamma_ptr,
                           float                   qk_norm_eps,
                           cudaStream_t            stream) {
    const int total_heads = head_num + 2 * kv_head_num;
    const int half_rope   = rope_dim >> 1;
    // Small batches (<= 64 tokens) avoid CTA barrier sync via 4-warp zero-sync CTAs;
    // larger batches amortize trig evaluation once per 8 heads in shared memory.
    if (total_tokens <= 64 || half_rope > kMaxFreqPairs) {
        const dim3 grid(static_cast<unsigned int>(total_tokens),
                        static_cast<unsigned int>((total_heads + kNoSyncHeadsCta - 1) / kNoSyncHeadsCta));
        LAUNCH_KERNEL_WITH_PDL((fusedRopeFp8WarpNoSyncKernel<scalar_t, CAN_VEC8, HAS_QK_NORM, PLUS_ONE>),
                               grid,
                               kCtaThreads,
                               0,
                               stream,
                               qkv_ptr,
                               q_out_ptr,
                               kv_cache_ptr,
                               block_tables_ptr,
                               seq_lens_ptr,
                               cu_seqlens_ptr,
                               position_ids_ptr,
                               rope_cache_ptr,
                               rope_cache_len,
                               freq_tbl,
                               qkv_stride,
                               q_out_stride,
                               kv_page_stride,
                               kv_kv_stride,
                               kv_h_stride,
                               kv_pos_stride,
                               bt_stride,
                               batch_size,
                               num_pages,
                               max_blocks,
                               head_num,
                               kv_head_num,
                               head_dim,
                               page_size,
                               is_prefill,
                               uniform_q_len,
                               rope_style,
                               rope_dim,
                               rope_base,
                               rope_scale,
                               rope_offset,
                               rope_index_factor,
                               rope_mrope_dim1,
                               rope_mrope_dim2,
                               rope_mrope_dim3,
                               mrope_interleaved,
                               q_ln_gamma_ptr,
                               k_ln_gamma_ptr,
                               qk_norm_eps);
    } else {
        const dim3 grid(static_cast<unsigned int>(total_tokens),
                        static_cast<unsigned int>((total_heads + kSharedHeadsCta - 1) / kSharedHeadsCta));
        LAUNCH_KERNEL_WITH_PDL((fusedRopeFp8SharedTrigKernel<scalar_t, CAN_VEC8, HAS_QK_NORM, PLUS_ONE>),
                               grid,
                               kCtaThreads,
                               0,
                               stream,
                               qkv_ptr,
                               q_out_ptr,
                               kv_cache_ptr,
                               block_tables_ptr,
                               seq_lens_ptr,
                               cu_seqlens_ptr,
                               position_ids_ptr,
                               rope_cache_ptr,
                               rope_cache_len,
                               freq_tbl,
                               qkv_stride,
                               q_out_stride,
                               kv_page_stride,
                               kv_kv_stride,
                               kv_h_stride,
                               kv_pos_stride,
                               bt_stride,
                               batch_size,
                               num_pages,
                               max_blocks,
                               head_num,
                               kv_head_num,
                               head_dim,
                               page_size,
                               is_prefill,
                               uniform_q_len,
                               rope_style,
                               rope_dim,
                               rope_base,
                               rope_scale,
                               rope_offset,
                               rope_index_factor,
                               rope_mrope_dim1,
                               rope_mrope_dim2,
                               rope_mrope_dim3,
                               mrope_interleaved,
                               kSharedHeadsCta,
                               q_ln_gamma_ptr,
                               k_ln_gamma_ptr,
                               qk_norm_eps);
    }
}

template<typename scalar_t, bool HAS_QK_NORM, bool PLUS_ONE>
void dispatch_vec8(const scalar_t*       qkv_ptr,
                   __nv_fp8_e4m3*        q_out_ptr,
                   __nv_fp8_e4m3*        kv_cache_ptr,
                   const int32_t*        block_tables_ptr,
                   const int32_t*        seq_lens_ptr,
                   const int32_t*        cu_seqlens_ptr,
                   const int32_t*        position_ids_ptr,
                   const float*          rope_cache_ptr,
                   int64_t               rope_cache_len,
                   const InvFreqTableF2& freq_tbl,
                   int64_t               total_tokens,
                   int64_t               qkv_stride,
                   int64_t               q_out_stride,
                   int64_t               kv_page_stride,
                   int64_t               kv_kv_stride,
                   int64_t               kv_h_stride,
                   int64_t               kv_pos_stride,
                   int64_t               bt_stride,
                   int                   batch_size,
                   int64_t               num_pages,
                   int                   max_blocks,
                   int                   head_num,
                   int                   kv_head_num,
                   int                   head_dim,
                   int                   page_size,
                   bool                  is_prefill,
                   int64_t               uniform_q_len,
                   int                   rope_style,
                   int                   rope_dim,
                   double                rope_base,
                   double                rope_scale,
                   int64_t               rope_offset,
                   int                   rope_index_factor,
                   int                   rope_mrope_dim1,
                   int                   rope_mrope_dim2,
                   int                   rope_mrope_dim3,
                   bool                  mrope_interleaved,
                   const scalar_t*       q_ln_gamma_ptr,
                   const scalar_t*       k_ln_gamma_ptr,
                   float                 qk_norm_eps,
                   bool                  can_vec8,
                   cudaStream_t          stream) {
    if (can_vec8) {
        launch_fused_rope_fp8<scalar_t, true, HAS_QK_NORM, PLUS_ONE>(qkv_ptr,
                                                                     q_out_ptr,
                                                                     kv_cache_ptr,
                                                                     block_tables_ptr,
                                                                     seq_lens_ptr,
                                                                     cu_seqlens_ptr,
                                                                     position_ids_ptr,
                                                                     rope_cache_ptr,
                                                                     rope_cache_len,
                                                                     freq_tbl,
                                                                     total_tokens,
                                                                     qkv_stride,
                                                                     q_out_stride,
                                                                     kv_page_stride,
                                                                     kv_kv_stride,
                                                                     kv_h_stride,
                                                                     kv_pos_stride,
                                                                     bt_stride,
                                                                     batch_size,
                                                                     num_pages,
                                                                     max_blocks,
                                                                     head_num,
                                                                     kv_head_num,
                                                                     head_dim,
                                                                     page_size,
                                                                     is_prefill,
                                                                     uniform_q_len,
                                                                     rope_style,
                                                                     rope_dim,
                                                                     rope_base,
                                                                     rope_scale,
                                                                     rope_offset,
                                                                     rope_index_factor,
                                                                     rope_mrope_dim1,
                                                                     rope_mrope_dim2,
                                                                     rope_mrope_dim3,
                                                                     mrope_interleaved,
                                                                     q_ln_gamma_ptr,
                                                                     k_ln_gamma_ptr,
                                                                     qk_norm_eps,
                                                                     stream);
    } else {
        launch_fused_rope_fp8<scalar_t, false, HAS_QK_NORM, PLUS_ONE>(qkv_ptr,
                                                                      q_out_ptr,
                                                                      kv_cache_ptr,
                                                                      block_tables_ptr,
                                                                      seq_lens_ptr,
                                                                      cu_seqlens_ptr,
                                                                      position_ids_ptr,
                                                                      rope_cache_ptr,
                                                                      rope_cache_len,
                                                                      freq_tbl,
                                                                      total_tokens,
                                                                      qkv_stride,
                                                                      q_out_stride,
                                                                      kv_page_stride,
                                                                      kv_kv_stride,
                                                                      kv_h_stride,
                                                                      kv_pos_stride,
                                                                      bt_stride,
                                                                      batch_size,
                                                                      num_pages,
                                                                      max_blocks,
                                                                      head_num,
                                                                      kv_head_num,
                                                                      head_dim,
                                                                      page_size,
                                                                      is_prefill,
                                                                      uniform_q_len,
                                                                      rope_style,
                                                                      rope_dim,
                                                                      rope_base,
                                                                      rope_scale,
                                                                      rope_offset,
                                                                      rope_index_factor,
                                                                      rope_mrope_dim1,
                                                                      rope_mrope_dim2,
                                                                      rope_mrope_dim3,
                                                                      mrope_interleaved,
                                                                      q_ln_gamma_ptr,
                                                                      k_ln_gamma_ptr,
                                                                      qk_norm_eps,
                                                                      stream);
    }
}

template<typename scalar_t>
void dispatch_norm_and_vec8(const scalar_t*       qkv_ptr,
                            __nv_fp8_e4m3*        q_out_ptr,
                            __nv_fp8_e4m3*        kv_cache_ptr,
                            const int32_t*        block_tables_ptr,
                            const int32_t*        seq_lens_ptr,
                            const int32_t*        cu_seqlens_ptr,
                            const int32_t*        position_ids_ptr,
                            const float*          rope_cache_ptr,
                            int64_t               rope_cache_len,
                            const InvFreqTableF2& freq_tbl,
                            int64_t               total_tokens,
                            int64_t               qkv_stride,
                            int64_t               q_out_stride,
                            int64_t               kv_page_stride,
                            int64_t               kv_kv_stride,
                            int64_t               kv_h_stride,
                            int64_t               kv_pos_stride,
                            int64_t               bt_stride,
                            int                   batch_size,
                            int64_t               num_pages,
                            int                   max_blocks,
                            int                   head_num,
                            int                   kv_head_num,
                            int                   head_dim,
                            int                   page_size,
                            bool                  is_prefill,
                            int64_t               uniform_q_len,
                            int                   rope_style,
                            int                   rope_dim,
                            double                rope_base,
                            double                rope_scale,
                            int64_t               rope_offset,
                            int                   rope_index_factor,
                            int                   rope_mrope_dim1,
                            int                   rope_mrope_dim2,
                            int                   rope_mrope_dim3,
                            bool                  mrope_interleaved,
                            bool                  has_qk_norm,
                            bool                  qk_norm_plus_one,
                            const scalar_t*       q_ln_gamma_ptr,
                            const scalar_t*       k_ln_gamma_ptr,
                            float                 qk_norm_eps,
                            bool                  can_vec8,
                            cudaStream_t          stream) {
    if (!has_qk_norm) {
        dispatch_vec8<scalar_t, false, false>(qkv_ptr,
                                              q_out_ptr,
                                              kv_cache_ptr,
                                              block_tables_ptr,
                                              seq_lens_ptr,
                                              cu_seqlens_ptr,
                                              position_ids_ptr,
                                              rope_cache_ptr,
                                              rope_cache_len,
                                              freq_tbl,
                                              total_tokens,
                                              qkv_stride,
                                              q_out_stride,
                                              kv_page_stride,
                                              kv_kv_stride,
                                              kv_h_stride,
                                              kv_pos_stride,
                                              bt_stride,
                                              batch_size,
                                              num_pages,
                                              max_blocks,
                                              head_num,
                                              kv_head_num,
                                              head_dim,
                                              page_size,
                                              is_prefill,
                                              uniform_q_len,
                                              rope_style,
                                              rope_dim,
                                              rope_base,
                                              rope_scale,
                                              rope_offset,
                                              rope_index_factor,
                                              rope_mrope_dim1,
                                              rope_mrope_dim2,
                                              rope_mrope_dim3,
                                              mrope_interleaved,
                                              nullptr,
                                              nullptr,
                                              0.0f,
                                              can_vec8,
                                              stream);
    } else if (qk_norm_plus_one) {
        dispatch_vec8<scalar_t, true, true>(qkv_ptr,
                                            q_out_ptr,
                                            kv_cache_ptr,
                                            block_tables_ptr,
                                            seq_lens_ptr,
                                            cu_seqlens_ptr,
                                            position_ids_ptr,
                                            rope_cache_ptr,
                                            rope_cache_len,
                                            freq_tbl,
                                            total_tokens,
                                            qkv_stride,
                                            q_out_stride,
                                            kv_page_stride,
                                            kv_kv_stride,
                                            kv_h_stride,
                                            kv_pos_stride,
                                            bt_stride,
                                            batch_size,
                                            num_pages,
                                            max_blocks,
                                            head_num,
                                            kv_head_num,
                                            head_dim,
                                            page_size,
                                            is_prefill,
                                            uniform_q_len,
                                            rope_style,
                                            rope_dim,
                                            rope_base,
                                            rope_scale,
                                            rope_offset,
                                            rope_index_factor,
                                            rope_mrope_dim1,
                                            rope_mrope_dim2,
                                            rope_mrope_dim3,
                                            mrope_interleaved,
                                            q_ln_gamma_ptr,
                                            k_ln_gamma_ptr,
                                            qk_norm_eps,
                                            can_vec8,
                                            stream);
    } else {
        dispatch_vec8<scalar_t, true, false>(qkv_ptr,
                                             q_out_ptr,
                                             kv_cache_ptr,
                                             block_tables_ptr,
                                             seq_lens_ptr,
                                             cu_seqlens_ptr,
                                             position_ids_ptr,
                                             rope_cache_ptr,
                                             rope_cache_len,
                                             freq_tbl,
                                             total_tokens,
                                             qkv_stride,
                                             q_out_stride,
                                             kv_page_stride,
                                             kv_kv_stride,
                                             kv_h_stride,
                                             kv_pos_stride,
                                             bt_stride,
                                             batch_size,
                                             num_pages,
                                             max_blocks,
                                             head_num,
                                             kv_head_num,
                                             head_dim,
                                             page_size,
                                             is_prefill,
                                             uniform_q_len,
                                             rope_style,
                                             rope_dim,
                                             rope_base,
                                             rope_scale,
                                             rope_offset,
                                             rope_index_factor,
                                             rope_mrope_dim1,
                                             rope_mrope_dim2,
                                             rope_mrope_dim3,
                                             mrope_interleaved,
                                             q_ln_gamma_ptr,
                                             k_ln_gamma_ptr,
                                             qk_norm_eps,
                                             can_vec8,
                                             stream);
    }
}

torch::Tensor fused_rope_fp8_kvcache_impl(const torch::Tensor&                qkv,
                                          const torch::Tensor&                kv_cache,
                                          const torch::Tensor&                block_tables,
                                          const c10::optional<torch::Tensor>& seq_lens,
                                          const c10::optional<torch::Tensor>& cu_seqlens,
                                          const c10::optional<torch::Tensor>& position_ids,
                                          const c10::optional<torch::Tensor>& rope_cache,
                                          const c10::optional<torch::Tensor>& q_ln_gamma,
                                          const c10::optional<torch::Tensor>& k_ln_gamma,
                                          double                              qk_norm_eps,
                                          bool                                qk_norm_plus_one,
                                          int64_t                             head_num,
                                          int64_t                             kv_head_num,
                                          int64_t                             head_dim,
                                          int64_t                             page_size,
                                          bool                                is_prefill,
                                          int64_t                             uniform_q_len,
                                          int64_t                             rope_style,
                                          int64_t                             rope_dim,
                                          double                              rope_base,
                                          double                              rope_scale,
                                          int64_t                             rope_offset,
                                          int64_t                             rope_index_factor,
                                          int64_t                             rope_mrope_dim1,
                                          int64_t                             rope_mrope_dim2,
                                          int64_t                             rope_mrope_dim3,
                                          bool                                mrope_interleaved) {
    TORCH_CHECK(qkv.is_cuda() && kv_cache.is_cuda() && block_tables.is_cuda(),
                "fused_rope_fp8_kvcache requires CUDA tensors");
    TORCH_CHECK(qkv.dim() == 2 && qkv.stride(1) == 1,
                "fused_rope_fp8_kvcache requires 2D QKV with unit inner stride");
    TORCH_CHECK(head_dim > 0 && (head_dim % 2) == 0,
                "fused_rope_fp8_kvcache requires positive even head_dim");
    TORCH_CHECK(rope_dim >= 0 && rope_dim <= head_dim && (rope_dim % 2) == 0,
                "fused_rope_fp8_kvcache requires even rope_dim <= head_dim");
    TORCH_CHECK(qkv.size(1) >= (head_num + 2 * kv_head_num) * head_dim,
                "fused_rope_fp8_kvcache QKV width too small");
    TORCH_CHECK(kv_cache.scalar_type() == torch::kFloat8_e4m3fn && kv_cache.dim() == 5 && kv_cache.stride(4) == 1,
                "fused_rope_fp8_kvcache requires 5D float8_e4m3fn HND kv_cache");
    TORCH_CHECK(kv_cache.size(1) == 2 && kv_cache.size(2) == kv_head_num && kv_cache.size(3) == page_size
                    && kv_cache.size(4) == head_dim,
                "fused_rope_fp8_kvcache kv_cache shape mismatch");
    TORCH_CHECK(block_tables.scalar_type() == torch::kInt32 && block_tables.dim() == 2 && block_tables.stride(1) == 1,
                "fused_rope_fp8_kvcache requires 2D int32 block_tables with unit inner stride");
    TORCH_CHECK(page_size > 0 && rope_scale > 0.0, "fused_rope_fp8_kvcache requires positive page_size and rope_scale");

    const bool has_q_norm = q_ln_gamma.has_value() && q_ln_gamma->defined() && q_ln_gamma->numel() > 0;
    const bool has_k_norm = k_ln_gamma.has_value() && k_ln_gamma->defined() && k_ln_gamma->numel() > 0;
    TORCH_CHECK(has_q_norm == has_k_norm,
                "fused_rope_qk_rmsnorm_fp8_kvcache requires both q_ln_gamma and k_ln_gamma");
    const void* q_gamma_raw = nullptr;
    const void* k_gamma_raw = nullptr;
    if (has_q_norm) {
        TORCH_CHECK(q_ln_gamma->is_cuda() && k_ln_gamma->is_cuda() && q_ln_gamma->device() == qkv.device()
                        && k_ln_gamma->device() == qkv.device(),
                    "fused_rope_qk_rmsnorm_fp8_kvcache gammas must be on QKV CUDA device");
        TORCH_CHECK(q_ln_gamma->scalar_type() == qkv.scalar_type() && k_ln_gamma->scalar_type() == qkv.scalar_type(),
                    "fused_rope_qk_rmsnorm_fp8_kvcache gamma dtype must match QKV");
        TORCH_CHECK(q_ln_gamma->dim() == 1 && q_ln_gamma->size(0) == head_dim && q_ln_gamma->stride(0) == 1
                        && k_ln_gamma->dim() == 1 && k_ln_gamma->size(0) == head_dim && k_ln_gamma->stride(0) == 1,
                    "fused_rope_qk_rmsnorm_fp8_kvcache gammas must be contiguous [head_dim]");
        q_gamma_raw = q_ln_gamma->data_ptr();
        k_gamma_raw = k_ln_gamma->data_ptr();
    }

    const int64_t total_tokens = qkv.size(0);
    auto          q_out = torch::empty({total_tokens, head_num, head_dim}, qkv.options().dtype(torch::kFloat8_e4m3fn));
    if (total_tokens == 0 || block_tables.size(0) == 0) {
        return q_out;
    }

    const int32_t* seq_lens_ptr = nullptr;
    if (seq_lens.has_value() && seq_lens->defined() && seq_lens->numel() > 0) {
        TORCH_CHECK(seq_lens->is_cuda() && seq_lens->scalar_type() == torch::kInt32 && seq_lens->is_contiguous(),
                    "fused_rope_fp8_kvcache seq_lens must be contiguous CUDA int32");
        seq_lens_ptr = seq_lens->data_ptr<int32_t>();
    }

    const int32_t* cu_seqlens_ptr = nullptr;
    if (is_prefill && uniform_q_len <= 0) {
        TORCH_CHECK(cu_seqlens.has_value() && cu_seqlens->defined() && cu_seqlens->is_cuda()
                        && cu_seqlens->scalar_type() == torch::kInt32 && cu_seqlens->is_contiguous(),
                    "fused_rope_fp8_kvcache variable-length prefill requires contiguous CUDA int32 cu_seqlens");
        TORCH_CHECK(cu_seqlens->numel() == block_tables.size(0) + 1,
                    "fused_rope_fp8_kvcache cu_seqlens length mismatch");
        cu_seqlens_ptr = cu_seqlens->data_ptr<int32_t>();
    }

    const int32_t* position_ids_ptr = nullptr;
    if (position_ids.has_value() && position_ids->defined() && position_ids->numel() > 0) {
        TORCH_CHECK(position_ids->is_cuda() && position_ids->scalar_type() == torch::kInt32
                        && position_ids->is_contiguous(),
                    "fused_rope_fp8_kvcache position_ids must be contiguous CUDA int32");
        position_ids_ptr = position_ids->data_ptr<int32_t>();
    }

    const float* rope_cache_ptr = nullptr;
    int64_t      rope_cache_len = 0;
    if (rope_cache.has_value() && rope_cache->defined() && rope_cache->numel() > 0) {
        TORCH_CHECK(rope_cache->is_cuda() && rope_cache->scalar_type() == torch::kFloat32
                        && rope_cache->dim() == 2 && rope_cache->is_contiguous() && rope_cache->size(1) == rope_dim,
                    "fused_rope_fp8_kvcache rope_cache must be contiguous CUDA float32 [max_pos, rope_dim]");
        rope_cache_ptr = rope_cache->data_ptr<float>();
        rope_cache_len = rope_cache->size(0);
    }

    const at::cuda::CUDAGuard device_guard(qkv.device());
    cudaStream_t               stream        = at::cuda::getCurrentCUDAStream();
    const InvFreqTableF2       freq_tbl      = buildInvFreqTable(static_cast<int>(rope_dim), rope_base, rope_scale);
    const bool                 gamma_aligned = (!has_q_norm)
                               || (((reinterpret_cast<uintptr_t>(q_gamma_raw) & 15) == 0)
                                   && ((reinterpret_cast<uintptr_t>(k_gamma_raw) & 15) == 0));
    const bool can_vec8 =
        gamma_aligned && ((head_dim & 7) == 0) && ((rope_dim & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(qkv.data_ptr()) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(q_out.data_ptr()) & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) & 7) == 0) && ((qkv.stride(0) & 7) == 0)
        && ((q_out.stride(0) & 7) == 0) && ((kv_cache.stride(0) & 7) == 0) && ((kv_cache.stride(1) & 7) == 0)
        && ((kv_cache.stride(2) & 7) == 0) && ((kv_cache.stride(3) & 7) == 0);

    if (qkv.scalar_type() == torch::kBFloat16) {
        dispatch_norm_and_vec8<__nv_bfloat16>(reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                                              reinterpret_cast<__nv_fp8_e4m3*>(q_out.data_ptr()),
                                              reinterpret_cast<__nv_fp8_e4m3*>(kv_cache.data_ptr()),
                                              block_tables.data_ptr<int32_t>(),
                                              seq_lens_ptr,
                                              cu_seqlens_ptr,
                                              position_ids_ptr,
                                              rope_cache_ptr,
                                              rope_cache_len,
                                              freq_tbl,
                                              total_tokens,
                                              qkv.stride(0),
                                              q_out.stride(0),
                                              kv_cache.stride(0),
                                              kv_cache.stride(1),
                                              kv_cache.stride(2),
                                              kv_cache.stride(3),
                                              block_tables.stride(0),
                                              static_cast<int>(block_tables.size(0)),
                                              kv_cache.size(0),
                                              static_cast<int>(block_tables.size(1)),
                                              static_cast<int>(head_num),
                                              static_cast<int>(kv_head_num),
                                              static_cast<int>(head_dim),
                                              static_cast<int>(page_size),
                                              is_prefill,
                                              uniform_q_len,
                                              static_cast<int>(rope_style),
                                              static_cast<int>(rope_dim),
                                              rope_base,
                                              rope_scale,
                                              rope_offset,
                                              static_cast<int>(rope_index_factor),
                                              static_cast<int>(rope_mrope_dim1),
                                              static_cast<int>(rope_mrope_dim2),
                                              static_cast<int>(rope_mrope_dim3),
                                              mrope_interleaved,
                                              has_q_norm,
                                              qk_norm_plus_one,
                                              reinterpret_cast<const __nv_bfloat16*>(q_gamma_raw),
                                              reinterpret_cast<const __nv_bfloat16*>(k_gamma_raw),
                                              static_cast<float>(qk_norm_eps),
                                              can_vec8,
                                              stream);
    } else if (qkv.scalar_type() == torch::kHalf) {
        dispatch_norm_and_vec8<__half>(reinterpret_cast<const __half*>(qkv.data_ptr()),
                                       reinterpret_cast<__nv_fp8_e4m3*>(q_out.data_ptr()),
                                       reinterpret_cast<__nv_fp8_e4m3*>(kv_cache.data_ptr()),
                                       block_tables.data_ptr<int32_t>(),
                                       seq_lens_ptr,
                                       cu_seqlens_ptr,
                                       position_ids_ptr,
                                       rope_cache_ptr,
                                       rope_cache_len,
                                       freq_tbl,
                                       total_tokens,
                                       qkv.stride(0),
                                       q_out.stride(0),
                                       kv_cache.stride(0),
                                       kv_cache.stride(1),
                                       kv_cache.stride(2),
                                       kv_cache.stride(3),
                                       block_tables.stride(0),
                                       static_cast<int>(block_tables.size(0)),
                                       kv_cache.size(0),
                                       static_cast<int>(block_tables.size(1)),
                                       static_cast<int>(head_num),
                                       static_cast<int>(kv_head_num),
                                       static_cast<int>(head_dim),
                                       static_cast<int>(page_size),
                                       is_prefill,
                                       uniform_q_len,
                                       static_cast<int>(rope_style),
                                       static_cast<int>(rope_dim),
                                       rope_base,
                                       rope_scale,
                                       rope_offset,
                                       static_cast<int>(rope_index_factor),
                                       static_cast<int>(rope_mrope_dim1),
                                       static_cast<int>(rope_mrope_dim2),
                                       static_cast<int>(rope_mrope_dim3),
                                       mrope_interleaved,
                                       has_q_norm,
                                       qk_norm_plus_one,
                                       reinterpret_cast<const __half*>(q_gamma_raw),
                                       reinterpret_cast<const __half*>(k_gamma_raw),
                                       static_cast<float>(qk_norm_eps),
                                       can_vec8,
                                       stream);
    } else {
        TORCH_CHECK(false, "fused_rope_fp8_kvcache supports only BFloat16 and Float16 QKV");
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return q_out;
}

}  // namespace

torch::Tensor fused_rope_fp8_kvcache(const torch::Tensor&                qkv,
                                     const torch::Tensor&                kv_cache,
                                     const torch::Tensor&                block_tables,
                                     const c10::optional<torch::Tensor>& seq_lens,
                                     const c10::optional<torch::Tensor>& cu_seqlens,
                                     const c10::optional<torch::Tensor>& position_ids,
                                     const c10::optional<torch::Tensor>& rope_cache,
                                     int64_t                             head_num,
                                     int64_t                             kv_head_num,
                                     int64_t                             head_dim,
                                     int64_t                             page_size,
                                     bool                                is_prefill,
                                     int64_t                             uniform_q_len,
                                     int64_t                             rope_style,
                                     int64_t                             rope_dim,
                                     double                              rope_base,
                                     double                              rope_scale,
                                     int64_t                             rope_offset,
                                     int64_t                             rope_index_factor,
                                     int64_t                             rope_mrope_dim1,
                                     int64_t                             rope_mrope_dim2,
                                     int64_t                             rope_mrope_dim3,
                                     bool                                mrope_interleaved) {
    return fused_rope_fp8_kvcache_impl(qkv,
                                       kv_cache,
                                       block_tables,
                                       seq_lens,
                                       cu_seqlens,
                                       position_ids,
                                       rope_cache,
                                       c10::nullopt,
                                       c10::nullopt,
                                       1e-6,
                                       false,
                                       head_num,
                                       kv_head_num,
                                       head_dim,
                                       page_size,
                                       is_prefill,
                                       uniform_q_len,
                                       rope_style,
                                       rope_dim,
                                       rope_base,
                                       rope_scale,
                                       rope_offset,
                                       rope_index_factor,
                                       rope_mrope_dim1,
                                       rope_mrope_dim2,
                                       rope_mrope_dim3,
                                       mrope_interleaved);
}

torch::Tensor fused_rope_qk_rmsnorm_fp8_kvcache(const torch::Tensor&                qkv,
                                                const torch::Tensor&                kv_cache,
                                                const torch::Tensor&                block_tables,
                                                const c10::optional<torch::Tensor>& seq_lens,
                                                const c10::optional<torch::Tensor>& cu_seqlens,
                                                const c10::optional<torch::Tensor>& position_ids,
                                                const c10::optional<torch::Tensor>& rope_cache,
                                                const c10::optional<torch::Tensor>& q_ln_gamma,
                                                const c10::optional<torch::Tensor>& k_ln_gamma,
                                                double                              qk_norm_eps,
                                                bool                                qk_norm_plus_one,
                                                int64_t                             head_num,
                                                int64_t                             kv_head_num,
                                                int64_t                             head_dim,
                                                int64_t                             page_size,
                                                bool                                is_prefill,
                                                int64_t                             uniform_q_len,
                                                int64_t                             rope_style,
                                                int64_t                             rope_dim,
                                                double                              rope_base,
                                                double                              rope_scale,
                                                int64_t                             rope_offset,
                                                int64_t                             rope_index_factor,
                                                int64_t                             rope_mrope_dim1,
                                                int64_t                             rope_mrope_dim2,
                                                int64_t                             rope_mrope_dim3,
                                                bool                                mrope_interleaved) {
    return fused_rope_fp8_kvcache_impl(qkv,
                                       kv_cache,
                                       block_tables,
                                       seq_lens,
                                       cu_seqlens,
                                       position_ids,
                                       rope_cache,
                                       q_ln_gamma,
                                       k_ln_gamma,
                                       qk_norm_eps,
                                       qk_norm_plus_one,
                                       head_num,
                                       kv_head_num,
                                       head_dim,
                                       page_size,
                                       is_prefill,
                                       uniform_q_len,
                                       rope_style,
                                       rope_dim,
                                       rope_base,
                                       rope_scale,
                                       rope_offset,
                                       rope_index_factor,
                                       rope_mrope_dim1,
                                       rope_mrope_dim2,
                                       rope_mrope_dim3,
                                       mrope_interleaved);
}

}  // namespace rtp_llm
