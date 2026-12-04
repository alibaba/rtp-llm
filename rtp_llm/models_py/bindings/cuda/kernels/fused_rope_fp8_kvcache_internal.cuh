#pragma once

#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/fused_rope_fp8_kvcache.h"
#include "rtp_llm/models_py/bindings/cuda/launch_utils.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace rtp_llm {
namespace fused_rope_fp8_detail {

constexpr int    ROPE_STYLE_BASE = 1, ROPE_STYLE_YARN = 5, ROPE_STYLE_MROPE = 7;
constexpr int    kMaxFreqPairs = 64, kWarpSize = 32, kCtaThreads = 128, kHeadsPerCta = 4;
constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
constexpr float  kTwoPiF   = 6.28318530718f;

struct InvFreqTableF2 { float hi[kMaxFreqPairs], lo[kMaxFreqPairs]; };

template<typename scalar_t>
struct FusedRopeFp8Params {
    const scalar_t *qkv;
    __nv_fp8_e4m3  *q_out, *kv_cache;
    const int32_t  *block_tables, *seq_lens, *cu_seqlens, *position_ids;
    const float    *rope_cache;
    const scalar_t *q_ln_gamma, *k_ln_gamma;
    InvFreqTableF2 freq_tbl;
    int64_t        rope_cache_len, total_tokens, qkv_stride, q_out_stride, kv_page_stride, kv_kv_stride, kv_h_stride,
        kv_pos_stride, bt_stride, num_pages, uniform_q_len, rope_offset;
    double         rope_base, rope_scale;
    int            batch_size, max_blocks, head_num, kv_head_num, head_dim, page_size, rope_style, rope_dim,
        rope_index_factor, rope_mrope_dim1, rope_mrope_dim2, rope_mrope_dim3;
    float          qk_norm_eps;
    bool           is_prefill, mrope_interleaved;
};

void launch_fused_rope_fp8_bf16_nonorm(const FusedRopeFp8Params<__nv_bfloat16>& p, bool can_vec8, cudaStream_t stream);
void launch_fused_rope_fp8_bf16_norm(const FusedRopeFp8Params<__nv_bfloat16>& p, bool can_vec8, cudaStream_t stream);
void launch_fused_rope_fp8_fp16_nonorm(const FusedRopeFp8Params<__half>& p, bool can_vec8, cudaStream_t stream);
void launch_fused_rope_fp8_fp16_norm(const FusedRopeFp8Params<__half>& p, bool can_vec8, cudaStream_t stream);

#ifdef FUSED_ROPE_FP8_DEFINE_KERNELS

static __device__ __forceinline__ void pdl_grid_dependency_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}
static __device__ __forceinline__ void pdl_trigger_launch_completion() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template<typename scalar_t> struct Vec2Traits;
template<> struct Vec2Traits<__nv_bfloat16> {
    using vec2_t = __nv_bfloat162;
    static __device__ __forceinline__ float           to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
    static __device__ __forceinline__ float2          to_float2(vec2_t v2) { return __bfloat1622float2(v2); }
    static __device__ __forceinline__ __nv_fp8x2_e4m3 to_fp8x2(vec2_t v2) { return __nv_fp8x2_e4m3(v2); }
};
template<> struct Vec2Traits<__half> {
    using vec2_t = __half2;
    static __device__ __forceinline__ float           to_float(__half v) { return __half2float(v); }
    static __device__ __forceinline__ float2          to_float2(vec2_t v2) { return __half22float2(v2); }
    static __device__ __forceinline__ __nv_fp8x2_e4m3 to_fp8x2(vec2_t v2) { return __nv_fp8x2_e4m3(v2); }
};

[[maybe_unused]] static __device__ __forceinline__ uint4 ld_global_nc_u4(const uint4* ptr) {
    uint4 r; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr)); return r;
}

template<typename scalar_t>
static __device__ __forceinline__ bool is_token_valid(int64_t t, const FusedRopeFp8Params<scalar_t>& p) {
    return p.is_prefill ? ((p.uniform_q_len <= 0) || (t < static_cast<int64_t>(p.batch_size) * p.uniform_q_len)) : (t < p.batch_size);
}
template<typename scalar_t>
static __device__ __forceinline__ bool uses_cached_decode_kv_pos(const FusedRopeFp8Params<scalar_t>& p, bool has_rc) {
    return has_rc && (!p.is_prefill && (p.rope_style == ROPE_STYLE_BASE || p.rope_style == ROPE_STYLE_YARN));
}

template<typename scalar_t>
static __device__ __forceinline__ void resolve_req_and_kv_pos(
    int64_t t, const FusedRopeFp8Params<scalar_t>& p, int& req_idx, int& kv_pos) {
    int tok_in_req = 0;
    if (p.is_prefill) {
        if (p.uniform_q_len > 0) {
            req_idx = static_cast<int>(t / p.uniform_q_len); tok_in_req = static_cast<int>(t % p.uniform_q_len);
        } else {
            int lo = 0, hi = p.batch_size;
            while (lo + 1 < hi) { const int mid = lo + ((hi - lo) >> 1); (p.cu_seqlens[mid] <= t) ? (lo = mid) : (hi = mid); }
            req_idx = lo; tok_in_req = static_cast<int>(t - p.cu_seqlens[lo]);
        }
    } else {
        req_idx = static_cast<int>(t);
    }
    kv_pos = ((p.seq_lens != nullptr) ? p.seq_lens[req_idx] : 0) + (p.is_prefill ? tok_in_req : 0);
}

template<typename scalar_t>
static __device__ __forceinline__ void resolve_kv_page(
    const FusedRopeFp8Params<scalar_t>& p, int req_idx, int kv_pos, int64_t& page_id, int& blk_off) {
    page_id = -1; blk_off = 0;
    if (kv_pos >= 0) {
        const bool is_pow2 = (p.page_size & (p.page_size - 1)) == 0;
        const int  blk_idx = is_pow2 ? (kv_pos >> (__ffs(p.page_size) - 1)) : (kv_pos / p.page_size);
        if (blk_idx < p.max_blocks) {
            const int64_t pid = static_cast<int64_t>(p.block_tables[static_cast<int64_t>(req_idx) * p.bt_stride + blk_idx]);
            if (pid >= 0 && pid < p.num_pages) {
                page_id = pid; blk_off = is_pow2 ? (kv_pos & (p.page_size - 1)) : (kv_pos % p.page_size);
            }
        }
    }
}

template<typename scalar_t, bool HAS_ROPE_CACHE>
__device__ __forceinline__ void compute_cos_sin(
    const FusedRopeFp8Params<scalar_t>& p, int64_t t, int pair_idx, int kv_pos, bool use_cached_decode, float& c, float& s) {
    int pos = kv_pos + static_cast<int>(p.rope_offset);
    if (!use_cached_decode && p.position_ids != nullptr) {
        if (p.rope_style == ROPE_STYLE_MROPE && p.rope_index_factor == 3) {
            int axis = 0;
            if (p.mrope_interleaved) {
                const int mod3 = pair_idx % 3;
                if (mod3 == 1 && pair_idx < 3 * p.rope_mrope_dim2) axis = 1;
                else if (mod3 == 2 && pair_idx < 3 * p.rope_mrope_dim3) axis = 2;
            } else if (pair_idx >= p.rope_mrope_dim1) {
                axis = (pair_idx < p.rope_mrope_dim1 + p.rope_mrope_dim2) ? 1 : 2;
            }
            pos = p.position_ids[t * 3 + axis] + static_cast<int>(p.rope_offset);
        } else if (p.rope_index_factor > 0) {
            pos = p.position_ids[t * p.rope_index_factor] + static_cast<int>(p.rope_offset);
        }
    }
    if constexpr (HAS_ROPE_CACHE) {
        if (pos >= 0 && pos < p.rope_cache_len) {
            const int64_t base = static_cast<int64_t>(pos) * p.rope_dim + pair_idx * 2;
            c = p.rope_cache[base]; s = p.rope_cache[base + 1]; return;
        }
    }
    if (pair_idx < kMaxFreqPairs) {
        const float pf = __int2float_rn(pos), prod_hi = pf * p.freq_tbl.hi[pair_idx];
        const float frac = (prod_hi - rintf(prod_hi)) + (fmaf(pf, p.freq_tbl.hi[pair_idx], -prod_hi) + pf * p.freq_tbl.lo[pair_idx]);
        __sincosf(frac * kTwoPiF, &s, &c);
    } else {
        const double inv_freq = pow(p.rope_base, -2.0 * pair_idx / p.rope_dim) / p.rope_scale;
        const double cycles   = pos * inv_freq * kInvTwoPi;
        __sincosf(static_cast<float>((cycles - rint(cycles)) * 6.283185307179586476925286766559), &s, &c);
    }
}

template<typename scalar_t, bool CAN_VEC8>
__device__ __forceinline__ void copy_tail_to_fp8(
    const scalar_t* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst, int lane, int start_elem, int head_dim) {
    using traits = Vec2Traits<scalar_t>;
    using vec2_t = typename traits::vec2_t;
    if constexpr (CAN_VEC8) {
        for (int vi = (start_elem >> 3) + lane; vi < (head_dim >> 3); vi += kWarpSize) {
            const int d = vi << 3;
            const uint4 v16 = *reinterpret_cast<const uint4*>(src + d);
            const vec2_t* b2 = reinterpret_cast<const vec2_t*>(&v16);
            __nv_fp8x2_e4m3 p2[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) p2[k] = traits::to_fp8x2(b2[k]);
            *reinterpret_cast<uint2*>(dst + d) = *reinterpret_cast<const uint2*>(p2);
        }
    } else {
        for (int p = (start_elem >> 1) + lane; p < (head_dim >> 1); p += kWarpSize) {
            const int d = p << 1;
            *reinterpret_cast<__nv_fp8x2_e4m3*>(dst + d) = traits::to_fp8x2(*reinterpret_cast<const vec2_t*>(src + d));
        }
    }
}

template<typename scalar_t, bool HAS_QK_NORM>
__device__ __forceinline__ void rope_tail_vx_to_fp8(
    const uint4 v_x, const scalar_t* __restrict__ gamma, __nv_fp8_e4m3* __restrict__ dst,
    const float* __restrict__ s_cos, const float* __restrict__ s_sin, int head_dim, int rope_dim,
    float qk_norm_eps, int lane, bool active_lane) {
    using traits = Vec2Traits<scalar_t>;
    using vec2_t = typename traits::vec2_t;
    const auto* bx2 = reinterpret_cast<const vec2_t*>(&v_x);
    float rstd = 1.0f;
    uint4 v_g{0, 0, 0, 0};
    if constexpr (HAS_QK_NORM) {
        float sum0 = 0.0f, sum1 = 0.0f;
        if (active_lane) {
            v_g = ld_global_nc_u4(reinterpret_cast<const uint4*>(gamma + (lane << 3)));
#pragma unroll
            for (int k = 0; k < 4; ++k) { const float2 fx2 = traits::to_float2(bx2[k]); sum0 = fmaf(fx2.x, fx2.x, sum0); sum1 = fmaf(fx2.y, fx2.y, sum1); }
        }
        float sum_sq = sum0 + sum1;
#pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
        rstd = rsqrtf(sum_sq / static_cast<float>(head_dim) + qk_norm_eps);
    }
    const auto* bg2 = reinterpret_cast<const vec2_t*>(&v_g);
    const int hr_v = (rope_dim >> 1) >> 3, p_base = (lane < 2 * hr_v) ? (((lane < hr_v) ? lane : (lane - hr_v)) << 3) : 0;
    const bool in_rope = (lane < 2 * hr_v), first_h = (lane < hr_v);
    const int partner = in_rope ? (first_h ? (lane + hr_v) : (lane - hr_v)) : lane;
    __nv_fp8x2_storage_t out_fp8x2[4];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int k0 = 2 * c, k1 = k0 + 1;
        const float2 fx0 = traits::to_float2(bx2[k0]), fx1 = traits::to_float2(bx2[k1]);
        float y00 = fx0.x, y01 = fx0.y, y10 = fx1.x, y11 = fx1.y;
        if constexpr (HAS_QK_NORM) {
            const float2 fg0 = traits::to_float2(bg2[k0]), fg1 = traits::to_float2(bg2[k1]);
            y00 *= rstd * fg0.x; y01 *= rstd * fg0.y; y10 *= rstd * fg1.x; y11 *= rstd * fg1.y;
        }
        const float yo00 = __shfl_sync(0xffffffffu, y00, partner), yo01 = __shfl_sync(0xffffffffu, y01, partner);
        const float yo10 = __shfl_sync(0xffffffffu, y10, partner), yo11 = __shfl_sync(0xffffffffu, y11, partner);
        if (in_rope) {
            const float4 cs = *reinterpret_cast<const float4*>(s_cos + p_base + c * 4), sn = *reinterpret_cast<const float4*>(s_sin + p_base + c * 4);
            y00 = first_h ? (y00 * cs.x - yo00 * sn.x) : (y00 * cs.x + yo00 * sn.x);
            y01 = first_h ? (y01 * cs.y - yo01 * sn.y) : (y01 * cs.y + yo01 * sn.y);
            y10 = first_h ? (y10 * cs.z - yo10 * sn.z) : (y10 * cs.z + yo10 * sn.z);
            y11 = first_h ? (y11 * cs.w - yo11 * sn.w) : (y11 * cs.w + yo11 * sn.w);
        }
        out_fp8x2[k0] = __nv_cvt_float2_to_fp8x2(make_float2(y00, y01), __NV_SATFINITE, __NV_E4M3);
        out_fp8x2[k1] = __nv_cvt_float2_to_fp8x2(make_float2(y10, y11), __NV_SATFINITE, __NV_E4M3);
    }
    if (active_lane) { uint2 out_u2; std::memcpy(&out_u2, out_fp8x2, sizeof(out_u2)); *reinterpret_cast<uint2*>(dst + (lane << 3)) = out_u2; }
}

template<typename scalar_t, bool HAS_QK_NORM>
__device__ __forceinline__ bool resolve_head_target(
    const FusedRopeFp8Params<scalar_t>& p, int64_t t, int h, int64_t page_id, int blk_off,
    __nv_fp8_e4m3*& dst, bool& apply_rope, bool& apply_norm, const scalar_t*& norm_gamma) {
    if (h < p.head_num) {
        dst        = p.q_out + t * p.q_out_stride + static_cast<int64_t>(h) * p.head_dim;
        apply_rope = true;
        apply_norm = HAS_QK_NORM;
        norm_gamma = HAS_QK_NORM ? p.q_ln_gamma : nullptr;
        return true;
    }
    if (page_id < 0) return false;
    const int kv_type = (h < p.head_num + p.kv_head_num) ? 0 : 1;
    const int kv_h    = (kv_type == 0) ? (h - p.head_num) : (h - p.head_num - p.kv_head_num);
    dst = p.kv_cache + page_id * p.kv_page_stride + kv_type * p.kv_kv_stride
          + static_cast<int64_t>(kv_h) * p.kv_h_stride + static_cast<int64_t>(blk_off) * p.kv_pos_stride;
    apply_rope = (kv_type == 0);
    apply_norm = HAS_QK_NORM && (kv_type == 0);
    norm_gamma = apply_norm ? p.k_ln_gamma : nullptr;
    return true;
}

template<typename scalar_t, bool CAN_VEC8, bool HAS_QK_NORM = false, bool HAS_ROPE_CACHE = false>
__global__ void __launch_bounds__(kCtaThreads)
    fusedRopeFp8SlowKernel(const __grid_constant__ FusedRopeFp8Params<scalar_t> p) {
    const int64_t t    = blockIdx.x;
    const int     lane = threadIdx.x & 31, h = static_cast<int>(blockIdx.y) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (h >= p.head_num + 2 * p.kv_head_num || !is_token_valid(t, p)) return;
    pdl_grid_dependency_sync();

    int     kv_pos = 0, blk_off = 0, req_idx = 0;
    int64_t page_id = -1;
    const bool use_cached = uses_cached_decode_kv_pos(p, HAS_ROPE_CACHE);
    const bool need_kv    = (h >= p.head_num) || use_cached || (p.position_ids == nullptr)
                         || !((p.rope_style == ROPE_STYLE_MROPE && p.rope_index_factor == 3) || (p.rope_index_factor > 0));
    if (need_kv) resolve_req_and_kv_pos(t, p, req_idx, kv_pos);
    if (h >= p.head_num) resolve_kv_page(p, req_idx, kv_pos, page_id, blk_off);

    const scalar_t* src = p.qkv + t * p.qkv_stride + static_cast<int64_t>(h) * p.head_dim;
    __nv_fp8_e4m3*  dst = nullptr;
    const scalar_t* norm_gamma = nullptr;
    bool            apply_rope = false, apply_norm = false;
    if (!resolve_head_target<scalar_t, HAS_QK_NORM>(p, t, h, page_id, blk_off, dst, apply_rope, apply_norm, norm_gamma)) {
        pdl_trigger_launch_completion();
        return;
    }

    using traits = Vec2Traits<scalar_t>;
    float rstd   = 1.0f;
    if constexpr (HAS_QK_NORM) {
        if (apply_norm) {
            float sum_sq = 0.0f;
            for (int d = lane; d < p.head_dim; d += kWarpSize) { const float xv = traits::to_float(src[d]); sum_sq = fmaf(xv, xv, sum_sq); }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
            rstd = rsqrtf(sum_sq / static_cast<float>(p.head_dim) + p.qk_norm_eps);
        }
    }

    if (apply_rope) {
        const int half_rope = p.rope_dim >> 1;
        for (int pair_idx = lane; pair_idx < half_rope; pair_idx += kWarpSize) {
            float c, s;
            compute_cos_sin<scalar_t, HAS_ROPE_CACHE>(p, t, pair_idx, kv_pos, use_cached, c, s);
            float x1 = traits::to_float(src[pair_idx]), x2 = traits::to_float(src[pair_idx + half_rope]);
            if constexpr (HAS_QK_NORM) {
                if (apply_norm) { x1 *= rstd * traits::to_float(norm_gamma[pair_idx]); x2 *= rstd * traits::to_float(norm_gamma[pair_idx + half_rope]); }
            }
            dst[pair_idx] = __nv_fp8_e4m3(x1 * c - x2 * s); dst[pair_idx + half_rope] = __nv_fp8_e4m3(x2 * c + x1 * s);
        }
        if constexpr (HAS_QK_NORM) {
            if (apply_norm) {
                for (int d = p.rope_dim + lane; d < p.head_dim; d += kWarpSize) {
                    dst[d] = __nv_fp8_e4m3(traits::to_float(src[d]) * rstd * traits::to_float(norm_gamma[d]));
                }
                pdl_trigger_launch_completion();
                return;
            }
        }
        copy_tail_to_fp8<scalar_t, CAN_VEC8>(src, dst, lane, p.rope_dim, p.head_dim);
    } else {
        copy_tail_to_fp8<scalar_t, CAN_VEC8>(src, dst, lane, 0, p.head_dim);
    }
    pdl_trigger_launch_completion();
}

template<typename scalar_t, bool HAS_QK_NORM = false, bool HAS_ROPE_CACHE = false>
__global__ void __launch_bounds__(kCtaThreads, 12)
    fusedRopeFp8FastKernel(const __grid_constant__ FusedRopeFp8Params<scalar_t> p) {
    const int64_t t = blockIdx.x;
    if (!is_token_valid(t, p)) return;
    const int h_start = static_cast<int>(blockIdx.y) * kHeadsPerCta;
    const int h_end   = min(h_start + kHeadsPerCta, p.head_num + 2 * p.kv_head_num);
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;

    alignas(16) __shared__ float s_cos[kMaxFreqPairs], s_sin[kMaxFreqPairs];
    __shared__ int64_t           s_page_id;
    __shared__ int               s_blk_off;
    pdl_grid_dependency_sync();

    const int  half_rope    = p.rope_dim >> 1;
    const bool use_cached   = uses_cached_decode_kv_pos(p, HAS_ROPE_CACHE);
    const bool needs_kv_pos = use_cached || (p.position_ids == nullptr)
                              || !((p.rope_style == ROPE_STYLE_MROPE && p.rope_index_factor == 3) || (p.rope_index_factor > 0));
    const bool need_kv_slot = (h_end > p.head_num), need_trig = (h_start < p.head_num + p.kv_head_num);

    if (warp_id == 0) {
        int kv_pos = 0;
        if (need_kv_slot || (need_trig && needs_kv_pos)) {
            if (lane == 0) {
                int req_idx = 0, blk_off = 0; int64_t page_id = -1;
                resolve_req_and_kv_pos(t, p, req_idx, kv_pos);
                if (need_kv_slot) { resolve_kv_page(p, req_idx, kv_pos, page_id, blk_off); s_page_id = page_id; s_blk_off = blk_off; }
            }
            if (need_trig && needs_kv_pos) kv_pos = __shfl_sync(0xffffffffu, kv_pos, 0);
        }
        if (need_trig) {
            for (int pair_idx = lane; pair_idx < half_rope; pair_idx += kWarpSize) {
                float c, s;
                compute_cos_sin<scalar_t, HAS_ROPE_CACHE>(p, t, pair_idx, kv_pos, use_cached, c, s);
                s_cos[pair_idx] = c; s_sin[pair_idx] = s;
            }
        }
    }
    __syncthreads();

    const int h = h_start + warp_id;
    if (h < h_end) {
        const scalar_t* src = p.qkv + t * p.qkv_stride + static_cast<int64_t>(h) * p.head_dim;
        __nv_fp8_e4m3*  dst = nullptr;
        const scalar_t* norm_gamma = nullptr;
        bool            apply_rope = false, apply_norm = false;
        if (resolve_head_target<scalar_t, HAS_QK_NORM>(p, t, h, s_page_id, s_blk_off, dst, apply_rope, apply_norm, norm_gamma)) {
            if (apply_rope) {
                const bool active_lane = (lane < (p.head_dim >> 3));
                uint4      v_x{0, 0, 0, 0};
                if (active_lane) v_x = *reinterpret_cast<const uint4*>(src + (lane << 3));
                if constexpr (HAS_QK_NORM) {
                    if (apply_norm) {
                        rope_tail_vx_to_fp8<scalar_t, true>(v_x, norm_gamma, dst, s_cos, s_sin, p.head_dim, p.rope_dim, p.qk_norm_eps, lane, active_lane);
                    } else {
                        rope_tail_vx_to_fp8<scalar_t, false>(v_x, nullptr, dst, s_cos, s_sin, p.head_dim, p.rope_dim, 0.0f, lane, active_lane);
                    }
                } else {
                    rope_tail_vx_to_fp8<scalar_t, false>(v_x, nullptr, dst, s_cos, s_sin, p.head_dim, p.rope_dim, 0.0f, lane, active_lane);
                }
            } else {
                copy_tail_to_fp8<scalar_t, true>(src, dst, lane, 0, p.head_dim);
            }
        }
    }
    pdl_trigger_launch_completion();
}

template<typename scalar_t, bool CAN_VEC8, bool HAS_QK_NORM>
void launch_fused_rope_fp8(const FusedRopeFp8Params<scalar_t>& p, cudaStream_t stream) {
    const int  total_heads = p.head_num + 2 * p.kv_head_num;
    const int  half_rope   = p.rope_dim >> 1;
    const bool has_rc      = (p.rope_cache != nullptr && p.rope_cache_len > 0);
    const bool fast_tail =
        CAN_VEC8 && p.head_dim <= 256 && p.rope_dim > 0 && (p.rope_dim & 15) == 0 && half_rope <= kMaxFreqPairs;
    auto launch_dispatch = [&](auto rc_tag) {
        constexpr bool HAS_RC = decltype(rc_tag)::value;
        if (!fast_tail || !CAN_VEC8) {
            const int  heads_per_cta = (p.total_tokens <= 16) ? 1 : kHeadsPerCta;
            const dim3 grid(static_cast<unsigned int>(p.total_tokens),
                            static_cast<unsigned int>((total_heads + heads_per_cta - 1) / heads_per_cta));
            LAUNCH_KERNEL_WITH_PDL((fusedRopeFp8SlowKernel<scalar_t, CAN_VEC8, HAS_QK_NORM, HAS_RC>),
                                   grid,
                                   heads_per_cta * kWarpSize,
                                   0,
                                   stream,
                                   p);
        } else {
            if constexpr (CAN_VEC8) {
                const dim3 grid(static_cast<unsigned int>(p.total_tokens),
                                static_cast<unsigned int>((total_heads + kHeadsPerCta - 1) / kHeadsPerCta));
                LAUNCH_KERNEL_WITH_PDL(
                    (fusedRopeFp8FastKernel<scalar_t, HAS_QK_NORM, HAS_RC>), grid, kCtaThreads, 0, stream, p);
            }
        }
    };
    has_rc ? launch_dispatch(std::true_type{}) : launch_dispatch(std::false_type{});
}

template<typename scalar_t, bool HAS_QK_NORM>
void dispatch_fused_rope_fp8_typed(const FusedRopeFp8Params<scalar_t>& p, bool can_vec8, cudaStream_t stream) {
    can_vec8 ? launch_fused_rope_fp8<scalar_t, true, HAS_QK_NORM>(p, stream)
             : launch_fused_rope_fp8<scalar_t, false, HAS_QK_NORM>(p, stream);
}

#endif  // FUSED_ROPE_FP8_DEFINE_KERNELS

}  // namespace fused_rope_fp8_detail
}  // namespace rtp_llm
