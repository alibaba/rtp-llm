#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_fused_recurrent_norm_quant.h"

#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"
#include "rtp_llm/models_py/bindings/cuda/launch_utils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <tuple>
#include <type_traits>
#include <utility>

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")

namespace rtp_llm {
namespace {

constexpr int32_t kWarpSize     = 32;
constexpr int32_t kNumWarps     = 16;
constexpr int32_t kCtaThreads   = kWarpSize * kNumWarps;  // 512
constexpr int32_t kDim          = 128;
constexpr int32_t kRowsPerWarp  = kDim / kNumWarps;       // 8
constexpr int32_t kColsPerLane  = kDim / kWarpSize;       // 4
constexpr int32_t kMaxPrefetchT = 8;
constexpr float   kGatingThr    = 20.0f;
constexpr float   kL2NormEps    = 1e-6f;
constexpr float   kQuantEps     = 1e-4f;

enum class ScalarKind : uint8_t {
    kFloat    = 0,
    kBFloat16 = 1,
    kFloat16  = 2,
};

inline ScalarKind getScalarKind(at::ScalarType st, const char* name) {
    if (st == at::ScalarType::Float) {
        return ScalarKind::kFloat;
    }
    if (st == at::ScalarType::BFloat16) {
        return ScalarKind::kBFloat16;
    }
    if (st == at::ScalarType::Half) {
        return ScalarKind::kFloat16;
    }
    TORCH_CHECK(false, "gdn_fused_recurrent_norm_quant: unsupported dtype for ", name);
    return ScalarKind::kFloat;
}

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

template<typename T>
__device__ __forceinline__ float toFloat(T v);

template<>
__device__ __forceinline__ float toFloat<float>(float v) {
    return v;
}

template<>
__device__ __forceinline__ float toFloat<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template<>
__device__ __forceinline__ float toFloat<__half>(__half v) {
    return __half2float(v);
}

template<typename T>
__device__ __forceinline__ T fromFloat(float v);

template<>
__device__ __forceinline__ float fromFloat<float>(float v) {
    return v;
}

template<>
__device__ __forceinline__ __nv_bfloat16 fromFloat<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

template<>
__device__ __forceinline__ __half fromFloat<__half>(float v) {
    return __float2half_rn(v);
}

__device__ __forceinline__ float readScalarKind(const void* ptr, int64_t idx, ScalarKind kind) {
    if (kind == ScalarKind::kBFloat16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
    if (kind == ScalarKind::kFloat16) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
    return reinterpret_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ float roundBetaByKind(float beta, ScalarKind kind) {
    if (kind == ScalarKind::kBFloat16) {
        return __bfloat162float(__float2bfloat16_rn(beta));
    }
    if (kind == ScalarKind::kFloat16) {
        return __half2float(__float2half_rn(beta));
    }
    return beta;
}

__device__ __forceinline__ float warpReduceSum(float val) {
#pragma unroll
    for (int mask = kWarpSize >> 1; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    }
    return val;
}

__device__ __forceinline__ float warpReduceMax(float val) {
#pragma unroll
    for (int mask = kWarpSize >> 1; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, mask));
    }
    return val;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

template<typename T, bool STREAMING = false>
__device__ __forceinline__ void loadVec4Float(const T* ptr, float (&dst)[4]) {
    if constexpr (std::is_same_v<T, float>) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
            const float4 v4 = STREAMING ? __ldcs(reinterpret_cast<const float4*>(ptr)) :
                                          *reinterpret_cast<const float4*>(ptr);
            dst[0]          = v4.x;
            dst[1]          = v4.y;
            dst[2]          = v4.z;
            dst[3]          = v4.w;
            return;
        }
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
            const uint2 v2 = STREAMING ? __ldcs(reinterpret_cast<const uint2*>(ptr)) :
                                         *reinterpret_cast<const uint2*>(ptr);
            __nv_bfloat162 lo, hi;
            std::memcpy(&lo, &v2.x, sizeof(uint32_t));
            std::memcpy(&hi, &v2.y, sizeof(uint32_t));
            const float2 f0 = __bfloat1622float2(lo);
            const float2 f1 = __bfloat1622float2(hi);
            dst[0]          = f0.x;
            dst[1]          = f0.y;
            dst[2]          = f1.x;
            dst[3]          = f1.y;
            return;
        }
    } else if constexpr (std::is_same_v<T, __half>) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
            const uint2 v2 = STREAMING ? __ldcs(reinterpret_cast<const uint2*>(ptr)) :
                                         *reinterpret_cast<const uint2*>(ptr);
            __half2 lo, hi;
            std::memcpy(&lo, &v2.x, sizeof(uint32_t));
            std::memcpy(&hi, &v2.y, sizeof(uint32_t));
            const float2 f0 = __half22float2(lo);
            const float2 f1 = __half22float2(hi);
            dst[0]          = f0.x;
            dst[1]          = f0.y;
            dst[2]          = f1.x;
            dst[3]          = f1.y;
            return;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i] = toFloat(ptr[i]);
    }
}

template<typename T, bool STREAMING = false>
__device__ __forceinline__ void storeVec4FromFloat(T* ptr, const float (&src)[4]) {
    if constexpr (std::is_same_v<T, float>) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
            const float4 v4 = make_float4(src[0], src[1], src[2], src[3]);
            if constexpr (STREAMING) {
                __stcs(reinterpret_cast<float4*>(ptr), v4);
            } else {
                *reinterpret_cast<float4*>(ptr) = v4;
            }
            return;
        }
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
            const __nv_bfloat162 lo = __floats2bfloat162_rn(src[0], src[1]);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(src[2], src[3]);
            uint2                v2;
            std::memcpy(&v2.x, &lo, sizeof(uint32_t));
            std::memcpy(&v2.y, &hi, sizeof(uint32_t));
            if constexpr (STREAMING) {
                __stcs(reinterpret_cast<uint2*>(ptr), v2);
            } else {
                *reinterpret_cast<uint2*>(ptr) = v2;
            }
            return;
        }
    } else if constexpr (std::is_same_v<T, __half>) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
            const __half2 lo = __floats2half2_rn(src[0], src[1]);
            const __half2 hi = __floats2half2_rn(src[2], src[3]);
            uint2         v2;
            std::memcpy(&v2.x, &lo, sizeof(uint32_t));
            std::memcpy(&v2.y, &hi, sizeof(uint32_t));
            if constexpr (STREAMING) {
                __stcs(reinterpret_cast<uint2*>(ptr), v2);
            } else {
                *reinterpret_cast<uint2*>(ptr) = v2;
            }
            return;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        ptr[i] = fromFloat<T>(src[i]);
    }
}

template<typename ValT>
__device__ __forceinline__ void copyVec4Same(const ValT* src, ValT* dst) {
    if constexpr (sizeof(ValT) == 2) {
        if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 7u) == 0u) {
            *reinterpret_cast<uint64_t*>(dst) = *reinterpret_cast<const uint64_t*>(src);
            return;
        }
    } else if constexpr (std::is_same_v<ValT, float>) {
        if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
            *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
            return;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ void loadVec4WeightKind(const void* ptr, int64_t idx, ScalarKind kind, float (&dst)[4]) {
    if (kind == ScalarKind::kBFloat16) {
        loadVec4Float(reinterpret_cast<const __nv_bfloat16*>(ptr) + idx, dst);
    } else if (kind == ScalarKind::kFloat16) {
        loadVec4Float(reinterpret_cast<const __half*>(ptr) + idx, dst);
    } else {
        loadVec4Float(reinterpret_cast<const float*>(ptr) + idx, dst);
    }
}

__device__ __forceinline__ uint32_t computeUe8m0ZeroExp(float quant_eps) {
    const float    s_raw      = fmaxf(quant_eps * (1.0f / 448.0f), 1e-10f);
    const uint32_t s_bits     = __float_as_uint(s_raw);
    uint32_t       exp_biased = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
    return exp_biased < 254u ? exp_biased : 254u;
}

__device__ __forceinline__ void writeUe8m0ScaleByte(uint32_t* __restrict__ output_s,
                                                     int64_t aligned_M,
                                                     int64_t row_t,
                                                     int32_t hv,
                                                     int32_t HV,
                                                     uint32_t exp_biased) {
    const int32_t scale_col = hv >> 2;
    const int32_t byte_idx  = hv & 3;
    uint8_t*      dst_s     = reinterpret_cast<uint8_t*>(output_s + static_cast<int64_t>(scale_col) * aligned_M + row_t);
    dst_s[byte_idx]         = static_cast<uint8_t>(exp_biased);
    if (hv == HV - 1) {
        const int32_t rem = HV & 3;
        if (rem != 0) {
            for (int32_t pad = rem; pad < 4; ++pad) {
                dst_s[pad] = 0;
            }
        }
    }
}

template<typename ValT, int QUANT_MODE, bool IS_SIGMOID>
__device__ __forceinline__ void normGatedEpilogueValsWarpVec4(const float4 o4,
                                                              const float4 z4,
                                                              const float4 w4,
                                                              c10::Float8_e4m3fn* __restrict__ output_q,
                                                              void* __restrict__ output_s,
                                                              ValT* __restrict__ output_y,
                                                              int64_t stride_q_row,
                                                              int64_t stride_y_row,
                                                              int64_t aligned_M,
                                                              int64_t row_t,
                                                              int32_t hv,
                                                              int32_t HV,
                                                              float   norm_eps,
                                                              float   quant_eps,
                                                              int32_t lane) {
    float sum_sq     = fmaf(o4.x, o4.x, fmaf(o4.y, o4.y, fmaf(o4.z, o4.z, o4.w * o4.w)));
    sum_sq           = warpReduceSum(sum_sq);
    const float rstd = rsqrtf(fmaf(sum_sq, 1.0f / static_cast<float>(kDim), norm_eps));

    const float act0 = IS_SIGMOID ? fast_sigmoid(z4.x) : fast_silu(z4.x);
    const float act1 = IS_SIGMOID ? fast_sigmoid(z4.y) : fast_silu(z4.y);
    const float act2 = IS_SIGMOID ? fast_sigmoid(z4.z) : fast_silu(z4.z);
    const float act3 = IS_SIGMOID ? fast_sigmoid(z4.w) : fast_silu(z4.w);

    const float y0 = (o4.x * rstd * w4.x) * act0;
    const float y1 = (o4.y * rstd * w4.y) * act1;
    const float y2 = (o4.z * rstd * w4.z) * act2;
    const float y3 = (o4.w * rstd * w4.w) * act3;

    const int64_t col_off = static_cast<int64_t>(hv) * kDim + lane * kColsPerLane;

    if constexpr (QUANT_MODE != 0) {
        (void)output_y;
        (void)stride_y_row;
        const __nv_bfloat162 ybf0 = __float22bfloat162_rn(make_float2(y0, y1));
        const __nv_bfloat162 ybf1 = __float22bfloat162_rn(make_float2(y2, y3));
        const float2         yf0  = __bfloat1622float2(ybf0);
        const float2         yf1  = __bfloat1622float2(ybf1);

        const float local_absmax =
            fmaxf(quant_eps, fmaxf(fmaxf(fabsf(yf0.x), fabsf(yf0.y)), fmaxf(fabsf(yf1.x), fabsf(yf1.y))));
        const float absmax = warpReduceMax(local_absmax);

        float inv_scale;
        if constexpr (QUANT_MODE == 1) {
            const float    s_raw      = fmaxf(absmax * (1.0f / 448.0f), 1e-10f);
            const uint32_t s_bits     = __float_as_uint(s_raw);
            uint32_t       exp_biased = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
            if (exp_biased >= 254u) {
                exp_biased = 254u;
            }
            const uint32_t s_ue8m0_bits = exp_biased << 23;
            inv_scale                   = 1.0f / __uint_as_float(s_ue8m0_bits);
            if (lane == 0) {
                writeUe8m0ScaleByte(static_cast<uint32_t*>(output_s), aligned_M, row_t, hv, HV, exp_biased);
            }
        } else {
            (void)HV;
            const float s_inv = fmaxf(absmax, quant_eps) / 448.0f;
            inv_scale         = 1.0f / s_inv;
            if (lane == 0) {
                static_cast<float*>(output_s)[static_cast<int64_t>(hv) * aligned_M + row_t] = s_inv;
            }
        }

        const float2          q01_in = make_float2(fminf(fmaxf(yf0.x * inv_scale, -448.0f), 448.0f),
                                          fminf(fmaxf(yf0.y * inv_scale, -448.0f), 448.0f));
        const float2          q23_in = make_float2(fminf(fmaxf(yf1.x * inv_scale, -448.0f), 448.0f),
                                          fminf(fmaxf(yf1.y * inv_scale, -448.0f), 448.0f));
        const __nv_fp8x2_e4m3 q01(q01_in);
        const __nv_fp8x2_e4m3 q23(q23_in);
        const uint32_t        q4 = static_cast<uint32_t>(q01.__x) | (static_cast<uint32_t>(q23.__x) << 16);

        *reinterpret_cast<uint32_t*>(output_q + row_t * stride_q_row + col_off) = q4;
    } else {
        (void)output_q;
        (void)output_s;
        (void)stride_q_row;
        (void)aligned_M;
        (void)HV;
        (void)quant_eps;
        const float yv[4] = {y0, y1, y2, y3};
        storeVec4FromFloat(output_y + row_t * stride_y_row + col_off, yv);
    }
}

template<typename ValT, int QUANT_MODE, bool IS_SIGMOID>
__device__ __forceinline__ void normGatedEpilogueWarpVec4(const float* __restrict__ s_o,
                                                          const float4 z4,
                                                          const float* __restrict__ s_w,
                                                          c10::Float8_e4m3fn* __restrict__ output_q,
                                                          void* __restrict__ output_s,
                                                          ValT* __restrict__ output_y,
                                                          int64_t stride_q_row,
                                                          int64_t stride_y_row,
                                                          int64_t aligned_M,
                                                          int64_t row_t,
                                                          int32_t hv,
                                                          int32_t HV,
                                                          float   norm_eps,
                                                          float   quant_eps,
                                                          int32_t lane) {
    const float4 o4 = reinterpret_cast<const float4*>(s_o)[lane];
    const float4 w4 = reinterpret_cast<const float4*>(s_w)[lane];
    normGatedEpilogueValsWarpVec4<ValT, QUANT_MODE, IS_SIGMOID>(o4,
                                                                z4,
                                                                w4,
                                                                output_q,
                                                                output_s,
                                                                output_y,
                                                                stride_q_row,
                                                                stride_y_row,
                                                                aligned_M,
                                                                row_t,
                                                                hv,
                                                                HV,
                                                                norm_eps,
                                                                quant_eps,
                                                                lane);
}

template<typename ValT, int QUANT_MODE>
__device__ __forceinline__ void zeroOutputsRowWarp(c10::Float8_e4m3fn* __restrict__ output_q,
                                                   void* __restrict__ output_s,
                                                   ValT* __restrict__ output_y,
                                                   int64_t stride_q_row,
                                                   int64_t stride_y_row,
                                                   int64_t aligned_M,
                                                   int64_t row_t,
                                                   int32_t hv,
                                                   int32_t HV,
                                                   float   quant_eps,
                                                   int32_t lane) {
    const int64_t col_off = static_cast<int64_t>(hv) * kDim + lane * kColsPerLane;
    if constexpr (QUANT_MODE == 1) {
        (void)output_y;
        (void)stride_y_row;
        const uint32_t zero_exp = (lane == 0) ? computeUe8m0ZeroExp(quant_eps) : 0u;
        *reinterpret_cast<uint32_t*>(output_q + row_t * stride_q_row + col_off) = 0u;
        if (lane == 0) {
            writeUe8m0ScaleByte(static_cast<uint32_t*>(output_s), aligned_M, row_t, hv, HV, zero_exp);
        }
    } else if constexpr (QUANT_MODE == 2) {
        (void)output_y;
        (void)stride_y_row;
        (void)HV;
        *reinterpret_cast<uint32_t*>(output_q + row_t * stride_q_row + col_off) = 0u;
        if (lane == 0) {
            static_cast<float*>(output_s)[static_cast<int64_t>(hv) * aligned_M + row_t] = quant_eps / 448.0f;
        }
    } else {
        (void)output_q;
        (void)output_s;
        (void)stride_q_row;
        (void)aligned_M;
        (void)HV;
        (void)quant_eps;
        const float zeros[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        storeVec4FromFloat(output_y + row_t * stride_y_row + col_off, zeros);
    }
}

template<typename ValT, int QUANT_MODE>
__device__ __forceinline__ void zeroOutputsWarp(c10::Float8_e4m3fn* __restrict__ output_q,
                                                void* __restrict__ output_s,
                                                ValT* __restrict__ output_y,
                                                int64_t stride_q_row,
                                                int64_t stride_y_row,
                                                int64_t aligned_M,
                                                int32_t b,
                                                int32_t T,
                                                int32_t hv,
                                                int32_t HV,
                                                float   quant_eps,
                                                int32_t lane) {
    for (int32_t t = 0; t < T; ++t) {
        zeroOutputsRowWarp<ValT, QUANT_MODE>(output_q,
                                             output_s,
                                             output_y,
                                             stride_q_row,
                                             stride_y_row,
                                             aligned_M,
                                             static_cast<int64_t>(b) * T + t,
                                             hv,
                                             HV,
                                             quant_eps,
                                             lane);
    }
}

// Fast specialized kernel for decode T == 1:
// - __launch_bounds__(512, 2) targets <=64 regs/thread for 2 CTAs/SM (50% occupancy)
// - Overlapped Phase 0: seq_len/block_map, q, k, v, z, a/b, norm_w all fetched in parallel
// - Streaming __ldcs/__stcs on ssm_states avoids evicting downstream GEMM weights from L2
// - Only 2 __syncthreads() barriers; warps 1..15 store ssm_states concurrently with warp 0 epilogue
template<typename StateT, typename ValT, int QUANT_MODE, bool IS_SIGMOID, bool DEFER_COMMIT>
__global__ void __launch_bounds__(kCtaThreads, 2)
    gdnFusedRecurrentNormQuantSingleKernel(const ValT* __restrict__ q,
                                           const ValT* __restrict__ k,
                                           const ValT* __restrict__ v,
                                           const ValT* __restrict__ z,
                                           const void* __restrict__ a_ptr,
                                           const void* __restrict__ b_ptr,
                                           const void* __restrict__ a_log_ptr,
                                           const void* __restrict__ dt_bias_ptr,
                                           StateT* __restrict__ ssm_states,
                                           const int32_t* __restrict__ block_map,
                                           const int32_t* __restrict__ sequence_lengths,
                                           const void* __restrict__ norm_weight_ptr,
                                           c10::Float8_e4m3fn* __restrict__ output_q,
                                           void* __restrict__ output_s,
                                           ValT* __restrict__ output_y,
                                           float* __restrict__ stash_k,
                                           ValT* __restrict__ stash_v,
                                           float* __restrict__ stash_exp_g,
                                           float* __restrict__ stash_beta,
                                           int32_t    B,
                                           int32_t    H,
                                           int32_t    HV,
                                           int64_t    seq_size_per_block,
                                           float      q_scale,
                                           float      norm_eps,
                                           float      quant_eps,
                                           bool       use_qk_l2norm,
                                           bool       shared_weight,
                                           bool       has_stash,
                                           ScalarKind a_kind,
                                           ScalarKind b_kind,
                                           ScalarKind alog_kind,
                                           ScalarKind dt_bias_kind,
                                           ScalarKind weight_kind,
                                           int64_t    stride_qb,
                                           int64_t    stride_qh,
                                           int64_t    stride_kb,
                                           int64_t    stride_kh,
                                           int64_t    stride_vb,
                                           int64_t    stride_vh,
                                           int64_t    stride_zb,
                                           int64_t    stride_ab,
                                           int64_t    stride_bb,
                                           int64_t    ssm_stride_block,
                                           int64_t    block_map_stride,
                                           int64_t    stride_q_row,
                                           int64_t    stride_y_row,
                                           int64_t    aligned_M,
                                           int64_t    stride_sk_b,
                                           int64_t    stride_sk_h,
                                           int64_t    stride_sv_b,
                                           int64_t    stride_sv_hv,
                                           int64_t    stride_sg_b,
                                           int64_t    stride_sb_b) {
    const int32_t hv      = static_cast<int32_t>(blockIdx.x);
    const int32_t b       = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane    = tid & 31;
    if (hv >= HV || b >= B) {
        return;
    }

    const int32_t group_sz = HV / H;
    const int32_t i_h      = hv / group_sz;
    const int32_t k_start  = lane * kColsPerLane;

    __shared__ float         s_k[kDim];
    __shared__ float         s_q[kDim];
    __shared__ float         s_v[kDim];
    __shared__ float         s_o[kDim];
    __shared__ float         s_z[kDim];
    __shared__ float         s_w[kDim];
    __shared__ const StateT* s_h0_hv;
    __shared__ StateT*       s_ht_hv;
    __shared__ float         s_exp_g;
    __shared__ float         s_beta;
    __shared__ bool          s_has_init;
    __shared__ bool          s_valid_row;

    pdl_grid_dependency_sync();

    if (warp_id == 0) {
        float kv[4];
        loadVec4Float(k + static_cast<int64_t>(b) * stride_kb + static_cast<int64_t>(i_h) * stride_kh + k_start, kv);
        if (use_qk_l2norm) {
            float       sum_k2 = fmaf(kv[0], kv[0], fmaf(kv[1], kv[1], fmaf(kv[2], kv[2], kv[3] * kv[3])));
            const float k_inv  = rsqrtf(warpReduceSum(sum_k2) + kL2NormEps);
            kv[0] *= k_inv;
            kv[1] *= k_inv;
            kv[2] *= k_inv;
            kv[3] *= k_inv;
        }
        reinterpret_cast<float4*>(s_k)[lane] = make_float4(kv[0], kv[1], kv[2], kv[3]);
    } else if (warp_id == 1) {
        float qv[4];
        loadVec4Float(q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(i_h) * stride_qh + k_start, qv);
        float mult = q_scale;
        if (use_qk_l2norm) {
            const float sum_q2 = fmaf(qv[0], qv[0], fmaf(qv[1], qv[1], fmaf(qv[2], qv[2], qv[3] * qv[3])));
            mult *= rsqrtf(warpReduceSum(sum_q2) + kL2NormEps);
        }
        reinterpret_cast<float4*>(s_q)[lane] = make_float4(qv[0] * mult, qv[1] * mult, qv[2] * mult, qv[3] * mult);
    } else if (warp_id == 2) {
        float vv[4];
        loadVec4Float(v + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(hv) * stride_vh + k_start, vv);
        reinterpret_cast<float4*>(s_v)[lane] = make_float4(vv[0], vv[1], vv[2], vv[3]);
    } else if (warp_id == 3) {
        if (lane == 0) {
            const float a_val        = readScalarKind(a_ptr, static_cast<int64_t>(b) * stride_ab + hv, a_kind);
            const float b_val        = readScalarKind(b_ptr, static_cast<int64_t>(b) * stride_bb + hv, b_kind);
            const float dt_bias      = readScalarKind(dt_bias_ptr, hv, dt_bias_kind);
            const float neg_exp_alog = -expf(readScalarKind(a_log_ptr, hv, alog_kind));
            const float x            = a_val + dt_bias;
            const float softp        = (x <= kGatingThr) ? log1pf(expf(x)) : x;
            s_exp_g                  = expf(neg_exp_alog * softp);
            const float beta_r       = 1.0f / (1.0f + expf(-b_val));
            s_beta                   = roundBetaByKind(beta_r, b_kind);
        }
    } else if (warp_id == 4) {
        float zv[4];
        loadVec4Float(z + static_cast<int64_t>(b) * stride_zb + static_cast<int64_t>(hv) * kDim + k_start, zv);
        reinterpret_cast<float4*>(s_z)[lane] = make_float4(zv[0], zv[1], zv[2], zv[3]);
    } else if (warp_id == 5) {
        float         w_vals[4];
        const int64_t w_off = (shared_weight ? 0 : static_cast<int64_t>(hv) * kDim) + k_start;
        loadVec4WeightKind(norm_weight_ptr, w_off, weight_kind, w_vals);
        reinterpret_cast<float4*>(s_w)[lane] = make_float4(w_vals[0], w_vals[1], w_vals[2], w_vals[3]);
    } else if (warp_id == 6) {
        if (lane == 0) {
            const int64_t  seq_len        = static_cast<int64_t>(sequence_lengths[b]);
            bool           valid_row      = (seq_len > 0);
            const bool     has_init       = (seq_len >= 2);
            const int64_t  base_write_off = valid_row ? ((seq_len - 1) / seq_size_per_block) : 0;
            const int32_t* bm_row         = block_map + static_cast<int64_t>(b) * block_map_stride;
            int64_t        read_block_id  = 0;
            int64_t        write_block_id = 0;
            if (valid_row) {
                const int64_t load_off = has_init ? ((seq_len - 2) / seq_size_per_block) : base_write_off;
                read_block_id          = static_cast<int64_t>(bm_row[load_off]);
                valid_row              = (read_block_id > 0);
                if constexpr (!DEFER_COMMIT) {
                    if (valid_row) {
                        write_block_id =
                            (has_init && load_off != base_write_off) ? static_cast<int64_t>(bm_row[base_write_off]) :
                                                                       read_block_id;
                    }
                }
            }
            const int64_t ssm_hv_off = static_cast<int64_t>(hv) * kDim * kDim;
            s_valid_row              = valid_row;
            s_has_init               = has_init;
            s_h0_hv                  = (valid_row && has_init) ? (ssm_states + read_block_id * ssm_stride_block + ssm_hv_off) : nullptr;
            if constexpr (!DEFER_COMMIT) {
                s_ht_hv =
                    (valid_row && write_block_id > 0) ? (ssm_states + write_block_id * ssm_stride_block + ssm_hv_off) : nullptr;
            } else {
                s_ht_hv = nullptr;
            }
        }
    }

    __syncthreads();

    if (!s_valid_row) {
        if (warp_id == 0) {
            zeroOutputsWarp<ValT, QUANT_MODE>(
                output_q, output_s, output_y, stride_q_row, stride_y_row, aligned_M, b, 1, hv, HV, quant_eps, lane);
            pdl_trigger_launch_completion();
        }
        return;
    }

    if constexpr (DEFER_COMMIT) {
        if (has_stash) {
            if (warp_id == 0 && (hv == i_h * group_sz)) {
                const float4 k4 = reinterpret_cast<const float4*>(s_k)[lane];
                const float  kv[4] = {k4.x, k4.y, k4.z, k4.w};
                storeVec4FromFloat(
                    stash_k + static_cast<int64_t>(b) * stride_sk_b + static_cast<int64_t>(i_h) * stride_sk_h + k_start,
                    kv);
            } else if (warp_id == 1) {
                copyVec4Same(v + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(hv) * stride_vh + k_start,
                             stash_v + static_cast<int64_t>(b) * stride_sv_b + static_cast<int64_t>(hv) * stride_sv_hv
                                 + k_start);
            } else if (warp_id == 2 && lane == 0) {
                stash_exp_g[static_cast<int64_t>(b) * stride_sg_b + hv] = s_exp_g;
                stash_beta[static_cast<int64_t>(b) * stride_sb_b + hv]  = s_beta;
            }
        }
    }

    const int32_t v_base = warp_id * kRowsPerWarp;
    float         h[kRowsPerWarp][kColsPerLane];
    if (s_has_init) {
        const StateT* h0_warp = s_h0_hv + static_cast<int64_t>(v_base) * kDim + k_start;
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            loadVec4Float<StateT, true>(h0_warp + static_cast<int64_t>(r) * kDim, h[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
            for (int c = 0; c < kColsPerLane; ++c) {
                h[r][c] = 0.0f;
            }
        }
    }

    const float  exp_g = s_exp_g;
    const float  beta  = s_beta;
    const float4 k4    = reinterpret_cast<const float4*>(s_k)[lane];
    const float4 q4    = reinterpret_cast<const float4*>(s_q)[lane];

    float partial_work[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        h[r][0] *= exp_g;
        h[r][1] *= exp_g;
        h[r][2] *= exp_g;
        h[r][3] *= exp_g;
        partial_work[r] = fmaf(h[r][0], k4.x, fmaf(h[r][1], k4.y, fmaf(h[r][2], k4.z, h[r][3] * k4.w)));
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        partial_work[r] = warpReduceSum(partial_work[r]);
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float v_row = s_v[v_base + r];
        const float dv    = (v_row - partial_work[r]) * beta;
        h[r][0]           = fmaf(dv, k4.x, h[r][0]);
        h[r][1]           = fmaf(dv, k4.y, h[r][1]);
        h[r][2]           = fmaf(dv, k4.z, h[r][2]);
        h[r][3]           = fmaf(dv, k4.w, h[r][3]);
        partial_work[r]   = fmaf(h[r][0], q4.x, fmaf(h[r][1], q4.y, fmaf(h[r][2], q4.z, h[r][3] * q4.w)));
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        partial_work[r] = warpReduceSum(partial_work[r]);
        if (lane == 0) {
            s_o[v_base + r] = partial_work[r];
        }
    }

    __syncthreads();

    if (warp_id == 0) {
        const float4 z4 = reinterpret_cast<const float4*>(s_z)[lane];
        normGatedEpilogueWarpVec4<ValT, QUANT_MODE, IS_SIGMOID>(s_o,
                                                                z4,
                                                                s_w,
                                                                output_q,
                                                                output_s,
                                                                output_y,
                                                                stride_q_row,
                                                                stride_y_row,
                                                                aligned_M,
                                                                b,
                                                                hv,
                                                                HV,
                                                                norm_eps,
                                                                quant_eps,
                                                                lane);
    }

    if constexpr (!DEFER_COMMIT) {
        StateT* ht_hv = s_ht_hv;
        if (ht_hv != nullptr) {
            StateT* ht_warp = ht_hv + static_cast<int64_t>(v_base) * kDim + k_start;
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                storeVec4FromFloat<StateT, true>(ht_warp + static_cast<int64_t>(r) * kDim, h[r]);
            }
        }
    }

    pdl_trigger_launch_completion();
}

// Fast multi-step kernel for 2 <= T <= kMaxPrefetchT (8):
// - Preloads all T steps of q, k, v, gating across all 16 warps in parallel
// - Unrolled recurrence with ZERO __syncthreads() between t = 0..T-1
// - Parallel epilogue across warps 0..T-1 simultaneously
// - Optional CONST_T (> 0) shrinks SMEM and unrolls recurrence to minimize SM90 register/SMEM pressure.
template<typename StateT, typename ValT, int QUANT_MODE, bool IS_SIGMOID, bool DEFER_COMMIT, int32_t CONST_T = 0>
__global__ void __launch_bounds__(kCtaThreads, 2)
    gdnFusedRecurrentNormQuantPrefetchKernel(const ValT* __restrict__ q,
                                             const ValT* __restrict__ k,
                                             const ValT* __restrict__ v,
                                             const ValT* __restrict__ z,
                                             const void* __restrict__ a_ptr,
                                             const void* __restrict__ b_ptr,
                                             const void* __restrict__ a_log_ptr,
                                             const void* __restrict__ dt_bias_ptr,
                                             StateT* __restrict__ ssm_states,
                                             const int32_t* __restrict__ block_map,
                                             const int32_t* __restrict__ sequence_lengths,
                                             const void* __restrict__ norm_weight_ptr,
                                             c10::Float8_e4m3fn* __restrict__ output_q,
                                             void* __restrict__ output_s,
                                             ValT* __restrict__ output_y,
                                             float* __restrict__ stash_k,
                                             ValT* __restrict__ stash_v,
                                             float* __restrict__ stash_exp_g,
                                             float* __restrict__ stash_beta,
                                             int32_t    B,
                                             int32_t    T,
                                             int32_t    H,
                                             int32_t    HV,
                                             int64_t    seq_size_per_block,
                                             float      q_scale,
                                             float      norm_eps,
                                             float      quant_eps,
                                             bool       use_qk_l2norm,
                                             bool       shared_weight,
                                             bool       has_stash,
                                             ScalarKind a_kind,
                                             ScalarKind b_kind,
                                             ScalarKind alog_kind,
                                             ScalarKind dt_bias_kind,
                                             ScalarKind weight_kind,
                                             int64_t    stride_qb,
                                             int64_t    stride_qt,
                                             int64_t    stride_qh,
                                             int64_t    stride_kb,
                                             int64_t    stride_kt,
                                             int64_t    stride_kh,
                                             int64_t    stride_vb,
                                             int64_t    stride_vt,
                                             int64_t    stride_vh,
                                             int64_t    stride_zb,
                                             int64_t    stride_ab,
                                             int64_t    stride_at,
                                             int64_t    stride_bb,
                                             int64_t    stride_bt,
                                             int64_t    ssm_stride_block,
                                             int64_t    block_map_stride,
                                             int64_t    stride_q_row,
                                             int64_t    stride_y_row,
                                             int64_t    aligned_M,
                                             int64_t    stride_sk_b,
                                             int64_t    stride_sk_t,
                                             int64_t    stride_sk_h,
                                             int64_t    stride_sv_b,
                                             int64_t    stride_sv_t,
                                             int64_t    stride_sv_hv,
                                             int64_t    stride_sg_b,
                                             int64_t    stride_sg_t,
                                             int64_t    stride_sb_b,
                                             int64_t    stride_sb_t) {
    const int32_t hv      = static_cast<int32_t>(blockIdx.x);
    const int32_t b       = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane    = tid & 31;
    if (hv >= HV || b >= B) {
        return;
    }

    const int32_t group_sz   = HV / H;
    const int32_t i_h        = hv / group_sz;
    const int32_t k_start    = lane * kColsPerLane;
    const int64_t ssm_hv_off = static_cast<int64_t>(hv) * kDim * kDim;
    constexpr int32_t kSmemT     = (CONST_T > 0) ? CONST_T : kMaxPrefetchT;
    const int32_t     actual_T   = (CONST_T > 0) ? CONST_T : T;

    __shared__ float         s_k[kSmemT][kDim];
    __shared__ float         s_q[kSmemT][kDim];
    __shared__ float         s_v[kSmemT][kDim];
    __shared__ float         s_o[kSmemT][kDim];
    __shared__ float         s_w[kDim];
    __shared__ float         s_exp_g[kSmemT];
    __shared__ float         s_beta[kSmemT];
    __shared__ const StateT* s_h0_hv;
    __shared__ StateT*       s_write_ptrs[kSmemT];
    __shared__ bool          s_has_init;
    __shared__ bool          s_valid_row;

    pdl_grid_dependency_sync();

    // Parallel Phase 0 across all 16 warps:
    // - warps 0..7 load k[0..T-1] (+L2 norm) and v[0..T-1]
    // - warps 8..15 load q[0..T-1] (+L2 norm)
    // - warp 0 lane 0 starts seq_len -> block_map resolution early
    // - warp 8 loads norm_weight; warp 9 lanes 0..T-1 compute gating exp_g & beta
    if (warp_id == 0 && lane == 0) {
        const int64_t  seq_len        = static_cast<int64_t>(sequence_lengths[b]);
        bool           valid_row      = (seq_len > 0);
        const bool     has_init       = (seq_len >= 2);
        const int64_t  base_write_off = valid_row ? ((seq_len - 1) / seq_size_per_block) : 0;
        const int32_t* bm_row         = block_map + static_cast<int64_t>(b) * block_map_stride;
        int64_t        read_block_id  = 0;
        if (valid_row) {
            const int64_t load_off = has_init ? ((seq_len - 2) / seq_size_per_block) : base_write_off;
            read_block_id          = static_cast<int64_t>(bm_row[load_off]);
            valid_row              = (read_block_id > 0);
        }
        s_valid_row = valid_row;
        s_has_init  = has_init;
        s_h0_hv     = (valid_row && has_init) ? (ssm_states + read_block_id * ssm_stride_block + ssm_hv_off) : nullptr;
        if constexpr (!DEFER_COMMIT) {
            for (int32_t t = 0; t < actual_T; ++t) {
                StateT* wt = nullptr;
                if (valid_row) {
                    const int64_t wb_id = static_cast<int64_t>(bm_row[base_write_off + t]);
                    if (wb_id > 0) {
                        wt = ssm_states + wb_id * ssm_stride_block + ssm_hv_off;
                    }
                }
                s_write_ptrs[t] = wt;
            }
        }
    }

    if (warp_id < actual_T) {
        const int32_t step = warp_id;
        float         kv[4];
        loadVec4Float(
            k + static_cast<int64_t>(b) * stride_kb + static_cast<int64_t>(step) * stride_kt
                + static_cast<int64_t>(i_h) * stride_kh + k_start,
            kv);
        if (use_qk_l2norm) {
            float       sum_k2 = fmaf(kv[0], kv[0], fmaf(kv[1], kv[1], fmaf(kv[2], kv[2], kv[3] * kv[3])));
            const float k_inv  = rsqrtf(warpReduceSum(sum_k2) + kL2NormEps);
            kv[0] *= k_inv;
            kv[1] *= k_inv;
            kv[2] *= k_inv;
            kv[3] *= k_inv;
        }
        reinterpret_cast<float4*>(s_k[step])[lane] = make_float4(kv[0], kv[1], kv[2], kv[3]);

        float vv[4];
        loadVec4Float(
            v + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(step) * stride_vt
                + static_cast<int64_t>(hv) * stride_vh + k_start,
            vv);
        reinterpret_cast<float4*>(s_v[step])[lane] = make_float4(vv[0], vv[1], vv[2], vv[3]);
    } else if (warp_id >= 8) {
        const int32_t step = warp_id - 8;
        if (step < actual_T) {
            float qv[4];
            loadVec4Float(
                q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(step) * stride_qt
                    + static_cast<int64_t>(i_h) * stride_qh + k_start,
                qv);
            float mult = q_scale;
            if (use_qk_l2norm) {
                const float sum_q2 = fmaf(qv[0], qv[0], fmaf(qv[1], qv[1], fmaf(qv[2], qv[2], qv[3] * qv[3])));
                mult *= rsqrtf(warpReduceSum(sum_q2) + kL2NormEps);
            }
            reinterpret_cast<float4*>(s_q[step])[lane] =
                make_float4(qv[0] * mult, qv[1] * mult, qv[2] * mult, qv[3] * mult);
        }
        if (warp_id == 8) {
            float         w_vals[4];
            const int64_t w_off = (shared_weight ? 0 : static_cast<int64_t>(hv) * kDim) + k_start;
            loadVec4WeightKind(norm_weight_ptr, w_off, weight_kind, w_vals);
            reinterpret_cast<float4*>(s_w)[lane] = make_float4(w_vals[0], w_vals[1], w_vals[2], w_vals[3]);
        } else if (warp_id == 9 && lane < actual_T) {
            const float a_val        = readScalarKind(a_ptr, static_cast<int64_t>(b) * stride_ab + static_cast<int64_t>(lane) * stride_at + hv, a_kind);
            const float b_val        = readScalarKind(b_ptr, static_cast<int64_t>(b) * stride_bb + static_cast<int64_t>(lane) * stride_bt + hv, b_kind);
            const float dt_bias      = readScalarKind(dt_bias_ptr, hv, dt_bias_kind);
            const float neg_exp_alog = -expf(readScalarKind(a_log_ptr, hv, alog_kind));
            const float x            = a_val + dt_bias;
            const float softp        = (x <= kGatingThr) ? log1pf(expf(x)) : x;
            s_exp_g[lane]            = expf(neg_exp_alog * softp);
            const float beta_r       = 1.0f / (1.0f + expf(-b_val));
            s_beta[lane]             = roundBetaByKind(beta_r, b_kind);
        }
    }

    __syncthreads();

    if (!s_valid_row) {
        if (warp_id == 0) {
            zeroOutputsWarp<ValT, QUANT_MODE>(output_q,
                                              output_s,
                                              output_y,
                                              stride_q_row,
                                              stride_y_row,
                                              aligned_M,
                                              b,
                                              actual_T,
                                              hv,
                                              HV,
                                              quant_eps,
                                              lane);
            pdl_trigger_launch_completion();
        }
        return;
    }

    if constexpr (DEFER_COMMIT) {
        if (has_stash && warp_id < actual_T) {
            const int32_t step = warp_id;
            if (hv == i_h * group_sz) {
                const float4 k4    = reinterpret_cast<const float4*>(s_k[step])[lane];
                const float  kv[4] = {k4.x, k4.y, k4.z, k4.w};
                storeVec4FromFloat(stash_k + static_cast<int64_t>(b) * stride_sk_b + static_cast<int64_t>(step) * stride_sk_t
                                       + static_cast<int64_t>(i_h) * stride_sk_h + k_start,
                                   kv);
            }
            copyVec4Same(v + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(step) * stride_vt
                             + static_cast<int64_t>(hv) * stride_vh + k_start,
                         stash_v + static_cast<int64_t>(b) * stride_sv_b + static_cast<int64_t>(step) * stride_sv_t
                             + static_cast<int64_t>(hv) * stride_sv_hv + k_start);
            if (lane == 0) {
                stash_exp_g[static_cast<int64_t>(b) * stride_sg_b + static_cast<int64_t>(step) * stride_sg_t + hv] =
                    s_exp_g[step];
                stash_beta[static_cast<int64_t>(b) * stride_sb_b + static_cast<int64_t>(step) * stride_sb_t + hv] =
                    s_beta[step];
            }
        }
    }

    const int32_t v_base = warp_id * kRowsPerWarp;
    float         h[kRowsPerWarp][kColsPerLane];
    if (s_has_init) {
        const StateT* h0_warp = s_h0_hv + static_cast<int64_t>(v_base) * kDim + k_start;
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            loadVec4Float<StateT, true>(h0_warp + static_cast<int64_t>(r) * kDim, h[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
            for (int c = 0; c < kColsPerLane; ++c) {
                h[r][c] = 0.0f;
            }
        }
    }

    auto run_step = [&](int32_t t) {
        const float  exp_g = s_exp_g[t];
        const float  beta  = s_beta[t];
        const float4 k4    = reinterpret_cast<const float4*>(s_k[t])[lane];
        const float4 q4    = reinterpret_cast<const float4*>(s_q[t])[lane];

        float partial_work[kRowsPerWarp];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            h[r][0] *= exp_g;
            h[r][1] *= exp_g;
            h[r][2] *= exp_g;
            h[r][3] *= exp_g;
            partial_work[r] = fmaf(h[r][0], k4.x, fmaf(h[r][1], k4.y, fmaf(h[r][2], k4.z, h[r][3] * k4.w)));
        }
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            partial_work[r] = warpReduceSum(partial_work[r]);
        }

#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const float v_row = s_v[t][v_base + r];
            const float dv    = (v_row - partial_work[r]) * beta;
            h[r][0]           = fmaf(dv, k4.x, h[r][0]);
            h[r][1]           = fmaf(dv, k4.y, h[r][1]);
            h[r][2]           = fmaf(dv, k4.z, h[r][2]);
            h[r][3]           = fmaf(dv, k4.w, h[r][3]);
            partial_work[r]   = fmaf(h[r][0], q4.x, fmaf(h[r][1], q4.y, fmaf(h[r][2], q4.z, h[r][3] * q4.w)));
        }
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            partial_work[r] = warpReduceSum(partial_work[r]);
            if (lane == 0) {
                s_o[t][v_base + r] = partial_work[r];
            }
        }

        if constexpr (!DEFER_COMMIT) {
            StateT* ht_hv = s_write_ptrs[t];
            if (ht_hv != nullptr) {
                StateT* ht_warp = ht_hv + static_cast<int64_t>(v_base) * kDim + k_start;
#pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    storeVec4FromFloat<StateT, true>(ht_warp + static_cast<int64_t>(r) * kDim, h[r]);
                }
            }
        }
    };

    if constexpr (CONST_T > 0) {
#pragma unroll
        for (int32_t t = 0; t < CONST_T; ++t) {
            run_step(t);
        }
    } else {
        for (int32_t t = 0; t < actual_T; ++t) {
            run_step(t);
        }
    }

    __syncthreads();

    if (warp_id < actual_T) {
        const int32_t t     = warp_id;
        const int64_t row_t = static_cast<int64_t>(b) * actual_T + t;
        float         zv[4];
        loadVec4Float(z + row_t * stride_zb + static_cast<int64_t>(hv) * kDim + k_start, zv);
        const float4 z4 = make_float4(zv[0], zv[1], zv[2], zv[3]);
        normGatedEpilogueWarpVec4<ValT, QUANT_MODE, IS_SIGMOID>(s_o[t],
                                                                z4,
                                                                s_w,
                                                                output_q,
                                                                output_s,
                                                                output_y,
                                                                stride_q_row,
                                                                stride_y_row,
                                                                aligned_M,
                                                                row_t,
                                                                hv,
                                                                HV,
                                                                norm_eps,
                                                                quant_eps,
                                                                lane);
    }

    pdl_trigger_launch_completion();
}

// Fallback loop kernel for arbitrary T > kMaxPrefetchT (e.g., 9 <= T <= 16).
template<typename StateT, typename ValT, int QUANT_MODE, bool IS_SIGMOID, bool DEFER_COMMIT>
__global__ void __launch_bounds__(kCtaThreads, 2)
    gdnFusedRecurrentNormQuantLoopKernel(const ValT* __restrict__ q,
                                         const ValT* __restrict__ k,
                                         const ValT* __restrict__ v,
                                         const ValT* __restrict__ z,
                                         const void* __restrict__ a_ptr,
                                         const void* __restrict__ b_ptr,
                                         const void* __restrict__ a_log_ptr,
                                         const void* __restrict__ dt_bias_ptr,
                                         StateT* __restrict__ ssm_states,
                                         const int32_t* __restrict__ block_map,
                                         const int32_t* __restrict__ sequence_lengths,
                                         const void* __restrict__ norm_weight_ptr,
                                         c10::Float8_e4m3fn* __restrict__ output_q,
                                         void* __restrict__ output_s,
                                         ValT* __restrict__ output_y,
                                         float* __restrict__ stash_k,
                                         ValT* __restrict__ stash_v,
                                         float* __restrict__ stash_exp_g,
                                         float* __restrict__ stash_beta,
                                         int32_t    B,
                                         int32_t    T,
                                         int32_t    H,
                                         int32_t    HV,
                                         int64_t    seq_size_per_block,
                                         float      q_scale,
                                         float      norm_eps,
                                         float      quant_eps,
                                         bool       use_qk_l2norm,
                                         bool       shared_weight,
                                         bool       has_stash,
                                         ScalarKind a_kind,
                                         ScalarKind b_kind,
                                         ScalarKind alog_kind,
                                         ScalarKind dt_bias_kind,
                                         ScalarKind weight_kind,
                                         int64_t    stride_qb,
                                         int64_t    stride_qt,
                                         int64_t    stride_qh,
                                         int64_t    stride_kb,
                                         int64_t    stride_kt,
                                         int64_t    stride_kh,
                                         int64_t    stride_vb,
                                         int64_t    stride_vt,
                                         int64_t    stride_vh,
                                         int64_t    stride_zb,
                                         int64_t    stride_ab,
                                         int64_t    stride_at,
                                         int64_t    stride_bb,
                                         int64_t    stride_bt,
                                         int64_t    ssm_stride_block,
                                         int64_t    block_map_stride,
                                         int64_t    stride_q_row,
                                         int64_t    stride_y_row,
                                         int64_t    aligned_M,
                                         int64_t    stride_sk_b,
                                         int64_t    stride_sk_t,
                                         int64_t    stride_sk_h,
                                         int64_t    stride_sv_b,
                                         int64_t    stride_sv_t,
                                         int64_t    stride_sv_hv,
                                         int64_t    stride_sg_b,
                                         int64_t    stride_sg_t,
                                         int64_t    stride_sb_b,
                                         int64_t    stride_sb_t) {
    const int32_t hv      = static_cast<int32_t>(blockIdx.x);
    const int32_t b       = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane    = tid & 31;
    if (hv >= HV || b >= B) {
        return;
    }

    const int32_t group_sz     = HV / H;
    const int32_t i_h                  = hv / group_sz;
    const int32_t v_base       = warp_id * kRowsPerWarp;
    const int32_t k_start      = lane * kColsPerLane;
    const int64_t ssm_hv_off   = static_cast<int64_t>(hv) * kDim * kDim;
    const int32_t* __restrict__ bm_row = block_map + static_cast<int64_t>(b) * block_map_stride;

    __shared__ float         s_k[kDim];
    __shared__ float         s_q[kDim];
    __shared__ float         s_v[kDim];
    __shared__ float         s_o[kDim];
    __shared__ float         s_z[2][kDim];
    __shared__ float         s_w[kDim];
    __shared__ const StateT* s_h0_hv;
    __shared__ int64_t       s_base_write_off;
    __shared__ bool          s_has_init;
    __shared__ bool          s_valid_row;
    __shared__ float         s_neg_exp_alog;
    __shared__ float         s_dt_bias;
    __shared__ float         s_exp_g;
    __shared__ float         s_beta;

    pdl_grid_dependency_sync();

    if (tid == 0) {
        const int64_t seq_len        = static_cast<int64_t>(sequence_lengths[b]);
        bool          valid_row      = (seq_len > 0);
        const bool    has_init       = (seq_len >= 2);
        const int64_t base_write_off = valid_row ? ((seq_len - 1) / seq_size_per_block) : 0;
        int64_t       read_block_id  = 0;
        if (valid_row) {
            const int64_t load_off = has_init ? ((seq_len - 2) / seq_size_per_block) : base_write_off;
            read_block_id          = static_cast<int64_t>(bm_row[load_off]);
            valid_row              = (read_block_id > 0);
        }
        s_base_write_off = base_write_off;
        s_h0_hv          = (valid_row && has_init) ? (ssm_states + read_block_id * ssm_stride_block + ssm_hv_off) : nullptr;
        s_has_init       = has_init;
        s_valid_row      = valid_row;
        s_neg_exp_alog   = -expf(readScalarKind(a_log_ptr, hv, alog_kind));
        s_dt_bias        = readScalarKind(dt_bias_ptr, hv, dt_bias_kind);
    }

    if (warp_id == 5) {
        float         w_vals[4];
        const int64_t w_off = (shared_weight ? 0 : static_cast<int64_t>(hv) * kDim) + k_start;
        loadVec4WeightKind(norm_weight_ptr, w_off, weight_kind, w_vals);
        reinterpret_cast<float4*>(s_w)[lane] = make_float4(w_vals[0], w_vals[1], w_vals[2], w_vals[3]);
    }
    __syncthreads();

    if (!s_valid_row) {
        if (warp_id == 0) {
            zeroOutputsWarp<ValT, QUANT_MODE>(
                output_q, output_s, output_y, stride_q_row, stride_y_row, aligned_M, b, T, hv, HV, quant_eps, lane);
            pdl_trigger_launch_completion();
        }
        return;
    }

    float h[kRowsPerWarp][kColsPerLane];
    if (s_has_init) {
        const StateT* h0_warp = s_h0_hv + static_cast<int64_t>(v_base) * kDim + k_start;
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            loadVec4Float<StateT, true>(h0_warp + static_cast<int64_t>(r) * kDim, h[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
            for (int c = 0; c < kColsPerLane; ++c) {
                h[r][c] = 0.0f;
            }
        }
    }

    const int64_t base_write_off = s_base_write_off;

    auto prep_step = [&](int32_t step) {
        const int64_t row_t = static_cast<int64_t>(b) * T + step;
        if (warp_id == 0) {
            float kv[4];
            loadVec4Float(
                k + static_cast<int64_t>(b) * stride_kb + static_cast<int64_t>(step) * stride_kt
                    + static_cast<int64_t>(i_h) * stride_kh + k_start,
                kv);
            if (use_qk_l2norm) {
                float       sum_k2 = fmaf(kv[0], kv[0], fmaf(kv[1], kv[1], fmaf(kv[2], kv[2], kv[3] * kv[3])));
                const float k_inv  = rsqrtf(warpReduceSum(sum_k2) + kL2NormEps);
                kv[0] *= k_inv;
                kv[1] *= k_inv;
                kv[2] *= k_inv;
                kv[3] *= k_inv;
            }
            reinterpret_cast<float4*>(s_k)[lane] = make_float4(kv[0], kv[1], kv[2], kv[3]);
            if constexpr (DEFER_COMMIT) {
                if (has_stash && (hv == i_h * group_sz)) {
                    storeVec4FromFloat(stash_k + static_cast<int64_t>(b) * stride_sk_b + static_cast<int64_t>(step) * stride_sk_t
                                           + static_cast<int64_t>(i_h) * stride_sk_h + k_start,
                                       kv);
                }
            }
        } else if (warp_id == 1) {
            float qv[4];
            loadVec4Float(
                q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(step) * stride_qt
                    + static_cast<int64_t>(i_h) * stride_qh + k_start,
                qv);
            float mult = q_scale;
            if (use_qk_l2norm) {
                const float sum_q2 = fmaf(qv[0], qv[0], fmaf(qv[1], qv[1], fmaf(qv[2], qv[2], qv[3] * qv[3])));
                mult *= rsqrtf(warpReduceSum(sum_q2) + kL2NormEps);
            }
            reinterpret_cast<float4*>(s_q)[lane] =
                make_float4(qv[0] * mult, qv[1] * mult, qv[2] * mult, qv[3] * mult);
        } else if (warp_id == 2) {
            const ValT* vp = v + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(step) * stride_vt
                             + static_cast<int64_t>(hv) * stride_vh + k_start;
            float vv[4];
            loadVec4Float(vp, vv);
            reinterpret_cast<float4*>(s_v)[lane] = make_float4(vv[0], vv[1], vv[2], vv[3]);
            if constexpr (DEFER_COMMIT) {
                if (has_stash) {
                    copyVec4Same(vp,
                                 stash_v + static_cast<int64_t>(b) * stride_sv_b + static_cast<int64_t>(step) * stride_sv_t
                                     + static_cast<int64_t>(hv) * stride_sv_hv + k_start);
                }
            }
        } else if (warp_id == 3 && lane == 0) {
            const float a_val  = readScalarKind(a_ptr, static_cast<int64_t>(b) * stride_ab + static_cast<int64_t>(step) * stride_at + hv, a_kind);
            const float b_val  = readScalarKind(b_ptr, static_cast<int64_t>(b) * stride_bb + static_cast<int64_t>(step) * stride_bt + hv, b_kind);
            const float x      = a_val + s_dt_bias;
            const float softp  = (x <= kGatingThr) ? log1pf(expf(x)) : x;
            const float exp_g  = expf(s_neg_exp_alog * softp);
            const float beta   = roundBetaByKind(1.0f / (1.0f + expf(-b_val)), b_kind);
            s_exp_g            = exp_g;
            s_beta             = beta;
            if constexpr (DEFER_COMMIT) {
                if (has_stash) {
                    stash_exp_g[static_cast<int64_t>(b) * stride_sg_b + static_cast<int64_t>(step) * stride_sg_t + hv] = exp_g;
                    stash_beta[static_cast<int64_t>(b) * stride_sb_b + static_cast<int64_t>(step) * stride_sb_t + hv]  = beta;
                }
            }
        } else if (warp_id == 4) {
            float zv[4];
            loadVec4Float(z + row_t * stride_zb + static_cast<int64_t>(hv) * kDim + k_start, zv);
            reinterpret_cast<float4*>(s_z[step & 1])[lane] = make_float4(zv[0], zv[1], zv[2], zv[3]);
        }
    };

    prep_step(0);

    for (int32_t t = 0; t < T; ++t) {
        __syncthreads();

        const float  exp_g = s_exp_g;
        const float  beta  = s_beta;
        const float4 k4    = reinterpret_cast<const float4*>(s_k)[lane];
        const float4 q4    = reinterpret_cast<const float4*>(s_q)[lane];

        float partial_work[kRowsPerWarp];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            h[r][0] *= exp_g;
            h[r][1] *= exp_g;
            h[r][2] *= exp_g;
            h[r][3] *= exp_g;
            partial_work[r] = fmaf(h[r][0], k4.x, fmaf(h[r][1], k4.y, fmaf(h[r][2], k4.z, h[r][3] * k4.w)));
        }
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            partial_work[r] = warpReduceSum(partial_work[r]);
        }

#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const float v_row = s_v[v_base + r];
            const float dv    = (v_row - partial_work[r]) * beta;
            h[r][0]           = fmaf(dv, k4.x, h[r][0]);
            h[r][1]           = fmaf(dv, k4.y, h[r][1]);
            h[r][2]           = fmaf(dv, k4.z, h[r][2]);
            h[r][3]           = fmaf(dv, k4.w, h[r][3]);
            partial_work[r]   = fmaf(h[r][0], q4.x, fmaf(h[r][1], q4.y, fmaf(h[r][2], q4.z, h[r][3] * q4.w)));
        }
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            partial_work[r] = warpReduceSum(partial_work[r]);
            if (lane == 0) {
                s_o[v_base + r] = partial_work[r];
            }
        }

        __syncthreads();

        const int64_t row_t = static_cast<int64_t>(b) * T + t;
        if (warp_id == 0) {
            const float4 z4 = reinterpret_cast<const float4*>(s_z[t & 1])[lane];
            normGatedEpilogueWarpVec4<ValT, QUANT_MODE, IS_SIGMOID>(s_o,
                                                                    z4,
                                                                    s_w,
                                                                    output_q,
                                                                    output_s,
                                                                    output_y,
                                                                    stride_q_row,
                                                                    stride_y_row,
                                                                    aligned_M,
                                                                    row_t,
                                                                    hv,
                                                                    HV,
                                                                    norm_eps,
                                                                    quant_eps,
                                                                    lane);
        }

        if constexpr (!DEFER_COMMIT) {
            const int64_t write_block_id = static_cast<int64_t>(bm_row[base_write_off + t]);
            if (write_block_id > 0) {
                StateT* ht_warp = ssm_states + write_block_id * ssm_stride_block + ssm_hv_off + static_cast<int64_t>(v_base) * kDim + k_start;
#pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    storeVec4FromFloat<StateT, true>(ht_warp + static_cast<int64_t>(r) * kDim, h[r]);
                }
            }
        }

        if (t + 1 < T) {
            prep_step(t + 1);
        }
    }

    __syncthreads();
    pdl_trigger_launch_completion();
}

// H20 SM90 low-concurrency occupancy kernel (Stage 1 of 2):
// Splits V=128 rows across SPLIT_V CTAs (8 warps = 256 threads/CTA) so small-B*HV
// workloads (e.g. B=1..3, HV=12) fill 48..72 SMs instead of 12..36 SMs.
template<typename StateT, typename ValT, int32_t SPLIT_V, bool DEFER_COMMIT, int32_t CONST_T = 0>
__global__ void __launch_bounds__(256, SPLIT_V) gdnSplitVRecurrentKernel(const ValT* __restrict__ q,
                                                                         const ValT* __restrict__ k,
                                                                         const ValT* __restrict__ v,
                                                                         const void* __restrict__ a_ptr,
                                                                         const void* __restrict__ b_ptr,
                                                                         const void* __restrict__ a_log_ptr,
                                                                         const void* __restrict__ dt_bias_ptr,
                                                                         StateT* __restrict__ ssm_states,
                                                                         const int32_t* __restrict__ block_map,
                                                                         const int32_t* __restrict__ sequence_lengths,
                                                                         float* __restrict__ o_tmp,
                                                                         float* __restrict__ stash_k,
                                                                         ValT* __restrict__ stash_v,
                                                                         float* __restrict__ stash_exp_g,
                                                                         float* __restrict__ stash_beta,
                                                                         int32_t    B,
                                                                         int32_t    T,
                                                                         int32_t    H,
                                                                         int32_t    HV,
                                                                         int64_t    seq_size_per_block,
                                                                         float      q_scale,
                                                                         bool       use_qk_l2norm,
                                                                         bool       has_stash,
                                                                         ScalarKind a_kind,
                                                                         ScalarKind b_kind,
                                                                         ScalarKind alog_kind,
                                                                         ScalarKind dt_bias_kind,
                                                                         int64_t    stride_qb,
                                                                         int64_t    stride_qt,
                                                                         int64_t    stride_qh,
                                                                         int64_t    stride_kb,
                                                                         int64_t    stride_kt,
                                                                         int64_t    stride_kh,
                                                                         int64_t    stride_vb,
                                                                         int64_t    stride_vt,
                                                                         int64_t    stride_vh,
                                                                         int64_t    stride_ab,
                                                                         int64_t    stride_at,
                                                                         int64_t    stride_bb,
                                                                         int64_t    stride_bt,
                                                                         int64_t    ssm_stride_block,
                                                                         int64_t    block_map_stride,
                                                                         int64_t    stride_o_row,
                                                                         int64_t    stride_sk_b,
                                                                         int64_t    stride_sk_t,
                                                                         int64_t    stride_sk_h,
                                                                         int64_t    stride_sv_b,
                                                                         int64_t    stride_sv_t,
                                                                         int64_t    stride_sv_hv,
                                                                         int64_t    stride_sg_b,
                                                                         int64_t    stride_sg_t,
                                                                         int64_t    stride_sb_b,
                                                                         int64_t    stride_sb_t) {
    static_assert(SPLIT_V == 2 || SPLIT_V == 4, "SPLIT_V must be 2 or 4");
    constexpr int32_t kSplitWarps       = 8;
    constexpr int32_t kVPerCta          = kDim / SPLIT_V;
    constexpr int32_t kSplitRowsPerWarp = kVPerCta / kSplitWarps;
    constexpr int32_t kSmemT            = (CONST_T > 0) ? CONST_T : kMaxPrefetchT;
    const int32_t     actual_T          = (CONST_T > 0) ? CONST_T : T;

    const int32_t hv        = static_cast<int32_t>(blockIdx.x);
    const int32_t by        = static_cast<int32_t>(blockIdx.y);
    const int32_t b         = by / SPLIT_V;
    const int32_t split_idx = by - b * SPLIT_V;
    const int32_t tid       = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id   = tid >> 5;
    const int32_t lane      = tid & 31;
    if (hv >= HV || b >= B) {
        return;
    }

    const int32_t group_sz     = HV / H;
    const int32_t i_h          = hv / group_sz;
    const int32_t k_start      = lane * kColsPerLane;
    const int32_t v_cta_base   = split_idx * kVPerCta;
    const int32_t v_local_base = warp_id * kSplitRowsPerWarp;
    const int32_t v_warp_base  = v_cta_base + v_local_base;
    const int64_t ssm_hv_off   = static_cast<int64_t>(hv) * kDim * kDim;

    __shared__ float         s_k[kSmemT][kDim];
    __shared__ float         s_q[kSmemT][kDim];
    __shared__ float         s_v[kSmemT][kVPerCta];
    __shared__ float         s_exp_g[kSmemT];
    __shared__ float         s_beta[kSmemT];
    __shared__ const StateT* s_h0_hv;
    __shared__ StateT*       s_write_ptrs[kSmemT];
    __shared__ bool          s_has_init;
    __shared__ bool          s_valid_row;

    pdl_grid_dependency_sync();

    if (warp_id == 0 && lane == 0) {
        const int64_t  seq_len        = static_cast<int64_t>(sequence_lengths[b]);
        bool           valid_row      = (seq_len > 0);
        const bool     has_init       = (seq_len >= 2);
        const int64_t  base_write_off = valid_row ? ((seq_len - 1) / seq_size_per_block) : 0;
        const int32_t* bm_row         = block_map + static_cast<int64_t>(b) * block_map_stride;
        int64_t        read_block_id  = 0;
        if (valid_row) {
            const int64_t load_off = has_init ? ((seq_len - 2) / seq_size_per_block) : base_write_off;
            read_block_id          = static_cast<int64_t>(bm_row[load_off]);
            valid_row              = (read_block_id > 0);
        }
        s_valid_row = valid_row;
        s_has_init  = has_init;
        s_h0_hv     = (valid_row && has_init) ? (ssm_states + read_block_id * ssm_stride_block + ssm_hv_off) : nullptr;
        if constexpr (!DEFER_COMMIT) {
            for (int32_t t = 0; t < actual_T; ++t) {
                StateT* wt = nullptr;
                if (valid_row) {
                    const int64_t wb_id = static_cast<int64_t>(bm_row[base_write_off + t]);
                    if (wb_id > 0) {
                        wt = ssm_states + wb_id * ssm_stride_block + ssm_hv_off;
                    }
                }
                s_write_ptrs[t] = wt;
            }
        }
    }

    if (warp_id < actual_T) {
        const int32_t step = warp_id;
        float         kv[4];
        loadVec4Float(k + static_cast<int64_t>(b) * stride_kb + static_cast<int64_t>(step) * stride_kt
                          + static_cast<int64_t>(i_h) * stride_kh + k_start,
                      kv);
        if (use_qk_l2norm) {
            float       sum_k2 = fmaf(kv[0], kv[0], fmaf(kv[1], kv[1], fmaf(kv[2], kv[2], kv[3] * kv[3])));
            const float k_inv  = rsqrtf(warpReduceSum(sum_k2) + kL2NormEps);
            kv[0] *= k_inv;
            kv[1] *= k_inv;
            kv[2] *= k_inv;
            kv[3] *= k_inv;
        }
        reinterpret_cast<float4*>(s_k[step])[lane] = make_float4(kv[0], kv[1], kv[2], kv[3]);

        float qv[4];
        loadVec4Float(q + static_cast<int64_t>(b) * stride_qb + static_cast<int64_t>(step) * stride_qt
                          + static_cast<int64_t>(i_h) * stride_qh + k_start,
                      qv);
        float mult = q_scale;
        if (use_qk_l2norm) {
            const float sum_q2 = fmaf(qv[0], qv[0], fmaf(qv[1], qv[1], fmaf(qv[2], qv[2], qv[3] * qv[3])));
            mult *= rsqrtf(warpReduceSum(sum_q2) + kL2NormEps);
        }
        reinterpret_cast<float4*>(s_q[step])[lane] =
            make_float4(qv[0] * mult, qv[1] * mult, qv[2] * mult, qv[3] * mult);

        if (lane < (kVPerCta / 4)) {
            float vv[4];
            loadVec4Float(v + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(step) * stride_vt
                              + static_cast<int64_t>(hv) * stride_vh + v_cta_base + lane * 4,
                          vv);
            reinterpret_cast<float4*>(s_v[step])[lane] = make_float4(vv[0], vv[1], vv[2], vv[3]);
        }
    }
    if (warp_id == (kSplitWarps - 1) && lane < actual_T) {
        const float a_val = readScalarKind(
            a_ptr, static_cast<int64_t>(b) * stride_ab + static_cast<int64_t>(lane) * stride_at + hv, a_kind);
        const float b_val = readScalarKind(
            b_ptr, static_cast<int64_t>(b) * stride_bb + static_cast<int64_t>(lane) * stride_bt + hv, b_kind);
        const float dt_bias      = readScalarKind(dt_bias_ptr, hv, dt_bias_kind);
        const float neg_exp_alog = -expf(readScalarKind(a_log_ptr, hv, alog_kind));
        const float x            = a_val + dt_bias;
        const float softp        = (x <= kGatingThr) ? log1pf(expf(x)) : x;
        s_exp_g[lane]            = expf(neg_exp_alog * softp);
        const float beta_r       = 1.0f / (1.0f + expf(-b_val));
        s_beta[lane]             = roundBetaByKind(beta_r, b_kind);
    }

    __syncthreads();

    if (!s_valid_row) {
        pdl_trigger_launch_completion();
        return;
    }

    if constexpr (DEFER_COMMIT) {
        if (has_stash && warp_id < actual_T) {
            const int32_t step = warp_id;
            if (split_idx == 0 && hv == i_h * group_sz) {
                const float4 k4    = reinterpret_cast<const float4*>(s_k[step])[lane];
                const float  kv[4] = {k4.x, k4.y, k4.z, k4.w};
                storeVec4FromFloat(stash_k + static_cast<int64_t>(b) * stride_sk_b
                                       + static_cast<int64_t>(step) * stride_sk_t
                                       + static_cast<int64_t>(i_h) * stride_sk_h + k_start,
                                   kv);
            }
            if (lane < (kVPerCta / 4)) {
                const int32_t v_off = v_cta_base + lane * 4;
                copyVec4Same(v + static_cast<int64_t>(b) * stride_vb + static_cast<int64_t>(step) * stride_vt
                                 + static_cast<int64_t>(hv) * stride_vh + v_off,
                             stash_v + static_cast<int64_t>(b) * stride_sv_b + static_cast<int64_t>(step) * stride_sv_t
                                 + static_cast<int64_t>(hv) * stride_sv_hv + v_off);
            }
            if (split_idx == 0 && lane == 0) {
                stash_exp_g[static_cast<int64_t>(b) * stride_sg_b + static_cast<int64_t>(step) * stride_sg_t + hv] =
                    s_exp_g[step];
                stash_beta[static_cast<int64_t>(b) * stride_sb_b + static_cast<int64_t>(step) * stride_sb_t + hv] =
                    s_beta[step];
            }
        }
    }

    float h[kSplitRowsPerWarp][kColsPerLane];
    if (s_has_init) {
        const StateT* h0_warp = s_h0_hv + static_cast<int64_t>(v_warp_base) * kDim + k_start;
#pragma unroll
        for (int r = 0; r < kSplitRowsPerWarp; ++r) {
            loadVec4Float<StateT, true>(h0_warp + static_cast<int64_t>(r) * kDim, h[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < kSplitRowsPerWarp; ++r) {
#pragma unroll
            for (int c = 0; c < kColsPerLane; ++c) {
                h[r][c] = 0.0f;
            }
        }
    }

    auto run_step = [&](int32_t t) {
        const float   exp_g = s_exp_g[t];
        const float   beta  = s_beta[t];
        const float4  k4    = reinterpret_cast<const float4*>(s_k[t])[lane];
        const float4  q4    = reinterpret_cast<const float4*>(s_q[t])[lane];
        const int64_t row_t = static_cast<int64_t>(b) * actual_T + t;

        float partial_work[kSplitRowsPerWarp];
#pragma unroll
        for (int r = 0; r < kSplitRowsPerWarp; ++r) {
            h[r][0] *= exp_g;
            h[r][1] *= exp_g;
            h[r][2] *= exp_g;
            h[r][3] *= exp_g;
            partial_work[r] = fmaf(h[r][0], k4.x, fmaf(h[r][1], k4.y, fmaf(h[r][2], k4.z, h[r][3] * k4.w)));
        }
#pragma unroll
        for (int r = 0; r < kSplitRowsPerWarp; ++r) {
            partial_work[r] = warpReduceSum(partial_work[r]);
        }

#pragma unroll
        for (int r = 0; r < kSplitRowsPerWarp; ++r) {
            const float v_row = s_v[t][v_local_base + r];
            const float dv    = (v_row - partial_work[r]) * beta;
            h[r][0]           = fmaf(dv, k4.x, h[r][0]);
            h[r][1]           = fmaf(dv, k4.y, h[r][1]);
            h[r][2]           = fmaf(dv, k4.z, h[r][2]);
            h[r][3]           = fmaf(dv, k4.w, h[r][3]);
            partial_work[r]   = fmaf(h[r][0], q4.x, fmaf(h[r][1], q4.y, fmaf(h[r][2], q4.z, h[r][3] * q4.w)));
        }
#pragma unroll
        for (int r = 0; r < kSplitRowsPerWarp; ++r) {
            partial_work[r] = warpReduceSum(partial_work[r]);
            if (lane == 0) {
                o_tmp[row_t * stride_o_row + static_cast<int64_t>(hv) * kDim + v_warp_base + r] = partial_work[r];
            }
        }

        if constexpr (!DEFER_COMMIT) {
            StateT* ht_hv = s_write_ptrs[t];
            if (ht_hv != nullptr) {
                StateT* ht_warp = ht_hv + static_cast<int64_t>(v_warp_base) * kDim + k_start;
#pragma unroll
                for (int r = 0; r < kSplitRowsPerWarp; ++r) {
                    storeVec4FromFloat<StateT, true>(ht_warp + static_cast<int64_t>(r) * kDim, h[r]);
                }
            }
        }
    };

    if constexpr (CONST_T > 0) {
#pragma unroll
        for (int32_t t = 0; t < CONST_T; ++t) {
            run_step(t);
        }
    } else {
        for (int32_t t = 0; t < actual_T; ++t) {
            run_step(t);
        }
    }

    pdl_trigger_launch_completion();
}

// H20 SM90 low-concurrency occupancy kernel (Stage 2 of 2):
// Zero-SMEM warp-level gated RMSNorm + optional FP8 quant (UE8M0 or col-major TMA FP32 scales).
template<typename ValT, int QUANT_MODE, bool IS_SIGMOID, int32_t WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32)
    gdnSplitVNormGatedQuantKernel(const float* __restrict__ o_tmp,
                                  const ValT* __restrict__ z,
                                  const int32_t* __restrict__ block_map,
                                  const int32_t* __restrict__ sequence_lengths,
                                  const void* __restrict__ norm_weight_ptr,
                                  c10::Float8_e4m3fn* __restrict__ output_q,
                                  void* __restrict__ output_s,
                                  ValT* __restrict__ output_y,
                                  int32_t    B,
                                  int32_t    T,
                                  int32_t    HV,
                                  int64_t    seq_size_per_block,
                                  float      norm_eps,
                                  float      quant_eps,
                                  bool       shared_weight,
                                  ScalarKind weight_kind,
                                  int64_t    stride_o_row,
                                  int64_t    stride_zb,
                                  int64_t    block_map_stride,
                                  int64_t    stride_q_row,
                                  int64_t    stride_y_row,
                                  int64_t    aligned_M) {
    const int32_t warp_id     = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane        = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t task        = static_cast<int32_t>(blockIdx.x) * WARPS_PER_CTA + warp_id;
    const int32_t total_tasks = B * T * HV;

    pdl_grid_dependency_sync();

    if (task < total_tasks) {
        const int64_t row_t = static_cast<int64_t>(task / HV);
        const int32_t hv    = task - static_cast<int32_t>(row_t) * HV;
        const int32_t b     = static_cast<int32_t>(row_t) / T;

        const int64_t seq_len   = static_cast<int64_t>(sequence_lengths[b]);
        bool          valid_row = (seq_len > 0);
        if (valid_row) {
            const int64_t load_off =
                (seq_len >= 2) ? ((seq_len - 2) / seq_size_per_block) : ((seq_len - 1) / seq_size_per_block);
            valid_row = (block_map[static_cast<int64_t>(b) * block_map_stride + load_off] > 0);
        }

        if (!valid_row) {
            zeroOutputsRowWarp<ValT, QUANT_MODE>(
                output_q, output_s, output_y, stride_q_row, stride_y_row, aligned_M, row_t, hv, HV, quant_eps, lane);
        } else {
            const int32_t k_start = lane * kColsPerLane;
            const int64_t col_off = static_cast<int64_t>(hv) * kDim + k_start;
            float         ov[4], zv[4], wv[4];
            loadVec4Float<float, true>(o_tmp + row_t * stride_o_row + col_off, ov);
            loadVec4Float(z + row_t * stride_zb + col_off, zv);
            const int64_t w_off = (shared_weight ? 0 : static_cast<int64_t>(hv) * kDim) + k_start;
            loadVec4WeightKind(norm_weight_ptr, w_off, weight_kind, wv);

            const float4 o4 = make_float4(ov[0], ov[1], ov[2], ov[3]);
            const float4 z4 = make_float4(zv[0], zv[1], zv[2], zv[3]);
            const float4 w4 = make_float4(wv[0], wv[1], wv[2], wv[3]);
            normGatedEpilogueValsWarpVec4<ValT, QUANT_MODE, IS_SIGMOID>(o4,
                                                                        z4,
                                                                        w4,
                                                                        output_q,
                                                                        output_s,
                                                                        output_y,
                                                                        stride_q_row,
                                                                        stride_y_row,
                                                                        aligned_M,
                                                                        row_t,
                                                                        hv,
                                                                        HV,
                                                                        norm_eps,
                                                                        quant_eps,
                                                                        lane);
        }
    }

    pdl_trigger_launch_completion();
}

}  // namespace

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>, std::optional<at::Tensor>>
gdn_fused_recurrent_norm_quant_cuda(const at::Tensor&                q,
                                    const at::Tensor&                k,
                                    const at::Tensor&                v,
                                    const at::Tensor&                z,
                                    const at::Tensor&                a,
                                    const at::Tensor&                b,
                                    const at::Tensor&                a_log,
                                    const at::Tensor&                dt_bias,
                                    at::Tensor&                      ssm_states,
                                    const at::Tensor&                block_map,
                                    const at::Tensor&                sequence_lengths,
                                    const at::Tensor&                norm_weight,
                                    int64_t                          seq_size_per_block,
                                    double                           scale,
                                    double                           norm_eps,
                                    bool                             is_sigmoid,
                                    bool                             output_ue8m0,
                                    bool                             use_qk_l2norm,
                                    bool                             defer_state_commit,
                                    const std::optional<at::Tensor>& stash_k,
                                    const std::optional<at::Tensor>& stash_v,
                                    const std::optional<at::Tensor>& stash_exp_g,
                                    const std::optional<at::Tensor>& stash_beta,
                                    bool                             output_fp32_scale,
                                    bool                             sm90_split_occupancy) {
    CHECK_CUDA(q);
    CHECK_CUDA(k);
    CHECK_CUDA(v);
    CHECK_CUDA(z);
    CHECK_CUDA(a);
    CHECK_CUDA(b);
    CHECK_CUDA(a_log);
    CHECK_CUDA(dt_bias);
    CHECK_CUDA(ssm_states);
    CHECK_CUDA(block_map);
    CHECK_CUDA(sequence_lengths);
    CHECK_CUDA(norm_weight);

    const auto dev = q.device();
    TORCH_CHECK(k.device() == dev && v.device() == dev && z.device() == dev && a.device() == dev
                    && b.device() == dev && a_log.device() == dev && dt_bias.device() == dev
                    && ssm_states.device() == dev && block_map.device() == dev
                    && sequence_lengths.device() == dev && norm_weight.device() == dev,
                "gdn_fused_recurrent_norm_quant: all tensors must share the same CUDA device");

    TORCH_CHECK(!(output_ue8m0 && output_fp32_scale),
                "gdn_fused_recurrent_norm_quant: output_ue8m0 and output_fp32_scale are mutually exclusive");
    const int quant_mode = output_ue8m0 ? 1 : (output_fp32_scale ? 2 : 0);

    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                "gdn_fused_recurrent_norm_quant: q, k, v must be 4D [B, T, H/HV, K/V]");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "gdn_fused_recurrent_norm_quant: q, k, v must have matching dtype");
    TORCH_CHECK(q.scalar_type() == at::ScalarType::BFloat16 || q.scalar_type() == at::ScalarType::Half,
                "gdn_fused_recurrent_norm_quant: q, k, v must be BFloat16 or Float16");
    if (quant_mode != 0) {
        TORCH_CHECK(q.scalar_type() == at::ScalarType::BFloat16,
                    "gdn_fused_recurrent_norm_quant: FP8 quantized outputs require BFloat16 inputs");
    }

    const int64_t B64  = q.size(0);
    const int64_t T64  = q.size(1);
    const int64_t H64  = q.size(2);
    const int64_t K64  = q.size(3);
    const int64_t HV64 = v.size(2);
    const int64_t V64  = v.size(3);

    TORCH_CHECK(k.size(0) == B64 && k.size(1) == T64 && k.size(2) == H64 && k.size(3) == K64,
                "gdn_fused_recurrent_norm_quant: q and k shapes must match");
    TORCH_CHECK(v.size(0) == B64 && v.size(1) == T64,
                "gdn_fused_recurrent_norm_quant: v B/T dimensions must match q");
    TORCH_CHECK(K64 == kDim && V64 == kDim,
                "gdn_fused_recurrent_norm_quant: requires K == V == 128");
    TORCH_CHECK(H64 > 0 && HV64 >= H64 && HV64 % H64 == 0,
                "gdn_fused_recurrent_norm_quant: HV must be a positive multiple of H");
    TORCH_CHECK(HV64 <= 65535 && B64 <= 65535, "gdn_fused_recurrent_norm_quant: dimensions exceed CUDA grid bounds");
    TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1,
                "gdn_fused_recurrent_norm_quant: q, k, v inner stride must be 1");

    const int64_t M64   = B64 * T64;
    const int64_t out_K = HV64 * V64;
    TORCH_CHECK(z.dim() == 2 && z.size(0) == M64 && z.size(1) == out_K && z.stride(1) == 1
                    && z.scalar_type() == q.scalar_type(),
                "gdn_fused_recurrent_norm_quant: z must be 2D [B*T, HV*V] matching input dtype with stride(1)==1");

    auto parse_gate_strides = [&](const at::Tensor& t, const char* name) -> std::pair<int64_t, int64_t> {
        TORCH_CHECK(t.dim() == 2 || t.dim() == 3, "gdn_fused_recurrent_norm_quant: ", name, " must be 2D or 3D");
        TORCH_CHECK(t.size(-1) == HV64 && t.stride(-1) == 1,
                    "gdn_fused_recurrent_norm_quant: ", name, " must end with HV and unit inner stride");
        if (t.dim() == 2) {
            TORCH_CHECK(t.size(0) == M64, "gdn_fused_recurrent_norm_quant: 2D ", name, " rows must equal B*T");
            const int64_t st = t.stride(0);
            return {T64 * st, st};
        }
        TORCH_CHECK(t.size(0) == B64 && t.size(1) == T64,
                    "gdn_fused_recurrent_norm_quant: 3D ", name, " shape must be [B, T, HV]");
        return {t.stride(0), t.stride(1)};
    };
    int64_t stride_ab = 0, stride_at = 0;
    int64_t stride_bb = 0, stride_bt = 0;
    std::tie(stride_ab, stride_at) = parse_gate_strides(a, "a");
    std::tie(stride_bb, stride_bt) = parse_gate_strides(b, "b");

    TORCH_CHECK(a_log.dim() == 1 && a_log.size(0) == HV64 && a_log.stride(0) == 1,
                "gdn_fused_recurrent_norm_quant: a_log must be contiguous [HV]");
    TORCH_CHECK(dt_bias.dim() == 1 && dt_bias.size(0) == HV64 && dt_bias.stride(0) == 1,
                "gdn_fused_recurrent_norm_quant: dt_bias must be contiguous [HV]");
    TORCH_CHECK(ssm_states.dim() == 4 && ssm_states.size(1) == HV64 && ssm_states.size(2) == V64
                    && ssm_states.size(3) == K64 && ssm_states.stride(3) == 1 && ssm_states.stride(2) == K64
                    && ssm_states.stride(1) == V64 * K64,
                "gdn_fused_recurrent_norm_quant: ssm_states must have V-first layout [N, HV, V, K]");
    TORCH_CHECK(block_map.dim() == 2 && block_map.scalar_type() == at::ScalarType::Int && block_map.size(0) >= B64
                    && block_map.size(1) >= 1 && block_map.stride(1) == 1,
                "gdn_fused_recurrent_norm_quant: block_map must be 2D int32 [>=B, >=1] with stride(1)==1");
    TORCH_CHECK(sequence_lengths.dim() == 1 && sequence_lengths.scalar_type() == at::ScalarType::Int
                    && sequence_lengths.size(0) >= B64 && sequence_lengths.stride(0) == 1,
                "gdn_fused_recurrent_norm_quant: sequence_lengths must be contiguous int32 [>=B]");
    TORCH_CHECK(norm_weight.dim() == 1 && norm_weight.stride(0) == 1
                    && (norm_weight.size(0) == V64 || norm_weight.size(0) == out_K),
                "gdn_fused_recurrent_norm_quant: norm_weight must be contiguous 1D [V] or [HV*V]");
    TORCH_CHECK(seq_size_per_block > 0, "gdn_fused_recurrent_norm_quant: seq_size_per_block must be positive");

    const ScalarKind a_kind       = getScalarKind(a.scalar_type(), "a");
    const ScalarKind b_kind       = getScalarKind(b.scalar_type(), "b");
    const ScalarKind alog_kind    = getScalarKind(a_log.scalar_type(), "a_log");
    const ScalarKind dt_bias_kind = getScalarKind(dt_bias.scalar_type(), "dt_bias");
    const ScalarKind weight_kind  = getScalarKind(norm_weight.scalar_type(), "norm_weight");

    const bool has_stash      = stash_k.has_value() || stash_v.has_value() || stash_exp_g.has_value() || stash_beta.has_value();
    int64_t    stride_sk_b    = 0, stride_sk_t = 0, stride_sk_h = 0;
    int64_t    stride_sv_b    = 0, stride_sv_t = 0, stride_sv_hv = 0;
    int64_t    stride_sg_b    = 0, stride_sg_t = 0;
    int64_t    stride_sb_b    = 0, stride_sb_t = 0;
    float*     stash_k_ptr    = nullptr;
    void*      stash_v_raw    = nullptr;
    float*     stash_g_ptr    = nullptr;
    float*     stash_beta_ptr = nullptr;
    if (has_stash) {
        TORCH_CHECK(stash_k.has_value() && stash_v.has_value() && stash_exp_g.has_value() && stash_beta.has_value(),
                    "gdn_fused_recurrent_norm_quant: all four stash tensors must be provided together");
        TORCH_CHECK(defer_state_commit,
                    "gdn_fused_recurrent_norm_quant: stash tensors require defer_state_commit=True");
        for (const at::Tensor* st : {&(*stash_k), &(*stash_v), &(*stash_exp_g), &(*stash_beta)}) {
            CHECK_CUDA((*st));
            TORCH_CHECK(st->device() == dev, "gdn_fused_recurrent_norm_quant: stash tensor device mismatch");
        }
        TORCH_CHECK(stash_k->dim() == 4 && stash_k->scalar_type() == at::ScalarType::Float && stash_k->size(0) >= B64
                        && stash_k->size(1) >= T64 && stash_k->size(2) == H64 && stash_k->size(3) == K64
                        && stash_k->stride(3) == 1,
                    "gdn_fused_recurrent_norm_quant: invalid stash_k shape/dtype");
        TORCH_CHECK(stash_v->dim() == 4 && stash_v->scalar_type() == v.scalar_type() && stash_v->size(0) >= B64
                        && stash_v->size(1) >= T64 && stash_v->size(2) == HV64 && stash_v->size(3) == V64
                        && stash_v->stride(3) == 1,
                    "gdn_fused_recurrent_norm_quant: invalid stash_v shape/dtype");
        TORCH_CHECK(stash_exp_g->dim() == 3 && stash_exp_g->scalar_type() == at::ScalarType::Float
                        && stash_exp_g->size(0) >= B64 && stash_exp_g->size(1) >= T64 && stash_exp_g->size(2) == HV64
                        && stash_exp_g->stride(2) == 1,
                    "gdn_fused_recurrent_norm_quant: invalid stash_exp_g shape/dtype");
        TORCH_CHECK(stash_beta->dim() == 3 && stash_beta->scalar_type() == at::ScalarType::Float
                        && stash_beta->size(0) >= B64 && stash_beta->size(1) >= T64 && stash_beta->size(2) == HV64
                        && stash_beta->stride(2) == 1,
                    "gdn_fused_recurrent_norm_quant: invalid stash_beta shape/dtype");
        stride_sk_b    = stash_k->stride(0);
        stride_sk_t    = stash_k->stride(1);
        stride_sk_h    = stash_k->stride(2);
        stride_sv_b    = stash_v->stride(0);
        stride_sv_t    = stash_v->stride(1);
        stride_sv_hv   = stash_v->stride(2);
        stride_sg_b    = stash_exp_g->stride(0);
        stride_sg_t    = stash_exp_g->stride(1);
        stride_sb_b    = stash_beta->stride(0);
        stride_sb_t    = stash_beta->stride(1);
        stash_k_ptr    = stash_k->data_ptr<float>();
        stash_v_raw    = stash_v->data_ptr();
        stash_g_ptr    = stash_exp_g->data_ptr<float>();
        stash_beta_ptr = stash_beta->data_ptr<float>();
    }

    const c10::cuda::CUDAGuard device_guard(dev);
    const int32_t              scale_cols = static_cast<int32_t>((HV64 + 3) / 4);
    const int64_t              aligned_M  = (M64 + 3) / 4 * 4;

    std::optional<at::Tensor> y_fp8_opt  = std::nullopt;
    std::optional<at::Tensor> scales_opt = std::nullopt;
    std::optional<at::Tensor> y_out_opt  = std::nullopt;
    c10::Float8_e4m3fn*       out_q_ptr  = nullptr;
    void*                     out_s_ptr  = nullptr;
    void*                     out_y_raw  = nullptr;
    int64_t                   stride_q_r = 0;
    int64_t                   stride_y_r = 0;

    if (quant_mode != 0) {
        at::Tensor y_fp8       = at::empty({M64, out_K}, q.options().dtype(at::ScalarType::Float8_e4m3fn));
        const auto scale_dim   = (quant_mode == 1) ? static_cast<int64_t>(scale_cols) : HV64;
        const auto scale_dtype = (quant_mode == 1) ? at::ScalarType::Int : at::ScalarType::Float;
        at::Tensor scales_s    = at::empty({scale_dim, aligned_M}, q.options().dtype(scale_dtype));
        at::Tensor scales      = scales_s.as_strided({M64, scale_dim}, {1, M64 > 0 ? aligned_M : 1});
        out_q_ptr              = static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr());
        out_s_ptr              = scales_s.data_ptr();
        stride_q_r             = y_fp8.stride(0);
        y_fp8_opt              = std::move(y_fp8);
        scales_opt             = std::move(scales);
    } else {
        at::Tensor y_out = at::empty({M64, out_K}, q.options());
        out_y_raw        = y_out.data_ptr();
        stride_y_r       = y_out.stride(0);
        y_out_opt        = std::move(y_out);
    }

    if (B64 > 0 && T64 > 0) {
        cudaStream_t  stream        = at::cuda::getCurrentCUDAStream();
        const float   q_scale       = (scale > 0.0) ? static_cast<float>(scale) : (1.0f / std::sqrt(static_cast<float>(kDim)));
        const bool    shared_weight = (norm_weight.size(0) == V64);
        const dim3    grid(static_cast<unsigned int>(HV64), static_cast<unsigned int>(B64));
        const int32_t B32  = static_cast<int32_t>(B64);
        const int32_t T32  = static_cast<int32_t>(T64);
        const int32_t H32  = static_cast<int32_t>(H64);
        const int32_t HV32 = static_cast<int32_t>(HV64);

        const int64_t q_sb = q.stride(0), q_st = q.stride(1), q_sh = q.stride(2);
        const int64_t k_sb = k.stride(0), k_st = k.stride(1), k_sh = k.stride(2);
        const int64_t v_sb = v.stride(0), v_st = v.stride(1), v_sh = v.stride(2);
        const int64_t z_sb = z.stride(0);
        const int64_t ssm_sb = ssm_states.stride(0), bm_sb = block_map.stride(0);

        auto launch_typed = [&](auto state_tag, auto val_tag, auto quant_tag, auto sig_tag, auto defer_tag) {
            using StateT             = decltype(state_tag);
            using ValT               = decltype(val_tag);
            constexpr int  QMODE     = decltype(quant_tag)::value;
            constexpr bool SIG       = decltype(sig_tag)::value;
            constexpr bool DEFER     = decltype(defer_tag)::value;

            if (sm90_split_occupancy && T32 > 1 && B32 * HV32 < 40 && T32 <= kMaxPrefetchT) {
                at::Tensor    o_tmp        = at::empty({M64, out_K}, q.options().dtype(at::ScalarType::Float));
                const int64_t stride_o_row = o_tmp.stride(0);
                float*        o_tmp_ptr    = o_tmp.data_ptr<float>();

                auto launch_split_stage1 = [&](auto split_tag, auto ct_tag) {
                    constexpr int32_t SPLIT_V = decltype(split_tag)::value;
                    constexpr int32_t CT      = decltype(ct_tag)::value;
                    const dim3 split_grid(static_cast<unsigned int>(HV32), static_cast<unsigned int>(B32 * SPLIT_V));
                    LAUNCH_KERNEL_WITH_PDL((gdnSplitVRecurrentKernel<StateT, ValT, SPLIT_V, DEFER, CT>),
                                           split_grid,
                                           256,
                                           0,
                                           stream,
                                           reinterpret_cast<const ValT*>(q.data_ptr()),
                                           reinterpret_cast<const ValT*>(k.data_ptr()),
                                           reinterpret_cast<const ValT*>(v.data_ptr()),
                                           a.data_ptr(),
                                           b.data_ptr(),
                                           a_log.data_ptr(),
                                           dt_bias.data_ptr(),
                                           reinterpret_cast<StateT*>(ssm_states.data_ptr()),
                                           block_map.data_ptr<int32_t>(),
                                           sequence_lengths.data_ptr<int32_t>(),
                                           o_tmp_ptr,
                                           stash_k_ptr,
                                           reinterpret_cast<ValT*>(stash_v_raw),
                                           stash_g_ptr,
                                           stash_beta_ptr,
                                           B32,
                                           T32,
                                           H32,
                                           HV32,
                                           seq_size_per_block,
                                           q_scale,
                                           use_qk_l2norm,
                                           has_stash,
                                           a_kind,
                                           b_kind,
                                           alog_kind,
                                           dt_bias_kind,
                                           q_sb,
                                           q_st,
                                           q_sh,
                                           k_sb,
                                           k_st,
                                           k_sh,
                                           v_sb,
                                           v_st,
                                           v_sh,
                                           stride_ab,
                                           stride_at,
                                           stride_bb,
                                           stride_bt,
                                           ssm_sb,
                                           bm_sb,
                                           stride_o_row,
                                           stride_sk_b,
                                           stride_sk_t,
                                           stride_sk_h,
                                           stride_sv_b,
                                           stride_sv_t,
                                           stride_sv_hv,
                                           stride_sg_b,
                                           stride_sg_t,
                                           stride_sb_b,
                                           stride_sb_t);
                };

                auto dispatch_ct = [&](auto split_tag) {
                    if (T32 == 1) {
                        launch_split_stage1(split_tag, std::integral_constant<int32_t, 1>{});
                    } else if (T32 == 4) {
                        launch_split_stage1(split_tag, std::integral_constant<int32_t, 4>{});
                    } else {
                        launch_split_stage1(split_tag, std::integral_constant<int32_t, 0>{});
                    }
                };

                if (B32 * HV32 <= 19) {
                    dispatch_ct(std::integral_constant<int32_t, 4>{});
                } else {
                    dispatch_ct(std::integral_constant<int32_t, 2>{});
                }

                const int32_t total_tasks         = B32 * T32 * HV32;
                auto          launch_split_stage2 = [&](auto warps_tag) {
                    constexpr int32_t  WARPS_PER_CTA = decltype(warps_tag)::value;
                    const unsigned int blocks =
                        static_cast<unsigned int>((total_tasks + WARPS_PER_CTA - 1) / WARPS_PER_CTA);
                    LAUNCH_KERNEL_WITH_PDL((gdnSplitVNormGatedQuantKernel<ValT, QMODE, SIG, WARPS_PER_CTA>),
                                           dim3(blocks),
                                           WARPS_PER_CTA * 32,
                                           0,
                                           stream,
                                           o_tmp_ptr,
                                           reinterpret_cast<const ValT*>(z.data_ptr()),
                                           block_map.data_ptr<int32_t>(),
                                           sequence_lengths.data_ptr<int32_t>(),
                                           norm_weight.data_ptr(),
                                           out_q_ptr,
                                           out_s_ptr,
                                           reinterpret_cast<ValT*>(out_y_raw),
                                           B32,
                                           T32,
                                           HV32,
                                           seq_size_per_block,
                                           static_cast<float>(norm_eps),
                                           kQuantEps,
                                           shared_weight,
                                           weight_kind,
                                           stride_o_row,
                                           z_sb,
                                           bm_sb,
                                           stride_q_r,
                                           stride_y_r,
                                           aligned_M);
                };
                if (total_tasks <= 78) {
                    launch_split_stage2(std::integral_constant<int32_t, 1>{});
                } else {
                    launch_split_stage2(std::integral_constant<int32_t, 4>{});
                }
            } else if (T32 == 1) {
                LAUNCH_KERNEL_WITH_PDL((gdnFusedRecurrentNormQuantSingleKernel<StateT, ValT, QMODE, SIG, DEFER>),
                                       grid,
                                       kCtaThreads,
                                       0,
                                       stream,
                                       reinterpret_cast<const ValT*>(q.data_ptr()),
                                       reinterpret_cast<const ValT*>(k.data_ptr()),
                                       reinterpret_cast<const ValT*>(v.data_ptr()),
                                       reinterpret_cast<const ValT*>(z.data_ptr()),
                                       a.data_ptr(),
                                       b.data_ptr(),
                                       a_log.data_ptr(),
                                       dt_bias.data_ptr(),
                                       reinterpret_cast<StateT*>(ssm_states.data_ptr()),
                                       block_map.data_ptr<int32_t>(),
                                       sequence_lengths.data_ptr<int32_t>(),
                                       norm_weight.data_ptr(),
                                       out_q_ptr,
                                       out_s_ptr,
                                       reinterpret_cast<ValT*>(out_y_raw),
                                       stash_k_ptr,
                                       reinterpret_cast<ValT*>(stash_v_raw),
                                       stash_g_ptr,
                                       stash_beta_ptr,
                                       B32,
                                       H32,
                                       HV32,
                                       seq_size_per_block,
                                       q_scale,
                                       static_cast<float>(norm_eps),
                                       kQuantEps,
                                       use_qk_l2norm,
                                       shared_weight,
                                       has_stash,
                                       a_kind,
                                       b_kind,
                                       alog_kind,
                                       dt_bias_kind,
                                       weight_kind,
                                       q_sb,
                                       q_sh,
                                       k_sb,
                                       k_sh,
                                       v_sb,
                                       v_sh,
                                       z_sb,
                                       stride_ab,
                                       stride_bb,
                                       ssm_sb,
                                       bm_sb,
                                       stride_q_r,
                                       stride_y_r,
                                       aligned_M,
                                       stride_sk_b,
                                       stride_sk_h,
                                       stride_sv_b,
                                       stride_sv_hv,
                                       stride_sg_b,
                                       stride_sb_b);
            } else if (T32 <= kMaxPrefetchT) {
                auto launch_prefetch = [&](auto ct_tag) {
                    constexpr int32_t CT = decltype(ct_tag)::value;
                    LAUNCH_KERNEL_WITH_PDL(
                        (gdnFusedRecurrentNormQuantPrefetchKernel<StateT, ValT, QMODE, SIG, DEFER, CT>),
                        grid,
                        kCtaThreads,
                        0,
                        stream,
                        reinterpret_cast<const ValT*>(q.data_ptr()),
                        reinterpret_cast<const ValT*>(k.data_ptr()),
                        reinterpret_cast<const ValT*>(v.data_ptr()),
                        reinterpret_cast<const ValT*>(z.data_ptr()),
                        a.data_ptr(),
                        b.data_ptr(),
                        a_log.data_ptr(),
                        dt_bias.data_ptr(),
                        reinterpret_cast<StateT*>(ssm_states.data_ptr()),
                        block_map.data_ptr<int32_t>(),
                        sequence_lengths.data_ptr<int32_t>(),
                        norm_weight.data_ptr(),
                        out_q_ptr,
                        out_s_ptr,
                        reinterpret_cast<ValT*>(out_y_raw),
                        stash_k_ptr,
                        reinterpret_cast<ValT*>(stash_v_raw),
                        stash_g_ptr,
                        stash_beta_ptr,
                        B32,
                        T32,
                        H32,
                        HV32,
                        seq_size_per_block,
                        q_scale,
                        static_cast<float>(norm_eps),
                        kQuantEps,
                        use_qk_l2norm,
                        shared_weight,
                        has_stash,
                        a_kind,
                        b_kind,
                        alog_kind,
                        dt_bias_kind,
                        weight_kind,
                        q_sb,
                        q_st,
                        q_sh,
                        k_sb,
                        k_st,
                        k_sh,
                        v_sb,
                        v_st,
                        v_sh,
                        z_sb,
                        stride_ab,
                        stride_at,
                        stride_bb,
                        stride_bt,
                        ssm_sb,
                        bm_sb,
                        stride_q_r,
                        stride_y_r,
                        aligned_M,
                        stride_sk_b,
                        stride_sk_t,
                        stride_sk_h,
                        stride_sv_b,
                        stride_sv_t,
                        stride_sv_hv,
                        stride_sg_b,
                        stride_sg_t,
                        stride_sb_b,
                        stride_sb_t);
                };
                if (sm90_split_occupancy && T32 == 4) {
                    launch_prefetch(std::integral_constant<int32_t, 4>{});
                } else {
                    launch_prefetch(std::integral_constant<int32_t, 0>{});
                }
            } else {
                LAUNCH_KERNEL_WITH_PDL((gdnFusedRecurrentNormQuantLoopKernel<StateT, ValT, QMODE, SIG, DEFER>),
                                       grid,
                                       kCtaThreads,
                                       0,
                                       stream,
                                       reinterpret_cast<const ValT*>(q.data_ptr()),
                                       reinterpret_cast<const ValT*>(k.data_ptr()),
                                       reinterpret_cast<const ValT*>(v.data_ptr()),
                                       reinterpret_cast<const ValT*>(z.data_ptr()),
                                       a.data_ptr(),
                                       b.data_ptr(),
                                       a_log.data_ptr(),
                                       dt_bias.data_ptr(),
                                       reinterpret_cast<StateT*>(ssm_states.data_ptr()),
                                       block_map.data_ptr<int32_t>(),
                                       sequence_lengths.data_ptr<int32_t>(),
                                       norm_weight.data_ptr(),
                                       out_q_ptr,
                                       out_s_ptr,
                                       reinterpret_cast<ValT*>(out_y_raw),
                                       stash_k_ptr,
                                       reinterpret_cast<ValT*>(stash_v_raw),
                                       stash_g_ptr,
                                       stash_beta_ptr,
                                       B32,
                                       T32,
                                       H32,
                                       HV32,
                                       seq_size_per_block,
                                       q_scale,
                                       static_cast<float>(norm_eps),
                                       kQuantEps,
                                       use_qk_l2norm,
                                       shared_weight,
                                       has_stash,
                                       a_kind,
                                       b_kind,
                                       alog_kind,
                                       dt_bias_kind,
                                       weight_kind,
                                       q_sb,
                                       q_st,
                                       q_sh,
                                       k_sb,
                                       k_st,
                                       k_sh,
                                       v_sb,
                                       v_st,
                                       v_sh,
                                       z_sb,
                                       stride_ab,
                                       stride_at,
                                       stride_bb,
                                       stride_bt,
                                       ssm_sb,
                                       bm_sb,
                                       stride_q_r,
                                       stride_y_r,
                                       aligned_M,
                                       stride_sk_b,
                                       stride_sk_t,
                                       stride_sk_h,
                                       stride_sv_b,
                                       stride_sv_t,
                                       stride_sv_hv,
                                       stride_sg_b,
                                       stride_sg_t,
                                       stride_sb_b,
                                       stride_sb_t);
            }
        };

        auto dispatch_defer = [&](auto state_tag, auto val_tag, auto quant_tag, auto sig_tag) {
            if (defer_state_commit) {
                launch_typed(state_tag, val_tag, quant_tag, sig_tag, std::true_type{});
            } else {
                launch_typed(state_tag, val_tag, quant_tag, sig_tag, std::false_type{});
            }
        };

        auto dispatch_sig = [&](auto state_tag, auto val_tag, auto quant_tag) {
            if (is_sigmoid) {
                dispatch_defer(state_tag, val_tag, quant_tag, std::true_type{});
            } else {
                dispatch_defer(state_tag, val_tag, quant_tag, std::false_type{});
            }
        };

        auto dispatch_state = [&](auto val_tag, auto quant_tag) {
            const at::ScalarType st = ssm_states.scalar_type();
            if (st == at::ScalarType::BFloat16) {
                dispatch_sig(__nv_bfloat16{}, val_tag, quant_tag);
            } else if (st == at::ScalarType::Half) {
                dispatch_sig(__half{}, val_tag, quant_tag);
            } else if (st == at::ScalarType::Float) {
                dispatch_sig(float{}, val_tag, quant_tag);
            } else {
                TORCH_CHECK(false, "gdn_fused_recurrent_norm_quant: unsupported ssm_states dtype");
            }
        };

        if (q.scalar_type() == at::ScalarType::BFloat16) {
            if (quant_mode == 1) {
                dispatch_state(__nv_bfloat16{}, std::integral_constant<int, 1>{});
            } else if (quant_mode == 2) {
                dispatch_state(__nv_bfloat16{}, std::integral_constant<int, 2>{});
            } else {
                dispatch_state(__nv_bfloat16{}, std::integral_constant<int, 0>{});
            }
        } else {
            dispatch_state(__half{}, std::integral_constant<int, 0>{});
        }

        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {std::move(y_fp8_opt), std::move(scales_opt), std::move(y_out_opt)};
}

}  // namespace rtp_llm
