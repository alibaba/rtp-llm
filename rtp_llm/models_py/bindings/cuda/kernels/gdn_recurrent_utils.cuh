#pragma once

#include <ATen/core/TensorBody.h>
#include <c10/core/ScalarType.h>
#include <c10/util/Exception.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace rtp_llm {

constexpr int32_t kGdnWarpSize     = 32;
constexpr int32_t kGdnNumWarps     = 16;
constexpr int32_t kGdnCtaThreads   = kGdnWarpSize * kGdnNumWarps;  // 512
constexpr int32_t kGdnDim          = 128;
constexpr int32_t kGdnRowsPerWarp  = kGdnDim / kGdnNumWarps;  // 8
constexpr int32_t kGdnColsPerLane  = kGdnDim / kGdnWarpSize;  // 4
constexpr int32_t kGdnMaxPrefetchT = 9;
constexpr float   kGdnGatingThr    = 20.0f;
constexpr float   kGdnL2NormEps    = 1e-6f;
constexpr float   kGdnQuantEps     = 1e-4f;

enum class ScalarKind : uint8_t {
    kFloat    = 0,
    kBFloat16 = 1,
    kFloat16  = 2,
};

inline ScalarKind getScalarKind(at::ScalarType st, const char* op_name, const char* name) {
    if (st == at::ScalarType::Float) {
        return ScalarKind::kFloat;
    }
    if (st == at::ScalarType::BFloat16) {
        return ScalarKind::kBFloat16;
    }
    if (st == at::ScalarType::Half) {
        return ScalarKind::kFloat16;
    }
    TORCH_CHECK(false, op_name, ": unsupported dtype for ", name);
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

template<typename T> __device__ __forceinline__ float toFloat(T v);
template<> __device__ __forceinline__ float toFloat<float>(float v) { return v; }
template<> __device__ __forceinline__ float toFloat<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template<> __device__ __forceinline__ float toFloat<__half>(__half v) { return __half2float(v); }

template<typename T> __device__ __forceinline__ T fromFloat(float v);
template<> __device__ __forceinline__ float fromFloat<float>(float v) { return v; }
template<> __device__ __forceinline__ __nv_bfloat16 fromFloat<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template<> __device__ __forceinline__ __half fromFloat<__half>(float v) { return __float2half_rn(v); }

__device__ __forceinline__ float readScalarKind(const void* ptr, int64_t idx, ScalarKind kind) {
    if (kind == ScalarKind::kBFloat16) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    if (kind == ScalarKind::kFloat16)  return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    return reinterpret_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ float roundBetaByKind(float beta, ScalarKind kind) {
    if (kind == ScalarKind::kBFloat16) return __bfloat162float(__float2bfloat16_rn(beta));
    if (kind == ScalarKind::kFloat16)  return __half2float(__float2half_rn(beta));
    return beta;
}

__device__ __forceinline__ float warpReduceSum(float val) {
#pragma unroll
    for (int m = kGdnWarpSize >> 1; m > 0; m >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, m);
    return val;
}
__device__ __forceinline__ float subwarpReduceSum16(float val) {
#pragma unroll
    for (int m = 8; m > 0; m >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, m, 16);
    return val;
}
__device__ __forceinline__ float warpReduceMax(float val) {
#pragma unroll
    for (int m = kGdnWarpSize >> 1; m > 0; m >>= 1) val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, m));
    return val;
}
__device__ __forceinline__ float fast_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float fast_silu(float x) { return x * fast_sigmoid(x); }

template<typename T, bool STREAMING = false>
__device__ __forceinline__ void loadVec4Float(const T* ptr, float (&dst)[4]) {
    if constexpr (std::is_same_v<T, float>) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
            const float4 v4 = STREAMING ? __ldcs(reinterpret_cast<const float4*>(ptr)) : *reinterpret_cast<const float4*>(ptr);
            dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
            return;
        }
    } else if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
            const uint2 v2 = STREAMING ? __ldcs(reinterpret_cast<const uint2*>(ptr)) : *reinterpret_cast<const uint2*>(ptr);
            using V2 = std::conditional_t<std::is_same_v<T, __nv_bfloat16>, __nv_bfloat162, __half2>;
            V2 lo, hi;
            std::memcpy(&lo, &v2.x, 4); std::memcpy(&hi, &v2.y, 4);
            float2 f0, f1;
            if constexpr (std::is_same_v<T, __nv_bfloat16>) { f0 = __bfloat1622float2(lo); f1 = __bfloat1622float2(hi); }
            else { f0 = __half22float2(lo); f1 = __half22float2(hi); }
            dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
            return;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = toFloat(ptr[i]);
}

template<typename T, bool STREAMING = false>
__device__ __forceinline__ void storeVec4FromFloat(T* ptr, const float (&src)[4]) {
    if constexpr (std::is_same_v<T, float>) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
            const float4 v4 = make_float4(src[0], src[1], src[2], src[3]);
            if constexpr (STREAMING) __stcs(reinterpret_cast<float4*>(ptr), v4);
            else *reinterpret_cast<float4*>(ptr) = v4;
            return;
        }
    } else if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
            uint2 v2;
            if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                const __nv_bfloat162 lo = __floats2bfloat162_rn(src[0], src[1]), hi = __floats2bfloat162_rn(src[2], src[3]);
                std::memcpy(&v2.x, &lo, 4); std::memcpy(&v2.y, &hi, 4);
            } else {
                const __half2 lo = __floats2half2_rn(src[0], src[1]), hi = __floats2half2_rn(src[2], src[3]);
                std::memcpy(&v2.x, &lo, 4); std::memcpy(&v2.y, &hi, 4);
            }
            if constexpr (STREAMING) __stcs(reinterpret_cast<uint2*>(ptr), v2);
            else *reinterpret_cast<uint2*>(ptr) = v2;
            return;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) ptr[i] = fromFloat<T>(src[i]);
}

template<typename T, bool STREAMING = false>
__device__ __forceinline__ void loadVec8Float(const T* ptr, float (&dst)[8]) {
    if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
            const uint4 v4 = STREAMING ? __ldcs(reinterpret_cast<const uint4*>(ptr)) : *reinterpret_cast<const uint4*>(ptr);
            using V2 = std::conditional_t<std::is_same_v<T, __nv_bfloat16>, __nv_bfloat162, __half2>;
            const V2* p2 = reinterpret_cast<const V2*>(&v4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f;
                if constexpr (std::is_same_v<T, __nv_bfloat16>) f = __bfloat1622float2(p2[i]);
                else f = __half22float2(p2[i]);
                dst[i * 2] = f.x; dst[i * 2 + 1] = f.y;
            }
            return;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = toFloat(ptr[i]);
}

__device__ __forceinline__ void loadVec4WeightKind(const void* ptr, int64_t idx, ScalarKind kind, float (&dst)[4]) {
    if (kind == ScalarKind::kBFloat16) loadVec4Float(reinterpret_cast<const __nv_bfloat16*>(ptr) + idx, dst);
    else if (kind == ScalarKind::kFloat16) loadVec4Float(reinterpret_cast<const __half*>(ptr) + idx, dst);
    else loadVec4Float(reinterpret_cast<const float*>(ptr) + idx, dst);
}

template<typename T>
__device__ __forceinline__ void loadSwizzled8Float(const T* ptr_a, const T* ptr_b, float (&dst)[8]) {
    float lo[4], hi[4];
    loadVec4Float<T, true>(ptr_a, lo); loadVec4Float<T, true>(ptr_b, hi);
#pragma unroll
    for (int i = 0; i < 4; ++i) { dst[i] = lo[i]; dst[i + 4] = hi[i]; }
}

template<typename T>
__device__ __forceinline__ void storeSwizzled8FromFloat(T* ptr_a, T* ptr_b, const float (&src)[8]) {
    const float lo[4] = {src[0], src[1], src[2], src[3]}, hi[4] = {src[4], src[5], src[6], src[7]};
    storeVec4FromFloat<T, true>(ptr_a, lo); storeVec4FromFloat<T, true>(ptr_b, hi);
}

__device__ __forceinline__ uint32_t computeUe8m0ZeroExp(float quant_eps) {
    const uint32_t sb = __float_as_uint(fmaxf(quant_eps * (1.0f / 448.0f), 1e-10f));
    const uint32_t e = ((sb >> 23) & 0xFFu) + ((sb & 0x7FFFFFu) != 0u);
    return e < 254u ? e : 254u;
}

__device__ __forceinline__ void writeUe8m0ScaleByte(
    uint32_t* __restrict__ output_s, int64_t aligned_M, int64_t row_t, int32_t hv, int32_t HV, uint32_t exp_biased) {
    uint8_t* dst_s = reinterpret_cast<uint8_t*>(output_s + static_cast<int64_t>(hv >> 2) * aligned_M + row_t);
    dst_s[hv & 3] = static_cast<uint8_t>(exp_biased);
    if (hv == HV - 1 && (HV & 3) != 0) {
        for (int32_t pad = (HV & 3); pad < 4; ++pad) dst_s[pad] = 0;
    }
}

template<typename ValT, int QUANT_MODE, int32_t SIGMOID_MODE = -1>
__device__ __forceinline__ void normGatedEpilogueValsWarpVec4(
    float4 o4, float4 z4, float4 w4, c10::Float8_e4m3fn* __restrict__ output_q,
    uint32_t* __restrict__ output_s, ValT* __restrict__ output_y, int64_t stride_q_row,
    int64_t stride_y_row, int64_t aligned_M, int64_t row_t, int32_t hv, int32_t HV,
    float norm_eps, float quant_eps, int32_t lane, bool is_sigmoid) {
    const float rstd = rsqrtf(fmaf(warpReduceSum(fmaf(o4.x, o4.x, fmaf(o4.y, o4.y, fmaf(o4.z, o4.z, o4.w * o4.w)))),
                                   1.0f / static_cast<float>(kGdnDim), norm_eps));
    const bool use_sig = (SIGMOID_MODE == 1) || (SIGMOID_MODE != 0 && is_sigmoid);
    auto gate_fn = [&](float v) { const float s = fast_sigmoid(v); return use_sig ? s : (v * s); };
    const float y0 = (o4.x * rstd * w4.x) * gate_fn(z4.x), y1 = (o4.y * rstd * w4.y) * gate_fn(z4.y);
    const float y2 = (o4.z * rstd * w4.z) * gate_fn(z4.z), y3 = (o4.w * rstd * w4.w) * gate_fn(z4.w);
    const int64_t col_off = static_cast<int64_t>(hv) * kGdnDim + lane * kGdnColsPerLane;

    if constexpr (QUANT_MODE != 0) {
        const float2 yf0 = __bfloat1622float2(__float22bfloat162_rn(make_float2(y0, y1)));
        const float2 yf1 = __bfloat1622float2(__float22bfloat162_rn(make_float2(y2, y3)));
        const float absmax = warpReduceMax(fmaxf(quant_eps, fmaxf(fmaxf(fabsf(yf0.x), fabsf(yf0.y)), fmaxf(fabsf(yf1.x), fabsf(yf1.y)))));
        float inv_scale;
        if constexpr (QUANT_MODE == 1) {
            const uint32_t sb = __float_as_uint(fmaxf(absmax * (1.0f / 448.0f), 1e-10f));
            uint32_t eb = ((sb >> 23) & 0xFFu) + ((sb & 0x7FFFFFu) != 0u);
            if (eb >= 254u) eb = 254u;
            inv_scale = 1.0f / __uint_as_float(eb << 23);
            if (lane == 0) writeUe8m0ScaleByte(output_s, aligned_M, row_t, hv, HV, eb);
        } else {
            const float s_inv = fmaxf(absmax, quant_eps) / 448.0f;
            inv_scale = 1.0f / s_inv;
            if (lane == 0) reinterpret_cast<float*>(output_s)[static_cast<int64_t>(hv) * aligned_M + row_t] = s_inv;
        }
        const __nv_fp8x2_e4m3 q01(make_float2(fminf(fmaxf(yf0.x * inv_scale, -448.0f), 448.0f),
                                              fminf(fmaxf(yf0.y * inv_scale, -448.0f), 448.0f)));
        const __nv_fp8x2_e4m3 q23(make_float2(fminf(fmaxf(yf1.x * inv_scale, -448.0f), 448.0f),
                                              fminf(fmaxf(yf1.y * inv_scale, -448.0f), 448.0f)));
        *reinterpret_cast<uint32_t*>(output_q + row_t * stride_q_row + col_off) =
            static_cast<uint32_t>(q01.__x) | (static_cast<uint32_t>(q23.__x) << 16);
    } else {
        const float yv[4] = {y0, y1, y2, y3};
        storeVec4FromFloat(output_y + row_t * stride_y_row + col_off, yv);
    }
}

template<typename ValT, int QUANT_MODE, int32_t SIGMOID_MODE = -1>
__device__ __forceinline__ void normGatedEpilogueWarpVec4(
    const float* __restrict__ s_o, float4 z4, const float* __restrict__ s_w,
    c10::Float8_e4m3fn* __restrict__ output_q, uint32_t* __restrict__ output_s, ValT* __restrict__ output_y,
    int64_t stride_q_row, int64_t stride_y_row, int64_t aligned_M, int64_t row_t, int32_t hv, int32_t HV,
    float norm_eps, float quant_eps, int32_t lane, bool is_sigmoid) {
    normGatedEpilogueValsWarpVec4<ValT, QUANT_MODE, SIGMOID_MODE>(
        reinterpret_cast<const float4*>(s_o)[lane], z4, reinterpret_cast<const float4*>(s_w)[lane],
        output_q, output_s, output_y, stride_q_row, stride_y_row, aligned_M, row_t, hv, HV,
        norm_eps, quant_eps, lane, is_sigmoid);
}

template<typename ValT, int QUANT_MODE>
__device__ __forceinline__ void zeroOutputsRowWarp(
    c10::Float8_e4m3fn* __restrict__ output_q, uint32_t* __restrict__ output_s, ValT* __restrict__ output_y,
    int64_t stride_q_row, int64_t stride_y_row, int64_t aligned_M, int64_t row_t, int32_t hv, int32_t HV,
    float quant_eps, int32_t lane) {
    const int64_t col_off = static_cast<int64_t>(hv) * kGdnDim + lane * kGdnColsPerLane;
    if constexpr (QUANT_MODE == 1) {
        *reinterpret_cast<uint32_t*>(output_q + row_t * stride_q_row + col_off) = 0u;
        if (lane == 0) writeUe8m0ScaleByte(output_s, aligned_M, row_t, hv, HV, computeUe8m0ZeroExp(quant_eps));
    } else if constexpr (QUANT_MODE == 2) {
        *reinterpret_cast<uint32_t*>(output_q + row_t * stride_q_row + col_off) = 0u;
        if (lane == 0) reinterpret_cast<float*>(output_s)[static_cast<int64_t>(hv) * aligned_M + row_t] = quant_eps / 448.0f;
    } else {
        const float zeros[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        storeVec4FromFloat(output_y + row_t * stride_y_row + col_off, zeros);
    }
}

template<typename ValT, int QUANT_MODE>
__device__ __forceinline__ void zeroOutputsWarp(
    c10::Float8_e4m3fn* __restrict__ output_q, uint32_t* __restrict__ output_s, ValT* __restrict__ output_y,
    int64_t stride_q_row, int64_t stride_y_row, int64_t aligned_M, int32_t b, int32_t T, int32_t hv, int32_t HV,
    float quant_eps, int32_t lane) {
    for (int32_t t = 0; t < T; ++t) {
        zeroOutputsRowWarp<ValT, QUANT_MODE>(
            output_q, output_s, output_y, stride_q_row, stride_y_row, aligned_M,
            static_cast<int64_t>(b) * T + t, hv, HV, quant_eps, lane);
    }
}

}  // namespace rtp_llm
