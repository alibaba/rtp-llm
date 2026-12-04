// Shared BF16 vector codec, fast integer division, and CUDA host dispatch utilities
// for DeepSeek-V4 vectorized CUDA kernels (dsv4_prefill_rope_quant, dsv4_mhc_post).
#pragma once

#include <torch/all.h>

#include <cstdint>
#include <cstring>
#include <optional>

#ifndef USE_ROCM
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace torch_ext::dsv4_vec {

#ifndef USE_ROCM

struct FastStrideDiv {
    int32_t  shift;
    bool     fit_u32;
    int64_t  stride;
    uint32_t d_u32;

    __device__ __forceinline__ int64_t div(int64_t x) const {
        if (shift >= 0) {
            return x >> shift;
        }
        return fit_u32 ? static_cast<int64_t>(static_cast<uint32_t>(x) / d_u32) : (x / stride);
    }

    __device__ __forceinline__ void divmod(int64_t x, int64_t& q, int64_t& r) const {
        if (shift >= 0) {
            q = x >> shift;
            r = x & (stride - 1);
        } else {
            q = div(x);
            r = x - q * stride;
        }
    }
};

inline FastStrideDiv make_fast_div(int64_t max_dividend, int64_t divisor) {
    FastStrideDiv fd{};
    fd.stride  = divisor;
    fd.d_u32   = static_cast<uint32_t>(divisor);
    fd.fit_u32 = (max_dividend >= 0) && (max_dividend <= 0xFFFFFFFFLL) && (divisor > 0) && (divisor <= 0xFFFFFFFFLL);
    fd.shift   = (divisor > 0 && (divisor & (divisor - 1)) == 0) ? __builtin_ctzll(static_cast<uint64_t>(divisor)) : -1;
    return fd;
}

__device__ __forceinline__ float2 bf16x2_raw_to_float2(uint32_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 b2;
    memcpy(&b2, &raw, sizeof(b2));
    return __bfloat1622float2(b2);
#else
    __nv_bfloat16_raw lo, hi;
    lo.x = static_cast<unsigned short>(raw & 0xFFFFu);
    hi.x = static_cast<unsigned short>(raw >> 16);
    return make_float2(__bfloat162float(__nv_bfloat16(lo)), __bfloat162float(__nv_bfloat16(hi)));
#endif
}

__device__ __forceinline__ uint32_t float2_to_bf16x2_raw(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
    uint32_t       raw;
    memcpy(&raw, &b2, sizeof(raw));
    return raw;
#else
    __nv_bfloat16  ba = __float2bfloat16_rn(a);
    __nv_bfloat16  bb = __float2bfloat16_rn(b);
    unsigned short ua, ub;
    memcpy(&ua, &ba, sizeof(ua));
    memcpy(&ub, &bb, sizeof(ub));
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
#endif
}

__device__ __forceinline__ void unpack_u4_bf16(uint4 v, float out[8]) {
    const float2 p0 = bf16x2_raw_to_float2(v.x);
    const float2 p1 = bf16x2_raw_to_float2(v.y);
    const float2 p2 = bf16x2_raw_to_float2(v.z);
    const float2 p3 = bf16x2_raw_to_float2(v.w);
    out[0]          = p0.x;
    out[1]          = p0.y;
    out[2]          = p1.x;
    out[3]          = p1.y;
    out[4]          = p2.x;
    out[5]          = p2.y;
    out[6]          = p3.x;
    out[7]          = p3.y;
}

__device__ __forceinline__ uint4 pack_u4_bf16(const float in[8]) {
    return make_uint4(float2_to_bf16x2_raw(in[0], in[1]),
                      float2_to_bf16x2_raw(in[2], in[3]),
                      float2_to_bf16x2_raw(in[4], in[5]),
                      float2_to_bf16x2_raw(in[6], in[7]));
}

inline bool is_aligned(const void* ptr, uintptr_t align) {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1ULL)) == 0ULL;
}

inline void check_cuda_err(const char* op_name) {
    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, op_name, " launch failed: ", cudaGetErrorString(err));
}

template<typename Fn>
inline void dispatch_pos_ids(const std::optional<torch::Tensor>& position_ids, Fn&& fn) {
    if (!position_ids.has_value()) {
        fn(static_cast<const void*>(nullptr));
    } else if (position_ids->dtype() == torch::kInt32) {
        fn(static_cast<const int32_t*>(position_ids->data_ptr<int32_t>()));
    } else if (position_ids->dtype() == torch::kInt64) {
        fn(static_cast<const int64_t*>(position_ids->data_ptr<int64_t>()));
    } else {
        TORCH_CHECK(false, "position_ids must be int32 or int64");
    }
}

#endif  // USE_ROCM

}  // namespace torch_ext::dsv4_vec
