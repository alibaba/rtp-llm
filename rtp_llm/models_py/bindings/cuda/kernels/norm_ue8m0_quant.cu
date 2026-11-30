#include "rtp_llm/models_py/bindings/cuda/kernels/norm_ue8m0_quant.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/util.h"
#include "rtp_llm/models_py/bindings/cuda/launch_utils.h"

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

template<int THREADS_PER_SUBWARP>
__device__ __forceinline__ float GroupReduceMax(float val) {
    constexpr unsigned mask = 0xffffffffu;
    if constexpr (THREADS_PER_SUBWARP >= 32) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 16));
    }
    if constexpr (THREADS_PER_SUBWARP >= 16) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 8));
    }
    if constexpr (THREADS_PER_SUBWARP >= 8) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 4));
    }
    if constexpr (THREADS_PER_SUBWARP >= 4) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 2));
    }
    if constexpr (THREADS_PER_SUBWARP >= 2) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 1));
    }
    return val;
}

template<int THREADS_PER_SUBWARP>
__device__ __forceinline__ float GroupReduceSum(float val) {
    constexpr unsigned mask = 0xffffffffu;
    if constexpr (THREADS_PER_SUBWARP >= 32) {
        val += __shfl_xor_sync(mask, val, 16);
    }
    if constexpr (THREADS_PER_SUBWARP >= 16) {
        val += __shfl_xor_sync(mask, val, 8);
    }
    if constexpr (THREADS_PER_SUBWARP >= 8) {
        val += __shfl_xor_sync(mask, val, 4);
    }
    if constexpr (THREADS_PER_SUBWARP >= 4) {
        val += __shfl_xor_sync(mask, val, 2);
    }
    if constexpr (THREADS_PER_SUBWARP >= 2) {
        val += __shfl_xor_sync(mask, val, 1);
    }
    return val;
}

__device__ __forceinline__ float2 fmul2_rn(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return __fmul2_rn(a, b);
#else
    return make_float2(a.x * b.x, a.y * b.y);
#endif
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x * (1.0f / (1.0f + expf(-x)));
}

__device__ __forceinline__ void st_global(const int4* ptr, const int4& value) {
    asm volatile(
        "st.global.v4.s32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w));
}

__device__ __forceinline__ int4 ld_global_nc(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int4 ld_global(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

template<int WARPS_PER_BLOCK, bool HAS_RESIDUAL, bool RETURN_BF16, bool FULL_WARPS, bool SCALE_UE8M0>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
    rms_res_norm_quant_kernel(const __nv_bfloat16* __restrict__ hidden_states,
                              __nv_bfloat16* __restrict__ residual,
                              const __nv_bfloat16* __restrict__ weight,
                              c10::Float8_e4m3fn* __restrict__ output_q,
                              void* __restrict__ output_s,
                              __nv_bfloat16* __restrict__ output_bf16,
                              const int64_t stride_h_row,
                              const int64_t stride_r_row,
                              const int64_t stride_q_row,
                              const int64_t stride_bf16_row,
                              const int64_t aligned_M,
                              const float   inv_K,
                              const int     ngroups,
                              const int     scale_cols,
                              const float   eps,
                              const float   quant_eps) {
    const int64_t row             = blockIdx.x;
    const int     warp_idx        = threadIdx.x >> 5;
    const int     lane_in_warp    = threadIdx.x & 31;
    const int     subwarp_in_warp = lane_in_warp >> 3;
    const int     lane_id         = lane_in_warp & 7;
    const int     group_idx       = warp_idx * 4 + subwarp_in_warp;
    const bool    valid_group     = FULL_WARPS ? true : (group_idx < ngroups);
    const int64_t col_off         = static_cast<int64_t>(group_idx) * 128 + lane_id * 16;

    float2 res_f2[8];
    float  sum_sq = 0.0f;

    const int4*   h_ptr = reinterpret_cast<const int4*>(hidden_states + row * stride_h_row + col_off);
    int4*         r_ptr = reinterpret_cast<int4*>(residual + row * stride_r_row + col_off);
    const int4*   w_ptr = reinterpret_cast<const int4*>(weight + col_off);

    // Wait on preceding grid right before loading hidden_states/residual/weight.
    pdl_grid_dependency_sync();

    if (valid_group) {
        int4 h_i4[2];
        h_i4[0] = ld_global_nc(h_ptr);
        h_i4[1] = ld_global_nc(h_ptr + 1);
        __nv_bfloat162 h_bf2[8];
        std::memcpy(h_bf2, h_i4, sizeof(h_bf2));

        if constexpr (HAS_RESIDUAL) {
            int4 r_i4[2];
            r_i4[0] = ld_global(r_ptr);
            r_i4[1] = ld_global(r_ptr + 1);
            __nv_bfloat162 r_bf2[8];
            std::memcpy(r_bf2, r_i4, sizeof(r_bf2));

            __nv_bfloat162 res_bf2[8];
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float2 h2 = __bfloat1622float2(h_bf2[p]);
                const float2 r2 = __bfloat1622float2(r_bf2[p]);
                const float  rx = h2.x + r2.x;
                const float  ry = h2.y + r2.y;
                res_f2[p]       = make_float2(rx, ry);
                sum_sq          = fmaf(rx, rx, fmaf(ry, ry, sum_sq));
                res_bf2[p]      = __float22bfloat162_rn(res_f2[p]);
            }
            int4 out_r[2];
            std::memcpy(out_r, res_bf2, sizeof(out_r));
            st_global(r_ptr, out_r[0]);
            st_global(r_ptr + 1, out_r[1]);
        } else {
            st_global(r_ptr, h_i4[0]);
            st_global(r_ptr + 1, h_i4[1]);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                res_f2[p] = __bfloat1622float2(h_bf2[p]);
                sum_sq    = fmaf(res_f2[p].x, res_f2[p].x, fmaf(res_f2[p].y, res_f2[p].y, sum_sq));
            }
        }
    }

    sum_sq = GroupReduceSum<32>(sum_sq);
    __shared__ float smem_reduce[WARPS_PER_BLOCK];
    if (lane_in_warp == 0) {
        smem_reduce[warp_idx] = sum_sq;
    }
    __syncthreads();

    float total_sq = (lane_in_warp < WARPS_PER_BLOCK) ? smem_reduce[lane_in_warp] : 0.0f;
    total_sq       = GroupReduceSum<32>(total_sq);
    const float rstd = rsqrtf(fmaf(total_sq, inv_K, eps));

    __nv_bfloat162            y_bf2[8];
    [[maybe_unused]] uint32_t exp_biased   = 0u;
    float                     y_scale      = 0.0f;
    float                     local_absmax = quant_eps;

    if (valid_group) {
        int4 w_i4[2];
        w_i4[0] = ld_global_nc(w_ptr);
        w_i4[1] = ld_global_nc(w_ptr + 1);
        __nv_bfloat162 w_bf2[8];
        std::memcpy(w_bf2, w_i4, sizeof(w_bf2));

#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2         w2  = __bfloat1622float2(w_bf2[p]);
            const float          y0  = res_f2[p].x * rstd * w2.x;
            const float          y1  = res_f2[p].y * rstd * w2.y;
            const __nv_bfloat162 ybf = __float22bfloat162_rn(make_float2(y0, y1));
            y_bf2[p]                 = ybf;
            const float2 yf          = __bfloat1622float2(ybf);
            local_absmax             = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
        }

        if constexpr (RETURN_BF16) {
            int4 out_bf16_i4[2];
            std::memcpy(out_bf16_i4, y_bf2, sizeof(out_bf16_i4));
            int4* yb_ptr = reinterpret_cast<int4*>(output_bf16 + row * stride_bf16_row + col_off);
            st_global(yb_ptr, out_bf16_i4[0]);
            st_global(yb_ptr + 1, out_bf16_i4[1]);
        }
    }

    local_absmax = GroupReduceMax<8>(local_absmax);

    if (valid_group) {
        if constexpr (SCALE_UE8M0) {
            const float    s_raw  = fmaxf(local_absmax * (1.0f / 448.0f), 1e-10f);
            const uint32_t s_bits = __float_as_uint(s_raw);
            exp_biased            = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
            exp_biased            = exp_biased < 254u ? exp_biased : 254u;
            y_scale               = __uint_as_float((254u - exp_biased) << 23);
        } else {
            const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
            y_scale           = 1.0f / s_inv;
            if (lane_id == 0) {
                static_cast<float*>(output_s)[static_cast<int64_t>(group_idx) * aligned_M + row] = s_inv;
            }
        }
    }

    if constexpr (SCALE_UE8M0) {
        const uint32_t pair   = exp_biased | (__shfl_xor_sync(0xffffffffu, exp_biased, 8) << 8);
        const uint32_t packed = pair | (__shfl_xor_sync(0xffffffffu, pair, 16) << 16);
        if (lane_in_warp == 0 && (FULL_WARPS || warp_idx < scale_cols)) {
            static_cast<uint32_t*>(output_s)[static_cast<int64_t>(warp_idx) * aligned_M + row] = packed;
        }
    }

    if (valid_group) {
        __nv_fp8x2_storage_t out_fp8x2[8];
        const float2         y_scale_2 = {y_scale, y_scale};
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f2 = __bfloat1622float2(y_bf2[p]);
            float2       q2 = fmul2_rn(f2, y_scale_2);
            q2.x            = fminf(fmaxf(q2.x, -448.0f), 448.0f);
            q2.y            = fminf(fmaxf(q2.y, -448.0f), 448.0f);
            out_fp8x2[p]    = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
        }
        int4 out_i4;
        std::memcpy(&out_i4, out_fp8x2, sizeof(out_i4));
        st_global(reinterpret_cast<int4*>(output_q + row * stride_q_row + col_off), out_i4);
    }
    pdl_trigger_launch_completion();
}

// High-concurrency decode variant for ngroups % 4 == 0: 2 warps per scale_col (16 threads/group,
// 8 elems/thread = 1x int4), overlapped weight prefetch, single-pass y_f2, and byte scale stores
// without a second block barrier.
template<int WARPS_PER_BLOCK, bool HAS_RESIDUAL, bool RETURN_BF16, bool SCALE_UE8M0>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
    rms_res_norm_quant_2w_kernel(const __nv_bfloat16* __restrict__ hidden_states,
                                 __nv_bfloat16* __restrict__ residual,
                                 const __nv_bfloat16* __restrict__ weight,
                                 c10::Float8_e4m3fn* __restrict__ output_q,
                                 void* __restrict__ output_s,
                                 __nv_bfloat16* __restrict__ output_bf16,
                                 const int64_t stride_h_row,
                                 const int64_t stride_r_row,
                                 const int64_t stride_q_row,
                                 const int64_t stride_bf16_row,
                                 const int64_t aligned_M,
                                 const float   inv_K,
                                 const float   eps,
                                 const float   quant_eps) {
    const int64_t row          = blockIdx.x;
    const int     warp_idx     = threadIdx.x >> 5;
    const int     lane_in_warp = threadIdx.x & 31;
    const int     half_warp    = lane_in_warp >> 4;
    const int     lane_in_16   = lane_in_warp & 15;
    const int     group_idx    = warp_idx * 2 + half_warp;
    const int64_t col_off      = static_cast<int64_t>(group_idx) * 128 + lane_in_16 * 8;

    const int4* h_ptr = reinterpret_cast<const int4*>(hidden_states + row * stride_h_row + col_off);
    int4*       r_ptr = reinterpret_cast<int4*>(residual + row * stride_r_row + col_off);
    const int4* w_ptr = reinterpret_cast<const int4*>(weight + col_off);

    pdl_grid_dependency_sync();

    const int4 h_i4 = ld_global_nc(h_ptr);
    const int4 w_i4 = ld_global_nc(w_ptr);
    __nv_bfloat162 h_bf2[4], w_bf2[4];
    std::memcpy(h_bf2, &h_i4, sizeof(h_bf2));
    std::memcpy(w_bf2, &w_i4, sizeof(w_bf2));

    float2 res_f2[4];
    float  s0 = 0.0f;
    float  s1 = 0.0f;

    if constexpr (HAS_RESIDUAL) {
        const int4 r_i4 = ld_global(r_ptr);
        __nv_bfloat162 r_bf2[4], res_bf2[4];
        std::memcpy(r_bf2, &r_i4, sizeof(r_bf2));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 h2 = __bfloat1622float2(h_bf2[p]);
            const float2 r2 = __bfloat1622float2(r_bf2[p]);
            const float  rx = h2.x + r2.x;
            const float  ry = h2.y + r2.y;
            res_f2[p]       = make_float2(rx, ry);
            res_bf2[p]      = __float22bfloat162_rn(res_f2[p]);
            s0              = fmaf(rx, rx, s0);
            s1              = fmaf(ry, ry, s1);
        }
        int4 out_r;
        std::memcpy(&out_r, res_bf2, sizeof(out_r));
        st_global(r_ptr, out_r);
    } else {
        st_global(r_ptr, h_i4);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            res_f2[p] = __bfloat1622float2(h_bf2[p]);
            s0        = fmaf(res_f2[p].x, res_f2[p].x, s0);
            s1        = fmaf(res_f2[p].y, res_f2[p].y, s1);
        }
    }

    const float sum_sq = GroupReduceSum<32>(s0 + s1);
    __shared__ float smem_reduce[WARPS_PER_BLOCK];
    if (lane_in_warp == 0) {
        smem_reduce[warp_idx] = sum_sq;
    }
    __syncthreads();

    float total_sq = (lane_in_warp < WARPS_PER_BLOCK) ? smem_reduce[lane_in_warp] : 0.0f;
    total_sq       = GroupReduceSum<32>(total_sq);
    const float rstd = rsqrtf(fmaf(total_sq, inv_K, eps));

    float2         y_f2[4];
    __nv_bfloat162 y_bf2[4];
    float          local_absmax = quant_eps;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2         w2  = __bfloat1622float2(w_bf2[p]);
        const __nv_bfloat162 ybf =
            __float22bfloat162_rn(make_float2(res_f2[p].x * rstd * w2.x, res_f2[p].y * rstd * w2.y));
        if constexpr (RETURN_BF16) {
            y_bf2[p] = ybf;
        }
        const float2 yf = __bfloat1622float2(ybf);
        y_f2[p]         = yf;
        local_absmax    = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
    }

    if constexpr (RETURN_BF16) {
        int4 out_bf16_i4;
        std::memcpy(&out_bf16_i4, y_bf2, sizeof(out_bf16_i4));
        st_global(reinterpret_cast<int4*>(output_bf16 + row * stride_bf16_row + col_off), out_bf16_i4);
    }

    local_absmax = GroupReduceMax<16>(local_absmax);
    float y_scale;
    if constexpr (SCALE_UE8M0) {
        const float    s_raw      = fmaxf(local_absmax * (1.0f / 448.0f), 1e-10f);
        const uint32_t s_bits     = __float_as_uint(s_raw);
        uint32_t       exp_biased = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
        exp_biased                = exp_biased < 254u ? exp_biased : 254u;
        y_scale                   = __uint_as_float((254u - exp_biased) << 23);

        if (lane_in_16 == 0) {
            const int scale_col = group_idx >> 2;
            const int byte_idx  = group_idx & 3;
            reinterpret_cast<uint8_t*>(static_cast<uint32_t*>(output_s) + static_cast<int64_t>(scale_col) * aligned_M
                                         + row)[byte_idx] = static_cast<uint8_t>(exp_biased);
        }
    } else {
        const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
        y_scale           = 1.0f / s_inv;
        if (lane_in_16 == 0) {
            static_cast<float*>(output_s)[static_cast<int64_t>(group_idx) * aligned_M + row] = s_inv;
        }
    }

    __nv_fp8x2_storage_t out_fp8x2[4];
    const float2         y_scale_2 = {y_scale, y_scale};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 q2    = fmul2_rn(y_f2[p], y_scale_2);
        q2.x         = fminf(fmaxf(q2.x, -448.0f), 448.0f);
        q2.y         = fminf(fmaxf(q2.y, -448.0f), 448.0f);
        out_fp8x2[p] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
    uint64_t out_u64;
    std::memcpy(&out_u64, out_fp8x2, sizeof(out_u64));
    *reinterpret_cast<uint64_t*>(output_q + row * stride_q_row + col_off) = out_u64;
    pdl_trigger_launch_completion();
}

// Small-M warp-per-group variant: 4 warps/block (128 threads), 4 groups/block (512 elems), 4 elems/thread.
template<bool HAS_NORM, bool SHARED_WEIGHT, bool IS_SIGMOID, bool SCALE_UE8M0>
__global__ void __launch_bounds__(128)
    rms_norm_gated_quant_small_m_kernel(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ z,
                                        const __nv_bfloat16* __restrict__ weight,
                                        c10::Float8_e4m3fn* __restrict__ output_q,
                                        void* __restrict__ output_s,
                                        const int64_t stride_x_row,
                                        const int64_t stride_z_row,
                                        const int64_t stride_q_row,
                                        const int64_t aligned_M,
                                        const float   eps,
                                        const float   quant_eps) {
    const int64_t row       = blockIdx.x;
    const int     scale_col = blockIdx.y;
    const int     warp_id   = threadIdx.x >> 5;
    const int     lane      = threadIdx.x & 31;
    const int     group_idx = scale_col * 4 + warp_id;
    const int64_t col_off   = static_cast<int64_t>(group_idx) * 128 + lane * 4;
    const uint64_t* x_ptr   = reinterpret_cast<const uint64_t*>(x + row * stride_x_row + col_off);
    const uint64_t* z_ptr   = reinterpret_cast<const uint64_t*>(z + row * stride_z_row + col_off);

    pdl_grid_dependency_sync();

    const uint64_t x_u64 = *x_ptr;
    const uint64_t z_u64 = *z_ptr;
    __nv_bfloat162 x_bf2[2], z_bf2[2];
    std::memcpy(x_bf2, &x_u64, sizeof(x_bf2));
    std::memcpy(z_bf2, &z_u64, sizeof(z_bf2));

    __nv_bfloat162 y_bf2[2];
    float          local_absmax = quant_eps;

    if constexpr (HAS_NORM) {
        float2 x_f2[2];
        x_f2[0]      = __bfloat1622float2(x_bf2[0]);
        x_f2[1]      = __bfloat1622float2(x_bf2[1]);
        float sum_sq = x_f2[0].x * x_f2[0].x + x_f2[0].y * x_f2[0].y + x_f2[1].x * x_f2[1].x + x_f2[1].y * x_f2[1].y;
        sum_sq       = GroupReduceSum<32>(sum_sq);
        const float rstd = rsqrtf(fmaf(sum_sq, 1.0f / 128.0f, eps));

        const int64_t  w_off = SHARED_WEIGHT ? static_cast<int64_t>(lane) * 4 : col_off;
        const uint64_t w_u64 = *reinterpret_cast<const uint64_t*>(weight + w_off);
        __nv_bfloat162 w_bf2[2];
        std::memcpy(w_bf2, &w_u64, sizeof(w_bf2));

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2         w2   = __bfloat1622float2(w_bf2[p]);
            const float2         z2   = __bfloat1622float2(z_bf2[p]);
            const float          act0 = IS_SIGMOID ? fast_sigmoid(z2.x) : fast_silu(z2.x);
            const float          act1 = IS_SIGMOID ? fast_sigmoid(z2.y) : fast_silu(z2.y);
            const float          y0   = (x_f2[p].x * rstd * w2.x) * act0;
            const float          y1   = (x_f2[p].y * rstd * w2.y) * act1;
            const __nv_bfloat162 ybf  = __float22bfloat162_rn(make_float2(y0, y1));
            y_bf2[p]                  = ybf;
            const float2 yf           = __bfloat1622float2(ybf);
            local_absmax              = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
        }
    } else {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2         x2     = __bfloat1622float2(x_bf2[p]);
            const float2         z2     = __bfloat1622float2(z_bf2[p]);
            const float          act0   = IS_SIGMOID ? fast_sigmoid(z2.x) : fast_silu(z2.x);
            const float          act1   = IS_SIGMOID ? fast_sigmoid(z2.y) : fast_silu(z2.y);
            const __nv_bfloat162 act_bf = __float22bfloat162_rn(make_float2(act0, act1));
            const float2         act_f2 = __bfloat1622float2(act_bf);
            const __nv_bfloat162 ybf    = __float22bfloat162_rn(make_float2(x2.x * act_f2.x, x2.y * act_f2.y));
            y_bf2[p]                    = ybf;
            const float2 yf             = __bfloat1622float2(ybf);
            local_absmax                = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
        }
    }

    local_absmax = GroupReduceMax<32>(local_absmax);
    [[maybe_unused]] uint32_t exp_biased = 0u;
    float                     y_scale;
    if constexpr (SCALE_UE8M0) {
        const float    s_raw  = fmaxf(local_absmax * (1.0f / 448.0f), 1e-10f);
        const uint32_t s_bits = __float_as_uint(s_raw);
        exp_biased            = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
        exp_biased            = exp_biased < 254u ? exp_biased : 254u;
        y_scale               = __uint_as_float((254u - exp_biased) << 23);
    } else {
        const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
        y_scale           = 1.0f / s_inv;
        if (lane == 0) {
            static_cast<float*>(output_s)[static_cast<int64_t>(group_idx) * aligned_M + row] = s_inv;
        }
    }

    __nv_fp8x2_storage_t out_fp8x2[2];
    const float2         y_scale_2 = {y_scale, y_scale};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float2 f2 = __bfloat1622float2(y_bf2[p]);
        float2       q2 = fmul2_rn(f2, y_scale_2);
        q2.x            = fminf(fmaxf(q2.x, -448.0f), 448.0f);
        q2.y            = fminf(fmaxf(q2.y, -448.0f), 448.0f);
        out_fp8x2[p]    = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
    uint32_t out_u32;
    std::memcpy(&out_u32, out_fp8x2, sizeof(out_u32));
    *reinterpret_cast<uint32_t*>(output_q + row * stride_q_row + col_off) = out_u32;

    [[maybe_unused]] __shared__ uint8_t s_exp[4];
    if constexpr (SCALE_UE8M0) {
        if (lane == 0) {
            s_exp[warp_id] = static_cast<uint8_t>(exp_biased);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t packed;
            std::memcpy(&packed, s_exp, sizeof(packed));
            static_cast<uint32_t*>(output_s)[static_cast<int64_t>(scale_col) * aligned_M + row] = packed;
        }
    }
    pdl_trigger_launch_completion();
}

// High-throughput subwarp-per-group variant: 1 warp = 4 groups = 512 elems, 16 elems/thread, zero SMEM.
template<int WARPS_PER_BLOCK, bool HAS_NORM, bool SHARED_WEIGHT, bool IS_SIGMOID, bool TAIL_CHECK, bool SCALE_UE8M0>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
    rms_norm_gated_quant_warp_kernel(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ z,
                                     const __nv_bfloat16* __restrict__ weight,
                                     c10::Float8_e4m3fn* __restrict__ output_q,
                                     void* __restrict__ output_s,
                                     const int64_t num_warps,
                                     const int64_t stride_x_row,
                                     const int64_t stride_z_row,
                                     const int64_t stride_q_row,
                                     const int     ngroups,
                                     const int     scale_cols,
                                     const int64_t aligned_M,
                                     const float   eps,
                                     const float   quant_eps) {
    const int64_t warp_id = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + (threadIdx.x >> 5);
    if (warp_id >= num_warps) {
        return;
    }
    const int lane_in_warp    = threadIdx.x & 31;
    const int subwarp_in_warp = lane_in_warp >> 3;
    const int lane_id         = lane_in_warp & 7;

    const int64_t row         = warp_id / scale_cols;
    const int     scale_col   = static_cast<int>(warp_id - row * scale_cols);
    const int     group_idx   = scale_col * 4 + subwarp_in_warp;
    const bool    valid_group = TAIL_CHECK ? (group_idx < ngroups) : true;
    const int64_t col_off     = static_cast<int64_t>(group_idx) * 128 + lane_id * 16;

    const int4* x_ptr = reinterpret_cast<const int4*>(x + row * stride_x_row + col_off);
    const int4* z_ptr = reinterpret_cast<const int4*>(z + row * stride_z_row + col_off);

    __nv_bfloat162            y_bf2[8];
    [[maybe_unused]] uint32_t exp_biased   = 0u;
    float                     y_scale      = 0.0f;
    float                     local_absmax = quant_eps;

    pdl_grid_dependency_sync();

    __nv_bfloat162 z_bf2[8];
    float2         x_f2[8];
    float          sum_sq = 0.0f;
    if (valid_group) {
        int4 x_i4[2], z_i4[2];
        x_i4[0] = ld_global_nc(x_ptr);
        x_i4[1] = ld_global_nc(x_ptr + 1);
        z_i4[0] = ld_global_nc(z_ptr);
        z_i4[1] = ld_global_nc(z_ptr + 1);

        __nv_bfloat162 x_bf2[8];
        std::memcpy(x_bf2, x_i4, sizeof(x_bf2));
        std::memcpy(z_bf2, z_i4, sizeof(z_bf2));

#pragma unroll
        for (int p = 0; p < 8; ++p) {
            x_f2[p] = __bfloat1622float2(x_bf2[p]);
            if constexpr (HAS_NORM) {
                sum_sq = fmaf(x_f2[p].x, x_f2[p].x, fmaf(x_f2[p].y, x_f2[p].y, sum_sq));
            }
        }
    }

    if constexpr (HAS_NORM) {
        sum_sq           = GroupReduceSum<8>(sum_sq);
        const float rstd = rsqrtf(fmaf(sum_sq, 1.0f / 128.0f, eps));
        if (valid_group) {
            const int64_t w_off = SHARED_WEIGHT ? static_cast<int64_t>(lane_id) * 16 : col_off;
            const int4*   w_ptr = reinterpret_cast<const int4*>(weight + w_off);
            int4          w_i4[2];
            w_i4[0] = ld_global_nc(w_ptr);
            w_i4[1] = ld_global_nc(w_ptr + 1);
            __nv_bfloat162 w_bf2[8];
            std::memcpy(w_bf2, w_i4, sizeof(w_bf2));

#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float2         w2   = __bfloat1622float2(w_bf2[p]);
                const float2         z2   = __bfloat1622float2(z_bf2[p]);
                const float          act0 = IS_SIGMOID ? fast_sigmoid(z2.x) : fast_silu(z2.x);
                const float          act1 = IS_SIGMOID ? fast_sigmoid(z2.y) : fast_silu(z2.y);
                const float          y0   = (x_f2[p].x * rstd * w2.x) * act0;
                const float          y1   = (x_f2[p].y * rstd * w2.y) * act1;
                const __nv_bfloat162 ybf  = __float22bfloat162_rn(make_float2(y0, y1));
                y_bf2[p]                  = ybf;
                const float2 yf           = __bfloat1622float2(ybf);
                local_absmax              = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
            }
        }
    } else if (valid_group) {
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2         z2     = __bfloat1622float2(z_bf2[p]);
            const float          act0   = IS_SIGMOID ? fast_sigmoid(z2.x) : fast_silu(z2.x);
            const float          act1   = IS_SIGMOID ? fast_sigmoid(z2.y) : fast_silu(z2.y);
            const __nv_bfloat162 act_bf = __float22bfloat162_rn(make_float2(act0, act1));
            const float2         act_f2 = __bfloat1622float2(act_bf);
            const __nv_bfloat162 ybf = __float22bfloat162_rn(make_float2(x_f2[p].x * act_f2.x, x_f2[p].y * act_f2.y));
            y_bf2[p]                 = ybf;
            const float2 yf          = __bfloat1622float2(ybf);
            local_absmax             = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
        }
    }

    local_absmax = GroupReduceMax<8>(local_absmax);

    if (valid_group) {
        if constexpr (SCALE_UE8M0) {
            const float    s_raw  = fmaxf(local_absmax * (1.0f / 448.0f), 1e-10f);
            const uint32_t s_bits = __float_as_uint(s_raw);
            exp_biased            = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
            exp_biased            = exp_biased < 254u ? exp_biased : 254u;
            y_scale               = __uint_as_float((254u - exp_biased) << 23);
        } else {
            const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
            y_scale           = 1.0f / s_inv;
            if (lane_id == 0) {
                static_cast<float*>(output_s)[static_cast<int64_t>(group_idx) * aligned_M + row] = s_inv;
            }
        }
    }

    if constexpr (SCALE_UE8M0) {
        const uint32_t pair   = exp_biased | (__shfl_xor_sync(0xffffffffu, exp_biased, 8) << 8);
        const uint32_t packed = pair | (__shfl_xor_sync(0xffffffffu, pair, 16) << 16);
        if (lane_in_warp == 0) {
            static_cast<uint32_t*>(output_s)[static_cast<int64_t>(scale_col) * aligned_M + row] = packed;
        }
    }

    if (valid_group) {
        __nv_fp8x2_storage_t out_fp8x2[8];
        const float2         y_scale_2 = {y_scale, y_scale};
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f2 = __bfloat1622float2(y_bf2[p]);
            float2       q2 = fmul2_rn(f2, y_scale_2);
            q2.x            = fminf(fmaxf(q2.x, -448.0f), 448.0f);
            q2.y            = fminf(fmaxf(q2.y, -448.0f), 448.0f);
            out_fp8x2[p]    = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
        }
        int4 out_i4;
        std::memcpy(&out_i4, out_fp8x2, sizeof(out_i4));
        st_global(reinterpret_cast<int4*>(output_q + row * stride_q_row + col_off), out_i4);
    }
    pdl_trigger_launch_completion();
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> rms_res_norm_fp8_quant_cuda(
    const at::Tensor&                hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor&                weight,
    double                           eps,
    bool                             return_bf16,
    bool                             scale_ue8m0) {
    CHECK_CUDA(hidden_states);
    CHECK_CUDA(weight);
    TORCH_CHECK(hidden_states.scalar_type() == at::ScalarType::BFloat16 && hidden_states.dim() == 2,
                "rms_res_norm_fp8_quant: hidden_states must be 2D CUDA BF16");
    TORCH_CHECK(weight.scalar_type() == at::ScalarType::BFloat16 && weight.dim() == 1,
                "rms_res_norm_fp8_quant: weight must be 1D CUDA BF16");
    TORCH_CHECK(hidden_states.device() == weight.device(),
                "rms_res_norm_fp8_quant: hidden_states and weight must be on the same device");

    const int64_t M   = hidden_states.size(0);
    const int64_t K64 = hidden_states.size(1);
    TORCH_CHECK(K64 > 0 && K64 % 128 == 0 && K64 <= 8192 && weight.size(0) == K64,
                "rms_res_norm_fp8_quant: hidden size must be in (0, 8192], divisible by 128, and match weight");
    TORCH_CHECK(hidden_states.stride(1) == 1 && weight.stride(0) == 1,
                "rms_res_norm_fp8_quant: inner stride must be 1");
    TORCH_CHECK(hidden_states.stride(0) % 8 == 0
                    && (M == 0 || reinterpret_cast<std::uintptr_t>(hidden_states.data_ptr()) % 16 == 0)
                    && reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 16 == 0,
                "rms_res_norm_fp8_quant: hidden_states and weight must be 16-byte aligned");

    if (residual.has_value()) {
        CHECK_CUDA((*residual));
        TORCH_CHECK(residual->scalar_type() == at::ScalarType::BFloat16 && residual->sizes() == hidden_states.sizes()
                        && residual->device() == hidden_states.device(),
                    "rms_res_norm_fp8_quant: residual shape/dtype/device mismatch");
        TORCH_CHECK(residual->stride(1) == 1 && residual->stride(0) % 8 == 0
                        && (M == 0 || reinterpret_cast<std::uintptr_t>(residual->data_ptr()) % 16 == 0),
                    "rms_res_norm_fp8_quant: residual must be 16-byte aligned with stride(1)==1");
    }

    const c10::cuda::CUDAGuard device_guard(hidden_states.device());
    const int                  K           = static_cast<int>(K64);
    const int                  ngroups     = K / 128;
    const int                  scale_cols  = (ngroups + 3) / 4;
    const int                  scale_dim   = scale_ue8m0 ? scale_cols : ngroups;
    const int64_t              aligned_M   = (M + 3) / 4 * 4;
    const auto                 scale_dtype = scale_ue8m0 ? at::ScalarType::Int : at::ScalarType::Float;

    at::Tensor y_fp8    = at::empty({M, K}, hidden_states.options().dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor scales_s = at::empty({scale_dim, aligned_M}, hidden_states.options().dtype(scale_dtype));
    at::Tensor scales   = scales_s.as_strided({M, scale_dim}, {1, M > 0 ? aligned_M : 1});
    at::Tensor r_out    = residual.has_value() ? *residual : at::empty({M, K}, hidden_states.options());
    std::optional<at::Tensor> y_bf16    = std::nullopt;
    __nv_bfloat16*            yb_ptr    = nullptr;
    int64_t                   yb_stride = 0;
    if (return_bf16) {
        y_bf16    = at::empty({M, K}, hidden_states.options());
        yb_ptr    = reinterpret_cast<__nv_bfloat16*>(y_bf16->data_ptr());
        yb_stride = y_bf16->stride(0);
    }

    if (M > 0) {
        TORCH_CHECK(M <= std::numeric_limits<unsigned int>::max(), "M exceeds CUDA gridIdx.x range");
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const float  inv_K  = 1.0f / static_cast<float>(K);

        auto launch = [&](auto wtag, auto res_tag, auto bf16_tag, auto full_tag, auto scale_tag) {
            constexpr int  WB   = decltype(wtag)::value;
            constexpr bool HR   = decltype(res_tag)::value;
            constexpr bool RB   = decltype(bf16_tag)::value;
            constexpr bool FW   = decltype(full_tag)::value;
            constexpr bool UE8M = decltype(scale_tag)::value;
            LAUNCH_KERNEL_WITH_PDL((rms_res_norm_quant_kernel<WB, HR, RB, FW, UE8M>),
                                   static_cast<unsigned int>(M),
                                   WB * 32,
                                   0,
                                   stream,
                                   reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
                                   reinterpret_cast<__nv_bfloat16*>(r_out.data_ptr()),
                                   reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
                                   static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr()),
                                   scales_s.data_ptr(),
                                   yb_ptr,
                                   hidden_states.stride(0),
                                   r_out.stride(0),
                                   y_fp8.stride(0),
                                   yb_stride,
                                   aligned_M,
                                   inv_K,
                                   ngroups,
                                   scale_cols,
                                   static_cast<float>(eps),
                                   1e-4f);
        };
        auto dispatch_scale = [&](auto wtag, auto res_tag, auto bf16_tag, auto full_tag) {
            if (scale_ue8m0) {
                launch(wtag, res_tag, bf16_tag, full_tag, std::true_type{});
            } else {
                launch(wtag, res_tag, bf16_tag, full_tag, std::false_type{});
            }
        };
        auto dispatch_rb = [&](auto wtag, auto res_tag, auto full_tag) {
            if (return_bf16) {
                dispatch_scale(wtag, res_tag, std::true_type{}, full_tag);
            } else {
                dispatch_scale(wtag, res_tag, std::false_type{}, full_tag);
            }
        };
        auto dispatch_hr = [&](auto wtag, auto full_tag) {
            if (residual.has_value()) {
                dispatch_rb(wtag, std::true_type{}, full_tag);
            } else {
                dispatch_rb(wtag, std::false_type{}, full_tag);
            }
        };

        auto launch_2w = [&](auto wtag, auto res_tag, auto bf16_tag, auto scale_tag) {
            constexpr int  WB   = decltype(wtag)::value;
            constexpr bool HR   = decltype(res_tag)::value;
            constexpr bool RB   = decltype(bf16_tag)::value;
            constexpr bool UE8M = decltype(scale_tag)::value;
            LAUNCH_KERNEL_WITH_PDL((rms_res_norm_quant_2w_kernel<WB, HR, RB, UE8M>),
                                   static_cast<unsigned int>(M),
                                   WB * 32,
                                   0,
                                   stream,
                                   reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
                                   reinterpret_cast<__nv_bfloat16*>(r_out.data_ptr()),
                                   reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
                                   static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr()),
                                   scales_s.data_ptr(),
                                   yb_ptr,
                                   hidden_states.stride(0),
                                   r_out.stride(0),
                                   y_fp8.stride(0),
                                   yb_stride,
                                   aligned_M,
                                   inv_K,
                                   static_cast<float>(eps),
                                   1e-4f);
        };
        auto dispatch_2w_scale = [&](auto wtag, auto res_tag, auto bf16_tag) {
            if (scale_ue8m0) {
                launch_2w(wtag, res_tag, bf16_tag, std::true_type{});
            } else {
                launch_2w(wtag, res_tag, bf16_tag, std::false_type{});
            }
        };
        auto dispatch_2w_rb = [&](auto wtag, auto res_tag) {
            if (return_bf16) {
                dispatch_2w_scale(wtag, res_tag, std::true_type{});
            } else {
                dispatch_2w_scale(wtag, res_tag, std::false_type{});
            }
        };
        auto dispatch_2w_hr = [&](auto wtag) {
            if (residual.has_value()) {
                dispatch_2w_rb(wtag, std::true_type{});
            } else {
                dispatch_2w_rb(wtag, std::false_type{});
            }
        };

        if (ngroups % 4 == 0 && M <= 160) {
            switch (scale_cols) {
                case 1:
                    dispatch_2w_hr(std::integral_constant<int, 2>{});
                    break;
                case 2:
                    dispatch_2w_hr(std::integral_constant<int, 4>{});
                    break;
                case 3:
                    dispatch_2w_hr(std::integral_constant<int, 6>{});
                    break;
                case 4:
                    dispatch_2w_hr(std::integral_constant<int, 8>{});
                    break;
                case 5:
                    dispatch_2w_hr(std::integral_constant<int, 10>{});
                    break;
                case 6:
                    dispatch_2w_hr(std::integral_constant<int, 12>{});
                    break;
                case 7:
                    dispatch_2w_hr(std::integral_constant<int, 14>{});
                    break;
                case 8:
                    dispatch_2w_hr(std::integral_constant<int, 16>{});
                    break;
                case 9:
                    dispatch_2w_hr(std::integral_constant<int, 18>{});
                    break;
                case 10:
                    dispatch_2w_hr(std::integral_constant<int, 20>{});
                    break;
                case 11:
                    dispatch_2w_hr(std::integral_constant<int, 22>{});
                    break;
                case 12:
                    dispatch_2w_hr(std::integral_constant<int, 24>{});
                    break;
                case 13:
                    dispatch_2w_hr(std::integral_constant<int, 26>{});
                    break;
                case 14:
                    dispatch_2w_hr(std::integral_constant<int, 28>{});
                    break;
                case 15:
                    dispatch_2w_hr(std::integral_constant<int, 30>{});
                    break;
                case 16:
                    dispatch_2w_hr(std::integral_constant<int, 32>{});
                    break;
                default:
                    dispatch_hr(std::integral_constant<int, 16>{}, std::false_type{});
                    break;
            }
        } else if (ngroups % 4 == 0) {
            switch (scale_cols) {
                case 1:
                    dispatch_hr(std::integral_constant<int, 1>{}, std::true_type{});
                    break;
                case 2:
                    dispatch_hr(std::integral_constant<int, 2>{}, std::true_type{});
                    break;
                case 3:
                    dispatch_hr(std::integral_constant<int, 3>{}, std::true_type{});
                    break;
                case 4:
                    dispatch_hr(std::integral_constant<int, 4>{}, std::true_type{});
                    break;
                case 5:
                    dispatch_hr(std::integral_constant<int, 5>{}, std::true_type{});
                    break;
                case 6:
                    dispatch_hr(std::integral_constant<int, 6>{}, std::true_type{});
                    break;
                case 7:
                    dispatch_hr(std::integral_constant<int, 7>{}, std::true_type{});
                    break;
                case 8:
                    dispatch_hr(std::integral_constant<int, 8>{}, std::true_type{});
                    break;
                case 9:
                    dispatch_hr(std::integral_constant<int, 9>{}, std::true_type{});
                    break;
                case 10:
                    dispatch_hr(std::integral_constant<int, 10>{}, std::true_type{});
                    break;
                case 11:
                    dispatch_hr(std::integral_constant<int, 11>{}, std::true_type{});
                    break;
                case 12:
                    dispatch_hr(std::integral_constant<int, 12>{}, std::true_type{});
                    break;
                case 13:
                    dispatch_hr(std::integral_constant<int, 13>{}, std::true_type{});
                    break;
                case 14:
                    dispatch_hr(std::integral_constant<int, 14>{}, std::true_type{});
                    break;
                case 15:
                    dispatch_hr(std::integral_constant<int, 15>{}, std::true_type{});
                    break;
                case 16:
                    dispatch_hr(std::integral_constant<int, 16>{}, std::true_type{});
                    break;
                default:
                    dispatch_hr(std::integral_constant<int, 16>{}, std::false_type{});
                    break;
            }
        } else {
            if (scale_cols <= 4) {
                dispatch_hr(std::integral_constant<int, 4>{}, std::false_type{});
            } else if (scale_cols <= 8) {
                dispatch_hr(std::integral_constant<int, 8>{}, std::false_type{});
            } else {
                dispatch_hr(std::integral_constant<int, 16>{}, std::false_type{});
            }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {y_fp8, scales, y_bf16, r_out};
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> rms_res_norm_ue8m0_quant_cuda(
    const at::Tensor&                hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor&                weight,
    double                           eps,
    bool                             return_bf16) {
    return rms_res_norm_fp8_quant_cuda(hidden_states, residual, weight, eps, return_bf16, true);
}

std::tuple<at::Tensor, at::Tensor> rms_norm_gated_fp8_quant_cuda(const at::Tensor&                x,
                                                                 const at::Tensor&                gate,
                                                                 const std::optional<at::Tensor>& weight,
                                                                 double                           eps,
                                                                 bool                             has_norm,
                                                                 bool                             is_sigmoid,
                                                                 bool                             scale_ue8m0) {
    CHECK_CUDA(x);
    CHECK_CUDA(gate);
    TORCH_CHECK(x.scalar_type() == at::ScalarType::BFloat16 && x.dim() == 2
                    && gate.scalar_type() == at::ScalarType::BFloat16 && gate.sizes() == x.sizes(),
                "rms_norm_gated_fp8_quant: x and gate must be matching 2D CUDA BF16 tensors");
    TORCH_CHECK(x.device() == gate.device(), "rms_norm_gated_fp8_quant: x and gate must share device");
    TORCH_CHECK(x.stride(1) == 1 && gate.stride(1) == 1, "rms_norm_gated_fp8_quant: inner stride must be 1");

    const int64_t M   = x.size(0);
    const int64_t K64 = x.size(1);
    TORCH_CHECK(K64 > 0 && K64 % 128 == 0 && K64 <= std::numeric_limits<int>::max(),
                "rms_norm_gated_fp8_quant: hidden size must be positive and divisible by 128");
    TORCH_CHECK(x.stride(0) % 8 == 0 && gate.stride(0) % 8 == 0
                    && (M == 0
                        || (reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0
                            && reinterpret_cast<std::uintptr_t>(gate.data_ptr()) % 16 == 0)),
                "rms_norm_gated_fp8_quant: x and gate must be 16-byte aligned");

    bool                 shared_weight = true;
    const __nv_bfloat16* w_ptr         = nullptr;
    if (has_norm) {
        TORCH_CHECK(weight.has_value() && weight->is_cuda() && weight->scalar_type() == at::ScalarType::BFloat16
                        && weight->dim() == 1 && weight->stride(0) == 1 && weight->device() == x.device(),
                    "rms_norm_gated_fp8_quant: weight must be contiguous 1D CUDA BF16 on input device");
        TORCH_CHECK(weight->size(0) == 128 || weight->size(0) == K64,
                    "rms_norm_gated_fp8_quant: weight must have size 128 or K");
        TORCH_CHECK(reinterpret_cast<std::uintptr_t>(weight->data_ptr()) % 16 == 0,
                    "rms_norm_gated_fp8_quant: weight must be 16-byte aligned");
        shared_weight = (weight->size(0) == 128);
        w_ptr         = reinterpret_cast<const __nv_bfloat16*>(weight->data_ptr());
    }

    const c10::cuda::CUDAGuard device_guard(x.device());
    const int                  K           = static_cast<int>(K64);
    const int                  ngroups     = K / 128;
    const int                  scale_cols  = (ngroups + 3) / 4;
    const int                  scale_dim   = scale_ue8m0 ? scale_cols : ngroups;
    const int64_t              aligned_M   = (M + 3) / 4 * 4;
    const auto                 scale_dtype = scale_ue8m0 ? at::ScalarType::Int : at::ScalarType::Float;

    at::Tensor y_fp8    = at::empty({M, K}, x.options().dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor scales_s = at::empty({scale_dim, aligned_M}, x.options().dtype(scale_dtype));
    at::Tensor scales   = scales_s.as_strided({M, scale_dim}, {1, M > 0 ? aligned_M : 1});

    if (M > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        if (M <= 130 && ngroups % 4 == 0 && scale_cols <= 65535) {
            auto launch_small = [&](auto hn_tag, auto sw_tag, auto sig_tag, auto scale_tag) {
                constexpr bool HN   = decltype(hn_tag)::value;
                constexpr bool SW   = decltype(sw_tag)::value;
                constexpr bool SIG  = decltype(sig_tag)::value;
                constexpr bool UE8M = decltype(scale_tag)::value;
                dim3           grid(static_cast<unsigned int>(M), static_cast<unsigned int>(scale_cols));
                LAUNCH_KERNEL_WITH_PDL((rms_norm_gated_quant_small_m_kernel<HN, SW, SIG, UE8M>),
                                       grid,
                                       128,
                                       0,
                                       stream,
                                       reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                       reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
                                       w_ptr,
                                       static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr()),
                                       scales_s.data_ptr(),
                                       x.stride(0),
                                       gate.stride(0),
                                       y_fp8.stride(0),
                                       aligned_M,
                                       static_cast<float>(eps),
                                       1e-4f);
            };
            auto dispatch_scale = [&](auto hn_tag, auto sw_tag, auto sig_tag) {
                if (scale_ue8m0) {
                    launch_small(hn_tag, sw_tag, sig_tag, std::true_type{});
                } else {
                    launch_small(hn_tag, sw_tag, sig_tag, std::false_type{});
                }
            };
            auto dispatch_sig = [&](auto hn_tag, auto sw_tag) {
                if (is_sigmoid) {
                    dispatch_scale(hn_tag, sw_tag, std::true_type{});
                } else {
                    dispatch_scale(hn_tag, sw_tag, std::false_type{});
                }
            };
            if (!has_norm) {
                dispatch_sig(std::false_type{}, std::true_type{});
            } else if (shared_weight) {
                dispatch_sig(std::true_type{}, std::true_type{});
            } else {
                dispatch_sig(std::true_type{}, std::false_type{});
            }
        } else {
            const int64_t num_warps = M * scale_cols;
            const bool    has_tail  = (ngroups % 4 != 0);
            auto          launch_warp = [&](auto wtag, auto hn_tag, auto sw_tag, auto sig_tag, auto tail_tag, auto scale_tag) {
                constexpr int  WB     = decltype(wtag)::value;
                constexpr bool HN     = decltype(hn_tag)::value;
                constexpr bool SW     = decltype(sw_tag)::value;
                constexpr bool SIG    = decltype(sig_tag)::value;
                constexpr bool TAIL   = decltype(tail_tag)::value;
                constexpr bool UE8M   = decltype(scale_tag)::value;
                const int64_t  blocks = (num_warps + WB - 1) / WB;
                TORCH_CHECK(blocks <= std::numeric_limits<int>::max(), "grid blocks exceed int32 range");
                LAUNCH_KERNEL_WITH_PDL((rms_norm_gated_quant_warp_kernel<WB, HN, SW, SIG, TAIL, UE8M>),
                                       static_cast<unsigned int>(blocks),
                                       WB * 32,
                                       0,
                                       stream,
                                       reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                       reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
                                       w_ptr,
                                       static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr()),
                                       scales_s.data_ptr(),
                                       num_warps,
                                       x.stride(0),
                                       gate.stride(0),
                                       y_fp8.stride(0),
                                       ngroups,
                                       scale_cols,
                                       aligned_M,
                                       static_cast<float>(eps),
                                       1e-4f);
            };
            auto dispatch_scale = [&](auto wtag, auto hn_tag, auto sw_tag, auto sig_tag, auto tail_tag) {
                if (scale_ue8m0) {
                    launch_warp(wtag, hn_tag, sw_tag, sig_tag, tail_tag, std::true_type{});
                } else {
                    launch_warp(wtag, hn_tag, sw_tag, sig_tag, tail_tag, std::false_type{});
                }
            };
            auto dispatch_tail = [&](auto wtag, auto hn_tag, auto sw_tag, auto sig_tag) {
                if (has_tail) {
                    dispatch_scale(wtag, hn_tag, sw_tag, sig_tag, std::true_type{});
                } else {
                    dispatch_scale(wtag, hn_tag, sw_tag, sig_tag, std::false_type{});
                }
            };
            auto dispatch_sig = [&](auto wtag, auto hn_tag, auto sw_tag) {
                if (is_sigmoid) {
                    dispatch_tail(wtag, hn_tag, sw_tag, std::true_type{});
                } else {
                    dispatch_tail(wtag, hn_tag, sw_tag, std::false_type{});
                }
            };
            auto dispatch_cfg = [&](auto wtag) {
                if (!has_norm) {
                    dispatch_sig(wtag, std::false_type{}, std::true_type{});
                } else if (shared_weight) {
                    dispatch_sig(wtag, std::true_type{}, std::true_type{});
                } else {
                    dispatch_sig(wtag, std::true_type{}, std::false_type{});
                }
            };
            if (num_warps <= 512) {
                dispatch_cfg(std::integral_constant<int, 1>{});
            } else if (num_warps <= 2048) {
                dispatch_cfg(std::integral_constant<int, 2>{});
            } else {
                dispatch_cfg(std::integral_constant<int, 4>{});
            }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {y_fp8, scales};
}

std::tuple<at::Tensor, at::Tensor> rms_norm_gated_ue8m0_quant_cuda(const at::Tensor&                x,
                                                                   const at::Tensor&                gate,
                                                                   const std::optional<at::Tensor>& weight,
                                                                   double                           eps,
                                                                   bool                             has_norm,
                                                                   bool                             is_sigmoid) {
    return rms_norm_gated_fp8_quant_cuda(x, gate, weight, eps, has_norm, is_sigmoid, true);
}

}  // namespace rtp_llm
