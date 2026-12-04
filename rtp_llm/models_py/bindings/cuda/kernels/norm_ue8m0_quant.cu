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

template<int THREADS_PER_SUBWARP, bool IS_MAX>
__device__ __forceinline__ float GroupReduce(float val) {
#pragma unroll
    for (int offset = THREADS_PER_SUBWARP >> 1; offset >= 1; offset >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, val, offset);
        val               = IS_MAX ? fmaxf(val, other) : (val + other);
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

__device__ __forceinline__ float fast_act(float x, bool is_sigmoid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    const float h = 0.5f * x, t = __tanhf(h);
    return is_sigmoid ? fmaf(0.5f, t, 0.5f) : fmaf(h, t, h);
#else
    return __fdividef(is_sigmoid ? 1.0f : x, 1.0f + __expf(-x));
#endif
}

__device__ __forceinline__ void st_global(const int4* ptr, const int4& v) {
    asm volatile("st.global.v4.s32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ int4 ld_global_nc(const int4* ptr) {
    int4 r;
    asm volatile("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ int4 ld_global(const int4* ptr) {
    int4 r;
    asm volatile("ld.global.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ void compute_ue8m0_scale(float absmax, uint32_t& exp_biased, float& inv_scale) {
    const uint32_t s_bits = __float_as_uint(fmaxf(absmax * (1.0f / 448.0f), 1e-10f));
    exp_biased            = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
    exp_biased            = exp_biased < 254u ? exp_biased : 254u;
    inv_scale             = __uint_as_float((254u - exp_biased) << 23);
}

template<bool SCALE_UE8M0>
__device__ __forceinline__ void quantize_and_store_fp8(
    const __nv_bfloat162 y_bf2[8], float local_absmax, float quant_eps, int lane_id, int group_idx, int scale_col,
    int64_t row, int64_t aligned_M, bool valid_group, bool write_packed, c10::Float8_e4m3fn* dst_q, void* output_s) {
    [[maybe_unused]] uint32_t exp_biased = 0u;
    float                     y_scale    = 0.0f;
    if (valid_group) {
        if constexpr (SCALE_UE8M0) {
            compute_ue8m0_scale(local_absmax, exp_biased, y_scale);
        } else {
            const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
            y_scale           = 1.0f / s_inv;
            if (lane_id == 0) static_cast<float*>(output_s)[static_cast<int64_t>(group_idx) * aligned_M + row] = s_inv;
        }
    }
    if constexpr (SCALE_UE8M0) {
        const uint32_t pair   = exp_biased | (__shfl_xor_sync(0xffffffffu, exp_biased, 8) << 8);
        const uint32_t packed = pair | (__shfl_xor_sync(0xffffffffu, pair, 16) << 16);
        if ((threadIdx.x & 31) == 0 && write_packed) {
            static_cast<uint32_t*>(output_s)[static_cast<int64_t>(scale_col) * aligned_M + row] = packed;
        }
    }
    if (valid_group) {
        __nv_fp8x2_storage_t out_fp8x2[8];
        const float2         scale_2 = {y_scale, y_scale};
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            float2 q2    = fmul2_rn(__bfloat1622float2(y_bf2[p]), scale_2);
            q2.x         = fminf(fmaxf(q2.x, -448.0f), 448.0f);
            q2.y         = fminf(fmaxf(q2.y, -448.0f), 448.0f);
            out_fp8x2[p] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
        }
        int4 out_i4;
        std::memcpy(&out_i4, out_fp8x2, sizeof(out_i4));
        st_global(reinterpret_cast<int4*>(dst_q), out_i4);
    }
}

__device__ __forceinline__ uint64_t quantize_f2x4_to_fp8_u64(const float2* y_f2, float inv_scale) {
    __nv_fp8x2_storage_t out_fp8x2[4];
    const float2         scale_2 = {inv_scale, inv_scale};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 q2    = fmul2_rn(y_f2[p], scale_2);
        q2.x         = fminf(fmaxf(q2.x, -448.0f), 448.0f);
        q2.y         = fminf(fmaxf(q2.y, -448.0f), 448.0f);
        out_fp8x2[p] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
    uint64_t out_u64;
    std::memcpy(&out_u64, out_fp8x2, sizeof(out_u64));
    return out_u64;
}

template<bool HAS_SHARED_GATE, bool HAS_RESIDUAL, bool RETURN_BF16, bool FULL_WARPS, bool SCALE_UE8M0 = true>
__global__ void __launch_bounds__(512) rms_res_norm_ue8m0_quant_kernel(
    const __nv_bfloat16* __restrict__ hidden_states, const __nv_bfloat16* __restrict__ shared_expert,
    const __nv_bfloat16* __restrict__ shared_gate, __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight, c10::Float8_e4m3fn* __restrict__ output_q, void* __restrict__ output_s,
    __nv_bfloat16* __restrict__ output_bf16, int64_t stride_h_row, int64_t stride_sh_row, int64_t stride_g_row,
    int64_t stride_r_row, int64_t stride_q_row, int64_t stride_bf16_row, int64_t aligned_M, float inv_K, int ngroups,
    int scale_cols, float eps, float quant_eps) {
    static_assert(!HAS_SHARED_GATE || (HAS_RESIDUAL && SCALE_UE8M0));
    constexpr bool kHasResOrShared = HAS_SHARED_GATE || HAS_RESIDUAL;
    const int64_t  row             = blockIdx.x;
    const int      warps_per_block = blockDim.x >> 5, warp_idx = threadIdx.x >> 5, lane_in_warp = threadIdx.x & 31;
    const int      lane_id         = lane_in_warp & 7, group_idx = warp_idx * 4 + (lane_in_warp >> 3);
    const bool     valid_group     = FULL_WARPS ? true : (group_idx < ngroups);
    const int64_t  col_off         = static_cast<int64_t>(group_idx) * 128 + lane_id * 16;

    float2         res_f2[kHasResOrShared ? 8 : 1];
    __nv_bfloat162 res_bf2_buf[kHasResOrShared ? 1 : 8];
    float          sum0 = 0.0f, sum1 = 0.0f;
    pdl_grid_dependency_sync();
    const float sig_g = HAS_SHARED_GATE ? fast_act(__bfloat162float(shared_gate[row * stride_g_row]), true) : 0.0f;

    if (valid_group) {
        const int4* h_ptr   = reinterpret_cast<const int4*>(hidden_states + row * stride_h_row + col_off);
        int4*       r_ptr   = reinterpret_cast<int4*>(residual + row * stride_r_row + col_off);
        const int4  h_i4[2] = {ld_global_nc(h_ptr), ld_global_nc(h_ptr + 1)};
        __nv_bfloat162 h_bf2[8];
        std::memcpy(h_bf2, h_i4, sizeof(h_bf2));

        if constexpr (kHasResOrShared) {
            __nv_bfloat162 sh_bf2[HAS_SHARED_GATE ? 8 : 1];
            if constexpr (HAS_SHARED_GATE) {
                const int4* sh_ptr   = reinterpret_cast<const int4*>(shared_expert + row * stride_sh_row + col_off);
                const int4  sh_i4[2] = {ld_global_nc(sh_ptr), ld_global_nc(sh_ptr + 1)};
                std::memcpy(sh_bf2, sh_i4, sizeof(sh_bf2));
            }
            const int4     r_i4[2] = {ld_global(r_ptr), ld_global(r_ptr + 1)};
            __nv_bfloat162 r_bf2[8], res_bf2[8];
            std::memcpy(r_bf2, r_i4, sizeof(r_bf2));
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float2 h2 = __bfloat1622float2(h_bf2[p]), r2 = __bfloat1622float2(r_bf2[p]);
                float2       lhs = h2;
                if constexpr (HAS_SHARED_GATE) {
                    const float2 sh2 = __bfloat1622float2(sh_bf2[p]);
                    lhs = __bfloat1622float2(
                        __float22bfloat162_rn(make_float2(fmaf(sig_g, sh2.x, h2.x), fmaf(sig_g, sh2.y, h2.y))));
                }
                res_f2[p]  = make_float2(lhs.x + r2.x, lhs.y + r2.y);
                sum0       = fmaf(res_f2[p].x, res_f2[p].x, sum0);
                sum1       = fmaf(res_f2[p].y, res_f2[p].y, sum1);
                res_bf2[p] = __float22bfloat162_rn(res_f2[p]);
            }
            int4 out_r[2];
            std::memcpy(out_r, res_bf2, sizeof(out_r));
            st_global(r_ptr, out_r[0]); st_global(r_ptr + 1, out_r[1]);
        } else {
            st_global(r_ptr, h_i4[0]); st_global(r_ptr + 1, h_i4[1]);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                res_bf2_buf[p]  = h_bf2[p];
                const float2 h2 = __bfloat1622float2(h_bf2[p]);
                sum0 = fmaf(h2.x, h2.x, sum0); sum1 = fmaf(h2.y, h2.y, sum1);
            }
        }
    }

    const float sum_sq = GroupReduce<32, false>(sum0 + sum1);
    __shared__ float smem_reduce[16];
    if (lane_in_warp == 0) smem_reduce[warp_idx] = sum_sq;
    __syncthreads();
    const float total_sq = GroupReduce<32, false>((lane_in_warp < warps_per_block) ? smem_reduce[lane_in_warp] : 0.0f);
    const float rstd     = rsqrtf(fmaf(total_sq, inv_K, eps));

    __nv_bfloat162 y_bf2[8];
    float          local_absmax = quant_eps;
    if (valid_group) {
        const int4*    w_ptr   = reinterpret_cast<const int4*>(weight + col_off);
        const int4     w_i4[2] = {ld_global_nc(w_ptr), ld_global_nc(w_ptr + 1)};
        __nv_bfloat162 w_bf2[8];
        std::memcpy(w_bf2, w_i4, sizeof(w_bf2));
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2         rv  = kHasResOrShared ? res_f2[p] : __bfloat1622float2(res_bf2_buf[p]);
            const float2         w2  = __bfloat1622float2(w_bf2[p]);
            const __nv_bfloat162 ybf = __float22bfloat162_rn(make_float2(rv.x * rstd * w2.x, rv.y * rstd * w2.y));
            y_bf2[p]        = ybf;
            const float2 yf = __bfloat1622float2(ybf);
            local_absmax    = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
        }
        if constexpr (RETURN_BF16) {
            int4 out_bf16_i4[2];
            std::memcpy(out_bf16_i4, y_bf2, sizeof(out_bf16_i4));
            int4* yb_ptr = reinterpret_cast<int4*>(output_bf16 + row * stride_bf16_row + col_off);
            st_global(yb_ptr, out_bf16_i4[0]); st_global(yb_ptr + 1, out_bf16_i4[1]);
        }
    }
    local_absmax = GroupReduce<8, true>(local_absmax);
    quantize_and_store_fp8<SCALE_UE8M0>(
        y_bf2, local_absmax, quant_eps, lane_id, group_idx, warp_idx, row, aligned_M, valid_group,
        FULL_WARPS || warp_idx < scale_cols, output_q + row * stride_q_row + col_off, output_s);
    pdl_trigger_launch_completion();
}

template<bool LARGE_BLOCK, bool HAS_SHARED_GATE, bool HAS_RESIDUAL, bool RETURN_BF16, bool SCALE_UE8M0 = true>
__global__ void __launch_bounds__(LARGE_BLOCK ? 1024 : 512) rms_res_norm_ue8m0_quant_2w_kernel(
    const __nv_bfloat16* __restrict__ hidden_states, const __nv_bfloat16* __restrict__ shared_expert,
    const __nv_bfloat16* __restrict__ shared_gate, __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight, c10::Float8_e4m3fn* __restrict__ output_q, void* __restrict__ output_s,
    __nv_bfloat16* __restrict__ output_bf16, int64_t stride_h_row, int64_t stride_sh_row, int64_t stride_g_row,
    int64_t stride_r_row, int64_t stride_q_row, int64_t stride_bf16_row, int64_t aligned_M, float inv_K, float eps,
    float quant_eps) {
    static_assert(!HAS_SHARED_GATE || (HAS_RESIDUAL && SCALE_UE8M0));
    constexpr bool kHasResOrShared = HAS_SHARED_GATE || HAS_RESIDUAL;
    const int64_t  row             = blockIdx.x;
    const int      warps_per_block = blockDim.x >> 5, warp_idx = threadIdx.x >> 5, lane_in_warp = threadIdx.x & 31;
    const int      lane_in_16      = lane_in_warp & 15, group_idx = warp_idx * 2 + (lane_in_warp >> 4);
    const int64_t  col_off         = static_cast<int64_t>(group_idx) * 128 + lane_in_16 * 8;

    const int4* h_ptr = reinterpret_cast<const int4*>(hidden_states + row * stride_h_row + col_off);
    int4*       r_ptr = reinterpret_cast<int4*>(residual + row * stride_r_row + col_off);
    const int4* w_ptr = reinterpret_cast<const int4*>(weight + col_off);
    pdl_grid_dependency_sync();
    const float sig_g = HAS_SHARED_GATE ? fast_act(__bfloat162float(shared_gate[row * stride_g_row]), true) : 0.0f;

    const int4 h_i4 = ld_global_nc(h_ptr), w_i4 = ld_global_nc(w_ptr);
    __nv_bfloat162 h_bf2[4], w_bf2[4];
    std::memcpy(h_bf2, &h_i4, sizeof(h_bf2)); std::memcpy(w_bf2, &w_i4, sizeof(w_bf2));

    float2 res_f2[4];
    float  s0 = 0.0f, s1 = 0.0f;
    if constexpr (kHasResOrShared) {
        __nv_bfloat162 sh_bf2[HAS_SHARED_GATE ? 4 : 1];
        if constexpr (HAS_SHARED_GATE) {
            const int4 sh_i4 = ld_global_nc(reinterpret_cast<const int4*>(shared_expert + row * stride_sh_row + col_off));
            std::memcpy(sh_bf2, &sh_i4, sizeof(sh_bf2));
        }
        const int4     r_i4 = ld_global(r_ptr);
        __nv_bfloat162 r_bf2[4], res_bf2[4];
        std::memcpy(r_bf2, &r_i4, sizeof(r_bf2));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 h2 = __bfloat1622float2(h_bf2[p]), r2 = __bfloat1622float2(r_bf2[p]);
            float2       lhs = h2;
            if constexpr (HAS_SHARED_GATE) {
                const float2 sh2 = __bfloat1622float2(sh_bf2[p]);
                lhs = __bfloat1622float2(
                    __float22bfloat162_rn(make_float2(fmaf(sig_g, sh2.x, h2.x), fmaf(sig_g, sh2.y, h2.y))));
            }
            res_f2[p]  = make_float2(lhs.x + r2.x, lhs.y + r2.y);
            res_bf2[p] = __float22bfloat162_rn(res_f2[p]);
            s0 = fmaf(res_f2[p].x, res_f2[p].x, s0); s1 = fmaf(res_f2[p].y, res_f2[p].y, s1);
        }
        int4 out_r; std::memcpy(&out_r, res_bf2, sizeof(out_r)); st_global(r_ptr, out_r);
    } else {
        st_global(r_ptr, h_i4);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            res_f2[p] = __bfloat1622float2(h_bf2[p]);
            s0 = fmaf(res_f2[p].x, res_f2[p].x, s0); s1 = fmaf(res_f2[p].y, res_f2[p].y, s1);
        }
    }

    const float sum_sq = GroupReduce<32, false>(s0 + s1);
    __shared__ float smem_reduce[LARGE_BLOCK ? 32 : 16];
    if (lane_in_warp == 0) smem_reduce[warp_idx] = sum_sq;
    __syncthreads();
    const float total_sq = GroupReduce<32, false>((lane_in_warp < warps_per_block) ? smem_reduce[lane_in_warp] : 0.0f);
    const float rstd     = rsqrtf(fmaf(total_sq, inv_K, eps));

    float2         y_f2[4];
    __nv_bfloat162 y_bf2[4];
    float          local_absmax = quant_eps;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2         w2  = __bfloat1622float2(w_bf2[p]);
        const __nv_bfloat162 ybf = __float22bfloat162_rn(make_float2(res_f2[p].x * rstd * w2.x, res_f2[p].y * rstd * w2.y));
        if constexpr (RETURN_BF16) y_bf2[p] = ybf;
        y_f2[p]      = __bfloat1622float2(ybf);
        local_absmax = fmaxf(local_absmax, fmaxf(fabsf(y_f2[p].x), fabsf(y_f2[p].y)));
    }
    if constexpr (RETURN_BF16) {
        int4 out_bf16_i4; std::memcpy(&out_bf16_i4, y_bf2, sizeof(out_bf16_i4));
        st_global(reinterpret_cast<int4*>(output_bf16 + row * stride_bf16_row + col_off), out_bf16_i4);
    }

    local_absmax                         = GroupReduce<16, true>(local_absmax);
    [[maybe_unused]] uint32_t exp_biased = 0u;
    float                     y_scale    = 0.0f;
    if constexpr (SCALE_UE8M0) {
        compute_ue8m0_scale(local_absmax, exp_biased, y_scale);
        if (lane_in_16 == 0) {
            reinterpret_cast<uint8_t*>(static_cast<uint32_t*>(output_s) + static_cast<int64_t>(group_idx >> 2) * aligned_M
                                         + row)[group_idx & 3] = static_cast<uint8_t>(exp_biased);
        }
    } else {
        const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
        y_scale           = 1.0f / s_inv;
        if (lane_in_16 == 0) static_cast<float*>(output_s)[static_cast<int64_t>(group_idx) * aligned_M + row] = s_inv;
    }
    *reinterpret_cast<uint64_t*>(output_q + row * stride_q_row + col_off) = quantize_f2x4_to_fp8_u64(y_f2, y_scale);
    pdl_trigger_launch_completion();
}

template<bool HAS_NORM, bool SHARED_WEIGHT, bool IS_SIGMOID, bool SCALE_UE8M0 = true>
__global__ void __launch_bounds__(128) rms_norm_gated_ue8m0_quant_small_m_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ weight,
    c10::Float8_e4m3fn* __restrict__ output_q, void* __restrict__ output_s, int64_t stride_x_row, int64_t stride_z_row,
    int64_t stride_q_row, int64_t aligned_M, float eps, float quant_eps) {
    const int64_t row = blockIdx.x, scale_col = blockIdx.y;
    const int     warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, group_idx = scale_col * 4 + warp_id;
    const int64_t col_off = static_cast<int64_t>(group_idx) * 128 + lane * 4;
    pdl_grid_dependency_sync();

    const uint64_t x_u64 = *reinterpret_cast<const uint64_t*>(x + row * stride_x_row + col_off);
    const uint64_t z_u64 = *reinterpret_cast<const uint64_t*>(z + row * stride_z_row + col_off);
    const uint64_t w_u64 = HAS_NORM
                               ? *reinterpret_cast<const uint64_t*>(weight + (SHARED_WEIGHT ? static_cast<int64_t>(lane) * 4 : col_off))
                               : 0ull;
    __nv_bfloat162 x_bf2[2], z_bf2[2], w_bf2[2], y_bf2[2];
    std::memcpy(x_bf2, &x_u64, sizeof(x_bf2)); std::memcpy(z_bf2, &z_u64, sizeof(z_bf2));
    if constexpr (HAS_NORM) std::memcpy(w_bf2, &w_u64, sizeof(w_bf2));
    float local_absmax = quant_eps, rstd = 1.0f;

    if constexpr (HAS_NORM) {
        const float2 x0 = __bfloat1622float2(x_bf2[0]), x1 = __bfloat1622float2(x_bf2[1]);
        const float sum_sq = GroupReduce<32, false>(x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y);
        rstd               = rsqrtf(fmaf(sum_sq, 1.0f / 128.0f, eps));
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float2 x2 = __bfloat1622float2(x_bf2[p]), z2 = __bfloat1622float2(z_bf2[p]);
        const float  act0 = fast_act(z2.x, IS_SIGMOID), act1 = fast_act(z2.y, IS_SIGMOID);
        __nv_bfloat162 ybf;
        if constexpr (HAS_NORM) {
            const float2 w2 = __bfloat1622float2(w_bf2[p]);
            ybf = __float22bfloat162_rn(make_float2((x2.x * rstd * w2.x) * act0, (x2.y * rstd * w2.y) * act1));
        } else {
            const float2 act_f2 = __bfloat1622float2(__float22bfloat162_rn(make_float2(act0, act1)));
            ybf                 = __float22bfloat162_rn(make_float2(x2.x * act_f2.x, x2.y * act_f2.y));
        }
        y_bf2[p]        = ybf;
        const float2 yf = __bfloat1622float2(ybf);
        local_absmax    = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
    }

    local_absmax                         = GroupReduce<32, true>(local_absmax);
    [[maybe_unused]] uint32_t exp_biased = 0u;
    float                     y_scale    = 0.0f;
    if constexpr (SCALE_UE8M0) {
        compute_ue8m0_scale(local_absmax, exp_biased, y_scale);
    } else {
        const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
        y_scale           = 1.0f / s_inv;
        if (lane == 0) static_cast<float*>(output_s)[static_cast<int64_t>(group_idx) * aligned_M + row] = s_inv;
    }

    __nv_fp8x2_storage_t out_fp8x2[2];
    const float2         y_scale_2 = {y_scale, y_scale};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        float2 q2    = fmul2_rn(__bfloat1622float2(y_bf2[p]), y_scale_2);
        q2.x         = fminf(fmaxf(q2.x, -448.0f), 448.0f);
        q2.y         = fminf(fmaxf(q2.y, -448.0f), 448.0f);
        out_fp8x2[p] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
    uint32_t out_u32;
    std::memcpy(&out_u32, out_fp8x2, sizeof(out_u32));
    *reinterpret_cast<uint32_t*>(output_q + row * stride_q_row + col_off) = out_u32;

    if constexpr (SCALE_UE8M0) {
        __shared__ uint8_t s_exp[4];
        if (lane == 0) s_exp[warp_id] = static_cast<uint8_t>(exp_biased);
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t packed;
            std::memcpy(&packed, s_exp, sizeof(packed));
            static_cast<uint32_t*>(output_s)[static_cast<int64_t>(scale_col) * aligned_M + row] = packed;
        }
    }
    pdl_trigger_launch_completion();
}

template<int WARPS_PER_BLOCK, bool HAS_NORM, bool SHARED_WEIGHT, bool IS_SIGMOID, bool TAIL_CHECK, bool SCALE_UE8M0 = true>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32,
                                  HAS_NORM ? ((WARPS_PER_BLOCK >= 4) ? (1536 / (WARPS_PER_BLOCK * 32)) : 1) :
                                             ((WARPS_PER_BLOCK >= 4) ? (2048 / (WARPS_PER_BLOCK * 32)) : 1))
    rms_norm_gated_ue8m0_quant_warp_kernel(
        const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ weight,
        c10::Float8_e4m3fn* __restrict__ output_q, void* __restrict__ output_s, int64_t M, int64_t stride_x_row,
        int64_t stride_z_row, int64_t stride_q_row, int ngroups, int64_t aligned_M, float eps, float quant_eps) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + (threadIdx.x >> 5);
    if (row >= M) return;
    const int     lane_in_warp = threadIdx.x & 31, lane_id = lane_in_warp & 7, scale_col = static_cast<int>(blockIdx.y);
    const int     group_idx = scale_col * 4 + (lane_in_warp >> 3);
    const bool    valid_group = TAIL_CHECK ? (group_idx < ngroups) : true;
    const int64_t col_off     = static_cast<int64_t>(group_idx) * 128 + lane_id * 16;

    __nv_bfloat162 buf_bf2[8];
    pdl_grid_dependency_sync();
    float local_absmax = quant_eps;

    if (valid_group) {
        const int4* x_ptr   = reinterpret_cast<const int4*>(x + row * stride_x_row + col_off);
        const int4* z_ptr   = reinterpret_cast<const int4*>(z + row * stride_z_row + col_off);
        const int4  x_i4[2] = {ld_global_nc(x_ptr), ld_global_nc(x_ptr + 1)};
        const int4  z_i4[2] = {ld_global_nc(z_ptr), ld_global_nc(z_ptr + 1)};
        __nv_bfloat162 x_bf2[8], z_bf2[8], w_bf2[HAS_NORM ? 8 : 1];
        std::memcpy(x_bf2, x_i4, sizeof(x_bf2)); std::memcpy(z_bf2, z_i4, sizeof(z_bf2));

        float rstd = 1.0f;
        if constexpr (HAS_NORM) {
            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float2 x2 = __bfloat1622float2(x_bf2[p]);
                sum0 = fmaf(x2.x, x2.x, sum0); sum1 = fmaf(x2.y, x2.y, sum1);
            }
            rstd               = rsqrtf(fmaf(GroupReduce<8, false>(sum0 + sum1), 1.0f / 128.0f, eps));
            const int4* wptr   = reinterpret_cast<const int4*>(weight + (SHARED_WEIGHT ? static_cast<int64_t>(lane_id << 4) : col_off));
            const int4  wi[2]  = {ld_global_nc(wptr), ld_global_nc(wptr + 1)};
            std::memcpy(w_bf2, wi, sizeof(w_bf2));
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 x2 = __bfloat1622float2(x_bf2[p]), z2 = __bfloat1622float2(z_bf2[p]);
            const float  act0 = fast_act(z2.x, IS_SIGMOID), act1 = fast_act(z2.y, IS_SIGMOID);
            __nv_bfloat162 ybf;
            if constexpr (HAS_NORM) {
                const float2 w2 = __bfloat1622float2(w_bf2[p]);
                ybf = __float22bfloat162_rn(make_float2((x2.x * rstd * w2.x) * act0, (x2.y * rstd * w2.y) * act1));
            } else {
                const float2 act_f2 = __bfloat1622float2(__float22bfloat162_rn(make_float2(act0, act1)));
                ybf                 = __float22bfloat162_rn(make_float2(x2.x * act_f2.x, x2.y * act_f2.y));
            }
            buf_bf2[p]      = ybf;
            const float2 yf = __bfloat1622float2(ybf);
            local_absmax    = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
        }
    }
    local_absmax = GroupReduce<8, true>(local_absmax);
    quantize_and_store_fp8<SCALE_UE8M0>(
        buf_bf2, local_absmax, quant_eps, lane_id, group_idx, scale_col, row, aligned_M, valid_group, true,
        output_q + row * stride_q_row + col_off, output_s);
    pdl_trigger_launch_completion();
}

template<typename Fn>
void dispatch_bool(bool v, Fn&& fn) { v ? fn(std::true_type{}) : fn(std::false_type{}); }

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> rms_res_norm_quant_impl(
    const at::Tensor& hidden_states, const std::optional<at::Tensor>& residual, const at::Tensor& weight, double eps,
    bool return_bf16, bool scale_ue8m0, const std::optional<at::Tensor>& mega_fp8,
    const std::optional<at::Tensor>& mega_sf, const std::optional<at::Tensor>& shared_expert,
    const std::optional<at::Tensor>& shared_gate) {
    CHECK_CUDA(hidden_states); CHECK_CUDA(weight);
    TORCH_CHECK(!mega_fp8.has_value() && !mega_sf.has_value(), "rms_res_norm_quant: mega_fp8/mega_sf prepack is not enabled");
    const int64_t M = hidden_states.size(0), K64 = hidden_states.size(1);
    TORCH_CHECK(hidden_states.scalar_type() == at::ScalarType::BFloat16 && hidden_states.dim() == 2
                    && weight.scalar_type() == at::ScalarType::BFloat16 && weight.dim() == 1
                    && hidden_states.device() == weight.device() && K64 > 0 && K64 % 128 == 0 && K64 <= 8192
                    && weight.size(0) == K64 && hidden_states.stride(1) == 1 && weight.stride(0) == 1
                    && hidden_states.stride(0) % 8 == 0
                    && (M == 0 || reinterpret_cast<std::uintptr_t>(hidden_states.data_ptr()) % 16 == 0)
                    && reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 16 == 0,
                "rms_res_norm_quant: invalid hidden_states or weight");
    if (residual.has_value()) {
        CHECK_CUDA((*residual));
        TORCH_CHECK(residual->scalar_type() == at::ScalarType::BFloat16 && residual->sizes() == hidden_states.sizes()
                        && residual->device() == hidden_states.device() && residual->stride(1) == 1
                        && residual->stride(0) % 8 == 0
                        && (M == 0 || reinterpret_cast<std::uintptr_t>(residual->data_ptr()) % 16 == 0),
                    "rms_res_norm_quant: invalid residual");
    }
    TORCH_CHECK(shared_expert.has_value() == shared_gate.has_value(), "shared_expert and shared_gate mismatch");
    const bool has_shared_gate = shared_expert.has_value();
    if (has_shared_gate) {
        CHECK_CUDA((*shared_expert)); CHECK_CUDA((*shared_gate));
        TORCH_CHECK(residual.has_value() && scale_ue8m0 && shared_expert->device() == hidden_states.device()
                        && shared_gate->device() == hidden_states.device()
                        && shared_expert->scalar_type() == at::ScalarType::BFloat16
                        && shared_expert->sizes() == hidden_states.sizes() && shared_expert->stride(1) == 1
                        && shared_expert->stride(0) % 8 == 0
                        && (M == 0 || reinterpret_cast<std::uintptr_t>(shared_expert->data_ptr()) % 16 == 0)
                        && shared_gate->scalar_type() == at::ScalarType::BFloat16
                        && ((shared_gate->dim() == 2 && shared_gate->size(0) == M && shared_gate->size(1) == 1)
                            || (shared_gate->dim() == 1 && shared_gate->size(0) == M))
                        && shared_gate->stride(shared_gate->dim() - 1) == 1,
                    "rms_res_norm_quant: invalid shared_expert or shared_gate");
    }

    const c10::cuda::CUDAGuard device_guard(hidden_states.device());
    const int K = static_cast<int>(K64), ngroups = K / 128, scale_cols = (ngroups + 3) / 4;
    const int scale_dim = scale_ue8m0 ? scale_cols : ngroups;
    const int64_t aligned_M = (M + 3) / 4 * 4;
    at::Tensor y_fp8    = at::empty({M, K}, hidden_states.options().dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor scales_s = at::empty({scale_dim, aligned_M},
                                    hidden_states.options().dtype(scale_ue8m0 ? at::ScalarType::Int : at::ScalarType::Float));
    at::Tensor scales   = scales_s.as_strided({M, scale_dim}, {1, M > 0 ? aligned_M : 1});
    at::Tensor r_out    = residual.has_value() ? *residual : at::empty({M, K}, hidden_states.options());
    std::optional<at::Tensor> y_bf16 = return_bf16 ? std::make_optional(at::empty({M, K}, hidden_states.options())) : std::nullopt;

    if (M > 0) {
        TORCH_CHECK(M <= std::numeric_limits<unsigned int>::max(), "M exceeds CUDA gridIdx.x");
        cudaStream_t         stream    = at::cuda::getCurrentCUDAStream();
        const __nv_bfloat16* sh_ptr    = has_shared_gate ? reinterpret_cast<const __nv_bfloat16*>(shared_expert->data_ptr()) : nullptr;
        const __nv_bfloat16* sg_ptr    = has_shared_gate ? reinterpret_cast<const __nv_bfloat16*>(shared_gate->data_ptr()) : nullptr;
        const int64_t        sh_stride = has_shared_gate ? shared_expert->stride(0) : 0;
        const int64_t        sg_stride = has_shared_gate ? shared_gate->stride(0) : 0;
        __nv_bfloat16*       yb_ptr    = y_bf16.has_value() ? reinterpret_cast<__nv_bfloat16*>(y_bf16->data_ptr()) : nullptr;
        const int64_t        yb_stride = y_bf16.has_value() ? y_bf16->stride(0) : 0;
        const bool           prefer_2w = (M <= 160), eligible_full = (ngroups % 4 == 0) && (scale_cols >= 1 && scale_cols <= 16);
        const int            fallback_wb = (scale_cols <= 4) ? 4 : ((scale_cols <= 8) ? 8 : 16);

        dispatch_bool(has_shared_gate, [&](auto hsg_t) {
            dispatch_bool(residual.has_value(), [&](auto hr_t) {
                dispatch_bool(return_bf16, [&](auto rb_t) {
                    dispatch_bool(scale_ue8m0, [&](auto ue8m_t) {
                        constexpr bool HSG = decltype(hsg_t)::value, HR = decltype(hr_t)::value;
                        constexpr bool RB = decltype(rb_t)::value, UE8M = decltype(ue8m_t)::value;
                        if constexpr (!HSG || (HR && UE8M)) {
                            if (eligible_full && prefer_2w) {
                                dispatch_bool(scale_cols > 8, [&](auto lb_t) {
                                    LAUNCH_KERNEL_WITH_PDL(
                                        (rms_res_norm_ue8m0_quant_2w_kernel<decltype(lb_t)::value, HSG, HR, RB, UE8M>),
                                        static_cast<unsigned int>(M), scale_cols * 64, 0, stream,
                                        reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()), sh_ptr, sg_ptr,
                                        reinterpret_cast<__nv_bfloat16*>(r_out.data_ptr()),
                                        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
                                        static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr()), scales_s.data_ptr(), yb_ptr,
                                        hidden_states.stride(0), sh_stride, sg_stride, r_out.stride(0), y_fp8.stride(0),
                                        yb_stride, aligned_M, 1.0f / static_cast<float>(K), static_cast<float>(eps), 1e-4f);
                                });
                            } else {
                                dispatch_bool(eligible_full, [&](auto fw_t) {
                                    LAUNCH_KERNEL_WITH_PDL(
                                        (rms_res_norm_ue8m0_quant_kernel<HSG, HR, RB, decltype(fw_t)::value, UE8M>),
                                        static_cast<unsigned int>(M), (eligible_full ? scale_cols : fallback_wb) * 32, 0, stream,
                                        reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()), sh_ptr, sg_ptr,
                                        reinterpret_cast<__nv_bfloat16*>(r_out.data_ptr()),
                                        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
                                        static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr()), scales_s.data_ptr(), yb_ptr,
                                        hidden_states.stride(0), sh_stride, sg_stride, r_out.stride(0), y_fp8.stride(0),
                                        yb_stride, aligned_M, 1.0f / static_cast<float>(K), ngroups, scale_cols,
                                        static_cast<float>(eps), 1e-4f);
                                });
                            }
                        }
                    });
                });
            });
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {y_fp8, scales, y_bf16, r_out};
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> rms_res_norm_fp8_quant_cuda(
    const at::Tensor& hidden_states, const std::optional<at::Tensor>& residual, const at::Tensor& weight, double eps,
    bool return_bf16, bool scale_ue8m0) {
    return rms_res_norm_quant_impl(hidden_states, residual, weight, eps, return_bf16, scale_ue8m0, std::nullopt,
                                   std::nullopt, std::nullopt, std::nullopt);
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> rms_res_norm_ue8m0_quant_cuda(
    const at::Tensor& hidden_states, const std::optional<at::Tensor>& residual, const at::Tensor& weight, double eps,
    bool return_bf16, const std::optional<at::Tensor>& mega_fp8, const std::optional<at::Tensor>& mega_sf,
    const std::optional<at::Tensor>& shared_expert, const std::optional<at::Tensor>& shared_gate) {
    return rms_res_norm_quant_impl(hidden_states, residual, weight, eps, return_bf16, true, mega_fp8, mega_sf,
                                   shared_expert, shared_gate);
}

std::tuple<at::Tensor, at::Tensor> rms_norm_gated_fp8_quant_cuda(
    const at::Tensor& x, const at::Tensor& gate, const std::optional<at::Tensor>& weight, double eps, bool has_norm,
    bool is_sigmoid, bool scale_ue8m0) {
    CHECK_CUDA(x); CHECK_CUDA(gate);
    const int64_t M = x.size(0), K64 = x.size(1);
    TORCH_CHECK(x.scalar_type() == at::ScalarType::BFloat16 && x.dim() == 2
                    && gate.scalar_type() == at::ScalarType::BFloat16 && gate.sizes() == x.sizes()
                    && x.device() == gate.device() && x.stride(1) == 1 && gate.stride(1) == 1 && K64 > 0
                    && K64 % 128 == 0 && K64 <= std::numeric_limits<int>::max() && x.stride(0) % 8 == 0
                    && gate.stride(0) % 8 == 0
                    && (M == 0 || (reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0
                                    && reinterpret_cast<std::uintptr_t>(gate.data_ptr()) % 16 == 0)),
                "rms_norm_gated_fp8_quant: invalid input shape, dtype, stride, or alignment");
    bool                 shared_weight = true;
    const __nv_bfloat16* w_ptr         = nullptr;
    if (has_norm) {
        TORCH_CHECK(weight.has_value() && weight->is_cuda() && weight->scalar_type() == at::ScalarType::BFloat16
                        && weight->dim() == 1 && weight->stride(0) == 1 && weight->device() == x.device()
                        && (weight->size(0) == 128 || weight->size(0) == K64)
                        && reinterpret_cast<std::uintptr_t>(weight->data_ptr()) % 16 == 0,
                    "rms_norm_gated_fp8_quant: invalid weight");
        shared_weight = (weight->size(0) == 128);
        w_ptr         = reinterpret_cast<const __nv_bfloat16*>(weight->data_ptr());
    }

    const c10::cuda::CUDAGuard device_guard(x.device());
    const int K = static_cast<int>(K64), ngroups = K / 128, scale_cols = (ngroups + 3) / 4;
    const int scale_dim = scale_ue8m0 ? scale_cols : ngroups;
    const int64_t aligned_M = (M + 3) / 4 * 4;
    at::Tensor y_fp8    = at::empty({M, K}, x.options().dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor scales_s = at::empty({scale_dim, aligned_M},
                                    x.options().dtype(scale_ue8m0 ? at::ScalarType::Int : at::ScalarType::Float));
    at::Tensor scales   = scales_s.as_strided({M, scale_dim}, {1, M > 0 ? aligned_M : 1});

    if (M > 0) {
        TORCH_CHECK(M <= std::numeric_limits<unsigned int>::max() && scale_cols <= 65535, "grid dims exceeded");
        cudaStream_t  stream = at::cuda::getCurrentCUDAStream();
        const int64_t num_warps = M * scale_cols;
        dispatch_bool(has_norm, [&](auto hn_t) {
            dispatch_bool(!has_norm || shared_weight, [&](auto sw_t) {
                dispatch_bool(is_sigmoid, [&](auto sig_t) {
                    dispatch_bool(scale_ue8m0, [&](auto ue8m_t) {
                        constexpr bool HN = decltype(hn_t)::value, SW = decltype(sw_t)::value,
                                       SIG = decltype(sig_t)::value, UE8M = decltype(ue8m_t)::value;
                        if (M <= 65535 && ngroups % 4 == 0 && (M <= 130 || num_warps <= 4096)) {
                            LAUNCH_KERNEL_WITH_PDL(
                                (rms_norm_gated_ue8m0_quant_small_m_kernel<HN, SW, SIG, UE8M>),
                                dim3(static_cast<unsigned int>(M), static_cast<unsigned int>(scale_cols)), 128, 0,
                                stream, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), w_ptr,
                                static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr()), scales_s.data_ptr(), x.stride(0),
                                gate.stride(0), y_fp8.stride(0), aligned_M, static_cast<float>(eps), 1e-4f);
                        } else {
                            dispatch_bool(ngroups % 4 != 0, [&](auto tail_t) {
                                auto launch_warp = [&](auto w_t) {
                                    constexpr int WB = decltype(w_t)::value;
                                    const int64_t row_blocks = (M + WB - 1) / WB;
                                    TORCH_CHECK(row_blocks <= std::numeric_limits<unsigned int>::max(), "gridIdx.x exceeded");
                                    LAUNCH_KERNEL_WITH_PDL(
                                        (rms_norm_gated_ue8m0_quant_warp_kernel<WB, HN, SW, SIG, decltype(tail_t)::value, UE8M>),
                                        dim3(static_cast<unsigned int>(row_blocks), static_cast<unsigned int>(scale_cols)),
                                        WB * 32, 0, stream, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), w_ptr,
                                        static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr()), scales_s.data_ptr(), M,
                                        x.stride(0), gate.stride(0), y_fp8.stride(0), ngroups, aligned_M,
                                        static_cast<float>(eps), 1e-4f);
                                };
                                if (num_warps <= 512) launch_warp(std::integral_constant<int, 1>{});
                                else if (num_warps <= 2048) launch_warp(std::integral_constant<int, 2>{});
                                else if (num_warps <= 16384) launch_warp(std::integral_constant<int, 4>{});
                                else launch_warp(std::integral_constant<int, 8>{});
                            });
                        }
                    });
                });
            });
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {y_fp8, scales};
}

std::tuple<at::Tensor, at::Tensor> rms_norm_gated_ue8m0_quant_cuda(
    const at::Tensor& x, const at::Tensor& gate, const std::optional<at::Tensor>& weight, double eps, bool has_norm,
    bool is_sigmoid) {
    return rms_norm_gated_fp8_quant_cuda(x, gate, weight, eps, has_norm, is_sigmoid, true);
}

}  // namespace rtp_llm
