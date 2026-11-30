#include "rtp_llm/models_py/bindings/cuda/kernels/nvfp4_fused_quant.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "rtp_llm/models_py/bindings/cuda/kernels/nvfp4_quant.cuh"
#include "rtp_llm/models_py/bindings/cuda/kernels/util.h"

namespace rtp_llm {
namespace {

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

__device__ __forceinline__ void st_global(int4* ptr, const int4& value) {
    asm volatile(
        "st.global.v4.s32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w));
}

template<class Type>
__device__ __forceinline__ float2 to_float2(const typename TypeConverter<Type>::Type& v) {
    if constexpr (std::is_same_v<Type, half>) {
        return __half22float2(v);
    } else {
        return __bfloat1622float2(v);
    }
}

template<class Type>
__device__ __forceinline__ typename TypeConverter<Type>::Type from_float2(const float2 v) {
    if constexpr (std::is_same_v<Type, half>) {
        return __float22half2_rn(v);
    } else {
        return __float22bfloat162_rn(v);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    constexpr unsigned mask = 0xffffffffu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(mask, val, offset);
    }
    return val;
}

// Compute 32-bit word offset inside NVIDIA's 128x4 swizzled NVFP4 scale layout.
// Four consecutive K-block E4M3 scales (innerKIdx = 0..3) pack into one uint32_t.
__device__ __forceinline__ int64_t swizzle_word_idx(const int64_t row_idx,
                                                    const int64_t ktile_idx,
                                                    const int64_t num_k_tiles) {
    const int64_t m_tile  = row_idx >> 7;
    const int64_t outer_m = row_idx & 31;
    const int64_t inner_m = (row_idx & 127) >> 5;
    return ((m_tile * num_k_tiles + ktile_idx) * 128) + (outer_m * 4) + inner_m;
}

template<class Type>
__device__ __forceinline__ float vec_absmax_f32(const PackedVec<Type>& vec) {
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < CVT_FP4_ELTS_PER_THREAD / 2; ++i) {
        const float2 v = to_float2<Type>(vec.elts[i]);
        local_max      = fmaxf(local_max, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    return local_max;
}

// Exact 16-point normalized Sylvester Walsh-Hadamard transform (H_16 = H_2^(x4) / 4)
// in registers across an even/odd warp lane pair (8 elements per lane).
// Must be called warp-convergently by all 32 lanes of every warp.
__device__ __forceinline__ void apply_hadamard_16_warp(const bool valid_pair, float (&vals)[8]) {
    if (valid_pair) {
        // Stage 1: stride 1 within pairs (0,1), (2,3), (4,5), (6,7)
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const float a = vals[i];
            const float b = vals[i + 1];
            vals[i]       = a + b;
            vals[i + 1]   = a - b;
        }
        // Stage 2: stride 2 within lane (0,2), (1,3), (4,6), (5,7)
#pragma unroll
        for (int i = 0; i < 8; i += 4) {
            const float a0 = vals[i];
            const float a1 = vals[i + 1];
            const float b0 = vals[i + 2];
            const float b1 = vals[i + 3];
            vals[i]        = a0 + b0;
            vals[i + 2]    = a0 - b0;
            vals[i + 1]    = a1 + b1;
            vals[i + 3]    = a1 - b1;
        }
        // Stage 3: stride 4 within lane (0,4), (1,5), (2,6), (3,7), folding 1/4 scale
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = vals[i];
            const float b = vals[i + 4];
            vals[i]       = (a + b) * 0.25f;
            vals[i + 4]   = (a - b) * 0.25f;
        }
    }
    // Stage 4: stride 8 across even/odd lane pair (lane ^ 1)
    const float sign = (threadIdx.x & 1) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float partner = __shfl_xor_sync(0xffffffffu, vals[i], 1);
        vals[i]             = fmaf(sign, vals[i], partner);
    }
}

// Warp-convergent NVFP4 quantizer shared by fused activation and norm kernels.
// Expects every thread in the warp to invoke it together; even/odd lane pairs
// (col_elem aligned to 16 elements) agree on valid_pair.
__device__ __forceinline__ void quantize_and_store_nvfp4_tile_f32(const bool    valid_pair,
                                                                  const bool    active_unit,
                                                                  const int64_t row_idx,
                                                                  const int64_t M,
                                                                  const int64_t ktile_idx,
                                                                  const int64_t num_k_tiles,
                                                                  const int64_t col_elem,
                                                                  const int64_t K,
                                                                  const float   (&vals)[8],
                                                                  const float   local_max,
                                                                  const float   sf_scale_val,
                                                                  uint32_t* __restrict__ out_fp4_u32,
                                                                  uint32_t* __restrict__ out_sf_u32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    const float pair_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    uint8_t     fp8_sf   = 0;

    if (valid_pair) {
        const float         sf_val = sf_scale_val * (pair_max * reciprocal_approximate_ftz(6.0f));
        const __nv_fp8_e4m3 tmp_e4m3(sf_val);
        std::memcpy(&fp8_sf, &tmp_e4m3, sizeof(fp8_sf));
        const float sf_q = float(tmp_e4m3);
        const float out_scale =
            (sf_q != 0.0f) ? reciprocal_approximate_ftz(sf_q * reciprocal_approximate_ftz(sf_scale_val)) : 0.0f;

        float scaled_vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            scaled_vals[i] = vals[i] * out_scale;
        }
        out_fp4_u32[row_idx * (K >> 3) + (col_elem >> 3)] = fp32_vec_to_e2m1(scaled_vals);
    }

    const uint32_t sf_b0 = static_cast<uint32_t>(fp8_sf);
    const uint32_t sf_01 = sf_b0 | (__shfl_xor_sync(0xffffffffu, sf_b0, 2) << 8);
    const uint32_t sf_23 = __shfl_xor_sync(0xffffffffu, sf_01, 4);
    if (active_unit && ((threadIdx.x & 7) == 0)) {
        out_sf_u32[swizzle_word_idx(row_idx, ktile_idx, num_k_tiles)] = (row_idx < M) ? (sf_01 | (sf_23 << 16)) : 0u;
    }
#else
    (void)valid_pair;
    (void)active_unit;
    (void)row_idx;
    (void)M;
    (void)ktile_idx;
    (void)num_k_tiles;
    (void)col_elem;
    (void)K;
    (void)vals;
    (void)local_max;
    (void)sf_scale_val;
    (void)out_fp4_u32;
    (void)out_sf_u32;
    __trap();
#endif
}

template<class Type>
__device__ __forceinline__ void quantize_and_store_nvfp4_tile(const bool             valid_pair,
                                                              const bool             active_unit,
                                                              const int64_t          row_idx,
                                                              const int64_t          M,
                                                              const int64_t          ktile_idx,
                                                              const int64_t          num_k_tiles,
                                                              const int64_t          col_elem,
                                                              const int64_t          K,
                                                              const PackedVec<Type>& vec,
                                                              const float            local_max,
                                                              const float            sf_scale_val,
                                                              uint32_t* __restrict__ out_fp4_u32,
                                                              uint32_t* __restrict__ out_sf_u32) {
    float vals[8];
#pragma unroll
    for (int i = 0; i < CVT_FP4_ELTS_PER_THREAD / 2; ++i) {
        const float2 v  = to_float2<Type>(vec.elts[i]);
        vals[2 * i]     = v.x;
        vals[2 * i + 1] = v.y;
    }
    quantize_and_store_nvfp4_tile_f32(valid_pair,
                                      active_unit,
                                      row_idx,
                                      M,
                                      ktile_idx,
                                      num_k_tiles,
                                      col_elem,
                                      K,
                                      vals,
                                      local_max,
                                      sf_scale_val,
                                      out_fp4_u32,
                                      out_sf_u32);
}

template<class Type, bool HADAMARD_16>
__global__ void __launch_bounds__(256)
    silu_and_mul_scaled_fp4_quant_kernel(const Type* __restrict__ gate_up,
                                         const float* __restrict__ input_global_scale,
                                         uint32_t* __restrict__ out_fp4_u32,
                                         uint32_t* __restrict__ out_sf_u32,
                                         const int64_t M,
                                         const int64_t K,
                                         const int64_t stride_gate_up_row,
                                         const int64_t num_k_tiles,
                                         const int64_t total_units) {
    static_assert(sizeof(PackedVec<Type>) == sizeof(int4), "PackedVec must be 16 bytes");

    const float   sf_scale_val   = __ldg(input_global_scale);
    const int64_t warps_per_grid = static_cast<int64_t>(gridDim.x) * (blockDim.x >> 5);
    const int64_t warp_in_grid   = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int     lane_in_warp   = threadIdx.x & 31;
    const int     unit_in_warp   = lane_in_warp >> 3;
    const int     lane_in_group  = lane_in_warp & 7;

    for (int64_t warp_unit_base = warp_in_grid * 4; warp_unit_base < total_units;
         warp_unit_base += warps_per_grid * 4) {
        const int64_t unit_idx    = warp_unit_base + unit_in_warp;
        const bool    active_unit = unit_idx < total_units;
        const int64_t row_idx     = active_unit ? (unit_idx / num_k_tiles) : 0;
        const int64_t ktile_idx   = active_unit ? (unit_idx % num_k_tiles) : 0;
        const int64_t col_elem    = ktile_idx * 64 + static_cast<int64_t>(lane_in_group) * 8;
        const bool    valid_pair  = active_unit && (row_idx < M) && (col_elem < K);

        if constexpr (HADAMARD_16) {
            float vals[8] = {};
            if (valid_pair) {
                const int64_t row_base = row_idx * stride_gate_up_row;
                const int4    g_i4     = ld_global_nc(reinterpret_cast<const int4*>(gate_up + row_base + col_elem));
                const int4    u_i4     = ld_global_nc(reinterpret_cast<const int4*>(gate_up + row_base + K + col_elem));
                PackedVec<Type> g_vec;
                PackedVec<Type> u_vec;
                std::memcpy(&g_vec, &g_i4, sizeof(g_vec));
                std::memcpy(&u_vec, &u_i4, sizeof(u_vec));
#pragma unroll
                for (int i = 0; i < CVT_FP4_ELTS_PER_THREAD / 2; ++i) {
                    const float2 gf = to_float2<Type>(g_vec.elts[i]);
                    const float2 uf = to_float2<Type>(u_vec.elts[i]);
                    vals[2 * i]     = __fdividef(gf.x, 1.0f + __expf(-gf.x)) * uf.x;
                    vals[2 * i + 1] = __fdividef(gf.y, 1.0f + __expf(-gf.y)) * uf.y;
                }
            }
            apply_hadamard_16_warp(valid_pair, vals);
            float local_max = 0.0f;
            if (valid_pair) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    local_max = fmaxf(local_max, fabsf(vals[i]));
                }
            }
            quantize_and_store_nvfp4_tile_f32(valid_pair,
                                              active_unit,
                                              row_idx,
                                              M,
                                              ktile_idx,
                                              num_k_tiles,
                                              col_elem,
                                              K,
                                              vals,
                                              local_max,
                                              sf_scale_val,
                                              out_fp4_u32,
                                              out_sf_u32);
        } else {
            PackedVec<Type> act_vec{};
            float           local_max = 0.0f;
            if (valid_pair) {
                const int64_t row_base = row_idx * stride_gate_up_row;
                const int4    g_i4     = ld_global_nc(reinterpret_cast<const int4*>(gate_up + row_base + col_elem));
                const int4    u_i4     = ld_global_nc(reinterpret_cast<const int4*>(gate_up + row_base + K + col_elem));
                PackedVec<Type> g_vec;
                PackedVec<Type> u_vec;
                std::memcpy(&g_vec, &g_i4, sizeof(g_vec));
                std::memcpy(&u_vec, &u_i4, sizeof(u_vec));

#pragma unroll
                for (int i = 0; i < CVT_FP4_ELTS_PER_THREAD / 2; ++i) {
                    const float2 gf = to_float2<Type>(g_vec.elts[i]);
                    const float2 uf = to_float2<Type>(u_vec.elts[i]);
                    const float  s0 = __fdividef(gf.x, 1.0f + __expf(-gf.x)) * uf.x;
                    const float  s1 = __fdividef(gf.y, 1.0f + __expf(-gf.y)) * uf.y;
                    act_vec.elts[i] = from_float2<Type>(make_float2(s0, s1));
                }
                local_max = vec_absmax_f32<Type>(act_vec);
            }

            quantize_and_store_nvfp4_tile<Type>(valid_pair,
                                                active_unit,
                                                row_idx,
                                                M,
                                                ktile_idx,
                                                num_k_tiles,
                                                col_elem,
                                                K,
                                                act_vec,
                                                local_max,
                                                sf_scale_val,
                                                out_fp4_u32,
                                                out_sf_u32);
        }
    }
}

template<class Type, int WARPS_PER_BLOCK, int CHUNKS, bool HAS_RESIDUAL, bool RETURN_BF16, bool HADAMARD_16>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
    rms_res_norm_scaled_fp4_quant_kernel(const Type* __restrict__ hidden_states,
                                         Type* __restrict__ residual,
                                         const Type* __restrict__ weight,
                                         const float* __restrict__ input_global_scale,
                                         uint32_t* __restrict__ out_fp4_u32,
                                         uint32_t* __restrict__ out_sf_u32,
                                         Type* __restrict__ output_bf16,
                                         const int64_t M,
                                         const int64_t K,
                                         const int64_t stride_h_row,
                                         const int64_t stride_r_row,
                                         const int64_t stride_bf16_row,
                                         const int64_t num_k_tiles,
                                         const float   inv_K,
                                         const float   eps) {
    static_assert(sizeof(PackedVec<Type>) == sizeof(int4), "PackedVec must be 16 bytes");
    constexpr int BLOCK_THREADS   = WARPS_PER_BLOCK * 32;
    constexpr int PASS_KTILES     = WARPS_PER_BLOCK * 4;
    const int64_t row             = static_cast<int64_t>(blockIdx.x);

    if (row >= M) {
        for (int64_t kt = threadIdx.x; kt < num_k_tiles; kt += BLOCK_THREADS) {
            out_sf_u32[swizzle_word_idx(row, kt, num_k_tiles)] = 0u;
        }
        return;
    }

    float2 res_f2[CHUNKS * (CVT_FP4_ELTS_PER_THREAD / 2)];
    float  sum_sq = 0.0f;

#pragma unroll
    for (int chunk = 0; chunk < CHUNKS; ++chunk) {
        const int64_t col_off = (static_cast<int64_t>(chunk) * BLOCK_THREADS + threadIdx.x) * 8;
        if (col_off < K) {
            const int4* h_ptr = reinterpret_cast<const int4*>(hidden_states + row * stride_h_row + col_off);
            const int4  h_i4  = ld_global_nc(h_ptr);
            PackedVec<Type> h_vec;
            std::memcpy(&h_vec, &h_i4, sizeof(h_vec));

            int4* r_ptr = reinterpret_cast<int4*>(residual + row * stride_r_row + col_off);
            if constexpr (HAS_RESIDUAL) {
                const int4 r_i4 = ld_global(r_ptr);
                PackedVec<Type> r_vec;
                std::memcpy(&r_vec, &r_i4, sizeof(r_vec));

                PackedVec<Type> out_r_vec;
#pragma unroll
                for (int p = 0; p < CVT_FP4_ELTS_PER_THREAD / 2; ++p) {
                    const float2 h2 = to_float2<Type>(h_vec.elts[p]);
                    const float2 r2 = to_float2<Type>(r_vec.elts[p]);
                    const float  rx = h2.x + r2.x;
                    const float  ry = h2.y + r2.y;
                    const float2 rf = make_float2(rx, ry);
                    res_f2[chunk * (CVT_FP4_ELTS_PER_THREAD / 2) + p] = rf;
                    sum_sq                                            = fmaf(rx, rx, fmaf(ry, ry, sum_sq));
                    out_r_vec.elts[p]                                 = from_float2<Type>(rf);
                }
                int4 out_r_i4;
                std::memcpy(&out_r_i4, &out_r_vec, sizeof(out_r_i4));
                st_global(r_ptr, out_r_i4);
            } else {
                st_global(r_ptr, h_i4);
#pragma unroll
                for (int p = 0; p < CVT_FP4_ELTS_PER_THREAD / 2; ++p) {
                    const float2 rf                                   = to_float2<Type>(h_vec.elts[p]);
                    res_f2[chunk * (CVT_FP4_ELTS_PER_THREAD / 2) + p] = rf;
                    sum_sq                                            = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, sum_sq));
                }
            }
        }
    }

    const int warp_idx     = threadIdx.x >> 5;
    const int lane_in_warp = threadIdx.x & 31;
    sum_sq                 = warp_reduce_sum(sum_sq);
    __shared__ float smem_reduce[WARPS_PER_BLOCK];
    if (lane_in_warp == 0) {
        smem_reduce[warp_idx] = sum_sq;
    }
    __syncthreads();

    float total_sq = (lane_in_warp < WARPS_PER_BLOCK) ? smem_reduce[lane_in_warp] : 0.0f;
    total_sq       = warp_reduce_sum(total_sq);
    const float rstd         = rsqrtf(fmaf(total_sq, inv_K, eps));
    const float sf_scale_val = __ldg(input_global_scale);

#pragma unroll
    for (int chunk = 0; chunk < CHUNKS; ++chunk) {
        const int64_t col_off     = (static_cast<int64_t>(chunk) * BLOCK_THREADS + threadIdx.x) * 8;
        const int64_t ktile_idx   = static_cast<int64_t>(chunk) * PASS_KTILES + (threadIdx.x >> 3);
        const bool    active_unit = ktile_idx < num_k_tiles;
        const bool    valid_pair  = col_off < K;

        if constexpr (HADAMARD_16) {
            float vals[8] = {};
            if (valid_pair) {
                const int4 w_i4 = ld_global_nc(reinterpret_cast<const int4*>(weight + col_off));
                PackedVec<Type> w_vec;
                std::memcpy(&w_vec, &w_i4, sizeof(w_vec));
                PackedVec<Type> y_vec;

#pragma unroll
                for (int p = 0; p < CVT_FP4_ELTS_PER_THREAD / 2; ++p) {
                    const float2 wf = to_float2<Type>(w_vec.elts[p]);
                    const float2 rf = res_f2[chunk * (CVT_FP4_ELTS_PER_THREAD / 2) + p];
                    const float  vx = rf.x * rstd * wf.x;
                    const float  vy = rf.y * rstd * wf.y;
                    vals[2 * p]     = vx;
                    vals[2 * p + 1] = vy;
                    if constexpr (RETURN_BF16) {
                        y_vec.elts[p] = from_float2<Type>(make_float2(vx, vy));
                    }
                }
                if constexpr (RETURN_BF16) {
                    int4 out_bf16_i4;
                    std::memcpy(&out_bf16_i4, &y_vec, sizeof(out_bf16_i4));
                    st_global(reinterpret_cast<int4*>(output_bf16 + row * stride_bf16_row + col_off), out_bf16_i4);
                }
            }
            apply_hadamard_16_warp(valid_pair, vals);
            float local_max = 0.0f;
            if (valid_pair) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    local_max = fmaxf(local_max, fabsf(vals[i]));
                }
            }
            quantize_and_store_nvfp4_tile_f32(valid_pair,
                                              active_unit,
                                              row,
                                              M,
                                              ktile_idx,
                                              num_k_tiles,
                                              col_off,
                                              K,
                                              vals,
                                              local_max,
                                              sf_scale_val,
                                              out_fp4_u32,
                                              out_sf_u32);
        } else {
            PackedVec<Type> y_vec{};
            float           local_max = 0.0f;
            if (valid_pair) {
                const int4 w_i4 = ld_global_nc(reinterpret_cast<const int4*>(weight + col_off));
                PackedVec<Type> w_vec;
                std::memcpy(&w_vec, &w_i4, sizeof(w_vec));

#pragma unroll
                for (int p = 0; p < CVT_FP4_ELTS_PER_THREAD / 2; ++p) {
                    const float2 wf = to_float2<Type>(w_vec.elts[p]);
                    const float2 rf = res_f2[chunk * (CVT_FP4_ELTS_PER_THREAD / 2) + p];
                    y_vec.elts[p]   = from_float2<Type>(make_float2(rf.x * rstd * wf.x, rf.y * rstd * wf.y));
                }
                if constexpr (RETURN_BF16) {
                    int4 out_bf16_i4;
                    std::memcpy(&out_bf16_i4, &y_vec, sizeof(out_bf16_i4));
                    st_global(reinterpret_cast<int4*>(output_bf16 + row * stride_bf16_row + col_off), out_bf16_i4);
                }
                local_max = vec_absmax_f32<Type>(y_vec);
            }

            quantize_and_store_nvfp4_tile<Type>(valid_pair,
                                                active_unit,
                                                row,
                                                M,
                                                ktile_idx,
                                                num_k_tiles,
                                                col_off,
                                                K,
                                                y_vec,
                                                local_max,
                                                sf_scale_val,
                                                out_fp4_u32,
                                                out_sf_u32);
        }
    }
}

void check_sm100_or_newer(const char* op_name) {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major >= 10, op_name, ": NVFP4 kernels require SM100+, got SM", props->major, props->minor);
}

void check_fp4_global_scale(const at::Tensor& input_global_scale, const at::Device& device, const char* op_name) {
    CHECK_CUDA(input_global_scale);
    TORCH_CHECK(input_global_scale.scalar_type() == at::ScalarType::Float && input_global_scale.numel() == 1,
                op_name,
                ": input_global_scale must be a 1-element CUDA float32 tensor");
    TORCH_CHECK(input_global_scale.device() == device,
                op_name,
                ": input_global_scale must be on the same device as input");
    TORCH_CHECK(input_global_scale.is_contiguous(), op_name, ": input_global_scale must be contiguous");
}

template<class Type>
void launch_silu_and_mul_scaled_fp4_quant(const at::Tensor& gate_up,
                                          const at::Tensor& input_global_scale,
                                          at::Tensor&       out_fp4,
                                          at::Tensor&       out_sf_i32,
                                          const int64_t     M,
                                          const int64_t     K,
                                          const int64_t     num_k_tiles,
                                          const bool        hadamard_16,
                                          const cudaStream_t stream) {
    constexpr int64_t UNITS_PER_BLOCK = 32;  // 256 threads / 8 threads per kTile unit
    constexpr int64_t MAX_BLOCKS      = 2048;
    const int64_t     padded_M        = (M + 127) / 128 * 128;
    const int64_t     total_units     = padded_M * num_k_tiles;
    const int64_t     grid_blocks     = std::min<int64_t>((total_units + UNITS_PER_BLOCK - 1) / UNITS_PER_BLOCK,
                                                      MAX_BLOCKS);
    if (hadamard_16) {
        silu_and_mul_scaled_fp4_quant_kernel<Type, true><<<static_cast<unsigned int>(grid_blocks), 256, 0, stream>>>(
            reinterpret_cast<const Type*>(gate_up.data_ptr()),
            input_global_scale.data_ptr<float>(),
            static_cast<uint32_t*>(out_fp4.data_ptr()),
            static_cast<uint32_t*>(out_sf_i32.data_ptr()),
            M,
            K,
            gate_up.stride(0),
            num_k_tiles,
            total_units);
    } else {
        silu_and_mul_scaled_fp4_quant_kernel<Type, false><<<static_cast<unsigned int>(grid_blocks), 256, 0, stream>>>(
            reinterpret_cast<const Type*>(gate_up.data_ptr()),
            input_global_scale.data_ptr<float>(),
            static_cast<uint32_t*>(out_fp4.data_ptr()),
            static_cast<uint32_t*>(out_sf_i32.data_ptr()),
            M,
            K,
            gate_up.stride(0),
            num_k_tiles,
            total_units);
    }
}

template<class Type, int WARPS_PER_BLOCK, int CHUNKS>
void dispatch_norm_flags(const at::Tensor&                hidden_states,
                         const std::optional<at::Tensor>& residual,
                         const at::Tensor&                weight,
                         const at::Tensor&                input_global_scale,
                         at::Tensor&                      out_fp4,
                         at::Tensor&                      out_sf_i32,
                         at::Tensor&                      r_out,
                         Type*                            yb_ptr,
                         const int64_t                    yb_stride,
                         const int64_t                    M,
                         const int64_t                    padded_M,
                         const int64_t                    K,
                         const int64_t                    num_k_tiles,
                         const float                      inv_K,
                         const float                      eps,
                         const bool                       return_bf16,
                         const bool                       hadamard_16,
                         const cudaStream_t               stream) {
    auto launch = [&](auto res_tag, auto bf16_tag, auto had_tag) {
        constexpr bool HR  = decltype(res_tag)::value;
        constexpr bool RB  = decltype(bf16_tag)::value;
        constexpr bool H16 = decltype(had_tag)::value;
        rms_res_norm_scaled_fp4_quant_kernel<Type, WARPS_PER_BLOCK, CHUNKS, HR, RB, H16>
            <<<static_cast<unsigned int>(padded_M), WARPS_PER_BLOCK * 32, 0, stream>>>(
                reinterpret_cast<const Type*>(hidden_states.data_ptr()),
                reinterpret_cast<Type*>(r_out.data_ptr()),
                reinterpret_cast<const Type*>(weight.data_ptr()),
                input_global_scale.data_ptr<float>(),
                static_cast<uint32_t*>(out_fp4.data_ptr()),
                static_cast<uint32_t*>(out_sf_i32.data_ptr()),
                yb_ptr,
                M,
                K,
                hidden_states.stride(0),
                r_out.stride(0),
                yb_stride,
                num_k_tiles,
                inv_K,
                eps);
    };
    auto dispatch_had = [&](auto res_tag, auto bf16_tag) {
        if (hadamard_16) {
            launch(res_tag, bf16_tag, std::true_type{});
        } else {
            launch(res_tag, bf16_tag, std::false_type{});
        }
    };
    if (residual.has_value()) {
        if (return_bf16) {
            dispatch_had(std::true_type{}, std::true_type{});
        } else {
            dispatch_had(std::true_type{}, std::false_type{});
        }
    } else {
        if (return_bf16) {
            dispatch_had(std::false_type{}, std::true_type{});
        } else {
            dispatch_had(std::false_type{}, std::false_type{});
        }
    }
}

template<class Type>
void launch_rms_res_norm_scaled_fp4_quant(const at::Tensor&                hidden_states,
                                          const std::optional<at::Tensor>& residual,
                                          const at::Tensor&                weight,
                                          const at::Tensor&                input_global_scale,
                                          at::Tensor&                      out_fp4,
                                          at::Tensor&                      out_sf_i32,
                                          at::Tensor&                      r_out,
                                          std::optional<at::Tensor>&       y_bf16,
                                          const int64_t                    M,
                                          const int64_t                    padded_M,
                                          const int64_t                    K,
                                          const int64_t                    num_k_tiles,
                                          const float                      eps,
                                          const bool                       return_bf16,
                                          const bool                       hadamard_16,
                                          const cudaStream_t               stream) {
    Type*         yb_ptr    = return_bf16 ? reinterpret_cast<Type*>(y_bf16->data_ptr()) : nullptr;
    const int64_t yb_stride = return_bf16 ? y_bf16->stride(0) : 0;
    const float   inv_K     = 1.0f / static_cast<float>(K);
    const int64_t needed_warps = (K + 255) / 256;

#define DISPATCH_NORM_KERNEL(WARPS, CHUNKS)                                                                            \
    dispatch_norm_flags<Type, WARPS, CHUNKS>(hidden_states,                                                            \
                                             residual,                                                                 \
                                             weight,                                                                   \
                                             input_global_scale,                                                       \
                                             out_fp4,                                                                  \
                                             out_sf_i32,                                                               \
                                             r_out,                                                                    \
                                             yb_ptr,                                                                   \
                                             yb_stride,                                                                \
                                             M,                                                                        \
                                             padded_M,                                                                 \
                                             K,                                                                        \
                                             num_k_tiles,                                                              \
                                             inv_K,                                                                    \
                                             eps,                                                                      \
                                             return_bf16,                                                              \
                                             hadamard_16,                                                              \
                                             stream)

    if (needed_warps <= 1) {
        DISPATCH_NORM_KERNEL(1, 1);
    } else if (needed_warps <= 2) {
        DISPATCH_NORM_KERNEL(2, 1);
    } else if (needed_warps <= 4) {
        DISPATCH_NORM_KERNEL(4, 1);
    } else if (needed_warps <= 8) {
        DISPATCH_NORM_KERNEL(8, 1);
    } else if (needed_warps <= 12) {
        DISPATCH_NORM_KERNEL(12, 1);
    } else if (needed_warps <= 14) {
        DISPATCH_NORM_KERNEL(14, 1);
    } else if (needed_warps <= 16) {
        DISPATCH_NORM_KERNEL(16, 1);
    } else if (needed_warps <= 20) {
        DISPATCH_NORM_KERNEL(20, 1);
    } else if (needed_warps <= 24) {
        DISPATCH_NORM_KERNEL(24, 1);
    } else if (needed_warps <= 32) {
        DISPATCH_NORM_KERNEL(32, 1);
    } else if (needed_warps <= 64) {
        DISPATCH_NORM_KERNEL(32, 2);
    } else {
        DISPATCH_NORM_KERNEL(32, 4);
    }
#undef DISPATCH_NORM_KERNEL
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> silu_and_mul_scaled_fp4_quant_cuda(const at::Tensor& gate_up,
                                                                      const at::Tensor& input_global_scale,
                                                                      const bool        hadamard_16) {
    CHECK_CUDA(gate_up);
    TORCH_CHECK(gate_up.dim() == 2
                    && (gate_up.scalar_type() == at::ScalarType::BFloat16
                        || gate_up.scalar_type() == at::ScalarType::Half),
                "silu_and_mul_scaled_fp4_quant: gate_up must be 2D CUDA bfloat16 or float16");
    check_fp4_global_scale(input_global_scale, gate_up.device(), "silu_and_mul_scaled_fp4_quant");

    const int64_t M          = gate_up.size(0);
    const int64_t total_cols = gate_up.size(1);
    TORCH_CHECK(total_cols > 0 && total_cols % 32 == 0,
                "silu_and_mul_scaled_fp4_quant: gate_up last dim must be positive and divisible by 32");
    const int64_t K = total_cols / 2;
    TORCH_CHECK(gate_up.stride(1) == 1 && gate_up.stride(0) % 8 == 0
                    && (M == 0 || reinterpret_cast<std::uintptr_t>(gate_up.data_ptr()) % 16 == 0),
                "silu_and_mul_scaled_fp4_quant: gate_up must be 16-byte aligned with stride(1)==1");

    const c10::cuda::CUDAGuard device_guard(gate_up.device());
    check_sm100_or_newer("silu_and_mul_scaled_fp4_quant");

    const int64_t padded_M       = (M + 127) / 128 * 128;
    const int64_t scale_K        = K / 16;
    const int64_t num_k_tiles    = (scale_K + 3) / 4;
    const int64_t padded_scale_K = num_k_tiles * 4;

    at::Tensor out_fp4    = at::empty({M, K / 2}, gate_up.options().dtype(at::ScalarType::Byte));
    at::Tensor out_sf_i32 = at::empty({padded_M, num_k_tiles}, gate_up.options().dtype(at::ScalarType::Int));
    at::Tensor out_sf     = out_sf_i32.view(at::ScalarType::Float8_e4m3fn);
    TORCH_CHECK(out_sf.size(1) == padded_scale_K, "silu_and_mul_scaled_fp4_quant: unexpected scale width");

    if (M > 0) {
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        if (gate_up.scalar_type() == at::ScalarType::Half) {
            launch_silu_and_mul_scaled_fp4_quant<half>(
                gate_up, input_global_scale, out_fp4, out_sf_i32, M, K, num_k_tiles, hadamard_16, stream);
        } else {
            launch_silu_and_mul_scaled_fp4_quant<__nv_bfloat16>(
                gate_up, input_global_scale, out_fp4, out_sf_i32, M, K, num_k_tiles, hadamard_16, stream);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {out_fp4, out_sf};
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> rms_res_norm_scaled_fp4_quant_cuda(
    const at::Tensor&                hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor&                weight,
    const at::Tensor&                input_global_scale,
    double                           eps,
    bool                             return_bf16,
    bool                             hadamard_16) {
    CHECK_CUDA(hidden_states);
    CHECK_CUDA(weight);
    TORCH_CHECK(hidden_states.dim() == 2
                    && (hidden_states.scalar_type() == at::ScalarType::BFloat16
                        || hidden_states.scalar_type() == at::ScalarType::Half),
                "rms_res_norm_scaled_fp4_quant: hidden_states must be 2D CUDA bfloat16 or float16");
    TORCH_CHECK(weight.dim() == 1 && weight.scalar_type() == hidden_states.scalar_type(),
                "rms_res_norm_scaled_fp4_quant: weight must be 1D with matching dtype");
    TORCH_CHECK(hidden_states.device() == weight.device(),
                "rms_res_norm_scaled_fp4_quant: hidden_states and weight must be on the same device");
    check_fp4_global_scale(input_global_scale, hidden_states.device(), "rms_res_norm_scaled_fp4_quant");

    const int64_t M = hidden_states.size(0);
    const int64_t K = hidden_states.size(1);
    TORCH_CHECK(K > 0 && K % 16 == 0 && K <= 32768 && weight.size(0) == K,
                "rms_res_norm_scaled_fp4_quant: hidden size must be in (0, 32768], divisible by 16, and match weight");
    TORCH_CHECK(hidden_states.stride(1) == 1 && weight.stride(0) == 1,
                "rms_res_norm_scaled_fp4_quant: inner stride must be 1");
    TORCH_CHECK(hidden_states.stride(0) % 8 == 0
                    && (M == 0 || reinterpret_cast<std::uintptr_t>(hidden_states.data_ptr()) % 16 == 0)
                    && reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 16 == 0,
                "rms_res_norm_scaled_fp4_quant: hidden_states and weight must be 16-byte aligned");

    if (residual.has_value()) {
        CHECK_CUDA((*residual));
        TORCH_CHECK(residual->scalar_type() == hidden_states.scalar_type()
                        && residual->sizes() == hidden_states.sizes()
                        && residual->device() == hidden_states.device(),
                    "rms_res_norm_scaled_fp4_quant: residual shape/dtype/device mismatch");
        TORCH_CHECK(residual->stride(1) == 1 && residual->stride(0) % 8 == 0
                        && (M == 0 || reinterpret_cast<std::uintptr_t>(residual->data_ptr()) % 16 == 0),
                    "rms_res_norm_scaled_fp4_quant: residual must be 16-byte aligned with stride(1)==1");
    }

    const c10::cuda::CUDAGuard device_guard(hidden_states.device());
    check_sm100_or_newer("rms_res_norm_scaled_fp4_quant");

    const int64_t padded_M       = (M + 127) / 128 * 128;
    const int64_t scale_K        = K / 16;
    const int64_t num_k_tiles    = (scale_K + 3) / 4;
    const int64_t padded_scale_K = num_k_tiles * 4;

    at::Tensor y_fp4 = at::empty({M, K / 2}, hidden_states.options().dtype(at::ScalarType::Byte));
    at::Tensor out_sf_i32 =
        at::empty({padded_M, num_k_tiles}, hidden_states.options().dtype(at::ScalarType::Int));
    at::Tensor scales = out_sf_i32.view(at::ScalarType::Float8_e4m3fn);
    at::Tensor r_out = residual.has_value() ? *residual : at::empty({M, K}, hidden_states.options());
    std::optional<at::Tensor> y_bf16 = std::nullopt;
    if (return_bf16) {
        y_bf16 = at::empty({M, K}, hidden_states.options());
    }
    TORCH_CHECK(scales.size(1) == padded_scale_K, "rms_res_norm_scaled_fp4_quant: unexpected scale width");

    if (M > 0) {
        TORCH_CHECK(padded_M <= std::numeric_limits<unsigned int>::max(),
                    "rms_res_norm_scaled_fp4_quant: padded_M exceeds CUDA gridIdx.x range");
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        if (hidden_states.scalar_type() == at::ScalarType::Half) {
            launch_rms_res_norm_scaled_fp4_quant<half>(hidden_states,
                                                       residual,
                                                       weight,
                                                       input_global_scale,
                                                       y_fp4,
                                                       out_sf_i32,
                                                       r_out,
                                                       y_bf16,
                                                       M,
                                                       padded_M,
                                                       K,
                                                       num_k_tiles,
                                                       static_cast<float>(eps),
                                                       return_bf16,
                                                       hadamard_16,
                                                       stream);
        } else {
            launch_rms_res_norm_scaled_fp4_quant<__nv_bfloat16>(hidden_states,
                                                                residual,
                                                                weight,
                                                                input_global_scale,
                                                                y_fp4,
                                                                out_sf_i32,
                                                                r_out,
                                                                y_bf16,
                                                                M,
                                                                padded_M,
                                                                K,
                                                                num_k_tiles,
                                                                static_cast<float>(eps),
                                                                return_bf16,
                                                                hadamard_16,
                                                                stream);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {y_fp4, scales, y_bf16, r_out};
}

}  // namespace rtp_llm
