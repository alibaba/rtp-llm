#include "rtp_llm/models_py/bindings/cuda/kernels/ernie55/ernie55_moe_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <math.h>
#include <mutex>

namespace rtp_llm {

namespace {

constexpr int kMaxCachedDevices = 64;
constexpr int kMaxLutSlotsPerDevice = 16;
std::array<std::atomic<int>, kMaxCachedDevices> g_device_supported_cache{};
std::array<std::atomic<int>, kMaxCachedDevices> g_device_sm_count_cache{};

struct DeviceSituLutCache {
    std::atomic<uint32_t> fast_bits{0u};
    std::atomic<float*> fast_ptr{nullptr};
    std::mutex mu;
    int count = 0;
    uint32_t bits[kMaxLutSlotsPerDevice]{};
    float* ptrs[kMaxLutSlotsPerDevice]{};
};

std::array<DeviceSituLutCache, kMaxCachedDevices> g_situ_lut_cache;

int get_device_sm_count(int device_id) {
    if (device_id < 0 || device_id >= kMaxCachedDevices) {
        return 148;
    }
    const int cached = g_device_sm_count_cache[device_id].load(std::memory_order_relaxed);
    if (cached > 0) {
        return cached;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id) != cudaSuccess || sm_count <= 0) {
        cudaGetLastError();
        sm_count = 148;
    }
    g_device_sm_count_cache[device_id].store(sm_count, std::memory_order_relaxed);
    return sm_count;
}

__global__ void build_situ_lut_g_kernel(float* __restrict__ lut_g, float beta) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < 65536) {
        const uint16_t bits = static_cast<uint16_t>(idx);
        __nv_bfloat16 bf;
        memcpy(&bf, &bits, sizeof(uint16_t));
        const float f = __bfloat162float(bf);
        const float tg = beta * tanhf(__fdividef(f, beta));
        const float sig = __fdividef(1.0f, 1.0f + expf(-f));
        lut_g[idx] = tg * sig;
    }
}

const float* get_or_create_situ_lut_g(int device_id, float beta, cudaStream_t stream) {
    if (device_id < 0 || device_id >= kMaxCachedDevices || !std::isfinite(beta) || beta == 0.0f) {
        return nullptr;
    }
    uint32_t beta_bits = 0u;
    std::memcpy(&beta_bits, &beta, sizeof(uint32_t));
    DeviceSituLutCache& cache = g_situ_lut_cache[device_id];
    float* fast_p = cache.fast_ptr.load(std::memory_order_acquire);
    if (fast_p != nullptr && cache.fast_bits.load(std::memory_order_relaxed) == beta_bits) {
        return fast_p;
    }

    std::lock_guard<std::mutex> lock(cache.mu);
    for (int i = 0; i < cache.count; ++i) {
        if (cache.bits[i] == beta_bits) {
            return cache.ptrs[i];
        }
    }
    if (cache.count >= kMaxLutSlotsPerDevice) {
        return nullptr;
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }

    float* new_lut = nullptr;
    if (cudaMalloc(&new_lut, 65536 * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    build_situ_lut_g_kernel<<<256, 256, 0, stream>>>(new_lut, beta);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(new_lut);
        return nullptr;
    }

    cache.bits[cache.count] = beta_bits;
    cache.ptrs[cache.count] = new_lut;
    if (cache.count == 0) {
        cache.fast_bits.store(beta_bits, std::memory_order_relaxed);
        cache.fast_ptr.store(new_lut, std::memory_order_release);
    }
    ++cache.count;
    return new_lut;
}

__device__ __forceinline__ float warp_reduce_max16(float v) {
#pragma unroll
    for (int offset = 8; offset >= 1; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max32(float v) {
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ uint32_t ue8m0_exp_from_raw(float raw_s) {
    uint32_t bits = __float_as_uint(raw_s);
    uint32_t exp = (bits >> 23) & 0xffu;
    uint32_t mant = bits & 0x7fffffu;
    if (mant != 0u) {
        exp += 1u;
    }
    if (exp < 1u) {
        exp = 1u;
    } else if (exp > 254u) {
        exp = 254u;
    }
    return exp;
}

__device__ __forceinline__ uint32_t compute_zero_scale_pack(float eps, int32_t num_valid_groups) {
    const float raw_z = fmaxf(eps, 0.0f) * (1.0f / 448.0f);
    const uint32_t z_exp = ue8m0_exp_from_raw(raw_z);
    uint32_t z_pack = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < num_valid_groups) {
            z_pack |= (z_exp << (i * 8));
        }
    }
    return z_pack;
}

__device__ __forceinline__ float fast_tanh_div_f32(float num, float denom, float inv_denom, bool use_approx) {
    if (use_approx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        float out;
        asm("tanh.approx.f32 %0, %1;" : "=f"(out) : "f"(num * inv_denom));
        return out;
#else
        return tanhf(num * inv_denom);
#endif
    }
    return tanhf(__fdividef(num, denom));
}

__device__ __forceinline__ float fast_sigmoid_f32(float x, bool use_approx) {
    if (use_approx) {
        float denom = 1.0f + __expf(-x);
        float out;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(denom));
        return out;
    }
    return __fdividef(1.0f, 1.0f + expf(-x));
}

__device__ __forceinline__ float mufu_rcp_approx_f32(float d) {
    float out;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(d));
    return out;
}

__device__ __forceinline__ float triton_tanhf_small(float x, float orig_u) {
    const float x2 = x * x;
    float p = __uint_as_float(0x3c80f082u);
    p = fmaf(x2, p, __uint_as_float(0xbd563caeu));
    p = fmaf(x2, p, __uint_as_float(0x3e085941u));
    p = fmaf(x2, p, __uint_as_float(0xbeaaa9edu));
    const float t = fmaf(x2, p, 0.0f);
    return copysignf(fmaf(t, x, x), orig_u);
}

// 1 warp (32 threads) processes 1 pack of 4 x 128-element groups (512 elements) in 2 passes
// of 2 groups (half-warp = 16 threads = 1 group of 128 elements). Zero SMEM, zero __syncthreads().
template <bool HAS_PROB, bool HAS_BETA_LIN, bool USE_APPROX, bool STREAMING_IO = true>
__device__ __forceinline__ void eval_and_store_situ_pack_warp(
    const __nv_bfloat16* __restrict__ gate_row,
    const __nv_bfloat16* __restrict__ up_row,
    uint8_t* __restrict__ fp8_row,
    int32_t* __restrict__ scale_ptr,
    const float* __restrict__ lut_g,
    int64_t pack_idx,
    int64_t num_groups,
    int64_t size_n,
    int lane,
    float prob,
    float beta,
    float inv_beta,
    float beta_lin,
    float inv_beta_lin,
    float inv_beta_lin_rcp,
    float lim_f,
    float eps) {
    const int64_t base_group = pack_idx * 4;
    const int half = lane >> 4;
    const int sub = lane & 15;

    if (HAS_PROB && prob == 0.0f) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int64_t pass_base_group = base_group + pass * 2;
            if (pass_base_group >= num_groups) {
                break;
            }
            const int64_t group_idx = pass_base_group + half;
            const int64_t col = group_idx * 128 + static_cast<int64_t>(sub) * 8;
            if (group_idx < num_groups && col < size_n) {
                const uint2 zeros{0u, 0u};
                if constexpr (STREAMING_IO) {
                    __stcs(reinterpret_cast<uint2*>(fp8_row + col), zeros);
                } else {
                    *reinterpret_cast<uint2*>(fp8_row + col) = zeros;
                }
            }
        }
        if (lane == 0) {
            const int32_t rem_groups = static_cast<int32_t>(num_groups - base_group);
            const int32_t valid_g = rem_groups < 4 ? rem_groups : 4;
            *scale_ptr = static_cast<int32_t>(compute_zero_scale_pack(eps, valid_g));
        }
        return;
    }

    uint32_t e_pair[2] = {0u, 0u};
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int64_t pass_base_group = base_group + pass * 2;
        if (pass_base_group >= num_groups) {
            break;
        }
        const int64_t group_idx = pass_base_group + half;
        const int64_t col = group_idx * 128 + static_cast<int64_t>(sub) * 8;
        const bool valid_col = (group_idx < num_groups) && (col < size_n);

        float act[8];
        float local_amax = 0.0f;
        if (valid_col) {
            const uint4 g_u4 = (STREAMING_IO && !USE_APPROX && lut_g != nullptr)
                                   ? __ldcs(reinterpret_cast<const uint4*>(gate_row + col))
                                   : __ldg(reinterpret_cast<const uint4*>(gate_row + col));
            const uint4 u_u4 = (STREAMING_IO && !USE_APPROX && lut_g != nullptr)
                                   ? __ldcs(reinterpret_cast<const uint4*>(up_row + col))
                                   : __ldg(reinterpret_cast<const uint4*>(up_row + col));
            const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(&g_u4);
            const __nv_bfloat162* g_bf2 = reinterpret_cast<const __nv_bfloat162*>(&g_u4);
            const __nv_bfloat162* u_bf2 = reinterpret_cast<const __nv_bfloat162*>(&u_u4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float sg0;
                float sg1;
                if (!USE_APPROX && lut_g != nullptr) {
                    const uint32_t g32 = g_u32[i];
                    sg0 = __ldg(lut_g + (g32 & 0xFFFFu));
                    sg1 = __ldg(lut_g + (g32 >> 16));
                } else {
                    const float2 gf = __bfloat1622float2(g_bf2[i]);
                    sg0 = (beta * fast_tanh_div_f32(gf.x, beta, inv_beta, USE_APPROX)) *
                          fast_sigmoid_f32(gf.x, USE_APPROX);
                    sg1 = (beta * fast_tanh_div_f32(gf.y, beta, inv_beta, USE_APPROX)) *
                          fast_sigmoid_f32(gf.y, USE_APPROX);
                }
                const float2 uf = __bfloat1622float2(u_bf2[i]);

                float ut0 = uf.x;
                float ut1 = uf.y;
                if constexpr (HAS_BETA_LIN) {
                    if (!USE_APPROX && lut_g != nullptr) {
                        ut0 = (fabsf(uf.x) < lim_f)
                                  ? (beta_lin * triton_tanhf_small(uf.x * inv_beta_lin_rcp, uf.x))
                                  : (beta_lin * tanhf(__fdividef(uf.x, beta_lin)));
                        ut1 = (fabsf(uf.y) < lim_f)
                                  ? (beta_lin * triton_tanhf_small(uf.y * inv_beta_lin_rcp, uf.y))
                                  : (beta_lin * tanhf(__fdividef(uf.y, beta_lin)));
                    } else {
                        ut0 = beta_lin * fast_tanh_div_f32(uf.x, beta_lin, inv_beta_lin, USE_APPROX);
                        ut1 = beta_lin * fast_tanh_div_f32(uf.y, beta_lin, inv_beta_lin, USE_APPROX);
                    }
                }
                float a0 = sg0 * ut0;
                float a1 = sg1 * ut1;
                if (HAS_PROB) {
                    a0 *= prob;
                    a1 *= prob;
                }

                act[2 * i] = a0;
                act[2 * i + 1] = a1;
                local_amax = fmaxf(local_amax, fmaxf(fabsf(a0), fabsf(a1)));
            }
        }

        const float group_amax = warp_reduce_max16(local_amax);
        const uint32_t exp_u = (group_idx < num_groups)
                                   ? ue8m0_exp_from_raw(fmaxf(group_amax, eps) * (1.0f / 448.0f))
                                   : 0u;
        const uint32_t e0 = __shfl_sync(0xffffffffu, exp_u, 0);
        const uint32_t e1 = __shfl_sync(0xffffffffu, exp_u, 16);
        e_pair[pass] = e0 | (e1 << 8);

        if (valid_col) {
            uint16_t packed_pairs[4];
            if (__builtin_expect(exp_u < 254u, 1)) {
                const float inv_scale = __uint_as_float((254u - exp_u) << 23);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float q0 = fmaxf(fminf(act[2 * i] * inv_scale, 448.0f), -448.0f);
                    const float q1 = fmaxf(fminf(act[2 * i + 1] * inv_scale, 448.0f), -448.0f);
                    packed_pairs[i] = __nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3);
                }
            } else {
                const float inv_scale = __uint_as_float(1u << 23);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float q0 = fmaxf(fminf((act[2 * i] * 0.5f) * inv_scale, 448.0f), -448.0f);
                    const float q1 = fmaxf(fminf((act[2 * i + 1] * 0.5f) * inv_scale, 448.0f), -448.0f);
                    packed_pairs[i] = __nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3);
                }
            }
            const uint2 out_u2{
                static_cast<uint32_t>(packed_pairs[0]) | (static_cast<uint32_t>(packed_pairs[1]) << 16),
                static_cast<uint32_t>(packed_pairs[2]) | (static_cast<uint32_t>(packed_pairs[3]) << 16),
            };
            if constexpr (STREAMING_IO) {
                __stcs(reinterpret_cast<uint2*>(fp8_row + col), out_u2);
            } else {
                *reinterpret_cast<uint2*>(fp8_row + col) = out_u2;
            }
        }
    }

    if (lane == 0) {
        *scale_ptr = static_cast<int32_t>(e_pair[0] | (e_pair[1] << 16));
    }
}

// Low-latency 4-warp-per-pack helper (128 threads = 1 pack, 1 warp = 128-elem group, 4 elems/thread)
// for decode / small-M contiguous & masked kernels.
template <bool HAS_PROB, bool HAS_BETA_LIN, bool USE_APPROX>
__device__ __forceinline__ void eval_and_store_situ_pack_4ep(
    const __nv_bfloat16* __restrict__ gate_row,
    const __nv_bfloat16* __restrict__ up_row,
    uint8_t* __restrict__ fp8_row,
    int32_t* __restrict__ scale_ptr,
    uint32_t* s_exp,
    const float* __restrict__ lut_g,
    int64_t pack_idx,
    int64_t num_groups,
    int64_t size_n,
    int tid,
    float prob,
    float beta,
    float inv_beta,
    float beta_lin,
    float inv_beta_lin,
    float inv_beta_lin_rcp,
    float lim_f,
    float eps) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t base_group = pack_idx * 4;
    const int64_t group_idx = base_group + warp_id;
    const int64_t col = group_idx * 128 + static_cast<int64_t>(lane) * 4;
    const bool valid_col = (group_idx < num_groups) && (col < size_n);

    if (HAS_PROB && prob == 0.0f) {
        if (valid_col) {
            *reinterpret_cast<uint32_t*>(fp8_row + col) = 0u;
        }
        if (tid == 0) {
            const int32_t rem_groups = static_cast<int32_t>(num_groups - base_group);
            const int32_t valid_g = rem_groups < 4 ? rem_groups : 4;
            *scale_ptr = static_cast<int32_t>(compute_zero_scale_pack(eps, valid_g));
        }
        return;
    }

    float act[4];
    float local_amax = 0.0f;
    if (valid_col) {
        const uint2 g_u2 = __ldg(reinterpret_cast<const uint2*>(gate_row + col));
        const uint2 u_u2 = __ldg(reinterpret_cast<const uint2*>(up_row + col));
        const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(&g_u2);
        const __nv_bfloat162* g_bf2 = reinterpret_cast<const __nv_bfloat162*>(&g_u2);
        const __nv_bfloat162* u_bf2 = reinterpret_cast<const __nv_bfloat162*>(&u_u2);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float sg0;
            float sg1;
            if (!USE_APPROX && lut_g != nullptr) {
                const uint32_t g32 = g_u32[i];
                sg0 = __ldg(lut_g + (g32 & 0xFFFFu));
                sg1 = __ldg(lut_g + (g32 >> 16));
            } else {
                const float2 gf = __bfloat1622float2(g_bf2[i]);
                sg0 = (beta * fast_tanh_div_f32(gf.x, beta, inv_beta, USE_APPROX)) *
                      fast_sigmoid_f32(gf.x, USE_APPROX);
                sg1 = (beta * fast_tanh_div_f32(gf.y, beta, inv_beta, USE_APPROX)) *
                      fast_sigmoid_f32(gf.y, USE_APPROX);
            }
            const float2 uf = __bfloat1622float2(u_bf2[i]);

            float ut0 = uf.x;
            float ut1 = uf.y;
            if constexpr (HAS_BETA_LIN) {
                if (!USE_APPROX && lut_g != nullptr) {
                    ut0 = (fabsf(uf.x) < lim_f)
                              ? (beta_lin * triton_tanhf_small(uf.x * inv_beta_lin_rcp, uf.x))
                              : (beta_lin * tanhf(__fdividef(uf.x, beta_lin)));
                    ut1 = (fabsf(uf.y) < lim_f)
                              ? (beta_lin * triton_tanhf_small(uf.y * inv_beta_lin_rcp, uf.y))
                              : (beta_lin * tanhf(__fdividef(uf.y, beta_lin)));
                } else {
                    ut0 = beta_lin * fast_tanh_div_f32(uf.x, beta_lin, inv_beta_lin, USE_APPROX);
                    ut1 = beta_lin * fast_tanh_div_f32(uf.y, beta_lin, inv_beta_lin, USE_APPROX);
                }
            }
            float a0 = sg0 * ut0;
            float a1 = sg1 * ut1;
            if (HAS_PROB) {
                a0 *= prob;
                a1 *= prob;
            }

            act[2 * i] = a0;
            act[2 * i + 1] = a1;
            local_amax = fmaxf(local_amax, fmaxf(fabsf(a0), fabsf(a1)));
        }
    }

    const float group_amax = warp_reduce_max32(local_amax);
    const uint32_t exp_u = ue8m0_exp_from_raw(fmaxf(group_amax, eps) * (1.0f / 448.0f));
    if (lane == 0) {
        s_exp[warp_id] = (group_idx < num_groups) ? exp_u : 0u;
    }

    if (valid_col) {
        if (__builtin_expect(exp_u == 254u, 0)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                act[i] *= 0.5f;
            }
        }
        const float inv_scale =
            (exp_u < 254u) ? __uint_as_float((254u - exp_u) << 23) : __uint_as_float(1u << 23);
        const uint16_t p0 = __nv_cvt_float2_to_fp8x2(
            make_float2(fmaxf(fminf(act[0] * inv_scale, 448.0f), -448.0f),
                        fmaxf(fminf(act[1] * inv_scale, 448.0f), -448.0f)),
            __NV_SATFINITE,
            __NV_E4M3);
        const uint16_t p1 = __nv_cvt_float2_to_fp8x2(
            make_float2(fmaxf(fminf(act[2] * inv_scale, 448.0f), -448.0f),
                        fmaxf(fminf(act[3] * inv_scale, 448.0f), -448.0f)),
            __NV_SATFINITE,
            __NV_E4M3);
        *reinterpret_cast<uint32_t*>(fp8_row + col) =
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }

    __syncthreads();
    if (tid == 0) {
        *scale_ptr = static_cast<int32_t>(s_exp[0] | (s_exp[1] << 8) | (s_exp[2] << 16) | (s_exp[3] << 24));
    }
}

template <bool HAS_PROB, bool HAS_BETA_LIN, bool USE_APPROX>
__global__ void ernie55_situ_glu_prob_fp8_quant_2d_small_kernel(
    const __nv_bfloat16* __restrict__ gate_up_ptr,
    const float* __restrict__ row_probs_ptr,
    const int32_t* __restrict__ valid_m_ptr,
    uint8_t* __restrict__ out_fp8_ptr,
    int32_t* __restrict__ out_scale_ptr,
    const float* __restrict__ lut_g,
    int64_t num_rows,
    int64_t size_n,
    int64_t num_groups,
    int64_t num_packed,
    int64_t up_col_offset,
    int64_t stride_gu_m,
    int64_t stride_p,
    int64_t stride_q_m,
    int64_t stride_s_m,
    int64_t stride_s_k,
    float beta,
    float inv_beta,
    float beta_lin,
    float inv_beta_lin,
    float lim_f,
    float eps) {
    __shared__ uint32_t s_exp[4];
    int64_t limit_m = num_rows;
    if (valid_m_ptr != nullptr) {
        const int64_t vm = static_cast<int64_t>(__ldg(valid_m_ptr));
        if (vm < limit_m) {
            limit_m = vm;
        }
        if (limit_m <= 0) {
            return;
        }
    }
    const int64_t work = static_cast<int64_t>(blockIdx.x);
    if (work >= limit_m * num_packed) {
        return;
    }
    const int64_t pack_idx = work / limit_m;
    const int64_t row = work - pack_idx * limit_m;
    const float prob = HAS_PROB ? __ldg(row_probs_ptr + row * stride_p) : 1.0f;
    const float inv_beta_lin_rcp = (!USE_APPROX && HAS_BETA_LIN && lut_g != nullptr) ? mufu_rcp_approx_f32(beta_lin) : 0.0f;

    eval_and_store_situ_pack_4ep<HAS_PROB, HAS_BETA_LIN, USE_APPROX>(
        gate_up_ptr + row * stride_gu_m,
        gate_up_ptr + row * stride_gu_m + up_col_offset,
        out_fp8_ptr + row * stride_q_m,
        out_scale_ptr + row * stride_s_m + pack_idx * stride_s_k,
        s_exp,
        lut_g,
        pack_idx,
        num_groups,
        size_n,
        static_cast<int>(threadIdx.x),
        prob,
        beta,
        inv_beta,
        beta_lin,
        inv_beta_lin,
        inv_beta_lin_rcp,
        lim_f,
        eps);
}

template <bool HAS_PROB, bool HAS_BETA_LIN, bool USE_APPROX>
__launch_bounds__(128, 12)
__global__ void ernie55_situ_glu_prob_fp8_quant_2d_kernel(
    const __nv_bfloat16* __restrict__ gate_up_ptr,
    const float* __restrict__ row_probs_ptr,
    const int32_t* __restrict__ valid_m_ptr,
    uint8_t* __restrict__ out_fp8_ptr,
    int32_t* __restrict__ out_scale_ptr,
    const float* __restrict__ lut_g,
    int64_t num_rows,
    int64_t size_n,
    int64_t num_groups,
    int64_t num_packed,
    int64_t up_col_offset,
    int64_t stride_gu_m,
    int64_t stride_p,
    int64_t stride_q_m,
    int64_t stride_s_m,
    int64_t stride_s_k,
    float beta,
    float inv_beta,
    float beta_lin,
    float inv_beta_lin,
    float lim_f,
    float eps) {
    int64_t limit_m = num_rows;
    if (valid_m_ptr != nullptr) {
        const int64_t vm = static_cast<int64_t>(__ldg(valid_m_ptr));
        if (vm < limit_m) {
            limit_m = vm;
        }
        if (limit_m <= 0) {
            return;
        }
    }

    const int warps_per_cta = static_cast<int>(blockDim.x >> 5);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t total_packs = limit_m * num_packed;
    const int64_t warp_stride = static_cast<int64_t>(gridDim.x) * warps_per_cta;
    const float inv_beta_lin_rcp = (!USE_APPROX && HAS_BETA_LIN && lut_g != nullptr) ? mufu_rcp_approx_f32(beta_lin) : 0.0f;

    for (int64_t work = static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp_id;
         work < total_packs;
         work += warp_stride) {
        const int64_t pack_idx = work / limit_m;
        const int64_t row = work - pack_idx * limit_m;

        const float prob = HAS_PROB ? __ldg(row_probs_ptr + row * stride_p) : 1.0f;
        const __nv_bfloat16* gate_row = gate_up_ptr + row * stride_gu_m;
        const __nv_bfloat16* up_row = gate_row + up_col_offset;
        uint8_t* fp8_row = out_fp8_ptr + row * stride_q_m;
        int32_t* scale_ptr = out_scale_ptr + row * stride_s_m + pack_idx * stride_s_k;

        eval_and_store_situ_pack_warp<HAS_PROB, HAS_BETA_LIN, USE_APPROX>(
            gate_row,
            up_row,
            fp8_row,
            scale_ptr,
            lut_g,
            pack_idx,
            num_groups,
            size_n,
            lane,
            prob,
            beta,
            inv_beta,
            beta_lin,
            inv_beta_lin,
            inv_beta_lin_rcp,
            lim_f,
            eps);
    }
}

struct SituColdRowParams {
    const __nv_bfloat16* __restrict__ gu_row;
    uint8_t* __restrict__ fp8_row;
    int32_t* __restrict__ scale_row;
    const float* __restrict__ lut_g;
    int64_t up_off;
    int64_t num_packed;
    int64_t stride_s_k;
    int half;
    int sub;
    int lane;
    float prob;
    float beta_lin;
    float eps;
};

__device__ __noinline__ void cold_recompute_row_situ(SituColdRowParams cp) {
    for (int64_t pack_idx = 0; pack_idx < cp.num_packed; ++pack_idx) {
        uint32_t e_packed = 0u;
        for (int pass = 0; pass < 2; ++pass) {
            const int lg = pass * 2 + cp.half;
            const int64_t col = (pack_idx * 4 + lg) * 128 + static_cast<int64_t>(cp.sub) * 8;
            const uint4 gr = __ldg(reinterpret_cast<const uint4*>(cp.gu_row + col));
            const uint4 ur = __ldg(reinterpret_cast<const uint4*>(cp.gu_row + cp.up_off + col));
            const uint32_t* gri = reinterpret_cast<const uint32_t*>(&gr);
            const __nv_bfloat162* urb = reinterpret_cast<const __nv_bfloat162*>(&ur);
            float act[8];
            float local_amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t g32 = gri[i];
                const float sg0 = __ldg(cp.lut_g + (g32 & 0xFFFFu));
                const float sg1 = __ldg(cp.lut_g + (g32 >> 16));
                const float2 uf = __bfloat1622float2(urb[i]);
                const float a0 = sg0 * (cp.beta_lin * tanhf(__fdividef(uf.x, cp.beta_lin))) * cp.prob;
                const float a1 = sg1 * (cp.beta_lin * tanhf(__fdividef(uf.y, cp.beta_lin))) * cp.prob;
                act[2 * i] = a0;
                act[2 * i + 1] = a1;
                local_amax = fmaxf(local_amax, fmaxf(fabsf(a0), fabsf(a1)));
            }
            const float group_amax = warp_reduce_max16(local_amax);
            const uint32_t exp_u = ue8m0_exp_from_raw(fmaxf(group_amax, cp.eps) * (1.0f / 448.0f));
            const uint32_t e0 = __shfl_sync(0xffffffffu, exp_u, 0);
            const uint32_t e1 = __shfl_sync(0xffffffffu, exp_u, 16);
            e_packed |= (e0 | (e1 << 8)) << (pass * 16);

            uint16_t pairs[4];
            if (__builtin_expect(exp_u < 254u, 1)) {
                const float inv_scale = __uint_as_float((254u - exp_u) << 23);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float q0 = fmaxf(fminf(act[2 * i] * inv_scale, 448.0f), -448.0f);
                    const float q1 = fmaxf(fminf(act[2 * i + 1] * inv_scale, 448.0f), -448.0f);
                    pairs[i] = __nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3);
                }
            } else {
                const float inv_scale = __uint_as_float(1u << 23);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float q0 = fmaxf(fminf((act[2 * i] * 0.5f) * inv_scale, 448.0f), -448.0f);
                    const float q1 = fmaxf(fminf((act[2 * i + 1] * 0.5f) * inv_scale, 448.0f), -448.0f);
                    pairs[i] = __nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3);
                }
            }
            __stcs(
                reinterpret_cast<uint2*>(cp.fp8_row + col),
                make_uint2(
                    static_cast<uint32_t>(pairs[0]) | (static_cast<uint32_t>(pairs[1]) << 16),
                    static_cast<uint32_t>(pairs[2]) | (static_cast<uint32_t>(pairs[3]) << 16)));
        }
        if (cp.lane == 0) {
            cp.scale_row[pack_idx * cp.stride_s_k] = static_cast<int32_t>(e_packed);
        }
    }
}

__device__ __noinline__ void zero_prob_row_packed_situ(
    uint8_t* __restrict__ fp8_row,
    int32_t* __restrict__ scale_row,
    int64_t num_packed,
    int64_t stride_s_k,
    int half,
    int sub,
    int lane,
    float eps) {
    const int32_t zpack = static_cast<int32_t>(compute_zero_scale_pack(eps, 4));
    for (int64_t pack_idx = 0; pack_idx < num_packed; ++pack_idx) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int64_t col = (pack_idx * 4 + pass * 2 + half) * 128 + static_cast<int64_t>(sub) * 8;
            const uint2 zeros{0u, 0u};
            __stcs(reinterpret_cast<uint2*>(fp8_row + col), zeros);
        }
        if (lane == 0) {
            scale_row[pack_idx * stride_s_k] = zpack;
        }
    }
}

#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ == 860) || (__CUDA_ARCH__ == 890) || (__CUDA_ARCH__ >= 1200))
#define RTP_ERNIE55_SITU_NOBL_MIN_BLKS 12
#else
#define RTP_ERNIE55_SITU_NOBL_MIN_BLKS 16
#endif

// Row-outer fast kernel for packed contiguous 2D tensors with size_n % 512 == 0.
template <bool HAS_PROB, bool HAS_BETA_LIN>
__launch_bounds__(128, HAS_BETA_LIN ? 12 : RTP_ERNIE55_SITU_NOBL_MIN_BLKS)
__global__ void ernie55_situ_glu_prob_fp8_quant_2d_row_kernel(
    const __nv_bfloat16* __restrict__ gate_up_ptr,
    const float* __restrict__ row_probs_ptr,
    const int32_t* __restrict__ valid_m_ptr,
    uint8_t* __restrict__ out_fp8_ptr,
    int32_t* __restrict__ out_scale_ptr,
    const float* __restrict__ lut_g,
    int64_t num_rows,
    int64_t size_n,
    int64_t up_col_offset,
    int64_t stride_gu_m,
    int64_t stride_p,
    int64_t stride_q_m,
    int64_t stride_s_m,
    int64_t stride_s_k,
    float beta,
    float inv_beta,
    float beta_lin,
    __nv_bfloat162 lim_bf2,
    float eps) {
    int64_t limit_m = num_rows;
    if (valid_m_ptr != nullptr) {
        const int64_t vm = static_cast<int64_t>(__ldg(valid_m_ptr));
        if (vm < limit_m) {
            limit_m = vm;
        }
        if (limit_m <= 0) {
            return;
        }
    }

    const int64_t num_groups = size_n >> 7;
    const int64_t num_packed = num_groups >> 2;
    const int warps_per_cta = static_cast<int>(blockDim.x >> 5);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int half = lane >> 4;
    const int sub = lane & 15;
    const int64_t warp_stride = static_cast<int64_t>(gridDim.x) * warps_per_cta;

    for (int64_t row = static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp_id;
         row < limit_m;
         row += warp_stride) {
        const float p = HAS_PROB ? __ldg(row_probs_ptr + row * stride_p) : 1.0f;
        const __nv_bfloat16* gu_row = gate_up_ptr + row * stride_gu_m;
        uint8_t* q_row = out_fp8_ptr + row * stride_q_m;
        int32_t* s_row = out_scale_ptr + row * stride_s_m;
        if constexpr (HAS_PROB) {
            if (__builtin_expect(p == 0.0f, 0)) {
                zero_prob_row_packed_situ(
                    q_row, s_row, num_packed, stride_s_k, half, sub, lane, eps);
                continue;
            }
        }

        __nv_bfloat162 u_abs_max = __float2bfloat162_rn(0.0f);
        for (int64_t pack_idx = 0; pack_idx < num_packed; ++pack_idx) {
            uint32_t e_packed = 0u;
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const int64_t col = (pack_idx * 4 + pass * 2 + half) * 128 + static_cast<int64_t>(sub) * 8;
                const uint4 g_u4 = __ldcs(reinterpret_cast<const uint4*>(gu_row + col));
                const uint4 u_u4 = __ldcs(reinterpret_cast<const uint4*>(gu_row + up_col_offset + col));
                const uint32_t* gi = reinterpret_cast<const uint32_t*>(&g_u4);
                const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&u_u4);

                float act[8];
                float local_amax = 0.0f;
                if constexpr (HAS_BETA_LIN) {
                    const __nv_bfloat162 m01 = __hmax2(__habs2(ub[0]), __habs2(ub[1]));
                    const __nv_bfloat162 m23 = __hmax2(__habs2(ub[2]), __habs2(ub[3]));
                    u_abs_max = __hmax2(u_abs_max, __hmax2(m01, m23));
                }
                const float inv_b_full = HAS_BETA_LIN ? mufu_rcp_approx_f32(beta_lin) : 0.0f;

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t g32 = gi[i];
                    const float sg0 = __ldg(lut_g + (g32 & 0xFFFFu));
                    const float sg1 = __ldg(lut_g + (g32 >> 16));
                    const float2 uf = __bfloat1622float2(ub[i]);
                    float a0;
                    float a1;
                    if constexpr (HAS_BETA_LIN) {
                        const float ut0 = beta_lin * triton_tanhf_small(uf.x * inv_b_full, uf.x);
                        const float ut1 = beta_lin * triton_tanhf_small(uf.y * inv_b_full, uf.y);
                        a0 = HAS_PROB ? (sg0 * ut0 * p) : (sg0 * ut0);
                        a1 = HAS_PROB ? (sg1 * ut1 * p) : (sg1 * ut1);
                    } else {
                        a0 = HAS_PROB ? (sg0 * uf.x * p) : (sg0 * uf.x);
                        a1 = HAS_PROB ? (sg1 * uf.y * p) : (sg1 * uf.y);
                    }
                    act[2 * i] = a0;
                    act[2 * i + 1] = a1;
                    local_amax = fmaxf(local_amax, fmaxf(fabsf(a0), fabsf(a1)));
                }

                const float group_amax = warp_reduce_max16(local_amax);
                const uint32_t exp_u = ue8m0_exp_from_raw(fmaxf(group_amax, eps) * (1.0f / 448.0f));
                const uint32_t e0 = __shfl_sync(0xffffffffu, exp_u, 0);
                const uint32_t e1 = __shfl_sync(0xffffffffu, exp_u, 16);
                e_packed |= (e0 | (e1 << 8)) << (pass * 16);

                uint16_t packed_pairs[4];
                if (__builtin_expect(exp_u < 254u, 1)) {
                    const float inv_scale = __uint_as_float((254u - exp_u) << 23);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float q0 = fmaxf(fminf(act[2 * i] * inv_scale, 448.0f), -448.0f);
                        const float q1 = fmaxf(fminf(act[2 * i + 1] * inv_scale, 448.0f), -448.0f);
                        packed_pairs[i] = __nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3);
                    }
                } else {
                    const float inv_scale = __uint_as_float(1u << 23);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float q0 = fmaxf(fminf((act[2 * i] * 0.5f) * inv_scale, 448.0f), -448.0f);
                        const float q1 = fmaxf(fminf((act[2 * i + 1] * 0.5f) * inv_scale, 448.0f), -448.0f);
                        packed_pairs[i] = __nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3);
                    }
                }
                __stcs(
                    reinterpret_cast<uint2*>(q_row + col),
                    make_uint2(
                        static_cast<uint32_t>(packed_pairs[0]) | (static_cast<uint32_t>(packed_pairs[1]) << 16),
                        static_cast<uint32_t>(packed_pairs[2]) | (static_cast<uint32_t>(packed_pairs[3]) << 16)));
            }
            if (lane == 0) {
                s_row[pack_idx * stride_s_k] = static_cast<int32_t>(e_packed);
            }
        }

        if constexpr (HAS_BETA_LIN) {
            if (__builtin_expect(__any_sync(0xffffffffu, !__hblt2(u_abs_max, lim_bf2)), 0)) {
                if (lut_g != nullptr) {
                    SituColdRowParams cp{
                        gu_row,
                        q_row,
                        s_row,
                        lut_g,
                        up_col_offset,
                        num_packed,
                        stride_s_k,
                        half,
                        sub,
                        lane,
                        HAS_PROB ? p : 1.0f,
                        beta_lin,
                        eps};
                    cold_recompute_row_situ(cp);
                }
            }
        }
    }
}

template <bool HAS_BETA_LIN, bool USE_APPROX>
__global__ void ernie55_situ_glu_prob_fp8_quant_masked_kernel(
    const __nv_bfloat16* __restrict__ gate_up_ptr,
    const float* __restrict__ probs_ptr,
    const int32_t* __restrict__ masked_m_ptr,
    uint8_t* __restrict__ out_fp8_ptr,
    int32_t* __restrict__ out_scale_ptr,
    int64_t m_max,
    int64_t size_n,
    int64_t num_groups,
    int64_t num_packed,
    int64_t up_col_offset,
    int64_t stride_gu_e,
    int64_t stride_gu_m,
    int64_t stride_p_e,
    int64_t stride_p_m,
    int64_t stride_mm_e,
    int64_t stride_q_e,
    int64_t stride_q_m,
    int64_t stride_s_e,
    int64_t stride_s_m,
    int64_t stride_s_k,
    const float* __restrict__ lut_g,
    float beta,
    float inv_beta,
    float beta_lin,
    float inv_beta_lin,
    float lim_f,
    float eps) {
    const int64_t expert = static_cast<int64_t>(blockIdx.y);
    const int64_t pack_idx = static_cast<int64_t>(blockIdx.x);
    int64_t em = static_cast<int64_t>(__ldg(masked_m_ptr + expert * stride_mm_e));
    if (em <= 0) {
        return;
    }
    if (em > m_max) {
        em = m_max;
    }

    const int64_t row_tile = static_cast<int64_t>(blockIdx.z);
    const int64_t row_stride = static_cast<int64_t>(gridDim.z);
    if (row_tile >= em) {
        return;
    }

    __shared__ uint32_t s_exp[4];
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* gate_e = gate_up_ptr + expert * stride_gu_e;
    const float* probs_e = probs_ptr + expert * stride_p_e;
    uint8_t* fp8_e = out_fp8_ptr + expert * stride_q_e;
    int32_t* scale_e = out_scale_ptr + expert * stride_s_e + pack_idx * stride_s_k;
    const float inv_beta_lin_rcp = (!USE_APPROX && HAS_BETA_LIN && lut_g != nullptr) ? mufu_rcp_approx_f32(beta_lin) : 0.0f;

    for (int64_t row = row_tile; row < em; row += row_stride) {
        const float prob = __ldg(probs_e + row * stride_p_m);
        const __nv_bfloat16* gate_row = gate_e + row * stride_gu_m;
        const __nv_bfloat16* up_row = gate_row + up_col_offset;
        uint8_t* fp8_row = fp8_e + row * stride_q_m;
        int32_t* scale_ptr = scale_e + row * stride_s_m;

        eval_and_store_situ_pack_4ep<true, HAS_BETA_LIN, USE_APPROX>(
            gate_row,
            up_row,
            fp8_row,
            scale_ptr,
            s_exp,
            lut_g,
            pack_idx,
            num_groups,
            size_n,
            tid,
            prob,
            beta,
            inv_beta,
            beta_lin,
            inv_beta_lin,
            inv_beta_lin_rcp,
            lim_f,
            eps);
        if (row + row_stride < em) {
            __syncthreads();
        }
    }
}

template <bool OUT_IS_FP32>
__launch_bounds__(128, 12)
__global__ void ernie55_moe_gather_sum_routed_kernel(
    const __nv_bfloat16* __restrict__ down_out_ptr,
    const int32_t* __restrict__ slot_row_idx_ptr,
    void* __restrict__ routed_out_ptr,
    int64_t num_tokens,
    int64_t total_down_rows,
    int64_t hidden_d,
    int64_t topk,
    int64_t stride_d_m,
    int64_t stride_idx_t,
    int64_t stride_r_t) {
    constexpr int kMaxTopk = 64;
    __shared__ int32_t s_valid_rows[kMaxTopk];
    __shared__ int32_t s_num_valid;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    for (int64_t tok = static_cast<int64_t>(blockIdx.x); tok < num_tokens;
         tok += static_cast<int64_t>(gridDim.x)) {
        if (tid < 32) {
            int count = 0;
            const int32_t* idx_row = slot_row_idx_ptr + tok * stride_idx_t;
            for (int k0 = 0; k0 < static_cast<int>(topk); k0 += 32) {
                const int k = k0 + lane;
                int32_t r = -1;
                if (k < static_cast<int>(topk)) {
                    r = __ldg(idx_row + k);
                }
                const bool valid = (k < static_cast<int>(topk)) && (r >= 0) && (static_cast<int64_t>(r) < total_down_rows);
                const uint32_t mask = __ballot_sync(0xffffffffu, valid);
                if (valid) {
                    const int pos = count + __popc(mask & ((1u << lane) - 1u));
                    s_valid_rows[pos] = r;
                }
                count += __popc(mask);
            }
            if (lane == 0) {
                s_num_valid = count;
            }
        }
        __syncthreads();

        const int n_valid = s_num_valid;
        const int64_t col_stride = static_cast<int64_t>(blockDim.x) * 8;
        if (n_valid == 0) {
            for (int64_t d = static_cast<int64_t>(tid) * 8; d < hidden_d; d += col_stride) {
                if (OUT_IS_FP32) {
                    float* out_row = reinterpret_cast<float*>(routed_out_ptr) + tok * stride_r_t + d;
                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    __stcs(reinterpret_cast<float4*>(out_row), z4);
                    __stcs(reinterpret_cast<float4*>(out_row + 4), z4);
                } else {
                    __nv_bfloat16* out_row = reinterpret_cast<__nv_bfloat16*>(routed_out_ptr) + tok * stride_r_t + d;
                    __stcs(reinterpret_cast<uint4*>(out_row), make_uint4(0u, 0u, 0u, 0u));
                }
            }
        } else if (!OUT_IS_FP32 && n_valid == 1) {
            const int64_t src_row = static_cast<int64_t>(s_valid_rows[0]);
            for (int64_t d = static_cast<int64_t>(tid) * 8; d < hidden_d; d += col_stride) {
                const uint4 vec = __ldcs(reinterpret_cast<const uint4*>(down_out_ptr + src_row * stride_d_m + d));
                __nv_bfloat16* out_row = reinterpret_cast<__nv_bfloat16*>(routed_out_ptr) + tok * stride_r_t + d;
                __stcs(reinterpret_cast<uint4*>(out_row), vec);
            }
        } else {
            for (int64_t d = static_cast<int64_t>(tid) * 8; d < hidden_d; d += col_stride) {
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int i = 0; i < n_valid; ++i) {
                    const int64_t src_row = static_cast<int64_t>(s_valid_rows[i]);
                    const uint4 vec = __ldcs(reinterpret_cast<const uint4*>(down_out_ptr + src_row * stride_d_m + d));
                    const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&vec);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = __bfloat1622float2(bf2[j]);
                        acc[2 * j] += f2.x;
                        acc[2 * j + 1] += f2.y;
                    }
                }

                if (OUT_IS_FP32) {
                    float* out_row = reinterpret_cast<float*>(routed_out_ptr) + tok * stride_r_t + d;
                    const float4 out0 = make_float4(acc[0], acc[1], acc[2], acc[3]);
                    const float4 out1 = make_float4(acc[4], acc[5], acc[6], acc[7]);
                    __stcs(reinterpret_cast<float4*>(out_row), out0);
                    __stcs(reinterpret_cast<float4*>(out_row + 4), out1);
                } else {
                    __nv_bfloat16* out_row = reinterpret_cast<__nv_bfloat16*>(routed_out_ptr) + tok * stride_r_t + d;
                    __nv_bfloat162 out_bf2[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        out_bf2[j] = __float22bfloat162_rn(make_float2(acc[2 * j], acc[2 * j + 1]));
                    }
                    __stcs(reinterpret_cast<uint4*>(out_row), *reinterpret_cast<const uint4*>(out_bf2));
                }
            }
        }
        if (tok + static_cast<int64_t>(gridDim.x) < num_tokens) {
            __syncthreads();
        }
    }
}

// Fast 1-warp-per-token scatter (4 warps/CTA = 128 threads, zero SMEM, zero barriers)
// when topk <= 32. Uses warp-level __ballot_sync / __shfl_sync across all lanes.
template <typename ScaleT>
__global__ void ernie55_moe_prefill_scatter_tokens_warp_kernel(
    const uint8_t* __restrict__ z_fp8_ptr,
    const ScaleT* __restrict__ z_scale_ptr,
    const float* __restrict__ probs_ptr,
    const int32_t* __restrict__ local_ids_ptr,
    const int32_t* __restrict__ slot_intra_off_ptr,
    const int32_t* __restrict__ expert_starts_ptr,
    uint8_t* __restrict__ perm_z_fp8_ptr,
    ScaleT* __restrict__ perm_z_scale_ptr,
    float* __restrict__ perm_probs_ptr,
    int32_t* __restrict__ slot_row_idx_ptr,
    int64_t num_tokens,
    int64_t topk,
    int64_t hidden_k,
    int64_t scale_k,
    int64_t num_local_experts,
    int64_t stride_zi_m,
    int64_t stride_si_m,
    int64_t stride_si_k,
    int64_t stride_p_t,
    int64_t stride_lid_t,
    int64_t stride_intra_t,
    int64_t stride_zo_m,
    int64_t stride_so_m,
    int64_t stride_so_k,
    int64_t stride_slot_t) {
    constexpr int kWarpsPerCta = 4;
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t warp_stride = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;

    for (int64_t tok = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_id;
         tok < num_tokens;
         tok += warp_stride) {
        int64_t dst_row = -1;
        float p_val = 0.0f;
        if (lane < static_cast<int>(topk)) {
            const int32_t lid = __ldg(local_ids_ptr + tok * stride_lid_t + lane);
            const int32_t intra = __ldg(slot_intra_off_ptr + tok * stride_intra_t + lane);
            if (lid >= 0 && static_cast<int64_t>(lid) < num_local_experts && intra >= 0) {
                const int32_t start = __ldg(expert_starts_ptr + lid);
                dst_row = static_cast<int64_t>(start) + static_cast<int64_t>(intra);
                p_val = __ldg(probs_ptr + tok * stride_p_t + lane);
            }
            slot_row_idx_ptr[tok * stride_slot_t + lane] = static_cast<int32_t>(dst_row);
        }

        const bool valid = (lane < static_cast<int>(topk)) && (dst_row >= 0);
        const uint32_t valid_mask = __ballot_sync(0xffffffffu, valid);
        if (valid_mask == 0u) {
            continue;
        }
        if (valid) {
            perm_probs_ptr[dst_row] = p_val;
        }

        for (int64_t sk_base = 0; sk_base < scale_k; sk_base += 32) {
            const int64_t sk = sk_base + static_cast<int64_t>(lane);
            const ScaleT sk_val =
                (sk < scale_k) ? __ldg(z_scale_ptr + tok * stride_si_m + sk * stride_si_k) : ScaleT{};
            uint32_t m = valid_mask;
            while (m != 0u) {
                const int k = __ffs(m) - 1;
                m &= (m - 1u);
                const int64_t drow = __shfl_sync(0xffffffffu, dst_row, k);
                if (sk < scale_k) {
                    perm_z_scale_ptr[drow * stride_so_m + sk * stride_so_k] = sk_val;
                }
            }
        }

        const uint8_t* src_z = z_fp8_ptr + tok * stride_zi_m;
        for (int64_t k_base = 0; k_base < hidden_k; k_base += 1024) {
            const int64_t c0 = k_base + static_cast<int64_t>(lane) * 16;
            const int64_t c1 = c0 + 512;
            uint4 v0{}, v1{};
            if (c0 < hidden_k) {
                v0 = __ldcs(reinterpret_cast<const uint4*>(src_z + c0));
            }
            if (c1 < hidden_k) {
                v1 = __ldcs(reinterpret_cast<const uint4*>(src_z + c1));
            }
            uint32_t m = valid_mask;
            while (m != 0u) {
                const int k = __ffs(m) - 1;
                m &= (m - 1u);
                const int64_t drow = __shfl_sync(0xffffffffu, dst_row, k);
                uint8_t* dst_z = perm_z_fp8_ptr + drow * stride_zo_m;
                if (c0 < hidden_k) {
                    __stcs(reinterpret_cast<uint4*>(dst_z + c0), v0);
                }
                if (c1 < hidden_k) {
                    __stcs(reinterpret_cast<uint4*>(dst_z + c1), v1);
                }
            }
        }
    }
}

// Fallback CTA kernel when 32 < topk <= 64.
template <typename ScaleT>
__global__ void ernie55_moe_prefill_scatter_tokens_kernel(
    const uint8_t* __restrict__ z_fp8_ptr,
    const ScaleT* __restrict__ z_scale_ptr,
    const float* __restrict__ probs_ptr,
    const int32_t* __restrict__ local_ids_ptr,
    const int32_t* __restrict__ slot_intra_off_ptr,
    const int32_t* __restrict__ expert_starts_ptr,
    uint8_t* __restrict__ perm_z_fp8_ptr,
    ScaleT* __restrict__ perm_z_scale_ptr,
    float* __restrict__ perm_probs_ptr,
    int32_t* __restrict__ slot_row_idx_ptr,
    int64_t num_tokens,
    int64_t topk,
    int64_t hidden_k,
    int64_t scale_k,
    int64_t num_local_experts,
    int64_t stride_zi_m,
    int64_t stride_si_m,
    int64_t stride_si_k,
    int64_t stride_p_t,
    int64_t stride_lid_t,
    int64_t stride_intra_t,
    int64_t stride_zo_m,
    int64_t stride_so_m,
    int64_t stride_so_k,
    int64_t stride_slot_t) {
    constexpr int kMaxTopk = 64;
    __shared__ int64_t s_dst_rows[kMaxTopk];
    __shared__ float s_probs[kMaxTopk];
    __shared__ int32_t s_num_valid;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int64_t chunk_bytes = static_cast<int64_t>(blockDim.x) * 16;

    for (int64_t tok = static_cast<int64_t>(blockIdx.x); tok < num_tokens;
         tok += static_cast<int64_t>(gridDim.x)) {
        if (tid < 32) {
            int count = 0;
            const int32_t* lid_row = local_ids_ptr + tok * stride_lid_t;
            const int32_t* intra_row = slot_intra_off_ptr + tok * stride_intra_t;
            const float* prob_row = probs_ptr + tok * stride_p_t;
            int32_t* slot_row = slot_row_idx_ptr + tok * stride_slot_t;

            for (int k0 = 0; k0 < static_cast<int>(topk); k0 += 32) {
                const int k = k0 + lane;
                int64_t dst_row = -1;
                float p_val = 0.0f;
                if (k < static_cast<int>(topk)) {
                    const int32_t lid = __ldg(lid_row + k);
                    const int32_t intra = __ldg(intra_row + k);
                    if (lid >= 0 && static_cast<int64_t>(lid) < num_local_experts && intra >= 0) {
                        const int32_t start = __ldg(expert_starts_ptr + lid);
                        dst_row = static_cast<int64_t>(start) + static_cast<int64_t>(intra);
                        p_val = __ldg(prob_row + k);
                    }
                    slot_row[k] = static_cast<int32_t>(dst_row);
                }
                const bool valid = (k < static_cast<int>(topk)) && (dst_row >= 0);
                const uint32_t mask = __ballot_sync(0xffffffffu, valid);
                if (valid) {
                    const int pos = count + __popc(mask & ((1u << lane) - 1u));
                    s_dst_rows[pos] = dst_row;
                    s_probs[pos] = p_val;
                }
                count += __popc(mask);
            }
            if (lane == 0) {
                s_num_valid = count;
            }
        }
        __syncthreads();

        const int n_valid = s_num_valid;
        if (n_valid > 0) {
            if (tid == 0) {
                for (int i = 0; i < n_valid; ++i) {
                    perm_probs_ptr[s_dst_rows[i]] = s_probs[i];
                }
            }
            for (int64_t sk = static_cast<int64_t>(tid); sk < scale_k; sk += static_cast<int64_t>(blockDim.x)) {
                const ScaleT sk_val = __ldg(z_scale_ptr + tok * stride_si_m + sk * stride_si_k);
                for (int i = 0; i < n_valid; ++i) {
                    perm_z_scale_ptr[s_dst_rows[i] * stride_so_m + sk * stride_so_k] = sk_val;
                }
            }

            const uint8_t* src_z = z_fp8_ptr + tok * stride_zi_m;
            for (int64_t k_base = 0; k_base < hidden_k; k_base += chunk_bytes) {
                const int64_t col = k_base + static_cast<int64_t>(tid) * 16;
                if (col < hidden_k) {
                    const uint4 z_vec = __ldcs(reinterpret_cast<const uint4*>(src_z + col));
                    for (int i = 0; i < n_valid; ++i) {
                        const int64_t dst_row = s_dst_rows[i];
                        __stcs(reinterpret_cast<uint4*>(perm_z_fp8_ptr + dst_row * stride_zo_m + col), z_vec);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int kItemsPerThread>
__global__ void ernie55_moe_prefill_count_and_offset_kernel(
    const int32_t* __restrict__ top_indices_ptr,
    int32_t* __restrict__ local_ids_ptr,
    int32_t* __restrict__ slot_intra_off_ptr,
    int32_t* __restrict__ expert_counts_ptr,
    int64_t expert_start_id,
    int64_t num_local_experts,
    int64_t total_entries) {
    extern __shared__ int32_t s_hist[];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int n_experts = static_cast<int>(num_local_experts);

    for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
        s_hist[e] = 0;
    }
    __syncthreads();

    const int64_t block_base = static_cast<int64_t>(blockIdx.x) * (static_cast<int64_t>(blockDim.x) * kItemsPerThread);
    int32_t my_lid[kItemsPerThread];
    int32_t my_off[kItemsPerThread];

#pragma unroll
    for (int j = 0; j < kItemsPerThread; ++j) {
        const int64_t idx = block_base + static_cast<int64_t>(j) * static_cast<int64_t>(blockDim.x) + tid;
        int32_t lid = -1;
        int32_t off = -1;
        if (idx < total_entries) {
            const int64_t gid = static_cast<int64_t>(__ldg(top_indices_ptr + idx));
            const int64_t lid64 = gid - expert_start_id;
            if (lid64 >= 0 && lid64 < num_local_experts) {
                lid = static_cast<int32_t>(lid64);
            }
        }

        const uint32_t valid_mask = __ballot_sync(0xffffffffu, lid >= 0);
        if (valid_mask != 0u && lid >= 0) {
            const uint32_t peer_mask = __match_any_sync(valid_mask, lid);
            if (peer_mask == valid_mask) {
                const int leader = __ffs(valid_mask) - 1;
                const int peer_cnt = __popc(valid_mask);
                const int peer_rank = __popc(valid_mask & ((1u << lane) - 1u));
                int32_t base = 0;
                if (lane == leader) {
                    base = atomicAdd(&s_hist[lid], peer_cnt);
                }
                base = __shfl_sync(valid_mask, base, leader);
                off = base + peer_rank;
            } else {
                off = atomicAdd(&s_hist[lid], 1);
            }
        }

        my_lid[j] = lid;
        my_off[j] = off;
    }

    __syncthreads();

    for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
        const int32_t c = s_hist[e];
        s_hist[e] = (c > 0) ? atomicAdd(&expert_counts_ptr[e], c) : 0;
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < kItemsPerThread; ++j) {
        const int64_t idx = block_base + static_cast<int64_t>(j) * static_cast<int64_t>(blockDim.x) + tid;
        if (idx < total_entries) {
            const int32_t lid = my_lid[j];
            local_ids_ptr[idx] = lid;
            slot_intra_off_ptr[idx] = (lid >= 0) ? (s_hist[lid] + my_off[j]) : -1;
        }
    }
}

}  // namespace

bool ernie55_moe_device_supported(int device_id) {
    if (device_id < 0 || device_id >= kMaxCachedDevices) {
        return false;
    }
    const int cached = g_device_supported_cache[device_id].load(std::memory_order_relaxed);
    if (cached != 0) {
        return cached > 0;
    }
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_id) != cudaSuccess) {
        return false;
    }
    const bool ok = (major > 8) || (major == 8 && minor >= 9);
    g_device_supported_cache[device_id].store(ok ? 1 : -1, std::memory_order_relaxed);
    return ok;
}

int launch_ernie55_situ_glu_prob_fp8_quant_2d(
    const void* gate_up_ptr,
    const float* row_probs_ptr,
    const int32_t* valid_m_ptr,
    void* out_fp8_ptr,
    int32_t* out_scale_ptr,
    int64_t num_rows,
    int64_t size_n,
    int64_t up_col_offset,
    int64_t stride_gu_m,
    int64_t stride_p,
    int64_t stride_q_m,
    int64_t stride_s_m,
    int64_t stride_s_k,
    float beta,
    bool has_beta_lin,
    float beta_lin,
    float eps,
    bool use_approx_tanh,
    cudaStream_t stream) {
    if (num_rows <= 0 || size_n <= 0) {
        return 0;
    }
    const int64_t num_groups = (size_n + 127) / 128;
    const int64_t num_packed = (num_groups + 3) / 4;
    const int64_t total_packs = num_rows * num_packed;

    int device_id = -1;
    cudaGetDevice(&device_id);
    const float* lut_g = (!use_approx_tanh) ? get_or_create_situ_lut_g(device_id, beta, stream) : nullptr;
    const int sm_count = get_device_sm_count(device_id);

    const bool valid_fast_beta_lin =
        has_beta_lin && std::isfinite(beta_lin) && (beta_lin > 1e-6f) && (beta_lin < 1e20f);
    const float lim_f = valid_fast_beta_lin ? (0.57f * beta_lin) : 0.0f;
    const __nv_bfloat16 lim_bf = __float2bfloat16(lim_f);
    const __nv_bfloat162 lim_bf2 = __bfloat162bfloat162(lim_bf);

    const float inv_beta = 1.0f / beta;
    const float inv_beta_lin = has_beta_lin ? (1.0f / beta_lin) : 0.0f;
    const bool has_prob = (row_probs_ptr != nullptr);

    // 4 warps/pack (4 elems/thread) when total_packs is small for lowest CUDA-Graph decode latency;
    // row-outer LUT kernel (0 spills, __ldcs/__stcs, MUFU.RCP+poly with cold exact fallback) for large packed 2D;
    // 1 warp/pack (4 warps/CTA, 0 SMEM) for intermediate M, non-512-aligned tails/strides, or approx mode.
    constexpr int64_t kMaxGrid = 65536;
    const bool use_small_4ep = (total_packs <= 1024);
    const bool is_row_outer_eligible =
        ((size_n % 512) == 0) && ((up_col_offset % 8) == 0) && ((stride_gu_m % 8) == 0) &&
        ((stride_q_m % 8) == 0) && (stride_s_m == 1) &&
        ((reinterpret_cast<uintptr_t>(gate_up_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(out_fp8_ptr) & 7) == 0);
    const bool use_row_outer =
        (!use_small_4ep) && (is_row_outer_eligible) && (!use_approx_tanh) && (lut_g != nullptr) &&
        (num_rows >= static_cast<int64_t>(sm_count) * 24LL);
    constexpr int block_x = 128;
    const int grid_x =
        use_small_4ep
            ? static_cast<int>(total_packs)
            : (use_row_outer
                   ? static_cast<int>(std::min<int64_t>((num_rows + 3) / 4, static_cast<int64_t>(sm_count) * 64LL))
                   : static_cast<int>(std::min<int64_t>((total_packs + 3) / 4, kMaxGrid)));

    const auto* gu_bf16 = reinterpret_cast<const __nv_bfloat16*>(gate_up_ptr);
    auto* fp8_u8 = reinterpret_cast<uint8_t*>(out_fp8_ptr);

#define LAUNCH_SITU_2D(HP, HBL, UA)                                                            \
    do {                                                                                       \
        if (use_small_4ep) {                                                                   \
            ernie55_situ_glu_prob_fp8_quant_2d_small_kernel<HP, HBL, UA>                       \
                <<<grid_x, block_x, 0, stream>>>(                                              \
                    gu_bf16,                                                                   \
                    row_probs_ptr,                                                             \
                    valid_m_ptr,                                                               \
                    fp8_u8,                                                                    \
                    out_scale_ptr,                                                             \
                    lut_g,                                                                     \
                    num_rows,                                                                  \
                    size_n,                                                                    \
                    num_groups,                                                                \
                    num_packed,                                                                \
                    up_col_offset,                                                             \
                    stride_gu_m,                                                               \
                    stride_p,                                                                  \
                    stride_q_m,                                                                \
                    stride_s_m,                                                                \
                    stride_s_k,                                                                \
                    beta,                                                                      \
                    inv_beta,                                                                  \
                    beta_lin,                                                                  \
                    inv_beta_lin,                                                              \
                    lim_f,                                                                     \
                    eps);                                                                      \
        } else if (!UA && use_row_outer) {                                                     \
            ernie55_situ_glu_prob_fp8_quant_2d_row_kernel<HP, HBL>                             \
                <<<grid_x, block_x, 0, stream>>>(                                              \
                    gu_bf16,                                                                   \
                    row_probs_ptr,                                                             \
                    valid_m_ptr,                                                               \
                    fp8_u8,                                                                    \
                    out_scale_ptr,                                                             \
                    lut_g,                                                                     \
                    num_rows,                                                                  \
                    size_n,                                                                    \
                    up_col_offset,                                                             \
                    stride_gu_m,                                                               \
                    stride_p,                                                                  \
                    stride_q_m,                                                                \
                    stride_s_m,                                                                \
                    stride_s_k,                                                                \
                    beta,                                                                      \
                    inv_beta,                                                                  \
                    beta_lin,                                                                  \
                    lim_bf2,                                                                   \
                    eps);                                                                      \
        } else {                                                                               \
            ernie55_situ_glu_prob_fp8_quant_2d_kernel<HP, HBL, UA>                             \
                <<<grid_x, block_x, 0, stream>>>(                                              \
                    gu_bf16,                                                                   \
                    row_probs_ptr,                                                             \
                    valid_m_ptr,                                                               \
                    fp8_u8,                                                                    \
                    out_scale_ptr,                                                             \
                    lut_g,                                                                     \
                    num_rows,                                                                  \
                    size_n,                                                                    \
                    num_groups,                                                                \
                    num_packed,                                                                \
                    up_col_offset,                                                             \
                    stride_gu_m,                                                               \
                    stride_p,                                                                  \
                    stride_q_m,                                                                \
                    stride_s_m,                                                                \
                    stride_s_k,                                                                \
                    beta,                                                                      \
                    inv_beta,                                                                  \
                    beta_lin,                                                                  \
                    inv_beta_lin,                                                              \
                    lim_f,                                                                     \
                    eps);                                                                      \
        }                                                                                      \
    } while (0)

    if (has_prob) {
        if (has_beta_lin) {
            if (use_approx_tanh) {
                LAUNCH_SITU_2D(true, true, true);
            } else {
                LAUNCH_SITU_2D(true, true, false);
            }
        } else {
            if (use_approx_tanh) {
                LAUNCH_SITU_2D(true, false, true);
            } else {
                LAUNCH_SITU_2D(true, false, false);
            }
        }
    } else {
        if (has_beta_lin) {
            if (use_approx_tanh) {
                LAUNCH_SITU_2D(false, true, true);
            } else {
                LAUNCH_SITU_2D(false, true, false);
            }
        } else {
            if (use_approx_tanh) {
                LAUNCH_SITU_2D(false, false, true);
            } else {
                LAUNCH_SITU_2D(false, false, false);
            }
        }
    }
#undef LAUNCH_SITU_2D

    return static_cast<int>(cudaGetLastError());
}

int launch_ernie55_situ_glu_prob_fp8_quant_masked(
    const void* gate_up_ptr,
    const float* probs_ptr,
    const int32_t* masked_m_ptr,
    void* out_fp8_ptr,
    int32_t* out_scale_ptr,
    int64_t num_experts,
    int64_t m_max,
    int64_t size_n,
    int64_t up_col_offset,
    int64_t stride_gu_e,
    int64_t stride_gu_m,
    int64_t stride_p_e,
    int64_t stride_p_m,
    int64_t stride_mm_e,
    int64_t stride_q_e,
    int64_t stride_q_m,
    int64_t stride_s_e,
    int64_t stride_s_m,
    int64_t stride_s_k,
    float beta,
    bool has_beta_lin,
    float beta_lin,
    float eps,
    int64_t expected_m,
    bool use_approx_tanh,
    cudaStream_t stream) {
    if (num_experts <= 0 || m_max <= 0 || size_n <= 0) {
        return 0;
    }
    const int64_t num_groups = (size_n + 127) / 128;
    const int64_t num_packed = (num_groups + 3) / 4;

    int device_id = -1;
    cudaGetDevice(&device_id);
    const float* lut_g = (!use_approx_tanh) ? get_or_create_situ_lut_g(device_id, beta, stream) : nullptr;

    const bool valid_fast_beta_lin =
        has_beta_lin && std::isfinite(beta_lin) && (beta_lin > 1e-6f) && (beta_lin < 1e20f);
    const float lim_f = valid_fast_beta_lin ? (0.57f * beta_lin) : 0.0f;

    const float inv_beta = 1.0f / beta;
    const float inv_beta_lin = has_beta_lin ? (1.0f / beta_lin) : 0.0f;

    const int64_t base_expected = (expected_m > 0) ? expected_m : std::min<int64_t>(m_max, 4);
    int64_t row_tiles = std::max<int64_t>(base_expected * 2, 4);
    if (row_tiles > m_max) {
        row_tiles = m_max;
    }
    const int64_t max_tiles_z = 32;
    if (row_tiles > max_tiles_z) {
        row_tiles = max_tiles_z;
    }

    const dim3 grid(
        static_cast<unsigned int>(num_packed),
        static_cast<unsigned int>(num_experts),
        static_cast<unsigned int>(row_tiles));
    constexpr int block_x = 128;

    const auto* gu_bf16 = reinterpret_cast<const __nv_bfloat16*>(gate_up_ptr);
    auto* fp8_u8 = reinterpret_cast<uint8_t*>(out_fp8_ptr);

#define LAUNCH_SITU_MASKED(HBL, UA)                                                        \
    ernie55_situ_glu_prob_fp8_quant_masked_kernel<HBL, UA><<<grid, block_x, 0, stream>>>( \
        gu_bf16,                                                                           \
        probs_ptr,                                                                         \
        masked_m_ptr,                                                                      \
        fp8_u8,                                                                            \
        out_scale_ptr,                                                                     \
        m_max,                                                                             \
        size_n,                                                                            \
        num_groups,                                                                        \
        num_packed,                                                                        \
        up_col_offset,                                                                     \
        stride_gu_e,                                                                       \
        stride_gu_m,                                                                       \
        stride_p_e,                                                                        \
        stride_p_m,                                                                        \
        stride_mm_e,                                                                       \
        stride_q_e,                                                                        \
        stride_q_m,                                                                        \
        stride_s_e,                                                                        \
        stride_s_m,                                                                        \
        stride_s_k,                                                                        \
        lut_g,                                                                             \
        beta,                                                                              \
        inv_beta,                                                                          \
        beta_lin,                                                                          \
        inv_beta_lin,                                                                      \
        lim_f,                                                                             \
        eps)

    if (has_beta_lin) {
        if (use_approx_tanh) {
            LAUNCH_SITU_MASKED(true, true);
        } else {
            LAUNCH_SITU_MASKED(true, false);
        }
    } else {
        if (use_approx_tanh) {
            LAUNCH_SITU_MASKED(false, true);
        } else {
            LAUNCH_SITU_MASKED(false, false);
        }
    }
#undef LAUNCH_SITU_MASKED

    return static_cast<int>(cudaGetLastError());
}

template <int ITERS, bool IS_BF16, bool TOPK_NORM>
__global__ void ernie55_router_topk_norm_rho_warp_kernel(
    const void* __restrict__ logits_01_ptr,
    const float* __restrict__ expert_bias_ptr,
    const float* __restrict__ rho_ptr,
    float* __restrict__ probs_out_ptr,
    int32_t* __restrict__ top_indices_out_ptr,
    int64_t num_tokens,
    int num_experts,
    int topk,
    int64_t stride_l_t,
    int64_t stride_p_t,
    int64_t stride_out_t,
    float norm_eps) {
    const int warps_per_cta = static_cast<int>(blockDim.x >> 5);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t warp_stride = static_cast<int64_t>(gridDim.x) * warps_per_cta;

    for (int64_t t = static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp_id;
         t < num_tokens;
         t += warp_stride) {
        float s_arr[ITERS];
        float sb_arr[ITERS];
        uint32_t alive_mask = 0u;

        if constexpr (IS_BF16) {
            const auto* lp = reinterpret_cast<const __nv_bfloat16*>(logits_01_ptr) + t * stride_l_t;
#pragma unroll
            for (int i = 0; i < ITERS; ++i) {
                const int e = lane + 32 * i;
                if (e < num_experts) {
                    const float g0 = __bfloat162float(__ldg(lp + e));
                    const float g1 = __bfloat162float(__ldg(lp + num_experts + e));
                    const float sv = __fdividef(1.0f, 1.0f + __expf(-g0)) + __fdividef(1.0f, 1.0f + __expf(-g1));
                    s_arr[i] = sv;
                    sb_arr[i] = sv + __ldg(expert_bias_ptr + e);
                    alive_mask |= (1u << i);
                } else {
                    s_arr[i] = 0.0f;
                    sb_arr[i] = -INFINITY;
                }
            }
        } else {
            const auto* lp = reinterpret_cast<const float*>(logits_01_ptr) + t * stride_l_t;
#pragma unroll
            for (int i = 0; i < ITERS; ++i) {
                const int e = lane + 32 * i;
                if (e < num_experts) {
                    const float g0 = __ldg(lp + e);
                    const float g1 = __ldg(lp + num_experts + e);
                    const float sv = __fdividef(1.0f, 1.0f + __expf(-g0)) + __fdividef(1.0f, 1.0f + __expf(-g1));
                    s_arr[i] = sv;
                    sb_arr[i] = sv + __ldg(expert_bias_ptr + e);
                    alive_mask |= (1u << i);
                } else {
                    s_arr[i] = 0.0f;
                    sb_arr[i] = -INFINITY;
                }
            }
        }

        int my_win_e = 0;
        float my_win_s = 0.0f;
        for (int k = 0; k < topk; ++k) {
            float best_v = -INFINITY;
            int best_e = INT_MAX;
#pragma unroll
            for (int i = 0; i < ITERS; ++i) {
                if (alive_mask & (1u << i)) {
                    const float v = sb_arr[i];
                    if (best_e == INT_MAX || v > best_v) {
                        best_v = v;
                        best_e = lane + 32 * i;
                    }
                }
            }
#pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
                const int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                if (oe != INT_MAX && (best_e == INT_MAX || ov > best_v || (ov == best_v && oe < best_e))) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            const int win_lane = best_e & 31;
            const int win_i = best_e >> 5;
            float win_s = 0.0f;
            if (lane == win_lane && best_e != INT_MAX) {
                win_s = s_arr[win_i];
                alive_mask &= ~(1u << win_i);
            }
            win_s = __shfl_sync(0xffffffffu, win_s, win_lane);
            if (lane == k) {
                my_win_e = best_e;
                my_win_s = win_s;
            }
        }

        if constexpr (TOPK_NORM) {
            if (topk > 1) {
                float sum_p = (lane < topk) ? my_win_s : 0.0f;
#pragma unroll
                for (int mask = 1; mask <= 16; mask <<= 1) {
                    sum_p += __shfl_xor_sync(0xffffffffu, sum_p, mask);
                }
                my_win_s = __fdividef(my_win_s, sum_p + norm_eps);
            }
        }
        if (lane < topk) {
            probs_out_ptr[t * stride_p_t + lane] = my_win_s * __ldg(rho_ptr + my_win_e);
            top_indices_out_ptr[t * stride_out_t + lane] = static_cast<int32_t>(my_win_e);
        }
    }
}

int launch_ernie55_router_topk_norm_rho(
    const void* logits_01_ptr,
    const float* expert_bias_ptr,
    const float* rho_ptr,
    float* probs_out_ptr,
    int32_t* top_indices_out_ptr,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t topk,
    int64_t stride_l_t,
    int64_t stride_p_t,
    int64_t stride_out_t,
    bool logits_is_bf16,
    bool topk_norm,
    float norm_eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) {
        return 0;
    }
    if (num_experts <= 0 || num_experts > 512 || topk <= 0 || topk > 32 || topk > num_experts) {
        return -1;
    }
    int device_id = 0;
    cudaGetDevice(&device_id);
    const int sm_count = get_device_sm_count(device_id);
    const int warps_per_cta = (num_tokens <= static_cast<int64_t>(sm_count)) ? 1 : 4;
    const int block_x = warps_per_cta * 32;
    const int grid_x =
        static_cast<int>(std::min<int64_t>((num_tokens + warps_per_cta - 1) / warps_per_cta, 65536LL));

    const int e_int = static_cast<int>(num_experts);
    const int k_int = static_cast<int>(topk);

#define LAUNCH_ROUTER_WARP(IT, IB, TN)                                                         \
    ernie55_router_topk_norm_rho_warp_kernel<IT, IB, TN><<<grid_x, block_x, 0, stream>>>(      \
        logits_01_ptr,                                                                         \
        expert_bias_ptr,                                                                       \
        rho_ptr,                                                                               \
        probs_out_ptr,                                                                         \
        top_indices_out_ptr,                                                                   \
        num_tokens,                                                                            \
        e_int,                                                                                 \
        k_int,                                                                                 \
        stride_l_t,                                                                            \
        stride_p_t,                                                                            \
        stride_out_t,                                                                          \
        norm_eps)

#define DISPATCH_ROUTER_ITERS(IB, TN)                                                          \
    do {                                                                                       \
        if (e_int <= 32) {                                                                     \
            LAUNCH_ROUTER_WARP(1, IB, TN);                                                     \
        } else if (e_int <= 64) {                                                              \
            LAUNCH_ROUTER_WARP(2, IB, TN);                                                     \
        } else if (e_int <= 128) {                                                             \
            LAUNCH_ROUTER_WARP(4, IB, TN);                                                     \
        } else if (e_int <= 256) {                                                             \
            LAUNCH_ROUTER_WARP(8, IB, TN);                                                     \
        } else {                                                                               \
            LAUNCH_ROUTER_WARP(16, IB, TN);                                                    \
        }                                                                                      \
    } while (0)

    if (logits_is_bf16) {
        if (topk_norm) {
            DISPATCH_ROUTER_ITERS(true, true);
        } else {
            DISPATCH_ROUTER_ITERS(true, false);
        }
    } else {
        if (topk_norm) {
            DISPATCH_ROUTER_ITERS(false, true);
        } else {
            DISPATCH_ROUTER_ITERS(false, false);
        }
    }
#undef DISPATCH_ROUTER_ITERS
#undef LAUNCH_ROUTER_WARP

    return static_cast<int>(cudaGetLastError());
}

int launch_ernie55_moe_gather_sum_routed(
    const void* down_out_ptr,
    const int32_t* slot_row_idx_ptr,
    void* routed_out_ptr,
    int64_t num_tokens,
    int64_t total_down_rows,
    int64_t hidden_d,
    int64_t topk,
    int64_t stride_d_m,
    int64_t stride_idx_t,
    int64_t stride_r_t,
    bool out_is_fp32,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_d <= 0) {
        return 0;
    }
    constexpr int block_x = 128;
    const auto* down_bf16 = reinterpret_cast<const __nv_bfloat16*>(down_out_ptr);
    int device_id = 0;
    cudaGetDevice(&device_id);
    const int sm_count = get_device_sm_count(device_id);
    const int int_grid_cap = sm_count * 64;
    const int grid_x = static_cast<int>(std::min<int64_t>(num_tokens, static_cast<int64_t>(int_grid_cap)));
    if (out_is_fp32) {
        ernie55_moe_gather_sum_routed_kernel<true><<<grid_x, block_x, 0, stream>>>(
            down_bf16,
            slot_row_idx_ptr,
            routed_out_ptr,
            num_tokens,
            total_down_rows,
            hidden_d,
            topk,
            stride_d_m,
            stride_idx_t,
            stride_r_t);
    } else {
        ernie55_moe_gather_sum_routed_kernel<false><<<grid_x, block_x, 0, stream>>>(
            down_bf16,
            slot_row_idx_ptr,
            routed_out_ptr,
            num_tokens,
            total_down_rows,
            hidden_d,
            topk,
            stride_d_m,
            stride_idx_t,
            stride_r_t);
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_ernie55_moe_prefill_scatter_tokens(
    const void* z_fp8_ptr,
    const void* z_scale_ptr,
    const float* probs_ptr,
    const int32_t* local_ids_ptr,
    const int32_t* slot_intra_off_ptr,
    const int32_t* expert_starts_ptr,
    void* perm_z_fp8_ptr,
    void* perm_z_scale_ptr,
    float* perm_probs_ptr,
    int32_t* slot_row_idx_ptr,
    int64_t num_tokens,
    int64_t topk,
    int64_t hidden_k,
    int64_t scale_k,
    int64_t num_local_experts,
    int64_t stride_zi_m,
    int64_t stride_si_m,
    int64_t stride_si_k,
    int64_t stride_p_t,
    int64_t stride_lid_t,
    int64_t stride_intra_t,
    int64_t stride_zo_m,
    int64_t stride_so_m,
    int64_t stride_so_k,
    int64_t stride_slot_t,
    bool scale_is_i32,
    cudaStream_t stream) {
    if (num_tokens <= 0) {
        return 0;
    }
    const auto* z_in_u8 = reinterpret_cast<const uint8_t*>(z_fp8_ptr);
    auto* z_out_u8 = reinterpret_cast<uint8_t*>(perm_z_fp8_ptr);

    if (topk <= 32) {
        constexpr int block_x = 128;
        constexpr int warps_per_cta = 4;
        int device_id = 0;
        cudaGetDevice(&device_id);
        const int sm_count = get_device_sm_count(device_id);
        const int grid_x = static_cast<int>(std::min<int64_t>(
            (num_tokens + warps_per_cta - 1) / warps_per_cta, static_cast<int64_t>(sm_count) * 64LL));
        if (scale_is_i32) {
            ernie55_moe_prefill_scatter_tokens_warp_kernel<int32_t><<<grid_x, block_x, 0, stream>>>(
                z_in_u8,
                reinterpret_cast<const int32_t*>(z_scale_ptr),
                probs_ptr,
                local_ids_ptr,
                slot_intra_off_ptr,
                expert_starts_ptr,
                z_out_u8,
                reinterpret_cast<int32_t*>(perm_z_scale_ptr),
                perm_probs_ptr,
                slot_row_idx_ptr,
                num_tokens,
                topk,
                hidden_k,
                scale_k,
                num_local_experts,
                stride_zi_m,
                stride_si_m,
                stride_si_k,
                stride_p_t,
                stride_lid_t,
                stride_intra_t,
                stride_zo_m,
                stride_so_m,
                stride_so_k,
                stride_slot_t);
        } else {
            ernie55_moe_prefill_scatter_tokens_warp_kernel<float><<<grid_x, block_x, 0, stream>>>(
                z_in_u8,
                reinterpret_cast<const float*>(z_scale_ptr),
                probs_ptr,
                local_ids_ptr,
                slot_intra_off_ptr,
                expert_starts_ptr,
                z_out_u8,
                reinterpret_cast<float*>(perm_z_scale_ptr),
                perm_probs_ptr,
                slot_row_idx_ptr,
                num_tokens,
                topk,
                hidden_k,
                scale_k,
                num_local_experts,
                stride_zi_m,
                stride_si_m,
                stride_si_k,
                stride_p_t,
                stride_lid_t,
                stride_intra_t,
                stride_zo_m,
                stride_so_m,
                stride_so_k,
                stride_slot_t);
        }
        return static_cast<int>(cudaGetLastError());
    }

    const int block_x = (hidden_k > 2048) ? 256 : 128;
    const int grid_x = static_cast<int>(std::min<int64_t>(num_tokens, 65536));
    if (scale_is_i32) {
        ernie55_moe_prefill_scatter_tokens_kernel<int32_t><<<grid_x, block_x, 0, stream>>>(
            z_in_u8,
            reinterpret_cast<const int32_t*>(z_scale_ptr),
            probs_ptr,
            local_ids_ptr,
            slot_intra_off_ptr,
            expert_starts_ptr,
            z_out_u8,
            reinterpret_cast<int32_t*>(perm_z_scale_ptr),
            perm_probs_ptr,
            slot_row_idx_ptr,
            num_tokens,
            topk,
            hidden_k,
            scale_k,
            num_local_experts,
            stride_zi_m,
            stride_si_m,
            stride_si_k,
            stride_p_t,
            stride_lid_t,
            stride_intra_t,
            stride_zo_m,
            stride_so_m,
            stride_so_k,
            stride_slot_t);
    } else {
        ernie55_moe_prefill_scatter_tokens_kernel<float><<<grid_x, block_x, 0, stream>>>(
            z_in_u8,
            reinterpret_cast<const float*>(z_scale_ptr),
            probs_ptr,
            local_ids_ptr,
            slot_intra_off_ptr,
            expert_starts_ptr,
            z_out_u8,
            reinterpret_cast<float*>(perm_z_scale_ptr),
            perm_probs_ptr,
            slot_row_idx_ptr,
            num_tokens,
            topk,
            hidden_k,
            scale_k,
            num_local_experts,
            stride_zi_m,
            stride_si_m,
            stride_si_k,
            stride_p_t,
            stride_lid_t,
            stride_intra_t,
            stride_zo_m,
            stride_so_m,
            stride_so_k,
            stride_slot_t);
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_ernie55_moe_prefill_count_and_offset(
    const int32_t* top_indices_ptr,
    int32_t* local_ids_ptr,
    int32_t* slot_intra_off_ptr,
    int32_t* expert_counts_ptr,
    int64_t expert_start_id,
    int64_t num_local_experts,
    int64_t total_entries,
    cudaStream_t stream) {
    if (total_entries <= 0) {
        return 0;
    }
    constexpr int block_x = 256;
    const size_t smem_bytes = static_cast<size_t>(num_local_experts) * sizeof(int32_t);

    if (total_entries >= 131072) {
        constexpr int kItems = 8;
        const int64_t tile = static_cast<int64_t>(block_x) * kItems;
        const int grid_x = static_cast<int>((total_entries + tile - 1) / tile);
        ernie55_moe_prefill_count_and_offset_kernel<kItems><<<grid_x, block_x, smem_bytes, stream>>>(
            top_indices_ptr,
            local_ids_ptr,
            slot_intra_off_ptr,
            expert_counts_ptr,
            expert_start_id,
            num_local_experts,
            total_entries);
    } else if (total_entries >= 16384) {
        constexpr int kItems = 4;
        const int64_t tile = static_cast<int64_t>(block_x) * kItems;
        const int grid_x = static_cast<int>((total_entries + tile - 1) / tile);
        ernie55_moe_prefill_count_and_offset_kernel<kItems><<<grid_x, block_x, smem_bytes, stream>>>(
            top_indices_ptr,
            local_ids_ptr,
            slot_intra_off_ptr,
            expert_counts_ptr,
            expert_start_id,
            num_local_experts,
            total_entries);
    } else {
        constexpr int kItems = 1;
        const int64_t tile = static_cast<int64_t>(block_x) * kItems;
        const int grid_x = static_cast<int>((total_entries + tile - 1) / tile);
        ernie55_moe_prefill_count_and_offset_kernel<kItems><<<grid_x, block_x, smem_bytes, stream>>>(
            top_indices_ptr,
            local_ids_ptr,
            slot_intra_off_ptr,
            expert_counts_ptr,
            expert_start_id,
            num_local_experts,
            total_entries);
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_ernie55_ensure_situ_lut_g(float beta, cudaStream_t stream) {
    int device_id = -1;
    if (cudaGetDevice(&device_id) != cudaSuccess) {
        return static_cast<int>(cudaGetLastError());
    }
    const float* lut = get_or_create_situ_lut_g(device_id, beta, stream);
    return (lut != nullptr) ? 0 : static_cast<int>(cudaErrorInvalidValue);
}

}  // namespace rtp_llm
