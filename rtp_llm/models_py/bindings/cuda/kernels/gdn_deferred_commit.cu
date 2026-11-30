#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_deferred_commit.h"

#include "rtp_llm/cpp/utils/AssertUtils.h"

#include <algorithm>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace rtp_llm {
namespace {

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

// 5-round Philox-2x32 counter-based PRNG returning 64 uniform pseudo-random bits.
__device__ __forceinline__ uint2 philox2x32(uint32_t ctr0, uint32_t ctr1, uint32_t key) {
    constexpr uint32_t kPhiloxM = 0xD256D193u;
    constexpr uint32_t kPhiloxW = 0x9E3779B9u;
#pragma unroll
    for (int round = 0; round < 5; ++round) {
        const uint32_t hi = __umulhi(ctr1, kPhiloxM);
        const uint32_t lo = ctr1 * kPhiloxM;
        ctr1              = hi ^ key ^ ctr0;
        ctr0              = lo;
        key += kPhiloxW;
    }
    return make_uint2(ctr0, ctr1);
}

template<typename StateT>
__device__ __forceinline__ StateT fromFloatStochastic(float v, uint16_t rng16);

template<>
__device__ __forceinline__ __nv_bfloat16 fromFloatStochastic<__nv_bfloat16>(float v, uint16_t rng16) {
    uint32_t       bits     = __float_as_uint(v);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits >= 0x7F7F0000u) {
        return __float2bfloat16_rn(v);
    }
    bits += static_cast<uint32_t>(rng16);
    return __ushort_as_bfloat16(static_cast<uint16_t>(bits >> 16));
}

template<>
__device__ __forceinline__ __half fromFloatStochastic<__half>(float v, uint16_t rng16) {
    uint32_t       bits     = __float_as_uint(v);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits >= 0x477FE000u) {
        return __float2half_rn(v);
    }
    if (abs_bits >= 0x38800000u) {
        // Normal FP16 range [2^-14, 65504): 3-instruction stochastic round over 13 discarded mantissa bits.
        bits += static_cast<uint32_t>(rng16 & 0x1FFFu);
        return __float2half_rz(__uint_as_float(bits));
    }
    // Subnormal FP16 range (-2^-14, 2^-14): uniform grid step 2^-24.
    const float    abs_scaled = fabsf(v) * 0x1.0p+24f;
    const float    q          = floorf(abs_scaled);
    const float    frac       = abs_scaled - q;
    const uint16_t round_up   = (frac > (static_cast<float>(rng16) * 0x1.0p-16f)) ? 1u : 0u;
    const uint16_t sign_bit   = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint16_t mag        = static_cast<uint16_t>(q) + round_up;
    return __ushort_as_half(static_cast<uint16_t>(sign_bit | mag));
}

template<typename StateT>
__device__ __forceinline__ void unpackVec4(uint2 v2, float (&dst)[4]) {
    if constexpr (std::is_same_v<StateT, __half>) {
        __half2 lo, hi;
        static_assert(sizeof(__half2) == sizeof(uint32_t));
        std::memcpy(&lo, &v2.x, sizeof(uint32_t));
        std::memcpy(&hi, &v2.y, sizeof(uint32_t));
        const float2 f0 = __half22float2(lo);
        const float2 f1 = __half22float2(hi);
        dst[0]          = f0.x;
        dst[1]          = f0.y;
        dst[2]          = f1.x;
        dst[3]          = f1.y;
    } else {
        __nv_bfloat162 lo, hi;
        static_assert(sizeof(__nv_bfloat162) == sizeof(uint32_t));
        std::memcpy(&lo, &v2.x, sizeof(uint32_t));
        std::memcpy(&hi, &v2.y, sizeof(uint32_t));
        const float2 f0 = __bfloat1622float2(lo);
        const float2 f1 = __bfloat1622float2(hi);
        dst[0]          = f0.x;
        dst[1]          = f0.y;
        dst[2]          = f1.x;
        dst[3]          = f1.y;
    }
}

template<typename StateT, bool StochasticRound>
__device__ __forceinline__ uint2 packVec4(const float (&vals)[4],
                                          uint32_t layer_idx,
                                          uint32_t b,
                                          uint32_t hv,
                                          uint32_t v_row,
                                          uint32_t k_start,
                                          uint32_t step_pos) {
    uint2 out;
    if constexpr (StochasticRound) {
        const uint32_t ctr0 = step_pos;
        const uint32_t ctr1 = (v_row << 10) | (k_start & 0x3FFu);
        const uint32_t key  = (layer_idx * 0x9E3779B9u) ^ (hv << 16) ^ b;
        const uint2    rnd  = philox2x32(ctr0, ctr1, key);
        const StateT   s0   = fromFloatStochastic<StateT>(vals[0], static_cast<uint16_t>(rnd.x & 0xFFFFu));
        const StateT   s1   = fromFloatStochastic<StateT>(vals[1], static_cast<uint16_t>(rnd.x >> 16));
        const StateT   s2   = fromFloatStochastic<StateT>(vals[2], static_cast<uint16_t>(rnd.y & 0xFFFFu));
        const StateT   s3   = fromFloatStochastic<StateT>(vals[3], static_cast<uint16_t>(rnd.y >> 16));
        uint16_t       u[4];
        if constexpr (std::is_same_v<StateT, __half>) {
            u[0] = __half_as_ushort(s0);
            u[1] = __half_as_ushort(s1);
            u[2] = __half_as_ushort(s2);
            u[3] = __half_as_ushort(s3);
        } else {
            u[0] = __bfloat16_as_ushort(s0);
            u[1] = __bfloat16_as_ushort(s1);
            u[2] = __bfloat16_as_ushort(s2);
            u[3] = __bfloat16_as_ushort(s3);
        }
        out.x = static_cast<uint32_t>(u[0]) | (static_cast<uint32_t>(u[1]) << 16);
        out.y = static_cast<uint32_t>(u[2]) | (static_cast<uint32_t>(u[3]) << 16);
    } else {
        if constexpr (std::is_same_v<StateT, __half>) {
            const __half2 lo = __floats2half2_rn(vals[0], vals[1]);
            const __half2 hi = __floats2half2_rn(vals[2], vals[3]);
            std::memcpy(&out.x, &lo, sizeof(uint32_t));
            std::memcpy(&out.y, &hi, sizeof(uint32_t));
        } else {
            const __nv_bfloat162 lo = __floats2bfloat162_rn(vals[0], vals[1]);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(vals[2], vals[3]);
            std::memcpy(&out.x, &lo, sizeof(uint32_t));
            std::memcpy(&out.y, &hi, sizeof(uint32_t));
        }
    }
    return out;
}

template<typename StateT, typename ValT, int K_CHUNKS, bool StochasticRound = false>
__global__ void commitDeferredGdnSsmKernel(const GdnLayerCommitDesc* __restrict__ descs,
                                           int32_t num_layers,
                                           int32_t max_nv_ctas,
                                           const int32_t* __restrict__ accept_lengths,
                                           const int32_t* __restrict__ seq_lengths_plus_1,
                                           const int32_t* __restrict__ block_map,
                                           int64_t block_map_stride,
                                           int64_t block_map_width,
                                           int64_t seq_size_per_block,
                                           int64_t min_valid_block_id,
                                           bool    write_to_spec_slot) {
    constexpr int32_t kWarpSize = 32;
    constexpr int32_t kRowsWarp = 4;
    constexpr int32_t kRowsCta  = 16;  // 4 warps * 4 rows

    const int32_t layer_idx = static_cast<int32_t>(blockIdx.x) / max_nv_ctas;
    const int32_t nv        = static_cast<int32_t>(blockIdx.x) - layer_idx * max_nv_ctas;
    const int32_t b         = static_cast<int32_t>(blockIdx.y);
    const int32_t hv        = static_cast<int32_t>(blockIdx.z);
    if (layer_idx >= num_layers) {
        return;
    }

    const GdnLayerCommitDesc desc = descs[layer_idx];
    if (hv >= desc.HV) {
        return;
    }

    const int32_t warp_id = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane    = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t v_base  = nv * kRowsCta + warp_id * kRowsWarp;
    if (v_base >= desc.V) {
        return;
    }

    const int32_t seq_len_p1 = seq_lengths_plus_1[b];
    const int32_t accept     = accept_lengths[b];
    if (seq_len_p1 <= 0 || accept <= 0 || accept > desc.cap_T || b >= desc.cap_B) {
        return;
    }

    const int32_t* __restrict__ bm_row  = block_map + static_cast<int64_t>(b) * block_map_stride;
    const bool    has_prior             = (seq_len_p1 >= 2);
    const int64_t load_off              = has_prior ? ((static_cast<int64_t>(seq_len_p1) - 2) / seq_size_per_block) : 0;
    if (load_off < 0 || load_off >= block_map_width) {
        return;
    }
    const int64_t read_block_id = static_cast<int64_t>(bm_row[load_off]);
    if (read_block_id < min_valid_block_id) {
        return;
    }

    StateT*       ssm_cache = reinterpret_cast<StateT*>(desc.ssm_cache_ptr);
    const ValT*   stash_v   = reinterpret_cast<const ValT*>(desc.stash_v_ptr);
    const float*  stash_k   = desc.stash_k_ptr;
    const float*  stash_g   = desc.stash_exp_g_ptr;
    const float*  stash_bt  = desc.stash_beta_ptr;
    const int32_t K         = desc.K;
    const int32_t V         = desc.V;
    const int32_t group_sz  = desc.HV / desc.H;
    const int32_t i_h       = hv / group_sz;
    const int64_t hv_off    = static_cast<int64_t>(hv) * static_cast<int64_t>(V) * static_cast<int64_t>(K);
    const int32_t k_start   = lane * K_CHUNKS;

    float h[kRowsWarp][K_CHUNKS];
    const bool k_full_vec4 = (K_CHUNKS == 4) && ((K & 3) == 0) && (k_start + 3 < K);
    const bool k_full_vec8 = (K_CHUNKS == 8) && ((K & 7) == 0) && (k_start + 7 < K);

    if (has_prior) {
        const StateT* h0_hv = ssm_cache + read_block_id * desc.ssm_stride_block + hv_off;
#pragma unroll
        for (int r = 0; r < kRowsWarp; ++r) {
            const int32_t v_row = v_base + r;
            if (v_row < V) {
                const StateT* row_ptr = h0_hv + static_cast<int64_t>(v_row) * K + k_start;
                if constexpr (std::is_same_v<StateT, float> && K_CHUNKS == 4) {
                    if (k_full_vec4 && (reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0) {
                        const float4 v4 = *reinterpret_cast<const float4*>(row_ptr);
                        h[r][0]         = v4.x;
                        h[r][1]         = v4.y;
                        h[r][2]         = v4.z;
                        h[r][3]         = v4.w;
                        continue;
                    }
                } else if constexpr (sizeof(StateT) == 2 && K_CHUNKS == 4) {
                    if (k_full_vec4 && (reinterpret_cast<uintptr_t>(row_ptr) & 7) == 0) {
                        const uint2 v2 = *reinterpret_cast<const uint2*>(row_ptr);
                        float       tmp[4];
                        unpackVec4<StateT>(v2, tmp);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            h[r][c] = tmp[c];
                        }
                        continue;
                    }
                } else if constexpr (sizeof(StateT) == 2 && K_CHUNKS == 8) {
                    if (k_full_vec8 && (reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0) {
                        const uint4 v4 = *reinterpret_cast<const uint4*>(row_ptr);
                        float       lo[4], hi[4];
                        unpackVec4<StateT>(make_uint2(v4.x, v4.y), lo);
                        unpackVec4<StateT>(make_uint2(v4.z, v4.w), hi);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            h[r][c]     = lo[c];
                            h[r][4 + c] = hi[c];
                        }
                        continue;
                    }
                }
#pragma unroll
                for (int c = 0; c < K_CHUNKS; ++c) {
                    const int32_t k_idx = k_start + c;
                    h[r][c]             = (k_idx < K) ? toFloat(row_ptr[c]) : 0.0f;
                }
            } else {
#pragma unroll
                for (int c = 0; c < K_CHUNKS; ++c) {
                    h[r][c] = 0.0f;
                }
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < kRowsWarp; ++r) {
#pragma unroll
            for (int c = 0; c < K_CHUNKS; ++c) {
                h[r][c] = 0.0f;
            }
        }
    }

    const int64_t sk_base = static_cast<int64_t>(b) * desc.stash_k_stride_b + static_cast<int64_t>(i_h) * K + k_start;
    const int64_t sv_base =
        static_cast<int64_t>(b) * desc.stash_v_stride_b + static_cast<int64_t>(hv) * V + static_cast<int64_t>(v_base);
    const int64_t sg_base = static_cast<int64_t>(b) * desc.stash_g_stride_b + static_cast<int64_t>(hv);
    const int64_t sb_base = static_cast<int64_t>(b) * desc.stash_beta_stride_b + static_cast<int64_t>(hv);

    for (int32_t t = 0; t < accept; ++t) {
        const float* sk_ptr = stash_k + sk_base + static_cast<int64_t>(t) * desc.stash_k_stride_t;
        float        kv[K_CHUNKS];
        if constexpr (K_CHUNKS == 4) {
            if (k_full_vec4 && (reinterpret_cast<uintptr_t>(sk_ptr) & 15) == 0) {
                const float4 k4 = *reinterpret_cast<const float4*>(sk_ptr);
                kv[0]           = k4.x;
                kv[1]           = k4.y;
                kv[2]           = k4.z;
                kv[3]           = k4.w;
            } else {
#pragma unroll
                for (int c = 0; c < K_CHUNKS; ++c) {
                    kv[c] = (k_start + c < K) ? sk_ptr[c] : 0.0f;
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < K_CHUNKS; ++c) {
                kv[c] = (k_start + c < K) ? sk_ptr[c] : 0.0f;
            }
        }

        const float exp_g = stash_g[sg_base + static_cast<int64_t>(t) * desc.stash_g_stride_t];
        const float beta  = stash_bt[sb_base + static_cast<int64_t>(t) * desc.stash_beta_stride_t];

        const ValT* sv_ptr = stash_v + sv_base + static_cast<int64_t>(t) * desc.stash_v_stride_t;
        float       v_in[kRowsWarp];
#pragma unroll
        for (int r = 0; r < kRowsWarp; ++r) {
            v_in[r] = (v_base + r < V) ? toFloat(sv_ptr[r]) : 0.0f;
        }

#pragma unroll
        for (int r = 0; r < kRowsWarp; ++r) {
            float partial = 0.0f;
#pragma unroll
            for (int c = 0; c < K_CHUNKS; ++c) {
                h[r][c] *= exp_g;
                partial += h[r][c] * kv[c];
            }
#pragma unroll
            for (int mask = kWarpSize >> 1; mask > 0; mask >>= 1) {
                partial += __shfl_xor_sync(0xffffffff, partial, mask);
            }
            const float dv = (v_in[r] - partial) * beta;
#pragma unroll
            for (int c = 0; c < K_CHUNKS; ++c) {
                h[r][c] += dv * kv[c];
            }
        }

        const bool is_last = (t == accept - 1);
        const bool is_cp   = ((static_cast<int64_t>(seq_len_p1) + t) % seq_size_per_block) == 0;
        if (is_last || is_cp) {
            const int64_t base_write_off = (static_cast<int64_t>(seq_len_p1) - 1) / seq_size_per_block;
            const int64_t slot_off =
                write_to_spec_slot ? (base_write_off + t) :
                                     ((static_cast<int64_t>(seq_len_p1) + t - 1) / seq_size_per_block);
            if (slot_off >= 0 && slot_off < block_map_width) {
                const int64_t write_block_id = static_cast<int64_t>(bm_row[slot_off]);
                if (write_block_id >= min_valid_block_id) {
                    StateT*        ht_hv    = ssm_cache + write_block_id * desc.ssm_stride_block + hv_off;
                    const uint32_t step_pos = static_cast<uint32_t>(seq_len_p1 + t);
#pragma unroll
                    for (int r = 0; r < kRowsWarp; ++r) {
                        const int32_t v_row = v_base + r;
                        if (v_row < V) {
                            StateT* row_ptr = ht_hv + static_cast<int64_t>(v_row) * K + k_start;
                            if constexpr (std::is_same_v<StateT, float> && K_CHUNKS == 4) {
                                if (k_full_vec4 && (reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0) {
                                    *reinterpret_cast<float4*>(row_ptr) =
                                        make_float4(h[r][0], h[r][1], h[r][2], h[r][3]);
                                    continue;
                                }
                            } else if constexpr (sizeof(StateT) == 2 && K_CHUNKS == 4) {
                                if (k_full_vec4 && (reinterpret_cast<uintptr_t>(row_ptr) & 7) == 0) {
                                    const float vals[4] = {h[r][0], h[r][1], h[r][2], h[r][3]};
                                    *reinterpret_cast<uint2*>(row_ptr) =
                                        packVec4<StateT, StochasticRound>(vals,
                                                                          static_cast<uint32_t>(layer_idx),
                                                                          static_cast<uint32_t>(b),
                                                                          static_cast<uint32_t>(hv),
                                                                          static_cast<uint32_t>(v_row),
                                                                          static_cast<uint32_t>(k_start),
                                                                          step_pos);
                                    continue;
                                }
                            } else if constexpr (sizeof(StateT) == 2 && K_CHUNKS == 8) {
                                if (k_full_vec8 && (reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0) {
                                    const float lo_vals[4] = {h[r][0], h[r][1], h[r][2], h[r][3]};
                                    const float hi_vals[4] = {h[r][4], h[r][5], h[r][6], h[r][7]};
                                    const uint2 lo_u2 =
                                        packVec4<StateT, StochasticRound>(lo_vals,
                                                                          static_cast<uint32_t>(layer_idx),
                                                                          static_cast<uint32_t>(b),
                                                                          static_cast<uint32_t>(hv),
                                                                          static_cast<uint32_t>(v_row),
                                                                          static_cast<uint32_t>(k_start),
                                                                          step_pos);
                                    const uint2 hi_u2 =
                                        packVec4<StateT, StochasticRound>(hi_vals,
                                                                          static_cast<uint32_t>(layer_idx),
                                                                          static_cast<uint32_t>(b),
                                                                          static_cast<uint32_t>(hv),
                                                                          static_cast<uint32_t>(v_row),
                                                                          static_cast<uint32_t>(k_start + 4),
                                                                          step_pos);
                                    *reinterpret_cast<uint4*>(row_ptr) = make_uint4(lo_u2.x, lo_u2.y, hi_u2.x, hi_u2.y);
                                    continue;
                                }
                            }
                            if constexpr (StochasticRound && sizeof(StateT) == 2) {
                                const uint32_t key =
                                    (static_cast<uint32_t>(layer_idx) * 0x9E3779B9u)
                                    ^ (static_cast<uint32_t>(hv) << 16) ^ static_cast<uint32_t>(b);
                                uint2 rnd_lo = philox2x32(
                                    step_pos,
                                    (static_cast<uint32_t>(v_row) << 10) | (static_cast<uint32_t>(k_start) & 0x3FFu),
                                    key);
                                uint2 rnd_hi = make_uint2(0, 0);
                                if constexpr (K_CHUNKS > 4) {
                                    rnd_hi = philox2x32(
                                        step_pos,
                                        (static_cast<uint32_t>(v_row) << 10)
                                            | (static_cast<uint32_t>(k_start + 4) & 0x3FFu),
                                        key);
                                }
#pragma unroll
                                for (int c = 0; c < K_CHUNKS; ++c) {
                                    if (k_start + c < K) {
                                        const uint2&   rnd_src = (c < 4) ? rnd_lo : rnd_hi;
                                        const uint32_t word    = ((c & 2) == 0) ? rnd_src.x : rnd_src.y;
                                        const uint16_t rng16 =
                                            static_cast<uint16_t>((c & 1) == 0 ? (word & 0xFFFFu) : (word >> 16));
                                        row_ptr[c] = fromFloatStochastic<StateT>(h[r][c], rng16);
                                    }
                                }
                            } else {
#pragma unroll
                                for (int c = 0; c < K_CHUNKS; ++c) {
                                    if (k_start + c < K) {
                                        row_ptr[c] = fromFloat<StateT>(h[r][c]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

template<typename ConvT>
__global__ void commitDeferredGdnConvKernel(const GdnLayerCommitDesc* __restrict__ descs,
                                            int32_t num_layers,
                                            int32_t max_dim_ctas,
                                            const int32_t* __restrict__ accept_lengths,
                                            const int32_t* __restrict__ seq_lengths_plus_1,
                                            const int32_t* __restrict__ block_map,
                                            int64_t block_map_stride,
                                            int64_t block_map_width,
                                            int64_t seq_size_per_block,
                                            int64_t min_valid_block_id,
                                            bool    write_to_spec_slot) {
    const int32_t layer_idx = static_cast<int32_t>(blockIdx.x) / max_dim_ctas;
    const int32_t dim_cta   = static_cast<int32_t>(blockIdx.x) - layer_idx * max_dim_ctas;
    const int32_t b         = static_cast<int32_t>(blockIdx.y);
    const int32_t d         = dim_cta * 256 + static_cast<int32_t>(threadIdx.x);
    if (layer_idx >= num_layers) {
        return;
    }

    const GdnLayerCommitDesc desc      = descs[layer_idx];
    const int32_t            state_len = desc.conv_state_len;
    if (d >= desc.conv_dim || state_len <= 0 || state_len > 5) {
        return;
    }

    const int32_t seq_len_p1 = seq_lengths_plus_1[b];
    const int32_t accept     = accept_lengths[b];
    if (seq_len_p1 <= 0 || accept <= 0 || accept > desc.cap_T || b >= desc.cap_B) {
        return;
    }

    const int32_t* __restrict__ bm_row  = block_map + static_cast<int64_t>(b) * block_map_stride;
    const bool    has_prior             = (seq_len_p1 >= 2);
    const int64_t load_off              = has_prior ? ((static_cast<int64_t>(seq_len_p1) - 2) / seq_size_per_block) : 0;
    if (load_off < 0 || load_off >= block_map_width) {
        return;
    }
    const int64_t read_block_id = static_cast<int64_t>(bm_row[load_off]);
    if (read_block_id < min_valid_block_id) {
        return;
    }

    ConvT*       conv_cache = reinterpret_cast<ConvT*>(desc.conv_cache_ptr);
    const ConvT* stash_x    = reinterpret_cast<const ConvT*>(desc.stash_x_ptr);

    ConvT col[5];
    if (has_prior) {
        const ConvT* src_base = conv_cache + read_block_id * desc.conv_stride_block + d;
#pragma unroll
        for (int s = 0; s < 5; ++s) {
            if (s < state_len) {
                col[s] = src_base[static_cast<int64_t>(s) * desc.conv_dim];
            }
        }
    } else {
        const ConvT zero_val = fromFloat<ConvT>(0.0f);
#pragma unroll
        for (int s = 0; s < 5; ++s) {
            col[s] = zero_val;
        }
    }

    const int64_t sx_base = static_cast<int64_t>(b) * desc.stash_x_stride_b + d;
    for (int32_t t = 0; t < accept; ++t) {
        const bool is_last = (t == accept - 1);
        const bool is_cp   = ((static_cast<int64_t>(seq_len_p1) + t) % seq_size_per_block) == 0;
        if (!is_last && !is_cp) {
            continue;
        }
        const int64_t base_write_off = (static_cast<int64_t>(seq_len_p1) - 1) / seq_size_per_block;
        const int64_t slot_off =
            write_to_spec_slot ? (base_write_off + t) :
                                 ((static_cast<int64_t>(seq_len_p1) + t - 1) / seq_size_per_block);
        if (slot_off < 0 || slot_off >= block_map_width) {
            continue;
        }
        const int64_t write_block_id = static_cast<int64_t>(bm_row[slot_off]);
        if (write_block_id < min_valid_block_id) {
            continue;
        }

        const int32_t step_accept = t + 1;
        ConvT*        dst_base    = conv_cache + write_block_id * desc.conv_stride_block + d;
#pragma unroll
        for (int s = 0; s < 5; ++s) {
            if (s < state_len) {
                const int32_t src_idx = step_accept + s;
                if (src_idx < state_len) {
                    dst_base[static_cast<int64_t>(s) * desc.conv_dim] = col[src_idx];
                } else {
                    const int32_t x_tok = src_idx - state_len;
                    dst_base[static_cast<int64_t>(s) * desc.conv_dim] =
                        stash_x[sx_base + static_cast<int64_t>(x_tok) * desc.stash_x_stride_t];
                }
            }
        }
    }
}

// H20 SM90 vectorized deferred SSM commit kernel:
// - 256 threads/CTA (16 half-warps x 16 lanes), 4 V-rows/half-warp = 64 V-rows/CTA (4x metadata/k-load reuse)
// - 8 K-elements/lane -> 16B streaming __ldcs/__stcs (uint4 for BF16/FP16, 2x float4 for FP32)
// - __ldg vector loads on stash_k and stash_v
template<typename StateT, typename ValT, bool StochasticRound = false>
__global__ void __launch_bounds__(256) commitDeferredGdnSsmVecKernel(const GdnLayerCommitDesc* __restrict__ descs,
                                                                     int32_t num_layers,
                                                                     int32_t max_nv_ctas,
                                                                     const int32_t* __restrict__ accept_lengths,
                                                                     const int32_t* __restrict__ seq_lengths_plus_1,
                                                                     const int32_t* __restrict__ block_map,
                                                                     int64_t block_map_stride,
                                                                     int64_t block_map_width,
                                                                     int64_t seq_size_per_block,
                                                                     int64_t min_valid_block_id,
                                                                     bool    write_to_spec_slot) {
    constexpr int32_t kRowsHalfWarp = 4;
    constexpr int32_t kRowsCta      = 64;  // 16 half-warps * 4 rows
    constexpr int32_t kColsPerLane  = 8;

    const int32_t layer_idx = static_cast<int32_t>(blockIdx.x) / max_nv_ctas;
    const int32_t nv        = static_cast<int32_t>(blockIdx.x) - layer_idx * max_nv_ctas;
    const int32_t b         = static_cast<int32_t>(blockIdx.y);
    const int32_t hv        = static_cast<int32_t>(blockIdx.z);
    if (layer_idx >= num_layers) {
        return;
    }

    const GdnLayerCommitDesc desc = descs[layer_idx];
    if (hv >= desc.HV) {
        return;
    }

    const int32_t tid       = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id   = tid >> 5;
    const int32_t half_warp = tid >> 4;
    const int32_t half_lane = tid & 15;
    const int32_t v_warp    = nv * kRowsCta + warp_id * 8;
    if (v_warp >= desc.V) {
        return;
    }
    const int32_t v_base = nv * kRowsCta + half_warp * kRowsHalfWarp;

    const int32_t seq_len_p1 = seq_lengths_plus_1[b];
    const int32_t accept     = accept_lengths[b];
    if (seq_len_p1 <= 0 || accept <= 0 || accept > desc.cap_T || b >= desc.cap_B) {
        return;
    }

    const int32_t* __restrict__ bm_row = block_map + static_cast<int64_t>(b) * block_map_stride;
    const bool    has_prior            = (seq_len_p1 >= 2);
    const int64_t load_off             = has_prior ? ((static_cast<int64_t>(seq_len_p1) - 2) / seq_size_per_block) : 0;
    if (load_off < 0 || load_off >= block_map_width) {
        return;
    }
    const int64_t read_block_id = static_cast<int64_t>(bm_row[load_off]);
    if (read_block_id < min_valid_block_id) {
        return;
    }

    StateT*       ssm_cache = reinterpret_cast<StateT*>(desc.ssm_cache_ptr);
    const ValT*   stash_v   = reinterpret_cast<const ValT*>(desc.stash_v_ptr);
    const float*  stash_k   = desc.stash_k_ptr;
    const float*  stash_g   = desc.stash_exp_g_ptr;
    const float*  stash_bt  = desc.stash_beta_ptr;
    const int32_t K         = desc.K;
    const int32_t V         = desc.V;
    const int32_t group_sz  = desc.HV / desc.H;
    const int32_t i_h       = hv / group_sz;
    const int64_t hv_off    = static_cast<int64_t>(hv) * static_cast<int64_t>(V) * static_cast<int64_t>(K);
    const int32_t k_start   = half_lane * kColsPerLane;
    const bool    k_full_8  = ((K & 7) == 0) && (k_start + 7 < K);

    float h[kRowsHalfWarp][kColsPerLane];
    if (has_prior) {
        const StateT* h0_hv = ssm_cache + read_block_id * desc.ssm_stride_block + hv_off;
#pragma unroll
        for (int r = 0; r < kRowsHalfWarp; ++r) {
            const int32_t v_row = v_base + r;
            if (v_row < V) {
                const StateT* row_ptr = h0_hv + static_cast<int64_t>(v_row) * K + k_start;
                if constexpr (std::is_same_v<StateT, float>) {
                    if (k_full_8 && (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                        const float4 v_lo = __ldcs(reinterpret_cast<const float4*>(row_ptr));
                        const float4 v_hi = __ldcs(reinterpret_cast<const float4*>(row_ptr + 4));
                        h[r][0]           = v_lo.x;
                        h[r][1]           = v_lo.y;
                        h[r][2]           = v_lo.z;
                        h[r][3]           = v_lo.w;
                        h[r][4]           = v_hi.x;
                        h[r][5]           = v_hi.y;
                        h[r][6]           = v_hi.z;
                        h[r][7]           = v_hi.w;
                        continue;
                    }
                } else {
                    if (k_full_8 && (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                        const uint4 v4 = __ldcs(reinterpret_cast<const uint4*>(row_ptr));
                        float       lo[4], hi[4];
                        unpackVec4<StateT>(make_uint2(v4.x, v4.y), lo);
                        unpackVec4<StateT>(make_uint2(v4.z, v4.w), hi);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            h[r][c]     = lo[c];
                            h[r][4 + c] = hi[c];
                        }
                        continue;
                    }
                }
#pragma unroll
                for (int c = 0; c < kColsPerLane; ++c) {
                    const int32_t k_idx = k_start + c;
                    h[r][c]             = (k_idx < K) ? toFloat(row_ptr[c]) : 0.0f;
                }
            } else {
#pragma unroll
                for (int c = 0; c < kColsPerLane; ++c) {
                    h[r][c] = 0.0f;
                }
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < kRowsHalfWarp; ++r) {
#pragma unroll
            for (int c = 0; c < kColsPerLane; ++c) {
                h[r][c] = 0.0f;
            }
        }
    }

    const int64_t sk_base = static_cast<int64_t>(b) * desc.stash_k_stride_b + static_cast<int64_t>(i_h) * K + k_start;
    const int64_t sv_base =
        static_cast<int64_t>(b) * desc.stash_v_stride_b + static_cast<int64_t>(hv) * V + static_cast<int64_t>(v_base);
    const int64_t sg_base = static_cast<int64_t>(b) * desc.stash_g_stride_b + static_cast<int64_t>(hv);
    const int64_t sb_base = static_cast<int64_t>(b) * desc.stash_beta_stride_b + static_cast<int64_t>(hv);

    for (int32_t t = 0; t < accept; ++t) {
        const float* sk_ptr = stash_k + sk_base + static_cast<int64_t>(t) * desc.stash_k_stride_t;
        float        kv[kColsPerLane];
        if (k_full_8 && (reinterpret_cast<uintptr_t>(sk_ptr) & 15u) == 0u) {
            const float4 k_lo = __ldg(reinterpret_cast<const float4*>(sk_ptr));
            const float4 k_hi = __ldg(reinterpret_cast<const float4*>(sk_ptr + 4));
            kv[0]             = k_lo.x;
            kv[1]             = k_lo.y;
            kv[2]             = k_lo.z;
            kv[3]             = k_lo.w;
            kv[4]             = k_hi.x;
            kv[5]             = k_hi.y;
            kv[6]             = k_hi.z;
            kv[7]             = k_hi.w;
        } else {
#pragma unroll
            for (int c = 0; c < kColsPerLane; ++c) {
                kv[c] = (k_start + c < K) ? __ldg(sk_ptr + c) : 0.0f;
            }
        }

        const float exp_g = __ldg(stash_g + sg_base + static_cast<int64_t>(t) * desc.stash_g_stride_t);
        const float beta  = __ldg(stash_bt + sb_base + static_cast<int64_t>(t) * desc.stash_beta_stride_t);

        const ValT* sv_ptr = stash_v + sv_base + static_cast<int64_t>(t) * desc.stash_v_stride_t;
        float       v_in[kRowsHalfWarp];
        if constexpr (sizeof(ValT) == 2) {
            if ((v_base + 3 < V) && (reinterpret_cast<uintptr_t>(sv_ptr) & 7u) == 0u) {
                const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr));
                unpackVec4<ValT>(v2, v_in);
            } else {
#pragma unroll
                for (int r = 0; r < kRowsHalfWarp; ++r) {
                    v_in[r] = (v_base + r < V) ? toFloat(__ldg(sv_ptr + r)) : 0.0f;
                }
            }
        } else {
            if ((v_base + 3 < V) && (reinterpret_cast<uintptr_t>(sv_ptr) & 15u) == 0u) {
                const float4 v4 = __ldg(reinterpret_cast<const float4*>(sv_ptr));
                v_in[0]         = v4.x;
                v_in[1]         = v4.y;
                v_in[2]         = v4.z;
                v_in[3]         = v4.w;
            } else {
#pragma unroll
                for (int r = 0; r < kRowsHalfWarp; ++r) {
                    v_in[r] = (v_base + r < V) ? __ldg(sv_ptr + r) : 0.0f;
                }
            }
        }

#pragma unroll
        for (int r = 0; r < kRowsHalfWarp; ++r) {
            float partial = 0.0f;
#pragma unroll
            for (int c = 0; c < kColsPerLane; ++c) {
                h[r][c] *= exp_g;
                partial = fmaf(h[r][c], kv[c], partial);
            }
#pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                partial += __shfl_xor_sync(0xffffffffu, partial, mask);
            }
            const float dv = (v_in[r] - partial) * beta;
#pragma unroll
            for (int c = 0; c < kColsPerLane; ++c) {
                h[r][c] = fmaf(dv, kv[c], h[r][c]);
            }
        }

        const bool is_last = (t == accept - 1);
        const bool is_cp   = ((static_cast<int64_t>(seq_len_p1) + t) % seq_size_per_block) == 0;
        if (is_last || is_cp) {
            const int64_t base_write_off = (static_cast<int64_t>(seq_len_p1) - 1) / seq_size_per_block;
            const int64_t slot_off       = write_to_spec_slot ?
                                               (base_write_off + t) :
                                               ((static_cast<int64_t>(seq_len_p1) + t - 1) / seq_size_per_block);
            if (slot_off >= 0 && slot_off < block_map_width) {
                const int64_t write_block_id = static_cast<int64_t>(bm_row[slot_off]);
                if (write_block_id >= min_valid_block_id) {
                    StateT*        ht_hv    = ssm_cache + write_block_id * desc.ssm_stride_block + hv_off;
                    const uint32_t step_pos = static_cast<uint32_t>(seq_len_p1 + t);
#pragma unroll
                    for (int r = 0; r < kRowsHalfWarp; ++r) {
                        const int32_t v_row = v_base + r;
                        if (v_row < V) {
                            StateT* row_ptr = ht_hv + static_cast<int64_t>(v_row) * K + k_start;
                            if constexpr (std::is_same_v<StateT, float>) {
                                if (k_full_8 && (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                                    __stcs(reinterpret_cast<float4*>(row_ptr),
                                           make_float4(h[r][0], h[r][1], h[r][2], h[r][3]));
                                    __stcs(reinterpret_cast<float4*>(row_ptr + 4),
                                           make_float4(h[r][4], h[r][5], h[r][6], h[r][7]));
                                    continue;
                                }
                            } else {
                                if (k_full_8 && (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
                                    const float lo_vals[4] = {h[r][0], h[r][1], h[r][2], h[r][3]};
                                    const float hi_vals[4] = {h[r][4], h[r][5], h[r][6], h[r][7]};
                                    const uint2 lo_u2 =
                                        packVec4<StateT, StochasticRound>(lo_vals,
                                                                          static_cast<uint32_t>(layer_idx),
                                                                          static_cast<uint32_t>(b),
                                                                          static_cast<uint32_t>(hv),
                                                                          static_cast<uint32_t>(v_row),
                                                                          static_cast<uint32_t>(k_start),
                                                                          step_pos);
                                    const uint2 hi_u2 =
                                        packVec4<StateT, StochasticRound>(hi_vals,
                                                                          static_cast<uint32_t>(layer_idx),
                                                                          static_cast<uint32_t>(b),
                                                                          static_cast<uint32_t>(hv),
                                                                          static_cast<uint32_t>(v_row),
                                                                          static_cast<uint32_t>(k_start + 4),
                                                                          step_pos);
                                    __stcs(reinterpret_cast<uint4*>(row_ptr),
                                           make_uint4(lo_u2.x, lo_u2.y, hi_u2.x, hi_u2.y));
                                    continue;
                                }
                            }
                            if constexpr (StochasticRound && sizeof(StateT) == 2) {
                                const uint32_t key = (static_cast<uint32_t>(layer_idx) * 0x9E3779B9u)
                                                     ^ (static_cast<uint32_t>(hv) << 16) ^ static_cast<uint32_t>(b);
                                const uint2 rnd_lo = philox2x32(step_pos,
                                                                (static_cast<uint32_t>(v_row) << 10)
                                                                    | (static_cast<uint32_t>(k_start) & 0x3FFu),
                                                                key);
                                const uint2 rnd_hi = philox2x32(step_pos,
                                                                (static_cast<uint32_t>(v_row) << 10)
                                                                    | (static_cast<uint32_t>(k_start + 4) & 0x3FFu),
                                                                key);
#pragma unroll
                                for (int c = 0; c < kColsPerLane; ++c) {
                                    if (k_start + c < K) {
                                        const uint2&   rnd_src = (c < 4) ? rnd_lo : rnd_hi;
                                        const uint32_t word    = ((c & 2) == 0) ? rnd_src.x : rnd_src.y;
                                        const uint16_t rng16 =
                                            static_cast<uint16_t>((c & 1) == 0 ? (word & 0xFFFFu) : (word >> 16));
                                        row_ptr[c] = fromFloatStochastic<StateT>(h[r][c], rng16);
                                    }
                                }
                            } else {
#pragma unroll
                                for (int c = 0; c < kColsPerLane; ++c) {
                                    if (k_start + c < K) {
                                        row_ptr[c] = fromFloat<StateT>(h[r][c]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

template<typename ConvT>
__global__ void __launch_bounds__(256) commitDeferredGdnConvVecKernel(const GdnLayerCommitDesc* __restrict__ descs,
                                                                      int32_t num_layers,
                                                                      int32_t max_dim_ctas,
                                                                      const int32_t* __restrict__ accept_lengths,
                                                                      const int32_t* __restrict__ seq_lengths_plus_1,
                                                                      const int32_t* __restrict__ block_map,
                                                                      int64_t block_map_stride,
                                                                      int64_t block_map_width,
                                                                      int64_t seq_size_per_block,
                                                                      int64_t min_valid_block_id,
                                                                      bool    write_to_spec_slot) {
    const int32_t layer_idx = static_cast<int32_t>(blockIdx.x) / max_dim_ctas;
    const int32_t dim_cta   = static_cast<int32_t>(blockIdx.x) - layer_idx * max_dim_ctas;
    const int32_t b         = static_cast<int32_t>(blockIdx.y);
    const int32_t d0        = (dim_cta * 256 + static_cast<int32_t>(threadIdx.x)) * 4;
    if (layer_idx >= num_layers) {
        return;
    }

    const GdnLayerCommitDesc desc      = descs[layer_idx];
    const int32_t            state_len = desc.conv_state_len;
    if (d0 >= desc.conv_dim || state_len <= 0 || state_len > 5) {
        return;
    }

    const int32_t seq_len_p1 = seq_lengths_plus_1[b];
    const int32_t accept     = accept_lengths[b];
    if (seq_len_p1 <= 0 || accept <= 0 || accept > desc.cap_T || b >= desc.cap_B) {
        return;
    }

    const int32_t* __restrict__ bm_row = block_map + static_cast<int64_t>(b) * block_map_stride;
    const bool    has_prior            = (seq_len_p1 >= 2);
    const int64_t load_off             = has_prior ? ((static_cast<int64_t>(seq_len_p1) - 2) / seq_size_per_block) : 0;
    if (load_off < 0 || load_off >= block_map_width) {
        return;
    }
    const int64_t read_block_id = static_cast<int64_t>(bm_row[load_off]);
    if (read_block_id < min_valid_block_id) {
        return;
    }

    ConvT*       conv_cache = reinterpret_cast<ConvT*>(desc.conv_cache_ptr);
    const ConvT* stash_x    = reinterpret_cast<const ConvT*>(desc.stash_x_ptr);
    const bool   full4      = (d0 + 3 < desc.conv_dim);

    auto load4 = [&](const ConvT* ptr, ConvT(&dst)[4]) {
        if constexpr (sizeof(ConvT) == 2) {
            if (full4 && (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
                const uint2 v2 = __ldcs(reinterpret_cast<const uint2*>(ptr));
                std::memcpy(dst, &v2, sizeof(uint2));
                return;
            }
        } else {
            if (full4 && (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
                const float4 v4 = __ldcs(reinterpret_cast<const float4*>(ptr));
                std::memcpy(dst, &v4, sizeof(float4));
                return;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (d0 + j < desc.conv_dim) {
                dst[j] = ptr[j];
            }
        }
    };

    auto store4 = [&](ConvT* ptr, const ConvT(&src)[4]) {
        if constexpr (sizeof(ConvT) == 2) {
            if (full4 && (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
                uint2 v2;
                std::memcpy(&v2, src, sizeof(uint2));
                __stcs(reinterpret_cast<uint2*>(ptr), v2);
                return;
            }
        } else {
            if (full4 && (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
                float4 v4;
                std::memcpy(&v4, src, sizeof(float4));
                __stcs(reinterpret_cast<float4*>(ptr), v4);
                return;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (d0 + j < desc.conv_dim) {
                ptr[j] = src[j];
            }
        }
    };

    ConvT col[5][4];
    if (has_prior) {
        const ConvT* src_base = conv_cache + read_block_id * desc.conv_stride_block + d0;
#pragma unroll
        for (int s = 0; s < 5; ++s) {
            if (s < state_len) {
                load4(src_base + static_cast<int64_t>(s) * desc.conv_dim, col[s]);
            }
        }
    } else {
        const ConvT zero_val = fromFloat<ConvT>(0.0f);
#pragma unroll
        for (int s = 0; s < 5; ++s) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                col[s][j] = zero_val;
            }
        }
    }

    const int64_t sx_base = static_cast<int64_t>(b) * desc.stash_x_stride_b + d0;
    for (int32_t t = 0; t < accept; ++t) {
        const bool is_last = (t == accept - 1);
        const bool is_cp   = ((static_cast<int64_t>(seq_len_p1) + t) % seq_size_per_block) == 0;
        if (!is_last && !is_cp) {
            continue;
        }
        const int64_t base_write_off = (static_cast<int64_t>(seq_len_p1) - 1) / seq_size_per_block;
        const int64_t slot_off       = write_to_spec_slot ? (base_write_off + t) :
                                                            ((static_cast<int64_t>(seq_len_p1) + t - 1) / seq_size_per_block);
        if (slot_off < 0 || slot_off >= block_map_width) {
            continue;
        }
        const int64_t write_block_id = static_cast<int64_t>(bm_row[slot_off]);
        if (write_block_id < min_valid_block_id) {
            continue;
        }

        const int32_t step_accept = t + 1;
        ConvT*        dst_base    = conv_cache + write_block_id * desc.conv_stride_block + d0;
#pragma unroll
        for (int s = 0; s < 5; ++s) {
            if (s < state_len) {
                const int32_t src_idx = step_accept + s;
                if (src_idx < state_len) {
                    store4(dst_base + static_cast<int64_t>(s) * desc.conv_dim, col[src_idx]);
                } else {
                    const int32_t x_tok = src_idx - state_len;
                    ConvT         xv[4] = {};
                    load4(stash_x + sx_base + static_cast<int64_t>(x_tok) * desc.stash_x_stride_t, xv);
                    store4(dst_base + static_cast<int64_t>(s) * desc.conv_dim, xv);
                }
            }
        }
    }
}

template<typename StateT, typename ValT, bool StochasticRound>
void launchSsmKernelForValType(const GdnLayerCommitDesc* descs_dev,
                               int32_t                   num_layers,
                               int32_t                   max_nv_ctas,
                               int32_t                   max_hv,
                               int32_t                   max_k,
                               int32_t                   batch_size,
                               const int32_t*            accept_ptr,
                               const int32_t*            seq_p1_ptr,
                               const int32_t*            bm_ptr,
                               int64_t                   bm_stride,
                               int64_t                   bm_width,
                               int64_t                   seq_size_per_block,
                               int64_t                   min_valid_block_id,
                               cudaStream_t              stream,
                               bool                      write_to_spec_slot,
                               bool                      use_ssm_vec) {
    const dim3 grid(static_cast<uint32_t>(num_layers * max_nv_ctas),
                    static_cast<uint32_t>(batch_size),
                    static_cast<uint32_t>(max_hv));
    if (use_ssm_vec) {
        constexpr int kVecThreads = 256;
        commitDeferredGdnSsmVecKernel<StateT, ValT, StochasticRound>
            <<<grid, kVecThreads, 0, stream>>>(descs_dev,
                                               num_layers,
                                               max_nv_ctas,
                                               accept_ptr,
                                               seq_p1_ptr,
                                               bm_ptr,
                                               bm_stride,
                                               bm_width,
                                               seq_size_per_block,
                                               min_valid_block_id,
                                               write_to_spec_slot);
        return;
    }
    constexpr int kThreads = 128;
    if (max_k <= 64) {
        commitDeferredGdnSsmKernel<StateT, ValT, 2, StochasticRound><<<grid, kThreads, 0, stream>>>(descs_dev,
                                                                                                    num_layers,
                                                                                                    max_nv_ctas,
                                                                                                    accept_ptr,
                                                                                                    seq_p1_ptr,
                                                                                                    bm_ptr,
                                                                                                    bm_stride,
                                                                                                    bm_width,
                                                                                                    seq_size_per_block,
                                                                                                    min_valid_block_id,
                                                                                                    write_to_spec_slot);
    } else if (max_k <= 128) {
        commitDeferredGdnSsmKernel<StateT, ValT, 4, StochasticRound><<<grid, kThreads, 0, stream>>>(descs_dev,
                                                                                                    num_layers,
                                                                                                    max_nv_ctas,
                                                                                                    accept_ptr,
                                                                                                    seq_p1_ptr,
                                                                                                    bm_ptr,
                                                                                                    bm_stride,
                                                                                                    bm_width,
                                                                                                    seq_size_per_block,
                                                                                                    min_valid_block_id,
                                                                                                    write_to_spec_slot);
    } else {
        RTP_LLM_CHECK_WITH_INFO(max_k <= 256, "invokeCommitDeferredGdnState supports K <= 256, got %d", max_k);
        commitDeferredGdnSsmKernel<StateT, ValT, 8, StochasticRound><<<grid, kThreads, 0, stream>>>(descs_dev,
                                                                                                    num_layers,
                                                                                                    max_nv_ctas,
                                                                                                    accept_ptr,
                                                                                                    seq_p1_ptr,
                                                                                                    bm_ptr,
                                                                                                    bm_stride,
                                                                                                    bm_width,
                                                                                                    seq_size_per_block,
                                                                                                    min_valid_block_id,
                                                                                                    write_to_spec_slot);
    }
}

template<typename StateT, bool StochasticRound>
void dispatchSsmValType(torch::ScalarType         val_dtype,
                        const GdnLayerCommitDesc* descs_dev,
                        int32_t                   num_layers,
                        int32_t                   max_nv_ctas,
                        int32_t                   max_hv,
                        int32_t                   max_k,
                        int32_t                   batch_size,
                        const int32_t*            accept_ptr,
                        const int32_t*            seq_p1_ptr,
                        const int32_t*            bm_ptr,
                        int64_t                   bm_stride,
                        int64_t                   bm_width,
                        int64_t                   seq_size_per_block,
                        int64_t                   min_valid_block_id,
                        cudaStream_t              stream,
                        bool                      write_to_spec_slot,
                        bool                      use_ssm_vec) {
    switch (val_dtype) {
        case torch::kBFloat16:
            launchSsmKernelForValType<StateT, __nv_bfloat16, StochasticRound>(descs_dev,
                                                                              num_layers,
                                                                              max_nv_ctas,
                                                                              max_hv,
                                                                              max_k,
                                                                              batch_size,
                                                                              accept_ptr,
                                                                              seq_p1_ptr,
                                                                              bm_ptr,
                                                                              bm_stride,
                                                                              bm_width,
                                                                              seq_size_per_block,
                                                                              min_valid_block_id,
                                                                              stream,
                                                                              write_to_spec_slot,
                                                                              use_ssm_vec);
            break;
        case torch::kHalf:
            launchSsmKernelForValType<StateT, __half, StochasticRound>(descs_dev,
                                                                       num_layers,
                                                                       max_nv_ctas,
                                                                       max_hv,
                                                                       max_k,
                                                                       batch_size,
                                                                       accept_ptr,
                                                                       seq_p1_ptr,
                                                                       bm_ptr,
                                                                       bm_stride,
                                                                       bm_width,
                                                                       seq_size_per_block,
                                                                       min_valid_block_id,
                                                                       stream,
                                                                       write_to_spec_slot,
                                                                       use_ssm_vec);
            break;
        case torch::kFloat32:
            launchSsmKernelForValType<StateT, float, StochasticRound>(descs_dev,
                                                                      num_layers,
                                                                      max_nv_ctas,
                                                                      max_hv,
                                                                      max_k,
                                                                      batch_size,
                                                                      accept_ptr,
                                                                      seq_p1_ptr,
                                                                      bm_ptr,
                                                                      bm_stride,
                                                                      bm_width,
                                                                      seq_size_per_block,
                                                                      min_valid_block_id,
                                                                      stream,
                                                                      write_to_spec_slot,
                                                                      use_ssm_vec);
            break;
        default:
            RTP_LLM_CHECK_WITH_INFO(
                false, "invokeCommitDeferredGdnState unsupported val_dtype=%d", static_cast<int>(val_dtype));
    }
}

template<typename StateT>
void dispatchSsmRounding(bool                      stochastic_round,
                         torch::ScalarType         val_dtype,
                         const GdnLayerCommitDesc* descs_dev,
                         int32_t                   num_layers,
                         int32_t                   max_nv_ctas,
                         int32_t                   max_hv,
                         int32_t                   max_k,
                         int32_t                   batch_size,
                         const int32_t*            accept_ptr,
                         const int32_t*            seq_p1_ptr,
                         const int32_t*            bm_ptr,
                         int64_t                   bm_stride,
                         int64_t                   bm_width,
                         int64_t                   seq_size_per_block,
                         int64_t                   min_valid_block_id,
                         cudaStream_t              stream,
                         bool                      write_to_spec_slot,
                         bool                      use_ssm_vec) {
    if constexpr (std::is_same_v<StateT, float>) {
        (void)stochastic_round;
        dispatchSsmValType<float, false>(val_dtype,
                                         descs_dev,
                                         num_layers,
                                         max_nv_ctas,
                                         max_hv,
                                         max_k,
                                         batch_size,
                                         accept_ptr,
                                         seq_p1_ptr,
                                         bm_ptr,
                                         bm_stride,
                                         bm_width,
                                         seq_size_per_block,
                                         min_valid_block_id,
                                         stream,
                                         write_to_spec_slot,
                                         use_ssm_vec);
    } else if (stochastic_round) {
        dispatchSsmValType<StateT, true>(val_dtype,
                                         descs_dev,
                                         num_layers,
                                         max_nv_ctas,
                                         max_hv,
                                         max_k,
                                         batch_size,
                                         accept_ptr,
                                         seq_p1_ptr,
                                         bm_ptr,
                                         bm_stride,
                                         bm_width,
                                         seq_size_per_block,
                                         min_valid_block_id,
                                         stream,
                                         write_to_spec_slot,
                                         use_ssm_vec);
    } else {
        dispatchSsmValType<StateT, false>(val_dtype,
                                          descs_dev,
                                          num_layers,
                                          max_nv_ctas,
                                          max_hv,
                                          max_k,
                                          batch_size,
                                          accept_ptr,
                                          seq_p1_ptr,
                                          bm_ptr,
                                          bm_stride,
                                          bm_width,
                                          seq_size_per_block,
                                          min_valid_block_id,
                                          stream,
                                          write_to_spec_slot,
                                          use_ssm_vec);
    }
}

void checkCudaI32Tensor(const torch::Tensor& t, const char* name, int64_t min_elems) {
    RTP_LLM_CHECK_WITH_INFO(t.defined() && t.is_cuda() && t.scalar_type() == torch::kInt32 && t.is_contiguous(),
                            "%s must be contiguous CUDA int32",
                            name);
    RTP_LLM_CHECK_WITH_INFO(t.numel() >= min_elems, "%s numel %ld < %ld", name, t.numel(), min_elems);
}

}  // namespace

void invokeCommitDeferredGdnState(const GdnLayerCommitDesc* descs_dev,
                                  int32_t                   num_layers,
                                  int32_t                   max_v,
                                  int32_t                   max_hv,
                                  int32_t                   max_k,
                                  int32_t                   max_conv_dim,
                                  int32_t                   max_conv_state_len,
                                  torch::ScalarType         ssm_dtype,
                                  torch::ScalarType         val_dtype,
                                  torch::ScalarType         conv_dtype,
                                  const torch::Tensor&      accept_lengths,
                                  const torch::Tensor&      seq_lengths_plus_1,
                                  const torch::Tensor&      block_map,
                                  int64_t                   seq_size_per_block,
                                  int64_t                   min_valid_block_id,
                                  cudaStream_t              stream,
                                  bool                      write_to_spec_slot,
                                  bool                      stochastic_round) {
    if (num_layers <= 0 || !accept_lengths.defined() || accept_lengths.numel() <= 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(descs_dev != nullptr, "descs_dev must be non-null when num_layers > 0");
    RTP_LLM_CHECK_WITH_INFO(seq_size_per_block > 0, "seq_size_per_block must be positive");
    RTP_LLM_CHECK_WITH_INFO(block_map.defined() && block_map.is_cuda() && block_map.scalar_type() == torch::kInt32
                                && block_map.dim() == 2,
                            "block_map must be 2D CUDA int32 [B, W]");
    const int32_t batch_size = static_cast<int32_t>(accept_lengths.numel());
    RTP_LLM_CHECK_WITH_INFO(block_map.size(0) >= batch_size && block_map.stride(1) == 1,
                            "block_map shape/stride mismatch: B=%ld stride(1)=%ld",
                            block_map.size(0),
                            block_map.stride(1));
    checkCudaI32Tensor(accept_lengths, "accept_lengths", batch_size);
    checkCudaI32Tensor(seq_lengths_plus_1, "seq_lengths_plus_1", batch_size);

    c10::cuda::CUDAGuard device_guard(accept_lengths.device());
    const int32_t*       accept_ptr = accept_lengths.data_ptr<int32_t>();
    const int32_t*       seq_p1_ptr = seq_lengths_plus_1.data_ptr<int32_t>();
    const int32_t*       bm_ptr     = block_map.data_ptr<int32_t>();
    const int64_t        bm_stride  = block_map.stride(0);
    const int64_t        bm_width   = block_map.size(1);

    const bool    use_ssm_vec = (max_k == 128) && (max_v > 0);
    const int32_t max_nv_ctas = use_ssm_vec ? ((max_v + 63) / 64) : ((max_v + 15) / 16);
    if (max_nv_ctas > 0 && max_hv > 0) {
        switch (ssm_dtype) {
            case torch::kFloat32:
                dispatchSsmRounding<float>(stochastic_round,
                                           val_dtype,
                                           descs_dev,
                                           num_layers,
                                           max_nv_ctas,
                                           max_hv,
                                           max_k,
                                           batch_size,
                                           accept_ptr,
                                           seq_p1_ptr,
                                           bm_ptr,
                                           bm_stride,
                                           bm_width,
                                           seq_size_per_block,
                                           min_valid_block_id,
                                           stream,
                                           write_to_spec_slot,
                                           use_ssm_vec);
                break;
            case torch::kBFloat16:
                dispatchSsmRounding<__nv_bfloat16>(stochastic_round,
                                                   val_dtype,
                                                   descs_dev,
                                                   num_layers,
                                                   max_nv_ctas,
                                                   max_hv,
                                                   max_k,
                                                   batch_size,
                                                   accept_ptr,
                                                   seq_p1_ptr,
                                                   bm_ptr,
                                                   bm_stride,
                                                   bm_width,
                                                   seq_size_per_block,
                                                   min_valid_block_id,
                                                   stream,
                                                   write_to_spec_slot,
                                                   use_ssm_vec);
                break;
            case torch::kHalf:
                dispatchSsmRounding<__half>(stochastic_round,
                                            val_dtype,
                                            descs_dev,
                                            num_layers,
                                            max_nv_ctas,
                                            max_hv,
                                            max_k,
                                            batch_size,
                                            accept_ptr,
                                            seq_p1_ptr,
                                            bm_ptr,
                                            bm_stride,
                                            bm_width,
                                            seq_size_per_block,
                                            min_valid_block_id,
                                            stream,
                                            write_to_spec_slot,
                                            use_ssm_vec);
                break;
            default:
                RTP_LLM_CHECK_WITH_INFO(
                    false, "invokeCommitDeferredGdnState unsupported ssm_dtype=%d", static_cast<int>(ssm_dtype));
        }
    }

    if (max_conv_dim > 0 && max_conv_state_len > 0) {
        RTP_LLM_CHECK_WITH_INFO(max_conv_state_len <= 5,
                                "invokeCommitDeferredGdnState supports conv_state_len <= 5, got %d",
                                max_conv_state_len);
        const bool    use_conv_vec = (max_conv_dim >= 128);
        const int32_t max_dim_ctas = use_conv_vec ? ((max_conv_dim + 1023) / 1024) : ((max_conv_dim + 255) / 256);
        const dim3    conv_grid(static_cast<uint32_t>(num_layers * max_dim_ctas), static_cast<uint32_t>(batch_size));
        constexpr int kConvThreads = 256;
        if (use_conv_vec) {
            switch (conv_dtype) {
                case torch::kBFloat16:
                    commitDeferredGdnConvVecKernel<__nv_bfloat16>
                        <<<conv_grid, kConvThreads, 0, stream>>>(descs_dev,
                                                                 num_layers,
                                                                 max_dim_ctas,
                                                                 accept_ptr,
                                                                 seq_p1_ptr,
                                                                 bm_ptr,
                                                                 bm_stride,
                                                                 bm_width,
                                                                 seq_size_per_block,
                                                                 min_valid_block_id,
                                                                 write_to_spec_slot);
                    break;
                case torch::kHalf:
                    commitDeferredGdnConvVecKernel<__half><<<conv_grid, kConvThreads, 0, stream>>>(descs_dev,
                                                                                                   num_layers,
                                                                                                   max_dim_ctas,
                                                                                                   accept_ptr,
                                                                                                   seq_p1_ptr,
                                                                                                   bm_ptr,
                                                                                                   bm_stride,
                                                                                                   bm_width,
                                                                                                   seq_size_per_block,
                                                                                                   min_valid_block_id,
                                                                                                   write_to_spec_slot);
                    break;
                case torch::kFloat32:
                    commitDeferredGdnConvVecKernel<float><<<conv_grid, kConvThreads, 0, stream>>>(descs_dev,
                                                                                                  num_layers,
                                                                                                  max_dim_ctas,
                                                                                                  accept_ptr,
                                                                                                  seq_p1_ptr,
                                                                                                  bm_ptr,
                                                                                                  bm_stride,
                                                                                                  bm_width,
                                                                                                  seq_size_per_block,
                                                                                                  min_valid_block_id,
                                                                                                  write_to_spec_slot);
                    break;
                default:
                    RTP_LLM_CHECK_WITH_INFO(
                        false, "invokeCommitDeferredGdnState unsupported conv_dtype=%d", static_cast<int>(conv_dtype));
            }
        } else {
            switch (conv_dtype) {
                case torch::kBFloat16:
                    commitDeferredGdnConvKernel<__nv_bfloat16>
                        <<<conv_grid, kConvThreads, 0, stream>>>(descs_dev,
                                                                 num_layers,
                                                                 max_dim_ctas,
                                                                 accept_ptr,
                                                                 seq_p1_ptr,
                                                                 bm_ptr,
                                                                 bm_stride,
                                                                 bm_width,
                                                                 seq_size_per_block,
                                                                 min_valid_block_id,
                                                                 write_to_spec_slot);
                    break;
                case torch::kHalf:
                    commitDeferredGdnConvKernel<__half><<<conv_grid, kConvThreads, 0, stream>>>(descs_dev,
                                                                                                num_layers,
                                                                                                max_dim_ctas,
                                                                                                accept_ptr,
                                                                                                seq_p1_ptr,
                                                                                                bm_ptr,
                                                                                                bm_stride,
                                                                                                bm_width,
                                                                                                seq_size_per_block,
                                                                                                min_valid_block_id,
                                                                                                write_to_spec_slot);
                    break;
                case torch::kFloat32:
                    commitDeferredGdnConvKernel<float><<<conv_grid, kConvThreads, 0, stream>>>(descs_dev,
                                                                                               num_layers,
                                                                                               max_dim_ctas,
                                                                                               accept_ptr,
                                                                                               seq_p1_ptr,
                                                                                               bm_ptr,
                                                                                               bm_stride,
                                                                                               bm_width,
                                                                                               seq_size_per_block,
                                                                                               min_valid_block_id,
                                                                                               write_to_spec_slot);
                    break;
                default:
                    RTP_LLM_CHECK_WITH_INFO(
                        false, "invokeCommitDeferredGdnState unsupported conv_dtype=%d", static_cast<int>(conv_dtype));
            }
        }
    }
}

}  // namespace rtp_llm
