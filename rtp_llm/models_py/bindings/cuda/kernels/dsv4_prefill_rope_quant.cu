// Vectorized CUDA kernels for DeepSeek-V4 Flash Prefill SmallOps:
//   1. dsv4_fused_rmsnorm_rope
//   2. dsv4_fused_inv_rope_fp8_quant
//   3. dsv4_indexer_q_rope_fp8_fold

#include "rtp_llm/models_py/bindings/cuda/kernels/dsv4_prefill_rope_quant.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#ifndef USE_ROCM
#include "rtp_llm/models_py/bindings/cuda/kernels/dsv4_vec_utils.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#endif

namespace torch_ext {

#ifndef USE_ROCM
namespace {

using namespace dsv4_vec;

template<typename WeightT>
__device__ __forceinline__ void load_weight8(const WeightT* __restrict__ w_ptr, int col, float w_out[8]) {
    if constexpr (std::is_same_v<WeightT, float>) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(w_ptr + col));
        const float4 b = __ldg(reinterpret_cast<const float4*>(w_ptr + col + 4));
        w_out[0]       = a.x;
        w_out[1]       = a.y;
        w_out[2]       = a.z;
        w_out[3]       = a.w;
        w_out[4]       = b.x;
        w_out[5]       = b.y;
        w_out[6]       = b.z;
        w_out[7]       = b.w;
    } else {
        unpack_u4_bf16(__ldg(reinterpret_cast<const uint4*>(w_ptr + col)), w_out);
    }
}

template<typename WeightT, bool HAS_WEIGHT>
__device__ __forceinline__ void
apply_rmsnorm_scale8(float f[8], const WeightT* __restrict__ w_ptr, int col, float inv) {
    if constexpr (HAS_WEIGHT) {
        float w[8];
        load_weight8(w_ptr, col, w);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] = f[i] * inv * w[i];
        }
    } else {
        (void)w_ptr;
        (void)col;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] *= inv;
        }
    }
}

__device__ __forceinline__ float warp_sum_reduce(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float halfwarp_sum_reduce(float v) {
    const unsigned half_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(half_mask, v, mask);
    }
    return v;
}

__device__ __forceinline__ float halfwarp_absmax_reduce(float v) {
    const unsigned half_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(half_mask, v, mask));
    }
    return v;
}

__device__ __forceinline__ float absmax8(const float f[8]) {
    float m = fabsf(f[0]);
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        m = fmaxf(m, fabsf(f[i]));
    }
    return m;
}

template<typename PosT>
__device__ __forceinline__ int64_t resolve_freq_row(const PosT* __restrict__ pos_ptr,
                                                    int64_t freq_idx,
                                                    int64_t max_pos) {
    if constexpr (std::is_same_v<PosT, void>) {
        (void)pos_ptr;
        (void)max_pos;
        return freq_idx;
    } else {
        int64_t p = static_cast<int64_t>(__ldg(pos_ptr + freq_idx));
        p         = p < 0 ? 0 : p;
        return p >= max_pos ? (max_pos - 1) : p;
    }
}

template<bool USE_LDG>
__device__ __forceinline__ void
apply_rope4_vec(float f[8], const float2* f_base, int pair_base, uint32_t sin_sign_mask) {
    float4 fq0, fq1;
    if constexpr (USE_LDG) {
        fq0 = __ldg(reinterpret_cast<const float4*>(f_base + pair_base));
        fq1 = __ldg(reinterpret_cast<const float4*>(f_base + pair_base + 2));
    } else {
        fq0 = *reinterpret_cast<const float4*>(f_base + pair_base);
        fq1 = *reinterpret_cast<const float4*>(f_base + pair_base + 2);
    }
    const float2 cs[4] = {{fq0.x, fq0.y}, {fq0.z, fq0.w}, {fq1.x, fq1.y}, {fq1.z, fq1.w}};
    if (sin_sign_mask != 0u) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float c = cs[p].x;
            const float s = cs[p].y;
            const float e = f[2 * p];
            const float o = f[2 * p + 1];
            f[2 * p]      = e * c + o * s;
            f[2 * p + 1]  = o * c - e * s;
        }
    } else {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float c = cs[p].x;
            const float s = cs[p].y;
            const float e = f[2 * p];
            const float o = f[2 * p + 1];
            f[2 * p]      = e * c - o * s;
            f[2 * p + 1]  = e * s + o * c;
        }
    }
}

__device__ __forceinline__ void
apply_rope_partial(float f[8], int col, int nope_offset, const float2* f_row, uint32_t sin_sign_mask) {
    if (col + 7 < nope_offset) {
        return;
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int c_idx = col + 2 * p;
        if (c_idx >= nope_offset) {
            const float2 cs = __ldg(f_row + ((c_idx - nope_offset) >> 1));
            const float  s  = __uint_as_float(__float_as_uint(cs.y) ^ sin_sign_mask);
            const float  e  = f[2 * p];
            const float  o  = f[2 * p + 1];
            f[2 * p]        = e * cs.x - o * s;
            f[2 * p + 1]    = e * s + o * cs.x;
        }
    }
}

inline void
validate_optional_pos_ids(const std::optional<torch::Tensor>& position_ids, c10::Device dev, const char* ref_name) {
    if (!position_ids.has_value()) {
        return;
    }
    TORCH_CHECK(position_ids->defined() && position_ids->is_cuda() && position_ids->device() == dev
                    && position_ids->is_contiguous() && position_ids->dim() == 1
                    && (position_ids->dtype() == torch::kInt32 || position_ids->dtype() == torch::kInt64),
                "position_ids must be contiguous 1D CUDA int32/int64 tensor on the same device as ",
                ref_name);
}

inline void select_grid_halfwarp_row(int64_t n, int& block_dim, int& grid_dim) {
    block_dim = (n <= 256) ? 32 : ((n <= 4096) ? 64 : 128);
    grid_dim  = static_cast<int>((n + (block_dim >> 4) - 1) / (block_dim >> 4));
}

// ---------------------------------------------------------------------------
// 1. dsv4_fused_rmsnorm_rope
//
// Name contains "fused_rmsnorm_rope" to match existing profiler regexes.
// ---------------------------------------------------------------------------
template<typename WeightT, typename PosT, bool HAS_WEIGHT>
__global__ void dsv4_fused_rmsnorm_rope_d128_kernel(const __nv_bfloat16* x_ptr,
                                                    const WeightT* __restrict__ w_ptr,
                                                    const float2* __restrict__ freqs_ptr,
                                                    const PosT* __restrict__ pos_ptr,
                                                    __nv_bfloat16* out_ptr,
                                                    int64_t        N,
                                                    FastStrideDiv  fdiv,
                                                    int64_t        max_pos,
                                                    int            rd,
                                                    float          eps,
                                                    uint32_t       sin_sign_mask) {
    const int     sub_lane = threadIdx.x & 15;
    const int64_t row      = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 4) + (threadIdx.x >> 4);
    if (row >= N) {
        return;
    }

    const int col         = sub_lane * 8;
    const int nope_offset = 128 - rd;
    float     f[8];
    unpack_u4_bf16(*reinterpret_cast<const uint4*>(x_ptr + row * 128 + col), f);

    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sum_sq += f[i] * f[i];
    }
    const float inv = rsqrtf(halfwarp_sum_reduce(sum_sq) * (1.0f / 128.0f) + eps);
    apply_rmsnorm_scale8<WeightT, HAS_WEIGHT>(f, w_ptr, col, inv);

    if (rd > 0 && col + 7 >= nope_offset) {
        const float2* f_row = freqs_ptr + resolve_freq_row(pos_ptr, fdiv.div(row), max_pos) * (rd >> 1);
        if (nope_offset == 64) {
            apply_rope4_vec<true>(f, f_row, (sub_lane - 8) * 4, sin_sign_mask);
        } else {
            apply_rope_partial(f, col, nope_offset, f_row, sin_sign_mask);
        }
    }

    *reinterpret_cast<uint4*>(out_ptr + row * 128 + col) = pack_u4_bf16(f);
}

// Unified warp-per-row kernel: FIXED_D=512 (MAX_PASSES=2, zero spill) or FIXED_D=0 (dynamic D <= 1024).
template<int FIXED_D, typename WeightT, typename PosT, bool HAS_WEIGHT>
__global__ void dsv4_fused_rmsnorm_rope_vec_kernel(const __nv_bfloat16* x_ptr,
                                                   const WeightT* __restrict__ w_ptr,
                                                   const float2* __restrict__ freqs_ptr,
                                                   const PosT* __restrict__ pos_ptr,
                                                   __nv_bfloat16* out_ptr,
                                                   int64_t        N,
                                                   int            D,
                                                   FastStrideDiv  fdiv,
                                                   int64_t        max_pos,
                                                   int            rd,
                                                   float          eps,
                                                   uint32_t       sin_sign_mask) {
    constexpr int MAX_PASSES    = (FIXED_D > 0) ? ((FIXED_D + 255) >> 8) : 4;
    const int     d_eff         = (FIXED_D > 0) ? FIXED_D : D;
    const int     lane          = threadIdx.x & 31;
    const int64_t warps_per_blk = blockDim.x >> 5;
    const int64_t warp_gid      = static_cast<int64_t>(blockIdx.x) * warps_per_blk + (threadIdx.x >> 5);
    const int     nope_offset   = d_eff - rd;
    const int     rd_half       = rd >> 1;
    const float   inv_D         = 1.0f / static_cast<float>(d_eff);

    auto process_row = [&](int64_t row) {
        const __nv_bfloat16* x_row = x_ptr + row * d_eff;
        float                vals[MAX_PASSES][8];
        float                sum_sq = 0.0f;

#pragma unroll
        for (int p = 0; p < MAX_PASSES; ++p) {
            const int col = p * 256 + lane * 8;
            if (FIXED_D > 0 || col < d_eff) {
                unpack_u4_bf16(*reinterpret_cast<const uint4*>(x_row + col), vals[p]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sum_sq += vals[p][i] * vals[p][i];
                }
            }
        }
        const float   inv = rsqrtf(warp_sum_reduce(sum_sq) * inv_D + eps);
        const float2* f_row =
            (rd > 0) ? (freqs_ptr + resolve_freq_row(pos_ptr, fdiv.div(row), max_pos) * rd_half) : nullptr;
        __nv_bfloat16* out_row = out_ptr + row * d_eff;

#pragma unroll
        for (int p = 0; p < MAX_PASSES; ++p) {
            const int col = p * 256 + lane * 8;
            if (FIXED_D > 0 || col < d_eff) {
                apply_rmsnorm_scale8<WeightT, HAS_WEIGHT>(vals[p], w_ptr, col, inv);
                if (rd > 0) {
                    if constexpr (FIXED_D == 512) {
                        if (nope_offset == 448) {
                            if (p == 1 && lane >= 24) {
                                apply_rope4_vec<true>(vals[p], f_row, (lane - 24) * 4, sin_sign_mask);
                            }
                        } else {
                            apply_rope_partial(vals[p], col, nope_offset, f_row, sin_sign_mask);
                        }
                    } else {
                        apply_rope_partial(vals[p], col, nope_offset, f_row, sin_sign_mask);
                    }
                }
                *reinterpret_cast<uint4*>(out_row + col) = pack_u4_bf16(vals[p]);
            }
        }
    };

    if constexpr (FIXED_D > 0) {
        if (warp_gid < N) {
            process_row(warp_gid);
        }
    } else {
        const int64_t total_warps = static_cast<int64_t>(gridDim.x) * warps_per_blk;
        for (int64_t row = warp_gid; row < N; row += total_warps) {
            process_row(row);
        }
    }
}

template<typename WeightT, typename PosT, bool HAS_WEIGHT>
__global__ void dsv4_fused_rmsnorm_rope_d512_grouped_kernel(const __nv_bfloat16* x_ptr,
                                                            const WeightT* __restrict__ w_ptr,
                                                            const float2* __restrict__ freqs_ptr,
                                                            const PosT* __restrict__ pos_ptr,
                                                            __nv_bfloat16* out_ptr,
                                                            int64_t        freq_stride_n,
                                                            int64_t        max_pos,
                                                            float          eps,
                                                            uint32_t       sin_sign_mask,
                                                            bool           head_on_x) {
    __shared__ alignas(16) float2 s_freqs[32];

    const int64_t freq_idx  = head_on_x ? static_cast<int64_t>(blockIdx.y) : static_cast<int64_t>(blockIdx.x);
    const int64_t head_tile = head_on_x ? static_cast<int64_t>(blockIdx.x) : static_cast<int64_t>(blockIdx.y);
    const int64_t tile_base = freq_idx * freq_stride_n + head_tile * 32;
    const int     warp_id   = threadIdx.x >> 5;
    const int     lane      = threadIdx.x & 31;
    const int     col0      = lane * 8;
    const int     col1      = 256 + lane * 8;

    uint4 u0 = *reinterpret_cast<const uint4*>(x_ptr + (tile_base + warp_id) * 512 + col0);
    uint4 u1 = *reinterpret_cast<const uint4*>(x_ptr + (tile_base + warp_id) * 512 + col1);

    if (threadIdx.x < 32) {
        const int64_t freq_row = resolve_freq_row(pos_ptr, freq_idx, max_pos);
        s_freqs[threadIdx.x]   = __ldg(freqs_ptr + freq_row * 32 + threadIdx.x);
    }
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int64_t row     = tile_base + it * 4 + warp_id;
        uint4         u0_next = make_uint4(0u, 0u, 0u, 0u);
        uint4         u1_next = make_uint4(0u, 0u, 0u, 0u);
        if (it < 7) {
            const __nv_bfloat16* x_next = x_ptr + (row + 4) * 512;
            u0_next                     = *reinterpret_cast<const uint4*>(x_next + col0);
            u1_next                     = *reinterpret_cast<const uint4*>(x_next + col1);
        }

        float f0[8], f1[8];
        unpack_u4_bf16(u0, f0);
        unpack_u4_bf16(u1, f1);
        u0 = u0_next;
        u1 = u1_next;

        float sum_sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sum_sq += f0[i] * f0[i] + f1[i] * f1[i];
        }
        const float inv = rsqrtf(warp_sum_reduce(sum_sq) * (1.0f / 512.0f) + eps);
        apply_rmsnorm_scale8<WeightT, HAS_WEIGHT>(f0, w_ptr, col0, inv);
        apply_rmsnorm_scale8<WeightT, HAS_WEIGHT>(f1, w_ptr, col1, inv);

        if (lane >= 24) {
            apply_rope4_vec<false>(f1, s_freqs, (lane - 24) * 4, sin_sign_mask);
        }

        __nv_bfloat16* out_row                    = out_ptr + row * 512;
        *reinterpret_cast<uint4*>(out_row + col0) = pack_u4_bf16(f0);
        *reinterpret_cast<uint4*>(out_row + col1) = pack_u4_bf16(f1);
    }
}

struct RmsNormRopeLaunchArgs {
    const float2* freqs_ptr;
    int64_t       N;
    int           D;
    int64_t       freq_stride_n;
    int64_t       max_pos;
    int           rd;
    float         eps;
    uint32_t      sin_sign_mask;
    int           sm_count;
    cudaStream_t  stream;
};

template<typename WeightT, bool HAS_WEIGHT, typename PosT>
void launch_rmsnorm_rope_typed(const __nv_bfloat16*         x_ptr,
                               const WeightT*               w_ptr,
                               const PosT*                  pos_ptr,
                               __nv_bfloat16*               out_ptr,
                               const RmsNormRopeLaunchArgs& a) {
    if (a.D == 512 && a.rd == 64 && a.freq_stride_n >= 32 && (a.freq_stride_n % 32 == 0)
        && (a.N % a.freq_stride_n == 0)) {
        const int64_t n_freq     = a.N / a.freq_stride_n;
        const int64_t head_tiles = a.freq_stride_n / 32;
        if (n_freq >= 512 && head_tiles <= 65535) {
            const bool head_on_x = (n_freq <= 65535);
            const dim3 grid(static_cast<unsigned int>(head_on_x ? head_tiles : n_freq),
                            static_cast<unsigned int>(head_on_x ? n_freq : head_tiles),
                            1);
            dsv4_fused_rmsnorm_rope_d512_grouped_kernel<WeightT, PosT, HAS_WEIGHT>
                <<<grid, 128, 0, a.stream>>>(x_ptr,
                                             w_ptr,
                                             a.freqs_ptr,
                                             pos_ptr,
                                             out_ptr,
                                             a.freq_stride_n,
                                             a.max_pos,
                                             a.eps,
                                             a.sin_sign_mask,
                                             head_on_x);
            return;
        }
    }
    const FastStrideDiv fdiv = make_fast_div(a.N, a.freq_stride_n);
    if (a.D == 512) {
        const int block_dim = (a.N <= 256) ? 32 : ((a.N <= 4096) ? 64 : 128);
        const int warps_blk = block_dim >> 5;
        const int grid_dim  = static_cast<int>((a.N + warps_blk - 1) / warps_blk);
        dsv4_fused_rmsnorm_rope_vec_kernel<512, WeightT, PosT, HAS_WEIGHT><<<grid_dim, block_dim, 0, a.stream>>>(
            x_ptr, w_ptr, a.freqs_ptr, pos_ptr, out_ptr, a.N, 512, fdiv, a.max_pos, a.rd, a.eps, a.sin_sign_mask);
    } else if (a.D == 128) {
        int block_dim = 128, grid_dim = 0;
        select_grid_halfwarp_row(a.N, block_dim, grid_dim);
        dsv4_fused_rmsnorm_rope_d128_kernel<WeightT, PosT, HAS_WEIGHT><<<grid_dim, block_dim, 0, a.stream>>>(
            x_ptr, w_ptr, a.freqs_ptr, pos_ptr, out_ptr, a.N, fdiv, a.max_pos, a.rd, a.eps, a.sin_sign_mask);
    } else {
        const int     block_dim = (a.N <= 256) ? 32 : 128;
        const int64_t warps_blk = block_dim >> 5;
        const int     grid_dim =
            static_cast<int>(std::min<int64_t>((a.N + warps_blk - 1) / warps_blk, std::max(1, a.sm_count) * 16));
        dsv4_fused_rmsnorm_rope_vec_kernel<0, WeightT, PosT, HAS_WEIGHT><<<grid_dim, block_dim, 0, a.stream>>>(
            x_ptr, w_ptr, a.freqs_ptr, pos_ptr, out_ptr, a.N, a.D, fdiv, a.max_pos, a.rd, a.eps, a.sin_sign_mask);
    }
}

// ---------------------------------------------------------------------------
// 2. dsv4_fused_inv_rope_fp8_quant (D == 512, RD == 64, quant_group_size == 128)
//
// Name contains "fused_inv_rope_fp8_quant" to match existing profiler regexes.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t compute_ue8m0_quant_u2(
    const float f[8], float block_absmax, float fp8_max_f, float eps_f, float inv_fp8_max_f, uint2& out_u2) {
    const float    bmax      = fmaxf(block_absmax, eps_f);
    const uint32_t raw_bits  = __float_as_uint(bmax * inv_fp8_max_f);
    uint32_t       exp       = ((raw_bits >> 23) & 0xFFu) + (((raw_bits & 0x7FFFFFu) != 0u) ? 1u : 0u);
    exp                      = min(max(exp, 1u), 254u);
    const uint32_t inv_bits  = (exp == 254u) ? (1u << 22) : ((254u - exp) << 23);
    const float    inv_scale = __uint_as_float(inv_bits);

    __nv_fp8x2_storage_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v0 = fminf(fmaxf(f[2 * i] * inv_scale, -fp8_max_f), fp8_max_f);
        const float v1 = fminf(fmaxf(f[2 * i + 1] * inv_scale, -fp8_max_f), fp8_max_f);
        q[i]           = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
    }
    out_u2.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
    out_u2.y = static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16);
    return exp;
}

__device__ __forceinline__ uint32_t quantize_head_d512_rd64_u4(uint4 u0,
                                                               uint4 u1,
                                                               uint8_t* __restrict__ fp8_head,
                                                               const float2* __restrict__ freqs_row,
                                                               float fp8_max_f,
                                                               float eps_f,
                                                               float inv_fp8_max_f) {
    const int lane = threadIdx.x & 31;
    const int col0 = lane * 8;
    const int col1 = 256 + lane * 8;

    // Unpack u1 only after Pass 0 to keep live FP32 registers compact.
    float f0[8];
    unpack_u4_bf16(u0, f0);
    uint2          out0_u2;
    const uint32_t exp0 =
        compute_ue8m0_quant_u2(f0, halfwarp_absmax_reduce(absmax8(f0)), fp8_max_f, eps_f, inv_fp8_max_f, out0_u2);
    *reinterpret_cast<uint2*>(fp8_head + col0) = out0_u2;

    float f1[8];
    unpack_u4_bf16(u1, f1);
    if (lane >= 24) {
        apply_rope4_vec<false>(f1, freqs_row, (lane - 24) * 4, 0x80000000u);
    }

    uint2          out1_u2;
    const uint32_t exp1 =
        compute_ue8m0_quant_u2(f1, halfwarp_absmax_reduce(absmax8(f1)), fp8_max_f, eps_f, inv_fp8_max_f, out1_u2);
    *reinterpret_cast<uint2*>(fp8_head + col1) = out1_u2;

    const uint32_t e0 = __shfl_sync(0xffffffffu, exp0, 0);
    const uint32_t e1 = __shfl_sync(0xffffffffu, exp0, 16);
    const uint32_t e2 = __shfl_sync(0xffffffffu, exp1, 0);
    const uint32_t e3 = __shfl_sync(0xffffffffu, exp1, 16);
    return e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
}

struct InvRopeQuantParams {
    const __nv_bfloat16* o_ptr;
    const float2*        freqs_ptr;
    uint8_t*             fp8_ptr;
    int32_t*             scale_ptr;
    int64_t              M;
    int64_t              scale_zero_rows;
    int64_t              max_pos;
    FastStrideDiv        q_len_div;
    int                  heads_per_group;
    int64_t              o_stride_token;
    int64_t              o_stride_head;
    int64_t              fp8_stride_group;
    int64_t              fp8_stride_token;
    int64_t              scale_stride_group;
    int64_t              scale_stride_k;
    float                fp8_max_f;
    float                eps_f;
    float                inv_fp8_max_f;
};

// Small-M warp-per-head kernel (saturates SMs when M is small).
template<typename PosT>
__global__ void dsv4_fused_inv_rope_fp8_quant_warp_kernel(InvRopeQuantParams p,
                                                          const PosT* __restrict__ pos_ptr,
                                                          int64_t       tma_M,
                                                          FastStrideDiv gh_div,
                                                          FastStrideDiv hpg_div,
                                                          int64_t       total_items) {
    const int     lane     = threadIdx.x & 31;
    const int64_t warp_gid = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp_gid >= total_items) {
        return;
    }

    int64_t m = 0, gh_idx = 0, g64 = 0, h_in_g64 = 0;
    gh_div.divmod(warp_gid, m, gh_idx);
    hpg_div.divmod(gh_idx, g64, h_in_g64);
    int32_t* sf_base = p.scale_ptr + g64 * p.scale_stride_group + h_in_g64 * p.scale_stride_k;

    if (m >= p.M) {
        if (lane == 0 && m < p.scale_zero_rows) {
            sf_base[m] = 0;
        }
        return;
    }

    const float2*        f_row    = p.freqs_ptr + resolve_freq_row(pos_ptr, p.q_len_div.div(m), p.max_pos) * 32;
    const __nv_bfloat16* o_head   = p.o_ptr + m * p.o_stride_token + gh_idx * p.o_stride_head;
    uint8_t*             fp8_head = p.fp8_ptr + g64 * p.fp8_stride_group + m * p.fp8_stride_token + h_in_g64 * 512;

    const uint4    u0     = __ldg(reinterpret_cast<const uint4*>(o_head + lane * 8));
    const uint4    u1     = __ldg(reinterpret_cast<const uint4*>(o_head + 256 + lane * 8));
    const uint32_t packed = quantize_head_d512_rd64_u4(u0, u1, fp8_head, f_row, p.fp8_max_f, p.eps_f, p.inv_fp8_max_f);
    if (lane == 0) {
        sf_base[m] = static_cast<int32_t>(packed);
        if (m == p.M - 1) {
            for (int64_t zm = tma_M; zm < p.scale_zero_rows; ++zm) {
                sf_base[zm] = 0;
            }
        }
    }
}

// Prefill 4-token-tile CTA kernel with double-buffered loads and shared s_freqs[4][32].
template<typename PosT>
__global__ void
dsv4_fused_inv_rope_fp8_quant_4tok_kernel(InvRopeQuantParams p, const PosT* __restrict__ pos_ptr, bool group_on_x) {
    __shared__ alignas(16) float2 s_freqs[4][32];

    const int64_t num_tok_tiles = (p.M + 3) >> 2;
    const int     g             = group_on_x ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
    const int64_t tok_tile      = group_on_x ? static_cast<int64_t>(blockIdx.y) : static_cast<int64_t>(blockIdx.x);
    const int64_t m_base        = tok_tile * 4;

    if (threadIdx.x < 128) {
        const int     tk = threadIdx.x >> 5;
        const int     q  = threadIdx.x & 31;
        const int64_t m  = m_base + tk;
        if (m < p.M) {
            const int64_t freq_row = resolve_freq_row(pos_ptr, p.q_len_div.div(m), p.max_pos);
            s_freqs[tk][q]         = __ldg(p.freqs_ptr + freq_row * 32 + q);
        }
    }

    const int            warp_id    = threadIdx.x >> 5;
    const int            lane       = threadIdx.x & 31;
    const __nv_bfloat16* o_g_base   = p.o_ptr + static_cast<int64_t>(g) * p.heads_per_group * p.o_stride_head;
    uint8_t*             fp8_g_base = p.fp8_ptr + static_cast<int64_t>(g) * p.fp8_stride_group;
    int32_t*             sf_g_base  = p.scale_ptr + static_cast<int64_t>(g) * p.scale_stride_group;

    uint4 u0_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4 u1_cur = make_uint4(0u, 0u, 0u, 0u);
    if (warp_id < p.heads_per_group && m_base < p.M) {
        const __nv_bfloat16* o_head0 =
            o_g_base + m_base * p.o_stride_token + static_cast<int64_t>(warp_id) * p.o_stride_head;
        u0_cur = __ldg(reinterpret_cast<const uint4*>(o_head0 + lane * 8));
        u1_cur = __ldg(reinterpret_cast<const uint4*>(o_head0 + 256 + lane * 8));
    }
    __syncthreads();

    for (int h = warp_id; h < p.heads_per_group; h += 8) {
        if (h != warp_id && m_base < p.M) {
            const __nv_bfloat16* o_head0 =
                o_g_base + m_base * p.o_stride_token + static_cast<int64_t>(h) * p.o_stride_head;
            u0_cur = __ldg(reinterpret_cast<const uint4*>(o_head0 + lane * 8));
            u1_cur = __ldg(reinterpret_cast<const uint4*>(o_head0 + 256 + lane * 8));
        }

        uint32_t packed[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int tk = 0; tk < 4; ++tk) {
            const int64_t m = m_base + tk;
            if (m < p.M) {
                uint4 u0_next = make_uint4(0u, 0u, 0u, 0u);
                uint4 u1_next = make_uint4(0u, 0u, 0u, 0u);
                if (tk < 3 && (m + 1) < p.M) {
                    const __nv_bfloat16* o_next =
                        o_g_base + (m + 1) * p.o_stride_token + static_cast<int64_t>(h) * p.o_stride_head;
                    u0_next = __ldg(reinterpret_cast<const uint4*>(o_next + lane * 8));
                    u1_next = __ldg(reinterpret_cast<const uint4*>(o_next + 256 + lane * 8));
                }

                uint8_t* fp8_head = fp8_g_base + m * p.fp8_stride_token + static_cast<int64_t>(h) * 512;
                packed[tk]        = quantize_head_d512_rd64_u4(
                    u0_cur, u1_cur, fp8_head, s_freqs[tk], p.fp8_max_f, p.eps_f, p.inv_fp8_max_f);
                if (tk < 3) {
                    u0_cur = u0_next;
                    u1_cur = u1_next;
                }
            }
        }
        if (lane == 0) {
            const int64_t sf_limit = p.M > p.scale_zero_rows ? p.M : p.scale_zero_rows;
            int32_t*      sf_col   = sf_g_base + static_cast<int64_t>(h) * p.scale_stride_k + m_base;
            if (m_base + 3 < sf_limit && ((reinterpret_cast<uintptr_t>(sf_col) & 15) == 0)) {
                *reinterpret_cast<uint4*>(sf_col) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            } else {
#pragma unroll
                for (int tk = 0; tk < 4; ++tk) {
                    if (m_base + tk < sf_limit) {
                        sf_col[tk] = static_cast<int32_t>(packed[tk]);
                    }
                }
            }
            if (tok_tile == num_tok_tiles - 1) {
                int32_t* sf_h = sf_g_base + static_cast<int64_t>(h) * p.scale_stride_k;
                for (int64_t zm = num_tok_tiles * 4; zm < p.scale_zero_rows; ++zm) {
                    sf_h[zm] = 0;
                }
            }
        }
    }
}

template<typename PosT>
void launch_inv_rope_fp8_quant_typed(const InvRopeQuantParams& p,
                                     const PosT*               pos_ptr,
                                     int                       n_groups,
                                     cudaStream_t              stream) {
    if (p.M < 128) {
        const int64_t       tma_M       = ((p.M + 3) >> 2) << 2;
        const int64_t       gh          = static_cast<int64_t>(n_groups) * p.heads_per_group;
        const int64_t       total_items = tma_M * gh;
        const FastStrideDiv gh_div      = make_fast_div(total_items, gh);
        const FastStrideDiv hpg_div     = make_fast_div(gh, p.heads_per_group);
        const int           block_dim   = (total_items <= 512) ? 32 : 128;
        const int64_t       warps_blk   = block_dim >> 5;
        const int           grid_dim    = static_cast<int>((total_items + warps_blk - 1) / warps_blk);
        dsv4_fused_inv_rope_fp8_quant_warp_kernel<PosT>
            <<<grid_dim, block_dim, 0, stream>>>(p, pos_ptr, tma_M, gh_div, hpg_div, total_items);
    } else {
        const int64_t num_tok_tiles = (p.M + 3) >> 2;
        const bool    group_on_x    = (num_tok_tiles <= 65535 && n_groups > 0);
        const dim3    grid(static_cast<unsigned int>(group_on_x ? n_groups : num_tok_tiles),
                        static_cast<unsigned int>(group_on_x ? num_tok_tiles : n_groups),
                        1);
        dsv4_fused_inv_rope_fp8_quant_4tok_kernel<PosT><<<grid, 256, 0, stream>>>(p, pos_ptr, group_on_x);
    }
}

// ---------------------------------------------------------------------------
// 3. dsv4_indexer_q_rope_fp8_fold (D == 128, split NoPE/RoPE, low-reg full grid)
// ---------------------------------------------------------------------------
template<typename WeightT>
__device__ __forceinline__ float load_scalar_weight(const WeightT* __restrict__ w_ptr, int64_t row) {
    if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
        return __bfloat162float(w_ptr[row]);
    } else {
        return w_ptr[row];
    }
}

// Keep fmaf operand ordering bit-exact with Triton indexer Q quant reference.
template<bool USE_FMA>
__device__ __forceinline__ void apply_indexer_rope_pair(float f[8], int p, float2 cs) {
    const float  e  = f[2 * p];
    const float  o  = f[2 * p + 1];
    const float  re = USE_FMA ? fmaf(e, cs.x, -(o * cs.y)) : (e * cs.x - o * cs.y);
    const float  ro = USE_FMA ? fmaf(o, cs.x, e * cs.y) : (o * cs.x + e * cs.y);
    const float2 rb = bf16x2_raw_to_float2(float2_to_bf16x2_raw(re, ro));
    f[2 * p]        = rb.x;
    f[2 * p + 1]    = rb.y;
}

__device__ __forceinline__ float
indexer_q_quant_store(const float f[8], uint8_t* __restrict__ q_fp8_ptr, int64_t row, int col, float fp8_max_f) {
    const float m     = halfwarp_absmax_reduce(absmax8(f));
    const float scale = fmaxf(__fdividef(m, fp8_max_f), 1e-12f);

    __nv_fp8x2_storage_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = __nv_cvt_float2_to_fp8x2(
            make_float2(__fdividef(f[2 * i], scale), __fdividef(f[2 * i + 1], scale)), __NV_SATFINITE, __NV_E4M3);
    }
    uint2 out_u2;
    out_u2.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
    out_u2.y = static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16);
    *reinterpret_cast<uint2*>(q_fp8_ptr + row * 128 + col) = out_u2;
    return scale;
}

// Pipelined 2D-grid kernel for freq_stride_n % 32 == 0 (D=128, RD=64).
template<typename WeightT>
__global__ void dsv4_indexer_q_rope_fp8_fold_grouped32_d64_kernel(const __nv_bfloat16* __restrict__ q_ptr,
                                                                  const WeightT* __restrict__ w_ptr,
                                                                  const float2* __restrict__ freqs_ptr,
                                                                  uint8_t* __restrict__ q_fp8_ptr,
                                                                  float* __restrict__ w_fold_ptr,
                                                                  int64_t freq_stride_n,
                                                                  float   fp8_max_f,
                                                                  bool    head_on_x) {
    __shared__ alignas(16) float2 s_freqs[32];
    __shared__ float              s_w[32];

    const int64_t freq_idx    = head_on_x ? static_cast<int64_t>(blockIdx.y) : static_cast<int64_t>(blockIdx.x);
    const int64_t head_tile   = head_on_x ? static_cast<int64_t>(blockIdx.x) : static_cast<int64_t>(blockIdx.y);
    const int64_t tile_base   = freq_idx * freq_stride_n + head_tile * 32;
    const int     sub_lane    = threadIdx.x & 15;
    const int     half_in_blk = threadIdx.x >> 4;
    const int     col         = sub_lane * 8;

    uint4 u = __ldg(reinterpret_cast<const uint4*>(q_ptr + (tile_base + half_in_blk) * 128 + col));
    if (threadIdx.x < 32) {
        s_freqs[threadIdx.x] = __ldg(freqs_ptr + freq_idx * 32 + threadIdx.x);
        s_w[threadIdx.x]     = load_scalar_weight(w_ptr, tile_base + threadIdx.x);
    }
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int     local_row = it * 8 + half_in_blk;
        const int64_t row       = tile_base + local_row;
        uint4         u_next    = make_uint4(0u, 0u, 0u, 0u);
        if (it < 3) {
            u_next = __ldg(reinterpret_cast<const uint4*>(q_ptr + (row + 8) * 128 + col));
        }

        float f[8];
        unpack_u4_bf16(u, f);
        u = u_next;

        if (sub_lane >= 8) {
            const int pair_base = (sub_lane - 8) * 4;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                apply_indexer_rope_pair<true>(f, p, s_freqs[pair_base + p]);
            }
        }

        const float scale = indexer_q_quant_store(f, q_fp8_ptr, row, col, fp8_max_f);
        if (sub_lane == 0) {
            w_fold_ptr[row] = s_w[local_row] * scale;
        }
    }
}

template<typename WeightT, bool RD_IS_64>
__global__ void dsv4_indexer_q_rope_fp8_fold_kernel(const __nv_bfloat16* __restrict__ q_ptr,
                                                    const WeightT* __restrict__ w_ptr,
                                                    const float2* __restrict__ freqs_ptr,
                                                    uint8_t* __restrict__ q_fp8_ptr,
                                                    float* __restrict__ w_fold_ptr,
                                                    int64_t       BSH,
                                                    FastStrideDiv fdiv,
                                                    int           rd,
                                                    float         fp8_max_f) {
    const int     sub_lane = threadIdx.x & 15;
    const int64_t row      = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 4) + (threadIdx.x >> 4);
    if (row >= BSH) {
        return;
    }

    const int col = sub_lane * 8;
    float     f[8];
    unpack_u4_bf16(*reinterpret_cast<const uint4*>(q_ptr + row * 128 + col), f);

    if constexpr (RD_IS_64) {
        (void)rd;
        if (sub_lane >= 8) {
            const float2* f_row     = freqs_ptr + fdiv.div(row) * 32;
            const int     pair_base = (sub_lane - 8) * 4;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                apply_indexer_rope_pair<false>(f, p, __ldg(f_row + pair_base + p));
            }
        }
    } else {
        const int nope_offset = 128 - rd;
        if (col + 7 >= nope_offset) {
            const float2* f_row = freqs_ptr + fdiv.div(row) * (rd >> 1);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int c_idx = col + 2 * p;
                if (c_idx >= nope_offset) {
                    apply_indexer_rope_pair<true>(f, p, __ldg(f_row + ((c_idx - nope_offset) >> 1)));
                }
            }
        }
    }

    const float scale = indexer_q_quant_store(f, q_fp8_ptr, row, col, fp8_max_f);
    if (sub_lane == 0) {
        w_fold_ptr[row] = load_scalar_weight(w_ptr, row) * scale;
    }
}

template<typename WeightT>
void launch_indexer_q_rope_typed(const __nv_bfloat16* q_ptr,
                                 const WeightT*       w_ptr,
                                 const float2*        freqs_ptr,
                                 uint8_t*             q_fp8_ptr,
                                 float*               w_fold_ptr,
                                 int64_t              BSH,
                                 int64_t              freq_stride_n,
                                 int                  rd,
                                 float                fp8_max_f,
                                 cudaStream_t         stream) {
    const int64_t n_freq = BSH / freq_stride_n;
    if (rd == 64 && freq_stride_n >= 32 && (freq_stride_n % 32 == 0) && BSH >= 4096) {
        const int64_t head_tiles = freq_stride_n / 32;
        if (head_tiles <= 65535) {
            const bool head_on_x = (n_freq <= 65535);
            const dim3 grid(static_cast<unsigned int>(head_on_x ? head_tiles : n_freq),
                            static_cast<unsigned int>(head_on_x ? n_freq : head_tiles),
                            1);
            dsv4_indexer_q_rope_fp8_fold_grouped32_d64_kernel<WeightT><<<grid, 128, 0, stream>>>(
                q_ptr, w_ptr, freqs_ptr, q_fp8_ptr, w_fold_ptr, freq_stride_n, fp8_max_f, head_on_x);
            return;
        }
    }

    const FastStrideDiv fdiv      = make_fast_div(BSH, freq_stride_n);
    int                 block_dim = 128, grid_dim = 0;
    select_grid_halfwarp_row(BSH, block_dim, grid_dim);

    if (rd == 64) {
        dsv4_indexer_q_rope_fp8_fold_kernel<WeightT, true><<<grid_dim, block_dim, 0, stream>>>(
            q_ptr, w_ptr, freqs_ptr, q_fp8_ptr, w_fold_ptr, BSH, fdiv, rd, fp8_max_f);
    } else {
        dsv4_indexer_q_rope_fp8_fold_kernel<WeightT, false><<<grid_dim, block_dim, 0, stream>>>(
            q_ptr, w_ptr, freqs_ptr, q_fp8_ptr, w_fold_ptr, BSH, fdiv, rd, fp8_max_f);
    }
}

}  // namespace
#endif  // USE_ROCM

void dsv4_fused_rmsnorm_rope(const torch::Tensor&                x,
                             const std::optional<torch::Tensor>& weight,
                             const torch::Tensor&                freqs_ri,
                             const std::optional<torch::Tensor>& position_ids,
                             torch::Tensor&                      out,
                             int64_t                             freq_stride_n,
                             int64_t                             rope_head_dim,
                             double                              eps,
                             bool                                inverse) {
#ifndef USE_ROCM
    const auto dev = x.device();
    TORCH_CHECK(x.is_cuda() && out.is_cuda() && freqs_ri.is_cuda() && out.device() == dev && freqs_ri.device() == dev,
                "x, out, and freqs_ri must be on the same CUDA device");
    at::cuda::CUDAGuard device_guard(dev);

    TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && x.dim() == 2 && out.sizes() == x.sizes()
                    && x.dtype() == torch::kBFloat16 && out.dtype() == torch::kBFloat16,
                "x and out must be contiguous matching [N, D] bfloat16 tensors");
    TORCH_CHECK(freqs_ri.is_contiguous() && freqs_ri.dtype() == torch::kFloat32 && freqs_ri.dim() >= 2
                    && freqs_ri.size(0) > 0 && freq_stride_n > 0,
                "freqs_ri must be contiguous CUDA float32 with dim >= 2, size(0) > 0, and freq_stride_n > 0");

    const int64_t N = x.size(0), D = x.size(1);
    TORCH_CHECK(D > 0 && D <= 1024 && (D % 8 == 0), "D must be multiple of 8 and <= 1024");
    TORCH_CHECK(rope_head_dim >= 0 && rope_head_dim <= D && (rope_head_dim % 2 == 0)
                    && (rope_head_dim == 0 || (freqs_ri.numel() / freqs_ri.size(0)) == rope_head_dim),
                "invalid rope_head_dim or freqs_ri trailing dim");
    if (weight.has_value()) {
        TORCH_CHECK(weight->defined() && weight->is_cuda() && weight->device() == dev && weight->is_contiguous()
                        && weight->dim() == 1 && weight->size(0) == D,
                    "weight must be contiguous 1D [D] CUDA tensor on the same device as x");
    }
    validate_optional_pos_ids(position_ids, dev, "x");
    if (N == 0) {
        return;
    }

    const int64_t n_freq_needed = (N + freq_stride_n - 1) / freq_stride_n;
    if (position_ids.has_value()) {
        TORCH_CHECK(position_ids->numel() >= n_freq_needed, "position_ids length must be >= ceil(N / freq_stride_n)");
    } else if (rope_head_dim > 0) {
        TORCH_CHECK(freqs_ri.size(0) >= n_freq_needed, "freqs_ri.size(0) must be >= ceil(N / freq_stride_n)");
    }

    const float2* freqs_ptr = reinterpret_cast<const float2*>(freqs_ri.data_ptr<float>());
    TORCH_CHECK(is_aligned(x.data_ptr(), 16) && is_aligned(out.data_ptr(), 16)
                    && (!weight.has_value() || is_aligned(weight->data_ptr(), 16))
                    && (rope_head_dim == 0 || is_aligned(freqs_ptr, rope_head_dim == 64 ? 16 : 8)),
                "dsv4_fused_rmsnorm_rope input/output/weight/freqs pointers must be vector aligned");

    const RmsNormRopeLaunchArgs args{
        freqs_ptr,
        N,
        static_cast<int>(D),
        freq_stride_n,
        freqs_ri.size(0),
        static_cast<int>(rope_head_dim),
        static_cast<float>(eps),
        inverse ? 0x80000000u : 0u,
        at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
        at::cuda::getCurrentCUDAStream(dev.index()),
    };
    const auto* x_ptr   = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    auto*       out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

    if (!weight.has_value()) {
        dispatch_pos_ids(position_ids, [&](const auto* pos_ptr) {
            launch_rmsnorm_rope_typed<float, false>(x_ptr, static_cast<const float*>(nullptr), pos_ptr, out_ptr, args);
        });
    } else if (weight->dtype() == torch::kBFloat16) {
        const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(weight->data_ptr<at::BFloat16>());
        dispatch_pos_ids(position_ids, [&](const auto* pos_ptr) {
            launch_rmsnorm_rope_typed<__nv_bfloat16, true>(x_ptr, w_ptr, pos_ptr, out_ptr, args);
        });
    } else if (weight->dtype() == torch::kFloat32) {
        const float* w_ptr = weight->data_ptr<float>();
        dispatch_pos_ids(position_ids, [&](const auto* pos_ptr) {
            launch_rmsnorm_rope_typed<float, true>(x_ptr, w_ptr, pos_ptr, out_ptr, args);
        });
    } else {
        TORCH_CHECK(false, "weight dtype must be bfloat16 or float32");
    }
    check_cuda_err("dsv4_fused_rmsnorm_rope");
#else
    TORCH_CHECK(false, "dsv4_fused_rmsnorm_rope CUDA op is not supported on ROCm");
#endif
}

void dsv4_fused_inv_rope_fp8_quant(const torch::Tensor&                o,
                                   const torch::Tensor&                freqs_ri,
                                   const std::optional<torch::Tensor>& position_ids,
                                   torch::Tensor&                      fp8_work,
                                   torch::Tensor&                      scale_work,
                                   int64_t                             q_len_per_b,
                                   int64_t                             n_groups,
                                   int64_t                             heads_per_group,
                                   int64_t                             nope_dim,
                                   int64_t                             rope_head_dim,
                                   int64_t                             quant_group_size,
                                   double                              fp8_max,
                                   double                              eps,
                                   int64_t                             scale_zero_rows) {
#ifndef USE_ROCM
    const auto dev = o.device();
    TORCH_CHECK(o.is_cuda() && freqs_ri.is_cuda() && fp8_work.is_cuda() && scale_work.is_cuda()
                    && freqs_ri.device() == dev && fp8_work.device() == dev && scale_work.device() == dev,
                "o, freqs_ri, fp8_work, and scale_work must be on the same CUDA device");
    at::cuda::CUDAGuard device_guard(dev);

    TORCH_CHECK(q_len_per_b > 0 && n_groups > 0 && heads_per_group > 0 && fp8_max > 0.0 && scale_zero_rows >= 0,
                "invalid scalar parameters for dsv4_fused_inv_rope_fp8_quant");
    TORCH_CHECK(o.dtype() == torch::kBFloat16 && freqs_ri.dtype() == torch::kFloat32 && freqs_ri.is_contiguous()
                    && fp8_work.dtype() == torch::kFloat8_e4m3fn && scale_work.dtype() == torch::kInt32,
                "invalid dtypes for dsv4_fused_inv_rope_fp8_quant");
    TORCH_CHECK(freqs_ri.dim() >= 2 && freqs_ri.size(0) > 0 && (freqs_ri.numel() / freqs_ri.size(0)) == 64,
                "freqs_ri must have dim >= 2, size(0) > 0, and trailing elements == 64");
    TORCH_CHECK(o.dim() == 3 && o.stride(2) == 1 && o.size(1) == n_groups * heads_per_group && o.size(2) == 512
                    && nope_dim == 448 && rope_head_dim == 64 && quant_group_size == 128 && o.stride(1) >= 512,
                "CUDA kernel requires o [M, n_groups*hpg, 512], nope_dim=448, rope_head_dim=64, quant_group_size=128");

    const int64_t M = o.size(0);
    TORCH_CHECK(M <= 1 || o.stride(0) >= o.size(1) * o.stride(1), "o token stride too small");
    TORCH_CHECK(fp8_work.dim() == 3 && fp8_work.stride(2) == 1 && fp8_work.size(0) >= n_groups && fp8_work.size(1) >= M
                    && fp8_work.size(2) >= heads_per_group * 512 && fp8_work.stride(1) >= heads_per_group * 512
                    && (n_groups == 1 || fp8_work.stride(0) >= M * fp8_work.stride(1)),
                "fp8_work shape/strides invalid");
    TORCH_CHECK(scale_work.dim() == 3 && scale_work.stride(1) == 1 && scale_work.size(0) >= n_groups
                    && scale_work.size(1) >= M && scale_work.size(2) >= heads_per_group
                    && scale_work.stride(2) >= std::max<int64_t>(M, scale_zero_rows)
                    && (n_groups == 1 || scale_work.stride(0) >= heads_per_group * scale_work.stride(2)),
                "scale_work shape/strides invalid");
    validate_optional_pos_ids(position_ids, dev, "o");
    if (M == 0) {
        return;
    }

    const int64_t n_freq_needed = (M + q_len_per_b - 1) / q_len_per_b;
    if (position_ids.has_value()) {
        TORCH_CHECK(position_ids->numel() >= n_freq_needed, "position_ids length must be >= ceil(M / q_len_per_b)");
    } else {
        TORCH_CHECK(freqs_ri.size(0) >= n_freq_needed, "freqs_ri.size(0) must be >= ceil(M / q_len_per_b)");
    }

    const float2* freqs_ptr = reinterpret_cast<const float2*>(freqs_ri.data_ptr<float>());
    TORCH_CHECK(is_aligned(o.data_ptr(), 16) && (o.stride(0) & 7) == 0 && (o.stride(1) & 7) == 0
                    && is_aligned(fp8_work.data_ptr(), 8) && (fp8_work.stride(0) & 7) == 0
                    && (fp8_work.stride(1) & 7) == 0 && is_aligned(freqs_ptr, 16),
                "dsv4_fused_inv_rope_fp8_quant pointers and strides must be vector aligned");

    const float              fp8_max_f = static_cast<float>(fp8_max);
    const InvRopeQuantParams params{
        reinterpret_cast<const __nv_bfloat16*>(o.data_ptr<at::BFloat16>()),
        freqs_ptr,
        reinterpret_cast<uint8_t*>(fp8_work.data_ptr()),
        scale_work.data_ptr<int32_t>(),
        M,
        scale_zero_rows,
        freqs_ri.size(0),
        make_fast_div(M, q_len_per_b),
        static_cast<int>(heads_per_group),
        o.stride(0),
        o.stride(1),
        fp8_work.stride(0),
        fp8_work.stride(1),
        scale_work.stride(0),
        scale_work.stride(2),
        fp8_max_f,
        static_cast<float>(eps),
        1.0f / fp8_max_f,
    };
    const int    n_groups_i = static_cast<int>(n_groups);
    cudaStream_t stream     = at::cuda::getCurrentCUDAStream(dev.index());

    dispatch_pos_ids(position_ids, [&](const auto* pos_ptr) {
        launch_inv_rope_fp8_quant_typed(params, pos_ptr, n_groups_i, stream);
    });
    check_cuda_err("dsv4_fused_inv_rope_fp8_quant");
#else
    TORCH_CHECK(false, "dsv4_fused_inv_rope_fp8_quant CUDA op is not supported on ROCm");
#endif
}

void dsv4_indexer_q_rope_fp8_fold(const torch::Tensor& q_bf16,
                                  const torch::Tensor& weights,
                                  const torch::Tensor& freqs_ri,
                                  torch::Tensor&       q_fp8,
                                  torch::Tensor&       w_fold,
                                  int64_t              freq_stride_n,
                                  int64_t              rope_head_dim,
                                  double               fp8_max) {
#ifndef USE_ROCM
    const auto dev = q_bf16.device();
    TORCH_CHECK(q_bf16.is_cuda() && weights.is_cuda() && freqs_ri.is_cuda() && q_fp8.is_cuda() && w_fold.is_cuda()
                    && weights.device() == dev && freqs_ri.device() == dev && q_fp8.device() == dev
                    && w_fold.device() == dev,
                "all tensors must be on the same CUDA device");
    at::cuda::CUDAGuard device_guard(dev);

    TORCH_CHECK(q_bf16.is_contiguous() && weights.is_contiguous() && freqs_ri.is_contiguous() && q_fp8.is_contiguous()
                    && w_fold.is_contiguous() && freq_stride_n > 0 && fp8_max > 0.0,
                "all tensors must be contiguous with freq_stride_n > 0 and fp8_max > 0");
    TORCH_CHECK(q_bf16.dim() == 2 && q_bf16.size(1) == 128 && q_bf16.dtype() == torch::kBFloat16
                    && q_fp8.sizes() == q_bf16.sizes() && q_fp8.dtype() == torch::kFloat8_e4m3fn && weights.dim() == 1
                    && weights.size(0) == q_bf16.size(0) && w_fold.dim() == 1 && w_fold.size(0) == q_bf16.size(0)
                    && w_fold.dtype() == torch::kFloat32,
                "invalid tensor shapes or dtypes for dsv4_indexer_q_rope_fp8_fold");
    TORCH_CHECK(freqs_ri.dtype() == torch::kFloat32 && rope_head_dim > 0 && rope_head_dim <= 128
                    && (rope_head_dim % 2 == 0) && freqs_ri.dim() >= 2 && freqs_ri.size(0) > 0
                    && (freqs_ri.numel() / freqs_ri.size(0)) == rope_head_dim,
                "invalid freqs_ri or rope_head_dim");

    const int64_t BSH = q_bf16.size(0);
    TORCH_CHECK((BSH % freq_stride_n) == 0, "BSH must be divisible by freq_stride_n");
    if (BSH == 0) {
        return;
    }
    TORCH_CHECK(freqs_ri.size(0) >= BSH / freq_stride_n, "freqs_ri.size(0) must be >= BSH / freq_stride_n");

    const float2* freqs_ptr = reinterpret_cast<const float2*>(freqs_ri.data_ptr<float>());
    TORCH_CHECK(is_aligned(q_bf16.data_ptr(), 16) && is_aligned(q_fp8.data_ptr(), 8)
                    && is_aligned(freqs_ptr, rope_head_dim == 64 ? 16 : 8),
                "q and freqs_ri pointers must be vector aligned");

    const auto*  q_ptr     = reinterpret_cast<const __nv_bfloat16*>(q_bf16.data_ptr<at::BFloat16>());
    auto*        q_fp8_ptr = reinterpret_cast<uint8_t*>(q_fp8.data_ptr());
    float*       w_fold_p  = w_fold.data_ptr<float>();
    cudaStream_t stream    = at::cuda::getCurrentCUDAStream(dev.index());
    const int    rd        = static_cast<int>(rope_head_dim);
    const float  fp8_max_f = static_cast<float>(fp8_max);

    if (weights.dtype() == torch::kBFloat16) {
        launch_indexer_q_rope_typed<__nv_bfloat16>(
            q_ptr,
            reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr<at::BFloat16>()),
            freqs_ptr,
            q_fp8_ptr,
            w_fold_p,
            BSH,
            freq_stride_n,
            rd,
            fp8_max_f,
            stream);
    } else if (weights.dtype() == torch::kFloat32) {
        launch_indexer_q_rope_typed<float>(q_ptr,
                                           weights.data_ptr<float>(),
                                           freqs_ptr,
                                           q_fp8_ptr,
                                           w_fold_p,
                                           BSH,
                                           freq_stride_n,
                                           rd,
                                           fp8_max_f,
                                           stream);
    } else {
        TORCH_CHECK(false, "weights dtype must be bfloat16 or float32");
    }
    check_cuda_err("dsv4_indexer_q_rope_fp8_fold");
#else
    TORCH_CHECK(false, "dsv4_indexer_q_rope_fp8_fold CUDA op is not supported on ROCm");
#endif
}

}  // namespace torch_ext
