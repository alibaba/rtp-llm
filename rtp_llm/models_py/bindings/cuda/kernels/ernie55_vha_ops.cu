#include "rtp_llm/models_py/bindings/cuda/kernels/ernie55_vha_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <atomic>

namespace rtp_llm {

bool ernie55_vha_device_supported(int device_id) {
    if (device_id < 0 || device_id >= 64) {
        return false;
    }
    static std::atomic<int> cached_caps[64];
    int cap = cached_caps[device_id].load(std::memory_order_relaxed);
    if (cap == 0) {
        int major = 0, minor = 0;
        cudaError_t err1 = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id);
        cudaError_t err2 = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_id);
        if (err1 != cudaSuccess || err2 != cudaSuccess) {
            return false;
        }
        cap = major * 10 + minor;
        cached_caps[device_id].store(cap, std::memory_order_relaxed);
    }
    return cap >= 89;
}

namespace {

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    float z, e, denom, inv;
    asm("mul.ftz.f32 %0, %1, %2;" : "=f"(z) : "f"(x), "f"(-1.4426950408889634f));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(z));
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(denom) : "f"(e), "f"(1.0f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(denom));
    return inv;
}

__device__ __forceinline__ float fast_exp_f32(float x) {
    float z, e;
    asm("mul.ftz.f32 %0, %1, %2;" : "=f"(z) : "f"(x), "f"(1.4426950408889634f));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(z));
    return e;
}

__device__ __forceinline__ __nv_bfloat162 eval_sigmoid_gate_bf16x2(
    __nv_bfloat162 z_pair, __nv_bfloat162 g_pair) {
    const float2 zf = __bfloat1622float2(z_pair);
    const float2 gf = __bfloat1622float2(g_pair);
    const __nv_bfloat162 s_bf = __float22bfloat162_rn(
        make_float2(fast_sigmoid_f32(gf.x), fast_sigmoid_f32(gf.y)));
    const float2 sf = __bfloat1622float2(s_bf);
    return __float22bfloat162_rn(make_float2(zf.x * sf.x, zf.y * sf.y));
}

__device__ __forceinline__ uint32_t ue8m0_exp_from_absmax(
    float absmax, float eps, float fp8_max, float& out_scale_raw) {
    const float a = fmaxf(absmax, eps);
    const float scale_raw = a * (1.0f / fp8_max);
    out_scale_raw = scale_raw;
    const uint32_t bits = __float_as_uint(scale_raw);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1 : 0);
    exp = min(max(exp, 1), 254);
    return static_cast<uint32_t>(exp);
}

__device__ __forceinline__ float ue8m0_inv_scale(uint32_t exp) {
    return __uint_as_float(((exp == 254u) ? 1u : (254u - exp)) << 23);
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_fp8x2_fast(float v0, float v1, float inv_s) {
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(v0 * inv_s, v1 * inv_s), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_fp8x2_ue8m0_inv(
    float v0, float v1, uint32_t exp, float inv_s, float fp8_max) {
    if (__builtin_expect(exp == 254u, 0)) {
        v0 *= 0.5f;
        v1 *= 0.5f;
    }
    (void)fp8_max;
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(v0 * inv_s, v1 * inv_s), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_fp8x2_ue8m0(
    float v0, float v1, uint32_t exp, float fp8_max) {
    return cvt_f32x2_to_fp8x2_ue8m0_inv(v0, v1, exp, ue8m0_inv_scale(exp), fp8_max);
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_fp8x2_div(
    float v0, float v1, float scale_raw, float fp8_max) {
    const float s0 = fminf(fmaxf(v0 / scale_raw, -fp8_max), fp8_max);
    const float s1 = fminf(fmaxf(v1 / scale_raw, -fp8_max), fp8_max);
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(s0, s1), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ void transpose_4x4_reg(
    uint32_t v0,
    uint32_t v1,
    uint32_t v2,
    uint32_t v3,
    int tid_in_grp,
    uint32_t& o0,
    uint32_t& o1,
    uint32_t& o2,
    uint32_t& o3) {
    const uint32_t sel0 = (tid_in_grp == 0) ? v0 : ((tid_in_grp == 1) ? v1 : ((tid_in_grp == 2) ? v2 : v3));
    const uint32_t sel1 = (tid_in_grp == 0) ? v1 : ((tid_in_grp == 1) ? v0 : ((tid_in_grp == 2) ? v3 : v2));
    const uint32_t sel2 = (tid_in_grp == 0) ? v2 : ((tid_in_grp == 1) ? v3 : ((tid_in_grp == 2) ? v0 : v1));
    const uint32_t sel3 = (tid_in_grp == 0) ? v3 : ((tid_in_grp == 1) ? v2 : ((tid_in_grp == 2) ? v1 : v0));

    const uint32_t r1 = __shfl_xor_sync(0xffffffffu, sel1, 1);
    const uint32_t r2 = __shfl_xor_sync(0xffffffffu, sel2, 2);
    const uint32_t r3 = __shfl_xor_sync(0xffffffffu, sel3, 3);

    o0 = (tid_in_grp == 0) ? sel0 : ((tid_in_grp == 1) ? r1 : ((tid_in_grp == 2) ? r2 : r3));
    o1 = (tid_in_grp == 0) ? r1 : ((tid_in_grp == 1) ? sel0 : ((tid_in_grp == 2) ? r3 : r2));
    o2 = (tid_in_grp == 0) ? r2 : ((tid_in_grp == 1) ? r3 : ((tid_in_grp == 2) ? sel0 : r1));
    o3 = (tid_in_grp == 0) ? r3 : ((tid_in_grp == 1) ? r2 : ((tid_in_grp == 2) ? r1 : sel0));
}

__device__ __forceinline__ int64_t compute_freq_t(
    int64_t t,
    const int32_t* __restrict__ pos_ptr,
    int64_t q_len_per_freq,
    int64_t rope_max_len,
    bool use_pos_table) {
    if (use_pos_table) {
        int64_t p = static_cast<int64_t>(__ldg(pos_ptr + t));
        if (p < 0) p = 0;
        if (p >= rope_max_len) p = rope_max_len - 1;
        return p;
    }
    if (q_len_per_freq == 1) {
        return t;
    }
    return t / q_len_per_freq;
}

__device__ __forceinline__ float2 load_freq_pair(
    const float* __restrict__ freq_row,
    int64_t pair_idx,
    int64_t freqs_stride_k) {
    if (freqs_stride_k == 2) {
        return __ldg(reinterpret_cast<const float2*>(freq_row + pair_idx * 2));
    }
    const float* fp = freq_row + pair_idx * freqs_stride_k;
    return make_float2(__ldg(fp), __ldg(fp + 1));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(gmem_ptr));
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(saddr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

__device__ __forceinline__ void bar_sync_2warps(int barrier_id) {
    asm volatile("bar.sync %0, 64;" ::"r"(barrier_id));
}
#endif

// ============================================================================
// 1. Identity VHA Prefill & Decode Kernels (16 threads/chunk, uint4 -> uint2)
// ============================================================================

template <int HEAD_DIM, bool HAS_ROPE, bool USE_POS_TABLE, bool SCALE_UE8M0, bool HAS_GATE, int BLOCK_T>
__global__ void __launch_bounds__(256)
_vha_gate_id_prefill_kernel(
    const __nv_bfloat16* __restrict__ o_ptr,
    const float* __restrict__ freqs_ri_ptr,
    const int32_t* __restrict__ pos_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    uint8_t* __restrict__ fp8_ptr,
    void* __restrict__ scale_ptr,
    int64_t num_tokens,
    int64_t tma_t,
    int64_t q_len_per_freq,
    int64_t rope_max_len,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t g_stride_t,
    int64_t fp8_stride_g,
    int64_t fp8_stride_t,
    int64_t scale_stride_k,
    int64_t nope_dim,
    int64_t heads_per_group,
    float eps,
    float fp8_max) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int NUM_CHUNKS = HEAD_DIM / 128;
    constexpr int HEADS_PER_CTA = (NUM_CHUNKS == 1) ? 16 : 8;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sw_id = tid >> 4;
    const int lane16 = tid & 15;
    const int64_t t_base = static_cast<int64_t>(blockIdx.x) * BLOCK_T;
    const int h_base = static_cast<int>(blockIdx.y) * HEADS_PER_CTA;
    const int h = h_base + ((NUM_CHUNKS == 1) ? sw_id : warp_id);
    const int64_t g_idx = h / heads_per_group;
    const int64_t h_in_g = h % heads_per_group;

    __shared__ uint8_t exp_smem[HEADS_PER_CTA * NUM_CHUNKS][BLOCK_T + 4];
    __shared__ float fscale_smem[SCALE_UE8M0 ? 1 : (HEADS_PER_CTA * NUM_CHUNKS)][SCALE_UE8M0 ? 1 : (BLOCK_T + 1)];
    __shared__ float2 freqs_smem[HAS_ROPE ? BLOCK_T : 1][HAS_ROPE ? 64 : 1];

    const int64_t rem_tokens = num_tokens - t_base;
    const int valid_tokens = (rem_tokens > 0) ? ((rem_tokens < BLOCK_T) ? static_cast<int>(rem_tokens) : BLOCK_T) : 0;

    if constexpr (HAS_ROPE) {
        const int rope_pairs = (HEAD_DIM - static_cast<int>(nope_dim)) >> 1;
        if (rope_pairs > 0 && valid_tokens > 0) {
            __shared__ int64_t freq_t_smem[BLOCK_T];
            if (tid < valid_tokens) {
                freq_t_smem[tid] = compute_freq_t(
                    t_base + tid, pos_ptr, q_len_per_freq, rope_max_len, USE_POS_TABLE);
            }
            __syncthreads();
            const int total_fp = valid_tokens * rope_pairs;
            for (int idx = tid; idx < total_fp; idx += 256) {
                const int t_off = idx / rope_pairs;
                const int p_idx = idx - t_off * rope_pairs;
                freqs_smem[t_off][p_idx] = load_freq_pair(
                    freqs_ri_ptr + freq_t_smem[t_off] * freqs_stride_t, p_idx, freqs_stride_k);
            }
            __syncthreads();
        }
    }

    for (int t_off = 0; t_off < valid_tokens; ++t_off) {
        const int64_t t = t_base + t_off;
        const __nv_bfloat16* o_row = o_ptr + t * o_stride_t + static_cast<int64_t>(h) * o_stride_h;
        uint8_t* fp8_row = fp8_ptr + g_idx * fp8_stride_g + t * fp8_stride_t + h_in_g * HEAD_DIM;

        constexpr int C_STEP = (NUM_CHUNKS == 1) ? 1 : 2;
        const int sw_in_warp = lane >> 4;
        #pragma unroll
        for (int c_base = 0; c_base < NUM_CHUNKS; c_base += C_STEP) {
            const int c = c_base + ((NUM_CHUNKS == 1) ? 0 : sw_in_warp);
            const int col_base = c * 128;
            const int col = col_base + lane16 * 8;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(o_row + col));
            const __nv_bfloat162* raw_bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            __nv_bfloat162 v_bf[4] = {raw_bf2[0], raw_bf2[1], raw_bf2[2], raw_bf2[3]};

            if constexpr (HAS_ROPE) {
                if (col_base + 128 > nope_dim && col + 6 >= nope_dim) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int64_t col_j = col + j * 2;
                        if (col_j >= nope_dim) {
                            const int pair_idx = static_cast<int>((col_j - nope_dim) >> 1);
                            const float2 cs = freqs_smem[t_off][pair_idx];
                            const float2 p = __bfloat1622float2(v_bf[j]);
                            v_bf[j] = __float22bfloat162_rn(
                                make_float2(p.x * cs.x + p.y * cs.y, p.y * cs.x - p.x * cs.y));
                        }
                    }
                }
            }

            if constexpr (HAS_GATE) {
                const uint4 g_raw = __ldg(reinterpret_cast<const uint4*>(
                    gate_ptr + t * g_stride_t + static_cast<int64_t>(h) * HEAD_DIM + col));
                const __nv_bfloat162* g_bf2 = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v_bf[j] = eval_sigmoid_gate_bf16x2(v_bf[j], g_bf2[j]);
                }
            }

            const __nv_bfloat162 amax2 = __hmax2(
                __hmax2(__habs2(v_bf[0]), __habs2(v_bf[1])),
                __hmax2(__habs2(v_bf[2]), __habs2(v_bf[3])));
            const float2 amf = __bfloat1622float2(amax2);
            float m = fmaxf(amf.x, amf.y);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            }

            float scale_raw = 0.0f;
            const uint32_t exp = ue8m0_exp_from_absmax(m, eps, fp8_max, scale_raw);
            uint2 q_out;
            uint16_t* q_u16 = reinterpret_cast<uint16_t*>(&q_out);

            if constexpr (SCALE_UE8M0) {
                const float inv_s = ue8m0_inv_scale(exp);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 vf = __bfloat1622float2(v_bf[j]);
                    q_u16[j] = cvt_f32x2_to_fp8x2_ue8m0_inv(vf.x, vf.y, exp, inv_s, fp8_max);
                }
                if (lane16 == 0) {
                    exp_smem[h % HEADS_PER_CTA * NUM_CHUNKS + c][t_off] = static_cast<uint8_t>(exp);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 vf = __bfloat1622float2(v_bf[j]);
                    q_u16[j] = cvt_f32x2_to_fp8x2_div(vf.x, vf.y, scale_raw, fp8_max);
                }
                if (lane16 == 0) {
                    fscale_smem[h % HEADS_PER_CTA * NUM_CHUNKS + c][t_off] = scale_raw;
                }
            }
            *reinterpret_cast<uint2*>(fp8_row + col) = q_out;
        }
    }

    __syncthreads();

    if (lane < BLOCK_T) {
        const int64_t t_out = t_base + lane;
        if (t_out < tma_t) {
            const bool valid = t_out < num_tokens;
            if constexpr (SCALE_UE8M0) {
                constexpr int PACKS = (HEADS_PER_CTA * NUM_CHUNKS) / 4;
                const int pack_base = (h_base * NUM_CHUNKS) / 4;
                uint32_t* s_i32 = reinterpret_cast<uint32_t*>(scale_ptr);
                if (warp_id < PACKS) {
                    uint32_t packed = 0u;
                    if (valid) {
                        const int r = warp_id * 4;
                        packed = static_cast<uint32_t>(exp_smem[r + 0][lane]) |
                                 (static_cast<uint32_t>(exp_smem[r + 1][lane]) << 8) |
                                 (static_cast<uint32_t>(exp_smem[r + 2][lane]) << 16) |
                                 (static_cast<uint32_t>(exp_smem[r + 3][lane]) << 24);
                    }
                    s_i32[t_out + static_cast<int64_t>(pack_base + warp_id) * scale_stride_k] = packed;
                }
            } else {
                float* s_f32 = reinterpret_cast<float*>(scale_ptr);
                constexpr int TOTAL_SF = HEADS_PER_CTA * NUM_CHUNKS;
                for (int sf_loc = warp_id; sf_loc < TOTAL_SF; sf_loc += 8) {
                    const int64_t sf_idx = static_cast<int64_t>(h_base) * NUM_CHUNKS + sf_loc;
                    s_f32[t_out + sf_idx * scale_stride_k] = valid ? fscale_smem[sf_loc][lane] : 0.0f;
                }
            }
        }
    }
#else
    __trap();
#endif
}

template <int HEAD_DIM, bool HAS_ROPE, bool USE_POS_TABLE, bool SCALE_UE8M0, bool HAS_GATE>
__global__ void __launch_bounds__(128)
_vha_gate_id_decode_kernel(
    const __nv_bfloat16* __restrict__ o_ptr,
    const float* __restrict__ freqs_ri_ptr,
    const int32_t* __restrict__ pos_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    uint8_t* __restrict__ fp8_ptr,
    void* __restrict__ scale_ptr,
    int64_t num_tokens,
    int64_t q_len_per_freq,
    int64_t rope_max_len,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t g_stride_t,
    int64_t fp8_stride_g,
    int64_t fp8_stride_t,
    int64_t scale_stride_k,
    int64_t nope_dim,
    int64_t heads_per_group,
    float eps,
    float fp8_max) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int NUM_CHUNKS = HEAD_DIM / 128;
    constexpr int HEADS_PER_CTA = 4;
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int h_base = static_cast<int>(blockIdx.y) * HEADS_PER_CTA;
    const int h = h_base + warp_id;

    if (t >= num_tokens) {
        if constexpr (SCALE_UE8M0) {
            constexpr int PACKS = (HEADS_PER_CTA * NUM_CHUNKS) / 4;
            if (threadIdx.x < PACKS) {
                const int pack_base = (h_base * NUM_CHUNKS) / 4;
                reinterpret_cast<uint32_t*>(scale_ptr)[t + static_cast<int64_t>(pack_base + threadIdx.x) * scale_stride_k] = 0u;
            }
        } else {
            if (lane < NUM_CHUNKS) {
                const int64_t sf_idx = static_cast<int64_t>(h) * NUM_CHUNKS + lane;
                reinterpret_cast<float*>(scale_ptr)[t + sf_idx * scale_stride_k] = 0.0f;
            }
        }
        return;
    }

    __shared__ uint8_t exp_smem[HEADS_PER_CTA * NUM_CHUNKS];

    int64_t freq_t = 0;
    if constexpr (HAS_ROPE) {
        freq_t = compute_freq_t(t, pos_ptr, q_len_per_freq, rope_max_len, USE_POS_TABLE);
    }

    const int64_t g_idx = h / heads_per_group;
    const int64_t h_in_g = h % heads_per_group;
    const __nv_bfloat16* o_row = o_ptr + t * o_stride_t + static_cast<int64_t>(h) * o_stride_h;
    uint8_t* fp8_row = fp8_ptr + g_idx * fp8_stride_g + t * fp8_stride_t + h_in_g * HEAD_DIM;

    uint32_t packed_self = 0u;
    for (int c = 0; c < NUM_CHUNKS; ++c) {
        const int col_base = c * 128;
        const int col = col_base + lane * 4;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(o_row + col));
        const __nv_bfloat162* raw_bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        __nv_bfloat162 v01 = raw_bf2[0];
        __nv_bfloat162 v23 = raw_bf2[1];

        if constexpr (HAS_ROPE) {
            if (col_base + 128 > nope_dim) {
                const int64_t col0 = col;
                const int64_t col2 = col + 2;
                const float* freq_row = freqs_ri_ptr + freq_t * freqs_stride_t;
                if (col0 >= nope_dim) {
                    const float2 cs = load_freq_pair(freq_row, (col0 - nope_dim) >> 1, freqs_stride_k);
                    const float2 p = __bfloat1622float2(v01);
                    v01 = __float22bfloat162_rn(make_float2(p.x * cs.x + p.y * cs.y, p.y * cs.x - p.x * cs.y));
                }
                if (col2 >= nope_dim) {
                    const float2 cs = load_freq_pair(freq_row, (col2 - nope_dim) >> 1, freqs_stride_k);
                    const float2 p = __bfloat1622float2(v23);
                    v23 = __float22bfloat162_rn(make_float2(p.x * cs.x + p.y * cs.y, p.y * cs.x - p.x * cs.y));
                }
            }
        }

        if constexpr (HAS_GATE) {
            const uint2 g_raw = __ldg(reinterpret_cast<const uint2*>(
                gate_ptr + t * g_stride_t + static_cast<int64_t>(h) * HEAD_DIM + col));
            const __nv_bfloat162* g_bf2 = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
            v01 = eval_sigmoid_gate_bf16x2(v01, g_bf2[0]);
            v23 = eval_sigmoid_gate_bf16x2(v23, g_bf2[1]);
        }

        const float2 amf = __bfloat1622float2(__hmax2(__habs2(v01), __habs2(v23)));
        float m = fmaxf(amf.x, amf.y);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }

        float scale_raw = 0.0f;
        const uint32_t exp = ue8m0_exp_from_absmax(m, eps, fp8_max, scale_raw);
        uint16_t q01, q23;
        const float2 f01 = __bfloat1622float2(v01);
        const float2 f23 = __bfloat1622float2(v23);
        if constexpr (SCALE_UE8M0) {
            q01 = cvt_f32x2_to_fp8x2_ue8m0(f01.x, f01.y, exp, fp8_max);
            q23 = cvt_f32x2_to_fp8x2_ue8m0(f23.x, f23.y, exp, fp8_max);
            if (lane == 0) {
                if constexpr (NUM_CHUNKS == 4) {
                    packed_self |= (exp << (c * 8));
                } else {
                    exp_smem[warp_id * NUM_CHUNKS + c] = static_cast<uint8_t>(exp);
                }
            }
        } else {
            q01 = cvt_f32x2_to_fp8x2_div(f01.x, f01.y, scale_raw, fp8_max);
            q23 = cvt_f32x2_to_fp8x2_div(f23.x, f23.y, scale_raw, fp8_max);
            if (lane == 0) {
                const int64_t sf_idx = static_cast<int64_t>(h) * NUM_CHUNKS + c;
                reinterpret_cast<float*>(scale_ptr)[t + sf_idx * scale_stride_k] = scale_raw;
            }
        }
        const uint32_t q4 = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
        *reinterpret_cast<uint32_t*>(fp8_row + col) = q4;
    }

    if constexpr (SCALE_UE8M0) {
        if constexpr (NUM_CHUNKS == 4) {
            if (lane == 0) {
                reinterpret_cast<uint32_t*>(scale_ptr)[t + static_cast<int64_t>(h) * scale_stride_k] = packed_self;
            }
        } else {
            __syncthreads();
            constexpr int PACKS = (HEADS_PER_CTA * NUM_CHUNKS) / 4;
            if (threadIdx.x < PACKS) {
                const int pack_base = (h_base * NUM_CHUNKS) / 4;
                const int r = static_cast<int>(threadIdx.x) * 4;
                const uint32_t packed = static_cast<uint32_t>(exp_smem[r + 0]) |
                                        (static_cast<uint32_t>(exp_smem[r + 1]) << 8) |
                                        (static_cast<uint32_t>(exp_smem[r + 2]) << 16) |
                                        (static_cast<uint32_t>(exp_smem[r + 3]) << 24);
                reinterpret_cast<uint32_t*>(scale_ptr)[t + static_cast<int64_t>(pack_base + threadIdx.x) * scale_stride_k] = packed;
            }
        }
    }
#else
    __trap();
#endif
}

// ============================================================================
// 2. Mix VHA Prefill & Decode Kernels (128-thread [64,64] 3-stage / 2-stage+smem)
// ============================================================================

template <int HEAD_DIM, int STAGES, bool SMEM_GATE, bool STAGE_L_SMEM>
struct alignas(128) MixPrefillSmem {
    static constexpr int NUM_CHUNKS = HEAD_DIM / 128;
    static constexpr int TOTAL_PACKS = (64 * NUM_CHUNKS) / 4;

    alignas(16) __nv_bfloat16 o_stage[STAGES][64 * 128];
    alignas(16) __nv_bfloat16 g_stage[SMEM_GATE ? (STAGES * 64 * 128) : 8];
    alignas(16) uint32_t l_stage[STAGE_L_SMEM ? (16 * 128) : 4];
};

template <int HEAD_DIM, bool HAS_ROPE, bool USE_POS_TABLE, bool SCALE_UE8M0, bool HAS_GATE, bool ROPE_LAST_64,
          int BLOCK_T, int STAGES, bool SMEM_GATE, bool USE_STCS, int MIN_CTAS, bool STAGE_L_SMEM>
__global__ void __launch_bounds__(128, MIN_CTAS)
_vha_gate_mix_prefill_kernel(
    const __nv_bfloat16* __restrict__ o_ptr,
    const __nv_bfloat16* __restrict__ mix_ptr,
    const float* __restrict__ freqs_ri_ptr,
    const int32_t* __restrict__ pos_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    uint8_t* __restrict__ fp8_ptr,
    void* __restrict__ scale_ptr,
    int64_t num_tokens,
    int64_t tma_t,
    int64_t q_len_per_freq,
    int64_t rope_max_len,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t g_stride_t,
    int64_t fp8_stride_g,
    int64_t fp8_stride_t,
    int64_t scale_stride_k,
    int64_t nope_dim,
    int64_t heads_per_group,
    float eps,
    float fp8_max) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using Smem = MixPrefillSmem<HEAD_DIM, STAGES, SMEM_GATE, STAGE_L_SMEM>;
    constexpr int NUM_CHUNKS = Smem::NUM_CHUNKS;
    constexpr int TOTAL_PACKS = Smem::TOTAL_PACKS;

    extern __shared__ uint8_t raw_smem[];
    Smem& smem = *reinterpret_cast<Smem*>(raw_smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int h0 = warp_id * 16 + group_id;
    const int h1 = h0 + 8;

    uint32_t a[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int k0 = ks * 16 + tid_in_grp * 2;
        const int k1 = k0 + 8;
        a[ks][0] = __ldg(reinterpret_cast<const uint32_t*>(&mix_ptr[h0 * 64 + k0]));
        a[ks][1] = __ldg(reinterpret_cast<const uint32_t*>(&mix_ptr[h1 * 64 + k0]));
        a[ks][2] = __ldg(reinterpret_cast<const uint32_t*>(&mix_ptr[h0 * 64 + k1]));
        a[ks][3] = __ldg(reinterpret_cast<const uint32_t*>(&mix_ptr[h1 * 64 + k1]));
    }

    const int64_t t_base = static_cast<int64_t>(blockIdx.x) * BLOCK_T;
    const int64_t rem_tokens = num_tokens - t_base;
    const int valid_tokens = (rem_tokens > 0) ? ((rem_tokens < BLOCK_T) ? static_cast<int>(rem_tokens) : BLOCK_T) : 0;
    const int total_chunks = valid_tokens * NUM_CHUNKS;

    const int64_t g0_idx = h0 / heads_per_group;
    const int64_t h0_in_g = h0 % heads_per_group;
    const int64_t g1_idx = h1 / heads_per_group;
    const int64_t h1_in_g = h1 % heads_per_group;
    uint8_t* fp8_row_h0 = fp8_ptr + g0_idx * fp8_stride_g + t_base * fp8_stride_t +
                          h0_in_g * HEAD_DIM + tid_in_grp * 16;
    uint8_t* fp8_row_h1 = fp8_ptr + g1_idx * fp8_stride_g + t_base * fp8_stride_t +
                          h1_in_g * HEAD_DIM + tid_in_grp * 16;

    const int o_c16 = tid & 15;
    const int o_h_base = tid >> 4;
    const int o_phys_c16 = o_c16 ^ (o_h_base & 7);

    auto issue_tile_stage = [&](int stage, int t_off_s, int c_s) {
        const __nv_bfloat16* o_tok_col = o_ptr + (t_base + t_off_s) * o_stride_t + c_s * 128 + o_c16 * 8;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int h = o_h_base + s * 8;
            cp_async_16(&smem.o_stage[stage][h * 128 + o_phys_c16 * 8],
                        o_tok_col + static_cast<int64_t>(h) * o_stride_h);
        }
        if constexpr (HAS_GATE && SMEM_GATE) {
            const __nv_bfloat16* g_tok_col = gate_ptr + (t_base + t_off_s) * g_stride_t + c_s * 128 + o_c16 * 8;
            __nv_bfloat16* gs_base = &smem.g_stage[stage * (64 * 128)];
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int h = o_h_base + s * 8;
                cp_async_16(&gs_base[h * 128 + o_phys_c16 * 8],
                            g_tok_col + static_cast<int64_t>(h) * HEAD_DIM);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };
    auto advance_c = [&](int& t_v, int& c_v) {
        if (++c_v == NUM_CHUNKS) {
            c_v = 0;
            ++t_v;
        }
    };

    int iss_t = 0;
    int iss_c = 0;
    const int prefill_lim = (total_chunks < STAGES) ? total_chunks : STAGES;
    for (int p = 0; p < prefill_lim; ++p) {
        issue_tile_stage(p, iss_t, iss_c);
        advance_c(iss_t, iss_c);
    }

    const int mat_id = lane >> 3;
    const int r = lane & 7;
    const int h_mat_off = (mat_id & 1) * 8 + r;
    const int n_mat_off_L = (mat_id >> 1) * 8;

    uint32_t packed0 = 0u;
    uint32_t packed1 = 0u;
    int c = 0;
    int64_t t_cur = t_base;

    for (int c_iter = 0; c_iter < total_chunks; ++c_iter) {
        const int sCur = c_iter % STAGES;
        const int pending = (total_chunks - 1 - c_iter < STAGES - 1) ? (total_chunks - 1 - c_iter) : (STAGES - 1);
        if (pending == 0) {
            asm volatile("cp.async.wait_group 0;\n");
        } else {
            asm volatile("cp.async.wait_group 1;\n");
        }
        __syncthreads();

        const int col_base = c * 128;
        uint32_t v0_L_reg[STAGE_L_SMEM ? 1 : 8] = {};
        uint32_t v1_L_reg[STAGE_L_SMEM ? 1 : 8] = {};
        float m0 = 0.0f;
        float m1 = 0.0f;
        {
            float acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[nt][0] = 0.0f;
                acc[nt][1] = 0.0f;
                acc[nt][2] = 0.0f;
                acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int h_ld = ks * 16 + h_mat_off;
                #pragma unroll
                for (int n16 = 0; n16 < 4; ++n16) {
                    const int col_ld = n16 * 16 + n_mat_off_L;
                    const int phys_c8 = (col_ld >> 3) ^ (h_ld & 7);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_m8n8_x4_trans(b0, b1, b2, b3, &smem.o_stage[sCur][h_ld * 128 + phys_c8 * 8]);
                    mma_m16n8k16_bf16(acc[n16 * 2 + 0], a[ks], b0, b1);
                    mma_m16n8k16_bf16(acc[n16 * 2 + 1], a[ks], b2, b3);
                }
            }
            if constexpr (HAS_ROPE && !ROPE_LAST_64) {
                if (col_base + 64 > nope_dim) {
                    const int64_t ft = compute_freq_t(t_cur, pos_ptr, q_len_per_freq, rope_max_len, USE_POS_TABLE);
                    const float* freq_row = freqs_ri_ptr + ft * freqs_stride_t;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int64_t col_even = col_base + nt * 8 + tid_in_grp * 2;
                        if (col_even >= nope_dim) {
                            const float2 cs = load_freq_pair(freq_row, (col_even - nope_dim) >> 1, freqs_stride_k);
                            const float e0 = acc[nt][0], o0 = acc[nt][1];
                            const float e1 = acc[nt][2], o1 = acc[nt][3];
                            acc[nt][0] = e0 * cs.x + o0 * cs.y;
                            acc[nt][1] = o0 * cs.x - e0 * cs.y;
                            acc[nt][2] = e1 * cs.x + o1 * cs.y;
                            acc[nt][3] = o1 * cs.x - e1 * cs.y;
                        }
                    }
                }
            }
            uint32_t v0_loc[8], v1_loc[8];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
                const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
                v0_loc[nt] = *reinterpret_cast<const uint32_t*>(&b01);
                v1_loc[nt] = *reinterpret_cast<const uint32_t*>(&b23);
            }
            if constexpr (HAS_GATE && SMEM_GATE) {
                const __nv_bfloat16* gs_base = &smem.g_stage[sCur * (64 * 128)];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int col_local = nt * 8 + tid_in_grp * 2;
                    const int c8 = col_local >> 3;
                    const int elem_in_c8 = col_local & 7;
                    const int p0 = (c8 ^ (h0 & 7)) * 8 + elem_in_c8;
                    const int p1 = (c8 ^ (h1 & 7)) * 8 + elem_in_c8;
                    const __nv_bfloat162 r0 = eval_sigmoid_gate_bf16x2(
                        *reinterpret_cast<const __nv_bfloat162*>(&v0_loc[nt]),
                        *reinterpret_cast<const __nv_bfloat162*>(&gs_base[h0 * 128 + p0]));
                    const __nv_bfloat162 r1 = eval_sigmoid_gate_bf16x2(
                        *reinterpret_cast<const __nv_bfloat162*>(&v1_loc[nt]),
                        *reinterpret_cast<const __nv_bfloat162*>(&gs_base[h1 * 128 + p1]));
                    v0_loc[nt] = *reinterpret_cast<const uint32_t*>(&r0);
                    v1_loc[nt] = *reinterpret_cast<const uint32_t*>(&r1);
                }
            }
            __nv_bfloat162 am0 = __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v0_loc[0]));
            __nv_bfloat162 am1 = __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v1_loc[0]));
            #pragma unroll
            for (int nt = 1; nt < 8; ++nt) {
                am0 = __hmax2(am0, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v0_loc[nt])));
                am1 = __hmax2(am1, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v1_loc[nt])));
            }
            const float2 am0f = __bfloat1622float2(am0);
            const float2 am1f = __bfloat1622float2(am1);
            m0 = fmaxf(am0f.x, am0f.y);
            m1 = fmaxf(am1f.x, am1f.y);
            if constexpr (STAGE_L_SMEM) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    smem.l_stage[nt * 128 + tid] = v0_loc[nt];
                    smem.l_stage[(8 + nt) * 128 + tid] = v1_loc[nt];
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    v0_L_reg[nt] = v0_loc[nt];
                    v1_L_reg[nt] = v1_loc[nt];
                }
            }
        }

        float acc_R[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc_R[nt][0] = 0.0f;
            acc_R[nt][1] = 0.0f;
            acc_R[nt][2] = 0.0f;
            acc_R[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int h_ld = ks * 16 + h_mat_off;
            #pragma unroll
            for (int n16 = 0; n16 < 4; ++n16) {
                const int col_ld = 64 + n16 * 16 + n_mat_off_L;
                const int phys_c8 = (col_ld >> 3) ^ (h_ld & 7);
                uint32_t b0, b1, b2, b3;
                ldmatrix_m8n8_x4_trans(b0, b1, b2, b3, &smem.o_stage[sCur][h_ld * 128 + phys_c8 * 8]);
                mma_m16n8k16_bf16(acc_R[n16 * 2 + 0], a[ks], b0, b1);
                mma_m16n8k16_bf16(acc_R[n16 * 2 + 1], a[ks], b2, b3);
            }
        }
        if constexpr (!(HAS_GATE && SMEM_GATE)) {
            __syncthreads();
            if (c_iter + STAGES < total_chunks) {
                issue_tile_stage(sCur, iss_t, iss_c);
                advance_c(iss_t, iss_c);
            }
        }
        if constexpr (HAS_ROPE) {
            if constexpr (ROPE_LAST_64) {
                if (c == NUM_CHUNKS - 1) {
                    const int64_t ft = compute_freq_t(t_cur, pos_ptr, q_len_per_freq, rope_max_len, USE_POS_TABLE);
                    const float* freq_row = freqs_ri_ptr + ft * freqs_stride_t;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const float2 cs = load_freq_pair(freq_row, nt * 4 + tid_in_grp, freqs_stride_k);
                        const float e0 = acc_R[nt][0], o0 = acc_R[nt][1];
                        const float e1 = acc_R[nt][2], o1 = acc_R[nt][3];
                        acc_R[nt][0] = e0 * cs.x + o0 * cs.y;
                        acc_R[nt][1] = o0 * cs.x - e0 * cs.y;
                        acc_R[nt][2] = e1 * cs.x + o1 * cs.y;
                        acc_R[nt][3] = o1 * cs.x - e1 * cs.y;
                    }
                }
            } else if (col_base + 128 > nope_dim) {
                const int64_t ft = compute_freq_t(t_cur, pos_ptr, q_len_per_freq, rope_max_len, USE_POS_TABLE);
                const float* freq_row = freqs_ri_ptr + ft * freqs_stride_t;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int64_t col_even = col_base + 64 + nt * 8 + tid_in_grp * 2;
                    if (col_even >= nope_dim) {
                        const float2 cs = load_freq_pair(freq_row, (col_even - nope_dim) >> 1, freqs_stride_k);
                        const float e0 = acc_R[nt][0], o0 = acc_R[nt][1];
                        const float e1 = acc_R[nt][2], o1 = acc_R[nt][3];
                        acc_R[nt][0] = e0 * cs.x + o0 * cs.y;
                        acc_R[nt][1] = o0 * cs.x - e0 * cs.y;
                        acc_R[nt][2] = e1 * cs.x + o1 * cs.y;
                        acc_R[nt][3] = o1 * cs.x - e1 * cs.y;
                    }
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(acc_R[nt][0], acc_R[nt][1]));
            const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(acc_R[nt][2], acc_R[nt][3]));
            *reinterpret_cast<uint32_t*>(&acc_R[nt][0]) = *reinterpret_cast<const uint32_t*>(&b01);
            *reinterpret_cast<uint32_t*>(&acc_R[nt][2]) = *reinterpret_cast<const uint32_t*>(&b23);
        }
        if constexpr (HAS_GATE && SMEM_GATE) {
            const __nv_bfloat16* gs_base = &smem.g_stage[sCur * (64 * 128)];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col_local = 64 + nt * 8 + tid_in_grp * 2;
                const int c8 = col_local >> 3;
                const int elem_in_c8 = col_local & 7;
                const int p0 = (c8 ^ (h0 & 7)) * 8 + elem_in_c8;
                const int p1 = (c8 ^ (h1 & 7)) * 8 + elem_in_c8;
                const __nv_bfloat162 r0 = eval_sigmoid_gate_bf16x2(
                    *reinterpret_cast<const __nv_bfloat162*>(&acc_R[nt][0]),
                    *reinterpret_cast<const __nv_bfloat162*>(&gs_base[h0 * 128 + p0]));
                const __nv_bfloat162 r1 = eval_sigmoid_gate_bf16x2(
                    *reinterpret_cast<const __nv_bfloat162*>(&acc_R[nt][2]),
                    *reinterpret_cast<const __nv_bfloat162*>(&gs_base[h1 * 128 + p1]));
                *reinterpret_cast<uint32_t*>(&acc_R[nt][0]) = *reinterpret_cast<const uint32_t*>(&r0);
                *reinterpret_cast<uint32_t*>(&acc_R[nt][2]) = *reinterpret_cast<const uint32_t*>(&r1);
            }
            __syncthreads();
            if (c_iter + STAGES < total_chunks) {
                issue_tile_stage(sCur, iss_t, iss_c);
                advance_c(iss_t, iss_c);
            }
        }
        {
            __nv_bfloat162 am0 = __habs2(*reinterpret_cast<const __nv_bfloat162*>(&acc_R[0][0]));
            __nv_bfloat162 am1 = __habs2(*reinterpret_cast<const __nv_bfloat162*>(&acc_R[0][2]));
            #pragma unroll
            for (int nt = 1; nt < 8; ++nt) {
                am0 = __hmax2(am0, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&acc_R[nt][0])));
                am1 = __hmax2(am1, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&acc_R[nt][2])));
            }
            const float2 am0f = __bfloat1622float2(am0);
            const float2 am1f = __bfloat1622float2(am1);
            m0 = fmaxf(m0, fmaxf(am0f.x, am0f.y));
            m1 = fmaxf(m1, fmaxf(am1f.x, am1f.y));
        }

        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

        float sr0 = 0.0f, sr1 = 0.0f;
        const uint32_t exp0 = ue8m0_exp_from_absmax(m0, eps, fp8_max, sr0);
        const uint32_t exp1 = ue8m0_exp_from_absmax(m1, eps, fp8_max, sr1);

        auto quant_store_from = [&](auto get_bf2, uint32_t exp_v, float sr_v, uint8_t* dst) {
            uint32_t p[4];
            if constexpr (SCALE_UE8M0) {
                const float inv_s = ue8m0_inv_scale(exp_v);
                if (__builtin_expect(exp_v == 254u, 0)) {
                    const __nv_bfloat162 half_b2 = __float2bfloat162_rn(0.5f);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 f0 = __bfloat1622float2(__hmul2(get_bf2(2 * k), half_b2));
                        const float2 f1 = __bfloat1622float2(__hmul2(get_bf2(2 * k + 1), half_b2));
                        const uint16_t lo = cvt_f32x2_to_fp8x2_fast(f0.x, f0.y, inv_s);
                        const uint16_t hi = cvt_f32x2_to_fp8x2_fast(f1.x, f1.y, inv_s);
                        p[k] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 f0 = __bfloat1622float2(get_bf2(2 * k));
                        const float2 f1 = __bfloat1622float2(get_bf2(2 * k + 1));
                        const uint16_t lo = cvt_f32x2_to_fp8x2_fast(f0.x, f0.y, inv_s);
                        const uint16_t hi = cvt_f32x2_to_fp8x2_fast(f1.x, f1.y, inv_s);
                        p[k] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 f0 = __bfloat1622float2(get_bf2(2 * k));
                    const float2 f1 = __bfloat1622float2(get_bf2(2 * k + 1));
                    const uint16_t lo = cvt_f32x2_to_fp8x2_div(f0.x, f0.y, sr_v, fp8_max);
                    const uint16_t hi = cvt_f32x2_to_fp8x2_div(f1.x, f1.y, sr_v, fp8_max);
                    p[k] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
            }
            uint32_t o0, o1, o2, o3;
            transpose_4x4_reg(p[0], p[1], p[2], p[3], tid_in_grp, o0, o1, o2, o3);
            uint4 v_fp8;
            v_fp8.x = (o0 & 0xFFFFu) | ((o1 & 0xFFFFu) << 16);
            v_fp8.y = (o2 & 0xFFFFu) | ((o3 & 0xFFFFu) << 16);
            v_fp8.z = (o0 >> 16) | (o1 & 0xFFFF0000u);
            v_fp8.w = (o2 >> 16) | (o3 & 0xFFFF0000u);
            if constexpr (USE_STCS) {
                __stcs(reinterpret_cast<uint4*>(dst), v_fp8);
            } else {
                *reinterpret_cast<uint4*>(dst) = v_fp8;
            }
        };

        quant_store_from(
            [&](int idx) { return *reinterpret_cast<const __nv_bfloat162*>(&acc_R[idx][0]); },
            exp0, sr0, fp8_row_h0 + col_base + 64);
        quant_store_from(
            [&](int idx) { return *reinterpret_cast<const __nv_bfloat162*>(&acc_R[idx][2]); },
            exp1, sr1, fp8_row_h1 + col_base + 64);
        if constexpr (STAGE_L_SMEM) {
            quant_store_from(
                [&](int idx) { return *reinterpret_cast<const __nv_bfloat162*>(&smem.l_stage[idx * 128 + tid]); },
                exp0, sr0, fp8_row_h0 + col_base);
            quant_store_from(
                [&](int idx) { return *reinterpret_cast<const __nv_bfloat162*>(&smem.l_stage[(8 + idx) * 128 + tid]); },
                exp1, sr1, fp8_row_h1 + col_base);
        } else {
            quant_store_from(
                [&](int idx) { return *reinterpret_cast<const __nv_bfloat162*>(&v0_L_reg[idx]); },
                exp0, sr0, fp8_row_h0 + col_base);
            quant_store_from(
                [&](int idx) { return *reinterpret_cast<const __nv_bfloat162*>(&v1_L_reg[idx]); },
                exp1, sr1, fp8_row_h1 + col_base);
        }

        if constexpr (SCALE_UE8M0) {
            if (c == 0) {
                packed0 = exp0;
                packed1 = exp1;
            } else {
                packed0 |= (exp0 << (c * 8));
                packed1 |= (exp1 << (c * 8));
            }
            if (c == NUM_CHUNKS - 1) {
                if constexpr (NUM_CHUNKS == 4) {
                    if (tid_in_grp == 0) {
                        reinterpret_cast<uint32_t*>(scale_ptr)[t_cur + static_cast<int64_t>(h0) * scale_stride_k] = packed0;
                        reinterpret_cast<uint32_t*>(scale_ptr)[t_cur + static_cast<int64_t>(h1) * scale_stride_k] = packed1;
                    }
                } else if constexpr (NUM_CHUNKS == 2) {
                    uint32_t p0 = packed0 << ((group_id & 1) * 16);
                    uint32_t p1 = packed1 << ((group_id & 1) * 16);
                    p0 |= __shfl_xor_sync(0xffffffffu, p0, 4);
                    p1 |= __shfl_xor_sync(0xffffffffu, p1, 4);
                    if (tid_in_grp == 0 && (group_id & 1) == 0) {
                        reinterpret_cast<uint32_t*>(scale_ptr)[t_cur + static_cast<int64_t>(h0 >> 1) * scale_stride_k] = p0;
                        reinterpret_cast<uint32_t*>(scale_ptr)[t_cur + static_cast<int64_t>(h1 >> 1) * scale_stride_k] = p1;
                    }
                } else {
                    uint32_t p0 = packed0 << ((group_id & 3) * 8);
                    uint32_t p1 = packed1 << ((group_id & 3) * 8);
                    p0 |= __shfl_xor_sync(0xffffffffu, p0, 4);
                    p0 |= __shfl_xor_sync(0xffffffffu, p0, 8);
                    p1 |= __shfl_xor_sync(0xffffffffu, p1, 4);
                    p1 |= __shfl_xor_sync(0xffffffffu, p1, 8);
                    if (tid_in_grp == 0 && (group_id & 3) == 0) {
                        reinterpret_cast<uint32_t*>(scale_ptr)[t_cur + static_cast<int64_t>(h0 >> 2) * scale_stride_k] = p0;
                        reinterpret_cast<uint32_t*>(scale_ptr)[t_cur + static_cast<int64_t>(h1 >> 2) * scale_stride_k] = p1;
                    }
                }
            }
        } else {
            if (tid_in_grp == 0) {
                reinterpret_cast<float*>(scale_ptr)[t_cur + static_cast<int64_t>(h0 * NUM_CHUNKS + c) * scale_stride_k] = sr0;
                reinterpret_cast<float*>(scale_ptr)[t_cur + static_cast<int64_t>(h1 * NUM_CHUNKS + c) * scale_stride_k] = sr1;
            }
        }

        if (++c == NUM_CHUNKS) {
            c = 0;
            ++t_cur;
            fp8_row_h0 += fp8_stride_t;
            fp8_row_h1 += fp8_stride_t;
        }
    }

    if (t_base + BLOCK_T > num_tokens) {
        const int64_t t_pad_start = (num_tokens > t_base) ? num_tokens : t_base;
        const int64_t t_pad_end = (tma_t < t_base + BLOCK_T) ? tma_t : (t_base + BLOCK_T);
        for (int64_t t_pad = t_pad_start; t_pad < t_pad_end; ++t_pad) {
            if constexpr (SCALE_UE8M0) {
                if (tid < TOTAL_PACKS) {
                    reinterpret_cast<uint32_t*>(scale_ptr)[t_pad + static_cast<int64_t>(tid) * scale_stride_k] = 0u;
                }
            } else {
                for (int sf = tid; sf < 64 * NUM_CHUNKS; sf += 128) {
                    reinterpret_cast<float*>(scale_ptr)[t_pad + static_cast<int64_t>(sf) * scale_stride_k] = 0.0f;
                }
            }
        }
    }
#else
    __trap();
#endif
}

template <int HEAD_DIM, bool HAS_ROPE, bool USE_POS_TABLE, bool SCALE_UE8M0, bool HAS_GATE>
__global__ void __launch_bounds__(256)
_vha_gate_mix_decode_kernel(
    const __nv_bfloat16* __restrict__ o_ptr,
    const __nv_bfloat16* __restrict__ mix_ptr,
    const float* __restrict__ freqs_ri_ptr,
    const int32_t* __restrict__ pos_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    uint8_t* __restrict__ fp8_ptr,
    void* __restrict__ scale_ptr,
    int64_t num_tokens,
    int64_t q_len_per_freq,
    int64_t rope_max_len,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t g_stride_t,
    int64_t fp8_stride_g,
    int64_t fp8_stride_t,
    int64_t scale_stride_k,
    int64_t nope_dim,
    int64_t heads_per_group,
    float eps,
    float fp8_max) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int NUM_CHUNKS = HEAD_DIM / 128;
    constexpr int BLOCK_H = 16;
    constexpr int PACKS_PER_H = (BLOCK_H * NUM_CHUNKS) / 4;

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int h_base = static_cast<int>(blockIdx.y) * BLOCK_H;

    if (t >= num_tokens) {
        if constexpr (SCALE_UE8M0) {
            if (tid < PACKS_PER_H) {
                const int pack_base = (h_base * NUM_CHUNKS) / 4;
                reinterpret_cast<uint32_t*>(scale_ptr)[t + static_cast<int64_t>(pack_base + tid) * scale_stride_k] = 0u;
            }
        } else {
            if (tid < BLOCK_H * NUM_CHUNKS) {
                const int sf_base = h_base * NUM_CHUNKS;
                reinterpret_cast<float*>(scale_ptr)[t + static_cast<int64_t>(sf_base + tid) * scale_stride_k] = 0.0f;
            }
        }
        return;
    }

    struct alignas(128) DecodeSmem {
        __nv_bfloat16 o_chunks[NUM_CHUNKS][64 * 128];
        float pair_max[NUM_CHUNKS][32];
        uint8_t exp_bytes[16 * NUM_CHUNKS];
        float fscale[SCALE_UE8M0 ? 1 : (16 * NUM_CHUNKS)];
    };
    extern __shared__ uint8_t raw_smem[];
    DecodeSmem& smem = *reinterpret_cast<DecodeSmem*>(raw_smem);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c = warp_id >> 1;
    const int half_id = warp_id & 1;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    constexpr int ACTIVE_THREADS = NUM_CHUNKS * 64;

    const int total_c16 = 64 * NUM_CHUNKS * 16;
    const __nv_bfloat16* o_tok = o_ptr + t * o_stride_t;
    for (int idx = tid; idx < total_c16; idx += ACTIVE_THREADS) {
        const int ch = idx >> 10;
        const int rem = idx & 1023;
        const int h = rem >> 4;
        const int c16 = rem & 15;
        const int phys_c16 = c16 ^ (h & 7);
        cp_async_16(&smem.o_chunks[ch][h * 128 + phys_c16 * 8],
                    o_tok + static_cast<int64_t>(h) * o_stride_h + ch * 128 + c16 * 8);
    }
    asm volatile("cp.async.commit_group;\n");

    uint32_t a[4][4];
    const int h0 = h_base + group_id;
    const int h1 = h0 + 8;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int k0 = ks * 16 + tid_in_grp * 2;
        const int k1 = k0 + 8;
        a[ks][0] = __ldg(reinterpret_cast<const uint32_t*>(&mix_ptr[h0 * 64 + k0]));
        a[ks][1] = __ldg(reinterpret_cast<const uint32_t*>(&mix_ptr[h1 * 64 + k0]));
        a[ks][2] = __ldg(reinterpret_cast<const uint32_t*>(&mix_ptr[h0 * 64 + k1]));
        a[ks][3] = __ldg(reinterpret_cast<const uint32_t*>(&mix_ptr[h1 * 64 + k1]));
    }

    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    const int col_base = c * 128;
    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const int mat_id = lane >> 3;
    const int r = lane & 7;
    const int h_mat_off = (mat_id & 1) * 8 + r;
    const int n_mat_off = half_id * 64 + (mat_id >> 1) * 8;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int h_ld = ks * 16 + h_mat_off;
        #pragma unroll
        for (int n16 = 0; n16 < 4; ++n16) {
            const int col_ld = n_mat_off + n16 * 16;
            const int c16_ld = col_ld >> 3;
            const int phys_c16 = c16_ld ^ (h_ld & 7);
            uint32_t b0, b1, b2, b3;
            ldmatrix_m8n8_x4_trans(b0, b1, b2, b3,
                &smem.o_chunks[c][h_ld * 128 + phys_c16 * 8]);
            mma_m16n8k16_bf16(acc[n16 * 2 + 0], a[ks], b0, b1);
            mma_m16n8k16_bf16(acc[n16 * 2 + 1], a[ks], b2, b3);
        }
    }

    if constexpr (HAS_ROPE) {
        if (col_base + 128 > nope_dim) {
            const int64_t freq_t = compute_freq_t(
                t, pos_ptr, q_len_per_freq, rope_max_len, USE_POS_TABLE);
            const float* freq_row = freqs_ri_ptr + freq_t * freqs_stride_t;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int64_t col_even = col_base + half_id * 64 + nt * 8 + tid_in_grp * 2;
                if (col_even >= nope_dim) {
                    const float2 cs = load_freq_pair(
                        freq_row, (col_even - nope_dim) >> 1, freqs_stride_k);
                    const float e0 = acc[nt][0], o0 = acc[nt][1];
                    const float e1 = acc[nt][2], o1 = acc[nt][3];
                    acc[nt][0] = e0 * cs.x + o0 * cs.y;
                    acc[nt][1] = o0 * cs.x - e0 * cs.y;
                    acc[nt][2] = e1 * cs.x + o1 * cs.y;
                    acc[nt][3] = o1 * cs.x - e1 * cs.y;
                }
            }
        }
    }

    __nv_bfloat162 v0_bf[8];
    __nv_bfloat162 v1_bf[8];

    if constexpr (HAS_GATE) {
        const int g_col_lo = col_base + half_id * 64 + tid_in_grp * 8;
        const int g_col_hi = g_col_lo + 32;
        const uint4 g0_lo = __ldg(reinterpret_cast<const uint4*>(
            gate_ptr + t * g_stride_t + static_cast<int64_t>(h0) * HEAD_DIM + g_col_lo));
        const uint4 g0_hi = __ldg(reinterpret_cast<const uint4*>(
            gate_ptr + t * g_stride_t + static_cast<int64_t>(h0) * HEAD_DIM + g_col_hi));
        const uint4 g1_lo = __ldg(reinterpret_cast<const uint4*>(
            gate_ptr + t * g_stride_t + static_cast<int64_t>(h1) * HEAD_DIM + g_col_lo));
        const uint4 g1_hi = __ldg(reinterpret_cast<const uint4*>(
            gate_ptr + t * g_stride_t + static_cast<int64_t>(h1) * HEAD_DIM + g_col_hi));

        uint32_t gt0_0, gt0_1, gt0_2, gt0_3, gt0_4, gt0_5, gt0_6, gt0_7;
        uint32_t gt1_0, gt1_1, gt1_2, gt1_3, gt1_4, gt1_5, gt1_6, gt1_7;
        transpose_4x4_reg(g0_lo.x, g0_lo.y, g0_lo.z, g0_lo.w, tid_in_grp, gt0_0, gt0_1, gt0_2, gt0_3);
        transpose_4x4_reg(g0_hi.x, g0_hi.y, g0_hi.z, g0_hi.w, tid_in_grp, gt0_4, gt0_5, gt0_6, gt0_7);
        transpose_4x4_reg(g1_lo.x, g1_lo.y, g1_lo.z, g1_lo.w, tid_in_grp, gt1_0, gt1_1, gt1_2, gt1_3);
        transpose_4x4_reg(g1_hi.x, g1_hi.y, g1_hi.z, g1_hi.w, tid_in_grp, gt1_4, gt1_5, gt1_6, gt1_7);

        const uint32_t gt0[8] = {gt0_0, gt0_1, gt0_2, gt0_3, gt0_4, gt0_5, gt0_6, gt0_7};
        const uint32_t gt1[8] = {gt1_0, gt1_1, gt1_2, gt1_3, gt1_4, gt1_5, gt1_6, gt1_7};

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const __nv_bfloat162 r0 = __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
            const __nv_bfloat162 r1 = __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
            v0_bf[nt] = eval_sigmoid_gate_bf16x2(r0, *reinterpret_cast<const __nv_bfloat162*>(&gt0[nt]));
            v1_bf[nt] = eval_sigmoid_gate_bf16x2(r1, *reinterpret_cast<const __nv_bfloat162*>(&gt1[nt]));
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            v0_bf[nt] = __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
            v1_bf[nt] = __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
        }
    }

    __nv_bfloat162 am0 = __habs2(v0_bf[0]);
    __nv_bfloat162 am1 = __habs2(v1_bf[0]);
    #pragma unroll
    for (int nt = 1; nt < 8; ++nt) {
        am0 = __hmax2(am0, __habs2(v0_bf[nt]));
        am1 = __hmax2(am1, __habs2(v1_bf[nt]));
    }
    const float2 am0f = __bfloat1622float2(am0);
    const float2 am1f = __bfloat1622float2(am1);
    float m0 = fmaxf(am0f.x, am0f.y);
    float m1 = fmaxf(am1f.x, am1f.y);

    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

    if (tid_in_grp == 0) {
        smem.pair_max[c][half_id * 16 + group_id] = m0;
        smem.pair_max[c][half_id * 16 + group_id + 8] = m1;
    }
    bar_sync_2warps(c + 1);

    const float absmax0 = fmaxf(smem.pair_max[c][group_id], smem.pair_max[c][16 + group_id]);
    const float absmax1 = fmaxf(smem.pair_max[c][group_id + 8], smem.pair_max[c][16 + group_id + 8]);

    float sr0 = 0.0f, sr1 = 0.0f;
    const uint32_t exp0 = ue8m0_exp_from_absmax(absmax0, eps, fp8_max, sr0);
    const uint32_t exp1 = ue8m0_exp_from_absmax(absmax1, eps, fp8_max, sr1);

    uint16_t q0[8];
    uint16_t q1[8];
    if constexpr (SCALE_UE8M0) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float2 f0 = __bfloat1622float2(v0_bf[nt]);
            const float2 f1 = __bfloat1622float2(v1_bf[nt]);
            q0[nt] = cvt_f32x2_to_fp8x2_ue8m0(f0.x, f0.y, exp0, fp8_max);
            q1[nt] = cvt_f32x2_to_fp8x2_ue8m0(f1.x, f1.y, exp1, fp8_max);
        }
        if (half_id == 0 && tid_in_grp == 0) {
            smem.exp_bytes[group_id * NUM_CHUNKS + c] = static_cast<uint8_t>(exp0);
            smem.exp_bytes[(group_id + 8) * NUM_CHUNKS + c] = static_cast<uint8_t>(exp1);
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float2 f0 = __bfloat1622float2(v0_bf[nt]);
            const float2 f1 = __bfloat1622float2(v1_bf[nt]);
            q0[nt] = cvt_f32x2_to_fp8x2_div(f0.x, f0.y, sr0, fp8_max);
            q1[nt] = cvt_f32x2_to_fp8x2_div(f1.x, f1.y, sr1, fp8_max);
        }
        if (half_id == 0 && tid_in_grp == 0) {
            smem.fscale[group_id * NUM_CHUNKS + c] = sr0;
            smem.fscale[(group_id + 8) * NUM_CHUNKS + c] = sr1;
        }
    }

    const int64_t g0_idx = h0 / heads_per_group;
    const int64_t h0_in_g = h0 % heads_per_group;
    const int64_t g1_idx = h1 / heads_per_group;
    const int64_t h1_in_g = h1 % heads_per_group;
    const int64_t col_store = col_base + half_id * 64 + tid_in_grp * 16;

    uint32_t o0, o1, o2, o3;
    transpose_4x4_reg(
        static_cast<uint32_t>(q0[0]) | (static_cast<uint32_t>(q0[1]) << 16),
        static_cast<uint32_t>(q0[2]) | (static_cast<uint32_t>(q0[3]) << 16),
        static_cast<uint32_t>(q0[4]) | (static_cast<uint32_t>(q0[5]) << 16),
        static_cast<uint32_t>(q0[6]) | (static_cast<uint32_t>(q0[7]) << 16),
        tid_in_grp, o0, o1, o2, o3);
    uint4 v_fp8_0;
    v_fp8_0.x = (o0 & 0xFFFFu) | ((o1 & 0xFFFFu) << 16);
    v_fp8_0.y = (o2 & 0xFFFFu) | ((o3 & 0xFFFFu) << 16);
    v_fp8_0.z = (o0 >> 16) | (o1 & 0xFFFF0000u);
    v_fp8_0.w = (o2 >> 16) | (o3 & 0xFFFF0000u);
    *reinterpret_cast<uint4*>(
        fp8_ptr + g0_idx * fp8_stride_g + t * fp8_stride_t + h0_in_g * HEAD_DIM + col_store) = v_fp8_0;

    transpose_4x4_reg(
        static_cast<uint32_t>(q1[0]) | (static_cast<uint32_t>(q1[1]) << 16),
        static_cast<uint32_t>(q1[2]) | (static_cast<uint32_t>(q1[3]) << 16),
        static_cast<uint32_t>(q1[4]) | (static_cast<uint32_t>(q1[5]) << 16),
        static_cast<uint32_t>(q1[6]) | (static_cast<uint32_t>(q1[7]) << 16),
        tid_in_grp, o0, o1, o2, o3);
    uint4 v_fp8_1;
    v_fp8_1.x = (o0 & 0xFFFFu) | ((o1 & 0xFFFFu) << 16);
    v_fp8_1.y = (o2 & 0xFFFFu) | ((o3 & 0xFFFFu) << 16);
    v_fp8_1.z = (o0 >> 16) | (o1 & 0xFFFF0000u);
    v_fp8_1.w = (o2 >> 16) | (o3 & 0xFFFF0000u);
    *reinterpret_cast<uint4*>(
        fp8_ptr + g1_idx * fp8_stride_g + t * fp8_stride_t + h1_in_g * HEAD_DIM + col_store) = v_fp8_1;

    __syncthreads();

    if constexpr (SCALE_UE8M0) {
        if (tid < PACKS_PER_H) {
            const int pack_base = (h_base * NUM_CHUNKS) / 4;
            const int r = tid * 4;
            const uint32_t packed = static_cast<uint32_t>(smem.exp_bytes[r + 0]) |
                                    (static_cast<uint32_t>(smem.exp_bytes[r + 1]) << 8) |
                                    (static_cast<uint32_t>(smem.exp_bytes[r + 2]) << 16) |
                                    (static_cast<uint32_t>(smem.exp_bytes[r + 3]) << 24);
            reinterpret_cast<uint32_t*>(scale_ptr)[t + static_cast<int64_t>(pack_base + tid) * scale_stride_k] = packed;
        }
    } else {
        if (tid < BLOCK_H * NUM_CHUNKS) {
            const int sf_base = h_base * NUM_CHUNKS;
            reinterpret_cast<float*>(scale_ptr)[t + static_cast<int64_t>(sf_base + tid) * scale_stride_k] =
                smem.fscale[tid];
        }
    }
#else
    __trap();
#endif
}

// ============================================================================
// 3. BF16 VHA InvRoPE Kernel (matches MMA m16n8k16 bit-exactness with fused ops)
// ============================================================================

template <int HEAD_DIM, bool HAS_ROPE, bool IS_IDENTITY>
__global__ void __launch_bounds__(256)
_vha_inv_rope_bf16_kernel(
    const __nv_bfloat16* __restrict__ o_ptr,
    const __nv_bfloat16* __restrict__ mix_ptr,
    const float* __restrict__ freqs_ri_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t num_tokens,
    int64_t q_len_per_freq,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t out_stride_t,
    int64_t out_stride_h,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t nope_dim) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int NUM_CHUNKS = HEAD_DIM / 128;
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    if constexpr (IS_IDENTITY) {
        const int warp_id = tid >> 5;
        const int lane16 = tid & 15;
        const int sw_in_warp = (tid & 31) >> 4;
        const int h = static_cast<int>(blockIdx.y) * 8 + warp_id;
        const int64_t freq_t = HAS_ROPE ? (t / q_len_per_freq) : 0;
        const float* freq_row = HAS_ROPE ? (freqs_ri_ptr + freq_t * freqs_stride_t) : nullptr;
        const __nv_bfloat16* o_row = o_ptr + t * o_stride_t + static_cast<int64_t>(h) * o_stride_h;
        __nv_bfloat16* out_row = out_ptr + t * out_stride_t + static_cast<int64_t>(h) * out_stride_h;

        constexpr int C_STEP = (NUM_CHUNKS == 1) ? 1 : 2;
        for (int c_base = 0; c_base < NUM_CHUNKS; c_base += C_STEP) {
            const int c = c_base + ((NUM_CHUNKS == 1) ? 0 : sw_in_warp);
            const int col = c * 128 + lane16 * 8;
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(o_row + col));
            if constexpr (HAS_ROPE) {
                if (c * 128 + 128 > nope_dim && col + 6 >= nope_dim) {
                    __nv_bfloat162* v_bf = reinterpret_cast<__nv_bfloat162*>(&raw);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int64_t col_j = col + j * 2;
                        if (col_j >= nope_dim) {
                            const float2 cs = load_freq_pair(
                                freq_row, (col_j - nope_dim) >> 1, freqs_stride_k);
                            const float2 p = __bfloat1622float2(v_bf[j]);
                            v_bf[j] = __float22bfloat162_rn(
                                make_float2(p.x * cs.x + p.y * cs.y, p.y * cs.x - p.x * cs.y));
                        }
                    }
                }
            }
            *reinterpret_cast<uint4*>(out_row + col) = raw;
        }
        return;
    } else {
        constexpr int SMEM_CHUNKS = (NUM_CHUNKS > 2) ? 2 : NUM_CHUNKS;
        __shared__ __nv_bfloat16 o_chunks[SMEM_CHUNKS][64 * 128];
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int c_local = warp_id >> 1;
        const int half_id = warp_id & 1;
        const int group_id = lane >> 2;
        const int tid_in_grp = lane & 3;
        const int h_base = static_cast<int>(blockIdx.y) * 16;
        constexpr int ACTIVE_THREADS = SMEM_CHUNKS * 64;
        const int total_c16 = 64 * SMEM_CHUNKS * 16;
        const __nv_bfloat16* o_tok = o_ptr + t * o_stride_t;

        uint32_t a[4][4];
        const int h0 = h_base + group_id;
        const int h1 = h0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + tid_in_grp * 2;
            const int k1 = k0 + 8;
            a[ks][0] = __ldg(reinterpret_cast<const uint32_t*>(&mix_ptr[h0 * 64 + k0]));
            a[ks][1] = __ldg(reinterpret_cast<const uint32_t*>(&mix_ptr[h1 * 64 + k0]));
            a[ks][2] = __ldg(reinterpret_cast<const uint32_t*>(&mix_ptr[h0 * 64 + k1]));
            a[ks][3] = __ldg(reinterpret_cast<const uint32_t*>(&mix_ptr[h1 * 64 + k1]));
        }

        const int mat_id = lane >> 3;
        const int r = lane & 7;
        const int h_mat_off = (mat_id & 1) * 8 + r;
        const int n_mat_off = half_id * 64 + (mat_id >> 1) * 8;

        for (int c_base = 0; c_base < NUM_CHUNKS; c_base += SMEM_CHUNKS) {
            if (c_base > 0) {
                __syncthreads();
            }
            for (int idx = tid; idx < total_c16; idx += ACTIVE_THREADS) {
                const int ch_local = idx >> 10;
                const int ch = c_base + ch_local;
                const int rem = idx & 1023;
                const int h = rem >> 4;
                const int c16 = rem & 15;
                const int phys_c16 = c16 ^ (h & 7);
                cp_async_16(&o_chunks[ch_local][h * 128 + phys_c16 * 8],
                            o_tok + static_cast<int64_t>(h) * o_stride_h + ch * 128 + c16 * 8);
            }
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            const int c = c_base + c_local;
            const int col_base = c * 128;
            float acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[nt][0] = 0.0f;
                acc[nt][1] = 0.0f;
                acc[nt][2] = 0.0f;
                acc[nt][3] = 0.0f;
            }

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int h_ld = ks * 16 + h_mat_off;
                #pragma unroll
                for (int n16 = 0; n16 < 4; ++n16) {
                    const int col_ld = n_mat_off + n16 * 16;
                    const int c16_ld = col_ld >> 3;
                    const int phys_c16 = c16_ld ^ (h_ld & 7);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_m8n8_x4_trans(b0, b1, b2, b3,
                        &o_chunks[c_local][h_ld * 128 + phys_c16 * 8]);
                    mma_m16n8k16_bf16(acc[n16 * 2 + 0], a[ks], b0, b1);
                    mma_m16n8k16_bf16(acc[n16 * 2 + 1], a[ks], b2, b3);
                }
            }

            if constexpr (HAS_ROPE) {
                if (col_base + 128 > nope_dim) {
                    const int64_t freq_t = t / q_len_per_freq;
                    const float* freq_row = freqs_ri_ptr + freq_t * freqs_stride_t;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int64_t col_even = col_base + half_id * 64 + nt * 8 + tid_in_grp * 2;
                        if (col_even >= nope_dim) {
                            const float2 cs = load_freq_pair(
                                freq_row, (col_even - nope_dim) >> 1, freqs_stride_k);
                            const float e0 = acc[nt][0], o0 = acc[nt][1];
                            const float e1 = acc[nt][2], o1 = acc[nt][3];
                            acc[nt][0] = e0 * cs.x + o0 * cs.y;
                            acc[nt][1] = o0 * cs.x - e0 * cs.y;
                            acc[nt][2] = e1 * cs.x + o1 * cs.y;
                            acc[nt][3] = o1 * cs.x - e1 * cs.y;
                        }
                    }
                }
            }

            uint32_t b0_u[8], b1_u[8];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const __nv_bfloat162 r0 = __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
                const __nv_bfloat162 r1 = __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
                b0_u[nt] = *reinterpret_cast<const uint32_t*>(&r0);
                b1_u[nt] = *reinterpret_cast<const uint32_t*>(&r1);
            }

            const int64_t out_base_0 = t * out_stride_t + static_cast<int64_t>(h0) * out_stride_h + col_base + half_id * 64 + tid_in_grp * 8;
            const int64_t out_base_1 = t * out_stride_t + static_cast<int64_t>(h1) * out_stride_h + col_base + half_id * 64 + tid_in_grp * 8;

            uint32_t w0, w1, w2, w3;
            transpose_4x4_reg(b0_u[0], b0_u[1], b0_u[2], b0_u[3], tid_in_grp, w0, w1, w2, w3);
            *reinterpret_cast<uint4*>(out_ptr + out_base_0) = make_uint4(w0, w1, w2, w3);
            transpose_4x4_reg(b0_u[4], b0_u[5], b0_u[6], b0_u[7], tid_in_grp, w0, w1, w2, w3);
            *reinterpret_cast<uint4*>(out_ptr + out_base_0 + 32) = make_uint4(w0, w1, w2, w3);

            transpose_4x4_reg(b1_u[0], b1_u[1], b1_u[2], b1_u[3], tid_in_grp, w0, w1, w2, w3);
            *reinterpret_cast<uint4*>(out_ptr + out_base_1) = make_uint4(w0, w1, w2, w3);
            transpose_4x4_reg(b1_u[4], b1_u[5], b1_u[6], b1_u[7], tid_in_grp, w0, w1, w2, w3);
            *reinterpret_cast<uint4*>(out_ptr + out_base_1 + 32) = make_uint4(w0, w1, w2, w3);
        }
    }
#else
    __trap();
#endif
}

// ============================================================================
// 4. Sigmoid Gate * Z + 1x128 FP8 Quant (Target 2 Item 1) & BF16 Sigmoid Gate
// ============================================================================

template <bool SCALE_UE8M0, bool Z_IS_GMR, int ROWS_PER_CTA, int NUM_WARPS>
__global__ void __launch_bounds__(NUM_WARPS * 32)
_sigmoid_gate_mul_fp8_quant_kernel(
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    uint8_t* __restrict__ fp8_ptr,
    void* __restrict__ scale_ptr,
    int64_t num_rows,
    int64_t tma_m,
    int64_t z_stride_g,
    int64_t z_stride_m,
    int64_t g_stride_m,
    int64_t fp8_stride_m,
    int64_t scale_stride_k,
    int64_t k_dim,
    int64_t r_dim,
    int64_t num_groups,
    float eps,
    float fp8_max) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub_g = lane >> 3;
    const int tid8 = lane & 7;
    const int64_t m_base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA;
    const int64_t pack_id = static_cast<int64_t>(blockIdx.y);
    const int64_t col_pack = pack_id * 512;

    __shared__ uint32_t scale_u32[ROWS_PER_CTA];
    __shared__ float scale_f32[SCALE_UE8M0 ? 1 : ROWS_PER_CTA][SCALE_UE8M0 ? 1 : 4];

    const int64_t col_base = col_pack + static_cast<int64_t>(sub_g) * 128 + static_cast<int64_t>(tid8) * 16;
    const bool col_valid = col_base < k_dim;
    const int64_t grp_id = pack_id * 4 + sub_g;
    const bool grp_valid = grp_id < num_groups;

    int64_t z_g0 = 0, z_r0 = 0;
    if constexpr (Z_IS_GMR) {
        if (col_valid) {
            z_g0 = col_base / r_dim;
            z_r0 = col_base % r_dim;
        }
    }

    for (int r_off = warp_id; r_off < ROWS_PER_CTA; r_off += NUM_WARPS) {
        const int64_t m = m_base + r_off;
        if (m >= num_rows) {
            break;
        }

        uint8_t exp_val = 0;
        float fscale_val = 0.0f;

        if (col_valid) {
            uint4 z0_raw, z1_raw;
            if constexpr (Z_IS_GMR) {
                const __nv_bfloat16* zp = z_ptr + z_g0 * z_stride_g + m * z_stride_m + z_r0;
                z0_raw = __ldg(reinterpret_cast<const uint4*>(zp));
                z1_raw = __ldg(reinterpret_cast<const uint4*>(zp + 8));
            } else {
                const __nv_bfloat16* zp = z_ptr + m * z_stride_m + col_base;
                z0_raw = __ldg(reinterpret_cast<const uint4*>(zp));
                z1_raw = __ldg(reinterpret_cast<const uint4*>(zp + 8));
            }
            const __nv_bfloat16* gp = gate_ptr + m * g_stride_m + col_base;
            const uint4 g0_raw = __ldg(reinterpret_cast<const uint4*>(gp));
            const uint4 g1_raw = __ldg(reinterpret_cast<const uint4*>(gp + 8));

            const __nv_bfloat162* z0_bf2 = reinterpret_cast<const __nv_bfloat162*>(&z0_raw);
            const __nv_bfloat162* z1_bf2 = reinterpret_cast<const __nv_bfloat162*>(&z1_raw);
            const __nv_bfloat162* g0_bf2 = reinterpret_cast<const __nv_bfloat162*>(&g0_raw);
            const __nv_bfloat162* g1_bf2 = reinterpret_cast<const __nv_bfloat162*>(&g1_raw);

            __nv_bfloat162 y[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                y[i] = eval_sigmoid_gate_bf16x2(z0_bf2[i], g0_bf2[i]);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                y[4 + i] = eval_sigmoid_gate_bf16x2(z1_bf2[i], g1_bf2[i]);
            }

            __nv_bfloat162 amax_bf = __hmax2(
                __hmax2(__hmax2(__habs2(y[0]), __habs2(y[1])),
                        __hmax2(__habs2(y[2]), __habs2(y[3]))),
                __hmax2(__hmax2(__habs2(y[4]), __habs2(y[5])),
                        __hmax2(__habs2(y[6]), __habs2(y[7]))));
            const float2 amf = __bfloat1622float2(amax_bf);
            float local_max = fmaxf(amf.x, amf.y);

            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 4));

            float sr = 0.0f;
            const uint32_t exp = ue8m0_exp_from_absmax(local_max, eps, fp8_max, sr);

            uint4 q_out;
            uint16_t* q_u16 = reinterpret_cast<uint16_t*>(&q_out);
            if constexpr (SCALE_UE8M0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 yf = __bfloat1622float2(y[i]);
                    q_u16[i] = cvt_f32x2_to_fp8x2_ue8m0(yf.x, yf.y, exp, fp8_max);
                }
                exp_val = grp_valid ? static_cast<uint8_t>(exp) : 0;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 yf = __bfloat1622float2(y[i]);
                    q_u16[i] = cvt_f32x2_to_fp8x2_div(yf.x, yf.y, sr, fp8_max);
                }
                fscale_val = sr;
            }
            *reinterpret_cast<uint4*>(fp8_ptr + m * fp8_stride_m + col_base) = q_out;
        }

        if constexpr (SCALE_UE8M0) {
            uint32_t p = static_cast<uint32_t>(exp_val) << (sub_g * 8);
            p |= __shfl_xor_sync(0xffffffffu, p, 8);
            p |= __shfl_xor_sync(0xffffffffu, p, 16);
            if (lane == 0) {
                scale_u32[r_off] = p;
            }
        } else {
            if (tid8 == 0 && grp_valid) {
                scale_f32[r_off][sub_g] = fscale_val;
            }
        }
    }

    __syncthreads();

    if (warp_id == 0 && lane < ROWS_PER_CTA) {
        const int64_t m_out = m_base + lane;
        if (m_out < tma_m) {
            const bool valid = m_out < num_rows;
            if constexpr (SCALE_UE8M0) {
                reinterpret_cast<uint32_t*>(scale_ptr)[m_out + pack_id * scale_stride_k] =
                    valid ? scale_u32[lane] : 0u;
            } else {
                float* s_f32 = reinterpret_cast<float*>(scale_ptr);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int64_t gid = pack_id * 4 + g;
                    if (gid < num_groups) {
                        s_f32[m_out + gid * scale_stride_k] = valid ? scale_f32[lane][g] : 0.0f;
                    }
                }
            }
        }
    }
#else
    __trap();
#endif
}

template <int ROWS_PER_CTA>
__global__ void __launch_bounds__(256)
_sigmoid_gate_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t num_rows,
    int64_t z_stride_m,
    int64_t g_stride_m,
    int64_t out_stride_m,
    int64_t k_dim) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t m_base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA;
    const int64_t col = static_cast<int64_t>(blockIdx.y) * 256 + static_cast<int64_t>(lane) * 8;
    if (col >= k_dim) {
        return;
    }
    for (int r_off = warp_id; r_off < ROWS_PER_CTA; r_off += 8) {
        const int64_t m = m_base + r_off;
        if (m >= num_rows) {
            break;
        }
        const uint4 zr = __ldg(reinterpret_cast<const uint4*>(z_ptr + m * z_stride_m + col));
        const uint4 gr = __ldg(reinterpret_cast<const uint4*>(gate_ptr + m * g_stride_m + col));
        const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&zr);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gr);
        uint4 out_r;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_r);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ob[i] = eval_sigmoid_gate_bf16x2(zb[i], gb[i]);
        }
        *reinterpret_cast<uint4*>(out_ptr + m * out_stride_m + col) = out_r;
    }
#else
    __trap();
#endif
}

// ============================================================================
// 5. H-Layer Q RMSNorm + Tail-64 Forward RoPE Kernel (Target 2 Item 2)
// ============================================================================

__device__ __forceinline__ void hq_norm_rope_one_head(
    const __nv_bfloat16* __restrict__ in_row,
    __nv_bfloat16* __restrict__ out_row,
    const float2* __restrict__ freq_smem,
    int lane,
    float norm_eps) {
    const int col0 = lane * 8;
    const int col1 = col0 + 256;
    const uint4 raw0 = __ldg(reinterpret_cast<const uint4*>(in_row + col0));
    const uint4 raw1 = __ldg(reinterpret_cast<const uint4*>(in_row + col1));
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);

    float2 f[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[i] = __bfloat1622float2(b0[i]);
        ss = fmaf(f[i].x, f[i].x, ss);
        ss = fmaf(f[i].y, f[i].y, ss);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[4 + i] = __bfloat1622float2(b1[i]);
        ss = fmaf(f[4 + i].x, f[4 + i].x, ss);
        ss = fmaf(f[4 + i].y, f[4 + i].y, ss);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float rstd = rsqrtf(ss * (1.0f / 512.0f) + norm_eps);

    uint4 out0, out1;
    __nv_bfloat162* n0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* n1 = reinterpret_cast<__nv_bfloat162*>(&out1);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        n0[i] = __float22bfloat162_rn(make_float2(f[i].x * rstd, f[i].y * rstd));
        n1[i] = __float22bfloat162_rn(make_float2(f[4 + i].x * rstd, f[4 + i].y * rstd));
    }

    if (lane >= 24) {
        const int pair_base = (lane - 24) * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 p1 = __bfloat1622float2(n1[i]);
            const float2 cs1 = freq_smem[pair_base + i];
            n1[i] = __float22bfloat162_rn(
                make_float2(p1.x * cs1.x - p1.y * cs1.y, p1.y * cs1.x + p1.x * cs1.y));
        }
    }

    *reinterpret_cast<uint4*>(out_row + col0) = out0;
    *reinterpret_cast<uint4*>(out_row + col1) = out1;
}

template <int HEADS_PER_CTA, int NUM_WARPS, int UNROLL_H>
__global__ void __launch_bounds__(NUM_WARPS * 32)
_ernie55_h_q_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ q_raw_ptr,
    const int32_t* __restrict__ pos_ptr,
    const float* __restrict__ freqs_ri_ptr,
    __nv_bfloat16* __restrict__ q_rot_ptr,
    int64_t num_tokens,
    int64_t q_raw_stride_t,
    int64_t q_rot_stride_t,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t rope_max_len,
    float norm_eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int h_base = static_cast<int>(blockIdx.y) * HEADS_PER_CTA;

    __shared__ float2 freq_smem[32];
    if (tid < 32) {
        int64_t p = static_cast<int64_t>(__ldg(pos_ptr + t));
        if (p < 0) p = 0;
        if (p >= rope_max_len) p = rope_max_len - 1;
        freq_smem[tid] = load_freq_pair(freqs_ri_ptr + p * freqs_stride_t, tid, freqs_stride_k);
    }
    __syncthreads();

    const __nv_bfloat16* q_tok_in = q_raw_ptr + t * q_raw_stride_t;
    __nv_bfloat16* q_tok_out = q_rot_ptr + t * q_rot_stride_t;

    if constexpr (UNROLL_H == 2) {
        #pragma unroll 2
        for (int h_off = warp_id; h_off < HEADS_PER_CTA; h_off += NUM_WARPS) {
            const int64_t h = h_base + h_off;
            hq_norm_rope_one_head(q_tok_in + h * 512, q_tok_out + h * 512, freq_smem, lane, norm_eps);
        }
    } else {
        #pragma unroll 1
        for (int h_off = warp_id; h_off < HEADS_PER_CTA; h_off += NUM_WARPS) {
            const int64_t h = h_base + h_off;
            hq_norm_rope_one_head(q_tok_in + h * 512, q_tok_out + h * 512, freq_smem, lane, norm_eps);
        }
    }
#else
    __trap();
#endif
}

// ============================================================================
// 6. H-Layer Fused Compressed Pool Attention + RMSNorm + Tail-64 RoPE
// ============================================================================

template <int NUM_WARPS>
__device__ __forceinline__ float cp_block_reduce_sum(float val, float* smem) {
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    if ((tid & 31) == 0) {
        smem[wid] = val;
    }
    __syncthreads();
    float total = 0.0f;
    if (tid < 32) {
        total = (tid < NUM_WARPS) ? smem[tid] : 0.0f;
        if constexpr (NUM_WARPS > 16) total += __shfl_xor_sync(0xffffffffu, total, 16);
        if constexpr (NUM_WARPS > 8) total += __shfl_xor_sync(0xffffffffu, total, 8);
        if constexpr (NUM_WARPS > 4) total += __shfl_xor_sync(0xffffffffu, total, 4);
        if constexpr (NUM_WARPS > 2) total += __shfl_xor_sync(0xffffffffu, total, 2);
        if constexpr (NUM_WARPS > 1) total += __shfl_xor_sync(0xffffffffu, total, 1);
        if (tid == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void cp_apply_rmsnorm_rope_store(
    float pooled_e,
    float pooled_o,
    int d_pair,
    const __nv_bfloat16* __restrict__ comp_norm_w_ptr,
    const float* __restrict__ freqs_ri_ptr,
    int64_t blk_start,
    int64_t rope_max_len,
    float norm_eps,
    __nv_bfloat16* __restrict__ hca_dst,
    float* reduce_smem) {
    const float pe_bf = __bfloat162float(__float2bfloat16_rn(pooled_e));
    const float po_bf = __bfloat162float(__float2bfloat16_rn(pooled_o));
    const float sum_sq = cp_block_reduce_sum<8>(pe_bf * pe_bf + po_bf * po_bf, reduce_smem);
    const float rstd = rsqrtf(sum_sq * (1.0f / 512.0f) + norm_eps);

    const __nv_bfloat162 w2 = __ldg(reinterpret_cast<const __nv_bfloat162*>(comp_norm_w_ptr + 2 * d_pair));
    const float2 wf = __bfloat1622float2(w2);
    const float ne_bf = __bfloat162float(__float2bfloat16_rn(pe_bf * rstd * wf.x));
    const float no_bf = __bfloat162float(__float2bfloat16_rn(po_bf * rstd * wf.y));

    __nv_bfloat162 out2;
    if (d_pair >= 224) {
        int64_t safe_start = blk_start;
        if (safe_start < 0) safe_start = 0;
        if (safe_start >= rope_max_len) safe_start = rope_max_len - 1;
        const int rp = d_pair - 224;
        const float2 cs = __ldg(reinterpret_cast<const float2*>(freqs_ri_ptr + safe_start * 64 + rp * 2));
        const float re = ne_bf * cs.x - no_bf * cs.y;
        const float ro = no_bf * cs.x + ne_bf * cs.y;
        out2 = __float22bfloat162_rn(make_float2(re, ro));
    } else {
        out2 = __float22bfloat162_rn(make_float2(ne_bf, no_bf));
    }
    *reinterpret_cast<__nv_bfloat162*>(hca_dst + 2 * d_pair) = out2;
}

template <int CHUNK_K>
__global__ void __launch_bounds__(256)
_ernie55_h_comp_pool_256_ck_kernel(
    const int32_t* __restrict__ req_start_q_ptr,
    const int32_t* __restrict__ req_prefix_ptr,
    const int32_t* __restrict__ req_seq_end_ptr,
    const float* __restrict__ state_new_ptr,
    const __nv_bfloat16* __restrict__ comp_norm_w_ptr,
    const float* __restrict__ freqs_ri_ptr,
    const float* __restrict__ state_pool_f32_ptr,
    const int32_t* __restrict__ state_bt_ptr,
    __nv_bfloat16* __restrict__ hca_pool_bf16_ptr,
    const int32_t* __restrict__ hca_bt_ptr,
    int64_t batch_size,
    int64_t max_new_blocks,
    int64_t state_new_stride_t,
    int64_t rope_max_len,
    int64_t state_bt_stride_b,
    int64_t state_mb,
    int64_t state_tpb,
    int64_t state_eb,
    int64_t state_blk_stride_f32,
    int64_t hca_bt_stride_b,
    int64_t hca_mb,
    int64_t hca_tpb,
    int64_t hca_eb,
    int64_t hca_blk_stride_bf16,
    float norm_eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int64_t jb = static_cast<int64_t>(blockIdx.x);
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    if (b >= batch_size || jb >= max_new_blocks) return;

    const int64_t seq_end = static_cast<int64_t>(__ldg(req_seq_end_ptr + b));
    if (seq_end <= 0) return;
    const int64_t p_start = static_cast<int64_t>(__ldg(req_prefix_ptr + b));
    const int64_t j = (p_start / 128) + jb;
    if (j >= (seq_end / 128)) return;

    const int64_t blk_start = j * 128;
    const int64_t hca_col = blk_start / hca_tpb;
    if (hca_col < 0 || hca_col >= hca_mb) return;
    const int64_t hca_blk = static_cast<int64_t>(__ldg(hca_bt_ptr + b * hca_bt_stride_b + hca_col));
    if (hca_blk <= 0) return;

    const int64_t start_q = static_cast<int64_t>(__ldg(req_start_q_ptr + b));
    const bool has_prev = (blk_start < p_start);
    int64_t st_blk = 0;
    if (has_prev && state_mb > 0) {
        const int64_t st_col = (blk_start / state_tpb) % state_mb;
        st_blk = static_cast<int64_t>(__ldg(state_bt_ptr + b * state_bt_stride_b + st_col));
    }
    const bool use_prev = (has_prev && st_blk > 0);
    const float* prev_blk_base = use_prev ? (state_pool_f32_ptr + st_blk * state_blk_stride_f32) : nullptr;

    const int d_pair = static_cast<int>(threadIdx.x);
    const int col = 2 * d_pair;

    float m_e = -INFINITY, m_o = -INFINITY;
    float l_e = 0.0f, l_o = 0.0f;
    float acc_e = 0.0f, acc_o = 0.0f;

    for (int k_base = 0; k_base < 128; k_base += CHUNK_K) {
        float2 vals_c[CHUNK_K];
        float2 scrs_c[CHUNK_K];
        float m_blk_e = -INFINITY, m_blk_o = -INFINITY;
        #pragma unroll
        for (int k = 0; k < CHUNK_K; ++k) {
            const int64_t pos_k = blk_start + k_base + k;
            float2 v = make_float2(0.0f, 0.0f);
            float2 s = make_float2(0.0f, 0.0f);
            if (pos_k >= p_start) {
                const int64_t new_row = start_q + (pos_k - p_start);
                const float* rp = state_new_ptr + new_row * state_new_stride_t + col;
                v = __ldcs(reinterpret_cast<const float2*>(rp));
                s = __ldcs(reinterpret_cast<const float2*>(rp + 512));
            } else if (use_prev) {
                const int64_t ent_k = pos_k % state_eb;
                const float* pp = prev_blk_base + ent_k * 1024 + col;
                v = __ldcs(reinterpret_cast<const float2*>(pp));
                s = __ldcs(reinterpret_cast<const float2*>(pp + 512));
            }
            vals_c[k] = v;
            scrs_c[k] = s;
            m_blk_e = fmaxf(m_blk_e, s.x);
            m_blk_o = fmaxf(m_blk_o, s.y);
        }
        const float m_new_e = fmaxf(m_e, m_blk_e);
        const float m_new_o = fmaxf(m_o, m_blk_o);
        const float alpha_e = fast_exp_f32(m_e - m_new_e);
        const float alpha_o = fast_exp_f32(m_o - m_new_o);
        float sum_p_e = 0.0f, sum_p_o = 0.0f;
        float sum_vp_e = 0.0f, sum_vp_o = 0.0f;
        #pragma unroll
        for (int k = 0; k < CHUNK_K; ++k) {
            const float pe = fast_exp_f32(scrs_c[k].x - m_new_e);
            const float po = fast_exp_f32(scrs_c[k].y - m_new_o);
            sum_p_e += pe;
            sum_p_o += po;
            sum_vp_e = fmaf(vals_c[k].x, pe, sum_vp_e);
            sum_vp_o = fmaf(vals_c[k].y, po, sum_vp_o);
        }
        l_e = l_e * alpha_e + sum_p_e;
        l_o = l_o * alpha_o + sum_p_o;
        acc_e = acc_e * alpha_e + sum_vp_e;
        acc_o = acc_o * alpha_o + sum_vp_o;
        m_e = m_new_e;
        m_o = m_new_o;
    }

    __shared__ float reduce_smem[8];
    const int64_t hca_ratio = hca_tpb / hca_eb;
    const int64_t hca_ent = (blk_start % hca_tpb) / hca_ratio;
    __nv_bfloat16* hca_dst = hca_pool_bf16_ptr + hca_blk * hca_blk_stride_bf16 + hca_ent * 512;

    cp_apply_rmsnorm_rope_store(
        acc_e / l_e, acc_o / l_o, d_pair,
        comp_norm_w_ptr, freqs_ri_ptr, blk_start, rope_max_len, norm_eps,
        hca_dst, reduce_smem);
#else
    __trap();
#endif
}

template <int NUM_SPLITS>
__global__ void __launch_bounds__(512)
_ernie55_h_comp_pool_2stage_s1_kernel(
    const int32_t* __restrict__ req_start_q_ptr,
    const int32_t* __restrict__ req_prefix_ptr,
    const int32_t* __restrict__ req_seq_end_ptr,
    const float* __restrict__ state_new_ptr,
    const float* __restrict__ state_pool_f32_ptr,
    const int32_t* __restrict__ state_bt_ptr,
    const int32_t* __restrict__ hca_bt_ptr,
    float* __restrict__ partial_ptr,
    int64_t batch_size,
    int64_t max_new_blocks,
    int64_t state_new_stride_t,
    int64_t state_bt_stride_b,
    int64_t state_mb,
    int64_t state_tpb,
    int64_t state_eb,
    int64_t state_blk_stride_f32,
    int64_t hca_bt_stride_b,
    int64_t hca_mb,
    int64_t hca_tpb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int TOKENS_PER_SPLIT = 128 / NUM_SPLITS;
    const int sp = static_cast<int>(blockIdx.x);
    const int64_t jb = static_cast<int64_t>(blockIdx.y);
    const int64_t b = static_cast<int64_t>(blockIdx.z);
    if (b >= batch_size || jb >= max_new_blocks) return;

    const int64_t seq_end = static_cast<int64_t>(__ldg(req_seq_end_ptr + b));
    if (seq_end <= 0) return;
    const int64_t p_start = static_cast<int64_t>(__ldg(req_prefix_ptr + b));
    const int64_t j = (p_start / 128) + jb;
    if (j >= (seq_end / 128)) return;

    const int64_t blk_start = j * 128;
    const int64_t hca_col = blk_start / hca_tpb;
    if (hca_col < 0 || hca_col >= hca_mb) return;
    const int64_t hca_blk = static_cast<int64_t>(__ldg(hca_bt_ptr + b * hca_bt_stride_b + hca_col));
    if (hca_blk <= 0) return;

    const int64_t start_q = static_cast<int64_t>(__ldg(req_start_q_ptr + b));
    const bool has_prev = (blk_start < p_start);
    int64_t st_blk = 0;
    if (has_prev && state_mb > 0) {
        const int64_t st_col = (blk_start / state_tpb) % state_mb;
        st_blk = static_cast<int64_t>(__ldg(state_bt_ptr + b * state_bt_stride_b + st_col));
    }
    const bool use_prev = (has_prev && st_blk > 0);
    const float* prev_blk_base = use_prev ? (state_pool_f32_ptr + st_blk * state_blk_stride_f32) : nullptr;

    const int d = static_cast<int>(threadIdx.x);
    float vals_c[TOKENS_PER_SPLIT];
    float scrs_c[TOKENS_PER_SPLIT];
    float m_sp = -INFINITY;
    const int k_base = sp * TOKENS_PER_SPLIT;
    #pragma unroll
    for (int k = 0; k < TOKENS_PER_SPLIT; ++k) {
        const int64_t pos_k = blk_start + k_base + k;
        float v = 0.0f;
        float s = 0.0f;
        if (pos_k >= p_start) {
            const int64_t new_row = start_q + (pos_k - p_start);
            const float* rp = state_new_ptr + new_row * state_new_stride_t + d;
            v = __ldg(rp);
            s = __ldg(rp + 512);
        } else if (use_prev) {
            const int64_t ent_k = pos_k % state_eb;
            const float* pp = prev_blk_base + ent_k * 1024 + d;
            v = __ldg(pp);
            s = __ldg(pp + 512);
        }
        vals_c[k] = v;
        scrs_c[k] = s;
        m_sp = fmaxf(m_sp, s);
    }
    float l_sp = 0.0f;
    float acc_sp = 0.0f;
    #pragma unroll
    for (int k = 0; k < TOKENS_PER_SPLIT; ++k) {
        const float p = fast_exp_f32(scrs_c[k] - m_sp);
        l_sp += p;
        acc_sp = fmaf(vals_c[k], p, acc_sp);
    }
    const int64_t task_idx = b * max_new_blocks + jb;
    float* out_p = partial_ptr + (task_idx * NUM_SPLITS + sp) * (3 * 512);
    out_p[d] = m_sp;
    out_p[512 + d] = l_sp;
    out_p[1024 + d] = acc_sp;
#else
    __trap();
#endif
}

template <int NUM_SPLITS>
__global__ void __launch_bounds__(256)
_ernie55_h_comp_pool_2stage_s2_kernel(
    const int32_t* __restrict__ req_prefix_ptr,
    const int32_t* __restrict__ req_seq_end_ptr,
    const __nv_bfloat16* __restrict__ comp_norm_w_ptr,
    const float* __restrict__ freqs_ri_ptr,
    const float* __restrict__ partial_ptr,
    __nv_bfloat16* __restrict__ hca_pool_bf16_ptr,
    const int32_t* __restrict__ hca_bt_ptr,
    int64_t batch_size,
    int64_t max_new_blocks,
    int64_t rope_max_len,
    int64_t hca_bt_stride_b,
    int64_t hca_mb,
    int64_t hca_tpb,
    int64_t hca_eb,
    int64_t hca_blk_stride_bf16,
    float norm_eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int64_t jb = static_cast<int64_t>(blockIdx.x);
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    if (b >= batch_size || jb >= max_new_blocks) return;

    const int64_t seq_end = static_cast<int64_t>(__ldg(req_seq_end_ptr + b));
    if (seq_end <= 0) return;
    const int64_t p_start = static_cast<int64_t>(__ldg(req_prefix_ptr + b));
    const int64_t j = (p_start / 128) + jb;
    if (j >= (seq_end / 128)) return;

    const int64_t blk_start = j * 128;
    const int64_t hca_col = blk_start / hca_tpb;
    if (hca_col < 0 || hca_col >= hca_mb) return;
    const int64_t hca_blk = static_cast<int64_t>(__ldg(hca_bt_ptr + b * hca_bt_stride_b + hca_col));
    if (hca_blk <= 0) return;

    const int d_pair = static_cast<int>(threadIdx.x);
    const int col = 2 * d_pair;
    const int64_t task_idx = b * max_new_blocks + jb;
    const float* base_p = partial_ptr + task_idx * NUM_SPLITS * (3 * 512);

    float m_arr[NUM_SPLITS][2];
    float l_arr[NUM_SPLITS][2];
    float a_arr[NUM_SPLITS][2];
    float m_max_e = -INFINITY, m_max_o = -INFINITY;
    #pragma unroll
    for (int sp = 0; sp < NUM_SPLITS; ++sp) {
        const float* sp_p = base_p + sp * (3 * 512) + col;
        const float2 m2 = *reinterpret_cast<const float2*>(sp_p);
        const float2 l2 = *reinterpret_cast<const float2*>(sp_p + 512);
        const float2 a2 = *reinterpret_cast<const float2*>(sp_p + 1024);
        m_arr[sp][0] = m2.x; m_arr[sp][1] = m2.y;
        l_arr[sp][0] = l2.x; l_arr[sp][1] = l2.y;
        a_arr[sp][0] = a2.x; a_arr[sp][1] = a2.y;
        m_max_e = fmaxf(m_max_e, m2.x);
        m_max_o = fmaxf(m_max_o, m2.y);
    }
    float l_e = 0.0f, l_o = 0.0f;
    float acc_e = 0.0f, acc_o = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < NUM_SPLITS; ++sp) {
        const float we = fast_exp_f32(m_arr[sp][0] - m_max_e);
        const float wo = fast_exp_f32(m_arr[sp][1] - m_max_o);
        l_e = fmaf(l_arr[sp][0], we, l_e);
        l_o = fmaf(l_arr[sp][1], wo, l_o);
        acc_e = fmaf(a_arr[sp][0], we, acc_e);
        acc_o = fmaf(a_arr[sp][1], wo, acc_o);
    }

    __shared__ float reduce_smem[8];
    const int64_t hca_ratio = hca_tpb / hca_eb;
    const int64_t hca_ent = (blk_start % hca_tpb) / hca_ratio;
    __nv_bfloat16* hca_dst = hca_pool_bf16_ptr + hca_blk * hca_blk_stride_bf16 + hca_ent * 512;

    cp_apply_rmsnorm_rope_store(
        acc_e / l_e, acc_o / l_o, d_pair,
        comp_norm_w_ptr, freqs_ri_ptr, blk_start, rope_max_len, norm_eps,
        hca_dst, reduce_smem);
#else
    __trap();
#endif
}

// ============================================================================
// Launch helpers (ensure max dynamic SMEM attribute is set at most once)
// ============================================================================

template <int HEAD_DIM, bool HAS_ROPE, bool USE_POS_TABLE, bool SCALE_UE8M0, bool HAS_GATE, int BLOCK_T, typename Fn>
inline void ensure_max_dynamic_smem(Fn fn, size_t smem_bytes) {
    if (smem_bytes <= 49152) {
        return;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    static std::atomic<int> configured[64];
    const int req = static_cast<int>(smem_bytes);
    if (dev >= 0 && dev < 64) {
        if (configured[dev].load(std::memory_order_relaxed) < req) {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, req);
            configured[dev].store(req, std::memory_order_relaxed);
        }
    } else {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, req);
    }
}

template <int HEAD_DIM, bool HAS_ROPE, bool USE_POS_TABLE, bool SCALE_UE8M0, bool HAS_GATE,
          int BLOCK_T, int STAGES, bool SMEM_GATE, bool USE_STCS, int MIN_CTAS, bool STAGE_L_SMEM>
inline void launch_mix_prefill_with_bt(
    const __nv_bfloat16* o_ptr,
    const __nv_bfloat16* mix_ptr,
    const float* freqs_ri_ptr,
    const int32_t* pos_ptr,
    const __nv_bfloat16* gate_ptr,
    uint8_t* fp8_ptr,
    void* scale_ptr,
    int64_t num_tokens,
    int64_t tma_t,
    int64_t q_len_per_freq,
    int64_t rope_max_len,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t g_stride_t,
    int64_t fp8_stride_g,
    int64_t fp8_stride_t,
    int64_t scale_stride_k,
    int64_t nope_dim,
    int64_t heads_per_group,
    float eps,
    float fp8_max,
    cudaStream_t stream) {
    constexpr size_t pre_smem = sizeof(MixPrefillSmem<HEAD_DIM, STAGES, SMEM_GATE, STAGE_L_SMEM>);
    static_assert(pre_smem <= 98304, "MixPrefillSmem exceeds 96KB opt-in shared memory limit");
    dim3 grid(static_cast<unsigned int>((tma_t + BLOCK_T - 1) / BLOCK_T), 1u);
    auto run_k = [&](auto fn) {
        if constexpr (pre_smem > 49152) {
            ensure_max_dynamic_smem<HEAD_DIM, HAS_ROPE, USE_POS_TABLE, SCALE_UE8M0, HAS_GATE, BLOCK_T>(fn, pre_smem);
        }
        fn<<<grid, 128, pre_smem, stream>>>(
            o_ptr, mix_ptr, freqs_ri_ptr, pos_ptr, gate_ptr, fp8_ptr, scale_ptr,
            num_tokens, tma_t, q_len_per_freq, rope_max_len,
            o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
            g_stride_t, fp8_stride_g, fp8_stride_t, scale_stride_k,
            nope_dim, heads_per_group, eps, fp8_max);
    };
    if constexpr (HAS_ROPE) {
        if (nope_dim == HEAD_DIM - 64) {
            run_k(_vha_gate_mix_prefill_kernel<
                  HEAD_DIM, true, USE_POS_TABLE, SCALE_UE8M0, HAS_GATE, true,
                  BLOCK_T, STAGES, SMEM_GATE, USE_STCS, MIN_CTAS, STAGE_L_SMEM>);
            return;
        }
    }
    run_k(_vha_gate_mix_prefill_kernel<
          HEAD_DIM, HAS_ROPE, USE_POS_TABLE, SCALE_UE8M0, HAS_GATE, false,
          BLOCK_T, STAGES, SMEM_GATE, USE_STCS, MIN_CTAS, STAGE_L_SMEM>);
}

template <int HEAD_DIM, bool HAS_ROPE, bool USE_POS_TABLE, bool SCALE_UE8M0, bool HAS_GATE>
void launch_vha_gate_impl(
    const __nv_bfloat16* o_ptr,
    const __nv_bfloat16* mix_ptr,
    const float* freqs_ri_ptr,
    const int32_t* pos_ptr,
    const __nv_bfloat16* gate_ptr,
    uint8_t* fp8_ptr,
    void* scale_ptr,
    int64_t num_tokens,
    int64_t tma_t,
    int64_t q_len_per_freq,
    int64_t rope_max_len,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t g_stride_t,
    int64_t fp8_stride_g,
    int64_t fp8_stride_t,
    int64_t scale_stride_k,
    int64_t nope_dim,
    int64_t heads_per_group,
    float eps,
    float fp8_max,
    bool is_identity,
    cudaStream_t stream) {
    constexpr int NUM_CHUNKS = HEAD_DIM / 128;
    if (is_identity) {
        if (num_tokens <= 256) {
            dim3 grid(static_cast<unsigned int>(tma_t), 16u);
            _vha_gate_id_decode_kernel<HEAD_DIM, HAS_ROPE, USE_POS_TABLE, SCALE_UE8M0, HAS_GATE>
                <<<grid, 128, 0, stream>>>(
                    o_ptr, freqs_ri_ptr, pos_ptr, gate_ptr, fp8_ptr, scale_ptr,
                    num_tokens, q_len_per_freq, rope_max_len,
                    o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
                    g_stride_t, fp8_stride_g, fp8_stride_t, scale_stride_k,
                    nope_dim, heads_per_group, eps, fp8_max);
        } else {
            constexpr int BLOCK_T = 32;
            constexpr int HEADS_PER_CTA = (NUM_CHUNKS == 1) ? 16 : 8;
            dim3 grid(static_cast<unsigned int>((tma_t + BLOCK_T - 1) / BLOCK_T),
                      static_cast<unsigned int>(64 / HEADS_PER_CTA));
            _vha_gate_id_prefill_kernel<HEAD_DIM, HAS_ROPE, USE_POS_TABLE, SCALE_UE8M0, HAS_GATE, BLOCK_T>
                <<<grid, 256, 0, stream>>>(
                    o_ptr, freqs_ri_ptr, pos_ptr, gate_ptr, fp8_ptr, scale_ptr,
                    num_tokens, tma_t, q_len_per_freq, rope_max_len,
                    o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
                    g_stride_t, fp8_stride_g, fp8_stride_t, scale_stride_k,
                    nope_dim, heads_per_group, eps, fp8_max);
        }
        return;
    }

    if (num_tokens <= 256) {
        dim3 grid(static_cast<unsigned int>(tma_t), 4u);
        constexpr size_t dec_smem = sizeof(__nv_bfloat16) * NUM_CHUNKS * 64 * 128 +
                                    sizeof(float) * NUM_CHUNKS * 32 +
                                    64 + (SCALE_UE8M0 ? 0 : sizeof(float) * 16 * NUM_CHUNKS) + 256;
        auto fn = _vha_gate_mix_decode_kernel<HEAD_DIM, HAS_ROPE, USE_POS_TABLE, SCALE_UE8M0, HAS_GATE>;
        if constexpr (dec_smem > 49152) {
            ensure_max_dynamic_smem<HEAD_DIM, HAS_ROPE, USE_POS_TABLE, SCALE_UE8M0, HAS_GATE, 0>(fn, dec_smem);
        }
        fn<<<grid, NUM_CHUNKS * 64, dec_smem, stream>>>(
            o_ptr, mix_ptr, freqs_ri_ptr, pos_ptr, gate_ptr, fp8_ptr, scale_ptr,
            num_tokens, q_len_per_freq, rope_max_len,
            o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
            g_stride_t, fp8_stride_g, fp8_stride_t, scale_stride_k,
            nope_dim, heads_per_group, eps, fp8_max);
    } else if constexpr (HAS_GATE) {
        if (num_tokens <= 8192) {
            launch_mix_prefill_with_bt<HEAD_DIM, HAS_ROPE, USE_POS_TABLE, SCALE_UE8M0, true,
                                       4, 2, true, true, 3, false>(
                o_ptr, mix_ptr, freqs_ri_ptr, pos_ptr, gate_ptr, fp8_ptr, scale_ptr,
                num_tokens, tma_t, q_len_per_freq, rope_max_len,
                o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
                g_stride_t, fp8_stride_g, fp8_stride_t, scale_stride_k,
                nope_dim, heads_per_group, eps, fp8_max, stream);
        } else {
            launch_mix_prefill_with_bt<HEAD_DIM, HAS_ROPE, USE_POS_TABLE, SCALE_UE8M0, true,
                                       8, 2, true, true, 3, false>(
                o_ptr, mix_ptr, freqs_ri_ptr, pos_ptr, gate_ptr, fp8_ptr, scale_ptr,
                num_tokens, tma_t, q_len_per_freq, rope_max_len,
                o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
                g_stride_t, fp8_stride_g, fp8_stride_t, scale_stride_k,
                nope_dim, heads_per_group, eps, fp8_max, stream);
        }
    } else {
        launch_mix_prefill_with_bt<HEAD_DIM, HAS_ROPE, USE_POS_TABLE, SCALE_UE8M0, false,
                                   4, 2, false, true, 5, true>(
            o_ptr, mix_ptr, freqs_ri_ptr, pos_ptr, gate_ptr, fp8_ptr, scale_ptr,
            num_tokens, tma_t, q_len_per_freq, rope_max_len,
            o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
            g_stride_t, fp8_stride_g, fp8_stride_t, scale_stride_k,
            nope_dim, heads_per_group, eps, fp8_max, stream);
    }
}

template <int HEAD_DIM, bool SCALE_UE8M0>
void dispatch_rope_and_launch(
    const __nv_bfloat16* o_ptr,
    const __nv_bfloat16* mix_ptr,
    const float* freqs_ri_ptr,
    const int32_t* pos_ptr,
    uint8_t* fp8_ptr,
    void* scale_ptr,
    int64_t num_tokens,
    int64_t tma_t,
    int64_t q_len_per_freq,
    int64_t rope_max_len,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t fp8_stride_g,
    int64_t fp8_stride_t,
    int64_t scale_stride_k,
    int64_t nope_dim,
    int64_t heads_per_group,
    float eps,
    float fp8_max,
    bool has_rope,
    bool use_pos_table,
    bool is_identity,
    cudaStream_t stream) {
    if (has_rope) {
        if (use_pos_table) {
            launch_vha_gate_impl<HEAD_DIM, true, true, SCALE_UE8M0, false>(
                o_ptr, mix_ptr, freqs_ri_ptr, pos_ptr, nullptr, fp8_ptr, scale_ptr,
                num_tokens, tma_t, q_len_per_freq, rope_max_len,
                o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
                0, fp8_stride_g, fp8_stride_t, scale_stride_k,
                nope_dim, heads_per_group, eps, fp8_max, is_identity, stream);
        } else {
            launch_vha_gate_impl<HEAD_DIM, true, false, SCALE_UE8M0, false>(
                o_ptr, mix_ptr, freqs_ri_ptr, pos_ptr, nullptr, fp8_ptr, scale_ptr,
                num_tokens, tma_t, q_len_per_freq, rope_max_len,
                o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
                0, fp8_stride_g, fp8_stride_t, scale_stride_k,
                nope_dim, heads_per_group, eps, fp8_max, is_identity, stream);
        }
    } else {
        launch_vha_gate_impl<HEAD_DIM, false, false, SCALE_UE8M0, false>(
            o_ptr, mix_ptr, freqs_ri_ptr, pos_ptr, nullptr, fp8_ptr, scale_ptr,
            num_tokens, tma_t, q_len_per_freq, rope_max_len,
            o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
            0, fp8_stride_g, fp8_stride_t, scale_stride_k,
            nope_dim, heads_per_group, eps, fp8_max, is_identity, stream);
    }
}

template <int HEAD_DIM>
void dispatch_bf16_vha_rope(
    const __nv_bfloat16* o_ptr,
    const __nv_bfloat16* mix_ptr,
    const float* freqs_ri_ptr,
    __nv_bfloat16* out_ptr,
    int64_t num_tokens,
    int64_t q_len_per_freq,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t out_stride_t,
    int64_t out_stride_h,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t nope_dim,
    bool has_rope,
    bool is_identity,
    cudaStream_t stream) {
    dim3 grid(static_cast<unsigned int>(num_tokens), is_identity ? 8u : 4u);
    if (is_identity) {
        if (has_rope) {
            _vha_inv_rope_bf16_kernel<HEAD_DIM, true, true><<<grid, 256, 0, stream>>>(
                o_ptr, mix_ptr, freqs_ri_ptr, out_ptr, num_tokens, q_len_per_freq,
                o_stride_t, o_stride_h, out_stride_t, out_stride_h, freqs_stride_t, freqs_stride_k, nope_dim);
        } else {
            _vha_inv_rope_bf16_kernel<HEAD_DIM, false, true><<<grid, 256, 0, stream>>>(
                o_ptr, mix_ptr, freqs_ri_ptr, out_ptr, num_tokens, q_len_per_freq,
                o_stride_t, o_stride_h, out_stride_t, out_stride_h, freqs_stride_t, freqs_stride_k, nope_dim);
        }
    } else {
        constexpr int smem_chunks = (HEAD_DIM / 128 > 2) ? 2 : (HEAD_DIM / 128);
        const unsigned int threads = static_cast<unsigned int>(smem_chunks * 64);
        if (has_rope) {
            _vha_inv_rope_bf16_kernel<HEAD_DIM, true, false><<<grid, threads, 0, stream>>>(
                o_ptr, mix_ptr, freqs_ri_ptr, out_ptr, num_tokens, q_len_per_freq,
                o_stride_t, o_stride_h, out_stride_t, out_stride_h, freqs_stride_t, freqs_stride_k, nope_dim);
        } else {
            _vha_inv_rope_bf16_kernel<HEAD_DIM, false, false><<<grid, threads, 0, stream>>>(
                o_ptr, mix_ptr, freqs_ri_ptr, out_ptr, num_tokens, q_len_per_freq,
                o_stride_t, o_stride_h, out_stride_t, out_stride_h, freqs_stride_t, freqs_stride_k, nope_dim);
        }
    }
}

}  // namespace

int launch_ernie55_vha_inv_rope_fp8_quant(
    const void* o_ptr,
    const void* mix_ptr,
    const void* freqs_ri_ptr,
    const void* pos_ptr,
    void* fp8_ptr,
    void* scale_ptr,
    int64_t head_dim,
    int64_t num_tokens,
    int64_t tma_t,
    int64_t q_len_per_freq,
    int64_t rope_max_len,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t fp8_stride_g,
    int64_t fp8_stride_t,
    int64_t scale_stride_k,
    int64_t nope_dim,
    int64_t heads_per_group,
    float eps,
    float fp8_max,
    bool has_rope,
    bool use_pos_table,
    bool is_identity,
    bool scale_ue8m0,
    cudaStream_t stream) {
    const auto* o_bf16 = reinterpret_cast<const __nv_bfloat16*>(o_ptr);
    const auto* mix_bf16 = reinterpret_cast<const __nv_bfloat16*>(mix_ptr);
    const auto* freqs_f32 = reinterpret_cast<const float*>(freqs_ri_ptr);
    const auto* pos_i32 = reinterpret_cast<const int32_t*>(pos_ptr);
    auto* fp8_u8 = reinterpret_cast<uint8_t*>(fp8_ptr);

    if (head_dim == 512) {
        if (scale_ue8m0) {
            dispatch_rope_and_launch<512, true>(
                o_bf16, mix_bf16, freqs_f32, pos_i32, fp8_u8, scale_ptr,
                num_tokens, tma_t, q_len_per_freq, rope_max_len,
                o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
                fp8_stride_g, fp8_stride_t, scale_stride_k,
                nope_dim, heads_per_group, eps, fp8_max,
                has_rope, use_pos_table, is_identity, stream);
        } else {
            dispatch_rope_and_launch<512, false>(
                o_bf16, mix_bf16, freqs_f32, pos_i32, fp8_u8, scale_ptr,
                num_tokens, tma_t, q_len_per_freq, rope_max_len,
                o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
                fp8_stride_g, fp8_stride_t, scale_stride_k,
                nope_dim, heads_per_group, eps, fp8_max,
                has_rope, use_pos_table, is_identity, stream);
        }
    } else if (head_dim == 256) {
        if (scale_ue8m0) {
            dispatch_rope_and_launch<256, true>(
                o_bf16, mix_bf16, freqs_f32, pos_i32, fp8_u8, scale_ptr,
                num_tokens, tma_t, q_len_per_freq, rope_max_len,
                o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
                fp8_stride_g, fp8_stride_t, scale_stride_k,
                nope_dim, heads_per_group, eps, fp8_max,
                has_rope, use_pos_table, is_identity, stream);
        } else {
            dispatch_rope_and_launch<256, false>(
                o_bf16, mix_bf16, freqs_f32, pos_i32, fp8_u8, scale_ptr,
                num_tokens, tma_t, q_len_per_freq, rope_max_len,
                o_stride_t, o_stride_h, freqs_stride_t, freqs_stride_k,
                fp8_stride_g, fp8_stride_t, scale_stride_k,
                nope_dim, heads_per_group, eps, fp8_max,
                has_rope, use_pos_table, is_identity, stream);
        }
    } else {
        return -1;
    }
    return static_cast<int>(cudaPeekAtLastError());
}

int launch_ernie55_vha_inv_rope_bf16(
    const void* o_ptr,
    const void* mix_ptr,
    const void* freqs_ri_ptr,
    void* out_ptr,
    int64_t head_dim,
    int64_t num_tokens,
    int64_t q_len_per_freq,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t out_stride_t,
    int64_t out_stride_h,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t nope_dim,
    bool has_rope,
    bool is_identity,
    cudaStream_t stream) {
    const auto* o_bf16 = reinterpret_cast<const __nv_bfloat16*>(o_ptr);
    const auto* mix_bf16 = reinterpret_cast<const __nv_bfloat16*>(mix_ptr);
    const auto* freqs_f32 = reinterpret_cast<const float*>(freqs_ri_ptr);
    auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out_ptr);

    if (head_dim == 512) {
        dispatch_bf16_vha_rope<512>(
            o_bf16, mix_bf16, freqs_f32, out_bf16, num_tokens, q_len_per_freq,
            o_stride_t, o_stride_h, out_stride_t, out_stride_h, freqs_stride_t, freqs_stride_k,
            nope_dim, has_rope, is_identity, stream);
    } else if (head_dim == 256) {
        dispatch_bf16_vha_rope<256>(
            o_bf16, mix_bf16, freqs_f32, out_bf16, num_tokens, q_len_per_freq,
            o_stride_t, o_stride_h, out_stride_t, out_stride_h, freqs_stride_t, freqs_stride_k,
            nope_dim, has_rope, is_identity, stream);
    } else {
        return -1;
    }
    return static_cast<int>(cudaPeekAtLastError());
}

int launch_ernie55_vha_sigmoid_gate_mul_fp8_quant(
    const void* o_ptr,
    const void* mix_ptr,
    const void* gate_ptr,
    void* fp8_ptr,
    void* scale_ptr,
    int64_t head_dim,
    int64_t num_tokens,
    int64_t tma_t,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t g_stride_t,
    int64_t fp8_stride_t,
    int64_t scale_stride_k,
    float eps,
    float fp8_max,
    bool is_identity,
    bool scale_ue8m0,
    cudaStream_t stream) {
    const auto* o_bf16 = reinterpret_cast<const __nv_bfloat16*>(o_ptr);
    const auto* mix_bf16 = reinterpret_cast<const __nv_bfloat16*>(mix_ptr);
    const auto* g_bf16 = reinterpret_cast<const __nv_bfloat16*>(gate_ptr);
    auto* fp8_u8 = reinterpret_cast<uint8_t*>(fp8_ptr);

    if (head_dim == 512) {
        if (scale_ue8m0) {
            launch_vha_gate_impl<512, false, false, true, true>(
                o_bf16, mix_bf16, nullptr, nullptr, g_bf16, fp8_u8, scale_ptr,
                num_tokens, tma_t, 1, 1, o_stride_t, o_stride_h, 0, 0,
                g_stride_t, 0, fp8_stride_t, scale_stride_k, 512, 64,
                eps, fp8_max, is_identity, stream);
        } else {
            launch_vha_gate_impl<512, false, false, false, true>(
                o_bf16, mix_bf16, nullptr, nullptr, g_bf16, fp8_u8, scale_ptr,
                num_tokens, tma_t, 1, 1, o_stride_t, o_stride_h, 0, 0,
                g_stride_t, 0, fp8_stride_t, scale_stride_k, 512, 64,
                eps, fp8_max, is_identity, stream);
        }
    } else if (head_dim == 256) {
        if (scale_ue8m0) {
            launch_vha_gate_impl<256, false, false, true, true>(
                o_bf16, mix_bf16, nullptr, nullptr, g_bf16, fp8_u8, scale_ptr,
                num_tokens, tma_t, 1, 1, o_stride_t, o_stride_h, 0, 0,
                g_stride_t, 0, fp8_stride_t, scale_stride_k, 256, 64,
                eps, fp8_max, is_identity, stream);
        } else {
            launch_vha_gate_impl<256, false, false, false, true>(
                o_bf16, mix_bf16, nullptr, nullptr, g_bf16, fp8_u8, scale_ptr,
                num_tokens, tma_t, 1, 1, o_stride_t, o_stride_h, 0, 0,
                g_stride_t, 0, fp8_stride_t, scale_stride_k, 256, 64,
                eps, fp8_max, is_identity, stream);
        }
    } else if (head_dim == 128) {
        if (scale_ue8m0) {
            launch_vha_gate_impl<128, false, false, true, true>(
                o_bf16, mix_bf16, nullptr, nullptr, g_bf16, fp8_u8, scale_ptr,
                num_tokens, tma_t, 1, 1, o_stride_t, o_stride_h, 0, 0,
                g_stride_t, 0, fp8_stride_t, scale_stride_k, 128, 64,
                eps, fp8_max, is_identity, stream);
        } else {
            launch_vha_gate_impl<128, false, false, false, true>(
                o_bf16, mix_bf16, nullptr, nullptr, g_bf16, fp8_u8, scale_ptr,
                num_tokens, tma_t, 1, 1, o_stride_t, o_stride_h, 0, 0,
                g_stride_t, 0, fp8_stride_t, scale_stride_k, 128, 64,
                eps, fp8_max, is_identity, stream);
        }
    } else {
        return -1;
    }
    return static_cast<int>(cudaPeekAtLastError());
}

int launch_ernie55_sigmoid_gate_mul_fp8_quant(
    const void* z_ptr,
    const void* gate_ptr,
    void* fp8_ptr,
    void* scale_ptr,
    int64_t num_rows,
    int64_t tma_m,
    int64_t z_stride_g,
    int64_t z_stride_m,
    int64_t g_stride_m,
    int64_t fp8_stride_m,
    int64_t scale_stride_k,
    int64_t k_dim,
    int64_t r_dim,
    float eps,
    float fp8_max,
    bool scale_ue8m0,
    bool z_is_gmr,
    cudaStream_t stream) {
    const auto* z_bf16 = reinterpret_cast<const __nv_bfloat16*>(z_ptr);
    const auto* g_bf16 = reinterpret_cast<const __nv_bfloat16*>(gate_ptr);
    auto* fp8_u8 = reinterpret_cast<uint8_t*>(fp8_ptr);
    const int64_t num_groups = k_dim / 128;
    const int64_t num_packs = (num_groups + 3) / 4;

    if (num_rows <= 256) {
        constexpr int ROWS = 4;
        constexpr int WARPS = 4;
        dim3 grid(static_cast<unsigned int>((tma_m + ROWS - 1) / ROWS),
                  static_cast<unsigned int>(num_packs));
        if (scale_ue8m0) {
            if (z_is_gmr) {
                _sigmoid_gate_mul_fp8_quant_kernel<true, true, ROWS, WARPS><<<grid, WARPS * 32, 0, stream>>>(
                    z_bf16, g_bf16, fp8_u8, scale_ptr, num_rows, tma_m,
                    z_stride_g, z_stride_m, g_stride_m, fp8_stride_m, scale_stride_k,
                    k_dim, r_dim, num_groups, eps, fp8_max);
            } else {
                _sigmoid_gate_mul_fp8_quant_kernel<true, false, ROWS, WARPS><<<grid, WARPS * 32, 0, stream>>>(
                    z_bf16, g_bf16, fp8_u8, scale_ptr, num_rows, tma_m,
                    z_stride_g, z_stride_m, g_stride_m, fp8_stride_m, scale_stride_k,
                    k_dim, r_dim, num_groups, eps, fp8_max);
            }
        } else {
            if (z_is_gmr) {
                _sigmoid_gate_mul_fp8_quant_kernel<false, true, ROWS, WARPS><<<grid, WARPS * 32, 0, stream>>>(
                    z_bf16, g_bf16, fp8_u8, scale_ptr, num_rows, tma_m,
                    z_stride_g, z_stride_m, g_stride_m, fp8_stride_m, scale_stride_k,
                    k_dim, r_dim, num_groups, eps, fp8_max);
            } else {
                _sigmoid_gate_mul_fp8_quant_kernel<false, false, ROWS, WARPS><<<grid, WARPS * 32, 0, stream>>>(
                    z_bf16, g_bf16, fp8_u8, scale_ptr, num_rows, tma_m,
                    z_stride_g, z_stride_m, g_stride_m, fp8_stride_m, scale_stride_k,
                    k_dim, r_dim, num_groups, eps, fp8_max);
            }
        }
    } else {
        constexpr int ROWS = 32;
        constexpr int WARPS = 8;
        dim3 grid(static_cast<unsigned int>((tma_m + ROWS - 1) / ROWS),
                  static_cast<unsigned int>(num_packs));
        if (scale_ue8m0) {
            if (z_is_gmr) {
                _sigmoid_gate_mul_fp8_quant_kernel<true, true, ROWS, WARPS><<<grid, WARPS * 32, 0, stream>>>(
                    z_bf16, g_bf16, fp8_u8, scale_ptr, num_rows, tma_m,
                    z_stride_g, z_stride_m, g_stride_m, fp8_stride_m, scale_stride_k,
                    k_dim, r_dim, num_groups, eps, fp8_max);
            } else {
                _sigmoid_gate_mul_fp8_quant_kernel<true, false, ROWS, WARPS><<<grid, WARPS * 32, 0, stream>>>(
                    z_bf16, g_bf16, fp8_u8, scale_ptr, num_rows, tma_m,
                    z_stride_g, z_stride_m, g_stride_m, fp8_stride_m, scale_stride_k,
                    k_dim, r_dim, num_groups, eps, fp8_max);
            }
        } else {
            if (z_is_gmr) {
                _sigmoid_gate_mul_fp8_quant_kernel<false, true, ROWS, WARPS><<<grid, WARPS * 32, 0, stream>>>(
                    z_bf16, g_bf16, fp8_u8, scale_ptr, num_rows, tma_m,
                    z_stride_g, z_stride_m, g_stride_m, fp8_stride_m, scale_stride_k,
                    k_dim, r_dim, num_groups, eps, fp8_max);
            } else {
                _sigmoid_gate_mul_fp8_quant_kernel<false, false, ROWS, WARPS><<<grid, WARPS * 32, 0, stream>>>(
                    z_bf16, g_bf16, fp8_u8, scale_ptr, num_rows, tma_m,
                    z_stride_g, z_stride_m, g_stride_m, fp8_stride_m, scale_stride_k,
                    k_dim, r_dim, num_groups, eps, fp8_max);
            }
        }
    }
    return static_cast<int>(cudaPeekAtLastError());
}

int launch_ernie55_sigmoid_gate_mul_bf16(
    const void* z_ptr,
    const void* gate_ptr,
    void* out_ptr,
    int64_t num_rows,
    int64_t z_stride_m,
    int64_t g_stride_m,
    int64_t out_stride_m,
    int64_t k_dim,
    cudaStream_t stream) {
    const auto* z_bf16 = reinterpret_cast<const __nv_bfloat16*>(z_ptr);
    const auto* g_bf16 = reinterpret_cast<const __nv_bfloat16*>(gate_ptr);
    auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    const unsigned int col_blocks = static_cast<unsigned int>((k_dim + 255) / 256);
    if (num_rows <= 256) {
        constexpr int ROWS = 8;
        dim3 grid(static_cast<unsigned int>((num_rows + ROWS - 1) / ROWS), col_blocks);
        _sigmoid_gate_mul_bf16_kernel<ROWS><<<grid, 256, 0, stream>>>(
            z_bf16, g_bf16, out_bf16, num_rows, z_stride_m, g_stride_m, out_stride_m, k_dim);
    } else {
        constexpr int ROWS = 32;
        dim3 grid(static_cast<unsigned int>((num_rows + ROWS - 1) / ROWS), col_blocks);
        _sigmoid_gate_mul_bf16_kernel<ROWS><<<grid, 256, 0, stream>>>(
            z_bf16, g_bf16, out_bf16, num_rows, z_stride_m, g_stride_m, out_stride_m, k_dim);
    }
    return static_cast<int>(cudaPeekAtLastError());
}

int launch_ernie55_h_q_norm_rope(
    const void* q_raw_ptr,
    const void* pos_ptr,
    const void* freqs_ri_ptr,
    void* q_rot_ptr,
    int64_t num_tokens,
    int64_t q_raw_stride_t,
    int64_t q_rot_stride_t,
    int64_t freqs_stride_t,
    int64_t freqs_stride_k,
    int64_t rope_max_len,
    float norm_eps,
    cudaStream_t stream) {
    const auto* q_in = reinterpret_cast<const __nv_bfloat16*>(q_raw_ptr);
    const auto* pos_i32 = reinterpret_cast<const int32_t*>(pos_ptr);
    const auto* freqs_f32 = reinterpret_cast<const float*>(freqs_ri_ptr);
    auto* q_out = reinterpret_cast<__nv_bfloat16*>(q_rot_ptr);

    if (num_tokens <= 64) {
        constexpr int HEADS_PER_CTA = 4;
        constexpr int WARPS = 4;
        dim3 grid(static_cast<unsigned int>(num_tokens), static_cast<unsigned int>(64 / HEADS_PER_CTA));
        _ernie55_h_q_norm_rope_kernel<HEADS_PER_CTA, WARPS, 1><<<grid, WARPS * 32, 0, stream>>>(
            q_in, pos_i32, freqs_f32, q_out, num_tokens,
            q_raw_stride_t, q_rot_stride_t, freqs_stride_t, freqs_stride_k, rope_max_len, norm_eps);
    } else if (num_tokens < 256) {
        constexpr int HEADS_PER_CTA = 8;
        constexpr int WARPS = 8;
        dim3 grid(static_cast<unsigned int>(num_tokens), static_cast<unsigned int>(64 / HEADS_PER_CTA));
        _ernie55_h_q_norm_rope_kernel<HEADS_PER_CTA, WARPS, 1><<<grid, WARPS * 32, 0, stream>>>(
            q_in, pos_i32, freqs_f32, q_out, num_tokens,
            q_raw_stride_t, q_rot_stride_t, freqs_stride_t, freqs_stride_k, rope_max_len, norm_eps);
    } else {
        constexpr int HEADS_PER_CTA = 64;
        constexpr int WARPS = 8;
        dim3 grid(static_cast<unsigned int>(num_tokens), 1u);
        _ernie55_h_q_norm_rope_kernel<HEADS_PER_CTA, WARPS, 2><<<grid, WARPS * 32, 0, stream>>>(
            q_in, pos_i32, freqs_f32, q_out, num_tokens,
            q_raw_stride_t, q_rot_stride_t, freqs_stride_t, freqs_stride_k, rope_max_len, norm_eps);
    }
    return static_cast<int>(cudaPeekAtLastError());
}

int launch_ernie55_h_comp_pool_chunk(
    const void* req_start_q_ptr,
    const void* req_prefix_ptr,
    const void* req_seq_end_ptr,
    const void* state_new_ptr,
    const void* comp_norm_w_ptr,
    const void* freqs_ri_ptr,
    const void* state_pool_f32_ptr,
    const void* state_bt_ptr,
    void* hca_pool_bf16_ptr,
    const void* hca_bt_ptr,
    void* partial_ptr,
    int64_t batch_size,
    int64_t max_new_blocks,
    int64_t state_new_stride_t,
    int64_t rope_max_len,
    int64_t state_bt_stride_b,
    int64_t state_mb,
    int64_t state_tpb,
    int64_t state_eb,
    int64_t state_blk_stride_f32,
    int64_t hca_bt_stride_b,
    int64_t hca_mb,
    int64_t hca_tpb,
    int64_t hca_eb,
    int64_t hca_blk_stride_bf16,
    float norm_eps,
    bool use_2stage,
    cudaStream_t stream) {
    if (batch_size <= 0 || max_new_blocks <= 0) {
        return 0;
    }
    const auto* start_q_i32 = reinterpret_cast<const int32_t*>(req_start_q_ptr);
    const auto* prefix_i32 = reinterpret_cast<const int32_t*>(req_prefix_ptr);
    const auto* seq_end_i32 = reinterpret_cast<const int32_t*>(req_seq_end_ptr);
    const auto* st_new_f32 = reinterpret_cast<const float*>(state_new_ptr);
    const auto* norm_w_bf16 = reinterpret_cast<const __nv_bfloat16*>(comp_norm_w_ptr);
    const auto* freqs_f32 = reinterpret_cast<const float*>(freqs_ri_ptr);
    const auto* st_pool_f32 = reinterpret_cast<const float*>(state_pool_f32_ptr);
    const auto* st_bt_i32 = reinterpret_cast<const int32_t*>(state_bt_ptr);
    auto* hca_pool_bf16 = reinterpret_cast<__nv_bfloat16*>(hca_pool_bf16_ptr);
    const auto* hca_bt_i32 = reinterpret_cast<const int32_t*>(hca_bt_ptr);

    if (use_2stage && partial_ptr != nullptr) {
        constexpr int NUM_SPLITS = 8;
        auto* part_f32 = reinterpret_cast<float*>(partial_ptr);
        dim3 g1(NUM_SPLITS, static_cast<unsigned int>(max_new_blocks), static_cast<unsigned int>(batch_size));
        _ernie55_h_comp_pool_2stage_s1_kernel<NUM_SPLITS><<<g1, 512, 0, stream>>>(
            start_q_i32, prefix_i32, seq_end_i32, st_new_f32, st_pool_f32, st_bt_i32,
            hca_bt_i32, part_f32, batch_size, max_new_blocks, state_new_stride_t,
            state_bt_stride_b, state_mb, state_tpb, state_eb, state_blk_stride_f32,
            hca_bt_stride_b, hca_mb, hca_tpb);
        cudaError_t err = cudaPeekAtLastError();
        if (err != cudaSuccess) {
            return static_cast<int>(err);
        }
        dim3 g2(static_cast<unsigned int>(max_new_blocks), static_cast<unsigned int>(batch_size));
        _ernie55_h_comp_pool_2stage_s2_kernel<NUM_SPLITS><<<g2, 256, 0, stream>>>(
            prefix_i32, seq_end_i32, norm_w_bf16, freqs_f32, part_f32,
            hca_pool_bf16, hca_bt_i32, batch_size, max_new_blocks, rope_max_len,
            hca_bt_stride_b, hca_mb, hca_tpb, hca_eb, hca_blk_stride_bf16, norm_eps);
    } else {
        dim3 grid(static_cast<unsigned int>(max_new_blocks), static_cast<unsigned int>(batch_size));
        _ernie55_h_comp_pool_256_ck_kernel<16><<<grid, 256, 0, stream>>>(
            start_q_i32, prefix_i32, seq_end_i32, st_new_f32, norm_w_bf16, freqs_f32,
            st_pool_f32, st_bt_i32, hca_pool_bf16, hca_bt_i32, batch_size, max_new_blocks,
            state_new_stride_t, rope_max_len, state_bt_stride_b, state_mb, state_tpb,
            state_eb, state_blk_stride_f32, hca_bt_stride_b, hca_mb, hca_tpb, hca_eb,
            hca_blk_stride_bf16, norm_eps);
    }
    return static_cast<int>(cudaPeekAtLastError());
}

// ============================================================================
// 7. H-Layer Ring Decode Completed-Block Compressed Pool Write
// ============================================================================

__global__ void __launch_bounds__(256)
_ernie55_h_comp_pool_write_256_f4_kernel(
    const int32_t* __restrict__ req_prefix_ptr,
    const int32_t* __restrict__ req_seq_end_ptr,
    const __nv_bfloat16* __restrict__ comp_norm_w_ptr,
    const float* __restrict__ freqs_ri_ptr,
    const float* __restrict__ state_pool_f32_ptr,
    const int32_t* __restrict__ state_bt_ptr,
    __nv_bfloat16* __restrict__ hca_pool_bf16_ptr,
    const int32_t* __restrict__ hca_bt_ptr,
    int64_t batch_size,
    int64_t rope_max_len,
    int64_t state_bt_stride_b,
    int64_t state_mb,
    int64_t state_tpb,
    int64_t state_eb,
    int64_t state_blk_stride_f32,
    int64_t hca_bt_stride_b,
    int64_t hca_mb,
    int64_t hca_tpb,
    int64_t hca_eb,
    int64_t hca_blk_stride_bf16,
    float norm_eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    if (b >= batch_size) return;

    const int64_t seq_end = static_cast<int64_t>(__ldg(req_seq_end_ptr + b));
    if (seq_end <= 0) return;
    const int64_t p_start = static_cast<int64_t>(__ldg(req_prefix_ptr + b));
    const int64_t j0 = p_start / 128;
    const int64_t j1 = seq_end / 128;
    if (j1 <= j0) return;

    const int64_t blk_start = j0 * 128;
    const int64_t hca_col = blk_start / hca_tpb;
    if (hca_col < 0 || hca_col >= hca_mb || state_mb <= 0) return;
    const int64_t hca_blk = static_cast<int64_t>(__ldg(hca_bt_ptr + b * hca_bt_stride_b + hca_col));
    if (hca_blk <= 0) return;

    const int64_t st_col = (blk_start / state_tpb) % state_mb;
    const int64_t st_blk = static_cast<int64_t>(__ldg(state_bt_ptr + b * state_bt_stride_b + st_col));
    if (st_blk <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int k_grp = tid >> 7;        // 0 or 1
    const int c_tid = tid & 127;       // 0..127
    const int col = c_tid * 4;         // 0..508
    const int d_pair0 = c_tid * 2;     // 0..254
    const int k_begin = k_grp * 64;
    const int k_end = k_begin + 64;

    const float* st_blk_base = state_pool_f32_ptr + st_blk * state_blk_stride_f32;
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    constexpr int CHUNK_K = 8;
    for (int k_base = k_begin; k_base < k_end; k_base += CHUNK_K) {
        float4 vals_c[CHUNK_K];
        float4 scrs_c[CHUNK_K];
        float mb0 = -INFINITY, mb1 = -INFINITY, mb2 = -INFINITY, mb3 = -INFINITY;
        #pragma unroll
        for (int k = 0; k < CHUNK_K; ++k) {
            const int64_t ent_k = (blk_start + k_base + k) % state_eb;
            const float* pp = st_blk_base + ent_k * 1024 + col;
            const float4 v = *reinterpret_cast<const float4*>(pp);
            const float4 s = *reinterpret_cast<const float4*>(pp + 512);
            vals_c[k] = v;
            scrs_c[k] = s;
            mb0 = fmaxf(mb0, s.x);
            mb1 = fmaxf(mb1, s.y);
            mb2 = fmaxf(mb2, s.z);
            mb3 = fmaxf(mb3, s.w);
        }
        const float mn0 = fmaxf(m0, mb0);
        const float mn1 = fmaxf(m1, mb1);
        const float mn2 = fmaxf(m2, mb2);
        const float mn3 = fmaxf(m3, mb3);
        const float al0 = (m0 == -INFINITY) ? 0.0f : fast_exp_f32(m0 - mn0);
        const float al1 = (m1 == -INFINITY) ? 0.0f : fast_exp_f32(m1 - mn1);
        const float al2 = (m2 == -INFINITY) ? 0.0f : fast_exp_f32(m2 - mn2);
        const float al3 = (m3 == -INFINITY) ? 0.0f : fast_exp_f32(m3 - mn3);
        float sp0 = 0.0f, sp1 = 0.0f, sp2 = 0.0f, sp3 = 0.0f;
        float vp0 = 0.0f, vp1 = 0.0f, vp2 = 0.0f, vp3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < CHUNK_K; ++k) {
            const float p0 = (mn0 == -INFINITY) ? 0.0f : fast_exp_f32(scrs_c[k].x - mn0);
            const float p1 = (mn1 == -INFINITY) ? 0.0f : fast_exp_f32(scrs_c[k].y - mn1);
            const float p2 = (mn2 == -INFINITY) ? 0.0f : fast_exp_f32(scrs_c[k].z - mn2);
            const float p3 = (mn3 == -INFINITY) ? 0.0f : fast_exp_f32(scrs_c[k].w - mn3);
            sp0 += p0; sp1 += p1; sp2 += p2; sp3 += p3;
            vp0 = fmaf(vals_c[k].x, p0, vp0);
            vp1 = fmaf(vals_c[k].y, p1, vp1);
            vp2 = fmaf(vals_c[k].z, p2, vp2);
            vp3 = fmaf(vals_c[k].w, p3, vp3);
        }
        l0 = l0 * al0 + sp0; l1 = l1 * al1 + sp1;
        l2 = l2 * al2 + sp2; l3 = l3 * al3 + sp3;
        a0 = a0 * al0 + vp0; a1 = a1 * al1 + vp1;
        a2 = a2 * al2 + vp2; a3 = a3 * al3 + vp3;
        m0 = mn0; m1 = mn1; m2 = mn2; m3 = mn3;
    }

    __shared__ float s_part[128][12];
    __shared__ float reduce_smem[8];
    if (k_grp == 1) {
        s_part[c_tid][0] = m0;  s_part[c_tid][1] = l0;  s_part[c_tid][2] = a0;
        s_part[c_tid][3] = m1;  s_part[c_tid][4] = l1;  s_part[c_tid][5] = a1;
        s_part[c_tid][6] = m2;  s_part[c_tid][7] = l2;  s_part[c_tid][8] = a2;
        s_part[c_tid][9] = m3;  s_part[c_tid][10] = l3; s_part[c_tid][11] = a3;
    }
    __syncthreads();

    float pe0 = 0.0f, pe1 = 0.0f, pe2 = 0.0f, pe3 = 0.0f;
    float sq_local = 0.0f;
    if (k_grp == 0) {
        auto merge_acc = [](float& m_cur, float& l_cur, float& a_cur, float m_o, float l_o, float a_o) {
            const float m_new = fmaxf(m_cur, m_o);
            const float w0 = (m_cur == -INFINITY) ? 0.0f : fast_exp_f32(m_cur - m_new);
            const float w1 = (m_o == -INFINITY) ? 0.0f : fast_exp_f32(m_o - m_new);
            l_cur = l_cur * w0 + l_o * w1;
            a_cur = a_cur * w0 + a_o * w1;
            m_cur = m_new;
        };
        merge_acc(m0, l0, a0, s_part[c_tid][0], s_part[c_tid][1], s_part[c_tid][2]);
        merge_acc(m1, l1, a1, s_part[c_tid][3], s_part[c_tid][4], s_part[c_tid][5]);
        merge_acc(m2, l2, a2, s_part[c_tid][6], s_part[c_tid][7], s_part[c_tid][8]);
        merge_acc(m3, l3, a3, s_part[c_tid][9], s_part[c_tid][10], s_part[c_tid][11]);
        pe0 = __bfloat162float(__float2bfloat16_rn(a0 / l0));
        pe1 = __bfloat162float(__float2bfloat16_rn(a1 / l1));
        pe2 = __bfloat162float(__float2bfloat16_rn(a2 / l2));
        pe3 = __bfloat162float(__float2bfloat16_rn(a3 / l3));
        sq_local = pe0 * pe0 + pe1 * pe1 + pe2 * pe2 + pe3 * pe3;
    }

    const float sum_sq = cp_block_reduce_sum<8>(sq_local, reduce_smem);
    if (k_grp == 0) {
        const float rstd = rsqrtf(sum_sq * (1.0f / 512.0f) + norm_eps);
        union CpBf16x4 {
            uint2 u;
            __nv_bfloat162 v[2];
        };
        CpBf16x4 wu;
        wu.u = __ldg(reinterpret_cast<const uint2*>(comp_norm_w_ptr + col));
        const float2 wf01 = __bfloat1622float2(wu.v[0]);
        const float2 wf23 = __bfloat1622float2(wu.v[1]);

        const float n0 = __bfloat162float(__float2bfloat16_rn(pe0 * rstd * wf01.x));
        const float n1 = __bfloat162float(__float2bfloat16_rn(pe1 * rstd * wf01.y));
        const float n2 = __bfloat162float(__float2bfloat16_rn(pe2 * rstd * wf23.x));
        const float n3 = __bfloat162float(__float2bfloat16_rn(pe3 * rstd * wf23.y));

        CpBf16x4 out4;
        if (d_pair0 >= 224) {
            int64_t safe_start = blk_start;
            if (safe_start < 0) safe_start = 0;
            if (safe_start >= rope_max_len) safe_start = rope_max_len - 1;
            const int rp0 = d_pair0 - 224;
            const float4 cs4 = __ldg(reinterpret_cast<const float4*>(freqs_ri_ptr + safe_start * 64 + rp0 * 2));
            out4.v[0] = __float22bfloat162_rn(make_float2(n0 * cs4.x - n1 * cs4.y, n1 * cs4.x + n0 * cs4.y));
            out4.v[1] = __float22bfloat162_rn(make_float2(n2 * cs4.z - n3 * cs4.w, n3 * cs4.z + n2 * cs4.w));
        } else {
            out4.v[0] = __float22bfloat162_rn(make_float2(n0, n1));
            out4.v[1] = __float22bfloat162_rn(make_float2(n2, n3));
        }

        const int64_t hca_ratio = hca_tpb / hca_eb;
        const int64_t hca_ent = (blk_start % hca_tpb) / hca_ratio;
        __nv_bfloat16* hca_dst = hca_pool_bf16_ptr + hca_blk * hca_blk_stride_bf16 + hca_ent * 512 + col;
        *reinterpret_cast<uint2*>(hca_dst) = out4.u;
    }
#else
    __trap();
#endif
}

int launch_ernie55_h_comp_pool_write(
    const void* req_prefix_ptr,
    const void* req_seq_end_ptr,
    const void* comp_norm_w_ptr,
    const void* freqs_ri_ptr,
    const void* state_pool_f32_ptr,
    const void* state_bt_ptr,
    void* hca_pool_bf16_ptr,
    const void* hca_bt_ptr,
    int64_t batch_size,
    int64_t rope_max_len,
    int64_t state_bt_stride_b,
    int64_t state_mb,
    int64_t state_tpb,
    int64_t state_eb,
    int64_t state_blk_stride_f32,
    int64_t hca_bt_stride_b,
    int64_t hca_mb,
    int64_t hca_tpb,
    int64_t hca_eb,
    int64_t hca_blk_stride_bf16,
    float norm_eps,
    cudaStream_t stream) {
    if (batch_size <= 0) {
        return 0;
    }
    const auto* prefix_i32 = reinterpret_cast<const int32_t*>(req_prefix_ptr);
    const auto* seq_end_i32 = reinterpret_cast<const int32_t*>(req_seq_end_ptr);
    const auto* norm_w_bf16 = reinterpret_cast<const __nv_bfloat16*>(comp_norm_w_ptr);
    const auto* freqs_f32 = reinterpret_cast<const float*>(freqs_ri_ptr);
    const auto* st_pool_f32 = reinterpret_cast<const float*>(state_pool_f32_ptr);
    const auto* st_bt_i32 = reinterpret_cast<const int32_t*>(state_bt_ptr);
    auto* hca_pool_bf16 = reinterpret_cast<__nv_bfloat16*>(hca_pool_bf16_ptr);
    const auto* hca_bt_i32 = reinterpret_cast<const int32_t*>(hca_bt_ptr);

    _ernie55_h_comp_pool_write_256_f4_kernel<<<static_cast<unsigned int>(batch_size), 256, 0, stream>>>(
        prefix_i32, seq_end_i32, norm_w_bf16, freqs_f32, st_pool_f32, st_bt_i32,
        hca_pool_bf16, hca_bt_i32, batch_size, rope_max_len, state_bt_stride_b,
        state_mb, state_tpb, state_eb, state_blk_stride_f32, hca_bt_stride_b,
        hca_mb, hca_tpb, hca_eb, hca_blk_stride_bf16, norm_eps);
    return static_cast<int>(cudaPeekAtLastError());
}

// ============================================================================
// 8. AOT CUDA Graph Metadata Update & Padded 2D Copy (eliminates Triton JIT
//    CPU dispatch gaps before verify and draft-prefill CUDA graph replays)
// ============================================================================

struct Ernie55BtCopySlot {
    const int32_t* src_ptr;
    int32_t*       dst_ptr;
    int64_t        src_stride_b;
    int64_t        src_mb;
    int64_t        dst_stride_b;
    int64_t        dst_mb;
};

struct Ernie55BtCopyDesc {
    Ernie55BtCopySlot slots[5];
};

__global__ void _ernie55_padded_copy_2d_kernel(
    const int32_t* __restrict__ src_ptr,
    int32_t* __restrict__ dst_ptr,
    int64_t rows,
    int64_t cols,
    int64_t buf_rows,
    int64_t buf_cols,
    int64_t src_stride0,
    int64_t dst_stride0,
    bool has_src) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    const int64_t c = static_cast<int64_t>(blockIdx.y) * blockDim.x + static_cast<int64_t>(threadIdx.x);
    if (r >= buf_rows || c >= buf_cols) {
        return;
    }
    const int32_t val =
        (has_src && src_ptr != nullptr && r < rows && c < cols) ? __ldg(src_ptr + r * src_stride0 + c) : 0;
    dst_ptr[r * dst_stride0 + c] = val;
}

int launch_ernie55_padded_copy_2d(
    const void* src_ptr,
    void* dst_ptr,
    int64_t rows,
    int64_t cols,
    int64_t buf_rows,
    int64_t buf_cols,
    int64_t src_stride0,
    int64_t dst_stride0,
    bool has_src,
    cudaStream_t stream) {
    if (buf_rows <= 0 || buf_cols <= 0) {
        return 0;
    }
    const dim3 grid(static_cast<unsigned int>(buf_rows), static_cast<unsigned int>((buf_cols + 255) / 256));
    _ernie55_padded_copy_2d_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(src_ptr),
        reinterpret_cast<int32_t*>(dst_ptr),
        rows,
        cols,
        buf_rows,
        buf_cols,
        src_stride0,
        dst_stride0,
        has_src);
    return static_cast<int>(cudaPeekAtLastError());
}

__global__ void _ernie55_update_decode_graph_meta_kernel(
    const int32_t* __restrict__ lengths_dev_ptr,
    const int32_t* __restrict__ primary_bt_ptr,
    int64_t primary_bt_stride_b,
    int64_t primary_bt_mb,
    int32_t* __restrict__ positions_ptr,
    int32_t* __restrict__ doc_ids_ptr,
    int32_t* __restrict__ req_start_q_ptr,
    int32_t* __restrict__ req_len_q_ptr,
    int32_t* __restrict__ req_prefix_ptr,
    int32_t* __restrict__ req_seq_end_ptr,
    int32_t* __restrict__ h_indices_ptr,
    int32_t* __restrict__ h_topk_len_ptr,
    int32_t* __restrict__ d_remote_lens_ptr,
    int32_t* __restrict__ d_zero_offsets_ptr,
    Ernie55BtCopyDesc bt_desc,
    int64_t batch_size,
    int64_t src_bs,
    int64_t q_len,
    int64_t h_win_cap,
    int64_t h_req_kv_stride,
    int64_t h_indices_stride_t,
    int64_t k_h_pad64,
    bool is_target_verify,
    bool copy_bt,
    bool check_primary_bt_live,
    bool has_h,
    bool has_d) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const int64_t lane = static_cast<int64_t>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (b >= batch_size) {
        return;
    }

    if (copy_bt && lane < 5) {
        const Ernie55BtCopySlot& s = bt_desc.slots[lane];
        if (s.dst_mb > 0 && s.dst_ptr != nullptr) {
            for (int64_t col = tid; col < s.dst_mb; col += 128) {
                const int32_t val = (b < src_bs && col < s.src_mb && s.src_ptr != nullptr)
                                        ? __ldg(s.src_ptr + b * s.src_stride_b + col)
                                        : 0;
                s.dst_ptr[b * s.dst_stride_b + col] = val;
            }
        }
    }

    if (lane >= q_len && lane != 0) {
        return;
    }

    bool is_live = (b < src_bs);
    if (check_primary_bt_live) {
        int local_has = 0;
        if (is_live && primary_bt_mb > 0 && primary_bt_ptr != nullptr) {
            const int32_t* row_p = primary_bt_ptr + b * primary_bt_stride_b;
            for (int64_t col = tid; col < primary_bt_mb; col += 128) {
                if (__ldg(row_p + col) > 0) {
                    local_has = 1;
                    break;
                }
            }
        }
        is_live = (__syncthreads_or(local_has) != 0);
    }

    int32_t pb_raw = 0;
    int32_t lb_raw = 0;
    if (is_live && lengths_dev_ptr != nullptr) {
        const int32_t raw_v = __ldg(lengths_dev_ptr + b);
        pb_raw = is_target_verify ? raw_v : (raw_v - 1);
        lb_raw = static_cast<int32_t>(q_len);
    }
    const int32_t start_pos = is_live ? (pb_raw > 0 ? pb_raw : 0) : 0;
    const int32_t eff_len = is_live ? lb_raw : 0;
    const int32_t seq_end = is_live ? (start_pos + eff_len) : 0;
    const int32_t start_q = static_cast<int32_t>(b * q_len);

    if (lane == 0 && tid == 0) {
        req_start_q_ptr[b] = start_q;
        req_len_q_ptr[b] = eff_len;
        req_prefix_ptr[b] = start_pos;
        req_seq_end_ptr[b] = seq_end;
    }
    if (lane >= q_len) {
        return;
    }

    const int64_t t = b * q_len + lane;
    const int32_t r = static_cast<int32_t>(lane);
    const bool tok_active = is_live && (r < eff_len);
    const int32_t p = tok_active ? (start_pos + r) : 0;
    if (tid == 0) {
        positions_ptr[t] = p;
        doc_ids_ptr[t] = static_cast<int32_t>(b);
        if (has_d) {
            d_remote_lens_ptr[t] = (tok_active && p > 127) ? (p - 127) : 0;
            d_zero_offsets_ptr[t] = 0;
        }
    }

    if (has_h) {
        int32_t* row_ptr = h_indices_ptr + t * h_indices_stride_t;
        if (!tok_active) {
            if (tid == 0) {
                h_topk_len_ptr[t] = 0;
            }
            for (int64_t idx = tid; idx < k_h_pad64; idx += 128) {
                row_ptr[idx] = -1;
            }
            return;
        }
        const int32_t n_tail = start_pos < 127 ? start_pos : 127;
        const int32_t kv_pos_lo = start_pos - n_tail;
        const int32_t p_m127 = p > 127 ? (p - 127) : 0;
        const int32_t win_lo = kv_pos_lo > p_m127 ? kv_pos_lo : p_m127;
        const int32_t n_win_raw = p - win_lo + 1;
        const int32_t n_win = n_win_raw > 0 ? n_win_raw : 0;
        const int32_t req_base = static_cast<int32_t>(b * h_req_kv_stride);
        const int32_t win_kv_start = req_base + (win_lo - kv_pos_lo);
        const int32_t blk_kv_start = req_base + static_cast<int32_t>(h_win_cap);
        const int32_t max_blk_avail = static_cast<int32_t>(h_req_kv_stride - h_win_cap);
        const int32_t raw_blk = (p + 1) / 128;
        const int32_t n_blk_pos = raw_blk > 0 ? raw_blk : 0;
        const int32_t n_blk = n_blk_pos < max_blk_avail ? n_blk_pos : max_blk_avail;
        const int32_t total_valid = n_win + n_blk;
        if (tid == 0) {
            h_topk_len_ptr[t] = total_valid;
        }
        for (int64_t idx = tid; idx < k_h_pad64; idx += 128) {
            const int32_t idx32 = static_cast<int32_t>(idx);
            int32_t val = -1;
            if (idx32 < n_win) {
                val = win_kv_start + idx32;
            } else if (idx32 < total_valid) {
                val = blk_kv_start + (idx32 - n_win);
            }
            row_ptr[idx] = val;
        }
    }
}

__global__ void _ernie55_update_draft_prefill_graph_meta_kernel(
    const int32_t* __restrict__ prefix_lengths_dev_ptr,
    const int32_t* __restrict__ input_lengths_dev_ptr,
    const int32_t* __restrict__ primary_bt_ptr,
    int64_t primary_bt_stride_b,
    int64_t primary_bt_mb,
    int32_t* __restrict__ positions_ptr,
    int32_t* __restrict__ doc_ids_ptr,
    int32_t* __restrict__ req_start_q_ptr,
    int32_t* __restrict__ req_len_q_ptr,
    int32_t* __restrict__ req_prefix_ptr,
    int32_t* __restrict__ req_seq_end_ptr,
    int32_t* __restrict__ d_remote_lens_ptr,
    int32_t* __restrict__ d_zero_offsets_ptr,
    Ernie55BtCopyDesc bt_desc,
    int64_t batch_size,
    int64_t src_bs,
    int64_t q_len,
    bool has_d) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const int64_t lane = static_cast<int64_t>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (b >= batch_size) {
        return;
    }

    if (lane < 5) {
        const Ernie55BtCopySlot& s = bt_desc.slots[lane];
        if (s.dst_mb > 0 && s.dst_ptr != nullptr) {
            for (int64_t col = tid; col < s.dst_mb; col += 128) {
                const int32_t val = (b < src_bs && col < s.src_mb && s.src_ptr != nullptr)
                                        ? __ldg(s.src_ptr + b * s.src_stride_b + col)
                                        : 0;
                s.dst_ptr[b * s.dst_stride_b + col] = val;
                if (b == 0) {
                    s.dst_ptr[batch_size * s.dst_stride_b + col] = 0;
                }
            }
        }
    }

    if (lane >= q_len && lane != 0) {
        return;
    }

    if (lane == 0) {
        if (b == 0 && tid == 0) {
            req_seq_end_ptr[batch_size] = 0;
        }
        const bool in_src = b < src_bs;
        int local_has = 0;
        if (in_src && primary_bt_mb > 0 && primary_bt_ptr != nullptr) {
            const int32_t* row_p = primary_bt_ptr + b * primary_bt_stride_b;
            for (int64_t col = tid; col < primary_bt_mb; col += 128) {
                if (__ldg(row_p + col) > 0) {
                    local_has = 1;
                    break;
                }
            }
        }
        const bool is_live = in_src && (__syncthreads_or(local_has) != 0);
        if (tid == 0) {
            int32_t cu_b = 0;
            if (input_lengths_dev_ptr != nullptr) {
                for (int64_t i = 0; i < src_bs && i < b; ++i) {
                    const int32_t li = __ldg(input_lengths_dev_ptr + i);
                    if (li > 0) {
                        cu_b += li;
                    }
                }
            }
            int32_t lb_raw = 0;
            if (is_live && input_lengths_dev_ptr != nullptr) {
                const int32_t v = __ldg(input_lengths_dev_ptr + b);
                lb_raw = v > 0 ? v : 0;
            }
            const bool is_req_active = is_live && (lb_raw > 0);
            int32_t pb_raw = 0;
            if (is_req_active && prefix_lengths_dev_ptr != nullptr) {
                const int32_t v = __ldg(prefix_lengths_dev_ptr + b);
                pb_raw = v > 0 ? v : 0;
            }
            req_start_q_ptr[b] = is_req_active ? cu_b : 0;
            req_len_q_ptr[b] = is_req_active ? lb_raw : 0;
            req_prefix_ptr[b] = pb_raw;
            req_seq_end_ptr[b] = is_req_active ? (pb_raw + lb_raw) : 0;
        }
    }

    if (lane >= q_len) {
        return;
    }

    const int64_t t = b * q_len + lane;
    const int32_t t_i32 = static_cast<int32_t>(t);
    int32_t cu_scan = 0;
    int64_t owner_b = 0;
    int32_t owner_q_start = 0;
    if (input_lengths_dev_ptr != nullptr) {
        for (int64_t ob = 0; ob < src_bs; ++ob) {
            const int32_t raw_li = __ldg(input_lengths_dev_ptr + ob);
            const int32_t lb_ob = raw_li > 0 ? raw_li : 0;
            const int32_t next_cu = cu_scan + lb_ob;
            if (t_i32 >= cu_scan && t_i32 < next_cu) {
                owner_b = ob;
                owner_q_start = cu_scan;
            }
            cu_scan = next_cu;
        }
    }
    const bool in_packed = (src_bs > 0) && (t_i32 < cu_scan);
    int local_owner_has = 0;
    if (in_packed && primary_bt_mb > 0 && primary_bt_ptr != nullptr) {
        const int32_t* row_p = primary_bt_ptr + owner_b * primary_bt_stride_b;
        for (int64_t col = tid; col < primary_bt_mb; col += 128) {
            if (__ldg(row_p + col) > 0) {
                local_owner_has = 1;
                break;
            }
        }
    }
    const bool tok_active = in_packed && (__syncthreads_or(local_owner_has) != 0);
    if (tid == 0) {
        int32_t p = 0;
        int32_t doc_id = static_cast<int32_t>(batch_size);
        int32_t rem_len = 0;
        if (tok_active) {
            int32_t owner_pb = 0;
            if (prefix_lengths_dev_ptr != nullptr) {
                const int32_t raw_pb = __ldg(prefix_lengths_dev_ptr + owner_b);
                owner_pb = raw_pb > 0 ? raw_pb : 0;
            }
            p = owner_pb + (t_i32 - owner_q_start);
            doc_id = static_cast<int32_t>(owner_b);
            rem_len = p > 127 ? (p - 127) : 0;
        }
        positions_ptr[t] = p;
        doc_ids_ptr[t] = doc_id;
        if (has_d) {
            d_remote_lens_ptr[t] = rem_len;
            d_zero_offsets_ptr[t] = 0;
        }
    }
}

static Ernie55BtCopyDesc make_bt_copy_desc(
    const void* const src_bt_ptrs[5],
    void* const dst_bt_ptrs[5],
    const int64_t src_bt_stride_b[5],
    const int64_t src_bt_mb[5],
    const int64_t dst_bt_stride_b[5],
    const int64_t dst_bt_mb[5]) {
    Ernie55BtCopyDesc desc{};
    for (int i = 0; i < 5; ++i) {
        desc.slots[i].src_ptr = reinterpret_cast<const int32_t*>(src_bt_ptrs[i]);
        desc.slots[i].dst_ptr = reinterpret_cast<int32_t*>(dst_bt_ptrs[i]);
        desc.slots[i].src_stride_b = src_bt_stride_b[i];
        desc.slots[i].src_mb = src_bt_mb[i];
        desc.slots[i].dst_stride_b = dst_bt_stride_b[i];
        desc.slots[i].dst_mb = dst_bt_mb[i];
    }
    return desc;
}

int launch_ernie55_update_decode_graph_meta(
    const void* lengths_dev_ptr,
    const void* primary_bt_ptr,
    int64_t primary_bt_stride_b,
    int64_t primary_bt_mb,
    void* positions_ptr,
    void* doc_ids_ptr,
    void* req_start_q_ptr,
    void* req_len_q_ptr,
    void* req_prefix_ptr,
    void* req_seq_end_ptr,
    void* h_indices_ptr,
    void* h_topk_len_ptr,
    void* d_remote_lens_ptr,
    void* d_zero_offsets_ptr,
    const void* const src_bt_ptrs[5],
    void* const dst_bt_ptrs[5],
    const int64_t src_bt_stride_b[5],
    const int64_t src_bt_mb[5],
    const int64_t dst_bt_stride_b[5],
    const int64_t dst_bt_mb[5],
    int64_t batch_size,
    int64_t src_bs,
    int64_t q_len,
    int64_t h_win_cap,
    int64_t h_req_kv_stride,
    int64_t h_indices_stride_t,
    int64_t k_h_pad64,
    bool is_target_verify,
    bool copy_bt,
    bool check_primary_bt_live,
    bool has_h,
    bool has_d,
    cudaStream_t stream) {
    if (batch_size <= 0) {
        return 0;
    }
    const int64_t lanes = q_len > 5 ? q_len : 5;
    const dim3 grid(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(lanes));
    const Ernie55BtCopyDesc desc = make_bt_copy_desc(
        src_bt_ptrs, dst_bt_ptrs, src_bt_stride_b, src_bt_mb, dst_bt_stride_b, dst_bt_mb);
    _ernie55_update_decode_graph_meta_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const int32_t*>(lengths_dev_ptr),
        reinterpret_cast<const int32_t*>(primary_bt_ptr),
        primary_bt_stride_b,
        primary_bt_mb,
        reinterpret_cast<int32_t*>(positions_ptr),
        reinterpret_cast<int32_t*>(doc_ids_ptr),
        reinterpret_cast<int32_t*>(req_start_q_ptr),
        reinterpret_cast<int32_t*>(req_len_q_ptr),
        reinterpret_cast<int32_t*>(req_prefix_ptr),
        reinterpret_cast<int32_t*>(req_seq_end_ptr),
        reinterpret_cast<int32_t*>(h_indices_ptr),
        reinterpret_cast<int32_t*>(h_topk_len_ptr),
        reinterpret_cast<int32_t*>(d_remote_lens_ptr),
        reinterpret_cast<int32_t*>(d_zero_offsets_ptr),
        desc,
        batch_size,
        src_bs,
        q_len,
        h_win_cap,
        h_req_kv_stride,
        h_indices_stride_t,
        k_h_pad64,
        is_target_verify,
        copy_bt,
        check_primary_bt_live,
        has_h,
        has_d);
    return static_cast<int>(cudaPeekAtLastError());
}

int launch_ernie55_update_draft_prefill_graph_meta(
    const void* prefix_lengths_dev_ptr,
    const void* input_lengths_dev_ptr,
    const void* primary_bt_ptr,
    int64_t primary_bt_stride_b,
    int64_t primary_bt_mb,
    void* positions_ptr,
    void* doc_ids_ptr,
    void* req_start_q_ptr,
    void* req_len_q_ptr,
    void* req_prefix_ptr,
    void* req_seq_end_ptr,
    void* d_remote_lens_ptr,
    void* d_zero_offsets_ptr,
    const void* const src_bt_ptrs[5],
    void* const dst_bt_ptrs[5],
    const int64_t src_bt_stride_b[5],
    const int64_t src_bt_mb[5],
    const int64_t dst_bt_stride_b[5],
    const int64_t dst_bt_mb[5],
    int64_t batch_size,
    int64_t src_bs,
    int64_t q_len,
    bool has_d,
    cudaStream_t stream) {
    if (batch_size <= 0) {
        return 0;
    }
    const int64_t lanes = q_len > 5 ? q_len : 5;
    const dim3 grid(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(lanes));
    const Ernie55BtCopyDesc desc = make_bt_copy_desc(
        src_bt_ptrs, dst_bt_ptrs, src_bt_stride_b, src_bt_mb, dst_bt_stride_b, dst_bt_mb);
    _ernie55_update_draft_prefill_graph_meta_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const int32_t*>(prefix_lengths_dev_ptr),
        reinterpret_cast<const int32_t*>(input_lengths_dev_ptr),
        reinterpret_cast<const int32_t*>(primary_bt_ptr),
        primary_bt_stride_b,
        primary_bt_mb,
        reinterpret_cast<int32_t*>(positions_ptr),
        reinterpret_cast<int32_t*>(doc_ids_ptr),
        reinterpret_cast<int32_t*>(req_start_q_ptr),
        reinterpret_cast<int32_t*>(req_len_q_ptr),
        reinterpret_cast<int32_t*>(req_prefix_ptr),
        reinterpret_cast<int32_t*>(req_seq_end_ptr),
        reinterpret_cast<int32_t*>(d_remote_lens_ptr),
        reinterpret_cast<int32_t*>(d_zero_offsets_ptr),
        desc,
        batch_size,
        src_bs,
        q_len,
        has_d);
    return static_cast<int>(cudaPeekAtLastError());
}

namespace {

template <bool KV_W_IS_FP32, bool COMP_RAW_IS_FP32, bool HAS_COMP, bool EMIT_STATE_OUT, bool WRITE_POOLS_DIRECT>
__global__ __launch_bounds__(128, 4) void _ernie55_h_kv_state_write_kernel(
    const __nv_bfloat16* __restrict__ kv_raw,
    const void* __restrict__ kv_norm_w,
    const void* __restrict__ comp_raw,
    const float* __restrict__ comp_ape_f32,
    const int* __restrict__ pos_ids,
    const int* __restrict__ doc_ids,
    const int* __restrict__ req_seq_end,
    const float* __restrict__ freqs_ri,
    __nv_bfloat16* __restrict__ kv_rot_out,
    float* __restrict__ state_out,
    __nv_bfloat16* __restrict__ swa_pool_bf16,
    const int* __restrict__ swa_bt,
    float* __restrict__ state_pool_f32,
    const int* __restrict__ state_bt,
    int          num_tokens,
    int          num_docs,
    int64_t      kv_raw_s0,
    int64_t      comp_raw_s0,
    int64_t      kv_rot_s0,
    int64_t      state_out_s0,
    int64_t      freqs_s0,
    int          rope_max_len,
    int64_t      swa_bt_s0,
    int          swa_mb,
    int          swa_tpb,
    int          swa_eb,
    int64_t      swa_blk_stride_bf16,
    int64_t      state_bt_s0,
    int          state_mb,
    int          state_tpb,
    int          state_eb,
    int64_t      state_blk_stride_f32,
    float        norm_eps) {
    const int64_t pid_t = static_cast<int64_t>(blockIdx.x);
    if (pid_t >= static_cast<int64_t>(num_tokens)) {
        return;
    }
    const int tid  = threadIdx.x;  // 0..127, each thread handles 4 dims [tid*4 .. tid*4+3]
    const int d0   = tid * 4;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    // Overlap metadata & pool block lookup on tid==0 with kv_raw/kv_norm_w loads & RMSNorm.
    __shared__ float   s_warp_sum[4];
    __shared__ int     s_pos;
    __shared__ int64_t s_swa_off;
    __shared__ int64_t s_st_off;
    if (tid == 0) {
        const int p_raw = pos_ids[pid_t];
        s_pos           = p_raw;
        int64_t swa_off = -1;
        int64_t st_off  = -1;
        if constexpr (WRITE_POOLS_DIRECT) {
            if (p_raw >= 0) {
                const int doc_id = doc_ids[pid_t];
                if (doc_id >= 0 && doc_id < num_docs) {
                    const int seq_end = req_seq_end[doc_id];
                    if (seq_end > 0 && p_raw < seq_end) {
                        const uint32_t pu      = static_cast<uint32_t>(p_raw);
                        const uint32_t swa_col = pu / static_cast<uint32_t>(swa_tpb);
                        if (swa_col < static_cast<uint32_t>(swa_mb)) {
                            const int64_t swa_blk =
                                static_cast<int64_t>(swa_bt[static_cast<int64_t>(doc_id) * swa_bt_s0 + swa_col]);
                            if (swa_blk > 0) {
                                const uint32_t swa_ent = pu % static_cast<uint32_t>(swa_eb);
                                swa_off                = swa_blk * swa_blk_stride_bf16 +
                                          static_cast<int64_t>(swa_ent) * 512;
                            }
                        }
                        if constexpr (HAS_COMP) {
                            if (state_mb > 0) {
                                const uint32_t st_col =
                                    (pu / static_cast<uint32_t>(state_tpb)) % static_cast<uint32_t>(state_mb);
                                const int64_t st_blk = static_cast<int64_t>(
                                    state_bt[static_cast<int64_t>(doc_id) * state_bt_s0 + st_col]);
                                if (st_blk > 0) {
                                    const uint32_t st_ent = pu % static_cast<uint32_t>(state_eb);
                                    st_off                = st_blk * state_blk_stride_f32 +
                                             static_cast<int64_t>(st_ent) * 1024;
                                }
                            }
                        }
                    }
                }
            }
        }
        s_swa_off = swa_off;
        s_st_off  = st_off;
    }

    const uint2          raw_u2 = *reinterpret_cast<const uint2*>(kv_raw + pid_t * kv_raw_s0 + d0);
    const __nv_bfloat16* raw_bf = reinterpret_cast<const __nv_bfloat16*>(&raw_u2);

    float w[4];
    if constexpr (KV_W_IS_FP32) {
        const float4 wf = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(kv_norm_w) + d0);
        w[0] = wf.x; w[1] = wf.y; w[2] = wf.z; w[3] = wf.w;
    } else {
        const uint2          wu2  = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(kv_norm_w) + d0);
        const __nv_bfloat16* w_bf = reinterpret_cast<const __nv_bfloat16*>(&wu2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = __bfloat162float(w_bf[i]);
        }
    }

    float x[4];
    float sq_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v = __bfloat162float(raw_bf[i]);
        x[i]          = v;
        sq_sum += v * v;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq_sum += __shfl_xor_sync(0xFFFFFFFFu, sq_sum, offset);
    }
    if (lane == 0) {
        s_warp_sum[wid] = sq_sum;
    }
    __syncthreads();

    const float total_sq = s_warp_sum[0] + s_warp_sum[1] + s_warp_sum[2] + s_warp_sum[3];
    const float rstd     = rsqrtf(total_sq * (1.0f / 512.0f) + norm_eps);

    __nv_bfloat16 out_bf[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out_bf[i] = __float2bfloat16((x[i] * rstd) * w[i]);
    }

    const int p = s_pos;
    if (tid >= 112) {
        const int64_t safe_p = p < 0 ? 0 : (p >= rope_max_len ? static_cast<int64_t>(rope_max_len) - 1 : p);
        const float4  f4     = *reinterpret_cast<const float4*>(freqs_ri + safe_p * freqs_s0 + (tid - 112) * 4);
        const float   e0     = __bfloat162float(out_bf[0]);
        const float   o0     = __bfloat162float(out_bf[1]);
        const float   e1     = __bfloat162float(out_bf[2]);
        const float   o1     = __bfloat162float(out_bf[3]);
        out_bf[0]            = __float2bfloat16(e0 * f4.x - o0 * f4.y);
        out_bf[1]            = __float2bfloat16(o0 * f4.x + e0 * f4.y);
        out_bf[2]            = __float2bfloat16(e1 * f4.z - o1 * f4.w);
        out_bf[3]            = __float2bfloat16(o1 * f4.z + e1 * f4.w);
    }

    const uint2 rot_u2 = *reinterpret_cast<const uint2*>(out_bf);
    *reinterpret_cast<uint2*>(kv_rot_out + pid_t * kv_rot_s0 + d0) = rot_u2;

    if constexpr (WRITE_POOLS_DIRECT) {
        const int64_t swa_off = s_swa_off;
        if (swa_off >= 0) {
            *reinterpret_cast<uint2*>(swa_pool_bf16 + swa_off + d0) = rot_u2;
        }
    }

    if constexpr (HAS_COMP) {
        float c_val[4];
        float c_score[4];
        if constexpr (COMP_RAW_IS_FP32) {
            const float* c_base = reinterpret_cast<const float*>(comp_raw) + pid_t * comp_raw_s0 + d0;
            const float4 cv     = *reinterpret_cast<const float4*>(c_base);
            const float4 cg     = *reinterpret_cast<const float4*>(c_base + 512);
            c_val[0] = cv.x; c_val[1] = cv.y; c_val[2] = cv.z; c_val[3] = cv.w;
            c_score[0] = cg.x; c_score[1] = cg.y; c_score[2] = cg.z; c_score[3] = cg.w;
        } else {
            const __nv_bfloat16* c_base = reinterpret_cast<const __nv_bfloat16*>(comp_raw) + pid_t * comp_raw_s0 + d0;
            const uint2          cvu2   = *reinterpret_cast<const uint2*>(c_base);
            const uint2          cgu2   = *reinterpret_cast<const uint2*>(c_base + 512);
            const __nv_bfloat16* cvbf   = reinterpret_cast<const __nv_bfloat16*>(&cvu2);
            const __nv_bfloat16* cgbf   = reinterpret_cast<const __nv_bfloat16*>(&cgu2);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                c_val[i]   = __bfloat162float(cvbf[i]);
                c_score[i] = __bfloat162float(cgbf[i]);
            }
        }
        const int64_t ape_idx = (p > 0 ? p : 0) & 127;
        const float4  af      = *reinterpret_cast<const float4*>(comp_ape_f32 + ape_idx * 512 + d0);
        const float4  v4      = make_float4(c_val[0], c_val[1], c_val[2], c_val[3]);
        const float4  s4      = make_float4(c_score[0] + af.x, c_score[1] + af.y, c_score[2] + af.z, c_score[3] + af.w);

        if constexpr (EMIT_STATE_OUT) {
            float* st_dst                     = state_out + pid_t * state_out_s0 + d0;
            *reinterpret_cast<float4*>(st_dst)       = v4;
            *reinterpret_cast<float4*>(st_dst + 512) = s4;
        }
        if constexpr (WRITE_POOLS_DIRECT) {
            const int64_t st_off = s_st_off;
            if (st_off >= 0) {
                float* st_dst                     = state_pool_f32 + st_off + d0;
                *reinterpret_cast<float4*>(st_dst)       = v4;
                *reinterpret_cast<float4*>(st_dst + 512) = s4;
            }
        }
    }
}

template <int ROWS_PER_CTA, int WARPS_PER_CTA, bool HAS_COMP, bool IS_FIXED_STRIDE>
__global__ __launch_bounds__(WARPS_PER_CTA * 32) void _ernie55_h_kv_gather_kernel(
    const __nv_bfloat16* __restrict__ swa_pool_bf16,
    const int* __restrict__ swa_bt,
    const __nv_bfloat16* __restrict__ hca_pool_bf16,
    const int* __restrict__ hca_bt,
    const __nv_bfloat16* __restrict__ kv_write_src,
    const int* __restrict__ req_start_q,
    const int* __restrict__ req_len_q,
    const int* __restrict__ req_prefix,
    const int* __restrict__ req_seq_end,
    const int* __restrict__ req_h_tok_base,
    const int* __restrict__ req_h_blk_base,
    __nv_bfloat16* __restrict__ kv_tbl,
    int     batch_size,
    int     max_rows,
    int64_t kv_src_s0,
    int64_t kv_tbl_s0,
    int64_t swa_bt_s0,
    int     swa_mb,
    int     swa_tpb,
    int     swa_eb,
    int64_t swa_blk_stride_bf16,
    int64_t hca_bt_s0,
    int     hca_mb,
    int     hca_tpb,
    int     hca_eb,
    int64_t hca_blk_stride_bf16,
    int     h_win_cap,
    int     h_req_kv_stride) {
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    if (b >= static_cast<int64_t>(batch_size)) {
        return;
    }
    const int64_t r0 = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA;
    if (r0 >= static_cast<int64_t>(max_rows)) {
        return;
    }
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    int64_t seq_end = 0;
    if (lane == 0) {
        seq_end = static_cast<int64_t>(req_seq_end[b]);
    }
    seq_end = __shfl_sync(0xFFFFFFFFu, seq_end, 0);
    if (seq_end <= 0) {
        return;
    }

    int64_t len_q = 0, p_start = 0, start_q = 0, tok_base = 0, blk_base = 0;
    if (lane == 0) {
        len_q   = static_cast<int64_t>(req_len_q[b]);
        p_start = static_cast<int64_t>(req_prefix[b]);
        start_q = static_cast<int64_t>(req_start_q[b]);
        if constexpr (IS_FIXED_STRIDE) {
            tok_base = b * static_cast<int64_t>(h_req_kv_stride);
            blk_base = tok_base + static_cast<int64_t>(h_win_cap);
        } else {
            tok_base = static_cast<int64_t>(req_h_tok_base[b]);
            blk_base = static_cast<int64_t>(req_h_blk_base[b]);
        }
    }
    len_q    = __shfl_sync(0xFFFFFFFFu, len_q, 0);
    p_start  = __shfl_sync(0xFFFFFFFFu, p_start, 0);
    start_q  = __shfl_sync(0xFFFFFFFFu, start_q, 0);
    tok_base = __shfl_sync(0xFFFFFFFFu, tok_base, 0);
    blk_base = __shfl_sync(0xFFFFFFFFu, blk_base, 0);

    const int64_t n_tail = p_start < 127 ? p_start : 127;
    const int64_t n_tok  = n_tail + len_q;
    int64_t       n_blk  = 0;
    if constexpr (HAS_COMP) {
        n_blk = seq_end / 128;
        if constexpr (IS_FIXED_STRIDE) {
            const int64_t max_blk_avail = static_cast<int64_t>(h_req_kv_stride - h_win_cap);
            if (n_blk > max_blk_avail) {
                n_blk = max_blk_avail;
            }
        }
    }
    const int64_t total_r = n_tok + n_blk;
    if (r0 >= total_r) {
        return;
    }

    const int d_lo = lane * 8;
    const int d_hi = d_lo + 256;
    const int64_t hca_ratio = HAS_COMP ? (hca_tpb / hca_eb) : 1;

#pragma unroll
    for (int dr = warp_id; dr < ROWS_PER_CTA; dr += WARPS_PER_CTA) {
        const int64_t r = r0 + dr;
        if (r >= total_r || r >= static_cast<int64_t>(max_rows)) {
            break;
        }
        const __nv_bfloat16* src_p = nullptr;
        int64_t              dst_r = tok_base + r;
        if (r < n_tail) {
            const int64_t pos_s = (p_start - n_tail) + r;
            if (pos_s >= 0) {
                const int64_t col = pos_s / swa_tpb;
                int64_t       blk = 0;
                if (lane == 0 && col >= 0 && col < swa_mb) {
                    blk = static_cast<int64_t>(swa_bt[b * swa_bt_s0 + col]);
                }
                blk = __shfl_sync(0xFFFFFFFFu, blk, 0);
                if (blk > 0) {
                    const int64_t ent = pos_s % swa_eb;
                    src_p             = swa_pool_bf16 + blk * swa_blk_stride_bf16 + ent * 512;
                }
            }
        } else if (r < n_tok) {
            src_p = kv_write_src + (start_q + (r - n_tail)) * kv_src_s0;
        } else if constexpr (HAS_COMP) {
            const int64_t j       = r - n_tok;
            dst_r                 = blk_base + j;
            const int64_t blk_pos = j * 128;
            const int64_t col     = blk_pos / hca_tpb;
            int64_t       blk     = 0;
            if (lane == 0 && col >= 0 && col < hca_mb) {
                blk = static_cast<int64_t>(hca_bt[b * hca_bt_s0 + col]);
            }
            blk = __shfl_sync(0xFFFFFFFFu, blk, 0);
            if (blk > 0) {
                const int64_t ent = (blk_pos % hca_tpb) / hca_ratio;
                src_p             = hca_pool_bf16 + blk * hca_blk_stride_bf16 + ent * 512;
            }
        }
        const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
        const uint4 v0      = src_p != nullptr ? *reinterpret_cast<const uint4*>(src_p + d_lo) : zero_u4;
        const uint4 v1      = src_p != nullptr ? *reinterpret_cast<const uint4*>(src_p + d_hi) : zero_u4;
        __nv_bfloat16* dst_p = kv_tbl + dst_r * kv_tbl_s0;
        *reinterpret_cast<uint4*>(dst_p + d_lo) = v0;
        *reinterpret_cast<uint4*>(dst_p + d_hi) = v1;
    }
}

}  // namespace

int launch_ernie55_h_kv_state_write(
    const void*  kv_raw,
    const void*  kv_norm_w,
    const void*  comp_raw,
    const void*  comp_ape_f32,
    const int*   pos_ids,
    const int*   doc_ids,
    const int*   req_seq_end,
    const float* freqs_ri,
    void*        kv_rot_out,
    float*       state_out,
    void*        swa_pool_bf16,
    const int*   swa_bt,
    float*       state_pool_f32,
    const int*   state_bt,
    int          num_tokens,
    int          num_docs,
    int64_t      kv_raw_s0,
    int64_t      comp_raw_s0,
    int64_t      kv_rot_s0,
    int64_t      state_out_s0,
    int64_t      freqs_s0,
    int          rope_max_len,
    int64_t      swa_bt_s0,
    int          swa_mb,
    int          swa_tpb,
    int          swa_eb,
    int64_t      swa_blk_stride_bf16,
    int64_t      state_bt_s0,
    int          state_mb,
    int          state_tpb,
    int          state_eb,
    int64_t      state_blk_stride_f32,
    float        norm_eps,
    bool         kv_norm_w_is_fp32,
    bool         comp_raw_is_fp32,
    bool         has_comp,
    bool         emit_state_out,
    bool         write_pools_direct,
    cudaStream_t stream) {
    if (num_tokens <= 0) {
        return 0;
    }
    auto dispatch_mode = [&](auto tag_kw, auto tag_cw, auto tag_hc, auto tag_em, auto tag_wp) {
        constexpr bool KW = decltype(tag_kw)::value;
        constexpr bool CW = decltype(tag_cw)::value;
        constexpr bool HC = decltype(tag_hc)::value;
        constexpr bool EM = decltype(tag_em)::value;
        constexpr bool WP = decltype(tag_wp)::value;
        _ernie55_h_kv_state_write_kernel<KW, CW, HC, EM, WP>
            <<<static_cast<unsigned int>(num_tokens), 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(kv_raw),
                kv_norm_w,
                comp_raw,
                reinterpret_cast<const float*>(comp_ape_f32),
                pos_ids,
                doc_ids,
                req_seq_end,
                freqs_ri,
                reinterpret_cast<__nv_bfloat16*>(kv_rot_out),
                state_out,
                reinterpret_cast<__nv_bfloat16*>(swa_pool_bf16),
                swa_bt,
                state_pool_f32,
                state_bt,
                num_tokens,
                num_docs,
                kv_raw_s0,
                comp_raw_s0,
                kv_rot_s0,
                state_out_s0,
                freqs_s0,
                rope_max_len,
                swa_bt_s0,
                swa_mb,
                swa_tpb,
                swa_eb,
                swa_blk_stride_bf16,
                state_bt_s0,
                state_mb,
                state_tpb,
                state_eb,
                state_blk_stride_f32,
                norm_eps);
    };
    auto dispatch_flags = [&](auto tag_kw, auto tag_cw) {
        if (has_comp) {
            if (emit_state_out) {
                if (write_pools_direct) {
                    dispatch_mode(tag_kw, tag_cw, std::true_type{}, std::true_type{}, std::true_type{});
                } else {
                    dispatch_mode(tag_kw, tag_cw, std::true_type{}, std::true_type{}, std::false_type{});
                }
            } else {
                if (write_pools_direct) {
                    dispatch_mode(tag_kw, tag_cw, std::true_type{}, std::false_type{}, std::true_type{});
                } else {
                    dispatch_mode(tag_kw, tag_cw, std::true_type{}, std::false_type{}, std::false_type{});
                }
            }
        } else {
            if (write_pools_direct) {
                dispatch_mode(tag_kw, tag_cw, std::false_type{}, std::false_type{}, std::true_type{});
            } else {
                dispatch_mode(tag_kw, tag_cw, std::false_type{}, std::false_type{}, std::false_type{});
            }
        }
    };
    if (kv_norm_w_is_fp32) {
        if (has_comp && comp_raw_is_fp32) {
            dispatch_flags(std::true_type{}, std::true_type{});
        } else {
            dispatch_flags(std::true_type{}, std::false_type{});
        }
    } else {
        if (has_comp && comp_raw_is_fp32) {
            dispatch_flags(std::false_type{}, std::true_type{});
        } else {
            dispatch_flags(std::false_type{}, std::false_type{});
        }
    }
    return static_cast<int>(cudaPeekAtLastError());
}

int launch_ernie55_h_kv_gather(
    const void*  swa_pool_bf16,
    const int*   swa_bt,
    const void*  hca_pool_bf16,
    const int*   hca_bt,
    const void*  kv_write_src,
    const int*   req_start_q,
    const int*   req_len_q,
    const int*   req_prefix,
    const int*   req_seq_end,
    const int*   req_h_tok_base,
    const int*   req_h_blk_base,
    void*        kv_tbl,
    int          batch_size,
    int          max_rows,
    int64_t      kv_src_s0,
    int64_t      kv_tbl_s0,
    int64_t      swa_bt_s0,
    int          swa_mb,
    int          swa_tpb,
    int          swa_eb,
    int64_t      swa_blk_stride_bf16,
    int64_t      hca_bt_s0,
    int          hca_mb,
    int          hca_tpb,
    int          hca_eb,
    int64_t      hca_blk_stride_bf16,
    int          h_win_cap,
    int          h_req_kv_stride,
    bool         has_comp,
    bool         is_fixed_stride,
    cudaStream_t stream) {
    if (batch_size <= 0 || max_rows <= 0) {
        return 0;
    }
    int dev      = 0;
    int sm_count = 128;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        int val = 0;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && val > 0) {
            sm_count = val;
        }
    }
    const int64_t total_work    = static_cast<int64_t>(batch_size) * static_cast<int64_t>(max_rows);
    const bool    use_four_rows = total_work > static_cast<int64_t>(sm_count) * 4;

    auto dispatch = [&](auto tag_r, auto tag_w, auto tag_hc, auto tag_fs) {
        constexpr int  RPC   = decltype(tag_r)::value;
        constexpr int  WARPS = decltype(tag_w)::value;
        constexpr bool HC    = decltype(tag_hc)::value;
        constexpr bool FS    = decltype(tag_fs)::value;
        const int64_t  gx    = (static_cast<int64_t>(max_rows) + RPC - 1) / RPC;
        const dim3     grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(batch_size));
        _ernie55_h_kv_gather_kernel<RPC, WARPS, HC, FS><<<grid, WARPS * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(swa_pool_bf16),
            swa_bt,
            reinterpret_cast<const __nv_bfloat16*>(hca_pool_bf16),
            hca_bt,
            reinterpret_cast<const __nv_bfloat16*>(kv_write_src),
            req_start_q,
            req_len_q,
            req_prefix,
            req_seq_end,
            req_h_tok_base,
            req_h_blk_base,
            reinterpret_cast<__nv_bfloat16*>(kv_tbl),
            batch_size,
            max_rows,
            kv_src_s0,
            kv_tbl_s0,
            swa_bt_s0,
            swa_mb,
            swa_tpb,
            swa_eb,
            swa_blk_stride_bf16,
            hca_bt_s0,
            hca_mb,
            hca_tpb,
            hca_eb,
            hca_blk_stride_bf16,
            h_win_cap,
            h_req_kv_stride);
    };

    if (use_four_rows) {
        if (has_comp) {
            if (is_fixed_stride) dispatch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::true_type{});
            else                 dispatch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::false_type{});
        } else {
            if (is_fixed_stride) dispatch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::false_type{}, std::true_type{});
            else                 dispatch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (has_comp) {
            if (is_fixed_stride) dispatch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::true_type{}, std::true_type{});
            else                 dispatch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::true_type{}, std::false_type{});
        } else {
            if (is_fixed_stride) dispatch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::false_type{}, std::true_type{});
            else                 dispatch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::false_type{}, std::false_type{});
        }
    }
    return static_cast<int>(cudaPeekAtLastError());
}

}  // namespace rtp_llm
