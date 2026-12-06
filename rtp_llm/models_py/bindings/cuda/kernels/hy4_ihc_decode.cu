#include "rtp_llm/models_py/bindings/cuda/kernels/hy4_ihc_decode.h"

#if defined(RTP_HY4_CUDA_ENABLED) && !defined(USE_ROCM) && !defined(USE_PPU)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <type_traits>

namespace torch_ext {
namespace {

constexpr int kC = 3072;
constexpr int kN = 4;
constexpr int kNC = kN * kC;  // 12288
constexpr int kQuantGroup = 128;
constexpr int kQuantGroups = kC / kQuantGroup;  // 24
constexpr int kPackGroups = kQuantGroups / 4;   // 6

struct alignas(16) Bf16x8 {
    __nv_bfloat16 v[8];
};

struct alignas(8) Fp8x8 {
    uint8_t v[8];
};

__device__ __forceinline__ Bf16x8 load_bf16x8(const __nv_bfloat16* ptr) {
    Bf16x8 res;
    *reinterpret_cast<uint4*>(&res) = *reinterpret_cast<const uint4*>(ptr);
    return res;
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const Bf16x8& val) {
    *reinterpret_cast<uint4*>(ptr) = *reinterpret_cast<const uint4*>(&val);
}

__device__ __forceinline__ void store_fp8x8(uint8_t* ptr, const Fp8x8& val) {
    *reinterpret_cast<uint2*>(ptr) = *reinterpret_cast<const uint2*>(&val);
}

template <typename WType>
__device__ __forceinline__ void load_weight8(const WType* p, float out[8]) {
    if constexpr (sizeof(WType) == 2) {
        Bf16x8 b = load_bf16x8(reinterpret_cast<const __nv_bfloat16*>(p));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = __bfloat162float(b.v[i]);
        }
    } else {
        const float4 f0 = *reinterpret_cast<const float4*>(p);
        const float4 f1 = *reinterpret_cast<const float4*>(p + 4);
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f0.z;
        out[3] = f0.w;
        out[4] = f1.x;
        out[5] = f1.y;
        out[6] = f1.z;
        out[7] = f1.w;
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_max16(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <int OP_MODE, bool HAS_POST_W, typename PostWType>
__device__ __forceinline__ Bf16x8 compute_stream_y8(
    const __nv_bfloat16* __restrict__ aux,
    const __nv_bfloat16* __restrict__ res_ptr,
    const PostWType* __restrict__ post_w,
    int64_t t,
    int     m,
    int     c_off,
    float   pm,
    float   inv_raw) {
    const int64_t r_off = t * kNC + static_cast<int64_t>(m) * kC + c_off;
    if constexpr (OP_MODE == 0) {
        return load_bf16x8(res_ptr + r_off);
    } else if constexpr (OP_MODE == 1) {
        Bf16x8 res_v = load_bf16x8(res_ptr + r_off);
        Bf16x8 aux_v = load_bf16x8(aux + t * kC + c_off);
        Bf16x8 out;
        if constexpr (HAS_POST_W) {
            float pw[8];
            load_weight8(post_w + c_off, pw);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float sub_f = __bfloat162float(
                    __float2bfloat16(__bfloat162float(aux_v.v[i]) * inv_raw * pw[i]));
                out.v[i] = __float2bfloat16(
                    __fadd_rn(__fmul_rn(pm, sub_f), __bfloat162float(res_v.v[i])));
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                out.v[i] = __float2bfloat16(
                    __fadd_rn(__fmul_rn(pm, __bfloat162float(aux_v.v[i])),
                              __bfloat162float(res_v.v[i])));
            }
        }
        return out;
    } else if constexpr (OP_MODE == 2) {
        Bf16x8 res_v = load_bf16x8(res_ptr + r_off);
        Bf16x8 del_v = load_bf16x8(aux + r_off);
        Bf16x8 out;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out.v[i] = __float2bfloat16(
                __fadd_rn(__bfloat162float(res_v.v[i]), __bfloat162float(del_v.v[i])));
        }
        return out;
    } else {
        return load_bf16x8(aux + t * kC + c_off);
    }
}

inline bool ihc_device_supports_pdl(int device) {
    static int cached[64];
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        for (int& v : cached) {
            v = -1;
        }
    });
    if (device >= 0 && device < 64 && cached[device] >= 0) {
        return cached[device] != 0;
    }
    cudaDeviceProp prop{};
    const bool ok = (cudaGetDeviceProperties(&prop, device) == cudaSuccess) && (prop.major >= 9);
    if (device >= 0 && device < 64) {
        cached[device] = ok ? 1 : 0;
    }
    return ok;
}

__device__ __forceinline__ void pdl_wait_dep() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger_dep() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <typename KernelFn, typename Params>
inline void launch_ihc_kernel(
    KernelFn kernel, dim3 grid, dim3 block, cudaStream_t stream, bool use_pdl, const Params& params) {
    if (!use_pdl) {
        kernel<<<grid, block, 0, stream>>>(params);
    } else {
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = block;
        config.dynamicSmemBytes = 0;
        config.stream = stream;
        cudaLaunchAttribute attrs[1]{};
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        config.attrs = attrs;
        config.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, params));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool QUANT_UE8M0>
__device__ __forceinline__ void emit_hidden_and_ue8m0(
    const float* __restrict__ mv_arr,
    int                       c_off,
    float                     inv_rms,
    const float* __restrict__ g_w,
    __nv_bfloat16* __restrict__ hidden_out,
    uint8_t* __restrict__ q_fp8,
    uint8_t* __restrict__ s_exp,
    int                       local_group_idx,
    int64_t                   t,
    int                       tid) {
    Bf16x8 hb;
    float yf[8];
    float local_absmax = 1e-4f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        hb.v[i] = __float2bfloat16(mv_arr[i] * inv_rms * g_w[i]);
        if constexpr (QUANT_UE8M0) {
            yf[i] = __bfloat162float(hb.v[i]);
            local_absmax = fmaxf(local_absmax, fabsf(yf[i]));
        }
    }
    store_bf16x8(hidden_out + t * kC + c_off, hb);

    if constexpr (QUANT_UE8M0) {
        const float am = halfwarp_reduce_max16(local_absmax);
        const uint32_t bits = __float_as_uint(am / 448.0f);
        const uint32_t exp_val =
            ((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u);
        const float scale_f = __uint_as_float(exp_val << 23);
        Fp8x8 qp;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float clamped = fminf(fmaxf(yf[i] / scale_f, -448.0f), 448.0f);
            __nv_fp8_e4m3 qv(clamped);
            qp.v[i] = qv.__x;
        }
        store_fp8x8(q_fp8 + t * kC + c_off, qp);
        if ((tid & 15) == 0) {
            s_exp[local_group_idx] = static_cast<uint8_t>(exp_val & 0xFFu);
        }
    }
}

template <int OUT_ROWS>
struct SingleCtaParams {
    const __nv_bfloat16* __restrict__ aux;
    __nv_bfloat16* __restrict__ res;
    const float* __restrict__ post_prev;
    const void* __restrict__ post_w;
    const float* __restrict__ fn;
    const float* __restrict__ scale;
    const float* __restrict__ base;
    const void* __restrict__ gamma;
    float* __restrict__ post_out;
    __nv_bfloat16* __restrict__ hidden_out;
    uint8_t* __restrict__ q_fp8;
    int32_t* __restrict__ q_s;
    int64_t tokens;
    int64_t aligned_m;
    float post_eps;
    float magnitude;
    float norm_eps;
    float hc_eps;
    float rms_eps;
};

// =========================================================================
// Single-CTA kernel (K_TOK=1 or K_TOK=2 tokens/CTA, PDL, zero workspace)
// 384 threads = 12 warps; each thread owns 8 contiguous C elements.
// =========================================================================
template <
    int  OP_MODE,
    int  OUT_ROWS,
    bool HAS_POST_W,
    bool POST_W_BF16,
    bool GAMMA_BF16,
    bool QUANT_UE8M0,
    int  K_TOK>
__global__ __launch_bounds__(384, 2) void hy4_ihc_single_cta_kernel(
    const __grid_constant__ SingleCtaParams<OUT_ROWS> params) {
    using PostWType = std::conditional_t<POST_W_BF16, __nv_bfloat16, float>;
    using GammaType = std::conditional_t<GAMMA_BF16, __nv_bfloat16, float>;

    const int64_t t_base = static_cast<int64_t>(blockIdx.x) * K_TOK;
    if (t_base >= params.tokens) {
        return;
    }
    bool valid[K_TOK];
#pragma unroll
    for (int k = 0; k < K_TOK; ++k) {
        valid[k] = (t_base + k) < params.tokens;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c_off = tid * 8;

    __shared__ float s_warp_red[K_TOK][12][OUT_ROWS + 1];
    __shared__ float s_scalar[K_TOK][OUT_ROWS + 2];  // [0..3]=pre, [4]=inv_raw, [5]=inv_final
    __shared__ uint8_t s_exp[K_TOK][kQuantGroups];

    [[maybe_unused]] const auto* post_w = static_cast<const PostWType*>(params.post_w);
    const auto* gamma = static_cast<const GammaType*>(params.gamma);

    [[maybe_unused]] float pw[8];
    if constexpr (OP_MODE == 1 && HAS_POST_W) {
        load_weight8(post_w + c_off, pw);
    }

    pdl_wait_dep();

    [[maybe_unused]] Bf16x8 sub_b[K_TOK];
    if constexpr (OP_MODE == 1) {
        Bf16x8 aux_v[K_TOK];
#pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            if (valid[k]) {
                aux_v[k] = load_bf16x8(params.aux + (t_base + k) * kC + c_off);
            }
        }
        if constexpr (HAS_POST_W) {
#pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                if (valid[k]) {
                    float lsq = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float f = __bfloat162float(aux_v[k].v[i]);
                        lsq += f * f;
                    }
                    lsq = warp_reduce_sum(lsq);
                    if (lane == 0) {
                        s_warp_red[k][warp_id][0] = lsq;
                    }
                }
            }
            __syncthreads();
            if (warp_id == 0) {
#pragma unroll
                for (int k = 0; k < K_TOK; ++k) {
                    if (valid[k]) {
                        float s = (lane < 12) ? s_warp_red[k][lane][0] : 0.0f;
                        s = warp_reduce_sum(s);
                        if (lane == 0) {
                            s_scalar[k][4] = rsqrtf(s / static_cast<float>(kC) + params.post_eps);
                        }
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                if (valid[k]) {
                    const float inv_raw = s_scalar[k][4];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sub_b[k].v[i] =
                            __float2bfloat16(__bfloat162float(aux_v[k].v[i]) * inv_raw * pw[i]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                sub_b[k] = aux_v[k];
            }
        }
    }

    Bf16x8 y_b[K_TOK][kN];
    float sq_sum[K_TOK];
    float dots[K_TOK][OUT_ROWS];
#pragma unroll
    for (int k = 0; k < K_TOK; ++k) {
        sq_sum[k] = 0.0f;
#pragma unroll
        for (int j = 0; j < OUT_ROWS; ++j) {
            dots[k][j] = 0.0f;
        }
    }

#pragma unroll
    for (int m = 0; m < kN; ++m) {
        const int col_nc = m * kC + c_off;
        float xf[K_TOK][8];
#pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            if (valid[k]) {
                const int64_t tk = t_base + k;
                Bf16x8 yb;
                if constexpr (OP_MODE == 1) {
                    const float pm = params.post_prev[tk * kN + m];
                    const Bf16x8 res_v = load_bf16x8(params.res + tk * kNC + col_nc);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        yb.v[i] = __float2bfloat16(__fadd_rn(
                            __fmul_rn(pm, __bfloat162float(sub_b[k].v[i])),
                            __bfloat162float(res_v.v[i])));
                    }
                    store_bf16x8(params.res + tk * kNC + col_nc, yb);
                } else {
                    yb = compute_stream_y8<OP_MODE, HAS_POST_W, PostWType>(
                        params.aux, params.res, post_w, tk, m, c_off, 0.0f, 0.0f);
                    if constexpr (OP_MODE != 0) {
                        store_bf16x8(params.res + tk * kNC + col_nc, yb);
                    }
                }
                y_b[k][m] = yb;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float v = __bfloat162float(yb.v[i]);
                    xf[k][i] = v;
                    sq_sum[k] += v * v;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    xf[k][i] = 0.0f;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < OUT_ROWS; ++j) {
            const float4 f0 = *reinterpret_cast<const float4*>(
                params.fn + static_cast<int64_t>(j) * kNC + col_nc);
            const float4 f1 = *reinterpret_cast<const float4*>(
                params.fn + static_cast<int64_t>(j) * kNC + col_nc + 4);
#pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                if (valid[k]) {
                    dots[k][j] +=
                        f0.x * xf[k][0] + f0.y * xf[k][1] + f0.z * xf[k][2] + f0.w * xf[k][3] +
                        f1.x * xf[k][4] + f1.y * xf[k][5] + f1.z * xf[k][6] + f1.w * xf[k][7];
                }
            }
        }
    }

#pragma unroll
    for (int k = 0; k < K_TOK; ++k) {
        if (valid[k]) {
#pragma unroll
            for (int j = 0; j < OUT_ROWS; ++j) {
                const float d = warp_reduce_sum(dots[k][j]);
                if (lane == 0) {
                    s_warp_red[k][warp_id][j] = d;
                }
            }
            const float sq_w = warp_reduce_sum(sq_sum[k]);
            if (lane == 0) {
                s_warp_red[k][warp_id][OUT_ROWS] = sq_w;
            }
        }
    }
    __syncthreads();

    if (warp_id == 0) {
#pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            if (valid[k]) {
                const int64_t tk = t_base + k;
                float final_dots[OUT_ROWS];
#pragma unroll
                for (int j = 0; j < OUT_ROWS; ++j) {
                    float v = (lane < 12) ? s_warp_red[k][lane][j] : 0.0f;
                    final_dots[j] = warp_reduce_sum(v);
                }
                float sq_tot = (lane < 12) ? s_warp_red[k][lane][OUT_ROWS] : 0.0f;
                sq_tot = warp_reduce_sum(sq_tot);

                if (lane == 0) {
                    const float inv_rms =
                        rsqrtf(sq_tot / static_cast<float>(kNC) + params.norm_eps);
                    const float pre_s = params.scale[0];
#pragma unroll
                    for (int m = 0; m < kN; ++m) {
                        s_scalar[k][m] =
                            fast_sigmoid(final_dots[m] * inv_rms * pre_s + params.base[m]) +
                            params.hc_eps;
                    }
                    if constexpr (OUT_ROWS == 8) {
                        const float post_s = params.scale[1];
#pragma unroll
                        for (int m = 0; m < kN; ++m) {
                            params.post_out[tk * kN + m] =
                                params.magnitude *
                                    fast_sigmoid(final_dots[4 + m] * inv_rms * post_s +
                                                 params.base[4 + m]) +
                                params.hc_eps;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    float mv[K_TOK][8];
#pragma unroll
    for (int k = 0; k < K_TOK; ++k) {
        if (valid[k]) {
            const float p0 = s_scalar[k][0];
            const float p1 = s_scalar[k][1];
            const float p2 = s_scalar[k][2];
            const float p3 = s_scalar[k][3];
            float mv_sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float acc =
                    p0 * __bfloat162float(y_b[k][0].v[i]) +
                    p1 * __bfloat162float(y_b[k][1].v[i]) +
                    p2 * __bfloat162float(y_b[k][2].v[i]) +
                    p3 * __bfloat162float(y_b[k][3].v[i]);
                mv[k][i] = __bfloat162float(__float2bfloat16(acc));
                mv_sq += mv[k][i] * mv[k][i];
            }
            const float mv_sq_w = warp_reduce_sum(mv_sq);
            if (lane == 0) {
                s_warp_red[k][warp_id][0] = mv_sq_w;
            }
        }
    }
    __syncthreads();
    if (warp_id == 0) {
#pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            if (valid[k]) {
                float s = (lane < 12) ? s_warp_red[k][lane][0] : 0.0f;
                s = warp_reduce_sum(s);
                if (lane == 0) {
                    s_scalar[k][5] = rsqrtf(s / static_cast<float>(kC) + params.rms_eps);
                }
            }
        }
    }
    __syncthreads();

    pdl_trigger_dep();

    float g_w[8];
    load_weight8(gamma + c_off, g_w);
#pragma unroll
    for (int k = 0; k < K_TOK; ++k) {
        if (valid[k]) {
            emit_hidden_and_ue8m0<QUANT_UE8M0>(mv[k],
                                               c_off,
                                               s_scalar[k][5],
                                               g_w,
                                               params.hidden_out,
                                               params.q_fp8,
                                               s_exp[k],
                                               tid >> 4,
                                               t_base + k,
                                               tid);
        }
    }

    if constexpr (QUANT_UE8M0) {
        __syncthreads();
        if (tid < kPackGroups) {
            const int g0 = tid * 4;
#pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                if (valid[k]) {
                    const int64_t tk = t_base + k;
                    const int32_t packed =
                        static_cast<int32_t>(static_cast<uint32_t>(s_exp[k][g0 + 0]) |
                                             (static_cast<uint32_t>(s_exp[k][g0 + 1]) << 8) |
                                             (static_cast<uint32_t>(s_exp[k][g0 + 2]) << 16) |
                                             (static_cast<uint32_t>(s_exp[k][g0 + 3]) << 24));
                    params.q_s[static_cast<int64_t>(tid) * params.aligned_m + tk] = packed;
                }
            }
        }
    }
}

template <int OP_MODE, int OUT_ROWS, bool HAS_POST_W, bool POST_W_BF16, bool GAMMA_BF16>
void dispatch_quant(
    const SingleCtaParams<OUT_ROWS>& params,
    bool                             quant_ue8m0,
    int                              device,
    cudaStream_t                     stream) {
    const bool use_pdl = ihc_device_supports_pdl(device);
    const dim3 block(384);
    if (params.tokens >= 128) {
        const dim3 grid(static_cast<uint32_t>((params.tokens + 1) / 2));
        if (quant_ue8m0) {
            if constexpr (OUT_ROWS == 8) {
                launch_ihc_kernel(
                    hy4_ihc_single_cta_kernel<OP_MODE,
                                              OUT_ROWS,
                                              HAS_POST_W,
                                              POST_W_BF16,
                                              GAMMA_BF16,
                                              true,
                                              2>,
                    grid,
                    block,
                    stream,
                    use_pdl,
                    params);
            } else {
                TORCH_CHECK(false, "QUANT_UE8M0 only supported for OUT_ROWS == 8");
            }
        } else {
            launch_ihc_kernel(
                hy4_ihc_single_cta_kernel<OP_MODE,
                                          OUT_ROWS,
                                          HAS_POST_W,
                                          POST_W_BF16,
                                          GAMMA_BF16,
                                          false,
                                          2>,
                grid,
                block,
                stream,
                use_pdl,
                params);
        }
    } else {
        const dim3 grid(static_cast<uint32_t>(params.tokens));
        if (quant_ue8m0) {
            if constexpr (OUT_ROWS == 8) {
                launch_ihc_kernel(
                    hy4_ihc_single_cta_kernel<OP_MODE,
                                              OUT_ROWS,
                                              HAS_POST_W,
                                              POST_W_BF16,
                                              GAMMA_BF16,
                                              true,
                                              1>,
                    grid,
                    block,
                    stream,
                    use_pdl,
                    params);
            } else {
                TORCH_CHECK(false, "QUANT_UE8M0 only supported for OUT_ROWS == 8");
            }
        } else {
            launch_ihc_kernel(
                hy4_ihc_single_cta_kernel<OP_MODE,
                                          OUT_ROWS,
                                          HAS_POST_W,
                                          POST_W_BF16,
                                          GAMMA_BF16,
                                          false,
                                          1>,
                grid,
                block,
                stream,
                use_pdl,
                params);
        }
    }
}

template <int OP_MODE, int OUT_ROWS>
void dispatch_dtypes(
    const SingleCtaParams<OUT_ROWS>& params,
    bool                             has_post_w,
    bool                             post_w_bf16,
    bool                             gamma_bf16,
    bool                             quant_ue8m0,
    int                              device,
    cudaStream_t                     stream) {
    if (!has_post_w || OP_MODE != 1) {
        if (gamma_bf16) {
            dispatch_quant<OP_MODE, OUT_ROWS, false, true, true>(
                params, quant_ue8m0, device, stream);
        } else {
            dispatch_quant<OP_MODE, OUT_ROWS, false, true, false>(
                params, quant_ue8m0, device, stream);
        }
    } else {
        if (post_w_bf16 && gamma_bf16) {
            dispatch_quant<1, OUT_ROWS, true, true, true>(params, quant_ue8m0, device, stream);
        } else if (post_w_bf16 && !gamma_bf16) {
            dispatch_quant<1, OUT_ROWS, true, true, false>(params, quant_ue8m0, device, stream);
        } else if (!post_w_bf16 && gamma_bf16) {
            dispatch_quant<1, OUT_ROWS, true, false, true>(params, quant_ue8m0, device, stream);
        } else {
            dispatch_quant<1, OUT_ROWS, true, false, false>(params, quant_ue8m0, device, stream);
        }
    }
}

template <int OUT_ROWS>
void run_hy4_ihc(
    int64_t                   op_mode,
    const at::Tensor&         aux,
    at::Tensor&               res,
    const at::Tensor&         post_prev,
    std::optional<at::Tensor> post_w_opt,
    double                    post_eps,
    const at::Tensor&         fn,
    const at::Tensor&         scale,
    const at::Tensor&         base,
    const at::Tensor&         gamma,
    at::Tensor&               post_out,
    at::Tensor&               hidden_out,
    std::optional<at::Tensor> q_fp8_opt,
    std::optional<at::Tensor> q_s_opt,
    int64_t                   aligned_m,
    double                    magnitude,
    double                    norm_eps,
    double                    hc_eps,
    double                    rms_eps) {
    const int64_t tokens = hidden_out.size(0);
    if (tokens <= 0) {
        return;
    }

    const bool has_post_w = post_w_opt.has_value() && op_mode == 1;
    const bool post_w_bf16 = has_post_w ? (post_w_opt->scalar_type() == at::kBFloat16) : true;
    const bool gamma_bf16 = (gamma.scalar_type() == at::kBFloat16);
    const bool quant_ue8m0 = q_fp8_opt.has_value() && q_s_opt.has_value();

    SingleCtaParams<OUT_ROWS> params{};
    params.aux = reinterpret_cast<const __nv_bfloat16*>(aux.data_ptr());
    params.res = reinterpret_cast<__nv_bfloat16*>(res.data_ptr());
    params.post_prev = post_prev.data_ptr<float>();
    params.post_w = has_post_w ? post_w_opt->data_ptr() : nullptr;
    params.fn = fn.data_ptr<float>();
    params.scale = scale.data_ptr<float>();
    params.base = base.data_ptr<float>();
    params.gamma = gamma.data_ptr();
    params.post_out = (OUT_ROWS == 8) ? post_out.data_ptr<float>() : nullptr;
    params.hidden_out = reinterpret_cast<__nv_bfloat16*>(hidden_out.data_ptr());
    params.q_fp8 = quant_ue8m0 ? static_cast<uint8_t*>(q_fp8_opt->data_ptr()) : nullptr;
    params.q_s = quant_ue8m0 ? q_s_opt->data_ptr<int32_t>() : nullptr;
    params.tokens = tokens;
    params.aligned_m = aligned_m;
    params.post_eps = static_cast<float>(post_eps);
    params.magnitude = static_cast<float>(magnitude);
    params.norm_eps = static_cast<float>(norm_eps);
    params.hc_eps = static_cast<float>(hc_eps);
    params.rms_eps = static_cast<float>(rms_eps);

    const int device = static_cast<int>(res.get_device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    switch (op_mode) {
        case 0:
            dispatch_dtypes<0, OUT_ROWS>(
                params, false, true, gamma_bf16, quant_ue8m0, device, stream);
            break;
        case 1:
            dispatch_dtypes<1, OUT_ROWS>(
                params, has_post_w, post_w_bf16, gamma_bf16, quant_ue8m0, device, stream);
            break;
        case 2:
            dispatch_dtypes<2, OUT_ROWS>(
                params, false, true, gamma_bf16, quant_ue8m0, device, stream);
            break;
        case 3:
            dispatch_dtypes<3, OUT_ROWS>(
                params, false, true, gamma_bf16, quant_ue8m0, device, stream);
            break;
        default:
            TORCH_CHECK(false, "hy4_ihc_combine_pre_mix_rmsnorm: invalid op_mode ", op_mode);
    }
}

}  // namespace

bool hy4_ihc_cuda_available(int device_id) {
    int dev = device_id;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, dev) != cudaSuccess) {
        return false;
    }
    return props.major == 10 && (props.minor == 0 || props.minor == 3);
}

void hy4_ihc_combine_pre_mix_rmsnorm(
    int64_t                   op_mode,
    const at::Tensor&         aux,
    at::Tensor&               res,
    const at::Tensor&         post_prev,
    std::optional<at::Tensor> post_w_opt,
    double                    post_eps,
    const at::Tensor&         fn,
    const at::Tensor&         scale,
    const at::Tensor&         base,
    const at::Tensor&         gamma,
    at::Tensor&               post_out,
    at::Tensor&               hidden_out,
    std::optional<at::Tensor> q_fp8_opt,
    std::optional<at::Tensor> q_s_opt,
    int64_t                   aligned_m,
    double                    magnitude,
    double                    norm_eps,
    double                    hc_eps,
    double                    rms_eps,
    int64_t                   out_rows,
    int64_t) {
    TORCH_CHECK(res.is_cuda() && res.scalar_type() == at::kBFloat16 && res.is_contiguous(),
                "res must be contiguous bf16 CUDA");
    TORCH_CHECK(hidden_out.is_cuda() && hidden_out.scalar_type() == at::kBFloat16 &&
                    hidden_out.is_contiguous(),
                "hidden_out must be contiguous bf16 CUDA");
    TORCH_CHECK(fn.is_cuda() && fn.scalar_type() == at::kFloat && fn.is_contiguous(),
                "fn must be contiguous fp32 CUDA");
    TORCH_CHECK(scale.is_cuda() && scale.scalar_type() == at::kFloat && scale.is_contiguous(),
                "scale must be contiguous fp32 CUDA");
    TORCH_CHECK(base.is_cuda() && base.scalar_type() == at::kFloat && base.is_contiguous(),
                "base must be contiguous fp32 CUDA");
    TORCH_CHECK(gamma.is_cuda() && gamma.is_contiguous() &&
                    (gamma.scalar_type() == at::kBFloat16 || gamma.scalar_type() == at::kFloat),
                "gamma must be contiguous bf16/fp32 CUDA");

    const c10::cuda::CUDAGuard device_guard(res.device());

    if (out_rows == 8) {
        run_hy4_ihc<8>(op_mode,
                       aux,
                       res,
                       post_prev,
                       post_w_opt,
                       post_eps,
                       fn,
                       scale,
                       base,
                       gamma,
                       post_out,
                       hidden_out,
                       q_fp8_opt,
                       q_s_opt,
                       aligned_m,
                       magnitude,
                       norm_eps,
                       hc_eps,
                       rms_eps);
    } else if (out_rows == 4) {
        run_hy4_ihc<4>(op_mode,
                       aux,
                       res,
                       post_prev,
                       post_w_opt,
                       post_eps,
                       fn,
                       scale,
                       base,
                       gamma,
                       post_out,
                       hidden_out,
                       std::nullopt,
                       std::nullopt,
                       1,
                       magnitude,
                       norm_eps,
                       hc_eps,
                       rms_eps);
    } else {
        TORCH_CHECK(false, "hy4_ihc_combine_pre_mix_rmsnorm: out_rows must be 4 or 8");
    }
}

}  // namespace torch_ext

#else

namespace torch_ext {

bool hy4_ihc_cuda_available(int) {
    return false;
}

void hy4_ihc_combine_pre_mix_rmsnorm(
    int64_t,
    const at::Tensor&,
    at::Tensor&,
    const at::Tensor&,
    std::optional<at::Tensor>,
    double,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    at::Tensor&,
    at::Tensor&,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    int64_t,
    double,
    double,
    double,
    double,
    int64_t,
    int64_t) {
    TORCH_CHECK(false, "hy4_ihc_combine_pre_mix_rmsnorm requires SM100+ CUDA build");
}

}  // namespace torch_ext

#endif
