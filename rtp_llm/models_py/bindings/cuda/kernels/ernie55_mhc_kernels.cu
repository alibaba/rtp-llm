#include "rtp_llm/models_py/bindings/cuda/kernels/ernie55_mhc_kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>

namespace rtp_llm {

#if !defined(USE_ROCM)

namespace {

#define MHC_DEVFN __device__ __forceinline__

struct __align__(16) mhc_bf16x8_t {
    __nv_bfloat162 p[4];
};

struct __align__(8) mhc_bf16x4_t {
    __nv_bfloat162 p[2];
};

MHC_DEVFN float mhc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

MHC_DEVFN void mhc_gdc_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

MHC_DEVFN void mhc_gdc_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

MHC_DEVFN float mhc_fdiv_fast(float a, float b) {
    const float r = __frcp_rn(b);
    const float q = __fmul_rn(a, r);
    return fmaf(fmaf(-b, q, a), r, q);
}

MHC_DEVFN void mhc_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(gmem_src));
#else
    (void)smem_dst;
    (void)gmem_src;
#endif
}

MHC_DEVFN void mhc_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}

MHC_DEVFN void mhc_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

MHC_DEVFN float4 mhc_ldcs_f4(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

MHC_DEVFN void mhc_stcs_f4(float* p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *reinterpret_cast<float4*>(p) = v;
#endif
}

MHC_DEVFN uint2 mhc_ldcs_u2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint2*>(p);
#endif
}

MHC_DEVFN void mhc_stcs_u2(void* p, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
#else
    *reinterpret_cast<uint2*>(p) = v;
#endif
}

MHC_DEVFN void mhc_stcs_u1(void* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
#else
    *reinterpret_cast<uint32_t*>(p) = v;
#endif
}

MHC_DEVFN void mhc_split_tf32(float v, uint32_t& hi_u, uint32_t& lo_u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(hi_u) : "f"(v));
    const float hi_f = __uint_as_float(hi_u & 0xFFFFE000u);
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(lo_u) : "f"(v - hi_f));
#else
    (void)v;
    hi_u = 0;
    lo_u = 0;
#endif
}

MHC_DEVFN void mhc_mma_m16n8k8_tf32(float       d[4],
                                    uint32_t    a0,
                                    uint32_t    a1,
                                    uint32_t    a2,
                                    uint32_t    a3,
                                    uint32_t    b0,
                                    uint32_t    b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0),
          "r"(a1),
          "r"(a2),
          "r"(a3),
          "r"(b0),
          "r"(b1),
          "f"(d[0]),
          "f"(d[1]),
          "f"(d[2]),
          "f"(d[3]));
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

MHC_DEVFN void mhc_split_bf16_2(float a, float b, uint32_t& t0, uint32_t& t1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(t0) : "f"(b), "f"(a));
    const float h0 = __uint_as_float((t0 & 0xFFFFu) << 16);
    const float h1 = __uint_as_float(t0 & 0xFFFF0000u);
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(t1) : "f"(b - h1), "f"(a - h0));
#else
    (void)a;
    (void)b;
    t0 = 0;
    t1 = 0;
#endif
}

MHC_DEVFN void mhc_mma_m16n8k16_bf16(float    d[4],
                                     uint32_t a0,
                                     uint32_t a1,
                                     uint32_t a2,
                                     uint32_t a3,
                                     uint32_t b0,
                                     uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0),
          "r"(a1),
          "r"(a2),
          "r"(a3),
          "r"(b0),
          "r"(b1),
          "f"(d[0]),
          "f"(d[1]),
          "f"(d[2]),
          "f"(d[3]));
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

template <typename Scalar>
MHC_DEVFN void mhc_load_4(const Scalar* p, float out[4]) {
    if constexpr (sizeof(Scalar) == 4) {
        const float4 v = *reinterpret_cast<const float4*>(p);
        out[0]         = v.x;
        out[1]         = v.y;
        out[2]         = v.z;
        out[3]         = v.w;
    } else {
        mhc_bf16x4_t pack;
        const uint2  u = *reinterpret_cast<const uint2*>(p);
        std::memcpy(&pack, &u, sizeof(uint2));
        const float2 f0 = __bfloat1622float2(pack.p[0]);
        const float2 f1 = __bfloat1622float2(pack.p[1]);
        out[0]          = f0.x;
        out[1]          = f0.y;
        out[2]          = f1.x;
        out[3]          = f1.y;
    }
}

template <typename Scalar>
MHC_DEVFN void mhc_load_4_cs(const Scalar* p, float out[4]) {
    if constexpr (sizeof(Scalar) == 4) {
        const float4 v = mhc_ldcs_f4(reinterpret_cast<const float*>(p));
        out[0]         = v.x;
        out[1]         = v.y;
        out[2]         = v.z;
        out[3]         = v.w;
    } else {
        mhc_bf16x4_t pack;
        const uint2  u = mhc_ldcs_u2(p);
        std::memcpy(&pack, &u, sizeof(uint2));
        const float2 f0 = __bfloat1622float2(pack.p[0]);
        const float2 f1 = __bfloat1622float2(pack.p[1]);
        out[0]          = f0.x;
        out[1]          = f0.y;
        out[2]          = f1.x;
        out[3]          = f1.y;
    }
}

template <typename Scalar>
MHC_DEVFN void mhc_store_4(Scalar* p, const float vals[4], float out_f32[4]) {
    if constexpr (sizeof(Scalar) == 4) {
        *reinterpret_cast<float4*>(p) = make_float4(vals[0], vals[1], vals[2], vals[3]);
        out_f32[0]                    = vals[0];
        out_f32[1]                    = vals[1];
        out_f32[2]                    = vals[2];
        out_f32[3]                    = vals[3];
    } else {
        mhc_bf16x4_t pack;
        pack.p[0].x = __float2bfloat16_rn(vals[0]);
        pack.p[0].y = __float2bfloat16_rn(vals[1]);
        pack.p[1].x = __float2bfloat16_rn(vals[2]);
        pack.p[1].y = __float2bfloat16_rn(vals[3]);
        uint2 u;
        std::memcpy(&u, &pack, sizeof(uint2));
        *reinterpret_cast<uint2*>(p) = u;
        const float2 f0              = __bfloat1622float2(pack.p[0]);
        const float2 f1              = __bfloat1622float2(pack.p[1]);
        out_f32[0]                   = f0.x;
        out_f32[1]                   = f0.y;
        out_f32[2]                   = f1.x;
        out_f32[3]                   = f1.y;
    }
}

MHC_DEVFN float mhc_sinkhorn_matrix(uint32_t mask16, float lg, float hc_eps, int sinkhorn_iters) {
    float rmax = fmaxf(lg, __shfl_xor_sync(mask16, lg, 1));
    rmax       = fmaxf(rmax, __shfl_xor_sync(mask16, rmax, 2));
    const float ex = expf(lg - rmax);
    float       rs = __fadd_rn(ex, __shfl_xor_sync(mask16, ex, 1));
    rs             = __fadd_rn(rs, __shfl_xor_sync(mask16, rs, 2));
    float m        = mhc_fdiv_fast(ex, rs) + hc_eps;
    float cs       = __fadd_rn(m, __shfl_xor_sync(mask16, m, 4));
    cs             = __fadd_rn(cs, __shfl_xor_sync(mask16, cs, 8));
    m              = mhc_fdiv_fast(m, cs + hc_eps);
    for (int it = 1; it < sinkhorn_iters; ++it) {
        rs = __fadd_rn(m, __shfl_xor_sync(mask16, m, 1));
        rs = __fadd_rn(rs, __shfl_xor_sync(mask16, rs, 2));
        m  = mhc_fdiv_fast(m, rs + hc_eps);
        cs = __fadd_rn(m, __shfl_xor_sync(mask16, m, 4));
        cs = __fadd_rn(cs, __shfl_xor_sync(mask16, cs, 8));
        m  = mhc_fdiv_fast(m, cs + hc_eps);
    }
    return m;
}

MHC_DEVFN void mhc_sinkhorn_warp0(int         lane,
                                  int64_t     t,
                                  const float s_raw[25],
                                  const float* __restrict__ alpha,
                                  const float* __restrict__ bias,
                                  float* __restrict__ h_post,
                                  float* __restrict__ h_res,
                                  float      s_hpre[4],
                                  int        sinkhorn_iters,
                                  float      inv_sqrt_k,
                                  float      hc_eps) {
    // Only lanes 0..15 of warp 0 enter: every shuffle MUST use mask 0xFFFFu.
    const float sq  = s_raw[24];
    const float rms = sqrtf(sq) * inv_sqrt_k;
    const float rr  = mhc_fdiv_fast(1.0f, rms + hc_eps);
    if (lane < 4) {
        s_hpre[lane]         = mhc_sigmoid(rr * s_raw[lane] * alpha[lane] + bias[lane]) + 1e-6f;
        h_post[t * 4 + lane] = 2.0f * mhc_sigmoid(rr * s_raw[4 + lane] * alpha[4 + lane] + bias[4 + lane]);
    }
    const float lg       = rr * s_raw[8 + lane] * alpha[8 + lane] + bias[8 + lane];
    h_res[t * 16 + lane] = mhc_sinkhorn_matrix(0xFFFFu, lg, hc_eps, sinkhorn_iters);
}

template <bool STREAM_WRITE = false>
MHC_DEVFN void mhc_emit_normed_fp8_4_u2(const float a[4],
                                        uint2       gu,
                                        __nv_bfloat16* __restrict__ normed_p,
                                        uint8_t* __restrict__ fp8_out,
                                        uint8_t* __restrict__ scale_out,
                                        int64_t t,
                                        int     c0,
                                        int     group,
                                        int     lane,
                                        int64_t fp8_stride_t,
                                        int64_t scale_stride_t,
                                        int64_t scale_stride_k,
                                        float   inv_rms,
                                        float   quant_eps,
                                        float   inv448,
                                        int     emit_fp8,
                                        int     scale_ue8m0) {
    mhc_bf16x4_t gpack;
    std::memcpy(&gpack, &gu, sizeof(uint2));
    const float2 gf0 = __bfloat1622float2(gpack.p[0]);
    const float2 gf1 = __bfloat1622float2(gpack.p[1]);
    const float  gf[4] = {gf0.x, gf0.y, gf1.x, gf1.y};

    mhc_bf16x4_t  npack;
    __nv_bfloat16 n4[4];
    float         vf[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        n4[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(a[c], inv_rms), gf[c]));
    }
    npack.p[0].x = n4[0];
    npack.p[0].y = n4[1];
    npack.p[1].x = n4[2];
    npack.p[1].y = n4[3];
    uint2 nu;
    std::memcpy(&nu, &npack, sizeof(uint2));
    if constexpr (STREAM_WRITE) {
        mhc_stcs_u2(normed_p, nu);
    } else {
        *reinterpret_cast<uint2*>(normed_p) = nu;
    }
    const float2 nf0 = __bfloat1622float2(npack.p[0]);
    const float2 nf1 = __bfloat1622float2(npack.p[1]);
    vf[0]            = nf0.x;
    vf[1]            = nf0.y;
    vf[2]            = nf1.x;
    vf[3]            = nf1.y;

    if (emit_fp8) {
        float am = fmaxf(fabsf(vf[0]), fmaxf(fabsf(vf[1]), fmaxf(fabsf(vf[2]), fabsf(vf[3]))));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        }
        const float raw_s = __fmul_rn(fmaxf(am, quant_eps), inv448);
        int         e8    = 0;
        float       r_sc  = 0.0f;
        if (scale_ue8m0) {
            const int bits = __float_as_int(raw_s);
            const int e    = (bits >> 23) & 0xFF;
            const int mant = (bits & 0x7FFFFF) != 0;
            e8             = min(max(e + mant, 1), 254);
            r_sc           = __int_as_float((e8 == 254) ? 0x00400000 : ((254 - e8) << 23));
        }
        const float inv_s = scale_ue8m0 ? r_sc : mhc_fdiv_fast(1.0f, raw_s);
        uint32_t    qb    = 0;
#pragma unroll
        for (int c = 0; c < 4; c += 2) {
            const float q0 =
                fminf(fmaxf(scale_ue8m0 ? __fmul_rn(vf[c], r_sc) : mhc_fdiv_fast(vf[c], raw_s), -448.0f), 448.0f);
            const float q1 = fminf(
                fmaxf(scale_ue8m0 ? __fmul_rn(vf[c + 1], r_sc) : mhc_fdiv_fast(vf[c + 1], raw_s), -448.0f), 448.0f);
            const __nv_fp8x2_storage_t p =
                __nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3);
            qb |= static_cast<uint32_t>(p) << (8 * c);
        }
        (void)inv_s;
        if constexpr (STREAM_WRITE) {
            mhc_stcs_u1(fp8_out + t * fp8_stride_t + c0, qb);
        } else {
            *reinterpret_cast<uint32_t*>(fp8_out + t * fp8_stride_t + c0) = qb;
        }
        if (lane == 0) {
            if (scale_ue8m0) {
                uint8_t* sb = scale_out + t * scale_stride_t * 4 + static_cast<int64_t>(group >> 2) * (scale_stride_k * 4)
                              + (group & 3);
                *sb = static_cast<uint8_t>(e8);
            } else {
                reinterpret_cast<float*>(
                    scale_out)[t * scale_stride_t + static_cast<int64_t>(group) * scale_stride_k] = raw_s;
            }
        }
    }
}

template <bool STREAM_WRITE = false>
MHC_DEVFN void mhc_emit_normed_fp8_4(const float          a[4],
                                     const __nv_bfloat16* __restrict__ gamma_p,
                                     __nv_bfloat16* __restrict__ normed_p,
                                     uint8_t* __restrict__ fp8_out,
                                     uint8_t* __restrict__ scale_out,
                                     int64_t t,
                                     int     c0,
                                     int     group,
                                     int     lane,
                                     int64_t fp8_stride_t,
                                     int64_t scale_stride_t,
                                     int64_t scale_stride_k,
                                     float   inv_rms,
                                     float   quant_eps,
                                     float   inv448,
                                     int     emit_fp8,
                                     int     scale_ue8m0) {
    const uint2 gu = *reinterpret_cast<const uint2*>(gamma_p);
    mhc_emit_normed_fp8_4_u2<STREAM_WRITE>(a,
                                           gu,
                                           normed_p,
                                           fp8_out,
                                           scale_out,
                                           t,
                                           c0,
                                           group,
                                           lane,
                                           fp8_stride_t,
                                           scale_stride_t,
                                           scale_stride_k,
                                           inv_rms,
                                           quant_eps,
                                           inv448,
                                           emit_fp8,
                                           scale_ue8m0);
}

template <bool STREAM_WRITE = false>
MHC_DEVFN void mhc_store_aux_4(uint8_t* __restrict__ aux_out,
                               int64_t     idx0,
                               const float vals[4],
                               int         aux_is_f32,
                               int         aux_vec_ok) {
    if (aux_is_f32) {
        if (aux_vec_ok) {
            float4 v = make_float4(vals[0], vals[1], vals[2], vals[3]);
            if constexpr (STREAM_WRITE) {
                mhc_stcs_f4(reinterpret_cast<float*>(aux_out) + idx0, v);
            } else {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(aux_out) + idx0) = v;
            }
        } else {
            float* p = reinterpret_cast<float*>(aux_out) + idx0;
            p[0]     = vals[0];
            p[1]     = vals[1];
            p[2]     = vals[2];
            p[3]     = vals[3];
        }
    } else {
        mhc_bf16x4_t pack;
        pack.p[0].x = __float2bfloat16_rn(vals[0]);
        pack.p[0].y = __float2bfloat16_rn(vals[1]);
        pack.p[1].x = __float2bfloat16_rn(vals[2]);
        pack.p[1].y = __float2bfloat16_rn(vals[3]);
        if (aux_vec_ok) {
            uint2 u;
            std::memcpy(&u, &pack, sizeof(uint2));
            if constexpr (STREAM_WRITE) {
                mhc_stcs_u2(reinterpret_cast<__nv_bfloat16*>(aux_out) + idx0, u);
            } else {
                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(aux_out) + idx0) = u;
            }
        } else {
            __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(aux_out) + idx0;
            p[0]             = pack.p[0].x;
            p[1]             = pack.p[0].y;
            p[2]             = pack.p[1].x;
            p[3]             = pack.p[1].y;
        }
    }
}

// ============================================================================
// Kernel 1: AOT Stage-2 Epilogue (mhc_pre_epilogue_rmsnorm_kernel)
// ============================================================================
constexpr int MHC_EPI_THREADS   = 512;
constexpr int MHC_EPI_MAX_ITERS = 4;  // dim <= 512 * 4 * 4 = 8192

template <typename XScalar, int BLOCK_TH = MHC_EPI_THREADS, int MAX_IT = MHC_EPI_MAX_ITERS>
__global__ void mhc_pre_epilogue_rmsnorm_kernel(const XScalar* __restrict__ x,
                                                const float* __restrict__ partial,
                                                const float* __restrict__ alpha,
                                                const float* __restrict__ bias,
                                                const __nv_bfloat16* __restrict__ gamma,
                                                __nv_bfloat16* __restrict__ normed,
                                                uint8_t* __restrict__ fp8_out,
                                                uint8_t* __restrict__ scale_out,
                                                float* __restrict__ h_post,
                                                float* __restrict__ h_res,
                                                uint8_t* __restrict__ aux_out,
                                                int64_t x_stride_t,
                                                int64_t normed_stride_t,
                                                int64_t fp8_stride_t,
                                                int64_t scale_stride_t,
                                                int64_t scale_stride_k,
                                                int64_t aux_stride_t,
                                                int64_t aux_col_off,
                                                int     dim,
                                                int     num_splits,
                                                int     sinkhorn_iters,
                                                float   inv_sqrt_k,
                                                float   inv_dim,
                                                float   inv_n,
                                                float   hc_eps,
                                                float   norm_eps,
                                                float   quant_eps,
                                                float   inv448,
                                                int     emit_fp8,
                                                int     scale_ue8m0,
                                                int     write_aux,
                                                int     aux_is_f32,
                                                int     aux_vec_ok,
                                                int     use_gdc) {
    const int     tid  = threadIdx.x;
    const int64_t t    = static_cast<int64_t>(blockIdx.x);
    const int     lane = tid & 31;
    const int     warp = tid >> 5;

    constexpr int        MHC_EPI_NW = BLOCK_TH / 32;
    __shared__ float     s_raw[32];
    __shared__ float     s_hpre[4];
    __shared__ float     s_wred[MHC_EPI_NW];
    __shared__ float     s_inv_rms;
    __shared__ float     s_psum[MHC_EPI_NW][32];

    if (use_gdc) {
        mhc_gdc_wait();
    }

    const float*   part_base = partial + t * static_cast<int64_t>(num_splits) * 32;
    const XScalar* x_row     = x + t * x_stride_t;
    const int      nchunks   = dim >> 2;
    const int      niters    = (nchunks + BLOCK_TH - 1) / BLOCK_TH;

    // Store compact in registers: float for fp32, __nv_bfloat162 pairs for bf16 (half register usage).
    using XRegT = std::conditional_t<sizeof(XScalar) == 4, float, uint2>;
    XRegT xg_f32[4][MAX_IT][sizeof(XScalar) == 4 ? 4 : 1];

#pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        if (it < niters) {
            const int chunk = tid + it * BLOCK_TH;
            if (chunk < nchunks) {
                const int c0 = chunk << 2;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const XScalar* p = x_row + static_cast<int64_t>(j) * dim + c0;
                    if constexpr (sizeof(XScalar) == 4) {
                        const float4 v     = *reinterpret_cast<const float4*>(p);
                        xg_f32[j][it][0]   = v.x;
                        xg_f32[j][it][1]   = v.y;
                        xg_f32[j][it][2]   = v.z;
                        xg_f32[j][it][3]   = v.w;
                    } else {
                        xg_f32[j][it][0] = *reinterpret_cast<const uint2*>(p);
                    }
                }
            }
        }
    }

    auto get_x4 = [&](int j, int it, float out[4]) {
        if constexpr (sizeof(XScalar) == 4) {
            out[0] = xg_f32[j][it][0];
            out[1] = xg_f32[j][it][1];
            out[2] = xg_f32[j][it][2];
            out[3] = xg_f32[j][it][3];
        } else {
            mhc_bf16x4_t pack;
            const uint2  u = xg_f32[j][it][0];
            std::memcpy(&pack, &u, sizeof(uint2));
            out[0] = __bfloat162float(pack.p[0].x);
            out[1] = __bfloat162float(pack.p[0].y);
            out[2] = __bfloat162float(pack.p[1].x);
            out[3] = __bfloat162float(pack.p[1].y);
        }
    };

    if (num_splits == 1) {
        if (warp == 0) {
            s_raw[lane] = part_base[lane];
            __syncwarp();
        }
    } else {
        const int per_warp = (num_splits + MHC_EPI_NW - 1) / MHC_EPI_NW;
        const int s_begin  = warp * per_warp;
        const int s_end    = min(s_begin + per_warp, num_splits);
        float     acc      = 0.0f;
        for (int s = s_begin; s < s_end; ++s) {
            acc = __fadd_rn(acc, part_base[s * 32 + lane]);
        }
        s_psum[warp][lane] = acc;
        __syncthreads();
        if (warp == 0) {
            float acc0 = s_psum[0][lane];
#pragma unroll
            for (int w = 1; w < MHC_EPI_NW; ++w) {
                acc0 = __fadd_rn(acc0, s_psum[w][lane]);
            }
            s_raw[lane] = acc0;
            __syncwarp();
        }
    }

    if (warp == 0 && lane < 16) {
        mhc_sinkhorn_warp0(
            lane, t, s_raw, alpha, bias, h_post, h_res, s_hpre, sinkhorn_iters, inv_sqrt_k, hc_eps);
    }
    __syncthreads();

    const float h0 = s_hpre[0], h1 = s_hpre[1], h2 = s_hpre[2], h3 = s_hpre[3];
    float       sq_acc = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        if (it < niters) {
            const int chunk = tid + it * BLOCK_TH;
            if (chunk < nchunks) {
                float x0[4], x1[4], x2[4], x3[4];
                get_x4(0, it, x0);
                get_x4(1, it, x1);
                get_x4(2, it, x2);
                get_x4(3, it, x3);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float a =
                        __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(h0, x0[c]), __fmul_rn(h1, x1[c])), __fmul_rn(h2, x2[c])),
                                  __fmul_rn(h3, x3[c]));
                    sq_acc = __fadd_rn(sq_acc, __fmul_rn(a, a));
                }
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, off);
    }
    if (lane == 0) {
        s_wred[warp] = sq_acc;
    }
    __syncthreads();
    if (warp == 0) {
        float s = (lane < MHC_EPI_NW) ? s_wred[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        if (lane == 0) {
            s_inv_rms = rsqrtf(s * inv_dim + norm_eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

#pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        if (it < niters) {
            const int chunk = tid + it * BLOCK_TH;
            if (chunk < nchunks) {
                const int c0 = chunk << 2;
                float     x0[4], x1[4], x2[4], x3[4];
                get_x4(0, it, x0);
                get_x4(1, it, x1);
                get_x4(2, it, x2);
                get_x4(3, it, x3);
                float a[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    a[c] =
                        __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(h0, x0[c]), __fmul_rn(h1, x1[c])), __fmul_rn(h2, x2[c])),
                                  __fmul_rn(h3, x3[c]));
                }
                mhc_emit_normed_fp8_4(a,
                                      gamma + c0,
                                      normed + t * normed_stride_t + c0,
                                      fp8_out,
                                      scale_out,
                                      t,
                                      c0,
                                      chunk >> 5,
                                      lane,
                                      fp8_stride_t,
                                      scale_stride_t,
                                      scale_stride_k,
                                      inv_rms,
                                      quant_eps,
                                      inv448,
                                      emit_fp8,
                                      scale_ue8m0);
                if (write_aux) {
                    float aux_vals[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float s = x0[c];
                        s       = __fadd_rn(s, x1[c]);
                        s       = __fadd_rn(s, x2[c]);
                        s       = __fadd_rn(s, x3[c]);
                        aux_vals[c] = __fmul_rn(s, inv_n);
                    }
                    mhc_store_aux_4(aux_out, t * aux_stride_t + aux_col_off + c0, aux_vals, aux_is_f32, aux_vec_ok);
                }
            }
        }
    }
}

// ============================================================================
// Kernel 1B: High-Occupancy Prefill Stage-2 Epilogue (T > 64)
// ============================================================================
constexpr int MHC_PREFILL_EPI_THREADS = 256;

template <typename XScalar, int EPI_THREADS, int MAX_ITERS, bool WRITE_AUX, bool DEFER_SINKHORN = false>
__global__ void __launch_bounds__(EPI_THREADS, (MAX_ITERS >= 8) ? 2 : ((EPI_THREADS <= 128) ? 5 : 4))
    mhc_prefill_epilogue_rmsnorm_kernel(const XScalar* __restrict__ x,
                                        const float* __restrict__ partial,
                                        const float* __restrict__ alpha,
                                        const float* __restrict__ bias,
                                        const __nv_bfloat16* __restrict__ gamma,
                                        __nv_bfloat16* __restrict__ normed,
                                        uint8_t* __restrict__ fp8_out,
                                        uint8_t* __restrict__ scale_out,
                                        float* __restrict__ h_post,
                                        float* __restrict__ h_res,
                                        uint8_t* __restrict__ aux_out,
                                        int64_t x_stride_t,
                                        int64_t normed_stride_t,
                                        int64_t fp8_stride_t,
                                        int64_t scale_stride_t,
                                        int64_t scale_stride_k,
                                        int64_t aux_stride_t,
                                        int64_t aux_col_off,
                                        int     dim,
                                        int     num_splits,
                                        int     sinkhorn_iters,
                                        float   inv_sqrt_k,
                                        float   inv_dim,
                                        float   inv_n,
                                        float   hc_eps,
                                        float   norm_eps,
                                        float   quant_eps,
                                        float   inv448,
                                        int     emit_fp8,
                                        int     scale_ue8m0,
                                        int     aux_is_f32,
                                        int     aux_vec_ok,
                                        int     use_gdc) {
    const int     tid  = threadIdx.x;
    const int64_t t    = static_cast<int64_t>(blockIdx.x);
    const int     lane = tid & 31;
    const int     warp = tid >> 5;

    constexpr int        NW = EPI_THREADS / 32;
    __shared__ float     s_raw[32];
    __shared__ float     s_hpre[4];
    __shared__ float     s_wred[NW];
    __shared__ float     s_inv_rms;
    __shared__ float     s_psum[NW][32];

    if (use_gdc) {
        mhc_gdc_wait();
    }

    const float* part_base = partial + t * static_cast<int64_t>(num_splits) * 32;
    if (num_splits <= 32) {
        const bool lane_active = DEFER_SINKHORN ? (lane < 4 || lane == 24) : (lane < 25);
        if (warp == 0 && lane_active) {
            float acc = part_base[lane];
            for (int s = 1; s < num_splits; ++s) {
                acc = __fadd_rn(acc, part_base[s * 32 + lane]);
            }
            s_raw[lane] = acc;
        }
        if (warp == 0) {
            __syncwarp();
        }
    } else {
        float acc = 0.0f;
        for (int s = warp; s < num_splits; s += NW) {
            acc = __fadd_rn(acc, part_base[s * 32 + lane]);
        }
        s_psum[warp][lane] = acc;
        __syncthreads();
        if (warp == 0) {
            float acc0 = s_psum[0][lane];
#pragma unroll
            for (int w = 1; w < NW; ++w) {
                acc0 = __fadd_rn(acc0, s_psum[w][lane]);
            }
            s_raw[lane] = acc0;
            __syncwarp();
        }
    }

    if constexpr (DEFER_SINKHORN) {
        (void)h_post;
        (void)h_res;
        (void)sinkhorn_iters;
        if (warp == 0 && lane < 4) {
            const float rr = mhc_fdiv_fast(1.0f, sqrtf(s_raw[24]) * inv_sqrt_k + hc_eps);
            s_hpre[lane]   = mhc_sigmoid(rr * s_raw[lane] * alpha[lane] + bias[lane]) + 1e-6f;
        }
    } else {
        if (warp == 0 && lane < 16) {
            mhc_sinkhorn_warp0(
                lane, t, s_raw, alpha, bias, h_post, h_res, s_hpre, sinkhorn_iters, inv_sqrt_k, hc_eps);
        }
    }
    __syncthreads();

    const XScalar* x_row     = x + t * x_stride_t;
    const bool     exact_fit = (dim == MAX_ITERS * EPI_THREADS * 4);

    if constexpr (sizeof(XScalar) == 2) {
        constexpr int VEC8_ITERS = (MAX_ITERS + 1) / 2;
        const int     nchunks8   = dim >> 3;
        const int     niters8    = (nchunks8 + EPI_THREADS - 1) / EPI_THREADS;
        float         a_reg[VEC8_ITERS][8];
        float         sq_acc = 0.0f;

        auto load_vec8_iter = [&](int j, int it, int chunk, float hj, const XScalar* stream) {
            const uint4  u = *reinterpret_cast<const uint4*>(stream + (chunk << 3));
            mhc_bf16x8_t pack;
            std::memcpy(&pack, &u, sizeof(uint4));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 fv = __bfloat1622float2(pack.p[q]);
                if (j == 0) {
                    a_reg[it][2 * q + 0] = __fmul_rn(hj, fv.x);
                    a_reg[it][2 * q + 1] = __fmul_rn(hj, fv.y);
                } else {
                    a_reg[it][2 * q + 0] = __fadd_rn(a_reg[it][2 * q + 0], __fmul_rn(hj, fv.x));
                    a_reg[it][2 * q + 1] = __fadd_rn(a_reg[it][2 * q + 1], __fmul_rn(hj, fv.y));
                }
                if (j == 3) {
                    const float v0 = a_reg[it][2 * q + 0];
                    const float v1 = a_reg[it][2 * q + 1];
                    sq_acc         = __fadd_rn(sq_acc, __fmul_rn(v0, v0));
                    sq_acc         = __fadd_rn(sq_acc, __fmul_rn(v1, v1));
                }
            }
        };

        if (exact_fit) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float    hj     = s_hpre[j];
                const XScalar* stream = x_row + static_cast<int64_t>(j) * dim;
#pragma unroll
                for (int it = 0; it < VEC8_ITERS; ++it) {
                    load_vec8_iter(j, it, tid + it * EPI_THREADS, hj, stream);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float    hj     = s_hpre[j];
                const XScalar* stream = x_row + static_cast<int64_t>(j) * dim;
#pragma unroll
                for (int it = 0; it < VEC8_ITERS; ++it) {
                    if (it < niters8) {
                        const int chunk = tid + it * EPI_THREADS;
                        if (chunk < nchunks8) {
                            load_vec8_iter(j, it, chunk, hj, stream);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, off);
        }
        if (lane == 0) {
            s_wred[warp] = sq_acc;
        }
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                s = __fadd_rn(s, s_wred[w]);
            }
            s_inv_rms = rsqrtf(s * inv_dim + norm_eps);
        }
        __syncthreads();
        const float inv_rms = s_inv_rms;

        auto emit_vec8_iter = [&](int it, int chunk) {
            const int    c0 = chunk << 3;
            const uint4  gu = __ldg(reinterpret_cast<const uint4*>(gamma + c0));
            mhc_bf16x8_t gpack, npack;
            std::memcpy(&gpack, &gu, sizeof(uint4));
            float vf[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2        gf = __bfloat1622float2(gpack.p[q]);
                const __nv_bfloat16 n0 =
                    __float2bfloat16_rn(__fmul_rn(__fmul_rn(a_reg[it][2 * q + 0], inv_rms), gf.x));
                const __nv_bfloat16 n1 =
                    __float2bfloat16_rn(__fmul_rn(__fmul_rn(a_reg[it][2 * q + 1], inv_rms), gf.y));
                npack.p[q].x       = n0;
                npack.p[q].y       = n1;
                const float2 nf    = __bfloat1622float2(npack.p[q]);
                vf[2 * q + 0]      = nf.x;
                vf[2 * q + 1]      = nf.y;
            }
            uint4 nu;
            std::memcpy(&nu, &npack, sizeof(uint4));
            *reinterpret_cast<uint4*>(normed + t * normed_stride_t + c0) = nu;

            if (emit_fp8) {
                float am = fmaxf(fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3]))),
                                 fmaxf(fmaxf(fabsf(vf[4]), fabsf(vf[5])), fmaxf(fabsf(vf[6]), fabsf(vf[7]))));
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                }
                const float raw_s = __fmul_rn(fmaxf(am, quant_eps), inv448);
                int         e8    = 0;
                float       r_sc  = 0.0f;
                if (scale_ue8m0) {
                    const int bits = __float_as_int(raw_s);
                    const int e    = (bits >> 23) & 0xFF;
                    const int mant = (bits & 0x7FFFFF) != 0;
                    e8             = min(max(e + mant, 1), 254);
                    r_sc           = __int_as_float((e8 == 254) ? 0x00400000 : ((254 - e8) << 23));
                }
                uint32_t qb0 = 0, qb1 = 0;
#pragma unroll
                for (int c = 0; c < 4; c += 2) {
                    const float q0 =
                        fminf(fmaxf(scale_ue8m0 ? __fmul_rn(vf[c], r_sc) : mhc_fdiv_fast(vf[c], raw_s), -448.0f),
                              448.0f);
                    const float q1 = fminf(
                        fmaxf(scale_ue8m0 ? __fmul_rn(vf[c + 1], r_sc) : mhc_fdiv_fast(vf[c + 1], raw_s), -448.0f),
                        448.0f);
                    const __nv_fp8x2_storage_t p =
                        __nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3);
                    qb0 |= static_cast<uint32_t>(p) << (8 * c);
                }
#pragma unroll
                for (int c = 0; c < 4; c += 2) {
                    const float q0 = fminf(
                        fmaxf(scale_ue8m0 ? __fmul_rn(vf[4 + c], r_sc) : mhc_fdiv_fast(vf[4 + c], raw_s), -448.0f),
                        448.0f);
                    const float q1 = fminf(
                        fmaxf(scale_ue8m0 ? __fmul_rn(vf[5 + c], r_sc) : mhc_fdiv_fast(vf[5 + c], raw_s), -448.0f),
                        448.0f);
                    const __nv_fp8x2_storage_t p =
                        __nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3);
                    qb1 |= static_cast<uint32_t>(p) << (8 * c);
                }
                mhc_stcs_u2(fp8_out + t * fp8_stride_t + c0, make_uint2(qb0, qb1));
                if ((lane & 15) == 0) {
                    const int group = chunk >> 4;
                    if (scale_ue8m0) {
                        uint8_t* sb = scale_out + t * scale_stride_t * 4
                                      + static_cast<int64_t>(group >> 2) * (scale_stride_k * 4) + (group & 3);
                        *sb = static_cast<uint8_t>(e8);
                    } else {
                        reinterpret_cast<float*>(
                            scale_out)[t * scale_stride_t + static_cast<int64_t>(group) * scale_stride_k] = raw_s;
                    }
                }
            }
            if constexpr (WRITE_AUX) {
                float x0[4], x1[4], x2[4], x3[4], aux_vals[4];
                mhc_load_4_cs(x_row + c0, x0);
                mhc_load_4_cs(x_row + static_cast<int64_t>(1) * dim + c0, x1);
                mhc_load_4_cs(x_row + static_cast<int64_t>(2) * dim + c0, x2);
                mhc_load_4_cs(x_row + static_cast<int64_t>(3) * dim + c0, x3);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float s     = x0[c];
                    s           = __fadd_rn(s, x1[c]);
                    s           = __fadd_rn(s, x2[c]);
                    s           = __fadd_rn(s, x3[c]);
                    aux_vals[c] = __fmul_rn(s, inv_n);
                }
                mhc_store_aux_4<true>(aux_out, t * aux_stride_t + aux_col_off + c0, aux_vals, aux_is_f32, aux_vec_ok);
                mhc_load_4_cs(x_row + c0 + 4, x0);
                mhc_load_4_cs(x_row + static_cast<int64_t>(1) * dim + c0 + 4, x1);
                mhc_load_4_cs(x_row + static_cast<int64_t>(2) * dim + c0 + 4, x2);
                mhc_load_4_cs(x_row + static_cast<int64_t>(3) * dim + c0 + 4, x3);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float s     = x0[c];
                    s           = __fadd_rn(s, x1[c]);
                    s           = __fadd_rn(s, x2[c]);
                    s           = __fadd_rn(s, x3[c]);
                    aux_vals[c] = __fmul_rn(s, inv_n);
                }
                mhc_store_aux_4<true>(
                    aux_out, t * aux_stride_t + aux_col_off + c0 + 4, aux_vals, aux_is_f32, aux_vec_ok);
            } else {
                (void)aux_out;
                (void)aux_stride_t;
                (void)aux_col_off;
                (void)inv_n;
                (void)aux_is_f32;
                (void)aux_vec_ok;
            }
        };

        if (exact_fit) {
#pragma unroll
            for (int it = 0; it < VEC8_ITERS; ++it) {
                emit_vec8_iter(it, tid + it * EPI_THREADS);
            }
        } else {
#pragma unroll
            for (int it = 0; it < VEC8_ITERS; ++it) {
                if (it < niters8) {
                    const int chunk = tid + it * EPI_THREADS;
                    if (chunk < nchunks8) {
                        emit_vec8_iter(it, chunk);
                    }
                }
            }
        }
        return;
    }

    const int nchunks = dim >> 2;
    const int niters  = (nchunks + EPI_THREADS - 1) / EPI_THREADS;

    float a_reg[MAX_ITERS][4];
    float sq_acc = 0.0f;

    auto load_vec4_iter = [&](int j, int it, int chunk, float hj, const XScalar* stream) {
        const int c0 = chunk << 2;
        float     xv[4];
        mhc_load_4_cs(stream + c0, xv);
        if (j == 0) {
            a_reg[it][0] = __fmul_rn(hj, xv[0]);
            a_reg[it][1] = __fmul_rn(hj, xv[1]);
            a_reg[it][2] = __fmul_rn(hj, xv[2]);
            a_reg[it][3] = __fmul_rn(hj, xv[3]);
        } else {
            a_reg[it][0] = __fadd_rn(a_reg[it][0], __fmul_rn(hj, xv[0]));
            a_reg[it][1] = __fadd_rn(a_reg[it][1], __fmul_rn(hj, xv[1]));
            a_reg[it][2] = __fadd_rn(a_reg[it][2], __fmul_rn(hj, xv[2]));
            a_reg[it][3] = __fadd_rn(a_reg[it][3], __fmul_rn(hj, xv[3]));
        }
        if (j == 3) {
            sq_acc = __fadd_rn(sq_acc, __fmul_rn(a_reg[it][0], a_reg[it][0]));
            sq_acc = __fadd_rn(sq_acc, __fmul_rn(a_reg[it][1], a_reg[it][1]));
            sq_acc = __fadd_rn(sq_acc, __fmul_rn(a_reg[it][2], a_reg[it][2]));
            sq_acc = __fadd_rn(sq_acc, __fmul_rn(a_reg[it][3], a_reg[it][3]));
        }
    };

    if (exact_fit) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float    hj     = s_hpre[j];
            const XScalar* stream = x_row + static_cast<int64_t>(j) * dim;
#pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                load_vec4_iter(j, it, tid + it * EPI_THREADS, hj, stream);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float    hj     = s_hpre[j];
            const XScalar* stream = x_row + static_cast<int64_t>(j) * dim;
#pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                if (it < niters) {
                    const int chunk = tid + it * EPI_THREADS;
                    if (chunk < nchunks) {
                        load_vec4_iter(j, it, chunk, hj, stream);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, off);
    }
    if (lane == 0) {
        s_wred[warp] = sq_acc;
    }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            s = __fadd_rn(s, s_wred[w]);
        }
        s_inv_rms = rsqrtf(s * inv_dim + norm_eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    auto emit_vec4_iter = [&](int it, int chunk) {
        const int   c0 = chunk << 2;
        const uint2 gu = __ldg(reinterpret_cast<const uint2*>(gamma + c0));
        mhc_emit_normed_fp8_4_u2<true>(a_reg[it],
                                       gu,
                                       normed + t * normed_stride_t + c0,
                                       fp8_out,
                                       scale_out,
                                       t,
                                       c0,
                                       chunk >> 5,
                                       lane,
                                       fp8_stride_t,
                                       scale_stride_t,
                                       scale_stride_k,
                                       inv_rms,
                                       quant_eps,
                                       inv448,
                                       emit_fp8,
                                       scale_ue8m0);
        if constexpr (WRITE_AUX) {
            float x0[4], x1[4], x2[4], x3[4], aux_vals[4];
            mhc_load_4_cs(x_row + c0, x0);
            mhc_load_4_cs(x_row + static_cast<int64_t>(1) * dim + c0, x1);
            mhc_load_4_cs(x_row + static_cast<int64_t>(2) * dim + c0, x2);
            mhc_load_4_cs(x_row + static_cast<int64_t>(3) * dim + c0, x3);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float s     = x0[c];
                s           = __fadd_rn(s, x1[c]);
                s           = __fadd_rn(s, x2[c]);
                s           = __fadd_rn(s, x3[c]);
                aux_vals[c] = __fmul_rn(s, inv_n);
            }
            mhc_store_aux_4<true>(aux_out, t * aux_stride_t + aux_col_off + c0, aux_vals, aux_is_f32, aux_vec_ok);
        } else {
            (void)aux_out;
            (void)aux_stride_t;
            (void)aux_col_off;
            (void)inv_n;
            (void)aux_is_f32;
            (void)aux_vec_ok;
        }
    };

    if (exact_fit) {
#pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            emit_vec4_iter(it, tid + it * EPI_THREADS);
        }
    } else {
#pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            if (it < niters) {
                const int chunk = tid + it * EPI_THREADS;
                if (chunk < nchunks) {
                    emit_vec4_iter(it, chunk);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 5)
    mhc_sinkhorn_hpost_kernel(const float* __restrict__ partial,
                              const float* __restrict__ alpha,
                              const float* __restrict__ bias,
                              float* __restrict__ h_post,
                              float* __restrict__ h_res,
                              int64_t T,
                              int     num_splits,
                              int     sinkhorn_iters,
                              float   inv_sqrt_k,
                              float   hc_eps) {
    const int     tid        = threadIdx.x;
    const int     warp       = tid >> 5;
    const int     lane       = tid & 31;
    const int     tok_in_cta = warp * 2 + (lane >> 4);
    const int64_t t          = static_cast<int64_t>(blockIdx.x) * 16 + tok_in_cta;
    if (t >= T) {
        return;
    }
    const int    col       = lane & 15;
    const float* pb        = partial + t * static_cast<int64_t>(num_splits) * 32;
    float        sq_sum    = pb[24];
    float        hpost_raw = (col < 4) ? pb[4 + col] : 0.0f;
    float        hres_raw  = pb[8 + col];
    for (int s = 1; s < num_splits; ++s) {
        const float* pbs = pb + static_cast<int64_t>(s) * 32;
        sq_sum           = __fadd_rn(sq_sum, pbs[24]);
        if (col < 4) {
            hpost_raw = __fadd_rn(hpost_raw, pbs[4 + col]);
        }
        hres_raw = __fadd_rn(hres_raw, pbs[8 + col]);
    }
    const float rr = mhc_fdiv_fast(1.0f, sqrtf(sq_sum) * inv_sqrt_k + hc_eps);
    if (col < 4) {
        h_post[t * 4 + col] = 2.0f * mhc_sigmoid(rr * hpost_raw * alpha[4 + col] + bias[4 + col]);
    }
    const float    lg     = rr * hres_raw * alpha[8 + col] + bias[8 + col];
    const uint32_t mask16 = ((lane & 16) == 0) ? 0x0000FFFFu : 0xFFFF0000u;
    h_res[t * 16 + col]   = mhc_sinkhorn_matrix(mask16, lg, hc_eps, sinkhorn_iters);
}

// ============================================================================
// Kernel 3A: Single-Pass Prefill Stage-1 — FP32 Out (256th 50% Occ + TF32 TC)
// ============================================================================
constexpr int MHC_SP_FP32_BT        = 32;
constexpr int MHC_SP_FP32_THREADS   = 256;  // 8 warps: 2 token-groups x 4x K-split
constexpr int MHC_SP_FP32_KSTEP     = 32;
constexpr int MHC_SP_FP32_SX_STRIDE = 36;   // 144B -> 0 bank conflicts on float4 store & m16n8k8 load

template <typename XScalar>
__global__ void __launch_bounds__(MHC_SP_FP32_THREADS, 3)
    mhc_post_proj_sumsq_singlepass_fp32_kernel(const XScalar* __restrict__ x,
                                               const float* __restrict__ h_res_in,
                                               const float* __restrict__ h_post_in,
                                               const void* __restrict__ y,
                                               const float* __restrict__ mapping,
                                               float* __restrict__ out,
                                               float* __restrict__ partial,
                                               int64_t T,
                                               int64_t x_stride_t,
                                               int64_t hr_stride_t,
                                               int64_t hp_stride_t,
                                               int64_t y_stride_t,
                                               int64_t out_stride_t,
                                               int64_t map_stride_k,
                                               int     dim,
                                               int     split_c,
                                               int     num_splits,
                                               int     use_gdc,
                                               int     y_is_bf16) {
    __shared__ float s_hr[MHC_SP_FP32_BT][16];
    __shared__ float s_hp[MHC_SP_FP32_BT][4];
    __shared__ float s_sq[2][16];
    __shared__ union {
        struct {
            float s_w[2][4][MHC_SP_FP32_KSTEP][24];
            float s_x[2][4][16][MHC_SP_FP32_SX_STRIDE];
        } comp;
        float s_raw_ks[4][2][16][24];
    } smem;

    const int     tid   = threadIdx.x;
    const int     warp  = tid >> 5;   // 0..7
    const int     lane  = tid & 31;
    const int     t_grp = warp >> 2;  // 0..1 (16 tokens per group)
    const int     ks_id = warp & 3;   // 0..3 (K quarters: 0, 8, 16, 24)
    const int64_t t_cta = static_cast<int64_t>(blockIdx.x) * MHC_SP_FP32_BT;
    const int     pid_s = blockIdx.y;

    if (tid < MHC_SP_FP32_BT) {
        const int64_t t_g = t_cta + tid;
        if (t_g < T) {
            const float* hr_p = h_res_in + t_g * hr_stride_t;
            const float* hp_p = h_post_in + t_g * hp_stride_t;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_hr[tid][i] = hr_p[i];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_hp[tid][i] = hp_p[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_hr[tid][i] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_hp[tid][i] = 0.0f;
            }
        }
    }

    const int num_c_steps = split_c / MHC_SP_FP32_KSTEP;
    if (num_c_steps <= 0) {
        return;
    }
    const int c_start = pid_s * split_c;

    // 4 streams x 32 rows x 6 float4s = 768 float4s across 256 threads = 3/thread.
    auto issue_cp_w_all4 = [&](int dst_stage, int c_row_base) {
#pragma unroll
        for (int rep = 0; rep < 3; ++rep) {
            const int     vid   = tid + rep * MHC_SP_FP32_THREADS;
            const int     j     = vid / 192;
            const int     rem   = vid % 192;
            const int     row   = rem / 6;
            const int     col4  = rem % 6;
            const int64_t k_row = static_cast<int64_t>(j) * dim + c_row_base + row;
            mhc_cp_async_cg_16(&smem.comp.s_w[dst_stage][j][row][col4 * 4],
                               mapping + k_row * map_stride_k + col4 * 4);
        }
    };

    const int     tok4      = lane >> 3;  // 0..3
    const int     c8        = lane & 7;   // 0..7
    const int     tok_in_16 = ks_id * 4 + tok4;
    const int     tok_cta   = t_grp * 16 + tok_in_16;
    const int64_t t_g       = t_cta + tok_cta;
    const bool    t_ok      = (t_g < T);

    const int groupID = lane >> 2;  // 0..7
    const int tig     = lane & 3;   // 0..3
    const int k_off   = ks_id * 8;

    float acc[3][4];
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            acc[nt][d] = 0.0f;
        }
    }
    float sq_acc = 0.0f;

    issue_cp_w_all4(0, c_start);
    mhc_cp_async_commit();
    __syncthreads();  // ensures s_hr & s_hp are visible

    int stage = 0;

    for (int c_idx = 0; c_idx < num_c_steps; ++c_idx) {
        const int c_step_col = c_start + c_idx * MHC_SP_FP32_KSTEP + c8 * 4;
        float     cx0[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
        float     cx1[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
        float     cx2[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
        float     cx3[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
        float     cy[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
        if (t_ok) {
            const XScalar* x_base_row = x + t_g * x_stride_t;
            mhc_load_4_cs(x_base_row + static_cast<int64_t>(0) * dim + c_step_col, cx0);
            mhc_load_4_cs(x_base_row + static_cast<int64_t>(1) * dim + c_step_col, cx1);
            mhc_load_4_cs(x_base_row + static_cast<int64_t>(2) * dim + c_step_col, cx2);
            mhc_load_4_cs(x_base_row + static_cast<int64_t>(3) * dim + c_step_col, cx3);
            if (y_is_bf16) {
                mhc_load_4_cs(reinterpret_cast<const __nv_bfloat16*>(y) + t_g * y_stride_t + c_step_col, cy);
            } else {
                mhc_load_4_cs(reinterpret_cast<const float*>(y) + t_g * y_stride_t + c_step_col, cy);
            }
        }

        // Phase 1: 1 token per thread, 0-conflict store to s_x + streaming store to out
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (t_ok) {
                const float r0 = s_hr[tok_cta][0 * 4 + j];
                const float r1 = s_hr[tok_cta][1 * 4 + j];
                const float r2 = s_hr[tok_cta][2 * 4 + j];
                const float r3 = s_hr[tok_cta][3 * 4 + j];
                const float hp = s_hp[tok_cta][j];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float mixed =
                        __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(r0, cx0[c]), __fmul_rn(r1, cx1[c])),
                                            __fmul_rn(r2, cx2[c])),
                                  __fmul_rn(r3, cx3[c]));
                    v_out[c] = __fadd_rn(__fmul_rn(hp, cy[c]), mixed);
                    sq_acc   = __fadd_rn(sq_acc, __fmul_rn(v_out[c], v_out[c]));
                }
                mhc_stcs_f4(out + t_g * out_stride_t + static_cast<int64_t>(j) * dim + c_step_col,
                            make_float4(v_out[0], v_out[1], v_out[2], v_out[3]));
            }
            *reinterpret_cast<float4*>(&smem.comp.s_x[t_grp][j][tok_in_16][c8 * 4]) =
                make_float4(v_out[0], v_out[1], v_out[2], v_out[3]);
        }

        mhc_cp_async_wait_all();
        __syncthreads();

        if (c_idx + 1 < num_c_steps) {
            issue_cp_w_all4(stage ^ 1, c_start + (c_idx + 1) * MHC_SP_FP32_KSTEP);
            mhc_cp_async_commit();
        }

        // Phase 2: 2-term TF32 Tensor Core MMA (only 1 k8 step per stream per warp!)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a0_f = smem.comp.s_x[t_grp][j][groupID][k_off + tig];
            const float a1_f = smem.comp.s_x[t_grp][j][groupID + 8][k_off + tig];
            const float a2_f = smem.comp.s_x[t_grp][j][groupID][k_off + tig + 4];
            const float a3_f = smem.comp.s_x[t_grp][j][groupID + 8][k_off + tig + 4];

            uint32_t a0_hi, a0_lo, a1_hi, a1_lo, a2_hi, a2_lo, a3_hi, a3_lo;
            mhc_split_tf32(a0_f, a0_hi, a0_lo);
            mhc_split_tf32(a1_f, a1_hi, a1_lo);
            mhc_split_tf32(a2_f, a2_hi, a2_lo);
            mhc_split_tf32(a3_f, a3_hi, a3_lo);

#pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const float b0_f = smem.comp.s_w[stage][j][k_off + tig][nt * 8 + groupID];
                const float b1_f = smem.comp.s_w[stage][j][k_off + 4 + tig][nt * 8 + groupID];
                uint32_t    b0_hi, b0_lo, b1_hi, b1_lo;
                mhc_split_tf32(b0_f, b0_hi, b0_lo);
                mhc_split_tf32(b1_f, b1_hi, b1_lo);

                mhc_mma_m16n8k8_tf32(acc[nt], a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
                mhc_mma_m16n8k8_tf32(acc[nt], a0_hi, a1_hi, a2_hi, a3_hi, b0_lo, b1_lo);
                mhc_mma_m16n8k8_tf32(acc[nt], a0_lo, a1_lo, a2_lo, a3_lo, b0_hi, b1_hi);
            }
        }

        stage ^= 1;
        __syncthreads();
    }

    {
        float s = sq_acc;
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        if (c8 == 0) {
            s_sq[t_grp][tok_in_16] = s;
        }
    }

    const int row0 = groupID;
    const int row1 = groupID + 8;
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
        const int col0                       = nt * 8 + 2 * tig;
        const int col1                       = col0 + 1;
        smem.s_raw_ks[ks_id][t_grp][row0][col0] = acc[nt][0];
        smem.s_raw_ks[ks_id][t_grp][row0][col1] = acc[nt][1];
        smem.s_raw_ks[ks_id][t_grp][row1][col0] = acc[nt][2];
        smem.s_raw_ks[ks_id][t_grp][row1][col1] = acc[nt][3];
    }
    __syncthreads();

    if (lane < 25) {
        const int tok_base = ks_id * 4;
#pragma unroll
        for (int tok = 0; tok < 4; ++tok) {
            const int     tok16 = tok_base + tok;
            const int64_t t_out = t_cta + t_grp * 16 + tok16;
            if (t_out < T) {
                const float val = (lane < 24)
                                      ? (smem.s_raw_ks[0][t_grp][tok16][lane] + smem.s_raw_ks[1][t_grp][tok16][lane]
                                         + smem.s_raw_ks[2][t_grp][tok16][lane] + smem.s_raw_ks[3][t_grp][tok16][lane])
                                      : s_sq[t_grp][tok16];
                partial[(t_out * num_splits + pid_s) * 32 + lane] = val;
            }
        }
    }
    if (use_gdc) {
        mhc_gdc_launch_dependents();
    }
}

constexpr int    MHC_SP_K64_BT    = 32;
constexpr int    MHC_SP_K64_KSTEP = 64;
constexpr size_t MHC_SP_K64_SMEM  = (8192 + 6144 + 32 + 512 + 128) * sizeof(float);

// High-throughput prefill Stage-1 (BT=32, KSTEP=64, 2-term BF16 m16n8k16, 60KB dynamic SMEM, STACK:0).
template <typename XScalar, typename YScalar>
__global__ void __launch_bounds__(MHC_SP_FP32_THREADS, 3)
    mhc_post_proj_sumsq_sp_fp32_k64_kernel(const XScalar* __restrict__ x,
                                           const float* __restrict__ h_res_in,
                                           const float* __restrict__ h_post_in,
                                           const YScalar* __restrict__ y,
                                           const float* __restrict__ mapping,
                                           float* __restrict__ out,
                                           float* __restrict__ partial,
                                           int64_t T,
                                           int64_t x_stride_t,
                                           int64_t hr_stride_t,
                                           int64_t hp_stride_t,
                                           int64_t y_stride_t,
                                           int64_t out_stride_t,
                                           int64_t map_stride_k,
                                           int     dim,
                                           int     split_c,
                                           int     num_splits,
                                           int     use_gdc) {
    extern __shared__ uint32_t dyn_smem[];
    float*                     s_x  = reinterpret_cast<float*>(dyn_smem);
    float*                     s_w  = s_x + 8192;
    float*                     s_sq = s_w + 6144;
    float*                     s_hr = s_sq + 32;
    float*                     s_hp = s_hr + 512;

    const int     tid   = threadIdx.x;
    const int     warp  = tid >> 5;
    const int     lane  = tid & 31;
    const int     t_grp = warp >> 2;
    const int     kh    = warp & 3;
    const int64_t t_cta = static_cast<int64_t>(blockIdx.x) * MHC_SP_K64_BT;
    const int     pid_s = blockIdx.y;

    if (tid < MHC_SP_K64_BT) {
        const int64_t t_g = t_cta + tid;
        if (t_g < T) {
            const float* hr_p = h_res_in + t_g * hr_stride_t;
            const float* hp_p = h_post_in + t_g * hp_stride_t;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_hr[tid * 16 + i] = hr_p[i];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_hp[tid * 4 + i] = hp_p[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_hr[tid * 16 + i] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_hp[tid * 4 + i] = 0.0f;
            }
        }
    }

    const int num_c_steps = split_c / MHC_SP_K64_KSTEP;
    if (num_c_steps <= 0) {
        return;
    }
    const int c_start = pid_s * split_c;

    auto cp_w = [&](int cb) {
#pragma unroll
        for (int rep = 0; rep < 6; ++rep) {
            const int     vid   = tid + rep * MHC_SP_FP32_THREADS;
            const int     j     = vid / 384;
            const int     rem   = vid % 384;
            const int     r     = rem / 6;
            const int     col4  = rem % 6;
            const int64_t k_row = static_cast<int64_t>(j) * dim + cb + r;
            mhc_cp_async_cg_16(&s_w[(j * 64 + r) * 24 + col4 * 4], mapping + k_row * map_stride_k + col4 * 4);
        }
    };

    const int tok2   = lane >> 4;
    const int c16    = lane & 15;
    const int tok_16 = kh * 2 + tok2;
    const int groupID = lane >> 2;
    const int tig     = lane & 3;
    const int k_off   = kh * 16;

    float acc[3][4] = {{0.0f}};
    float sq_acc0   = 0.0f;
    float sq_acc1   = 0.0f;
    __syncthreads();

    for (int c_idx = 0; c_idx < num_c_steps; ++c_idx) {
        const int cb    = c_start + c_idx * MHC_SP_K64_KSTEP;
        cp_w(cb);
        mhc_cp_async_commit();
        const int c_col = cb + c16 * 4;
#pragma unroll 1
        for (int ti = 0; ti < 2; ++ti) {
            const int     tk16  = ti * 8 + tok_16;
            const int     tok32 = t_grp * 16 + tk16;
            const int64_t t_g   = t_cta + tok32;
            const int     sc16  = c16 ^ (tk16 & 15);
            if (t_g < T) {
                float          t_sq       = (ti == 0) ? sq_acc0 : sq_acc1;
                const XScalar* x_base_row = x + t_g * x_stride_t;
                float          x0[4], x1[4], x2[4], x3[4], cy[4];
                mhc_load_4_cs(x_base_row + static_cast<int64_t>(0) * dim + c_col, x0);
                mhc_load_4_cs(x_base_row + static_cast<int64_t>(1) * dim + c_col, x1);
                mhc_load_4_cs(x_base_row + static_cast<int64_t>(2) * dim + c_col, x2);
                mhc_load_4_cs(x_base_row + static_cast<int64_t>(3) * dim + c_col, x3);
                mhc_load_4_cs(y + t_g * y_stride_t + c_col, cy);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float r0  = s_hr[tok32 * 16 + j];
                    const float r1  = s_hr[tok32 * 16 + 4 + j];
                    const float r2  = s_hr[tok32 * 16 + 8 + j];
                    const float r3  = s_hr[tok32 * 16 + 12 + j];
                    const float hpv = s_hp[tok32 * 4 + j];
                    float       vo[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float m = __fadd_rn(
                            __fadd_rn(__fadd_rn(__fmul_rn(r0, x0[c]), __fmul_rn(r1, x1[c])), __fmul_rn(r2, x2[c])),
                            __fmul_rn(r3, x3[c]));
                        vo[c] = __fadd_rn(__fmul_rn(hpv, cy[c]), m);
                        t_sq  = __fadd_rn(t_sq, __fmul_rn(vo[c], vo[c]));
                    }
                    mhc_stcs_f4(out + t_g * out_stride_t + static_cast<int64_t>(j) * dim + c_col,
                                make_float4(vo[0], vo[1], vo[2], vo[3]));
                    *reinterpret_cast<float4*>(&s_x[((t_grp * 4 + j) * 16 + tk16) * 64 + sc16 * 4]) =
                        make_float4(vo[0], vo[1], vo[2], vo[3]);
                }
                if (ti == 0) {
                    sq_acc0 = t_sq;
                } else {
                    sq_acc1 = t_sq;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    *reinterpret_cast<float4*>(&s_x[((t_grp * 4 + j) * 16 + tk16) * 64 + sc16 * 4]) =
                        make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
        mhc_cp_async_wait_all();
        __syncthreads();
        const int ch0    = (k_off >> 2) + (tig >> 1);
        const int sub    = (tig & 1) * 2;
        const int col0_a = (ch0 ^ (groupID & 15)) * 4 + sub;
        const int col0_b = (ch0 ^ ((groupID + 8) & 15)) * 4 + sub;
        const int col8_a = ((ch0 + 2) ^ (groupID & 15)) * 4 + sub;
        const int col8_b = ((ch0 + 2) ^ ((groupID + 8) & 15)) * 4 + sub;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const int    sxb = (t_grp * 4 + j) * 16 * 64;
            const float2 ax0 = *reinterpret_cast<const float2*>(&s_x[sxb + groupID * 64 + col0_a]);
            const float2 ax1 = *reinterpret_cast<const float2*>(&s_x[sxb + (groupID + 8) * 64 + col0_b]);
            const float2 ax2 = *reinterpret_cast<const float2*>(&s_x[sxb + groupID * 64 + col8_a]);
            const float2 ax3 = *reinterpret_cast<const float2*>(&s_x[sxb + (groupID + 8) * 64 + col8_b]);
            uint32_t     a0[2], a1[2], a2[2], a3[2];
            mhc_split_bf16_2(ax0.x, ax0.y, a0[0], a0[1]);
            mhc_split_bf16_2(ax1.x, ax1.y, a1[0], a1[1]);
            mhc_split_bf16_2(ax2.x, ax2.y, a2[0], a2[1]);
            mhc_split_bf16_2(ax3.x, ax3.y, a3[0], a3[1]);
            const float* sw = s_w + j * 64 * 24;
#pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const int ncol = nt * 8 + groupID;
                uint32_t  b0[2], b1[2];
                mhc_split_bf16_2(sw[(k_off + 2 * tig) * 24 + ncol], sw[(k_off + 2 * tig + 1) * 24 + ncol], b0[0], b0[1]);
                mhc_split_bf16_2(
                    sw[(k_off + 8 + 2 * tig) * 24 + ncol], sw[(k_off + 8 + 2 * tig + 1) * 24 + ncol], b1[0], b1[1]);
                mhc_mma_m16n8k16_bf16(acc[nt], a0[0], a1[0], a2[0], a3[0], b0[0], b1[0]);
                mhc_mma_m16n8k16_bf16(acc[nt], a0[0], a1[0], a2[0], a3[0], b0[1], b1[1]);
                mhc_mma_m16n8k16_bf16(acc[nt], a0[1], a1[1], a2[1], a3[1], b0[0], b1[0]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
        float s = (ti == 0) ? sq_acc0 : sq_acc1;
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        if (c16 == 0) {
            s_sq[t_grp * 16 + ti * 8 + tok_16] = s;
        }
    }

    float* s_red = s_x;
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
        s_red[((kh * 2 + t_grp) * 16 + groupID) * 24 + nt * 8 + 2 * tig]          = acc[nt][0];
        s_red[((kh * 2 + t_grp) * 16 + groupID) * 24 + nt * 8 + 2 * tig + 1]      = acc[nt][1];
        s_red[((kh * 2 + t_grp) * 16 + groupID + 8) * 24 + nt * 8 + 2 * tig]      = acc[nt][2];
        s_red[((kh * 2 + t_grp) * 16 + groupID + 8) * 24 + nt * 8 + 2 * tig + 1]  = acc[nt][3];
    }
    __syncthreads();

    if (lane < 25) {
        const int tb = kh * 4;
#pragma unroll
        for (int tok = 0; tok < 4; ++tok) {
            const int     tk    = tb + tok;
            const int64_t t_out = t_cta + t_grp * 16 + tk;
            if (t_out < T) {
                const float val = (lane < 24)
                                      ? (s_red[((0 * 2 + t_grp) * 16 + tk) * 24 + lane]
                                         + s_red[((1 * 2 + t_grp) * 16 + tk) * 24 + lane]
                                         + s_red[((2 * 2 + t_grp) * 16 + tk) * 24 + lane]
                                         + s_red[((3 * 2 + t_grp) * 16 + tk) * 24 + lane])
                                      : s_sq[t_grp * 16 + tk];
                partial[(t_out * num_splits + pid_s) * 32 + lane] = val;
            }
        }
    }
    if (use_gdc) {
        mhc_gdc_launch_dependents();
    }
}

bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15) == 0;
}

}  // namespace

void ernie55_mhc_decode_epi(const torch::Tensor& x,
                            const torch::Tensor& partial,
                            const torch::Tensor& alpha,
                            const torch::Tensor& bias,
                            const torch::Tensor& gamma,
                            torch::Tensor&       normed,
                            torch::Tensor&       fp8_out,
                            torch::Tensor&       scale_out,
                            torch::Tensor&       h_post,
                            torch::Tensor&       h_res,
                            torch::Tensor&       aux_out,
                            int64_t              aux_col_off,
                            int64_t              num_splits,
                            int64_t              sinkhorn_iters,
                            double               inv_sqrt_k,
                            double               inv_dim,
                            double               inv_n,
                            double               hc_eps,
                            double               norm_eps,
                            double               quant_eps,
                            bool                 emit_fp8,
                            bool                 scale_ue8m0,
                            bool                 write_aux,
                            bool                 aux_is_f32,
                            bool                 use_pdl) {
    const int64_t T   = x.size(0);
    const int     dim = static_cast<int>(normed.size(1));
    TORCH_CHECK(T > 0, "ernie55_mhc_decode_epi: T must be > 0, got ", T);
    TORCH_CHECK(dim > 0 && dim % 512 == 0 && dim <= 8192, "ernie55_mhc_decode_epi: dim unsupported: ", dim);
    TORCH_CHECK(gamma.scalar_type() == at::kBFloat16 && normed.scalar_type() == at::kBFloat16,
                "ernie55_mhc_decode_epi requires bfloat16 gamma and normed");

    uint8_t* fp8_ptr    = emit_fp8 ? reinterpret_cast<uint8_t*>(fp8_out.data_ptr()) : nullptr;
    uint8_t* scale_ptr  = emit_fp8 ? reinterpret_cast<uint8_t*>(scale_out.data_ptr()) : nullptr;
    uint8_t* aux_ptr    = write_aux ? reinterpret_cast<uint8_t*>(aux_out.data_ptr()) : nullptr;
    int      aux_vec_ok = 0;
    if (write_aux) {
        const uintptr_t base_align = reinterpret_cast<uintptr_t>(aux_ptr);
        const int64_t   stride_t   = aux_out.stride(0);
        if (aux_is_f32) {
            aux_vec_ok = ((base_align & 15) == 0 && (aux_col_off & 3) == 0 && (stride_t & 3) == 0) ? 1 : 0;
        } else {
            aux_vec_ok = ((base_align & 7) == 0 && (aux_col_off & 3) == 0 && (stride_t & 3) == 0) ? 1 : 0;
        }
    }

    cudaLaunchConfig_t  cfg{};
    cudaLaunchAttribute attrs[1];
    cfg.gridDim  = dim3(static_cast<unsigned>(T), 1u, 1u);
    cfg.blockDim = dim3(static_cast<unsigned>(T <= 64 ? MHC_EPI_THREADS : MHC_PREFILL_EPI_THREADS), 1u, 1u);
    cfg.stream   = at::cuda::getCurrentCUDAStream();
    if (use_pdl && at::cuda::getCurrentDeviceProperties()->major >= 9) {
        attrs[0].id                                        = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs                                          = attrs;
        cfg.numAttrs                                       = 1;
    }

    const int64_t fp8_st   = emit_fp8 ? fp8_out.stride(0) : 0;
    const int64_t scale_st = emit_fp8 ? scale_out.stride(0) : 0;
    const int64_t scale_sk = emit_fp8 ? scale_out.stride(1) : 0;
    const int64_t aux_st   = write_aux ? aux_out.stride(0) : 0;

    auto launch_prefill = [&](auto tag_x) -> cudaError_t {
        using XT              = decltype(tag_x);
        const bool defer_sink = (T > 512);
        auto       go         = [&](auto tag_th, auto tag_iters, auto tag_aux, auto tag_defer) -> cudaError_t {
            constexpr int  ET = decltype(tag_th)::value;
            constexpr int  MI = decltype(tag_iters)::value;
            constexpr bool WA = decltype(tag_aux)::value;
            constexpr bool DS = decltype(tag_defer)::value;
            cfg.blockDim      = dim3(static_cast<unsigned>(ET), 1u, 1u);
            cudaError_t kerr  = cudaLaunchKernelEx(&cfg,
                                                  mhc_prefill_epilogue_rmsnorm_kernel<XT, ET, MI, WA, DS>,
                                                  reinterpret_cast<const XT*>(x.data_ptr()),
                                                  reinterpret_cast<const float*>(partial.data_ptr()),
                                                  reinterpret_cast<const float*>(alpha.data_ptr()),
                                                  reinterpret_cast<const float*>(bias.data_ptr()),
                                                  reinterpret_cast<const __nv_bfloat16*>(gamma.data_ptr()),
                                                  reinterpret_cast<__nv_bfloat16*>(normed.data_ptr()),
                                                  fp8_ptr,
                                                  scale_ptr,
                                                  reinterpret_cast<float*>(h_post.data_ptr()),
                                                  reinterpret_cast<float*>(h_res.data_ptr()),
                                                  aux_ptr,
                                                  x.stride(0),
                                                  normed.stride(0),
                                                  fp8_st,
                                                  scale_st,
                                                  scale_sk,
                                                  aux_st,
                                                  aux_col_off,
                                                  dim,
                                                  static_cast<int>(num_splits),
                                                  static_cast<int>(sinkhorn_iters),
                                                  static_cast<float>(inv_sqrt_k),
                                                  static_cast<float>(inv_dim),
                                                  static_cast<float>(inv_n),
                                                  static_cast<float>(hc_eps),
                                                  static_cast<float>(norm_eps),
                                                  static_cast<float>(quant_eps),
                                                  1.0f / 448.0f,
                                                  emit_fp8 ? 1 : 0,
                                                  scale_ue8m0 ? 1 : 0,
                                                  aux_is_f32 ? 1 : 0,
                                                  aux_vec_ok,
                                                  use_pdl ? 1 : 0);
            if constexpr (DS) {
                if (kerr == cudaSuccess) {
                    const unsigned sk_grid = static_cast<unsigned>((T + 15) / 16);
                    mhc_sinkhorn_hpost_kernel<<<dim3(sk_grid, 1u, 1u), dim3(256u, 1u, 1u), 0, cfg.stream>>>(
                        reinterpret_cast<const float*>(partial.data_ptr()),
                        reinterpret_cast<const float*>(alpha.data_ptr()),
                        reinterpret_cast<const float*>(bias.data_ptr()),
                        reinterpret_cast<float*>(h_post.data_ptr()),
                        reinterpret_cast<float*>(h_res.data_ptr()),
                        T,
                        static_cast<int>(num_splits),
                        static_cast<int>(sinkhorn_iters),
                        static_cast<float>(inv_sqrt_k),
                        static_cast<float>(hc_eps));
                    kerr = cudaGetLastError();
                }
            }
            return kerr;
        };
        auto dispatch_defer = [&](auto tag_th, auto tag_iters, auto tag_aux) -> cudaError_t {
            return defer_sink ? go(tag_th, tag_iters, tag_aux, std::true_type{})
                              : go(tag_th, tag_iters, tag_aux, std::false_type{});
        };
        auto dispatch_aux = [&](auto tag_th, auto tag_iters) -> cudaError_t {
            return write_aux ? dispatch_defer(tag_th, tag_iters, std::true_type{})
                             : dispatch_defer(tag_th, tag_iters, std::false_type{});
        };
        if (dim <= 2048) {
            if (T > 2048) {
                return dispatch_aux(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{});
            }
            return dispatch_aux(std::integral_constant<int, 128>{}, std::integral_constant<int, 4>{});
        }
        if (dim <= 4096) {
            return dispatch_aux(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{});
        }
        return dispatch_aux(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{});
    };

    cudaError_t err;
    auto        launch_decode = [&](auto tag_x) -> cudaError_t {
        using XT = decltype(tag_x);
        auto launch_1cta = [&](auto tag_th, auto tag_it) -> cudaError_t {
            constexpr int BT = decltype(tag_th)::value;
            constexpr int MI = decltype(tag_it)::value;
            cfg.blockDim     = dim3(static_cast<unsigned>(BT), 1u, 1u);
            return cudaLaunchKernelEx(&cfg,
                                      mhc_pre_epilogue_rmsnorm_kernel<XT, BT, MI>,
                                      reinterpret_cast<const XT*>(x.data_ptr()),
                                      reinterpret_cast<const float*>(partial.data_ptr()),
                                      reinterpret_cast<const float*>(alpha.data_ptr()),
                                      reinterpret_cast<const float*>(bias.data_ptr()),
                                      reinterpret_cast<const __nv_bfloat16*>(gamma.data_ptr()),
                                      reinterpret_cast<__nv_bfloat16*>(normed.data_ptr()),
                                      fp8_ptr,
                                      scale_ptr,
                                      reinterpret_cast<float*>(h_post.data_ptr()),
                                      reinterpret_cast<float*>(h_res.data_ptr()),
                                      aux_ptr,
                                      x.stride(0),
                                      normed.stride(0),
                                      fp8_st,
                                      scale_st,
                                      scale_sk,
                                      aux_st,
                                      aux_col_off,
                                      dim,
                                      static_cast<int>(num_splits),
                                      static_cast<int>(sinkhorn_iters),
                                      static_cast<float>(inv_sqrt_k),
                                      static_cast<float>(inv_dim),
                                      static_cast<float>(inv_n),
                                      static_cast<float>(hc_eps),
                                      static_cast<float>(norm_eps),
                                      static_cast<float>(quant_eps),
                                      1.0f / 448.0f,
                                      emit_fp8 ? 1 : 0,
                                      scale_ue8m0 ? 1 : 0,
                                      write_aux ? 1 : 0,
                                      aux_is_f32 ? 1 : 0,
                                      aux_vec_ok,
                                      use_pdl ? 1 : 0);
        };
        if (dim <= 2048) {
            return launch_1cta(std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{});
        }
        if (dim <= 4096) {
            return launch_1cta(std::integral_constant<int, 1024>{}, std::integral_constant<int, 1>{});
        }
        return launch_1cta(std::integral_constant<int, 512>{}, std::integral_constant<int, 4>{});
    };

    if (x.scalar_type() == at::kFloat) {
        if (T > 64) {
            err = launch_prefill(float{});
        } else {
            err = launch_decode(float{});
        }
    } else {
        TORCH_CHECK(x.scalar_type() == at::kBFloat16, "ernie55_mhc_decode_epi: x dtype must be fp32/bf16");
        if (T > 64) {
            err = launch_prefill(__nv_bfloat16{});
        } else {
            err = launch_decode(__nv_bfloat16{});
        }
    }
    TORCH_CHECK(err == cudaSuccess, "ernie55_mhc_decode_epi failed: ", cudaGetErrorString(err));
}

bool ernie55_mhc_post_proj_sumsq_singlepass(const torch::Tensor&                x,
                                            const torch::Tensor&                h_res_in,
                                            const torch::Tensor&                h_post_in,
                                            const torch::Tensor&                y,
                                            const torch::Tensor&                mapping,
                                            const std::optional<torch::Tensor>& mapping_bmm,
                                            torch::Tensor&                      out,
                                            torch::Tensor&                      partial,
                                            int64_t                             num_splits,
                                            bool                                use_pdl) {
    (void)mapping_bmm;
    if (!x.is_cuda() || num_splits <= 0) {
        return false;
    }
    const int64_t T = x.size(0);
    if (T <= 0) {
        return true;
    }
    if ((out.size(1) % 4) != 0) {
        return false;
    }
    const int dim = static_cast<int>(out.size(1) / 4);
    if (dim <= 0 || (dim % num_splits) != 0) {
        return false;
    }
    const int split_c = dim / static_cast<int>(num_splits);
    if (x.stride(1) != 1 || y.stride(1) != 1 || out.stride(1) != 1) {
        return false;
    }
    if (y.scalar_type() != at::kFloat && y.scalar_type() != at::kBFloat16) {
        return false;
    }
    const int y_is_bf16 = (y.scalar_type() == at::kBFloat16) ? 1 : 0;
    if (mapping.scalar_type() != at::kFloat || mapping.stride(1) != 1 || (mapping.stride(0) % 4) != 0
        || !is_aligned_16(mapping.data_ptr())) {
        return false;
    }
    if (!partial.is_contiguous() || partial.scalar_type() != at::kFloat || partial.size(0) != T
        || partial.size(1) != num_splits || partial.size(2) != 32) {
        return false;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (out.scalar_type() == at::kFloat) {
        if ((split_c % MHC_SP_FP32_KSTEP) != 0) {
            return false;
        }
        const size_t x_sz = x.element_size();
        const size_t y_sz = y.element_size();
        const bool   x_ok =
            ((reinterpret_cast<uintptr_t>(x.data_ptr()) % (4 * x_sz)) == 0)
            && ((reinterpret_cast<uintptr_t>(y.data_ptr()) % (4 * y_sz)) == 0)
            && (((x.stride(0) * x_sz) % (4 * x_sz)) == 0) && (((y.stride(0) * y_sz) % (4 * y_sz)) == 0)
            && is_aligned_16(out.data_ptr()) && ((out.stride(0) % 4) == 0);
        if (!x_ok) {
            return false;
        }
        if (x.scalar_type() != at::kFloat && x.scalar_type() != at::kBFloat16) {
            return false;
        }

        const bool use_k64 = ((split_c % MHC_SP_K64_KSTEP) == 0) && (T > 64)
                             && (at::cuda::getCurrentDeviceProperties()->major >= 8);
        cudaLaunchConfig_t  cfg{};
        cudaLaunchAttribute attrs[1];
        cfg.blockDim = dim3(static_cast<unsigned>(MHC_SP_FP32_THREADS), 1u, 1u);
        cfg.stream   = stream;
        if (use_pdl && at::cuda::getCurrentDeviceProperties()->major >= 9) {
            attrs[0].id                                        = cudaLaunchAttributeProgrammaticStreamSerialization;
            attrs[0].val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs                                          = attrs;
            cfg.numAttrs                                       = 1;
        }
        cudaError_t err;
        if (use_k64) {
            int dev = 0;
            C10_CUDA_CHECK(cudaGetDevice(&dev));
            auto launch_k64 = [&](auto tag_x, auto tag_y, auto& configured_arr) -> cudaError_t {
                using XT = decltype(tag_x);
                using YT = decltype(tag_y);
                if (dev >= 0 && dev < 64) {
                    if (!configured_arr[dev].load(std::memory_order_acquire)) {
                        cudaFuncSetAttribute(mhc_post_proj_sumsq_sp_fp32_k64_kernel<XT, YT>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(MHC_SP_K64_SMEM));
                        configured_arr[dev].store(true, std::memory_order_release);
                    }
                } else {
                    cudaFuncSetAttribute(mhc_post_proj_sumsq_sp_fp32_k64_kernel<XT, YT>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(MHC_SP_K64_SMEM));
                }
                cfg.gridDim          = dim3(static_cast<unsigned>((T + MHC_SP_K64_BT - 1) / MHC_SP_K64_BT),
                                   static_cast<unsigned>(num_splits),
                                   1u);
                cfg.dynamicSmemBytes = MHC_SP_K64_SMEM;
                return cudaLaunchKernelEx(&cfg,
                                          mhc_post_proj_sumsq_sp_fp32_k64_kernel<XT, YT>,
                                          reinterpret_cast<const XT*>(x.data_ptr()),
                                          reinterpret_cast<const float*>(h_res_in.data_ptr()),
                                          reinterpret_cast<const float*>(h_post_in.data_ptr()),
                                          reinterpret_cast<const YT*>(y.data_ptr()),
                                          reinterpret_cast<const float*>(mapping.data_ptr()),
                                          reinterpret_cast<float*>(out.data_ptr()),
                                          reinterpret_cast<float*>(partial.data_ptr()),
                                          T,
                                          x.stride(0),
                                          h_res_in.stride(0),
                                          h_post_in.stride(0),
                                          y.stride(0),
                                          out.stride(0),
                                          mapping.stride(0),
                                          dim,
                                          split_c,
                                          static_cast<int>(num_splits),
                                          use_pdl ? 1 : 0);
            };
            if (x.scalar_type() == at::kFloat) {
                if (y_is_bf16) {
                    static std::atomic<bool> k64_smem_f32_bf16[64]{};
                    err = launch_k64(float{}, __nv_bfloat16{}, k64_smem_f32_bf16);
                } else {
                    static std::atomic<bool> k64_smem_f32_f32[64]{};
                    err = launch_k64(float{}, float{}, k64_smem_f32_f32);
                }
            } else {
                if (y_is_bf16) {
                    static std::atomic<bool> k64_smem_bf16_bf16[64]{};
                    err = launch_k64(__nv_bfloat16{}, __nv_bfloat16{}, k64_smem_bf16_bf16);
                } else {
                    static std::atomic<bool> k64_smem_bf16_f32[64]{};
                    err = launch_k64(__nv_bfloat16{}, float{}, k64_smem_bf16_f32);
                }
            }
        } else {
            cfg.gridDim = dim3(static_cast<unsigned>((T + MHC_SP_FP32_BT - 1) / MHC_SP_FP32_BT),
                               static_cast<unsigned>(num_splits),
                               1u);
            auto launch_k32 = [&](auto tag_x) -> cudaError_t {
                using XT = decltype(tag_x);
                return cudaLaunchKernelEx(&cfg,
                                          mhc_post_proj_sumsq_singlepass_fp32_kernel<XT>,
                                          reinterpret_cast<const XT*>(x.data_ptr()),
                                          reinterpret_cast<const float*>(h_res_in.data_ptr()),
                                          reinterpret_cast<const float*>(h_post_in.data_ptr()),
                                          y.data_ptr(),
                                          reinterpret_cast<const float*>(mapping.data_ptr()),
                                          reinterpret_cast<float*>(out.data_ptr()),
                                          reinterpret_cast<float*>(partial.data_ptr()),
                                          T,
                                          x.stride(0),
                                          h_res_in.stride(0),
                                          h_post_in.stride(0),
                                          y.stride(0),
                                          out.stride(0),
                                          mapping.stride(0),
                                          dim,
                                          split_c,
                                          static_cast<int>(num_splits),
                                          use_pdl ? 1 : 0,
                                          y_is_bf16);
            };
            err = (x.scalar_type() == at::kFloat) ? launch_k32(float{}) : launch_k32(__nv_bfloat16{});
        }
        TORCH_CHECK(err == cudaSuccess, "ernie55_mhc_post_proj_sumsq_singlepass(fp32) failed: ", cudaGetErrorString(err));
        return true;
    }

    return false;
}

#else

void ernie55_mhc_decode_epi(const torch::Tensor&,
                            const torch::Tensor&,
                            const torch::Tensor&,
                            const torch::Tensor&,
                            const torch::Tensor&,
                            torch::Tensor&,
                            torch::Tensor&,
                            torch::Tensor&,
                            torch::Tensor&,
                            torch::Tensor&,
                            torch::Tensor&,
                            int64_t,
                            int64_t,
                            int64_t,
                            double,
                            double,
                            double,
                            double,
                            double,
                            double,
                            bool,
                            bool,
                            bool,
                            bool,
                            bool) {
    TORCH_CHECK(false, "ernie55_mhc_decode_epi is not supported on ROCm");
}

bool ernie55_mhc_post_proj_sumsq_singlepass(const torch::Tensor&,
                                            const torch::Tensor&,
                                            const torch::Tensor&,
                                            const torch::Tensor&,
                                            const torch::Tensor&,
                                            const std::optional<torch::Tensor>&,
                                            torch::Tensor&,
                                            torch::Tensor&,
                                            int64_t,
                                            bool) {
    return false;
}

#endif  // !defined(USE_ROCM)

}  // namespace rtp_llm
