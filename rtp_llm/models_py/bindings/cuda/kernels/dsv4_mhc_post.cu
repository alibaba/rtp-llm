// Vectorized CUDA kernel for DeepSeek-V4 mHC post-residual merge.
//
// Computes, for token t in [0, M), output lane o in [0, H), column d in [0, D):
//   out[t, o, d] = bf16(post[t, o] * x[t, d] + sum_{i=0}^{H-1} comb[t, i, o] * residual[t, i, d])
//
// Each thread reads x[t, d..d+7] and all H lanes of residual[t, :, d..d+7] before
// storing any out[t, :, d..d+7], so in-place aliasing (out.data_ptr() == residual.data_ptr())
// is exact and barrier-free. For large M with H == 4 and D in {4096, 7168}, uses a 2-stage
// cp.async.ca double-buffered pipeline (1 CTA per token, 1024 cols/stage) with direct
// global uint4 stores (no output SMEM bounce).

#include "rtp_llm/models_py/bindings/cuda/kernels/dsv4_mhc_post.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>

#ifndef USE_ROCM
#include "rtp_llm/models_py/bindings/cuda/kernels/dsv4_vec_utils.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace torch_ext {

#ifndef USE_ROCM
namespace {

using namespace dsv4_vec;

constexpr int kMaxScalarH = 32;

__device__ __forceinline__ uint32_t mhc_post_h4_pair(uint32_t r0,
                                                     uint32_t r1,
                                                     uint32_t r2,
                                                     uint32_t r3,
                                                     float    x0,
                                                     float    x1,
                                                     float    po,
                                                     float    c0,
                                                     float    c1,
                                                     float    c2,
                                                     float    c3) {
    const float2 fr0 = bf16x2_raw_to_float2(r0);
    const float2 fr1 = bf16x2_raw_to_float2(r1);
    const float2 fr2 = bf16x2_raw_to_float2(r2);
    const float2 fr3 = bf16x2_raw_to_float2(r3);
    const float  a0  = po * x0 + c0 * fr0.x + c1 * fr1.x + c2 * fr2.x + c3 * fr3.x;
    const float  a1  = po * x1 + c0 * fr0.y + c1 * fr1.y + c2 * fr2.y + c3 * fr3.y;
    return float2_to_bf16x2_raw(a0, a1);
}

__device__ __forceinline__ uint4 mhc_post_h4_eval_u4(
    const float xf[8], uint4 ru0, uint4 ru1, uint4 ru2, uint4 ru3, float po, float c0, float c1, float c2, float c3) {
    return make_uint4(mhc_post_h4_pair(ru0.x, ru1.x, ru2.x, ru3.x, xf[0], xf[1], po, c0, c1, c2, c3),
                      mhc_post_h4_pair(ru0.y, ru1.y, ru2.y, ru3.y, xf[2], xf[3], po, c0, c1, c2, c3),
                      mhc_post_h4_pair(ru0.z, ru1.z, ru2.z, ru3.z, xf[4], xf[5], po, c0, c1, c2, c3),
                      mhc_post_h4_pair(ru0.w, ru1.w, ru2.w, ru3.w, xf[6], xf[7], po, c0, c1, c2, c3));
}

__device__ __forceinline__ float load_coeff_f32(const void* __restrict__ ptr, int64_t idx, bool is_bf16) {
    if (is_bf16) {
        __nv_bfloat16_raw b_raw;
        b_raw.x = __ldg(reinterpret_cast<const uint16_t*>(ptr) + idx);
        return __bfloat162float(__nv_bfloat16(b_raw));
    }
    return __ldg(reinterpret_cast<const float*>(ptr) + idx);
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(dst), "l"(gmem_src) : "memory");
#else
    (void)smem_dst;
    (void)gmem_src;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
#endif
}

template<int64_t D_CONST>
__device__ __forceinline__ void prefetch_h4_tile(
    uint4* sm_x_stage, uint4 (*sm_r_stage)[128], int tid, const __nv_bfloat16* x_src, const __nv_bfloat16* r_src) {
    cp_async_ca_16(&sm_x_stage[tid], x_src);
    cp_async_ca_16(&sm_r_stage[0][tid], r_src);
    cp_async_ca_16(&sm_r_stage[1][tid], r_src + D_CONST);
    cp_async_ca_16(&sm_r_stage[2][tid], r_src + 2 * D_CONST);
    cp_async_ca_16(&sm_r_stage[3][tid], r_src + 3 * D_CONST);
    cp_async_commit();
}

// 2-stage cp.async.ca 1-CTA-per-token kernel for compile-time D (4096 / 7168),
// H == 4, FP32 16B-aligned post/comb, M >= 128.
// Only thread `tid` accesses smem[stage][...][tid], so ZERO __syncthreads() barriers exist.
template<int64_t D_CONST>
__global__ void __launch_bounds__(128, 1) dsv4_mhc_post_h4_cpasync_kernel(const __nv_bfloat16* x_ptr,
                                                                          const __nv_bfloat16* res_ptr,
                                                                          const float* __restrict__ post_ptr,
                                                                          const float* __restrict__ comb_ptr,
                                                                          __nv_bfloat16* out_ptr,
                                                                          int64_t        M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int N_TILES = static_cast<int>(D_CONST >> 10);
    const int64_t t       = static_cast<int64_t>(blockIdx.x);
    if (t >= M) {
        return;
    }

    __shared__ __align__(16) uint4 sm_x[2][128];
    __shared__ __align__(16) uint4 sm_r[2][4][128];

    const int            tid   = static_cast<int>(threadIdx.x);
    const int64_t        col0  = static_cast<int64_t>(tid) * 8;
    const __nv_bfloat16* x_row = x_ptr + t * D_CONST + col0;
    const __nv_bfloat16* r_row = res_ptr + t * (4 * D_CONST) + col0;
    __nv_bfloat16*       o_row = out_ptr + t * (4 * D_CONST) + col0;

    prefetch_h4_tile<D_CONST>(sm_x[0], sm_r[0], tid, x_row, r_row);
    if constexpr (N_TILES >= 2) {
        prefetch_h4_tile<D_CONST>(sm_x[1], sm_r[1], tid, x_row + 1024, r_row + 1024);
    }

    const float4 p4   = __ldg(reinterpret_cast<const float4*>(post_ptr + t * 4));
    const float  p[4] = {p4.x, p4.y, p4.z, p4.w};
    union {
        float4 v[4];
        float  f[16];
    } c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        c.v[i] = __ldg(reinterpret_cast<const float4*>(comb_ptr + t * 16 + i * 4));
    }

#pragma unroll 1
    for (int tile = 0; tile < N_TILES; ++tile) {
        const int cur = tile & 1;
        if (tile + 1 < N_TILES) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }

        const uint4 xu  = sm_x[cur][tid];
        const uint4 ru0 = sm_r[cur][0][tid];
        const uint4 ru1 = sm_r[cur][1][tid];
        const uint4 ru2 = sm_r[cur][2][tid];
        const uint4 ru3 = sm_r[cur][3][tid];

        if (tile + 2 < N_TILES) {
            const int64_t off_n = static_cast<int64_t>(tile + 2) * 1024;
            prefetch_h4_tile<D_CONST>(sm_x[cur], sm_r[cur], tid, x_row + off_n, r_row + off_n);
        }

        float xf[8];
        unpack_u4_bf16(xu, xf);
        uint4 out_u[4];
#pragma unroll
        for (int o = 0; o < 4; ++o) {
            out_u[o] = mhc_post_h4_eval_u4(xf, ru0, ru1, ru2, ru3, p[o], c.f[o], c.f[4 + o], c.f[8 + o], c.f[12 + o]);
        }

        const int64_t off_c                                    = static_cast<int64_t>(tile) * 1024;
        *reinterpret_cast<uint4*>(o_row + off_c)               = out_u[0];
        *reinterpret_cast<uint4*>(o_row + D_CONST + off_c)     = out_u[1];
        *reinterpret_cast<uint4*>(o_row + 2 * D_CONST + off_c) = out_u[2];
        *reinterpret_cast<uint4*>(o_row + 3 * D_CONST + off_c) = out_u[3];
    }
#else
    (void)x_ptr;
    (void)res_ptr;
    (void)post_ptr;
    (void)comb_ptr;
    (void)out_ptr;
    (void)M;
#endif
}

// Fast 128-bit direct kernel for H == 4, 16-byte aligned pointers, D % 8 == 0.
__global__ void dsv4_mhc_post_h4_vec8_kernel(const __nv_bfloat16* x_ptr,
                                             const __nv_bfloat16* res_ptr,
                                             const void* __restrict__ post_ptr,
                                             const void* __restrict__ comb_ptr,
                                             __nv_bfloat16* out_ptr,
                                             int64_t        M,
                                             int64_t        D,
                                             int64_t        D_vec,
                                             FastStrideDiv  fdiv_tiles,
                                             bool           post_is_bf16,
                                             bool           comb_is_bf16) {
    __shared__ float sm_post[4];
    __shared__ float sm_comb[16];

    const int64_t total_work = M * fdiv_tiles.stride;
    for (int64_t work = static_cast<int64_t>(blockIdx.x); work < total_work; work += static_cast<int64_t>(gridDim.x)) {
        if (work != static_cast<int64_t>(blockIdx.x)) {
            __syncthreads();
        }
        int64_t t = 0, tile_idx = 0;
        fdiv_tiles.divmod(work, t, tile_idx);

        if (threadIdx.x < 4) {
            sm_post[threadIdx.x] = load_coeff_f32(post_ptr, t * 4 + threadIdx.x, post_is_bf16);
        }
        if (threadIdx.x < 16) {
            sm_comb[threadIdx.x] = load_coeff_f32(comb_ptr, t * 16 + threadIdx.x, comb_is_bf16);
        }
        __syncthreads();

        const int64_t v = tile_idx * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x);
        if (v >= D_vec) {
            continue;
        }
        const int64_t        col   = v * 8;
        const __nv_bfloat16* x_row = x_ptr + t * D;
        const __nv_bfloat16* r_row = res_ptr + t * 4 * D;
        __nv_bfloat16*       o_row = out_ptr + t * 4 * D;

        const uint4 xu  = *reinterpret_cast<const uint4*>(x_row + col);
        const uint4 ru0 = *reinterpret_cast<const uint4*>(r_row + col);
        const uint4 ru1 = *reinterpret_cast<const uint4*>(r_row + D + col);
        const uint4 ru2 = *reinterpret_cast<const uint4*>(r_row + 2 * D + col);
        const uint4 ru3 = *reinterpret_cast<const uint4*>(r_row + 3 * D + col);

        float xf[8];
        unpack_u4_bf16(xu, xf);

#pragma unroll
        for (int o = 0; o < 4; ++o) {
            *reinterpret_cast<uint4*>(o_row + o * D + col) = mhc_post_h4_eval_u4(
                xf, ru0, ru1, ru2, ru3, sm_post[o], sm_comb[o], sm_comb[4 + o], sm_comb[8 + o], sm_comb[12 + o]);
        }
    }
}

// Scalar BF16 fallback kernel for H != 4, D % 8 != 0, or unaligned views.
__global__ void dsv4_mhc_post_scalar_kernel(const __nv_bfloat16* x_ptr,
                                            const __nv_bfloat16* res_ptr,
                                            const void* __restrict__ post_ptr,
                                            const void* __restrict__ comb_ptr,
                                            __nv_bfloat16* out_ptr,
                                            int64_t        M,
                                            int            H,
                                            int64_t        D,
                                            FastStrideDiv  fdiv_tiles,
                                            bool           post_is_bf16,
                                            bool           comb_is_bf16) {
    const int64_t total_work = M * fdiv_tiles.stride;
    for (int64_t work = static_cast<int64_t>(blockIdx.x); work < total_work; work += static_cast<int64_t>(gridDim.x)) {
        int64_t t = 0, tile_idx = 0;
        fdiv_tiles.divmod(work, t, tile_idx);

        const int64_t d = tile_idx * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x);
        if (d >= D) {
            continue;
        }

        const float   xv     = __bfloat162float(x_ptr[t * D + d]);
        const int64_t r_off  = t * static_cast<int64_t>(H) * D + d;
        const bool    cached = (H <= kMaxScalarH);
        float         r_cache[kMaxScalarH];
        if (cached) {
            for (int i = 0; i < H; ++i) {
                r_cache[i] = __bfloat162float(res_ptr[r_off + static_cast<int64_t>(i) * D]);
            }
        }
        // Uncached path (H > kMaxScalarH) is only safe when out does not alias residual (checked on host).
        for (int o = 0; o < H; ++o) {
            float acc = load_coeff_f32(post_ptr, t * H + o, post_is_bf16) * xv;
            for (int i = 0; i < H; ++i) {
                const float rv = cached ? r_cache[i] : __bfloat162float(res_ptr[r_off + static_cast<int64_t>(i) * D]);
                acc += load_coeff_f32(comb_ptr, t * H * H + i * H + o, comb_is_bf16) * rv;
            }
            out_ptr[r_off + static_cast<int64_t>(o) * D] = __float2bfloat16_rn(acc);
        }
    }
}

bool ranges_overlap(uintptr_t a_start, size_t a_bytes, uintptr_t b_start, size_t b_bytes) {
    return a_bytes > 0 && b_bytes > 0 && a_start < (b_start + b_bytes) && b_start < (a_start + a_bytes);
}

size_t tensor_bytes(const torch::Tensor& t) {
    return static_cast<size_t>(t.numel()) * t.element_size();
}

int make_tile_grid(int64_t M, int64_t width, int threads, FastStrideDiv& fdiv) {
    const int64_t col_tiles = (width + threads - 1) / threads;
    fdiv                    = make_fast_div(M * col_tiles, col_tiles);
    return static_cast<int>(std::min<int64_t>(M * col_tiles, 2097152LL));
}

}  // namespace
#endif  // USE_ROCM

void dsv4_mhc_post_fwd(const torch::Tensor& x,
                       const torch::Tensor& residual,
                       const torch::Tensor& post,
                       const torch::Tensor& comb,
                       torch::Tensor&       out) {
#ifndef USE_ROCM
    const auto dev = x.device();
    TORCH_CHECK(x.is_cuda() && residual.is_cuda() && post.is_cuda() && comb.is_cuda() && out.is_cuda()
                    && residual.device() == dev && post.device() == dev && comb.device() == dev && out.device() == dev,
                "dsv4_mhc_post_fwd requires all tensors on the same CUDA device");
    at::cuda::CUDAGuard device_guard(dev);
    TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() && post.is_contiguous() && comb.is_contiguous()
                    && out.is_contiguous(),
                "dsv4_mhc_post_fwd requires contiguous tensors");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && residual.scalar_type() == torch::kBFloat16
                    && out.scalar_type() == torch::kBFloat16
                    && (post.scalar_type() == torch::kFloat32 || post.scalar_type() == torch::kBFloat16)
                    && (comb.scalar_type() == torch::kFloat32 || comb.scalar_type() == torch::kBFloat16),
                "dsv4_mhc_post_fwd requires bfloat16 x/residual/out and float32/bfloat16 post/comb");
    TORCH_CHECK(x.dim() >= 2 && residual.dim() == x.dim() + 1 && out.sizes() == residual.sizes()
                    && (post.dim() == x.dim() || post.dim() == x.dim() + 1) && comb.dim() == x.dim() + 1,
                "dsv4_mhc_post_fwd invalid tensor ranks or out/residual shape mismatch");

    const int64_t prefix_dims = x.dim() - 1;
    int64_t       M           = 1;
    for (int64_t i = 0; i < prefix_dims; ++i) {
        const int64_t sz = x.size(i);
        TORCH_CHECK(residual.size(i) == sz && post.size(i) == sz && comb.size(i) == sz,
                    "dsv4_mhc_post_fwd leading dim mismatch");
        M *= sz;
    }
    const int64_t H_i64 = residual.size(-2), D = x.size(-1);
    TORCH_CHECK(residual.size(-1) == D && H_i64 >= 1 && D >= 0 && post.size(prefix_dims) == H_i64
                    && (post.dim() == x.dim() || post.size(prefix_dims + 1) == 1) && comb.size(prefix_dims) == H_i64
                    && comb.size(prefix_dims + 1) == H_i64,
                "dsv4_mhc_post_fwd trailing dim / hc_mult mismatch");
    if (M == 0 || D == 0) {
        return;
    }

    const int  H        = static_cast<int>(H_i64);
    const auto x_addr   = reinterpret_cast<uintptr_t>(x.data_ptr());
    const auto r_addr   = reinterpret_cast<uintptr_t>(residual.data_ptr());
    const auto p_addr   = reinterpret_cast<uintptr_t>(post.data_ptr());
    const auto c_addr   = reinterpret_cast<uintptr_t>(comb.data_ptr());
    const auto o_addr   = reinterpret_cast<uintptr_t>(out.data_ptr());
    const auto o_bytes  = tensor_bytes(out);
    const bool alias_r  = (o_addr == r_addr);
    const bool alias_x1 = (H == 1 && o_addr == x_addr);
    TORCH_CHECK(alias_r || !ranges_overlap(o_addr, o_bytes, r_addr, tensor_bytes(residual)),
                "dsv4_mhc_post_fwd does not support shifted out/residual memory overlap");
    TORCH_CHECK(alias_x1 || !ranges_overlap(o_addr, o_bytes, x_addr, tensor_bytes(x)),
                "dsv4_mhc_post_fwd does not support out/x memory overlap");
    TORCH_CHECK(!ranges_overlap(o_addr, o_bytes, p_addr, tensor_bytes(post)),
                "dsv4_mhc_post_fwd does not support out/post memory overlap");
    TORCH_CHECK(!ranges_overlap(o_addr, o_bytes, c_addr, tensor_bytes(comb)),
                "dsv4_mhc_post_fwd does not support out/comb memory overlap");

    const auto* x_ptr        = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* r_ptr        = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr());
    auto*       o_ptr        = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const void* p_ptr        = post.data_ptr();
    const void* c_ptr        = comb.data_ptr();
    const bool  post_is_bf16 = (post.scalar_type() == torch::kBFloat16);
    const bool  comb_is_bf16 = (comb.scalar_type() == torch::kBFloat16);
    const bool  can_h4_vec8 =
        (H == 4) && ((D & 7LL) == 0) && is_aligned(x_ptr, 16) && is_aligned(r_ptr, 16) && is_aligned(o_ptr, 16);
    const bool can_regpipe = (at::cuda::getCurrentDeviceProperties()->major >= 8) && can_h4_vec8 && (M >= 128)
                             && !post_is_bf16 && !comb_is_bf16 && is_aligned(p_ptr, 16) && is_aligned(c_ptr, 16)
                             && (D == 4096 || D == 7168);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();

    if (can_regpipe) {
        const int grid_x = static_cast<int>(M);
        if (D == 4096) {
            dsv4_mhc_post_h4_cpasync_kernel<4096><<<grid_x, 128, 0, stream>>>(
                x_ptr, r_ptr, reinterpret_cast<const float*>(p_ptr), reinterpret_cast<const float*>(c_ptr), o_ptr, M);
        } else {
            dsv4_mhc_post_h4_cpasync_kernel<7168><<<grid_x, 128, 0, stream>>>(
                x_ptr, r_ptr, reinterpret_cast<const float*>(p_ptr), reinterpret_cast<const float*>(c_ptr), o_ptr, M);
        }
    } else if (can_h4_vec8) {
        const int64_t D_vec   = D >> 3;
        const int     threads = M <= 8 ? 32 : (M <= 64 ? 64 : 128);
        FastStrideDiv fdiv{};
        const int     grid_x = make_tile_grid(M, D_vec, threads, fdiv);
        dsv4_mhc_post_h4_vec8_kernel<<<grid_x, threads, 0, stream>>>(
            x_ptr, r_ptr, p_ptr, c_ptr, o_ptr, M, D, D_vec, fdiv, post_is_bf16, comb_is_bf16);
    } else {
        TORCH_CHECK(!alias_r || H <= kMaxScalarH, "dsv4_mhc_post_fwd in-place scalar fallback supports H <= 32");
        const int     threads = D <= 256 ? 128 : 256;
        FastStrideDiv fdiv{};
        const int     grid_x = make_tile_grid(M, D, threads, fdiv);
        dsv4_mhc_post_scalar_kernel<<<grid_x, threads, 0, stream>>>(
            x_ptr, r_ptr, p_ptr, c_ptr, o_ptr, M, H, D, fdiv, post_is_bf16, comb_is_bf16);
    }
    check_cuda_err("dsv4_mhc_post_fwd");
#else
    TORCH_CHECK(false, "dsv4_mhc_post_fwd CUDA op is not supported on ROCm");
#endif
}

}  // namespace torch_ext
