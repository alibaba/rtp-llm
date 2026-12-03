#include "rtp_llm/models_py/bindings/cuda/kernels/skinny_bf16_gemm.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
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

__device__ __forceinline__ uint32_t cvta_shared(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_ca_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (pred) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
    else asm volatile("st.shared.v4.s32 [%0], {0, 0, 0, 0};\n" ::"r"(smem_addr));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* reg, uint32_t smem_addr, bool trans = false) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3]) : "r"(smem_addr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3]) : "r"(smem_addr));
    }
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float* d, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

template<int M_TILE, int N_TILE, bool W_COL_MAJOR, bool SINGLE_KT = false, int REDUCE_MODE = 1>
__global__ void __launch_bounds__((M_TILE == 16 ? 64 : 128))
    splitk_bf16_gemm_kernel(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W,
                            float* __restrict__ partial, __nv_bfloat16* __restrict__ out,
                            int M, int N, int K, int k_tiles_per_split) {
    static_assert(N_TILE == 32, "N_TILE must be 32");
    constexpr int NUM_THREADS = (M_TILE == 16) ? 64 : 128, STAGES = SINGLE_KT ? 1 : 2;
    const int n_block = blockIdx.x * 32, m_block = blockIdx.y * M_TILE, split_id = blockIdx.z;
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int warp_m = (M_TILE == 16) ? 0 : (warp_id >> 1), warp_n = (M_TILE == 16) ? warp_id : (warp_id & 1);

    __shared__ __align__(128) struct {
        uint16_t sA[STAGES][M_TILE][64];
        uint16_t sW[STAGES][W_COL_MAJOR ? 64 : 32][W_COL_MAJOR ? 40 : 64];
    } smem;

    auto issue_stage = [&](int stage, int kt) {
        const int     k_base  = kt * 64;
        constexpr int A_ITERS = (M_TILE * 8) / NUM_THREADS, W_ITERS = 256 / NUM_THREADS;
#pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            const int idx = tid + i * NUM_THREADS, m_loc = idx >> 3, kc = idx & 7, m_glob = m_block + m_loc;
            cp_async_ca_16(cvta_shared(&smem.sA[stage][m_loc][(kc ^ (m_loc & 7)) * 8]),
                           A + static_cast<int64_t>(m_glob) * K + k_base + kc * 8, m_glob < M);
        }
#pragma unroll
        for (int i = 0; i < W_ITERS; ++i) {
            const int idx = tid + i * NUM_THREADS;
            if constexpr (!W_COL_MAJOR) {
                const int n_loc = idx >> 3, kc = idx & 7, n_glob = n_block + n_loc;
                cp_async_ca_16(cvta_shared(&smem.sW[stage][n_loc][(kc ^ (n_loc & 7)) * 8]),
                               W + static_cast<int64_t>(n_glob) * K + k_base + kc * 8, n_glob < N);
            } else {
                const int k_loc = idx >> 2, nc = idx & 3, n_glob = n_block + nc * 8;
                cp_async_ca_16(cvta_shared(&smem.sW[stage][k_loc][nc * 8]),
                               W + static_cast<int64_t>(k_base + k_loc) * N + n_glob, n_glob < N);
            }
        }
        cp_async_commit();
    };

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto run_mma = [&](int stage) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kc_base = ks * 2, m_loc = warp_m * 16 + (lane & 15), kc = kc_base + (lane >> 4);
            uint32_t  a_reg[4], b_reg[4];
            ldmatrix_x4(a_reg, cvta_shared(&smem.sA[stage][m_loc][(kc ^ (m_loc & 7)) * 8]));
            if constexpr (!W_COL_MAJOR) {
                const int n_loc = warp_n * 16 + ((lane >> 4) * 8) + (lane & 7);
                ldmatrix_x4(b_reg, cvta_shared(&smem.sW[stage][n_loc][((kc_base + ((lane >> 3) & 1)) ^ (n_loc & 7)) * 8]));
            } else {
                ldmatrix_x4(b_reg, cvta_shared(&smem.sW[stage][ks * 16 + (lane & 15)][warp_n * 16 + (lane >> 4) * 8]), true);
            }
            mma_m16n8k16_bf16(c0, a_reg, &b_reg[0]);
            mma_m16n8k16_bf16(c1, a_reg, &b_reg[2]);
        }
    };

    pdl_grid_dependency_sync();
    if constexpr (SINGLE_KT) {
        issue_stage(0, split_id);
        cp_async_wait<0>();
        __syncthreads();
        run_mma(0);
    } else {
        const int k_start = split_id * k_tiles_per_split, k_end = k_start + k_tiles_per_split;
        issue_stage(0, k_start);
        for (int kt = k_start, stage = 0; kt < k_end; ++kt, stage ^= 1) {
            if (kt + 1 < k_end) { issue_stage(stage ^ 1, kt + 1); cp_async_wait<1>(); }
            else { cp_async_wait<0>(); }
            __syncthreads();
            run_mma(stage);
            __syncthreads();
        }
    }

    const int r0 = m_block + warp_m * 16 + (lane >> 2), r1 = r0 + 8;
    const int col0 = n_block + warp_n * 16 + (lane & 3) * 2, col1 = col0 + 8;
    if constexpr (REDUCE_MODE == 1) {
        auto write_bf2 = [&](int row, int col, float a, float b) {
            if (row < M && col < N) {
                __nv_bfloat162 val{__float2bfloat16_rn(a), __float2bfloat16_rn(b)};
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(row) * N + col) = val;
            }
        };
        write_bf2(r0, col0, c0[0], c0[1]); write_bf2(r0, col1, c1[0], c1[1]);
        write_bf2(r1, col0, c0[2], c0[3]); write_bf2(r1, col1, c1[2], c1[3]);
    } else {
        float* p_base = partial + static_cast<int64_t>(split_id) * M * N;
        if (r0 < M) {
            if (col0 < N) *reinterpret_cast<float2*>(p_base + static_cast<int64_t>(r0) * N + col0) = make_float2(c0[0], c0[1]);
            if (col1 < N) *reinterpret_cast<float2*>(p_base + static_cast<int64_t>(r0) * N + col1) = make_float2(c1[0], c1[1]);
        }
        if (r1 < M) {
            if (col0 < N) *reinterpret_cast<float2*>(p_base + static_cast<int64_t>(r1) * N + col0) = make_float2(c0[2], c0[3]);
            if (col1 < N) *reinterpret_cast<float2*>(p_base + static_cast<int64_t>(r1) * N + col1) = make_float2(c1[2], c1[3]);
        }
    }
    pdl_trigger_launch_completion();
}

__global__ void __launch_bounds__(32)
    splitk_reduce_bf16_kernel(const float* __restrict__ partial, __nv_bfloat16* __restrict__ out, int M, int N, int split_k) {
    const int m = blockIdx.x, n = blockIdx.y * 32 + threadIdx.x;
    if (n >= N) return;
    const int64_t stride_s = static_cast<int64_t>(M) * N;
    const float*  p        = partial + static_cast<int64_t>(m) * N + n;
    pdl_grid_dependency_sync();
    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) acc += p[s * stride_s];
    out[static_cast<int64_t>(m) * N + n] = __float2bfloat16_rn(acc);
    pdl_trigger_launch_completion();
}

template<int COLS_PER_WARP>
__global__ void __launch_bounds__(32)
    splitk_reduce_warp_bf16_kernel(const float* __restrict__ partial, __nv_bfloat16* __restrict__ out, int M, int N, int split_k) {
    constexpr int ROWS_PER_WARP = 32 / COLS_PER_WARP;
    const int m = blockIdx.x, lane = threadIdx.x, col_in_tile = lane & (COLS_PER_WARP - 1), row_in_warp = lane / COLS_PER_WARP;
    const int n = blockIdx.y * COLS_PER_WARP + col_in_tile;
    const int64_t mn_off = static_cast<int64_t>(m) * N + n, stride_s = static_cast<int64_t>(M) * N;
    pdl_grid_dependency_sync();
    float acc = 0.0f;
    if (n < N) {
        const float* p = partial + mn_off;
        for (int s = row_in_warp; s < split_k; s += ROWS_PER_WARP) acc += p[s * stride_s];
    }
#pragma unroll
    for (int offset = 16; offset >= COLS_PER_WARP; offset >>= 1) acc += __shfl_down_sync(0xffffffff, acc, offset);
    if (row_in_warp == 0 && n < N) out[mn_off] = __float2bfloat16_rn(acc);
    pdl_trigger_launch_completion();
}

}  // namespace

at::Tensor skinny_bf16_gemm_cuda(const at::Tensor& input, const at::Tensor& weight, int64_t sm90_opt) {
    CHECK_CUDA(input); CHECK_CUDA(weight);
    TORCH_CHECK(input.scalar_type() == at::ScalarType::BFloat16 && weight.scalar_type() == at::ScalarType::BFloat16
                    && input.dim() == 2 && weight.dim() == 2 && input.device() == weight.device()
                    && input.size(1) == weight.size(1) && sm90_opt >= 0 && sm90_opt <= 2,
                "skinny_bf16_gemm: invalid tensor shape/dtype/device");
    const int64_t M64 = input.size(0), N64 = weight.size(0), K64 = input.size(1);
    const bool w_row = (weight.stride(1) == 1 && weight.stride(0) == K64);
    const bool w_col = (weight.stride(0) == 1 && weight.stride(1) == N64);
    TORCH_CHECK(K64 > 0 && K64 % 64 == 0 && N64 > 0 && N64 % 8 == 0 && N64 <= 128 && input.is_contiguous()
                    && (M64 == 0 || reinterpret_cast<std::uintptr_t>(input.data_ptr()) % 16 == 0)
                    && (w_row || w_col) && reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 16 == 0,
                "skinny_bf16_gemm: invalid dimensions or alignment");
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto* dev_props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(dev_props->major >= 8, "skinny_bf16_gemm: requires SM80+");

    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    at::Tensor out = at::empty({M, N}, input.options());
    if (M == 0) return out;

    const int  n_tiles = (N + 31) / 32, n_tiles_c4 = (N + 3) / 4, n_tiles_c8 = (N + 7) / 8, k_total_tiles = K / 64;
    const bool use_m32 = (M > 80);
    const int  m_tiles = use_m32 ? ((M + 31) / 32) : ((M + 15) / 16), base_ctas = m_tiles * n_tiles;

    int split_k = 1;
    if (sm90_opt > 0) {
        const int sm_count = std::max(1, dev_props->multiProcessorCount);
        for (int c : {80, 64, 48, 40, 32, 24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2, 1}) {
            if (k_total_tiles % c == 0 && base_ctas * c <= sm_count) { split_k = c; break; }
        }
    } else {
        const bool allow_sk80 = !use_m32 && (N <= 48 || M * n_tiles_c8 <= 148);
        for (int c : {80, 40, 20, 16, 10, 8, 5, 4, 2, 1}) {
            const int max_ctas = (c == 80 && allow_sk80) ? 320 : ((!use_m32 && c == 40) ? 360 : 160);
            if (k_total_tiles % c == 0 && base_ctas * c <= max_ctas) { split_k = c; break; }
        }
        if (split_k == 1 && k_total_tiles % 5 == 0 && base_ctas * 5 <= 256) split_k = 5;
    }

    const int    k_tiles_per_split = k_total_tiles / split_k;
    cudaStream_t stream            = at::cuda::getCurrentCUDAStream();
    at::Tensor   partial           = (split_k > 1) ? at::empty({split_k, M, N}, input.options().dtype(at::kFloat)) : at::Tensor();
    const dim3   grid(n_tiles, m_tiles, split_k);
    auto         launch_k1 = [&](auto m_t, auto wcm_t, auto sk_t, auto red_t) {
        constexpr int MT = decltype(m_t)::value;
        LAUNCH_KERNEL_WITH_PDL(
            (splitk_bf16_gemm_kernel<MT, 32, decltype(wcm_t)::value, decltype(sk_t)::value, decltype(red_t)::value>),
            grid, MT == 16 ? 64 : 128, 0, stream, reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()), partial.defined() ? partial.data_ptr<float>() : nullptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, K, k_tiles_per_split);
    };
    auto dispatch_k1 = [&](auto m_t, auto wcm_t) {
        if (split_k == 1) {
            (k_tiles_per_split == 1) ? launch_k1(m_t, wcm_t, std::true_type{}, std::integral_constant<int, 1>{})
                                     : launch_k1(m_t, wcm_t, std::false_type{}, std::integral_constant<int, 1>{});
        } else {
            (k_tiles_per_split == 1) ? launch_k1(m_t, wcm_t, std::true_type{}, std::integral_constant<int, 0>{})
                                     : launch_k1(m_t, wcm_t, std::false_type{}, std::integral_constant<int, 0>{});
        }
    };
    use_m32 ? (w_col ? dispatch_k1(std::integral_constant<int, 32>{}, std::true_type{})
                     : dispatch_k1(std::integral_constant<int, 32>{}, std::false_type{}))
            : (w_col ? dispatch_k1(std::integral_constant<int, 16>{}, std::true_type{})
                     : dispatch_k1(std::integral_constant<int, 16>{}, std::false_type{}));
    if (split_k == 1) { C10_CUDA_KERNEL_LAUNCH_CHECK(); return out; }

    auto* p_ptr = partial.data_ptr<float>();
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    if (split_k >= 40) {
        if (M * n_tiles_c4 <= 180 && (M * n_tiles_c4 <= 148 || base_ctas != 3)) {
            LAUNCH_KERNEL_WITH_PDL((splitk_reduce_warp_bf16_kernel<4>), dim3(M, n_tiles_c4), 32, 0, stream, p_ptr, o_ptr, M, N, split_k);
        } else if (M * n_tiles_c8 <= 148 || (base_ctas >= 4 && M * n_tiles_c8 <= 450)) {
            LAUNCH_KERNEL_WITH_PDL((splitk_reduce_warp_bf16_kernel<8>), dim3(M, n_tiles_c8), 32, 0, stream, p_ptr, o_ptr, M, N, split_k);
        } else {
            LAUNCH_KERNEL_WITH_PDL(splitk_reduce_bf16_kernel, dim3(M, n_tiles), 32, 0, stream, p_ptr, o_ptr, M, N, split_k);
        }
    } else {
        LAUNCH_KERNEL_WITH_PDL(splitk_reduce_bf16_kernel, dim3(M, n_tiles), 32, 0, stream, p_ptr, o_ptr, M, N, split_k);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace rtp_llm
