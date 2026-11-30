#include "rtp_llm/models_py/bindings/cuda/kernels/skinny_bf16_gemm.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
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
    if (pred) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
    } else {
        asm volatile("st.shared.v4.s32 [%0], {0, 0, 0, 0};\n" ::"r"(smem_addr));
    }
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

__device__ __forceinline__ void ldmatrix_x4(uint32_t* reg, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
                 : "r"(smem_addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* reg, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
                 : "r"(smem_addr));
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

// Split-K Tensor Core BF16 GEMM for skinny N (e.g. N=48, 96) and decode M (1..160).
// Supports both row-major W [N, K] (W_COL_MAJOR=false) and col-major W [N, K] i.e. W_kn [K, N] (W_COL_MAJOR=true).
// SINGLE_KT=true specializes single-K-tile splits with 1-stage SMEM and no loop barriers.
// FUSED_REDUCE=true stores directly to BF16 out when split_k == 1 (zero second launch, zero memset node);
// when split_k > 1, partial sums are written to FP32 scratch for warp-shuffle reduction without flag contention.
template<int M_TILE, int N_TILE, bool W_COL_MAJOR, bool SINGLE_KT = false, bool FUSED_REDUCE = true>
__global__ void __launch_bounds__((M_TILE == 16 ? 64 : 128))
    splitk_bf16_gemm_kernel(const __nv_bfloat16* __restrict__ A,
                            const __nv_bfloat16* __restrict__ W,
                            float* __restrict__ partial,
                            __nv_bfloat16* __restrict__ out,
                            const int M,
                            const int N,
                            const int K,
                            const int k_tiles_per_split) {
    static_assert(N_TILE == 32, "N_TILE must be 32");
    constexpr int NUM_THREADS = (M_TILE == 16) ? 64 : 128;
    constexpr int STAGES      = SINGLE_KT ? 1 : 2;

    const int n_block  = blockIdx.x * 32;
    const int m_block  = blockIdx.y * M_TILE;
    const int split_id = blockIdx.z;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int warp_m  = (M_TILE == 16) ? 0 : (warp_id >> 1);
    const int warp_n  = (M_TILE == 16) ? warp_id : (warp_id & 1);
    const int lane    = tid & 31;

    __shared__ __align__(128) __nv_bfloat16 sA[STAGES][M_TILE][64];
    __shared__ __align__(128) __nv_bfloat16 sW[STAGES][W_COL_MAJOR ? 64 : 32][W_COL_MAJOR ? 40 : 64];

    auto issue_stage = [&](int stage, int kt) {
        const int     k_base  = kt * 64;
        constexpr int A_ITERS = (M_TILE * 8) / NUM_THREADS;
#pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            const int idx    = tid + i * NUM_THREADS;
            const int m_loc  = idx >> 3;
            const int kc     = idx & 7;
            const int m_glob = m_block + m_loc;
            const int sw_kc  = kc ^ (m_loc & 7);
            cp_async_ca_16(cvta_shared(&sA[stage][m_loc][sw_kc * 8]),
                           A + static_cast<int64_t>(m_glob) * K + k_base + kc * 8,
                           m_glob < M);
        }
        constexpr int W_ITERS = 256 / NUM_THREADS;
        if constexpr (!W_COL_MAJOR) {
#pragma unroll
            for (int i = 0; i < W_ITERS; ++i) {
                const int idx    = tid + i * NUM_THREADS;
                const int n_loc  = idx >> 3;
                const int kc     = idx & 7;
                const int n_glob = n_block + n_loc;
                const int sw_kc  = kc ^ (n_loc & 7);
                cp_async_ca_16(cvta_shared(&sW[stage][n_loc][sw_kc * 8]),
                               W + static_cast<int64_t>(n_glob) * K + k_base + kc * 8,
                               n_glob < N);
            }
        } else {
#pragma unroll
            for (int i = 0; i < W_ITERS; ++i) {
                const int idx    = tid + i * NUM_THREADS;
                const int k_loc  = idx >> 2;
                const int nc     = idx & 3;
                const int n_glob = n_block + nc * 8;
                cp_async_ca_16(cvta_shared(&sW[stage][k_loc][nc * 8]),
                               W + static_cast<int64_t>(k_base + k_loc) * N + n_glob,
                               n_glob < N);
            }
        }
        cp_async_commit();
    };

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto run_mma = [&](int stage) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kc_base = ks * 2;
            uint32_t  a_reg[4], b_reg[4];
            {
                const int m_loc = warp_m * 16 + (lane & 15);
                const int kc    = kc_base + (lane >> 4);
                ldmatrix_x4(a_reg, cvta_shared(&sA[stage][m_loc][(kc ^ (m_loc & 7)) * 8]));
            }
            if constexpr (!W_COL_MAJOR) {
                const int n_loc = warp_n * 16 + ((lane >> 4) * 8) + (lane & 7);
                const int kc    = kc_base + ((lane >> 3) & 1);
                ldmatrix_x4(b_reg, cvta_shared(&sW[stage][n_loc][(kc ^ (n_loc & 7)) * 8]));
            } else {
                const int k_loc = ks * 16 + (lane & 15);
                const int n_off = warp_n * 16 + (lane >> 4) * 8;
                ldmatrix_x4_trans(b_reg, cvta_shared(&sW[stage][k_loc][n_off]));
            }
            mma_m16n8k16_bf16(c0, a_reg, &b_reg[0]);
            mma_m16n8k16_bf16(c1, a_reg, &b_reg[2]);
        }
    };

    pdl_grid_dependency_sync();

    if constexpr (SINGLE_KT) {
        (void)k_tiles_per_split;
        issue_stage(0, split_id);
        cp_async_wait<0>();
        __syncthreads();
        run_mma(0);
    } else {
        const int k_start = split_id * k_tiles_per_split;
        const int k_end   = k_start + k_tiles_per_split;
        issue_stage(0, k_start);
        int stage = 0;

        for (int kt = k_start; kt < k_end; ++kt) {
            if (kt + 1 < k_end) {
                issue_stage(stage ^ 1, kt + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            run_mma(stage);

            __syncthreads();
            stage ^= 1;
        }
    }

    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int r0         = m_block + warp_m * 16 + group_id;
    const int r1         = r0 + 8;
    const int col0       = n_block + warp_n * 16 + tid_in_grp * 2;
    const int col1       = col0 + 8;

    if constexpr (!FUSED_REDUCE) {
        (void)out;
    }

    if constexpr (FUSED_REDUCE) {
        (void)partial;
        auto write_bf16_pair = [&](int row, int col, float a, float b) {
            if (row < M && col < N) {
                __nv_bfloat162 val;
                val.x = __float2bfloat16_rn(a);
                val.y = __float2bfloat16_rn(b);
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(row) * N + col) = val;
            }
        };
        write_bf16_pair(r0, col0, c0[0], c0[1]);
        write_bf16_pair(r0, col1, c1[0], c1[1]);
        write_bf16_pair(r1, col0, c0[2], c0[3]);
        write_bf16_pair(r1, col1, c1[2], c1[3]);
        pdl_trigger_launch_completion();
        return;
    }

    float* p_base = partial + static_cast<int64_t>(split_id) * M * N;

    if (r0 < M) {
        if (col0 < N) {
            *reinterpret_cast<float2*>(p_base + static_cast<int64_t>(r0) * N + col0) = make_float2(c0[0], c0[1]);
        }
        if (col1 < N) {
            *reinterpret_cast<float2*>(p_base + static_cast<int64_t>(r0) * N + col1) = make_float2(c1[0], c1[1]);
        }
    }
    if (r1 < M) {
        if (col0 < N) {
            *reinterpret_cast<float2*>(p_base + static_cast<int64_t>(r1) * N + col0) = make_float2(c0[2], c0[3]);
        }
        if (col1 < N) {
            *reinterpret_cast<float2*>(p_base + static_cast<int64_t>(r1) * N + col1) = make_float2(c1[2], c1[3]);
        }
    }
    pdl_trigger_launch_completion();
}

template<int SPLIT_K>
__global__ void __launch_bounds__(32)
    splitk_reduce_bf16_kernel(const float* __restrict__ partial,
                              __nv_bfloat16* __restrict__ out,
                              const int M,
                              const int N) {
    const int m = blockIdx.x;
    const int n = blockIdx.y * 32 + threadIdx.x;
    if (n >= N) {
        return;
    }
    const int64_t stride_s = static_cast<int64_t>(M) * N;
    const float*  p        = partial + static_cast<int64_t>(m) * N + n;
    pdl_grid_dependency_sync();
    float         acc      = 0.0f;
#pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        acc += p[s * stride_s];
    }
    out[static_cast<int64_t>(m) * N + n] = __float2bfloat16_rn(acc);
    pdl_trigger_launch_completion();
}

// Higher-CTAs warp-shuffle split-K reduction for large SPLIT_K (>= 40) and small M*N.
template<int SPLIT_K, int COLS_PER_WARP>
__global__ void __launch_bounds__(32)
    splitk_reduce_warp_bf16_kernel(const float* __restrict__ partial,
                                   __nv_bfloat16* __restrict__ out,
                                   const int M,
                                   const int N) {
    static_assert(COLS_PER_WARP == 4 || COLS_PER_WARP == 8, "COLS_PER_WARP must be 4 or 8");
    constexpr int ROWS_PER_WARP = 32 / COLS_PER_WARP;
    const int     m             = blockIdx.x;
    const int     lane          = threadIdx.x;
    const int     col_in_tile   = lane & (COLS_PER_WARP - 1);
    const int     row_in_warp   = lane / COLS_PER_WARP;
    const int     n             = blockIdx.y * COLS_PER_WARP + col_in_tile;
    const int64_t mn_off        = static_cast<int64_t>(m) * N + n;
    const int64_t stride_s      = static_cast<int64_t>(M) * N;

    pdl_grid_dependency_sync();

    float acc = 0.0f;
    if (n < N) {
        const float* p = partial + mn_off;
#pragma unroll
        for (int s = row_in_warp; s < SPLIT_K; s += ROWS_PER_WARP) {
            acc += p[s * stride_s];
        }
    }

#pragma unroll
    for (int offset = 16; offset >= COLS_PER_WARP; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }

    if (row_in_warp == 0 && n < N) {
        out[mn_off] = __float2bfloat16_rn(acc);
    }
    pdl_trigger_launch_completion();
}

}  // namespace

at::Tensor skinny_bf16_gemm_cuda(const at::Tensor& input, const at::Tensor& weight) {
    CHECK_CUDA(input);
    CHECK_CUDA(weight);
    TORCH_CHECK(input.scalar_type() == at::ScalarType::BFloat16
                    && weight.scalar_type() == at::ScalarType::BFloat16,
                "skinny_bf16_gemm: input and weight must be BF16");
    TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && input.device() == weight.device(),
                "skinny_bf16_gemm: input and weight must be 2D on the same CUDA device");
    TORCH_CHECK(input.size(1) == weight.size(1), "skinny_bf16_gemm: inner K mismatch");

    const int64_t M64 = input.size(0);
    const int64_t N64 = weight.size(0);
    const int64_t K64 = input.size(1);
    TORCH_CHECK(K64 > 0 && K64 % 64 == 0 && N64 > 0 && N64 % 8 == 0 && N64 <= 128,
                "skinny_bf16_gemm: requires K % 64 == 0 and 0 < N <= 128 with N % 8 == 0");
    TORCH_CHECK(input.is_contiguous() && (M64 == 0 || reinterpret_cast<std::uintptr_t>(input.data_ptr()) % 16 == 0),
                "skinny_bf16_gemm: input must be contiguous and 16-byte aligned");

    const bool w_row_major = (weight.stride(1) == 1 && weight.stride(0) == K64);
    const bool w_col_major = (weight.stride(0) == 1 && weight.stride(1) == N64);
    TORCH_CHECK((w_row_major || w_col_major) && reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 16 == 0,
                "skinny_bf16_gemm: weight must be 16-byte aligned row-major or col-major");

    const c10::cuda::CUDAGuard device_guard(input.device());
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8,
                "skinny_bf16_gemm: requires Ampere (SM80) or newer");

    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);

    at::Tensor out = at::empty({M, N}, input.options());
    if (M == 0) {
        return out;
    }

    const int  n_tiles       = (N + 31) / 32;
    const int  n_tiles_c4    = (N + 3) / 4;
    const int  n_tiles_c8    = (N + 7) / 8;
    const int  k_total_tiles = K / 64;
    const bool use_m32       = (M > 80);
    const int  m_tiles       = use_m32 ? ((M + 31) / 32) : ((M + 15) / 16);
    const int  base_ctas     = m_tiles * n_tiles;

    int           split_k      = 1;
    constexpr int target       = 144;
    constexpr int candidates[] = {80, 40, 20, 16, 10, 8, 5, 4, 2, 1};
    const bool    allow_sk80   = !use_m32 && (N <= 48 || M * n_tiles_c8 <= 148);
    for (int c : candidates) {
        const int max_ctas = (c == 80 && allow_sk80) ? 320 : ((!use_m32 && c == 40) ? 360 : (target + 16));
        if (k_total_tiles % c == 0 && base_ctas * c <= max_ctas) {
            split_k = c;
            break;
        }
    }
    if (split_k == 1 && k_total_tiles % 5 == 0 && base_ctas * 5 <= 256) {
        split_k = 5;
    }

    const int    k_tiles_per_split = k_total_tiles / split_k;
    cudaStream_t stream            = at::cuda::getCurrentCUDAStream();
    at::Tensor   partial;
    const bool   fused_reduce      = (split_k == 1);
    if (!fused_reduce) {
        partial = at::empty({split_k, M, N}, input.options().dtype(at::kFloat));
    }

    dim3 grid(n_tiles, m_tiles, split_k);
    auto launch_k1 = [&](auto m_tag, auto wcm_tag, auto fused_tag) {
        constexpr int  MT    = decltype(m_tag)::value;
        constexpr bool WCM   = decltype(wcm_tag)::value;
        constexpr bool FUSED = decltype(fused_tag)::value;
        float*         partial_ptr = partial.defined() ? partial.data_ptr<float>() : nullptr;
        __nv_bfloat16* out_ptr     = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        if (k_tiles_per_split == 1) {
            LAUNCH_KERNEL_WITH_PDL((splitk_bf16_gemm_kernel<MT, 32, WCM, true, FUSED>),
                                   grid,
                                   MT == 16 ? 64 : 128,
                                   0,
                                   stream,
                                   reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
                                   reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
                                   partial_ptr,
                                   out_ptr,
                                   M,
                                   N,
                                   K,
                                   k_tiles_per_split);
        } else {
            LAUNCH_KERNEL_WITH_PDL((splitk_bf16_gemm_kernel<MT, 32, WCM, false, FUSED>),
                                   grid,
                                   MT == 16 ? 64 : 128,
                                   0,
                                   stream,
                                   reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
                                   reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
                                   partial_ptr,
                                   out_ptr,
                                   M,
                                   N,
                                   K,
                                   k_tiles_per_split);
        }
    };
    auto dispatch_k1 = [&](auto fused_tag) {
        if (use_m32) {
            if (w_col_major) {
                launch_k1(std::integral_constant<int, 32>{}, std::true_type{}, fused_tag);
            } else {
                launch_k1(std::integral_constant<int, 32>{}, std::false_type{}, fused_tag);
            }
        } else {
            if (w_col_major) {
                launch_k1(std::integral_constant<int, 16>{}, std::true_type{}, fused_tag);
            } else {
                launch_k1(std::integral_constant<int, 16>{}, std::false_type{}, fused_tag);
            }
        }
    };
    if (fused_reduce) {
        dispatch_k1(std::true_type{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }
    dispatch_k1(std::false_type{});

    auto launch_r = [&](auto sk_tag) {
        constexpr int SK = decltype(sk_tag)::value;
        if constexpr (SK >= 40) {
            if (M * n_tiles_c4 <= 180 && (M * n_tiles_c4 <= 148 || base_ctas != 3)) {
                LAUNCH_KERNEL_WITH_PDL((splitk_reduce_warp_bf16_kernel<SK, 4>),
                                       dim3(M, n_tiles_c4),
                                       32,
                                       0,
                                       stream,
                                       partial.data_ptr<float>(),
                                       reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                       M,
                                       N);
                return;
            }
            if (M * n_tiles_c8 <= 148 || (base_ctas >= 4 && M * n_tiles_c8 <= 450)) {
                LAUNCH_KERNEL_WITH_PDL((splitk_reduce_warp_bf16_kernel<SK, 8>),
                                       dim3(M, n_tiles_c8),
                                       32,
                                       0,
                                       stream,
                                       partial.data_ptr<float>(),
                                       reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                       M,
                                       N);
                return;
            }
        }
        LAUNCH_KERNEL_WITH_PDL((splitk_reduce_bf16_kernel<SK>),
                               dim3(M, n_tiles),
                               32,
                               0,
                               stream,
                               partial.data_ptr<float>(),
                               reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                               M,
                               N);
    };
    switch (split_k) {
        case 80:
            launch_r(std::integral_constant<int, 80>{});
            break;
        case 40:
            launch_r(std::integral_constant<int, 40>{});
            break;
        case 20:
            launch_r(std::integral_constant<int, 20>{});
            break;
        case 16:
            launch_r(std::integral_constant<int, 16>{});
            break;
        case 10:
            launch_r(std::integral_constant<int, 10>{});
            break;
        case 8:
            launch_r(std::integral_constant<int, 8>{});
            break;
        case 5:
            launch_r(std::integral_constant<int, 5>{});
            break;
        case 4:
            launch_r(std::integral_constant<int, 4>{});
            break;
        case 2:
            launch_r(std::integral_constant<int, 2>{});
            break;
        default:
            launch_r(std::integral_constant<int, 1>{});
            break;
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace rtp_llm
