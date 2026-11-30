#include "rtp_llm/models_py/bindings/cuda/kernels/fp8_splitk_utils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "rtp_llm/models_py/bindings/cuda/kernels/util.h"

namespace rtp_llm {
namespace {

template<bool BYTE_ALIGNED_SLICE>
__global__ void splitk_repack_ue8m0_scales_kernel(const uint32_t* __restrict__ in_s,
                                                  uint32_t* __restrict__ out_backing,
                                                  int64_t M,
                                                  int64_t aligned_M_in,
                                                  int64_t aligned_M_out,
                                                  int     split_k,
                                                  int     g_slice,
                                                  int     k_packed_slice) {
    const int64_t idx   = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(split_k) * k_packed_slice * M;
    if (idx >= total) {
        return;
    }
    const int64_t m   = idx % M;
    const int64_t rem = idx / M;
    const int     p   = static_cast<int>(rem % k_packed_slice);
    const int     s   = static_cast<int>(rem / k_packed_slice);

    uint32_t packed = 0;
    if constexpr (BYTE_ALIGNED_SLICE) {
        const int g_col_in = (s * (g_slice >> 2)) + p;
        packed             = in_s[static_cast<int64_t>(g_col_in) * aligned_M_in + m];
    } else {
        const int g_base = s * g_slice + p * 4;
        const int g_end  = s * g_slice + g_slice;
        const int valid  = g_end - g_base;
        const int nbytes = valid < 4 ? valid : 4;
        // Read byte(s) across at most two column-major int32 words.
        const int      col0  = g_base >> 2;
        const int      off0  = g_base & 3;
        const uint32_t word0 = in_s[static_cast<int64_t>(col0) * aligned_M_in + m];
        uint32_t       word1 = 0;
        if (off0 + nbytes > 4) {
            word1 = in_s[static_cast<int64_t>(col0 + 1) * aligned_M_in + m];
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < nbytes) {
                const int      pos  = off0 + b;
                const uint32_t src  = (pos < 4) ? word0 : word1;
                const int      shft = (pos & 3) * 8;
                const uint32_t byte = (src >> shft) & 0xFFu;
                packed |= (byte << (b * 8));
            }
        }
    }

    const int64_t out_off = (static_cast<int64_t>(s) * k_packed_slice + p) * aligned_M_out + m;
    out_backing[out_off]  = packed;
}

template<int S, bool HAS_BIAS>
__global__ void splitk_bf16_reduce_vec8_kernel(const __nv_bfloat16* __restrict__ partials,
                                               const __nv_bfloat16* __restrict__ bias,
                                               __nv_bfloat16* __restrict__ out,
                                               int64_t M,
                                               int64_t N,
                                               int64_t stride_p_m,
                                               int64_t stride_p_s,
                                               int64_t stride_out_m) {
    const int64_t m    = blockIdx.y;
    const int64_t col8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t col  = col8 * 8;
    if (m >= M || col >= N) {
        return;
    }

    float2 acc[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        acc[p] = make_float2(0.0f, 0.0f);
    }

    const __nv_bfloat16* m_base = partials + m * stride_p_m + col;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const int4     v = *reinterpret_cast<const int4*>(m_base + static_cast<int64_t>(s) * stride_p_s);
        __nv_bfloat162 b2[4];
        std::memcpy(b2, &v, sizeof(b2));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f2 = __bfloat1622float2(b2[p]);
            acc[p].x += f2.x;
            acc[p].y += f2.y;
        }
    }

    if constexpr (HAS_BIAS) {
        const int4     bv = *reinterpret_cast<const int4*>(bias + col);
        __nv_bfloat162 bb2[4];
        std::memcpy(bb2, &bv, sizeof(bb2));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 bf2 = __bfloat1622float2(bb2[p]);
            acc[p].x += bf2.x;
            acc[p].y += bf2.y;
        }
    }

    __nv_bfloat162 out_b2[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        out_b2[p] = __float22bfloat162_rn(acc[p]);
    }
    int4 out_i4;
    std::memcpy(&out_i4, out_b2, sizeof(out_i4));
    *reinterpret_cast<int4*>(out + m * stride_out_m + col) = out_i4;
}

template<bool HAS_BIAS>
__global__ void splitk_bf16_reduce_scalar_kernel(const __nv_bfloat16* __restrict__ partials,
                                                 const __nv_bfloat16* __restrict__ bias,
                                                 __nv_bfloat16* __restrict__ out,
                                                 int64_t M,
                                                 int     S,
                                                 int64_t N,
                                                 int64_t stride_p_m,
                                                 int64_t stride_p_s,
                                                 int64_t stride_out_m) {
    const int64_t m   = blockIdx.y;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= M || col >= N) {
        return;
    }
    float                acc    = HAS_BIAS ? __bfloat162float(bias[col]) : 0.0f;
    const __nv_bfloat16* m_base = partials + m * stride_p_m + col;
    for (int s = 0; s < S; ++s) {
        acc += __bfloat162float(m_base[static_cast<int64_t>(s) * stride_p_s]);
    }
    out[m * stride_out_m + col] = __float2bfloat16_rn(acc);
}

}  // namespace

at::Tensor splitk_repack_ue8m0_scales_cuda(const at::Tensor& x_scales,
                                           int64_t           split_k,
                                           int64_t           num_groups_total) {
    CHECK_CUDA(x_scales);
    TORCH_CHECK(x_scales.dim() == 2 && x_scales.scalar_type() == at::ScalarType::Int,
                "splitk_repack_ue8m0_scales: x_scales must be 2D CUDA int32");
    TORCH_CHECK(split_k > 0 && num_groups_total > 0 && (num_groups_total % split_k) == 0,
                "splitk_repack_ue8m0_scales: num_groups_total must be divisible by split_k");

    const int64_t M              = x_scales.size(0);
    const int     S              = static_cast<int>(split_k);
    const int     g_slice        = static_cast<int>(num_groups_total / split_k);
    const int     k_packed_slice = (g_slice + 3) / 4;
    const int64_t aligned_M_out  = (M + 3) / 4 * 4;
    const int64_t expected_cols  = (num_groups_total + 3) / 4;
    TORCH_CHECK(x_scales.size(1) == expected_cols,
                "splitk_repack_ue8m0_scales: x_scales width mismatch");
    TORCH_CHECK(M == 0 || x_scales.stride(0) == 1,
                "splitk_repack_ue8m0_scales: x_scales must be col-major (stride(0) == 1)");

    const c10::cuda::CUDAGuard device_guard(x_scales.device());
    at::Tensor backing = at::empty({S, k_packed_slice, aligned_M_out}, x_scales.options());
    if (M > 0) {
        const int64_t aligned_M_in = x_scales.stride(1);
        TORCH_CHECK(aligned_M_in >= M, "splitk_repack_ue8m0_scales: invalid input stride(1)");
        cudaStream_t  stream = at::cuda::getCurrentCUDAStream();
        const int64_t total  = static_cast<int64_t>(S) * k_packed_slice * M;
        const int     blk    = 256;
        const int64_t grid   = (total + blk - 1) / blk;
        const auto*   in_ptr = reinterpret_cast<const uint32_t*>(x_scales.data_ptr<int32_t>());
        auto*         out_ptr = reinterpret_cast<uint32_t*>(backing.data_ptr<int32_t>());
        if ((g_slice & 3) == 0) {
            splitk_repack_ue8m0_scales_kernel<true><<<static_cast<unsigned int>(grid), blk, 0, stream>>>(
                in_ptr, out_ptr, M, aligned_M_in, aligned_M_out, S, g_slice, k_packed_slice);
        } else {
            splitk_repack_ue8m0_scales_kernel<false><<<static_cast<unsigned int>(grid), blk, 0, stream>>>(
                in_ptr, out_ptr, M, aligned_M_in, aligned_M_out, S, g_slice, k_packed_slice);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // View as [M, S, k_packed_slice] whose permute(1, 0, 2) is [S, M, k_packed_slice] col-major TMA-aligned.
    return backing.slice(/*dim=*/2, /*start=*/0, /*end=*/M).permute({2, 0, 1});
}

at::Tensor splitk_bf16_reduce_cuda(const at::Tensor& partials, const std::optional<at::Tensor>& bias) {
    CHECK_CUDA(partials);
    TORCH_CHECK(partials.dim() == 3 && partials.scalar_type() == at::ScalarType::BFloat16,
                "splitk_bf16_reduce: partials must be 3D CUDA BF16 [M, S, N]");
    TORCH_CHECK(partials.stride(2) == 1, "splitk_bf16_reduce: inner stride must be 1");

    const int64_t M = partials.size(0);
    const int64_t S = partials.size(1);
    const int64_t N = partials.size(2);
    TORCH_CHECK(S >= 1, "splitk_bf16_reduce: S must be >= 1");

    const __nv_bfloat16* bias_ptr = nullptr;
    if (bias.has_value() && bias->defined()) {
        CHECK_CUDA((*bias));
        TORCH_CHECK(bias->device() == partials.device() && bias->scalar_type() == at::ScalarType::BFloat16
                        && bias->is_contiguous()
                        && ((bias->dim() == 1 && bias->size(0) == N)
                            || (bias->dim() == 2 && bias->size(0) == 1 && bias->size(1) == N)),
                    "splitk_bf16_reduce: bias must be contiguous CUDA BF16 [N] or [1, N]");
        bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
    }

    const c10::cuda::CUDAGuard device_guard(partials.device());
    at::Tensor out = at::empty({M, N}, partials.options());
    if (M == 0 || N == 0) {
        return out;
    }

    cudaStream_t         stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* p_ptr  = reinterpret_cast<const __nv_bfloat16*>(partials.data_ptr());
    __nv_bfloat16*       o_ptr  = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    const bool can_vec8 = (N % 8 == 0) && (reinterpret_cast<std::uintptr_t>(p_ptr) % 16 == 0)
                          && (reinterpret_cast<std::uintptr_t>(o_ptr) % 16 == 0)
                          && ((partials.stride(0) % 8) == 0) && ((partials.stride(1) % 8) == 0)
                          && ((bias_ptr == nullptr) || (reinterpret_cast<std::uintptr_t>(bias_ptr) % 16 == 0));

    auto dispatch_vec8 = [&](auto s_tag) {
        constexpr int S_CONST = decltype(s_tag)::value;
        const int64_t n_vec8  = N / 8;
        const dim3    grid(static_cast<unsigned int>((n_vec8 + 63) / 64), static_cast<unsigned int>(M));
        if (bias_ptr != nullptr) {
            splitk_bf16_reduce_vec8_kernel<S_CONST, true><<<grid, 64, 0, stream>>>(
                p_ptr, bias_ptr, o_ptr, M, N, partials.stride(0), partials.stride(1), out.stride(0));
        } else {
            splitk_bf16_reduce_vec8_kernel<S_CONST, false><<<grid, 64, 0, stream>>>(
                p_ptr, nullptr, o_ptr, M, N, partials.stride(0), partials.stride(1), out.stride(0));
        }
    };

    if (can_vec8 && S >= 2 && S <= 4) {
        switch (S) {
            case 2:
                dispatch_vec8(std::integral_constant<int, 2>{});
                break;
            case 3:
                dispatch_vec8(std::integral_constant<int, 3>{});
                break;
            case 4:
                dispatch_vec8(std::integral_constant<int, 4>{});
                break;
        }
    } else {
        const dim3 grid(static_cast<unsigned int>((N + 127) / 128), static_cast<unsigned int>(M));
        if (bias_ptr != nullptr) {
            splitk_bf16_reduce_scalar_kernel<true><<<grid, 128, 0, stream>>>(
                p_ptr, bias_ptr, o_ptr, M, static_cast<int>(S), N, partials.stride(0), partials.stride(1), out.stride(0));
        } else {
            splitk_bf16_reduce_scalar_kernel<false><<<grid, 128, 0, stream>>>(
                p_ptr, nullptr, o_ptr, M, static_cast<int>(S), N, partials.stride(0), partials.stride(1), out.stride(0));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace rtp_llm
