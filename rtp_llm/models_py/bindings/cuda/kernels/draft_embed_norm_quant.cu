#include "rtp_llm/models_py/bindings/cuda/kernels/draft_embed_norm_quant.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <limits>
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

template<int THREADS_PER_SUBWARP, bool IS_MAX>
__device__ __forceinline__ float GroupReduce(float val) {
#pragma unroll
    for (int offset = THREADS_PER_SUBWARP >> 1; offset >= 1; offset >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, val, offset);
        val               = IS_MAX ? fmaxf(val, other) : (val + other);
    }
    return val;
}

__device__ __forceinline__ int4 ld_global_nc(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

template<typename IdxT>
__device__ __forceinline__ const __nv_bfloat16* resolve_half_pointers(
    const IdxT* __restrict__ input_ids, const __nv_bfloat16* __restrict__ embed_weight,
    const __nv_bfloat16* __restrict__ hidden_states, const __nv_bfloat16* __restrict__ embed_norm_w,
    const __nv_bfloat16* __restrict__ hidden_norm_w, const int32_t* __restrict__ mask_ptr, int64_t row, int half,
    int64_t vocab_size, int64_t stride_e_row, int64_t stride_h_row, const __nv_bfloat16*& out_w_ptr,
    bool& out_valid_src) {
    if (half == 0) {
        out_w_ptr         = embed_norm_w;
        const bool ok_m   = (mask_ptr == nullptr) || (mask_ptr[row] != 0);
        const int64_t tok = ok_m ? static_cast<int64_t>(input_ids[row]) : -1;
        out_valid_src     = (tok >= 0 && tok < vocab_size);
        return out_valid_src ? (embed_weight + tok * stride_e_row) : nullptr;
    }
    out_w_ptr     = hidden_norm_w;
    out_valid_src = true;
    return hidden_states + row * stride_h_row;
}

template<bool PLUS_ONE, bool SCALE_UE8M0>
__device__ __forceinline__ void quantize_and_store_group(
    const float2 x_f2[4], const __nv_bfloat162 w_bf2[4], float rstd, float quant_eps, int lane_in_16, int global_group,
    int64_t row, int64_t aligned_M, c10::Float8_e4m3fn* __restrict__ dst_q, void* __restrict__ output_s) {
    float2 y_f2[4];
    float  local_absmax = quant_eps;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 w2 = __bfloat1622float2(w_bf2[p]);
        const float  wx = PLUS_ONE ? (1.0f + w2.x) : w2.x;
        const float  wy = PLUS_ONE ? (1.0f + w2.y) : w2.y;
        const float2 yf = __bfloat1622float2(
            __float22bfloat162_rn(make_float2(x_f2[p].x * rstd * wx, x_f2[p].y * rstd * wy)));
        y_f2[p]      = yf;
        local_absmax = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
    }
    local_absmax = GroupReduce<16, true>(local_absmax);
    float y_scale;
    if constexpr (SCALE_UE8M0) {
        const uint32_t s_bits = __float_as_uint(fmaxf(local_absmax * (1.0f / 448.0f), 1e-10f));
        uint32_t       exp    = min(254u, ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u));
        y_scale               = __uint_as_float((254u - exp) << 23);
        if (lane_in_16 == 0) {
            reinterpret_cast<uint8_t*>(static_cast<uint32_t*>(output_s) + static_cast<int64_t>(global_group >> 2) * aligned_M
                                       + row)[global_group & 3] = static_cast<uint8_t>(exp);
        }
    } else {
        const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
        y_scale           = 1.0f / s_inv;
        if (lane_in_16 == 0) {
            static_cast<float*>(output_s)[static_cast<int64_t>(global_group) * aligned_M + row] = s_inv;
        }
    }

    __nv_fp8x2_storage_t out_fp8x2[4];
    const float2         scale_2 = {y_scale, y_scale};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
        float2 q2 = __fmul2_rn(y_f2[p], scale_2);
#else
        float2 q2 = make_float2(y_f2[p].x * scale_2.x, y_f2[p].y * scale_2.y);
#endif
        q2.x         = fminf(fmaxf(q2.x, -448.0f), 448.0f);
        q2.y         = fminf(fmaxf(q2.y, -448.0f), 448.0f);
        out_fp8x2[p] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
    uint64_t out_u64;
    std::memcpy(&out_u64, out_fp8x2, sizeof(out_u64));
    *reinterpret_cast<uint64_t*>(dst_q) = out_u64;
}

template<typename IdxT, int WARPS_PER_BLOCK, int MAX_ITERS, bool PLUS_ONE, bool SCALE_UE8M0>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
    draft_embed_dual_norm_ue8m0_quant_kernel(const IdxT* __restrict__ input_ids,
                                             const __nv_bfloat16* __restrict__ embed_weight,
                                             const __nv_bfloat16* __restrict__ hidden_states,
                                             const __nv_bfloat16* __restrict__ embed_norm_w,
                                             const __nv_bfloat16* __restrict__ hidden_norm_w,
                                             const int32_t* __restrict__ mask_ptr,
                                             c10::Float8_e4m3fn* __restrict__ output_q,
                                             void* __restrict__ output_s,
                                             int64_t vocab_size,
                                             int64_t stride_e_row,
                                             int64_t stride_h_row,
                                             int64_t stride_q_row,
                                             int64_t aligned_M,
                                             int     half_K,
                                             int     half_ngroups,
                                             float   inv_K,
                                             float   eps,
                                             float   quant_eps) {
    const int64_t       row        = blockIdx.x;
    const int           half       = static_cast<int>(blockIdx.y);
    const int           warp_idx   = threadIdx.x >> 5;
    const int           lane_warp  = threadIdx.x & 31;
    const int           lane_16    = lane_warp & 15;
    const int           half_warp  = lane_warp >> 4;
    c10::Float8_e4m3fn* q_row_ptr  = output_q + row * stride_q_row + static_cast<int64_t>(half) * half_K;

    pdl_grid_dependency_sync();
    const __nv_bfloat16* w_base    = nullptr;
    bool                 valid_src = false;
    const __nv_bfloat16* src_base  = resolve_half_pointers(
        input_ids, embed_weight, hidden_states, embed_norm_w, hidden_norm_w, mask_ptr, row, half, vocab_size,
        stride_e_row, stride_h_row, w_base, valid_src);

    float2 x_f2[MAX_ITERS][4];
    float  s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int g = it * (WARPS_PER_BLOCK * 2) + warp_idx * 2 + half_warp;
        if (g < half_ngroups) {
            if (valid_src) {
                const int4     h_i4 = ld_global_nc(reinterpret_cast<const int4*>(src_base + static_cast<int64_t>(g) * 128 + lane_16 * 8));
                __nv_bfloat162 h_bf2[4];
                std::memcpy(h_bf2, &h_i4, sizeof(h_bf2));
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    x_f2[it][p] = __bfloat1622float2(h_bf2[p]);
                    s0          = fmaf(x_f2[it][p].x, x_f2[it][p].x, s0);
                    s1          = fmaf(x_f2[it][p].y, x_f2[it][p].y, s1);
                }
            } else {
#pragma unroll
                for (int p = 0; p < 4; ++p) x_f2[it][p] = make_float2(0.0f, 0.0f);
            }
        }
    }

    const float sum_sq = GroupReduce<32, false>(s0 + s1);
    __shared__ float smem_reduce[WARPS_PER_BLOCK];
    if (lane_warp == 0) smem_reduce[warp_idx] = sum_sq;
    __syncthreads();
    const float total_sq = GroupReduce<32, false>((lane_warp < WARPS_PER_BLOCK) ? smem_reduce[lane_warp] : 0.0f);
    const float rstd     = rsqrtf(fmaf(total_sq, inv_K, eps));

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int g = it * (WARPS_PER_BLOCK * 2) + warp_idx * 2 + half_warp;
        if (g < half_ngroups) {
            const int64_t  col_off = static_cast<int64_t>(g) * 128 + lane_16 * 8;
            const int4     w_i4    = ld_global_nc(reinterpret_cast<const int4*>(w_base + col_off));
            __nv_bfloat162 w_bf2[4];
            std::memcpy(w_bf2, &w_i4, sizeof(w_bf2));
            quantize_and_store_group<PLUS_ONE, SCALE_UE8M0>(
                x_f2[it], w_bf2, rstd, quant_eps, lane_16, half * half_ngroups + g, row, aligned_M,
                q_row_ptr + col_off, output_s);
        }
    }
    pdl_trigger_launch_completion();
}

}  // namespace

std::tuple<at::Tensor, at::Tensor>
draft_embed_dual_norm_ue8m0_quant_cuda(const at::Tensor&                input_ids,
                                       const at::Tensor&                embed_weight,
                                       const at::Tensor&                hidden_states,
                                       const at::Tensor&                embed_norm_weight,
                                       const at::Tensor&                hidden_norm_weight,
                                       const std::optional<at::Tensor>& text_tokens_mask,
                                       double                           eps,
                                       bool                             plus_one,
                                       bool                             scale_ue8m0) {
    CHECK_CUDA(input_ids);
    CHECK_CUDA(embed_weight);
    CHECK_CUDA(hidden_states);
    CHECK_CUDA(embed_norm_weight);
    CHECK_CUDA(hidden_norm_weight);

    const auto device = hidden_states.device();
    const int64_t M   = hidden_states.size(0);
    const int64_t K64 = hidden_states.size(1);
    TORCH_CHECK(input_ids.device() == device && embed_weight.device() == device && embed_norm_weight.device() == device
                    && hidden_norm_weight.device() == device && input_ids.dim() == 1 && input_ids.stride(0) == 1
                    && (input_ids.scalar_type() == at::ScalarType::Int
                        || input_ids.scalar_type() == at::ScalarType::Long)
                    && input_ids.size(0) == M && hidden_states.dim() == 2
                    && hidden_states.scalar_type() == at::ScalarType::BFloat16 && embed_weight.dim() == 2
                    && embed_weight.scalar_type() == at::ScalarType::BFloat16 && embed_norm_weight.dim() == 1
                    && embed_norm_weight.scalar_type() == at::ScalarType::BFloat16 && hidden_norm_weight.dim() == 1
                    && hidden_norm_weight.scalar_type() == at::ScalarType::BFloat16 && K64 > 0 && K64 % 128 == 0
                    && K64 <= 8192 && embed_weight.size(1) == K64 && embed_norm_weight.size(0) == K64
                    && hidden_norm_weight.size(0) == K64 && hidden_states.stride(1) == 1
                    && embed_weight.stride(1) == 1 && embed_norm_weight.stride(0) == 1
                    && hidden_norm_weight.stride(0) == 1 && hidden_states.stride(0) % 8 == 0
                    && embed_weight.stride(0) % 8 == 0
                    && (M == 0 || reinterpret_cast<std::uintptr_t>(hidden_states.data_ptr()) % 16 == 0)
                    && reinterpret_cast<std::uintptr_t>(embed_weight.data_ptr()) % 16 == 0
                    && reinterpret_cast<std::uintptr_t>(embed_norm_weight.data_ptr()) % 16 == 0
                    && reinterpret_cast<std::uintptr_t>(hidden_norm_weight.data_ptr()) % 16 == 0,
                "draft_embed_dual_norm_ue8m0_quant: invalid tensor dtype/shape/stride/alignment");

    const int32_t* mask_ptr = nullptr;
    if (text_tokens_mask.has_value() && text_tokens_mask->defined() && text_tokens_mask->numel() > 0) {
        CHECK_CUDA((*text_tokens_mask));
        TORCH_CHECK(text_tokens_mask->device() == device && text_tokens_mask->dim() == 1
                        && text_tokens_mask->size(0) == M && text_tokens_mask->stride(0) == 1
                        && text_tokens_mask->scalar_type() == at::ScalarType::Int,
                    "draft_embed_dual_norm_ue8m0_quant: text_tokens_mask must be contiguous CUDA int32 [M]");
        mask_ptr = text_tokens_mask->data_ptr<int32_t>();
    }

    const c10::cuda::CUDAGuard device_guard(device);
    const int                  K            = static_cast<int>(K64);
    const int                  half_ngroups = K / 128;
    const int                  scale_cols   = (2 * half_ngroups + 3) / 4;
    const int                  scale_dim    = scale_ue8m0 ? scale_cols : (2 * half_ngroups);
    const int64_t              aligned_M    = (M + 3) / 4 * 4;

    at::Tensor y_fp8    = at::empty({M, 2 * K}, hidden_states.options().dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor scales_s = at::empty(
        {scale_dim, aligned_M}, hidden_states.options().dtype(scale_ue8m0 ? at::ScalarType::Int : at::ScalarType::Float));
    at::Tensor scales = scales_s.as_strided({M, scale_dim}, {1, M > 0 ? aligned_M : 1});

    if (M > 0) {
        TORCH_CHECK(M <= std::numeric_limits<unsigned int>::max(), "M exceeds CUDA gridIdx.x range");
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const dim3   grid(static_cast<unsigned int>(M), 2);
        auto         dispatch_cfg = [&](auto idx_tag, auto plus_tag, auto ue8m_tag) {
            using IdxT              = decltype(idx_tag);
            constexpr bool PLUS_ONE = decltype(plus_tag)::value;
            constexpr bool UE8M     = decltype(ue8m_tag)::value;
            auto           launch   = [&](auto wb_tag, auto it_tag) {
                constexpr int WB = decltype(wb_tag)::value, IT = decltype(it_tag)::value;
                LAUNCH_KERNEL_WITH_PDL(
                    (draft_embed_dual_norm_ue8m0_quant_kernel<IdxT, WB, IT, PLUS_ONE, UE8M>),
                    grid, WB * 32, 0, stream, input_ids.data_ptr<IdxT>(),
                    reinterpret_cast<const __nv_bfloat16*>(embed_weight.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(embed_norm_weight.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(hidden_norm_weight.data_ptr()),
                    mask_ptr, static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr()), scales_s.data_ptr(),
                    embed_weight.size(0), embed_weight.stride(0), hidden_states.stride(0), y_fp8.stride(0),
                    aligned_M, K, half_ngroups, 1.0f / static_cast<float>(K), static_cast<float>(eps), 1e-4f);
            };
            if (half_ngroups <= 4) {
                launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
            } else if (half_ngroups <= 16) {
                launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
            } else if (half_ngroups <= 32) {
                launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
            } else {
                launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
            }
        };
        auto dispatch_bools = [&](auto idx_tag) {
            plus_one ? (scale_ue8m0 ? dispatch_cfg(idx_tag, std::true_type{}, std::true_type{})
                                    : dispatch_cfg(idx_tag, std::true_type{}, std::false_type{}))
                     : (scale_ue8m0 ? dispatch_cfg(idx_tag, std::false_type{}, std::true_type{})
                                    : dispatch_cfg(idx_tag, std::false_type{}, std::false_type{}));
        };
        (input_ids.scalar_type() == at::ScalarType::Int) ? dispatch_bools(int32_t{}) : dispatch_bools(int64_t{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {y_fp8, scales};
}

}  // namespace rtp_llm
