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

template<int THREADS_PER_SUBWARP>
__device__ __forceinline__ float GroupReduceMax(float val) {
    constexpr unsigned mask = 0xffffffffu;
    if constexpr (THREADS_PER_SUBWARP >= 32) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 16));
    }
    if constexpr (THREADS_PER_SUBWARP >= 16) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 8));
    }
    if constexpr (THREADS_PER_SUBWARP >= 8) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 4));
    }
    if constexpr (THREADS_PER_SUBWARP >= 4) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 2));
    }
    if constexpr (THREADS_PER_SUBWARP >= 2) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 1));
    }
    return val;
}

template<int THREADS_PER_SUBWARP>
__device__ __forceinline__ float GroupReduceSum(float val) {
    constexpr unsigned mask = 0xffffffffu;
    if constexpr (THREADS_PER_SUBWARP >= 32) {
        val += __shfl_xor_sync(mask, val, 16);
    }
    if constexpr (THREADS_PER_SUBWARP >= 16) {
        val += __shfl_xor_sync(mask, val, 8);
    }
    if constexpr (THREADS_PER_SUBWARP >= 8) {
        val += __shfl_xor_sync(mask, val, 4);
    }
    if constexpr (THREADS_PER_SUBWARP >= 4) {
        val += __shfl_xor_sync(mask, val, 2);
    }
    if constexpr (THREADS_PER_SUBWARP >= 2) {
        val += __shfl_xor_sync(mask, val, 1);
    }
    return val;
}

__device__ __forceinline__ float2 fmul2_rn(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return __fmul2_rn(a, b);
#else
    return make_float2(a.x * b.x, a.y * b.y);
#endif
}

__device__ __forceinline__ int4 ld_global_nc(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

template<typename IdxT>
__device__ __forceinline__ const __nv_bfloat16* resolve_half_pointers(const IdxT* __restrict__ input_ids,
                                                                      const __nv_bfloat16* __restrict__ embed_weight,
                                                                      const __nv_bfloat16* __restrict__ hidden_states,
                                                                      const __nv_bfloat16* __restrict__ embed_norm_w,
                                                                      const __nv_bfloat16* __restrict__ hidden_norm_w,
                                                                      const int32_t* __restrict__ mask_ptr,
                                                                      int64_t                      row,
                                                                      int                          half,
                                                                      int64_t                      vocab_size,
                                                                      int64_t                      stride_e_row,
                                                                      int64_t                      stride_h_row,
                                                                      const __nv_bfloat16*&        out_w_ptr,
                                                                      bool&                        out_valid_src) {
    if (half == 0) {
        out_w_ptr      = embed_norm_w;
        const bool m_ok = (mask_ptr == nullptr) || (mask_ptr[row] != 0);
        if (!m_ok) {
            out_valid_src = false;
            return nullptr;
        }
        const int64_t tok = static_cast<int64_t>(input_ids[row]);
        if (tok < 0 || tok >= vocab_size) {
            out_valid_src = false;
            return nullptr;
        }
        out_valid_src = true;
        return embed_weight + tok * stride_e_row;
    }
    out_w_ptr     = hidden_norm_w;
    out_valid_src = true;
    return hidden_states + row * stride_h_row;
}

template<bool PLUS_ONE, bool SCALE_UE8M0>
__device__ __forceinline__ void quantize_and_store_group(const float2         x_f2[4],
                                                         const __nv_bfloat162 w_bf2[4],
                                                         float                rstd,
                                                         float                quant_eps,
                                                         int                  lane_in_16,
                                                         int                  global_group,
                                                         int64_t              row,
                                                         int64_t              aligned_M,
                                                         c10::Float8_e4m3fn* __restrict__ dst_q,
                                                         void* __restrict__ output_s) {
    float2 y_f2[4];
    float  local_absmax = quant_eps;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 w2  = __bfloat1622float2(w_bf2[p]);
        const float  wx  = PLUS_ONE ? (1.0f + w2.x) : w2.x;
        const float  wy  = PLUS_ONE ? (1.0f + w2.y) : w2.y;
        const __nv_bfloat162 ybf =
            __float22bfloat162_rn(make_float2(x_f2[p].x * rstd * wx, x_f2[p].y * rstd * wy));
        const float2 yf = __bfloat1622float2(ybf);
        y_f2[p]         = yf;
        local_absmax    = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
    }

    local_absmax = GroupReduceMax<16>(local_absmax);
    float y_scale;
    if constexpr (SCALE_UE8M0) {
        const float    s_raw      = fmaxf(local_absmax * (1.0f / 448.0f), 1e-10f);
        const uint32_t s_bits     = __float_as_uint(s_raw);
        uint32_t       exp_biased = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
        exp_biased                = exp_biased < 254u ? exp_biased : 254u;
        y_scale                   = __uint_as_float((254u - exp_biased) << 23);

        if (lane_in_16 == 0) {
            const int scale_col                         = global_group >> 2;
            const int byte_idx                          = global_group & 3;
            reinterpret_cast<uint8_t*>(static_cast<uint32_t*>(output_s) + static_cast<int64_t>(scale_col) * aligned_M
                                       + row)[byte_idx] = static_cast<uint8_t>(exp_biased);
        }
    } else {
        const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
        y_scale           = 1.0f / s_inv;
        if (lane_in_16 == 0) {
            static_cast<float*>(output_s)[static_cast<int64_t>(global_group) * aligned_M + row] = s_inv;
        }
    }

    __nv_fp8x2_storage_t out_fp8x2[4];
    const float2         y_scale_2 = {y_scale, y_scale};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 q2    = fmul2_rn(y_f2[p], y_scale_2);
        q2.x         = fminf(fmaxf(q2.x, -448.0f), 448.0f);
        q2.y         = fminf(fmaxf(q2.y, -448.0f), 448.0f);
        out_fp8x2[p] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
    uint64_t out_u64;
    std::memcpy(&out_u64, out_fp8x2, sizeof(out_u64));
    *reinterpret_cast<uint64_t*>(dst_q) = out_u64;
}

// Single-pass 2-groups-per-warp kernel: 16 threads/group (8 elems/thread = 1x int4),
// grid = (M, 2) so decode/MTP small-M gets 2x CTA concurrency across SM90/SM103.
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
    const int64_t row          = blockIdx.x;
    const int     half         = static_cast<int>(blockIdx.y);
    const int     warp_idx     = threadIdx.x >> 5;
    const int     lane_in_warp = threadIdx.x & 31;
    const int     half_warp    = lane_in_warp >> 4;
    const int     lane_in_16   = lane_in_warp & 15;
    const int64_t base_col     = static_cast<int64_t>(half) * half_K;
    const int     base_group   = half * half_ngroups;
    c10::Float8_e4m3fn* q_row_ptr = output_q + row * stride_q_row + base_col;

    // Wait on preceding kernel only right before reading dynamic inputs (input_ids / mask / hidden_states).
    pdl_grid_dependency_sync();

    const __nv_bfloat16* w_base    = nullptr;
    bool                 valid_src = false;
    const __nv_bfloat16* src_base  = resolve_half_pointers(input_ids,
                                                          embed_weight,
                                                          hidden_states,
                                                          embed_norm_w,
                                                          hidden_norm_w,
                                                          mask_ptr,
                                                          row,
                                                          half,
                                                          vocab_size,
                                                          stride_e_row,
                                                          stride_h_row,
                                                          w_base,
                                                          valid_src);

    float2 x_f2[MAX_ITERS][4];
    float  s0 = 0.0f;
    float  s1 = 0.0f;

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int g = it * (WARPS_PER_BLOCK * 2) + warp_idx * 2 + half_warp;
        if (g < half_ngroups) {
            const int64_t col_off = static_cast<int64_t>(g) * 128 + lane_in_16 * 8;
            if (valid_src) {
                const int4 h_i4 = ld_global_nc(reinterpret_cast<const int4*>(src_base + col_off));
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
                for (int p = 0; p < 4; ++p) {
                    x_f2[it][p] = make_float2(0.0f, 0.0f);
                }
            }
        }
    }

    const float sum_sq = GroupReduceSum<32>(s0 + s1);
    __shared__ float smem_reduce[WARPS_PER_BLOCK];
    if (lane_in_warp == 0) {
        smem_reduce[warp_idx] = sum_sq;
    }
    __syncthreads();

    float total_sq = (lane_in_warp < WARPS_PER_BLOCK) ? smem_reduce[lane_in_warp] : 0.0f;
    total_sq       = GroupReduceSum<32>(total_sq);
    const float rstd = rsqrtf(fmaf(total_sq, inv_K, eps));

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int g = it * (WARPS_PER_BLOCK * 2) + warp_idx * 2 + half_warp;
        if (g < half_ngroups) {
            const int64_t  col_off = static_cast<int64_t>(g) * 128 + lane_in_16 * 8;
            const int4     w_i4    = ld_global_nc(reinterpret_cast<const int4*>(w_base + col_off));
            __nv_bfloat162 w_bf2[4];
            std::memcpy(w_bf2, &w_i4, sizeof(w_bf2));
            quantize_and_store_group<PLUS_ONE, SCALE_UE8M0>(x_f2[it],
                                                            w_bf2,
                                                            rstd,
                                                            quant_eps,
                                                            lane_in_16,
                                                            base_group + g,
                                                            row,
                                                            aligned_M,
                                                            q_row_ptr + col_off,
                                                            output_s);
        }
    }
    pdl_trigger_launch_completion();
}

template<typename IdxT, bool PLUS_ONE, bool SCALE_UE8M0>
void launch_draft_embed_dual_norm_ue8m0(const IdxT*          input_ids_ptr,
                                        const __nv_bfloat16* embed_ptr,
                                        const __nv_bfloat16* hidden_ptr,
                                        const __nv_bfloat16* embed_w_ptr,
                                        const __nv_bfloat16* hidden_w_ptr,
                                        const int32_t*       mask_ptr,
                                        c10::Float8_e4m3fn*  q_ptr,
                                        void*                s_ptr,
                                        int64_t              M,
                                        int64_t              vocab_size,
                                        int64_t              stride_e_row,
                                        int64_t              stride_h_row,
                                        int64_t              stride_q_row,
                                        int64_t              aligned_M,
                                        int                  K,
                                        int                  half_ngroups,
                                        float                inv_K,
                                        float                eps,
                                        cudaStream_t         stream) {
    const dim3 grid(static_cast<unsigned int>(M), 2);
    auto       launch = [&](auto wb_tag, auto it_tag) {
        constexpr int WB = decltype(wb_tag)::value;
        constexpr int IT = decltype(it_tag)::value;
        LAUNCH_KERNEL_WITH_PDL((draft_embed_dual_norm_ue8m0_quant_kernel<IdxT, WB, IT, PLUS_ONE, SCALE_UE8M0>),
                               grid,
                               WB * 32,
                               0,
                               stream,
                               input_ids_ptr,
                               embed_ptr,
                               hidden_ptr,
                               embed_w_ptr,
                               hidden_w_ptr,
                               mask_ptr,
                               q_ptr,
                               s_ptr,
                               vocab_size,
                               stride_e_row,
                               stride_h_row,
                               stride_q_row,
                               aligned_M,
                               K,
                               half_ngroups,
                               inv_K,
                               eps,
                               1e-4f);
    };

    if (M <= 160) {
        // 1 iteration per CTA for high decode/MTP concurrency across up to K=8192 (64 groups -> 32 warps).
        if (half_ngroups <= 2) {
            launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        } else if (half_ngroups <= 4) {
            launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
        } else if (half_ngroups <= 8) {
            launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
        } else if (half_ngroups <= 16) {
            launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
        } else if (half_ngroups <= 24) {
            launch(std::integral_constant<int, 12>{}, std::integral_constant<int, 1>{});
        } else if (half_ngroups <= 32) {
            launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
        } else if (half_ngroups <= 40) {
            // Exact fit for Qwen3.5 K=5120 (40 groups -> 20 warps, 640 threads/CTA).
            launch(std::integral_constant<int, 20>{}, std::integral_constant<int, 1>{});
        } else {
            launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{});
        }
    } else {
        // Large-M prefill: keep CTAs <= 512 threads (up to 100% occupancy), 2 iters max for K<=8192.
        if (half_ngroups <= 8) {
            launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
        } else if (half_ngroups <= 16) {
            launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
        } else if (half_ngroups <= 32) {
            launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
        } else if (half_ngroups <= 40) {
            launch(std::integral_constant<int, 10>{}, std::integral_constant<int, 2>{});
        } else {
            launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
        }
    }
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
    TORCH_CHECK(input_ids.device() == device && embed_weight.device() == device
                    && embed_norm_weight.device() == device && hidden_norm_weight.device() == device,
                "draft_embed_dual_norm_ue8m0_quant: all tensors must share the same CUDA device");
    TORCH_CHECK(input_ids.dim() == 1 && input_ids.stride(0) == 1
                    && (input_ids.scalar_type() == at::ScalarType::Int
                        || input_ids.scalar_type() == at::ScalarType::Long),
                "draft_embed_dual_norm_ue8m0_quant: input_ids must be contiguous 1D int32 or int64");
    TORCH_CHECK(hidden_states.dim() == 2 && hidden_states.scalar_type() == at::ScalarType::BFloat16,
                "draft_embed_dual_norm_ue8m0_quant: hidden_states must be 2D CUDA BF16");
    TORCH_CHECK(embed_weight.dim() == 2 && embed_weight.scalar_type() == at::ScalarType::BFloat16,
                "draft_embed_dual_norm_ue8m0_quant: embed_weight must be 2D CUDA BF16");
    TORCH_CHECK(embed_norm_weight.dim() == 1 && embed_norm_weight.scalar_type() == at::ScalarType::BFloat16
                    && hidden_norm_weight.dim() == 1 && hidden_norm_weight.scalar_type() == at::ScalarType::BFloat16,
                "draft_embed_dual_norm_ue8m0_quant: norm weights must be 1D CUDA BF16");

    const int64_t M = hidden_states.size(0);
    const int64_t K64 = hidden_states.size(1);
    TORCH_CHECK(input_ids.size(0) == M, "draft_embed_dual_norm_ue8m0_quant: input_ids length must match M");
    TORCH_CHECK(K64 > 0 && K64 % 128 == 0 && K64 <= 8192 && embed_weight.size(1) == K64
                    && embed_norm_weight.size(0) == K64 && hidden_norm_weight.size(0) == K64,
                "draft_embed_dual_norm_ue8m0_quant: K must be in (0, 8192], divisible by 128, and match weights");
    TORCH_CHECK(hidden_states.stride(1) == 1 && embed_weight.stride(1) == 1 && embed_norm_weight.stride(0) == 1
                    && hidden_norm_weight.stride(0) == 1,
                "draft_embed_dual_norm_ue8m0_quant: inner strides must be 1");
    TORCH_CHECK(hidden_states.stride(0) % 8 == 0 && embed_weight.stride(0) % 8 == 0,
                "draft_embed_dual_norm_ue8m0_quant: outer strides must be divisible by 8");
    TORCH_CHECK((M == 0 || reinterpret_cast<std::uintptr_t>(hidden_states.data_ptr()) % 16 == 0)
                    && reinterpret_cast<std::uintptr_t>(embed_weight.data_ptr()) % 16 == 0
                    && reinterpret_cast<std::uintptr_t>(embed_norm_weight.data_ptr()) % 16 == 0
                    && reinterpret_cast<std::uintptr_t>(hidden_norm_weight.data_ptr()) % 16 == 0,
                "draft_embed_dual_norm_ue8m0_quant: BF16 buffers must be 16-byte aligned");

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
    const int                  K             = static_cast<int>(K64);
    const int                  out_K         = 2 * K;
    const int                  half_ngroups  = K / 128;
    const int                  total_ngroups = 2 * half_ngroups;
    const int                  scale_cols    = (total_ngroups + 3) / 4;
    const int                  scale_dim     = scale_ue8m0 ? scale_cols : total_ngroups;
    const int64_t              aligned_M     = (M + 3) / 4 * 4;
    const auto                 scale_dtype   = scale_ue8m0 ? at::ScalarType::Int : at::ScalarType::Float;

    at::Tensor y_fp8    = at::empty({M, out_K}, hidden_states.options().dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor scales_s = at::empty({scale_dim, aligned_M}, hidden_states.options().dtype(scale_dtype));
    at::Tensor scales   = scales_s.as_strided({M, scale_dim}, {1, M > 0 ? aligned_M : 1});

    if (M > 0) {
        TORCH_CHECK(M <= std::numeric_limits<unsigned int>::max(), "M exceeds CUDA gridIdx.x range");
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const float  inv_K  = 1.0f / static_cast<float>(K);

        auto dispatch_scale = [&](auto idx_tag, auto plus_tag) {
            using IdxT              = decltype(idx_tag);
            constexpr bool PLUS_ONE = decltype(plus_tag)::value;
            const auto*    ids_ptr  = input_ids.data_ptr<IdxT>();
            const auto*    emb_ptr  = reinterpret_cast<const __nv_bfloat16*>(embed_weight.data_ptr());
            const auto*    hid_ptr  = reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr());
            const auto*    ew_ptr   = reinterpret_cast<const __nv_bfloat16*>(embed_norm_weight.data_ptr());
            const auto*    hw_ptr   = reinterpret_cast<const __nv_bfloat16*>(hidden_norm_weight.data_ptr());
            auto*          q_ptr    = static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr());
            void*          s_ptr    = scales_s.data_ptr();
            if (scale_ue8m0) {
                launch_draft_embed_dual_norm_ue8m0<IdxT, PLUS_ONE, true>(ids_ptr,
                                                                         emb_ptr,
                                                                         hid_ptr,
                                                                         ew_ptr,
                                                                         hw_ptr,
                                                                         mask_ptr,
                                                                         q_ptr,
                                                                         s_ptr,
                                                                         M,
                                                                         embed_weight.size(0),
                                                                         embed_weight.stride(0),
                                                                         hidden_states.stride(0),
                                                                         y_fp8.stride(0),
                                                                         aligned_M,
                                                                         K,
                                                                         half_ngroups,
                                                                         inv_K,
                                                                         static_cast<float>(eps),
                                                                         stream);
            } else {
                launch_draft_embed_dual_norm_ue8m0<IdxT, PLUS_ONE, false>(ids_ptr,
                                                                          emb_ptr,
                                                                          hid_ptr,
                                                                          ew_ptr,
                                                                          hw_ptr,
                                                                          mask_ptr,
                                                                          q_ptr,
                                                                          s_ptr,
                                                                          M,
                                                                          embed_weight.size(0),
                                                                          embed_weight.stride(0),
                                                                          hidden_states.stride(0),
                                                                          y_fp8.stride(0),
                                                                          aligned_M,
                                                                          K,
                                                                          half_ngroups,
                                                                          inv_K,
                                                                          static_cast<float>(eps),
                                                                          stream);
            }
        };

        auto dispatch_plus_one = [&](auto idx_tag) {
            if (plus_one) {
                dispatch_scale(idx_tag, std::true_type{});
            } else {
                dispatch_scale(idx_tag, std::false_type{});
            }
        };

        if (input_ids.scalar_type() == at::ScalarType::Int) {
            dispatch_plus_one(int32_t{});
        } else {
            dispatch_plus_one(int64_t{});
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {y_fp8, scales};
}

}  // namespace rtp_llm
