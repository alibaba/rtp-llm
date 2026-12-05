#include "rtp_llm/models_py/bindings/cuda/kernels/paged_short_conv_cold_w4.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace {

constexpr int   kBlockT       = 64;
constexpr int   kHeadDim      = 128;
constexpr int   kWarpSize     = 32;
constexpr int   kElemsPerLane = kHeadDim / kWarpSize;  // 4 BF16 = uint2 (8B/lane = 256B/warp)
constexpr int   kWarpsPerCta  = 4;
constexpr int   kThreadsCta   = kWarpsPerCta * kWarpSize;  // 128 threads = 4 heads/CTA
constexpr float kLog2E        = 1.4426950408889634f;

__device__ __forceinline__ float silu_fast_f32(float y) {
    float ex;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(-y * kLog2E));
    float sig;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(1.0f + ex));
    return y * sig;
}

template<bool kApplyNorm>
__device__ __forceinline__ uint2 conv_silu_bf16x4(uint2 h_m3,
                                                  uint2 h_m2,
                                                  uint2 h_m1,
                                                  uint2 h_0,
                                                  const float (&w0)[4],
                                                  const float (&w1)[4],
                                                  const float (&w2)[4],
                                                  const float (&w3)[4]) {
    const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&h_m3);
    const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&h_m2);
    const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&h_m1);
    const __nv_bfloat162* c0 = reinterpret_cast<const __nv_bfloat162*>(&h_0);

    float2 a0 = __bfloat1622float2(m3[0]);
    float2 a1 = __bfloat1622float2(m2[0]);
    float2 a2 = __bfloat1622float2(m1[0]);
    float2 a3 = __bfloat1622float2(c0[0]);
    float  y0 = silu_fast_f32(fmaf(a3.x, w3[0], fmaf(a2.x, w2[0], fmaf(a1.x, w1[0], a0.x * w0[0]))));
    float  y1 = silu_fast_f32(fmaf(a3.y, w3[1], fmaf(a2.y, w2[1], fmaf(a1.y, w1[1], a0.y * w0[1]))));

    a0       = __bfloat1622float2(m3[1]);
    a1       = __bfloat1622float2(m2[1]);
    a2       = __bfloat1622float2(m1[1]);
    a3       = __bfloat1622float2(c0[1]);
    float y2 = silu_fast_f32(fmaf(a3.x, w3[2], fmaf(a2.x, w2[2], fmaf(a1.x, w1[2], a0.x * w0[2]))));
    float y3 = silu_fast_f32(fmaf(a3.y, w3[3], fmaf(a2.y, w2[3], fmaf(a1.y, w1[3], a0.y * w0[3]))));

    if constexpr (kApplyNorm) {
        float sq = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3)));
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, offset);
        }
        const float inv = rsqrtf(sq + 1e-6f);
        y0 *= inv;
        y1 *= inv;
        y2 *= inv;
        y3 *= inv;
    }

    uint2           packed;
    __nv_bfloat162* out = reinterpret_cast<__nv_bfloat162*>(&packed);
    out[0]              = __floats2bfloat162_rn(y0, y1);
    out[1]              = __floats2bfloat162_rn(y2, y3);
    return packed;
}

// ---------------------------------------------------------------------------
// Kernel: 32-thr/head (uint2 = 256B/warp), 4-step software-pipelined prefetch,
//   register-resident FP32 weights, fused 0-ULP FP32 warp L2Norm, immediate
//   output stores, and __launch_bounds__(128, 6) -> 80 regs/thread, 0 bytes
//   stack frame, 0 spills, 24 warps/SM on SM103!
// ---------------------------------------------------------------------------
template<typename T>
struct WeightTag {
    using type = T;
};

template<typename WeightT>
__device__ __forceinline__ float load_weight_f32(const WeightT* ptr) {
    if constexpr (std::is_same_v<WeightT, float>) {
        return __ldg(ptr);
    } else {
        return __bfloat162float(__ldg(ptr));
    }
}

template<typename WeightT, bool kNormQk, bool kHasCache>
__global__ void __launch_bounds__(kThreadsCta, 6)
    paged_short_conv_cold_w4_kernel(const __nv_bfloat16* __restrict__ x,
                                    const WeightT* __restrict__ weight,
                                    __nv_bfloat16* __restrict__ conv_state,
                                    const int32_t* __restrict__ block_map,
                                    const int32_t* __restrict__ cu_seqlens,
                                    const int32_t* __restrict__ batch_ptr,
                                    const int32_t* __restrict__ token_chunk_offset_ptr,
                                    __nv_bfloat16* __restrict__ output,
                                    const __nv_bfloat16* __restrict__ aux,
                                    __nv_bfloat16* __restrict__ packed_aux,
                                    int64_t stride_x_t,
                                    int64_t stride_w_d,
                                    int64_t stride_w_w,
                                    int64_t stride_s_block,
                                    int64_t stride_s_w,
                                    int64_t stride_bm_b,
                                    int64_t stride_bm_page,
                                    int64_t stride_o_p,
                                    int64_t stride_o_t,
                                    int64_t stride_aux_t,
                                    int64_t stride_packed_aux_t,
                                    int     num_heads,
                                    int     heads_per_plane,
                                    int     page_size,
                                    int     max_block_count,
                                    int     physical_block_count,
                                    int     aux_heads) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int i_d     = blockIdx.y * kWarpsPerCta + warp_id;
    if (i_d >= num_heads) {
        return;
    }

    const int     program         = blockIdx.x;
    const int32_t i_b             = batch_ptr[program];
    const int32_t i_t             = token_chunk_offset_ptr[program];
    const int64_t sequence_start  = static_cast<int64_t>(cu_seqlens[i_b]);
    const int64_t sequence_end    = static_cast<int64_t>(cu_seqlens[i_b + 1]);
    const int32_t sequence_length = static_cast<int32_t>(sequence_end - sequence_start);
    const int32_t token_offset    = i_t * kBlockT;

    const int64_t d_base = static_cast<int64_t>(i_d) * kHeadDim + lane * kElemsPerLane;

    float w0[4], w1[4], w2[4], w3[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const WeightT* wp = weight + (d_base + i) * stride_w_d;
        w0[i]             = load_weight_f32(wp + 0 * stride_w_w);
        w1[i]             = load_weight_f32(wp + 1 * stride_w_w);
        w2[i]             = load_weight_f32(wp + 2 * stride_w_w);
        w3[i]             = load_weight_f32(wp + 3 * stride_w_w);
    }

    const __nv_bfloat16* x_base = x + sequence_start * stride_x_t + d_base;

    uint2 h_m3 = make_uint2(0u, 0u);
    uint2 h_m2 = make_uint2(0u, 0u);
    uint2 h_m1 = make_uint2(0u, 0u);
    if (i_t > 0) {
        const int32_t tm3 = token_offset - 3;
        const int32_t tm2 = token_offset - 2;
        const int32_t tm1 = token_offset - 1;
        if (tm3 >= 0 && tm3 < sequence_length) {
            h_m3 = __ldg(reinterpret_cast<const uint2*>(x_base + static_cast<int64_t>(tm3) * stride_x_t));
        }
        if (tm2 >= 0 && tm2 < sequence_length) {
            h_m2 = __ldg(reinterpret_cast<const uint2*>(x_base + static_cast<int64_t>(tm2) * stride_x_t));
        }
        if (tm1 >= 0 && tm1 < sequence_length) {
            h_m1 = __ldg(reinterpret_cast<const uint2*>(x_base + static_cast<int64_t>(tm1) * stride_x_t));
        }
    }

    const int      plane    = i_d / heads_per_plane;
    const int64_t  head_d   = static_cast<int64_t>(i_d - plane * heads_per_plane) * kHeadDim + lane * kElemsPerLane;
    const bool     do_norm  = kNormQk && (plane < 2);
    __nv_bfloat16* out_base = output + static_cast<int64_t>(plane) * stride_o_p + sequence_start * stride_o_t + head_d;

    const int32_t local_end = min(token_offset + kBlockT, sequence_length);
    const int32_t valid_len = max(local_end - token_offset, 0);

    if (valid_len == kBlockT) {
        const __nv_bfloat16* xp = x_base + static_cast<int64_t>(token_offset) * stride_x_t;
        __nv_bfloat16*       op = out_base + static_cast<int64_t>(token_offset) * stride_o_t;

        uint2 cur0 = __ldg(reinterpret_cast<const uint2*>(xp));
        uint2 cur1 = __ldg(reinterpret_cast<const uint2*>(xp + stride_x_t));
        uint2 cur2 = __ldg(reinterpret_cast<const uint2*>(xp + 2 * stride_x_t));
        uint2 cur3 = __ldg(reinterpret_cast<const uint2*>(xp + 3 * stride_x_t));
        xp += 4 * stride_x_t;

        auto run_body = [&](auto norm_flag) {
            constexpr bool kApplyNorm = decltype(norm_flag)::value;
#pragma unroll 1
            for (int step = 0; step < kBlockT - 4; step += 4) {
                const uint2 nxt0 = __ldg(reinterpret_cast<const uint2*>(xp));
                const uint2 nxt1 = __ldg(reinterpret_cast<const uint2*>(xp + stride_x_t));
                const uint2 nxt2 = __ldg(reinterpret_cast<const uint2*>(xp + 2 * stride_x_t));
                const uint2 nxt3 = __ldg(reinterpret_cast<const uint2*>(xp + 3 * stride_x_t));

                *reinterpret_cast<uint2*>(op)                  = conv_silu_bf16x4<kApplyNorm>(h_m3, h_m2, h_m1, cur0, w0, w1, w2, w3);
                *reinterpret_cast<uint2*>(op + stride_o_t)     = conv_silu_bf16x4<kApplyNorm>(h_m2, h_m1, cur0, cur1, w0, w1, w2, w3);
                *reinterpret_cast<uint2*>(op + 2 * stride_o_t) = conv_silu_bf16x4<kApplyNorm>(h_m1, cur0, cur1, cur2, w0, w1, w2, w3);
                *reinterpret_cast<uint2*>(op + 3 * stride_o_t) = conv_silu_bf16x4<kApplyNorm>(cur0, cur1, cur2, cur3, w0, w1, w2, w3);

                h_m3 = cur1;
                h_m2 = cur2;
                h_m1 = cur3;
                cur0 = nxt0;
                cur1 = nxt1;
                cur2 = nxt2;
                cur3 = nxt3;
                xp += 4 * stride_x_t;
                op += 4 * stride_o_t;
            }
            *reinterpret_cast<uint2*>(op)                  = conv_silu_bf16x4<kApplyNorm>(h_m3, h_m2, h_m1, cur0, w0, w1, w2, w3);
            *reinterpret_cast<uint2*>(op + stride_o_t)     = conv_silu_bf16x4<kApplyNorm>(h_m2, h_m1, cur0, cur1, w0, w1, w2, w3);
            *reinterpret_cast<uint2*>(op + 2 * stride_o_t) = conv_silu_bf16x4<kApplyNorm>(h_m1, cur0, cur1, cur2, w0, w1, w2, w3);
            *reinterpret_cast<uint2*>(op + 3 * stride_o_t) = conv_silu_bf16x4<kApplyNorm>(cur0, cur1, cur2, cur3, w0, w1, w2, w3);
            h_m3                                           = cur1;
            h_m2                                           = cur2;
            h_m1                                           = cur3;
        };

        if constexpr (kNormQk) {
            if (do_norm) {
                run_body(std::true_type{});
            } else {
                run_body(std::false_type{});
            }
        } else {
            run_body(std::false_type{});
        }
    } else {
        const __nv_bfloat16* xp = x_base + static_cast<int64_t>(token_offset) * stride_x_t;
        __nv_bfloat16*       op = out_base + static_cast<int64_t>(token_offset) * stride_o_t;
        for (int step = 0; step < valid_len; ++step) {
            const uint2 cur0 = __ldg(reinterpret_cast<const uint2*>(xp));
            uint2       b0;
            if constexpr (kNormQk) {
                b0 = do_norm ? conv_silu_bf16x4<true>(h_m3, h_m2, h_m1, cur0, w0, w1, w2, w3) :
                               conv_silu_bf16x4<false>(h_m3, h_m2, h_m1, cur0, w0, w1, w2, w3);
            } else {
                b0 = conv_silu_bf16x4<false>(h_m3, h_m2, h_m1, cur0, w0, w1, w2, w3);
            }
            *reinterpret_cast<uint2*>(op) = b0;
            h_m3                          = h_m2;
            h_m2                          = h_m1;
            h_m1                          = cur0;
            xp += stride_x_t;
            op += stride_o_t;
        }
    }

    if (aux != nullptr && i_d == 0) {
        for (int step = 0; step < valid_len; ++step) {
            const int64_t aux_t = sequence_start + token_offset + step;
            for (int h = lane; h < aux_heads; h += kWarpSize) {
                packed_aux[aux_t * stride_packed_aux_t + h] = __ldg(aux + aux_t * stride_aux_t + h);
            }
        }
    }

    if constexpr (kHasCache) {
        const bool should_write =
            (local_end > 0) && ((local_end % page_size == 0) || (local_end == sequence_length));
        if (should_write) {
            const int write_page = (local_end - 1) / page_size;
            if (write_page >= 0 && write_page < max_block_count) {
                const int64_t write_block =
                    static_cast<int64_t>(block_map[static_cast<int64_t>(i_b) * stride_bm_b
                                                   + static_cast<int64_t>(write_page) * stride_bm_page]);
                if (write_block > 0 && write_block < physical_block_count) {
                    __nv_bfloat16* s_base = conv_state + write_block * stride_s_block + d_base;
                    if (valid_len == kBlockT) {
                        *reinterpret_cast<uint2*>(s_base + 0 * stride_s_w) = h_m3;
                        *reinterpret_cast<uint2*>(s_base + 1 * stride_s_w) = h_m2;
                        *reinterpret_cast<uint2*>(s_base + 2 * stride_s_w) = h_m1;
                    } else {
#pragma unroll
                        for (int k = 0; k < 3; ++k) {
                            const int32_t src_t = local_end - 3 + k;
                            uint2         v     = make_uint2(0u, 0u);
                            if (src_t >= 0 && src_t < sequence_length) {
                                v = __ldg(reinterpret_cast<const uint2*>(
                                    x_base + static_cast<int64_t>(src_t) * stride_x_t));
                            }
                            *reinterpret_cast<uint2*>(s_base + static_cast<int64_t>(k) * stride_s_w) = v;
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

void paged_short_conv_cold_w4(const at::Tensor&         mixed_qkv,
                              const at::Tensor&         weight,
                              c10::optional<at::Tensor> conv_state,
                              c10::optional<at::Tensor> block_map,
                              const at::Tensor&         cu_seqlens,
                              const at::Tensor&         batch_ptr,
                              const at::Tensor&         token_chunk_offset_ptr,
                              at::Tensor&               output,
                              c10::optional<at::Tensor> aux,
                              c10::optional<at::Tensor> packed_aux,
                              int64_t                   projection_size,
                              int64_t                   page_size,
                              bool                      normalize_qk) {
    TORCH_CHECK(mixed_qkv.is_cuda() && mixed_qkv.scalar_type() == at::kBFloat16 && mixed_qkv.dim() == 2,
                "paged_short_conv_cold_w4 requires 2D CUDA BF16 mixed_qkv");
    const bool weight_is_f32 = weight.scalar_type() == at::kFloat;
    TORCH_CHECK(weight.is_cuda() && (weight_is_f32 || weight.scalar_type() == at::kBFloat16) && weight.dim() == 2
                    && weight.size(1) == 4,
                "paged_short_conv_cold_w4 requires [3D, 4] CUDA FP32 or BF16 weight");
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kBFloat16 && output.dim() == 3 && output.size(0) == 3,
                "paged_short_conv_cold_w4 requires [3, T, D] CUDA BF16 output");
    TORCH_CHECK(projection_size > 0 && projection_size % kHeadDim == 0,
                "paged_short_conv_cold_w4 requires projection_size divisible by 128");
    const int64_t channels = mixed_qkv.size(1);
    TORCH_CHECK(channels == 3 * projection_size && weight.size(0) == channels && output.size(2) == projection_size,
                "paged_short_conv_cold_w4 channel dimension mismatch");
    TORCH_CHECK(mixed_qkv.stride(1) == 1 && (mixed_qkv.stride(0) % 4 == 0)
                    && (reinterpret_cast<uintptr_t>(mixed_qkv.data_ptr()) % 8 == 0),
                "paged_short_conv_cold_w4 requires 8B-aligned mixed_qkv rows");
    TORCH_CHECK(output.stride(2) == 1 && (output.stride(1) % 4 == 0) && (output.stride(0) % 4 == 0)
                    && (reinterpret_cast<uintptr_t>(output.data_ptr()) % 8 == 0),
                "paged_short_conv_cold_w4 requires 8B-aligned output rows");

    TORCH_CHECK(cu_seqlens.is_cuda() && cu_seqlens.scalar_type() == at::kInt && cu_seqlens.dim() == 1
                    && cu_seqlens.is_contiguous(),
                "paged_short_conv_cold_w4 requires contiguous 1D CUDA int32 cu_seqlens");
    TORCH_CHECK(batch_ptr.is_cuda() && batch_ptr.scalar_type() == at::kInt && batch_ptr.dim() == 1
                    && batch_ptr.is_contiguous() && token_chunk_offset_ptr.is_cuda()
                    && token_chunk_offset_ptr.scalar_type() == at::kInt && token_chunk_offset_ptr.dim() == 1
                    && token_chunk_offset_ptr.is_contiguous()
                    && batch_ptr.numel() == token_chunk_offset_ptr.numel(),
                "paged_short_conv_cold_w4 requires matching contiguous 1D CUDA int32 chunk metadata");

    const int64_t total_chunks = batch_ptr.numel();
    if (mixed_qkv.size(0) == 0 || total_chunks == 0) {
        return;
    }

    const bool has_cache = conv_state.has_value() && block_map.has_value();
    if (has_cache) {
        TORCH_CHECK(conv_state->is_cuda() && conv_state->scalar_type() == at::kBFloat16 && conv_state->dim() == 3
                        && conv_state->size(1) == 3 && conv_state->size(2) == channels && conv_state->stride(2) == 1
                        && (conv_state->stride(1) % 4 == 0) && (conv_state->stride(0) % 4 == 0)
                        && (reinterpret_cast<uintptr_t>(conv_state->data_ptr()) % 8 == 0),
                    "paged_short_conv_cold_w4 invalid conv_state layout");
        TORCH_CHECK(block_map->is_cuda() && block_map->scalar_type() == at::kInt && block_map->dim() == 2,
                    "paged_short_conv_cold_w4 invalid block_map");
        TORCH_CHECK(page_size > 0 && page_size % kBlockT == 0,
                    "paged_short_conv_cold_w4 requires page_size multiple of 64");
    }

    const bool has_aux   = aux.has_value() && packed_aux.has_value();
    int        aux_heads = 0;
    if (has_aux) {
        TORCH_CHECK(aux->is_cuda() && aux->scalar_type() == at::kBFloat16 && aux->dim() == 2 && aux->stride(1) == 1
                        && packed_aux->is_cuda() && packed_aux->scalar_type() == at::kBFloat16
                        && packed_aux->dim() == 2 && packed_aux->stride(1) == 1 && aux->sizes() == packed_aux->sizes(),
                    "paged_short_conv_cold_w4 invalid aux tensors");
        aux_heads = static_cast<int>(aux->size(1));
    }

    const c10::cuda::CUDAGuard guard(mixed_qkv.device());
    const cudaStream_t         stream          = at::cuda::getCurrentCUDAStream(mixed_qkv.get_device());
    const int                  num_heads       = static_cast<int>(channels / kHeadDim);
    const int                  heads_per_plane = static_cast<int>(projection_size / kHeadDim);
    const dim3                 grid(static_cast<unsigned>(total_chunks), (num_heads + kWarpsPerCta - 1) / kWarpsPerCta);
    const dim3                 block(kThreadsCta);

    auto launch_typed = [&](auto weight_tag, auto norm_tag, auto cache_tag) {
        using WeightT         = typename decltype(weight_tag)::type;
        constexpr bool kNorm  = decltype(norm_tag)::value;
        constexpr bool kCache = decltype(cache_tag)::value;
        paged_short_conv_cold_w4_kernel<WeightT, kNorm, kCache><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
            reinterpret_cast<const WeightT*>(weight.data_ptr()),
            has_cache ? reinterpret_cast<__nv_bfloat16*>(conv_state->data_ptr()) : nullptr,
            has_cache ? block_map->data_ptr<int32_t>() : nullptr,
            cu_seqlens.data_ptr<int32_t>(),
            batch_ptr.data_ptr<int32_t>(),
            token_chunk_offset_ptr.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
            has_aux ? reinterpret_cast<const __nv_bfloat16*>(aux->data_ptr()) : nullptr,
            has_aux ? reinterpret_cast<__nv_bfloat16*>(packed_aux->data_ptr()) : nullptr,
            mixed_qkv.stride(0),
            weight.stride(0),
            weight.stride(1),
            has_cache ? conv_state->stride(0) : 0,
            has_cache ? conv_state->stride(1) : 0,
            has_cache ? block_map->stride(0) : 0,
            has_cache ? block_map->stride(1) : 0,
            output.stride(0),
            output.stride(1),
            has_aux ? aux->stride(0) : 0,
            has_aux ? packed_aux->stride(0) : 0,
            num_heads,
            heads_per_plane,
            static_cast<int>(page_size),
            has_cache ? static_cast<int>(block_map->size(1)) : 0,
            has_cache ? static_cast<int>(conv_state->size(0)) : 0,
            aux_heads);
    };

    auto launch = [&](auto norm_tag, auto cache_tag) {
        if (weight_is_f32) {
            launch_typed(WeightTag<float>{}, norm_tag, cache_tag);
        } else {
            launch_typed(WeightTag<__nv_bfloat16>{}, norm_tag, cache_tag);
        }
    };
    if (normalize_qk) {
        if (has_cache) {
            launch(std::true_type{}, std::true_type{});
        } else {
            launch(std::true_type{}, std::false_type{});
        }
    } else {
        if (has_cache) {
            launch(std::false_type{}, std::true_type{});
        } else {
            launch(std::false_type{}, std::false_type{});
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
