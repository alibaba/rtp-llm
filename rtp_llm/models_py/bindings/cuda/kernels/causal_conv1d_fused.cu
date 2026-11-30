#include "rtp_llm/models_py/bindings/cuda/kernels/causal_conv1d_fused.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <type_traits>

#include "rtp_llm/models_py/bindings/cuda/kernels/util.h"

namespace rtp_llm {
namespace {

constexpr int kConvTileTokens = 64;
constexpr int kConvWarpsCta   = 4;
constexpr int kWarpSize       = 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

template<typename T>
__device__ __forceinline__ float to_float(T v);

template<>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template<>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

template<int ELEMS>
__device__ __forceinline__ void load_bf16_vec(const __nv_bfloat16* ptr, float out[ELEMS]) {
    if constexpr (ELEMS == 8) {
        const int4 v = *reinterpret_cast<const int4*>(ptr);
        __nv_bfloat162 b2[4];
        std::memcpy(b2, &v, sizeof(b2));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f2 = __bfloat1622float2(b2[p]);
            out[2 * p]      = f2.x;
            out[2 * p + 1]  = f2.y;
        }
    } else {
        const int2 v = *reinterpret_cast<const int2*>(ptr);
        __nv_bfloat162 b2[2];
        std::memcpy(b2, &v, sizeof(b2));
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 f2 = __bfloat1622float2(b2[p]);
            out[2 * p]      = f2.x;
            out[2 * p + 1]  = f2.y;
        }
    }
}

template<int ELEMS>
__device__ __forceinline__ void store_bf16_vec(__nv_bfloat16* ptr, const float in[ELEMS]) {
    if constexpr (ELEMS == 8) {
        __nv_bfloat162 b2[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            b2[p] = __float22bfloat162_rn(make_float2(in[2 * p], in[2 * p + 1]));
        }
        int4 out_v;
        std::memcpy(&out_v, b2, sizeof(out_v));
        *reinterpret_cast<int4*>(ptr) = out_v;
    } else {
        __nv_bfloat162 b2[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            b2[p] = __float22bfloat162_rn(make_float2(in[2 * p], in[2 * p + 1]));
        }
        int2 out_v;
        std::memcpy(&out_v, b2, sizeof(out_v));
        *reinterpret_cast<int2*>(ptr) = out_v;
    }
}

template<int ELEMS, typename WeightT>
__device__ __forceinline__ void load_weight_vec(const WeightT* ptr, int stride_w_dim, int w_idx, float out[ELEMS]) {
    if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
        // Weight shape is [D, W] contiguous along W, so gather at stride W across lanes.
#pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            out[i] = __bfloat162float(ptr[static_cast<int64_t>(i) * stride_w_dim + w_idx]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            out[i] = ptr[static_cast<int64_t>(i) * stride_w_dim + w_idx];
        }
    }
}

__device__ __forceinline__ int find_seq_idx(int64_t t, const int32_t* __restrict__ cu_seqlens, int batch) {
    int lo = 0;
    int hi = batch;
    while (lo + 1 < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (cu_seqlens[mid] <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    while (lo + 1 < batch && cu_seqlens[lo + 1] <= t) {
        ++lo;
    }
    return lo;
}

template<int KERNEL_WIDTH, int ELEMS, typename WeightT, typename BiasT, bool HAS_BIAS, bool HAS_CACHE, bool POW2_BLOCK>
__global__ void __launch_bounds__(kConvWarpsCta * kWarpSize)
    causal_conv1d_silu_scatter_l2norm_kernel(const __nv_bfloat16* __restrict__ x,
                                             const WeightT* __restrict__       weight,
                                             const BiasT* __restrict__         bias,
                                             __nv_bfloat16* __restrict__       conv_states,
                                             const int32_t* __restrict__       query_start_loc,
                                             const int32_t* __restrict__       block_map,
                                             const int32_t* __restrict__       prefix_lengths,
                                             __nv_bfloat16* __restrict__       q_out,
                                             __nv_bfloat16* __restrict__       k_out,
                                             __nv_bfloat16* __restrict__       v_out,
                                             int64_t                           total_tokens,
                                             int                               batch,
                                             int64_t                           stride_x_tok,
                                             int64_t                           stride_w_dim,
                                             int64_t                           stride_cs_blk,
                                             int64_t                           stride_cs_tok,
                                             int64_t                           stride_bm,
                                             int64_t                           seq_size_per_block,
                                             int                               num_k_heads,
                                             int                               num_v_heads,
                                             int                               head_k_dim,
                                             int                               head_v_dim,
                                             float                             eps) {
    constexpr int STATE_LEN = KERNEL_WIDTH - 1;
    const int     tid       = threadIdx.x;
    const int     warp_id   = tid >> 5;
    const int     lane      = tid & 31;
    const int     head_idx  = static_cast<int>(blockIdx.y) * kConvWarpsCta + warp_id;
    const int     tot_heads = 2 * num_k_heads + num_v_heads;
    if (head_idx >= tot_heads) {
        return;
    }

    const bool is_qk    = head_idx < (2 * num_k_heads);
    const int  head_dim = is_qk ? head_k_dim : head_v_dim;
    const int  d_off    = lane * ELEMS;
    const bool active   = (d_off < head_dim);

    int64_t        in_col_base    = 0;
    __nv_bfloat16* out_base       = nullptr;
    int64_t        out_row_stride = 0;
    if (head_idx < num_k_heads) {
        in_col_base    = static_cast<int64_t>(head_idx) * head_k_dim;
        out_base       = q_out + static_cast<int64_t>(head_idx) * head_k_dim;
        out_row_stride = static_cast<int64_t>(num_k_heads) * head_k_dim;
    } else if (head_idx < 2 * num_k_heads) {
        const int kh   = head_idx - num_k_heads;
        in_col_base    = static_cast<int64_t>(head_idx) * head_k_dim;
        out_base       = k_out + static_cast<int64_t>(kh) * head_k_dim;
        out_row_stride = static_cast<int64_t>(num_k_heads) * head_k_dim;
    } else {
        const int vh   = head_idx - 2 * num_k_heads;
        in_col_base    = static_cast<int64_t>(2 * num_k_heads) * head_k_dim + static_cast<int64_t>(vh) * head_v_dim;
        out_base       = v_out + static_cast<int64_t>(vh) * head_v_dim;
        out_row_stride = static_cast<int64_t>(num_v_heads) * head_v_dim;
    }
    const int64_t col_chan = in_col_base + d_off;

    float w_reg[KERNEL_WIDTH][ELEMS];
    float b_reg[ELEMS];
    if (active) {
#pragma unroll
        for (int j = 0; j < KERNEL_WIDTH; ++j) {
            load_weight_vec<ELEMS, WeightT>(weight + col_chan * stride_w_dim, static_cast<int>(stride_w_dim), j, w_reg[j]);
        }
        if constexpr (HAS_BIAS) {
#pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                b_reg[i] = to_float(bias[col_chan + i]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                b_reg[i] = 0.0f;
            }
        }
    }

    const int64_t t_start = static_cast<int64_t>(blockIdx.x) * kConvTileTokens;
    const int64_t t_end   = (t_start + kConvTileTokens < total_tokens) ? (t_start + kConvTileTokens) : total_tokens;
    if (t_start >= t_end) {
        return;
    }

    [[maybe_unused]] int64_t block_mask  = 0;
    [[maybe_unused]] int     block_shift = 0;
    if constexpr (HAS_CACHE && POW2_BLOCK) {
        block_mask  = seq_size_per_block - 1;
        block_shift = __ffsll(static_cast<long long>(seq_size_per_block)) - 1;
    }

    int     seq_idx        = find_seq_idx(t_start, query_start_loc, batch);
    int64_t seq_start      = query_start_loc[seq_idx];
    int64_t seq_end        = query_start_loc[seq_idx + 1];
    int32_t prefix_len     = (HAS_CACHE && prefix_lengths != nullptr) ? prefix_lengths[seq_idx] : 0;
    int64_t init_block_idx = -1;
    if constexpr (HAS_CACHE) {
        if (prefix_len > 0) {
            int64_t init_blk_pos;
            if constexpr (POW2_BLOCK) {
                init_blk_pos = (prefix_len - 1) >> block_shift;
            } else {
                init_blk_pos = (prefix_len - 1) / seq_size_per_block;
            }
            init_block_idx = static_cast<int64_t>(block_map[static_cast<int64_t>(seq_idx) * stride_bm + init_blk_pos]);
        }
    }

    float hist[STATE_LEN][ELEMS];
    auto  load_history_at = [&](int64_t t_cur) {
        if (!active) {
            return;
        }
        const int64_t tok_in_seq = t_cur - seq_start;
#pragma unroll
        for (int j = 0; j < STATE_LEN; ++j) {
            const int     dist    = STATE_LEN - j;
            const int64_t src_tok = tok_in_seq - dist;
            if (src_tok >= 0) {
                load_bf16_vec<ELEMS>(x + (seq_start + src_tok) * stride_x_tok + col_chan, hist[j]);
            } else if constexpr (HAS_CACHE) {
                if (prefix_len > 0 && init_block_idx >= 0) {
                    const int slot = static_cast<int>(STATE_LEN + src_tok);
                    load_bf16_vec<ELEMS>(
                        conv_states + init_block_idx * stride_cs_blk + slot * stride_cs_tok + col_chan, hist[j]);
                } else {
#pragma unroll
                    for (int i = 0; i < ELEMS; ++i) {
                        hist[j][i] = 0.0f;
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < ELEMS; ++i) {
                    hist[j][i] = 0.0f;
                }
            }
        }
    };

    load_history_at(t_start);

    for (int64_t t = t_start; t < t_end; ++t) {
        if (t >= seq_end) {
            while (seq_idx + 1 < batch && query_start_loc[seq_idx + 1] <= t) {
                ++seq_idx;
            }
            seq_start      = query_start_loc[seq_idx];
            seq_end        = query_start_loc[seq_idx + 1];
            prefix_len     = (HAS_CACHE && prefix_lengths != nullptr) ? prefix_lengths[seq_idx] : 0;
            init_block_idx = -1;
            if constexpr (HAS_CACHE) {
                if (prefix_len > 0) {
                    int64_t init_blk_pos;
                    if constexpr (POW2_BLOCK) {
                        init_blk_pos = (prefix_len - 1) >> block_shift;
                    } else {
                        init_blk_pos = (prefix_len - 1) / seq_size_per_block;
                    }
                    init_block_idx =
                        static_cast<int64_t>(block_map[static_cast<int64_t>(seq_idx) * stride_bm + init_blk_pos]);
                }
            }
            load_history_at(t);
        }

        float cur[ELEMS];
        float acc[ELEMS];
        if (active) {
            load_bf16_vec<ELEMS>(x + t * stride_x_tok + col_chan, cur);
#pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                float sum = b_reg[i];
#pragma unroll
                for (int j = 0; j < STATE_LEN; ++j) {
                    sum = fmaf(hist[j][i], w_reg[j][i], sum);
                }
                sum    = fmaf(cur[i], w_reg[STATE_LEN][i], sum);
                acc[i] = __fdividef(sum, 1.0f + __expf(-sum));
                // Round intermediate after SiLU to BF16 to match separate causal_conv1d -> L2Norm precision.
                if constexpr (ELEMS == 8 || ELEMS == 4) {
                    acc[i] = __bfloat162float(__float2bfloat16_rn(acc[i]));
                }
            }

#pragma unroll
            for (int j = 0; j < STATE_LEN - 1; ++j) {
#pragma unroll
                for (int i = 0; i < ELEMS; ++i) {
                    hist[j][i] = hist[j + 1][i];
                }
            }
#pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                hist[STATE_LEN - 1][i] = cur[i];
            }

            if constexpr (HAS_CACHE) {
                const int64_t tok_in_seq  = t - seq_start;
                const int64_t dest_idx    = prefix_len + tok_in_seq;
                bool          at_boundary = (t + 1 == seq_end);
                if (!at_boundary) {
                    if constexpr (POW2_BLOCK) {
                        at_boundary = (((dest_idx + 1) & block_mask) == 0);
                    } else {
                        at_boundary = (((dest_idx + 1) % seq_size_per_block) == 0);
                    }
                }
                if (at_boundary) {
                    int64_t blk_pos;
                    if constexpr (POW2_BLOCK) {
                        blk_pos = dest_idx >> block_shift;
                    } else {
                        blk_pos = dest_idx / seq_size_per_block;
                    }
                    const int64_t write_blk =
                        static_cast<int64_t>(block_map[static_cast<int64_t>(seq_idx) * stride_bm + blk_pos]);
                    if (write_blk >= 0) {
#pragma unroll
                        for (int j = 0; j < STATE_LEN; ++j) {
                            store_bf16_vec<ELEMS>(
                                conv_states + write_blk * stride_cs_blk + j * stride_cs_tok + col_chan, hist[j]);
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                acc[i] = 0.0f;
            }
        }

        if (is_qk) {
            float sq = 0.0f;
            if (active) {
#pragma unroll
                for (int i = 0; i < ELEMS; ++i) {
                    sq = fmaf(acc[i], acc[i], sq);
                }
            }
            const float total_sq = warp_reduce_sum(sq);
            const float rstd     = rsqrtf(total_sq + eps);
            if (active) {
                float norm_v[ELEMS];
#pragma unroll
                for (int i = 0; i < ELEMS; ++i) {
                    norm_v[i] = acc[i] * rstd;
                }
                store_bf16_vec<ELEMS>(out_base + t * out_row_stride + d_off, norm_v);
            }
        } else if (active) {
            store_bf16_vec<ELEMS>(out_base + t * out_row_stride + d_off, acc);
        }
    }
}

template<int KERNEL_WIDTH, int ELEMS, typename WeightT, typename BiasT, bool HAS_BIAS>
void launch_causal_conv1d_fused(const __nv_bfloat16* x,
                                const WeightT*       weight,
                                const BiasT*         bias,
                                __nv_bfloat16*       conv_states,
                                const int32_t*       query_start_loc,
                                const int32_t*       block_map,
                                const int32_t*       prefix_lengths,
                                __nv_bfloat16*       q_out,
                                __nv_bfloat16*       k_out,
                                __nv_bfloat16*       v_out,
                                int64_t              total_tokens,
                                int                  batch,
                                int64_t              stride_x_tok,
                                int64_t              stride_w_dim,
                                int64_t              stride_cs_blk,
                                int64_t              stride_cs_tok,
                                int64_t              stride_bm,
                                int64_t              seq_size_per_block,
                                int                  num_k_heads,
                                int                  num_v_heads,
                                int                  head_k_dim,
                                int                  head_v_dim,
                                float                eps,
                                bool                 has_cache,
                                cudaStream_t         stream) {
    const int  tot_heads = 2 * num_k_heads + num_v_heads;
    const dim3 grid(static_cast<unsigned int>((total_tokens + kConvTileTokens - 1) / kConvTileTokens),
                    static_cast<unsigned int>((tot_heads + kConvWarpsCta - 1) / kConvWarpsCta));
    if (has_cache) {
        const bool pow2_block = (seq_size_per_block > 0) && ((seq_size_per_block & (seq_size_per_block - 1)) == 0);
        if (pow2_block) {
            causal_conv1d_silu_scatter_l2norm_kernel<KERNEL_WIDTH, ELEMS, WeightT, BiasT, HAS_BIAS, true, true>
                <<<grid, kConvWarpsCta * kWarpSize, 0, stream>>>(x,
                                                                 weight,
                                                                 bias,
                                                                 conv_states,
                                                                 query_start_loc,
                                                                 block_map,
                                                                 prefix_lengths,
                                                                 q_out,
                                                                 k_out,
                                                                 v_out,
                                                                 total_tokens,
                                                                 batch,
                                                                 stride_x_tok,
                                                                 stride_w_dim,
                                                                 stride_cs_blk,
                                                                 stride_cs_tok,
                                                                 stride_bm,
                                                                 seq_size_per_block,
                                                                 num_k_heads,
                                                                 num_v_heads,
                                                                 head_k_dim,
                                                                 head_v_dim,
                                                                 eps);
        } else {
            causal_conv1d_silu_scatter_l2norm_kernel<KERNEL_WIDTH, ELEMS, WeightT, BiasT, HAS_BIAS, true, false>
                <<<grid, kConvWarpsCta * kWarpSize, 0, stream>>>(x,
                                                                 weight,
                                                                 bias,
                                                                 conv_states,
                                                                 query_start_loc,
                                                                 block_map,
                                                                 prefix_lengths,
                                                                 q_out,
                                                                 k_out,
                                                                 v_out,
                                                                 total_tokens,
                                                                 batch,
                                                                 stride_x_tok,
                                                                 stride_w_dim,
                                                                 stride_cs_blk,
                                                                 stride_cs_tok,
                                                                 stride_bm,
                                                                 seq_size_per_block,
                                                                 num_k_heads,
                                                                 num_v_heads,
                                                                 head_k_dim,
                                                                 head_v_dim,
                                                                 eps);
        }
    } else {
        causal_conv1d_silu_scatter_l2norm_kernel<KERNEL_WIDTH, ELEMS, WeightT, BiasT, HAS_BIAS, false, true>
            <<<grid, kConvWarpsCta * kWarpSize, 0, stream>>>(x,
                                                             weight,
                                                             bias,
                                                             nullptr,
                                                             query_start_loc,
                                                             nullptr,
                                                             nullptr,
                                                             q_out,
                                                             k_out,
                                                             v_out,
                                                             total_tokens,
                                                             batch,
                                                             stride_x_tok,
                                                             stride_w_dim,
                                                             0,
                                                             0,
                                                             0,
                                                             1,
                                                             num_k_heads,
                                                             num_v_heads,
                                                             head_k_dim,
                                                             head_v_dim,
                                                             eps);
    }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> causal_conv1d_silu_scatter_l2norm_cuda(
    const at::Tensor&                x,
    const at::Tensor&                weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& conv_states,
    const at::Tensor&                query_start_loc,
    const std::optional<at::Tensor>& block_map,
    const std::optional<at::Tensor>& prefix_lengths,
    int64_t                          seq_size_per_block,
    int64_t                          num_k_heads,
    int64_t                          num_v_heads,
    int64_t                          head_k_dim,
    int64_t                          head_v_dim,
    double                           eps) {
    CHECK_CUDA(x);
    CHECK_CUDA(weight);
    CHECK_CUDA(query_start_loc);
    const auto device = x.device();
    TORCH_CHECK(weight.device() == device && query_start_loc.device() == device,
                "causal_conv1d_silu_scatter_l2norm: tensors must share CUDA device");
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::ScalarType::BFloat16 && x.stride(1) == 1,
                "causal_conv1d_silu_scatter_l2norm: x must be 2D CUDA BF16 with stride(1)==1");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && head_k_dim > 0 && head_v_dim > 0
                    && head_k_dim <= 256 && head_v_dim <= 256 && (head_k_dim % 8 == 0) && (head_v_dim % 8 == 0),
                "causal_conv1d_silu_scatter_l2norm: head dims must be in (0, 256] and divisible by 8");

    const int64_t M     = x.size(0);
    const int64_t D     = x.size(1);
    const int64_t exp_D = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    TORCH_CHECK(D == exp_D, "causal_conv1d_silu_scatter_l2norm: x hidden dim mismatch");
    TORCH_CHECK(x.stride(0) % 8 == 0 && (M == 0 || reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0),
                "causal_conv1d_silu_scatter_l2norm: x must be 16B aligned");

    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == D && weight.stride(1) == 1
                    && (weight.scalar_type() == at::ScalarType::BFloat16
                        || weight.scalar_type() == at::ScalarType::Float),
                "causal_conv1d_silu_scatter_l2norm: weight must be [D, W] BF16 or FP32");
    const int64_t width = weight.size(1);
    TORCH_CHECK(width >= 2 && width <= 4, "causal_conv1d_silu_scatter_l2norm: only kernel width 2..4 supported");

    TORCH_CHECK(query_start_loc.dim() == 1 && query_start_loc.stride(0) == 1
                    && query_start_loc.scalar_type() == at::ScalarType::Int && query_start_loc.numel() >= 1,
                "causal_conv1d_silu_scatter_l2norm: query_start_loc must be 1D contiguous int32");
    const int64_t batch = query_start_loc.size(0) - 1;

    const bool has_bias = bias.has_value() && bias->defined();
    if (has_bias) {
        CHECK_CUDA((*bias));
        TORCH_CHECK(bias->device() == device && bias->dim() == 1 && bias->size(0) == D && bias->stride(0) == 1
                        && bias->scalar_type() == weight.scalar_type(),
                    "causal_conv1d_silu_scatter_l2norm: bias mismatch");
    }

    const bool has_cache = conv_states.has_value() && conv_states->defined() && block_map.has_value()
                           && block_map->defined();
    __nv_bfloat16* cs_ptr        = nullptr;
    int64_t        stride_cs_blk = 0;
    int64_t        stride_cs_tok = 0;
    const int32_t* bm_ptr        = nullptr;
    int64_t        stride_bm     = 0;
    const int32_t* pfx_ptr       = nullptr;
    if (has_cache) {
        CHECK_CUDA((*conv_states));
        CHECK_CUDA((*block_map));
        TORCH_CHECK(conv_states->device() == device && block_map->device() == device,
                    "causal_conv1d_silu_scatter_l2norm: cache tensors must match x device");
        TORCH_CHECK(conv_states->dim() == 3 && conv_states->scalar_type() == at::ScalarType::BFloat16
                        && conv_states->size(1) >= width - 1 && conv_states->size(2) == D
                        && conv_states->stride(2) == 1 && (conv_states->stride(0) % 8 == 0)
                        && (conv_states->stride(1) % 8 == 0)
                        && reinterpret_cast<std::uintptr_t>(conv_states->data_ptr()) % 16 == 0,
                    "causal_conv1d_silu_scatter_l2norm: conv_states must be 16B-aligned [blocks, W-1, D] BF16");
        TORCH_CHECK(block_map->dim() == 2 && block_map->scalar_type() == at::ScalarType::Int
                        && block_map->stride(1) == 1 && block_map->size(0) == batch && seq_size_per_block > 0,
                    "causal_conv1d_silu_scatter_l2norm: invalid block_map or seq_size_per_block");
        cs_ptr        = reinterpret_cast<__nv_bfloat16*>(conv_states->data_ptr());
        stride_cs_blk = conv_states->stride(0);
        stride_cs_tok = conv_states->stride(1);
        bm_ptr        = block_map->data_ptr<int32_t>();
        stride_bm     = block_map->stride(0);
        if (prefix_lengths.has_value() && prefix_lengths->defined()) {
            CHECK_CUDA((*prefix_lengths));
            TORCH_CHECK(prefix_lengths->device() == device && prefix_lengths->dim() == 1
                            && prefix_lengths->size(0) == batch && prefix_lengths->stride(0) == 1
                            && prefix_lengths->scalar_type() == at::ScalarType::Int,
                        "causal_conv1d_silu_scatter_l2norm: invalid prefix_lengths");
            pfx_ptr = prefix_lengths->data_ptr<int32_t>();
        }
    }

    const c10::cuda::CUDAGuard device_guard(device);
    at::Tensor q_out = at::empty({1, M, num_k_heads, head_k_dim}, x.options());
    at::Tensor k_out = at::empty({1, M, num_k_heads, head_k_dim}, x.options());
    at::Tensor v_out = at::empty({1, M, num_v_heads, head_v_dim}, x.options());

    if (M > 0 && batch > 0) {
        cudaStream_t stream   = at::cuda::getCurrentCUDAStream();
        const int    max_hdim = static_cast<int>(head_k_dim > head_v_dim ? head_k_dim : head_v_dim);
        auto         dispatch_w = [&](auto w_tag, auto e_tag) {
            constexpr int KW    = decltype(w_tag)::value;
            constexpr int ELEMS = decltype(e_tag)::value;
            if (weight.scalar_type() == at::ScalarType::BFloat16) {
                const auto* wp = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
                const auto* bp = has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr()) : nullptr;
                if (has_bias) {
                    launch_causal_conv1d_fused<KW, ELEMS, __nv_bfloat16, __nv_bfloat16, true>(
                        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                        wp,
                        bp,
                        cs_ptr,
                        query_start_loc.data_ptr<int32_t>(),
                        bm_ptr,
                        pfx_ptr,
                        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
                        reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
                        reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr()),
                        M,
                        static_cast<int>(batch),
                        x.stride(0),
                        weight.stride(0),
                        stride_cs_blk,
                        stride_cs_tok,
                        stride_bm,
                        seq_size_per_block,
                        static_cast<int>(num_k_heads),
                        static_cast<int>(num_v_heads),
                        static_cast<int>(head_k_dim),
                        static_cast<int>(head_v_dim),
                        static_cast<float>(eps),
                        has_cache,
                        stream);
                } else {
                    launch_causal_conv1d_fused<KW, ELEMS, __nv_bfloat16, __nv_bfloat16, false>(
                        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                        wp,
                        nullptr,
                        cs_ptr,
                        query_start_loc.data_ptr<int32_t>(),
                        bm_ptr,
                        pfx_ptr,
                        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
                        reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
                        reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr()),
                        M,
                        static_cast<int>(batch),
                        x.stride(0),
                        weight.stride(0),
                        stride_cs_blk,
                        stride_cs_tok,
                        stride_bm,
                        seq_size_per_block,
                        static_cast<int>(num_k_heads),
                        static_cast<int>(num_v_heads),
                        static_cast<int>(head_k_dim),
                        static_cast<int>(head_v_dim),
                        static_cast<float>(eps),
                        has_cache,
                        stream);
                }
            } else {
                const auto* wp = weight.data_ptr<float>();
                const auto* bp = has_bias ? bias->data_ptr<float>() : nullptr;
                if (has_bias) {
                    launch_causal_conv1d_fused<KW, ELEMS, float, float, true>(
                        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                        wp,
                        bp,
                        cs_ptr,
                        query_start_loc.data_ptr<int32_t>(),
                        bm_ptr,
                        pfx_ptr,
                        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
                        reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
                        reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr()),
                        M,
                        static_cast<int>(batch),
                        x.stride(0),
                        weight.stride(0),
                        stride_cs_blk,
                        stride_cs_tok,
                        stride_bm,
                        seq_size_per_block,
                        static_cast<int>(num_k_heads),
                        static_cast<int>(num_v_heads),
                        static_cast<int>(head_k_dim),
                        static_cast<int>(head_v_dim),
                        static_cast<float>(eps),
                        has_cache,
                        stream);
                } else {
                    launch_causal_conv1d_fused<KW, ELEMS, float, float, false>(
                        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                        wp,
                        nullptr,
                        cs_ptr,
                        query_start_loc.data_ptr<int32_t>(),
                        bm_ptr,
                        pfx_ptr,
                        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
                        reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
                        reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr()),
                        M,
                        static_cast<int>(batch),
                        x.stride(0),
                        weight.stride(0),
                        stride_cs_blk,
                        stride_cs_tok,
                        stride_bm,
                        seq_size_per_block,
                        static_cast<int>(num_k_heads),
                        static_cast<int>(num_v_heads),
                        static_cast<int>(head_k_dim),
                        static_cast<int>(head_v_dim),
                        static_cast<float>(eps),
                        has_cache,
                        stream);
                }
            }
        };

        auto dispatch_elems = [&](auto w_tag) {
            if (max_hdim <= 128) {
                dispatch_w(w_tag, std::integral_constant<int, 4>{});
            } else {
                dispatch_w(w_tag, std::integral_constant<int, 8>{});
            }
        };

        switch (width) {
            case 2:
                dispatch_elems(std::integral_constant<int, 2>{});
                break;
            case 3:
                dispatch_elems(std::integral_constant<int, 3>{});
                break;
            case 4:
                dispatch_elems(std::integral_constant<int, 4>{});
                break;
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {q_out, k_out, v_out};
}

}  // namespace rtp_llm
