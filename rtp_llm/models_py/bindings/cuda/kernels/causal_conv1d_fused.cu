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

constexpr int kConvTileTokens = 64, kConvWarpsCta = 4, kWarpSize = 32;

struct ConvFusedArgs {
    const __nv_bfloat16* x;
    const void*          weight;
    const void*          bias;
    __nv_bfloat16*       conv_states;
    const int32_t*       query_start_loc;
    const int32_t*       block_map;
    const int32_t*       prefix_lengths;
    __nv_bfloat16*       q_out;
    __nv_bfloat16*       k_out;
    __nv_bfloat16*       v_out;
    int64_t              total_tokens, stride_x_tok, stride_w_dim, stride_cs_blk, stride_cs_tok, stride_bm, seq_size_per_block;
    int                  batch, num_k_heads, num_v_heads, head_k_dim, head_v_dim;
    float                eps;
};

template<int HEADS_PER_WARP>
__device__ __forceinline__ float warp_reduce_sum(float val) {
    if constexpr (HEADS_PER_WARP == 1) val += __shfl_xor_sync(0xffffffffu, val, 16);
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) val += __shfl_xor_sync(0xffffffffu, val, o);
    return val;
}

__device__ __forceinline__ float conv_fast_silu(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    const float h = 0.5f * x;
    return h * (1.0f + __tanhf(h));
#else
    return __fdividef(x, 1.0f + __expf(-x));
#endif
}

__device__ __forceinline__ void unpack_i4(const int4& v, float out[8]) {
    __nv_bfloat162 b2[4];
    std::memcpy(b2, &v, sizeof(b2));
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f2 = __bfloat1622float2(b2[p]);
        out[2 * p] = f2.x; out[2 * p + 1] = f2.y;
    }
}

__device__ __forceinline__ void store_floats_i4(__nv_bfloat16* ptr, const float in[8]) {
    __nv_bfloat162 b2[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) b2[p] = __float22bfloat162_rn(make_float2(in[2 * p], in[2 * p + 1]));
    int4 out_v;
    std::memcpy(&out_v, b2, sizeof(out_v));
    *reinterpret_cast<int4*>(ptr) = out_v;
}

template<typename T>
__device__ __forceinline__ float load_f32(const T* ptr) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(__ldg(ptr));
    else return __ldg(ptr);
}

__device__ __forceinline__ int find_seq_idx(int64_t t, const int32_t* __restrict__ cu_seqlens, int batch) {
    int lo = 0, hi = batch;
    while (lo + 1 < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (cu_seqlens[mid] <= t) lo = mid; else hi = mid;
    }
    while (lo + 1 < batch && cu_seqlens[lo + 1] <= t) ++lo;
    return lo;
}

template<int KERNEL_WIDTH, int HEADS_PER_WARP, typename WeightT>
__global__ void __launch_bounds__(kConvWarpsCta * kWarpSize)
    causal_conv1d_silu_scatter_l2norm_kernel(const __grid_constant__ ConvFusedArgs p) {
    constexpr int ELEMS = 8, STATE_LEN = KERNEL_WIDTH - 1;
    const auto*   weight = reinterpret_cast<const WeightT*>(p.weight);
    const auto*   bias   = reinterpret_cast<const WeightT*>(p.bias);
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int subhead = (HEADS_PER_WARP == 2) ? (lane >> 4) : 0, lane_head = (HEADS_PER_WARP == 2) ? (lane & 15) : lane;
    const int warp_hbase = static_cast<int>(blockIdx.y) * (kConvWarpsCta * HEADS_PER_WARP) + warp_id * HEADS_PER_WARP;
    const int tot_heads  = 2 * p.num_k_heads + p.num_v_heads;
    const int64_t t_start = static_cast<int64_t>(blockIdx.x) * kConvTileTokens;
    const int64_t t_end   = (t_start + kConvTileTokens < p.total_tokens) ? (t_start + kConvTileTokens) : p.total_tokens;
    if (warp_hbase >= tot_heads || t_start >= t_end) return;

    const int head_idx = warp_hbase + subhead, d_off = lane_head * ELEMS;
    const bool valid_head = (head_idx < tot_heads), is_qk = valid_head && (head_idx < 2 * p.num_k_heads);
    const bool active = valid_head && (d_off < (is_qk ? p.head_k_dim : p.head_v_dim));

    int64_t        in_col_base = 0, out_row_stride = 0;
    __nv_bfloat16* out_base = nullptr;
    if (valid_head) {
        if (head_idx < 2 * p.num_k_heads) {
            const int kh   = (head_idx < p.num_k_heads) ? head_idx : (head_idx - p.num_k_heads);
            in_col_base    = static_cast<int64_t>(head_idx) * p.head_k_dim;
            out_base       = ((head_idx < p.num_k_heads) ? p.q_out : p.k_out) + static_cast<int64_t>(kh) * p.head_k_dim;
            out_row_stride = static_cast<int64_t>(p.num_k_heads) * p.head_k_dim;
        } else {
            const int vh   = head_idx - 2 * p.num_k_heads;
            in_col_base    = static_cast<int64_t>(2 * p.num_k_heads) * p.head_k_dim + static_cast<int64_t>(vh) * p.head_v_dim;
            out_base       = p.v_out + static_cast<int64_t>(vh) * p.head_v_dim;
            out_row_stride = static_cast<int64_t>(p.num_v_heads) * p.head_v_dim;
        }
    }
    const int64_t col_chan = in_col_base + d_off;

    float w_reg[KERNEL_WIDTH][ELEMS], b_reg[ELEMS];
    if (active) {
#pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            const WeightT* wp = weight + (col_chan + i) * p.stride_w_dim;
#pragma unroll
            for (int j = 0; j < KERNEL_WIDTH; ++j) w_reg[j][i] = load_f32(wp + j);
            b_reg[i] = bias ? load_f32(bias + col_chan + i) : 0.0f;
        }
    }

    const bool has_cache = (p.conv_states != nullptr && p.block_map != nullptr);
    int     seq_idx = find_seq_idx(t_start, p.query_start_loc, p.batch);
    int64_t seq_start = p.query_start_loc[seq_idx], seq_end = p.query_start_loc[seq_idx + 1];
    int32_t prefix_len = (has_cache && p.prefix_lengths) ? p.prefix_lengths[seq_idx] : 0;
    int64_t init_block_idx = -1, write_blk_pos = 0, blk_rem = 0;
    int4    hist_raw[STATE_LEN];

    auto init_and_load = [&](int64_t t_cur) {
        init_block_idx = -1;
        if (has_cache) {
            if (prefix_len > 0) {
                init_block_idx = static_cast<int64_t>(
                    p.block_map[static_cast<int64_t>(seq_idx) * p.stride_bm + (prefix_len - 1) / p.seq_size_per_block]);
            }
            const int64_t dest_cur = static_cast<int64_t>(prefix_len) + (t_cur - seq_start);
            write_blk_pos          = dest_cur / p.seq_size_per_block;
            blk_rem                = (p.seq_size_per_block - 1) - (dest_cur % p.seq_size_per_block);
        }
        if (!active) return;
        const int64_t tok_in_seq = t_cur - seq_start;
#pragma unroll
        for (int j = 0; j < STATE_LEN; ++j) {
            const int64_t src_tok = tok_in_seq - (STATE_LEN - j);
            if (src_tok >= 0) {
                hist_raw[j] = __ldg(reinterpret_cast<const int4*>(p.x + (seq_start + src_tok) * p.stride_x_tok + col_chan));
            } else if (has_cache && prefix_len > 0 && init_block_idx >= 0) {
                hist_raw[j] = __ldg(reinterpret_cast<const int4*>(
                    p.conv_states + init_block_idx * p.stride_cs_blk + (STATE_LEN + src_tok) * p.stride_cs_tok + col_chan));
            } else {
                hist_raw[j] = make_int4(0, 0, 0, 0);
            }
        }
    };
    init_and_load(t_start);

    for (int64_t t = t_start; t < t_end;) {
        const int64_t seg_end = (t_end < seq_end) ? t_end : seq_end;
        int4 cur_raw = active ? __ldg(reinterpret_cast<const int4*>(p.x + t * p.stride_x_tok + col_chan)) : make_int4(0, 0, 0, 0);
        for (int64_t tt = t; tt < seg_end; ++tt) {
            int4 next_raw = (tt + 1 < seg_end && active)
                                ? __ldg(reinterpret_cast<const int4*>(p.x + (tt + 1) * p.stride_x_tok + col_chan))
                                : make_int4(0, 0, 0, 0);
            float acc[ELEMS];
            if (active) {
                float tmp[ELEMS];
#pragma unroll
                for (int i = 0; i < ELEMS; ++i) acc[i] = b_reg[i];
#pragma unroll
                for (int j = 0; j < STATE_LEN; ++j) {
                    unpack_i4(hist_raw[j], tmp);
#pragma unroll
                    for (int i = 0; i < ELEMS; ++i) acc[i] = fmaf(tmp[i], w_reg[j][i], acc[i]);
                }
                unpack_i4(cur_raw, tmp);
#pragma unroll
                for (int i = 0; i < ELEMS; ++i) {
                    acc[i] = __bfloat162float(__float2bfloat16_rn(conv_fast_silu(fmaf(tmp[i], w_reg[STATE_LEN][i], acc[i]))));
                }
#pragma unroll
                for (int j = 0; j < STATE_LEN - 1; ++j) hist_raw[j] = hist_raw[j + 1];
                hist_raw[STATE_LEN - 1] = cur_raw;
                if (has_cache && ((blk_rem == 0) || (tt + 1 == seq_end))) {
                    const int64_t write_blk =
                        static_cast<int64_t>(p.block_map[static_cast<int64_t>(seq_idx) * p.stride_bm + write_blk_pos]);
                    if (write_blk >= 0) {
#pragma unroll
                        for (int j = 0; j < STATE_LEN; ++j)
                            *reinterpret_cast<int4*>(p.conv_states + write_blk * p.stride_cs_blk + j * p.stride_cs_tok + col_chan) = hist_raw[j];
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < ELEMS; ++i) acc[i] = 0.0f;
            }
            if (has_cache) { if (blk_rem == 0) { blk_rem = p.seq_size_per_block - 1; ++write_blk_pos; } else { --blk_rem; } }
            if (is_qk) {
                float sq = 0.0f;
                if (active) {
#pragma unroll
                    for (int i = 0; i < ELEMS; ++i) sq = fmaf(acc[i], acc[i], sq);
                }
                const float rstd = rsqrtf(warp_reduce_sum<HEADS_PER_WARP>(sq) + p.eps);
                if (active) {
                    float nv[ELEMS];
#pragma unroll
                    for (int i = 0; i < ELEMS; ++i) nv[i] = acc[i] * rstd;
                    store_floats_i4(out_base + tt * out_row_stride + d_off, nv);
                }
            } else if (active) {
                store_floats_i4(out_base + tt * out_row_stride + d_off, acc);
            }
            cur_raw = next_raw;
        }
        t = seg_end;
        if (t < t_end) {
            while (seq_idx + 1 < p.batch && p.query_start_loc[seq_idx + 1] <= t) ++seq_idx;
            seq_start = p.query_start_loc[seq_idx]; seq_end = p.query_start_loc[seq_idx + 1];
            prefix_len = (has_cache && p.prefix_lengths) ? p.prefix_lengths[seq_idx] : 0;
            init_and_load(t);
        }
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
    CHECK_CUDA(x); CHECK_CUDA(weight); CHECK_CUDA(query_start_loc);
    const auto dev = x.device();
    TORCH_CHECK(weight.device() == dev && query_start_loc.device() == dev, "causal_conv1d: device mismatch");
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::ScalarType::BFloat16 && x.stride(1) == 1, "causal_conv1d: bad x");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && head_k_dim > 0 && head_v_dim > 0 && head_k_dim <= 256
                    && head_v_dim <= 256 && (head_k_dim % 8 == 0) && (head_v_dim % 8 == 0),
                "causal_conv1d: bad head dims");
    const int64_t M = x.size(0), D = x.size(1), width = weight.size(1);
    TORCH_CHECK(D == 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim && x.stride(0) % 8 == 0
                    && (M == 0 || reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0),
                "causal_conv1d: x shape/align mismatch");
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == D && weight.stride(1) == 1 && width >= 2 && width <= 4
                    && (weight.scalar_type() == at::ScalarType::BFloat16 || weight.scalar_type() == at::ScalarType::Float),
                "causal_conv1d: bad weight");
    TORCH_CHECK(query_start_loc.dim() == 1 && query_start_loc.stride(0) == 1
                    && query_start_loc.scalar_type() == at::ScalarType::Int && query_start_loc.numel() >= 1,
                "causal_conv1d: bad query_start_loc");
    const int64_t batch    = query_start_loc.size(0) - 1;
    const bool    has_bias = bias.has_value() && bias->defined();
    if (has_bias) {
        CHECK_CUDA((*bias));
        TORCH_CHECK(bias->device() == dev && bias->dim() == 1 && bias->size(0) == D && bias->stride(0) == 1
                        && bias->scalar_type() == weight.scalar_type(),
                    "causal_conv1d: bias mismatch");
    }
    const bool has_cache = conv_states.has_value() && conv_states->defined() && block_map.has_value() && block_map->defined();
    __nv_bfloat16* cs_ptr = nullptr;
    const int32_t *bm_ptr = nullptr, *pfx_ptr = nullptr;
    int64_t stride_cs_blk = 0, stride_cs_tok = 0, stride_bm = 0;
    if (has_cache) {
        CHECK_CUDA((*conv_states)); CHECK_CUDA((*block_map));
        TORCH_CHECK(conv_states->device() == dev && block_map->device() == dev && conv_states->dim() == 3
                        && conv_states->scalar_type() == at::ScalarType::BFloat16 && conv_states->size(1) >= width - 1
                        && conv_states->size(2) == D && conv_states->stride(2) == 1 && (conv_states->stride(0) % 8 == 0)
                        && (conv_states->stride(1) % 8 == 0)
                        && reinterpret_cast<std::uintptr_t>(conv_states->data_ptr()) % 16 == 0,
                    "causal_conv1d: bad conv_states");
        TORCH_CHECK(block_map->dim() == 2 && block_map->scalar_type() == at::ScalarType::Int && block_map->stride(1) == 1
                        && block_map->size(0) == batch && seq_size_per_block > 0,
                    "causal_conv1d: bad block_map");
        cs_ptr = reinterpret_cast<__nv_bfloat16*>(conv_states->data_ptr());
        stride_cs_blk = conv_states->stride(0); stride_cs_tok = conv_states->stride(1);
        bm_ptr = block_map->data_ptr<int32_t>(); stride_bm = block_map->stride(0);
        if (prefix_lengths.has_value() && prefix_lengths->defined()) {
            CHECK_CUDA((*prefix_lengths));
            TORCH_CHECK(prefix_lengths->device() == dev && prefix_lengths->dim() == 1 && prefix_lengths->size(0) == batch
                            && prefix_lengths->stride(0) == 1 && prefix_lengths->scalar_type() == at::ScalarType::Int,
                        "causal_conv1d: bad prefix_lengths");
            pfx_ptr = prefix_lengths->data_ptr<int32_t>();
        }
    }

    const c10::cuda::CUDAGuard device_guard(dev);
    at::Tensor q_out = at::empty({1, M, num_k_heads, head_k_dim}, x.options());
    at::Tensor k_out = at::empty({1, M, num_k_heads, head_k_dim}, x.options());
    at::Tensor v_out = at::empty({1, M, num_v_heads, head_v_dim}, x.options());

    if (M > 0 && batch > 0) {
        ConvFusedArgs args{reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), weight.data_ptr(),
                           has_bias ? bias->data_ptr() : nullptr, cs_ptr, query_start_loc.data_ptr<int32_t>(),
                           bm_ptr, pfx_ptr, reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
                           reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
                           reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr()), M, x.stride(0), weight.stride(0),
                           stride_cs_blk, stride_cs_tok, stride_bm, seq_size_per_block, static_cast<int>(batch),
                           static_cast<int>(num_k_heads), static_cast<int>(num_v_heads), static_cast<int>(head_k_dim),
                           static_cast<int>(head_v_dim), static_cast<float>(eps)};
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const int max_hdim = static_cast<int>(head_k_dim > head_v_dim ? head_k_dim : head_v_dim);
        const int tot_heads = static_cast<int>(2 * num_k_heads + num_v_heads);
        auto launch = [&](auto w_tag, auto hpw_tag) {
            constexpr int KW = decltype(w_tag)::value, HPW = decltype(hpw_tag)::value;
            const dim3 grid(static_cast<unsigned int>((M + kConvTileTokens - 1) / kConvTileTokens),
                            static_cast<unsigned int>((tot_heads + kConvWarpsCta * HPW - 1) / (kConvWarpsCta * HPW)));
            if (weight.scalar_type() == at::ScalarType::BFloat16) {
                causal_conv1d_silu_scatter_l2norm_kernel<KW, HPW, __nv_bfloat16>
                    <<<grid, kConvWarpsCta * kWarpSize, 0, stream>>>(args);
            } else {
                causal_conv1d_silu_scatter_l2norm_kernel<KW, HPW, float>
                    <<<grid, kConvWarpsCta * kWarpSize, 0, stream>>>(args);
            }
        };
        auto dispatch_w = [&](auto w_tag) {
            if (max_hdim <= 128) launch(w_tag, std::integral_constant<int, 2>{});
            else                 launch(w_tag, std::integral_constant<int, 1>{});
        };
        if (width == 2)      dispatch_w(std::integral_constant<int, 2>{});
        else if (width == 3) dispatch_w(std::integral_constant<int, 3>{});
        else                 dispatch_w(std::integral_constant<int, 4>{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q_out, k_out, v_out};
}

}  // namespace rtp_llm
