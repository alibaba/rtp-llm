#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_linear_replay_norm_quant.h"

#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_recurrent_utils.cuh"
#include "rtp_llm/models_py/bindings/cuda/launch_utils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <initializer_list>
#include <tuple>
#include <type_traits>
#include <utility>

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")

namespace rtp_llm {
namespace {

constexpr int32_t kConvCtaThreads  = 64;
constexpr int32_t kConvChansPerCta = kConvCtaThreads * 4;  // 256
constexpr int32_t kRebuildChunk    = 8;
constexpr int32_t kMaxConvWidth    = 8;

template<typename StateT>
struct GdnReplayRebuildParams {
    StateT*        ssm_states;
    const float    *k_log, *u_log, *g_log;
    const int32_t  *slot_ids, *source_block_ids, *dest_block_ids, *prev_accept_lengths, *history_valid_lengths, *init_kinds;
    int32_t        B, H, HV, capacity;
    int64_t        n_slots, n_blocks, ssm_stride_block;
};

template<typename ValT>
struct GdnReplayConvParams {
    const ValT*    mixed_qkv;
    const void*    conv_weights_ptr;
    ValT           *conv_states, *conv_inputs, *convolved;
    const int32_t  *slot_ids, *source_block_ids, *dest_block_ids, *prev_accept_lengths, *history_valid_lengths, *init_kinds;
    int32_t        B, T, C, W_arg, capacity;
    int64_t        n_slots, n_blocks, qkv_stride, cw_sc, cw_sw, conv_stride_block;
    ScalarKind     cw_kind;
};

template<typename StateT, typename ValT>
struct GdnReplayVerifyParams {
    const ValT          *convolved, *z;
    const void          *a_ptr, *b_ptr, *a_log_ptr, *dt_bias_ptr, *norm_weight_ptr;
    const StateT*       ssm_states;
    c10::Float8_e4m3fn* output_q;
    uint32_t*           output_s;
    ValT*               output_y;
    float               *k_log, *u_log, *g_log;
    const int32_t       *slot_ids, *dest_block_ids, *init_kinds;
    int32_t             B, T, H, HV, C, capacity;
    float               q_scale, norm_eps, quant_eps;
    bool                is_sigmoid, use_qk_l2norm, shared_weight;
    ScalarKind          a_kind, b_kind, alog_kind, dt_bias_kind, weight_kind;
    int64_t             stride_zb, stride_ab, stride_at, stride_bb, stride_bt, ssm_stride_block, stride_q_row, stride_y_row, aligned_M;
};

__device__ __forceinline__ bool validateReplayRow(
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ source_block_ids,
    const int32_t* __restrict__ dest_block_ids, const int32_t* __restrict__ prev_accept_lengths,
    const int32_t* __restrict__ history_valid_lengths, const int32_t* __restrict__ init_kinds,
    int32_t b, int64_t n_slots, int64_t n_blocks, int32_t capacity,
    int64_t& out_slot, int64_t& out_src, int64_t& out_dst, int32_t& out_accepted, int32_t& out_init) {
    const int64_t slot = static_cast<int64_t>(slot_ids[b]);
    out_slot           = slot;
    if (slot == -1) { out_src = out_dst = 0; out_accepted = out_init = 0; return true; }
    out_src      = static_cast<int64_t>(source_block_ids[b]);
    out_dst      = static_cast<int64_t>(dest_block_ids[b]);
    out_accepted = prev_accept_lengths[b];
    out_init     = init_kinds[b];
    const int32_t cnt = history_valid_lengths[b];
    return (slot >= 0 && slot < n_slots) && (out_dst > 0 && out_dst < n_blocks)
           && (out_init == 2 || (out_src > 0 && out_src < n_blocks))
           && ((out_init == 0 && out_accepted >= 1 && out_accepted <= cnt && cnt <= capacity)
               || ((out_init == 1 || out_init == 2) && out_accepted == 0 && cnt == 0));
}

template<typename StateT>
__global__ void __launch_bounds__(kGdnCtaThreads, 2)
    gdnReplayRebuildSsmKernel(const __grid_constant__ GdnReplayRebuildParams<StateT> p) {
    const int32_t hv = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp_id = tid >> 5, lane = tid & 31;
    __shared__ alignas(16) float s_k[kRebuildChunk][kGdnDim], s_u[kRebuildChunk][kGdnDim];
    __shared__ float s_exp_g[kRebuildChunk];
    __shared__ int64_t s_slot, s_src, s_dst;
    __shared__ int32_t s_accepted, s_init;
    pdl_grid_dependency_sync();
    if (hv >= p.HV || b >= p.B) { pdl_trigger_launch_completion(); return; }
    if (tid == 0) {
        int64_t slot = 0, src = 0, dst = 0;
        int32_t accepted = 0, init = 0;
        if (!validateReplayRow(p.slot_ids, p.source_block_ids, p.dest_block_ids, p.prev_accept_lengths,
                               p.history_valid_lengths, p.init_kinds, b, p.n_slots, p.n_blocks, p.capacity,
                               slot, src, dst, accepted, init)) __trap();
        s_slot = slot; s_src = src; s_dst = dst; s_accepted = accepted; s_init = init;
    }
    __syncthreads();
    const int64_t slot = s_slot, src = s_src, dst = s_dst;
    const int32_t accepted = s_accepted, init = s_init;
    if (slot == -1 || (init == 1 && accepted == 0 && src == dst)) { pdl_trigger_launch_completion(); return; }

    const int32_t i_h = hv / (p.HV / p.H), v_base = warp_id * kGdnRowsPerWarp, k_start = lane * kGdnColsPerLane;
    const int64_t ssm_hv_off = static_cast<int64_t>(hv) * kGdnDim * kGdnDim;
    float h[kGdnRowsPerWarp][kGdnColsPerLane]{};
    if (init != 2) {
        const StateT* h0_warp = p.ssm_states + src * p.ssm_stride_block + ssm_hv_off + static_cast<int64_t>(v_base) * kGdnDim + k_start;
#pragma unroll
        for (int r = 0; r < kGdnRowsPerWarp; ++r) loadVec4Float<StateT, true>(h0_warp + static_cast<int64_t>(r) * kGdnDim, h[r]);
    }
    for (int32_t base = 0; base < accepted; base += kRebuildChunk) {
        const int32_t chunk_len = min(kRebuildChunk, accepted - base);
        if (warp_id < chunk_len) {
            const int64_t slot_t = slot * p.capacity + base + warp_id;
            float kv[4];
            loadVec4Float<float, true>(p.k_log + (slot_t * p.H + i_h) * kGdnDim + k_start, kv);
            reinterpret_cast<float4*>(s_k[warp_id])[lane] = make_float4(kv[0], kv[1], kv[2], kv[3]);
            if (lane == 0) s_exp_g[warp_id] = expf(p.g_log[slot_t * p.HV + hv]);
        } else if (warp_id < 2 * chunk_len) {
            const int32_t step = warp_id - chunk_len;
            float uv[4];
            loadVec4Float<float, true>(p.u_log + ((slot * p.capacity + base + step) * p.HV + hv) * kGdnDim + k_start, uv);
            reinterpret_cast<float4*>(s_u[step])[lane] = make_float4(uv[0], uv[1], uv[2], uv[3]);
        }
        __syncthreads();
        for (int32_t step = 0; step < chunk_len; ++step) {
            const float exp_g = s_exp_g[step];
            const float4 k4 = reinterpret_cast<const float4*>(s_k[step])[lane];
#pragma unroll
            for (int r = 0; r < kGdnRowsPerWarp; ++r) {
                const float u_r = s_u[step][v_base + r];
                h[r][0] = fmaf(u_r, k4.x, h[r][0] * exp_g); h[r][1] = fmaf(u_r, k4.y, h[r][1] * exp_g);
                h[r][2] = fmaf(u_r, k4.z, h[r][2] * exp_g); h[r][3] = fmaf(u_r, k4.w, h[r][3] * exp_g);
            }
        }
        if (base + kRebuildChunk < accepted) __syncthreads();
    }
    StateT* ht_warp = p.ssm_states + dst * p.ssm_stride_block + ssm_hv_off + static_cast<int64_t>(v_base) * kGdnDim + k_start;
#pragma unroll
    for (int r = 0; r < kGdnRowsPerWarp; ++r) storeVec4FromFloat<StateT, false>(ht_warp + static_cast<int64_t>(r) * kGdnDim, h[r]);
    __syncthreads();
    pdl_trigger_launch_completion();
}

template<typename ValT>
__global__ void __launch_bounds__(kConvCtaThreads, 8)
    gdnReplayConvKernel(const __grid_constant__ GdnReplayConvParams<ValT> p) {
    constexpr int32_t kMaxTaps = kMaxConvWidth - 1;
    const int32_t W = p.W_arg, tid = static_cast<int32_t>(threadIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.x) * kConvChansPerCta + tid * 4, b = static_cast<int32_t>(blockIdx.y);
    const bool c_valid = (b < p.B && c < p.C);

    float w[kMaxConvWidth][4];
    if (c_valid) {
        for (int32_t tap = 0; tap < W; ++tap)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                w[tap][j] = readScalarKind(p.conv_weights_ptr, static_cast<int64_t>(c + j) * p.cw_sc + tap * p.cw_sw, p.cw_kind);
    }
    __shared__ int64_t s_slot, s_src, s_dst;
    __shared__ int32_t s_accepted, s_init;
    pdl_grid_dependency_sync();
    if (b >= p.B) { pdl_trigger_launch_completion(); return; }
    if (tid == 0) {
        int64_t slot = 0, src = 0, dst = 0;
        int32_t accepted = 0, init = 0;
        if (!validateReplayRow(p.slot_ids, p.source_block_ids, p.dest_block_ids, p.prev_accept_lengths,
                               p.history_valid_lengths, p.init_kinds, b, p.n_slots, p.n_blocks, p.capacity,
                               slot, src, dst, accepted, init)) __trap();
        s_slot = slot; s_src = src; s_dst = dst; s_accepted = accepted; s_init = init;
    }
    __syncthreads();
    const int64_t slot = s_slot, src = s_src, dst = s_dst;
    const int32_t accepted = s_accepted, init = s_init;
    if (slot == -1) { pdl_trigger_launch_completion(); return; }

    if (c_valid) {
        float h[kMaxTaps][4];
        for (int32_t tap = 0; tap < W - 1; ++tap) {
            const int32_t hi = accepted + tap, pt = hi - (W - 1);
            if (init == 2) h[tap][0] = h[tap][1] = h[tap][2] = h[tap][3] = 0.0f;
            else if (hi < W - 1) loadVec4Float(p.conv_states + src * p.conv_stride_block + static_cast<int64_t>(hi) * p.C + c, h[tap]);
            else loadVec4Float(p.conv_inputs + (slot * p.capacity + pt) * p.C + c, h[tap]);
        }
        for (int32_t tap = 0; tap < W - 1; ++tap)
            storeVec4FromFloat(p.conv_states + dst * p.conv_stride_block + static_cast<int64_t>(tap) * p.C + c, h[tap]);

        for (int32_t t = 0; t < p.T; ++t) {
            const int64_t row_t = static_cast<int64_t>(b) * p.T + t;
            float raw[4], acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, silu_out[4];
            loadVec4Float(p.mixed_qkv + row_t * p.qkv_stride + c, raw);
            for (int32_t tap = 0; tap < W - 1; ++tap)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j] = fmaf(h[tap][j], w[tap][j], acc[j]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[j] = fmaf(raw[j], w[W - 1][j], acc[j]);
                silu_out[j] = acc[j] / (1.0f + expf(-acc[j]));
            }
            storeVec4FromFloat(p.convolved + row_t * p.C + c, silu_out);
            storeVec4FromFloat(p.conv_inputs + (slot * p.capacity + t) * p.C + c, raw);
            for (int32_t tap = 0; tap + 1 < W - 1; ++tap)
#pragma unroll
                for (int j = 0; j < 4; ++j) h[tap][j] = h[tap + 1][j];
#pragma unroll
            for (int j = 0; j < 4; ++j) h[W - 2][j] = raw[j];
        }
    }
    __syncthreads();
    pdl_trigger_launch_completion();
}

template<typename StateT, typename ValT, bool OUTPUT_UE8M0>
__global__ void __launch_bounds__(kGdnCtaThreads, 2)
    gdnReplayVerifyPrefetchKernel(const __grid_constant__ GdnReplayVerifyParams<StateT, ValT> p) {
    const int32_t hv = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp_id = tid >> 5, lane = tid & 31, T = p.T;
    __shared__ alignas(16) float s_k[kGdnMaxPrefetchT][kGdnDim], s_q[kGdnMaxPrefetchT][kGdnDim],
        s_v[kGdnMaxPrefetchT][kGdnDim], s_o[kGdnMaxPrefetchT][kGdnDim], s_w[kGdnDim];
    __shared__ float s_gate[kGdnMaxPrefetchT], s_exp_g[kGdnMaxPrefetchT], s_beta[kGdnMaxPrefetchT], s_kq[kGdnMaxPrefetchT];

    if (hv >= p.HV || b >= p.B) { pdl_grid_dependency_sync(); pdl_trigger_launch_completion(); return; }
    const int32_t k_start = lane * kGdnColsPerLane;
    if (warp_id == 14) {
        float w_vals[4];
        loadVec4WeightKind(p.norm_weight_ptr, (p.shared_weight ? 0 : static_cast<int64_t>(hv) * kGdnDim) + k_start,
                           p.weight_kind, w_vals);
        reinterpret_cast<float4*>(s_w)[lane] = make_float4(w_vals[0], w_vals[1], w_vals[2], w_vals[3]);
    }
    pdl_grid_dependency_sync();

    const int64_t slot = static_cast<int64_t>(p.slot_ids[b]);
    if (slot == -1) {
        if (warp_id == 0)
            zeroOutputsWarp<ValT, OUTPUT_UE8M0>(p.output_q, p.output_s, p.output_y, p.stride_q_row, p.stride_y_row,
                                                p.aligned_M, b, T, hv, p.HV, p.quant_eps, lane);
        __syncthreads();
        pdl_trigger_launch_completion();
        return;
    }

    const int32_t group_sz = p.HV / p.H, i_h = hv / group_sz;
    const bool    has_init = (p.init_kinds[b] != 2);
    const StateT* h0_hv = has_init ? (p.ssm_states + static_cast<int64_t>(p.dest_block_ids[b]) * p.ssm_stride_block
                                      + static_cast<int64_t>(hv) * kGdnDim * kGdnDim)
                                   : nullptr;
    constexpr int32_t kSubRows = 4, kSubCols = 8;
    const int32_t subwarp = tid >> 4, slane = tid & 15, v_sub = subwarp * kSubRows, v_base = warp_id * kGdnRowsPerWarp;
    const int32_t c_a = slane * 4, c_b = 64 + slane * 4;

    float h16[kSubRows][kSubCols]{};
    float h32[kGdnRowsPerWarp][kGdnColsPerLane]{};
    if constexpr (sizeof(StateT) == 2) {
        if (has_init) {
            const StateT* h0_sub = h0_hv + static_cast<int64_t>(v_sub) * kGdnDim;
#pragma unroll
            for (int r = 0; r < kSubRows; ++r)
                loadSwizzled8Float<StateT>(h0_sub + static_cast<int64_t>(r) * kGdnDim + c_a,
                                           h0_sub + static_cast<int64_t>(r) * kGdnDim + c_b, h16[r]);
        }
    } else if (has_init) {
        const StateT* h0_warp = h0_hv + static_cast<int64_t>(v_base) * kGdnDim + k_start;
#pragma unroll
        for (int r = 0; r < kGdnRowsPerWarp; ++r) loadVec4Float<StateT, true>(h0_warp + static_cast<int64_t>(r) * kGdnDim, h32[r]);
    }

    if (warp_id < T) {
        const int32_t step = warp_id, sub = lane >> 4, col = slane * 8;
        const ValT* base_bt = p.convolved + (static_cast<int64_t>(b) * T + step) * p.C;
        const ValT* src_ptr = base_bt + static_cast<int64_t>(sub == 0 ? (p.H + i_h) : i_h) * kGdnDim + col;
        float vec[8];
        loadVec8Float(src_ptr, vec);
        float mult = (sub == 0) ? 1.0f : p.q_scale;
        if (p.use_qk_l2norm) {
            float sq = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sq = fmaf(vec[j], vec[j], sq);
            mult *= rsqrtf(subwarpReduceSum16(sq) + kGdnL2NormEps);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) vec[j] *= mult;
        float kq_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) kq_part = fmaf(vec[j], __shfl_xor_sync(0xFFFFFFFFu, vec[j], 16), kq_part);
        kq_part = subwarpReduceSum16(kq_part);
        if (sub == 0 && slane == 0) s_kq[step] = kq_part;
        float(*dst_arr)[kGdnDim] = (sub == 0) ? s_k : s_q;
        reinterpret_cast<float4*>(&dst_arr[step][col])[0] = make_float4(vec[0], vec[1], vec[2], vec[3]);
        reinterpret_cast<float4*>(&dst_arr[step][col])[1] = make_float4(vec[4], vec[5], vec[6], vec[7]);
    } else if (warp_id == 15 && lane < T) {
        const float a_val = readScalarKind(p.a_ptr, static_cast<int64_t>(b) * p.stride_ab + static_cast<int64_t>(lane) * p.stride_at + hv, p.a_kind);
        const float b_val = readScalarKind(p.b_ptr, static_cast<int64_t>(b) * p.stride_bb + static_cast<int64_t>(lane) * p.stride_bt + hv, p.b_kind);
        const float dt_bias = readScalarKind(p.dt_bias_ptr, hv, p.dt_bias_kind);
        const float neg_exp_alog = -expf(readScalarKind(p.a_log_ptr, hv, p.alog_kind));
        const float x = a_val + dt_bias;
        const float gate = neg_exp_alog * ((x <= kGdnGatingThr) ? log1pf(expf(x)) : x);
        s_gate[lane] = gate;
        s_exp_g[lane] = expf(gate);
        s_beta[lane] = roundBetaByKind(1.0f / (1.0f + expf(-b_val)), p.b_kind);
    }

    const int64_t v_chan_off = static_cast<int64_t>(2 * p.H + hv) * kGdnDim;
    for (int32_t idx = tid; idx < T * kGdnDim; idx += kGdnCtaThreads) {
        const int32_t step = idx / kGdnDim, r = idx & (kGdnDim - 1);
        s_v[step][r] = toFloat(p.convolved[(static_cast<int64_t>(b) * T + step) * p.C + v_chan_off + r]);
    }
    __syncthreads();

    if constexpr (sizeof(StateT) == 2) {
        for (int32_t t = 0; t < T; ++t) {
            const float  exp_g = s_exp_g[t], beta = s_beta[t], kq = s_kq[t];
            const float4 k_a = *reinterpret_cast<const float4*>(&s_k[t][c_a]), k_b = *reinterpret_cast<const float4*>(&s_k[t][c_b]);
            const float4 q_a = *reinterpret_cast<const float4*>(&s_q[t][c_a]), q_b = *reinterpret_cast<const float4*>(&s_q[t][c_b]);
            float hk[kSubRows], hq[kSubRows];
#pragma unroll
            for (int r = 0; r < kSubRows; ++r) {
                hk[r] = fmaf(h16[r][0], k_a.x, fmaf(h16[r][1], k_a.y, fmaf(h16[r][2], k_a.z,
                             fmaf(h16[r][3], k_a.w, fmaf(h16[r][4], k_b.x, fmaf(h16[r][5], k_b.y,
                             fmaf(h16[r][6], k_b.z, h16[r][7] * k_b.w)))))));
                hq[r] = fmaf(h16[r][0], q_a.x, fmaf(h16[r][1], q_a.y, fmaf(h16[r][2], q_a.z,
                             fmaf(h16[r][3], q_a.w, fmaf(h16[r][4], q_b.x, fmaf(h16[r][5], q_b.y,
                             fmaf(h16[r][6], q_b.z, h16[r][7] * q_b.w)))))));
            }
#pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1)
#pragma unroll
                for (int r = 0; r < kSubRows; ++r) {
                    hk[r] += __shfl_xor_sync(0xFFFFFFFFu, hk[r], mask, 16);
                    hq[r] += __shfl_xor_sync(0xFFFFFFFFu, hq[r], mask, 16);
                }
#pragma unroll
            for (int r = 0; r < kSubRows; ++r) {
                const float dv = (s_v[t][v_sub + r] - exp_g * hk[r]) * beta;
                if (slane == 0) {
                    s_v[t][v_sub + r] = dv;
                    s_o[t][v_sub + r] = fmaf(exp_g, hq[r], dv * kq);
                }
                h16[r][0] = fmaf(dv, k_a.x, h16[r][0] * exp_g); h16[r][1] = fmaf(dv, k_a.y, h16[r][1] * exp_g);
                h16[r][2] = fmaf(dv, k_a.z, h16[r][2] * exp_g); h16[r][3] = fmaf(dv, k_a.w, h16[r][3] * exp_g);
                h16[r][4] = fmaf(dv, k_b.x, h16[r][4] * exp_g); h16[r][5] = fmaf(dv, k_b.y, h16[r][5] * exp_g);
                h16[r][6] = fmaf(dv, k_b.z, h16[r][6] * exp_g); h16[r][7] = fmaf(dv, k_b.w, h16[r][7] * exp_g);
            }
        }
    } else {
        for (int32_t t = 0; t < T; ++t) {
            const float  exp_g = s_exp_g[t], beta = s_beta[t], kq = s_kq[t];
            const float4 k4 = reinterpret_cast<const float4*>(s_k[t])[lane], q4 = reinterpret_cast<const float4*>(s_q[t])[lane];
            float partial_hk[kGdnRowsPerWarp], partial_oq[kGdnRowsPerWarp];
#pragma unroll
            for (int r = 0; r < kGdnRowsPerWarp; ++r) {
                partial_hk[r] = warpReduceSum(fmaf(h32[r][0], k4.x, fmaf(h32[r][1], k4.y, fmaf(h32[r][2], k4.z, h32[r][3] * k4.w))));
                partial_oq[r] = warpReduceSum(fmaf(h32[r][0], q4.x, fmaf(h32[r][1], q4.y, fmaf(h32[r][2], q4.z, h32[r][3] * q4.w))));
            }
#pragma unroll
            for (int r = 0; r < kGdnRowsPerWarp; ++r) {
                const float dv = (s_v[t][v_base + r] - exp_g * partial_hk[r]) * beta;
                if (lane == 0) {
                    s_v[t][v_base + r] = dv;
                    s_o[t][v_base + r] = fmaf(exp_g, partial_oq[r], dv * kq);
                }
                h32[r][0] = fmaf(dv, k4.x, h32[r][0] * exp_g); h32[r][1] = fmaf(dv, k4.y, h32[r][1] * exp_g);
                h32[r][2] = fmaf(dv, k4.z, h32[r][2] * exp_g); h32[r][3] = fmaf(dv, k4.w, h32[r][3] * exp_g);
            }
        }
    }
    __syncthreads();

    if (warp_id < T) {
        const int64_t row_t = static_cast<int64_t>(b) * T + warp_id;
        float zv[4];
        loadVec4Float(p.z + row_t * p.stride_zb + static_cast<int64_t>(hv) * kGdnDim + k_start, zv);
        normGatedEpilogueWarpVec4<ValT, OUTPUT_UE8M0>(s_o[warp_id], make_float4(zv[0], zv[1], zv[2], zv[3]), s_w,
                                                      p.output_q, p.output_s, p.output_y, p.stride_q_row, p.stride_y_row,
                                                      p.aligned_M, row_t, hv, p.HV, p.norm_eps, p.quant_eps, lane, p.is_sigmoid);
    }
    if (warp_id >= 8) {
        for (int32_t t = warp_id - 8; t < T; t += 8) {
            const int64_t slot_t = slot * p.capacity + t;
            const float4  u4     = reinterpret_cast<const float4*>(s_v[t])[lane];
            const float   uv[4]  = {u4.x, u4.y, u4.z, u4.w};
            storeVec4FromFloat<float, true>(p.u_log + (slot_t * p.HV + hv) * kGdnDim + k_start, uv);
            if (hv == i_h * group_sz) {
                const float4 k4 = reinterpret_cast<const float4*>(s_k[t])[lane];
                const float  kv[4] = {k4.x, k4.y, k4.z, k4.w};
                storeVec4FromFloat<float, true>(p.k_log + (slot_t * p.H + i_h) * kGdnDim + k_start, kv);
            }
            if (lane == 0) p.g_log[slot_t * p.HV + hv] = s_gate[t];
        }
    }
    __syncthreads();
    pdl_trigger_launch_completion();
}

template<typename StateT, typename ValT, bool OUTPUT_UE8M0>
__global__ void __launch_bounds__(kGdnCtaThreads, 2)
    gdnReplayVerifyLoopKernel(const __grid_constant__ GdnReplayVerifyParams<StateT, ValT> p) {
    const int32_t hv = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp_id = tid >> 5, lane = tid & 31;
    __shared__ alignas(16) float s_k[kGdnDim], s_q[kGdnDim], s_v[kGdnDim], s_u[kGdnDim], s_o[kGdnDim], s_z[2][kGdnDim], s_w[kGdnDim];
    __shared__ float s_neg_exp_alog, s_dt_bias, s_exp_g, s_beta;

    if (hv >= p.HV || b >= p.B) { pdl_grid_dependency_sync(); pdl_trigger_launch_completion(); return; }
    const int32_t k_start = lane * kGdnColsPerLane;
    if (warp_id == 6) {
        float w_vals[4];
        loadVec4WeightKind(p.norm_weight_ptr, (p.shared_weight ? 0 : static_cast<int64_t>(hv) * kGdnDim) + k_start, p.weight_kind, w_vals);
        reinterpret_cast<float4*>(s_w)[lane] = make_float4(w_vals[0], w_vals[1], w_vals[2], w_vals[3]);
    }
    if (tid == 0) {
        s_neg_exp_alog = -expf(readScalarKind(p.a_log_ptr, hv, p.alog_kind));
        s_dt_bias = readScalarKind(p.dt_bias_ptr, hv, p.dt_bias_kind);
    }
    pdl_grid_dependency_sync();

    const int64_t slot = static_cast<int64_t>(p.slot_ids[b]);
    if (slot == -1) {
        if (warp_id == 0)
            zeroOutputsWarp<ValT, OUTPUT_UE8M0>(p.output_q, p.output_s, p.output_y, p.stride_q_row, p.stride_y_row,
                                                p.aligned_M, b, p.T, hv, p.HV, p.quant_eps, lane);
        __syncthreads();
        pdl_trigger_launch_completion();
        return;
    }

    const int32_t group_sz = p.HV / p.H, i_h = hv / group_sz, v_base = warp_id * kGdnRowsPerWarp;
    const bool is_stash_k_w = (hv == i_h * group_sz), has_init = (p.init_kinds[b] != 2);
    const int64_t dst = static_cast<int64_t>(p.dest_block_ids[b]), ssm_hv_off = static_cast<int64_t>(hv) * kGdnDim * kGdnDim;
    const int64_t v_chan_off = static_cast<int64_t>(2 * p.H + hv) * kGdnDim;
    float h[kGdnRowsPerWarp][kGdnColsPerLane]{};
    if (has_init) {
        const StateT* h0_warp = p.ssm_states + dst * p.ssm_stride_block + ssm_hv_off + static_cast<int64_t>(v_base) * kGdnDim + k_start;
#pragma unroll
        for (int r = 0; r < kGdnRowsPerWarp; ++r) loadVec4Float<StateT, true>(h0_warp + static_cast<int64_t>(r) * kGdnDim, h[r]);
    }

    auto prep_step = [&](int32_t step) {
        const int64_t row_t = static_cast<int64_t>(b) * p.T + step, slot_t = slot * p.capacity + step;
        const ValT* base_bt = p.convolved + row_t * p.C;
        if (warp_id == 0) {
            float kv[4];
            loadVec4Float(base_bt + static_cast<int64_t>(p.H + i_h) * kGdnDim + k_start, kv);
            if (p.use_qk_l2norm) {
                const float k_inv = rsqrtf(warpReduceSum(fmaf(kv[0], kv[0], fmaf(kv[1], kv[1], fmaf(kv[2], kv[2], kv[3] * kv[3])))) + kGdnL2NormEps);
                for (int i = 0; i < 4; ++i) kv[i] *= k_inv;
            }
            reinterpret_cast<float4*>(s_k)[lane] = make_float4(kv[0], kv[1], kv[2], kv[3]);
            if (is_stash_k_w) storeVec4FromFloat<float, true>(p.k_log + (slot_t * p.H + i_h) * kGdnDim + k_start, kv);
        } else if (warp_id == 1) {
            float qv[4];
            loadVec4Float(base_bt + static_cast<int64_t>(i_h) * kGdnDim + k_start, qv);
            float mult = p.q_scale;
            if (p.use_qk_l2norm) mult *= rsqrtf(warpReduceSum(fmaf(qv[0], qv[0], fmaf(qv[1], qv[1], fmaf(qv[2], qv[2], qv[3] * qv[3])))) + kGdnL2NormEps);
            reinterpret_cast<float4*>(s_q)[lane] = make_float4(qv[0] * mult, qv[1] * mult, qv[2] * mult, qv[3] * mult);
        } else if (warp_id == 2) {
            float vv[4];
            loadVec4Float(base_bt + v_chan_off + k_start, vv);
            reinterpret_cast<float4*>(s_v)[lane] = make_float4(vv[0], vv[1], vv[2], vv[3]);
        } else if (warp_id == 3 && lane == 0) {
            const float a_val = readScalarKind(p.a_ptr, static_cast<int64_t>(b) * p.stride_ab + static_cast<int64_t>(step) * p.stride_at + hv, p.a_kind);
            const float b_val = readScalarKind(p.b_ptr, static_cast<int64_t>(b) * p.stride_bb + static_cast<int64_t>(step) * p.stride_bt + hv, p.b_kind);
            const float x = a_val + s_dt_bias;
            const float gate = s_neg_exp_alog * ((x <= kGdnGatingThr) ? log1pf(expf(x)) : x);
            s_exp_g = expf(gate);
            s_beta = roundBetaByKind(1.0f / (1.0f + expf(-b_val)), p.b_kind);
            p.g_log[slot_t * p.HV + hv] = gate;
        } else if (warp_id == 4) {
            float zv[4];
            loadVec4Float(p.z + row_t * p.stride_zb + static_cast<int64_t>(hv) * kGdnDim + k_start, zv);
            reinterpret_cast<float4*>(s_z[step & 1])[lane] = make_float4(zv[0], zv[1], zv[2], zv[3]);
        }
    };
    prep_step(0);

    for (int32_t t = 0; t < p.T; ++t) {
        __syncthreads();
        const float exp_g = s_exp_g, beta = s_beta;
        const float4 k4 = reinterpret_cast<const float4*>(s_k)[lane], q4 = reinterpret_cast<const float4*>(s_q)[lane];
        float phk[kGdnRowsPerWarp], poq[kGdnRowsPerWarp];
#pragma unroll
        for (int r = 0; r < kGdnRowsPerWarp; ++r) {
            for (int c = 0; c < kGdnColsPerLane; ++c) h[r][c] *= exp_g;
            phk[r] = warpReduceSum(fmaf(h[r][0], k4.x, fmaf(h[r][1], k4.y, fmaf(h[r][2], k4.z, h[r][3] * k4.w))));
        }
#pragma unroll
        for (int r = 0; r < kGdnRowsPerWarp; ++r) {
            const float dv = (s_v[v_base + r] - phk[r]) * beta;
            if (lane == 0) s_u[v_base + r] = dv;
            h[r][0] = fmaf(dv, k4.x, h[r][0]); h[r][1] = fmaf(dv, k4.y, h[r][1]);
            h[r][2] = fmaf(dv, k4.z, h[r][2]); h[r][3] = fmaf(dv, k4.w, h[r][3]);
            poq[r] = warpReduceSum(fmaf(h[r][0], q4.x, fmaf(h[r][1], q4.y, fmaf(h[r][2], q4.z, h[r][3] * q4.w))));
            if (lane == 0) s_o[v_base + r] = poq[r];
        }
        __syncthreads();
        const int64_t row_t = static_cast<int64_t>(b) * p.T + t, slot_t = slot * p.capacity + t;
        if (warp_id == 0) {
            normGatedEpilogueWarpVec4<ValT, OUTPUT_UE8M0>(s_o, reinterpret_cast<const float4*>(s_z[t & 1])[lane], s_w,
                                                          p.output_q, p.output_s, p.output_y, p.stride_q_row, p.stride_y_row,
                                                          p.aligned_M, row_t, hv, p.HV, p.norm_eps, p.quant_eps, lane, p.is_sigmoid);
        } else if (warp_id == 5) {
            const float4 u4 = reinterpret_cast<const float4*>(s_u)[lane];
            const float uv[4] = {u4.x, u4.y, u4.z, u4.w};
            storeVec4FromFloat<float, true>(p.u_log + (slot_t * p.HV + hv) * kGdnDim + k_start, uv);
        }
        if (t + 1 < p.T && warp_id <= 4) prep_step(t + 1);
    }
    __syncthreads();
    pdl_trigger_launch_completion();
}

}  // namespace

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>, std::optional<at::Tensor>>
gdn_linear_replay_norm_quant_cuda(const at::Tensor& mixed_qkv,
                                  const at::Tensor& z,
                                  const at::Tensor& a,
                                  const at::Tensor& b,
                                  const at::Tensor& conv_weights,
                                  const at::Tensor& a_log,
                                  const at::Tensor& dt_bias,
                                  const at::Tensor& norm_weight,
                                  at::Tensor&       ssm_states,
                                  at::Tensor&       conv_states,
                                  at::Tensor&       k_log,
                                  at::Tensor&       u_log,
                                  at::Tensor&       g_log,
                                  at::Tensor&       conv_inputs,
                                  const at::Tensor& slot_ids,
                                  const at::Tensor& source_block_ids,
                                  const at::Tensor& dest_block_ids,
                                  const at::Tensor& prev_accept_lengths,
                                  const at::Tensor& history_valid_lengths,
                                  const at::Tensor& init_kinds,
                                  int64_t           num_k_heads,
                                  int64_t           num_v_heads,
                                  int64_t           head_dim,
                                  double            scale,
                                  double            norm_eps,
                                  bool              is_sigmoid,
                                  bool              output_ue8m0,
                                  bool              use_qk_l2norm) {
    const auto dev = mixed_qkv.device();
    const at::Tensor* const all_tensors[] = {
        &mixed_qkv, &z, &a, &b, &conv_weights, &a_log, &dt_bias, &norm_weight,
        &ssm_states, &conv_states, &k_log, &u_log, &g_log, &conv_inputs, &slot_ids,
        &source_block_ids, &dest_block_ids, &prev_accept_lengths, &history_valid_lengths, &init_kinds};
    for (const at::Tensor* t : all_tensors) {
        CHECK_CUDA((*t));
        TORCH_CHECK(t->device() == dev, "gdn_linear_replay_norm_quant: device mismatch");
    }
    TORCH_CHECK(head_dim == kGdnDim && num_k_heads > 0 && num_v_heads >= num_k_heads && num_v_heads % num_k_heads == 0,
                "gdn_linear_replay_norm_quant: invalid head dims");
    const int64_t H64 = num_k_heads, HV64 = num_v_heads, C64 = (2 * H64 + HV64) * kGdnDim, outK = HV64 * kGdnDim;
    TORCH_CHECK(slot_ids.dim() == 1 && slot_ids.scalar_type() == at::ScalarType::Int && slot_ids.stride(0) == 1,
                "gdn_linear_replay_norm_quant: invalid slot_ids");
    const int64_t B64 = slot_ids.size(0), M64 = mixed_qkv.size(0);
    TORCH_CHECK(B64 > 0 && B64 <= 65535 && HV64 <= 65535 && M64 > 0 && (M64 % B64) == 0 && mixed_qkv.dim() == 2
                    && mixed_qkv.size(1) == C64 && mixed_qkv.stride(1) == 1
                    && (mixed_qkv.scalar_type() == at::ScalarType::BFloat16 || mixed_qkv.scalar_type() == at::ScalarType::Half)
                    && (!output_ue8m0 || mixed_qkv.scalar_type() == at::ScalarType::BFloat16)
                    && z.dim() == 2 && z.size(0) == M64 && z.size(1) == outK && z.stride(1) == 1
                    && z.scalar_type() == mixed_qkv.scalar_type(),
                "gdn_linear_replay_norm_quant: invalid mixed_qkv/z");
    const int64_t T64 = M64 / B64;
    auto parse_gate_strides = [&](const at::Tensor& t, const char* name) -> std::pair<int64_t, int64_t> {
        TORCH_CHECK(((t.dim() == 2 && t.size(0) == M64) || (t.dim() == 3 && t.size(0) == B64 && t.size(1) == T64))
                        && t.size(-1) == HV64 && t.stride(-1) == 1,
                    "gdn_linear_replay_norm_quant: invalid gate tensor ", name);
        return (t.dim() == 2) ? std::pair<int64_t, int64_t>{T64 * t.stride(0), t.stride(0)}
                              : std::pair<int64_t, int64_t>{t.stride(0), t.stride(1)};
    };
    const auto sa = parse_gate_strides(a, "a"), sb = parse_gate_strides(b, "b");
    const int64_t stride_ab = sa.first, stride_at = sa.second, stride_bb = sb.first, stride_bt = sb.second;
    const int64_t W64 = conv_weights.size(1), n_blocks = ssm_states.size(0), n_slots = u_log.size(0), capacity = u_log.size(1);
    TORCH_CHECK(conv_weights.dim() == 2 && conv_weights.size(0) == C64 && W64 >= 2 && W64 <= kMaxConvWidth
                    && a_log.dim() == 1 && a_log.size(0) == HV64 && a_log.stride(0) == 1
                    && dt_bias.dim() == 1 && dt_bias.size(0) == HV64 && dt_bias.stride(0) == 1
                    && norm_weight.dim() == 1 && norm_weight.stride(0) == 1 && (norm_weight.size(0) == kGdnDim || norm_weight.size(0) == outK)
                    && ssm_states.dim() == 4 && n_blocks > 0 && ssm_states.size(1) == HV64 && ssm_states.size(2) == kGdnDim
                    && ssm_states.size(3) == kGdnDim && ssm_states.stride(3) == 1 && ssm_states.stride(2) == kGdnDim
                    && ssm_states.stride(1) == kGdnDim * kGdnDim && conv_states.dim() == 3 && conv_states.size(0) == n_blocks
                    && conv_states.size(1) == W64 - 1 && conv_states.size(2) == C64
                    && conv_states.scalar_type() == mixed_qkv.scalar_type() && conv_states.stride(2) == 1 && conv_states.stride(1) == C64
                    && n_slots > 0 && capacity > 0 && T64 <= capacity
                    && k_log.dim() == 4 && k_log.is_contiguous() && k_log.scalar_type() == at::ScalarType::Float
                    && k_log.size(0) == n_slots && k_log.size(1) == capacity && k_log.size(2) == H64 && k_log.size(3) == kGdnDim
                    && u_log.dim() == 4 && u_log.is_contiguous() && u_log.scalar_type() == at::ScalarType::Float
                    && u_log.size(2) == HV64 && u_log.size(3) == kGdnDim
                    && g_log.dim() == 4 && g_log.is_contiguous() && g_log.scalar_type() == at::ScalarType::Float
                    && g_log.size(0) == n_slots && g_log.size(1) == capacity && g_log.size(2) == HV64 && g_log.size(3) == 1
                    && conv_inputs.dim() == 3 && conv_inputs.is_contiguous() && conv_inputs.scalar_type() == mixed_qkv.scalar_type()
                    && conv_inputs.size(0) == n_slots && conv_inputs.size(1) == capacity && conv_inputs.size(2) == C64,
                "gdn_linear_replay_norm_quant: invalid weight/state/history layouts");
    for (const at::Tensor* rt : {&source_block_ids, &dest_block_ids, &prev_accept_lengths, &history_valid_lengths, &init_kinds}) {
        TORCH_CHECK(rt->dim() == 1 && rt->scalar_type() == at::ScalarType::Int && rt->size(0) == B64 && rt->stride(0) == 1,
                    "gdn_linear_replay_norm_quant: row metadata must be contiguous int32 [B]");
    }
    const ScalarKind a_kind = getScalarKind(a.scalar_type(), "gdn_linear_replay_norm_quant", "a");
    const ScalarKind b_kind = getScalarKind(b.scalar_type(), "gdn_linear_replay_norm_quant", "b");
    const ScalarKind cw_kind = getScalarKind(conv_weights.scalar_type(), "gdn_linear_replay_norm_quant", "conv_weights");
    const ScalarKind alog_kind = getScalarKind(a_log.scalar_type(), "gdn_linear_replay_norm_quant", "a_log");
    const ScalarKind dt_bias_kind = getScalarKind(dt_bias.scalar_type(), "gdn_linear_replay_norm_quant", "dt_bias");
    const ScalarKind weight_kind = getScalarKind(norm_weight.scalar_type(), "gdn_linear_replay_norm_quant", "norm_weight");

    const c10::cuda::CUDAGuard device_guard(dev);
    const int32_t scale_cols = static_cast<int32_t>((HV64 + 3) / 4);
    const int64_t aligned_M  = (M64 + 3) / 4 * 4;
    std::optional<at::Tensor> y_fp8_opt, scales_opt, y_out_opt;
    uint32_t* out_s_ptr = nullptr;
    if (output_ue8m0) {
        y_fp8_opt    = at::empty({M64, outK}, mixed_qkv.options().dtype(at::ScalarType::Float8_e4m3fn));
        at::Tensor s = at::empty({scale_cols, aligned_M}, mixed_qkv.options().dtype(at::ScalarType::Int));
        out_s_ptr    = static_cast<uint32_t*>(s.data_ptr());
        scales_opt   = s.as_strided({M64, scale_cols}, {1, aligned_M});
    } else {
        y_out_opt = at::empty({M64, outK}, mixed_qkv.options());
    }
    at::Tensor   convolved = at::empty({M64, C64}, mixed_qkv.options());
    cudaStream_t stream    = at::cuda::getCurrentCUDAStream();
    const float  q_scale   = (scale > 0.0) ? static_cast<float>(scale) : (1.0f / std::sqrt(static_cast<float>(kGdnDim)));
    const dim3   grid_hv(static_cast<unsigned int>(HV64), static_cast<unsigned int>(B64));
    const dim3   grid_conv(static_cast<unsigned int>((C64 + kConvChansPerCta - 1) / kConvChansPerCta), static_cast<unsigned int>(B64));
    const int32_t B32 = B64, T32 = T64, H32 = H64, HV32 = HV64, C32 = C64, W32 = W64, cap32 = capacity;
    const auto *slot_ptr = slot_ids.data_ptr<int32_t>(), *src_ptr = source_block_ids.data_ptr<int32_t>(),
               *dst_ptr = dest_block_ids.data_ptr<int32_t>(), *acc_ptr = prev_accept_lengths.data_ptr<int32_t>(),
               *hist_ptr = history_valid_lengths.data_ptr<int32_t>(), *init_ptr = init_kinds.data_ptr<int32_t>();
    float *k_log_ptr = k_log.data_ptr<float>(), *u_log_ptr = u_log.data_ptr<float>(), *g_log_ptr = g_log.data_ptr<float>();

    auto launch_typed = [&](auto state_tag, auto val_tag, auto ue8m0_tag) {
        using StateT = decltype(state_tag);
        using ValT   = decltype(val_tag);
        GdnReplayRebuildParams<StateT> rebuild_params{
            reinterpret_cast<StateT*>(ssm_states.data_ptr()), k_log_ptr, u_log_ptr, g_log_ptr, slot_ptr, src_ptr,
            dst_ptr, acc_ptr, hist_ptr, init_ptr, B32, H32, HV32, cap32, n_slots, n_blocks, ssm_states.stride(0)};
        LAUNCH_KERNEL_WITH_PDL((gdnReplayRebuildSsmKernel<StateT>), grid_hv, kGdnCtaThreads, 0, stream, rebuild_params);
        GdnReplayConvParams<ValT> conv_params{
            reinterpret_cast<const ValT*>(mixed_qkv.data_ptr()), conv_weights.data_ptr(),
            reinterpret_cast<ValT*>(conv_states.data_ptr()), reinterpret_cast<ValT*>(conv_inputs.data_ptr()),
            reinterpret_cast<ValT*>(convolved.data_ptr()), slot_ptr, src_ptr, dst_ptr, acc_ptr, hist_ptr, init_ptr,
            B32, T32, C32, W32, cap32, n_slots, n_blocks, mixed_qkv.stride(0), conv_weights.stride(0),
            conv_weights.stride(1), conv_states.stride(0), cw_kind};
        LAUNCH_KERNEL_WITH_PDL((gdnReplayConvKernel<ValT>), grid_conv, kConvCtaThreads, 0, stream, conv_params);
        GdnReplayVerifyParams<StateT, ValT> verify_params{
            reinterpret_cast<const ValT*>(convolved.data_ptr()), reinterpret_cast<const ValT*>(z.data_ptr()),
            a.data_ptr(), b.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(), norm_weight.data_ptr(),
            reinterpret_cast<const StateT*>(ssm_states.data_ptr()),
            y_fp8_opt ? static_cast<c10::Float8_e4m3fn*>(y_fp8_opt->data_ptr()) : nullptr, out_s_ptr,
            y_out_opt ? reinterpret_cast<ValT*>(y_out_opt->data_ptr()) : nullptr,
            k_log_ptr, u_log_ptr, g_log_ptr, slot_ptr, dst_ptr, init_ptr, B32, T32, H32, HV32, C32, cap32, q_scale,
            static_cast<float>(norm_eps), kGdnQuantEps, is_sigmoid, use_qk_l2norm, (norm_weight.size(0) == kGdnDim),
            a_kind, b_kind, alog_kind, dt_bias_kind, weight_kind, z.stride(0), stride_ab, stride_at, stride_bb,
            stride_bt, ssm_states.stride(0), y_fp8_opt ? y_fp8_opt->stride(0) : 0, y_out_opt ? y_out_opt->stride(0) : 0,
            aligned_M};
        if (T32 <= kGdnMaxPrefetchT) {
            LAUNCH_KERNEL_WITH_PDL((gdnReplayVerifyPrefetchKernel<StateT, ValT, decltype(ue8m0_tag)::value>),
                                   grid_hv, kGdnCtaThreads, 0, stream, verify_params);
        } else {
            LAUNCH_KERNEL_WITH_PDL((gdnReplayVerifyLoopKernel<StateT, ValT, decltype(ue8m0_tag)::value>),
                                   grid_hv, kGdnCtaThreads, 0, stream, verify_params);
        }
    };
    auto dispatch_state = [&](auto val_tag, auto ue8m0_tag) {
        const at::ScalarType st = ssm_states.scalar_type();
        if (st == at::ScalarType::BFloat16)      launch_typed(__nv_bfloat16{}, val_tag, ue8m0_tag);
        else if (st == at::ScalarType::Half)     launch_typed(__half{}, val_tag, ue8m0_tag);
        else if (st == at::ScalarType::Float)    launch_typed(float{}, val_tag, ue8m0_tag);
        else TORCH_CHECK(false, "gdn_linear_replay_norm_quant: unsupported ssm_states dtype");
    };
    if (mixed_qkv.scalar_type() == at::ScalarType::BFloat16) {
        output_ue8m0 ? dispatch_state(__nv_bfloat16{}, std::true_type{}) : dispatch_state(__nv_bfloat16{}, std::false_type{});
    } else {
        dispatch_state(__half{}, std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {std::move(y_fp8_opt), std::move(scales_opt), std::move(y_out_opt)};
}

}  // namespace rtp_llm
