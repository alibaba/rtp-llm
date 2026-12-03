#pragma once

#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_fused_recurrent_norm_quant_internal.cuh"

namespace rtp_llm {
namespace gdn_fused_recurrent_detail {
namespace {

// Fast unrolled kernel for multi-step decode (2 <= T <= kGdnMaxPrefetchT):
// - __launch_bounds__(512, 2) targets <=64 regs/thread for 2 CTAs/SM
// - Early SSM prefetch before Phase 0 hides DRAM latency behind k/q/v/a/b/norm_w
// - Warp-pair kq precomputation + column-swizzled 16-lane subwarps remove 4-way SMEM bank conflicts
// - Deferred exp_g multiplies break inner FMA/SHFL serial dependencies across rows
// - Single __syncthreads() before recurrence, parallel epilogue across warps 0..T-1
template<typename StateT, typename ValT, int QUANT_MODE>
__global__ void __launch_bounds__(kGdnCtaThreads, 2)
    gdnFusedRecurrentNormQuantPrefetchKernel(const __grid_constant__ GdnFusedRecurrentParams<StateT, ValT> p) {
    const int32_t T = p.T, hv = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp_id = tid >> 5, lane = tid & 31;
    if (hv >= p.HV || b >= p.B) return;

    __shared__ float   s_k[kGdnMaxPrefetchT][kGdnDim], s_q[kGdnMaxPrefetchT][kGdnDim];
    __shared__ float   s_v[kGdnMaxPrefetchT][kGdnDim], s_o[kGdnMaxPrefetchT][kGdnDim];
    __shared__ float   s_w[kGdnDim], s_exp_g[kGdnMaxPrefetchT], s_beta[kGdnMaxPrefetchT], s_kq[kGdnMaxPrefetchT];
    __shared__ StateT* s_write_ptrs[kGdnMaxPrefetchT];

    pdl_grid_dependency_sync();

    const int32_t  i_h = hv / (p.HV / p.H), k_start = lane * kGdnColsPerLane;
    const int64_t  ssm_hv_off = static_cast<int64_t>(hv) * kGdnDim * kGdnDim;
    const int64_t  seq_len = static_cast<int64_t>(p.sequence_lengths[b]);
    bool           valid_row = (seq_len > 0);
    const bool     has_init = (seq_len >= 2);
    const int64_t  base_write_off = valid_row ? ((seq_len - 1) / p.seq_size_per_block) : 0;
    const int32_t* bm_row = p.block_map + static_cast<int64_t>(b) * p.block_map_stride;
    const StateT*  h0_hv = nullptr;
    if (valid_row) {
        const int64_t read_block_id = static_cast<int64_t>(bm_row[has_init ? ((seq_len - 2) / p.seq_size_per_block) : base_write_off]);
        valid_row = (read_block_id > 0);
        if (valid_row && has_init) h0_hv = p.ssm_states + read_block_id * p.ssm_stride_block + ssm_hv_off;
    }
    if (!valid_row) {
        if (warp_id == 0) {
            zeroOutputsWarp<ValT, QUANT_MODE>(p.output_q, p.output_s, p.output_y, p.stride_q_row, p.stride_y_row,
                                              p.aligned_M, b, T, hv, p.HV, p.quant_eps, lane);
            pdl_trigger_launch_completion();
        }
        return;
    }

    constexpr int32_t kSubRows = 4, kSubCols = 8;
    const int32_t     subwarp = tid >> 4, slane = tid & 15, v_sub = subwarp * kSubRows;
    const int32_t     v_base = warp_id * kGdnRowsPerWarp, c_a = slane * 4, c_b = 64 + slane * 4;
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
        const ValT* src_ptr = (sub == 0)
            ? (p.k + static_cast<int64_t>(b) * p.stride_kb + static_cast<int64_t>(step) * p.stride_kt + static_cast<int64_t>(i_h) * p.stride_kh + col)
            : (p.q + static_cast<int64_t>(b) * p.stride_qb + static_cast<int64_t>(step) * p.stride_qt + static_cast<int64_t>(i_h) * p.stride_qh + col);
        float vec[8];
        loadVec8Float(src_ptr, vec);
        float mult = (sub == 0) ? 1.0f : p.q_scale;
        if (p.use_qk_l2norm) {
            float sq = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sq = fmaf(vec[j], vec[j], sq);
            mult *= rsqrtf(subwarpReduceSum16(sq) + kGdnL2NormEps);
        }
        float kq_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            vec[j] *= mult;
            kq_part = fmaf(vec[j], __shfl_xor_sync(0xFFFFFFFFu, vec[j], 16), kq_part);
        }
        kq_part = subwarpReduceSum16(kq_part);
        if (sub == 0 && slane == 0) s_kq[step] = kq_part;
        float(*dst_arr)[kGdnDim] = (sub == 0) ? s_k : s_q;
        reinterpret_cast<float4*>(&dst_arr[step][col])[0] = make_float4(vec[0], vec[1], vec[2], vec[3]);
        reinterpret_cast<float4*>(&dst_arr[step][col])[1] = make_float4(vec[4], vec[5], vec[6], vec[7]);
    } else if (warp_id == 13 && lane < T) {
        const int64_t wb_id = static_cast<int64_t>(bm_row[base_write_off + lane]);
        s_write_ptrs[lane] = (wb_id > 0) ? (p.ssm_states + wb_id * p.ssm_stride_block + ssm_hv_off) : nullptr;
    } else if (warp_id == 14) {
        float w_vals[4];
        loadVec4WeightKind(p.norm_weight_ptr, (p.shared_weight ? 0 : static_cast<int64_t>(hv) * kGdnDim) + k_start, p.weight_kind, w_vals);
        reinterpret_cast<float4*>(s_w)[lane] = make_float4(w_vals[0], w_vals[1], w_vals[2], w_vals[3]);
    } else if (warp_id == 15 && lane < T) {
        const float a_val = readScalarKind(p.a_ptr, static_cast<int64_t>(b) * p.stride_ab + static_cast<int64_t>(lane) * p.stride_at + hv, p.a_kind);
        const float b_val = readScalarKind(p.b_ptr, static_cast<int64_t>(b) * p.stride_bb + static_cast<int64_t>(lane) * p.stride_bt + hv, p.b_kind);
        const float x = a_val + readScalarKind(p.dt_bias_ptr, hv, p.dt_bias_kind);
        const float softp = (x <= kGdnGatingThr) ? log1pf(expf(x)) : x;
        s_exp_g[lane] = expf(-expf(readScalarKind(p.a_log_ptr, hv, p.alog_kind)) * softp);
        s_beta[lane] = roundBetaByKind(1.0f / (1.0f + expf(-b_val)), p.b_kind);
    }

    for (int32_t idx = tid; idx < T * kGdnDim; idx += kGdnCtaThreads) {
        const int32_t step = idx / kGdnDim, r = idx & (kGdnDim - 1);
        s_v[step][r] = toFloat(p.v[static_cast<int64_t>(b) * p.stride_vb + static_cast<int64_t>(step) * p.stride_vt + static_cast<int64_t>(hv) * p.stride_vh + r]);
    }
    __syncthreads();

    for (int32_t t = 0; t < T; ++t) {
        const float exp_g = s_exp_g[t], beta = s_beta[t], kq = s_kq[t];
        if constexpr (sizeof(StateT) == 2) {
            const float4 k_a = *reinterpret_cast<const float4*>(&s_k[t][c_a]), k_b = *reinterpret_cast<const float4*>(&s_k[t][c_b]);
            const float4 q_a = *reinterpret_cast<const float4*>(&s_q[t][c_a]), q_b = *reinterpret_cast<const float4*>(&s_q[t][c_b]);
            float hk[kSubRows], hq[kSubRows];
#pragma unroll
            for (int r = 0; r < kSubRows; ++r) {
                hk[r] = fmaf(h16[r][0], k_a.x, fmaf(h16[r][1], k_a.y, fmaf(h16[r][2], k_a.z, fmaf(h16[r][3], k_a.w, fmaf(h16[r][4], k_b.x, fmaf(h16[r][5], k_b.y, fmaf(h16[r][6], k_b.z, h16[r][7] * k_b.w)))))));
                hq[r] = fmaf(h16[r][0], q_a.x, fmaf(h16[r][1], q_a.y, fmaf(h16[r][2], q_a.z, fmaf(h16[r][3], q_a.w, fmaf(h16[r][4], q_b.x, fmaf(h16[r][5], q_b.y, fmaf(h16[r][6], q_b.z, h16[r][7] * q_b.w)))))));
            }
#pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1)
#pragma unroll
                for (int r = 0; r < kSubRows; ++r) { hk[r] += __shfl_xor_sync(0xFFFFFFFFu, hk[r], mask, 16); hq[r] += __shfl_xor_sync(0xFFFFFFFFu, hq[r], mask, 16); }
#pragma unroll
            for (int r = 0; r < kSubRows; ++r) {
                const float dv = (s_v[t][v_sub + r] - exp_g * hk[r]) * beta;
                if (slane == 0) s_o[t][v_sub + r] = fmaf(exp_g, hq[r], dv * kq);
                h16[r][0] = fmaf(dv, k_a.x, h16[r][0] * exp_g); h16[r][1] = fmaf(dv, k_a.y, h16[r][1] * exp_g);
                h16[r][2] = fmaf(dv, k_a.z, h16[r][2] * exp_g); h16[r][3] = fmaf(dv, k_a.w, h16[r][3] * exp_g);
                h16[r][4] = fmaf(dv, k_b.x, h16[r][4] * exp_g); h16[r][5] = fmaf(dv, k_b.y, h16[r][5] * exp_g);
                h16[r][6] = fmaf(dv, k_b.z, h16[r][6] * exp_g); h16[r][7] = fmaf(dv, k_b.w, h16[r][7] * exp_g);
            }
            if (StateT* ht_hv = s_write_ptrs[t]) {
                StateT* ht_sub = ht_hv + static_cast<int64_t>(v_sub) * kGdnDim;
#pragma unroll
                for (int r = 0; r < kSubRows; ++r)
                    storeSwizzled8FromFloat<StateT>(ht_sub + static_cast<int64_t>(r) * kGdnDim + c_a, ht_sub + static_cast<int64_t>(r) * kGdnDim + c_b, h16[r]);
            }
        } else {
            const float4 k4 = reinterpret_cast<const float4*>(s_k[t])[lane], q4 = reinterpret_cast<const float4*>(s_q[t])[lane];
            float phk[kGdnRowsPerWarp], poq[kGdnRowsPerWarp];
#pragma unroll
            for (int r = 0; r < kGdnRowsPerWarp; ++r) {
                phk[r] = warpReduceSum(fmaf(h32[r][0], k4.x, fmaf(h32[r][1], k4.y, fmaf(h32[r][2], k4.z, h32[r][3] * k4.w))));
                poq[r] = warpReduceSum(fmaf(h32[r][0], q4.x, fmaf(h32[r][1], q4.y, fmaf(h32[r][2], q4.z, h32[r][3] * q4.w))));
            }
#pragma unroll
            for (int r = 0; r < kGdnRowsPerWarp; ++r) {
                const float dv = (s_v[t][v_base + r] - exp_g * phk[r]) * beta;
                if (lane == 0) s_o[t][v_base + r] = fmaf(exp_g, poq[r], dv * kq);
                h32[r][0] = fmaf(dv, k4.x, h32[r][0] * exp_g); h32[r][1] = fmaf(dv, k4.y, h32[r][1] * exp_g);
                h32[r][2] = fmaf(dv, k4.z, h32[r][2] * exp_g); h32[r][3] = fmaf(dv, k4.w, h32[r][3] * exp_g);
            }
            if (StateT* ht_hv = s_write_ptrs[t]) {
                StateT* ht_warp = ht_hv + static_cast<int64_t>(v_base) * kGdnDim + k_start;
#pragma unroll
                for (int r = 0; r < kGdnRowsPerWarp; ++r) storeVec4FromFloat<StateT, true>(ht_warp + static_cast<int64_t>(r) * kGdnDim, h32[r]);
            }
        }
    }
    __syncthreads();

    if (warp_id < T) {
        const int64_t row_t = static_cast<int64_t>(b) * T + warp_id;
        float zv[4];
        loadVec4Float(p.z + row_t * p.stride_zb + static_cast<int64_t>(hv) * kGdnDim + k_start, zv);
        normGatedEpilogueWarpVec4<ValT, QUANT_MODE>(s_o[warp_id], make_float4(zv[0], zv[1], zv[2], zv[3]), s_w,
                                                   p.output_q, p.output_s, p.output_y, p.stride_q_row, p.stride_y_row,
                                                   p.aligned_M, row_t, hv, p.HV, p.norm_eps, p.quant_eps, lane, p.is_sigmoid);
    }
    pdl_trigger_launch_completion();
}

}  // namespace

template<typename StateT, typename ValT, int QUANT_MODE>
void launch_gdn_prefetch(const GdnFusedRecurrentParams<StateT, ValT>& params,
                         dim3 grid, int32_t T32, cudaStream_t stream) {
    (void)T32;
    LAUNCH_KERNEL_WITH_PDL((gdnFusedRecurrentNormQuantPrefetchKernel<StateT, ValT, QUANT_MODE>),
                           grid, kGdnCtaThreads, 0, stream, params);
}

}  // namespace gdn_fused_recurrent_detail
}  // namespace rtp_llm
