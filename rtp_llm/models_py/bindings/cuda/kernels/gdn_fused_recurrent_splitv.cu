#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_fused_recurrent_norm_quant_internal.cuh"

namespace rtp_llm {
namespace gdn_fused_recurrent_detail {
namespace {

// H20 SM90 low-concurrency occupancy kernel (Stage 1 of 2):
// Splits the V=128 rows across SPLIT_V (2 or 4) CTAs per (hv, b) so small-batch speculative verify
// workloads (e.g. B=1..3, HV=12) fill more SMs instead of remaining under-occupied.
template<typename StateT, typename ValT, int32_t SPLIT_V, int32_t CONST_T = 0>
__global__ void __launch_bounds__(256, SPLIT_V)
    gdnSplitVRecurrentKernel(const __grid_constant__ GdnFusedRecurrentParams<StateT, ValT> p,
                             float* __restrict__ o_tmp,
                             int64_t stride_o_row) {
    static_assert(SPLIT_V == 2 || SPLIT_V == 4, "SPLIT_V must be 2 or 4");
    constexpr int32_t kSplitWarps       = 8;
    constexpr int32_t kVPerCta          = kGdnDim / SPLIT_V;
    constexpr int32_t kSplitRowsPerWarp = kVPerCta / kSplitWarps;
    constexpr int32_t kSmemT            = (CONST_T > 0) ? CONST_T : kGdnMaxPrefetchT;
    const int32_t     actual_T          = (CONST_T > 0) ? CONST_T : p.T;

    const ValT* __restrict__ q                   = p.q;
    const ValT* __restrict__ k                   = p.k;
    const ValT* __restrict__ v                   = p.v;
    const void* __restrict__ a_ptr               = p.a_ptr;
    const void* __restrict__ b_ptr               = p.b_ptr;
    const void* __restrict__ a_log_ptr           = p.a_log_ptr;
    const void* __restrict__ dt_bias_ptr         = p.dt_bias_ptr;
    StateT* __restrict__ ssm_states              = p.ssm_states;
    const int32_t* __restrict__ block_map        = p.block_map;
    const int32_t* __restrict__ sequence_lengths = p.sequence_lengths;
    const int32_t    B                           = p.B;
    const int32_t    H                           = p.H;
    const int32_t    HV                          = p.HV;
    const int64_t    seq_size_per_block          = p.seq_size_per_block;
    const float      q_scale                     = p.q_scale;
    const bool       use_qk_l2norm               = p.use_qk_l2norm;
    const ScalarKind a_kind                      = p.a_kind;
    const ScalarKind b_kind                      = p.b_kind;
    const ScalarKind alog_kind                   = p.alog_kind;
    const ScalarKind dt_bias_kind                = p.dt_bias_kind;

    const int32_t hv        = static_cast<int32_t>(blockIdx.x);
    const int32_t by        = static_cast<int32_t>(blockIdx.y);
    const int32_t b         = by / SPLIT_V;
    const int32_t split_idx = by - b * SPLIT_V;
    const int32_t tid       = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id   = tid >> 5;
    const int32_t lane      = tid & 31;
    if (hv >= HV || b >= B) {
        return;
    }

    const int32_t group_sz     = HV / H;
    const int32_t i_h          = hv / group_sz;
    const int32_t k_start      = lane * kGdnColsPerLane;
    const int32_t v_cta_base   = split_idx * kVPerCta;
    const int32_t v_local_base = warp_id * kSplitRowsPerWarp;
    const int32_t v_warp_base  = v_cta_base + v_local_base;
    const int64_t ssm_hv_off   = static_cast<int64_t>(hv) * kGdnDim * kGdnDim;

    __shared__ float         s_k[kSmemT][kGdnDim];
    __shared__ float         s_q[kSmemT][kGdnDim];
    __shared__ float         s_v[kSmemT][kVPerCta];
    __shared__ float         s_exp_g[kSmemT];
    __shared__ float         s_beta[kSmemT];
    __shared__ const StateT* s_h0_hv;
    __shared__ StateT*       s_write_ptrs[kSmemT];
    __shared__ bool          s_has_init;
    __shared__ bool          s_valid_row;

    pdl_grid_dependency_sync();

    if (warp_id == 0 && lane == 0) {
        const int64_t  seq_len        = static_cast<int64_t>(sequence_lengths[b]);
        bool           valid_row      = (seq_len > 0);
        const bool     has_init       = (seq_len >= 2);
        const int64_t  base_write_off = valid_row ? ((seq_len - 1) / seq_size_per_block) : 0;
        const int32_t* bm_row         = block_map + static_cast<int64_t>(b) * p.block_map_stride;
        int64_t        read_block_id  = 0;
        if (valid_row) {
            const int64_t load_off = has_init ? ((seq_len - 2) / seq_size_per_block) : base_write_off;
            read_block_id          = static_cast<int64_t>(bm_row[load_off]);
            valid_row              = (read_block_id > 0);
        }
        s_valid_row = valid_row;
        s_has_init  = has_init;
        s_h0_hv     = (valid_row && has_init) ? (ssm_states + read_block_id * p.ssm_stride_block + ssm_hv_off) : nullptr;
        for (int32_t t = 0; t < actual_T; ++t) {
            StateT* wt = nullptr;
            if (valid_row) {
                const int64_t wb_id = static_cast<int64_t>(bm_row[base_write_off + t]);
                if (wb_id > 0) {
                    wt = ssm_states + wb_id * p.ssm_stride_block + ssm_hv_off;
                }
            }
            s_write_ptrs[t] = wt;
        }
    }

    for (int32_t step = warp_id; step < actual_T; step += kSplitWarps) {
        float         kv[4];
        loadVec4Float(k + static_cast<int64_t>(b) * p.stride_kb + static_cast<int64_t>(step) * p.stride_kt
                          + static_cast<int64_t>(i_h) * p.stride_kh + k_start,
                      kv);
        if (use_qk_l2norm) {
            float       sum_k2 = fmaf(kv[0], kv[0], fmaf(kv[1], kv[1], fmaf(kv[2], kv[2], kv[3] * kv[3])));
            const float k_inv  = rsqrtf(warpReduceSum(sum_k2) + kGdnL2NormEps);
            kv[0] *= k_inv;
            kv[1] *= k_inv;
            kv[2] *= k_inv;
            kv[3] *= k_inv;
        }
        reinterpret_cast<float4*>(s_k[step])[lane] = make_float4(kv[0], kv[1], kv[2], kv[3]);

        float qv[4];
        loadVec4Float(q + static_cast<int64_t>(b) * p.stride_qb + static_cast<int64_t>(step) * p.stride_qt
                          + static_cast<int64_t>(i_h) * p.stride_qh + k_start,
                      qv);
        float mult = q_scale;
        if (use_qk_l2norm) {
            const float sum_q2 = fmaf(qv[0], qv[0], fmaf(qv[1], qv[1], fmaf(qv[2], qv[2], qv[3] * qv[3])));
            mult *= rsqrtf(warpReduceSum(sum_q2) + kGdnL2NormEps);
        }
        reinterpret_cast<float4*>(s_q[step])[lane] =
            make_float4(qv[0] * mult, qv[1] * mult, qv[2] * mult, qv[3] * mult);

        if (lane < (kVPerCta / 4)) {
            float vv[4];
            loadVec4Float(v + static_cast<int64_t>(b) * p.stride_vb + static_cast<int64_t>(step) * p.stride_vt
                              + static_cast<int64_t>(hv) * p.stride_vh + v_cta_base + lane * 4,
                          vv);
            reinterpret_cast<float4*>(s_v[step])[lane] = make_float4(vv[0], vv[1], vv[2], vv[3]);
        }
    }
    if (warp_id == (kSplitWarps - 1) && lane < actual_T) {
        const float a_val = readScalarKind(
            a_ptr, static_cast<int64_t>(b) * p.stride_ab + static_cast<int64_t>(lane) * p.stride_at + hv, a_kind);
        const float b_val = readScalarKind(
            b_ptr, static_cast<int64_t>(b) * p.stride_bb + static_cast<int64_t>(lane) * p.stride_bt + hv, b_kind);
        const float dt_bias      = readScalarKind(dt_bias_ptr, hv, dt_bias_kind);
        const float neg_exp_alog = -expf(readScalarKind(a_log_ptr, hv, alog_kind));
        const float x            = a_val + dt_bias;
        const float softp        = (x <= kGdnGatingThr) ? log1pf(expf(x)) : x;
        s_exp_g[lane]            = expf(neg_exp_alog * softp);
        const float beta_r       = 1.0f / (1.0f + expf(-b_val));
        s_beta[lane]             = roundBetaByKind(beta_r, b_kind);
    }

    __syncthreads();

    if (!s_valid_row) {
        pdl_trigger_launch_completion();
        return;
    }

    float h[kSplitRowsPerWarp][kGdnColsPerLane];
    if (s_has_init) {
        const StateT* h0_warp = s_h0_hv + static_cast<int64_t>(v_warp_base) * kGdnDim + k_start;
#pragma unroll
        for (int r = 0; r < kSplitRowsPerWarp; ++r) {
            loadVec4Float<StateT, true>(h0_warp + static_cast<int64_t>(r) * kGdnDim, h[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < kSplitRowsPerWarp; ++r) {
#pragma unroll
            for (int c = 0; c < kGdnColsPerLane; ++c) {
                h[r][c] = 0.0f;
            }
        }
    }

    auto run_step = [&](int32_t t) {
        const float   exp_g = s_exp_g[t];
        const float   beta  = s_beta[t];
        const float4  k4    = reinterpret_cast<const float4*>(s_k[t])[lane];
        const float4  q4    = reinterpret_cast<const float4*>(s_q[t])[lane];
        const int64_t row_t = static_cast<int64_t>(b) * actual_T + t;

        float partial_work[kSplitRowsPerWarp];
#pragma unroll
        for (int r = 0; r < kSplitRowsPerWarp; ++r) {
            h[r][0] *= exp_g;
            h[r][1] *= exp_g;
            h[r][2] *= exp_g;
            h[r][3] *= exp_g;
            partial_work[r] = fmaf(h[r][0], k4.x, fmaf(h[r][1], k4.y, fmaf(h[r][2], k4.z, h[r][3] * k4.w)));
        }
#pragma unroll
        for (int r = 0; r < kSplitRowsPerWarp; ++r) {
            partial_work[r] = warpReduceSum(partial_work[r]);
        }

#pragma unroll
        for (int r = 0; r < kSplitRowsPerWarp; ++r) {
            const float v_row = s_v[t][v_local_base + r];
            const float dv    = (v_row - partial_work[r]) * beta;
            h[r][0]           = fmaf(dv, k4.x, h[r][0]);
            h[r][1]           = fmaf(dv, k4.y, h[r][1]);
            h[r][2]           = fmaf(dv, k4.z, h[r][2]);
            h[r][3]           = fmaf(dv, k4.w, h[r][3]);
            partial_work[r]   = fmaf(h[r][0], q4.x, fmaf(h[r][1], q4.y, fmaf(h[r][2], q4.z, h[r][3] * q4.w)));
        }
#pragma unroll
        for (int r = 0; r < kSplitRowsPerWarp; ++r) {
            partial_work[r] = warpReduceSum(partial_work[r]);
            if (lane == 0) {
                o_tmp[row_t * stride_o_row + static_cast<int64_t>(hv) * kGdnDim + v_warp_base + r] = partial_work[r];
            }
        }

        StateT* ht_hv = s_write_ptrs[t];
        if (ht_hv != nullptr) {
            StateT* ht_warp = ht_hv + static_cast<int64_t>(v_warp_base) * kGdnDim + k_start;
#pragma unroll
            for (int r = 0; r < kSplitRowsPerWarp; ++r) {
                storeVec4FromFloat<StateT, true>(ht_warp + static_cast<int64_t>(r) * kGdnDim, h[r]);
            }
        }
    };

    if constexpr (CONST_T > 0) {
#pragma unroll
        for (int32_t t = 0; t < CONST_T; ++t) {
            run_step(t);
        }
    } else {
        for (int32_t t = 0; t < actual_T; ++t) {
            run_step(t);
        }
    }

    pdl_trigger_launch_completion();
}

// H20 SM90 low-concurrency occupancy kernel (Stage 2 of 2):
// Zero-SMEM warp-level gated RMSNorm + optional FP8 quant (UE8M0 or col-major TMA FP32 scales).
template<typename ValT, int QUANT_MODE, int32_t WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32)
    gdnSplitVNormGatedQuantKernel(const float* __restrict__ o_tmp,
                                  const ValT* __restrict__ z,
                                  const int32_t* __restrict__ block_map,
                                  const int32_t* __restrict__ sequence_lengths,
                                  const void* __restrict__ norm_weight_ptr,
                                  c10::Float8_e4m3fn* __restrict__ output_q,
                                  uint32_t* __restrict__ output_s,
                                  ValT* __restrict__ output_y,
                                  int32_t    total_tasks,
                                  int32_t    T,
                                  int32_t    HV,
                                  int64_t    seq_size_per_block,
                                  float      norm_eps,
                                  float      quant_eps,
                                  bool       is_sigmoid,
                                  bool       shared_weight,
                                  ScalarKind weight_kind,
                                  int64_t    stride_o_row,
                                  int64_t    stride_zb,
                                  int64_t    block_map_stride,
                                  int64_t    stride_q_row,
                                  int64_t    stride_y_row,
                                  int64_t    aligned_M) {
    const int32_t warp_id = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane    = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t task    = static_cast<int32_t>(blockIdx.x) * WARPS_PER_CTA + warp_id;

    pdl_grid_dependency_sync();

    if (task < total_tasks) {
        const int64_t row_t = static_cast<int64_t>(task / HV);
        const int32_t hv    = task - static_cast<int32_t>(row_t) * HV;
        const int32_t b     = static_cast<int32_t>(row_t) / T;

        const int64_t seq_len   = static_cast<int64_t>(sequence_lengths[b]);
        bool          valid_row = (seq_len > 0);
        if (valid_row) {
            const int64_t load_off =
                (seq_len >= 2) ? ((seq_len - 2) / seq_size_per_block) : ((seq_len - 1) / seq_size_per_block);
            valid_row = (block_map[static_cast<int64_t>(b) * block_map_stride + load_off] > 0);
        }

        if (!valid_row) {
            zeroOutputsRowWarp<ValT, QUANT_MODE>(
                output_q, output_s, output_y, stride_q_row, stride_y_row, aligned_M, row_t, hv, HV, quant_eps, lane);
        } else {
            const int32_t k_start = lane * kGdnColsPerLane;
            const int64_t col_off = static_cast<int64_t>(hv) * kGdnDim + k_start;
            float         ov[4], zv[4], wv[4];
            loadVec4Float<float, true>(o_tmp + row_t * stride_o_row + col_off, ov);
            loadVec4Float(z + row_t * stride_zb + col_off, zv);
            const int64_t w_off = (shared_weight ? 0 : static_cast<int64_t>(hv) * kGdnDim) + k_start;
            loadVec4WeightKind(norm_weight_ptr, w_off, weight_kind, wv);

            const float4 o4 = make_float4(ov[0], ov[1], ov[2], ov[3]);
            const float4 z4 = make_float4(zv[0], zv[1], zv[2], zv[3]);
            const float4 w4 = make_float4(wv[0], wv[1], wv[2], wv[3]);
            normGatedEpilogueValsWarpVec4<ValT, QUANT_MODE>(o4,
                                                            z4,
                                                            w4,
                                                            output_q,
                                                            output_s,
                                                            output_y,
                                                            stride_q_row,
                                                            stride_y_row,
                                                            aligned_M,
                                                            row_t,
                                                            hv,
                                                            HV,
                                                            norm_eps,
                                                            quant_eps,
                                                            lane,
                                                            is_sigmoid);
        }
    }

    pdl_trigger_launch_completion();
}

}  // namespace

template<typename StateT, typename ValT, int QUANT_MODE>
void launch_gdn_split_v(const GdnFusedRecurrentParams<StateT, ValT>& params,
                        float*                                       o_tmp_ptr,
                        int64_t                                      stride_o_row,
                        cudaStream_t                                 stream) {
    auto launch_stage1 = [&](auto split_tag, auto ct_tag) {
        constexpr int32_t SPLIT_V = decltype(split_tag)::value;
        constexpr int32_t CT      = decltype(ct_tag)::value;
        const dim3        split_grid(static_cast<unsigned int>(params.HV),
                              static_cast<unsigned int>(params.B * SPLIT_V));
        LAUNCH_KERNEL_WITH_PDL((gdnSplitVRecurrentKernel<StateT, ValT, SPLIT_V, CT>),
                               split_grid,
                               256,
                               0,
                               stream,
                               params,
                               o_tmp_ptr,
                               stride_o_row);
    };
    auto dispatch_ct = [&](auto split_tag) {
        if (params.T == 4) {
            launch_stage1(split_tag, std::integral_constant<int32_t, 4>{});
        } else {
            launch_stage1(split_tag, std::integral_constant<int32_t, 0>{});
        }
    };
    if (params.B * params.HV <= 19) {
        dispatch_ct(std::integral_constant<int32_t, 4>{});
    } else {
        dispatch_ct(std::integral_constant<int32_t, 2>{});
    }

    const int32_t total_tasks   = params.B * params.T * params.HV;
    auto          launch_stage2 = [&](auto warps_tag) {
        constexpr int32_t  WARPS_PER_CTA = decltype(warps_tag)::value;
        const unsigned int blocks = static_cast<unsigned int>((total_tasks + WARPS_PER_CTA - 1) / WARPS_PER_CTA);
        LAUNCH_KERNEL_WITH_PDL((gdnSplitVNormGatedQuantKernel<ValT, QUANT_MODE, WARPS_PER_CTA>),
                               dim3(blocks),
                               WARPS_PER_CTA * 32,
                               0,
                               stream,
                               o_tmp_ptr,
                               params.z,
                               params.block_map,
                               params.sequence_lengths,
                               params.norm_weight_ptr,
                               params.output_q,
                               params.output_s,
                               params.output_y,
                               total_tasks,
                               params.T,
                               params.HV,
                               params.seq_size_per_block,
                               params.norm_eps,
                               params.quant_eps,
                               params.is_sigmoid,
                               params.shared_weight,
                               params.weight_kind,
                               stride_o_row,
                               params.stride_zb,
                               params.block_map_stride,
                               params.stride_q_row,
                               params.stride_y_row,
                               params.aligned_M);
    };
    if (total_tasks <= 78) {
        launch_stage2(std::integral_constant<int32_t, 1>{});
    } else {
        launch_stage2(std::integral_constant<int32_t, 4>{});
    }
}

#define INSTANTIATE_GDN_SPLIT_V(StateT, ValT, QMode)                              \
    template void launch_gdn_split_v<StateT, ValT, QMode>(                        \
        const GdnFusedRecurrentParams<StateT, ValT>&, float*, int64_t, cudaStream_t)

INSTANTIATE_GDN_SPLIT_V(__nv_bfloat16, __nv_bfloat16, 1);
INSTANTIATE_GDN_SPLIT_V(__nv_bfloat16, __nv_bfloat16, 2);
INSTANTIATE_GDN_SPLIT_V(__nv_bfloat16, __nv_bfloat16, 0);
INSTANTIATE_GDN_SPLIT_V(__nv_bfloat16, __half, 0);

INSTANTIATE_GDN_SPLIT_V(__half, __nv_bfloat16, 1);
INSTANTIATE_GDN_SPLIT_V(__half, __nv_bfloat16, 2);
INSTANTIATE_GDN_SPLIT_V(__half, __nv_bfloat16, 0);
INSTANTIATE_GDN_SPLIT_V(__half, __half, 0);

INSTANTIATE_GDN_SPLIT_V(float, __nv_bfloat16, 1);
INSTANTIATE_GDN_SPLIT_V(float, __nv_bfloat16, 2);
INSTANTIATE_GDN_SPLIT_V(float, __nv_bfloat16, 0);
INSTANTIATE_GDN_SPLIT_V(float, __half, 0);

#undef INSTANTIATE_GDN_SPLIT_V

}  // namespace gdn_fused_recurrent_detail
}  // namespace rtp_llm
