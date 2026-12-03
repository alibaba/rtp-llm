#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_fused_recurrent_norm_quant.h"

#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_fused_recurrent_norm_quant_internal.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <tuple>
#include <type_traits>
#include <utility>

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")

namespace rtp_llm {

using gdn_fused_recurrent_detail::GdnFusedRecurrentParams;
using gdn_fused_recurrent_detail::launch_gdn_prefetch;
using gdn_fused_recurrent_detail::launch_gdn_split_v;

namespace {

template<typename StateT, typename ValT, int QUANT_MODE>
__global__ void __launch_bounds__(kGdnCtaThreads, 2)
    gdnFusedRecurrentNormQuantSingleKernel(const __grid_constant__ GdnFusedRecurrentParams<StateT, ValT> p) {
    const int32_t hv = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp_id = tid >> 5, lane = tid & 31;
    if (hv >= p.HV || b >= p.B) return;

    const int32_t i_h = hv / (p.HV / p.H), k_start = lane * kGdnColsPerLane;
    __shared__ float s_k[kGdnDim], s_q[kGdnDim], s_v[kGdnDim], s_o[kGdnDim], s_z[kGdnDim], s_w[kGdnDim];
    __shared__ const StateT* s_h0_hv;
    __shared__ StateT* s_ht_hv;
    __shared__ float s_exp_g, s_beta;
    __shared__ bool s_has_init, s_valid_row;

    pdl_grid_dependency_sync();

    if (warp_id == 0) {
        float kv[4];
        loadVec4Float(p.k + static_cast<int64_t>(b) * p.stride_kb + static_cast<int64_t>(i_h) * p.stride_kh + k_start, kv);
        if (p.use_qk_l2norm) {
            const float inv = rsqrtf(warpReduceSum(fmaf(kv[0], kv[0], fmaf(kv[1], kv[1], fmaf(kv[2], kv[2], kv[3] * kv[3])))) + kGdnL2NormEps);
            for (int i = 0; i < 4; ++i) kv[i] *= inv;
        }
        reinterpret_cast<float4*>(s_k)[lane] = make_float4(kv[0], kv[1], kv[2], kv[3]);
    } else if (warp_id == 1) {
        float qv[4];
        loadVec4Float(p.q + static_cast<int64_t>(b) * p.stride_qb + static_cast<int64_t>(i_h) * p.stride_qh + k_start, qv);
        float mult = p.q_scale;
        if (p.use_qk_l2norm) {
            mult *= rsqrtf(warpReduceSum(fmaf(qv[0], qv[0], fmaf(qv[1], qv[1], fmaf(qv[2], qv[2], qv[3] * qv[3])))) + kGdnL2NormEps);
        }
        reinterpret_cast<float4*>(s_q)[lane] = make_float4(qv[0] * mult, qv[1] * mult, qv[2] * mult, qv[3] * mult);
    } else if (warp_id == 2) {
        float vv[4];
        loadVec4Float(p.v + static_cast<int64_t>(b) * p.stride_vb + static_cast<int64_t>(hv) * p.stride_vh + k_start, vv);
        reinterpret_cast<float4*>(s_v)[lane] = make_float4(vv[0], vv[1], vv[2], vv[3]);
    } else if (warp_id == 3 && lane == 0) {
        const float a_val = readScalarKind(p.a_ptr, static_cast<int64_t>(b) * p.stride_ab + hv, p.a_kind);
        const float b_val = readScalarKind(p.b_ptr, static_cast<int64_t>(b) * p.stride_bb + hv, p.b_kind);
        const float x     = a_val + readScalarKind(p.dt_bias_ptr, hv, p.dt_bias_kind);
        const float softp = (x <= kGdnGatingThr) ? log1pf(expf(x)) : x;
        s_exp_g           = expf(-expf(readScalarKind(p.a_log_ptr, hv, p.alog_kind)) * softp);
        s_beta            = roundBetaByKind(1.0f / (1.0f + expf(-b_val)), p.b_kind);
    } else if (warp_id == 4) {
        float zv[4];
        loadVec4Float(p.z + static_cast<int64_t>(b) * p.stride_zb + static_cast<int64_t>(hv) * kGdnDim + k_start, zv);
        reinterpret_cast<float4*>(s_z)[lane] = make_float4(zv[0], zv[1], zv[2], zv[3]);
    } else if (warp_id == 5) {
        float w_vals[4];
        loadVec4WeightKind(p.norm_weight_ptr, (p.shared_weight ? 0 : static_cast<int64_t>(hv) * kGdnDim) + k_start, p.weight_kind, w_vals);
        reinterpret_cast<float4*>(s_w)[lane] = make_float4(w_vals[0], w_vals[1], w_vals[2], w_vals[3]);
    } else if (warp_id == 6 && lane == 0) {
        const int64_t  seq_len = static_cast<int64_t>(p.sequence_lengths[b]);
        bool           valid_row = (seq_len > 0);
        const bool     has_init = (seq_len >= 2);
        const int64_t  base_write_off = valid_row ? ((seq_len - 1) / p.seq_size_per_block) : 0;
        const int32_t* bm_row = p.block_map + static_cast<int64_t>(b) * p.block_map_stride;
        int64_t        read_block_id = 0, write_block_id = 0;
        if (valid_row) {
            const int64_t load_off = has_init ? ((seq_len - 2) / p.seq_size_per_block) : base_write_off;
            read_block_id = static_cast<int64_t>(bm_row[load_off]);
            valid_row = (read_block_id > 0);
            if (valid_row) write_block_id = (has_init && load_off != base_write_off) ? static_cast<int64_t>(bm_row[base_write_off]) : read_block_id;
        }
        const int64_t ssm_hv_off = static_cast<int64_t>(hv) * kGdnDim * kGdnDim;
        s_valid_row = valid_row; s_has_init = has_init;
        s_h0_hv = (valid_row && has_init) ? (p.ssm_states + read_block_id * p.ssm_stride_block + ssm_hv_off) : nullptr;
        s_ht_hv = (valid_row && write_block_id > 0) ? (p.ssm_states + write_block_id * p.ssm_stride_block + ssm_hv_off) : nullptr;
    }
    __syncthreads();

    if (!s_valid_row) {
        if (warp_id == 0) {
            zeroOutputsWarp<ValT, QUANT_MODE>(p.output_q, p.output_s, p.output_y, p.stride_q_row, p.stride_y_row,
                                              p.aligned_M, b, 1, hv, p.HV, p.quant_eps, lane);
            pdl_trigger_launch_completion();
        }
        return;
    }

    const int32_t v_base = warp_id * kGdnRowsPerWarp;
    float h[kGdnRowsPerWarp][kGdnColsPerLane]{};
    if (s_has_init) {
        const StateT* h0_warp = s_h0_hv + static_cast<int64_t>(v_base) * kGdnDim + k_start;
#pragma unroll
        for (int r = 0; r < kGdnRowsPerWarp; ++r) loadVec4Float<StateT, true>(h0_warp + static_cast<int64_t>(r) * kGdnDim, h[r]);
    }

    const float exp_g = s_exp_g, beta = s_beta;
    const float4 k4 = reinterpret_cast<const float4*>(s_k)[lane], q4 = reinterpret_cast<const float4*>(s_q)[lane];
    float partial_hk[kGdnRowsPerWarp], partial_oq[kGdnRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kGdnRowsPerWarp; ++r) {
        for (int c = 0; c < kGdnColsPerLane; ++c) h[r][c] *= exp_g;
        partial_hk[r] = warpReduceSum(fmaf(h[r][0], k4.x, fmaf(h[r][1], k4.y, fmaf(h[r][2], k4.z, h[r][3] * k4.w))));
    }
#pragma unroll
    for (int r = 0; r < kGdnRowsPerWarp; ++r) {
        const float dv = (s_v[v_base + r] - partial_hk[r]) * beta;
        h[r][0] = fmaf(dv, k4.x, h[r][0]); h[r][1] = fmaf(dv, k4.y, h[r][1]);
        h[r][2] = fmaf(dv, k4.z, h[r][2]); h[r][3] = fmaf(dv, k4.w, h[r][3]);
        partial_oq[r] = warpReduceSum(fmaf(h[r][0], q4.x, fmaf(h[r][1], q4.y, fmaf(h[r][2], q4.z, h[r][3] * q4.w))));
        if (lane == 0) s_o[v_base + r] = partial_oq[r];
    }
    __syncthreads();

    if (warp_id == 0) {
        normGatedEpilogueWarpVec4<ValT, QUANT_MODE>(s_o, reinterpret_cast<const float4*>(s_z)[lane], s_w,
                                                   p.output_q, p.output_s, p.output_y, p.stride_q_row, p.stride_y_row,
                                                   p.aligned_M, b, hv, p.HV, p.norm_eps, p.quant_eps, lane, p.is_sigmoid);
    }
    if (StateT* ht_hv = s_ht_hv) {
        StateT* ht_warp = ht_hv + static_cast<int64_t>(v_base) * kGdnDim + k_start;
#pragma unroll
        for (int r = 0; r < kGdnRowsPerWarp; ++r) storeVec4FromFloat<StateT, true>(ht_warp + static_cast<int64_t>(r) * kGdnDim, h[r]);
    }
    pdl_trigger_launch_completion();
}

}  // namespace

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>, std::optional<at::Tensor>>
gdn_fused_recurrent_norm_quant_cuda(const at::Tensor&                q,
                                    const at::Tensor&                k,
                                    const at::Tensor&                v,
                                    const at::Tensor&                z,
                                    const at::Tensor&                a,
                                    const at::Tensor&                b,
                                    const at::Tensor&                a_log,
                                    const at::Tensor&                dt_bias,
                                    at::Tensor&                      ssm_states,
                                    const at::Tensor&                block_map,
                                    const at::Tensor&                sequence_lengths,
                                    const at::Tensor&                norm_weight,
                                    int64_t                          seq_size_per_block,
                                    double                           scale,
                                    double                           norm_eps,
                                    bool                             is_sigmoid,
                                    bool                             output_ue8m0,
                                    bool                             use_qk_l2norm,
                                    bool                             output_fp32_scale,
                                    bool                             sm90_split_occupancy) {
    CHECK_CUDA(q); CHECK_CUDA(k); CHECK_CUDA(v); CHECK_CUDA(z); CHECK_CUDA(a); CHECK_CUDA(b);
    CHECK_CUDA(a_log); CHECK_CUDA(dt_bias); CHECK_CUDA(ssm_states); CHECK_CUDA(block_map);
    CHECK_CUDA(sequence_lengths); CHECK_CUDA(norm_weight);
    const auto dev = q.device();
    TORCH_CHECK(k.device() == dev && v.device() == dev && z.device() == dev && a.device() == dev
                    && b.device() == dev && a_log.device() == dev && dt_bias.device() == dev
                    && ssm_states.device() == dev && block_map.device() == dev
                    && sequence_lengths.device() == dev && norm_weight.device() == dev,
                "gdn_fused_recurrent_norm_quant: device mismatch");
    TORCH_CHECK(!(output_ue8m0 && output_fp32_scale), "gdn_fused_recurrent_norm_quant: mutually exclusive scale modes");
    const int quant_mode = output_ue8m0 ? 1 : (output_fp32_scale ? 2 : 0);
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4
                    && q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type()
                    && (q.scalar_type() == at::ScalarType::BFloat16 || q.scalar_type() == at::ScalarType::Half)
                    && (quant_mode == 0 || q.scalar_type() == at::ScalarType::BFloat16),
                "gdn_fused_recurrent_norm_quant: invalid q/k/v");
    const int64_t B64 = q.size(0), T64 = q.size(1), H64 = q.size(2), K64 = q.size(3);
    const int64_t HV64 = v.size(2), V64 = v.size(3), M64 = B64 * T64, out_K = HV64 * V64;
    TORCH_CHECK(k.sizes() == q.sizes() && v.size(0) == B64 && v.size(1) == T64 && K64 == kGdnDim && V64 == kGdnDim
                    && (B64 == 0 || T64 <= kGdnMaxPrefetchT) && H64 > 0 && HV64 >= H64 && (HV64 % H64 == 0)
                    && HV64 <= 65535 && B64 <= 65535 && q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1,
                "gdn_fused_recurrent_norm_quant: invalid q/k/v shape or strides");
    TORCH_CHECK(z.dim() == 2 && z.size(0) == M64 && z.size(1) == out_K && z.stride(1) == 1
                    && z.scalar_type() == q.scalar_type(),
                "gdn_fused_recurrent_norm_quant: invalid z");

    auto parse_gate_strides = [&](const at::Tensor& t, const char* name) -> std::pair<int64_t, int64_t> {
        TORCH_CHECK((t.dim() == 2 && t.size(0) == M64) || (t.dim() == 3 && t.size(0) == B64 && t.size(1) == T64),
                    "gdn_fused_recurrent_norm_quant: invalid ", name);
        TORCH_CHECK(t.size(-1) == HV64 && t.stride(-1) == 1, "gdn_fused_recurrent_norm_quant: invalid stride for ", name);
        return (t.dim() == 2) ? std::pair<int64_t, int64_t>{T64 * t.stride(0), t.stride(0)}
                              : std::pair<int64_t, int64_t>{t.stride(0), t.stride(1)};
    };
    auto [stride_ab, stride_at] = parse_gate_strides(a, "a");
    auto [stride_bb, stride_bt] = parse_gate_strides(b, "b");
    TORCH_CHECK(a_log.dim() == 1 && a_log.size(0) == HV64 && a_log.stride(0) == 1
                    && dt_bias.dim() == 1 && dt_bias.size(0) == HV64 && dt_bias.stride(0) == 1
                    && ssm_states.dim() == 4 && ssm_states.size(1) == HV64 && ssm_states.size(2) == V64
                    && ssm_states.size(3) == K64 && ssm_states.stride(3) == 1 && ssm_states.stride(2) == K64
                    && ssm_states.stride(1) == V64 * K64 && block_map.dim() == 2
                    && block_map.scalar_type() == at::ScalarType::Int && block_map.size(0) >= B64
                    && block_map.size(1) >= 1 && block_map.stride(1) == 1
                    && sequence_lengths.dim() == 1 && sequence_lengths.scalar_type() == at::ScalarType::Int
                    && sequence_lengths.size(0) >= B64 && sequence_lengths.stride(0) == 1
                    && norm_weight.dim() == 1 && norm_weight.stride(0) == 1
                    && (norm_weight.size(0) == V64 || norm_weight.size(0) == out_K) && seq_size_per_block > 0,
                "gdn_fused_recurrent_norm_quant: invalid state/metadata tensors");

    const ScalarKind a_kind = getScalarKind(a.scalar_type(), "gdn_fused_recurrent_norm_quant", "a");
    const ScalarKind b_kind = getScalarKind(b.scalar_type(), "gdn_fused_recurrent_norm_quant", "b");
    const ScalarKind alog_kind = getScalarKind(a_log.scalar_type(), "gdn_fused_recurrent_norm_quant", "a_log");
    const ScalarKind dt_bias_kind = getScalarKind(dt_bias.scalar_type(), "gdn_fused_recurrent_norm_quant", "dt_bias");
    const ScalarKind weight_kind = getScalarKind(norm_weight.scalar_type(), "gdn_fused_recurrent_norm_quant", "norm_weight");

    const c10::cuda::CUDAGuard device_guard(dev);
    const int32_t scale_cols = static_cast<int32_t>((HV64 + 3) / 4);
    const int64_t aligned_M  = (M64 + 3) / 4 * 4;
    std::optional<at::Tensor> y_fp8_opt, scales_opt, y_out_opt;
    c10::Float8_e4m3fn* out_q_ptr = nullptr;
    uint32_t* out_s_ptr = nullptr;
    void* out_y_raw = nullptr;
    int64_t stride_q_r = 0, stride_y_r = 0;
    if (quant_mode != 0) {
        at::Tensor y_fp8 = at::empty({M64, out_K}, q.options().dtype(at::ScalarType::Float8_e4m3fn));
        const int64_t scale_dim = (quant_mode == 1) ? static_cast<int64_t>(scale_cols) : HV64;
        at::Tensor scales_s = at::empty({scale_dim, aligned_M},
                                        q.options().dtype((quant_mode == 1) ? at::ScalarType::Int : at::ScalarType::Float));
        at::Tensor scales = scales_s.as_strided({M64, scale_dim}, {1, M64 > 0 ? aligned_M : 1});
        out_q_ptr = static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr());
        out_s_ptr = static_cast<uint32_t*>(scales_s.data_ptr());
        stride_q_r = y_fp8.stride(0);
        y_fp8_opt = std::move(y_fp8); scales_opt = std::move(scales);
    } else {
        at::Tensor y_out = at::empty({M64, out_K}, q.options());
        out_y_raw = y_out.data_ptr(); stride_y_r = y_out.stride(0);
        y_out_opt = std::move(y_out);
    }

    if (B64 > 0 && T64 > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const float q_scale = (scale > 0.0) ? static_cast<float>(scale) : (1.0f / std::sqrt(static_cast<float>(kGdnDim)));
        const dim3 grid(static_cast<unsigned int>(HV64), static_cast<unsigned int>(B64));
        const int32_t T32 = static_cast<int32_t>(T64);
        auto launch_typed = [&](auto state_tag, auto val_tag, auto quant_tag) {
            using StateT = decltype(state_tag);
            using ValT   = decltype(val_tag);
            constexpr int QMODE = decltype(quant_tag)::value;
            GdnFusedRecurrentParams<StateT, ValT> params{
                reinterpret_cast<const ValT*>(q.data_ptr()), reinterpret_cast<const ValT*>(k.data_ptr()),
                reinterpret_cast<const ValT*>(v.data_ptr()), reinterpret_cast<const ValT*>(z.data_ptr()),
                a.data_ptr(), b.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(),
                reinterpret_cast<StateT*>(ssm_states.data_ptr()), block_map.data_ptr<int32_t>(),
                sequence_lengths.data_ptr<int32_t>(), norm_weight.data_ptr(), out_q_ptr, out_s_ptr,
                reinterpret_cast<ValT*>(out_y_raw), static_cast<int32_t>(B64), T32,
                static_cast<int32_t>(H64), static_cast<int32_t>(HV64), seq_size_per_block, q_scale,
                static_cast<float>(norm_eps), kGdnQuantEps, is_sigmoid, use_qk_l2norm,
                (norm_weight.size(0) == V64), a_kind, b_kind, alog_kind, dt_bias_kind, weight_kind,
                q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2), z.stride(0), stride_ab, stride_at, stride_bb, stride_bt,
                ssm_states.stride(0), block_map.stride(0), stride_q_r, stride_y_r, aligned_M};
            if (sm90_split_occupancy && T32 > 1 && B64 * HV64 < 40 && T32 <= kGdnMaxPrefetchT) {
                at::Tensor o_tmp = at::empty({M64, out_K}, q.options().dtype(at::ScalarType::Float));
                launch_gdn_split_v<StateT, ValT, QMODE>(params, o_tmp.data_ptr<float>(), o_tmp.stride(0), stream);
            } else if (T32 == 1) {
                LAUNCH_KERNEL_WITH_PDL((gdnFusedRecurrentNormQuantSingleKernel<StateT, ValT, QMODE>),
                                       grid, kGdnCtaThreads, 0, stream, params);
            } else {
                launch_gdn_prefetch<StateT, ValT, QMODE>(params, grid, T32, stream);
            }
        };
        auto dispatch_state = [&](auto val_tag, auto quant_tag) {
            const at::ScalarType st = ssm_states.scalar_type();
            if (st == at::ScalarType::BFloat16)      launch_typed(__nv_bfloat16{}, val_tag, quant_tag);
            else if (st == at::ScalarType::Half)     launch_typed(__half{}, val_tag, quant_tag);
            else if (st == at::ScalarType::Float)    launch_typed(float{}, val_tag, quant_tag);
            else TORCH_CHECK(false, "gdn_fused_recurrent_norm_quant: unsupported ssm_states dtype");
        };
        if (q.scalar_type() == at::ScalarType::BFloat16) {
            if (quant_mode == 1)      dispatch_state(__nv_bfloat16{}, std::integral_constant<int, 1>{});
            else if (quant_mode == 2) dispatch_state(__nv_bfloat16{}, std::integral_constant<int, 2>{});
            else                      dispatch_state(__nv_bfloat16{}, std::integral_constant<int, 0>{});
        } else {
            dispatch_state(__half{}, std::integral_constant<int, 0>{});
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {std::move(y_fp8_opt), std::move(scales_opt), std::move(y_out_opt)};
}

}  // namespace rtp_llm
