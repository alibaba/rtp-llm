#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace rtp_llm {

// Cooperative 16-warp (512-thread) GDN decode / target-verify kernel fusing:
//   - Optional Q/K L2 normalization and q scaling
//   - Fused GDN gating (A_log, a, b, dt_bias)
//   - Paged SSM state recurrence in fp16 / bf16 / fp32 (in-register across T steps)
//     supporting both immediate state commit and O6 deferred commit stash writes
//   - Intra-CTA cooperative gated RMSNorm (silu(z) or sigmoid(z))
//   - Optional UE8M0 group FP8 quantization (TMA-aligned column-major packed scales)
//     or BF16/ValT normalized gated output directly for BF16/FP4/SM90 consumers.
//
// Returns (y_fp8, scales, y_out):
//   - output_ue8m0 == true:       (y_fp8 [B*T, HV*V], scales [B*T, ceil(HV/4)] int32, nullopt)
//   - output_fp32_scale == true:  (y_fp8 [B*T, HV*V], scales [B*T, HV] float32 col-major TMA-aligned, nullopt)
//   - both false:                 (nullopt, nullopt, y_out [B*T, HV*V])
// Optional sm90_split_occupancy=true enables H20 SM90 occupancy optimizations
// (2-stage Split-V recurrence for small B*HV and specialized CONST_T unrolling).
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
                                    bool                             defer_state_commit,
                                    const std::optional<at::Tensor>& stash_k,
                                    const std::optional<at::Tensor>& stash_v,
                                    const std::optional<at::Tensor>& stash_exp_g,
                                    const std::optional<at::Tensor>& stash_beta,
                                    bool                             output_fp32_scale    = false,
                                    bool                             sm90_split_occupancy = false);

}  // namespace rtp_llm
