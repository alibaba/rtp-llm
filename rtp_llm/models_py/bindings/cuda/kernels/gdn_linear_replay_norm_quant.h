#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace rtp_llm {

// Fused 3-kernel single-stream PDL pipeline for ENABLE_LINEAR_REPLAY=1 GDN
// target verification:
//   1. Rebuild accepted SSM anchor from (source_block_id + k_log/u_log/g_log) -> dest_block_id
//   2. Causal conv1d + SiLU over [B, T, C] (reading conv_states[source] + conv_inputs[slot]),
//      committing accepted conv_states[dest_block_id] and overwriting conv_inputs[slot]
//   3. GDN verify recurrence (read-only on ssm_states[dest_block_id]) + replay log dump
//      (k_log, u_log, g_log) + gated RMSNorm + optional UE8M0 FP8 quantization
//
// Returns (y_fp8, scales, y_out):
//   - output_ue8m0 == true:  (y_fp8 [B*T, HV*V], scales [B*T, ceil(HV/4)], nullopt)
//   - output_ue8m0 == false: (nullopt, nullopt, y_out [B*T, HV*V])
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
                                  bool              use_qk_l2norm);

}  // namespace rtp_llm
