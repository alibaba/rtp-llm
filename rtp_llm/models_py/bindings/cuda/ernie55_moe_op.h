#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <optional>

namespace torch_ext {

bool ernie55_situ_glu_prob_fp8_quant_2d(const torch::Tensor&                gate_up,
                                        const std::optional<torch::Tensor>& row_probs,
                                        const std::optional<torch::Tensor>& valid_m,
                                        torch::Tensor&                      out_fp8,
                                        torch::Tensor&                      out_scale,
                                        double                              beta,
                                        const std::optional<double>&        beta_lin,
                                        double                              eps,
                                        bool                                scale_ue8m0,
                                        int64_t                             up_col_offset,
                                        int64_t                             size_n,
                                        bool                                use_approx_tanh = false);

bool ernie55_situ_glu_prob_fp8_quant_masked(const torch::Tensor&         gate_up,
                                            const torch::Tensor&         probs_masked,
                                            const torch::Tensor&         masked_m,
                                            torch::Tensor&               out_fp8,
                                            torch::Tensor&               out_scale,
                                            double                       beta,
                                            const std::optional<double>& beta_lin,
                                            double                       eps,
                                            bool                         scale_ue8m0,
                                            int64_t                      up_col_offset,
                                            int64_t                      size_n,
                                            int64_t                      expected_m,
                                            bool                         use_approx_tanh = false);

bool ernie55_moe_gather_sum_routed(const torch::Tensor& down_out,
                                   const torch::Tensor& slot_row_idx,
                                   torch::Tensor&       routed_out);

bool ernie55_router_topk_norm_rho(const torch::Tensor& logits_01,
                                  const torch::Tensor& expert_bias,
                                  const torch::Tensor& rho,
                                  torch::Tensor&       probs_out,
                                  torch::Tensor&       top_indices_out,
                                  bool                 topk_norm = true,
                                  double               norm_eps  = 1e-20);

bool ernie55_moe_prefill_scatter_tokens(const torch::Tensor& z_fp8,
                                        const torch::Tensor& z_scale,
                                        const torch::Tensor& probs,
                                        const torch::Tensor& local_ids,
                                        const torch::Tensor& slot_intra_off,
                                        const torch::Tensor& expert_starts,
                                        torch::Tensor&       perm_z_fp8,
                                        torch::Tensor&       perm_z_scale,
                                        torch::Tensor&       perm_probs,
                                        torch::Tensor&       slot_row_idx);

bool ernie55_moe_prefill_count_and_offset(const torch::Tensor& top_indices,
                                          torch::Tensor&       local_ids,
                                          torch::Tensor&       slot_intra_off,
                                          torch::Tensor&       expert_counts,
                                          int64_t              expert_start_id);

bool ernie55_ensure_situ_lut_g(double beta = 4.0);

}  // namespace torch_ext
