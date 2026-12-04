#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace rtp_llm {

// Returns true if the specified CUDA device supports ERNIE-5.5 FP8 MoE AOT kernels
// (SM 8.9+ for native e4m3 hardware conversion).
bool ernie55_moe_device_supported(int device_id);

int launch_ernie55_situ_glu_prob_fp8_quant_2d(const void*    gate_up_ptr,
                                              const float*   row_probs_ptr,
                                              const int32_t* valid_m_ptr,
                                              void*          out_fp8_ptr,
                                              int32_t*       out_scale_ptr,
                                              int64_t        num_rows,
                                              int64_t        size_n,
                                              int64_t        up_col_offset,
                                              int64_t        stride_gu_m,
                                              int64_t        stride_p,
                                              int64_t        stride_q_m,
                                              int64_t        stride_s_m,
                                              int64_t        stride_s_k,
                                              float          beta,
                                              bool           has_beta_lin,
                                              float          beta_lin,
                                              float          eps,
                                              bool           use_approx_tanh,
                                              cudaStream_t   stream);

int launch_ernie55_situ_glu_prob_fp8_quant_masked(const void*    gate_up_ptr,
                                                  const float*   probs_ptr,
                                                  const int32_t* masked_m_ptr,
                                                  void*          out_fp8_ptr,
                                                  int32_t*       out_scale_ptr,
                                                  int64_t        num_experts,
                                                  int64_t        m_max,
                                                  int64_t        size_n,
                                                  int64_t        up_col_offset,
                                                  int64_t        stride_gu_e,
                                                  int64_t        stride_gu_m,
                                                  int64_t        stride_p_e,
                                                  int64_t        stride_p_m,
                                                  int64_t        stride_mm_e,
                                                  int64_t        stride_q_e,
                                                  int64_t        stride_q_m,
                                                  int64_t        stride_s_e,
                                                  int64_t        stride_s_m,
                                                  int64_t        stride_s_k,
                                                  float          beta,
                                                  bool           has_beta_lin,
                                                  float          beta_lin,
                                                  float          eps,
                                                  int64_t        expected_m,
                                                  bool           use_approx_tanh,
                                                  cudaStream_t   stream);

int launch_ernie55_moe_gather_sum_routed(const void*    down_out_ptr,
                                         const int32_t* slot_row_idx_ptr,
                                         void*          routed_out_ptr,
                                         int64_t        num_tokens,
                                         int64_t        total_down_rows,
                                         int64_t        hidden_d,
                                         int64_t        topk,
                                         int64_t        stride_d_m,
                                         int64_t        stride_idx_t,
                                         int64_t        stride_r_t,
                                         bool           out_is_fp32,
                                         cudaStream_t   stream);

int launch_ernie55_moe_prefill_scatter_tokens(const void*    z_fp8_ptr,
                                              const void*    z_scale_ptr,
                                              const float*   probs_ptr,
                                              const int32_t* local_ids_ptr,
                                              const int32_t* slot_intra_off_ptr,
                                              const int32_t* expert_starts_ptr,
                                              void*          perm_z_fp8_ptr,
                                              void*          perm_z_scale_ptr,
                                              float*         perm_probs_ptr,
                                              int32_t*       slot_row_idx_ptr,
                                              int64_t        num_tokens,
                                              int64_t        topk,
                                              int64_t        hidden_k,
                                              int64_t        scale_k,
                                              int64_t        num_local_experts,
                                              int64_t        stride_zi_m,
                                              int64_t        stride_si_m,
                                              int64_t        stride_si_k,
                                              int64_t        stride_p_t,
                                              int64_t        stride_lid_t,
                                              int64_t        stride_intra_t,
                                              int64_t        stride_zo_m,
                                              int64_t        stride_so_m,
                                              int64_t        stride_so_k,
                                              int64_t        stride_slot_t,
                                              bool           scale_is_i32,
                                              cudaStream_t   stream);

int launch_ernie55_moe_prefill_count_and_offset(const int32_t* top_indices_ptr,
                                                int32_t*       local_ids_ptr,
                                                int32_t*       slot_intra_off_ptr,
                                                int32_t*       expert_counts_ptr,
                                                int64_t        expert_start_id,
                                                int64_t        num_local_experts,
                                                int64_t        total_entries,
                                                cudaStream_t   stream);

int launch_ernie55_router_topk_norm_rho(const void*  logits_01_ptr,
                                        const float* expert_bias_ptr,
                                        const float* rho_ptr,
                                        float*       probs_out_ptr,
                                        int32_t*     top_indices_out_ptr,
                                        int64_t      num_tokens,
                                        int64_t      num_experts,
                                        int64_t      topk,
                                        int64_t      stride_l_t,
                                        int64_t      stride_p_t,
                                        int64_t      stride_out_t,
                                        bool         logits_is_bf16,
                                        bool         topk_norm,
                                        float        norm_eps,
                                        cudaStream_t stream);

int launch_ernie55_ensure_situ_lut_g(float beta, cudaStream_t stream);

}  // namespace rtp_llm
