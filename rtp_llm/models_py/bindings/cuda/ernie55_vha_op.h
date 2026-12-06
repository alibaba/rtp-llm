#pragma once

#include <torch/types.h>
#include <optional>
#include <tuple>
#include <vector>

namespace torch_ext {

std::optional<std::tuple<torch::Tensor, torch::Tensor>>
ernie55_vha_inv_rope_fp8_quant(const torch::Tensor&                o,
                               const std::optional<torch::Tensor>& vha_mix,
                               const std::optional<torch::Tensor>& freqs_ri,
                               const std::optional<torch::Tensor>& pos_i32,
                               int64_t                             nope_dim,
                               int64_t                             n_groups,
                               int64_t                             q_len_per_freq,
                               double                              eps,
                               bool                                is_identity,
                               bool                                use_pos_table,
                               bool                                scale_ue8m0,
                               int64_t                             group_major_m_buf,
                               const std::optional<torch::Tensor>& out_fp8_gmk,
                               const std::optional<torch::Tensor>& out_scale_gmk);

std::optional<torch::Tensor> ernie55_vha_inv_rope_bf16(const torch::Tensor&                o,
                                                       const std::optional<torch::Tensor>& vha_mix,
                                                       const std::optional<torch::Tensor>& freqs_ri,
                                                       int64_t                             nope_dim,
                                                       int64_t                             q_len_per_freq,
                                                       bool                                is_identity,
                                                       const std::optional<torch::Tensor>& out);

std::optional<std::tuple<torch::Tensor, torch::Tensor>>
ernie55_vha_sigmoid_gate_mul_fp8_quant(const torch::Tensor&                o,
                                       const std::optional<torch::Tensor>& vha_mix,
                                       const torch::Tensor&                gate_raw,
                                       double                              eps,
                                       bool                                is_identity,
                                       bool                                scale_ue8m0,
                                       const std::optional<torch::Tensor>& out_fp8,
                                       const std::optional<torch::Tensor>& out_scale);

std::optional<std::tuple<torch::Tensor, torch::Tensor>>
ernie55_sigmoid_gate_mul_fp8_quant(const torch::Tensor&                z_in,
                                   const torch::Tensor&                gate_raw,
                                   int64_t                             k_dim,
                                   int64_t                             r_dim,
                                   double                              eps,
                                   bool                                scale_ue8m0,
                                   bool                                z_is_gmr,
                                   const std::optional<torch::Tensor>& out_fp8,
                                   const std::optional<torch::Tensor>& out_scale);

std::optional<torch::Tensor> ernie55_sigmoid_gate_mul_bf16(const torch::Tensor&                z_2d,
                                                           const torch::Tensor&                gate_2d,
                                                           const std::optional<torch::Tensor>& out);

std::optional<torch::Tensor> ernie55_h_q_norm_rope(const torch::Tensor& q_raw,
                                                   const torch::Tensor& pos_i32,
                                                   const torch::Tensor& freqs_ri,
                                                   double               norm_eps);

bool ernie55_h_comp_pool_chunk(const torch::Tensor& req_start_q_i32,
                               const torch::Tensor& req_prefix_i32,
                               const torch::Tensor& req_seq_end_i32,
                               const torch::Tensor& state_new,
                               const torch::Tensor& comp_norm_w,
                               const torch::Tensor& freqs_ri,
                               const torch::Tensor& state_pool_f32,
                               const torch::Tensor& state_bt,
                               torch::Tensor&       hca_pool_bf16,
                               const torch::Tensor& hca_bt,
                               int64_t              batch_size,
                               int64_t              max_new_blocks,
                               int64_t              st_tpb,
                               int64_t              st_eb,
                               int64_t              st_stride_f32,
                               int64_t              hca_tpb,
                               int64_t              hca_eb,
                               int64_t              hca_stride_bf16,
                               double               norm_eps);

bool ernie55_h_comp_pool_write(const torch::Tensor& req_prefix_i32,
                               const torch::Tensor& req_seq_end_i32,
                               const torch::Tensor& comp_norm_w,
                               const torch::Tensor& freqs_ri,
                               const torch::Tensor& state_pool_f32,
                               const torch::Tensor& state_bt,
                               torch::Tensor&       hca_pool_bf16,
                               const torch::Tensor& hca_bt,
                               int64_t              batch_size,
                               int64_t              st_tpb,
                               int64_t              st_eb,
                               int64_t              st_stride_f32,
                               int64_t              hca_tpb,
                               int64_t              hca_eb,
                               int64_t              hca_stride_bf16,
                               double               norm_eps);

bool ernie55_padded_copy_2d(torch::Tensor& dst, const std::optional<torch::Tensor>& src, int64_t rows, int64_t cols);

bool ernie55_update_decode_graph_meta(const std::optional<torch::Tensor>&              lengths_dev,
                                      const std::optional<torch::Tensor>&              primary_bt,
                                      torch::Tensor&                                   positions_i32,
                                      torch::Tensor&                                   doc_ids_i32,
                                      torch::Tensor&                                   req_start_q_i32,
                                      torch::Tensor&                                   req_len_q_i32,
                                      torch::Tensor&                                   req_prefix_i32,
                                      torch::Tensor&                                   req_seq_end_i32,
                                      const std::optional<torch::Tensor>&              h_indices_i32,
                                      const std::optional<torch::Tensor>&              h_topk_len_i32,
                                      const std::optional<torch::Tensor>&              d_remote_lens_i32,
                                      const std::optional<torch::Tensor>&              d_zero_offsets_i32,
                                      const std::vector<std::optional<torch::Tensor>>& src_bts,
                                      const std::vector<std::optional<torch::Tensor>>& dst_bts,
                                      int64_t                                          batch_size,
                                      int64_t                                          src_bs,
                                      int64_t                                          q_len,
                                      int64_t                                          h_win_cap,
                                      int64_t                                          h_req_kv_stride,
                                      int64_t                                          k_h_pad64,
                                      bool                                             is_target_verify,
                                      bool                                             copy_bt,
                                      bool                                             check_primary_bt_live);

bool ernie55_update_draft_prefill_graph_meta(const std::optional<torch::Tensor>&              prefix_lengths_dev,
                                             const std::optional<torch::Tensor>&              input_lengths_dev,
                                             const std::optional<torch::Tensor>&              primary_bt,
                                             torch::Tensor&                                   positions_i32,
                                             torch::Tensor&                                   doc_ids_i32,
                                             torch::Tensor&                                   req_start_q_i32,
                                             torch::Tensor&                                   req_len_q_i32,
                                             torch::Tensor&                                   req_prefix_i32,
                                             torch::Tensor&                                   req_seq_end_i32,
                                             const std::optional<torch::Tensor>&              d_remote_lens_i32,
                                             const std::optional<torch::Tensor>&              d_zero_offsets_i32,
                                             const std::vector<std::optional<torch::Tensor>>& src_bts,
                                             const std::vector<std::optional<torch::Tensor>>& dst_bts,
                                             int64_t                                          batch_size,
                                             int64_t                                          src_bs,
                                             int64_t                                          q_len);

bool ernie55_h_kv_state_write(const torch::Tensor& kv_raw,
                              const torch::Tensor& kv_norm_w,
                              const torch::Tensor& comp_raw,
                              const torch::Tensor& comp_ape_f32,
                              const torch::Tensor& pos_ids,
                              const torch::Tensor& doc_ids,
                              const torch::Tensor& req_seq_end,
                              const torch::Tensor& freqs_ri,
                              torch::Tensor&       kv_rot_out,
                              torch::Tensor&       state_out,
                              torch::Tensor&       swa_pool_bf16,
                              const torch::Tensor& swa_bt,
                              torch::Tensor&       state_pool_f32,
                              const torch::Tensor& state_bt,
                              int64_t              rope_max_len,
                              int64_t              swa_tpb,
                              int64_t              swa_eb,
                              int64_t              swa_blk_stride_bf16,
                              int64_t              state_tpb,
                              int64_t              state_eb,
                              int64_t              state_blk_stride_f32,
                              double               norm_eps,
                              bool                 has_comp,
                              bool                 emit_state_out,
                              bool                 write_pools_direct);

bool ernie55_h_kv_gather(const torch::Tensor& swa_pool_bf16,
                         const torch::Tensor& swa_bt,
                         const torch::Tensor& hca_pool_bf16,
                         const torch::Tensor& hca_bt,
                         const torch::Tensor& kv_write_src,
                         const torch::Tensor& req_start_q,
                         const torch::Tensor& req_len_q,
                         const torch::Tensor& req_prefix,
                         const torch::Tensor& req_seq_end,
                         const torch::Tensor& req_h_tok_base,
                         const torch::Tensor& req_h_blk_base,
                         torch::Tensor&       kv_tbl,
                         int64_t              batch_size,
                         int64_t              max_rows,
                         int64_t              swa_tpb,
                         int64_t              swa_eb,
                         int64_t              swa_blk_stride_bf16,
                         int64_t              hca_tpb,
                         int64_t              hca_eb,
                         int64_t              hca_blk_stride_bf16,
                         int64_t              h_win_cap,
                         int64_t              h_req_kv_stride,
                         bool                 has_comp,
                         bool                 is_fixed_stride);

}  // namespace torch_ext
