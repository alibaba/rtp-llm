#pragma once

#include <torch/all.h>
#include <cstdint>
#include <optional>

namespace torch_ext {

bool hy4_indexer_cuda_available(int device_id = -1);

void hy4_indexer_cache_update(const at::Tensor&         src_flat,
                              const at::Tensor&         table,
                              const at::Tensor&         query_group_index,
                              std::optional<at::Tensor> write_starts_opt,
                              at::Tensor&               gk_buf,
                              at::Tensor&               block_tags,
                              at::Tensor&               pending_need,
                              at::Tensor&               dirty_list,
                              at::Tensor&               dirty_meta,
                              const at::Tensor&         wvu_f16,
                              const at::Tensor&         wgu_f16,
                              const at::Tensor&         ape,
                              const at::Tensor&         key_norm,
                              std::optional<at::Tensor> pos_opt,
                              std::optional<at::Tensor> rope_inv_opt,
                              std::optional<at::Tensor> rope_plane_opt,
                              double                    scale_g,
                              double                    eps_v,
                              int64_t                   seq,
                              int64_t                   row_stride,
                              int64_t                   n_blocks,
                              int64_t                   n_groups,
                              int64_t                   weight_sig,
                              bool                      force_repool_all = false);

void hy4_pool_groups_rope_cuda(const at::Tensor&         src,
                               std::optional<at::Tensor> table_opt,
                               const at::Tensor&         wvu_f16,
                               const at::Tensor&         wgu_f16,
                               const at::Tensor&         ape,
                               const at::Tensor&         key_norm,
                               std::optional<at::Tensor> g_cos_opt,
                               std::optional<at::Tensor> g_sin_opt,
                               at::Tensor&               out,
                               double                    scale_g,
                               double                    eps_v,
                               int64_t                   B,
                               int64_t                   n_groups,
                               int64_t                   k_stride,
                               int64_t                   seq,
                               int64_t                   row_stride,
                               int64_t                   n_blocks);

void hy4_tma_mqa_logits_cuda(const at::Tensor&         query,
                             const at::Tensor&         keys_buf,
                             std::optional<at::Tensor> table_opt,
                             const at::Tensor&         weights,
                             const at::Tensor&         row_lens,
                             std::optional<at::Tensor> q_cos_opt,
                             std::optional<at::Tensor> q_sin_opt,
                             at::Tensor&               out,
                             double                    head_scale,
                             int64_t                   B,
                             int64_t                   S,
                             int64_t                   n_groups,
                             int64_t                   seq,
                             bool                      skip_oob_fill,
                             int64_t                   algo_mode = 0);

}  // namespace torch_ext
