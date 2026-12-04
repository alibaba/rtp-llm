#pragma once

#include <cstdint>
#include <torch/torch.h>

namespace rtp_llm {

static constexpr int32_t kMaxDirectDecodeStep0SeqTargets  = 32;
static constexpr int32_t kMaxDirectDecodeStep0BlockTables = 8;

struct DirectDecodeStep0BlockTableDesc {
    const int32_t* src_ptr = nullptr;
    int32_t*       dst_ptr = nullptr;
    int32_t        src_cols = 0, src_row_stride = 0, dst_rows = 0, dst_cols = 0;
};

struct DirectDecodeStep0SeqTargetDesc {
    int32_t* ptr = nullptr;
    int32_t  cg_n = 0, is_rope_buf = 0;
};

struct DirectStep0KvOffsetTargetDesc {
    int32_t* dst_ptr = nullptr;
    int32_t  block_table_idx = 0, dst_rows = 0, dst_cols = 0;
};

struct DirectDecodeStep0GraphInputsParams {
    int32_t                         batch_size = 0, cap_input_ids = 0, cap_seq_plus_1 = 0;
    const int32_t*                  src_tokens = nullptr;
    int32_t*                        dst_input_ids = nullptr;
    const int32_t*                  src_seq_lens = nullptr;
    int32_t*                        dst_seq_plus_1 = nullptr;
    const int32_t*                  src_pos_ids = nullptr;
    int32_t*                        dst_pos_ids = nullptr;
    int32_t                         live_pos_ids = 0, cap_pos_ids = 0;
    const void*                     src_hiddens = nullptr;
    void*                           dst_hiddens = nullptr;
    int64_t                         live_hiddens_bytes = 0, cap_hiddens_bytes = 0;
    int32_t                         num_seq_targets = 0, num_block_tables = 0, num_kv_offset_targets = 0;
    DirectDecodeStep0SeqTargetDesc  seq_targets[kMaxDirectDecodeStep0SeqTargets]{};
    DirectDecodeStep0BlockTableDesc block_tables[kMaxDirectDecodeStep0BlockTables]{};
    DirectStep0KvOffsetTargetDesc   kv_offset_targets[kMaxDirectDecodeStep0SeqTargets]{};
};

struct DirectMultiTokenGraphInputsParams {
    int32_t                         batch_size = 0, tokens_per_bs = 0, cap_bs = 0, is_draft_extend = 0;
    const int32_t*                  src_tokens = nullptr;
    int32_t*                        dst_input_ids = nullptr;
    int32_t                         cap_input_ids = 0, live_pos_ids = 0, cap_pos_ids = 0, cap_lm_output_indexes = 0;
    const int32_t*                  src_pos_ids = nullptr;
    int32_t*                        dst_pos_ids = nullptr;
    const void*                     src_hiddens = nullptr;
    void*                           dst_hiddens = nullptr;
    int64_t                         live_hiddens_bytes = 0, cap_hiddens_bytes = 0;
    const int32_t *                 src_prefix_lengths = nullptr, *src_seq_plus_1 = nullptr;
    int32_t *                       dst_prefix_lengths = nullptr, *dst_input_lengths = nullptr;
    int32_t *                       dst_cu_seqlens = nullptr, *dst_cu_kv_seqlens = nullptr, *dst_seq_plus_1 = nullptr;
    const int32_t*                  src_lm_output_indexes = nullptr;
    int32_t*                        dst_lm_output_indexes = nullptr;
    int32_t                         num_seq_targets = 0, num_block_tables = 0, num_kv_offset_targets = 0;
    DirectDecodeStep0SeqTargetDesc  seq_targets[kMaxDirectDecodeStep0SeqTargets]{};
    DirectDecodeStep0BlockTableDesc block_tables[kMaxDirectDecodeStep0BlockTables]{};
    DirectStep0KvOffsetTargetDesc   kv_offset_targets[kMaxDirectDecodeStep0SeqTargets]{};
    int32_t                         has_linear_replay = 0, linear_replay_groups = 0;
    const int32_t *                 src_lr_slot_ids = nullptr, *src_lr_prev_accept_lengths = nullptr;
    const int32_t *                 src_lr_history_valid_lengths = nullptr, *src_lr_history_log_banks = nullptr;
    const int32_t *                 src_lr_init_kinds = nullptr, *src_lr_anchor_processed_lengths = nullptr;
    const int32_t *                 src_lr_active_block_ids = nullptr, *src_lr_state_read_block_ids = nullptr;
    int32_t *                       dst_lr_slot_ids = nullptr, *dst_lr_prev_accept_lengths = nullptr;
    int32_t *                       dst_lr_history_valid_lengths = nullptr, *dst_lr_history_log_banks = nullptr;
    int32_t *                       dst_lr_init_kinds = nullptr, *dst_lr_anchor_processed_lengths = nullptr;
    int32_t *                       dst_lr_active_block_ids = nullptr, *dst_lr_state_read_block_ids = nullptr;
    int32_t                         src_lr_active_row_stride = 0, dst_lr_active_row_stride = 0;
    int32_t                         src_lr_state_read_row_stride = 0, dst_lr_state_read_row_stride = 0;
};

namespace cuda_graph_direct_kernels {

void invokePrepareDecodeStep0GraphInputs(const DirectDecodeStep0GraphInputsParams& params, const at::Device& device);
void invokePrepareMultiTokenGraphInputs(const DirectMultiTokenGraphInputsParams& params, const at::Device& device);
void invokeAdvanceDraftInput(const torch::Tensor& in_seq_len,
                             const torch::Tensor& in_pos,
                             torch::Tensor&       out_seq_len,
                             torch::Tensor&       out_pos);

}  // namespace cuda_graph_direct_kernels
}  // namespace rtp_llm
