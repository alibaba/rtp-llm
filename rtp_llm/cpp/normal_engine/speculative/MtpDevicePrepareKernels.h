#pragma once
#include <cstdint>
#include <memory>
#include <vector>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include "rtp_llm/models_py/bindings/cuda/kernels/cuda_graph_direct_prepare.h"

namespace rtp_llm {
namespace mtp_device_kernels {

class MtpPinnedScratchPool {
public:
    MtpPinnedScratchPool();
    ~MtpPinnedScratchPool();
    MtpPinnedScratchPool(const MtpPinnedScratchPool&)            = delete;
    MtpPinnedScratchPool& operator=(const MtpPinnedScratchPool&) = delete;
    const void* stageAndCopyAsync(const void* src_host, size_t bytes, const at::Device& device,
                                  std::vector<torch::Tensor>* capture_hold = nullptr);
    void        prewarm(const at::Device& device, size_t min_bytes = 4096, size_t slot_count = 4);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct GatherTargetTokenRowDesc { const void *tokens_ptr, *len_ptr; int32_t cols, fallback_token; uint8_t tokens_is_i64, len_is_i64; uint16_t pad; };
struct DecodeDraftRowDesc { const void *propose_ptr, *next_seq_len_ptr; int32_t host_token, host_seq_len, host_input_len; uint8_t propose_is_i64, seq_len_is_i64, pad[2]; };
struct CacheSnapshotOverlayDesc { const int32_t *src_blocks, *src_kernel_blocks; int32_t row_b, src_w, src_kw, src_group_stride, src_kernel_group_stride, pad; };
struct DispatchStateRowDesc { const int32_t* prev_seq_len_ptr; int32_t host_prev_seq_len, pad; };
struct KvSnapshotPatchDesc { int32_t g, b, col, val; uint8_t is_kernel, pad[3]; };

void invokeMtpGatherPreviousTargetTokens(const std::vector<GatherTargetTokenRowDesc>& rows, torch::Tensor& out_tokens, MtpPinnedScratchPool* scratch);
void invokeMtpPrepareDecodeDraftInput(const std::vector<DecodeDraftRowDesc>& rows, int factor, const std::vector<int32_t>* pos_offsets,
                                      torch::Tensor& out_combo_tokens, torch::Tensor& out_sequence_lengths, torch::Tensor& out_prefix_lengths,
                                      torch::Tensor* out_input_lengths, torch::Tensor& out_lm_output_indexes, torch::Tensor* out_combo_position_ids,
                                      MtpPinnedScratchPool* scratch);
inline void invokeMtpAdvanceDraftInput(const torch::Tensor& in_seq_len, const torch::Tensor& in_pos, torch::Tensor& out_seq_len, torch::Tensor& out_pos) {
    cuda_graph_direct_kernels::invokeAdvanceDraftInput(in_seq_len, in_pos, out_seq_len, out_pos);
}
void invokeMtpExpandPositionIdsFromStep0(const torch::Tensor& base_pos, int batch_size, int width, int factor, torch::Tensor& out_pos);
void invokeMtpExpandPositionIdsFromPrefix(const torch::Tensor& prefix_lengths, const std::vector<int32_t>* pos_offsets,
                                          int width, int factor, torch::Tensor& out_pos, MtpPinnedScratchPool* scratch);
void invokeMtpBuildFixedWidthDraftOutputIndexes(const torch::Tensor& accept_len, int stride, torch::Tensor& out_indexes);
void invokeMtpOverlayCacheSnapshots(const std::vector<CacheSnapshotOverlayDesc>& rows, torch::Tensor& dst_blocks,
                                    torch::Tensor* dst_kernel_blocks, MtpPinnedScratchPool* scratch);
void invokeMtpGreedyAcceptAndPrepareDraftPrefill(const torch::Tensor& draft_token_ids, const torch::Tensor& target_token_ids,
                                                  const torch::Tensor* force_accept, bool all_force, torch::Tensor& out_accept_tokens,
                                                  torch::Tensor& out_accept_len, int32_t* out_lm_output_indexes, int32_t cap_lm_output_indexes,
                                                  int32_t* out_draft_prefill_input_ids, int32_t cap_draft_input_ids, cudaStream_t stream);
void invokeMtpDispatchDecodePrepare(const std::vector<DispatchStateRowDesc>& rows, const torch::Tensor& accept_len, const torch::Tensor& draft_all_hidden,
                                    int stride, torch::Tensor& out_next_seq_len, torch::Tensor& out_last_hidden, torch::Tensor* out_prev_seq_len,
                                    const torch::Tensor& src_phys, torch::Tensor& dst_phys, const torch::Tensor& src_kern, torch::Tensor* dst_kern,
                                    const std::vector<KvSnapshotPatchDesc>& patches, uint64_t linear_group_mask, int64_t seq_size_per_block,
                                    MtpPinnedScratchPool* scratch);

}  // namespace mtp_device_kernels
}  // namespace rtp_llm
