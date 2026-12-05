#pragma once

#include <torch/all.h>

namespace torch_ext {

// Persistent radix-select TopK for the DeepSeek V4 sparse-attention indexer.
//
// Adapted from the exact SGLang radix-select implementation in commit
// e7b190c165b2edaa92bbc. It includes the FP32 boundary fallback required when
// the coarse threshold bin overflows the fixed candidate buffer.
//
// Contract:
//   logits   : [num_rows, stride] float32/bfloat16, contiguous in stride
//   lengths  : [num_rows]         int32   — per-row valid count, clamped on
//                                            device to [0, max_seq_len]; entries
//                                            past the clamped length are -1
//   output   : [num_rows, k]      int32   — written
//   workspace: contiguous CUDA uint8 buffer; retained for ABI compatibility
//              with dsv4_persistent_topk (the SGLang kernel does not use it)
//   k        : 512, 1024, or 2048 (compile-time dispatched)
//   max_seq_len: max valid sequence length represented by this launch; selects
//                the register, streaming, or CTA-cluster implementation
//
// Notes:
//   * Only CUDA — ROCm path raises.
//   * ``num_rows`` corresponds to ``B * S`` after flattening the leading
//     dims of the indexer ``score [B, S, T_max]`` tensor.
//   * BF16 values are promoted exactly to FP32 in registers; selection matches
//     an explicit logits.float() with no full-sized FP32 temporary.
void topk_v3(const torch::Tensor& logits,
             const torch::Tensor& lengths,
             torch::Tensor&       output,
             torch::Tensor&       workspace,
             int64_t              k,
             int64_t              max_seq_len);

// Same selection, then replace selected NaN/+inf/-inf entries with -1. Does
// not refill filtered slots; this includes rows with length <= k.
void dsv41_topk_v3_finite(const torch::Tensor& logits,
                          const torch::Tensor& lengths,
                          torch::Tensor&       output,
                          torch::Tensor&       workspace,
                          int64_t              k,
                          int64_t              max_seq_len);

// Select the original kernel family when executing only retained source rows.
// Bounds and strides still describe the actual score tensor.
void dsv41_topk_v3_with_reference(const torch::Tensor& scores,
                                  const torch::Tensor& lengths,
                                  torch::Tensor&       output,
                                  torch::Tensor&       workspace,
                                  int64_t              k,
                                  int64_t              max_seq_len,
                                  int64_t              reference_rows,
                                  int64_t              reference_width,
                                  bool                 filter_finite);

// Unordered score/global-position pairs. Bounds exclude unread MQA columns;
// holes, non-finite values, signed zero and ties are handled inside selection.
void dsa_select_topk_candidates(torch::Tensor                scores,
                                torch::Tensor                positions,
                                c10::optional<torch::Tensor> starts,
                                c10::optional<torch::Tensor> ends,
                                torch::Tensor                output_scores,
                                torch::Tensor                output_positions,
                                int64_t                      topk,
                                c10::optional<int64_t>       first_position = c10::nullopt);

// Read the rank-major All-to-All receive buffer without materializing dense scores.
void dsa_select_page_rr_candidates(torch::Tensor received,
                                   torch::Tensor query_positions,
                                   torch::Tensor out_scores,
                                   torch::Tensor out_positions,
                                   int64_t       topk,
                                   int64_t       shards,
                                   int64_t       shard_rank,
                                   int64_t       page,
                                   int64_t       start);

}  // namespace torch_ext
