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
//   logits   : [num_rows, stride] float32, contiguous in stride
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
void topk_v3(const torch::Tensor& logits,
             const torch::Tensor& lengths,
             torch::Tensor& output,
             torch::Tensor& workspace,
             int64_t k,
             int64_t max_seq_len);

// Allocation-free unordered Top128 for M3Pro block scores. Scores must be
// finite or -Inf padding; invalid selected entries are returned as -1/-Inf.
void topk_v3_k128(const torch::Tensor& scores,
                  torch::Tensor& output_indices,
                  torch::Tensor& output_values,
                  int64_t max_seq_len);

// Same output contract for at most eight M3Pro Decode queries. Each query
// selects over its causal prefix using CUDA INT32 metadata (16 tokens/page).
void topk_v3_k128_small_decode(const torch::Tensor& scores,
                               const torch::Tensor& batch_ids,
                               const torch::Tensor& positions,
                               const torch::Tensor& sequence_lengths,
                               torch::Tensor& output_indices,
                               torch::Tensor& output_values);

// For wide score buffers, select single-CTA or cluster at replay time using
// each row's actual number of visible pages.
void topk_v3_k128_adaptive_decode(const torch::Tensor& scores,
                                  const torch::Tensor& batch_ids,
                                  const torch::Tensor& positions,
                                  const torch::Tensor& sequence_lengths,
                                  torch::Tensor& output_indices,
                                  torch::Tensor& output_values);

}  // namespace torch_ext
