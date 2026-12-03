#pragma once

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>

namespace rtp_llm {

// One correction or bonus follows the matching proposal prefix in every row.
void invokeMtpGreedyVerifyAccept(const torch::Tensor& target,
                                 const torch::Tensor& draft,
                                 torch::Tensor&       tokens,
                                 torch::Tensor&       lengths,
                                 cudaStream_t         stream);

void invokeMtpTargetVerifyPrepare(const torch::Tensor& sequence_lengths,
                                  torch::Tensor&       input_lengths,
                                  torch::Tensor&       prefix_lengths,
                                  torch::Tensor&       sequence_lengths_plus_1,
                                  torch::Tensor&       lm_output_indexes,
                                  int32_t              tokens_per_batch,
                                  cudaStream_t         stream);

void invokeMtpSpecDecodeMetadataPrepare(torch::Tensor& input_lengths,
                                        torch::Tensor& lm_output_indexes,
                                        int32_t        tokens_per_batch,
                                        cudaStream_t   stream);

void invokeMtpSpecDecodeTokensMetadataPrepare(const std::vector<torch::Tensor>& token_columns,
                                              torch::Tensor&                    spec_tokens,
                                              torch::Tensor&                    input_lengths,
                                              torch::Tensor&                    lm_output_indexes,
                                              int32_t                           tokens_per_batch,
                                              cudaStream_t                      stream);

// Fused kernel for dispatchDecodeAsync per-stream state publishing.
// Computes: next_seq_len[i] = prev_seq_len[i] + accept_len[i]  (int32)
//           hidden_idx[i]   = accept_len[i] - 1                 (int64)
// All inputs/outputs must be contiguous CUDA tensors with numel >= batch_size.
void invokeMtpDispatchStatePrepare(const torch::Tensor& accept_len,
                                   const torch::Tensor& prev_seq_len,
                                   torch::Tensor&       next_seq_len,
                                   torch::Tensor&       hidden_idx,
                                   int64_t              batch_size,
                                   cudaStream_t         stream);

// Inputs are contiguous CUDA int32 tensors. The caller reserves enough
// columns for all active swaps and supplies one bit per linear cache group.
void invokeMtpAdvanceLinearCacheBlockTable(const torch::Tensor& current_table,
                                           const torch::Tensor& previous_seq_lengths,
                                           const torch::Tensor& accept_lengths,
                                           torch::Tensor&       next_table,
                                           uint64_t             linear_groups,
                                           int64_t              seq_size_per_block,
                                           cudaStream_t         stream);

// Computes the two FP32 terms needed by stable log-softmax without materializing
// an FP32 [rows, vocab] tensor: row_max and log(sum(exp(logit - row_max))).
// Keeping the terms separate avoids losing a small normalization correction in
// row_max + correction before the selected logit is subtracted.
void invokeMtpRowLogSoftmaxStats(const torch::Tensor& logits,
                                 torch::Tensor&       row_max,
                                 torch::Tensor&       row_shifted_logsumexp,
                                 int64_t              real_vocab_size,
                                 cudaStream_t         stream);

// Computes target-model logprobs for selected dense rows without gathering a
// [selected_rows, vocab] tensor. source_row_indices maps each compact output
// row to a row in logits and to the corresponding flattened emitted token ID.
// logits may have a padded row stride, but its width must already be cropped to
// the real vocabulary. Top-K values are returned in descending order.
void invokeMtpSelectedRowLogProbs(const torch::Tensor& logits,
                                  const torch::Tensor& source_row_indices,
                                  const torch::Tensor& emitted_token_ids,
                                  torch::Tensor&       token_logprobs,
                                  torch::Tensor&       top_logprob_token_ids,
                                  torch::Tensor&       top_logprobs,
                                  int64_t              top_k,
                                  cudaStream_t         stream);

// Single-kernel replacement for MtpBatchStreamProcessor::advanceLinearCacheBlockTable.
// Applies the two sequential block swaps on every linear group specified by
// bitmask `linear_group_mask` (up to 64 groups) and copies non-linear groups verbatim.
void invokeAdvanceLinearCacheBlockTable(const torch::Tensor& current_table,
                                        torch::Tensor&       next_table,
                                        const torch::Tensor& previous_seq_lengths,
                                        const torch::Tensor& accept_lengths,
                                        int64_t              seq_size_per_block,
                                        uint64_t             linear_group_mask,
                                        cudaStream_t         stream);

// Single-kernel expansion for target-verify/draft position IDs when all per-axis offsets equal 0:
// out_position_ids[(b * target_width + step) * factor + d] = prefix_lengths[b] + step.
void invokeExpandTargetVerifyPositionIds(const torch::Tensor& prefix_lengths,
                                         torch::Tensor&       out_position_ids,
                                         int64_t              batch_size,
                                         int64_t              target_width,
                                         int64_t              position_id_len_factor,
                                         cudaStream_t         stream);

}  // namespace rtp_llm
