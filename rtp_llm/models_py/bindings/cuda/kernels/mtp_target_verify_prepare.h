#pragma once

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>

namespace rtp_llm {

inline constexpr int32_t kMaxSpecDecodeTokenColumns = 16;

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

void invokeMtpAdvanceLinearCacheBlockTable(torch::Tensor&       next_table,
                                           const torch::Tensor& previous_seq_lengths,
                                           const torch::Tensor& accept_lengths,
                                           uint64_t             linear_group_mask,
                                           int64_t              seq_size_per_block,
                                           cudaStream_t         stream);

// Fast CUDA greedy argmax on 2D [batch_size, vocab_size] logits (BF16/FP16/FP32),
// returning contiguous CUDA int32 [batch_size, 1] token IDs with smallest-index tie breaking.
// Reads leading `vocab_limit` columns per row without copying padded tail columns when stride(1)==1.
torch::Tensor invokeFastArgmaxInt32(const torch::Tensor& logits, cudaStream_t stream);

// Capture-safe zero-allocation variant writing into pre-allocated CUDA `out_token_ids [B, 1]`
// and `workspace [2, B, 64]` (int32), optionally fusing `d2t_map` lookup when non-null.
void invokeFastArgmaxInt32Into(const torch::Tensor& logits,
                                int64_t              vocab_limit,
                                torch::Tensor&       out_token_ids,
                                torch::Tensor&       workspace,
                                cudaStream_t         stream,
                                const int64_t*       d2t_map_ptr  = nullptr,
                                int64_t              d2t_map_size = 0);
// Capture-safe distributed argmax helper (Stage 1): finds local max value and
// global index (`local_idx + vocab_offset`) across `[0, vocab_limit)` columns,
// packing `[2, batch_size]` int32 as:
//   row 0 = __float_as_int(max_val), row 1 = max_global_idx.
// When `vocab_limit <= 0`, emits `(-inf, INT32_MAX)`.
void invokeFastArgmaxWithValInto(const torch::Tensor& logits,
                                  int64_t              vocab_limit,
                                  int64_t              vocab_offset,
                                  torch::Tensor&       out_packed_local,
                                  torch::Tensor&       workspace,
                                  cudaStream_t         stream);

// Capture-safe distributed argmax helper (Stage 2): reduces gathered
// `[tp_size * 2, batch_size]` (contiguous [tp_size, 2, batch_size]) int32
// across TP ranks into `out_token_ids [batch_size, 1]` (or >= batch_size) int32,
// preserving smallest global index tie-breaking and optional `d2t_map` lookup.
void invokeReducePackedArgmaxInt32Into(const torch::Tensor& packed_gathered,
                                       int64_t              tp_size,
                                       int64_t              batch_size,
                                       torch::Tensor&       out_token_ids,
                                       cudaStream_t         stream,
                                       const int64_t*       d2t_map_ptr  = nullptr,
                                       int64_t              d2t_map_size = 0);
}  // namespace rtp_llm
