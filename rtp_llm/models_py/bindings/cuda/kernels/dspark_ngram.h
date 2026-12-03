#pragma once

#include <ATen/ATen.h>
#include <limits>
#include <vector>

namespace rtp_llm {

constexpr int kDSparkNgramSeedTokens = 65536;
constexpr int kDSparkNgramRingTokens = 131072;

// The contiguous CUDA int32 arena is fixed for the engine's lifetime. Allocate one seed
// scratch per independently issuing seed stream. Reuse it only in stream order.
at::Tensor makeDSparkNgramPool(int slots, const at::TensorOptions& device_options);
at::Tensor makeDSparkNgramSeedScratch(const at::TensorOptions& device_options);

// Seed the last min(committed_length, 64K) tokens, including the current anchor. The argument
// may contain either that suffix or the full prefix. Pinned host input copies directly into the ring.
void seedDSparkNgramSlot(const at::Tensor& pool,
                         int               slot,
                         const at::Tensor& retained_suffix,
                         int               committed_length,
                         const at::Tensor& seed_scratch,
                         int               absolute_output_limit = std::numeric_limits<int>::max());

void uploadDSparkNgramSlotIds(const std::vector<int32_t>& slots, at::Tensor& device_slots);
void appendDSparkNgramAnchor(const at::Tensor& pool, int slot, int32_t anchor);

// slot_ids is a contiguous CUDA int32 vector [B]. -1 disables a row. The caller orders slot
// acquisition/release and seed completion. Each active slot occurs at most once in an append.
void appendDSparkNgramHistory(const at::Tensor& pool,
                              const at::Tensor& slot_ids,
                              const at::Tensor& accept_tokens,
                              const at::Tensor& accept_len);

// Neural IDs may be strided int32/int64 [B,5]. Without neural_rates, return only the T=2/3 tail
// columns and their lengths. With float32 neural_rates [B,5], write the complete [B,5+T] IDs
// and rates and include the five neural columns in each length. Missing tail columns are zero.
void extendDSparkNgramTail(const at::Tensor& pool,
                           const at::Tensor& slot_ids,
                           const at::Tensor& neural_ids,
                           at::Tensor&       output_ids,
                           at::Tensor&       output_lengths,
                           at::Tensor&       output_rates,
                           const at::Tensor& neural_rates = {});

}  // namespace rtp_llm
