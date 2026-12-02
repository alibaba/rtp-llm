#pragma once

#include <cstddef>

#include <torch/extension.h>

namespace rtp_llm {

torch::Tensor contiguousCpuTensor(const torch::Tensor& tensor);

void validatePackedMaskLogitsInputs(const torch::Tensor& logits,
                                    const torch::Tensor& packed_allow_mask,
                                    const torch::Tensor& row_indices,
                                    size_t               vocab_size);

void applyPackedMaskLogitsCpuFallback(const torch::Tensor& logits,
                                      const torch::Tensor& packed_allow_mask,
                                      const torch::Tensor& row_indices,
                                      size_t               vocab_size);

}  // namespace rtp_llm
