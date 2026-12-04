#pragma once
#include <torch/extension.h>
#include <tuple>
namespace torch_ext {
bool                                     draft_markov_topk_bf16_supported(const torch::Tensor& logits, int64_t k);
std::tuple<torch::Tensor, torch::Tensor> draft_markov_topk_bf16(const torch::Tensor& logits,
                                                                const torch::Tensor& markov_bias,
                                                                const torch::Tensor& temperature,
                                                                int64_t              k);
}  // namespace torch_ext
