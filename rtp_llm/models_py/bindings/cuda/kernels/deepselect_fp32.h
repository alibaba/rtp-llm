#pragma once

#include <torch/extension.h>

namespace torch_ext {
// Temperature 1 skips scaling; otherwise uses the existing 1/(T+1e-6) convention.
// Unsupported inputs return undefined tensors without modifying logits.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deferred_compact_topk_topp(const torch::Tensor& logits,
                           int64_t              k,
                           float                top_p,
                           float                temperature    = 1.0f,
                           torch::Tensor*       log_normalizer = nullptr,
                           int64_t              request_top_k  = 1024);
// Returns false without modifying logits when this fast path is unsupported.
bool deferred_topk_topp_filter(const torch::Tensor& logits, int64_t k, float top_p);
std::tuple<torch::Tensor, torch::Tensor>
deepselect_fp32_topk(const torch::Tensor& logits, int64_t k, bool* used_deepselect = nullptr);

inline constexpr bool deepselect_fp32_candidate_width_supported(int64_t k) {
    return k == 512 || k == 1024 || k == 4096;
}

// DSpark-only corrected logits and joint probability filtering. The optimized
// target model keeps the existing deferred_compact_topk_topp/topk dispatcher.
torch::Tensor
markov_scaled_logits(const torch::Tensor& logits, const torch::Tensor& bias, const torch::Tensor& temperature);
std::tuple<torch::Tensor, torch::Tensor>
draft_markov_topk(const torch::Tensor& logits, const torch::Tensor& bias, const torch::Tensor& temperature, int64_t k);
void deepselect_fp32_joint_topk_topp(const torch::Tensor& probs,
                                     torch::Tensor&       output,
                                     const torch::Tensor& top_k,
                                     const torch::Tensor& top_p,
                                     int64_t              max_top_k);
}
