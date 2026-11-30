#pragma once

#include <ATen/Tensor.h>

#include <optional>
#include <tuple>

namespace rtp_llm {

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> rms_res_norm_ue8m0_quant_cuda(
    const at::Tensor&                hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor&                weight,
    double                           eps,
    bool                             return_bf16);

std::tuple<at::Tensor, at::Tensor> rms_norm_gated_ue8m0_quant_cuda(const at::Tensor&                x,
                                                                   const at::Tensor&                gate,
                                                                   const std::optional<at::Tensor>& weight,
                                                                   double                           eps,
                                                                   bool                             has_norm,
                                                                   bool                             is_sigmoid);

}  // namespace rtp_llm
