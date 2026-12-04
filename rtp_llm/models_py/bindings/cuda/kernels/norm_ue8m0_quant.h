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
    bool                             return_bf16,
    const std::optional<at::Tensor>& mega_fp8      = std::nullopt,
    const std::optional<at::Tensor>& mega_sf       = std::nullopt,
    const std::optional<at::Tensor>& shared_expert = std::nullopt,
    const std::optional<at::Tensor>& shared_gate   = std::nullopt);

std::tuple<at::Tensor, at::Tensor> rms_norm_gated_ue8m0_quant_cuda(const at::Tensor&                x,
                                                                   const at::Tensor&                gate,
                                                                   const std::optional<at::Tensor>& weight,
                                                                   double                           eps,
                                                                   bool                             has_norm,
                                                                   bool                             is_sigmoid);

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> rms_res_norm_fp8_quant_cuda(
    const at::Tensor&                hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor&                weight,
    double                           eps,
    bool                             return_bf16,
    bool                             scale_ue8m0);

std::tuple<at::Tensor, at::Tensor> rms_norm_gated_fp8_quant_cuda(const at::Tensor&                x,
                                                                 const at::Tensor&                gate,
                                                                 const std::optional<at::Tensor>& weight,
                                                                 double                           eps,
                                                                 bool                             has_norm,
                                                                 bool                             is_sigmoid,
                                                                 bool                             scale_ue8m0);

}  // namespace rtp_llm
