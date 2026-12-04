#pragma once

#include <ATen/Tensor.h>

#include <optional>
#include <tuple>

namespace torch_ext {

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor>
rms_res_norm_ue8m0_quant(const at::Tensor&                hidden_states,
                         const std::optional<at::Tensor>& residual,
                         const at::Tensor&                weight,
                         double                           eps           = 1e-6,
                         bool                             return_bf16   = false,
                         const std::optional<at::Tensor>& mega_fp8      = std::nullopt,
                         const std::optional<at::Tensor>& mega_sf       = std::nullopt,
                         const std::optional<at::Tensor>& shared_expert = std::nullopt,
                         const std::optional<at::Tensor>& shared_gate   = std::nullopt);

std::tuple<at::Tensor, at::Tensor> rms_norm_gated_ue8m0_quant(const at::Tensor&                x,
                                                              const at::Tensor&                gate,
                                                              const std::optional<at::Tensor>& weight,
                                                              double                           eps        = 1e-6,
                                                              bool                             has_norm   = true,
                                                              bool                             is_sigmoid = false);

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor>
rms_res_norm_fp8_quant(const at::Tensor&                hidden_states,
                       const std::optional<at::Tensor>& residual,
                       const at::Tensor&                weight,
                       double                           eps         = 1e-6,
                       bool                             return_bf16 = false,
                       bool                             scale_ue8m0 = false);

std::tuple<at::Tensor, at::Tensor> rms_norm_gated_fp8_quant(const at::Tensor&                x,
                                                            const at::Tensor&                gate,
                                                            const std::optional<at::Tensor>& weight,
                                                            double                           eps         = 1e-6,
                                                            bool                             has_norm    = true,
                                                            bool                             is_sigmoid  = false,
                                                            bool                             scale_ue8m0 = false);

}  // namespace torch_ext
