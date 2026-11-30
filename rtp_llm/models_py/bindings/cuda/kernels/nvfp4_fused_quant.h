#pragma once

#include <ATen/Tensor.h>

#include <optional>
#include <tuple>

namespace rtp_llm {

std::tuple<at::Tensor, at::Tensor> silu_and_mul_scaled_fp4_quant_cuda(const at::Tensor& gate_up,
                                                                      const at::Tensor& input_global_scale,
                                                                      bool              hadamard_16 = false);

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> rms_res_norm_scaled_fp4_quant_cuda(
    const at::Tensor&                hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor&                weight,
    const at::Tensor&                input_global_scale,
    double                           eps         = 1e-6,
    bool                             return_bf16 = false,
    bool                             hadamard_16 = false);

}  // namespace rtp_llm
