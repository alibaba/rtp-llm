#include "rtp_llm/models_py/bindings/cuda/NormUe8m0QuantOp.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/norm_ue8m0_quant.h"

namespace torch_ext {

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor>
rms_res_norm_ue8m0_quant(const at::Tensor&                hidden_states,
                         const std::optional<at::Tensor>& residual,
                         const at::Tensor&                weight,
                         double                           eps,
                         bool                             return_bf16,
                         const std::optional<at::Tensor>& mega_fp8,
                         const std::optional<at::Tensor>& mega_sf,
                         const std::optional<at::Tensor>& shared_expert,
                         const std::optional<at::Tensor>& shared_gate) {
    return rtp_llm::rms_res_norm_ue8m0_quant_cuda(
        hidden_states, residual, weight, eps, return_bf16, mega_fp8, mega_sf, shared_expert, shared_gate);
}

std::tuple<at::Tensor, at::Tensor> rms_norm_gated_ue8m0_quant(const at::Tensor&                x,
                                                              const at::Tensor&                gate,
                                                              const std::optional<at::Tensor>& weight,
                                                              double                           eps,
                                                              bool                             has_norm,
                                                              bool                             is_sigmoid) {
    return rtp_llm::rms_norm_gated_ue8m0_quant_cuda(x, gate, weight, eps, has_norm, is_sigmoid);
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor>
rms_res_norm_fp8_quant(const at::Tensor&                hidden_states,
                       const std::optional<at::Tensor>& residual,
                       const at::Tensor&                weight,
                       double                           eps,
                       bool                             return_bf16,
                       bool                             scale_ue8m0) {
    return rtp_llm::rms_res_norm_fp8_quant_cuda(hidden_states, residual, weight, eps, return_bf16, scale_ue8m0);
}

std::tuple<at::Tensor, at::Tensor> rms_norm_gated_fp8_quant(const at::Tensor&                x,
                                                            const at::Tensor&                gate,
                                                            const std::optional<at::Tensor>& weight,
                                                            double                           eps,
                                                            bool                             has_norm,
                                                            bool                             is_sigmoid,
                                                            bool                             scale_ue8m0) {
    return rtp_llm::rms_norm_gated_fp8_quant_cuda(x, gate, weight, eps, has_norm, is_sigmoid, scale_ue8m0);
}

}  // namespace torch_ext
