#pragma once

#include <torch/torch.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include "rtp_llm/models_py/bindings/cuda/kernels/no_aux_tc_kernels.h"

namespace rtp_llm {

class GroupTopKOp {
public:
    GroupTopKOp();
    void forward(torch::Tensor&       topk_values,
                 torch::Tensor&       topk_indices,
                 torch::Tensor const& scores,
                 torch::Tensor const& scores_with_bias,
                 int64_t              n_group,
                 int64_t              topk_group,
                 int64_t              topk,
                 bool                 renormalize,
                 double               routed_scaling_factor);
    void forwardFusedSigmoid(torch::Tensor&       topk_values,
                             torch::Tensor&       topk_indices,
                             torch::Tensor const& router_logits,
                             torch::Tensor const& correction_bias,
                             int64_t              topk,
                             bool                 renormalize,
                             double               routed_scaling_factor);
};

void fusedRouterTopkAndPack(const torch::Tensor&                combined,
                            const torch::Tensor&                correction_bias,
                            const torch::Tensor&                shared_in,
                            torch::Tensor&                      out_fp8,
                            torch::Tensor&                      out_sf,
                            torch::Tensor&                      out_indices,
                            torch::Tensor&                      out_weights,
                            torch::Tensor&                      shared_out,
                            const c10::optional<torch::Tensor>& valid_mask,
                            bool                                renormalize,
                            double                              scaling_factor,
                            bool                                enable_pdl = true);

void registerGroupTopKOp(const pybind11::module& m);
}  // namespace rtp_llm