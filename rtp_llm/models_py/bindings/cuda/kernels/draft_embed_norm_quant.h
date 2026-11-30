#pragma once

#include <optional>
#include <tuple>

#include <torch/all.h>

namespace rtp_llm {

// Fuses MTP draft token embedding lookup + dual RMSNorm (embed & hidden) +
// concatenation + 128-element group FP8 quantization into a single kernel.
// Produces FP8 E4M3 [M, 2*K] and TMA-aligned col-major scales (packed int32 UE8M0
// when scale_ue8m0=true, or float32 [M, (2*K)/128] when scale_ue8m0=false).
std::tuple<at::Tensor, at::Tensor>
draft_embed_dual_norm_ue8m0_quant_cuda(const at::Tensor&                input_ids,
                                       const at::Tensor&                embed_weight,
                                       const at::Tensor&                hidden_states,
                                       const at::Tensor&                embed_norm_weight,
                                       const at::Tensor&                hidden_norm_weight,
                                       const std::optional<at::Tensor>& text_tokens_mask,
                                       double                           eps,
                                       bool                             plus_one,
                                       bool                             scale_ue8m0 = true);

}  // namespace rtp_llm
