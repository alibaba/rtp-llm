#pragma once

#include <torch/types.h>

namespace torch_ext {

// Fused LongCat-2.5 router: row softmax over all expert logits (routed +
// zero), e_score_correction_bias added to the softmax scores for the top-k
// choice, written weight = unbiased softmax score * routed_scaling_factor.
// Zero-expert slots write weight 0 and id -1 and accumulate their
// (bf16-rounded, k-ordered) mass into ``zero_scale`` [T, 1] bf16 — the
// identity zero-expert residual semantics used by LongCatScMoE.
//
// Vendored from meituan-longcat/flashinfer (feature/longcat_main,
// include/flashinfer/routing_flash.cuh, single-warp kernel) with the
// zero-scale output added for RTP-LLM. Requires FP32 contiguous
// ``input`` [T, E] with E == 896 (the compiled specialization) and
// contiguous bias [E]; both topk_ids dtypes (int32/int64) are supported.
//
// Returns false when the inputs fall outside the compiled specialization
// (E != 896, non-contiguous, non-FP32, non-CUDA) so the caller can fall
// back to the Triton path.
bool longcat_routing_flash(
    const torch::Tensor& input,
    const torch::Tensor& correction_bias,
    torch::Tensor& topk_indices,
    torch::Tensor& topk_weights,
    torch::Tensor& zero_scale,
    int64_t num_experts_real,
    double routed_scaling_factor);

}  // namespace torch_ext
