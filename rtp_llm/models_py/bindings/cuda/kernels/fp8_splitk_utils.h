#pragma once

#include <optional>

#include <torch/all.h>

namespace rtp_llm {

// Repack packed col-major UE8M0 scales [M, total_scale_cols] (int32) into a
// TMA-aligned [M, split_k, slice_scale_cols] view backed by
// [split_k, slice_scale_cols, aligned_M] for deep_gemm.fp8_einsum("bhr,hdr->bhd").
at::Tensor splitk_repack_ue8m0_scales_cuda(const at::Tensor& x_scales,
                                           int64_t           split_k,
                                           int64_t           num_groups_total);

// Vectorized FP32-accumulated BF16 reduction over split_k partial outputs
// [M, split_k, N] -> [M, N], optionally fusing bias add.
at::Tensor splitk_bf16_reduce_cuda(const at::Tensor&                partials,
                                   const std::optional<at::Tensor>& bias);

}  // namespace rtp_llm
