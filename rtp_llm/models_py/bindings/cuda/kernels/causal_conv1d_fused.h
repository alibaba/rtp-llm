#pragma once

#include <optional>
#include <tuple>

#include <torch/all.h>

namespace rtp_llm {

// Single-pass prefill kernel fusing:
// causal_conv1d_fwd (BF16 row-major [M, D]) + SiLU + Q/K/V split + Q/K L2Norm
// (and optional paged conv_states [num_blocks, W-1, D] cache read/write).
// Returns (query [1, M, Hk, Dk], key [1, M, Hk, Dk], value [1, M, Hv, Dv]).
std::tuple<at::Tensor, at::Tensor, at::Tensor> causal_conv1d_silu_scatter_l2norm_cuda(
    const at::Tensor&                x,
    const at::Tensor&                weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& conv_states,
    const at::Tensor&                query_start_loc,
    const std::optional<at::Tensor>& block_map,
    const std::optional<at::Tensor>& prefix_lengths,
    int64_t                          seq_size_per_block,
    int64_t                          num_k_heads,
    int64_t                          num_v_heads,
    int64_t                          head_k_dim,
    int64_t                          head_v_dim,
    double                           eps);

}  // namespace rtp_llm
