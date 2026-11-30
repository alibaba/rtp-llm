#pragma once

#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

namespace rtp_llm {

struct GdnLayerCommitDesc {
    void*        ssm_cache_ptr       = nullptr;  // [N, HV, V, K]
    int64_t      ssm_stride_block    = 0;        // stride(0) in elements of ssm_dtype
    void*        conv_cache_ptr      = nullptr;  // [N, state_len, conv_dim]
    int64_t      conv_stride_block   = 0;        // stride(0) in elements of conv_dtype
    const void*  stash_x_ptr         = nullptr;  // [cap_B, cap_T, conv_dim] (conv_dtype)
    const float* stash_k_ptr         = nullptr;  // [cap_B, cap_T, H, K] (fp32)
    const void*  stash_v_ptr         = nullptr;  // [cap_B, cap_T, HV, V] (val_dtype)
    const float* stash_exp_g_ptr     = nullptr;  // [cap_B, cap_T, HV] (fp32)
    const float* stash_beta_ptr      = nullptr;  // [cap_B, cap_T, HV] (fp32)
    int32_t      H                   = 0;
    int32_t      HV                  = 0;
    int32_t      K                   = 0;
    int32_t      V                   = 0;
    int32_t      conv_dim            = 0;
    int32_t      conv_state_len      = 0;
    int32_t      cap_B               = 0;
    int32_t      cap_T               = 0;
    int64_t      stash_x_stride_b    = 0;
    int64_t      stash_x_stride_t    = 0;
    int64_t      stash_k_stride_b    = 0;
    int64_t      stash_k_stride_t    = 0;
    int64_t      stash_v_stride_b    = 0;
    int64_t      stash_v_stride_t    = 0;
    int64_t      stash_g_stride_b    = 0;
    int64_t      stash_g_stride_t    = 0;
    int64_t      stash_beta_stride_b = 0;
    int64_t      stash_beta_stride_t = 0;
};

// Exact signature registered under TORCH_LIBRARY(rtp_gdn_deferred, ...) for commit_active.
// Shared between gdn_deferred_commit_ops.cc and C++ callers (e.g. MtpExecutor)
// using c10::Dispatcher::singleton().findSchema({"rtp_gdn_deferred::commit_active", ""}).
using GdnCommitActiveOpFn =
    int64_t(const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t, bool);
using GdnCommitActiveSrOpFn =
    int64_t(const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t, bool, bool);
using GdnNumActiveLayersOpFn = int64_t(int64_t);

// Stateless batched launcher across homogeneous-dtype GDN layers.
// `descs_dev` must point to device memory holding `num_layers` GdnLayerCommitDesc entries.
void invokeCommitDeferredGdnState(const GdnLayerCommitDesc* descs_dev,
                                  int32_t                   num_layers,
                                  int32_t                   max_v,
                                  int32_t                   max_hv,
                                  int32_t                   max_k,
                                  int32_t                   max_conv_dim,
                                  int32_t                   max_conv_state_len,
                                  torch::ScalarType         ssm_dtype,
                                  torch::ScalarType         val_dtype,
                                  torch::ScalarType         conv_dtype,
                                  const torch::Tensor&      accept_lengths,
                                  const torch::Tensor&      seq_lengths_plus_1,
                                  const torch::Tensor&      block_map,
                                  int64_t                   seq_size_per_block,
                                  int64_t                   min_valid_block_id,
                                  cudaStream_t              stream,
                                  bool                      write_to_spec_slot = false,
                                  bool                      stochastic_round   = false);

}  // namespace rtp_llm
