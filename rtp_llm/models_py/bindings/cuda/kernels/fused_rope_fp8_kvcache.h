#pragma once

#include <torch/all.h>
#include <c10/util/Optional.h>

namespace rtp_llm {

// Fused RoPE (Base / YaRN / MRoPE) + paged FP8 HND KV cache write + direct FP8 Q output.
// Reads BF16 or FP16 contiguous QKV [total_tokens, (head_num + 2 * kv_head_num) * head_dim],
// writes rotated K and V to kv_cache [num_pages, 2, kv_head_num, page_size, head_dim] (float8_e4m3fn),
// and returns Q in float8_e4m3fn [total_tokens, head_num, head_dim].
torch::Tensor fused_rope_fp8_kvcache(
    const torch::Tensor&                  qkv,
    const torch::Tensor&                  kv_cache,
    const torch::Tensor&                  block_tables,
    const c10::optional<torch::Tensor>&   seq_lens,
    const c10::optional<torch::Tensor>&   cu_seqlens,
    const c10::optional<torch::Tensor>&   position_ids,
    const c10::optional<torch::Tensor>&   rope_cache,
    int64_t                               head_num,
    int64_t                               kv_head_num,
    int64_t                               head_dim,
    int64_t                               page_size,
    bool                                  is_prefill,
    int64_t                               uniform_q_len,
    int64_t                               rope_style,
    int64_t                               rope_dim,
    double                                rope_base,
    double                                rope_scale,
    int64_t                               rope_offset,
    int64_t                               rope_index_factor,
    int64_t                               rope_mrope_dim1,
    int64_t                               rope_mrope_dim2,
    int64_t                               rope_mrope_dim3,
    bool                                  mrope_interleaved);

// Variant that additionally fuses per-head Q and K RMSNorm (reading directly
// from strided QKV or fused qkv_gate) into the same warp-per-head / shared-trig
// pass before RoPE and FP8 E4M3 quantization.
torch::Tensor fused_rope_qk_rmsnorm_fp8_kvcache(
    const torch::Tensor&                qkv,
    const torch::Tensor&                kv_cache,
    const torch::Tensor&                block_tables,
    const c10::optional<torch::Tensor>& seq_lens,
    const c10::optional<torch::Tensor>& cu_seqlens,
    const c10::optional<torch::Tensor>& position_ids,
    const c10::optional<torch::Tensor>& rope_cache,
    const c10::optional<torch::Tensor>& q_ln_gamma,
    const c10::optional<torch::Tensor>& k_ln_gamma,
    double                              qk_norm_eps,
    bool                                qk_norm_plus_one,
    int64_t                             head_num,
    int64_t                             kv_head_num,
    int64_t                             head_dim,
    int64_t                             page_size,
    bool                                is_prefill,
    int64_t                             uniform_q_len,
    int64_t                             rope_style,
    int64_t                             rope_dim,
    double                              rope_base,
    double                              rope_scale,
    int64_t                             rope_offset,
    int64_t                             rope_index_factor,
    int64_t                             rope_mrope_dim1,
    int64_t                             rope_mrope_dim2,
    int64_t                             rope_mrope_dim3,
    bool                                mrope_interleaved);

}  // namespace rtp_llm
