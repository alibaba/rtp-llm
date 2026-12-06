#pragma once

#include <torch/all.h>

#include <cstdint>
#include <optional>

namespace rtp_llm {

// AOT CUDA C++ Stage-2 decode/prefill epilogue kernel (replaces runtime load_inline
// mhc_decode_epi_ext). Supports T > 0, n == 4, m_map == 24, dim % 512 == 0,
// dim <= 8192, fp32/bf16 x, bf16 gamma/normed, optional 1x128 FP8 quant (UE8M0 or
// fp32 scale), optional aux_out, and optional Programmatic Dependent Launch (PDL).
void ernie55_mhc_decode_epi(const torch::Tensor& x,
                            const torch::Tensor& partial,
                            const torch::Tensor& alpha,
                            const torch::Tensor& bias,
                            const torch::Tensor& gamma,
                            torch::Tensor&       normed,
                            torch::Tensor&       fp8_out,
                            torch::Tensor&       scale_out,
                            torch::Tensor&       h_post,
                            torch::Tensor&       h_res,
                            torch::Tensor&       aux_out,
                            int64_t              aux_col_off,
                            int64_t              num_splits,
                            int64_t              sinkhorn_iters,
                            double               inv_sqrt_k,
                            double               inv_dim,
                            double               inv_n,
                            double               hc_eps,
                            double               norm_eps,
                            double               quant_eps,
                            bool                 emit_fp8,
                            bool                 scale_ue8m0,
                            bool                 write_aux,
                            bool                 aux_is_f32,
                            bool                 use_pdl);

// Single-pass prefill Stage-1 AOT CUDA C++ kernel (FP32 stream output, T > 4096;
// computes residual update + projection + sumsq in one pass, avoiding writing
// and re-reading `out` across cuBLAS SGEMM).
// Writes [T, num_splits, 32] partial buffer (columns 0..23 raw, column 24 sumsq).
// Returns true if launched, false if caller should fall back to Triton path.
bool ernie55_mhc_post_proj_sumsq_singlepass(const torch::Tensor&                x,
                                            const torch::Tensor&                h_res_in,
                                            const torch::Tensor&                h_post_in,
                                            const torch::Tensor&                y,
                                            const torch::Tensor&                mapping,
                                            const std::optional<torch::Tensor>& mapping_bmm,
                                            torch::Tensor&                      out,
                                            torch::Tensor&                      partial,
                                            int64_t                             num_splits,
                                            bool                                use_pdl);

}  // namespace rtp_llm
