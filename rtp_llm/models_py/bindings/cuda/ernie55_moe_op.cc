#include "rtp_llm/models_py/bindings/cuda/ernie55_moe_op.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "rtp_llm/models_py/bindings/cuda/kernels/ernie55/ernie55_moe_kernels.h"

namespace torch_ext {

namespace {

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & uintptr_t{15}) == 0;
}

inline bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & uintptr_t{3}) == 0;
}

inline int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

}  // namespace

bool ernie55_situ_glu_prob_fp8_quant_2d(const torch::Tensor&                gate_up,
                                        const std::optional<torch::Tensor>& row_probs,
                                        const std::optional<torch::Tensor>& valid_m,
                                        torch::Tensor&                      out_fp8,
                                        torch::Tensor&                      out_scale,
                                        double                              beta,
                                        const std::optional<double>&        beta_lin,
                                        double                              eps,
                                        bool                                scale_ue8m0,
                                        int64_t                             up_col_offset,
                                        int64_t                             size_n,
                                        bool                                use_approx_tanh) {
    if (!scale_ue8m0 || gate_up.dim() != 2 || !gate_up.is_cuda()) {
        return false;
    }
    const int dev_idx = gate_up.device().index();
    if (!rtp_llm::ernie55_moe_device_supported(dev_idx)) {
        return false;
    }
    if (gate_up.scalar_type() != torch::kBFloat16 || gate_up.stride(1) != 1) {
        return false;
    }
    if (size_n <= 0 || (size_n % 16) != 0) {
        return false;
    }
    const int64_t num_rows = gate_up.size(0);
    const int64_t up_off   = (up_col_offset > 0) ? up_col_offset : size_n;
    if (up_off < 0 || (up_off % 8) != 0 || (gate_up.stride(0) % 8) != 0 || gate_up.size(1) < up_off + size_n
        || !is_aligned_16(gate_up.data_ptr())) {
        return false;
    }

    if (!out_fp8.is_cuda() || out_fp8.device() != gate_up.device() || out_fp8.scalar_type() != torch::kFloat8_e4m3fn
        || out_fp8.sizes() != torch::IntArrayRef({num_rows, size_n}) || out_fp8.stride(1) != 1
        || (out_fp8.stride(0) % 16) != 0 || !is_aligned_16(out_fp8.data_ptr())) {
        return false;
    }

    const int64_t num_groups = ceil_div(size_n, 128);
    const int64_t num_packed = ceil_div(num_groups, 4);
    if (!out_scale.is_cuda() || out_scale.device() != gate_up.device() || out_scale.scalar_type() != torch::kInt32
        || out_scale.sizes() != torch::IntArrayRef({num_rows, num_packed}) || !is_aligned_4(out_scale.data_ptr())) {
        return false;
    }

    const float* probs_ptr = nullptr;
    int64_t      stride_p  = 0;
    if (row_probs.has_value()) {
        if (!row_probs->is_cuda() || row_probs->device() != gate_up.device()
            || row_probs->scalar_type() != torch::kFloat32 || row_probs->dim() != 1 || row_probs->size(0) != num_rows) {
            return false;
        }
        probs_ptr = row_probs->data_ptr<float>();
        stride_p  = row_probs->stride(0);
    }

    const int32_t* valid_m_ptr = nullptr;
    if (valid_m.has_value()) {
        if (!valid_m->is_cuda() || valid_m->device() != gate_up.device() || valid_m->scalar_type() != torch::kInt32
            || valid_m->numel() != 1) {
            return false;
        }
        valid_m_ptr = valid_m->data_ptr<int32_t>();
    }

    if (num_rows == 0) {
        return true;
    }

    c10::cuda::CUDAGuard device_guard(gate_up.device());
    const cudaStream_t   stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int            rc =
        rtp_llm::launch_ernie55_situ_glu_prob_fp8_quant_2d(gate_up.data_ptr(),
                                                           probs_ptr,
                                                           valid_m_ptr,
                                                           out_fp8.data_ptr(),
                                                           out_scale.data_ptr<int32_t>(),
                                                           num_rows,
                                                           size_n,
                                                           up_off,
                                                           gate_up.stride(0),
                                                           stride_p,
                                                           out_fp8.stride(0),
                                                           out_scale.stride(0),
                                                           out_scale.stride(1),
                                                           static_cast<float>(beta),
                                                           beta_lin.has_value(),
                                                           beta_lin.has_value() ? static_cast<float>(*beta_lin) : 0.0f,
                                                           static_cast<float>(eps),
                                                           use_approx_tanh,
                                                           stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_situ_glu_prob_fp8_quant_2d failed with CUDA error ", rc);
    return true;
}

bool ernie55_situ_glu_prob_fp8_quant_masked(const torch::Tensor&         gate_up,
                                            const torch::Tensor&         probs_masked,
                                            const torch::Tensor&         masked_m,
                                            torch::Tensor&               out_fp8,
                                            torch::Tensor&               out_scale,
                                            double                       beta,
                                            const std::optional<double>& beta_lin,
                                            double                       eps,
                                            bool                         scale_ue8m0,
                                            int64_t                      up_col_offset,
                                            int64_t                      size_n,
                                            int64_t                      expected_m,
                                            bool                         use_approx_tanh) {
    if (!scale_ue8m0 || gate_up.dim() != 3 || !gate_up.is_cuda()) {
        return false;
    }
    const int dev_idx = gate_up.device().index();
    if (!rtp_llm::ernie55_moe_device_supported(dev_idx)) {
        return false;
    }
    if (gate_up.scalar_type() != torch::kBFloat16 || gate_up.stride(2) != 1) {
        return false;
    }
    if (size_n <= 0 || (size_n % 16) != 0) {
        return false;
    }
    const int64_t num_experts = gate_up.size(0);
    const int64_t m_max       = gate_up.size(1);
    const int64_t up_off      = (up_col_offset > 0) ? up_col_offset : size_n;
    if (up_off < 0 || (up_off % 8) != 0 || (gate_up.stride(0) % 8) != 0 || (gate_up.stride(1) % 8) != 0
        || gate_up.size(2) < up_off + size_n || !is_aligned_16(gate_up.data_ptr())) {
        return false;
    }

    if (!probs_masked.is_cuda() || probs_masked.device() != gate_up.device()
        || probs_masked.scalar_type() != torch::kFloat32
        || probs_masked.sizes() != torch::IntArrayRef({num_experts, m_max})) {
        return false;
    }
    if (!masked_m.is_cuda() || masked_m.device() != gate_up.device() || masked_m.scalar_type() != torch::kInt32
        || masked_m.dim() != 1 || masked_m.size(0) != num_experts) {
        return false;
    }
    if (!out_fp8.is_cuda() || out_fp8.device() != gate_up.device() || out_fp8.scalar_type() != torch::kFloat8_e4m3fn
        || out_fp8.sizes() != torch::IntArrayRef({num_experts, m_max, size_n}) || out_fp8.stride(2) != 1
        || (out_fp8.stride(0) % 16) != 0 || (out_fp8.stride(1) % 16) != 0 || !is_aligned_16(out_fp8.data_ptr())) {
        return false;
    }

    const int64_t num_groups = ceil_div(size_n, 128);
    const int64_t num_packed = ceil_div(num_groups, 4);
    if (!out_scale.is_cuda() || out_scale.device() != gate_up.device() || out_scale.scalar_type() != torch::kInt32
        || out_scale.sizes() != torch::IntArrayRef({num_experts, m_max, num_packed})
        || !is_aligned_4(out_scale.data_ptr())) {
        return false;
    }

    if (num_experts == 0 || m_max == 0) {
        return true;
    }

    c10::cuda::CUDAGuard device_guard(gate_up.device());
    const cudaStream_t   stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int            rc     = rtp_llm::launch_ernie55_situ_glu_prob_fp8_quant_masked(
        gate_up.data_ptr(),
        probs_masked.data_ptr<float>(),
        masked_m.data_ptr<int32_t>(),
        out_fp8.data_ptr(),
        out_scale.data_ptr<int32_t>(),
        num_experts,
        m_max,
        size_n,
        up_off,
        gate_up.stride(0),
        gate_up.stride(1),
        probs_masked.stride(0),
        probs_masked.stride(1),
        masked_m.stride(0),
        out_fp8.stride(0),
        out_fp8.stride(1),
        out_scale.stride(0),
        out_scale.stride(1),
        out_scale.stride(2),
        static_cast<float>(beta),
        beta_lin.has_value(),
        beta_lin.has_value() ? static_cast<float>(*beta_lin) : 0.0f,
        static_cast<float>(eps),
        expected_m,
        use_approx_tanh,
        stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_situ_glu_prob_fp8_quant_masked failed with CUDA error ", rc);
    return true;
}

bool ernie55_moe_gather_sum_routed(const torch::Tensor& down_out,
                                   const torch::Tensor& slot_row_idx,
                                   torch::Tensor&       routed_out) {
    if (down_out.dim() != 2 || slot_row_idx.dim() != 2 || routed_out.dim() != 2 || !down_out.is_cuda()
        || slot_row_idx.device() != down_out.device() || routed_out.device() != down_out.device()) {
        return false;
    }
    const int dev_idx = down_out.device().index();
    if (!rtp_llm::ernie55_moe_device_supported(dev_idx)) {
        return false;
    }

    const int64_t total_down_rows = down_out.size(0);
    const int64_t hidden_d        = down_out.size(1);
    const int64_t num_tokens      = slot_row_idx.size(0);
    const int64_t topk            = slot_row_idx.size(1);

    if (routed_out.size(0) != num_tokens || routed_out.size(1) != hidden_d) {
        return false;
    }
    if (topk <= 0 || topk > 64 || hidden_d <= 0 || (hidden_d % 8) != 0) {
        return false;
    }
    if (down_out.scalar_type() != torch::kBFloat16 || down_out.stride(1) != 1 || (down_out.stride(0) % 8) != 0
        || !is_aligned_16(down_out.data_ptr())) {
        return false;
    }
    if (slot_row_idx.scalar_type() != torch::kInt32 || slot_row_idx.stride(1) != 1
        || !is_aligned_4(slot_row_idx.data_ptr())) {
        return false;
    }

    const bool out_is_fp32 = (routed_out.scalar_type() == torch::kFloat32);
    if (!out_is_fp32 && routed_out.scalar_type() != torch::kBFloat16) {
        return false;
    }
    if (routed_out.stride(1) != 1 || !is_aligned_16(routed_out.data_ptr())) {
        return false;
    }
    if (out_is_fp32 ? ((routed_out.stride(0) % 4) != 0) : ((routed_out.stride(0) % 8) != 0)) {
        return false;
    }

    if (num_tokens == 0) {
        return true;
    }

    c10::cuda::CUDAGuard device_guard(down_out.device());
    const cudaStream_t   stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int            rc     = rtp_llm::launch_ernie55_moe_gather_sum_routed(down_out.data_ptr(),
                                                                 slot_row_idx.data_ptr<int32_t>(),
                                                                 routed_out.data_ptr(),
                                                                 num_tokens,
                                                                 total_down_rows,
                                                                 hidden_d,
                                                                 topk,
                                                                 down_out.stride(0),
                                                                 slot_row_idx.stride(0),
                                                                 routed_out.stride(0),
                                                                 out_is_fp32,
                                                                 stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_moe_gather_sum_routed failed with CUDA error ", rc);
    return true;
}

bool ernie55_moe_prefill_scatter_tokens(const torch::Tensor& z_fp8,
                                        const torch::Tensor& z_scale,
                                        const torch::Tensor& probs,
                                        const torch::Tensor& local_ids,
                                        const torch::Tensor& slot_intra_off,
                                        const torch::Tensor& expert_starts,
                                        torch::Tensor&       perm_z_fp8,
                                        torch::Tensor&       perm_z_scale,
                                        torch::Tensor&       perm_probs,
                                        torch::Tensor&       slot_row_idx) {
    if (!z_fp8.is_cuda() || z_fp8.dim() != 2 || z_scale.dim() != 2 || probs.dim() != 2 || local_ids.dim() != 2
        || slot_intra_off.dim() != 2 || expert_starts.dim() != 1 || perm_z_fp8.dim() != 2 || perm_z_scale.dim() != 2
        || perm_probs.dim() != 1 || slot_row_idx.dim() != 2) {
        return false;
    }
    const auto dev     = z_fp8.device();
    const int  dev_idx = dev.index();
    if (!rtp_llm::ernie55_moe_device_supported(dev_idx)) {
        return false;
    }
    if (z_scale.device() != dev || probs.device() != dev || local_ids.device() != dev || slot_intra_off.device() != dev
        || expert_starts.device() != dev || perm_z_fp8.device() != dev || perm_z_scale.device() != dev
        || perm_probs.device() != dev || slot_row_idx.device() != dev) {
        return false;
    }

    const int64_t num_tokens        = z_fp8.size(0);
    const int64_t hidden_k          = z_fp8.size(1);
    const int64_t scale_k           = z_scale.size(1);
    const int64_t topk              = probs.size(1);
    const int64_t num_local_experts = expert_starts.size(0);
    const int64_t m_padded          = perm_z_fp8.size(0);

    if (topk <= 0 || topk > 64 || hidden_k <= 0 || (hidden_k % 16) != 0 || scale_k <= 0 || num_local_experts <= 0) {
        return false;
    }
    if (z_scale.size(0) != num_tokens || probs.size(0) != num_tokens
        || local_ids.sizes() != torch::IntArrayRef({num_tokens, topk})
        || slot_intra_off.sizes() != torch::IntArrayRef({num_tokens, topk})
        || slot_row_idx.sizes() != torch::IntArrayRef({num_tokens, topk}) || perm_z_fp8.size(1) != hidden_k
        || perm_z_scale.sizes() != torch::IntArrayRef({m_padded, scale_k}) || perm_probs.size(0) != m_padded) {
        return false;
    }

    if (z_fp8.scalar_type() != torch::kFloat8_e4m3fn || perm_z_fp8.scalar_type() != torch::kFloat8_e4m3fn
        || z_fp8.stride(1) != 1 || perm_z_fp8.stride(1) != 1 || (z_fp8.stride(0) % 16) != 0
        || (perm_z_fp8.stride(0) % 16) != 0 || !is_aligned_16(z_fp8.data_ptr())
        || !is_aligned_16(perm_z_fp8.data_ptr())) {
        return false;
    }

    const bool scale_is_i32 = (z_scale.scalar_type() == torch::kInt32);
    if ((!scale_is_i32 && z_scale.scalar_type() != torch::kFloat32)
        || perm_z_scale.scalar_type() != z_scale.scalar_type() || !is_aligned_4(z_scale.data_ptr())
        || !is_aligned_4(perm_z_scale.data_ptr())) {
        return false;
    }

    if (probs.scalar_type() != torch::kFloat32 || probs.stride(1) != 1 || perm_probs.scalar_type() != torch::kFloat32
        || perm_probs.stride(0) != 1 || local_ids.scalar_type() != torch::kInt32 || local_ids.stride(1) != 1
        || slot_intra_off.scalar_type() != torch::kInt32 || slot_intra_off.stride(1) != 1
        || slot_row_idx.scalar_type() != torch::kInt32 || slot_row_idx.stride(1) != 1
        || expert_starts.scalar_type() != torch::kInt32 || expert_starts.stride(0) != 1) {
        return false;
    }

    if (num_tokens == 0) {
        return true;
    }

    c10::cuda::CUDAGuard device_guard(dev);
    const cudaStream_t   stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int            rc     = rtp_llm::launch_ernie55_moe_prefill_scatter_tokens(z_fp8.data_ptr(),
                                                                      z_scale.data_ptr(),
                                                                      probs.data_ptr<float>(),
                                                                      local_ids.data_ptr<int32_t>(),
                                                                      slot_intra_off.data_ptr<int32_t>(),
                                                                      expert_starts.data_ptr<int32_t>(),
                                                                      perm_z_fp8.data_ptr(),
                                                                      perm_z_scale.data_ptr(),
                                                                      perm_probs.data_ptr<float>(),
                                                                      slot_row_idx.data_ptr<int32_t>(),
                                                                      num_tokens,
                                                                      topk,
                                                                      hidden_k,
                                                                      scale_k,
                                                                      num_local_experts,
                                                                      z_fp8.stride(0),
                                                                      z_scale.stride(0),
                                                                      z_scale.stride(1),
                                                                      probs.stride(0),
                                                                      local_ids.stride(0),
                                                                      slot_intra_off.stride(0),
                                                                      perm_z_fp8.stride(0),
                                                                      perm_z_scale.stride(0),
                                                                      perm_z_scale.stride(1),
                                                                      slot_row_idx.stride(0),
                                                                      scale_is_i32,
                                                                      stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_moe_prefill_scatter_tokens failed with CUDA error ", rc);
    return true;
}

bool ernie55_moe_prefill_count_and_offset(const torch::Tensor& top_indices,
                                          torch::Tensor&       local_ids,
                                          torch::Tensor&       slot_intra_off,
                                          torch::Tensor&       expert_counts,
                                          int64_t              expert_start_id) {
    if (!top_indices.is_cuda() || !top_indices.is_contiguous() || !local_ids.is_contiguous()
        || !slot_intra_off.is_contiguous() || !expert_counts.is_contiguous()) {
        return false;
    }
    const auto dev     = top_indices.device();
    const int  dev_idx = dev.index();
    if (!rtp_llm::ernie55_moe_device_supported(dev_idx)) {
        return false;
    }
    if (local_ids.device() != dev || slot_intra_off.device() != dev || expert_counts.device() != dev) {
        return false;
    }
    if (top_indices.scalar_type() != torch::kInt32 || local_ids.scalar_type() != torch::kInt32
        || slot_intra_off.scalar_type() != torch::kInt32 || expert_counts.scalar_type() != torch::kInt32) {
        return false;
    }
    if (local_ids.sizes() != top_indices.sizes() || slot_intra_off.sizes() != top_indices.sizes()
        || expert_counts.dim() != 1) {
        return false;
    }
    const int64_t num_local_experts = expert_counts.size(0);
    if (num_local_experts <= 0 || num_local_experts > 4096) {
        return false;
    }
    const int64_t total_entries = top_indices.numel();
    if (total_entries == 0) {
        return true;
    }

    c10::cuda::CUDAGuard device_guard(dev);
    const cudaStream_t   stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int            rc     = rtp_llm::launch_ernie55_moe_prefill_count_and_offset(top_indices.data_ptr<int32_t>(),
                                                                        local_ids.data_ptr<int32_t>(),
                                                                        slot_intra_off.data_ptr<int32_t>(),
                                                                        expert_counts.data_ptr<int32_t>(),
                                                                        expert_start_id,
                                                                        num_local_experts,
                                                                        total_entries,
                                                                        stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_moe_prefill_count_and_offset failed with CUDA error ", rc);
    return true;
}

bool ernie55_router_topk_norm_rho(const torch::Tensor& logits_01,
                                  const torch::Tensor& expert_bias,
                                  const torch::Tensor& rho,
                                  torch::Tensor&       probs_out,
                                  torch::Tensor&       top_indices_out,
                                  bool                 topk_norm,
                                  double               norm_eps) {
    if (!logits_01.is_cuda() || !expert_bias.is_cuda() || !rho.is_cuda() || !probs_out.is_cuda()
        || !top_indices_out.is_cuda()) {
        return false;
    }
    const auto dev     = logits_01.device();
    const int  dev_idx = dev.index();
    if (!rtp_llm::ernie55_moe_device_supported(dev_idx)) {
        return false;
    }
    if (expert_bias.device() != dev || rho.device() != dev || probs_out.device() != dev
        || top_indices_out.device() != dev) {
        return false;
    }
    if (logits_01.dim() != 2 || expert_bias.dim() != 1 || rho.dim() != 1 || probs_out.dim() != 2
        || top_indices_out.dim() != 2) {
        return false;
    }
    const int64_t num_tokens = logits_01.size(0);
    const int64_t two_e      = logits_01.size(1);
    if ((two_e % 2) != 0) {
        return false;
    }
    const int64_t num_experts = two_e / 2;
    const int64_t topk        = probs_out.size(1);
    if (num_experts <= 0 || num_experts > 512 || topk <= 0 || topk > 32 || topk > num_experts) {
        return false;
    }
    if (expert_bias.size(0) != num_experts || rho.size(0) != num_experts || probs_out.size(0) != num_tokens
        || top_indices_out.sizes() != torch::IntArrayRef({num_tokens, topk})) {
        return false;
    }
    const bool logits_is_bf16 = (logits_01.scalar_type() == torch::kBFloat16);
    if ((!logits_is_bf16 && logits_01.scalar_type() != torch::kFloat32) || expert_bias.scalar_type() != torch::kFloat32
        || rho.scalar_type() != torch::kFloat32 || probs_out.scalar_type() != torch::kFloat32
        || top_indices_out.scalar_type() != torch::kInt32) {
        return false;
    }
    if (logits_01.stride(1) != 1 || expert_bias.stride(0) != 1 || rho.stride(0) != 1 || probs_out.stride(1) != 1
        || top_indices_out.stride(1) != 1) {
        return false;
    }
    if (num_tokens == 0) {
        return true;
    }
    c10::cuda::CUDAGuard device_guard(dev);
    const cudaStream_t   stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int            rc     = rtp_llm::launch_ernie55_router_topk_norm_rho(logits_01.data_ptr(),
                                                                expert_bias.data_ptr<float>(),
                                                                rho.data_ptr<float>(),
                                                                probs_out.data_ptr<float>(),
                                                                top_indices_out.data_ptr<int32_t>(),
                                                                num_tokens,
                                                                num_experts,
                                                                topk,
                                                                logits_01.stride(0),
                                                                probs_out.stride(0),
                                                                top_indices_out.stride(0),
                                                                logits_is_bf16,
                                                                topk_norm,
                                                                static_cast<float>(norm_eps),
                                                                stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_router_topk_norm_rho failed with CUDA error ", rc);
    return true;
}

bool ernie55_ensure_situ_lut_g(double beta) {
    if (!torch::cuda::is_available()) {
        return false;
    }
    int dev_idx = -1;
    if (cudaGetDevice(&dev_idx) != cudaSuccess || !rtp_llm::ernie55_moe_device_supported(dev_idx)) {
        return false;
    }
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int          rc     = rtp_llm::launch_ernie55_ensure_situ_lut_g(static_cast<float>(beta), stream);
    return rc == 0;
}

}  // namespace torch_ext
