#include "rtp_llm/models_py/bindings/cuda/ernie55_vha_op.h"

#include "rtp_llm/models_py/bindings/cuda/kernels/ernie55_vha_ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

namespace torch_ext {

namespace {

constexpr float kFp8E4m3Max = 448.0f;

inline bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

inline bool is_aligned_8(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0;
}

inline bool is_aligned_4(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0;
}

inline bool valid_bf16_cuda(const torch::Tensor& t) {
    return t.is_cuda() && t.scalar_type() == torch::kBFloat16;
}

}  // namespace

std::optional<std::tuple<torch::Tensor, torch::Tensor>>
ernie55_vha_inv_rope_fp8_quant(const torch::Tensor&                o,
                               const std::optional<torch::Tensor>& vha_mix,
                               const std::optional<torch::Tensor>& freqs_ri,
                               const std::optional<torch::Tensor>& pos_i32,
                               int64_t                             nope_dim,
                               int64_t                             n_groups,
                               int64_t                             q_len_per_freq,
                               double                              eps,
                               bool                                is_identity,
                               bool                                use_pos_table,
                               bool                                scale_ue8m0,
                               int64_t                             group_major_m_buf,
                               const std::optional<torch::Tensor>& out_fp8_gmk,
                               const std::optional<torch::Tensor>& out_scale_gmk) {
    if (!valid_bf16_cuda(o) || o.dim() != 3 || o.size(1) != 64 || o.stride(2) != 1) {
        return std::nullopt;
    }
    const int64_t num_tokens = o.size(0);
    const int64_t head_dim   = o.size(2);
    if (head_dim != 256 && head_dim != 512) {
        return std::nullopt;
    }
    if (n_groups <= 0 || 64 % n_groups != 0) {
        return std::nullopt;
    }
    const int64_t heads_per_group = 64 / n_groups;
    const int64_t d_per_group     = heads_per_group * head_dim;
    if (d_per_group % 512 != 0) {
        return std::nullopt;
    }
    const int dev_idx = o.device().index();
    if (!rtp_llm::ernie55_vha_device_supported(dev_idx)) {
        return std::nullopt;
    }
    if (group_major_m_buf > 0 && !scale_ue8m0) {
        return std::nullopt;
    }

    const bool has_rope = freqs_ri.has_value();
    if (has_rope) {
        if (nope_dim < 0 || nope_dim >= head_dim || (nope_dim % 2) != 0 || (nope_dim / 128) != ((head_dim - 1) / 128)) {
            return std::nullopt;
        }
        const auto& fr = *freqs_ri;
        if (!fr.is_cuda() || fr.device() != o.device() || fr.scalar_type() != torch::kFloat32 || fr.dim() != 3
            || fr.size(2) != 2 || fr.stride(2) != 1) {
            return std::nullopt;
        }
        if (use_pos_table) {
            if (!pos_i32.has_value()) {
                return std::nullopt;
            }
            const auto& pos = *pos_i32;
            if (!pos.is_cuda() || pos.device() != o.device() || pos.scalar_type() != torch::kInt32
                || !pos.is_contiguous() || pos.numel() < num_tokens) {
                return std::nullopt;
            }
        } else if (q_len_per_freq <= 0) {
            return std::nullopt;
        }
    }

    const void* mix_ptr = nullptr;
    if (!is_identity) {
        if (!vha_mix.has_value()) {
            return std::nullopt;
        }
        const auto& mix = *vha_mix;
        if (!valid_bf16_cuda(mix) || mix.device() != o.device() || mix.sizes() != torch::IntArrayRef({64, 64})
            || !mix.is_contiguous() || !is_aligned_4(mix.data_ptr())) {
            return std::nullopt;
        }
        mix_ptr = mix.data_ptr();
    }

    if (num_tokens > 0) {
        if (!is_aligned_16(o.data_ptr()) || (o.stride(0) % 8) != 0 || (o.stride(1) % 8) != 0) {
            return std::nullopt;
        }
    }

    const c10::cuda::CUDAGuard device_guard(o.device());
    const int64_t              packed_sf_k = d_per_group / 512;
    const int64_t              num_sf_k    = d_per_group / 128;
    const auto                 opts_fp8    = o.options().dtype(torch::kFloat8_e4m3fn);
    const auto                 opts_i32    = o.options().dtype(torch::kInt32);
    const auto                 opts_f32    = o.options().dtype(torch::kFloat32);

    if (group_major_m_buf > 0) {
        const int64_t min_m_buf = std::max<int64_t>(64, ((num_tokens + 63) / 64) * 64);
        if (group_major_m_buf < min_m_buf || (group_major_m_buf % 4) != 0) {
            return std::nullopt;
        }
        torch::Tensor fp8_gmk;
        torch::Tensor scale_gmk;
        if (out_fp8_gmk.has_value() && out_scale_gmk.has_value()) {
            fp8_gmk   = *out_fp8_gmk;
            scale_gmk = *out_scale_gmk;
            if (!fp8_gmk.is_cuda() || fp8_gmk.device() != o.device() || fp8_gmk.scalar_type() != torch::kFloat8_e4m3fn
                || fp8_gmk.sizes() != torch::IntArrayRef({n_groups, group_major_m_buf, d_per_group})
                || !fp8_gmk.is_contiguous() || !is_aligned_16(fp8_gmk.data_ptr())) {
                return std::nullopt;
            }
            if (!scale_gmk.is_cuda() || scale_gmk.device() != o.device() || scale_gmk.scalar_type() != torch::kInt32
                || scale_gmk.sizes() != torch::IntArrayRef({n_groups, group_major_m_buf, packed_sf_k})
                || scale_gmk.stride(0) != packed_sf_k * group_major_m_buf || scale_gmk.stride(1) != 1
                || scale_gmk.stride(2) != group_major_m_buf || !is_aligned_4(scale_gmk.data_ptr())) {
                return std::nullopt;
            }
        } else if (!out_fp8_gmk.has_value() && !out_scale_gmk.has_value()) {
            fp8_gmk            = torch::empty({n_groups, group_major_m_buf, d_per_group}, opts_fp8);
            auto scale_storage = torch::empty({n_groups * packed_sf_k * group_major_m_buf}, opts_i32);
            scale_gmk          = scale_storage.as_strided({n_groups, group_major_m_buf, packed_sf_k},
                                                          {packed_sf_k * group_major_m_buf, 1, group_major_m_buf});
        } else {
            return std::nullopt;
        }
        if (num_tokens > 0) {
            const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx);
            const int          rc     = rtp_llm::launch_ernie55_vha_inv_rope_fp8_quant(
                o.data_ptr(),
                mix_ptr,
                has_rope ? freqs_ri->data_ptr() : nullptr,
                (has_rope && use_pos_table) ? pos_i32->data_ptr() : nullptr,
                fp8_gmk.data_ptr(),
                scale_gmk.data_ptr(),
                head_dim,
                num_tokens,
                group_major_m_buf,
                q_len_per_freq,
                has_rope ? freqs_ri->size(0) : 1,
                o.stride(0),
                o.stride(1),
                has_rope ? freqs_ri->stride(0) : 0,
                has_rope ? freqs_ri->stride(1) : 0,
                fp8_gmk.stride(0),
                fp8_gmk.stride(1),
                group_major_m_buf,
                nope_dim,
                heads_per_group,
                static_cast<float>(eps),
                kFp8E4m3Max,
                has_rope,
                use_pos_table,
                is_identity,
                true,
                stream);
            TORCH_CHECK(rc == 0, "launch_ernie55_vha_inv_rope_fp8_quant failed with CUDA error ", rc);
        }
        return std::make_tuple(fp8_gmk, scale_gmk);
    }

    torch::Tensor fp8_work = torch::empty({n_groups, num_tokens, d_per_group}, opts_fp8);
    if (num_tokens == 0) {
        if (scale_ue8m0) {
            if (n_groups == 1) {
                return std::make_tuple(fp8_work.squeeze(0), torch::empty({0, packed_sf_k}, opts_i32));
            }
            return std::make_tuple(fp8_work.transpose(0, 1), torch::empty({0, n_groups, packed_sf_k}, opts_i32));
        }
        if (n_groups == 1) {
            return std::make_tuple(fp8_work.squeeze(0), torch::empty({0, num_sf_k}, opts_f32));
        }
        return std::make_tuple(fp8_work.transpose(0, 1), torch::empty({0, n_groups, num_sf_k}, opts_f32));
    }

    const int64_t tma_t = (num_tokens + 3) & ~int64_t{3};
    torch::Tensor scale_storage;
    torch::Tensor scale_out;
    if (scale_ue8m0) {
        scale_storage = torch::empty({n_groups * packed_sf_k * tma_t}, opts_i32);
        if (n_groups == 1) {
            scale_out = scale_storage.as_strided({num_tokens, packed_sf_k}, {1, tma_t});
        } else {
            scale_out = scale_storage.as_strided({num_tokens, n_groups, packed_sf_k}, {1, packed_sf_k * tma_t, tma_t});
        }
    } else {
        scale_storage = torch::empty({n_groups, num_sf_k, tma_t}, opts_f32);
        auto perm     = scale_storage.permute({2, 0, 1}).slice(0, 0, num_tokens);
        scale_out     = (n_groups == 1) ? perm.squeeze(1) : perm;
    }

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int          rc =
        rtp_llm::launch_ernie55_vha_inv_rope_fp8_quant(o.data_ptr(),
                                                       mix_ptr,
                                                       has_rope ? freqs_ri->data_ptr() : nullptr,
                                                       (has_rope && use_pos_table) ? pos_i32->data_ptr() : nullptr,
                                                       fp8_work.data_ptr(),
                                                       scale_storage.data_ptr(),
                                                       head_dim,
                                                       num_tokens,
                                                       tma_t,
                                                       q_len_per_freq,
                                                       has_rope ? freqs_ri->size(0) : 1,
                                                       o.stride(0),
                                                       o.stride(1),
                                                       has_rope ? freqs_ri->stride(0) : 0,
                                                       has_rope ? freqs_ri->stride(1) : 0,
                                                       fp8_work.stride(0),
                                                       fp8_work.stride(1),
                                                       tma_t,
                                                       nope_dim,
                                                       heads_per_group,
                                                       static_cast<float>(eps),
                                                       kFp8E4m3Max,
                                                       has_rope,
                                                       use_pos_table,
                                                       is_identity,
                                                       scale_ue8m0,
                                                       stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_vha_inv_rope_fp8_quant failed with CUDA error ", rc);

    torch::Tensor fp8_out = (n_groups == 1) ? fp8_work.squeeze(0) : fp8_work.transpose(0, 1);
    return std::make_tuple(fp8_out, scale_out);
}

std::optional<torch::Tensor> ernie55_vha_inv_rope_bf16(const torch::Tensor&                o,
                                                       const std::optional<torch::Tensor>& vha_mix,
                                                       const std::optional<torch::Tensor>& freqs_ri,
                                                       int64_t                             nope_dim,
                                                       int64_t                             q_len_per_freq,
                                                       bool                                is_identity,
                                                       const std::optional<torch::Tensor>& out) {
    if (!valid_bf16_cuda(o) || o.dim() != 3 || o.size(1) != 64 || o.stride(2) != 1) {
        return std::nullopt;
    }
    const int64_t num_tokens = o.size(0);
    const int64_t head_dim   = o.size(2);
    if (head_dim != 256 && head_dim != 512) {
        return std::nullopt;
    }
    const int dev_idx = o.device().index();
    if (!rtp_llm::ernie55_vha_device_supported(dev_idx)) {
        return std::nullopt;
    }
    const bool has_rope = freqs_ri.has_value();
    if (has_rope) {
        if (nope_dim < 0 || nope_dim >= head_dim || (nope_dim % 2) != 0 || (nope_dim / 128) != ((head_dim - 1) / 128)
            || q_len_per_freq <= 0) {
            return std::nullopt;
        }
        const auto& fr = *freqs_ri;
        if (!fr.is_cuda() || fr.device() != o.device() || fr.scalar_type() != torch::kFloat32 || fr.dim() != 3
            || fr.size(2) != 2 || fr.stride(2) != 1) {
            return std::nullopt;
        }
    }
    const void* mix_ptr = nullptr;
    if (!is_identity) {
        if (!vha_mix.has_value()) {
            return std::nullopt;
        }
        const auto& mix = *vha_mix;
        if (!valid_bf16_cuda(mix) || mix.device() != o.device() || mix.sizes() != torch::IntArrayRef({64, 64})
            || !mix.is_contiguous() || !is_aligned_4(mix.data_ptr())) {
            return std::nullopt;
        }
        mix_ptr = mix.data_ptr();
    }

    torch::Tensor out_t;
    if (out.has_value()) {
        out_t = *out;
        if (!valid_bf16_cuda(out_t) || out_t.device() != o.device() || out_t.sizes() != o.sizes()
            || out_t.stride(2) != 1) {
            return std::nullopt;
        }
    } else {
        out_t = torch::empty_like(o);
    }
    if (num_tokens == 0) {
        return out_t;
    }
    if (!is_aligned_16(o.data_ptr()) || (o.stride(0) % 8) != 0 || (o.stride(1) % 8) != 0
        || !is_aligned_16(out_t.data_ptr()) || (out_t.stride(0) % 8) != 0 || (out_t.stride(1) % 8) != 0) {
        return std::nullopt;
    }
    const c10::cuda::CUDAGuard device_guard(o.device());
    const cudaStream_t         stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int                  rc     = rtp_llm::launch_ernie55_vha_inv_rope_bf16(o.data_ptr(),
                                                             mix_ptr,
                                                             has_rope ? freqs_ri->data_ptr() : nullptr,
                                                             out_t.data_ptr(),
                                                             head_dim,
                                                             num_tokens,
                                                             q_len_per_freq,
                                                             o.stride(0),
                                                             o.stride(1),
                                                             out_t.stride(0),
                                                             out_t.stride(1),
                                                             has_rope ? freqs_ri->stride(0) : 0,
                                                             has_rope ? freqs_ri->stride(1) : 0,
                                                             nope_dim,
                                                             has_rope,
                                                             is_identity,
                                                             stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_vha_inv_rope_bf16 failed with CUDA error ", rc);
    return out_t;
}

std::optional<std::tuple<torch::Tensor, torch::Tensor>>
ernie55_vha_sigmoid_gate_mul_fp8_quant(const torch::Tensor&                o,
                                       const std::optional<torch::Tensor>& vha_mix,
                                       const torch::Tensor&                gate_raw,
                                       double                              eps,
                                       bool                                is_identity,
                                       bool                                scale_ue8m0,
                                       const std::optional<torch::Tensor>& out_fp8,
                                       const std::optional<torch::Tensor>& out_scale) {
    if (!valid_bf16_cuda(o) || o.dim() != 3 || o.size(1) != 64 || o.stride(2) != 1) {
        return std::nullopt;
    }
    const int64_t num_tokens = o.size(0);
    const int64_t head_dim   = o.size(2);
    if (head_dim != 128 && head_dim != 256 && head_dim != 512) {
        return std::nullopt;
    }
    const int64_t k_dim = 64 * head_dim;
    if (!valid_bf16_cuda(gate_raw) || gate_raw.device() != o.device() || gate_raw.dim() != 2
        || gate_raw.size(0) != num_tokens || gate_raw.size(1) != k_dim || gate_raw.stride(1) != 1) {
        return std::nullopt;
    }
    const int dev_idx = o.device().index();
    if (!rtp_llm::ernie55_vha_device_supported(dev_idx)) {
        return std::nullopt;
    }
    const void* mix_ptr = nullptr;
    if (!is_identity) {
        if (!vha_mix.has_value()) {
            return std::nullopt;
        }
        const auto& mix = *vha_mix;
        if (!valid_bf16_cuda(mix) || mix.device() != o.device() || mix.sizes() != torch::IntArrayRef({64, 64})
            || !mix.is_contiguous() || !is_aligned_4(mix.data_ptr())) {
            return std::nullopt;
        }
        mix_ptr = mix.data_ptr();
    }

    const int64_t              num_groups  = k_dim / 128;
    const int64_t              scale_packs = (num_groups + 3) / 4;
    const int64_t              aligned_m   = (num_tokens + 3) & ~int64_t{3};
    const c10::cuda::CUDAGuard device_guard(o.device());

    torch::Tensor y_fp8;
    if (out_fp8.has_value()) {
        y_fp8 = *out_fp8;
        if (!y_fp8.is_cuda() || y_fp8.device() != o.device() || y_fp8.scalar_type() != torch::kFloat8_e4m3fn
            || y_fp8.sizes() != torch::IntArrayRef({num_tokens, k_dim}) || y_fp8.stride(1) != 1) {
            return std::nullopt;
        }
    } else {
        y_fp8 = torch::empty({num_tokens, k_dim}, o.options().dtype(torch::kFloat8_e4m3fn));
    }

    torch::Tensor y_scale;
    int64_t       scale_stride_k = aligned_m;
    if (out_scale.has_value()) {
        y_scale = *out_scale;
        if (!y_scale.is_cuda() || y_scale.device() != o.device()) {
            return std::nullopt;
        }
        const int64_t expected_cols  = scale_ue8m0 ? scale_packs : num_groups;
        const auto    expected_dtype = scale_ue8m0 ? torch::kInt32 : torch::kFloat32;
        if (y_scale.scalar_type() != expected_dtype || y_scale.dim() != 2 || y_scale.size(0) != num_tokens
            || y_scale.size(1) != expected_cols) {
            return std::nullopt;
        }
        if (num_tokens > 0 && expected_cols > 0) {
            if (y_scale.stride(0) != 1 || y_scale.stride(1) != aligned_m) {
                return std::nullopt;
            }
            scale_stride_k = y_scale.stride(1);
        }
    } else {
        if (num_tokens == 0) {
            y_scale = scale_ue8m0 ? torch::empty({0, scale_packs}, o.options().dtype(torch::kInt32)) :
                                    torch::empty({0, num_groups}, o.options().dtype(torch::kFloat32));
        } else if (scale_ue8m0) {
            y_scale = torch::empty({scale_packs * aligned_m}, o.options().dtype(torch::kInt32))
                          .as_strided({num_tokens, scale_packs}, {1, aligned_m});
        } else {
            y_scale = torch::empty({num_groups * aligned_m}, o.options().dtype(torch::kFloat32))
                          .as_strided({num_tokens, num_groups}, {1, aligned_m});
        }
    }

    if (num_tokens == 0) {
        return std::make_tuple(y_fp8, y_scale);
    }
    if (!is_aligned_16(o.data_ptr()) || (o.stride(0) % 8) != 0 || (o.stride(1) % 8) != 0
        || !is_aligned_16(gate_raw.data_ptr()) || (gate_raw.stride(0) % 8) != 0 || !is_aligned_16(y_fp8.data_ptr())
        || (y_fp8.stride(0) % 16) != 0 || !is_aligned_4(y_scale.data_ptr())) {
        return std::nullopt;
    }

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int          rc     = rtp_llm::launch_ernie55_vha_sigmoid_gate_mul_fp8_quant(o.data_ptr(),
                                                                          mix_ptr,
                                                                          gate_raw.data_ptr(),
                                                                          y_fp8.data_ptr(),
                                                                          y_scale.data_ptr(),
                                                                          head_dim,
                                                                          num_tokens,
                                                                          aligned_m,
                                                                          o.stride(0),
                                                                          o.stride(1),
                                                                          gate_raw.stride(0),
                                                                          y_fp8.stride(0),
                                                                          scale_stride_k,
                                                                          static_cast<float>(eps),
                                                                          kFp8E4m3Max,
                                                                          is_identity,
                                                                          scale_ue8m0,
                                                                          stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_vha_sigmoid_gate_mul_fp8_quant failed with CUDA error ", rc);
    return std::make_tuple(y_fp8, y_scale);
}

std::optional<std::tuple<torch::Tensor, torch::Tensor>>
ernie55_sigmoid_gate_mul_fp8_quant(const torch::Tensor&                z_in,
                                   const torch::Tensor&                gate_raw,
                                   int64_t                             k_dim,
                                   int64_t                             r_dim,
                                   double                              eps,
                                   bool                                scale_ue8m0,
                                   bool                                z_is_gmr,
                                   const std::optional<torch::Tensor>& out_fp8,
                                   const std::optional<torch::Tensor>& out_scale) {
    if (!valid_bf16_cuda(z_in) || !valid_bf16_cuda(gate_raw) || gate_raw.device() != z_in.device()) {
        return std::nullopt;
    }
    if (k_dim <= 0 || (k_dim % 128) != 0 || gate_raw.dim() != 2 || gate_raw.size(1) != k_dim
        || gate_raw.stride(1) != 1) {
        return std::nullopt;
    }
    const int64_t m_rows  = gate_raw.size(0);
    const int     dev_idx = z_in.device().index();
    if (!rtp_llm::ernie55_vha_device_supported(dev_idx)) {
        return std::nullopt;
    }

    int64_t z_stride_g = 0;
    int64_t z_stride_m = 0;
    if (z_is_gmr) {
        if (z_in.dim() != 3 || z_in.stride(2) != 1 || (r_dim % 128) != 0 || z_in.size(0) * z_in.size(2) != k_dim
            || m_rows > z_in.size(1)) {
            return std::nullopt;
        }
        z_stride_g = z_in.stride(0);
        z_stride_m = z_in.stride(1);
    } else {
        if (z_in.dim() != 2 || z_in.size(0) != m_rows || z_in.size(1) != k_dim || z_in.stride(1) != 1) {
            return std::nullopt;
        }
        z_stride_m = z_in.stride(0);
    }

    const int64_t              num_groups  = k_dim / 128;
    const int64_t              scale_packs = (num_groups + 3) / 4;
    const int64_t              aligned_m   = (m_rows + 3) & ~int64_t{3};
    const c10::cuda::CUDAGuard device_guard(z_in.device());

    torch::Tensor y_fp8;
    if (out_fp8.has_value()) {
        y_fp8 = *out_fp8;
        if (!y_fp8.is_cuda() || y_fp8.device() != z_in.device() || y_fp8.scalar_type() != torch::kFloat8_e4m3fn
            || y_fp8.sizes() != torch::IntArrayRef({m_rows, k_dim}) || y_fp8.stride(1) != 1) {
            return std::nullopt;
        }
    } else {
        y_fp8 = torch::empty({m_rows, k_dim}, z_in.options().dtype(torch::kFloat8_e4m3fn));
    }

    torch::Tensor y_scale;
    int64_t       scale_stride_k = aligned_m;
    if (out_scale.has_value()) {
        y_scale = *out_scale;
        if (!y_scale.is_cuda() || y_scale.device() != z_in.device()) {
            return std::nullopt;
        }
        const int64_t expected_cols  = scale_ue8m0 ? scale_packs : num_groups;
        const auto    expected_dtype = scale_ue8m0 ? torch::kInt32 : torch::kFloat32;
        if (y_scale.scalar_type() != expected_dtype || y_scale.dim() != 2 || y_scale.size(0) != m_rows
            || y_scale.size(1) != expected_cols) {
            return std::nullopt;
        }
        if (m_rows > 0 && expected_cols > 0) {
            if (y_scale.stride(0) != 1 || y_scale.stride(1) != aligned_m) {
                return std::nullopt;
            }
            scale_stride_k = y_scale.stride(1);
        }
    } else {
        if (m_rows == 0) {
            y_scale = scale_ue8m0 ? torch::empty({0, scale_packs}, z_in.options().dtype(torch::kInt32)) :
                                    torch::empty({0, num_groups}, z_in.options().dtype(torch::kFloat32));
        } else if (scale_ue8m0) {
            y_scale = torch::empty({scale_packs * aligned_m}, z_in.options().dtype(torch::kInt32))
                          .as_strided({m_rows, scale_packs}, {1, aligned_m});
        } else {
            y_scale = torch::empty({num_groups * aligned_m}, z_in.options().dtype(torch::kFloat32))
                          .as_strided({m_rows, num_groups}, {1, aligned_m});
        }
    }

    if (m_rows == 0) {
        return std::make_tuple(y_fp8, y_scale);
    }
    if (!is_aligned_16(z_in.data_ptr()) || (z_stride_m % 8) != 0 || (z_is_gmr && (z_stride_g % 8) != 0)
        || !is_aligned_16(gate_raw.data_ptr()) || (gate_raw.stride(0) % 8) != 0 || !is_aligned_16(y_fp8.data_ptr())
        || (y_fp8.stride(0) % 16) != 0 || !is_aligned_4(y_scale.data_ptr())) {
        return std::nullopt;
    }

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int          rc     = rtp_llm::launch_ernie55_sigmoid_gate_mul_fp8_quant(z_in.data_ptr(),
                                                                      gate_raw.data_ptr(),
                                                                      y_fp8.data_ptr(),
                                                                      y_scale.data_ptr(),
                                                                      m_rows,
                                                                      aligned_m,
                                                                      z_stride_g,
                                                                      z_stride_m,
                                                                      gate_raw.stride(0),
                                                                      y_fp8.stride(0),
                                                                      scale_stride_k,
                                                                      k_dim,
                                                                      r_dim,
                                                                      static_cast<float>(eps),
                                                                      kFp8E4m3Max,
                                                                      scale_ue8m0,
                                                                      z_is_gmr,
                                                                      stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_sigmoid_gate_mul_fp8_quant failed with CUDA error ", rc);
    return std::make_tuple(y_fp8, y_scale);
}

std::optional<torch::Tensor> ernie55_sigmoid_gate_mul_bf16(const torch::Tensor&                z_2d,
                                                           const torch::Tensor&                gate_2d,
                                                           const std::optional<torch::Tensor>& out) {
    if (!valid_bf16_cuda(z_2d) || !valid_bf16_cuda(gate_2d) || gate_2d.device() != z_2d.device() || z_2d.dim() != 2
        || gate_2d.dim() != 2 || z_2d.sizes() != gate_2d.sizes() || z_2d.stride(1) != 1 || gate_2d.stride(1) != 1) {
        return std::nullopt;
    }
    const int64_t m_rows = z_2d.size(0);
    const int64_t k_dim  = z_2d.size(1);
    if ((k_dim % 8) != 0) {
        return std::nullopt;
    }
    const int dev_idx = z_2d.device().index();
    if (!rtp_llm::ernie55_vha_device_supported(dev_idx)) {
        return std::nullopt;
    }
    torch::Tensor out_t = out.has_value() ? *out : torch::empty_like(z_2d);
    if (!valid_bf16_cuda(out_t) || out_t.device() != z_2d.device() || out_t.sizes() != z_2d.sizes()
        || out_t.stride(1) != 1) {
        return std::nullopt;
    }
    if (m_rows == 0 || k_dim == 0) {
        return out_t;
    }
    if (!is_aligned_16(z_2d.data_ptr()) || (z_2d.stride(0) % 8) != 0 || !is_aligned_16(gate_2d.data_ptr())
        || (gate_2d.stride(0) % 8) != 0 || !is_aligned_16(out_t.data_ptr()) || (out_t.stride(0) % 8) != 0) {
        return std::nullopt;
    }
    const c10::cuda::CUDAGuard device_guard(z_2d.device());
    const cudaStream_t         stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int                  rc     = rtp_llm::launch_ernie55_sigmoid_gate_mul_bf16(z_2d.data_ptr(),
                                                                 gate_2d.data_ptr(),
                                                                 out_t.data_ptr(),
                                                                 m_rows,
                                                                 z_2d.stride(0),
                                                                 gate_2d.stride(0),
                                                                 out_t.stride(0),
                                                                 k_dim,
                                                                 stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_sigmoid_gate_mul_bf16 failed with CUDA error ", rc);
    return out_t;
}

std::optional<torch::Tensor> ernie55_h_q_norm_rope(const torch::Tensor& q_raw,
                                                   const torch::Tensor& pos_i32,
                                                   const torch::Tensor& freqs_ri,
                                                   double               norm_eps) {
    if (!valid_bf16_cuda(q_raw) || !pos_i32.is_cuda() || !freqs_ri.is_cuda()) {
        return std::nullopt;
    }
    if (pos_i32.device() != q_raw.device() || freqs_ri.device() != q_raw.device()) {
        return std::nullopt;
    }
    if (pos_i32.scalar_type() != torch::kInt32 || !pos_i32.is_contiguous() || freqs_ri.scalar_type() != torch::kFloat32
        || freqs_ri.dim() != 3 || freqs_ri.size(1) != 32 || freqs_ri.size(2) != 2 || freqs_ri.stride(2) != 1) {
        return std::nullopt;
    }
    int64_t num_tokens     = 0;
    int64_t q_raw_stride_t = 0;
    if (q_raw.dim() == 2) {
        if (q_raw.size(1) != 64 * 512 || q_raw.stride(1) != 1) {
            return std::nullopt;
        }
        num_tokens     = q_raw.size(0);
        q_raw_stride_t = q_raw.stride(0);
    } else if (q_raw.dim() == 3) {
        if (q_raw.size(1) != 64 || q_raw.size(2) != 512 || q_raw.stride(1) != 512 || q_raw.stride(2) != 1) {
            return std::nullopt;
        }
        num_tokens     = q_raw.size(0);
        q_raw_stride_t = q_raw.stride(0);
    } else {
        return std::nullopt;
    }
    if (pos_i32.numel() < num_tokens) {
        return std::nullopt;
    }
    const int dev_idx = q_raw.device().index();
    if (!rtp_llm::ernie55_vha_device_supported(dev_idx)) {
        return std::nullopt;
    }

    const c10::cuda::CUDAGuard device_guard(q_raw.device());
    torch::Tensor              q_rot = torch::empty({num_tokens, 64, 512}, q_raw.options());
    if (num_tokens == 0) {
        return q_rot;
    }
    if (!is_aligned_16(q_raw.data_ptr()) || (q_raw_stride_t % 8) != 0 || !is_aligned_16(q_rot.data_ptr())) {
        return std::nullopt;
    }

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int          rc     = rtp_llm::launch_ernie55_h_q_norm_rope(q_raw.data_ptr(),
                                                         pos_i32.data_ptr(),
                                                         freqs_ri.data_ptr(),
                                                         q_rot.data_ptr(),
                                                         num_tokens,
                                                         q_raw_stride_t,
                                                         q_rot.stride(0),
                                                         freqs_ri.stride(0),
                                                         freqs_ri.stride(1),
                                                         freqs_ri.size(0),
                                                         static_cast<float>(norm_eps),
                                                         stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_h_q_norm_rope failed with CUDA error ", rc);
    return q_rot;
}

bool ernie55_h_comp_pool_chunk(const torch::Tensor& req_start_q_i32,
                               const torch::Tensor& req_prefix_i32,
                               const torch::Tensor& req_seq_end_i32,
                               const torch::Tensor& state_new,
                               const torch::Tensor& comp_norm_w,
                               const torch::Tensor& freqs_ri,
                               const torch::Tensor& state_pool_f32,
                               const torch::Tensor& state_bt,
                               torch::Tensor&       hca_pool_bf16,
                               const torch::Tensor& hca_bt,
                               int64_t              batch_size,
                               int64_t              max_new_blocks,
                               int64_t              st_tpb,
                               int64_t              st_eb,
                               int64_t              st_stride_f32,
                               int64_t              hca_tpb,
                               int64_t              hca_eb,
                               int64_t              hca_stride_bf16,
                               double               norm_eps) {
    if (batch_size <= 0 || max_new_blocks <= 0) {
        return true;
    }
    if (!state_new.is_cuda()) {
        return false;
    }
    const int dev_idx = state_new.device().index();
    if (!rtp_llm::ernie55_vha_device_supported(dev_idx)) {
        return false;
    }
    const auto dev = state_new.device();
    if (!req_start_q_i32.is_cuda() || req_start_q_i32.device() != dev || !req_prefix_i32.is_cuda()
        || req_prefix_i32.device() != dev || !req_seq_end_i32.is_cuda() || req_seq_end_i32.device() != dev
        || !comp_norm_w.is_cuda() || comp_norm_w.device() != dev || !freqs_ri.is_cuda() || freqs_ri.device() != dev
        || !state_pool_f32.is_cuda() || state_pool_f32.device() != dev || !state_bt.is_cuda()
        || state_bt.device() != dev || !hca_pool_bf16.is_cuda() || hca_pool_bf16.device() != dev || !hca_bt.is_cuda()
        || hca_bt.device() != dev) {
        return false;
    }
    if (req_start_q_i32.scalar_type() != torch::kInt32 || !req_start_q_i32.is_contiguous()
        || req_start_q_i32.numel() < batch_size || req_prefix_i32.scalar_type() != torch::kInt32
        || !req_prefix_i32.is_contiguous() || req_prefix_i32.numel() < batch_size
        || req_seq_end_i32.scalar_type() != torch::kInt32 || !req_seq_end_i32.is_contiguous()
        || req_seq_end_i32.numel() < batch_size) {
        return false;
    }
    if (state_new.scalar_type() != torch::kFloat32 || state_new.dim() != 2 || state_new.size(1) < 1024
        || state_new.stride(1) != 1 || (state_new.stride(0) & 1) != 0 || !is_aligned_8(state_new.data_ptr())) {
        return false;
    }
    if (!valid_bf16_cuda(comp_norm_w) || comp_norm_w.dim() != 1 || comp_norm_w.size(0) != 512
        || !comp_norm_w.is_contiguous() || !is_aligned_4(comp_norm_w.data_ptr())) {
        return false;
    }
    if (freqs_ri.scalar_type() != torch::kFloat32 || freqs_ri.dim() != 3 || freqs_ri.size(0) <= 0
        || freqs_ri.size(1) != 32 || freqs_ri.size(2) != 2 || !freqs_ri.is_contiguous()
        || !is_aligned_8(freqs_ri.data_ptr())) {
        return false;
    }
    if (state_bt.scalar_type() != torch::kInt32 || state_bt.dim() != 2 || state_bt.size(0) < batch_size
        || (state_bt.size(1) > 1 && state_bt.stride(1) != 1)) {
        return false;
    }
    const int64_t state_mb = state_bt.size(1);
    if (state_pool_f32.scalar_type() != torch::kFloat32
        || (state_mb > 0
            && (st_tpb <= 0 || st_eb <= 0 || (st_stride_f32 & 1) != 0 || !is_aligned_8(state_pool_f32.data_ptr())))) {
        return false;
    }
    if (hca_bt.scalar_type() != torch::kInt32 || hca_bt.dim() != 2 || hca_bt.size(0) < batch_size || hca_bt.size(1) <= 0
        || (hca_bt.size(1) > 1 && hca_bt.stride(1) != 1)) {
        return false;
    }
    if (!valid_bf16_cuda(hca_pool_bf16) || hca_tpb <= 0 || hca_eb <= 0 || (hca_tpb % hca_eb) != 0
        || (hca_stride_bf16 & 1) != 0 || !is_aligned_4(hca_pool_bf16.data_ptr())) {
        return false;
    }

    const c10::cuda::CUDAGuard device_guard(dev);
    const bool                 use_2stage = (batch_size * max_new_blocks) <= 64;
    torch::Tensor              partial_buf;
    if (use_2stage) {
        partial_buf =
            torch::empty({batch_size * max_new_blocks * 8 * 3 * 512}, state_new.options().dtype(torch::kFloat32));
    }
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int          rc     = rtp_llm::launch_ernie55_h_comp_pool_chunk(req_start_q_i32.data_ptr(),
                                                             req_prefix_i32.data_ptr(),
                                                             req_seq_end_i32.data_ptr(),
                                                             state_new.data_ptr(),
                                                             comp_norm_w.data_ptr(),
                                                             freqs_ri.data_ptr(),
                                                             state_pool_f32.data_ptr(),
                                                             state_bt.data_ptr(),
                                                             hca_pool_bf16.data_ptr(),
                                                             hca_bt.data_ptr(),
                                                             use_2stage ? partial_buf.data_ptr() : nullptr,
                                                             batch_size,
                                                             max_new_blocks,
                                                             state_new.stride(0),
                                                             freqs_ri.size(0),
                                                             state_bt.stride(0),
                                                             state_mb,
                                                             st_tpb,
                                                             st_eb,
                                                             st_stride_f32,
                                                             hca_bt.stride(0),
                                                             hca_bt.size(1),
                                                             hca_tpb,
                                                             hca_eb,
                                                             hca_stride_bf16,
                                                             static_cast<float>(norm_eps),
                                                             use_2stage,
                                                             stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_h_comp_pool_chunk failed with CUDA error ", rc);
    return true;
}

bool ernie55_h_comp_pool_write(const torch::Tensor& req_prefix_i32,
                               const torch::Tensor& req_seq_end_i32,
                               const torch::Tensor& comp_norm_w,
                               const torch::Tensor& freqs_ri,
                               const torch::Tensor& state_pool_f32,
                               const torch::Tensor& state_bt,
                               torch::Tensor&       hca_pool_bf16,
                               const torch::Tensor& hca_bt,
                               int64_t              batch_size,
                               int64_t              st_tpb,
                               int64_t              st_eb,
                               int64_t              st_stride_f32,
                               int64_t              hca_tpb,
                               int64_t              hca_eb,
                               int64_t              hca_stride_bf16,
                               double               norm_eps) {
    if (batch_size <= 0) {
        return true;
    }
    if (!comp_norm_w.is_cuda()) {
        return false;
    }
    const int dev_idx = comp_norm_w.device().index();
    if (!rtp_llm::ernie55_vha_device_supported(dev_idx)) {
        return false;
    }
    const auto dev = comp_norm_w.device();
    if (!req_prefix_i32.is_cuda() || req_prefix_i32.device() != dev || !req_seq_end_i32.is_cuda()
        || req_seq_end_i32.device() != dev || !freqs_ri.is_cuda() || freqs_ri.device() != dev
        || !state_pool_f32.is_cuda() || state_pool_f32.device() != dev || !state_bt.is_cuda()
        || state_bt.device() != dev || !hca_pool_bf16.is_cuda() || hca_pool_bf16.device() != dev || !hca_bt.is_cuda()
        || hca_bt.device() != dev) {
        return false;
    }
    if (req_prefix_i32.scalar_type() != torch::kInt32 || !req_prefix_i32.is_contiguous()
        || req_prefix_i32.numel() < batch_size || req_seq_end_i32.scalar_type() != torch::kInt32
        || !req_seq_end_i32.is_contiguous() || req_seq_end_i32.numel() < batch_size) {
        return false;
    }
    if (!valid_bf16_cuda(comp_norm_w) || comp_norm_w.dim() != 1 || comp_norm_w.size(0) != 512
        || !comp_norm_w.is_contiguous() || !is_aligned_8(comp_norm_w.data_ptr())) {
        return false;
    }
    if (freqs_ri.scalar_type() != torch::kFloat32 || freqs_ri.dim() != 3 || freqs_ri.size(0) <= 0
        || freqs_ri.size(1) != 32 || freqs_ri.size(2) != 2 || !freqs_ri.is_contiguous()
        || !is_aligned_16(freqs_ri.data_ptr())) {
        return false;
    }
    if (state_bt.scalar_type() != torch::kInt32 || state_bt.dim() != 2 || state_bt.size(0) < batch_size
        || (state_bt.size(1) > 1 && state_bt.stride(1) != 1)) {
        return false;
    }
    const int64_t state_mb = state_bt.size(1);
    if (state_pool_f32.scalar_type() != torch::kFloat32
        || (state_mb > 0
            && (st_tpb <= 0 || st_eb <= 0 || (st_stride_f32 & 3) != 0 || !is_aligned_16(state_pool_f32.data_ptr())))) {
        return false;
    }
    if (hca_bt.scalar_type() != torch::kInt32 || hca_bt.dim() != 2 || hca_bt.size(0) < batch_size || hca_bt.size(1) <= 0
        || (hca_bt.size(1) > 1 && hca_bt.stride(1) != 1)) {
        return false;
    }
    if (!valid_bf16_cuda(hca_pool_bf16) || hca_tpb <= 0 || hca_eb <= 0 || (hca_tpb % hca_eb) != 0
        || (hca_stride_bf16 & 3) != 0 || !is_aligned_8(hca_pool_bf16.data_ptr())) {
        return false;
    }

    const c10::cuda::CUDAGuard device_guard(dev);
    const cudaStream_t         stream = at::cuda::getCurrentCUDAStream(dev_idx);
    const int                  rc     = rtp_llm::launch_ernie55_h_comp_pool_write(req_prefix_i32.data_ptr(),
                                                             req_seq_end_i32.data_ptr(),
                                                             comp_norm_w.data_ptr(),
                                                             freqs_ri.data_ptr(),
                                                             state_pool_f32.data_ptr(),
                                                             state_bt.data_ptr(),
                                                             hca_pool_bf16.data_ptr(),
                                                             hca_bt.data_ptr(),
                                                             batch_size,
                                                             freqs_ri.size(0),
                                                             state_bt.stride(0),
                                                             state_mb,
                                                             st_tpb,
                                                             st_eb,
                                                             st_stride_f32,
                                                             hca_bt.stride(0),
                                                             hca_bt.size(1),
                                                             hca_tpb,
                                                             hca_eb,
                                                             hca_stride_bf16,
                                                             static_cast<float>(norm_eps),
                                                             stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_h_comp_pool_write failed with CUDA error ", rc);
    return true;
}

namespace {

inline bool valid_i32_cuda(const torch::Tensor& t) {
    return t.defined() && t.is_cuda() && t.scalar_type() == torch::kInt32;
}

inline bool valid_i32_1d(const torch::Tensor& t, int64_t min_len, const c10::Device& dev) {
    return valid_i32_cuda(t) && t.device() == dev && t.dim() == 1 && t.is_contiguous() && t.numel() >= min_len;
}

inline bool valid_i32_2d(const torch::Tensor& t, int64_t min_rows, const c10::Device& dev) {
    return valid_i32_cuda(t) && t.device() == dev && t.dim() == 2 && (t.size(1) <= 1 || t.stride(1) == 1)
           && t.size(0) >= min_rows;
}

inline bool extract_bt_slots(const std::vector<std::optional<torch::Tensor>>& src_bts,
                             const std::vector<std::optional<torch::Tensor>>& dst_bts,
                             int64_t                                          min_dst_rows,
                             const c10::Device&                               dev,
                             const void*                                      src_ptrs[5],
                             void*                                            dst_ptrs[5],
                             int64_t                                          src_sb[5],
                             int64_t                                          src_mb[5],
                             int64_t                                          dst_sb[5],
                             int64_t                                          dst_mb[5]) {
    if (src_bts.size() > 5 || dst_bts.size() > 5) {
        return false;
    }
    for (int i = 0; i < 5; ++i) {
        src_ptrs[i] = nullptr;
        dst_ptrs[i] = nullptr;
        src_sb[i]   = 0;
        src_mb[i]   = 0;
        dst_sb[i]   = 0;
        dst_mb[i]   = 0;
        if (static_cast<size_t>(i) < dst_bts.size() && dst_bts[i].has_value() && dst_bts[i]->numel() > 0) {
            const auto& dt = *dst_bts[i];
            if (!valid_i32_2d(dt, min_dst_rows, dev)) {
                return false;
            }
            dst_ptrs[i] = dt.data_ptr();
            dst_sb[i]   = dt.stride(0);
            dst_mb[i]   = dt.size(1);
        }
        if (static_cast<size_t>(i) < src_bts.size() && src_bts[i].has_value() && src_bts[i]->numel() > 0) {
            const auto& st = *src_bts[i];
            if (!valid_i32_cuda(st) || st.device() != dev || st.dim() != 2 || (st.size(1) > 1 && st.stride(1) != 1)) {
                return false;
            }
            src_ptrs[i] = st.data_ptr();
            src_sb[i]   = st.stride(0);
            src_mb[i]   = st.size(1);
        }
    }
    return true;
}

}  // namespace

bool ernie55_padded_copy_2d(torch::Tensor& dst, const std::optional<torch::Tensor>& src, int64_t rows, int64_t cols) {
    if (!valid_i32_cuda(dst) || dst.dim() != 2 || (dst.size(1) > 1 && dst.stride(1) != 1)) {
        return false;
    }
    const int64_t buf_rows = dst.size(0);
    const int64_t buf_cols = dst.size(1);
    if (buf_rows <= 0 || buf_cols <= 0) {
        return true;
    }
    const auto  dev         = dst.device();
    const bool  has_src     = src.has_value() && src->defined() && src->numel() > 0 && rows > 0 && cols > 0;
    const void* src_ptr     = nullptr;
    int64_t     src_stride0 = 0;
    if (has_src) {
        const auto& st = *src;
        if (!valid_i32_cuda(st) || st.device() != dev || st.dim() != 2 || (st.size(1) > 1 && st.stride(1) != 1)
            || st.size(0) < rows || st.size(1) < cols) {
            return false;
        }
        src_ptr     = st.data_ptr();
        src_stride0 = st.stride(0);
    }
    const c10::cuda::CUDAGuard device_guard(dev);
    const cudaStream_t         stream = at::cuda::getCurrentCUDAStream(dev.index());
    const int                  rc     = rtp_llm::launch_ernie55_padded_copy_2d(
        src_ptr, dst.data_ptr(), rows, cols, buf_rows, buf_cols, src_stride0, dst.stride(0), has_src, stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_padded_copy_2d failed with CUDA error ", rc);
    return true;
}

bool ernie55_update_decode_graph_meta(const std::optional<torch::Tensor>&              lengths_dev,
                                      const std::optional<torch::Tensor>&              primary_bt,
                                      torch::Tensor&                                   positions_i32,
                                      torch::Tensor&                                   doc_ids_i32,
                                      torch::Tensor&                                   req_start_q_i32,
                                      torch::Tensor&                                   req_len_q_i32,
                                      torch::Tensor&                                   req_prefix_i32,
                                      torch::Tensor&                                   req_seq_end_i32,
                                      const std::optional<torch::Tensor>&              h_indices_i32,
                                      const std::optional<torch::Tensor>&              h_topk_len_i32,
                                      const std::optional<torch::Tensor>&              d_remote_lens_i32,
                                      const std::optional<torch::Tensor>&              d_zero_offsets_i32,
                                      const std::vector<std::optional<torch::Tensor>>& src_bts,
                                      const std::vector<std::optional<torch::Tensor>>& dst_bts,
                                      int64_t                                          batch_size,
                                      int64_t                                          src_bs,
                                      int64_t                                          q_len,
                                      int64_t                                          h_win_cap,
                                      int64_t                                          h_req_kv_stride,
                                      int64_t                                          k_h_pad64,
                                      bool                                             is_target_verify,
                                      bool                                             copy_bt,
                                      bool                                             check_primary_bt_live) {
    if (batch_size <= 0) {
        return true;
    }
    if (!valid_i32_cuda(positions_i32) || q_len <= 0) {
        return false;
    }
    const auto    dev = positions_i32.device();
    const int64_t T   = batch_size * q_len;
    if (!valid_i32_1d(positions_i32, T, dev) || !valid_i32_1d(doc_ids_i32, T, dev)
        || !valid_i32_1d(req_start_q_i32, batch_size, dev) || !valid_i32_1d(req_len_q_i32, batch_size, dev)
        || !valid_i32_1d(req_prefix_i32, batch_size, dev) || !valid_i32_1d(req_seq_end_i32, batch_size, dev)) {
        return false;
    }
    int64_t     eff_src_bs  = src_bs > 0 ? src_bs : 0;
    const void* lengths_ptr = nullptr;
    if (lengths_dev.has_value() && lengths_dev->defined() && lengths_dev->numel() > 0) {
        if (!valid_i32_cuda(*lengths_dev) || lengths_dev->device() != dev || !lengths_dev->is_contiguous()) {
            return false;
        }
        eff_src_bs  = std::min<int64_t>(eff_src_bs, lengths_dev->numel());
        lengths_ptr = lengths_dev->data_ptr();
    } else if (eff_src_bs > 0) {
        return false;
    }
    const void* prim_ptr      = nullptr;
    int64_t     prim_stride_b = 0;
    int64_t     prim_mb       = 0;
    if (primary_bt.has_value() && primary_bt->defined() && primary_bt->numel() > 0) {
        if (!valid_i32_cuda(*primary_bt) || primary_bt->device() != dev || primary_bt->dim() != 2
            || (primary_bt->size(1) > 1 && primary_bt->stride(1) != 1)) {
            return false;
        }
        eff_src_bs    = std::min<int64_t>(eff_src_bs, primary_bt->size(0));
        prim_ptr      = primary_bt->data_ptr();
        prim_stride_b = primary_bt->stride(0);
        prim_mb       = primary_bt->size(1);
    } else {
        eff_src_bs = 0;
    }
    const bool has_h      = h_indices_i32.has_value() && h_indices_i32->defined();
    void*      h_idx_ptr  = nullptr;
    void*      h_len_ptr  = nullptr;
    int64_t    h_stride_t = 0;
    if (has_h) {
        if (!h_topk_len_i32.has_value() || !valid_i32_1d(*h_topk_len_i32, T, dev) || !valid_i32_cuda(*h_indices_i32)
            || h_indices_i32->device() != dev || h_indices_i32->size(0) < T || h_indices_i32->size(-1) < k_h_pad64
            || (k_h_pad64 > 1 && h_indices_i32->stride(-1) != 1)) {
            return false;
        }
        h_idx_ptr  = h_indices_i32->data_ptr();
        h_len_ptr  = h_topk_len_i32->data_ptr();
        h_stride_t = h_indices_i32->stride(0);
    }
    const bool has_d      = d_remote_lens_i32.has_value() && d_remote_lens_i32->defined();
    void*      d_rem_ptr  = nullptr;
    void*      d_zero_ptr = nullptr;
    if (has_d) {
        if (!d_zero_offsets_i32.has_value() || !valid_i32_1d(*d_remote_lens_i32, T, dev)
            || !valid_i32_1d(*d_zero_offsets_i32, T, dev)) {
            return false;
        }
        d_rem_ptr  = d_remote_lens_i32->data_ptr();
        d_zero_ptr = d_zero_offsets_i32->data_ptr();
    }
    const void* src_ptrs[5];
    void*       dst_ptrs[5];
    int64_t     src_sb[5], src_mb[5], dst_sb[5], dst_mb[5];
    if (!extract_bt_slots(src_bts, dst_bts, batch_size, dev, src_ptrs, dst_ptrs, src_sb, src_mb, dst_sb, dst_mb)) {
        return false;
    }

    const c10::cuda::CUDAGuard device_guard(dev);
    const cudaStream_t         stream = at::cuda::getCurrentCUDAStream(dev.index());
    const int                  rc     = rtp_llm::launch_ernie55_update_decode_graph_meta(lengths_ptr,
                                                                    prim_ptr,
                                                                    prim_stride_b,
                                                                    prim_mb,
                                                                    positions_i32.data_ptr(),
                                                                    doc_ids_i32.data_ptr(),
                                                                    req_start_q_i32.data_ptr(),
                                                                    req_len_q_i32.data_ptr(),
                                                                    req_prefix_i32.data_ptr(),
                                                                    req_seq_end_i32.data_ptr(),
                                                                    h_idx_ptr,
                                                                    h_len_ptr,
                                                                    d_rem_ptr,
                                                                    d_zero_ptr,
                                                                    src_ptrs,
                                                                    dst_ptrs,
                                                                    src_sb,
                                                                    src_mb,
                                                                    dst_sb,
                                                                    dst_mb,
                                                                    batch_size,
                                                                    eff_src_bs,
                                                                    q_len,
                                                                    h_win_cap,
                                                                    h_req_kv_stride,
                                                                    h_stride_t,
                                                                    k_h_pad64,
                                                                    is_target_verify,
                                                                    copy_bt,
                                                                    check_primary_bt_live,
                                                                    has_h,
                                                                    has_d,
                                                                    stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_update_decode_graph_meta failed with CUDA error ", rc);
    return true;
}

bool ernie55_update_draft_prefill_graph_meta(const std::optional<torch::Tensor>&              prefix_lengths_dev,
                                             const std::optional<torch::Tensor>&              input_lengths_dev,
                                             const std::optional<torch::Tensor>&              primary_bt,
                                             torch::Tensor&                                   positions_i32,
                                             torch::Tensor&                                   doc_ids_i32,
                                             torch::Tensor&                                   req_start_q_i32,
                                             torch::Tensor&                                   req_len_q_i32,
                                             torch::Tensor&                                   req_prefix_i32,
                                             torch::Tensor&                                   req_seq_end_i32,
                                             const std::optional<torch::Tensor>&              d_remote_lens_i32,
                                             const std::optional<torch::Tensor>&              d_zero_offsets_i32,
                                             const std::vector<std::optional<torch::Tensor>>& src_bts,
                                             const std::vector<std::optional<torch::Tensor>>& dst_bts,
                                             int64_t                                          batch_size,
                                             int64_t                                          src_bs,
                                             int64_t                                          q_len) {
    if (batch_size <= 0) {
        return true;
    }
    if (!valid_i32_cuda(positions_i32) || q_len <= 0) {
        return false;
    }
    const auto    dev = positions_i32.device();
    const int64_t T   = batch_size * q_len;
    if (!valid_i32_1d(positions_i32, T, dev) || !valid_i32_1d(doc_ids_i32, T, dev)
        || !valid_i32_1d(req_start_q_i32, batch_size, dev) || !valid_i32_1d(req_len_q_i32, batch_size, dev)
        || !valid_i32_1d(req_prefix_i32, batch_size, dev) || !valid_i32_1d(req_seq_end_i32, batch_size + 1, dev)) {
        return false;
    }
    int64_t     eff_src_bs = src_bs > 0 ? src_bs : 0;
    const void* prefix_ptr = nullptr;
    if (prefix_lengths_dev.has_value() && prefix_lengths_dev->defined() && prefix_lengths_dev->numel() > 0) {
        if (!valid_i32_cuda(*prefix_lengths_dev) || prefix_lengths_dev->device() != dev
            || !prefix_lengths_dev->is_contiguous()) {
            return false;
        }
        eff_src_bs = std::min<int64_t>(eff_src_bs, prefix_lengths_dev->numel());
        prefix_ptr = prefix_lengths_dev->data_ptr();
    } else if (eff_src_bs > 0) {
        return false;
    }
    const void* input_ptr = nullptr;
    if (input_lengths_dev.has_value() && input_lengths_dev->defined() && input_lengths_dev->numel() > 0) {
        if (!valid_i32_cuda(*input_lengths_dev) || input_lengths_dev->device() != dev
            || !input_lengths_dev->is_contiguous()) {
            return false;
        }
        eff_src_bs = std::min<int64_t>(eff_src_bs, input_lengths_dev->numel());
        input_ptr  = input_lengths_dev->data_ptr();
    } else if (eff_src_bs > 0) {
        return false;
    }
    const void* prim_ptr      = nullptr;
    int64_t     prim_stride_b = 0;
    int64_t     prim_mb       = 0;
    if (primary_bt.has_value() && primary_bt->defined() && primary_bt->numel() > 0) {
        if (!valid_i32_cuda(*primary_bt) || primary_bt->device() != dev || primary_bt->dim() != 2
            || (primary_bt->size(1) > 1 && primary_bt->stride(1) != 1)) {
            return false;
        }
        eff_src_bs    = std::min<int64_t>(eff_src_bs, primary_bt->size(0));
        prim_ptr      = primary_bt->data_ptr();
        prim_stride_b = primary_bt->stride(0);
        prim_mb       = primary_bt->size(1);
    } else {
        eff_src_bs = 0;
    }
    const bool has_d      = d_remote_lens_i32.has_value() && d_remote_lens_i32->defined();
    void*      d_rem_ptr  = nullptr;
    void*      d_zero_ptr = nullptr;
    if (has_d) {
        if (!d_zero_offsets_i32.has_value() || !valid_i32_1d(*d_remote_lens_i32, T, dev)
            || !valid_i32_1d(*d_zero_offsets_i32, T, dev)) {
            return false;
        }
        d_rem_ptr  = d_remote_lens_i32->data_ptr();
        d_zero_ptr = d_zero_offsets_i32->data_ptr();
    }
    const void* src_ptrs[5];
    void*       dst_ptrs[5];
    int64_t     src_sb[5], src_mb[5], dst_sb[5], dst_mb[5];
    if (!extract_bt_slots(src_bts, dst_bts, batch_size + 1, dev, src_ptrs, dst_ptrs, src_sb, src_mb, dst_sb, dst_mb)) {
        return false;
    }

    const c10::cuda::CUDAGuard device_guard(dev);
    const cudaStream_t         stream = at::cuda::getCurrentCUDAStream(dev.index());
    const int                  rc     = rtp_llm::launch_ernie55_update_draft_prefill_graph_meta(prefix_ptr,
                                                                           input_ptr,
                                                                           prim_ptr,
                                                                           prim_stride_b,
                                                                           prim_mb,
                                                                           positions_i32.data_ptr(),
                                                                           doc_ids_i32.data_ptr(),
                                                                           req_start_q_i32.data_ptr(),
                                                                           req_len_q_i32.data_ptr(),
                                                                           req_prefix_i32.data_ptr(),
                                                                           req_seq_end_i32.data_ptr(),
                                                                           d_rem_ptr,
                                                                           d_zero_ptr,
                                                                           src_ptrs,
                                                                           dst_ptrs,
                                                                           src_sb,
                                                                           src_mb,
                                                                           dst_sb,
                                                                           dst_mb,
                                                                           batch_size,
                                                                           eff_src_bs,
                                                                           q_len,
                                                                           has_d,
                                                                           stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_update_draft_prefill_graph_meta failed with CUDA error ", rc);
    return true;
}

bool ernie55_h_kv_state_write(const torch::Tensor& kv_raw,
                              const torch::Tensor& kv_norm_w,
                              const torch::Tensor& comp_raw,
                              const torch::Tensor& comp_ape_f32,
                              const torch::Tensor& pos_ids,
                              const torch::Tensor& doc_ids,
                              const torch::Tensor& req_seq_end,
                              const torch::Tensor& freqs_ri,
                              torch::Tensor&       kv_rot_out,
                              torch::Tensor&       state_out,
                              torch::Tensor&       swa_pool_bf16,
                              const torch::Tensor& swa_bt,
                              torch::Tensor&       state_pool_f32,
                              const torch::Tensor& state_bt,
                              int64_t              rope_max_len,
                              int64_t              swa_tpb,
                              int64_t              swa_eb,
                              int64_t              swa_blk_stride_bf16,
                              int64_t              state_tpb,
                              int64_t              state_eb,
                              int64_t              state_blk_stride_f32,
                              double               norm_eps,
                              bool                 has_comp,
                              bool                 emit_state_out,
                              bool                 write_pools_direct) {
    auto is_16b_aligned = [](const void* ptr) -> bool {
        return (reinterpret_cast<uintptr_t>(ptr) & uintptr_t{15}) == 0;
    };
    auto is_8b_aligned = [](const void* ptr) -> bool { return (reinterpret_cast<uintptr_t>(ptr) & uintptr_t{7}) == 0; };
    if (!valid_bf16_cuda(kv_raw) || kv_raw.dim() != 2 || kv_raw.size(1) != 512 || kv_raw.stride(1) != 1
        || (kv_raw.stride(0) & 3) != 0 || !is_8b_aligned(kv_raw.data_ptr())) {
        return false;
    }
    const int64_t num_tokens = kv_raw.size(0);
    if (num_tokens == 0) {
        return true;
    }
    const auto dev = kv_raw.device();
    if (!kv_norm_w.is_cuda() || kv_norm_w.device() != dev || kv_norm_w.dim() != 1 || kv_norm_w.size(0) != 512
        || !kv_norm_w.is_contiguous() || !is_16b_aligned(kv_norm_w.data_ptr())) {
        return false;
    }
    const bool kv_norm_w_is_fp32 = (kv_norm_w.scalar_type() == torch::kFloat32);
    if (!kv_norm_w_is_fp32 && kv_norm_w.scalar_type() != torch::kBFloat16) {
        return false;
    }
    if (!pos_ids.is_cuda() || pos_ids.device() != dev || pos_ids.scalar_type() != torch::kInt32 || pos_ids.dim() != 1
        || pos_ids.size(0) < num_tokens || !pos_ids.is_contiguous()) {
        return false;
    }
    if (!freqs_ri.is_cuda() || freqs_ri.device() != dev || freqs_ri.scalar_type() != torch::kFloat32
        || rope_max_len <= 0 || freqs_ri.dim() < 2 || freqs_ri.size(0) < rope_max_len || !freqs_ri.is_contiguous()
        || !is_16b_aligned(freqs_ri.data_ptr())) {
        return false;
    }
    const int64_t freqs_s0 = freqs_ri.stride(0);
    if ((freqs_s0 & 3) != 0 || freqs_s0 < 64) {
        return false;
    }
    if (!valid_bf16_cuda(kv_rot_out) || kv_rot_out.device() != dev || kv_rot_out.dim() != 2
        || kv_rot_out.size(0) < num_tokens || kv_rot_out.size(1) != 512 || kv_rot_out.stride(1) != 1
        || (kv_rot_out.stride(0) & 3) != 0 || !is_8b_aligned(kv_rot_out.data_ptr())) {
        return false;
    }

    bool    comp_raw_is_fp32 = false;
    int64_t comp_raw_s0      = 0;
    if (has_comp) {
        if (!comp_raw.is_cuda() || comp_raw.device() != dev || comp_raw.dim() != 2 || comp_raw.size(0) < num_tokens
            || comp_raw.size(1) != 1024 || comp_raw.stride(1) != 1) {
            return false;
        }
        comp_raw_is_fp32 = (comp_raw.scalar_type() == torch::kFloat32);
        if (!comp_raw_is_fp32 && comp_raw.scalar_type() != torch::kBFloat16) {
            return false;
        }
        comp_raw_s0 = comp_raw.stride(0);
        if (comp_raw_is_fp32 ? ((comp_raw_s0 & 3) != 0 || !is_16b_aligned(comp_raw.data_ptr())) :
                               ((comp_raw_s0 & 3) != 0 || !is_8b_aligned(comp_raw.data_ptr()))) {
            return false;
        }
        if (!comp_ape_f32.is_cuda() || comp_ape_f32.device() != dev || comp_ape_f32.scalar_type() != torch::kFloat32
            || comp_ape_f32.dim() != 2 || comp_ape_f32.size(0) < 128 || comp_ape_f32.size(1) != 512
            || !comp_ape_f32.is_contiguous() || !is_16b_aligned(comp_ape_f32.data_ptr())) {
            return false;
        }
    }

    int64_t state_out_s0 = 0;
    if (has_comp && emit_state_out) {
        if (!state_out.is_cuda() || state_out.device() != dev || state_out.scalar_type() != torch::kFloat32
            || state_out.dim() != 2 || state_out.size(0) < num_tokens || state_out.size(1) != 1024
            || state_out.stride(1) != 1 || (state_out.stride(0) & 3) != 0 || !is_16b_aligned(state_out.data_ptr())) {
            return false;
        }
        state_out_s0 = state_out.stride(0);
    }

    auto valid_pool =
        [&](const torch::Tensor& t, int64_t width, int64_t eb, int64_t blk_stride, int64_t s0_align_mask) -> bool {
        if (!t.is_cuda() || t.device() != dev || blk_stride < eb * width || !is_16b_aligned(t.data_ptr())) {
            return false;
        }
        if (t.dim() == 2) {
            if (t.stride(1) != 1 || (t.stride(0) & s0_align_mask) != 0) {
                return false;
            }
            const bool paged_2d = t.size(0) > 0 && t.size(1) >= eb * width && t.stride(0) == blk_stride;
            const bool flat_2d =
                t.size(0) >= eb && t.size(1) == width && t.stride(0) == width && blk_stride == eb * width;
            return paged_2d || flat_2d;
        }
        if (t.dim() == 3) {
            return t.size(0) > 0 && t.size(1) >= eb && t.size(2) == width && t.stride(2) == 1 && t.stride(1) == width
                   && t.stride(0) == blk_stride && (t.stride(0) & s0_align_mask) == 0;
        }
        return false;
    };
    int64_t num_docs  = 0;
    int64_t swa_bt_s0 = 0;
    int64_t swa_mb    = 0;
    int64_t st_bt_s0  = 0;
    int64_t st_mb     = 0;
    if (write_pools_direct) {
        if (!doc_ids.is_cuda() || doc_ids.device() != dev || doc_ids.scalar_type() != torch::kInt32
            || doc_ids.dim() != 1 || doc_ids.size(0) < num_tokens || !doc_ids.is_contiguous()) {
            return false;
        }
        if (!req_seq_end.is_cuda() || req_seq_end.device() != dev || req_seq_end.scalar_type() != torch::kInt32
            || req_seq_end.dim() != 1 || !req_seq_end.is_contiguous()) {
            return false;
        }
        if (swa_tpb <= 0 || swa_eb <= 0 || (swa_blk_stride_bf16 & 7) != 0
            || !valid_pool(swa_pool_bf16, 512, swa_eb, swa_blk_stride_bf16, 7)
            || swa_pool_bf16.scalar_type() != torch::kBFloat16) {
            return false;
        }
        if (!swa_bt.is_cuda() || swa_bt.device() != dev || swa_bt.scalar_type() != torch::kInt32 || swa_bt.dim() != 2
            || swa_bt.stride(1) != 1 || swa_bt.size(0) < req_seq_end.size(0)) {
            return false;
        }
        num_docs  = req_seq_end.size(0);
        swa_bt_s0 = swa_bt.stride(0);
        swa_mb    = swa_bt.size(1);

        if (has_comp) {
            if (!state_bt.is_cuda() || state_bt.device() != dev || state_bt.scalar_type() != torch::kInt32
                || state_bt.dim() != 2 || state_bt.stride(1) != 1 || state_bt.size(0) < num_docs) {
                return false;
            }
            st_mb    = state_bt.size(1);
            st_bt_s0 = state_bt.stride(0);
            if (st_mb > 0) {
                if (state_tpb <= 0 || state_eb <= 0 || (state_blk_stride_f32 & 3) != 0
                    || !valid_pool(state_pool_f32, 1024, state_eb, state_blk_stride_f32, 3)
                    || state_pool_f32.scalar_type() != torch::kFloat32) {
                    return false;
                }
            }
        }
        if (num_docs <= 0) {
            return false;
        }
    }

    const c10::cuda::CUDAGuard device_guard(dev);
    const cudaStream_t         stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    const int                  rc     = rtp_llm::launch_ernie55_h_kv_state_write(
        kv_raw.data_ptr(),
        kv_norm_w.data_ptr(),
        has_comp ? comp_raw.data_ptr() : nullptr,
        has_comp ? comp_ape_f32.data_ptr() : nullptr,
        pos_ids.data_ptr<int>(),
        write_pools_direct ? doc_ids.data_ptr<int>() : nullptr,
        write_pools_direct ? req_seq_end.data_ptr<int>() : nullptr,
        freqs_ri.data_ptr<float>(),
        kv_rot_out.data_ptr(),
        (has_comp && emit_state_out) ? state_out.data_ptr<float>() : nullptr,
        write_pools_direct ? swa_pool_bf16.data_ptr() : nullptr,
        write_pools_direct ? swa_bt.data_ptr<int>() : nullptr,
        (write_pools_direct && has_comp && st_mb > 0) ? state_pool_f32.data_ptr<float>() : nullptr,
        (write_pools_direct && has_comp) ? state_bt.data_ptr<int>() : nullptr,
        static_cast<int>(num_tokens),
        static_cast<int>(num_docs),
        kv_raw.stride(0),
        comp_raw_s0,
        kv_rot_out.stride(0),
        state_out_s0,
        freqs_s0,
        static_cast<int>(rope_max_len),
        swa_bt_s0,
        static_cast<int>(swa_mb),
        static_cast<int>(swa_tpb),
        static_cast<int>(swa_eb),
        swa_blk_stride_bf16,
        st_bt_s0,
        static_cast<int>(st_mb),
        static_cast<int>(state_tpb),
        static_cast<int>(state_eb),
        state_blk_stride_f32,
        static_cast<float>(norm_eps),
        kv_norm_w_is_fp32,
        comp_raw_is_fp32,
        has_comp,
        emit_state_out,
        write_pools_direct,
        stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_h_kv_state_write failed with CUDA error ", rc);
    return true;
}

bool ernie55_h_kv_gather(const torch::Tensor& swa_pool_bf16,
                         const torch::Tensor& swa_bt,
                         const torch::Tensor& hca_pool_bf16,
                         const torch::Tensor& hca_bt,
                         const torch::Tensor& kv_write_src,
                         const torch::Tensor& req_start_q,
                         const torch::Tensor& req_len_q,
                         const torch::Tensor& req_prefix,
                         const torch::Tensor& req_seq_end,
                         const torch::Tensor& req_h_tok_base,
                         const torch::Tensor& req_h_blk_base,
                         torch::Tensor&       kv_tbl,
                         int64_t              batch_size,
                         int64_t              max_rows,
                         int64_t              swa_tpb,
                         int64_t              swa_eb,
                         int64_t              swa_blk_stride_bf16,
                         int64_t              hca_tpb,
                         int64_t              hca_eb,
                         int64_t              hca_blk_stride_bf16,
                         int64_t              h_win_cap,
                         int64_t              h_req_kv_stride,
                         bool                 has_comp,
                         bool                 is_fixed_stride) {
    if (batch_size <= 0 || max_rows <= 0) {
        return true;
    }
    if (batch_size > 65535) {
        return false;
    }
    auto is_16b_aligned = [](const void* ptr) -> bool {
        return (reinterpret_cast<uintptr_t>(ptr) & uintptr_t{15}) == 0;
    };
    const auto dev = kv_tbl.device();
    const bool tbl_dim_ok =
        (kv_tbl.dim() == 2 && kv_tbl.size(1) == 512 && kv_tbl.stride(1) == 1)
        || (kv_tbl.dim() == 3 && kv_tbl.size(1) == 1 && kv_tbl.size(2) == 512 && kv_tbl.stride(2) == 1);
    if (!valid_bf16_cuda(kv_tbl) || !tbl_dim_ok || kv_tbl.stride(0) < 512 || (kv_tbl.stride(0) & 7) != 0
        || !is_16b_aligned(kv_tbl.data_ptr())) {
        return false;
    }
    if (!valid_bf16_cuda(kv_write_src) || kv_write_src.device() != dev || kv_write_src.dim() != 2
        || kv_write_src.size(1) != 512 || kv_write_src.stride(1) != 1 || (kv_write_src.stride(0) & 7) != 0
        || !is_16b_aligned(kv_write_src.data_ptr())) {
        return false;
    }
    auto valid_bf16_pool = [&](const torch::Tensor& t, int64_t eb, int64_t blk_stride) -> bool {
        if (!t.is_cuda() || t.device() != dev || t.scalar_type() != torch::kBFloat16 || blk_stride < eb * 512
            || !is_16b_aligned(t.data_ptr())) {
            return false;
        }
        if (t.dim() == 2) {
            if (t.stride(1) != 1 || (t.stride(0) & 7) != 0) {
                return false;
            }
            const bool paged_2d = t.size(0) > 0 && t.size(1) >= eb * 512 && t.stride(0) == blk_stride;
            const bool flat_2d  = t.size(0) >= eb && t.size(1) == 512 && t.stride(0) == 512 && blk_stride == eb * 512;
            return paged_2d || flat_2d;
        }
        if (t.dim() == 3) {
            return t.size(0) > 0 && t.size(1) >= eb && t.size(2) == 512 && t.stride(2) == 1 && t.stride(1) == 512
                   && t.stride(0) == blk_stride && (t.stride(0) & 7) == 0;
        }
        return false;
    };
    if (swa_tpb <= 0 || swa_eb <= 0 || (swa_blk_stride_bf16 & 7) != 0
        || !valid_bf16_pool(swa_pool_bf16, swa_eb, swa_blk_stride_bf16)) {
        return false;
    }
    if (!swa_bt.is_cuda() || swa_bt.device() != dev || swa_bt.scalar_type() != torch::kInt32 || swa_bt.dim() != 2
        || swa_bt.size(0) < batch_size || swa_bt.stride(1) != 1) {
        return false;
    }
    auto valid_req_i32 = [&](const torch::Tensor& t) -> bool {
        return t.is_cuda() && t.device() == dev && t.scalar_type() == torch::kInt32 && t.dim() == 1
               && t.size(0) >= batch_size && t.is_contiguous();
    };
    if (!valid_req_i32(req_start_q) || !valid_req_i32(req_len_q) || !valid_req_i32(req_prefix)
        || !valid_req_i32(req_seq_end)) {
        return false;
    }
    if (!is_fixed_stride && (!valid_req_i32(req_h_tok_base) || !valid_req_i32(req_h_blk_base))) {
        return false;
    }
    int64_t hca_bt_s0 = 0;
    int64_t hca_mb    = 0;
    if (has_comp) {
        if (hca_tpb <= 0 || hca_eb <= 0 || (hca_tpb % hca_eb) != 0 || (hca_blk_stride_bf16 & 7) != 0
            || !valid_bf16_pool(hca_pool_bf16, hca_eb, hca_blk_stride_bf16)) {
            return false;
        }
        if (!hca_bt.is_cuda() || hca_bt.device() != dev || hca_bt.scalar_type() != torch::kInt32 || hca_bt.dim() != 2
            || hca_bt.size(0) < batch_size || hca_bt.stride(1) != 1) {
            return false;
        }
        hca_bt_s0 = hca_bt.stride(0);
        hca_mb    = hca_bt.size(1);
    }

    const c10::cuda::CUDAGuard device_guard(dev);
    const cudaStream_t         stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    const int                  rc     = rtp_llm::launch_ernie55_h_kv_gather(swa_pool_bf16.data_ptr(),
                                                       swa_bt.data_ptr<int>(),
                                                       has_comp ? hca_pool_bf16.data_ptr() : nullptr,
                                                       has_comp ? hca_bt.data_ptr<int>() : nullptr,
                                                       kv_write_src.data_ptr(),
                                                       req_start_q.data_ptr<int>(),
                                                       req_len_q.data_ptr<int>(),
                                                       req_prefix.data_ptr<int>(),
                                                       req_seq_end.data_ptr<int>(),
                                                       is_fixed_stride ? nullptr : req_h_tok_base.data_ptr<int>(),
                                                       is_fixed_stride ? nullptr : req_h_blk_base.data_ptr<int>(),
                                                       kv_tbl.data_ptr(),
                                                       static_cast<int>(batch_size),
                                                       static_cast<int>(max_rows),
                                                       kv_write_src.stride(0),
                                                       kv_tbl.stride(0),
                                                       swa_bt.stride(0),
                                                       static_cast<int>(swa_bt.size(1)),
                                                       static_cast<int>(swa_tpb),
                                                       static_cast<int>(swa_eb),
                                                       swa_blk_stride_bf16,
                                                       hca_bt_s0,
                                                       static_cast<int>(hca_mb),
                                                       static_cast<int>(hca_tpb),
                                                       static_cast<int>(hca_eb),
                                                       hca_blk_stride_bf16,
                                                       static_cast<int>(h_win_cap),
                                                       static_cast<int>(h_req_kv_stride),
                                                       has_comp,
                                                       is_fixed_stride,
                                                       stream);
    TORCH_CHECK(rc == 0, "launch_ernie55_h_kv_gather failed with CUDA error ", rc);
    return true;
}

}  // namespace torch_ext
