#include "rtp_llm/models_py/bindings/cuda/kernels/fused_rope_fp8_kvcache_internal.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace rtp_llm {
namespace {

using fused_rope_fp8_detail::FusedRopeFp8Params;
using fused_rope_fp8_detail::InvFreqTableF2;
using fused_rope_fp8_detail::kInvTwoPi;
using fused_rope_fp8_detail::kMaxFreqPairs;
using fused_rope_fp8_detail::launch_fused_rope_fp8_bf16_nonorm;
using fused_rope_fp8_detail::launch_fused_rope_fp8_bf16_norm;
using fused_rope_fp8_detail::launch_fused_rope_fp8_fp16_nonorm;
using fused_rope_fp8_detail::launch_fused_rope_fp8_fp16_norm;

InvFreqTableF2 buildInvFreqTable(int rope_dim, double rope_base, double rope_scale) {
    struct CachedEntry {
        int            rope_dim   = -1;
        double         rope_base  = 0.0;
        double         rope_scale = 0.0;
        InvFreqTableF2 table{};
    };
    thread_local CachedEntry cache;
    if (cache.rope_dim == rope_dim && cache.rope_base == rope_base && cache.rope_scale == rope_scale) {
        return cache.table;
    }
    InvFreqTableF2 tbl{};
    const int      limit = std::min(rope_dim >> 1, kMaxFreqPairs);
    for (int p = 0; p < limit; ++p) {
        const double v =
            pow(rope_base, -2.0 * static_cast<double>(p) / static_cast<double>(rope_dim)) / rope_scale * kInvTwoPi;
        tbl.hi[p] = static_cast<float>(v);
        tbl.lo[p] = static_cast<float>(v - static_cast<double>(tbl.hi[p]));
    }
    cache = {rope_dim, rope_base, rope_scale, tbl};
    return tbl;
}

torch::Tensor fused_rope_fp8_kvcache_impl(
    const torch::Tensor& qkv, const torch::Tensor& kv_cache, const torch::Tensor& block_tables,
    const c10::optional<torch::Tensor>& seq_lens, const c10::optional<torch::Tensor>& cu_seqlens,
    const c10::optional<torch::Tensor>& position_ids, const c10::optional<torch::Tensor>& rope_cache,
    const c10::optional<torch::Tensor>& q_ln_gamma, const c10::optional<torch::Tensor>& k_ln_gamma,
    double qk_norm_eps, bool qk_norm_plus_one, int64_t head_num, int64_t kv_head_num, int64_t head_dim,
    int64_t page_size, bool is_prefill, int64_t uniform_q_len, int64_t rope_style, int64_t rope_dim,
    double rope_base, double rope_scale, int64_t rope_offset, int64_t rope_index_factor, int64_t rope_mrope_dim1,
    int64_t rope_mrope_dim2, int64_t rope_mrope_dim3, bool mrope_interleaved) {
    TORCH_CHECK(!qk_norm_plus_one, "fused_rope_qk_rmsnorm_fp8_kvcache: qk_norm_plus_one=true is not supported");
    TORCH_CHECK(qkv.is_cuda() && kv_cache.is_cuda() && block_tables.is_cuda() && qkv.dim() == 2 && qkv.stride(1) == 1
                    && head_dim > 0 && (head_dim % 2) == 0 && rope_dim >= 0 && rope_dim <= head_dim
                    && (rope_dim % 2) == 0 && qkv.size(1) >= (head_num + 2 * kv_head_num) * head_dim
                    && kv_cache.scalar_type() == torch::kFloat8_e4m3fn && kv_cache.dim() == 5
                    && kv_cache.stride(4) == 1 && kv_cache.size(1) == 2 && kv_cache.size(2) == kv_head_num
                    && kv_cache.size(3) == page_size && kv_cache.size(4) == head_dim
                    && block_tables.scalar_type() == torch::kInt32 && block_tables.dim() == 2
                    && block_tables.stride(1) == 1 && page_size > 0 && rope_scale > 0.0,
                "fused_rope_fp8_kvcache: invalid inputs or tensor shapes");

    const bool has_q_norm = q_ln_gamma.has_value() && q_ln_gamma->defined() && q_ln_gamma->numel() > 0;
    const bool has_k_norm = k_ln_gamma.has_value() && k_ln_gamma->defined() && k_ln_gamma->numel() > 0;
    TORCH_CHECK(has_q_norm == has_k_norm, "fused_rope_qk_rmsnorm_fp8_kvcache requires both q_ln_gamma and k_ln_gamma");
    if (has_q_norm) {
        TORCH_CHECK(q_ln_gamma->is_cuda() && k_ln_gamma->is_cuda() && q_ln_gamma->device() == qkv.device()
                        && k_ln_gamma->device() == qkv.device() && q_ln_gamma->scalar_type() == qkv.scalar_type()
                        && k_ln_gamma->scalar_type() == qkv.scalar_type() && q_ln_gamma->dim() == 1
                        && q_ln_gamma->size(0) == head_dim && q_ln_gamma->stride(0) == 1 && k_ln_gamma->dim() == 1
                        && k_ln_gamma->size(0) == head_dim && k_ln_gamma->stride(0) == 1,
                    "fused_rope_qk_rmsnorm_fp8_kvcache: invalid q_ln_gamma/k_ln_gamma");
    }

    const int64_t total_tokens = qkv.size(0);
    auto          q_out = torch::empty({total_tokens, head_num, head_dim}, qkv.options().dtype(torch::kFloat8_e4m3fn));
    if (total_tokens == 0 || block_tables.size(0) == 0) return q_out;

    auto opt_i32_ptr = [&](const c10::optional<torch::Tensor>& t, bool req, int64_t exp_len) -> const int32_t* {
        if (!t.has_value() || !t->defined() || (t->numel() == 0 && !req)) {
            TORCH_CHECK(!req, "fused_rope_fp8_kvcache: missing required int32 metadata tensor");
            return nullptr;
        }
        TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kInt32 && t->is_contiguous()
                        && (exp_len < 0 || t->numel() == exp_len),
                    "fused_rope_fp8_kvcache: invalid int32 metadata tensor");
        return t->data_ptr<int32_t>();
    };
    const int32_t* seq_lens_ptr     = opt_i32_ptr(seq_lens, false, -1);
    const int32_t* cu_seqlens_ptr   = (is_prefill && uniform_q_len <= 0)
                                          ? opt_i32_ptr(cu_seqlens, true, block_tables.size(0) + 1)
                                          : nullptr;
    const int32_t* position_ids_ptr = opt_i32_ptr(position_ids, false, -1);
    const float*   rope_cache_ptr   = nullptr;
    int64_t        rope_cache_len   = 0;
    if (rope_cache.has_value() && rope_cache->defined() && rope_cache->numel() > 0) {
        TORCH_CHECK(rope_cache->is_cuda() && rope_cache->scalar_type() == torch::kFloat32 && rope_cache->dim() == 2
                        && rope_cache->is_contiguous() && rope_cache->size(1) == rope_dim,
                    "fused_rope_fp8_kvcache: invalid rope_cache");
        rope_cache_ptr = rope_cache->data_ptr<float>();
        rope_cache_len = rope_cache->size(0);
    }

    const at::cuda::CUDAGuard device_guard(qkv.device());
    cudaStream_t               stream        = at::cuda::getCurrentCUDAStream();
    const void*                q_gamma_raw   = has_q_norm ? q_ln_gamma->data_ptr() : nullptr;
    const void*                k_gamma_raw   = has_q_norm ? k_ln_gamma->data_ptr() : nullptr;
    const InvFreqTableF2       freq_tbl      = buildInvFreqTable(static_cast<int>(rope_dim), rope_base, rope_scale);
    const bool                 gamma_aligned = (!has_q_norm)
                               || (((reinterpret_cast<uintptr_t>(q_gamma_raw) & 15) == 0)
                                   && ((reinterpret_cast<uintptr_t>(k_gamma_raw) & 15) == 0));
    const bool can_vec8 =
        gamma_aligned && ((head_dim & 7) == 0) && ((rope_dim & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(qkv.data_ptr()) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(q_out.data_ptr()) & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) & 7) == 0) && ((qkv.stride(0) & 7) == 0)
        && ((q_out.stride(0) & 7) == 0) && ((kv_cache.stride(0) & 7) == 0) && ((kv_cache.stride(1) & 7) == 0)
        && ((kv_cache.stride(2) & 7) == 0) && ((kv_cache.stride(3) & 7) == 0);

    TORCH_CHECK(qkv.scalar_type() == torch::kBFloat16 || qkv.scalar_type() == torch::kHalf,
                "fused_rope_fp8_kvcache supports only BFloat16 and Float16 QKV");
    auto dispatch_scalar = [&](auto scalar_tag) {
        using scalar_t = decltype(scalar_tag);
        FusedRopeFp8Params<scalar_t> p{
            reinterpret_cast<const scalar_t*>(qkv.data_ptr()), reinterpret_cast<__nv_fp8_e4m3*>(q_out.data_ptr()),
            reinterpret_cast<__nv_fp8_e4m3*>(kv_cache.data_ptr()), block_tables.data_ptr<int32_t>(), seq_lens_ptr,
            cu_seqlens_ptr, position_ids_ptr, rope_cache_ptr,
            has_q_norm ? reinterpret_cast<const scalar_t*>(q_gamma_raw) : nullptr,
            has_q_norm ? reinterpret_cast<const scalar_t*>(k_gamma_raw) : nullptr, freq_tbl, rope_cache_len,
            total_tokens, qkv.stride(0), q_out.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
            kv_cache.stride(3), block_tables.stride(0), kv_cache.size(0), uniform_q_len, rope_offset, rope_base,
            rope_scale, static_cast<int>(block_tables.size(0)), static_cast<int>(block_tables.size(1)),
            static_cast<int>(head_num), static_cast<int>(kv_head_num), static_cast<int>(head_dim),
            static_cast<int>(page_size), static_cast<int>(rope_style), static_cast<int>(rope_dim),
            static_cast<int>(rope_index_factor), static_cast<int>(rope_mrope_dim1), static_cast<int>(rope_mrope_dim2),
            static_cast<int>(rope_mrope_dim3), has_q_norm ? static_cast<float>(qk_norm_eps) : 0.0f, is_prefill,
            mrope_interleaved};
        if constexpr (std::is_same_v<scalar_t, __nv_bfloat16>) {
            has_q_norm ? launch_fused_rope_fp8_bf16_norm(p, can_vec8, stream)
                       : launch_fused_rope_fp8_bf16_nonorm(p, can_vec8, stream);
        } else {
            has_q_norm ? launch_fused_rope_fp8_fp16_norm(p, can_vec8, stream)
                       : launch_fused_rope_fp8_fp16_nonorm(p, can_vec8, stream);
        }
    };
    (qkv.scalar_type() == torch::kBFloat16) ? dispatch_scalar(__nv_bfloat16{}) : dispatch_scalar(__half{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return q_out;
}

}  // namespace

torch::Tensor fused_rope_fp8_kvcache(const torch::Tensor& qkv, const torch::Tensor& kv_cache,
    const torch::Tensor& block_tables, const c10::optional<torch::Tensor>& seq_lens,
    const c10::optional<torch::Tensor>& cu_seqlens, const c10::optional<torch::Tensor>& position_ids,
    const c10::optional<torch::Tensor>& rope_cache, int64_t head_num, int64_t kv_head_num, int64_t head_dim,
    int64_t page_size, bool is_prefill, int64_t uniform_q_len, int64_t rope_style, int64_t rope_dim,
    double rope_base, double rope_scale, int64_t rope_offset, int64_t rope_index_factor, int64_t rope_mrope_dim1,
    int64_t rope_mrope_dim2, int64_t rope_mrope_dim3, bool mrope_interleaved) {
    return fused_rope_fp8_kvcache_impl(qkv, kv_cache, block_tables, seq_lens, cu_seqlens, position_ids, rope_cache,
                                       c10::nullopt, c10::nullopt, 1e-6, false, head_num, kv_head_num, head_dim,
                                       page_size, is_prefill, uniform_q_len, rope_style, rope_dim, rope_base,
                                       rope_scale, rope_offset, rope_index_factor, rope_mrope_dim1, rope_mrope_dim2,
                                       rope_mrope_dim3, mrope_interleaved);
}

torch::Tensor fused_rope_qk_rmsnorm_fp8_kvcache(const torch::Tensor& qkv, const torch::Tensor& kv_cache,
    const torch::Tensor& block_tables, const c10::optional<torch::Tensor>& seq_lens,
    const c10::optional<torch::Tensor>& cu_seqlens, const c10::optional<torch::Tensor>& position_ids,
    const c10::optional<torch::Tensor>& rope_cache, const c10::optional<torch::Tensor>& q_ln_gamma,
    const c10::optional<torch::Tensor>& k_ln_gamma, double qk_norm_eps, bool qk_norm_plus_one, int64_t head_num,
    int64_t kv_head_num, int64_t head_dim, int64_t page_size, bool is_prefill, int64_t uniform_q_len,
    int64_t rope_style, int64_t rope_dim, double rope_base, double rope_scale, int64_t rope_offset,
    int64_t rope_index_factor, int64_t rope_mrope_dim1, int64_t rope_mrope_dim2, int64_t rope_mrope_dim3,
    bool mrope_interleaved) {
    return fused_rope_fp8_kvcache_impl(qkv, kv_cache, block_tables, seq_lens, cu_seqlens, position_ids, rope_cache,
                                       q_ln_gamma, k_ln_gamma, qk_norm_eps, qk_norm_plus_one, head_num, kv_head_num,
                                       head_dim, page_size, is_prefill, uniform_q_len, rope_style, rope_dim, rope_base,
                                       rope_scale, rope_offset, rope_index_factor, rope_mrope_dim1, rope_mrope_dim2,
                                       rope_mrope_dim3, mrope_interleaved);
}

}  // namespace rtp_llm
