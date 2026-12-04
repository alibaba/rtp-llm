#include "rtp_llm/models_py/bindings/cuda/kernels/fp8_splitk_utils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "rtp_llm/models_py/bindings/cuda/kernels/util.h"

namespace rtp_llm {
namespace {

template<bool ALIGNED>
__global__ void splitk_repack_ue8m0_scales_kernel(const uint32_t* __restrict__ in_s, uint32_t* __restrict__ out_backing,
                                                  int64_t M, int64_t aligned_M_in, int64_t aligned_M_out,
                                                  int split_k, int g_slice, int k_packed_slice) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(split_k) * k_packed_slice * M) return;
    const int64_t m = idx % M, rem = idx / M;
    const int p = static_cast<int>(rem % k_packed_slice), s = static_cast<int>(rem / k_packed_slice);
    uint32_t packed = 0;
    if constexpr (ALIGNED) {
        packed = in_s[static_cast<int64_t>((s * (g_slice >> 2)) + p) * aligned_M_in + m];
    } else {
        const int g_base = s * g_slice + p * 4, nbytes = min(4, g_slice - p * 4), col0 = g_base >> 2, off0 = g_base & 3;
        const uint32_t w0 = in_s[int64_t(col0) * aligned_M_in + m];
        const uint32_t w1 = (off0 + nbytes > 4) ? in_s[int64_t(col0 + 1) * aligned_M_in + m] : 0;
#pragma unroll
        for (int b = 0; b < 4; ++b)
            if (b < nbytes) { const int pos = off0 + b; packed |= ((((pos < 4 ? w0 : w1) >> ((pos & 3) * 8)) & 0xFFu) << (b * 8)); }
    }
    out_backing[(static_cast<int64_t>(s) * k_packed_slice + p) * aligned_M_out + m] = packed;
}

template<bool VEC8>
__global__ void splitk_bf16_reduce_kernel(const __nv_bfloat16* __restrict__ partials, const __nv_bfloat16* __restrict__ bias,
                                          __nv_bfloat16* __restrict__ out, int64_t M, int S, int64_t N,
                                          int64_t stride_p_m, int64_t stride_p_s, int64_t stride_out_m) {
    const int64_t m = blockIdx.y, col = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * (VEC8 ? 8 : 1);
    if (m >= M || col >= N) return;
    const __nv_bfloat16* m_base = partials + m * stride_p_m + col;
    if constexpr (VEC8) {
        float2 acc[4]{};
        auto accum_i4 = [&](const int4 v) {
            __nv_bfloat162 b2[4]; std::memcpy(b2, &v, sizeof(b2));
#pragma unroll
            for (int p = 0; p < 4; ++p) { const float2 f2 = __bfloat1622float2(b2[p]); acc[p].x += f2.x; acc[p].y += f2.y; }
        };
        for (int s = 0; s < S; ++s) accum_i4(*reinterpret_cast<const int4*>(m_base + static_cast<int64_t>(s) * stride_p_s));
        if (bias) accum_i4(*reinterpret_cast<const int4*>(bias + col));
        __nv_bfloat162 out_b2[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) out_b2[p] = __float22bfloat162_rn(acc[p]);
        int4 out_i4; std::memcpy(&out_i4, out_b2, sizeof(out_i4));
        *reinterpret_cast<int4*>(out + m * stride_out_m + col) = out_i4;
    } else {
        float acc = bias ? __bfloat162float(bias[col]) : 0.0f;
        for (int s = 0; s < S; ++s) acc += __bfloat162float(m_base[static_cast<int64_t>(s) * stride_p_s]);
        out[m * stride_out_m + col] = __float2bfloat16_rn(acc);
    }
}
}  // namespace

at::Tensor splitk_repack_ue8m0_scales_cuda(const at::Tensor& x_scales, int64_t split_k, int64_t num_groups_total) {
    CHECK_CUDA(x_scales);
    const int64_t M = x_scales.size(0), aligned_M_out = (M + 3) / 4 * 4;
    TORCH_CHECK(x_scales.dim() == 2 && x_scales.scalar_type() == at::ScalarType::Int && split_k > 0 && num_groups_total > 0
                    && (num_groups_total % split_k) == 0 && x_scales.size(1) == (num_groups_total + 3) / 4 && (M == 0 || x_scales.stride(0) == 1),
                "splitk_repack_ue8m0_scales: invalid args");
    const int S = split_k, g_slice = num_groups_total / split_k, k_packed_slice = (g_slice + 3) / 4;
    const c10::cuda::CUDAGuard device_guard(x_scales.device());
    at::Tensor backing = at::empty({S, k_packed_slice, aligned_M_out}, x_scales.options());
    if (M > 0) {
        const int64_t aligned_M_in = x_scales.stride(1), total = static_cast<int64_t>(S) * k_packed_slice * M;
        TORCH_CHECK(aligned_M_in >= M, "splitk_repack_ue8m0_scales: invalid stride(1)");
        auto* kfn = ((g_slice & 3) == 0) ? splitk_repack_ue8m0_scales_kernel<true> : splitk_repack_ue8m0_scales_kernel<false>;
        kfn<<<static_cast<unsigned>((total + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const uint32_t*>(x_scales.data_ptr<int32_t>()), reinterpret_cast<uint32_t*>(backing.data_ptr<int32_t>()),
            M, aligned_M_in, aligned_M_out, S, g_slice, k_packed_slice);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return backing.slice(2, 0, M).permute({2, 0, 1});
}

at::Tensor splitk_bf16_reduce_cuda(const at::Tensor& partials, const std::optional<at::Tensor>& bias) {
    CHECK_CUDA(partials);
    TORCH_CHECK(partials.dim() == 3 && partials.scalar_type() == at::ScalarType::BFloat16 && partials.stride(2) == 1 && partials.size(1) >= 1,
                "splitk_bf16_reduce: invalid partials");
    const int64_t M = partials.size(0), S = partials.size(1), N = partials.size(2);
    const __nv_bfloat16* bias_ptr = nullptr;
    if (bias.has_value() && bias->defined()) {
        CHECK_CUDA((*bias));
        TORCH_CHECK(bias->device() == partials.device() && bias->scalar_type() == at::ScalarType::BFloat16 && bias->is_contiguous()
                        && ((bias->dim() == 1 && bias->size(0) == N) || (bias->dim() == 2 && bias->size(0) == 1 && bias->size(1) == N)),
                    "splitk_bf16_reduce: invalid bias");
        bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
    }
    const c10::cuda::CUDAGuard device_guard(partials.device());
    at::Tensor out = at::empty({M, N}, partials.options());
    if (M == 0 || N == 0) return out;
    const auto* p_ptr = reinterpret_cast<const __nv_bfloat16*>(partials.data_ptr());
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const bool can_vec8 = (N % 8 == 0) && (uintptr_t(p_ptr) % 16 == 0) && (uintptr_t(o_ptr) % 16 == 0)
                          && ((partials.stride(0) % 8) == 0) && ((partials.stride(1) % 8) == 0)
                          && (!bias_ptr || (uintptr_t(bias_ptr) % 16 == 0));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (can_vec8) splitk_bf16_reduce_kernel<true><<<dim3(unsigned((N / 8 + 63) / 64), unsigned(M)), 64, 0, stream>>>(
        p_ptr, bias_ptr, o_ptr, M, int(S), N, partials.stride(0), partials.stride(1), out.stride(0));
    else splitk_bf16_reduce_kernel<false><<<dim3(unsigned((N + 127) / 128), unsigned(M)), 128, 0, stream>>>(
        p_ptr, bias_ptr, o_ptr, M, int(S), N, partials.stride(0), partials.stride(1), out.stride(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace rtp_llm
