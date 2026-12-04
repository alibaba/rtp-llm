#include "rtp_llm/models_py/bindings/cuda/kernels/deepselect_fp32.h"
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace torch_ext {

#if !defined(USE_ROCM) && !defined(USE_PPU) && CUDART_VERSION >= 12090
namespace {
template<typename BiasT, bool InvalidOnly = false>
__global__ void markovScaledLogitsKernel(const float* __restrict__ logits,
                                         int64_t logits_row_stride,
                                         const BiasT* __restrict__ bias,
                                         const float* __restrict__ temperature,
                                         float* __restrict__ output,
                                         int        vocab_size,
                                         const int* candidate_counts) {
    const int row = blockIdx.y;
    if constexpr (InvalidOnly) {
        const int count = candidate_counts[row];
        if (count >= 4096 && count <= 8192)
            return;
    }
    const int     col           = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int64_t offset        = static_cast<int64_t>(row) * vocab_size + col;
    const int64_t logits_offset = static_cast<int64_t>(row) * logits_row_stride + col;
    const float   scale         = temperature[row];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (col + i < vocab_size) {
            output[offset + i] = (logits[logits_offset + i] + static_cast<float>(bias[offset + i])) / scale;
        }
    }
}
}  // namespace
#endif

torch::Tensor
markov_scaled_logits(const torch::Tensor& logits, const torch::Tensor& markov_bias, const torch::Tensor& temperature) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2
                    && logits.stride(1) == 1 && markov_bias.is_cuda() && markov_bias.is_contiguous()
                    && markov_bias.sizes() == logits.sizes()
                    && (markov_bias.scalar_type() == torch::kFloat32 || markov_bias.scalar_type() == torch::kBFloat16
                        || markov_bias.scalar_type() == torch::kFloat16)
                    && temperature.is_cuda() && temperature.scalar_type() == torch::kFloat32
                    && temperature.is_contiguous() && temperature.dim() == 1 && temperature.size(0) == logits.size(0)
                    && logits.device() == markov_bias.device() && logits.device() == temperature.device(),
                "DSpARK scaled logits require same-device FP32 logits [B,V], contiguous bias [B,V]"
                " in FP32/BF16/FP16, and contiguous FP32 temperature [B]");
#if !defined(USE_ROCM) && !defined(USE_PPU) && CUDART_VERSION >= 12090
    const auto* properties = at::cuda::getDeviceProperties(logits.get_device());
    if (properties->major != 10 || (properties->minor != 0 && properties->minor != 3)) {
        return (logits + markov_bias.to(torch::kFloat32)).div(temperature.unsqueeze(1));
    }
    auto output = torch::empty(logits.sizes(), logits.options());
    if (logits.numel() == 0) {
        return output;
    }
    const c10::cuda::CUDAGuard guard(logits.device());
    constexpr int              threads = 256;
    const dim3                 grid((logits.size(1) + threads * 4 - 1) / (threads * 4), logits.size(0));
    auto                       stream = at::cuda::getCurrentCUDAStream(logits.get_device());
    if (markov_bias.scalar_type() == torch::kFloat32) {
        markovScaledLogitsKernel<float><<<grid, threads, 0, stream>>>(logits.data_ptr<float>(),
                                                                      logits.stride(0),
                                                                      markov_bias.data_ptr<float>(),
                                                                      temperature.data_ptr<float>(),
                                                                      output.data_ptr<float>(),
                                                                      logits.size(1),
                                                                      nullptr);
    } else if (markov_bias.scalar_type() == torch::kBFloat16) {
        markovScaledLogitsKernel<__nv_bfloat16>
            <<<grid, threads, 0, stream>>>(logits.data_ptr<float>(),
                                           logits.stride(0),
                                           reinterpret_cast<const __nv_bfloat16*>(markov_bias.data_ptr()),
                                           temperature.data_ptr<float>(),
                                           output.data_ptr<float>(),
                                           logits.size(1),
                                           nullptr);
    } else {
        markovScaledLogitsKernel<__half>
            <<<grid, threads, 0, stream>>>(logits.data_ptr<float>(),
                                           logits.stride(0),
                                           reinterpret_cast<const __half*>(markov_bias.data_ptr()),
                                           temperature.data_ptr<float>(),
                                           output.data_ptr<float>(),
                                           logits.size(1),
                                           nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
#else
    return (logits + markov_bias.to(torch::kFloat32)).div(temperature.unsqueeze(1));
#endif
}

void deepselect_fp32_joint_topk_topp(const torch::Tensor& probs,
                                     torch::Tensor&       output,
                                     const torch::Tensor& top_k,
                                     const torch::Tensor& top_p,
                                     int64_t              max_top_k) {
    TORCH_CHECK(probs.is_cuda() && probs.scalar_type() == torch::kFloat32 && probs.dim() == 2 && probs.is_contiguous()
                    && output.sizes() == probs.sizes() && output.device() == probs.device()
                    && output.scalar_type() == probs.scalar_type() && output.is_contiguous()
                    && !output.is_alias_of(probs),
                "joint top-k/top-p expects separate contiguous CUDA FP32 [B,V] input/output");
    TORCH_CHECK(top_k.is_cuda() && top_p.is_cuda() && top_k.device() == probs.device()
                    && top_p.device() == probs.device() && top_k.scalar_type() == torch::kInt32
                    && top_p.scalar_type() == torch::kFloat32 && top_k.numel() == probs.size(0)
                    && top_p.numel() == probs.size(0) && max_top_k > 0 && max_top_k <= 512
                    && max_top_k <= probs.size(1),
                "joint top-k/top-p expects CUDA row parameters and 1 <= max_top_k <= 512");

    auto selected = std::get<0>(deepselect_fp32_topk(probs, max_top_k));
    auto ranked   = std::get<0>(torch::sort(selected, -1, /*descending=*/true));
    // If the full-distribution top-p boundary lies past K, the Kth value
    // defines the intersection. Comparing all V values with the cutoff keeps
    // every token tied at either boundary.
    auto p_rank = ranked.cumsum(-1).lt(top_p.unsqueeze(1)).sum(-1, true).clamp_max(max_top_k - 1);
    // FP32 prefix sums can round to one before the last positive top-k value.
    // A top-p value of one must leave the explicit top-k support unchanged.
    p_rank.masked_fill_(top_p.unsqueeze(1).eq(1.0f), max_top_k - 1);
    auto k_rank = top_k.to(torch::kLong).sub(1).unsqueeze(1);
    auto cutoff = ranked.gather(1, torch::minimum(p_rank, k_rank));
    output.copy_(probs);
    output.masked_fill_(probs.lt(cutoff), 0.0);
    output.div_(output.sum(-1, true).clamp_min_(1e-10));
}

}  // namespace torch_ext

#include "rtp_llm/models_py/bindings/cuda/kernels/deepselect_fp32.h"

#ifdef RTP_FLASHINFER_DRAFT_TOPK
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <flashinfer/fast_topk_clusters_exact.cuh>

namespace {
constexpr int kMaxDraftTopK = 4096;

template<typename Bias>
__global__ void correctedHalf(const float* logits, int64_t stride, const Bias* bias, __half* out, int pitch, int v) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col < v) {
        float score = logits[row * stride + col] + static_cast<float>(bias[int64_t(row) * v + col]);
        // Keep masks at -inf, but never turn a finite logit into an infinity.
        if (isfinite(score))
            score = fminf(65504.f, fmaxf(-65504.f, score));
        out[int64_t(row) * pitch + col] = __float2half_rn(score);
    }
}

__global__ void scaleSelected(const __half* selected, const float* temperature, float* output, int k) {
    const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < k) {
        const int i = row * k + col;
        output[i]   = __half2float(selected[i]) / temperature[row];
    }
}
}  // namespace
#endif

namespace torch_ext {
std::tuple<torch::Tensor, torch::Tensor>
draft_markov_topk(const torch::Tensor& logits, const torch::Tensor& bias, const torch::Tensor& temperature, int64_t k) {
#ifdef RTP_FLASHINFER_DRAFT_TOPK
    if (k > 0 && k <= kMaxDraftTopK && logits.is_cuda() && logits.dim() == 2 && k < logits.size(1)) {
        const auto* p = at::cuda::getDeviceProperties(logits.get_device());
        if (p->major == 10 && (p->minor == 0 || p->minor == 3)) {
            TORCH_CHECK(logits.scalar_type() == at::kFloat && logits.stride(1) == 1 && logits.size(0) > 0
                            && logits.size(0) <= 65535 && logits.size(1) <= INT_MAX / 4
                            && bias.sizes() == logits.sizes() && bias.is_contiguous()
                            && bias.device() == logits.device() && temperature.device() == logits.device()
                            && temperature.scalar_type() == at::kFloat && temperature.dim() == 1
                            && temperature.size(0) == logits.size(0) && temperature.is_contiguous(),
                        "invalid DSpARK draft TopK inputs");
            const c10::cuda::CUDAGuard guard(logits.device());
            const int                  b = logits.size(0), v = logits.size(1), pitch = (v + 3) / 4 * 4;
            auto                       stream = at::cuda::getCurrentCUDAStream(logits.get_device());
            auto                       scores = torch::empty({b, pitch}, logits.options().dtype(at::kHalf));
            const dim3                 grid((v + 255) / 256, b);
            auto                       launch = [&](auto* input_bias) {
                correctedHalf<<<grid, 256, 0, stream>>>(logits.data_ptr<float>(),
                                                        logits.stride(0),
                                                        input_bias,
                                                        reinterpret_cast<__half*>(scores.data_ptr<at::Half>()),
                                                        pitch,
                                                        v);
            };
            if (bias.scalar_type() == at::kBFloat16)
                launch(bias.data_ptr<at::BFloat16>());
            else if (bias.scalar_type() == at::kHalf)
                launch(bias.data_ptr<at::Half>());
            else
                launch(bias.data_ptr<float>());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            auto ids    = torch::empty({b, k}, logits.options().dtype(at::kLong));
            auto values = torch::empty({b, k}, scores.options());
            // FlashInfer topk.py dispatch policy. Budget for a complete 4096-element
            // vectorized CTA stripe per cluster, including the last partial round.
            const int clusters = v < 8192 ? 1 : b <= 32 ? 8 : b < 128 ? 4 : b < 256 ? 2 : 1;
            const int ovf      = ((v - 1) / (4096 * clusters) + 1) * 4096;
            const int cached   = (int(p->sharedMemPerBlockOptin) / 2 - (k + 5 + 3 * 256 + 8) * 4 - 1024) / 16;
            auto      work     = torch::empty({b, int64_t(4) * clusters * ovf}, logits.options().dtype(at::kInt));
            flashinfer::sampling::launch_fast_topk_clusters_exact<__half, int64_t>(
                reinterpret_cast<const __half*>(scores.data_ptr<at::Half>()),
                ids.data_ptr<int64_t>(),
                reinterpret_cast<__half*>(values.data_ptr<at::Half>()),
                v,
                nullptr,
                work.data_ptr<int>(),
                ovf,
                b,
                pitch,
                k,
                cached,
                clusters,
                false,
                k,
                stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            // Positive row temperatures preserve ordering. Scale after selection so
            // small temperatures cannot overflow FP16. All q and verification math stays FP32.
            auto output = torch::empty({b, k}, logits.options());
            scaleSelected<<<dim3((k + 255) / 256, b), 256, 0, stream>>>(
                reinterpret_cast<const __half*>(values.data_ptr<at::Half>()),
                temperature.data_ptr<float>(),
                output.data_ptr<float>(),
                k);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return {output, ids};
        }
    }
#endif
    return deepselect_fp32_topk(markov_scaled_logits(logits, bias, temperature), k);
}
}  // namespace torch_ext
