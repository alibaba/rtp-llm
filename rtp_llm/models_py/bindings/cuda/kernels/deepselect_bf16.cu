#include "rtp_llm/models_py/bindings/cuda/kernels/deepselect_bf16.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/deepselect_fp32.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <limits>

namespace torch_ext {
namespace {
__global__ void correctedBf16Kernel(const float* __restrict__ logits,
                                    int64_t logits_row_stride,
                                    const __nv_bfloat16* __restrict__ bias,
                                    __nv_bfloat16* __restrict__ scores,
                                    int vocab_size,
                                    int pitch) {
    const int      row = blockIdx.y;
    const int      col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    __nv_bfloat16* out = scores + static_cast<int64_t>(row) * pitch;
    if (col >= vocab_size) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (col + i < pitch) {
                out[col + i] = __float2bfloat16_rn(-std::numeric_limits<float>::infinity());
            }
        }
        return;
    }
    const int64_t logits_offset = static_cast<int64_t>(row) * logits_row_stride + col;
    const int64_t bias_offset   = static_cast<int64_t>(row) * vocab_size + col;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (col + i < vocab_size) {
            out[col + i] = __float2bfloat16_rn(logits[logits_offset + i] + static_cast<float>(bias[bias_offset + i]));
        } else if (col + i < pitch) {
            out[col + i] = __float2bfloat16_rn(-std::numeric_limits<float>::infinity());
        }
    }
}

// values[b, k] = float(scores[b, ids[b, k]]) / temperature[b]. Selection already
// happened before temperature scaling, which preserves order for positive temperature.
__global__ void scaleSelectedKernel(const __nv_bfloat16* __restrict__ scores,
                                    int pitch,
                                    const int32_t* __restrict__ ids,
                                    const float* __restrict__ temperature,
                                    float* __restrict__ values,
                                    int k) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= k) {
        return;
    }
    const int32_t id = ids[static_cast<int64_t>(row) * k + col];
    // Keep division correctly rounded under this translation unit's fast-math flags.
    const float value = __fdiv_rn(static_cast<float>(scores[static_cast<int64_t>(row) * pitch + id]), temperature[row]);
    values[static_cast<int64_t>(row) * k + col] = value;
}

#endif

}  // namespace
bool draft_markov_topk_bf16_supported(const torch::Tensor& logits, int64_t k) {
#if !defined(USE_ROCM) && !defined(USE_PPU) && CUDART_VERSION >= 12090
    if (!logits.defined() || !logits.is_cuda() || logits.scalar_type() != torch::kFloat32 || logits.dim() != 2
        || logits.stride(1) != 1 || logits.size(0) > 65535) {
        return false;
    }
    if (k != 512 && k != 1024 && k != 4096) {
        return false;
    }
    const auto vocab = logits.size(1);
    if (vocab < k || (vocab + 511) / 512 * 512 >= (1 << 23)) {
        return false;
    }
    const auto* properties = at::cuda::getDeviceProperties(logits.get_device());
    return properties->major == 10 && (properties->minor == 0 || properties->minor == 3);
#else
    (void)logits;
    (void)k;
    return false;
#endif
}

std::tuple<torch::Tensor, torch::Tensor> draft_markov_topk_bf16(const torch::Tensor& logits,
                                                                const torch::Tensor& markov_bias,
                                                                const torch::Tensor& temperature,
                                                                int64_t              k) {
#if !defined(USE_ROCM) && !defined(USE_PPU) && CUDART_VERSION >= 12090
    TORCH_CHECK(draft_markov_topk_bf16_supported(logits, k),
                "draft BF16 topk requires SM100/SM103, FP32 [B,V] logits with unit inner stride, B <= 65535, "
                "K in {512,1024,4096}, K <= V and padded V < 2^23");
    const int64_t rows  = logits.size(0);
    const int64_t vocab = logits.size(1);
    TORCH_CHECK(markov_bias.is_cuda() && markov_bias.scalar_type() == torch::kBFloat16 && markov_bias.is_contiguous()
                    && markov_bias.sizes() == logits.sizes(),
                "draft bf16 markov topk requires contiguous BF16 bias [B,V] matching the logits");
    TORCH_CHECK(temperature.is_cuda() && temperature.scalar_type() == torch::kFloat32 && temperature.is_contiguous()
                    && temperature.dim() == 1 && temperature.size(0) == rows,
                "draft bf16 markov topk requires contiguous FP32 temperature [B]");
    TORCH_CHECK(logits.device() == markov_bias.device() && logits.device() == temperature.device(),
                "draft bf16 markov topk tensors must share a device");
    const c10::cuda::CUDAGuard device_guard(logits.device());

    // BF16 selector contract: N % 512 == 0 and row stride % 512 == 0.
    const int64_t pitch        = (vocab + 511) / 512 * 512;
    auto          scores       = torch::empty({rows, pitch}, logits.options().dtype(torch::kBFloat16));
    auto          values       = torch::empty({rows, k}, logits.options());
    auto          selected_ids = torch::empty({rows, k}, logits.options().dtype(torch::kInt32));
    if (rows == 0) {
        return {values, selected_ids};
    }
    auto stream = at::cuda::getCurrentCUDAStream(logits.get_device());

    {
        constexpr int threads = 256;
        const dim3 grid(static_cast<uint32_t>((pitch + threads * 4 - 1) / (threads * 4)), static_cast<uint32_t>(rows));
        correctedBf16Kernel<<<grid, threads, 0, stream>>>(
            logits.data_ptr<float>(),
            logits.stride(0),
            reinterpret_cast<const __nv_bfloat16*>(markov_bias.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(scores.data_ptr()),
            static_cast<int>(vocab),
            static_cast<int>(pitch));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // Reuse the optimized branch's selector without changing its ordinary
    // MTP kernels. BF16 -> FP32 is exact, so the score ordering is unchanged.
    auto score_view = scores.narrow(1, 0, vocab).to(torch::kFloat32);
    selected_ids.copy_(std::get<1>(deepselect_fp32_topk(score_view, k)));
    constexpr int threads = 256;
    const dim3    grid(static_cast<uint32_t>((k + threads - 1) / threads), static_cast<uint32_t>(rows));
    scaleSelectedKernel<<<grid, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
                                                      static_cast<int>(pitch),
                                                      selected_ids.data_ptr<int32_t>(),
                                                      temperature.data_ptr<float>(),
                                                      values.data_ptr<float>(),
                                                      static_cast<int>(k));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {values, selected_ids};
#else
    TORCH_CHECK(false, "draft bf16 markov topk requires a CUDA >= 12.9 Blackwell build");
#endif
}

}  // namespace torch_ext
