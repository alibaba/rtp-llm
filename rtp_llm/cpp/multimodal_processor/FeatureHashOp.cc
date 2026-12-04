#include "rtp_llm/cpp/multimodal_processor/FeatureHashOp.h"
#include "rtp_llm/cpp/multimodal_processor/FeatureHash.h"

#include <cstring>

#if USING_CUDA
#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include "rtp_llm/cpp/multimodal_processor/FeatureHashKernel.h"
#endif

namespace rtp_llm {

torch::Tensor getMultimodalFeatureHash(const torch::Tensor& embedding) {
    TORCH_CHECK(embedding.defined() && embedding.dim() >= 1 && embedding.size(0) > 0,
                "multimodal feature tensor is empty");
    const int64_t rows      = embedding.size(0);
    const int64_t row_bytes = embedding.numel() / rows * embedding.element_size();
    TORCH_CHECK(row_bytes > 0, "multimodal feature row is empty");
    auto hashes = torch::empty({rows}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
#if USING_CUDA
    if (embedding.is_cuda()) {
        const c10::cuda::CUDAGuard guard(embedding.device());
        const auto                 device     = embedding.get_device();
        const auto                 aux_stream = c10::cuda::getStreamFromPool(/*isHighPriority=*/false, device);
        // Order against the caller's stream on-device, then run the hash kernel
        // and D2H copy on a non-blocking pool stream using a true pinned staging
        // buffer. Pageable D2H holds libcuda's rwlock while spinning on the GPU,
        // which blocks the engine's legacy default stream; pinned cudaMemcpyAsync
        // releases the driver lock immediately and cudaStreamSynchronize waits
        // without holding it.
        const auto current_stream = c10::cuda::getCurrentCUDAStream(device);
        if (current_stream != aux_stream) {
            c10::cuda::CUDAEvent ready;
            ready.record(current_stream);
            ready.block(aux_stream);
        }
        const c10::cuda::CUDAStreamGuard stream_guard(aux_stream);
        auto                             emb        = embedding.contiguous();
        auto                             gpu_hashes = torch::empty({rows}, emb.options().dtype(torch::kInt32));
        auto                             pinned_hashes =
            torch::empty({rows}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
        auto error =
            invokeFeatureHash(emb.data_ptr(), rows, row_bytes, gpu_hashes.data_ptr<int32_t>(), aux_stream.stream());
        if (error == cudaSuccess) {
            error = cudaMemcpyAsync(pinned_hashes.data_ptr<int32_t>(),
                                    gpu_hashes.data_ptr<int32_t>(),
                                    rows * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost,
                                    aux_stream.stream());
        }
        if (error == cudaSuccess) {
            error = cudaStreamSynchronize(aux_stream.stream());
        }
        TORCH_CHECK(error == cudaSuccess, "failed to hash multimodal features on GPU: ", cudaGetErrorString(error));
        std::memcpy(hashes.data_ptr<int32_t>(), pinned_hashes.data_ptr<int32_t>(), rows * sizeof(int32_t));
        return hashes;
    }
#endif
    auto        emb    = embedding.to(torch::kCPU).contiguous();
    const auto* bytes  = static_cast<const uint8_t*>(emb.data_ptr());
    auto*       output = hashes.data_ptr<int32_t>();
    for (int64_t row = 0; row < rows; ++row) {
        output[row] = featureHashToTokenId(hashFeatureRowCpu(bytes + row * row_bytes, row_bytes));
    }
    return hashes;
}

}  // namespace rtp_llm
