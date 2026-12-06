// Per-row TopK (prefill) launcher.
// Vendored from vLLM (csrc/sampler.cu::top_k_per_row_prefill).
// See dsv4_top_k_per_row_prefill.h for contract.

#include "rtp_llm/models_py/bindings/cuda/kernels/dsv4_top_k_per_row_prefill.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/all.h>

#include <limits>

#ifndef USE_ROCM
#include "rtp_llm/models_py/bindings/cuda/kernels/dsv4_top_k_per_row_prefill.cuh"
#endif

namespace torch_ext {

void dsv4_top_k_per_row_prefill(const torch::Tensor&                logits,
                                const torch::Tensor&                row_starts,
                                const torch::Tensor&                row_ends,
                                torch::Tensor&                      indices_out,
                                int64_t                             num_rows,
                                int64_t                             stride0,
                                int64_t                             stride1,
                                int64_t                             top_k,
                                bool                                force_radix_sort,
                                const std::optional<torch::Tensor>& row_indices) {
#ifndef USE_ROCM
    (void)force_radix_sort;
    const auto dev = logits.device();
    TORCH_CHECK(logits.is_cuda() && row_starts.is_cuda() && row_ends.is_cuda() && indices_out.is_cuda()
                    && row_starts.device() == dev && row_ends.device() == dev && indices_out.device() == dev,
                "logits, row_starts, row_ends, and indices_out must be on the same CUDA device");
    at::cuda::CUDAGuard device_guard(dev);

    TORCH_CHECK(logits.dtype() == torch::kFloat32 && logits.dim() == 2 && row_starts.dtype() == torch::kInt32
                    && row_starts.dim() == 1 && row_starts.is_contiguous() && row_ends.dtype() == torch::kInt32
                    && row_ends.dim() == 1 && row_ends.is_contiguous() && indices_out.dtype() == torch::kInt32
                    && indices_out.is_contiguous(),
                "invalid tensor dtypes, ranks, or contiguity for dsv4_top_k_per_row_prefill");
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    TORCH_CHECK(num_rows >= 0 && num_rows <= kMaxInt && top_k > 0 && top_k <= kMaxInt && stride0 >= 0
                    && stride0 <= kMaxInt && stride1 >= 1 && stride1 <= kMaxInt,
                "num_rows, top_k, stride0, or stride1 out of valid int32 range");
    TORCH_CHECK(logits.size(0) >= num_rows && row_starts.numel() >= num_rows && row_ends.numel() >= num_rows
                    && (num_rows == 0 || indices_out.numel() >= num_rows * top_k),
                "input/output tensors too small for num_rows");

    const int32_t* row_indices_ptr = nullptr;
    if (row_indices.has_value()) {
        TORCH_CHECK(row_indices->defined() && row_indices->is_cuda() && row_indices->device() == dev
                        && row_indices->dtype() == torch::kInt32 && row_indices->dim() == 1
                        && row_indices->is_contiguous() && row_indices->numel() >= num_rows,
                    "row_indices must be contiguous 1D CUDA int32 on logits device with numel >= num_rows");
        row_indices_ptr = row_indices->data_ptr<int32_t>();
    }
    if (num_rows == 0) {
        return;
    }

    constexpr int kNumThreadsPerBlock = 256;
    const size_t  smem_bytes          = static_cast<size_t>(top_k) * sizeof(int32_t);
    const size_t  max_smem_optin      = at::cuda::getDeviceProperties(dev.index())->sharedMemPerBlockOptin;
    TORCH_CHECK(smem_bytes <= max_smem_optin,
                "top_k dynamic shared memory (",
                smem_bytes,
                " bytes) exceeds device opt-in limit (",
                max_smem_optin,
                " bytes)");

    auto kernel = &vllm::dsv4_prefill::topKPerRowPrefill<kNumThreadsPerBlock>;
    if (smem_bytes > 48 * 1024) {
        const cudaError_t set_err =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        TORCH_CHECK(set_err == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(set_err));
    }
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    kernel<<<static_cast<int>(num_rows), kNumThreadsPerBlock, smem_bytes, stream>>>(logits.data_ptr<float>(),
                                                                                    row_starts.data_ptr<int>(),
                                                                                    row_ends.data_ptr<int>(),
                                                                                    row_indices_ptr,
                                                                                    indices_out.data_ptr<int>(),
                                                                                    static_cast<int>(stride0),
                                                                                    static_cast<int>(stride1),
                                                                                    static_cast<int>(top_k));

    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "dsv4_top_k_per_row_prefill launch failed: ", cudaGetErrorString(err));
#else
    (void)force_radix_sort;
    (void)row_indices;
    TORCH_CHECK(false, "dsv4_top_k_per_row_prefill is not supported on ROCm");
#endif
}

}  // namespace torch_ext
