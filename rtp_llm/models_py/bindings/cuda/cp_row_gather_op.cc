#include "rtp_llm/models_py/bindings/cuda/cp_row_gather_op.h"

#include "rtp_llm/models_py/bindings/cuda/kernels/ernie55/cp_row_gather.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

namespace torch_ext {

namespace {

inline bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

}  // namespace

torch::Tensor
ernie55_cp_row_gather(const torch::Tensor& src, const torch::Tensor& indices, const std::optional<torch::Tensor>& out) {
    TORCH_CHECK(src.is_cuda(), "ernie55_cp_row_gather: src must be a CUDA tensor");
    TORCH_CHECK(src.dim() == 2 && src.is_contiguous(), "ernie55_cp_row_gather: src must be contiguous 2D");
    const int64_t row_bytes = src.size(1) * static_cast<int64_t>(src.element_size());
    TORCH_CHECK(row_bytes > 0 && (row_bytes & 15) == 0,
                "ernie55_cp_row_gather: src row bytes must be a positive multiple of 16");

    TORCH_CHECK(indices.is_cuda() && indices.device() == src.device(),
                "ernie55_cp_row_gather: indices must be on the same CUDA device as src");
    TORCH_CHECK(indices.dim() == 1 && indices.stride(0) > 0,
                "ernie55_cp_row_gather: indices must be 1D with positive stride");
    const auto idx_dtype = indices.scalar_type();
    TORCH_CHECK(idx_dtype == torch::kInt64 || idx_dtype == torch::kInt32,
                "ernie55_cp_row_gather: indices dtype must be int64 or int32");

    const int64_t num_src_rows = src.size(0);
    const int64_t num_out_rows = indices.size(0);
    torch::Tensor dst;
    if (out.has_value()) {
        dst = *out;
        TORCH_CHECK(dst.is_cuda() && dst.device() == src.device(),
                    "ernie55_cp_row_gather: out must be on the same CUDA device as src");
        TORCH_CHECK(dst.dim() == 2 && dst.is_contiguous(), "ernie55_cp_row_gather: out must be contiguous 2D");
        TORCH_CHECK(dst.scalar_type() == src.scalar_type(), "ernie55_cp_row_gather: out dtype must match src");
        TORCH_CHECK(dst.size(0) == num_out_rows && dst.size(1) == src.size(1),
                    "ernie55_cp_row_gather: out shape mismatch");
        TORCH_CHECK(dst.data_ptr() != src.data_ptr(), "ernie55_cp_row_gather: out must not alias src");
    } else {
        dst = torch::empty({num_out_rows, src.size(1)}, src.options());
    }

    if (num_out_rows == 0) {
        return dst;
    }

    TORCH_CHECK(is_aligned_16(src.data_ptr()), "ernie55_cp_row_gather: src pointer must be 16B aligned");
    TORCH_CHECK(is_aligned_16(dst.data_ptr()), "ernie55_cp_row_gather: out pointer must be 16B aligned");

    c10::cuda::CUDAGuard device_guard(src.device());
    cudaStream_t         stream = at::cuda::getCurrentCUDAStream(src.device().index());
    cudaError_t          err    = rtp_llm::launch_ernie55_cp_row_gather(src.data_ptr(),
                                                            indices.data_ptr(),
                                                            dst.data_ptr(),
                                                            num_src_rows,
                                                            num_out_rows,
                                                            row_bytes,
                                                            indices.stride(0),
                                                            idx_dtype == torch::kInt64,
                                                            stream);
    TORCH_CHECK(err == cudaSuccess, "ernie55_cp_row_gather kernel launch failed: ", cudaGetErrorString(err));
    return dst;
}

}  // namespace torch_ext
