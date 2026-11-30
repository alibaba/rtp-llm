#pragma once

#include <torch/extension.h>

namespace torch_ext {

at::Tensor cublas_gemm_bf16_bf16_fp32(const at::Tensor& input, const at::Tensor& weight);

at::Tensor skinny_bf16_gemm(const at::Tensor& input, const at::Tensor& weight, int64_t sm90_opt = 0);

}  // namespace torch_ext
