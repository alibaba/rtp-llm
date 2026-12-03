#pragma once

#include <ATen/Tensor.h>

namespace rtp_llm {

at::Tensor skinny_bf16_gemm_cuda(const at::Tensor& input, const at::Tensor& weight, int64_t sm90_opt = 0);

}  // namespace rtp_llm
