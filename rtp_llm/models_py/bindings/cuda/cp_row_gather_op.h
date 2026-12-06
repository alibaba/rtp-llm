#pragma once

#include <torch/types.h>
#include <optional>

namespace torch_ext {

torch::Tensor
ernie55_cp_row_gather(const torch::Tensor& src, const torch::Tensor& indices, const std::optional<torch::Tensor>& out);

}  // namespace torch_ext
