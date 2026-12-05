#pragma once

#include <torch/all.h>

namespace torch_ext {

// Stable per-row radix-select TopK for GLM5 indexer prefill.
//
// Each row reads scores[row, row_starts[row]:row_ends[row]]. Returned indices
// are relative to row_starts[row]. Equal threshold scores are resolved by the
// smallest relative index. Long rows in small decode batches use the GLM5
// cooperative cluster selector with stable tie resolution; other shapes retain
// the register-resident or streaming implementation. Long prefill can opt out
// of cooperative selection without changing the selected set or padding.
void topk_v3_tie_break(const torch::Tensor& scores,
                       const torch::Tensor& row_starts,
                       const torch::Tensor& row_ends,
                       torch::Tensor&       output,
                       int64_t              k,
                       int64_t              max_seq_len,
                       bool                 prefer_streaming = false);

}  // namespace torch_ext
