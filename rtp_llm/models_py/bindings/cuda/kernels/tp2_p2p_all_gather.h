// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/all.h>
#include <vector>

namespace rtp_llm {

int64_t       tp2P2pGatherMetaSize();
int64_t       tp2P2pGatherBufferSize(int64_t max_single_rows = 12288);
torch::Tensor tp2P2pAllGather(const torch::Tensor&        shard,
                              const std::vector<int64_t>& buffers,
                              const std::vector<int64_t>& signals,
                              int64_t                     rank,
                              bool                        enable_pdl,
                              int64_t                     buffer_bytes = 0);

}  // namespace rtp_llm
