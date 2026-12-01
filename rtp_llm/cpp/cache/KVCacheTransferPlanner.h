#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "rtp_llm/cpp/cache/BlockInfo.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/distribute/context_parallel/CpTransferPage.h"

namespace rtp_llm {

struct GroupBase;

CpTransferSlice cacheTransferPeerSlice(const CacheGroupPolicy& policy, int peer, int width);

std::vector<BlockInfo>
sliceCacheTransferBlock(const GroupBase& group, std::vector<BlockInfo> parts, int peer, int width);

std::vector<size_t> blockPositionsForCacheTransfer(
    size_t block_num, size_t reuse_block_size, bool use_hybrid, CacheGroupType group_type, bool hybrid_full_from_begin);
std::vector<size_t> blockPositionsForCacheTransfer(size_t block_num,
                                                   size_t reuse_block_size,
                                                   bool   use_hybrid,
                                                   bool   transfer_tail_blocks,
                                                   size_t tail_block_count,
                                                   bool   hybrid_full_from_begin);

std::string layerTagCacheTransferKey(size_t request_id, size_t layer_id, const std::string& tag);

}  // namespace rtp_llm
