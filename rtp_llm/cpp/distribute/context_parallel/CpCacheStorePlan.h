#pragma once

#include <stdexcept>

#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {

inline bool isValidCacheStoreBlockScale(const CacheGroupPolicy& policy, size_t group_span, int cp_size) {
    return policy.cp_mapping != CpBlockMappingMode::COMPACT_LAST_RANK || group_span <= 1
           || group_span == static_cast<size_t>(cp_size);
}

inline std::vector<CacheStoreBlockPair> projectCacheStoreBlocks(const CacheGroupPolicy& policy,
                                                                size_t                  request_cache_key_count,
                                                                size_t                  key_blocks_per_group_block,
                                                                bool                    hybrid,
                                                                size_t                  publish_start_block,
                                                                int                     cp_rank,
                                                                int                     cp_size) {
    if (key_blocks_per_group_block == 0) {
        throw std::invalid_argument("cache-store group must span at least one base key block");
    }
    const bool compact         = policy.cp_mapping == CpBlockMappingMode::COMPACT_LAST_RANK;
    const bool compact_storage = compact && key_blocks_per_group_block > 1;
    RTP_LLM_CHECK_WITH_INFO(isValidCacheStoreBlockScale(policy, key_blocks_per_group_block, cp_size),
                            "cache-store compact block scale=%zu does not match cp_size=%d",
                            key_blocks_per_group_block,
                            cp_size);
    const int    width                  = compact && !compact_storage ? 1 : cp_size;
    const size_t keys_per_logical_block = compact_storage ? 1 : key_blocks_per_group_block;
    const size_t logical_blocks =
        request_cache_key_count / keys_per_logical_block + (request_cache_key_count % keys_per_logical_block != 0);
    return buildCacheStorePlan(policy,
                               logical_blocks,
                               0,
                               hybrid,
                               cp_rank,
                               width,
                               keys_per_logical_block,
                               request_cache_key_count,
                               publish_start_block);
}

}  // namespace rtp_llm
