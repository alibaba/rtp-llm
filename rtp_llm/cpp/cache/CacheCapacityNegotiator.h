#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheLayout.h"
#include "rtp_llm/cpp/config/ConfigModules.h"

namespace rtp_llm {

struct BlockTreeGroupSetSizing {
    std::string first_group_tag;
    size_t      pool_stride = 0;
    std::string local_device_tag{};
};

struct BlockTreeCacheSizing {
    std::vector<BlockTreeGroupSetSizing> group_sets;
    size_t                               host_budget_bytes = 0;
    size_t                               disk_budget_bytes = 0;
    CacheConfig::TierPools               tier_pools;
};

struct GroupSetPoolSizing {
    std::string    first_group_tag;
    size_t         device_blocks;
    size_t         pool_stride;
};

absl::StatusOr<BlockTreeCacheCapacity> computeHostDiskBlockCounts(const std::vector<GroupSetPoolSizing>& group_sets,
                                                                  const BlockTreeCacheSizing&            sizing);

/**
 * Final physical block counts: DEVICE per tag, HOST/DISK per physical pool.
 */
struct NegotiatedCapacity {
    uint32_t                paged_block_num = 0;
    PPBlockNumOverrides     block_num_overrides;
    BlockTreeCacheCapacity  block_tree;
};

/**
 * Cross-stage capacity negotiation hook, invoked by engine initialization
 * after intra-stage alignment and before KVCacheManager construction.
 * Implementations abort startup on failure, so a returned value is usable.
 */
class CacheCapacityNegotiator {
public:
    virtual ~CacheCapacityNegotiator() = default;

    /**
     * topology is this stage's unfinalized local topology; local_block_num is the
     * stage-aligned device capacity, and block_tree_sizing comes
     * from the already-planned local BlockTree layout.
     */
    virtual NegotiatedCapacity negotiate(const CacheConfig&          topology,
                                         uint32_t                    local_block_num,
                                         const BlockTreeCacheSizing& block_tree_sizing,
                                         const RuntimeConfig&        runtime_config) = 0;
};

}  // namespace rtp_llm
