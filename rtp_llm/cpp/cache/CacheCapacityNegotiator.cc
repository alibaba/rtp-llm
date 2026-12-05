#include "rtp_llm/cpp/cache/CacheCapacityNegotiator.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {

namespace {

struct PoolSize {
    uint32_t weight       = 0;
    size_t   stride       = 0;
    size_t   weight_bytes = 0;

    size_t blockCount(Tier tier, size_t pool_bytes) const {
        const size_t blocks = pool_bytes / stride;
        RTP_LLM_CHECK_WITH_INFO(
            blocks >= 2 && blocks <= std::numeric_limits<BlockIdxType>::max(),
            "BlockTreeCache %s capacity out of range: pool_bytes=%zu stride=%zu physical_blocks=%zu",
            tierName(tier),
            pool_bytes,
            stride,
            blocks);
        return blocks;
    }
};

absl::Status computeTierPoolBlockCounts(Tier                                   tier,
                                        size_t                                 budget_bytes,
                                        const std::vector<GroupSetPoolSizing>& groups,
                                        const BlockTreeCacheSizing&            sizing,
                                        TierBlockNumOverrides&                 counts) {
    if (budget_bytes == 0 || groups.empty()) {
        return absl::OkStatus();
    }

    std::map<std::string, PoolSize> pool_sizes;
    const bool                      weighted           = sizing.tier_pools.count(tier) != 0;
    size_t                          total_weight_bytes = 0;
    for (const auto& group : groups) {
        RTP_LLM_CHECK(group.pool_stride > 0);
        const auto* pool_config = CacheConfig::findPoolConfig(sizing.tier_pools, tier, group.first_group_tag);
        RTP_LLM_CHECK_WITH_INFO(
            !weighted || pool_config, "missing %s pool for %s", tierName(tier), group.first_group_tag.c_str());
        auto& pool_size  = pool_sizes[pool_config ? pool_config->pool_name : group.first_group_tag];
        pool_size.weight = pool_config ? pool_config->weight : 0;
        RTP_LLM_CHECK(group.device_blocks > 0);
        pool_size.stride = std::max(pool_size.stride, group.pool_stride);
    }
    if (pool_sizes.size() == 1) {
        const auto& [pool_name, pool_size] = *pool_sizes.begin();
        counts.emplace(pool_name, pool_size.blockCount(tier, budget_bytes));
        return absl::OkStatus();
    }
    if (weighted) {
        unsigned __int128 weighted_stride = 0;
        size_t            remaining       = budget_bytes;
        for (const auto& [pool_name, pool_size] : pool_sizes) {
            if (remaining < pool_size.stride) {
                return absl::ResourceExhaustedError(
                    fmtstr("%s budget cannot reserve block zero for pool '%s'", tierName(tier), pool_name.c_str()));
            }
            remaining -= pool_size.stride;
            weighted_stride += static_cast<unsigned __int128>(pool_size.weight) * pool_size.stride;
        }
        for (const auto& [pool_name, pool_size] : pool_sizes) {
            const auto usable = static_cast<unsigned __int128>(remaining) * pool_size.weight / weighted_stride;
            if (usable == 0) {
                return absl::ResourceExhaustedError(
                    fmtstr("%s budget cannot hold a usable block for pool '%s'", tierName(tier), pool_name.c_str()));
            }
            if (usable >= std::numeric_limits<BlockIdxType>::max()) {
                return absl::OutOfRangeError(
                    fmtstr("%s capacity exceeds the block ID range for pool '%s'", tierName(tier), pool_name.c_str()));
            }
            counts.emplace(pool_name, static_cast<size_t>(usable) + 1);
        }
        return absl::OkStatus();
    }
    for (const auto& group : groups) {
        RTP_LLM_CHECK_WITH_INFO(group.device_blocks
                                    <= (std::numeric_limits<size_t>::max() - total_weight_bytes) / group.pool_stride,
                                "BlockTreeCache %s byte weight overflow",
                                tierName(tier));
        const size_t bytes = group.device_blocks * group.pool_stride;
        pool_sizes.at(group.first_group_tag).weight_bytes += bytes;
        total_weight_bytes += bytes;
    }
    for (const auto& [pool_name, pool_size] : pool_sizes) {
        const size_t pool_bytes =
            static_cast<unsigned __int128>(budget_bytes) * pool_size.weight_bytes / total_weight_bytes;
        counts.emplace(pool_name, pool_size.blockCount(tier, pool_bytes));
    }
    return absl::OkStatus();
}

}  // namespace

absl::StatusOr<BlockTreeCacheCapacity> computeHostDiskBlockCounts(const std::vector<GroupSetPoolSizing>& group_sets,
                                                                  const BlockTreeCacheSizing&            sizing) {
    BlockTreeCacheCapacity counts;
    for (const auto tier : {Tier::HOST, Tier::DISK}) {
        const bool host   = tier == Tier::HOST;
        auto       status = computeTierPoolBlockCounts(tier,
                                                 host ? sizing.host_budget_bytes : sizing.disk_budget_bytes,
                                                 group_sets,
                                                 sizing,
                                                 host ? counts.host : counts.disk);
        if (!status.ok()) {
            return status;
        }
    }
    return counts;
}

}  // namespace rtp_llm
