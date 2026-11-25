#pragma once

#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"

namespace rtp_llm {

struct CacheConfig;

/// Projects CP cache allocation lengths, canonical keys, and cache-store offsets.
/// Group-scoped queries are keyed by cache tag; group indices never cross
/// this boundary.
class CPSlotMapper {
public:
    CPSlotMapper();
    CPSlotMapper(int cp_rank, int cp_size, int block_size);

    bool isSharded() const {
        return cp_size_ > 1;
    }

    int cpRank() const {
        return cp_rank_;
    }
    int cpSize() const {
        return cp_size_;
    }
    int blockSize() const {
        return block_size_;
    }
    int virtualBlockSize() const {
        return virtual_block_size_;
    }

    bool blockRoundRobinGroup(const CacheConfig& config, std::string_view tag) const;
    bool compactLastRankGroup(const CacheConfig& config, std::string_view tag) const;

    int localBlockCount(int seq_len) const;

    // Projects a logical cache-key position to the physical block slot owned
    // by the given CP rank. nullopt means that the rank does not own this key.
    static std::optional<size_t> physicalBlockPosition(const CacheGroupPolicy& policy,
                                                       size_t                  logical_position,
                                                       size_t                  logical_count,
                                                       int                     cp_rank,
                                                       int                     cp_size);

    // Legacy FULL-page-RR helper. Prefer the group-aware overload for new code.
    int effectiveSeqLenForAlloc(int actual_seq_len) const;
    int effectiveSeqLenForAlloc(const CacheConfig& config, std::string_view tag, int seq_len) const;

    size_t        logicalSeqSizePerBlock(const CacheConfig& config, std::string_view tag) const;
    int           reuseBlockTokens(const CacheConfig& config) const;
    CacheKeysType canonicalCacheKeys(const CacheKeysType& full_keys) const;

    std::vector<CacheStoreBlockPair> buildStorePlan(const CacheConfig& config,
                                                    std::string_view   tag,
                                                    size_t             total_logical_blocks,
                                                    size_t             reuse_block_size,
                                                    bool               use_hybrid) const;
    std::vector<CacheStoreBlockPair> buildStorePlan(CacheGroupType group_type,
                                                    size_t         total_logical_blocks,
                                                    size_t         reuse_block_size,
                                                    bool           use_hybrid) const;
    std::vector<CacheStoreBlockPair> buildStorePlan(const CacheGroupPolicy& policy,
                                                    size_t                  total_logical_blocks,
                                                    size_t                  reuse_block_size,
                                                    bool                    use_hybrid) const;

private:
    int cp_rank_            = 0;
    int cp_size_            = 1;
    int block_size_         = 1;
    int virtual_block_size_ = 1;
};

}  // namespace rtp_llm
