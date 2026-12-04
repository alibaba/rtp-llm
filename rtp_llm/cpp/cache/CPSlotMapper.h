#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "rtp_llm/cpp/cache/BlockInfo.h"
#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"

namespace rtp_llm {

struct CacheConfig;
struct GroupBase;

struct CpGroupLayout {
    CpBlockMappingMode mapping            = CpBlockMappingMode::NONE;
    CpBlockSliceMode   slice              = CpBlockSliceMode::NONE;
    size_t             active_tail_blocks = 0;

    bool usesCpCanonicalKeys() const {
        return mapping != CpBlockMappingMode::NONE;
    }
};

/// CP cache planner for Context Parallelism.
///
/// The class keeps the historical CPSlotMapper name, but now owns all CP cache
/// projection decisions: local allocation length, canonical key namespace,
/// cache-store key/offset plans, and optional intra-block slicing.
/// Group-scoped queries use global tags; group indices never cross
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
    static int virtualBlockSize(int64_t cp_size, int64_t block_size);
    int virtualBlockSize() const {
        return virtual_block_size_;
    }

    CpGroupLayout layoutForGroup(const GroupBase& group) const;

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
    int effectiveSeqLenForAlloc(const GroupBase& group, int seq_len) const;

    size_t        logicalSeqSizePerBlock(const GroupBase& group) const;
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

    std::vector<BlockInfo> sliceBlockForPeer(const CacheConfig&     config,
                                             std::string_view       tag,
                                             std::vector<BlockInfo> parts,
                                             size_t                 peer_idx) const;

private:
    int cp_rank_            = 0;
    int cp_size_            = 1;
    int block_size_         = 1;
    int virtual_block_size_ = 1;
};

}  // namespace rtp_llm
