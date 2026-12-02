#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace rtp_llm {

// Cache group type for hybrid KV-cache:
// - LINEAR: linear attention group (PD cache-store transfer keeps the last block)
// - FULL: full attention group (all blocks are needed for cache-store transfer)
// - SWA: sliding-window attention group (PD cache-store transfer keeps the last two blocks)
enum class CacheGroupType : int8_t {
    LINEAR = 0,
    FULL   = 1,
    SWA    = 2,
    // Request-owned state, indexed by role within a request rather than token page.
    REQUEST_STATE = 3,
};

// A model must declare the split wire layout before a D deployment may opt in.
// P keeps its combined cache and publishes views; D owns independent pools.
enum class LinearStateLayout : int8_t {
    LEGACY               = 0,
    SPLIT_EXPORT         = 1,
    DOUBLE_BUFFER_CONV   = 2,
    DOUBLE_BUFFER_SSM    = 3,
    DOUBLE_BUFFER_REPLAY = 4,
    // Verification records updates without changing this sole committed row.
    // Acceptance replays the retained prefix into it before publishing tokens.
    SINGLE_SSM   = 5,
    SPLIT_CONV   = DOUBLE_BUFFER_CONV,
    SPLIT_REPLAY = DOUBLE_BUFFER_REPLAY,
};

// Capture probes carry no request-owned state. This explicit marker is distinct
// from an unallocated slot (-1) and the reserved physical block (0). Kernels
// suppress state reads/writes only when the complete state row is marked dummy.
inline constexpr int kDummyRequestStateBlockId = -2;

inline const char* metricCacheGroupTypeName(CacheGroupType group_type) {
    if (group_type == CacheGroupType::LINEAR) {
        return "linear";
    }
    if (group_type == CacheGroupType::FULL) {
        return "full";
    }
    if (group_type == CacheGroupType::SWA) {
        return "swa";
    }
    if (group_type == CacheGroupType::REQUEST_STATE) {
        return "request_state";
    }
    return "unknown";
}

enum class CacheMemoryPlacement : int8_t {
    DEVICE      = 0,
    HOST        = 1,
    HOST_PINNED = 2,
};

enum class CpBlockMappingMode : int8_t {
    NONE              = 0,
    BLOCK_ROUND_ROBIN = 1,
    COMPACT_LAST_RANK = 2,
};

enum class CpBlockSliceMode : int8_t {
    NONE          = 0,
    EQUAL_BYTES   = 1,
    PAYLOAD_BYTES = 2,
};

struct CacheGroupPolicy {
    CacheGroupType       group_type                      = CacheGroupType::FULL;
    bool                 enable_prefix_reuse             = true;
    bool                 reservable                      = true;
    uint32_t             explicit_block_num              = 0;
    bool                 charge_to_paged_budget          = false;
    CacheMemoryPlacement memory_placement                = CacheMemoryPlacement::DEVICE;
    uint32_t             active_tail_blocks              = 0;
    bool                 validate_tail_blocks            = true;
    uint32_t             prefix_checkpoint_stride_blocks = 0;
    CpBlockMappingMode   cp_mapping                      = CpBlockMappingMode::NONE;
    CpBlockSliceMode     cp_slice                        = CpBlockSliceMode::NONE;
    // Model-derived SWA attention window in tokens. Zero means no bounded
    // window is configured and remains the default for non-SWA groups.
    int sliding_window_size = 0;
    // Share one state bank across logical blocks during chunked prefill.
    bool              shared_chunk_state  = false;
    LinearStateLayout linear_state_layout = LinearStateLayout::LEGACY;
    uint32_t          request_state_slots = 0;

    std::string policyFingerprint() const {
        std::ostringstream oss;
        oss << static_cast<int>(group_type) << ':' << (enable_prefix_reuse ? 1 : 0) << ':' << (reservable ? 1 : 0)
            << ':' << explicit_block_num << ':' << (charge_to_paged_budget ? 1 : 0) << ':'
            << static_cast<int>(memory_placement) << ':' << active_tail_blocks << ':' << (validate_tail_blocks ? 1 : 0)
            << ':' << prefix_checkpoint_stride_blocks << ':' << static_cast<int>(cp_mapping) << ':' << static_cast<int>(cp_slice) << ':' << sliding_window_size
            << ':' << (shared_chunk_state ? 1 : 0) << ':' << static_cast<int>(linear_state_layout) << ':' << request_state_slots;
        return oss.str();
    }
};

// One cache-store registration step: pair a cache key from the full logical
// namespace with a slot in the tag-local physical block table. Under CP,
// both round-robin FULL groups and compact STATE/SWA groups use local slots.
struct CacheStoreBlockPair {
    int key_index;
    int offset_index;
};

// Keep cache-store projection header-only so bindings that consume ExecOps.cc
// as a source file do not need to link the full CPSlotMapper implementation.
inline std::vector<CacheStoreBlockPair> buildCacheStorePlan(const CacheGroupPolicy& policy,
                                                            size_t                  total_logical_blocks,
                                                            size_t                  reuse_block_size,
                                                            bool                    use_hybrid,
                                                            int                     cp_rank,
                                                            int                     cp_size,
                                                            size_t                  key_blocks_per_logical_block = 1,
                                                            size_t                  cache_key_count              = 0,
                                                            size_t                  publish_start_block          = 0) {
    std::vector<CacheStoreBlockPair> plan;
    if (total_logical_blocks == 0) {
        return plan;
    }

    const bool   block_round_robin       = policy.cp_mapping == CpBlockMappingMode::BLOCK_ROUND_ROBIN;
    const bool   compact_last_rank       = policy.cp_mapping == CpBlockMappingMode::COMPACT_LAST_RANK;
    const bool   sharded_full            = cp_size > 1 && block_round_robin;
    const bool   compact_swa_by_cp       = cp_size > 1 && compact_last_rank;
    const size_t key_projection_scale    = compact_swa_by_cp ? 1 : std::max<size_t>(1, key_blocks_per_logical_block);
    const auto   keyIndexForLogicalBlock = [&](size_t logical_index) {
        size_t endpoint = (logical_index + 1) * key_projection_scale;
        if (cache_key_count > 0) {
            endpoint = std::min(endpoint, cache_key_count);
        }
        return static_cast<int>(endpoint - 1);
    };

    if (compact_swa_by_cp) {
        const size_t cp_size_t        = static_cast<size_t>(cp_size);
        const size_t canonical_blocks = (total_logical_blocks + cp_size_t - 1) / cp_size_t;
        const size_t tail_count       = std::max<size_t>(1, policy.active_tail_blocks);
        const size_t start = use_hybrid ? (canonical_blocks > tail_count ? canonical_blocks - tail_count : 0) :
                                          std::min(reuse_block_size, canonical_blocks);
        plan.reserve(canonical_blocks - start);
        for (size_t compact_idx = start; compact_idx < canonical_blocks; ++compact_idx) {
            const size_t logical_key_index = std::min((compact_idx + 1) * cp_size_t - 1, total_logical_blocks - 1);
            plan.push_back({keyIndexForLogicalBlock(logical_key_index), static_cast<int>(compact_idx)});
        }
        return plan;
    }

    const bool   transfer_tail_blocks = policy.active_tail_blocks > 0;
    const size_t tail_count           = std::max<size_t>(1, policy.active_tail_blocks);
    size_t       start                = use_hybrid ? 0 : reuse_block_size;
    if (use_hybrid && transfer_tail_blocks) {
        start = total_logical_blocks > tail_count ? total_logical_blocks - tail_count : 0;
    }
    // The caller supplies the first FULL block touched by this write. The
    // group policy still projects logical keys onto local physical slots.
    start = std::max(start, publish_start_block);
    plan.reserve(total_logical_blocks - std::min(start, total_logical_blocks));
    for (size_t pos = start; pos < total_logical_blocks; ++pos) {
        const int block_pos = static_cast<int>(pos);
        if (sharded_full && block_pos % cp_size != cp_rank) {
            continue;
        }
        plan.push_back({keyIndexForLogicalBlock(pos), sharded_full ? block_pos / cp_size : block_pos});
    }
    return plan;
}

inline const char* cacheGroupTypeName(CacheGroupType group_type) {
    switch (group_type) {
        case CacheGroupType::LINEAR:
            return "LINEAR";
        case CacheGroupType::FULL:
            return "FULL";
        case CacheGroupType::SWA:
            return "SWA";
        case CacheGroupType::REQUEST_STATE:
            return "REQUEST_STATE";
    }
    return "UNKNOWN";
}

inline CacheGroupPolicy defaultCacheGroupPolicy(CacheGroupType group_type) {
    CacheGroupPolicy policy;
    policy.group_type          = group_type;
    policy.enable_prefix_reuse = group_type == CacheGroupType::FULL || group_type == CacheGroupType::LINEAR;
    policy.active_tail_blocks  = group_type == CacheGroupType::LINEAR ? 1 : (group_type == CacheGroupType::SWA ? 2 : 0);
    if (group_type == CacheGroupType::FULL) {
        policy.cp_mapping = CpBlockMappingMode::BLOCK_ROUND_ROBIN;
    } else if (group_type == CacheGroupType::SWA) {
        policy.cp_mapping = CpBlockMappingMode::COMPACT_LAST_RANK;
    }
    return policy;
}

// BlockTree only creates group sets for groups whose blocks can be reused by
// later requests. Keep this predicate shared by layout planning and PP
// topology capture so they cannot disagree about group-set membership.
inline bool cacheGroupParticipatesInBlockTree(const CacheGroupPolicy& policy) {
    return policy.enable_prefix_reuse;
}

// A group belongs to the KV cache event publication completeness set only when
// it participates in prefix reuse AND materializes every block position.
// Tail-sparse groups (active_tail_blocks > 0, i.e. LINEAR/SWA keep only their
// tail blocks) never hold full block chains, so counting them as required
// would suppress publication for almost every key.
inline bool cacheGroupPublishesPrefixChain(const CacheGroupPolicy& policy) {
    return cacheGroupParticipatesInBlockTree(policy) && policy.active_tail_blocks == 0;
}

// Reusable groups report their own resident components. Tag exclusions and
// memory placement are validated before attaching to the cache tree.
inline bool cacheGroupPublishesEvents(const CacheGroupPolicy& policy) {
    return policy.enable_prefix_reuse;
}

}  // namespace rtp_llm
