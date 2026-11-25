#include "rtp_llm/cpp/cache/CPSlotMapper.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "rtp_llm/cpp/cache/CacheConfig.h"

namespace rtp_llm {

CPSlotMapper::CPSlotMapper(): cp_rank_(0), cp_size_(1), block_size_(1), virtual_block_size_(1) {}

CPSlotMapper::CPSlotMapper(int cp_rank, int cp_size, int block_size):
    cp_rank_(cp_rank), cp_size_(cp_size), block_size_(block_size), virtual_block_size_(0) {
    if (cp_size <= 0) {
        throw std::invalid_argument("CPSlotMapper cp_size must be positive");
    }
    if (block_size <= 0) {
        throw std::invalid_argument("CPSlotMapper block_size must be positive");
    }
    if (cp_rank < 0 || cp_rank >= cp_size) {
        throw std::invalid_argument("CPSlotMapper cp_rank out of range");
    }
    if (block_size > std::numeric_limits<int>::max() / cp_size) {
        throw std::invalid_argument("CPSlotMapper virtual block size exceeds int range");
    }
    virtual_block_size_ = block_size * cp_size;
}

bool CPSlotMapper::blockRoundRobinGroup(const CacheConfig& config, std::string_view tag) const {
    const auto mapping = config.group(tag).policy.cp_mapping;
    return isSharded() && mapping == CpBlockMappingMode::BLOCK_ROUND_ROBIN;
}

bool CPSlotMapper::compactLastRankGroup(const CacheConfig& config, std::string_view tag) const {
    const auto mapping = config.group(tag).policy.cp_mapping;
    return isSharded() && mapping == CpBlockMappingMode::COMPACT_LAST_RANK;
}

int CPSlotMapper::localBlockCount(int seq_len) const {
    if (seq_len <= 0) {
        return 0;
    }
    // All CP ranks keep the same block count = ceil(total_blocks / cp_size).
    // rank0 is the controller: it allocates blocks and broadcasts block_ids
    // to all ranks.  Using a uniform count simplifies KV cache management.
    int total_blocks = (seq_len + block_size_ - 1) / block_size_;
    return (total_blocks + cp_size_ - 1) / cp_size_;
}

std::optional<size_t> CPSlotMapper::physicalBlockPosition(const CacheGroupPolicy& policy,
                                                          size_t                  logical_position,
                                                          size_t                  logical_count,
                                                          int                     cp_rank,
                                                          int                     cp_size) {
    if (cp_size <= 0) {
        throw std::invalid_argument("CPSlotMapper cp_size must be positive");
    }
    if (cp_rank < 0 || cp_rank >= cp_size) {
        throw std::invalid_argument("CPSlotMapper cp_rank out of range");
    }

    const size_t cp_scale = static_cast<size_t>(cp_size);
    if (policy.cp_mapping == CpBlockMappingMode::BLOCK_ROUND_ROBIN && cp_scale > 1) {
        if (logical_position % cp_scale != static_cast<size_t>(cp_rank)) {
            return std::nullopt;
        }
        return logical_position / cp_scale;
    }
    if (policy.cp_mapping == CpBlockMappingMode::COMPACT_LAST_RANK && cp_scale > 1) {
        const bool is_segment_tail = logical_position % cp_scale == cp_scale - 1;
        const bool is_final_key    = logical_position + 1 == logical_count;
        if (!is_segment_tail && !is_final_key) {
            return std::nullopt;
        }
        return logical_position / cp_scale;
    }
    return logical_position;
}

int CPSlotMapper::effectiveSeqLenForAlloc(int actual_seq_len) const {
    return localBlockCount(actual_seq_len) * block_size_;
}

int CPSlotMapper::effectiveSeqLenForAlloc(const CacheConfig& config, std::string_view tag, int seq_len) const {
    if (!blockRoundRobinGroup(config, tag)) {
        return seq_len;
    }
    return effectiveSeqLenForAlloc(seq_len);
}

size_t CPSlotMapper::logicalSeqSizePerBlock(const CacheConfig& config, std::string_view tag) const {
    if (blockRoundRobinGroup(config, tag)) {
        return static_cast<size_t>(virtual_block_size_);
    }
    return config.group(tag).seqSizePerBlock();
}

int CPSlotMapper::reuseBlockTokens(const CacheConfig& config) const {
    const auto checked_tokens = [](size_t tokens) {
        if (tokens == 0 || tokens > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("CPSlotMapper reuse block tokens must fit a positive int");
        }
        return static_cast<int>(tokens);
    };
    if (isSharded()) {
        for (const auto& group : config.mainTopology().groups()) {
            if (group.policy.group_type == CacheGroupType::FULL) {
                return checked_tokens(group.policy.cp_mapping == CpBlockMappingMode::BLOCK_ROUND_ROBIN ?
                                          static_cast<size_t>(virtual_block_size_) :
                                          group.seqSizePerBlock());
            }
        }
        // LINEAR and SWA groups share the canonical virtual block stride.
        return checked_tokens(static_cast<size_t>(virtual_block_size_));
    }
    return checked_tokens(config.seq_size_per_block);
}

CacheKeysType CPSlotMapper::canonicalCacheKeys(const CacheKeysType& full_keys) const {
    if (!isSharded()) {
        return full_keys;
    }
    CacheKeysType local;
    const int     start = cp_size_ - 1;
    for (int i = start; i < static_cast<int>(full_keys.size()); i += cp_size_) {
        local.push_back(full_keys[static_cast<size_t>(i)]);
    }
    return local;
}

std::vector<CacheStoreBlockPair> CPSlotMapper::buildStorePlan(const CacheConfig& config,
                                                              std::string_view   tag,
                                                              size_t             total_logical_blocks,
                                                              size_t             reuse_block_size,
                                                              bool               use_hybrid) const {
    auto policy = config.group(tag).policy;
    if (!isSharded()) {
        policy.cp_mapping = CpBlockMappingMode::NONE;
    }
    return buildCacheStorePlan(policy, total_logical_blocks, reuse_block_size, use_hybrid, cp_rank_, cp_size_);
}

std::vector<CacheStoreBlockPair> CPSlotMapper::buildStorePlan(CacheGroupType group_type,
                                                              size_t         total_logical_blocks,
                                                              size_t         reuse_block_size,
                                                              bool           use_hybrid) const {
    return buildStorePlan(defaultCacheGroupPolicy(group_type), total_logical_blocks, reuse_block_size, use_hybrid);
}

std::vector<CacheStoreBlockPair> CPSlotMapper::buildStorePlan(const CacheGroupPolicy& policy,
                                                              size_t                  total_logical_blocks,
                                                              size_t                  reuse_block_size,
                                                              bool                    use_hybrid) const {
    return buildCacheStorePlan(policy, total_logical_blocks, reuse_block_size, use_hybrid, cp_rank_, cp_size_);
}

}  // namespace rtp_llm
