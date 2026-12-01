#include "rtp_llm/cpp/distribute/context_parallel/CpManager.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/distribute/context_parallel/CpCacheStorePlan.h"

namespace rtp_llm {
namespace {

int tokenEnd(size_t count, int stride) {
    if (count > static_cast<size_t>(std::numeric_limits<int>::max() / stride)) {
        throw std::overflow_error("cache key coverage exceeds token range");
    }
    return static_cast<int>(count) * stride;
}

}  // namespace

CpManager::CpManager(const ParallelismConfig& parallelism): CpManager(parallelism.tp_rank, parallelism.tp_size) {}

CpManager::CpManager(int64_t cp_rank, int64_t cp_size): cp_rank_(cp_rank), cp_size_(cp_size) {}

CpManager::CacheProjection CpManager::projectCache(const CacheConfig& cache) const {
    if (!cache.local_kv_cache_sharded || cp_size_ <= 1) {
        return projectUnshardedCache(cache);
    }
    if (cp_size_ > std::numeric_limits<int>::max() || cp_rank_ < 0 || cp_rank_ >= cp_size_) {
        throw std::invalid_argument("invalid CP endpoint rank or size");
    }
    return {cache, static_cast<int>(cp_rank_), static_cast<int>(cp_size_)};
}

CpManager::CacheProjection CpManager::projectRemoteCache(const CacheConfig& cache, int rank, int width) {
    if (width <= 0 || rank < 0 || rank >= width) {
        throw std::invalid_argument("invalid remote CP endpoint rank or size");
    }
    return {cache, rank, width};
}

CpManager::CacheProjection CpManager::projectUnshardedCache(const CacheConfig& cache) {
    return {cache, 0, 1};
}

CpManager::CacheProjection::CacheProjection(const CacheConfig& cache, int cp_rank, int cp_size):
    cache_(cache), cp_rank_(cp_rank), cp_size_(cp_size) {
    if (cache_.seq_size_per_block == 0
        || cache_.seq_size_per_block > static_cast<size_t>(std::numeric_limits<int>::max() / cp_size_)) {
        throw std::invalid_argument("CP canonical token stride must fit a positive int");
    }
}

bool CpManager::CacheProjection::usesRoundRobin(const CacheGroupPolicy& group) const {
    return cp_size_ > 1 && group.cp_mapping == CpBlockMappingMode::BLOCK_ROUND_ROBIN;
}

bool CpManager::CacheProjection::usesRoundRobin(const std::string& tag) const {
    return usesRoundRobin(cache_.group(tag).policy);
}

size_t CpManager::CacheProjection::groupLogicalPageTokens(const std::string& tag) const {
    const auto& group = cache_.group(tag);
    return usesRoundRobin(group.policy) ? static_cast<size_t>(canonicalTokenStride()) : group.seqSizePerBlock();
}

size_t CpManager::CacheProjection::groupSlot(const std::string& tag, int global_end) const {
    const int stride = canonicalTokenStride();
    if (global_end <= 0 || global_end % stride != 0) {
        throw std::invalid_argument("invalid canonical coverage boundary");
    }
    const auto& policy = cache_.group(tag).policy;
    const bool  sparse =
        policy.group_type == CacheGroupType::LINEAR
        || (policy.group_type == CacheGroupType::SWA && policy.cp_mapping != CpBlockMappingMode::COMPACT_LAST_RANK);
    return static_cast<size_t>(global_end / stride) * (sparse ? cp_size_ : 1) - 1;
}

int CpManager::CacheProjection::localAllocationTokens(const std::string& tag, int global_end) const {
    if (global_end < 0) {
        throw std::invalid_argument("global token end must be nonnegative");
    }
    if (!usesRoundRobin(tag) || global_end == 0) {
        return global_end;
    }
    const int stripes = 1 + (global_end - 1) / canonicalTokenStride();
    return stripes * static_cast<int>(cache_.seq_size_per_block);
}

int CpManager::CacheProjection::canonicalTokenStride() const {
    return static_cast<int>(cache_.seq_size_per_block) * cp_size_;
}

bool CpManager::CacheProjection::supportsPrecisePrefixReuse() const {
    const size_t stride = canonicalTokenStride();
    for (const auto& group : cache_.groups()) {
        const size_t expected_page = usesRoundRobin(group.policy) ? stride / cp_size_ : stride;
        if (group.policy.group_type == CacheGroupType::FULL && group.seqSizePerBlock() != expected_page) {
            return false;
        }
    }
    return true;
}

int CpManager::CacheProjection::reuseBlockTokens() const {
    if (!isIdentity() && cache_.groupNums() != 0) {
        for (const auto& group : cache_.groups()) {
            if (group.policy.group_type == CacheGroupType::FULL) {
                const size_t tokens = groupLogicalPageTokens(group.tag);
                if (tokens == 0 || tokens > static_cast<size_t>(std::numeric_limits<int>::max())) {
                    throw std::invalid_argument("reuse block tokens must fit a positive int");
                }
                return static_cast<int>(tokens);
            }
        }
    }
    return canonicalTokenStride();
}

int CpManager::CacheProjection::reuseTokens(size_t canonical_keys) const {
    return CpManager::reuseTokens(canonical_keys, reuseBlockTokens());
}

int CpManager::reuseTokens(size_t canonical_keys, int reuse_unit_tokens) {
    if (reuse_unit_tokens <= 0) {
        throw std::invalid_argument("reuse block tokens must be positive");
    }
    return tokenEnd(canonical_keys, reuse_unit_tokens);
}

size_t CpManager::CacheProjection::reusableKeyCount(size_t tokens) const {
    return tokens / reuseBlockTokens();
}

size_t CpManager::CacheProjection::canonicalKeyCount(size_t base_key_count) const {
    return base_key_count / cp_size_;
}

bool CpManager::CacheProjection::isCompleteKeyRange(size_t base_key_count) const {
    return base_key_count % cp_size_ == 0;
}

int CpManager::CacheProjection::coveredEnd(size_t canonical_keys) const {
    return tokenEnd(canonical_keys, canonicalTokenStride());
}

std::vector<int64_t> CpManager::CacheProjection::routeCacheKeys(const std::vector<int64_t>& base_keys) const {
    if (isIdentity()) {
        return base_keys;
    }
    const size_t         count = canonicalKeyCount(base_keys.size());
    std::vector<int64_t> canonical;
    canonical.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        canonical.push_back(base_keys[(i + 1) * cp_size_ - 1]);
    }
    return canonical;
}

std::vector<int64_t> CpManager::CacheProjection::prefixKeys(const std::vector<int64_t>& base_keys,
                                                            size_t                      max_reuse_tokens) const {
    auto keys = routeCacheKeys(base_keys);
    keys.resize(std::min(keys.size(), reusableKeyCount(max_reuse_tokens)));
    return keys;
}

std::vector<CacheStoreBlockPair> CpManager::CacheProjection::storePlan(const CacheGroupPolicy& policy,
                                                                       size_t                  key_count,
                                                                       size_t                  keys_per_group_block,
                                                                       bool                    hybrid,
                                                                       size_t                  publish_start) const {
    return projectCacheStoreBlocks(policy, key_count, keys_per_group_block, hybrid, publish_start, cp_rank_, cp_size_);
}

}  // namespace rtp_llm
