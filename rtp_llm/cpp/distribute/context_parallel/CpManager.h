#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "rtp_llm/cpp/cache/CacheGroupType.h"

namespace rtp_llm {

struct CacheConfig;
struct ParallelismConfig;

class CpManager {
public:
    // Scoped view of the caller's existing configuration. Mapping is evaluated
    // on demand, and the view does not borrow the Engine or CpManager.
    class CacheProjection {
    public:
        int cpSize() const {
            return cp_size_;
        }
        bool isIdentity() const {
            return cpSize() == 1;
        }
        bool supportsLinearHistoryReclaim() const {
            return isIdentity();
        }
        bool   usesRoundRobin(const std::string& tag) const;
        size_t groupLogicalPageTokens(const std::string& tag) const;
        // The end of a matched canonical key is exclusive and stride-aligned.
        size_t groupSlot(const std::string& tag, int global_end) const;
        // Capacity at an exclusive token boundary, including a partial final page.
        int                  localAllocationTokens(const std::string& tag, int global_end) const;
        int                  canonicalTokenStride() const;
        int                  reuseBlockTokens() const;
        bool                 supportsPrecisePrefixReuse() const;
        int                  reuseTokens(size_t canonical_keys) const;
        size_t               reusableKeyCount(size_t tokens) const;
        size_t               canonicalKeyCount(size_t base_key_count) const;
        bool                 isCompleteKeyRange(size_t base_key_count) const;
        int                  coveredEnd(size_t canonical_keys) const;
        std::vector<int64_t> routeCacheKeys(const std::vector<int64_t>& base_keys) const;
        std::vector<int64_t> prefixKeys(const std::vector<int64_t>& base_keys, size_t max_reuse_tokens) const;

        std::vector<CacheStoreBlockPair> storePlan(const CacheGroupPolicy& policy,
                                                   size_t                  key_count,
                                                   size_t                  keys_per_group_block,
                                                   bool                    hybrid,
                                                   size_t                  publish_start) const;

    private:
        friend class CpManager;
        CacheProjection(const CacheConfig& cache, int cp_rank, int cp_size);
        bool usesRoundRobin(const CacheGroupPolicy& group) const;

        const CacheConfig& cache_;
        int                cp_rank_;
        int                cp_size_;
    };

    explicit CpManager(const ParallelismConfig& parallelism);
    CpManager(int64_t cp_rank, int64_t cp_size);
    CpManager(const CpManager&)            = delete;
    CpManager& operator=(const CpManager&) = delete;

    CacheProjection        projectCache(const CacheConfig& cache) const;
    static CacheProjection projectRemoteCache(const CacheConfig& cache, int rank, int width);
    static CacheProjection projectUnshardedCache(const CacheConfig& cache);
    static int             reuseTokens(size_t canonical_keys, int reuse_unit_tokens);

private:
    const int64_t cp_rank_;
    const int64_t cp_size_;
};

}  // namespace rtp_llm
