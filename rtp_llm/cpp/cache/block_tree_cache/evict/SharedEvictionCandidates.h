#pragma once

#include <functional>
#include <optional>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/evict/EvictionCandidates.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/EvictionTask.h"

namespace rtp_llm {

class IBlockPool;
class SharedEvictionCandidates {
public:
    SharedEvictionCandidates(const IBlockPool* pool, std::vector<EvictionCandidates*> candidate_sets):
        pool_(pool), candidate_sets_(std::move(candidate_sets)) {}

    bool usesPool(const IBlockPool* pool) const {
        return pool_ == pool;
    }

    std::optional<EvictionDropTask>
    chooseDropTask(std::vector<EvictionCandidates::DropRejections>&                         rejections_by_candidate_set,
                   const std::function<EvictionVictimCounters*(size_t)>&                    counters_for,
                   const std::function<bool(size_t, TreeNode*)>&                            can_reclaim_primary,
                   const std::function<std::optional<EvictionDropTask>(size_t, TreeNode*)>& plan_drop) const;

private:
    const IBlockPool*                pool_;
    std::vector<EvictionCandidates*> candidate_sets_;
};

}  // namespace rtp_llm
