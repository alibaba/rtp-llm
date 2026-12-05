#include "rtp_llm/cpp/cache/block_tree_cache/evict/SharedEvictionCandidates.h"

#include <chrono>

namespace rtp_llm {

std::optional<EvictionDropTask> SharedEvictionCandidates::chooseDropTask(
    std::vector<EvictionCandidates::DropRejections>&                         rejections_by_candidate_set,
    const std::function<EvictionVictimCounters*(size_t)>&                    counters_for,
    const std::function<bool(size_t, TreeNode*)>&                            can_reclaim_primary,
    const std::function<std::optional<EvictionDropTask>(size_t, TreeNode*)>& plan_drop) const {
    if (rejections_by_candidate_set.empty()) {
        rejections_by_candidate_set = std::vector<EvictionCandidates::DropRejections>(candidate_sets_.size());
    }
    std::optional<EvictionDropTask>               coldest_task;
    std::optional<EvictionCandidates::RankedNode> coldest_candidate;
    for (size_t i = 0; i < candidate_sets_.size(); ++i) {
        auto&      candidates  = *candidate_sets_[i];
        const auto can_reclaim = [&](TreeNode* node) { return can_reclaim_primary(candidates.groupSetId(), node); };
        auto*      counters    = counters_for(candidates.groupSetId());
        TreeNode*  previous_candidate = nullptr;
        while (const auto candidate = candidates.chooseDropVictim(
                   rejections_by_candidate_set[i], can_reclaim, counters, true, previous_candidate)) {
            if (coldest_candidate && !(*candidate < *coldest_candidate)) {
                break;
            }
            const auto start = counters ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            auto task = plan_drop(candidates.groupSetId(), candidate->node);
            if (counters) {
                counters->latency_sum_ns +=
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
                        .count();
            }
            if (task) {
                coldest_task      = std::move(task);
                coldest_candidate = candidate;
                break;
            }
            if (counters) {
                ++counters->skipped[static_cast<size_t>(EvictionCandidateSkipReason::NOT_RECLAIMABLE)];
            }
            rejections_by_candidate_set[i].rejected_candidates.insert(candidate->node);
            previous_candidate = candidate->node;
        }
    }
    return coldest_task;
}

}  // namespace rtp_llm
