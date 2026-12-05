#include "rtp_llm/cpp/cache/block_tree_cache/evict/EvictionCandidates.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <iterator>
#include <queue>
#include <utility>

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTree.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace {

bool canEvictFromTier(const TreeNode& node, size_t group_set_id, Tier source_tier) {
    const auto& resource = node.group_set_resources[group_set_id];
    return node.parent && !node.is_resident && resource.transfer_state == GroupSetTransferState::IDLE
           && resource.getTopTier() == source_tier;
}

bool satisfiesLeafRequirement(const BlockTree& tree, const TreeNode& node, size_t group_set_id, Tier source_tier) {
    return tree.groupSets()[group_set_id]->groupType() != CacheGroupType::FULL
           || tree.isLeafAtTier(&node, group_set_id, source_tier);
}

class ChooseVictimMetrics {
public:
    explicit ChooseVictimMetrics(EvictionVictimCounters* counters): counters_(counters) {}
    ~ChooseVictimMetrics() {
        finish(false);
    }

    void begin(size_t candidate_count) {
        if (counters_) {
            counters_->candidates_sum += candidate_count;
            start_ = std::chrono::steady_clock::now();
        }
    }
    void finish(bool selected) {
        if (start_) {
            counters_->observed = true;
            ++counters_->calls;
            counters_->selected += selected;
            counters_->latency_sum_ns +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - *start_)
                    .count();
            start_.reset();
        }
    }
    void scan() {
        if (counters_) {
            ++counters_->scanned_candidates;
        }
    }
    void skip(EvictionCandidateSkipReason reason) {
        if (counters_) {
            ++counters_->skipped[static_cast<size_t>(reason)];
        }
    }

private:
    EvictionVictimCounters*                              counters_;
    std::optional<std::chrono::steady_clock::time_point> start_;
};

std::optional<EvictionCandidateSkipReason>
transferSkipReason(const GroupSet& group_set, TreeNode* node, size_t group_set_id, Tier source_tier) {
    const auto& resource = node->group_set_resources[group_set_id];
    if (source_tier == Tier::DEVICE) {
        for (size_t i = 0; i < resource.device_blocks.size(); ++i) {
            const auto block = resource.device_blocks[i];
            if (isNullBlockIdx(block)) {
                continue;
            }
            if (group_set.devicePools()[i]->hasRequestRef(block)) {
                return EvictionCandidateSkipReason::REQUEST_REF;
            }
            if (group_set.devicePools()[i]->isFrozen(block)) {
                return EvictionCandidateSkipReason::FROZEN;
            }
        }
        if (group_set.groupType() == CacheGroupType::FULL
            && std::any_of(node->children.begin(), node->children.end(), [group_set_id](const auto& child) {
                   const auto state = child.second->group_set_resources[group_set_id].transfer_state;
                   return state == GroupSetTransferState::LOAD_PENDING || state == GroupSetTransferState::LOADING;
               })) {
            return EvictionCandidateSkipReason::CHILD_LOADING;
        }
    } else if ((source_tier == Tier::HOST && !isNullBlockIdx(resource.host_block)
                && group_set.hostPool()->isFrozen(resource.host_block))
               || (source_tier == Tier::DISK && !isNullBlockIdx(resource.disk_block)
                   && group_set.diskPool()->isFrozen(resource.disk_block))) {
        return EvictionCandidateSkipReason::FROZEN;
    }
    return std::nullopt;
}

}  // namespace

bool EvictionCandidates::RankedNode::operator<(const RankedNode& other) const noexcept {
    if (priority != other.priority)
        return priority < other.priority;
    if (node->cache_key != other.node->cache_key)
        return node->cache_key < other.node->cache_key;
    return std::less<TreeNode*>{}(node, other.node);
}

EvictionCandidates::Heap::Heap(EvictionPolicy policy): policy_(policy) {}

EvictionCandidates::RejectedPrefixScope::RejectedPrefixScope(std::optional<RejectedPrefix>& rejected_prefix,
                                                             std::unordered_set<TreeNode*>& rejected_candidates):
    rejected_prefix_(rejected_prefix) {
    RTP_LLM_CHECK_WITH_INFO(!rejected_prefix_, "nested rejected-prefix selection on the same heap");
    rejected_prefix_.emplace(RejectedPrefix{rejected_candidates, std::nullopt});
}

EvictionCandidates::RejectedPrefixScope::~RejectedPrefixScope() noexcept {
    rejected_prefix_.reset();
}

void EvictionCandidates::Heap::shrinkRejectedPrefixForAdmission(const_iterator position) {
    if (!rejected_prefix_) {
        return;
    }
    auto& boundary = rejected_prefix_->boundary;
    if (boundary && !(*boundary < *position) && !rejected_prefix_->rejected_candidates.count(position->node)) {
        if (position == begin()) {
            boundary.reset();
        } else {
            boundary = *std::prev(position);
        }
    }
}

EvictionCandidates::RankedNode EvictionCandidates::Heap::rankNode(TreeNode* node, const CandidateMeta& meta) const {
    switch (policy_) {
        case EvictionPolicy::LRU:
            return {node, {meta.last_access_seq, meta.admission_seq}};
        case EvictionPolicy::LFU:
            return {node, {meta.hit_count, meta.last_access_seq}};
        case EvictionPolicy::FIFO:
            return {node, {meta.admission_seq, 0}};
    }
    RTP_LLM_FAIL("unsupported eviction policy: %d", static_cast<int>(policy_));
}

void EvictionCandidates::Heap::upsert(TreeNode* node, const CandidateMeta& meta) {
    if (node == nullptr)
        return;
    if (updateIfPresent(node, meta)) {
        return;
    }
    auto [ranked_position, inserted] = ranked_nodes_.insert(rankNode(node, meta));
    RTP_LLM_CHECK_WITH_INFO(
        inserted, "EvictionCandidates::Heap::upsert failed to insert ranked node=%p", static_cast<void*>(node));
    try {
        const bool indexed = positions_by_node_.emplace(node, ranked_position).second;
        RTP_LLM_CHECK_WITH_INFO(
            indexed, "EvictionCandidates::Heap::upsert failed to index node=%p", static_cast<void*>(node));
    } catch (...) {
        ranked_nodes_.erase(ranked_position);
        throw;
    }
    shrinkRejectedPrefixForAdmission(ranked_position);
}

bool EvictionCandidates::Heap::updateIfPresent(TreeNode* node, const CandidateMeta& meta) {
    auto node_position = positions_by_node_.find(node);
    if (node_position == positions_by_node_.end()) {
        return false;
    }
    auto ranked_handle    = ranked_nodes_.extract(node_position->second);
    ranked_handle.value() = rankNode(node, meta);
    auto result           = ranked_nodes_.insert(std::move(ranked_handle));
    assert(result.inserted);
    node_position->second = result.position;
    shrinkRejectedPrefixForAdmission(result.position);
    return true;
}

void EvictionCandidates::Heap::erase(TreeNode* node) {
    auto node_position = positions_by_node_.find(node);
    if (node_position == positions_by_node_.end())
        return;
    if (rejected_prefix_ && rejected_prefix_->boundary && rejected_prefix_->boundary->node == node) {
        rejected_prefix_->boundary.reset();
    }
    ranked_nodes_.erase(node_position->second);
    positions_by_node_.erase(node_position);
}

std::optional<EvictionCandidates::RankedNode>
EvictionCandidates::Heap::best(const std::function<bool(TreeNode*)>& can_evict) const {
    for (const RankedNode& ranked_node : ranked_nodes_) {
        if (can_evict(ranked_node.node)) {
            return ranked_node;
        }
    }
    return std::nullopt;
}

std::optional<EvictionCandidates::RankedNode>
EvictionCandidates::Heap::bestForDrop(const std::function<bool(TreeNode*)>& can_evict,
                                      std::unordered_set<TreeNode*>&        rejected_candidates,
                                      std::optional<RejectedPrefixScope>*   rejected_prefix_scope,
                                      TreeNode*                             previous_candidate) {
    const bool same_batch = rejected_prefix_ && &rejected_prefix_->rejected_candidates == &rejected_candidates;
    auto       scan_begin = begin();
    if (previous_candidate) {
        scan_begin = std::next(positions_by_node_.at(previous_candidate));
    } else if (same_batch && rejected_prefix_->boundary) {
        scan_begin = ranked_nodes_.upper_bound(*rejected_prefix_->boundary);
    }
    const auto candidate_position =
        std::find_if(scan_begin, end(), [&](const RankedNode& candidate) { return can_evict(candidate.node); });
    if (!previous_candidate && candidate_position != scan_begin
        && (same_batch || (!rejected_prefix_ && rejected_prefix_scope))) {
        if (!rejected_prefix_) {
            rejected_prefix_scope->emplace(rejected_prefix_, rejected_candidates);
        }
        rejected_prefix_->boundary = *std::prev(candidate_position);
    }
    if (candidate_position == end()) {
        return std::nullopt;
    }
    return *candidate_position;
}

// The cache lock keeps the heap stable apart from erasing already visited candidates.
class EvictionCandidates::Heap::ParentCandidateCursor {
public:
    explicit ParentCandidateCursor(const Heap& heap): heap_(heap), next_ranked_node_(heap.ranked_nodes_.begin()) {}
    ParentCandidateCursor(const ParentCandidateCursor&) = delete;

    void addParentCandidate(TreeNode* node, const CandidateMeta& meta) {
        parent_candidates_.push(heap_.rankNode(node, meta));
    }
    TreeNode* takeNextCandidate(bool& from_parents) {
        from_parents =
            !parent_candidates_.empty()
            && (next_ranked_node_ == heap_.ranked_nodes_.end() || parent_candidates_.top() < *next_ranked_node_);
        if (from_parents) {
            TreeNode* node = parent_candidates_.top().node;
            parent_candidates_.pop();
            return node;
        }
        return next_ranked_node_ == heap_.ranked_nodes_.end() ? nullptr : (next_ranked_node_++)->node;
    }
    size_t parentCandidateCount() const {
        return parent_candidates_.size();
    }

private:
    struct RankedNodeGreater {
        bool operator()(const RankedNode& a, const RankedNode& b) const {
            return b < a;
        }
    };
    const Heap&                                                                 heap_;
    RankedNodes::const_iterator                                                 next_ranked_node_;
    std::priority_queue<RankedNode, std::vector<RankedNode>, RankedNodeGreater> parent_candidates_;
};

bool EvictionCandidates::Heap::contains(TreeNode* node) const {
    return positions_by_node_.find(node) != positions_by_node_.end();
}

size_t EvictionCandidates::Heap::size() const {
    return ranked_nodes_.size();
}

bool isEvictable(const BlockTree& tree, const TreeNode& node, size_t group_set_id, Tier source_tier) {
    return canEvictFromTier(node, group_set_id, source_tier)
           && satisfiesLeafRequirement(tree, node, group_set_id, source_tier);
}

void EvictionCandidates::admit(TreeNode* node) {
    if (!canEvictFromTier(*node, group_set_id_, source_tier_)) {
        return;
    }
    if (!satisfiesLeafRequirement(tree_, *node, group_set_id_, source_tier_)) {
        heap_.erase(node);
        return;
    }
    heap_.upsert(node, node->group_set_resources[group_set_id_].candidate_meta);
}

bool EvictionCandidates::hasUnfrozenDeviceCandidate() const {
    const auto& pools = tree_.groupSets()[group_set_id_]->devicePools();
    return heap_
        .best([&](TreeNode* node) {
            const auto& blocks = node->group_set_resources[group_set_id_].device_blocks;
            for (size_t i = 0; i < blocks.size(); ++i) {
                if (!isNullBlockIdx(blocks[i]) && pools[i]->isFrozen(blocks[i])) {
                    return false;
                }
            }
            return true;
        })
        .has_value();
}

void EvictionCandidates::eraseInvalidCandidate(TreeNode* node) {
    const GroupSetResource& resource = node->group_set_resources[group_set_id_];
    RTP_LLM_LOG_ERROR("invalid eviction candidate: node=%p key=%ld group_set_id=%zu source_tier=%s "
                      "top_tier=%s transfer_state=%d",
                      static_cast<void*>(node),
                      node->cache_key,
                      group_set_id_,
                      tierName(source_tier_),
                      tierName(resource.getTopTier()),
                      static_cast<int>(resource.transfer_state));
    heap_.erase(node);
}

EvictionTransferBatch
EvictionCandidates::chooseTransferVictims(Tier target_tier, size_t max_victim_count, EvictionVictimCounters* counters) {
    EvictionTransferBatch batch;
    if (max_victim_count == 0) {
        return batch;
    }
    RTP_LLM_CHECK_WITH_INFO(target_tier != Tier::NONE,
                            "batch victim preparation requires a target tier for eviction: source=%s",
                            tierName(source_tier_));
    Heap::ParentCandidateCursor cursor(heap_);
    size_t                      selected_heap_candidate_count = 0;
    ChooseVictimMetrics         metrics(counters);
    metrics.begin(heap_.size());
    std::unordered_map<TreeNode*, decltype(TreeNode::children)::const_iterator> next_source_child;
    const auto admit_full_parent = [&](TreeNode* child) {
        TreeNode* parent = child->parent;
        if (!canEvictFromTier(*parent, group_set_id_, source_tier_)) {
            return;
        }
        const auto& resource = parent->group_set_resources[group_set_id_];
        if (parent->children.size() > 1) {
            const auto& children   = parent->children;
            const auto  has_source = [&](const auto& sibling) {
                return sibling.second->group_set_resources[group_set_id_].hasTier(source_tier_);
            };
            // Consume one source-tier child per selection, regardless of the siblings' eviction order.
            auto [parent_it, inserted] = next_source_child.try_emplace(parent, children.begin());
            auto& next                 = parent_it->second;
            if (inserted) {
                next = std::find_if(next, children.end(), has_source);
            }
            next = std::find_if(std::next(next), children.end(), has_source);
            if (next != children.end()) {
                return;
            }
        }
        cursor.addParentCandidate(parent, resource.candidate_meta);
    };
    const auto& group_set  = *tree_.groupSets()[group_set_id_];
    const bool  full_group = group_set.groupType() == CacheGroupType::FULL;
    bool        from_parents;
    while (TreeNode* node = cursor.takeNextCandidate(from_parents)) {
        metrics.scan();
        if (const auto reason = transferSkipReason(group_set, node, group_set_id_, source_tier_)) {
            metrics.skip(*reason);
            continue;
        }
        if (!from_parents && !isEvictable(tree_, *node, group_set_id_, source_tier_)) {
            metrics.skip(EvictionCandidateSkipReason::INVALID_CANDIDATE);
            eraseInvalidCandidate(node);
            continue;
        }
        GroupSetResource&  resource = node->group_set_resources[group_set_id_];
        TransferDescriptor desc(node,
                                group_set_id_,
                                /*path_index=*/0,
                                source_tier_,
                                target_tier,
                                resource.getBlocks(source_tier_),
                                /*initial_owner=*/true);
        if (batch.descriptors.empty()) {
            batch.descriptors.reserve(max_victim_count);
            batch.timings.reserve(max_victim_count);
        }
        batch.timings.emplace_back(resource.candidate_meta);
        batch.descriptors.push_back(std::move(desc));
        const bool batch_full = batch.descriptors.size() == max_victim_count;
        if (full_group && !batch_full) {
            admit_full_parent(node);
        }
        metrics.finish(true);
        if (batch_full) {
            break;
        }
        if (counters) {
            selected_heap_candidate_count += !from_parents;
            metrics.begin(heap_.size() - selected_heap_candidate_count + cursor.parentCandidateCount());
        }
    }
    // Count an exhausted scan as one unsuccessful attempt.
    metrics.finish(false);
    return batch;
}

std::optional<EvictionCandidates::RankedNode>
EvictionCandidates::chooseDropVictim(DropRejections&                       rejections,
                                     const std::function<bool(TreeNode*)>& can_reclaim,
                                     EvictionVictimCounters*               counters,
                                     bool                                  remember_rejected_prefix,
                                     TreeNode*                             previous_candidate) {
    auto&               rejected_candidates = rejections.rejected_candidates;
    ChooseVictimMetrics metrics(counters);
    metrics.begin(heap_.size());
    bool       invalid_candidate = false;
    const auto can_evict = [&](TreeNode* node) {
        metrics.scan();
        if (rejected_candidates.count(node)) {
            metrics.skip(EvictionCandidateSkipReason::CACHED_REJECTION);
            return false;
        }
        invalid_candidate = !isEvictable(tree_, *node, group_set_id_, source_tier_);
        if (invalid_candidate) {
            return true;  // Stop the scan so the caller can erase the stale candidate.
        }
        if (!can_reclaim(node)) {
            rejected_candidates.insert(node);
            metrics.skip(EvictionCandidateSkipReason::NOT_RECLAIMABLE);
            return false;
        }
        return true;
    };
    while (const auto ranked_node =
               heap_.bestForDrop(std::ref(can_evict),
                                 rejected_candidates,
                                 remember_rejected_prefix ? &rejections.rejected_prefix_scope : nullptr,
                                 previous_candidate)) {
        if (!invalid_candidate) {
            return ranked_node;
        }
        metrics.skip(EvictionCandidateSkipReason::INVALID_CANDIDATE);
        eraseInvalidCandidate(ranked_node->node);
    }
    return std::nullopt;
}

}  // namespace rtp_llm
