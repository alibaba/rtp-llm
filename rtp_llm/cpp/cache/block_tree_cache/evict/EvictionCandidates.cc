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

bool EvictionCandidates::Heap::EntryLess::operator()(const Entry& a, const Entry& b) const noexcept {
    // Ascending order: the smallest entry is considered first.
    if (a.primary_key != b.primary_key)
        return a.primary_key < b.primary_key;
    if (a.secondary_key != b.secondary_key)
        return a.secondary_key < b.secondary_key;
    if (a.cache_key != b.cache_key)
        return a.cache_key < b.cache_key;
    return std::less<TreeNode*>{}(a.node, b.node);  // process-local deterministic tie-breaker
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
    if (boundary && !EntryLess{}(*boundary, *position)
        && !rejected_prefix_->rejected_candidates.count(position->node)) {
        if (position == begin()) {
            boundary.reset();
        } else {
            boundary = *std::prev(position);
        }
    }
}

EvictionCandidates::Entry EvictionCandidates::Heap::makeEntry(TreeNode* node, const CandidateMeta& meta) const {
    Entry entry;
    entry.node      = node;
    entry.cache_key = node ? node->cache_key : 0;
    switch (policy_) {
        case EvictionPolicy::LRU:
            entry.primary_key   = meta.last_access_seq;
            entry.secondary_key = meta.admission_seq;
            break;
        case EvictionPolicy::LFU:
            entry.primary_key   = meta.hit_count;
            entry.secondary_key = meta.last_access_seq;
            break;
        case EvictionPolicy::FIFO:
            entry.primary_key   = meta.admission_seq;
            entry.secondary_key = 0;
            break;
    }
    return entry;
}

void EvictionCandidates::Heap::upsert(TreeNode* node, const CandidateMeta& meta) {
    if (node == nullptr)
        return;
    if (updateIfPresent(node, meta)) {
        return;
    }
    auto [ordered_it, inserted] = ordered_.insert(makeEntry(node, meta));
    RTP_LLM_CHECK_WITH_INFO(inserted,
                            "EvictionCandidates::Heap::upsert failed to insert a unique entry for node=%p",
                            static_cast<void*>(node));
    try {
        auto index_result = index_.emplace(node, ordered_it);
        RTP_LLM_CHECK_WITH_INFO(
            index_result.second, "EvictionCandidates::Heap::upsert failed to index node=%p", static_cast<void*>(node));
    } catch (...) {
        ordered_.erase(ordered_it);
        throw;
    }
    shrinkRejectedPrefixForAdmission(ordered_it);
}

bool EvictionCandidates::Heap::updateIfPresent(TreeNode* node, const CandidateMeta& meta) {
    auto index_it = index_.find(node);
    if (index_it == index_.end()) {
        return false;
    }
    auto handle    = ordered_.extract(index_it->second);
    handle.value() = makeEntry(node, meta);
    auto result    = ordered_.insert(std::move(handle));
    assert(result.inserted);
    index_it->second = result.position;
    shrinkRejectedPrefixForAdmission(result.position);
    return true;
}

void EvictionCandidates::Heap::erase(TreeNode* node) {
    auto index_it = index_.find(node);
    if (index_it == index_.end())
        return;
    if (rejected_prefix_ && rejected_prefix_->boundary && rejected_prefix_->boundary->node == node) {
        rejected_prefix_->boundary.reset();
    }
    ordered_.erase(index_it->second);
    index_.erase(index_it);
}

std::optional<EvictionCandidates::Entry>
EvictionCandidates::Heap::best(const std::function<bool(TreeNode*)>& can_evict) const {
    for (const Entry& entry : ordered_) {
        if (can_evict(entry.node)) {
            return entry;
        }
    }
    return std::nullopt;
}

std::optional<EvictionCandidates::Entry>
EvictionCandidates::Heap::bestForDrop(const std::function<bool(TreeNode*)>& can_evict,
                                      std::unordered_set<TreeNode*>&        rejected_candidates,
                                      std::optional<RejectedPrefixScope>*   rejected_prefix_scope) {
    const bool same_batch = rejected_prefix_ && &rejected_prefix_->rejected_candidates == &rejected_candidates;
    const auto first_it =
        same_batch && rejected_prefix_->boundary ? ordered_.upper_bound(*rejected_prefix_->boundary) : begin();
    const auto end_it       = end();
    auto       candidate_it = first_it;
    for (; candidate_it != end_it; ++candidate_it) {
        if (can_evict(candidate_it->node)) {
            break;
        }
    }
    if (candidate_it != first_it && (same_batch || (!rejected_prefix_ && rejected_prefix_scope))) {
        if (!rejected_prefix_) {
            rejected_prefix_scope->emplace(rejected_prefix_, rejected_candidates);
        }
        rejected_prefix_->boundary = *std::prev(candidate_it);
    }
    if (candidate_it == end_it) {
        return std::nullopt;
    }
    return *candidate_it;
}

// The cache lock keeps the heap stable apart from erasing already visited entries.
class EvictionCandidates::Heap::ParentCandidateCursor {
public:
    explicit ParentCandidateCursor(const Heap& heap): heap_(heap), next_heap_entry_(heap.ordered_.begin()) {}
    ParentCandidateCursor(const ParentCandidateCursor&) = delete;

    void addParentCandidate(TreeNode* node, const CandidateMeta& meta) {
        parent_candidates_.push(heap_.makeEntry(node, meta));
    }
    TreeNode* takeNextCandidate(bool& from_parents) {
        from_parents =
            !parent_candidates_.empty()
            && (next_heap_entry_ == heap_.ordered_.end() || EntryLess{}(parent_candidates_.top(), *next_heap_entry_));
        if (from_parents) {
            TreeNode* node = parent_candidates_.top().node;
            parent_candidates_.pop();
            return node;
        }
        return next_heap_entry_ == heap_.ordered_.end() ? nullptr : (next_heap_entry_++)->node;
    }
    size_t parentCandidateCount() const {
        return parent_candidates_.size();
    }

private:
    struct EntryGreater {
        bool operator()(const Entry& a, const Entry& b) const {
            return EntryLess{}(b, a);
        }
    };
    const Heap&                                                  heap_;
    OrderedSet::const_iterator                                   next_heap_entry_;
    std::priority_queue<Entry, std::vector<Entry>, EntryGreater> parent_candidates_;
};

bool EvictionCandidates::Heap::contains(TreeNode* node) const {
    return index_.find(node) != index_.end();
}

size_t EvictionCandidates::Heap::size() const {
    return ordered_.size();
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

TreeNode* EvictionCandidates::chooseDropVictim(std::unordered_set<TreeNode*>&        rejected_candidates,
                                               const std::function<bool(TreeNode*)>& can_reclaim,
                                               std::optional<RejectedPrefixScope>*   rejected_prefix_scope,
                                               EvictionVictimCounters*               counters) {
    ChooseVictimMetrics metrics(counters);
    metrics.begin(heap_.size());
    bool       invalid   = false;
    const auto can_evict = [&](TreeNode* node) {
        metrics.scan();
        if (rejected_candidates.count(node)) {
            metrics.skip(EvictionCandidateSkipReason::CACHED_REJECTION);
            return false;
        }
        invalid = !isEvictable(tree_, *node, group_set_id_, source_tier_);
        if (invalid) {
            return true;  // Stop the scan so the caller can erase the stale entry.
        }
        if (!can_reclaim(node)) {
            rejected_candidates.insert(node);
            metrics.skip(EvictionCandidateSkipReason::NOT_RECLAIMABLE);
            return false;
        }
        return true;
    };
    std::optional<Entry> entry;
    while (true) {
        entry = heap_.bestForDrop(std::ref(can_evict), rejected_candidates, rejected_prefix_scope);
        if (!entry) {
            return nullptr;
        }
        if (!invalid) {
            break;
        }
        metrics.skip(EvictionCandidateSkipReason::INVALID_CANDIDATE);
        eraseInvalidCandidate(entry->node);
    }

    metrics.finish(true);
    return entry->node;
}

}  // namespace rtp_llm
