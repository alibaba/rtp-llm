#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheConfig.h"
#include "rtp_llm/cpp/cache/block_tree_cache/TreeNode.h"
#include "rtp_llm/cpp/cache/block_tree_cache/metrics/EvictionMetrics.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferTypes.h"

namespace rtp_llm {

class BlockTree;

bool isEvictable(const BlockTree& tree, const TreeNode& node, size_t group_set_id, Tier source_tier);

struct EvictionTransferBatch {
    std::vector<TransferDescriptor>    descriptors;
    std::vector<EvictionTimingMetrics> timings;
};

class EvictionCandidates {
private:
    struct Entry {
        TreeNode*    node{nullptr};
        uint64_t     primary_key{0};
        uint64_t     secondary_key{0};
        CacheKeyType cache_key{0};
    };

    struct RejectedPrefix {
        const std::unordered_set<TreeNode*>& rejected_candidates;
        std::optional<Entry>                 boundary;
    };

public:
    // A batch-local proof that the current ordered prefix is rejected.
    class RejectedPrefixScope {
    public:
        RejectedPrefixScope(std::optional<RejectedPrefix>& rejected_prefix,
                            std::unordered_set<TreeNode*>& rejected_candidates);
        ~RejectedPrefixScope() noexcept;
        RejectedPrefixScope(const RejectedPrefixScope&) = delete;

    private:
        std::optional<RejectedPrefix>& rejected_prefix_;
    };

    EvictionCandidates(const BlockTree& tree, size_t group_set_id, Tier source_tier, EvictionPolicy policy):
        tree_(tree), group_set_id_(group_set_id), source_tier_(source_tier), heap_(policy) {}

    void admit(TreeNode* node);
    void suspend(TreeNode* node) {
        heap_.erase(node);
    }
    void onMatched(TreeNode* node) {
        heap_.updateIfPresent(node, node->group_set_resources[group_set_id_].candidate_meta);
    }
    size_t size() const {
        return heap_.size();
    }
    std::vector<TreeNode*> nodes() const {
        return heap_.nodes();
    }
    bool hasUnfrozenDeviceCandidate() const;

    EvictionTransferBatch
    chooseTransferVictims(Tier target_tier, size_t max_victim_count, EvictionVictimCounters* counters);

    TreeNode* chooseDropVictim(std::unordered_set<TreeNode*>&        rejected_candidates,
                               const std::function<bool(TreeNode*)>& can_reclaim,
                               std::optional<RejectedPrefixScope>*   rejected_prefix_scope,
                               EvictionVictimCounters*               counters);

private:
    // One ordered entry per candidate, indexed by node. A force-drop batch may
    // remember a rejected prefix without changing heap membership.
    class Heap {
    private:
        struct EntryLess {
            bool operator()(const Entry& a, const Entry& b) const noexcept;
        };
        using OrderedSet = std::set<Entry, EntryLess>;

    public:
        using const_iterator = OrderedSet::const_iterator;

        class ParentCandidateCursor;

        explicit Heap(EvictionPolicy policy);
        Heap(const Heap&)            = delete;
        Heap& operator=(const Heap&) = delete;

        // Insert or replace a node's ordered entry from its candidate meta.
        void upsert(TreeNode* node, const CandidateMeta& meta);
        // Replace an existing entry without admitting a missing node.
        bool updateIfPresent(TreeNode* node, const CandidateMeta& meta);
        // Remove a node's entry if present. Idempotent.
        void erase(TreeNode* node);
        // Read the first matching candidate without changing heap membership.
        std::optional<Entry> best(const std::function<bool(TreeNode*)>& can_evict) const;
        // Select under the cache mutex using only the prefix registered for this
        // batch. The predicate records new rejections before returning false
        // and cannot mutate heap membership or metadata.
        std::optional<Entry> bestForDrop(const std::function<bool(TreeNode*)>& can_evict,
                                         std::unordered_set<TreeNode*>&        rejected_candidates,
                                         std::optional<RejectedPrefixScope>*   rejected_prefix_scope = nullptr);
        // Ordered read-only traversal under the cache mutex. Advance before erasing
        // the current entry; no other entry may be erased, inserted or reordered.
        // Iterators must not survive unlock, rollback or a cascading direct drop.
        const_iterator begin() const {
            return ordered_.cbegin();
        }
        const_iterator end() const {
            return ordered_.cend();
        }
        bool isSkippingRejectedPrefix() const noexcept {
            return rejected_prefix_.has_value();
        }

        // Collect all current nodes. Used for read-only capacity queries.
        std::vector<TreeNode*> nodes() const {
            std::vector<TreeNode*> nodes;
            nodes.reserve(index_.size());
            for (const auto& index_entry : index_) {
                nodes.push_back(index_entry.first);
            }
            return nodes;
        }

        bool   contains(TreeNode* node) const;
        size_t size() const;

    private:
        void shrinkRejectedPrefixForAdmission(const_iterator position);

        // Build the ordered entry (primary/secondary keys) from meta per policy.
        Entry makeEntry(TreeNode* node, const CandidateMeta& meta) const;

        EvictionPolicy                                      policy_;
        OrderedSet                                          ordered_;
        std::unordered_map<TreeNode*, OrderedSet::iterator> index_;
        std::optional<RejectedPrefix>                       rejected_prefix_;
    };

    void eraseInvalidCandidate(TreeNode* node);

    const BlockTree& tree_;
    size_t           group_set_id_;
    Tier             source_tier_;
    Heap             heap_;
};

}  // namespace rtp_llm
