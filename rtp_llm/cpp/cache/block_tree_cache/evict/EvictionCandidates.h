#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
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
public:
    struct RankedNode {
        TreeNode*                     node;
        std::pair<uint64_t, uint64_t> priority;

        bool operator<(const RankedNode& other) const noexcept;
    };

private:
    struct RejectedPrefix {
        const std::unordered_set<TreeNode*>& rejected_candidates;
        std::optional<RankedNode>            boundary;
    };

public:
    class RejectedPrefixScope {
    public:
        RejectedPrefixScope(std::optional<RejectedPrefix>& rejected_prefix,
                            std::unordered_set<TreeNode*>& rejected_candidates);
        ~RejectedPrefixScope() noexcept;
        RejectedPrefixScope(const RejectedPrefixScope&) = delete;

    private:
        std::optional<RejectedPrefix>& rejected_prefix_;
    };

    struct DropRejections {
        std::unordered_set<TreeNode*>      rejected_candidates;
        std::optional<RejectedPrefixScope> rejected_prefix_scope;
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

    size_t groupSetId() const {
        return group_set_id_;
    }

    std::optional<RankedNode> chooseDropVictim(DropRejections&                       rejections,
                                               const std::function<bool(TreeNode*)>& can_reclaim,
                                               EvictionVictimCounters*               counters,
                                               bool                                  remember_rejected_prefix,
                                               TreeNode*                             previous_candidate);

private:
    class Heap {
        using RankedNodes = std::set<RankedNode>;

    public:
        using const_iterator = RankedNodes::const_iterator;

        class ParentCandidateCursor;

        explicit Heap(EvictionPolicy policy);
        Heap(const Heap&)            = delete;
        Heap& operator=(const Heap&) = delete;

        void upsert(TreeNode* node, const CandidateMeta& meta);
        bool updateIfPresent(TreeNode* node, const CandidateMeta& meta);
        void erase(TreeNode* node);
        std::optional<RankedNode> best(const std::function<bool(TreeNode*)>& can_evict) const;
        std::optional<RankedNode> bestForDrop(const std::function<bool(TreeNode*)>& can_evict,
                                              std::unordered_set<TreeNode*>&        rejected_candidates,
                                              std::optional<RejectedPrefixScope>*   rejected_prefix_scope,
                                              TreeNode*                             previous_candidate);
        const_iterator begin() const {
            return ranked_nodes_.cbegin();
        }
        const_iterator end() const {
            return ranked_nodes_.cend();
        }
        bool isSkippingRejectedPrefix() const noexcept {
            return rejected_prefix_.has_value();
        }

        std::vector<TreeNode*> nodes() const {
            std::vector<TreeNode*> nodes;
            nodes.reserve(positions_by_node_.size());
            for (const auto& [node, position] : positions_by_node_) {
                nodes.push_back(node);
            }
            return nodes;
        }

        bool   contains(TreeNode* node) const;
        size_t size() const;

    private:
        void shrinkRejectedPrefixForAdmission(const_iterator position);

        RankedNode rankNode(TreeNode* node, const CandidateMeta& meta) const;

        EvictionPolicy                                       policy_;
        RankedNodes                                          ranked_nodes_;
        std::unordered_map<TreeNode*, RankedNodes::iterator> positions_by_node_;
        std::optional<RejectedPrefix>                        rejected_prefix_;
    };

    void eraseInvalidCandidate(TreeNode* node);

    const BlockTree& tree_;
    size_t           group_set_id_;
    Tier             source_tier_;
    Heap             heap_;
};

}  // namespace rtp_llm
