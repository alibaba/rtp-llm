#pragma once

#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/events/KVCacheEventPublisher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/TreeNode.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferTypes.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"

namespace rtp_llm {

class BlockTreeEvictor;

struct ReusableGroupLocation {
    size_t group_set_id{0};
    size_t member_group_id{0};
};

using ReusableGroupLocations = std::unordered_map<std::string, ReusableGroupLocation>;

struct BlockTreeReplacedCandidate {
    TreeNode* node;
    size_t    group_set_id;
    Tier      source_tier;
};

struct BlockTreeInsertResult {
    std::vector<TreeNode*>                                 path;
    std::vector<TreeNode*>                                 inserted_nodes;
    std::vector<std::pair<TreeNode*, std::vector<size_t>>> adopted_nodes;
    // Replaced FULL resources; old-tier heap erasure tolerates absent entries. Consumed under the cache mutex.
    std::vector<BlockTreeReplacedCandidate> replaced_candidates;
    std::vector<TransferDescriptor> revoked_evictions;
    // Borrowed from the tree; consumed under the BlockTreeCache mutex.
    std::vector<TreeNode*> newly_resident_nodes;
    // Number of logical GroupSetResources the tree took BLOCK_CACHE ownership of.
    size_t accepted_resource_count{0};
    size_t resident_prefix_length{0};
    bool hard_stop{false};
};

struct BlockTreeNodeRangeResult {
    size_t visited{0};
    size_t next_cursor{0};
    size_t tree_size{0};
    bool   cycle_complete{false};
};

class BlockTree {
public:
    explicit BlockTree(std::vector<GroupSetPtr> group_sets, size_t num_dp_ranks = 1);
    ~BlockTree();

    std::vector<TreeNode*> findNode(const CacheKeysType& cache_keys, size_t dp_rank = 0) const;

    bool isLeafAtTier(const TreeNode* node, size_t group_set_id, Tier tier) const;

    // Normal inserts account the visited path; writeback only leaves new nodes unaccounted.
    BlockTreeInsertResult insertNode(const CacheKeysType&                              cache_keys,
                                     const std::vector<std::vector<GroupSetResource>>& resources,
                                     bool                                              collect_path,
                                     bool                                              is_resident,
                                     bool                                              is_writeback = false,
                                     size_t                                            dp_rank      = 0);

    void      referenceNodeForNonOwnerTransfer(TreeNode* node);
    bool      isRemovable(TreeNode* node) const;
    void      removePendingNodes(const std::unordered_map<TreeNode*, size_t>& nodes);
    TreeNode* removeNodeAndEmptyAncestors(TreeNode* node);

    TreeNode* root(size_t dp_rank = 0) const {
        return roots_.at(dp_rank).get();
    }
    size_t numDpRanks() const {
        return roots_.size();
    }
    bool isRoot(const TreeNode* node) const;
    const std::vector<GroupSetPtr>& groupSets() const {
        return group_sets_;
    }
    const ReusableGroupLocation* reusableGroupLocation(std::string_view group_tag) const;
    size_t                       reusableGroupCount() const {
        return reusable_group_locations_.size();
    }
    size_t size() const {
        return node_pool_.size();
    }
    CacheKeysType cacheKeys() const;
    int64_t keyVersion() const {
        return key_version_;
    }

    // Diagnostic-only bounded walk over node_pool_[cursor, min(cycle_end_index, size())).
    // The caller must hold BlockTreeCache::mutex_
    BlockTreeNodeRangeResult visitNodeRangeLocked(size_t                                      cursor,
                                                  size_t                                      cycle_end_index,
                                                  size_t                                      max_nodes,
                                                  const std::function<void(const TreeNode&)>& visitor) const;

    // All publication operations require the owning BlockTreeCache mutex.
    // Complete, matchable DEVICE components are advertised independently.
    void setEventPublisher(KVCacheEventPublisherPtr publisher, const std::vector<std::string>& required_group_tags);
    KVCacheSnapshot logicalCacheSnapshot() const;
    void            refreshPublishedState(const TreeNode* node);

private:
    void                               removePublishedKey(CacheKeyType key);
    KVCacheEventPublisherPtr           event_publisher_;
    std::vector<ReusableGroupLocation> publication_groups_;
    std::unordered_map<CacheKeyType, std::vector<size_t>> published_groups_;
    int64_t                            publication_version_{-1};

    friend class BlockTreeEvictor;

    BlockTreeInsertResult insertNodeImpl(const CacheKeysType&                              cache_keys,
                                         const std::vector<std::vector<GroupSetResource>>& resources,
                                         bool                                              collect_path,
                                         bool                                              is_resident,
                                         bool                                              is_writeback,
                                         size_t                                            dp_rank);

    bool      canReleaseNode(TreeNode* node) const;
    void      removeNode(TreeNode* node);
    TreeNode* createNode(CacheKeyType key, TreeNode* parent, const std::vector<GroupSetResource>& resources);
    void      releaseNode(TreeNode* node);
    std::unordered_map<CacheKeyType, std::unique_ptr<TreeNode>>&       pendingNodePoolForRank(size_t dp_rank);
    const std::unordered_map<CacheKeyType, std::unique_ptr<TreeNode>>& pendingNodePoolForRank(size_t dp_rank) const;

    std::vector<GroupSetPtr>                                            group_sets_;
    ReusableGroupLocations                                              reusable_group_locations_;
    std::vector<std::unique_ptr<TreeNode>>                              roots_;
    std::deque<std::unique_ptr<TreeNode>>                               node_pool_;
    std::unordered_map<CacheKeyType, std::unique_ptr<TreeNode>>         pending_node_pool_;
    std::vector<std::unordered_map<CacheKeyType, std::unique_ptr<TreeNode>>> extra_pending_node_pools_;
    // Indexed together with node_pool_ for contiguous snapshot copies.
    CacheKeysType cache_keys_;
    int64_t       key_version_{-1};
};

}  // namespace rtp_llm
