#pragma once

#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSetResource.h"

namespace rtp_llm {

struct TreeNode {
    TreeNode() = default;
    TreeNode(CacheKeyType key, TreeNode* parent_node, size_t group_set_count):
        cache_key(key), parent(parent_node), group_set_resources(group_set_count) {}

    const CacheKeyType                          cache_key{0};
    size_t                                      index{std::numeric_limits<size_t>::max()};
    const std::vector<int>                      token_ids;
    std::unordered_map<CacheKeyType, TreeNode*> children;
    TreeNode*                                   parent{nullptr};
    std::vector<GroupSetResource>               group_set_resources;
    size_t                                      non_owner_transfer_ref_count{0};
    // Tree key version at writeback publication, cleared on the first confirmed Prefill reuse.
    int64_t                                     unaccounted_writeback_version{-1};
    bool                                        is_resident{false};  // Must never change from true to false.
};

}  // namespace rtp_llm
