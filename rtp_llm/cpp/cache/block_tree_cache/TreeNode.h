#pragma once

#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSetResource.h"

namespace rtp_llm {

struct TreeNode {
    CacheKeyType                                cache_key{0};
    size_t                                      index{std::numeric_limits<size_t>::max()};
    std::vector<int>                            token_ids;
    std::unordered_map<CacheKeyType, TreeNode*> children;
    TreeNode*                                   parent{nullptr};
    std::vector<GroupSetResource>               group_set_resources;
    size_t                                      non_owner_transfer_ref_count{0};
    bool                                        is_resident{false};  // Must never change from true to false.

    // A partial payload replacement can leave groups from different producers.
    CacheBlockOrigin blockOrigin() const {
        CacheBlockOrigin value = CacheBlockOrigin::Unknown;
        bool have_value = false;
        for (const auto& resource : group_set_resources) {
            if (resource.getTopTier() == Tier::NONE) {
                continue;
            }
            if (have_value && value != resource.origin) {
                return CacheBlockOrigin::Unknown;
            }
            value = resource.origin;
            have_value = true;
        }
        return value;
    }
};

}  // namespace rtp_llm
