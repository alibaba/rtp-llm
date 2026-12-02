#pragma once

#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSetResource.h"

namespace rtp_llm {

// A complete device-only checkpoint owns one private page for each model group.
// The canonical loader and tier mover consume group_set_resources exclusively.
struct PrefillDeviceCheckpoint {
    struct Page {
        Page(std::string tag, BlockIdxType id, std::shared_ptr<DeviceBlockPool> pool);
        Page(const Page&)     = delete;
        Page(Page&&) noexcept = default;
        ~Page();
        void promote();

        std::string                      tag;
        BlockIdxType                     id;
        std::shared_ptr<DeviceBlockPool> pool;
        bool                             in_tree{false};
    };
    size_t                         endpoint{0};
    CacheKeysType                  canonical_path;
    CacheKeyType                   key{0};
    std::vector<int>               edge_tokens;
    std::vector<Page>              pages;
    // Completed slots preceding the private terminal page that still fall inside a fixed group's read window.
    std::vector<std::pair<size_t, Page>> history_pages;
    std::vector<TaggedBlockIdPair> history_copies;
};

struct TreeNode {
    CacheKeyType                                cache_key{0};
    size_t                                      index{std::numeric_limits<size_t>::max()};
    std::vector<int>                            token_ids;
    std::unordered_map<CacheKeyType, TreeNode*> children;
    TreeNode*                                   parent{nullptr};
    std::vector<GroupSetResource>               group_set_resources;
    std::shared_ptr<const PrefillDeviceCheckpoint> prefill_checkpoint;
    size_t                                      non_owner_transfer_ref_count{0};
    bool                                        is_resident{false};  // Must never change from true to false.
};

}  // namespace rtp_llm
