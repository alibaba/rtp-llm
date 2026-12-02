#pragma once

#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSetResource.h"

namespace rtp_llm {

class GroupSet;
enum class CacheCopyError : uint8_t;

// Snapshots are immutable once published. Readers pin the old snapshot while
// a group migrates, so an in-flight read can outlive a change of serving tier.
struct PrefillDeviceCheckpoint {
    struct Backing {
        Backing(std::shared_ptr<GroupSet> group, Tier medium);
        ~Backing();
        Backing(const Backing&) = delete;
        std::shared_ptr<GroupSet> group;
        Tier                      medium;
        BlockIdxType              block;
    };
    struct Page {
        Page(std::string tag, std::shared_ptr<Backing> backing);
        Tier tier() const {
            return backing ? backing->medium : Tier::DEVICE;
        }
        bool available() const {
            return in_tree && (backing ? !isNullBlockIdx(backing->block) : pool && !isNullBlockIdx(id));
        }
        Page                     retain() const;
        std::shared_ptr<Backing> backing;
        Tier                     source_tier{Tier::DEVICE};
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
    CacheCopyError                                 checkpoint_read_error{};  // Protected by the tree mutex.
};

}  // namespace rtp_llm
