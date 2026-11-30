#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTree.h"
#include "rtp_llm/cpp/cache/block_tree_cache/metrics/BlockTreeCacheMetricsReporter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/BlockTreeEvictor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/StorageBackend.h"

namespace rtp_llm {

class BlockTreeStorer {
public:
    using PreOffloadHook = std::function<void()>;

    BlockTreeStorer(BlockTree*                      tree,
                    BlockTreeEvictor&               evictor,
                    BlockTreeCacheMetricsReporter&  metrics_reporter,
                    std::shared_ptr<StorageBackend> storage_backend,
                    std::function<void()>           schedule_capacity_check);

    // Thread-safe registration for out-of-band device-state producers (e.g.
    // async GDN commit side-stream) that must settle before linear blocks are
    // published for D2H eviction or remote StorageBackend offload.
    static uint64_t registerPreOffloadHook(PreOffloadHook hook);
    static void     unregisterPreOffloadHook(uint64_t handle);

    void setPreOffloadHook(PreOffloadHook hook);

    StorageWriteTask storeLocked(const CacheKeysType&                              cache_keys,
                                 const std::vector<std::vector<GroupSetResource>>& resources,
                                 Tier                                              target_tier,
                                 bool                                              is_resident,
                                 size_t&                                           resident_prefix_length,
                                 std::optional<int64_t>                            request_id         = {},
                                 size_t                                            remote_reuse_begin = 0,
                                 size_t                                            remote_reuse_end   = 0);

private:
    void           invokePreOffloadHooks();
    void           publishDeviceLocked(const CacheKeysType&                              cache_keys,
                                       const std::vector<std::vector<GroupSetResource>>& resources,
                                       bool                                              is_resident,
                                       size_t&                                           resident_prefix_length);
    StorageRequest makeStorageRequest(const CacheKeysType&                              cache_keys,
                                      const std::vector<std::vector<GroupSetResource>>& resources,
                                      const std::optional<int64_t>&                     request_id,
                                      size_t                                            remote_reuse_begin,
                                      size_t                                            remote_reuse_end) const;

    BlockTree*                      tree_;
    BlockTreeEvictor&               evictor_;
    BlockTreeCacheMetricsReporter&  metrics_reporter_;
    std::shared_ptr<StorageBackend> storage_backend_;
    std::function<void()>           schedule_capacity_check_;
    bool                            has_linear_group_{false};
    mutable std::mutex              pre_offload_hook_mutex_;
    PreOffloadHook                  pre_offload_hook_;
};

}  // namespace rtp_llm
