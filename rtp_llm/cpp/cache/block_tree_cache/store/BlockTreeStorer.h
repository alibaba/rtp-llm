#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTree.h"
#include "rtp_llm/cpp/cache/block_tree_cache/metrics/BlockTreeCacheMetricsReporter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/BlockTreeEvictor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/StorageBackend.h"

namespace rtp_llm {

class BlockTreeStorer {
public:
    // Invoked with the shared cache mutex held.
    BlockTreeStorer(BlockTree*                      tree,
                    BlockTreeEvictor&               evictor,
                    BlockTreeCacheMetricsReporter&  metrics_reporter,
                    std::shared_ptr<StorageBackend> storage_backend,
                    std::function<void()>           schedule_capacity_check);

    StorageWriteTask storeLocked(const CacheKeysType&                              cache_keys,
                                 const std::vector<std::vector<GroupSetResource>>& resources,
                                 Tier                                              target_tier,
                                 bool                                              is_resident,
                                 size_t&                                           resident_prefix_length,
                                 std::optional<int64_t>                            request_id         = {},
                                 size_t                                            remote_reuse_begin = 0,
                                 size_t                                            remote_reuse_end   = 0,
                                 const ReuseAccounting&                            accounting         = {},
                                 size_t                                            dp_rank            = 0);

    size_t           publishDeviceLocked(const CacheKeysType&                              cache_keys,
                                         const std::vector<std::vector<GroupSetResource>>& resources,
                                         bool                                              is_resident,
                                         bool                                              is_writeback = false,
                                         const ReuseAccounting&                            accounting   = {},
                                         size_t                                            dp_rank      = 0);
    StorageWriteTask preparePublishedWriteLocked(const CacheKeysType& keys, const std::vector<TreeNode*>& path) const;

private:
    std::vector<StorageBlockHandle> deviceHandles(const std::vector<GroupSetResource>& groups) const;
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
};

}  // namespace rtp_llm
