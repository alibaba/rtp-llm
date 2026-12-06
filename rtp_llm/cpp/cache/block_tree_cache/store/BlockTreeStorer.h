#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTree.h"
#include "rtp_llm/cpp/cache/block_tree_cache/metrics/BlockTreeCacheMetricsReporter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/BlockTreeEvictor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/StorageBackend.h"

namespace rtp_llm {

class BlockTreeStorer {
public:
    // Invoked with the shared cache mutex held.
    using SettledFn = std::function<void(bool check_watermark)>;

    BlockTreeStorer(BlockTree*                      tree,
                    BlockTreeEvictor&               evictor,
                    BlockTreeCacheMetricsReporter&  metrics_reporter,
                    std::shared_ptr<StorageBackend> storage_backend,
                    SettledFn                       settled);

    StorageWriteTask storeLocked(const CacheKeysType&                              cache_keys,
                                 const std::vector<std::vector<GroupSetResource>>& resources,
                                 Tier                                              target_tier,
                                 bool                                              is_resident,
                                 size_t&                                           resident_prefix_length,
                                 std::optional<int64_t>                            request_id         = {},
                                 size_t                                            remote_reuse_begin = 0,
                                 size_t                                            remote_reuse_end   = 0,
                                 const std::vector<CacheBlockOrigin>& block_origins = {});

    // Append an already-resolved complete group, without inserting tree nodes
    // or importing tier/eviction metadata into a remote-only publication.
    static void appendDeviceGroup(std::vector<StorageBlockHandle>& handles,
                                  const std::string* tags, const BlockIdxType* blocks, size_t count);

private:
    void           publishDeviceLocked(const CacheKeysType&                              cache_keys,
                                       const std::vector<std::vector<GroupSetResource>>& resources,
                                       bool                                              is_resident,
                                       size_t&                                           resident_prefix_length,
                                       const std::vector<CacheBlockOrigin>& block_origins);
    StorageRequest makeStorageRequest(const CacheKeysType&                              cache_keys,
                                      const std::vector<std::vector<GroupSetResource>>& resources,
                                      const std::optional<int64_t>&                     request_id,
                                      size_t                                            remote_reuse_begin,
                                      size_t                                            remote_reuse_end,
                                      const std::vector<CacheBlockOrigin>& block_origins) const;

    BlockTree*                      tree_;
    BlockTreeEvictor&               evictor_;
    BlockTreeCacheMetricsReporter&  metrics_reporter_;
    std::shared_ptr<StorageBackend> storage_backend_;
    SettledFn                       settled_;
};

}  // namespace rtp_llm
