#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTree.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadJoinRegistry.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheMetricsReporter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/BlockTreeEvictor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadTaskRunner.h"

namespace rtp_llm {

class BlockTransferDispatcher;
class BlockTreeTaskPool;

struct ServingPrefixGroup {
    size_t first_block = 0;
    std::shared_ptr<const MultiNodeResource> device;
    // Empty means contiguous [first_block + i]; non-empty gives the exact logical column per entry.
    std::vector<size_t> device_block_indices;
    std::vector<HostBlockPool::ExecutionLease> host;
    // Empty means contiguous [first_block + i]; non-empty gives the exact logical column per entry.
    std::vector<size_t> host_block_indices;

    size_t deviceColumn(size_t i) const {
        return device_block_indices.empty() ? first_block + i : device_block_indices[i];
    }

    size_t hostColumn(size_t i) const {
        return host_block_indices.empty() ? first_block + i : host_block_indices[i];
    }
};

// Descriptors and in-flight tickets may share this snapshot. The request can
// detach independently; the last owner releases the serving resources.
struct ServingPrefix {
    size_t matched_blocks = 0;
    std::vector<ServingPrefixGroup> groups;
    RoutedExpertPages route_pages;

    bool hasHostPages() const {
        for (const auto& group : groups) {
            if (!group.host.empty()) {
                return true;
            }
        }
        return false;
    }
};

struct HostWriteReservation {
    struct Span {
        size_t first_block = 0;
        std::vector<HostBlockPool::ExecutionLease> pages;
    };
    std::vector<std::vector<Span>> rows;
};

struct BlockTreeMatchResult {
    size_t                                              matched_device_blocks{0};
    std::vector<MultiNodeResource>                      matched_device_resources;
    std::shared_ptr<LoadAsyncContext>                   async_context;
    std::vector<BlockTreeCacheReuseTimeMetricsSnapshot> reuse_time_metrics_snapshots;
    RoutedExpertPages                                   matched_route_pages;
};

// Owns matching and the complete lower-tier-to-device load workflow.
// BlockTreeCache owns synchronization.
class BlockTreeLoader {
public:
    // Invoked with the shared cache mutex held.
    using SettledFn = std::function<void(bool check_watermark)>;

    BlockTreeLoader(BlockTree*                      tree,
                    BlockTreeEvictor&               evictor,
                    BlockTransferDispatcher*        transfer_dispatcher,
                    BlockTreeTaskPool*              task_pool,
                    BlockTreeCacheMetricsReporter&  metrics_reporter,
                    std::mutex&                     mutex,
                    int                             disk_timeout_ms,
                    int                             host_timeout_ms,
                    bool                            enable_device_cache,
                    std::shared_ptr<StorageBackend> storage_backend,
                    SettledFn                       settled,
                    bool                            require_routed_experts = false);

    // The caller must hold the shared BlockTreeCache mutex.
    BlockTreeMatchResult matchLocked(const CacheKeysType&               cache_keys,
                                     const std::function<bool(size_t)>& valid_prefix = {});
    std::shared_ptr<const ServingPrefix> matchServingPrefixLocked(
        const CacheKeysType& cache_keys,
        const std::function<bool(size_t)>& valid_prefix,
        std::vector<BlockTreeCacheReuseTimeMetricsSnapshot>& snapshots);
    BlockIndicesType     matchedBlocksForGroup(std::string_view                      group_tag,
                                               const std::vector<MultiNodeResource>& matched_resources) const;
    bool                 abortPendingLoad(const std::shared_ptr<AsyncContext>& context);
    void                 suspendAndDrain();
    void                 resumeAdmission();
    void                 shutdown();

private:
    bool                                                validMatch(std::vector<TreeNode*>&            path,
                                                                   std::vector<bool>&                 candidate_valid,
                                                                   const std::function<bool(size_t)>& valid_prefix) const;
    void                 collectReuseTimeSnapshots(TreeNode*                                            node,
                                                   size_t                                               group_set_id,
                                                   uint64_t                                             access_seq,
                                                   int64_t                                              access_time_us,
                                                   std::vector<BlockTreeCacheReuseTimeMetricsSnapshot>& snapshots);
    BlockTreeMatchResult                                createMatchResult(std::vector<TreeNode*>&            path,
                                                                          const CacheKeysType&               cache_keys,
                                                                          const std::function<bool(size_t)>& valid_prefix);
    StorageRequest makeStorageRequest(const CacheKeysType& cache_keys, size_t local_matched_blocks_num) const;
    bool           commitLoad(const std::shared_ptr<LoadAsyncContext>& context);
    void           abortLoadLocked(const std::vector<TransferDescriptor>& load_descs,
                                   const std::vector<bool>&               joined_loads,
                                   size_t                                 prepared_desc_count,
                                   uint64_t                               context_id,
                                   bool                                   release_transferred_refs);
    void           runLoadTask(const LoadTaskRunner::TaskPtr& task);
    void           scheduleContextSettlement(const LoadTaskRunner::TaskPtr&           task,
                                             const std::shared_ptr<LoadAsyncContext>& context);
    bool           validateLoadTaskLocked(const LoadTaskRunner::Task& task) const;
    bool           settleLoadLocked(LoadTaskRunner::Task&                           task,
                                    bool                                            aggregate_success,
                                    std::vector<std::shared_ptr<LoadAsyncContext>>& joined_contexts);

    bool changeTransferState(TreeNode*             node,
                             size_t                group_set_id,
                             GroupSetTransferState expected_state,
                             GroupSetTransferState target_state);

    BlockTree*                              tree_;
    BlockTreeEvictor&                       evictor_;
    BlockTransferDispatcher*                transfer_dispatcher_;
    BlockTreeTaskPool*                      task_pool_;
    BlockTreeCacheMetricsReporter&          metrics_reporter_;
    std::mutex&                             mutex_;
    bool                                    enable_device_cache_{true};
    bool                                    require_routed_experts_{false};
    std::shared_ptr<StorageBackend>         storage_backend_;
    SettledFn                               settled_;
    LoadTaskRunner                          load_task_runner_;
    LoadJoinRegistry                        load_join_registry_;
    std::shared_ptr<LoadContextCoordinator> load_context_coordinator_;
};

}  // namespace rtp_llm
