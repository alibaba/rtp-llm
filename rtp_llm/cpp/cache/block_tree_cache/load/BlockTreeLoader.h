#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTree.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadJoinRegistry.h"
#include "rtp_llm/cpp/cache/block_tree_cache/metrics/BlockTreeCacheMetricsReporter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/BlockTreeEvictor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadTaskRunner.h"

namespace rtp_llm {

class BlockTransferDispatcher;
class BlockTreeTaskPool;
struct CacheStageContext;

struct BlockTreeMatchResult {
    size_t                                              matched_device_blocks{0};
    size_t                                              matched_device_host_blocks{0};
    std::vector<MultiNodeResource>                      matched_device_resources;
    std::shared_ptr<LoadAsyncContext>                   async_context;
    std::vector<BlockTreeCacheReuseTimeMetrics>         reuse_time_metrics;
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
                    SettledFn                       settled);

    // The caller must hold the shared BlockTreeCache mutex.
    BlockTreeMatchResult matchLocked(const CacheKeysType&               cache_keys,
                                     const std::function<bool(size_t)>& valid_prefix           = {},
                                     bool                               enable_storage_backend = true,
                                     std::optional<int64_t>             request_id             = {});
    std::shared_ptr<const PrefillDeviceCheckpoint>
                         matchPrefillCheckpointLocked(const CacheKeysType&                             canonical_path,
                                                      const std::vector<int>&                          tokens,
                                                      size_t                                           stride,
                                                      const std::vector<std::string>&                  required_tags,
                                                      const std::function<bool(size_t, CacheKeyType)>& eligible,
                                                      bool                                             allow_pending_parent = false,
                                                      bool                                             device_only = false);
    BlockIndicesType     matchedBlocksForGroup(std::string_view                      group_tag,
                                               const std::vector<MultiNodeResource>& matched_resources) const;
    bool                 abortPendingLoad(const std::shared_ptr<AsyncContext>& context);
    void                 shutdown();

private:
    bool                  validMatch(std::vector<TreeNode*>&            path,
                                     std::vector<bool>&                 candidate_valid,
                                     const std::function<bool(size_t)>& valid_prefix) const;
    void                  collectReuseTimeMetrics(TreeNode*                                    node,
                                                  size_t                                       group_set_id,
                                                  uint64_t                                     access_seq,
                                                  int64_t                                      access_time_us,
                                                  std::vector<BlockTreeCacheReuseTimeMetrics>& metrics_list);
    BlockTreeMatchResult  createMatchResult(std::vector<TreeNode*>&            path,
                                            const CacheKeysType&               cache_keys,
                                            const std::function<bool(size_t)>& valid_prefix,
                                            bool                               enable_storage_backend,
                                            std::optional<int64_t>             request_id);
    StorageRequest        makeStorageRequest(const CacheKeysType& cache_keys, size_t local_matched_blocks_num) const;
    bool                  commitLoad(const std::shared_ptr<LoadAsyncContext>& context);
    void                  abortLoadLocked(const std::vector<TransferDescriptor>& load_descs,
                                          const std::vector<bool>&               joined_loads,
                                          size_t                                 prepared_desc_count,
                                          uint64_t                               context_id,
                                          bool                                   release_transferred_refs);
    void                  runLoadTask(const LoadTaskRunner::TaskPtr& task);
    void                  scheduleContextSettlement(const LoadTaskRunner::TaskPtr&           task,
                                                    const std::shared_ptr<LoadAsyncContext>& context);
    bool                  validateLoadTaskLocked(const LoadTaskRunner::Task& task) const;
    struct JoinedLoadCompletion {
        std::shared_ptr<LoadAsyncContext> context;
        Tier                              source_tier;
        bool                              success;
    };
    bool settleLoadLocked(LoadTaskRunner::Task&              task,
                          bool                               aggregate_success,
                          bool&                              host_success,
                          std::vector<JoinedLoadCompletion>& joined_contexts,
                          const CacheStageContext&           stage_context);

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
    std::shared_ptr<StorageBackend>         storage_backend_;
    SettledFn                               settled_;
    LoadTaskRunner                          load_task_runner_;
    LoadJoinRegistry                        load_join_registry_;
    std::shared_ptr<LoadContextCoordinator> load_context_coordinator_;
};

}  // namespace rtp_llm
