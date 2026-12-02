#pragma once

#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <vector>

#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/ReuseAccounting.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTree.h"
#include "rtp_llm/cpp/cache/block_tree_cache/metrics/CacheObserver.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/BlockTreeEvictor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadTaskRunner.h"

namespace rtp_llm {

enum class DiskStage { None, Retry, Pending };

class HostMatchContext;
class HostMatchRead;
class BlockTreeCache;
class BlockTransferDispatcher;
class BlockTreeTaskPool;
class HostPrefetchMatch;
class HostPrefetchPreview;
struct CacheStageContext;

struct HostMatchOptions {
    size_t max_load_rows;
    std::function<std::shared_ptr<HostMatchRead>(const BlockTreeKeys&, size_t local_rows)> lookup;
    bool allow_preview = false;
};

struct BlockTreeMatchResult {
    ReuseAccounting                                     reuse_accounting;
    size_t                                              matched_device_blocks{0};
    size_t                                              matched_device_host_blocks{0};
    std::vector<MultiNodeResource>                      matched_device_resources;
    std::shared_ptr<LoadAsyncContext>                   async_context;
    std::vector<BlockTreeCacheReuseTimeMetrics>         reuse_time_metrics;
    size_t                                              matched_recoverable_blocks{0};
};

struct StagedHostRow {
    size_t group;
    size_t row;
    bool for_h;
    bool for_r;
    BlockIdxType remote_host{NULL_BLOCK_IDX};
};

struct StagedHostAdmission {
    BlockTreeMatchResult local;
    std::shared_ptr<LoadAsyncContext> extension;
    size_t recovery_rows{0};
    std::vector<StagedHostRow> rows;
};

class LocalMatchAdmission {
public:
    ~LocalMatchAdmission();
    size_t readyRows() const;
    size_t matchedRows() const;

private:
    struct State;
    LocalMatchAdmission();
    std::unique_ptr<State> state_;
    friend class BlockTreeLoader;
};

// Owns matching and the complete lower-tier-to-device load workflow.
// BlockTreeCache owns synchronization.
class BlockTreeLoader {
public:
    DiskStage prefetchDisk(const BlockTreeKeys& keys, const std::vector<std::pair<size_t, size_t>>& positions,
                           std::optional<int64_t> request, std::chrono::milliseconds timeout, std::function<void(bool)> done);
    // Invoked with the shared cache mutex held.
    BlockTreeLoader(BlockTree*                      tree,
                    BlockTreeEvictor&               evictor,
                    BlockTransferDispatcher*        transfer_dispatcher,
                    BlockTreeTaskPool*              task_pool,
                    CacheObserver&  metrics_reporter,
                    std::mutex&                     mutex,
                    int                             disk_timeout_ms,
                    int                             host_timeout_ms,
                    bool                            enable_device_cache,
                    std::shared_ptr<StorageBackend> storage_backend,
                    std::function<void()>           schedule_capacity_check);

    // The caller must hold the shared BlockTreeCache mutex.
    BlockTreeMatchResult matchLocked(const CacheKeysType&               cache_keys,
                                     const std::function<bool(size_t)>& valid_prefix = {},
                                     bool                               enable_storage_backend = true,
                                     std::optional<int64_t>             request_id = {},
                                     bool                               skip_linear = false,
                                     const std::vector<bool>& selected_groups = {},
                                     size_t max_load_pages = std::numeric_limits<size_t>::max(),
                                     bool stage_disk_through_host = false);
    BlockTreeMatchResult matchLocked(const BlockTreeKeys& cache_keys,
                                     const std::function<bool(size_t)>& valid_prefix,
                                     bool enable_storage_backend,
                                     std::optional<int64_t> request_id,
                                     bool skip_linear,
                                     const std::vector<bool>& selected_groups,
                                     size_t max_load_pages,
                                     bool stage_disk_through_host = false);
    BlockTreeMatchResult matchThroughHostLocked(
        const BlockTreeKeys& keys, const std::function<bool(size_t)>& valid_prefix,
        std::optional<int64_t> request_id, const std::vector<bool>& selected_groups,
        size_t max_load_pages, const HostMatchOptions& host, bool allow_remote);
    std::shared_ptr<LoadAsyncContext> prepareStagedRemoteLoadLocked(
        const std::shared_ptr<HostPrefetchPreview>& preview, const std::shared_ptr<HostPrefetchMatch>& confirmed,
        std::optional<int64_t> request_id);
    BlockIdList          matchedBlocksForGroup(std::string_view                      group_tag,
                                               const std::vector<MultiNodeResource>& matched_resources) const;
    bool                 abortPendingLoad(const std::shared_ptr<AsyncContext>& context);
    void                 shutdown();
    using PublishHost = std::function<void(const BlockTreeKeys&, const std::vector<std::vector<GroupSetResource>>&)>;
    using RemotePrefetchDone = std::function<void(bool, std::shared_ptr<HostPrefetchMatch>)>;
    using RemotePrefetchPreview = std::function<void(std::shared_ptr<HostPrefetchPreview>)>;
    bool prefetchRemote(const BlockTreeKeys& cache_keys,
                        size_t locally_matched_rows,
                        std::function<bool(size_t)> valid_prefix,
                        std::vector<bool> selected_groups,
                        size_t max_load_pages,
                        std::optional<int64_t> request_id,
                        std::chrono::milliseconds timeout,
                        PublishHost publish,
                        std::function<bool()> still_needed,
                        std::function<void(bool)> notice,
                        RemotePrefetchDone on_ready,
                        RemotePrefetchPreview on_preview = {});
    void resumeRemotePrefetchesLocked(bool capacity_changed);
    void failRemotePrefetchesLocked(const HostBlockPool& pool);

private:
    friend class HostMatchContext;
    std::optional<BlockTreeMatchResult> completeHostAdmissionLocked(
        LocalMatchAdmission& admission, const std::shared_ptr<HostPrefetchMatch>& warmed);
    std::optional<StagedHostAdmission> stageHostAdmissionLocked(
        LocalMatchAdmission& admission, const std::shared_ptr<HostPrefetchPreview>& preview);
    // A native Disk slot is pinned while its Host restore is in flight.
    std::map<std::pair<size_t, BlockIdxType>, std::vector<std::function<void(bool)>>> disk_waiters_;
    struct RemotePrefetch;
    std::vector<std::shared_ptr<RemotePrefetch>> remote_prefetches_;
    void advanceRemotePrefetchLocked(const std::shared_ptr<RemotePrefetch>& attempt);
    template<class Keys>
    BlockTreeMatchResult matchLockedImpl(const Keys& cache_keys,
                                         const std::function<bool(size_t)>& valid_prefix,
                                         bool enable_storage_backend,
                                         std::optional<int64_t> request_id,
                                         bool skip_linear,
                                         const std::vector<bool>& selected_groups,
                                         size_t max_load_pages,
                                         bool stage_disk_through_host,
                                         LocalMatchAdmission* admission = nullptr,
                                         size_t max_load_rows = std::numeric_limits<size_t>::max());
    bool                 validMatch(std::vector<TreeNode*>&            path,
                                    std::vector<bool>&                 candidate_valid,
                                    const std::function<bool(size_t)>& valid_prefix,
                                    bool                               skip_linear,
                                    const std::vector<bool>&           selected_groups = {}) const;
    void                 collectReuseTimeMetrics(TreeNode*                                    node,
                                                 size_t                                       group_set_id,
                                                 uint64_t                                     access_seq,
                                                 int64_t                                      access_time_us,
                                                 std::vector<BlockTreeCacheReuseTimeMetrics>& metrics_list);
    template<class Keys>
    BlockTreeMatchResult createMatchResult(std::vector<TreeNode*>&            path,
                                           const Keys&                       cache_keys,
                                           const std::function<bool(size_t)>& valid_prefix,
                                           bool                               enable_storage_backend,
                                           std::optional<int64_t>             request_id,
                                           bool                               skip_linear,
                                           const std::vector<bool>&           selected_groups,
                                           size_t                             max_load_pages,
                                           bool                               stage_disk_through_host,
                                           LocalMatchAdmission*               admission,
                                           size_t                             max_load_rows);
    struct LoadReferences {
        std::vector<MultiNodeResource> request;
        std::vector<MultiNodeResource> load;
    };
    void                 appendLoadDescriptor(TreeNode* node, size_t group, size_t row,
                                             std::vector<TransferDescriptor>& descriptors, std::vector<bool>& joins,
                                             bool allow_join = true, LoadReferences* batched = nullptr);
    void                 retainAdmissionReadyLocked(const std::vector<TreeNode*>& path,
                                                      const std::vector<bool>& selected_groups,
                                                      BlockTreeMatchResult& result);
    void                 discardAdmissionContextLocked(const std::shared_ptr<LoadAsyncContext>& context);
    using AdmissionLoadRows = std::vector<std::pair<size_t, size_t>>;  // group, key row
    std::shared_ptr<LoadAsyncContext> createAdmissionLoadContextLocked(
        const std::vector<TreeNode*>& path, const AdmissionLoadRows& rows, size_t end,
        std::optional<int64_t> request_id, bool allow_join, size_t device_rows = 0, size_t host_rows = 0);
    std::shared_ptr<LoadAsyncContext> createLoadContextLocked(const std::vector<TransferDescriptor>& descriptors,
                                                           const std::vector<bool>& joins,
                                                           size_t matched_rows, StorageRequest request,
                                                           bool use_storage, size_t device_rows = 0, size_t host_rows = 0,
                                                           std::function<bool(size_t)> valid_prefix = {});
    template<class Keys>
    StorageRequest       makeStorageRequest(const Keys& cache_keys,
                                           size_t               local_matched_blocks_num,
                                           bool                 skip_linear,
                                           const std::vector<bool>& selected_groups) const;
    bool commitLoad(const std::shared_ptr<LoadAsyncContext>& context);
    void abortLoadLocked(const std::vector<TransferDescriptor>&             load_descs,
                         const std::vector<bool>&                           joined_loads,
                         const std::vector<std::shared_ptr<LoadOperation>>& operations,
                         bool                                               release_transferred_refs);
    void scheduleLoadSettlement(const std::shared_ptr<LoadTask>&         task,
                                const std::shared_ptr<LoadAsyncContext>& context);
    bool validateLoadTaskLocked(const LoadTask& task) const;
    bool settleLoadLocked(LoadTask&                task,
                          bool                     aggregate_success,
                          bool&                    host_success,
                          const CacheStageContext& stage_context);

    bool changeTransferState(TreeNode*             node,
                             size_t                group_set_id,
                             GroupSetTransferState expected_state,
                             GroupSetTransferState target_state);

    BlockTree*                              tree_;
    BlockTreeEvictor&                       evictor_;
    BlockTransferDispatcher*                transfer_dispatcher_;
    BlockTreeTaskPool*                      task_pool_;
    CacheObserver&          metrics_reporter_;
    std::mutex&                             mutex_;
    const int                               host_timeout_ms_;
    const int                               disk_timeout_ms_;
    bool                                    enable_device_cache_{true};
    std::shared_ptr<StorageBackend>         storage_backend_;
    std::function<void()>                   schedule_capacity_check_;
    LoadTaskRunner                          load_task_runner_;
    std::shared_ptr<LoadContextCoordinator> load_context_coordinator_;
};

}  // namespace rtp_llm
