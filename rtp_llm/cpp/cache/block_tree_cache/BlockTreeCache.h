#pragma once

#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTree.h"
#include "rtp_llm/cpp/cache/block_tree_cache/metrics/CacheObserver.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/BlockTreeEvictor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/BlockTreeLoader.h"
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/StorageBackend.h"
#include "rtp_llm/cpp/cache/block_tree_cache/store/BlockTreeStorer.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferTypes.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferTaskRegistry.h"

namespace rtp_llm {

class BlockTreeTaskPool;
class BlockTransferDispatcher;
class FrozenTask;
class TransferCompletionCleanup;
class FullPrefixInvariantScanner;
struct CacheStats {
    size_t tree_node_count{0};
    size_t device_heap_total_size{0};
    size_t host_heap_total_size{0};
    size_t disk_heap_total_size{0};
};
struct BlockTreeKeySnapshot {
    int64_t                   version{-1};
    std::vector<CacheKeyType> keys;
};
// Unified configuration for BlockTreeCache behavior and pool sizing.
struct BlockTreeCacheConfig {
    // ---- Tier enable flags ----
    bool enable_device_cache{true};
    bool enable_host_cache{false};
    bool enable_disk_cache{false};
    bool enable_remote_cache{false};
    bool write_remote_on_host_pressure{false};
    // An imported device pool obtains pressure and reclaimable slots from its allocator.
    bool external_device_capacity{false};

    // ---- Per-tier watermark ----
    using TierWatermark = rtp_llm::TierWatermark;
    TierWatermark watermark_device;
    TierWatermark watermark_host;
    TierWatermark watermark_disk;

    // ---- Per-tier eviction policy ----
    EvictionPolicy device_eviction_policy{EvictionPolicy::LRU};
    EvictionPolicy host_eviction_policy{EvictionPolicy::LRU};
    EvictionPolicy disk_eviction_policy{EvictionPolicy::LRU};

    // ---- Shared load/eviction task pool ----
    int    task_pool_size{4};
    size_t business_queue_max_size{10000};

    // ---- Per-rank WorkLoop owners or legacy workers per direction ----
    size_t transfer_worker_count{2};
    size_t transfer_queue_max_size{10000};

    // ---- Transfer deadlines, including queue wait and cross-rank work ----
    int host_cache_sync_timeout_ms{10000};
    // Preserve the existing name for disk loads.
    int disk_cache_sync_timeout_ms{3000};
    // Outbound disk transfers for eviction.
    int disk_cache_evict_timeout_ms{3000};

    // Async: blocks per load/evict pair, split by direction and shared by groups.
    // Legacy: rank-wide byte budget measured in maximum-stride blocks.
    size_t device_disk_staging_block_count{128};
    // Shared descriptor batching limit for watermark planning and all transfer directions.
    size_t max_descriptors_per_transfer_batch{32};
    size_t disk_cache_evict_max_pending_bytes{0};

    // ---- FULL prefix invariant scanner (diagnostic only) ----
    // The factory zeroes this on ranks that do not own a mutable BlockTree.
    int64_t full_prefix_scan_interval_ms{30000};  // 30 seconds; 0 = disabled, no thread

    // ---- Query helpers ----
    bool isTierEnabled(Tier tier) const {
        switch (tier) {
            case Tier::DEVICE:
                return enable_device_cache;
            case Tier::HOST:
                return enable_host_cache;
            case Tier::DISK:
                return enable_disk_cache;
            case Tier::REMOTE:
                return enable_remote_cache;
            default:
                return false;
        }
    }

    TierWatermark watermarkForTier(Tier tier) const {
        switch (tier) {
            case Tier::DEVICE:
                return watermark_device;
            case Tier::HOST:
                return watermark_host;
            case Tier::DISK:
                return watermark_disk;
            default:
                return {};
        }
    }
};

// BlockTreeCache: eviction workflow coordinator.
// Owns BlockTree, GroupSets, HostBlockPool (L2), DiskBlockPool (L3),
// StorageBackend, and the cache workflow collaborators injected by the factory.
// Local tiers require DISK -> HOST -> DEVICE; remote storage is independent.
class BlockTreeCache {
public:
    using TierWatermark = BlockTreeCacheConfig::TierWatermark;

    BlockTreeCache(std::unique_ptr<BlockTree>                     tree,
                   BlockTreeCacheConfig                           config,
                   std::shared_ptr<StorageBackend>                storage_backend,
                   std::unique_ptr<BlockTransferDispatcher>       transfer_dispatcher,
                   std::unique_ptr<BlockTreeTaskPool>             task_pool,
                   std::shared_ptr<CacheObserver> metrics_reporter);

    ~BlockTreeCache();
    bool init();
    // Retry deferred watermarks after external pins release. Safe inside a pool callback.
    void onCapacityChanged();
    // Reject pending loads and wait for allocator callbacks before its members are destroyed.
    void shutdownLoads();

    BlockTreeMatchResult match(const CacheKeysType&               cache_keys,
                               const std::function<bool(size_t)>& valid_prefix           = {},
                               bool                               enable_storage_backend = true,
                               std::optional<int64_t>             request_id             = {},
                               bool                               skip_linear            = false);
    BlockTreeMatchResult match(const BlockTreeKeys& cache_keys,
                               const std::function<bool(size_t)>& valid_prefix,
                               bool enable_storage_backend,
                               std::optional<int64_t> request_id,
                               bool skip_linear,
                               const std::vector<bool>& selected_groups,
                               size_t max_load_pages = std::numeric_limits<size_t>::max(),
                               bool stage_disk_through_host = false);
    std::shared_ptr<LocalMatchAdmission> prepareHostAdmission(
        const BlockTreeKeys& keys, const std::function<bool(size_t)>& valid_prefix,
        std::optional<int64_t> request_id, const std::vector<bool>& selected_groups,
        size_t max_load_pages, bool stage_disk_through_host = false,
        size_t max_load_rows = std::numeric_limits<size_t>::max());
    std::optional<BlockTreeMatchResult> completeHostAdmission(
        const std::shared_ptr<LocalMatchAdmission>& admission, const std::shared_ptr<HostPrefetchMatch>& warmed = {});
    std::optional<StagedHostAdmission> stageHostAdmission(
        const std::shared_ptr<LocalMatchAdmission>& admission, const std::shared_ptr<HostPrefetchPreview>& preview);
    std::shared_ptr<LoadAsyncContext> prepareStagedRemoteLoad(
        const std::shared_ptr<HostPrefetchPreview>& preview, const std::shared_ptr<HostPrefetchMatch>& confirmed,
        std::optional<int64_t> request_id);
    bool prefetchRemote(const BlockTreeKeys& cache_keys,
                        size_t locally_matched_rows,
                        const std::function<bool(size_t)>& valid_prefix,
                        const std::vector<bool>& selected_groups,
                        size_t max_load_pages,
                        std::optional<int64_t> request_id,
                        std::function<bool()> still_needed,
                        std::function<void(bool)> notice,
                        BlockTreeLoader::RemotePrefetchDone on_ready,
                        BlockTreeLoader::RemotePrefetchPreview on_preview = {});
    void advanceRemotePrefetch();
    void expireRemotePrefetches();
    void notifyRemoteHostPressureFailure(const HostBlockPool& pool);
    DiskStage prefetchDisk(const BlockTreeKeys& keys, const std::vector<std::pair<size_t, size_t>>& positions,
                           std::optional<int64_t> request, std::function<void(bool)> done);
    void                 insert(const CacheKeysType&                              cache_keys,
                                const std::vector<std::vector<GroupSetResource>>& resources,
                                Tier                                              target_tier);
    // Returns the resident key-prefix count, including nodes that were already resident.
    size_t insert(const CacheKeysType&                              cache_keys,
                  const std::vector<std::vector<GroupSetResource>>& resources,
                  Tier                                              target_tier,
                  bool                                              is_resident,
                  std::optional<int64_t>                            request_id         = {},
                  size_t                                            remote_reuse_begin = 0,
                  size_t                                            remote_reuse_end   = 0);
    size_t insert(const BlockTreeKeys& cache_keys,
                  const std::vector<std::vector<GroupSetResource>>& resources,
                  Tier target_tier,
                  bool is_resident,
                  std::optional<int64_t> request_id = {},
                  size_t remote_reuse_begin = 0,
                  size_t remote_reuse_end = 0);
    // Directly reclaim up to num_blocks device blocks belonging to one group set
    // (target_tier = NONE, content dropped). Returns the number actually freed.
    // Skips plans containing device blocks that would remain referenced after dropping.
    int evictForGroup(std::string_view group_tag, size_t num_blocks);
    size_t releaseDevicePages(const IBlockPool& pool, const std::vector<BlockIdList>& slots,
                              size_t requested_slots, const BlockIdList& eligible, size_t pressure,
                              bool copy_only, bool demote_to_host, bool cascade);
    bool invalidateDevicePages(const IBlockPool& pool, const BlockIdList& blocks);
    size_t reclaimLocalPages(Tier tier, size_t group_id, size_t pressure);
    void balanceDevicePages(const IBlockPool& pool, const std::vector<BlockIdList>& slots, size_t eligible_count,
                            size_t capacity, size_t free_slots, size_t returning, bool& triggered);
    void setLocalEvictionPolicy(Tier tier, EvictionPolicy policy);

    CacheStats                    getStats() const;
    std::vector<CachePoolMetrics> poolMetrics() const;
    void                          reportMetrics() const;
    void                          reportUnfreezeMetrics(const FrozenTask::ExecutionInfo& execution, bool forced) const;
    void                          reportUnfreezeZeroMetrics(const std::vector<CachePoolMetrics>& pools) const;
    BlockTreeKeySnapshot          getKeySnapshot(int64_t latest_version = -1) const;
    void setEventPublisher(KVCacheEventPublisherPtr publisher, const std::vector<std::string>& required_group_tags);
    KVCacheSnapshot logicalCacheSnapshot() const;
    void visitTreeLocked(const std::function<void(const BlockTree&)>& visit) const;
    bool            abortPendingLoad(const std::shared_ptr<AsyncContext>& context);

    BlockIdList matchedBlocksForGroup(std::string_view                      group_tag,
                                           const std::vector<MultiNodeResource>& matched_resources) const;

    TransferResult                     executeTransfer(TransferTask task);
    TransferTaskRegistry::State        localTransferCompletion(uint64_t trace_id) const;
    TransferTaskRegistry::ForgetResult forgetLocalTransferCompletion(uint64_t trace_id) const;
    void cleanupExpiredMissing() const;
    // Configure before accepting coordinator work.
    void                                     setCompletionCleanup(std::shared_ptr<TransferCompletionCleanup> cleanup);
    std::vector<std::shared_ptr<FrozenTask>> frozenTasks() const;

    // Accessors
    BlockTree* tree() const {
        return tree_.get();
    }
    const std::vector<GroupSetPtr>& groupSets() const {
        return tree_->groupSets();
    }
    std::shared_ptr<StorageBackend> storageBackend() const {
        return storage_backend_;
    }

    // Tier enable queries
    bool isDeviceCacheEnabled() const {
        return config_.enable_device_cache;
    }
    bool isHostCacheEnabled() const {
        return config_.enable_host_cache;
    }
    bool isDiskCacheEnabled() const {
        return config_.enable_disk_cache;
    }
    bool isRemoteCacheEnabled() const {
        return config_.enable_remote_cache;
    }
    bool isInitialized() const {
        return initialized_;
    }

    const BlockTreeCacheConfig& config() const {
        return config_;
    }

private:
    template<class Keys>
    size_t insertImpl(const Keys& cache_keys,
                      const std::vector<std::vector<GroupSetResource>>& resources,
                      Tier target_tier,
                      bool is_resident,
                      std::optional<int64_t> request_id,
                      size_t remote_reuse_begin,
                      size_t remote_reuse_end);
    void checkWatermark();
    // Caller holds mutex_.
    void onWorkflowSettledLocked(bool check_watermark);

    BlockTreeCacheConfig                           config_;
    std::unique_ptr<BlockTree>                     tree_;
    std::shared_ptr<StorageBackend>                storage_backend_;
    std::unique_ptr<BlockTransferDispatcher>       transfer_dispatcher_;
    std::unique_ptr<BlockTreeTaskPool>             task_pool_;
    std::shared_ptr<CacheObserver> metrics_reporter_;
    mutable std::mutex                             mutex_;
    BlockTreeEvictor                               evictor_;
    bool                                           initialized_{false};
    std::atomic<bool>                              stopping_{false};
    std::atomic<bool>                              watermark_check_pending_{false};
    BlockTreeLoader                                loader_;
    BlockTreeStorer                                storer_;
    std::unique_ptr<FullPrefixInvariantScanner>    full_prefix_scanner_;
};

using BlockTreeCachePtr = std::shared_ptr<BlockTreeCache>;

}  // namespace rtp_llm
