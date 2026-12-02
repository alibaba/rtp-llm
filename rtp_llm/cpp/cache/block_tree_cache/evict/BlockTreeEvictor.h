#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTree.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheConfig.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/EvictionTask.h"
#include "rtp_llm/cpp/cache/block_tree_cache/metrics/EvictionMetrics.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/EvictionHeap.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/EvictionStrategy.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/TierWatermark.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferTypes.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"

namespace rtp_llm {

class BlockTransferDispatcher;
class CacheObserver;
class BlockTreeTaskPool;
class EvictionTaskRunner;
struct CacheStageContext;
class StorageBackend;

// Aggregated candidate counts across all group sets, one number per tier.
struct CandidateStats {
    size_t device_candidates{0};
    size_t host_candidates{0};
    size_t disk_candidates{0};
};

// BlockTreeEvictor owns every EvictionHeap and is the only class that mutates
// heap membership. BlockTreeCache reports semantic events; GroupSet only
// provides group-set-specific evictability and resource lifecycle operations.
class BlockTreeEvictor {
public:
    BlockTreeEvictor(BlockTree*                     tree,
                     const BlockTreeCacheConfig&    config,
                     const BlockTransferDispatcher* transfer_dispatcher,
                     BlockTreeTaskPool*             task_pool,
                     CacheObserver&                 metrics_reporter,
                     std::mutex&                    mutex,
                     std::function<void()>          schedule_capacity_check);
    BlockTreeEvictor(BlockTree*                     tree,
                     const BlockTreeCacheConfig&    config,
                     const BlockTransferDispatcher* transfer_dispatcher,
                     BlockTreeTaskPool*             task_pool,
                     CacheObserver&                 metrics_reporter,
                     std::mutex&                    mutex,
                     std::function<void(bool)>      settled,
                     std::shared_ptr<StorageBackend> host_writeback_backend = nullptr);
    ~BlockTreeEvictor();

    // ---- Semantic events (must be called while holding BlockTreeCache mutex) ----
    void                   onInserted(const BlockTreeInsertResult& result);
    uint64_t               nextAccessSeq();
    // A real match hit: re-sort the node in its heap. Access clock / hit_count
    // bookkeeping is owned by the caller (BlockTreeLoader), which also decides
    // which group sets participate (e.g. skip_linear filtering).
    void                   onMatched(TreeNode* node, size_t group_set_id);
    CandidateStats         candidateStats() const;
    size_t                 candidateCount(size_t group_set_id, Tier tier) const;
    std::vector<TreeNode*> candidateNodes(size_t group_set_id, Tier tier) const;
    // Caller holds the cache mutex. Drain interval counters for reporting outside the lock.
    EvictionVictimMetrics getAndResetEvictionVictimMetrics() const;

    bool capacityCheckEnabled() const;
    void checkCapacity();

    // ---- Eviction selection & migration (caller owns synchronization) ----
    // Selection, task preparation, settlement, and abort mutate tree/group-set/pool/heap
    // state and must run under BlockTreeCache's mutex. Task execution is lock-free.
    EvictionBatchResult batchDropLocked(size_t                group_set_id,
                                        Tier                  source_tier,
                                        size_t                required_block_count,
                                        std::optional<size_t> initial_free,
                                        std::optional<size_t> member_group_id);
    // Force-drop a batch until this member pool reaches the requested free-block delta
    // or no candidate remains. Return the actual number of physically reclaimed blocks.
    size_t reclaimDeviceBlocksLocked(size_t group_set_id, size_t member_group_id, size_t num_blocks);
    size_t releaseDevicePagesLocked(const IBlockPool& pool, const std::vector<BlockIdList>& slots,
                                    size_t requested_slots, const BlockIdList& eligible, size_t pressure,
                                    bool copy_only, bool demote_to_host, bool cascade);
    bool invalidateDevicePagesLocked(const IBlockPool& pool, const BlockIdList& blocks);
    size_t reclaimLocalPagesLocked(Tier tier, size_t group_id, size_t pressure);
    void balanceDevicePagesLocked(const IBlockPool& pool, const std::vector<BlockIdList>& slots,
                                  size_t eligible_count, size_t capacity, size_t free_slots, size_t returning,
                                  TierWatermark watermark, bool& triggered);
    void balanceHostPoolsLocked(TierWatermark watermark);
    using HostVictimPredicate = std::function<bool(size_t, TreeNode*)>;
    std::optional<std::pair<size_t, EvictionEntry>>
    bestHostVictimLocked(const HostBlockPool& pool, const HostVictimPredicate& eligible = {}) const;
    size_t pendingHostReleases(const HostBlockPool& pool) const;
    // The deficit already excludes free slots. Return existing and newly
    // scheduled releases from this physical pool, without allocating slots.
    size_t scheduleHostReleaseLocked(const HostBlockPool& pool, size_t deficit,
                                     const HostVictimPredicate& eligible = {});
    void setHostReleaseFailureCallback(std::function<void(const HostBlockPool&)> callback) {
        host_release_failed_ = std::move(callback);
    }
    void setLocalEvictionPolicyLocked(Tier tier, EvictionPolicy policy);
    // Release a detached operation's source CACHE reference after it settles, without publishing its target.
    void discardDetachedTransfer(DescriptorView transfer_descs);

    // Snapshot before settlement can delete nodes; paths remain valid across cascading drops.
    struct InvalidationSource {
        InvalidationSource(BlockTreeKeys keys, size_t group, Tier tier):
            cache_keys(std::move(keys)), group_set_id(group), source_tier(tier) {}
        InvalidationSource(std::initializer_list<CacheKeyType> keys, size_t group, Tier tier):
            group_set_id(group), source_tier(tier) {
            cache_keys.reserve(keys.size());
            for (auto key : keys) {
                cache_keys.emplace_back(key);
            }
        }
        BlockTreeKeys cache_keys;
        size_t        group_set_id;
        Tier          source_tier;
    };
    void invalidateSources(const std::vector<InvalidationSource>& sources);

    // Exact candidate updates for callers that already know the affected tier.
    void suspendCandidate(TreeNode* node, size_t group_set_id, Tier source_tier);
    void admitCandidate(TreeNode* node, size_t group_set_id, Tier target_tier);
    bool dropColdHostPageLocked(size_t group_set_id, const char* trigger);
    // Refresh candidate metadata and topology after a successful load.
    void onLoaded(TreeNode* node, size_t group_set_id);

private:
    enum class DropScope {
        CASCADE,
        PRIMARY_ONLY
    };
    void invalidateSource(TreeNode* node, size_t group_id, Tier source_tier, DropScope scope);

    // Reuse only within one eviction pass for the same group, tier and mode,
    // while holding the cache mutex, with only synchronous drops mutating the tree.
    // A new pass must recheck released references and matchability.
    struct EvictionBatchContext {
        const IBlockPool*                                drop_pool{nullptr};
        bool                                             watermark_drop{false};
        std::unordered_set<TreeNode*>                    rejected_candidates;
        std::unordered_map<TreeNode*, bool>              endpoint_matchable;
        std::optional<EvictionHeap::RejectedPrefixScope> rejected_prefix;
    };

    struct PreparedVictims {
        std::optional<TransferDescriptor>  replicated_victim;
        std::vector<TransferDescriptor>    descriptors;
        std::vector<EvictionTimingMetrics> timings;
    };

    struct GroupSetTierHeaps {
        std::unique_ptr<EvictionHeap>                         device;
        std::unique_ptr<EvictionHeap>                         host;
        std::unique_ptr<EvictionHeap>                         disk;
        std::array<bool, 3>                                   watermark_triggered{};
        struct PendingEviction {
            EvictionTimingMetrics timing;
            bool retain_source;
            Tier source_tier{Tier::DEVICE};
        };
        std::map<std::pair<TreeNode*, uint64_t>, PendingEviction> pending_timings;
        std::vector<std::chrono::steady_clock::time_point>    next_device_evict_log;
    };

    EvictionHeap* heapFor(size_t group_set_id, Tier tier) const;
    bool          isEvictable(TreeNode* node, size_t group_set_id, Tier source_tier) const;
    std::optional<EvictionVictimSkipReason>
                                      watermarkEvictionSkipReason(TreeNode* node, size_t group_set_id, Tier tier) const;
    std::optional<TransferDescriptor> chooseDropVictim(size_t                group_set_id,
                                                       Tier                  tier,
                                                       EvictionBatchContext* eviction_batch_context = nullptr,
                                                       DropScope             scope = DropScope::CASCADE);
    // Caller holds the cache mutex. Select and reserve a batch for eviction to a
    // lower tier in one ordered pass. Return descriptors and timings in the same order.
    // Target allocation, submission and rollback happen after this call returns.
    PreparedVictims
         chooseAndReserveVictims(size_t group_set_id, Tier source_tier, Tier target_tier, size_t max_victim_count);
    bool canDropDeviceBlocks(TreeNode*             node,
                             size_t                group_set_id,
                             EvictionBatchContext* eviction_batch_context,
                             DropScope             scope) const;
    void logZeroDeviceEvictLocked(size_t group_set_id,
                                  size_t member_group_id,
                                  size_t required_blocks,
                                  size_t rejected_candidates);

    // Builds the drop closure without reserving or detaching its resources.
    EvictionDropTask planDropTask(TransferDescriptor                         eviction_desc,
                                  std::vector<std::pair<TreeNode*, size_t>>& detached_resources,
                                  EvictionBatchContext*                      eviction_batch_context,
                                  DropScope                                  scope) const;
    EvictionDropTask createDropTask(TransferDescriptor    eviction_desc,
                                    EvictionBatchContext* eviction_batch_context = nullptr,
                                    DropScope             scope                  = DropScope::CASCADE);
    size_t scheduleHostWritebacksLocked(const HostBlockPool& pool, size_t count, const HostVictimPredicate& eligible);
    size_t submitHostCopiesLocked(size_t group_set_id, const std::vector<TreeNode*>& nodes, bool retain_source);
    void relieveHostPressureLocked(size_t group_set_id, size_t needed);
    EvictionTimingMetrics prepareEvictionSource(const TransferDescriptor& desc);
    bool submitEvictionTask(std::vector<TransferDescriptor> descriptors, std::vector<EvictionTimingMetrics> timings, bool retain_source = false);
    bool scheduleWatermarkEvictions(Tier tier, std::optional<TierWatermark> watermark = std::nullopt);
    WatermarkEvictionStrategy* watermarkStrategy(Tier tier) const;
    bool                       scheduleWatermarkGroupLocked(size_t                       group_set_id,
                                                            Tier                         tier,
                                                            std::optional<TierWatermark> watermark,
                                                            bool&                        waiting_for_budget);
    size_t                     batchEvictLocked(size_t group_set_id, Tier source_tier, size_t max_victim_count);
    void scheduleEvictionSettlement(std::shared_ptr<const EvictionTransferTask> task, bool success);
    bool settleEvictLocked(DescriptorView           descs,
                           bool                     success,
                           size_t&                  cancelled_blocks,
                           std::vector<bool>&       skip_eviction_metrics,
                           const CacheStageContext& stage_context, bool retain_source = false);
    void runDropTask(TransferDescriptor    eviction_desc,
                     EvictionBatchContext* eviction_batch_context = nullptr,
                     DropScope             scope                  = DropScope::CASCADE, const char* trigger = nullptr);
    void rollbackTransferLocked(DescriptorView descs);
    Tier watermarkTargetTier(Tier source) const;
    void runHostWriteback(const std::shared_ptr<const EvictionTransferTask>& task);
    void updateFullCandidate(TreeNode* node, size_t group_set_id);
    void updateFullCandidate(TreeNode* parent);

    void selectUpwardCascades(EvictionDropTask& task, EvictionBatchContext* eviction_batch_context) const;
    void collectFullPrune(const TransferDescriptor&                  eviction_desc,
                          EvictionDropTask&                          task,
                          std::vector<std::pair<TreeNode*, size_t>>& detached_resources) const;
    void restoreSource(DescriptorView eviction_descs);
    void unreferenceTargetBlocks(DescriptorView descs);
    void commitDropLocked(const TransferDescriptor& desc);
    void commitTransferLocked(DescriptorView descs, bool retain_source = false);
    void cleanupTransferNodesLocked(DescriptorView descs);
    void settleSingleEviction(TreeNode* node);
    void eraseNodeFromAllHeaps(TreeNode* node);
    void updatePendingRelease(DescriptorView descs, bool reserve);
    void updatePendingReleaseBlocks(DescriptorView descs, bool reserve, bool revoked);

    BlockTree*                                                tree_;
    const BlockTreeCacheConfig&                               config_;
    BlockTreeTaskPool*                                        task_pool_{nullptr};
    CacheObserver*                                            metrics_reporter_{nullptr};
    std::mutex*                                               mutex_{nullptr};
    std::function<void()> schedule_capacity_check_;
    std::function<void(bool)> settled_;
    std::shared_ptr<StorageBackend> host_writeback_backend_;
    std::function<void(const HostBlockPool&)> host_release_failed_;
    mutable std::mutex pending_release_mutex_;
    std::unique_ptr<EvictionTaskRunner>                       task_runner_;
    std::unordered_map<const IBlockPool*, size_t>             pending_release_counts_;
    std::array<std::unique_ptr<WatermarkEvictionStrategy>, 3> watermark_strategies_;
    OnDemandEvictionStrategy                                  on_demand_strategy_;
    std::mutex                                                watermark_mutex_;

    // Heap ownership: vector index is the declared group_set_id.
    std::vector<GroupSetTierHeaps>          heaps_;
    mutable EvictionVictimMetrics           eviction_victim_metrics_;
    // Process-local logical clocks (read/written only under the cache mutex).
    uint64_t access_seq_{0};
    uint64_t admission_seq_{0};
};

}  // namespace rtp_llm
