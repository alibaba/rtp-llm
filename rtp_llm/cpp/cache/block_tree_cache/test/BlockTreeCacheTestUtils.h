#pragma once

#include "rtp_llm/cpp/metrics/ServiceStatus.h"

#include <optional>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeTaskPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/EvictionCandidates.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DeviceBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/PerRankBlockTransferEngine.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/test/PerRankBlockTransferEngineTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DiskBlockIO.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DiskBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"

namespace rtp_llm {
class BroadcastManager;
class LoadOperation;
}

namespace rtp_llm::block_tree_cache_test {

// Match the serving lifecycle used by production metric reporters.
class ScopedServingMetrics {
public:
    ScopedServingMetrics() {
        startKmonServiceStatus(nullptr);
        setKmonServiceServing(true);
    }
    ~ScopedServingMetrics() {
        stopKmonServiceStatus();
    }
    ScopedServingMetrics(const ScopedServingMetrics&)            = delete;
    ScopedServingMetrics& operator=(const ScopedServingMetrics&) = delete;
};

std::vector<GroupSetPtr> workLoopTestGroups(std::vector<GroupSetPtr> groups);

struct DeviceLayerBufferSpec {
    size_t kv_bytes{0};
    size_t scale_bytes{0};
};

std::shared_ptr<HostBlockPool> makeHostPool(size_t payload_bytes, size_t usable_count);

class MemoryDiskBlockIO: public DiskBlockIO {
public:
    DiskBlockIOStatus openAndPreallocate(const std::string&, size_t bytes, bool) override;
    DiskBlockIOStatus read(uint64_t offset, void* dst, size_t bytes) override;
    DiskBlockIOStatus write(uint64_t offset, const void* src, size_t bytes) override;
    DiskBlockIOStatus read(const std::vector<DiskRead>& reads) override;
    DiskBlockIOStatus write(const std::vector<DiskWrite>& writes) override;
    void              close() override;
    std::string       debugString() const override;

private:
    std::vector<char> data_;
};

std::shared_ptr<DiskBlockPool>
makeDiskPool(size_t payload_bytes, size_t usable_count, std::unique_ptr<DiskBlockIO> io = nullptr);

bool cudaAvailable();

DeviceBlockPoolPtr
makeDevicePool(const std::vector<DeviceLayerBufferSpec>& specs, size_t usable_count, const std::string& pool_name);

using MultiNodeBlocks = std::vector<std::vector<BlockIdxType>>;

BlockIdxType    poolMalloc(IBlockPool& pool);
std::optional<BlockIdList>
                allocateBlocksForTest(GroupSet& group_set, size_t count, Tier tier, BlockTreeRefType ref_type);
BlockIdxType    allocateBlockForTest(GroupSet& group_set, Tier tier, BlockTreeRefType ref_type);
MultiNodeBlocks allocateDeviceBlocksForTest(GroupSet& group_set, size_t count);
MultiNodeBlocks allocateDeviceBlocksForTest(GroupSet& group_set, size_t count, BlockTreeRefType ref_type);
void            referenceDeviceBlocksForTest(GroupSet& group_set, const MultiNodeBlocks& blocks);
void referenceDeviceBlocksForTest(GroupSet& group_set, const MultiNodeBlocks& blocks, BlockTreeRefType ref_type);
void unreferenceDeviceBlocksForTest(GroupSet& group_set, const MultiNodeBlocks& blocks);
void unreferenceDeviceBlocksForTest(GroupSet& group_set, const MultiNodeBlocks& blocks, BlockTreeRefType ref_type);
MultiNodeResource makeMultiNodeResourceForTest(size_t                        group_set_id,
                                               Tier                          tier,
                                               const std::vector<TreeNode*>& nodes,
                                               const MultiNodeBlocks&        blocks);

size_t                         unreferencedBlocksNum(const DeviceBlockPool& pool);
DeviceBlockPoolPtr             makeStructuralDevicePool(size_t group_set_id);
std::shared_ptr<LoadOperation> makeLoadOperationForTest(Tier source_tier = Tier::HOST, uint64_t workflow_id = 1);
void releaseDeviceBlocks(BlockTreeCache& cache, const DeviceBlockPoolPtr& pool, const BlockIdList& blocks);
void releaseRequestRefsForTest(BlockTreeCache& cache, const std::vector<MultiNodeResource>& resources);

void prepareGroupSetsForTest(std::vector<GroupSetPtr>& group_sets);
void reserveEvictionSourceForTest(BlockTreeEvictor& evictor, const TransferDescriptor& desc);
EvictionTransferBatch chooseTransferVictimsForTest(
    BlockTreeEvictor& evictor, size_t group_set_id, Tier source_tier, Tier target_tier, size_t max_victim_count);

class CallbackBarrier {
public:
    void enterAndWait();
    void waitUntilEntered(size_t expected_count = 1);
    bool waitUntilEnteredFor(size_t expected_count, std::chrono::milliseconds timeout);
    void release();

private:
    std::mutex              mutex_;
    std::condition_variable cv_;
    size_t                  entered_count_{0};
    bool                    released_{false};
};

enum class TransferCopyAction {
    Succeed,
    Fail,
    Throw
};

const char* transferCopyActionName(TransferCopyAction action);

class ControlledPerRankBlockTransferEngine final: public PerRankBlockTransferEngine {
public:
    ControlledPerRankBlockTransferEngine(const std::vector<GroupSetPtr>&  groups,
                                         TransferCopyAction               action,
                                         std::shared_ptr<CallbackBarrier> barrier = nullptr);

    std::shared_ptr<TransferAsyncContext> executeBatch(TransferTask task) override;

    // Reconfigure only after all cache tasks settle and before submitting new work.
    void   setCopyBehavior(TransferCopyAction action, std::shared_ptr<CallbackBarrier> barrier);
    size_t submittedBatchCount() const;

private:
    TransferCopyAction               action_;
    std::shared_ptr<CallbackBarrier> barrier_;
    std::atomic<size_t>              submit_count_{0};
};

struct RecoveryTestOptions {
    int     rank{0};
    int64_t interval_ms{0};
    int64_t query_timeout_ms{1000};
    int64_t force_release_timeout_ms{60000};
};

std::unique_ptr<BlockTreeCache>
makeBlockTreeCacheForTest(std::vector<GroupSetPtr>                   group_sets,
                          BlockTreeCacheConfig                       config            = {},
                          std::shared_ptr<StorageBackend>            storage_backend   = nullptr,
                          std::shared_ptr<BroadcastManager>          broadcast_manager = nullptr,
                          std::shared_ptr<kmonitor::MetricsReporter> metrics_reporter  = nullptr,
                          RecoveryTestOptions                        recovery          = {},
                          const CacheConfig*                         storage_config    = nullptr);

bool insertGroupSetResources(BlockTreeCache&                                   cache,
                             const CacheKeysType&                              cache_keys,
                             const std::vector<std::vector<GroupSetResource>>& resources);

// Accepted resources keep the tree hold after temporary seed holds are released.
void releaseLowerTierSeedRefs(const std::vector<GroupSetPtr>&                   group_sets,
                              const std::vector<std::vector<GroupSetResource>>& resources);

class BlockTreeCacheTestPeer {
public:
    class ScopedQueueRejectionGuard {
    public:
        explicit ScopedQueueRejectionGuard(BlockTreeCache& cache);
        ~ScopedQueueRejectionGuard();

        ScopedQueueRejectionGuard(const ScopedQueueRejectionGuard&)            = delete;
        ScopedQueueRejectionGuard& operator=(const ScopedQueueRejectionGuard&) = delete;
        ScopedQueueRejectionGuard(ScopedQueueRejectionGuard&&)                 = delete;
        ScopedQueueRejectionGuard& operator=(ScopedQueueRejectionGuard&&)      = delete;

        bool armed() const;
        bool restore();

    private:
        BlockTreeCache* cache_{nullptr};
        bool            armed_{false};
    };

    static void   setPerRankBlockTransferEngineForTest(BlockTreeCache&               cache,
                                                       PerRankBlockTransferEnginePtr per_rank_transfer_engine);
    static void   setTierWatermarkForTest(BlockTreeCache& cache, Tier tier, double ratio);
    static void   setTierWatermarkForTest(BlockTreeCache& cache, Tier tier, double low_ratio, double high_ratio);
    static void   refreshCandidateForTest(BlockTreeCache& cache, TreeNode* node, size_t group_set_id);
    static void   markPathMatchedForTest(BlockTreeCache& cache, const std::vector<TreeNode*>& path);
    static size_t pendingEvictionReleasesForTest(const BlockTreeCache& cache);
    static void   runMaintenanceForTest(BlockTreeCache& cache);
    static bool
    evictOneForGroupSetForTest(BlockTreeCache& cache, size_t group_set_id, Tier tier, bool force_drop = false);
    static int  dropBlocksForTest(BlockTreeCache& cache, size_t num_blocks, Tier tier = Tier::DEVICE);
    static void waitForTaskPoolIdleForTest(const BlockTreeCache& cache);
    static void setTransferDrainObserverForTest(BlockTreeCache& cache, std::function<void()> observer);
    static std::unique_lock<std::mutex> lockForTest(const BlockTreeCache& cache);

private:
    static bool armQueueRejectionForTest(BlockTreeCache& cache);
    static bool restoreQueueAfterRejectionForTest(BlockTreeCache& cache);
};

class ScriptedPerRankBlockTransferEngine: public PerRankBlockTransferEngine {
public:
    explicit ScriptedPerRankBlockTransferEngine(const std::vector<GroupSetPtr>& groups,
                                                bool                            perform_successful_transfers = true,
                                                bool                            enable_disk_cache            = false);

    std::shared_ptr<TransferAsyncContext> executeBatch(TransferTask task) override;

    // Scripts the outcome of upcoming submits. Successful submits delegate to
    // the real engine unless perform_successful_transfers is false.
    void enqueue(bool success);
    void enqueueForGroupSet(size_t group_set_id, bool success);
    void clear();

    std::vector<TransferDescriptor> descriptors() const;
    size_t                          submittedBatchCount() const;
    size_t                          submittedDescriptorCount() const;

private:
    mutable std::mutex              mutex_;
    std::deque<bool>                results_;
    std::vector<std::deque<bool>>   group_set_results_;
    std::vector<TransferDescriptor> descriptors_;
    size_t                          submitted_batch_count_{0};
    bool                            perform_successful_transfers_{true};
};

struct FullSWAEnvironmentOptions {
    size_t task_pool_size{8};
    size_t business_queue_max_size{1000};
    size_t path_length{4};
    size_t usable_device_blocks{16};
    size_t usable_host_blocks{16};
    size_t usable_swa_host_blocks{0};  // Zero follows usable_host_blocks.
    size_t usable_disk_blocks{16};
    bool   enable_disk{true};
};

class FullSWAEnvironment {
public:
    static std::unique_ptr<FullSWAEnvironment> create(const FullSWAEnvironmentOptions& options = {});

    void insertRequestPath();
    void releaseRequestRefs();
    void releaseRequestRefsForGroup(int group_id);
    void releaseMatch(BlockTreeMatchResult& result);

    void evictAll(Tier tier);
    void runMaintenance();
    void dropAll();

    bool allResourcesAtTier(Tier tier) const;
    void expectPayloads() const;
    void expectAllBlocksFree() const;
    void expectPoolFreeCounts(const std::vector<size_t>& device_free,
                              const std::vector<size_t>& host_free,
                              const std::vector<size_t>& disk_free) const;

    std::vector<BlockIdxType>     blocksForDevicePool(size_t pool_id) const;
    std::vector<GroupSetResource> resourcesForPathNode(size_t path_index) const;

    CacheKeysType                                        keys;
    std::vector<GroupSetPtr>                             groups;
    std::vector<DeviceBlockPoolPtr>                      device_pools;
    std::vector<std::shared_ptr<HostBlockPool>>          host_pools;
    std::vector<std::shared_ptr<DiskBlockPool>>          disk_pools;
    std::shared_ptr<const CacheTopology>                 topology;
    std::vector<MultiNodeBlocks>                         request_blocks;
    std::shared_ptr<ScriptedPerRankBlockTransferEngine>  scripted_per_rank_transfer_engine;
    std::unique_ptr<BlockTreeCache>                      cache;

private:
    explicit FullSWAEnvironment(FullSWAEnvironmentOptions options);

    void fillRequestPayloads();
    void setTierWatermark(Tier tier, double ratio);

    FullSWAEnvironmentOptions options_;
    std::vector<bool>         request_refs_released_;
};

}  // namespace rtp_llm::block_tree_cache_test
