#include <gtest/gtest.h>

#include "rtp_llm/cpp/utils/TimeUtil.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "kmonitor/client/MetricsReporter.h"
#include "kmonitor/client/core/MetricsData.h"
#include "kmonitor/client/metric/GaugeMetric.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/BlockTreeEvictor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/EvictionTaskRunner.h"
#include "rtp_llm/cpp/cache/block_tree_cache/metrics/BlockTreeCacheMetricsReporter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheConfig.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeTaskPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DeviceBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/LinearGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/SWAGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DiskBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/test/PerRankBlockTransferEngineTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockDeleteTestPublisher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeReclaimer.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferBatchAsyncContext.h"
#include "rtp_llm/cpp/cache/events/KVCacheEventPublisher.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"

namespace rtp_llm {
namespace {

using block_tree_cache_test::chooseTransferVictimsForTest;

std::optional<EvictionDropTask>
chooseDropTaskForTest(BlockTreeEvictor& evictor, size_t group_set_id, Tier source_tier) {
    BlockTreeEvictor::DropBatchContext context;
    return evictor.chooseDropTask(
        group_set_id, source_tier, context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr);
}

auto chooseAndReserveVictimsForTest(
    BlockTreeEvictor& evictor, size_t group_set_id, Tier source_tier, Tier target_tier, size_t max_victim_count) {
    auto batch = chooseTransferVictimsForTest(evictor, group_set_id, source_tier, target_tier, max_victim_count);
    for (const auto& desc : batch.descriptors) {
        block_tree_cache_test::reserveEvictionSourceForTest(evictor, desc);
    }
    return batch;
}

using block_transfer_engine_test::bufferSafeResult;

using block_tree_cache_test::allocateBlockForTest;
using block_tree_cache_test::allocateBlocksForTest;
using block_tree_cache_test::allocateDeviceBlocksForTest;
using block_tree_cache_test::MultiNodeBlocks;
using block_tree_cache_test::releaseLowerTierSeedRefs;
using block_tree_cache_test::reserveEvictionSourceForTest;
using ScriptedTransferEngine = block_tree_cache_test::ScriptedPerRankBlockTransferEngine;
using block_tree_cache_test::unreferenceDeviceBlocksForTest;

double snapshotQps(kmonitor::MutableMetric* metric, const kmonitor::MetricsTags& tags) {
    if (metric == nullptr) {
        ADD_FAILURE() << "metric is null";
        return -1;
    }
    const auto        serving_tags = kmonTagsWithServiceStatus(&tags);
    kmonitor::Metric* qps_metric   = metric->DeclareMetric(&serving_tags);
    if (qps_metric == nullptr) {
        ADD_FAILURE() << "metric series is missing for tags=" << tags.ToString();
        return -1;
    }
    kmonitor::MetricsRecord record(nullptr, nullptr, 0);
    qps_metric->Snapshot(&record, 1000);
    EXPECT_TRUE(metric->UndeclareMetric(qps_metric));
    if (record.Values().size() != 1) {
        ADD_FAILURE() << "unexpected metric value count=" << record.Values().size();
        return -1;
    }
    return std::stod(record.Values().front()->Value());
}

kmonitor::MetricsTags evictionBlockTags(kmonitor::MetricsTags tags, const char* type) {
    tags.AddTag("type", type);
    return tags;
}

void expectCountSamples(kmonitor::MutableMetric* metric, const kmonitor::MetricsTags& tags, size_t count) {
    const auto serving_tags = kmonTagsWithServiceStatus(&tags);
    auto*      series       = metric->DeclareMetric(&serving_tags);
    auto*      gauge        = dynamic_cast<kmonitor::GaugeMetric*>(series);
    EXPECT_NE(gauge, nullptr);
    if (gauge != nullptr) {
        EXPECT_EQ(gauge->calculator_.Count(), count);
    }
    EXPECT_TRUE(metric->UndeclareMetric(series));
}

void expectEvictionVictimCounters(
    const EvictionVictimCounters&                                           counters,
    uint64_t                                                                calls,
    uint64_t                                                                selected,
    uint64_t                                                                scanned,
    std::initializer_list<std::pair<EvictionCandidateSkipReason, uint64_t>> skipped = {}) {
    EXPECT_TRUE(counters.observed);
    EXPECT_EQ(counters.calls, calls);
    EXPECT_EQ(counters.selected, selected);
    EXPECT_EQ(counters.scanned_candidates, scanned);
    std::array<uint64_t, static_cast<size_t>(EvictionCandidateSkipReason::COUNT)> expected{};
    for (const auto& [reason, count] : skipped) {
        expected[static_cast<size_t>(reason)] = count;
    }
    uint64_t total_skipped = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(counters.skipped[i], expected[i]) << kEvictionCandidateSkipReasonNames[i];
        total_skipped += counters.skipped[i];
    }
    // Every visit either returns the selected victim or has exactly one rejection reason.
    EXPECT_EQ(counters.scanned_candidates, counters.selected + total_skipped);
}

static_assert(!noexcept(std::declval<BlockTreeEvictor&>().runDropTask(std::declval<EvictionDropTask>())));

std::shared_ptr<FullGroupSet> makeFullGroup(const DeviceBlockPoolPtr& device_pool) {
    return std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, nullptr, nullptr);
}

class CountingMatchValidator: public MatchValidator {
public:
    CountingMatchValidator(std::unique_ptr<MatchValidator> validator, size_t& calls):
        validator_(std::move(validator)), calls_(calls) {}

    bool validate(const GroupSetResource& resource) override {
        ++calls_;
        return validator_->validate(resource);
    }

private:
    std::unique_ptr<MatchValidator> validator_;
    size_t&                         calls_;
};

template<typename Base>
class CountingMatchGroupSet: public Base {
public:
    using Base::Base;
    size_t validation_calls{0};

    std::unique_ptr<MatchValidator> createMatchValidator() override {
        return std::make_unique<CountingMatchValidator>(Base::createMatchValidator(), validation_calls);
    }
};

TreeNode* insertedNode(const BlockTreeInsertResult& result) {
    return result.inserted_nodes.back();
}

std::shared_ptr<HostBlockPool> makePinnedHostPool(size_t usable_blocks) {
    auto config                  = std::make_shared<HostBlockPoolConfig>();
    config->pool_type            = BlockPoolType::HOST;
    config->pool_name            = "block_tree_evictor_test_host";
    config->physical_block_count = usable_blocks + 1;
    config->payload_bytes                  = 64;
    config->stride_bytes                   = 4096;
    config->alignment                      = 4096;

    auto pool = std::make_shared<HostBlockPool>(config);
    if (!pool->init()) {
        return nullptr;
    }
    return pool;
}

class NoopDiskBlockIO final: public DiskBlockIO {
public:
    DiskBlockIOStatus openAndPreallocate(const std::string&, size_t, bool) override {
        return DiskBlockIOStatus::OK;
    }

    DiskBlockIOStatus read(uint64_t, void*, size_t) override {
        return DiskBlockIOStatus::OK;
    }

    DiskBlockIOStatus write(uint64_t, const void*, size_t) override {
        return DiskBlockIOStatus::OK;
    }

    DiskBlockIOStatus read(const std::vector<DiskRead>&) override {
        return DiskBlockIOStatus::OK;
    }

    DiskBlockIOStatus write(const std::vector<DiskWrite>&) override {
        return DiskBlockIOStatus::OK;
    }

    void close() override {}

    std::string debugString() const override {
        return "NoopDiskBlockIO";
    }
};

std::shared_ptr<DiskBlockPool>
makeTestDiskPool(size_t usable_blocks, const std::string& name, size_t stride_bytes = 64) {
    auto config                            = std::make_shared<DiskBlockPoolConfig>();
    config->pool_type                      = BlockPoolType::DISK;
    config->pool_name                      = name;
    config->work_dir                       = "/tmp";
    config->payload_bytes                  = 64;
    config->stride_bytes                   = stride_bytes;
    config->disk_size_bytes                = (usable_blocks + 1) * config->stride_bytes;
    config->physical_block_count           = usable_blocks + 1;
    config->buffered_io                    = true;

    auto pool = std::make_shared<DiskBlockPool>(config, std::make_unique<NoopDiskBlockIO>());
    if (!pool->init()) {
        return nullptr;
    }
    return pool;
}

DeviceBlockPoolPtr makeTestDevicePool(size_t usable_blocks, const std::string& name) {
    const size_t physical_blocks = usable_blocks + 1;
    const size_t block_bytes     = 16;

    MemoryLayoutConfig layout;
    layout.layer_num                  = 1;
    layout.block_num                  = static_cast<uint32_t>(physical_blocks);
    layout.dtype                      = TYPE_INT8;
    layout.kv_cache_offset_bytes      = 0;
    layout.kv_block_stride_bytes      = block_bytes;
    layout.kv_block_pool_size_bytes   = physical_blocks * block_bytes;
    layout.block_stride_bytes         = block_bytes;
    layout.total_size_bytes           = layout.kv_block_pool_size_bytes;
    layout.local_head_num_kv          = 1;
    layout.seq_size_per_block         = 1;
    layout.kernel_blocks_per_kv_block = 1;

    auto config                       = std::make_shared<DeviceBlockPoolConfig>();
    config->pool_type                 = BlockPoolType::DEVICE;
    config->pool_name                 = name;
    config->physical_block_count      = physical_blocks;
    config->total_size_bytes          = layout.total_size_bytes;
    config->memory_layouts            = {layout};
    config->use_device_malloc_backing = true;

    auto pool = std::make_shared<DeviceBlockPool>(config);
    if (!pool->init()) {
        return nullptr;
    }
    return pool;
}

void initializeGroups(const std::vector<GroupSetPtr>&                          groups,
                      const std::vector<DeviceBlockPoolPtr>&                   device_pools,
                      std::vector<block_transfer_engine_test::TestGroupConfig> group_bases) {
    RTP_LLM_CHECK(groups.size() == device_pools.size());
    RTP_LLM_CHECK(groups.size() == group_bases.size());
    auto   topology     = block_transfer_engine_test::makeTestTopology(std::move(group_bases));
    size_t group_set_id = 0;
    for (const auto& tag : topology->groupTags()) {
        groups[group_set_id]->initialize(group_set_id,
                                         topology,
                                         {tag},
                                         {},
                                         groups[group_set_id]->diskPool() ?
                                             groups[group_set_id]->diskPool()->strideBytes() :
                                             topology->blockSizeBytesForGroup(tag));
        ++group_set_id;
    }
}

void initializeFullGroup(const GroupSetPtr& group, const DeviceBlockPoolPtr& device_pool) {
    initializeGroups(
        {group},
        {device_pool},
        {block_transfer_engine_test::makeTestGroupBase(defaultCacheGroupPolicy(CacheGroupType::FULL), {0}, 16)});
}

std::vector<GroupSetPtr> makeCascadeGroups(size_t device_capacity = 2) {
    auto full_device_pool   = makeTestDevicePool(device_capacity, "cascade_policy_full");
    auto swa_device_pool    = makeTestDevicePool(device_capacity, "cascade_policy_swa");
    auto linear_device_pool = makeTestDevicePool(device_capacity, "cascade_policy_linear");
    auto full               = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{full_device_pool}, makePinnedHostPool(4), nullptr);
    auto swa = std::make_shared<SWAGroupSet>(
        2, 1, std::vector<DeviceBlockPoolPtr>{swa_device_pool}, makePinnedHostPool(4), nullptr);
    auto linear = std::make_shared<LinearGroupSet>(
        std::vector<DeviceBlockPoolPtr>{linear_device_pool}, makePinnedHostPool(4), nullptr);
    auto full_policy                  = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto swa_policy                   = defaultCacheGroupPolicy(CacheGroupType::SWA);
    auto linear_policy                = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    full_policy.enable_prefix_reuse   = true;
    swa_policy.enable_prefix_reuse    = true;
    linear_policy.enable_prefix_reuse = true;
    swa_policy.sliding_window_size    = 2;
    std::vector<GroupSetPtr> groups   = {full, swa, linear};
    initializeGroups(groups,
                     {full_device_pool, swa_device_pool, linear_device_pool},
                     {block_transfer_engine_test::makeTestGroupBase(full_policy, {0}, 16),
                      block_transfer_engine_test::makeTestGroupBase(swa_policy, {0}, 16),
                      block_transfer_engine_test::makeTestGroupBase(linear_policy, {0}, 16)});
    return groups;
}

TreeNode* insertCascadeLeafWithDeviceLinear(BlockTree& tree, const std::vector<GroupSetPtr>& groups) {
    std::vector<GroupSetResource> resources(groups.size());
    // FULL and SWA live on HOST; LINEAR lives only on DEVICE.
    for (size_t group_set_id = 0; group_set_id < 2; ++group_set_id) {
        const BlockIdxType host_block =
            allocateBlockForTest(*groups[group_set_id], Tier::HOST, BlockTreeRefType::CACHE);
        RTP_LLM_CHECK(!isNullBlockIdx(host_block));
        resources[group_set_id].host_block = host_block;
    }
    const MultiNodeBlocks linear_device_blocks = allocateDeviceBlocksForTest(*groups[2], 1, BlockTreeRefType::CACHE);
    RTP_LLM_CHECK(linear_device_blocks.size() == 1);
    resources[2].device_blocks = linear_device_blocks.front();

    auto inserted = tree.insertNode({100}, {resources}, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(groups, {resources});
    unreferenceDeviceBlocksForTest(*groups[2], linear_device_blocks, BlockTreeRefType::CACHE);
    RTP_LLM_CHECK(inserted.inserted_nodes.size() == 1);
    return inserted.inserted_nodes.front();
}

GroupSetResource makeResource(Tier tier, BlockIdxType block) {
    GroupSetResource resource;
    switch (tier) {
        case Tier::DEVICE:
            resource.device_blocks = {block};
            break;
        case Tier::HOST:
            resource.host_block = block;
            break;
        case Tier::DISK:
            resource.disk_block = block;
            break;
        default:
            break;
    }
    return resource;
}

BlockTreeCacheConfig makeEvictorConfig(size_t batch_size) {
    BlockTreeCacheConfig config;
    config.enable_host_cache                  = true;
    config.enable_disk_cache                  = true;
    config.disk_eviction_policy               = EvictionPolicy::FIFO;
    config.device_host_timeout_ms             = BlockTreeTaskPool::kDefaultQueueWaitTimeout.count();
    config.host_to_disk_timeout_ms            = BlockTreeTaskPool::kDefaultQueueWaitTimeout.count();
    config.max_descriptors_per_transfer_batch = batch_size;
    return config;
}

BlockTreeCacheConfig makePolicyEvictorConfig(EvictionPolicy policy) {
    auto config                   = makeEvictorConfig(8);
    config.device_eviction_policy = policy;
    config.host_eviction_policy   = policy;
    config.disk_eviction_policy   = policy;
    return config;
}

class TestEvictorRuntime {
public:
    TestEvictorRuntime():
        kmonitor_metrics_reporter_(std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{})),
        metrics_reporter_(kmonitor_metrics_reporter_) {}

    std::unique_ptr<BlockTreeEvictor> make(BlockTree* tree, BlockTreeCacheConfig config, BlockTreeTaskPool* task_pool) {
        config_              = std::move(config);
        transfer_engine_     = std::make_shared<ScriptedTransferEngine>(tree->groupSets(), false, false);
        transfer_dispatcher_ =
            std::make_unique<BlockTransferDispatcher>(transfer_engine_, std::make_shared<BlockTreeReclaimer>());
        return std::make_unique<BlockTreeEvictor>(
            tree, config_, transfer_dispatcher_.get(), task_pool, metrics_reporter_, mutex_, [] {});
    }

    std::unique_ptr<BlockTreeEvictor> make(BlockTree* tree, BlockTreeTaskPool* task_pool = nullptr) {
        return make(tree, makeEvictorConfig(8), task_pool);
    }

    std::shared_ptr<ScriptedTransferEngine> transferEngine() const {
        return transfer_engine_;
    }

    size_t transferCount() const {
        return transfer_engine_->submittedBatchCount();
    }

    std::shared_ptr<kmonitor::MetricsReporter> metricsReporter() const {
        return kmonitor_metrics_reporter_;
    }

private:
    BlockTreeCacheConfig                       config_;
    std::shared_ptr<kmonitor::MetricsReporter> kmonitor_metrics_reporter_;
    BlockTreeCacheMetricsReporter              metrics_reporter_{nullptr};
    std::shared_ptr<ScriptedTransferEngine>    transfer_engine_;
    std::unique_ptr<BlockTransferDispatcher>   transfer_dispatcher_;
    std::mutex                                 mutex_;
};

class DeferredEvictionTransferEngine final: public PerRankBlockTransferEngine {
public:
    explicit DeferredEvictionTransferEngine(const std::vector<GroupSetPtr>& groups):
        PerRankBlockTransferEngine(groups) {}

    std::shared_ptr<TransferAsyncContext> executeBatch(TransferTask task) override {
        const auto& descriptors = task.descriptors();
        auto        context     = std::make_shared<TransferBatchAsyncContext>();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            descriptors_.emplace_back(descriptors.begin(), descriptors.end());
            contexts_.push_back(context);
        }
        cv_.notify_all();
        return context;
    }

    bool waitForBatchCount(size_t expected, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, timeout, [&] { return contexts_.size() >= expected; });
    }

    bool completeGroupSet(size_t group_set_id, bool success) {
        std::shared_ptr<TransferBatchAsyncContext> context;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (size_t index = 0; index < descriptors_.size(); ++index) {
                if (descriptors_[index].size() == 1 && descriptors_[index].front().group_set_id == group_set_id) {
                    context = contexts_[index];
                    break;
                }
            }
        }
        if (context == nullptr) {
            return false;
        }
        const auto status = success ? ErrorInfo::OkStatus() : ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "injected failure");
        context->complete(bufferSafeResult(status));
        return true;
    }

    bool completeBatch(size_t batch_index, bool success) {
        std::shared_ptr<TransferBatchAsyncContext> context;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (batch_index >= contexts_.size()) {
                return false;
            }
            context = contexts_[batch_index];
        }
        auto status = success ? ErrorInfo::OkStatus() : ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "injected failure");
        context->complete(bufferSafeResult(std::move(status)));
        return true;
    }

    std::vector<TransferDescriptor> batchDescriptors(size_t batch_index) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (batch_index >= descriptors_.size()) {
            return {};
        }
        return descriptors_[batch_index];
    }

    std::optional<TransferDescriptor> descriptorForGroupSet(size_t group_set_id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& batch : descriptors_) {
            if (batch.size() == 1 && batch.front().group_set_id == group_set_id) {
                return batch.front();
            }
        }
        return std::nullopt;
    }

private:
    mutable std::mutex                                      mutex_;
    std::condition_variable                                 cv_;
    std::vector<std::vector<TransferDescriptor>>            descriptors_;
    std::vector<std::shared_ptr<TransferBatchAsyncContext>> contexts_;
};

class BlockTreeEvictorTestPeer {
public:
    static EvictionDropTask
    createDropTask(BlockTreeEvictor& evictor, TreeNode* node, size_t group_set_id, Tier source_tier) {
        return evictor.createDropTask(evictor.planDropTask(node, group_set_id, source_tier, nullptr), nullptr);
    }

    static void runDropTask(BlockTreeEvictor&                   evictor,
                            TreeNode*                           node,
                            size_t                              group_set_id,
                            Tier                                source_tier,
                            BlockTreeEvictor::DropBatchContext* context = nullptr) {
        evictor.runDropTask(evictor.planDropTask(node, group_set_id, source_tier, context), context);
    }

    static void rollbackDesc(BlockTreeEvictor& evictor, const TransferDescriptor& eviction_desc) {
        evictor.rollbackTransferLocked({eviction_desc});
    }
};

TEST(BlockTreeEvictorAsyncTest, PendingTransferDoesNotOccupyBusinessWorker) {
    auto device_pool = makeTestDevicePool(1, "async_eviction_device");
    auto host_pool   = makePinnedHostPool(1);
    ASSERT_NE(device_pool, nullptr);
    ASSERT_NE(host_pool, nullptr);
    auto group = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, host_pool, nullptr);
    initializeFullGroup(group, device_pool);
    std::vector<GroupSetPtr> groups = {group};
    BlockTree                tree(groups);

    BlockTreeTaskPool task_pool(/*thread_count=*/1, /*queue_size=*/1, "eviction_async_test");
    ASSERT_TRUE(task_pool.start());
    auto                          deferred_engine = std::make_shared<DeferredEvictionTransferEngine>(groups);
    BlockTransferDispatcher       dispatcher(deferred_engine, std::make_shared<BlockTreeReclaimer>());
    BlockTreeCacheMetricsReporter metrics_reporter{nullptr};
    std::mutex                    cache_mutex;
    size_t                        watermark_checks = 0;
    const auto                    config           = makeEvictorConfig(8);
    BlockTreeEvictor              evictor(&tree, config, &dispatcher, &task_pool, metrics_reporter, cache_mutex, [&] {
        EXPECT_EQ(evictor.pending_release_counts_.at(device_pool.get()), 0u);
        ++watermark_checks;
    });

    MultiNodeBlocks device_blocks = allocateDeviceBlocksForTest(*group, 1, BlockTreeRefType::CACHE);
    ASSERT_EQ(device_blocks.size(), 1u);
    const BlockIdxType source = device_blocks.front().front();
    auto               inserted =
        tree.insertNode({100}, {{makeResource(Tier::DEVICE, source)}}, /*collect_path=*/false, /*is_resident=*/false);
    unreferenceDeviceBlocksForTest(*group, device_blocks, BlockTreeRefType::CACHE);
    evictor.onInserted(inserted);

    ASSERT_TRUE(evictor.batchEvictLocked(
        /*group_set_id=*/0, Tier::DEVICE, /*max_victim_count=*/1));
    ASSERT_TRUE(deferred_engine->waitForBatchCount(1, std::chrono::seconds(2)));

    std::mutex              marker_mutex;
    std::condition_variable marker_cv;
    bool                    marker_ran = false;
    ASSERT_TRUE(task_pool.submit(BlockTreeTaskClass::BACKGROUND, [&] {
        {
            std::lock_guard<std::mutex> lock(marker_mutex);
            marker_ran = true;
        }
        marker_cv.notify_one();
    }));
    {
        std::unique_lock<std::mutex> lock(marker_mutex);
        EXPECT_TRUE(marker_cv.wait_for(lock, std::chrono::milliseconds(300), [&] { return marker_ran; }));
    }
    EXPECT_EQ(watermark_checks, 0u);

    ASSERT_TRUE(deferred_engine->completeGroupSet(0, true));
    task_pool.waitForIdle();
    EXPECT_EQ(watermark_checks, 1u);
    task_pool.shutdown();
}

class MultiGroupAsyncEvictionEnvironment {
public:
    MultiGroupAsyncEvictionEnvironment():
        kmonitor_metrics_reporter_(std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{})),
        metrics_reporter_(kmonitor_metrics_reporter_) {}

    ~MultiGroupAsyncEvictionEnvironment() {
        if (task_pool_ != nullptr) {
            task_pool_->shutdown();
        }
    }

    bool init(CacheGroupType secondary_type              = CacheGroupType::LINEAR,
              size_t         max_descriptors_per_batch   = 8,
              size_t         secondary_disk_stride_bytes = 64) {
        const auto* test_info = ::testing::UnitTest::GetInstance()->current_test_info();
        if (test_info == nullptr) {
            return false;
        }
        const std::string test_name = test_info->name();
        device_pools_               = {makeTestDevicePool(4, test_name + "_device_0"),
                                       makeTestDevicePool(4, test_name + "_device_1")};
        host_pools_                 = {makePinnedHostPool(4), makePinnedHostPool(4)};
        disk_pools_                 = {makeTestDiskPool(4, test_name + "_disk_0"),
                                       makeTestDiskPool(4, test_name + "_disk_1", secondary_disk_stride_bytes)};
        if (device_pools_[0] == nullptr || device_pools_[1] == nullptr || host_pools_[0] == nullptr
            || host_pools_[1] == nullptr || disk_pools_[0] == nullptr || disk_pools_[1] == nullptr) {
            return false;
        }

        groups_               = {std::make_shared<FullGroupSet>(
                       std::vector<DeviceBlockPoolPtr>{device_pools_[0]}, host_pools_[0], disk_pools_[0]),
                                 std::make_shared<LinearGroupSet>(
                       std::vector<DeviceBlockPoolPtr>{device_pools_[1]}, host_pools_[1], disk_pools_[1])};
        auto full_policy      = defaultCacheGroupPolicy(CacheGroupType::FULL);
        auto secondary_policy = defaultCacheGroupPolicy(secondary_type);
        if (secondary_type == CacheGroupType::SWA) {
            groups_[1] = std::make_shared<SWAGroupSet>(
                2, 1, std::vector<DeviceBlockPoolPtr>{device_pools_[1]}, host_pools_[1], disk_pools_[1]);
            secondary_policy.sliding_window_size = 2;
        }
        full_policy.enable_prefix_reuse      = true;
        secondary_policy.enable_prefix_reuse = true;
        initializeGroups(groups_,
                         device_pools_,
                         {block_transfer_engine_test::makeTestGroupBase(full_policy, {0}, 16),
                          block_transfer_engine_test::makeTestGroupBase(secondary_policy, {0}, 16)});

        tree_      = std::make_unique<BlockTree>(groups_);
        task_pool_ = std::make_unique<BlockTreeTaskPool>(/*thread_count=*/2, /*queue_size=*/2, test_name);
        if (!task_pool_->start()) {
            return false;
        }
        transfer_engine_     = std::make_shared<DeferredEvictionTransferEngine>(groups_);
        transfer_dispatcher_ =
            std::make_unique<BlockTransferDispatcher>(transfer_engine_, std::make_shared<BlockTreeReclaimer>());
        config_  = makeEvictorConfig(max_descriptors_per_batch);
        evictor_ = std::make_unique<BlockTreeEvictor>(tree_.get(),
                                                      config_,
                                                      transfer_dispatcher_.get(),
                                                      task_pool_.get(),
                                                      metrics_reporter_,
                                                      cache_mutex_,
                                                      [this] { ++watermark_checks_; });
        return true;
    }

    TreeNode* insertDeviceNode() {
        std::vector<GroupSetResource> resources(groups_.size());
        std::vector<MultiNodeBlocks>  seed_blocks(groups_.size());
        device_sources_.resize(groups_.size(), NULL_BLOCK_IDX);
        for (size_t group_set_id = 0; group_set_id < groups_.size(); ++group_set_id) {
            seed_blocks[group_set_id] = allocateDeviceBlocksForTest(*groups_[group_set_id], 1, BlockTreeRefType::CACHE);
            if (seed_blocks[group_set_id].size() != 1 || seed_blocks[group_set_id].front().size() != 1) {
                return nullptr;
            }
            device_sources_[group_set_id]         = seed_blocks[group_set_id].front().front();
            resources[group_set_id].device_blocks = seed_blocks[group_set_id].front();
        }
        auto result = tree_->insertNode({100}, {resources}, /*collect_path=*/false, /*is_resident=*/false);
        for (size_t group_set_id = 0; group_set_id < groups_.size(); ++group_set_id) {
            unreferenceDeviceBlocksForTest(*groups_[group_set_id], seed_blocks[group_set_id], BlockTreeRefType::CACHE);
        }
        evictor_->onInserted(result);
        return insertedNode(result);
    }

    std::vector<TreeNode*> insertParentDeviceChildHost() {
        std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(groups_.size()));
        std::vector<MultiNodeBlocks>               device_seed_blocks(groups_.size());
        device_sources_.resize(groups_.size(), NULL_BLOCK_IDX);
        host_sources_.resize(groups_.size(), NULL_BLOCK_IDX);
        for (size_t group_set_id = 0; group_set_id < groups_.size(); ++group_set_id) {
            device_seed_blocks[group_set_id] =
                allocateDeviceBlocksForTest(*groups_[group_set_id], 1, BlockTreeRefType::CACHE);
            if (device_seed_blocks[group_set_id].size() != 1 || device_seed_blocks[group_set_id].front().size() != 1) {
                return {};
            }
            device_sources_[group_set_id]            = device_seed_blocks[group_set_id].front().front();
            resources[0][group_set_id].device_blocks = device_seed_blocks[group_set_id].front();
            host_sources_[group_set_id] =
                allocateBlockForTest(*groups_[group_set_id], Tier::HOST, BlockTreeRefType::CACHE);
            if (isNullBlockIdx(host_sources_[group_set_id])) {
                return {};
            }
            resources[1][group_set_id].host_block = host_sources_[group_set_id];
        }
        auto result = tree_->insertNode({100, 200}, resources, /*collect_path=*/false, /*is_resident=*/false);
        for (size_t group_set_id = 0; group_set_id < groups_.size(); ++group_set_id) {
            unreferenceDeviceBlocksForTest(
                *groups_[group_set_id], device_seed_blocks[group_set_id], BlockTreeRefType::CACHE);
        }
        releaseLowerTierSeedRefs(groups_, resources);
        evictor_->onInserted(result);
        return tree_->findNode({100, 200});
    }

    size_t pendingReleaseCount() const {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        size_t                      count = 0;
        for (const auto& [_, pending] : evictor_->pending_release_counts_) {
            count += pending;
        }
        return count;
    }

    std::shared_ptr<kmonitor::MetricsReporter> metricsReporter() const {
        return kmonitor_metrics_reporter_;
    }

    BlockTreeCacheConfig                            config_;
    std::vector<DeviceBlockPoolPtr>                 device_pools_;
    std::vector<std::shared_ptr<HostBlockPool>>     host_pools_;
    std::vector<std::shared_ptr<DiskBlockPool>>     disk_pools_;
    std::vector<GroupSetPtr>                        groups_;
    std::vector<BlockIdxType>                       device_sources_;
    std::vector<BlockIdxType>                       host_sources_;
    std::unique_ptr<BlockTree>                      tree_;
    std::unique_ptr<BlockTreeTaskPool>              task_pool_;
    std::shared_ptr<DeferredEvictionTransferEngine> transfer_engine_;
    std::unique_ptr<BlockTransferDispatcher>        transfer_dispatcher_;
    std::shared_ptr<kmonitor::MetricsReporter>      kmonitor_metrics_reporter_;
    BlockTreeCacheMetricsReporter                   metrics_reporter_{nullptr};
    std::mutex                                      cache_mutex_;
    std::unique_ptr<BlockTreeEvictor>               evictor_;

    std::atomic<size_t> watermark_checks_{0};
};

class HostDiskWatermarkTest: public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(
            env_.init(CacheGroupType::SWA, /*max_descriptors_per_batch=*/1, /*secondary_disk_stride_bytes=*/128));
        hostLimits().max_pending_bytes          = 64;
        env_.evictor_->schedule_capacity_check_ = [this] {
            ++env_.watermark_checks_;
            env_.evictor_->scheduleWatermarkEvictions(Tier::HOST, watermark_);
        };
    }

    void TearDown() override {
        if (env_.evictor_ == nullptr) {
            return;
        }
        env_.task_pool_->waitForIdle();
        {
            std::lock_guard<std::mutex> lock(env_.cache_mutex_);
            env_.evictor_->schedule_capacity_check_ = [] {};
        }
        env_.task_pool_->stopAdmission();
        for (size_t i = 0; !env_.transfer_engine_->batchDescriptors(i).empty(); ++i) {
            env_.transfer_engine_->completeBatch(i, false);
        }
        env_.task_pool_->waitForIdle();
    }

    EvictionBatchLimits& hostLimits() {
        return env_.evictor_->watermarkStrategy(Tier::HOST)->limits_;
    }

    void insertHostNodes(size_t count, std::optional<size_t> group_set_id = std::nullopt) {
        std::lock_guard<std::mutex> lock(env_.cache_mutex_);
        for (size_t i = 0; i < count; ++i) {
            std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(2));
            for (size_t gid = 0; gid < 2; ++gid) {
                if (group_set_id && gid != *group_set_id) {
                    continue;
                }
                resources[0][gid].host_block =
                    allocateBlockForTest(*env_.groups_[gid], Tier::HOST, BlockTreeRefType::CACHE);
                ASSERT_FALSE(isNullBlockIdx(resources[0][gid].host_block));
            }
            auto inserted = env_.tree_->insertNode({next_key_++}, resources, false, false);
            releaseLowerTierSeedRefs(env_.groups_, resources);
            env_.evictor_->onInserted(inserted);
        }
    }

    void fillDiskLocked(size_t group_set_id) {
        for (int i = 0; i < 4; ++i) {
            std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(2));
            resources[0][group_set_id].disk_block =
                allocateBlockForTest(*env_.groups_[group_set_id], Tier::DISK, BlockTreeRefType::CACHE);
            ASSERT_FALSE(isNullBlockIdx(resources[0][group_set_id].disk_block));
            auto inserted = env_.tree_->insertNode({next_key_++}, resources, false, false);
            releaseLowerTierSeedRefs(env_.groups_, resources);
            env_.evictor_->onInserted(inserted);
        }
    }

    void schedule() {
        env_.evictor_->scheduleWatermarkEvictions(Tier::HOST, watermark_);
        env_.task_pool_->waitForIdle();
    }

    void complete(size_t batch_index, bool success = true) {
        ASSERT_TRUE(env_.transfer_engine_->completeBatch(batch_index, success));
        env_.task_pool_->waitForIdle();
    }

    void expectBatch(size_t index, size_t group_set_id) {
        const auto descriptors = env_.transfer_engine_->batchDescriptors(index);
        ASSERT_EQ(descriptors.size(), 1u);
        EXPECT_EQ(descriptors.front().group_set_id, group_set_id);
        EXPECT_EQ(descriptors.front().source_tier, Tier::HOST);
        EXPECT_EQ(descriptors.front().target_tier, Tier::DISK);
        EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(index + 1).empty());
        EXPECT_EQ(env_.pendingReleaseCount(), 1u);
    }

    void expectEvictionQps(size_t group_set_id, double total, double failed) {
        auto* metrics = env_.metricsReporter()->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
        ASSERT_NE(metrics, nullptr);
        kmonitor::MetricsTags tags("tier", tierName(Tier::HOST));
        tags.AddTag("trigger_type", "watermark");
        tags.AddTag("group_type", metricCacheGroupTypeName(env_.groups_[group_set_id]->groupType()));
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "total")), total);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "fail")), failed);
    }

    MultiGroupAsyncEvictionEnvironment env_;
    TierWatermark                      watermark_{0.25, 0.75};
    int64_t                            next_key_{100};
};

TEST(BlockTreeEvictorCascadeTest, DiskEvictionRecomputesHostDemandAfterSparseLinearParentIsRemoved) {
    for (size_t limit : {1u, 2u}) {
        SCOPED_TRACE(limit);
        MultiGroupAsyncEvictionEnvironment env;
        ASSERT_TRUE(env.init(CacheGroupType::LINEAR, limit));
        const auto resource = [&](size_t group_set_id, Tier tier) {
            return makeResource(tier, allocateBlockForTest(*env.groups_[group_set_id], tier, BlockTreeRefType::CACHE));
        };
        const auto insert = [&](CacheKeysType keys, std::vector<std::vector<GroupSetResource>> resources) {
            auto inserted = env.tree_->insertNode(keys, resources, false, false);
            releaseLowerTierSeedRefs(env.groups_, resources);
            env.evictor_->onInserted(inserted);
        };
        insert({10, 11}, {{resource(0, Tier::HOST), {}}, {resource(0, Tier::DISK), resource(1, Tier::DISK)}});
        for (int key : {20, 30}) {
            insert({key}, {{resource(0, Tier::HOST), {}}});
        }
        for (int key : {40, 50, 60}) {
            insert({key}, {{resource(0, Tier::DISK), {}}});
        }
        ASSERT_EQ(env.disk_pools_[0]->freeBlocksNum(), 0u);
        env.evictor_->scheduleWatermarkEvictions(Tier::HOST, TierWatermark{0.25, 0.75});
        env.task_pool_->waitForIdle();
        const auto batch = env.transfer_engine_->batchDescriptors(0);
        EXPECT_TRUE(env.tree_->findNode({10}).empty());
        EXPECT_EQ(batch.size(), 1u);
        EXPECT_EQ(env.disk_pools_[0]->referencedBlocksNum(BlockTreeRefType::EVICT), 1u);
        EXPECT_EQ(env.tree_->findNode({40}).size(), limit == 1 ? 1u : 0u);
        EXPECT_EQ(env.tree_->findNode({50}).size(), 1u);
        EXPECT_EQ(env.tree_->findNode({60}).size(), 1u);
        EXPECT_EQ(env.disk_pools_[0]->freeBlocksNum(), limit - 1);
        if (!batch.empty()) {
            EXPECT_TRUE(env.transfer_engine_->completeBatch(0, false));
            env.task_pool_->waitForIdle();
        }
    }
}

TEST_F(HostDiskWatermarkTest, SettlesOneBatchAtATimeInRoundRobinOrder) {
    insertHostNodes(3);
    schedule();
    for (size_t i = 0; i < 4; ++i) {
        schedule();
        schedule();
        expectBatch(i, i % 2);
        if (i == 0) {
            EXPECT_EQ(env_.disk_pools_[1]->usedBlocksNum(), 0u);
        }
        complete(i);
    }
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
    for (size_t gid = 0; gid < 2; ++gid) {
        EXPECT_EQ(env_.host_pools_[gid]->usedBlocksNum(), 1u);
        EXPECT_EQ(env_.disk_pools_[gid]->usedBlocksNum(), 2u);
    }
    insertHostNodes(1);
    schedule();
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(4).empty());
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
}

TEST_F(HostDiskWatermarkTest, BothGroupsMakeProgressUnderContinuousGrowth) {
    insertHostNodes(3);
    schedule();
    for (size_t i = 0; i < 6; ++i) {
        const size_t group = i % 2;
        expectBatch(i, group);
        insertHostNodes(1, group);
        // Repeated watermark checks must not reset the scheduling cursor.
        schedule();
        schedule();
        expectBatch(i, group);
        complete(i);
    }
    EXPECT_EQ(env_.disk_pools_[0]->usedBlocksNum(), 4u);
    EXPECT_EQ(env_.disk_pools_[1]->usedBlocksNum(), 3u);
    expectBatch(6, 0);
}

TEST_F(HostDiskWatermarkTest, LargeBudgetSubmitsOneBatchPerGroupPerCheck) {
    hostLimits().max_pending_bytes = 256 * 1024 * 1024;
    insertHostNodes(3);
    schedule();
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(0).size(), 1u);
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(1).size(), 1u);
    EXPECT_NE(env_.transfer_engine_->batchDescriptors(0).front().group_set_id,
              env_.transfer_engine_->batchDescriptors(1).front().group_set_id);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(2).empty());
    EXPECT_EQ(env_.pendingReleaseCount(), 2u);
    for (size_t i = 0; i < 4; ++i) {
        complete(i);
    }
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(4).empty());
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.host_pools_[1]->usedBlocksNum(), 1u);
}

TEST_F(HostDiskWatermarkTest, NextGroupEvictsDiskWhileFirstWriteUsesTheBudget) {
    hostLimits().max_descriptors_per_batch = 3;
    insertHostNodes(3);
    {
        std::lock_guard<std::mutex> lock(env_.cache_mutex_);
        fillDiskLocked(0);
        fillDiskLocked(1);
    }
    schedule();
    EXPECT_EQ(env_.disk_pools_[0]->referencedBlocksNum(BlockTreeRefType::EVICT), 1u);
    EXPECT_EQ(env_.evictor_->candidateCount(0, Tier::HOST), 2u);
    EXPECT_EQ(env_.evictor_->candidateCount(1, Tier::HOST), 3u);
    expectBatch(0, 0);
    EXPECT_EQ(env_.disk_pools_[1]->freeBlocksNum(), 1u);
    EXPECT_EQ(env_.disk_pools_[1]->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    schedule();
    expectBatch(0, 0);
    EXPECT_EQ(env_.disk_pools_[1]->freeBlocksNum(), 1u);
    for (size_t batch = 0; batch < 4; ++batch) {
        expectBatch(batch, batch % 2);
        complete(batch);
    }
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(4).empty());
}

TEST_F(HostDiskWatermarkTest, NewHostWatermarkEvictsItsOwnDiskWhileAnotherWriteIsPending) {
    insertHostNodes(3, /*group_set_id=*/0);
    schedule();
    expectBatch(0, 0);

    insertHostNodes(3, /*group_set_id=*/1);
    {
        std::lock_guard<std::mutex> lock(env_.cache_mutex_);
        fillDiskLocked(1);
    }
    schedule();
    EXPECT_EQ(env_.disk_pools_[1]->freeBlocksNum(), 1u);
    EXPECT_EQ(env_.disk_pools_[1]->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    expectBatch(0, 0);
    complete(0);
    expectBatch(1, 1);
}

TEST_F(HostDiskWatermarkTest, NextGroupSubmitsBeforeFirstWriteCompletesWhenBudgetAllows) {
    hostLimits().max_pending_bytes = 192;
    insertHostNodes(3);
    {
        std::lock_guard<std::mutex> lock(env_.cache_mutex_);
        fillDiskLocked(0);
        fillDiskLocked(1);
    }
    schedule();
    EXPECT_EQ(env_.pendingReleaseCount(), 2u);
    for (const auto& pool : env_.disk_pools_) {
        EXPECT_EQ(pool->referencedBlocksNum(BlockTreeRefType::EVICT), 1u);
    }
}

TEST_F(HostDiskWatermarkTest, FrozenHostLeavesPreparedDiskSpaceForRetryAndLetsNextGroupSubmit) {
    insertHostNodes(3);
    BlockIdList frozen;
    {
        std::lock_guard<std::mutex> lock(env_.cache_mutex_);
        fillDiskLocked(0);
        for (auto* node : env_.evictor_->candidateNodes(0, Tier::HOST)) {
            const auto block = node->group_set_resources[0].host_block;
            env_.host_pools_[0]->freezeBlock(block);
            frozen.push_back(block);
        }
    }
    schedule();
    EXPECT_EQ(env_.disk_pools_[0]->freeBlocksNum(), 1u);
    EXPECT_EQ(env_.disk_pools_[0]->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    expectBatch(0, 1);
    schedule();
    EXPECT_EQ(env_.disk_pools_[0]->freeBlocksNum(), 1u);
    env_.host_pools_[0]->prepareFrozenReferenceRelease(frozen)();
}

TEST_F(HostDiskWatermarkTest, LargerGroupWaitsForBudgetWithoutSmallGroupRefilling) {
    hostLimits().max_pending_bytes = 128;
    insertHostNodes(3, /*group_set_id=*/0);
    schedule();
    schedule();
    insertHostNodes(3, /*group_set_id=*/1);
    schedule();
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(0).size(), 1u);
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(1).size(), 1u);
    insertHostNodes(1, 0);
    complete(0);
    // Only 64 bytes are free; leave them for the waiting 128-byte SWA block.
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(2).empty());
    schedule();
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(2).empty());
    complete(1);
    expectBatch(2, 1);
    complete(2);
    expectBatch(3, 0);
}

TEST_F(HostDiskWatermarkTest, PendingGroupAllowsOtherGroupToReachLowWithinSharedBudget) {
    hostLimits().max_pending_bytes         = 256;
    hostLimits().max_descriptors_per_batch = 2;
    insertHostNodes(3);
    schedule();
    ASSERT_FALSE(env_.transfer_engine_->batchDescriptors(0).empty());
    const size_t full_index = env_.transfer_engine_->batchDescriptors(0).front().group_set_id == 0 ? 0 : 1;
    const size_t swa_index  = 1 - full_index;
    const auto   full       = env_.transfer_engine_->batchDescriptors(full_index);
    const auto   swa        = env_.transfer_engine_->batchDescriptors(swa_index);
    ASSERT_EQ(full.size(), 2u);
    ASSERT_EQ(swa.size(), 1u);
    EXPECT_EQ(full.front().group_set_id, 0u);
    EXPECT_EQ(swa.front().group_set_id, 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 3u);
    EXPECT_EQ(full.size() * env_.disk_pools_[0]->strideBytes() + swa.size() * env_.disk_pools_[1]->strideBytes(),
              hostLimits().max_pending_bytes);
    schedule();
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(2).empty());

    complete(swa_index);
    const auto next_swa = env_.transfer_engine_->batchDescriptors(2);
    ASSERT_EQ(next_swa.size(), 1u);
    EXPECT_EQ(next_swa.front().group_set_id, 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 3u);
    complete(2);
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 3u);
    EXPECT_EQ(env_.host_pools_[1]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 2u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(3).empty());

    complete(full_index);
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
}

TEST_F(HostDiskWatermarkTest, CompletedBatchKeepsRoundWhileWaitingForSharedBudget) {
    hostLimits().max_pending_bytes         = 256;
    hostLimits().max_descriptors_per_batch = 2;
    insertHostNodes(3);
    schedule();
    ASSERT_FALSE(env_.transfer_engine_->batchDescriptors(0).empty());
    const size_t full_index = env_.transfer_engine_->batchDescriptors(0).front().group_set_id == 0 ? 0 : 1;
    const size_t swa_index  = 1 - full_index;
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(full_index).size(), 2u);
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(swa_index).size(), 1u);

    insertHostNodes(1, /*group_set_id=*/0);
    complete(swa_index);
    const auto next_full = env_.transfer_engine_->batchDescriptors(2);
    ASSERT_EQ(next_full.size(), 1u);
    EXPECT_EQ(next_full.front().group_set_id, 0u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(3).empty());
    const auto& swa_round = env_.evictor_->watermarkStrategy(Tier::HOST)->watermark_rounds_[1];
    EXPECT_TRUE(swa_round.watermark.has_value());
    EXPECT_EQ(swa_round.required_count, 2u);
    EXPECT_EQ(swa_round.scheduled_count, 1u);
    EXPECT_EQ(swa_round.pending_count, 0u);

    complete(full_index);
    const auto next_swa = env_.transfer_engine_->batchDescriptors(3);
    ASSERT_EQ(next_swa.size(), 1u);
    EXPECT_EQ(next_swa.front().group_set_id, 1u);
    complete(2);
    complete(3);
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.host_pools_[1]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(4).empty());
}

TEST_F(HostDiskWatermarkTest, FinishedGroupRestartsWhileAnotherGroupRemainsPending) {
    hostLimits().max_pending_bytes         = 384;
    hostLimits().max_descriptors_per_batch = 2;
    insertHostNodes(3);
    schedule();
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(0).size(), 2u);
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(1).size(), 2u);
    const size_t full_index = env_.transfer_engine_->batchDescriptors(0).front().group_set_id == 0 ? 0 : 1;
    const size_t swa_index  = 1 - full_index;
    EXPECT_EQ(env_.transfer_engine_->batchDescriptors(swa_index).front().group_set_id, 1u);
    complete(full_index);
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 2u);

    insertHostNodes(2, /*group_set_id=*/0);
    schedule();
    const auto full = env_.transfer_engine_->batchDescriptors(2);
    ASSERT_EQ(full.size(), 2u);
    EXPECT_EQ(full.front().group_set_id, 0u);
    schedule();
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(3).empty());
    const auto& swa_round = env_.evictor_->watermarkStrategy(Tier::HOST)->watermark_rounds_[1];
    EXPECT_EQ(swa_round.required_count, 2u);
    EXPECT_EQ(swa_round.scheduled_count, 2u);
    EXPECT_EQ(swa_round.pending_count, 2u);
    EXPECT_EQ(env_.pendingReleaseCount(), 4u);

    complete(2);
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.host_pools_[1]->usedBlocksNum(), 3u);
    EXPECT_EQ(env_.pendingReleaseCount(), 2u);
    complete(swa_index);
    EXPECT_EQ(env_.host_pools_[1]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(3).empty());
}

TEST_F(HostDiskWatermarkTest, ReportsEvictionBlockQpsAndFailuresBeforeRoundFinishes) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    hostLimits().max_pending_bytes         = 128;
    hostLimits().max_descriptors_per_batch = 2;
    auto* metrics = env_.metricsReporter()->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    ASSERT_NE(metrics, nullptr);
    kmonitor::MetricsTags full_tags("tier", tierName(Tier::HOST));
    full_tags.AddTag("trigger_type", "watermark");
    full_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    kmonitor::MetricsTags swa_tags("tier", tierName(Tier::HOST));
    swa_tags.AddTag("trigger_type", "watermark");
    swa_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::SWA));
    auto scheduled_tags = full_tags;
    scheduled_tags.AddTag("block_type", "scheduled");

    insertHostNodes(4);
    schedule();
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(0).size(), 2u);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(full_tags, "total")), 0);

    complete(0);
    expectBatch(1, 1);
    const auto& full_round = env_.evictor_->watermarkStrategy(Tier::HOST)->watermark_rounds_[0];
    EXPECT_EQ(full_round.pending_count, 0u);
    EXPECT_TRUE(full_round.watermark.has_value());
    expectCountSamples(metrics->eviction_blocks_count_metric, scheduled_tags, 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(full_tags, "total")), 2);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(full_tags, "fail")), 0);

    complete(1);
    expectBatch(2, 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(swa_tags, "total")), 1);
    complete(2, false);
    expectBatch(3, 1);
    expectCountSamples(metrics->eviction_blocks_count_metric, scheduled_tags, 1);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(full_tags, "total")), 1);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(full_tags, "fail")), 1);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(swa_tags, "total")), 0);
    for (size_t i = 3; i < 6; ++i) {
        expectBatch(i, i == 4 ? 0 : 1);
        complete(i);
    }
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(swa_tags, "total")), 2);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(swa_tags, "fail")), 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(full_tags, "total")), 1);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(full_tags, "fail")), 0);
}

TEST_F(HostDiskWatermarkTest, IdleChecksDoNotBlockLaterEviction) {
    schedule();
    insertHostNodes(1);
    schedule();
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(0).empty());
    insertHostNodes(2);
    schedule();
    expectBatch(0, 0);
}

TEST_F(HostDiskWatermarkTest, FailureRollsBackAndAllowsRetryOnNextWatermarkCheck) {
    insertHostNodes(3);
    schedule();
    expectBatch(0, 0);
    complete(0, false);
    expectBatch(1, 1);
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 3u);
    EXPECT_EQ(env_.disk_pools_[0]->usedBlocksNum(), 0u);
    EXPECT_EQ(env_.evictor_->candidateCount(0, Tier::HOST), 3u);
    const auto& full_round = env_.evictor_->watermarkStrategy(Tier::HOST)->watermark_rounds_[0];
    EXPECT_FALSE(full_round.watermark.has_value());
    EXPECT_EQ(full_round.pending_count, 0u);
    EXPECT_EQ(full_round.required_count, 0u);
    EXPECT_EQ(full_round.scheduled_count, 0u);
    schedule();
    EXPECT_TRUE(full_round.watermark.has_value());
    EXPECT_EQ(full_round.required_count, 2u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(2).empty());
    complete(1);
    expectBatch(2, 0);
    complete(2);
    expectBatch(3, 1);
    complete(3);
    expectBatch(4, 0);
    complete(4);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(5).empty());
    EXPECT_EQ(env_.watermark_checks_.load(), 4u);
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.host_pools_[1]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
}

TEST_F(HostDiskWatermarkTest, NewGrowthContinuesUntilActualLowWatermark) {
    insertHostNodes(3);
    schedule();
    insertHostNodes(1);
    for (size_t i = 0; i < 6; ++i) {
        schedule();
        expectBatch(i, i % 2);
        complete(i);
    }
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(6).empty());
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.host_pools_[1]->usedBlocksNum(), 1u);
}

TEST_F(HostDiskWatermarkTest, RefillsByteBudgetWithMultipleBatchesAndNewGrowth) {
    hostLimits().max_pending_bytes = 128;
    insertHostNodes(3, /*group_set_id=*/0);
    schedule();
    schedule();
    insertHostNodes(3, /*group_set_id=*/1);
    schedule();
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(0).size(), 1u);
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(1).size(), 1u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(2).empty());
    EXPECT_EQ(env_.pendingReleaseCount(), 2u);
    insertHostNodes(1);
    complete(1);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(2).empty());
    EXPECT_EQ(env_.pendingReleaseCount(), 1u);
    complete(0);
    expectBatch(2, 1);
    complete(2);
    for (size_t i = 3; i < 6; ++i) {
        expectBatch(i, i == 3 ? 0 : 1);
        complete(i);
    }
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.host_pools_[1]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(6).empty());
}

TEST_F(HostDiskWatermarkTest, SharesByteBudgetAcrossFailedAndFollowingGroups) {
    hostLimits().max_pending_bytes = 192;
    insertHostNodes(3, /*group_set_id=*/0);
    schedule();
    schedule();
    insertHostNodes(3, /*group_set_id=*/1);
    schedule();
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(1).size(), 1u);
    complete(0, false);
    const auto& full_round = env_.evictor_->watermarkStrategy(Tier::HOST)->watermark_rounds_[0];
    EXPECT_FALSE(full_round.watermark.has_value());
    EXPECT_EQ(full_round.pending_count, 1u);
    EXPECT_EQ(full_round.required_count, 2u);
    EXPECT_EQ(full_round.scheduled_count, 2u);
    const auto swa = env_.transfer_engine_->batchDescriptors(2);
    ASSERT_EQ(swa.size(), 1u);
    EXPECT_EQ(swa.front().group_set_id, 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 2u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(3).empty());
    complete(2);
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(3).size(), 1u);
    EXPECT_EQ(env_.transfer_engine_->batchDescriptors(3).front().group_set_id, 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 2u);
    complete(3);
    complete(1);
    EXPECT_FALSE(full_round.watermark.has_value());
    EXPECT_EQ(full_round.required_count, 0u);
    EXPECT_EQ(full_round.scheduled_count, 0u);
    EXPECT_EQ(full_round.pending_count, 0u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(4).empty());
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 2u);
    EXPECT_EQ(env_.host_pools_[1]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
    schedule();
    expectBatch(4, 0);
    complete(4);
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 1u);
}

TEST_F(HostDiskWatermarkTest, WaitsWhenRemainingBudgetCannotFitNextGroupBlock) {
    hostLimits().max_pending_bytes = 128;
    insertHostNodes(3, /*group_set_id=*/0);
    schedule();
    schedule();
    insertHostNodes(3, /*group_set_id=*/1);
    schedule();
    complete(0, false);
    EXPECT_EQ(env_.pendingReleaseCount(), 1u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(2).empty());
    complete(1);
    expectBatch(2, 1);
    complete(2);
    expectBatch(3, 0);
    complete(3);
    expectBatch(4, 1);
    complete(4);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(5).empty());
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
}

TEST_F(HostDiskWatermarkTest, ZeroByteLimitKeepsDescriptorLimitWithWritesPending) {
    hostLimits().max_pending_bytes         = 0;
    hostLimits().max_descriptors_per_batch = 1;
    insertHostNodes(3, /*group_set_id=*/0);
    schedule();
    expectBatch(0, 0);
    schedule();
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(1).size(), 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 2u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(2).empty());
}

TEST_F(HostDiskWatermarkTest, OversizedBlocksRunExclusively) {
    hostLimits().max_pending_bytes = 32;
    insertHostNodes(3);
    schedule();
    for (size_t i = 0; i < 4; ++i) {
        expectBatch(i, i % 2);
        complete(i);
    }
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
}

TEST_F(HostDiskWatermarkTest, ByteLimitBoundsDescriptorsWithinEachBatch) {
    hostLimits().max_pending_bytes         = 128;
    hostLimits().max_descriptors_per_batch = 8;
    insertHostNodes(3);
    schedule();
    const auto full = env_.transfer_engine_->batchDescriptors(0);
    ASSERT_EQ(full.size(), 2u);
    EXPECT_EQ(full.front().group_set_id, 0u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(1).empty());
    complete(0);
    expectBatch(1, 1);
    complete(1);
    expectBatch(2, 1);
    complete(2);
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
}

class FullHostWatermarkOrderTest: public HostDiskWatermarkTest, public ::testing::WithParamInterface<bool> {};

TEST_P(FullHostWatermarkOrderTest, FullParentCompetesAfterBothHostChildrenAreSelected) {
    hostLimits().max_pending_bytes         = 0;
    hostLimits().max_descriptors_per_batch = 3;
    auto insert_leaf                       = [&](const CacheKeysType& keys) {
        std::vector<std::vector<GroupSetResource>> resources(keys.size(), std::vector<GroupSetResource>(2));
        resources.back()[0].host_block = allocateBlockForTest(*env_.groups_[0], Tier::HOST, BlockTreeRefType::CACHE);
        ASSERT_FALSE(isNullBlockIdx(resources.back()[0].host_block));
        auto inserted = env_.tree_->insertNode(keys, resources, false, false);
        releaseLowerTierSeedRefs(env_.groups_, resources);
        env_.evictor_->onInserted(inserted);
    };
    insert_leaf({1});
    insert_leaf({1, 2});
    insert_leaf({1, 3});
    insert_leaf({4});
    TreeNode* parent = env_.tree_->findNode({1}).front();
    if (GetParam()) {
        parent->group_set_resources[0].candidate_meta.last_access_seq = env_.evictor_->nextAccessSeq();
        env_.evictor_->onMatched(parent, 0);
    }
    schedule();
    const auto descriptors = env_.transfer_engine_->batchDescriptors(0);
    ASSERT_EQ(descriptors.size(), 3u);
    EXPECT_EQ(descriptors[0].node->cache_key, 2);
    EXPECT_EQ(descriptors[1].node->cache_key, 3);
    EXPECT_EQ(descriptors[2].node->cache_key, GetParam() ? 4 : 1);
    complete(0);
    EXPECT_EQ(env_.evictor_->candidateCount(0, Tier::DISK), GetParam() ? 3u : 2u);
    EXPECT_EQ(env_.evictor_->candidateCount(0, Tier::HOST), 1u);
    EXPECT_EQ(parent->group_set_resources[0].getTopTier(), GetParam() ? Tier::HOST : Tier::DISK);
}

INSTANTIATE_TEST_SUITE_P(ParentRecentlyAccessed, FullHostWatermarkOrderTest, ::testing::Bool());

TEST_F(HostDiskWatermarkTest, PendingLeafCompletionMakesParentEligible) {
    hostLimits().max_pending_bytes = 192;
    {
        std::lock_guard<std::mutex>                lock(env_.cache_mutex_);
        std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(2));
        for (auto& row : resources) {
            for (size_t gid = 0; gid < 2; ++gid) {
                row[gid].host_block = allocateBlockForTest(*env_.groups_[gid], Tier::HOST, BlockTreeRefType::CACHE);
                ASSERT_FALSE(isNullBlockIdx(row[gid].host_block));
            }
        }
        auto inserted = env_.tree_->insertNode({100, 101, 102}, resources, false, false);
        releaseLowerTierSeedRefs(env_.groups_, resources);
        env_.evictor_->onInserted(inserted);
    }
    schedule();
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(0).size(), 1u);
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(1).size(), 1u);
    const size_t full_index = env_.transfer_engine_->batchDescriptors(0).front().group_set_id == 0 ? 0 : 1;
    const size_t swa_index  = 1 - full_index;
    EXPECT_EQ(env_.transfer_engine_->batchDescriptors(swa_index).front().group_set_id, 1u);
    EXPECT_EQ(env_.pendingReleaseCount(), 2u);
    complete(swa_index);
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(2).size(), 1u);
    EXPECT_EQ(env_.transfer_engine_->batchDescriptors(2).front().group_set_id, 1u);
    complete(2);
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 3u);
    EXPECT_EQ(env_.host_pools_[1]->usedBlocksNum(), 1u);
    complete(full_index);
    expectBatch(3, 0);
    complete(3);
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.host_pools_[1]->usedBlocksNum(), 1u);
}

TEST_F(HostDiskWatermarkTest, DiskAllocationFailureSkipsGroup) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    insertHostNodes(3);
    const auto occupied = allocateBlocksForTest(*env_.groups_[0], 4, Tier::DISK, BlockTreeRefType::CACHE);
    ASSERT_TRUE(occupied.has_value());
    schedule();
    expectBatch(0, 1);
    EXPECT_EQ(env_.evictor_->candidateCount(0, Tier::HOST), 3u);
    complete(0);
    expectBatch(1, 1);
    complete(1);
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 3u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(2).empty());
    env_.groups_[0]->unreferenceBlocks(Tier::DISK, *occupied, BlockTreeRefType::CACHE);
    expectEvictionQps(0, 0, 0);
    auto*                 metrics = env_.metricsReporter()->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    kmonitor::MetricsTags tags("trigger_type", "force_drop");
    tags.AddTag("tier", tierName(Tier::DISK));
    tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    auto required_tags = tags;
    required_tags.AddTag("block_type", "required");
    auto scheduled_tags = tags;
    scheduled_tags.AddTag("block_type", "scheduled");
    EXPECT_GT(snapshotQps(metrics->eviction_blocks_count_metric, required_tags), 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_count_metric, scheduled_tags), 0);
    expectEvictionQps(1, 2, 0);
}

TEST_F(HostDiskWatermarkTest, AdmissionRejectionClearsPassAndReservations) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    insertHostNodes(3);
    env_.task_pool_->stopAdmission();
    schedule();
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(0).empty());
    for (size_t gid = 0; gid < 2; ++gid) {
        EXPECT_EQ(env_.host_pools_[gid]->usedBlocksNum(), 3u);
        EXPECT_EQ(env_.disk_pools_[gid]->usedBlocksNum(), 0u);
        EXPECT_EQ(env_.evictor_->candidateCount(gid, Tier::HOST), 3u);
        expectEvictionQps(gid, 1, 1);
    }
}

TEST_F(HostDiskWatermarkTest, DetachedCompletionStillAdvancesPass) {
    const auto path = env_.insertParentDeviceChildHost();
    ASSERT_EQ(path.size(), 2u);
    next_key_ = 300;
    insertHostNodes(2);
    schedule();
    expectBatch(0, 0);
    ASSERT_EQ(env_.transfer_engine_->batchDescriptors(0).front().node, path.back());
    {
        std::lock_guard<std::mutex> lock(env_.cache_mutex_);
        auto                        device_task = chooseDropTaskForTest(*env_.evictor_, 0, Tier::DEVICE);
        ASSERT_TRUE(device_task.has_value());
        env_.evictor_->runDropTask(std::move(*device_task));
        EXPECT_TRUE(path.back()->group_set_resources[0].transfer_detached);
    }
    complete(0);
    EXPECT_EQ(env_.watermark_checks_.load(), 0u);
    expectBatch(1, 1);
    complete(1);
    expectBatch(2, 0);
    complete(2);
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(3).empty());
    EXPECT_EQ(env_.host_pools_[0]->usedBlocksNum(), 1u);
    EXPECT_EQ(env_.host_pools_[1]->usedBlocksNum(), 1u);
}

TEST_F(HostDiskWatermarkTest, ExpiredBatchesDoNotLeavePassStuck) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    insertHostNodes(3);
    env_.config_.host_to_disk_timeout_ms = 0;
    schedule();
    EXPECT_EQ(env_.watermark_checks_.load(), 0u);
    EXPECT_EQ(env_.pendingReleaseCount(), 0u);
    EXPECT_TRUE(env_.transfer_engine_->batchDescriptors(0).empty());
    for (size_t gid = 0; gid < 2; ++gid) {
        EXPECT_EQ(env_.host_pools_[gid]->usedBlocksNum(), 3u);
        EXPECT_EQ(env_.disk_pools_[gid]->usedBlocksNum(), 0u);
        EXPECT_EQ(env_.evictor_->candidateCount(gid, Tier::HOST), 3u);
        expectEvictionQps(gid, 1, 1);
    }
    env_.config_.host_to_disk_timeout_ms = BlockTreeTaskPool::kDefaultQueueWaitTimeout.count();
    schedule();
    expectBatch(0, 0);
}

TEST(BlockTreeEvictorAsyncTest, SameNodeGroupSetsSettleInReverseCompletionOrder) {
    MultiGroupAsyncEvictionEnvironment environment;
    ASSERT_TRUE(environment.init());
    TreeNode* node = environment.insertDeviceNode();
    ASSERT_NE(node, nullptr);

    ASSERT_TRUE(environment.evictor_->batchEvictLocked(0, Tier::DEVICE, /*max_victim_count=*/1));
    ASSERT_TRUE(environment.evictor_->batchEvictLocked(1, Tier::DEVICE, /*max_victim_count=*/1));
    ASSERT_TRUE(environment.transfer_engine_->waitForBatchCount(2, std::chrono::seconds(2)));
    ASSERT_EQ(node->group_set_resources[0].transfer_state, GroupSetTransferState::EVICTING);
    ASSERT_EQ(node->group_set_resources[1].transfer_state, GroupSetTransferState::EVICTING);

    ASSERT_TRUE(environment.transfer_engine_->completeGroupSet(1, true));
    environment.task_pool_->waitForIdle();
    EXPECT_EQ(node->group_set_resources[0].transfer_state, GroupSetTransferState::EVICTING);
    EXPECT_TRUE(node->group_set_resources[0].hasTier(Tier::DEVICE));
    EXPECT_EQ(node->group_set_resources[1].transfer_state, GroupSetTransferState::IDLE);
    EXPECT_TRUE(node->group_set_resources[1].hasTier(Tier::HOST));
    EXPECT_EQ(environment.pendingReleaseCount(), 1u);

    ASSERT_TRUE(environment.transfer_engine_->completeGroupSet(0, true));
    environment.task_pool_->waitForIdle();
    EXPECT_TRUE(node->group_set_resources[0].hasTier(Tier::HOST));
    EXPECT_TRUE(node->group_set_resources[1].hasTier(Tier::HOST));
    EXPECT_EQ(environment.evictor_->candidateStats().host_candidates, 2u);
    EXPECT_EQ(environment.pendingReleaseCount(), 0u);
    EXPECT_EQ(environment.watermark_checks_.load(), 2u);
}

TEST(BlockTreeEvictorAsyncTest, SameNodeGroupSetsSettleSuccessAndFailureIndependently) {
    MultiGroupAsyncEvictionEnvironment environment;
    ASSERT_TRUE(environment.init());
    TreeNode* node = environment.insertDeviceNode();
    ASSERT_NE(node, nullptr);

    ASSERT_TRUE(environment.evictor_->batchEvictLocked(0, Tier::DEVICE, /*max_victim_count=*/1));
    ASSERT_TRUE(environment.evictor_->batchEvictLocked(1, Tier::DEVICE, /*max_victim_count=*/1));
    ASSERT_TRUE(environment.transfer_engine_->waitForBatchCount(2, std::chrono::seconds(2)));
    const auto group_0_desc = environment.transfer_engine_->descriptorForGroupSet(0);
    const auto group_1_desc = environment.transfer_engine_->descriptorForGroupSet(1);
    ASSERT_TRUE(group_0_desc.has_value());
    ASSERT_TRUE(group_1_desc.has_value());

    ASSERT_TRUE(environment.transfer_engine_->completeGroupSet(1, false));
    environment.task_pool_->waitForIdle();
    ASSERT_TRUE(environment.transfer_engine_->completeGroupSet(0, true));
    environment.task_pool_->waitForIdle();

    EXPECT_TRUE(node->group_set_resources[0].hasTier(Tier::HOST));
    EXPECT_FALSE(node->group_set_resources[0].hasTier(Tier::DEVICE));
    EXPECT_TRUE(node->group_set_resources[1].hasTier(Tier::DEVICE));
    EXPECT_FALSE(node->group_set_resources[1].hasTier(Tier::HOST));
    EXPECT_FALSE(environment.device_pools_[0]->isAllocated(environment.device_sources_[0]));
    EXPECT_TRUE(environment.device_pools_[1]->isAllocated(environment.device_sources_[1]));
    EXPECT_TRUE(environment.host_pools_[0]->isAllocated(group_0_desc->target_blocks.front()));
    EXPECT_FALSE(environment.host_pools_[1]->isAllocated(group_1_desc->target_blocks.front()));
    EXPECT_EQ(environment.evictor_->candidateStats().device_candidates, 1u);
    EXPECT_EQ(environment.evictor_->candidateStats().host_candidates, 1u);
    EXPECT_EQ(environment.pendingReleaseCount(), 0u);
    EXPECT_EQ(environment.watermark_checks_.load(), 1u);
}

TEST(BlockTreeEvictorAsyncTest, ForceDropDetachesTwoGroupSetsBeforeLateCompletions) {
    MultiGroupAsyncEvictionEnvironment environment;
    ASSERT_TRUE(environment.init());
    const auto                   metrics_reporter = environment.metricsReporter();
    const std::vector<TreeNode*> path             = environment.insertParentDeviceChildHost();
    ASSERT_EQ(path.size(), 2u);
    TreeNode* const child = path[1];

    ASSERT_TRUE(environment.evictor_->batchEvictLocked(0, Tier::HOST, /*max_victim_count=*/1));
    ASSERT_TRUE(environment.evictor_->batchEvictLocked(1, Tier::HOST, /*max_victim_count=*/1));
    ASSERT_TRUE(environment.transfer_engine_->waitForBatchCount(2, std::chrono::seconds(2)));
    const auto group_0_desc = environment.transfer_engine_->descriptorForGroupSet(0);
    const auto group_1_desc = environment.transfer_engine_->descriptorForGroupSet(1);
    ASSERT_TRUE(group_0_desc.has_value());
    ASSERT_TRUE(group_1_desc.has_value());

    auto device_task = chooseDropTaskForTest(*environment.evictor_, 0, Tier::DEVICE);
    ASSERT_TRUE(device_task.has_value());
    environment.evictor_->runDropTask(std::move(*device_task));
    EXPECT_TRUE(environment.tree_->findNode({100, 200}).empty());
    EXPECT_EQ(environment.tree_->size(), 0u);
    ASSERT_EQ(environment.tree_->pending_node_pool_.size(), 1u);
    EXPECT_EQ(environment.tree_->pending_node_pool_.count(child), 1u);
    EXPECT_TRUE(child->group_set_resources[0].transfer_detached);
    EXPECT_TRUE(child->group_set_resources[1].transfer_detached);
    EXPECT_EQ(environment.watermark_checks_.load(), 0u);

    ASSERT_TRUE(environment.transfer_engine_->completeGroupSet(1, true));
    environment.task_pool_->waitForIdle();
    EXPECT_TRUE(child->group_set_resources[1].is_empty());
    EXPECT_FALSE(child->group_set_resources[1].transfer_detached);
    EXPECT_TRUE(child->group_set_resources[0].transfer_detached);
    EXPECT_FALSE(environment.host_pools_[1]->isAllocated(environment.host_sources_[1]));
    EXPECT_FALSE(environment.disk_pools_[1]->isAllocated(group_1_desc->target_blocks.front()));
    EXPECT_EQ(environment.tree_->pending_node_pool_.size(), 1u);

    ASSERT_TRUE(environment.transfer_engine_->completeGroupSet(0, false));
    environment.task_pool_->waitForIdle();
    EXPECT_TRUE(environment.tree_->findNode({100, 200}).empty());
    for (size_t group_set_id = 0; group_set_id < environment.groups_.size(); ++group_set_id) {
        EXPECT_FALSE(environment.host_pools_[group_set_id]->isAllocated(environment.host_sources_[group_set_id]));
    }
    EXPECT_FALSE(environment.disk_pools_[0]->isAllocated(group_0_desc->target_blocks.front()));
    EXPECT_TRUE(environment.tree_->pending_node_pool_.empty());
    EXPECT_EQ(environment.pendingReleaseCount(), 0u);
    EXPECT_EQ(environment.watermark_checks_.load(), 0u);
}

void verifyLoadCorruptionWhileAnotherGroupIsEvicting(size_t corrupt_group, bool copy_success) {
    const size_t                       busy_group = 1 - corrupt_group;
    MultiGroupAsyncEvictionEnvironment environment;
    ASSERT_TRUE(environment.init());
    const auto path = environment.insertParentDeviceChildHost();
    ASSERT_EQ(path.size(), 2u);
    ASSERT_TRUE(environment.evictor_->batchEvictLocked(busy_group, Tier::HOST, 1));
    ASSERT_TRUE(environment.transfer_engine_->waitForBatchCount(1, std::chrono::seconds(2)));
    const auto other = environment.transfer_engine_->descriptorForGroupSet(busy_group);
    ASSERT_TRUE(other.has_value());
    const bool    full_prune  = corrupt_group == 0;
    const int64_t key_version = environment.tree_->keyVersion();
    {
        std::lock_guard<std::mutex> lock(environment.cache_mutex_);
        // The failed load is IDLE while another GroupSet still owns an eviction copy.
        environment.evictor_->invalidateSources({{{100, 200}, corrupt_group, Tier::HOST}});
        EXPECT_FALSE(environment.host_pools_[corrupt_group]->isAllocated(environment.host_sources_[corrupt_group]));
        EXPECT_TRUE(environment.host_pools_[busy_group]->isAllocated(environment.host_sources_[busy_group]));
        if (full_prune) {
            EXPECT_EQ(environment.tree_->findNode({100, 200}), (std::vector<TreeNode*>{path[0]}));
            EXPECT_EQ(path[1]->parent, nullptr);
            ASSERT_EQ(environment.tree_->pending_node_pool_.size(), 1u);
            EXPECT_EQ(environment.tree_->pending_node_pool_.count(path[1]), 1u);
            EXPECT_EQ(environment.tree_->cacheKeys(), (CacheKeysType{100}));
        } else {
            EXPECT_EQ(environment.tree_->findNode({100, 200}), path);
            EXPECT_EQ(path[1]->parent, path[0]);
            EXPECT_TRUE(environment.tree_->pending_node_pool_.empty());
            EXPECT_EQ(environment.tree_->cacheKeys(), (CacheKeysType{100, 200}));
        }
        EXPECT_EQ(environment.tree_->keyVersion(), key_version + (full_prune ? 1 : 0));
        EXPECT_EQ(path[1]->group_set_resources[busy_group].transfer_detached, full_prune);
        EXPECT_EQ(environment.evictor_->candidateCount(0, Tier::DEVICE), 1u);
        EXPECT_EQ(environment.watermark_checks_.load(), 0u);
    }
    ASSERT_TRUE(environment.transfer_engine_->completeGroupSet(busy_group, copy_success));
    environment.task_pool_->waitForIdle();
    EXPECT_FALSE(environment.host_pools_[corrupt_group]->isAllocated(environment.host_sources_[corrupt_group]));
    if (full_prune) {
        EXPECT_EQ(environment.tree_->findNode({100, 200}), (std::vector<TreeNode*>{path[0]}));
        EXPECT_FALSE(environment.host_pools_[busy_group]->isAllocated(environment.host_sources_[busy_group]));
        EXPECT_FALSE(environment.disk_pools_[busy_group]->isAllocated(other->target_blocks.front()));
    } else {
        EXPECT_EQ(environment.tree_->findNode({100, 200}), path);
        EXPECT_EQ(environment.host_pools_[busy_group]->isAllocated(environment.host_sources_[busy_group]),
                  !copy_success);
        EXPECT_EQ(environment.disk_pools_[busy_group]->isAllocated(other->target_blocks.front()), copy_success);
        EXPECT_TRUE(path[1]->group_set_resources[busy_group].hasTier(copy_success ? Tier::DISK : Tier::HOST));
    }
    EXPECT_TRUE(environment.tree_->pending_node_pool_.empty());
    EXPECT_EQ(environment.tree_->keyVersion(), key_version + (full_prune ? 1 : 0));
    EXPECT_EQ(environment.pendingReleaseCount(), 0u);
}

TEST(BlockTreeEvictorAsyncTest, FullLoadCorruptionDiscardsLateEvictionSuccess) {
    verifyLoadCorruptionWhileAnotherGroupIsEvicting(0, true);
}

TEST(BlockTreeEvictorAsyncTest, FullLoadCorruptionDiscardsLateEvictionFailure) {
    verifyLoadCorruptionWhileAnotherGroupIsEvicting(0, false);
}

TEST(BlockTreeEvictorAsyncTest, LinearLoadCorruptionPreservesLateFullEvictionSuccess) {
    verifyLoadCorruptionWhileAnotherGroupIsEvicting(1, true);
}

TEST(BlockTreeEvictorAsyncTest, LinearLoadCorruptionPreservesLateFullEvictionFailure) {
    verifyLoadCorruptionWhileAnotherGroupIsEvicting(1, false);
}

void verifyMixedDetachedBatchSettlement(bool transfer_success) {
    const std::string suffix      = transfer_success ? "success" : "failure";
    auto              device_pool = makeTestDevicePool(3, "mixed_batch_settlement_" + suffix + "_device");
    auto              host_pool   = makePinnedHostPool(3);
    auto              disk_pool   = makeTestDiskPool(3, "mixed_batch_settlement_" + suffix + "_disk");
    ASSERT_NE(device_pool, nullptr);
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);

    auto group = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, host_pool, disk_pool);
    initializeFullGroup(group, device_pool);
    std::vector<GroupSetPtr> groups = {group};
    BlockTree                tree(groups);

    BlockTreeTaskPool task_pool(/*thread_count=*/1, /*queue_size=*/2, "mixed_batch_settlement_" + suffix);
    ASSERT_TRUE(task_pool.start());
    auto                    transfer_engine = std::make_shared<DeferredEvictionTransferEngine>(groups);
    BlockTransferDispatcher dispatcher(transfer_engine, std::make_shared<BlockTreeReclaimer>());
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    auto kmonitor_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter metrics_reporter{kmonitor_reporter};
    std::mutex                    cache_mutex;
    std::atomic<size_t>           watermark_checks{0};
    const auto                    config = makeEvictorConfig(8);
    BlockTreeEvictor              evictor(
        &tree, config, &dispatcher, &task_pool, metrics_reporter, cache_mutex, [&] { ++watermark_checks; });

    const MultiNodeBlocks parent_device_blocks = allocateDeviceBlocksForTest(*group, 1, BlockTreeRefType::CACHE);
    ASSERT_EQ(parent_device_blocks.size(), 1u);
    ASSERT_EQ(parent_device_blocks.front().size(), 1u);
    const BlockIdxType child_host_source = allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(child_host_source));
    std::vector<std::vector<GroupSetResource>> path_resources(2, std::vector<GroupSetResource>(1));
    path_resources[0][0].device_blocks = parent_device_blocks.front();
    path_resources[1][0].host_block    = child_host_source;
    auto path_insert = tree.insertNode({100, 200}, path_resources, /*collect_path=*/false, /*is_resident=*/false);
    unreferenceDeviceBlocksForTest(*group, parent_device_blocks, BlockTreeRefType::CACHE);
    releaseLowerTierSeedRefs(groups, path_resources);
    evictor.onInserted(path_insert);
    const std::vector<TreeNode*> path = tree.findNode({100, 200});
    ASSERT_EQ(path.size(), 2u);
    TreeNode* const child = path.back();

    const BlockIdxType sibling_host_source = allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(sibling_host_source));
    std::vector<std::vector<GroupSetResource>> sibling_resources(1, std::vector<GroupSetResource>(1));
    sibling_resources[0][0].host_block = sibling_host_source;
    auto sibling_insert = tree.insertNode({300}, sibling_resources, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(groups, sibling_resources);
    evictor.onInserted(sibling_insert);
    TreeNode* const sibling = insertedNode(sibling_insert);
    ASSERT_NE(sibling, nullptr);

    ASSERT_TRUE(evictor.batchEvictLocked(
        /*group_set_id=*/0, Tier::HOST, /*max_victim_count=*/2));
    ASSERT_TRUE(transfer_engine->waitForBatchCount(1, std::chrono::seconds(2)));
    const std::vector<TransferDescriptor> descriptors = transfer_engine->batchDescriptors(0);
    ASSERT_EQ(descriptors.size(), 2u);
    const auto detached_it =
        std::find_if(descriptors.begin(), descriptors.end(), [child](const auto& desc) { return desc.node == child; });
    const auto normal_it = std::find_if(
        descriptors.begin(), descriptors.end(), [sibling](const auto& desc) { return desc.node == sibling; });
    ASSERT_NE(detached_it, descriptors.end());
    ASSERT_NE(normal_it, descriptors.end());
    const BlockIdxType detached_target = detached_it->target_blocks.front();
    const BlockIdxType normal_target   = normal_it->target_blocks.front();
    const auto         child_timing =
        evictor.group_contexts_[0].pending_timings.at({child, child->group_set_resources[0].generation});
    {
        std::lock_guard<std::mutex> lock(*evictor.mutex_);
        ASSERT_EQ(evictor.pending_release_counts_.at(host_pool.get()), 2u);
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    auto device_task = chooseDropTaskForTest(evictor, /*group_set_id=*/0, Tier::DEVICE);
    ASSERT_TRUE(device_task.has_value());
    evictor.runDropTask(std::move(*device_task));
    ASSERT_TRUE(child->group_set_resources[0].transfer_detached);
    auto* metrics = kmonitor_reporter->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    ASSERT_NE(metrics, nullptr);
    kmonitor::MetricsTags detached_tags("tier", tierName(Tier::HOST));
    detached_tags.AddTag("trigger_type", "force_drop");
    detached_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    const auto expect_detached_timing = [&]() {
        for (const auto& [metric, start_time_us] :
             {std::make_pair(metrics->evicted_block_lifetime_ms_metric, child_timing.tier_enter_time_us),
              std::make_pair(metrics->evicted_block_idletime_ms_metric, child_timing.last_access_time_us)}) {
            const auto serving_tags = kmonTagsWithServiceStatus(&detached_tags);
            auto*      series       = metric->DeclareMetric(&serving_tags);
            auto*      gauge        = dynamic_cast<kmonitor::GaugeMetric*>(series);
            EXPECT_NE(gauge, nullptr);
            if (gauge != nullptr) {
                EXPECT_EQ(gauge->calculator_.Count(), 1);
                EXPECT_DOUBLE_EQ(gauge->calculator_.Sum(), (child_timing.selected_time_us - start_time_us) / 1000);
            }
            EXPECT_TRUE(metric->UndeclareMetric(series));
        }
    };
    expect_detached_timing();
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(detached_tags, "total")), 1);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(detached_tags, "fail")), 0);
    kmonitor::MetricsTags parent_drop_tags("tier", tierName(Tier::DEVICE));
    parent_drop_tags.AddTag("trigger_type", "force_drop");
    parent_drop_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(parent_drop_tags, "total")), 1);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(parent_drop_tags, "fail")), 0);
    EXPECT_EQ(watermark_checks.load(), 0u);

    ASSERT_TRUE(transfer_engine->completeBatch(0, transfer_success));
    task_pool.waitForIdle();

    expect_detached_timing();
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(detached_tags, "total")), 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(detached_tags, "fail")), 0);
    auto watermark_tags = kmonitor::MetricsTags("tier", tierName(Tier::HOST));
    watermark_tags.AddTag("trigger_type", "watermark");
    watermark_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(watermark_tags, "total")), 1);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(watermark_tags, "fail")),
                     transfer_success ? 0 : 1);
    EXPECT_TRUE(evictor.group_contexts_[0].pending_timings.empty());
    EXPECT_EQ(metrics->evicted_block_lifetime_ms_metric->metric_data_->Size(), transfer_success ? 3u : 2u);
    EXPECT_EQ(metrics->evicted_block_idletime_ms_metric->metric_data_->Size(), transfer_success ? 3u : 2u);

    EXPECT_TRUE(tree.findNode({100, 200}).empty());
    EXPECT_FALSE(host_pool->isAllocated(child_host_source));
    EXPECT_FALSE(disk_pool->isAllocated(detached_target));
    {
        std::lock_guard<std::mutex> lock(*evictor.mutex_);
        EXPECT_EQ(evictor.pending_release_counts_.at(host_pool.get()), 0u);
    }
    EXPECT_EQ(watermark_checks.load(), transfer_success ? 1u : 0u);

    const std::vector<TreeNode*> sibling_path = tree.findNode({300});
    ASSERT_EQ(sibling_path.size(), 1u);
    if (transfer_success) {
        EXPECT_FALSE(host_pool->isAllocated(sibling_host_source));
        EXPECT_TRUE(disk_pool->isAllocated(normal_target));
        EXPECT_TRUE(sibling->group_set_resources[0].hasTier(Tier::DISK));
        EXPECT_FALSE(sibling->group_set_resources[0].hasTier(Tier::HOST));
        auto disk_task = chooseDropTaskForTest(evictor, /*group_set_id=*/0, Tier::DISK);
        ASSERT_TRUE(disk_task.has_value());
        evictor.runDropTask(std::move(*disk_task));
    } else {
        EXPECT_TRUE(host_pool->isAllocated(sibling_host_source));
        EXPECT_FALSE(disk_pool->isAllocated(normal_target));
        EXPECT_TRUE(sibling->group_set_resources[0].hasTier(Tier::HOST));
        EXPECT_FALSE(sibling->group_set_resources[0].hasTier(Tier::DISK));
        auto host_task = chooseDropTaskForTest(evictor, /*group_set_id=*/0, Tier::HOST);
        ASSERT_TRUE(host_task.has_value());
        evictor.runDropTask(std::move(*host_task));
    }
    task_pool.shutdown();
}

TEST(BlockTreeEvictorAsyncTest, MixedDetachedBatchSuccessSettlesOnceAndPublishesOnlyNormalTarget) {
    verifyMixedDetachedBatchSettlement(true);
}

TEST(BlockTreeEvictorAsyncTest, MixedDetachedBatchFailureSettlesOnceAndRollsBackNormalDescriptor) {
    verifyMixedDetachedBatchSettlement(false);
}

std::vector<size_t> cascadeGroupSetIds(const EvictionDropTask& task) {
    std::vector<size_t> result;
    result.reserve(task.cascade_descs.size());
    for (const TransferDescriptor& cascade_desc : task.cascade_descs) {
        result.push_back(cascade_desc.group_set_id);
    }
    return result;
}

std::optional<EvictionTransferTask>
prepareTransferForTest(BlockTreeEvictor& evictor, size_t group_set_id, Tier source_tier, size_t max_victims = 1) {
    const auto* strategy = evictor.watermarkStrategy(source_tier);
    if (!strategy || strategy->targetTier() == Tier::NONE) {
        return std::nullopt;
    }
    auto batch =
        chooseAndReserveVictimsForTest(evictor, group_set_id, source_tier, strategy->targetTier(), max_victims);
    if (batch.descriptors.empty()) {
        return std::nullopt;
    }
    auto target_blocks = allocateBlocksForTest(*evictor.tree_->groupSets()[group_set_id],
                                               batch.descriptors.size(),
                                               batch.descriptors.front().target_tier,
                                               BlockTreeRefType::EVICT);
    if (!target_blocks.has_value()) {
        evictor.rollbackTransferLocked(batch.descriptors);
        return std::nullopt;
    }
    for (size_t i = 0; i < batch.descriptors.size(); ++i) {
        batch.descriptors[i].target_blocks = {(*target_blocks)[i]};
    }
    return EvictionTransferTask(TransferTask(std::move(batch.descriptors), std::chrono::seconds(30)),
                                std::move(batch.timings));
}

size_t reclaimForTest(BlockTreeEvictor& evictor, size_t group_set_id, size_t member_group_id, size_t count) {
    const auto& pool = evictor.tree_->groupSets()[group_set_id]->devicePools()[member_group_id];
    return evictor.batchDropLocked(group_set_id, Tier::DEVICE, count, pool->freeBlocksNum(), member_group_id).freed;
}

class ScopedDeviceDropObserver final {
public:
    ScopedDeviceDropObserver(BlockTree& tree, const GroupSet& group, std::function<void(CacheKeyType)> on_delete):
        tree_(tree) {
        tree_.setEventPublisher(std::make_shared<block_tree_cache_test::BlockDeleteTestPublisher>(std::move(on_delete)),
                                {group.groupTags().front()});
    }

    ~ScopedDeviceDropObserver() {
        reset();
    }

    void reset() {
        if (attached_) {
            tree_.setEventPublisher(nullptr, {});
            attached_ = false;
        }
    }

private:
    BlockTree& tree_;
    bool       attached_{true};
};

// These tests inspect ordering or eligibility without submitting a transfer.
std::optional<TransferDescriptor> inspectEvictionCandidate(BlockTreeEvictor& evictor, size_t group_set_id, Tier tier) {
    const auto* strategy = evictor.watermarkStrategy(tier);
    if (!strategy || strategy->targetTier() == Tier::NONE) {
        return std::nullopt;
    }
    auto batch = chooseAndReserveVictimsForTest(evictor, group_set_id, tier, strategy->targetTier(), 1);
    if (batch.descriptors.empty()) {
        return std::nullopt;
    }
    evictor.rollbackTransferLocked(batch.descriptors);
    return std::move(batch.descriptors.front());
}

class CascadeTestEnvironment {
public:
    bool init() {
        std::vector<DeviceBlockPoolPtr> device_pools = {
            makeTestDevicePool(2, "cascade_environment_full"),
            makeTestDevicePool(2, "cascade_environment_swa"),
            makeTestDevicePool(2, "cascade_environment_linear"),
        };
        for (size_t group_set_id = 0; group_set_id < device_pools.size(); ++group_set_id) {
            auto host = makePinnedHostPool(2);
            auto disk = makeTestDiskPool(2, "block_tree_evictor_cascade_" + std::to_string(group_set_id));
            if (host == nullptr || disk == nullptr) {
                return false;
            }
            host_pools_.push_back(std::move(host));
            disk_pools_.push_back(std::move(disk));
        }

        auto full = std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{device_pools[0]}, host_pools_[0], disk_pools_[0]);
        auto swa = std::make_shared<SWAGroupSet>(
            2, 1, std::vector<DeviceBlockPoolPtr>{device_pools[1]}, host_pools_[1], disk_pools_[1]);
        auto linear = std::make_shared<LinearGroupSet>(
            std::vector<DeviceBlockPoolPtr>{device_pools[2]}, host_pools_[2], disk_pools_[2]);
        groups_                           = {full, swa, linear};
        auto full_policy                  = defaultCacheGroupPolicy(CacheGroupType::FULL);
        auto swa_policy                   = defaultCacheGroupPolicy(CacheGroupType::SWA);
        auto linear_policy                = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
        full_policy.enable_prefix_reuse   = true;
        swa_policy.enable_prefix_reuse    = true;
        linear_policy.enable_prefix_reuse = true;
        swa_policy.sliding_window_size    = 2;
        initializeGroups(groups_,
                         device_pools,
                         {block_transfer_engine_test::makeTestGroupBase(full_policy, {0}, 16),
                          block_transfer_engine_test::makeTestGroupBase(swa_policy, {0}, 16),
                          block_transfer_engine_test::makeTestGroupBase(linear_policy, {0}, 16)});

        tree_ = std::make_unique<BlockTree>(groups_);

        evictor_ = evictor_runtime_.make(tree_.get());

        std::vector<GroupSetResource> resources(groups_.size());
        host_blocks_.resize(groups_.size(), NULL_BLOCK_IDX);
        for (size_t group_set_id = 0; group_set_id < groups_.size(); ++group_set_id) {
            host_blocks_[group_set_id] =
                allocateBlockForTest(*groups_[group_set_id], Tier::HOST, BlockTreeRefType::CACHE);
            if (isNullBlockIdx(host_blocks_[group_set_id])) {
                return false;
            }
            resources[group_set_id].host_block = host_blocks_[group_set_id];
        }

        auto result = tree_->insertNode({100}, {resources}, /*collect_path=*/false, /*is_resident=*/false);
        releaseLowerTierSeedRefs(groups_, {resources});
        evictor_->onInserted(result);
        node_ = insertedNode(result);
        return node_ != nullptr;
    }

    std::optional<EvictionTransferTask> prepareTask(size_t primary_group_set_id) {
        return prepareTransferForTest(*evictor_, primary_group_set_id, Tier::HOST);
    }

    void setTransferResults(std::initializer_list<bool> results) {
        auto transfer_engine = evictor_runtime_.transferEngine();
        transfer_engine->clear();
        for (bool success : results) {
            transfer_engine->enqueue(success);
        }
    }

    bool runTransfer(const EvictionTransferTask& task) {
        std::optional<bool> result;
        evictor_->task_runner_->run(std::make_shared<EvictionTransferTask>(task),
                                    [&](bool success) { result = success; });
        if (!result.has_value()) {
            ADD_FAILURE() << "scripted eviction transfer did not complete inline";
            return false;
        }
        return *result;
    }

    std::vector<size_t> transferGroupSetIds() const {
        std::vector<size_t> group_set_ids;
        for (const auto& descriptor : evictor_runtime_.transferEngine()->descriptors()) {
            group_set_ids.push_back(descriptor.group_set_id);
        }
        return group_set_ids;
    }

    void releaseResidentBlocks() {
        for (size_t group_set_id = 0; group_set_id < groups_.size(); ++group_set_id) {
            auto& resource = node_->group_set_resources[group_set_id];
            if (resource.hasTier(Tier::HOST)) {
                const BlockIdxType block = resource.host_block;
                resource.host_block      = NULL_BLOCK_IDX;
                groups_[group_set_id]->unreferenceBlocks(Tier::HOST, {block}, BlockTreeRefType::CACHE);
            }
            if (resource.hasTier(Tier::DISK)) {
                const BlockIdxType block = resource.disk_block;
                resource.disk_block      = NULL_BLOCK_IDX;
                groups_[group_set_id]->unreferenceBlocks(Tier::DISK, {block}, BlockTreeRefType::CACHE);
            }
        }
    }

    void expectAllPoolsFree() const {
        for (size_t group_set_id = 0; group_set_id < groups_.size(); ++group_set_id) {
            EXPECT_EQ(host_pools_[group_set_id]->freeBlocksNum(), 2u);
            EXPECT_EQ(disk_pools_[group_set_id]->freeBlocksNum(), 2u);
        }
    }

    std::vector<GroupSetPtr>                    groups_;
    std::vector<std::shared_ptr<HostBlockPool>> host_pools_;
    std::vector<std::shared_ptr<DiskBlockPool>> disk_pools_;
    std::vector<BlockIdxType>                   host_blocks_;
    std::unique_ptr<BlockTree>                  tree_;
    TestEvictorRuntime                          evictor_runtime_;
    std::unique_ptr<BlockTreeEvictor>           evictor_;
    TreeNode*                                   node_{nullptr};
};

class BlockTreeEvictorTest: public ::testing::Test {
protected:
    void SetUp() override {
        const auto* test_info = ::testing::UnitTest::GetInstance()->current_test_info();
        ASSERT_NE(test_info, nullptr);
        device_pool_ = makeTestDevicePool(128, "block_tree_evictor_fixture_" + std::string(test_info->name()));
        ASSERT_NE(device_pool_, nullptr);
        resetGroup();
    }

    void resetGroup(std::shared_ptr<HostBlockPool> host_pool = nullptr, DiskBlockPoolPtr disk_pool = nullptr) {
        group_ = std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{device_pool_}, std::move(host_pool), std::move(disk_pool));
        initializeFullGroup(group_, device_pool_);
        groups_  = {group_};
        tree_    = std::make_unique<BlockTree>(groups_);
        evictor_ = evictor_runtime_.make(tree_.get());
    }

    BlockTreeInsertResult insert(const CacheKeysType&                              keys,
                                 const std::vector<std::vector<GroupSetResource>>& resources) {
        auto result = tree_->insertNode(keys, resources, /*collect_path=*/false, /*is_resident=*/false);
        releaseLowerTierSeedRefs(groups_, resources);
        evictor_->onInserted(result);
        return result;
    }

    bool reserveAndBeginLoad(TreeNode* node, size_t group_set_id, Tier source) {
        GroupSetResource& resource = node->group_set_resources[group_set_id];
        if (resource.transfer_state != GroupSetTransferState::IDLE || resource.getTopTier() != source) {
            return false;
        }
        resource.transfer_state = GroupSetTransferState::LOAD_PENDING;
        evictor_->suspendCandidate(node, group_set_id, source);
        resource.transfer_state = GroupSetTransferState::LOADING;
        return true;
    }

    void settleLoad(TreeNode* node, size_t group_set_id, bool copy_ok) {
        node->group_set_resources[group_set_id].transfer_state = GroupSetTransferState::IDLE;
        if (copy_ok) {
            evictor_->onLoaded(node, group_set_id);
        } else {
            evictor_->admitCandidate(node, group_set_id, node->group_set_resources[group_set_id].getTopTier());
        }
    }

    std::shared_ptr<FullGroupSet>     group_;
    DeviceBlockPoolPtr                device_pool_;
    std::vector<GroupSetPtr>          groups_;
    std::unique_ptr<BlockTree>        tree_;
    TestEvictorRuntime                evictor_runtime_;
    std::unique_ptr<BlockTreeEvictor> evictor_;
};

void verifySinglePassEvictionBatch(Tier source_tier, EvictionPolicy policy, size_t rejected_count, size_t limit) {
    auto device_pool = makeTestDevicePool(5, "single_pass_eviction_batch_device");
    auto host_pool   = makePinnedHostPool(5);
    auto disk_pool   = makeTestDiskPool(5, "single_pass_eviction_batch_disk");
    ASSERT_NE(device_pool, nullptr);
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    auto group = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, host_pool, disk_pool);
    initializeFullGroup(group, device_pool);
    const std::vector<GroupSetPtr> groups = {group};
    BlockTree                      tree(groups);
    BlockTreeTaskPool              task_pool(/*thread_count=*/1, /*queue_size=*/4, "single_pass_eviction_batch");
    ASSERT_TRUE(task_pool.start());
    TestEvictorRuntime runtime;
    auto               config     = makeEvictorConfig(8);
    config.device_eviction_policy = policy;
    config.host_eviction_policy   = policy;
    auto evictor                  = runtime.make(&tree, config, &task_pool);

    const std::array<CacheKeyType, 5> keys        = {600, 100, 500, 300, 200};
    const std::array<uint64_t, 5>     last_access = {3, 1, 2, 2, 4};
    const std::array<uint64_t, 5>     admission   = {3, 4, 1, 1, 2};
    const std::array<uint64_t, 5>     hit_count   = {3, 2, 1, 1, 0};
    std::array<size_t, 5>             order{};
    switch (policy) {
        case EvictionPolicy::LRU:
            order = {1, 3, 2, 0, 4};
            break;
        case EvictionPolicy::LFU:
            order = {4, 3, 2, 1, 0};
            break;
        case EvictionPolicy::FIFO:
            order = {3, 2, 4, 0, 1};
            break;
    }
    std::vector<TreeNode*>    nodes;
    std::vector<BlockIdxType> blocks;
    for (size_t i = 0; i < keys.size(); ++i) {
        MultiNodeBlocks device_blocks;
        BlockIdxType    source;
        if (source_tier == Tier::DEVICE) {
            device_blocks = allocateDeviceBlocksForTest(*group, 1, BlockTreeRefType::CACHE);
            ASSERT_EQ(device_blocks.size(), 1u);
            source = device_blocks.front().front();
        } else {
            source = allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::CACHE);
            ASSERT_FALSE(isNullBlockIdx(source));
        }
        const std::vector<std::vector<GroupSetResource>> resources = {{makeResource(source_tier, source)}};
        auto                                             result = tree.insertNode({keys[i]}, resources, false, false);
        ASSERT_EQ(result.inserted_nodes.size(), 1u);
        releaseLowerTierSeedRefs(groups, resources);
        if (source_tier == Tier::DEVICE) {
            unreferenceDeviceBlocksForTest(*group, device_blocks, BlockTreeRefType::CACHE);
        }
        evictor->onInserted(result);
        TreeNode* node       = insertedNode(result);
        auto&     meta       = node->group_set_resources[0].candidate_meta;
        meta.last_access_seq = last_access[i];
        meta.admission_seq   = admission[i];
        meta.hit_count       = hit_count[i];
        evictor->onMatched(node, 0);
        nodes.push_back(node);
        blocks.push_back(source);
    }
    for (size_t i = 0; i < rejected_count; ++i) {
        if (source_tier == Tier::DEVICE) {
            device_pool->incRef(blocks[order[i]]);
        } else {
            host_pool->freezeBlock(blocks[order[i]]);
        }
    }

    // A failed copy rolls the chosen batch back, so membership and reference
    // ownership can be compared as well as the actual submitted descriptor order.
    runtime.transferEngine()->enqueue(false);
    const size_t selected_count = std::min(limit, nodes.size() - rejected_count);
    {
        std::lock_guard<std::mutex> lock(*evictor->mutex_);
        EXPECT_EQ(evictor->batchEvictLocked(0, source_tier, limit), selected_count);
    }
    task_pool.waitForIdle();
    const auto descriptors = runtime.transferEngine()->descriptors();
    EXPECT_EQ(runtime.transferCount(), selected_count == 0 ? 0u : 1u);
    EXPECT_EQ(descriptors.size(), selected_count);
    for (size_t i = 0; i < std::min(descriptors.size(), selected_count); ++i) {
        EXPECT_EQ(descriptors[i].node, nodes[order[rejected_count + i]]);
        EXPECT_EQ(descriptors[i].source_tier, source_tier);
        EXPECT_EQ(descriptors[i].target_tier, source_tier == Tier::DEVICE ? Tier::HOST : Tier::DISK);
    }
    const auto  metrics  = evictor->getAndResetEvictionVictimMetrics();
    const auto& counters = metrics.at(EvictionVictimTrigger::WATERMARK, source_tier, CacheGroupType::FULL, false);
    if (limit == 0) {
        EXPECT_FALSE(counters.observed);
        EXPECT_EQ(counters.calls, 0u);
        EXPECT_EQ(counters.scanned_candidates, 0u);
        EXPECT_EQ(counters.candidates_sum, 0u);
    } else {
        // Preserve the old logical-call denominator: every selection starts
        // with the whole heap size, including the already-scanned prefix.
        // A terminal unsuccessful call is counted unless the limit was reached.
        uint64_t candidates_sum = 0;
        for (size_t i = 0; i < selected_count; ++i) {
            candidates_sum += nodes.size() - i;
        }
        if (selected_count < limit) {
            candidates_sum += nodes.size() - selected_count;
        }
        EXPECT_EQ(counters.candidates_sum, candidates_sum);
        expectEvictionVictimCounters(counters,
                                     selected_count + (selected_count < limit),
                                     selected_count,
                                     rejected_count + selected_count,
                                     {{source_tier == Tier::DEVICE ? EvictionCandidateSkipReason::REQUEST_REF :
                                                                     EvictionCandidateSkipReason::FROZEN,
                                       rejected_count}});
    }
    EXPECT_EQ(evictor->candidateCount(0, source_tier), nodes.size());
    for (TreeNode* node : nodes) {
        EXPECT_EQ(node->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
        EXPECT_EQ(node->group_set_resources[0].getTopTier(), source_tier);
    }
    EXPECT_EQ(source_tier == Tier::DEVICE ? host_pool->usedBlocksNum() : disk_pool->usedBlocksNum(), 0u);
    if (source_tier == Tier::DEVICE) {
        for (size_t i = 0; i < rejected_count; ++i) {
            device_pool->decRef(blocks[order[i]]);
        }
    }
    task_pool.shutdown();
}

TEST(BlockTreeEvictorSinglePassTest, EvictionBatchesPreserveOrderAndVisitEachCandidateAtMostOnce) {
    for (const auto tier : {Tier::DEVICE, Tier::HOST}) {
        SCOPED_TRACE(tierName(tier));
        for (const auto policy : {EvictionPolicy::LRU, EvictionPolicy::LFU, EvictionPolicy::FIFO}) {
            SCOPED_TRACE(static_cast<int>(policy));
            // Full batches, rejected prefixes, exhaustion with/without remaining
            // rejected candidates, and zero limit retain the logical metric boundaries.
            for (const auto& [rejected, limit] :
                 {std::pair<size_t, size_t>{0, 3}, {2, 3}, {5, 3}, {3, 5}, {0, 8}, {2, 0}}) {
                SCOPED_TRACE(::testing::Message() << "rejected=" << rejected << " limit=" << limit);
                verifySinglePassEvictionBatch(tier, policy, rejected, limit);
            }
        }
    }
}

TEST_F(BlockTreeEvictorTest, EvictionBatchKeepsRejectedCandidatesAndErasesStaleCandidate) {
    auto host_pool = makePinnedHostPool(7);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    BlockTreeTaskPool task_pool(/*thread_count=*/1, /*queue_size=*/4, "single_pass_mixed_rejections");
    ASSERT_TRUE(task_pool.start());
    evictor_                     = evictor_runtime_.make(tree_.get(), &task_pool);
    const MultiNodeBlocks blocks = allocateDeviceBlocksForTest(*group_, 6, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 6u);
    std::vector<TreeNode*> nodes;
    TreeNode*              loading_child = nullptr;
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto key = static_cast<CacheKeyType>((i + 1) * 100);
        if (i == 2) {
            const auto child_host = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
            ASSERT_FALSE(isNullBlockIdx(child_host));
            auto result = insert({key, key + 1},
                                 {{makeResource(Tier::DEVICE, blocks[i][0])}, {makeResource(Tier::HOST, child_host)}});
            ASSERT_EQ(result.inserted_nodes.size(), 2u);
            nodes.push_back(result.inserted_nodes.front());
            loading_child = result.inserted_nodes.back();
        } else {
            auto result = insert({key}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
            ASSERT_EQ(result.inserted_nodes.size(), 1u);
            nodes.push_back(insertedNode(result));
        }
    }
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    device_pool_->incRef(blocks[0][0]);
    device_pool_->freezeBlock(blocks[1][0]);
    loading_child->group_set_resources[0].transfer_state = GroupSetTransferState::LOAD_PENDING;
    // Leave this stale entry in the heap, as if its reservation update was missed.
    nodes[3]->group_set_resources[0].transfer_state = GroupSetTransferState::EVICTING;

    evictor_runtime_.transferEngine()->enqueue(false);
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        EXPECT_EQ(evictor_->batchEvictLocked(0, Tier::DEVICE, 3), 2u);
    }
    task_pool.waitForIdle();
    const auto descriptors = evictor_runtime_.transferEngine()->descriptors();
    ASSERT_EQ(descriptors.size(), 2u);
    EXPECT_EQ(descriptors[0].node, nodes[4]);
    EXPECT_EQ(descriptors[1].node, nodes[5]);
    const auto metrics = evictor_->getAndResetEvictionVictimMetrics();
    // The stale entry is erased inside the first logical selection. Its removal
    // must not create another call or sample the heap size again: 6 + 4 + 3.
    EXPECT_EQ(metrics.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false).candidates_sum,
              13u);
    expectEvictionVictimCounters(
        metrics.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false),
        3,
        2,
        6,
        {{EvictionCandidateSkipReason::REQUEST_REF, 1},
         {EvictionCandidateSkipReason::FROZEN, 1},
         {EvictionCandidateSkipReason::CHILD_LOADING, 1},
         {EvictionCandidateSkipReason::INVALID_CANDIDATE, 1}});
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 5u);
    for (size_t i = 0; i < nodes.size(); ++i) {
        EXPECT_EQ(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.contains(nodes[i]), i != 3);
        EXPECT_EQ(nodes[i]->group_set_resources[0].getTopTier(), Tier::DEVICE);
        if (i != 3) {
            EXPECT_EQ(nodes[i]->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
        }
    }
    EXPECT_EQ(host_pool->usedBlocksNum(), 1u);
    device_pool_->decRef(blocks[0][0]);
    loading_child->group_set_resources[0].transfer_state = GroupSetTransferState::IDLE;
    nodes[3]->group_set_resources[0].transfer_state      = GroupSetTransferState::IDLE;
    evictor_->admitCandidate(nodes[3], 0, Tier::DEVICE);
    task_pool.shutdown();
}

TEST_F(BlockTreeEvictorTest, PendingReleasesFollowAsyncTaskSourcePools) {
    auto host_pool = makePinnedHostPool(2);
    auto disk_pool = makeTestDiskPool(2, "pending_release_task_disk");
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    resetGroup(host_pool, disk_pool);

    auto verify_tier = [this](Tier source_tier, Tier target_tier, IBlockPool* pool, BlockIdxType block) {
        TreeNode node;
        node.group_set_resources.resize(1);
        TransferDescriptor desc;
        desc.node          = &node;
        desc.group_set_id  = 0;
        desc.source_tier   = source_tier;
        desc.target_tier   = target_tier;
        desc.source_blocks = {block};

        evictor_->updatePendingReleaseBlocks({desc}, true, /*revoked=*/false);
        ASSERT_EQ(evictor_->pending_release_counts_.at(pool), 1u);
        evictor_->updatePendingReleaseBlocks({desc}, false, /*revoked=*/false);
        EXPECT_EQ(evictor_->pending_release_counts_.at(pool), 0u);
    };

    verify_tier(Tier::DEVICE, Tier::HOST, device_pool_.get(), 7);
    verify_tier(Tier::HOST, Tier::DISK, host_pool.get(), 8);
}

TEST_F(BlockTreeEvictorTest, PendingReleasesCountEveryDeviceMemberBlock) {
    auto policy = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto topology =
        block_transfer_engine_test::makeTestTopology({block_transfer_engine_test::makeTestGroupBase(policy, {0}, 16),
                                                      block_transfer_engine_test::makeTestGroupBase(policy, {1}, 16)});
    group_ =
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool_, device_pool_}, nullptr, nullptr);
    group_->initialize(0, topology, topology->groupTags(), {}, 0);
    groups_  = {group_};
    tree_    = std::make_unique<BlockTree>(groups_);
    evictor_ = evictor_runtime_.make(tree_.get());

    TreeNode node;
    node.group_set_resources.resize(1);
    TransferDescriptor desc;
    desc.node          = &node;
    desc.group_set_id  = 0;
    desc.source_tier   = Tier::DEVICE;
    desc.target_tier   = Tier::HOST;
    desc.source_blocks = {7, 8};

    evictor_->updatePendingReleaseBlocks({desc}, true, /*revoked=*/false);
    EXPECT_EQ(evictor_->pending_release_counts_.at(device_pool_.get()), 2u);
    evictor_->updatePendingReleaseBlocks({desc}, false, /*revoked=*/false);
    EXPECT_EQ(evictor_->pending_release_counts_.at(device_pool_.get()), 0u);
}

TEST_F(BlockTreeEvictorTest, PendingReleasesCountEveryDescriptorInBatch) {
    TreeNode node;
    node.group_set_resources.resize(1);
    TransferDescriptor first;
    first.node                = &node;
    first.group_set_id        = 0;
    first.source_tier         = Tier::DEVICE;
    first.target_tier         = Tier::HOST;
    first.source_blocks       = {7};
    TransferDescriptor second = first;
    second.source_blocks      = {8};
    const std::vector<TransferDescriptor> descs{first, second};

    evictor_->updatePendingReleaseBlocks(descs, true, /*revoked=*/false);
    EXPECT_EQ(evictor_->pending_release_counts_.at(device_pool_.get()), 2u);
    evictor_->updatePendingReleaseBlocks(descs, false, /*revoked=*/false);
    EXPECT_EQ(evictor_->pending_release_counts_.at(device_pool_.get()), 0u);
}

TEST_F(BlockTreeEvictorTest, UpdatePendingReleasesReportsPoolAndRequiredCountOnInvalidSettlement) {
    TreeNode node;
    node.group_set_resources.resize(1);
    TransferDescriptor desc;
    desc.node          = &node;
    desc.group_set_id  = 0;
    desc.source_tier   = Tier::DEVICE;
    desc.target_tier   = Tier::HOST;
    desc.source_blocks = {17};

    try {
        evictor_->updatePendingReleaseBlocks({desc}, false, /*revoked=*/false);
        FAIL() << "settling an unreserved pending release should fail";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("pool=" + device_pool_->poolName()), std::string::npos);
        EXPECT_NE(message.find("required=1"), std::string::npos);
        EXPECT_NE(message.find("pending=0"), std::string::npos);
    }
}

TEST_F(BlockTreeEvictorTest, PendingReleaseSettlementIsTransactionalAcrossDevicePools) {
    auto second_device_pool = makeTestDevicePool(2, "pending_release_second_device");
    ASSERT_NE(second_device_pool, nullptr);
    auto policy = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto topology =
        block_transfer_engine_test::makeTestTopology({block_transfer_engine_test::makeTestGroupBase(policy, {0}, 16),
                                                      block_transfer_engine_test::makeTestGroupBase(policy, {1}, 16)});
    group_ = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{device_pool_, second_device_pool}, nullptr, nullptr);
    group_->initialize(0, topology, topology->groupTags(), {}, 0);
    groups_  = {group_};
    tree_    = std::make_unique<BlockTree>(groups_);
    evictor_ = evictor_runtime_.make(tree_.get());

    TreeNode node;
    node.group_set_resources.resize(1);
    TransferDescriptor desc;
    desc.node                                             = &node;
    desc.group_set_id                                     = 0;
    desc.source_tier                                      = Tier::DEVICE;
    desc.target_tier                                      = Tier::HOST;
    desc.source_blocks                                    = {7, 8};
    evictor_->pending_release_counts_[device_pool_.get()] = 1;

    EXPECT_THROW(evictor_->updatePendingReleaseBlocks({desc}, false, /*revoked=*/false), std::exception);
    EXPECT_EQ(evictor_->pending_release_counts_.at(device_pool_.get()), 1u);
    EXPECT_EQ(evictor_->pending_release_counts_.count(second_device_pool.get()), 0u);

    evictor_->pending_release_counts_.clear();
}

TEST_F(BlockTreeEvictorTest, PendingReleaseSettlementSkipsRevokedOwnersInMixedBatch) {
    TreeNode current;
    TreeNode revoked;
    current.group_set_resources.resize(1);
    revoked.group_set_resources.resize(1);
    const std::vector<TransferDescriptor> descs{
        {&current, 0, 0, Tier::DEVICE, Tier::HOST, {7}, true},
        {&revoked, 0, 1, Tier::DEVICE, Tier::HOST, {8}, true},
    };
    evictor_->updatePendingRelease(descs, true);
    EXPECT_EQ(evictor_->pending_release_counts_.at(device_pool_.get()), 2u);
    auto& pending_count = evictor_->watermarkStrategy(Tier::DEVICE)->watermark_rounds_[0].pending_count;
    EXPECT_EQ(pending_count, 2u);

    evictor_->group_contexts_[0].pending_timings.emplace(std::make_pair(&revoked, descs[1].generation),
                                                         EvictionTimingMetrics{});
    ++revoked.group_set_resources[0].generation;
    BlockTreeInsertResult inserted;
    inserted.revoked_evictions.push_back(descs[1]);
    evictor_->onInserted(inserted);
    EXPECT_EQ(evictor_->pending_release_counts_.at(device_pool_.get()), 1u);
    EXPECT_EQ(pending_count, 2u);

    evictor_->updatePendingRelease(descs, false);
    EXPECT_EQ(evictor_->pending_release_counts_.at(device_pool_.get()), 0u);
    EXPECT_EQ(pending_count, 0u);
    evictor_->group_contexts_[0].pending_timings.clear();
}

TEST_F(BlockTreeEvictorTest, CommitTransferRejectsNonEvictingResource) {
    const auto allocated = device_pool_->malloc(1);
    ASSERT_TRUE(allocated.has_value());
    ASSERT_EQ(allocated->size(), 1u);
    const BlockIdxType source_block = allocated->front();
    auto               result       = insert({100}, {{makeResource(Tier::DEVICE, source_block)}});
    TreeNode*          node         = insertedNode(result);
    ASSERT_NE(node, nullptr);

    const TransferDescriptor desc{
        node, /*group_set_id=*/0, /*path_index=*/0, Tier::DEVICE, Tier::NONE, {source_block}, /*initial_owner=*/true};
    EXPECT_THROW(evictor_->commitTransferLocked({desc}), std::exception);

    evictor_->suspendCandidate(node, 0, Tier::DEVICE);
    node->group_set_resources[0].evictFromTier(Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*group_, MultiNodeBlocks{{source_block}}, BlockTreeRefType::CACHE);
}

TEST_F(BlockTreeEvictorTest, FailedEvictionReleasesPendingSourceWithoutWatermarkCheck) {
    auto host_pool = makePinnedHostPool(1);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    BlockTreeTaskPool task_pool(/*thread_count=*/1, /*queue_size=*/1, "eviction_settlement_order");
    ASSERT_TRUE(task_pool.start());
    evictor_ = evictor_runtime_.make(tree_.get(), &task_pool);

    const auto allocated = device_pool_->malloc(1);
    ASSERT_TRUE(allocated.has_value());
    ASSERT_EQ(allocated->size(), 1u);
    const BlockIdxType source_block = allocated->front();
    auto               result       = insert({100}, {{makeResource(Tier::DEVICE, source_block)}});
    ASSERT_NE(insertedNode(result), nullptr);

    evictor_->schedule_capacity_check_ = [] { ADD_FAILURE() << "failed eviction triggered a watermark check"; };
    evictor_runtime_.transferEngine()->enqueue(false);

    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        ASSERT_EQ(evictor_->batchEvictLocked(0, Tier::DEVICE, 1), 1u);
    }
    task_pool.waitForIdle();

    EXPECT_EQ(evictor_->pending_release_counts_.at(device_pool_.get()), 0u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::FROZEN), 0u);
    EXPECT_EQ(device_pool_->referencedBlocksNum(BlockTreeRefType::FROZEN), 0u);
    GroupSetResource&       resource = insertedNode(result)->group_set_resources[0];
    const MultiNodeResource source{0, Tier::DEVICE, {{insertedNode(result), {source_block}}}};
    evictor_->suspendCandidate(insertedNode(result), 0, Tier::DEVICE);
    resource.evictFromTier(Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*group_, MultiNodeBlocks{{source_block}}, BlockTreeRefType::CACHE);
}

TEST_F(BlockTreeEvictorTest, ComputeWatermarkEvictCountRejectsPendingReleasesAboveUsedBlocks) {
    ASSERT_EQ(device_pool_->usedBlocksNum(), 0u);
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        evictor_->pending_release_counts_[device_pool_.get()] = 1;
    }

    std::string error_message;
    try {
        auto& watermark_strategy = *evictor_->watermarkStrategy(Tier::DEVICE);
        ASSERT_TRUE(watermark_strategy.startWatermark(0, TierWatermark{0.4, 0.5}));
        (void)watermark_strategy.computeWatermarkEvictCount(*group_, evictor_->pending_release_counts_);
    } catch (const std::runtime_error& error) {
        error_message = error.what();
    }
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        evictor_->pending_release_counts_.clear();
    }

    ASSERT_FALSE(error_message.empty()) << "pending releases above used blocks should fail";
    EXPECT_NE(error_message.find("pool=" + device_pool_->poolName()), std::string::npos);
    EXPECT_NE(error_message.find("pending=1"), std::string::npos);
    EXPECT_NE(error_message.find("used=0"), std::string::npos);
}

TEST_F(BlockTreeEvictorTest, WatermarkRequiresHighAndRequestsDownToLowWithIntegerBoundaries) {
    const auto first = device_pool_->malloc(115);
    ASSERT_TRUE(first.has_value());
    device_pool_->incRef(*first);
    ASSERT_EQ(device_pool_->totalBlocksNum(), 128u);

    const TierWatermark watermark{/*low_ratio=*/0.82, /*high_ratio=*/0.90};
    auto&               watermark_strategy = *evictor_->watermarkStrategy(Tier::DEVICE);
    ASSERT_TRUE(watermark_strategy.startWatermark(0, watermark));
    EXPECT_EQ(watermark_strategy.computeWatermarkEvictCount(*group_, evictor_->pending_release_counts_), 0u);

    const auto second = device_pool_->malloc(1);
    ASSERT_TRUE(second.has_value());
    device_pool_->incRef(*second);
    EXPECT_EQ(watermark_strategy.computeWatermarkEvictCount(*group_, evictor_->pending_release_counts_), 12u);

    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        evictor_->pending_release_counts_[device_pool_.get()] = 1;
    }
    EXPECT_EQ(watermark_strategy.computeWatermarkEvictCount(*group_, evictor_->pending_release_counts_), 11u);
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        evictor_->pending_release_counts_.clear();
    }

    device_pool_->decRef(*first);
    device_pool_->decRef(*second);
}

TEST(BlockTreeWatermarkTest, DeviceWatermarkIsSharedAcrossGroupTypes) {
    const std::vector<DeviceBlockPoolPtr> pools = {
        makeTestDevicePool(10, "watermark_full"),
        makeTestDevicePool(10, "watermark_swa"),
        makeTestDevicePool(10, "watermark_linear"),
    };
    for (const auto& pool : pools) {
        ASSERT_NE(pool, nullptr);
    }
    std::vector<GroupSetPtr> groups = {
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pools[0]}, makePinnedHostPool(10), nullptr),
        std::make_shared<SWAGroupSet>(2, 1, std::vector<DeviceBlockPoolPtr>{pools[1]}, makePinnedHostPool(10), nullptr),
        std::make_shared<LinearGroupSet>(std::vector<DeviceBlockPoolPtr>{pools[2]}, makePinnedHostPool(10), nullptr)};
    auto full_policy                  = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto swa_policy                   = defaultCacheGroupPolicy(CacheGroupType::SWA);
    auto linear_policy                = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    full_policy.enable_prefix_reuse   = true;
    swa_policy.enable_prefix_reuse    = true;
    linear_policy.enable_prefix_reuse = true;
    initializeGroups(groups,
                     pools,
                     {block_transfer_engine_test::makeTestGroupBase(full_policy, {0}, 16),
                      block_transfer_engine_test::makeTestGroupBase(swa_policy, {0}, 16),
                      block_transfer_engine_test::makeTestGroupBase(linear_policy, {0}, 16)});
    BlockTreeCacheConfig config;
    config.enable_host_cache = true;
    config.device_watermark  = {0.5, 0.6};
    auto cache               = block_tree_cache_test::makeBlockTreeCacheForTest(groups, config);

    auto engine = std::make_shared<ScriptedTransferEngine>(groups, false, false);
    block_tree_cache_test::BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, engine);

    std::vector<MultiNodeBlocks> request_blocks;
    for (const auto& group : groups) {
        request_blocks.push_back(allocateDeviceBlocksForTest(*group, 9));
        ASSERT_EQ(request_blocks.back().size(), 9u);
    }
    for (size_t group = 0; group < groups.size(); ++group) {
        for (size_t node = 0; node < 9; ++node) {
            std::vector<GroupSetResource> resources(groups.size());
            resources[group].device_blocks = request_blocks[group][node];
            cache->insert({static_cast<CacheKeyType>(100 * (group + 1) + node)}, {resources}, Tier::DEVICE);
        }
    }
    for (size_t group = 0; group < groups.size(); ++group) {
        unreferenceDeviceBlocksForTest(*groups[group], request_blocks[group]);
    }
    block_tree_cache_test::BlockTreeCacheTestPeer::runMaintenanceForTest(*cache);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    for (const auto& pool : pools) {
        EXPECT_EQ(pool->usedBlocksNum(), 5u);
    }
}

TEST_F(BlockTreeEvictorTest, WatermarkBlockCountsReportNoProgressOnceAndSkipIdleChecks) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    const auto                                  metrics_reporter = evictor_runtime_.metricsReporter();

    const auto blocks = device_pool_->malloc(116);
    ASSERT_TRUE(blocks.has_value());
    device_pool_->incRef(*blocks);

    const TierWatermark watermark{/*low_ratio=*/0.82, /*high_ratio=*/0.90};
    evictor_->scheduleWatermarkEvictions(Tier::DEVICE, watermark);

    RtpLLMCacheEvictionMetrics* eviction_metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    ASSERT_NE(eviction_metrics, nullptr);
    kmonitor::MetricsTags required_tags("trigger_type", "watermark");
    required_tags.AddTag("block_type", "required");
    required_tags.AddTag("tier", tierName(Tier::DEVICE));
    required_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    kmonitor::MetricsTags scheduled_tags("trigger_type", "watermark");
    scheduled_tags.AddTag("block_type", "scheduled");
    scheduled_tags.AddTag("tier", tierName(Tier::DEVICE));
    scheduled_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    expectCountSamples(eviction_metrics->eviction_blocks_count_metric, required_tags, 1);
    expectCountSamples(eviction_metrics->eviction_blocks_count_metric, scheduled_tags, 1);
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_blocks_count_metric, required_tags), 12);
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_blocks_count_metric, scheduled_tags), 0);

    device_pool_->decRef(*blocks);
    evictor_->scheduleWatermarkEvictions(Tier::DEVICE, watermark);
    expectCountSamples(eviction_metrics->eviction_blocks_count_metric, required_tags, 0);
    expectCountSamples(eviction_metrics->eviction_blocks_count_metric, scheduled_tags, 0);
}

class FullDeviceWatermarkChainTest: public BlockTreeEvictorTest, public ::testing::WithParamInterface<size_t> {};

TEST_P(FullDeviceWatermarkChainTest, MovesTheSuffixThatFitsAndCountsEachCandidate) {
    const size_t        host_capacity = GetParam();
    const CacheKeysType keys          = host_capacity == 1 ? CacheKeysType{1, 2} : CacheKeysType{1, 2, 3};
    device_pool_                      = makeTestDevicePool(keys.size(), "full_device_watermark_chain");
    auto host_pool                    = makePinnedHostPool(host_capacity);
    auto disk_pool                    = makeTestDiskPool(3, "full_device_watermark_chain_disk");
    ASSERT_TRUE(device_pool_ && host_pool && disk_pool);
    resetGroup(host_pool, disk_pool);
    BlockTreeTaskPool task_pool(1, 4, "full_device_watermark_chain");
    ASSERT_TRUE(task_pool.start());
    evictor_ = evictor_runtime_.make(tree_.get(), makeEvictorConfig(keys.size()), &task_pool);
    ASSERT_NE(evictor_->watermarkStrategy(Tier::HOST), nullptr);
    ASSERT_EQ(evictor_->watermarkStrategy(Tier::HOST)->targetTier(), Tier::DISK);

    const auto blocks = allocateDeviceBlocksForTest(*group_, keys.size(), BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), keys.size());
    std::vector<std::vector<GroupSetResource>> resources;
    for (const auto& node_blocks : blocks) {
        resources.push_back({makeResource(Tier::DEVICE, node_blocks.front())});
    }
    const auto inserted = insert(keys, resources);
    ASSERT_EQ(inserted.inserted_nodes.size(), keys.size());
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    ASSERT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 1u);

    evictor_runtime_.transferEngine()->enqueue(true);
    evictor_->scheduleWatermarkEvictions(Tier::DEVICE, TierWatermark{/*low_ratio=*/0.10, /*high_ratio=*/1.0});
    task_pool.waitForIdle();

    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedBatchCount(), 1u);
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), host_capacity);
    EXPECT_EQ(device_pool_->usedBlocksNum(), keys.size() - host_capacity);
    const auto path = tree_->findNode(keys);
    ASSERT_EQ(path.size(), keys.size());
    for (size_t i = 0; i < path.size(); ++i) {
        const auto& resource = path[i]->group_set_resources[0];
        EXPECT_EQ(resource.getTopTier(), i < keys.size() - host_capacity ? Tier::DEVICE : Tier::HOST);
        EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
    }
    const auto  metrics  = evictor_->getAndResetEvictionVictimMetrics();
    const auto& counters = metrics.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false);
    expectEvictionVictimCounters(counters, host_capacity, host_capacity, host_capacity);
    EXPECT_EQ(counters.candidates_sum, host_capacity);
}

INSTANTIATE_TEST_SUITE_P(HostCapacity, FullDeviceWatermarkChainTest, ::testing::Values(1u, 3u));

TEST_F(BlockTreeEvictorTest, DeviceHostWatermarkCapsBatchByRemainingRequiredCount) {
    device_pool_ = makeTestDevicePool(10, "configured_device_host_watermark_batch");
    ASSERT_NE(device_pool_, nullptr);
    auto host_pool = makePinnedHostPool(4);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);

    BlockTreeTaskPool task_pool(/*thread_count=*/1, /*queue_size=*/4, "configured_device_host_watermark_batch");
    ASSERT_TRUE(task_pool.start());
    evictor_ = evictor_runtime_.make(tree_.get(), makeEvictorConfig(4), &task_pool);

    for (int64_t key = 100; key < 900; key += 100) {
        const MultiNodeBlocks blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 1u);
        auto result = insert({key}, {{makeResource(Tier::DEVICE, blocks.front().front())}});
        ASSERT_NE(insertedNode(result), nullptr);
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    }
    ASSERT_EQ(device_pool_->usedBlocksNum(), 8u);

    evictor_runtime_.transferEngine()->enqueue(true);
    evictor_->scheduleWatermarkEvictions(Tier::DEVICE, TierWatermark{/*low_ratio=*/0.70, /*high_ratio=*/0.80});
    task_pool.waitForIdle();

    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedBatchCount(), 1u);
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 1u);
    EXPECT_EQ(device_pool_->usedBlocksNum(), 7u);
    EXPECT_EQ(host_pool->usedBlocksNum(), 1u);

    const auto selection = evictor_->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(
        selection.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false), 1, 1, 1);
    EXPECT_FALSE(selection.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, false).observed);

    for (Tier tier : {Tier::DEVICE, Tier::HOST}) {
        while (auto task = chooseDropTaskForTest(*evictor_, /*group_set_id=*/0, tier)) {
            evictor_->runDropTask(std::move(*task));
        }
    }
    task_pool.shutdown();
}

TEST_F(BlockTreeEvictorTest, DeviceHostWatermarkSubmitsOneLogicalBatchCappedByTransferLimit) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    auto                                        host_pool = makePinnedHostPool(4);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    BlockTreeTaskPool task_pool(/*thread_count=*/1, /*queue_size=*/4, "device_host_watermark_batch");
    const auto        metrics_reporter = evictor_runtime_.metricsReporter();

    ASSERT_TRUE(task_pool.start());
    evictor_ = evictor_runtime_.make(tree_.get(), makeEvictorConfig(2), &task_pool);

    for (int64_t key : {100, 200, 300}) {
        const MultiNodeBlocks blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 1u);
        auto result = insert({key}, {{makeResource(Tier::DEVICE, blocks.front().front())}});
        ASSERT_NE(insertedNode(result), nullptr);
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    }

    evictor_runtime_.transferEngine()->enqueue(false);
    evictor_->scheduleWatermarkEvictions(Tier::DEVICE, TierWatermark{/*low_ratio=*/0.001, /*high_ratio=*/0.02});
    task_pool.waitForIdle();

    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedBatchCount(), 1u);
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 2u);
    RtpLLMCacheEvictionMetrics* eviction_metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    ASSERT_NE(eviction_metrics, nullptr);
    kmonitor::MetricsTags required_tags("trigger_type", "watermark");
    required_tags.AddTag("block_type", "required");
    required_tags.AddTag("tier", tierName(Tier::DEVICE));
    required_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    kmonitor::MetricsTags scheduled_tags("trigger_type", "watermark");
    scheduled_tags.AddTag("block_type", "scheduled");
    scheduled_tags.AddTag("tier", tierName(Tier::DEVICE));
    scheduled_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    expectCountSamples(eviction_metrics->eviction_blocks_count_metric, required_tags, 1);
    expectCountSamples(eviction_metrics->eviction_blocks_count_metric, scheduled_tags, 1);
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_blocks_count_metric, required_tags), 3);
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_blocks_count_metric, scheduled_tags), 2);

    while (auto device_task = chooseDropTaskForTest(*evictor_, /*group_set_id=*/0, Tier::DEVICE)) {
        evictor_->runDropTask(std::move(*device_task));
    }
    task_pool.shutdown();
}

TEST_F(BlockTreeEvictorTest, LastDeviceTierEvictsOnlyOnRequest) {
    device_pool_ = makeTestDevicePool(20, "last_tier_device");
    ASSERT_NE(device_pool_, nullptr);
    resetGroup();
    auto evict_config              = makeEvictorConfig(8);
    evict_config.enable_host_cache = false;
    evict_config.enable_disk_cache = false;
    evictor_                       = evictor_runtime_.make(tree_.get(), evict_config, nullptr);

    for (int64_t key = 100; key < 1900; key += 100) {
        const MultiNodeBlocks device_blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
        ASSERT_EQ(device_blocks.size(), 1u);
        ASSERT_EQ(device_blocks.front().size(), 1u);

        GroupSetResource resource = makeResource(Tier::DEVICE, device_blocks.front().front());
        auto             result   = insert({key}, {{resource}});
        ASSERT_NE(insertedNode(result), nullptr);
        unreferenceDeviceBlocksForTest(*group_, device_blocks, BlockTreeRefType::CACHE);
    }
    ASSERT_EQ(device_pool_->usedBlocksNum(), 18u);

    evictor_->scheduleWatermarkEvictions(Tier::DEVICE, TierWatermark{0.40, 0.80});
    EXPECT_EQ(device_pool_->usedBlocksNum(), 18u);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 18u);
    EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 10, device_pool_->freeBlocksNum(), 0).freed, 10u);
    EXPECT_EQ(device_pool_->usedBlocksNum(), 8u);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 8u);
    EXPECT_EQ(evictor_runtime_.transferCount(), 0u);
}

class LastTierEvictionTest: public BlockTreeEvictorTest, public ::testing::WithParamInterface<Tier> {
protected:
    void SetUp() override {
        device_pool_ = makeTestDevicePool(4, "last_tier_target_device");
        auto host    = makePinnedHostPool(4);
        auto disk    = target() == Tier::DISK ? makeTestDiskPool(4, "last_tier_target_disk") : nullptr;
        ASSERT_NE(device_pool_, nullptr);
        ASSERT_NE(host, nullptr);
        ASSERT_TRUE(target() != Tier::DISK || disk);
        resetGroup(host, disk);
        resetEvictor(LastTierEvictionMode::ON_DEMAND, 2);
    }

    void resetEvictor(LastTierEvictionMode mode, size_t batch_size) {
        auto evict_config                 = makeEvictorConfig(batch_size);
        evict_config.enable_disk_cache    = target() == Tier::DISK;
        evict_config.last_tier_evict_mode = mode;
        evictor_                          = evictor_runtime_.make(tree_.get(), evict_config, &tasks_);
    }

    void TearDown() override {
        tasks_.waitForIdle();
        tasks_.shutdown();
    }

    Tier target() const {
        return GetParam();
    }
    Tier source() const {
        return target() == Tier::HOST ? Tier::DEVICE : Tier::HOST;
    }

    IBlockPool& targetPool() {
        return *group_->hostOrDiskPool(target());
    }

    void seed(Tier tier, int64_t key) {
        if (tier == Tier::DEVICE) {
            const auto blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
            ASSERT_EQ(blocks.size(), 1u);
            insert({key}, {{makeResource(tier, blocks.front().front())}});
            unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
        } else {
            const auto block = allocateBlockForTest(*group_, tier, BlockTreeRefType::CACHE);
            ASSERT_FALSE(isNullBlockIdx(block));
            insert({key}, {{makeResource(tier, block)}});
        }
    }

    void scheduleSourceLocked() {
        bool waiting_for_budget = false;
        evictor_->scheduleWatermarkGroupLocked(0, source(), TierWatermark{0.25, 0.75}, waiting_for_budget);
    }
    BlockTreeTaskPool tasks_{1, 4, "last_tier_eviction"};
};

TEST_P(LastTierEvictionTest, WatermarkDropsOneBatchPerLockUntilLow) {
    resetEvictor(LastTierEvictionMode::WATERMARK, 1);
    ASSERT_TRUE(tasks_.start());
    {
        std::lock_guard<std::mutex> lock(evictor_runtime_.mutex_);
        for (int i = 0; i < 4; ++i) {
            seed(target(), 100 + i);
            seed(source(), 200 + i);
        }
        scheduleSourceLocked();
        EXPECT_EQ(targetPool().freeBlocksNum(), 0u);
        EXPECT_EQ(evictor_->candidateCount(0, source()), 4u);
        bool waiting_for_budget = false;
        EXPECT_TRUE(evictor_->scheduleWatermarkGroupLocked(0, target(), TierWatermark{0.25, 0.75}, waiting_for_budget));
        EXPECT_EQ(targetPool().freeBlocksNum(), 1u);
        EXPECT_EQ(evictor_->candidateCount(0, target()), 3u);
    }
    EXPECT_TRUE(evictor_->scheduleWatermarkEvictions(target(), TierWatermark{0.25, 0.75}));
    EXPECT_EQ(targetPool().freeBlocksNum(), 2u);
    EXPECT_FALSE(evictor_->scheduleWatermarkEvictions(target(), TierWatermark{0.25, 0.75}));
    EXPECT_EQ(targetPool().freeBlocksNum(), 3u);
    EXPECT_EQ(evictor_->candidateCount(0, target()), 1u);
    EXPECT_EQ(evictor_runtime_.transferCount(), 0u);
}

TEST_P(LastTierEvictionTest, DeviceRequestEvictsItsDeficitWhileWatermarkTransferIsPending) {
    resetEvictor(LastTierEvictionMode::WATERMARK, 1);
    const size_t bytes = group_->evictionBlockBytes();
    ASSERT_GT(bytes, 0u);
    auto& watermark_strategy                     = *evictor_->watermarkStrategy(Tier::DEVICE);
    watermark_strategy.limits_.max_pending_bytes = bytes;
    ASSERT_TRUE(tasks_.start());
    evictor_runtime_.transferEngine()->enqueue(true);
    {
        std::lock_guard<std::mutex> lock(evictor_runtime_.mutex_);
        for (int i = 0; i < 3; ++i) {
            seed(Tier::DEVICE, 100 + i);
        }
        bool waiting_for_budget = false;
        evictor_->scheduleWatermarkGroupLocked(0, Tier::DEVICE, TierWatermark{0.25, 0.75}, waiting_for_budget);
        ASSERT_EQ(device_pool_->freeBlocksNum(), 1u);
        ASSERT_EQ(watermark_strategy.pending_bytes_, bytes);
        ASSERT_EQ(watermark_strategy.watermark_rounds_[0].pending_count, 1u);
        EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 2, device_pool_->freeBlocksNum(), 0).freed, 2u);
        EXPECT_EQ(device_pool_->freeBlocksNum(), 3u);
        EXPECT_EQ(watermark_strategy.pending_bytes_, bytes);
        EXPECT_EQ(watermark_strategy.watermark_rounds_[0].pending_count, 1u);
        EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 0u);
    }
    tasks_.waitForIdle();
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 1u);
}

TEST_P(LastTierEvictionTest, UpperWatermarkUsesItsOwnByteAndDescriptorLimits) {
    ASSERT_TRUE(tasks_.start());
    const size_t bytes = group_->evictionBlockBytes();
    ASSERT_GT(bytes, 0u);
    evictor_->watermarkStrategy(source())->limits_ =
        source() == Tier::DEVICE ? EvictionBatchLimits{bytes, 3} : EvictionBatchLimits{3 * bytes, 2};
    evictor_runtime_.transferEngine()->enqueue(false);
    const size_t expected = source() == Tier::DEVICE ? 1u : 2u;
    {
        std::lock_guard<std::mutex> lock(evictor_runtime_.mutex_);
        for (int i = 0; i < 4; ++i) {
            seed(source(), 200 + i);
        }
        scheduleSourceLocked();
        EXPECT_EQ(targetPool().referencedBlocksNum(BlockTreeRefType::EVICT), expected);
    }
    tasks_.waitForIdle();
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), expected);
}

TEST_P(LastTierEvictionTest, EvictsTargetShortfallBeforeSelectingSourcesInOneLock) {
    ASSERT_TRUE(tasks_.start());
    for (int i = 0; i < 3; ++i) {
        seed(target(), 100 + i);
        seed(source(), 200 + i);
    }
    evictor_->scheduleWatermarkEvictions(target(), TierWatermark{0.25, 0.75});
    evictor_runtime_.transferEngine()->enqueue(true);
    {
        std::lock_guard<std::mutex> lock(evictor_runtime_.mutex_);
        EXPECT_EQ(targetPool().freeBlocksNum(), 1u);
        scheduleSourceLocked();
        EXPECT_EQ(targetPool().freeBlocksNum(), 0u);
        EXPECT_EQ(evictor_->candidateCount(0, target()), 2u);
        EXPECT_EQ(evictor_->candidateCount(0, source()), 1u);
        EXPECT_EQ(targetPool().referencedBlocksNum(BlockTreeRefType::EVICT), 2u);
    }
    tasks_.waitForIdle();
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 2u);
    EXPECT_EQ(evictor_->candidateCount(0, source()), 1u);
    EXPECT_EQ(targetPool().freeBlocksNum(), 0u);
}

TEST_P(LastTierEvictionTest, SourceAtLowWatermarkLeavesTargetIntact) {
    ASSERT_TRUE(tasks_.start());
    {
        std::lock_guard<std::mutex> lock(evictor_runtime_.mutex_);
        for (int i = 0; i < 3; ++i) {
            seed(target(), 100 + i);
            seed(source(), 200 + i);
        }
        for (size_t i = 0; i < 2; ++i) {
            auto task = chooseDropTaskForTest(*evictor_, 0, source());
            ASSERT_TRUE(task.has_value());
            evictor_->runDropTask(std::move(*task));
        }
        scheduleSourceLocked();
        EXPECT_EQ(targetPool().freeBlocksNum(), 1u);
    }
    tasks_.waitForIdle();
    EXPECT_EQ(evictor_runtime_.transferCount(), 0u);
    EXPECT_EQ(evictor_->candidateCount(0, target()), 3u);
}

TEST_P(LastTierEvictionTest, EvictsForBatchLimitBeforeSkippingFrozenSources) {
    ASSERT_TRUE(tasks_.start());
    evictor_runtime_.transferEngine()->enqueue(true);
    IBlockPool& pool = source() == Tier::HOST ? static_cast<IBlockPool&>(*group_->hostPool()) :
                                                static_cast<IBlockPool&>(*device_pool_);
    BlockIdList frozen;
    {
        std::lock_guard<std::mutex> lock(evictor_runtime_.mutex_);
        for (int i = 0; i < 3; ++i) {
            seed(target(), 100 + i);
            seed(source(), 200 + i);
        }
        const auto sources = evictor_->candidateNodes(0, source());
        ASSERT_EQ(sources.size(), 3u);
        for (size_t i = 0; i < 2; ++i) {
            const auto block = sources[i]->group_set_resources[0].getBlocks(source()).front();
            pool.freezeBlock(block);
            frozen.push_back(block);
        }
        scheduleSourceLocked();
        EXPECT_EQ(targetPool().freeBlocksNum(), 1u);
        EXPECT_EQ(evictor_->candidateCount(0, target()), 2u);
        EXPECT_EQ(targetPool().referencedBlocksNum(BlockTreeRefType::EVICT), 1u);
        const auto selection = evictor_->getAndResetEvictionVictimMetrics();
        expectEvictionVictimCounters(
            selection.at(EvictionVictimTrigger::WATERMARK, source(), CacheGroupType::FULL, false),
            2,
            1,
            3,
            {{EvictionCandidateSkipReason::FROZEN, 2}});
    }
    tasks_.waitForIdle();
    pool.prepareFrozenReferenceRelease(frozen)();
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 1u);
}

TEST_P(LastTierEvictionTest, SubmitsOnlyBlocksThatFitWhenTargetsAreHeld) {
    ASSERT_TRUE(tasks_.start());
    evictor_runtime_.transferEngine()->enqueue(false);
    BlockIdList held;
    {
        std::lock_guard<std::mutex> lock(evictor_runtime_.mutex_);
        for (int i = 0; i < 3; ++i) {
            seed(target(), 100 + i);
            seed(source(), 200 + i);
        }
        for (auto* node : evictor_->candidateNodes(0, target())) {
            const auto block = node->group_set_resources[0].getBlocks(target()).front();
            targetPool().incTreeRef(block, BlockTreeRefType::LOAD);
            held.push_back(block);
        }
        scheduleSourceLocked();
        EXPECT_EQ(targetPool().referencedBlocksNum(BlockTreeRefType::EVICT), 1u);
    }
    tasks_.waitForIdle();
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 1u);
    EXPECT_EQ(targetPool().freeBlocksNum(), 1u);
    EXPECT_EQ(evictor_->candidateCount(0, source()), 3u);
    for (auto block : held) {
        targetPool().decTreeRef(block, BlockTreeRefType::LOAD);
    }
}

TEST_P(LastTierEvictionTest, RejectedWriteReleasesReservationsAndCanRetry) {
    for (int i = 0; i < 4; ++i) {
        seed(target(), 100 + i);
    }
    for (int i = 0; i < 3; ++i) {
        seed(source(), 200 + i);
    }
    evictor_->scheduleWatermarkEvictions(source(), TierWatermark{0.25, 0.75});
    EXPECT_EQ(targetPool().freeBlocksNum(), 2u);
    EXPECT_EQ(targetPool().referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    EXPECT_EQ(evictor_->candidateCount(0, source()), 3u);
    ASSERT_TRUE(tasks_.start());
    evictor_runtime_.transferEngine()->enqueue(true);
    evictor_->scheduleWatermarkEvictions(source(), TierWatermark{0.25, 0.75});
    tasks_.waitForIdle();
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 2u);
}

INSTANTIATE_TEST_SUITE_P(HostAndDisk, LastTierEvictionTest, ::testing::Values(Tier::HOST, Tier::DISK));

TEST_F(BlockTreeEvictorTest, DeviceWatermarkStaysTriggeredAcrossBatchesUntilLow) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    device_pool_ = makeTestDevicePool(10, "persistent_device_watermark");
    ASSERT_NE(device_pool_, nullptr);
    auto host_pool = makePinnedHostPool(4);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);

    BlockTreeTaskPool task_pool(/*thread_count=*/1, /*queue_size=*/4, "persistent_device_watermark");
    ASSERT_TRUE(task_pool.start());
    evictor_ = evictor_runtime_.make(tree_.get(), makeEvictorConfig(2), &task_pool);

    for (int64_t key = 100; key < 900; key += 100) {
        const MultiNodeBlocks blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 1u);
        auto result = insert({key}, {{makeResource(Tier::DEVICE, blocks.front().front())}});
        ASSERT_NE(insertedNode(result), nullptr);
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    }
    ASSERT_EQ(device_pool_->usedBlocksNum(), 8u);

    auto* eviction_metrics = evictor_runtime_.metricsReporter()->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    ASSERT_NE(eviction_metrics, nullptr);
    kmonitor::MetricsTags required_tags("trigger_type", "watermark");
    required_tags.AddTag("block_type", "required");
    required_tags.AddTag("tier", tierName(Tier::DEVICE));
    required_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    kmonitor::MetricsTags scheduled_tags("trigger_type", "watermark");
    scheduled_tags.AddTag("block_type", "scheduled");
    scheduled_tags.AddTag("tier", tierName(Tier::DEVICE));
    scheduled_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));

    const TierWatermark watermark{/*low_ratio=*/0.50, /*high_ratio=*/0.80};
    size_t              watermark_checks = 0;
    auto check_watermark = [this, &watermark, &watermark_checks, eviction_metrics, &required_tags, &scheduled_tags] {
        expectCountSamples(eviction_metrics->eviction_blocks_count_metric, required_tags, 0);
        expectCountSamples(eviction_metrics->eviction_blocks_count_metric, scheduled_tags, 0);
        ++watermark_checks;
        evictor_->scheduleWatermarkEvictions(Tier::DEVICE, watermark);
        evictor_->scheduleWatermarkEvictions(Tier::DEVICE, watermark);
    };
    evictor_->schedule_capacity_check_ = [&] {
        EXPECT_TRUE(task_pool.submit(BlockTreeTaskClass::CAPACITY_CHECK, check_watermark));
    };
    evictor_runtime_.transferEngine()->enqueue(true);
    evictor_runtime_.transferEngine()->enqueue(true);

    evictor_->scheduleWatermarkEvictions(Tier::DEVICE, watermark);
    task_pool.waitForIdle();

    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedBatchCount(), 2u);
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 3u);
    EXPECT_EQ(device_pool_->usedBlocksNum(), 5u);
    EXPECT_EQ(host_pool->usedBlocksNum(), 3u);
    EXPECT_EQ(watermark_checks, 2u);

    expectCountSamples(eviction_metrics->eviction_blocks_count_metric, required_tags, 1);
    expectCountSamples(eviction_metrics->eviction_blocks_count_metric, scheduled_tags, 1);
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_blocks_count_metric, required_tags), 3);
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_blocks_count_metric, scheduled_tags), 3);

    const MultiNodeBlocks blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 1u);
    auto result = insert({900}, {{makeResource(Tier::DEVICE, blocks.front().front())}});
    ASSERT_NE(insertedNode(result), nullptr);
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    ASSERT_EQ(device_pool_->usedBlocksNum(), 6u);

    evictor_->scheduleWatermarkEvictions(Tier::DEVICE, watermark);
    task_pool.waitForIdle();
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedBatchCount(), 2u);

    expectCountSamples(eviction_metrics->eviction_blocks_count_metric, required_tags, 0);
    expectCountSamples(eviction_metrics->eviction_blocks_count_metric, scheduled_tags, 0);

    for (Tier tier : {Tier::DEVICE, Tier::HOST}) {
        while (auto task = chooseDropTaskForTest(*evictor_, /*group_set_id=*/0, tier)) {
            evictor_->runDropTask(std::move(*task));
        }
    }
    task_pool.shutdown();
}

TEST_F(BlockTreeEvictorTest, HostDiskWatermarkConvergesAcrossBoundedBatches) {
    auto host_pool = makePinnedHostPool(100);
    auto disk_pool = makeTestDiskPool(32, "host_disk_watermark_batch");
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    resetGroup(host_pool, disk_pool);
    BlockTreeTaskPool task_pool(/*thread_count=*/1, /*queue_size=*/4, "host_disk_watermark_batch");
    ASSERT_TRUE(task_pool.start());
    evictor_ = evictor_runtime_.make(tree_.get(), &task_pool);

    for (int64_t key = 100; key < 195; ++key) {
        const BlockIdxType source = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
        ASSERT_FALSE(isNullBlockIdx(source));
        auto result = insert({key}, {{makeResource(Tier::HOST, source)}});
        ASSERT_NE(insertedNode(result), nullptr);
    }

    const TierWatermark watermark{/*low_ratio=*/0.78, /*high_ratio=*/0.95};
    evictor_->schedule_capacity_check_ = [this, &watermark] {
        evictor_->scheduleWatermarkEvictions(Tier::HOST, watermark);
    };
    evictor_runtime_.transferEngine()->enqueue(true);
    evictor_runtime_.transferEngine()->enqueue(true);
    evictor_runtime_.transferEngine()->enqueue(true);
    evictor_->scheduleWatermarkEvictions(Tier::HOST, watermark);
    task_pool.waitForIdle();

    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedBatchCount(), 3u);
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 17u);
    EXPECT_EQ(host_pool->usedBlocksNum(), 78u);
    EXPECT_EQ(disk_pool->usedBlocksNum(), 17u);
    while (auto host_task = chooseDropTaskForTest(*evictor_, /*group_set_id=*/0, Tier::HOST)) {
        evictor_->runDropTask(std::move(*host_task));
    }
    while (auto disk_task = chooseDropTaskForTest(*evictor_, /*group_set_id=*/0, Tier::DISK)) {
        evictor_->runDropTask(std::move(*disk_task));
    }
    task_pool.shutdown();
}

TEST_F(BlockTreeEvictorTest, DeviceHostEvictionRespectsBatchLimit) {
    device_pool_ = makeTestDevicePool(4, "device_disk_single_descriptor");
    ASSERT_NE(device_pool_, nullptr);
    auto host_pool = makePinnedHostPool(3);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool, nullptr);

    BlockTreeTaskPool task_pool(/*thread_count=*/1, /*queue_size=*/4, "device_disk_single_descriptor");
    ASSERT_TRUE(task_pool.start());
    auto evict_config              = makeEvictorConfig(8);
    evict_config.enable_disk_cache = false;
    evictor_                       = evictor_runtime_.make(tree_.get(), evict_config, &task_pool);

    for (int64_t key : {100, 200, 300}) {
        const MultiNodeBlocks blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 1u);
        auto result = insert({key}, {{makeResource(Tier::DEVICE, blocks.front().front())}});
        ASSERT_NE(insertedNode(result), nullptr);
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    }

    const TierWatermark watermark{/*low_ratio=*/0.01, /*high_ratio=*/0.02};
    evictor_->schedule_capacity_check_ = [this, &watermark] {
        evictor_->scheduleWatermarkEvictions(Tier::DEVICE, watermark);
    };
    evictor_runtime_.transferEngine()->enqueue(true);
    evictor_runtime_.transferEngine()->enqueue(true);
    evictor_runtime_.transferEngine()->enqueue(true);
    evictor_->scheduleWatermarkEvictions(Tier::DEVICE, watermark);
    task_pool.waitForIdle();

    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedBatchCount(), 1u);
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 3u);
    EXPECT_EQ(device_pool_->usedBlocksNum(), 0u);
    EXPECT_EQ(host_pool->usedBlocksNum(), 3u);

    for (Tier tier : {Tier::DEVICE, Tier::HOST}) {
        while (auto task = chooseDropTaskForTest(*evictor_, /*group_set_id=*/0, tier)) {
            evictor_->runDropTask(std::move(*task));
        }
    }
    task_pool.shutdown();
}

TEST_F(BlockTreeEvictorTest, BatchDropLockedFreesTheRequestedCountWithSpaceAlreadyFree) {
    auto disk_pool = makeTestDiskPool(3, "batch_drop_disk");
    ASSERT_NE(disk_pool, nullptr);
    resetGroup(nullptr, disk_pool);

    for (int64_t key : {100, 200}) {
        const BlockIdxType source = allocateBlockForTest(*group_, Tier::DISK, BlockTreeRefType::CACHE);
        ASSERT_FALSE(isNullBlockIdx(source));
        auto result = insert({key}, {{makeResource(Tier::DISK, source)}});
        ASSERT_NE(insertedNode(result), nullptr);
    }

    ASSERT_EQ(disk_pool->freeBlocksNum(), 1u);
    EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DISK, 1, disk_pool->freeBlocksNum(), std::nullopt).freed, 1u);

    EXPECT_EQ(tree_->size(), 1u);
    EXPECT_EQ(disk_pool->freeBlocksNum(), 2u);
    auto disk_task = chooseDropTaskForTest(*evictor_, /*group_set_id=*/0, Tier::DISK);
    ASSERT_TRUE(disk_task.has_value());
    evictor_->runDropTask(std::move(*disk_task));
}

TEST_F(BlockTreeEvictorTest, LastTierEvictsReferencedBlockOnlyAfterRelease) {
    std::shared_ptr<DiskBlockPool> disk_pool = makeTestDiskPool(2, "batch_drop_referenced");
    ASSERT_NE(disk_pool, nullptr);
    resetGroup(nullptr, disk_pool);

    const BlockIdxType source = allocateBlockForTest(*group_, Tier::DISK, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(source));
    disk_pool->incTreeRef(source, BlockTreeRefType::LOAD);
    disk_pool->incTreeRef(source, BlockTreeRefType::EVICT);
    BlockTreeInsertResult result = insert({100}, {{makeResource(Tier::DISK, source)}});
    ASSERT_NE(insertedNode(result), nullptr);

    const auto other = allocateBlockForTest(*group_, Tier::DISK, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(other));
    ASSERT_NE(insertedNode(insert({200}, {{makeResource(Tier::DISK, other)}})), nullptr);

    const auto batch = evictor_->batchDropLocked(0, Tier::DISK, 2, disk_pool->freeBlocksNum(), std::nullopt);
    EXPECT_EQ(batch.required, 2u);
    EXPECT_EQ(batch.freed, 1u);
    EXPECT_EQ(disk_pool->referencedBlocksNum(BlockTreeRefType::LOAD), 1u);
    EXPECT_EQ(tree_->size(), 1u);
    EXPECT_EQ(disk_pool->freeBlocksNum(), 1u);
    disk_pool->decTreeRef(source, BlockTreeRefType::LOAD);
    EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DISK, 1, disk_pool->freeBlocksNum(), std::nullopt).freed, 0u);
    disk_pool->decTreeRef(source, BlockTreeRefType::EVICT);
    EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DISK, 1, disk_pool->freeBlocksNum(), std::nullopt).freed, 1u);
    EXPECT_EQ(tree_->size(), 0u);
    EXPECT_EQ(disk_pool->freeBlocksNum(), 2u);
}

TEST_F(BlockTreeEvictorTest, BatchAdmissionRejectionRollsBackEveryPlannedDescriptor) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    auto host_pool = makePinnedHostPool(2);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    std::promise<void> worker_ready;
    BlockTreeTaskPool  task_pool(/*thread_count=*/1, /*queue_size=*/1, "batch_admission_rejection");
    ASSERT_TRUE(task_pool.start());
    evictor_ = evictor_runtime_.make(tree_.get(), &task_pool);

    std::vector<std::pair<TreeNode*, BlockIdxType>> sources;
    for (int64_t key : {100, 200}) {
        const MultiNodeBlocks blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 1u);
        ASSERT_EQ(blocks.front().size(), 1u);
        auto result = insert({key}, {{makeResource(Tier::DEVICE, blocks.front().front())}});
        ASSERT_NE(insertedNode(result), nullptr);
        sources.emplace_back(insertedNode(result), blocks.front().front());
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    }
    // Occupy the worker and the only queue slot. Destroying the release promise
    // also unblocks the worker if an assertion ends the test early.
    std::promise<void> release_worker;
    const auto         ready   = worker_ready.get_future();
    const auto         release = release_worker.get_future().share();
    ASSERT_TRUE(task_pool.submit(BlockTreeTaskClass::BACKGROUND, [&worker_ready, release] {
        worker_ready.set_value();
        release.wait();
    }));
    ASSERT_EQ(ready.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    ASSERT_TRUE(task_pool.submit(BlockTreeTaskClass::BACKGROUND, [] {}));

    size_t watermark_checks            = 0;
    evictor_->schedule_capacity_check_ = [&] { ++watermark_checks; };
    auto profile                       = AsyncProfileSession::start();
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        EXPECT_EQ(evictor_->batchEvictLocked(0, Tier::DEVICE, 2), 0u);
    }
    release_worker.set_value();
    task_pool.waitForIdle();

    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedBatchCount(), 0u);
    EXPECT_EQ(evictor_->candidateCount(/*group_set_id=*/0, Tier::DEVICE), 2u);
    EXPECT_EQ(host_pool->freeBlocksNum(), 2u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::FROZEN), 0u);
    EXPECT_EQ(device_pool_->referencedBlocksNum(BlockTreeRefType::FROZEN), 0u);
    EXPECT_EQ(watermark_checks, 0u);
    EXPECT_TRUE(evictor_->group_contexts_[0].pending_timings.empty());
    for (const auto& [node, source] : sources) {
        const GroupSetResource& resource = node->group_set_resources[0];
        EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
        EXPECT_EQ(resource.device_blocks, (std::vector<BlockIdxType>{source}));
        EXPECT_TRUE(device_pool_->isAllocated(source));
    }
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        for (const auto& [_, pending] : evictor_->pending_release_counts_) {
            EXPECT_EQ(pending, 0u);
        }
    }
    evictor_runtime_.metrics_reporter_.flushStageMetrics();
    auto*                 metrics = evictor_runtime_.metricsReporter()->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    kmonitor::MetricsTags tags("operation", "evict");
    tags.AddTag("source_tier", "DEVICE");
    tags.AddTag("target_tier", "HOST");
    tags.AddTag("stage", "business_queue_wait");
    tags.AddTag("scope", "business_task");
    tags.AddTag("success", "false");
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 0);
    tags.AddTag("success", "true");
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 0);
    const auto events = profile->finish();
    EXPECT_EQ(std::count_if(events.begin(),
                            events.end(),
                            [](const auto& event) { return event.record.stage == "business_queue_wait"; }),
              0);

    // Retry the rolled-back candidates now that the same queue has space.
    evictor_runtime_.transferEngine()->enqueue(true);
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        EXPECT_EQ(evictor_->batchEvictLocked(0, Tier::DEVICE, 2), 2u);
    }
    task_pool.waitForIdle();
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 2u);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 0u);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::HOST), 2u);
    EXPECT_EQ(watermark_checks, 1u);
    for (const auto& [node, source] : sources) {
        EXPECT_EQ(node->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
        EXPECT_EQ(node->group_set_resources[0].getTopTier(), Tier::HOST);
        EXPECT_FALSE(device_pool_->isAllocated(source));
    }
    task_pool.shutdown();
}

class EvictionQueueTimeoutTest: public BlockTreeEvictorTest, public ::testing::WithParamInterface<bool> {};

TEST_P(EvictionQueueTimeoutTest, BatchTimeoutRollsBackEveryPlannedDescriptorOnce) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    auto host_pool = makePinnedHostPool(2);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    BlockTreeTaskPool task_pool(/*thread_count=*/1, /*queue_size=*/4, "batch_queue_timeout");
    ASSERT_TRUE(task_pool.start());
    auto config = makeEvictorConfig(8);
    if (GetParam()) {
        config.device_host_timeout_ms = 0;
    }
    evictor_ = evictor_runtime_.make(tree_.get(), config, &task_pool);

    std::vector<std::pair<TreeNode*, BlockIdxType>> sources;
    for (int64_t key : {100, 200}) {
        const MultiNodeBlocks blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 1u);
        ASSERT_EQ(blocks.front().size(), 1u);
        auto result = insert({key}, {{makeResource(Tier::DEVICE, blocks.front().front())}});
        ASSERT_NE(insertedNode(result), nullptr);
        sources.emplace_back(insertedNode(result), blocks.front().front());
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    }

    std::promise<void> worker_ready;
    std::promise<void> release_worker;
    auto               ready_future   = worker_ready.get_future();
    auto               release_future = release_worker.get_future();
    ASSERT_TRUE(task_pool.submit(BlockTreeTaskClass::BACKGROUND, [&] {
        worker_ready.set_value();
        release_future.wait();
    }));
    if (ready_future.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
        release_worker.set_value();
        task_pool.shutdown();
        FAIL() << "blocking task did not occupy the business worker";
    }

    size_t watermark_checks            = 0;
    evictor_->schedule_capacity_check_ = [&] { ++watermark_checks; };
    auto       profile   = AsyncProfileSession::start();
    const bool submitted               = evictor_->batchEvictLocked(
        /*group_set_id=*/0, Tier::DEVICE, /*max_victim_count=*/2);
    bool deadline_rewound = false;
    {
        std::lock_guard<std::mutex> lock(task_pool.lifecycle_mutex_);
        if (GetParam()) {
            deadline_rewound = task_pool.background_queue_.empty() && task_pool.completion_queue_.size() == 1;
        } else if (task_pool.background_queue_.size() == 1) {
            task_pool.background_queue_.front().deadline =
                std::chrono::steady_clock::now() - std::chrono::milliseconds(1);
            deadline_rewound = true;
        }
    }
    release_worker.set_value();
    task_pool.waitForIdle();

    ASSERT_TRUE(submitted);
    ASSERT_TRUE(deadline_rewound);
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedBatchCount(), 0u);
    EXPECT_EQ(evictor_->candidateCount(/*group_set_id=*/0, Tier::DEVICE), 2u);
    EXPECT_EQ(host_pool->freeBlocksNum(), 2u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::FROZEN), 0u);
    EXPECT_EQ(device_pool_->referencedBlocksNum(BlockTreeRefType::FROZEN), 0u);
    EXPECT_EQ(watermark_checks, 0u);
    EXPECT_TRUE(evictor_->group_contexts_[0].pending_timings.empty());
    for (const auto& [node, source] : sources) {
        const GroupSetResource& resource = node->group_set_resources[0];
        EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
        EXPECT_EQ(resource.device_blocks, (std::vector<BlockIdxType>{source}));
        EXPECT_TRUE(device_pool_->isAllocated(source));
    }
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        for (const auto& [_, pending] : evictor_->pending_release_counts_) {
            EXPECT_EQ(pending, 0u);
        }
    }
    task_pool.shutdown();
    evictor_runtime_.metrics_reporter_.flushStageMetrics();
    auto*                 metrics = evictor_runtime_.metricsReporter()->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    kmonitor::MetricsTags tags("operation", "evict");
    tags.AddTag("source_tier", "DEVICE");
    tags.AddTag("target_tier", "HOST");
    tags.AddTag("stage", "business_queue_wait");
    tags.AddTag("scope", "business_task");
    tags.AddTag("success", "false");
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 1);
    tags.AddTag("success", "true");
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 0);
    const auto events = profile->finish();
    EXPECT_EQ(std::count_if(events.begin(),
                            events.end(),
                            [](const auto& event) { return event.record.stage == "business_queue_wait"; }),
              1);
}

INSTANTIATE_TEST_SUITE_P(AdmissionAndQueueExpiry, EvictionQueueTimeoutTest, ::testing::Bool());

TEST_F(BlockTreeEvictorTest, WatermarkReservesOnlyTheRemainingPendingBudget) {
    auto host_pool = makePinnedHostPool(2);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    BlockTreeTaskPool task_pool(1, 4, "remaining_pending_budget");
    ASSERT_TRUE(task_pool.start());
    evictor_          = evictor_runtime_.make(tree_.get(), &task_pool);
    const auto blocks = allocateDeviceBlocksForTest(*group_, 2, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 2u);
    for (size_t i = 0; i < blocks.size(); ++i) {
        insert({static_cast<CacheKeyType>(i + 1)}, {{makeResource(Tier::DEVICE, blocks[i].front())}});
    }
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        auto&                       strategy = *evictor_->watermarkStrategy(Tier::DEVICE);
        strategy.limits_.max_pending_bytes   = std::numeric_limits<size_t>::max();
        const auto initial                   = strategy.limits_.max_pending_bytes - group_->evictionBlockBytes();
        strategy.pending_bytes_              = initial;
        const auto batch                     = chooseTransferVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, 2);
        ASSERT_EQ(batch.descriptors.size(), 2u);
        EXPECT_THROW(evictor_->updatePendingRelease(batch.descriptors, true), std::exception);
        EXPECT_EQ(strategy.pending_bytes_, initial);
        EXPECT_EQ(strategy.watermark_rounds_[0].pending_count, 0u);
        EXPECT_TRUE(evictor_->group_contexts_[0].pending_timings.empty());
        EXPECT_TRUE(evictor_->pending_release_counts_.empty());
        EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 2u);
        EXPECT_EQ(host_pool->freeBlocksNum(), 2u);
        EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
        EXPECT_EQ(evictor_runtime_.transferEngine()->submittedBatchCount(), 0u);
        evictor_runtime_.transferEngine()->enqueue(true);
        bool waiting_for_budget = false;
        evictor_->scheduleWatermarkGroupLocked(0, Tier::DEVICE, TierWatermark{0.0, 0.01}, waiting_for_budget);
        EXPECT_EQ(strategy.pending_bytes_, strategy.limits_.max_pending_bytes);
        EXPECT_EQ(strategy.watermark_rounds_[0].pending_count, 1u);
        EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 1u);
    }
    task_pool.waitForIdle();
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 1u);
    EXPECT_EQ(device_pool_->usedBlocksNum(), 1u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::CACHE), 1u);
}

TEST_F(BlockTreeEvictorTest, BatchTargetExhaustionLeavesEntirePlannedBatchUnchanged) {
    auto host_pool = makePinnedHostPool(2);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    const auto held_target = host_pool->malloc();
    ASSERT_TRUE(held_target.has_value());
    host_pool->incTreeRef(*held_target, BlockTreeRefType::LOAD);
    BlockTreeTaskPool task_pool(/*thread_count=*/1, /*queue_size=*/4, "batch_target_exhaustion");
    ASSERT_TRUE(task_pool.start());
    evictor_ = evictor_runtime_.make(tree_.get(), &task_pool);

    std::vector<std::pair<TreeNode*, BlockIdxType>> sources;
    for (int64_t key : {100, 200}) {
        const MultiNodeBlocks blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 1u);
        ASSERT_EQ(blocks.front().size(), 1u);
        auto result = insert({key}, {{makeResource(Tier::DEVICE, blocks.front().front())}});
        ASSERT_NE(insertedNode(result), nullptr);
        sources.emplace_back(insertedNode(result), blocks.front().front());
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    }

    size_t watermark_checks            = 0;
    evictor_->schedule_capacity_check_ = [&] { ++watermark_checks; };
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        EXPECT_EQ(evictor_->batchEvictLocked(0, Tier::DEVICE, 2), 0u);
    }
    task_pool.waitForIdle();

    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedBatchCount(), 0u);
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 0u);
    EXPECT_EQ(evictor_->candidateCount(/*group_set_id=*/0, Tier::DEVICE), 2u);
    EXPECT_EQ(host_pool->freeBlocksNum(), 1u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    EXPECT_EQ(watermark_checks, 0u);
    for (const auto& [node, source] : sources) {
        const GroupSetResource& resource = node->group_set_resources[0];
        EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
        EXPECT_EQ(resource.device_blocks, (std::vector<BlockIdxType>{source}));
        EXPECT_TRUE(device_pool_->isAllocated(source));
    }
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        for (const auto& [_, pending] : evictor_->pending_release_counts_) {
            EXPECT_EQ(pending, 0u);
        }
    }

    host_pool->decTreeRef(*held_target, BlockTreeRefType::LOAD);
    evictor_runtime_.transferEngine()->enqueue(true);
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        EXPECT_EQ(evictor_->batchEvictLocked(0, Tier::DEVICE, 2), 2u);
    }
    task_pool.waitForIdle();
    EXPECT_EQ(evictor_runtime_.transferEngine()->submittedDescriptorCount(), 2u);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 0u);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::HOST), 2u);
    EXPECT_EQ(watermark_checks, 1u);
    for (const auto& [node, source] : sources) {
        EXPECT_EQ(node->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
        EXPECT_EQ(node->group_set_resources[0].getTopTier(), Tier::HOST);
        EXPECT_FALSE(device_pool_->isAllocated(source));
    }
    task_pool.shutdown();
}

TEST_F(BlockTreeEvictorTest, DeviceWatermarkUsesMaximumDeficitAcrossMemberPools) {
    auto narrow_pool = makeTestDevicePool(10, "watermark_member_narrow");
    auto wide_pool   = makeTestDevicePool(20, "watermark_member_wide");
    ASSERT_NE(narrow_pool, nullptr);
    ASSERT_NE(wide_pool, nullptr);

    auto policy = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto topology =
        block_transfer_engine_test::makeTestTopology({block_transfer_engine_test::makeTestGroupBase(policy, {0}, 16),
                                                      block_transfer_engine_test::makeTestGroupBase(policy, {1}, 16)});
    group_ = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{narrow_pool, wide_pool}, nullptr, nullptr);
    group_->initialize(0, topology, topology->groupTags(), {}, 0);
    groups_  = {group_};
    tree_    = std::make_unique<BlockTree>(groups_);
    evictor_ = evictor_runtime_.make(tree_.get());

    const auto narrow_blocks = narrow_pool->malloc(8);
    const auto wide_blocks   = wide_pool->malloc(15);
    ASSERT_TRUE(narrow_blocks.has_value());
    ASSERT_TRUE(wide_blocks.has_value());
    narrow_pool->incRef(*narrow_blocks);
    wide_pool->incRef(*wide_blocks);

    const TierWatermark watermark{/*low_ratio=*/0.50, /*high_ratio=*/0.80};
    auto&               watermark_strategy = *evictor_->watermarkStrategy(Tier::DEVICE);
    ASSERT_TRUE(watermark_strategy.startWatermark(0, watermark));
    EXPECT_EQ(watermark_strategy.computeWatermarkEvictCount(*group_, evictor_->pending_release_counts_), 5u);

    narrow_pool->decRef(*narrow_blocks);
    wide_pool->decRef(*wide_blocks);
}

TEST(BlockTreeEvictorCascadeTest, NonLeafDropCascadeFollowsGroupPriority) {
    auto               groups = makeCascadeGroups();
    BlockTree          tree(groups);
    TestEvictorRuntime runtime;
    auto               evictor_holder = runtime.make(&tree);
    BlockTreeEvictor&  evictor        = *evictor_holder;

    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(groups.size()));
    for (auto& node_resources : resources) {
        for (size_t group_set_id = 0; group_set_id < groups.size(); ++group_set_id) {
            const BlockIdxType block = allocateBlockForTest(*groups[group_set_id], Tier::HOST, BlockTreeRefType::CACHE);
            ASSERT_FALSE(isNullBlockIdx(block));
            node_resources[group_set_id] = makeResource(Tier::HOST, block);
        }
    }
    auto path = tree.insertNode({100, 200}, resources, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(groups, resources);
    ASSERT_EQ(path.inserted_nodes.size(), 2u);
    TreeNode*  non_leaf  = path.inserted_nodes.front();
    const auto full_drop = BlockTreeEvictorTestPeer::createDropTask(evictor, non_leaf, /*group_set_id=*/0, Tier::HOST);
    EXPECT_EQ(cascadeGroupSetIds(full_drop), (std::vector<size_t>{1, 2}));
    ASSERT_EQ(full_drop.dependent_prune_descs.size(), 3u);
    for (const auto* node : path.inserted_nodes) {
        for (const auto& resource : node->group_set_resources) {
            EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
        }
    }
    for (const auto& desc : full_drop.dependent_prune_descs) {
        EXPECT_EQ(desc.node, path.inserted_nodes.back());
        EXPECT_EQ(desc.source_tier, Tier::HOST);
        EXPECT_EQ(desc.target_tier, Tier::NONE);
        EXPECT_EQ(desc.source_blocks, resources[1][desc.group_set_id].getBlocks(Tier::HOST));
    }
    EXPECT_EQ(
        cascadeGroupSetIds(BlockTreeEvictorTestPeer::createDropTask(evictor, non_leaf, /*group_set_id=*/1, Tier::HOST)),
        (std::vector<size_t>{2}));
    EXPECT_TRUE(
        cascadeGroupSetIds(BlockTreeEvictorTestPeer::createDropTask(evictor, non_leaf, /*group_set_id=*/2, Tier::HOST))
            .empty());
}

TEST(BlockTreeEvictorCascadeTest, LeafDropCascadeSelectsAllOtherGroups) {
    auto               groups = makeCascadeGroups();
    BlockTree          tree(groups);
    TestEvictorRuntime runtime;
    auto               evictor_holder = runtime.make(&tree);
    BlockTreeEvictor&  evictor        = *evictor_holder;

    std::vector<GroupSetResource> resources(groups.size());
    for (size_t group_set_id = 0; group_set_id < groups.size(); ++group_set_id) {
        const BlockIdxType block = allocateBlockForTest(*groups[group_set_id], Tier::HOST, BlockTreeRefType::CACHE);
        ASSERT_FALSE(isNullBlockIdx(block));
        resources[group_set_id] = makeResource(Tier::HOST, block);
    }
    auto inserted = tree.insertNode({100}, {resources}, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(groups, {resources});

    ASSERT_NE(insertedNode(inserted), nullptr);
    TreeNode* const leaf      = insertedNode(inserted);
    const auto      full_drop = BlockTreeEvictorTestPeer::createDropTask(evictor, leaf, /*group_set_id=*/0, Tier::HOST);
    EXPECT_EQ(cascadeGroupSetIds(full_drop), (std::vector<size_t>{1, 2}));
    EXPECT_TRUE(full_drop.dependent_prune_descs.empty());

    const auto cascade_to_full =
        BlockTreeEvictorTestPeer::createDropTask(evictor, leaf, /*group_set_id=*/1, Tier::HOST);
    EXPECT_TRUE(cascade_to_full.hasFullPrune());
    EXPECT_EQ(cascade_to_full.primary_desc.group_set_id, 1u);
    EXPECT_EQ(cascadeGroupSetIds(cascade_to_full), (std::vector<size_t>{0, 2}));
    EXPECT_TRUE(cascade_to_full.dependent_prune_descs.empty());
}

TEST(BlockTreeEvictorCascadeTest, DirectFullPruneRemovesSingleTierResourcesFromClosureRoot) {
    auto               groups = makeCascadeGroups();
    BlockTree          tree(groups);
    TestEvictorRuntime runtime;
    auto               evictor_holder      = runtime.make(&tree);
    BlockTreeEvictor&  evictor             = *evictor_holder;
    TreeNode* const    leaf                = insertCascadeLeafWithDeviceLinear(tree, groups);
    const BlockIdxType linear_device_block = leaf->group_set_resources[2].device_blocks.front();
    const BlockIdxType full_host_block     = leaf->group_set_resources[0].host_block;
    const BlockIdxType swa_host_block      = leaf->group_set_resources[1].host_block;
    for (const auto& resource : leaf->group_set_resources) {
        ASSERT_TRUE(resource.isValidSteadyState());
        ASSERT_EQ(resource.servingTierCount(), 1u);
    }

    const auto task = BlockTreeEvictorTestPeer::createDropTask(evictor, leaf, /*group_set_id=*/0, Tier::HOST);

    EXPECT_TRUE(task.hasFullPrune());
    EXPECT_EQ(task.primary_desc.group_set_id, 0u);
    EXPECT_EQ(cascadeGroupSetIds(task), (std::vector<size_t>{1}));
    ASSERT_EQ(task.dependent_prune_descs.size(), 1u);
    const auto linear_desc =
        std::find_if(task.dependent_prune_descs.begin(),
                     task.dependent_prune_descs.end(),
                     [leaf](const TransferDescriptor& desc) { return desc.node == leaf && desc.group_set_id == 2; });
    ASSERT_NE(linear_desc, task.dependent_prune_descs.end());
    EXPECT_EQ(linear_desc->source_tier, Tier::DEVICE);
    EXPECT_EQ(linear_desc->target_tier, Tier::NONE);
    EXPECT_EQ(linear_desc->source_blocks, (BlockIndicesType{linear_device_block}));

    BlockTreeEvictorTestPeer::runDropTask(evictor, leaf, /*group_set_id=*/0, Tier::HOST);
    EXPECT_TRUE(tree.findNode({100}).empty());
    EXPECT_FALSE(groups[2]->devicePools().front()->isAllocated(linear_device_block));
    EXPECT_FALSE(groups[0]->hostPool()->isAllocated(full_host_block));
    EXPECT_FALSE(groups[1]->hostPool()->isAllocated(swa_host_block));
}

TEST(BlockTreeEvictorCascadeTest, CascadedFullPruneRemovesSingleTierResourcesFromClosureRoot) {
    auto               groups = makeCascadeGroups();
    BlockTree          tree(groups);
    TestEvictorRuntime runtime;
    auto               evictor_holder      = runtime.make(&tree);
    BlockTreeEvictor&  evictor             = *evictor_holder;
    TreeNode* const    leaf                = insertCascadeLeafWithDeviceLinear(tree, groups);
    const BlockIdxType linear_device_block = leaf->group_set_resources[2].device_blocks.front();
    const BlockIdxType full_host_block     = leaf->group_set_resources[0].host_block;
    const BlockIdxType swa_host_block      = leaf->group_set_resources[1].host_block;
    for (const auto& resource : leaf->group_set_resources) {
        ASSERT_TRUE(resource.isValidSteadyState());
        ASSERT_EQ(resource.servingTierCount(), 1u);
    }

    const auto task = BlockTreeEvictorTestPeer::createDropTask(evictor, leaf, /*group_set_id=*/1, Tier::HOST);

    EXPECT_TRUE(task.hasFullPrune());
    EXPECT_EQ(task.primary_desc.group_set_id, 1u);
    EXPECT_EQ(cascadeGroupSetIds(task), (std::vector<size_t>{0}));
    ASSERT_EQ(task.dependent_prune_descs.size(), 1u);
    const auto linear_desc =
        std::find_if(task.dependent_prune_descs.begin(),
                     task.dependent_prune_descs.end(),
                     [leaf](const TransferDescriptor& desc) { return desc.node == leaf && desc.group_set_id == 2; });
    ASSERT_NE(linear_desc, task.dependent_prune_descs.end());
    EXPECT_EQ(linear_desc->source_tier, Tier::DEVICE);
    EXPECT_EQ(linear_desc->target_tier, Tier::NONE);
    EXPECT_EQ(linear_desc->source_blocks, (BlockIndicesType{linear_device_block}));

    BlockTreeEvictorTestPeer::runDropTask(evictor, leaf, /*group_set_id=*/1, Tier::HOST);
    EXPECT_TRUE(tree.findNode({100}).empty());
    EXPECT_FALSE(groups[2]->devicePools().front()->isAllocated(linear_device_block));
    EXPECT_FALSE(groups[0]->hostPool()->isAllocated(full_host_block));
    EXPECT_FALSE(groups[1]->hostPool()->isAllocated(swa_host_block));
}

class BlockTreeEvictorAncestorScanTest: public ::testing::TestWithParam<std::tuple<Tier, bool>> {};

TEST_P(BlockTreeEvictorAncestorScanTest, SequentialLeafDropsHaveLinearValidationCost) {
    const auto [tier, gapped_windows] = GetParam();
    for (const bool mixed_groups : {false, true}) {
        for (const size_t depth : {64u, 128u}) {
            SCOPED_TRACE(mixed_groups);
            SCOPED_TRACE(depth);
            auto full_pool   = makeTestDevicePool(depth, "scan_full");
            auto swa_pool    = makeTestDevicePool(depth, "scan_swa");
            auto linear_pool = makeTestDevicePool(depth, "scan_linear");
            ASSERT_NE(full_pool, nullptr);
            ASSERT_NE(swa_pool, nullptr);
            ASSERT_NE(linear_pool, nullptr);
            auto full =
                std::make_shared<CountingMatchGroupSet<FullGroupSet>>(std::vector<DeviceBlockPoolPtr>{full_pool},
                                                                      makePinnedHostPool(depth),
                                                                      makeTestDiskPool(depth, "scan_full"));
            auto swa = std::make_shared<CountingMatchGroupSet<SWAGroupSet>>(2,
                                                                            1,
                                                                            std::vector<DeviceBlockPoolPtr>{swa_pool},
                                                                            makePinnedHostPool(depth),
                                                                            makeTestDiskPool(depth, "scan_swa"));
            auto linear =
                std::make_shared<CountingMatchGroupSet<LinearGroupSet>>(std::vector<DeviceBlockPoolPtr>{linear_pool},
                                                                        makePinnedHostPool(depth),
                                                                        makeTestDiskPool(depth, "scan_linear"));
            std::vector<GroupSetPtr> groups{full};
            if (mixed_groups) {
                groups                         = {full, swa, linear};
                auto swa_policy                = defaultCacheGroupPolicy(CacheGroupType::SWA);
                swa_policy.sliding_window_size = 2;
                initializeGroups(groups,
                                 {full_pool, swa_pool, linear_pool},
                                 {block_transfer_engine_test::makeTestGroupBase(
                                      defaultCacheGroupPolicy(CacheGroupType::FULL), {0}, 16),
                                  block_transfer_engine_test::makeTestGroupBase(swa_policy, {0}, 16),
                                  block_transfer_engine_test::makeTestGroupBase(
                                      defaultCacheGroupPolicy(CacheGroupType::LINEAR), {0}, 16)});
            } else {
                initializeFullGroup(full, full_pool);
            }
            BlockTree                                  tree(groups);
            TestEvictorRuntime                         runtime;
            auto                                       evict_config = makeEvictorConfig(8);
            evict_config.enable_host_cache                          = tier >= Tier::HOST;
            evict_config.enable_disk_cache                          = tier == Tier::DISK;
            auto                                       evictor      = runtime.make(&tree, evict_config, nullptr);
            CacheKeysType                              keys;
            std::vector<std::vector<GroupSetResource>> resources(depth, std::vector<GroupSetResource>(groups.size()));
            std::vector<MultiNodeBlocks>               device_blocks(groups.size());
            for (size_t g = 0; g < groups.size(); ++g) {
                if (tier == Tier::DEVICE) {
                    device_blocks[g] = allocateDeviceBlocksForTest(*groups[g], depth, BlockTreeRefType::CACHE);
                    ASSERT_EQ(device_blocks[g].size(), depth);
                }
                for (size_t i = 0; i < depth; ++i) {
                    if (gapped_windows && ((g == 1 && i % 4 == 0) || (g == 2 && i % 4 == 2))) {
                        continue;
                    }
                    const auto block = tier == Tier::DEVICE ?
                                           device_blocks[g][i][0] :
                                           allocateBlockForTest(*groups[g], tier, BlockTreeRefType::CACHE);
                    ASSERT_FALSE(isNullBlockIdx(block));
                    resources[i][g] = makeResource(tier, block);
                }
            }
            for (size_t i = 0; i < depth; ++i) {
                keys.push_back(i + 1);
            }
            auto inserted = tree.insertNode(keys, resources, false, false);
            ASSERT_EQ(inserted.inserted_nodes.size(), depth);
            releaseLowerTierSeedRefs(groups, resources);
            for (size_t g = 0; g < groups.size(); ++g) {
                if (tier == Tier::DEVICE) {
                    unreferenceDeviceBlocksForTest(*groups[g], device_blocks[g], BlockTreeRefType::CACHE);
                }
            }
            evictor->onInserted(inserted);
            if (tier == Tier::DEVICE) {
                EXPECT_EQ(evictor->batchDropLocked(0, Tier::DEVICE, depth, full_pool->freeBlocksNum(), 0).freed, depth);
            } else {
                EXPECT_EQ(
                    evictor->batchDropLocked(0, tier, depth, full->hostOrDiskPool(tier)->freeBlocksNum(), std::nullopt)
                        .freed,
                    depth);
            }
            EXPECT_EQ(tree.size(), 0u);
            EXPECT_LE(full->validation_calls + swa->validation_calls + linear->validation_calls, depth * groups.size());
        }
    }
}

INSTANTIATE_TEST_SUITE_P(AllTiers,
                         BlockTreeEvictorAncestorScanTest,
                         ::testing::Combine(::testing::Values(Tier::DEVICE, Tier::HOST, Tier::DISK),
                                            ::testing::Bool()));

TEST(BlockTreeEvictorCascadeTest, InteriorSwaDropInvalidatesAncestorMatches) {
    for (const bool same_pass : {false, true}) {
        SCOPED_TRACE(same_pass);
        const auto                                 groups = makeCascadeGroups();
        BlockTree                                  tree(groups);
        TestEvictorRuntime                         runtime;
        auto                                       evict_config = makeEvictorConfig(8);
        evict_config.enable_disk_cache                          = false;
        auto                                       evictor      = runtime.make(&tree, evict_config, nullptr);
        std::vector<std::vector<GroupSetResource>> resources(4, std::vector<GroupSetResource>(groups.size()));
        for (auto& node_resources : resources) {
            for (size_t g = 0; g < groups.size(); ++g) {
                const auto block = allocateBlockForTest(*groups[g], Tier::HOST, BlockTreeRefType::CACHE);
                ASSERT_FALSE(isNullBlockIdx(block));
                node_resources[g] = makeResource(Tier::HOST, block);
            }
        }
        auto inserted = tree.insertNode({100, 200, 300, 400}, resources, false, false);
        ASSERT_EQ(inserted.inserted_nodes.size(), 4u);
        releaseLowerTierSeedRefs(groups, resources);
        evictor->onInserted(inserted);
        BlockTreeEvictor::DropBatchContext context;
        const auto                         drop_leaf = [&](size_t expected_blocks) {
            if (same_pass) {
                auto task = evictor->chooseDropTask(
                    0, Tier::HOST, context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr);
                if (!task) {
                    return false;
                }
                evictor->runDropTask(std::move(*task), &context);
                return true;
            }
            return evictor->batchDropLocked(0, Tier::HOST, 1, groups[0]->hostPool()->freeBlocksNum(), std::nullopt)
                       .freed
                   == expected_blocks;
        };
        ASSERT_TRUE(drop_leaf(1));
        ASSERT_EQ(tree.size(), 3u);
        BlockTreeEvictorTestPeer::runDropTask(
            *evictor, inserted.inserted_nodes[1], 1, Tier::HOST, same_pass ? &context : nullptr);
        ASSERT_EQ(tree.size(), 3u);
        ASSERT_TRUE(inserted.inserted_nodes[1]->group_set_resources[1].is_empty());
        ASSERT_TRUE(drop_leaf(2));
        const auto remaining = tree.findNode({100, 200, 300, 400});
        ASSERT_EQ(remaining.size(), 1u);
        EXPECT_EQ(remaining.front(), inserted.inserted_nodes.front());
        EXPECT_EQ(tree.size(), 1u);
        for (const auto& group : groups) {
            EXPECT_EQ(group->hostPool()->usedBlocksNum(), 1u);
        }
    }
}

TEST(BlockTreeEvictorCascadeTest, StopsAtLogicallyMatchableParent) {
    auto device_pool = makeTestDevicePool(1, "upward_cascade_matchable_device");
    auto host_pool   = makePinnedHostPool(2);
    auto disk_pool   = makeTestDiskPool(2, "upward_cascade_matchable_disk");
    ASSERT_NE(device_pool, nullptr);
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    auto group = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, host_pool, disk_pool);
    initializeFullGroup(group, device_pool);
    std::vector<GroupSetPtr> groups = {group};
    BlockTree                tree(groups);
    TestEvictorRuntime       runtime;
    auto                     evictor = runtime.make(&tree);

    const BlockIdxType parent_block = allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::CACHE);
    const BlockIdxType leaf_block   = allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(parent_block));
    ASSERT_FALSE(isNullBlockIdx(leaf_block));
    const std::vector<std::vector<GroupSetResource>> resources = {
        {makeResource(Tier::HOST, parent_block)},
        {makeResource(Tier::HOST, leaf_block)},
    };
    auto inserted = tree.insertNode({100, 200}, resources, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(groups, resources);
    evictor->onInserted(inserted);
    ASSERT_EQ(inserted.inserted_nodes.size(), 2u);

    const EvictionDropTask task = BlockTreeEvictorTestPeer::createDropTask(
        *evictor, inserted.inserted_nodes.back(), /*group_set_id=*/0, Tier::HOST);

    EXPECT_TRUE(task.cascade_descs.empty());
}

TEST(BlockTreeEvictorCascadeTest, StopsAtParentWithAnotherEmptyChild) {
    auto host_pool = makePinnedHostPool(3);
    auto disk_pool = makeTestDiskPool(3, "upward_cascade_branch_disk");
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    auto group = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{}, host_pool, disk_pool);
    initializeFullGroup(group, nullptr);
    std::vector<GroupSetPtr> groups = {group};
    BlockTree                tree(groups);
    TestEvictorRuntime       runtime;
    auto                     evictor = runtime.make(&tree);

    const BlockIdxType parent_block = allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::CACHE);
    const BlockIdxType leaf_block   = allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(parent_block));
    ASSERT_FALSE(isNullBlockIdx(leaf_block));
    const std::vector<std::vector<GroupSetResource>> leaf_resources = {
        {GroupSetResource{}},
        {makeResource(Tier::HOST, parent_block)},
        {makeResource(Tier::HOST, leaf_block)},
    };
    auto inserted = tree.insertNode({100, 200, 300}, leaf_resources, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(groups, leaf_resources);
    ASSERT_EQ(inserted.inserted_nodes.size(), 3u);

    group->referenceBlocks(MultiNodeResource{0, Tier::HOST, {{nullptr, {parent_block}}}}, BlockTreeRefType::CACHE);
    const std::vector<std::vector<GroupSetResource>> sibling_resources = {
        {GroupSetResource{}},
        {makeResource(Tier::HOST, parent_block)},
        {GroupSetResource{}},
    };
    auto sibling = tree.insertNode({100, 200, 400}, sibling_resources, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(groups, sibling_resources);
    ASSERT_EQ(sibling.inserted_nodes.size(), 1u);

    const EvictionDropTask task = BlockTreeEvictorTestPeer::createDropTask(
        *evictor, inserted.inserted_nodes.back(), /*group_set_id=*/0, Tier::HOST);

    EXPECT_TRUE(task.cascade_descs.empty());
}

TEST(BlockTreeEvictorCascadeTest, EvictionPrepareLeavesAncestorUnchanged) {
    auto device_pool = makeTestDevicePool(1, "upward_cascade_exhausted_device");
    auto host_pool   = makePinnedHostPool(2);
    auto disk_pool   = makeTestDiskPool(1, "upward_cascade_exhausted_disk");
    ASSERT_NE(device_pool, nullptr);
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    auto group = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, host_pool, disk_pool);
    initializeFullGroup(group, device_pool);
    std::vector<GroupSetPtr> groups = {group};
    BlockTree                tree(groups);
    TestEvictorRuntime       runtime;
    auto                     evictor = runtime.make(&tree);

    const BlockIdxType parent_block = allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::CACHE);
    const BlockIdxType leaf_block   = allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(parent_block));
    ASSERT_FALSE(isNullBlockIdx(leaf_block));
    const std::vector<std::vector<GroupSetResource>> resources = {
        {GroupSetResource{}},
        {makeResource(Tier::HOST, parent_block)},
        {makeResource(Tier::HOST, leaf_block)},
    };
    auto inserted = tree.insertNode({100, 200, 300}, resources, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(groups, resources);
    evictor->onInserted(inserted);

    auto task = prepareTransferForTest(*evictor, 0, Tier::HOST);
    ASSERT_TRUE(task.has_value());
    EXPECT_EQ(inserted.inserted_nodes[1]->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(inserted.inserted_nodes[1]->group_set_resources[0].host_block, parent_block);

    evictor->rollbackTransferLocked(task->descriptors());
}

TEST(BlockTreeEvictorCascadeTest, ForceDropRemovesUnmatchableParentChain) {
    auto device_pool = makeTestDevicePool(1, "upward_cascade_drop_device");
    auto host_pool   = makePinnedHostPool(2);
    ASSERT_NE(device_pool, nullptr);
    ASSERT_NE(host_pool, nullptr);
    auto group = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, host_pool, nullptr);
    initializeFullGroup(group, device_pool);
    std::vector<GroupSetPtr> groups = {group};
    BlockTree                tree(groups);
    TestEvictorRuntime       runtime;
    auto                     evict_config = makeEvictorConfig(8);
    evict_config.enable_device_cache      = false;
    evict_config.enable_host_cache        = false;
    evict_config.enable_disk_cache        = false;
    auto evictor                          = runtime.make(&tree, evict_config, nullptr);

    const BlockIdxType parent_block = allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::CACHE);
    const BlockIdxType leaf_block   = allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(parent_block));
    ASSERT_FALSE(isNullBlockIdx(leaf_block));
    const std::vector<std::vector<GroupSetResource>> resources = {
        {GroupSetResource{}},
        {makeResource(Tier::HOST, parent_block)},
        {makeResource(Tier::HOST, leaf_block)},
    };
    auto inserted = tree.insertNode({100, 200, 300}, resources, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(groups, resources);
    evictor->onInserted(inserted);

    auto host_task = chooseDropTaskForTest(*evictor, /*group_set_id=*/0, Tier::HOST);
    ASSERT_TRUE(host_task.has_value());
    evictor->runDropTask(std::move(*host_task));
    EXPECT_EQ(tree.size(), 0u);
    EXPECT_EQ(host_pool->freeBlocksNum(), 2u);
}

TEST(BlockTreeEvictorCascadeTest, PruneCascadesAncestorResourcesFromTheirActualTiers) {
    auto host_pool = makePinnedHostPool(1);
    auto disk_pool = makeTestDiskPool(1, "upward_cascade_mixed_tier_prune");
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    auto group = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{}, host_pool, disk_pool);
    initializeFullGroup(group, nullptr);
    std::vector<GroupSetPtr> groups = {group};
    BlockTree                tree(groups);
    TestEvictorRuntime       runtime;
    auto                     evictor = runtime.make(&tree);

    const BlockIdxType parent_block = allocateBlockForTest(*group, Tier::DISK, BlockTreeRefType::CACHE);
    const BlockIdxType leaf_block   = allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(parent_block));
    ASSERT_FALSE(isNullBlockIdx(leaf_block));
    const std::vector<std::vector<GroupSetResource>> resources = {
        {GroupSetResource{}},
        {makeResource(Tier::DISK, parent_block)},
        {makeResource(Tier::HOST, leaf_block)},
    };
    auto inserted = tree.insertNode({100, 200, 300}, resources, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(groups, resources);
    ASSERT_EQ(inserted.inserted_nodes.size(), 3u);

    const EvictionDropTask task = BlockTreeEvictorTestPeer::createDropTask(
        *evictor, inserted.inserted_nodes.back(), /*group_set_id=*/0, Tier::HOST);

    ASSERT_EQ(task.cascade_descs.size(), 1u);
    EXPECT_EQ(task.cascade_descs[0].node, inserted.inserted_nodes[1]);
    EXPECT_EQ(task.cascade_descs[0].source_tier, Tier::DISK);
    EXPECT_EQ(task.cascade_descs[0].target_tier, Tier::NONE);

    evictor->onInserted(inserted);
    auto host_task = chooseDropTaskForTest(*evictor, /*group_set_id=*/0, Tier::HOST);
    ASSERT_TRUE(host_task.has_value());
    evictor->runDropTask(std::move(*host_task));
    EXPECT_EQ(tree.size(), 0u);
    EXPECT_EQ(host_pool->freeBlocksNum(), 1u);
    EXPECT_EQ(disk_pool->freeBlocksNum(), 1u);
}

TEST_F(BlockTreeEvictorTest, TierEntryRefreshesLastAccessTime) {
    const std::optional<BlockIdList> allocated = device_pool_->malloc(1);
    ASSERT_TRUE(allocated.has_value());
    ASSERT_EQ(allocated->size(), 1u);
    BlockTreeInsertResult result = insert({100}, {{makeResource(Tier::DEVICE, allocated->front())}});
    TreeNode*             node   = insertedNode(result);
    ASSERT_NE(node, nullptr);

    CandidateMeta& candidate_meta        = node->group_set_resources[0].candidate_meta;
    candidate_meta.tier_enter_time_us    = 0;
    candidate_meta.last_access_time_us   = 0;
    candidate_meta.tier_last_hit_time_us = 123;
    evictor_->onLoaded(node, 0);

    EXPECT_GT(candidate_meta.tier_enter_time_us, 0);
    EXPECT_EQ(candidate_meta.last_access_time_us, candidate_meta.tier_enter_time_us);
    EXPECT_EQ(candidate_meta.tier_last_hit_time_us, 0);
}

TEST_F(BlockTreeEvictorTest, SuspendAndAdmitCandidateTrackTransferState) {
    auto host_pool = makePinnedHostPool(1);
    auto disk_pool = makeTestDiskPool(1, "block_tree_evictor_is_evictable");
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    resetGroup(host_pool, disk_pool);

    const BlockIdxType source = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(source));
    auto result = insert({100}, {{makeResource(Tier::HOST, source)}});
    ASSERT_NE(insertedNode(result), nullptr);

    TreeNode*         node     = insertedNode(result);
    GroupSetResource& resource = node->group_set_resources[0];
    ASSERT_EQ(evictor_->candidateCount(/*group_set_id=*/0, Tier::HOST), 1u);

    resource.transfer_state = GroupSetTransferState::EVICTING;
    evictor_->suspendCandidate(node, /*group_set_id=*/0, Tier::HOST);
    EXPECT_EQ(evictor_->candidateCount(/*group_set_id=*/0, Tier::HOST), 0u);

    resource.transfer_state = GroupSetTransferState::IDLE;
    evictor_->admitCandidate(node, /*group_set_id=*/0, Tier::HOST);
    EXPECT_EQ(evictor_->candidateCount(/*group_set_id=*/0, Tier::HOST), 1u);

    evictor_->suspendCandidate(node, /*group_set_id=*/0, Tier::HOST);
    resource.host_block = NULL_BLOCK_IDX;
    group_->unreferenceBlocks(Tier::HOST, {source}, BlockTreeRefType::CACHE);
}

TEST_F(BlockTreeEvictorTest, ChooseDropVictimRejectsUnsupportedTier) {
    EXPECT_FALSE(chooseDropTaskForTest(*evictor_, 0, Tier::REMOTE).has_value());
    EXPECT_FALSE(chooseDropTaskForTest(*evictor_, 0, Tier::NONE).has_value());
}

TEST_F(BlockTreeEvictorTest, ChooseVictimMetricsCountEmptyCallsAndDrainIntervalDeltas) {
    EXPECT_TRUE(chooseAndReserveVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, 1).descriptors.empty());
    const auto first = evictor_->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(
        first.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false), 1, 0, 0);
    EXPECT_FALSE(first.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, false).observed);
    const auto idle = evictor_->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(
        idle.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false), 0, 0, 0);
    EXPECT_EQ(idle.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false).latency_sum_ns, 0u);
    EXPECT_TRUE(chooseAndReserveVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, 1).descriptors.empty());
    const auto next = evictor_->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(
        next.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false), 1, 0, 0);
}

TEST_F(BlockTreeEvictorTest, ChooseVictimMetricsDisabledReporterPreservesSelection) {
    const auto blocks = device_pool_->malloc(1);
    ASSERT_TRUE(blocks.has_value());
    const auto                    result = insert({100}, {{makeResource(Tier::DEVICE, blocks->front())}});
    BlockTreeCacheMetricsReporter reporter(nullptr);
    std::mutex                    mutex;
    auto                          evict_config = makeEvictorConfig(8);
    evict_config.device_host_timeout_ms        = 1000;
    evict_config.host_to_disk_timeout_ms       = 1000;
    BlockTreeEvictor disabled(tree_.get(), evict_config, nullptr, nullptr, reporter, mutex, [] {});
    disabled.onInserted(result);
    const auto expected = inspectEvictionCandidate(*evictor_, 0, Tier::DEVICE);
    const auto actual   = inspectEvictionCandidate(disabled, 0, Tier::DEVICE);
    ASSERT_TRUE(expected.has_value());
    ASSERT_TRUE(actual.has_value());
    EXPECT_EQ(actual->node, expected->node);
    EXPECT_EQ(actual->source_blocks, expected->source_blocks);
    EXPECT_EQ(actual->target_tier, expected->target_tier);
    for (const auto& counters : disabled.getAndResetEvictionVictimMetrics().buckets) {
        EXPECT_FALSE(counters.observed);
        EXPECT_EQ(counters.calls, 0u);
        EXPECT_EQ(counters.latency_sum_ns, 0u);
        EXPECT_EQ(counters.scanned_candidates, 0u);
    }
}

TEST_F(BlockTreeEvictorTest, LastDeviceTierRecordsOnlyOnDemandSelection) {
    auto evict_config              = makeEvictorConfig(8);
    evict_config.enable_host_cache = false;
    evict_config.enable_disk_cache = false;
    evictor_                       = evictor_runtime_.make(tree_.get(), evict_config, nullptr);
    const auto blocks = device_pool_->malloc(3);
    ASSERT_TRUE(blocks.has_value());
    for (size_t i = 0; i < blocks->size(); ++i) {
        insert({static_cast<CacheKeyType>(100 + i)}, {{makeResource(Tier::DEVICE, (*blocks)[i])}});
    }
    evictor_->scheduleWatermarkEvictions(Tier::DEVICE, TierWatermark{0.001, 0.002});
    EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 1, device_pool_->freeBlocksNum(), 0).freed, 1u);
    EXPECT_EQ(tree_->size(), 2u);
    const auto selection = evictor_->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(
        selection.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, true), 1, 1, 1);
    EXPECT_FALSE(selection.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, true).observed);
}

TEST_F(BlockTreeEvictorTest, ChooseVictimMetricsFrozenSourcesAndFirstRejectionReason) {
    for (const auto tier : {Tier::DEVICE, Tier::HOST}) {
        SCOPED_TRACE(tierName(tier));
        const auto target_tier = tier == Tier::DEVICE ? Tier::HOST : Tier::DISK;
        resetGroup(makePinnedHostPool(1), makeTestDiskPool(1, "selection_metrics_frozen"));
        BlockIdxType source = NULL_BLOCK_IDX;
        if (tier == Tier::DEVICE) {
            const auto blocks = device_pool_->malloc(1);
            ASSERT_TRUE(blocks.has_value());
            source = blocks->front();
        } else {
            source = allocateBlockForTest(*group_, tier, BlockTreeRefType::CACHE);
        }
        ASSERT_FALSE(isNullBlockIdx(source));
        insert({100}, {{makeResource(tier, source)}});
        IBlockPool* pool = tier == Tier::DEVICE ? static_cast<IBlockPool*>(device_pool_.get()) :
                                                  static_cast<IBlockPool*>(group_->hostPool().get());
        pool->freezeBlock(source);
        if (tier == Tier::DEVICE) {
            device_pool_->incRef(source);
            EXPECT_TRUE(chooseAndReserveVictimsForTest(*evictor_, 0, tier, target_tier, 1).descriptors.empty());
            const auto held = evictor_->getAndResetEvictionVictimMetrics();
            expectEvictionVictimCounters(held.at(EvictionVictimTrigger::WATERMARK, tier, CacheGroupType::FULL, false),
                                         1,
                                         0,
                                         1,
                                         {{EvictionCandidateSkipReason::REQUEST_REF, 1}});
            device_pool_->decRef(source);
        }
        EXPECT_TRUE(chooseAndReserveVictimsForTest(*evictor_, 0, tier, target_tier, 1).descriptors.empty());
        const auto frozen = evictor_->getAndResetEvictionVictimMetrics();
        expectEvictionVictimCounters(frozen.at(EvictionVictimTrigger::WATERMARK, tier, CacheGroupType::FULL, false),
                                     1,
                                     0,
                                     1,
                                     {{EvictionCandidateSkipReason::FROZEN, 1}});
        // FROZEN holds remain until pool teardown on main.
        EXPECT_TRUE(pool->isFrozen(source));
        EXPECT_TRUE(pool->isAllocated(source));
    }
}

TEST_F(BlockTreeEvictorTest, ChooseVictimSkipsInvalidCandidate) {
    MultiNodeBlocks device_blocks = allocateDeviceBlocksForTest(*group_, 2, BlockTreeRefType::CACHE);
    ASSERT_EQ(device_blocks.size(), 2u);

    auto      first       = insert({100}, {{makeResource(Tier::DEVICE, device_blocks[0][0])}});
    auto      second      = insert({200}, {{makeResource(Tier::DEVICE, device_blocks[1][0])}});
    TreeNode* first_node  = insertedNode(first);
    TreeNode* second_node = insertedNode(second);
    ASSERT_NE(first_node, nullptr);
    ASSERT_NE(second_node, nullptr);
    unreferenceDeviceBlocksForTest(*group_, device_blocks, BlockTreeRefType::CACHE);

    first_node->group_set_resources[0].transfer_state = GroupSetTransferState::EVICTING;

    const auto batch = chooseAndReserveVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, 1);
    ASSERT_EQ(batch.descriptors.size(), 1u);
    EXPECT_EQ(batch.descriptors.front().node, second_node);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 0u);

    const auto selection = evictor_->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(
        selection.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false),
        1,
        1,
        2,
        {{EvictionCandidateSkipReason::INVALID_CANDIDATE, 1}});

    evictor_->rollbackTransferLocked(batch.descriptors);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 1u);
    first_node->group_set_resources[0].transfer_state = GroupSetTransferState::IDLE;
    first_node->group_set_resources[0].evictFromTier(Tier::DEVICE);
    second_node->group_set_resources[0].evictFromTier(Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*group_, device_blocks, BlockTreeRefType::CACHE);
}

TEST_F(BlockTreeEvictorTest, RunDropTaskDropsSelectedVictim) {
    MultiNodeBlocks device_blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
    ASSERT_EQ(device_blocks.size(), 1u);
    ASSERT_EQ(device_blocks.front().size(), 1u);
    const BlockIdxType source = device_blocks.front().front();

    auto      result = insert({100}, {{makeResource(Tier::DEVICE, source)}});
    TreeNode* node   = insertedNode(result);
    ASSERT_NE(node, nullptr);
    unreferenceDeviceBlocksForTest(*group_, device_blocks, BlockTreeRefType::CACHE);
    ASSERT_EQ(device_pool_->refCount(source), 1u);
    evictor_->schedule_capacity_check_ = [] { ADD_FAILURE() << "drop triggered a watermark check"; };

    auto device_task = chooseDropTaskForTest(*evictor_, /*group_set_id=*/0, Tier::DEVICE);
    ASSERT_TRUE(device_task.has_value());
    evictor_->runDropTask(std::move(*device_task));
    EXPECT_EQ(evictor_runtime_.transferCount(), 0u);
    EXPECT_EQ(evictor_->candidateStats().device_candidates, 0u);
    EXPECT_EQ(tree_->size(), 0u);
    EXPECT_FALSE(device_pool_->isAllocated(source));
    EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
}

TEST_F(BlockTreeEvictorTest, WatermarkAndDropSkipRequestHeldDevice) {
    for (const Tier target_tier : {Tier::HOST, Tier::NONE}) {
        SCOPED_TRACE(tierName(target_tier));
        auto host_pool = target_tier == Tier::HOST ? makePinnedHostPool(1) : nullptr;
        resetGroup(host_pool);
        auto evict_config                = makeEvictorConfig(8);
        evict_config.enable_host_cache   = target_tier == Tier::HOST;
        evict_config.enable_disk_cache   = false;
        evict_config.last_tier_evict_mode = LastTierEvictionMode::WATERMARK;
        evictor_                         = evictor_runtime_.make(tree_.get(), evict_config, nullptr);
        const MultiNodeBlocks blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 1u);
        ASSERT_EQ(blocks.front().size(), 1u);
        const BlockIdxType source = blocks.front().front();
        auto               result = insert({100}, {{makeResource(Tier::DEVICE, source)}});
        ASSERT_NE(insertedNode(result), nullptr);
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
        device_pool_->incRef(source);
        device_pool_->incRef(source);

        if (target_tier == Tier::HOST) {
            EXPECT_EQ(evictor_->batchEvictLocked(0, Tier::DEVICE, 1), 0u);
        } else {
            evictor_->scheduleWatermarkEvictions(Tier::DEVICE, TierWatermark{0.001, 0.002});
        }
        EXPECT_FALSE(chooseDropTaskForTest(*evictor_, 0, Tier::DEVICE).has_value());
        EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 1u);
        EXPECT_EQ(device_pool_->refCount(source), 3u);

        device_pool_->decRef(source);
        if (target_tier == Tier::HOST) {
            EXPECT_EQ(evictor_->batchEvictLocked(0, Tier::DEVICE, 1), 0u);
        } else {
            evictor_->scheduleWatermarkEvictions(Tier::DEVICE, TierWatermark{0.001, 0.002});
        }
        device_pool_->decRef(source);
        if (target_tier == Tier::HOST) {
            const auto victim = inspectEvictionCandidate(*evictor_, 0, Tier::DEVICE);
            ASSERT_TRUE(victim.has_value());
            EXPECT_EQ(victim->node, insertedNode(result));
            EXPECT_EQ(victim->target_tier, Tier::HOST);
            auto device_task = chooseDropTaskForTest(*evictor_, 0, Tier::DEVICE);
            ASSERT_TRUE(device_task.has_value());
            evictor_->runDropTask(std::move(*device_task));
        } else {
            evictor_->scheduleWatermarkEvictions(Tier::DEVICE, TierWatermark{0.001, 0.002});
        }
        EXPECT_FALSE(device_pool_->isAllocated(source));
        EXPECT_EQ(tree_->size(), 0u);
    }
}

TEST_F(BlockTreeEvictorTest, EvictOnDemandRetriesReleasedCandidateOnNextBatch) {
    const auto blocks = allocateDeviceBlocksForTest(*group_, 3, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 3u);
    for (size_t i = 0; i < blocks.size(); ++i) {
        insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
    }
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    const BlockIdxType held_block = blocks[0][0];
    device_pool_->incRef(held_block);

    size_t settled_count = 0;
    ScopedDeviceDropObserver observer(*tree_, *group_, [&](CacheKeyType) {
        EXPECT_EQ(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.isSkippingRejectedPrefix(), settled_count < 2);
        if (++settled_count == 1) {
            device_pool_->decRef(held_block);
        }
    });

    EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 0, device_pool_->freeBlocksNum(), 0).freed, 0u);
    EXPECT_EQ(tree_->size(), 3u);

    // This batch must retain its rejected candidates across individual drops.
    EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 3, device_pool_->freeBlocksNum(), 0).freed, 2u);
    EXPECT_EQ(tree_->size(), 1u);
    EXPECT_TRUE(device_pool_->isAllocated(held_block));
    EXPECT_FALSE(device_pool_->hasRequestRef(held_block));
    EXPECT_FALSE(device_pool_->isAllocated(blocks[1][0]));
    EXPECT_FALSE(device_pool_->isAllocated(blocks[2][0]));
    const auto  first_batch = evictor_->getAndResetEvictionVictimMetrics();
    const auto& first_counters =
        first_batch.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, true);
    expectEvictionVictimCounters(first_counters, 3, 2, 3, {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, 1}});
    EXPECT_EQ(first_counters.candidates_sum, 6u);

    // A new batch must retry the released candidate without any caller-owned cache.
    EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 3, device_pool_->freeBlocksNum(), 0).freed, 1u);
    EXPECT_EQ(tree_->size(), 0u);
    EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
    EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 1, device_pool_->freeBlocksNum(), 0).freed, 0u);
}

TEST_F(BlockTreeEvictorTest, PrefixReclaimVisitsMixedHeldEntriesOnceAndRetriesNextBatch) {
    const auto blocks = allocateDeviceBlocksForTest(*group_, 6, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 6u);
    for (size_t i = 0; i < blocks.size(); ++i) {
        insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
    }
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    for (const size_t i : {0u, 2u, 5u}) {
        device_pool_->incRef(blocks[i][0]);
    }
    size_t settled = 0;
    ScopedDeviceDropObserver observer(*tree_, *group_, [&](CacheKeyType) {
        EXPECT_TRUE(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.isSkippingRejectedPrefix());
        ++settled;
    });
    EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, 9), 3u);
    EXPECT_EQ(settled, 3u);
    EXPECT_EQ(tree_->size(), 3u);
    const auto  metrics  = evictor_->getAndResetEvictionVictimMetrics();
    const auto& counters = metrics.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, true);
    expectEvictionVictimCounters(counters, 4, 3, 6, {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, 3}});
    EXPECT_EQ(counters.candidates_sum, 18u);
    EXPECT_FALSE(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.isSkippingRejectedPrefix());
    observer.reset();
    for (const size_t i : {0u, 2u, 5u}) {
        device_pool_->decRef(blocks[i][0]);
    }
    EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, 9), 3u);
    EXPECT_EQ(tree_->size(), 0u);
    EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
}

TEST_F(BlockTreeEvictorTest, PrefixReclaimClearsCertificateOnExceptionAfterCompletedDrop) {
    const auto blocks = allocateDeviceBlocksForTest(*group_, 3, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 3u);
    for (size_t i = 0; i < blocks.size(); ++i) {
        insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
    }
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    device_pool_->incRef(blocks[0][0]);
    auto&      heap            = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;
    const auto drop_then_throw = [&] {
        BlockTreeEvictor::DropBatchContext context;
        context.rejected_prefix_scope.emplace(heap.rejected_prefix_, context.rejected_candidates);
        auto task =
            evictor_->chooseDropTask(0, Tier::DEVICE, context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr);
        ASSERT_TRUE(task.has_value());
        evictor_->runDropTask(std::move(*task), &context);
        EXPECT_TRUE(heap.isSkippingRejectedPrefix());
        throw std::runtime_error("stop after one completed prefix drop");
    };
    EXPECT_THROW(drop_then_throw(), std::runtime_error);
    EXPECT_FALSE(heap.isSkippingRejectedPrefix());

    EXPECT_EQ(heap.size(), 2u);
    EXPECT_TRUE(tree_->findNode({200}).empty());
    device_pool_->decRef(blocks[0][0]);
    EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, 3), 2u);
    EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
}

TEST_F(BlockTreeEvictorTest, PrefixTerminalSelectionsPreserveLogicalMetricsWithoutRepeatedVisits) {
    const auto blocks = allocateDeviceBlocksForTest(*group_, 2, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 2u);
    std::vector<TreeNode*> nodes;
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto result =
            insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
        nodes.push_back(insertedNode(result));
    }
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    auto& heap = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;
    {
        BlockTreeEvictor::DropBatchContext context;
        context.rejected_candidates.insert(nodes.begin(), nodes.end());
        context.rejected_prefix_scope.emplace(heap.rejected_prefix_, context.rejected_candidates);
        for (size_t i = 0; i < 2; ++i) {
            EXPECT_FALSE(
                evictor_->chooseDropTask(0, Tier::DEVICE, context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr)
                    .has_value());
        }
    }
    const auto  metrics  = evictor_->getAndResetEvictionVictimMetrics();
    const auto& counters = metrics.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, true);
    expectEvictionVictimCounters(counters, 2, 0, 2, {{EvictionCandidateSkipReason::CACHED_REJECTION, 2}});
    EXPECT_EQ(counters.candidates_sum, 4u);
    EXPECT_FALSE(heap.isSkippingRejectedPrefix());
    EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, 2), 2u);
    EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
}

TEST_F(BlockTreeEvictorTest, OtherBatchStartsAtHeapHeadWhilePrefixIsActive) {
    const auto blocks = allocateDeviceBlocksForTest(*group_, 2, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 2u);
    const auto first  = insert({100}, {{makeResource(Tier::DEVICE, blocks[0][0])}});
    const auto second = insert({200}, {{makeResource(Tier::DEVICE, blocks[1][0])}});
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    device_pool_->incRef(blocks[0][0]);

    {
        BlockTreeEvictor::DropBatchContext owning_context;
        BlockTreeEvictor::DropBatchContext other_context;
        owning_context.rejected_prefix_scope.emplace(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.rejected_prefix_,
                                                     owning_context.rejected_candidates);
        const auto task = evictor_->chooseDropTask(
            0, Tier::DEVICE, owning_context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr);
        ASSERT_TRUE(task.has_value());
        EXPECT_EQ(task->primary_desc.node, insertedNode(second));
        ASSERT_EQ(owning_context.rejected_candidates.count(insertedNode(first)), 1u);
        device_pool_->decRef(blocks[0][0]);
        ASSERT_TRUE(device_pool_->canReclaimCacheBlock(blocks[0][0]));

        // A different rejection set must not inherit the outer batch's boundary.
        const auto independent_task = evictor_->chooseDropTask(
            0, Tier::DEVICE, other_context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr);
        ASSERT_TRUE(independent_task);
        EXPECT_EQ(independent_task->primary_desc.node, insertedNode(first));

        const auto scoped_task = evictor_->chooseDropTask(
            0, Tier::DEVICE, owning_context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr);
        ASSERT_TRUE(scoped_task.has_value());
        EXPECT_EQ(scoped_task->primary_desc.node, insertedNode(second));
        EXPECT_EQ(owning_context.rejected_candidates.count(insertedNode(first)), 1u);
    }

    BlockTreeEvictor::DropBatchContext next_context;
    const auto                         next_task =
        evictor_->chooseDropTask(0, Tier::DEVICE, next_context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr);
    ASSERT_TRUE(next_task.has_value());
    EXPECT_EQ(next_task->primary_desc.node, insertedNode(first));
    EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, 2), 2u);
}

TEST_F(BlockTreeEvictorTest, ReclaimShortOrExhaustedBatchesVisitRejectedPrefixOnce) {
    for (const auto& [requested, held] : {std::pair<size_t, size_t>{0, 1}, {1, 1}, {2, 1}, {4, 3}, {4, 2}}) {
        SCOPED_TRACE(requested);
        SCOPED_TRACE(held);
        resetGroup();
        const auto blocks = allocateDeviceBlocksForTest(*group_, 3, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 3u);
        for (size_t i = 0; i < blocks.size(); ++i) {
            insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
        }
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
        for (size_t i = 0; i < held; ++i) {
            device_pool_->incRef(blocks[i][0]);
        }
        size_t settled_count = 0;
        ScopedDeviceDropObserver observer(*tree_, *group_, [this, &settled_count](CacheKeyType) {
            EXPECT_TRUE(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.isSkippingRejectedPrefix());
            ++settled_count;
        });
        const size_t selected = std::min(requested, 3u - held);

        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, requested), selected);
        EXPECT_EQ(settled_count, selected);
        auto& heap = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;

        EXPECT_FALSE(heap.isSkippingRejectedPrefix());
        EXPECT_EQ(heap.size(), 3u - selected);
        const auto   metrics  = evictor_->getAndResetEvictionVictimMetrics();
        const auto&  counters = metrics.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, true);
        const size_t rejected = requested == 0 ? 0 : held;
        if (requested == 0) {
            EXPECT_FALSE(counters.observed);
            EXPECT_EQ(counters.calls, 0u);
            EXPECT_EQ(counters.scanned_candidates, 0u);
        } else {
            const size_t calls = selected + (requested > 3u - held ? 1 : 0);
            expectEvictionVictimCounters(
                counters, calls, selected, selected + held, {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, rejected}});
        }
        EXPECT_EQ(counters.candidates_sum,
                  selected * 3u - (selected > 0 ? selected * (selected - 1) / 2 : 0u)
                      + (requested > 3u - held ? held : 0u));
        observer.reset();
        for (size_t i = 0; i < held; ++i) {
            device_pool_->decRef(blocks[i][0]);
        }

        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, 3), 3u - selected);
        EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
    }
}

TEST_F(BlockTreeEvictorTest, ReclaimPreservesHeldPrefixWhenVictimsExhaustTheBatch) {
    for (const auto policy : {EvictionPolicy::LRU, EvictionPolicy::LFU, EvictionPolicy::FIFO}) {
        SCOPED_TRACE(static_cast<int>(policy));
        for (const size_t eligible : {9u, 12u, 16u}) {
            SCOPED_TRACE(eligible);
            resetGroup();
            evictor_          = evictor_runtime_.make(tree_.get(), makePolicyEvictorConfig(policy), nullptr);
            const auto blocks = allocateDeviceBlocksForTest(*group_, eligible + 2, BlockTreeRefType::CACHE);
            ASSERT_EQ(blocks.size(), eligible + 2);
            for (size_t i = 0; i < blocks.size(); ++i) {
                const auto inserted =
                    insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
                auto* node           = insertedNode(inserted);
                auto& meta           = node->group_set_resources[0].candidate_meta;
                meta.last_access_seq = i + 1;
                meta.admission_seq   = i + 1;
                meta.hit_count       = i + 1;
                evictor_->onMatched(node, 0);
            }
            unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
            device_pool_->incRef(blocks[0][0]);
            device_pool_->incRef(blocks[1][0]);
            const size_t initial_free = device_pool_->freeBlocksNum();
            size_t       settled      = 0;
            ScopedDeviceDropObserver observer(*tree_, *group_, [&](CacheKeyType key) {
                auto& heap = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;
                EXPECT_TRUE(heap.isSkippingRejectedPrefix());
                EXPECT_EQ(heap.size(), eligible + 1 - settled);
                EXPECT_EQ(device_pool_->freeBlocksNum(), initial_free + settled + 1);
                EXPECT_EQ(key, static_cast<CacheKeyType>((settled + 3) * 100));
                ++settled;
            });
            EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, 32), eligible);
            EXPECT_EQ(settled, eligible);
            EXPECT_EQ(tree_->size(), 2u);
            auto& heap = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;
            EXPECT_FALSE(heap.isSkippingRejectedPrefix());
            EXPECT_EQ(heap.size(), 2u);
            EXPECT_EQ(device_pool_->freeBlocksNum(), initial_free + eligible);
            for (size_t i = 0; i < blocks.size(); ++i) {
                EXPECT_EQ(device_pool_->isAllocated(blocks[i][0]), i < 2);
            }
            const auto  metrics = evictor_->getAndResetEvictionVictimMetrics();
            const auto& counters =
                metrics.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, true);
            expectEvictionVictimCounters(
                counters, eligible + 1, eligible, eligible + 2, {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, 2}});
            EXPECT_EQ(counters.candidates_sum, eligible * (eligible + 5) / 2 + 2);
            observer.reset();
            device_pool_->decRef(blocks[0][0]);
            device_pool_->decRef(blocks[1][0]);
            EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, 32), 2u);
            EXPECT_EQ(tree_->size(), 0u);
            EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 0u);
            EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
        }
    }
}

TEST_F(BlockTreeEvictorTest, ReclaimRequestSizesPreservePhysicalAccountingAndOrder) {
    const std::vector<size_t> requests = {0, 1, 7, 8, 9, 47, 48, 49, 63, 64, 65, std::numeric_limits<size_t>::max()};
    constexpr size_t          eligible = 20;
    constexpr size_t          held     = 2;
    for (const auto policy : {EvictionPolicy::LRU, EvictionPolicy::LFU, EvictionPolicy::FIFO}) {
        SCOPED_TRACE(static_cast<int>(policy));
        for (const size_t requested : requests) {
            SCOPED_TRACE(requested);
            resetGroup();
            evictor_          = evictor_runtime_.make(tree_.get(), makePolicyEvictorConfig(policy), nullptr);
            const auto blocks = allocateDeviceBlocksForTest(*group_, eligible + held, BlockTreeRefType::CACHE);
            ASSERT_EQ(blocks.size(), eligible + held);
            for (size_t i = 0; i < blocks.size(); ++i) {
                const auto inserted =
                    insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
                auto* node           = insertedNode(inserted);
                auto& meta           = node->group_set_resources[0].candidate_meta;
                meta.last_access_seq = i + 1;
                meta.admission_seq   = i + 1;
                meta.hit_count       = i + 1;
                evictor_->onMatched(node, 0);
            }
            unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
            device_pool_->incRef(blocks[0][0]);
            device_pool_->incRef(blocks[1][0]);
            const size_t initial_free = device_pool_->freeBlocksNum();
            size_t       settled      = 0;
            ScopedDeviceDropObserver observer(*tree_, *group_, [&](CacheKeyType key) {
                auto& heap = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;
                EXPECT_TRUE(heap.isSkippingRejectedPrefix());
                EXPECT_EQ(heap.size(), eligible + held - settled - 1);
                EXPECT_EQ(device_pool_->freeBlocksNum(), initial_free + settled + 1);
                EXPECT_EQ(key, static_cast<CacheKeyType>((settled + held + 1) * 100));
                ++settled;
            });
            const size_t selected = std::min(requested, eligible);
            EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, requested), selected);
            EXPECT_EQ(settled, selected);
            EXPECT_EQ(tree_->size(), eligible + held - selected);
            EXPECT_EQ(device_pool_->freeBlocksNum(), initial_free + selected);
            for (size_t i = 0; i < blocks.size(); ++i) {
                EXPECT_EQ(device_pool_->isAllocated(blocks[i][0]), i < held || i >= held + selected);
            }
            auto& heap = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;
            EXPECT_FALSE(heap.isSkippingRejectedPrefix());
            const auto  metrics = evictor_->getAndResetEvictionVictimMetrics();
            const auto& counters =
                metrics.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, true);
            if (requested == 0) {
                EXPECT_FALSE(counters.observed);
                EXPECT_EQ(counters.calls, 0u);
                EXPECT_EQ(counters.scanned_candidates, 0u);
            } else {
                const size_t calls = selected + (requested > eligible ? 1 : 0);
                expectEvictionVictimCounters(
                    counters, calls, selected, selected + held, {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, held}});
                EXPECT_EQ(counters.candidates_sum,
                          selected * (eligible + held) - selected * (selected - 1) / 2
                              + (requested > eligible ? held : 0));
            }
            observer.reset();
            device_pool_->decRef(blocks[0][0]);
            device_pool_->decRef(blocks[1][0]);
            EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, std::numeric_limits<size_t>::max()),
                      eligible + held - selected);
            EXPECT_EQ(tree_->size(), 0u);
            EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
        }
    }
}

TEST_F(BlockTreeEvictorTest, ReclaimPrefixSelectsPromotedParentBeforeSibling) {
    for (const auto policy : {EvictionPolicy::LRU, EvictionPolicy::LFU, EvictionPolicy::FIFO}) {
        SCOPED_TRACE(static_cast<int>(policy));
        resetGroup();
        evictor_          = evictor_runtime_.make(tree_.get(), makePolicyEvictorConfig(policy), nullptr);
        const auto blocks = allocateDeviceBlocksForTest(*group_, 5, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 5u);
        const auto path = insert(
            {100, 101}, {{makeResource(Tier::DEVICE, blocks[2][0])}, {makeResource(Tier::DEVICE, blocks[3][0])}});
        ASSERT_EQ(path.inserted_nodes.size(), 2u);
        const auto rival  = insert({200}, {{makeResource(Tier::DEVICE, blocks[4][0])}});
        const auto held_a = insert({300}, {{makeResource(Tier::DEVICE, blocks[0][0])}});
        const auto held_b = insert({400}, {{makeResource(Tier::DEVICE, blocks[1][0])}});
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
        const auto rank = [&](TreeNode* node, uint64_t order) {
            auto& meta           = node->group_set_resources[0].candidate_meta;
            meta.last_access_seq = order;
            meta.admission_seq   = order;
            meta.hit_count       = order;
            evictor_->onMatched(node, 0);
        };
        rank(insertedNode(held_a), 1);
        rank(insertedNode(held_b), 2);
        // The parent becomes eligible ahead of the remembered rejected prefix.
        rank(path.inserted_nodes[0], 0);
        rank(path.inserted_nodes[1], 4);
        rank(insertedNode(rival), 5);
        device_pool_->incRef(blocks[0][0]);
        device_pool_->incRef(blocks[1][0]);
        std::vector<CacheKeyType> dropped_order;
        ScopedDeviceDropObserver  observer(*tree_, *group_, [&](CacheKeyType key) {
            EXPECT_TRUE(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.isSkippingRejectedPrefix());
            dropped_order.push_back(key);
        });
        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, 3), 3u);
        EXPECT_EQ(dropped_order, (std::vector<CacheKeyType>{101, 100, 200}));
        EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 2u);
        EXPECT_EQ(tree_->size(), 2u);
        EXPECT_TRUE(device_pool_->hasRequestRef(blocks[0][0]));
        EXPECT_TRUE(device_pool_->hasRequestRef(blocks[1][0]));
        const auto  metrics  = evictor_->getAndResetEvictionVictimMetrics();
        const auto& counters = metrics.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, true);
        expectEvictionVictimCounters(
            counters,
            3,
            3,
            7,
            {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, 2}, {EvictionCandidateSkipReason::CACHED_REJECTION, 2}});
        EXPECT_EQ(counters.candidates_sum, 11u);
        observer.reset();
        device_pool_->decRef(blocks[0][0]);
        device_pool_->decRef(blocks[1][0]);
        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, 2), 2u);
        EXPECT_EQ(tree_->size(), 0u);
        EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
    }
}

TEST_F(BlockTreeEvictorTest, ReclaimPrefixPreservesPromotedParentOrderAndBatchRetry) {
    constexpr size_t requested = 32;
    for (const auto policy : {EvictionPolicy::LRU, EvictionPolicy::LFU, EvictionPolicy::FIFO}) {
        SCOPED_TRACE(static_cast<int>(policy));
        resetGroup();
        evictor_          = evictor_runtime_.make(tree_.get(), makePolicyEvictorConfig(policy), nullptr);
        const auto blocks = allocateDeviceBlocksForTest(*group_, 22, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 22u);
        CacheKeysType                              keys;
        std::vector<std::vector<GroupSetResource>> resources;
        for (size_t i = 0; i < 20; ++i) {
            keys.push_back(static_cast<CacheKeyType>(1000 + i));
            resources.push_back({makeResource(Tier::DEVICE, blocks[i + 2][0])});
        }
        const auto path = insert(keys, resources);
        ASSERT_EQ(path.inserted_nodes.size(), 20u);
        const auto first  = insert({100}, {{makeResource(Tier::DEVICE, blocks[0][0])}});
        const auto second = insert({200}, {{makeResource(Tier::DEVICE, blocks[1][0])}});
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
        const auto rank = [&](TreeNode* node, uint64_t order) {
            auto& meta           = node->group_set_resources[0].candidate_meta;
            meta.last_access_seq = order;
            meta.admission_seq   = order;
            meta.hit_count       = order;
            evictor_->onMatched(node, 0);
        };
        rank(insertedNode(first), 1);
        rank(insertedNode(second), 2);
        for (size_t i = 0; i < path.inserted_nodes.size(); ++i) {
            rank(path.inserted_nodes[i], i + 3);
        }
        device_pool_->incRef(blocks[0][0]);
        device_pool_->incRef(blocks[1][0]);
        size_t                    settled = 0;
        std::vector<CacheKeyType> actual_order;
        ScopedDeviceDropObserver  observer(*tree_, *group_, [&](CacheKeyType key) {
            EXPECT_TRUE(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.isSkippingRejectedPrefix());
            actual_order.push_back(key);
            if (++settled == 1) {
                // Released candidates retain their batch rejection across parent admissions.
                device_pool_->decRef(blocks[0][0]);
                device_pool_->decRef(blocks[1][0]);
            }
        });

        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, requested), 20u);
        EXPECT_EQ(settled, 20u);
        EXPECT_EQ(actual_order, (CacheKeysType(keys.rbegin(), keys.rend())));
        EXPECT_EQ(tree_->size(), 2u);
        EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 2u);
        EXPECT_TRUE(device_pool_->isAllocated(blocks[0][0]));
        EXPECT_TRUE(device_pool_->isAllocated(blocks[1][0]));
        EXPECT_FALSE(device_pool_->hasRequestRef(blocks[0][0]));
        EXPECT_FALSE(device_pool_->hasRequestRef(blocks[1][0]));
        const auto  metrics  = evictor_->getAndResetEvictionVictimMetrics();
        const auto& counters = metrics.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, true);
        expectEvictionVictimCounters(counters, 21, 20, 22, {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, 2}});
        EXPECT_EQ(counters.candidates_sum, 62u);
        observer.reset();

        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, requested), 2u);
        EXPECT_EQ(tree_->size(), 0u);
        EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
    }
}

TEST_F(BlockTreeEvictorTest, ReclaimShrinksPrefixAcrossDescendingParentPromotions) {
    constexpr size_t held         = 32;
    constexpr size_t chain_length = 20;
    constexpr size_t selected     = chain_length + 1;
    for (const auto policy : {EvictionPolicy::LRU, EvictionPolicy::LFU, EvictionPolicy::FIFO}) {
        SCOPED_TRACE(static_cast<int>(policy));
        resetGroup();
        evictor_ = evictor_runtime_.make(tree_.get(), makePolicyEvictorConfig(policy), nullptr);
        const auto blocks = allocateDeviceBlocksForTest(*group_, held + selected, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), held + selected);
        const auto rank = [&](TreeNode* node, uint64_t value) {
            auto& meta           = node->group_set_resources[0].candidate_meta;
            meta.last_access_seq = value;
            meta.admission_seq   = value;
            meta.hit_count       = value;
            evictor_->onMatched(node, 0);
        };
        for (size_t i = 0; i < held; ++i) {
            const auto inserted =
                insert({static_cast<CacheKeyType>(100 + i)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
            rank(insertedNode(inserted), 4 * (i + 1));
        }
        CacheKeysType                              keys;
        std::vector<std::vector<GroupSetResource>> resources;
        for (size_t i = 0; i < chain_length; ++i) {
            keys.push_back(static_cast<CacheKeyType>(10000 + i));
            resources.push_back({makeResource(Tier::DEVICE, blocks[held + i][0])});
        }
        const auto path = insert(keys, resources);
        ASSERT_EQ(path.inserted_nodes.size(), chain_length);
        for (size_t i = 0; i < chain_length; ++i) {
            rank(path.inserted_nodes[i], i + 1 == chain_length ? 4 * held + 4 : 4 * (i + 1) + 2);
        }
        constexpr CacheKeyType probe_key = 20000;
        const auto             probe     = insert({probe_key}, {{makeResource(Tier::DEVICE, blocks.back()[0])}});
        rank(insertedNode(probe), 4 * held + 8);
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
        for (size_t i = 0; i < held; ++i) {
            device_pool_->incRef(blocks[i][0]);
        }
        const size_t initial_free = device_pool_->freeBlocksNum();
        CacheKeysType actual_order;
        ScopedDeviceDropObserver observer(*tree_, *group_, [&](CacheKeyType key) {
            actual_order.push_back(key);
            EXPECT_EQ(device_pool_->freeBlocksNum(), initial_free + actual_order.size());
        });
        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, selected), selected);
        CacheKeysType expected_order(keys.rbegin(), keys.rend());
        expected_order.push_back(probe_key);
        EXPECT_EQ(actual_order, expected_order);
        EXPECT_EQ(tree_->size(), held);
        EXPECT_EQ(device_pool_->freeBlocksNum(), initial_free + selected);
        const auto  metrics  = evictor_->getAndResetEvictionVictimMetrics();
        const auto& counters = metrics.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, true);
        // Each decreasing parent shrinks the proof to its immediate rejected
        // predecessor. Only the final probe revisits the other 31 held roots.
        expectEvictionVictimCounters(counters,
                                     selected,
                                     selected,
                                     selected + held + held - 1,
                                     {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, held},
                                      {EvictionCandidateSkipReason::CACHED_REJECTION, held - 1}});
        EXPECT_EQ(counters.candidates_sum, chain_length * (held + 2) + held + 1);
        observer.reset();
        for (size_t i = 0; i < held; ++i) {
            device_pool_->decRef(blocks[i][0]);
        }
        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, std::numeric_limits<size_t>::max()), held);
        EXPECT_EQ(tree_->size(), 0u);
        EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
    }
}

TEST_F(BlockTreeEvictorTest, ReclaimPreservesHeldSuffixAndNextBatchRetry) {
    for (const size_t requested : {32u, 64u}) {
        SCOPED_TRACE(requested);
        constexpr size_t eligible = 2;
        constexpr size_t prefix   = 2;
        constexpr size_t suffix   = 32;
        resetGroup();
        const auto blocks = allocateDeviceBlocksForTest(*group_, prefix + eligible + suffix, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), prefix + eligible + suffix);
        for (size_t i = 0; i < blocks.size(); ++i) {
            insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
        }
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
        for (size_t i = 0; i < blocks.size(); ++i) {
            if (i < prefix || i >= prefix + eligible) {
                device_pool_->incRef(blocks[i][0]);
            }
        }
        const size_t initial_free = device_pool_->freeBlocksNum();
        size_t       settled      = 0;

        ScopedDeviceDropObserver observer(*tree_, *group_, [&](CacheKeyType key) {
            EXPECT_TRUE(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.isSkippingRejectedPrefix());
            EXPECT_EQ(key, static_cast<CacheKeyType>((prefix + settled + 1) * 100));
            EXPECT_EQ(device_pool_->freeBlocksNum(), initial_free + settled + 1);
            if (++settled == 1) {
                device_pool_->decRef(blocks[0][0]);
            }
        });

        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, requested), eligible);
        EXPECT_EQ(settled, eligible);
        EXPECT_EQ(tree_->size(), prefix + suffix);
        EXPECT_FALSE(tree_->findNode({100}).empty());
        EXPECT_FALSE(device_pool_->hasRequestRef(blocks[0][0]));
        auto& heap = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;
        EXPECT_FALSE(heap.isSkippingRejectedPrefix());
        EXPECT_EQ(heap.size(), prefix + suffix);
        for (size_t i = prefix; i < prefix + eligible; ++i) {
            EXPECT_FALSE(device_pool_->isAllocated(blocks[i][0]));
        }
        observer.reset();

        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, requested), 1u);
        EXPECT_TRUE(tree_->findNode({100}).empty());
        device_pool_->decRef(blocks[1][0]);
        for (size_t i = prefix + eligible; i < blocks.size(); ++i) {
            device_pool_->decRef(blocks[i][0]);
        }

        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, std::numeric_limits<size_t>::max()), prefix + suffix - 1);
        EXPECT_EQ(tree_->size(), 0u);
        EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
    }
}

TEST_F(BlockTreeEvictorTest, ReclaimUsesPhysicalProgressAfterZeroOrNegativeNetRelease) {
    constexpr size_t requested = 32;
    constexpr size_t eligible  = 48;
    constexpr size_t held      = 2;
    for (const size_t competing_count : {1u, 2u}) {
        SCOPED_TRACE(competing_count);
        resetGroup();
        const auto blocks = allocateDeviceBlocksForTest(*group_, eligible + held, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), eligible + held);
        for (size_t i = 0; i < blocks.size(); ++i) {
            insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
        }
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
        device_pool_->incRef(blocks[0][0]);
        device_pool_->incRef(blocks[1][0]);
        const size_t initial_free = device_pool_->freeBlocksNum();
        BlockIdList  competing;
        size_t       settled    = 0;
        ScopedDeviceDropObserver observer(*tree_, *group_, [&](CacheKeyType key) {
            EXPECT_TRUE(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.isSkippingRejectedPrefix());
            EXPECT_EQ(key, static_cast<CacheKeyType>((settled + held + 1) * 100));
            if (++settled == 1) {
                const auto allocated = device_pool_->malloc(competing_count);
                ASSERT_TRUE(allocated.has_value());
                competing = *allocated;
                device_pool_->incRef(competing);
                EXPECT_EQ(device_pool_->freeBlocksNum(), initial_free + 1 - competing_count);
            }
        });
        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, requested), requested);
        EXPECT_EQ(settled, requested + competing_count);
        EXPECT_EQ(tree_->size(), eligible + held - settled);
        EXPECT_EQ(device_pool_->freeBlocksNum(), initial_free + requested);

        auto& heap = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;

        EXPECT_FALSE(heap.isSkippingRejectedPrefix());
        observer.reset();
        device_pool_->decRef(competing);
        device_pool_->decRef(blocks[0][0]);
        device_pool_->decRef(blocks[1][0]);
        EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, std::numeric_limits<size_t>::max()),
                  eligible + held - settled);
        EXPECT_EQ(tree_->size(), 0u);
        EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
    }
}

TEST(BlockTreeEvictorSharedPoolTest, RegistersOnlyPhysicalPoolsWithMultipleMembers) {
    auto shared   = makeTestDevicePool(4, "partially_shared");
    auto separate = makeTestDevicePool(4, "dedicated");
    auto other    = makeTestDevicePool(4, "other");
    auto host     = makePinnedHostPool(4);
    auto disk     = makeTestDiskPool(4, "dedicated_disk");
    auto full = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{shared, separate, shared}, host, disk);
    auto swa  = std::make_shared<SWAGroupSet>(128, 64, std::vector<DeviceBlockPoolPtr>{other}, host, nullptr);
    const auto full_policy = defaultCacheGroupPolicy(CacheGroupType::FULL);
    const auto topology    = block_transfer_engine_test::makeTestTopology(
        {block_transfer_engine_test::makeTestGroupBase(full_policy, {0}, 16),
            block_transfer_engine_test::makeTestGroupBase(full_policy, {1}, 16),
            block_transfer_engine_test::makeTestGroupBase(full_policy, {2}, 16),
            block_transfer_engine_test::makeTestGroupBase(defaultCacheGroupPolicy(CacheGroupType::SWA), {3}, 16)});
    const auto tags = topology->groupTags();
    full->initialize(0, topology, {tags[0], tags[1], tags[2]}, {}, 0);
    swa->initialize(1, topology, {tags[3]}, {}, 0);
    BlockTree          tree({full, swa});
    TestEvictorRuntime runtime;
    auto               config = makeEvictorConfig(8);
    config.enable_host_cache  = true;
    config.tier_pools[Tier::DEVICE].push_back({"shared", {tags[0], tags[2]}, 1});
    config.tier_pools[Tier::HOST].push_back({"shared", {tags[0], tags[1], tags[2], tags[3]}, 1});
    auto evictor        = runtime.make(&tree, config, nullptr);
    ASSERT_EQ(evictor->shared_candidates_.size(), 2u);
    EXPECT_TRUE(evictor->shared_candidates_[0].usesPool(shared.get()));
    EXPECT_TRUE(evictor->shared_candidates_[1].usesPool(host.get()));
}

TEST(BlockTreeEvictorPrefixTest, ReclaimAccountsForMultiBlockCascade) {
    constexpr size_t requested = 32;
    constexpr size_t eligible  = 24;
    constexpr size_t held      = 2;
    constexpr size_t nodes     = eligible + held;
    auto             pool      = makeTestDevicePool(nodes * 2, "auto_reclaim_cascade");
    ASSERT_NE(pool, nullptr);
    auto full_policy                  = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto linear_policy                = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    full_policy.enable_prefix_reuse   = true;
    linear_policy.enable_prefix_reuse = true;
    auto topology                     = block_transfer_engine_test::makeTestTopology(
        {block_transfer_engine_test::makeTestGroupBase(full_policy, {0}, 16),
                             block_transfer_engine_test::makeTestGroupBase(linear_policy, {1}, 16)});
    const auto tags = topology->groupTags();
    ASSERT_EQ(tags.size(), 2u);
    auto full   = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pool}, nullptr, nullptr);
    auto linear = std::make_shared<LinearGroupSet>(std::vector<DeviceBlockPoolPtr>{pool}, nullptr, nullptr);
    full->initialize(0, topology, {tags[0]}, {}, 0);
    linear->initialize(1, topology, {tags[1]}, {}, 0);
    BlockTree          tree({full, linear});
    TestEvictorRuntime runtime;
    auto               evictor   = runtime.make(&tree);
    const auto         allocated = pool->malloc(nodes * 2);
    ASSERT_TRUE(allocated.has_value());
    for (size_t i = 0; i < nodes; ++i) {
        const auto inserted = tree.insertNode(
            {static_cast<CacheKeyType>((i + 1) * 100)},
            {{makeResource(Tier::DEVICE, (*allocated)[i]), makeResource(Tier::DEVICE, (*allocated)[nodes + i])}},
            false,
            false);
        ASSERT_EQ(inserted.inserted_nodes.size(), 1u);
        evictor->onInserted(inserted);
    }
    pool->incRef((*allocated)[0]);
    pool->incRef((*allocated)[1]);
    const size_t initial_free = pool->freeBlocksNum();
    size_t       settled      = 0;
    ScopedDeviceDropObserver observer(tree, *full, [&](CacheKeyType key) {
        EXPECT_TRUE(evictor->candidatesFor(0, Tier::DEVICE)->heap_.isSkippingRejectedPrefix());
        EXPECT_EQ(key, static_cast<CacheKeyType>((settled + held + 1) * 100));
        ++settled;
    });

    EXPECT_EQ(reclaimForTest(*evictor, 0, 0, requested), requested);
    EXPECT_EQ(settled, requested / 2);
    EXPECT_EQ(pool->freeBlocksNum(), initial_free + requested);
    EXPECT_EQ(tree.size(), nodes - settled);
    EXPECT_EQ(evictor->candidateCount(0, Tier::DEVICE), nodes - settled);
    auto& heap = evictor->candidatesFor(0, Tier::DEVICE)->heap_;
    EXPECT_FALSE(heap.isSkippingRejectedPrefix());
    observer.reset();
    pool->decRef((*allocated)[0]);
    pool->decRef((*allocated)[1]);

    EXPECT_EQ(reclaimForTest(*evictor, 0, 0, std::numeric_limits<size_t>::max()), 2 * (nodes - settled));
    EXPECT_EQ(tree.size(), 0u);
    EXPECT_EQ(pool->freeBlocksNum(), nodes * 2);
}

TEST_F(BlockTreeEvictorTest, ReclaimPrefixSurvivesNetProgressChange) {
    constexpr size_t requested = 32;
    constexpr size_t eligible  = 48;
    constexpr size_t held      = 2;
    resetGroup();
    const auto blocks = allocateDeviceBlocksForTest(*group_, eligible + held, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), eligible + held);
    for (size_t i = 0; i < blocks.size(); ++i) {
        insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
    }
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    device_pool_->incRef(blocks[0][0]);
    device_pool_->incRef(blocks[1][0]);
    const size_t initial_free = device_pool_->freeBlocksNum();
    BlockIdList  competing;
    size_t       settled    = 0;
    ScopedDeviceDropObserver observer(*tree_, *group_, [&](CacheKeyType key) {
        EXPECT_TRUE(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.isSkippingRejectedPrefix());
        EXPECT_EQ(key, static_cast<CacheKeyType>((settled + held + 1) * 100));
        ++settled;
        if (settled == 2 && competing.empty()) {
            const auto allocated = device_pool_->malloc(2);
            ASSERT_TRUE(allocated.has_value());
            competing = *allocated;
            device_pool_->incRef(competing);
        }
    });

    EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, requested), requested);
    EXPECT_EQ(settled, requested + 2);
    ASSERT_EQ(competing.size(), 2u);
    EXPECT_EQ(device_pool_->freeBlocksNum(), initial_free + requested);
    auto& heap = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;
    EXPECT_FALSE(heap.isSkippingRejectedPrefix());
    observer.reset();
    device_pool_->decRef(competing);
    device_pool_->decRef(blocks[0][0]);
    device_pool_->decRef(blocks[1][0]);

    EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, std::numeric_limits<size_t>::max()), eligible + held - settled);
    EXPECT_EQ(tree_->size(), 0u);
    EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
}

TEST(BlockTreeEvictorPrefixTest, CrossGroupPruneRemovesRejectedBoundaryAndEmptyAncestor) {
    auto                                       groups = makeCascadeGroups();
    BlockTree                                  tree(groups);
    TestEvictorRuntime                         runtime;
    auto                                       evictor = runtime.make(&tree);
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(groups.size()));
    std::vector<MultiNodeBlocks>               blocks;
    for (size_t g = 0; g < groups.size(); ++g) {
        blocks.push_back(allocateDeviceBlocksForTest(*groups[g], 1, BlockTreeRefType::CACHE));
        ASSERT_EQ(blocks.back().size(), 1u);
        resources[1][g].device_blocks = blocks.back().front();
    }
    const auto inserted = tree.insertNode({100, 101}, resources, false, false);
    ASSERT_EQ(inserted.inserted_nodes.size(), 2u);
    evictor->onInserted(inserted);
    for (size_t g = 0; g < groups.size(); ++g) {
        unreferenceDeviceBlocksForTest(*groups[g], blocks[g], BlockTreeRefType::CACHE);
    }
    TreeNode*   leaf      = inserted.inserted_nodes.back();
    const auto& full_pool = groups[0]->devicePools().front();
    full_pool->incRef(blocks[0][0][0]);
    ASSERT_FALSE(full_pool->canReclaimCacheBlock(blocks[0][0][0]));
    std::unordered_set<TreeNode*> rejected_candidates{leaf};
    {
        auto&                                   heap = evictor->candidatesFor(0, Tier::DEVICE)->heap_;
        EvictionCandidates::RejectedPrefixScope rejected_prefix_scope(heap.rejected_prefix_, rejected_candidates);
        const auto qualify = [&](TreeNode* node) { return rejected_candidates.count(node) == 0; };
        EXPECT_FALSE(heap.bestForDrop(qualify, rejected_candidates, nullptr, nullptr).has_value());
        EXPECT_EQ(evictor->candidateCount(0, Tier::DEVICE), 1u);
        // The already rejected FULL candidate becomes physically reclaimable,
        // then a real SWA drop cascades to FULL and removes the empty prefix.
        full_pool->decRef(blocks[0][0][0]);
        BlockTreeEvictorTestPeer::runDropTask(*evictor, leaf, 1, Tier::DEVICE);
        EXPECT_EQ(tree.size(), 0u);
        EXPECT_TRUE(tree.findNode({100, 101}).empty());
        EXPECT_FALSE(heap.bestForDrop(qualify, rejected_candidates, nullptr, nullptr).has_value());
        EXPECT_EQ(evictor->candidateCount(0, Tier::DEVICE), 0u);
        EXPECT_TRUE(evictor->candidateNodes(0, Tier::DEVICE).empty());
        // R retains the erased identity, but the copied boundary was invalidated
        // by heap erasure before the node was destroyed.
        EXPECT_EQ(rejected_candidates.size(), 1u);
    }
    EXPECT_EQ(evictor->candidateStats().device_candidates, 0u);
    for (size_t g = 0; g < groups.size(); ++g) {
        EXPECT_FALSE(groups[g]->devicePools().front()->isAllocated(blocks[g][0][0]));
    }
}

TEST(BlockTreeEvictorPrefixTest, ReclaimStopsOnRequestedMemberPhysicalFreeDelta) {
    for (const auto& [requested_member, requested, consume_first_release] :
         {std::tuple<size_t, size_t, bool>{0, 1, false}, {1, 2, false}, {1, 1, true}}) {
        SCOPED_TRACE(requested_member);
        SCOPED_TRACE(consume_first_release);
        auto first_pool  = makeTestDevicePool(4, "prefix_reclaim_shared_member");
        auto second_pool = makeTestDevicePool(2, "prefix_reclaim_requested_member");
        ASSERT_NE(first_pool, nullptr);
        ASSERT_NE(second_pool, nullptr);
        auto full_policy                  = defaultCacheGroupPolicy(CacheGroupType::FULL);
        auto linear_policy                = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
        full_policy.enable_prefix_reuse   = true;
        linear_policy.enable_prefix_reuse = true;
        auto topology                     = block_transfer_engine_test::makeTestTopology(
            {block_transfer_engine_test::makeTestGroupBase(full_policy, {0}, 16),
                                 block_transfer_engine_test::makeTestGroupBase(full_policy, {1}, 16),
                                 block_transfer_engine_test::makeTestGroupBase(linear_policy, {2}, 16)});
        const auto tags = topology->groupTags();
        ASSERT_EQ(tags.size(), 3u);
        auto full =
            std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{first_pool, second_pool}, nullptr, nullptr);
        auto linear = std::make_shared<LinearGroupSet>(std::vector<DeviceBlockPoolPtr>{first_pool}, nullptr, nullptr);
        full->initialize(0, topology, {tags[0], tags[1]}, {}, 0);
        linear->initialize(1, topology, {tags[2]}, {}, 0);
        BlockTree          tree({full, linear});
        TestEvictorRuntime runtime;
        auto               evictor = runtime.make(&tree);
        const auto         first   = first_pool->malloc(4);
        const auto         second  = second_pool->malloc(2);
        ASSERT_TRUE(first.has_value());
        ASSERT_TRUE(second.has_value());
        for (size_t i = 0; i < 2; ++i) {
            GroupSetResource full_resource;
            full_resource.device_blocks = {(*first)[i], (*second)[i]};
            const auto inserted         = tree.insertNode({static_cast<CacheKeyType>(100 + i)},
                                                          {{full_resource, makeResource(Tier::DEVICE, (*first)[i + 2])}},
                                                  false,
                                                  false);
            ASSERT_EQ(inserted.inserted_nodes.size(), 1u);
            evictor->onInserted(inserted);
        }
        std::vector<size_t> second_member_free_after_drop;
        std::optional<BlockIdxType> competing;
        ScopedDeviceDropObserver observer(tree, *full, [&](CacheKeyType) {
            if (consume_first_release && !competing.has_value()) {
                const auto allocated = second_pool->malloc();
                ASSERT_TRUE(allocated.has_value());
                competing = *allocated;
                second_pool->incRef(*competing);
            }
            second_member_free_after_drop.push_back(second_pool->freeBlocksNum());
        });
        // Every FULL drop also cascades to a LINEAR block in the first pool:
        // it frees two first-member blocks, but only one second-member block.
        EXPECT_EQ(reclaimForTest(*evictor, 0, requested_member, requested), consume_first_release ? 1u : 2u);
        ASSERT_FALSE(second_member_free_after_drop.empty());
        EXPECT_EQ(second_member_free_after_drop.front(), consume_first_release ? 0u : 1u);
        EXPECT_EQ(first_pool->freeBlocksNum(), requested_member == 0 ? 2u : 4u);
        EXPECT_EQ(second_member_free_after_drop.size(), requested_member == 0 ? 1u : 2u);
        EXPECT_EQ(tree.size(), requested_member == 0 ? 1u : 0u);
        observer.reset();
        if (requested_member == 0) {
            EXPECT_EQ(reclaimForTest(*evictor, 0, 1, 2), 1u);
        }
        EXPECT_EQ(tree.size(), 0u);
        if (competing.has_value()) {
            EXPECT_EQ(second_pool->freeBlocksNum(), 1u);
            second_pool->decRef(*competing);
        }
        EXPECT_EQ(first_pool->freeBlocksNum(), 4u);
        EXPECT_EQ(second_pool->freeBlocksNum(), 2u);
    }
}

TEST_F(BlockTreeEvictorTest, ReclaimDoesNotTreatSharedCacheReferencesAsFreeBlocks) {
    const auto block = device_pool_->malloc();
    ASSERT_TRUE(block.has_value());
    insert({100}, {{makeResource(Tier::DEVICE, *block)}});
    insert({200}, {{makeResource(Tier::DEVICE, *block)}});
    ASSERT_EQ(device_pool_->treeRefCount(*block), 2u);
    EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, 1), 0u);
    EXPECT_EQ(tree_->size(), 2u);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 2u);
    EXPECT_TRUE(device_pool_->isAllocated(*block));
    const auto metrics = evictor_->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(
        metrics.at(EvictionVictimTrigger::FORCE_DROP, Tier::DEVICE, CacheGroupType::FULL, true),
        1,
        0,
        2,
        {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, 2}});
    evictor_->invalidateSources({{{100}, 0, Tier::DEVICE}});
    EXPECT_TRUE(device_pool_->isAllocated(*block));
    EXPECT_EQ(device_pool_->treeRefCount(*block), 1u);
    EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, 1), 1u);
    EXPECT_FALSE(device_pool_->isAllocated(*block));
    EXPECT_EQ(tree_->size(), 0u);
}

TEST_F(BlockTreeEvictorTest, WatermarkDropSelectionDefersReleasedCandidateUntilNextPass) {
    resetGroup(makePinnedHostPool(3));
    const auto blocks = allocateDeviceBlocksForTest(*group_, 3, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 3u);
    std::vector<TreeNode*> nodes;
    for (size_t i = 0; i < blocks.size(); ++i) {
        auto result = insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
        nodes.push_back(insertedNode(result));
    }
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    device_pool_->incRef(blocks[0][0]);

    constexpr auto                         trigger = EvictionVictimTrigger::WATERMARK;
    BlockTreeEvictor::DropBatchContext     context;
    context.watermark_drop = true;
    const auto first =
        evictor_->chooseDropTask(0, Tier::DEVICE, context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr);
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(first->primary_desc.node, nodes[1]);
    EXPECT_EQ(context.rejected_candidates.count(nodes[0]), 1u);
    reserveEvictionSourceForTest(*evictor_, first->primary_desc);

    // Model a concurrent request release. The same pass must not revisit
    // the held prefix, even after its pool reference has gone away.
    device_pool_->decRef(blocks[0][0]);
    const auto second =
        evictor_->chooseDropTask(0, Tier::DEVICE, context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr);
    ASSERT_TRUE(second.has_value());
    EXPECT_EQ(second->primary_desc.node, nodes[2]);
    reserveEvictionSourceForTest(*evictor_, second->primary_desc);
    EXPECT_FALSE(evictor_->chooseDropTask(0, Tier::DEVICE, context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr)
                     .has_value());

    const auto selection = evictor_->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(
        selection.at(trigger, Tier::DEVICE, CacheGroupType::FULL, true),
        3,
        2,
        5,
        {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, 1}, {EvictionCandidateSkipReason::CACHED_REJECTION, 2}});

    BlockTreeEvictor::DropBatchContext next_context;
    next_context.watermark_drop = true;
    const auto next_pass =
        evictor_->chooseDropTask(0, Tier::DEVICE, next_context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr);
    ASSERT_TRUE(next_pass.has_value());
    EXPECT_EQ(next_pass->primary_desc.node, nodes[0]);
    const auto retried = evictor_->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(retried.at(trigger, Tier::DEVICE, CacheGroupType::FULL, true), 1, 1, 1);
    evictor_->rollbackTransferLocked({first->primary_desc, second->primary_desc});
    for (const auto* desc : {&first->primary_desc, &second->primary_desc}) {
        const auto& resource = desc->node->group_set_resources[desc->group_set_id];
        EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
        EXPECT_EQ(resource.getBlocks(desc->source_tier), desc->source_blocks);
    }
    EXPECT_EQ(reclaimForTest(*evictor_, 0, 0, blocks.size()), blocks.size());
    EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
}

class WatermarkDropRecorder final: public KVCacheEventPublisher {
public:
    using Drop = std::pair<CacheKeyType, bool>;

    WatermarkDropRecorder(const EvictionCandidates::Heap&   heap,
                          size_t                            capacity,
                          std::function<void(CacheKeyType)> on_drop = {}):
        heap_(heap), on_drop_(std::move(on_drop)) {
        drops.reserve(capacity);
    }

    bool start() noexcept override {
        return true;
    }
    void            stop() noexcept override {}
    PublisherStatus status() const noexcept override {
        return {};
    }
    PublishResult tryPublish(KVCacheEvent event) noexcept override {
        if (event.type == KVCacheEventType::BLOCK_DELETE) {
            drops.emplace_back(event.block_key, heap_.isSkippingRejectedPrefix());
            if (on_drop_) {
                on_drop_(event.block_key);
            }
        }
        return PublishResult::ACCEPTED;
    }

    std::vector<Drop> drops;

private:
    const EvictionCandidates::Heap&   heap_;
    std::function<void(CacheKeyType)> on_drop_;
};

BlockTreeCacheConfig makeDeviceOnlyWatermarkConfig(size_t batch_size) {
    auto config                 = makeEvictorConfig(batch_size);
    config.enable_host_cache    = false;
    config.enable_disk_cache    = false;
    config.last_tier_evict_mode = LastTierEvictionMode::WATERMARK;
    return config;
}

void expectDeviceWatermarkDropTo(BlockTreeEvictor& evictor,
                                 size_t            group_set_id,
                                 const IBlockPool& pool,
                                 size_t            remaining) {
    const double        capacity = pool.totalBlocksNum();
    const TierWatermark watermark{static_cast<double>(remaining) / capacity,
                                  static_cast<double>(pool.usedBlocksNum()) / capacity};
    bool                waiting_for_budget = false;
    EXPECT_FALSE(evictor.scheduleWatermarkGroupLocked(group_set_id, Tier::DEVICE, watermark, waiting_for_budget));
    EXPECT_FALSE(waiting_for_budget);
    EXPECT_EQ(pool.usedBlocksNum(), remaining);
}

TEST_F(BlockTreeEvictorTest, DirectDropPromotesParentDuringFirstDrop) {
    for (const auto trigger : {EvictionVictimTrigger::FORCE_DROP, EvictionVictimTrigger::WATERMARK}) {
        SCOPED_TRACE(static_cast<int>(trigger));
        for (const auto& [parent_rank, cached_rejections] : {std::pair<uint64_t, size_t>{5, 2}, {20, 1}, {50, 0}}) {
            SCOPED_TRACE(parent_rank);
            resetGroup();
            evictor_          = evictor_runtime_.make(tree_.get(), makeDeviceOnlyWatermarkConfig(8), nullptr);
            const auto blocks = allocateDeviceBlocksForTest(*group_, 5, BlockTreeRefType::CACHE);
            ASSERT_EQ(blocks.size(), 5u);
            const auto rank = [&](TreeNode* node, uint64_t value) {
                node->group_set_resources[0].candidate_meta.last_access_seq = value;
                evictor_->onMatched(node, 0);
            };
            const auto held_a = insert({100}, {{makeResource(Tier::DEVICE, blocks[0][0])}});
            const auto held_b = insert({200}, {{makeResource(Tier::DEVICE, blocks[1][0])}});
            const auto path   = insert(
                {300, 301}, {{makeResource(Tier::DEVICE, blocks[2][0])}, {makeResource(Tier::DEVICE, blocks[3][0])}});
            const auto rival = insert({400}, {{makeResource(Tier::DEVICE, blocks[4][0])}});
            ASSERT_EQ(path.inserted_nodes.size(), 2u);
            rank(insertedNode(held_a), 10);
            rank(insertedNode(held_b), 30);
            rank(path.inserted_nodes[0], parent_rank);
            rank(path.inserted_nodes[1], 40);
            rank(insertedNode(rival), 60);
            unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
            device_pool_->incRef(blocks[0][0]);
            device_pool_->incRef(blocks[1][0]);

            std::lock_guard<std::mutex> lock(evictor_runtime_.mutex_);
            const auto&                 heap = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;
            ASSERT_EQ(heap.size(), 4u);
            ASSERT_FALSE(heap.contains(path.inserted_nodes[0]));
            auto recorder = std::make_shared<WatermarkDropRecorder>(heap, blocks.size());
            tree_->setEventPublisher(recorder, group_->groupTags());
            if (trigger == EvictionVictimTrigger::FORCE_DROP) {
                EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 3, device_pool_->freeBlocksNum(), 0).freed, 3u);
            } else {
                expectDeviceWatermarkDropTo(*evictor_, 0, *device_pool_, 2);
            }
            EXPECT_EQ(recorder->drops,
                      (std::vector<WatermarkDropRecorder::Drop>{{301, true}, {300, true}, {400, true}}));
            EXPECT_FALSE(heap.isSkippingRejectedPrefix());
            EXPECT_EQ(device_pool_->usedBlocksNum(), 2u);
            const auto metrics = evictor_->getAndResetEvictionVictimMetrics();
            expectEvictionVictimCounters(metrics.at(trigger, Tier::DEVICE, CacheGroupType::FULL, true),
                                         3,
                                         3,
                                         5 + cached_rejections,
                                         {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, 2},
                                          {EvictionCandidateSkipReason::CACHED_REJECTION, cached_rejections}});

            tree_->setEventPublisher(nullptr, {});
            device_pool_->decRef(blocks[0][0]);
            device_pool_->decRef(blocks[1][0]);
            EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 2, device_pool_->freeBlocksNum(), 0).freed, 2u);
            EXPECT_EQ(device_pool_->usedBlocksNum(), 0u);
        }
    }
}

TEST_F(BlockTreeEvictorTest, DirectDropClearsBoundaryPrunedByFirstVictim) {
    for (const auto trigger : {EvictionVictimTrigger::FORCE_DROP, EvictionVictimTrigger::WATERMARK}) {
        SCOPED_TRACE(static_cast<int>(trigger));
        resetGroup();
        evictor_          = evictor_runtime_.make(tree_.get(), makeDeviceOnlyWatermarkConfig(8), nullptr);
        const auto blocks = allocateDeviceBlocksForTest(*group_, 4, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 4u);
        const auto rank = [&](TreeNode* node, uint64_t value) {
            node->group_set_resources[0].candidate_meta.last_access_seq = value;
            evictor_->onMatched(node, 0);
        };
        const auto held_a = insert({100}, {{makeResource(Tier::DEVICE, blocks[0][0])}});
        // The tier gap lets both the FULL victim and its descendant be DEVICE candidates.
        // Dropping the victim prunes the held descendant that was just saved as the boundary.
        const auto path  = insert({200, 201, 202},
                                  {{makeResource(Tier::DEVICE, blocks[2][0])},
                                   {GroupSetResource{}},
                                   {makeResource(Tier::DEVICE, blocks[1][0])}});
        const auto rival = insert({300}, {{makeResource(Tier::DEVICE, blocks[3][0])}});
        ASSERT_EQ(path.inserted_nodes.size(), 3u);
        rank(insertedNode(held_a), 10);
        rank(path.inserted_nodes[2], 20);
        rank(path.inserted_nodes[0], 30);
        rank(insertedNode(rival), 40);
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
        device_pool_->incRef(blocks[0][0]);
        device_pool_->incRef(blocks[1][0]);

        std::lock_guard<std::mutex> lock(evictor_runtime_.mutex_);
        const auto&                 heap = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;
        ASSERT_EQ(heap.size(), 4u);
        auto recorder = std::make_shared<WatermarkDropRecorder>(heap, blocks.size());
        tree_->setEventPublisher(recorder, group_->groupTags());
        if (trigger == EvictionVictimTrigger::FORCE_DROP) {
            EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 2, device_pool_->freeBlocksNum(), 0).freed, 2u);
        } else {
            expectDeviceWatermarkDropTo(*evictor_, 0, *device_pool_, 2);
        }
        EXPECT_EQ(recorder->drops, (std::vector<WatermarkDropRecorder::Drop>{{202, true}, {200, true}, {300, true}}));
        EXPECT_FALSE(heap.isSkippingRejectedPrefix());
        EXPECT_EQ(heap.size(), 1u);
        EXPECT_TRUE(tree_->findNode({200}).empty());
        EXPECT_TRUE(device_pool_->hasRequestRef(blocks[1][0]));
        EXPECT_EQ(device_pool_->usedBlocksNum(), 2u);
        const auto metrics = evictor_->getAndResetEvictionVictimMetrics();
        // Revisiting the surviving held head proves the erased boundary was cleared.
        expectEvictionVictimCounters(
            metrics.at(trigger, Tier::DEVICE, CacheGroupType::FULL, true),
            2,
            2,
            5,
            {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, 2}, {EvictionCandidateSkipReason::CACHED_REJECTION, 1}});

        tree_->setEventPublisher(nullptr, {});
        device_pool_->decRef(blocks[0][0]);
        device_pool_->decRef(blocks[1][0]);
        EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 1, device_pool_->freeBlocksNum(), 0).freed, 1u);
        EXPECT_EQ(device_pool_->usedBlocksNum(), 0u);
    }
}

TEST_F(BlockTreeEvictorTest, WatermarkDirectDropResumesAtPromotedParent) {
    // The parent is ordered before, inside, or after the rejected prefix.
    for (const auto& [parent_rank, cached_rejections] : {std::pair<uint64_t, size_t>{5, 2}, {20, 1}, {55, 0}}) {
        SCOPED_TRACE(parent_rank);
        resetGroup();
        evictor_          = evictor_runtime_.make(tree_.get(), makeDeviceOnlyWatermarkConfig(8), nullptr);
        const auto blocks = allocateDeviceBlocksForTest(*group_, 6, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 6u);
        const auto rank = [&](TreeNode* node, uint64_t value) {
            node->group_set_resources[0].candidate_meta.last_access_seq = value;
            evictor_->onMatched(node, 0);
        };
        const auto held_a = insert({100}, {{makeResource(Tier::DEVICE, blocks[0][0])}});
        const auto held_b = insert({200}, {{makeResource(Tier::DEVICE, blocks[1][0])}});
        const auto first  = insert({300}, {{makeResource(Tier::DEVICE, blocks[2][0])}});
        const auto path   = insert(
            {400, 401}, {{makeResource(Tier::DEVICE, blocks[3][0])}, {makeResource(Tier::DEVICE, blocks[4][0])}});
        const auto rival = insert({500}, {{makeResource(Tier::DEVICE, blocks[5][0])}});
        ASSERT_EQ(path.inserted_nodes.size(), 2u);
        rank(insertedNode(held_a), 10);
        rank(insertedNode(held_b), 30);
        rank(insertedNode(first), 40);
        rank(path.inserted_nodes[0], parent_rank);
        rank(path.inserted_nodes[1], 50);
        rank(insertedNode(rival), 60);
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
        device_pool_->incRef(blocks[0][0]);
        device_pool_->incRef(blocks[1][0]);

        std::lock_guard<std::mutex> lock(evictor_runtime_.mutex_);
        const auto&                 heap     = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;
        auto                        recorder = std::make_shared<WatermarkDropRecorder>(heap, blocks.size());
        tree_->setEventPublisher(recorder, group_->groupTags());
        expectDeviceWatermarkDropTo(*evictor_, 0, *device_pool_, 2);
        EXPECT_EQ(recorder->drops,
                  (std::vector<WatermarkDropRecorder::Drop>{{300, true}, {401, true}, {400, true}, {500, true}}));
        EXPECT_FALSE(heap.isSkippingRejectedPrefix());
        EXPECT_EQ(device_pool_->usedBlocksNum(), 2u);
        const auto metrics = evictor_->getAndResetEvictionVictimMetrics();
        expectEvictionVictimCounters(
            metrics.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, true),
            4,
            4,
            6 + cached_rejections,
            {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, 2},
             {EvictionCandidateSkipReason::CACHED_REJECTION, cached_rejections}});

        tree_->setEventPublisher(nullptr, {});
        device_pool_->decRef(blocks[0][0]);
        device_pool_->decRef(blocks[1][0]);
        expectDeviceWatermarkDropTo(*evictor_, 0, *device_pool_, 0);
    }
}

TEST(BlockTreeEvictorCascadeTest, WatermarkDirectDropAccountsForCascadeAndErasesRejectedBoundary) {
    constexpr size_t   linear_id = 2;
    const auto         groups    = makeCascadeGroups(4);
    const auto&        linear    = groups[linear_id];
    const auto&        full      = groups[0];
    const auto&        pool      = linear->devicePools().front();
    const auto&        full_pool = full->devicePools().front();
    BlockTree          tree(groups);
    TestEvictorRuntime runtime;
    auto               evictor = runtime.make(&tree, makeDeviceOnlyWatermarkConfig(8), nullptr);

    const auto blocks      = allocateDeviceBlocksForTest(*linear, 4, BlockTreeRefType::CACHE);
    const auto full_blocks = allocateDeviceBlocksForTest(*full, 1, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 4u);
    ASSERT_EQ(full_blocks.size(), 1u);
    std::vector<std::vector<GroupSetResource>> chain(2, std::vector<GroupSetResource>(groups.size()));
    chain[0][linear_id].device_blocks = blocks[0];
    chain[1][linear_id].device_blocks = blocks[2];
    const auto path                   = tree.insertNode({100, 101}, chain, false, false);
    ASSERT_EQ(path.inserted_nodes.size(), 2u);
    evictor->onInserted(path);
    std::vector<GroupSetResource> first_resources(groups.size());
    first_resources[linear_id].device_blocks = blocks[1];
    first_resources[0].device_blocks         = full_blocks[0];
    const auto first                         = tree.insertNode({200}, {first_resources}, false, false);
    evictor->onInserted(first);
    std::vector<GroupSetResource> last_resources(groups.size());
    last_resources[linear_id].device_blocks = blocks[3];
    const auto last                         = tree.insertNode({300}, {last_resources}, false, false);
    evictor->onInserted(last);
    const auto rank = [&](TreeNode* node, uint64_t value) {
        node->group_set_resources[linear_id].candidate_meta.last_access_seq = value;
        evictor->onMatched(node, linear_id);
    };
    rank(path.inserted_nodes[0], 1);
    rank(insertedNode(first), 2);
    rank(path.inserted_nodes[1], 3);
    rank(insertedNode(last), 4);
    unreferenceDeviceBlocksForTest(*linear, blocks, BlockTreeRefType::CACHE);
    unreferenceDeviceBlocksForTest(*full, full_blocks, BlockTreeRefType::CACHE);
    pool->incRef(blocks[0][0]);

    std::lock_guard<std::mutex> lock(runtime.mutex_);
    const auto&                 heap = evictor->candidatesFor(linear_id, Tier::DEVICE)->heap_;
    auto recorder = std::make_shared<WatermarkDropRecorder>(heap, blocks.size(), [&](CacheKeyType key) {
        if (key == 200) {
            pool->decRef(blocks[0][0]);
        }
    });
    tree.setEventPublisher(recorder, linear->groupTags());
    // The first drop also frees a FULL block in another pool. The second
    // drops the child and cascades to its unmatchable parent, the saved boundary.
    expectDeviceWatermarkDropTo(*evictor, linear_id, *pool, 0);
    EXPECT_EQ(recorder->drops,
              (std::vector<WatermarkDropRecorder::Drop>{{200, true}, {101, true}, {100, true}, {300, true}}));
    const auto metrics = evictor->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(
        metrics.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::LINEAR, true),
        3,
        3,
        4,
        {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, 1}});
    EXPECT_FALSE(heap.isSkippingRejectedPrefix());
    EXPECT_EQ(tree.size(), 0u);
    EXPECT_EQ(pool->usedBlocksNum(), 0u);
    EXPECT_EQ(full_pool->usedBlocksNum(), 0u);
    tree.setEventPublisher(nullptr, {});
}

TEST_F(BlockTreeEvictorTest, WatermarkDirectDropRetriesReleasedCandidateAfterYield) {
    device_pool_ = makeTestDevicePool(8, "device_drop_prefix_continuation");
    ASSERT_NE(device_pool_, nullptr);
    resetGroup();
    evictor_          = evictor_runtime_.make(tree_.get(), makeDeviceOnlyWatermarkConfig(3), nullptr);
    const auto blocks = allocateDeviceBlocksForTest(*group_, 8, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 8u);
    for (size_t i = 0; i < blocks.size(); ++i) {
        insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
    }
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    device_pool_->incRef(blocks[0][0]);

    const auto& heap     = evictor_->candidatesFor(0, Tier::DEVICE)->heap_;
    auto        recorder = std::make_shared<WatermarkDropRecorder>(heap, blocks.size());
    tree_->setEventPublisher(recorder, group_->groupTags());
    const TierWatermark watermark{0.375, 0.75};
    // Each pass owns the cache mutex independently. Release the held candidate
    // between passes to verify that the next pass starts with a fresh prefix.
    EXPECT_TRUE(evictor_->scheduleWatermarkEvictions(Tier::DEVICE, watermark));
    EXPECT_EQ(device_pool_->usedBlocksNum(), 5u);
    EXPECT_FALSE(heap.isSkippingRejectedPrefix());
    {
        std::lock_guard<std::mutex> lock(evictor_runtime_.mutex_);
        ASSERT_TRUE(device_pool_->hasRequestRef(blocks[0][0]));
        device_pool_->decRef(blocks[0][0]);
    }
    EXPECT_FALSE(evictor_->scheduleWatermarkEvictions(Tier::DEVICE, watermark));

    EXPECT_EQ(
        recorder->drops,
        (std::vector<WatermarkDropRecorder::Drop>{{200, true}, {300, true}, {400, true}, {100, false}, {500, false}}));
    EXPECT_EQ(device_pool_->usedBlocksNum(), 3u);
    EXPECT_FALSE(heap.isSkippingRejectedPrefix());
    const auto metrics = evictor_->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(metrics.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, true),
                                 5,
                                 5,
                                 6,
                                 {{EvictionCandidateSkipReason::NOT_RECLAIMABLE, 1}});
    {
        std::lock_guard<std::mutex> lock(evictor_runtime_.mutex_);
        tree_->setEventPublisher(nullptr, {});
        EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 3, device_pool_->freeBlocksNum(), 0).freed, 3u);
        EXPECT_EQ(device_pool_->usedBlocksNum(), 0u);
    }
}

class ReleaseRequestOnDeletePublisher final: public KVCacheEventPublisher {
public:
    ReleaseRequestOnDeletePublisher(DeviceBlockPoolPtr pool, BlockIdxType held_block, CacheKeyType trigger_key):
        pool_(std::move(pool)), held_block_(held_block), trigger_key_(trigger_key) {}

    bool start() noexcept override {
        return true;
    }
    void            stop() noexcept override {}
    PublisherStatus status() const noexcept override {
        return {};
    }
    PublishResult tryPublish(KVCacheEvent event) noexcept override {
        if (!released && event.type == KVCacheEventType::BLOCK_DELETE && event.block_key == trigger_key_) {
            released = true;
            pool_->decRef(held_block_);
        }
        return PublishResult::ACCEPTED;
    }

    bool released{false};

private:
    DeviceBlockPoolPtr pool_;
    BlockIdxType       held_block_;
    CacheKeyType       trigger_key_;
};

TEST_F(BlockTreeEvictorTest, EvictionScanRetriesReleasedPrefixInNextBatch) {
    auto host_pool = makePinnedHostPool(3);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    BlockTreeTaskPool task_pool(/*thread_count=*/1, /*queue_size=*/4, "single_pass_release_retry");
    ASSERT_TRUE(task_pool.start());
    evictor_          = evictor_runtime_.make(tree_.get(), &task_pool);
    const auto blocks = allocateDeviceBlocksForTest(*group_, 3, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 3u);
    std::vector<TreeNode*> nodes;
    for (size_t i = 0; i < blocks.size(); ++i) {
        auto result = insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
        ASSERT_EQ(result.inserted_nodes.size(), 1u);
        nodes.push_back(insertedNode(result));
    }
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    device_pool_->incRef(blocks[0][0]);
    // A reserved device source remains reusable and published until eviction settles.
    // Check that selection emits no deletion, then release the prefix for the next batch.
    auto publisher = std::make_shared<ReleaseRequestOnDeletePublisher>(device_pool_, blocks[0][0], 200);
    evictor_runtime_.transferEngine()->enqueue(false);
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        tree_->setEventPublisher(publisher, group_->groupTags());
        EXPECT_EQ(evictor_->batchEvictLocked(0, Tier::DEVICE, 3), 2u);
        EXPECT_FALSE(publisher->released);
        if (device_pool_->hasRequestRef(blocks[0][0])) {
            device_pool_->decRef(blocks[0][0]);
        }
    }
    task_pool.waitForIdle();
    const auto first_descriptors = evictor_runtime_.transferEngine()->descriptors();
    ASSERT_EQ(first_descriptors.size(), 2u);
    EXPECT_EQ(first_descriptors[0].node, nodes[1]);
    EXPECT_EQ(first_descriptors[1].node, nodes[2]);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 3u);
    const auto first_pass = evictor_->getAndResetEvictionVictimMetrics();
    EXPECT_EQ(first_pass.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false).candidates_sum,
              6u);
    expectEvictionVictimCounters(
        first_pass.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false),
        3,
        2,
        3,
        {{EvictionCandidateSkipReason::REQUEST_REF, 1}});

    evictor_runtime_.transferEngine()->enqueue(false);
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        EXPECT_EQ(evictor_->batchEvictLocked(0, Tier::DEVICE, 1), 1u);
    }
    task_pool.waitForIdle();
    const auto descriptors = evictor_runtime_.transferEngine()->descriptors();
    ASSERT_EQ(descriptors.size(), 3u);
    EXPECT_EQ(descriptors.back().node, nodes[0]);
    const auto next_pass = evictor_->getAndResetEvictionVictimMetrics();
    EXPECT_EQ(next_pass.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false).candidates_sum,
              3u);
    expectEvictionVictimCounters(
        next_pass.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false), 1, 1, 1);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 3u);
    task_pool.shutdown();
}

TEST_F(BlockTreeEvictorTest, ChooseAndReserveVictimsReturnsReservedBatchAndAlignedTimings) {
    auto host_pool = makePinnedHostPool(3);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    const auto blocks = allocateDeviceBlocksForTest(*group_, 3, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 3u);
    std::vector<TreeNode*>     nodes;
    std::vector<CandidateMeta> metadata;
    for (size_t i = 0; i < blocks.size(); ++i) {
        auto result = insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
        ASSERT_EQ(result.inserted_nodes.size(), 1u);
        auto* node               = insertedNode(result);
        auto& meta               = node->group_set_resources[0].candidate_meta;
        meta.tier_enter_time_us  = static_cast<int64_t>((i + 1) * 1000);
        meta.last_access_time_us = meta.tier_enter_time_us + 100;
        nodes.push_back(node);
        metadata.push_back(meta);
    }
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);

    std::lock_guard<std::mutex> lock(*evictor_->mutex_);
    const auto                  empty = chooseAndReserveVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, 0);
    EXPECT_TRUE(empty.descriptors.empty());
    EXPECT_TRUE(empty.timings.empty());
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 3u);
    const auto zero_metrics = evictor_->getAndResetEvictionVictimMetrics();
    EXPECT_FALSE(zero_metrics.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false).observed);
    EXPECT_EQ(zero_metrics.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false).calls, 0u);
    EXPECT_EQ(
        zero_metrics.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false).candidates_sum,
        0u);

    const auto batch = chooseAndReserveVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, 2);
    ASSERT_EQ(batch.descriptors.size(), 2u);
    ASSERT_EQ(batch.timings.size(), batch.descriptors.size());
    const auto selection_metrics = evictor_->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(
        selection_metrics.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false), 2, 2, 2);
    EXPECT_EQ(
        selection_metrics.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false).candidates_sum,
        5u);
    for (size_t i = 0; i < batch.descriptors.size(); ++i) {
        const auto& descriptor = batch.descriptors[i];
        EXPECT_EQ(descriptor.node, nodes[i]);
        EXPECT_EQ(descriptor.source_tier, Tier::DEVICE);
        EXPECT_EQ(descriptor.target_tier, Tier::HOST);
        EXPECT_EQ(descriptor.source_blocks, blocks[i]);
        EXPECT_TRUE(descriptor.target_blocks.empty());
        EXPECT_TRUE(descriptor.isCurrentOwner());
        const auto& resource = nodes[i]->group_set_resources[0];
        EXPECT_EQ(resource.eviction_access_seq, metadata[i].last_access_seq);
        EXPECT_EQ(resource.transfer_state, GroupSetTransferState::EVICTING);
        EXPECT_FALSE(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.contains(nodes[i]));
        EXPECT_EQ(batch.timings[i].tier_enter_time_us, metadata[i].tier_enter_time_us);
        EXPECT_EQ(batch.timings[i].last_access_time_us, metadata[i].last_access_time_us);
        EXPECT_GE(batch.timings[i].selected_time_us, metadata[i].last_access_time_us);
    }
    EXPECT_EQ(host_pool->usedBlocksNum(), 0u);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 1u);
    EXPECT_EQ(nodes[2]->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);

    // The single-victim drop selector remains separate and cannot see the batch's reservations.
    const auto task = chooseDropTaskForTest(*evictor_, 0, Tier::DEVICE);
    ASSERT_TRUE(task.has_value());
    EXPECT_EQ(task->primary_desc.node, nodes[2]);
    EXPECT_EQ(task->primary_desc.target_tier, Tier::NONE);
    evictor_->rollbackTransferLocked(batch.descriptors);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 3u);
    for (size_t i = 0; i < nodes.size(); ++i) {
        EXPECT_EQ(nodes[i]->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
        EXPECT_EQ(nodes[i]->group_set_resources[0].device_blocks, blocks[i]);
        EXPECT_EQ(nodes[i]->group_set_resources[0].candidate_meta.last_access_time_us, metadata[i].last_access_time_us);
    }
    EXPECT_EQ(evictor_->batchDropLocked(0, Tier::DEVICE, 1, device_pool_->freeBlocksNum(), 0).freed, 1u);
    EXPECT_EQ(tree_->size(), 2u);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 2u);
}

TEST_F(BlockTreeEvictorTest, TransferBatchRanksTwoNewlyEligibleParentsAlongsideALeaf) {
    const auto blocks = allocateDeviceBlocksForTest(*group_, 5, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 5u);
    const auto resource    = [&](size_t i) { return makeResource(Tier::DEVICE, blocks[i][0]); };
    const auto first_path  = insert({1, 2}, {{resource(0)}, {resource(1)}});
    const auto second_path = insert({3, 4}, {{resource(2)}, {resource(3)}});
    const auto leaf_path   = insert({5}, {{resource(4)}});
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
    ASSERT_EQ(first_path.inserted_nodes.size(), 2u);
    ASSERT_EQ(second_path.inserted_nodes.size(), 2u);
    ASSERT_EQ(leaf_path.inserted_nodes.size(), 1u);

    const auto set_rank = [](TreeNode* node, uint64_t last_access_seq, uint64_t admission_seq, uint64_t hit_count) {
        auto& meta           = node->group_set_resources[0].candidate_meta;
        meta.last_access_seq = last_access_seq;
        meta.admission_seq   = admission_seq;
        meta.hit_count       = hit_count;
    };
    set_rank(first_path.inserted_nodes[1], 0, 0, 0);
    set_rank(second_path.inserted_nodes[1], 0, 0, 0);
    set_rank(first_path.inserted_nodes[0], 30, 10, 2);
    set_rank(second_path.inserted_nodes[0], 10, 20, 3);
    set_rank(leaf_path.inserted_nodes[0], 20, 30, 1);

    const auto expect_order = [&](EvictionPolicy policy, const CacheKeysType& expected_keys) {
        SCOPED_TRACE(static_cast<int>(policy));
        EvictionCandidates candidates(*tree_, 0, Tier::DEVICE, policy);
        for (TreeNode* node :
             {first_path.inserted_nodes[1], second_path.inserted_nodes[1], leaf_path.inserted_nodes[0]}) {
            candidates.admit(node);
        }
        const auto    batch = candidates.chooseTransferVictims(Tier::HOST, 6, nullptr);
        CacheKeysType selected_keys;
        for (const auto& desc : batch.descriptors) {
            selected_keys.push_back(desc.node->cache_key);
        }
        EXPECT_EQ(selected_keys, expected_keys);
        EXPECT_EQ(candidates.size(), 3u);
    };
    expect_order(EvictionPolicy::LRU, {2, 4, 3, 5, 1});
    expect_order(EvictionPolicy::LFU, {2, 4, 5, 1, 3});
    expect_order(EvictionPolicy::FIFO, {2, 4, 1, 3, 5});
}

TEST_F(BlockTreeEvictorTest, FullParentWaitsForEverySourceTierSiblingInTheSameBatch) {
    constexpr size_t sibling_count = 32;
    resetGroup(makePinnedHostPool(1));
    const auto blocks = allocateDeviceBlocksForTest(*group_, sibling_count + 1, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), sibling_count + 1);
    const auto root_child = insert({1}, {{makeResource(Tier::DEVICE, blocks[0][0])}});
    ASSERT_EQ(root_child.inserted_nodes.size(), 1u);
    auto* parent = insertedNode(root_child);
    for (size_t i = 1; i <= sibling_count; ++i) {
        const auto key   = static_cast<CacheKeyType>(100 + i);
        auto       child = insert({1, key}, {{GroupSetResource{}}, {makeResource(Tier::DEVICE, blocks[i][0])}});
        ASSERT_EQ(child.inserted_nodes.size(), 1u);
    }
    const auto host_block = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(host_block));
    auto host_child = insert({1, 2}, {{GroupSetResource{}}, {makeResource(Tier::HOST, host_block)}});
    ASSERT_EQ(host_child.inserted_nodes.size(), 1u);
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);

    std::lock_guard<std::mutex> lock(*evictor_->mutex_);
    auto                        first = chooseAndReserveVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, 1);
    ASSERT_EQ(first.descriptors.size(), 1u);
    auto rest = chooseAndReserveVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, sibling_count + 1);
    EXPECT_EQ(rest.descriptors.size(), sibling_count - 1);
    for (const auto& desc : rest.descriptors) {
        EXPECT_EQ(desc.node->parent, parent);
        EXPECT_NE(desc.node, first.descriptors.front().node);
    }
    evictor_->rollbackTransferLocked(rest.descriptors);
    evictor_->rollbackTransferLocked(first.descriptors);

    auto together = chooseAndReserveVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, sibling_count + 1);
    ASSERT_EQ(together.descriptors.size(), sibling_count + 1);
    EXPECT_EQ(together.descriptors.back().node, parent);
    evictor_->rollbackTransferLocked(together.descriptors);
}

TEST_F(BlockTreeEvictorTest, ChooseAndReserveVictimsCountsAllStaleEntriesAsOneUnsuccessfulSelection) {
    auto host_pool = makePinnedHostPool(3);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    const auto blocks = allocateDeviceBlocksForTest(*group_, 3, BlockTreeRefType::CACHE);
    ASSERT_EQ(blocks.size(), 3u);
    std::vector<TreeNode*> nodes;
    for (size_t i = 0; i < blocks.size(); ++i) {
        auto result = insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{makeResource(Tier::DEVICE, blocks[i][0])}});
        ASSERT_EQ(result.inserted_nodes.size(), 1u);
        auto* node                                  = insertedNode(result);
        node->group_set_resources[0].transfer_state = GroupSetTransferState::EVICTING;
        nodes.push_back(node);
    }
    unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);

    std::lock_guard<std::mutex> lock(*evictor_->mutex_);
    const auto                  batch = chooseAndReserveVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, 3);
    EXPECT_TRUE(batch.descriptors.empty());
    EXPECT_TRUE(batch.timings.empty());
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 0u);
    const auto  metrics  = evictor_->getAndResetEvictionVictimMetrics();
    const auto& counters = metrics.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false);
    expectEvictionVictimCounters(counters, 1, 0, 3, {{EvictionCandidateSkipReason::INVALID_CANDIDATE, 3}});
    EXPECT_EQ(counters.candidates_sum, 3u);
    // Cleaning stale heap membership must not take over the resource's existing owner.
    for (auto* node : nodes) {
        EXPECT_EQ(node->group_set_resources[0].transfer_state, GroupSetTransferState::EVICTING);
        node->group_set_resources[0].transfer_state = GroupSetTransferState::IDLE;
        evictor_->admitCandidate(node, 0, Tier::DEVICE);
    }
}

TEST(BlockTreeEvictorCascadeTest, NonFullDeviceDropStillProtectsRequestHeldCascade) {
    for (const size_t primary_group_id : {1u, 2u}) {
        SCOPED_TRACE(primary_group_id);
        auto                          groups = makeCascadeGroups();
        BlockTree                     tree(groups);
        TestEvictorRuntime            runtime;
        auto                          evictor = runtime.make(&tree);
        std::vector<GroupSetResource> resources(groups.size());
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto blocks = allocateDeviceBlocksForTest(*groups[i], 1, BlockTreeRefType::CACHE);
            ASSERT_EQ(blocks.size(), 1u);
            resources[i].device_blocks = blocks.front();
        }
        const auto result = tree.insertNode({100}, {resources}, false, false);
        for (size_t i = 0; i < groups.size(); ++i) {
            unreferenceDeviceBlocksForTest(*groups[i], {resources[i].device_blocks}, BlockTreeRefType::CACHE);
        }
        evictor->onInserted(result);
        const auto& full_pool  = groups[0]->devicePools().front();
        const auto  full_block = resources[0].device_blocks.front();
        full_pool->incRef(full_block);

        EXPECT_FALSE(chooseDropTaskForTest(*evictor, primary_group_id, Tier::DEVICE).has_value());
        EXPECT_EQ(tree.size(), 1u);
        EXPECT_EQ(full_pool->refCount(full_block), 2u);
        EXPECT_TRUE(groups[primary_group_id]->devicePools().front()->isAllocated(
            resources[primary_group_id].device_blocks.front()));

        full_pool->decRef(full_block);
        auto device_task = chooseDropTaskForTest(*evictor, primary_group_id, Tier::DEVICE);
        ASSERT_TRUE(device_task.has_value());
        evictor->runDropTask(std::move(*device_task));
        EXPECT_EQ(tree.size(), 0u);
        for (size_t i = 0; i < groups.size(); ++i) {
            EXPECT_FALSE(groups[i]->devicePools().front()->isAllocated(resources[i].device_blocks.front()));
        }
    }
}

TEST(BlockTreeEvictorPrefixTest, ReclaimPrimaryOnlyRetriesCascadeRejectedPrefix) {
    for (const size_t primary_id : {1u, 2u}) {
        SCOPED_TRACE(primary_id);
        auto                                       groups = makeCascadeGroups();
        BlockTree                                  tree(groups);
        TestEvictorRuntime                         runtime;
        auto                                       evictor = runtime.make(&tree);
        std::vector<MultiNodeBlocks>               blocks;
        std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(groups.size()));
        for (size_t id = 0; id < groups.size(); ++id) {
            blocks.push_back(allocateDeviceBlocksForTest(*groups[id], 2, BlockTreeRefType::CACHE));
            ASSERT_EQ(blocks.back().size(), 2u);
            resources[0][id].device_blocks = blocks.back()[0];
            resources[1][id].device_blocks = blocks.back()[1];
        }
        const auto first = tree.insertNode({100}, {resources[0]}, false, false);
        ASSERT_EQ(first.inserted_nodes.size(), 1u);
        evictor->onInserted(first);
        const auto second = tree.insertNode({200}, {resources[1]}, false, false);
        ASSERT_EQ(second.inserted_nodes.size(), 1u);
        evictor->onInserted(second);
        for (size_t id = 0; id < groups.size(); ++id) {
            unreferenceDeviceBlocksForTest(*groups[id], blocks[id], BlockTreeRefType::CACHE);
        }

        const auto& heap = evictor->candidatesFor(primary_id, Tier::DEVICE)->heap_;
        ASSERT_NE(heap.begin(), heap.end());
        ASSERT_EQ(heap.begin()->node, first.inserted_nodes.front());
        const auto& full_pool  = groups[0]->devicePools().front();
        const auto  full_block = blocks[0][0][0];
        full_pool->incRef(full_block);
        std::vector<bool>        prefix_at_settlement;
        ScopedDeviceDropObserver observer(tree, *groups[primary_id], [&](CacheKeyType) {
            prefix_at_settlement.push_back(heap.isSkippingRejectedPrefix());
        });

        // The CASCADE pass rejects the first leaf and drops the second. PRIMARY_ONLY must reconsider the first.
        EXPECT_EQ(reclaimForTest(*evictor, primary_id, 0, 2), 2u);
        EXPECT_EQ(prefix_at_settlement, (std::vector<bool>{true, false}));
        EXPECT_FALSE(heap.isSkippingRejectedPrefix());
        EXPECT_EQ(heap.size(), 0u);
        EXPECT_TRUE(tree.findNode({200}).empty());
        const auto survivor = tree.findNode({100});
        ASSERT_EQ(survivor.size(), 1u);
        for (size_t id = 0; id < groups.size(); ++id) {
            const auto& pool = groups[id]->devicePools().front();
            EXPECT_FALSE(pool->isAllocated(blocks[id][1][0]));
            EXPECT_EQ(pool->isAllocated(blocks[id][0][0]), id != primary_id);
            EXPECT_EQ(survivor.front()->group_set_resources[id].hasTier(Tier::DEVICE), id != primary_id);
        }
        EXPECT_TRUE(full_pool->hasRequestRef(full_block));
        EXPECT_EQ(full_pool->treeRefCount(full_block), 1u);
        full_pool->decRef(full_block);
    }
}

TEST_F(BlockTreeEvictorTest, DeviceWatermarkSkipsHeldMemberAndMigratesIdleCandidate) {
    for (const Tier target_tier : {Tier::HOST}) {
        SCOPED_TRACE(tierName(target_tier));
        device_pool_     = makeTestDevicePool(4, "held_watermark_first_member");
        auto second_pool = makeTestDevicePool(4, "held_watermark_second_member");
        auto host_pool   = target_tier == Tier::HOST ? makePinnedHostPool(2) : nullptr;
        auto disk_pool   = target_tier == Tier::DISK ? makeTestDiskPool(2, "held_watermark_disk") : nullptr;
        ASSERT_NE(device_pool_, nullptr);
        ASSERT_NE(second_pool, nullptr);
        auto policy   = defaultCacheGroupPolicy(CacheGroupType::FULL);
        auto topology = block_transfer_engine_test::makeTestTopology(
            {block_transfer_engine_test::makeTestGroupBase(policy, {0}, 16),
             block_transfer_engine_test::makeTestGroupBase(policy, {1}, 16)});
        group_ = std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{device_pool_, second_pool}, host_pool, disk_pool);
        group_->initialize(0, topology, topology->groupTags(), {}, 0);
        groups_ = {group_};
        tree_   = std::make_unique<BlockTree>(groups_);
        BlockTreeTaskPool task_pool(1, 4, "held_device_watermark");
        ASSERT_TRUE(task_pool.start());
        auto evict_config              = makeEvictorConfig(8);
        evict_config.enable_host_cache = target_tier == Tier::HOST;
        evict_config.enable_disk_cache = target_tier == Tier::DISK;
        evictor_                       = evictor_runtime_.make(tree_.get(), evict_config, &task_pool);

        const MultiNodeBlocks blocks = allocateDeviceBlocksForTest(*group_, 2, BlockTreeRefType::CACHE);
        ASSERT_EQ(blocks.size(), 2u);
        ASSERT_EQ(blocks[0].size(), 2u);
        ASSERT_EQ(blocks[1].size(), 2u);
        for (size_t i = 0; i < blocks.size(); ++i) {
            GroupSetResource resource;
            resource.device_blocks = blocks[i];
            ASSERT_NE(insertedNode(insert({static_cast<CacheKeyType>((i + 1) * 100)}, {{resource}})), nullptr);
        }
        unreferenceDeviceBlocksForTest(*group_, blocks, BlockTreeRefType::CACHE);
        // Only the second member is held; the whole oldest candidate must stay on DEVICE.
        second_pool->incRef(blocks[0][1]);
        second_pool->incRef(blocks[0][1]);
        evictor_runtime_.transferEngine()->enqueue(true);
        evictor_->scheduleWatermarkEvictions(Tier::DEVICE, TierWatermark{0.25, 0.50});
        task_pool.waitForIdle();

        EXPECT_EQ(evictor_runtime_.transferCount(), 1u);
        const auto held_path = tree_->findNode({100});
        const auto idle_path = tree_->findNode({200});
        ASSERT_EQ(held_path.size(), 1u);
        ASSERT_EQ(idle_path.size(), 1u);
        EXPECT_EQ(held_path.back()->group_set_resources[0].getTopTier(), Tier::DEVICE);
        EXPECT_EQ(idle_path.back()->group_set_resources[0].getTopTier(), target_tier);
        EXPECT_EQ(device_pool_->usedBlocksNum(), 1u);
        EXPECT_EQ(second_pool->usedBlocksNum(), 1u);
        EXPECT_EQ(second_pool->refCount(blocks[0][1]), 3u);
        EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 1u);
        EXPECT_FALSE(evictor_->batchEvictLocked(0, Tier::DEVICE, 1));
        second_pool->decRef(blocks[0][1]);
        EXPECT_FALSE(evictor_->batchEvictLocked(0, Tier::DEVICE, 1));
        EXPECT_EQ(evictor_runtime_.transferCount(), 1u);

        second_pool->decRef(blocks[0][1]);
        evictor_runtime_.transferEngine()->enqueue(true);
        EXPECT_TRUE(evictor_->batchEvictLocked(0, Tier::DEVICE, 1));
        task_pool.waitForIdle();
        EXPECT_EQ(evictor_runtime_.transferCount(), 2u);
        EXPECT_EQ(held_path.back()->group_set_resources[0].getTopTier(), target_tier);
        EXPECT_EQ(device_pool_->usedBlocksNum(), 0u);
        EXPECT_EQ(second_pool->usedBlocksNum(), 0u);
        while (auto task = chooseDropTaskForTest(*evictor_, 0, target_tier)) {
            evictor_->runDropTask(std::move(*task));
        }
        task_pool.shutdown();
    }
}

TEST_F(BlockTreeEvictorTest, WatermarkMovesToHostOrDropsWithoutHost) {
    MultiNodeBlocks device_blocks = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
    ASSERT_EQ(device_blocks.size(), 1u);
    const BlockIdxType source = device_blocks.front().front();
    auto               result = insert({100}, {{makeResource(Tier::DEVICE, source)}});
    TreeNode*          node   = insertedNode(result);
    ASSERT_NE(node, nullptr);
    unreferenceDeviceBlocksForTest(*group_, device_blocks, BlockTreeRefType::CACHE);

    auto evict_config                = makeEvictorConfig(8);
    evictor_                         = evictor_runtime_.make(tree_.get(), evict_config, nullptr);
    evictor_->onInserted(result);
    const auto batch = chooseAndReserveVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, 1);
    ASSERT_EQ(batch.descriptors.size(), 1u);
    EXPECT_EQ(batch.descriptors.front().target_tier, Tier::HOST);
    evictor_->rollbackTransferLocked(batch.descriptors);

    evict_config.enable_host_cache = false;
    evictor_                       = evictor_runtime_.make(tree_.get(), evict_config, nullptr);
    evictor_->onInserted(result);
    EXPECT_EQ(evict_config.evictionTarget(Tier::DEVICE), Tier::NONE);

    evict_config.enable_disk_cache    = false;
    evict_config.last_tier_evict_mode = LastTierEvictionMode::WATERMARK;
    evictor_                       = evictor_runtime_.make(tree_.get(), evict_config, nullptr);
    evictor_->onInserted(result);
    ASSERT_NE(evictor_->watermarkStrategy(Tier::DEVICE), nullptr);
    EXPECT_EQ(evictor_->watermarkStrategy(Tier::DEVICE)->targetTier(), Tier::NONE);

    const auto task = chooseDropTaskForTest(*evictor_, 0, Tier::DEVICE);
    ASSERT_TRUE(task.has_value());
    EXPECT_EQ(task->primary_desc.target_tier, Tier::NONE);

    evictor_->scheduleWatermarkEvictions(Tier::DEVICE, TierWatermark{0.001, 0.002});
    EXPECT_FALSE(device_pool_->isAllocated(source));
}

TEST_F(BlockTreeEvictorTest, ChooseVictimSkipsDeviceParentOfLoadingChildUnlessForceDropping) {
    auto host_pool = makePinnedHostPool(1);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);

    const auto device_blocks = device_pool_->malloc(2);
    ASSERT_TRUE(device_blocks.has_value());
    ASSERT_EQ(device_blocks->size(), 2u);
    const BlockIdxType host_block = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(host_block));

    auto path =
        insert({100, 200}, {{makeResource(Tier::DEVICE, (*device_blocks)[0])}, {makeResource(Tier::HOST, host_block)}});
    auto rival = insert({300}, {{makeResource(Tier::DEVICE, (*device_blocks)[1])}});
    ASSERT_EQ(path.inserted_nodes.size(), 2u);
    TreeNode* parent = path.inserted_nodes[0];
    TreeNode* child  = path.inserted_nodes[1];
    ASSERT_NE(insertedNode(rival), nullptr);
    ASSERT_EQ(evictor_->candidateStats().device_candidates, 2u);

    for (GroupSetTransferState state : {GroupSetTransferState::LOAD_PENDING, GroupSetTransferState::LOADING}) {
        child->group_set_resources[0].transfer_state = state;

        auto victim = inspectEvictionCandidate(*evictor_, 0, Tier::DEVICE);
        ASSERT_TRUE(victim.has_value());
        EXPECT_EQ(victim->node, insertedNode(rival));
        EXPECT_EQ(evictor_->candidateStats().device_candidates, 2u);

        BlockTreeEvictor::DropBatchContext context;
        context.watermark_drop = true;
        auto task =
            evictor_->chooseDropTask(0, Tier::DEVICE, context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr);
        ASSERT_TRUE(task.has_value());
        EXPECT_EQ(task->primary_desc.node, parent);
        EXPECT_EQ(evictor_->candidateStats().device_candidates, 2u);
    }

    child->group_set_resources[0].transfer_state = GroupSetTransferState::IDLE;
    const auto victim                            = inspectEvictionCandidate(*evictor_, 0, Tier::DEVICE);
    ASSERT_TRUE(victim.has_value());
    EXPECT_EQ(victim->node, parent);
    const auto selection = evictor_->getAndResetEvictionVictimMetrics();
    expectEvictionVictimCounters(
        selection.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, false),
        3,
        3,
        5,
        {{EvictionCandidateSkipReason::CHILD_LOADING, 2}});
    expectEvictionVictimCounters(
        selection.at(EvictionVictimTrigger::WATERMARK, Tier::DEVICE, CacheGroupType::FULL, true), 2, 2, 2);
}

TEST_F(BlockTreeEvictorTest, ChooseVictimReturnsEmptyWhenAllDeviceCandidatesAreSkipped) {
    auto host_pool = makePinnedHostPool(1);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);

    const auto device_blocks = device_pool_->malloc(1);
    ASSERT_TRUE(device_blocks.has_value());
    ASSERT_EQ(device_blocks->size(), 1u);
    const BlockIdxType host_block = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(host_block));

    auto path = insert({100, 200},
                       {{makeResource(Tier::DEVICE, device_blocks->front())}, {makeResource(Tier::HOST, host_block)}});
    ASSERT_EQ(path.inserted_nodes.size(), 2u);
    TreeNode* parent = path.inserted_nodes[0];
    TreeNode* child  = path.inserted_nodes[1];
    ASSERT_EQ(evictor_->candidateStats().device_candidates, 1u);

    child->group_set_resources[0].transfer_state = GroupSetTransferState::LOAD_PENDING;
    EXPECT_TRUE(chooseAndReserveVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, 1).descriptors.empty());
    EXPECT_EQ(evictor_->candidateStats().device_candidates, 1u);

    const auto task = chooseDropTaskForTest(*evictor_, 0, Tier::DEVICE);
    ASSERT_TRUE(task.has_value());
    EXPECT_EQ(task->primary_desc.node, parent);
    EXPECT_EQ(evictor_->candidateStats().device_candidates, 1u);
}

TEST_F(BlockTreeEvictorTest, MatchRefreshesHeapWithoutAdmittingIntermediateNode) {
    const auto allocated = device_pool_->malloc(3);
    ASSERT_TRUE(allocated.has_value());
    ASSERT_EQ(allocated->size(), 3u);
    const BlockIdxType                         parent_block = (*allocated)[0];
    const BlockIdxType                         leaf_block   = (*allocated)[1];
    const BlockIdxType                         rival_block  = (*allocated)[2];
    std::vector<std::vector<GroupSetResource>> resources    = {{makeResource(Tier::DEVICE, parent_block)},
                                                               {makeResource(Tier::DEVICE, leaf_block)}};
    auto                                       result       = insert({100, 200}, resources);
    ASSERT_EQ(result.inserted_nodes.size(), 2u);
    auto rival = insert({300}, {{makeResource(Tier::DEVICE, rival_block)}});
    ASSERT_NE(insertedNode(rival), nullptr);

    TreeNode* parent = result.inserted_nodes[0];
    TreeNode* leaf   = result.inserted_nodes[1];
    ASSERT_NE(parent, nullptr);
    ASSERT_NE(leaf, nullptr);
    ASSERT_EQ(evictor_->candidateStats().device_candidates, 2u);

    const int64_t  parent_tier_enter_time_us = parent->group_set_resources[0].candidate_meta.tier_enter_time_us;
    const uint64_t access                    = evictor_->nextAccessSeq();
    const int64_t  access_time_us            = currentTimeUs();
    for (TreeNode* node : {parent, leaf}) {
        CandidateMeta& meta        = node->group_set_resources[0].candidate_meta;
        meta.last_access_seq       = access;
        meta.last_access_time_us   = access_time_us;
        meta.tier_last_hit_time_us = access_time_us;
        meta.hit_count             = 1;
        evictor_->onMatched(node, 0);
        EXPECT_EQ(meta.last_access_seq, access);
        EXPECT_EQ(meta.last_access_time_us, access_time_us);
        EXPECT_EQ(meta.tier_last_hit_time_us, access_time_us);
    }
    EXPECT_EQ(evictor_->access_seq_, access);

    const auto parent_meta = parent->group_set_resources[0].candidate_meta;
    const auto leaf_meta   = leaf->group_set_resources[0].candidate_meta;
    EXPECT_EQ(parent_meta.last_access_seq, leaf_meta.last_access_seq);
    EXPECT_EQ(parent_meta.tier_enter_time_us, parent_tier_enter_time_us);
    EXPECT_EQ(parent_meta.last_access_time_us, leaf_meta.last_access_time_us);
    EXPECT_GE(parent_meta.last_access_time_us, parent_tier_enter_time_us);
    EXPECT_EQ(parent_meta.hit_count, 1u);
    EXPECT_EQ(leaf_meta.hit_count, 1u);
    EXPECT_EQ(evictor_->candidateStats().device_candidates, 2u);

    const MultiNodeResource leaf_resource{0, Tier::DEVICE, {{leaf, {leaf_block}}}};
    evictor_->suspendCandidate(leaf, 0, Tier::DEVICE);
    leaf->group_set_resources[0].evictFromTier(Tier::DEVICE);
    group_->unreferenceBlocks(leaf_resource, BlockTreeRefType::CACHE);
    tree_->removeNodeAndEmptyAncestors(leaf);
    evictor_->updateFullCandidate(parent);

    ASSERT_EQ(evictor_->candidateStats().device_candidates, 2u);
    auto victim = inspectEvictionCandidate(*evictor_, 0, Tier::DEVICE);
    ASSERT_TRUE(victim.has_value());
    EXPECT_EQ(victim->node, insertedNode(rival));
    EXPECT_EQ(parent->group_set_resources[0].candidate_meta.last_access_seq, parent_meta.last_access_seq);
    EXPECT_EQ(parent->group_set_resources[0].candidate_meta.hit_count, parent_meta.hit_count);

    const MultiNodeResource parent_resource{0, Tier::DEVICE, {{parent, {parent_block}}}};
    evictor_->suspendCandidate(parent, 0, Tier::DEVICE);
    parent->group_set_resources[0].evictFromTier(Tier::DEVICE);
    group_->unreferenceBlocks(parent_resource, BlockTreeRefType::CACHE);
    const MultiNodeResource rival_resource{0, Tier::DEVICE, {{insertedNode(rival), {rival_block}}}};
    evictor_->suspendCandidate(insertedNode(rival), 0, Tier::DEVICE);
    insertedNode(rival)->group_set_resources[0].evictFromTier(Tier::DEVICE);
    group_->unreferenceBlocks(rival_resource, BlockTreeRefType::CACHE);
}

TEST_F(BlockTreeEvictorTest, ExistingGroupFillAdmitsChildAndRemovesFullParentCandidate) {
    const auto allocated = device_pool_->malloc(2);
    ASSERT_TRUE(allocated.has_value());
    ASSERT_EQ(allocated->size(), 2u);
    const BlockIdxType parent_block = (*allocated)[0];
    const BlockIdxType child_block  = (*allocated)[1];

    BlockTreeInsertResult parent_result = insert({100}, {{makeResource(Tier::DEVICE, parent_block)}});
    ASSERT_NE(insertedNode(parent_result), nullptr);
    ASSERT_EQ(evictor_->candidateStats().device_candidates, 1u);

    GroupSetResource empty_resource;
    empty_resource.device_blocks = {NULL_BLOCK_IDX};
    BlockTreeInsertResult empty_child =
        tree_->insertNode({100, 200},
                          {{makeResource(Tier::DEVICE, parent_block)}, {empty_resource}},
                          /*collect_path=*/false,
                          /*is_resident=*/false);
    evictor_->onInserted(empty_child);
    ASSERT_NE(insertedNode(empty_child), nullptr);
    ASSERT_EQ(evictor_->candidateStats().device_candidates, 1u);

    const BlockTreeInsertResult fill_result =
        insert({100, 200}, {{makeResource(Tier::DEVICE, parent_block)}, {makeResource(Tier::DEVICE, child_block)}});
    ASSERT_TRUE(fill_result.inserted_nodes.empty());
    ASSERT_EQ(fill_result.adopted_nodes.size(), 1u);
    EXPECT_EQ(fill_result.adopted_nodes.front().first, insertedNode(empty_child));

    EXPECT_EQ(evictor_->candidateStats().device_candidates, 1u);
    const std::optional<TransferDescriptor> victim = inspectEvictionCandidate(*evictor_, 0, Tier::DEVICE);
    ASSERT_TRUE(victim.has_value());
    EXPECT_EQ(victim->node, insertedNode(empty_child));
    EXPECT_EQ(victim->source_blocks, (std::vector<BlockIdxType>{child_block}));
}

TEST_F(BlockTreeEvictorTest, ExtraTreeReferencesKeepCandidateEligible) {
    auto host_pool = makePinnedHostPool(1);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);

    const BlockIdxType block = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(block));
    ASSERT_EQ(host_pool->treeRefCount(block), 1u);

    auto result = insert({100}, {{makeResource(Tier::HOST, block)}});
    ASSERT_NE(insertedNode(result), nullptr);
    ASSERT_EQ(evictor_->candidateStats().host_candidates, 1u);

    MultiNodeResource match_set{0, Tier::HOST, {{insertedNode(result), {block}}}};
    group_->referenceBlocks(match_set, BlockTreeRefType::LOAD);
    group_->referenceBlocks(match_set, BlockTreeRefType::LOAD);
    ASSERT_EQ(host_pool->treeRefCount(block), 3u);

    auto victim = inspectEvictionCandidate(*evictor_, 0, Tier::HOST);
    ASSERT_TRUE(victim.has_value());
    EXPECT_EQ(victim->node, insertedNode(result));
    EXPECT_EQ(victim->target_tier, Tier::DISK);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 1u);

    group_->unreferenceBlocks(match_set, BlockTreeRefType::LOAD);
    EXPECT_EQ(host_pool->treeRefCount(block), 2u);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 1u);

    group_->unreferenceBlocks(match_set, BlockTreeRefType::LOAD);
    EXPECT_EQ(host_pool->treeRefCount(block), 1u);
    ASSERT_EQ(evictor_->candidateStats().host_candidates, 1u);

    victim = inspectEvictionCandidate(*evictor_, 0, Tier::HOST);
    ASSERT_TRUE(victim.has_value());
    EXPECT_EQ(victim->node, insertedNode(result));
    EXPECT_EQ(victim->target_tier, Tier::DISK);

    insertedNode(result)->group_set_resources[0].host_block = NULL_BLOCK_IDX;
    group_->unreferenceBlocks(Tier::HOST, {block}, BlockTreeRefType::CACHE);
}

TEST_F(BlockTreeEvictorTest, EvictionPreparationPreservesExistingLoadReference) {
    auto host_pool = makePinnedHostPool(1);
    auto disk_pool = makeTestDiskPool(1, "block_tree_evictor_pin");
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    resetGroup(host_pool, disk_pool);

    const BlockIdxType source = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(source));
    auto result = insert({100}, {{makeResource(Tier::HOST, source)}});
    ASSERT_NE(insertedNode(result), nullptr);

    MultiNodeResource pin{0, Tier::HOST, {{insertedNode(result), {source}}}};
    group_->referenceBlocks(pin, BlockTreeRefType::LOAD);
    ASSERT_EQ(host_pool->treeRefCount(source), 2u);

    const auto batch = chooseAndReserveVictimsForTest(*evictor_, 0, Tier::HOST, Tier::DISK, 1);
    ASSERT_EQ(batch.descriptors.size(), 1u);
    EXPECT_EQ(batch.descriptors.front().node, insertedNode(result));
    EXPECT_EQ(batch.descriptors.front().source_blocks, (BlockIndicesType{source}));
    EXPECT_EQ(insertedNode(result)->group_set_resources[0].transfer_state, GroupSetTransferState::EVICTING);
    EXPECT_FALSE(insertedNode(result)->group_set_resources[0].transfer_detached);
    EXPECT_EQ(insertedNode(result)->group_set_resources[0].host_block, source);
    EXPECT_EQ(host_pool->treeRefCount(source), 2u);
    EXPECT_EQ(disk_pool->freeBlocksNum(), 1u);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 0u);
    EXPECT_EQ(evictor_runtime_.transferCount(), 0u);

    evictor_->rollbackTransferLocked(batch.descriptors);
    EXPECT_EQ(insertedNode(result)->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
    group_->unreferenceBlocks(pin, BlockTreeRefType::LOAD);
    EXPECT_EQ(host_pool->treeRefCount(source), 1u);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 1u);

    insertedNode(result)->group_set_resources[0].host_block = NULL_BLOCK_IDX;
    group_->unreferenceBlocks(Tier::HOST, {source}, BlockTreeRefType::CACHE);
    EXPECT_EQ(host_pool->freeBlocksNum(), 1u);
}

TEST_F(BlockTreeEvictorTest, ChooseVictimPreservesLoadOwner) {
    auto host_pool = makePinnedHostPool(1);
    auto disk_pool = makeTestDiskPool(1, "block_tree_evictor_load");
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    resetGroup(host_pool, disk_pool);

    const BlockIdxType source = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(source));
    auto result = insert({100}, {{makeResource(Tier::HOST, source)}});
    ASSERT_NE(insertedNode(result), nullptr);
    ASSERT_TRUE(reserveAndBeginLoad(insertedNode(result), 0, Tier::HOST));
    ASSERT_EQ(insertedNode(result)->group_set_resources[0].transfer_state, GroupSetTransferState::LOADING);
    EXPECT_TRUE(chooseAndReserveVictimsForTest(*evictor_, 0, Tier::HOST, Tier::DISK, 1).descriptors.empty());
    EXPECT_EQ(insertedNode(result)->group_set_resources[0].transfer_state, GroupSetTransferState::LOADING);
    EXPECT_EQ(insertedNode(result)->group_set_resources[0].host_block, source);
    EXPECT_EQ(host_pool->treeRefCount(source), 1u);
    EXPECT_EQ(disk_pool->freeBlocksNum(), 1u);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 0u);
    EXPECT_EQ(evictor_runtime_.transferCount(), 0u);

    settleLoad(insertedNode(result), 0, false);
    EXPECT_EQ(insertedNode(result)->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 1u);

    insertedNode(result)->group_set_resources[0].host_block = NULL_BLOCK_IDX;
    group_->unreferenceBlocks(Tier::HOST, {source}, BlockTreeRefType::CACHE);
}

TEST_F(BlockTreeEvictorTest, ChooseVictimPreservesExistingEvictionOwnerAndTarget) {
    auto host_pool = makePinnedHostPool(1);
    auto disk_pool = makeTestDiskPool(1, "block_tree_evictor_eviction");
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    resetGroup(host_pool, disk_pool);

    const BlockIdxType source = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(source));
    auto result = insert({100}, {{makeResource(Tier::HOST, source)}});
    ASSERT_NE(insertedNode(result), nullptr);

    TransferDescriptor owner(insertedNode(result),
                             /*group_set_id=*/0,
                             /*path_index=*/0,
                             Tier::HOST,
                             Tier::DISK,
                             insertedNode(result)->group_set_resources[0].getBlocks(Tier::HOST),
                             /*initial_owner=*/true);
    owner.target_blocks = {allocateBlockForTest(*group_, Tier::DISK, BlockTreeRefType::EVICT)};
    ASSERT_FALSE(isNullBlockIdx(owner.target_blocks.front()));
    reserveEvictionSourceForTest(*evictor_, owner);
    const BlockIdxType owner_target = owner.target_blocks[0];
    ASSERT_EQ(insertedNode(result)->group_set_resources[0].transfer_state, GroupSetTransferState::EVICTING);

    EXPECT_TRUE(chooseAndReserveVictimsForTest(*evictor_, 0, Tier::HOST, Tier::DISK, 1).descriptors.empty());
    EXPECT_EQ(insertedNode(result)->group_set_resources[0].transfer_state, GroupSetTransferState::EVICTING);
    EXPECT_EQ(insertedNode(result)->group_set_resources[0].host_block, source);
    EXPECT_TRUE(disk_pool->isAllocated(owner_target));
    EXPECT_EQ(disk_pool->treeRefCount(owner_target), 1u);
    EXPECT_EQ(disk_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 1u);
    EXPECT_EQ(disk_pool->referencedBlocksNum(BlockTreeRefType::CACHE), 0u);
    EXPECT_EQ(disk_pool->freeBlocksNum(), 0u);
    EXPECT_EQ(evictor_runtime_.transferCount(), 0u);

    BlockTreeEvictorTestPeer::rollbackDesc(*evictor_, owner);
    EXPECT_EQ(insertedNode(result)->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(host_pool->treeRefCount(source), 1u);
    EXPECT_FALSE(disk_pool->isAllocated(owner_target));
    EXPECT_EQ(disk_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    EXPECT_EQ(disk_pool->freeBlocksNum(), 1u);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 1u);

    insertedNode(result)->group_set_resources[0].host_block = NULL_BLOCK_IDX;
    group_->unreferenceBlocks(Tier::HOST, {source}, BlockTreeRefType::CACHE);
}

TEST_F(BlockTreeEvictorTest, ChooseVictimRejectsSourceTierChangedByLoad) {
    auto host_pool = makePinnedHostPool(1);
    auto disk_pool = makeTestDiskPool(1, "block_tree_evictor_tier_change");
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    resetGroup(host_pool, disk_pool);

    const BlockIdxType source = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(source));
    auto result = insert({100}, {{makeResource(Tier::HOST, source)}});
    ASSERT_NE(insertedNode(result), nullptr);
    ASSERT_TRUE(reserveAndBeginLoad(insertedNode(result), 0, Tier::HOST));
    auto&           resource   = insertedNode(result)->group_set_resources[0];
    MultiNodeBlocks device_set = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
    ASSERT_EQ(device_set.size(), 1u);
    ASSERT_EQ(device_set.front().size(), 1u);
    const BlockIdxType device_block = device_set.front().front();
    resource.setBlocks(Tier::DEVICE, device_set.front());
    group_->unreferenceBlocks(MultiNodeResource{0, Tier::HOST, {{insertedNode(result), {source}}}},
                              BlockTreeRefType::CACHE);
    resource.evictFromTier(Tier::HOST);
    settleLoad(insertedNode(result), 0, true);
    ASSERT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
    ASSERT_EQ(resource.device_blocks, (std::vector<BlockIdxType>{device_block}));
    ASSERT_FALSE(host_pool->isAllocated(source));

    EXPECT_TRUE(chooseAndReserveVictimsForTest(*evictor_, 0, Tier::HOST, Tier::DISK, 1).descriptors.empty());
    EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(resource.device_blocks, (std::vector<BlockIdxType>{device_block}));
    EXPECT_FALSE(resource.hasTier(Tier::HOST));
    EXPECT_EQ(disk_pool->freeBlocksNum(), 1u);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 0u);
    EXPECT_EQ(evictor_->candidateStats().device_candidates, 1u);
    EXPECT_EQ(evictor_runtime_.transferCount(), 0u);

    resource.evictFromTier(Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*group_, device_set, BlockTreeRefType::CACHE);
}

TEST_F(BlockTreeEvictorTest, ChooseVictimSkipsFullNodeThatBecameNonLeaf) {
    auto host_pool = makePinnedHostPool(2);
    auto disk_pool = makeTestDiskPool(1, "block_tree_evictor_topology");
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    resetGroup(host_pool, disk_pool);

    const BlockIdxType parent_source = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    const BlockIdxType child_source  = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(parent_source));
    ASSERT_FALSE(isNullBlockIdx(child_source));
    auto parent_result = insert({100}, {{makeResource(Tier::HOST, parent_source)}});
    ASSERT_NE(insertedNode(parent_result), nullptr);
    const std::vector<std::vector<GroupSetResource>> child_resources = {{makeResource(Tier::HOST, parent_source)},
                                                                        {makeResource(Tier::HOST, child_source)}};
    // The duplicate entry reuses a tree-owned block, so it needs its own seed hold
    // for the release below to stay balanced.
    group_->referenceBlocks(MultiNodeResource{0, Tier::HOST, {{nullptr, {parent_source}}}}, BlockTreeRefType::CACHE);
    auto child_result = tree_->insertNode({100, 101}, child_resources, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(groups_, child_resources);
    evictor_->onInserted(child_result);
    ASSERT_NE(insertedNode(child_result), nullptr);
    ASSERT_FALSE(tree_->isLeafAtTier(insertedNode(parent_result), 0, Tier::HOST));

    auto victim = inspectEvictionCandidate(*evictor_, 0, Tier::HOST);
    ASSERT_TRUE(victim.has_value());
    EXPECT_EQ(victim->node, insertedNode(child_result));
    EXPECT_EQ(insertedNode(parent_result)->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(insertedNode(parent_result)->group_set_resources[0].host_block, parent_source);
    EXPECT_EQ(host_pool->treeRefCount(parent_source), 1u);
    EXPECT_EQ(disk_pool->freeBlocksNum(), 1u);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 1u);
    EXPECT_EQ(evictor_runtime_.transferCount(), 0u);

    insertedNode(parent_result)->group_set_resources[0].host_block = NULL_BLOCK_IDX;
    insertedNode(child_result)->group_set_resources[0].host_block  = NULL_BLOCK_IDX;
    group_->unreferenceBlocks(Tier::HOST, {parent_source}, BlockTreeRefType::CACHE);
    group_->unreferenceBlocks(Tier::HOST, {child_source}, BlockTreeRefType::CACHE);
}

TEST_F(BlockTreeEvictorTest, LoadingStateExcludesAndIdleStateReadmitsSource) {
    auto host_pool = makePinnedHostPool(1);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    const BlockIdxType source = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(source));
    auto result = insert({100}, {{makeResource(Tier::HOST, source)}});
    ASSERT_NE(insertedNode(result), nullptr);
    auto& resource = insertedNode(result)->group_set_resources[0];
    ASSERT_EQ(evictor_->candidateStats().host_candidates, 1u);

    EXPECT_TRUE(reserveAndBeginLoad(insertedNode(result), 0, Tier::HOST));
    EXPECT_EQ(resource.transfer_state, GroupSetTransferState::LOADING);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 0u);

    settleLoad(insertedNode(result), 0, false);
    EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 1u);
    EXPECT_EQ(evictor_->candidateStats().device_candidates, 0u);
}

TEST_F(BlockTreeEvictorTest, LoadSuccessAdmitsOnlyStableDeviceResource) {
    auto host_pool = makePinnedHostPool(1);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    const BlockIdxType source = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_NE(source, NULL_BLOCK_IDX);
    auto result = insert({100}, {{makeResource(Tier::HOST, source)}});
    ASSERT_NE(insertedNode(result), nullptr);
    auto& resource = insertedNode(result)->group_set_resources[0];

    ASSERT_TRUE(reserveAndBeginLoad(insertedNode(result), 0, Tier::HOST));
    MultiNodeBlocks device_set = allocateDeviceBlocksForTest(*group_, 1, BlockTreeRefType::CACHE);
    ASSERT_EQ(device_set.size(), 1u);
    ASSERT_EQ(device_set.front().size(), 1u);
    group_->unreferenceBlocks(MultiNodeResource{0, Tier::HOST, {{insertedNode(result), {source}}}},
                              BlockTreeRefType::CACHE);
    resource.evictFromTier(Tier::HOST);
    resource.setBlocks(Tier::DEVICE, device_set.front());
    settleLoad(insertedNode(result), 0, true);

    EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 0u);
    EXPECT_EQ(evictor_->candidateStats().device_candidates, 1u);

    auto victim = inspectEvictionCandidate(*evictor_, 0, Tier::DEVICE);
    ASSERT_TRUE(victim.has_value());
    EXPECT_EQ(victim->node, insertedNode(result));

    resource.evictFromTier(Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*group_, device_set, BlockTreeRefType::CACHE);
}

TEST_F(BlockTreeEvictorTest, BatchSettlementRefreshesSharedParentAfterEviction) {
    auto host_pool = makePinnedHostPool(2);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    const auto blocks = device_pool_->malloc(3);
    ASSERT_TRUE(blocks.has_value());
    ASSERT_EQ(blocks->size(), 3u);
    const auto parent_resource = makeResource(Tier::DEVICE, (*blocks)[0]);
    auto       result          = insert({100, 200}, {{parent_resource}, {makeResource(Tier::DEVICE, (*blocks)[1])}});
    ASSERT_EQ(result.inserted_nodes.size(), 2u);
    TreeNode* const parent = result.inserted_nodes[0];
    insert({100, 300}, {{parent_resource}, {makeResource(Tier::DEVICE, (*blocks)[2])}});
    ASSERT_EQ(evictor_->candidateStats().device_candidates, 2u);

    const auto task = prepareTransferForTest(*evictor_, 0, Tier::DEVICE, 2);
    ASSERT_TRUE(task.has_value());
    const auto descs = task->descriptors();
    ASSERT_EQ(descs.size(), 2u);
    for (const auto& desc : descs) {
        EXPECT_NE(desc.node, parent);
    }
    evictor_->commitTransferLocked(descs);

    EXPECT_EQ(tree_->size(), 3u);
    EXPECT_EQ(tree_->findNode({100, 200}).size(), 2u);
    EXPECT_EQ(tree_->findNode({100, 300}).size(), 2u);
    EXPECT_EQ(evictor_->candidateNodes(/*group_set_id=*/0, Tier::DEVICE), (std::vector<TreeNode*>{parent}));
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 2u);
    EXPECT_EQ(device_pool_->usedBlocksNum(), 1u);
    EXPECT_EQ(host_pool->usedBlocksNum(), 2u);
}

TEST(BlockTreeEvictorPolicyTest, CorruptionPrunesEmptyLinearAncestorsLikeOrdinaryEviction) {
    for (bool corrupted : {false, true}) {
        SCOPED_TRACE(corrupted);
        auto device_pool = makeTestDevicePool(1, "linear_empty_ancestor");
        auto host_pool   = makePinnedHostPool(2);
        ASSERT_NE(device_pool, nullptr);
        ASSERT_NE(host_pool, nullptr);
        auto group = std::make_shared<LinearGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, host_pool, nullptr);
        initializeGroups(
            {group},
            {device_pool},
            {block_transfer_engine_test::makeTestGroupBase(defaultCacheGroupPolicy(CacheGroupType::LINEAR), {0}, 16)});
        const std::vector<GroupSetPtr> groups{group};
        BlockTree                      tree(groups);
        TestEvictorRuntime             runtime;
        auto                           evict_config = makeEvictorConfig(8);
        evict_config.device_eviction_policy         = EvictionPolicy::FIFO;
        evict_config.host_eviction_policy           = EvictionPolicy::FIFO;
        auto       evictor                          = runtime.make(&tree, evict_config, nullptr);
        const auto blocks = allocateBlocksForTest(*group, 2, Tier::HOST, BlockTreeRefType::CACHE);
        ASSERT_TRUE(blocks.has_value());
        const std::vector<std::vector<GroupSetResource>> resources{{makeResource(Tier::HOST, (*blocks)[0])},
                                                                   {makeResource(Tier::HOST, (*blocks)[1])}};
        auto inserted = tree.insertNode({100, 200}, resources, false, false);
        releaseLowerTierSeedRefs(groups, resources);
        evictor->onInserted(inserted);
        ASSERT_EQ(inserted.inserted_nodes.size(), 2u);
        TreeNode* parent = inserted.inserted_nodes[0];
        TreeNode* child  = inserted.inserted_nodes[1];

        // LINEAR eviction can remove an interior state while the tail is still reusable.
        auto host_task = chooseDropTaskForTest(*evictor, 0, Tier::HOST);
        ASSERT_TRUE(host_task.has_value());
        evictor->runDropTask(std::move(*host_task));
        ASSERT_EQ(tree.size(), 2u);
        EXPECT_TRUE(parent->group_set_resources[0].is_empty());
        auto validator = group->createMatchValidator();
        EXPECT_FALSE(validator->validate(parent->group_set_resources[0]));
        EXPECT_TRUE(validator->validate(child->group_set_resources[0]));

        if (corrupted) {
            // A failed load has returned its source to IDLE before invalidating it.
            evictor->invalidateSources({{{100, 200}, 0, Tier::HOST}});
            EXPECT_FALSE(host_pool->isAllocated((*blocks)[1]));
        } else {
            auto host_task = chooseDropTaskForTest(*evictor, 0, Tier::HOST);
            ASSERT_TRUE(host_task.has_value());
            evictor->runDropTask(std::move(*host_task));
        }
        EXPECT_EQ(tree.size(), 0u);
        EXPECT_EQ(host_pool->usedBlocksNum(), 0u);
        EXPECT_EQ(evictor->candidateCount(0, Tier::HOST), 0u);
    }
}

TEST_F(BlockTreeEvictorTest, InvalidationDropsFullParentBeforeChildAndKeepsOtherBranch) {
    auto host_pool = makePinnedHostPool(3);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    const auto blocks = allocateBlocksForTest(*group_, 3, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_TRUE(blocks.has_value());
    auto path =
        insert({100, 200}, {{makeResource(Tier::HOST, (*blocks)[0])}, {makeResource(Tier::HOST, (*blocks)[1])}});
    auto healthy = insert({900}, {{makeResource(Tier::HOST, (*blocks)[2])}});
    ASSERT_EQ(path.inserted_nodes.size(), 2u);
    ASSERT_FALSE(tree_->isLeafAtTier(path.inserted_nodes.front(), 0, Tier::HOST));

    // The first ordinary FULL drop destroys the later snapshot's node.
    evictor_->invalidateSources({{{100}, 0, Tier::HOST}, {{100, 200}, 0, Tier::HOST}, {{100}, 0, Tier::HOST}});

    EXPECT_TRUE(tree_->findNode({100}).empty());
    EXPECT_EQ(tree_->findNode({900}), healthy.inserted_nodes);
    EXPECT_EQ(tree_->size(), 1u);
    EXPECT_FALSE(host_pool->isAllocated((*blocks)[0]));
    EXPECT_FALSE(host_pool->isAllocated((*blocks)[1]));
    EXPECT_TRUE(host_pool->isAllocated((*blocks)[2]));
    EXPECT_EQ(evictor_->candidateCount(0, Tier::HOST), 1u);
}

TEST_F(BlockTreeEvictorTest, InvalidationPrunesSharedEmptyAncestorsAndKeepsOtherBranch) {
    auto host_pool = makePinnedHostPool(3);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    const auto blocks = allocateBlocksForTest(*group_, 3, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_TRUE(blocks.has_value());
    auto                                       healthy = insert({900}, {{makeResource(Tier::HOST, (*blocks)[0])}});
    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(1));
    resources[2][0].host_block = (*blocks)[1];
    insert({100, 200, 201}, resources);
    resources[2][0].host_block = (*blocks)[2];
    insert({100, 200, 202}, resources);

    evictor_->invalidateSources(
        {{{100, 200, 201}, 0, Tier::HOST}, {{100, 200, 202}, 0, Tier::HOST}, {{100, 200, 201}, 0, Tier::HOST}});

    EXPECT_TRUE(tree_->findNode({100}).empty());
    EXPECT_EQ(tree_->size(), 1u);
    EXPECT_EQ(tree_->findNode({900}), healthy.inserted_nodes);
    EXPECT_TRUE(host_pool->isAllocated((*blocks)[0]));
    EXPECT_FALSE(host_pool->isAllocated((*blocks)[1]));
    EXPECT_FALSE(host_pool->isAllocated((*blocks)[2]));
    EXPECT_EQ(evictor_->candidateCount(0, Tier::HOST), 1u);
}

TEST(BlockTreeEvictorPolicyTest, InvalidationChildRemovesAncestorBeforeItsSnapshot) {
    const auto                                 groups = makeCascadeGroups();
    BlockTree                                  tree(groups);
    TestEvictorRuntime                         runtime;
    auto                                       evictor = runtime.make(&tree);
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(groups.size()));
    const auto parent_block = allocateBlockForTest(*groups[0], Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(parent_block));
    resources[0][0].host_block = parent_block;
    for (size_t group = 0; group < groups.size(); ++group) {
        resources[1][group].host_block = allocateBlockForTest(*groups[group], Tier::HOST, BlockTreeRefType::CACHE);
        ASSERT_FALSE(isNullBlockIdx(resources[1][group].host_block));
    }
    const auto inserted = tree.insertNode({100, 200}, resources, false, false);
    releaseLowerTierSeedRefs(groups, resources);
    evictor->onInserted(inserted);
    ASSERT_EQ(inserted.inserted_nodes.size(), 2u);

    // The parent has no reusable SWA/LINEAR endpoint, so dropping the child also drops its FULL block.
    evictor->invalidateSources({{{100, 200}, 0, Tier::HOST}, {{100}, 0, Tier::HOST}, {{100, 200}, 1, Tier::HOST}});

    EXPECT_TRUE(tree.findNode({100, 200}).empty());
    EXPECT_EQ(tree.size(), 0u);
    for (const auto& group : groups) {
        EXPECT_EQ(group->hostPool()->usedBlocksNum(), 0u);
    }
}

TEST(BlockTreeEvictorPolicyTest, InvalidationHandlesMultipleGroupsAndDuplicateSnapshotsOnOneNode) {
    CascadeTestEnvironment environment;
    ASSERT_TRUE(environment.init());

    environment.evictor_->invalidateSources(
        {{{100}, 0, Tier::HOST}, {{100}, 1, Tier::HOST}, {{100}, 2, Tier::HOST}, {{100}, 0, Tier::HOST}});

    EXPECT_TRUE(environment.tree_->findNode({100}).empty());
    environment.expectAllPoolsFree();
    EXPECT_EQ(environment.evictor_->candidateStats().host_candidates, 0u);
}

TEST_F(BlockTreeEvictorTest, InvalidationRequiresCompletePathAndMatchingSourceTier) {
    auto host_pool = makePinnedHostPool(1);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    const auto block = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(block));
    auto inserted = insert({100}, {{makeResource(Tier::HOST, block)}});

    evictor_->invalidateSources({{{100, 200}, 0, Tier::HOST}, {{900}, 0, Tier::HOST}, {{100}, 0, Tier::DISK}});

    EXPECT_EQ(tree_->findNode({100}), inserted.inserted_nodes);
    EXPECT_EQ(tree_->size(), 1u);
    EXPECT_TRUE(host_pool->isAllocated(block));
    EXPECT_EQ(evictor_->candidateCount(0, Tier::HOST), 1u);
}

TEST(BlockTreeEvictorPolicyTest, InvalidationOfInteriorSwaUsesOrdinaryDropCascades) {
    const auto                                 groups = makeCascadeGroups();
    BlockTree                                  tree(groups);
    TestEvictorRuntime                         runtime;
    auto                                       evictor = runtime.make(&tree);
    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(groups.size()));
    for (auto& node_resources : resources) {
        for (size_t group = 0; group < groups.size(); ++group) {
            node_resources[group].host_block =
                allocateBlockForTest(*groups[group], Tier::HOST, BlockTreeRefType::CACHE);
            ASSERT_FALSE(isNullBlockIdx(node_resources[group].host_block));
        }
    }
    const auto inserted = tree.insertNode({100, 200, 300}, resources, false, false);
    releaseLowerTierSeedRefs(groups, resources);
    evictor->onInserted(inserted);
    ASSERT_EQ(inserted.inserted_nodes.size(), 3u);

    // SWA drops the same-node LINEAR resource; FULL and both descendants stay reusable.
    evictor->invalidateSources({{{100}, 1, Tier::HOST}, {{100}, 1, Tier::HOST}, {{100}, 2, Tier::HOST}});

    EXPECT_EQ(tree.findNode({100, 200, 300}), inserted.inserted_nodes);
    EXPECT_TRUE(inserted.inserted_nodes[0]->group_set_resources[0].hasTier(Tier::HOST));
    EXPECT_TRUE(inserted.inserted_nodes[0]->group_set_resources[1].is_empty());
    EXPECT_TRUE(inserted.inserted_nodes[0]->group_set_resources[2].is_empty());
    for (size_t depth = 0; depth < resources.size(); ++depth) {
        for (size_t group = 0; group < groups.size(); ++group) {
            EXPECT_EQ(groups[group]->hostPool()->isAllocated(resources[depth][group].host_block),
                      depth > 0 || group == 0);
        }
    }
}

TEST_F(BlockTreeEvictorTest, InvalidationDetachesBusyDescendantAndReclaimsAfterDuplicateSettlement) {
    auto host_pool = makePinnedHostPool(4);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    const auto blocks = allocateBlocksForTest(*group_, 3, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_TRUE(blocks.has_value());
    auto inserted = insert({100, 200, 300},
                           {{makeResource(Tier::HOST, (*blocks)[0])},
                            {makeResource(Tier::HOST, (*blocks)[1])},
                            {makeResource(Tier::HOST, (*blocks)[2])}});
    ASSERT_EQ(inserted.inserted_nodes.size(), 3u);
    TreeNode* const busy_child = inserted.inserted_nodes[2];
    const TransferDescriptor child_transfer(
        busy_child, 0, 2, Tier::HOST, Tier::DISK, {(*blocks)[2]}, /*initial_owner=*/true);
    // Model both source reservation and timing ownership of an in-flight eviction.
    reserveEvictionSourceForTest(*evictor_, child_transfer);
    evictor_->group_contexts_[0].pending_timings.emplace(
        std::make_pair(busy_child, child_transfer.generation),
        EvictionTimingMetrics(busy_child->group_set_resources[0].candidate_meta));
    const int64_t            key_version = tree_->keyVersion();

    // Only settled CRC sources are invalidated; the descendant belongs to another transfer.
    evictor_->invalidateSources({{{100}, 0, Tier::HOST}, {{100, 200}, 0, Tier::HOST}});

    EXPECT_TRUE(tree_->findNode({100, 200, 300}).empty());
    EXPECT_EQ(tree_->size(), 0u);
    EXPECT_TRUE(tree_->cacheKeys().empty());
    EXPECT_EQ(tree_->keyVersion(), key_version + 3);
    EXPECT_EQ(busy_child->parent, nullptr);
    ASSERT_EQ(tree_->pending_node_pool_.size(), 1u);
    EXPECT_EQ(tree_->pending_node_pool_.count(busy_child), 1u);
    EXPECT_TRUE(busy_child->group_set_resources[0].transfer_detached);
    EXPECT_FALSE(host_pool->isAllocated((*blocks)[0]));
    EXPECT_FALSE(host_pool->isAllocated((*blocks)[1]));
    EXPECT_TRUE(host_pool->isAllocated((*blocks)[2]));
    evictor_->cleanupTransferNodesLocked({child_transfer, child_transfer});
    EXPECT_EQ(tree_->pending_node_pool_.size(), 1u);
    EXPECT_EQ(tree_->keyVersion(), key_version + 3);

    const auto replacement_blocks = allocateBlocksForTest(*group_, 3, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_TRUE(replacement_blocks.has_value());
    const auto replacement = insert({100, 200, 300},
                                    {{makeResource(Tier::HOST, (*replacement_blocks)[0])},
                                     {makeResource(Tier::HOST, (*replacement_blocks)[1])},
                                     {makeResource(Tier::HOST, (*replacement_blocks)[2])}});
    ASSERT_EQ(replacement.inserted_nodes.size(), 3u);
    EXPECT_NE(replacement.inserted_nodes.back(), busy_child);
    EXPECT_EQ(tree_->findNode({100, 200, 300}), replacement.inserted_nodes);
    EXPECT_EQ(tree_->cacheKeys(), (CacheKeysType{100, 200, 300}));
    EXPECT_TRUE(host_pool->isAllocated((*replacement_blocks)[2]));
    const int64_t replacement_version = tree_->keyVersion();

    EXPECT_EQ(evictor_->group_contexts_[0].pending_timings.erase({busy_child, child_transfer.generation}), 1u);
    evictor_->discardDetachedTransfer({child_transfer});
    evictor_->group_contexts_[0].pending_timings.erase({busy_child, child_transfer.generation});
    evictor_->cleanupTransferNodesLocked({child_transfer, child_transfer});
    EXPECT_TRUE(tree_->pending_node_pool_.empty());
    EXPECT_EQ(tree_->findNode({100, 200, 300}), replacement.inserted_nodes);
    EXPECT_EQ(tree_->cacheKeys(), (CacheKeysType{100, 200, 300}));
    EXPECT_EQ(tree_->keyVersion(), replacement_version);
    EXPECT_FALSE(host_pool->isAllocated((*blocks)[2]));
    EXPECT_EQ(host_pool->usedBlocksNum(), 3u);

    evictor_->invalidateSources({{{100}, 0, Tier::HOST}});
    EXPECT_EQ(tree_->size(), 0u);
    EXPECT_EQ(host_pool->usedBlocksNum(), 0u);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::HOST), 0u);
}

TEST_F(BlockTreeEvictorTest, InsertSupersedesEvictionWithoutBlockingNextEviction) {
    for (Tier source : {Tier::DEVICE, Tier::HOST}) {
        for (const auto& [success, drop_before_old] : {std::make_pair(false, false),
                                                       std::make_pair(false, true),
                                                       std::make_pair(true, false),
                                                       std::make_pair(true, true)}) {
            SCOPED_TRACE(tierName(source));
            SCOPED_TRACE(success);
            SCOPED_TRACE(drop_before_old);
            auto host = makePinnedHostPool(4);
            auto disk = makeTestDiskPool(4, "superseded_eviction");
            resetGroup(host, disk);
            const auto source_block = source == Tier::DEVICE ?
                                          device_pool_->malloc().value() :
                                          allocateBlockForTest(*group_, source, BlockTreeRefType::CACHE);
            auto*      node         = insertedNode(insert({100}, {{makeResource(source, source_block)}}));
            auto       first        = prepareTransferForTest(*evictor_, 0, source);
            ASSERT_TRUE(first);
            const auto old_seq     = node->group_set_resources[0].candidate_meta.last_access_seq;
            const auto replacement = device_pool_->malloc().value();
            device_pool_->incRef(replacement);
            insert({100}, {{makeResource(Tier::DEVICE, replacement)}});
            auto& resource = node->group_set_resources[0];
            EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
            EXPECT_GT(resource.candidate_meta.last_access_seq, old_seq);
            EXPECT_EQ(node->non_owner_transfer_ref_count, 1u);
            EXPECT_FALSE(first->descriptors().front().isCurrentOwner());
            device_pool_->decRef(replacement);
            auto second = prepareTransferForTest(*evictor_, 0, Tier::DEVICE);
            ASSERT_TRUE(second);
            const auto current_blocks = resource.device_blocks;
            if (drop_before_old) {
                evictor_->commitTransferLocked(second->descriptors());
                auto host_task = chooseDropTaskForTest(*evictor_, 0, Tier::HOST);
                ASSERT_TRUE(host_task.has_value());
                evictor_->runDropTask(std::move(*host_task));
                EXPECT_EQ(tree_->pending_node_pool_.size(), 1u);
            }
            if (success) {
                evictor_->commitTransferLocked(first->descriptors());
            } else {
                evictor_->rollbackTransferLocked(first->descriptors());
            }
            if (drop_before_old) {
                EXPECT_TRUE(tree_->pending_node_pool_.empty());
            } else {
                EXPECT_EQ(resource.transfer_state, GroupSetTransferState::EVICTING);
                EXPECT_EQ(resource.device_blocks, current_blocks);
                EXPECT_EQ(node->non_owner_transfer_ref_count, 0u);
                EXPECT_TRUE(second->descriptors().front().isCurrentOwner());
                evictor_->commitTransferLocked(second->descriptors());
                EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
                auto host_task = chooseDropTaskForTest(*evictor_, 0, Tier::HOST);
                ASSERT_TRUE(host_task.has_value());
                evictor_->runDropTask(std::move(*host_task));
            }
            EXPECT_EQ(device_pool_->freeBlocksNum(), 128u);
            EXPECT_EQ(host->usedBlocksNum(), 0u);
            EXPECT_EQ(disk->usedBlocksNum(), 0u);
        }
    }
}

TEST_F(BlockTreeEvictorTest, RematchedEvictionReportsCancellationOnlyOnCopySuccess) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    for (bool success : {true, false}) {
        SCOPED_TRACE(success);
        auto host_pool = makePinnedHostPool(2);
        ASSERT_NE(host_pool, nullptr);
        resetGroup(host_pool);
        // A stopped pool makes settlement run inline.
        BlockTreeTaskPool task_pool(1, 2, "cancelled_eviction_metrics");
        evictor_          = evictor_runtime_.make(tree_.get(), &task_pool);
        const auto blocks = device_pool_->malloc(2);
        ASSERT_TRUE(blocks.has_value());
        insert({100}, {{makeResource(Tier::DEVICE, (*blocks)[0])}});
        insert({200}, {{makeResource(Tier::DEVICE, (*blocks)[1])}});
        auto prepared = prepareTransferForTest(*evictor_, 0, Tier::DEVICE, 2);
        ASSERT_TRUE(prepared.has_value());
        ASSERT_EQ(prepared->descriptors().size(), 2u);
        auto batch = std::make_shared<EvictionTransferTask>(std::move(*prepared));
        for (const auto& desc : batch->descriptors()) {
            desc.node->group_set_resources[0].candidate_meta.last_access_seq = evictor_->nextAccessSeq();
            evictor_->onMatched(desc.node, 0);
        }
        evictor_->updatePendingRelease(batch->descriptors(), true);
        evictor_->scheduleEvictionSettlement(batch, success);

        evictor_runtime_.metrics_reporter_.flushStageMetrics();
        auto* stage_metrics = evictor_runtime_.metricsReporter()->getMetricsGroup<RtpLLMCacheTransferMetrics>();
        for (const char* stage : {"completion_cleanup",
                                  success ? "completion_tree_update" : "completion_rollback",
                                  "completion_watermark"}) {
            kmonitor::MetricsTags stage_tags("operation", "evict");
            stage_tags.AddTag("source_tier", "DEVICE");
            stage_tags.AddTag("target_tier", "HOST");
            stage_tags.AddTag("scope", "business_completion");
            stage_tags.AddTag("success", success ? "true" : "false");
            stage_tags.AddTag("stage", stage);
            EXPECT_DOUBLE_EQ(snapshotQps(stage_metrics->transfer_stage_qps_metric, stage_tags), 1) << stage;
        }

        auto* metrics = evictor_runtime_.metricsReporter()->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
        ASSERT_NE(metrics, nullptr);
        kmonitor::MetricsTags tags("tier", "DEVICE");
        tags.AddTag("trigger_type", "watermark");
        tags.AddTag("group_type", "full");
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "success")), 0);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "cancel")),
                         success ? 2 : 0);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "total")), 2);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "fail")),
                         success ? 0 : 2);
        EXPECT_EQ(metrics->evicted_block_lifetime_ms_metric->metric_data_->Size(), 0u);
        EXPECT_EQ(metrics->evicted_block_idletime_ms_metric->metric_data_->Size(), 0u);
        for (const auto& desc : batch->descriptors()) {
            const auto& resource = desc.node->group_set_resources[0];
            EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
            EXPECT_EQ(resource.device_blocks, desc.source_blocks);
            EXPECT_FALSE(host_pool->isAllocated(desc.target_blocks.front()));
        }
        evictor_.reset();
    }
}

TEST_F(BlockTreeEvictorTest, SharedSourceBlockReleasedOncePerEvictionDescriptor) {
    auto host = makePinnedHostPool(2);
    ASSERT_NE(host, nullptr);
    resetGroup(host);
    BlockTreeTaskPool tasks(1, 2, "eviction_settlement");
    evictor_         = evictor_runtime_.make(tree_.get(), &tasks);
    const auto block = device_pool_->malloc();
    ASSERT_TRUE(block);
    insert({100}, {{makeResource(Tier::DEVICE, *block)}});
    insert({200}, {{makeResource(Tier::DEVICE, *block)}});
    ASSERT_EQ(device_pool_->treeRefCount(*block), 2u);
    auto prepared = prepareTransferForTest(*evictor_, 0, Tier::DEVICE, 2);
    ASSERT_TRUE(prepared);
    auto batch = std::make_shared<EvictionTransferTask>(std::move(*prepared));
    evictor_->updatePendingRelease(batch->descriptors(), true);
    evictor_->scheduleEvictionSettlement(batch, true);
    EXPECT_FALSE(device_pool_->isAllocated(*block));
    EXPECT_EQ(host->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    EXPECT_EQ(host->referencedBlocksNum(BlockTreeRefType::CACHE), 2u);
    EXPECT_EQ(evictor_->pending_release_counts_.at(device_pool_.get()), 0u);
    for (const auto& desc : batch->descriptors()) {
        const auto& resource = desc.node->group_set_resources[0];
        EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
        EXPECT_EQ(resource.host_block, desc.target_blocks.front());
    }
    BlockTreeEvictor::DropBatchContext context;
    const auto                         task =
        evictor_->chooseDropTask(0, Tier::HOST, context, BlockTreeEvictor::DropMode::CASCADE, false, nullptr);
    ASSERT_TRUE(task);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::HOST), 2u);
}

TEST_F(BlockTreeEvictorTest, BatchedEvictionRetainsOnlyRematchedSources) {
    auto host_pool = makePinnedHostPool(2);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    const auto blocks = device_pool_->malloc(2);
    ASSERT_TRUE(blocks.has_value());
    insert({100}, {{makeResource(Tier::DEVICE, (*blocks)[0])}});
    insert({200}, {{makeResource(Tier::DEVICE, (*blocks)[1])}});
    const auto task = prepareTransferForTest(*evictor_, 0, Tier::DEVICE, 2);
    ASSERT_TRUE(task.has_value());
    const auto descriptors = task->descriptors();
    ASSERT_EQ(descriptors.size(), 2u);
    auto& retained                                = descriptors[0].node->group_set_resources[0];
    retained.candidate_meta.last_access_seq       = evictor_->nextAccessSeq();
    retained.candidate_meta.tier_last_hit_time_us = 12345;
    evictor_->onMatched(descriptors[0].node, 0);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 0u);
    evictor_->commitTransferLocked(descriptors);
    EXPECT_EQ(retained.transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(retained.device_blocks, descriptors[0].source_blocks);
    EXPECT_FALSE(retained.hasTier(Tier::HOST));
    EXPECT_EQ(retained.candidate_meta.tier_last_hit_time_us, 12345);
    EXPECT_FALSE(host_pool->isAllocated(descriptors[0].target_blocks[0]));
    auto& evicted = descriptors[1].node->group_set_resources[0];
    EXPECT_FALSE(evicted.hasTier(Tier::DEVICE));
    EXPECT_EQ(evicted.host_block, descriptors[1].target_blocks[0]);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::DEVICE), 1u);
    EXPECT_EQ(evictor_->candidateCount(0, Tier::HOST), 1u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    group_->unreferenceBlocks(Tier::HOST, {evicted.host_block}, BlockTreeRefType::CACHE);
    evicted.host_block = NULL_BLOCK_IDX;
}

TEST_F(BlockTreeEvictorTest, EvictionExcludesSourceAndRollbackOrSuccessRestoresOneTier) {
    auto host_pool = makePinnedHostPool(1);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);

    const auto allocated = device_pool_->malloc(1);
    ASSERT_TRUE(allocated.has_value());
    ASSERT_EQ(allocated->size(), 1u);
    const BlockIdxType source_block = allocated->front();
    auto               result       = insert({100}, {{makeResource(Tier::DEVICE, source_block)}});
    ASSERT_NE(insertedNode(result), nullptr);
    auto& resource = insertedNode(result)->group_set_resources[0];
    ASSERT_EQ(evictor_->candidateStats().device_candidates, 1u);

    resource.candidate_meta.tier_enter_time_us    = 1000;
    resource.candidate_meta.last_access_time_us   = 2000;
    resource.candidate_meta.tier_last_hit_time_us = 2000;
    const CandidateMeta candidate_meta            = resource.candidate_meta;
    auto                task                      = prepareTransferForTest(*evictor_, 0, Tier::DEVICE);
    ASSERT_TRUE(task.has_value());
    ASSERT_EQ(task->descriptors().front().target_blocks.size(), 1u);
    EXPECT_EQ(task->timings.front().tier_enter_time_us, candidate_meta.tier_enter_time_us);
    EXPECT_EQ(task->timings.front().last_access_time_us, candidate_meta.last_access_time_us);
    EXPECT_GE(task->timings.front().selected_time_us, candidate_meta.last_access_time_us);
    EXPECT_EQ(resource.transfer_state, GroupSetTransferState::EVICTING);
    EXPECT_EQ(evictor_->candidateStats().device_candidates, 0u);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 0u);
    EXPECT_EQ(host_pool->freeBlocksNum(), 0u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 1u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::CACHE), 0u);

    evictor_->rollbackTransferLocked(task->descriptors());
    EXPECT_EQ(resource.candidate_meta.tier_last_hit_time_us, candidate_meta.tier_last_hit_time_us);
    EXPECT_EQ(resource.candidate_meta.tier_enter_time_us, candidate_meta.tier_enter_time_us);
    EXPECT_EQ(resource.candidate_meta.last_access_time_us, candidate_meta.last_access_time_us);
    EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(resource.device_blocks, (std::vector<BlockIdxType>{source_block}));
    EXPECT_FALSE(resource.hasTier(Tier::HOST));
    EXPECT_EQ(evictor_->candidateStats().device_candidates, 1u);
    EXPECT_EQ(host_pool->freeBlocksNum(), 1u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);

    task = prepareTransferForTest(*evictor_, 0, Tier::DEVICE);
    ASSERT_TRUE(task.has_value());
    const BlockIdxType target_block = task->descriptors().front().target_blocks[0];
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 1u);
    evictor_->commitTransferLocked(task->descriptors());
    EXPECT_EQ(resource.candidate_meta.tier_last_hit_time_us, 0);
    EXPECT_GT(resource.candidate_meta.tier_enter_time_us, candidate_meta.last_access_time_us);
    EXPECT_EQ(resource.candidate_meta.last_access_time_us, resource.candidate_meta.tier_enter_time_us);
    EXPECT_EQ(task->timings.front().last_access_time_us, candidate_meta.last_access_time_us);

    EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
    EXPECT_FALSE(resource.hasTier(Tier::DEVICE));
    EXPECT_EQ(resource.host_block, target_block);
    EXPECT_EQ(evictor_->candidateStats().device_candidates, 0u);
    EXPECT_EQ(evictor_->candidateStats().host_candidates, 1u);
    EXPECT_EQ(host_pool->treeRefCount(target_block), 1u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::CACHE), 1u);

    resource.host_block = NULL_BLOCK_IDX;
    group_->unreferenceBlocks(Tier::HOST, {target_block}, BlockTreeRefType::CACHE);
}

TEST_F(BlockTreeEvictorTest, FrozenCandidateRemainsIneligibleAfterOrdinaryHoldsAreReleased) {
    auto host_pool = makePinnedHostPool(1);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    const auto block = allocateBlockForTest(*group_, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(block));
    auto result = insert({100}, {{makeResource(Tier::HOST, block)}});
    ASSERT_NE(insertedNode(result), nullptr);
    host_pool->incTreeRef(block, BlockTreeRefType::LOAD);
    host_pool->freezeBlock(block);
    host_pool->freezeBlock(block);
    EXPECT_TRUE(chooseAndReserveVictimsForTest(*evictor_, 0, Tier::HOST, Tier::DISK, 1).descriptors.empty());
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::FROZEN), 1u);

    host_pool->decTreeRef(block, BlockTreeRefType::LOAD);
    EXPECT_TRUE(host_pool->isFrozen(block));
    EXPECT_TRUE(chooseAndReserveVictimsForTest(*evictor_, 0, Tier::HOST, Tier::DISK, 1).descriptors.empty());
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::FROZEN), 1u);

    evictor_->suspendCandidate(insertedNode(result), 0, Tier::HOST);
    insertedNode(result)->group_set_resources[0].evictFromTier(Tier::HOST);
    group_->unreferenceBlocks(Tier::HOST, {block}, BlockTreeRefType::CACHE);
    EXPECT_TRUE(host_pool->isAllocated(block));
    EXPECT_TRUE(host_pool->isFrozen(block));
    EXPECT_EQ(host_pool->freeBlocksNum(), host_pool->totalBlocksNum() - 1);
}

TEST_F(BlockTreeEvictorTest, EvictionCandidateRemainsIdleUntilTaskSubmission) {
    auto host_pool = makePinnedHostPool(1);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);
    BlockTreeTaskPool task_pool(1, 4, "eviction_candidate_submission");
    ASSERT_TRUE(task_pool.start());
    evictor_ = evictor_runtime_.make(tree_.get(), &task_pool);

    const auto source_block = device_pool_->malloc();
    ASSERT_TRUE(source_block.has_value());
    auto* node = insertedNode(insert({100}, {{makeResource(Tier::DEVICE, *source_block)}}));
    ASSERT_NE(node, nullptr);
    evictor_runtime_.transferEngine()->enqueue(true);
    {
        std::lock_guard<std::mutex> lock(*evictor_->mutex_);
        const auto                  batch = chooseTransferVictimsForTest(*evictor_, 0, Tier::DEVICE, Tier::HOST, 1);
        ASSERT_EQ(batch.descriptors.size(), 1u);
        EXPECT_EQ(batch.descriptors.front().node, node);
        EXPECT_TRUE(batch.descriptors.front().target_blocks.empty());
        EXPECT_EQ(host_pool->freeBlocksNum(), 1u);
        EXPECT_EQ(node->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
        EXPECT_TRUE(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.contains(node));

        ASSERT_EQ(evictor_->batchEvictLocked(0, Tier::DEVICE, 1), 1u);
        EXPECT_EQ(node->group_set_resources[0].transfer_state, GroupSetTransferState::EVICTING);
        EXPECT_FALSE(evictor_->candidatesFor(0, Tier::DEVICE)->heap_.contains(node));
        EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 1u);
    }
    task_pool.waitForIdle();
    EXPECT_EQ(node->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(node->group_set_resources[0].getTopTier(), Tier::HOST);
}

TEST_F(BlockTreeEvictorTest, PrimaryTargetExhaustionLeavesSourceAndCandidateUnchanged) {
    auto host_pool = makePinnedHostPool(1);
    ASSERT_NE(host_pool, nullptr);
    resetGroup(host_pool);

    const auto exhausted_target_result = host_pool->malloc();
    ASSERT_TRUE(exhausted_target_result.has_value());
    host_pool->incTreeRef(*exhausted_target_result, BlockTreeRefType::LOAD);
    const BlockIdxType exhausted_target = *exhausted_target_result;
    ASSERT_EQ(host_pool->freeBlocksNum(), 0u);

    const auto allocated = device_pool_->malloc(1);
    ASSERT_TRUE(allocated.has_value());
    ASSERT_EQ(allocated->size(), 1u);
    const BlockIdxType source_block = allocated->front();
    auto               result       = insert({100}, {{makeResource(Tier::DEVICE, source_block)}});
    ASSERT_NE(insertedNode(result), nullptr);
    auto& resource = insertedNode(result)->group_set_resources[0];

    auto victim = inspectEvictionCandidate(*evictor_, 0, Tier::DEVICE);
    ASSERT_TRUE(victim.has_value());
    ASSERT_EQ(evictor_->candidateStats().device_candidates, 1u);

    EXPECT_FALSE(evictor_->batchEvictLocked(
        /*group_set_id=*/0, Tier::DEVICE, /*max_victim_count=*/1));
    EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(resource.device_blocks, (std::vector<BlockIdxType>{source_block}));
    EXPECT_EQ(device_pool_->refCount(source_block), 1u);
    EXPECT_EQ(evictor_->candidateStats().device_candidates, 1u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);

    auto retry = inspectEvictionCandidate(*evictor_, 0, Tier::DEVICE);
    ASSERT_TRUE(retry.has_value());
    EXPECT_EQ(retry->node, insertedNode(result));

    const MultiNodeResource source{0, Tier::DEVICE, {{insertedNode(result), {source_block}}}};
    evictor_->suspendCandidate(insertedNode(result), 0, Tier::DEVICE);
    resource.evictFromTier(Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*group_, MultiNodeBlocks{{source_block}}, BlockTreeRefType::CACHE);
    host_pool->decTreeRef(exhausted_target, BlockTreeRefType::LOAD);
}

TEST(BlockTreeEvictorCascadeTest, PrepareEvictionReservesOnlyPrimary) {
    CascadeTestEnvironment environment;
    ASSERT_TRUE(environment.init());

    auto task = environment.prepareTask(0);
    ASSERT_TRUE(task.has_value());
    EXPECT_EQ(task->descriptors().front().group_set_id, 0);
    EXPECT_EQ(environment.node_->group_set_resources[0].transfer_state, GroupSetTransferState::EVICTING);
    EXPECT_EQ(environment.node_->group_set_resources[1].transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(environment.node_->group_set_resources[2].transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(environment.disk_pools_[0]->freeBlocksNum(), 1u);
    EXPECT_EQ(environment.disk_pools_[1]->freeBlocksNum(), 2u);
    EXPECT_EQ(environment.disk_pools_[2]->freeBlocksNum(), 2u);
    EXPECT_EQ(environment.evictor_->candidateStats().host_candidates, 2u);

    environment.evictor_->rollbackTransferLocked(task->descriptors());
    for (const GroupSetResource& resource : environment.node_->group_set_resources) {
        EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
    }
    environment.releaseResidentBlocks();
    environment.expectAllPoolsFree();
}

TEST(BlockTreeEvictorCascadeTest, PrimaryFailureRestoresPrimaryAndLeavesSiblingsResident) {
    CascadeTestEnvironment environment;
    ASSERT_TRUE(environment.init());
    environment.setTransferResults({false});

    auto task = environment.prepareTask(0);
    ASSERT_TRUE(task.has_value());
    environment.evictor_->updatePendingRelease(task->descriptors(), true);
    const bool success = environment.runTransfer(*task);
    environment.evictor_->updatePendingRelease(task->descriptors(), false);

    EXPECT_FALSE(success);
    EXPECT_EQ(environment.transferGroupSetIds(), (std::vector<size_t>{0}));

    environment.evictor_->rollbackTransferLocked(task->descriptors());
    for (size_t group_set_id = 0; group_set_id < environment.groups_.size(); ++group_set_id) {
        const GroupSetResource& resource = environment.node_->group_set_resources[group_set_id];
        EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
        EXPECT_EQ(resource.host_block, environment.host_blocks_[group_set_id]);
        EXPECT_EQ(environment.host_pools_[group_set_id]->treeRefCount(environment.host_blocks_[group_set_id]), 1u);
        EXPECT_EQ(environment.disk_pools_[group_set_id]->freeBlocksNum(), 2u);
    }
    EXPECT_EQ(environment.evictor_->candidateStats().host_candidates, 3u);

    environment.releaseResidentBlocks();
    environment.expectAllPoolsFree();
}

TEST(BlockTreeEvictorCascadeTest, PrimarySuccessPublishesOnlyPrimary) {
    CascadeTestEnvironment environment;
    ASSERT_TRUE(environment.init());
    environment.setTransferResults({true});

    auto& primary_meta                 = environment.node_->group_set_resources[0].candidate_meta;
    primary_meta.tier_enter_time_us    = 1000;
    primary_meta.last_access_time_us   = 2000;
    primary_meta.tier_last_hit_time_us = 2000;
    auto task                          = environment.prepareTask(0);
    ASSERT_TRUE(task.has_value());
    environment.evictor_->updatePendingRelease(task->descriptors(), true);
    const BlockIdxType primary_target = task->descriptors().front().target_blocks[0];

    const bool success = environment.runTransfer(*task);
    environment.evictor_->updatePendingRelease(task->descriptors(), false);
    ASSERT_TRUE(success);
    EXPECT_EQ(environment.transferGroupSetIds(), (std::vector<size_t>{0}));
    environment.evictor_->commitTransferLocked(task->descriptors());

    const GroupSetResource& primary_resource = environment.node_->group_set_resources[0];
    EXPECT_EQ(primary_resource.transfer_state, GroupSetTransferState::IDLE);
    EXPECT_FALSE(primary_resource.hasTier(Tier::HOST));
    EXPECT_EQ(primary_resource.disk_block, primary_target);
    EXPECT_GT(primary_meta.tier_enter_time_us, 2000);
    EXPECT_EQ(primary_meta.last_access_time_us, primary_meta.tier_enter_time_us);
    EXPECT_EQ(primary_meta.tier_last_hit_time_us, 0);
    EXPECT_EQ(task->timings.front().last_access_time_us, 2000);
    EXPECT_EQ(environment.disk_pools_[0]->treeRefCount(primary_target), 1u);
    EXPECT_FALSE(environment.host_pools_[0]->isAllocated(environment.host_blocks_[0]));

    for (size_t group_set_id : {1u, 2u}) {
        const GroupSetResource& resource = environment.node_->group_set_resources[group_set_id];
        EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
        EXPECT_EQ(resource.host_block, environment.host_blocks_[group_set_id]);
        EXPECT_FALSE(resource.hasTier(Tier::DISK));
        EXPECT_EQ(environment.disk_pools_[group_set_id]->freeBlocksNum(), 2u);
    }
    EXPECT_EQ(environment.evictor_->candidateStats().host_candidates, 2u);

    environment.releaseResidentBlocks();
    environment.expectAllPoolsFree();
}

TEST(BlockTreeEvictorStatsTest, AggregatesCandidatesAcrossGroupsAndTiers) {
    auto device_pool = makeTestDevicePool(1, "block_tree_evictor_stats_device");
    auto host_pool   = makePinnedHostPool(1);
    auto disk_pool   = makeTestDiskPool(1, "block_tree_evictor_stats_disk");
    ASSERT_NE(device_pool, nullptr);
    ASSERT_NE(host_pool, nullptr);
    ASSERT_NE(disk_pool, nullptr);
    auto group1_device_pool = makeTestDevicePool(1, "block_tree_evictor_stats_unused_device");
    ASSERT_NE(group1_device_pool, nullptr);
    auto group0 = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, host_pool, nullptr);
    auto group1 =
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{group1_device_pool}, nullptr, disk_pool);
    initializeGroups(
        {group0, group1},
        {device_pool, group1_device_pool},
        {block_transfer_engine_test::makeTestGroupBase(defaultCacheGroupPolicy(CacheGroupType::FULL), {0}, 16),
         block_transfer_engine_test::makeTestGroupBase(defaultCacheGroupPolicy(CacheGroupType::FULL), {0}, 16)});
    std::vector<GroupSetPtr> groups = {group0, group1};
    BlockTree                tree(groups);
    TestEvictorRuntime       runtime;
    auto                     evictor_holder = runtime.make(&tree);
    BlockTreeEvictor&        evictor        = *evictor_holder;

    MultiNodeBlocks    device_set = allocateDeviceBlocksForTest(*group0, 1, BlockTreeRefType::CACHE);
    const BlockIdxType host_block = allocateBlockForTest(*group0, Tier::HOST, BlockTreeRefType::CACHE);
    const BlockIdxType disk_block = allocateBlockForTest(*group1, Tier::DISK, BlockTreeRefType::CACHE);
    ASSERT_EQ(device_set.size(), 1u);
    ASSERT_NE(host_block, NULL_BLOCK_IDX);
    ASSERT_NE(disk_block, NULL_BLOCK_IDX);

    const std::vector<std::vector<GroupSetResource>> first_resources = {
        {makeResource(Tier::DEVICE, device_set.front().front()), makeResource(Tier::DISK, disk_block)}};
    auto first = tree.insertNode({100}, first_resources, /*collect_path=*/false, /*is_resident=*/false);
    unreferenceDeviceBlocksForTest(*group0, device_set, BlockTreeRefType::CACHE);
    releaseLowerTierSeedRefs(groups, first_resources);
    evictor.onInserted(first);
    const std::vector<std::vector<GroupSetResource>> second_resources = {
        {makeResource(Tier::HOST, host_block), GroupSetResource{}}};
    auto second = tree.insertNode({200}, second_resources, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(groups, second_resources);
    evictor.onInserted(second);

    const CandidateStats stats = evictor.candidateStats();
    EXPECT_EQ(stats.device_candidates, 1u);
    EXPECT_EQ(stats.host_candidates, 1u);
    EXPECT_EQ(stats.disk_candidates, 1u);

    EXPECT_FALSE(chooseDropTaskForTest(evictor, 0, Tier::DISK).has_value());
    auto disk_task = chooseDropTaskForTest(evictor, 1, Tier::DISK);
    ASSERT_TRUE(disk_task.has_value());
    EXPECT_EQ(disk_task->primary_desc.node, insertedNode(first));
    EXPECT_EQ(disk_task->primary_desc.group_set_id, 1);

    insertedNode(first)->group_set_resources[0].evictFromTier(Tier::DEVICE);
    insertedNode(first)->group_set_resources[1].disk_block  = NULL_BLOCK_IDX;
    insertedNode(second)->group_set_resources[0].host_block = NULL_BLOCK_IDX;
    unreferenceDeviceBlocksForTest(*group0, device_set, BlockTreeRefType::CACHE);
    group0->unreferenceBlocks(Tier::HOST, {host_block}, BlockTreeRefType::CACHE);
    group1->unreferenceBlocks(Tier::DISK, {disk_block}, BlockTreeRefType::CACHE);
}

TEST(BlockTreeEvictorPolicyTest, MatchDoesNotChangeFifoAdmissionOrder) {
    auto device_pool = makeTestDevicePool(2, "block_tree_evictor_fifo_policy");
    ASSERT_NE(device_pool, nullptr);
    auto group = makeFullGroup(device_pool);
    initializeFullGroup(group, device_pool);
    std::vector<GroupSetPtr> groups = {group};
    BlockTree                tree(groups);
    TestEvictorRuntime       runtime;
    auto                     evict_config = makeEvictorConfig(8);
    evict_config.device_eviction_policy   = EvictionPolicy::FIFO;
    auto              evictor_holder      = runtime.make(&tree, evict_config, nullptr);
    BlockTreeEvictor& evictor = *evictor_holder;

    MultiNodeBlocks device_set = allocateDeviceBlocksForTest(*group, 2, BlockTreeRefType::CACHE);
    ASSERT_EQ(device_set.size(), 2u);
    auto first = tree.insertNode(
        {100}, {{makeResource(Tier::DEVICE, device_set[0][0])}}, /*collect_path=*/false, /*is_resident=*/false);
    group->unreferenceBlocks(MultiNodeResource{0, Tier::DEVICE, {{insertedNode(first), device_set[0]}}},
                             BlockTreeRefType::CACHE);
    evictor.onInserted(first);
    auto second = tree.insertNode(
        {200}, {{makeResource(Tier::DEVICE, device_set[1][0])}}, /*collect_path=*/false, /*is_resident=*/false);
    group->unreferenceBlocks(MultiNodeResource{0, Tier::DEVICE, {{insertedNode(second), device_set[1]}}},
                             BlockTreeRefType::CACHE);
    evictor.onInserted(second);
    const uint64_t first_admission = insertedNode(first)->group_set_resources[0].candidate_meta.admission_seq;

    CandidateMeta& first_meta  = insertedNode(first)->group_set_resources[0].candidate_meta;
    first_meta.last_access_seq = evictor.nextAccessSeq();
    first_meta.hit_count       = 1;
    evictor.onMatched(insertedNode(first), 0);
    EXPECT_GT(first_meta.last_access_seq, insertedNode(second)->group_set_resources[0].candidate_meta.last_access_seq);

    EXPECT_EQ(insertedNode(first)->group_set_resources[0].candidate_meta.admission_seq, first_admission);
    auto first_victim = inspectEvictionCandidate(evictor, 0, Tier::DEVICE);
    ASSERT_TRUE(first_victim.has_value());
    EXPECT_EQ(first_victim->node, insertedNode(first));

    // With no HOST pool, target allocation rolls back the reserved source.
    // FIFO admission and relative victim order stay unchanged.
    EXPECT_EQ(evictor.batchEvictLocked(/*group_set_id=*/0, Tier::DEVICE, /*max_victim_count=*/1), 0u);
    EXPECT_EQ(insertedNode(first)->group_set_resources[0].candidate_meta.admission_seq, first_admission);
    auto retried_victim = inspectEvictionCandidate(evictor, 0, Tier::DEVICE);
    ASSERT_TRUE(retried_victim.has_value());
    EXPECT_EQ(retried_victim->node, insertedNode(first));

    insertedNode(first)->group_set_resources[0].evictFromTier(Tier::DEVICE);
    insertedNode(second)->group_set_resources[0].evictFromTier(Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*group, device_set, BlockTreeRefType::CACHE);
}

TEST(BlockTreeEvictorPolicyTest, ExistingGroupFillPrecedesNewSuffixAdmission) {
    auto device_pool = makeTestDevicePool(2, "block_tree_evictor_existing_fill_fifo");
    ASSERT_NE(device_pool, nullptr);
    auto group = std::make_shared<LinearGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, nullptr, nullptr);
    initializeGroups(
        {group},
        {device_pool},
        {block_transfer_engine_test::makeTestGroupBase(defaultCacheGroupPolicy(CacheGroupType::LINEAR), {0}, 16)});

    std::vector<GroupSetPtr> groups = {group};
    BlockTree                tree(groups);
    TestEvictorRuntime       runtime;
    auto                     evict_config = makeEvictorConfig(8);
    evict_config.device_eviction_policy   = EvictionPolicy::FIFO;
    auto              evictor_holder      = runtime.make(&tree, evict_config, nullptr);
    BlockTreeEvictor& evictor = *evictor_holder;

    GroupSetResource empty_resource;
    empty_resource.device_blocks = {NULL_BLOCK_IDX};
    auto existing = tree.insertNode({100}, {{empty_resource}}, /*collect_path=*/false, /*is_resident=*/false);
    evictor.onInserted(existing);

    MultiNodeBlocks device_set = allocateDeviceBlocksForTest(*group, 2, BlockTreeRefType::CACHE);
    ASSERT_EQ(device_set.size(), 2u);
    auto mixed = tree.insertNode(
        {100, 200},
        {{makeResource(Tier::DEVICE, device_set[0][0])}, {makeResource(Tier::DEVICE, device_set[1][0])}},
        /*collect_path=*/false,
        /*is_resident=*/false);
    ASSERT_EQ(mixed.adopted_nodes.size(), 1u);
    ASSERT_EQ(mixed.inserted_nodes.size(), 1u);
    unreferenceDeviceBlocksForTest(*group, device_set, BlockTreeRefType::CACHE);
    evictor.onInserted(mixed);

    TreeNode* filled_node = mixed.adopted_nodes.front().first;
    TreeNode* new_node    = mixed.inserted_nodes.front();
    ASSERT_NE(filled_node, nullptr);
    ASSERT_NE(new_node, nullptr);
    EXPECT_LT(filled_node->group_set_resources[0].candidate_meta.admission_seq,
              new_node->group_set_resources[0].candidate_meta.admission_seq);

    auto victim = inspectEvictionCandidate(evictor, 0, Tier::DEVICE);
    ASSERT_TRUE(victim.has_value());
    EXPECT_EQ(victim->node, filled_node);

    filled_node->group_set_resources[0].evictFromTier(Tier::DEVICE);
    new_node->group_set_resources[0].evictFromTier(Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*group, device_set, BlockTreeRefType::CACHE);
}

TEST(BlockTreeEvictorPolicyTest, MatchUpdatesLfuHitCountAndOrder) {
    auto device_pool = makeTestDevicePool(2, "block_tree_evictor_lfu_policy");
    ASSERT_NE(device_pool, nullptr);
    auto group = makeFullGroup(device_pool);
    initializeFullGroup(group, device_pool);
    std::vector<GroupSetPtr> groups = {group};
    BlockTree                tree(groups);
    TestEvictorRuntime       runtime;
    auto                     evict_config = makeEvictorConfig(8);
    evict_config.device_eviction_policy   = EvictionPolicy::LFU;
    auto              evictor_holder      = runtime.make(&tree, evict_config, nullptr);
    BlockTreeEvictor& evictor = *evictor_holder;

    MultiNodeBlocks device_set = allocateDeviceBlocksForTest(*group, 2, BlockTreeRefType::CACHE);
    ASSERT_EQ(device_set.size(), 2u);
    auto first = tree.insertNode(
        {100}, {{makeResource(Tier::DEVICE, device_set[0][0])}}, /*collect_path=*/false, /*is_resident=*/false);
    group->unreferenceBlocks(MultiNodeResource{0, Tier::DEVICE, {{insertedNode(first), device_set[0]}}},
                             BlockTreeRefType::CACHE);
    evictor.onInserted(first);
    auto second = tree.insertNode(
        {200}, {{makeResource(Tier::DEVICE, device_set[1][0])}}, /*collect_path=*/false, /*is_resident=*/false);
    group->unreferenceBlocks(MultiNodeResource{0, Tier::DEVICE, {{insertedNode(second), device_set[1]}}},
                             BlockTreeRefType::CACHE);
    evictor.onInserted(second);

    CandidateMeta& first_meta  = insertedNode(first)->group_set_resources[0].candidate_meta;
    first_meta.last_access_seq = evictor.nextAccessSeq();
    first_meta.hit_count       = 1;
    evictor.onMatched(insertedNode(first), 0);
    EXPECT_GT(first_meta.last_access_seq, insertedNode(second)->group_set_resources[0].candidate_meta.last_access_seq);

    EXPECT_EQ(insertedNode(first)->group_set_resources[0].candidate_meta.hit_count, 1u);
    EXPECT_EQ(insertedNode(second)->group_set_resources[0].candidate_meta.hit_count, 0u);
    auto victim = inspectEvictionCandidate(evictor, 0, Tier::DEVICE);
    ASSERT_TRUE(victim.has_value());
    EXPECT_EQ(victim->node, insertedNode(second));

    insertedNode(first)->group_set_resources[0].evictFromTier(Tier::DEVICE);
    insertedNode(second)->group_set_resources[0].evictFromTier(Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*group, device_set, BlockTreeRefType::CACHE);
}

TEST(BlockTreeEvictorAsyncTest, HostExecutionFailurePreservesSourceForRetry) {
    MultiGroupAsyncEvictionEnvironment environment;
    ASSERT_TRUE(environment.init());
    const auto& group = environment.groups_[0];
    group->initialize(group->groupSetId(),
                      group->topologyPtr(),
                      group->groupTags(),
                      block_transfer_engine_test::makeTestBackingLayout(group->payloadBytes(), true),
                      group->evictionBlockBytes());
    const auto path = environment.insertParentDeviceChildHost();
    ASSERT_EQ(path.size(), 2u);
    TreeNode* child = path[1];
    ASSERT_TRUE(environment.evictor_->batchEvictLocked(0, Tier::HOST, 1));
    ASSERT_TRUE(environment.transfer_engine_->waitForBatchCount(1, std::chrono::seconds(2)));
    ASSERT_TRUE(environment.transfer_engine_->completeGroupSet(0, false));
    environment.task_pool_->waitForIdle();
    EXPECT_TRUE(child->group_set_resources[0].isMatchUsable());
    EXPECT_TRUE(child->group_set_resources[0].hasTier(Tier::HOST));
    EXPECT_EQ(environment.pendingReleaseCount(), 0u);
    EXPECT_TRUE(environment.host_pools_[0]->isAllocated(environment.host_sources_[0]));
}

TEST(BlockTreeEvictorAsyncTest, DeviceStoreFailurePreservesDeviceSource) {
    MultiGroupAsyncEvictionEnvironment environment;
    ASSERT_TRUE(environment.init());
    const auto& group = environment.groups_[0];
    group->initialize(group->groupSetId(),
                      group->topologyPtr(),
                      group->groupTags(),
                      block_transfer_engine_test::makeTestBackingLayout(group->payloadBytes(), true),
                      group->evictionBlockBytes());
    TreeNode* node = environment.insertDeviceNode();
    ASSERT_NE(node, nullptr);
    ASSERT_TRUE(environment.evictor_->batchEvictLocked(0, Tier::DEVICE, 1));
    ASSERT_TRUE(environment.transfer_engine_->waitForBatchCount(1, std::chrono::seconds(2)));
    ASSERT_TRUE(environment.transfer_engine_->completeGroupSet(0, false));
    environment.task_pool_->waitForIdle();
    EXPECT_TRUE(node->group_set_resources[0].isMatchUsable());
    EXPECT_TRUE(node->group_set_resources[0].hasTier(Tier::DEVICE));
}

}  // namespace
}  // namespace rtp_llm
