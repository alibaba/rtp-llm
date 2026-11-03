#include <gtest/gtest.h>
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadOperation.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>

#include "kmonitor/client/MetricsReporter.h"
#include "kmonitor/client/core/MetricsData.h"
#include "kmonitor/client/metric/GaugeMetric.h"
#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"
#include "rtp_llm/cpp/cache/block_tree_cache/metrics/CacheLockGuard.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/LinearGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/SWAGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferStageTimer.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/CompletionStage.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadTask.h"
#include "rtp_llm/cpp/cache/FullCacheManager.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/MHAKVCacheSpec.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/metrics/RpcFailureMetrics.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"

namespace rtp_llm {
namespace {
using namespace block_tree_cache_test;

double
snapshotQps(kmonitor::MutableMetric* metric, const kmonitor::MetricsTags& tags, const char* expected_name = nullptr) {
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
    if (expected_name != nullptr) {
        EXPECT_NE(record.Values().front()->Name().find(expected_name), std::string::npos);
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

size_t metricSeriesCount(kmonitor::MutableMetric* metric) {
    if (metric == nullptr) {
        ADD_FAILURE() << "metric is null";
        return 0;
    }
    return static_cast<size_t>(metric->metric_data_->Size());
}

std::shared_ptr<LoadAsyncContext> getLoadContext(const BlockTreeMatchResult& result) {
    return std::dynamic_pointer_cast<LoadAsyncContext>(result.async_context);
}

std::shared_ptr<LoadAsyncContext> takeLoadContext(BlockTreeMatchResult& result) {
    std::shared_ptr<LoadAsyncContext> context = getLoadContext(result);
    if (context != nullptr) {
        const auto& descs  = context->loadDescs();
        const auto& joined = context->joinedLoads();
        for (size_t desc_index = 0; desc_index < descs.size(); ++desc_index) {
            const TransferDescriptor& desc = descs[desc_index];
            if (joined[desc_index]) {
                result.matched_device_resources.push_back(
                    MultiNodeResource{desc.group_set_id, Tier::DEVICE, {{desc.node, desc.target_blocks}}});
            } else if (desc.source_tier == Tier::DEVICE) {
                result.matched_device_resources.push_back(
                    MultiNodeResource{desc.group_set_id, Tier::DEVICE, {{desc.node, desc.source_blocks}}});
            }
        }
    }
    result.async_context.reset();
    return context;
}

std::vector<DeviceBlockPoolPtr> makeStructuralDevicePools(size_t count, const std::string& pool_name_prefix) {
    static std::atomic<size_t>      next_pool_id{0};
    std::vector<DeviceBlockPoolPtr> pools;
    pools.reserve(count);
    for (size_t index = 0; index < count; ++index) {
        constexpr size_t physical_block_count = 129;
        constexpr size_t block_bytes          = 1;

        MemoryLayoutConfig layout;
        layout.layer_num                  = 1;
        layout.block_num                  = static_cast<uint32_t>(physical_block_count);
        layout.dtype                      = TYPE_INT8;
        layout.kv_cache_offset_bytes      = 0;
        layout.kv_block_stride_bytes      = block_bytes;
        layout.kv_block_pool_size_bytes   = physical_block_count * block_bytes;
        layout.block_stride_bytes         = block_bytes;
        layout.total_size_bytes           = layout.kv_block_pool_size_bytes;
        layout.local_head_num_kv          = 1;
        layout.seq_size_per_block         = 1;
        layout.kernel_blocks_per_kv_block = 1;

        auto config                       = std::make_shared<DeviceBlockPoolConfig>();
        config->pool_type                 = BlockPoolType::DEVICE;
        config->pool_name                 = pool_name_prefix + "_" + std::to_string(next_pool_id.fetch_add(1));
        config->physical_block_count      = physical_block_count;
        config->total_size_bytes          = layout.total_size_bytes;
        config->memory_layouts            = {layout};
        config->use_device_malloc_backing = true;

        auto device_pool = std::make_shared<DeviceBlockPool>(config);
        RTP_LLM_CHECK(device_pool->init());
        pools.push_back(std::move(device_pool));
    }
    return pools;
}

void initializeTestGroupSet(const GroupSetPtr&                     group_set,
                            const std::vector<DeviceBlockPoolPtr>& device_pools,
                            size_t                                 logical_layer_bytes = 1,
                            size_t                                 group_set_id        = 0) {
    RTP_LLM_CHECK(group_set != nullptr && !device_pools.empty());
    CacheGroupType type               = CacheGroupType::FULL;
    size_t         seq_size_per_block = 1;
    if (const auto* swa = dynamic_cast<SWAGroupSet*>(group_set.get()); swa != nullptr) {
        type               = CacheGroupType::SWA;
        seq_size_per_block = swa->seqSizePerBlock();
    } else if (dynamic_cast<LinearGroupSet*>(group_set.get()) != nullptr) {
        type = CacheGroupType::LINEAR;
    }
    auto policy                = defaultCacheGroupPolicy(type);
    policy.enable_prefix_reuse = true;
    if (const auto* swa = dynamic_cast<SWAGroupSet*>(group_set.get()); swa != nullptr) {
        policy.sliding_window_size = static_cast<int>(swa->slidingWindowSize());
    }

    std::vector<block_transfer_engine_test::TestGroupConfig> groups;
    groups.reserve(device_pools.size());
    for (size_t group_id = 0; group_id < device_pools.size(); ++group_id) {
        groups.push_back(block_transfer_engine_test::makeTestGroupBase(
            policy, {0}, logical_layer_bytes, 0, 128, seq_size_per_block));
    }
    auto                     topology = block_transfer_engine_test::makeTestTopology(std::move(groups));
    std::vector<std::string> group_tags;
    group_tags.reserve(topology->groups().size());
    for (const auto& group : topology->groups()) {
        group_tags.push_back(group.tag);
    }
    group_set->initialize(group_set_id, topology, group_tags, {}, 0);
}

void initializeSingleMemberGroupSets(const std::vector<GroupSetPtr>&        group_sets,
                                     const std::vector<DeviceBlockPoolPtr>& device_pools,
                                     size_t                                 logical_layer_bytes = 1) {
    RTP_LLM_CHECK(!group_sets.empty() && group_sets.size() == device_pools.size());
    std::vector<block_transfer_engine_test::TestGroupConfig> groups;
    groups.reserve(group_sets.size());
    for (size_t group_set_id = 0; group_set_id < group_sets.size(); ++group_set_id) {
        const GroupSetPtr& group_set = group_sets[group_set_id];
        RTP_LLM_CHECK(group_set != nullptr);
        CacheGroupType type               = CacheGroupType::FULL;
        size_t         seq_size_per_block = 1;
        if (const auto* swa = dynamic_cast<SWAGroupSet*>(group_set.get()); swa != nullptr) {
            type               = CacheGroupType::SWA;
            seq_size_per_block = swa->seqSizePerBlock();
        } else if (dynamic_cast<LinearGroupSet*>(group_set.get()) != nullptr) {
            type = CacheGroupType::LINEAR;
        }
        auto policy                = defaultCacheGroupPolicy(type);
        policy.enable_prefix_reuse = true;
        if (const auto* swa = dynamic_cast<SWAGroupSet*>(group_set.get()); swa != nullptr) {
            policy.sliding_window_size = static_cast<int>(swa->slidingWindowSize());
        }
        groups.push_back(block_transfer_engine_test::makeTestGroupBase(
            policy, {static_cast<int>(group_set_id)}, logical_layer_bytes, 0, 128, seq_size_per_block));
    }
    auto   topology     = block_transfer_engine_test::makeTestTopology(std::move(groups));
    size_t group_set_id = 0;
    for (const auto& tag : topology->groupTags()) {
        group_sets[group_set_id]->initialize(group_set_id, topology, {tag}, {}, 0);
        ++group_set_id;
    }
}

class ThreadCompletion {
public:
    void markEntered() {
        std::lock_guard<std::mutex> lock(mutex_);
        entered_ = true;
        cv_.notify_all();
    }

    void waitUntilEntered() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return entered_; });
    }

    void markFinished() {
        std::lock_guard<std::mutex> lock(mutex_);
        finished_ = true;
        cv_.notify_all();
    }

    bool finished() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return finished_;
    }

private:
    mutable std::mutex      mutex_;
    std::condition_variable cv_;
    bool                    entered_{false};
    bool                    finished_{false};
};

class BlockTreeCacheTest: public ::testing::Test {
protected:
    void SetUp() override {
        resetCache();
    }

    void resetCache(std::shared_ptr<kmonitor::MetricsReporter> metrics_reporter = nullptr,
                    LastTierEvictionMode                       mode             = LastTierEvictionMode::ON_DEMAND) {
        cache_.reset();
        auto full_group = std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
        std::vector<GroupSetPtr> groups = {full_group};

        BlockTreeCacheConfig config;
        config.last_tier_evict_mode = mode;
        cache_ = makeBlockTreeCacheForTest(std::move(groups), config, nullptr, nullptr, std::move(metrics_reporter));
    }

    std::unique_ptr<BlockTreeCache> cache_;
};

TEST_F(BlockTreeCacheTest, OnlyPrefillThatReusedWritebackBlocksConfirmsFirstUse) {
    const CacheKeysType                        keys{100, 200, 300};
    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(1));
    for (size_t index = 0; index < resources.size(); ++index) {
        resources[index][0].device_blocks = {static_cast<BlockIdxType>(42 + index)};
    }
    cache_->insert({100}, {resources[0]}, Tier::DEVICE);
    auto early = cache_->match(keys);
    releaseRequestRefsForTest(*cache_, early.matched_device_resources);
    ASSERT_FALSE(cache_->insertExternalBlocks(keys, 1, resources, currentTimeMs() + 10000).hasError());
    const auto path = cache_->tree()->findNode(keys);
    ASSERT_EQ(path.size(), 3u);
    EXPECT_EQ(path[0]->unaccounted_writeback_version, -1);
    EXPECT_GE(path[1]->unaccounted_writeback_version, 0);
    EXPECT_GE(path[2]->unaccounted_writeback_version, 0);

    // This request computed the suffix itself, before the writeback published it.
    cache_->insert(keys, resources, Tier::DEVICE, false, {}, 0, 0, early.reuse_accounting);
    BlockTreeMatchResult probe;
    ASSERT_FALSE(cache_->matchForExternalInsert(keys, 1, probe).hasError());
    releaseRequestRefsForTest(*cache_, probe.matched_device_resources);
    EXPECT_GE(path[1]->unaccounted_writeback_version, 0);
    EXPECT_GE(path[2]->unaccounted_writeback_version, 0);

    auto first = cache_->match(keys);
    EXPECT_EQ(first.reuse_accounting.unaccountedBlocks(2), 1u);
    EXPECT_EQ(first.reuse_accounting.unaccountedBlocks(3), 2u);
    EXPECT_GE(path[1]->unaccounted_writeback_version, 0);
    EXPECT_GE(path[2]->unaccounted_writeback_version, 0);
    releaseRequestRefsForTest(*cache_, first.matched_device_resources);

    ASSERT_FALSE(cache_->insertExternalBlocks(keys, 1, resources, currentTimeMs() + 10000).hasError());
    EXPECT_EQ(path[0]->unaccounted_writeback_version, -1);
    EXPECT_GE(path[1]->unaccounted_writeback_version, 0);
    EXPECT_GE(path[2]->unaccounted_writeback_version, 0);
    cache_->insert({100, 200}, {resources[0], resources[1]}, Tier::DEVICE, false, {}, 0, 0, first.reuse_accounting);
    EXPECT_EQ(path[1]->unaccounted_writeback_version, -1);
    EXPECT_GE(path[2]->unaccounted_writeback_version, 0);
    auto second = cache_->match(keys);
    EXPECT_EQ(second.reuse_accounting.unaccountedBlocks(second.matched_device_blocks), 1u);
    releaseRequestRefsForTest(*cache_, second.matched_device_resources);
    cache_->insert(keys, resources, Tier::DEVICE, false, {}, 0, 0, second.reuse_accounting);
    ASSERT_FALSE(cache_->insertExternalBlocks(keys, 1, resources, currentTimeMs() + 10000).hasError());
    auto third = cache_->match(keys);
    EXPECT_EQ(third.reuse_accounting.unaccountedBlocks(third.matched_device_blocks), 0u);
    EXPECT_EQ(first.reuse_accounting.unaccountedBlocks(3), 2u);
    EXPECT_EQ(second.reuse_accounting.unaccountedBlocks(3), 1u);
    releaseRequestRefsForTest(*cache_, third.matched_device_resources);
}

TEST_F(BlockTreeCacheTest, ConcurrentMatchesBeforePrefillCommitAllKeepTheirAccountingSnapshot) {
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    resources[1][0].device_blocks = {43};
    ASSERT_FALSE(cache_->insertExternalBlocks({100, 200}, 0, resources, currentTimeMs() + 10000).hasError());
    std::atomic<size_t>      matched_requests{0};
    std::atomic<bool>        committed{false};
    std::atomic<size_t>      first_use_blocks{0};
    std::vector<std::thread> requests;
    for (size_t request = 0; request < 8; ++request) {
        requests.emplace_back([&]() {
            auto match = cache_->match({100, 200});
            matched_requests.fetch_add(1);
            while (!committed.load()) {
                std::this_thread::yield();
            }
            first_use_blocks.fetch_add(match.reuse_accounting.unaccountedBlocks(2));
            releaseRequestRefsForTest(*cache_, match.matched_device_resources);
        });
    }
    while (matched_requests.load() != requests.size()) {
        std::this_thread::yield();
    }
    auto winner = cache_->match({100, 200});
    cache_->insert({100, 200}, resources, Tier::DEVICE, false, {}, 0, 0, winner.reuse_accounting);
    releaseRequestRefsForTest(*cache_, winner.matched_device_resources);
    committed.store(true);
    for (auto& request : requests) {
        request.join();
    }
    EXPECT_EQ(first_use_blocks.load(), 16u);
    auto subsequent = cache_->match({100, 200});
    EXPECT_EQ(subsequent.reuse_accounting.unaccountedBlocks(2), 0u);
    releaseRequestRefsForTest(*cache_, subsequent.matched_device_resources);
}

TEST_F(BlockTreeCacheTest, WritebackAccountingSnapshotSurvivesNodeRecreation) {
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    ASSERT_FALSE(cache_->insertExternalBlocks({100}, 0, resources, currentTimeMs() + 10000).hasError());
    auto previous = cache_->match({100});
    releaseRequestRefsForTest(*cache_, previous.matched_device_resources);
    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE), 1);
    ASSERT_TRUE(cache_->tree()->findNode({100}).empty());
    resources[0][0].device_blocks = {43};
    ASSERT_FALSE(cache_->insertExternalBlocks({100}, 0, resources, currentTimeMs() + 10000).hasError());
    auto current = cache_->match({100});
    cache_->insert({100}, resources, Tier::DEVICE, false, {}, 0, 0, previous.reuse_accounting);
    EXPECT_GE(cache_->tree()->findNode({100}).front()->unaccounted_writeback_version, 0);
    cache_->insert({100}, resources, Tier::DEVICE, false, {}, 0, 0, current.reuse_accounting);
    EXPECT_EQ(previous.reuse_accounting.unaccountedBlocks(1), 1u);
    EXPECT_EQ(current.reuse_accounting.unaccountedBlocks(1), 1u);
    EXPECT_EQ(cache_->tree()->findNode({100}).front()->unaccounted_writeback_version, -1);
    releaseRequestRefsForTest(*cache_, current.matched_device_resources);
}

TEST_F(BlockTreeCacheTest, ResidentPrefillAccountsOnlyThePublishedPrefix) {
    const CacheKeysType                        keys{100, 200, 300};
    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(1));
    for (size_t index = 0; index < resources.size(); ++index) {
        resources[index][0].device_blocks = {static_cast<BlockIdxType>(42 + index)};
    }
    ASSERT_FALSE(cache_->insertExternalBlocks(keys, 0, resources, currentTimeMs() + 10000).hasError());
    const auto path = cache_->tree()->findNode(keys);
    ASSERT_EQ(path.size(), 3u);
    auto matched = cache_->match(keys);
    releaseRequestRefsForTest(*cache_, matched.matched_device_resources);
    path[1]->group_set_resources[0].transfer_state = GroupSetTransferState::EVICTING;
    cache_->insert(keys, resources, Tier::DEVICE, /*is_resident=*/true, {}, 0, 0, matched.reuse_accounting);
    EXPECT_EQ(path[0]->unaccounted_writeback_version, -1);
    EXPECT_GE(path[1]->unaccounted_writeback_version, 0);
    EXPECT_GE(path[2]->unaccounted_writeback_version, 0);
    path[1]->group_set_resources[0].transfer_state = GroupSetTransferState::IDLE;
    cache_->insert(keys, resources, Tier::DEVICE, /*is_resident=*/true, {}, 0, 0, matched.reuse_accounting);
    EXPECT_EQ(path[1]->unaccounted_writeback_version, -1);
    EXPECT_EQ(path[2]->unaccounted_writeback_version, -1);
}

TEST_F(BlockTreeCacheTest, IncompleteResidentInsertKeepsPrefixProtectedAndRetrySucceeds) {
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    resources[1][0].device_blocks = {43};
    cache_->insert({100, 200}, resources, Tier::DEVICE);
    const std::vector<TreeNode*> path = cache_->tree()->findNode({100, 200});
    ASSERT_EQ(path.size(), 2u);
    path[1]->group_set_resources[0].transfer_detached = true;
    {
        const size_t resident_prefix_length = cache_->insert({100, 200}, resources, Tier::DEVICE, true);
        EXPECT_EQ(resident_prefix_length, 1u);
    }
    EXPECT_TRUE(path[0]->is_resident);
    EXPECT_FALSE(path[1]->is_resident);
    path[1]->group_set_resources[0].transfer_detached = false;

    {
        const size_t resident_prefix_length = cache_->insert({100, 200}, resources, Tier::DEVICE, true);
        EXPECT_EQ(resident_prefix_length, 2u);
    }
    EXPECT_TRUE(path[1]->is_resident);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 0u);
    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 2, Tier::DEVICE), 0);
    {
        const size_t resident_prefix_length = cache_->insert({100, 200}, resources, Tier::DEVICE, true);
        EXPECT_EQ(resident_prefix_length, 2u);
    }
    BlockTreeMatchResult match = cache_->match({100, 200});
    EXPECT_EQ(match.matched_device_blocks, 2u);
    releaseRequestRefsForTest(*cache_, match.matched_device_resources);
}

TEST_F(BlockTreeCacheTest, MatchEmptyThenFullAndPartialPath) {
    BlockTreeMatchResult empty_result = cache_->match({100, 200, 300});
    EXPECT_EQ(empty_result.matched_device_blocks, 0u);
    EXPECT_TRUE(empty_result.matched_device_resources.empty());

    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    resources[1][0].device_blocks = {43};
    resources[2][0].device_blocks = {44};
    cache_->insert({100, 200, 300}, resources, Tier::DEVICE);

    BlockTreeMatchResult full_result = cache_->match({100, 200, 300});
    EXPECT_EQ(full_result.matched_device_blocks, 3u);
    EXPECT_EQ(cache_->matchedBlocksForGroup("group0", full_result.matched_device_resources),
              (BlockIndicesType{42, 43, 44}));
    block_tree_cache_test::releaseRequestRefsForTest(*cache_, full_result.matched_device_resources);

    BlockTreeMatchResult partial_result = cache_->match({100, 200, 999});
    EXPECT_EQ(partial_result.matched_device_blocks, 2u);
    EXPECT_EQ(cache_->matchedBlocksForGroup("group0", partial_result.matched_device_resources),
              (BlockIndicesType{42, 43}));
    block_tree_cache_test::releaseRequestRefsForTest(*cache_, partial_result.matched_device_resources);
}

TEST_F(BlockTreeCacheTest, ReusableDeviceBlocksIsReadOnlyAndRespectsPrefixValidity) {
    EXPECT_EQ(cache_->reusableDeviceBlocks({100, 200}), 0u);

    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    resources[1][0].device_blocks = {43};
    resources[2][0].device_blocks = {44};
    cache_->insert({100, 200, 300}, resources, Tier::DEVICE);

    EXPECT_EQ(cache_->reusableDeviceBlocks({100, 200, 999}), 2u);
    EXPECT_EQ(cache_->reusableDeviceBlocks({100, 200, 300}, [](size_t n) { return n <= 2; }), 2u);
    EXPECT_EQ(cache_->reusableDeviceBlocks({100, 200, 300}, [](size_t) { return false; }), 0u);

    // The peek does not take request references or consume the cached match.
    BlockTreeMatchResult match = cache_->match({100, 200, 300});
    EXPECT_EQ(match.matched_device_blocks, 3u);
    block_tree_cache_test::releaseRequestRefsForTest(*cache_, match.matched_device_resources);
}

TEST_F(BlockTreeCacheTest, ReuseTimeMetricsIncludeFirstIntervalAndReportFirstHitOnce) {
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    resources[1][0].device_blocks = {43};
    cache_->insert({100, 200}, resources, Tier::DEVICE);

    const std::vector<TreeNode*> path = cache_->tree()->findNode({100, 200});
    ASSERT_EQ(path.size(), 2u);
    for (TreeNode* node : path) {
        CandidateMeta& meta = node->group_set_resources[0].candidate_meta;
        EXPECT_GT(meta.tier_enter_time_us, 0);
        EXPECT_EQ(meta.tier_last_hit_time_us, 0);
        EXPECT_EQ(meta.last_access_time_us, meta.tier_enter_time_us);
        meta.tier_enter_time_us  = 1000;
        meta.last_access_time_us = 9000;
    }
    path[1]->group_set_resources[0].candidate_meta.tier_enter_time_us = 11000;

    const uint64_t                                      first_access_seq = cache_->evictor_.nextAccessSeq();
    std::vector<BlockTreeCacheReuseTimeMetrics>         first;
    for (TreeNode* node : path) {
        cache_->loader_.collectReuseTimeMetrics(node, 0, first_access_seq, 11000, first);
    }
    ASSERT_EQ(first.size(), 2u);
    for (size_t i = 0; i < first.size(); ++i) {
        EXPECT_EQ(first[i].tier, Tier::DEVICE);
        EXPECT_EQ(first[i].group_type, CacheGroupType::FULL);
        ASSERT_TRUE(first[i].reuse_block_first_hit_idletime_ms.has_value());
        EXPECT_EQ(*first[i].reuse_block_first_hit_idletime_ms, i == 0 ? 10 : 0);
        EXPECT_EQ(first[i].reuse_block_hit_idletime_ms, *first[i].reuse_block_first_hit_idletime_ms);
        EXPECT_EQ(path[i]->group_set_resources[0].candidate_meta.tier_last_hit_time_us, 11000);
        EXPECT_EQ(path[i]->group_set_resources[0].candidate_meta.last_access_time_us, 11000);
        EXPECT_EQ(path[i]->group_set_resources[0].candidate_meta.hit_count, 1u);
    }

    const uint64_t                                      second_access_seq = cache_->evictor_.nextAccessSeq();
    std::vector<BlockTreeCacheReuseTimeMetrics>         second;
    for (TreeNode* node : path) {
        cache_->loader_.collectReuseTimeMetrics(node, 0, second_access_seq, 15000, second);
    }
    ASSERT_EQ(second.size(), 2u);
    for (const auto& metrics_data : second) {
        EXPECT_FALSE(metrics_data.reuse_block_first_hit_idletime_ms.has_value());
        EXPECT_EQ(metrics_data.reuse_block_hit_idletime_ms, 4);
    }
    for (TreeNode* node : path) {
        const auto& meta = node->group_set_resources[0].candidate_meta;
        EXPECT_EQ(meta.tier_last_hit_time_us, 15000);
        EXPECT_EQ(meta.last_access_time_us, 15000);
        EXPECT_EQ(meta.hit_count, 2u);
    }
    const uint64_t                                      third_access_seq = cache_->evictor_.nextAccessSeq();
    std::vector<BlockTreeCacheReuseTimeMetrics>         third;
    for (TreeNode* node : path) {
        cache_->loader_.collectReuseTimeMetrics(node, 0, third_access_seq, 15000, third);
    }
    ASSERT_EQ(third.size(), 2u);
    for (const auto& metrics_data : third) {
        EXPECT_FALSE(metrics_data.reuse_block_first_hit_idletime_ms.has_value());
        EXPECT_EQ(metrics_data.reuse_block_hit_idletime_ms, 0);
    }
    for (TreeNode* node : path) {
        const auto& meta = node->group_set_resources[0].candidate_meta;
        EXPECT_EQ(meta.tier_last_hit_time_us, 15000);
        EXPECT_EQ(meta.last_access_time_us, 15000);
        EXPECT_EQ(meta.hit_count, 3u);
    }
}

TEST_F(BlockTreeCacheTest, ReuseTimeMetricsUseEachSourceTierEntryTime) {
    std::array<TreeNode, 3>   nodes;
    std::vector<TreeNode*>    path;
    const std::array<Tier, 3> tiers = {Tier::DEVICE, Tier::HOST, Tier::DISK};
    for (size_t i = 0; i < nodes.size(); ++i) {
        nodes[i].group_set_resources.resize(1);
        auto& resource = nodes[i].group_set_resources[0];
        resource.setBlocks(tiers[i], {42});
        resource.candidate_meta.tier_enter_time_us  = (i + 1) * 1000;
        resource.candidate_meta.last_access_time_us = 500;
        path.push_back(&nodes[i]);
    }
    const uint64_t                                      first_access_seq = cache_->evictor_.nextAccessSeq();
    std::vector<BlockTreeCacheReuseTimeMetrics>         first;
    for (TreeNode* node : path) {
        cache_->loader_.collectReuseTimeMetrics(node, 0, first_access_seq, 11000, first);
    }
    ASSERT_EQ(first.size(), 3u);
    for (size_t i = 0; i < first.size(); ++i) {
        EXPECT_EQ(first[i].tier, tiers[i]);
        ASSERT_TRUE(first[i].reuse_block_first_hit_idletime_ms.has_value());
        EXPECT_EQ(*first[i].reuse_block_first_hit_idletime_ms, 10 - i);
        EXPECT_EQ(first[i].reuse_block_hit_idletime_ms, 10 - i);
        EXPECT_EQ(nodes[i].group_set_resources[0].candidate_meta.tier_last_hit_time_us, 11000);
        EXPECT_EQ(nodes[i].group_set_resources[0].candidate_meta.last_access_time_us, 11000);
    }
    const uint64_t                                      second_access_seq = cache_->evictor_.nextAccessSeq();
    std::vector<BlockTreeCacheReuseTimeMetrics>         second;
    for (TreeNode* node : path) {
        cache_->loader_.collectReuseTimeMetrics(node, 0, second_access_seq, 16000, second);
    }
    ASSERT_EQ(second.size(), 3u);
    for (const auto& metrics_data : second) {
        EXPECT_FALSE(metrics_data.reuse_block_first_hit_idletime_ms.has_value());
        EXPECT_EQ(metrics_data.reuse_block_hit_idletime_ms, 5);
    }
}

TEST_F(BlockTreeCacheTest, ReportReuseTimeMetricsAggregatesPerTierAndGroupType) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    const kmonitor::MetricsTags                 base_tags("role", "prefill");
    auto                          metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", base_tags);
    BlockTreeCacheMetricsReporter reporter(metrics_reporter);
    auto*                         metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheReuseMetrics>();
    ASSERT_NE(metrics, nullptr);
    RtpLLMCacheReuseMetricsCollector collector;
    collector.report_reuse_metrics = true;
    metrics_reporter->report<RtpLLMCacheReuseMetrics, RtpLLMCacheReuseMetricsCollector>(nullptr, &collector);
    reporter.reportCacheReuseTimeMetrics({});
    EXPECT_EQ(metricSeriesCount(metrics->reuse_block_first_hit_idletime_ms_metric), 0u);
    EXPECT_EQ(metricSeriesCount(metrics->reuse_block_hit_idletime_ms_metric), 0u);

    std::vector<BlockTreeCacheReuseTimeMetrics> metrics_list;
    for (int64_t value : {12, 9, 0}) {
        for (Tier tier : {Tier::DEVICE, Tier::HOST, Tier::DISK}) {
            for (CacheGroupType group_type : {CacheGroupType::FULL, CacheGroupType::SWA, CacheGroupType::LINEAR}) {
                const int64_t                offset = 100 * static_cast<int>(tier) + 10 * static_cast<int>(group_type);
                const std::optional<int64_t> first_hit =
                    value == 9 ? std::nullopt : std::optional<int64_t>(value + offset);
                metrics_list.push_back({tier, group_type, first_hit, value + offset});
            }
        }
    }
    for (int batch = 1; batch <= 2; ++batch) {
        reporter.reportCacheReuseTimeMetrics(metrics_list);
        EXPECT_EQ(metricSeriesCount(metrics->reuse_block_first_hit_idletime_ms_metric), 9u);
        EXPECT_EQ(metricSeriesCount(metrics->reuse_block_hit_idletime_ms_metric), 9u);
        for (Tier tier : {Tier::DEVICE, Tier::HOST, Tier::DISK}) {
            for (CacheGroupType group_type : {CacheGroupType::FULL, CacheGroupType::SWA, CacheGroupType::LINEAR}) {
                const int64_t         offset = 100 * static_cast<int>(tier) + 10 * static_cast<int>(group_type);
                kmonitor::MetricsTags tags   = base_tags;
                tags.AddTag("tier", tierName(tier));
                tags.AddTag("group_type", metricCacheGroupTypeName(group_type));
                for (auto* metric :
                     {metrics->reuse_block_first_hit_idletime_ms_metric, metrics->reuse_block_hit_idletime_ms_metric}) {
                    const auto serving_tags = kmonTagsWithServiceStatus(&tags);
                    auto*      series       = metric->DeclareMetric(&serving_tags);
                    auto*      gauge        = dynamic_cast<kmonitor::GaugeMetric*>(series);
                    ASSERT_NE(gauge, nullptr);
                    const double mean = offset + (metric == metrics->reuse_block_hit_idletime_ms_metric ? 7 : 6);
                    EXPECT_EQ(gauge->calculator_.Count(), batch);
                    EXPECT_DOUBLE_EQ(gauge->calculator_.Sum(), batch * mean);
                    EXPECT_DOUBLE_EQ(gauge->calculator_.Min(), mean);
                    EXPECT_DOUBLE_EQ(gauge->calculator_.Max(), mean);
                    EXPECT_TRUE(metric->UndeclareMetric(series));
                }
            }
        }
    }
}

TEST_F(BlockTreeCacheTest, ReportReuseTimeMetricsPreservesMissingFirstHitAndFractionalMean) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    auto metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(metrics_reporter);
    auto*                         metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheReuseMetrics>();
    kmonitor::MetricsTags         tags("tier", "DEVICE");
    tags.AddTag("group_type", "full");

    reporter.reportCacheReuseTimeMetrics(
        {{Tier::DEVICE, CacheGroupType::FULL, std::nullopt, 3}, {Tier::DEVICE, CacheGroupType::FULL, std::nullopt, 4}});
    EXPECT_EQ(metricSeriesCount(metrics->reuse_block_first_hit_idletime_ms_metric), 0u);
    expectCountSamples(metrics->reuse_block_hit_idletime_ms_metric, tags, 1);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->reuse_block_hit_idletime_ms_metric, tags), 3.5);

    reporter.reportCacheReuseTimeMetrics(
        {{Tier::DEVICE, CacheGroupType::FULL, 0, 0}, {Tier::DEVICE, CacheGroupType::FULL, std::nullopt, 2}});
    expectCountSamples(metrics->reuse_block_first_hit_idletime_ms_metric, tags, 1);
    expectCountSamples(metrics->reuse_block_hit_idletime_ms_metric, tags, 1);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->reuse_block_first_hit_idletime_ms_metric, tags), 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->reuse_block_hit_idletime_ms_metric, tags), 1);
}

TEST_F(BlockTreeCacheTest, AccumulateTransferBytesAggregatesDescriptors) {
    const std::vector<GroupSetPtr>&       group_sets  = cache_->groupSets();
    const DeviceBlockPoolPtr&             device_pool = group_sets[0]->devicePools()[0];
    const std::vector<TransferDescriptor> descs       = {
        TransferDescriptor::deviceToHost(0, {1}, 10),
        TransferDescriptor::deviceToHost(0, {2}, 11),
    };
    BlockTreeTransferBytes transfer_bytes;

    BlockTreeCacheMetricsReporter reporter{nullptr};
    reporter.accumulateTransferBytes(descs, group_sets, transfer_bytes);

    ASSERT_EQ(transfer_bytes.size(), 1u);
    const auto bytes_it = transfer_bytes.find({device_pool->poolName(), CacheGroupType::FULL});
    ASSERT_NE(bytes_it, transfer_bytes.end());
    EXPECT_EQ(bytes_it->second, 2 * device_pool->blockSizeBytes());
}

TEST_F(BlockTreeCacheTest, ReportTransferFinishedAcceptsSuccessfulDescriptors) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    const std::vector<GroupSetPtr>&             group_sets = cache_->groupSets();
    const std::vector<TransferDescriptor>       descs      = {
        TransferDescriptor::deviceToHost(0, {1}, 10),
        TransferDescriptor::deviceToHost(0, {2}, 11),
    };
    kmonitor::MetricsTags         tags;
    BlockTreeCacheMetricsReporter reporter(std::make_shared<kmonitor::MetricsReporter>("", "", tags));

    const int64_t begin_time_us = reporter.reportTransferStarted(TransferOperation::EVICT, Tier::DEVICE, Tier::HOST);
    reporter.reportTransferFinished(
        TransferOperation::EVICT, Tier::DEVICE, Tier::HOST, descs.size(), begin_time_us, true, descs, group_sets);

    const size_t operation_index = static_cast<size_t>(TransferOperation::EVICT);
    const size_t direction_index =
        static_cast<size_t>(BlockTreeCacheMetricsReporter::transferDirectionIndex(Tier::DEVICE, Tier::HOST));
    EXPECT_EQ(reporter.transfer_in_flight_[operation_index][direction_index].load(), 0);
}

class BlockTreeCacheMetricsTest: public ::testing::Test {
protected:
    block_tree_cache_test::ScopedServingMetrics serving_metrics_;
};

TEST_F(BlockTreeCacheMetricsTest, PoolIOMetricsUseCumulativeBytesAndElapsedTime) {
    auto  io     = std::make_unique<block_transfer_engine_test::StatusDiskBlockIO>(DiskBlockIOStatus::OK);
    auto* io_ptr = io.get();
    auto  pool   = makeDiskPool(6000, 4, std::move(io));
    const std::vector<GroupSetPtr> groups = {
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{}, nullptr, pool)};
    BlockTreeCacheMetricsReporter reporter(nullptr);
    const auto                    start = std::chrono::steady_clock::time_point{};
    std::vector<char>             buffer(pool->strideBytes());
    ASSERT_EQ(pool->strideBytes(), 8192u);
    ASSERT_EQ(pool->read(1, buffer.data(), buffer.size()), BlockIOStatus::OK);

    auto metrics_list = reporter.collectPoolMetrics(groups, start);
    ASSERT_EQ(metrics_list.size(), 1u);
    EXPECT_EQ(metrics_list[0].read_bytes, 8192);
    EXPECT_EQ(metrics_list[0].write_bytes, 0);
    EXPECT_EQ(metrics_list[0].tier, Tier::DISK);
    EXPECT_EQ(metrics_list[0].read_bandwidth_bytes_per_sec, 0);
    EXPECT_EQ(metrics_list[0].write_bandwidth_bytes_per_sec, 0);

    ASSERT_EQ(pool->read({1, 2}, {buffer.data(), buffer.data()}, buffer.size()), BlockIOStatus::OK);
    ASSERT_EQ(pool->write(1, buffer.data(), buffer.size()), BlockIOStatus::OK);
    metrics_list = reporter.collectPoolMetrics(groups, start + std::chrono::seconds(2));
    ASSERT_EQ(metrics_list.size(), 1u);
    EXPECT_EQ(metrics_list[0].read_bytes, 24576);
    EXPECT_EQ(metrics_list[0].write_bytes, 8192);
    EXPECT_EQ(metrics_list[0].read_bandwidth_bytes_per_sec, 8192);
    EXPECT_EQ(metrics_list[0].write_bandwidth_bytes_per_sec, 4096);

    metrics_list = reporter.collectPoolMetrics(groups, start + std::chrono::milliseconds(2500));
    ASSERT_EQ(metrics_list.size(), 1u);
    EXPECT_EQ(metrics_list[0].read_bytes, 24576);
    EXPECT_EQ(metrics_list[0].write_bytes, 8192);
    EXPECT_EQ(metrics_list[0].read_bandwidth_bytes_per_sec, 0);
    EXPECT_EQ(metrics_list[0].write_bandwidth_bytes_per_sec, 0);

    io_ptr->setStatus(DiskBlockIOStatus::IO_ERROR);
    EXPECT_EQ(pool->read(1, buffer.data(), buffer.size()), BlockIOStatus::IO_ERROR);
    EXPECT_EQ(pool->write(1, buffer.data(), buffer.size()), BlockIOStatus::IO_ERROR);
    metrics_list = reporter.collectPoolMetrics(groups, start + std::chrono::seconds(3));
    ASSERT_EQ(metrics_list.size(), 1u);
    EXPECT_EQ(metrics_list[0].read_bytes, 24576);
    EXPECT_EQ(metrics_list[0].write_bytes, 8192);
    EXPECT_EQ(metrics_list[0].read_bandwidth_bytes_per_sec, 0);
    EXPECT_EQ(metrics_list[0].write_bandwidth_bytes_per_sec, 0);

    io_ptr->setStatus(DiskBlockIOStatus::OK);
    ASSERT_EQ(pool->read(1, buffer.data(), buffer.size()), BlockIOStatus::OK);
    metrics_list = reporter.collectPoolMetrics(groups, start + std::chrono::seconds(3));
    ASSERT_EQ(metrics_list.size(), 1u);
    EXPECT_EQ(metrics_list[0].read_bytes, 32768);
    EXPECT_EQ(metrics_list[0].write_bytes, 8192);
    EXPECT_EQ(metrics_list[0].total_blocks, 4u);
    EXPECT_FALSE(metrics_list[0].read_bandwidth_bytes_per_sec.has_value());
    EXPECT_FALSE(metrics_list[0].write_bandwidth_bytes_per_sec.has_value());
    metrics_list = reporter.collectPoolMetrics(groups, start + std::chrono::seconds(4));
    ASSERT_EQ(metrics_list.size(), 1u);
    EXPECT_EQ(metrics_list[0].read_bytes, 32768);
    EXPECT_EQ(metrics_list[0].write_bytes, 8192);
    EXPECT_EQ(metrics_list[0].read_bandwidth_bytes_per_sec, 8192);
}

TEST_F(BlockTreeCacheMetricsTest, PoolIOMetricsOnlyPopulateDiskWithIndependentPools) {
    auto first_pool =
        block_transfer_engine_test::makeDiskPool(6000, 4, "/tmp", std::make_unique<MemoryDiskBlockIO>(), "first_disk");
    auto second_pool =
        block_transfer_engine_test::makeDiskPool(3000, 4, "/tmp", std::make_unique<MemoryDiskBlockIO>(), "second_disk");
    auto first_group  = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{}, nullptr, first_pool);
    auto second_group = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{}, nullptr, second_pool);
    auto host_group = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{}, makeHostPool(3000, 4), nullptr);
    const std::vector<GroupSetPtr> groups = {first_group, second_group, host_group};
    BlockTreeCacheMetricsReporter  reporter(nullptr);
    const auto                     start             = std::chrono::steady_clock::time_point{};
    const auto                     initial_metrics_list = reporter.collectPoolMetrics(groups, start);
    ASSERT_EQ(initial_metrics_list.size(), 3u);
    for (size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(initial_metrics_list[i].read_bytes, 0);
        EXPECT_EQ(initial_metrics_list[i].write_bytes, 0);
    }

    std::vector<char> buffer(first_pool->strideBytes());
    ASSERT_EQ(first_pool->read(1, buffer.data(), first_pool->strideBytes()), BlockIOStatus::OK);
    ASSERT_EQ(second_pool->write(1, buffer.data(), second_pool->strideBytes()), BlockIOStatus::OK);
    const auto metrics_list = reporter.collectPoolMetrics(groups, start + std::chrono::milliseconds(500));
    ASSERT_EQ(metrics_list.size(), 3u);
    EXPECT_EQ(metrics_list[0].pool_name, "first_disk");
    EXPECT_EQ(metrics_list[0].read_bytes, 8192);
    EXPECT_EQ(metrics_list[0].write_bytes, 0);
    EXPECT_EQ(metrics_list[0].read_bandwidth_bytes_per_sec, 16384);
    EXPECT_EQ(metrics_list[0].write_bandwidth_bytes_per_sec, 0);
    EXPECT_EQ(metrics_list[1].pool_name, "second_disk");
    EXPECT_EQ(metrics_list[1].read_bytes, 0);
    EXPECT_EQ(metrics_list[1].write_bytes, 4096);
    EXPECT_EQ(metrics_list[1].read_bandwidth_bytes_per_sec, 0);
    EXPECT_EQ(metrics_list[1].write_bandwidth_bytes_per_sec, 8192);
    EXPECT_EQ(metrics_list[2].tier, Tier::HOST);
    EXPECT_FALSE(metrics_list[2].read_bytes.has_value());
    EXPECT_FALSE(metrics_list[2].write_bytes.has_value());
    EXPECT_FALSE(metrics_list[2].read_bandwidth_bytes_per_sec.has_value());
    EXPECT_FALSE(metrics_list[2].write_bandwidth_bytes_per_sec.has_value());
}

TEST_F(BlockTreeCacheMetricsTest, UnfreezeMetricsCountUniqueTargetsPerPoolAndBackend) {
    auto monitor = std::make_shared<kmonitor::KMonitor>("unfreeze_pool_test");
    monitor->SetServiceName("");
    auto reporter = std::make_shared<kmonitor::MetricsReporter>(monitor, "", kmonitor::MetricsTags());
    BlockTreeCacheMetricsReporter metrics_reporter(reporter, false);
    auto snapshot_unfreeze_blocks = [&](const char* pool_name, Tier tier, const char* backend, bool forced = false) {
        kmonitor::MetricsTags tags("pool_name", pool_name);
        tags.AddTag("tier", tierName(tier));
        tags.AddTag("backend", backend);
        tags.AddTag("forced", forced ? "true" : "false");
        return snapshotQps(reporter->getMetricsGroup<RtpLLMCachePoolMetrics>()->unfreeze_blocks_qps_metric,
                           tags,
                           "rtp_llm_kv_cache_unfreeze_blocks_qps");
    };
    auto first_config                   = std::make_shared<HostBlockPoolConfig>();
    first_config->pool_name             = "first";
    first_config->physical_block_count  = 4;
    first_config->pool_type             = BlockPoolType::HOST;
    auto second_config                  = std::make_shared<HostBlockPoolConfig>();
    second_config->pool_name            = "second";
    second_config->physical_block_count = 4;
    second_config->pool_type            = BlockPoolType::HOST;
    auto source_config                  = std::make_shared<HostBlockPoolConfig>();
    source_config->pool_name            = "source";
    source_config->physical_block_count = 4;
    source_config->pool_type             = BlockPoolType::HOST;
    auto                          first  = std::make_shared<HostBlockPool>(first_config);
    auto                          second = std::make_shared<HostBlockPool>(second_config);
    auto                          source = std::make_shared<HostBlockPool>(source_config);
    std::vector<CachePoolMetrics> pools(4);
    pools[0].pool_name       = "first";
    pools[0].tier            = Tier::HOST;
    pools[1].pool_name       = "second";
    pools[1].tier            = Tier::HOST;
    pools[2].pool_name       = "source";
    pools[2].tier            = Tier::DEVICE;
    pools[3].pool_name       = "disk";
    pools[3].tier            = Tier::DISK;
    auto report_pool_metrics = [&] {
        RtpLLMCachePoolMetricsCollector collector;
        collector.report_frozen_ref_blocks = true;
        for (const auto& pool : pools) {
            kmonitor::MetricsTags tags("pool_name", pool.pool_name);
            tags.AddTag("tier", tierName(pool.tier));
            reporter->report<RtpLLMCachePoolMetrics, RtpLLMCachePoolMetricsCollector>(&tags, &collector);
        }
    };
    auto expect_zero_metrics = [&] {
        report_pool_metrics();
        for (const auto& pool : pools) {
            for (const char* backend : {"local", "kvcm"}) {
                for (bool forced : {false, true}) {
                    EXPECT_DOUBLE_EQ(snapshot_unfreeze_blocks(pool.pool_name.c_str(), pool.tier, backend, forced), 0);
                }
            }
        }
    };
    expect_zero_metrics();
    std::string backend = "local";
    std::vector<TransferTargetBlock> targets = {{first, 1}, {first, 2}, {first, 1}, {second, 1}};
    metrics_reporter.reportUnfreezeMetrics(targets, backend, false);
    backend = "kvcm";
    targets.resize(2);
    metrics_reporter.reportUnfreezeMetrics(targets, backend, false);
    metrics_reporter.reportUnfreezeMetrics(targets, backend, true);
    backend = "local";
    metrics_reporter.reportUnfreezeMetrics(targets, backend, true);
    report_pool_metrics();
    EXPECT_DOUBLE_EQ(snapshot_unfreeze_blocks("first", Tier::HOST, "kvcm", true), 2);
    EXPECT_DOUBLE_EQ(snapshot_unfreeze_blocks("first", Tier::HOST, "local", true), 2);
    EXPECT_DOUBLE_EQ(snapshot_unfreeze_blocks("first", Tier::HOST, "local"), 2);
    EXPECT_DOUBLE_EQ(snapshot_unfreeze_blocks("second", Tier::HOST, "local"), 1);
    EXPECT_DOUBLE_EQ(snapshot_unfreeze_blocks("first", Tier::HOST, "kvcm"), 2);
    EXPECT_DOUBLE_EQ(snapshot_unfreeze_blocks("second", Tier::HOST, "kvcm"), 0);
    EXPECT_DOUBLE_EQ(snapshot_unfreeze_blocks("source", Tier::DEVICE, "local"), 0);
    expect_zero_metrics();
}

TEST_F(BlockTreeCacheMetricsTest, FrozenMetricIsOwnerOnlyAndIncludesZeroForEveryTier) {
    auto reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    RtpLLMCachePoolMetricsCollector collector;
    auto*                           metrics = reporter->getMetricsGroup<RtpLLMCachePoolMetrics>();
    ASSERT_NE(metrics, nullptr);
    for (const Tier tier : {Tier::DEVICE, Tier::HOST, Tier::DISK}) {
        kmonitor::MetricsTags tags("pool_name", "shared_name");
        tags.AddTag("tier", tierName(tier));
        collector.report_frozen_ref_blocks = false;
        collector.frozen_ref_blocks        = 9;
        const auto series_before           = metricSeriesCount(metrics->frozen_ref_blocks_metric);
        const auto unfreeze_series_before  = metricSeriesCount(metrics->unfreeze_blocks_qps_metric);
        ASSERT_TRUE((reporter->report<RtpLLMCachePoolMetrics, RtpLLMCachePoolMetricsCollector>(&tags, &collector)));
        EXPECT_EQ(metricSeriesCount(metrics->frozen_ref_blocks_metric), series_before);
        EXPECT_EQ(metricSeriesCount(metrics->unfreeze_blocks_qps_metric), unfreeze_series_before);
        collector.report_frozen_ref_blocks = true;
        collector.frozen_ref_blocks        = 0;
        ASSERT_TRUE((reporter->report<RtpLLMCachePoolMetrics, RtpLLMCachePoolMetricsCollector>(&tags, &collector)));
        EXPECT_EQ(metricSeriesCount(metrics->frozen_ref_blocks_metric), series_before + 1);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->frozen_ref_blocks_metric, tags), 0);
        collector.frozen_ref_blocks = 2;
        ASSERT_TRUE((reporter->report<RtpLLMCachePoolMetrics, RtpLLMCachePoolMetricsCollector>(&tags, &collector)));
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->frozen_ref_blocks_metric, tags), 2);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_ref_blocks_metric, tags), 0);
    }
    EXPECT_EQ(metricSeriesCount(metrics->frozen_ref_blocks_metric), 3u);
    EXPECT_EQ(metricSeriesCount(metrics->eviction_ref_blocks_metric), 3u);
}

TEST_F(BlockTreeCacheMetricsTest, FrozenSnapshotsTrackReferencesAcrossAllTiers) {
    auto device = makeDevicePool({{16, 0}}, 4, "shared_frozen_device");
    auto host   = makeHostPool(16, 4);
    auto disk   = makeDiskPool(16, 4, std::make_unique<MemoryDiskBlockIO>());
    auto group  = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device}, host, disk);
    BlockTreeCacheMetricsReporter  reporter(nullptr);
    const std::vector<GroupSetPtr> groups{
        group, std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device}, nullptr, nullptr)};
    const auto before = reporter.collectPoolMetrics(groups);
    ASSERT_EQ(before.size(), 3u);
    for (const auto& metrics_data : before) {
        EXPECT_EQ(metrics_data.frozen_ref_blocks, 0u);
    }
    for (IBlockPool* pool : {static_cast<IBlockPool*>(device.get()),
                             static_cast<IBlockPool*>(host.get()),
                             static_cast<IBlockPool*>(disk.get())}) {
        auto block = pool->malloc();
        ASSERT_TRUE(block.has_value());
        pool->incTreeRef(*block, BlockTreeRefType::EVICT);
        pool->freezeBlock(*block);
        pool->freezeBlock(*block);
        pool->decTreeRef(*block, BlockTreeRefType::EVICT);
    }
    const auto after = reporter.collectPoolMetrics(groups);
    ASSERT_EQ(after.size(), 3u);
    for (const auto& metrics_data : after) {
        EXPECT_EQ(metrics_data.frozen_ref_blocks, 1u);
        EXPECT_EQ(metrics_data.load_ref_blocks, 0u);
        EXPECT_EQ(metrics_data.eviction_ref_blocks, 0u);
    }
}

TEST_F(BlockTreeCacheMetricsTest, ExternalOwnerSnapshotsAndMetricsUseExistingPoolTags) {
    auto        pools = makeStructuralDevicePools(1, "external_owner_metrics");
    const auto& pool  = pools.front();
    auto        group = std::make_shared<FullGroupSet>(pools, nullptr, nullptr);
    initializeTestGroupSet(group, pools);
    const auto blocks = pool->malloc(2).value();
    pool->incRef(blocks.front());
    pool->incRef(blocks.front(), DeviceBlockRefType::REMOTE_CONNECTOR);
    pool->incRef(blocks.back(), DeviceBlockRefType::REMOTE_CONNECTOR);
    pool->incRef(blocks.back(), DeviceBlockRefType::PD_CONNECTOR);

    BlockTreeCacheMetricsReporter snapshot_reporter(nullptr);
    const auto                    metrics_list = snapshot_reporter.collectPoolMetrics({group});
    ASSERT_EQ(metrics_list.size(), 1u);
    EXPECT_EQ(metrics_list.front().request_ref_blocks, 1u);
    EXPECT_EQ(metrics_list.front().remote_connector_ref_blocks, 2u);
    EXPECT_EQ(metrics_list.front().pd_connector_ref_blocks, 1u);
    EXPECT_EQ(metrics_list.front().active_blocks, 2u);

    auto                  reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    auto*                 metrics  = reporter->getMetricsGroup<RtpLLMCachePoolMetrics>();
    kmonitor::MetricsTags tags("pool_name", pool->poolName());
    tags.AddTag("tier", "DEVICE");
    RtpLLMCachePoolMetricsCollector collector;
    collector.request_ref_blocks          = metrics_list.front().request_ref_blocks;
    collector.remote_connector_ref_blocks = metrics_list.front().remote_connector_ref_blocks;
    collector.pd_connector_ref_blocks     = metrics_list.front().pd_connector_ref_blocks;
    ASSERT_TRUE((reporter->report<RtpLLMCachePoolMetrics, RtpLLMCachePoolMetricsCollector>(&tags, &collector)));
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->request_ref_blocks_metric, tags, "rtp_llm_kv_cache_request_ref_blocks"), 1);
    EXPECT_DOUBLE_EQ(
        snapshotQps(metrics->remote_connector_ref_blocks_metric, tags, "rtp_llm_kv_cache_remote_connector_ref_blocks"),
        2);
    EXPECT_DOUBLE_EQ(
        snapshotQps(metrics->pd_connector_ref_blocks_metric, tags, "rtp_llm_kv_cache_pd_connector_ref_blocks"), 1);

    pool->decRef(blocks.front());
    pool->decRef(blocks, DeviceBlockRefType::REMOTE_CONNECTOR);
    pool->decRef(blocks.back(), DeviceBlockRefType::PD_CONNECTOR);
    collector.request_ref_blocks          = 0;
    collector.remote_connector_ref_blocks = 0;
    collector.pd_connector_ref_blocks     = 0;
    ASSERT_TRUE((reporter->report<RtpLLMCachePoolMetrics, RtpLLMCachePoolMetricsCollector>(&tags, &collector)));
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->request_ref_blocks_metric, tags), 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->remote_connector_ref_blocks_metric, tags), 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->pd_connector_ref_blocks_metric, tags), 0);
    EXPECT_EQ(pool->freeBlocksNum(), pool->totalBlocksNum());
    EXPECT_TRUE(reporter->getTags().FindTag("tier").empty());
    EXPECT_TRUE(reporter->getTags().FindTag("pool_name").empty());
}

TEST_F(BlockTreeCacheMetricsTest, PoolIOMetricsOnlyReportPopulatedValues) {
    auto metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    for (const Tier tier : {Tier::DEVICE, Tier::HOST, Tier::DISK}) {
        RtpLLMCachePoolMetricsCollector collector;
        if (tier == Tier::DISK) {
            collector.read_bytes                    = 24576;
            collector.write_bytes                   = 8192;
            collector.read_bandwidth_bytes_per_sec  = 8192;
            collector.write_bandwidth_bytes_per_sec = 4096;
        }
        kmonitor::MetricsTags tags("pool_name", tierName(tier));
        tags.AddTag("tier", tierName(tier));
        ASSERT_TRUE(
            (metrics_reporter->report<RtpLLMCachePoolMetrics, RtpLLMCachePoolMetricsCollector>(&tags, &collector)));
    }
    auto* metrics = metrics_reporter->getMetricsGroup<RtpLLMCachePoolMetrics>();
    ASSERT_NE(metrics, nullptr);
    EXPECT_EQ(metricSeriesCount(metrics->total_blocks_metric), 3u);
    EXPECT_EQ(metricSeriesCount(metrics->read_bytes_metric), 1u);
    EXPECT_EQ(metricSeriesCount(metrics->write_bytes_metric), 1u);
    EXPECT_EQ(metricSeriesCount(metrics->read_bandwidth_bytes_per_sec_metric), 1u);
    EXPECT_EQ(metricSeriesCount(metrics->write_bandwidth_bytes_per_sec_metric), 1u);
    kmonitor::MetricsTags tags("pool_name", "DISK");
    tags.AddTag("tier", "DISK");
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->read_bytes_metric, tags), 24576);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->write_bytes_metric, tags), 8192);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->read_bandwidth_bytes_per_sec_metric, tags), 8192);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->write_bandwidth_bytes_per_sec_metric, tags), 4096);

    RtpLLMCachePoolMetricsCollector idle_collector;
    idle_collector.read_bytes                    = 24576;
    idle_collector.write_bytes                   = 8192;
    idle_collector.read_bandwidth_bytes_per_sec  = 0;
    idle_collector.write_bandwidth_bytes_per_sec = 0;
    ASSERT_TRUE(
        (metrics_reporter->report<RtpLLMCachePoolMetrics, RtpLLMCachePoolMetricsCollector>(&tags, &idle_collector)));
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->read_bytes_metric, tags), 24576);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->write_bytes_metric, tags), 8192);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->read_bandwidth_bytes_per_sec_metric, tags), 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->write_bandwidth_bytes_per_sec_metric, tags), 0);
}

TEST_F(BlockTreeCacheMetricsTest, PendingNodeHardStopPreservesCommonTags) {
    kmonitor::MetricsTags         common_tags("dp_rank", "7");
    auto                          metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", common_tags);
    BlockTreeCacheMetricsReporter reporter(metrics_reporter);
    BlockTreeCacheMetricsReporter disabled(nullptr);
    disabled.reportInsertHardStop();

    auto* metric = metrics_reporter->getMetricsGroup<RtpLLMCacheInsertMetrics>()->insert_hard_stop_qps_metric;
    EXPECT_EQ(metric->GetMetricType(), kmonitor::QPS);
    EXPECT_EQ(metricSeriesCount(metric), 0u);
    reporter.reportInsertHardStop();
    reporter.reportInsertHardStop();
    EXPECT_DOUBLE_EQ(snapshotQps(metric, common_tags, "rtp_llm_kv_cache_insert_hard_stop_qps"), 2);
    EXPECT_EQ(metricSeriesCount(metric), 1u);
    EXPECT_EQ(metrics_reporter->getTags().FindTag("dp_rank"), "7");
    EXPECT_TRUE(metrics_reporter->getTags().FindTag("reason").empty());
    EXPECT_TRUE(metrics_reporter->getTags().FindTag("tier").empty());
    EXPECT_TRUE(metrics_reporter->getTags().FindTag("operation").empty());
}

TEST_F(BlockTreeCacheTest, PendingNodeHardStopReportsOnceAndAllowsInsertAfterRelease) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    auto metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    auto group =
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{makeStructuralDevicePool(0)}, nullptr, nullptr);
    cache_ = makeBlockTreeCacheForTest({group}, BlockTreeCacheConfig{}, nullptr, nullptr, metrics_reporter);
    auto* tree = cache_->tree();
    auto* node = tree->insertNode({100}, {{GroupSetResource{}}}, true, false).path.front();
    tree->referenceNodeForNonOwnerTransfer(node);
    tree->removeNodeAndEmptyAncestors(node);

    GroupSetResource device;
    device.device_blocks = {42};
    cache_->insert({100, 200}, {{device}, {device}}, Tier::DEVICE);

    auto* metric = metrics_reporter->getMetricsGroup<RtpLLMCacheInsertMetrics>()->insert_hard_stop_qps_metric;
    kmonitor::MetricsTags tags;
    EXPECT_EQ(metricSeriesCount(metric), 1u);
    EXPECT_DOUBLE_EQ(snapshotQps(metric, tags), 1);
    EXPECT_TRUE(tree->findNode({100, 200}).empty());

    tree->removePendingNodes({{node, 1}});
    cache_->insert({100, 200}, {{device}, {device}}, Tier::DEVICE);
    EXPECT_EQ(tree->findNode({100, 200}).size(), 2u);
    EXPECT_EQ(metricSeriesCount(metric), 1u);
    EXPECT_DOUBLE_EQ(snapshotQps(metric, tags), 0);
}

TEST_F(BlockTreeCacheTest, InsertReplacesIdleLowerTierFullRefillsSwaAndRefreshesCandidates) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    for (Tier tier : {Tier::HOST, Tier::DISK}) {
        SCOPED_TRACE(tierName(tier));
        auto full = std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{makeStructuralDevicePool(0)},
            block_tree_cache_test::makeHostPool(1, 4),
            block_tree_cache_test::makeDiskPool(1, 4, std::make_unique<block_tree_cache_test::MemoryDiskBlockIO>()));
        auto swa = std::make_shared<SWAGroupSet>(
            128, 64, std::vector<DeviceBlockPoolPtr>{makeStructuralDevicePool(1)}, nullptr, nullptr);
        auto                 reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
        BlockTreeCacheConfig config;
        config.enable_host_cache = true;
        config.enable_disk_cache = true;
        auto        cache        = makeBlockTreeCacheForTest({full, swa}, config, nullptr, nullptr, reporter);
        IBlockPool* pool         = tier == Tier::HOST ? static_cast<IBlockPool*>(full->hostPool().get()) :
                                                        static_cast<IBlockPool*>(full->diskPool().get());
        const auto  old_blocks   = full->allocateBlocks(2, tier, BlockTreeRefType::EVICT);
        ASSERT_TRUE(old_blocks.has_value());
        std::vector<std::vector<GroupSetResource>> original(2, std::vector<GroupSetResource>(2));
        for (size_t index = 0; index < 2; ++index) {
            original[index][0].setBlocks(tier, {(*old_blocks)[index]});
        }
        const auto seeded = cache->tree()->insertNode({100, 200}, original, true, false);
        ASSERT_EQ(seeded.path.size(), 2u);
        cache->evictor_.onInserted(seeded);
        full->unreferenceBlocks(tier, *old_blocks, BlockTreeRefType::EVICT);
        EXPECT_EQ(cache->evictor_.candidateCount(0, tier), 1u);
        auto before = cache->match({100, 200});
        EXPECT_EQ(before.matched_device_blocks, 0u);
        releaseRequestRefsForTest(*cache, before.matched_device_resources);
        seeded.path[0]->group_set_resources[0].candidate_meta.tier_enter_time_us = 1;

        std::vector<std::vector<GroupSetResource>> incoming(3, std::vector<GroupSetResource>(2));
        for (size_t index = 0; index < 3; ++index) {
            incoming[index][0].device_blocks = {static_cast<BlockIdxType>(42 + index)};
            incoming[index][1].device_blocks = {static_cast<BlockIdxType>(52 + index)};
        }
        cache->insert({100, 200, 300}, incoming, Tier::DEVICE);

        const auto path = cache->tree()->findNode({100, 200, 300});
        ASSERT_EQ(path.size(), 3u);
        EXPECT_EQ(path[0], seeded.path[0]);
        EXPECT_EQ(path[1], seeded.path[1]);
        for (size_t index = 0; index < path.size(); ++index) {
            EXPECT_EQ(path[index]->group_set_resources[1].device_blocks,
                      (BlockIndicesType{static_cast<BlockIdxType>(52 + index)}));
        }
        for (const auto block : *old_blocks) {
            EXPECT_FALSE(pool->isAllocated(block));
        }
        EXPECT_EQ(cache->evictor_.candidateCount(0, Tier::HOST), 0u);
        EXPECT_EQ(cache->evictor_.candidateCount(0, Tier::DISK), 0u);
        EXPECT_EQ(cache->evictor_.candidateCount(0, Tier::DEVICE), 1u);
        EXPECT_EQ(cache->evictor_.candidateCount(1, Tier::DEVICE), 3u);
        EXPECT_GT(path[0]->group_set_resources[0].candidate_meta.tier_enter_time_us, 1);
        EXPECT_EQ(metricSeriesCount(reporter->getMetricsGroup<RtpLLMCacheInsertMetrics>()->insert_hard_stop_qps_metric),
                  0u);
        EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, tier), 0);

        auto after = cache->match({100, 200, 300});
        EXPECT_EQ(after.matched_device_blocks, 3u);
        EXPECT_EQ(cache->matchedBlocksForGroup("group0", after.matched_device_resources),
                  (BlockIndicesType{42, 43, 44}));
        EXPECT_EQ(cache->matchedBlocksForGroup("group1", after.matched_device_resources), (BlockIndicesType{53, 54}));
        releaseRequestRefsForTest(*cache, after.matched_device_resources);
    }
}

TEST_F(BlockTreeCacheTest, InsertClearsOnlyReplacedFullSourceTierCandidates) {
    auto full = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{makeStructuralDevicePool(0)},
        block_tree_cache_test::makeHostPool(1, 4),
        block_tree_cache_test::makeDiskPool(1, 4, std::make_unique<block_tree_cache_test::MemoryDiskBlockIO>()));
    auto                 swa = std::make_shared<SWAGroupSet>(128,
                                             64,
                                             std::vector<DeviceBlockPoolPtr>{makeStructuralDevicePool(1)},
                                             block_tree_cache_test::makeHostPool(1, 4),
                                             nullptr);
    BlockTreeCacheConfig config;
    config.enable_host_cache = true;
    config.enable_disk_cache = true;
    auto       cache         = makeBlockTreeCacheForTest({full, swa}, config);
    const auto full_host     = full->allocateBlocks(2, Tier::HOST, BlockTreeRefType::EVICT);
    const auto full_disk     = full->allocateBlocks(1, Tier::DISK, BlockTreeRefType::EVICT);
    const auto swa_host      = swa->allocateBlocks(1, Tier::HOST, BlockTreeRefType::EVICT);
    ASSERT_TRUE(full_host.has_value());
    ASSERT_TRUE(full_disk.has_value());
    ASSERT_TRUE(swa_host.has_value());
    std::vector<std::vector<GroupSetResource>> original(2, std::vector<GroupSetResource>(2));
    original[0][0].host_block = (*full_host)[0];
    original[0][1].host_block = (*swa_host)[0];
    original[1][0].disk_block = (*full_disk)[0];
    const auto seeded         = cache->tree()->insertNode({100, 200}, original, true, false);
    cache->evictor_.onInserted(seeded);
    GroupSetResource sibling_resource;
    sibling_resource.host_block = (*full_host)[1];
    const auto sibling          = cache->tree()->insertNode({300}, {{sibling_resource, {}}}, true, false);
    cache->evictor_.onInserted(sibling);
    full->unreferenceBlocks(Tier::HOST, *full_host, BlockTreeRefType::EVICT);
    full->unreferenceBlocks(Tier::DISK, *full_disk, BlockTreeRefType::EVICT);
    swa->unreferenceBlocks(Tier::HOST, *swa_host, BlockTreeRefType::EVICT);
    ASSERT_EQ(seeded.path.size(), 2u);
    ASSERT_EQ(sibling.path.size(), 1u);
    EXPECT_FALSE(seeded.path[0]->children.empty());
    EXPECT_EQ(cache->evictor_.candidateCount(0, Tier::HOST), 2u);
    GroupSetResource incoming_full;
    GroupSetResource incoming_swa;
    incoming_full.device_blocks = {42};
    incoming_swa.device_blocks  = {52};

    cache->insert({100}, {{incoming_full, incoming_swa}}, Tier::DEVICE);

    EXPECT_EQ(cache->tree()->findNode({100, 200}), seeded.path);
    EXPECT_EQ(cache->evictor_.candidateNodes(0, Tier::HOST), sibling.path);
    EXPECT_EQ(cache->evictor_.candidateNodes(0, Tier::DISK), (std::vector<TreeNode*>{seeded.path[1]}));
    EXPECT_EQ(cache->evictor_.candidateNodes(1, Tier::HOST), (std::vector<TreeNode*>{seeded.path[0]}));
    EXPECT_EQ(cache->evictor_.candidateNodes(0, Tier::DEVICE), (std::vector<TreeNode*>{seeded.path[0]}));
    EXPECT_FALSE(full->hostPool()->isAllocated((*full_host)[0]));
    EXPECT_TRUE(full->hostPool()->isAllocated((*full_host)[1]));
    EXPECT_TRUE(full->diskPool()->isAllocated((*full_disk)[0]));
    EXPECT_TRUE(swa->hostPool()->isAllocated((*swa_host)[0]));
    EXPECT_EQ(swa->devicePools()[0]->treeRefCount(52), 0u);
}

TEST_F(BlockTreeCacheMetricsTest, BusinessQueueStagesReportCountsLatencyAndIndependentTimeline) {
    for (const bool kmon : {false, true}) {
        for (const bool trace : {false, true}) {
            for (const bool load : {false, true}) {
                auto raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
                BlockTreeCacheMetricsReporter reporter(raw, kmon, std::chrono::hours(1));
                auto                          session = trace ? AsyncProfileSession::start() : nullptr;
                const auto                    descriptor =
                    load ? TransferDescriptor::hostToDevice(0, 1, {2}) : TransferDescriptor::hostToDisk(0, 1, 2);
                TransferTask task({descriptor, descriptor}, std::chrono::seconds(1), 123);
                auto         context = CacheStageContext::forTask(reporter, task, load ? "load" : "evict");
                for (const bool success : {false, true}) {
                    auto wait = TransferStageTimer::create(
                        context, "business_queue_wait", "business_task", AsyncProfileKind::Wait);
                    EXPECT_EQ(static_cast<bool>(wait), kmon || trace);
                    std::thread worker([wait, success] {
                        wait.finish(success);
                        wait.finish(!success);
                    });
                    worker.join();
                }
                reporter.flushStageMetrics();
                auto* metrics = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
                EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_qps_metric), kmon ? 2u : 0u);
                for (const bool success : {false, true}) {
                    if (!kmon)
                        continue;
                    kmonitor::MetricsTags tags("operation", load ? "load" : "evict");
                    tags.AddTag("source_tier", "HOST");
                    tags.AddTag("target_tier", load ? "DEVICE" : "DISK");
                    tags.AddTag("stage", "business_queue_wait");
                    tags.AddTag("scope", "business_task");
                    tags.AddTag("success", success ? "true" : "false");
                    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 1);
                    EXPECT_GE(snapshotQps(metrics->transfer_stage_latency_sum_us_metric, tags), 0);
                }
                EXPECT_EQ(metricSeriesCount(metrics->transfer_qps_metric), 0u);
                if (session) {
                    const auto events = session->finish();
                    ASSERT_EQ(events.size(), 2u);
                    for (const auto& event : events) {
                        EXPECT_EQ(event.record.stage, "business_queue_wait");
                        EXPECT_EQ(event.record.scope, "business_task");
                        EXPECT_EQ(event.record.kind, AsyncProfileKind::Wait);
                        EXPECT_EQ(event.record.request_id, 123);
                        EXPECT_EQ(event.record.transfer_id, context.transfer_id);
                        EXPECT_EQ(event.record.begin, 0u);
                        EXPECT_EQ(event.record.end, 2u);
                    }
                }
            }
        }
    }
}

TEST_F(BlockTreeCacheMetricsTest, DiscardedQueueTimerPublishesNeitherMetricsNorTimeline) {
    auto                          raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(raw, true, std::chrono::hours(1));
    auto                          session = AsyncProfileSession::start();
    TransferTask                  task({TransferDescriptor::hostToDevice(0, 1, {2})}, std::chrono::seconds(1), 123);
    auto                          context = CacheStageContext::forTask(reporter, task, "load");
    {
        auto wait = TransferStageTimer::create(context, "business_queue_wait", "business_task", AsyncProfileKind::Wait);
        ASSERT_TRUE(wait);
        auto callback_wait = wait;
        wait.discard();
        std::thread worker([callback_wait] { callback_wait.finish(true); });
        worker.join();
        wait.discard();
    }
    reporter.flushStageMetrics();
    auto* metrics = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_qps_metric), 0u);
    EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_dropped_qps_metric), 0u);
    EXPECT_TRUE(session->finish().empty());
}

TEST_F(BlockTreeCacheMetricsTest, DiskLoadStagesAreTaggedAndReportedOnceWithoutChangingTransferTotals) {
    auto metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    auto reporter         = std::make_shared<BlockTreeCacheMetricsReporter>(metrics_reporter);
    {
        TransferStageTimer timer(reporter, "disk_read", 12345, 0, 8, 3);
        timer.finish(true);
        timer.finish(false);
    }
    reporter->flushStageMetrics();
    auto* metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    ASSERT_NE(metrics, nullptr);
    kmonitor::MetricsTags tags("operation", "load");
    tags.AddTag("source_tier", "DISK");
    tags.AddTag("target_tier", "DEVICE");
    tags.AddTag("stage", "disk_read");
    tags.AddTag("scope", "worker_batch");
    tags.AddTag("success", "true");
    tags.AddTag("transfer_rank", "3");
    EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_latency_us_metric), 1u);
    EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_qps_metric), 1u);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 1);
    EXPECT_GE(snapshotQps(metrics->transfer_stage_latency_us_metric, tags), 0);
    EXPECT_EQ(metricSeriesCount(metrics->transfer_qps_metric), 0u);
    EXPECT_EQ(metricSeriesCount(metrics->transfer_in_flight_metric), 0u);
    reporter->reportDiskLoadStage("disk_read", -1, true);
    EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_latency_us_metric), 1u);
    {
        TransferStageTimer cancelled(reporter, "staging_wait", 12345, 0, 8, 3);
        // Destruction of a cancelled/unwinding callback reports failure once.
    }
    reporter->flushStageMetrics();
    tags.DelTag("stage");
    tags.AddTag("stage", "staging_wait");
    tags.DelTag("success");
    tags.AddTag("success", "false");
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 1);
    EXPECT_GE(snapshotQps(metrics->transfer_stage_latency_us_metric, tags), 0);
    EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_qps_metric), 2u);
}

static kmonitor::MetricsTags lockStageTags(const char* operation,
                                           const char* stage,
                                           bool        success = true,
                                           const char* source  = "NONE",
                                           const char* target  = "NONE") {
    kmonitor::MetricsTags tags("operation", operation);
    tags.AddTag("source_tier", source);
    tags.AddTag("target_tier", target);
    tags.AddTag("scope", "cache_lock");
    tags.AddTag("stage", stage);
    tags.AddTag("success", success ? "true" : "false");
    return tags;
}

TEST_F(BlockTreeCacheMetricsTest, CacheLockStagesShareBoundaryAndPreserveTraceIdentity) {
    auto                          raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(raw, true, std::chrono::hours(1));
    auto                          session = AsyncProfileSession::start();
    TransferTask                  task({TransferDescriptor::hostToDisk(0, 1, 2)}, std::chrono::seconds(1), 123);
    auto                          stage_context = CacheStageContext::forTransfer(reporter, task, "evict");
    std::mutex                    mutex;
    {
        CacheLockGuard lock(mutex, "watermark", stage_context);
        EXPECT_TRUE(lock.owns_lock());
    }
    ASSERT_TRUE(mutex.try_lock());
    mutex.unlock();
    const auto events = session->finish();
    ASSERT_EQ(events.size(), 2u);
    const AsyncProfileEvent* wait = nullptr;
    const AsyncProfileEvent* hold = nullptr;
    for (const auto& event : events) {
        EXPECT_EQ(event.record.request_id, 123);
        EXPECT_EQ(event.record.transfer_id, task.traceId());
        EXPECT_EQ(event.record.path, "host_to_disk");
        EXPECT_EQ(event.record.scope, "cache_lock");
        EXPECT_EQ(event.record.operation, "watermark");
        EXPECT_EQ(event.record.start_tid, event.end_tid);
        if (event.record.stage == "lock_wait")
            wait = &event;
        if (event.record.stage == "lock_hold")
            hold = &event;
    }
    ASSERT_NE(wait, nullptr);
    ASSERT_NE(hold, nullptr);
    EXPECT_EQ(wait->record.kind, AsyncProfileKind::Wait);
    EXPECT_EQ(hold->record.kind, AsyncProfileKind::Execution);
    EXPECT_EQ(wait->end_us, hold->start_us);
    reporter.flushStageMetrics();
    auto* metrics = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    for (const auto* event : {wait, hold}) {
        const auto tags = lockStageTags("watermark", event->record.stage.c_str(), true, "HOST", "DISK");
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 1);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_latency_sum_us_metric, tags),
                         event->end_us - event->start_us);
    }
}

TEST_F(BlockTreeCacheMetricsTest, WatermarkLocksReportUpperTierEvictionRoutes) {
    auto                          raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(raw, true, std::chrono::hours(1));
    std::mutex                    mutex;
    const std::pair<Tier, Tier>   routes[] = {{Tier::DEVICE, Tier::HOST}, {Tier::HOST, Tier::DISK}};
    for (const auto& [source, target] : routes) {
        CacheLockGuard lock(mutex, "watermark", CacheStageContext::forLock(&reporter, "watermark", source, target));
    }
    reporter.flushStageMetrics();
    auto* metrics = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_qps_metric), 4u);
    for (const auto& [source, target] : routes) {
        for (const char* stage : {"lock_wait", "lock_hold"}) {
            const auto tags = lockStageTags("watermark", stage, true, tierName(source), tierName(target));
            EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 1);
        }
    }
}

TEST_F(BlockTreeCacheMetricsTest, DeferredCacheLockStartsTraceAtLockAttempt) {
    BlockTreeCacheMetricsReporter        reporter(nullptr);
    auto                                 before = AsyncProfileSession::start();
    std::shared_ptr<AsyncProfileSession> during;
    std::mutex                           mutex;
    {
        CacheLockGuard lock(mutex, reporter, "match", std::defer_lock);
        EXPECT_FALSE(lock.owns_lock());
        EXPECT_TRUE(before->finish().empty());
        during = AsyncProfileSession::start();
        lock.lock();
        EXPECT_TRUE(lock.owns_lock());
    }
    const auto events = during->finish();
    ASSERT_EQ(events.size(), 2u);
    for (const auto& event : events) {
        EXPECT_EQ(event.record.operation, "match");
        EXPECT_FALSE(event.start_clipped);
        EXPECT_FALSE(event.end_clipped);
    }
}

TEST_F(BlockTreeCacheTest, ForceDropLockMetricsKeepKnownTiers) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    auto raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    resetCache(raw);
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    cache_->insert({100}, resources, Tier::DEVICE);
    EXPECT_EQ(cache_->evictForGroup("group0", 1), 1);
    cache_->metrics_reporter_->flushStageMetrics();
    auto* metrics = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    for (const char* stage : {"lock_wait", "lock_hold"}) {
        EXPECT_DOUBLE_EQ(
            snapshotQps(metrics->transfer_stage_qps_metric, lockStageTags("force_drop", stage, true, "DEVICE", "NONE")),
            1);
    }
}

TEST_F(BlockTreeCacheMetricsTest, TimedCacheLockTimeoutAndStopReportFailedWaitWithoutHold) {
    auto                          raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(raw, true, std::chrono::hours(1));
    auto                          session = AsyncProfileSession::start();
    std::mutex                    mutex, wait_mutex;
    std::condition_variable       condition;
    std::unique_lock<std::mutex>  held(mutex);
    for (const bool stopped : {false, true}) {
        std::thread contender([&] {
            CacheLockGuard lock(mutex,
                                &reporter,
                                "invariant_scan",
                                std::chrono::steady_clock::now() + std::chrono::milliseconds(20),
                                std::chrono::milliseconds(1),
                                wait_mutex,
                                condition,
                                [stopped] { return stopped; });
            EXPECT_FALSE(lock.owns_lock());
        });
        contender.join();
    }
    const auto events = session->finish();
    ASSERT_EQ(events.size(), 2u);
    for (const auto& event : events)
        EXPECT_EQ(event.record.stage, "lock_wait");
    reporter.flushStageMetrics();
    auto* metrics = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_qps_metric), 1u);
    EXPECT_DOUBLE_EQ(
        snapshotQps(metrics->transfer_stage_qps_metric, lockStageTags("invariant_scan", "lock_wait", false)), 2);
}

TEST_F(BlockTreeCacheMetricsTest, CacheLockSupportsIndependentMetricsAndTimelineSwitches) {
    for (const bool kmon : {false, true}) {
        for (const bool trace : {false, true}) {
            auto raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
            BlockTreeCacheMetricsReporter reporter(raw, kmon, std::chrono::hours(1));
            auto                          session = trace ? AsyncProfileSession::start() : nullptr;
            std::mutex                    mutex;
            { CacheLockGuard lock(mutex, reporter, "insert"); }
            reporter.flushStageMetrics();
            auto* metrics = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
            EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_qps_metric), kmon ? 2u : 0u);
            if (session) {
                EXPECT_EQ(session->finish().size(), 2u);
            }
        }
    }
}

TEST_F(BlockTreeCacheMetricsTest, MovedStageScopeTransfersExitStatusAndFinishesOnce) {
    auto                          raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(raw, true, std::chrono::hours(1));
    TransferTask                  task({TransferDescriptor::hostToDisk(0, 1, 2)}, std::chrono::seconds(1), 123);
    const auto                    stage_context = CacheStageContext::forTransfer(reporter, task, "evict");
    {
        auto original = TransferStageTimer::scope(stage_context, "completion_cleanup", "business_completion");
        auto moved    = std::move(original);
        moved.setSuccess(false);
    }
    reporter.flushStageMetrics();
    auto*                 metrics = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    kmonitor::MetricsTags tags("operation", "evict");
    tags.AddTag("source_tier", "HOST");
    tags.AddTag("target_tier", "DISK");
    tags.AddTag("scope", "business_completion");
    tags.AddTag("stage", "completion_cleanup");
    tags.AddTag("success", "false");
    EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_qps_metric), 1u);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 1);
}

TEST_F(BlockTreeCacheMetricsTest, UnifiedStageLabelsDistinguishHostDiskAndStorageOperations) {
    auto metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    auto reporter         = std::make_shared<BlockTreeCacheMetricsReporter>(metrics_reporter);
    auto session          = AsyncProfileSession::start();
    for (const auto& identity : {CacheStageContext::local(Tier::HOST, Tier::DEVICE),
                                 CacheStageContext::local(Tier::DEVICE, Tier::HOST),
                                 CacheStageContext::local(Tier::HOST, Tier::DISK),
                                 CacheStageContext::local(Tier::DISK, Tier::HOST),
                                 CacheStageContext::local(Tier::DEVICE, Tier::DISK),
                                 CacheStageContext::storage("match"),
                                 CacheStageContext::storage("read"),
                                 CacheStageContext::storage("write")}) {
        TransferStageTimer timer(reporter, "probe", 12345, 2, 4, 3, "test", 99, identity);
        timer.finish(false);
        timer.finish(true);
        reporter->flushStageMetrics();
        kmonitor::MetricsTags tags("operation", identity.operation);
        tags.AddTag("source_tier", identity.source);
        tags.AddTag("target_tier", identity.target);
        tags.AddTag("scope", "test");
        tags.AddTag("stage", "probe");
        tags.AddTag("success", "false");
        tags.AddTag("transfer_rank", "3");
        auto* metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheTransferMetrics>();
        ASSERT_NE(metrics, nullptr);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 1);
        EXPECT_GE(snapshotQps(metrics->transfer_stage_latency_us_metric, tags), 0);
        EXPECT_EQ(metricSeriesCount(metrics->transfer_qps_metric), 0u);
    }
    const auto events = session->finish();
    EXPECT_EQ(events.size(), 8u);
    for (const auto& event : events) {
        EXPECT_EQ(event.name.find("disk_to_device"), std::string::npos);
        EXPECT_NE(event.name.find("request_id=12345"), std::string::npos);
    }
}

TEST_F(BlockTreeCacheMetricsTest, CompletionTagsPreserveWorkflowDirectionWithoutRequestCardinality) {
    auto                          raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(raw, true, std::chrono::hours(1));
    for (int request = 0; request < 2; ++request) {
        TransferTask         task({TransferDescriptor::hostToDevice(0, 1, {2})}, std::chrono::seconds(1), request);
        auto                 stage_context = CacheStageContext::forTask(reporter, task, "load");
        auto scope = TransferStageTimer::scope(stage_context, "completion_execute", "business_completion");
    }
    reporter.flushStageMetrics();
    auto* metrics = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    ASSERT_NE(metrics, nullptr);
    kmonitor::MetricsTags tags("operation", "load");
    tags.AddTag("source_tier", "HOST");
    tags.AddTag("target_tier", "DEVICE");
    tags.AddTag("scope", "business_completion");
    tags.AddTag("stage", "completion_execute");
    tags.AddTag("success", "true");
    EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_qps_metric), 1u);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 2);
    EXPECT_EQ(metricSeriesCount(metrics->transfer_qps_metric), 0u);
}

TEST_F(BlockTreeCacheMetricsTest, StageScopeReportsUnwindingAsFailureAndMixedSourcesExplicitly) {
    auto                          raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(raw, true, std::chrono::hours(1));
    const std::vector<TransferDescriptor> descriptors{TransferDescriptor::hostToDevice(0, 1, {2}),
                                                      TransferDescriptor::diskToDevice(0, 3, {4})};
    TransferTask                          task(descriptors, std::chrono::seconds(1), 123);
    auto                                  stage_context = CacheStageContext::forTask(reporter, task, "load");
    EXPECT_STREQ(stage_context.source, "MIXED");
    EXPECT_STREQ(stage_context.target, "DEVICE");
    EXPECT_STREQ(stage_context.path, "mixed_to_device");
    try {
        auto scope = TransferStageTimer::scope(stage_context, "completion_execute", "business_completion");
        throw std::runtime_error("settlement failure");
    } catch (const std::runtime_error&) {}
    reporter.flushStageMetrics();
    auto* metrics = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    ASSERT_NE(metrics, nullptr);
    kmonitor::MetricsTags tags("operation", "load");
    tags.AddTag("source_tier", "MIXED");
    tags.AddTag("target_tier", "DEVICE");
    tags.AddTag("scope", "business_completion");
    tags.AddTag("stage", "completion_execute");
    tags.AddTag("success", "false");
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 1);
}

TEST_F(BlockTreeCacheMetricsTest, BorrowedStageTimersSupportTimelineWithoutKmonitor) {
    BlockTreeCacheMetricsReporter reporter(nullptr);
    TransferTask                  task({TransferDescriptor::hostToDisk(0, 1, 2)}, std::chrono::seconds(1), 123);
    auto                          stage_context = CacheStageContext::forTask(reporter, task, "evict");
    EXPECT_FALSE(TransferStageTimer::create(stage_context, "completion_total", "business_completion"));
    auto session = AsyncProfileSession::start();
    stage_context = CacheStageContext::forTask(reporter, task, "evict");
    auto total    = TransferStageTimer::create(stage_context, "completion_total", "business_completion");
    ASSERT_TRUE(total);
    std::thread worker([stage_context, total] {
        { auto scope = TransferStageTimer::scope(stage_context, "completion_execute", "business_completion"); }
        total.finish(true);
        total.finish(false);
    });
    worker.join();
    auto events = session->finish();
    ASSERT_EQ(events.size(), 2u);
    for (const auto& event : events) {
        EXPECT_NE(event.name.find("host_to_disk"), std::string::npos);
        EXPECT_NE(event.name.find("scope=business_completion,operation=evict"), std::string::npos);
        EXPECT_NE(event.name.find("request_id=123"), std::string::npos);
    }
}

TEST_F(BlockTreeCacheMetricsTest, DisabledStageContextDoesNotStartPartialCapture) {
    BlockTreeCacheMetricsReporter reporter(nullptr);
    TransferTask task({TransferDescriptor::hostToDevice(0, 1, {2}), TransferDescriptor::diskToDevice(0, 3, {4})},
                      std::chrono::seconds(1),
                      123);
    auto         disabled = CacheStageContext::forTask(reporter, task, "load");
    EXPECT_FALSE(disabled.enabled);
    auto session = AsyncProfileSession::start();
    EXPECT_FALSE(CompletionStageTimers::create(disabled));
    { auto ignored = TransferStageTimer::scope(disabled, "completion_execute", "business_completion"); }
    EXPECT_TRUE(session->finish().empty());
}

TEST_F(BlockTreeCacheMetricsTest, PairedCompletionTimersFinishOnceAcrossThreads) {
    auto                          raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(raw, true, std::chrono::hours(1));
    TransferTask                  task({TransferDescriptor::hostToDisk(0, 1, 2)}, std::chrono::seconds(1), 123);
    auto                          session     = AsyncProfileSession::start();
    auto                          stage_context = CacheStageContext::forTransfer(reporter, task, "evict");
    auto                          timers        = CompletionStageTimers::create(stage_context);
    const auto                    owner_tid   = asyncProfileThreadId();
    ASSERT_TRUE(timers);
    std::thread worker([timers, stage_context] {
        timers.finishQueue(true);
        timers.finishQueue(false);
        { auto execute = TransferStageTimer::scope(stage_context, "completion_execute", "business_completion"); }
        timers.finish(true);
        timers.finish(false);
    });
    worker.join();
    const auto events = session->finish();
    ASSERT_EQ(events.size(), 3u);
    for (const auto& event : events) {
        EXPECT_NE(event.name.find("host_to_disk"), std::string::npos);
        EXPECT_EQ(event.name.find("incomplete=1"), std::string::npos);
        const std::string stage(event.record.stage);
        if (stage == "completion_execute") {
            EXPECT_EQ(event.record.kind, AsyncProfileKind::Execution);
            EXPECT_NE(event.record.start_tid, owner_tid);
            EXPECT_EQ(event.record.start_tid, event.end_tid);
        } else {
            EXPECT_EQ(event.record.kind,
                      stage == "completion_total" ? AsyncProfileKind::Lifecycle : AsyncProfileKind::Wait);
            EXPECT_EQ(event.record.start_tid, owner_tid);
            EXPECT_NE(event.end_tid, owner_tid);
        }
    }
    reporter.flushStageMetrics();
    auto*                 metrics = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    kmonitor::MetricsTags tags("operation", "evict");
    tags.AddTag("source_tier", "HOST");
    tags.AddTag("target_tier", "DISK");
    tags.AddTag("scope", "business_completion");
    tags.AddTag("success", "true");
    for (const char* stage : {"completion_total", "completion_queue_wait", "completion_execute"}) {
        tags.AddTag("stage", stage);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 1);
        tags.DelTag("stage");
    }
}

static kmonitor::MetricsTags stageTags(int rank = -1) {
    kmonitor::MetricsTags tags("operation", "load");
    tags.AddTag("source_tier", "DISK");
    tags.AddTag("target_tier", "DEVICE");
    tags.AddTag("stage", "disk_read");
    tags.AddTag("scope", "worker_batch");
    tags.AddTag("success", "true");
    if (rank >= 0)
        tags.AddTag("transfer_rank", std::to_string(rank));
    return tags;
}

TEST_F(BlockTreeCacheMetricsTest, BufferedStagesPreserveWeightedSumAndCountAcrossUnequalFlushes) {
    auto                          raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(raw, true, std::chrono::hours(1));
    auto*                         metrics = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    reporter.reportDiskLoadStage("disk_read", 100, true);
    EXPECT_EQ(metricSeriesCount(metrics->transfer_stage_qps_metric), 0u);
    reporter.flushStageMetrics();
    for (size_t i = 0; i < 9; ++i)
        reporter.reportDiskLoadStage("disk_read", 10, true);
    reporter.flushStageMetrics();
    const auto tags = stageTags();
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_qps_metric, tags), 10);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_latency_sum_us_metric, tags), 190);
    EXPECT_EQ(metricSeriesCount(metrics->transfer_qps_metric), 0u);
}

TEST_F(BlockTreeCacheMetricsTest, ConcurrentStageSamplesAreReportedOrAccountedAsDropped) {
    auto                          raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(raw, true, std::chrono::hours(1));
    constexpr size_t              threads = 8, samples = 10000;
    std::vector<std::thread>      workers;
    for (size_t i = 0; i < threads; ++i)
        workers.emplace_back([&] {
            for (size_t j = 0; j < samples; ++j)
                reporter.reportDiskLoadStage("disk_read", 7, true, 0);
        });
    for (auto& worker : workers)
        worker.join();
    reporter.flushStageMetrics();
    auto*      metrics  = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    const auto tags     = stageTags(0);
    const auto accepted = snapshotQps(metrics->transfer_stage_qps_metric, tags);
    EXPECT_GT(accepted, 0);
    double dropped = 0;
    if (metricSeriesCount(metrics->transfer_stage_dropped_qps_metric))
        dropped = snapshotQps(metrics->transfer_stage_dropped_qps_metric, kmonitor::MetricsTags{});
    EXPECT_DOUBLE_EQ(accepted + dropped, threads * samples);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->transfer_stage_latency_sum_us_metric, tags), accepted * 7);
}

TEST_F(BlockTreeCacheMetricsTest, StageSeriesCapacityIsBoundedAndOverflowIsVisible) {
    auto                          raw = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(raw, true, std::chrono::hours(1));
    for (int rank = 0; rank < 600; ++rank)
        reporter.reportDiskLoadStage("disk_read", 1, true, rank);
    reporter.flushStageMetrics();
    auto*      metrics  = raw->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    const auto accepted = metricSeriesCount(metrics->transfer_stage_qps_metric);
    EXPECT_GT(accepted, 0u);
    EXPECT_LE(accepted, 512u);
    const auto dropped = snapshotQps(metrics->transfer_stage_dropped_qps_metric, kmonitor::MetricsTags{});
    EXPECT_DOUBLE_EQ(accepted + dropped, 600);
}

TEST_F(BlockTreeCacheMetricsTest, QueueBacklogReportsLoadBackgroundAndCompletion) {
    kmonitor::MetricsTags                       tags;
    std::shared_ptr<kmonitor::MetricsReporter>  metrics_reporter =
        std::make_shared<kmonitor::MetricsReporter>("", "", tags);
    BlockTreeCacheMetricsReporter reporter(metrics_reporter);

    BlockTreeTaskPool pool(1, 8, "QueueBacklogTest");
    ASSERT_TRUE(pool.start());
    auto barrier = std::make_shared<CallbackBarrier>();
    ASSERT_TRUE(pool.submit(BlockTreeTaskClass::BACKGROUND, [barrier] { barrier->enterAndWait(); }));
    barrier->waitUntilEntered();
    [[maybe_unused]] auto release_guard = std::shared_ptr<void>(nullptr, [barrier](void*) { barrier->release(); });

    for (size_t i = 0; i < 2; ++i) {
        ASSERT_TRUE(pool.submit(BlockTreeTaskClass::LOAD, [] {}));
    }
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_TRUE(pool.submit(BlockTreeTaskClass::BACKGROUND, [] {}));
    }
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_TRUE(pool.submitCompletion([] {}));
    }
    reporter.reportQueueBacklog(pool.queueSizes(), "business");

    RtpLLMCacheTransferMetrics* transfer_metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    ASSERT_NE(transfer_metrics, nullptr);
    kmonitor::MetricsTags pool_tags("pool_type", "business");
    auto                  backlog = [&](const char* queue_type) {
        kmonitor::MetricsTags queue_tags = pool_tags;
        queue_tags.AddTag("queue_type", queue_type);
        return snapshotQps(transfer_metrics->task_queue_backlog_metric, queue_tags);
    };
    EXPECT_EQ(metricSeriesCount(transfer_metrics->task_queue_backlog_metric), 3u);
    EXPECT_DOUBLE_EQ(backlog("load"), 2);
    EXPECT_DOUBLE_EQ(backlog("background"), 3);
    EXPECT_DOUBLE_EQ(backlog("completion"), 4);
}

TEST_F(BlockTreeCacheMetricsTest, ConnectFailureQpsUsesOnlyDirectionAndPreservesCommonTags) {
    auto  reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags("hippo_app", "test"));
    auto  report   = makeConnectFailureReporter(reporter);
    auto* metric   = reporter->getMetricsGroup<RtpLLMGrpcConnectFailureMetrics>()->connect_failed_qps_metric;
    report("H2D");
    report("H2D");
    report("D2H");
    EXPECT_EQ(metricSeriesCount(metric), 2u);
    kmonitor::MetricsTags tags("hippo_app", "test");
    tags.AddTag("direction", "H2D");
    EXPECT_DOUBLE_EQ(snapshotQps(metric, tags, "rtp_llm_rank_broadcast_grpc_connect_failed_qps"), 2);
    kmonitor::MetricsTags d2h_tags("hippo_app", "test");
    d2h_tags.AddTag("direction", "D2H");
    EXPECT_DOUBLE_EQ(snapshotQps(metric, d2h_tags, "rtp_llm_rank_broadcast_grpc_connect_failed_qps"), 1);
    EXPECT_EQ(reporter->getTags().FindTag("hippo_app"), "test");
    EXPECT_TRUE(reporter->getTags().FindTag("direction").empty());
    EXPECT_FALSE(makeConnectFailureReporter(nullptr));
}

TEST_F(BlockTreeCacheMetricsTest, LoadJoinMetricsKeepRequestAndDependencyGranularity) {
    for (const bool already_completed : {false, true}) {
        for (const bool abort_joiner : {false, true}) {
            SCOPED_TRACE(already_completed);
            SCOPED_TRACE(abort_joiner);
            kmonitor::MetricsTags         tags;
            auto                          metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", tags);
            BlockTreeCacheMetricsReporter reporter(metrics_reporter);
            auto coordinator = std::make_shared<LoadContextCoordinator>([](const auto&) { return true; },
                                                                        [](auto&) {},
                                                                        std::function<bool(std::function<void()>)>{},
                                                                        &reporter);
            auto host        = TransferDescriptor::hostToDevice(0, 1, {2});
            auto disk        = TransferDescriptor::diskToDevice(0, 3, {4});
            auto host_load   = makeLoadOperationForTest(host.source_tier, 1);
            auto disk_load   = makeLoadOperationForTest(disk.source_tier, 2);
            if (already_completed) {
                host_load->complete(true);
                disk_load->complete(false);
            }
            auto context = coordinator->create({host, disk}, {true, true}, {host_load, disk_load}, 3, 1, 2);
            ASSERT_NE(context, nullptr);
            auto* reuse_metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheReuseMetrics>();
            ASSERT_NE(reuse_metrics, nullptr);
            EXPECT_DOUBLE_EQ(snapshotQps(reuse_metrics->load_joined_request_qps_metric, tags), 1);
            EXPECT_DOUBLE_EQ(snapshotQps(reuse_metrics->load_join_dependency_count_metric, tags), 2);
            expectCountSamples(reuse_metrics->load_join_wait_latency_us_metric, tags, already_completed ? 1 : 0);
            EXPECT_EQ(context->deviceReadyBlocks(), 1u);
            if (abort_joiner) {
                ASSERT_TRUE(context->abortPending());
            } else {
                ASSERT_TRUE(context->commit());
            }
            host_load->complete(true);
            if (!already_completed) {
                expectCountSamples(reuse_metrics->load_join_wait_latency_us_metric, tags, 0);
            }
            disk_load->complete(false);
            disk_load->complete(false);
            expectCountSamples(
                reuse_metrics->load_join_wait_latency_us_metric, tags, already_completed || !abort_joiner ? 1 : 0);
            EXPECT_TRUE(context->done());
            EXPECT_FALSE(context->success());
            EXPECT_EQ(context->deviceReadyBlocks(), abort_joiner ? 1u : 2u);
            coordinator->shutdown();
        }
    }
}

TEST_F(BlockTreeCacheMetricsTest, FailureMetricsPublishExpectedValues) {
    kmonitor::MetricsTags                       tags;
    std::shared_ptr<kmonitor::MetricsReporter>  metrics_reporter =
        std::make_shared<kmonitor::MetricsReporter>("", "", tags);

    RtpLLMCacheOperationMetricsCollector malloc_collector;
    malloc_collector.operation_type = RtpLLMCacheOperationMetricsCollector::OpType::MALLOC;
    malloc_collector.latency_us     = 123;
    ASSERT_TRUE((metrics_reporter->report<RtpLLMCacheOperationMetrics, RtpLLMCacheOperationMetricsCollector>(
        nullptr, &malloc_collector)));
    RtpLLMCacheOperationMetrics* operation_metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheOperationMetrics>();
    ASSERT_NE(operation_metrics, nullptr);
    EXPECT_DOUBLE_EQ(snapshotQps(operation_metrics->malloc_qps_metric, tags), 1);
    EXPECT_DOUBLE_EQ(snapshotQps(operation_metrics->malloc_latency_us_metric, tags), 123);

    RtpLLMStreamMetricsCollector stream_collector;
    ASSERT_TRUE(
        (metrics_reporter->report<RtpLLMStreamMetrics, RtpLLMStreamMetricsCollector>(nullptr, &stream_collector)));
    RtpLLMStreamMetrics* stream_metrics = metrics_reporter->getMetricsGroup<RtpLLMStreamMetrics>();
    ASSERT_NE(stream_metrics, nullptr);
    EXPECT_EQ(metricSeriesCount(stream_metrics->kv_cache_malloc_failed_qps_metric), 0u);
    EXPECT_EQ(metricSeriesCount(operation_metrics->malloc_retry_qps_metric), 0u);

    stream_collector.kv_cache_malloc_failed_qps = true;
    ASSERT_TRUE(
        (metrics_reporter->report<RtpLLMStreamMetrics, RtpLLMStreamMetricsCollector>(nullptr, &stream_collector)));
    EXPECT_DOUBLE_EQ(snapshotQps(stream_metrics->kv_cache_malloc_failed_qps_metric, tags), 1);

    RtpLLMCacheOperationMetricsCollector retry_collector;
    retry_collector.operation_type = RtpLLMCacheOperationMetricsCollector::OpType::MALLOC_RETRY;
    for (int i = 0; i < 3; ++i) {
        ASSERT_TRUE((metrics_reporter->report<RtpLLMCacheOperationMetrics, RtpLLMCacheOperationMetricsCollector>(
            nullptr, &retry_collector)));
    }
    EXPECT_DOUBLE_EQ(snapshotQps(operation_metrics->malloc_retry_qps_metric, tags), 3);
    EXPECT_DOUBLE_EQ(snapshotQps(operation_metrics->malloc_qps_metric, tags), 0);
    EXPECT_EQ(metricSeriesCount(stream_metrics->qps_metric), 0u);

    RtpLLMCacheTransferMetricsCollector transfer_collector;
    transfer_collector.operation                = "load";
    transfer_collector.source_tier              = "host";
    transfer_collector.target_tier              = "device";
    transfer_collector.descriptors_per_transfer = 3;
    transfer_collector.success                  = true;
    ASSERT_TRUE((metrics_reporter->report<RtpLLMCacheTransferMetrics, RtpLLMCacheTransferMetricsCollector>(
        nullptr, &transfer_collector)));
    RtpLLMCacheTransferMetrics* transfer_metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheTransferMetrics>();
    ASSERT_NE(transfer_metrics, nullptr);
    kmonitor::MetricsTags transfer_tags("operation", "load");
    transfer_tags.AddTag("source_tier", "host");
    transfer_tags.AddTag("target_tier", "device");
    EXPECT_EQ(metricSeriesCount(transfer_metrics->transfer_failed_qps_metric), 1u);
    EXPECT_EQ(metricSeriesCount(transfer_metrics->descriptors_per_transfer_metric), 1u);
    EXPECT_EQ(metricSeriesCount(transfer_metrics->transfer_descriptor_count_compat_metric), 1u);
    EXPECT_DOUBLE_EQ(snapshotQps(transfer_metrics->descriptors_per_transfer_metric, transfer_tags), 3);
    EXPECT_DOUBLE_EQ(snapshotQps(transfer_metrics->transfer_descriptor_count_compat_metric, transfer_tags), 3);
    EXPECT_DOUBLE_EQ(snapshotQps(transfer_metrics->transfer_failed_qps_metric, transfer_tags), 0);
    transfer_collector.success = false;
    ASSERT_TRUE((metrics_reporter->report<RtpLLMCacheTransferMetrics, RtpLLMCacheTransferMetricsCollector>(
        nullptr, &transfer_collector)));
    EXPECT_DOUBLE_EQ(snapshotQps(transfer_metrics->transfer_failed_qps_metric, transfer_tags), 1);

    RtpLLMCacheReuseMetricsCollector no_load_collector;
    no_load_collector.report_match_to_ready_latency = true;
    no_load_collector.match_to_ready_latency_us     = 10;
    ASSERT_TRUE((metrics_reporter->report<RtpLLMCacheReuseMetrics, RtpLLMCacheReuseMetricsCollector>(
        nullptr, &no_load_collector)));
    RtpLLMCacheReuseMetrics* reuse_metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheReuseMetrics>();
    ASSERT_NE(reuse_metrics, nullptr);
    EXPECT_EQ(metricSeriesCount(reuse_metrics->load_qps_metric), 0u);
    EXPECT_EQ(metricSeriesCount(reuse_metrics->load_fail_qps_metric), 0u);

    RtpLLMCacheReuseMetricsCollector load_collector;
    load_collector.report_load_metrics           = true;
    load_collector.report_match_to_ready_latency = true;
    load_collector.match_to_ready_latency_us     = 20;
    load_collector.load_attempted                = true;
    load_collector.load_success                  = true;
    ASSERT_TRUE((
        metrics_reporter->report<RtpLLMCacheReuseMetrics, RtpLLMCacheReuseMetricsCollector>(nullptr, &load_collector)));
    EXPECT_EQ(metricSeriesCount(reuse_metrics->load_qps_metric), 1u);
    EXPECT_EQ(metricSeriesCount(reuse_metrics->load_fail_qps_metric), 1u);
    EXPECT_EQ(metricSeriesCount(reuse_metrics->match_to_ready_latency_us_metric), 2u);
    kmonitor::MetricsTags no_load_tags("load_attempted", "false");
    kmonitor::MetricsTags load_tags("load_attempted", "true");
    EXPECT_DOUBLE_EQ(snapshotQps(reuse_metrics->match_to_ready_latency_us_metric, no_load_tags), 10);
    EXPECT_DOUBLE_EQ(snapshotQps(reuse_metrics->match_to_ready_latency_us_metric, load_tags), 20);
    EXPECT_DOUBLE_EQ(snapshotQps(reuse_metrics->load_qps_metric, tags), 1);
    EXPECT_DOUBLE_EQ(snapshotQps(reuse_metrics->load_fail_qps_metric, tags), 0);
    load_collector.load_success = false;
    ASSERT_TRUE((
        metrics_reporter->report<RtpLLMCacheReuseMetrics, RtpLLMCacheReuseMetricsCollector>(nullptr, &load_collector)));
    EXPECT_DOUBLE_EQ(snapshotQps(reuse_metrics->load_qps_metric, tags), 1);
    EXPECT_DOUBLE_EQ(snapshotQps(reuse_metrics->load_fail_qps_metric, tags), 1);
}

TEST_F(BlockTreeCacheMetricsTest, CopyErrorMetricKeepsLegacyNameDirectionsAndDiagnosticCategories) {
    kmonitor::MetricsTags                       common_tags("dp_rank", "7");
    common_tags.AddTag("model", "crc-test-model");
    common_tags.AddTag("biz", "crc-test-biz");
    common_tags.AddTag("host_ip", "192.0.2.1");
    common_tags.AddTag("container_ip", "192.0.2.2");
    common_tags.AddTag("hippo_role", "crc-test-role");
    auto                          metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", common_tags);
    BlockTreeCacheMetricsReporter reporter(metrics_reporter);
    const ErrorInfo               failure(ErrorCode::EXECUTION_EXCEPTION, "copy failed");
    auto                          removed_device_to_disk = TransferDescriptor::deviceToHost(0, {1}, 2);
    removed_device_to_disk.target_tier                   = Tier::DISK;
    auto removed_disk_to_host                            = TransferDescriptor::hostToDisk(0, 1, 2);
    std::swap(removed_disk_to_host.source_tier, removed_disk_to_host.target_tier);
    std::swap(removed_disk_to_host.source_blocks, removed_disk_to_host.target_blocks);
    for (const auto error : {CacheCopyError::COPY_FAILED,
                             CacheCopyError::INVALID_REQUEST,
                             CacheCopyError::IO_FAILED,
                             CacheCopyError::RPC_FAILED,
                             CacheCopyError::CRC_MISMATCH}) {
        for (auto descriptor : {TransferDescriptor::deviceToHost(0, {1}, 2),
                                TransferDescriptor::hostToDevice(0, 2, {1}),
                                removed_device_to_disk,
                                TransferDescriptor::diskToDevice(0, 2, {1}),
                                TransferDescriptor::hostToDisk(0, 1, 2),
                                removed_disk_to_host}) {
            reporter.maybeReportCopyError(descriptor.source_tier, descriptor.target_tier, {failure, error});
        }
    }
    auto* metric = metrics_reporter->getMetricsGroup<RtpLLMCacheTransferMetrics>()->host_cache_copy_error_qps_metric;
    EXPECT_EQ(metric->GetMetricType(), kmonitor::QPS);
    EXPECT_EQ(metricSeriesCount(metric), 20u);
    for (const char* direction : {"TO_GPU", "FROM_GPU", "TO_DISK", "FROM_DISK"}) {
        for (const char* error : {"COPY_FAILED", "INVALID_REQUEST", "IO_FAILED", "RPC_FAILED", "CRC_MISMATCH"}) {
            auto tags = common_tags;
            tags.AddTag("copy_direction", direction);
            tags.AddTag("error_type", error);
            const double expected = std::string(direction).find("GPU") != std::string::npos ? 2 : 1;
            EXPECT_DOUBLE_EQ(snapshotQps(metric, tags, "rtp_llm_kv_cache_memory_cache_copy_error_qps"), expected);
        }
    }
    EXPECT_TRUE(metrics_reporter->getTags().FindTag("copy_direction").empty());
    EXPECT_TRUE(metrics_reporter->getTags().FindTag("error_type").empty());
}

TEST_F(BlockTreeCacheMetricsTest, CopyErrorsAreReportedOnlyForFailedLogicalCopiesWithReporter) {
    auto  metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    auto* metric = metrics_reporter->getMetricsGroup<RtpLLMCacheTransferMetrics>()->host_cache_copy_error_qps_metric;
    BlockTreeCacheMetricsReporter worker(nullptr);
    BlockTreeCacheMetricsReporter leader(metrics_reporter);
    const ErrorInfo               failure(ErrorCode::EXECUTION_EXCEPTION, "copy failed");
    worker.maybeReportCopyError(Tier::HOST, Tier::DEVICE, failure);
    worker.maybeReportCopyError(Tier::HOST, Tier::DISK, failure);
    worker.maybeReportCopyError(Tier::DISK, Tier::HOST, failure);
    leader.maybeReportCopyError(Tier::HOST, Tier::DEVICE, ErrorInfo::OkStatus());
    leader.maybeReportCopyError(Tier::HOST, Tier::DISK, ErrorInfo::OkStatus());
    leader.maybeReportCopyError(Tier::DISK, Tier::HOST, ErrorInfo::OkStatus());
    EXPECT_EQ(metricSeriesCount(metric), 0u);
    leader.maybeReportCopyError(Tier::HOST, Tier::DEVICE, failure);
    kmonitor::MetricsTags ordinary_tags("copy_direction", "TO_GPU");
    ordinary_tags.AddTag("error_type", "COPY_FAILED");
    EXPECT_DOUBLE_EQ(snapshotQps(metric, ordinary_tags), 1);
    EXPECT_EQ(metricSeriesCount(metric), 1u);
}

TEST_F(BlockTreeCacheMetricsTest, ConfirmedCrcErrorWinsOverOtherBatchRpcFailureOnce) {
    auto metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(metrics_reporter);
    const ErrorInfo               failure(ErrorCode::EXECUTION_EXCEPTION, "multi-rank transfer failed");
    TransferResult                result(failure, CacheCopyError::RPC_FAILED);
    result.merge({failure, CacheCopyError::CRC_MISMATCH});
    reporter.maybeReportCopyError(Tier::HOST, Tier::DEVICE, result);
    auto* metric = metrics_reporter->getMetricsGroup<RtpLLMCacheTransferMetrics>()->host_cache_copy_error_qps_metric;
    EXPECT_EQ(metricSeriesCount(metric), 1u);
    kmonitor::MetricsTags tags("copy_direction", "TO_GPU");
    tags.AddTag("error_type", "CRC_MISMATCH");
    EXPECT_DOUBLE_EQ(snapshotQps(metric, tags), 1);
}

TEST_F(BlockTreeCacheMetricsTest, EvictionReferenceMetricReportsEveryTier) {
    auto reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    RtpLLMCachePoolMetricsCollector collector;
    collector.eviction_ref_blocks = 7;
    for (Tier tier : {Tier::DEVICE, Tier::HOST, Tier::DISK}) {
        kmonitor::MetricsTags tags("tier", tierName(tier));
        ASSERT_TRUE((reporter->report<RtpLLMCachePoolMetrics, RtpLLMCachePoolMetricsCollector>(&tags, &collector)));
        auto* metrics = reporter->getMetricsGroup<RtpLLMCachePoolMetrics>();
        ASSERT_NE(metrics, nullptr);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_ref_blocks_metric, tags), 7);
    }
    EXPECT_EQ(metricSeriesCount(reporter->getMetricsGroup<RtpLLMCachePoolMetrics>()->eviction_ref_blocks_metric), 3u);
}

TEST_F(BlockTreeCacheTest, EvictionLifetimeStopsAtSelectionForEachSourceTier) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    auto metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(metrics_reporter);

    for (const auto& direction : {std::make_pair(Tier::DEVICE, Tier::HOST), std::make_pair(Tier::HOST, Tier::DISK)}) {
        TransferDescriptor desc;
        desc.group_set_id = 0;
        desc.source_tier  = direction.first;
        desc.target_tier  = direction.second;
        EvictionTimingMetrics timing;
        timing.tier_enter_time_us  = 100000;
        timing.last_access_time_us = 120000;
        timing.selected_time_us    = 150000;
        EvictionTransferTask task(TransferTask({desc}, std::chrono::seconds(30)), {timing});

        reporter.reportEvictionFinished(task, cache_->groupSets(), true, {}, 0);
        auto* metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
        ASSERT_NE(metrics, nullptr);
        kmonitor::MetricsTags tags("tier", tierName(direction.first));
        tags.AddTag("trigger_type", "watermark");
        tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
        expectCountSamples(metrics->evicted_block_lifetime_ms_metric, tags, 1);
        expectCountSamples(metrics->evicted_block_idletime_ms_metric, tags, 1);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->evicted_block_lifetime_ms_metric, tags), 50);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->evicted_block_idletime_ms_metric, tags), 30);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "total")), 1);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "fail")), 0);

        EvictionTransferTask failed_task(TransferTask({desc, desc}, std::chrono::seconds(30)), {timing, timing});
        reporter.reportEvictionFinished(failed_task, cache_->groupSets(), false, {}, 0);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "total")), 2);
        EXPECT_DOUBLE_EQ(snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "fail")), 2);
        expectCountSamples(metrics->evicted_block_lifetime_ms_metric, tags, 0);
        expectCountSamples(metrics->evicted_block_idletime_ms_metric, tags, 0);
    }
}

TEST_F(BlockTreeCacheTest, EvictionBatchMetricsIncludeCancelledBlocksAndExcludeDetachedBlocks) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    auto monitor = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(monitor);
    TransferDescriptor            desc;
    desc.group_set_id = 0;
    desc.source_tier  = Tier::HOST;
    desc.target_tier  = Tier::DISK;
    std::vector<EvictionTimingMetrics> timings(4);
    for (size_t i = 0; i < timings.size(); ++i) {
        timings[i].selected_time_us    = 200000;
        timings[i].tier_enter_time_us  = 200000 - (i + 1) * 10000;
        timings[i].last_access_time_us = 200000 - (i + 1) * 5000;
    }
    EvictionTransferTask batch(TransferTask({desc, desc, desc, desc}, std::chrono::seconds(30)), timings);
    reporter.reportEvictionFinished(batch, cache_->groupSets(), true, {false, true, false, false}, 1);
    timings[0].tier_enter_time_us  = 100000;
    timings[0].last_access_time_us = 150000;
    EvictionTransferTask single(TransferTask({desc}, std::chrono::seconds(30)), {timings[0]});
    reporter.reportEvictionFinished(single, cache_->groupSets(), true, {}, 0);
    reporter.reportEvictionFinished(batch, cache_->groupSets(), false, {true, false, true, true}, 0);
    reporter.reportEvictionFinished(batch, cache_->groupSets(), true, {true, true, true, true}, 4);
    reporter.reportEvictionFinished(batch, cache_->groupSets(), false, {true, true, true, true}, 0);
    auto*                 metrics = monitor->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    kmonitor::MetricsTags tags("tier", "HOST");
    tags.AddTag("trigger_type", "watermark");
    tags.AddTag("group_type", "full");
    EXPECT_EQ(metricSeriesCount(metrics->eviction_blocks_qps_metric), 4u);
    const double success_blocks = snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "success"));
    const double total_blocks   = snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "total"));
    const double failed_blocks  = snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "fail"));
    const double cancelled_blocks = snapshotQps(metrics->eviction_blocks_qps_metric, evictionBlockTags(tags, "cancel"));
    EXPECT_DOUBLE_EQ(total_blocks, 10);
    EXPECT_DOUBLE_EQ(failed_blocks, 1);
    EXPECT_DOUBLE_EQ(cancelled_blocks, 5);
    EXPECT_DOUBLE_EQ(success_blocks, 4);
    EXPECT_DOUBLE_EQ(total_blocks, success_blocks + failed_blocks + cancelled_blocks);
    expectCountSamples(metrics->evicted_block_lifetime_ms_metric, tags, 4);
    expectCountSamples(metrics->evicted_block_idletime_ms_metric, tags, 4);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->evicted_block_lifetime_ms_metric, tags), 45);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->evicted_block_idletime_ms_metric, tags), 22.5);
}

TEST_F(BlockTreeCacheTest, DropLifetimeAndIdletimeCoverDiskAndPrunedResources) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    auto metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    BlockTreeCacheMetricsReporter reporter(metrics_reporter);

    EvictionDropTask task;
    task.primary_desc.group_set_id          = 0;
    task.primary_desc.source_tier           = Tier::DISK;
    task.primary_desc.target_tier           = Tier::NONE;
    task.primary_timing.tier_enter_time_us  = 100000;
    task.primary_timing.last_access_time_us = 120000;
    task.primary_timing.selected_time_us    = 150000;

    TransferDescriptor dependent_desc = task.primary_desc;
    dependent_desc.source_tier        = Tier::HOST;
    task.dependent_prune_descs.push_back(dependent_desc);
    task.dependent_prune_timings.push_back(task.primary_timing);
    task.dependent_prune_timings.back().tier_enter_time_us  = 110000;
    task.dependent_prune_timings.back().last_access_time_us = 135000;

    TransferDescriptor cascade_desc = task.primary_desc;
    cascade_desc.source_tier        = Tier::DEVICE;
    task.cascade_descs.push_back(cascade_desc);
    task.cascade_timings.push_back(task.primary_timing);
    task.cascade_timings.back().tier_enter_time_us  = 130000;
    task.cascade_timings.back().last_access_time_us = 145000;

    for (const char* trigger_type : {"watermark", "force_drop"}) {
        reporter.reportEvictionFinished(task, cache_->groupSets(), trigger_type);
        auto* metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
        ASSERT_NE(metrics, nullptr);
        for (const auto& [tier, lifetime_ms, idletime_ms] : {std::make_tuple(Tier::DISK, 50, 30),
                                                             std::make_tuple(Tier::HOST, 40, 15),
                                                             std::make_tuple(Tier::DEVICE, 20, 5)}) {
            kmonitor::MetricsTags tags("tier", tierName(tier));
            tags.AddTag("trigger_type", trigger_type);
            tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
            expectCountSamples(metrics->evicted_block_lifetime_ms_metric, tags, 1);
            expectCountSamples(metrics->evicted_block_idletime_ms_metric, tags, 1);
            EXPECT_DOUBLE_EQ(snapshotQps(metrics->evicted_block_lifetime_ms_metric, tags), lifetime_ms);
            EXPECT_DOUBLE_EQ(snapshotQps(metrics->evicted_block_idletime_ms_metric, tags), idletime_ms);
        }
    }
    auto* metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    EXPECT_EQ(metricSeriesCount(metrics->evicted_block_lifetime_ms_metric), 6u);
    EXPECT_EQ(metricSeriesCount(metrics->evicted_block_idletime_ms_metric), 6u);
}

TEST_F(BlockTreeCacheTest, EvictionTriggerQpsPublishesOnlyExistingGroupTypes) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    kmonitor::MetricsTags                       tags;
    std::shared_ptr<kmonitor::MetricsReporter>  metrics_reporter =
        std::make_shared<kmonitor::MetricsReporter>("", "", tags);
    BlockTreeCacheMetricsReporter reporter(metrics_reporter);

    reporter.initEvictionMetricGroupTypes(cache_->groupSets());
    reporter.reportEvictionMetrics(EvictionVictimMetrics{});
    RtpLLMCacheEvictionMetrics* eviction_metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    ASSERT_NE(eviction_metrics, nullptr);
    EXPECT_EQ(metricSeriesCount(eviction_metrics->evictable_candidate_count_metric), 0u);
    EXPECT_EQ(metricSeriesCount(eviction_metrics->eviction_trigger_qps_metric), 6u);
    EXPECT_EQ(metricSeriesCount(eviction_metrics->eviction_blocks_count_metric), 0u);


    kmonitor::MetricsTags watermark_tags("trigger_type", "watermark");
    watermark_tags.AddTag("tier", tierName(Tier::DEVICE));
    watermark_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_trigger_qps_metric, watermark_tags), 0);

    kmonitor::MetricsTags force_drop_tags("trigger_type", "force_drop");
    force_drop_tags.AddTag("tier", tierName(Tier::DEVICE));
    force_drop_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_trigger_qps_metric, force_drop_tags), 0);

    reporter.reportEvictionTriggered(Tier::DEVICE, CacheGroupType::FULL, false);
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_trigger_qps_metric, watermark_tags), 1);
    reporter.reportEvictionTriggered(Tier::DEVICE, CacheGroupType::FULL, true);
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_trigger_qps_metric, force_drop_tags), 1);

    kmonitor::MetricsTags required_tags("trigger_type", "watermark");
    required_tags.AddTag("block_type", "required");
    required_tags.AddTag("tier", tierName(Tier::DEVICE));
    required_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    kmonitor::MetricsTags scheduled_tags("trigger_type", "watermark");
    scheduled_tags.AddTag("block_type", "scheduled");
    scheduled_tags.AddTag("tier", tierName(Tier::DEVICE));
    scheduled_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    reporter.reportEvictionBlocks(Tier::DEVICE, CacheGroupType::FULL, false, 3, 2);
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_blocks_count_metric, required_tags), 3);
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_blocks_count_metric, scheduled_tags), 2);
}

TEST_F(BlockTreeCacheMetricsTest, EvictionVictimMetricsPreserveDimensionsAndWeightedDeltas) {
    const kmonitor::MetricsTags   common_tags("dp_rank", "7");
    auto                          metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", common_tags);
    BlockTreeCacheMetricsReporter reporter(metrics_reporter, /*enable_stage_metrics=*/false);
    auto*                         metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    ASSERT_NE(metrics, nullptr);
    for (auto* metric : {metrics->choose_victim_qps_metric,
                         metrics->choose_victim_latency_sum_us_metric,
                         metrics->choose_victim_scanned_candidates_qps_metric,
                         metrics->choose_victim_skip_qps_metric}) {
        EXPECT_EQ(metric->GetMetricType(), kmonitor::QPS);
    }
    EvictionVictimMetrics pending;
    reporter.reportEvictionMetrics(pending);
    EXPECT_EQ(metricSeriesCount(metrics->choose_victim_qps_metric), 0u);
    for (size_t i = 0; i < pending.buckets.size(); ++i) {
        auto& counters              = pending.buckets[i];
        counters.observed           = true;
        counters.calls              = i + 3;
        counters.selected           = i + 1;
        counters.latency_sum_ns     = (i + 1) * 11250;
        counters.scanned_candidates = counters.selected;
        for (size_t reason = 0; reason < counters.skipped.size(); ++reason) {
            counters.skipped[reason] = (i + 1) * (reason + 1);
            counters.scanned_candidates += counters.skipped[reason];
        }
    }
    // More than one reporting interval must accumulate counts and total work, not means.
    reporter.reportEvictionMetrics(pending);
    reporter.reportEvictionMetrics(pending.getAndReset());
    EXPECT_EQ(metricSeriesCount(metrics->choose_victim_qps_metric), 72u);
    EXPECT_EQ(metricSeriesCount(metrics->choose_victim_latency_sum_us_metric), 36u);
    EXPECT_EQ(metricSeriesCount(metrics->choose_victim_scanned_candidates_qps_metric), 36u);
    EXPECT_EQ(metricSeriesCount(metrics->choose_victim_skip_qps_metric), 216u);
    for (const auto trigger : {EvictionVictimTrigger::WATERMARK, EvictionVictimTrigger::FORCE_DROP}) {
        for (const auto tier : {Tier::DEVICE, Tier::HOST, Tier::DISK}) {
            for (const auto type : {CacheGroupType::FULL, CacheGroupType::SWA, CacheGroupType::LINEAR}) {
                for (const bool drop : {false, true}) {
                    const size_t i    = EvictionVictimMetrics::index(trigger, tier, type, drop);
                    auto         tags = common_tags;
                    tags.AddTag("trigger_type",
                                trigger == EvictionVictimTrigger::WATERMARK ? "watermark" : "force_drop");
                    tags.AddTag("tier", tierName(tier));
                    tags.AddTag("group_type", metricCacheGroupTypeName(type));
                    tags.AddTag("mode", drop ? "drop" : "evict");
                    auto selected_tags = tags;
                    selected_tags.AddTag("selected", "true");
                    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_qps_metric, selected_tags), 2 * (i + 1));
                    auto not_selected_tags = tags;
                    not_selected_tags.AddTag("selected", "false");
                    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_qps_metric, not_selected_tags), 4);
                    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_latency_sum_us_metric, tags),
                                     2 * (i + 1) * 11.25);
                    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_scanned_candidates_qps_metric, tags),
                                     2 * (i + 1) * 22);
                    for (size_t reason = 0; reason < kEvictionVictimSkipReasonNames.size(); ++reason) {
                        auto reason_tags = tags;
                        reason_tags.AddTag("reason", kEvictionVictimSkipReasonNames[reason]);
                        EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_skip_qps_metric, reason_tags),
                                         2 * (i + 1) * (reason + 1));
                    }
                }
            }
        }
    }
    reporter.reportEvictionMetrics(pending.getAndReset());
    for (const auto& counters : pending.buckets) {
        EXPECT_TRUE(counters.observed);
        EXPECT_EQ(counters.calls, 0u);
        EXPECT_EQ(counters.latency_sum_ns, 0u);
        EXPECT_EQ(counters.scanned_candidates, 0u);
        for (const auto count : counters.skipped) {
            EXPECT_EQ(count, 0u);
        }
    }
    EXPECT_TRUE(metrics_reporter->getTags().FindTag("selected").empty());
    EXPECT_TRUE(metrics_reporter->getTags().FindTag("reason").empty());
    BlockTreeCacheMetricsReporter disabled(nullptr);
    disabled.reportEvictionMetrics(pending);
}

TEST_F(BlockTreeCacheTest, EvictionVictimMetricsAreReportedPeriodicallyAndNotReplayed) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    auto metrics_reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    resetCache(metrics_reporter);
    GroupSetResource resource;
    resource.device_blocks = {42};
    cache_->insert({100}, {{resource}}, Tier::DEVICE);
    auto matched = cache_->match({100});
    ASSERT_EQ(matched.matched_device_blocks, 1u);
    EXPECT_EQ(cache_->evictForGroup("group0", 1), 0);
    releaseRequestRefsForTest(*cache_, matched.matched_device_resources);
    EXPECT_EQ(cache_->evictForGroup("group0", 1), 1);
    auto* metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    ASSERT_NE(metrics, nullptr);
    EXPECT_EQ(metricSeriesCount(metrics->choose_victim_qps_metric), 0u);
    cache_->reportMetrics();
    kmonitor::MetricsTags tags("trigger_type", "force_drop");
    tags.AddTag("tier", "DEVICE");
    tags.AddTag("group_type", "full");
    tags.AddTag("mode", "drop");
    auto selected_tags = tags;
    selected_tags.AddTag("selected", "true");
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_qps_metric, selected_tags), 1);
    auto not_selected_tags = tags;
    not_selected_tags.AddTag("selected", "false");
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_qps_metric, not_selected_tags), 1);
    EXPECT_GE(snapshotQps(metrics->choose_victim_latency_sum_us_metric, tags), 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_scanned_candidates_qps_metric, tags), 2);
    auto reason_tags = tags;
    reason_tags.AddTag("reason", "not_reclaimable");
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_skip_qps_metric, reason_tags), 1);
    // No work since the previous interval: report zeros rather than replaying its deltas.
    cache_->reportMetrics();
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_qps_metric, not_selected_tags), 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_qps_metric, selected_tags), 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_latency_sum_us_metric, tags), 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_scanned_candidates_qps_metric, tags), 0);
    EXPECT_DOUBLE_EQ(snapshotQps(metrics->choose_victim_skip_qps_metric, reason_tags), 0);
}

TEST_F(BlockTreeCacheTest, ForceDropTriggerQpsCountsOneSuccessfulRequest) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    kmonitor::MetricsTags                       tags;
    std::shared_ptr<kmonitor::MetricsReporter>  metrics_reporter =
        std::make_shared<kmonitor::MetricsReporter>("", "", tags);
    resetCache(metrics_reporter);

    std::vector<std::vector<GroupSetResource>> first_resources(1, std::vector<GroupSetResource>(1));
    first_resources[0][0].device_blocks = {42};
    cache_->insert({100}, first_resources, Tier::DEVICE);
    std::vector<std::vector<GroupSetResource>> second_resources(1, std::vector<GroupSetResource>(1));
    second_resources[0][0].device_blocks = {43};
    cache_->insert({200}, second_resources, Tier::DEVICE);

    EXPECT_EQ(cache_->evictForGroup("group0", /*num_blocks=*/2), 2);

    RtpLLMCacheEvictionMetrics* eviction_metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    ASSERT_NE(eviction_metrics, nullptr);
    kmonitor::MetricsTags force_drop_tags("trigger_type", "force_drop");
    force_drop_tags.AddTag("tier", tierName(Tier::DEVICE));
    force_drop_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_trigger_qps_metric, force_drop_tags), 1);
    kmonitor::MetricsTags required_tags = force_drop_tags;
    required_tags.AddTag("block_type", "required");
    kmonitor::MetricsTags scheduled_tags = force_drop_tags;
    scheduled_tags.AddTag("block_type", "scheduled");
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_blocks_count_metric, required_tags), 2);
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_blocks_count_metric, scheduled_tags), 2);
    kmonitor::MetricsTags lifetime_tags("tier", tierName(Tier::DEVICE));
    lifetime_tags.AddTag("trigger_type", "force_drop");
    lifetime_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    EXPECT_EQ(metricSeriesCount(eviction_metrics->evicted_block_lifetime_ms_metric), 1u);
    expectCountSamples(eviction_metrics->evicted_block_lifetime_ms_metric, lifetime_tags, 2);
}

TEST_F(BlockTreeCacheTest, WatermarkTriggerQpsCountsOneSuccessfulSchedulingRound) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    kmonitor::MetricsTags                       tags;
    std::shared_ptr<kmonitor::MetricsReporter>  metrics_reporter =
        std::make_shared<kmonitor::MetricsReporter>("", "", tags);
    resetCache(metrics_reporter, LastTierEvictionMode::WATERMARK);

    std::vector<std::vector<GroupSetResource>> first_resources(1, std::vector<GroupSetResource>(1));
    first_resources[0][0].device_blocks = {42};
    cache_->insert({100}, first_resources, Tier::DEVICE);
    std::vector<std::vector<GroupSetResource>> second_resources(1, std::vector<GroupSetResource>(1));
    second_resources[0][0].device_blocks = {43};
    cache_->insert({200}, second_resources, Tier::DEVICE);

    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache_, Tier::DEVICE, 0.99);
    BlockTreeCacheTestPeer::runMaintenanceForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 0u);

    RtpLLMCacheEvictionMetrics* eviction_metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    ASSERT_NE(eviction_metrics, nullptr);
    kmonitor::MetricsTags watermark_tags("trigger_type", "watermark");
    watermark_tags.AddTag("tier", tierName(Tier::DEVICE));
    watermark_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_trigger_qps_metric, watermark_tags), 1);
    kmonitor::MetricsTags lifetime_tags("tier", tierName(Tier::DEVICE));
    lifetime_tags.AddTag("trigger_type", "watermark");
    lifetime_tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    EXPECT_EQ(metricSeriesCount(eviction_metrics->evicted_block_lifetime_ms_metric), 1u);
    expectCountSamples(eviction_metrics->evicted_block_lifetime_ms_metric, lifetime_tags, 2);
    EXPECT_EQ(metricSeriesCount(eviction_metrics->choose_victim_qps_metric), 0u);
    cache_->reportMetrics();
    auto selection_tags = watermark_tags;
    selection_tags.AddTag("mode", "drop");
    selection_tags.AddTag("selected", "true");
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->choose_victim_qps_metric, selection_tags), 2);
    EXPECT_EQ(metricSeriesCount(eviction_metrics->choose_victim_qps_metric), 2u);
}

TEST_F(BlockTreeCacheTest, LastDeviceTierReportsNoWatermarkEviction) {
    block_tree_cache_test::ScopedServingMetrics serving_metrics;
    std::shared_ptr<kmonitor::MetricsReporter>  metrics_reporter =
        std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    resetCache(metrics_reporter);

    std::vector<std::vector<GroupSetResource>> first_resources(1, std::vector<GroupSetResource>(1));
    first_resources[0][0].device_blocks = {42};
    cache_->insert({100}, first_resources, Tier::DEVICE);
    std::vector<std::vector<GroupSetResource>> second_resources(1, std::vector<GroupSetResource>(1));
    second_resources[0][0].device_blocks = {43};
    cache_->insert({200}, second_resources, Tier::DEVICE);

    BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache_, Tier::DEVICE, 0.99);
    BlockTreeCacheTestPeer::runMaintenanceForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 2u);

    RtpLLMCacheEvictionMetrics* eviction_metrics = metrics_reporter->getMetricsGroup<RtpLLMCacheEvictionMetrics>();
    ASSERT_NE(eviction_metrics, nullptr);
    cache_->reportMetrics();
    kmonitor::MetricsTags tags("trigger_type", "watermark");
    tags.AddTag("tier", tierName(Tier::DEVICE));
    tags.AddTag("group_type", metricCacheGroupTypeName(CacheGroupType::FULL));
    EXPECT_DOUBLE_EQ(snapshotQps(eviction_metrics->eviction_trigger_qps_metric, tags), 0);
    EXPECT_EQ(metricSeriesCount(eviction_metrics->evicted_block_lifetime_ms_metric), 0u);
    EXPECT_EQ(metricSeriesCount(eviction_metrics->choose_victim_qps_metric), 0u);
}

TEST_F(BlockTreeCacheTest, KeySnapshotTracksKeyVersionAndReturnsAllKeys) {
    const BlockTreeKeySnapshot empty = cache_->getKeySnapshot();
    EXPECT_EQ(empty.version, -1);
    EXPECT_TRUE(empty.keys.empty());

    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    resources[1][0].device_blocks = {43};
    resources[2][0].device_blocks = {44};
    cache_->insert({100, 200, 300}, resources, Tier::DEVICE);

    const BlockTreeKeySnapshot snapshot = cache_->getKeySnapshot();
    EXPECT_GT(snapshot.version, empty.version);
    EXPECT_EQ(snapshot.keys, (CacheKeysType{100, 200, 300}));

    const BlockTreeKeySnapshot repeated = cache_->getKeySnapshot();
    EXPECT_EQ(repeated.version, snapshot.version);
    EXPECT_EQ(repeated.keys, snapshot.keys);

    const BlockTreeKeySnapshot unchanged = cache_->getKeySnapshot(snapshot.version);
    EXPECT_EQ(unchanged.version, snapshot.version);
    EXPECT_TRUE(unchanged.keys.empty());

    const BlockTreeKeySnapshot changed = cache_->getKeySnapshot(empty.version);
    EXPECT_EQ(changed.version, snapshot.version);
    EXPECT_EQ(changed.keys, snapshot.keys);
}

TEST_F(BlockTreeCacheTest, InvalidationReleasesIdleSubtreeImmediately) {
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    resources[1][0].device_blocks = {43};
    cache_->insert({100, 200}, resources, Tier::DEVICE);

    const auto                  before_drop = cache_->getKeySnapshot();
    std::lock_guard<std::mutex> lock(cache_->mutex_);
    cache_->evictor_.invalidateSources({{{100}, 0, Tier::DEVICE}});

    EXPECT_TRUE(cache_->tree_->findNode({100, 200}).empty());
    EXPECT_TRUE(cache_->tree_->pending_node_pool_.empty());
    EXPECT_TRUE(cache_->tree_->cacheKeys().empty());
    EXPECT_GT(cache_->tree_->keyVersion(), before_drop.version);
    const auto& pool = cache_->tree_->groupSets()[0]->devicePools()[0];
    EXPECT_FALSE(pool->isAllocated(42));
    EXPECT_FALSE(pool->isAllocated(43));
}

TEST_F(BlockTreeCacheTest, MatchPartialPath) {
    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {10};
    resources[2][0].device_blocks = {12};

    ASSERT_TRUE(insertGroupSetResources(*cache_, {100, 200, 300}, resources));

    BlockTreeMatchResult result = cache_->match({100, 200, 300});
    EXPECT_EQ(result.matched_device_blocks, 1u);
    EXPECT_EQ(cache_->matchedBlocksForGroup("group0", result.matched_device_resources), (BlockIndicesType{10}));

    block_tree_cache_test::releaseRequestRefsForTest(*cache_, result.matched_device_resources);
}

TEST_F(BlockTreeCacheTest, MatchFailsFastAtIdleResourceWithMultipleServingTiers) {
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {10};
    resources[1][0].device_blocks = {11};
    cache_->insert({100, 200}, resources, Tier::DEVICE);

    TreeNode* first_node                          = cache_->tree()->root()->children.at(100);
    first_node->group_set_resources[0].host_block = 7;

    EXPECT_THROW(cache_->match({100, 200}), std::runtime_error);

    first_node->group_set_resources[0].host_block = NULL_BLOCK_IDX;
}

TEST_F(BlockTreeCacheTest, MatchReusesEvictingFullResource) {
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {10};
    resources[1][0].device_blocks = {11};
    cache_->insert({100, 200}, resources, Tier::DEVICE);

    TreeNode* first_node                              = cache_->tree()->root()->children.at(100);
    first_node->group_set_resources[0].transfer_state = GroupSetTransferState::EVICTING;

    const BlockTreeMatchResult result = cache_->match({100, 200});
    EXPECT_EQ(result.matched_device_blocks, 2u);
    EXPECT_FALSE(result.matched_device_resources.empty());
    block_tree_cache_test::releaseRequestRefsForTest(*cache_, result.matched_device_resources);

    first_node->group_set_resources[0].transfer_state = GroupSetTransferState::IDLE;
}

TEST_F(BlockTreeCacheTest, MatchSkipsBusySwaResourceWithoutTruncatingFullPrefix) {
    // FULL + SWA(window=2 blocks): a busy SWA resource on a middle node is outside
    // the trailing window and must not truncate the FULL prefix match.
    for (GroupSetTransferState state : {GroupSetTransferState::EVICTING, GroupSetTransferState::LOAD_PENDING}) {
        auto full_group = std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
        auto swa_group = std::make_shared<SWAGroupSet>(
            2,
            1,
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)},
            nullptr,
            nullptr);
        std::vector<GroupSetPtr>        groups      = {full_group, swa_group};
        std::unique_ptr<BlockTreeCache> multi_cache = makeBlockTreeCacheForTest(std::move(groups));
        ASSERT_NE(multi_cache, nullptr);

        std::vector<std::vector<GroupSetResource>> resources(4, std::vector<GroupSetResource>(2));
        for (size_t i = 0; i < 4; ++i) {
            resources[i][0].device_blocks = {static_cast<BlockIdxType>(10 + i)};
            resources[i][1].device_blocks = {static_cast<BlockIdxType>(20 + i)};
        }
        multi_cache->insert({100, 200, 300, 400}, resources, Tier::DEVICE);

        TreeNode* busy_node = multi_cache->tree()->root()->children.at(100)->children.at(200);
        busy_node->group_set_resources[1].transfer_state = state;

        BlockTreeMatchResult result = multi_cache->match({100, 200, 300, 400});
        EXPECT_EQ(result.matched_device_blocks, 4u);
        EXPECT_EQ(multi_cache->matchedBlocksForGroup("group0", result.matched_device_resources),
                  (BlockIndicesType{10, 11, 12, 13}));
        // SWA locks only the trailing window; the busy middle resource stays untouched.
        EXPECT_EQ(multi_cache->matchedBlocksForGroup("group1", result.matched_device_resources),
                  (BlockIndicesType{22, 23}));
        const auto& swa_pool = multi_cache->groupSets()[1]->devicePools()[0];
        EXPECT_EQ(swa_pool->refCount(21), 1u);  // cache hold only, no match reference
        EXPECT_EQ(swa_pool->refCount(22), 2u);

        block_tree_cache_test::releaseRequestRefsForTest(*multi_cache, result.matched_device_resources);
        busy_node->group_set_resources[1].transfer_state = GroupSetTransferState::IDLE;
    }
}

TEST_F(BlockTreeCacheTest, MatchStillTruncatesAtDetachedFullResource) {
    // Detached sources must still break the FULL prefix.
    auto full_group = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
    auto swa_group = std::make_shared<SWAGroupSet>(
        2, 1, std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
    std::vector<GroupSetPtr>        groups      = {full_group, swa_group};
    std::unique_ptr<BlockTreeCache> multi_cache = makeBlockTreeCacheForTest(std::move(groups));
    ASSERT_NE(multi_cache, nullptr);

    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(2));
    for (size_t i = 0; i < 3; ++i) {
        resources[i][0].device_blocks = {static_cast<BlockIdxType>(10 + i)};
        resources[i][1].device_blocks = {static_cast<BlockIdxType>(20 + i)};
    }
    multi_cache->insert({100, 200, 300}, resources, Tier::DEVICE);

    TreeNode* busy_node                              = multi_cache->tree()->root()->children.at(100)->children.at(200);
    busy_node->group_set_resources[0].transfer_state = GroupSetTransferState::EVICTING;

    busy_node->group_set_resources[0].transfer_detached = true;

    BlockTreeMatchResult result = multi_cache->match({100, 200, 300});
    EXPECT_EQ(result.matched_device_blocks, 1u);
    EXPECT_EQ(multi_cache->matchedBlocksForGroup("group0", result.matched_device_resources), (BlockIndicesType{10}));

    block_tree_cache_test::releaseRequestRefsForTest(*multi_cache, result.matched_device_resources);
    busy_node->group_set_resources[0].transfer_state = GroupSetTransferState::IDLE;
    busy_node->group_set_resources[0].transfer_detached = false;
}

TEST_F(BlockTreeCacheTest, MatchSkipsBusyLinearResourceAndReusesTailState) {
    // LINEAR only consumes the deepest node's state; a busy middle resource must
    // not truncate the match nor be referenced.
    for (GroupSetTransferState state : {GroupSetTransferState::EVICTING, GroupSetTransferState::LOAD_PENDING}) {
        auto full_group = std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
        auto linear_group = std::make_shared<LinearGroupSet>(
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
        std::vector<GroupSetPtr>        groups      = {full_group, linear_group};
        std::unique_ptr<BlockTreeCache> multi_cache = makeBlockTreeCacheForTest(std::move(groups));
        ASSERT_NE(multi_cache, nullptr);

        std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(2));
        for (size_t i = 0; i < 3; ++i) {
            resources[i][0].device_blocks = {static_cast<BlockIdxType>(10 + i)};
            resources[i][1].device_blocks = {static_cast<BlockIdxType>(20 + i)};
        }
        multi_cache->insert({100, 200, 300}, resources, Tier::DEVICE);

        TreeNode* busy_node = multi_cache->tree()->root()->children.at(100)->children.at(200);
        busy_node->group_set_resources[1].transfer_state = state;

        BlockTreeMatchResult result = multi_cache->match({100, 200, 300});
        EXPECT_EQ(result.matched_device_blocks, 3u);
        EXPECT_EQ(multi_cache->matchedBlocksForGroup("group0", result.matched_device_resources),
                  (BlockIndicesType{10, 11, 12}));
        EXPECT_EQ(multi_cache->matchedBlocksForGroup("group1", result.matched_device_resources),
                  (BlockIndicesType{22}));
        const auto& linear_pool = multi_cache->groupSets()[1]->devicePools()[0];
        EXPECT_EQ(linear_pool->refCount(21), 1u);  // busy middle resource not referenced
        EXPECT_EQ(linear_pool->refCount(22), 2u);

        block_tree_cache_test::releaseRequestRefsForTest(*multi_cache, result.matched_device_resources);
        busy_node->group_set_resources[1].transfer_state = GroupSetTransferState::IDLE;
    }
}

TEST_F(BlockTreeCacheTest, InsertFailsFastForNonIdleOrMultiTierResource) {
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks  = {10};
    resources[0][0].transfer_state = GroupSetTransferState::EVICTING;
    EXPECT_THROW(cache_->insert({100}, resources, Tier::DEVICE), std::runtime_error);
    EXPECT_EQ(cache_->tree()->size(), 0u);

    resources[0][0].transfer_state = GroupSetTransferState::IDLE;
    resources[0][0].host_block     = 7;
    EXPECT_THROW(cache_->insert({100}, resources, Tier::DEVICE), std::runtime_error);
    EXPECT_EQ(cache_->tree()->size(), 0u);
}

TEST_F(BlockTreeCacheTest, DuplicateInsertDoesNotCreateNodes) {
    CacheStats stats = cache_->getStats();
    EXPECT_EQ(stats.tree_node_count, 0u);
    EXPECT_EQ(stats.device_heap_total_size, 0u);

    std::vector<std::vector<GroupSetResource>> original_resources(2, std::vector<GroupSetResource>(1));
    original_resources[0][0].device_blocks = {10};
    original_resources[1][0].device_blocks = {11};
    cache_->insert({100, 200}, original_resources, Tier::DEVICE);

    stats = cache_->getStats();
    EXPECT_EQ(stats.tree_node_count, 2u);
    EXPECT_EQ(stats.device_heap_total_size, 1u);

    std::vector<std::vector<GroupSetResource>> duplicate_resources(2, std::vector<GroupSetResource>(1));
    duplicate_resources[0][0].device_blocks = {20};
    duplicate_resources[1][0].device_blocks = {21};
    cache_->insert({100, 200}, duplicate_resources, Tier::DEVICE);

    stats = cache_->getStats();
    EXPECT_EQ(stats.tree_node_count, 2u);
    EXPECT_EQ(stats.device_heap_total_size, 1u);

    auto find_result = cache_->tree()->findNode({100, 200});
    ASSERT_EQ(find_result.size(), 2u);
    EXPECT_EQ(find_result[0]->group_set_resources[0].device_blocks, (BlockIndicesType{10}));
    EXPECT_EQ(find_result[1]->group_set_resources[0].device_blocks, (BlockIndicesType{11}));
}

TEST_F(BlockTreeCacheTest, DropCascadesToLowerPriorityGroup) {
    // Build a cache with Full + SWA groups

    auto full_group = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);

    auto swa_group = std::make_shared<SWAGroupSet>(
        128, 64, std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);

    std::vector<GroupSetPtr> groups = {full_group, swa_group};

    std::unique_ptr<BlockTreeCache> multi_cache = makeBlockTreeCacheForTest(std::move(groups));

    // Insert a node with both Full and SWA data
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(2));
    resources[0][0].device_blocks = {10};  // Full
    resources[0][1].device_blocks = {20};  // SWA

    multi_cache->insert({100}, resources, Tier::DEVICE);

    // Drop Full group at DEVICE → should cascade to SWA.
    int dropped = BlockTreeCacheTestPeer::dropBlocksForTest(*multi_cache, 1, Tier::DEVICE);
    EXPECT_EQ(dropped, 1);

    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*multi_cache);
}

TEST_F(BlockTreeCacheTest, MultiGroupConstruction) {

    auto full = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);

    auto swa = std::make_shared<SWAGroupSet>(
        128, 64, std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);

    auto linear = std::make_shared<LinearGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);

    std::vector<GroupSetPtr> groups = {full, swa, linear};

    std::unique_ptr<BlockTreeCache> multi_cache = makeBlockTreeCacheForTest(std::move(groups));

    EXPECT_EQ(multi_cache->groupSets().size(), 3u);
    EXPECT_EQ(multi_cache->tree()->groupSets().size(), 3);
}

TEST_F(BlockTreeCacheTest, EmptyKeysAreNoOps) {
    const CacheStats stats_before = cache_->getStats();
    cache_->insert({}, {}, Tier::DEVICE);
    const CacheStats stats_after = cache_->getStats();
    EXPECT_EQ(stats_after.tree_node_count, stats_before.tree_node_count);
    EXPECT_EQ(stats_after.device_heap_total_size, stats_before.device_heap_total_size);

    BlockTreeMatchResult result = cache_->match({});
    EXPECT_EQ(result.matched_device_blocks, 0u);
    EXPECT_TRUE(result.matched_device_resources.empty());
    EXPECT_EQ(result.async_context, nullptr);
}

TEST_F(BlockTreeCacheTest, ThreadSafety) {
    // Basic thread safety test: concurrent inserts
    std::vector<std::thread> threads;
    for (int i = 0; i < 4; ++i) {
        threads.emplace_back([this, i]() {
            std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
            resources[0][0].device_blocks = {static_cast<BlockIdxType>(i * 100 + 1)};
            CacheKeysType keys            = {static_cast<CacheKeyType>(i * 1000 + 1)};
            cache_->insert(keys, resources, Tier::DEVICE);
        });
    }

    for (auto& t : threads) {
        t.join();
    }

    auto stats = cache_->getStats();
    EXPECT_EQ(stats.tree_node_count, 4u);
}

TEST_F(BlockTreeCacheTest, ConcurrentDoubleMatch_PreventsDropUntilLastRelease) {
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    cache_->insert({100}, resources, Tier::DEVICE);
    ASSERT_EQ(cache_->getStats().device_heap_total_size, 1u);

    std::mutex               mutex;
    std::condition_variable  cv;
    bool                     start{false};
    size_t                   matched_count{0};
    size_t                   released_count{0};
    std::array<bool, 2>      release_match{false, false};
    std::array<size_t, 2>    matched_blocks{0, 0};
    std::array<bool, 2>      node_independent{false, false};
    std::vector<std::thread> threads;
    threads.reserve(2);
    for (size_t thread_id = 0; thread_id < 2; ++thread_id) {
        threads.emplace_back([&, thread_id]() {
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return start; });
            }
            BlockTreeMatchResult result = cache_->match({100});
            {
                std::unique_lock<std::mutex> lock(mutex);
                matched_blocks[thread_id]   = result.matched_device_blocks;
                node_independent[thread_id] = std::all_of(
                    result.matched_device_resources.begin(),
                    result.matched_device_resources.end(),
                    [](const MultiNodeResource& resource) {
                        return std::all_of(resource.node_blocks.begin(),
                                           resource.node_blocks.end(),
                                           [](const auto& node_blocks) { return node_blocks.first == nullptr; });
                    });
                ++matched_count;
                cv.notify_all();
                cv.wait(lock, [&] { return release_match[thread_id]; });
            }
            block_tree_cache_test::releaseRequestRefsForTest(*cache_, result.matched_device_resources);
            {
                std::lock_guard<std::mutex> lock(mutex);
                ++released_count;
                cv.notify_all();
            }
        });
    }

    {
        std::lock_guard<std::mutex> lock(mutex);
        start = true;
        cv.notify_all();
    }
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return matched_count == 2; });
    }
    EXPECT_EQ(matched_blocks, (std::array<size_t, 2>{1, 1}));
    EXPECT_EQ(node_independent, (std::array<bool, 2>{true, true}));

    const DeviceBlockPoolPtr& pool = cache_->groupSets()[0]->devicePools()[0];
    EXPECT_EQ(pool->refCount(42), 3u);
    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE), 0);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 1u);
    EXPECT_EQ(cache_->getStats().tree_node_count, 1u);
    EXPECT_TRUE(pool->isAllocated(42));
    EXPECT_EQ(pool->refCount(42), 3u);
    {
        std::lock_guard<std::mutex> lock(mutex);
        release_match[0] = true;
        cv.notify_all();
    }
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return released_count == 1; });
    }
    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE), 0);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 1u);
    EXPECT_TRUE(pool->isAllocated(42));
    EXPECT_EQ(pool->refCount(42), 2u);

    {
        std::lock_guard<std::mutex> lock(mutex);
        release_match[1] = true;
        cv.notify_all();
    }
    for (auto& thread : threads) {
        thread.join();
    }
    EXPECT_EQ(released_count, 2u);
    EXPECT_EQ(pool->refCount(42), 1u);
    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE), 1);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 0u);
    EXPECT_EQ(cache_->getStats().tree_node_count, 0u);
    EXPECT_FALSE(pool->isAllocated(42));
}

TEST_F(BlockTreeCacheTest, WatermarkDirectDropSkipsHeldLruCandidateUntilLastRequestReleasesIt) {
    resetCache(nullptr, LastTierEvictionMode::WATERMARK);
    const auto& pool = cache_->groupSets()[0]->devicePools()[0];
    pool->incRef(42);
    pool->incRef(42);
    std::vector<std::vector<GroupSetResource>> held(1, std::vector<GroupSetResource>(1));
    held[0][0].device_blocks = {42};
    cache_->insert({100}, held, Tier::DEVICE);
    std::vector<std::vector<GroupSetResource>> idle(1, std::vector<GroupSetResource>(1));
    idle[0][0].device_blocks = {43};
    cache_->insert({200}, idle, Tier::DEVICE);

    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache_, Tier::DEVICE, 0.99);
    const size_t initial_free = pool->freeBlocksNum();
    BlockTreeCacheTestPeer::runMaintenanceForTest(*cache_);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(pool->freeBlocksNum(), initial_free + 1);
    EXPECT_FALSE(pool->isAllocated(43));
    EXPECT_FALSE(cache_->tree()->findNode({100}).empty());
    EXPECT_TRUE(cache_->tree()->findNode({200}).empty());
    EXPECT_EQ(pool->refCount(42), 3u);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 1u);

    const auto version = cache_->getKeySnapshot().version;
    BlockTreeCacheTestPeer::runMaintenanceForTest(*cache_);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getKeySnapshot().version, version);
    pool->decRef(42);
    BlockTreeCacheTestPeer::runMaintenanceForTest(*cache_);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(pool->freeBlocksNum(), initial_free + 1);
    EXPECT_EQ(pool->refCount(42), 2u);
    EXPECT_FALSE(cache_->tree()->findNode({100}).empty());
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 1u);

    pool->decRef(42);
    BlockTreeCacheTestPeer::runMaintenanceForTest(*cache_);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_FALSE(pool->isAllocated(42));
    EXPECT_EQ(pool->freeBlocksNum(), initial_free + 2);
    EXPECT_TRUE(cache_->tree()->findNode({100}).empty());
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 0u);
}

TEST_F(BlockTreeCacheTest, CapacityReleaseRetriesWatermarkWithoutDroppingHeldOrFrozenBlocks) {
    resetCache(nullptr, LastTierEvictionMode::WATERMARK);
    std::shared_ptr<BlockTreeCache> cache = std::move(cache_);
    const auto&                     pool  = cache->groupSets()[0]->devicePools()[0];
    pool->incRef(42, DeviceBlockRefType::REQUEST);
    pool->incRef(42, DeviceBlockRefType::REMOTE_CONNECTOR);
    pool->freezeBlock(43);
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    cache->insert({100}, resources, Tier::DEVICE);
    resources[0][0].device_blocks = {43};
    cache->insert({200}, resources, Tier::DEVICE);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache, Tier::DEVICE, 0.99);
    BlockTreeCacheTestPeer::runMaintenanceForTest(*cache);
    EXPECT_FALSE(cache->tree()->findNode({100}).empty());

    const auto schedule_capacity_check = cache->capacityChangeCallback();
    pool->setCapacityChangeCallback(schedule_capacity_check);
    pool->decRef(42, DeviceBlockRefType::REQUEST);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_FALSE(cache->tree()->findNode({100}).empty());
    EXPECT_TRUE(pool->isAllocated(42));

    // Remote upload completion releases the last external pin, with no new insert.
    pool->decRef(42, DeviceBlockRefType::REMOTE_CONNECTOR);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_TRUE(cache->tree()->findNode({100}).empty());
    EXPECT_FALSE(pool->isAllocated(42));
    EXPECT_FALSE(cache->tree()->findNode({200}).empty());
    EXPECT_TRUE(pool->isAllocated(43));
    EXPECT_TRUE(pool->isFrozen(43));
    const std::weak_ptr<BlockTreeCache> cache_lifetime = cache;
    cache.reset();
    ASSERT_TRUE(cache_lifetime.expired());
    EXPECT_NO_THROW(schedule_capacity_check());
}

TEST_F(BlockTreeCacheTest, WatermarkDirectDropPreservesDeviceBlockWithTreeOperationReference) {
    resetCache(nullptr, LastTierEvictionMode::WATERMARK);
    const auto&                                pool = cache_->groupSets()[0]->devicePools()[0];
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    cache_->insert({100}, resources, Tier::DEVICE);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache_, Tier::DEVICE, 0.99);

    const size_t initial_free = pool->freeBlocksNum();
    const auto   version      = cache_->getKeySnapshot().version;
    for (const BlockTreeRefType type : {BlockTreeRefType::LOAD, BlockTreeRefType::EVICT}) {
        pool->incTreeRef(42, type);
        BlockTreeCacheTestPeer::runMaintenanceForTest(*cache_);
        BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
        EXPECT_EQ(pool->freeBlocksNum(), initial_free);
        EXPECT_EQ(cache_->getKeySnapshot().version, version);
        EXPECT_FALSE(cache_->tree()->findNode({100}).empty());
        EXPECT_EQ(cache_->getStats().device_heap_total_size, 1u);
        pool->decTreeRef(42, type);
    }

    BlockTreeCacheTestPeer::runMaintenanceForTest(*cache_);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_FALSE(pool->isAllocated(42));
    EXPECT_EQ(pool->freeBlocksNum(), initial_free + 1);
    EXPECT_TRUE(cache_->tree()->findNode({100}).empty());

    resources[0][0].device_blocks = {43};
    pool->incRef(43);
    cache_->insert({200}, resources, Tier::DEVICE);
    pool->freezeBlock(43);
    pool->decRef(43);
    const auto frozen_free    = pool->freeBlocksNum();
    const auto frozen_version = cache_->getKeySnapshot().version;
    BlockTreeCacheTestPeer::runMaintenanceForTest(*cache_);
    EXPECT_EQ(pool->freeBlocksNum(), frozen_free);
    EXPECT_EQ(cache_->getKeySnapshot().version, frozen_version);
    EXPECT_TRUE(pool->isFrozen(43));
    EXPECT_FALSE(cache_->tree()->findNode({200}).empty());
}

TEST_F(BlockTreeCacheTest, LastDeviceTierWaitsForDemandAfterCapacityRelease) {
    std::shared_ptr<BlockTreeCache> cache = std::move(cache_);
    const auto&                     pool  = cache->groupSets()[0]->devicePools()[0];
    pool->incRef(42, DeviceBlockRefType::REQUEST);
    pool->incRef(42, DeviceBlockRefType::REMOTE_CONNECTOR);
    pool->freezeBlock(43);
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    cache->insert({100}, resources, Tier::DEVICE);
    resources[0][0].device_blocks = {43};
    cache->insert({200}, resources, Tier::DEVICE);
    BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache, Tier::DEVICE, 0.99);
    BlockTreeCacheTestPeer::runMaintenanceForTest(*cache);
    EXPECT_FALSE(cache->tree()->findNode({100}).empty());

    pool->setCapacityChangeCallback(cache->capacityChangeCallback());
    pool->decRef(42, DeviceBlockRefType::REQUEST);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_FALSE(cache->tree()->findNode({100}).empty());
    EXPECT_TRUE(pool->isAllocated(42));

    pool->decRef(42, DeviceBlockRefType::REMOTE_CONNECTOR);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_TRUE(pool->isAllocated(42));
    EXPECT_EQ(cache->evictForGroup("group0", 1), 1);
    EXPECT_TRUE(cache->tree()->findNode({100}).empty());
    EXPECT_FALSE(pool->isAllocated(42));
    EXPECT_FALSE(cache->tree()->findNode({200}).empty());
    EXPECT_TRUE(pool->isAllocated(43));
    EXPECT_TRUE(pool->isFrozen(43));
    pool->setCapacityChangeCallback({});
}

TEST_F(BlockTreeCacheTest, ForceDropSkipsHeldLruCandidateUntilLastRequestReleasesIt) {
    const auto& pool = cache_->groupSets()[0]->devicePools()[0];
    pool->incRef(42);
    pool->incRef(42);
    std::vector<std::vector<GroupSetResource>> held(1, std::vector<GroupSetResource>(1));
    held[0][0].device_blocks = {42};
    cache_->insert({100}, held, Tier::DEVICE);
    std::vector<std::vector<GroupSetResource>> idle(1, std::vector<GroupSetResource>(1));
    idle[0][0].device_blocks = {43};
    cache_->insert({200}, idle, Tier::DEVICE);

    const size_t initial_free = pool->freeBlocksNum();
    EXPECT_EQ(cache_->evictForGroup("group0", 1), 1);
    EXPECT_EQ(pool->freeBlocksNum(), initial_free + 1);
    EXPECT_FALSE(pool->isAllocated(43));
    EXPECT_FALSE(cache_->tree()->findNode({100}).empty());
    EXPECT_TRUE(cache_->tree()->findNode({200}).empty());
    EXPECT_EQ(pool->refCount(42), 3u);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 1u);

    const auto version = cache_->getKeySnapshot().version;
    EXPECT_EQ(cache_->evictForGroup("group0", 1), 0);
    EXPECT_EQ(cache_->getKeySnapshot().version, version);
    pool->decRef(42);
    EXPECT_EQ(cache_->evictForGroup("group0", 1), 0);
    EXPECT_EQ(pool->refCount(42), 2u);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 1u);

    pool->decRef(42);
    EXPECT_EQ(cache_->evictForGroup("group0", 1), 1);
    EXPECT_FALSE(pool->isAllocated(42));
    EXPECT_EQ(pool->freeBlocksNum(), initial_free + 2);
    EXPECT_TRUE(cache_->tree()->findNode({100}).empty());
}

TEST_F(BlockTreeCacheTest, ForceDropSkipsDeviceBlockWithTreeOperationReference) {
    const auto&                                pool = cache_->groupSets()[0]->devicePools()[0];
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    cache_->insert({100}, resources, Tier::DEVICE);
    for (const BlockTreeRefType type : {BlockTreeRefType::LOAD, BlockTreeRefType::EVICT}) {
        pool->incTreeRef(42, type);
        const size_t initial_free = pool->freeBlocksNum();
        EXPECT_EQ(cache_->evictForGroup("group0", 1), 0);
        EXPECT_EQ(pool->freeBlocksNum(), initial_free);
        EXPECT_FALSE(cache_->tree()->findNode({100}).empty());
        EXPECT_EQ(cache_->getStats().device_heap_total_size, 1u);
        pool->decTreeRef(42, type);
    }
    EXPECT_EQ(cache_->evictForGroup("group0", 1), 1);
    EXPECT_FALSE(pool->isAllocated(42));

    resources[0][0].device_blocks = {43};
    cache_->insert({200}, resources, Tier::DEVICE);
    pool->freezeBlock(43);
    const size_t frozen_free = pool->freeBlocksNum();
    EXPECT_EQ(cache_->evictForGroup("group0", 1), 0);
    EXPECT_EQ(pool->freeBlocksNum(), frozen_free);
    EXPECT_TRUE(pool->isFrozen(43));
    EXPECT_FALSE(cache_->tree()->findNode({200}).empty());
}

TEST_F(BlockTreeCacheTest, ForceDropRequiresEveryDevicePoolMemberToBeReclaimable) {
    const auto pools = makeStructuralDevicePools(2, "force_drop_members");
    auto       full  = std::make_shared<FullGroupSet>(pools, nullptr, nullptr);
    initializeTestGroupSet(full, pools);
    auto cache = makeBlockTreeCacheForTest({full});
    ASSERT_NE(cache, nullptr);

    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    for (const auto& pool : pools) {
        resources[0][0].device_blocks.push_back(pool->malloc().value());
    }
    const auto blocks = resources[0][0].device_blocks;
    pools[1]->incRef(blocks[1]);
    cache->insert({100}, resources, Tier::DEVICE);
    const size_t initial_free = pools[0]->freeBlocksNum();

    // Even the unheld member's pool must not evict the joint cache entry.
    EXPECT_EQ(cache->evictForGroup(full->groupTags()[0], 1), 0);
    EXPECT_EQ(pools[0]->freeBlocksNum(), initial_free);
    EXPECT_EQ(pools[0]->refCount(blocks[0]), 1u);
    EXPECT_EQ(pools[1]->refCount(blocks[1]), 2u);
    EXPECT_EQ(cache->getStats().device_heap_total_size, 1u);

    pools[1]->decRef(blocks[1]);
    EXPECT_EQ(cache->evictForGroup(full->groupTags()[0], 1), 1);
    for (size_t i = 0; i < pools.size(); ++i) {
        EXPECT_FALSE(pools[i]->isAllocated(blocks[i]));
        EXPECT_EQ(pools[i]->freeBlocksNum(), initial_free + 1);
    }
}

TEST_F(BlockTreeCacheTest, FullForceDropKeepsRequestHeldCascadePhysicallyAlive) {
    const std::vector<DeviceBlockPoolPtr> pools = {makeStructuralDevicePool(0), makeStructuralDevicePool(1)};
    std::vector<GroupSetPtr>              groups;
    for (const auto& pool : pools) {
        groups.push_back(std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pool}, nullptr, nullptr));
    }
    initializeSingleMemberGroupSets(groups, pools);
    auto cache = makeBlockTreeCacheForTest(std::move(groups));
    ASSERT_NE(cache, nullptr);
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(2));
    resources[0][0].device_blocks = {42};
    resources[0][1].device_blocks = {42};
    pools[1]->incRef(42);
    cache->insert({100}, resources, Tier::DEVICE);

    const size_t initial_free = pools[0]->freeBlocksNum();
    EXPECT_EQ(cache->evictForGroup("group0", 1), 1);
    EXPECT_EQ(pools[0]->freeBlocksNum(), initial_free + 1);
    EXPECT_FALSE(pools[0]->isAllocated(42));
    EXPECT_TRUE(pools[1]->isAllocated(42));
    EXPECT_EQ(pools[1]->refCount(42), 1u);
    EXPECT_EQ(pools[1]->treeRefCount(42), 0u);
    EXPECT_TRUE(cache->tree()->findNode({100}).empty());

    pools[1]->decRef(42);
    EXPECT_EQ(cache->evictForGroup("group0", 1), 0);
    EXPECT_FALSE(pools[0]->isAllocated(42));
    EXPECT_FALSE(pools[1]->isAllocated(42));
    EXPECT_TRUE(cache->tree()->findNode({100}).empty());
}

TEST_F(BlockTreeCacheTest, ExtraReferencesDoNotChangeCandidateMembership) {
    const GroupSetPtr&        group_set = cache_->groupSets()[0];
    const DeviceBlockPoolPtr& pool      = group_set->devicePools()[0];
    pool->incRef(42);
    pool->incRef(43);

    std::vector<std::vector<GroupSetResource>> first_resources(1, std::vector<GroupSetResource>(1));
    first_resources[0][0].device_blocks = {42};
    cache_->insert({100}, first_resources, Tier::DEVICE);
    std::vector<std::vector<GroupSetResource>> second_resources(1, std::vector<GroupSetResource>(1));
    second_resources[0][0].device_blocks = {43};
    cache_->insert({200}, second_resources, Tier::DEVICE);
    ASSERT_EQ(cache_->getStats().device_heap_total_size, 2u);

    releaseDeviceBlocks(*cache_, pool, {42});
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 2u);
    EXPECT_EQ(pool->refCount(43), 2u);

    releaseDeviceBlocks(*cache_, pool, {43});
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 2u);
}

const CachePoolMetrics* findTreePoolSnapshot(const std::vector<CachePoolMetrics>& metrics_list,
                                             const std::string&                   pool_name,
                                             const std::string&                   stage) {
    const CachePoolMetrics* found = nullptr;
    for (const CachePoolMetrics& metrics_data : metrics_list) {
        if (metrics_data.pool_name != pool_name) {
            continue;
        }
        if (found != nullptr) {
            ADD_FAILURE() << "duplicate pool metrics_data: " << pool_name << " stage=" << stage;
            return nullptr;
        }
        found = &metrics_data;
    }
    if (found == nullptr) {
        ADD_FAILURE() << "missing pool metrics_data: " << pool_name << " stage=" << stage;
    }
    return found;
}

// pool_name and block_size_bytes are intentionally excluded: member pools keep separate
// identities, and a GroupSet does not require its members to own the same layer count.
void expectSameJointLifecycleMetrics(const CachePoolMetrics& expected,
                                     const CachePoolMetrics& actual,
                                     const std::string&      stage) {
    const std::string context = "pool=" + actual.pool_name + " stage=" + stage;
    EXPECT_EQ(actual.tier, expected.tier) << context;
    EXPECT_EQ(actual.total_blocks, expected.total_blocks) << context;
    EXPECT_EQ(actual.free_blocks, expected.free_blocks) << context;
    EXPECT_EQ(actual.used_blocks, expected.used_blocks) << context;
    EXPECT_EQ(actual.available_blocks, expected.available_blocks) << context;
    EXPECT_EQ(actual.active_blocks, expected.active_blocks) << context;
    EXPECT_EQ(actual.request_ref_blocks, expected.request_ref_blocks) << context;
    EXPECT_EQ(actual.block_cache_ref_blocks, expected.block_cache_ref_blocks) << context;
    EXPECT_EQ(actual.load_ref_blocks, expected.load_ref_blocks) << context;
    EXPECT_EQ(actual.eviction_ref_blocks, expected.eviction_ref_blocks) << context;
    EXPECT_EQ(actual.frozen_ref_blocks, expected.frozen_ref_blocks) << context;
}

TEST_F(BlockTreeCacheTest, MultiMemberPoolMetricsStayAlignedThroughJointEviction) {
    const std::vector<DeviceBlockPoolPtr> pools = makeStructuralDevicePools(3, "multi_member_metrics_pool");
    ASSERT_EQ(pools.size(), 3u);
    auto full = std::make_shared<FullGroupSet>(pools, nullptr, nullptr);
    initializeTestGroupSet(full, pools);
    std::vector<GroupSetPtr> groups = {full};
    auto                     cache  = makeBlockTreeCacheForTest(std::move(groups));
    ASSERT_NE(cache, nullptr);

    for (size_t left = 0; left < pools.size(); ++left) {
        for (size_t right = left + 1; right < pools.size(); ++right) {
            EXPECT_NE(pools[left]->poolName(), pools[right]->poolName());
        }
    }

    const std::vector<CachePoolMetrics> initial_metrics_list = cache->poolMetrics();
    ASSERT_EQ(initial_metrics_list.size(), pools.size());
    const size_t total_blocks = initial_metrics_list.front().total_blocks;
    ASSERT_GT(total_blocks, 0u);
    for (const CachePoolMetrics& metrics_data : initial_metrics_list) {
        ASSERT_EQ(metrics_data.tier, Tier::DEVICE);
        ASSERT_EQ(metrics_data.total_blocks, total_blocks);
        ASSERT_EQ(metrics_data.free_blocks, total_blocks);
    }

    struct JointStage {
        size_t used_blocks;
        size_t available_blocks;
        size_t request_ref_blocks;
        size_t block_cache_ref_blocks;
        size_t active_blocks;
    };
    auto expect_joint_stage = [&](const std::string& stage, const JointStage& expected) {
        const std::vector<CachePoolMetrics> metrics_list = cache->poolMetrics();
        ASSERT_EQ(metrics_list.size(), pools.size()) << stage;
        const CachePoolMetrics* first = nullptr;
        for (const DeviceBlockPoolPtr& pool : pools) {
            const CachePoolMetrics* metrics_data = findTreePoolSnapshot(metrics_list, pool->poolName(), stage);
            ASSERT_NE(metrics_data, nullptr) << pool->poolName() << " stage=" << stage;
            const std::string context = "pool=" + pool->poolName() + " stage=" + stage;
            EXPECT_EQ(metrics_data->tier, Tier::DEVICE) << context;
            EXPECT_EQ(metrics_data->total_blocks, total_blocks) << context;
            EXPECT_EQ(metrics_data->used_blocks, expected.used_blocks) << context;
            EXPECT_EQ(metrics_data->free_blocks, total_blocks - expected.used_blocks) << context;
            EXPECT_EQ(metrics_data->available_blocks, expected.available_blocks) << context;
            EXPECT_EQ(metrics_data->request_ref_blocks, expected.request_ref_blocks) << context;
            EXPECT_EQ(metrics_data->block_cache_ref_blocks, expected.block_cache_ref_blocks) << context;
            EXPECT_EQ(metrics_data->active_blocks, expected.active_blocks) << context;
            EXPECT_EQ(metrics_data->load_ref_blocks, 0u) << context;
            EXPECT_EQ(metrics_data->eviction_ref_blocks, 0u) << context;
            EXPECT_EQ(metrics_data->frozen_ref_blocks, 0u) << context;
            if (first == nullptr) {
                first = metrics_data;
            } else {
                expectSameJointLifecycleMetrics(*first, *metrics_data, stage);
            }
        }
    };

    std::vector<BlockIdxType> device_blocks;
    for (const DeviceBlockPoolPtr& pool : pools) {
        const BlockIdxType block = pool->malloc().value();
        pool->incRef(block);
        device_blocks.push_back(block);
    }

    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = device_blocks;
    cache->insert({100}, resources, Tier::DEVICE);

    // Stage A: insertion admits one GroupSet-level candidate even while the request still holds every member block.
    ASSERT_EQ(cache->getStats().tree_node_count, 1u);
    ASSERT_EQ(cache->getStats().device_heap_total_size, 1u);
    expect_joint_stage("tree_and_request_held",
                       JointStage{/*used_blocks=*/1,
                                  /*available_blocks=*/total_blocks - 1,
                                  /*request_ref_blocks=*/1,
                                  /*block_cache_ref_blocks=*/1,
                                  /*active_blocks=*/1});

    for (size_t member_group_id = 0; member_group_id < pools.size(); ++member_group_id) {
        pools[member_group_id]->decRef(device_blocks[member_group_id]);
    }

    // Stage B: releasing external references does not change candidate membership.
    EXPECT_EQ(cache->getStats().device_heap_total_size, 1u);
    expect_joint_stage("single_joint_candidate",
                       JointStage{/*used_blocks=*/1,
                                  /*available_blocks=*/total_blocks,
                                  /*request_ref_blocks=*/0,
                                  /*block_cache_ref_blocks=*/1,
                                  /*active_blocks=*/0});

    // Stage C: host/disk tiers are disabled and evictForGroup force-drops, so the joint eviction
    // completes synchronously without any transfer task.
    EXPECT_EQ(cache->evictForGroup(full->groupTags().front(), 1), 1);
    EXPECT_EQ(cache->getStats().tree_node_count, 0u);
    EXPECT_EQ(cache->getStats().device_heap_total_size, 0u);
    expect_joint_stage("after_joint_eviction",
                       JointStage{/*used_blocks=*/0,
                                  /*available_blocks=*/total_blocks,
                                  /*request_ref_blocks=*/0,
                                  /*block_cache_ref_blocks=*/0,
                                  /*active_blocks=*/0});
}

TEST_F(BlockTreeCacheTest, ConcurrentMatchInsertSameAndForkedPrefixes) {
    constexpr size_t kThreadCount = 6;
    constexpr size_t kIterations  = 200;

    std::mutex               start_mutex;
    std::condition_variable  start_cv;
    bool                     start{false};
    std::atomic<bool>        consistent{true};
    std::vector<std::thread> threads;
    threads.reserve(kThreadCount);

    for (size_t thread_id = 0; thread_id < kThreadCount; ++thread_id) {
        threads.emplace_back([&, thread_id]() {
            {
                std::unique_lock<std::mutex> lock(start_mutex);
                start_cv.wait(lock, [&] { return start; });
            }
            const CacheKeyType fork_key   = static_cast<CacheKeyType>(1000 + thread_id);
            const BlockIdxType fork_block = static_cast<BlockIdxType>(20 + thread_id);
            for (size_t iteration = 0; iteration < kIterations; ++iteration) {
                std::vector<std::vector<GroupSetResource>> same_resources(2, std::vector<GroupSetResource>(1));
                same_resources[0][0].device_blocks = {10};
                same_resources[1][0].device_blocks = {11};
                cache_->insert({100, 200}, same_resources, Tier::DEVICE);

                std::vector<std::vector<GroupSetResource>> fork_resources(2, std::vector<GroupSetResource>(1));
                fork_resources[0][0].device_blocks = {10};
                fork_resources[1][0].device_blocks = {fork_block};
                cache_->insert({100, fork_key}, fork_resources, Tier::DEVICE);

                for (const CacheKeysType& keys : {CacheKeysType{100, 200}, CacheKeysType{100, fork_key}}) {
                    BlockTreeMatchResult match = cache_->match(keys);
                    const auto blocks = cache_->matchedBlocksForGroup("group0", match.matched_device_resources);
                    if (match.matched_device_blocks != 2 || blocks.size() != 2 || blocks[0] != 10) {
                        consistent.store(false);
                    }
                    block_tree_cache_test::releaseRequestRefsForTest(*cache_, match.matched_device_resources);
                }
            }
        });
    }

    {
        std::lock_guard<std::mutex> lock(start_mutex);
        start = true;
        start_cv.notify_all();
    }
    for (auto& thread : threads) {
        thread.join();
    }

    EXPECT_TRUE(consistent.load());
    const CacheStats stats = cache_->getStats();
    EXPECT_EQ(stats.tree_node_count, kThreadCount + 2u);         // shared parent + same leaf + fork leaves
    EXPECT_EQ(stats.device_heap_total_size, kThreadCount + 1u);  // every leaf appears exactly once

    const auto& pool = cache_->groupSets()[0]->devicePools()[0];
    ASSERT_NE(pool, nullptr);
    EXPECT_EQ(pool->refCount(10), 1u);
    EXPECT_EQ(pool->refCount(11), 1u);
    for (size_t thread_id = 0; thread_id < kThreadCount; ++thread_id) {
        const CacheKeyType fork_key   = static_cast<CacheKeyType>(1000 + thread_id);
        const BlockIdxType fork_block = static_cast<BlockIdxType>(20 + thread_id);
        const auto         found      = cache_->tree()->findNode({100, fork_key});
        ASSERT_EQ(found.size(), 2u);
        EXPECT_EQ(found[0]->group_set_resources[0].device_blocks, (BlockIndicesType{10}));
        EXPECT_EQ(found[1]->group_set_resources[0].device_blocks, (BlockIndicesType{fork_block}));
        EXPECT_EQ(pool->refCount(fork_block), 1u);
    }

    // Final drop: drain leaves first, then the promoted shared parent, until
    // the tree is empty and every cache hold is released back to the pool.
    for (size_t attempt = 0; attempt < (kThreadCount + 2) * 2; ++attempt) {
        if (BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE) == 0) {
            break;
        }
        block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    }
    EXPECT_EQ(cache_->getStats().tree_node_count, 0u);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 0u);
    EXPECT_FALSE(pool->isAllocated(10));
    EXPECT_FALSE(pool->isAllocated(11));
    for (size_t thread_id = 0; thread_id < kThreadCount; ++thread_id) {
        EXPECT_FALSE(pool->isAllocated(static_cast<BlockIdxType>(20 + thread_id)));
    }
}

TEST(BlockTreeCacheFinalizationTest, CopyExceptionSettlesPendingReleasesBeforeTaskCompletion) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    FullSWAEnvironmentOptions options;
    options.path_length          = 1;
    options.usable_device_blocks = 4;
    options.usable_host_blocks   = 4;
    options.enable_disk          = false;
    auto environment             = FullSWAEnvironment::create(options);
    ASSERT_NE(environment, nullptr);
    ASSERT_NE(environment->cache, nullptr);

    auto barrier = std::make_shared<CallbackBarrier>();
    auto per_rank_transfer_engine =
        std::make_shared<ControlledPerRankBlockTransferEngine>(environment->groups, TransferCopyAction::Throw, barrier);
    BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*environment->cache, per_rank_transfer_engine);

    environment->insertRequestPath();
    environment->releaseRequestRefs();
    ASSERT_TRUE(environment->allResourcesAtTier(Tier::DEVICE));

    std::vector<BlockIdxType> source_blocks;
    std::vector<size_t>       source_free_before;
    std::vector<size_t>       source_refs_before;
    source_blocks.reserve(environment->device_pools.size());
    source_free_before.reserve(environment->device_pools.size());
    source_refs_before.reserve(environment->device_pools.size());
    for (size_t pool_id = 0; pool_id < environment->device_pools.size(); ++pool_id) {
        const auto blocks = environment->blocksForDevicePool(pool_id);
        ASSERT_EQ(blocks.size(), 1u);
        source_blocks.push_back(blocks.front());
        source_free_before.push_back(environment->device_pools[pool_id]->freeBlocksNum());
        source_refs_before.push_back(environment->device_pools[pool_id]->refCount(blocks.front()));
        ASSERT_EQ(source_refs_before.back(), 1u);
    }

    BlockTreeCacheTestPeer::setTierWatermarkForTest(*environment->cache, Tier::DEVICE, 0.01);
    BlockTreeCacheTestPeer::runMaintenanceForTest(*environment->cache);
    // Maintenance schedules one transfer per group set. Wait for all of
    // those asynchronous submissions before checking that another maintenance
    // pass adds none; the first arrival alone is not a stable baseline.
    const bool all_entered = barrier->waitUntilEnteredFor(environment->groups.size(), std::chrono::seconds(5));
    if (!all_entered) {
        BlockTreeCacheTestPeer::setTierWatermarkForTest(*environment->cache, Tier::DEVICE, 0.0);
        barrier->release();
    }
    ASSERT_TRUE(all_entered);

    EXPECT_GT(BlockTreeCacheTestPeer::pendingEvictionReleasesForTest(*environment->cache), 0u);
    const size_t submit_count = per_rank_transfer_engine->submittedBatchCount();
    EXPECT_EQ(submit_count, environment->groups.size());
    BlockTreeCacheTestPeer::runMaintenanceForTest(*environment->cache);
    EXPECT_EQ(per_rank_transfer_engine->submittedBatchCount(), submit_count);
    BlockTreeCacheTestPeer::setTierWatermarkForTest(*environment->cache, Tier::DEVICE, 0.0);
    barrier->release();
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*environment->cache);

    EXPECT_EQ(BlockTreeCacheTestPeer::pendingEvictionReleasesForTest(*environment->cache), 0u);
    EXPECT_TRUE(environment->allResourcesAtTier(Tier::DEVICE));
    for (size_t pool_id = 0; pool_id < environment->device_pools.size(); ++pool_id) {
        EXPECT_EQ(environment->device_pools[pool_id]->freeBlocksNum(), source_free_before[pool_id]);
        EXPECT_EQ(environment->device_pools[pool_id]->refCount(source_blocks[pool_id]), source_refs_before[pool_id]);
    }

    EXPECT_NO_THROW(environment->cache.reset());
}

TEST(BlockTreeCacheFinalizationTest, EvictionQueueRejectionSettlesPendingReleasesAndRestoresSource) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    FullSWAEnvironmentOptions options;
    options.path_length          = 1;
    options.usable_device_blocks = 4;
    options.usable_host_blocks   = 4;
    auto environment             = FullSWAEnvironment::create(options);
    ASSERT_NE(environment, nullptr);

    environment->insertRequestPath();
    environment->releaseRequestRefs();
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*environment->cache);
    ASSERT_TRUE(environment->allResourcesAtTier(Tier::DEVICE));
    BlockTreeCacheTestPeer::setTierWatermarkForTest(*environment->cache, Tier::DEVICE, 0.01);

    BlockTreeCacheTestPeer::ScopedQueueRejectionGuard rejection_guard(*environment->cache);
    ASSERT_TRUE(rejection_guard.armed());
    BlockTreeCacheTestPeer::runMaintenanceForTest(*environment->cache);

    EXPECT_EQ(BlockTreeCacheTestPeer::pendingEvictionReleasesForTest(*environment->cache), 0u);
    EXPECT_TRUE(environment->allResourcesAtTier(Tier::DEVICE));
    ASSERT_TRUE(rejection_guard.restore());
}

TEST_F(BlockTreeCacheTest, FullMatch_PreservesPathAndPoolOrder) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    constexpr size_t kUsableBlocks = 8;
    auto             pool0         = makeDevicePool({{64, 0}}, kUsableBlocks, "full_order_pool0");
    auto             pool1         = makeDevicePool({{64, 0}}, kUsableBlocks, "full_order_pool1");

    auto pool0_prefix = pool0->malloc(1);
    auto pool1_prefix = pool1->malloc(3);
    ASSERT_TRUE(pool0_prefix.has_value());
    ASSERT_TRUE(pool1_prefix.has_value());

    auto full = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pool0, pool1}, nullptr, nullptr);
    initializeTestGroupSet(full, {pool0, pool1});
    std::vector<GroupSetPtr> groups = {full};
    auto                     cache  = makeBlockTreeCacheForTest(std::move(groups));

    MultiNodeBlocks request_blocks = allocateDeviceBlocksForTest(*full, 2);
    ASSERT_EQ(request_blocks.size(), 2u);
    ASSERT_EQ(request_blocks[0].size(), 2u);
    ASSERT_EQ(request_blocks[1].size(), 2u);

    const BlockIdxType a_pool0 = request_blocks[0][0];
    const BlockIdxType a_pool1 = request_blocks[0][1];
    const BlockIdxType b_pool0 = request_blocks[1][0];
    const BlockIdxType b_pool1 = request_blocks[1][1];
    EXPECT_NE(a_pool0, a_pool1);
    EXPECT_NE(b_pool0, b_pool1);

    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {a_pool0, a_pool1};
    resources[1][0].device_blocks = {b_pool0, b_pool1};
    cache->insert({100, 200}, resources, Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*full, request_blocks);
    EXPECT_TRUE(pool0->isAllocated(a_pool0));
    EXPECT_TRUE(pool0->isAllocated(b_pool0));
    EXPECT_TRUE(pool1->isAllocated(a_pool1));
    EXPECT_TRUE(pool1->isAllocated(b_pool1));

    BlockTreeMatchResult result = cache->match({100, 200});
    EXPECT_EQ(result.matched_device_blocks, 2u);
    EXPECT_EQ(cache->matchedBlocksForGroup("group0", result.matched_device_resources),
              (BlockIndicesType{a_pool0, b_pool0}));
    EXPECT_EQ(cache->matchedBlocksForGroup("group1", result.matched_device_resources),
              (BlockIndicesType{a_pool1, b_pool1}));
    block_tree_cache_test::releaseRequestRefsForTest(*cache, result.matched_device_resources);

    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 2, Tier::DEVICE), 2);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_FALSE(pool0->isAllocated(a_pool0));
    EXPECT_FALSE(pool0->isAllocated(b_pool0));
    EXPECT_FALSE(pool1->isAllocated(a_pool1));
    EXPECT_FALSE(pool1->isAllocated(b_pool1));

    pool0->incRef(*pool0_prefix);
    pool0->decRef(*pool0_prefix);
    pool1->incRef(*pool1_prefix);
    pool1->decRef(*pool1_prefix);
    EXPECT_EQ(pool0->freeBlocksNum(), kUsableBlocks);
    EXPECT_EQ(pool1->freeBlocksNum(), kUsableBlocks);
}

TEST_F(BlockTreeCacheTest, DuplicateInsert_KeepsExistingResourceAndCallerOwnsLoser) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    constexpr size_t kUsableBlocks = 4;
    auto             pool          = makeDevicePool({{64, 0}}, kUsableBlocks, "duplicate_insert_pool");

    auto full = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pool}, nullptr, nullptr);
    initializeTestGroupSet(full, {pool});
    std::vector<GroupSetPtr> groups = {full};
    auto                     cache  = makeBlockTreeCacheForTest(std::move(groups));

    MultiNodeBlocks existing = allocateDeviceBlocksForTest(*full, 1);
    MultiNodeBlocks loser    = allocateDeviceBlocksForTest(*full, 1);
    ASSERT_EQ(existing.size(), 1u);
    ASSERT_EQ(loser.size(), 1u);
    ASSERT_EQ(existing[0].size(), 1u);
    ASSERT_EQ(loser[0].size(), 1u);
    const BlockIdxType existing_block = existing[0][0];
    const BlockIdxType loser_block    = loser[0][0];
    EXPECT_EQ(pool->refCount(existing_block), 1u);
    EXPECT_EQ(pool->refCount(loser_block), 1u);

    std::vector<std::vector<GroupSetResource>> first_resources(1, std::vector<GroupSetResource>(1));
    first_resources[0][0].device_blocks = existing[0];
    cache->insert({100}, first_resources, Tier::DEVICE);
    EXPECT_EQ(pool->refCount(existing_block), 2u);
    auto initial_find = cache->tree()->findNode({100});
    ASSERT_FALSE(initial_find.empty());
    block_tree_cache_test::releaseRequestRefsForTest(
        *cache, {makeMultiNodeResourceForTest(full->groupSetId(), Tier::DEVICE, {initial_find.back()}, existing)});
    EXPECT_EQ(pool->refCount(existing_block), 1u);

    std::vector<std::vector<GroupSetResource>> duplicate_resources(1, std::vector<GroupSetResource>(1));
    duplicate_resources[0][0].device_blocks = loser[0];
    cache->insert({100}, duplicate_resources, Tier::DEVICE);

    auto find = cache->tree()->findNode({100});
    ASSERT_FALSE(find.empty());
    EXPECT_EQ(cache->getStats().tree_node_count, 1u);
    EXPECT_EQ(find.back()->group_set_resources[0].device_blocks, (std::vector<BlockIdxType>{existing_block}));
    EXPECT_EQ(pool->refCount(existing_block), 1u);
    EXPECT_EQ(pool->refCount(loser_block), 1u);

    unreferenceDeviceBlocksForTest(*full, loser);
    EXPECT_FALSE(pool->isAllocated(loser_block));
    EXPECT_TRUE(pool->isAllocated(existing_block));

    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, Tier::DEVICE), 1);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_FALSE(pool->isAllocated(existing_block));
    EXPECT_EQ(pool->freeBlocksNum(), kUsableBlocks);
}

TEST_F(BlockTreeCacheTest, DuplicateInsert_FillsExistingEmptyGroupAndAddsOneCacheHold) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    constexpr size_t kUsableBlocks = 4;
    auto             pool          = makeDevicePool({{64, 0}}, kUsableBlocks, "existing_group_fill_pool");

    auto full = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pool}, nullptr, nullptr);
    initializeTestGroupSet(full, {pool});
    std::vector<GroupSetPtr> groups = {full};
    auto                     cache  = makeBlockTreeCacheForTest(std::move(groups));

    std::vector<std::vector<GroupSetResource>> empty_resources(1, std::vector<GroupSetResource>(1));
    empty_resources[0][0].device_blocks = {NULL_BLOCK_IDX};
    ASSERT_TRUE(insertGroupSetResources(*cache, {100}, empty_resources));
    TreeNode* existing_node = cache->tree()->root()->children.at(100);
    ASSERT_NE(existing_node, nullptr);

    MultiNodeBlocks request_blocks = allocateDeviceBlocksForTest(*full, 1);
    ASSERT_EQ(request_blocks.size(), 1u);
    ASSERT_EQ(request_blocks[0].size(), 1u);
    const BlockIdxType block = request_blocks[0][0];
    ASSERT_EQ(pool->refCount(block), 1u);

    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = request_blocks[0];
    cache->insert({100}, resources, Tier::DEVICE);

    EXPECT_EQ(cache->getStats().tree_node_count, 1u);
    EXPECT_EQ(existing_node->group_set_resources[0].device_blocks, request_blocks[0]);
    EXPECT_EQ(pool->refCount(block), 2u);

    block_tree_cache_test::releaseRequestRefsForTest(
        *cache, {makeMultiNodeResourceForTest(full->groupSetId(), Tier::DEVICE, {existing_node}, request_blocks)});
    EXPECT_EQ(pool->refCount(block), 1u);

    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, Tier::DEVICE), 1);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_FALSE(pool->isAllocated(block));
    EXPECT_EQ(cache->getStats().tree_node_count, 0u);
}

TEST_F(BlockTreeCacheTest, InsertFailsFastForPartialMultiPoolGroupWithoutAddingCacheHold) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    constexpr size_t kUsableBlocks = 4;
    auto             pool0         = makeDevicePool({{64, 0}}, kUsableBlocks, "partial_group_pool_0");
    auto             pool1         = makeDevicePool({{64, 0}}, kUsableBlocks, "partial_group_pool_1");

    auto full = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pool0, pool1}, nullptr, nullptr);
    initializeTestGroupSet(full, {pool0, pool1});
    std::vector<GroupSetPtr> groups = {full};
    auto                     cache  = makeBlockTreeCacheForTest(std::move(groups));

    MultiNodeBlocks request_blocks = allocateDeviceBlocksForTest(*full, 1);
    ASSERT_EQ(request_blocks.size(), 1u);
    ASSERT_EQ(request_blocks[0].size(), 2u);
    const BlockIdxType block0 = request_blocks[0][0];
    const BlockIdxType block1 = request_blocks[0][1];

    std::vector<std::vector<GroupSetResource>> partial_resources(1, std::vector<GroupSetResource>(1));
    partial_resources[0][0].device_blocks = {block0, NULL_BLOCK_IDX};
    EXPECT_THROW(cache->insert({100}, partial_resources, Tier::DEVICE), std::runtime_error);
    EXPECT_EQ(cache->tree()->size(), 0u);
    EXPECT_EQ(pool0->refCount(block0), 1u);
    EXPECT_EQ(pool1->refCount(block1), 1u);

    unreferenceDeviceBlocksForTest(*full, request_blocks);
    EXPECT_FALSE(pool0->isAllocated(block0));
    EXPECT_FALSE(pool1->isAllocated(block1));
}

TEST_F(BlockTreeCacheTest, InsertMatchDropRelease_RefcountLifecycle) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    constexpr size_t kUsableBlocks = 4;
    auto             pool          = makeDevicePool({{64, 0}}, kUsableBlocks, "refcount_lifecycle_pool");

    auto full = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pool}, nullptr, nullptr);
    initializeTestGroupSet(full, {pool});
    std::vector<GroupSetPtr> groups = {full};
    auto                     cache  = makeBlockTreeCacheForTest(std::move(groups));

    MultiNodeBlocks request_blocks = allocateDeviceBlocksForTest(*full, 1);
    ASSERT_EQ(request_blocks.size(), 1u);
    ASSERT_EQ(request_blocks[0].size(), 1u);
    const BlockIdxType block = request_blocks[0][0];
    EXPECT_EQ(pool->freeBlocksNum(), kUsableBlocks - 1);
    EXPECT_EQ(pool->refCount(block), 1u);

    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = request_blocks[0];
    cache->insert({100}, resources, Tier::DEVICE);
    EXPECT_EQ(pool->refCount(block), 2u);

    unreferenceDeviceBlocksForTest(*full, request_blocks);
    EXPECT_TRUE(pool->isAllocated(block));
    EXPECT_EQ(pool->refCount(block), 1u);

    BlockTreeMatchResult result = cache->match({100});
    EXPECT_EQ(result.matched_device_blocks, 1u);
    EXPECT_EQ(cache->matchedBlocksForGroup("group0", result.matched_device_resources), (BlockIndicesType{block}));
    ASSERT_EQ(result.matched_device_resources.size(), 1u);
    EXPECT_EQ(result.matched_device_resources[0].group_set_id, 0);
    EXPECT_EQ(result.matched_device_resources[0].tier, Tier::DEVICE);
    ASSERT_EQ(result.matched_device_resources[0].node_blocks.size(), 1u);
    EXPECT_EQ(result.matched_device_resources[0].node_blocks[0].second, (std::vector<BlockIdxType>{block}));
    EXPECT_EQ(pool->refCount(block), 2u);

    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, Tier::DEVICE), 0);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_TRUE(pool->isAllocated(block));
    EXPECT_EQ(pool->refCount(block), 2u);
    EXPECT_EQ(cache->getStats().tree_node_count, 1u);

    block_tree_cache_test::releaseRequestRefsForTest(*cache, result.matched_device_resources);
    result.matched_device_resources.clear();
    EXPECT_TRUE(pool->isAllocated(block));
    EXPECT_EQ(pool->refCount(block), 1u);
    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, Tier::DEVICE), 1);
    EXPECT_FALSE(pool->isAllocated(block));
    EXPECT_EQ(pool->freeBlocksNum(), kUsableBlocks);
    EXPECT_EQ(cache->getStats().tree_node_count, 0u);
}

TEST_F(BlockTreeCacheTest, SequentialDropDrainsChainWithoutHostBlocks) {
    auto full = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
    std::vector<GroupSetPtr> groups = {full};

    // No Host pool, Host disabled → direct release on drop.
    BlockTreeCacheConfig seq_cfg;
    seq_cfg.task_pool_size      = 2;
    seq_cfg.enable_device_cache = true;
    seq_cfg.enable_host_cache   = false;

    std::unique_ptr<BlockTreeCache> ce_cache = makeBlockTreeCacheForTest(std::move(groups), std::move(seq_cfg));

    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    resources[1][0].device_blocks = {43};
    resources[2][0].device_blocks = {44};
    ce_cache->insert({100, 200, 300}, resources, Tier::DEVICE);

    // Drop all 3 nodes sequentially (synchronous direct release)
    for (int i = 0; i < 3; ++i) {
        int dropped = BlockTreeCacheTestPeer::dropBlocksForTest(*ce_cache, 1, Tier::DEVICE);
        EXPECT_EQ(dropped, 1) << "Drop " << i << " should succeed";
        block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*ce_cache);
    }

    EXPECT_EQ(ce_cache->getStats().tree_node_count, 0u);
}

TEST_F(BlockTreeCacheTest, HostDisabledDirectRelease) {
    auto host_pool = makeHostPool(256, 4);

    auto full = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
    std::vector<GroupSetPtr> groups = {full};

    // Host disabled (default): Device drop → direct release.
    std::unique_ptr<BlockTreeCache> cache =
        makeBlockTreeCacheForTest(std::move(groups), BlockTreeCacheConfig{.task_pool_size = 2});

    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    cache->insert({100}, resources, Tier::DEVICE);

    BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);

    // No host block allocated (Host disabled → direct release)
    EXPECT_EQ(host_pool->freeBlocksNum(), 4u);
    // Node deleted (direct release, no host data to keep it alive)
    EXPECT_EQ(cache->getStats().tree_node_count, 0u);
}

TEST_F(BlockTreeCacheTest, TierEnableQueries) {
    auto host_pool = makeHostPool(1, 2);
    auto disk_pool = makeDiskPool(1, 2, std::make_unique<MemoryDiskBlockIO>());

    auto device_pools = makeStructuralDevicePools(1, "tier_enable_queries");
    auto full         = std::make_shared<FullGroupSet>(device_pools, host_pool, disk_pool);
    initializeTestGroupSet(full, device_pools);
    std::vector<GroupSetPtr> groups = {full};

    BlockTreeCacheConfig cfg;
    cfg.enable_device_cache = true;
    cfg.enable_host_cache   = true;
    cfg.enable_disk_cache   = true;
    cfg.enable_remote_cache = true;

    std::unique_ptr<BlockTreeCache> cache = makeBlockTreeCacheForTest(std::move(groups), std::move(cfg));

    EXPECT_TRUE(cache->isDeviceCacheEnabled());
    EXPECT_TRUE(cache->isHostCacheEnabled());
    EXPECT_TRUE(cache->isDiskCacheEnabled());
    EXPECT_TRUE(cache->isRemoteCacheEnabled());
}

TEST_F(BlockTreeCacheTest, NodeDeletedWhenAllGroupsEmpty) {

    auto full = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);

    std::vector<GroupSetPtr>        groups = {full};
    std::unique_ptr<BlockTreeCache> cache  = makeBlockTreeCacheForTest(std::move(groups));

    // Insert
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    cache->insert({100}, resources, Tier::DEVICE);

    EXPECT_EQ(cache->getStats().tree_node_count, 1u);

    // Drop device data.
    BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);

    // Node should be deleted: group empty
    EXPECT_EQ(cache->getStats().tree_node_count, 0u);
}

TEST_F(BlockTreeCacheTest, MatchCollectsBlocksSelectedByGroupPolicy) {

    std::shared_ptr<FullGroupSet> full = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
    std::shared_ptr<LinearGroupSet> linear = std::make_shared<LinearGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
    std::shared_ptr<SWAGroupSet> swa = std::make_shared<SWAGroupSet>(
        128, 64, std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);

    std::vector<GroupSetPtr>        group_sets = {full, linear, swa};
    std::unique_ptr<BlockTreeCache> cache      = makeBlockTreeCacheForTest(std::move(group_sets));

    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(3));
    for (size_t i = 0; i < resources.size(); ++i) {
        resources[i][0].device_blocks = {static_cast<BlockIdxType>(10 + i)};
        resources[i][1].device_blocks = {static_cast<BlockIdxType>(20 + i)};
        resources[i][2].device_blocks = {static_cast<BlockIdxType>(30 + i)};
    }
    cache->insert({100, 200, 300}, resources, Tier::DEVICE);

    BlockTreeMatchResult result = cache->match({100, 200, 300});
    EXPECT_EQ(result.matched_device_blocks, 3u);
    EXPECT_EQ(cache->matchedBlocksForGroup("group0", result.matched_device_resources), (BlockIndicesType{10, 11, 12}));
    EXPECT_EQ(cache->matchedBlocksForGroup("group1", result.matched_device_resources), (BlockIndicesType{22}));
    EXPECT_EQ(cache->matchedBlocksForGroup("group2", result.matched_device_resources), (BlockIndicesType{31, 32}));
    block_tree_cache_test::releaseRequestRefsForTest(*cache, result.matched_device_resources);
}

TEST_F(BlockTreeCacheTest, MatchKeepsAggregatedDevicePoolsSeparate) {
    std::vector<DeviceBlockPoolPtr> device_pools = makeStructuralDevicePools(2, "aggregated_device_pool");
    std::shared_ptr<FullGroupSet>   full         = std::make_shared<FullGroupSet>(device_pools, nullptr, nullptr);
    auto                            pool0_prefix = device_pools[0]->malloc(1);
    auto                            pool1_prefix = device_pools[1]->malloc(3);
    ASSERT_TRUE(pool0_prefix.has_value());
    ASSERT_TRUE(pool1_prefix.has_value());
    initializeTestGroupSet(full, device_pools);

    std::vector<GroupSetPtr> group_sets = {full};
    auto                     cache      = makeBlockTreeCacheForTest(std::move(group_sets));
    ASSERT_NE(cache, nullptr);

    MultiNodeBlocks request_holder = allocateDeviceBlocksForTest(*full, 2);
    ASSERT_EQ(request_holder.size(), 2u);
    ASSERT_EQ(request_holder[0].size(), 2u);
    ASSERT_EQ(request_holder[1].size(), 2u);
    const BlockIndicesType group0_blocks = {request_holder[0][0], request_holder[1][0]};
    const BlockIndicesType group1_blocks = {request_holder[0][1], request_holder[1][1]};
    EXPECT_NE(group0_blocks, group1_blocks);

    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = request_holder[0];
    resources[1][0].device_blocks = request_holder[1];
    cache->insert({100, 200}, resources, Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*full, request_holder);
    device_pools[0]->incRef(*pool0_prefix);
    device_pools[0]->decRef(*pool0_prefix);
    device_pools[1]->incRef(*pool1_prefix);
    device_pools[1]->decRef(*pool1_prefix);

    BlockTreeMatchResult result = cache->match({100, 200});
    EXPECT_EQ(result.matched_device_blocks, 2u);
    EXPECT_EQ(cache->matchedBlocksForGroup("group0", result.matched_device_resources), group0_blocks);
    EXPECT_EQ(cache->matchedBlocksForGroup("group1", result.matched_device_resources), group1_blocks);
    block_tree_cache_test::releaseRequestRefsForTest(*cache, result.matched_device_resources);
}

TEST_F(BlockTreeCacheTest, ReorderedMembershipMapsBlocksByGroupId) {
    auto policy                = defaultCacheGroupPolicy(CacheGroupType::FULL);
    policy.enable_prefix_reuse = true;
    auto topology =
        block_transfer_engine_test::makeTestTopology({block_transfer_engine_test::makeTestGroupBase(policy, {0}, 1),
                                                      block_transfer_engine_test::makeTestGroupBase(policy, {0}, 1)});
    auto device_pools = makeStructuralDevicePools(2, "reordered_membership");
    auto full         = std::make_shared<FullGroupSet>(device_pools, nullptr, nullptr);
    full->initialize(0, topology, {"group1", "group0"}, {}, 0);

    std::vector<GroupSetPtr> group_sets = {full};
    auto                     cache      = makeBlockTreeCacheForTest(std::move(group_sets));
    ASSERT_NE(cache, nullptr);

    MultiNodeBlocks request_holder = allocateDeviceBlocksForTest(*full, 2);
    ASSERT_EQ(request_holder.size(), 2u);
    const BlockIndicesType                     group1_blocks = {request_holder[0][0], request_holder[1][0]};
    const BlockIndicesType                     group0_blocks = {request_holder[0][1], request_holder[1][1]};
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = request_holder[0];
    resources[1][0].device_blocks = request_holder[1];
    cache->insert({100, 200}, resources, Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*full, request_holder);

    BlockTreeMatchResult result = cache->match({100, 200});
    EXPECT_EQ(result.matched_device_blocks, 2u);
    EXPECT_EQ(cache->matchedBlocksForGroup("group0", result.matched_device_resources), group0_blocks);
    EXPECT_EQ(cache->matchedBlocksForGroup("group1", result.matched_device_resources), group1_blocks);
    block_tree_cache_test::releaseRequestRefsForTest(*cache, result.matched_device_resources);
}

TEST_F(BlockTreeCacheTest, MatchRequiresSWAWindowAfterGap) {

    std::shared_ptr<FullGroupSet> full = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);

    std::shared_ptr<SWAGroupSet> swa = std::make_shared<SWAGroupSet>(
        128, 64, std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);

    std::vector<GroupSetPtr>        groups = {full, swa};
    std::unique_ptr<BlockTreeCache> cache  = makeBlockTreeCacheForTest(std::move(groups));

    std::vector<std::vector<GroupSetResource>> resources(4, std::vector<GroupSetResource>(2));
    resources[0][0].device_blocks = {10};
    resources[1][0].device_blocks = {11};
    resources[2][0].device_blocks = {12};
    resources[3][0].device_blocks = {13};
    resources[0][1].device_blocks = {20};
    resources[2][1].device_blocks = {22};
    resources[3][1].device_blocks = {23};

    ASSERT_TRUE(insertGroupSetResources(*cache, {100, 200, 300, 400}, resources));

    BlockTreeMatchResult partial = cache->match({100, 200, 300});
    EXPECT_EQ(partial.matched_device_blocks, 1u);
    block_tree_cache_test::releaseRequestRefsForTest(*cache, partial.matched_device_resources);

    BlockTreeMatchResult restored = cache->match({100, 200, 300, 400});
    EXPECT_EQ(restored.matched_device_blocks, 4u);
    block_tree_cache_test::releaseRequestRefsForTest(*cache, restored.matched_device_resources);
}

TEST_F(BlockTreeCacheTest, ParentBecomesDeviceLeafAfterChildDrop) {
    auto full = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
    std::vector<GroupSetPtr> groups = {full};

    std::unique_ptr<BlockTreeCache> cache = makeBlockTreeCacheForTest(std::move(groups));

    // Insert: root -> A -> B -> C
    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    resources[1][0].device_blocks = {43};
    resources[2][0].device_blocks = {44};
    cache->insert({100, 200, 300}, resources, Tier::DEVICE);

    // Initially only C (leaf) is in heap
    EXPECT_EQ(cache->getStats().device_heap_total_size, 1u);

    // Drop C -> B becomes DeviceLeaf -> enters heap.
    BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_EQ(cache->getStats().device_heap_total_size, 1u);

    // Drop B -> A becomes DeviceLeaf -> enters heap.
    BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_EQ(cache->getStats().device_heap_total_size, 1u);
}

TEST_F(BlockTreeCacheTest, LoadOnlyReloadsSWAWindow) {
    auto host_pool = makeHostPool(1, 4);
    ASSERT_NE(host_pool, nullptr);
    const auto host_blocks = host_pool->malloc(4);
    ASSERT_TRUE(host_blocks.has_value());
    host_pool->incTreeRef(*host_blocks, BlockTreeRefType::CACHE);

    std::shared_ptr<FullGroupSet> full = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);

    std::shared_ptr<SWAGroupSet> swa = std::make_shared<SWAGroupSet>(
        128,
        64,
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)},
        host_pool,
        nullptr);

    std::vector<GroupSetPtr>        groups = {full, swa};
    std::unique_ptr<BlockTreeCache> cache  = makeBlockTreeCacheForTest(std::move(groups));

    std::vector<std::vector<GroupSetResource>> resources(4, std::vector<GroupSetResource>(2));
    for (size_t i = 0; i < resources.size(); ++i) {
        resources[i][0].device_blocks = {static_cast<BlockIdxType>(10 + i)};
        resources[i][1].host_block    = (*host_blocks)[i];
    }

    ASSERT_TRUE(insertGroupSetResources(*cache, {100, 200, 300, 400}, resources));

    BlockTreeMatchResult result = cache->match({100, 200, 300, 400});
    EXPECT_EQ(result.matched_device_blocks, 0u);
    EXPECT_TRUE(result.matched_device_resources.empty());
    std::shared_ptr<LoadAsyncContext> load_context = takeLoadContext(result);
    ASSERT_NE(load_context, nullptr);
    EXPECT_EQ(load_context->matchedBlocks(), 4u);
    const std::vector<TransferDescriptor>& load_descs = load_context->loadDescs();
    ASSERT_EQ(load_descs.size(), 6u);
    const std::function<size_t(size_t, Tier, size_t, BlockIdxType)> count_exact_desc =
        [&load_descs](size_t group_set_id, Tier source_tier, size_t path_index, BlockIdxType source_block) {
            size_t count = 0;
            for (size_t desc_index = 0; desc_index < load_descs.size(); ++desc_index) {
                count += load_descs[desc_index].group_set_id == group_set_id
                         && load_descs[desc_index].source_tier == source_tier
                         && load_descs[desc_index].path_index == path_index
                         && load_descs[desc_index].source_blocks == std::vector<BlockIdxType>{source_block};
            }
            return count;
        };
    for (size_t path_index = 0; path_index < 4; ++path_index) {
        EXPECT_EQ(
            count_exact_desc(/*group_id=*/0, Tier::DEVICE, path_index, static_cast<BlockIdxType>(10 + path_index)), 1);
    }
    for (size_t path_index = 2; path_index < 4; ++path_index) {
        EXPECT_EQ(count_exact_desc(/*group_id=*/1, Tier::HOST, path_index, (*host_blocks)[path_index]), 1);
    }
}

TEST_F(BlockTreeCacheTest, LoadPlanningIgnoresBusySwaResourceOutsideTrailingWindow) {
    for (GroupSetTransferState state : {GroupSetTransferState::EVICTING, GroupSetTransferState::LOAD_PENDING}) {
        auto host_pool = makeHostPool(1, 4);
        ASSERT_NE(host_pool, nullptr);
        const auto host_blocks = host_pool->malloc(4);
        ASSERT_TRUE(host_blocks.has_value());
        auto full = std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
        auto swa = std::make_shared<SWAGroupSet>(
            2,
            1,
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)},
            host_pool,
            nullptr);
        std::vector<GroupSetPtr>        groups = {full, swa};
        std::unique_ptr<BlockTreeCache> cache  = makeBlockTreeCacheForTest(std::move(groups));
        ASSERT_NE(cache, nullptr);

        std::vector<std::vector<GroupSetResource>> resources(4, std::vector<GroupSetResource>(2));
        for (size_t i = 0; i < resources.size(); ++i) {
            resources[i][0].device_blocks = {static_cast<BlockIdxType>(10 + i)};
            resources[i][1].host_block    = (*host_blocks)[i];
        }
        if (state == GroupSetTransferState::EVICTING) {
            resources[1][1].host_block    = NULL_BLOCK_IDX;
            resources[1][1].device_blocks = {21};
        }
        BlockIdList cached_host_blocks = *host_blocks;
        if (state == GroupSetTransferState::EVICTING) {
            cached_host_blocks.erase(cached_host_blocks.begin() + 1);
        }
        host_pool->incTreeRef(cached_host_blocks, BlockTreeRefType::CACHE);
        ASSERT_TRUE(insertGroupSetResources(*cache, {100, 200, 300, 400}, resources));

        const std::vector<TreeNode*> path = cache->tree()->findNode({100, 200, 300, 400});
        ASSERT_EQ(path.size(), 4u);
        path[1]->group_set_resources[1].transfer_state = state;

        BlockTreeMatchResult result                    = cache->match({100, 200, 300, 400});
        path[1]->group_set_resources[1].transfer_state = GroupSetTransferState::IDLE;
        EXPECT_EQ(result.matched_device_blocks, 0u);
        EXPECT_TRUE(result.matched_device_resources.empty());
        std::shared_ptr<LoadAsyncContext> load_context = takeLoadContext(result);
        ASSERT_NE(load_context, nullptr);
        EXPECT_EQ(load_context->matchedBlocks(), 4u);
        const std::vector<TransferDescriptor>& load_descs = load_context->loadDescs();
        ASSERT_EQ(load_descs.size(), 6u);

        size_t swa_desc_count = 0;
        for (size_t desc_index = 0; desc_index < load_descs.size(); ++desc_index) {
            if (load_descs[desc_index].group_set_id != 1) {
                continue;
            }
            ++swa_desc_count;
            EXPECT_GE(load_descs[desc_index].path_index, 2u);
            EXPECT_EQ(load_descs[desc_index].source_tier, Tier::HOST);
        }
        EXPECT_EQ(swa_desc_count, 2u);

        load_context.reset();
    }
}

TEST_F(BlockTreeCacheTest, LoadDetectsHostData) {
    auto host_pool = makeHostPool(1, 1);
    ASSERT_NE(host_pool, nullptr);
    auto full = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, host_pool, nullptr);
    std::vector<GroupSetPtr> groups = {full};

    std::unique_ptr<BlockTreeCache> cache = makeBlockTreeCacheForTest(std::move(groups));

    // Insert a node and manually set host data (simulating prior eviction).
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    cache->insert({100}, resources, Tier::DEVICE);

    BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);

    std::vector<std::vector<GroupSetResource>> resources2(1, std::vector<GroupSetResource>(1));
    resources2[0][0].device_blocks = {55};
    cache->insert({200}, resources2, Tier::DEVICE);

    // Manually set host_block and clear device_blocks to simulate a evicted state.
    auto find = cache->tree()->findNode({200});
    ASSERT_FALSE(find.empty());
    GroupSetResource& resource = find.back()->group_set_resources[0];
    resource.host_block        = full->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_NE(resource.host_block, NULL_BLOCK_IDX);
    const auto device_blocks = resource.getBlocks(Tier::DEVICE);
    ASSERT_EQ(device_blocks, (BlockIndicesType{55}));
    const MultiNodeResource device_resource{full->groupSetId(), Tier::DEVICE, {{find.back(), device_blocks}}};
    resource.evictFromTier(Tier::DEVICE);
    full->unreferenceBlocks(device_resource, BlockTreeRefType::CACHE);

    const BlockIdxType host_block = resource.host_block;
    EXPECT_EQ(host_pool->treeRefCount(host_block), 1u);

    BlockTreeMatchResult result = cache->match({200});
    EXPECT_EQ(result.matched_device_blocks, 0u);
    EXPECT_TRUE(result.matched_device_resources.empty());
    std::shared_ptr<LoadAsyncContext> load_context = takeLoadContext(result);
    ASSERT_NE(load_context, nullptr);
    EXPECT_EQ(load_context->matchedBlocks(), 1u);
    ASSERT_EQ(load_context->loadDescs().size(), 1u);
    EXPECT_EQ(load_context->loadDescs()[0].group_set_id, 0u);
    EXPECT_EQ(load_context->loadDescs()[0].path_index, 0u);
    EXPECT_EQ(load_context->loadDescs()[0].source_tier, Tier::HOST);
    EXPECT_EQ(load_context->loadDescs()[0].source_blocks, (BlockIndicesType{host_block}));
    EXPECT_EQ(resource.transfer_state, GroupSetTransferState::LOAD_PENDING);
    EXPECT_EQ(host_pool->treeRefCount(host_block), 2u);

    load_context.reset();
    EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(host_pool->treeRefCount(host_block), 1u);
}

static std::unique_ptr<BlockTreeCache> makeHostOnlyLoadCache(std::vector<DeviceBlockPoolPtr> device_pools = {}) {
    if (device_pools.empty()) {
        device_pools.push_back(makeDevicePool({{1, 0}}, 1, "load_context_abort"));
    }
    for (const DeviceBlockPoolPtr& device_pool : device_pools) {
        RTP_LLM_CHECK(device_pool != nullptr);
    }
    std::shared_ptr<HostBlockPool> host_pool = makeHostPool(/*payload_bytes=*/device_pools.size(), /*usable_count=*/1);
    RTP_LLM_CHECK(host_pool != nullptr);

    std::shared_ptr<FullGroupSet> full = std::make_shared<FullGroupSet>(device_pools, host_pool, nullptr);
    initializeTestGroupSet(full, device_pools);
    std::vector<GroupSetPtr> groups = {full};

    BlockTreeCacheConfig config;
    config.enable_host_cache              = true;
    std::unique_ptr<BlockTreeCache> cache = makeBlockTreeCacheForTest(std::move(groups), std::move(config));
    RTP_LLM_CHECK(cache != nullptr);

    MultiNodeBlocks request_holder = allocateDeviceBlocksForTest(*full, 1);
    RTP_LLM_CHECK(request_holder.size() == 1);
    RTP_LLM_CHECK(request_holder[0].size() == device_pools.size());
    const std::vector<BlockIdxType> device_blocks = request_holder[0];

    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = device_blocks;
    cache->insert({200}, resources, Tier::DEVICE);
    unreferenceDeviceBlocksForTest(*full, request_holder);

    auto find = cache->tree()->findNode({200});
    RTP_LLM_CHECK(!find.empty());
    GroupSetResource& resource = find.back()->group_set_resources[0];
    resource.host_block        = full->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
    RTP_LLM_CHECK(resource.host_block != NULL_BLOCK_IDX);
    RTP_LLM_CHECK(resource.getBlocks(Tier::DEVICE) == device_blocks);
    const MultiNodeResource device_resource{full->groupSetId(), Tier::DEVICE, {{find.back(), device_blocks}}};
    resource.evictFromTier(Tier::DEVICE);
    full->unreferenceBlocks(device_resource, BlockTreeRefType::CACHE);
    return cache;
}

TEST_F(BlockTreeCacheTest, QueryContextSurvivesMatchAndLocalLoadTaskConstruction) {
    auto cache  = makeHostOnlyLoadCache();
    auto result = cache->match({200}, {}, false, 73);
    auto load   = takeLoadContext(result);
    ASSERT_NE(load, nullptr);
    EXPECT_EQ(load->requestId(), 73);
    auto task = LoadTask::create(load, 1000, 1000);
    EXPECT_EQ(task->host_to_device_task.requestId(), 73);
    EXPECT_EQ(task->disk_to_device_task.requestId(), 73);
    EXPECT_TRUE(load->abortPending());
}

TEST_F(BlockTreeCacheTest, PendingLoadContextAllowsNonOwnerSecondMatch) {
    std::unique_ptr<BlockTreeCache> cache = makeHostOnlyLoadCache();
    ASSERT_NE(cache, nullptr);

    const GroupSetPtr& group       = cache->groupSets().front();
    const auto         host_pool   = group->hostPool();
    const auto         source_path = cache->tree()->findNode({200});
    ASSERT_FALSE(source_path.empty());
    TreeNode*          source_node  = source_path.back();
    const BlockIdxType source_block = source_node->group_set_resources[0].host_block;
    ASSERT_NE(source_block, NULL_BLOCK_IDX);

    BlockTreeMatchResult              first_match   = cache->match({200});
    std::shared_ptr<LoadAsyncContext> first_context = takeLoadContext(first_match);
    ASSERT_NE(first_context, nullptr);
    EXPECT_EQ(source_node->group_set_resources[0].transfer_state, GroupSetTransferState::LOAD_PENDING);
    EXPECT_EQ(host_pool->treeRefCount(source_block), 2u);

    BlockTreeMatchResult second_match = cache->match({200});
    EXPECT_EQ(second_match.matched_device_blocks, 0u);
    ASSERT_NE(second_match.async_context, nullptr);
    EXPECT_EQ(second_match.async_context->loadDescs().front().node, source_node);
    EXPECT_FALSE(second_match.async_context->loadDescs().front().initial_owner);
    EXPECT_EQ(host_pool->treeRefCount(source_block), 3u);

    first_context.reset();
    EXPECT_EQ(source_node->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(host_pool->treeRefCount(source_block), 2u);
    second_match.async_context.reset();
    EXPECT_EQ(host_pool->treeRefCount(source_block), 1u);
}

TEST_F(BlockTreeCacheTest, LoadPreparedPrefixFailureRollsBackAllSourceAndTargetHolders) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    DeviceBlockPoolPtr first_device_pool  = makeDevicePool({{1, 0}}, 1, "load_prepared_prefix_first");
    DeviceBlockPoolPtr second_device_pool = makeDevicePool({{1, 0}}, 1, "load_prepared_prefix_second");
    ASSERT_NE(first_device_pool, nullptr);
    ASSERT_NE(second_device_pool, nullptr);

    std::shared_ptr<HostBlockPool> first_host_pool  = makeHostPool(1, 2);
    std::shared_ptr<HostBlockPool> second_host_pool = makeHostPool(1, 2);
    ASSERT_NE(first_host_pool, nullptr);
    ASSERT_NE(second_host_pool, nullptr);

    auto first_group =
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{first_device_pool}, first_host_pool, nullptr);
    auto second_group =
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{second_device_pool}, second_host_pool, nullptr);
    initializeSingleMemberGroupSets({first_group, second_group}, {first_device_pool, second_device_pool});

    BlockTreeCacheConfig config;
    config.enable_host_cache                   = true;
    std::vector<GroupSetPtr>        group_sets = {first_group, second_group};
    std::unique_ptr<BlockTreeCache> cache      = makeBlockTreeCacheForTest(std::move(group_sets), std::move(config));
    ASSERT_NE(cache, nullptr);

    auto per_rank_transfer_engine =
        std::make_shared<ScriptedPerRankBlockTransferEngine>(cache->groupSets(), true, cache->isDiskCacheEnabled());
    BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, per_rank_transfer_engine);

    const BlockIdxType first_source  = first_group->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
    const BlockIdxType second_source = second_group->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_NE(first_source, NULL_BLOCK_IDX);
    ASSERT_NE(second_source, NULL_BLOCK_IDX);
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(2));
    resources[0][0].host_block = first_source;
    resources[0][1].host_block = second_source;
    const BlockTreeInsertResult insert_result =
        cache->tree()->insertNode({100}, resources, /*collect_path=*/false, /*is_resident=*/false);
    ASSERT_EQ(insert_result.inserted_nodes.size(), 1u);
    releaseLowerTierSeedRefs(cache->groupSets(), resources);

    BlockTreeMatchResult              result       = cache->match({100});
    std::shared_ptr<LoadAsyncContext> load_context = takeLoadContext(result);
    ASSERT_NE(load_context, nullptr);
    const std::vector<TransferDescriptor>& load_descs = load_context->loadDescs();
    ASSERT_EQ(load_descs.size(), 2u);
    ASSERT_EQ(load_descs[0].group_set_id, 0);
    ASSERT_EQ(load_descs[1].group_set_id, 1);
    EXPECT_EQ(first_host_pool->treeRefCount(first_source), 2u);
    EXPECT_EQ(second_host_pool->treeRefCount(second_source), 2u);

    // The duplicate constructs an operation but cannot publish it because the first
    // descriptor already moved the resource to LOADING. Rollback must release both
    // operations and the untouched trailing descriptor's source hold.
    TransferDescriptor                        duplicate_first_desc = load_descs.front();
    std::vector<TransferDescriptor>::iterator inserted_desc =
        load_context->load_descs_.insert(load_context->load_descs_.begin() + 1, std::move(duplicate_first_desc));
    ASSERT_EQ(inserted_desc, load_context->load_descs_.begin() + 1);
    std::vector<bool>::iterator inserted_joined =
        load_context->joined_load_.insert(load_context->joined_load_.begin() + 1, false);
    ASSERT_EQ(inserted_joined, load_context->joined_load_.begin() + 1);
    load_context->load_operations_.insert(load_context->load_operations_.begin() + 1, nullptr);
    load_context->new_load_indices_ = {0, 1, 2};
    first_group->referenceBlocks(MultiNodeResource{0, Tier::HOST, {{load_descs.front().node, {first_source}}}},
                                 BlockTreeRefType::LOAD);
    ASSERT_EQ(load_descs.size(), 3u);
    EXPECT_EQ(first_host_pool->treeRefCount(first_source), 3u);
    EXPECT_EQ(second_host_pool->treeRefCount(second_source), 2u);

    const BlockIdList first_request_targets  = first_device_pool->malloc(1).value();
    const BlockIdList second_request_targets = second_device_pool->malloc(1).value();
    ASSERT_EQ(first_request_targets.size(), 1u);
    ASSERT_EQ(second_request_targets.size(), 1u);
    first_device_pool->incRef(first_request_targets);
    second_device_pool->incRef(second_request_targets);
    const BlockIdxType first_target  = first_request_targets.front();
    const BlockIdxType second_target = second_request_targets.front();
    load_context->setTargetBlocks(0, {first_target});
    load_context->setTargetBlocks(1, {first_target});
    load_context->setTargetBlocks(2, {second_target});

    const size_t first_refs_before  = first_device_pool->refCount(first_target);
    const size_t second_refs_before = second_device_pool->refCount(second_target);
    ASSERT_EQ(first_refs_before, 1u);
    ASSERT_EQ(second_refs_before, 1u);
    ASSERT_TRUE(first_device_pool->isAllocated(first_target));
    ASSERT_TRUE(second_device_pool->isAllocated(second_target));

    EXPECT_FALSE(load_context->commit());
    EXPECT_EQ(per_rank_transfer_engine->submittedBatchCount(), 0u);
    ASSERT_NE(load_context->loadOperations()[0], nullptr);
    EXPECT_TRUE(load_context->loadOperations()[0]->done_);
    EXPECT_FALSE(load_context->loadOperations()[0]->error_.ok());
    ASSERT_NE(load_context->loadOperations()[1], nullptr);
    EXPECT_TRUE(load_context->loadOperations()[1]->done_);
    EXPECT_FALSE(load_context->loadOperations()[1]->error_.ok());
    EXPECT_EQ(load_context->loadOperations()[2], nullptr);

    // Both acquired target holders and the first descriptor's source planning
    // holds are gone; the unprepared trailing descriptor's source hold is also gone.
    // Request ownership remains untouched for both target blocks.
    EXPECT_EQ(first_host_pool->treeRefCount(first_source), 1u);
    EXPECT_EQ(second_host_pool->treeRefCount(second_source), 1u);
    EXPECT_TRUE(first_device_pool->isAllocated(first_target));
    EXPECT_TRUE(second_device_pool->isAllocated(second_target));
    EXPECT_EQ(first_device_pool->refCount(first_target), first_refs_before);
    EXPECT_EQ(second_device_pool->refCount(second_target), second_refs_before);

    auto find = cache->tree()->findNode({100});
    ASSERT_FALSE(find.empty());
    ASSERT_EQ(find.back()->group_set_resources.size(), 2u);
    EXPECT_EQ(find.back()->group_set_resources[0].host_block, first_source);
    EXPECT_EQ(find.back()->group_set_resources[1].host_block, second_source);
    EXPECT_TRUE(find.back()->group_set_resources[0].device_blocks.empty());
    EXPECT_TRUE(find.back()->group_set_resources[1].device_blocks.empty());
    EXPECT_EQ(find.back()->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(find.back()->group_set_resources[1].transfer_state, GroupSetTransferState::IDLE);

    load_context.reset();
    EXPECT_EQ(first_host_pool->treeRefCount(first_source), 1u) << "committed context must not release source twice";
    EXPECT_EQ(second_host_pool->treeRefCount(second_source), 1u) << "committed context must not release source twice";
    first_device_pool->decRef(first_request_targets);
    second_device_pool->decRef(second_request_targets);
}

TEST_F(BlockTreeCacheTest, LoadQueueRejectionRollsBackCoreHoldersAndRetainsRequestTarget) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    DeviceBlockPoolPtr             device_pool = makeDevicePool({{1, 0}}, 2, "load_queue_rejection");
    std::shared_ptr<HostBlockPool> host_pool   = makeHostPool(1, 2);
    ASSERT_NE(device_pool, nullptr);
    ASSERT_NE(host_pool, nullptr);

    auto full = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, host_pool, nullptr);
    initializeTestGroupSet(full, {device_pool});
    std::vector<GroupSetPtr> groups = {full};

    BlockTreeCacheConfig config;
    config.enable_host_cache              = true;
    std::unique_ptr<BlockTreeCache> cache = makeBlockTreeCacheForTest(std::move(groups), std::move(config));
    ASSERT_NE(cache, nullptr);

    auto per_rank_transfer_engine =
        std::make_shared<ScriptedPerRankBlockTransferEngine>(cache->groupSets(), true, cache->isDiskCacheEnabled());
    BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, per_rank_transfer_engine);

    const BlockIdxType source_block = full->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_NE(source_block, NULL_BLOCK_IDX);
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].host_block = source_block;
    const BlockTreeInsertResult insert_result =
        cache->tree()->insertNode({100}, resources, /*collect_path=*/false, /*is_resident=*/false);
    ASSERT_EQ(insert_result.inserted_nodes.size(), 1u);
    releaseLowerTierSeedRefs(cache->groupSets(), resources);
    const size_t source_tree_ref_before = host_pool->treeRefCount(source_block);

    BlockTreeMatchResult              result       = cache->match({100});
    std::shared_ptr<LoadAsyncContext> load_context = takeLoadContext(result);
    ASSERT_NE(load_context, nullptr);
    ASSERT_EQ(load_context->loadDescs().size(), 1u);
    EXPECT_EQ(load_context->loadDescs()[0].group_set_id, 0);
    EXPECT_EQ(host_pool->treeRefCount(source_block), source_tree_ref_before + 1);

    const BlockIdList request_targets = device_pool->malloc(1).value();
    ASSERT_EQ(request_targets.size(), 1u);
    device_pool->incRef(request_targets);
    const BlockIdxType request_target = request_targets.front();
    EXPECT_EQ(device_pool->refCount(request_target), 1u);
    load_context->setTargetBlocks(0, {request_target});
    ASSERT_EQ(device_pool->refCount(request_target), 1u);

    BlockTreeCacheTestPeer::ScopedQueueRejectionGuard rejection_guard(*cache);
    ASSERT_TRUE(rejection_guard.armed());

    EXPECT_FALSE(load_context->commit());
    EXPECT_TRUE(load_context->done());
    EXPECT_FALSE(load_context->success());
    EXPECT_EQ(per_rank_transfer_engine->submittedBatchCount(), 0u);
    EXPECT_EQ(host_pool->treeRefCount(source_block), source_tree_ref_before);
    EXPECT_EQ(device_pool->refCount(request_target), 1u);

    auto find = cache->tree()->findNode({100});
    ASSERT_FALSE(find.empty());
    ASSERT_EQ(find.back()->group_set_resources.size(), 1u);
    EXPECT_EQ(find.back()->group_set_resources[0].host_block, source_block);
    EXPECT_TRUE(find.back()->group_set_resources[0].device_blocks.empty());
    EXPECT_EQ(find.back()->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);

    EXPECT_TRUE(rejection_guard.restore());
    load_context.reset();
    EXPECT_EQ(host_pool->treeRefCount(source_block), source_tree_ref_before);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    device_pool->decRef(request_targets);
}

TEST_F(BlockTreeCacheTest, LoadQueueRejectionRollsBackMixedDeviceAndHostDescriptors) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    DeviceBlockPoolPtr             cache_device_pool  = makeDevicePool({{1, 0}}, 1, "load_mixed_cache");
    DeviceBlockPoolPtr             target_device_pool = makeDevicePool({{1, 0}}, 2, "load_mixed_target");
    std::shared_ptr<HostBlockPool> cache_host_pool    = makeHostPool(1, 1);
    std::shared_ptr<HostBlockPool> host_pool          = makeHostPool(1, 2);
    ASSERT_NE(cache_device_pool, nullptr);
    ASSERT_NE(target_device_pool, nullptr);
    ASSERT_NE(cache_host_pool, nullptr);
    ASSERT_NE(host_pool, nullptr);

    auto cache_group =
        std::make_shared<LinearGroupSet>(std::vector<DeviceBlockPoolPtr>{cache_device_pool}, cache_host_pool, nullptr);
    auto loading_group =
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{target_device_pool}, host_pool, nullptr);
    initializeSingleMemberGroupSets({cache_group, loading_group}, {cache_device_pool, target_device_pool});

    BlockTreeCacheConfig config;
    config.enable_host_cache               = true;
    std::vector<GroupSetPtr>        groups = {cache_group, loading_group};
    std::unique_ptr<BlockTreeCache> cache  = makeBlockTreeCacheForTest(std::move(groups), std::move(config));
    ASSERT_NE(cache, nullptr);

    auto per_rank_transfer_engine =
        std::make_shared<ScriptedPerRankBlockTransferEngine>(cache->groupSets(), true, cache->isDiskCacheEnabled());
    BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, per_rank_transfer_engine);

    MultiNodeBlocks cache_holder = allocateDeviceBlocksForTest(*cache_group, 1, BlockTreeRefType::CACHE);
    ASSERT_EQ(cache_holder.size(), 1u);
    ASSERT_EQ(cache_holder.front().size(), 1u);
    const BlockIdxType cache_block = cache_holder.front().front();
    const BlockIdxType host_block  = loading_group->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_NE(host_block, NULL_BLOCK_IDX);

    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(2));
    resources[0][0].device_blocks = {cache_block};
    resources[0][1].host_block    = host_block;
    const BlockTreeInsertResult insert_result =
        cache->tree()->insertNode({100}, resources, /*collect_path=*/false, /*is_resident=*/false);
    ASSERT_EQ(insert_result.inserted_nodes.size(), 1u);
    releaseLowerTierSeedRefs(cache->groupSets(), resources);
    unreferenceDeviceBlocksForTest(*cache_group, cache_holder, BlockTreeRefType::CACHE);
    ASSERT_EQ(cache_device_pool->refCount(cache_block), 1u);
    ASSERT_EQ(host_pool->treeRefCount(host_block), 1u);
    cache->evictor_.admitCandidate(insert_result.inserted_nodes.front(), /*group_set_id=*/0, Tier::DEVICE);

    BlockTreeMatchResult              result       = cache->match({100});
    std::shared_ptr<LoadAsyncContext> load_context = takeLoadContext(result);
    ASSERT_NE(load_context, nullptr);
    ASSERT_EQ(load_context->loadDescs().size(), 2u);
    EXPECT_EQ(load_context->loadDescs()[0].source_tier, Tier::DEVICE);
    EXPECT_EQ(load_context->loadDescs()[0].node, nullptr);
    EXPECT_EQ(load_context->loadDescs()[1].source_tier, Tier::HOST);
    EXPECT_EQ(cache_device_pool->refCount(cache_block), 2u);
    EXPECT_EQ(cache_device_pool->treeRefCount(cache_block), 1u);
    EXPECT_EQ(host_pool->treeRefCount(host_block), 2u);

    // Matching owns the DEVICE source until the request releases it, even if the load is rejected.
    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, Tier::DEVICE), 0);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_TRUE(cache_device_pool->isAllocated(cache_block));
    EXPECT_EQ(cache_device_pool->refCount(cache_block), 2u);
    EXPECT_EQ(cache_device_pool->treeRefCount(cache_block), 1u);

    const BlockIdxType request_target = poolMalloc(*target_device_pool);
    ASSERT_NE(request_target, NULL_BLOCK_IDX);
    target_device_pool->incRef(request_target);
    ASSERT_EQ(target_device_pool->refCount(request_target), 1u);
    load_context->setTargetBlocks(0, {cache_block});
    load_context->setTargetBlocks(1, {request_target});

    BlockTreeCacheTestPeer::ScopedQueueRejectionGuard rejection_guard(*cache);
    ASSERT_TRUE(rejection_guard.armed());
    EXPECT_FALSE(load_context->commit());
    EXPECT_TRUE(load_context->done());
    EXPECT_FALSE(load_context->success());
    EXPECT_EQ(per_rank_transfer_engine->submittedBatchCount(), 0u);
    EXPECT_EQ(cache_device_pool->refCount(cache_block), 2u);
    EXPECT_EQ(cache_device_pool->treeRefCount(cache_block), 1u);
    EXPECT_EQ(host_pool->treeRefCount(host_block), 1u);
    EXPECT_EQ(target_device_pool->refCount(request_target), 1u);

    auto find = cache->tree()->findNode({100});
    ASSERT_FALSE(find.empty());
    ASSERT_EQ(find.back()->group_set_resources.size(), 2u);
    EXPECT_EQ(find.back()->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
    EXPECT_EQ(find.back()->group_set_resources[1].transfer_state, GroupSetTransferState::IDLE);

    EXPECT_TRUE(rejection_guard.restore());
    load_context.reset();
    EXPECT_EQ(cache_device_pool->refCount(cache_block), 2u);
    block_tree_cache_test::releaseRequestRefsForTest(*cache, result.matched_device_resources);
    result.matched_device_resources.clear();
    EXPECT_EQ(cache_device_pool->refCount(cache_block), 1u);
    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, Tier::DEVICE), 1);
    EXPECT_FALSE(cache_device_pool->isAllocated(cache_block));
    EXPECT_EQ(host_pool->treeRefCount(host_block), 1u);
    target_device_pool->decRef(request_target);
}

// Deferred load: match() plans and references source blocks without executing.
// The allocator binds request-owned targets before committing the context.

// Dropping an uncommitted context performs RAII abort without submitting a copy.
TEST_F(BlockTreeCacheTest, LoadContextAbortSkipsLoad) {
    auto cache = makeHostOnlyLoadCache();

    BlockTreeMatchResult              result       = cache->match({200});
    std::shared_ptr<LoadAsyncContext> load_context = takeLoadContext(result);
    ASSERT_NE(load_context, nullptr);
    EXPECT_FALSE(load_context->empty());
    EXPECT_EQ(load_context->matchedBlocks(), 1u);
    // Counters reflect the planned load; match() submits nothing asynchronously.
    EXPECT_EQ(result.matched_device_blocks, 0u);
    EXPECT_TRUE(result.matched_device_resources.empty());
    load_context.reset();
    block_tree_cache_test::releaseRequestRefsForTest(*cache, result.matched_device_resources);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
}

// Committing the context uses the allocator-owned target and submits the copy.
TEST_F(BlockTreeCacheTest, LoadContextCommitTriggersLoad) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }
    DeviceBlockPoolPtr device_pool = makeDevicePool({{1, 0}}, 1, "load_context_commit");
    ASSERT_NE(device_pool, nullptr);
    std::unique_ptr<BlockTreeCache> cache = makeHostOnlyLoadCache({device_pool});

    BlockTreeMatchResult              result       = cache->match({200});
    std::shared_ptr<LoadAsyncContext> load_context = takeLoadContext(result);
    ASSERT_NE(load_context, nullptr);
    EXPECT_EQ(load_context->matchedBlocks(), 1u);
    EXPECT_EQ(result.matched_device_blocks, 0u);
    EXPECT_TRUE(result.matched_device_resources.empty());

    const BlockIdList request_targets = device_pool->malloc(1).value();
    ASSERT_EQ(request_targets.size(), 1u);
    device_pool->incRef(request_targets);
    const BlockIdxType request_target = request_targets.front();
    EXPECT_EQ(device_pool->refCount(request_target), 1u);
    ASSERT_EQ(load_context->loadDescs().size(), 1u);
    load_context->setTargetBlocks(0, {request_target});

    EXPECT_TRUE(load_context->commit());

    block_tree_cache_test::releaseRequestRefsForTest(*cache, result.matched_device_resources);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    device_pool->decRef(request_targets);
}

// C006-T01: destructor drains real root/live-node holds across Device, Host, and Disk.
TEST_F(BlockTreeCacheTest, ShutdownDrainsRootAndLiveTreeHoldsAcrossAllPhysicalTiers) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    constexpr size_t                kBlockBytes  = 16;
    constexpr size_t                kPoolSize    = 4;
    std::vector<DeviceBlockPoolPtr> device_pools = {
        makeDevicePool({{kBlockBytes, 0}}, kPoolSize, "shutdown_drain_device_0"),
        makeDevicePool({{kBlockBytes, 0}}, kPoolSize, "shutdown_drain_device_1"),
        makeDevicePool({{kBlockBytes, 0}}, kPoolSize, "shutdown_drain_device_2"),
    };
    auto host_pool = makeHostPool(device_pools.size() * kBlockBytes, kPoolSize);
    auto disk_pool = makeDiskPool(device_pools.size() * kBlockBytes, kPoolSize, std::make_unique<MemoryDiskBlockIO>());

    const std::vector<size_t> device_free_before = {
        device_pools[0]->freeBlocksNum(),
        device_pools[1]->freeBlocksNum(),
        device_pools[2]->freeBlocksNum(),
    };
    const size_t host_free_before = host_pool->freeBlocksNum();
    const size_t disk_free_before = disk_pool->freeBlocksNum();

    auto full = std::make_shared<FullGroupSet>(device_pools, host_pool, disk_pool);
    initializeTestGroupSet(full, device_pools, kBlockBytes);

    BlockTreeCacheConfig config;
    config.enable_device_cache      = true;
    config.enable_host_cache        = true;
    config.enable_disk_cache        = true;
    std::vector<GroupSetPtr> groups = {full};
    auto                     cache  = makeBlockTreeCacheForTest(std::move(groups), std::move(config));
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->tree()->groupSets().size(), 1u);
    EXPECT_EQ(cache->tree()->groupSets()[0], full);

    MultiNodeBlocks root_device_holds = allocateDeviceBlocksForTest(*full, 1, BlockTreeRefType::CACHE);
    ASSERT_EQ(root_device_holds.size(), 1u);
    ASSERT_EQ(root_device_holds[0].size(), 3u);
    const BlockIdxType device_block_0 = root_device_holds[0][0];
    const BlockIdxType device_block_1 = root_device_holds[0][1];
    const BlockIdxType device_block_2 = root_device_holds[0][2];
    ASSERT_NE(device_block_0, NULL_BLOCK_IDX);
    ASSERT_NE(device_block_1, NULL_BLOCK_IDX);
    ASSERT_NE(device_block_2, NULL_BLOCK_IDX);

    cache->tree()->root()->group_set_resources[0].setBlocks(Tier::DEVICE, root_device_holds[0]);
    const BlockIdxType host_block = full->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
    const BlockIdxType disk_block = full->allocateSingleBlock(Tier::DISK, BlockTreeRefType::CACHE);
    ASSERT_NE(host_block, NULL_BLOCK_IDX);
    ASSERT_NE(disk_block, NULL_BLOCK_IDX);
    std::vector<std::vector<GroupSetResource>> lower_tier_resources(2, std::vector<GroupSetResource>(1));
    lower_tier_resources[0][0].host_block = host_block;
    lower_tier_resources[1][0].disk_block = disk_block;
    ASSERT_TRUE(insertGroupSetResources(*cache, {100, 200}, lower_tier_resources));

    EXPECT_EQ(device_pools[0]->freeBlocksNum(), device_free_before[0] - 1);
    EXPECT_EQ(device_pools[1]->freeBlocksNum(), device_free_before[1] - 1);
    EXPECT_EQ(device_pools[2]->freeBlocksNum(), device_free_before[2] - 1);
    EXPECT_EQ(host_pool->freeBlocksNum(), host_free_before - 1);
    EXPECT_EQ(disk_pool->freeBlocksNum(), disk_free_before - 1);
    EXPECT_EQ(device_pools[0]->refCount(device_block_0), 1u);
    EXPECT_EQ(device_pools[1]->refCount(device_block_1), 1u);
    EXPECT_EQ(device_pools[2]->refCount(device_block_2), 1u);
    EXPECT_EQ(host_pool->treeRefCount(host_block), 1u);
    EXPECT_EQ(disk_pool->treeRefCount(disk_block), 1u);

    cache.reset();

    EXPECT_EQ(device_pools[0]->freeBlocksNum(), device_free_before[0]);
    EXPECT_EQ(device_pools[1]->freeBlocksNum(), device_free_before[1]);
    EXPECT_EQ(device_pools[2]->freeBlocksNum(), device_free_before[2]);
    EXPECT_EQ(host_pool->freeBlocksNum(), host_free_before);
    EXPECT_EQ(disk_pool->freeBlocksNum(), disk_free_before);
    EXPECT_FALSE(device_pools[0]->isAllocated(device_block_0));
    EXPECT_FALSE(device_pools[1]->isAllocated(device_block_1));
    EXPECT_FALSE(device_pools[2]->isAllocated(device_block_2));
    EXPECT_FALSE(host_pool->isAllocated(host_block));
    EXPECT_FALSE(disk_pool->isAllocated(disk_block));
}

// C006-T02: an external co-holder remains at refcount one after the tree hold drains.
TEST_F(BlockTreeCacheTest, ShutdownReleasesOnlyTreeHoldWhenExternalCoHolderSurvives) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    constexpr size_t kBlockBytes = 16;
    constexpr size_t kPoolSize   = 2;
    auto             device_pool = makeDevicePool({{kBlockBytes, 0}}, kPoolSize, "shutdown_external_coholder");
    const size_t     free_before = device_pool->freeBlocksNum();

    auto full = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, nullptr, nullptr);
    initializeTestGroupSet(full, {device_pool}, kBlockBytes);
    std::vector<GroupSetPtr> groups = {full};
    auto                     cache  = makeBlockTreeCacheForTest(std::move(groups));
    ASSERT_NE(cache, nullptr);

    MultiNodeBlocks tree_holder = allocateDeviceBlocksForTest(*full, 1, BlockTreeRefType::CACHE);
    ASSERT_EQ(tree_holder.size(), 1u);
    ASSERT_EQ(tree_holder[0].size(), 1u);
    const BlockIdxType block = tree_holder[0][0];
    ASSERT_NE(block, NULL_BLOCK_IDX);
    MultiNodeBlocks external_holder = tree_holder;
    referenceDeviceBlocksForTest(*full, external_holder);
    EXPECT_EQ(device_pool->refCount(block), 2u);

    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = tree_holder[0];
    ASSERT_TRUE(insertGroupSetResources(*cache, {100}, resources));
    unreferenceDeviceBlocksForTest(*full, tree_holder, BlockTreeRefType::CACHE);

    cache.reset();

    EXPECT_TRUE(device_pool->isAllocated(block));
    EXPECT_EQ(device_pool->refCount(block), 1u);
    EXPECT_EQ(device_pool->freeBlocksNum(), free_before - 1);

    unreferenceDeviceBlocksForTest(*full, external_holder);
    EXPECT_FALSE(device_pool->isAllocated(block));
    EXPECT_EQ(device_pool->freeBlocksNum(), free_before);
}

// C006-T04: partial drop leaves only valid Host/Disk tree holds for shutdown to drain.
TEST_F(BlockTreeCacheTest, ShutdownDrainsOnlyHoldsRemainingAfterPartialMixedTierDrop) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    constexpr size_t kBlockBytes        = 16;
    constexpr size_t kPoolSize          = 2;
    auto             device_pool        = makeDevicePool({{kBlockBytes, 0}}, kPoolSize, "shutdown_partial_device");
    auto             host_pool          = makeHostPool(kBlockBytes, kPoolSize);
    auto             disk_pool          = makeDiskPool(kBlockBytes, kPoolSize, std::make_unique<MemoryDiskBlockIO>());
    const size_t     device_free_before = device_pool->freeBlocksNum();
    const size_t     host_free_before   = host_pool->freeBlocksNum();
    const size_t     disk_free_before   = disk_pool->freeBlocksNum();

    auto full = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, host_pool, disk_pool);
    initializeTestGroupSet(full, {device_pool}, kBlockBytes);
    BlockTreeCacheConfig config;
    config.enable_device_cache      = true;
    config.enable_host_cache        = true;
    config.enable_disk_cache        = true;
    std::vector<GroupSetPtr> groups = {full};
    auto                     cache  = makeBlockTreeCacheForTest(std::move(groups), std::move(config));
    ASSERT_NE(cache, nullptr);
    auto per_rank_transfer_engine = std::make_shared<ScriptedPerRankBlockTransferEngine>(
        std::vector<GroupSetPtr>{full}, true, cache->isDiskCacheEnabled());
    BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, per_rank_transfer_engine);

    MultiNodeBlocks device_holder = allocateDeviceBlocksForTest(*full, 1);
    ASSERT_EQ(device_holder.size(), 1u);
    ASSERT_EQ(device_holder[0].size(), 1u);
    const BlockIdxType device_block = device_holder[0][0];
    const BlockIdxType host_block   = full->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
    const BlockIdxType disk_block   = full->allocateSingleBlock(Tier::DISK, BlockTreeRefType::CACHE);
    ASSERT_NE(device_block, NULL_BLOCK_IDX);
    ASSERT_NE(host_block, NULL_BLOCK_IDX);
    ASSERT_NE(disk_block, NULL_BLOCK_IDX);

    std::vector<std::vector<GroupSetResource>> device_resources(1, std::vector<GroupSetResource>(1));
    device_resources[0][0].device_blocks = device_holder[0];
    std::vector<std::vector<GroupSetResource>> host_resources(1, std::vector<GroupSetResource>(1));
    host_resources[0][0].host_block = host_block;
    std::vector<std::vector<GroupSetResource>> disk_resources(1, std::vector<GroupSetResource>(1));
    disk_resources[0][0].disk_block = disk_block;
    ASSERT_TRUE(insertGroupSetResources(*cache, {100}, device_resources));
    ASSERT_TRUE(insertGroupSetResources(*cache, {200}, host_resources));
    ASSERT_TRUE(insertGroupSetResources(*cache, {300}, disk_resources));
    releaseDeviceBlocks(*cache, device_pool, device_holder.front());

    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, Tier::DEVICE), 1);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_EQ(per_rank_transfer_engine->submittedBatchCount(), 0u);
    EXPECT_EQ(device_pool->freeBlocksNum(), device_free_before);
    EXPECT_FALSE(device_pool->isAllocated(device_block));
    EXPECT_EQ(host_pool->freeBlocksNum(), host_free_before - 1);
    EXPECT_EQ(disk_pool->freeBlocksNum(), disk_free_before - 1);

    cache.reset();

    EXPECT_EQ(per_rank_transfer_engine->submittedBatchCount(), 0u);
    EXPECT_EQ(device_pool->freeBlocksNum(), device_free_before);
    EXPECT_EQ(host_pool->freeBlocksNum(), host_free_before);
    EXPECT_EQ(disk_pool->freeBlocksNum(), disk_free_before);
    EXPECT_FALSE(host_pool->isAllocated(host_block));
    EXPECT_FALSE(disk_pool->isAllocated(disk_block));
}

TEST_F(BlockTreeCacheTest, LoadContextOutlivesHostAndDiskCacheShutdown) {
    for (Tier source_tier : {Tier::HOST, Tier::DISK}) {
        SCOPED_TRACE(tierName(source_tier));

        auto host_pool = makeHostPool(1, 2);
        auto disk_pool = makeDiskPool(1, 2, std::make_unique<MemoryDiskBlockIO>());
        auto full      = std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, host_pool, disk_pool);

        BlockTreeCacheConfig config;
        config.enable_host_cache        = true;
        config.enable_disk_cache        = true;
        std::vector<GroupSetPtr> groups = {full};
        auto                     cache  = makeBlockTreeCacheForTest(std::move(groups), std::move(config));
        ASSERT_NE(cache, nullptr);

        const BlockIdxType source_block = full->allocateSingleBlock(source_tier, BlockTreeRefType::CACHE);
        ASSERT_NE(source_block, NULL_BLOCK_IDX);
        IBlockPool& source_pool =
            source_tier == Tier::HOST ? static_cast<IBlockPool&>(*host_pool) : static_cast<IBlockPool&>(*disk_pool);
        EXPECT_EQ(source_pool.treeRefCount(source_block), 1u);

        std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
        if (source_tier == Tier::HOST) {
            resources[0][0].host_block = source_block;
        } else {
            resources[0][0].disk_block = source_block;
        }
        ASSERT_TRUE(insertGroupSetResources(*cache, {100}, resources));

        BlockTreeMatchResult              result            = cache->match({100});
        std::shared_ptr<LoadAsyncContext> outliving_context = takeLoadContext(result);
        ASSERT_NE(outliving_context, nullptr);
        ASSERT_FALSE(outliving_context->empty());
        ASSERT_EQ(outliving_context->loadDescs().size(), 1u);
        EXPECT_EQ(outliving_context->loadDescs()[0].source_tier, source_tier);
        EXPECT_EQ(outliving_context->loadDescs()[0].source_blocks, (BlockIndicesType{source_block}));
        EXPECT_EQ(source_pool.treeRefCount(source_block), 2u);

        ThreadCompletion destruction;
        std::thread      destroy_thread([cache = std::move(cache), &destruction]() mutable {
            destruction.markEntered();
            cache.reset();
            destruction.markFinished();
        });
        destruction.waitUntilEntered();
        destroy_thread.join();

        EXPECT_TRUE(destruction.finished());
        EXPECT_FALSE(source_pool.isAllocated(source_block));
        EXPECT_EQ(source_pool.freeBlocksNum(), 2u);
        EXPECT_FALSE(outliving_context->commit());
        EXPECT_FALSE(outliving_context->commit());
        EXPECT_EQ(source_pool.freeBlocksNum(), 2u);

        outliving_context.reset();
        EXPECT_EQ(source_pool.freeBlocksNum(), 2u);
    }
}

// A no-match match() plans nothing and returns no async context.
TEST_F(BlockTreeCacheTest, EmptyMatchYieldsNoAsyncContext) {
    auto result = cache_->match({100, 200, 300});  // empty tree => no match
    EXPECT_EQ(result.async_context, nullptr);
}

class RecordingCachePublisher final: public KVCacheEventPublisher {
public:
    bool start() noexcept override {
        return true;
    }
    void            stop() noexcept override {}
    PublisherStatus status() const noexcept override {
        return {};
    }
    PublishResult tryPublish(KVCacheEvent event) noexcept override {
        std::lock_guard<std::mutex> lock(mutex);
        events.push_back(event);
        return result;
    }
    std::mutex                mutex;
    std::vector<KVCacheEvent> events;
    PublishResult             result{PublishResult::ACCEPTED};
};

TEST_F(BlockTreeCacheTest, PendingNodeBlocksInsertUntilLoadAbortWithoutAffectingNewParent) {
    auto device_pool = makeStructuralDevicePool(0);
    auto host_pool   = makeHostPool(/*payload_bytes=*/1, /*usable_count=*/4);
    auto full        = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{device_pool}, host_pool, nullptr);
    BlockTreeCacheConfig config;
    config.enable_host_cache = true;
    auto cache               = makeBlockTreeCacheForTest(std::vector<GroupSetPtr>{full}, config);
    auto publisher           = std::make_shared<RecordingCachePublisher>();
    cache->setEventPublisher(publisher, {"group0"});

    const BlockIdxType host_source = full->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(host_source));
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {10};
    resources[1][0].host_block    = host_source;
    ASSERT_TRUE(insertGroupSetResources(*cache, {100, 200}, resources));
    auto result  = cache->match({100, 200});
    auto context = takeLoadContext(result);
    ASSERT_NE(context, nullptr);
    releaseRequestRefsForTest(*cache, result.matched_device_resources);
    ASSERT_EQ(cache->evictForGroup("group0", 1), 1);
    EXPECT_TRUE(cache->getKeySnapshot().keys.empty());
    EXPECT_TRUE(cache->logicalCacheSnapshot().block_groups.empty());

    resources[0][0].device_blocks = {11};
    resources[1][0]               = GroupSetResource{};
    resources[1][0].device_blocks = {12};
    cache->insert({100, 200}, resources, Tier::DEVICE);
    EXPECT_EQ(cache->getKeySnapshot().keys, (CacheKeysType{100}));
    EXPECT_EQ(cache->logicalCacheSnapshot().block_groups, (std::map<int64_t, std::vector<size_t>>{{100, {0}}}));
    const auto version             = cache->getKeySnapshot().version;
    const auto publication_version = cache->logicalCacheSnapshot().version;
    const auto event_count         = publisher->events.size();

    // The pending key also blocks lower-tier insertion.
    const BlockIdxType replacement = full->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_FALSE(isNullBlockIdx(replacement));
    std::vector<std::vector<GroupSetResource>> host_resources(2, std::vector<GroupSetResource>(1));
    host_resources[1][0].host_block = replacement;
    EXPECT_FALSE(insertGroupSetResources(*cache, {100, 200}, host_resources));
    EXPECT_FALSE(host_pool->isAllocated(replacement));

    ASSERT_TRUE(cache->abortPendingLoad(context));
    EXPECT_FALSE(host_pool->isAllocated(host_source));
    EXPECT_TRUE(cache->tree()->pending_node_pool_.empty());
    EXPECT_EQ(cache->getKeySnapshot().keys, (CacheKeysType{100}));
    EXPECT_EQ(cache->getKeySnapshot().version, version);
    EXPECT_EQ(cache->logicalCacheSnapshot().block_groups, (std::map<int64_t, std::vector<size_t>>{{100, {0}}}));
    EXPECT_EQ(cache->logicalCacheSnapshot().version, publication_version);
    EXPECT_EQ(publisher->events.size(), event_count);

    cache->insert({100, 200}, resources, Tier::DEVICE);
    EXPECT_EQ(cache->getKeySnapshot().keys, (CacheKeysType{100, 200}));
    EXPECT_EQ(cache->logicalCacheSnapshot().block_groups,
              (std::map<int64_t, std::vector<size_t>>{{100, {0}}, {200, {0}}}));
}

TEST_F(BlockTreeCacheTest, EventPublicationAddsOnlyAfterHostLoadCompletes) {
    if (!cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }
    DeviceBlockPoolPtr device_pool = makeDevicePool({{1, 0}}, 1, "event_load_commit");
    ASSERT_NE(device_pool, nullptr);
    std::unique_ptr<BlockTreeCache> cache = makeHostOnlyLoadCache({device_pool});

    auto publisher = std::make_shared<RecordingCachePublisher>();
    cache->setEventPublisher(publisher, {"group0"});
    EXPECT_TRUE(cache->logicalCacheSnapshot().block_groups.empty());

    BlockTreeMatchResult              result       = cache->match({200});
    std::shared_ptr<LoadAsyncContext> load_context = takeLoadContext(result);
    ASSERT_NE(load_context, nullptr);
    EXPECT_EQ(load_context->matchedBlocks(), 1u);
    EXPECT_EQ(result.matched_device_blocks, 0u);
    EXPECT_TRUE(result.matched_device_resources.empty());

    const BlockIdList request_targets = device_pool->malloc(1).value();
    ASSERT_EQ(request_targets.size(), 1u);
    device_pool->incRef(request_targets);
    const BlockIdxType request_target = request_targets.front();
    EXPECT_EQ(device_pool->refCount(request_target), 1u);
    ASSERT_EQ(load_context->loadDescs().size(), 1u);
    load_context->setTargetBlocks(0, {request_target});

    EXPECT_TRUE(cache->logicalCacheSnapshot().block_groups.empty());
    EXPECT_TRUE(publisher->events.empty());
    EXPECT_TRUE(load_context->commit());

    block_tree_cache_test::releaseRequestRefsForTest(*cache, result.matched_device_resources);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    ASSERT_TRUE(load_context->done());
    EXPECT_TRUE(load_context->success());
    EXPECT_EQ(cache->logicalCacheSnapshot().block_groups, (std::map<int64_t, std::vector<size_t>>{{200, {0}}}));
    ASSERT_EQ(publisher->events.size(), 1u);
    EXPECT_EQ(publisher->events[0].type, KVCacheEventType::BLOCK_ADD);
    device_pool->decRef(request_targets);
}

TEST_F(BlockTreeCacheTest, EventPublicationTracksInsertDuplicateAndRealEviction) {
    auto publisher = std::make_shared<RecordingCachePublisher>();
    cache_->setEventPublisher(publisher, {"group0"});
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    resources[1][0].device_blocks = {43};
    cache_->insert({100, 200}, resources, Tier::DEVICE);
    EXPECT_EQ(cache_->logicalCacheSnapshot().block_groups,
              (std::map<int64_t, std::vector<size_t>>{{100, {0}}, {200, {0}}}));
    const auto version = cache_->logicalCacheSnapshot().version;
    cache_->insert({100, 200}, resources, Tier::DEVICE);
    EXPECT_EQ(cache_->logicalCacheSnapshot().version, version);
    ASSERT_EQ(publisher->events.size(), 2u);
    EXPECT_EQ(publisher->events[0].type, KVCacheEventType::BLOCK_ADD);
    EXPECT_EQ(cache_->evictForGroup("group0", 2), 2);
    EXPECT_TRUE(cache_->logicalCacheSnapshot().block_groups.empty());
    ASSERT_EQ(publisher->events.size(), 4u);
    EXPECT_EQ(publisher->events[2].type, KVCacheEventType::BLOCK_DELETE);
    EXPECT_EQ(publisher->events[3].type, KVCacheEventType::BLOCK_DELETE);
}

TEST_F(BlockTreeCacheTest, EventPublicationTracksComponentsIndependently) {
    auto pools = std::vector<DeviceBlockPoolPtr>{makeStructuralDevicePool(0), makeStructuralDevicePool(1)};
    std::vector<GroupSetPtr> groups{
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pools[0]}, nullptr, nullptr),
        std::make_shared<SWAGroupSet>(2, 1, std::vector<DeviceBlockPoolPtr>{pools[1]}, nullptr, nullptr)};
    initializeSingleMemberGroupSets(groups, pools);
    auto cache     = makeBlockTreeCacheForTest(std::move(groups));
    auto publisher = std::make_shared<RecordingCachePublisher>();
    // Publication indices follow this order, not the GroupSet IDs.
    cache->setEventPublisher(publisher, {"group1", "group0"});
    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(2));
    for (size_t i = 0; i < resources.size(); ++i) {
        resources[i][0].device_blocks = {static_cast<BlockIdxType>(42 + i)};
    }
    cache->insert({100, 200, 300}, resources, Tier::DEVICE);
    EXPECT_EQ(cache->logicalCacheSnapshot().block_groups,
              (std::map<int64_t, std::vector<size_t>>{{100, {1}}, {200, {1}}, {300, {1}}}));
    ASSERT_EQ(publisher->events.size(), 3u);
    for (const auto& event : publisher->events) {
        EXPECT_EQ(event.group_index, 1u);
    }

    // The SWA window exists only at the final two keys; FULL history stays published.
    resources[1][1].device_blocks = {45};
    resources[2][1].device_blocks = {46};
    cache->insert({100, 200, 300}, resources, Tier::DEVICE);
    const auto complete = cache->logicalCacheSnapshot();
    EXPECT_EQ(complete.block_groups,
              (std::map<int64_t, std::vector<size_t>>{{100, {1}}, {200, {0, 1}}, {300, {0, 1}}}));
    ASSERT_EQ(publisher->events.size(), 5u);
    EXPECT_EQ(publisher->events[3].group_index, 0u);
    EXPECT_EQ(publisher->events[4].group_index, 0u);
    cache->insert({100, 200, 300}, resources, Tier::DEVICE);
    EXPECT_EQ(cache->logicalCacheSnapshot().version, complete.version);
    EXPECT_EQ(publisher->events.size(), 5u);
    EXPECT_THROW(cache->setEventPublisher(publisher, {"missing"}), std::invalid_argument);
    EXPECT_EQ(cache->logicalCacheSnapshot().block_groups, complete.block_groups);

    // A evicting device source remains published through rollback.
    TreeNode*                node = cache->tree()->findNode({100, 200, 300}).back();
    const TransferDescriptor desc(node, 1, 0, Tier::DEVICE, Tier::HOST, {46}, /*initial_owner=*/true);
    {
        std::lock_guard<std::mutex> lock(cache->mutex_);
        reserveEvictionSourceForTest(cache->evictor_, desc);
    }
    EXPECT_EQ(cache->logicalCacheSnapshot().block_groups, complete.block_groups);
    ASSERT_EQ(publisher->events.size(), 5u);
    {
        std::lock_guard<std::mutex> lock(cache->mutex_);
        cache->evictor_.restoreSource({desc});
    }
    EXPECT_EQ(cache->logicalCacheSnapshot().block_groups, complete.block_groups);
    EXPECT_EQ(publisher->events.back().type, KVCacheEventType::BLOCK_ADD);
    EXPECT_EQ(publisher->events.back().group_index, 0u);

    publisher->result = PublishResult::QUEUE_FULL;
    // Dropping a non-leaf SWA component leaves the FULL history published.
    EXPECT_EQ(cache->evictForGroup("group1", 1), 1);
    EXPECT_EQ(cache->logicalCacheSnapshot().block_groups,
              (std::map<int64_t, std::vector<size_t>>{{100, {1}}, {200, {1}}, {300, {0, 1}}}));
    EXPECT_EQ(publisher->events.back().type, KVCacheEventType::BLOCK_DELETE);
    EXPECT_EQ(publisher->events.back().group_index, 0u);

    // The final SWA leaf also drops its FULL sibling and unreachable ancestors.
    EXPECT_EQ(cache->evictForGroup("group1", 1), 1);
    const auto snapshot = cache->logicalCacheSnapshot();
    EXPECT_TRUE(cache->getKeySnapshot().keys.empty());
    EXPECT_TRUE(snapshot.block_groups.empty());
    EXPECT_EQ(cache->getStats().tree_node_count, 0u);
    for (const auto block : {42, 43, 44}) {
        EXPECT_FALSE(pools[0]->isAllocated(block));
    }
    for (const auto block : {45, 46}) {
        EXPECT_FALSE(pools[1]->isAllocated(block));
    }
    std::map<int64_t, std::vector<size_t>> replayed;
    for (const auto& event : publisher->events) {
        auto& components = replayed[event.block_key];
        if (event.type == KVCacheEventType::BLOCK_ADD) {
            components.push_back(event.group_index);
            std::sort(components.begin(), components.end());
        } else {
            components.erase(std::remove(components.begin(), components.end(), event.group_index), components.end());
            if (components.empty()) {
                replayed.erase(event.block_key);
            }
        }
    }
    EXPECT_EQ(replayed, snapshot.block_groups);
}

TEST_F(BlockTreeCacheTest, OnDemandEvictPreservesRequestHeldFullSibling) {
    for (const size_t target_group : {1u, 2u}) {
        SCOPED_TRACE(target_group);
        const auto               pools = makeStructuralDevicePools(3, "on_demand_non_full");
        std::vector<GroupSetPtr> groups{
            std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pools[0]}, nullptr, nullptr),
            std::make_shared<SWAGroupSet>(1, 1, std::vector<DeviceBlockPoolPtr>{pools[1]}, nullptr, nullptr),
            std::make_shared<LinearGroupSet>(std::vector<DeviceBlockPoolPtr>{pools[2]}, nullptr, nullptr)};
        initializeSingleMemberGroupSets(groups, pools);
        const std::string target_tag = groups[target_group]->groupTags().front();
        auto              cache      = makeBlockTreeCacheForTest(std::move(groups));
        auto              publisher  = std::make_shared<RecordingCachePublisher>();
        cache->setEventPublisher(publisher, {"group0", "group1", "group2"});

        std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(pools.size()));
        for (size_t group_id = 0; group_id < pools.size(); ++group_id) {
            resources[0][group_id].device_blocks = {pools[group_id]->malloc().value()};
        }
        cache->insert({100}, resources, Tier::DEVICE);
        ASSERT_EQ(cache->logicalCacheSnapshot().block_groups,
                  (std::map<int64_t, std::vector<size_t>>{{100, {0, 1, 2}}}));
        auto match = cache->match({100});
        ASSERT_EQ(match.matched_device_blocks, 1u);
        releaseRequestRefsForTest(*cache, match.matched_device_resources);

        const BlockIdxType full_block   = resources[0][0].device_blocks.front();
        const BlockIdxType target_block = resources[0][target_group].device_blocks.front();
        const size_t       free_before  = pools[target_group]->freeBlocksNum();
        const size_t       event_count  = publisher->events.size();
        pools[0]->incRef(full_block);
        pools[target_group]->incRef(target_block);
        EXPECT_EQ(cache->evictForGroup(target_tag, 1), 0);
        pools[target_group]->decRef(target_block);
        EXPECT_FALSE(BlockTreeCacheTestPeer::evictOneForGroupSetForTest(*cache, target_group, Tier::DEVICE, false));
        EXPECT_EQ(pools[target_group]->freeBlocksNum(), free_before);
        EXPECT_EQ(publisher->events.size(), event_count);

        ASSERT_EQ(cache->evictForGroup(target_tag, 1), 1);
        EXPECT_EQ(pools[target_group]->freeBlocksNum(), free_before + 1);
        EXPECT_FALSE(pools[target_group]->isAllocated(target_block));
        const auto path = cache->tree()->findNode({100});
        ASSERT_EQ(path.size(), 1u);
        const auto&  retained    = path.front()->group_set_resources;
        const size_t other_group = target_group == 1 ? 2 : 1;
        EXPECT_FALSE(retained[target_group].hasTier(Tier::DEVICE));
        EXPECT_EQ(retained[0].device_blocks, resources[0][0].device_blocks);
        EXPECT_EQ(retained[other_group].device_blocks, resources[0][other_group].device_blocks);
        EXPECT_EQ(pools[0]->treeRefCount(full_block), 1u);
        EXPECT_TRUE(pools[0]->hasRequestRef(full_block));
        EXPECT_EQ(pools[other_group]->treeRefCount(resources[0][other_group].device_blocks.front()), 1u);
        EXPECT_EQ(cache->logicalCacheSnapshot().block_groups,
                  (std::map<int64_t, std::vector<size_t>>{{100, {0, other_group}}}));
        ASSERT_EQ(publisher->events.size(), event_count + 1);
        EXPECT_EQ(publisher->events.back().type, KVCacheEventType::BLOCK_DELETE);
        EXPECT_EQ(publisher->events.back().group_index, target_group);
        EXPECT_EQ(publisher->events.back().block_key, 100);
        EXPECT_EQ(cache->match({100}).matched_device_blocks, 0u);
        pools[0]->decRef(full_block);
    }
}

TEST_F(BlockTreeCacheTest, EventPublicationRequiresEveryMemberOfSharedGroupSet) {
    auto pools = std::vector<DeviceBlockPoolPtr>{makeStructuralDevicePool(0), makeStructuralDevicePool(1)};
    auto group = std::make_shared<FullGroupSet>(pools, nullptr, nullptr);
    initializeTestGroupSet(group, pools);
    auto cache     = makeBlockTreeCacheForTest({group});
    auto publisher = std::make_shared<RecordingCachePublisher>();
    cache->setEventPublisher(publisher, {"group1", "group0"});

    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42, 43};
    cache->insert({100}, resources, Tier::DEVICE);
    const auto complete = cache->logicalCacheSnapshot();
    EXPECT_EQ(complete.block_groups, (std::map<int64_t, std::vector<size_t>>{{100, {0, 1}}}));
    ASSERT_EQ(publisher->events.size(), 2u);

    TreeNode*                      node = cache->tree()->findNode({100}).front();
    const std::vector<BlockIdList> incomplete_values{{42}, {42, NULL_BLOCK_IDX}, {NULL_BLOCK_IDX, 43}};
    for (const auto& incomplete : incomplete_values) {
        const size_t    event_count = publisher->events.size();
        KVCacheSnapshot incomplete_snapshot;
        KVCacheSnapshot restored_snapshot;
        {
            std::lock_guard<std::mutex> lock(cache->mutex_);
            auto&                       resource = node->group_set_resources[0];
            // Keep pool ownership intact while checking partial member representations.
            resource.device_blocks = incomplete;
            cache->tree()->refreshPublishedState(node);
            incomplete_snapshot    = cache->tree()->logicalCacheSnapshot();
            resource.device_blocks = resources[0][0].device_blocks;
            cache->tree()->refreshPublishedState(node);
            restored_snapshot = cache->tree()->logicalCacheSnapshot();
        }
        EXPECT_TRUE(incomplete_snapshot.block_groups.empty());
        EXPECT_EQ(restored_snapshot.block_groups, complete.block_groups);
        ASSERT_EQ(publisher->events.size(), event_count + 4);
        for (size_t member = 0; member < 2; ++member) {
            const auto& removed = publisher->events[event_count + member];
            EXPECT_EQ(removed.type, KVCacheEventType::BLOCK_DELETE);
            EXPECT_EQ(removed.block_key, 100);
            EXPECT_EQ(removed.group_index, member);
            const auto& restored = publisher->events[event_count + 2 + member];
            EXPECT_EQ(restored.type, KVCacheEventType::BLOCK_ADD);
            EXPECT_EQ(restored.block_key, 100);
            EXPECT_EQ(restored.group_index, member);
        }
    }

    const size_t event_count = publisher->events.size();
    EXPECT_EQ(cache->evictForGroup("group0", 1), 1);
    EXPECT_TRUE(cache->logicalCacheSnapshot().block_groups.empty());
    ASSERT_EQ(publisher->events.size(), event_count + 2);
    for (size_t member = 0; member < 2; ++member) {
        EXPECT_EQ(publisher->events[event_count + member].type, KVCacheEventType::BLOCK_DELETE);
        EXPECT_EQ(publisher->events[event_count + member].group_index, member);
    }
}

TEST_F(BlockTreeCacheTest, EventPublicationPersistsDuringEvictionAndAfterFailure) {
    auto publisher = std::make_shared<RecordingCachePublisher>();
    cache_->setEventPublisher(publisher, {"group0"});
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    cache_->insert({100}, resources, Tier::DEVICE);
    TreeNode*                node = cache_->tree()->findNode({100}).front();
    const TransferDescriptor desc(node, 0, 0, Tier::DEVICE, Tier::HOST, {42}, /*initial_owner=*/true);
    {
        std::lock_guard<std::mutex> lock(cache_->mutex_);
        reserveEvictionSourceForTest(cache_->evictor_, desc);
    }
    EXPECT_EQ(cache_->logicalCacheSnapshot().block_groups, (std::map<int64_t, std::vector<size_t>>{{100, {0}}}));
    {
        std::lock_guard<std::mutex> lock(cache_->mutex_);
        cache_->evictor_.restoreSource({desc});
    }
    EXPECT_EQ(cache_->logicalCacheSnapshot().block_groups, (std::map<int64_t, std::vector<size_t>>{{100, {0}}}));
    ASSERT_EQ(publisher->events.size(), 1u);
}

TEST_F(BlockTreeCacheTest, EventSnapshotRemainsAuthoritativeWhenTransportQueueIsFull) {
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {42};
    cache_->insert({100}, resources, Tier::DEVICE);
    auto publisher    = std::make_shared<RecordingCachePublisher>();
    publisher->result = PublishResult::QUEUE_FULL;
    cache_->setEventPublisher(publisher, {"group0"});
    EXPECT_EQ(cache_->logicalCacheSnapshot().block_groups, (std::map<int64_t, std::vector<size_t>>{{100, {0}}}));
    const auto version = cache_->logicalCacheSnapshot().version;
    cache_->evictForGroup("group0", 1);
    EXPECT_TRUE(cache_->logicalCacheSnapshot().block_groups.empty());
    EXPECT_GT(cache_->logicalCacheSnapshot().version, version);
    cache_->setEventPublisher(nullptr, {});
    const auto count              = publisher->events.size();
    resources[0][0].device_blocks = {43};  // Block 42 was released by the eviction.
    cache_->insert({200}, resources, Tier::DEVICE);
    EXPECT_EQ(publisher->events.size(), count);
}

TEST_F(BlockTreeCacheTest, EventPublicationExcludesHostAndCancelledLoad) {
    auto cache     = makeHostOnlyLoadCache(makeStructuralDevicePools(1, "event_host"));
    auto publisher = std::make_shared<RecordingCachePublisher>();
    cache->setEventPublisher(publisher, {"group0"});
    const auto keys_snapshot = cache->getKeySnapshot();
    EXPECT_EQ(keys_snapshot.keys, (CacheKeysType{200}));
    EXPECT_TRUE(cache->getKeySnapshot(keys_snapshot.version).keys.empty());
    EXPECT_EQ(cache->getKeySnapshot(-1).keys, keys_snapshot.keys);
    EXPECT_EQ(cache->getKeySnapshot(keys_snapshot.version + 1).keys, keys_snapshot.keys);
    EXPECT_TRUE(cache->logicalCacheSnapshot().block_groups.empty());
    auto result  = cache->match({200});
    auto context = takeLoadContext(result);
    ASSERT_NE(context, nullptr);
    EXPECT_TRUE(cache->logicalCacheSnapshot().block_groups.empty());
    context.reset();
    releaseRequestRefsForTest(*cache, result.matched_device_resources);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_TRUE(cache->logicalCacheSnapshot().block_groups.empty());
    EXPECT_TRUE(publisher->events.empty());
}

}  // namespace
}  // namespace rtp_llm
