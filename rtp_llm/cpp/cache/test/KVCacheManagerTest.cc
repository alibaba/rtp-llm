#include <gtest/gtest.h>
#include <unordered_map>
#include "rtp_llm/cpp/cache/test/TestLayoutSpec.h"

#include <chrono>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <algorithm>
#include <limits>
#include <string>
#include <thread>
#include <rapidjson/document.h>

#include "kmonitor/client/MetricsReporter.h"
#include "kmonitor/client/core/MetricsData.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/distribute/context_parallel/CpManager.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/events/KVCacheEventReporter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/LinearGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/SWAGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferRequestConverter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferCompletionQuery.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferCompletionCleanup.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/FrozenTaskRecovery.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/MultiRankBlockTransferEngine.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/PerRankBlockTransferEngine.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/testing/KVCacheTestUtils.h"
#include "rtp_llm/cpp/cache/DeviceBlockPoolConfigHelper.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/test/BlockPoolTestHelper.h"
#include "rtp_llm/cpp/config/ModelConfig.h"
#include "rtp_llm/cpp/config/StaticConfig.h"
#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "rtp_llm/cpp/model_rpc/BroadcastManager.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

namespace test {
using block_tree_cache_test::BlockTreeCacheTestPeer;

namespace {
constexpr int                  kDsv4PoolNum = 7;
const std::vector<std::string> kDsv4Tags    = {
    "swa_kv", "csa_kv", "indexer_kv", "indexer_state", "csa_state", "hca_kv", "hca_state"};

double snapshotUnfreezeBlocks(const kmonitor::MetricsReporterPtr& reporter,
                              const std::string& pool_name, Tier tier, const char* backend) {
    kmonitor::MetricsTags tags("pool_name", pool_name);
    tags.AddTag("tier", tierName(tier));
    tags.AddTag("backend", backend);
    tags.AddTag("forced", "false");
    auto* metric = reporter->getMetricsGroup<RtpLLMCachePoolMetrics>()->unfreeze_blocks_qps_metric;
    auto* series = metric->DeclareMetric(&tags);
    kmonitor::MetricsRecord record(nullptr, nullptr, 0);
    series->Snapshot(&record, 1000);
    EXPECT_TRUE(metric->UndeclareMetric(series));
    EXPECT_EQ(record.Values().size(), 1u);
    if (record.Values().empty())
        return -1;
    EXPECT_NE(record.Values().front()->Name().find("rtp_llm_kv_cache_unfreeze_blocks_qps"), std::string::npos);
    return std::stod(record.Values().front()->Value());
}

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value): name_(name) {
        const char* old_value = std::getenv(name_);
        if (old_value != nullptr) {
            old_value_ = old_value;
            had_value_ = true;
        }
        setenv(name_, value, 1);
    }

    ~ScopedEnvVar() {
        if (had_value_) {
            setenv(name_, old_value_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }

private:
    const char* name_;
    std::string old_value_;
    bool        had_value_ = false;
};

}  // namespace

class KVCacheManagerTest: public ::testing::Test {
protected:
    void SetUp() override {
        old_core_dump_on_exception_                  = StaticConfig::user_ft_core_dump_on_exception;
        StaticConfig::user_ft_core_dump_on_exception = false;
        rtp_llm::initLogger();
        createDevice();
    }

    void TearDown() override {
        StaticConfig::user_ft_core_dump_on_exception = old_core_dump_on_exception_;
    }

private:
    bool old_core_dump_on_exception_{false};
};

namespace {
// Real page pools and retainDecodeEndpoint, without a model writer or SDK.
// These cases prove pin/owner behavior, not STATE contents or kernel ranges.
struct EndpointHoldFixture {
    std::shared_ptr<KVCacheManager> manager;
    std::vector<std::string> tags;
    std::unordered_map<std::string, DeviceBlockPoolPtr> pools;
    std::vector<std::pair<DeviceBlockPoolPtr, BlockIdxType>> allocated;
    torch::Tensor ids;

    EndpointHoldFixture() {
        CacheConfig config;
        config.dtype = DataType::TYPE_FP16;
        config.layer_num = 3;
        config.seq_size_per_block = 4;
        auto full = defaultCacheGroupPolicy(CacheGroupType::FULL);
        auto tail = defaultCacheGroupPolicy(CacheGroupType::SWA);
        tail.enable_prefix_reuse = true;
        tail.sliding_window_size = 4;
        config.fromGroupedSpecs({makeMhaSpec("full", 4, config.dtype, 1, 1),
                                 makeMhaSpec("state", 4, config.dtype, 1, 1),
                                 makeMhaSpec("swa", 4, config.dtype, 1, 1)},
                                {{0}, {1}, {2}}, {CacheGroupType::FULL, CacheGroupType::SWA, CacheGroupType::SWA},
                                {"full", "state", "swa"}, {full, tail, tail});
        config.finalizeBlockNums(16, RuntimeConfig{});
        ParallelismConfig parallel;
        parallel.role_type = RoleType::DECODE;
        parallel.prefill_cp_config.prefill_cp_size = 1;
        manager = std::make_shared<KVCacheManager>(config, false, nullptr, KVCacheConfig{}, parallel);
        if (!manager->init()) throw std::runtime_error("endpoint test manager init failed");
        tags = manager->cacheConfig().groupTags();
        ids = torch::full({static_cast<int64_t>(tags.size()), 1, 4}, NULL_BLOCK_IDX, torch::kInt32);
        const auto& group_pools = manager->coordinator_manager_->groupBlockPools();
        for (size_t group = 0; group < tags.size(); ++group) {
            const auto pool = group_pools.at(group);
            pools.emplace(tags[group], pool);
            for (size_t slot = 0; slot < 4; ++slot) {
                const auto block = pool->malloc();
                if (!block) throw std::runtime_error("endpoint test page allocation failed");
                pool->incRef(*block, DeviceBlockRefType::REQUEST);
                allocated.emplace_back(pool, *block);
                ids.data_ptr<int32_t>()[group * 4 + slot] = *block;
            }
        }
    }
    ~EndpointHoldFixture() {
        for (const auto& value : allocated) value.first->decRef(value.second, DeviceBlockRefType::REQUEST);
    }
    BlockIdxType block(const std::string& tag, size_t slot) const {
        const auto group = std::find(tags.begin(), tags.end(), tag) - tags.begin();
        return ids.data_ptr<int32_t>()[group * 4 + slot];
    }
    uint32_t refs(const std::string& tag, size_t slot) const { return pools.at(tag)->refCount(block(tag, slot)); }
    std::vector<uint32_t> refs() const {
        std::vector<uint32_t> result;
        for (const auto& value : allocated) result.push_back(value.first->refCount(value.second));
        return result;
    }
    std::shared_ptr<const DecodeEndpoint> capture(size_t end, const std::shared_ptr<const DecodeEndpoint>& previous = {},
                                                 bool defer_writer_wait = false) {
        return manager->retainDecodeEndpoint(ids, tags, 0, end, previous, defer_writer_wait);
    }
};
} // namespace

TEST_F(KVCacheManagerTest, PDLoadPinsOnlyPlannedPrivatePhysicalPagesAndRollsBackOnFailure) {
    EndpointHoldFixture     f;
    BatchKVCacheResource    resource;
    PDLoadDestinationBlocks targets;
    resource.resetBatchSize(1);
    resource.initGroups(f.manager->cacheConfig().topologyPtr());
    for (const auto& tag : f.tags) {
        resource.setBatchBlocks(0, tag, {f.block(tag, 0), NULL_BLOCK_IDX, f.block(tag, 1), f.block(tag, 2)});
        // Multiple planned regions on a page share the same connector ref.
        targets[tag] = {f.block(tag, 1), NULL_BLOCK_IDX, f.block(tag, 1), f.block(tag, 2)};
        f.pools.at(tag)->incTreeRef(f.block(tag, 0), BlockTreeRefType::CACHE);
    }
    const auto& rows     = resource.cacheResource(0).groupBlockIds();
    const auto  baseline = f.refs();
    auto        hold     = f.manager->holdPDLoadDestination(rows, targets);
    ASSERT_TRUE(hold);
    for (const auto& tag : f.tags) {
        EXPECT_EQ(f.pools.at(tag)->referencedBlocksNum(DeviceBlockRefType::PD_CONNECTOR), 2u);
        EXPECT_EQ(f.refs(tag, 0), 2u);  // Shared read-only prefix remained unpinned.
        EXPECT_EQ(f.refs(tag, 1), 2u);
        EXPECT_EQ(f.refs(tag, 2), 2u);
        EXPECT_EQ(hold->blockIdsSnapshot().blocks(tag), rows.blocks(tag));
        EXPECT_EQ(hold->protectedPositions().at(tag), (std::vector<int32_t>{2, 3}));
        EXPECT_EQ(rows.blocks(tag).front(), f.block(tag, 0));
    }
    hold.reset();
    EXPECT_EQ(f.refs(), baseline);
    auto empty = f.manager->holdPDLoadDestination(rows, {});  // Full prefix hit with no writes.
    ASSERT_TRUE(empty);
    for (const auto& tag : f.tags) {
        EXPECT_EQ(empty->blockIdsSnapshot().blocks(tag), rows.blocks(tag));
    }
    EXPECT_TRUE(empty->protectedPositions().empty());

    const auto& tag = f.tags.back();
    targets[tag].push_back(f.block(tag, 0));  // Shared cache page cannot be a write target.
    EXPECT_FALSE(f.manager->holdPDLoadDestination(rows, targets));
    EXPECT_EQ(f.refs(), baseline);
    targets[tag].back() = f.block(tag, 3);  // Allocated, but absent from this request's map.
    EXPECT_FALSE(f.manager->holdPDLoadDestination(rows, targets));
    EXPECT_EQ(f.refs(), baseline);
    targets[tag].back() = f.block(tag, 2);
    f.pools.at(tag)->incRef(f.block(tag, 2), DeviceBlockRefType::REQUEST);
    EXPECT_FALSE(f.manager->holdPDLoadDestination(rows, targets));
    f.pools.at(tag)->decRef(f.block(tag, 2), DeviceBlockRefType::REQUEST);
    EXPECT_EQ(f.refs(), baseline);
    for (const auto& group : f.tags) {
        f.pools.at(group)->decTreeRef(f.block(group, 0), BlockTreeRefType::CACHE);
    }
}

TEST_F(KVCacheManagerTest, PDLoadOwnsBackingUntilLastWriterReleasesItsReference) {
    std::weak_ptr<DeviceBlockPool>         pool;
    std::shared_ptr<PDLoadDestinationHold> last_writer;
    BlockIdxType                           block = NULL_BLOCK_IDX;
    {
        EndpointHoldFixture  f;
        BatchKVCacheResource resource;
        resource.resetBatchSize(1);
        resource.initGroups(f.manager->cacheConfig().topologyPtr());
        const auto& tag = f.tags.front();
        pool            = f.pools.at(tag);
        block           = f.block(tag, 0);
        resource.setBatchBlocks(0, tag, {block});
        last_writer = f.manager->holdPDLoadDestination(resource.cacheResource(0).groupBlockIds(), {{tag, {block}}});
        ASSERT_TRUE(last_writer);
    }
    auto backing = pool.lock();
    ASSERT_TRUE(backing);
    EXPECT_FALSE(backing->hasRequestRef(block));
    EXPECT_FALSE(backing->isFrozen(block));
    EXPECT_TRUE(backing->isAllocated(block));
    last_writer.reset();
    EXPECT_FALSE(backing->isAllocated(block));
    backing.reset();
    EXPECT_TRUE(pool.expired());
}

TEST_F(KVCacheManagerTest, EndpointFullHoldsShareAcrossBoundariesAndBothReleaseOrders) {
    for (const bool defer_writer_wait : {false, true})
    for (const bool reversed : {false, true}) {
        EndpointHoldFixture f;
        const auto baseline = f.refs();
        auto first = f.capture(4);
        ASSERT_TRUE(first);
        auto second = f.capture(8, first, defer_writer_wait);
        ASSERT_TRUE(second);
        auto third = f.capture(12, second, defer_writer_wait);
        ASSERT_TRUE(third);
        EXPECT_EQ(first->pages.at("full").at(0), second->pages.at("full").at(0));
        EXPECT_EQ(second->pages.at("full").at(1), third->pages.at("full").at(1));
        EXPECT_EQ(f.refs("full", 0), 2u);
        EXPECT_EQ(f.refs("full", 1), 2u);
        EXPECT_EQ(f.refs("full", 2), 2u);
        for (const auto& tag : {"state", "swa"}) {
            EXPECT_EQ(f.refs(tag, 0), 2u);
            EXPECT_EQ(f.refs(tag, 1), 2u);
            EXPECT_EQ(f.refs(tag, 2), 2u);
        }
        std::weak_ptr<const DecodeEndpoint::PageHold> old_state = second->pages.at("state").at(0);
        second.reset();
        EXPECT_TRUE(old_state.expired()); // No chain retaining old endpoint STATE/SWA.
        EXPECT_EQ(f.refs("state", 1), 1u);
        EXPECT_EQ(f.refs("swa", 1), 1u);
        if (reversed) {
            third.reset();
            EXPECT_EQ(f.refs("full", 0), 2u);
            EXPECT_EQ(f.refs("full", 1), 1u);
            first.reset();
        } else {
            first.reset();
            EXPECT_EQ(f.refs("full", 0), 2u);
            EXPECT_EQ(f.refs("state", 0), 1u);
            third.reset();
        }
        EXPECT_EQ(f.refs(), baseline);
    }
}

TEST_F(KVCacheManagerTest, EndpointReadsStridedCpuBlockTablesWithoutChangingPagesOrPins) {
    EndpointHoldFixture f;
    const auto baseline = f.refs();
    auto contiguous = f.capture(12);
    ASSERT_TRUE(contiguous);
    auto backing = torch::full({static_cast<int64_t>(f.tags.size()), 4, 2}, NULL_BLOCK_IDX, torch::kInt32);
    auto strided = backing.select(2, 0).unsqueeze(1);
    strided.copy_(f.ids);
    ASSERT_FALSE(strided.is_contiguous());
    f.ids = strided;
    auto endpoint = f.capture(12);
    ASSERT_TRUE(endpoint);
    EXPECT_EQ(endpoint->blocks, contiguous->blocks);
    for (const auto& tag : f.tags)
        EXPECT_EQ(endpoint->pages.at(tag).size(), contiguous->pages.at(tag).size());
    endpoint.reset();
    contiguous.reset();
    EXPECT_EQ(f.refs(), baseline);
}

TEST_F(KVCacheManagerTest, DsparkReleaseSelectsCompleteTerminalStateIndependently) {
    EndpointHoldFixture f;
    const auto baseline = f.refs();
    BatchKVCacheResource resource;
    resource.resetBatchSize(1);
    resource.initGroups(f.manager->cacheConfig().topologyPtr());
    for (const auto& tag : f.tags) {
        BlockIndicesType blocks;
        for (size_t slot = 0; slot < 4; ++slot) blocks.push_back(f.block(tag, slot));
        resource.setBatchBlocks(0, tag, std::move(blocks));
    }
    resource.dspark_decode_publication_unit = 4;
    resource.dspark_release_computed_end = 13;
    auto latest = f.manager->retainReleasedDSparkPages(resource);
    ASSERT_TRUE(latest);
    EXPECT_EQ(latest->end, 12u);
    EXPECT_EQ(latest->blocks.at("state"), (BlockIndicesType{NULL_BLOCK_IDX, NULL_BLOCK_IDX, f.block("state", 2)}));
    EXPECT_EQ(latest->blocks.at("swa"), (BlockIndicesType{NULL_BLOCK_IDX, NULL_BLOCK_IDX, f.block("swa", 2)}));
    EXPECT_EQ(f.refs("full", 0), 2u);
    EXPECT_EQ(f.refs("state", 2), 2u);
    EXPECT_EQ(f.refs("state", 3), 1u); // The incomplete fourth endpoint is never retained.
    latest.reset();
    EXPECT_EQ(f.refs(), baseline);

    // A late backfill or missing SWA slot omits terminal state while keeping FULL prefix.
    resource.dspark_state_backfills["state"][2] = 12;
    auto backfill_omits_state = f.manager->retainReleasedDSparkPages(resource);
    ASSERT_TRUE(backfill_omits_state);
    EXPECT_EQ(backfill_omits_state->end, 12u);
    EXPECT_EQ(backfill_omits_state->blocks.at("state"), (BlockIndicesType(3, NULL_BLOCK_IDX)));
    EXPECT_EQ(backfill_omits_state->blocks.at("swa"), (BlockIndicesType(3, NULL_BLOCK_IDX)));
    backfill_omits_state.reset();

    resource.dspark_state_backfills.clear();
    resource.mutableBlockIds(0, "swa").setAt(2, NULL_BLOCK_IDX);
    auto missing_swa_omits_state = f.manager->retainReleasedDSparkPages(resource);
    ASSERT_TRUE(missing_swa_omits_state);
    EXPECT_EQ(missing_swa_omits_state->end, 12u); // FULL publication is independent from missing state.
    EXPECT_EQ(missing_swa_omits_state->blocks.at("state"), (BlockIndicesType(3, NULL_BLOCK_IDX)));
    EXPECT_EQ(missing_swa_omits_state->blocks.at("swa"), (BlockIndicesType(3, NULL_BLOCK_IDX)));
    missing_swa_omits_state.reset();
    EXPECT_EQ(f.refs(), baseline);

    // Physical-block ring reuse: latest slot owning the reused physical ID passes,
    // while a slot overwritten by a later tail slot (>= end/span) is rejected.
    resource.mutableBlockIds(0, "swa").setAt(0, f.block("swa", 2));
    resource.mutableBlockIds(0, "swa").setAt(2, f.block("swa", 2));
    auto ring_latest_ok = f.manager->retainReleasedDSparkPages(resource);
    ASSERT_TRUE(ring_latest_ok);
    EXPECT_EQ(ring_latest_ok->blocks.at("swa"), (BlockIndicesType{NULL_BLOCK_IDX, NULL_BLOCK_IDX, f.block("swa", 2)}));
    ring_latest_ok.reset();

    resource.mutableBlockIds(0, "swa").setAt(3, f.block("swa", 2));
    auto tail_overwrote = f.manager->retainReleasedDSparkPages(resource);
    ASSERT_TRUE(tail_overwrote);
    EXPECT_EQ(tail_overwrote->blocks.at("swa"), (BlockIndicesType(3, NULL_BLOCK_IDX)));
    tail_overwrote.reset();
    EXPECT_EQ(f.refs(), baseline);

    resource.mutableBlockIds(0, "swa").setAt(0, f.block("swa", 0));
    resource.mutableBlockIds(0, "swa").setAt(3, f.block("swa", 3));
    std::shared_ptr<StorageCompletionAdmission> admission;
    EXPECT_FALSE(f.manager->retainReleasedDSparkPages(resource, &admission));
    EXPECT_FALSE(admission);
    EXPECT_EQ(f.refs(), baseline);
}

TEST_F(KVCacheManagerTest, ReleaseSupportsPostSwapLinearPublicationAndGuardsBoundaries) {
    CacheConfig config;
    config.dtype = DataType::TYPE_FP16;
    config.layer_num = 2;
    config.seq_size_per_block = 4;
    auto full = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto linear = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    linear.enable_prefix_reuse = true;
    config.fromGroupedSpecs({makeMhaSpec("full", 4, config.dtype, 1, 1),
                             makeMhaSpec("linear", 4, config.dtype, 1, 1)},
                            {{0}, {1}}, {CacheGroupType::FULL, CacheGroupType::LINEAR},
                            {"full", "linear"}, {full, linear});
    config.finalizeBlockNums(16, RuntimeConfig{});
    ParallelismConfig parallel;
    parallel.role_type = RoleType::DECODE;
    parallel.prefill_cp_config.prefill_cp_size = 1;
    auto manager = std::make_shared<KVCacheManager>(config, false, nullptr, KVCacheConfig{}, parallel);
    ASSERT_TRUE(manager->init());
    EXPECT_EQ(manager->decodePublicationUnit(), 0u);
    EXPECT_EQ(manager->decodePublicationUnit(/*allow_linear=*/true), 4u);

    auto sharded_parallel = parallel;
    sharded_parallel.prefill_cp_config.prefill_cp_size = 2;
    sharded_parallel.prefill_cp_config.kv_cache_sharded = true;
    auto sharded_manager = std::make_shared<KVCacheManager>(config, false, nullptr, KVCacheConfig{}, sharded_parallel);
    ASSERT_TRUE(sharded_manager->init());
    EXPECT_EQ(sharded_manager->decodePublicationUnit(/*allow_linear=*/true), 0u);

    const auto& group_pools = manager->coordinator_manager_->groupBlockPools();
    std::vector<std::pair<DeviceBlockPoolPtr, BlockIdxType>> allocated;
    allocated.reserve(8);
    struct ScopedDecRef {
        std::vector<std::pair<DeviceBlockPoolPtr, BlockIdxType>>& allocated;
        ~ScopedDecRef() {
            for (const auto& [pool, blk] : allocated) pool->decRef(blk, DeviceBlockRefType::REQUEST);
        }
    } dec_all{allocated};
    auto alloc_blocks = [&](size_t group) {
        BlockIndicesType out;
        for (size_t i = 0; i < 4; ++i) {
            auto blk = group_pools.at(group)->malloc();
            if (!blk) throw std::runtime_error("linear endpoint test malloc failed");
            group_pools.at(group)->incRef(*blk, DeviceBlockRefType::REQUEST);
            allocated.emplace_back(group_pools.at(group), *blk);
            out.push_back(*blk);
        }
        return out;
    };
    const auto full_blocks = alloc_blocks(0);
    const auto linear_blocks = alloc_blocks(1);

    BatchKVCacheResource resource;
    resource.resetBatchSize(1);
    resource.initGroups(manager->cacheConfig().topologyPtr());
    resource.setBatchBlocks(0, "full", full_blocks);
    resource.setBatchBlocks(0, "linear", linear_blocks);
    resource.dspark_decode_publication_unit = 4;
    resource.dspark_release_computed_end = 13;

    auto terminal = manager->retainReleasedDSparkPages(resource);
    ASSERT_TRUE(terminal);
    EXPECT_EQ(terminal->end, 12u);
    EXPECT_EQ(terminal->blocks.at("linear"), (BlockIndicesType{NULL_BLOCK_IDX, NULL_BLOCK_IDX, linear_blocks[2]}));
    terminal.reset();

    // Stop-word clipping inside a speculative packet omits post-swap LINEAR state.
    resource.dspark_release_stop_clipped = true;
    auto clipped = manager->retainReleasedDSparkPages(resource);
    ASSERT_TRUE(clipped);
    EXPECT_EQ(clipped->blocks.at("linear"), (BlockIndicesType(3, NULL_BLOCK_IDX)));
    clipped.reset();
    resource.dspark_release_stop_clipped = false;

    // Decode starting mid-sequence must prove Prefill handoff covered dspark_decode_start.
    resource.dspark_decode_start = 4;
    auto missing_handoff = manager->retainReleasedDSparkPages(resource);
    ASSERT_TRUE(missing_handoff);
    EXPECT_EQ(missing_handoff->blocks.at("linear"), (BlockIndicesType(3, NULL_BLOCK_IDX)));
    missing_handoff.reset();

    resource.recordPrefillComputedEnd(4);
    auto valid_handoff = manager->retainReleasedDSparkPages(resource);
    ASSERT_TRUE(valid_handoff);
    EXPECT_EQ(valid_handoff->blocks.at("linear"), (BlockIndicesType{NULL_BLOCK_IDX, NULL_BLOCK_IDX, linear_blocks[2]}));
    valid_handoff.reset();

    // Backfilled LINEAR hole cannot publish terminal state.
    resource.dspark_state_backfills["linear"][2] = 12;
    auto backfilled = manager->retainReleasedDSparkPages(resource);
    ASSERT_TRUE(backfilled);
    EXPECT_EQ(backfilled->blocks.at("linear"), (BlockIndicesType(3, NULL_BLOCK_IDX)));
    backfilled.reset();
}

TEST_F(KVCacheManagerTest, OrdinaryHostMapCaptureUsesTheSameNativePagesAndPreservesEarlierState) {
    EndpointHoldFixture f;
    const auto baseline = f.refs();
    BatchKVCacheResource resource;
    resource.resetBatchSize(1);
    resource.initGroups(f.manager->cacheConfig().topologyPtr());
    for (const auto& tag : f.tags) {
        BlockIndicesType blocks;
        for (size_t slot = 0; slot < 4; ++slot) blocks.push_back(f.block(tag, slot));
        resource.setBatchBlocks(0, tag, std::move(blocks));
    }
    auto first = f.manager->retainDecodeEndpoint(resource, 4);
    ASSERT_TRUE(first);
    // The original allocator may discard old STATE/SWA table entries. The
    // saved endpoint, not the current stream table, owns their remote source.
    for (const auto& tag : {"state", "swa"}) {
        auto blocks = resource.blocks(0, tag);
        blocks.front() = NULL_BLOCK_IDX;
        resource.setBatchBlocks(0, tag, blocks);
    }
    auto next = f.manager->retainDecodeEndpoint(resource, 8, first);
    ASSERT_TRUE(next);
    auto from_tensor = f.capture(8, first, /*defer_writer_wait=*/true);
    ASSERT_TRUE(from_tensor);
    EXPECT_EQ(next->blocks, from_tensor->blocks);
    EXPECT_EQ(first->pages.at("full").front(), next->pages.at("full").front());
    EXPECT_EQ(f.refs("state", 0), 2u);
    EXPECT_EQ(first->blocks.at("state").front(), f.block("state", 0));
    from_tensor.reset();
    next.reset();
    first.reset();
    EXPECT_EQ(f.refs(), baseline);
    resource.setBatchBlocks(0, "state", {f.block("state", 0)});
    EXPECT_FALSE(f.manager->retainDecodeEndpoint(resource, 8)); // Never wrap a short host map to the wrong page.
    EXPECT_EQ(f.refs(), baseline);
}

TEST_F(KVCacheManagerTest, EndpointRejectsPriorHoldsWithoutAnEngagedPinForTheExactPage) {
    for (int kind = 0; kind < 3; ++kind) {
        EndpointHoldFixture f;
        EndpointHoldFixture other;
        const auto baseline = f.refs(), other_baseline = other.refs();
        auto previous = std::make_shared<DecodeEndpoint>();
        previous->end = 4;
        auto hold = std::make_shared<DecodeEndpoint::PageHold>();
        hold->pool = f.pools.at("full");
        hold->block = f.block("full", 0);
        if (kind == 1) // The token belongs to a different pool.
            hold->pin = other.pools.at("full")->pinForRemotePublication(other.block("full", 0));
        else if (kind == 2) // Same pool, but a different block's token is no proof.
            hold->pin = f.pools.at("full")->pinForRemotePublication(f.block("full", 1));
        previous->pages["full"].push_back(hold);
        auto endpoint = f.capture(4, previous);
        ASSERT_TRUE(endpoint);
        EXPECT_NE(endpoint->pages.at("full").at(0), hold);
        EXPECT_TRUE(endpoint->pages.at("full").at(0)->pin);
        EXPECT_EQ(f.refs("full", 0), 2u); // Fresh pin, even though the synthetic hold claims this page.
        endpoint.reset(); previous.reset(); hold.reset();
        EXPECT_EQ(f.refs(), baseline);
        EXPECT_EQ(other.refs(), other_baseline);
    }
}

TEST_F(KVCacheManagerTest, EndpointPhysicalRemapAndLocalTailPagesAreNotShared) {
    EndpointHoldFixture f;
    const auto baseline = f.refs();
    auto first = f.capture(4);
    ASSERT_TRUE(first);
    const auto old_full = f.block("full", 0);
    const auto full_group = std::find(f.tags.begin(), f.tags.end(), "full") - f.tags.begin();
    f.ids.data_ptr<int32_t>()[full_group * 4] = f.block("full", 3);
    auto remapped = f.capture(4, first);
    ASSERT_TRUE(remapped);
    EXPECT_NE(first->pages.at("full").at(0), remapped->pages.at("full").at(0));
    EXPECT_EQ(f.pools.at("full")->refCount(old_full), 2u);
    EXPECT_EQ(f.refs("full", 3), 2u);
    for (const auto& tag : {"state", "swa"}) {
        EXPECT_NE(first->pages.at(tag).at(0), remapped->pages.at(tag).at(0));
        EXPECT_EQ(f.refs(tag, 0), 3u);
    }
    first.reset();
    EXPECT_EQ(f.pools.at("full")->refCount(old_full), 1u);
    EXPECT_EQ(f.refs("state", 0), 2u);
    remapped.reset();
    EXPECT_EQ(f.refs(), baseline);
}

TEST_F(KVCacheManagerTest, EndpointPoolIdentityAndPreviousEndBoundSharing) {
    EndpointHoldFixture first_pool;
    EndpointHoldFixture other_pool;
    const auto first_baseline = first_pool.refs(), other_baseline = other_pool.refs();
    ASSERT_NE(first_pool.pools.at("full").get(), other_pool.pools.at("full").get());
    ASSERT_EQ(first_pool.block("full", 0), other_pool.block("full", 0));
    auto first = first_pool.capture(4);
    ASSERT_TRUE(first);
    auto other = other_pool.capture(4, first);
    ASSERT_TRUE(other);
    EXPECT_NE(first->pages.at("full").at(0), other->pages.at("full").at(0));
    EXPECT_EQ(first_pool.refs("full", 0), 2u);
    EXPECT_EQ(other_pool.refs("full", 0), 2u);
    other.reset();
    EXPECT_EQ(other_pool.refs(), other_baseline);
    auto longer = first_pool.capture(8, first);
    ASSERT_TRUE(longer);
    auto shorter = first_pool.capture(4, longer);
    ASSERT_TRUE(shorter);
    EXPECT_NE(shorter->pages.at("full").at(0), longer->pages.at("full").at(0));
    EXPECT_EQ(first_pool.refs("full", 0), 3u);
    shorter.reset(); longer.reset(); first.reset();
    EXPECT_EQ(first_pool.refs(), first_baseline);
}

TEST_F(KVCacheManagerTest, EndpointPartialFailureRollsBackFreshPinsAndKeepsSharedHolds) {
    for (const bool null_id : {false, true}) {
        EndpointHoldFixture f;
        auto first = f.capture(4);
        ASSERT_TRUE(first);
        const auto before = f.refs();
        const auto last = f.tags.size() - 1;
        BlockIdxType unavailable = NULL_BLOCK_IDX;
        if (!null_id) {
            const auto pool = f.pools.at(f.tags.back());
            const auto block = pool->malloc();
            ASSERT_TRUE(block);
            pool->incRef(*block, DeviceBlockRefType::REQUEST);
            pool->decRef(*block, DeviceBlockRefType::REQUEST);
            EXPECT_FALSE(pool->isAllocated(*block));
            unavailable = *block; // Valid index, but no allocated page.
        }
        f.ids.data_ptr<int32_t>()[last * 4 + 1] = unavailable;
        EXPECT_FALSE(f.capture(8, first));
        EXPECT_EQ(f.refs(), before);
        EXPECT_EQ(f.refs("full", 0), 2u);
    }
}

static void assertBlockBytesEq(const std::shared_ptr<rtp_llm::KVCacheManager>& cache_manager,
                               int                                             layer_id,
                               int                                             block_id,
                               const std::vector<int8_t>&                      expected) {
    auto addr_info = cache_manager->convertIndexToAddr(block_id, layer_id);
    ASSERT_NE(addr_info.kv_addr, nullptr);
    auto dev_t = torch::from_blob(
        addr_info.kv_addr, {(int64_t)expected.size()}, torch::TensorOptions(torch::kInt8).device(torch::kCUDA));
    auto        host_t = dev_t.cpu();
    const auto* ptr    = host_t.data_ptr<int8_t>();
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(ptr[i], expected[i]) << "mismatch at byte " << i << " layer=" << layer_id << " block=" << block_id;
    }
}

static void assertScaleEq(const std::shared_ptr<rtp_llm::KVCacheManager>& cache_manager,
                          int                                             layer_id,
                          int                                             block_id,
                          const std::vector<float>&                       expected_k,
                          const std::vector<float>&                       expected_v) {
    auto addr_info = cache_manager->convertIndexToAddr(block_id, layer_id);
    ASSERT_NE(addr_info.kv_scale_addr, nullptr);
    ASSERT_EQ(expected_k.size(), expected_v.size());

    const size_t kv_scale_stride_bytes = cache_manager->cacheConfig().group("default").kvScaleStrideBytes();
    ASSERT_GT(kv_scale_stride_bytes, 0u);
    const size_t kv_scale_block_bytes = kv_scale_stride_bytes / 2;
    void*        v_scale_addr = static_cast<void*>(static_cast<char*>(addr_info.kv_scale_addr) + kv_scale_block_bytes);

    auto dev_k_t = torch::from_blob(addr_info.kv_scale_addr,
                                    {(int64_t)expected_k.size()},
                                    torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
    auto dev_v_t = torch::from_blob(
        v_scale_addr, {(int64_t)expected_v.size()}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));

    auto host_k_t = dev_k_t.cpu();
    auto host_v_t = dev_v_t.cpu();

    const float* k_ptr = host_k_t.data_ptr<float>();
    const float* v_ptr = host_v_t.data_ptr<float>();
    for (size_t i = 0; i < expected_k.size(); ++i) {
        ASSERT_FLOAT_EQ(k_ptr[i], expected_k[i])
            << "k scale mismatch i=" << i << " layer=" << layer_id << " block=" << block_id;
        ASSERT_FLOAT_EQ(v_ptr[i], expected_v[i])
            << "v scale mismatch i=" << i << " layer=" << layer_id << " block=" << block_id;
    }
}

static ModelConfig makeDSV4ManagerFlashModelConfig() {
    ModelConfig mc;
    mc.num_layers                   = 43;
    mc.hidden_size                  = 4096;
    mc.attn_config.head_num         = 64;
    mc.attn_config.kv_head_num      = 1;
    mc.attn_config.size_per_head    = 512;
    mc.attn_config.rope_head_dim    = 64;
    mc.attn_config.sliding_window   = 128;
    mc.attn_config.indexer_head_dim = 128;
    mc.attn_config.indexer_head_num = 64;
    mc.attn_config.indexer_topk     = 512;
    mc.attn_config.o_groups         = 8;
    mc.attn_config.o_lora_rank      = 1024;
    mc.attn_config.tokens_per_block = 128;
    std::vector<int> ratios         = {0, 0};
    for (int i = 2; i < 43; i++) {
        ratios.push_back((i % 2 == 0) ? 4 : 128);
    }
    ratios.push_back(0);
    mc.attn_config.layer_compress_ratios               = ratios;
    mc.hybrid_attention_config.enable_hybrid_attention = true;
    setDsv4KvCacheSpecs(mc, ratios);
    return mc;
}

static void setGroupBlockNumsForTest(CacheConfig&                    config,
                                     const std::vector<std::string>& tags,
                                     const std::vector<uint32_t>&    block_nums) {
    std::vector<size_t> kv_strides;
    std::vector<size_t> scale_strides;
    kv_strides.reserve(static_cast<size_t>(config.groupNums()));
    scale_strides.reserve(static_cast<size_t>(config.groupNums()));
    for (const auto& tag : tags) {
        kv_strides.push_back(config.group(tag).kvBlockStrideBytes());
        scale_strides.push_back(config.group(tag).kvScaleStrideBytes());
    }
    rtp_llm::test::setGroupBlockLayout(config, tags, block_nums, kv_strides, scale_strides);
}

static CacheConfig makeCompactDSV4ManagerConfig(uint32_t block_num = 16) {
    ParallelismConfig pc;
    auto              mc = makeDSV4ManagerFlashModelConfig();
    setDsv4ExplicitPoolBlocks(mc, "hca_state", 0);
    auto config = CacheConfigCreator::createWarmupConfig(mc, pc, 0);
    setGroupBlockNumsForTest(
        config, config.groupTags(), std::vector<uint32_t>(static_cast<size_t>(config.groupNums()), block_num));
    return config;
}

static bool isFullGroup(const CacheConfig& config, const std::string& tag) {
    return config.group(tag).policy.group_type == CacheGroupType::FULL;
}

static bool isHcaStateGroup(const CacheConfig& config, const std::string& tag) {
    return config.group(tag).tag == "hca_state";
}

static std::vector<std::string> dsv4GroupTagsByType(const CacheConfig& config, CacheGroupType type) {
    std::vector<std::string> tags;
    for (const auto& group : config.groups()) {
        if (group.policy.group_type == type) {
            tags.push_back(group.tag);
        }
    }
    return tags;
}

static std::vector<std::string> dsv4FixedTailGroupTags(const CacheConfig& config) {
    std::vector<std::string> tags;
    for (const auto& group : config.groups()) {
        if (group.policy.group_type != CacheGroupType::FULL) {
            tags.push_back(group.tag);
        }
    }
    return tags;
}

static int dsv4ActiveTailBlocks(const CacheConfig& config, const std::string& tag) {
    return isHcaStateGroup(config, tag) ? 1 : 2;
}

static DeviceBlockPoolPtr poolForTag(const CoordinatorCacheManager& allocator, const std::string& tag) {
    for (const auto& group : allocator.cacheGroups()) {
        if (group->tag() == tag) {
            return group->blockPool();
        }
    }
    throw std::runtime_error("missing test pool for tag " + tag);
}

static void expectDsv4SwaAllocatedBlocks(const CacheConfig&      config,
                                         const BlockIndicesType& blocks,
                                         const std::string&      tag,
                                         const std::string&      label,
                                         bool                    enable_reuse_cache = false) {
    const int tail_blocks = enable_reuse_cache && config.group(tag).policy.enable_prefix_reuse ?
                                config.reuse_cache_tail_blocks :
                                dsv4ActiveTailBlocks(config, tag);
    const int tail_begin  = std::max(static_cast<int>(blocks.size()) - tail_blocks, 0);
    for (int i = 0; i < static_cast<int>(blocks.size()); ++i) {
        const bool should_allocate = i >= tail_begin;
        if (should_allocate) {
            EXPECT_FALSE(isNullBlockIdx(blocks[static_cast<size_t>(i)])) << label << " group " << tag << " pos " << i;
        } else {
            EXPECT_TRUE(isNullBlockIdx(blocks[static_cast<size_t>(i)])) << label << " group " << tag << " pos " << i;
        }
    }
}

// Creates an intentionally tight DSV4 config for eviction stress tests: FULL
// groups use a large paged pool, while SWA groups use a small independent pool.
static CacheConfig makeDSV4ConfigWithConcurrencyPool(uint32_t full_block_num, uint32_t swa_batch_size) {
    ParallelismConfig pc;
    auto              mc = makeDSV4ManagerFlashModelConfig();
    setDsv4ExplicitPoolBlocks(mc, "hca_state", 0);
    auto                          config = CacheConfigCreator::createWarmupConfig(mc, pc, 0);
    std::vector<CacheGroupPolicy> policies;
    for (const auto& group : config.topology().groups()) {
        policies.push_back(group.policy);
    }
    for (auto& policy : policies) {
        if (policy.group_type == CacheGroupType::SWA) {
            policy.explicit_block_num = 2u * swa_batch_size;
        }
    }
    setTestGroupPolicies(config, policies);
    std::vector<uint32_t> block_nums(static_cast<size_t>(config.groupNums()), full_block_num);
    for (int gid = 0; gid < config.groupNums(); ++gid) {
        block_nums[static_cast<size_t>(gid)] =
            isFullGroup(config, config.groupTags()[gid]) ? full_block_num : (2u * swa_batch_size);
    }
    setGroupBlockNumsForTest(config, config.groupTags(), block_nums);
    return config;
}

static CacheConfig
makeProductionDSV4Config(uint32_t full_block_num, uint32_t max_concurrency, uint32_t hca_state_pool_blocks = 4) {
    ParallelismConfig pc;
    RuntimeConfig     runtime_config;
    KVCacheConfig     kv_cache_config;
    kv_cache_config.test_block_num = full_block_num;
    auto mc                        = makeDSV4ManagerFlashModelConfig();
    setDsv4ExplicitPoolBlocks(mc, "hca_state", hca_state_pool_blocks);
    runtime_config.max_generate_batch_size                      = max_concurrency;
    runtime_config.fifo_scheduler_config.max_context_batch_size = max_concurrency;
    auto       config    = CacheConfigCreator::createConfig(mc, pc, kv_cache_config);
    const auto candidate = CacheConfigCreator::computeLocalBlockNum(config, mc, runtime_config, kv_cache_config, pc);
    return rtp_llm::test::finalizeCacheConfig(std::move(config), candidate);
}

static BatchKVCacheResourcePtr makeDSV4BatchResource(const CacheConfig& config) {
    auto res = std::make_shared<BatchKVCacheResource>();
    res->resetBatchSize(1);
    res->initGroups(config.topologyPtr());
    return res;
}

static CompleteTokenIdsPtr
makeDSV4CompleteTokenIds(int initial_seq_len, int max_seq_len, int seq_size_per_block, int batch_size = 1) {
    auto input_ids      = torch::arange(max_seq_len, torch::kInt32);
    auto gi             = std::make_shared<GenerateInput>();
    gi->input_ids       = input_ids;
    gi->generate_config = std::make_shared<GenerateConfig>();

    auto complete_token_ids =
        std::make_shared<CompleteTokenIds>(batch_size, batch_size, max_seq_len + 16, seq_size_per_block);
    complete_token_ids->init(gi);
    complete_token_ids->setSeqLength(initial_seq_len);
    return complete_token_ids;
}

static void writeDsv4RegionPattern(const std::shared_ptr<KVCacheManager>& manager,
                                   int                                    block_id,
                                   int                                    layer_id,
                                   const std::string&                     tag,
                                   size_t                                 bytes,
                                   uint8_t                                pattern) {
    auto addr_info = manager->convertIndexToAddr(layer_id, tag, block_id);
    ASSERT_NE(addr_info.kv_addr, nullptr);

    auto dst =
        torch::from_blob(addr_info.kv_addr, {(int64_t)bytes}, torch::TensorOptions(torch::kUInt8).device(torch::kCUDA));
    auto src = torch::full({(int64_t)bytes}, pattern, torch::TensorOptions(torch::kUInt8).device(torch::kCPU));
    dst.copy_(src);
    runtimeSyncAndCheck();
}

static void assertDsv4RegionPatternEq(const std::shared_ptr<KVCacheManager>& manager,
                                      int                                    block_id,
                                      int                                    layer_id,
                                      const std::string&                     tag,
                                      size_t                                 bytes,
                                      uint8_t                                expected) {
    auto addr_info = manager->convertIndexToAddr(layer_id, tag, block_id);
    ASSERT_NE(addr_info.kv_addr, nullptr);

    auto dev_t =
        torch::from_blob(addr_info.kv_addr, {(int64_t)bytes}, torch::TensorOptions(torch::kUInt8).device(torch::kCUDA));
    auto        host_t = dev_t.cpu();
    const auto* ptr    = host_t.data_ptr<uint8_t>();
    for (size_t i = 0; i < bytes; ++i) {
        ASSERT_EQ(ptr[i], expected) << "mismatch at byte " << i << " layer=" << layer_id << " block=" << block_id
                                    << " group=" << tag;
    }
}

class EventPublicationReporter final: public KVCacheEventReporter {
public:
    bool deliver_remote_control{false};
    std::atomic<bool> remote_enabled{true};

    bool post(const std::string& route, const std::string& request, std::string& response) noexcept override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            requests_.emplace_back(route, request);
        }
        response = R"({"header":{"status":{"code":"OK"}}})";
        if (deliver_remote_control) {
            response = std::string(R"({"header":{"status":{"code":"OK"}},"extra_info":"{\"rtp_remote_cache_enabled\":)")
                       + (remote_enabled.load() ? "true" : "false") + R"(}"})";
        }
        cv_.notify_all();
        return true;
    }

    std::string waitForRequest(const std::string& text, const std::string& spec = "") {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto find_request = [&] {
            return std::find_if(requests_.begin(), requests_.end(), [&](const auto& request) {
                return (request.first == text || request.second.find(text) != std::string::npos)
                       && request.second.find(spec) != std::string::npos;
            });
        };
        if (!cv_.wait_for(lock, std::chrono::seconds(10), [&] { return find_request() != requests_.end(); })) {
            return {};
        }
        return find_request()->second;
    }

private:
    std::mutex                                       mutex_;
    std::condition_variable                          cv_;
    std::vector<std::pair<std::string, std::string>> requests_;
};

static bool waitForEventPublisherReady(const KVCacheEventPublisher& publisher) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        if (publisher.status().state == PublisherState::READY) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return publisher.status().state == PublisherState::READY;
}

static CacheConfig makeEventPublicationCacheConfig(bool reversed,
                                                   CacheMemoryPlacement swa_placement = CacheMemoryPlacement::DEVICE) {
    auto config = makeSimpleMhaCacheConfig(4, 128, 1, DataType::TYPE_FP16);
    std::vector<GroupBase> groups;
    const std::vector<std::string> tags{"full", "swa", "csa_state", "disabled"};
    const std::vector<CacheGroupType> types{
        CacheGroupType::FULL, CacheGroupType::SWA, CacheGroupType::LINEAR, CacheGroupType::FULL};
    for (size_t i = 0; i < tags.size(); ++i) {
        auto group = config.group("default");
        group.tag = tags[i];
        group.spec = makeResolvedMhaSpec(config.dtype, 1, 1, config.seq_size_per_block, tags[i]);
        group.policy = defaultCacheGroupPolicy(types[i]);
        group.policy.enable_prefix_reuse = tags[i] != "disabled";
        if (tags[i] == "swa") {
            group.policy.sliding_window_size = 2;
            group.policy.memory_placement = swa_placement;
        }
        groups.push_back(std::move(group));
    }
    if (reversed) {
        std::reverse(groups.begin(), groups.end());
    }
    config.setTopology(std::move(groups), {{0, {"full"}}, {1, {"swa"}}, {2, {"csa_state"}}, {3, {"disabled"}}});
    return config;
}

static KVCacheConfig makeEventPublicationRuntimeConfig() {
    KVCacheConfig config;
    config.reuse_cache = true;
    config.enable_device_cache = true;
    config.kv_cache_event_publisher_type = "kvcm";
    // Port zero is reserved. Initialization must wire the reporter without requiring a running Manager.
    config.kv_cache_event_manager_endpoint = "http://127.0.0.1:0";
    config.kv_cache_event_instance_group = "event_wiring_group";
    config.kv_cache_event_instance_id = "event_wiring_instance";
    config.kv_cache_event_host_ip_port = "127.0.0.1:19000";
    return config;
}

class EventControlStorageBackend final: public StorageBackend {
protected:
    bool initImpl() override {
        return true;
    }
    StorageMatchResult matchImpl(const StorageRequest& request) override {
        return {request.local_matched_blocks_num, nullptr};
    }
    void readImpl(const StorageRequest&, const std::shared_ptr<StorageBackendMatchMeta>&) override {}
    void writeImpl(const StorageRequest&) override {}
};

TEST_F(KVCacheManagerTest, DisabledEventsWithoutRemoteBackendDoNotCreateControlPublisher) {
    auto config = makeSimpleMhaCacheConfig(4, 128, 1, DataType::TYPE_FP16);
    KVCacheManager manager(config, false, nullptr, KVCacheConfig{});
    auto full = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
    full->initialize(0, config.topologyPtr(), {"default"});
    manager.block_tree_cache_ = block_tree_cache_test::makeBlockTreeCacheForTest({full});
    auto reporter = std::make_shared<EventPublicationReporter>();
    manager.initCacheEventPublisher(reporter);
    EXPECT_EQ(manager.cache_event_publisher_, nullptr);
    EXPECT_EQ(manager.block_tree_cache_->tree()->event_publisher_, nullptr);
}

TEST_F(KVCacheManagerTest, EventControlUpdatesRemoteBackendThroughRegistrationAndHeartbeat) {
    auto config = makeSimpleMhaCacheConfig(4, 128, 1, DataType::TYPE_FP16);
    RuntimeConfig runtime;
    runtime.model_name = "event_control_model";
    KVCacheManager manager(config, false, nullptr, makeEventPublicationRuntimeConfig(), {}, runtime);
    auto full = std::make_shared<FullGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
    full->initialize(0, config.topologyPtr(), {"default"});
    manager.block_tree_cache_ = block_tree_cache_test::makeBlockTreeCacheForTest({full});
    auto backend = std::make_shared<EventControlStorageBackend>();
    manager.block_tree_cache_->storage_backend_ = backend;
    auto reporter = std::make_shared<EventPublicationReporter>();
    reporter->deliver_remote_control = true;
    reporter->remote_enabled.store(false);
    manager.initCacheEventPublisher(reporter);
    ASSERT_NE(manager.cache_event_publisher_, nullptr);
    ASSERT_TRUE(waitForEventPublisherReady(*manager.cache_event_publisher_));
    EXPECT_FALSE(backend->remoteCacheEnabled());
    reporter->remote_enabled.store(true);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!backend->remoteCacheEnabled() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(backend->remoteCacheEnabled());
    manager.stopCacheEventPublisher();
}

TEST_F(KVCacheManagerTest, EventPublisherWiresEligibleGroupsInTopologyOrder) {
    // Do not send the reserved loopback endpoint through a developer's proxy.
    ScopedEnvVar no_proxy("no_proxy", "*");
    ScopedEnvVar upper_no_proxy("NO_PROXY", "*");
    for (const bool reversed : {false, true}) {
        for (const int tp_size : {1, 2}) {
            SCOPED_TRACE("reversed=" + std::to_string(reversed) + " tp_size=" + std::to_string(tp_size));
            auto config = makeEventPublicationCacheConfig(reversed);
            ParallelismConfig parallelism;
            parallelism.tp_size = tp_size;
            RuntimeConfig runtime;
            runtime.model_name = "event_wiring_model";
            KVCacheManager manager(config, false, nullptr, makeEventPublicationRuntimeConfig(), parallelism, runtime);

            // Keep GroupSet order fixed while topology order changes. Non-reusable groups have no tree resource.
            std::vector<GroupSetPtr> groups{
                std::make_shared<FullGroupSet>(
                    std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr),
                std::make_shared<SWAGroupSet>(2, 1,
                    std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(1)}, nullptr, nullptr),
                std::make_shared<LinearGroupSet>(
                    std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(2)}, nullptr, nullptr)};
            const std::vector<std::string> group_tags{"full", "swa", "csa_state"};
            for (size_t i = 0; i < groups.size(); ++i) {
                groups[i]->initialize(i, config.topologyPtr(), {group_tags[i]});
            }
            manager.block_tree_cache_ = block_tree_cache_test::makeBlockTreeCacheForTest(std::move(groups));
            const auto cache = manager.block_tree_cache_;
            ASSERT_NE(cache, nullptr);
            std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(3));
            resources[0][0].device_blocks = {42};
            resources[1][0].device_blocks = {43};
            resources[1][2].device_blocks = {48};
            cache->insert({100, 200}, resources, Tier::DEVICE);

            manager.initCacheEventPublisher();
            ASSERT_NE(manager.cache_event_publisher_, nullptr);
            EXPECT_EQ(cache->tree()->event_publisher_, manager.cache_event_publisher_);
            const std::vector<std::string> expected_tags = reversed ? std::vector<std::string>{"swa", "full"}
                                                                   : std::vector<std::string>{"full", "swa"};
            const auto& publication_groups = cache->tree()->publication_groups_;
            ASSERT_EQ(publication_groups.size(), expected_tags.size());
            for (size_t i = 0; i < publication_groups.size(); ++i) {
                const auto& location = publication_groups[i];
                EXPECT_EQ(cache->groupSets().at(location.group_set_id)->groupTags().at(location.member_group_id),
                          expected_tags[i]);
            }
            const size_t full_index = reversed ? 1 : 0;
            const std::map<int64_t, std::vector<size_t>> full_only{{100, {full_index}}, {200, {full_index}}};
            EXPECT_EQ(cache->logicalCacheSnapshot().block_groups, full_only);
            EXPECT_EQ(manager.cache_event_publisher_->status().accepted_count, 0u);

            // A component excluded by tag produces neither a snapshot component nor an event.
            resources[0][2].device_blocks = {47};
            cache->insert({100, 200}, resources, Tier::DEVICE);
            EXPECT_EQ(cache->logicalCacheSnapshot().block_groups, full_only);
            EXPECT_EQ(manager.cache_event_publisher_->status().accepted_count, 0u);

            resources[1][1].device_blocks = {46};
            cache->insert({100, 200}, resources, Tier::DEVICE);
            EXPECT_EQ(cache->logicalCacheSnapshot().block_groups,
                      (std::map<int64_t, std::vector<size_t>>{{100, {full_index}}, {200, {0, 1}}}));
            EXPECT_EQ(manager.cache_event_publisher_->status().accepted_count, 1u);
            EXPECT_EQ(cache->evictForGroup("swa", 1), 1);
            EXPECT_TRUE(cache->getKeySnapshot().keys.empty());
            EXPECT_TRUE(cache->logicalCacheSnapshot().block_groups.empty());
            EXPECT_EQ(manager.cache_event_publisher_->status().accepted_count, 4u);
            manager.stopCacheEventPublisher();
        }
    }
}

TEST_F(KVCacheManagerTest, EventPublisherFiltersHostGroupsWithoutChangingDeviceSpecOrder) {
    for (const auto placement : {CacheMemoryPlacement::HOST, CacheMemoryPlacement::HOST_PINNED}) {
        for (const bool reversed : {false, true}) {
            SCOPED_TRACE("placement=" + std::to_string(static_cast<int>(placement))
                         + " reversed=" + std::to_string(reversed));
            auto config = makeEventPublicationCacheConfig(reversed, placement);
            auto topology_groups = config.topology().groups();
            auto layers = config.topology().layers();
            auto second_full = config.group("full");
            second_full.tag = "second_full";
            second_full.spec = makeResolvedMhaSpec(config.dtype, 2, 1, config.seq_size_per_block, second_full.tag);
            topology_groups.insert(topology_groups.begin() + 2, second_full);
            layers.push_back(LayerBase{static_cast<int>(config.layer_num++), {second_full.tag}});
            config.setTopology(std::move(topology_groups), std::move(layers));
            RuntimeConfig runtime;
            runtime.model_name = "event_wiring_model";
            KVCacheManager manager(config, false, nullptr, makeEventPublicationRuntimeConfig(), {}, runtime);
            auto full = std::make_shared<FullGroupSet>(
                std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0),
                                                block_tree_cache_test::makeStructuralDevicePool(1)}, nullptr, nullptr);
            auto swa = std::make_shared<SWAGroupSet>(2, 1,
                std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(2)}, nullptr, nullptr);
            full->initialize(0, config.topologyPtr(), {"full", "second_full"});
            swa->initialize(1, config.topologyPtr(), {"swa"});
            manager.block_tree_cache_ = block_tree_cache_test::makeBlockTreeCacheForTest({full, swa});
            const auto cache = manager.block_tree_cache_;
            ASSERT_NE(cache, nullptr);
            std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(2));
            resources[0][0].device_blocks = {42, 44};
            resources[0][1].device_blocks = {46};
            cache->insert({100}, resources, Tier::DEVICE);

            auto reporter = std::make_shared<EventPublicationReporter>();
            manager.initCacheEventPublisher(reporter);
            ASSERT_NE(manager.cache_event_publisher_, nullptr);
            ASSERT_TRUE(waitForEventPublisherReady(*manager.cache_event_publisher_));
            const std::vector<std::string> expected_tags = reversed ? std::vector<std::string>{"second_full", "full"}
                                                                   : std::vector<std::string>{"full", "second_full"};
            rapidjson::Document registration;
            registration.Parse(reporter->waitForRequest("/api/registerInstance").c_str());
            ASSERT_FALSE(registration.HasParseError());
            ASSERT_EQ(registration["location_spec_infos"].Size(), 2u);
            rapidjson::Document snapshot;
            snapshot.Parse(reporter->waitForRequest("EVENT_BLOCK_SNAPSHOT").c_str());
            ASSERT_FALSE(snapshot.HasParseError());
            const auto& blocks = snapshot["events"][0]["block_snapshot"]["blocks"];
            ASSERT_EQ(blocks.Size(), 1u);
            EXPECT_STREQ(blocks[0]["block_key"].GetString(), "100");
            ASSERT_EQ(blocks[0]["specs"].Size(), 2u);
            for (size_t i = 0; i < expected_tags.size(); ++i) {
                const auto index = static_cast<rapidjson::SizeType>(i);
                const auto name = "rtp_llm_hbm_1_" + expected_tags[i];
                EXPECT_STREQ(registration["location_spec_infos"][index]["name"].GetString(), name.c_str());
                EXPECT_FALSE(registration["location_spec_infos"][index].HasMember("size"));
                EXPECT_STREQ(registration["location_spec_groups"][0]["spec_names"][index].GetString(), name.c_str());
                EXPECT_STREQ(blocks[0]["specs"][index]["name"].GetString(), name.c_str());
                EXPECT_STREQ(blocks[0]["specs"][index]["uri"].GetString(), "event_report://127.0.0.1:19000/hbm");
            }
            EXPECT_EQ(cache->logicalCacheSnapshot().block_groups,
                      (std::map<int64_t, std::vector<size_t>>{{100, {0, 1}}}));

            // Host-backed primary pools still use device_blocks in BTC; placement filtering owns the distinction.
            resources[0][1].device_blocks = {47};
            cache->insert({100}, resources, Tier::DEVICE);
            EXPECT_EQ(manager.cache_event_publisher_->status().accepted_count, 0u);
            resources.resize(2, std::vector<GroupSetResource>(2));
            resources[1][0].device_blocks = {43, 45};
            cache->insert({100, 200}, resources, Tier::DEVICE);
            EXPECT_EQ(manager.cache_event_publisher_->status().accepted_count, 2u);
            for (const auto& tag : expected_tags) {
                const auto body = reporter->waitForRequest("EVENT_BLOCK_ADD", "rtp_llm_hbm_1_" + tag);
                EXPECT_NE(body.find("\"block_key\":\"200\""), std::string::npos);
            }
            EXPECT_EQ(cache->evictForGroup("full", 2), 2);
            EXPECT_TRUE(cache->logicalCacheSnapshot().block_groups.empty());
            EXPECT_EQ(manager.cache_event_publisher_->status().accepted_count, 6u);
            for (const auto& tag : expected_tags) {
                EXPECT_FALSE(reporter->waitForRequest("EVENT_BLOCK_DELETE", "rtp_llm_hbm_1_" + tag).empty());
            }
            manager.stopCacheEventPublisher();
        }
    }
}

TEST_F(KVCacheManagerTest, EventPublisherUsesCanonicalCpKeysAndKeepsDecodeOwnership) {
    ScopedEnvVar no_proxy("no_proxy", "*");
    ScopedEnvVar upper_no_proxy("NO_PROXY", "*");
    for (const auto role : {RoleType::PREFILL, RoleType::DECODE}) {
        for (const int rank : {0, 1}) {
            SCOPED_TRACE("role=" + std::to_string(static_cast<int>(role)) + " rank=" + std::to_string(rank));
            ParallelismConfig parallelism;
            parallelism.role_type = role;
            parallelism.tp_size = 4;
            parallelism.tp_rank = rank;
            parallelism.prefill_cp_config.method =
                role == RoleType::PREFILL ? CPRotateMethod::ALL_GATHER : CPRotateMethod::PREFILL_CP;
            parallelism.prefill_cp_config.kv_cache_sharded = true;
            parallelism.prefill_cp_config.prefill_cp_size = 4;
            ModelConfig model;
            model.num_layers = 1;
            model.attn_config.tokens_per_block = 128;
            model.attn_config.kernel_tokens_per_block = 128;
            model.attn_config.sliding_window = 128;
            model.kv_cache_spec_descs = {{makeDsv4Desc("global_kv_1", "compressed_kv", 8, DataType::TYPE_UINT8),
                                           makeDsv4Desc("swa_kv", "sliding_window_kv", 8, DataType::TYPE_UINT8)}};
            const auto config = finalizeCacheConfig(CacheConfigCreator::createConfig(model, parallelism, {}), 32);
            const auto cp = std::make_shared<const CpManager>(parallelism);
            const auto projection = cp->projectCache(config);
            RuntimeConfig runtime;
            runtime.model_name = "event_cp_model";
            KVCacheManager manager(config,
                                   false,
                                   nullptr,
                                   makeEventPublicationRuntimeConfig(),
                                   parallelism,
                                   runtime,
                                   {},
                                   {},
                                   {},
                                   false,
                                   cp);
            ASSERT_TRUE(manager.init());
            ASSERT_EQ(!projection.isIdentity(), role == RoleType::PREFILL);
            EXPECT_EQ(manager.cache_event_publisher_ != nullptr, rank == 0);
            if (rank != 0) {
                continue;
            }
            // Exercise normal init first, then reuse the publisher's transport seam to inspect requests.
            manager.stopCacheEventPublisher();
            auto reporter = std::make_shared<EventPublicationReporter>();
            manager.initCacheEventPublisher(reporter);
            ASSERT_NE(manager.cache_event_publisher_, nullptr);
            ASSERT_TRUE(waitForEventPublisherReady(*manager.cache_event_publisher_));
            rapidjson::Document registration;
            registration.Parse(reporter->waitForRequest("/api/registerInstance").c_str());
            ASSERT_FALSE(registration.HasParseError());
            const int block_tokens = role == RoleType::PREFILL ? 512 : 128;
            EXPECT_EQ(registration["block_size"].GetInt(), block_tokens);
            EXPECT_EQ(registration["model_deployment"]["tp_size"].GetInt(), 4);
            ASSERT_EQ(registration["location_spec_infos"].Size(), 1u);
            EXPECT_STREQ(registration["location_spec_infos"][0]["name"].GetString(), "F0");
            EXPECT_FALSE(registration["location_spec_infos"][0].HasMember("size"));
            EXPECT_STREQ(registration["location_spec_groups"][0]["spec_names"][0].GetString(), "F0");
            if (role == RoleType::DECODE) {
                continue;
            }
            EXPECT_EQ(projection.reuseBlockTokens(), block_tokens);
            auto resource = makeDSV4BatchResource(config);
            auto tokens = makeDSV4CompleteTokenIds(1024, 1024, 128);
            MallocInfo malloc_info{resource, tokens};
            malloc_info.enable_cache_lookup = false;
            ASSERT_TRUE(manager.malloc(malloc_info).success);
            const auto raw_keys = resource->cacheKeys(0);
            ASSERT_EQ(raw_keys.size(), 8u);
            const CacheKeysType expected_keys{raw_keys[3], raw_keys[7]};
            EXPECT_EQ(projection.routeCacheKeys(raw_keys), expected_keys);
            for (const auto& tag : config.groupTags()) {
                EXPECT_EQ(resource->blocksNum(0, tag), 2);
            }
            size_t resident_prefix = 0;
            manager.insertIntoCache({resource, tokens, false}, resident_prefix);
            manager.free({resource, tokens});
            const std::map<int64_t, std::vector<size_t>> expected_groups{
                {expected_keys[0], {0}}, {expected_keys[1], {0}}};
            EXPECT_EQ(manager.block_tree_cache_->logicalCacheSnapshot().block_groups, expected_groups);
            EXPECT_EQ(manager.cache_event_publisher_->status().accepted_count, 2u);
            EXPECT_FALSE(reporter->waitForRequest("EVENT_BLOCK_ADD", "F0").empty());
            // Reattaching reconciles the same canonical keys and component ordering through SNAPSHOT.
            manager.stopCacheEventPublisher();
            reporter = std::make_shared<EventPublicationReporter>();
            manager.initCacheEventPublisher(reporter);
            ASSERT_NE(manager.cache_event_publisher_, nullptr);
            ASSERT_TRUE(waitForEventPublisherReady(*manager.cache_event_publisher_));
            rapidjson::Document snapshot;
            snapshot.Parse(reporter->waitForRequest("EVENT_BLOCK_SNAPSHOT").c_str());
            ASSERT_FALSE(snapshot.HasParseError());
            const auto& blocks = snapshot["events"][0]["block_snapshot"]["blocks"];
            ASSERT_EQ(blocks.Size(), 2u);
            size_t i = 0;
            for (const auto& [key, groups] : expected_groups) {
                const auto& block = blocks[static_cast<rapidjson::SizeType>(i++)];
                EXPECT_STREQ(block["block_key"].GetString(), std::to_string(key).c_str());
                ASSERT_EQ(block["specs"].Size(), 1u);
                EXPECT_STREQ(block["specs"][0]["name"].GetString(), "F0");
                EXPECT_STREQ(block["specs"][0]["uri"].GetString(), "event_report://127.0.0.1:19000/hbm");
            }
        }
    }
}

TEST_F(KVCacheManagerTest, WarmupConfigSmoke) {
    ModelConfig model;
    model.num_layers                   = 1;
    model.data_type                    = DataType::TYPE_FP16;
    model.attn_config.head_num         = 1;
    model.attn_config.kv_head_num      = 1;
    model.attn_config.size_per_head    = 2;
    model.attn_config.tokens_per_block = 2;
    KVCacheSpecDesc desc;
    desc.tag                  = "default";
    model.kv_cache_spec_descs = {{desc}};
    auto cache_config         = CacheConfigCreator::createWarmupConfig(model, ParallelismConfig{});

    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/true);
    ASSERT_TRUE(cache_manager->init());

    EXPECT_EQ(cache_manager->cacheConfig().group("default").block_num, 2u);
    EXPECT_EQ(cache_manager->totalBlocksNum(), 1u);
    EXPECT_EQ(cache_manager->freeBlocksNum(), 1u);
    EXPECT_EQ(cache_manager->availableBlocksNum(), 1u);
    EXPECT_NE(cache_manager->convertIndexToAddr(/*block_index=*/0, /*layer_id=*/0).kv_addr, nullptr);
}

TEST_F(KVCacheManagerTest, MissingCleanupStopsPromptlyAndIndependentlyOfMetrics) {
    auto config = makeSimpleMhaCacheConfig(2, 5, 2, DataType::TYPE_FP16);
    KVCacheManager manager(config, false, nullptr, KVCacheConfig{});
    ASSERT_TRUE(manager.init());
    ASSERT_TRUE(manager.missing_cleanup_thread_.joinable());
    manager.stopMetricsReporter();
    EXPECT_FALSE(manager.metrics_reporter_thread_.joinable());
    {
        std::lock_guard<std::mutex> lock(manager.missing_cleanup_mutex_);
        EXPECT_FALSE(manager.missing_cleanup_stopped_);
    }
    const auto start = std::chrono::steady_clock::now();
    manager.stopMissingCleanup();
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(2));
    EXPECT_FALSE(manager.missing_cleanup_thread_.joinable());
    manager.stopMissingCleanup();  // Idempotent, including the destructor's call.
}

TEST_F(KVCacheManagerTest, TaggedAddressLookupIgnoresGroupOrderAndPreservesLayerBlockOrder) {
    for (const bool reversed : {false, true}) {
        auto config      = makeSimpleMhaCacheConfig(2, 5, 2, DataType::TYPE_FP16);
        auto narrow_spec = makeResolvedMhaSpec(config.dtype, 1, 1, 2, "narrow");
        auto wide_spec   = makeResolvedMhaSpec(config.dtype, 2, 4, 2, "wide");
        config.fromGroupedSpecs(
            {narrow_spec, wide_spec}, {{0}, {1}}, {CacheGroupType::FULL, CacheGroupType::FULL}, {"narrow", "wide"});
        rtp_llm::test::setGroupBlockLayout(
            config,
            {"narrow", "wide"},
            {5, 5},
            {narrow_spec->block_size_bytes(), wide_spec->block_size_bytes()},
            {narrow_spec->scale_block_size_bytes(), wide_spec->scale_block_size_bytes()});
        if (reversed) {
            auto groups = config.topology().groups();
            std::reverse(groups.begin(), groups.end());
            config.setTopology(std::move(groups), config.topology().layers());
        }
        KVCacheManager manager(config);
        ASSERT_TRUE(manager.init());
        for (const auto& tag : {std::string("narrow"), std::string("wide")}) {
            const int     layer_id = tag == "narrow" ? 0 : 1;
            constexpr int block_id = 3;
            const auto    addr     = manager.convertIndexToAddr(layer_id, tag, block_id);
            const auto    buffers  = manager.convertIndexToBuffer(layer_id, tag, block_id);
            ASSERT_FALSE(buffers.empty());
            EXPECT_EQ(addr.kv_addr, buffers.front().addr);
            EXPECT_EQ(addr.kv_addr, manager.convertIndexToAddr(block_id, layer_id).kv_addr);
            EXPECT_EQ(buffers.front().size_bytes, config.group(tag).kvBlockStrideBytes());
            const auto base = manager.convertIndexToAddr(layer_id, tag, 0);
            EXPECT_EQ(static_cast<char*>(addr.kv_addr) - static_cast<char*>(base.kv_addr),
                      block_id * config.group(tag).kvBlockStrideBytes());
            const auto partition = manager.convertIndexToBuffer(layer_id, tag, block_id, 1, 0);
            ASSERT_FALSE(partition.empty());
            EXPECT_EQ(partition.front().addr, addr.kv_addr);
        }
        EXPECT_ANY_THROW(manager.convertIndexToAddr(1, "missing", 3));
        EXPECT_ANY_THROW(manager.convertIndexToBuffer(1, "narrow", 3));
        EXPECT_ANY_THROW(manager.convertIndexToBuffer(0, "wide", 3, 1, 0));
    }
}

TEST_F(KVCacheManagerTest, AvailableBlocksUsesCanonicalPoolCount) {
    auto cache_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/1, /*block_num=*/4, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);
    auto manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false);
    ASSERT_TRUE(manager->init());

    ASSERT_EQ(manager->coordinator_manager_->groupBlockPools().size(), 1u);
    const DeviceBlockPoolPtr pool = manager->coordinator_manager_->groupBlockPools().front();
    ASSERT_NE(pool, nullptr);
    const size_t total_blocks = pool->totalBlocksNum();
    ASSERT_EQ(manager->availableBlocksNum(), total_blocks);

    const std::optional<BlockIdxType> block = pool->malloc();
    ASSERT_TRUE(block.has_value());
    EXPECT_EQ(manager->availableBlocksNum(), total_blocks - 1);

    pool->incTreeRef(*block, BlockTreeRefType::CACHE);
    EXPECT_EQ(manager->availableBlocksNum(), total_blocks);
    pool->incRef(*block);
    EXPECT_EQ(manager->availableBlocksNum(), total_blocks - 1);
    pool->decRef(*block);
    EXPECT_EQ(manager->availableBlocksNum(), total_blocks);

    pool->decTreeRef(*block, BlockTreeRefType::CACHE);
    EXPECT_EQ(manager->freeBlocksNum(), total_blocks);
    EXPECT_EQ(manager->availableBlocksNum(), total_blocks);
}

TEST_F(KVCacheManagerTest, WarmupPreservesExplicitChargedIndependentPoolPolicy) {
    auto config = makeCompactDSV4ManagerConfig(/*block_num=*/16);

    std::vector<CacheGroupPolicy> policies;
    for (const auto& group : config.topology().groups()) {
        auto policy = group.policy;
        if (group.tag == "hca_state") {
            policy.explicit_block_num     = 4;
            policy.charge_to_paged_budget = true;
        }
        policies.push_back(policy);
    }
    setTestGroupPolicies(config, policies);
    config.finalizeBlockNums(16, RuntimeConfig{});

    auto manager = std::make_shared<KVCacheManager>(config, /*warmup=*/true);
    ASSERT_TRUE(manager->init());

    const auto& finalized = manager->cacheConfig();
    const auto  policy    = finalized.group("hca_state").policy;
    EXPECT_EQ(policy.explicit_block_num, 4u);
    EXPECT_TRUE(policy.charge_to_paged_budget);
    EXPECT_EQ(finalized.group("hca_state").block_num, 4u);
    EXPECT_GT(explicitPoolReserveBytes(finalized), 0u);
}

TEST_F(KVCacheManagerTest, WarmupPreservesCompletedCapacity) {
    const auto     config = makeSimpleMhaCacheConfig(1, 4, 2, DataType::TYPE_FP16);
    KVCacheManager manager(config, /*warmup=*/true);
    ASSERT_TRUE(manager.init());
    EXPECT_EQ(manager.cacheConfig().group("default").block_num, 4u);
    EXPECT_EQ(manager.totalBlocksNum(), 3u);
}

TEST_F(KVCacheManagerTest, TestBlockWriterChecksSelectedGroupCapacity) {
    auto config = makeSimpleMhaCacheConfig(2, 5, 2, DataType::TYPE_FP16);
    auto small  = makeResolvedMhaSpec(config.dtype, 1, 1, 2, "small");
    auto large  = makeResolvedMhaSpec(config.dtype, 1, 1, 2, "large");
    config.fromGroupedSpecs(
        {small, large}, {{0}, {1}}, {CacheGroupType::FULL, CacheGroupType::FULL}, {"small", "large"});
    config.setGroupBlockLayout(
        {"small", "large"}, {3, 5}, {small->block_size_bytes(), large->block_size_bytes()}, {0, 0});
    KVCacheManager manager(config, /*warmup=*/true);
    ASSERT_TRUE(manager.init());
    const auto k = torch::zeros({2}, torch::kFloat16);
    const auto v = torch::zeros({2}, torch::kFloat16);
    EXPECT_FALSE(writeKVBlockForTest(manager, 3, 0, k, v));
    EXPECT_TRUE(writeKVBlockForTest(manager, 3, 1, k, v));
    EXPECT_FALSE(writeKVBlockForTest(manager, 5, 1, k, v));
    EXPECT_FALSE(writeKVBlockForTest(manager, -1, 1, k, v));
}

TEST_F(KVCacheManagerTest, LayoutWithoutCapacityCannotAllocatePool) {
    auto config              = makeSimpleMhaCacheConfig(1, 4, 2, DataType::TYPE_FP16);
    auto groups              = config.topology().groups();
    groups.front().block_num = 0;
    ASSERT_NO_THROW(config.setTopology(std::move(groups), config.topology().layers()));
    EXPECT_EQ(config.group("default").block_num, 0u);
    EXPECT_ANY_THROW(DeviceBlockPoolConfigHelper::createConfigForGroup(config, config.group("default")));
    EXPECT_ANY_THROW(KVCacheManager(config, /*warmup=*/true));
    EXPECT_ANY_THROW(KVCacheManager(config, /*warmup=*/false));
}

TEST_F(KVCacheManagerTest, RankAgreementUsesMinimumAndFfnBaseline) {
    const int candidates[] = {11, 7, 9};
    EXPECT_EQ(CacheConfigCreator::selectConfirmedBlockNum(candidates, 3, false), 7u);
    EXPECT_EQ(CacheConfigCreator::selectConfirmedBlockNum(candidates, 3, true), 1u);

    const int invalid_candidates[] = {11, 0, 9};
    EXPECT_ANY_THROW(CacheConfigCreator::selectConfirmedBlockNum(invalid_candidates, 3, false));
    EXPECT_ANY_THROW(CacheConfigCreator::selectConfirmedBlockNum(nullptr, 0, false));
}

TEST_F(KVCacheManagerTest, BaselineOneIsRejected) {
    auto config  = makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                           /*block_num=*/1,
                                           /*tokens_per_block=*/4,
                                           DataType::TYPE_FP16,
                                           /*local_head_num_kv=*/1,
                                           /*size_per_head=*/2);
    auto manager = std::make_shared<KVCacheManager>(config, /*warmup=*/false);
    EXPECT_ANY_THROW(manager->init());
}

TEST_F(KVCacheManagerTest, CandidateConfigAllocatesMergedDraftSegmentsWithinBudget) {
    ModelConfig target;
    target.num_layers                   = 1;
    target.max_seq_len                  = 64;
    target.data_type                    = DataType::TYPE_FP16;
    target.attn_config.head_num         = 1;
    target.attn_config.kv_head_num      = 1;
    target.attn_config.size_per_head    = 2;
    target.attn_config.tokens_per_block = 4;
    KVCacheSpecDesc desc;
    desc.tag                        = "default";
    target.kv_cache_spec_descs      = {{desc}};
    auto draft                      = target;
    draft.attn_config.size_per_head = 4;
    KVCacheConfig options;
    options.kv_cache_mem_mb = 1;
    SpeculativeExecutionConfig sp;
    sp.type                     = SP_TYPE_MTP;
    sp.gen_num_per_cycle        = 2;
    auto       candidate_config = CacheConfigCreator::createConfig(target, {}, options, sp, &draft, true);
    const auto candidate =
        CacheConfigCreator::computeLocalBlockNum(candidate_config, target, {}, options, {}, std::nullopt, sp);
    EXPECT_EQ(candidate_config.group("default").block_num, 0u);
    ASSERT_EQ(candidate_config.mtp_sub_configs.size(), 2u);
    for (const auto& sub : candidate_config.mtp_sub_configs) {
        EXPECT_EQ(sub->group("default").block_num, 0u);
    }
    candidate_config.finalizeBlockNums(candidate, RuntimeConfig{});
    const auto     child    = candidate_config.mtp_sub_configs[0];
    const auto     topology = candidate_config.topologyPtr();
    KVCacheManager manager(candidate_config, false, nullptr, options, {}, {}, sp);
    ASSERT_TRUE(manager.init());
    const auto& config = manager.cacheConfig();
    EXPECT_EQ(config.group("default").block_num, candidate);
    ASSERT_EQ(config.mtp_sub_configs.size(), 2u);
    ASSERT_EQ(manager.coordinator_manager_->groupBlockPools().size(), 1u);
    const auto& pool        = manager.coordinator_manager_->groupBlockPools()[0];
    const auto  pool_config = std::dynamic_pointer_cast<const DeviceBlockPoolConfig>(pool->config_);
    ASSERT_NE(pool_config, nullptr);
    ASSERT_EQ(pool_config->memory_layouts.size(), 3u);
    // FP16 K+V: 4 tokens/block * 2 bytes/element * (2 target + 2*4 draft elements/token).
    constexpr size_t bytes_per_block = 4 * 2 * 2 * (2 + 2 * 4);
    constexpr size_t budget_bytes    = 1024 * 1024;
    EXPECT_EQ(config.group("default").block_num, budget_bytes / bytes_per_block);
    EXPECT_EQ(pool->getTotalSizeBytes(), static_cast<size_t>(config.group("default").block_num) * bytes_per_block);
    EXPECT_LE(pool->getTotalSizeBytes(), budget_bytes);
    EXPECT_GT(pool->getTotalSizeBytes() + bytes_per_block, budget_bytes);
    for (const auto& sub : config.mtp_sub_configs) {
        EXPECT_EQ(sub->group("default").block_num, candidate);
    }
    // Manager consumes the completed topology without cloning or changing child capacities.
    EXPECT_EQ(manager.cacheConfig().mtp_sub_configs[0], child);
    EXPECT_EQ(manager.cacheConfig().topologyPtr(), topology);
    EXPECT_EQ(candidate_config.mtp_sub_configs[0]->group("default").block_num, candidate);
}

TEST_F(KVCacheManagerTest, UnresolvedNormalConfigCannotBeUsedForWarmup) {
    auto          model = makeDSV4ManagerFlashModelConfig();
    KVCacheConfig options;
    options.test_block_num = 3;
    const auto config      = CacheConfigCreator::createConfig(model, {}, options);
    EXPECT_ANY_THROW(KVCacheManager(config, true));
}

TEST_F(KVCacheManagerTest, InitAcceptsSingleIndependentLinearGroup) {
    auto cache_config = makeSimpleLinearCacheConfig(
        /*layer_num=*/2, /*block_num=*/4, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_BF16);

    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false);
    ASSERT_TRUE(cache_manager->init());
    ASSERT_NE(cache_manager->coordinator_manager_, nullptr);
    ASSERT_EQ(cache_manager->coordinator_manager_->groupBlockPools().size(), 1u);
    ASSERT_EQ(cache_manager->coordinator_manager_->groupBlockPools().size(), 1u);
    EXPECT_NE(cache_manager->coordinator_manager_->groupBlockPools().front(), nullptr);
}

TEST_F(KVCacheManagerTest, InitAcceptsFullAndLinearGroups) {
    auto cache_config = makeSimpleHybridMhaCacheConfig(
        /*layer_num=*/4, /*block_num=*/6, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_BF16);

    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false);
    ASSERT_TRUE(cache_manager->init());
    EXPECT_NE(cache_manager->convertIndexToAddr(/*block_index=*/1, /*layer_id=*/0).kv_addr, nullptr);
    EXPECT_NE(cache_manager->convertIndexToAddr(/*block_index=*/1, /*layer_id=*/3).kv_addr, nullptr);
}

TEST_F(KVCacheManagerTest, InitPublishesSameSharedBlockTreeCacheToAllocator) {
    auto cache_config = makeSimpleHybridMhaCacheConfig(
        /*layer_num=*/4, /*block_num=*/6, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_BF16);
    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false);

    ASSERT_TRUE(cache_manager->init());
    ASSERT_NE(cache_manager->blockTreeCache(), nullptr);
    ASSERT_NE(cache_manager->coordinator_manager_, nullptr);
    const BlockTreeCachePtr coordinator_cache = cache_manager->coordinator_manager_->blockTreeCache();
    ASSERT_NE(coordinator_cache, nullptr);
    EXPECT_EQ(coordinator_cache, cache_manager->blockTreeCache());

    const auto target_groups = cache_manager->coordinator_manager_->cacheGroups();
    ASSERT_EQ(target_groups.size(), static_cast<size_t>(cache_config.groupNums()));
    for (size_t group_id = 0; group_id < target_groups.size(); ++group_id) {
        const auto& target_group = target_groups[group_id];
        ASSERT_NE(target_group, nullptr);
        const auto& target_tag = target_group->tag();
        bool        found      = false;
        for (const GroupSetPtr& group_set : cache_manager->blockTreeCache()->groupSets()) {
            const auto tag_it = std::find(group_set->groupTags().begin(), group_set->groupTags().end(), target_tag);
            if (tag_it == group_set->groupTags().end()) {
                continue;
            }
            const size_t local_group_index = static_cast<size_t>(std::distance(group_set->groupTags().begin(), tag_it));
            EXPECT_EQ(group_set->devicePools()[local_group_index].get(), target_group->blockPool().get());
            found = true;
            break;
        }
        EXPECT_TRUE(found);
    }
}

TEST_F(KVCacheManagerTest, TeardownKeepsBlockTreeCacheAliveWithSurvivingAllocator) {
    auto cache_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/2, /*block_num=*/6, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_BF16);
    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false);
    ASSERT_TRUE(cache_manager->init());

    CoordinatorCacheManagerPtr    surviving_allocator = cache_manager->coordinator_manager_;
    std::weak_ptr<BlockTreeCache> cache_lifetime      = cache_manager->blockTreeCache();
    ASSERT_NE(surviving_allocator->blockTreeCache(), nullptr);
    ASSERT_FALSE(cache_lifetime.expired());

    cache_manager.reset();

    EXPECT_EQ(surviving_allocator->blockTreeCache(), cache_lifetime.lock());
    EXPECT_FALSE(cache_lifetime.expired());
    EXPECT_FALSE(surviving_allocator->cacheGroups().empty());

    surviving_allocator.reset();
    EXPECT_TRUE(cache_lifetime.expired());
}

TEST_F(KVCacheManagerTest, FactoryFailureDoesNotPublishOrInjectBlockTreeCache) {
    auto cache_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/2, /*block_num=*/6, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_BF16);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 0;
    auto cache_manager                   = std::make_shared<KVCacheManager>(cache_config,
                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          kv_cache_config);

    EXPECT_FALSE(cache_manager->init());
    EXPECT_EQ(cache_manager->blockTreeCache(), nullptr);
    ASSERT_NE(cache_manager->coordinator_manager_, nullptr);
    EXPECT_EQ(cache_manager->coordinator_manager_->blockTreeCache(), nullptr);
}

TEST_F(KVCacheManagerTest, ProductionHybridConfigUsesHybridPoolWithDistinctPhysicalPools) {
    ModelConfig model_config;
    model_config.num_layers                                      = 4;
    model_config.max_seq_len                                     = 64;
    model_config.data_type                                       = DataType::TYPE_FP16;
    model_config.attn_config.head_num                            = 2;
    model_config.attn_config.kv_head_num                         = 2;
    model_config.attn_config.size_per_head                       = 16;
    model_config.attn_config.tokens_per_block                    = 4;
    model_config.hybrid_attention_config.enable_hybrid_attention = true;
    model_config.hybrid_attention_config.hybrid_attention_types  = {
        HybridAttentionType::LINEAR, HybridAttentionType::NONE, HybridAttentionType::LINEAR, HybridAttentionType::NONE};
    model_config.linear_attention_config.linear_conv_kernel_dim = 2;
    model_config.linear_attention_config.linear_key_head_dim    = 8;
    model_config.linear_attention_config.linear_value_head_dim  = 8;
    model_config.linear_attention_config.linear_num_key_heads   = 2;
    model_config.linear_attention_config.linear_num_value_heads = 2;
    setHybridAttentionKvCacheSpecs(model_config);

    KVCacheConfig kv_cache_config;
    kv_cache_config.test_block_num = 6;
    auto       cache_config = CacheConfigCreator::createConfig(model_config, ParallelismConfig{}, kv_cache_config);
    const auto candidate    = CacheConfigCreator::computeLocalBlockNum(
        cache_config, model_config, RuntimeConfig{}, kv_cache_config, ParallelismConfig{});
    cache_config.finalizeBlockNums(candidate, RuntimeConfig{});
    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false);

    ASSERT_TRUE(cache_manager->init());
    auto allocator = std::dynamic_pointer_cast<CoordinatorCacheManager>(cache_manager->coordinator_manager_);
    ASSERT_NE(allocator, nullptr);
    EXPECT_EQ(publishedGroupTags(cache_config.topology()), std::vector<std::string>({"linear", "full"}));
    EXPECT_NE(cache_config.blockSizeBytesForGroup("full"), cache_config.blockSizeBytesForGroup("linear"));

    const auto& pools = allocator->groupBlockPools();
    ASSERT_EQ(pools.size(), 2u);
    EXPECT_NE(poolForTag(*allocator, "full"), poolForTag(*allocator, "linear"));

    size_t linear_group_set_memberships = 0;
    for (const GroupSetPtr& group_set : cache_manager->blockTreeCache()->groupSets()) {
        ASSERT_EQ(group_set->groupTags().size(), group_set->devicePools().size());
        for (size_t member = 0; member < group_set->groupTags().size(); ++member) {
            if (group_set->groupTags()[member] != "linear") {
                continue;
            }
            ++linear_group_set_memberships;
            EXPECT_EQ(group_set->devicePools()[member], poolForTag(*allocator, "linear"));
            EXPECT_NE(group_set->devicePools()[member], poolForTag(*allocator, "full"));
        }
    }
    EXPECT_EQ(linear_group_set_memberships, 1u);
}

TEST_F(KVCacheManagerTest, DSV4IndependentPoolsUseGpuBacking) {
    auto expect_pool_backing = [](RoleType role_type) {
        auto config = makeCompactDSV4ManagerConfig(/*block_num=*/8);

        PDSepConfig pd_sep_config;
        pd_sep_config.role_type = role_type;
        KVCacheConfig kv_cache_config;
        auto          cache_manager = std::make_shared<KVCacheManager>(config,
                                                              /*warmup=*/false,
                                                              nullptr,
                                                              kv_cache_config,
                                                              ParallelismConfig{},
                                                              RuntimeConfig{},
                                                              SpeculativeExecutionConfig{},
                                                              pd_sep_config);
        ASSERT_TRUE(cache_manager->init());

        auto allocator = std::dynamic_pointer_cast<CoordinatorCacheManager>(cache_manager->coordinator_manager_);
        ASSERT_NE(allocator, nullptr);
        ASSERT_EQ(allocator->groupBlockPools().size(), static_cast<size_t>(config.groupNums()));

        for (size_t gid = 0; gid < allocator->groupBlockPools().size(); ++gid) {
            const auto& tag = config.groupTags()[gid];
            EXPECT_EQ(allocator->groupBlockPools()[gid]->where(), MemoryType::MEMORY_GPU)
                << "role=" << static_cast<int>(role_type) << " gid=" << gid << " tag=" << tag;
        }
    };

    expect_pool_backing(RoleType::PREFILL);
    expect_pool_backing(RoleType::DECODE);
    expect_pool_backing(RoleType::PDFUSION);
}

TEST_F(KVCacheManagerTest, MetricsThreadSmoke) {
    auto cache_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/1, /*block_num=*/4, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);

    auto kmon_tags = kmonitor::MetricsTags();
    auto reporter  = std::make_shared<kmonitor::MetricsReporter>("", "", kmon_tags);

    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/true, reporter);

    ASSERT_TRUE(cache_manager->init());
    EXPECT_TRUE(cache_manager->metrics_reporter_thread_.joinable());
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));

    cache_manager->stopMetricsReporter();
    EXPECT_FALSE(cache_manager->metrics_reporter_thread_.joinable());
    cache_manager->stopMetricsReporter();

    cache_manager.reset();
}

TEST_F(KVCacheManagerTest, AllocationWaitObservesReleaseGeneration) {
    auto cache_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/1, /*block_num=*/4, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);
    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false);
    ASSERT_TRUE(cache_manager->init());

    const auto release_capacity = [&] {
        ASSERT_EQ(cache_manager->coordinator_manager_->groupBlockPools().size(), 1u);
        auto       pool  = cache_manager->coordinator_manager_->groupBlockPools().front();
        const auto block = pool->malloc();
        ASSERT_TRUE(block.has_value());
        pool->incRef(*block);
        pool->decRef(*block);
    };
    const auto generation_before_release = cache_manager->allocationGeneration();
    release_capacity();
    EXPECT_TRUE(cache_manager->waitForAllocationChange(generation_before_release, /*timeout_ms=*/1));

    const auto         generation_before_wait = cache_manager->allocationGeneration();
    std::promise<void> waiter_started;
    auto               waiter_ready = waiter_started.get_future();
    auto waiter = std::async(std::launch::async, [cache_manager, generation_before_wait, &waiter_started] {
        waiter_started.set_value();
        return cache_manager->waitForAllocationChange(generation_before_wait, /*timeout_ms=*/1000);
    });
    waiter_ready.get();
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(10)), std::future_status::timeout);
    release_capacity();
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(100)), std::future_status::ready);
    EXPECT_TRUE(waiter.get());
}

TEST_F(KVCacheManagerTest, ConnectorReferenceReleaseWakesAllocationWaiter) {
    auto cache_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/1, /*block_num=*/4, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);
    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false);
    ASSERT_TRUE(cache_manager->init());

    auto resource = std::make_shared<BatchKVCacheResource>();
    resource->resetBatchSize(1);
    resource->initGroups(cache_config.topologyPtr());
    auto tokens = makeDSV4CompleteTokenIds(/*initial_seq_len=*/2, /*max_seq_len=*/4, /*seq_size_per_block=*/2);

    MallocInfo malloc_info{resource, tokens};
    malloc_info.reuse_cache         = false;
    malloc_info.enable_cache_lookup = false;
    ASSERT_TRUE(cache_manager->malloc(malloc_info).success);

    auto connector_ref =
        cache_manager->incrKVCacheRef(resource->cacheResource(0), resource->cacheKeys(0), /*is_connector=*/true);
    ASSERT_NE(connector_ref, nullptr);
    cache_manager->free(FreeInfo{resource, tokens});

    const auto         generation_before_release = cache_manager->allocationGeneration();
    std::promise<void> waiter_started;
    auto               waiter_ready = waiter_started.get_future();
    auto waiter = std::async(std::launch::async, [cache_manager, generation_before_release, &waiter_started] {
        waiter_started.set_value();
        return cache_manager->waitForAllocationChange(generation_before_release, /*timeout_ms=*/1000);
    });
    waiter_ready.get();
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(10)), std::future_status::timeout);

    connector_ref.reset();
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(100)), std::future_status::ready);
    EXPECT_TRUE(waiter.get());
}

TEST_F(KVCacheManagerTest, UpdateKVBlockReleaseWakesAllocationWaiter) {
    auto cache_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/1, /*block_num=*/6, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);
    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false);
    ASSERT_TRUE(cache_manager->init());

    auto resource = std::make_shared<BatchKVCacheResource>();
    resource->resetBatchSize(2);
    resource->initGroups(cache_config.topologyPtr());
    auto tokens = makeDSV4CompleteTokenIds(
        /*initial_seq_len=*/2, /*max_seq_len=*/4, /*seq_size_per_block=*/2, /*batch_size=*/2);

    MallocInfo malloc_info{resource, tokens};
    malloc_info.reuse_cache         = false;
    malloc_info.enable_cache_lookup = false;
    ASSERT_TRUE(cache_manager->malloc(malloc_info).success);

    // The initial batch shares a complete prefix block. Dropping one reference
    // does not release capacity and must not wake allocation waiters.
    ASSERT_EQ(resource->blocks(0, "default").size(), 1u);
    ASSERT_EQ(resource->blocks(1, "default").size(), 1u);
    ASSERT_EQ(resource->blocks(0, "default").back(), resource->blocks(1, "default").back());
    const auto                     shared_free       = cache_manager->freeBlocksNum();
    const auto                     shared_generation = cache_manager->allocationGeneration();
    std::vector<TaggedBlockIdPair> block_update_mapping;
    ASSERT_TRUE(cache_manager->updateKVBlock(
        resource, /*block_src_batch=*/{0}, /*copy_last_block=*/false, block_update_mapping));
    EXPECT_EQ(cache_manager->freeBlocksNum(), shared_free);
    EXPECT_EQ(cache_manager->allocationGeneration(), shared_generation);

    // Fork an independent tail so reducing the batch now releases a physical block.
    ASSERT_TRUE(cache_manager->updateKVBlock(
        resource, /*block_src_batch=*/{0, 0}, /*copy_last_block=*/true, block_update_mapping));
    ASSERT_NE(resource->blocks(0, "default").back(), resource->blocks(1, "default").back());
    const auto         free_before_release       = cache_manager->freeBlocksNum();
    const auto         generation_before_release = cache_manager->allocationGeneration();
    std::promise<void> waiter_started;
    auto               waiter_ready = waiter_started.get_future();
    auto waiter = std::async(std::launch::async, [cache_manager, generation_before_release, &waiter_started] {
        waiter_started.set_value();
        return cache_manager->waitForAllocationChange(generation_before_release, /*timeout_ms=*/1000);
    });
    waiter_ready.get();
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(10)), std::future_status::timeout);

    ASSERT_TRUE(cache_manager->updateKVBlock(
        resource, /*block_src_batch=*/{0}, /*copy_last_block=*/false, block_update_mapping));
    EXPECT_EQ(cache_manager->freeBlocksNum(), free_before_release + 1);
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(100)), std::future_status::ready);
    EXPECT_TRUE(waiter.get());
}

TEST_F(KVCacheManagerTest, WriteKVBlockUsesTargetLayerSpec) {
    auto config     = makeSimpleMhaCacheConfig(2, 4, 2, DataType::TYPE_INT8);
    auto large_spec = makeResolvedMhaSpec(DataType::TYPE_INT8, 1, 8, 2, "large");
    auto small_spec = makeResolvedMhaSpec(DataType::TYPE_INT8, 1, 4, 2, "small");
    config.fromGroupedSpecs(
        {large_spec, small_spec}, {{0}, {1}}, {CacheGroupType::FULL, CacheGroupType::FULL}, {"large", "small"});
    rtp_llm::test::setGroupBlockLayout(config,
                                       {"large", "small"},
                                       {4, 4},
                                       {large_spec->block_size_bytes(), small_spec->block_size_bytes()},
                                       {large_spec->scale_block_size_bytes(), small_spec->scale_block_size_bytes()});
    auto manager = std::make_shared<KVCacheManager>(config, /*warmup=*/false);
    ASSERT_TRUE(manager->init());

    auto k = torch::full({static_cast<int64_t>(small_spec->k_block_size_bytes())}, 7, torch::kInt8);
    auto v = torch::full({static_cast<int64_t>(small_spec->v_block_size_bytes())}, 9, torch::kInt8);
    ASSERT_TRUE(writeKVBlockForTest(*manager, 1, 1, k, v));
    std::vector<int8_t> expected(small_spec->block_size_bytes(), 9);
    std::fill(expected.begin(), expected.begin() + small_spec->k_block_size_bytes(), 7);
    assertBlockBytesEq(manager, 1, 1, expected);
    EXPECT_FALSE(writeKVBlockForTest(*manager, 1, 0, k, v));
    EXPECT_ANY_THROW(writeKVBlockForTest(*manager, 1, 2, k, v));
}

TEST_F(KVCacheManagerTest, WriteKVBlockRejectsMultiGroupLayer) {
    auto config = makeSimpleMhaCacheConfig(1, 4, 2, DataType::TYPE_INT8);
    auto first  = makeResolvedMhaSpec(DataType::TYPE_INT8, 1, 4, 2, "first");
    auto second = makeResolvedMhaSpec(DataType::TYPE_INT8, 1, 4, 2, "second");
    config.fromGroupedSpecs(
        {first, second}, {{0}, {0}}, {CacheGroupType::FULL, CacheGroupType::FULL}, {"first", "second"});
    rtp_llm::test::setGroupBlockLayout(config,
                                       {"first", "second"},
                                       {4, 4},
                                       {first->block_size_bytes(), second->block_size_bytes()},
                                       {first->scale_block_size_bytes(), second->scale_block_size_bytes()});
    auto manager = std::make_shared<KVCacheManager>(config, /*warmup=*/false);
    ASSERT_TRUE(manager->init());
    auto k = torch::zeros({static_cast<int64_t>(first->k_block_size_bytes())}, torch::kInt8);
    auto v = torch::zeros({static_cast<int64_t>(first->v_block_size_bytes())}, torch::kInt8);
    EXPECT_ANY_THROW(writeKVBlockForTest(*manager, 1, 0, k, v));
}

TEST_F(KVCacheManagerTest, SetKVBlockValueAndBlockCopy) {
    // Use non-warmup config so we have usable blocks (block 0 is reserved in DeviceBlockPool).
    auto cache_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/2, /*block_num=*/6, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);
    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false);
    ASSERT_TRUE(cache_manager->init());

    EXPECT_ANY_THROW(cache_manager->blockBatchCopy(torch::zeros({1, 3}, torch::kInt32)));
    EXPECT_ANY_THROW(cache_manager->blockBatchCopy(
        torch::zeros({1, 2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA))));
    EXPECT_NO_THROW(cache_manager->blockBatchCopy(torch::empty({0, 2}, torch::kInt32)));

    auto&        spec    = cache_manager->cacheConfig().group("default").spec;
    const size_t k_bytes = spec->k_block_size_bytes();
    const size_t v_bytes = spec->v_block_size_bytes();
    ASSERT_GT(k_bytes, 0u);
    ASSERT_GT(v_bytes, 0u);

    const int block_src = 1;
    const int block_dst = 3;

    std::vector<int8_t> k_vec(k_bytes, 7);
    std::vector<int8_t> v_vec(v_bytes, 9);
    auto                k_t = torch::from_blob(k_vec.data(), {(int64_t)k_bytes}, torch::kInt8).clone();
    auto                v_t = torch::from_blob(v_vec.data(), {(int64_t)v_bytes}, torch::kInt8).clone();

    ASSERT_TRUE(writeKVBlockForTest(*cache_manager, block_src, k_t, v_t));

    std::vector<int8_t> expected_block(k_bytes + v_bytes, 0);
    std::fill(expected_block.begin(), expected_block.begin() + k_bytes, 7);
    std::fill(expected_block.begin() + k_bytes, expected_block.end(), 9);

    // Check both layers in source block
    assertBlockBytesEq(cache_manager, /*layer_id=*/0, block_src, expected_block);
    assertBlockBytesEq(cache_manager, /*layer_id=*/1, block_src, expected_block);

    // Copy src -> dst and validate
    cache_manager->blockCopy(block_src, block_dst);
    assertBlockBytesEq(cache_manager, /*layer_id=*/0, block_dst, expected_block);
    assertBlockBytesEq(cache_manager, /*layer_id=*/1, block_dst, expected_block);

    // Now overwrite only layer 0 on dst block; layer 1 should remain unchanged.
    std::vector<int8_t> k2_vec(k_bytes, 1);
    std::vector<int8_t> v2_vec(v_bytes, 2);
    auto                k2_t = torch::from_blob(k2_vec.data(), {(int64_t)k_bytes}, torch::kInt8).clone();
    auto                v2_t = torch::from_blob(v2_vec.data(), {(int64_t)v_bytes}, torch::kInt8).clone();
    ASSERT_TRUE(writeKVBlockForTest(*cache_manager, block_dst, /*layer_id=*/0, k2_t, v2_t));

    std::vector<int8_t> expected_layer0(k_bytes + v_bytes, 0);
    std::fill(expected_layer0.begin(), expected_layer0.begin() + k_bytes, 1);
    std::fill(expected_layer0.begin() + k_bytes, expected_layer0.end(), 2);
    assertBlockBytesEq(cache_manager, /*layer_id=*/0, block_dst, expected_layer0);
    assertBlockBytesEq(cache_manager, /*layer_id=*/1, block_dst, expected_block);
}

TEST_F(KVCacheManagerTest, BlockCopyAlsoCopiesScaleWhenQuantized) {
    auto cache_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/2, /*block_num=*/6, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);
    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false);
    ASSERT_TRUE(cache_manager->init());

    const int    block_src   = 1;
    const int    block_dst   = 4;
    const size_t scale_elems = 2;  // local_head_num_kv(=1) * tokens_per_block(=2)

    std::vector<float> src_k = {0.5f, 0.6f};
    std::vector<float> src_v = {1.5f, 1.6f};
    ASSERT_EQ(src_k.size(), scale_elems);
    ASSERT_EQ(src_v.size(), scale_elems);

    for (int layer_id = 0; layer_id < 2; ++layer_id) {
        auto addr = cache_manager->convertIndexToAddr(block_src, layer_id);
        ASSERT_NE(addr.kv_scale_addr, nullptr);

        auto host_k_t = torch::tensor(src_k, torch::kFloat32);
        auto host_v_t = torch::tensor(src_v, torch::kFloat32);

        const size_t kv_scale_stride_bytes = cache_manager->cacheConfig().group("default").kvScaleStrideBytes();
        ASSERT_GT(kv_scale_stride_bytes, 0u);
        const size_t kv_scale_block_bytes = kv_scale_stride_bytes / 2;
        void*        v_scale_addr = static_cast<void*>(static_cast<char*>(addr.kv_scale_addr) + kv_scale_block_bytes);

        auto dst_k_t = torch::from_blob(
            addr.kv_scale_addr, {(int64_t)scale_elems}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
        auto dst_v_t = torch::from_blob(
            v_scale_addr, {(int64_t)scale_elems}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));

        CopyParams cp_k{dst_k_t, host_k_t};
        CopyParams cp_v{dst_v_t, host_v_t};
        runtimeCopy(cp_k);
        runtimeCopy(cp_v);
    }
    runtimeSyncAndCheck();

    // Copy should include both K/V scales.
    cache_manager->blockCopy(block_src, block_dst);
    runtimeSyncAndCheck();

    for (int layer_id = 0; layer_id < 2; ++layer_id) {
        assertScaleEq(cache_manager, layer_id, block_dst, src_k, src_v);
    }
}

TEST_F(KVCacheManagerTest, BlockBatchCopy) {
    auto cache_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/2, /*block_num=*/10, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);
    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false);
    ASSERT_TRUE(cache_manager->init());

    auto&        spec    = cache_manager->cacheConfig().group("default").spec;
    const size_t k_bytes = spec->k_block_size_bytes();
    const size_t v_bytes = spec->v_block_size_bytes();

    const int src_blocks_num = 2;
    const int dst_blocks_num = 4;

    // Initialize src blocks with distinct patterns.
    for (int i = 0; i < src_blocks_num; ++i) {
        const int           block_id = 1 + i;
        std::vector<int8_t> k_vec(k_bytes, static_cast<int8_t>(block_id));
        std::vector<int8_t> v_vec(v_bytes, static_cast<int8_t>(block_id + 10));
        auto                k_t = torch::from_blob(k_vec.data(), {(int64_t)k_bytes}, torch::kInt8).clone();
        auto                v_t = torch::from_blob(v_vec.data(), {(int64_t)v_bytes}, torch::kInt8).clone();
        ASSERT_TRUE(writeKVBlockForTest(*cache_manager, block_id, k_t, v_t));
    }

    std::vector<BlockIdPair> mapping;
    mapping.reserve(dst_blocks_num);
    for (int j = 0; j < dst_blocks_num; ++j) {
        const int dst_block = 1 + src_blocks_num + j;
        const int src_block = 1 + (j % src_blocks_num);
        mapping.push_back({src_block, dst_block});
    }

    cache_manager->blockBatchCopy(mapping);

    // Validate copied blocks for both layers.
    for (int j = 0; j < dst_blocks_num; ++j) {
        const int dst_block = 1 + src_blocks_num + j;
        const int src_block = 1 + (j % src_blocks_num);

        std::vector<int8_t> expected(k_bytes + v_bytes, 0);
        std::fill(expected.begin(), expected.begin() + k_bytes, static_cast<int8_t>(src_block));
        std::fill(expected.begin() + k_bytes, expected.end(), static_cast<int8_t>(src_block + 10));

        assertBlockBytesEq(cache_manager, /*layer_id=*/0, dst_block, expected);
        assertBlockBytesEq(cache_manager, /*layer_id=*/1, dst_block, expected);
    }
}

TEST_F(KVCacheManagerTest, DSV4MallocIncrFreeExposesSevenTypedRegions) {
    auto manager_config = makeCompactDSV4ManagerConfig(/*block_num=*/16);
    auto manager        = std::make_shared<KVCacheManager>(manager_config, /*warmup=*/false);
    ASSERT_TRUE(manager->init());

    const size_t free_before = manager->freeBlocksNum();
    const int    spb         = static_cast<int>(manager_config.seq_size_per_block);
    auto         resource    = makeDSV4BatchResource(manager_config);
    auto         tokens      = makeDSV4CompleteTokenIds(/*initial_seq_len=*/2 * spb + 17,
                                           /*max_seq_len=*/4 * spb + 32,
                                           spb);

    MallocInfo malloc_info{resource, tokens};
    malloc_info.reuse_cache         = false;
    malloc_info.enable_cache_lookup = false;
    auto malloc_result              = manager->malloc(malloc_info);
    ASSERT_TRUE(malloc_result.success);
    ASSERT_EQ(resource->groupNums(), kDsv4PoolNum);

    for (const auto& tag : manager_config.groupTags()) {
        ASSERT_EQ(resource->blocksNum(0, tag), 3) << "group " << tag;
        const auto& blocks = resource->blocks(0, tag);
        if (isFullGroup(manager_config, tag)) {
            EXPECT_FALSE(isNullBlockIdx(blocks[0])) << "paged group " << tag;
            EXPECT_FALSE(isNullBlockIdx(blocks[1])) << "paged group " << tag;
            EXPECT_FALSE(isNullBlockIdx(blocks[2])) << "paged group " << tag;
        } else {
            expectDsv4SwaAllocatedBlocks(manager_config, blocks, tag, "tail group");
        }
    }

    tokens->setSeqLength(4 * spb);
    MallocInfo incr_info{resource, tokens};
    incr_info.reuse_cache         = false;
    incr_info.enable_cache_lookup = false;
    auto incr_result              = manager->malloc(incr_info);
    ASSERT_TRUE(incr_result.success);

    for (const auto& tag : manager_config.groupTags()) {
        EXPECT_EQ(resource->blocksNum(0, tag), 4) << "group " << tag;
    }

    auto layout = manager->getMainModelGroupedCacheLayerLayout();
    ASSERT_EQ(layout.topology().groups().size(), static_cast<size_t>(kDsv4PoolNum));
    EXPECT_EQ(publishedGroupTags(layout.topology()), kDsv4Tags);
    EXPECT_EQ(layout.topology().layers().size(), static_cast<size_t>(manager_config.layer_num));

    const int csa_layer = manager_config.layerIdsForGroup("csa_kv")[0];
    const int hca_layer = manager_config.layerIdsForGroup("hca_kv")[0];
    EXPECT_NE(manager->convertIndexToAddr(csa_layer, "csa_kv", resource->blocks(0, "csa_kv")[0]).kv_addr, nullptr);
    EXPECT_NE(manager->convertIndexToAddr(csa_layer, "indexer_kv", resource->blocks(0, "indexer_kv")[0]).kv_addr,
              nullptr);
    EXPECT_NE(manager->convertIndexToAddr(csa_layer, "csa_state", resource->blocks(0, "csa_state")[2]).kv_addr,
              nullptr);
    EXPECT_NE(manager->convertIndexToAddr(hca_layer, "hca_state", resource->blocks(0, "hca_state").back()).kv_addr,
              nullptr);
    EXPECT_NE(manager->convertIndexToAddr(hca_layer, "hca_kv", resource->blocks(0, "hca_kv")[0]).kv_addr, nullptr);
    EXPECT_NE(manager->convertIndexToAddr(csa_layer, "swa_kv", resource->blocks(0, "swa_kv")[2]).kv_addr, nullptr);
    EXPECT_ANY_THROW((void)manager->convertIndexToAddr(csa_layer, "hca_kv", resource->blocks(0, "hca_kv")[0]));

    FreeInfo free_info{resource, tokens};
    manager->free(free_info);
    EXPECT_EQ(manager->freeBlocksNum(), free_before);
}

TEST_F(KVCacheManagerTest, DSV4LayerRegionBlockTablesMatchInferenceAccessPattern) {
    auto manager_config = makeCompactDSV4ManagerConfig(/*block_num=*/16);
    auto manager        = std::make_shared<KVCacheManager>(manager_config, /*warmup=*/false);
    ASSERT_TRUE(manager->init());

    const int spb      = static_cast<int>(manager_config.seq_size_per_block);
    auto      resource = makeDSV4BatchResource(manager_config);
    auto      tokens   = makeDSV4CompleteTokenIds(/*initial_seq_len=*/3 * spb + 17,
                                           /*max_seq_len=*/4 * spb + 32,
                                           spb);

    MallocInfo malloc_info{resource, tokens};
    malloc_info.reuse_cache         = false;
    malloc_info.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(malloc_info).success);

    auto expectTagGroup = [&](int layer_id, const std::string& tag) {
        EXPECT_EQ(&manager_config.groupForLayer(layer_id, tag), &manager_config.group(tag))
            << "layer=" << layer_id << " tag=" << tag;
        EXPECT_EQ(resource->blocksForLayer(/*batch_id=*/0, layer_id, tag), resource->blocks(0, tag))
            << "layer=" << layer_id << " tag=" << tag;
        EXPECT_EQ(resource->kernelBlocksForLayer(/*batch_id=*/0, layer_id, tag), resource->kernelBlocks(0, tag))
            << "layer=" << layer_id << " tag=" << tag;
    };

    // Flash DSV4 layers 0/1 are SWA-only. Inference resolves typed block tables by semantic tag.
    expectTagGroup(/*layer_id=*/0, "swa_kv");
    EXPECT_THROW((void)manager_config.groupForLayer(/*layer_id=*/0, "csa_kv"), std::exception);
    EXPECT_THROW((void)manager_config.groupForLayer(/*layer_id=*/0, "hca_kv"), std::exception);

    // Layer 2 is CSA: CSA_KV + INDEXER_KV + INDEXER_STATE + CSA_STATE + SWA_KV.
    const int csa_layer = manager_config.layerIdsForGroup("csa_kv")[0];
    expectTagGroup(csa_layer, "csa_kv");
    expectTagGroup(csa_layer, "indexer_kv");
    expectTagGroup(csa_layer, "indexer_state");
    expectTagGroup(csa_layer, "csa_state");
    expectTagGroup(csa_layer, "swa_kv");
    EXPECT_THROW((void)manager_config.groupForLayer(csa_layer, "hca_kv"), std::exception);

    // Layer 3 is HCA: HCA_KV + HCA_STATE + SWA_KV.
    const int hca_layer = manager_config.layerIdsForGroup("hca_kv")[0];
    expectTagGroup(hca_layer, "hca_kv");
    expectTagGroup(hca_layer, "hca_state");
    expectTagGroup(hca_layer, "swa_kv");
    EXPECT_THROW((void)manager_config.groupForLayer(hca_layer, "csa_kv"), std::exception);

    FreeInfo free_info{resource, tokens};
    manager->free(free_info);
}

TEST_F(KVCacheManagerTest, DSV4BlockCopyPreservesTypedRegionBytes) {
    auto manager_config = makeCompactDSV4ManagerConfig(/*block_num=*/8);
    auto manager        = std::make_shared<KVCacheManager>(manager_config, /*warmup=*/false);
    ASSERT_TRUE(manager->init());

    const int spb      = static_cast<int>(manager_config.seq_size_per_block);
    const int seq_len  = 3 * spb + 1;
    auto      resource = makeDSV4BatchResource(manager_config);
    auto      tokens   = makeDSV4CompleteTokenIds(seq_len, seq_len, spb);

    MallocInfo malloc_info{resource, tokens};
    malloc_info.reuse_cache         = false;
    malloc_info.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(malloc_info).success);

    const int src_block      = 1;
    const int dst_block      = 2;
    const int csa_layer      = manager_config.layerIdsForGroup("csa_kv")[0];
    const int hca_layer      = manager_config.layerIdsForGroup("hca_kv")[0];
    const int swa_only_layer = 0;

    for (const auto& tag : manager_config.groupTags()) {
        const auto& blocks = resource->blocks(0, tag);
        EXPECT_NE(std::find(blocks.begin(), blocks.end(), src_block), blocks.end()) << "group " << tag;
        if (!isHcaStateGroup(manager_config, tag)) {
            EXPECT_NE(std::find(blocks.begin(), blocks.end(), dst_block), blocks.end()) << "group " << tag;
        }
    }

    struct RegionCase {
        std::string tag;
        int         layer_id;
        uint8_t     pattern;
    };

    const std::vector<RegionCase> cases = {
        {"swa_kv", csa_layer, 0x11},
        {"csa_kv", csa_layer, 0x22},
        {"indexer_kv", csa_layer, 0x33},
        {"indexer_state", csa_layer, 0x44},
        {"csa_state", csa_layer, 0x55},
        {"hca_kv", hca_layer, 0x66},
        {"hca_state", hca_layer, 0x77},
        {"swa_kv", swa_only_layer, 0x88},
    };

    for (const auto& region_case : cases) {
        const size_t bytes = manager_config.group(region_case.tag).spec->block_size_bytes();
        ASSERT_GT(bytes, 0u);
        writeDsv4RegionPattern(manager, src_block, region_case.layer_id, region_case.tag, bytes, region_case.pattern);
        writeDsv4RegionPattern(manager, dst_block, region_case.layer_id, region_case.tag, bytes, 0);
        assertDsv4RegionPatternEq(
            manager, src_block, region_case.layer_id, region_case.tag, bytes, region_case.pattern);
        assertDsv4RegionPatternEq(manager, dst_block, region_case.layer_id, region_case.tag, bytes, 0);
    }

    std::vector<TaggedBlockIdPair> copy_mapping;
    copy_mapping.reserve(manager_config.topology().groups().size());
    for (const auto& group : manager_config.topology().groups()) {
        copy_mapping.push_back({group.tag, src_block, dst_block});
    }
    manager->blockBatchCopyByGroup(copy_mapping);
    runtimeSyncAndCheck();

    for (const auto& region_case : cases) {
        const size_t bytes = manager_config.group(region_case.tag).spec->block_size_bytes();
        assertDsv4RegionPatternEq(
            manager, dst_block, region_case.layer_id, region_case.tag, bytes, region_case.pattern);
    }

    FreeInfo free_info{resource, tokens};
    manager->free(free_info);
}

TEST_F(KVCacheManagerTest, DSV4InsertIntoDeviceBlockCacheThenReuseSamePrefix) {
    auto manager_config = makeCompactDSV4ManagerConfig(/*block_num=*/16);
    auto manager        = std::make_shared<KVCacheManager>(manager_config, /*warmup=*/false);
    ASSERT_TRUE(manager->init());

    const int spb     = static_cast<int>(manager_config.seq_size_per_block);
    const int seq_len = 3 * spb + 17;

    auto first_resource = makeDSV4BatchResource(manager_config);
    auto first_tokens   = makeDSV4CompleteTokenIds(seq_len, seq_len, spb);

    MallocInfo first_malloc{first_resource, first_tokens};
    first_malloc.reuse_cache         = true;
    first_malloc.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(first_malloc).success);

    std::unordered_map<std::string, BlockIndicesType> first_blocks;
    for (const auto& tag : manager_config.groupTags()) {
        first_blocks.emplace(tag, first_resource->blocks(0, tag));
    }

    InsertInfo insert_info{first_resource, first_tokens, /*is_resident=*/false};
    {
        size_t resident_prefix_length = 0;
        manager->insertIntoCache(insert_info, resident_prefix_length);
    }

    FreeInfo first_free{first_resource, first_tokens};
    manager->free(first_free);

    auto second_resource = makeDSV4BatchResource(manager_config);
    auto second_tokens   = makeDSV4CompleteTokenIds(seq_len, seq_len, spb);

    MallocInfo second_malloc{second_resource, second_tokens};
    second_malloc.reuse_cache         = true;
    second_malloc.enable_cache_lookup = true;
    auto reuse_result                 = manager->malloc(second_malloc);
    ASSERT_TRUE(reuse_result.success);
    EXPECT_GE(reuse_result.reuse_len, spb);

    for (const auto& tag : dsv4GroupTagsByType(manager_config, CacheGroupType::FULL)) {
        ASSERT_GE(second_resource->blocksNum(0, tag), 3) << "paged group " << tag;
        EXPECT_EQ(second_resource->blocks(0, tag)[0], first_blocks[tag][0]);
        EXPECT_EQ(second_resource->blocks(0, tag)[1], first_blocks[tag][1]);
    }
    for (const auto& tag : dsv4FixedTailGroupTags(manager_config)) {
        if (manager_config.group(tag).policy.enable_prefix_reuse == false) {
            continue;
        }
        ASSERT_GE(second_resource->blocksNum(0, tag), 3) << "tail group " << tag;
        EXPECT_EQ(second_resource->blocks(0, tag)[2], first_blocks[tag][2]);
    }

    FreeInfo second_free{second_resource, second_tokens};
    manager->free(second_free);
}

TEST_F(KVCacheManagerTest, DSV4InitReuseKeepsSWAPrefixTailBlock) {
    auto manager_config = makeCompactDSV4ManagerConfig(/*block_num=*/64);
    auto manager        = std::make_shared<KVCacheManager>(manager_config, /*warmup=*/false);
    ASSERT_TRUE(manager->init());

    const int spb = static_cast<int>(manager_config.seq_size_per_block);

    auto first_resource = makeDSV4BatchResource(manager_config);
    auto first_tokens   = makeDSV4CompleteTokenIds(/*initial_seq_len=*/4 * spb, /*max_seq_len=*/4 * spb + 1, spb);

    MallocInfo first_malloc{first_resource, first_tokens};
    first_malloc.reuse_cache         = false;
    first_malloc.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(first_malloc).success);

    std::unordered_map<std::string, BlockIdxType> first_swa_tail_blocks;
    for (const auto& tag : dsv4FixedTailGroupTags(manager_config)) {
        ASSERT_EQ(first_resource->blocksNum(0, tag), 4) << "first SWA group " << tag;
        expectDsv4SwaAllocatedBlocks(manager_config, first_resource->blocks(0, tag), tag, "first SWA");
        first_swa_tail_blocks[tag] = first_resource->blocks(0, tag)[3];
    }

    // Simulate one generated token before inserting into the device cache, so
    // the fourth full block is cached and can be reused by the next prefill.
    first_tokens->setSeqLength(4 * spb + 1);
    {
        size_t resident_prefix_length = 0;
        manager->insertIntoCache(InsertInfo{first_resource, first_tokens, /*is_resident=*/false},
                                 resident_prefix_length);
    }
    manager->free(FreeInfo{first_resource, first_tokens});

    auto second_resource = makeDSV4BatchResource(manager_config);
    auto second_tokens   = makeDSV4CompleteTokenIds(/*initial_seq_len=*/24 * spb, /*max_seq_len=*/24 * spb, spb);

    MallocInfo second_malloc{second_resource, second_tokens};
    second_malloc.reuse_cache                  = true;
    second_malloc.enable_cache_lookup          = true;
    second_malloc.enable_remove_skipped_blocks = false;
    auto reuse_result                          = manager->malloc(second_malloc);
    ASSERT_TRUE(reuse_result.success);
    EXPECT_EQ(reuse_result.reuse_len, 4 * spb);

    for (const auto& tag : dsv4FixedTailGroupTags(manager_config)) {
        if (manager_config.group(tag).policy.enable_prefix_reuse == false) {
            continue;
        }
        const auto& blocks = second_resource->blocks(0, tag);
        ASSERT_EQ(blocks.size(), 24u) << "second SWA group " << tag;
        EXPECT_TRUE(isNullBlockIdx(blocks[2])) << "SWA reuse prefix penultimate block is NULL (no prev lookup)";
        EXPECT_EQ(blocks[3], first_swa_tail_blocks[tag]) << "SWA reuse prefix tail block must stay readable";
        EXPECT_FALSE(isNullBlockIdx(blocks[22])) << "second SWA group " << tag << " fresh tail block 22";
        EXPECT_FALSE(isNullBlockIdx(blocks[23])) << "second SWA group " << tag << " fresh tail block 23";
    }

    manager->free(FreeInfo{second_resource, second_tokens});
}

TEST_F(KVCacheManagerTest, Init_ReturnTrue_WhenHostCacheDisabled) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache = false;

    auto kv_cache_manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    EXPECT_TRUE(kv_cache_manager->init());
    ASSERT_NE(kv_cache_manager->blockTreeCache(), nullptr);
    EXPECT_FALSE(kv_cache_manager->blockTreeCache()->isHostCacheEnabled());
}

TEST_F(KVCacheManagerTest, InitRejectsInvalidRemoteExecutorConfigurationBeforeAllocation) {
    const auto cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    for (size_t queue_size : {0u, 1u}) {
        SCOPED_TRACE(queue_size);
        KVCacheConfig kv_cache_config;
        kv_cache_config.enable_remote_cache          = true;
        kv_cache_config.kvcm_asyncwrapper_thread_num = 0;
        kv_cache_config.kvcm_asyncwrapper_queue_size = queue_size;
        auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
        EXPECT_FALSE(manager->init());
        EXPECT_EQ(manager->blockTreeCache(), nullptr);
    }
}

TEST_F(KVCacheManagerTest, Init_Throws_WhenHostCacheEnabledButSizeMissing) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache          = true;
    kv_cache_config.reuse_cache                  = true;
    kv_cache_config.memory_cache_size_mb         = 0;
    kv_cache_config.memory_cache_sync_timeout_ms = 1;

    auto kv_cache_manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    EXPECT_FALSE(kv_cache_manager->init());
}

TEST_F(KVCacheManagerTest, Init_Throws_WhenHostCacheEnabledButSyncTimeoutInvalid) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache          = true;
    kv_cache_config.reuse_cache                  = true;
    kv_cache_config.memory_cache_size_mb         = 10;
    kv_cache_config.memory_cache_sync_timeout_ms = 0;  // mock coordinator init failed

    auto kv_cache_manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    EXPECT_THROW(kv_cache_manager->init(), std::runtime_error);
}

TEST_F(KVCacheManagerTest, TieredHostCacheIsOwnedOnlyByBlockTreeCache) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.reuse_cache          = true;
    kv_cache_config.memory_cache_size_mb = 1;

    auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    ASSERT_TRUE(manager->init());
    ASSERT_NE(manager->blockTreeCache(), nullptr);
    EXPECT_TRUE(manager->blockTreeCache()->isHostCacheEnabled());
    ASSERT_EQ(manager->blockTreeCache()->groupSets().size(), 1u);
    EXPECT_NE(manager->blockTreeCache()->groupSets().front()->hostPool(), nullptr);
}

// Gate workflow submission, but keep the real asynchronous GPU/host copies.
// This models several scheduler LOADING_CACHE requests overlapping watermark
// eviction without relying on copy duration or concurrent scheduler threads.
class GatedPayloadTransferEngine: public block_tree_cache_test::ScriptedPerRankBlockTransferEngine {
public:
    using ScriptedPerRankBlockTransferEngine::ScriptedPerRankBlockTransferEngine;

    void arm(const std::shared_ptr<block_tree_cache_test::CallbackBarrier>& barrier) {
        std::lock_guard<std::mutex> lock(mutex_);
        barrier_ = barrier;
    }

    std::shared_ptr<TransferAsyncContext> executeBatch(TransferTask task) override {
        std::shared_ptr<block_tree_cache_test::CallbackBarrier> barrier;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            barrier = barrier_;
        }
        if (barrier) {
            barrier->enterAndWait();
        }
        return ScriptedPerRankBlockTransferEngine::executeBatch(std::move(task));
    }

private:
    std::mutex                                              mutex_;
    std::shared_ptr<block_tree_cache_test::CallbackBarrier> barrier_;
};

class KVCachePayloadTest: public KVCacheManagerTest {
protected:
    struct Request {
        BatchKVCacheResourcePtr resource;
        CompleteTokenIdsPtr     tokens;
        CacheKeysType           keys;
        int                     pattern_id;
    };

    Request request(int pattern_id, int blocks = 3) {
        auto      input        = std::make_shared<GenerateInput>();
        const int seq_len      = (blocks - 1) * 8 + 1;
        input->input_ids       = torch::arange(pattern_id * 1000, pattern_id * 1000 + seq_len, torch::kInt32);
        input->generate_config = std::make_shared<GenerateConfig>();
        auto tokens            = std::make_shared<CompleteTokenIds>(1, 1, seq_len + 16, 8);
        tokens->init(input);
        return {makeDSV4BatchResource(manager_->cacheConfig()), tokens, {}, pattern_id};
    }

    // Pattern varies within K/V, scales, layers, blocks and requests. Comparing
    // raw bytes also catches scale corruption that float tolerances could hide.
    torch::Tensor payload(int pattern_id, int block, int layer, bool scale) const {
        const auto&  config = manager_->cacheConfig();
        const size_t bytes =
            scale ? config.group("default").kvScaleStrideBytes() : config.group("default").kvBlockStrideBytes();
        auto host = torch::empty({static_cast<int64_t>(bytes)}, torch::kUInt8);
        // Keep tuple identity in 32 bits: an additive uint8_t seed can make
        // entire regions identical after wrapping, hiding cross-region copies.
        uint32_t state = (static_cast<uint32_t>(pattern_id) << 16) | (static_cast<uint32_t>(block) << 8)
                         | (static_cast<uint32_t>(layer) << 1) | static_cast<uint32_t>(scale);
        for (size_t i = 0; i < bytes; ++i) {
            // Fixed-seed xorshift32: deterministic, with no test RNG state.
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            host.data_ptr<uint8_t>()[i] = static_cast<uint8_t>(state);
        }
        return host;
    }

    void devicePayload(const Request& req, bool write, int block_count) {
        ASSERT_GE(req.resource->blocksNum(0, "default"), block_count);
        for (int block = 0; block < block_count; ++block) {
            for (int layer = 0; layer < 3; ++layer) {
                const auto addr = manager_->convertIndexToAddr(req.resource->blocks(0, "default")[block], layer);
                for (bool scale : {false, true}) {
                    SCOPED_TRACE(::testing::Message() << "request=" << req.pattern_id << " block=" << block
                                                      << " layer=" << layer << " scale=" << scale);
                    auto  expected = payload(req.pattern_id, block, layer, scale);
                    void* ptr      = scale ? addr.kv_scale_addr : addr.kv_addr;
                    ASSERT_NE(ptr, nullptr);
                    auto device = torch::from_blob(
                        ptr, expected.sizes(), torch::TensorOptions(torch::kUInt8).device(torch::kCUDA));
                    if (write) {
                        device.copy_(expected);
                    } else {
                        auto host = device.cpu();
                        ASSERT_TRUE(torch::equal(host, expected));
                    }
                }
            }
        }
        runtimeSyncAndCheck();
    }

    void seed(Request& req) {
        MallocInfo info{req.resource, req.tokens};
        info.enable_cache_lookup = false;
        const auto result        = manager_->malloc(info);
        ASSERT_TRUE(result.success);
        ASSERT_EQ(result.async_context, nullptr);
        ASSERT_NO_FATAL_FAILURE(devicePayload(req, /*write=*/true, 3));
        ASSERT_NO_FATAL_FAILURE(devicePayload(req, /*write=*/false, 3));
        req.keys = req.resource->cacheKeys(0);
        req.keys.resize(2);  // Only the two complete blocks are reusable.
        {
            size_t resident_prefix_length = 0;
            manager_->insertIntoCache(InsertInfo{req.resource, req.tokens, false}, resident_prefix_length);
        }
        manager_->free(FreeInfo{req.resource, req.tokens});
    }

    void hostPayload(const Request& req) {
        auto                        cache = manager_->blockTreeCache();
        std::lock_guard<std::mutex> lock(cache->mutex_);
        const auto                  path = cache->tree()->findNode(req.keys);
        ASSERT_EQ(path.size(), 2u);
        for (size_t block = 0; block < path.size(); ++block) {
            const auto& resource = path[block]->group_set_resources[0];
            ASSERT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
            ASSERT_FALSE(resource.hasTier(Tier::DEVICE));
            ASSERT_TRUE(resource.hasTier(Tier::HOST));
            const auto buffer = cache->groupSets()[0]->hostPool()->blockBuffer(resource.host_block);
            size_t     offset = 0;
            for (int layer = 0; layer < 3; ++layer) {
                for (bool scale : {false, true}) {
                    SCOPED_TRACE(::testing::Message() << "host request=" << req.pattern_id << " block=" << block
                                                      << " layer=" << layer << " scale=" << scale);
                    auto expected = payload(req.pattern_id, block, layer, scale);
                    ASSERT_LE(offset + expected.nbytes(), buffer.payload_bytes);
                    auto actual =
                        torch::from_blob(static_cast<uint8_t*>(buffer.addr) + offset, expected.sizes(), torch::kUInt8);
                    ASSERT_TRUE(torch::equal(actual, expected));
                    offset += expected.nbytes();
                }
            }
            EXPECT_EQ(offset, buffer.payload_bytes);
        }
    }

    void evict() {
        auto cache = manager_->blockTreeCache();
        // Capacity is 16: a positive ratio below 1/16 targets zero used
        // blocks. Pending loads and request-held device blocks are ineligible.
        BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache, Tier::DEVICE, 0.01);
        BlockTreeCacheTestPeer::runMaintenanceForTest(*cache);
    }

    void roundTrip(bool concurrent) {
        auto          config = makeSimpleMhaCacheConfig(3, 17, 8, DataType::TYPE_INT8, 2, 64);
        KVCacheConfig options;
        options.enable_memory_cache          = true;
        options.reuse_cache                  = true;
        options.memory_cache_size_mb         = 4;
        options.memory_cache_sync_timeout_ms = 30000;
        manager_                             = std::make_shared<KVCacheManager>(config, false, nullptr, options);
        ASSERT_TRUE(manager_->init());
        for (bool scale : {false, true}) {
            // Regression for the old 8-bit additive pattern's exact collision.
            ASSERT_FALSE(torch::equal(payload(4, 0, 2, scale), payload(1, 1, 0, scale)));
        }
        auto cache = manager_->blockTreeCache();
        ASSERT_EQ(cache->groupSets().size(), 1u);
        auto engine = std::make_shared<GatedPayloadTransferEngine>(cache->groupSets());
        ASSERT_NO_FATAL_FAILURE(BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, engine));
        BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache, Tier::DEVICE, 0.0);
        BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache, Tier::HOST, 0.0);

        auto a = request(1);
        auto b = request(2);
        ASSERT_NO_FATAL_FAILURE(seed(a));
        ASSERT_NO_FATAL_FAILURE(seed(b));
        evict();
        BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
        BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache, Tier::DEVICE, 0.0);
        ASSERT_NO_FATAL_FAILURE(hostPayload(a));
        ASSERT_NO_FATAL_FAILURE(hostPayload(b));
        ASSERT_EQ(manager_->freeBlocksNum(), 16u);

        // Reallocate and overwrite EVERY usable device slot. The round-trip
        // cannot pass by reading old GPU bytes even if load-back is a no-op.
        auto       poison = request(9, 16);
        MallocInfo poison_info{poison.resource, poison.tokens};
        poison_info.enable_cache_lookup = false;
        ASSERT_TRUE(manager_->malloc(poison_info).success);
        ASSERT_EQ(manager_->freeBlocksNum(), 0u);
        ASSERT_NO_FATAL_FAILURE(devicePayload(poison, /*write=*/true, 16));
        manager_->free(FreeInfo{poison.resource, poison.tokens});

        auto c = request(3);
        auto d = request(4);
        if (concurrent) {
            ASSERT_NO_FATAL_FAILURE(seed(c));
            ASSERT_NO_FATAL_FAILURE(seed(d));
        }

        auto barrier = std::make_shared<block_tree_cache_test::CallbackBarrier>();
        // Must release before manager destruction, including fatal assertions.
        struct ReleaseBarrier {
            std::shared_ptr<block_tree_cache_test::CallbackBarrier> barrier;
            ~ReleaseBarrier() {
                barrier->release();
            }
        } release_barrier{barrier};
        if (concurrent) {
            engine->arm(barrier);
        }

        // Match the scheduler's initial-allocation lane: admit both requests
        // before polling either load context. No incremental async malloc.
        auto       load_a   = request(1);
        auto       load_b   = request(2);
        const auto result_a = manager_->malloc(MallocInfo{load_a.resource, load_a.tokens});
        const auto result_b = manager_->malloc(MallocInfo{load_b.resource, load_b.tokens});
        ASSERT_TRUE(result_a.success);
        ASSERT_TRUE(result_b.success);
        ASSERT_NE(result_a.async_context, nullptr);
        ASSERT_NE(result_b.async_context, nullptr);
        if (concurrent) {
            evict();
            // Two separate load tasks plus at least one eviction task must
            // reach the gate concurrently, not merely finish in one run.
            ASSERT_TRUE(barrier->waitUntilEnteredFor(3, std::chrono::seconds(10)));
            EXPECT_FALSE(result_a.async_context->done());
            EXPECT_FALSE(result_b.async_context->done());
            std::lock_guard<std::mutex> lock(cache->mutex_);
            for (const auto* req : {&a, &b, &c, &d}) {
                const auto path = cache->tree()->findNode(req->keys);
                ASSERT_EQ(path.size(), 2u);
                for (size_t block = 0; block < path.size(); ++block) {
                    // FULL eviction starts at the leaf; its completion makes
                    // the parent eligible for the next watermark pass.
                    const auto expected = req->pattern_id <= 2 ? GroupSetTransferState::LOADING :
                                          block == 1           ? GroupSetTransferState::EVICTING :
                                                                 GroupSetTransferState::IDLE;
                    EXPECT_EQ(path[block]->group_set_resources[0].transfer_state, expected);
                }
            }
        }
        barrier->release();
        for (const auto& context : {result_a.async_context, result_b.async_context}) {
            context->waitDone();
            ASSERT_TRUE(context->done());
            ASSERT_TRUE(context->success()) << context->errorInfo().ToString();
        }
        BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
        BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache, Tier::DEVICE, 0.0);
        // The last partial block is new inference space; only the two complete
        // blocks are loaded and must match the original bytes.
        for (const auto* req : {&load_a, &load_b}) {
            ASSERT_EQ(req->resource->blocksNum(0, "default"), 3);
            ASSERT_NO_FATAL_FAILURE(devicePayload(*req, /*write=*/false, 2));
        }
        if (concurrent) {
            // A/B keep their device copies while load_a/load_b hold request
            // references. The same watermark still evicts the idle C/D blocks.
            {
                std::lock_guard<std::mutex> lock(cache->mutex_);
                for (const auto* req : {&a, &b}) {
                    const auto path = cache->tree()->findNode(req->keys);
                    ASSERT_EQ(path.size(), 2u);
                    for (const auto* node : path) {
                        const auto& resource = node->group_set_resources[0];
                        EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
                        EXPECT_TRUE(resource.hasTier(Tier::DEVICE));
                    }
                }
            }
            ASSERT_NO_FATAL_FAILURE(hostPayload(c));
            ASSERT_NO_FATAL_FAILURE(hostPayload(d));
        }
        EXPECT_EQ(manager_->freeBlocksNum(), 10u);  // Two live three-block requests.
        size_t d2h = 0;
        size_t h2d = 0;
        for (const auto& desc : engine->descriptors()) {
            if (desc.source_tier == Tier::DEVICE && desc.target_tier == Tier::HOST) {
                ++d2h;
            } else if (desc.source_tier == Tier::HOST && desc.target_tier == Tier::DEVICE) {
                ++h2d;
            } else {
                ADD_FAILURE() << "unexpected transfer direction";
            }
        }
        EXPECT_EQ(d2h, concurrent ? 8u : 4u);  // Initial A/B, then only idle C/D.
        EXPECT_EQ(h2d, 4u);
        manager_->free(FreeInfo{load_a.resource, load_a.tokens});
        manager_->free(FreeInfo{load_b.resource, load_b.tokens});
        if (concurrent) {
            // Releasing the request references makes A/B eligible again.
            evict();
            BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
            BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache, Tier::DEVICE, 0.0);
            ASSERT_NO_FATAL_FAILURE(hostPayload(a));
            ASSERT_NO_FATAL_FAILURE(hostPayload(b));
        }
        BlockTreeCacheTestPeer::reclaimBlocksForTest(*cache, 100, Tier::DEVICE);
        BlockTreeCacheTestPeer::reclaimBlocksForTest(*cache, 100, Tier::HOST);
        EXPECT_EQ(manager_->freeBlocksNum(), 16u);
        EXPECT_EQ(cache->groupSets()[0]->hostPool()->usedBlocksNum(), 0u);
    }

    std::shared_ptr<KVCacheManager> manager_;
};

TEST_F(KVCachePayloadTest, WriteEvictLoadBackPreservesEveryKVAndScaleByte) {
    roundTrip(/*concurrent=*/false);
}

TEST_F(KVCachePayloadTest, ConcurrentEvictionAndTwoLoadBacksPreserveEveryKVAndScaleByte) {
    roundTrip(/*concurrent=*/true);
}

TEST_F(KVCacheManagerTest, ExecuteFunctionReportsInvalidRequestForEmptyMemoryRequest) {
    auto cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    auto manager      = std::make_shared<KVCacheManager>(cache_config);
    ASSERT_TRUE(manager->init());

    FunctionRequestPB request;
    request.mutable_mem_request();
    FunctionResponsePB response;
    EXPECT_TRUE(manager->executeFunction(request, response));
    ASSERT_TRUE(response.has_mem_response());
    EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::INVALID_REQUEST);
}

TEST_F(KVCacheManagerTest, ExecuteFunctionFormsNoResponseForUnsupportedRequestType) {
    auto cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    auto manager      = std::make_shared<KVCacheManager>(cache_config);
    ASSERT_TRUE(manager->init());

    FunctionRequestPB  request;
    FunctionResponsePB response;
    EXPECT_FALSE(manager->executeFunction(request, response));
    EXPECT_FALSE(response.has_mem_response());
}

static void appendValidGroupedTransfer(const std::shared_ptr<KVCacheManager>& manager, FunctionRequestPB& request) {
    ASSERT_NE(manager->blockTreeCache(), nullptr);
    const TransferDescriptor descriptor = TransferDescriptor::deviceToHost(/*group_id=*/0, {1}, /*host_block=*/1);
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(*request.mutable_mem_request(),
                                                              TransferTask({descriptor}, std::chrono::seconds(30)),
                                                              manager->blockTreeCache()->groupSets()));
}

class RecordingBatchTransferEngine final: public PerRankBlockTransferEngine {
public:
    explicit RecordingBatchTransferEngine(std::vector<GroupSetPtr> groups = {}):
        PerRankBlockTransferEngine(std::move(groups)) {}

    std::shared_ptr<TransferAsyncContext> executeBatch(TransferTask task) override {
        ++submitted_batch_count;
        submitted_descriptor_count += task.descriptors().size();
        TransferResult result(completion_error);
        result.block_errors = copy_errors;
        for (const auto error : copy_errors) {
            result.merge({completion_error, error});
        }
        result.buffer_safe = buffer_safe;
        last_trace = task.traceId();
        last_proof = task.completionProof();
        return std::make_shared<CompletedTransferAsyncContext>(
            std::move(result), task.descriptors().size(), task.completionProof());
    }

    size_t                      submitted_batch_count{0};
    size_t                      submitted_descriptor_count{0};
    std::vector<CacheCopyError> copy_errors;
    ErrorInfo                   completion_error{ErrorInfo::OkStatus()};
    bool                        buffer_safe{false};
    uint64_t                    last_trace{0};
    std::shared_ptr<TransferBufferSafety> last_proof;
};

TEST_F(KVCacheManagerTest, FrozenTransferRecoveryObservesLateProofWithoutRepeatingBusinessSettlement) {
    auto cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    EXPECT_TRUE(manager->frozenTasks().empty());
    ASSERT_TRUE(manager->init());
    const auto& groups = manager->blockTreeCache()->groupSets();
    auto engine = std::make_shared<RecordingBatchTransferEngine>(groups);
    engine->completion_error = ErrorInfo(ErrorCode::TRANSFER_COMPLETION_UNKNOWN, "local completion unknown");
    manager->stopFrozenTaskRecovery();  // Quiesce readers before replacing test-only execution state.
    manager->block_tree_cache_->transfer_dispatcher_ = std::make_unique<BlockTransferDispatcher>(engine);
    manager->block_tree_cache_->setCompletionCleanup(manager->completion_cleanup_);
    const auto pool = groups.front()->hostPool();
    ASSERT_NE(pool, nullptr);
    const auto block = pool->malloc();
    ASSERT_TRUE(block.has_value());
    pool->incTreeRef(*block, BlockTreeRefType::EVICT);
    size_t settlements = 0;
    manager->block_tree_cache_->transfer_dispatcher_->runTransfer(
        TransferTask({TransferDescriptor::deviceToHost(0, {1}, *block)}, std::chrono::seconds(30)),
        [&](TransferResult result) {
            ++settlements;
            EXPECT_EQ(result.status.code(), ErrorCode::TRANSFER_COMPLETION_UNKNOWN);
            EXPECT_TRUE(pool->isFrozen(*block));
            pool->decTreeRef(*block, BlockTreeRefType::EVICT);
        }, "evict");
    ASSERT_EQ(settlements, 1u);
    const auto records = manager->frozenTasks();
    ASSERT_EQ(records.size(), 1u);
    const auto record = records.front();
    const auto failure = record->failure().status.ToString();
    const auto diagnostics = record->failure().execution_diagnostics;
    ASSERT_NE(engine->last_proof, nullptr);
    EXPECT_FALSE(record->execution().remote);
    EXPECT_EQ(manager->completion_cleanup_->size(), 0u);
    FrozenTaskRecovery recovery([&] { return manager->frozenTasks(); },
                                [&](const auto& execution, int timeout_ms) {
                                    return manager->queryTransferCompletion(execution, timeout_ms);
                                });
    EXPECT_EQ(recovery.runOnce(1000).released, 0u);
    EXPECT_TRUE(pool->isFrozen(*block));
    // The physical producer supplies proof independently of its failed business result.
    engine->last_proof->report(true);
    EXPECT_EQ(recovery.runOnce(1000).released, 1u);
    EXPECT_FALSE(pool->isAllocated(*block));
    EXPECT_EQ(pool->referencedBlocksNum(BlockTreeRefType::FROZEN), 0u);
    EXPECT_EQ(record->snapshot().state, FrozenTask::State::RELEASED);
    EXPECT_EQ(record->failure().status.ToString(), failure);
    EXPECT_EQ(record->failure().execution_diagnostics, diagnostics);
    EXPECT_EQ(settlements, 1u);
    EXPECT_EQ(engine->submitted_batch_count, 1u);
    EXPECT_TRUE(manager->frozenTasks().empty());
    EXPECT_TRUE(manager->frozenTasks().empty());
    EXPECT_EQ(record->snapshot().state, FrozenTask::State::RELEASED);
    EXPECT_EQ(manager->block_tree_cache_->transfer_dispatcher_->taskRegistry().size(), 1u);
    EXPECT_TRUE(manager->queryTransferCompletion(record->execution(), 1000).all_safe);
    EXPECT_EQ(recovery.runOnce(1000).queried, 0u);
    EXPECT_EQ(manager->completion_cleanup_->size(), 1u);
    const auto cleaned = manager->completion_cleanup_->drain(
        [&](const auto& target, const auto& traces, int timeout) {
            return manager->forgetTransferCompletion(target, traces, timeout);
        }, 1000);
    EXPECT_EQ(cleaned.forgotten, 1u);
    EXPECT_EQ(manager->block_tree_cache_->transfer_dispatcher_->taskRegistry().size(), 0u);
    EXPECT_EQ(record->failure().status.ToString(), failure);
    EXPECT_EQ(settlements, 1u);
}

TEST_F(KVCacheManagerTest, BackgroundRecoveryReclaimsLocalTargetsAndPublishesCapacity) {
    auto cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig config;
    config.enable_memory_cache = true;
    config.memory_cache_size_mb = 1;
    config.block_tree_frozen_recovery_interval_ms = 20;
    auto monitor = std::make_shared<kmonitor::KMonitor>("unfreeze_background_test");
    monitor->SetServiceName("");
    auto reporter = std::make_shared<kmonitor::MetricsReporter>(monitor, "", kmonitor::MetricsTags());
    auto manager = std::make_shared<KVCacheManager>(cache_config, false, reporter, config);
    ASSERT_TRUE(manager->init());
    manager->stopFrozenTaskRecovery();
    const auto& groups = manager->blockTreeCache()->groupSets();
    auto engine = std::make_shared<RecordingBatchTransferEngine>(groups);
    engine->completion_error = ErrorInfo(ErrorCode::TRANSFER_COMPLETION_UNKNOWN, "local I/O outcome unknown");
    manager->block_tree_cache_->transfer_dispatcher_ = std::make_unique<BlockTransferDispatcher>(engine);
    manager->block_tree_cache_->setCompletionCleanup(manager->completion_cleanup_);
    auto pool = groups.front()->hostPool();
    ASSERT_NE(pool, nullptr);
    const auto block = pool->malloc();
    ASSERT_TRUE(block.has_value());
    pool->incTreeRef(*block, BlockTreeRefType::EVICT);
    auto released = std::make_shared<std::promise<void>>();
    auto ready = released->get_future();
    // FrozenTask prepares its release callback before acquiring the hold.
    pool->setCapacityChangeCallback([released] { released->set_value(); });
    size_t settlements = 0;
    manager->block_tree_cache_->transfer_dispatcher_->runTransfer(
        TransferTask({TransferDescriptor::deviceToHost(0, {1}, *block)}, std::chrono::seconds(30)),
        [&](TransferResult result) {
            ++settlements;
            EXPECT_EQ(result.status.code(), ErrorCode::TRANSFER_COMPLETION_UNKNOWN);
            pool->decTreeRef(*block, BlockTreeRefType::EVICT);
        }, "evict");
    auto records = manager->frozenTasks();
    ASSERT_EQ(records.size(), 1u);
    ASSERT_NE(engine->last_proof, nullptr);
    engine->last_proof->report(true);
    ASSERT_TRUE(manager->startFrozenTaskRecovery());
    ASSERT_EQ(ready.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    const auto release_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (records.front()->snapshot().state != FrozenTask::State::RELEASED
           && std::chrono::steady_clock::now() < release_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(records.front()->snapshot().state, FrozenTask::State::RELEASED);
    EXPECT_FALSE(pool->isAllocated(*block));
    EXPECT_EQ(pool->referencedBlocksNum(BlockTreeRefType::FROZEN), 0u);
    EXPECT_EQ(settlements, 1u);
    EXPECT_EQ(engine->submitted_batch_count, 1u);
    EXPECT_EQ(records.front()->failure().status.code(), ErrorCode::TRANSFER_COMPLETION_UNKNOWN);
    const auto trace = std::get<uint64_t>(records.front()->execution().trace_id);
    std::weak_ptr<FrozenTask> weak_record = records.front();
    records.clear();
    // Only the next background enumeration may prune the managed record; this
    // wait deliberately does not call frozenTasks() from the test thread.
    const auto prune_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while ((!weak_record.expired() || manager->completion_cleanup_->size() != 0)
           && std::chrono::steady_clock::now() < prune_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(weak_record.expired());
    manager->stopFrozenTaskRecovery();
    EXPECT_DOUBLE_EQ(snapshotUnfreezeBlocks(reporter, pool->poolName(), Tier::HOST, "local"), 1);
    const auto& registry = manager->block_tree_cache_->transfer_dispatcher_->taskRegistry();
    EXPECT_EQ(manager->completion_cleanup_->size(), 0u);
    EXPECT_EQ(registry.size(), 0u);
    EXPECT_EQ(registry.queryLocal(std::vector<uint64_t>{trace}).front(), TransferTaskRegistry::State::UNKNOWN);
}

TEST_F(KVCacheManagerTest, FrozenRecoveryStartsOnlyForEnabledAllocatorOwner) {
    const auto cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    for (const int rank : {0, 1}) {
        for (const int interval : {0, 1000}) {
            ParallelismConfig parallel;
            parallel.tp_rank = rank;
            parallel.tp_size = rank == 0 ? 1 : 2;
            KVCacheConfig config;
            config.block_tree_frozen_recovery_interval_ms = interval;
            auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, config, parallel);
            ASSERT_TRUE(manager->init());
            EXPECT_EQ(manager->frozen_task_recovery_ != nullptr, rank == 0 && interval > 0);
            EXPECT_EQ(manager->completion_cleanup_ != nullptr, rank == 0);
            manager->stopFrozenTaskRecovery();
            manager->stopFrozenTaskRecovery();
            EXPECT_EQ(manager->frozen_task_recovery_, nullptr);
        }
    }
}

TEST_F(KVCacheManagerTest, FrozenForceReleaseTimeoutReachesRecoveryWorker) {
    const auto cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    for (const int timeout_ms : {0, 1000, 1200000}) {
        SCOPED_TRACE(timeout_ms);
        KVCacheConfig config;
        config.enable_memory_cache = true;
        config.memory_cache_size_mb = 1;
        config.block_tree_frozen_force_release_timeout_ms = timeout_ms;
        auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, config);
        ASSERT_TRUE(manager->init());
        ASSERT_NE(manager->frozen_task_recovery_, nullptr);
        manager->frozen_task_recovery_->stop();
        const auto& groups = manager->blockTreeCache()->groupSets();
        auto engine = std::make_shared<RecordingBatchTransferEngine>(groups);
        engine->completion_error = ErrorInfo(ErrorCode::TRANSFER_COMPLETION_UNKNOWN, "local I/O outcome unknown");
        manager->block_tree_cache_->transfer_dispatcher_ = std::make_unique<BlockTransferDispatcher>(engine);
        manager->block_tree_cache_->setCompletionCleanup(manager->completion_cleanup_);
        auto pool = groups.front()->hostPool();
        ASSERT_NE(pool, nullptr);
        const auto block = pool->malloc();
        ASSERT_TRUE(block.has_value());
        pool->incTreeRef(*block, BlockTreeRefType::EVICT);
        manager->block_tree_cache_->transfer_dispatcher_->runTransfer(
            TransferTask({TransferDescriptor::deviceToHost(0, {1}, *block)}, std::chrono::seconds(30)),
            [&](TransferResult result) {
                EXPECT_EQ(result.status.code(), ErrorCode::TRANSFER_COMPLETION_UNKNOWN);
                pool->decTreeRef(*block, BlockTreeRefType::EVICT);
            }, "evict");
        const auto records = manager->frozenTasks();
        ASSERT_EQ(records.size(), 1u);
        records.front()->frozen_at_us_ -= std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::minutes(10)).count();
        EXPECT_EQ(manager->frozen_task_recovery_->runOnce(1000).released, timeout_ms == 1000 ? 1u : 0u);
        EXPECT_EQ(pool->isAllocated(*block), timeout_ms != 1000);
        ASSERT_NE(engine->last_proof, nullptr);
        engine->last_proof->report(true);
        EXPECT_EQ(manager->frozen_task_recovery_->runOnce(1000).released, timeout_ms == 1000 ? 0u : 1u);
        EXPECT_FALSE(pool->isAllocated(*block));
    }
}

TEST_F(KVCacheManagerTest, CompletionCleanupHandlesSuccessAndLateSafeFailureAndHonorsPausedPolling) {
    for (const int mode : {0, 1, 2}) {
        SCOPED_TRACE(mode);
        const bool failed = mode == 1;
        const bool paused = mode == 2;
        auto cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
        KVCacheConfig config;
        config.enable_memory_cache = true;
        config.memory_cache_size_mb = 1;
        config.block_tree_frozen_recovery_interval_ms = paused ? 0 : 20;
        auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, config);
        ASSERT_TRUE(manager->init());
        manager->stopFrozenTaskRecovery();
        const auto& groups = manager->blockTreeCache()->groupSets();
        auto engine = std::make_shared<RecordingBatchTransferEngine>(groups);
        engine->buffer_safe = !failed;
        if (failed)
            engine->completion_error = ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "known failure before late safety proof");
        manager->block_tree_cache_->transfer_dispatcher_ = std::make_unique<BlockTransferDispatcher>(engine);
        manager->block_tree_cache_->setCompletionCleanup(manager->completion_cleanup_);
        const auto pool = groups.front()->hostPool();
        const auto block = pool->malloc();
        ASSERT_TRUE(block.has_value());
        pool->incTreeRef(*block, BlockTreeRefType::EVICT);
        size_t settlements = 0;
        manager->block_tree_cache_->transfer_dispatcher_->runTransfer(
            TransferTask({TransferDescriptor::deviceToHost(0, {1}, *block)}, std::chrono::seconds(30)),
            [&](TransferResult result) {
                ++settlements;
                EXPECT_EQ(result.status.ok(), !failed);
                EXPECT_FALSE(pool->isFrozen(*block));
                pool->decTreeRef(*block, BlockTreeRefType::EVICT);
            }, "evict");
        ASSERT_EQ(settlements, 1u);
        EXPECT_TRUE(manager->frozenTasks().empty());
        ASSERT_EQ(manager->completion_cleanup_->size(), 1u);
        const auto& registry = manager->block_tree_cache_->transfer_dispatcher_->taskRegistry();
        EXPECT_EQ(registry.size(), 1u);
        if (failed) {
            EXPECT_EQ(registry.queryLocal(std::vector<uint64_t>{engine->last_trace}).front(),
                      TransferTaskRegistry::State::RUNNING);
            const auto pending = manager->completion_cleanup_->drain(
                [&](const auto& target, const auto& traces, int timeout) {
                    return manager->forgetTransferCompletion(target, traces, timeout);
                }, 1000);
            EXPECT_EQ(pending.forgotten, 0u);
            EXPECT_EQ(pending.pending, 1u);
            ASSERT_NE(engine->last_proof, nullptr);
            engine->last_proof->report(true);
        }
        ASSERT_TRUE(manager->startFrozenTaskRecovery());
        if (paused) {
            EXPECT_EQ(manager->frozen_task_recovery_, nullptr);
            EXPECT_EQ(manager->completion_cleanup_->size(), 1u);
            EXPECT_EQ(registry.size(), 1u);
        } else {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (manager->completion_cleanup_->size() != 0 && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            manager->stopFrozenTaskRecovery();
            EXPECT_EQ(manager->completion_cleanup_->size(), 0u);
            EXPECT_EQ(registry.queryLocal(std::vector<uint64_t>{engine->last_trace}).front(),
                      TransferTaskRegistry::State::UNKNOWN);
            EXPECT_EQ(registry.size(), 0u);
        }
        EXPECT_EQ(settlements, 1u);
        EXPECT_EQ(engine->submitted_batch_count, 1u);
    }
}

TEST_F(KVCacheManagerTest, InvalidFrozenRecoveryConfigurationFailsBeforeAllocatingCache) {
    const auto cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    const int64_t overflow = static_cast<int64_t>(std::numeric_limits<int>::max()) + 1;
    const std::vector<std::pair<int64_t, int64_t>> invalid{
        {-1, 1000}, {overflow, 1000}, {1000, 0}, {1000, -1}, {1000, overflow}, {0, 0}};
    for (const auto& values : invalid) {
        KVCacheConfig config;
        config.block_tree_frozen_recovery_interval_ms = values.first;
        config.block_tree_frozen_recovery_query_timeout_ms = values.second;
        KVCacheManager manager(cache_config, false, nullptr, config);
        EXPECT_FALSE(manager.init());
        EXPECT_FALSE(manager.initialized());
        EXPECT_EQ(manager.blockTreeCache(), nullptr);
        EXPECT_EQ(manager.frozen_task_recovery_, nullptr);
    }
    for (const int64_t timeout_ms : std::vector<int64_t>{-1, overflow}) {
        KVCacheConfig config;
        config.block_tree_frozen_force_release_timeout_ms = timeout_ms;
        KVCacheManager manager(cache_config, false, nullptr, config);
        EXPECT_FALSE(manager.init());
        EXPECT_FALSE(manager.initialized());
        EXPECT_EQ(manager.blockTreeCache(), nullptr);
        EXPECT_EQ(manager.frozen_task_recovery_, nullptr);
    }
}

TEST_F(KVCacheManagerTest, CompletionQueryWithoutInitializedBackendsReturnsUnknownAndActualRank) {
    auto cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    ParallelismConfig parallelism;
    parallelism.tp_size = 2;
    parallelism.tp_rank = 1;
    KVCacheManager manager(cache_config, false, nullptr, KVCacheConfig{}, parallelism);
    ASSERT_EQ(manager.blockTreeCache(), nullptr);
    FunctionRequestPB request;
    auto* query = request.mutable_completion_query();
    query->add_keys()->set_transfer_trace_id(42);
    query->add_keys()->set_kvcm_trace_id("42");
    query->add_keys()->set_transfer_trace_id(42);
    query->add_keys()->set_transfer_trace_id(0);
    query->add_keys()->set_kvcm_trace_id("");
    query->add_keys();
    FunctionResponsePB response;
    ASSERT_TRUE(manager.executeFunction(request, response));
    ASSERT_TRUE(response.has_completion_query());
    const auto& result = response.completion_query();
    EXPECT_EQ(result.worker_case(), TransferCompletionQueryResponsePB::kRank);
    EXPECT_EQ(result.rank(), 1u);
    ASSERT_EQ(result.entries_size(), query->keys_size());
    for (int index = 0; index < query->keys_size(); ++index) {
        EXPECT_EQ(result.entries(index).key().SerializeAsString(), query->keys(index).SerializeAsString());
        EXPECT_EQ(result.entries(index).state(), TRANSFER_COMPLETION_UNKNOWN);
        EXPECT_FALSE(result.entries(index).admission_closed());
    }
    EXPECT_EQ(manager.blockTreeCache(), nullptr);
    EXPECT_FALSE(manager.initialized());
}

TEST_F(KVCacheManagerTest, CompletionQueryPreservesEvidenceNamespacesAndNeverSubmitsTransfer) {
    auto cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    ASSERT_TRUE(manager->init());
    auto engine = std::make_shared<RecordingBatchTransferEngine>();
    manager->stopFrozenTaskRecovery();  // Quiesce readers before replacing test-only execution state.
    manager->block_tree_cache_->transfer_dispatcher_ = std::make_unique<BlockTransferDispatcher>(engine);
    constexpr uint64_t running_trace = 4201;
    constexpr uint64_t safe_trace = 4202;
    constexpr uint64_t missing_trace = 4203;
    for (const uint64_t trace : {running_trace, safe_trace}) {
        engine->buffer_safe = trace == safe_trace;
        FunctionRequestPB transfer;
        appendValidGroupedTransfer(manager, transfer);
        transfer.mutable_mem_request()->set_transfer_trace_id(trace);
        FunctionResponsePB result;
        ASSERT_TRUE(manager->executeFunction(transfer, result));
        ASSERT_EQ(result.mem_response().code(), MemoryOperationResponsePB::OK);
    }
    const auto& registry = manager->block_tree_cache_->transfer_dispatcher_->taskRegistry();
    ASSERT_EQ(registry.size(), 2u);
    ASSERT_EQ(engine->submitted_batch_count, 2u);
    ASSERT_EQ(manager->blockTreeCache()->storageBackend(), nullptr);

    FunctionRequestPB request;
    auto* query = request.mutable_completion_query();
    query->add_keys()->set_transfer_trace_id(running_trace);
    query->add_keys()->set_transfer_trace_id(safe_trace);
    query->add_keys()->set_kvcm_trace_id(std::to_string(safe_trace));
    query->add_keys()->set_transfer_trace_id(missing_trace);
    query->add_keys()->set_transfer_trace_id(safe_trace);
    query->add_keys()->set_transfer_trace_id(0);
    query->add_keys()->set_kvcm_trace_id("");
    query->add_keys();
    const std::vector<TransferCompletionStatePB> expected{
        TRANSFER_COMPLETION_RUNNING,
        TRANSFER_COMPLETION_BUFFER_SAFE,
        TRANSFER_COMPLETION_UNKNOWN,
        TRANSFER_COMPLETION_UNKNOWN,
        TRANSFER_COMPLETION_BUFFER_SAFE,
        TRANSFER_COMPLETION_UNKNOWN,
        TRANSFER_COMPLETION_UNKNOWN,
        TRANSFER_COMPLETION_UNKNOWN};
    FunctionResponsePB response;
    for (int repeat = 0; repeat < 2; ++repeat) {
        ASSERT_TRUE(manager->executeFunction(request, response));
        ASSERT_TRUE(response.has_completion_query());
        const auto& result = response.completion_query();
        EXPECT_EQ(result.worker_case(), TransferCompletionQueryResponsePB::kRank);
        EXPECT_EQ(result.rank(), 0u);
        ASSERT_EQ(result.entries_size(), query->keys_size());
        for (int index = 0; index < query->keys_size(); ++index) {
            EXPECT_EQ(result.entries(index).key().SerializeAsString(), query->keys(index).SerializeAsString());
            EXPECT_EQ(result.entries(index).state(), expected[index]);
            EXPECT_EQ(result.entries(index).admission_closed(), index == 3);
        }
        EXPECT_EQ(engine->submitted_batch_count, 2u);
        EXPECT_EQ(registry.size(), 3u);
    }

    FrozenTask::ExecutionInfo execution;
    execution.remote = false;
    execution.expected_rank_count = 1;
    execution.expected_peers = {{0, "local"}};
    for (const uint64_t trace : {running_trace, safe_trace}) {
        execution.trace_id = trace;
        const auto result = manager->queryTransferCompletion(execution, 1000);
        ASSERT_EQ(result.ranks.size(), 1u);
        EXPECT_EQ(result.trace_id, execution.trace_id);
        EXPECT_EQ(result.ranks.front().rank, 0u);
        const auto expected_state = trace == safe_trace ? TransferTaskRegistry::State::BUFFER_SAFE :
                                                         TransferTaskRegistry::State::RUNNING;
        EXPECT_EQ(result.ranks.front().state, expected_state);
        EXPECT_EQ(result.all_safe, trace == safe_trace);
        EXPECT_FALSE(result.ranks.front().cq_received);
        EXPECT_FALSE(result.ranks.front().grpc_code.has_value());
    }
    execution.trace_id = std::to_string(safe_trace);
    const auto missing_backend = manager->queryTransferCompletion(execution, 1000);
    ASSERT_EQ(missing_backend.ranks.size(), 1u);
    EXPECT_EQ(missing_backend.ranks.front().state, TransferTaskRegistry::State::UNKNOWN);
    EXPECT_FALSE(missing_backend.all_safe);
    EXPECT_EQ(engine->submitted_batch_count, 2u);
    EXPECT_EQ(registry.size(), 3u);

    // Recovery querying an absent execution rejects and consumes its sole late arrival.
    FunctionRequestPB transfer;
    appendValidGroupedTransfer(manager, transfer);
    transfer.mutable_mem_request()->set_transfer_trace_id(missing_trace);
    ASSERT_TRUE(manager->executeFunction(transfer, response));
    EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::NOT_EXECUTED);
    EXPECT_TRUE(response.mem_response().buffer_safe());
    EXPECT_EQ(engine->submitted_batch_count, 2u);
    EXPECT_EQ(registry.size(), 2u);
}

TEST_F(KVCacheManagerTest, CompletionQueryClearsReusedResponseAndAcceptsEmptyKeys) {
    auto cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    auto manager = std::make_shared<KVCacheManager>(cache_config);
    ASSERT_TRUE(manager->init());
    const auto& registry = manager->block_tree_cache_->transfer_dispatcher_->taskRegistry();
    ASSERT_EQ(registry.size(), 0u);
    FunctionRequestPB request;
    auto* query = request.mutable_completion_query();
    query->add_keys()->set_transfer_trace_id(71);
    query->add_keys()->set_kvcm_trace_id("absent-read");
    FunctionResponsePB response;
    response.mutable_mem_response()->set_buffer_safe(true);
    ASSERT_TRUE(manager->executeFunction(request, response));
    ASSERT_TRUE(response.has_completion_query());
    EXPECT_FALSE(response.has_mem_response());
    ASSERT_EQ(response.completion_query().entries_size(), 2);

    query->clear_keys();
    query->add_keys()->set_transfer_trace_id(72);
    ASSERT_TRUE(manager->executeFunction(request, response));
    ASSERT_EQ(response.completion_query().entries_size(), 1);
    EXPECT_EQ(response.completion_query().entries(0).key().trace_case(),
              TransferCompletionKeyPB::kTransferTraceId);
    EXPECT_EQ(response.completion_query().entries(0).key().transfer_trace_id(), 72u);
    EXPECT_EQ(response.completion_query().entries(0).state(), TRANSFER_COMPLETION_UNKNOWN);
    EXPECT_TRUE(response.completion_query().entries(0).admission_closed());

    query->clear_keys();
    ASSERT_TRUE(manager->executeFunction(request, response));
    EXPECT_EQ(response.completion_query().entries_size(), 0);
    response.mutable_remote_response()->set_payload_buffer_safe(true);
    ASSERT_TRUE(manager->executeFunction(request, response));
    ASSERT_TRUE(response.has_completion_query());
    EXPECT_FALSE(response.has_remote_response());
    EXPECT_EQ(response.completion_query().worker_case(), TransferCompletionQueryResponsePB::kRank);
    EXPECT_EQ(response.completion_query().rank(), 0u);
    EXPECT_EQ(response.completion_query().entries_size(), 0);
    EXPECT_EQ(registry.size(), 2u);
}

TEST_F(KVCacheManagerTest, CompletionForgetDeletesOnlySafeLocalEvidenceAndPreservesNamespaces) {
    const auto config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    auto manager = std::make_shared<KVCacheManager>(config);
    ASSERT_TRUE(manager->init());
    auto& registry = *manager->block_tree_cache_->transfer_dispatcher_->task_registry_;
    ASSERT_TRUE(registry.begin(uint64_t{41}));
    ASSERT_TRUE(registry.finish(uint64_t{41}, true));
    ASSERT_TRUE(registry.begin(uint64_t{42}));
    FunctionRequestPB request;
    auto* forget = request.mutable_completion_forget();
    forget->add_keys()->set_transfer_trace_id(41);
    forget->add_keys()->set_transfer_trace_id(42);
    forget->add_keys()->set_transfer_trace_id(43);
    forget->add_keys()->set_kvcm_trace_id("41");
    forget->add_keys()->set_transfer_trace_id(0);
    forget->add_keys();
    FunctionResponsePB response;
    response.mutable_mem_response()->set_buffer_safe(true);
    ASSERT_TRUE(manager->executeFunction(request, response));
    EXPECT_FALSE(response.has_mem_response());
    ASSERT_TRUE(response.has_completion_forget());
    const auto& result = response.completion_forget();
    EXPECT_EQ(result.worker_case(), TransferCompletionForgetResponsePB::kRank);
    EXPECT_EQ(result.rank(), 0u);
    ASSERT_EQ(result.entries_size(), 6);
    const std::vector<TransferCompletionForgetStatusPB> expected{
        TRANSFER_FORGET_DONE, TRANSFER_FORGET_RUNNING, TRANSFER_FORGET_DONE,
        TRANSFER_FORGET_FAILED, TRANSFER_FORGET_INVALID, TRANSFER_FORGET_INVALID};
    for (int i = 0; i < result.entries_size(); ++i) {
        EXPECT_EQ(result.entries(i).key().SerializeAsString(), forget->keys(i).SerializeAsString());
        EXPECT_EQ(result.entries(i).status(), expected[i]);
    }
    EXPECT_EQ(registry.queryLocal(std::vector<uint64_t>{41, 42}),
              (std::vector<TransferTaskRegistry::State>{TransferTaskRegistry::State::UNKNOWN,
                                                      TransferTaskRegistry::State::RUNNING}));
    ASSERT_TRUE(registry.finish(uint64_t{42}, true));
    const TransferCompletionTarget target{false, {{0, "local"}}};
    const auto retry = manager->forgetTransferCompletion(target, {uint64_t{41}, uint64_t{42}}, 1000);
    ASSERT_EQ(retry.entries.size(), 2u);
    EXPECT_TRUE(retry.entries[0].all_done);
    EXPECT_TRUE(retry.entries[1].all_done);
    EXPECT_EQ(registry.size(), 2u);
    EXPECT_EQ(registry.queryLocal(std::vector<uint64_t>{41, 42, 43}),
              (std::vector<TransferTaskRegistry::State>{TransferTaskRegistry::State::REJECTED,
                                                      TransferTaskRegistry::State::UNKNOWN,
                                                      TransferTaskRegistry::State::REJECTED}));
    EXPECT_FALSE(registry.finish(uint64_t{42}, true));
    EXPECT_TRUE(registry.finish(uint64_t{41}, true));
    EXPECT_EQ(registry.queryLocal(std::vector<uint64_t>{41}).front(), TransferTaskRegistry::State::REJECTED);
}

TEST_F(KVCacheManagerTest, CompletionForgetRejectsOversizedBatchBeforeDeletingAnyRecord) {
    const auto config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    auto manager = std::make_shared<KVCacheManager>(config);
    ASSERT_TRUE(manager->init());
    auto& registry = *manager->block_tree_cache_->transfer_dispatcher_->task_registry_;
    ASSERT_TRUE(registry.begin(uint64_t{51}));
    ASSERT_TRUE(registry.finish(uint64_t{51}, true));
    FunctionRequestPB request;
    auto* forget = request.mutable_completion_forget();
    for (size_t i = 0; i <= kTransferCompletionForgetBatchSize; ++i)
        forget->add_keys()->set_transfer_trace_id(51);
    FunctionResponsePB response;
    ASSERT_FALSE(manager->executeFunction(request, response));
    EXPECT_EQ(registry.size(), 1u);
    EXPECT_EQ(response.completion_forget().entries_size(), 0);
    forget->clear_keys();
    ASSERT_TRUE(manager->executeFunction(request, response));
    EXPECT_EQ(response.completion_forget().entries_size(), 0);
    EXPECT_EQ(registry.size(), 1u);
}

TEST_F(KVCacheManagerTest, ExecuteFunctionReportsMissingExecutionIdentityBeforeBufferAccess) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    ASSERT_TRUE(manager->init());
    auto engine = std::make_shared<RecordingBatchTransferEngine>();
    manager->stopFrozenTaskRecovery();  // Quiesce readers before replacing test-only execution state.
    manager->block_tree_cache_->transfer_dispatcher_ = std::make_unique<BlockTransferDispatcher>(engine);
    FunctionRequestPB request;
    appendValidGroupedTransfer(manager, request);
    request.mutable_mem_request()->clear_transfer_trace_id();
    FunctionResponsePB response;
    response.mutable_mem_response()->set_buffer_safe(true);

    ASSERT_TRUE(manager->executeFunction(request, response));
    EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::INVALID_REQUEST);
    EXPECT_EQ(response.mem_response().error_info().error_code(), static_cast<int64_t>(ErrorCode::INVALID_PARAMS));
    EXPECT_TRUE(response.mem_response().buffer_safe());
    EXPECT_EQ(engine->submitted_batch_count, 0u);
    EXPECT_EQ(manager->block_tree_cache_->transfer_dispatcher_->taskRegistry().size(), 0u);
}

TEST_F(KVCacheManagerTest, ExecuteFunctionReportsDuplicateTraceWithoutChangingOriginalProof) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    ASSERT_TRUE(manager->init());
    auto engine = std::make_shared<RecordingBatchTransferEngine>();
    manager->stopFrozenTaskRecovery();  // Quiesce readers before replacing test-only execution state.
    manager->block_tree_cache_->transfer_dispatcher_ = std::make_unique<BlockTransferDispatcher>(engine);
    size_t submitted = 0;
    for (const bool buffer_safe : {false, true}) {
        engine->buffer_safe = buffer_safe;
        FunctionRequestPB request;
        appendValidGroupedTransfer(manager, request);
        FunctionResponsePB response;
        ASSERT_TRUE(manager->executeFunction(request, response));
        EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::OK);
        EXPECT_EQ(response.mem_response().buffer_safe(), buffer_safe);
        EXPECT_EQ(engine->submitted_batch_count, ++submitted);

        ASSERT_TRUE(manager->executeFunction(request, response));
        EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::NOT_EXECUTED);
        EXPECT_EQ(response.mem_response().error_info().error_code(), static_cast<int64_t>(ErrorCode::INVALID_PARAMS));
        EXPECT_TRUE(response.mem_response().buffer_safe());
        EXPECT_EQ(engine->submitted_batch_count, submitted);
        const auto& registry = manager->block_tree_cache_->transfer_dispatcher_->taskRegistry();
        EXPECT_EQ(registry.queryLocal(std::vector<uint64_t>{request.mem_request().transfer_trace_id()}).front(),
                  buffer_safe ? TransferTaskRegistry::State::BUFFER_SAFE : TransferTaskRegistry::State::RUNNING);
    }
}

TEST_F(KVCacheManagerTest, ExecuteFunctionValidatesTimeoutBeforeSubmittingTransfer) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    ASSERT_TRUE(manager->init());
    auto engine                                      = std::make_shared<RecordingBatchTransferEngine>();
    manager->stopFrozenTaskRecovery();  // Quiesce readers before replacing test-only execution state.
    manager->block_tree_cache_->transfer_dispatcher_ = std::make_unique<BlockTransferDispatcher>(engine);
    FunctionRequestPB request;
    appendValidGroupedTransfer(manager, request);
    ASSERT_EQ(request.mem_request().copy_items_size(), 1);
    for (const int64_t timeout :
         {static_cast<int64_t>(std::numeric_limits<int>::max()) + 1, std::numeric_limits<int64_t>::max()}) {
        request.mutable_mem_request()->set_timeout_ms(timeout);
        FunctionResponsePB response;
        EXPECT_TRUE(manager->executeFunction(request, response));
        EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::INVALID_REQUEST);
        EXPECT_EQ(engine->submitted_batch_count, 0u);
    }
    size_t submitted = 0;
    for (const int64_t timeout : {int64_t{0}, int64_t{-1}, static_cast<int64_t>(std::numeric_limits<int>::max())}) {
        request.clear_mem_request();
        appendValidGroupedTransfer(manager, request);
        request.mutable_mem_request()->set_timeout_ms(timeout);
        FunctionResponsePB response;
        EXPECT_TRUE(manager->executeFunction(request, response));
        EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::OK);
        EXPECT_EQ(engine->submitted_batch_count, ++submitted);
    }
}

TEST_F(KVCacheManagerTest, ExecuteFunctionRoutesAllGroupedMemoryItemsOnlyToTieredBlockTree) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    ASSERT_TRUE(manager->init());

    FunctionRequestPB request;
    appendValidGroupedTransfer(manager, request);
    FunctionResponsePB response;
    EXPECT_TRUE(manager->executeFunction(request, response));
    ASSERT_TRUE(response.has_mem_response());
    EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::OK);
}

TEST_F(KVCacheManagerTest, ExecuteFunctionSubmitsAllMemoryItemsAsOneBatch) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    ASSERT_TRUE(manager->init());
    auto engine                                      = std::make_shared<RecordingBatchTransferEngine>();
    manager->stopFrozenTaskRecovery();  // Quiesce readers before replacing test-only execution state.
    manager->block_tree_cache_->transfer_dispatcher_ = std::make_unique<BlockTransferDispatcher>(engine);
    FunctionRequestPB                     request;
    const std::vector<TransferDescriptor> descriptors = {
        TransferDescriptor::deviceToHost(0, {1}, 1),
        TransferDescriptor::deviceToHost(0, {2}, 2),
    };
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(*request.mutable_mem_request(),
                                                              TransferTask(descriptors, std::chrono::seconds(30)),
                                                              manager->blockTreeCache()->groupSets()));
    FunctionResponsePB response;

    EXPECT_TRUE(manager->executeFunction(request, response));
    EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::OK);
    EXPECT_EQ(engine->submitted_batch_count, 1u);
    EXPECT_EQ(engine->submitted_descriptor_count, 2u);
}

TEST_F(KVCacheManagerTest, ExecuteFunctionReportsHighestRankErrorWithoutRecordIndices) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    ASSERT_TRUE(manager->init());
    auto engine              = std::make_shared<RecordingBatchTransferEngine>();
    engine->completion_error = ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "injected batch failure");
    manager->stopFrozenTaskRecovery();  // Quiesce readers before replacing test-only execution state.
    manager->block_tree_cache_->transfer_dispatcher_ = std::make_unique<BlockTransferDispatcher>(engine);
    FunctionRequestPB request;
    const auto prepare_request = [&] {
        request.clear_mem_request();
        return BlockTransferRequestConverter::encodeTransfer(
            *request.mutable_mem_request(),
            TransferTask({TransferDescriptor::deviceToHost(0, {1}, 1), TransferDescriptor::deviceToHost(0, {2}, 2)},
                         std::chrono::seconds(30)),
            manager->blockTreeCache()->groupSets());
    };
    ASSERT_TRUE(prepare_request());

    engine->copy_errors = {CacheCopyError::IO_FAILED, CacheCopyError::COPY_FAILED};
    FunctionResponsePB response;
    ASSERT_TRUE(manager->executeFunction(request, response));
    EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::IO_FAILED);
    ASSERT_EQ(response.mem_response().block_errors_size(), 2);
    EXPECT_EQ(response.mem_response().block_errors(0), MemoryOperationResponsePB::IO_FAILED);
    EXPECT_EQ(response.mem_response().block_errors(1), MemoryOperationResponsePB::COPY_FAILED);

    engine->copy_errors = {CacheCopyError::CRC_MISMATCH, CacheCopyError::IO_FAILED};
    ASSERT_TRUE(prepare_request());
    ASSERT_TRUE(manager->executeFunction(request, response));
    EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::CRC_MISMATCH);

    engine->copy_errors.clear();
    ASSERT_TRUE(prepare_request());
    ASSERT_TRUE(manager->executeFunction(request, response));
    EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::COPY_FAILED);
    EXPECT_EQ(engine->submitted_batch_count, 3u);
}

TEST_F(KVCacheManagerTest, ExecuteFunctionReportsInvalidRequestForMixedPartialAndOutOfRangeGroupedItems) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig tiered_config;
    tiered_config.enable_memory_cache  = true;
    tiered_config.memory_cache_size_mb = 1;
    auto tiered_manager                = std::make_shared<KVCacheManager>(cache_config, false, nullptr, tiered_config);
    ASSERT_TRUE(tiered_manager->init());

    {
        FunctionRequestPB request;
        appendValidGroupedTransfer(tiered_manager, request);
        auto* mixed = request.mutable_mem_request()->add_copy_items();
        mixed->CopyFrom(request.mem_request().copy_items(0));
        mixed->set_group_tags(0, "missing");
        FunctionResponsePB response;
        EXPECT_TRUE(tiered_manager->executeFunction(request, response));
        EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::INVALID_REQUEST);
    }
    {
        FunctionRequestPB request;
        appendValidGroupedTransfer(tiered_manager, request);
        request.mutable_mem_request()->mutable_copy_items(0)->clear_group_blocks();
        FunctionResponsePB response;
        EXPECT_TRUE(tiered_manager->executeFunction(request, response));
        EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::INVALID_REQUEST);
    }
    {
        FunctionRequestPB request;
        appendValidGroupedTransfer(tiered_manager, request);
        auto*              item   = request.mutable_mem_request()->mutable_copy_items(0);
        const BlockIdxType usable = static_cast<BlockIdxType>(
            tiered_manager->blockTreeCache()->groupSets().front()->devicePools().front()->totalBlocksNum());
        ASSERT_EQ(item->group_blocks_size(), 1);
        const std::string tag = item->group_blocks(0).tag();
        item->mutable_group_blocks(0)->set_block_id(usable + 1);
        EXPECT_EQ(item->group_blocks(0).tag(), tag);
        const auto         backing     = tiered_manager->coordinator_manager_->cacheGroups().front()->blockPool();
        const size_t       free_before = backing->freeBlocksNum();
        const size_t       used_before = backing->usedBlocksNum();
        const size_t       unreferenced_before = block_tree_cache_test::unreferencedBlocksNum(*backing);
        const size_t       available_before    = backing->availableBlocksNum();
        FunctionResponsePB response;
        EXPECT_TRUE(tiered_manager->executeFunction(request, response));
        EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::INVALID_REQUEST);
        EXPECT_EQ(backing->freeBlocksNum(), free_before);
        EXPECT_EQ(backing->usedBlocksNum(), used_before);
        EXPECT_EQ(block_tree_cache_test::unreferencedBlocksNum(*backing), unreferenced_before);
        EXPECT_EQ(backing->availableBlocksNum(), available_before);
    }
}

TEST_F(KVCacheManagerTest, MultiRankZeroUsesDedicatedBroadcastManager) {
    auto              cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig     kv_cache_config;
    ParallelismConfig parallelism_config;
    RuntimeConfig     runtime_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    parallelism_config.tp_size           = 2;
    parallelism_config.tp_rank           = 0;
    parallelism_config.world_size        = 2;
    runtime_config.worker_grpc_addrs     = {"127.0.0.1:12345", "127.0.0.1:12346"};

    auto manager = std::make_shared<KVCacheManager>(
        cache_config, /*warmup=*/true, nullptr, kv_cache_config, parallelism_config, runtime_config);
    ASSERT_TRUE(manager->init());
    ASSERT_NE(manager->blockTreeCache(), nullptr);
    ASSERT_NE(manager->blockTreeCache()->transfer_dispatcher_->multi_rank_engine_->broadcast_manager_, nullptr);
    EXPECT_EQ(manager->blockTreeCache()->transfer_dispatcher_->multi_rank_engine_->broadcast_manager_->workerNum(), 2u);

    FunctionRequestPB request;
    appendValidGroupedTransfer(manager, request);
    FunctionResponsePB response;
    EXPECT_TRUE(manager->executeFunction(request, response));
    ASSERT_TRUE(response.has_mem_response());
    EXPECT_EQ(response.mem_response().code(), MemoryOperationResponsePB::OK);
}

TEST_F(KVCacheManagerTest, NonZeroMultiRankHasNoLocalBroadcastManager) {
    auto              cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig     kv_cache_config;
    ParallelismConfig parallelism_config;
    RuntimeConfig     runtime_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    parallelism_config.tp_size           = 2;
    parallelism_config.tp_rank           = 1;
    parallelism_config.world_size        = 2;
    parallelism_config.world_rank        = 1;
    runtime_config.worker_grpc_addrs     = {"127.0.0.1:12345", "127.0.0.1:12346"};

    auto manager = std::make_shared<KVCacheManager>(
        cache_config, /*warmup=*/true, nullptr, kv_cache_config, parallelism_config, runtime_config);
    ASSERT_TRUE(manager->init());
    ASSERT_NE(manager->blockTreeCache(), nullptr);
    EXPECT_EQ(manager->blockTreeCache()->transfer_dispatcher_->multi_rank_engine_, nullptr);
}

TEST_F(KVCacheManagerTest, MultiRankZeroRejectsMismatchedBroadcastAddressCount) {
    auto              cache_config = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig     kv_cache_config;
    ParallelismConfig parallelism_config;
    RuntimeConfig     runtime_config;
    parallelism_config.tp_size       = 2;
    parallelism_config.tp_rank       = 0;
    parallelism_config.world_size    = 2;
    runtime_config.worker_grpc_addrs = {"127.0.0.1:12345"};

    auto manager = std::make_shared<KVCacheManager>(
        cache_config, /*warmup=*/true, nullptr, kv_cache_config, parallelism_config, runtime_config);
    EXPECT_FALSE(manager->init());
}

TEST_F(KVCacheManagerTest, GetKVCacheInfoReturnsAllKeysBeyondTenThousand) {
    constexpr int kKeyCount    = 10001;
    constexpr int kSeqLen      = kKeyCount * 2;
    CacheConfig   cache_config = makeSimpleMhaCacheConfig(1, kKeyCount + 4, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.reuse_cache         = true;
    kv_cache_config.reserve_block_ratio = 0;
    // Keep every inserted key available throughout the snapshot assertions.
    kv_cache_config.block_tree_device_evict_low_watermark_ratio  = 0.99;
    kv_cache_config.block_tree_device_evict_high_watermark_ratio = 1.0;

    auto kv_cache_manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    ASSERT_TRUE(kv_cache_manager->init());
    ASSERT_NE(kv_cache_manager->coordinator_manager_, nullptr);
    ASSERT_NE(kv_cache_manager->blockTreeCache(), nullptr);

    const KVCacheInfo empty = kv_cache_manager->getKVCacheInfo(/*latest_version=*/-1, /*need_cache_keys=*/true);
    EXPECT_TRUE(empty.cached_keys.empty());

    BatchKVCacheResourcePtr resource = makeDSV4BatchResource(cache_config);
    CompleteTokenIdsPtr     tokens   = makeDSV4CompleteTokenIds(kSeqLen, kSeqLen, /*seq_size_per_block=*/2);
    MallocInfo              malloc_info{resource, tokens};
    malloc_info.reuse_cache         = true;
    malloc_info.enable_cache_lookup = false;
    ASSERT_TRUE(kv_cache_manager->malloc(malloc_info).success);
    {
        size_t resident_prefix_length = 0;
        kv_cache_manager->insertIntoCache(InsertInfo{resource, tokens, /*is_resident=*/false}, resident_prefix_length);
    }

    const BlockTreeKeySnapshot tree_snapshot = kv_cache_manager->blockTreeCache()->getKeySnapshot();
    ASSERT_GT(tree_snapshot.version, empty.version);
    ASSERT_EQ(tree_snapshot.keys.size(), static_cast<size_t>(kKeyCount));
    EXPECT_EQ(tree_snapshot.keys, resource->cacheKeys(0));

    const KVCacheInfo changed =
        kv_cache_manager->getKVCacheInfo(/*latest_version=*/empty.version, /*need_cache_keys=*/true);
    EXPECT_EQ(changed.version, tree_snapshot.version);
    EXPECT_EQ(changed.cached_keys, tree_snapshot.keys);
    const KVCacheInfo same =
        kv_cache_manager->getKVCacheInfo(/*latest_version=*/tree_snapshot.version, /*need_cache_keys=*/true);
    EXPECT_EQ(same.version, tree_snapshot.version);
    EXPECT_TRUE(same.cached_keys.empty());
    EXPECT_EQ(same.total_kv_cache, changed.total_kv_cache);
    EXPECT_EQ(same.available_kv_cache, changed.available_kv_cache);
    EXPECT_EQ(same.block_size, changed.block_size);
    EXPECT_EQ(kv_cache_manager->getKVCacheInfo(-1, true).cached_keys, tree_snapshot.keys);
    EXPECT_EQ(kv_cache_manager->getKVCacheInfo(tree_snapshot.version + 1, true).cached_keys, tree_snapshot.keys);

    const KVCacheInfo version_only =
        kv_cache_manager->getKVCacheInfo(/*latest_version=*/empty.version, /*need_cache_keys=*/false);
    EXPECT_EQ(version_only.version, empty.version);
    EXPECT_TRUE(version_only.cached_keys.empty());

    const BlockTreeKeySnapshot before_duplicate = kv_cache_manager->blockTreeCache()->getKeySnapshot();
    {
        size_t resident_prefix_length = 0;
        kv_cache_manager->insertIntoCache(InsertInfo{resource, tokens, /*is_resident=*/false}, resident_prefix_length);
    }
    const BlockTreeKeySnapshot after_duplicate = kv_cache_manager->blockTreeCache()->getKeySnapshot();
    EXPECT_EQ(after_duplicate.version, before_duplicate.version);
    EXPECT_EQ(after_duplicate.keys, before_duplicate.keys);
    EXPECT_TRUE(kv_cache_manager->getKVCacheInfo(after_duplicate.version, true).cached_keys.empty());
    const KVCacheInfo stale = kv_cache_manager->getKVCacheInfo(empty.version, true);
    EXPECT_EQ(stale.version, after_duplicate.version);
    EXPECT_EQ(stale.cached_keys, after_duplicate.keys);

    kv_cache_manager->free(FreeInfo{resource, tokens});
}

TEST_F(KVCacheManagerTest, StorePublishesFullBlocksOnlyAndLookupLeavesOneToken) {
    auto cache_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/1, /*block_num=*/8, /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.reuse_cache = true;

    auto manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false, nullptr, kv_cache_config);
    ASSERT_TRUE(manager->init());

    auto seed_resource = makeDSV4BatchResource(cache_config);
    auto seed_tokens   = makeDSV4CompleteTokenIds(/*initial_seq_len=*/10, /*max_seq_len=*/10, /*seq_size_per_block=*/4);
    MallocInfo seed_malloc{seed_resource, seed_tokens};
    seed_malloc.reuse_cache         = true;
    seed_malloc.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(seed_malloc).success);
    ASSERT_EQ(seed_resource->blocksNum(0, "default"), 3);

    const CacheKeysType seed_keys = seed_resource->cacheKeys(0);
    ASSERT_EQ(seed_keys.size(), 3u);

    {
        size_t resident_prefix_length = 0;
        manager->insertIntoCache(InsertInfo{seed_resource, seed_tokens, /*is_resident=*/false}, resident_prefix_length);
    }
    manager->free(FreeInfo{seed_resource, seed_tokens});

    EXPECT_EQ(manager->blockTreeCache()->getKeySnapshot().keys, (CacheKeysType{seed_keys[0], seed_keys[1]}));
    auto partial_match = manager->blockTreeCache()->match(seed_keys);
    EXPECT_EQ(partial_match.matched_device_blocks, 2u);
    block_tree_cache_test::releaseRequestRefsForTest(*manager->blockTreeCache(),
                                                     partial_match.matched_device_resources);

    auto       aligned_resource = makeDSV4BatchResource(cache_config);
    auto       aligned_tokens   = makeDSV4CompleteTokenIds(/*initial_seq_len=*/8, /*max_seq_len=*/10, 4);
    MallocInfo aligned_malloc{aligned_resource, aligned_tokens};
    aligned_malloc.reuse_cache         = true;
    aligned_malloc.enable_cache_lookup = true;
    auto aligned_result                = manager->malloc(aligned_malloc);
    ASSERT_TRUE(aligned_result.success);
    EXPECT_EQ(aligned_result.reuse_len, 4);
    manager->free(FreeInfo{aligned_resource, aligned_tokens});

    auto       longer_resource = makeDSV4BatchResource(cache_config);
    auto       longer_tokens   = makeDSV4CompleteTokenIds(/*initial_seq_len=*/9, /*max_seq_len=*/10, 4);
    MallocInfo longer_malloc{longer_resource, longer_tokens};
    longer_malloc.reuse_cache         = true;
    longer_malloc.enable_cache_lookup = true;
    auto longer_result                = manager->malloc(longer_malloc);
    ASSERT_TRUE(longer_result.success);
    EXPECT_EQ(longer_result.reuse_len, 8);
    manager->free(FreeInfo{longer_resource, longer_tokens});

    BlockTreeCacheTestPeer::reclaimBlocksForTest(*manager->blockTreeCache(), /*num_blocks=*/100, Tier::DEVICE);
}

TEST_F(KVCacheManagerTest, GetKVCacheInfoReadsCurrentKeysAndSkipsUnchangedVersion) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 8, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    kv_cache_config.reuse_cache = true;

    auto kv_cache_manager = std::make_shared<KVCacheManager>(cache_config, false, nullptr, kv_cache_config);
    ASSERT_TRUE(kv_cache_manager->init());

    auto       resource = makeDSV4BatchResource(cache_config);
    auto       tokens   = makeDSV4CompleteTokenIds(/*initial_seq_len=*/4, /*max_seq_len=*/6, /*seq_size_per_block=*/2);
    MallocInfo malloc_info{resource, tokens};
    malloc_info.reuse_cache         = false;
    malloc_info.enable_cache_lookup = false;
    ASSERT_TRUE(kv_cache_manager->malloc(malloc_info).success);
    {
        size_t resident_prefix_length = 0;
        kv_cache_manager->insertIntoCache(InsertInfo{resource, tokens, /*is_resident=*/false}, resident_prefix_length);
    }

    const auto initial_tree_snapshot = kv_cache_manager->blockTreeCache()->getKeySnapshot();
    ASSERT_EQ(initial_tree_snapshot.keys.size(), 2u);

    const auto first = kv_cache_manager->getKVCacheInfo(/*latest_version=*/-1, /*need_cache_keys=*/true);
    EXPECT_EQ(first.version, initial_tree_snapshot.version);
    EXPECT_EQ(first.cached_keys, initial_tree_snapshot.keys);

    tokens->setSeqLength(6);
    ASSERT_TRUE(kv_cache_manager->malloc(malloc_info).success);

    const auto unchanged = kv_cache_manager->getKVCacheInfo(first.version, /*need_cache_keys=*/true);
    EXPECT_EQ(unchanged.version, first.version);
    EXPECT_TRUE(unchanged.cached_keys.empty());
    EXPECT_LT(unchanged.available_kv_cache, first.available_kv_cache);
    EXPECT_EQ(unchanged.available_kv_cache, kv_cache_manager->availableTokensNum());
    EXPECT_EQ(unchanged.total_kv_cache, first.total_kv_cache);
    EXPECT_EQ(unchanged.block_size, first.block_size);

    {
        size_t resident_prefix_length = 0;
        kv_cache_manager->insertIntoCache(InsertInfo{resource, tokens, /*is_resident=*/false}, resident_prefix_length);
    }
    const auto updated_tree_snapshot = kv_cache_manager->blockTreeCache()->getKeySnapshot();
    ASSERT_EQ(updated_tree_snapshot.keys.size(), 3u);
    ASSERT_GT(updated_tree_snapshot.version, initial_tree_snapshot.version);

    const auto updated = kv_cache_manager->getKVCacheInfo(first.version, /*need_cache_keys=*/true);
    EXPECT_EQ(updated.version, updated_tree_snapshot.version);
    EXPECT_EQ(updated.cached_keys, updated_tree_snapshot.keys);

    const auto current = kv_cache_manager->getKVCacheInfo(updated.version, /*need_cache_keys=*/true);
    EXPECT_EQ(current.version, updated.version);
    EXPECT_TRUE(current.cached_keys.empty());
    EXPECT_EQ(current.available_kv_cache, updated.available_kv_cache);
    EXPECT_EQ(current.total_kv_cache, updated.total_kv_cache);
    EXPECT_EQ(current.block_size, updated.block_size);

    const auto ahead = kv_cache_manager->getKVCacheInfo(updated.version + 1, /*need_cache_keys=*/true);
    EXPECT_EQ(ahead.version, updated.version);
    EXPECT_EQ(ahead.cached_keys, updated.cached_keys);

    kv_cache_manager->free(FreeInfo{resource, tokens});
    BlockTreeCacheTestPeer::reclaimBlocksForTest(*kv_cache_manager->blockTreeCache(), /*num_blocks=*/100, Tier::DEVICE);
    const auto cleared = kv_cache_manager->getKVCacheInfo(updated.version, /*need_cache_keys=*/true);
    EXPECT_GT(cleared.version, updated.version);
    EXPECT_TRUE(cleared.cached_keys.empty());
}

TEST_F(KVCacheManagerTest, GetKVCacheInfo_UsesSmallestFullGroupTokenCapacity) {
    auto cache_config = makeDSV4ConfigWithConcurrencyPool(/*full_block_num=*/16, /*swa_batch_size=*/3);

    auto kv_cache_manager = std::make_shared<KVCacheManager>(cache_config);
    ASSERT_TRUE(kv_cache_manager->init());

    auto hybrid_allocator = std::dynamic_pointer_cast<CoordinatorCacheManager>(kv_cache_manager->coordinator_manager_);
    ASSERT_NE(hybrid_allocator, nullptr);

    size_t      expected_total_tokens     = std::numeric_limits<size_t>::max();
    size_t      expected_available_tokens = std::numeric_limits<size_t>::max();
    const auto& pools                     = hybrid_allocator->groupBlockPools();
    ASSERT_GT(pools.size(), 1u);

    for (size_t gid = 0; gid < pools.size(); ++gid) {
        ASSERT_NE(pools[gid], nullptr);
        if (cache_config.group(cache_config.groupTags()[gid]).policy.group_type != CacheGroupType::FULL) {
            continue;
        }
        const size_t seq_size     = cache_config.seq_size_per_block;
        expected_total_tokens     = std::min(expected_total_tokens, pools[gid]->totalBlocksNum() * seq_size);
        expected_available_tokens = std::min(expected_available_tokens, pools[gid]->availableBlocksNum() * seq_size);
    }

    auto info = kv_cache_manager->getKVCacheInfo(/*latest_version=*/-1, /*need_cache_keys=*/false);

    EXPECT_EQ(info.total_kv_cache, expected_total_tokens);
    EXPECT_EQ(info.available_kv_cache, expected_available_tokens);
    EXPECT_LT(info.total_kv_cache, kv_cache_manager->totalBlocksNum() * cache_config.seq_size_per_block);
}

TEST_F(KVCacheManagerTest, MaxAvailableTokensNumUsesCPVirtualBlockSizeForHybridPoolFullGroups) {
    auto cache_config = makeDSV4ConfigWithConcurrencyPool(/*full_block_num=*/16, /*swa_batch_size=*/3);

    size_t physical_capacity;
    {
        KVCacheManager physical(cache_config);
        ASSERT_TRUE(physical.init());
        physical_capacity = physical.maxAvailableTokensNum();
    }
    cache_config.local_kv_cache_sharded = true;
    auto kv_cache_manager = std::make_shared<KVCacheManager>(cache_config, std::make_shared<const CpManager>(0, 2));
    ASSERT_TRUE(kv_cache_manager->init());
    const auto& hybrid_allocator = kv_cache_manager->coordinator_manager_;

    size_t      expected_logical_capacity = std::numeric_limits<size_t>::max();
    const auto& pools                     = hybrid_allocator->groupBlockPools();
    for (size_t gid = 0; gid < pools.size(); ++gid) {
        if (gid < static_cast<size_t>(cache_config.groupNums())
            && cache_config.group(cache_config.groupTags()[gid]).policy.group_type != CacheGroupType::FULL) {
            continue;
        }
        expected_logical_capacity =
            std::min(expected_logical_capacity,
                     pools[gid]->totalBlocksNum() * static_cast<size_t>(cache_config.seq_size_per_block * 2));
    }

    EXPECT_EQ(kv_cache_manager->maxAvailableTokensNum(), expected_logical_capacity);
    EXPECT_GT(kv_cache_manager->maxAvailableTokensNum(), physical_capacity);
    const auto info = kv_cache_manager->getKVCacheInfo(/*latest_version=*/-1, /*need_cache_keys=*/false);
    EXPECT_EQ(info.total_kv_cache, expected_logical_capacity);
    EXPECT_EQ(info.available_kv_cache, expected_logical_capacity);
}

TEST_F(KVCacheManagerTest, GetKVCacheInfo_IncludesMemoryBlocksInTotalAndAvailable) {
    auto          cache_config = makeSimpleMhaCacheConfig(1, 8, 2, rtp_llm::DataType::TYPE_INT8);
    KVCacheConfig kv_cache_config;
    RuntimeConfig runtime_config;

    kv_cache_config.enable_memory_cache          = true;
    kv_cache_config.reuse_cache                  = true;
    kv_cache_config.memory_cache_size_mb         = 1;
    kv_cache_config.memory_cache_sync_timeout_ms = 1;
    runtime_config.worker_grpc_addrs             = {"127.0.0.1:12345"};

    auto kv_cache_manager = std::make_shared<KVCacheManager>(
        cache_config, false, nullptr, kv_cache_config, ParallelismConfig{}, runtime_config);
    ASSERT_TRUE(kv_cache_manager->init());

    // With host cache enabled, getKVCacheInfo() should include host block pool stats.
    auto info = kv_cache_manager->getKVCacheInfo(/*latest_version=*/-1, /*need_cache_keys=*/false);

    // The "device-only" kv cache would be totalBlocksNum() * seq_size_per_block.
    // With host cache enabled, total_kv_cache/available_kv_cache should be >= device-only.
    const size_t device_only_total =
        kv_cache_manager->coordinator_manager_->totalBlocksNum() * kv_cache_manager->cacheConfig().seq_size_per_block;
    const size_t device_only_available = kv_cache_manager->coordinator_manager_->availableTokensNum();

    EXPECT_GE(info.total_kv_cache, device_only_total);
    EXPECT_GE(info.available_kv_cache, device_only_available);
}

TEST_F(KVCacheManagerTest, DSV4AllocationPressureEvictsCachedResources) {
    // This test verifies that when block pools are exhausted by cached (but freed) requests,
    // a new allocation correctly triggers eviction through BlockTreeCache.
    //
    // Setup: block_num=8 → 7 usable blocks per group (block 0 reserved).
    // Two disjoint three-block requests are inserted and then release their request
    // references, leaving resources held only by the cache. With the allocator's
    // reserve, at least one group cannot satisfy the third request without reclaiming
    // cached resources first.
    auto manager_config = makeCompactDSV4ManagerConfig(/*block_num=*/8);
    auto manager        = std::make_shared<KVCacheManager>(manager_config, /*warmup=*/false);
    ASSERT_TRUE(manager->init());

    // Keep this test focused on allocation-pressure eviction. Watermark eviction
    // is covered by BlockTreeCache tests and would otherwise prune while A-B are
    // inserted, before the pool-exhaustion path under test is reached.
    BlockTreeCacheTestPeer::setTierWatermarkForTest(*manager->blockTreeCache(), Tier::DEVICE, 0.0);

    const int    spb         = static_cast<int>(manager_config.seq_size_per_block);
    const int    seq_len     = 3 * spb;
    const size_t free_before = manager->freeBlocksNum();
    // 7 groups × 7 usable blocks = 49 total free.
    EXPECT_EQ(free_before, 7u * 7u);

    // Helper: create CompleteTokenIds with a token-value offset so each request gets unique cache keys.
    auto makeTokens = [&](int offset) {
        auto input_ids      = torch::arange(offset, offset + seq_len, torch::kInt32);
        auto gi             = std::make_shared<GenerateInput>();
        gi->input_ids       = input_ids;
        gi->generate_config = std::make_shared<GenerateConfig>();
        auto cti            = std::make_shared<CompleteTokenIds>(1, 1, seq_len + 16, spb);
        cti->init(gi);
        cti->setSeqLength(seq_len);
        return cti;
    };

    // --- Request A: allocate, cache, free request reference ---
    auto       res_a    = makeDSV4BatchResource(manager_config);
    auto       tokens_a = makeTokens(/*offset=*/0);
    MallocInfo malloc_a{res_a, tokens_a};
    malloc_a.reuse_cache         = true;
    malloc_a.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(malloc_a).success);

    InsertInfo insert_a{res_a, tokens_a, /*is_resident=*/false};
    {
        size_t resident_prefix_length = 0;
        manager->insertIntoCache(insert_a, resident_prefix_length);
    }
    FreeInfo free_a{res_a, tokens_a};
    manager->free(free_a);

    const size_t free_after_a  = manager->freeBlocksNum();
    const size_t nodes_after_a = manager->blockTreeCache()->getStats().tree_node_count;
    EXPECT_LT(free_after_a, free_before);
    EXPECT_GT(nodes_after_a, 0u);

    // --- Request B: different tokens → different cache keys ---
    auto       res_b    = makeDSV4BatchResource(manager_config);
    auto       tokens_b = makeTokens(/*offset=*/10000);
    MallocInfo malloc_b{res_b, tokens_b};
    malloc_b.reuse_cache         = true;
    malloc_b.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(malloc_b).success);

    InsertInfo insert_b{res_b, tokens_b, /*is_resident=*/false};
    {
        size_t resident_prefix_length = 0;
        manager->insertIntoCache(insert_b, resident_prefix_length);
    }
    FreeInfo free_b{res_b, tokens_b};
    manager->free(free_b);

    const size_t free_after_b   = manager->freeBlocksNum();
    const size_t nodes_before_c = manager->blockTreeCache()->getStats().tree_node_count;
    EXPECT_LT(free_after_b, free_after_a);
    ASSERT_GT(nodes_before_c, nodes_after_a);

    // --- Request C: allocation pressure triggers cache eviction ---
    auto       res_c    = makeDSV4BatchResource(manager_config);
    auto       tokens_c = makeTokens(/*offset=*/20000);
    MallocInfo malloc_c{res_c, tokens_c};
    malloc_c.reuse_cache         = true;
    malloc_c.enable_cache_lookup = false;

    auto result_c = manager->malloc(malloc_c);
    ASSERT_TRUE(result_c.success) << "Third allocation should succeed via eviction";
    EXPECT_LT(manager->blockTreeCache()->getStats().tree_node_count, nodes_before_c)
        << "Allocation pressure should evict at least one cached tree node";

    // Verify block structure for request C.
    ASSERT_EQ(res_c->groupNums(), kDsv4PoolNum);
    for (const auto& tag : manager_config.groupTags()) {
        ASSERT_EQ(res_c->blocksNum(0, tag), 3) << "group " << tag;
        const auto& blocks = res_c->blocks(0, tag);
        if (isFullGroup(manager_config, tag)) {
            for (int i = 0; i < 3; ++i) {
                EXPECT_FALSE(isNullBlockIdx(blocks[i])) << "FULL group " << tag << " pos " << i;
            }
        } else {
            expectDsv4SwaAllocatedBlocks(manager_config, blocks, tag, "fixed group", /*enable_reuse_cache=*/true);
        }
    }

    // C is not inserted into the cache. Releasing its request references returns
    // those blocks, while resources evicted to make room stay free.
    FreeInfo free_c{res_c, tokens_c};
    manager->free(free_c);
    EXPECT_GE(manager->freeBlocksNum(), free_after_b);

    // --- Reclaim all remaining BlockTreeCache holders and verify full pool recovery ---
    BlockTreeCacheTestPeer::reclaimBlocksForTest(*manager->blockTreeCache(), /*num_blocks=*/4096);
    EXPECT_EQ(manager->freeBlocksNum(), free_before);
}

TEST_F(KVCacheManagerTest, DSV4MaxConcurrencyOneReuseOneBlockAndAllocTwoTailBlocks) {
    auto manager_config =
        makeProductionDSV4Config(/*full_block_num=*/8, /*max_concurrency=*/1, /*hca_state_pool_blocks=*/12);
    ASSERT_EQ(manager_config.topology().groups().size(), static_cast<size_t>(kDsv4PoolNum));
    for (const auto& tag : dsv4FixedTailGroupTags(manager_config)) {
        const uint32_t expected = isHcaStateGroup(manager_config, tag) ? 12u : 8u;
        ASSERT_EQ(manager_config.group(tag).block_num, expected) << "group " << tag;
    }

    auto manager = std::make_shared<KVCacheManager>(manager_config, /*warmup=*/false);
    ASSERT_TRUE(manager->init());

    const size_t free_before = manager->freeBlocksNum();
    EXPECT_EQ(free_before, 6u * 7u + 11u);
    const int spb = static_cast<int>(manager_config.seq_size_per_block);

    auto makeTokens = [&](int seq_len) {
        auto input_ids      = torch::arange(0, seq_len, torch::kInt32);
        auto gi             = std::make_shared<GenerateInput>();
        gi->input_ids       = input_ids;
        gi->generate_config = std::make_shared<GenerateConfig>();
        auto cti            = std::make_shared<CompleteTokenIds>(1, 1, /*max_seq_len=*/4 * spb, spb);
        cti->init(gi);
        cti->setSeqLength(seq_len);
        return cti;
    };

    // Seed one reusable SWA/state block per independent pool. For a 2-block request,
    // insertIntoCache keeps only the first full block; the active tail is not cached.
    auto       seed_res    = makeDSV4BatchResource(manager_config);
    auto       seed_tokens = makeTokens(2 * spb);
    MallocInfo seed_malloc{seed_res, seed_tokens};
    seed_malloc.reuse_cache         = false;
    seed_malloc.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(seed_malloc).success);

    for (const auto& tag : dsv4FixedTailGroupTags(manager_config)) {
        ASSERT_EQ(seed_res->blocksNum(0, tag), 2) << "seed group " << tag;
        expectDsv4SwaAllocatedBlocks(manager_config, seed_res->blocks(0, tag), tag, "seed group");
    }

    {
        size_t resident_prefix_length = 0;
        manager->insertIntoCache(InsertInfo{seed_res, seed_tokens, /*is_resident=*/false}, resident_prefix_length);
    }
    manager->free(FreeInfo{seed_res, seed_tokens});

    // Same prefix, one more block. This hits one cached independent-pool block and
    // must still have room for the two fresh tail blocks.  The matched block is
    // then skipped out of the active SWA tail by the decode allocation path.
    auto       reuse_res    = makeDSV4BatchResource(manager_config);
    auto       reuse_tokens = makeTokens(3 * spb);
    MallocInfo reuse_malloc{reuse_res, reuse_tokens};
    reuse_malloc.reuse_cache         = true;
    reuse_malloc.enable_cache_lookup = true;
    auto reuse_result                = manager->malloc(reuse_malloc);
    ASSERT_TRUE(reuse_result.success);
    EXPECT_EQ(reuse_result.reuse_len, 2 * spb);

    for (const auto& tag : dsv4FixedTailGroupTags(manager_config)) {
        if (manager_config.group(tag).policy.enable_prefix_reuse == false) {
            continue;
        }
        const auto& blocks = reuse_res->blocks(0, tag);
        ASSERT_EQ(blocks.size(), 3u) << "reuse group " << tag;
        EXPECT_TRUE(isNullBlockIdx(blocks[0])) << "reuse group " << tag << " skipped reused prefix";
        EXPECT_FALSE(isNullBlockIdx(blocks[1])) << "reuse group " << tag << " tail block 1";
        EXPECT_FALSE(isNullBlockIdx(blocks[2])) << "reuse group " << tag << " tail block 2";
    }

    manager->free(FreeInfo{reuse_res, reuse_tokens});
    BlockTreeCacheTestPeer::reclaimBlocksForTest(*manager->blockTreeCache(), /*num_blocks=*/4096);
    EXPECT_EQ(manager->freeBlocksNum(), free_before);
}

TEST_F(KVCacheManagerTest, DSV4EvictionOnSWAGroupsDuringInferenceWithDecodeContinuation) {
    // This test simulates full DSV4 inference including SWA group eviction.
    //
    // Tight stress layout:
    //   FULL groups (0,1,2): large paged pool (block_num=16, 15 usable)
    //   SWA  groups (3,4,5,6): small independent pool (block_num=6, 5 usable)
    //
    // SWA pools are sized by concurrency, NOT by global block_num. This test verifies that
    // eviction is triggered independently on SWA groups when concurrent requests exhaust
    // the independent pool, and that decode-phase removeSkippedBlocks interacts correctly with eviction.
    //
    // Lifecycle:
    //   Phase 1: 2 requests complete and get cached → SWA pools nearly full (2 of 3 cached)
    //   Phase 2: 3rd request triggers eviction on SWA groups
    //   Phase 3: Decode-phase incrKVBlock triggers further FULL/SWA eviction + removeSkippedBlocks
    //   Phase 4: Free and verify pool recovery
    auto manager_config = makeDSV4ConfigWithConcurrencyPool(/*full_block_num=*/16, /*swa_batch_size=*/3);
    auto manager        = std::make_shared<KVCacheManager>(manager_config, /*warmup=*/false);
    ASSERT_TRUE(manager->init());

    const int spb     = static_cast<int>(manager_config.seq_size_per_block);
    const int seq_len = 3 * spb;

    // Verify differentiated pool sizes.
    const size_t free_before = manager->freeBlocksNum();
    EXPECT_EQ(free_before, 3u * 15u + 4u * 5u);

    // Helper: create tokens with unique offset for distinct cache keys.
    auto makeTokens = [&](int offset) {
        auto input_ids      = torch::arange(offset, offset + seq_len, torch::kInt32);
        auto gi             = std::make_shared<GenerateInput>();
        gi->input_ids       = input_ids;
        gi->generate_config = std::make_shared<GenerateConfig>();
        auto cti            = std::make_shared<CompleteTokenIds>(1, 1, /*max_seq_len=*/10 * spb, spb);
        cti->init(gi);
        cti->setSeqLength(seq_len);
        return cti;
    };

    // === Phase 1: Fill caches with 2 completed requests ===
    auto       res_a    = makeDSV4BatchResource(manager_config);
    auto       tokens_a = makeTokens(/*offset=*/0);
    MallocInfo malloc_a{res_a, tokens_a};
    malloc_a.reuse_cache         = true;
    malloc_a.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(malloc_a).success);
    InsertInfo insert_a{res_a, tokens_a, /*is_resident=*/false};
    {
        size_t resident_prefix_length = 0;
        manager->insertIntoCache(insert_a, resident_prefix_length);
    }
    manager->free(FreeInfo{res_a, tokens_a});

    const CacheKeysType keys_a = res_a->cacheKeys(0);
    ASSERT_FALSE(keys_a.empty());

    auto       res_b    = makeDSV4BatchResource(manager_config);
    auto       tokens_b = makeTokens(/*offset=*/10000);
    MallocInfo malloc_b{res_b, tokens_b};
    malloc_b.reuse_cache         = true;
    malloc_b.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(malloc_b).success);
    InsertInfo insert_b{res_b, tokens_b, /*is_resident=*/false};
    {
        size_t resident_prefix_length = 0;
        manager->insertIntoCache(insert_b, resident_prefix_length);
    }
    manager->free(FreeInfo{res_b, tokens_b});

    const size_t free_after_cache = manager->freeBlocksNum();
    EXPECT_LT(free_after_cache, free_before);

    // Pin down the SWA-side pre-pressure state precisely. The aggregate free
    // drop above could come entirely from FULL caching, so verify each
    // independent SWA pool has fewer free blocks than the 2 the next request
    // needs (forcing ensureFreeBlocks to evict) and snapshot every cached SWA
    // slot with its LRU order to prove the eviction directly in Phase 2.
    const CacheKeysType keys_b = res_b->cacheKeys(0);
    ASSERT_FALSE(keys_b.empty());
    struct SwaCachedSlotSnapshot {
        size_t                    group_set_id;
        CacheKeysType             path_keys;
        std::vector<BlockIdxType> device_blocks;
        uint64_t                  last_access_seq;
    };
    std::vector<SwaCachedSlotSnapshot> swa_cached_before;
    std::vector<size_t>                swa_group_set_ids;
    {
        const auto& group_sets = manager->blockTreeCache()->groupSets();
        const auto  find_a     = manager->blockTreeCache()->tree()->findNode(keys_a);
        const auto  find_b     = manager->blockTreeCache()->tree()->findNode(keys_b);
        ASSERT_EQ(find_a.size(), keys_a.size());
        ASSERT_EQ(find_b.size(), keys_b.size());
        for (size_t group_set_id = 0; group_set_id < group_sets.size(); ++group_set_id) {
            const auto& group_set = group_sets[group_set_id];
            if (group_set->groupType() != CacheGroupType::SWA) {
                continue;
            }
            swa_group_set_ids.push_back(group_set_id);
            for (const auto& pool : group_set->devicePools()) {
                ASSERT_LT(pool->freeBlocksNum(), 2u)
                    << "SWA pool must not satisfy the next request without eviction, group_set_id=" << group_set_id;
            }
            auto snapshot_path = [&](const CacheKeysType& keys, const std::vector<TreeNode*>& path) {
                for (size_t path_index = 0; path_index < path.size(); ++path_index) {
                    TreeNode*               node = path[path_index];
                    const GroupSetResource& slot = node->group_set_resources[group_set_id];
                    if (!slot.hasTier(Tier::DEVICE)) {
                        continue;
                    }
                    swa_cached_before.push_back(
                        SwaCachedSlotSnapshot{group_set_id,
                                              CacheKeysType(keys.begin(), keys.begin() + path_index + 1),
                                              slot.device_blocks,
                                              slot.candidate_meta.last_access_seq});
                }
            };
            snapshot_path(keys_a, find_a);
            snapshot_path(keys_b, find_b);
        }
    }
    ASSERT_FALSE(swa_group_set_ids.empty());
    ASSERT_FALSE(swa_cached_before.empty());

    // === Phase 2: 3rd request triggers eviction on SWA groups ===
    auto       res_c    = makeDSV4BatchResource(manager_config);
    auto       tokens_c = makeTokens(/*offset=*/20000);
    MallocInfo malloc_c{res_c, tokens_c};
    malloc_c.reuse_cache         = true;
    malloc_c.enable_cache_lookup = false;

    // FULL needs 3 and still has ample capacity → no FULL eviction.
    // Each reusable SWA pool has fewer than 2 free blocks (see the <2 assertion
    // above), so it cannot satisfy the 2-block request → ensureFreeBlocks must
    // evict from the SWA cache.
    auto result_c = manager->malloc(malloc_c);
    ASSERT_TRUE(result_c.success) << "3rd allocation must succeed via SWA eviction";

    // Older FULL-only ancestors can remain after the SWA tail is evicted.

    // Direct proof of the SWA eviction itself: at least one cached SWA slot was
    // evicted, the evicted set is exactly an LRU-first prefix (every evicted
    // resource is older than every surviving one within its group set), and
    // surviving slots keep their exact device blocks.
    {
        auto current_device_slot = [&](const SwaCachedSlotSnapshot& snapshot) -> const GroupSetResource* {
            const auto path = manager->blockTreeCache()->tree()->findNode(snapshot.path_keys);
            if (path.size() != snapshot.path_keys.size()) {
                return nullptr;
            }
            const GroupSetResource& slot = path.back()->group_set_resources[snapshot.group_set_id];
            return slot.hasTier(Tier::DEVICE) ? &slot : nullptr;
        };

        size_t evicted_count = 0;
        for (const SwaCachedSlotSnapshot& snapshot : swa_cached_before) {
            const GroupSetResource* slot = current_device_slot(snapshot);
            if (slot == nullptr) {
                ++evicted_count;
                continue;
            }
            EXPECT_EQ(slot->device_blocks, snapshot.device_blocks)
                << "surviving SWA slot changed, group_set_id=" << snapshot.group_set_id;
        }
        ASSERT_GT(evicted_count, 0u) << "third allocation must evict from the SWA cache";
        for (const SwaCachedSlotSnapshot& evicted : swa_cached_before) {
            if (current_device_slot(evicted) != nullptr) {
                continue;
            }
            for (const SwaCachedSlotSnapshot& survivor : swa_cached_before) {
                if (survivor.group_set_id != evicted.group_set_id || current_device_slot(survivor) == nullptr) {
                    continue;
                }
                EXPECT_LT(evicted.last_access_seq, survivor.last_access_seq)
                    << "evicted SWA slot must be LRU-older than every survivor, group_set_id=" << evicted.group_set_id;
            }
        }
    }

    // Verify block structure.
    ASSERT_EQ(res_c->groupNums(), kDsv4PoolNum);
    for (const auto& tag : manager_config.groupTags()) {
        ASSERT_EQ(res_c->blocksNum(0, tag), 3) << "group " << tag;
        const auto& blocks = res_c->blocks(0, tag);
        if (isFullGroup(manager_config, tag)) {
            for (int i = 0; i < 3; ++i) {
                EXPECT_FALSE(isNullBlockIdx(blocks[i])) << "FULL group " << tag << " pos " << i;
            }
        } else {
            expectDsv4SwaAllocatedBlocks(manager_config, blocks, tag, "SWA group", /*enable_reuse_cache=*/true);
        }
    }

    // === Phase 3: Decode incrKVBlock → SWA removeSkippedBlocks + further SWA eviction ===

    // --- Incr to 4*spb ---
    // Non-HCA SWA state starts from the reusable linear-step allocation and then keeps the active tail window.
    // HCA_STATE skips reuse and keeps only its active tail block.
    // FULL has enough headroom to grow without conflating this SWA-focused case with FULL eviction.
    tokens_c->setSeqLength(4 * spb);
    MallocInfo incr1{res_c, tokens_c};
    incr1.reuse_cache         = false;
    incr1.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(incr1).success) << "First incr must succeed via eviction";

    for (const auto& tag : manager_config.groupTags()) {
        ASSERT_EQ(res_c->blocksNum(0, tag), 4) << "group " << tag << " after incr to 4*spb";
    }
    // SWA/state fixed groups retain the current tail window.
    for (const auto& tag : dsv4FixedTailGroupTags(manager_config)) {
        expectDsv4SwaAllocatedBlocks(manager_config, res_c->blocks(0, tag), tag, "SWA group");
    }

    // --- Incr to 5*spb ---
    // Non-HCA SWA removes blocks before the active two-block tail; HCA_STATE keeps a one-block tail.
    // SWA pools may need another eviction if no free block remains.
    tokens_c->setSeqLength(5 * spb);
    MallocInfo incr2{res_c, tokens_c};
    incr2.reuse_cache         = false;
    incr2.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(incr2).success) << "Second incr must succeed (removeSkipped frees block)";

    for (const auto& tag : manager_config.groupTags()) {
        ASSERT_EQ(res_c->blocksNum(0, tag), 5) << "group " << tag << " after incr to 5*spb";
    }
    // SWA/state fixed groups keep only the active tail window.
    for (const auto& tag : dsv4FixedTailGroupTags(manager_config)) {
        expectDsv4SwaAllocatedBlocks(manager_config, res_c->blocks(0, tag), tag, "SWA group");
    }

    // === Phase 4: Free all and verify full pool recovery ===
    manager->free(FreeInfo{res_c, tokens_c});

    // Reclaim remaining declarative cache holders to restore every physical pool.
    BlockTreeCacheTestPeer::reclaimBlocksForTest(*manager->blockTreeCache(), /*num_blocks=*/4096);
    EXPECT_EQ(manager->freeBlocksNum(), free_before);
}
TEST_F(KVCacheManagerTest, DSV4InitThenIncrWithRemoveSkippedBlocksFullLifecycle) {
    // This test exercises the full lifecycle of a DSV4 request:
    //   1. initKVBlock (first malloc with 4 blocks)
    //   2. Multiple incrKVBlock calls (decode phase) that trigger removeSkippedBlocks
    //   3. Verify SWA groups free old non-tail blocks during incr
    //   4. Final free returns all blocks to pool
    auto manager_config = makeCompactDSV4ManagerConfig(/*block_num=*/32);
    auto manager        = std::make_shared<KVCacheManager>(manager_config, /*warmup=*/false);
    ASSERT_TRUE(manager->init());

    const size_t free_before = manager->freeBlocksNum();
    const int    spb         = static_cast<int>(manager_config.seq_size_per_block);
    auto         resource    = makeDSV4BatchResource(manager_config);

    // --- Phase 1: initKVBlock with 4 blocks (simulates prefill completion) ---
    const int init_seq_len = 4 * spb;
    auto      tokens       = makeDSV4CompleteTokenIds(init_seq_len, /*max_seq_len=*/10 * spb, spb);

    MallocInfo init_info{resource, tokens};
    init_info.reuse_cache         = false;
    init_info.enable_cache_lookup = false;
    auto init_result              = manager->malloc(init_info);
    ASSERT_TRUE(init_result.success);
    ASSERT_EQ(resource->groupNums(), kDsv4PoolNum);

    // After init: FULL groups (0,1,2) have 4 real blocks each.
    //             SWA groups keep the active tail window; HCA_STATE keeps a one-block tail.
    for (const auto& tag : manager_config.groupTags()) {
        ASSERT_EQ(resource->blocksNum(0, tag), 4) << "group " << tag;
        const auto& blocks = resource->blocks(0, tag);
        if (isFullGroup(manager_config, tag)) {
            for (int i = 0; i < 4; ++i) {
                EXPECT_FALSE(isNullBlockIdx(blocks[i])) << "FULL group " << tag << " pos " << i;
            }
        } else {
            expectDsv4SwaAllocatedBlocks(manager_config, blocks, tag, "SWA group");
        }
    }

    // Record block IDs allocated after init for later validation.
    std::unordered_map<std::string, BlockIndicesType> init_blocks;
    for (const auto& tag : manager_config.groupTags()) {
        init_blocks[tag] = resource->blocks(0, tag);
    }
    const size_t free_after_init = manager->freeBlocksNum();

    // --- Phase 2: First incrKVBlock (4 → 5 blocks) ---
    // removeSkippedBlocks on SWA groups: [NULL, NULL, A, B] → keep_begin=2, loop i=0..1 both NULL → no free.
    // Then allocate 1 new block per group.
    tokens->setSeqLength(5 * spb);
    MallocInfo incr1_info{resource, tokens};
    incr1_info.reuse_cache         = false;
    incr1_info.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(incr1_info).success);

    for (const auto& tag : manager_config.groupTags()) {
        ASSERT_EQ(resource->blocksNum(0, tag), 5) << "group " << tag << " after incr1";
    }
    // FULL groups: all 5 blocks should be real.
    for (const auto& tag : dsv4GroupTagsByType(manager_config, CacheGroupType::FULL)) {
        const auto& blocks = resource->blocks(0, tag);
        for (int i = 0; i < 5; ++i) {
            EXPECT_FALSE(isNullBlockIdx(blocks[i])) << "FULL group " << tag << " pos " << i << " after incr1";
        }
        // Original init blocks should be preserved.
        for (int i = 0; i < 4; ++i) {
            EXPECT_EQ(blocks[i], init_blocks[tag][i]) << "FULL group " << tag << " pos " << i << " changed";
        }
    }
    // SWA/state fixed groups keep the current tail window.
    for (const auto& tag : dsv4FixedTailGroupTags(manager_config)) {
        const auto& blocks = resource->blocks(0, tag);
        expectDsv4SwaAllocatedBlocks(manager_config, blocks, tag, "SWA group after incr1");
        if (!isHcaStateGroup(manager_config, tag)) {
            EXPECT_EQ(blocks[3], init_blocks[tag][3]) << "SWA group " << tag << " old tail pos 3";
        }
    }

    // Four fixed groups freed one stale block and all seven groups allocated one new block.
    EXPECT_EQ(manager->freeBlocksNum(), free_after_init - 7 + 4);
    const size_t free_after_incr1 = manager->freeBlocksNum();

    // Record SWA tail blocks after incr1 for the next step.
    std::unordered_map<std::string, BlockIdxType> swa_new_C;
    for (const auto& tag : dsv4FixedTailGroupTags(manager_config)) {
        swa_new_C[tag] = resource->blocks(0, tag)[4];
    }

    // --- Phase 3: Second incrKVBlock (5 → 6 blocks) — triggers removeSkippedBlocks ---
    // SWA removeSkippedBlocks on [NULL, NULL, A, B, C] (size=5): keep_begin = 5-2 = 3.
    //   Loop i=0: NULL → skip.
    //   Loop i=1: NULL → skip.
    //   Loop i=2: A (real block) → FREE it, set to NULL.
    // After remove: [NULL, NULL, NULL, B, C]
    // Then malloc allocates 1 new block D → [NULL, NULL, NULL, B, C, D]
    tokens->setSeqLength(6 * spb);
    MallocInfo incr2_info{resource, tokens};
    incr2_info.reuse_cache         = false;
    incr2_info.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(incr2_info).success);

    for (const auto& tag : manager_config.groupTags()) {
        ASSERT_EQ(resource->blocksNum(0, tag), 6) << "group " << tag << " after incr2";
    }

    // FULL groups: all 6 blocks real, first 4 unchanged.
    for (const auto& tag : dsv4GroupTagsByType(manager_config, CacheGroupType::FULL)) {
        const auto& blocks = resource->blocks(0, tag);
        for (int i = 0; i < 6; ++i) {
            EXPECT_FALSE(isNullBlockIdx(blocks[i])) << "FULL group " << tag << " pos " << i << " after incr2";
        }
        for (int i = 0; i < 4; ++i) {
            EXPECT_EQ(blocks[i], init_blocks[tag][i]) << "FULL group " << tag << " init block preserved";
        }
    }

    // SWA/state fixed groups after incr2 keep their configured active tail window.
    for (const auto& tag : dsv4FixedTailGroupTags(manager_config)) {
        const auto& blocks = resource->blocks(0, tag);
        expectDsv4SwaAllocatedBlocks(manager_config, blocks, tag, "SWA group after incr2");
        if (!isHcaStateGroup(manager_config, tag)) {
            EXPECT_EQ(blocks[4], swa_new_C[tag]) << "SWA group " << tag << " pos 4 = old C";
        }
    }

    // Free block accounting: SWA freed 1 block per SWA group (4 groups) at removeSkippedBlocks,
    // then allocated 1 new block per group (7 groups). Net change: -7 + 4 = -3.
    EXPECT_EQ(manager->freeBlocksNum(), free_after_incr1 - 7 + 4);
    const size_t free_after_incr2 = manager->freeBlocksNum();

    // --- Phase 4: Third incrKVBlock (6 → 7 blocks) — triggers another removeSkippedBlocks ---
    // SWA removeSkippedBlocks on [NULL, NULL, NULL, B, C, D] (size=6): keep_begin = 6-2 = 4.
    //   Loop i=0..2: all NULL → skip.
    //   Loop i=3: B (real block) → FREE it, set to NULL.
    // After remove: [NULL, NULL, NULL, NULL, C, D]
    // Then malloc allocates 1 new block E → [NULL, NULL, NULL, NULL, C, D, E]
    tokens->setSeqLength(7 * spb);
    MallocInfo incr3_info{resource, tokens};
    incr3_info.reuse_cache         = false;
    incr3_info.enable_cache_lookup = false;
    ASSERT_TRUE(manager->malloc(incr3_info).success);

    for (const auto& tag : manager_config.groupTags()) {
        ASSERT_EQ(resource->blocksNum(0, tag), 7) << "group " << tag << " after incr3";
    }

    // SWA/state fixed groups after incr3 keep their configured active tail window.
    for (const auto& tag : dsv4FixedTailGroupTags(manager_config)) {
        const auto& blocks = resource->blocks(0, tag);
        expectDsv4SwaAllocatedBlocks(manager_config, blocks, tag, "SWA group after incr3");
    }

    // SWA freed 1 block per SWA group (4) and allocated 1 per all groups (7). Net: -7+4 = -3.
    EXPECT_EQ(manager->freeBlocksNum(), free_after_incr2 - 7 + 4);

    // --- Phase 5: Free all — all blocks should return to pool ---
    FreeInfo free_info{resource, tokens};
    manager->free(free_info);
    EXPECT_EQ(manager->freeBlocksNum(), free_before);
}

TEST_F(KVCacheManagerTest, AllocationWaitBackoffBoundsRepeatedPrefixRollback) {
    auto config  = makeSimpleMhaCacheConfig(1, 4, 2, rtp_llm::DataType::TYPE_INT8);
    auto manager = std::make_shared<KVCacheManager>(config, false);
    ASSERT_TRUE(manager->init());
    ASSERT_EQ(manager->coordinator_manager_->groupBlockPools().size(), 1u);
    auto pool  = manager->coordinator_manager_->groupBlockPools().front();
    auto block = pool->malloc();
    ASSERT_TRUE(block.has_value());
    pool->incTreeRef(*block, BlockTreeRefType::CACHE);
    const auto available = pool->availableBlocksNum();
    const auto started   = std::chrono::steady_clock::now();
    for (int attempt = 0; attempt < 3; ++attempt) {
        const auto generation = manager->allocationGeneration();
        // An unsuccessful admission borrows and rolls back the same prefix.
        pool->incRef(*block);
        pool->decRef(*block);
        ASSERT_EQ(pool->availableBlocksNum(), available);
        EXPECT_TRUE(manager->waitForAllocationChange(generation, 20, 20));
    }
    EXPECT_GE(std::chrono::steady_clock::now() - started, std::chrono::milliseconds(60));
    pool->decTreeRef(*block, BlockTreeRefType::CACHE);
}

}  // namespace test

}  // namespace rtp_llm
