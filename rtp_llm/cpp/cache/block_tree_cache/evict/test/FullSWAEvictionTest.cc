#include <gtest/gtest.h>

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/SWAGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"

namespace rtp_llm {
namespace {
using block_tree_cache_test::BlockTreeCacheTestPeer;
using block_tree_cache_test::makeBlockTreeCacheForTest;

// Helper: build a BlockTreeCache with Full(REUSABLE, group_set_id=0) + SWA(REUSABLE, group_set_id=1).
class FullSWAEvictionTest: public ::testing::Test {
protected:
    void SetUp() override {
        auto full = std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
        auto swa = std::make_shared<SWAGroupSet>(
            128,
            64,
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)},
            nullptr,
            nullptr);
        std::vector<GroupSetPtr> groups = {full, swa};
        BlockTreeCacheConfig config{};
        config.task_pool_size = 2;
        cache_ = makeBlockTreeCacheForTest(std::move(groups), config);
    }

    void insertPath(const CacheKeysType& keys, BlockIdxType full_block, BlockIdxType swa_block) {
        std::vector<std::vector<GroupSetResource>> resources(keys.size(), std::vector<GroupSetResource>(2));
        for (size_t i = 0; i < keys.size(); ++i) {
            resources[i][0].device_blocks = {static_cast<BlockIdxType>(full_block + i)};
            resources[i][1].device_blocks = {static_cast<BlockIdxType>(swa_block + i)};
        }
        cache_->insert(keys, resources, Tier::DEVICE);
    }

    DeviceBlockPoolPtr useSharedDevicePool(BlockTreeCacheConfig config) {
        auto pool = block_tree_cache_test::makeStructuralDevicePool(0);
        auto full = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pool}, nullptr, nullptr);
        auto swa  = std::make_shared<SWAGroupSet>(128, 64, std::vector<DeviceBlockPoolPtr>{pool}, nullptr, nullptr);
        config.tier_pools[Tier::DEVICE].push_back({"shared", {"group0", "group1"}, 1});
        cache_ = makeBlockTreeCacheForTest({full, swa}, config);
        return pool;
    }

    std::unique_ptr<BlockTreeCache> cache_;
};

TEST_F(FullSWAEvictionTest, FullRequestReclaimsColderInteriorSwaFromSharedPool) {
    auto pool = useSharedDevicePool({});
    insertPath({100, 200}, 10, 20);

    EXPECT_EQ(cache_->evictForGroupSet({0, 0}, 1), 1u);
    EXPECT_FALSE(pool->isAllocated(20));
    EXPECT_TRUE(pool->isAllocated(10));
    EXPECT_TRUE(pool->isAllocated(11));
    EXPECT_TRUE(pool->isAllocated(21));
}

TEST_F(FullSWAEvictionTest, DeviceWatermarkSelectsColderSwaFromTheTriggeredPool) {
    BlockTreeCacheConfig config;
    config.last_tier_evict_mode               = LastTierEvictionMode::WATERMARK;
    config.device_watermark                   = {1.0, 1.0};
    config.max_descriptors_per_transfer_batch = 1;
    auto pool                                 = useSharedDevicePool(config);
    insertPath({100, 200}, 10, 20);
    auto lock    = BlockTreeCacheTestPeer::lockForTest(*cache_);
    bool waiting = false;
    cache_->evictor_.scheduleWatermarkGroupLocked(0, Tier::DEVICE, TierWatermark{0.99, 1.0}, waiting);
    EXPECT_FALSE(pool->isAllocated(20));
    EXPECT_TRUE(pool->isAllocated(11));
    EXPECT_TRUE(pool->isAllocated(21));
}

TEST_F(FullSWAEvictionTest, SharedPoolRetriesSwaWhenFullCascadeHasARequestReference) {
    auto pool = useSharedDevicePool({});
    insertPath({100}, 10, 20);
    pool->incRef(10);

    insertPath({200}, 11, 21);
    EXPECT_EQ(cache_->evictForGroupSet({1, 0}, 1), 2u);
    EXPECT_FALSE(pool->isAllocated(11));
    EXPECT_FALSE(pool->isAllocated(21));
    EXPECT_TRUE(pool->isAllocated(20));

    EXPECT_EQ(cache_->evictForGroupSet({0, 0}, 1), 1u);
    EXPECT_FALSE(pool->isAllocated(20));
    EXPECT_TRUE(pool->isAllocated(10));
    pool->decRef(10);
    EXPECT_EQ(cache_->evictForGroupSet({0, 0}, 1), 1u);
}

TEST_F(FullSWAEvictionTest, SharedPoolPlansBlockedCascadeOncePerBatch) {
    auto pool = useSharedDevicePool({});
    insertPath({100}, 10, 20);
    insertPath({200}, 11, 21);
    insertPath({300}, 12, 22);
    pool->incRef(10);

    {
        auto  lock    = BlockTreeCacheTestPeer::lockForTest(*cache_);
        auto& evictor = cache_->evictor_;
        ASSERT_EQ(evictor.shared_candidates_.size(), 1u);
        BlockTreeEvictor::DropBatchContext context;
        context.drop_pool      = pool.get();
        const auto can_reclaim = [&](size_t group_set_id, TreeNode* node) {
            return evictor.canReclaimDeviceBlocks(
                group_set_id, node->group_set_resources[group_set_id].device_blocks, pool.get());
        };
        std::array<EvictionVictimCounters, 2> counters{};
        std::array<std::chrono::nanoseconds, 2> planning_latency{};
        size_t                                failed_plans = 0;
        const auto                              plan_drop    = [&](size_t group_set_id, TreeNode* node) {
            const auto start = std::chrono::steady_clock::now();
            auto task = evictor.planReclaimableDrop(
                node, group_set_id, Tier::DEVICE, context, BlockTreeEvictor::DropMode::CASCADE);
            if (!task) {
                EXPECT_EQ(node->cache_key, 100);
                EXPECT_EQ(group_set_id, 1u);
                ++failed_plans;
            }
            planning_latency[group_set_id] +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
            return task;
        };
        for (const auto key : {200, 300}) {
            auto task = evictor.shared_candidates_.front().chooseDropTask(
                context.shared_rejections, [&](size_t id) { return &counters.at(id); }, can_reclaim, plan_drop);
            ASSERT_TRUE(task);
            EXPECT_EQ(task->primary_desc.node->cache_key, key);
            evictor.runDropTask(std::move(*task), &context);
        }
        EXPECT_EQ(failed_plans, 1u);
        for (size_t i = 0; i < counters.size(); ++i) {
            EXPECT_GE(counters[i].latency_sum_ns, static_cast<uint64_t>(planning_latency[i].count()));
        }
        EXPECT_GT(counters[0].scanned_candidates, 0u);
        EXPECT_GT(counters[1].scanned_candidates, 0u);
        EXPECT_EQ(counters[1].skipped[static_cast<size_t>(EvictionCandidateSkipReason::NOT_RECLAIMABLE)], 1u);
    }
    pool->decRef(10);
}

// ---------------------------------------------------------------------------
// Test: Full drop cascades to SWA on same node.
//
//   Before dropBlocksForTest(1, DEVICE):              After drop + wait:
//   root → [100] F:{10} S:{20}            root → [100] F:{10} S:{20}
//          → [200] F:{10} S:{20} ←leaf
//   Full heap: {[200]}  SWA heap: {[100],[200]}
//   Total device heap: 3
//
//   Full[200] dropped → cascade clears SWA[200] device.
//   Both REUSABLE groups empty → [200] deleted.
//   [100] survives, Full[100] becomes leaf → enters Full heap.
// ---------------------------------------------------------------------------
TEST_F(FullSWAEvictionTest, FullDropCascadesToSWA) {
    insertPath({100, 200}, 10, 20);

    auto stats_before = cache_->getStats();
    EXPECT_EQ(stats_before.tree_node_count, 2u);
    EXPECT_EQ(stats_before.device_heap_total_size, 3u);  // 1 Full + 2 SWA

    int dropped = BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    EXPECT_EQ(dropped, 1);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);

    EXPECT_EQ(cache_->getStats().tree_node_count, 1u);  // [100]
}

TEST_F(FullSWAEvictionTest, FullForceDropPrunesRequestHeldAncestorAfterSwaWindowRelease) {
    insertPath({100, 200}, 10, 20);
    const auto& groups    = cache_->groupSets();
    const auto& full_pool = groups[0]->devicePools().front();
    const auto& swa_pool  = groups[1]->devicePools().front();

    // A live request reuses A, then generates an unpublished, divergent suffix.
    auto active_request = cache_->match({100});
    ASSERT_EQ(active_request.matched_device_blocks, 1u);
    ASSERT_EQ(active_request.matched_device_resources.size(), 2u);
    ASSERT_EQ(active_request.matched_device_resources[0].group_set_id, 0u);
    ASSERT_EQ(active_request.matched_device_resources[1].group_set_id, 1u);
    // Advancing its SWA window releases A/SWA while FULL retains A's history.
    block_tree_cache_test::releaseRequestRefsForTest(*cache_, {active_request.matched_device_resources[1]});
    EXPECT_TRUE(full_pool->hasRequestRef(10));
    EXPECT_FALSE(swa_pool->hasRequestRef(20));

    // A later short request hits A->B and finishes. Equal LRU access sequences
    // make the older admission A the first SWA victim, even with default LRU.
    auto short_request = cache_->match({100, 200});
    ASSERT_EQ(short_request.matched_device_blocks, 2u);
    block_tree_cache_test::releaseRequestRefsForTest(*cache_, short_request.matched_device_resources);
    EXPECT_EQ(cache_->evictForGroupSet({1, 0}, 1), 1);
    const auto path = cache_->tree()->findNode({100, 200});
    ASSERT_EQ(path.size(), 2u);
    EXPECT_TRUE(path[0]->group_set_resources[1].is_empty());
    EXPECT_TRUE(path[1]->group_set_resources[1].hasTier(Tier::DEVICE));
    EXPECT_TRUE(full_pool->hasRequestRef(10));
    EXPECT_FALSE(full_pool->hasRequestRef(11));

    // B/FULL is reclaimable. The FULL fast path permits upward cleanup of A,
    // which is no longer a matchable endpoint despite its live request holder.
    EXPECT_EQ(cache_->evictForGroupSet({0, 0}, 1), 1);
    EXPECT_EQ(cache_->getStats().tree_node_count, 0u);
    EXPECT_FALSE(full_pool->isAllocated(11));
    EXPECT_FALSE(swa_pool->isAllocated(21));
    EXPECT_TRUE(full_pool->isAllocated(10));
    EXPECT_TRUE(full_pool->hasRequestRef(10));
    EXPECT_EQ(full_pool->treeRefCount(10), 0u);
    EXPECT_EQ(full_pool->refCount(10), 1u);

    block_tree_cache_test::releaseRequestRefsForTest(*cache_, {active_request.matched_device_resources[0]});
    EXPECT_FALSE(full_pool->isAllocated(10));
}

// ---------------------------------------------------------------------------
// Test: SWA-only cache — sequential drop drains chain.
//
//   SWA-only: root → [100] → [200] → [300]
//   SWA heap: {[100],[200],[300]}
//
//   LRU drops [100], then [200]. Both remain as empty internal nodes.
//   Dropping [300] deletes the leaf and prunes both empty ancestors.
// ---------------------------------------------------------------------------
TEST_F(FullSWAEvictionTest, SWAOnlySequentialDrain) {
    auto swa = std::make_shared<SWAGroupSet>(
        128, 64, std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
    std::vector<GroupSetPtr>        groups = {swa};
    BlockTreeCacheConfig config{};
    config.task_pool_size = 2;
    std::unique_ptr<BlockTreeCache> swa_cache = makeBlockTreeCacheForTest(std::move(groups), config);

    std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {20};
    resources[1][0].device_blocks = {21};
    resources[2][0].device_blocks = {22};
    swa_cache->insert({100, 200, 300}, resources, Tier::DEVICE);

    EXPECT_EQ(swa_cache->getStats().device_heap_total_size, 3u);

    // Drop [100]; it stays as an empty internal node.
    BlockTreeCacheTestPeer::dropBlocksForTest(*swa_cache, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*swa_cache);
    EXPECT_EQ(swa_cache->getStats().tree_node_count, 3u);
    EXPECT_EQ(swa_cache->getStats().device_heap_total_size, 2u);

    // Drop [200]; it also stays until its child is removed.
    BlockTreeCacheTestPeer::dropBlocksForTest(*swa_cache, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*swa_cache);
    EXPECT_EQ(swa_cache->getStats().tree_node_count, 3u);
    EXPECT_EQ(swa_cache->getStats().device_heap_total_size, 1u);

    // Drop [300] and prune [200] and [100].
    BlockTreeCacheTestPeer::dropBlocksForTest(*swa_cache, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*swa_cache);
    EXPECT_EQ(swa_cache->getStats().tree_node_count, 0u);
}

// ---------------------------------------------------------------------------
// Test: Full+SWA — sequential Full drop clears both via cascade.
//
//   Step 1: drop Full[200] → cascade SWA[200] → [200] deleted
//   Step 2: drop Full[100] → cascade SWA[100] → [100] deleted
// ---------------------------------------------------------------------------
TEST_F(FullSWAEvictionTest, SequentialFullDropClearsBothGroups) {
    insertPath({100, 200}, 10, 20);

    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 1u);

    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 0u);
}

// ---------------------------------------------------------------------------
// Test: Fork with Full+SWA — both branches have leaves.
//
//   root → [100] → [200] F:{10} S:{20} ← leaf
//                → [300] F:{40} S:{50} ← leaf
//   Full heap: {[200],[300]}  SWA heap: {[100],[200],[300]}
//
//   After dropping both leaves, [100] becomes Full leaf → 3rd drop needed.
// ---------------------------------------------------------------------------
TEST_F(FullSWAEvictionTest, ForkBothBranchesEvictable) {
    insertPath({100, 200}, 10, 20);
    insertPath({100, 300}, 40, 50);

    EXPECT_EQ(cache_->getStats().tree_node_count, 3u);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 5u);  // 2 Full + 3 SWA

    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 2u);

    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 1u);  // [100] survives

    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 0u);
}

}  // namespace
}  // namespace rtp_llm
