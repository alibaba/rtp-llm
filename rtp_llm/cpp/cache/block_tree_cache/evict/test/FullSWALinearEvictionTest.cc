#include <gtest/gtest.h>

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/LinearGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/SWAGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"

namespace rtp_llm {
namespace {
using block_tree_cache_test::BlockTreeCacheTestPeer;
using block_tree_cache_test::makeBlockTreeCacheForTest;

// Helper: BlockTreeCache with Full(group_set_id=0) + SWA(group_set_id=1) + Linear(group_set_id=2), all REUSABLE.
class FullSWALinearEvictionTest: public ::testing::Test {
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
        auto linear = std::make_shared<LinearGroupSet>(
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
        std::vector<GroupSetPtr> groups = {full, swa, linear};
        BlockTreeCacheConfig     config{};
        config.task_pool_size = 2;
        cache_                = makeBlockTreeCacheForTest(std::move(groups), config);
    }

    void insertPath(const CacheKeysType& keys, BlockIdxType full_b, BlockIdxType swa_b, BlockIdxType lin_b) {
        std::vector<std::vector<GroupSetResource>> resources(keys.size(), std::vector<GroupSetResource>(3));
        for (size_t i = 0; i < keys.size(); ++i) {
            resources[i][0].device_blocks = {static_cast<BlockIdxType>(full_b + i)};
            resources[i][1].device_blocks = {static_cast<BlockIdxType>(swa_b + i)};
            resources[i][2].device_blocks = {static_cast<BlockIdxType>(lin_b + i)};
        }
        cache_->insert(keys, resources, Tier::DEVICE);
    }

    void insertResidentPath(const CacheKeysType& keys) {
        const std::vector<TreeNode*> path = cache_->tree()->findNode(keys);
        ASSERT_EQ(path.size(), keys.size());
        std::vector<std::vector<GroupSetResource>> resources;
        for (const TreeNode* node : path) {
            resources.push_back(node->group_set_resources);
        }
        EXPECT_GT(cache_->insert(keys, resources, Tier::DEVICE, /*is_resident=*/true), 0u);
    }

    std::unique_ptr<BlockTreeCache> cache_;
};

TEST_F(FullSWALinearEvictionTest, SharedPoolRetrySelectsColdestEligibleGroup) {
    auto                                  pool = block_tree_cache_test::makeStructuralDevicePool(0);
    const std::vector<DeviceBlockPoolPtr> pools{pool};
    auto                                  full   = std::make_shared<FullGroupSet>(pools, nullptr, nullptr);
    auto                                  swa    = std::make_shared<SWAGroupSet>(128, 64, pools, nullptr, nullptr);
    auto                                  linear = std::make_shared<LinearGroupSet>(pools, nullptr, nullptr);
    BlockTreeCacheConfig                  config;
    config.tier_pools[Tier::DEVICE].push_back({"shared", {"group0", "group1", "group2"}, 1});
    cache_                            = makeBlockTreeCacheForTest({full, swa, linear}, config);

    insertPath({100}, 10, 20, 30);
    insertPath({200}, 11, 21, 31);
    const BlockIdList held{10, 11, 20, 31};
    pool->incRef(held);

    // The older leaf can release LINEAR, the newer one SWA.
    EXPECT_EQ(cache_->evictForGroupSet({0, 0}, 1), 1u);
    EXPECT_FALSE(pool->isAllocated(30));
    EXPECT_TRUE(pool->isAllocated(21));
    EXPECT_EQ(cache_->evictForGroupSet({2, 0}, 1), 1u);
    EXPECT_FALSE(pool->isAllocated(21));
    EXPECT_EQ(cache_->evictForGroupSet({1, 0}, 1), 0u);
    for (const auto block : held) {
        EXPECT_TRUE(pool->hasRequestRef(block));
    }
    pool->decRef(held);
}

TEST_F(FullSWALinearEvictionTest, PromotingExistingPrefixRemovesAllGroupCandidates) {
    insertPath({100, 200, 300}, 10, 20, 30);
    ASSERT_EQ(cache_->getStats().device_heap_total_size, 7u);
    const int64_t version = cache_->getKeySnapshot().version;

    insertResidentPath({100, 200, 300});
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 0u);
    EXPECT_EQ(cache_->getKeySnapshot().version, version);
    const std::vector<TreeNode*> path = cache_->tree()->findNode({100, 200, 300});
    ASSERT_EQ(path.size(), 3u);
    for (const TreeNode* node : path) {
        EXPECT_TRUE(node->is_resident);
    }
    for (size_t group_set_id = 0; group_set_id < 3; ++group_set_id) {
        EXPECT_FALSE(BlockTreeCacheTestPeer::evictOneForGroupSetForTest(
            *cache_, group_set_id, Tier::DEVICE, /*force_drop=*/true));
        EXPECT_FALSE(BlockTreeCacheTestPeer::evictOneForGroupSetForTest(
            *cache_, group_set_id, Tier::DEVICE, /*force_drop=*/false));
    }

    BlockTreeMatchResult match = cache_->match({100, 200, 300});
    EXPECT_EQ(match.matched_device_blocks, 3u);
    block_tree_cache_test::releaseRequestRefsForTest(*cache_, match.matched_device_resources);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 0u);
}

TEST_F(FullSWALinearEvictionTest, OrdinarySuffixCanBeEvictedWithoutReadmittingResidentParent) {
    insertPath({100, 200}, 10, 20, 30);
    insertResidentPath({100, 200});
    insertPath({100, 200, 300}, 40, 50, 60);
    const std::vector<TreeNode*> path = cache_->tree()->findNode({100, 200, 300});
    ASSERT_EQ(path.size(), 3u);
    EXPECT_TRUE(path[0]->is_resident);
    EXPECT_TRUE(path[1]->is_resident);
    EXPECT_FALSE(path[2]->is_resident);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 3u);

    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 10, Tier::DEVICE), 1);
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 2u);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 0u);
    BlockTreeMatchResult match = cache_->match({100, 200, 300});
    EXPECT_EQ(match.matched_device_blocks, 2u);
    EXPECT_EQ(cache_->matchedBlocksForGroup("group0", match.matched_device_resources), (BlockIndicesType{10, 11}));
    block_tree_cache_test::releaseRequestRefsForTest(*cache_, match.matched_device_resources);
}

TEST_F(FullSWALinearEvictionTest, SharedResidentPrefixesSurviveOnDemandEviction) {
    insertPath({100, 200}, 10, 20, 30);
    insertResidentPath({100, 200});
    insertPath({100, 300}, 40, 50, 60);
    insertResidentPath({100, 300});
    insertPath({100, 400}, 70, 80, 90);

    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE), 1);
    EXPECT_EQ(cache_->getStats().tree_node_count, 3u);
    EXPECT_EQ(cache_->getStats().device_heap_total_size, 0u);
    for (CacheKeyType suffix : {200, 300}) {
        BlockTreeMatchResult match = cache_->match({100, suffix});
        EXPECT_EQ(match.matched_device_blocks, 2u);
        block_tree_cache_test::releaseRequestRefsForTest(*cache_, match.matched_device_resources);
    }
}

// ---------------------------------------------------------------------------
// Test: Full drop cascades to BOTH SWA and Linear.
//
//   Before dropBlocksForTest(1, DEVICE):
//   root → [100] F:{10} S:{20} L:{30}
//          → [200] F:{10} S:{20} L:{30} ←leaf
//   Full heap: {[200]}  SWA heap: {[100],[200]}  Linear heap: {[100],[200]}
//   Total: 5
//
//   After dropBlocksForTest(1, DEVICE) + wait:
//   root → [100] F:{10} S:{20} L:{30}
//
//   Full[200] dropped → cascade: SWA[200]+Linear[200] cleared.
//   [200] all 3 groups empty → deleted. [100] survives.
// ---------------------------------------------------------------------------
TEST_F(FullSWALinearEvictionTest, FullDropCascadesToBothSWAAndLinear) {
    insertPath({100, 200}, 10, 20, 30);

    auto stats0 = cache_->getStats();
    EXPECT_EQ(stats0.tree_node_count, 2u);
    EXPECT_EQ(stats0.device_heap_total_size, 5u);  // 1 Full + 2 SWA + 2 Linear

    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);

    EXPECT_EQ(cache_->getStats().tree_node_count, 1u);  // [100] survives
}

// ---------------------------------------------------------------------------
// Test: Single node with all 3 groups — Full drop clears all.
//
//   Before:                               After dropBlocksForTest(1, DEVICE) + wait:
//   root → [100] F:{10} S:{20} L:{30}     root (empty tree)
//
//   Full[100] dropped → cascade SWA[100]+Linear[100] cleared.
//   All REUSABLE groups empty → deleted → empty tree.
// ---------------------------------------------------------------------------
TEST_F(FullSWALinearEvictionTest, SingleNodeAllGroupsCleared) {
    insertPath({100}, 10, 20, 30);

    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);

    EXPECT_EQ(cache_->getStats().tree_node_count, 0u);
}

// ---------------------------------------------------------------------------
// Test: Sequential drop with 3 groups drains all.
//
//   root → [100] → [200] → [300], all with F+S+L data.
//   FULL contains only [300]; SWA and LINEAR contain every node.
//
//   Step 1: drop Full[300] → cascade S+L → [300] deleted
//   Step 2: drop Full[200] → cascade S+L → [200] deleted
//   Step 3: drop Full[100] → cascade S+L → [100] deleted
// ---------------------------------------------------------------------------
TEST_F(FullSWALinearEvictionTest, SequentialDropDrainsAllGroups) {
    insertPath({100, 200, 300}, 10, 20, 30);
    EXPECT_EQ(cache_->getStats().tree_node_count, 3u);

    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 2u);

    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 1u);

    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 0u);
}

// ---------------------------------------------------------------------------
// Test: Heap composition — FULL is leaf-only; SWA/LINEAR include interior nodes.
//
//   root → [100] → [200] → [300] F:{10} S:{20} L:{30}
//
//   Full device heap:   {[300]}
//   SWA device heap:    {[100],[200],[300]}
//   Linear device heap: {[100],[200],[300]}
//   Total: 7
// ---------------------------------------------------------------------------
TEST_F(FullSWALinearEvictionTest, HeapCompositionVerification) {
    insertPath({100, 200, 300}, 10, 20, 30);

    auto stats = cache_->getStats();
    EXPECT_EQ(stats.tree_node_count, 3u);
    EXPECT_EQ(stats.device_heap_total_size, 7u);  // 1 Full + 3 SWA + 3 Linear
}

// ---------------------------------------------------------------------------
// Test: Fork with 3 groups — both branches evictable.
//
//   root → [100] → [200] F:{10} S:{20} L:{30}  ← leaf
//                → [300] F:{40} S:{50} L:{60}  ← leaf
//
//   Full heap: {[200],[300]}
//   SWA heap: {[100],[200],[300]}  Linear heap: {[100],[200],[300]}
//   Total: 8
//
//   Sequential drop: 2 leaves + parent = 3 drops total.
// ---------------------------------------------------------------------------
TEST_F(FullSWALinearEvictionTest, ForkBothBranchesEvictable) {
    insertPath({100, 200}, 10, 20, 30);
    insertPath({100, 300}, 40, 50, 60);

    auto stats0 = cache_->getStats();
    EXPECT_EQ(stats0.tree_node_count, 3u);
    EXPECT_EQ(stats0.device_heap_total_size, 8u);  // 2 Full + 3 SWA + 3 Linear

    // Drop first leaf
    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 2u);

    // Drop second leaf
    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 1u);  // [100] survives

    // Drop [100] (now Full leaf)
    BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
    EXPECT_EQ(cache_->getStats().tree_node_count, 0u);
}

// ---------------------------------------------------------------------------
// Test: SWA → LINEAR cascade (design doc scenario C).
//
//   SWA+LINEAR only (no Full). SWA(group_set_id=0), LINEAR(group_set_id=1).
//
//   Before:
//   root → [100] S:{20} L:{30}
//          → [200] S:{21} L:{31}
//   SWA heap: {[100],[200]}  LINEAR heap: {[100],[200]}
//
//   LRU first drops SWA[100] and cascades LINEAR[100]; [100] remains because it has a child.
//   Dropping SWA[200] cascades LINEAR[200], deletes [200], then prunes empty [100].
// ---------------------------------------------------------------------------
TEST_F(FullSWALinearEvictionTest, SWADropCascadesToLinear) {
    auto swa = std::make_shared<SWAGroupSet>(
        128, 64, std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
    auto linear = std::make_shared<LinearGroupSet>(
        std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr);
    std::vector<GroupSetPtr> groups = {swa, linear};
    BlockTreeCacheConfig     config{};
    config.task_pool_size                         = 2;
    std::unique_ptr<BlockTreeCache> swa_lin_cache = makeBlockTreeCacheForTest(std::move(groups), config);

    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(2));
    resources[0][0].device_blocks = {20};
    resources[0][1].device_blocks = {30};
    resources[1][0].device_blocks = {21};
    resources[1][1].device_blocks = {31};
    swa_lin_cache->insert({100, 200}, resources, Tier::DEVICE);

    EXPECT_EQ(swa_lin_cache->getStats().tree_node_count, 2u);
    EXPECT_EQ(swa_lin_cache->getStats().device_heap_total_size, 4u);

    // Drop SWA[100] first (LRU); the empty internal node remains.
    BlockTreeCacheTestPeer::dropBlocksForTest(*swa_lin_cache, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*swa_lin_cache);
    EXPECT_EQ(swa_lin_cache->getStats().tree_node_count, 2u);
    EXPECT_EQ(swa_lin_cache->getStats().device_heap_total_size, 2u);

    // Drop SWA[200], then delete the leaf and prune empty [100].
    BlockTreeCacheTestPeer::dropBlocksForTest(*swa_lin_cache, 1, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*swa_lin_cache);
    EXPECT_EQ(swa_lin_cache->getStats().tree_node_count, 0u);
}

// ---------------------------------------------------------------------------
// Test: Multi-node ancestor chain cleanup (design doc section 2.7).
//
//   root → [100] → [200] → [300] → [400] F:{10} S:{20} L:{30}
//   FULL contains only [400]; SWA/LINEAR contain all four nodes.
//
//   After drop [400]: cascade S+L → [400] deleted → [300] promoted
//   After drop [300]: cascade S+L → [300] deleted → [200] promoted
//   After drop [200]: cascade S+L → [200] deleted → [100] promoted
//   After drop [100]: cascade S+L → [100] deleted → empty tree
//
//   Verifies ancestor chain cleanup: each deleted node triggers parent promotion.
// ---------------------------------------------------------------------------
TEST_F(FullSWALinearEvictionTest, AncestorChainCleanupDeepChain) {
    insertPath({100, 200, 300, 400}, 10, 20, 30);
    EXPECT_EQ(cache_->getStats().tree_node_count, 4u);

    // Sequential drop drains all 4 nodes
    for (int i = 4; i >= 1; --i) {
        BlockTreeCacheTestPeer::dropBlocksForTest(*cache_, 1, Tier::DEVICE);
        block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_);
        EXPECT_EQ(cache_->getStats().tree_node_count, static_cast<size_t>(i - 1)) << "After dropping node " << (5 - i);
    }
    EXPECT_EQ(cache_->getStats().tree_node_count, 0u);
}

}  // namespace
}  // namespace rtp_llm
