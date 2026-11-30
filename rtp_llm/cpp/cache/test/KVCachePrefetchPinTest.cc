#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>

#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "rtp_llm/cpp/testing/TestBase.h"

namespace rtp_llm::test {
namespace {

using block_tree_cache_test::BlockTreeCacheTestPeer;
using block_tree_cache_test::CallbackBarrier;
using block_tree_cache_test::ControlledPerRankBlockTransferEngine;
using block_tree_cache_test::TransferCopyAction;

class KVCachePrefetchPinTest: public DeviceTestBase {
protected:
    static std::shared_ptr<KVCacheManager> createManager(uint32_t block_num, bool enable_memory_cache) {
        auto cache_config = makeSimpleMhaCacheConfig(
            /*layer_num=*/1, block_num, /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_INT8);
        KVCacheConfig kv_cfg;
        kv_cfg.reuse_cache         = true;
        kv_cfg.reserve_block_ratio = 0;
        kv_cfg.enable_device_cache = true;
        kv_cfg.enable_memory_cache = enable_memory_cache;
        if (enable_memory_cache) {
            kv_cfg.memory_cache_size_mb   = 4;
            kv_cfg.device_host_timeout_ms = 5000;
        }
        kv_cfg.enable_crc              = false;
        kv_cfg.reuse_cache_tail_blocks = std::numeric_limits<int>::max();

        auto manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/false, nullptr, kv_cfg);
        EXPECT_TRUE(manager->init());
        return manager;
    }

    static CompleteTokenIdsPtr makeCompleteTokenIds(const std::vector<int32_t>& tokens, int seq_size_per_block) {
        auto input_ids                  = torch::tensor(tokens, torch::kInt32);
        auto generate_input             = std::make_shared<GenerateInput>();
        generate_input->input_ids       = input_ids;
        generate_input->generate_config = std::make_shared<GenerateConfig>();
        auto complete_ids               = std::make_shared<CompleteTokenIds>(
            /*batch_size=*/1,
            /*max_batch_size=*/1,
            static_cast<int>(tokens.size()) + 16,
            seq_size_per_block);
        complete_ids->init(generate_input);
        complete_ids->setSeqLength(static_cast<int>(tokens.size()));
        return complete_ids;
    }

    static void seedCachedPrefix(const std::shared_ptr<KVCacheManager>& manager, const std::vector<int32_t>& tokens) {
        auto resource = std::make_shared<BatchKVCacheResource>();
        resource->resetBatchSize(1);
        resource->initGroups(manager->cacheConfig().topologyPtr());
        auto token_ids = makeCompleteTokenIds(tokens, static_cast<int>(manager->cacheConfig().seq_size_per_block));

        MallocInfo malloc_info{resource, token_ids};
        malloc_info.reuse_cache         = true;
        malloc_info.enable_cache_lookup = true;
        const auto malloc_res           = manager->malloc(malloc_info);
        ASSERT_TRUE(malloc_res.success);

        InsertInfo insert_info{resource, token_ids};
        insert_info.prompt_len       = static_cast<int>(tokens.size());
        size_t resident_prefix       = 0;
        manager->insertIntoCache(insert_info, resident_prefix);
        manager->free(FreeInfo{resource, token_ids});
    }

    static bool waitForPinsEmpty(const std::shared_ptr<KVCacheManager>& manager, std::chrono::milliseconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            if (manager->coordinator_manager_->activePrefetchPinsCount() == 0) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return manager->coordinator_manager_->activePrefetchPinsCount() == 0;
    }
};

TEST_F(KVCachePrefetchPinTest, HbmOnlyPinSurvivesEvictionDuringTtlAndBecomesEvictableAfterExpiry) {
    // 6 physical blocks -> 5 usable device blocks (block 0 reserved as null block).
    auto manager = createManager(/*block_num=*/6, /*enable_memory_cache=*/false);
    auto cache   = manager->blockTreeCache();
    ASSERT_NE(cache, nullptr);

    // Prefix A (8 tokens = 2 blocks) + Prefix B (8 tokens = 2 blocks) fit in 5 usable blocks.
    const std::vector<int32_t> prefix_a{10, 11, 12, 13, 14, 15, 16, 17};
    const std::vector<int32_t> prefix_b{20, 21, 22, 23, 24, 25, 26, 27};
    seedCachedPrefix(manager, prefix_a);
    seedCachedPrefix(manager, prefix_b);

    // Pin Prefix A for 200 ms on HBM-only (no lower tier / remote cache).
    const auto pin_res = manager->prefetchCache(prefix_a.data(), prefix_a.size(), /*ttl_ms=*/200);
    ASSERT_TRUE(pin_res.ok);
    EXPECT_EQ(pin_res.matched_blocks, 2);
    EXPECT_EQ(pin_res.loading_blocks, 0);
    EXPECT_EQ(pin_res.total_blocks, 2);
    EXPECT_EQ(pin_res.applied_ttl_ms, 200);
    EXPECT_EQ(manager->coordinator_manager_->activePrefetchPinsCount(), 1u);

    // Trigger aggressive device reclamation: unpinned Prefix B (2 blocks) can be evicted,
    // while pinned Prefix A (2 blocks) stays protected by its active TTL pin.
    const int reclaimed_during_ttl = BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 5, Tier::DEVICE);
    EXPECT_EQ(reclaimed_during_ttl, 2);
    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 5, Tier::DEVICE), 0);

    // Wait for TTL expiry; blocks must remain cached in Tier::DEVICE AND now be evictable.
    ASSERT_TRUE(waitForPinsEmpty(manager, std::chrono::seconds(2)));

    // Verify Prefix A still matches in Tier::DEVICE before reclaiming.
    const auto post_ttl_check = manager->prefetchCache(prefix_a.data(), prefix_a.size(), /*ttl_ms=*/50);
    ASSERT_TRUE(post_ttl_check.ok);
    EXPECT_EQ(post_ttl_check.matched_blocks, 2);
    ASSERT_TRUE(waitForPinsEmpty(manager, std::chrono::seconds(2)));

    const int reclaimed_after_ttl = BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 5, Tier::DEVICE);
    EXPECT_EQ(reclaimed_after_ttl, 2);
}

TEST_F(KVCachePrefetchPinTest, AsyncHostPrefetchJoinsConcurrentRequestViaLoadJoinRegistry) {
    auto manager = createManager(/*block_num=*/8, /*enable_memory_cache=*/true);
    auto cache   = manager->blockTreeCache();
    ASSERT_NE(cache, nullptr);

    // Must install ControlledPerRankBlockTransferEngine BEFORE any cache work starts.
    auto controlled = std::make_shared<ControlledPerRankBlockTransferEngine>(
        cache->groupSets(), TransferCopyAction::Succeed, nullptr);
    BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, controlled);

    const std::vector<int32_t> prefix_tokens{100, 101, 102, 103, 104, 105, 106, 107};
    seedCachedPrefix(manager, prefix_tokens);

    // Demote both cached blocks from DEVICE -> HOST so they exist only in Tier::HOST.
    // Wait for each leaf eviction to settle before its parent becomes evictable.
    ASSERT_TRUE(BlockTreeCacheTestPeer::evictOneForGroupSetForTest(*cache, 0, Tier::DEVICE));
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    ASSERT_TRUE(BlockTreeCacheTestPeer::evictOneForGroupSetForTest(*cache, 0, Tier::DEVICE));
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);

    // Pause async HOST->DEVICE transfers via barrier to prove prefetch returns non-blockingly
    // and concurrent request joins the in-flight LoadAsyncContext via LoadJoinRegistry.
    const size_t batches_before_prefetch = controlled->submittedBatchCount();
    auto         barrier                 = std::make_shared<CallbackBarrier>();
    struct BarrierReleaseGuard {
        std::shared_ptr<CallbackBarrier> b;
        ~BarrierReleaseGuard() {
            if (b) {
                b->release();
            }
        }
    } release_guard{barrier};
    controlled->setCopyBehavior(TransferCopyAction::Succeed, barrier);

    const auto begin       = std::chrono::steady_clock::now();
    const auto prefetch_rs = manager->prefetchCache(prefix_tokens.data(), prefix_tokens.size(), /*ttl_ms=*/400);
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begin).count();

    ASSERT_TRUE(prefetch_rs.ok);
    EXPECT_EQ(prefetch_rs.matched_blocks, 0);
    EXPECT_EQ(prefetch_rs.loading_blocks, 2);
    EXPECT_EQ(prefetch_rs.total_blocks, 2);
    EXPECT_LT(elapsed_ms, 500);

    // Wait for background LoadTaskRunner to start the batch and hit our barrier.
    ASSERT_TRUE(barrier->waitUntilEnteredFor(1, std::chrono::seconds(5)));
    EXPECT_EQ(controlled->submittedBatchCount(), batches_before_prefetch + 1);

    // Issue a real request for an extended sequence sharing the same 2-block prefix while
    // the prefetch transfer is still in-flight: must join instead of launching duplicate reads.
    std::vector<int32_t> req_tokens = prefix_tokens;
    req_tokens.push_back(999);
    auto req_resource = std::make_shared<BatchKVCacheResource>();
    req_resource->resetBatchSize(1);
    req_resource->initGroups(manager->cacheConfig().topologyPtr());
    auto req_complete = makeCompleteTokenIds(req_tokens, static_cast<int>(manager->cacheConfig().seq_size_per_block));

    MallocInfo malloc_info{req_resource, req_complete};
    malloc_info.reuse_cache         = true;
    malloc_info.enable_cache_lookup = true;
    const auto malloc_res           = manager->malloc(malloc_info);
    ASSERT_TRUE(malloc_res.success);
    auto load_ctx = std::dynamic_pointer_cast<LoadAsyncContext>(malloc_res.async_context);
    ASSERT_NE(load_ctx, nullptr);
    ASSERT_FALSE(load_ctx->joinedLoads().empty());
    bool any_joined = false;
    for (bool joined : load_ctx->joinedLoads()) {
        any_joined = any_joined || joined;
    }
    EXPECT_TRUE(any_joined);
    EXPECT_EQ(controlled->submittedBatchCount(), batches_before_prefetch + 1);

    // Release barrier and let async Host->Device load settle cleanly.
    barrier->release();
    load_ctx->waitDone();
    EXPECT_TRUE(load_ctx->success());
    BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);

    manager->free(FreeInfo{req_resource, req_complete});
    ASSERT_TRUE(waitForPinsEmpty(manager, std::chrono::seconds(3)));
    EXPECT_EQ(BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 4, Tier::DEVICE), 2);
}

TEST_F(KVCachePrefetchPinTest, ValidationColdMissAndTeardownSafety) {
    auto manager = createManager(/*block_num=*/6, /*enable_memory_cache=*/false);

    // Negative TTL rejected.
    const std::vector<int32_t> tokens{1, 2, 3, 4, 5, 6, 7, 8};
    const auto                 neg = manager->prefetchCache(tokens.data(), tokens.size(), /*ttl_ms=*/-10);
    EXPECT_FALSE(neg.ok);
    EXPECT_TRUE(neg.invalid_arg);

    // ttl_ms == 0 selects default (5000 ms); huge ttl clamps to kMaxPrefetchTtlMs (60000 ms).
    const auto def_ttl = manager->prefetchCache(tokens.data(), tokens.size(), /*ttl_ms=*/0);
    EXPECT_TRUE(def_ttl.ok);
    EXPECT_EQ(def_ttl.applied_ttl_ms, CoordinatorCacheManager::kDefaultPrefetchTtlMs);
    EXPECT_EQ(def_ttl.matched_blocks, 0);
    EXPECT_EQ(def_ttl.loading_blocks, 0);
    EXPECT_EQ(def_ttl.total_blocks, 2);

    const auto big_ttl = manager->prefetchCache(tokens.data(), tokens.size(), /*ttl_ms=*/999999);
    EXPECT_TRUE(big_ttl.ok);
    EXPECT_EQ(big_ttl.applied_ttl_ms, CoordinatorCacheManager::kMaxPrefetchTtlMs);

    // Sub-block prompt yields total_blocks == 0.
    const std::vector<int32_t> tiny{1, 2};
    const auto                 tiny_res = manager->prefetchCache(tiny.data(), tiny.size(), /*ttl_ms=*/100);
    EXPECT_TRUE(tiny_res.ok);
    EXPECT_EQ(tiny_res.total_blocks, 0);

    // Seed prefix and leave an active long TTL pin open when manager destructs: must tear down cleanly.
    seedCachedPrefix(manager, tokens);
    const auto long_pin = manager->prefetchCache(tokens.data(), tokens.size(), /*ttl_ms=*/30000);
    EXPECT_TRUE(long_pin.ok);
    EXPECT_EQ(long_pin.matched_blocks, 2);
    EXPECT_EQ(manager->coordinator_manager_->activePrefetchPinsCount(), 1u);
    manager.reset();
}

}  // namespace
}  // namespace rtp_llm::test
