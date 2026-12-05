#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"

#include <gtest/gtest.h>

namespace rtp_llm {
namespace {

std::shared_ptr<HostBlockPool> makePool(size_t usable_blocks = 1) {
    auto config = std::make_shared<HostBlockPoolConfig>();
    config->pool_type = BlockPoolType::HOST;
    config->pool_name = "lease_lifecycle";
    config->physical_block_count = usable_blocks + 1;
    auto pool = std::make_shared<HostBlockPool>(std::move(config));
    // CPU-only tests exercise the allocator and its real reference counts.
    // No CUDA registration nor device read is required to drive a creation/fence sequence.
    pool->markInitialized();
    return pool;
}

TEST(HostExecutionLeaseTest, CancellationAndTreeRemovalDoNotReleaseAnInFlightRead) {
    auto pool = makePool();
    auto a = pool->allocateLease();
    ASSERT_TRUE(a);
    const auto block = a->block();
    const auto generation = a->generation();
    pool->incTreeRef(block, BlockTreeRefType::CACHE);
    auto b = pool->acquireLease(block, generation);
    auto in_flight = pool->acquireLease(block, generation);
    ASSERT_TRUE(b);
    ASSERT_TRUE(in_flight);

    a.reset();
    EXPECT_FALSE(pool->isReclaimableCacheBlock(block));
    pool->decTreeRef(block, BlockTreeRefType::CACHE);
    b.reset();
    EXPECT_EQ(pool->treeRefCount(block), 0u);
    EXPECT_TRUE(pool->isAllocated(block));
    EXPECT_EQ(pool->availableBlocksNum(), 0u);
    EXPECT_FALSE(pool->allocateLease());

    in_flight.reset();  // The completion owner returns the lease after the fence.
    EXPECT_EQ(pool->availableBlocksNum(), 1u);
    auto replacement = pool->allocateLease();
    ASSERT_TRUE(replacement);
    EXPECT_EQ(replacement->block(), block);
    EXPECT_GT(replacement->generation(), generation);
    EXPECT_FALSE(pool->acquireLease(block, generation));
    EXPECT_EQ(pool->availableBlocksNum(), 0u);
}

TEST(HostExecutionLeaseTest, PrivateAllocationAndFailedAdmissionReturnCredit) {
    auto pool = makePool(2);
    auto first = pool->allocateLease();
    ASSERT_TRUE(first);
    EXPECT_FALSE(pool->allocateLeases(2));
    EXPECT_EQ(pool->availableBlocksNum(), 1u);
    EXPECT_EQ(pool->treeRefCount(first->block()), 0u);  // reuse_cache=0
    first.reset();

    auto reservation = pool->allocateLeases(2);
    ASSERT_TRUE(reservation);
    ASSERT_EQ(reservation->size(), 2u);
    EXPECT_FALSE(pool->allocateLease());
    reservation.reset();
    EXPECT_EQ(pool->freeBlocksNum(), 2u);
    EXPECT_EQ(pool->activeBlocksNum(), 0u);
}

TEST(HostExecutionLeaseTest, OnlyAnUnprotectedCacheRefCountsAsEvictable) {
    auto pool = makePool();
    auto request = pool->allocateLease();
    ASSERT_TRUE(request);
    const auto block = request->block();
    pool->incTreeRef(block, BlockTreeRefType::CACHE);
    pool->incTreeRef(block, BlockTreeRefType::STORE);
    request.reset();
    EXPECT_EQ(pool->availableBlocksNum(), 0u);
    EXPECT_FALSE(pool->isReclaimableCacheBlock(block));

    pool->decTreeRef(block, BlockTreeRefType::STORE);
    EXPECT_EQ(pool->availableBlocksNum(), 1u);
    EXPECT_TRUE(pool->isReclaimableCacheBlock(block));
    EXPECT_EQ(pool->freeBlocksNum(), 0u);
    pool->decTreeRef(block, BlockTreeRefType::CACHE);
    EXPECT_EQ(pool->freeBlocksNum(), 1u);
}

}  // namespace
}  // namespace rtp_llm
