#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/AlignedHostMemory.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

#include <torch/torch.h>

#include "gtest/gtest.h"

namespace rtp_llm {
namespace {

std::shared_ptr<HostBlockPoolConfig> makeConfig(size_t physical_block_count = 4,
                                                size_t payload_bytes        = 1024,
                                                size_t stride_bytes         = 4096,
                                                size_t alignment            = 4096) {
    auto config                  = std::make_shared<HostBlockPoolConfig>();
    config->pool_type            = BlockPoolType::HOST;
    config->pool_name            = "host";
    config->physical_block_count = physical_block_count;
    config->payload_bytes        = payload_bytes;
    config->stride_bytes         = stride_bytes;
    config->alignment            = alignment;
    return config;
}

}  // namespace

TEST(HostBlockPoolTest, DelegatedSlotsSkipBlockZeroAndHaveNoLocalAddress) {
    auto          config = makeConfig();
    HostBlockPool pool(config);

    pool.initDelegated();
    EXPECT_THROW(pool.blockBuffer(1), std::invalid_argument);
    EXPECT_EQ(pool.totalBlocksNum(), 3u);
    EXPECT_EQ(pool.payloadBytes(), 1024u);
    EXPECT_EQ(pool.strideBytes(), 4096u);

    // Block zero is reserved in the native ID space.
    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    EXPECT_NE(*block, 0);
}

TEST(HostBlockPoolTest, RejectsSentinelOnlyPhysicalCount) {
    EXPECT_ANY_THROW(HostBlockPool(makeConfig(/*physical_block_count=*/1)));
}

TEST(HostBlockPoolTest, RejectsBackingSizeMultiplicationOverflow) {
    const size_t  stride = std::numeric_limits<size_t>::max() / 4 + 1 + 4096;
    HostBlockPool pool(makeConfig(4, 64, stride));
    EXPECT_ANY_THROW(pool.initBacking(allocatePinnedHostRows(pool.config())));
}

TEST(HostBlockPoolTest, InitWithDontDumpKeepsBufferUsable) {
    // madvise(MADV_DONTDUMP) must not corrupt or unmap the backing.
    auto          config = makeConfig(/*physical_block_count=*/4,
                             /*payload_bytes=*/64,
                             /*stride_bytes=*/4096);
    HostBlockPool pool(config);
    ASSERT_TRUE(pool.initBacking(allocatePinnedHostRows(pool.config())));

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    auto buffer = pool.blockBuffer(*block);
    ASSERT_NE(buffer.addr, nullptr);

    std::memset(buffer.addr, 0xAB, buffer.payload_bytes);
    const auto* bytes = static_cast<const uint8_t*>(buffer.addr);
    for (size_t i = 0; i < buffer.payload_bytes; ++i) {
        EXPECT_EQ(bytes[i], 0xAB);
    }
}

TEST(HostBlockPoolTest, BlockBufferReturnsBasePlusBlockStride) {
    auto          config = makeConfig();
    HostBlockPool pool(config);
    ASSERT_TRUE(pool.initBacking(allocatePinnedHostRows(pool.config())));

    auto first = pool.malloc();
    ASSERT_TRUE(first.has_value());
    auto first_buffer = pool.blockBuffer(*first);
    EXPECT_EQ(first_buffer.block, *first);
    EXPECT_EQ(first_buffer.payload_bytes, 1024u);
    EXPECT_EQ(first_buffer.stride_bytes, 4096u);
    EXPECT_NE(first_buffer.addr, nullptr);

    auto second = pool.malloc();
    ASSERT_TRUE(second.has_value());
    auto second_buffer = pool.blockBuffer(*second);

    // addr = base_ptr + block * stride_bytes, regardless of which two distinct blocks
    // malloc() happens to hand back.
    const auto actual_diff = static_cast<uint8_t*>(second_buffer.addr) - static_cast<uint8_t*>(first_buffer.addr);
    const auto expected_diff =
        (static_cast<int64_t>(*second) - static_cast<int64_t>(*first)) * static_cast<int64_t>(4096);
    EXPECT_EQ(actual_diff, expected_diff);
}

TEST(HostBlockPoolTest, BlockBufferAcceptsValidUnallocatedBlock) {
    std::shared_ptr<HostBlockPoolConfig> config = makeConfig();
    HostBlockPool                        pool(config);
    ASSERT_TRUE(pool.initBacking(allocatePinnedHostRows(pool.config())));

    HostBlockBuffer buffer = pool.blockBuffer(1);
    EXPECT_EQ(buffer.block, 1);
    EXPECT_NE(buffer.addr, nullptr);
}

TEST(HostBlockPoolTest, BlockBufferRejectsValidBlockWithoutLocalBacking) {
    auto config              = makeConfig(4, 0, 0);
    config->allocate_storage = false;
    HostBlockPool pool(config);
    ASSERT_TRUE(pool.init());
    ASSERT_TRUE(pool.validBlock(1));
    EXPECT_THROW(pool.blockBuffer(1), std::runtime_error);
}

TEST(HostBlockPoolTest, InitAllocatesPinnedMemory) {
    auto          config = makeConfig(/*physical_block_count=*/4,
                             /*payload_bytes=*/1024,
                             /*stride_bytes=*/4096);
    HostBlockPool pool(config);

    ASSERT_TRUE(pool.initBacking(allocatePinnedHostRows(pool.config())));
    const auto tensor = torch::from_blob(pool.blockBuffer(1).addr, {1}, torch::TensorOptions().dtype(torch::kUInt8));
    EXPECT_TRUE(tensor.is_pinned());

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    auto buffer = pool.blockBuffer(*block);
    EXPECT_NE(buffer.addr, nullptr);
}

TEST(HostBlockPoolTest, HostBufferMemoryIsUsableAndDistinct) {
    auto          config = makeConfig(/*physical_block_count=*/4,
                             /*payload_bytes=*/64,
                             /*stride_bytes=*/256,
                             /*alignment=*/64);
    HostBlockPool pool(config);
    ASSERT_TRUE(pool.initBacking(allocatePinnedHostRows(pool.config())));

    auto block_a = pool.malloc();
    auto block_b = pool.malloc();
    ASSERT_TRUE(block_a.has_value());
    ASSERT_TRUE(block_b.has_value());
    ASSERT_NE(*block_a, *block_b);

    auto buffer_a = pool.blockBuffer(*block_a);
    auto buffer_b = pool.blockBuffer(*block_b);
    ASSERT_NE(buffer_a.addr, nullptr);
    ASSERT_NE(buffer_b.addr, nullptr);

    const size_t payload_bytes = buffer_a.payload_bytes;
    ASSERT_EQ(payload_bytes, buffer_b.payload_bytes);

    constexpr uint8_t kPatternA = 0xAB;
    constexpr uint8_t kPatternB = 0xCD;

    // Write a distinct byte pattern across the full payload of each block. If addr
    // were not real, writable host memory, these writes would crash or be silently
    // dropped.
    std::memset(buffer_a.addr, kPatternA, payload_bytes);
    std::memset(buffer_b.addr, kPatternB, payload_bytes);

    // Read back every byte of A: proves the write to A actually landed and that
    // writing B did not alias/clobber A's payload region.
    const auto* bytes_a = static_cast<const uint8_t*>(buffer_a.addr);
    for (size_t i = 0; i < payload_bytes; ++i) {
        ASSERT_EQ(bytes_a[i], kPatternA) << "mismatch at byte " << i << " of block A";
    }

    // Read back every byte of B: proves B's write landed independently of A.
    const auto* bytes_b = static_cast<const uint8_t*>(buffer_b.addr);
    for (size_t i = 0; i < payload_bytes; ++i) {
        ASSERT_EQ(bytes_b[i], kPatternB) << "mismatch at byte " << i << " of block B";
    }
}

TEST(HostBlockPoolTest, LastTreeRefReleasesBlock) {
    auto          config = makeConfig();
    HostBlockPool pool(config);
    pool.initDelegated();

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    EXPECT_TRUE(pool.isAllocated(*block));
    EXPECT_EQ(pool.treeRefCount(*block), 0u);

    pool.incTreeRef(*block, BlockTreeRefType::EVICT);
    EXPECT_EQ(pool.treeRefCount(*block), 1u);
    pool.decTreeRef(*block, BlockTreeRefType::EVICT);
    EXPECT_FALSE(pool.isAllocated(*block));
}

}  // namespace rtp_llm
