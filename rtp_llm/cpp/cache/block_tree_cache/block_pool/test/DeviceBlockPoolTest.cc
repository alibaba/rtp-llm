#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DeviceBlockPool.h"

#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"

// Build the device pool config from the lightweight cache-config test helpers
// (cache_config_test_utils + DeviceBlockPoolConfigHelper) rather than BlockPoolTestHelper,
// which drags in the heavy //rtp_llm/cpp/cache monolith (and its CUDA-13 prebuilt
// remote_kv_cache_manager dependency that does not link in the CUDA-12 toolchain).
#include "rtp_llm/cpp/cache/DeviceBlockPoolConfigHelper.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"

namespace rtp_llm {
namespace {

static_assert(std::is_same_v<decltype(DeviceBlockPoolConfigHelper::createConfigForGroup(
                                 std::declval<const CacheConfig&>(), std::declval<const GroupBase&>())),
                             DeviceBlockPoolConfig>);

std::shared_ptr<DeviceBlockPoolConfig> makeConfig() {
    constexpr int        kLayerNum       = 4;
    constexpr int        kBlockNum       = 10;
    constexpr size_t     kTokensPerBlock = 1;
    rtp_llm::CacheConfig cache_config    = rtp_llm::test::makeSimpleMhaCacheConfig(kLayerNum,
                                                                                kBlockNum,
                                                                                kTokensPerBlock,
                                                                                rtp_llm::TYPE_FP16,
                                                                                /*local_head_num_kv=*/1,
                                                                                /*size_per_head=*/64);
    cache_config.finalizeBlockNums(kBlockNum, rtp_llm::RuntimeConfig{});
    auto config = std::make_shared<DeviceBlockPoolConfig>(
        DeviceBlockPoolConfigHelper::createConfigForGroup(cache_config, cache_config.topology().groups().front()));
    config->pool_name                 = "device";
    config->use_device_malloc_backing = true;
    return config;
}

std::shared_ptr<DeviceBlockPoolConfig> makeMixedScaleConfig() {
    constexpr int    kBlockNum       = 8;
    constexpr size_t kTokensPerBlock = 1;

    rtp_llm::CacheConfig scaled_cfg =
        rtp_llm::test::makeSimpleMhaCacheConfig(2, kBlockNum, kTokensPerBlock, rtp_llm::TYPE_INT8, 1, 64);
    rtp_llm::CacheConfig plain_cfg =
        rtp_llm::test::makeSimpleMhaCacheConfig(3, kBlockNum, kTokensPerBlock, rtp_llm::TYPE_FP16, 1, 64);
    scaled_cfg.finalizeBlockNums(kBlockNum, rtp_llm::RuntimeConfig{});
    plain_cfg.finalizeBlockNums(kBlockNum, rtp_llm::RuntimeConfig{});

    DeviceBlockPoolConfig scaled_pool =
        DeviceBlockPoolConfigHelper::createConfigForGroup(scaled_cfg, scaled_cfg.topology().groups().front());
    DeviceBlockPoolConfig plain_pool =
        DeviceBlockPoolConfigHelper::createConfigForGroup(plain_cfg, plain_cfg.topology().groups().front());

    MemoryLayoutConfig l0    = scaled_pool.memory_layouts[0];
    MemoryLayoutConfig l1    = plain_pool.memory_layouts[0];
    l1.kv_cache_offset_bytes = l0.total_size_bytes + l1.kv_cache_offset_bytes;
    l1.kv_scale_offset_bytes = l0.total_size_bytes + l1.kv_scale_offset_bytes;

    auto config                       = std::make_shared<DeviceBlockPoolConfig>();
    config->pool_type                 = BlockPoolType::DEVICE;
    config->pool_name                 = "mixed_scale_device";
    config->physical_block_count      = l0.block_num;
    config->total_size_bytes          = l0.total_size_bytes + l1.total_size_bytes;
    config->memory_layouts            = {l0, l1};
    config->use_device_malloc_backing = true;
    return config;
}

CacheConfig makeMtpCacheConfig() {
    CacheConfig main = rtp_llm::test::makeSimpleMhaCacheConfig(
        /*layer_num=*/2, /*block_num=*/3, /*seq_size_per_block=*/1, TYPE_FP16, /*local_head_num_kv=*/1, 64);
    for (int module = 0; module < 2; ++module) {
        const auto draft = std::make_shared<CacheConfig>(rtp_llm::test::makeSimpleMhaCacheConfig(
            /*layer_num=*/1, /*block_num=*/4 + module, /*seq_size_per_block=*/1, TYPE_FP16, 1, 64));
        main.mtp_sub_configs.push_back(main.mergeMTPModule(*draft, module, main.layer_num));
    }
    main.finalizeBlockNums(/*baseline_block_num=*/3, rtp_llm::RuntimeConfig{});
    return main;
}

}  // namespace

TEST(DeviceBlockPoolTest, InitKeepsBlockZeroInvalid) {
    auto config                       = makeConfig();
    config->use_device_malloc_backing = false;
    DeviceBlockPool pool(config);

    ASSERT_TRUE(pool.init());
    EXPECT_FALSE(pool.isAllocated(0));
    EXPECT_FALSE(pool.validBlock(0));
    EXPECT_EQ(pool.totalBlocksNum(), config->physical_block_count - 1);

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    EXPECT_NE(*block, 0);
}

TEST(DeviceBlockPoolTest, SharedExtentsBorrowAndReturnStorageAfterFinalTreeReference) {
    constexpr size_t extent_bytes           = 512;
    constexpr size_t full_bytes             = 128;
    constexpr size_t extent_count           = 2;
    constexpr size_t full_blocks_per_extent = extent_bytes / full_bytes;
    auto             shared      = std::make_shared<SharedCacheExtents>(extent_count, full_blocks_per_extent);
    const auto       make_config = [&](const char* name, size_t block_bytes, bool fp8) {
        auto config                      = std::make_shared<DeviceBlockPoolConfig>();
        config->pool_name                = name;
        config->shared_extents           = shared;
        config->shared_group_block_bytes = block_bytes;
        config->blocks_per_extent        = extent_bytes / block_bytes;
        config->physical_block_count     = extent_count * config->blocks_per_extent + 1;
        config->total_size_bytes         = (extent_count + 1) * extent_bytes;
        MemoryLayoutConfig layout;
        layout.block_num                = static_cast<uint32_t>(config->physical_block_count);
        layout.layer_num                = 1;
        layout.dtype                    = fp8 ? TYPE_FP8_E4M3 : TYPE_BF16;
        layout.kv_block_stride_bytes    = 64;
        layout.kv_cache_offset_bytes    = extent_bytes - block_bytes;
        layout.kv_block_pool_size_bytes = layout.block_num * layout.kv_block_stride_bytes;
        if (fp8) {
            layout.enable_kv_scale          = true;
            layout.kv_scale_offset_bytes    = layout.kv_cache_offset_bytes + layout.kv_block_stride_bytes;
            layout.kv_scale_stride_bytes    = 16;
            layout.kv_scale_pool_size_bytes = layout.block_num * layout.kv_scale_stride_bytes;
        }
        config->memory_layouts.push_back(layout);
        return config;
    };
    DeviceBlockPool full(make_config("full", full_bytes, true));
    DeviceBlockPool linear(make_config("linear", extent_bytes, false));
    ASSERT_TRUE(full.init());
    ASSERT_TRUE(linear.init(full.backingBuffer()));
    EXPECT_EQ(full.getBaseAddress(), linear.getBaseAddress());
    EXPECT_EQ(full.allLayerCacheBase().front().stride(0), full_bytes);
    EXPECT_EQ(full.allLayerScaleCacheBase().front().stride(0), full_bytes / sizeof(float));
    EXPECT_EQ(linear.allLayerCacheBase().front().stride(0), extent_bytes / 2);

    const auto full_pages = full.malloc(full_blocks_per_extent);
    ASSERT_TRUE(full_pages);
    EXPECT_EQ(*full_pages, (BlockIdList{1, 2, 3, 4}));
    full.incRef(*full_pages);
    full.incTreeRef(1, BlockTreeRefType::CACHE);
    const auto live_ssm = linear.malloc();
    ASSERT_EQ(live_ssm, 2);
    linear.incRef(*live_ssm);
    EXPECT_FALSE(linear.malloc());
    EXPECT_EQ(full.freeBlocksNum(), 0);
    EXPECT_EQ(linear.convertIndexToBuffer(0, *live_ssm).front().size_bytes, 64);
    EXPECT_EQ(full.convertIndexToBuffer(0, 1).back().size_bytes, 16);

    full.decRef(*full_pages);
    EXPECT_EQ(full.freeBlocksNum(), full_blocks_per_extent - 1);
    EXPECT_FALSE(linear.malloc());
    const void* released_address = full.convertIndexToAddr(0, 1).kv_addr;
    full.decTreeRef(1, BlockTreeRefType::CACHE);
    const auto reclaimed_ssm = linear.malloc();
    ASSERT_EQ(reclaimed_ssm, 1);
    linear.incRef(*reclaimed_ssm);
    EXPECT_EQ(linear.convertIndexToAddr(0, *reclaimed_ssm).kv_addr, released_address);
    EXPECT_EQ(full.freeBlocksNum(), 0);

    linear.decRef(BlockIdList{*live_ssm, *reclaimed_ssm});
    EXPECT_EQ(full.freeBlocksNum(), extent_count * full_blocks_per_extent);
    EXPECT_EQ(linear.freeBlocksNum(), extent_count);
}

TEST(DeviceBlockPoolTest, ConstructorRejectsInvalidConfigMatrix) {
    std::shared_ptr<const DeviceBlockPoolConfig> null_config;
    EXPECT_ANY_THROW(static_cast<void>(DeviceBlockPool(null_config)));

    {
        auto config       = makeConfig();
        config->pool_type = BlockPoolType::HOST;
        EXPECT_ANY_THROW(static_cast<void>(DeviceBlockPool(config)));
    }
    {
        auto config = makeConfig();
        config->memory_layouts.clear();
        EXPECT_ANY_THROW(static_cast<void>(DeviceBlockPool(config)));
    }
    {
        auto config = makeConfig();
        config->memory_layouts.push_back(config->memory_layouts.front());
        --config->memory_layouts.back().block_num;
        EXPECT_ANY_THROW(static_cast<void>(DeviceBlockPool(config)));
    }
    {
        auto config                              = makeConfig();
        config->memory_layouts.front().layer_num = 0;
        EXPECT_ANY_THROW(static_cast<void>(DeviceBlockPool(config)));
    }
    {
        auto config                                             = makeConfig();
        config->memory_layouts.front().kv_block_pool_size_bytes = 0;
        EXPECT_ANY_THROW(static_cast<void>(DeviceBlockPool(config)));
    }
    {
        auto config = makeConfig();
        ++config->physical_block_count;
        EXPECT_ANY_THROW(static_cast<void>(DeviceBlockPool(config)));
    }
    {
        auto config                                             = makeConfig();
        config->physical_block_count                            = 1;
        config->memory_layouts.front().block_num                = 1;
        config->memory_layouts.front().total_size_bytes         = config->memory_layouts.front().kv_block_stride_bytes;
        config->memory_layouts.front().kv_block_pool_size_bytes = config->memory_layouts.front().kv_block_stride_bytes;
        EXPECT_ANY_THROW(static_cast<void>(DeviceBlockPool(config)));
    }
}

TEST(DeviceBlockPoolTest, MultiLayoutMtpConfigUsesMainBlockCountAndGlobalLayerMapping) {
    CacheConfig cache_config = makeMtpCacheConfig();
    ASSERT_EQ(cache_config.group("default").block_num, 3u);
    ASSERT_EQ(cache_config.mtp_sub_configs.size(), 2u);
    ASSERT_EQ(cache_config.mtp_sub_configs[0]->group("default").block_num, 3u);
    ASSERT_EQ(cache_config.mtp_sub_configs[1]->group("default").block_num, 3u);

    auto config = std::make_shared<DeviceBlockPoolConfig>(
        DeviceBlockPoolConfigHelper::createConfigForGroup(cache_config, cache_config.topology().groups().front()));
    config->use_device_malloc_backing = true;
    ASSERT_EQ(config->physical_block_count, 3u);
    ASSERT_EQ(config->memory_layouts.size(), 3u);
    EXPECT_EQ(config->memory_layouts[0].layer_num, 2u);
    EXPECT_EQ(config->memory_layouts[1].layer_num, 1u);
    EXPECT_EQ(config->memory_layouts[2].layer_num, 1u);
    for (const auto& layout : config->memory_layouts) {
        EXPECT_EQ(layout.block_num, 3u);
    }

    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());
    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());

    const auto main_addr = pool.convertIndexToAddr(/*global_layer_id=*/0, *block);
    const auto mtp1_addr = pool.convertIndexToAddr(/*global_layer_id=*/2, *block);
    const auto mtp2_addr = pool.convertIndexToAddr(/*global_layer_id=*/3, *block);
    ASSERT_NE(main_addr.kv_addr, nullptr);
    ASSERT_NE(mtp1_addr.kv_addr, nullptr);
    ASSERT_NE(mtp2_addr.kv_addr, nullptr);
    EXPECT_NE(main_addr.kv_addr, mtp1_addr.kv_addr);
    EXPECT_NE(mtp1_addr.kv_addr, mtp2_addr.kv_addr);
}

TEST(DeviceBlockPoolTest, ConvertIndexToBufferReturnsBlockInfo) {
    auto            config = makeConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    EXPECT_NE(*block, 0);

    auto buffers = pool.convertIndexToBuffer(0, *block);
    ASSERT_FALSE(buffers.empty());
    for (const auto& buffer : buffers) {
        EXPECT_NE(buffer.addr, nullptr);
        EXPECT_GT(buffer.size_bytes, 0u);
    }
}

TEST(DeviceBlockPoolTest, PartitionedConvertIndexToBufferReturnsBlockInfo) {
    auto            config = makeConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());

    auto buffers = pool.convertIndexToBuffer(0, *block, 1, 0);
    ASSERT_FALSE(buffers.empty());
    for (const auto& buffer : buffers) {
        EXPECT_NE(buffer.addr, nullptr);
        EXPECT_GT(buffer.size_bytes, 0u);
    }
}

TEST(DeviceBlockPoolTest, InvalidLayerAndBlockDoNotCorruptPoolState) {
    auto            config = makeConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    pool.incRef(*block);
    const size_t free_before = pool.freeBlocksNum();
    const auto   refs_before = pool.refCount(*block);

    EXPECT_ANY_THROW(pool.convertIndexToBuffer(static_cast<int>(config->memory_layouts.front().layer_num), *block));
    EXPECT_ANY_THROW(pool.convertIndexToAddr(/*layer_id=*/0, static_cast<BlockIdxType>(config->physical_block_count)));

    EXPECT_TRUE(pool.isAllocated(*block));
    EXPECT_EQ(pool.refCount(*block), refs_before);
    EXPECT_EQ(pool.freeBlocksNum(), free_before);
    pool.decRef(*block);
}

TEST(DeviceBlockPoolTest, LifecycleStartsAllocatedBlockWithZeroRefCount) {
    auto            config = makeConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    EXPECT_TRUE(pool.isAllocated(*block));
    EXPECT_EQ(pool.refCount(*block), 0u);

    pool.incRef(*block);
    pool.decRef(*block);
    EXPECT_FALSE(pool.isAllocated(*block));
}

TEST(DeviceBlockPoolTest, LifecycleUsesIBlockPoolSemantics) {
    auto            config = makeConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    EXPECT_TRUE(pool.isAllocated(*block));
    EXPECT_EQ(pool.refCount(*block), 0u);

    pool.incRef(*block);
    EXPECT_EQ(pool.refCount(*block), 1u);
    pool.decRef(*block);
    EXPECT_FALSE(pool.isAllocated(*block));
}

TEST(DeviceBlockPoolTest, RequestAndCacheRefsUpdateAvailableIndependently) {
    auto            config = makeConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    const size_t total_blocks = pool.totalBlocksNum();
    EXPECT_EQ(pool.availableBlocksNum(), total_blocks - 1);

    pool.incTreeRef(*block, BlockTreeRefType::CACHE);
    EXPECT_EQ(pool.availableBlocksNum(), total_blocks);

    pool.incRef(*block);
    EXPECT_EQ(pool.refCount(*block), 2u);
    EXPECT_EQ(pool.treeRefCount(*block), 1u);
    EXPECT_EQ(pool.referencedBlocksNum(), 1u);
    EXPECT_EQ(pool.availableBlocksNum(), total_blocks - 1);

    pool.decRef(*block);
    EXPECT_TRUE(pool.isAllocated(*block));
    EXPECT_EQ(pool.refCount(*block), 1u);
    EXPECT_EQ(pool.availableBlocksNum(), total_blocks);

    pool.decTreeRef(*block, BlockTreeRefType::CACHE);
    EXPECT_FALSE(pool.isAllocated(*block));
    EXPECT_EQ(pool.availableBlocksNum(), total_blocks);
}

TEST(DeviceBlockPoolTest, ActiveBlocksIncludeRequestAndTreeOperationRefs) {
    std::shared_ptr<const DeviceBlockPoolConfig> config = makeConfig();
    DeviceBlockPool                              pool(config);
    ASSERT_TRUE(pool.init());

    std::optional<BlockIdxType> block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    size_t active_blocks = 0;

    pool.incTreeRef(*block, BlockTreeRefType::CACHE);
    active_blocks = pool.activeBlocksNum();
    EXPECT_EQ(active_blocks, 0u);

    pool.incRef(*block);
    pool.incTreeRef(*block, BlockTreeRefType::LOAD);
    active_blocks = pool.activeBlocksNum();
    EXPECT_EQ(active_blocks, 1u);

    pool.decRef(*block);
    active_blocks = pool.activeBlocksNum();
    EXPECT_EQ(active_blocks, 1u);

    pool.decTreeRef(*block, BlockTreeRefType::LOAD);
    active_blocks = pool.activeBlocksNum();
    EXPECT_EQ(active_blocks, 0u);

    pool.decTreeRef(*block, BlockTreeRefType::CACHE);
}

TEST(DeviceBlockPoolTest, ExplicitReleaseCannotConsumeTreeUmbrella) {
    auto            config = makeConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    pool.incTreeRef(*block, BlockTreeRefType::LOAD);

    EXPECT_ANY_THROW(pool.decRef(*block));

    EXPECT_TRUE(pool.isAllocated(*block));
    EXPECT_EQ(pool.refCount(*block), 1u);
    EXPECT_EQ(pool.treeRefCount(*block), 1u);
    pool.decTreeRef(*block, BlockTreeRefType::LOAD);
}

TEST(DeviceBlockPoolTest, BatchIncRefRejectsInvalidTailWithoutMutatingPrefix) {
    auto            config = makeConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    const BlockIdxType unallocated_block = *block + 1;

    EXPECT_ANY_THROW(pool.incRef(BlockIdList{*block, unallocated_block}));

    EXPECT_EQ(pool.refCount(*block), 0u);
    EXPECT_EQ(pool.referencedBlocksNum(), 0u);
    pool.incRef(*block);
    pool.decRef(*block);
}

TEST(DeviceBlockPoolTest, BatchDecRefRejectsUnheldTailWithoutMutatingPrefix) {
    auto            config = makeConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    auto blocks = pool.malloc(2);
    ASSERT_TRUE(blocks.has_value());
    pool.incRef(blocks->front());

    EXPECT_ANY_THROW(pool.decRef(*blocks));

    EXPECT_EQ(pool.refCount(blocks->front()), 1u);
    EXPECT_EQ(pool.referencedBlocksNum(), 1u);
    pool.decRef(blocks->front());
    pool.incRef(blocks->back());
    pool.decRef(blocks->back());
}

TEST(DeviceBlockPoolTest, ExposesAllocatorFacingLayerTensorsAndBuffers) {
    auto            config = makeConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    auto cache_tensors = pool.allLayerCacheBase();
    ASSERT_FALSE(cache_tensors.empty());
    EXPECT_TRUE(cache_tensors[0].defined());

    auto block = pool.malloc();
    ASSERT_TRUE(block.has_value());
    auto addr = pool.convertIndexToAddr(/*layer_id=*/0, *block);
    EXPECT_NE(addr.kv_addr, nullptr);

    auto infos = pool.convertIndexToBuffer(/*layer_id=*/0, *block);
    ASSERT_FALSE(infos.empty());
    EXPECT_NE(infos[0].addr, nullptr);
    EXPECT_GT(infos[0].size_bytes, 0u);
    EXPECT_TRUE(infos[0].is_cuda);
}

TEST(DeviceBlockPoolTest, RegUserMrWithoutCacheStoreIsNoOp) {
    auto            config = makeConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    // No cache store wired: MR registration must be a no-op, not a crash.
    pool.regUserMr(/*model_id=*/0, /*cache_store=*/nullptr);
    EXPECT_EQ(pool.getMrCostTimeMs(), 0);

    // Idempotent / safe to call again and to deregister when nothing was registered.
    pool.regUserMr(/*model_id=*/0, /*cache_store=*/nullptr);
    pool.deregUserMr();
    EXPECT_EQ(pool.getMrCostTimeMs(), 0);
}

TEST(DeviceBlockPoolTest, AllLayerScaleCacheBaseStaysAlignedWithPartialScale) {
    auto            config = makeMixedScaleConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    const auto kv_bases    = pool.allLayerCacheBase();
    const auto scale_bases = pool.allLayerScaleCacheBase();

    ASSERT_EQ(kv_bases.size(), 5u);
    ASSERT_EQ(scale_bases.size(), 5u);

    for (const auto& kv : kv_bases) {
        EXPECT_TRUE(kv.defined());
        EXPECT_GT(kv.numel(), 0);
    }

    EXPECT_TRUE(scale_bases[0].defined());
    EXPECT_GT(scale_bases[0].numel(), 0);
    EXPECT_TRUE(scale_bases[1].defined());
    EXPECT_GT(scale_bases[1].numel(), 0);
    EXPECT_FALSE(scale_bases[2].defined() && scale_bases[2].numel() > 0);
    EXPECT_FALSE(scale_bases[3].defined() && scale_bases[3].numel() > 0);
    EXPECT_FALSE(scale_bases[4].defined() && scale_bases[4].numel() > 0);
}

TEST(DeviceBlockPoolTest, MallocAllocatesLowestBlockFirst) {
    auto            config = makeConfig();
    DeviceBlockPool pool(config);
    ASSERT_TRUE(pool.init());

    auto b1 = pool.malloc();
    auto b2 = pool.malloc();
    auto b3 = pool.malloc();
    ASSERT_TRUE(b1.has_value() && b2.has_value() && b3.has_value());
    EXPECT_EQ(*b1, 1);
    EXPECT_EQ(*b2, 2);
    EXPECT_EQ(*b3, 3);
}

}  // namespace rtp_llm
