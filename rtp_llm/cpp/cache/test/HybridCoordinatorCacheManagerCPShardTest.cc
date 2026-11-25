// CP-shard (Stage 5, Plan A) UTs for CoordinatorCacheManager.
//
// These exercise the cp_slot_mapper plumbing in initMallocForCommonLen,
// incrMalloc, insertIntoCache, and getNeedBlocks. The shape of the tests
// piggybacks on the helpers in HybridTypeCoordinatorCacheManagerTest.cc but
// keeps the configuration self-contained so the two files build cleanly
// alongside each other.

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <vector>

#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/test/BlockPoolTestHelper.h"
#include "rtp_llm/cpp/cache/test/BlockTreeCacheAllocatorTestHelper.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"

namespace rtp_llm {
namespace test {

using TestHybridTypeCoordinatorCacheManager = BlockTreeCacheTestAllocator<CoordinatorCacheManager>;

namespace {

class CPRecordingBackend: public StorageBackend {
public:
    ~CPRecordingBackend() override { shutdown(); }
    std::vector<StorageRequest> writes;

protected:
    bool initImpl() override { return true; }
    StorageMatchResult matchImpl(const StorageRequest& request) override {
        return {request.local_matched_blocks_num, nullptr};
    }
    void readImpl(const StorageRequest&, const std::shared_ptr<StorageBackendMatchMeta>&) override {}
    void writeImpl(const StorageRequest& request) override {
        std::lock_guard<std::mutex> lock(mutex_);
        writes.push_back(request);
    }

private:
    std::mutex mutex_;
};

// Two-group hybrid with rank-local FULL pages and unsharded LINEAR state.
CacheConfig makeCPHybridConfig() {
    CacheConfig config;
    config.dtype              = rtp_llm::DataType::TYPE_FP16;
    config.layer_num          = 4;
    config.seq_size_per_block = 4;
    config.reuse_cache_tail_blocks = 2;

    auto linear_spec = makeResolvedLinearSpec(config.dtype,
                                              1,
                                              1,
                                              1,
                                              1,
                                              2,
                                              static_cast<uint32_t>(config.seq_size_per_block),
                                              config.dtype,
                                              config.dtype,
                                              "linear");
    auto full_spec = makeResolvedMhaSpec(config.dtype, 1, 1, static_cast<uint32_t>(config.seq_size_per_block), "full");
    full_spec->kernel_seq_size_per_block = 2;

    config.fromGroupedSpecs(
        {linear_spec, full_spec}, {{0, 1}, {2, 3}}, {CacheGroupType::LINEAR, CacheGroupType::FULL}, {"linear", "full"});

    config.finalizeBlockNums(32, RuntimeConfig{});  // headroom for cp_size=2 expansion
    return config;
}

CompleteTokenIdsPtr makeTokens(int batch_size, int seq_length, int seq_size_per_block) {
    auto  tokens = std::make_shared<CompleteTokenIds>(batch_size, batch_size, seq_length + 64, seq_size_per_block);
    auto  ids    = torch::empty({(int64_t)seq_length}, torch::kInt32);
    auto* p      = ids.data_ptr<int32_t>();
    for (int i = 0; i < seq_length; ++i) {
        p[i] = i + 1;
    }
    auto gen             = std::make_shared<GenerateInput>();
    gen->input_ids       = ids;
    gen->generate_config = std::make_shared<GenerateConfig>();
    tokens->init(gen);
    return tokens;
}

BatchKVCacheResourcePtr makeBatchRes(int batch_size, const CacheConfig& config, CacheKeysType keys) {
    auto res = std::make_shared<BatchKVCacheResource>();
    res->resetBatchSize(batch_size);
    res->initGroups(config.topologyPtr());
    for (int b = 0; b < batch_size; ++b) {
        res->setBatchCacheKeys(b, keys);
    }
    return res;
}

}  // namespace

class HybridCoordinatorCacheManagerCPShardTest: public ::testing::Test {
protected:
    void SetUp() override {
        rtp_llm::initLogger();
        createDevice();
    }
};

TEST_F(HybridCoordinatorCacheManagerCPShardTest, BorrowedPrefillAllocatesEffectiveLastOneThroughFive) {
    for (int n = 1; n <= 5; ++n) {
        for (int tail : {0, 1}) {
            auto config = makeCPHybridConfig();
            config.reuse_cache_tail_blocks = n;
            auto groups = config.topology().groups();
            for (auto& group : groups) {
                group.policy.prefill_borrow_tail = group.policy.group_type == CacheGroupType::LINEAR;
            }
            config.setTopology(std::move(groups), config.topology().layers());
            auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
            ASSERT_TRUE(allocator->init());
            allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));
            const int length = 12 * 8 + tail;
            auto tokens = makeTokens(1, length, 4);
            auto resource = makeBatchRes(1, config, {});
            MallocInfo info{resource, tokens};
            info.reuse_cache = true;
            info.enable_cache_lookup = false;
            info.enable_remove_skipped_blocks = false;
            info.max_chunk_tokens = 16;
            info.linear_prefill_prompt_tokens = length;
            EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(
                          resource, length, length, 0, 0, true, 1, LinearCachePolicy::KEEP_HISTORY, {}, length),
                      (length + 7) / 8 + n + tail);
            const auto pool = allocator->groupBlockPools()[config.topology().groupIdForTag("linear")];
            const auto free_before = pool->freeBlocksNum();
            ASSERT_TRUE(allocator->malloc(info).success) << "N=" << n << " tail=" << tail;
            const auto& ids = resource->cacheResource(0).blockIds("linear");
            ASSERT_NE(ids.linearPrefillPlan(), nullptr);
            EXPECT_EQ(std::count_if(ids.blocks().begin(), ids.blocks().end(), [](auto id) { return id > 0; }),
                      n + tail);
            for (int checkpoint = 1; checkpoint <= 12; ++checkpoint) {
                const auto position = checkpoint * 2 - 1;
                EXPECT_EQ(ids.blocks()[position] > 0, checkpoint > 12 - n);
            }
            EXPECT_EQ(allocator->getNeedBlocks(info), 0);
            EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(
                          resource, length, length, 0, 0, true, 1, LinearCachePolicy::KEEP_HISTORY, {}, length), 0);
            allocator->free({resource, tokens});
            EXPECT_EQ(pool->freeBlocksNum(), free_before);
        }
    }
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, BorrowedPrefillLoadFallbackReplansAtomically) {
    auto config = makeCPHybridConfig();
    config.reuse_cache_tail_blocks = 5;
    auto groups = config.topology().groups();
    for (auto& group : groups) {
        group.policy.prefill_borrow_tail = group.policy.group_type == CacheGroupType::LINEAR;
    }
    config.setTopology(std::move(groups), config.topology().layers());
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));
    const int length = 13 * 8 + 1;
    auto tokens = makeTokens(1, length, 4);
    auto resource = makeBatchRes(1, config, {});
    MallocInfo info{resource, tokens};
    info.enable_cache_lookup = false;
    info.enable_remove_skipped_blocks = false;
    info.linear_prefill_prompt_tokens = length;
    ASSERT_TRUE(allocator->malloc(info).success);
    auto& ids = resource->mutableBlockIds(0, "linear");
    const auto pool = allocator->groupBlockPools()[config.topology().groupIdForTag("linear")];

    // Reproduce the ownership shape of a C10 hit with an uncomputed C9 hole.
    const size_t missing = 9 * 2 - 1;
    pool->decRef(ids.blocks()[missing]);
    ids.setAt(missing, NULL_BLOCK_IDX);
    ids.setLinearPrefillPlan(std::make_shared<LinearPrefillPlan>(length, 4, 8, 5, 10 * 8));
    const auto before = ids.blocks();
    const auto held = pool->malloc(pool->freeBlocksNum());
    ASSERT_TRUE(held.has_value());
    pool->incRef(*held);
    EXPECT_FALSE(allocator->detachSharedBlocksForRecompute(resource, 0));
    EXPECT_EQ(ids.blocks(), before);
    EXPECT_EQ(ids.linearPrefillPlan()->reusedTokens(), 80);
    pool->decRef(*held);

    ASSERT_TRUE(allocator->detachSharedBlocksForRecompute(resource, 0));
    EXPECT_GT(ids.blocks()[missing], 0);
    EXPECT_EQ(ids.linearPrefillPlan()->reusedTokens(), 0);
    EXPECT_EQ(std::count_if(ids.blocks().begin(), ids.blocks().end(), [](auto id) { return id > 0; }), 6);
    EXPECT_FALSE(ids.canPublishLinearPrefillBlock(missing));
    allocator->free({resource, tokens});
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, LocalDecodeFallbackPreservesPromptCheckpointsAndRollsOtherStates) {
    for (int n = 1; n <= 5; ++n) {
        auto config = makeCPHybridConfig();
        config.reuse_cache_tail_blocks = n;
        auto groups = config.topology().groups();
        for (auto& group : groups) {
            group.policy.prefill_borrow_tail = group.policy.group_type == CacheGroupType::LINEAR;
        }
        config.setTopology(std::move(groups), config.topology().layers());
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
        ASSERT_TRUE(allocator->init());
        allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));
        const int length = 12 * 8;
        auto tokens = makeTokens(1, length, 4);
        auto resource = makeBatchRes(1, config, {});
        MallocInfo info{resource, tokens};
        info.enable_cache_lookup = false;
        info.enable_remove_skipped_blocks = false;
        info.linear_prefill_prompt_tokens = length;
        ASSERT_TRUE(allocator->malloc(info).success);
        const auto group_index = config.topology().groupIdForTag("linear");
        const auto group = allocator->cacheGroups()[group_index];
        auto& ids = resource->mutableBlockIds(0, "linear");
        ids.advanceLinearPrefillChunk(length);
        ids.completeLinearPrefillChunk(0, length);
        const auto original = ids.blocks();
        for (int generated_pages = 1; generated_pages <= 40; ++generated_pages) {
            ASSERT_TRUE(group->mallocForDecode(ids, length + generated_pages * 4, true));
            group->removeSkippedBlocks(ids, true);
            EXPECT_LE(std::count_if(ids.blocks().begin(), ids.blocks().end(), [](auto id) { return id > 0; }), n + 2);
            for (const auto position : ids.linearPrefillPlan()->checkpointPositions()) {
                EXPECT_EQ(ids.blocks()[position], original[position]);
            }
        }
        allocator->free({resource, tokens});
    }
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, PrefillNeedBlocksUsesEachGroupsReuseLength) {
    auto config                    = makeCPHybridConfig();
    config.reuse_cache_tail_blocks = 3;
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));
    auto       resource    = makeBatchRes(1, config, {});
    const auto& pools       = allocator->groupBlockPools();
    const auto& topology    = config.topology();
    const auto& linear_pool = pools[topology.groupIdForTag("linear")];
    const auto& full_pool   = pools[topology.groupIdForTag("full")];
    const auto linear      = linear_pool->malloc(1).value();
    const auto full        = full_pool->malloc(2).value();
    linear_pool->incRef(linear);
    full_pool->incRef(full);
    resource->mutableBlockIds(0, "linear").assign({NULL_BLOCK_IDX, NULL_BLOCK_IDX, NULL_BLOCK_IDX, linear[0]});
    resource->mutableBlockIds(0, "full").assign(full);
    auto       tokens = makeTokens(1, 24, 4);
    MallocInfo info{resource, tokens};
    EXPECT_EQ(allocator->getNeedBlocks(info), 3);  // Two Linear tails and one rank-local Full block.
    allocator->free({resource, tokens});
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, RecomputeDetachesSuffixUsingGroupCPMapping) {
    const auto config    = makeCPHybridConfig();
    auto       allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));
    const auto& pools        = allocator->groupBlockPools();
    const auto& topology     = config.topology();
    const auto& linear_pool  = pools[topology.groupIdForTag("linear")];
    const auto& pool         = pools[topology.groupIdForTag("full")];
    auto       resource      = makeBatchRes(1, config, {100, 101, 102, 103});
    auto       linear_blocks = linear_pool->malloc(2);
    ASSERT_TRUE(linear_blocks.has_value());
    linear_pool->incRef(*linear_blocks);
    linear_pool->incTreeRef(*linear_blocks, BlockTreeRefType::CACHE);
    auto blocks = pool->malloc(2);
    ASSERT_TRUE(blocks.has_value());
    pool->incRef(*blocks);
    pool->incTreeRef(*blocks, BlockTreeRefType::CACHE);
    // An eight-token ready prefix occupies two LINEAR slots but one CP FULL slot.
    resource->mutableBlockIds(0, "linear")
        .assign({NULL_BLOCK_IDX, (*linear_blocks)[0], NULL_BLOCK_IDX, (*linear_blocks)[1]});
    resource->mutableBlockIds(0, "full").assign({(*blocks)[0], (*blocks)[1]});

    // Exhaust FULL capacity after LINEAR replacements have been reserved.
    auto held_blocks = pool->malloc(pool->freeBlocksNum());
    ASSERT_TRUE(held_blocks.has_value());
    pool->incRef(*held_blocks);
    EXPECT_FALSE(allocator->detachSharedBlocksForRecompute(resource, /*reuse_length=*/8));
    EXPECT_EQ(resource->blocks(0, "linear")[3], (*linear_blocks)[1]);
    EXPECT_EQ(resource->blocks(0, "full")[1], (*blocks)[1]);
    EXPECT_EQ(linear_pool->refCount((*linear_blocks)[1]), 2u);
    EXPECT_EQ(pool->refCount((*blocks)[1]), 2u);
    EXPECT_EQ(pool->freeBlocksNum(), 0u);
    pool->decRef(*held_blocks);

    ASSERT_TRUE(allocator->detachSharedBlocksForRecompute(resource, /*reuse_length=*/8));
    EXPECT_EQ(resource->blocks(0, "linear")[0], NULL_BLOCK_IDX);
    EXPECT_EQ(resource->blocks(0, "linear")[1], (*linear_blocks)[0]);
    EXPECT_EQ(resource->blocks(0, "linear")[2], NULL_BLOCK_IDX);
    EXPECT_NE(resource->blocks(0, "linear")[3], (*linear_blocks)[1]);
    EXPECT_EQ(resource->blocks(0, "full")[0], (*blocks)[0]);
    EXPECT_NE(resource->blocks(0, "full")[1], (*blocks)[1]);
    const auto& full_ids = resource->mutableBlockIds(0, "full");
    EXPECT_EQ(full_ids.kernelBlocks()[2], full_ids.blocks()[1] * 2);
    EXPECT_EQ(full_ids.kernelBlocks()[3], full_ids.blocks()[1] * 2 + 1);
    EXPECT_EQ(linear_pool->refCount((*linear_blocks)[1]), 1u);
    EXPECT_EQ(pool->refCount((*blocks)[1]), 1u);
    allocator->free({resource, makeTokens(1, 16, 4)});
    pool->decTreeRef(*blocks, BlockTreeRefType::CACHE);
    linear_pool->decTreeRef(*linear_blocks, BlockTreeRefType::CACHE);
    EXPECT_EQ(linear_pool->freeBlocksNum(), linear_pool->totalBlocksNum());
    EXPECT_EQ(pool->freeBlocksNum(), pool->totalBlocksNum());
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, WritebackUsesCanonicalKeysAndGroupLocalPositions) {
    for (int cp_size : {2, 4}) {
        for (int cp_rank = 0; cp_rank < cp_size; ++cp_rank) {
            SCOPED_TRACE(::testing::Message() << "cp_size=" << cp_size << " rank=" << cp_rank);
            auto config    = makeCPHybridConfig();
            auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
            ASSERT_TRUE(allocator->init());
            auto mapper = std::make_shared<CPSlotMapper>(cp_rank, cp_size, config.seq_size_per_block);
            allocator->setCPSlotMapper(mapper);
            CacheKeysType keys;
            for (int position = 0; position < 3 * cp_size; ++position) {
                keys.push_back(100 + position);
            }
            const CacheKeysType               prefix(keys.begin(), keys.begin() + cp_size);
            KVCacheResourcePtr                resource;
            std::shared_ptr<LoadAsyncContext> load;
            size_t                            start = 0;
            ASSERT_TRUE(allocator->admitWriteBackDecodeCache(prefix, 0, resource, start, load).ok());
            ASSERT_TRUE(allocator->commitWriteBackDecodeCache(*resource, start, currentTimeMs() + 5000).ok());
            resource.reset();

            const auto error = allocator->admitWriteBackDecodeCache(keys, cp_size + 1, resource, start, load);
            ASSERT_TRUE(error.ok()) << error.ToString();
            EXPECT_EQ(start, cp_size);
            EXPECT_EQ(resource->cacheKeys(), keys);
            EXPECT_FALSE(resource->cacheKeysAreCpCanonical());
            ASSERT_EQ(resource->blocks("linear").size(), keys.size());
            ASSERT_EQ(resource->blocks("full").size(), 3u);
            EXPECT_GT(resource->blocks("linear")[cp_size - 1], 0);
            EXPECT_TRUE(isNullBlockIdx(resource->blocks("linear")[2 * cp_size - 1]));
            EXPECT_GT(resource->blocks("linear").back(), 0);
            ASSERT_TRUE(allocator->commitWriteBackDecodeCache(*resource, start, currentTimeMs() + 5000).ok());
            resource.reset();
            const auto cache = allocator->blockTreeCacheOwner();
            auto       match = cache->match(mapper->canonicalCacheKeys(keys));
            EXPECT_EQ(match.matched_device_blocks, 3u);
            block_tree_cache_test::releaseRequestRefsForTest(*cache, match.matched_device_resources);
        }
    }
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, WritebackRejectsIncompleteCanonicalUnitWithoutAllocating) {
    auto config    = makeCPHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, config.seq_size_per_block));
    const auto                        free_before = allocator->freeBlocksNum();
    KVCacheResourcePtr                resource;
    std::shared_ptr<LoadAsyncContext> load;
    size_t                            start = 99;
    EXPECT_TRUE(allocator->admitWriteBackDecodeCache({1, 2, 3}, 0, resource, start, load).hasError());
    EXPECT_EQ(resource, nullptr);
    EXPECT_EQ(start, 0u);
    EXPECT_EQ(allocator->freeBlocksNum(), free_before);
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, WritebackCompactSwaAllocatesOnlyTransferredLocalTail) {
    auto config    = makeFullSwaLinearCacheConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    auto mapper = std::make_shared<CPSlotMapper>(0, 2, config.seq_size_per_block);
    allocator->setCPSlotMapper(mapper);
    const CacheKeysType               keys{11, 22, 33, 44, 55, 66, 77, 88};
    KVCacheResourcePtr                resource;
    std::shared_ptr<LoadAsyncContext> load;
    size_t                            start = 0;
    const auto                        error = allocator->admitWriteBackDecodeCache(keys, 0, resource, start, load);
    ASSERT_TRUE(error.ok()) << error.ToString();
    ASSERT_EQ(resource->blocks("full").size(), 4u);
    ASSERT_EQ(resource->blocks("swa").size(), 4u);
    ASSERT_EQ(resource->blocks("linear").size(), 8u);
    EXPECT_TRUE(isNullBlockIdx(resource->blocks("swa")[0]));
    EXPECT_TRUE(isNullBlockIdx(resource->blocks("swa")[1]));
    EXPECT_GT(resource->blocks("swa")[2], 0);
    EXPECT_GT(resource->blocks("swa")[3], 0);
    EXPECT_TRUE(isNullBlockIdx(resource->blocks("linear")[5]));
    EXPECT_GT(resource->blocks("linear")[7], 0);
    ASSERT_TRUE(allocator->commitWriteBackDecodeCache(*resource, start, currentTimeMs() + 5000).ok());
    resource.reset();
    const auto cache = allocator->blockTreeCacheOwner();
    auto       match = cache->match(mapper->canonicalCacheKeys(keys));
    EXPECT_EQ(match.matched_device_blocks, 4u);
    block_tree_cache_test::releaseRequestRefsForTest(*cache, match.matched_device_resources);
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, ConnectorRefPreservesKeysAndDifferentGroupLayouts) {
    for (bool aligned : {true, false}) {
        SCOPED_TRACE(::testing::Message() << "aligned=" << aligned);
        auto config = makeCPHybridConfig();
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::HOST);
        ASSERT_TRUE(allocator->init());
        allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));
        ASSERT_EQ(allocator->groupBlockPools().size(), 2u);
        auto linear_pool = allocator->groupBlockPools()[0];
        auto full_pool = allocator->groupBlockPools()[1];
        const auto free_before = allocator->freeBlocksNum();
        auto linear_ids = linear_pool->malloc(1).value();
        auto full_ids = full_pool->malloc(2).value();
        linear_pool->incRef(linear_ids);
        full_pool->incRef(full_ids);

        KVCacheResource resource;
        resource.initGroups(config.topologyPtr());
        resource.cacheKeys() = {100, 101, 102, 103};
        resource.rebuildLinearBlockDependencies();
        resource.setLastBlockAligned(aligned);
        resource.setDeviceReuseBlockNum(1);
        const BlockIndicesType linear_blocks{NULL_BLOCK_IDX, linear_ids[0], NULL_BLOCK_IDX, NULL_BLOCK_IDX};
        const BlockIndicesType full_blocks = full_ids;
        resource.mutableBlockIds(resource.groupTags().at(0)).assign(linear_blocks);
        resource.mutableBlockIds(resource.groupTags().at(1)).assign(full_blocks);

        auto ref = allocator->incrKVCacheRef(resource, resource.cacheKeys(), true);
        ASSERT_NE(ref, nullptr);
        EXPECT_EQ(ref->cacheKeys(), resource.cacheKeys());
        EXPECT_EQ(ref->blocks(ref->groupTags().at(0)), linear_blocks);
        EXPECT_EQ(ref->blocks(ref->groupTags().at(1)), full_blocks);
        EXPECT_EQ(ref->lastBlockAligned(), aligned);
        EXPECT_EQ(ref->reuseBlockNum(), resource.reuseBlockNum());
        EXPECT_EQ(ref->blockDependencies().size(), resource.blockDependencies().size());
        EXPECT_EQ(linear_pool->refCount(linear_ids[0]), 2u);
        for (auto block : full_ids) {
            EXPECT_EQ(full_pool->refCount(block), 2u);
        }

        resource.mutableBlockIds(resource.groupTags().at(0)).resize(0);
        resource.mutableBlockIds(resource.groupTags().at(1)).resize(0);
        EXPECT_EQ(ref->blocks(ref->groupTags().at(0)), linear_blocks);
        EXPECT_EQ(ref->blocks(ref->groupTags().at(1)), full_blocks);
        linear_pool->decRef(linear_ids);
        full_pool->decRef(full_ids);
        EXPECT_EQ(allocator->freeBlocksNum(), free_before - linear_ids.size() - full_ids.size());
        ref.reset();
        EXPECT_EQ(allocator->freeBlocksNum(), free_before);
    }
}

// 1) When cp_slot_mapper is null/passthrough, behavior is identical to the non-CP baseline:
//    a request occupying 4 logical blocks allocates 4 blocks in the full group.
TEST_F(HybridCoordinatorCacheManagerCPShardTest, NullMapperIsPassthrough) {
    auto config    = makeCPHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchRes(/*batch_size=*/1, config, CacheKeysType{100, 101, 102, 103});
    // seq_len=16 => 4 resources @ block_size=4
    auto       tokens = makeTokens(/*batch=*/1, /*seq_len=*/16, /*sspb=*/4);
    MallocInfo info{batch_res, tokens};
    info.enable_cache_lookup = false;
    info.reuse_cache         = false;
    // cp_slot_mapper intentionally left null.
    auto result = allocator->malloc(info);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(batch_res->blocksNum(0, "full"), 4);
    EXPECT_EQ(result.device_input_length, 16);
}

// 2) With cp_slot_mapper(cp_rank=0, cp_size=2, block_size=4): a 4-block request allocates ceil(4/2)=2
//    physical blocks on this rank for the full group.
TEST_F(HybridCoordinatorCacheManagerCPShardTest, ShardedAllocHalvesFullGroup) {
    auto config    = makeCPHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchRes(1, config, CacheKeysType{100, 101, 102, 103});
    auto tokens    = makeTokens(1, 16, 4);  // 4 logical blocks worth

    MallocInfo info{batch_res, tokens};
    info.enable_cache_lookup = false;
    info.reuse_cache         = false;
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(/*cp_rank=*/0, /*cp_size=*/2, /*block_size=*/4));
    auto result = allocator->malloc(info);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(batch_res->blocksNum(0, "full"), 2)
        << "cp_size=2 should halve allocation to ceil(4/2)=2 physical blocks per rank";
    EXPECT_EQ(batch_res->cacheKeys(0), (CacheKeysType{100, 101, 102, 103}));
    EXPECT_EQ(result.device_input_length, 16);
}

// 3) Reuse path with CP canonical keys: reuse_len must stay in whole logical blocks
//    strictly below the query length, while every complete logical prefix block below
//    that bound is still reused. Each case seeds the full canonical chain the request
//    could match, so a lookup that keeps too many keys is visible here.
void expectCpCanonicalReuse(int                  seq_len,
                            const CacheKeysType& request_keys,
                            const CacheKeysType& cached_canonical_keys,
                            int                  expected_reuse_len,
                            int                  expected_local_blocks,
                            int                  expected_input_length) {
    auto config    = makeCPHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    ASSERT_TRUE(seedCompleteBlockTreePath(allocator, cached_canonical_keys).success);

    auto batch_res = makeBatchRes(1, config, request_keys);
    auto tokens    = makeTokens(1, seq_len, 4);

    MallocInfo info{batch_res, tokens};
    info.enable_cache_lookup = true;
    info.reuse_cache         = true;
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(/*cp_rank=*/0, /*cp_size=*/2, /*block_size=*/4));
    auto result = allocator->malloc(info);
    ASSERT_TRUE(result.success);

    EXPECT_EQ(result.reuse_len, expected_reuse_len) << "seq_len=" << seq_len;
    EXPECT_EQ(batch_res->cacheKeys(0), request_keys);
    EXPECT_EQ(result.device_input_length, expected_input_length) << "seq_len=" << seq_len;
    EXPECT_EQ(batch_res->cacheResource(0).reuseBlockNum(), static_cast<size_t>(expected_reuse_len / 8))
        << "seq_len=" << seq_len;
    EXPECT_EQ(batch_res->blocksNum(0, "full"), expected_local_blocks) << "seq_len=" << seq_len;
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, ReuseOnCanonicalKeysStaysBelowQueryLength) {
    // block_size=4, cp_size=2 => one canonical key covers 8 tokens.
    expectCpCanonicalReuse(
        16, {100, 101, 102, 103}, {101, 103}, /*reuse_len=*/8, /*local_blocks=*/2, /*input_length=*/16);
    expectCpCanonicalReuse(12, {100, 101, 102}, {101}, /*reuse_len=*/8, /*local_blocks=*/2, /*input_length=*/12);
    expectCpCanonicalReuse(8, {100, 101}, {101}, /*reuse_len=*/0, /*local_blocks=*/1, /*input_length=*/8);
    expectCpCanonicalReuse(
        17, {100, 101, 102, 103, 104}, {101, 103}, /*reuse_len=*/16, /*local_blocks=*/3, /*input_length=*/20);
}

// 4) When reuse is disabled, cp_slot_mapper still translates seq_len for malloc and skips the match.
TEST_F(HybridCoordinatorCacheManagerCPShardTest, ShardedAllocSkipsReuseWhenDisabled) {
    auto config    = makeCPHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    const auto seeded = seedCompleteBlockTreePath(allocator, CacheKeysType{101});
    ASSERT_TRUE(seeded.success);

    auto batch_res = makeBatchRes(1, config, CacheKeysType{100, 101, 102, 103});
    auto tokens    = makeTokens(1, 16, 4);

    MallocInfo info{batch_res, tokens};
    info.enable_cache_lookup = false;
    info.reuse_cache         = false;
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));
    auto result = allocator->malloc(info);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reuse_len, 0);
    EXPECT_EQ(batch_res->blocksNum(0, "full"), 2);
}

// 5) insertIntoCache publishes the allocator's complete rank-local blocks on
//    the last-rank canonical key chain. KVCacheManager owns partial-tail
//    trimming before this allocator boundary.
TEST_F(HybridCoordinatorCacheManagerCPShardTest, InsertIntoCacheUsesCanonicalKeysAndVirtualBlockSize) {
    auto config    = makeCPHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchRes(1, config, CacheKeysType{100, 101, 102, 103});

    // seq_len=16 => allocator computes 4 logical blocks; cp_size=2 keeps 2 per rank.
    auto       tokens = makeTokens(1, 16, 4);
    MallocInfo malloc_info{batch_res, tokens};
    malloc_info.enable_cache_lookup = false;
    malloc_info.reuse_cache         = false;
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));
    ASSERT_TRUE(allocator->malloc(malloc_info).success);
    ASSERT_EQ(batch_res->blocksNum(0, "full"), 2);
    const auto full_blocks = batch_res->blocks(0, "full");

    InsertInfo insert_info{batch_res, tokens, /*is_resident=*/false};
    {
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(insert_info, resident_prefix_length);
    }

    const auto snapshot = allocator->blockTreeCacheOwner()->getKeySnapshot();
    EXPECT_EQ(snapshot.keys, (CacheKeysType{101, 103}));

    auto match = allocator->blockTreeCacheOwner()->match(CacheKeysType{101, 103});
    ASSERT_EQ(match.matched_device_blocks, 2u);
    ASSERT_EQ(allocator->blockTreeCacheOwner()->matchedBlocksForGroup("full", match.matched_device_resources),
              full_blocks);
    block_tree_cache_test::releaseRequestRefsForTest(*allocator->blockTreeCacheOwner(), match.matched_device_resources);
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, RemoteReuseCountsFilterCanonicalKeysForEachBatch) {
    const auto config = makeCPHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(
        config, AllocationType::DEVICE, nullptr, 0, RoleType::PREFILL);
    allocator->setSkipRemoteReusedWrite(true);
    auto backend = std::make_shared<CPRecordingBackend>();
    KVCacheConfig kv_config;
    kv_config.enable_remote_cache = true;
    allocator->setBlockTreeCacheConfigForTest(kv_config);
    allocator->setStorageBackendForTest(backend);
    ASSERT_TRUE(allocator->init());
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));
    auto resource = makeBatchRes(3, config, {100, 101, 102, 103, 104, 105});
    const auto& pools = allocator->groupBlockPools();
    for (int batch = 0; batch < 3; ++batch) {
        const auto linear = pools[0]->malloc(3).value();
        const auto full = pools[1]->malloc(3).value();
        pools[0]->incRef(linear);
        pools[1]->incRef(full);
        resource->setBatchBlocks(batch, "linear", {NULL_BLOCK_IDX, linear[0], NULL_BLOCK_IDX, linear[1],
                                                  NULL_BLOCK_IDX, linear[2]});
        resource->setBatchBlocks(batch, "full", full);
    }
    resource->cacheResource(0).setDeviceReuseBlockNum(1);
    resource->cacheResource(0).setStorageBackendReuseBlockNum(1);
    resource->cacheResource(2).setDeviceReuseBlockNum(2);
    resource->cacheResource(2).setStorageBackendReuseBlockNum(5);  // End extends past publish_prefix.
    auto tokens = makeTokens(3, 24, 4);
    size_t resident = 0;
    allocator->insertIntoCache(InsertInfo{resource, tokens, false}, resident);
    backend->shutdown();
    ASSERT_EQ(backend->writes.size(), 3u);
    const std::vector<std::vector<size_t>> kept{{0, 2}, {0, 1, 2}, {0, 1}};
    const CacheKeysType canonical{101, 103, 105};
    for (int batch = 0; batch < 3; ++batch) {
        const auto write = std::find_if(backend->writes.begin(), backend->writes.end(), [&](const auto& current) {
            return std::any_of(current.handles.front().begin(), current.handles.front().end(), [&](const auto& handle) {
                return handle.tag == "full" && handle.block == resource->blocks(batch, "full").front();
            });
        });
        ASSERT_NE(write, backend->writes.end());
        CacheKeysType expected;
        for (const size_t key : kept[batch]) {
            expected.push_back(canonical[key]);
        }
        EXPECT_EQ(*write->keys, expected);
        for (size_t key = 0; key < kept[batch].size(); ++key) {
            ASSERT_EQ(write->handles[key].size(), 2u);
            for (const auto& handle : write->handles[key]) {
                const size_t position = handle.tag == "linear" ? kept[batch][key] * 2 + 1 : kept[batch][key];
                EXPECT_EQ(handle.block, resource->blocks(batch, handle.tag)[position]);
            }
        }
    }
    EXPECT_EQ(allocator->blockTreeCacheOwner()->getKeySnapshot().keys, (CacheKeysType{101, 103, 105}));
    allocator->free({resource, tokens});
}

// 6) Two-malloc smoke: cp_size=4 sharding, request occupies 8 logical blocks ⇒ 2 per rank.
TEST_F(HybridCoordinatorCacheManagerCPShardTest, ShardedAllocCpSize4) {
    auto config    = makeCPHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    CacheKeysType keys;
    for (int i = 0; i < 8; ++i) {
        keys.push_back(200 + i);
    }
    auto batch_res = makeBatchRes(1, config, keys);
    auto tokens    = makeTokens(1, /*seq_len=*/32, 4);  // 8 logical blocks

    MallocInfo info{batch_res, tokens};
    info.enable_cache_lookup = false;
    info.reuse_cache         = false;
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(/*cp_rank=*/2, /*cp_size=*/4, /*block_size=*/4));
    auto result = allocator->malloc(info);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(batch_res->blocksNum(0, "full"), 2);  // ceil(8/4)=2
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, InflightReservationKeepsPageRoundRobinProjection) {
    for (const int cp_size : {2, 16}) {
        auto config    = makeCPHybridConfig();
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
        ASSERT_TRUE(allocator->init());
        allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, cp_size, 4));
        auto       resource       = makeBatchRes(1, config, {});
        const int  initial_length = cp_size * 4;
        auto       tokens         = makeTokens(1, initial_length, 4);
        MallocInfo info{resource, tokens};
        info.enable_cache_lookup = false;
        info.reuse_cache         = false;
        ASSERT_TRUE(allocator->malloc(info).success);
        const auto physical = resource->blocks(0, "full");
        const auto kernel   = resource->kernelBlocks(0, "full");
        ASSERT_EQ(physical.size(), 1u);
        ASSERT_EQ(kernel.size(), 2u);

        info.incr_seq_len_override = initial_length + 1;
        info.preserve_inflight     = true;
        ASSERT_TRUE(allocator->malloc(info).success);
        const auto& grown_physical = resource->blocks(0, "full");
        const auto& grown_kernel   = resource->kernelBlocks(0, "full");
        ASSERT_EQ(grown_physical.size(), 2u);
        ASSERT_EQ(grown_kernel.size(), 4u);
        EXPECT_EQ(grown_physical[0], physical[0]);
        EXPECT_EQ(grown_kernel[0], kernel[0]);
        EXPECT_EQ(grown_kernel[1], kernel[1]);
        EXPECT_EQ(grown_kernel[2], grown_physical[1] * 2);
        EXPECT_EQ(grown_kernel[3], grown_physical[1] * 2 + 1);
        allocator->free(FreeInfo{resource, nullptr});
    }
}

}  // namespace test
}  // namespace rtp_llm

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
