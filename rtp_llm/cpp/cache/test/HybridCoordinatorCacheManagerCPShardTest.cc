#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <vector>

#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/KVCacheHashUtil.h"
#include "rtp_llm/cpp/distribute/context_parallel/CpManager.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/test/BlockPoolTestHelper.h"
#include "rtp_llm/cpp/cache/test/BlockTreeCacheAllocatorTestHelper.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace test {

using TestHybridTypeCoordinatorCacheManager = BlockTreeCacheTestAllocator<CoordinatorCacheManager>;

namespace {

class CPRecordingBackend: public StorageBackend {
public:
    ~CPRecordingBackend() override {
        shutdown();
    }
    std::vector<StorageRequest> writes;

protected:
    bool initImpl() override {
        return true;
    }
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

// Two-group hybrid: group_id=0 linear (won't be exercised here), group_id=1 full (the CP-shard target).
CacheConfig makeCPHybridConfig(int page_tokens = 4) {
    CacheConfig config;
    config.dtype                   = rtp_llm::DataType::TYPE_FP16;
    config.layer_num               = 4;
    config.seq_size_per_block      = page_tokens;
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

std::shared_ptr<TestHybridTypeCoordinatorCacheManager>
makeCpAllocator(CacheConfig    config,
                int            rank,
                int            width,
                AllocationType placement = AllocationType::DEVICE,
                RoleType       role      = RoleType::PDFUSION) {
    auto local_config                   = config;
    local_config.local_kv_cache_sharded = width > 1;
    return std::make_shared<TestHybridTypeCoordinatorCacheManager>(
        local_config, placement, nullptr, 0, role, std::make_shared<const CpManager>(rank, width));
}

}  // namespace

class HybridCoordinatorCacheManagerCPShardTest: public ::testing::Test {
protected:
    void SetUp() override {
        rtp_llm::initLogger();
        createDevice();
    }
};

TEST_F(HybridCoordinatorCacheManagerCPShardTest, PrefillNeedBlocksUsesEachGroupsReuseLength) {
    auto config                    = makeCPHybridConfig();
    config.reuse_cache_tail_blocks = 3;
    auto allocator                 = makeCpAllocator(config, 0, 2);
    ASSERT_TRUE(allocator->init());
    auto       resource    = makeBatchRes(1, config, {});
    auto       linear_pool = allocator->groupBlockPools()[0];
    auto       full_pool   = allocator->groupBlockPools()[1];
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
    auto       allocator = makeCpAllocator(config, 0, 2);
    ASSERT_TRUE(allocator->init());
    const auto linear_pool   = allocator->groupBlockPools()[0];
    const auto pool          = allocator->groupBlockPools()[1];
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
    EXPECT_FALSE(allocator->detachSharedBlocksForRecompute(resource, 8));
    EXPECT_EQ(resource->blocks(0, "linear")[3], (*linear_blocks)[1]);
    EXPECT_EQ(resource->blocks(0, "full")[1], (*blocks)[1]);
    EXPECT_EQ(linear_pool->refCount((*linear_blocks)[1]), 2u);
    EXPECT_EQ(pool->refCount((*blocks)[1]), 2u);
    EXPECT_EQ(pool->freeBlocksNum(), 0u);
    pool->decRef(*held_blocks);

    ASSERT_TRUE(allocator->detachSharedBlocksForRecompute(resource, 8));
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

// A single rank allocates one physical Full page per logical block.
TEST_F(HybridCoordinatorCacheManagerCPShardTest, SingleRankPreservesTokenBounds) {
    auto config    = makeCPHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchRes(/*batch_size=*/1, config, CacheKeysType{100, 101, 102, 103});
    // seq_len=16 => 4 resources @ block_size=4
    auto       tokens = makeTokens(/*batch=*/1, /*seq_len=*/16, /*sspb=*/4);
    MallocInfo info{batch_res, tokens};
    info.enable_cache_lookup = false;
    info.reuse_cache         = false;
    auto result              = allocator->malloc(info);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(batch_res->blocksNum(0, "full"), 4);
    EXPECT_EQ(result.device_input_length, 16);
}

// 2) With cp_rank=0, cp_size=2, and block_size=4, a 4-block request allocates ceil(4/2)=2
//    physical blocks on this rank for the full group.
TEST_F(HybridCoordinatorCacheManagerCPShardTest, ShardedAllocHalvesFullGroup) {
    auto config    = makeCPHybridConfig();
    auto allocator = makeCpAllocator(config, 0, 2);

    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchRes(1, config, CacheKeysType{100, 101, 102, 103});
    auto tokens    = makeTokens(1, 16, 4);  // 4 logical blocks worth

    MallocInfo info{batch_res, tokens};
    info.enable_cache_lookup = false;
    info.reuse_cache         = false;
    auto result              = allocator->malloc(info);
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
    auto allocator = makeCpAllocator(config, 0, 2);

    ASSERT_TRUE(allocator->init());
    ASSERT_TRUE(seedCompleteBlockTreePath(allocator, cached_canonical_keys).success);

    auto batch_res = makeBatchRes(1, config, request_keys);
    auto tokens    = makeTokens(1, seq_len, 4);

    MallocInfo info{batch_res, tokens};
    info.enable_cache_lookup = true;
    info.reuse_cache         = true;
    auto result              = allocator->malloc(info);
    ASSERT_TRUE(result.success);

    EXPECT_EQ(result.reuse_len, expected_reuse_len) << "seq_len=" << seq_len;
    EXPECT_EQ(batch_res->cacheKeys(0), request_keys);
    EXPECT_EQ(result.device_input_length, expected_input_length) << "seq_len=" << seq_len;
    EXPECT_EQ(batch_res->cacheResource(0).reuseBlockNum(), static_cast<size_t>(expected_reuse_len / 8))
        << "seq_len=" << seq_len;
    EXPECT_EQ(batch_res->blocksNum(0, "full"), expected_local_blocks) << "seq_len=" << seq_len;
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, ReservedTailIsReusedBeforeNextStripeGrowth) {
    for (int rank : {0, 1}) {
        auto config    = makeCPHybridConfig();
        auto allocator = makeCpAllocator(config, rank, 2);
        ASSERT_TRUE(allocator->init());
        auto       resource = makeBatchRes(1, config, {});
        auto       tokens   = makeTokens(1, 20, 4);
        MallocInfo request{resource, tokens};
        request.enable_cache_lookup          = false;
        request.enable_remove_skipped_blocks = false;
        ASSERT_TRUE(allocator->malloc(request).success);
        ASSERT_EQ(resource->blocksNum(0, "full"), 3);
        const auto first = resource->blocks(0, "full");
        tokens->setSeqLength(24);
        ASSERT_TRUE(allocator->malloc(request).success);
        EXPECT_EQ(resource->blocks(0, "full"), first);
        tokens->setSeqLength(25);
        ASSERT_TRUE(allocator->malloc(request).success);
        ASSERT_EQ(resource->blocksNum(0, "full"), 4);
        EXPECT_TRUE(std::equal(first.begin(), first.end(), resource->blocks(0, "full").begin()));
        allocator->free({resource, tokens});
    }
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, FailedGrowthPreservesEveryGroup) {
    auto config = makeCPHybridConfig();
    // Exhaust the second group after FULL grows to exercise rollback of the first group.
    config.setTopology({config.group("full"), config.group("linear")}, config.topology().layers());
    auto allocator = makeCpAllocator(config, 0, 2);
    ASSERT_TRUE(allocator->init());
    auto       resource = makeBatchRes(1, config, {});
    auto       tokens   = makeTokens(1, 20, 4);
    MallocInfo request{resource, tokens};
    request.enable_cache_lookup          = false;
    request.enable_remove_skipped_blocks = false;
    ASSERT_TRUE(allocator->malloc(request).success);
    const auto  original_linear = resource->blocks(0, "linear");
    const auto  original_full   = resource->blocks(0, "full");
    const auto& pools           = allocator->groupBlockPools();
    const auto& full_pool       = pools[config.topology().groupIdForTag("full")];
    const auto& linear_pool     = pools[config.topology().groupIdForTag("linear")];
    ASSERT_LT(config.topology().groupIdForTag("full"), config.topology().groupIdForTag("linear"));
    const auto held = linear_pool->malloc(linear_pool->freeBlocksNum());
    ASSERT_TRUE(held.has_value());
    linear_pool->incRef(*held);
    const auto full_free = full_pool->freeBlocksNum();

    request.incr_seq_len_override = 25;
    const auto result             = allocator->malloc(request);
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.status, MallocStatus::INTERNAL_ERROR);
    EXPECT_EQ(tokens->seqLength(), 20);
    EXPECT_EQ(resource->blocks(0, "linear"), original_linear);
    EXPECT_EQ(resource->blocks(0, "full"), original_full);
    EXPECT_EQ(full_pool->freeBlocksNum(), full_free);
    EXPECT_EQ(linear_pool->freeBlocksNum(), 0u);
    linear_pool->decRef(*held);
    allocator->free({resource, tokens});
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

// 4) When reuse is disabled, the cache projection still translates seq_len for malloc and skips the match.
TEST_F(HybridCoordinatorCacheManagerCPShardTest, ShardedAllocSkipsReuseWhenDisabled) {
    auto config    = makeCPHybridConfig();
    auto allocator = makeCpAllocator(config, 0, 2);

    ASSERT_TRUE(allocator->init());

    const auto seeded = seedCompleteBlockTreePath(allocator, CacheKeysType{101});
    ASSERT_TRUE(seeded.success);

    auto batch_res = makeBatchRes(1, config, CacheKeysType{100, 101, 102, 103});
    auto tokens    = makeTokens(1, 16, 4);

    MallocInfo info{batch_res, tokens};
    info.enable_cache_lookup = false;
    info.reuse_cache         = false;
    auto result              = allocator->malloc(info);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reuse_len, 0);
    EXPECT_EQ(batch_res->blocksNum(0, "full"), 2);
}

// 5) insertIntoCache publishes the allocator's complete rank-local blocks on
//    the last-rank canonical key chain. KVCacheManager owns partial-tail
//    trimming before this allocator boundary.
TEST_F(HybridCoordinatorCacheManagerCPShardTest, InsertIntoCacheUsesCanonicalKeysAndVirtualBlockSize) {
    auto config    = makeCPHybridConfig();
    auto allocator = makeCpAllocator(config, 0, 2);

    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchRes(1, config, CacheKeysType{100, 101, 102, 103});

    // seq_len=16 => allocator computes 4 logical blocks; cp_size=2 keeps 2 per rank.
    auto       tokens = makeTokens(1, 16, 4);
    MallocInfo malloc_info{batch_res, tokens};
    malloc_info.enable_cache_lookup = false;
    malloc_info.reuse_cache         = false;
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

TEST_F(HybridCoordinatorCacheManagerCPShardTest, ProbeUsesCanonicalStrideAndPreservesCanonicalCacheHit) {
    auto config                    = makeCPHybridConfig();
    config.reuse_cache_tail_blocks = 6;
    auto allocator                 = makeCpAllocator(config, 0, 2);
    ASSERT_TRUE(allocator->init());
    auto source   = makeTokens(1, 24, 4);
    auto resource = makeBatchRes(1, config, {});
    initCacheKeys(resource, source, 4, config.cache_key_hash_seed);
    MallocInfo info{resource, source};
    info.enable_cache_lookup = false;
    ASSERT_TRUE(allocator->malloc(info).success);
    InsertInfo insert{resource, source, false};
    size_t     resident = 0;
    allocator->insertIntoCache(insert, resident);

    auto request         = makeTokens(1, 24, 4);
    request->data(0)[19] = 99;
    auto keys            = makeBatchRes(1, config, {});
    initCacheKeys(keys, request, 4, config.cache_key_hash_seed);
    const auto& base_keys = keys->cacheKeys();
    const auto  legacy    = allocator->probePrefix(*request, base_keys);
    EXPECT_EQ(legacy.matched_keys, 2u);
    EXPECT_EQ(legacy.matched_tokens, 16u);
    EXPECT_FALSE(legacy.farthest_fork);

    auto       cache          = allocator->blockTreeCacheOwner();
    const auto canonical_keys = allocator->cacheProjection().routeCacheKeys(base_keys);
    auto       before         = cache->match(canonical_keys);
    EXPECT_EQ(before.matched_device_blocks, 2u);
    block_tree_cache_test::releaseRequestRefsForTest(*cache, before.matched_device_resources);

    insert.prefix_probe_token_count = 19;
    allocator->insertIntoCache(insert, resident);
    EXPECT_FALSE(allocator->probePrefix(*request, base_keys).farthest_fork);

    insert.prefix_probe_token_count = source->seqLength();
    allocator->insertIntoCache(insert, resident);
    const auto probe = allocator->probePrefix(*request, base_keys);
    EXPECT_EQ(probe.matched_keys, 2u);
    EXPECT_EQ(probe.matched_tokens, 19u);
    EXPECT_EQ(probe.farthest_fork, 19u);
    auto match = cache->match(canonical_keys);
    EXPECT_EQ(match.matched_device_blocks, 2u);
    block_tree_cache_test::releaseRequestRefsForTest(*cache, match.matched_device_resources);
    allocator->free({resource, source});
}

class ShortCheckpointProbeTest: public HybridCoordinatorCacheManagerCPShardTest {
protected:
    static constexpr int kPage = 256, kParent = 1024, kEnd = 1300, kFork = 1150;

    void SetUp() override {
        HybridCoordinatorCacheManagerCPShardTest::SetUp();
        allocator = makeCpAllocator(config, 0, 2);
        ASSERT_TRUE(allocator->init());
        const auto projection = allocator->cacheProjection();
        ASSERT_EQ(projection.canonicalTokenStride(), 512u);

        auto source = makeTokens(1, kEnd, kPage);
        auto keys   = makeBatchRes(1, config, {});
        initCacheKeys(keys, source, kPage, config.cache_key_hash_seed);
        const auto original        = source->completeTokenIdsVec(0);
        auto       checkpoint      = std::make_shared<PrefillDeviceCheckpoint>();
        checkpoint->canonical_path = projection.prefixKeys(keys->cacheKeys(), kParent);
        ASSERT_EQ(checkpoint->canonical_path.size(), 2u);
        ASSERT_TRUE(seedCompleteBlockTreePath(allocator, checkpoint->canonical_path).success);
        checkpoint->endpoint = kEnd;
        checkpoint->key =
            cacheKeyAtEndpoint(*source, original, keys->cacheKeys(), kEnd, kPage, config.cache_key_hash_seed);
        checkpoint->edge_tokens.assign(original.begin() + kParent, original.end());
        for (const auto& group : allocator->cacheGroups()) {
            const auto pool  = group->blockPool();
            const auto block = pool->malloc();
            ASSERT_TRUE(block.has_value());
            checkpoint->pages.emplace_back(group->tag(), *block, pool);
        }
        const auto& cache = allocator->blockTreeCacheOwner();
        ASSERT_TRUE(cache->publishPrefillCheckpoint(checkpoint, config.groupTags()));
        leaf = cache->tree()->currentPrefillCheckpoint(*checkpoint);
        ASSERT_NE(leaf, nullptr);
    }

    PrefixMatchProbe probe(int length, bool diverge) const {
        auto request = makeTokens(1, length, kPage);
        if (diverge)
            ++request->data(0)[kFork];
        auto keys = makeBatchRes(1, config, {});
        initCacheKeys(keys, request, kPage, config.cache_key_hash_seed);
        return allocator->probePrefix(*request, keys->cacheKeys());
    }

    CacheConfig                                            config = makeCPHybridConfig(kPage);
    std::shared_ptr<TestHybridTypeCoordinatorCacheManager> allocator;
    TreeNode*                                              leaf = nullptr;
};

TEST_F(ShortCheckpointProbeTest, FindsForkInsideShortEdge) {
    const auto result = probe(1600, true);
    EXPECT_EQ(result.farthest_fork, kFork);
    EXPECT_EQ(result.matched_tokens, kFork);
    EXPECT_EQ(result.matched_keys, 2u);
}

TEST_F(ShortCheckpointProbeTest, RejectsChangedSourceTokenBeyondForkAndRequest) {
    ASSERT_EQ(probe(1200, true).farthest_fork, kFork);
    {
        const std::lock_guard<std::mutex> lock(allocator->blockTreeCacheOwner()->mutex_);
        ++leaf->token_ids.at(1290 - kParent);  // Keep the original K1300.
    }
    const auto result = probe(1200, true);
    EXPECT_FALSE(result.farthest_fork);
    EXPECT_EQ(result.matched_tokens, kParent);
    EXPECT_EQ(result.matched_keys, 2u);
}

TEST_F(ShortCheckpointProbeTest, MatchingOverlapDoesNotForkAtEitherEnd) {
    for (const int length : {1600, 1200}) {
        SCOPED_TRACE(length);
        const auto result = probe(length, false);
        EXPECT_FALSE(result.farthest_fork);
        EXPECT_EQ(result.matched_tokens, std::min(length, kEnd));
        EXPECT_EQ(result.matched_keys, 2u);
    }
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, RemoteReuseCountsFilterCanonicalKeysForEachBatch) {
    const auto config    = makeCPHybridConfig();
    auto       allocator = makeCpAllocator(config, 0, 2, AllocationType::DEVICE, RoleType::PREFILL);
    allocator->setSkipRemoteReusedWrite(true);
    auto          backend = std::make_shared<CPRecordingBackend>();
    KVCacheConfig kv_config;
    kv_config.enable_remote_cache = true;
    allocator->setBlockTreeCacheConfigForTest(kv_config);
    allocator->setStorageBackendForTest(backend);
    ASSERT_TRUE(allocator->init());
    auto        resource = makeBatchRes(3, config, {100, 101, 102, 103, 104, 105});
    const auto& pools    = allocator->groupBlockPools();
    for (int batch = 0; batch < 3; ++batch) {
        const auto linear = pools[0]->malloc(3).value();
        const auto full   = pools[1]->malloc(3).value();
        pools[0]->incRef(linear);
        pools[1]->incRef(full);
        resource->setBatchBlocks(
            batch, "linear", {NULL_BLOCK_IDX, linear[0], NULL_BLOCK_IDX, linear[1], NULL_BLOCK_IDX, linear[2]});
        resource->setBatchBlocks(batch, "full", full);
    }
    resource->cacheResource(0).setDeviceReuseBlockNum(1);
    resource->cacheResource(0).setStorageBackendReuseBlockNum(1);
    resource->cacheResource(2).setDeviceReuseBlockNum(2);
    resource->cacheResource(2).setStorageBackendReuseBlockNum(5);  // End extends past publish_prefix.
    auto   tokens   = makeTokens(3, 24, 4);
    size_t resident = 0;
    allocator->insertIntoCache(InsertInfo{resource, tokens, false}, resident);
    backend->shutdown();
    ASSERT_EQ(backend->writes.size(), 3u);
    const std::vector<std::vector<size_t>> kept{{0, 2}, {0, 1, 2}, {0, 1}};
    const CacheKeysType                    canonical{101, 103, 105};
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
    auto allocator = makeCpAllocator(config, 2, 4);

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
    auto result              = allocator->malloc(info);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(batch_res->blocksNum(0, "full"), 2);  // ceil(8/4)=2
}

}  // namespace test
}  // namespace rtp_llm

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
