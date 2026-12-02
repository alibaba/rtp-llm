// CP-shard (Stage 5, Plan A) UTs for CoordinatorCacheManager.
//
// These exercise the cp_slot_mapper plumbing in initMallocForCommonLen,
// incrMalloc, insertIntoCache, and getNeedBlocks. The shape of the tests
// piggybacks on the helpers in HybridTypeCoordinatorCacheManagerTest.cc but
// keeps the configuration self-contained so the two files build cleanly
// alongside each other.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <numeric>
#include <memory>
#include <mutex>
#include <vector>

#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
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

// Two-group hybrid with rank-local FULL pages and unsharded LINEAR state.
CacheConfig makeCPHybridConfig() {
    CacheConfig config;
    config.dtype                   = rtp_llm::DataType::TYPE_FP16;
    config.layer_num               = 4;
    config.seq_size_per_block      = 4;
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

namespace {

constexpr int     kLoopWindow     = 128;
const std::string kLoopSwaTag     = "loop_swa_kv";
const std::string kLoopIndexerTag = "indexer";

CacheConfig makeCPLoopConfig(int cp_size, int page) {
    auto config                    = makeSimpleMhaCacheConfig(1, page, page, DataType::TYPE_FP16, 1, 4);
    config.local_kv_cache_sharded  = true;
    config.loop_swa_prefix_cp_size = cp_size;
    auto policy                    = defaultCacheGroupPolicy(CacheGroupType::SWA);
    policy.cp_mapping              = CpBlockMappingMode::NONE;
    policy.enable_prefix_reuse     = true;
    policy.active_tail_blocks      = 1 + (kLoopWindow - 1 + page - 1) / page;
    policy.sliding_window_size     = kLoopWindow;
    const GroupBase swa{kLoopSwaTag, makeResolvedMlaSpec(DataType::TYPE_BF16, 16, 8, page, kLoopSwaTag), policy};
    const GroupBase indexer{kLoopIndexerTag,
                            makeResolvedMhaSpec(DataType::TYPE_FP16, 1, 4, page, kLoopIndexerTag),
                            defaultCacheGroupPolicy(CacheGroupType::FULL)};
    config.setTopology({config.groups().front(), indexer, swa}, {{0, {"default", kLoopIndexerTag, kLoopSwaTag}}});
    config.finalizeBlockNums(64, RuntimeConfig{});
    return config;
}

CacheKeysType makeCPLoopKeys(int tokens, int page) {
    CacheKeysType keys(tokens / page);
    std::iota(keys.begin(), keys.end(), 100);
    return keys;
}

size_t countPhysicalPages(const BlockIndicesType& blocks) {
    return std::count_if(blocks.begin(), blocks.end(), [](auto block) { return !isNullBlockIdx(block); });
}

}  // namespace

class HybridCoordinatorCacheManagerCPShardTest: public ::testing::Test {
protected:
    void SetUp() override {
        rtp_llm::initLogger();
        createDevice();
    }
};

TEST_F(HybridCoordinatorCacheManagerCPShardTest, LoopSwaRestoresEveryCheckpointPageAndProtectsItDuringReplay) {
    for (const int cp_size : {4, 8}) {
        for (const int page : {32, 64, 128}) {
            SCOPED_TRACE(::testing::Message() << "cp_size=" << cp_size << " page=" << page);
            const int history_pages = (kLoopWindow - 1 + page - 1) / page;
            const int stride        = cp_size * page;
            const int checkpoint    = 3 * stride;
            // Furthest partial raw page before the next complete canonical key.
            const int   prompt = checkpoint + (cp_size - 1) * page + 1;
            const auto  config = makeCPLoopConfig(cp_size, page);
            const auto& group  = config.group(kLoopSwaTag);
            EXPECT_EQ(config.loopSwaCheckpointTailBlocks(group), history_pages + cp_size);
            const auto banks = group.chunkCacheBlockCount(prompt, page, true, 0, config.reuseTailBlocksForGroup(group));
            EXPECT_EQ(banks, history_pages + cp_size);

            auto allocator = std::make_shared<CoordinatorCacheManager>(config, AllocationType::HOST);
            allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(cp_size - 1, cp_size, page));
            ASSERT_TRUE(allocator->init());
            KVCacheConfig options;
            options.enable_device_cache = true;
            options.enable_remote_cache = true;
            auto backend                = std::make_shared<CPRecordingBackend>();
            auto cache = createBlockTreeCache(config, options, allocator, ParallelismConfig{}, backend);
            ASSERT_NE(cache, nullptr);
            EXPECT_EQ(cache->isRemoteCacheEnabled(), history_pages == 1);
            allocator->attachBlockTreeCache(cache);
            const auto& pool = allocator->groupBlockPools().at(config.topology().groupIdForTag(kLoopSwaTag));
            // Track exactly what the kernel-addressable page/row contains.
            std::map<std::pair<BlockIdxType, int>, int> rows;
            auto write_chunks = [&](const BatchKVCacheResourcePtr& request, int length, int prefix) {
                const auto&  ids   = request->cacheResource(0).blockIds(kLoopSwaTag);
                const size_t total = (length + page - 1) / page;
                const size_t reuse = prefix / page;
                const auto   request_banks =
                    group.chunkCacheBlockCount(length, page, true, 0, config.reuseTailBlocksForGroup(group));
                BlockIndicesType write_pages(ids.blocksNum());
                if (total - reuse > request_banks) {
                    ids.copyCyclicKernelBlocks(total - 1, request_banks, write_pages.data(), reuse);
                } else {
                    write_pages = ids.kernelBlocks();
                }
                for (int start = prefix; start < length; start += page) {
                    for (int token = std::max(0, start - kLoopWindow + 1); token < start; ++token) {
                        const auto found = rows.find({write_pages[token / page], token % page});
                        ASSERT_NE(found, rows.end()) << token;
                        EXPECT_EQ(found->second, token);
                    }
                    for (int token = start; token < std::min(length, start + page); ++token) {
                        ASSERT_FALSE(isNullBlockIdx(write_pages[token / page]));
                        rows[{write_pages[token / page], token % page}] = token;
                    }
                }
            };

            const auto keys   = makeCPLoopKeys(prompt, page);
            const auto tokens = makeTokens(1, prompt, page);
            auto       cold   = makeBatchRes(1, config, keys);
            MallocInfo cold_info{cold, tokens};
            cold_info.max_chunk_tokens    = page;
            cold_info.enable_cache_lookup = false;
            ASSERT_TRUE(allocator->malloc(cold_info).success);
            ASSERT_EQ(countPhysicalPages(cold->blocks(0, kLoopSwaTag)), banks);
            write_chunks(cold, prompt, 0);
            ASSERT_FALSE(HasFatalFailure());
            // A decode-style GC at the same committed frontier must retain
            // the earlier canonical snapshot beyond the live attention tail.
            ASSERT_TRUE(allocator->malloc(cold_info).success);
            const size_t prefix_pages  = checkpoint / page;
            const size_t history_begin = prefix_pages - history_pages;
            const auto   cold_swa      = cold->blocks(0, kLoopSwaTag);
            const auto   cold_full     = cold->blocks(0, "default");
            const auto   cold_indexer  = cold->blocks(0, kLoopIndexerTag);
            size_t       resident      = 0;
            allocator->insertIntoCache({cold, tokens, /*is_resident=*/false}, resident);
            if (cache->isRemoteCacheEnabled()) {
                // Single-page checkpoints can publish a remote write. Drain its source pins
                // before checking the request and local tree refs used by the rest of this test.
                backend->shutdown();
                ASSERT_EQ(backend->writes.size(), 1u);
            }
            for (size_t raw = history_begin; raw < prefix_pages; ++raw) {
                EXPECT_EQ(pool->refCount(cold_swa[raw]), 2u);
            }
            allocator->free({cold, tokens});

            auto       warm = makeBatchRes(1, config, keys);
            MallocInfo warm_info{warm, tokens};
            warm_info.max_chunk_tokens = page;
            const auto hit             = allocator->malloc(warm_info);
            ASSERT_TRUE(hit.success);
            ASSERT_EQ(hit.reuse_len, checkpoint);
            const auto& warm_swa = warm->blocks(0, kLoopSwaTag);
            for (size_t raw = history_begin; raw < prefix_pages; ++raw) {
                EXPECT_EQ(warm_swa[raw], cold_swa[raw]);
            }
            for (int i = 0; i < checkpoint / stride; ++i) {
                EXPECT_EQ(warm->blocks(0, "default")[i], cold_full[i]);
                EXPECT_EQ(warm->blocks(0, kLoopIndexerTag)[i], cold_indexer[i]);
            }
            write_chunks(warm, prompt, checkpoint);
            ASSERT_FALSE(HasFatalFailure());
            EXPECT_EQ(cache->evictForGroup(kLoopSwaTag, 1), 0);
            allocator->free({warm, tokens});

            // Model a failed later load falling all the way back to cold.
            // The shared checkpoint now lies within the writable ring.
            const int  short_prompt = checkpoint + 1;
            const auto short_tokens = makeTokens(1, short_prompt, page);
            auto       recompute    = makeBatchRes(1, config, makeCPLoopKeys(short_prompt, page));
            MallocInfo recompute_info{recompute, short_tokens};
            recompute_info.max_chunk_tokens = page;
            ASSERT_EQ(allocator->malloc(recompute_info).reuse_len, checkpoint);
            const auto short_banks =
                group.chunkCacheBlockCount(short_prompt, page, true, 0, config.reuseTailBlocksForGroup(group));
            ASSERT_TRUE(allocator->detachSharedBlocksForRecompute(recompute, 0, short_banks));
            for (size_t raw = history_begin; raw < prefix_pages; ++raw) {
                EXPECT_NE(recompute->blocks(0, kLoopSwaTag)[raw], cold_swa[raw]);
            }
            write_chunks(recompute, short_prompt, 0);
            ASSERT_FALSE(HasFatalFailure());
            for (int token = checkpoint - kLoopWindow + 1; token < checkpoint; ++token) {
                EXPECT_EQ(rows.at({cold_swa[token / page], token % page}), token);
            }
            allocator->free({recompute, short_tokens});
            EXPECT_EQ(cache->evictForGroup(kLoopSwaTag, 1), history_pages);
            for (size_t raw = history_begin; raw < prefix_pages; ++raw) {
                EXPECT_FALSE(pool->isAllocated(cold_swa[raw]));
            }

            auto       miss = makeBatchRes(1, config, keys);
            MallocInfo miss_info{miss, tokens};
            miss_info.max_chunk_tokens       = page;
            miss_info.enable_storage_backend = false;
            const auto after_eviction        = allocator->malloc(miss_info);
            ASSERT_TRUE(after_eviction.success);
            EXPECT_EQ(after_eviction.reuse_len, 0);
            allocator->free({miss, tokens});
        }
    }
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, LoopSwaMissingPageDoesNotPublishAnIncompleteCheckpoint) {
    constexpr int page      = 64;
    constexpr int cp_size   = 4;
    constexpr int prompt    = 2 * cp_size * page;
    const auto    config    = makeCPLoopConfig(cp_size, page);
    auto          allocator = std::make_shared<CoordinatorCacheManager>(config, AllocationType::HOST);
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, cp_size, page));
    ASSERT_TRUE(allocator->init());
    auto cache = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);
    allocator->attachBlockTreeCache(cache);
    const auto cold_tokens = makeTokens(1, prompt, page);
    auto       cold        = makeBatchRes(1, config, makeCPLoopKeys(prompt, page));
    MallocInfo cold_info{cold, cold_tokens};
    ASSERT_TRUE(allocator->malloc(cold_info).success);
    auto&       ids  = cold->mutableBlockIds(0, kLoopSwaTag);
    const auto& pool = allocator->groupBlockPools().at(config.topology().groupIdForTag(kLoopSwaTag));

    // Both the first and the second canonical window originally fit, but
    // one of the second checkpoint's required SWA pages is unavailable.
    const size_t missing = prompt / page - 2;
    const auto   removed = ids.blocks()[missing];
    ASSERT_FALSE(isNullBlockIdx(removed));
    ids.setAt(missing, NULL_BLOCK_IDX);
    pool->decRef(BlockIndicesType{removed});
    size_t resident = 0;
    allocator->insertIntoCache({cold, cold_tokens, /*is_resident=*/false}, resident);
    allocator->free({cold, cold_tokens});

    auto       warm        = makeBatchRes(1, config, makeCPLoopKeys(prompt + 1, page));
    auto       warm_tokens = makeTokens(1, prompt + 1, page);
    const auto result      = allocator->malloc(MallocInfo{warm, warm_tokens});
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reuse_len, cp_size * page);
    allocator->free({warm, warm_tokens});
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, LoopSwaLocalHostTierRestoresEveryCheckpointPage) {
    constexpr int page       = 64;
    constexpr int cp_size    = 4;
    constexpr int checkpoint = page * cp_size;
    const auto    config     = makeCPLoopConfig(cp_size, page);
    auto          allocator  = std::make_shared<CoordinatorCacheManager>(config, AllocationType::DEVICE);
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, cp_size, page));
    ASSERT_TRUE(allocator->init());
    KVCacheConfig options;
    options.enable_memory_cache  = true;
    options.memory_cache_size_mb = 1;
    options.enable_crc           = false;
    auto cache                   = createBlockTreeCache(config, options, allocator);
    ASSERT_NE(cache, nullptr);
    allocator->attachBlockTreeCache(cache);

    using namespace block_tree_cache_test;
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(cache->groupSets().size()));
    const GroupSet*                            swa_set   = nullptr;
    auto                                       byte_view = [](const BlockInfo& buffer) {
        return torch::from_blob(
            buffer.addr,
            {static_cast<int64_t>(buffer.size_bytes)},
            torch::TensorOptions().dtype(torch::kUInt8).device(torch::Device(torch::kCUDA, buffer.device_index)));
    };
    for (const auto& group : cache->groupSets()) {
        ASSERT_NE(group->hostPool(), nullptr);
        const auto slot = group->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
        ASSERT_FALSE(isNullBlockIdx(slot));
        const auto device = allocateDeviceBlocksForTest(*group, 1);
        ASSERT_EQ(device.size(), 1u);
        ASSERT_EQ(device.front().size(), group->deviceMemberCount());
        if (group->groupType() == CacheGroupType::SWA) {
            swa_set = group.get();
            ASSERT_EQ(group->checkpointPages(), 2u);
            EXPECT_EQ(group->payloadBytes(), 2 * config.blockSizeBytesForGroup(kLoopSwaTag));
            for (size_t member = 0; member < device.front().size(); ++member) {
                const auto buffers = group->devicePools()[member]->convertIndexToBuffer(0, device.front()[member]);
                for (const auto& buffer : buffers) {
                    if (buffer.size_bytes != 0) {
                        auto      view  = byte_view(buffer);
                        const int value = 17 + 53 * static_cast<int>(member);
                        view.copy_(torch::full(view.sizes(), value, torch::kUInt8));
                    }
                }
            }
        }
        const auto transfer = cache->executeTransfer(TransferTask(
            {TransferDescriptor::deviceToHost(group->groupSetId(), device.front(), slot)}, std::chrono::seconds(10)));
        unreferenceDeviceBlocksForTest(*group, device);
        ASSERT_TRUE(transfer.ok()) << transfer.status.ToString();
        resources.front()[group->groupSetId()].host_block = slot;
    }
    ASSERT_NE(swa_set, nullptr);

    const auto keys = makeCPLoopKeys(checkpoint + 1, page);
    ASSERT_TRUE(insertGroupSetResources(*cache, {keys.back()}, resources));
    auto       tokens = makeTokens(1, checkpoint + 1, page);
    auto       warm   = makeBatchRes(1, config, keys);
    const auto result = allocator->malloc(MallocInfo{warm, tokens});
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reuse_len, 0);
    auto context = std::dynamic_pointer_cast<LoadAsyncContext>(result.async_context);
    ASSERT_NE(context, nullptr);
    context->waitDone();
    ASSERT_TRUE(context->success());
    EXPECT_EQ(context->matchedBlocks(Tier::HOST), 1u);
    const auto& swa = warm->blocks(0, kLoopSwaTag);
    for (size_t member = 0; member < swa_set->checkpointPages(); ++member) {
        const auto block = swa[cp_size - swa_set->checkpointPages() + member];
        ASSERT_FALSE(isNullBlockIdx(block));
        const auto buffers = swa_set->devicePools()[member]->convertIndexToBuffer(0, block);
        for (const auto& buffer : buffers) {
            if (buffer.size_bytes != 0) {
                const int value = 17 + 53 * static_cast<int>(member);
                EXPECT_TRUE(byte_view(buffer).cpu().eq(value).all().item<bool>());
            }
        }
    }
    allocator->free({warm, tokens});
}

TEST_F(HybridCoordinatorCacheManagerCPShardTest, PrefillNeedBlocksUsesEachGroupsReuseLength) {
    auto config                    = makeCPHybridConfig();
    config.reuse_cache_tail_blocks = 3;
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));
    auto        resource    = makeBatchRes(1, config, {});
    const auto& pools       = allocator->groupBlockPools();
    const auto& topology    = config.topology();
    const auto& linear_pool = pools[topology.groupIdForTag("linear")];
    const auto& full_pool   = pools[topology.groupIdForTag("full")];
    const auto  linear      = linear_pool->malloc(1).value();
    const auto  full        = full_pool->malloc(2).value();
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
    const auto& pools         = allocator->groupBlockPools();
    const auto& topology      = config.topology();
    const auto& linear_pool   = pools[topology.groupIdForTag("linear")];
    const auto& pool          = pools[topology.groupIdForTag("full")];
    auto        resource      = makeBatchRes(1, config, {100, 101, 102, 103});
    auto        linear_blocks = linear_pool->malloc(2);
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

TEST_F(HybridCoordinatorCacheManagerCPShardTest, ConnectorRefPreservesKeysAndDifferentGroupLayouts) {
    for (bool aligned : {true, false}) {
        SCOPED_TRACE(::testing::Message() << "aligned=" << aligned);
        auto config    = makeCPHybridConfig();
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::HOST);
        ASSERT_TRUE(allocator->init());
        allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));
        ASSERT_EQ(allocator->groupBlockPools().size(), 2u);
        auto       linear_pool = allocator->groupBlockPools()[0];
        auto       full_pool   = allocator->groupBlockPools()[1];
        const auto free_before = allocator->freeBlocksNum();
        auto       linear_ids  = linear_pool->malloc(1).value();
        auto       full_ids    = full_pool->malloc(2).value();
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
    const auto config    = makeCPHybridConfig();
    auto       allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(
        config, AllocationType::DEVICE, nullptr, 0, RoleType::PREFILL);
    allocator->setSkipRemoteReusedWrite(true);
    auto          backend = std::make_shared<CPRecordingBackend>();
    KVCacheConfig kv_config;
    kv_config.enable_remote_cache = true;
    allocator->setBlockTreeCacheConfigForTest(kv_config);
    allocator->setStorageBackendForTest(backend);
    ASSERT_TRUE(allocator->init());
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));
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
