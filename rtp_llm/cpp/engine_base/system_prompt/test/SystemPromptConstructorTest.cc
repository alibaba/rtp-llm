
#include "gmock/gmock.h"
#include "gtest/gtest.h"

#define private public
#define protected public
#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/test/mock/MockCoordinatorCacheManager.h"
#include "rtp_llm/cpp/engine_base/system_prompt/SystemPrompt.h"
#include "rtp_llm/cpp/engine_base/system_prompt/SystemPromptConstructor.h"
#include "rtp_llm/cpp/normal_engine/test/MockEngine.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>

using namespace std;

namespace rtp_llm {

namespace {

class FailSecondPreRunEngine: public NormalEngine {
public:
    using NormalEngine::NormalEngine;

    absl::StatusOr<GenerateStreamPtr> preRun(const std::shared_ptr<GenerateInput>& input, preRunMode mode) override {
        if (pre_run_calls_++ == 1) {
            return absl::InternalError("injected second system prompt failure");
        }
        return NormalEngine::preRun(input, mode);
    }

private:
    size_t pre_run_calls_{0};
};

class CountingReadyContext: public LoadAsyncContext {
public:
    static std::shared_ptr<CountingReadyContext> create() {
        auto coordinator = std::make_shared<LoadContextCoordinator>(
            [](const std::shared_ptr<LoadAsyncContext>&) { return true; }, [](LoadAsyncContext&) {});
        auto context = std::shared_ptr<CountingReadyContext>(new CountingReadyContext(coordinator));
        coordinator->pending_contexts_.emplace(context->contextId(), context);
        return context;
    }

    void waitDone() override {
        ++wait_calls_;
        LoadAsyncContext::waitDone();
    }
    size_t waitCalls() const {
        return wait_calls_;
    }

private:
    explicit CountingReadyContext(const std::shared_ptr<LoadContextCoordinator>& coordinator):
        LoadAsyncContext({}, {}, {}, 0, 0, 0, {}, /*context_id=*/1, coordinator) {}

    size_t wait_calls_{0};
};

template<typename EngineType>
std::shared_ptr<EngineType>
createFocusedEngine(int64_t max_context_batch_size = 128, int64_t max_batch_tokens = 4096, bool multi_group = false) {
    CustomConfig  config;
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    config.reuse_cache = true;
    auto params        = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);
    params.runtime_config.fifo_scheduler_config.max_context_batch_size = max_context_batch_size;
    params.runtime_config.fifo_scheduler_config.max_batch_tokens_size  = max_batch_tokens;
    if (multi_group) {
        params.model_config_.kv_cache_spec_descs[0][0].tag = "first";
        auto& second                                       = params.model_config_.kv_cache_spec_descs[1][0];
        second.tag                                         = "second";
        second.group_type                                  = CacheGroupType::SWA;
        second.reuse                                       = CacheReusePolicyDesc{true};
        params.model_config_.attn_config.sliding_window    = 4;
    }

    NormalExecutor::test_model_factory = [vocab_size = model_config.vocab_size](const GptModelInitParams&) {
        return std::unique_ptr<ModelBase>(new MockModel(vocab_size));
    };
    auto engine                        = std::make_shared<EngineType>(params, nullptr);
    NormalExecutor::test_model_factory = nullptr;
    return engine;
}

std::shared_ptr<KVCacheManager> makeLoopSwaSystemPromptManager(int page_tokens) {
    CacheConfig config;
    config.layer_num              = 1;
    config.seq_size_per_block     = page_tokens;
    config.local_kv_cache_sharded = true;
    auto policy                   = defaultCacheGroupPolicy(CacheGroupType::SWA);
    policy.cp_mapping             = CpBlockMappingMode::NONE;
    policy.enable_prefix_reuse    = true;
    policy.sliding_window_size    = 128;
    const std::string tag         = "loop_swa_kv";
    auto              spec        = test::makeResolvedMlaSpec(DataType::TYPE_BF16, 16, 8, page_tokens, tag);
    config.setTopology({{tag, spec, policy, 32}}, {{0, {tag}}});

    ParallelismConfig parallelism;
    parallelism.tp_size = 2;
    return std::make_shared<KVCacheManager>(config, false, nullptr, KVCacheConfig{}, parallelism);
}

std::shared_ptr<GenerateInput> makeSystemPromptInput() {
    auto input             = std::make_shared<GenerateInput>();
    input->input_ids       = torch::tensor(std::vector<int32_t>{1, 2, 3}, torch::kInt32);
    input->generate_config = std::make_shared<GenerateConfig>();
    return input;
}

}  // namespace

TEST(SystemPromptConstructorCpuTest, ReplicatedLoopSwaKeepsPromptTokensWithoutRunningWarmup) {
    auto manager = makeLoopSwaSystemPromptManager(64);
    ASSERT_NE(manager->cpSlotMapper(), nullptr);
    ASSERT_FALSE(manager->cpSlotMapper()->supportsPrefixReuse(manager->cacheConfig()));
    const std::vector<int> tokens(256, 1);
    KVCacheConfig          config;
    config.multi_task_prompt_tokens = {{"task", tokens}};

    // A null engine also ensures this path never enters preRun or enqueues work.
    auto result = SystemPromptConstructor::construct(config, nullptr, manager.get(), true);
    ASSERT_TRUE(result.ok()) << result.status();
    ASSERT_EQ(result->size(), 1u);
    SystemPrompt   prompts(*result);
    GenerateConfig request;
    request.task_id   = "task";
    const auto prompt = prompts.getPromptParams(request);
    EXPECT_EQ(prompt.prompt_tokens, tokens);
    EXPECT_TRUE(prompt.group_block_ids.empty());
    EXPECT_FALSE(manager->initialized());

    auto peer = SystemPromptConstructor::construct(config, nullptr, manager.get(), false);
    ASSERT_TRUE(peer.ok()) << peer.status();
    EXPECT_TRUE(peer->empty());
}

TEST(SystemPromptConstructorCpuTest, SpeculativeDecodeRegistersTaskTokensWithoutPrefill) {
    auto manager = makeLoopSwaSystemPromptManager(128);
    ASSERT_TRUE(manager->cpSlotMapper()->supportsPrefixReuse(manager->cacheConfig()));
    KVCacheConfig          config;
    const std::vector<int> tokens(8192, 7);
    config.multi_task_prompt_tokens = {{"task", tokens}};
    // Even a cache-compatible layout cannot prefill on a decode-only executor.
    auto result = SystemPromptConstructor::construct(config, nullptr, manager.get(), true, false);
    ASSERT_TRUE(result.ok()) << result.status();
    ASSERT_EQ(result->size(), 1u);
    SystemPrompt   prompts(*result);
    GenerateConfig request;
    request.task_id = "task";
    EXPECT_EQ(prompts.getPromptParams(request).prompt_tokens, tokens);
    EXPECT_TRUE(prompts.getPromptParams(request).group_block_ids.empty());
    EXPECT_FALSE(manager->initialized());
}

class SystemPromptConstructorTest: public DeviceTestBase {};

TEST_F(SystemPromptConstructorTest, ReplicatedLoopSwaWithFullWindowStillWarmsResidentPrompt) {
    auto engine  = createFocusedEngine<NormalEngine>();
    auto manager = makeLoopSwaSystemPromptManager(128);
    ASSERT_NE(manager->cpSlotMapper(), nullptr);
    ASSERT_TRUE(manager->cpSlotMapper()->supportsPrefixReuse(manager->cacheConfig()));
    auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(manager->cacheConfig());
    manager->coordinator_manager_ = allocator;
    EXPECT_CALL(*allocator, insertIntoCache(testing::_, testing::_))
        .WillOnce(testing::Invoke([](const InsertInfo& info, size_t& resident_prefix_length) {
            EXPECT_TRUE(info.is_resident);
            EXPECT_EQ(info.target_tier, Tier::DEVICE);
            EXPECT_GT(info.batch_kv_cache_resource->curBlocksNum(), 0);
            resident_prefix_length = info.batch_kv_cache_resource->cacheKeys(0).size() / 2;
            EXPECT_GT(resident_prefix_length, 0u);
        }));

    const std::vector<int> tokens{1, 2, 3, 4};
    KVCacheConfig          config;
    config.multi_task_prompt_tokens = {{"task", tokens}};
    auto result                     = SystemPromptConstructor::construct(config, engine.get(), manager.get(), true);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->at("task").prompt_tokens, tokens);
    EXPECT_FALSE(result->at("task").group_block_ids.empty());
}

TEST_F(SystemPromptConstructorTest, LoopResidentPromptExecutesEveryChunkBeforeGenerating) {
    for (auto role : {RoleType::PREFILL, RoleType::PDFUSION}) {
        SCOPED_TRACE(static_cast<int>(role));
        CustomConfig config;
        config.reuse_cache        = true;
        config.role_type          = role;
        config.tokens_per_block   = 64;
        config.prefill_chunk_size = 128;
        ModelConfig   model;
        RuntimeConfig runtime;
        KVCacheConfig kv;
        auto          params                            = createEngineInitParams(config, model, runtime, kv);
        params.model_config_.model_type                 = "glm_5";
        params.model_config_.max_seq_len                = 512;
        params.model_config_.attn_config.kv_lora_rank   = 16;
        params.model_config_.attn_config.rope_head_dim  = 8;
        params.model_config_.attn_config.sliding_window = 128;
        KVCacheSpecDesc loop;
        loop.tag                                    = "loop_swa_kv";
        loop.cache_type                             = KVCacheSpecType::MultiHeadLatentAttention;
        loop.group_type                             = CacheGroupType::SWA;
        loop.reuse                                  = CacheReusePolicyDesc{true};
        loop.tail                                   = CacheTailPolicyDesc{3, true};
        params.model_config_.kv_cache_spec_descs[1] = {loop};

        auto shapes                        = std::make_shared<std::vector<ForwardShape>>();
        NormalExecutor::test_model_factory = [shapes, vocab = model.vocab_size](const GptModelInitParams&) {
            return std::make_unique<MockModel>(vocab, shapes);
        };
        struct ResetFactory {
            ~ResetFactory() {
                NormalExecutor::test_model_factory = nullptr;
            }
        } reset_factory;
        auto engine                            = std::make_shared<NormalEngine>(params, nullptr);
        auto input                             = makeSystemPromptInput();
        input->input_ids                       = torch::full({385}, 7, torch::kInt32);
        input->generate_config->max_new_tokens = 1;
        auto result                            = engine->preRun(input, preRunMode::build_system_prompt);
        ASSERT_TRUE(result.ok()) << result.status();
        const std::vector<ForwardShape> expected{{128, 0, 1}, {128, 128, 1}, {128, 256, 1}, {1, 384, 1}};
        EXPECT_EQ(*shapes, expected);
        ASSERT_FALSE(result.value()->hasError()) << result.value()->stopReason();
        EXPECT_EQ(result.value()->seqLength(), 386);
        EXPECT_EQ(result.value()->reuseLength(), 384);
        const auto& blocks = result.value()->kvCache().blocks(0, "loop_swa_kv");
        EXPECT_LT(std::count_if(blocks.begin(), blocks.end(), [](auto id) { return !isNullBlockIdx(id); }), 7);
    }
}

TEST_F(SystemPromptConstructorTest, testMultiTaskPromptConstruct) {
    SystemPromptConstructor constructor;
    KVCacheConfig           kv_cache_config;
    vector<int>             prompt_1         = {1, 2, 3};
    vector<int>             prompt_2         = {4, 5, 6, 7};
    kv_cache_config.multi_task_prompt_tokens = {{"1", prompt_1}, {"2", prompt_2}};
    CustomConfig config;
    auto         engine = createMockEngine(config);
    ASSERT_EQ(engine->resourceContext().cache_manager->freeBlocksNum(), 99);
    const_cast<ResourceContext*>(&engine->resourceContext())->reuse_cache = true;
    auto result_status =
        constructor.construct(kv_cache_config, engine.get(), engine->resourceContext().cache_manager.get(), true);
    ASSERT_EQ(result_status.ok(), true);
    auto result = result_status.value();
    ASSERT_EQ(result.size(), 2);
    // TODO(chanyin): last partial block will be wasted when need_release_resource is false
    ASSERT_EQ(engine->resourceContext().cache_manager->freeBlocksNum(), 95);  // 99 - (2 + 1) cached - 1 wasted

    const auto& item1 = result["1"];
    ASSERT_EQ(item1.prompt_tokens.size(), 3);
    ASSERT_FALSE(item1.group_block_ids.at("full").empty());
    ASSERT_EQ(item1.prompt_tokens, prompt_1);

    const auto& item2 = result["2"];
    ASSERT_EQ(item2.prompt_tokens.size(), 4);
    ASSERT_FALSE(item2.group_block_ids.at("full").empty());
    ASSERT_EQ(item2.prompt_tokens, prompt_2);
}

TEST_F(SystemPromptConstructorTest, testMultiGroupPromptPreservesEveryTaggedRow) {
    auto engine  = createFocusedEngine<NormalEngine>(128, 4096, /*multi_group=*/true);
    auto manager = engine->resourceContext().cache_manager;
    ASSERT_EQ(manager->cacheConfig().group("first").policy.group_type, CacheGroupType::FULL);
    ASSERT_EQ(manager->cacheConfig().group("second").policy.group_type, CacheGroupType::SWA);
    ASSERT_TRUE(manager->cacheConfig().group("second").policy.enable_prefix_reuse);
    KVCacheConfig config;
    config.multi_task_prompt_tokens = {{"both", {1, 2, 3}}};
    SystemPromptConstructor constructor;
    auto                    result = constructor.construct(config, engine.get(), manager.get(), true);
    ASSERT_TRUE(result.ok()) << result.status();
    const auto& prompt = result->at("both");
    EXPECT_EQ(prompt.prompt_tokens, (std::vector<int>{1, 2, 3}));
    ASSERT_EQ(prompt.group_block_ids.size(), 2u);
    for (const auto& group : manager->cacheConfig().topology().groups()) {
        const auto& blocks = prompt.group_block_ids.at(group.tag);
        ASSERT_FALSE(blocks.empty()) << group.tag;
        const auto& pools = manager->coordinator_manager_->cacheGroups();
        auto        owner = std::find_if(
            pools.begin(), pools.end(), [&](const auto& candidate) { return candidate->tag() == group.tag; });
        ASSERT_NE(owner, pools.end());
        for (auto block : blocks) {
            EXPECT_GT((*owner)->blockPool()->refCount(block), 0u) << group.tag;
        }
    }
}

TEST_F(SystemPromptConstructorTest, testResidentInsertFailureFailsWarmupAndReleasesRequestOwnership) {
    const std::shared_ptr<NormalEngine>   engine         = createFocusedEngine<NormalEngine>();
    const std::shared_ptr<KVCacheManager> engine_manager = engine->resourceContext().cache_manager;
    const DeviceBlockPoolPtr pool = engine_manager->blockTreeCache()->groupSets().front()->devicePools().front();
    const size_t             request_blocks_before = pool->referencedBlocksNum();
    auto                     insert_manager = std::make_shared<KVCacheManager>(engine_manager->cacheConfig(), true);
    auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(insert_manager->cacheConfig());
    insert_manager->coordinator_manager_ = allocator;
    EXPECT_CALL(*allocator, insertIntoCache(testing::_, testing::_))
        .WillOnce(testing::Invoke([](const InsertInfo& info, size_t& resident_prefix_length) {
            EXPECT_TRUE(info.is_resident);
            resident_prefix_length = 0;
        }));
    KVCacheConfig config;
    config.multi_task_prompt_tokens = {{"blocked_prompt", {1, 2, 3}}};
    SystemPromptConstructor                                                   constructor;
    const absl::StatusOr<std::unordered_map<std::string, SystemPromptParams>> result =
        constructor.construct(config, engine.get(), insert_manager.get(), true);
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), absl::StatusCode::kFailedPrecondition);
    EXPECT_NE(result.status().message().find("blocked_prompt"), std::string::npos);
    EXPECT_EQ(pool->referencedBlocksNum(), request_blocks_before);
}

TEST_F(SystemPromptConstructorTest, testSecondTaskFailureReleasesEarlierRequestOwnership) {
    auto engine  = createFocusedEngine<FailSecondPreRunEngine>();
    auto manager = engine->resourceContext().cache_manager;
    ASSERT_NE(manager->blockTreeCache(), nullptr);
    const size_t free_before      = manager->freeBlocksNum();
    const size_t available_before = manager->availableBlocksNum();

    KVCacheConfig config;
    config.multi_task_prompt_tokens = {
        {"1", {1, 2, 3}},
        {"2", {1, 2, 4}},
    };

    SystemPromptConstructor constructor;
    const auto result = constructor.construct(config, engine.get(), manager.get(), /*insert_kv_cache=*/true);
    ASSERT_FALSE(result.ok());
    EXPECT_NE(result.status().message().find("injected second system prompt failure"), std::string::npos);

    // Failure releases request refs and the partial tail; the first prompt
    // remains resident with only the tree's CACHE ownership.
    EXPECT_EQ(manager->freeBlocksNum(), free_before - 1);
    ASSERT_EQ(manager->blockTreeCache()->groupSets().size(), 1u);
    EXPECT_EQ(manager->availableBlocksNum(), available_before);
    const DeviceBlockPoolPtr& pool = manager->blockTreeCache()->groupSets().front()->devicePools().front();
    EXPECT_EQ(pool->referencedBlocksNum(), 0u);
    EXPECT_EQ(pool->referencedBlocksNum(BlockTreeRefType::CACHE), 1u);
    EXPECT_EQ(manager->blockTreeCache()->getStats().device_heap_total_size, 0u);

    EXPECT_EQ(block_tree_cache_test::BlockTreeCacheTestPeer::dropBlocksForTest(
                  *manager->blockTreeCache(), /*num_blocks=*/100, Tier::DEVICE),
              0);
    EXPECT_EQ(manager->freeBlocksNum(), free_before - 1);
}

TEST_F(SystemPromptConstructorTest, testNormalEnginePreservesSchedulerReserveWithoutPrefillOverride) {
    auto engine = createFocusedEngine<NormalEngine>(/*max_context_batch_size=*/3, /*max_batch_tokens=*/17);

    auto manager = engine->resourceContext().cache_manager;
    ASSERT_NE(manager, nullptr);
    ASSERT_EQ(manager->freeBlocksNum(), 99u);
    EXPECT_EQ(manager->reserveBlocksNum(), 4u);

    auto resource = std::make_shared<BatchKVCacheResource>();
    resource->resetBatchSize(1);
    resource->initGroups(manager->cacheConfig().topologyPtr());
    auto input       = makeSystemPromptInput();
    input->input_ids = torch::arange(190, torch::kInt32);
    auto tokens      = std::make_shared<CompleteTokenIds>(1, 1, 198, manager->cacheConfig().seq_size_per_block);
    tokens->init(input);
    MallocInfo info{resource, tokens};
    info.reuse_cache         = false;
    info.enable_cache_lookup = false;

    ASSERT_TRUE(manager->malloc(info).success);
    EXPECT_EQ(resource->blocksNum(0, "full"), 95);
    EXPECT_EQ(manager->freeBlocksNum(), 4u);

    tokens->setSeqLength(198);
    ASSERT_TRUE(manager->malloc(info).success);
    EXPECT_EQ(resource->blocksNum(0, "full"), 99);
    EXPECT_EQ(manager->freeBlocksNum(), 0u);
    manager->free(FreeInfo{resource, tokens});
    EXPECT_EQ(manager->freeBlocksNum(), 99u);
}

TEST_F(SystemPromptConstructorTest, testNormalEngineWaitsForAllocatorObserverBeforeSystemPromptExecution) {
    auto engine         = createFocusedEngine<NormalEngine>();
    auto manager        = engine->resourceContext().cache_manager;
    auto real_allocator = manager->coordinator_manager_;
    auto context        = CountingReadyContext::create();
    auto mock_allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(manager->config_);

    ON_CALL(*mock_allocator, initMallocForCommonLen(testing::_))
        .WillByDefault(testing::Return(MallocResult{true, 0, 0, context}));
    ON_CALL(*mock_allocator, incrMalloc(testing::_)).WillByDefault(testing::Invoke([&](const MallocInfo& info) {
        return real_allocator->malloc(info);
    }));
    ON_CALL(*mock_allocator, free(testing::_)).WillByDefault(testing::Invoke([&](const FreeInfo& info) {
        real_allocator->free(info);
    }));
    ON_CALL(*mock_allocator, convertIndexToAddr(testing::_, testing::_))
        .WillByDefault(testing::Invoke(
            [&](int layer_id, int block_id) { return real_allocator->convertIndexToAddr(layer_id, block_id); }));
    ON_CALL(*mock_allocator, convertIndexToBuffer(testing::_, testing::_))
        .WillByDefault(testing::Invoke(
            [&](int layer_id, int block_id) { return real_allocator->convertIndexToBuffer(layer_id, block_id); }));
    ON_CALL(*mock_allocator, convertIndexToBuffer(testing::_, testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([&](int layer_id, int block_id, int partition_count, int partition_id) {
            return real_allocator->convertIndexToBuffer(layer_id, block_id, partition_count, partition_id);
        }));
    ON_CALL(*mock_allocator, allLayerCacheBase()).WillByDefault(testing::Invoke([&] {
        return real_allocator->allLayerCacheBase();
    }));
    ON_CALL(*mock_allocator, seqSizePerBlock()).WillByDefault(testing::Invoke([&] {
        return real_allocator->seqSizePerBlock();
    }));
    ON_CALL(*mock_allocator, singleBatchNeedBlocks(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([&](const BatchKVCacheResourcePtr& resource, int seq_len, int reserve_step) {
            return real_allocator->singleBatchNeedBlocks(resource, seq_len, reserve_step);
        }));

    manager->coordinator_manager_ = mock_allocator;
    auto stream_status            = engine->preRun(makeSystemPromptInput(), preRunMode::build_system_prompt);
    ASSERT_TRUE(stream_status.ok()) << stream_status.status();
    EXPECT_EQ(context->waitCalls(), 1u);
    EXPECT_EQ(stream_status.value()->streamCacheResource().allocator_load_context_, nullptr);

    stream_status.value().reset();
    manager->coordinator_manager_ = real_allocator;
}

}  // namespace rtp_llm
