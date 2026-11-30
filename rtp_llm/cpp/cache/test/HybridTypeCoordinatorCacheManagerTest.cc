#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/test/BlockPoolTestHelper.h"
#include "rtp_llm/cpp/cache/test/BlockTreeCacheAllocatorTestHelper.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/PerRankBlockTransferEngine.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferBatchAsyncContext.h"
#include "rtp_llm/cpp/config/ModelConfig.h"
#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace test {

using TestHybridTypeCoordinatorCacheManager = BlockTreeCacheTestAllocator<CoordinatorCacheManager>;

class PausableHybridPerRankBlockTransferEngine: public PerRankBlockTransferEngine {
public:
    explicit PausableHybridPerRankBlockTransferEngine(const std::vector<GroupSetPtr>& groups):
        PerRankBlockTransferEngine(groups) {}

    std::shared_ptr<TransferAsyncContext> executeBatch(TransferTask task) override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++submit_count_;
            if (released_) {
                return PerRankBlockTransferEngine::executeBatch(std::move(task));
            }
            auto context =
                std::make_shared<TransferBatchAsyncContext>(task.descriptors().size(), nullptr, task.completionProof());
            entered_     = true;
            pending_.push_back({std::move(task), context});
            cv_.notify_all();
            return context;
        }
    }

    bool waitUntilEnteredFor(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, timeout, [this] { return entered_; });
    }

    void release(ErrorInfo error = ErrorInfo::OkStatus()) {
        std::vector<PendingSubmit> pending;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            released_ = true;
            pending.swap(pending_);
            cv_.notify_all();
        }
        for (auto& submit : pending) {
            if (!error.ok()) {
                TransferResult result(error);
                result.buffer_safe = true;
                submit.context->complete(std::move(result));
                continue;
            }
            auto context = PerRankBlockTransferEngine::executeBatch(std::move(submit.task));
            context->waitDone();
            submit.context->complete(context->result());
        }
    }

    size_t submitCount() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return submit_count_;
    }

private:
    struct PendingSubmit {
        TransferTask                               task;
        std::shared_ptr<TransferBatchAsyncContext> context;
    };

    mutable std::mutex         mutex_;
    std::condition_variable    cv_;
    bool                       entered_{false};
    bool                       released_{false};
    size_t                     submit_count_{0};
    std::vector<PendingSubmit> pending_;
};

class ScopedHybridTransferRelease {
public:
    explicit ScopedHybridTransferRelease(std::shared_ptr<PausableHybridPerRankBlockTransferEngine> transfer_engine):
        transfer_engine_(std::move(transfer_engine)) {}

    ~ScopedHybridTransferRelease() {
        transfer_engine_->release();
    }

private:
    std::shared_ptr<PausableHybridPerRankBlockTransferEngine> transfer_engine_;
};

// Refcount tests also use the real load engine. Seed lower-tier records through
// the production store path so their footer matches the build's storage format.
static void initializeHostBlock(BlockTreeCache& cache, GroupSet& group, BlockIdxType host_block) {
    const auto device_blocks = block_tree_cache_test::allocateDeviceBlocksForTest(group, 1);
    ASSERT_EQ(device_blocks.size(), 1u);
    const auto result = cache.executeTransfer(block_transfer_engine_test::makeTransferTask(
        {TransferDescriptor::deviceToHost(group.groupSetId(), device_blocks.front(), host_block)}));
    block_tree_cache_test::unreferenceDeviceBlocksForTest(group, device_blocks);
    ASSERT_TRUE(result.ok()) << result.status.ToString();
}

static CacheConfig makeTinyHybridConfig(const std::string& full_tag = "full1") {
    auto config = makeSimpleHybridMhaCacheConfig(/*layer_num=*/4,
                                                 /*block_num=*/10,
                                                 /*tokens_per_block=*/4,
                                                 rtp_llm::DataType::TYPE_FP16,
                                                 /*group_layer_num=*/2,
                                                 /*local_head_num_kv=*/1,
                                                 /*size_per_head=*/1);
    auto groups = config.topology().groups();
    auto layers = config.topology().layers();
    for (auto& group : groups) {
        if (group.policy.group_type == CacheGroupType::FULL) {
            auto spec                       = group.spec->clone();
            spec->kernel_seq_size_per_block = 2;
            spec->tag                       = full_tag;
            group.spec                      = std::move(spec);
            for (auto& layer : layers) {
                std::replace(layer.group_tags.begin(), layer.group_tags.end(), group.tag, full_tag);
            }
            group.tag = full_tag;
        }
    }
    config.setTopology(std::move(groups), std::move(layers));
    return config;
}

static DeviceBlockPoolPtr poolForTag(const CoordinatorCacheManager& allocator, const std::string& tag) {
    for (const auto& group : allocator.cacheGroups()) {
        if (group->tag() == tag) {
            return group->blockPool();
        }
    }
    throw std::runtime_error("missing test pool for tag " + tag);
}

static const TaggedBlockIdPair* updateForTag(const std::vector<TaggedBlockIdPair>& mapping, const std::string& tag) {
    const auto found = std::find_if(mapping.begin(), mapping.end(), [&tag](const auto& entry) {
        return entry.tag == tag;
    });
    return found == mapping.end() ? nullptr : &*found;
}

static size_t groupSetIdForTag(const BlockTreeCache& cache, const std::string& tag) {
    for (const auto& group_set : cache.groupSets()) {
        const auto& tags = group_set->groupTags();
        if (std::find(tags.begin(), tags.end(), tag) != tags.end()) {
            return group_set->groupSetId();
        }
    }
    throw std::runtime_error("missing test group set for tag " + tag);
}

static BlockIndicesType allocateReferencedBlocks(const DeviceBlockPoolPtr& pool, size_t count) {
    auto blocks = pool->malloc(count).value();
    pool->incRef(blocks);
    return blocks;
}

static void setGroupBlockCounts(CacheConfig& config, size_t linear_count, size_t full_count) {
    auto groups = config.topology().groups();
    auto layers = config.topology().layers();
    for (auto& group : groups) {
        switch (group.policy.group_type) {
            case CacheGroupType::LINEAR:
                group.block_num = linear_count;
                break;
            case CacheGroupType::FULL:
                group.block_num = full_count;
                break;
            default:
                throw std::runtime_error("unsupported group type in setGroupBlockCounts for tag " + group.tag);
        }
    }
    config.setTopology(std::move(groups), std::move(layers));
}

static ModelConfig makeTinyModelConfig(uint32_t num_layers) {
    ModelConfig cfg;
    cfg.num_layers                   = static_cast<int64_t>(num_layers);
    cfg.max_seq_len                  = 128;
    cfg.hidden_size                  = 64;
    cfg.vocab_size                   = 1024;
    cfg.data_type                    = rtp_llm::DataType::TYPE_FP16;
    cfg.attn_config.head_num         = 2;
    cfg.attn_config.kv_head_num      = 2;
    cfg.attn_config.size_per_head    = 16;
    cfg.attn_config.tokens_per_block = 4;
    cfg.attn_config.use_mla          = false;
    cfg.attn_config.kv_cache_dtype   = KvCacheDataType::BASE;
    cfg.kv_cache_spec_descs.resize(num_layers);
    for (uint32_t i = 0; i < num_layers; ++i) {
        cfg.kv_cache_spec_descs[i].push_back(KVCacheSpecDesc{"full", KVCacheSpecType::MultiHeadAttention});
    }
    return cfg;
}

static KVCacheSpecPtr makeLinearSpecWithGlobalHeads(uint32_t key_heads, uint32_t value_heads, uint32_t tp) {
    LinearAttentionConfig linear_config;
    linear_config.linear_conv_kernel_dim = 2;
    linear_config.linear_key_head_dim    = 8;
    linear_config.linear_value_head_dim  = 8;
    linear_config.linear_num_key_heads   = static_cast<int>(key_heads);
    linear_config.linear_num_value_heads = static_cast<int>(value_heads);

    ParallelismConfig parallelism_config;
    parallelism_config.tp_size = tp;

    KVCacheSpecDesc desc;
    desc.tag        = "linear_test";
    desc.cache_type = KVCacheSpecType::LinearAttention;
    desc.dtype      = DataType::TYPE_FP16;

    SpecBuildContext ctx;
    ctx.dtype                   = DataType::TYPE_FP16;
    ctx.seq_size_per_block      = 1;
    ctx.linear_attention_config = &linear_config;
    ctx.parallelism_config      = &parallelism_config;
    return SpecBuilder::build(desc, ctx);
}

static void setHybridLayerDescs(ModelConfig& cfg, const std::vector<HybridAttentionType>& types) {
    cfg.hybrid_attention_config.enable_hybrid_attention = true;
    cfg.hybrid_attention_config.hybrid_attention_types  = types;
    cfg.kv_cache_spec_descs.assign(static_cast<size_t>(cfg.num_layers), {});
    for (size_t i = 0; i < types.size(); ++i) {
        if (types[i] == HybridAttentionType::LINEAR) {
            cfg.kv_cache_spec_descs[i].push_back(KVCacheSpecDesc{"linear", KVCacheSpecType::LinearAttention});
        } else {
            cfg.kv_cache_spec_descs[i].push_back(KVCacheSpecDesc{"full", KVCacheSpecType::MultiHeadAttention});
        }
    }
}

static void setHybridLayerDescsWithTags(ModelConfig&                            cfg,
                                        const std::vector<HybridAttentionType>& types,
                                        const std::vector<std::string>&         tags) {
    cfg.hybrid_attention_config.enable_hybrid_attention = true;
    cfg.hybrid_attention_config.hybrid_attention_types  = types;
    cfg.kv_cache_spec_descs.assign(static_cast<size_t>(cfg.num_layers), {});
    for (size_t i = 0; i < types.size(); ++i) {
        const auto cache_type = types[i] == HybridAttentionType::LINEAR ? KVCacheSpecType::LinearAttention :
                                                                          KVCacheSpecType::MultiHeadAttention;
        cfg.kv_cache_spec_descs[i].push_back(KVCacheSpecDesc{tags[i], cache_type});
    }
}

static CacheConfig makeTinyHybridMtpConfigByCreateSpConfig(SpeculativeType    sp_type     = SP_TYPE_MTP,
                                                           const std::string& propose_tag = "full",
                                                           int64_t            gen_num     = 2) {
    auto score_model_cfg   = makeTinyModelConfig(/*num_layers=*/4);
    auto propose_model_cfg = makeTinyModelConfig(/*num_layers=*/1);

    setHybridLayerDescs(score_model_cfg,
                        {HybridAttentionType::LINEAR,
                         HybridAttentionType::LINEAR,
                         HybridAttentionType::NONE,
                         HybridAttentionType::NONE});
    score_model_cfg.linear_attention_config.linear_conv_kernel_dim = 2;
    score_model_cfg.linear_attention_config.linear_key_head_dim    = 8;
    score_model_cfg.linear_attention_config.linear_value_head_dim  = 8;
    score_model_cfg.linear_attention_config.linear_num_key_heads   = 2;
    score_model_cfg.linear_attention_config.linear_num_value_heads = 2;
    propose_model_cfg.kv_cache_spec_descs[0][0].tag                = propose_tag;

    ParallelismConfig parallelism_cfg;
    parallelism_cfg.tp_size = 1;

    RuntimeConfig runtime_cfg;
    KVCacheConfig kv_cache_cfg;
    kv_cache_cfg.test_block_num = 8;

    SpeculativeExecutionConfig sp_cfg;
    sp_cfg.type              = sp_type;
    sp_cfg.gen_num_per_cycle = gen_num;

    auto       config              = CacheConfigCreator::createConfig(score_model_cfg,
                                                   parallelism_cfg,
                                                   kv_cache_cfg,
                                                   sp_cfg,
                                                   &propose_model_cfg,
                                                   /*is_mtp=*/true,
                                                   /*is_eagle=*/sp_type == SP_TYPE_EAGLE);
    const auto candidate_block_num = CacheConfigCreator::computeLocalBlockNum(
        config, score_model_cfg, runtime_cfg, kv_cache_cfg, parallelism_cfg, std::nullopt, sp_cfg);
    return rtp_llm::test::finalizeCacheConfig(std::move(config), candidate_block_num);
}

static CompleteTokenIdsPtr makeCompleteTokenIds(int batch_size, int seq_length, int seq_size_per_block) {
    auto complete_token_ids =
        std::make_shared<CompleteTokenIds>(batch_size, batch_size, seq_length + 64, seq_size_per_block);
    auto  input_ids  = torch::empty({(int64_t)seq_length}, torch::kInt32);
    auto* token_data = input_ids.data_ptr<int32_t>();
    for (int i = 0; i < seq_length; ++i) {
        token_data[i] = i + 1;
    }
    auto generate_input             = std::make_shared<GenerateInput>();
    generate_input->input_ids       = input_ids;
    generate_input->generate_config = std::make_shared<GenerateConfig>();
    complete_token_ids->init(generate_input);
    return complete_token_ids;
}

static BatchKVCacheResourcePtr
makeBatchResource(int batch_size, const CacheConfig& config, CacheKeysType keys, bool reorder_resource = false) {
    auto res = std::make_shared<BatchKVCacheResource>();
    res->resetBatchSize(batch_size);
    res->initGroups(config.topologyPtr());
    if (reorder_resource) {
        // Reordering topology is normalized back to canonical tag order. Install
        // an actual received row permutation in this test-owned resource instead;
        // shared holders and layer membership remain unchanged.
        for (int b = 0; b < batch_size; b += 2) {
            auto& rows = const_cast<GroupBlockIds&>(res->cacheResource(b).groupBlockIds());
            const auto tags = rows.orderedTags();
            std::reverse(rows.rows_.begin(), rows.rows_.end());
            for (size_t index = 0; index < tags.size(); ++index) {
                rows.tag_to_index_.at(tags[index]) = tags.size() - 1 - index;
            }
            rows.validate();
            EXPECT_NE(rows.orderedTags(), config.groupTags());
        }
    }
    for (int b = 0; b < batch_size; ++b) {
        res->setBatchCacheKeys(b, keys);
    }
    return res;
}

static int estimateBatchPeakForSingleSequence(const CoordinatorCacheManager& allocator,
                                              const BatchKVCacheResourcePtr& batch_resource,
                                              int                            seq_len,
                                              int                            remaining_tokens,
                                              int                            reserve_step,
                                              bool                           enable_reuse_cache,
                                              LinearCachePolicy linear_cache_policy = LinearCachePolicy::KEEP_HISTORY) {
    return allocator.estimateBatchPeakNeedBlocks(batch_resource,
                                                 seq_len,
                                                 /*common_seq_len=*/seq_len,
                                                 remaining_tokens,
                                                 reserve_step,
                                                 enable_reuse_cache,
                                                 /*target_batch_size=*/1,
                                                 linear_cache_policy);
}

static size_t countValidBlocks(const BlockIndicesType& blocks) {
    size_t n = 0;
    for (auto b : blocks) {
        if (!isNullBlockIdx(b)) {
            ++n;
        }
    }
    return n;
}

class HybridTypeCoordinatorCacheManagerTest: public ::testing::Test {
protected:
    void SetUp() override {
        rtp_llm::initLogger();
        createDevice();
    }
};

TEST_F(HybridTypeCoordinatorCacheManagerTest, CreateHybridConfigAllowsOnlyFullGroups) {
    auto cfg = makeTinyModelConfig(/*num_layers=*/2);
    setHybridLayerDescs(cfg, {HybridAttentionType::NONE, HybridAttentionType::NONE});

    ParallelismConfig parallelism_cfg;
    parallelism_cfg.tp_size = 1;
    auto cache_config       = CacheConfigCreator::createWarmupConfig(cfg, parallelism_cfg, /*gen_num_per_cycle=*/0);
    ASSERT_EQ(cache_config.groupNums(), 1);
    EXPECT_EQ(cache_config.group("full").policy.group_type, CacheGroupType::FULL);
    EXPECT_EQ(cache_config.group("full").tag, "full");
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MultipleFullGroupsPreserveBudgetAndIndependentCapacity) {
    auto cfg = makeTinyModelConfig(/*num_layers=*/3);
    setHybridLayerDescsWithTags(cfg,
                                {HybridAttentionType::NONE, HybridAttentionType::NONE, HybridAttentionType::NONE},
                                {"full", "full1", "full1"});
    KVCacheConfig options;
    options.kv_cache_mem_mb = 1;
    const ParallelismConfig parallelism;
    auto                    config = CacheConfigCreator::createConfig(cfg, parallelism, options);
    ASSERT_EQ(config.groupNums(), 2);
    EXPECT_EQ(config.layerIdsForGroup("full"), std::vector<int>({0}));
    EXPECT_EQ(config.layerIdsForGroup("full1"), std::vector<int>({1, 2}));
    const size_t bytes_per_coordinate =
        config.group("full").kvBlockStrideBytes() + 2 * config.group("full1").kvBlockStrideBytes();
    const auto blocks = CacheConfigCreator::computeLocalBlockNum(config, cfg, {}, options, parallelism);
    EXPECT_EQ(blocks, 1024u * 1024u / bytes_per_coordinate);

    config         = finalizeCacheConfig(std::move(config), 8);
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    auto first  = poolForTag(*allocator, "full");
    auto second = poolForTag(*allocator, "full1");
    ASSERT_NE(first, second);
    const auto initial = allocator->tokenCapacity(config.seq_size_per_block);
    EXPECT_EQ(initial.total_tokens,
              std::min(first->totalBlocksNum(), second->totalBlocksNum()) * config.seq_size_per_block);
    EXPECT_EQ(initial.available_tokens,
              std::min(first->availableBlocksNum(), second->availableBlocksNum()) * config.seq_size_per_block);
    const auto allocated = allocateReferencedBlocks(second, 2);
    EXPECT_EQ(allocator->tokenCapacity(config.seq_size_per_block).available_tokens,
              std::min(first->availableBlocksNum(), second->availableBlocksNum()) * config.seq_size_per_block);
    EXPECT_EQ(allocator->tokenCapacity(config.seq_size_per_block).available_tokens,
              initial.available_tokens - 2 * config.seq_size_per_block);
    second->decRef(allocated);
    EXPECT_EQ(allocator->tokenCapacity(config.seq_size_per_block).available_tokens, initial.available_tokens);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, CreateHybridConfigKeepsModelTokensPerBlock) {
    auto cfg = makeTinyModelConfig(/*num_layers=*/2);
    setHybridLayerDescs(cfg, {HybridAttentionType::NONE, HybridAttentionType::NONE});

    ParallelismConfig parallelism_cfg;
    parallelism_cfg.tp_size = 1;

    auto cache_config = CacheConfigCreator::createWarmupConfig(cfg, parallelism_cfg, /*gen_num_per_cycle=*/0);
    EXPECT_EQ(cache_config.seq_size_per_block, 4);
    ASSERT_EQ(cache_config.groupNums(), 1);
    EXPECT_EQ(cache_config.group("full").spec->seq_size_per_block, 4);
}

TEST(HybridCacheConfigTest, LinearSpecRejectsHeadsNotDivisibleByAttentionTp) {
    try {
        (void)makeLinearSpecWithGlobalHeads(/*key_heads=*/6, /*value_heads=*/8, /*tp=*/4);
        FAIL() << "expected non-divisible linear heads to be rejected";
    } catch (const std::runtime_error& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("tag=linear_test"), std::string::npos);
        EXPECT_NE(message.find("key=6 value=8 tp=4"), std::string::npos);
    }
}

TEST(HybridCacheConfigTest, LinearSpecRejectsInvalidValueToKeyHeadGrouping) {
    try {
        (void)makeLinearSpecWithGlobalHeads(/*key_heads=*/8, /*value_heads=*/4, /*tp=*/4);
        FAIL() << "expected invalid linear value/key head grouping to be rejected";
    } catch (const std::runtime_error& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("tag=linear_test"), std::string::npos);
        EXPECT_NE(message.find("key=8 value=4 tp=4"), std::string::npos);
    }
}

TEST(HybridCacheConfigTest, LinearSpecRejectsNonMultipleValueHeadsAfterTpValidation) {
    try {
        (void)makeLinearSpecWithGlobalHeads(/*key_heads=*/4, /*value_heads=*/6, /*tp=*/2);
        FAIL() << "expected non-multiple linear value/key head grouping to be rejected";
    } catch (const std::runtime_error& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("tag=linear_test"), std::string::npos);
        EXPECT_NE(message.find("key=4 value=6 tp=2"), std::string::npos);
    }
}

TEST(HybridCacheConfigTest, LinearSpecUsesTensorParallelLocalHeadsForBlockSizes) {
    const auto spec = makeLinearSpecWithGlobalHeads(/*key_heads=*/4, /*value_heads=*/8, /*tp=*/4);

    // local key/value heads are 1/2. With head dims 8 and conv kernel dim 2:
    // SSM = 2 * 8 * 8, convolution = (2 - 1) * (2 * 1 * 8 + 2 * 8).
    EXPECT_EQ(spec->k_block_size(), 128u);
    EXPECT_EQ(spec->v_block_size(), 32u);
    EXPECT_EQ(spec->block_size(), 160u);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, CreateConfigSupportsOneLinearIndependentPool) {
    auto cfg = makeTinyModelConfig(/*num_layers=*/2);
    setHybridLayerDescs(cfg, {HybridAttentionType::LINEAR, HybridAttentionType::LINEAR});
    cfg.linear_attention_config.linear_conv_kernel_dim = 2;
    cfg.linear_attention_config.linear_key_head_dim    = 8;
    cfg.linear_attention_config.linear_value_head_dim  = 8;
    cfg.linear_attention_config.linear_num_key_heads   = 2;
    cfg.linear_attention_config.linear_num_value_heads = 2;

    ParallelismConfig parallelism_cfg;
    parallelism_cfg.tp_size = 1;
    const auto config       = CacheConfigCreator::createWarmupConfig(cfg, parallelism_cfg, 0);
    ASSERT_EQ(config.groupNums(), 1);
    EXPECT_EQ(config.groupTags(), std::vector<std::string>{"linear"});
    EXPECT_EQ(config.group("linear").policy.group_type, CacheGroupType::LINEAR);
    EXPECT_EQ(config.layerIdsForGroup("linear"), std::vector<int>({0, 1}));
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, CreateConfigRejectsLinearDescriptorWithoutAttentionMetadata) {
    auto cfg                                            = makeTinyModelConfig(/*num_layers=*/1);
    cfg.hybrid_attention_config.enable_hybrid_attention = false;
    cfg.kv_cache_spec_descs = {{KVCacheSpecDesc{"linear", KVCacheSpecType::LinearAttention}}};
    cfg.linear_attention_config.linear_conv_kernel_dim = 2;
    cfg.linear_attention_config.linear_key_head_dim    = 8;
    cfg.linear_attention_config.linear_value_head_dim  = 8;
    cfg.linear_attention_config.linear_num_key_heads   = 2;
    cfg.linear_attention_config.linear_num_value_heads = 2;

    ParallelismConfig parallelism_cfg;
    parallelism_cfg.tp_size = 1;
    try {
        CacheConfigCreator::createWarmupConfig(cfg, parallelism_cfg, /*gen_num_per_cycle=*/0);
        FAIL() << "expected a linear-only single config to be rejected";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("hybrid_attention_types size"), std::string::npos);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, InitSupportsOnlyLinearGroupsWithIndependentPools) {
    auto cache_config = makeSimpleLinearCacheConfig(
        /*layer_num=*/2, /*block_num=*/4, /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_FP16);
    auto linear0 = makeLinearSpec("linear0", /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_FP16, 1, 1);
    auto linear1 = makeLinearSpec("linear1", /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_FP16, 1, 1);
    cache_config.fromGroupedSpecs(
        {linear0, linear1}, {{0}, {1}}, {CacheGroupType::LINEAR, CacheGroupType::LINEAR}, {"linear0", "linear1"});
    cache_config.finalizeBlockNums(/*baseline_block_num=*/4, RuntimeConfig{});
    ASSERT_EQ(cache_config.groupNums(), 2);

    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(cache_config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    ASSERT_EQ(allocator->groupBlockPools().size(), 2u);
    EXPECT_NE(poolForTag(*allocator, "linear0"), poolForTag(*allocator, "linear1"));
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, TopologyRejectsSpecPolicyTypeMismatch) {
    auto config = makeSimpleLinearCacheConfig(
        /*layer_num=*/1, /*block_num=*/4, /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_FP16);
    auto groups      = config.topology().groups();
    auto layers      = config.topology().layers();
    groups[0].policy = defaultCacheGroupPolicy(CacheGroupType::FULL);
    EXPECT_THROW(config.setTopology(std::move(groups), std::move(layers)), std::runtime_error);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, TopologyRejectsUnknownLayerTag) {
    auto config = makeTinyHybridConfig();
    auto groups = config.topology().groups();
    auto layers = config.topology().layers();
    layers[0].group_tags.push_back("missing");

    EXPECT_THROW(config.setTopology(std::move(groups), std::move(layers)), std::runtime_error);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, TopologyRejectsMissingLayerTagMapping) {
    auto config = makeTinyHybridConfig();
    auto groups = config.topology().groups();
    auto layers = config.topology().layers();
    layers[0].group_tags.clear();

    EXPECT_THROW(config.setTopology(std::move(groups), std::move(layers)), std::runtime_error);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, CreateHybridConfigUsesCanonicalTagOrder) {
    auto cfg = makeTinyModelConfig(/*num_layers=*/8);
    setHybridLayerDescsWithTags(cfg,
                                {HybridAttentionType::LINEAR,
                                 HybridAttentionType::LINEAR,
                                 HybridAttentionType::LINEAR,
                                 HybridAttentionType::NONE,
                                 HybridAttentionType::LINEAR,
                                 HybridAttentionType::LINEAR,
                                 HybridAttentionType::LINEAR,
                                 HybridAttentionType::NONE},
                                {"linear0", "linear0", "linear1", "full", "linear1", "linear2", "linear2", "full"});
    cfg.linear_attention_config.linear_conv_kernel_dim = 2;
    cfg.linear_attention_config.linear_key_head_dim    = 8;
    cfg.linear_attention_config.linear_value_head_dim  = 8;
    cfg.linear_attention_config.linear_num_key_heads   = 2;
    cfg.linear_attention_config.linear_num_value_heads = 2;

    ParallelismConfig parallelism_cfg;
    parallelism_cfg.tp_size = 1;
    auto cache_config       = CacheConfigCreator::createWarmupConfig(cfg, parallelism_cfg, /*gen_num_per_cycle=*/0);

    std::vector<std::string>    expected_tags{"full", "linear0", "linear1", "linear2"};
    std::vector<CacheGroupType> expected_types{
        CacheGroupType::FULL, CacheGroupType::LINEAR, CacheGroupType::LINEAR, CacheGroupType::LINEAR};
    std::vector<int> expected_full{3, 7};
    std::vector<int> expected_linear0{0, 1};
    std::vector<int> expected_linear1{2, 4};
    std::vector<int> expected_linear2{5, 6};

    ASSERT_EQ(cache_config.groupNums(), 4);
    EXPECT_EQ(publishedGroupTags(cache_config.topology()), expected_tags);
    EXPECT_EQ(publishedGroupTypes(cache_config.topology()), expected_types);
    EXPECT_EQ(cache_config.layerIdsForGroup("linear0"), expected_linear0);
    EXPECT_EQ(cache_config.layerIdsForGroup("linear1"), expected_linear1);
    EXPECT_EQ(cache_config.layerIdsForGroup("full"), expected_full);
    EXPECT_EQ(cache_config.layerIdsForGroup("linear2"), expected_linear2);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, CreateHybridConfigKeepsExplicitPhysicallyHeterogeneousLinearTags) {
    auto cfg = makeTinyModelConfig(/*num_layers=*/4);
    setHybridLayerDescsWithTags(cfg,
                                {HybridAttentionType::LINEAR,
                                 HybridAttentionType::LINEAR,
                                 HybridAttentionType::NONE,
                                 HybridAttentionType::NONE},
                                {"recurrent_state", "convolution_state", "full", "full"});
    cfg.linear_attention_config.linear_conv_kernel_dim = 2;
    cfg.linear_attention_config.linear_key_head_dim    = 8;
    cfg.linear_attention_config.linear_value_head_dim  = 8;
    cfg.linear_attention_config.linear_num_key_heads   = 2;
    cfg.linear_attention_config.linear_num_value_heads = 2;
    cfg.kv_cache_spec_descs[0][0].dtype                = DataType::TYPE_FP16;
    cfg.kv_cache_spec_descs[1][0].dtype                = DataType::TYPE_FP32;

    ParallelismConfig parallelism_cfg;
    auto              config = CacheConfigCreator::createWarmupConfig(cfg, parallelism_cfg, /*gen_num_per_cycle=*/0);

    ASSERT_EQ(config.groupNums(), 3);
    EXPECT_EQ(publishedGroupTags(config.topology()),
              (std::vector<std::string>{"convolution_state", "full", "recurrent_state"}));
    EXPECT_TRUE(config.group("recurrent_state").policy.enable_prefix_reuse);
    EXPECT_TRUE(config.group("convolution_state").policy.enable_prefix_reuse);
    EXPECT_EQ(config.group("recurrent_state").spec->memoryLayoutDType(), DataType::TYPE_FP16);
    EXPECT_EQ(config.group("convolution_state").spec->memoryLayoutDType(), DataType::TYPE_FP32);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, CreateHybridConfigRejectsDifferentLayoutsUnderOneLinearTag) {
    auto cfg = makeTinyModelConfig(/*num_layers=*/4);
    setHybridLayerDescsWithTags(cfg,
                                {HybridAttentionType::LINEAR,
                                 HybridAttentionType::LINEAR,
                                 HybridAttentionType::NONE,
                                 HybridAttentionType::NONE},
                                {"linear", "linear", "full", "full"});
    cfg.linear_attention_config.linear_conv_kernel_dim = 2;
    cfg.linear_attention_config.linear_key_head_dim    = 8;
    cfg.linear_attention_config.linear_value_head_dim  = 8;
    cfg.linear_attention_config.linear_num_key_heads   = 2;
    cfg.linear_attention_config.linear_num_value_heads = 2;
    cfg.kv_cache_spec_descs[0][0].dtype                = DataType::TYPE_FP16;
    cfg.kv_cache_spec_descs[1][0].dtype                = DataType::TYPE_BF16;

    ParallelismConfig parallelism_cfg;
    EXPECT_THROW((void)CacheConfigCreator::createWarmupConfig(cfg, parallelism_cfg, /*gen_num_per_cycle=*/0),
                 std::runtime_error);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, InitAndAddressLookupSmoke) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    EXPECT_EQ(allocator->seqSizePerBlock(), 4);
    EXPECT_EQ(allocator->totalBlocksNum(),
              (config.group("linear").block_num - 1) + (config.group("full1").block_num - 1));
    EXPECT_EQ(allocator->freeBlocksNum(),
              (config.group("linear").block_num - 1) + (config.group("full1").block_num - 1));

    const std::vector<SingleTypeCacheManagerPtr> groups = allocator->cacheGroups();
    ASSERT_GT(groups.size(), 1u);
    const std::vector<CachePoolMetrics> metrics_list = allocator->poolMetrics();
    ASSERT_EQ(metrics_list.size(), 2u);
    EXPECT_NE(poolForTag(*allocator, "linear"), poolForTag(*allocator, "full1"));
    for (const auto& metrics_data : metrics_list) {
        EXPECT_EQ(metrics_data.used_blocks, metrics_data.total_blocks - metrics_data.free_blocks);
        EXPECT_EQ(metrics_data.free_blocks, config.group(metrics_data.pool_name).block_num - 1);
    }

    // Should be able to fetch address for any global layer and non-zero block id.
    auto addr0 = allocator->convertIndexToAddr(/*layer_id=*/0, /*block_id=*/1);
    auto addr3 = allocator->convertIndexToAddr(/*layer_id=*/3, /*block_id=*/1);
    EXPECT_NE(addr0.kv_addr, nullptr);
    EXPECT_NE(addr3.kv_addr, nullptr);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, ConvertToGlobalLayerIdHybridNoMtp) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);

    EXPECT_EQ(allocator->convertToGlobalLayerId(/*model_id=*/0, /*local_layer_id=*/0), 0u);
    EXPECT_EQ(allocator->convertToGlobalLayerId(/*model_id=*/0, /*local_layer_id=*/3), 3u);
    EXPECT_EQ(allocator->convertToGlobalLayerId(/*model_id=*/0, /*local_layer_id=*/4),
              std::numeric_limits<uint32_t>::max());

    // no mtp sub-model
    EXPECT_EQ(allocator->convertToGlobalLayerId(/*model_id=*/1, /*local_layer_id=*/0),
              std::numeric_limits<uint32_t>::max());
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, ConvertToGlobalLayerIdHybridWithMtpSubConfigs) {
    auto config    = makeTinyHybridMtpConfigByCreateSpConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);

    ASSERT_EQ(config.mtp_sub_configs.size(), 2u);
    for (size_t mtp_id = 0; mtp_id < config.mtp_sub_configs.size(); ++mtp_id) {
        const auto& sub = config.mtp_sub_configs[mtp_id];
        ASSERT_NE(sub, nullptr);
        ASSERT_EQ(sub->groupNums(), 2);
        std::vector<std::string> expected_tags{"full", "linear"};
        EXPECT_EQ(publishedGroupTags(sub->topology()), expected_tags);
        ASSERT_EQ(sub->layerIdsForGroup("full").size(), 1u);
        EXPECT_EQ(sub->layerIdsForGroup("full")[0], 0);
        EXPECT_TRUE(sub->layerIdsForGroup("linear").empty());
    }

    EXPECT_EQ(allocator->convertToGlobalLayerId(/*model_id=*/0, /*local_layer_id=*/2), 2u);
    EXPECT_EQ(allocator->convertToGlobalLayerId(/*model_id=*/1, /*local_layer_id=*/0), 4u);
    EXPECT_EQ(allocator->convertToGlobalLayerId(/*model_id=*/2, /*local_layer_id=*/0), 5u);
    EXPECT_EQ(allocator->convertToGlobalLayerId(/*model_id=*/2, /*local_layer_id=*/1),
              std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(allocator->convertToGlobalLayerId(/*model_id=*/3, /*local_layer_id=*/0),
              std::numeric_limits<uint32_t>::max());
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, EagleMapsSoleDefaultFullDraftGroupToUniqueFullTargetGroup) {
    auto config = makeTinyHybridMtpConfigByCreateSpConfig(SP_TYPE_EAGLE, "default");

    ASSERT_EQ(config.mtp_sub_configs.size(), 1u);
    const auto& sub_config = config.mtp_sub_configs[0];
    ASSERT_NE(sub_config, nullptr);
    EXPECT_EQ(publishedGroupTags(sub_config->topology()), publishedGroupTags(config.topology()));

    EXPECT_EQ(sub_config->groupForLayer(0, "full").tag, "full");
    EXPECT_EQ(sub_config->layerIdsForGroup(sub_config->topology().group("full").tag), std::vector<int>({0}));
    EXPECT_EQ(sub_config->group("full").spec->tag, "full");
    EXPECT_EQ(sub_config->group("full").spec->type, KVCacheSpecType::MultiHeadAttention);

    EXPECT_TRUE(sub_config->layerIdsForGroup(sub_config->topology().group("linear").tag).empty());

    auto manager = std::make_shared<KVCacheManager>(config);
    ASSERT_TRUE(manager->init());
    const auto layout = manager->getMTPModuleGroupedCacheLayerLayout(0);
    EXPECT_TRUE(layout.at("full", 0).kv_addr.defined());
    EXPECT_TRUE(layout.group("linear").empty());
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MtpMapsDefaultFullDraftGroupForEveryModule) {
    auto config = makeTinyHybridMtpConfigByCreateSpConfig(SP_TYPE_MTP, "default", /*gen_num=*/2);

    ASSERT_EQ(config.mtp_sub_configs.size(), 2u);
    EXPECT_EQ(config.layerIdsForGroup(config.topology().group("full").tag), std::vector<int>({2, 3, 4, 5}));
    for (size_t module_index = 0; module_index < config.mtp_sub_configs.size(); ++module_index) {
        const auto& sub_config = config.mtp_sub_configs[module_index];
        ASSERT_NE(sub_config, nullptr);
        EXPECT_EQ(publishedGroupTags(sub_config->topology()), publishedGroupTags(config.topology()));
        EXPECT_EQ(sub_config->layerIdsForGroup(sub_config->topology().group("full").tag), std::vector<int>({0}));
        EXPECT_TRUE(sub_config->layerIdsForGroup(sub_config->topology().group("linear").tag).empty());
        EXPECT_EQ(config.groupForLayer(static_cast<int>(4 + module_index), "full").tag, "full");
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, CreateSpConfigPreservesQwenPackingAlignmentForFullMtpLayers) {
    auto score_model_cfg   = makeTinyModelConfig(/*num_layers=*/8);
    auto propose_model_cfg = makeTinyModelConfig(/*num_layers=*/1);

    setHybridLayerDescs(score_model_cfg,
                        {HybridAttentionType::LINEAR,
                         HybridAttentionType::LINEAR,
                         HybridAttentionType::LINEAR,
                         HybridAttentionType::NONE,
                         HybridAttentionType::LINEAR,
                         HybridAttentionType::LINEAR,
                         HybridAttentionType::LINEAR,
                         HybridAttentionType::NONE});
    score_model_cfg.linear_attention_config.linear_conv_kernel_dim = 2;
    score_model_cfg.linear_attention_config.linear_key_head_dim    = 8;
    score_model_cfg.linear_attention_config.linear_value_head_dim  = 8;
    score_model_cfg.linear_attention_config.linear_num_key_heads   = 2;
    score_model_cfg.linear_attention_config.linear_num_value_heads = 2;

    ParallelismConfig parallelism_cfg;
    parallelism_cfg.tp_size = 1;

    RuntimeConfig runtime_cfg;
    KVCacheConfig kv_cache_cfg;
    kv_cache_cfg.test_block_num = 8;

    SpeculativeExecutionConfig sp_cfg;
    sp_cfg.type              = SP_TYPE_MTP;
    sp_cfg.gen_num_per_cycle = 2;

    CacheConfig config;
    ASSERT_NO_THROW({
        config                         = CacheConfigCreator::createConfig(score_model_cfg,
                                                  parallelism_cfg,
                                                  kv_cache_cfg,
                                                  sp_cfg,
                                                  &propose_model_cfg,
                                                  /*is_mtp=*/true,
                                                  /*is_eagle=*/false);
        const auto candidate_block_num = CacheConfigCreator::computeLocalBlockNum(
            config, score_model_cfg, runtime_cfg, kv_cache_cfg, parallelism_cfg, std::nullopt, sp_cfg);
        config = rtp_llm::test::finalizeCacheConfig(std::move(config), candidate_block_num);
    });

    EXPECT_EQ(publishedGroupTags(config.topology()), std::vector<std::string>({"full", "linear"}));
    EXPECT_EQ(config.layerIdsForGroup("full").size(), 4u);
    ASSERT_EQ(config.mtp_sub_configs.size(), 2u);

    EXPECT_EQ(config.layerIdsForGroup(config.topology().group("full").tag), std::vector<int>({3, 7, 8, 9}));
    EXPECT_EQ(config.groupForLayer(8, "full").tag, "full");
    EXPECT_EQ(config.groupForLayer(9, "full").tag, "full");

    for (const auto& sub_config : config.mtp_sub_configs) {
        ASSERT_NE(sub_config, nullptr);
        EXPECT_EQ(publishedGroupTags(sub_config->topology()), std::vector<std::string>({"full", "linear"}));
        EXPECT_EQ(sub_config->layerIdsForGroup(sub_config->topology().group("full").tag), std::vector<int>({0}));
        EXPECT_TRUE(sub_config->layerIdsForGroup(sub_config->topology().group("linear").tag).empty());
    }

    auto manager = std::make_shared<KVCacheManager>(config);
    ASSERT_TRUE(manager->init());
    auto allocator = std::dynamic_pointer_cast<CoordinatorCacheManager>(manager->coordinator_manager_);
    ASSERT_NE(allocator, nullptr);
    ASSERT_EQ(allocator->groupBlockPools().size(), 2u);
    const auto full_pool_config =
        DeviceBlockPoolConfigHelper::createConfigForGroup(config, config.topology().group("full"));
    const auto& full_layouts = full_pool_config.memory_layouts;
    ASSERT_EQ(full_layouts.size(), 3u);
    EXPECT_EQ(full_layouts[0].layer_num, 2u);
    EXPECT_EQ(full_layouts[1].layer_num, 1u);
    EXPECT_EQ(full_layouts[2].layer_num, 1u);
    const auto linear_pool_config =
        DeviceBlockPoolConfigHelper::createConfigForGroup(config, config.topology().group("linear"));
    const auto& linear_layouts = linear_pool_config.memory_layouts;
    ASSERT_EQ(linear_layouts.size(), 1u);
    EXPECT_EQ(linear_layouts[0].layer_num, 6u);
    EXPECT_EQ(poolForTag(*allocator, "full")->getTotalSizeBytes(), full_pool_config.total_size_bytes);
    EXPECT_EQ(poolForTag(*allocator, "linear")->getTotalSizeBytes(), linear_pool_config.total_size_bytes);
    EXPECT_EQ(poolForTag(*allocator, "full")->allLayerCacheBase().size(), 4u);
    EXPECT_EQ(poolForTag(*allocator, "linear")->allLayerCacheBase().size(), 6u);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MergeMtpAliasesCompatibleDefaultMlaGroup) {
    auto main_config    = makeSingleLayerCacheConfig(makeResolvedMlaSpec(DataType::TYPE_FP16,
                                                                      /*kv_lora_rank=*/1,
                                                                      /*rope_head_dim=*/1,
                                                                      /*seq_size_per_block=*/4,
                                                                      "full"),
                                                  CacheGroupType::FULL);
    auto propose_config = makeSingleLayerCacheConfig(makeResolvedMlaSpec(DataType::TYPE_FP16,
                                                                         /*kv_lora_rank=*/1,
                                                                         /*rope_head_dim=*/1,
                                                                         /*seq_size_per_block=*/4,
                                                                         "default"),
                                                     CacheGroupType::FULL);

    const auto sub_config = main_config.mergeMTPModule(propose_config, /*module_index=*/0, /*main_layer_num=*/1);
    ASSERT_NE(sub_config, nullptr);
    EXPECT_EQ(publishedGroupTags(sub_config->topology()), std::vector<std::string>({"full"}));
    EXPECT_EQ(sub_config->group("full").spec->type, KVCacheSpecType::MultiHeadLatentAttention);
    EXPECT_EQ(sub_config->group("full").spec->tag, "full");
    EXPECT_EQ(sub_config->layerIdsForGroup("full"), std::vector<int>({0}));
    EXPECT_EQ(main_config.layerIdsForGroup("full"), std::vector<int>({0, 1}));
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MergeMtpRejectsAmbiguousDefaultFullGroupAlias) {
    CacheConfig main_config;
    main_config.layer_num = 2;
    main_config.fromGroupedSpecs(
        {makeMhaSpec("full0", 4, DataType::TYPE_FP16, 1, 1), makeMhaSpec("full1", 4, DataType::TYPE_FP16, 1, 1)},
        {{0}, {1}},
        {CacheGroupType::FULL, CacheGroupType::FULL},
        {"full0", "full1"});

    auto propose_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/1, /*block_num=*/4, /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_FP16);

    try {
        main_config.mergeMTPModule(propose_config, /*module_index=*/0, /*main_layer_num=*/2);
        FAIL() << "expected an ambiguous default FULL group mapping to be rejected";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("ambiguous default FULL group mapping"), std::string::npos);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MergeMtpDoesNotAliasDefaultFullGroupToLinearTarget) {
    auto main_config = makeSimpleLinearCacheConfig(
        /*layer_num=*/1, /*block_num=*/4, /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_FP16);
    auto propose_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/1, /*block_num=*/4, /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_FP16);

    try {
        main_config.mergeMTPModule(propose_config, /*module_index=*/0, /*main_layer_num=*/1);
        FAIL() << "expected a default FULL group without a compatible target to be rejected";
    } catch (const std::runtime_error& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("no compatible target group for sole propose tag=default"), std::string::npos);
        EXPECT_NE(message.find("tag=linear"), std::string::npos);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MergeMtpRejectsIncompatibleDefaultFullGroupAlias) {
    const auto expect_no_compatible_alias = [](CacheConfig target_config, const CacheConfig& propose_config) {
        try {
            target_config.mergeMTPModule(propose_config, /*module_index=*/0, /*main_layer_num=*/1);
            FAIL() << "expected an incompatible default FULL group alias to be rejected";
        } catch (const std::runtime_error& e) {
            const std::string message = e.what();
            EXPECT_NE(message.find("no compatible target group for sole propose tag=default"), std::string::npos);
            EXPECT_NE(message.find("target_groups=[{tag=full"), std::string::npos);
        }
    };

    auto target = makeSingleLayerCacheConfig(
        makeMhaSpec("full", /*tokens_per_block=*/4, DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/1),
        CacheGroupType::FULL);
    auto compatible_propose = makeSingleLayerCacheConfig(makeMhaSpec("default",
                                                                     /*tokens_per_block=*/4,
                                                                     DataType::TYPE_FP16,
                                                                     /*local_head_num_kv=*/1,
                                                                     /*size_per_head=*/1),
                                                         CacheGroupType::FULL);
    auto different_tokens   = makeSingleLayerCacheConfig(makeMhaSpec("default",
                                                                   /*tokens_per_block=*/8,
                                                                   DataType::TYPE_FP16,
                                                                   /*local_head_num_kv=*/1,
                                                                   /*size_per_head=*/1),
                                                       CacheGroupType::FULL);
    expect_no_compatible_alias(target, different_tokens);

    auto different_geometry = makeSingleLayerCacheConfig(makeMhaSpec("default",
                                                                     /*tokens_per_block=*/4,
                                                                     DataType::TYPE_FP16,
                                                                     /*local_head_num_kv=*/2,
                                                                     /*size_per_head=*/1),
                                                         CacheGroupType::FULL);
    expect_no_compatible_alias(target, different_geometry);

    auto mla_target = makeSingleLayerCacheConfig(makeResolvedMlaSpec(DataType::TYPE_FP16,
                                                                     /*kv_lora_rank=*/1,
                                                                     /*rope_head_dim=*/1,
                                                                     /*seq_size_per_block=*/4,
                                                                     "full"),
                                                 CacheGroupType::FULL);
    expect_no_compatible_alias(mla_target, compatible_propose);

    auto different_group_stride = compatible_propose;
    setGroupBlockLayout(different_group_stride,
                        {different_group_stride.group("default").tag},
                        {different_group_stride.group("default").block_num},
                        {different_group_stride.group("default").kvBlockStrideBytes() + 1},
                        {different_group_stride.group("default").kvScaleStrideBytes()});
    expect_no_compatible_alias(target, different_group_stride);

    auto target_with_different_policy    = target;
    auto target_policy                   = target_with_different_policy.group("full").policy;
    target_policy.explicit_block_num     = 2;
    target_policy.charge_to_paged_budget = true;
    setTestGroupPolicies(target_with_different_policy, {target_policy});
    expect_no_compatible_alias(target_with_different_policy, compatible_propose);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MergeMtpPrefersExactDefaultGroupMatch) {
    CacheConfig main_config;
    main_config.layer_num = 2;
    main_config.fromGroupedSpecs(
        {makeMhaSpec("default", 4, DataType::TYPE_FP16, 1, 1), makeMhaSpec("aux", 4, DataType::TYPE_FP16, 1, 1)},
        {{0}, {1}},
        {CacheGroupType::FULL, CacheGroupType::FULL},
        {"default", "aux"});

    auto propose_config = makeSingleLayerCacheConfig(makeMhaSpec("default",
                                                                 /*tokens_per_block=*/4,
                                                                 DataType::TYPE_FP16,
                                                                 /*local_head_num_kv=*/1,
                                                                 /*size_per_head=*/1),
                                                     CacheGroupType::FULL);

    const auto sub_config = main_config.mergeMTPModule(propose_config, /*module_index=*/0, /*main_layer_num=*/2);
    ASSERT_NE(sub_config, nullptr);
    EXPECT_EQ(publishedGroupTags(sub_config->topology()), std::vector<std::string>({"aux", "default"}));
    EXPECT_EQ(sub_config->layerIdsForGroup(sub_config->topology().group("default").tag), std::vector<int>({0}));
    EXPECT_TRUE(sub_config->layerIdsForGroup(sub_config->topology().group("aux").tag).empty());
    EXPECT_EQ(main_config.layerIdsForGroup(main_config.topology().group("default").tag), std::vector<int>({0, 2}));
    EXPECT_EQ(main_config.layerIdsForGroup(main_config.topology().group("aux").tag), std::vector<int>({1}));
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MergeMtpDoesNotAliasDefaultLinearProposeGroup) {
    auto main_config = makeSingleLayerCacheConfig(
        makeMhaSpec("full", /*tokens_per_block=*/4, DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/1),
        CacheGroupType::FULL);
    auto propose_config = makeSingleLayerCacheConfig(
        makeLinearSpec(
            "default", /*tokens_per_block=*/4, DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/1),
        CacheGroupType::LINEAR);

    try {
        main_config.mergeMTPModule(propose_config, /*module_index=*/0, /*main_layer_num=*/1);
        FAIL() << "expected a default Linear propose group not to use the FULL alias";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("unmapped draft cache group tag=default"), std::string::npos);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MergeMtpAliasErrorIdentifiesSourceAndTargetTags) {
    auto main_config = makeSingleGroupCacheConfig(
        makeMhaSpec("full", /*tokens_per_block=*/4, DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/1),
        CacheGroupType::FULL,
        /*layer_num=*/2,
        /*block_num=*/4);
    auto propose_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/2, /*block_num=*/4, /*tokens_per_block=*/4, DataType::TYPE_FP16);
    propose_config.layer_num = 3;

    try {
        main_config.mergeMTPModule(propose_config, /*module_index=*/0, /*main_layer_num=*/2);
        FAIL() << "expected incomplete aliased source layers to be rejected";
    } catch (const std::runtime_error& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("source_tag=default"), std::string::npos);
        EXPECT_NE(message.find("target_tag=full"), std::string::npos);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MergeMtpDoesNotAliasMultiGroupProposeConfig) {
    // Resolve the exact aux tag first so the rejection specifically proves
    // that a multi-group draft's default tag cannot alias the target full tag.
    CacheConfig main_config;
    main_config.layer_num = 1;
    main_config.fromGroupedSpecs(
        {makeMhaSpec("full", 4, DataType::TYPE_FP16, 1, 1), makeMhaSpec("aux", 4, DataType::TYPE_FP16, 1, 1)},
        {{0}, {0}},
        {CacheGroupType::FULL, CacheGroupType::FULL},
        {"full", "aux"});

    CacheConfig propose_config;
    propose_config.layer_num = 1;
    propose_config.fromGroupedSpecs(
        {makeMhaSpec("default", 4, DataType::TYPE_FP16, 1, 1), makeMhaSpec("aux", 4, DataType::TYPE_FP16, 1, 1)},
        {{0}, {0}},
        {CacheGroupType::FULL, CacheGroupType::FULL},
        {"default", "aux"});

    try {
        main_config.mergeMTPModule(propose_config, /*module_index=*/0, /*main_layer_num=*/1);
        FAIL() << "expected a multi-group propose config not to use the default alias";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("unmapped draft cache group tag=default"), std::string::npos);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MergeMtpAllowsUnequalIndependentGroupLayerCounts) {
    CacheConfig main_config;
    main_config.layer_num = 5;
    main_config.fromGroupedSpecs(
        {makeMhaSpec("full", 4, DataType::TYPE_FP16, 1, 1), makeLinearSpec("linear", 4, DataType::TYPE_FP16, 1, 1)},
        {{0, 1, 2}, {3, 4}},
        {CacheGroupType::FULL, CacheGroupType::LINEAR},
        {"full", "linear"});

    auto propose_config = makeSimpleLinearCacheConfig(
        /*layer_num=*/1, /*block_num=*/4, /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_FP16);
    auto sub_config = main_config.mergeMTPModule(propose_config, /*module_index=*/0, /*main_layer_num=*/5);
    ASSERT_NE(sub_config, nullptr);
    EXPECT_EQ(main_config.layerIdsForGroup("linear"), (std::vector<int>{3, 4, 5}));
    EXPECT_EQ(sub_config->layerIdsForGroup("linear"), (std::vector<int>{0}));
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MergeMtpRejectsPartialSourceAndDerivesOrderedLayers) {
    auto main_config = makeSimpleMhaCacheConfig(
        /*layer_num=*/2, /*block_num=*/4, /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_FP16);

    CacheConfig partial_source;
    partial_source.layer_num = 2;
    partial_source.fromGroupedSpecs(
        {makeMhaSpec("default", 4, DataType::TYPE_FP16, 1, 1), makeMhaSpec("aux", 4, DataType::TYPE_FP16, 1, 1)},
        {{0}, {1}},
        {CacheGroupType::FULL, CacheGroupType::FULL},
        {"default", "aux"});
    EXPECT_THROW(main_config.mergeMTPModule(partial_source, /*module_index=*/0, /*main_layer_num=*/2),
                 std::runtime_error);

    auto reordered_source = makeSimpleMhaCacheConfig(
        /*layer_num=*/2, /*block_num=*/4, /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_FP16);
    EXPECT_EQ(reordered_source.layerIdsForGroup("default"), (std::vector<int>{0, 1}));
    EXPECT_NO_THROW(main_config.mergeMTPModule(reordered_source, /*module_index=*/0, /*main_layer_num=*/2));
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MtpPhysicalSlotsDoNotAliasMainSlots) {
    auto config    = makeTinyHybridMtpConfigByCreateSpConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    const auto main0 = allocator->convertIndexToAddr(/*layer_id=*/2, /*block_id=*/1);
    const auto main1 = allocator->convertIndexToAddr(/*layer_id=*/3, /*block_id=*/1);
    const auto mtp0  = allocator->convertIndexToAddr(/*layer_id=*/4, /*block_id=*/1);
    const auto mtp1  = allocator->convertIndexToAddr(/*layer_id=*/5, /*block_id=*/1);
    ASSERT_NE(main0.kv_addr, nullptr);
    ASSERT_NE(main1.kv_addr, nullptr);
    ASSERT_NE(mtp0.kv_addr, nullptr);
    ASSERT_NE(mtp1.kv_addr, nullptr);
    EXPECT_NE(mtp0.kv_addr, main0.kv_addr);
    EXPECT_NE(mtp0.kv_addr, main1.kv_addr);
    EXPECT_NE(mtp1.kv_addr, main0.kv_addr);
    EXPECT_NE(mtp1.kv_addr, main1.kv_addr);
    EXPECT_NE(mtp0.kv_addr, mtp1.kv_addr);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, MtpLayoutProjectionRecountsActiveLayersAndKeepsEmptyPlaceholder) {
    auto config  = makeTinyHybridMtpConfigByCreateSpConfig();
    auto manager = std::make_shared<KVCacheManager>(config);
    ASSERT_TRUE(manager->init());

    const auto layout = manager->getMTPModuleGroupedCacheLayerLayout(0);
    ASSERT_EQ(layout.topology().layers().size(), 1u);
    EXPECT_EQ(layout.group("full").activeLayerCount(), 1u);
    EXPECT_FALSE(layout.group("full").empty());
    EXPECT_EQ(layout.group("linear").activeLayerCount(), 0u);
    EXPECT_TRUE(layout.group("linear").empty());
    EXPECT_TRUE(layout.at("full", 0).kv_addr.defined());
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, GetNeedBlocksUsesGroupGetNeedBlocksAndReuseFlag) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    // batch=2, seq_len=12 (3 resources), reserve_step=2
    auto token_ids = makeCompleteTokenIds(/*batch_size=*/2, /*seq_length=*/12, /*seq_size_per_block=*/4);
    token_ids->setReserveStep(2);

    // Reuse disabled: linear group keeps only tail for common blocks; decode reserve does not affect the Linear prefill
    // allocation. full group contributes common=3, extra=1.
    {
        auto       batch_res = makeBatchResource(/*batch_size=*/2, config, CacheKeysType{100, 101, 102, 103});
        MallocInfo info{batch_res, token_ids};
        info.enable_cache_lookup = false;
        info.reuse_cache         = false;
        // common_total = full(3) + linear(1) = 4
        // extra_total  = full(1) + linear(0) = 1
        // total = 4 + 2*1 = 6
        EXPECT_EQ(allocator->getNeedBlocks(info), 6);
    }

    // Reuse enabled but no existing blocks: linear group uses configured last n.
    {
        auto       batch_res = makeBatchResource(/*batch_size=*/2, config, CacheKeysType{100, 101, 102, 103});
        MallocInfo info{batch_res, token_ids};
        info.enable_cache_lookup = true;
        info.reuse_cache         = true;
        // full: common=3 extra=1
        // linear: common=2, extra=0
        // common_total = 3 + 2 = 5
        // Since #1574 the Linear prefill need excludes reserve slots, so the
        // LINEAR extra share is zero (extra_total = 1 + 0 = 1, total = 5 + 2*1 = 7).
        EXPECT_EQ(allocator->getNeedBlocks(info), 7);

        // PD decode tail-only disables only LINEAR reuse.  Its historical sparse
        // slots therefore cannot inflate admission; FULL keeps the same reuse
        // accounting and the demand returns to the no-linear-reuse total.
        info.pd_decode_linear_tail_only = true;
        EXPECT_EQ(allocator->getNeedBlocks(info), 6);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, TieredJoinedLoadMapsTargetsAcrossFullAndLinearGroups) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);

    KVCacheConfig tiered_config;
    tiered_config.enable_memory_cache  = true;
    tiered_config.memory_cache_size_mb = 1;
    allocator->setBlockTreeCacheConfigForTest(std::move(tiered_config));
    ASSERT_TRUE(allocator->init());

    const auto& cache = allocator->blockTreeCacheOwner();
    ASSERT_NE(cache, nullptr);

    const CacheKeysType                        cached_keys{100, 101};
    std::vector<std::vector<GroupSetResource>> slots(cached_keys.size(),
                                                     std::vector<GroupSetResource>(cache->groupSets().size()));
    for (const GroupSetPtr& group_set : cache->groupSets()) {
        ASSERT_NE(group_set->hostPool(), nullptr);
        for (size_t path_index = 0; path_index < cached_keys.size(); ++path_index) {
            const BlockIdxType source_block = group_set->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
            ASSERT_FALSE(isNullBlockIdx(source_block));
            ASSERT_NO_FATAL_FAILURE(initializeHostBlock(*cache, *group_set, source_block));
            slots[path_index][group_set->groupSetId()].host_block = source_block;
        }
    }
    ASSERT_TRUE(block_tree_cache_test::insertGroupSetResources(*cache, cached_keys, slots));

    auto transfer_engine = std::make_shared<PausableHybridPerRankBlockTransferEngine>(cache->groupSets());
    cache->transfer_dispatcher_->per_rank_engine_ = transfer_engine;
    ScopedHybridTransferRelease transfer_release(transfer_engine);

    const CacheKeysType request_keys{100, 101, 102};
    auto                first_resource = makeBatchResource(/*batch_size=*/1, config, request_keys);
    auto       first_tokens = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/9, /*seq_size_per_block=*/4);
    MallocInfo first_info{first_resource, first_tokens};
    first_info.enable_cache_lookup = true;
    first_info.reuse_cache         = true;
    MallocResult first_result      = allocator->malloc(first_info);
    ASSERT_TRUE(first_result.success);
    const auto first_context = std::dynamic_pointer_cast<LoadAsyncContext>(first_result.async_context);
    ASSERT_NE(first_context, nullptr);
    EXPECT_EQ(first_result.reuse_len, 0);

    EXPECT_EQ(first_resource->cacheResource(0).deviceReuseBlockNum(), 0u);
    EXPECT_EQ(first_context->matchedBlocks(), cached_keys.size());
    EXPECT_EQ(first_context->matchedBlocks(Tier::HOST), cached_keys.size());
    ASSERT_TRUE(transfer_engine->waitUntilEnteredFor(std::chrono::seconds(5)));

    const size_t expected_submit_count = cache->groupSets().size();

    auto       second_resource = makeBatchResource(/*batch_size=*/1, config, request_keys);
    auto       second_tokens   = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/9, /*seq_size_per_block=*/4);
    MallocInfo second_info{second_resource, second_tokens};
    second_info.enable_cache_lookup = true;
    second_info.reuse_cache         = true;
    MallocResult second_result      = allocator->malloc(second_info);
    ASSERT_TRUE(second_result.success);
    const auto second_context = std::dynamic_pointer_cast<LoadAsyncContext>(second_result.async_context);
    ASSERT_NE(second_context, nullptr);
    EXPECT_EQ(second_result.reuse_len, 0);

    EXPECT_EQ(second_resource->cacheResource(0).deviceReuseBlockNum(), 0u);
    ASSERT_EQ(second_context->loadDescs().size(), first_context->loadDescs().size());
    ASSERT_TRUE(std::all_of(second_context->joinedLoads().begin(),
                            second_context->joinedLoads().end(),
                            [](bool joined) { return joined; }));
    EXPECT_EQ(transfer_engine->submitCount(), expected_submit_count);

    for (size_t desc_index = 0; desc_index < second_context->loadDescs().size(); ++desc_index) {
        const TransferDescriptor& joined_desc = second_context->loadDescs()[desc_index];
        const auto                first_desc  = std::find_if(first_context->loadDescs().begin(),
                                             first_context->loadDescs().end(),
                                             [&joined_desc](const TransferDescriptor& desc) {
                                                 return desc.group_set_id == joined_desc.group_set_id
                                                        && desc.path_index == joined_desc.path_index;
                                             });
        ASSERT_NE(first_desc, first_context->loadDescs().end());
        EXPECT_EQ(joined_desc.target_blocks, first_desc->target_blocks);
    }

    ASSERT_EQ(config.group("linear").policy.group_type, CacheGroupType::LINEAR);
    ASSERT_EQ(config.group("full1").policy.group_type, CacheGroupType::FULL);
    const auto targetFor =
        [&](const std::shared_ptr<LoadAsyncContext>& context, const std::string& tag, size_t path_index) {
            for (const TransferDescriptor& desc : context->loadDescs()) {
                if (desc.path_index != path_index) {
                    continue;
                }
                const auto& group_tags = cache->groupSets()[desc.group_set_id]->groupTags();
                const auto  group_it   = std::find(group_tags.begin(), group_tags.end(), tag);
                if (group_it != group_tags.end()) {
                    return desc.target_blocks[static_cast<size_t>(group_it - group_tags.begin())];
                }
            }
            return NULL_BLOCK_IDX;
        };

    const BlockIdxType full_target_0   = targetFor(first_context, "full1", 0);
    const BlockIdxType full_target_1   = targetFor(first_context, "full1", 1);
    const BlockIdxType linear_target_1 = targetFor(first_context, "linear", 1);
    ASSERT_FALSE(isNullBlockIdx(full_target_0));
    ASSERT_FALSE(isNullBlockIdx(full_target_1));
    ASSERT_FALSE(isNullBlockIdx(linear_target_1));

    ASSERT_EQ(first_resource->blocks(0, "full1").size(), 3u);
    ASSERT_EQ(second_resource->blocks(0, "full1").size(), 3u);
    EXPECT_EQ(first_resource->blocks(0, "full1")[0], full_target_0);
    EXPECT_EQ(first_resource->blocks(0, "full1")[1], full_target_1);
    EXPECT_EQ(second_resource->blocks(0, "full1")[0], full_target_0);
    EXPECT_EQ(second_resource->blocks(0, "full1")[1], full_target_1);

    ASSERT_EQ(first_resource->blocks(0, "linear").size(), 3u);
    ASSERT_EQ(second_resource->blocks(0, "linear").size(), 3u);
    EXPECT_TRUE(isNullBlockIdx(first_resource->blocks(0, "linear")[0]));
    EXPECT_TRUE(isNullBlockIdx(second_resource->blocks(0, "linear")[0]));
    EXPECT_EQ(first_resource->blocks(0, "linear")[1], linear_target_1);
    EXPECT_EQ(second_resource->blocks(0, "linear")[1], linear_target_1);

    transfer_engine->release();
    first_context->waitDone();
    second_context->waitDone();
    ASSERT_TRUE(first_context->success());
    ASSERT_TRUE(second_context->success());
    EXPECT_EQ(transfer_engine->submitCount(), expected_submit_count);

    for (const TransferDescriptor& desc : first_context->loadDescs()) {
        const GroupSetPtr& group_set = cache->groupSets()[desc.group_set_id];
        ASSERT_EQ(desc.source_blocks.size(), 1u);
        EXPECT_FALSE(group_set->hostPool()->isAllocated(desc.source_blocks.front()));
        ASSERT_EQ(desc.target_blocks.size(), group_set->devicePools().size());
        for (size_t member_group_id = 0; member_group_id < desc.target_blocks.size(); ++member_group_id) {
            EXPECT_EQ(group_set->devicePools()[member_group_id]->refCount(desc.target_blocks[member_group_id]), 3u);
        }
    }

    allocator->free(FreeInfo{first_resource, first_tokens});
    allocator->free(FreeInfo{second_resource, second_tokens});
    for (const TransferDescriptor& desc : first_context->loadDescs()) {
        const GroupSetPtr& group_set = cache->groupSets()[desc.group_set_id];
        for (size_t member_group_id = 0; member_group_id < desc.target_blocks.size(); ++member_group_id) {
            EXPECT_EQ(group_set->devicePools()[member_group_id]->refCount(desc.target_blocks[member_group_id]), 1u);
        }
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, DeviceLoadSourceMatchRefBecomesRequestRef) {
    for (bool fail_load : {false, true}) {
        SCOPED_TRACE(fail_load);
        auto config      = makeTinyHybridConfig();
        setGroupBlockCounts(config, 32, 32);
        auto allocator   = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);

        KVCacheConfig tiered_config;
        tiered_config.enable_memory_cache  = true;
        tiered_config.memory_cache_size_mb = 1;
        allocator->setBlockTreeCacheConfigForTest(std::move(tiered_config));
        ASSERT_TRUE(allocator->init());

        const auto& cache = allocator->blockTreeCacheOwner();
        ASSERT_NE(cache, nullptr);
        const CacheKeysType                                                         cached_keys{100, 101};
        std::vector<std::vector<GroupSetResource>>                                  slots(cached_keys.size(),
                                                         std::vector<GroupSetResource>(cache->groupSets().size()));
        std::vector<std::pair<GroupSetPtr, block_tree_cache_test::MultiNodeBlocks>> device_resources;
        for (const GroupSetPtr& group_set : cache->groupSets()) {
            const size_t group_set_id = group_set->groupSetId();
            if (group_set->groupType() == CacheGroupType::FULL) {
                auto blocks = block_tree_cache_test::allocateDeviceBlocksForTest(*group_set, cached_keys.size());
                ASSERT_EQ(blocks.size(), cached_keys.size());
                for (size_t path_index = 0; path_index < cached_keys.size(); ++path_index) {
                    slots[path_index][group_set_id].device_blocks = blocks[path_index];
                }
                device_resources.emplace_back(group_set, std::move(blocks));
            } else {
                ASSERT_NE(group_set->hostPool(), nullptr);
                for (size_t path_index = 0; path_index < cached_keys.size(); ++path_index) {
                    const BlockIdxType source_block =
                        group_set->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
                    ASSERT_FALSE(isNullBlockIdx(source_block));
                    ASSERT_NO_FATAL_FAILURE(initializeHostBlock(*cache, *group_set, source_block));
                    slots[path_index][group_set_id].host_block = source_block;
                }
            }
        }
        ASSERT_EQ(device_resources.size(), 1u);
        ASSERT_TRUE(block_tree_cache_test::insertGroupSetResources(*cache, cached_keys, slots));
        for (const auto& [group_set, blocks] : device_resources) {
            block_tree_cache_test::unreferenceDeviceBlocksForTest(*group_set, blocks);
        }

        auto transfer_engine = std::make_shared<PausableHybridPerRankBlockTransferEngine>(cache->groupSets());
        cache->transfer_dispatcher_->per_rank_engine_ = transfer_engine;
        ScopedHybridTransferRelease transfer_release(transfer_engine);

        const CacheKeysType request_keys{100, 101, 102};
        auto                request_resource = makeBatchResource(/*batch_size=*/1, config, request_keys);
        auto       request_tokens = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/9, /*seq_size_per_block=*/4);
        MallocInfo malloc_info{request_resource, request_tokens};
        malloc_info.enable_cache_lookup = true;
        malloc_info.reuse_cache         = true;

        MallocResult malloc_result = allocator->malloc(malloc_info);
        ASSERT_TRUE(malloc_result.success);
        const auto load_context = std::dynamic_pointer_cast<LoadAsyncContext>(malloc_result.async_context);
        ASSERT_NE(load_context, nullptr);
        ASSERT_TRUE(transfer_engine->waitUntilEnteredFor(std::chrono::seconds(5)));

        size_t device_source_descs = 0;
        for (size_t desc_index = 0; desc_index < load_context->loadDescs().size(); ++desc_index) {
            const TransferDescriptor& desc = load_context->loadDescs()[desc_index];
            if (desc.source_tier != Tier::DEVICE || load_context->joinedLoads()[desc_index]) {
                continue;
            }
            ++device_source_descs;
            const GroupSetPtr& group_set = cache->groupSets()[desc.group_set_id];
            ASSERT_EQ(desc.source_blocks.size(), group_set->devicePools().size());
            for (size_t member_group_id = 0; member_group_id < desc.source_blocks.size(); ++member_group_id) {
                EXPECT_EQ(group_set->devicePools()[member_group_id]->refCount(desc.source_blocks[member_group_id]), 2u);
            }
        }
        EXPECT_EQ(device_source_descs, cached_keys.size());

        if (fail_load) {
            // A second request joins the pending host load, sharing its device target.
            auto       joined_resource = makeBatchResource(/*batch_size=*/1, config, request_keys);
            MallocInfo joined_info{joined_resource, request_tokens};
            joined_info.enable_cache_lookup = true;
            joined_info.reuse_cache         = true;
            auto joined_result              = allocator->malloc(joined_info);
            ASSERT_TRUE(joined_result.success);
            auto joined_context = std::dynamic_pointer_cast<LoadAsyncContext>(joined_result.async_context);
            ASSERT_NE(joined_context, nullptr);
            ASSERT_TRUE(std::any_of(joined_context->joinedLoads().begin(),
                                    joined_context->joinedLoads().end(),
                                    [](bool joined) { return joined; }));

            // Model a recoverable TE queue timeout before any copy is submitted.
            transfer_engine->release(ErrorInfo(ErrorCode::DEADLINE_EXCEEDED, "transfer expired in TE worker queue"));
            load_context->waitDone();
            joined_context->waitDone();
            ASSERT_FALSE(load_context->success());
            ASSERT_FALSE(joined_context->success());
            ASSERT_EQ(malloc_result.reuse_len, 0);
            ASSERT_TRUE(allocator->detachSharedBlocksForRecompute(request_resource, malloc_result.reuse_len));
            ASSERT_TRUE(allocator->detachSharedBlocksForRecompute(joined_resource, joined_result.reuse_len));
            for (const auto& group : config.groupTags()) {
                const auto& blocks = request_resource->blocks(0, group);
                for (size_t pos = 0; pos < blocks.size(); ++pos) {
                    if (!isNullBlockIdx(blocks[pos])) {
                        EXPECT_NE(blocks[pos], joined_resource->blocks(0, group)[pos]);
                    }
                }
            }
            // Neither recomputing request may still use the FULL group's cached suffix.
            for (const auto& [group_set, blocks] : device_resources) {
                for (const auto& node_blocks : blocks) {
                    for (size_t member = 0; member < node_blocks.size(); ++member) {
                        EXPECT_EQ(group_set->devicePools()[member]->refCount(node_blocks[member]), 1u);
                    }
                }
            }
            allocator->free(FreeInfo{joined_resource, request_tokens});
        } else {
            transfer_engine->release();
            load_context->waitDone();
            ASSERT_TRUE(load_context->success());
        }
        allocator->free(FreeInfo{request_resource, request_tokens});

        for (const auto& [group_set, blocks] : device_resources) {
            for (size_t path_index = 0; path_index < blocks.size(); ++path_index) {
                for (size_t member_group_id = 0; member_group_id < blocks[path_index].size(); ++member_group_id) {
                    EXPECT_EQ(group_set->devicePools()[member_group_id]->refCount(blocks[path_index][member_group_id]),
                              1u);
                }
            }
        }
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, JointReuseUsesFullPrefixAndLinearTailOnly) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    // Config order: group_id=0 linear, group_id=1 full.
    const int linear_group_id = 0;
    const int full_group_id   = 1;

    // Seed through the allocator's normal insert path. First capture the resource
    // dependency chain, then deliberately replace it with inconsistent metadata:
    // BlockTree must derive topology only from the ordered cache keys.
    const CacheKeysType seed_keys{100, 101};
    auto                seed_resource = makeBatchResource(/*batch_size=*/1, config, seed_keys);
    seed_resource->cacheResource(0).setCacheKeys(seed_keys);
    const BlockDependenciesType generated_dependencies = seed_resource->cacheResource(0).blockDependencies();
    ASSERT_EQ(generated_dependencies.size(), seed_keys.size());
    for (size_t index = 0; index < generated_dependencies.size(); ++index) {
        EXPECT_EQ(generated_dependencies[index].ordinal, index);
        EXPECT_EQ(generated_dependencies[index].has_parent, index > 0);
        if (index > 0) {
            EXPECT_EQ(generated_dependencies[index].parent_key, seed_keys[index - 1]);
        }
    }

    std::vector<BlockIndicesType> seeded_blocks(static_cast<size_t>(config.groupNums()));
    const auto                    cache_groups = allocator->cacheGroups();
    ASSERT_EQ(cache_groups.size(), seeded_blocks.size());
    for (size_t group_id = 0; group_id < cache_groups.size(); ++group_id) {
        const auto allocated = cache_groups[group_id]->blockPool()->malloc(seed_keys.size());
        ASSERT_TRUE(allocated.has_value());
        ASSERT_EQ(allocated->size(), seed_keys.size());
        seeded_blocks[group_id] = *allocated;
        cache_groups[group_id]->blockPool()->incRef(seeded_blocks[group_id]);
        seed_resource->setBatchBlocks(0, config.groupTags()[group_id], seeded_blocks[group_id]);
    }
    seed_resource->cacheResource(0).setBlockDependencies(
        {BlockDependency{true, 9999, 41}, BlockDependency{false, 0, 7}});
    {
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{seed_resource, nullptr, /*is_resident=*/false}, resident_prefix_length);
    }
    for (size_t group_id = 0; group_id < cache_groups.size(); ++group_id) {
        cache_groups[group_id]->unreference(seeded_blocks[group_id]);
    }

    const auto tree_path = allocator->blockTreeCacheOwner()->tree()->findNode(seed_keys);
    ASSERT_EQ(tree_path.size(), seed_keys.size());
    for (size_t index = 0; index < tree_path.size(); ++index) {
        EXPECT_EQ(tree_path[index]->cache_key, seed_keys[index]);
        if (generated_dependencies[index].has_parent) {
            ASSERT_EQ(tree_path[index]->parent, tree_path[index - 1]);
            EXPECT_EQ(tree_path[index]->parent->cache_key, generated_dependencies[index].parent_key);
        } else {
            EXPECT_EQ(tree_path[index]->parent, allocator->blockTreeCacheOwner()->tree()->root());
        }
    }
    auto seeded_match = allocator->blockTreeCacheOwner()->match(seed_keys);
    ASSERT_EQ(seeded_match.matched_device_blocks, seed_keys.size());
    block_tree_cache_test::releaseRequestRefsForTest(*allocator->blockTreeCacheOwner(),
                                                     seeded_match.matched_device_resources);

    const auto& full_blocks   = seeded_blocks[static_cast<size_t>(full_group_id)];
    const auto& linear_blocks = seeded_blocks[static_cast<size_t>(linear_group_id)];

    // Request has 4 keys, but allocator drops the last for matching.
    auto batch_res = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{100, 101, 102, 103});
    // Enable device cache reuse for joint match.

    // seq_len=12 => 3 resources (4 tokens per block).
    auto token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/12, /*seq_size_per_block=*/4);

    MallocInfo info{batch_res, token_ids};
    info.enable_cache_lookup = true;
    auto result              = allocator->malloc(info);
    ASSERT_TRUE(result.success);

    // Full group: should reuse the first 2 blocks and allocate the third.
    const auto& full_out = batch_res->blocks(0, "full1");
    ASSERT_EQ(full_out.size(), 3u);
    EXPECT_EQ(full_out[0], full_blocks[0]);
    EXPECT_EQ(full_out[1], full_blocks[1]);
    EXPECT_FALSE(isNullBlockIdx(full_out[2]));

    // Linear group: only the tail resource of the reused prefix is filled; earlier resources stay NULL.
    const auto& linear_out = batch_res->blocks(0, "linear");
    ASSERT_EQ(linear_out.size(), 3u);
    EXPECT_TRUE(isNullBlockIdx(linear_out[0]));
    EXPECT_EQ(linear_out[1], linear_blocks.back());  // reused tail at pos=1
    EXPECT_FALSE(isNullBlockIdx(linear_out[2]));     // allocated tail for common length
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, DisableReuseKeepsOnlyLinearTailOnInitMalloc) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{100, 101, 102, 103});
    // Disable device cache reuse.

    auto token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/12, /*seq_size_per_block=*/4);

    MallocInfo info{batch_res, token_ids};
    info.enable_cache_lookup = false;
    info.reuse_cache         = false;
    auto result              = allocator->malloc(info);
    ASSERT_TRUE(result.success);

    // Linear group should keep the one active tail block across common length resources.
    const auto& linear_out = batch_res->blocks(0, "linear");
    ASSERT_EQ(linear_out.size(), 3u);
    EXPECT_TRUE(isNullBlockIdx(linear_out[0]));
    EXPECT_TRUE(isNullBlockIdx(linear_out[1]));
    EXPECT_FALSE(isNullBlockIdx(linear_out[2]));
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, DisableDeviceCacheSkipsReuseMatchAndAllocatesOnlyLinearTail) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    // Config order: group_id=0 linear, group_id=1 full.

    // Seed a complete tree path. Tree holds keep the cached blocks unavailable
    // for fresh allocation while device-cache matching is disabled below.
    CacheKeysType full_keys = {100, 101, 102};
    const auto    seeded    = seedCompleteBlockTreePath(allocator, full_keys);
    ASSERT_TRUE(seeded.success);
    const auto& full_blocks = seeded.blocks_by_tag.at("full1");
    ASSERT_EQ(full_blocks.size(), 3u);

    auto batch_res = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{100, 101, 102, 103});
    // Disable device cache reuse: allocator should skip reuse match even if cache exists.

    auto token_ids =
        makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/12, /*seq_size_per_block=*/4);  // 3 resources

    MallocInfo info{batch_res, token_ids};
    info.enable_cache_lookup = false;
    info.reuse_cache         = false;
    auto result              = allocator->malloc(info);
    ASSERT_TRUE(result.success);

    // Device cache disabled => must not reuse match.
    EXPECT_EQ(result.reuse_len, 0);

    // Full group should allocate fresh blocks (not reuse cached ones).
    const auto& full_out = batch_res->blocks(0, "full1");
    ASSERT_EQ(full_out.size(), 3u);
    EXPECT_FALSE(isNullBlockIdx(full_out[0]));
    EXPECT_FALSE(isNullBlockIdx(full_out[1]));
    EXPECT_FALSE(isNullBlockIdx(full_out[2]));
    EXPECT_NE(full_out[0], full_blocks[0]);
    EXPECT_NE(full_out[1], full_blocks[1]);
    EXPECT_NE(full_out[2], full_blocks[2]);

    // Linear group keeps the one active tail block (others NULL) when reuse is disabled.
    const auto& linear_out = batch_res->blocks(0, "linear");
    ASSERT_EQ(linear_out.size(), 3u);
    EXPECT_TRUE(isNullBlockIdx(linear_out[0]));
    EXPECT_TRUE(isNullBlockIdx(linear_out[1]));
    EXPECT_FALSE(isNullBlockIdx(linear_out[2]));
    EXPECT_EQ(countValidBlocks(linear_out), 1u);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, PreparedLoadReclaimsIndependentPoolTreeCandidatesBeforeRetry) {
    auto config = makeTinyHybridConfig();
    setGroupBlockCounts(config, 5, 5);
    auto          allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    // Keep the seeded path until the on-demand capacity check.
    block_tree_cache_test::BlockTreeCacheTestPeer::setTierWatermarkForTest(
        *allocator->blockTreeCacheOwner(), Tier::DEVICE, 1.0, 1.0);
    allocator->setReserveBlocksNum(0);

    const auto seeded = seedCompleteBlockTreePath(allocator, CacheKeysType{100, 101, 102, 103});
    ASSERT_TRUE(seeded.success);
    ASSERT_EQ(allocator->freeBlocksNum(), 0u);
    ASSERT_GT(allocator->blockTreeCacheOwner()->getStats().device_heap_total_size, 0u);

    auto       resource  = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{200});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/4, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{resource, token_ids};
    malloc_info.reuse_cache = true;
    malloc_info.verbose     = false;

    // A one-token-block request needs one LINEAR and one FULL physical block.
    // Both independent pools are full of reclaimable tree blocks; prepared
    // admission must reclaim in each pool instead of retrying forever.
    EXPECT_EQ(allocator->preparedReserveStatusForTest(malloc_info, /*reserve_blocks=*/0, {{}, {}}), MallocStatus::NONE);
    EXPECT_GE(poolForTag(*allocator, "linear")->freeBlocksNum(), 1u);
    EXPECT_GE(poolForTag(*allocator, "full1")->freeBlocksNum(), 1u);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, DeviceMissReclaimsIndependentPoolTreeCandidatesForReserve) {
    auto config = makeTinyHybridConfig();
    setGroupBlockCounts(config, 6, 6);
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    // Split the total reserve equally: one reserved block in each pool.
    allocator->setReserveBlocksNum(2);

    const auto seeded = seedCompleteBlockTreePath(allocator, CacheKeysType{100, 101, 102, 103});
    ASSERT_TRUE(seeded.success);
    ASSERT_EQ(allocator->freeBlocksNum(), 2u);

    auto       resource  = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{200});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/4, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{resource, token_ids};
    malloc_info.reuse_cache = true;
    malloc_info.verbose     = false;

    EXPECT_EQ(allocator->preparedReserveStatusForTest(
                  malloc_info, /*reserve_blocks=*/2, {{}, {}}, /*has_load_context=*/false),
              MallocStatus::NONE);
    EXPECT_GE(poolForTag(*allocator, "linear")->freeBlocksNum(), 2u);
    EXPECT_GE(poolForTag(*allocator, "full1")->freeBlocksNum(), 2u);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, UpdateKVBlockForksAliasedBlocksAcrossGroups) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::HOST);
    ASSERT_TRUE(allocator->init());

    auto                   linear_pool   = poolForTag(*allocator, "linear");
    auto                   full_pool     = poolForTag(*allocator, "full1");
    const size_t           free_before   = allocator->freeBlocksNum();
    const auto             linear_blocks = allocateReferencedBlocks(linear_pool, 3);
    const auto             full_blocks   = allocateReferencedBlocks(full_pool, 3);
    const BlockIndicesType blocks{
        linear_blocks[0], linear_blocks[1], full_blocks[0], full_blocks[1], linear_blocks[2], full_blocks[2]};
    ASSERT_EQ(allocator->freeBlocksNum(), free_before - 6);

    auto batch_res = makeBatchResource(/*batch_size=*/2, config, CacheKeysType{100, 101}, /*reorder_resource=*/true);
    batch_res->mutableBlockIds(/*batch_id=*/0, "linear").assign({blocks[0], NULL_BLOCK_IDX, blocks[1]});
    batch_res->mutableBlockIds(/*batch_id=*/0, "full1").assign({blocks[2], blocks[3]});
    batch_res->mutableBlockIds(/*batch_id=*/1, "linear").assign({blocks[4]});
    batch_res->mutableBlockIds(/*batch_id=*/1, "full1").assign({blocks[5]});

    std::vector<TaggedBlockIdPair> update_mapping;
    ASSERT_TRUE(allocator->updateKVBlock(batch_res,
                                         /*block_src_batch=*/std::vector<int>{0, 0},
                                         /*copy_last_block=*/false,
                                         update_mapping));

    EXPECT_TRUE(update_mapping.empty());
    EXPECT_EQ(allocator->freeBlocksNum(), free_before - 4) << "unused old batch blocks should be released";
    ASSERT_EQ(batch_res->batchSize(), 2);
    EXPECT_EQ(batch_res->cacheKeys(0), (CacheKeysType{100, 101}));
    EXPECT_EQ(batch_res->cacheKeys(1), (CacheKeysType{100, 101}));
    EXPECT_EQ(batch_res->blocks(0, "linear"), (BlockIndicesType{blocks[0], NULL_BLOCK_IDX, blocks[1]}));
    EXPECT_EQ(batch_res->blocks(0, "full1"), (BlockIndicesType{blocks[2], blocks[3]}));
    EXPECT_EQ(batch_res->blocks(1, "linear"), (BlockIndicesType{blocks[0], NULL_BLOCK_IDX, blocks[1]}));
    EXPECT_EQ(batch_res->blocks(1, "full1"), (BlockIndicesType{blocks[2], blocks[3]}));

    allocator->free(FreeInfo{batch_res, nullptr});
    EXPECT_EQ(allocator->freeBlocksNum(), free_before);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, UpdateKVBlockCopyLastBlockAcrossGroups) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::HOST);
    ASSERT_TRUE(allocator->init());

    auto                   linear_pool   = poolForTag(*allocator, "linear");
    auto                   full_pool     = poolForTag(*allocator, "full1");
    const size_t           free_before   = allocator->freeBlocksNum();
    const auto             linear_blocks = allocateReferencedBlocks(linear_pool, 3);
    const auto             full_blocks   = allocateReferencedBlocks(full_pool, 3);
    const BlockIndicesType blocks{
        linear_blocks[0], linear_blocks[1], full_blocks[0], full_blocks[1], linear_blocks[2], full_blocks[2]};
    ASSERT_EQ(allocator->freeBlocksNum(), free_before - 6);

    auto batch_res = makeBatchResource(/*batch_size=*/2, config, CacheKeysType{100, 101}, /*reorder_resource=*/true);
    batch_res->mutableBlockIds(/*batch_id=*/0, "linear").assign({blocks[0], NULL_BLOCK_IDX, blocks[1]});
    batch_res->mutableBlockIds(/*batch_id=*/0, "full1").assign({blocks[2], blocks[3]});
    batch_res->mutableBlockIds(/*batch_id=*/1, "linear").assign({blocks[4]});
    batch_res->mutableBlockIds(/*batch_id=*/1, "full1").assign({blocks[5]});

    std::vector<TaggedBlockIdPair> update_mapping{{"stale", 1, 2}};
    ASSERT_TRUE(allocator->updateKVBlock(batch_res,
                                         /*block_src_batch=*/std::vector<int>{0, 0},
                                         /*copy_last_block=*/true,
                                         update_mapping));

    ASSERT_EQ(update_mapping.size(), 2u);
    ASSERT_NE(updateForTag(update_mapping, "linear"), nullptr);
    ASSERT_NE(updateForTag(update_mapping, "full1"), nullptr);
    EXPECT_EQ(allocator->freeBlocksNum(), free_before - 6);
    ASSERT_EQ(batch_res->batchSize(), 2);
    EXPECT_EQ(batch_res->cacheKeys(0), (CacheKeysType{100, 101}));
    EXPECT_EQ(batch_res->cacheKeys(1), (CacheKeysType{100, 101}));

    const auto& forked_group0 = batch_res->blocks(0, "linear");
    const auto& moved_group0  = batch_res->blocks(1, "linear");
    const auto& forked_group1 = batch_res->blocks(0, "full1");
    const auto& moved_group1  = batch_res->blocks(1, "full1");
    ASSERT_EQ(forked_group0.size(), 3u);
    ASSERT_EQ(forked_group1.size(), 2u);
    EXPECT_EQ(moved_group0, (BlockIndicesType{blocks[0], NULL_BLOCK_IDX, blocks[1]}));
    EXPECT_EQ(moved_group1, (BlockIndicesType{blocks[2], blocks[3]}));
    EXPECT_EQ(forked_group0[0], blocks[0]);
    EXPECT_TRUE(isNullBlockIdx(forked_group0[1]));
    EXPECT_NE(forked_group0[2], blocks[1]);
    EXPECT_FALSE(isNullBlockIdx(forked_group0[2]));
    EXPECT_EQ(forked_group1[0], blocks[2]);
    EXPECT_NE(forked_group1[1], blocks[3]);
    EXPECT_FALSE(isNullBlockIdx(forked_group1[1]));

    allocator->free(FreeInfo{batch_res, nullptr});
    EXPECT_EQ(allocator->freeBlocksNum(), free_before);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, UpdateKVBlockDoesNotReuseConnectorHeldDroppedBlocks) {
    for (const auto owner : {DeviceBlockRefType::REMOTE_CONNECTOR, DeviceBlockRefType::PD_CONNECTOR}) {
        auto config    = makeTinyHybridConfig();
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::HOST);
        ASSERT_TRUE(allocator->init());
        auto         linear_pool   = poolForTag(*allocator, "linear");
        auto         full_pool     = poolForTag(*allocator, "full1");
        const size_t free_before   = allocator->freeBlocksNum();
        const auto   linear_blocks = allocateReferencedBlocks(linear_pool, 2);
        const auto   full_blocks   = allocateReferencedBlocks(full_pool, 2);
        linear_pool->incRef(linear_blocks[1], owner);
        full_pool->incRef(full_blocks[1], owner);

        auto resource = makeBatchResource(2, config, CacheKeysType{100}, /*reorder_resource=*/true);
        resource->mutableBlockIds(0, "linear").assign({linear_blocks[0]});
        resource->mutableBlockIds(0, "full1").assign({full_blocks[0]});
        resource->mutableBlockIds(1, "linear").assign({linear_blocks[1]});
        resource->mutableBlockIds(1, "full1").assign({full_blocks[1]});
        std::vector<TaggedBlockIdPair> mapping;
        ASSERT_TRUE(allocator->updateKVBlock(resource, {0, 0}, /*copy_last_block=*/true, mapping));
        ASSERT_EQ(mapping.size(), 2u);
        for (const auto& copy : mapping) {
            EXPECT_NE(copy.dst, copy.tag == "linear" ? linear_blocks[1] : full_blocks[1]);
        }
        EXPECT_EQ(linear_pool->refCount(linear_blocks[1]), 1u);
        EXPECT_EQ(full_pool->refCount(full_blocks[1]), 1u);
        EXPECT_EQ(linear_pool->referencedBlocksNum(owner), 1u);
        EXPECT_EQ(full_pool->referencedBlocksNum(owner), 1u);

        allocator->free(FreeInfo{resource, nullptr});
        EXPECT_EQ(allocator->freeBlocksNum(), free_before - 2);
        linear_pool->decRef(linear_blocks[1], owner);
        full_pool->decRef(full_blocks[1], owner);
        EXPECT_EQ(allocator->freeBlocksNum(), free_before);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, UpdateKVBlockReservationFailureLeavesResourceUnchanged) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::HOST);
    ASSERT_TRUE(allocator->init());

    auto         linear_pool   = poolForTag(*allocator, "linear");
    auto         full_pool     = poolForTag(*allocator, "full1");
    const size_t free_before   = allocator->freeBlocksNum();
    const auto   linear_blocks = allocateReferencedBlocks(linear_pool, 1);
    const auto   full_blocks   = allocateReferencedBlocks(full_pool, full_pool->freeBlocksNum());
    ASSERT_GT(linear_pool->freeBlocksNum(), 0u);
    ASSERT_EQ(full_pool->freeBlocksNum(), 0u);

    auto batch_res = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{100}, /*reorder_resource=*/true);
    batch_res->mutableBlockIds(/*batch_id=*/0, "linear").assign(linear_blocks);
    batch_res->mutableBlockIds(/*batch_id=*/0, "full1").assign({full_blocks[0]});
    const auto          before_batch0_group0 = batch_res->blocks(0, "linear");
    const auto          before_batch0_group1 = batch_res->blocks(0, "full1");
    const auto          linear_free_before   = linear_pool->freeBlocksNum();
    const auto          full_free_before     = full_pool->freeBlocksNum();
    const auto          linear_ref_before    = linear_pool->refCount(linear_blocks[0]);
    std::vector<size_t> full_refs_before;
    for (auto block : full_blocks) {
        full_refs_before.push_back(full_pool->refCount(block));
    }

    std::vector<TaggedBlockIdPair> update_mapping{{"stale", 1, 2}};
    EXPECT_FALSE(allocator->updateKVBlock(batch_res,
                                          /*block_src_batch=*/std::vector<int>{0, 0},
                                          /*copy_last_block=*/true,
                                          update_mapping));

    EXPECT_TRUE(update_mapping.empty());
    EXPECT_EQ(batch_res->batchSize(), 1);
    EXPECT_EQ(batch_res->blocks(0, "linear"), before_batch0_group0);
    EXPECT_EQ(batch_res->blocks(0, "full1"), before_batch0_group1);
    EXPECT_EQ(linear_pool->freeBlocksNum(), linear_free_before);
    EXPECT_EQ(full_pool->freeBlocksNum(), full_free_before);
    EXPECT_EQ(linear_pool->refCount(linear_blocks[0]), linear_ref_before);
    for (size_t i = 0; i < full_blocks.size(); ++i) {
        EXPECT_EQ(full_pool->refCount(full_blocks[i]), full_refs_before[i]);
    }
    allocator->free(FreeInfo{batch_res, nullptr});
    full_pool->decRef(BlockIndicesType(full_blocks.begin() + 1, full_blocks.end()));
    EXPECT_EQ(allocator->freeBlocksNum(), free_before);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, UpdateKVBlockReusesDroppedBatchCapacityTransactionally) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::HOST);
    ASSERT_TRUE(allocator->init());

    auto                   linear_pool   = poolForTag(*allocator, "linear");
    auto                   full_pool     = poolForTag(*allocator, "full1");
    const size_t           free_before   = allocator->freeBlocksNum();
    const auto             linear_blocks = allocateReferencedBlocks(linear_pool, linear_pool->freeBlocksNum());
    const auto             full_blocks   = allocateReferencedBlocks(full_pool, full_pool->freeBlocksNum());
    const BlockIndicesType blocks{linear_blocks[0], full_blocks[0], linear_blocks[1], full_blocks[1]};
    ASSERT_EQ(allocator->freeBlocksNum(), 0u);

    auto batch_res = makeBatchResource(/*batch_size=*/2, config, CacheKeysType{100}, /*reorder_resource=*/true);
    batch_res->mutableBlockIds(/*batch_id=*/0, "linear").assign({blocks[0]});
    batch_res->mutableBlockIds(/*batch_id=*/0, "full1").assign({blocks[1]});
    batch_res->mutableBlockIds(/*batch_id=*/1, "linear").assign({blocks[2]});
    batch_res->mutableBlockIds(/*batch_id=*/1, "full1").assign({blocks[3]});

    std::vector<TaggedBlockIdPair> update_mapping;
    ASSERT_TRUE(allocator->updateKVBlock(batch_res,
                                         /*block_src_batch=*/std::vector<int>{1, 1},
                                         /*copy_last_block=*/true,
                                         update_mapping));

    ASSERT_EQ(update_mapping.size(), 2u);
    const auto* linear_update = updateForTag(update_mapping, "linear");
    const auto* full_update   = updateForTag(update_mapping, "full1");
    ASSERT_NE(linear_update, nullptr);
    ASSERT_NE(full_update, nullptr);
    EXPECT_EQ(linear_update->src, blocks[2]);
    EXPECT_EQ(linear_update->dst, blocks[0]);
    EXPECT_EQ(full_update->src, blocks[3]);
    EXPECT_EQ(full_update->dst, blocks[1]);
    EXPECT_EQ(linear_pool->freeBlocksNum(), 0u);
    EXPECT_EQ(full_pool->freeBlocksNum(), 0u);

    allocator->free(FreeInfo{batch_res, nullptr});
    linear_pool->decRef(BlockIndicesType(linear_blocks.begin() + 2, linear_blocks.end()));
    full_pool->decRef(BlockIndicesType(full_blocks.begin() + 2, full_blocks.end()));
    EXPECT_EQ(allocator->freeBlocksNum(), free_before);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, IncrDecrKVCacheRefReferencesOnlyMatchedValidBlocksAcrossGroups) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::HOST);
    ASSERT_TRUE(allocator->init());

    auto                   linear_pool   = poolForTag(*allocator, "linear");
    auto                   full_pool     = poolForTag(*allocator, "full1");
    const size_t           free_before   = allocator->freeBlocksNum();
    const auto             linear_blocks = allocateReferencedBlocks(linear_pool, 2);
    const auto             full_blocks   = allocateReferencedBlocks(full_pool, 2);
    const BlockIndicesType blocks{linear_blocks[0], linear_blocks[1], full_blocks[0], full_blocks[1]};
    EXPECT_EQ(allocator->freeBlocksNum(), free_before - 4);

    KVCacheResource resource;
    resource.initGroups(config.topologyPtr());
    resource.cacheKeys() = CacheKeysType{100, 101, 102};
    resource.mutableBlockIds("linear").assign(BlockIndicesType{blocks[0], NULL_BLOCK_IDX, blocks[1]});
    resource.mutableBlockIds("full1").assign(BlockIndicesType{blocks[2], blocks[3], NULL_BLOCK_IDX});

    // keys: 101(pos1)->group_id0:NULL(ignore), group_id1:blocks[3](ref);
    // 102(pos2)->group_id0:blocks[1](ref), group_id1:NULL(ignore).
    // Unmatched keys are dropped rather than represented by empty placeholders.
    auto ref = allocator->incrKVCacheRef(resource, CacheKeysType{101, 999, 102});
    ASSERT_NE(ref, nullptr);
    ASSERT_EQ(ref->groupNums(), 2);
    ASSERT_EQ(ref->cacheKeys().size(), 2u);
    ASSERT_EQ(ref->blocks("linear").size(), 2u);
    ASSERT_EQ(ref->blocks("full1").size(), 2u);

    linear_pool->decRef(linear_blocks);
    full_pool->decRef(full_blocks);
    EXPECT_EQ(allocator->freeBlocksNum(), free_before - 2) << "Only blocks[1] and blocks[3] should remain referenced";
    EXPECT_EQ(linear_pool->referencedBlocksNum(), 1u);
    EXPECT_EQ(full_pool->referencedBlocksNum(), 1u);

    ref.reset();
    EXPECT_EQ(allocator->freeBlocksNum(), free_before);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, DenseManagersFollowBoundTopologyOrder) {
    auto       config         = makeTinyHybridConfig();
    const auto bound_topology = config.topologyPtr();
    auto       allocator      = std::make_shared<CoordinatorCacheManager>(config, AllocationType::HOST);

    // Replace the caller's topology with a distinct tag set before initialization.
    const auto replacement = makeTinyHybridConfig("replacement_full");
    config.setTopology(replacement.groups(), replacement.topology().layers());
    ASSERT_NE(config.groupTags(), bound_topology->groupTags());
    ASSERT_TRUE(allocator->init());
    const auto  managers     = allocator->cacheGroups();
    const auto& pools        = allocator->groupBlockPools();
    const auto  metrics_list = allocator->poolMetrics();
    ASSERT_EQ(managers.size(), bound_topology->groupTags().size());
    ASSERT_EQ(pools.size(), managers.size());
    ASSERT_EQ(metrics_list.size(), managers.size());
    for (size_t row = 0; row < managers.size(); ++row) {
        const auto& tag = bound_topology->groupTags()[row];
        EXPECT_EQ(managers[row]->tag(), tag);
        EXPECT_EQ(managers[row]->blockPool(), pools[row]);
        EXPECT_EQ(metrics_list[row].pool_index, row);
        EXPECT_EQ(metrics_list[row].pool_name, pools[row]->poolName());
        for (const int layer_id : bound_topology->layerIdsForGroup(tag)) {
            const auto expected = managers[row]->convertIndexToAddr(layer_id, 1);
            const auto actual   = allocator->convertIndexToAddr(layer_id, tag, 1);
            EXPECT_EQ(actual.kv_addr, expected.kv_addr);
            EXPECT_EQ(actual.kv_scale_addr, expected.kv_scale_addr);
        }
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, ReferenceAndReleaseReorderedResourceByTag) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::HOST);
    ASSERT_TRUE(allocator->init());

    auto         linear_pool   = poolForTag(*allocator, "linear");
    auto         full_pool     = poolForTag(*allocator, "full1");
    const size_t free_before   = allocator->freeBlocksNum();
    const auto   linear_blocks = allocateReferencedBlocks(linear_pool, 2);
    const auto   full_blocks   = allocateReferencedBlocks(full_pool, 2);

    auto  batch_resource = makeBatchResource(1, config, {100, 101}, /*reorder_resource=*/true);
    auto& resource       = batch_resource->cacheResource(0);
    ASSERT_NE(resource.groupBlockIds().orderedTags(), config.groupTags());
    resource.mutableBlockIds("linear").assign(linear_blocks);
    resource.mutableBlockIds("full1").assign(full_blocks);

    auto selected = allocator->incrKVCacheRef(resource, {101});
    ASSERT_NE(selected, nullptr);
    EXPECT_EQ(selected->blocks("linear"), (BlockIndicesType{linear_blocks[1]}));
    EXPECT_EQ(selected->blocks("full1"), (BlockIndicesType{full_blocks[1]}));

    linear_pool->decRef(linear_blocks);
    full_pool->decRef(full_blocks);
    EXPECT_EQ(allocator->freeBlocksNum(), free_before - 2);
    selected.reset();
    EXPECT_EQ(allocator->freeBlocksNum(), free_before);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, ReferenceIdentityMismatchDoesNotMutatePools) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::HOST);
    ASSERT_TRUE(allocator->init());

    auto         linear_pool   = poolForTag(*allocator, "linear");
    auto         full_pool     = poolForTag(*allocator, "full1");
    const auto   linear_blocks = allocateReferencedBlocks(linear_pool, 1);
    const auto   full_blocks   = allocateReferencedBlocks(full_pool, 1);
    const size_t linear_ref    = linear_pool->refCount(linear_blocks.front());
    const size_t full_ref      = full_pool->refCount(full_blocks.front());

    auto       groups     = config.topology().groups();
    auto& mismatched_group = groups.at(config.topology().groupIdForTag("full1"));
    const auto old_tag    = mismatched_group.tag;
    mismatched_group.tag = "unexpected";
    auto replacement_spec = mismatched_group.spec->clone();
    replacement_spec->tag = mismatched_group.tag;
    mismatched_group.spec = std::move(replacement_spec);
    auto layers           = config.topology().layers();
    for (auto& layer : layers) {
        std::replace(layer.group_tags.begin(), layer.group_tags.end(), old_tag, std::string("unexpected"));
    }
    KVCacheResource resource;
    resource.initGroups(CacheTopology::create(std::move(groups), std::move(layers)));
    resource.setCacheKeys({100});
    resource.mutableBlockIds("linear").assign(linear_blocks);
    resource.mutableBlockIds("unexpected").assign(full_blocks);

    EXPECT_ANY_THROW(allocator->incrKVCacheRef(resource, {100}));
    EXPECT_ANY_THROW(allocator->decrKVCacheRef(resource, DeviceBlockRefType::REQUEST));
    EXPECT_EQ(linear_pool->refCount(linear_blocks.front()), linear_ref);
    EXPECT_EQ(full_pool->refCount(full_blocks.front()), full_ref);

    linear_pool->decRef(linear_blocks);
    full_pool->decRef(full_blocks);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, FreeIdentityMismatchDoesNotPartiallyReleaseOrClearRows) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::HOST);
    ASSERT_TRUE(allocator->init());

    auto         linear_pool   = poolForTag(*allocator, "linear");
    auto         full_pool     = poolForTag(*allocator, "full1");
    const auto   linear_blocks = allocateReferencedBlocks(linear_pool, 1);
    const auto   full_blocks   = allocateReferencedBlocks(full_pool, 1);
    const size_t linear_ref    = linear_pool->refCount(linear_blocks.front());
    const size_t full_ref      = full_pool->refCount(full_blocks.front());

    auto       groups     = config.topology().groups();
    auto& mismatched_group = groups.at(config.topology().groupIdForTag("full1"));
    const auto old_tag    = mismatched_group.tag;
    mismatched_group.tag = "unexpected";
    auto replacement_spec = mismatched_group.spec->clone();
    replacement_spec->tag = mismatched_group.tag;
    mismatched_group.spec = std::move(replacement_spec);
    auto layers           = config.topology().layers();
    for (auto& layer : layers) {
        std::replace(layer.group_tags.begin(), layer.group_tags.end(), old_tag, std::string("unexpected"));
    }

    auto resource = std::make_shared<BatchKVCacheResource>();
    resource->resetBatchSize(1);
    resource->initGroups(CacheTopology::create(std::move(groups), std::move(layers)));
    resource->mutableBlockIds(0, "linear").assign(linear_blocks);
    resource->mutableBlockIds(0, "unexpected").assign(full_blocks);
    const auto linear_row     = resource->blocks(0, "linear");
    const auto unexpected_row = resource->blocks(0, "unexpected");

    EXPECT_ANY_THROW(allocator->free(FreeInfo{resource, nullptr}));
    EXPECT_EQ(linear_pool->refCount(linear_blocks.front()), linear_ref);
    EXPECT_EQ(full_pool->refCount(full_blocks.front()), full_ref);
    EXPECT_EQ(resource->blocks(0, "linear"), linear_row);
    EXPECT_EQ(resource->blocks(0, "unexpected"), unexpected_row);

    linear_pool->decRef(linear_blocks);
    full_pool->decRef(full_blocks);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, ConnectorRefPreservesDummyTailAcrossGroupsAndReleasesValidBlocks) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::HOST);
    ASSERT_TRUE(allocator->init());

    auto                   linear_pool   = poolForTag(*allocator, "linear");
    auto                   full_pool     = poolForTag(*allocator, "full1");
    const size_t           free_before   = allocator->freeBlocksNum();
    const auto             linear_blocks = allocateReferencedBlocks(linear_pool, 1);
    const auto             full_blocks   = allocateReferencedBlocks(full_pool, 1);
    const BlockIndicesType blocks{linear_blocks[0], full_blocks[0]};

    KVCacheResource resource;
    resource.initGroups(config.topologyPtr());
    resource.cacheKeys() = CacheKeysType{100, 101, 102, 103};
    resource.setLastBlockAligned(false);
    const BlockIndicesType linear_slots{NULL_BLOCK_IDX, blocks[0], NULL_BLOCK_IDX, NULL_BLOCK_IDX};
    const BlockIndicesType full_slots{NULL_BLOCK_IDX, NULL_BLOCK_IDX, blocks[1], NULL_BLOCK_IDX};
    resource.mutableBlockIds("linear").assign(linear_slots);
    resource.mutableBlockIds("full1").assign(full_slots);

    auto ref = allocator->incrKVCacheRef(resource, resource.cacheKeys(), /*is_connector=*/true);
    ASSERT_NE(ref, nullptr);
    EXPECT_FALSE(ref->lastBlockAligned());
    EXPECT_EQ(ref->cacheKeys(), resource.cacheKeys());
    EXPECT_EQ(ref->blocks("linear"), linear_slots);
    EXPECT_EQ(ref->blocks("full1"), full_slots);
    EXPECT_EQ(linear_pool->refCount(blocks[0]), 2u);
    EXPECT_EQ(full_pool->refCount(blocks[1]), 2u);

    linear_pool->decRef(linear_blocks);
    full_pool->decRef(full_blocks);
    EXPECT_EQ(linear_pool->referencedBlocksNum(), 0u);
    EXPECT_EQ(full_pool->referencedBlocksNum(), 0u);
    EXPECT_EQ(linear_pool->referencedBlocksNum(DeviceBlockRefType::PD_CONNECTOR), 1u);
    EXPECT_EQ(full_pool->referencedBlocksNum(DeviceBlockRefType::PD_CONNECTOR), 1u);
    EXPECT_EQ(allocator->freeBlocksNum(), free_before - 2);

    ref.reset();
    EXPECT_EQ(linear_pool->referencedBlocksNum(), 0u);
    EXPECT_EQ(full_pool->referencedBlocksNum(), 0u);
    EXPECT_EQ(linear_pool->referencedBlocksNum(DeviceBlockRefType::PD_CONNECTOR), 0u);
    EXPECT_EQ(full_pool->referencedBlocksNum(DeviceBlockRefType::PD_CONNECTOR), 0u);
    EXPECT_EQ(allocator->freeBlocksNum(), free_before);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, LinearHistoryBecomesReusableAndEvictableWhileRequestRuns) {
    auto config                        = makeTinyHybridConfig();
    config.enable_linear_cache_reclaim = true;
// Full-checkpoint materialization window, the pre-#1574 linear_step=1
    config.reuse_cache_tail_blocks     = std::numeric_limits<int>::max();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    auto       linear_pool = poolForTag(*allocator, "linear");
    auto       full_pool   = poolForTag(*allocator, "full1");
    const auto linear      = allocateReferencedBlocks(linear_pool, 6);
    const auto full        = allocateReferencedBlocks(full_pool, 6);
    auto       resource    = makeBatchResource(1, config, {100, 101, 102, 103, 104, 105});
    resource->mutableBlockIds(0, "linear").assign(linear);
    resource->mutableBlockIds(0, "full1").assign(full);

    allocator->reclaimLinearHistory(resource, /*committed_tokens=*/20, /*reuse_cache=*/true);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(resource->blocks(0, "linear")[i], NULL_BLOCK_IDX);
    }
    EXPECT_EQ(resource->blocks(0, "full1"), full);
    EXPECT_EQ(linear_pool->referencedBlocksNum(), 3u);
    EXPECT_EQ(full_pool->referencedBlocksNum(), 6u);
    const auto linear_set = groupSetIdForTag(*allocator->blockTreeCacheOwner(), "linear");
    const auto path       = allocator->blockTreeCacheOwner()->tree()->findNode({100, 101, 102});
    ASSERT_EQ(path.size(), 3u);
    EXPECT_EQ(path[0]->group_set_resources[linear_set].device_blocks, (BlockIndicesType{linear[0]}));
    auto match = allocator->blockTreeCacheOwner()->match({100, 101, 102});
    EXPECT_EQ(match.matched_device_blocks, 3u);
    block_tree_cache_test::releaseRequestRefsForTest(*allocator->blockTreeCacheOwner(), match.matched_device_resources);

    // Eviction can recover historical states even though FULL remains pinned by this request.
    for (const auto& group : allocator->cacheGroups()) {
        if (group->tag() == "linear") {
            EXPECT_TRUE(group->ensureFreeBlocks(6));
            EXPECT_GE(linear_pool->freeBlocksNum(), 6u);
            ASSERT_TRUE(group->malloc(resource->mutableBlockIds(0, "linear"), 28, true));
        }
    }
    EXPECT_EQ(linear_pool->referencedBlocksNum(), 4u);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(resource->blocks(0, "linear")[i], NULL_BLOCK_IDX);
    }
    for (const auto& group : allocator->cacheGroups()) {
        group->unreference(resource->blocks(0, group->tag()));
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, LinearHistoryPrefixHitDoesNotRematerializeRetiredCheckpoints) {
    auto config                        = makeTinyHybridConfig();
    config.enable_linear_cache_reclaim = true;
// Full-checkpoint materialization window, the pre-#1574 linear_step=1
    config.reuse_cache_tail_blocks     = std::numeric_limits<int>::max();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    auto       linear_pool = poolForTag(*allocator, "linear");
    auto       full_pool   = poolForTag(*allocator, "full1");
    const auto linear      = allocateReferencedBlocks(linear_pool, 8);
    const auto full        = allocateReferencedBlocks(full_pool, 8);
    auto       running     = makeBatchResource(1, config, {100, 101, 102, 103, 104, 105, 106, 107});
    running->mutableBlockIds(0, "linear").assign(linear);
    running->mutableBlockIds(0, "full1").assign(full);
    allocator->reclaimLinearHistory(running, 32, true);

    auto       incoming = makeBatchResource(1, config, {100, 101, 102, 103, 104, 105, 999});
    auto       tokens   = makeCompleteTokenIds(1, 28, 4);
    MallocInfo info{incoming, tokens};
    info.enable_remove_skipped_blocks = false;
    const auto result                 = allocator->malloc(info);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reuse_len, 24);
    const auto& ids = incoming->blocks(0, "linear");
    ASSERT_EQ(ids.size(), 7u);
    for (size_t i = 0; i < 5; ++i) {
        EXPECT_EQ(ids[i], NULL_BLOCK_IDX);
    }
    EXPECT_EQ(ids[5], linear[5]);
    EXPECT_EQ(std::count_if(ids.begin(), ids.end(), [](auto id) { return !isNullBlockIdx(id); }), 2);
    // An evicted historical checkpoint must stay absent; this request never
    // recomputed it and cannot republish an allocated-but-uninitialized state.
    EXPECT_EQ(allocator->blockTreeCacheOwner()->evictForGroup("linear", 5), 5);
    allocator->reclaimLinearHistory(incoming, 28, true);
    const auto linear_set = groupSetIdForTag(*allocator->blockTreeCacheOwner(), "linear");
    const auto path       = allocator->blockTreeCacheOwner()->tree()->findNode({100, 101, 102, 103, 104});
    ASSERT_EQ(path.size(), 5u);
    EXPECT_FALSE(path.back()->group_set_resources[linear_set].hasTier(Tier::DEVICE));
    allocator->free(FreeInfo{incoming, tokens});
    for (const auto& group : allocator->cacheGroups()) {
        group->unreference(running->blocks(0, group->tag()));
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, InsertIntoCacheInsertsOnlyFullBlocks) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{100, 101, 102});
    // Disable device cache reuse.

    // BlockTree insertion records the available reusable group coordinates.
    auto token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/10, /*seq_size_per_block=*/4);

    MallocInfo malloc_info{batch_res, token_ids};
    malloc_info.enable_cache_lookup = false;
    malloc_info.reuse_cache         = false;
    auto malloc_result              = allocator->malloc(malloc_info);
    ASSERT_TRUE(malloc_result.success);
    ASSERT_EQ(batch_res->blocksNum(0, "full1"), 3);
    ASSERT_EQ(batch_res->blocksNum(0, "linear"), 3);

    InsertInfo insert_info{batch_res, token_ids, /*is_resident=*/false};
    {
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(insert_info, resident_prefix_length);
    }

    auto match = allocator->blockTreeCacheOwner()->match(CacheKeysType{100, 101, 102});
    EXPECT_EQ(match.matched_device_blocks, 3u);
    EXPECT_EQ(allocator->blockTreeCacheOwner()->matchedBlocksForGroup("full1", match.matched_device_resources).size(),
              3u);
    EXPECT_EQ(allocator->blockTreeCacheOwner()->matchedBlocksForGroup("linear", match.matched_device_resources).size(),
              1u);
    block_tree_cache_test::releaseRequestRefsForTest(*allocator->blockTreeCacheOwner(), match.matched_device_resources);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, InsertIntoCachePreservesLinearHoleAndPublishesLaterState) {
    auto config    = makeTinyHybridConfig();
    config.reuse_cache_tail_blocks = 10000;
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto                   linear_pool   = poolForTag(*allocator, "linear");
    auto                   full_pool     = poolForTag(*allocator, "full1");
    const auto             linear_blocks = allocateReferencedBlocks(linear_pool, 2);
    const auto             full_blocks   = allocateReferencedBlocks(full_pool, 3);
    const BlockIndicesType blocks{linear_blocks[0], linear_blocks[1], full_blocks[0], full_blocks[1], full_blocks[2]};

    auto batch_res = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{100, 101, 102});
    batch_res->mutableBlockIds(/*batch_id=*/0, "linear").assign({blocks[0], NULL_BLOCK_IDX, blocks[1]});
    batch_res->mutableBlockIds(/*batch_id=*/0, "full1").assign({blocks[2], blocks[3], blocks[4]});

    {
        size_t resident_prefix_length = 0;
        EXPECT_NO_THROW(
            allocator->insertIntoCache(InsertInfo{batch_res, nullptr, /*is_resident=*/false}, resident_prefix_length));
    }
    const auto path = allocator->blockTreeCacheOwner()->tree()->findNode(CacheKeysType{100, 101, 102});
    ASSERT_EQ(path.size(), 3u);
    const auto linear_set = groupSetIdForTag(*allocator->blockTreeCacheOwner(), "linear");
    const auto full_set   = groupSetIdForTag(*allocator->blockTreeCacheOwner(), "full1");
    ASSERT_NE(linear_set, full_set);
    EXPECT_EQ(path[0]->group_set_resources[linear_set].device_blocks, (BlockIndicesType{blocks[0]}));
    EXPECT_TRUE(path[1]->group_set_resources[linear_set].is_empty());
    EXPECT_EQ(path[2]->group_set_resources[linear_set].device_blocks, (BlockIndicesType{blocks[1]}));
    EXPECT_EQ(path[0]->group_set_resources[full_set].device_blocks, (BlockIndicesType{blocks[2]}));
    EXPECT_EQ(path[1]->group_set_resources[full_set].device_blocks, (BlockIndicesType{blocks[3]}));
    EXPECT_EQ(path[2]->group_set_resources[full_set].device_blocks, (BlockIndicesType{blocks[4]}));

    auto match = allocator->blockTreeCacheOwner()->match(CacheKeysType{100, 101, 102});
    EXPECT_EQ(match.matched_device_blocks, 3u);
    EXPECT_EQ(allocator->blockTreeCacheOwner()->matchedBlocksForGroup("linear", match.matched_device_resources),
              (BlockIndicesType{blocks[1]}));
    block_tree_cache_test::releaseRequestRefsForTest(*allocator->blockTreeCacheOwner(), match.matched_device_resources);

    auto shorter_match = allocator->blockTreeCacheOwner()->match(CacheKeysType{100, 101});
    EXPECT_EQ(shorter_match.matched_device_blocks, 1u);
    EXPECT_EQ(allocator->blockTreeCacheOwner()->matchedBlocksForGroup("linear", shorter_match.matched_device_resources),
              (BlockIndicesType{blocks[0]}));
    block_tree_cache_test::releaseRequestRefsForTest(*allocator->blockTreeCacheOwner(),
                                                     shorter_match.matched_device_resources);

    linear_pool->decRef(linear_blocks);
    full_pool->decRef(full_blocks);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, InsertIntoCacheStopsBeforeFullHole) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto                   linear_pool   = poolForTag(*allocator, "linear");
    auto                   full_pool     = poolForTag(*allocator, "full1");
    const auto             linear_blocks = allocateReferencedBlocks(linear_pool, 3);
    const auto             full_blocks   = allocateReferencedBlocks(full_pool, 2);
    const BlockIndicesType blocks{linear_blocks[0], linear_blocks[1], linear_blocks[2], full_blocks[0], full_blocks[1]};

    auto batch_res = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{100, 101, 102});
    batch_res->mutableBlockIds(/*batch_id=*/0, "linear").assign({blocks[0], blocks[1], blocks[2]});
    batch_res->mutableBlockIds(/*batch_id=*/0, "full1").assign({blocks[3], NULL_BLOCK_IDX, blocks[4]});

    {
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{batch_res, nullptr, /*is_resident=*/false}, resident_prefix_length);
    }
    const auto linear_set = groupSetIdForTag(*allocator->blockTreeCacheOwner(), "linear");
    const auto full_set   = groupSetIdForTag(*allocator->blockTreeCacheOwner(), "full1");
    const auto path       = allocator->blockTreeCacheOwner()->tree()->findNode(CacheKeysType{100, 101, 102});
    ASSERT_EQ(path.size(), 1u);
    EXPECT_EQ(path.front()->group_set_resources[linear_set].device_blocks, (BlockIndicesType{blocks[0]}));
    EXPECT_EQ(path.front()->group_set_resources[full_set].device_blocks, (BlockIndicesType{blocks[3]}));

    linear_pool->decRef(linear_blocks);
    full_pool->decRef(full_blocks);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, DefaultHybridLinearPrefixReuseSupportsInsertThenReuse) {
    auto config = makeTinyHybridConfig();
    ASSERT_EQ(config.groupNums(), 2);
    EXPECT_TRUE(config.group("linear").policy.enable_prefix_reuse);

    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto seed_res    = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{100, 101, 102});
    auto seed_tokens = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/12, /*seq_size_per_block=*/4);

    MallocInfo seed_malloc{seed_res, seed_tokens};
    seed_malloc.enable_cache_lookup = false;
    seed_malloc.reuse_cache         = false;
    ASSERT_TRUE(allocator->malloc(seed_malloc).success);

    {
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{seed_res, seed_tokens, /*is_resident=*/false}, resident_prefix_length);
    }
    auto seed_match = allocator->blockTreeCacheOwner()->match(CacheKeysType{100, 101, 102});
    EXPECT_EQ(seed_match.matched_device_blocks, 3u);
    EXPECT_EQ(
        allocator->blockTreeCacheOwner()->matchedBlocksForGroup("linear", seed_match.matched_device_resources).size(),
        1u);
    block_tree_cache_test::releaseRequestRefsForTest(*allocator->blockTreeCacheOwner(),
                                                     seed_match.matched_device_resources);

    auto hit_res    = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{100, 101, 102, 103});
    auto hit_tokens = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/16, /*seq_size_per_block=*/4);

    MallocInfo hit_malloc{hit_res, hit_tokens};
    hit_malloc.enable_cache_lookup = true;
    hit_malloc.reuse_cache         = true;
    auto result                    = allocator->malloc(hit_malloc);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reuse_len, 12);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, PdDecodeLinearTailOnlyKeepsFullReuseAndLeavesLinearSlotsNull) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    const CacheKeysType seed_keys{100, 101, 102};
    auto                seed_res    = makeBatchResource(1, config, seed_keys);
    auto                seed_tokens = makeCompleteTokenIds(1, 12, 4);
    MallocInfo          seed_info{seed_res, seed_tokens};
    seed_info.enable_cache_lookup = false;
    seed_info.reuse_cache         = false;
    ASSERT_TRUE(allocator->malloc(seed_info).success);
    size_t resident_prefix_length = 0;
    allocator->insertIntoCache(InsertInfo{seed_res, seed_tokens, false}, resident_prefix_length);

    auto       decode_res    = makeBatchResource(1, config, CacheKeysType{100, 101, 102, 103});
    auto       decode_tokens = makeCompleteTokenIds(1, 16, 4);
    MallocInfo decode_info{decode_res, decode_tokens};
    decode_info.enable_cache_lookup        = true;
    decode_info.reuse_cache                = true;
    decode_info.pd_decode_linear_tail_only = true;
    const auto result                      = allocator->malloc(decode_info);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reuse_len, 12);

    const auto& full_blocks   = decode_res->blocks(0, "full1");
    const auto& linear_blocks = decode_res->blocks(0, "linear");
    ASSERT_EQ(full_blocks.size(), 4u);
    ASSERT_EQ(linear_blocks.size(), 4u);
    EXPECT_EQ(full_blocks[0], seed_res->blocks(0, "full1")[0]);
    EXPECT_EQ(full_blocks[1], seed_res->blocks(0, "full1")[1]);
    EXPECT_EQ(full_blocks[2], seed_res->blocks(0, "full1")[2]);
    EXPECT_TRUE(isNullBlockIdx(linear_blocks[0]));
    EXPECT_TRUE(isNullBlockIdx(linear_blocks[1]));
    // makeCompleteTokenIds(1, 16, 4) has exactly four logical slots.  The
    // default LINEAR policy has active_tail_blocks=1, so tail-only materializes
    // only slot 3; the first three historical slots stay logical NULLs.
    EXPECT_TRUE(isNullBlockIdx(linear_blocks[2]));
    EXPECT_FALSE(isNullBlockIdx(linear_blocks[3]));
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, PdDecodeLinearTailKeepsEntireActiveTailAfterFullPrefixHitWithReclaim) {
    for (bool enable_reclaim : {false, true}) {
        SCOPED_TRACE(enable_reclaim);
        auto config                        = makeTinyHybridConfig();
        config.enable_linear_cache_reclaim = enable_reclaim;
        std::vector<CacheGroupPolicy> policies;
        for (const auto& group : config.topology().groups()) {
            auto policy = group.policy;
            if (policy.group_type == CacheGroupType::LINEAR) {
                policy.active_tail_blocks = 2;
            }
            policies.push_back(policy);
        }
        setTestGroupPolicies(config, policies);
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
        ASSERT_TRUE(allocator->init());
        auto       seed_res    = makeBatchResource(1, config, CacheKeysType{100, 101, 102});
        auto       seed_tokens = makeCompleteTokenIds(1, 12, 4);
        MallocInfo seed_info{seed_res, seed_tokens};
        seed_info.enable_cache_lookup = false;
        seed_info.reuse_cache         = false;
        ASSERT_TRUE(allocator->malloc(seed_info).success);
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{seed_res, seed_tokens, false}, resident_prefix_length);

        auto       decode_res    = makeBatchResource(1, config, CacheKeysType{100, 101, 102, 103});
        auto       decode_tokens = makeCompleteTokenIds(1, 16, 4);
        MallocInfo decode_info{decode_res, decode_tokens};
        decode_info.enable_cache_lookup        = true;
        decode_info.reuse_cache                = true;
        decode_info.pd_decode_linear_tail_only = true;
        const auto result                      = allocator->malloc(decode_info);
        ASSERT_TRUE(result.success);
        EXPECT_EQ(result.reuse_len, 12);
        const auto& full   = decode_res->blocks(0, "full1");
        const auto& linear = decode_res->blocks(0, "linear");
        ASSERT_EQ(full.size(), 4u);
        ASSERT_EQ(linear.size(), 4u);
        EXPECT_TRUE(std::equal(full.begin(), full.begin() + 3, seed_res->blocks(0, "full1").begin()));
        EXPECT_TRUE(isNullBlockIdx(linear[0]));
        EXPECT_TRUE(isNullBlockIdx(linear[1]));
        // Since #1574 the first (prefill-shaped) allocation materializes only
        // slots beyond the matched prefix, so the active-tail slot inside the
        // reused Full prefix stays a logical NULL until an increment needs it.
        EXPECT_TRUE(isNullBlockIdx(linear[2]));
        EXPECT_FALSE(isNullBlockIdx(linear[3]));

        // Grow beyond the matched prefix: with active_tail_blocks=2 the entire
        // active tail (both trailing slots) stays materialized while retired
        // history slots keep their logical NULLs.
        decode_tokens->setSeqLength(20);
        MallocInfo incr_info{decode_res, decode_tokens};
        incr_info.enable_cache_lookup        = false;
        incr_info.reuse_cache                = true;
        incr_info.pd_decode_linear_tail_only = true;
        ASSERT_TRUE(allocator->malloc(incr_info).success);
        const auto& grown = decode_res->blocks(0, "linear");
        ASSERT_EQ(grown.size(), 5u);
        EXPECT_TRUE(isNullBlockIdx(grown[0]));
        EXPECT_TRUE(isNullBlockIdx(grown[1]));
        EXPECT_TRUE(isNullBlockIdx(grown[2]));
        EXPECT_FALSE(isNullBlockIdx(grown[3]));
        EXPECT_FALSE(isNullBlockIdx(grown[4]));
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, PdDecodeLinearTailOnlyIncrementKeepsLogicalNullSlots) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/8, /*seq_size_per_block=*/4);
    auto       resource  = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{});
    MallocInfo init_info{resource, token_ids};
    init_info.enable_cache_lookup        = false;
    init_info.reuse_cache                = true;
    init_info.pd_decode_linear_tail_only = true;
    ASSERT_TRUE(allocator->malloc(init_info).success);

    token_ids->setSeqLength(9);  // Crosses from two logical blocks to three.
    MallocInfo incr_info{resource, token_ids};
    incr_info.enable_cache_lookup        = false;
    incr_info.reuse_cache                = true;
    incr_info.pd_decode_linear_tail_only = true;
    ASSERT_TRUE(allocator->malloc(incr_info).success);

    const auto& linear_blocks = resource->blocks(0, "linear");
    ASSERT_EQ(linear_blocks.size(), 3u);
    EXPECT_TRUE(isNullBlockIdx(linear_blocks[0]));
    EXPECT_FALSE(isNullBlockIdx(linear_blocks[1]));  // The previous decode tail remains usable.
    EXPECT_FALSE(isNullBlockIdx(linear_blocks[2]));
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, PdDecodeLinearTailOnlyAdmissionIgnoresHistoricalLinearDemand) {
    struct AdmissionCase {
        int reserve_step;
        int linear_pool_blocks;
        int expected_linear_blocks;
        int expected_full_blocks;
    };

    for (const AdmissionCase test_case : {AdmissionCase{0, 4, 1, 16}, AdmissionCase{8, 9, 1, 18}}) {
        SCOPED_TRACE(test_case.reserve_step);
        // Keep-history baseline: a full-checkpoint reuse window must reserve the
        // whole 16-slot LINEAR history, which the small pool cannot hold.
        auto legacy_config                     = makeTinyHybridConfig();
        legacy_config.reuse_cache_tail_blocks  = 16;
        setGroupBlockCounts(legacy_config, test_case.linear_pool_blocks, /*full_count=*/20);

        auto legacy_allocator =
            std::make_shared<TestHybridTypeCoordinatorCacheManager>(legacy_config, AllocationType::DEVICE);
        ASSERT_TRUE(legacy_allocator->init());
        auto legacy_resource = makeBatchResource(/*batch_size=*/1, legacy_config, CacheKeysType{});
        auto legacy_tokens   = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/64, /*seq_size_per_block=*/4);
        legacy_tokens->setReserveStep(test_case.reserve_step);
        MallocInfo legacy_info{legacy_resource, legacy_tokens};
        legacy_info.enable_cache_lookup = false;
        legacy_info.reuse_cache         = true;
        EXPECT_FALSE(legacy_allocator->malloc(legacy_info).success);

        auto config = makeTinyHybridConfig();
        setGroupBlockCounts(config, test_case.linear_pool_blocks, /*full_count=*/20);
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
        ASSERT_TRUE(allocator->init());
        auto resource = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{});
        auto tokens   = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/64, /*seq_size_per_block=*/4);
        tokens->setReserveStep(test_case.reserve_step);

        const int    estimate           = allocator->estimateBatchPeakNeedBlocks(resource,
                                                                    /*seq_len=*/64,
                                                                    /*common_seq_len=*/64,
                                                                    /*remaining_tokens=*/0,
                                                                    test_case.reserve_step,
                                                                    /*enable_reuse_cache=*/true,
                                                                    /*target_batch_size=*/1,
                                                                    LinearCachePolicy::TAIL_ONLY);
        const auto   linear_pool        = poolForTag(*allocator, "linear");
        const auto   full_pool          = poolForTag(*allocator, "full1");
        const size_t linear_free_before = linear_pool->freeBlocksNum();
        const size_t full_free_before   = full_pool->freeBlocksNum();

        MallocInfo info{resource, tokens};
        info.enable_cache_lookup        = false;
        info.reuse_cache                = true;
        info.pd_decode_linear_tail_only = true;
        ASSERT_TRUE(allocator->malloc(info).success);

        const int linear_used = static_cast<int>(linear_free_before - linear_pool->freeBlocksNum());
        const int full_used   = static_cast<int>(full_free_before - full_pool->freeBlocksNum());
        EXPECT_EQ(linear_used, test_case.expected_linear_blocks);
        EXPECT_EQ(full_used, test_case.expected_full_blocks);
        EXPECT_EQ(linear_used + full_used, estimate);
        // The prefill-shaped LINEAR malloc ignores the reserve step, so the row
        // stays at sequence slots; the scratch materializes on decode increments.
        const int expected_linear_slots = 16;
        EXPECT_EQ(resource->blocksNum(0, "linear"), expected_linear_slots);
        EXPECT_EQ(resource->blocksNum(0, "full1"), test_case.expected_full_blocks);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, PdDecodeLinearTailOnlyRetainsReserveScratchAndMatchesEstimate) {
    for (const int reserve_step : {7, 8}) {
        SCOPED_TRACE(reserve_step);
        auto config    = makeTinyHybridConfig();
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
        ASSERT_TRUE(allocator->init());

        auto resource  = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{});
        auto token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/4, /*seq_size_per_block=*/4);
        token_ids->setReserveStep(reserve_step);

        const int    expected_blocks = allocator->estimateBatchPeakNeedBlocks(resource,
                                                                           /*seq_len=*/4,
                                                                           /*common_seq_len=*/4,
                                                                           /*remaining_tokens=*/0,
                                                                           reserve_step,
                                                                           /*enable_reuse_cache=*/true,
                                                                           /*target_batch_size=*/1,
                                                                           LinearCachePolicy::TAIL_ONLY);
        const size_t free_before =
            allocator->groupBlockPools()[0]->freeBlocksNum() + allocator->groupBlockPools()[1]->freeBlocksNum();

        MallocInfo info{resource, token_ids};
        info.enable_cache_lookup        = false;
        info.reuse_cache                = true;
        info.pd_decode_linear_tail_only = true;
        ASSERT_TRUE(allocator->malloc(info).success);

        const size_t free_after =
            allocator->groupBlockPools()[0]->freeBlocksNum() + allocator->groupBlockPools()[1]->freeBlocksNum();
        EXPECT_EQ(static_cast<int>(free_before - free_after), expected_blocks);
        // Since #1574 the first (prefill-shaped) allocation is lazy: it
        // materializes one active-tail LINEAR slot and appends no scratch.
        const auto& linear_blocks = resource->blocks(0, "linear");
        ASSERT_EQ(linear_blocks.size(), 1u);
        EXPECT_FALSE(isNullBlockIdx(linear_blocks[0]));

        // The first decode-path increment materializes the reserve scratch.
        token_ids->setSeqLength(5);  // Crosses from one logical block to two.
        MallocInfo incr_info{resource, token_ids};
        incr_info.enable_cache_lookup          = false;
        incr_info.reuse_cache                  = true;
        incr_info.pd_decode_linear_tail_only   = true;
        incr_info.enable_remove_skipped_blocks = true;
        ASSERT_TRUE(allocator->malloc(incr_info).success);
        const auto& grown = resource->blocks(0, "linear");
        ASSERT_EQ(grown.size(), static_cast<size_t>(1 + reserve_step));
        for (const auto block : grown) {
            EXPECT_FALSE(isNullBlockIdx(block));
        }
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, PdDecodeLinearTailOnlyDoesNotReuseAllLinearTopology) {
    auto config = makeSimpleLinearCacheConfig(
        /*layer_num=*/1, /*block_num=*/4, /*tokens_per_block=*/4, rtp_llm::DataType::TYPE_FP16);
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto pool     = poolForTag(*allocator, "linear");
    auto blocks   = allocateReferencedBlocks(pool, 2);
    auto resource = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{500, 501});
    resource->mutableBlockIds(0, "linear").assign(blocks);
    size_t resident_prefix_length = 0;
    allocator->insertIntoCache(InsertInfo{resource, nullptr, false}, resident_prefix_length);

    const auto match = allocator->blockTreeCacheOwner()->match(CacheKeysType{500, 501}, {}, true, std::nullopt, true);
    EXPECT_EQ(match.matched_device_blocks, 0u);
    block_tree_cache_test::releaseRequestRefsForTest(*allocator->blockTreeCacheOwner(), match.matched_device_resources);
    pool->decRef(blocks);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, PdDecodeLinearTailOnlyPublishesFullGroupWithoutLinearResource) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto       linear_pool   = poolForTag(*allocator, "linear");
    auto       full_pool     = poolForTag(*allocator, "full1");
    const auto linear_blocks = allocateReferencedBlocks(linear_pool, 2);
    const auto full_blocks   = allocateReferencedBlocks(full_pool, 2);
    auto       batch_res     = makeBatchResource(1, config, CacheKeysType{200, 201});
    batch_res->mutableBlockIds(0, "linear").assign({linear_blocks[0], linear_blocks[1]});
    batch_res->mutableBlockIds(0, "full1").assign({full_blocks[0], full_blocks[1]});

    InsertInfo insert_info{batch_res, nullptr, false};
    insert_info.pd_decode_linear_tail_only = true;
    size_t resident_prefix_length          = 0;
    allocator->insertIntoCache(insert_info, resident_prefix_length);

    const auto linear_set = groupSetIdForTag(*allocator->blockTreeCacheOwner(), "linear");
    const auto full_set   = groupSetIdForTag(*allocator->blockTreeCacheOwner(), "full1");
    const auto path       = allocator->blockTreeCacheOwner()->tree()->findNode(CacheKeysType{200, 201});
    ASSERT_EQ(path.size(), 2u);
    EXPECT_TRUE(path[0]->group_set_resources[linear_set].is_empty());
    EXPECT_TRUE(path[1]->group_set_resources[linear_set].is_empty());
    EXPECT_EQ(path[0]->group_set_resources[full_set].device_blocks, (BlockIndicesType{full_blocks[0]}));
    EXPECT_EQ(path[1]->group_set_resources[full_set].device_blocks, (BlockIndicesType{full_blocks[1]}));

    const auto ordinary_match = allocator->blockTreeCacheOwner()->match(CacheKeysType{200, 201});
    EXPECT_EQ(ordinary_match.matched_device_blocks, 0u);
    const auto pd_match =
        allocator->blockTreeCacheOwner()->match(CacheKeysType{200, 201}, {}, true, std::nullopt, true);
    EXPECT_EQ(pd_match.matched_device_blocks, 2u);
    EXPECT_TRUE(std::all_of(pd_match.matched_device_resources.begin(),
                            pd_match.matched_device_resources.end(),
                            [&](const MultiNodeResource& resource) {
                                return allocator->blockTreeCacheOwner()->groupSets()[resource.group_set_id]->groupType()
                                       != CacheGroupType::LINEAR;
                            }));
    block_tree_cache_test::releaseRequestRefsForTest(*allocator->blockTreeCacheOwner(),
                                                     ordinary_match.matched_device_resources);
    block_tree_cache_test::releaseRequestRefsForTest(*allocator->blockTreeCacheOwner(),
                                                     pd_match.matched_device_resources);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, PdDecodeLinearTailOnlySkipsLinearLowerTierDescriptors) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);

    KVCacheConfig tiered_config;
    tiered_config.enable_memory_cache  = true;
    tiered_config.memory_cache_size_mb = 1;
    allocator->setBlockTreeCacheConfigForTest(std::move(tiered_config));
    ASSERT_TRUE(allocator->init());

    const auto& cache           = allocator->blockTreeCacheOwner();
    auto        transfer_engine = std::make_shared<PausableHybridPerRankBlockTransferEngine>(cache->groupSets());
    cache->transfer_dispatcher_->per_rank_engine_ = transfer_engine;
    ScopedHybridTransferRelease transfer_release(transfer_engine);

    const CacheKeysType                        cached_keys{300, 301};
    std::vector<std::vector<GroupSetResource>> slots(cached_keys.size(),
                                                     std::vector<GroupSetResource>(cache->groupSets().size()));
    for (const GroupSetPtr& group_set : cache->groupSets()) {
        ASSERT_NE(group_set->hostPool(), nullptr);
        for (size_t path_index = 0; path_index < cached_keys.size(); ++path_index) {
            const BlockIdxType source_block = group_set->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
            ASSERT_FALSE(isNullBlockIdx(source_block));
            slots[path_index][group_set->groupSetId()].host_block = source_block;
        }
    }
    ASSERT_TRUE(block_tree_cache_test::insertGroupSetResources(*cache, cached_keys, slots));

    auto       request_resource = makeBatchResource(1, config, CacheKeysType{300, 301, 302});
    auto       request_tokens   = makeCompleteTokenIds(1, 9, 4);
    MallocInfo request_info{request_resource, request_tokens};
    request_info.enable_cache_lookup        = true;
    request_info.reuse_cache                = true;
    request_info.pd_decode_linear_tail_only = true;
    const auto result                       = allocator->malloc(request_info);
    ASSERT_TRUE(result.success);
    const auto context = std::dynamic_pointer_cast<LoadAsyncContext>(result.async_context);
    ASSERT_NE(context, nullptr);
    ASSERT_FALSE(context->loadDescs().empty());
    EXPECT_TRUE(
        std::all_of(context->loadDescs().begin(), context->loadDescs().end(), [&](const TransferDescriptor& desc) {
            return cache->groupSets()[desc.group_set_id]->groupType() != CacheGroupType::LINEAR;
        }));
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, ConvertIndexToBufferAndAllLayerCacheBaseSmoke) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    CoordinatorCacheManager* base = allocator.get();
    auto                     buf0 = base->convertIndexToBuffer(/*layer_id=*/0, /*block_id=*/1);
    ASSERT_FALSE(buf0.empty());
    EXPECT_NE(buf0[0].addr, nullptr);

    auto linear_buf = base->convertIndexToBuffer(/*layer_id=*/0, "linear", /*block_id=*/1);
    auto full_buf   = base->convertIndexToBuffer(/*layer_id=*/2, "full1", /*block_id=*/1);
    ASSERT_FALSE(linear_buf.empty());
    ASSERT_FALSE(full_buf.empty());
    EXPECT_NE(linear_buf[0].addr, nullptr);
    EXPECT_NE(full_buf[0].addr, nullptr);
    EXPECT_EQ(linear_buf[0].size_bytes, config.topology().group("linear").kvBlockStrideBytes());
    EXPECT_EQ(full_buf[0].size_bytes, config.topology().group("full1").kvBlockStrideBytes());
    EXPECT_LT(linear_buf[0].size_bytes,
              std::max(config.topology().group("linear").kvBlockStrideBytes(),
                       config.topology().group("full1").kvBlockStrideBytes()));

    auto layout = allocator->allLayerCacheBase();
    EXPECT_EQ(layout.groups().size(), static_cast<size_t>(config.groupNums()));
    ASSERT_EQ(layout.topology().layers().size(), static_cast<size_t>(config.layer_num));
    for (size_t i = 0; i < layout.topology().layers().size(); ++i) {
        for (const auto& tag : layout.topology().layer(static_cast<int>(i)).group_tags) {
            EXPECT_TRUE(layout.group(tag).hasLayer(i));
        }
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, IncrMallocRollbackFreesPartiallyAllocatedBlocks) {
    const std::string full_tag = "z_full";
    auto              config   = makeTinyHybridConfig(full_tag);
    ASSERT_LT(config.topology().groupIdForTag("linear"), config.topology().groupIdForTag(full_tag));
    setGroupBlockCounts(config, 6, 6);  // Five usable blocks per pool.
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto linear_pool = poolForTag(*allocator, "linear");
    auto full_pool   = poolForTag(*allocator, full_tag);

    auto batch_res =
        makeBatchResource(/*batch_size=*/1, config, CacheKeysType{100, 101, 102}, /*reorder_resource=*/true);
    // Disable device cache reuse (makes linear group allocate only tail for new resources).

    // Initial small allocation: seq_len=4 => 1 resource per group.
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/4, /*seq_size_per_block=*/4);
    MallocInfo init_info{batch_res, token_ids};
    init_info.enable_cache_lookup = false;
    auto init_result              = allocator->malloc(init_info);
    ASSERT_TRUE(init_result.success);
    ASSERT_EQ(batch_res->blocksNum(0, "linear"), 1);
    ASSERT_EQ(batch_res->blocksNum(0, full_tag), 1);

    const auto linear_block_before = batch_res->blocks(0, "linear")[0];
    const auto full_block_before   = batch_res->blocks(0, full_tag)[0];

    // LINEAR can grow by two blocks; FULL has only one spare and fails afterward.
    const auto linear_free_before = linear_pool->freeBlocksNum();
    ASSERT_GE(linear_free_before, 2u);
    auto keep = allocateReferencedBlocks(full_pool, full_pool->freeBlocksNum() - 1);
    ASSERT_EQ(full_pool->freeBlocksNum(), 1u);
    const auto linear_ref_before = linear_pool->refCount(linear_block_before);
    const auto full_ref_before   = full_pool->refCount(full_block_before);

    // Incr to seq_len=9 => 3 resources per group. Linear allocates 2 blocks and Full then needs 2 more.
    token_ids->setSeqLength(9);
    MallocInfo incr_info{batch_res, token_ids};
    incr_info.enable_cache_lookup = false;
    auto incr_result              = allocator->malloc(incr_info);
    EXPECT_FALSE(incr_result.success);

    // Rollback should restore original sizes and keep original blocks.
    ASSERT_EQ(batch_res->blocksNum(0, "linear"), 1);
    ASSERT_EQ(batch_res->blocksNum(0, full_tag), 1);
    EXPECT_EQ(batch_res->blocks(0, "linear")[0], linear_block_before);
    EXPECT_EQ(batch_res->blocks(0, full_tag)[0], full_block_before);

    // Both pool capacities and original request refs survive rollback.
    EXPECT_EQ(linear_pool->freeBlocksNum(), linear_free_before);
    EXPECT_EQ(full_pool->freeBlocksNum(), 1u);
    EXPECT_EQ(linear_pool->refCount(linear_block_before), linear_ref_before);
    EXPECT_EQ(full_pool->refCount(full_block_before), full_ref_before);

    // Cleanup.
    full_pool->decRef(keep);
    allocator->free(FreeInfo{batch_res, nullptr});
}

// Prefill init path (StreamCacheResource::initKVBlock sets enable_remove_skipped_blocks=false).
// The reused state must survive prefill even when it precedes the new tail window.
TEST_F(HybridTypeCoordinatorCacheManagerTest, PrefillInitSkipsSparseCleanupAndPreservesReusedLinearTail) {
    auto config = makeTinyHybridConfig();
    setGroupBlockCounts(config, 16, 16);  // Enough capacity for cached and new blocks in each pool.
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    CacheKeysType shared_keys = {100, 101, 102};
    const auto    seeded      = seedCompleteBlockTreePath(allocator, shared_keys);
    ASSERT_TRUE(seeded.success);
    const auto& cached_linear_blocks = seeded.blocks_by_tag.at("linear");
    ASSERT_EQ(cached_linear_blocks.size(), 3u);

    // Request has 5 keys; allocator drops the last before matching, leaving {100,101,102,103}.
    // Full matches the first 3 (103 is absent); linear joint backoff stops at pos=2 => reuse_blocks_len=3.
    auto batch_res = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{100, 101, 102, 103, 104});

    // seq_len=20 => 5 resources. the final two-block tail starts at pos 3.
    auto token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/20, /*seq_size_per_block=*/4);

    MallocInfo info{batch_res, token_ids};
    info.enable_cache_lookup          = true;
    info.reuse_cache                  = true;
    info.enable_remove_skipped_blocks = false;  // prefill init path
    auto result                       = allocator->malloc(info);
    ASSERT_TRUE(result.success);

    const auto& linear_out = batch_res->blocks(0, "linear");
    ASSERT_EQ(linear_out.size(), 5u);
    EXPECT_TRUE(isNullBlockIdx(linear_out[0]));
    EXPECT_TRUE(isNullBlockIdx(linear_out[1]));
    EXPECT_EQ(linear_out[2], cached_linear_blocks[2]) << "reused linear tail must survive prefill init";
    EXPECT_FALSE(isNullBlockIdx(linear_out[3]));
    EXPECT_FALSE(isNullBlockIdx(linear_out[4]));
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, PrefillReuseTailAllocatesExactCapacityWithoutBackfill) {
    for (const int tail : {3, std::numeric_limits<int>::max()}) {
        for (const int reuse_slots : {2, 4, 5}) {
            SCOPED_TRACE(::testing::Message() << "tail=" << tail << " reuse_slots=" << reuse_slots);
            auto config                    = makeTinyHybridConfig();
            config.reuse_cache_tail_blocks = tail;
            const int new_blocks           = std::min(tail, 6 - reuse_slots);
            setGroupBlockCounts(config, new_blocks + 2, 7);
            auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
            ASSERT_TRUE(allocator->init());
            auto          linear_pool   = poolForTag(*allocator, "linear");
            auto          full_pool     = poolForTag(*allocator, "full1");
            auto          linear_blocks = allocateReferencedBlocks(linear_pool, 1);
            auto          full_blocks   = allocateReferencedBlocks(full_pool, reuse_slots);
            CacheKeysType keys{100, 101, 102, 103, 104, 105};
            CacheKeysType prefix(keys.begin(), keys.begin() + reuse_slots);
            auto          seed = makeBatchResource(1, config, prefix);
            seed->mutableBlockIds(0, "linear").resize(reuse_slots);
            seed->mutableBlockIds(0, "linear").setAt(reuse_slots - 1, linear_blocks[0]);
            seed->mutableBlockIds(0, "full1").assign(full_blocks);
            size_t resident_prefix_length = 0;
            allocator->insertIntoCache(InsertInfo{seed, nullptr, false}, resident_prefix_length);
            allocator->free(FreeInfo{seed, nullptr});

            auto       resource = makeBatchResource(1, config, keys);
            auto       tokens   = makeCompleteTokenIds(1, 24, 4);
            MallocInfo info{resource, tokens};
            const auto result = allocator->malloc(info);
            ASSERT_TRUE(result.success);
            EXPECT_EQ(result.reuse_len, reuse_slots * 4);
            const auto& blocks = resource->blocks(0, "linear");
            ASSERT_EQ(blocks.size(), 6u);
            EXPECT_EQ(blocks[reuse_slots - 1], linear_blocks[0]);
            EXPECT_EQ(countValidBlocks(blocks), new_blocks + 1);
            EXPECT_EQ(linear_pool->freeBlocksNum(), 0u);
            for (int pos = 0; pos < 6; ++pos) {
                EXPECT_EQ(!isNullBlockIdx(blocks[pos]), pos == reuse_slots - 1 || pos >= 6 - new_blocks);
            }
            allocator->free(FreeInfo{resource, tokens});
        }
    }
}

// Decode path (StreamCacheResource::incrKVBlock sets enable_remove_skipped_blocks=true).
// The allocator is invoked on an already-populated resource, so malloc() dispatches directly
// to incrMalloc(). Cleanup retains the decode read state and current state independently of n.
TEST_F(HybridTypeCoordinatorCacheManagerTest, DecodeIncrMallocAppliesSparseCleanupOnLinearGroups) {
    auto config = makeTinyHybridConfig();
    config.reuse_cache_tail_blocks = 10000;
    setGroupBlockCounts(config, 7, 7);  // Six usable blocks per independent pool.
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto linear_pool = poolForTag(*allocator, "linear");
    auto full_pool   = poolForTag(*allocator, "full1");

    auto linear_alloc = linear_pool->malloc(6).value();
    auto full_alloc   = full_pool->malloc(6).value();
    ASSERT_EQ(linear_alloc.size(), 6u);
    ASSERT_EQ(full_alloc.size(), 6u);
    linear_pool->incRef(linear_alloc);
    full_pool->incRef(full_alloc);

    auto batch_res = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{}, /*reorder_resource=*/true);
    batch_res->mutableBlockIds(0, "linear").assign(linear_alloc);
    batch_res->mutableBlockIds(0, "full1").assign(full_alloc);
    ASSERT_GT(batch_res->curBlocksNum(), 0);

    // seq_len=24 => 6 resources; current_blocks==6 so group malloc is a no-op and only cleanup runs.
    auto token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/24, /*seq_size_per_block=*/4);

    MallocInfo info{batch_res, token_ids};
    info.enable_cache_lookup          = false;
    info.reuse_cache                  = true;
    info.enable_remove_skipped_blocks = true;  // decode path
    auto result                       = allocator->malloc(info);
    ASSERT_TRUE(result.success);

    // Decode retains positions 4 and 5 even when the prefill tail is large.
    const auto& linear_out = batch_res->blocks(0, "linear");
    ASSERT_EQ(linear_out.size(), 6u);
    EXPECT_TRUE(isNullBlockIdx(linear_out[0]));
    EXPECT_TRUE(isNullBlockIdx(linear_out[1]));
    EXPECT_TRUE(isNullBlockIdx(linear_out[2]));
    EXPECT_TRUE(isNullBlockIdx(linear_out[3]));
    EXPECT_FALSE(isNullBlockIdx(linear_out[4]));
    EXPECT_FALSE(isNullBlockIdx(linear_out[5]));

    // Full group is untouched by sparse cleanup.
    const auto& full_out = batch_res->blocks(0, "full1");
    ASSERT_EQ(full_out.size(), 6u);
    for (size_t i = 0; i < full_out.size(); ++i) {
        EXPECT_EQ(full_out[i], full_alloc[i]);
        EXPECT_EQ(full_pool->refCount(full_alloc[i]), 1u);
    }
    EXPECT_EQ(linear_pool->freeBlocksNum(), 4u);
    EXPECT_EQ(full_pool->freeBlocksNum(), 0u);
    allocator->free(FreeInfo{batch_res, nullptr});
    EXPECT_EQ(linear_pool->freeBlocksNum(), 6u);
    EXPECT_EQ(full_pool->freeBlocksNum(), 6u);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, ReclaimPeakForecastRequiresConfigAndRequestOptIn) {
    for (const bool enabled : {false, true}) {
        SCOPED_TRACE(enabled);
        auto config                        = makeTinyHybridConfig();
        config.enable_linear_cache_reclaim = enabled;
// Full-checkpoint materialization window, the pre-#1574 linear_step=1
        config.reuse_cache_tail_blocks     = std::numeric_limits<int>::max();
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
        ASSERT_TRUE(allocator->init());
        auto resource = makeBatchResource(1, config, {});

        const int legacy = estimateBatchPeakForSingleSequence(*allocator, resource, 24, 80, 0, true);
        EXPECT_EQ(
            estimateBatchPeakForSingleSequence(*allocator, resource, 24, 80, 0, true, LinearCachePolicy::KEEP_HISTORY),
            legacy);
        const int forecast = estimateBatchPeakForSingleSequence(
            *allocator, resource, 24, 80, 0, true, LinearCachePolicy::RECLAIM_COMMITTED);
        if (enabled) {
            EXPECT_LT(forecast, legacy);
        } else {
            EXPECT_EQ(forecast, legacy);
        }
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, ReclaimPeakForecastPreservesInitialPrefillPeak) {
    auto config                        = makeTinyHybridConfig();
    config.enable_linear_cache_reclaim = true;
// Full-checkpoint materialization window, the pre-#1574 linear_step=1
    config.reuse_cache_tail_blocks     = std::numeric_limits<int>::max();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    auto resource = makeBatchResource(1, config, {});

    // The complete prompt is allocated before any forward/commit can retire a checkpoint: six blocks per group.
    EXPECT_EQ(
        estimateBatchPeakForSingleSequence(*allocator, resource, 24, 0, 0, true, LinearCachePolicy::RECLAIM_COMMITTED),
        12);
    EXPECT_GE(
        estimateBatchPeakForSingleSequence(*allocator, resource, 24, 80, 0, true, LinearCachePolicy::RECLAIM_COMMITTED),
        12);
    EXPECT_LT(
        estimateBatchPeakForSingleSequence(*allocator, resource, 24, 80, 0, true, LinearCachePolicy::RECLAIM_COMMITTED),
        estimateBatchPeakForSingleSequence(*allocator, resource, 24, 80, 0, true, LinearCachePolicy::KEEP_HISTORY));
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, ReclaimPeakForecastFallsBackForUnsafeLayoutsAndStorage) {
    struct Case {
        int  current_width;
        int  target_width;
        bool cp_sharded;
        bool device_cache;
    };
    for (const auto& test_case :
         std::vector<Case>{{1, 2, false, true}, {2, 1, false, true}, {1, 1, true, true}, {1, 1, false, false}}) {
        SCOPED_TRACE(::testing::Message()
                     << "current=" << test_case.current_width << " target=" << test_case.target_width
                     << " cp=" << test_case.cp_sharded << " device_cache=" << test_case.device_cache);
        auto config                        = makeTinyHybridConfig();
        config.enable_linear_cache_reclaim = true;
// Full-checkpoint materialization window, the pre-#1574 linear_step=1
        config.reuse_cache_tail_blocks     = std::numeric_limits<int>::max();
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
        KVCacheConfig kv_config;
        kv_config.enable_device_cache = test_case.device_cache;
        allocator->setBlockTreeCacheConfigForTest(kv_config);
        ASSERT_TRUE(allocator->init());
        if (test_case.cp_sharded) {
            allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, config.seq_size_per_block));
        }
        auto resource = makeBatchResource(test_case.current_width, config, {});
        auto estimate = [&](LinearCachePolicy linear_cache_policy) {
            return allocator->estimateBatchPeakNeedBlocks(
                resource, 24, 24, 80, 0, true, test_case.target_width, linear_cache_policy);
        };
        EXPECT_EQ(estimate(LinearCachePolicy::RECLAIM_COMMITTED), estimate(LinearCachePolicy::KEEP_HISTORY));

        // The same guard applies after initial allocation and before a future batch expansion.
        for (int batch = 0; batch < test_case.current_width; ++batch) {
            resource->setBatchBlocks(batch, "linear", {1, 2, 3, 4, 5, 6});
            resource->setBatchBlocks(batch, "full1", {1, 2, 3, 4, 5, 6});
        }
        EXPECT_EQ(estimate(LinearCachePolicy::RECLAIM_COMMITTED), estimate(LinearCachePolicy::KEEP_HISTORY));
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, ReclaimPeakForecastDoesNotCreditSharedOrLoadPinnedCurrentBlocks) {
    auto config                        = makeTinyHybridConfig();
    config.enable_linear_cache_reclaim = true;
// Full-checkpoint materialization window, the pre-#1574 linear_step=1
    config.reuse_cache_tail_blocks     = std::numeric_limits<int>::max();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    auto       linear_pool = poolForTag(*allocator, "linear");
    auto       full_pool   = poolForTag(*allocator, "full1");
    const auto linear      = allocateReferencedBlocks(linear_pool, 6);
    const auto full        = allocateReferencedBlocks(full_pool, 6);
    auto       resource    = makeBatchResource(1, config, {100, 101, 102, 103, 104, 105});
    resource->mutableBlockIds(0, "linear").assign(linear);
    resource->mutableBlockIds(0, "full1").assign(full);

    // A second request and an in-flight load keep the current history active even if this request retires it later.
    linear_pool->incRef(linear);
    linear_pool->incTreeRef(linear, BlockTreeRefType::LOAD);
    const auto available_before = allocator->availableBlocksNum();
    EXPECT_EQ(
        estimateBatchPeakForSingleSequence(*allocator, resource, 24, 0, 0, true, LinearCachePolicy::RECLAIM_COMMITTED),
        0);
    EXPECT_EQ(
        estimateBatchPeakForSingleSequence(*allocator, resource, 24, 4, 0, true, LinearCachePolicy::RECLAIM_COMMITTED),
        2);
    const int forecast =
        estimateBatchPeakForSingleSequence(*allocator, resource, 24, 40, 0, true, LinearCachePolicy::RECLAIM_COMMITTED);
    // Ten future FULL blocks and at least one future LINEAR allocation cannot use any current-block release credit.
    EXPECT_GE(forecast, 11);
    // Pinned current blocks (a concurrent request plus an in-flight load) cannot
    // be released, so the reclaim forecast stays above the keep-history estimate
    // instead of dropping below it in this pinned scenario.
    EXPECT_GT(
        forecast,
        estimateBatchPeakForSingleSequence(*allocator, resource, 24, 40, 0, true, LinearCachePolicy::KEEP_HISTORY));
    EXPECT_EQ(allocator->availableBlocksNum(), available_before);
    EXPECT_EQ(resource->blocks(0, "linear"), linear);
    for (const auto block : linear) {
        EXPECT_EQ(linear_pool->refCount(block), 3u);
    }

    linear_pool->decTreeRef(linear, BlockTreeRefType::LOAD);
    linear_pool->decRef(linear);
    linear_pool->decRef(linear);
    full_pool->decRef(full);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, ReviewRegressionPublishedPrefillSurvivesReplayPruning) {
    for (const int tail : {1, std::numeric_limits<int>::max()}) {
        for (const bool prune : {false, true}) {
            for (const bool publish_before_decode : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "tail=" << tail << " prune=" << prune
                                                  << " prefill_published=" << publish_before_decode);
                auto config                    = makeTinyHybridConfig();
                config.reuse_cache_tail_blocks = tail;
                config.linear_replay.group_ids = {static_cast<int>(config.topology().groupIdForTag("linear"))};
                setGroupBlockCounts(config, 12, 24);
                auto allocator =
                    std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
                ASSERT_TRUE(allocator->init());
                auto                linear_pool = poolForTag(*allocator, "linear");
                auto                full_pool   = poolForTag(*allocator, "full1");
                const auto          linear      = allocateReferencedBlocks(linear_pool, tail == 1 ? 3 : 7);
                const auto          full        = allocateReferencedBlocks(full_pool, 7);
                const CacheKeysType keys{100, 101, 102, 103, 104, 105, 106, 107};
                auto resource = makeBatchResource(1, config, CacheKeysType(keys.begin(), keys.begin() + 7));
                if (tail == 1) {
                    resource->mutableBlockIds(0, "linear")
                        .assign({NULL_BLOCK_IDX,
                                 NULL_BLOCK_IDX,
                                 NULL_BLOCK_IDX,
                                 NULL_BLOCK_IDX,
                                 linear[0],
                                 linear[1],
                                 linear[2]});
                } else {
                    resource->mutableBlockIds(0, "linear").assign(linear);
                }
                resource->mutableBlockIds(0, "full1").assign(full);
                // Prefill ends at 20 tokens; the two later slots are mutable replay tails.
                resource->cacheResource(0).restrictLinearReplayPrefix("linear", 5);
                resource->cacheResource(0).setLinearReplayActiveBegin("linear", 5);
                size_t resident_prefix_length = 0;
                if (publish_before_decode) {
                    resource->setBatchCacheKeys(0, CacheKeysType(keys.begin(), keys.begin() + 5));
                    allocator->insertIntoCache(InsertInfo{resource, nullptr, false}, resident_prefix_length);
                    resource->setBatchCacheKeys(0, CacheKeysType(keys.begin(), keys.begin() + 7));
                }
                if (prune) {
                    auto       tokens = makeCompleteTokenIds(1, 28, 4);
                    MallocInfo info{resource, tokens};
                    info.enable_cache_lookup = false;
                    info.preserve_inflight   = true;
                    ASSERT_TRUE(allocator->malloc(info).success);
                    EXPECT_TRUE(isNullBlockIdx(resource->blocks(0, "linear")[4]));
                }
                EXPECT_FALSE(resource->cacheResource(0).canPublishLinearReplayBlock("linear", 5));
                EXPECT_FALSE(resource->cacheResource(0).canPublishLinearReplayBlock("linear", 6));
                allocator->insertIntoCache(InsertInfo{resource, nullptr, false}, resident_prefix_length);
                allocator->free(FreeInfo{resource, nullptr});

                auto       next   = makeBatchResource(1, config, keys);
                auto       tokens = makeCompleteTokenIds(1, 29, 4);
                MallocInfo info{next, tokens};
                info.reuse_cache  = true;
                const auto result = allocator->malloc(info);
                ASSERT_TRUE(result.success);
                // This characterizes the reported performance regression. Already
                // published Prefill state survives, but a Decode-only publication loses it.
                EXPECT_EQ(result.reuse_len, prune && !publish_before_decode ? 0 : 20);
                allocator->free(FreeInfo{next, tokens});
            }
        }
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, InflightGrowthReclaimsOnlyBeforeCommittedLinearTail) {
    auto config = makeTinyHybridConfig();
    setGroupBlockCounts(config, 13, 13);
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    auto       linear_pool = poolForTag(*allocator, "linear");
    auto       full_pool   = poolForTag(*allocator, "full1");
    const auto linear      = allocateReferencedBlocks(linear_pool, 4);
    const auto full        = allocateReferencedBlocks(full_pool, 4);
    auto       resource    = makeBatchResource(1, config, CacheKeysType{}, /*reorder_resource=*/true);
    resource->mutableBlockIds(0, "linear").assign(linear);
    resource->mutableBlockIds(0, "full1").assign(full);

    auto       tokens = makeCompleteTokenIds(1, 16, 4);
    MallocInfo info{resource, tokens};
    info.enable_cache_lookup   = false;
    info.preserve_inflight     = true;
    info.incr_seq_len_override = 32;
    // Grow from four to eight slots while the host still reports 16 tokens.
    // Reclaim the first two slots immediately, keeping the committed tail and
    // every intervening destination, even those outside the new table's tail.
    ASSERT_TRUE(allocator->malloc(info).success);
    const auto first = resource->blocks(0, "linear");
    ASSERT_EQ(first.size(), 8u);
    EXPECT_TRUE(isNullBlockIdx(first[0]));
    EXPECT_TRUE(isNullBlockIdx(first[1]));
    for (size_t position = 2; position < linear.size(); ++position) {
        EXPECT_EQ(first[position], linear[position]);
    }
    for (size_t position = linear.size(); position < first.size(); ++position) {
        EXPECT_FALSE(isNullBlockIdx(first[position]));
    }
    const auto first_full = resource->blocks(0, "full1");
    ASSERT_EQ(first_full.size(), 8u);
    EXPECT_EQ(BlockIndicesType(first_full.begin(), first_full.begin() + full.size()), full);

    // Only the next allocation's committed snapshot advances the GC frontier.
    tokens->setSeqLength(32);
    info.incr_seq_len_override = 40;
    ASSERT_TRUE(allocator->malloc(info).success);
    const auto& second = resource->blocks(0, "linear");
    ASSERT_EQ(second.size(), 10u);
    for (size_t position = 0; position < 6; ++position) {
        EXPECT_TRUE(isNullBlockIdx(second[position]));
    }
    EXPECT_EQ(second[6], first[6]);
    EXPECT_EQ(second[7], first[7]);
    EXPECT_FALSE(isNullBlockIdx(second[8]));
    EXPECT_FALSE(isNullBlockIdx(second[9]));
    const auto& second_full = resource->blocks(0, "full1");
    ASSERT_EQ(second_full.size(), 10u);
    EXPECT_EQ(BlockIndicesType(second_full.begin(), second_full.begin() + first_full.size()), first_full);
    EXPECT_EQ(linear_pool->freeBlocksNum(), 8u);
    allocator->free(FreeInfo{resource, nullptr});
    EXPECT_EQ(linear_pool->freeBlocksNum(), 12u);
    EXPECT_EQ(full_pool->freeBlocksNum(), 12u);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, FailedInflightGrowthDoesNotPruneExistingPages) {
    const std::string full_tag = "z_full";
    auto              config   = makeTinyHybridConfig(full_tag);
    ASSERT_LT(config.topology().groupIdForTag("linear"), config.topology().groupIdForTag(full_tag));
    setGroupBlockCounts(config, 12, 6);
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    auto       linear_pool = poolForTag(*allocator, "linear");
    auto       full_pool   = poolForTag(*allocator, full_tag);
    const auto linear      = allocateReferencedBlocks(linear_pool, 4);
    const auto full        = allocateReferencedBlocks(full_pool, 4);
    auto       resource    = makeBatchResource(1, config, {});
    resource->mutableBlockIds(0, "linear").assign(linear);
    resource->mutableBlockIds(0, full_tag).assign(full);
    const auto linear_free = linear_pool->freeBlocksNum();
    const auto full_free   = full_pool->freeBlocksNum();
    auto       tokens      = makeCompleteTokenIds(1, 16, 4);
    MallocInfo info{resource, tokens};
    info.enable_cache_lookup   = false;
    info.preserve_inflight     = true;
    info.incr_seq_len_override = 24;
    // LINEAR grows first; FULL cannot allocate its two new pages. Even pages
    // before the committed tail must retain their original bindings and refs.
    EXPECT_FALSE(allocator->malloc(info).success);
    EXPECT_EQ(resource->blocks(0, "linear"), linear);
    EXPECT_EQ(resource->blocks(0, full_tag), full);
    EXPECT_EQ(linear_pool->freeBlocksNum(), linear_free);
    EXPECT_EQ(full_pool->freeBlocksNum(), full_free);
    allocator->free(FreeInfo{resource, nullptr});
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, InflightReplayGcAdvancesWithoutRefillingRetiredSlots) {
    auto config                    = makeTinyHybridConfig();
    config.linear_replay.group_ids = {static_cast<int>(config.topology().groupIdForTag("linear"))};
    setGroupBlockCounts(config, 24, 24);
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    auto       linear_pool = poolForTag(*allocator, "linear");
    auto       full_pool   = poolForTag(*allocator, "full1");
    const auto linear      = allocateReferencedBlocks(linear_pool, 8);
    auto       resource    = makeBatchResource(1, config, {});
    resource->mutableBlockIds(0, "linear").assign(linear);
    resource->mutableBlockIds(0, "full1").assign(allocateReferencedBlocks(full_pool, 8));
    resource->cacheResource(0).restrictLinearReplayPrefix("linear", 4);
    resource->cacheResource(0).setLinearReplayActiveBegin("linear", 2);
    auto       tokens = makeCompleteTokenIds(1, 16, 4);
    MallocInfo info{resource, tokens};
    info.enable_cache_lookup = false;
    info.preserve_inflight   = true;
    for (const int committed_length : {16, 32, 40}) {
        SCOPED_TRACE(committed_length);
        tokens->setSeqLength(committed_length);
        info.incr_seq_len_override = committed_length + 24;
        ASSERT_TRUE(allocator->malloc(info).success);
        const auto&  blocks       = resource->blocks(0, "linear");
        const size_t active_begin = static_cast<size_t>(committed_length / 4 - 2);
        EXPECT_EQ(resource->cacheResource(0).linearReplayActiveBegin("linear", blocks.size()), active_begin);
        for (size_t position = 0; position < blocks.size(); ++position) {
            EXPECT_EQ(isNullBlockIdx(blocks[position]), position < active_begin);
        }
        EXPECT_EQ(linear_pool->freeBlocksNum(), 23u - (blocks.size() - active_begin));
    }
    allocator->free(FreeInfo{resource, nullptr});
    EXPECT_EQ(linear_pool->freeBlocksNum(), 23u);
    EXPECT_EQ(full_pool->freeBlocksNum(), 23u);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, OrdinaryDecodeGcKeepsCommittedStateWithReservedSuffix) {
    for (const bool replay : {false, true}) {
        for (const int reserve_step : {0, 3}) {
            SCOPED_TRACE(::testing::Message() << "replay=" << replay << " reserve=" << reserve_step);
            auto config = makeTinyHybridConfig();
            if (replay) {
                config.linear_replay.group_ids = {static_cast<int>(config.topology().groupIdForTag("linear"))};
            }
            setGroupBlockCounts(config, 32, 32);
            auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
            ASSERT_TRUE(allocator->init());
            auto                   linear_pool  = poolForTag(*allocator, "linear");
            auto                   full_pool    = poolForTag(*allocator, "full1");
            const int              linear_slots = 4 + (reserve_step > 0 ? reserve_step - 1 : 0);
            const int              full_slots   = (16 + reserve_step + 3) / 4;
            const auto             linear       = allocateReferencedBlocks(linear_pool, linear_slots + 4);
            const auto             full         = allocateReferencedBlocks(full_pool, full_slots + 4);
            auto                   exact        = makeBatchResource(1, config, {});
            auto                   reserved     = makeBatchResource(1, config, {});
            const BlockIndicesType linear_prefix(linear.begin(), linear.begin() + linear_slots);
            const BlockIndicesType full_prefix(full.begin(), full.begin() + full_slots);
            linear_pool->incRef(linear_prefix);
            full_pool->incRef(full_prefix);
            exact->mutableBlockIds(0, "linear").assign(linear_prefix);
            exact->mutableBlockIds(0, "full1").assign(full_prefix);
            reserved->mutableBlockIds(0, "linear").assign(linear);
            reserved->mutableBlockIds(0, "full1").assign(full);
            auto tokens = makeCompleteTokenIds(1, 16, 4);
            tokens->setReserveStep(reserve_step);
            MallocInfo info{exact, tokens};
            info.enable_cache_lookup = false;
            ASSERT_TRUE(allocator->malloc(info).success);
            info.batch_kv_cache_resource = reserved;
            ASSERT_TRUE(allocator->malloc(info).success);
            const auto& actual = reserved->blocks(0, "linear");
            EXPECT_EQ(BlockIndicesType(actual.begin(), actual.begin() + linear_slots), exact->blocks(0, "linear"));
            // An old larger reservation must not move cleanup past the current
            // canonical state or discard proposal destinations on the ordinary path.
            EXPECT_EQ(actual[3], linear[3]);
            for (size_t position = linear_slots; position < actual.size(); ++position) {
                EXPECT_EQ(actual[position], linear[position]);
            }
            EXPECT_EQ(reserved->blocks(0, "full1"), full);
            allocator->free(FreeInfo{exact, nullptr});
            allocator->free(FreeInfo{reserved, nullptr});
            EXPECT_EQ(linear_pool->freeBlocksNum(), 31u);
            EXPECT_EQ(full_pool->freeBlocksNum(), 31u);
        }
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, InflightSwaGcMatchesCommittedFrontierWithFutureReservation) {
    constexpr int completed_length = 32;
    constexpr int upper_bound      = 68;
    constexpr int reserve_step     = 3;
    constexpr int block_tokens     = 4;
    constexpr int completed_slots  = (completed_length + reserve_step + block_tokens - 1) / block_tokens;
    constexpr int reserved_slots   = (upper_bound + reserve_step + block_tokens - 1) / block_tokens;
    for (const bool reuse_cache : {false, true}) {
        SCOPED_TRACE(reuse_cache);
        auto config = makeSingleGroupCacheConfig(
            makeMhaSpec("swa", block_tokens, DataType::TYPE_FP16, 1, 1), CacheGroupType::SWA, 1, 64);
        auto groups                               = config.groups();
        groups.front().policy.sliding_window_size = 8;
        groups.front().policy.active_tail_blocks  = 2;
        groups.front().policy.enable_prefix_reuse = true;
        config.setTopology(std::move(groups), config.topology().layers());
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
        ASSERT_TRUE(allocator->init());
        auto       pool      = poolForTag(*allocator, "swa");
        const auto completed = allocateReferencedBlocks(pool, completed_slots);
        pool->incRef(completed);
        auto baseline = makeBatchResource(1, config, {});
        auto inflight = makeBatchResource(1, config, {});
        baseline->mutableBlockIds(0, "swa").assign(completed);
        inflight->mutableBlockIds(0, "swa").assign(completed);
        auto tokens = makeCompleteTokenIds(1, completed_length, block_tokens);
        tokens->setReserveStep(reserve_step);
        MallocInfo normal{baseline, tokens};
        normal.enable_cache_lookup = false;
        normal.reuse_cache         = reuse_cache;
        ASSERT_TRUE(allocator->malloc(normal).success);
        MallocInfo ahead{inflight, tokens};
        ahead.enable_cache_lookup   = false;
        ahead.reuse_cache           = reuse_cache;
        ahead.incr_seq_len_override = upper_bound;
        ahead.preserve_inflight     = true;
        ASSERT_TRUE(allocator->malloc(ahead).success);
        const auto reserved = inflight->blocks(0, "swa");
        ASSERT_EQ(reserved.size(), reserved_slots);
        EXPECT_EQ(BlockIndicesType(reserved.begin(), reserved.begin() + completed_slots), baseline->blocks(0, "swa"));
        // Actual progress may land anywhere below the bound, not just at its tail.
        for (int position = completed_slots; position < reserved_slots; ++position) {
            EXPECT_FALSE(isNullBlockIdx(reserved[position]));
        }

        // Both the old attention window (tokens 24..31) and every future page survive.
        for (size_t position = 4; position < completed.size(); ++position) {
            EXPECT_EQ(reserved[position], completed[position]);
        }
        for (size_t position = 0; position < 4; ++position) {
            EXPECT_TRUE(isNullBlockIdx(reserved[position]));
        }
        allocator->free(FreeInfo{baseline, nullptr});
        allocator->free(FreeInfo{inflight, nullptr});
        EXPECT_EQ(pool->freeBlocksNum(), 63u);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, EstimatePeakNeedBlocks) {
    // Config: [0,1]=linear group (group_id=0), [2,3]=full group (group_id=1). seq_size_per_block=4.
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    const int blk = config.seq_size_per_block;  // 4

    // New resource (cur_slots=0 for both groups):
    // reuse disabled: full=ceil(108/4)=27, linear tail peak=3 => total=30.
    auto new_res = makeBatchResource(1, config, {});
    EXPECT_EQ(estimateBatchPeakForSingleSequence(*allocator, new_res, 8, 100, 0, /*enable_reuse_cache=*/false), 30);

    // Reuse does not change the retention window.
    EXPECT_EQ(estimateBatchPeakForSingleSequence(*allocator, new_res, 8, 100, 0, /*enable_reuse_cache=*/true), 30);

    // Full peaks at 28. Decode retains two states plus three reserve slots, with one transient allocation.
    EXPECT_EQ(estimateBatchPeakForSingleSequence(*allocator, new_res, 8, 100, 3, /*enable_reuse_cache=*/true), 34);

    // Allocate blocks to simulate running decode (seqLen=8 → 2 resources per group)
    auto       token_ids = makeCompleteTokenIds(1, /*seq_length=*/8, config.seq_size_per_block);
    MallocInfo mi{new_res, token_ids};
    auto       result = allocator->malloc(mi);
    ASSERT_TRUE(result.success);

    const int full_slots   = new_res->blocksNum(0, "full1");   // full-group blocks after malloc
    const int linear_slots = new_res->blocksNum(0, "linear");  // linear-group blocks after malloc

    // remaining=0: no more resources needed for either group
    EXPECT_EQ(estimateBatchPeakForSingleSequence(*allocator, new_res, 8, 0, 0, /*enable_reuse_cache=*/false), 0);

    // remaining=4: ceil((8+4)/4)=3 per group, minus cur_slots
    int expect_per_group = (8 + 4 + blk - 1) / blk;
    EXPECT_EQ(estimateBatchPeakForSingleSequence(*allocator, new_res, 8, 4, 0, /*enable_reuse_cache=*/false),
              std::max(expect_per_group - full_slots, 0) + std::max(expect_per_group - linear_slots, 0));

    // Large remaining from current_slots=2:
    // Linear transiently needs one block beyond its two retained blocks.
    int expect_full_large = (8 + 100 + blk - 1) / blk;  // 27
    EXPECT_EQ(estimateBatchPeakForSingleSequence(*allocator, new_res, 8, 100, 0, /*enable_reuse_cache=*/false),
              std::max(expect_full_large - full_slots, 0) + 1);

    int expect_linear_large = 1;
    EXPECT_EQ(estimateBatchPeakForSingleSequence(*allocator, new_res, 8, 100, 0, /*enable_reuse_cache=*/true),
              std::max(expect_full_large - full_slots, 0) + expect_linear_large);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, EstimatePeakNeedBlocksUsesLinearTailConfiguration) {
    auto config                    = makeTinyHybridConfig();
    config.reuse_cache_tail_blocks = 4;
    EXPECT_EQ(config.group("linear").policy.active_tail_blocks, 1u);

    auto allocator = std::make_shared<CoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto resource = makeBatchResource(/*batch_size=*/1, config, /*keys=*/{});

    // At seq_len=24 the LINEAR group materializes four prefill tails and the FULL group owns six blocks.
    EXPECT_EQ(estimateBatchPeakForSingleSequence(
                  *allocator, resource, /*seq_len=*/24, /*remaining_tokens=*/0, /*reserve_step=*/0, true),
              10);

    // One more block boundary adds a transient LINEAR tail and one permanent FULL block.
    EXPECT_EQ(estimateBatchPeakForSingleSequence(
                  *allocator, resource, /*seq_len=*/24, /*remaining_tokens=*/4, /*reserve_step=*/0, true),
              12);
    EXPECT_EQ(estimateBatchPeakForSingleSequence(*allocator, resource, 24, 0, 0, false), 7);
    EXPECT_EQ(estimateBatchPeakForSingleSequence(*allocator, resource, 24, 4, 0, false), 9);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, EstimateBatchPeakNeedBlocksAccountsForNonEmptyTargetWidth) {
    auto config    = makeTinyHybridConfig();
    auto allocator = std::make_shared<CoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto resource = makeBatchResource(/*batch_size=*/2, config, /*keys=*/{});

    // common_seq_len=8 means the first two resources are shared. The NULL resource in the linear group consumes no
    // block.
    resource->setBatchBlocks(/*batch_id=*/0, "linear", {NULL_BLOCK_IDX, 10, 11});
    resource->setBatchBlocks(/*batch_id=*/1, "linear", {NULL_BLOCK_IDX, 10, 12});
    resource->setBatchBlocks(/*batch_id=*/0, "full1", {20, 21, 22});
    resource->setBatchBlocks(/*batch_id=*/1, "full1", {20, 21, 23});

    // No growth is needed at the current batch width.
    EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(resource,
                                                     /*seq_len=*/12,
                                                     /*common_seq_len=*/8,
                                                     /*remaining_tokens=*/0,
                                                     /*reserve_step=*/0,
                                                     /*enable_reuse_cache=*/false,
                                                     /*target_batch_size=*/2),
              0);

    // No future growth is needed, regardless of the target width.
    EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(resource,
                                                     /*seq_len=*/12,
                                                     /*common_seq_len=*/8,
                                                     /*remaining_tokens=*/0,
                                                     /*reserve_step=*/0,
                                                     /*enable_reuse_cache=*/false,
                                                     /*target_batch_size=*/3),
              0);

    // Four more tokens add one block in each group for each current batch.
    EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(resource,
                                                     /*seq_len=*/12,
                                                     /*common_seq_len=*/8,
                                                     /*remaining_tokens=*/4,
                                                     /*reserve_step=*/0,
                                                     /*enable_reuse_cache=*/false,
                                                     /*target_batch_size=*/2),
              4);

    // One future block in each group is charged at the requested target width.
    EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(resource,
                                                     /*seq_len=*/12,
                                                     /*common_seq_len=*/8,
                                                     /*remaining_tokens=*/4,
                                                     /*reserve_step=*/0,
                                                     /*enable_reuse_cache=*/false,
                                                     /*target_batch_size=*/3),
              6);

    resource->setBatchBlocks(/*batch_id=*/0, "linear", {NULL_BLOCK_IDX, 10, 11, NULL_BLOCK_IDX});
    resource->setBatchBlocks(/*batch_id=*/1, "linear", {NULL_BLOCK_IDX, 10, 12, NULL_BLOCK_IDX});
    resource->setBatchBlocks(/*batch_id=*/0, "full1", {20, 21, 22, 24});
    resource->setBatchBlocks(/*batch_id=*/1, "full1", {20, 21, 23, 25});

    // Existing blocks already cover this unaligned sequence length.
    EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(resource,
                                                     /*seq_len=*/13,
                                                     /*common_seq_len=*/8,
                                                     /*remaining_tokens=*/0,
                                                     /*reserve_step=*/0,
                                                     /*enable_reuse_cache=*/false,
                                                     /*target_batch_size=*/2),
              0);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, FreshUnalignedMultiSequencePeakMatchesExactCapacity) {
    for (const bool reuse_cache : {false, true}) {
        SCOPED_TRACE(reuse_cache ? "reuse enabled" : "reuse disabled");

        auto config = makeTinyHybridConfig();
        setGroupBlockCounts(config, 4, 4);  // Three usable blocks each: six total, the exact initialization peak.
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
        ASSERT_TRUE(allocator->init());

        auto resource = makeBatchResource(/*batch_size=*/2, config, /*keys=*/{});

        // block_size=4, seq_len=5: initMallocForCommonLen shares one Linear and one Full block for the first four
        // tokens. incrMalloc then allocates one private tail in each group for each sequence: 2 + 2 * 2 = 6.
        EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(resource,
                                                         /*seq_len=*/5,
                                                         /*common_seq_len=*/4,
                                                         /*remaining_tokens=*/0,
                                                         /*reserve_step=*/0,
                                                         reuse_cache,
                                                         /*target_batch_size=*/2),
                  6);
        EXPECT_EQ(allocator->freeBlocksNum(), 6);

        // At the next block boundary both groups allocate one more private block per sequence. Linear cleanup only
        // happens after that allocation, so the lifecycle peak is ten blocks.
        EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(resource,
                                                         /*seq_len=*/5,
                                                         /*common_seq_len=*/4,
                                                         /*remaining_tokens=*/4,
                                                         /*reserve_step=*/0,
                                                         reuse_cache,
                                                         /*target_batch_size=*/2),
                  10);

        auto token_ids = makeCompleteTokenIds(
            /*batch_size=*/2, /*seq_length=*/5, /*seq_size_per_block=*/config.seq_size_per_block);
        MallocInfo info{resource, token_ids};
        info.enable_cache_lookup          = false;
        info.reuse_cache                  = reuse_cache;
        info.enable_remove_skipped_blocks = false;
        ASSERT_TRUE(allocator->malloc(info).success);
        EXPECT_EQ(allocator->freeBlocksNum(), 0);

        allocator->free(FreeInfo{resource, token_ids});
        EXPECT_EQ(allocator->freeBlocksNum(), 6);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, EstimatedPeakCoversDecodeMallocAndSparseCleanup) {
    auto config = makeTinyHybridConfig();
    setGroupBlockCounts(config, 4, 18);  // LINEAR peak 3 + FULL peak 17 = 20 usable blocks.
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{});
    auto token_ids = makeCompleteTokenIds(/*batch_size=*/1,
                                          /*seq_length=*/8,
                                          /*seq_size_per_block=*/config.seq_size_per_block);

    MallocInfo info{batch_res, token_ids};
    info.enable_cache_lookup          = false;
    info.reuse_cache                  = true;
    info.enable_remove_skipped_blocks = false;
    ASSERT_TRUE(allocator->malloc(info).success);
    ASSERT_EQ(allocator->freeBlocksNum(), 16);

    // From seq_len=8 to 68: full needs 15 more blocks; Linear needs one temporary block beyond its two-block tail.
    ASSERT_EQ(estimateBatchPeakForSingleSequence(*allocator,
                                                 batch_res,
                                                 /*seq_len=*/8,
                                                 /*remaining_tokens=*/60,
                                                 /*reserve_step=*/0,
                                                 /*reuse_cache=*/true),
              16);

    info.enable_remove_skipped_blocks = true;
    size_t min_free_blocks            = allocator->freeBlocksNum();
    for (int seq_len = 9; seq_len <= 68; ++seq_len) {
        token_ids->setSeqLength(seq_len);
        ASSERT_TRUE(allocator->malloc(info).success) << "seq_len=" << seq_len;
        min_free_blocks = std::min(min_free_blocks, allocator->freeBlocksNum());
    }

    EXPECT_EQ(countValidBlocks(batch_res->blocks(0, "linear")), 2);
    EXPECT_EQ(countValidBlocks(batch_res->blocks(0, "full1")), 17);
    EXPECT_EQ(min_free_blocks, 1);
    EXPECT_EQ(allocator->freeBlocksNum(), 1);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, FreshReusePeakCoversThreeBoundaryDecodeAtExactCapacity) {
    auto config = makeTinyHybridConfig();
    setGroupBlockCounts(config, 4, 6);  // LINEAR peak 3 + FULL peak 5 = 8 usable blocks.
    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchResource(/*batch_size=*/1, config, CacheKeysType{});
    auto token_ids = makeCompleteTokenIds(/*batch_size=*/1,
                                          /*seq_length=*/8,
                                          /*seq_size_per_block=*/config.seq_size_per_block);

    // seq_len 8 -> 17 crosses the resource boundaries at 9, 13 and 17. Full peaks at 5 blocks and linear peaks at 3.
    ASSERT_EQ(allocator->freeBlocksNum(), 8);
    ASSERT_EQ(estimateBatchPeakForSingleSequence(*allocator,
                                                 batch_res,
                                                 /*seq_len=*/8,
                                                 /*remaining_tokens=*/9,
                                                 /*reserve_step=*/0,
                                                 /*reuse_cache=*/true),
              8);

    MallocInfo info{batch_res, token_ids};
    info.enable_cache_lookup          = false;
    info.reuse_cache                  = true;
    info.enable_remove_skipped_blocks = false;
    ASSERT_TRUE(allocator->malloc(info).success);

    info.enable_remove_skipped_blocks = true;
    for (int seq_len = 9; seq_len <= 17; ++seq_len) {
        token_ids->setSeqLength(seq_len);
        ASSERT_TRUE(allocator->malloc(info).success) << "seq_len=" << seq_len;
    }

    EXPECT_EQ(countValidBlocks(batch_res->blocks(0, "linear")), 2);
    EXPECT_EQ(countValidBlocks(batch_res->blocks(0, "full1")), 5);
    EXPECT_EQ(allocator->freeBlocksNum(), 1);
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, CheckpointStridePrefixRoundingAndMultiTrajectoryCapacity) {
    auto config                           = makeTinyHybridConfig();
    config.reuse_cache_tail_blocks        = 128;
    config.linear_cache_checkpoint_stride = 4;
    // 7 usable linear blocks (total=8 includes sentinel block 0), 31 usable full blocks.
    setGroupBlockCounts(config, 8, 32);
    auto          allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    KVCacheConfig tree_config;
    tree_config.block_tree_device_evict_low_watermark_ratio  = 0.99;
    tree_config.block_tree_device_evict_high_watermark_ratio = 1.0;
    allocator->setBlockTreeCacheConfigForTest(tree_config);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(0);

    auto   linear_pool         = poolForTag(*allocator, "linear");
    size_t linear_group_set_id = 0;
    const auto& group_sets     = allocator->blockTreeCacheOwner()->groupSets();
    for (size_t i = 0; i < group_sets.size(); ++i) {
        if (group_sets[i]->groupType() == CacheGroupType::LINEAR) {
            linear_group_set_id = i;
            break;
        }
    }
    ASSERT_EQ(linear_pool->freeBlocksNum(), 7u);

    // Trajectory A: 8 blocks (32 tokens) uses only 2 linear checkpoints (pos 3, 7) instead of 8.
    CacheKeysType keys_a{100, 101, 102, 103, 104, 105, 106, 107};
    auto          res_a    = makeBatchResource(1, config, keys_a);
    auto          tokens_a = makeCompleteTokenIds(1, 32, 4);
    {
        MallocInfo info{res_a, tokens_a};
        info.reuse_cache = true;
        ASSERT_TRUE(allocator->malloc(info).success);
        const auto& lin = res_a->blocks(0, "linear");
        ASSERT_EQ(lin.size(), 8u);
        for (int pos = 0; pos < 8; ++pos) {
            EXPECT_EQ(!isNullBlockIdx(lin[pos]), pos == 3 || pos == 7) << "pos=" << pos;
        }
        EXPECT_EQ(linear_pool->freeBlocksNum(), 5u);

        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{res_a, nullptr, /*is_resident=*/false}, resident_prefix_length);
        allocator->free(FreeInfo{res_a, tokens_a});
        EXPECT_EQ(linear_pool->freeBlocksNum(), 5u);
    }

    // Trajectory B: another distinct 8-block trajectory fits concurrently in the remaining linear pool.
    CacheKeysType keys_b{200, 201, 202, 203, 204, 205, 206, 207};
    auto          res_b    = makeBatchResource(1, config, keys_b);
    auto          tokens_b = makeCompleteTokenIds(1, 32, 4);
    {
        MallocInfo info{res_b, tokens_b};
        info.reuse_cache = true;
        ASSERT_TRUE(allocator->malloc(info).success);
        EXPECT_EQ(countValidBlocks(res_b->blocks(0, "linear")), 2);
        EXPECT_EQ(linear_pool->freeBlocksNum(), 3u);

        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{res_b, nullptr, /*is_resident=*/false}, resident_prefix_length);
        allocator->free(FreeInfo{res_b, tokens_b});
        EXPECT_EQ(linear_pool->freeBlocksNum(), 3u);
    }

    // Trajectory A2: shares 6 blocks with A (divides between checkpoints 3 and 7). Prefix hit
    // must round down from 6 full blocks to 4 blocks (checkpoint at pos=3, reuse_len=16), and
    // remainder prefill materializes pos=7 (checkpoint) + pos=8 (active_tail).
    CacheKeysType keys_a2{100, 101, 102, 103, 104, 105, 900, 901, 902};
    auto          res_a2    = makeBatchResource(1, config, keys_a2);
    auto          tokens_a2 = makeCompleteTokenIds(1, 36, 4);
    {
        MallocInfo info{res_a2, tokens_a2};
        info.reuse_cache = true;
        const auto res   = allocator->malloc(info);
        ASSERT_TRUE(res.success);
        EXPECT_EQ(res.reuse_len, 16);

        const auto& lin = res_a2->blocks(0, "linear");
        ASSERT_EQ(lin.size(), 9u);
        for (int pos = 0; pos < 9; ++pos) {
            EXPECT_EQ(!isNullBlockIdx(lin[pos]), pos == 3 || pos == 7 || pos == 8) << "pos=" << pos;
        }

        // insertIntoCache must keep pos=7 checkpoint in BlockTreeCache while skipping non-checkpoint
        // active_tail pos=8 so freeing res_a2 returns pos=8 immediately to the linear pool.
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{res_a2, nullptr, /*is_resident=*/false}, resident_prefix_length);
        const auto path = allocator->blockTreeCacheOwner()->tree()->findNode(keys_a2);
        ASSERT_EQ(path.size(), 9u);
        EXPECT_FALSE(path[3]->group_set_resources[linear_group_set_id].is_empty());
        EXPECT_FALSE(path[7]->group_set_resources[linear_group_set_id].is_empty());
        EXPECT_TRUE(path[8]->group_set_resources[linear_group_set_id].is_empty());

        allocator->free(FreeInfo{res_a2, tokens_a2});
        // Retained checkpoints in tree: A{3,7}, B{3,7}, A2{7} => 5 blocks pinned, 2 free.
        EXPECT_EQ(linear_pool->freeBlocksNum(), 2u);
    }

    // Trajectory A3 sharing all 8 blocks of A hits both checkpoints (reuse_len=32) and frees cleanly.
    CacheKeysType keys_a3{100, 101, 102, 103, 104, 105, 106, 107, 999};
    auto          res_a3    = makeBatchResource(1, config, keys_a3);
    auto          tokens_a3 = makeCompleteTokenIds(1, 36, 4);
    {
        MallocInfo info{res_a3, tokens_a3};
        info.reuse_cache = true;
        const auto res   = allocator->malloc(info);
        ASSERT_TRUE(res.success);
        EXPECT_EQ(res.reuse_len, 32);
        allocator->free(FreeInfo{res_a3, tokens_a3});
        EXPECT_EQ(linear_pool->freeBlocksNum(), 2u);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, CheckpointStrideChunkBridgeReleaseAndEviction) {
    auto config                           = makeTinyHybridConfig();
    config.reuse_cache_tail_blocks        = 128;
    config.linear_cache_checkpoint_stride = 4;
    // Only 3 usable linear blocks (total=4 includes sentinel block 0).
    setGroupBlockCounts(config, 4, 24);
    auto          allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    KVCacheConfig tree_config;
    tree_config.block_tree_device_evict_low_watermark_ratio  = 0.99;
    tree_config.block_tree_device_evict_high_watermark_ratio = 1.0;
    allocator->setBlockTreeCacheConfigForTest(tree_config);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(0);

    auto linear_pool = poolForTag(*allocator, "linear");
    ASSERT_EQ(linear_pool->freeBlocksNum(), 3u);

    // Chunked prefill over 6 blocks (24 tokens) ending chunk 1 at unaligned pos=1, chunk 2 at pos=3,
    // and chunk 3 at active_tail pos=5. Transient pos=1 & pos=5 must not pin in BlockTreeCache.
    CacheKeysType keys_t1{10, 11, 12, 13, 14, 15};
    auto          res_t1    = makeBatchResource(1, config, keys_t1);
    auto          tokens_t1 = makeCompleteTokenIds(1, 8, 4);
    {
        MallocInfo chunk1{res_t1, tokens_t1};
        chunk1.reuse_cache         = true;
        chunk1.enable_cache_lookup = false;
        ASSERT_TRUE(allocator->malloc(chunk1).success);
        EXPECT_FALSE(isNullBlockIdx(res_t1->blocks(0, "linear")[1]));
        EXPECT_EQ(linear_pool->freeBlocksNum(), 2u);

        tokens_t1->setSeqLength(16);
        MallocInfo chunk2{res_t1, tokens_t1};
        chunk2.reuse_cache                  = true;
        chunk2.enable_cache_lookup          = false;
        chunk2.enable_remove_skipped_blocks = false;
        ASSERT_TRUE(allocator->malloc(chunk2).success);
        EXPECT_FALSE(isNullBlockIdx(res_t1->blocks(0, "linear")[3]));
        EXPECT_EQ(linear_pool->freeBlocksNum(), 1u);

        tokens_t1->setSeqLength(24);
        MallocInfo chunk3{res_t1, tokens_t1};
        chunk3.reuse_cache                  = true;
        chunk3.enable_cache_lookup          = false;
        chunk3.enable_remove_skipped_blocks = false;
        ASSERT_TRUE(allocator->malloc(chunk3).success);
        EXPECT_FALSE(isNullBlockIdx(res_t1->blocks(0, "linear")[5]));
        EXPECT_EQ(linear_pool->freeBlocksNum(), 0u);

        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{res_t1, nullptr, /*is_resident=*/false}, resident_prefix_length);
        allocator->free(FreeInfo{res_t1, tokens_t1});
        // Only checkpoint pos=3 stays cached; chunk bridge pos=1 and tail pos=5 return immediately.
        EXPECT_EQ(linear_pool->freeBlocksNum(), 2u);
    }

    // Fill cache with two new 8-block trajectories (4 checkpoints total across pool of 3 -> forces eviction of T1).
    for (int base : {20, 30}) {
        CacheKeysType keys;
        for (int i = 0; i < 8; ++i) {
            keys.push_back(base + i);
        }
        auto res    = makeBatchResource(1, config, keys);
        auto tokens = makeCompleteTokenIds(1, 32, 4);
        MallocInfo info{res, tokens};
        info.reuse_cache = true;
        ASSERT_TRUE(allocator->malloc(info).success) << "base=" << base;
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{res, nullptr, /*is_resident=*/false}, resident_prefix_length);
        allocator->free(FreeInfo{res, tokens});
    }

    // Lookup for evicted T1 drops cleanly to 0 without errors or block leaks.
    auto res_lookup = makeBatchResource(1, config, CacheKeysType{10, 11, 12, 13, 14, 15, 16});
    auto tok_lookup = makeCompleteTokenIds(1, 28, 4);
    MallocInfo info_lookup{res_lookup, tok_lookup};
    info_lookup.reuse_cache = true;
    const auto match_after_evict = allocator->malloc(info_lookup);
    ASSERT_TRUE(match_after_evict.success);
    EXPECT_EQ(match_after_evict.reuse_len, 0);
    allocator->free(FreeInfo{res_lookup, tok_lookup});
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, LongDecodeRetainsPromptCheckpointAndReusesAfterThinkStripping) {
    for (const int stride : {1, 4}) {
        SCOPED_TRACE(stride);
        auto config                           = makeTinyHybridConfig();
        config.reuse_cache_tail_blocks        = 128;
        config.linear_cache_checkpoint_stride = stride;
        setGroupBlockCounts(config, 16, 64);

        auto allocator =
            std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
        KVCacheConfig tree_config;
        tree_config.block_tree_device_evict_low_watermark_ratio  = 0.99;
        tree_config.block_tree_device_evict_high_watermark_ratio = 1.0;
        allocator->setBlockTreeCacheConfigForTest(tree_config);
        ASSERT_TRUE(allocator->init());
        allocator->setReserveBlocksNum(0);

        auto   linear_pool         = poolForTag(*allocator, "linear");
        size_t linear_group_set_id = 0;
        const auto& group_sets     = allocator->blockTreeCacheOwner()->groupSets();
        for (size_t i = 0; i < group_sets.size(); ++i) {
            if (group_sets[i]->groupType() == CacheGroupType::LINEAR) {
                linear_group_set_id = i;
                break;
            }
        }

        // Turn 1: prompt_len=21 (5 complete blocks [0..4] + 1 partial token in slot 5).
        // With stride=4, pos=4 is non-strided and would be missed without prompt-boundary retention.
        constexpr int kPromptLen = 21;
        CacheKeysType keys_t1{100, 101, 102, 103, 104, 105};
        auto          res_t1    = makeBatchResource(1, config, keys_t1);
        auto          tokens_t1 = makeCompleteTokenIds(1, kPromptLen, config.seq_size_per_block);

        MallocInfo prefill_info{res_t1, tokens_t1};
        prefill_info.reuse_cache                  = true;
        prefill_info.enable_cache_lookup          = true;
        prefill_info.enable_remove_skipped_blocks = false;
        prefill_info.prompt_len                   = kPromptLen;
        ASSERT_TRUE(allocator->malloc(prefill_info).success);
        ASSERT_FALSE(isNullBlockIdx(res_t1->blocks(0, "linear")[4]));
        ASSERT_FALSE(isNullBlockIdx(res_t1->blocks(0, "linear")[5]));

        // Simulate long decode (seq_len 22 -> 52, adding 7 decode blocks beyond retainedDecodeBlocks=2).
        keys_t1.pop_back();  // Drop partial block 5 key as updateCacheKeys does once block 5 fills.
        MallocInfo decode_info{res_t1, tokens_t1};
        decode_info.reuse_cache                  = true;
        decode_info.enable_cache_lookup          = false;
        decode_info.enable_remove_skipped_blocks = true;
        decode_info.prompt_len                   = kPromptLen;
        for (int seq_len = kPromptLen + 1; seq_len <= 52; ++seq_len) {
            if (seq_len % config.seq_size_per_block == 0) {
                keys_t1.push_back(200 + static_cast<CacheKeyType>(seq_len / config.seq_size_per_block));
                res_t1->setBatchCacheKeys(0, keys_t1);
            }
            tokens_t1->setSeqLength(seq_len);
            ASSERT_TRUE(allocator->malloc(decode_info).success) << "seq_len=" << seq_len;
        }

        const auto& lin_after_decode = res_t1->blocks(0, "linear");
        ASSERT_EQ(lin_after_decode.size(), 13u);
        EXPECT_FALSE(isNullBlockIdx(lin_after_decode[4]));
        for (int pos : {0, 1, 2, 3, 5, 6, 7, 8, 9, 10}) {
            EXPECT_TRUE(isNullBlockIdx(lin_after_decode[pos])) << "pos=" << pos;
        }
        EXPECT_FALSE(isNullBlockIdx(lin_after_decode[11]));
        EXPECT_FALSE(isNullBlockIdx(lin_after_decode[12]));
        EXPECT_EQ(countValidBlocks(lin_after_decode), 3u);

        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(
            InsertInfo{
                res_t1, tokens_t1, /*is_resident=*/false, Tier::DEVICE, /*request_id=*/std::nullopt, kPromptLen},
            resident_prefix_length);
        allocator->free(FreeInfo{res_t1, tokens_t1});

        const auto path = allocator->blockTreeCacheOwner()->tree()->findNode({100, 101, 102, 103, 104});
        ASSERT_EQ(path.size(), 5u);
        EXPECT_FALSE(path[4]->group_set_resources[linear_group_set_id].is_empty());

        // Turn 2: diverges right after prompt boundary (block 5 differs due to <think> stripping).
        CacheKeysType keys_t2{100, 101, 102, 103, 104, 905, 906};
        auto          res_t2    = makeBatchResource(1, config, keys_t2);
        auto          tokens_t2 = makeCompleteTokenIds(1, 28, config.seq_size_per_block);
        MallocInfo    turn2_info{res_t2, tokens_t2};
        turn2_info.reuse_cache = true;
        turn2_info.prompt_len  = 28;
        const auto res         = allocator->malloc(turn2_info);
        ASSERT_TRUE(res.success);
        EXPECT_EQ(res.reuse_len, 20);  // 5 complete prompt blocks * 4 tokens = 100% prompt-block reuse.

        allocator->free(FreeInfo{res_t2, tokens_t2});
        EXPECT_LE(linear_pool->referencedBlocksNum(), 15u);
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, LongDecodeWithReuseDisabledFreesPromptCheckpoint) {
    auto config                           = makeTinyHybridConfig();
    config.reuse_cache_tail_blocks        = 128;
    config.linear_cache_checkpoint_stride = 4;
    setGroupBlockCounts(config, 16, 64);

    auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(0);

    constexpr int kPromptLen = 21;
    CacheKeysType keys{100, 101, 102, 103, 104, 105};
    auto          res    = makeBatchResource(1, config, keys);
    auto          tokens = makeCompleteTokenIds(1, kPromptLen, config.seq_size_per_block);

    MallocInfo prefill_info{res, tokens};
    prefill_info.reuse_cache                  = false;
    prefill_info.enable_cache_lookup          = false;
    prefill_info.enable_remove_skipped_blocks = false;
    prefill_info.prompt_len                   = kPromptLen;
    ASSERT_TRUE(allocator->malloc(prefill_info).success);

    MallocInfo decode_info{res, tokens};
    decode_info.reuse_cache                  = false;
    decode_info.enable_cache_lookup          = false;
    decode_info.enable_remove_skipped_blocks = true;
    decode_info.prompt_len                   = kPromptLen;
    for (int seq_len = kPromptLen + 1; seq_len <= 52; ++seq_len) {
        tokens->setSeqLength(seq_len);
        ASSERT_TRUE(allocator->malloc(decode_info).success) << "seq_len=" << seq_len;
    }

    const auto& lin = res->blocks(0, "linear");
    ASSERT_EQ(lin.size(), 13u);
    EXPECT_TRUE(isNullBlockIdx(lin[4]));
    EXPECT_EQ(countValidBlocks(lin), 2u);  // Only active decode tail retained; zero extra memory.

    allocator->free(FreeInfo{res, tokens});
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, DecodeEndCheckpointPreservedAndReusedAcrossNonStrideBoundary) {
    auto config                           = makeTinyHybridConfig();
    config.reuse_cache_tail_blocks        = 128;
    config.linear_cache_checkpoint_stride = 4;
    setGroupBlockCounts(config, 16, 80);

    auto          allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    KVCacheConfig tree_config;
    tree_config.block_tree_device_evict_low_watermark_ratio  = 0.99;
    tree_config.block_tree_device_evict_high_watermark_ratio = 1.0;
    allocator->setBlockTreeCacheConfigForTest(tree_config);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(0);

    auto   linear_pool         = poolForTag(*allocator, "linear");
    size_t linear_group_set_id = 0;
    const auto& group_sets     = allocator->blockTreeCacheOwner()->groupSets();
    for (size_t i = 0; i < group_sets.size(); ++i) {
        if (group_sets[i]->groupType() == CacheGroupType::LINEAR) {
            linear_group_set_id = i;
            break;
        }
    }

    // Subcase 1: Chunked prefill + short decode that leaves a transient chunk bridge (pos=0)
    // alongside prompt_checkpoint_pos (pos=1) and decode_end_checkpoint_pos (pos=2).
    // Note: reserve_step=4 keeps pos=0 in the decode tail window, verifying insertIntoCache
    // preserves pos=1 and pos=2 while continuing to skip the transient mid-prefill bridge pos=0.
    {
        constexpr int kPromptLen = 9;  // prompt_checkpoint_pos = (9 / 4) - 1 = 1
        CacheKeysType keys_t1{1000, 1001, 1002};
        auto          res_t1    = makeBatchResource(1, config, keys_t1);
        auto          tokens_t1 = makeCompleteTokenIds(1, 4, config.seq_size_per_block);
        tokens_t1->setReserveStep(4);

        MallocInfo chunk1{res_t1, tokens_t1};
        chunk1.reuse_cache                  = true;
        chunk1.enable_cache_lookup          = false;
        chunk1.enable_remove_skipped_blocks = false;
        chunk1.prompt_len                   = kPromptLen;
        ASSERT_TRUE(allocator->malloc(chunk1).success);
        ASSERT_FALSE(isNullBlockIdx(res_t1->blocks(0, "linear")[0]));

        tokens_t1->setSeqLength(kPromptLen);
        MallocInfo chunk2{res_t1, tokens_t1};
        chunk2.reuse_cache                  = true;
        chunk2.enable_cache_lookup          = false;
        chunk2.enable_remove_skipped_blocks = false;
        chunk2.prompt_len                   = kPromptLen;
        ASSERT_TRUE(allocator->malloc(chunk2).success);

        tokens_t1->setSeqLength(12);  // Decode crosses full block boundary pos=2 (non-stride).
        MallocInfo decode_info{res_t1, tokens_t1};
        decode_info.reuse_cache                  = true;
        decode_info.enable_cache_lookup          = false;
        decode_info.enable_remove_skipped_blocks = true;
        decode_info.prompt_len                   = kPromptLen;
        ASSERT_TRUE(allocator->malloc(decode_info).success);

        const auto& lin = res_t1->blocks(0, "linear");
        ASSERT_GE(lin.size(), 3u);
        EXPECT_FALSE(isNullBlockIdx(lin[0]));
        EXPECT_FALSE(isNullBlockIdx(lin[1]));
        EXPECT_FALSE(isNullBlockIdx(lin[2]));

        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(
            InsertInfo{
                res_t1, tokens_t1, /*is_resident=*/false, Tier::DEVICE, /*request_id=*/std::nullopt, kPromptLen},
            resident_prefix_length);
        allocator->free(FreeInfo{res_t1, tokens_t1});

        const auto path = allocator->blockTreeCacheOwner()->tree()->findNode(keys_t1);
        ASSERT_EQ(path.size(), 3u);
        EXPECT_TRUE(path[0]->group_set_resources[linear_group_set_id].is_empty());
        EXPECT_FALSE(path[1]->group_set_resources[linear_group_set_id].is_empty());
        EXPECT_FALSE(path[2]->group_set_resources[linear_group_set_id].is_empty());

        // Turn 2 matching through decode_end_checkpoint_pos (pos=2) reuses all 12 tokens.
        auto res_full    = makeBatchResource(1, config, CacheKeysType{1000, 1001, 1002, 1003});
        auto tokens_full = makeCompleteTokenIds(1, 16, config.seq_size_per_block);
        MallocInfo lookup_full{res_full, tokens_full};
        lookup_full.reuse_cache = true;
        const auto match_full   = allocator->malloc(lookup_full);
        ASSERT_TRUE(match_full.success);
        EXPECT_EQ(match_full.reuse_len, 12);
        allocator->free(FreeInfo{res_full, tokens_full});

        // Turn 3 diverging after prompt_checkpoint_pos (pos=1) still reuses 8 tokens.
        auto res_prompt    = makeBatchResource(1, config, CacheKeysType{1000, 1001, 1999});
        auto tokens_prompt = makeCompleteTokenIds(1, 12, config.seq_size_per_block);
        MallocInfo lookup_prompt{res_prompt, tokens_prompt};
        lookup_prompt.reuse_cache = true;
        const auto match_prompt   = allocator->malloc(lookup_prompt);
        ASSERT_TRUE(match_prompt.success);
        EXPECT_EQ(match_prompt.reuse_len, 8);
        allocator->free(FreeInfo{res_prompt, tokens_prompt});

        // Turn 4 diverging at block 1 gets 0 reuse because chunk bridge pos=0 was skipped.
        auto res_bridge    = makeBatchResource(1, config, CacheKeysType{1000, 1998});
        auto tokens_bridge = makeCompleteTokenIds(1, 8, config.seq_size_per_block);
        MallocInfo lookup_bridge{res_bridge, tokens_bridge};
        lookup_bridge.reuse_cache = true;
        const auto match_bridge   = allocator->malloc(lookup_bridge);
        ASSERT_TRUE(match_bridge.success);
        EXPECT_EQ(match_bridge.reuse_len, 0);
        allocator->free(FreeInfo{res_bridge, tokens_bridge});
    }

    // Subcase 2: Long decode (>8 blocks beyond prompt) ending at non-stride full block pos=13
    // with reserve_step=4 (retaining intermediate decode blocks in trailing window).
    // Preserves BOTH prompt_checkpoint_pos=4 and decode_end_checkpoint_pos=13, while skipping
    // intermediate non-stride block pos=12 and partial tail pos=14.
    {
        const size_t initial_free_linear = linear_pool->freeBlocksNum();
        constexpr int kPromptLen         = 21;  // prompt_checkpoint_pos = (21 / 4) - 1 = 4
        CacheKeysType keys_long{2100, 2101, 2102, 2103, 2104, 2105};
        auto          res_long    = makeBatchResource(1, config, keys_long);
        auto          tokens_long = makeCompleteTokenIds(1, kPromptLen, config.seq_size_per_block);
        tokens_long->setReserveStep(4);

        MallocInfo prefill_info{res_long, tokens_long};
        prefill_info.reuse_cache                  = true;
        prefill_info.enable_cache_lookup          = false;
        prefill_info.enable_remove_skipped_blocks = false;
        prefill_info.prompt_len                   = kPromptLen;
        ASSERT_TRUE(allocator->malloc(prefill_info).success);

        keys_long.pop_back();  // Drop partial block 5 key once block 5 fills.
        MallocInfo decode_info{res_long, tokens_long};
        decode_info.reuse_cache                  = true;
        decode_info.enable_cache_lookup          = false;
        decode_info.enable_remove_skipped_blocks = true;
        decode_info.prompt_len                   = kPromptLen;
        for (int seq_len = kPromptLen + 1; seq_len <= 58; ++seq_len) {
            if (seq_len % config.seq_size_per_block == 0) {
                keys_long.push_back(2100 + static_cast<CacheKeyType>(seq_len / config.seq_size_per_block) - 1);
                res_long->setBatchCacheKeys(0, keys_long);
            }
            tokens_long->setSeqLength(seq_len);
            ASSERT_TRUE(allocator->malloc(decode_info).success) << "seq_len=" << seq_len;
        }
        // At seq_len=58, full blocks are [0..13] (14 keys) and block 14 is partial.
        ASSERT_EQ(keys_long.size(), 14u);
        const auto& lin = res_long->blocks(0, "linear");
        EXPECT_FALSE(isNullBlockIdx(lin[4]));
        EXPECT_FALSE(isNullBlockIdx(lin[12]));
        EXPECT_FALSE(isNullBlockIdx(lin[13]));
        EXPECT_FALSE(isNullBlockIdx(lin[14]));

        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(
            InsertInfo{
                res_long, tokens_long, /*is_resident=*/false, Tier::DEVICE, /*request_id=*/std::nullopt, kPromptLen},
            resident_prefix_length);
        allocator->free(FreeInfo{res_long, tokens_long});

        // Only pos=4 and pos=13 are retained in the linear pool (2 blocks pinned).
        EXPECT_EQ(linear_pool->freeBlocksNum(), initial_free_linear - 2u);

        const auto path = allocator->blockTreeCacheOwner()->tree()->findNode(keys_long);
        ASSERT_EQ(path.size(), 14u);
        EXPECT_FALSE(path[4]->group_set_resources[linear_group_set_id].is_empty());
        EXPECT_TRUE(path[12]->group_set_resources[linear_group_set_id].is_empty());
        EXPECT_FALSE(path[13]->group_set_resources[linear_group_set_id].is_empty());

        // Subsequent turn matching through pos=13 reuses all 56 tokens (not 48 at stride or 20 at prompt).
        CacheKeysType keys_next = keys_long;
        keys_next.push_back(2999);
        auto res_next    = makeBatchResource(1, config, keys_next);
        auto tokens_next = makeCompleteTokenIds(1, 60, config.seq_size_per_block);
        MallocInfo next_info{res_next, tokens_next};
        next_info.reuse_cache = true;
        const auto match_next = allocator->malloc(next_info);
        ASSERT_TRUE(match_next.success);
        EXPECT_EQ(match_next.reuse_len, 56);
        allocator->free(FreeInfo{res_next, tokens_next});
    }

    // Subcase 3: Decode ends in partial block within the same block as prompt_checkpoint_pos (no extra block kept).
    {
        const size_t initial_free_linear = linear_pool->freeBlocksNum();
        constexpr int kPromptLen         = 21;  // prompt_checkpoint_pos = 4
        CacheKeysType keys_partial{3100, 3101, 3102, 3103, 3104, 3105};
        auto          res_partial    = makeBatchResource(1, config, keys_partial);
        auto          tokens_partial = makeCompleteTokenIds(1, kPromptLen, config.seq_size_per_block);

        MallocInfo prefill_info{res_partial, tokens_partial};
        prefill_info.reuse_cache                  = true;
        prefill_info.enable_cache_lookup          = false;
        prefill_info.enable_remove_skipped_blocks = false;
        prefill_info.prompt_len                   = kPromptLen;
        ASSERT_TRUE(allocator->malloc(prefill_info).success);

        tokens_partial->setSeqLength(23);  // Still inside partial block 5.
        MallocInfo decode_info{res_partial, tokens_partial};
        decode_info.reuse_cache                  = true;
        decode_info.enable_cache_lookup          = false;
        decode_info.enable_remove_skipped_blocks = true;
        decode_info.prompt_len                   = kPromptLen;
        ASSERT_TRUE(allocator->malloc(decode_info).success);

        // Trim partial block 5 key just as KVCacheManager::insertIntoCache does via dropLastPartialBlock.
        keys_partial.pop_back();
        res_partial->setBatchCacheKeys(0, keys_partial);
        res_partial->setLastBlockAligned(true);

        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(
            InsertInfo{res_partial,
                       tokens_partial,
                       /*is_resident=*/false,
                       Tier::DEVICE,
                       /*request_id=*/std::nullopt,
                       kPromptLen},
            resident_prefix_length);
        allocator->free(FreeInfo{res_partial, tokens_partial});

        // Only prompt_checkpoint_pos=4 is pinned (pos=3 was freed by removeSkippedBlocks; pos=5 was partial).
        EXPECT_EQ(linear_pool->freeBlocksNum(), initial_free_linear - 1u);
        const auto path = allocator->blockTreeCacheOwner()->tree()->findNode(keys_partial);
        ASSERT_EQ(path.size(), 5u);
        EXPECT_FALSE(path[4]->group_set_resources[linear_group_set_id].is_empty());
    }

    // Subcase 4: Prompt shorter than one block (prompt_len=2 => prompt_checkpoint_pos=-1),
    // decode crosses 3 full blocks (seq_len=13) => decode_end_checkpoint_pos=2 is preserved and reused.
    {
        const size_t initial_free_linear = linear_pool->freeBlocksNum();
        constexpr int kPromptLen         = 2;
        CacheKeysType keys_short{4100};
        auto          res_short    = makeBatchResource(1, config, keys_short);
        auto          tokens_short = makeCompleteTokenIds(1, kPromptLen, config.seq_size_per_block);

        MallocInfo prefill_info{res_short, tokens_short};
        prefill_info.reuse_cache                  = true;
        prefill_info.enable_cache_lookup          = false;
        prefill_info.enable_remove_skipped_blocks = false;
        prefill_info.prompt_len                   = kPromptLen;
        ASSERT_TRUE(allocator->malloc(prefill_info).success);

        keys_short.pop_back();  // Drop partial block 0 key once block 0 fills.
        MallocInfo decode_info{res_short, tokens_short};
        decode_info.reuse_cache                  = true;
        decode_info.enable_cache_lookup          = false;
        decode_info.enable_remove_skipped_blocks = true;
        decode_info.prompt_len                   = kPromptLen;
        for (int seq_len = kPromptLen + 1; seq_len <= 13; ++seq_len) {
            if (seq_len % config.seq_size_per_block == 0) {
                keys_short.push_back(4100 + static_cast<CacheKeyType>(seq_len / config.seq_size_per_block) - 1);
                res_short->setBatchCacheKeys(0, keys_short);
            }
            tokens_short->setSeqLength(seq_len);
            ASSERT_TRUE(allocator->malloc(decode_info).success) << "seq_len=" << seq_len;
        }
        ASSERT_EQ(keys_short.size(), 3u);  // Full blocks [0, 1, 2].

        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(
            InsertInfo{res_short,
                       tokens_short,
                       /*is_resident=*/false,
                       Tier::DEVICE,
                       /*request_id=*/std::nullopt,
                       kPromptLen},
            resident_prefix_length);
        allocator->free(FreeInfo{res_short, tokens_short});

        // Only decode_end_checkpoint_pos=2 is retained in the linear pool (1 block pinned).
        EXPECT_EQ(linear_pool->freeBlocksNum(), initial_free_linear - 1u);

        CacheKeysType keys_next = keys_short;
        keys_next.push_back(4999);
        auto res_next    = makeBatchResource(1, config, keys_next);
        auto tokens_next = makeCompleteTokenIds(1, 16, config.seq_size_per_block);
        MallocInfo next_info{res_next, tokens_next};
        next_info.reuse_cache = true;
        const auto match_next = allocator->malloc(next_info);
        ASSERT_TRUE(match_next.success);
        EXPECT_EQ(match_next.reuse_len, 12);
        allocator->free(FreeInfo{res_next, tokens_next});
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest,
       MultiTurn50TurnTrajectoryPrunesUnbranchedNonStrideLinearAndCapsLiveBlocks) {
    auto config                           = makeTinyHybridConfig();
    config.reuse_cache_tail_blocks        = 128;
    config.linear_cache_checkpoint_stride = 4;
    // Pool of 24 linear blocks (< 50 turns) verifies ancestor pruning prevents O(turns) hoarding.
    setGroupBlockCounts(config, /*linear_count=*/24, /*full_count=*/192);

    auto          allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    KVCacheConfig tree_config;
    tree_config.block_tree_device_evict_low_watermark_ratio  = 0.99;
    tree_config.block_tree_device_evict_high_watermark_ratio = 1.0;
    allocator->setBlockTreeCacheConfigForTest(tree_config);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(0);

    auto linear_pool = poolForTag(*allocator, "linear");
    auto full_pool   = poolForTag(*allocator, "full1");

    size_t      linear_group_set_id = 0;
    size_t      full_group_set_id   = 0;
    const auto& group_sets          = allocator->blockTreeCacheOwner()->groupSets();
    for (size_t i = 0; i < group_sets.size(); ++i) {
        if (group_sets[i]->groupType() == CacheGroupType::LINEAR) {
            linear_group_set_id = i;
        } else if (group_sets[i]->groupType() == CacheGroupType::FULL) {
            full_group_set_id = i;
        }
    }

    // Run 50 sequential turns growing monotonically by 1 or 2 blocks per turn (depth reaches 67 blocks),
    // with decode tips frequently stopping on non-stride blocks.
    constexpr int kTurns             = 50;
    const int     block_toks         = config.seq_size_per_block;
    int           total_full_blocks  = 2;
    CacheKeysType pruned_candidate_prefix_keys;

    auto build_keys = [](int n) {
        CacheKeysType keys;
        keys.reserve(static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) {
            keys.push_back(10000 + k);
        }
        return keys;
    };

    for (int turn = 0; turn < kTurns; ++turn) {
        const int prev_blocks = (turn == 0) ? 0 : total_full_blocks;
        if (turn > 0) {
            total_full_blocks += (turn % 3 == 0) ? 2 : 1;
        }
        // Prompt covers [0 .. prev_blocks] plus partial token so decode reaches total_full_blocks complete blocks.
        const int prompt_tokens = std::max(block_toks + 1, prev_blocks * block_toks + 1);
        const int final_tokens  = total_full_blocks * block_toks + 1;

        CacheKeysType keys = build_keys(total_full_blocks + 1);  // +1 partial tail during prefill
        auto          res  = makeBatchResource(1, config, keys);
        auto          toks = makeCompleteTokenIds(1, prompt_tokens, block_toks);

        MallocInfo prefill_info{res, toks};
        prefill_info.reuse_cache                  = true;
        prefill_info.enable_cache_lookup          = true;
        prefill_info.enable_remove_skipped_blocks = false;
        prefill_info.prompt_len                   = prompt_tokens;
        const auto prefill_res                    = allocator->malloc(prefill_info);
        ASSERT_TRUE(prefill_res.success) << "turn=" << turn;
        if (turn > 0) {
            EXPECT_EQ(prefill_res.reuse_len, prev_blocks * block_toks) << "turn=" << turn;
        }

        // Decode through final_tokens (closing full block index total_full_blocks - 1,
        // keeping partial tail key dropped).
        keys.pop_back();
        res->setBatchCacheKeys(0, keys);
        res->setLastBlockAligned(true);
        MallocInfo decode_info{res, toks};
        decode_info.reuse_cache                  = true;
        decode_info.enable_cache_lookup          = false;
        decode_info.enable_remove_skipped_blocks = true;
        decode_info.prompt_len                   = prompt_tokens;
        for (int s = prompt_tokens + 1; s <= final_tokens; ++s) {
            toks->setSeqLength(s);
            ASSERT_TRUE(allocator->malloc(decode_info).success) << "turn=" << turn << " seq=" << s;
        }

        size_t resident_prefix_len = 0;
        allocator->insertIntoCache(
            InsertInfo{
                res, toks, /*is_resident=*/false, Tier::DEVICE, /*request_id=*/std::nullopt, prompt_tokens},
            resident_prefix_len);
        allocator->free(FreeInfo{res, toks});

        if (turn == 4) {
            // Turn 4 stops at non-stride depth total_full_blocks (= 7 blocks, pos=6, non-stride).
            pruned_candidate_prefix_keys = keys;
        }
    }

    // Expected live linear checkpoints: O(depth / stride + 1), NOT O(50).
    // Note: adjacent tail within retainedDecodeBlocks may hold at most 1 trailing unpruned block until the next turn.
    const size_t expected_stride_blocks = static_cast<size_t>(total_full_blocks / 4);
    const size_t live_linear_blocks     = linear_pool->referencedBlocksNum(BlockTreeRefType::CACHE);
    EXPECT_LE(live_linear_blocks, expected_stride_blocks + 2u);
    EXPECT_LT(live_linear_blocks, 22u);
    EXPECT_EQ(full_pool->referencedBlocksNum(BlockTreeRefType::CACHE), static_cast<size_t>(total_full_blocks));

    // Pruned non-stride turn tip from Turn 5 MUST have FULL KV preserved and LINEAR state pruned.
    ASSERT_FALSE(pruned_candidate_prefix_keys.empty());
    ASSERT_NE(pruned_candidate_prefix_keys.size() % 4u, 0u);
    {
        const auto turn5_path = allocator->blockTreeCacheOwner()->tree()->findNode(pruned_candidate_prefix_keys);
        ASSERT_EQ(turn5_path.size(), pruned_candidate_prefix_keys.size());
        EXPECT_FALSE(turn5_path.back()->group_set_resources[full_group_set_id].is_empty());
        EXPECT_TRUE(turn5_path.back()->group_set_resources[linear_group_set_id].is_empty());

        // Forking right at the pruned non-stride node MUST clamp reuse down to the nearest stride ancestor!
        CacheKeysType fork_keys = pruned_candidate_prefix_keys;
        fork_keys.push_back(99999);
        const int  fork_tokens = static_cast<int>(fork_keys.size()) * block_toks;
        auto       res_fork    = makeBatchResource(1, config, fork_keys);
        auto       toks_fork   = makeCompleteTokenIds(1, fork_tokens, block_toks);
        MallocInfo fork_info{res_fork, toks_fork};
        fork_info.reuse_cache  = true;
        const auto fork_match  = allocator->malloc(fork_info);
        ASSERT_TRUE(fork_match.success);
        const size_t expected_rollback_blocks = (pruned_candidate_prefix_keys.size() / 4u) * 4u;
        EXPECT_EQ(fork_match.reuse_len, static_cast<int>(expected_rollback_blocks * block_toks));
        allocator->free(FreeInfo{res_fork, toks_fork});
    }

    // Matching the full 50-turn trajectory reuses 100% of blocks!
    {
        CacheKeysType full_query = build_keys(total_full_blocks);
        full_query.push_back(88888);
        auto       res_q  = makeBatchResource(1, config, full_query);
        auto       toks_q = makeCompleteTokenIds(1, (total_full_blocks + 1) * block_toks, block_toks);
        MallocInfo q_info{res_q, toks_q};
        q_info.reuse_cache = true;
        const auto q_match = allocator->malloc(q_info);
        ASSERT_TRUE(q_match.success);
        EXPECT_EQ(q_match.reuse_len, total_full_blocks * block_toks);
        allocator->free(FreeInfo{res_q, toks_q});
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, HostTierLinearAncestorPrunedAndMixedTierPrefixMatchRollsBackSafely) {
    auto config                           = makeTinyHybridConfig();
    config.reuse_cache_tail_blocks        = 128;
    config.linear_cache_checkpoint_stride = 4;
    setGroupBlockCounts(config, /*linear_count=*/8, /*full_count=*/32);

    auto          allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
    KVCacheConfig tree_config;
    tree_config.enable_memory_cache                          = true;
    tree_config.memory_cache_size_mb                         = 4;
    tree_config.block_tree_device_evict_low_watermark_ratio  = 0.99;
    tree_config.block_tree_device_evict_high_watermark_ratio = 1.0;
    allocator->setBlockTreeCacheConfigForTest(tree_config);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(0);

    auto&       cache               = *allocator->blockTreeCacheOwner();
    size_t      linear_group_set_id = 0;
    size_t      full_group_set_id   = 0;
    const auto& group_sets          = cache.groupSets();
    for (size_t i = 0; i < group_sets.size(); ++i) {
        if (group_sets[i]->groupType() == CacheGroupType::LINEAR) {
            linear_group_set_id = i;
        } else if (group_sets[i]->groupType() == CacheGroupType::FULL) {
            full_group_set_id = i;
        }
    }
    auto host_linear = group_sets[linear_group_set_id]->hostPool();
    ASSERT_NE(host_linear, nullptr);
    const size_t initial_host_free = host_linear->freeBlocksNum();

    // Seed Turn 1 ([0..5]): FULL on DEVICE; stride pos=3 & non-stride pos=5 LINEAR seeded directly on HOST.
    CacheKeysType keys_t1{800, 801, 802, 803, 804, 805};
    auto          res_t1    = makeBatchResource(1, config, keys_t1);
    auto          tokens_t1 = makeCompleteTokenIds(1, 24, config.seq_size_per_block);
    MallocInfo    info_t1{res_t1, tokens_t1};
    info_t1.reuse_cache         = true;
    info_t1.enable_cache_lookup = false;
    ASSERT_TRUE(allocator->malloc(info_t1).success);

    const auto full_pool = poolForTag(*allocator, "full1");
    const auto linear_pool = poolForTag(*allocator, "linear");
    const auto host_blocks = group_sets[linear_group_set_id]->allocateBlocks(2, Tier::HOST, BlockTreeRefType::EVICT);
    ASSERT_TRUE(host_blocks.has_value());
    initializeHostBlock(cache, *group_sets[linear_group_set_id], (*host_blocks)[0]);
    initializeHostBlock(cache, *group_sets[linear_group_set_id], (*host_blocks)[1]);

    std::vector<std::vector<GroupSetResource>> seed_res(6, std::vector<GroupSetResource>(group_sets.size()));
    const auto                                 full_blocks_t1 = res_t1->blocks(0, "full1");
    for (size_t i = 0; i < 6; ++i) {
        seed_res[i][full_group_set_id].device_blocks = {full_blocks_t1[i]};
    }
    seed_res[3][linear_group_set_id].host_block = (*host_blocks)[0];  // stride pos=3
    seed_res[5][linear_group_set_id].host_block = (*host_blocks)[1];  // non-stride pos=5
    cache.insert(keys_t1, seed_res, Tier::DEVICE);
    host_linear->decTreeRef(*host_blocks, BlockTreeRefType::EVICT);
    allocator->free(FreeInfo{res_t1, tokens_t1});
    EXPECT_EQ(host_linear->freeBlocksNum(), initial_host_free - 2u);

    // Turn 2 extends path to [0..7] committing LINEAR pos=7 on DEVICE.
    // Non-stride pos=5 (HOST) must be pruned and returned to host_linear, while stride pos=3 (HOST) and
    // all FULL DEVICE blocks stay intact.
    CacheKeysType keys_t2{800, 801, 802, 803, 804, 805, 806, 807};
    auto          res_t2    = makeBatchResource(1, config, keys_t2);
    auto          tokens_t2 = makeCompleteTokenIds(1, 32, config.seq_size_per_block);
    MallocInfo    info_t2{res_t2, tokens_t2};
    info_t2.reuse_cache         = true;
    info_t2.enable_cache_lookup = false;
    ASSERT_TRUE(allocator->malloc(info_t2).success);
    // Clear pos=3 linear on res_t2 (already in cache at pos=3) so only [7] commits cleanly.
    const auto lin_t2_3 = res_t2->blocks(0, "linear")[3];
    if (!isNullBlockIdx(lin_t2_3)) {
        linear_pool->decRef(lin_t2_3);
        res_t2->mutableBlockIds(0, "linear").setAt(3, NULL_BLOCK_IDX);
    }
    size_t resident_prefix = 0;
    allocator->insertIntoCache(InsertInfo{res_t2, tokens_t2, false, Tier::DEVICE}, resident_prefix);
    allocator->free(FreeInfo{res_t2, tokens_t2});

    const auto path = cache.tree()->findNode(keys_t2);
    ASSERT_EQ(path.size(), 8u);
    EXPECT_EQ(path[3]->group_set_resources[linear_group_set_id].getTopTier(), Tier::HOST);
    EXPECT_TRUE(path[5]->group_set_resources[linear_group_set_id].is_empty());
    EXPECT_EQ(path[7]->group_set_resources[linear_group_set_id].getTopTier(), Tier::DEVICE);
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(path[i]->group_set_resources[full_group_set_id].getTopTier(), Tier::DEVICE);
    }
    EXPECT_EQ(host_linear->freeBlocksNum(), initial_host_free - 1u);

    // Fork at pos=6 rolls back across pruned HOST node pos=5 to HOST stride node pos=3 (4 blocks = 16 tokens).
    {
        auto res_fork    = makeBatchResource(1, config, CacheKeysType{800, 801, 802, 803, 804, 805, 899});
        auto tokens_fork = makeCompleteTokenIds(1, 28, config.seq_size_per_block);
        MallocInfo fork_info{res_fork, tokens_fork};
        fork_info.reuse_cache = true;
        const auto match_fork = allocator->malloc(fork_info);
        ASSERT_TRUE(match_fork.success);
        EXPECT_EQ(match_fork.reuse_len, 0);  // Not on DEVICE yet because LINEAR at pos=3 is on HOST.
        const auto load_ctx = std::dynamic_pointer_cast<LoadAsyncContext>(match_fork.async_context);
        ASSERT_NE(load_ctx, nullptr);
        load_ctx->waitDone();
        ASSERT_TRUE(load_ctx->success());
        EXPECT_EQ(load_ctx->matchedBlocks(), 4u);
        allocator->free(FreeInfo{res_fork, tokens_fork});
    }

    // Matching through pos=7 reuses all 32 tokens from DEVICE without hitting pruned intermediate node.
    {
        auto res_full    = makeBatchResource(1, config, CacheKeysType{800, 801, 802, 803, 804, 805, 806, 807, 899});
        auto tokens_full = makeCompleteTokenIds(1, 36, config.seq_size_per_block);
        MallocInfo full_info{res_full, tokens_full};
        full_info.reuse_cache = true;
        const auto match_full = allocator->malloc(full_info);
        ASSERT_TRUE(match_full.success);
        EXPECT_EQ(match_full.reuse_len, 32);
        allocator->free(FreeInfo{res_full, tokens_full});
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, LargeLogicalBlockWithSmallKernelBlockConfigsAllocateAndPruneCleanly) {
    struct LargeBlockCase {
        int seq_size_per_block;
        int kernel_seq_size_per_block;
        int stride;
    };
    const std::vector<LargeBlockCase> cases{
        {1024, 64, 8},
        {512, 64, 16},
    };

    for (const auto& tc : cases) {
        SCOPED_TRACE("seq=" + std::to_string(tc.seq_size_per_block) + " stride=" + std::to_string(tc.stride));
        auto model_cfg                         = makeTinyModelConfig(/*num_layers=*/4);
        model_cfg.max_seq_len                  = 65536;
        model_cfg.attn_config.tokens_per_block = tc.seq_size_per_block;
        model_cfg.linear_attention_config.linear_conv_kernel_dim = 2;
        model_cfg.linear_attention_config.linear_key_head_dim    = 8;
        model_cfg.linear_attention_config.linear_value_head_dim  = 8;
        model_cfg.linear_attention_config.linear_num_key_heads   = 2;
        model_cfg.linear_attention_config.linear_num_value_heads = 2;
        setHybridLayerDescs(model_cfg,
                            {HybridAttentionType::LINEAR,
                             HybridAttentionType::LINEAR,
                             HybridAttentionType::NONE,
                             HybridAttentionType::NONE});
        for (auto& layer_descs : model_cfg.kv_cache_spec_descs) {
            for (auto& desc : layer_descs) {
                desc.reuse = CacheReusePolicyDesc{true};
            }
        }

        ParallelismConfig parallel_cfg;
        parallel_cfg.tp_size = 1;
        KVCacheConfig     kv_cfg;
        kv_cfg.seq_size_per_block             = tc.seq_size_per_block;
        kv_cfg.kernel_seq_size_per_block      = tc.kernel_seq_size_per_block;
        kv_cfg.linear_cache_checkpoint_stride = tc.stride;
        kv_cfg.reuse_cache                    = true;

        auto config = CacheConfigCreator::createConfig(model_cfg, parallel_cfg, kv_cfg);
        EXPECT_EQ(config.seq_size_per_block, static_cast<size_t>(tc.seq_size_per_block));
        EXPECT_EQ(config.linear_cache_checkpoint_stride, tc.stride);

        const size_t expected_kernel_ratio = static_cast<size_t>(tc.seq_size_per_block / tc.kernel_seq_size_per_block);
        EXPECT_EQ(config.group("full").kernelBlocksPerKvBlock(), expected_kernel_ratio);
        EXPECT_EQ(config.group("linear").kernelBlocksPerKvBlock(), 1u);

        setGroupBlockCounts(config, /*linear_count=*/12, /*full_count=*/48);
        auto allocator = std::make_shared<TestHybridTypeCoordinatorCacheManager>(config, AllocationType::DEVICE);
        KVCacheConfig tree_config;
        tree_config.block_tree_device_evict_low_watermark_ratio  = 0.99;
        tree_config.block_tree_device_evict_high_watermark_ratio = 1.0;
        allocator->setBlockTreeCacheConfigForTest(tree_config);
        ASSERT_TRUE(allocator->init());
        allocator->setReserveBlocksNum(0);

        auto linear_pool = poolForTag(*allocator, "linear");

        // Turn 1: non-stride prompt (2 logical blocks).
        const int blocks_t1 = 2;
        auto      res_t1    = makeBatchResource(1, config, CacheKeysType{1, 2});
        auto      toks_t1   = makeCompleteTokenIds(1, blocks_t1 * tc.seq_size_per_block, tc.seq_size_per_block);
        MallocInfo m_t1{res_t1, toks_t1};
        m_t1.reuse_cache = true;
        ASSERT_TRUE(allocator->malloc(m_t1).success);
        EXPECT_EQ(res_t1->blocks(0, "full").size(), static_cast<size_t>(blocks_t1));
        EXPECT_EQ(res_t1->cacheResource(0).kernelBlocks("full").size(),
                  static_cast<size_t>(blocks_t1) * expected_kernel_ratio);
        EXPECT_EQ(res_t1->cacheResource(0).kernelBlocks("linear").size(),
                  static_cast<size_t>(blocks_t1));

        size_t resident_len = 0;
        allocator->insertIntoCache(InsertInfo{res_t1, toks_t1, false, Tier::DEVICE, std::nullopt, 0}, resident_len);
        allocator->free(FreeInfo{res_t1, toks_t1});

        // Turn 2: advance past Turn 1 to stride-aligned boundary (depth = tc.stride logical blocks),
        // exercising both prefill reuse + decode boundary + pruning of Turn 1 non-stride pos=1.
        CacheKeysType keys_t2;
        for (int k = 1; k <= tc.stride; ++k) {
            keys_t2.push_back(k);
        }
        auto res_t2  = makeBatchResource(1, config, keys_t2);
        auto toks_t2 = makeCompleteTokenIds(1, tc.stride * tc.seq_size_per_block, tc.seq_size_per_block);
        MallocInfo m_t2{res_t2, toks_t2};
        m_t2.reuse_cache = true;
        const auto r_t2  = allocator->malloc(m_t2);
        ASSERT_TRUE(r_t2.success);
        EXPECT_EQ(r_t2.reuse_len, blocks_t1 * tc.seq_size_per_block);

        // Step 1 decode token into next logical block then drop partial key so pos=(stride-1) commits.
        toks_t2->setSeqLength(tc.stride * tc.seq_size_per_block + 1);
        MallocInfo decode_t2{res_t2, toks_t2};
        decode_t2.reuse_cache                  = true;
        decode_t2.enable_cache_lookup          = false;
        decode_t2.enable_remove_skipped_blocks = true;
        ASSERT_TRUE(allocator->malloc(decode_t2).success);

        allocator->insertIntoCache(InsertInfo{res_t2, toks_t2, false, Tier::DEVICE}, resident_len);
        allocator->free(FreeInfo{res_t2, toks_t2});

        // Only the stride-aligned checkpoint at pos=(tc.stride - 1) should remain cached in linear_pool!
        EXPECT_EQ(linear_pool->referencedBlocksNum(BlockTreeRefType::CACHE), 1u);

        // Query branching at pruned pos=1 rolls back cleanly to 0; matching stride tip reuses tc.stride * block_toks.
        {
            auto       res_fork  = makeBatchResource(1, config, CacheKeysType{1, 2, 999});
            auto       toks_fork = makeCompleteTokenIds(1, 3 * tc.seq_size_per_block, tc.seq_size_per_block);
            MallocInfo fork_q{res_fork, toks_fork};
            fork_q.reuse_cache = true;
            const auto r_fork  = allocator->malloc(fork_q);
            ASSERT_TRUE(r_fork.success);
            EXPECT_EQ(r_fork.reuse_len, 0);
            allocator->free(FreeInfo{res_fork, toks_fork});
        }
        {
            CacheKeysType keys_full = keys_t2;
            keys_full.push_back(999);
            auto       res_full  = makeBatchResource(1, config, keys_full);
            auto toks_full =
                makeCompleteTokenIds(1, (tc.stride + 1) * tc.seq_size_per_block, tc.seq_size_per_block);
            MallocInfo full_q{res_full, toks_full};
            full_q.reuse_cache = true;
            const auto r_full  = allocator->malloc(full_q);
            ASSERT_TRUE(r_full.success);
            EXPECT_EQ(r_full.reuse_len, tc.stride * tc.seq_size_per_block);
            allocator->free(FreeInfo{res_full, toks_full});
        }
    }
}

TEST_F(HybridTypeCoordinatorCacheManagerTest, DeferredLinearStateCommitEligibilityAndCoordinatorWiring) {
    auto model_cfg = makeTinyModelConfig(/*num_layers=*/4);
    setHybridLayerDescs(model_cfg,
                        {HybridAttentionType::LINEAR,
                         HybridAttentionType::LINEAR,
                         HybridAttentionType::NONE,
                         HybridAttentionType::LINEAR});
    model_cfg.model_type                                     = "qwen3_5_moe";
    model_cfg.linear_attention_config.linear_conv_kernel_dim = 4;
    model_cfg.linear_attention_config.linear_key_head_dim    = 128;
    model_cfg.linear_attention_config.linear_value_head_dim  = 128;
    model_cfg.linear_attention_config.linear_num_key_heads   = 2;
    model_cfg.linear_attention_config.linear_num_value_heads = 2;

    SpeculativeExecutionConfig sp_cfg;
    sp_cfg.type              = SP_TYPE_MTP;
    sp_cfg.gen_num_per_cycle = 3;

#if USING_CUDA
    EXPECT_TRUE(CacheConfigCreator::isDeferredLinearStateCommitEligible(model_cfg, sp_cfg));
#else
    EXPECT_FALSE(CacheConfigCreator::isDeferredLinearStateCommitEligible(model_cfg, sp_cfg));
#endif

    // Disqualified variants must keep deferred commit disabled.
    {
        auto eagle_sp = sp_cfg;
        eagle_sp.type = SP_TYPE_EAGLE;
        EXPECT_FALSE(CacheConfigCreator::isDeferredLinearStateCommitEligible(model_cfg, eagle_sp));
    }
    {
        auto dspark_sp = sp_cfg;
        dspark_sp.type = SP_TYPE_DSPARK;
        EXPECT_FALSE(CacheConfigCreator::isDeferredLinearStateCommitEligible(model_cfg, dspark_sp));
    }
    {
        auto kimi_model       = model_cfg;
        kimi_model.model_type = "kimi_linear";
        EXPECT_FALSE(CacheConfigCreator::isDeferredLinearStateCommitEligible(kimi_model, sp_cfg));
    }
    {
        auto wide_conv                                            = model_cfg;
        wide_conv.linear_attention_config.linear_conv_kernel_dim = 7;
        EXPECT_FALSE(CacheConfigCreator::isDeferredLinearStateCommitEligible(wide_conv, sp_cfg));
    }
    {
        auto wide_key                                         = model_cfg;
        wide_key.linear_attention_config.linear_key_head_dim = 512;
        EXPECT_FALSE(CacheConfigCreator::isDeferredLinearStateCommitEligible(wide_key, sp_cfg));
    }
    {
        auto no_linear = makeTinyModelConfig(/*num_layers=*/2);
        EXPECT_FALSE(CacheConfigCreator::isDeferredLinearStateCommitEligible(no_linear, sp_cfg));
    }

    ParallelismConfig parallelism_cfg;
    parallelism_cfg.tp_size = 1;
    KVCacheConfig kv_cache_cfg;
    kv_cache_cfg.test_block_num = 8;

    auto createAndInitLinearDeferFlag = [&](const ModelConfig&                  cfg,
                                            const SpeculativeExecutionConfig& sp) -> bool {
        auto draft_cfg = makeTinyModelConfig(/*num_layers=*/1);
        auto cache_cfg = CacheConfigCreator::createConfig(cfg,
                                                          parallelism_cfg,
                                                          kv_cache_cfg,
                                                          sp,
                                                          &draft_cfg,
                                                          /*is_mtp=*/true,
                                                          /*is_eagle=*/false);
        cache_cfg      = rtp_llm::test::finalizeCacheConfig(std::move(cache_cfg), /*block_num=*/8);
        auto manager   = std::make_shared<KVCacheManager>(cache_cfg);
        EXPECT_TRUE(manager->init());
        auto coordinator = std::dynamic_pointer_cast<CoordinatorCacheManager>(manager->coordinator_manager_);
        EXPECT_NE(coordinator, nullptr);
        for (const auto& group : coordinator->cacheGroups()) {
            if (auto linear_group = std::dynamic_pointer_cast<LinearCacheManager>(group)) {
                return linear_group->deferStateCommit();
            }
        }
        ADD_FAILURE() << "Expected a LinearCacheManager group in CoordinatorCacheManager";
        return false;
    };

#if USING_CUDA
    EXPECT_TRUE(createAndInitLinearDeferFlag(model_cfg, sp_cfg));
#else
    EXPECT_FALSE(createAndInitLinearDeferFlag(model_cfg, sp_cfg));
#endif
    auto kimi_cfg       = model_cfg;
    kimi_cfg.model_type = "kimi_linear";
    EXPECT_FALSE(createAndInitLinearDeferFlag(kimi_cfg, sp_cfg));
}

}  // namespace test
}  // namespace rtp_llm

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
