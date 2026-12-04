#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheFactory.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/MemoryEvaluationHelper.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheLayout.h"
#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/FullCacheManager.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/AlignedHostMemory.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/SWAGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/CrcDumpWriter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/PerRankBlockTransferEngine.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/test/PerRankBlockTransferEngineTestUtils.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/models_py/bindings/CrcBlockCopy.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

namespace rtp_llm {

namespace {

// value == nullptr removes the variable for the guard's lifetime.
class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value): name_(name) {
        const char* old_value = std::getenv(name_);
        if (old_value != nullptr) {
            old_value_ = old_value;
            had_value_ = true;
        }
        if (value == nullptr) {
            unsetenv(name_);
        } else {
            setenv(name_, value, 1);
        }
    }

    ~ScopedEnvVar() {
        if (had_value_) {
            setenv(name_, old_value_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }

private:
    const char* name_;
    std::string old_value_;
    bool        had_value_ = false;
};

CacheConfig makeSingleConfig() {
    return test::makeSimpleMhaCacheConfig(/*layer_num=*/2,
                                          /*block_num=*/8,
                                          /*tokens_per_block=*/4,
                                          DataType::TYPE_FP16,
                                          /*local_head_num_kv=*/1,
                                          /*size_per_head=*/8);
}

CacheConfig makeHeterogeneousMtpConfig() {
    auto target = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                 /*block_num=*/8,
                                                 /*tokens_per_block=*/4,
                                                 DataType::TYPE_FP16,
                                                 /*local_head_num_kv=*/1,
                                                 /*size_per_head=*/2);
    auto draft  = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                /*block_num=*/8,
                                                /*tokens_per_block=*/4,
                                                DataType::TYPE_FP16,
                                                /*local_head_num_kv=*/1,
                                                /*size_per_head=*/4);
    target      = ::rtp_llm::test::createCacheConfigWithModules(
        target, {target.topologyPtr(0), test::declareModuleScopedTags(draft.topology(0))});
    return target;
}

CacheConfig makeSwaConfig(int block_size = 4) {
    CacheConfig config;
    config.seq_size_per_block    = block_size;

    auto spec = test::makeResolvedMhaSpec(
        DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/8, /*seq_size_per_block=*/block_size);
    auto policy                = defaultCacheGroupPolicy(CacheGroupType::SWA);
    policy.enable_prefix_reuse = true;
    policy.sliding_window_size = 128;
    test::configureIndexedTestGroups(config, /*layer_num=*/2, {spec}, {{0, 1}}, {CacheGroupType::SWA}, {policy});
    ::rtp_llm::test::setTestModuleAttributes(config, DataType::TYPE_FP16);
    test::setTestBlockNums(config, {{"group0", 8}});
    return config;
}

CacheConfig makeHybridConfig(bool disable_linear_reuse = false) {
    CacheConfig config;
    config.seq_size_per_block                  = 4;
    config.reuse_cache_tail_blocks = 2;

    auto linear_spec = test::makeResolvedLinearSpec(DataType::TYPE_FP16,
                                                    /*local_num_k_heads=*/1,
                                                    /*local_num_v_heads=*/1,
                                                    /*head_k_dim=*/1,
                                                    /*head_v_dim=*/1,
                                                    /*conv_kernel_dim=*/2,
                                                    /*seq_size_per_block=*/4,
                                                    DataType::TYPE_FP16,
                                                    DataType::TYPE_FP16);
    auto full_spec   = test::makeResolvedMhaSpec(
        DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/8, /*seq_size_per_block=*/4);

    auto linear_policy                = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    linear_policy.enable_prefix_reuse = !disable_linear_reuse;
    auto full_policy                  = defaultCacheGroupPolicy(CacheGroupType::FULL);
    test::configureIndexedTestGroups(config,
                                     /*layer_num=*/4,
                                     {linear_spec, full_spec},
                                     {{1, 3}, {0, 2}},
                                     {CacheGroupType::LINEAR, CacheGroupType::FULL},
                                     {linear_policy, full_policy});
    ::rtp_llm::test::setTestModuleAttributes(config, DataType::TYPE_FP16);

    test::setTestBlockNums(config, {{"group0", 8}, {"group1", 8}});
    return config;
}

CacheConfig makeIndependentWatermarkConfig() {
    CacheConfig config = makeHybridConfig();

    const std::shared_ptr<const KVCacheSpec>& linear_spec     = config.group("group0").spec;
    const std::shared_ptr<const KVCacheSpec>& full_spec       = config.group("group1").spec;
    const CacheGroupPolicy                    linear_policy   = config.group("group0").policy;
    const CacheGroupPolicy                    full_policy     = config.group("group1").policy;
    std::vector<KVCacheSpecPtr>               reordered_specs = {
        full_spec->clone(),
        linear_spec->clone(),
    };

    // Put FULL before LINEAR to check watermark tracking for each group set.
    // Each group owns an independent device pool.
    test::configureIndexedTestGroups(config,
                                     /*layer_num=*/4,
                                     reordered_specs,
                                     {{0, 2}, {1, 3}},
                                     {CacheGroupType::FULL, CacheGroupType::LINEAR},
                                     {full_policy, linear_policy});
    test::setTestBlockNums(config, {{"group0", 8}, {"group1", 8}});
    return config;
}

CacheConfig makeTierRatioConfig() {
    CacheConfig config;
    config.seq_size_per_block    = 4;
    auto full_spec               = test::makeResolvedMhaSpec(DataType::TYPE_FP16, 1, 8, 4);
    auto swa_spec                = test::makeResolvedMhaSpec(DataType::TYPE_FP16, 1, 16, 4);
    auto linear_spec =
        test::makeResolvedLinearSpec(DataType::TYPE_FP16, 1, 1, 1, 1, 2, 4, DataType::TYPE_FP16, DataType::TYPE_FP16);
    auto full_policy                  = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto swa_policy                   = defaultCacheGroupPolicy(CacheGroupType::SWA);
    swa_policy.enable_prefix_reuse    = true;
    swa_policy.sliding_window_size    = 8;
    auto linear_policy                = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    linear_policy.enable_prefix_reuse = false;
    test::configureIndexedTestGroups(
        config,
        /*layer_num=*/4,
        {full_spec, swa_spec, swa_spec->clone(), linear_spec},
        {{0}, {1}, {2}, {3}},
        {CacheGroupType::FULL, CacheGroupType::SWA, CacheGroupType::FULL, CacheGroupType::LINEAR},
        {full_policy, swa_policy, full_policy, linear_policy});
    test::setTestBlockNums(config, {{"group0", 40}, {"group1", 10}, {"group2", 40}, {"group3", 100}});
    ::rtp_llm::test::setTestModuleAttributes(config, DataType::TYPE_FP16);
    return config;
}

CacheConfig makeDifferentFullGroupsConfig(uint32_t second_seq_size_per_block, CpBlockSliceMode second_cp_slice) {
    CacheConfig config;
    config.seq_size_per_block    = 4;

    std::shared_ptr<MHAKVCacheSpec> first = test::makeResolvedMhaSpec(
        DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/4, /*seq_size_per_block=*/4);
    std::shared_ptr<MHAKVCacheSpec> second = test::makeResolvedMhaSpec(DataType::TYPE_FP16,
                                                                       /*local_head_num_kv=*/2,
                                                                       /*size_per_head=*/8,
                                                                       second_seq_size_per_block);
    first->kernel_seq_size_per_block       = 2;
    second->kernel_seq_size_per_block      = std::min<uint32_t>(2, second_seq_size_per_block);
    CacheGroupPolicy first_policy          = defaultCacheGroupPolicy(CacheGroupType::FULL);
    CacheGroupPolicy second_policy         = defaultCacheGroupPolicy(CacheGroupType::FULL);
    second_policy.cp_slice                 = second_cp_slice;
    test::configureIndexedTestGroups(config,
                                     /*layer_num=*/2,
                                     {first, second},
                                     {{0}, {1}},
                                     {CacheGroupType::FULL, CacheGroupType::FULL},
                                     {first_policy, second_policy});
    ::rtp_llm::test::setTestModuleAttributes(config, DataType::TYPE_FP16);

    test::setTestBlockNums(config, {{"group0", 9}, {"group1", 7}});
    return config;
}

CacheConfig makePhysicallyDifferentFullGroupsConfig() {
    return makeDifferentFullGroupsConfig(/*second_seq_size_per_block=*/4, CpBlockSliceMode::PAYLOAD_BYTES);
}

CacheConfig makeLogicallyIncompatibleFullGroupsConfig() {
    return makeDifferentFullGroupsConfig(/*second_seq_size_per_block=*/2, CpBlockSliceMode::PAYLOAD_BYTES);
}

CacheConfig makeCompatibleFullGroupsConfig() {
    CacheConfig config;
    config.seq_size_per_block    = 4;

    auto first = test::makeResolvedMhaSpec(
        DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/8, /*seq_size_per_block=*/4);
    auto second = test::makeResolvedMhaSpec(
        DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/8, /*seq_size_per_block=*/4);
    auto first_policy  = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto second_policy = defaultCacheGroupPolicy(CacheGroupType::FULL);
    test::configureIndexedTestGroups(config,
                                     /*layer_num=*/2,
                                     {first, second},
                                     {{0}, {1}},
                                     {CacheGroupType::FULL, CacheGroupType::FULL},
                                     {first_policy, second_policy});
    ::rtp_llm::test::setTestModuleAttributes(config, DataType::TYPE_FP16);

    test::setTestBlockNums(config, {{"group0", 8}, {"group1", 8}});
    return config;
}

CacheConfig makeSparseMlaIndexerConfig() {
    ModelConfig model_config;
    model_config.num_layers                          = 2;
    model_config.attn_config.use_mla                 = true;
    model_config.attn_config.kv_lora_rank            = 8;
    model_config.attn_config.rope_head_dim           = 4;
    model_config.attn_config.tokens_per_block        = 128;
    model_config.attn_config.kernel_tokens_per_block = 128;

    KVCacheSpecDesc default_desc;
    default_desc.tag        = "default";
    default_desc.cache_type = KVCacheSpecType::MultiHeadLatentAttention;

    KVCacheSpecDesc indexer_desc;
    indexer_desc.tag               = "indexer_kv";
    indexer_desc.cache_type        = KVCacheSpecType::OpaqueKV;
    indexer_desc.entry_dtype       = DataType::TYPE_UINT8;
    indexer_desc.entry_elems       = 132;
    indexer_desc.entry_count_mode  = OpaqueBlockEntryCountMode::KERNEL_BLOCK_COMPRESSED;
    indexer_desc.compression_ratio = 1;
    model_config.kv_cache_spec_descs.assign(2, {default_desc, indexer_desc});

    KVCacheConfig kv_cache_config;
    kv_cache_config.test_block_num = 8;
    auto           config = CacheConfigCreator::createConfig(model_config, ParallelismConfig{}, kv_cache_config);
    const uint32_t candidate_block_num = CacheConfigCreator::computeLocalBlockNum(
        config, model_config, RuntimeConfig{}, kv_cache_config, ParallelismConfig{});
    return test::finalizeCacheConfig(std::move(config), candidate_block_num);
}

CacheConfig makeCompatibleSwaGroupsConfig(int                second_window,
                                          uint32_t           second_active_tail_blocks,
                                          CpBlockMappingMode second_cp_mapping) {
    CacheConfig config;
    config.seq_size_per_block    = 4;

    auto first = test::makeResolvedMhaSpec(
        DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/8, /*seq_size_per_block=*/4);
    auto second = test::makeResolvedMhaSpec(
        DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/8, /*seq_size_per_block=*/4);
    auto first_policy                 = defaultCacheGroupPolicy(CacheGroupType::SWA);
    first_policy.enable_prefix_reuse  = true;
    first_policy.sliding_window_size  = 128;
    auto second_policy                = defaultCacheGroupPolicy(CacheGroupType::SWA);
    second_policy.enable_prefix_reuse = true;
    second_policy.sliding_window_size = second_window;
    second_policy.active_tail_blocks  = second_active_tail_blocks;
    second_policy.cp_mapping          = second_cp_mapping;
    test::configureIndexedTestGroups(
        config, /*layer_num=*/2, {first, second}, {{0}, {1}}, {CacheGroupType::SWA, CacheGroupType::SWA}, {first_policy, second_policy});

    test::setTestBlockNums(config, {{"group0", 8}, {"group1", 8}});
    ::rtp_llm::test::setTestModuleAttributes(config, DataType::TYPE_FP16);
    return config;
}

CacheConfig makeCompatibleLinearGroupsConfig(uint32_t second_active_tail_blocks) {
    CacheConfig config;
    config.seq_size_per_block                  = 4;
    config.reuse_cache_tail_blocks = 2;

    std::shared_ptr<LinearKVCacheSpec> first         = test::makeResolvedLinearSpec(DataType::TYPE_FP16,
                                                                            /*local_num_k_heads=*/1,
                                                                            /*local_num_v_heads=*/1,
                                                                            /*head_k_dim=*/1,
                                                                            /*head_v_dim=*/1,
                                                                            /*conv_kernel_dim=*/2,
                                                                            /*seq_size_per_block=*/4,
                                                                            DataType::TYPE_FP16,
                                                                            DataType::TYPE_FP16);
    std::shared_ptr<LinearKVCacheSpec> second        = test::makeResolvedLinearSpec(DataType::TYPE_FP16,
                                                                             /*local_num_k_heads=*/1,
                                                                             /*local_num_v_heads=*/1,
                                                                             /*head_k_dim=*/1,
                                                                             /*head_v_dim=*/1,
                                                                             /*conv_kernel_dim=*/2,
                                                                             /*seq_size_per_block=*/4,
                                                                             DataType::TYPE_FP16,
                                                                             DataType::TYPE_FP16);
    CacheGroupPolicy                   first_policy  = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    CacheGroupPolicy                   second_policy = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    second_policy.active_tail_blocks                 = second_active_tail_blocks;
    test::configureIndexedTestGroups(config,
                                     /*layer_num=*/2,
                                     {first, second},
                                     {{0}, {1}},
                                     {CacheGroupType::LINEAR, CacheGroupType::LINEAR},
                                     {first_policy, second_policy});
    ::rtp_llm::test::setTestModuleAttributes(config, DataType::TYPE_FP16);

    test::setTestBlockNums(config, {{"group0", 8}, {"group1", 8}});
    return config;
}

CacheConfig makeReusableGroupsAroundDisabledConfig() {
    CacheConfig config;
    config.seq_size_per_block    = 4;

    std::vector<std::shared_ptr<KVCacheSpec>> specs;
    std::vector<CacheGroupPolicy>             policies;
    for (size_t group_id = 0; group_id < 3; ++group_id) {
        specs.push_back(test::makeResolvedMhaSpec(
            DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/8, /*seq_size_per_block=*/4));
        auto policy                = defaultCacheGroupPolicy(CacheGroupType::FULL);
        policy.enable_prefix_reuse = group_id != 1;
        policies.push_back(policy);
    }
    test::configureIndexedTestGroups(
        config, /*layer_num=*/3, specs, {{0}, {1}, {2}}, {CacheGroupType::FULL, CacheGroupType::FULL, CacheGroupType::FULL}, policies);

    test::setTestBlockNums(config, {{"group0", 8}, {"group1", 8}, {"group2", 8}});
    ::rtp_llm::test::setTestModuleAttributes(config, DataType::TYPE_FP16);
    return config;
}

template<typename Allocator>
std::shared_ptr<Allocator> initAllocator(const CacheConfig& config) {
    auto allocator = std::make_shared<Allocator>(config);
    allocator->setUseDeviceMallocBlockPool(true);
    EXPECT_TRUE(allocator->init());
    return allocator;
}

class GroupViewHybridPoolAllocator: public CoordinatorCacheManager {
public:
    using CoordinatorCacheManager::CoordinatorCacheManager;

    void overrideGroups(std::vector<SingleTypeCacheManagerPtr> groups) {
        exposed_groups_ = std::move(groups);
    }

    std::vector<SingleTypeCacheManagerPtr> allCacheGroups() const override {
        return exposed_groups_.empty() ? CoordinatorCacheManager::allCacheGroups() : exposed_groups_;
    }

    void reversePoolOrder() {
        exposed_pools_ = CoordinatorCacheManager::allGroupBlockPools();
        std::reverse(exposed_pools_.begin(), exposed_pools_.end());
    }
    const std::vector<DeviceBlockPoolPtr>& allGroupBlockPools() const override {
        return exposed_pools_.empty() ? CoordinatorCacheManager::allGroupBlockPools() : exposed_pools_;
    }

private:
    std::vector<DeviceBlockPoolPtr>        exposed_pools_;
    std::vector<SingleTypeCacheManagerPtr> exposed_groups_;
};

std::shared_ptr<GroupViewHybridPoolAllocator> initViewAllocator(const CacheConfig& config) {
    auto allocator = std::make_shared<GroupViewHybridPoolAllocator>(config);
    allocator->setUseDeviceMallocBlockPool(true);
    EXPECT_TRUE(allocator->init());
    return allocator;
}

SingleTypeCacheManagerPtr cloneGroupWithTag(const SingleTypeCacheManagerPtr& source, const std::string& tag) {
    GroupBase group = source->config();
    group.tag       = tag;
    auto result     = std::make_shared<FullCacheManager>(std::move(group), source->blockPool(), source->group_id());
    EXPECT_TRUE(result->init());
    return result;
}

SingleTypeCacheManagerPtr cloneGroupWithBlockNum(const SingleTypeCacheManagerPtr& source, uint32_t block_num) {
    GroupBase group = source->config();
    group.block_num = block_num;
    auto result     = std::make_shared<FullCacheManager>(std::move(group), source->blockPool(), source->group_id());
    EXPECT_TRUE(result->init());
    return result;
}

SingleTypeCacheManagerPtr cloneGroupWithPool(const SingleTypeCacheManagerPtr& source, const DeviceBlockPoolPtr& pool) {
    GroupBase group  = source->config();
    auto      result = std::make_shared<FullCacheManager>(std::move(group), pool, source->group_id());
    EXPECT_TRUE(result->init());
    return result;
}

void expectFactoryRejects(const CacheConfig&                              config,
                          const std::shared_ptr<CoordinatorCacheManager>& allocator,
                          const KVCacheConfig&                            kv_cache_config = {}) {
    try {
        EXPECT_EQ(createBlockTreeCache(config, kv_cache_config, allocator), nullptr);
    } catch (const std::exception&) {
        SUCCEED();
    }
    EXPECT_EQ(allocator->blockTreeCache(), nullptr);
}

std::vector<std::string> tagsFor(const CacheConfig& config, std::initializer_list<size_t> group_ids) {
    std::vector<std::string> tags;
    tags.reserve(group_ids.size());
    for (size_t group_id : group_ids) {
        tags.push_back(config.mainTopology().groupTags().at(group_id));
    }
    return tags;
}

void expectTargetGroupsBoundByTag(const BlockTreeCachePtr& cache, const CoordinatorCacheManagerPtr& allocator) {
    ASSERT_NE(cache, nullptr);
    const auto groups = allocator->allCacheGroups();
    ASSERT_FALSE(cache->groupSets().empty());
    for (const auto& target_group : groups) {
        ASSERT_NE(target_group, nullptr);
        if (!target_group->prefixReuseEnabled()) {
            continue;
        }
        const auto& tag = target_group->tag();

        const auto group_set_it =
            std::find_if(cache->groupSets().begin(), cache->groupSets().end(), [&](const GroupSetPtr& group_set) {
                return group_set != nullptr
                       && std::find(group_set->groupTags().begin(), group_set->groupTags().end(), tag)
                              != group_set->groupTags().end();
            });
        ASSERT_NE(group_set_it, cache->groupSets().end()) << tag;
        const auto local_it = std::find((*group_set_it)->groupTags().begin(), (*group_set_it)->groupTags().end(), tag);
        ASSERT_NE(local_it, (*group_set_it)->groupTags().end());
        const size_t member_group_id =
            static_cast<size_t>(std::distance((*group_set_it)->groupTags().begin(), local_it));
        const auto& device_pool = (*group_set_it)->devicePools()[member_group_id];
        ASSERT_NE(device_pool, nullptr);
        EXPECT_EQ(device_pool.get(), target_group->blockPool().get());
    }
}

std::vector<BlockIdxType>
insertOneKeyThroughAllocator(const CacheConfig& config, const CoordinatorCacheManagerPtr& allocator, CacheKeyType key) {
    auto resource = std::make_shared<BatchKVCacheResource>();
    resource->resetBatchSize(1);
    resource->initGroups(config);
    resource->setBatchCacheKeys(0, CacheKeysType{key});

    std::vector<BlockIdxType> blocks(config.mainTopology().groups().size(), NULL_BLOCK_IDX);
    const auto                groups = allocator->allCacheGroups();
    EXPECT_EQ(groups.size(), blocks.size());
    for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
        const auto& pool      = groups[group_id]->blockPool();
        const auto  allocated = pool->malloc(1);
        EXPECT_TRUE(allocated.has_value());
        if (!allocated.has_value()) {
            continue;
        }
        pool->incRef(*allocated);
        blocks[group_id] = allocated->front();
        resource->setBatchBlocks(0, groups[group_id]->tag(), BlockIndicesType{allocated->front()});
    }
    {
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{resource, nullptr, /*is_resident=*/false}, resident_prefix_length);
    }
    return blocks;
}

void releaseInsertedRequestBlocks(const CoordinatorCacheManagerPtr& allocator,
                                  const std::vector<BlockIdxType>&  blocks) {
    const auto groups = allocator->allCacheGroups();
    ASSERT_EQ(groups.size(), blocks.size());
    for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
        if (!isNullBlockIdx(blocks[group_id])) {
            groups[group_id]->unreference({blocks[group_id]});
        }
    }
}

void writeDevicePattern(void* address, size_t bytes, uint8_t pattern) {
    ASSERT_NE(address, nullptr);
    auto device = torch::from_blob(
        address, {static_cast<int64_t>(bytes)}, torch::TensorOptions(torch::kUInt8).device(torch::kCUDA));
    auto host = torch::full({static_cast<int64_t>(bytes)}, pattern, torch::TensorOptions(torch::kUInt8));
    device.copy_(host);
    runtimeSyncAndCheck();
}

void expectDevicePattern(const void* address, size_t bytes, uint8_t pattern) {
    ASSERT_NE(address, nullptr);
    auto        device = torch::from_blob(const_cast<void*>(address),
                                          {static_cast<int64_t>(bytes)},
                                   torch::TensorOptions(torch::kUInt8).device(torch::kCUDA));
    auto        host   = device.cpu();
    const auto* data   = host.data_ptr<uint8_t>();
    for (size_t i = 0; i < bytes; ++i) {
        ASSERT_EQ(data[i], pattern) << "byte=" << i;
    }
}

class BlockTreeCacheFactoryTest: public DeviceTestBase {};

class InlineFactoryExecutor: public StorageBackendExecutor {
public:
    bool start() override {
        return true;
    }
    bool submit(Task task, BlockTreeTaskClass = BlockTreeTaskClass::BACKGROUND) override {
        task();
        return true;
    }
    void shutdown() noexcept override {}
};

class ShutdownCountingStorageBackend: public StorageBackend {
public:
    ShutdownCountingStorageBackend(std::shared_ptr<size_t> shutdown_count, std::shared_ptr<size_t> resolved_count):
        StorageBackend(std::make_shared<InlineFactoryExecutor>()),
        shutdown_count_(std::move(shutdown_count)),
        resolved_count_(std::move(resolved_count)) {}

    ~ShutdownCountingStorageBackend() override {
        const auto buffers = convertIndexToBuffer(/*layer_id=*/0, /*tag=*/"default", /*block_id=*/0);
        if (!buffers.empty() && buffers.front().addr != nullptr) {
            ++*resolved_count_;
        }
        ++*shutdown_count_;
        shutdown();
    }

protected:
    bool initImpl() override {
        return true;
    }
    StorageMatchResult matchImpl(const StorageRequest& request) override {
        return {request.handles.size(), nullptr};
    }
    void readImpl(const StorageRequest&, const std::shared_ptr<StorageBackendMatchMeta>&) override {}
    void writeImpl(const StorageRequest&) override {}

private:
    std::shared_ptr<size_t> shutdown_count_;
    std::shared_ptr<size_t> resolved_count_;
};

class CountingStorageBackend: public StorageBackend {
public:
    CountingStorageBackend(): StorageBackend(std::make_shared<InlineFactoryExecutor>()) {}
    ~CountingStorageBackend() override {
        shutdown();
    }
    std::vector<BlockInfo> resolve(int layer, const std::string& tag, int block) const {
        return convertIndexToBuffer(layer, tag, block);
    }
    size_t matchCalls() const {
        return match_calls_;
    }
    const CacheKeysType& matchKeys() const {
        return match_keys_;
    }
    size_t localMatchedBlocks() const {
        return local_matched_blocks_;
    }
    const std::vector<size_t>& matchHandleCounts() const {
        return match_handle_counts_;
    }

protected:
    bool initImpl() override {
        return true;
    }
    StorageMatchResult matchImpl(const StorageRequest& request) override {
        ++match_calls_;
        match_keys_           = *request.keys;
        local_matched_blocks_ = request.local_matched_blocks_num;
        match_handle_counts_.clear();
        for (const auto& handles : request.handles) {
            match_handle_counts_.push_back(handles.size());
        }
        return {local_matched_blocks_, nullptr};
    }
    void readImpl(const StorageRequest&, const std::shared_ptr<StorageBackendMatchMeta>&) override {}
    void writeImpl(const StorageRequest&) override {}

private:
    size_t              match_calls_{0};
    CacheKeysType       match_keys_;
    size_t              local_matched_blocks_{0};
    std::vector<size_t> match_handle_counts_;
};

class FailingInitStorageBackend: public StorageBackend {
public:
    size_t initCalls() const {
        return init_calls_;
    }

protected:
    bool initImpl() override {
        ++init_calls_;
        return false;
    }
    StorageMatchResult matchImpl(const StorageRequest&) override {
        return {};
    }
    void readImpl(const StorageRequest&, const std::shared_ptr<StorageBackendMatchMeta>&) override {}
    void writeImpl(const StorageRequest&) override {}

private:
    size_t init_calls_{0};
};

}  // namespace

TEST(BlockTreeCacheFactoryUtilityTest, TierBlockCountsFollowDeviceRatioWithinBudget) {
    EXPECT_EQ(computeTierBlockCounts(16 * 4096, {40, 10}, {4096, 8192}), (std::vector<size_t>{10, 2}));
    EXPECT_EQ(computeTierBlockCounts(32 * 4096, {40, 10}, {4096, 8192}), (std::vector<size_t>{21, 5}));
    EXPECT_EQ(computeTierBlockCounts(16 * 4096, {10, 10}, {4096, 8192}), (std::vector<size_t>{5, 5}));
    EXPECT_EQ(computeTierBlockCounts(4 * 4096, {8}, {4096}), (std::vector<size_t>{4}));
    EXPECT_TRUE(computeTierBlockCounts(4096, {}, {}).empty());
}

TEST(BlockTreeCacheFactoryUtilityTest, TierBlockCountsRejectUnusableCapacityAndOverflow) {
    EXPECT_ANY_THROW(computeTierBlockCounts(4096, {8}, {4096}));
    EXPECT_ANY_THROW(computeTierBlockCounts(4 * 4096, {100, 2}, {4096, 4096}));
    EXPECT_ANY_THROW(computeTierBlockCounts(0, {8}, {4096}));
    EXPECT_ANY_THROW(computeTierBlockCounts(4096, {8}, {0}));
    EXPECT_ANY_THROW(computeTierBlockCounts(4096, {0}, {4096}));
    EXPECT_ANY_THROW(computeTierBlockCounts(4096, {8}, {}));
    const size_t max_bytes = std::numeric_limits<size_t>::max();
    EXPECT_ANY_THROW(computeTierBlockCounts(4096, {2}, {max_bytes}));
    EXPECT_ANY_THROW(computeTierBlockCounts(4096, {1, 1}, {max_bytes, 1}));
    EXPECT_ANY_THROW(computeTierBlockCounts(max_bytes, {8}, {1}));
}

TEST(BlockTreeCacheFactoryUtilityTest, TierBlockCountsUseWideIntermediateProduct) {
    EXPECT_EQ(computeTierBlockCounts(size_t{1} << 63, {size_t{1} << 30}, {size_t{1} << 33}),
              (std::vector<size_t>{size_t{1} << 30}));
}

TEST_F(BlockTreeCacheFactoryTest, FactoryConsumesNegotiatedBlockCounts) {
    const auto    config = makeSingleConfig();
    block_transfer_engine_test::TempDirGuard disk_dir("negotiated_tier_counts");
    KVCacheConfig                            kv_cache_config;
    kv_cache_config.enable_memory_cache    = true;
    kv_cache_config.memory_cache_size_mb   = 1;
    kv_cache_config.enable_disk_cache      = true;
    kv_cache_config.disk_cache_size_mb     = 1;
    kv_cache_config.disk_cache_paths       = disk_dir.path;
    kv_cache_config.disk_cache_buffered_io = true;
    auto layout                            = planBlockTreeCacheLayout(config, kv_cache_config);
    ASSERT_NE(layout, nullptr);
    ASSERT_EQ(layout->sizing.group_sets.size(), 1u);
    EXPECT_EQ(layout->sizing.group_sets[0].first_tag, config.mainTopology().groups().front().tag);
    EXPECT_EQ(layout->sizing.group_sets[0].pool_stride, layout->backing_layouts[0].pool_stride);
    EXPECT_EQ(layout->eviction_block_bytes.at(CacheGroupType::FULL), layout->backing_layouts[0].pool_stride);
    EXPECT_EQ(layout->sizing.host_budget_bytes, 1024u * 1024u);
    layout->block_nums.emplace();
    layout->block_nums->host[CacheGroupType::FULL] = 5;
    layout->block_nums->disk[CacheGroupType::FULL] = 7;

    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    auto cache     = createBlockTreeCache(
        config, kv_cache_config, allocator, ParallelismConfig{}, nullptr, nullptr, nullptr, layout);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    ASSERT_NE(cache->groupSets().front()->hostPool(), nullptr);
    EXPECT_EQ(cache->groupSets().front()->hostPool()->totalBlocksNum(), 4u);
    ASSERT_NE(cache->groupSets().front()->diskPool(), nullptr);
    EXPECT_EQ(cache->groupSets().front()->diskPool()->totalBlocksNum(), 6u);
    const auto& disk_pool = cache->groupSets().front()->diskPool();
    EXPECT_EQ(cache->groupSets().front()->evictionBlockBytes(), disk_pool->strideBytes());
}

TEST_F(BlockTreeCacheFactoryTest, HostDiskWatermarkChargesPPGroupWithoutLocalStorage) {
    auto config = makeTierRatioConfig();
    config.setTopology(0, config.mainTopology().groups(), {{0, {"group0"}}});
    block_transfer_engine_test::TempDirGuard disk_dir("pp_watermark_charge");
    KVCacheConfig options;
    options.enable_memory_cache = true;
    options.memory_cache_size_mb = 1;
    options.enable_disk_cache = true;
    options.disk_cache_size_mb = 1;
    options.disk_cache_buffered_io = true;
    options.disk_cache_paths = disk_dir.path;
    options.enable_crc = false;
    options.host_cache_evict_max_pending_bytes              = 512;
    options.device_cache_evict_max_pending_bytes            = 384;
    options.memory_cache_max_descriptors_per_transfer_batch = 3;
    options.block_tree_last_tier_evict_strategy             = "watermark";
    auto layout = planBlockTreeCacheLayout(config, options);
    ASSERT_NE(layout, nullptr);
    layout->block_nums.emplace();
    layout->block_nums->host = {{CacheGroupType::FULL, 8}, {CacheGroupType::SWA, 8}};
    layout->block_nums->disk = layout->block_nums->host;
    layout->eviction_block_bytes = {{CacheGroupType::FULL, 128}, {CacheGroupType::SWA, 256}};
    ParallelismConfig pp;
    pp.pp_size = 3;
    pp.world_size = 3;
    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    auto cache = createBlockTreeCache(config, options, allocator, pp, nullptr, nullptr, nullptr, layout);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 2u);
    const auto& full = *cache->groupSets()[0];
    const auto& swa = *cache->groupSets()[1];
    ASSERT_EQ(swa.diskPool()->strideBytes(), 0u);

    std::lock_guard<std::mutex> lock(cache->mutex_);
    auto& evictor = cache->evictor_;
    EXPECT_EQ(evictor.watermarkStrategy(Tier::DISK)->evictionBatchSize(full, 1), 1u);
    EXPECT_EQ(evictor.watermarkStrategy(Tier::DISK)->evictionBatchSize(full, 10), 3u);
    EXPECT_EQ(evictor.watermarkStrategy(Tier::HOST)->evictionBatchSize(full, 10), 3u);
    EXPECT_EQ(evictor.watermarkStrategy(Tier::HOST)->evictionBatchSize(swa, 10), 2u);
    EXPECT_EQ(evictor.watermarkStrategy(Tier::DEVICE)->evictionBatchSize(swa, 10), 1u);
    auto& host_strategy = *evictor.watermarkStrategy(Tier::HOST);
    host_strategy.updatePending(swa, true);
    EXPECT_EQ(host_strategy.watermark_rounds_[full.groupSetId()].pending_count, 0u);
    EXPECT_EQ(host_strategy.watermark_rounds_[swa.groupSetId()].pending_count, 1u);
    EXPECT_EQ(evictor.watermarkStrategy(Tier::HOST)->evictionBatchSize(full, 10), 2u);
    EXPECT_EQ(evictor.watermarkStrategy(Tier::DEVICE)->evictionBatchSize(full, 10), 3u);
    auto& device_strategy = *evictor.watermarkStrategy(Tier::DEVICE);
    device_strategy.updatePending(swa, true);
    EXPECT_EQ(evictor.watermarkStrategy(Tier::DEVICE)->evictionBatchSize(full, 10), 1u);
    EXPECT_EQ(evictor.watermarkStrategy(Tier::HOST)->evictionBatchSize(full, 10), 2u);
    host_strategy.updatePending(swa, false);
    EXPECT_EQ(host_strategy.watermark_rounds_[swa.groupSetId()].pending_count, 0u);
    EXPECT_EQ(device_strategy.watermark_rounds_[swa.groupSetId()].pending_count, 1u);
    device_strategy.updatePending(swa, false);
}

TEST_F(BlockTreeCacheFactoryTest, NegotiatedHybridCountsRemainAuthoritativeWithNonDefaultHostRatio) {
    const auto config = makeTierRatioConfig();
    for (const double ratio : {0.5, 2.0}) {
        SCOPED_TRACE(ratio);
        block_transfer_engine_test::TempDirGuard disk_dir("negotiated_host_swa_ratio");
        KVCacheConfig                            options;
        options.enable_memory_cache          = true;
        options.memory_cache_size_mb         = 1;
        options.memory_cache_swa_block_ratio = ratio;
        options.enable_disk_cache            = true;
        options.disk_cache_size_mb           = 1;
        options.disk_cache_paths             = disk_dir.path;
        options.disk_cache_buffered_io       = true;
        auto layout                          = planBlockTreeCacheLayout(config, options);
        ASSERT_NE(layout, nullptr);
        ASSERT_EQ(layout->sizing.group_sets.size(), 2u);
        EXPECT_DOUBLE_EQ(layout->sizing.host_swa_block_ratio, ratio);
        layout->block_nums.emplace();
        layout->block_nums->host = {{CacheGroupType::FULL, 5}, {CacheGroupType::SWA, 7}};
        layout->block_nums->disk = {{CacheGroupType::FULL, 9}, {CacheGroupType::SWA, 4}};

        auto allocator = initAllocator<CoordinatorCacheManager>(config);
        auto cache =
            createBlockTreeCache(config, options, allocator, ParallelismConfig{}, nullptr, nullptr, nullptr, layout);
        ASSERT_NE(cache, nullptr);
        ASSERT_EQ(cache->groupSets().size(), 2u);
        for (const auto& group_set : cache->groupSets()) {
            const auto type = group_set->groupType();
            ASSERT_NE(group_set->hostPool(), nullptr);
            ASSERT_NE(group_set->diskPool(), nullptr);
            EXPECT_EQ(group_set->hostPool()->totalBlocksNum() + 1, layout->block_nums->host.at(type));
            EXPECT_EQ(group_set->diskPool()->totalBlocksNum() + 1, layout->block_nums->disk.at(type));
        }
    }
}

TEST(BlockTreeCacheFactoryUtilityTest, HostRatioFitsPhysicalBudgetAndKeepsLegacyAndNonHybridCounts) {
    const std::vector<size_t>         strides{128, 512};
    const std::vector<CacheGroupType> types{CacheGroupType::FULL, CacheGroupType::SWA};
    EXPECT_EQ(computeHostUsableBlockCounts(4096, strides, types, 1.0), (std::vector<size_t>{5, 5}));
    EXPECT_EQ(computeHostUsableBlockCounts(4096, strides, types, 0.5), (std::vector<size_t>{8, 4}));
    EXPECT_EQ(computeHostUsableBlockCounts(4096, strides, types, 2.0), (std::vector<size_t>{3, 6}));
    EXPECT_EQ(computeHostUsableBlockCounts(4096, {128}, {CacheGroupType::FULL}, 0.5), (std::vector<size_t>{31}));
    EXPECT_EQ(computeHostUsableBlockCounts(4096, {512}, {CacheGroupType::SWA}, 0.5), (std::vector<size_t>{7}));
    EXPECT_EQ(computeHostUsableBlockCounts(4096, {128, 512}, {CacheGroupType::FULL, CacheGroupType::LINEAR}, 0.5),
              (std::vector<size_t>{5, 5}));
    EXPECT_EQ(computeHostUsableBlockCounts(
                  4096, {128, 512, 128}, {CacheGroupType::FULL, CacheGroupType::SWA, CacheGroupType::LINEAR}, 0.5),
              (std::vector<size_t>{6, 3, 6}));
    // Ratios are applied to usable slots. Both sentinel blocks must still fit.
    EXPECT_EQ(computeHostUsableBlockCounts(1279, strides, types, 0.5), (std::vector<size_t>{0, 0}));
    EXPECT_EQ(computeHostUsableBlockCounts(1280, strides, types, 0.5), (std::vector<size_t>{1, 1}));
    EXPECT_EQ(computeHostUsableBlockCounts(1408, strides, types, 0.5), (std::vector<size_t>{2, 1}));
}

TEST(BlockTreeCacheFactoryUtilityTest, HostRatioPlannerIsMaximalWithOddStridesAndRejectsInvalidInput) {
    const std::vector<size_t>         strides{17, 67};
    const std::vector<CacheGroupType> types{CacheGroupType::FULL, CacheGroupType::SWA};
    for (const double ratio : {0.125, 0.3, 0.5, 1.0, 1.75, 4.0}) {
        for (size_t budget = 0; budget < 4096; budget += 13) {
            const auto result   = computeHostUsableBlockCounts(budget, strides, types, ratio);
            size_t     expected = 0;
            for (size_t n = 1; n <= budget / 17; ++n) {
                const auto swa = static_cast<size_t>(std::ceil(static_cast<long double>(n) * ratio));
                if ((n + 1) * 17 + (swa + 1) * 67 <= budget) {
                    expected = n;
                }
            }
            ASSERT_EQ(result[0], expected) << budget << ":" << ratio;
            if (expected > 0) {
                EXPECT_EQ(result[1], static_cast<size_t>(std::ceil(static_cast<long double>(expected) * ratio)));
            }
        }
    }
    const size_t maximum = std::numeric_limits<size_t>::max();
    EXPECT_EQ(computeHostUsableBlockCounts(maximum, {1}, {CacheGroupType::FULL}, 1.0),
              (std::vector<size_t>{static_cast<size_t>(std::numeric_limits<BlockIdxType>::max()) - 1}));
    EXPECT_EQ(computeHostUsableBlockCounts(maximum, {maximum, maximum}, types, 1.0), (std::vector<size_t>{0, 0}));
    EXPECT_EQ(computeHostUsableBlockCounts(4096, strides, types, std::numeric_limits<double>::max()),
              (std::vector<size_t>{0, 0}));
    for (double invalid :
         {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_ANY_THROW(computeHostUsableBlockCounts(4096, strides, types, invalid));
    }
    EXPECT_ANY_THROW(computeHostUsableBlockCounts(4096, {0}, {CacheGroupType::FULL}, 1.0));
    EXPECT_ANY_THROW(computeHostUsableBlockCounts(4096, strides, {}, 1.0));
}

TEST(BlockTreeCacheFactoryUtilityTest, ResolveDiskMountPathUsesLocalRankAndRejectsInvalidShape) {
    EXPECT_EQ(resolveDiskMountPath("/mnt/d0,/mnt/d1,/mnt/d2", 3, 0), "/mnt/d0");
    EXPECT_EQ(resolveDiskMountPath(" /mnt/d0 , /mnt/d1 ", 2, 1), "/mnt/d1");

    EXPECT_ANY_THROW(resolveDiskMountPath("/mnt/d0,/mnt/d1", 3, 0));
    EXPECT_ANY_THROW(resolveDiskMountPath("", 1, 0));
    EXPECT_ANY_THROW(resolveDiskMountPath("/mnt/d0,/mnt/d1", 2, 2));
    EXPECT_ANY_THROW(resolveDiskMountPath("/mnt/d0,/mnt/d1", 2, -1));
}

TEST_F(BlockTreeCacheFactoryTest, SingleTypeBindsExistingTargetGroupAndPool) {
    const auto config    = makeSingleConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    auto       cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);

    ASSERT_EQ(allocator->allCacheGroups().size(), 1u);
    expectTargetGroupsBoundByTag(cache, allocator);
}

TEST_F(BlockTreeCacheFactoryTest, RemoteResolverMapsPoolOrdinalsToNonContiguousLayerMembership) {
    {
        const auto    config    = makeHybridConfig();
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        auto          backend   = std::make_shared<CountingStorageBackend>();
        KVCacheConfig kv_cache_config;
        kv_cache_config.enable_remote_cache = true;
        auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{}, backend);
        ASSERT_NE(cache, nullptr);
        for (const auto& manager : allocator->allCacheGroups()) {
            const auto& group     = config.group(manager->tag());
            const auto& pool      = manager->blockPool();
            const auto  layer_ids = config.backedLayerIdsForGroup(group.tag);
            const auto  blocks    = pool->malloc(1);
            ASSERT_TRUE(blocks.has_value());
            pool->incRef(*blocks);
            for (size_t ordinal = 0; ordinal < layer_ids.size(); ++ordinal) {
                const auto expected = allocator->convertIndexToBuffer(layer_ids[ordinal], group.tag, blocks->front());
                const auto actual   = backend->resolve(static_cast<int>(ordinal), group.tag, blocks->front());
                ASSERT_FALSE(expected.empty());
                ASSERT_FALSE(actual.empty());
                EXPECT_EQ(actual.front().addr, expected.front().addr) << "ordinal=" << ordinal;
                EXPECT_EQ(actual.front().size_bytes, group.kvBlockStrideBytes());
            }
            pool->decRef(*blocks);
        }
    }
}

TEST_F(BlockTreeCacheFactoryTest, HeterogeneousMtpPreservesExactGeometryAcrossCopyHostAndRemoteResolver) {
    const auto config = makeHeterogeneousMtpConfig();
    ASSERT_EQ(config.topology(0).layerIdsForGroup("default"), (std::vector<int>{0}));
    ASSERT_EQ(config.topology(1).layerIdsForGroup("mtp_default"), (std::vector<int>{0}));
    EXPECT_EQ(config.topology(0).groupForLayer(0, "default").kvBlockStrideBytes(), 32u);
    EXPECT_EQ(config.topology(1).groupForLayer(0, "mtp_default").kvBlockStrideBytes(), 64u);
    EXPECT_EQ(config.blockSizeBytesForGroup("default"), 32u);
    EXPECT_EQ(config.blockSizeBytesForGroup("mtp_default"), 64u);

    auto          backend   = std::make_shared<CountingStorageBackend>();
    auto          allocator = initAllocator<CoordinatorCacheManager>(config);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_remote_cache  = true;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{}, backend);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    const auto& group_set = cache->groupSets().front();
    ASSERT_NE(group_set->hostPool(), nullptr);
    EXPECT_TRUE(group_set->usesPhysicalPayloadGeometry());
    EXPECT_EQ(group_set->payloadBytes(), 96u);
    EXPECT_EQ(group_set->hostPool()->payloadBytes(), 96u);

    const std::vector<std::pair<std::string, size_t>> members = {{"default", 32u}, {"mtp_default", 64u}};
    for (const auto& [tag, bytes] : members) {
        const auto resolved = backend->resolve(0, tag, 1);
        ASSERT_EQ(resolved.size(), 1u);
        EXPECT_EQ(resolved.front().size_bytes, bytes);
    }
    EXPECT_EQ(group_set->crcEnabled(), CrcCopyWorkspace::available());
    const auto main_pool = group_set->devicePools().at(0);
    const auto draft_pool = group_set->devicePools().at(1);
    const auto main_block = main_pool->malloc();
    const auto draft_block = draft_pool->malloc();
    const auto host_block = group_set->hostPool()->malloc();
    ASSERT_TRUE(main_block && draft_block && host_block);
    main_pool->incRef(*main_block);
    draft_pool->incRef(*draft_block);
    group_set->hostPool()->incTreeRef(*host_block, BlockTreeRefType::EVICT);
    const std::vector<BlockIdxType> blocks{*main_block, *draft_block};
    const auto metadata = CrcDumpWriter::dumpMetadata(
        TransferDescriptor::deviceToHost(group_set->groupSetId(), blocks, *host_block), *group_set);
    EXPECT_EQ(metadata.at("layout_tile_0_module_layer_id"), "0:0");
    EXPECT_EQ(metadata.at("layout_tile_1_module_layer_id"), "1:0");
    const auto main_address = backend->resolve(0, "default", *main_block).front().addr;
    const auto draft_address = backend->resolve(0, "mtp_default", *draft_block).front().addr;
    writeDevicePattern(main_address, 32, 0x21);
    writeDevicePattern(draft_address, 64, 0x43);
    ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask(
        {TransferDescriptor::deviceToHost(group_set->groupSetId(), blocks, *host_block)})).ok());
    writeDevicePattern(main_address, 32, 0);
    writeDevicePattern(draft_address, 64, 0);
    const auto restore = [&] {
        return cache->executeTransfer(block_transfer_engine_test::makeTransferTask(
            {TransferDescriptor::hostToDevice(group_set->groupSetId(), *host_block, blocks)}));
    };
    if (group_set->crcEnabled()) {
        auto* data = static_cast<uint8_t*>(group_set->hostPool()->blockBuffer(*host_block).addr);
        data[group_set->payloadBytes() - 1] ^= 1;
        EXPECT_EQ(restore().copy_error, CacheCopyError::CRC_MISMATCH);
        data[group_set->payloadBytes() - 1] ^= 1;
    }
    EXPECT_TRUE(restore().ok());
    expectDevicePattern(main_address, 32, 0x21);
    expectDevicePattern(draft_address, 64, 0x43);
    group_set->hostPool()->decTreeRef(*host_block, BlockTreeRefType::EVICT);
    main_pool->decRef(*main_block);
    draft_pool->decRef(*draft_block);
}

TEST_F(BlockTreeCacheFactoryTest, AllocationOnlyStageKeepsDeviceRefsWithoutChargingDraftPayloadOrTierBackings) {
    auto config = makeHeterogeneousMtpConfig();
    config.setTopology(1, config.topology(1).groups(), {});
    auto layout = computeBlockTreeBackingLayout(config, {"default", "mtp_default"}, true, 16);
    EXPECT_EQ(layout.payload_bytes, 32u);
    auto draft_layout = computeBlockTreeBackingLayout(config, {"mtp_default"}, true, 16);
    EXPECT_EQ(draft_layout.payload_bytes, 0u);
    EXPECT_EQ(draft_layout.pool_stride, 0u);
    EXPECT_FALSE(draft_layout.crc_enabled);

    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    auto cache = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    auto group = cache->groupSets().front();
    ASSERT_EQ(group->groupTags(), (std::vector<std::string>{"default", "mtp_default"}));
    ASSERT_EQ(group->devicePools().size(), 2u);
    EXPECT_GT(group->devicePools()[0]->blockSizeBytes(), 0u);
    EXPECT_EQ(group->devicePools()[1]->blockSizeBytes(), 0u);
    const auto& main_pool  = group->devicePools()[0];
    const auto& draft_pool = group->devicePools()[1];
    const auto  main_block = main_pool->malloc();
    const auto  draft_block = draft_pool->malloc();
    ASSERT_TRUE(main_block && draft_block);
    // A live request retains both blocks independently of their tree membership.
    main_pool->incRef(*main_block);
    draft_pool->incRef(*draft_block);
    MultiNodeResource refs{group->groupSetId(), Tier::DEVICE, {{nullptr, {*main_block, *draft_block}}}};
    group->referenceBlocks(refs, BlockTreeRefType::CACHE);
    EXPECT_EQ(draft_pool->treeRefCount(*draft_block), 1u);
    group->unreferenceBlocks(refs, BlockTreeRefType::CACHE);
    EXPECT_EQ(draft_pool->treeRefCount(*draft_block), 0u);
    main_pool->decRef(*main_block);
    draft_pool->decRef(*draft_block);

    auto host_cfg = std::make_shared<HostBlockPoolConfig>();
    host_cfg->pool_type = BlockPoolType::HOST;
    host_cfg->physical_block_count = 4;
    host_cfg->payload_bytes = 0;
    host_cfg->stride_bytes = 16;
    EXPECT_ANY_THROW(HostBlockPool(host_cfg).init());
    host_cfg->allocate_storage = false;
    host_cfg->stride_bytes = 0;
    HostBlockPool host(host_cfg);
    ASSERT_TRUE(host.init());
    EXPECT_EQ(host.freeBlocksNum(), 3u);
    auto host_block = host.malloc();
    ASSERT_TRUE(host_block.has_value());
    EXPECT_EQ(host.blockSizeBytes(), 0u);
    EXPECT_ANY_THROW(host.blockBuffer(*host_block));

    auto disk_cfg = std::make_shared<DiskBlockPoolConfig>();
    disk_cfg->pool_type = BlockPoolType::DISK;
    disk_cfg->physical_block_count = 4;
    disk_cfg->payload_bytes = 0;
    disk_cfg->stride_bytes = 16;
    EXPECT_ANY_THROW(DiskBlockPool(disk_cfg).init());
    disk_cfg->allocate_storage = false;
    disk_cfg->stride_bytes = 0;
    DiskBlockPool disk(disk_cfg);
    ASSERT_TRUE(disk.init());
    EXPECT_EQ(disk.freeBlocksNum(), 3u);
    auto disk_block = disk.malloc();
    ASSERT_TRUE(disk_block.has_value());
    EXPECT_TRUE(disk.filePath().empty());
    EXPECT_EQ(disk.blockSizeBytes(), 0u);
}

TEST_F(BlockTreeCacheFactoryTest, CpMtpClonesSpecsWithoutChangingPhysicalLayout) {
    const auto config    = makeHeterogeneousMtpConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 4));

    auto cache = createBlockTreeCache(config, KVCacheConfig{}, allocator);

    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    const auto& group_set = cache->groupSets().front();
    EXPECT_EQ(group_set->groupTags(), (std::vector<std::string>{"default", "mtp_default"}));
    EXPECT_EQ(group_set->payloadBytes(), 96u);
    EXPECT_EQ(group_set->storageBytes(), 96u);
    const std::vector<std::pair<std::string, size_t>> members = {{"default", 32u}, {"mtp_default", 64u}};
    for (size_t index = 0; index < members.size(); ++index) {
        const auto& [tag, bytes] = members[index];
        SCOPED_TRACE(tag);
        const auto& source   = config.group(tag);
        const auto& adjusted = group_set->group(tag);
        EXPECT_EQ(config.moduleOfTag(tag), index);
        EXPECT_EQ(&source, &config.topology(index).group(tag));
        EXPECT_EQ(config.blockSizeBytesForGroup(tag), bytes);
        EXPECT_EQ(source.cacheKeyTokenStride(), 4u);
        EXPECT_NE(adjusted.spec, source.spec);
        EXPECT_EQ(adjusted.cacheKeyTokenStride(), 8u);
        EXPECT_EQ(adjusted.seqSizePerBlock(), 4u);
        EXPECT_EQ(adjusted.kvBlockStrideBytes(), bytes);
        EXPECT_EQ(source.kvBlockStrideBytes(), bytes);
        EXPECT_EQ(group_set->localLayerIdsForMember(tag), (std::vector<int>{0}));
        EXPECT_EQ(group_set->devicePools()[index], allocator->allCacheGroups()[index]->blockPool());
    }
}

TEST_F(BlockTreeCacheFactoryTest, FixtureStoragePreservesTwoModuleLocalLayerZeroOwnership) {
    const auto config = makeHeterogeneousMtpConfig();
    ASSERT_EQ(config.moduleCount(), 2u);
    ASSERT_EQ(config.topology(0).layerIdsForGroup("default"), (std::vector<int>{0}));
    ASSERT_EQ(config.topology(1).layerIdsForGroup("mtp_default"), (std::vector<int>{0}));

    auto shared_config = std::make_shared<CacheConfig>(config);

    auto default_pool = block_tree_cache_test::makeDevicePool({{32, 0}}, 8, "default_pool");
    auto mtp_pool     = block_tree_cache_test::makeDevicePool({{64, 0}}, 8, "mtp_pool");

    auto group_set =
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{default_pool, mtp_pool}, nullptr, nullptr);
    group_set->initialize(0, shared_config, {"default", "mtp_default"});

    auto                 backend = std::make_shared<CountingStorageBackend>();
    BlockTreeCacheConfig cache_config;
    cache_config.enable_remote_cache = true;
    auto cache = block_tree_cache_test::makeBlockTreeCacheForTest({group_set}, cache_config, backend);
    ASSERT_NE(cache, nullptr);

    const auto& storage_config = backend->cacheConfig();
    EXPECT_EQ(storage_config.moduleCount(), 2u);
    EXPECT_EQ(storage_config.moduleOfTag("default"), 0u);
    EXPECT_EQ(storage_config.moduleOfTag("mtp_default"), 1u);
    EXPECT_EQ(storage_config.topology(0).layerIdsForGroup("default"), (std::vector<int>{0}));
    EXPECT_EQ(storage_config.topology(1).layerIdsForGroup("mtp_default"), (std::vector<int>{0}));

    const auto main_resolved = backend->resolve(0, "default", 1);
    ASSERT_EQ(main_resolved.size(), 1u);
    EXPECT_EQ(main_resolved.front().size_bytes, 32u);
    const auto draft_resolved = backend->resolve(0, "mtp_default", 1);
    ASSERT_EQ(draft_resolved.size(), 1u);
    EXPECT_EQ(draft_resolved.front().size_bytes, 64u);
}

TEST_F(BlockTreeCacheFactoryTest, FixtureStorageRejectsGroupSetsWithMismatchedCacheConfigs) {
    const auto config_a = makeSingleConfig();
    const auto config_b = makeSwaConfig();
    auto       shared_a = std::make_shared<CacheConfig>(config_a);
    auto       shared_b = std::make_shared<CacheConfig>(config_b);

    auto gs_a = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{}, nullptr, nullptr);
    gs_a->initialize(0, shared_a, {"default"});
    auto gs_b = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{}, nullptr, nullptr);
    gs_b->initialize(1, shared_b, {"group0"});

    auto                 backend = std::make_shared<CountingStorageBackend>();
    BlockTreeCacheConfig cache_config;
    cache_config.enable_remote_cache = true;

    EXPECT_ANY_THROW(block_tree_cache_test::makeBlockTreeCacheForTest({gs_a, gs_b}, cache_config, backend));
}

TEST_F(BlockTreeCacheFactoryTest, RemoteBackendResolverDoesNotKeepAttachedCacheAndAllocatorAlive) {
    const auto    config         = makeSingleConfig();
    auto          allocator      = initAllocator<CoordinatorCacheManager>(config);
    auto          shutdown_count = std::make_shared<size_t>(0);
    auto          resolved_count = std::make_shared<size_t>(0);
    auto          backend        = std::make_shared<ShutdownCountingStorageBackend>(shutdown_count, resolved_count);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_remote_cache = true;
    auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{}, backend);
    ASSERT_NE(cache, nullptr);
    allocator->attachBlockTreeCache(cache);

    std::weak_ptr<CoordinatorCacheManager> weak_allocator = allocator;
    std::weak_ptr<BlockTreeCache>          weak_cache     = cache;
    std::weak_ptr<StorageBackend>          weak_backend   = backend;
    cache.reset();
    backend.reset();
    allocator.reset();

    EXPECT_TRUE(weak_allocator.expired());
    EXPECT_TRUE(weak_cache.expired());
    EXPECT_TRUE(weak_backend.expired());
    EXPECT_EQ(*resolved_count, 1u);
    EXPECT_EQ(*shutdown_count, 1u);
}

TEST_F(BlockTreeCacheFactoryTest, RemoteMatchSkipsBackendWhenNoGroupSupportsPrefixReuse) {
    auto                          config = makeSingleConfig();
    std::vector<CacheGroupPolicy> policies;
    for (const auto& group : config.mainTopology().groups()) {
        policies.push_back(group.policy);
    }
    ASSERT_EQ(policies.size(), 1u);
    policies[0].enable_prefix_reuse = false;
    test::setTestGroupPolicies(config, policies);

    auto          allocator = initAllocator<CoordinatorCacheManager>(config);
    auto          backend   = std::make_shared<CountingStorageBackend>();
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_remote_cache = true;
    auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{}, backend);
    ASSERT_NE(cache, nullptr);
    ASSERT_TRUE(cache->groupSets().empty());

    const BlockTreeMatchResult result = cache->match({1, 2});
    EXPECT_EQ(result.async_context, nullptr);
    EXPECT_EQ(backend->matchCalls(), 0u);
}

TEST_F(BlockTreeCacheFactoryTest, DiskCacheAllowsNoPrefixReusableGroups) {
    auto                          config = makeSingleConfig();
    std::vector<CacheGroupPolicy> policies;
    for (const auto& group : config.mainTopology().groups()) {
        policies.push_back(group.policy);
    }
    ASSERT_EQ(policies.size(), 1u);
    policies[0].enable_prefix_reuse = false;
    test::setTestGroupPolicies(config, policies);

    auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_empty_l3");
    KVCacheConfig                            kv_cache_config;
    kv_cache_config.enable_memory_cache    = true;
    kv_cache_config.memory_cache_size_mb   = 1;
    kv_cache_config.enable_disk_cache      = true;
    kv_cache_config.disk_cache_size_mb     = 1;
    kv_cache_config.disk_cache_paths       = disk_dir.path;
    kv_cache_config.disk_cache_buffered_io = true;

    auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{});
    ASSERT_NE(cache, nullptr);
    EXPECT_TRUE(cache->groupSets().empty());
    EXPECT_TRUE(cache->isDiskCacheEnabled());
}

TEST_F(BlockTreeCacheFactoryTest, RemoteMatchReceivesCompleteKeysAndExplicitLocalBoundary) {
    const auto    config    = makeSingleConfig();
    auto          allocator = initAllocator<CoordinatorCacheManager>(config);
    auto          backend   = std::make_shared<CountingStorageBackend>();
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_remote_cache = true;
    auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{}, backend);
    ASSERT_NE(cache, nullptr);
    allocator->attachBlockTreeCache(cache);

    constexpr CacheKeyType local_key      = 700;
    const auto             request_blocks = insertOneKeyThroughAllocator(config, allocator, local_key);
    BlockTreeMatchResult   result         = cache->match({local_key, local_key + 1});
    EXPECT_EQ(result.matched_device_blocks, 1u);
    auto context = std::dynamic_pointer_cast<LoadAsyncContext>(result.async_context);
    ASSERT_NE(context, nullptr);
    size_t matched_blocks = 0;
    context->setMatchCallback([&](LoadAsyncContext& current, size_t matched) {
        matched_blocks = matched;
        return current.commit();
    });
    std::promise<void> callback_done;
    auto               callback_future = callback_done.get_future();
    context->onDone([&callback_done](ErrorInfo) { callback_done.set_value(); });
    context->startBackendMatch();
    callback_future.wait();

    EXPECT_EQ(backend->matchCalls(), 1u);
    EXPECT_EQ(backend->matchKeys(), (CacheKeysType{local_key, local_key + 1}));
    EXPECT_EQ(backend->localMatchedBlocks(), 1u);
    EXPECT_EQ(backend->matchHandleCounts(), (std::vector<size_t>{1, 1}));
    EXPECT_EQ(matched_blocks, 1u);
    EXPECT_TRUE(context->success());

    block_tree_cache_test::releaseRequestRefsForTest(*cache, result.matched_device_resources);
    releaseInsertedRequestBlocks(allocator, request_blocks);
}

TEST_F(BlockTreeCacheFactoryTest, RemoteBackendInitFailureIsFatal) {
    const auto    config    = makeSingleConfig();
    auto          allocator = initAllocator<CoordinatorCacheManager>(config);
    auto          backend   = std::make_shared<FailingInitStorageBackend>();
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_remote_cache = true;

    EXPECT_ANY_THROW(createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{}, backend));
    EXPECT_EQ(backend->initCalls(), 1u);
}

TEST_F(BlockTreeCacheFactoryTest, RemoteBackendIsDroppedWhenRemoteCacheDisabled) {
    const auto    config    = makeSingleConfig();
    auto          allocator = initAllocator<CoordinatorCacheManager>(config);
    auto          backend   = std::make_shared<CountingStorageBackend>();
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_remote_cache = false;

    auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{}, backend);
    ASSERT_NE(cache, nullptr);
    EXPECT_FALSE(cache->isRemoteCacheEnabled());
    EXPECT_EQ(cache->storageBackend(), nullptr);
    EXPECT_EQ(backend->matchCalls(), 0u);

    const BlockTreeMatchResult result = cache->match({1, 2});
    EXPECT_EQ(result.async_context, nullptr);
    EXPECT_EQ(backend->matchCalls(), 0u);
}

TEST_F(BlockTreeCacheFactoryTest, CpSwaWindowUsesCanonicalKeysWithoutChangingPhysicalLayout) {
    auto                          config = makeSwaConfig(16);
    std::vector<CacheGroupPolicy> policies;
    for (const auto& group : config.mainTopology().groups()) {
        policies.push_back(group.policy);
    }
    policies[0].sliding_window_size = 128;
    test::setTestGroupPolicies(config, policies);
    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(0, 2, 16));
    auto cache = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);
    auto swa = std::dynamic_pointer_cast<SWAGroupSet>(cache->groupSets().front());
    ASSERT_NE(swa, nullptr);
    EXPECT_EQ(config.group("group0").seqSizePerBlock(), 16u);
    EXPECT_EQ(config.group("group0").cacheKeyTokenStride(), 16u);
    EXPECT_EQ(swa->seqSizePerBlock(), 32u);
    EXPECT_EQ(swa->computeReuseBlockCount(8), 4u);
    auto             validator = swa->createMatchValidator();
    GroupSetResource hole;
    GroupSetResource present;
    present.device_blocks = {1};
    EXPECT_FALSE(validator->validate(hole));
    EXPECT_FALSE(validator->validate(present));
    EXPECT_FALSE(validator->validate(present));
    EXPECT_FALSE(validator->validate(present));
    EXPECT_TRUE(validator->validate(present));
}

TEST_F(BlockTreeCacheFactoryTest, SwaGroupSetUsesDeclaredPolicyWindow) {
    const auto config = makeSwaConfig();
    ASSERT_EQ(config.group("group0").policy.sliding_window_size, 128);
    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    auto cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);

    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    auto swa_group = std::dynamic_pointer_cast<SWAGroupSet>(cache->groupSets().front());
    ASSERT_NE(swa_group, nullptr);
    EXPECT_EQ(swa_group->groupTags(), tagsFor(config, {0}));
    EXPECT_EQ(swa_group->slidingWindowSize(), 128u);
}

TEST_F(BlockTreeCacheFactoryTest, HybridTypeBindsExistingTargetGroupsByTag) {
    const auto config    = makeHybridConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    auto       cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);

    ASSERT_EQ(allocator->allCacheGroups().size(), 2u);
    expectTargetGroupsBoundByTag(cache, allocator);
}

TEST_F(BlockTreeCacheFactoryTest, HybridPoolBindsIndependentPoolsAndNonContiguousLayerViews) {
    const auto config    = makeHybridConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    auto       cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);

    ASSERT_EQ(allocator->allCacheGroups().size(), 2u);
    ASSERT_NE(allocator->allCacheGroups()[0]->blockPool(), allocator->allCacheGroups()[1]->blockPool());
    expectTargetGroupsBoundByTag(cache, allocator);

    for (const auto& group : allocator->allCacheGroups()) {
        const auto& pool  = group->blockPool();
        const auto  block = pool->malloc(1);
        ASSERT_TRUE(block.has_value());
        ASSERT_EQ(block->size(), 1u);
        pool->incRef(*block);
        const auto layer_ids    = config.backedLayerIdsForGroup(group->tag());
        const int  global_layer = layer_ids.back();
        const int  local_layer  = static_cast<int>(layer_ids.size() - 1);
        const auto via_group    = group->convertIndexToAddr(global_layer, block->front());
        const auto via_backing  = pool->convertIndexToAddr(local_layer, block->front());
        EXPECT_EQ(via_group.kv_addr, via_backing.kv_addr);
        pool->decRef(*block);
    }
}

TEST_F(BlockTreeCacheFactoryTest, PerRankBlockTransferEnginePreservesNonContiguousGlobalLayerProjectionRoundTrip) {
    const auto    config    = makeHybridConfig();
    auto          allocator = initAllocator<CoordinatorCacheManager>(config);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto cache                           = createBlockTreeCache(config, kv_cache_config, allocator);
    ASSERT_NE(cache, nullptr);
    EXPECT_DOUBLE_EQ(cache->config().host_watermark.low_ratio, 0.90);
    EXPECT_DOUBLE_EQ(cache->config().host_watermark.high_ratio, 0.94);

    const auto target_groups = allocator->allCacheGroups();
    ASSERT_EQ(target_groups.size(), 2u);
    const auto& full_group = target_groups[1];
    ASSERT_NE(full_group, nullptr);
    ASSERT_EQ(config.backedLayerIdsForGroup(full_group->tag()), (std::vector<int>{0, 2}));

    const auto group_set_it =
        std::find_if(cache->groupSets().begin(), cache->groupSets().end(), [&config](const GroupSetPtr& group_set) {
            return group_set != nullptr && group_set->groupTags() == tagsFor(config, {1});
        });
    ASSERT_NE(group_set_it, cache->groupSets().end());
    const auto& group_set = *group_set_it;
    ASSERT_NE(group_set->hostPool(), nullptr);
    const auto host_tensor =
        torch::from_blob(group_set->hostPool()->blockBuffer(1).addr, {1}, torch::TensorOptions().dtype(torch::kUInt8));
    EXPECT_TRUE(host_tensor.is_pinned());
    ASSERT_EQ(group_set->devicePools().size(), 1u);

    const auto device_blocks = full_group->blockPool()->malloc(1);
    ASSERT_TRUE(device_blocks.has_value());
    ASSERT_EQ(device_blocks->size(), 1u);
    full_group->blockPool()->incRef(*device_blocks);
    const BlockIdxType device_block      = device_blocks->front();
    const auto         host_block_result = group_set->hostPool()->malloc();
    ASSERT_TRUE(host_block_result.has_value());
    group_set->hostPool()->incTreeRef(*host_block_result, BlockTreeRefType::EVICT);
    const BlockIdxType host_block = *host_block_result;

    const size_t layer_bytes = full_group->config().kvBlockStrideBytes() + full_group->config().kvScaleStrideBytes();
    ASSERT_GT(layer_bytes, 0u);
    writeDevicePattern(full_group->convertIndexToAddr(/*global_layer=*/0, device_block).kv_addr, layer_bytes, 0x31);
    writeDevicePattern(full_group->convertIndexToAddr(/*global_layer=*/2, device_block).kv_addr, layer_bytes, 0x72);

    EXPECT_TRUE(cache
                    ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                        {TransferDescriptor::deviceToHost(group_set->groupSetId(), {device_block}, host_block)}))
                    .ok());
    writeDevicePattern(full_group->convertIndexToAddr(/*global_layer=*/0, device_block).kv_addr, layer_bytes, 0x00);
    writeDevicePattern(full_group->convertIndexToAddr(/*global_layer=*/2, device_block).kv_addr, layer_bytes, 0x00);
    EXPECT_TRUE(cache
                    ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                        {TransferDescriptor::hostToDevice(group_set->groupSetId(), host_block, {device_block})}))
                    .ok());

    expectDevicePattern(full_group->convertIndexToAddr(/*global_layer=*/0, device_block).kv_addr, layer_bytes, 0x31);
    expectDevicePattern(full_group->convertIndexToAddr(/*global_layer=*/2, device_block).kv_addr, layer_bytes, 0x72);

    group_set->hostPool()->decTreeRef(host_block, BlockTreeRefType::EVICT);
    full_group->blockPool()->decRef(*device_blocks);
}

TEST_F(BlockTreeCacheFactoryTest, ReorderedAllocatorGroupsAndPoolsBindByTag) {
    // Each case changes only one source of order; identities must still select the same buffers.
    for (const int reordered_source : {0, 1, 2}) {
        auto config = makeHybridConfig();
        if (reordered_source == 2) {
            auto topology_groups = config.mainTopology().groups();
            std::reverse(topology_groups.begin(), topology_groups.end());
            config.setTopology(0, std::move(topology_groups), config.mainTopology().layers());
        }
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::allCacheGroups();
        ASSERT_EQ(groups.size(), 2u);
        if (reordered_source == 0) {
            std::reverse(groups.begin(), groups.end());
            allocator->overrideGroups(groups);
        } else if (reordered_source == 1) {
            allocator->reversePoolOrder();
        }
        auto          backend = std::make_shared<CountingStorageBackend>();
        KVCacheConfig kv_config;
        kv_config.enable_remote_cache = true;
        auto cache = createBlockTreeCache(config, kv_config, allocator, ParallelismConfig{}, backend);
        expectTargetGroupsBoundByTag(cache, allocator);
        ASSERT_NE(cache, nullptr);
        ASSERT_EQ(cache->groupSets().size(), 2u);
        EXPECT_EQ(cache->groupSets()[0]->groupTags(), tagsFor(config, {0}));
        EXPECT_EQ(cache->groupSets()[1]->groupTags(), tagsFor(config, {1}));
        for (const auto& manager : groups) {
            const auto blocks = manager->blockPool()->malloc(1);
            ASSERT_TRUE(blocks.has_value());
            manager->blockPool()->incRef(*blocks);
            const auto layer_ids = config.backedLayerIdsForGroup(manager->tag());
            for (size_t ordinal = 0; ordinal < layer_ids.size(); ++ordinal) {
                const auto expected = manager->convertIndexToBuffer(layer_ids[ordinal], blocks->front());
                const auto actual   = backend->resolve(static_cast<int>(ordinal), manager->tag(), blocks->front());
                ASSERT_EQ(actual.size(), expected.size());
                for (size_t i = 0; i < actual.size(); ++i) {
                    EXPECT_EQ(actual[i].addr, expected[i].addr);
                    EXPECT_EQ(actual[i].size_bytes, expected[i].size_bytes);
                }
            }
            manager->blockPool()->decRef(*blocks);
        }
    }
}

TEST_F(BlockTreeCacheFactoryTest, FactoryBindingIgnoresAllocatorLocalGroupIds) {
    const auto config    = makeCompatibleFullGroupsConfig();
    auto       allocator = initViewAllocator(config);
    const auto groups    = allocator->CoordinatorCacheManager::allCacheGroups();
    ASSERT_EQ(groups.size(), 2u);
    auto first  = std::make_shared<FullCacheManager>(groups[0]->config(), groups[0]->blockPool(), 1);
    auto second = std::make_shared<FullCacheManager>(groups[1]->config(), groups[1]->blockPool(), 0);
    ASSERT_TRUE(first->init());
    ASSERT_TRUE(second->init());
    allocator->overrideGroups({second, first});
    allocator->reversePoolOrder();

    auto cache = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    const auto& member_pools = cache->groupSets()[0]->devicePools();
    ASSERT_EQ(member_pools.size(), 2u);
    EXPECT_EQ(member_pools[0], groups[0]->blockPool());
    EXPECT_EQ(member_pools[1], groups[1]->blockPool());
    EXPECT_EQ(allocator->blockTreeCache(), nullptr);
}

TEST_F(BlockTreeCacheFactoryTest, DuplicateMissingAndUnknownGroupTagsFailClosed) {
    const auto config = makeHybridConfig();

    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::allCacheGroups();
        allocator->overrideGroups({groups[0], groups[0]});
        expectFactoryRejects(config, allocator);
    }
    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::allCacheGroups();
        allocator->overrideGroups({groups[0]});
        expectFactoryRejects(config, allocator);
    }
    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::allCacheGroups();
        allocator->overrideGroups({groups[0], cloneGroupWithTag(groups[1], "unknown")});
        expectFactoryRejects(config, allocator);
    }
    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::allCacheGroups();
        allocator->overrideGroups({groups[0], cloneGroupWithTag(groups[1], "")});
        expectFactoryRejects(config, allocator);
    }
    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::allCacheGroups();
        allocator->overrideGroups({cloneGroupWithTag(groups[0], groups[1]->tag()), groups[1]});
        expectFactoryRejects(config, allocator);
    }
}

TEST_F(BlockTreeCacheFactoryTest, AllocatorConfigAndDirectPoolMismatchesFailClosed) {
    const auto config = makeHybridConfig();

    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::allCacheGroups();
        ASSERT_EQ(groups.size(), 2u);
        allocator->overrideGroups({groups[0], cloneGroupWithBlockNum(groups[1], groups[1]->config().block_num + 1)});
        expectFactoryRejects(config, allocator);
    }
    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::allCacheGroups();
        ASSERT_EQ(groups.size(), 2u);
        allocator->overrideGroups({groups[0], cloneGroupWithPool(groups[1], groups[0]->blockPool())});
        expectFactoryRejects(config, allocator);
    }
}

TEST_F(BlockTreeCacheFactoryTest, PrefixReuseDisabledGroupStaysAllocatorOwnedButIsExcludedFromTree) {
    const auto config    = makeHybridConfig(/*disable_linear_reuse=*/true);
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    auto       cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);

    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(allocator->allCacheGroups().size(), 2u);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    EXPECT_EQ(cache->groupSets()[0]->groupTags(), tagsFor(config, {1}));
}

TEST_F(BlockTreeCacheFactoryTest, SparseMlaIndexerPoolsShareAtomicReuseAndPackedTransfer) {
    const auto config       = makeSparseMlaIndexerConfig();
    auto       allocator    = initAllocator<CoordinatorCacheManager>(config);
    const auto cache_groups = allocator->allCacheGroups();
    ASSERT_EQ(cache_groups.size(), 2u);
    ASSERT_EQ(allocator->allGroupBlockPools().size(), 2u);
    EXPECT_NE(allocator->allGroupBlockPools()[0], allocator->allGroupBlockPools()[1]);
    EXPECT_EQ(allocator->blockTreeCache(), nullptr);

    auto          backend = std::make_shared<CountingStorageBackend>();
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_remote_cache  = true;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 4;
    auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{}, backend);

    ASSERT_NE(cache, nullptr);
    EXPECT_EQ(allocator->blockTreeCache(), nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    EXPECT_EQ(cache->groupSets()[0]->groupTags(), (std::vector<std::string>{"default", "indexer_kv"}));
    ASSERT_EQ(cache->groupSets()[0]->devicePools().size(), 2u);
    EXPECT_EQ(cache->groupSets()[0]->devicePools()[0], allocator->allGroupBlockPools()[0]);
    EXPECT_EQ(cache->groupSets()[0]->devicePools()[1], allocator->allGroupBlockPools()[1]);
    EXPECT_NE(cache->tree()->reusableGroupLocation("default"), nullptr);
    EXPECT_NE(cache->tree()->reusableGroupLocation("indexer_kv"), nullptr);

    auto match   = cache->match({701});
    auto context = std::dynamic_pointer_cast<LoadAsyncContext>(match.async_context);
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->backendHandles().size(), 1u);
    ASSERT_EQ(context->backendHandles()[0].size(), 2u);
    EXPECT_EQ(context->backendHandles()[0][0].tag, "default");
    EXPECT_EQ(context->backendHandles()[0][1].tag, "indexer_kv");

    const GroupSetPtr& group_set = cache->groupSets()[0];
    ASSERT_NE(group_set->hostPool(), nullptr);
    EXPECT_EQ(group_set->hostPool()->payloadBytes(), group_set->payloadBytes());
    auto device_blocks = block_tree_cache_test::allocateDeviceBlocksForTest(*group_set, 1);
    ASSERT_EQ(device_blocks.size(), 1u);
    ASSERT_EQ(device_blocks[0].size(), 2u);
    const auto host_block = group_set->hostPool()->malloc();
    ASSERT_TRUE(host_block.has_value());
    group_set->hostPool()->incTreeRef(*host_block, BlockTreeRefType::EVICT);

    for (size_t member = 0; member < cache_groups.size(); ++member) {
        const auto&  cache_group = cache_groups[member];
        const size_t layer_bytes =
            cache_group->config().kvBlockStrideBytes() + cache_group->config().kvScaleStrideBytes();
        const auto layer_ids = config.backedLayerIdsForGroup(cache_group->tag());
        for (size_t local_layer = 0; local_layer < layer_ids.size(); ++local_layer) {
            const int     global_layer = layer_ids[local_layer];
            const uint8_t pattern      = static_cast<uint8_t>(0x21 + member * 0x20 + local_layer);
            writeDevicePattern(
                cache_group->convertIndexToAddr(global_layer, device_blocks[0][member]).kv_addr, layer_bytes, pattern);
        }
    }
    EXPECT_TRUE(cache
                    ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                        {TransferDescriptor::deviceToHost(group_set->groupSetId(), device_blocks[0], *host_block)}))
                    .ok());
    for (size_t member = 0; member < cache_groups.size(); ++member) {
        const auto&  cache_group = cache_groups[member];
        const size_t layer_bytes =
            cache_group->config().kvBlockStrideBytes() + cache_group->config().kvScaleStrideBytes();
        for (int global_layer : config.backedLayerIdsForGroup(cache_group->tag())) {
            writeDevicePattern(
                cache_group->convertIndexToAddr(global_layer, device_blocks[0][member]).kv_addr, layer_bytes, 0);
        }
    }
    EXPECT_TRUE(cache
                    ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                        {TransferDescriptor::hostToDevice(group_set->groupSetId(), *host_block, device_blocks[0])}))
                    .ok());
    for (size_t member = 0; member < cache_groups.size(); ++member) {
        const auto&  cache_group = cache_groups[member];
        const size_t layer_bytes =
            cache_group->config().kvBlockStrideBytes() + cache_group->config().kvScaleStrideBytes();
        const auto layer_ids = config.backedLayerIdsForGroup(cache_group->tag());
        for (size_t local_layer = 0; local_layer < layer_ids.size(); ++local_layer) {
            const int     global_layer = layer_ids[local_layer];
            const uint8_t pattern      = static_cast<uint8_t>(0x21 + member * 0x20 + local_layer);
            expectDevicePattern(
                cache_group->convertIndexToAddr(global_layer, device_blocks[0][member]).kv_addr, layer_bytes, pattern);
        }
    }
    block_tree_cache_test::unreferenceDeviceBlocksForTest(*group_set, device_blocks);
    group_set->hostPool()->decTreeRef(*host_block, BlockTreeRefType::EVICT);

    allocator->attachBlockTreeCache(cache);
    EXPECT_EQ(allocator->blockTreeCache(), cache);
}

TEST_F(BlockTreeCacheFactoryTest, PartialPPGroupTransfersOnlyItsLocalMember) {
    auto config = makeTierRatioConfig();
    config.setTopology(0, config.mainTopology().groups(), {{0, {"group2"}}});
    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    for (const bool crc : {false, true}) {
        SCOPED_TRACE(crc);
        KVCacheConfig options;
        options.enable_memory_cache = true;
        options.memory_cache_size_mb = 1;
        options.enable_crc = crc;
        auto layout = planBlockTreeCacheLayout(config, options);
        ASSERT_NE(layout, nullptr);
        ASSERT_EQ(layout->sizing.group_sets.size(), 1u);
        layout->block_nums.emplace();
        layout->block_nums->host = {{CacheGroupType::FULL, 5}, {CacheGroupType::SWA, 7}};
        auto cache = createBlockTreeCache(config, options, allocator, {}, nullptr, nullptr, nullptr, layout);
        ASSERT_NE(cache, nullptr);
        ASSERT_EQ(cache->groupSets().size(), 2u);
        const auto& full = cache->groupSets()[0];
        const auto& swa  = cache->groupSets()[1];
        ASSERT_EQ(full->groupTags(), (std::vector<std::string>{"group0", "group2"}));
        EXPECT_EQ(full->payloadBytes(), config.blockSizeBytesForGroup("group2"));
        EXPECT_EQ(full->crcEnabled(), crc && CrcCopyWorkspace::available());
        EXPECT_EQ(swa->payloadBytes(), 0u);
        EXPECT_FALSE(swa->crcEnabled());
        EXPECT_FALSE(swa->hostPool()->config().allocate_storage);
        EXPECT_EQ(swa->hostPool()->totalBlocksNum(), 6u);

        auto blocks = block_tree_cache_test::allocateDeviceBlocksForTest(*full, 1);
        ASSERT_EQ(blocks.size(), 1u);
        ASSERT_EQ(blocks.front().size(), 2u);
        const auto host = block_tree_cache_test::allocateBlockForTest(*full, Tier::HOST, BlockTreeRefType::EVICT);
        ASSERT_NE(host, NULL_BLOCK_IDX);
        auto* addr = full->devicePools()[1]->convertIndexToAddr(0, blocks.front()[1]).kv_addr;
        writeDevicePattern(addr, full->payloadBytes(), 0x35);
        ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask(
            {TransferDescriptor::deviceToHost(full->groupSetId(), blocks.front(), host)})).ok());
        writeDevicePattern(addr, full->payloadBytes(), 0);
        ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask(
            {TransferDescriptor::hostToDevice(full->groupSetId(), host, blocks.front())})).ok());
        expectDevicePattern(addr, full->payloadBytes(), 0x35);
        full->hostPool()->decTreeRef(host, BlockTreeRefType::EVICT);
        block_tree_cache_test::unreferenceDeviceBlocksForTest(*full, blocks);
    }
}

TEST_F(BlockTreeCacheFactoryTest, SameTypeGroupsWithDifferentPhysicalLayoutsAggregate) {
    const CacheConfig                        config    = makePhysicallyDifferentFullGroupsConfig();
    std::shared_ptr<CoordinatorCacheManager> allocator = initAllocator<CoordinatorCacheManager>(config);
    BlockTreeCachePtr                        cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);

    ASSERT_NE(cache, nullptr);
    EXPECT_NE(config.group("group0").block_num, config.group("group1").block_num);
    EXPECT_NE(config.group("group0").kvBlockStrideBytes(), config.group("group1").kvBlockStrideBytes());
    EXPECT_NE(config.group("group0").policy.cp_slice, config.group("group1").policy.cp_slice);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    EXPECT_EQ(cache->groupSets()[0]->groupTags(), tagsFor(config, {0, 1}));
    ASSERT_EQ(cache->groupSets()[0]->devicePools().size(), 2u);
    EXPECT_NE(cache->groupSets()[0]->devicePools()[0], cache->groupSets()[0]->devicePools()[1]);
}

TEST_F(BlockTreeCacheFactoryTest, SameTypeGroupsWithDifferentLogicalBlockSizesAreRejected) {
    const CacheConfig                        config    = makeLogicallyIncompatibleFullGroupsConfig();
    std::shared_ptr<CoordinatorCacheManager> allocator = initAllocator<CoordinatorCacheManager>(config);

    expectFactoryRejects(config, allocator);
}

TEST_F(BlockTreeCacheFactoryTest, CompatibleGroupsAggregate) {
    const auto    config    = makeCompatibleFullGroupsConfig();
    auto          allocator = initAllocator<CoordinatorCacheManager>(config);
    KVCacheConfig kv_cache_config;
    auto          cache = createBlockTreeCache(config, kv_cache_config, allocator);

    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    EXPECT_EQ(cache->groupSets()[0]->groupTags(), tagsFor(config, {0, 1}));
    ASSERT_EQ(cache->groupSets()[0]->devicePools().size(), 2u);
}

TEST_F(BlockTreeCacheFactoryTest, ProductionEvictionConfigurationPropagatesToBlockTreeCache) {
    const auto config    = makeSingleConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);

    KVCacheConfig kv_cache_config;
    kv_cache_config.device_eviction_policy = "FIFO";
    kv_cache_config.memory_eviction_policy = "lfu";
    kv_cache_config.disk_eviction_policy   = "LrU";

    auto cache = createBlockTreeCache(config, kv_cache_config, allocator);
    ASSERT_NE(cache, nullptr);
    EXPECT_EQ(cache->config().device_eviction_policy, EvictionPolicy::FIFO);
    EXPECT_EQ(cache->config().host_eviction_policy, EvictionPolicy::LFU);
    EXPECT_EQ(cache->config().disk_eviction_policy, EvictionPolicy::LRU);
}

TEST_F(BlockTreeCacheFactoryTest, UnsupportedProductionEvictionPolicyFailsClosed) {
    using PolicyField = std::string                        KVCacheConfig::*;
    const std::vector<std::pair<const char*, PolicyField>> policy_fields = {
        {"device", &KVCacheConfig::device_eviction_policy},
        {"host", &KVCacheConfig::memory_eviction_policy},
        {"disk", &KVCacheConfig::disk_eviction_policy},
    };

    const auto config = makeSingleConfig();
    for (const auto& [tier, policy_field] : policy_fields) {
        SCOPED_TRACE(tier);
        auto              allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig     kv_cache_config;
        BlockTreeCachePtr cache;
        kv_cache_config.*policy_field = "clock";
        EXPECT_NO_THROW(cache = createBlockTreeCache(config, kv_cache_config, allocator));
        EXPECT_EQ(cache, nullptr);
        EXPECT_EQ(allocator->blockTreeCache(), nullptr);
    }
}

TEST_F(BlockTreeCacheFactoryTest, CompatibleSwaGroupsAggregateWhenPolicyWindowsMatch) {
    const CacheConfig                        config    = makeCompatibleSwaGroupsConfig(/*second_window=*/128,
                                                             /*second_active_tail_blocks=*/2,
                                                             CpBlockMappingMode::COMPACT_LAST_RANK);
    std::shared_ptr<CoordinatorCacheManager> allocator = initAllocator<CoordinatorCacheManager>(config);
    BlockTreeCachePtr                        cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);

    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    EXPECT_EQ(cache->groupSets().front()->groupTags(), tagsFor(config, {0, 1}));
}

TEST_F(BlockTreeCacheFactoryTest, SwaGroupsWithDifferentPolicyWindowsAreRejected) {
    const CacheConfig                        config    = makeCompatibleSwaGroupsConfig(/*second_window=*/64,
                                                             /*second_active_tail_blocks=*/2,
                                                             CpBlockMappingMode::COMPACT_LAST_RANK);
    std::shared_ptr<CoordinatorCacheManager> allocator = initAllocator<CoordinatorCacheManager>(config);

    expectFactoryRejects(config, allocator);
}

TEST_F(BlockTreeCacheFactoryTest, SwaGroupsWithDifferentActiveTailBlocksAreRejected) {
    const CacheConfig                        config    = makeCompatibleSwaGroupsConfig(/*second_window=*/128,
                                                             /*second_active_tail_blocks=*/1,
                                                             CpBlockMappingMode::COMPACT_LAST_RANK);
    std::shared_ptr<CoordinatorCacheManager> allocator = initAllocator<CoordinatorCacheManager>(config);

    expectFactoryRejects(config, allocator);
}

TEST_F(BlockTreeCacheFactoryTest, SameTypeGroupsWithDifferentCpMappingsAreRejected) {
    const CacheConfig                        config    = makeCompatibleSwaGroupsConfig(/*second_window=*/128,
                                                             /*second_active_tail_blocks=*/2,
                                                             CpBlockMappingMode::NONE);
    std::shared_ptr<CoordinatorCacheManager> allocator = initAllocator<CoordinatorCacheManager>(config);

    expectFactoryRejects(config, allocator);
}

TEST_F(BlockTreeCacheFactoryTest, CompatibleLinearGroupsAggregateWhenActiveTailBlocksMatch) {
    const CacheConfig                        config = makeCompatibleLinearGroupsConfig(/*second_active_tail_blocks=*/1);
    std::shared_ptr<CoordinatorCacheManager> allocator = initAllocator<CoordinatorCacheManager>(config);
    BlockTreeCachePtr                        cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);

    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    EXPECT_EQ(cache->groupSets().front()->groupTags(), tagsFor(config, {0, 1}));
}

TEST_F(BlockTreeCacheFactoryTest, LinearGroupsWithDifferentActiveTailBlocksAreRejected) {
    const CacheConfig                        config = makeCompatibleLinearGroupsConfig(/*second_active_tail_blocks=*/2);
    std::shared_ptr<CoordinatorCacheManager> allocator = initAllocator<CoordinatorCacheManager>(config);

    expectFactoryRejects(config, allocator);
}

TEST_F(BlockTreeCacheFactoryTest, CompatibleInsertPacksOneGroupSetResourceInGroupIdOrder) {
    const auto config    = makeCompatibleFullGroupsConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    auto       cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);
    allocator->attachBlockTreeCache(cache);

    ASSERT_EQ(cache->groupSets().size(), 1u);
    EXPECT_EQ(cache->groupSets()[0]->groupTags(), tagsFor(config, {0, 1}));
    const auto blocks = insertOneKeyThroughAllocator(config, allocator, /*key=*/700);

    auto match = cache->match(CacheKeysType{700});
    ASSERT_EQ(match.matched_device_blocks, 1u);
    ASSERT_EQ(cache->matchedBlocksForGroup(config.mainTopology().groupTags().at(0), match.matched_device_resources),
              (BlockIndicesType{blocks[0]}));
    ASSERT_EQ(cache->matchedBlocksForGroup(config.mainTopology().groupTags().at(1), match.matched_device_resources),
              (BlockIndicesType{blocks[1]}));
    block_tree_cache_test::releaseRequestRefsForTest(*cache, match.matched_device_resources);

    releaseInsertedRequestBlocks(allocator, blocks);
}

TEST_F(BlockTreeCacheFactoryTest, BlockTreeCacheCanOnlyBeAttachedOnce) {
    const auto config    = makeSingleConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    auto       cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);

    EXPECT_THROW(allocator->attachBlockTreeCache(nullptr), std::runtime_error);
    allocator->attachBlockTreeCache(cache);
    EXPECT_EQ(allocator->blockTreeCache(), cache);
    EXPECT_THROW(allocator->attachBlockTreeCache(cache), std::runtime_error);
}

TEST_F(BlockTreeCacheFactoryTest, SurvivingGroupCallbackKeepsBlockTreeCacheAliveWithoutAllocator) {
    const auto config    = makeSingleConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    auto       cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);
    allocator->attachBlockTreeCache(cache);

    SingleTypeCacheManagerPtr group = allocator->allCacheGroups().front();
    ASSERT_NE(group, nullptr);
    const DeviceBlockPoolPtr pool        = group->blockPool();
    const size_t             free_blocks = pool->freeBlocksNum();
    auto                     allocated   = pool->malloc(free_blocks);
    ASSERT_TRUE(allocated.has_value());
    pool->incRef(*allocated);

    std::weak_ptr<BlockTreeCache> cache_lifetime = cache;
    allocator.reset();
    cache.reset();

    EXPECT_FALSE(cache_lifetime.expired());
    EXPECT_FALSE(group->ensureFreeBlocks(1));

    pool->decRef(*allocated);
    group.reset();
    EXPECT_TRUE(cache_lifetime.expired());
}

TEST_F(BlockTreeCacheFactoryTest, MiddleDisabledGroupIsExcludedWithoutShiftingReusableGroupIds) {
    const auto config    = makeReusableGroupsAroundDisabledConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    auto       cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);
    allocator->attachBlockTreeCache(cache);

    ASSERT_EQ(cache->groupSets().size(), 1u);
    EXPECT_EQ(cache->groupSets()[0]->groupTags(), tagsFor(config, {0, 2}));

    const auto blocks = insertOneKeyThroughAllocator(config, allocator, /*key=*/701);
    auto       match  = cache->match(CacheKeysType{701});
    ASSERT_EQ(match.matched_device_blocks, 1u);
    EXPECT_TRUE(
        cache->matchedBlocksForGroup(config.mainTopology().groupTags().at(1), match.matched_device_resources).empty());
    for (const size_t group_id : {0u, 2u}) {
        ASSERT_EQ(cache->matchedBlocksForGroup(config.mainTopology().groupTags().at(group_id),
                                               match.matched_device_resources),
                  (BlockIndicesType{blocks[group_id]}));
    }
    block_tree_cache_test::releaseRequestRefsForTest(*cache, match.matched_device_resources);

    releaseInsertedRequestBlocks(allocator, blocks);
}

TEST_F(BlockTreeCacheFactoryTest, IndependentPoolsWatermarkTracksEachGroupSet) {
    const auto config    = makeIndependentWatermarkConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);

    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto cache                           = createBlockTreeCache(config, kv_cache_config, allocator);
    ASSERT_NE(cache, nullptr);
    allocator->attachBlockTreeCache(cache);

    const auto allocator_groups = allocator->allCacheGroups();
    ASSERT_EQ(allocator_groups.size(), 2u);
    ASSERT_NE(allocator_groups[0]->blockPool().get(), allocator_groups[1]->blockPool().get());
    auto backing = allocator_groups[0]->blockPool();
    ASSERT_EQ(backing->totalBlocksNum(), 7u);

    ASSERT_EQ(cache->groupSets().size(), 2u);
    ASSERT_EQ(cache->groupSets()[0]->devicePools()[0].get(), backing.get());
    ASSERT_EQ(cache->groupSets()[1]->devicePools()[0], allocator_groups[1]->blockPool());

    auto scripted_copy = std::make_shared<block_tree_cache_test::ScriptedPerRankBlockTransferEngine>(
        cache->groupSets(), true, cache->isDiskCacheEnabled());
    block_tree_cache_test::BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, scripted_copy);
    block_tree_cache_test::BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache, Tier::DEVICE, 0.6);

    std::vector<std::vector<BlockIdxType>> request_blocks;
    for (CacheKeyType key : {800, 801, 802, 803, 804, 805}) {
        request_blocks.push_back(insertOneKeyThroughAllocator(config, allocator, key));
    }
    ASSERT_EQ(backing->freeBlocksNum(), 1u);
    for (const auto& blocks : request_blocks) {
        releaseInsertedRequestBlocks(allocator, blocks);
    }

    block_tree_cache_test::BlockTreeCacheTestPeer::runMaintenanceForTest(*cache);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);

    // Each independent pool releases two cached blocks to reach its own low watermark.
    EXPECT_EQ(scripted_copy->submittedDescriptorCount(), 4u);
    EXPECT_EQ(backing->freeBlocksNum(), 3u);
    EXPECT_LT(backing->freeBlocksNum(), backing->totalBlocksNum());
    const auto descriptors = scripted_copy->descriptors();
    ASSERT_EQ(descriptors.size(), 4u);
    for (const auto& descriptor : descriptors) {
        ASSERT_EQ(descriptor.source_tier, Tier::DEVICE);
        ASSERT_EQ(descriptor.target_tier, Tier::HOST);
        ASSERT_EQ(descriptor.source_blocks.size(), 1u);
    }

    block_tree_cache_test::BlockTreeCacheTestPeer::dropBlocksForTest(*cache, /*num_blocks=*/100, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::dropBlocksForTest(*cache, /*num_blocks=*/100, Tier::HOST);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
}

TEST_F(BlockTreeCacheFactoryTest, FailedWatermarkPlanStopsThisPassAndRecomputesOnNextTrigger) {
    const auto config    = makeSingleConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);

    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto cache                           = createBlockTreeCache(config, kv_cache_config, allocator);
    ASSERT_NE(cache, nullptr);
    allocator->attachBlockTreeCache(cache);

    auto scripted_copy = std::make_shared<block_tree_cache_test::ScriptedPerRankBlockTransferEngine>(
        cache->groupSets(), true, cache->isDiskCacheEnabled());
    block_tree_cache_test::BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, scripted_copy);
    scripted_copy->enqueue(/*success=*/false);

    auto       backing = allocator->allCacheGroups().front()->blockPool();
    const auto blocks  = insertOneKeyThroughAllocator(config, allocator, /*key=*/810);
    ASSERT_EQ(backing->freeBlocksNum(), 6u);
    block_tree_cache_test::BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache, Tier::DEVICE, 0.01);
    releaseInsertedRequestBlocks(allocator, blocks);
    block_tree_cache_test::BlockTreeCacheTestPeer::runMaintenanceForTest(*cache);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);

    // The failed accepted async plan is not recursively retried in the same
    // maintenance pass; rollback leaves the physical deficit intact.
    EXPECT_EQ(scripted_copy->submittedDescriptorCount(), 1u);
    EXPECT_EQ(backing->freeBlocksNum(), 6u);

    scripted_copy->clear();
    block_tree_cache_test::BlockTreeCacheTestPeer::runMaintenanceForTest(*cache);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_EQ(scripted_copy->submittedDescriptorCount(), 1u);
    EXPECT_EQ(backing->freeBlocksNum(), 7u);

    block_tree_cache_test::BlockTreeCacheTestPeer::dropBlocksForTest(*cache, /*num_blocks=*/100, Tier::HOST);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
}

TEST_F(BlockTreeCacheFactoryTest, DeviceWatermarkKeepsCacheBelowHighThreshold) {
    const auto config    = makeSingleConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);

    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto cache                           = createBlockTreeCache(config, kv_cache_config, allocator);
    ASSERT_NE(cache, nullptr);
    allocator->attachBlockTreeCache(cache);

    auto scripted_copy = std::make_shared<block_tree_cache_test::ScriptedPerRankBlockTransferEngine>(
        cache->groupSets(), true, cache->isDiskCacheEnabled());
    block_tree_cache_test::BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, scripted_copy);

    const auto blocks  = insertOneKeyThroughAllocator(config, allocator, /*key=*/811);
    auto       backing = allocator->allCacheGroups().front()->blockPool();
    ASSERT_EQ(backing->freeBlocksNum(), 6u);
    releaseInsertedRequestBlocks(allocator, blocks);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);

    EXPECT_EQ(scripted_copy->submittedDescriptorCount(), 0u);
    EXPECT_EQ(backing->freeBlocksNum(), 6u);
}

TEST_F(BlockTreeCacheFactoryTest, PhysicallyDifferentGroupsShareGroupSetResource) {
    const CacheConfig                        config    = makePhysicallyDifferentFullGroupsConfig();
    std::shared_ptr<CoordinatorCacheManager> allocator = initAllocator<CoordinatorCacheManager>(config);
    BlockTreeCachePtr                        cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);
    allocator->attachBlockTreeCache(cache);

    ASSERT_EQ(cache->groupSets().size(), 1u);
    ASSERT_EQ(cache->groupSets()[0]->devicePools().size(), 2u);
    const std::vector<BlockIdxType> blocks = insertOneKeyThroughAllocator(config, allocator, /*key=*/702);
    BlockTreeMatchResult            match  = cache->match(CacheKeysType{702});
    ASSERT_EQ(match.matched_device_blocks, 1u);
    EXPECT_EQ(cache->matchedBlocksForGroup(config.mainTopology().groupTags().at(0), match.matched_device_resources),
              (BlockIndicesType{blocks[0]}));
    EXPECT_EQ(cache->matchedBlocksForGroup(config.mainTopology().groupTags().at(1), match.matched_device_resources),
              (BlockIndicesType{blocks[1]}));
    // Each block has one request holder, one tree holder, and one match holder.
    EXPECT_EQ(cache->groupSets()[0]->devicePools()[0]->refCount(blocks[0]), 3u);
    EXPECT_EQ(cache->groupSets()[0]->devicePools()[1]->refCount(blocks[1]), 3u);
    block_tree_cache_test::releaseRequestRefsForTest(*cache, match.matched_device_resources);
    // Releasing the match leaves the request and tree holders alive.
    EXPECT_EQ(cache->groupSets()[0]->devicePools()[0]->refCount(blocks[0]), 2u);
    EXPECT_EQ(cache->groupSets()[0]->devicePools()[1]->refCount(blocks[1]), 2u);

    releaseInsertedRequestBlocks(allocator, blocks);
}

TEST_F(BlockTreeCacheFactoryTest, ReinsertRefillsOnlyEmptyIdleGroupSetResource) {
    const CacheConfig config    = makeHybridConfig();
    auto              allocator = initAllocator<CoordinatorCacheManager>(config);
    KVCacheConfig     kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    auto cache                           = createBlockTreeCache(config, kv_cache_config, allocator);
    ASSERT_NE(cache, nullptr);
    allocator->attachBlockTreeCache(cache);

    ASSERT_EQ(cache->groupSets().size(), 2u);
    const auto& group_set_a = cache->groupSets()[0];
    const auto& group_set_b = cache->groupSets()[1];
    ASSERT_EQ(group_set_a->groupTags(), tagsFor(config, {0}));
    ASSERT_EQ(group_set_b->groupTags(), tagsFor(config, {1}));
    ASSERT_EQ(group_set_a->devicePools().size(), 1u);
    ASSERT_EQ(group_set_b->devicePools().size(), 1u);
    ASSERT_NE(group_set_a->hostPool(), nullptr);

    const auto original_blocks = insertOneKeyThroughAllocator(config, allocator, /*key=*/703);
    ASSERT_EQ(original_blocks.size(), 2u);
    releaseInsertedRequestBlocks(allocator, original_blocks);

    auto find = cache->tree()->findNode(CacheKeysType{703});
    ASSERT_EQ(find.size(), 1u);
    TreeNode* node = find.back();
    ASSERT_EQ(node->group_set_resources.size(), 2u);
    auto clear_group_set_a = [&](BlockIdxType block) {
        const MultiNodeResource device_resource{0, Tier::DEVICE, {{node, {block}}}};
        node->group_set_resources[0].evictFromTier(Tier::DEVICE);
        group_set_a->unreferenceBlocks(device_resource, BlockTreeRefType::CACHE);
    };

    const int    b_layer = config.mainTopology().layerIdsForGroup("group1").front();
    const size_t b_bytes = config.group("group1").kvBlockStrideBytes() + config.group("group1").kvScaleStrideBytes();
    ASSERT_GT(b_bytes, 0u);
    writeDevicePattern(
        allocator->allCacheGroups()[1]->convertIndexToAddr(b_layer, original_blocks[1]).kv_addr, b_bytes, 0x5a);

    // Simulate a partial resource left by an interrupted workflow. Leaf eviction
    // now cascades to every group set and cannot create this state by itself.
    clear_group_set_a(original_blocks[0]);
    ASSERT_TRUE(node->group_set_resources[0].is_empty());
    ASSERT_EQ(node->group_set_resources[1].device_blocks, (BlockIndicesType{original_blocks[1]}));
    const size_t b_ref_before  = group_set_b->devicePools()[0]->refCount(original_blocks[1]);
    const auto   b_meta_before = node->group_set_resources[1].candidate_meta;
    const auto   before_refill = cache->getKeySnapshot();

    const auto refill_a = allocator->allCacheGroups()[0]->blockPool()->malloc(1);
    ASSERT_TRUE(refill_a.has_value());
    ASSERT_EQ(refill_a->size(), 1u);
    allocator->allCacheGroups()[0]->blockPool()->incRef(*refill_a);
    GroupSetResource incoming_a;
    incoming_a.device_blocks = {refill_a->front()};
    GroupSetResource incoming_b;
    incoming_b.device_blocks = {original_blocks[1]};
    const std::vector<std::vector<GroupSetResource>> refill_resources{{incoming_a, incoming_b}};
    cache->insert(CacheKeysType{703}, refill_resources, Tier::DEVICE);

    const auto after_refill = cache->getKeySnapshot();
    EXPECT_EQ(after_refill.version, before_refill.version);
    EXPECT_EQ(after_refill.keys, before_refill.keys);
    ASSERT_EQ(node->group_set_resources[0].device_blocks, (BlockIndicesType{refill_a->front()}));
    EXPECT_EQ(group_set_a->devicePools()[0]->refCount(refill_a->front()), 2u);
    EXPECT_EQ(node->group_set_resources[1].device_blocks, (BlockIndicesType{original_blocks[1]}));
    EXPECT_EQ(group_set_b->devicePools()[0]->refCount(original_blocks[1]), b_ref_before);
    EXPECT_EQ(node->group_set_resources[1].candidate_meta.last_access_seq, b_meta_before.last_access_seq);
    EXPECT_EQ(node->group_set_resources[1].candidate_meta.admission_seq, b_meta_before.admission_seq);
    EXPECT_EQ(node->group_set_resources[1].candidate_meta.hit_count, b_meta_before.hit_count);
    expectDevicePattern(
        allocator->allCacheGroups()[1]->convertIndexToAddr(b_layer, original_blocks[1]).kv_addr, b_bytes, 0x5a);

    EXPECT_EQ(cache->getStats().device_heap_total_size, 2u);
    block_tree_cache_test::releaseDeviceBlocks(*cache, allocator->allCacheGroups()[0]->blockPool(), *refill_a);
    EXPECT_EQ(cache->getStats().device_heap_total_size, 2u);

    const size_t a_ref_before_duplicate = group_set_a->devicePools()[0]->refCount(refill_a->front());
    const auto   before_duplicate       = cache->getKeySnapshot();
    cache->insert(CacheKeysType{703}, refill_resources, Tier::DEVICE);
    const auto after_duplicate = cache->getKeySnapshot();
    EXPECT_EQ(after_duplicate.version, before_duplicate.version);
    EXPECT_EQ(group_set_a->devicePools()[0]->refCount(refill_a->front()), a_ref_before_duplicate);
    EXPECT_EQ(group_set_b->devicePools()[0]->refCount(original_blocks[1]), b_ref_before);
    EXPECT_EQ(cache->getStats().device_heap_total_size, 2u);

    const auto nonempty_replacement = allocator->allCacheGroups()[0]->blockPool()->malloc(1);
    ASSERT_TRUE(nonempty_replacement.has_value());
    ASSERT_EQ(nonempty_replacement->size(), 1u);
    allocator->allCacheGroups()[0]->blockPool()->incRef(*nonempty_replacement);
    GroupSetResource nonempty_incoming_a;
    nonempty_incoming_a.device_blocks = {nonempty_replacement->front()};
    const auto before_nonempty        = cache->getKeySnapshot();
    cache->insert(CacheKeysType{703}, {{nonempty_incoming_a, incoming_b}}, Tier::DEVICE);
    EXPECT_EQ(cache->getKeySnapshot().version, before_nonempty.version);
    EXPECT_EQ(node->group_set_resources[0].device_blocks, (BlockIndicesType{refill_a->front()}));
    EXPECT_EQ(group_set_a->devicePools()[0]->refCount(refill_a->front()), a_ref_before_duplicate);
    allocator->allCacheGroups()[0]->blockPool()->decRef(*nonempty_replacement);

    clear_group_set_a(refill_a->front());
    ASSERT_TRUE(node->group_set_resources[0].is_empty());

    const BlockIdxType host_a =
        block_tree_cache_test::allocateBlockForTest(*group_set_a, Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_NE(host_a, NULL_BLOCK_IDX);
    node->group_set_resources[0].host_block = host_a;
    const auto host_replacement             = allocator->allCacheGroups()[0]->blockPool()->malloc(1);
    ASSERT_TRUE(host_replacement.has_value());
    ASSERT_EQ(host_replacement->size(), 1u);
    allocator->allCacheGroups()[0]->blockPool()->incRef(*host_replacement);
    GroupSetResource blocked_incoming_a;
    blocked_incoming_a.device_blocks = {host_replacement->front()};
    const auto before_host           = cache->getKeySnapshot();
    const auto host_meta_before      = node->group_set_resources[0].candidate_meta;
    cache->insert(CacheKeysType{703}, {{blocked_incoming_a, incoming_b}}, Tier::DEVICE);
    EXPECT_EQ(cache->getKeySnapshot().version, before_host.version);
    EXPECT_EQ(node->group_set_resources[0].candidate_meta.last_access_seq, host_meta_before.last_access_seq);
    EXPECT_EQ(node->group_set_resources[0].candidate_meta.admission_seq, host_meta_before.admission_seq);
    EXPECT_EQ(node->group_set_resources[0].candidate_meta.hit_count, host_meta_before.hit_count);
    EXPECT_EQ(node->group_set_resources[0].host_block, host_a);
    EXPECT_FALSE(node->group_set_resources[0].hasTier(Tier::DEVICE));
    EXPECT_EQ(group_set_a->hostPool()->treeRefCount(host_a), 1u);
    node->group_set_resources[0].host_block = NULL_BLOCK_IDX;
    group_set_a->unreferenceBlocks(Tier::HOST, {host_a}, BlockTreeRefType::CACHE);
    for (const auto state : {GroupSetTransferState::EVICTING, GroupSetTransferState::LOADING}) {
        SCOPED_TRACE(transferStateName(state));
        node->group_set_resources[0].transfer_state = state;
        const auto before_in_flight                 = cache->getKeySnapshot();
        cache->insert(CacheKeysType{703}, {{blocked_incoming_a, incoming_b}}, Tier::DEVICE);
        EXPECT_EQ(cache->getKeySnapshot().version, before_in_flight.version);
        EXPECT_TRUE(node->group_set_resources[0].is_empty());
        EXPECT_EQ(node->group_set_resources[0].transfer_state, state);
    }
    node->group_set_resources[0].transfer_state = GroupSetTransferState::IDLE;
    allocator->allCacheGroups()[0]->blockPool()->decRef(*host_replacement);

    EXPECT_EQ(group_set_b->devicePools()[0]->refCount(original_blocks[1]), b_ref_before);
    expectDevicePattern(
        allocator->allCacheGroups()[1]->convertIndexToAddr(b_layer, original_blocks[1]).kv_addr, b_bytes, 0x5a);
}

TEST_F(BlockTreeCacheFactoryTest, InsertRejectsWrongShapeAndFailsFastOnInvalidGroupPayloads) {
    const auto config    = makeCompatibleFullGroupsConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    auto       cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    ASSERT_EQ(cache->groupSets()[0]->devicePools().size(), 2u);

    const auto groups = allocator->allCacheGroups();
    ASSERT_EQ(groups.size(), 2u);
    const auto first  = groups[0]->blockPool()->malloc(1);
    const auto second = groups[1]->blockPool()->malloc(1);
    ASSERT_TRUE(first.has_value());
    ASSERT_TRUE(second.has_value());
    ASSERT_EQ(first->size(), 1u);
    ASSERT_EQ(second->size(), 1u);
    groups[0]->blockPool()->incRef(*first);
    groups[1]->blockPool()->incRef(*second);

    auto expect_rejected_without_mutation = [&](CacheKeyType                               key,
                                                std::vector<std::vector<GroupSetResource>> resources) {
        const auto before = cache->getKeySnapshot();
        cache->insert(CacheKeysType{key}, resources, Tier::DEVICE);
        const auto after = cache->getKeySnapshot();
        EXPECT_EQ(after.version, before.version);
        EXPECT_EQ(after.keys, before.keys);
        EXPECT_EQ(cache->getStats().tree_node_count, 0u);
    };

    expect_rejected_without_mutation(/*key=*/710, {});
    GroupSetResource valid;
    valid.device_blocks = {first->front(), second->front()};
    expect_rejected_without_mutation(/*key=*/711, {{valid, valid}});

    auto expect_failfast_without_cache_hold = [&](CacheKeyType                               key,
                                                  std::vector<std::vector<GroupSetResource>> resources) {
        const auto before          = cache->getKeySnapshot();
        const auto first_refcount  = groups[0]->blockPool()->refCount(first->front());
        const auto second_refcount = groups[1]->blockPool()->refCount(second->front());
        EXPECT_ANY_THROW(cache->insert(CacheKeysType{key}, resources, Tier::DEVICE));
        const auto after = cache->getKeySnapshot();
        EXPECT_EQ(after.version, before.version);
        EXPECT_EQ(after.keys, before.keys);
        EXPECT_EQ(cache->getStats().tree_node_count, 0u);
        EXPECT_EQ(groups[0]->blockPool()->refCount(first->front()), first_refcount);
        EXPECT_EQ(groups[1]->blockPool()->refCount(second->front()), second_refcount);
    };

    GroupSetResource partially_null;
    partially_null.device_blocks = {first->front(), NULL_BLOCK_IDX};
    expect_failfast_without_cache_hold(/*key=*/713, {{partially_null}});

    groups[0]->blockPool()->decRef(*first);
    groups[1]->blockPool()->decRef(*second);
}

TEST_F(BlockTreeCacheFactoryTest, IndependentPoolGroupSetPayloadUsesTopologyLogicalStrides) {
    auto config    = makeHybridConfig();
    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    auto cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);

    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 2u);
    for (const auto& group_set : cache->groupSets()) {
        size_t expected_payload = 0;
        for (const auto& tag : group_set->groupTags()) {
            expected_payload += config.blockSizeBytesForGroup(tag);
        }
        EXPECT_EQ(group_set->payloadBytes(), expected_payload);
    }
}

TEST_F(BlockTreeCacheFactoryTest, IndependentPoolGroupSetExposesOwningModuleMembership) {
    auto config    = makeHybridConfig();
    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    auto cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 2u);
    for (const auto& group_set : cache->groupSets()) {
        for (const auto& tag : group_set->groupTags()) {
            const auto module_id = config.moduleOfTag(tag);
            EXPECT_EQ(group_set->localLayerIdsForMember(tag), config.topology(module_id).layerIdsForGroup(tag));
            EXPECT_EQ(group_set->group(tag).kvBlockStrideBytes(), config.group(tag).kvBlockStrideBytes());
        }
        EXPECT_GT(group_set->payloadBytes(), 0u);
    }
}

TEST_F(BlockTreeCacheFactoryTest, SingleGroupPayloadUsesSpecAndTopologyGeometry) {
    auto config    = makeSingleConfig();
    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    auto cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);

    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    EXPECT_EQ(cache->groupSets()[0]->groupTags(), tagsFor(config, {0}));
    EXPECT_EQ(cache->groupSets()[0]->payloadBytes(),
              config.blockSizeBytesForGroup(config.mainTopology().groupTags().at(0)));
}

TEST_F(BlockTreeCacheFactoryTest, RejectsDiskCacheWithoutHostCache) {
    const auto                               config    = makeSingleConfig();
    auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_l3_only");
    KVCacheConfig                            kv_cache_config;
    kv_cache_config.enable_memory_cache    = false;
    kv_cache_config.enable_disk_cache      = true;
    kv_cache_config.disk_cache_size_mb     = 1;
    kv_cache_config.disk_cache_paths       = disk_dir.path;
    kv_cache_config.disk_cache_buffered_io = true;

    auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{});
    EXPECT_EQ(cache, nullptr);
}

TEST_F(BlockTreeCacheFactoryTest, DiskIOQueueBudgetsDeriveFromTransferQueueAndBatchLimit) {
    const auto config = makeSingleConfig();
    struct QueueBudgetCase {
        int64_t queue_size;
        int64_t batch_limit;
        int64_t staging_blocks;
        size_t  read_queue;
        size_t  write_queue;
    };
    const QueueBudgetCase cases[]{
        {37, 5, 128, 185, 37}, {307, 32, 128, 4912, 307}, {37, 32, 64, 592, 37}};
    for (const auto& expected : cases) {
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_disk_io_queues");
        KVCacheConfig                            runtime;
        runtime.enable_memory_cache    = true;
        runtime.memory_cache_size_mb   = 1;
        runtime.enable_disk_cache      = true;
        runtime.disk_cache_size_mb     = 1;
        runtime.disk_cache_paths       = disk_dir.path;
        runtime.disk_cache_buffered_io = true;
        runtime.block_tree_transfer_queue_max_size              = expected.queue_size;
        runtime.memory_cache_max_descriptors_per_transfer_batch = expected.batch_limit;
        runtime.disk_cache_staging_block_count                  = expected.staging_blocks;
        auto cache                                              = createBlockTreeCache(config, runtime, allocator);
        ASSERT_NE(cache, nullptr);
        ASSERT_FALSE(cache->groupSets().empty());
        const auto disk = cache->groupSets().front()->diskPool();
        ASSERT_NE(disk, nullptr);
        const auto* executor = cache->transfer_dispatcher_->per_rank_engine_->diskIOExecutor();
        ASSERT_NE(executor, nullptr);
        const auto& io = executor->config();
        EXPECT_EQ(io.read_thread_count, 16u);
        EXPECT_EQ(io.write_thread_count, 16u);
        EXPECT_EQ(io.read_queue_size, expected.read_queue);
        EXPECT_EQ(io.write_queue_size, expected.write_queue);
    }
}

TEST_F(BlockTreeCacheFactoryTest, DiskIOQueueOverflowRejectsEngineConstruction) {
    const auto                               config    = makeSingleConfig();
    auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_disk_io_overflow");
    KVCacheConfig                            runtime;
    runtime.enable_memory_cache                = true;
    runtime.memory_cache_size_mb               = 1;
    runtime.enable_disk_cache                  = true;
    runtime.disk_cache_size_mb                 = 1;
    runtime.disk_cache_paths                   = disk_dir.path;
    runtime.block_tree_transfer_queue_max_size = std::numeric_limits<int32_t>::max() / 16 + 1;
    expectFactoryRejects(config, allocator, runtime);
}

TEST_F(BlockTreeCacheFactoryTest, DiskTransferTimeoutsAreIndependent) {
    const auto                               config    = makeSingleConfig();
    auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_disk_timeouts");
    KVCacheConfig                            runtime;
    runtime.enable_memory_cache       = true;
    runtime.memory_cache_size_mb      = 1;
    runtime.enable_disk_cache         = true;
    runtime.disk_cache_size_mb        = 1;
    runtime.disk_cache_paths          = disk_dir.path;
    runtime.disk_to_device_timeout_ms = 200;
    runtime.host_to_disk_timeout_ms   = 45000;
    auto cache                        = createBlockTreeCache(config, runtime, allocator);
    ASSERT_NE(cache, nullptr);
    EXPECT_EQ(cache->config().disk_to_device_timeout_ms, 200);
    EXPECT_EQ(cache->config().host_to_disk_timeout_ms, 45000);
    EXPECT_EQ(cache->config().device_host_timeout_ms, 10000);
}

TEST_F(BlockTreeCacheFactoryTest, InvalidDiskTimeoutsAreRejected) {
    const auto    config = makeSingleConfig();
    for (const bool load : {true, false}) {
        for (const int64_t invalid : {int64_t{0}, int64_t{-1}, int64_t{std::numeric_limits<int>::max()} + 1}) {
            SCOPED_TRACE("load=" + std::to_string(load) + " timeout=" + std::to_string(invalid));
            auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
            block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_invalid_disk_timeouts");
            KVCacheConfig                            runtime;
            runtime.enable_memory_cache  = true;
            runtime.memory_cache_size_mb = 1;
            runtime.enable_disk_cache    = true;
            runtime.disk_cache_size_mb   = 1;
            runtime.disk_cache_paths     = disk_dir.path;
            auto& timeout                = load ? runtime.disk_to_device_timeout_ms : runtime.host_to_disk_timeout_ms;
            timeout                      = invalid;
            expectFactoryRejects(config, allocator, runtime);
        }
    }
}

TEST_F(BlockTreeCacheFactoryTest, DisabledDiskCacheKeepsHostTimeouts) {
    const auto    config    = makeSingleConfig();
    auto          allocator = initAllocator<CoordinatorCacheManager>(config);
    KVCacheConfig runtime;
    runtime.device_host_timeout_ms    = 1234;
    runtime.disk_to_device_timeout_ms = 0;
    runtime.host_to_disk_timeout_ms   = 0;
    auto cache                        = createBlockTreeCache(config, runtime, allocator);
    ASSERT_NE(cache, nullptr);
    EXPECT_EQ(cache->config().disk_to_device_timeout_ms, 1234);
    EXPECT_EQ(cache->config().host_to_disk_timeout_ms, 1234);
}

class LinearDiskCacheFactoryTest: public BlockTreeCacheFactoryTest, public ::testing::WithParamInterface<bool> {
protected:
    void verifyDiskRoundTrip(
        bool with_swa, uint32_t full_head_dim, size_t full_stride_kib, std::optional<int64_t> linear_blocks);
};

void LinearDiskCacheFactoryTest::verifyDiskRoundTrip(
    bool with_swa, uint32_t full_head_dim, size_t full_stride_kib, std::optional<int64_t> linear_blocks) {
    const bool crc_enabled = GetParam();
    if (crc_enabled && !CrcCopyWorkspace::available())
        GTEST_SKIP() << "CRC requires CUDA13";

    CacheConfig config;
    config.seq_size_per_block      = 4;
    config.reuse_cache_tail_blocks = 2;
    const auto     dtype           = DataType::TYPE_FP16;
    const uint32_t layer_num       = with_swa ? 4 : 3;
    const auto     linear          = test::makeResolvedLinearSpec(dtype, 1, 1, 32, 32, 2, 4);
    const auto     full            = test::makeResolvedMhaSpec(dtype, 1, full_head_dim, 4);
    if (with_swa) {
        const auto swa                 = test::makeResolvedMhaSpec(dtype, 1, 8, 4);
        auto       swa_policy          = defaultCacheGroupPolicy(CacheGroupType::SWA);
        swa_policy.enable_prefix_reuse = true;
        swa_policy.sliding_window_size = 8;
        test::configureIndexedTestGroups(config,
                                         layer_num,
                                         {linear, full, swa},
                                         {{0, 1}, {2}, {3}},
                                         {CacheGroupType::LINEAR, CacheGroupType::FULL, CacheGroupType::SWA},
                                         {defaultCacheGroupPolicy(CacheGroupType::LINEAR),
                                          defaultCacheGroupPolicy(CacheGroupType::FULL),
                                          swa_policy});
    } else {
        test::configureIndexedTestGroups(
            config, layer_num, {linear, full}, {{0, 1}, {2}}, {CacheGroupType::LINEAR, CacheGroupType::FULL});
    }
    ::rtp_llm::test::setTestModuleAttributes(config, dtype);
    config.finalizeBlockNums(8, RuntimeConfig{});

    auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_linear_disk");
    KVCacheConfig                            options;
    options.enable_memory_cache                             = true;
    options.memory_cache_size_mb                            = 1;
    options.enable_disk_cache                               = true;
    options.disk_cache_size_mb                              = 1;
    options.disk_cache_paths                                = disk_dir.path;
    options.disk_cache_buffered_io                          = true;
    options.enable_crc                                      = crc_enabled;
    options.block_tree_transfer_worker_count                = 1;
    options.disk_cache_staging_block_count                  = 16;
    options.memory_cache_max_descriptors_per_transfer_batch = 1;

    options.disk_cache_linear_staging_block_count = linear_blocks;
    if (with_swa) {
        options.disk_cache_full_staging_block_count = 5;
        options.disk_cache_swa_staging_block_count  = 9;
    }

    const auto cache = createBlockTreeCache(config, options, allocator);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), with_swa ? 3u : 2u);
    const auto& loops = cache->transfer_dispatcher_->per_rank_engine_->load_loops_;
    ASSERT_EQ(loops.size(), 1u);
    const auto& pools = loops.front()->staging_.pools;
    ASSERT_EQ(pools.size(), cache->groupSets().size());
    ASSERT_NE(pools.at(CacheGroupType::FULL), nullptr);
    ASSERT_NE(pools.at(CacheGroupType::LINEAR), nullptr);
    EXPECT_EQ(pools.at(CacheGroupType::FULL)->strideBytes(), full_stride_kib * 1024);
    EXPECT_EQ(pools.at(CacheGroupType::LINEAR)->strideBytes(), 8u * 1024);
    EXPECT_EQ(pools.at(CacheGroupType::FULL)->capacity(), with_swa ? 5u : 16u);
    EXPECT_EQ(pools.at(CacheGroupType::LINEAR)->capacity(), static_cast<size_t>(linear_blocks.value_or(16)));
    if (with_swa) {
        ASSERT_NE(pools.at(CacheGroupType::SWA), nullptr);
        EXPECT_EQ(pools.at(CacheGroupType::SWA)->strideBytes(), 4u * 1024);
        EXPECT_EQ(pools.at(CacheGroupType::SWA)->capacity(), 9u);
    } else {
        EXPECT_EQ(pools.count(CacheGroupType::SWA), 0u);
    }
    const auto& group = cache->groupSets().front();
    ASSERT_EQ(group->groupType(), CacheGroupType::LINEAR);
    const auto& tag        = group->groupTags().front();
    const auto& spec       = config.group(tag).spec;
    const auto  ssm_bytes  = static_cast<int64_t>(spec->k_block_size_bytes());
    const auto  conv_bytes = static_cast<int64_t>(spec->v_block_size_bytes());
    ASSERT_GT(ssm_bytes, 0);
    ASSERT_GT(conv_bytes, 0);

    const auto blocks = block_tree_cache_test::allocateDeviceBlocksForTest(*group, 1);
    ASSERT_EQ(blocks.size(), 1u);
    ASSERT_EQ(blocks.front().size(), 1u);
    const auto host = block_tree_cache_test::allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::EVICT);
    const auto disk = block_tree_cache_test::allocateBlockForTest(*group, Tier::DISK, BlockTreeRefType::EVICT);
    ASSERT_NE(host, NULL_BLOCK_IDX);
    ASSERT_NE(disk, NULL_BLOCK_IDX);

    const auto device_state = [&](int layer) {
        auto* data = allocator->convertIndexToAddr(layer, tag, blocks.front().front()).kv_addr;
        return torch::from_blob(data, {ssm_bytes + conv_bytes}, torch::TensorOptions(torch::kUInt8).device(torch::kCUDA));
    };
    const auto expected_state = [&](int layer) {
        return (torch::arange(ssm_bytes + conv_bytes, torch::kInt32) + (1 + layer * 16)).to(torch::kUInt8);
    };
    const auto& layers = config.backedLayerIdsForGroup(tag);
    ASSERT_FALSE(layers.empty());
    for (int layer : layers)
        device_state(layer).copy_(expected_state(layer));
    runtimeSyncAndCheck();

    const auto transfer = [&](TransferDescriptor descriptor) {
        return cache->executeTransfer(block_transfer_engine_test::makeTransferTask({std::move(descriptor)}));
    };
    const auto id = group->groupSetId();
    const auto write_host = transfer(TransferDescriptor::deviceToHost(id, blocks.front(), host));
    ASSERT_TRUE(write_host.ok()) << write_host.status.ToString();
    const auto write_disk = transfer(TransferDescriptor::hostToDisk(id, host, disk));
    ASSERT_TRUE(write_disk.ok()) << write_disk.status.ToString();
    std::memset(group->hostPool()->blockBuffer(host).addr, 0, group->storageBytes());
    for (int layer : layers)
        device_state(layer).zero_();
    runtimeSyncAndCheck();

    const auto occupied_full_pool = pools.at(CacheGroupType::FULL)->tryMallocBatch(pools.at(CacheGroupType::FULL)->capacity());
    ASSERT_TRUE(occupied_full_pool.has_value());
    const auto occupied_swa_pool = with_swa ? pools.at(CacheGroupType::SWA)->tryMallocBatch(pools.at(CacheGroupType::SWA)->capacity()) : std::nullopt;
    ASSERT_EQ(occupied_swa_pool.has_value(), with_swa);
    const auto read_disk = transfer(TransferDescriptor::diskToDevice(id, disk, blocks.front()));
    ASSERT_TRUE(read_disk.ok()) << read_disk.status.ToString();
    for (int layer : layers) {
        SCOPED_TRACE(layer);
        const auto restored = device_state(layer).cpu();
        const auto expected = expected_state(layer);
        EXPECT_TRUE(restored.narrow(0, 0, ssm_bytes).equal(expected.narrow(0, 0, ssm_bytes))) << "ssm_state";
        EXPECT_TRUE(restored.narrow(0, ssm_bytes, conv_bytes).equal(expected.narrow(0, ssm_bytes, conv_bytes)))
            << "conv_state";
    }
    group->unreferenceBlocks(Tier::DISK, {disk}, BlockTreeRefType::EVICT);
    group->unreferenceBlocks(Tier::HOST, {host}, BlockTreeRefType::EVICT);
    block_tree_cache_test::unreferenceDeviceBlocksForTest(*group, blocks);
}

TEST_P(LinearDiskCacheFactoryTest, DiskRoundTripUsesIndependentPoolCounts) {
    verifyDiskRoundTrip(true, 896, 16, 13);
}

TEST_P(LinearDiskCacheFactoryTest, DiskRoundTripUsesLargerFullStrideWithoutSwa) {
    verifyDiskRoundTrip(false, 896, 16, std::nullopt);
}

TEST_P(LinearDiskCacheFactoryTest, DiskRoundTripUsesLargerLinearStrideWithoutSwa) {
    verifyDiskRoundTrip(false, 128, 4, 7);
}

INSTANTIATE_TEST_SUITE_P(Crc, LinearDiskCacheFactoryTest, ::testing::Bool());

TEST_F(BlockTreeCacheFactoryTest, DiskCacheAllowsDisabledLinearReuse) {
    const auto                               config    = makeHybridConfig(/*disable_linear_reuse=*/true);
    auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_disabled_linear_l3");
    KVCacheConfig                            kv_cache_config;
    kv_cache_config.enable_memory_cache    = true;
    kv_cache_config.memory_cache_size_mb   = 1;
    kv_cache_config.enable_disk_cache      = true;
    kv_cache_config.disk_cache_size_mb     = 1;
    kv_cache_config.disk_cache_paths       = disk_dir.path;
    kv_cache_config.disk_cache_buffered_io = true;

    auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{});
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    EXPECT_EQ(cache->groupSets().front()->groupType(), CacheGroupType::FULL);
}

TEST_F(BlockTreeCacheFactoryTest, LocalTiersPreserveFullSwaRatioAndExcludeDisabledLinear) {
    if (!CrcCopyWorkspace::available())
        GTEST_SKIP() << "CRC requires CUDA13";
    const auto config = makeTierRatioConfig();
    for (const auto& [host_on, disk_on, buffered_io] :
         {std::array<bool, 3>{true, false, true}, {true, true, true}, {true, true, false}}) {
        SCOPED_TRACE("host=" + std::to_string(host_on) + " disk=" + std::to_string(disk_on)
                     + " buffered=" + std::to_string(buffered_io));
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_tier_ratio");
        KVCacheConfig                            options;

        options.enable_memory_cache    = host_on;
        options.memory_cache_size_mb   = 1;
        options.enable_disk_cache      = disk_on;
        options.disk_cache_size_mb     = 2;
        options.disk_cache_paths       = disk_dir.path;
        options.disk_cache_buffered_io = buffered_io;
        auto cache                     = createBlockTreeCache(config, options, allocator);
        ASSERT_NE(cache, nullptr);
        ASSERT_EQ(cache->groupSets().size(), 2u);
        const auto& full = cache->groupSets()[0];
        const auto& swa  = cache->groupSets()[1];
        EXPECT_EQ(full->groupType(), CacheGroupType::FULL);
        EXPECT_EQ(swa->groupType(), CacheGroupType::SWA);
        EXPECT_EQ(full->groupTags(), tagsFor(config, {0, 2}));
        EXPECT_EQ(swa->groupTags(), tagsFor(config, {1}));
        EXPECT_EQ(full->payloadBytes(),
                  config.blockSizeBytesForGroup("group0") + config.blockSizeBytesForGroup("group2"));

        const size_t alignment      = disk_on && !buffered_io ? 4096 : 16;
        const auto   expectedStride = [&](const GroupSetPtr& group) {
            const size_t storage = CrcCopyWorkspace::encodedBytes(group->payloadBytes());
            return (storage + alignment - 1) / alignment * alignment;
        };
        const size_t full_stride = expectedStride(full);
        const size_t swa_stride  = expectedStride(swa);
        const size_t ratio_bytes = 4 * full_stride + swa_stride;
        const auto   verifyPools = [&](const auto& full_pool, const auto& swa_pool, size_t budget) {
            ASSERT_NE(full_pool, nullptr);
            ASSERT_NE(swa_pool, nullptr);
            EXPECT_EQ(full_pool->strideBytes(), full_stride);
            EXPECT_EQ(swa_pool->strideBytes(), swa_stride);
            const size_t full_count = full_pool->totalBlocksNum() + 1;
            const size_t swa_count  = swa_pool->totalBlocksNum() + 1;
            EXPECT_EQ(full_count, budget * 4 / ratio_bytes);
            EXPECT_EQ(swa_count, budget / ratio_bytes);
            EXPECT_LE(full_count * full_stride + swa_count * swa_stride, budget);
            EXPECT_GE(full_count, 4 * swa_count);
            EXPECT_LT(full_count, 4 * (swa_count + 1));
        };
        if (host_on) {
            ASSERT_NO_FATAL_FAILURE(verifyPools(full->hostPool(), swa->hostPool(), 1024 * 1024));
        }
        if (disk_on) {
            ASSERT_NO_FATAL_FAILURE(verifyPools(full->diskPool(), swa->diskPool(), 2 * 1024 * 1024));
        }
    }
}

TEST_F(BlockTreeCacheFactoryTest, DiskStagingBlockCountPropagatesAndValidates) {
    const auto config = makeSingleConfig();

    const auto makeDiskKvCacheConfig = [](const std::string& disk_path) {
        KVCacheConfig kv_cache_config;
        kv_cache_config.enable_memory_cache  = true;
        kv_cache_config.memory_cache_size_mb = 1;
        kv_cache_config.enable_disk_cache   = true;
        kv_cache_config.disk_cache_size_mb  = 1;
        kv_cache_config.disk_cache_paths    = disk_path;
        kv_cache_config.memory_cache_max_descriptors_per_transfer_batch = 1;
        return kv_cache_config;
    };

    {
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_staging_overrides");
        auto                                     kv_cache_config = makeDiskKvCacheConfig(disk_dir.path);
        kv_cache_config.disk_cache_staging_block_count           = 2;
        auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{});
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->config().device_disk_staging_block_count, 2u);
    }

    {
        auto allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_per_type_blocks");
        auto options = makeDiskKvCacheConfig(disk_dir.path);
        options.disk_cache_staging_block_count = 8;
        options.disk_cache_full_staging_block_count = 0;
        expectFactoryRejects(config, allocator, options);
        options.disk_cache_full_staging_block_count = 3;
        options.disk_cache_swa_staging_block_count = 1;
        auto cache = createBlockTreeCache(config, options, allocator);
        ASSERT_NE(cache, nullptr);
        const auto& loops = cache->transfer_dispatcher_->per_rank_engine_->load_loops_;
        ASSERT_EQ(loops.size(), 2u);
        EXPECT_EQ(loops[0]->staging_.pools.at(CacheGroupType::FULL)->capacity(), 2u);
        EXPECT_EQ(loops[1]->staging_.pools.at(CacheGroupType::FULL)->capacity(), 1u);
        EXPECT_EQ(loops[0]->staging_.pools.count(CacheGroupType::SWA), 0u);
        EXPECT_EQ(loops[0]->staging_.pools.count(CacheGroupType::LINEAR), 0u);
    }

    for (const int64_t bad_block_count : {int64_t{0}, int64_t{-1}, int64_t{1}, int64_t{3}}) {
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_staging_bad_blocks");
        auto                                     kv_cache_config = makeDiskKvCacheConfig(disk_dir.path);
        kv_cache_config.disk_cache_staging_block_count           = bad_block_count;
        expectFactoryRejects(config, allocator, kv_cache_config);
    }

    if (CrcCopyWorkspace::available()) {
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_staging_async_minimum");
        auto                                     kv_cache_config = makeDiskKvCacheConfig(disk_dir.path);
        kv_cache_config.disk_cache_staging_block_count           = 2;
        auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{});
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->transfer_dispatcher_->per_rank_engine_->batchLimit(), 1u);
    }

    if (CrcCopyWorkspace::available()) {
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_staging_remainder_blocks");
        auto                                     kv_cache_config = makeDiskKvCacheConfig(disk_dir.path);
        kv_cache_config.disk_cache_staging_block_count           = 4;
        kv_cache_config.block_tree_transfer_worker_count         = 3;
        auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{});
        ASSERT_NE(cache, nullptr);
        const auto& loops = cache->transfer_dispatcher_->per_rank_engine_->load_loops_;
        ASSERT_EQ(loops.size(), 3u);
        EXPECT_EQ(loops[0]->staging_.pools.at(CacheGroupType::FULL)->capacity(), 2u);
        EXPECT_EQ(loops[1]->staging_.pools.at(CacheGroupType::FULL)->capacity(), 1u);
        EXPECT_EQ(loops[2]->staging_.pools.at(CacheGroupType::FULL)->capacity(), 1u);
    }

    if (CrcCopyWorkspace::available()) {
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_staging_small_batch");
        auto                                     kv_cache_config        = makeDiskKvCacheConfig(disk_dir.path);
        kv_cache_config.disk_cache_staging_block_count                  = 2;
        kv_cache_config.memory_cache_max_descriptors_per_transfer_batch = 2;
        expectFactoryRejects(config, allocator, kv_cache_config);
        kv_cache_config.disk_cache_staging_block_count = 4;
        auto cache                                     = createBlockTreeCache(config, kv_cache_config, allocator);
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->transfer_dispatcher_->per_rank_engine_->batchLimit(), 2u);
    }

    // Disk disabled: staging block count is not validated and creation succeeds.
    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.disk_cache_staging_block_count = 0;
        auto cache                                     = createBlockTreeCache(config, kv_cache_config, allocator);
        ASSERT_NE(cache, nullptr);
    }
}

TEST_F(BlockTreeCacheFactoryTest, TransferBatchLimitPropagatesAndValidates) {
    const auto config = makeSingleConfig();
    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.memory_cache_max_descriptors_per_transfer_batch = 17;
        auto cache = createBlockTreeCache(config, kv_cache_config, allocator);
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->config().max_descriptors_per_transfer_batch, 17u);
    }
    for (const int64_t invalid_limit : {int64_t{0}, int64_t{-1}}) {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.memory_cache_max_descriptors_per_transfer_batch = invalid_limit;
        expectFactoryRejects(config, allocator, kv_cache_config);
    }
}

TEST_F(BlockTreeCacheFactoryTest, LocalCrcWorkspaceCapsEvictionAndTransferBatches) {
    const auto    config    = makeSingleConfig();
    auto          allocator = initAllocator<CoordinatorCacheManager>(config);
    KVCacheConfig options;
    options.enable_memory_cache                             = true;
    options.memory_cache_size_mb                            = 1;
    options.memory_cache_max_descriptors_per_transfer_batch = 7;
    auto layout                                             = planBlockTreeCacheLayout(config, options);
    ASSERT_NE(layout, nullptr);
    layout->crc_workspaces.batch_size = 3;
    auto cache = createBlockTreeCache(config, options, allocator, {}, nullptr, nullptr, nullptr, layout);
    ASSERT_NE(cache, nullptr);
    EXPECT_EQ(cache->evictor_.watermarkStrategy(Tier::DEVICE)->limits_.max_descriptors_per_batch, 3u);
    EXPECT_EQ(cache->transfer_dispatcher_->per_rank_engine_->batchLimit(), 3u);
}

TEST_F(BlockTreeCacheFactoryTest, TransferQueueConfigurationPropagatesAndValidates) {
    const auto config = makeSingleConfig();
    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.block_tree_task_pool_size          = 6;
        kv_cache_config.block_tree_transfer_worker_count   = 7;
        kv_cache_config.block_tree_business_queue_max_size = 211;
        kv_cache_config.block_tree_transfer_queue_max_size = 307;
        kv_cache_config.host_cache_evict_max_pending_bytes = 80 * 1024 * 1024;
        auto cache                                         = createBlockTreeCache(config, kv_cache_config, allocator);
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->config().task_pool_size, 6);
        EXPECT_EQ(cache->config().transfer_worker_count, 7u);
        EXPECT_EQ(cache->transfer_dispatcher_->per_rank_engine_->crcSlotCount(), 8u);
        EXPECT_EQ(cache->config().business_queue_max_size, 211u);
        EXPECT_EQ(cache->config().transfer_queue_max_size, 307u);
        EXPECT_EQ(cache->config().host_evict_max_pending_bytes, 80u * 1024 * 1024);
    }
    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.block_tree_business_queue_max_size = 0;
        auto cache                                         = createBlockTreeCache(config, kv_cache_config, allocator);
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->config().task_pool_size, 4);
        EXPECT_EQ(cache->config().transfer_worker_count, 2u);
        EXPECT_EQ(cache->config().business_queue_max_size, 0u);
        EXPECT_EQ(cache->config().transfer_queue_max_size, 10000u);
        EXPECT_EQ(cache->config().host_evict_max_pending_bytes, 100u * 1024 * 1024);
    }
    {
        KVCacheConfig options;
        options.host_cache_evict_max_pending_bytes = 0;
        auto cache = createBlockTreeCache(config, options, initAllocator<CoordinatorCacheManager>(config));
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->config().host_evict_max_pending_bytes, 0u);
    }
    for (const auto& invalid_field : {std::string("worker"),
                                      std::string("task_pool_zero"),
                                      std::string("task_pool_negative"),
                                      std::string("worker_queue"),
                                      std::string("total_slots"),
                                      std::string("business"),
                                      std::string("device_budget_negative"),
                                      std::string("h2disk_negative"),
                                      std::string("transfer")}) {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        if (invalid_field == "worker") {
            kv_cache_config.block_tree_transfer_worker_count = 0;
        } else if (invalid_field == "task_pool_zero") {
            kv_cache_config.block_tree_task_pool_size = 0;
        } else if (invalid_field == "task_pool_negative") {
            kv_cache_config.block_tree_task_pool_size = -1;
        } else if (invalid_field == "worker_queue") {
            kv_cache_config.block_tree_transfer_worker_count   = 2;
            kv_cache_config.block_tree_transfer_queue_max_size = 1;
        } else if (invalid_field == "total_slots") {
            kv_cache_config.block_tree_transfer_worker_count = std::numeric_limits<int64_t>::max();
        } else if (invalid_field == "business") {
            kv_cache_config.block_tree_business_queue_max_size = -1;
        } else if (invalid_field == "device_budget_negative") {
            kv_cache_config.device_cache_evict_max_pending_bytes = -1;
        } else if (invalid_field == "h2disk_negative") {
            kv_cache_config.host_cache_evict_max_pending_bytes = -1;
        } else {
            kv_cache_config.block_tree_transfer_queue_max_size = -1;
        }
        expectFactoryRejects(config, allocator, kv_cache_config);
    }
}

TEST_F(BlockTreeCacheFactoryTest, AsyncTransferSelectionPropagatesAndRejectsUnboundedQueue) {
    const auto config = makeSingleConfig();
    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig runtime;
        runtime.block_tree_transfer_queue_max_size = 17;
        auto cache                                 = createBlockTreeCache(config, runtime, allocator);
        ASSERT_NE(cache, nullptr);
    }
    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig runtime;
        runtime.block_tree_transfer_queue_max_size = 0;
        expectFactoryRejects(config, allocator, runtime);
    }
}

TEST_F(BlockTreeCacheFactoryTest, UnifiedCreatorPreservesRuntimeTierConfiguration) {
    ModelConfig model;
    model.num_layers                   = 2;
    model.attn_config.kv_head_num      = 1;
    model.attn_config.size_per_head    = 8;
    model.attn_config.tokens_per_block = 4;
    model.kv_cache_spec_descs.assign(2, {KVCacheSpecDesc{"default", KVCacheSpecType::MultiHeadAttention}});
    KVCacheConfig runtime;
    runtime.test_block_num       = 8;
    runtime.enable_memory_cache  = true;
    runtime.memory_cache_size_mb = 1;
    runtime.enable_disk_cache    = true;
    runtime.disk_cache_size_mb   = 1;
    block_transfer_engine_test::TempDirGuard disk_dir("unified_creator_tiers");
    runtime.disk_cache_paths                             = disk_dir.path;
    runtime.block_tree_transfer_worker_count             = 3;
    runtime.block_tree_business_queue_max_size           = 29;
    runtime.block_tree_transfer_queue_max_size           = 31;
    runtime.block_tree_device_evict_low_watermark_ratio  = 0.61;
    runtime.block_tree_device_evict_high_watermark_ratio = 0.71;
    runtime.block_tree_memory_evict_low_watermark_ratio  = 0.62;
    runtime.block_tree_memory_evict_high_watermark_ratio = 0.72;
    runtime.block_tree_disk_evict_low_watermark_ratio    = 0.63;
    runtime.block_tree_disk_evict_high_watermark_ratio   = 0.73;
    auto           config = CacheConfigCreator::createConfig(model, ParallelismConfig{}, runtime);
    const uint32_t candidate_block_num =
        CacheConfigCreator::computeLocalBlockNum(config, model, RuntimeConfig{}, runtime, ParallelismConfig{});
    config         = test::finalizeCacheConfig(std::move(config), candidate_block_num);
    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    auto cache     = createBlockTreeCache(config, runtime, allocator);
    ASSERT_NE(cache, nullptr);
    EXPECT_EQ(cache->config().transfer_worker_count, 3u);
    EXPECT_EQ(cache->config().business_queue_max_size, 29u);
    EXPECT_EQ(cache->config().transfer_queue_max_size, 31u);
    EXPECT_DOUBLE_EQ(cache->config().device_watermark.low_ratio, 0.61);
    EXPECT_DOUBLE_EQ(cache->config().device_watermark.high_ratio, 0.71);
    EXPECT_DOUBLE_EQ(cache->config().host_watermark.low_ratio, 0.62);
    EXPECT_DOUBLE_EQ(cache->config().host_watermark.high_ratio, 0.72);
    EXPECT_DOUBLE_EQ(cache->config().disk_watermark.low_ratio, 0.63);
    EXPECT_DOUBLE_EQ(cache->config().disk_watermark.high_ratio, 0.73);
    EXPECT_EQ(config.group("default").block_num, 8u);
}

TEST_F(BlockTreeCacheFactoryTest, TierWatermarksPropagateAndInvalidCombinationsAreRejected) {
    const auto                               config    = makeSingleConfig();
    auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_watermarks");
    KVCacheConfig                            kv_cache_config;
    kv_cache_config.enable_memory_cache                          = true;
    kv_cache_config.memory_cache_size_mb                         = 1;
    kv_cache_config.enable_disk_cache                            = true;
    kv_cache_config.disk_cache_size_mb                           = 1;
    kv_cache_config.disk_cache_paths                             = disk_dir.path;
    kv_cache_config.block_tree_device_evict_low_watermark_ratio  = 0.61;
    kv_cache_config.block_tree_device_evict_high_watermark_ratio = 0.71;
    kv_cache_config.block_tree_memory_evict_low_watermark_ratio  = 0.62;
    kv_cache_config.block_tree_memory_evict_high_watermark_ratio = 0.72;
    kv_cache_config.block_tree_disk_evict_low_watermark_ratio    = 0.63;
    kv_cache_config.block_tree_disk_evict_high_watermark_ratio   = 0.73;

    auto cache = createBlockTreeCache(config, kv_cache_config, allocator);
    ASSERT_NE(cache, nullptr);
    EXPECT_DOUBLE_EQ(cache->config().device_watermark.low_ratio, 0.61);
    EXPECT_DOUBLE_EQ(cache->config().device_watermark.high_ratio, 0.71);
    EXPECT_DOUBLE_EQ(cache->config().host_watermark.low_ratio, 0.62);
    EXPECT_DOUBLE_EQ(cache->config().host_watermark.high_ratio, 0.72);
    EXPECT_DOUBLE_EQ(cache->config().disk_watermark.low_ratio, 0.63);
    EXPECT_DOUBLE_EQ(cache->config().disk_watermark.high_ratio, 0.73);

    cache.reset();

    auto watermark_config                                = kv_cache_config;
    watermark_config.block_tree_last_tier_evict_strategy = "watermark";
    auto watermark_cache =
        createBlockTreeCache(config, watermark_config, initAllocator<CoordinatorCacheManager>(config));
    ASSERT_NE(watermark_cache, nullptr);
    EXPECT_TRUE(watermark_cache->config().usesWatermark(Tier::DISK));
    watermark_cache.reset();
    watermark_config.block_tree_disk_evict_low_watermark_ratio = -1.0;
    EXPECT_EQ(createBlockTreeCache(config, watermark_config, initAllocator<CoordinatorCacheManager>(config)), nullptr);
    watermark_config.block_tree_last_tier_evict_strategy       = "invalid";
    watermark_config.block_tree_disk_evict_low_watermark_ratio = 0.6;
    EXPECT_EQ(createBlockTreeCache(config, watermark_config, initAllocator<CoordinatorCacheManager>(config)), nullptr);

    auto on_demand_config                                      = kv_cache_config;
    on_demand_config.block_tree_disk_evict_low_watermark_ratio = -1.0;
    EXPECT_NE(createBlockTreeCache(config, on_demand_config, initAllocator<CoordinatorCacheManager>(config)), nullptr);
    on_demand_config.enable_disk_cache                           = false;
    on_demand_config.block_tree_memory_evict_low_watermark_ratio = -1.0;
    EXPECT_NE(createBlockTreeCache(config, on_demand_config, initAllocator<CoordinatorCacheManager>(config)), nullptr);
    on_demand_config.enable_memory_cache                         = false;
    on_demand_config.block_tree_device_evict_low_watermark_ratio = -1.0;
    EXPECT_NE(createBlockTreeCache(config, on_demand_config, initAllocator<CoordinatorCacheManager>(config)), nullptr);

    using Field = double KVCacheConfig::*;
    for (const auto& [low, high] :
         {std::pair<Field, Field>{&KVCacheConfig::block_tree_device_evict_low_watermark_ratio,
                                  &KVCacheConfig::block_tree_device_evict_high_watermark_ratio},
          std::pair<Field, Field>{&KVCacheConfig::block_tree_memory_evict_low_watermark_ratio,
                                  &KVCacheConfig::block_tree_memory_evict_high_watermark_ratio}}) {
        auto invalid_allocator = initAllocator<CoordinatorCacheManager>(config);
        auto invalid_config    = kv_cache_config;
        invalid_config.*low    = 0.0;
        invalid_config.*high   = 0.0;
        expectFactoryRejects(config, invalid_allocator, invalid_config);
    }

    for (const auto& [low_ratio, high_ratio] : {std::pair<double, double>{0.8, 0.8},
                                                std::pair<double, double>{0.9, 0.8},
                                                std::pair<double, double>{-0.1, 0.8},
                                                std::pair<double, double>{0.1, 1.1},
                                                std::pair<double, double>{0.0, 0.8}}) {
        auto          invalid_allocator = initAllocator<CoordinatorCacheManager>(config);
        auto          invalid_config                                = kv_cache_config;
        invalid_config.block_tree_device_evict_low_watermark_ratio  = low_ratio;
        invalid_config.block_tree_device_evict_high_watermark_ratio = high_ratio;
        expectFactoryRejects(config, invalid_allocator, invalid_config);
    }
}

TEST_F(BlockTreeCacheFactoryTest, FullPrefixScanConfigPropagatesAndValidates) {
    const auto config = makeSingleConfig();
    EXPECT_EQ(BlockTreeCacheConfig{}.full_prefix_scan_interval_ms, 30000);
    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        auto          cache = createBlockTreeCache(config, kv_cache_config, allocator);
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->config().full_prefix_scan_interval_ms, 30000);
        EXPECT_NE(cache->full_prefix_scanner_.get(), nullptr);
    }
    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.block_tree_full_prefix_scan_interval_ms = 0;
        auto cache = createBlockTreeCache(config, kv_cache_config, allocator);
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->config().full_prefix_scan_interval_ms, 0);
        EXPECT_EQ(cache->full_prefix_scanner_.get(), nullptr);
    }

    KVCacheConfig scan_enabled;
    scan_enabled.block_tree_full_prefix_scan_interval_ms = 5000;

    // Cache owner: tp_rank 0, on a non-zero world/dp rank so the gate
    // cannot be mistaken for world_rank == 0.
    {
        ParallelismConfig owner;
        owner.tp_size    = 2;
        owner.dp_size    = 2;
        owner.world_size = 4;
        owner.world_rank = 2;
        owner.dp_rank    = 1;
        owner.tp_rank    = 0;

        auto allocator = initAllocator<CoordinatorCacheManager>(config);
        auto cache     = createBlockTreeCache(config, scan_enabled, allocator, owner);
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->config().full_prefix_scan_interval_ms, 5000);
    }
    // TP follower: the tree is a replica, so the scanner stays off.
    {
        ParallelismConfig follower;
        follower.tp_size    = 2;
        follower.world_size = 2;
        follower.world_rank = 1;
        follower.tp_rank    = 1;

        auto allocator = initAllocator<CoordinatorCacheManager>(config);
        auto cache     = createBlockTreeCache(config, scan_enabled, allocator, follower);
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->config().full_prefix_scan_interval_ms, 0);
        EXPECT_EQ(cache->full_prefix_scanner_.get(), nullptr);
    }
    for (const int64_t invalid_interval : {int64_t{-1}, int64_t{999}, std::numeric_limits<int64_t>::max()}) {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.block_tree_full_prefix_scan_interval_ms = invalid_interval;
        expectFactoryRejects(config, allocator, kv_cache_config);
    }
}

TEST_F(BlockTreeCacheFactoryTest, DerivesEachLocalTierFromItsOwnSwitch) {
    const auto config = makeSingleConfig();

    for (const bool device_on : {false, true}) {
        for (const bool host_on : {false, true}) {
            for (const bool disk_on : {false, true}) {
                SCOPED_TRACE("L1=" + std::to_string(device_on) + " L2=" + std::to_string(host_on)
                             + " L3=" + std::to_string(disk_on));
                auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
                block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_tier_matrix");
                KVCacheConfig                            kv_cache_config;
                kv_cache_config.enable_device_cache = device_on;
                kv_cache_config.enable_memory_cache = host_on;
                kv_cache_config.enable_disk_cache   = disk_on;
                if (host_on) {
                    kv_cache_config.memory_cache_size_mb = 1;
                }
                if (disk_on) {
                    kv_cache_config.disk_cache_size_mb     = 1;
                    kv_cache_config.disk_cache_paths       = disk_dir.path;
                    kv_cache_config.disk_cache_buffered_io = true;
                }

                auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{});
                if ((host_on && !device_on) || (disk_on && !host_on)) {
                    EXPECT_EQ(cache, nullptr);
                    continue;
                }
                ASSERT_NE(cache, nullptr);
                EXPECT_EQ(cache->isDeviceCacheEnabled(), device_on);
                EXPECT_EQ(cache->isHostCacheEnabled(), host_on);
                EXPECT_EQ(cache->isDiskCacheEnabled(), disk_on);
                ASSERT_FALSE(cache->groupSets().empty());
                for (const auto& group_set : cache->groupSets()) {
                    ASSERT_NE(group_set, nullptr);
                    EXPECT_EQ(group_set->hostPool() != nullptr, host_on);
                    EXPECT_EQ(group_set->diskPool() != nullptr, disk_on);
                    const bool expected_crc = CrcCopyWorkspace::available() && (host_on || disk_on);
                    EXPECT_EQ(group_set->crcEnabled(), expected_crc);
                    EXPECT_EQ(group_set->storageBytes(),
                              expected_crc ? CrcCopyWorkspace::encodedBytes(group_set->payloadBytes()) :
                                             group_set->payloadBytes());
                }
            }
        }
    }
}

TEST_F(BlockTreeCacheFactoryTest, RejectsOverflowingTierBudgetsBeforeAllocating) {
    const auto config = makeSingleConfig();
    // This previously wrapped to exactly 1 MiB and could create a tiny pool.
    const int64_t overflowing_mb = static_cast<int64_t>(std::numeric_limits<size_t>::max() / (1024UL * 1024UL)) + 2;
    for (bool host : {true, false}) {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.enable_memory_cache  = true;
        kv_cache_config.enable_disk_cache    = !host;
        kv_cache_config.memory_cache_size_mb = host ? overflowing_mb : 1;
        kv_cache_config.disk_cache_size_mb   = overflowing_mb;
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_budget_overflow");
        kv_cache_config.disk_cache_paths = disk_dir.path;
        expectFactoryRejects(config, allocator, kv_cache_config);
    }
}

TEST_F(BlockTreeCacheFactoryTest, RejectsTierEnabledWithoutItsOwnCapacity) {
    const auto config = makeSingleConfig();

    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.enable_memory_cache  = true;
        kv_cache_config.memory_cache_size_mb = 0;
        expectFactoryRejects(config, allocator, kv_cache_config);
    }

    {
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_l3_no_capacity");
        KVCacheConfig                            kv_cache_config;
        kv_cache_config.enable_memory_cache  = true;
        kv_cache_config.memory_cache_size_mb = 1;
        kv_cache_config.enable_disk_cache  = true;
        kv_cache_config.disk_cache_size_mb = 0;
        kv_cache_config.disk_cache_paths   = disk_dir.path;
        expectFactoryRejects(config, allocator, kv_cache_config);
    }

    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.enable_memory_cache  = true;
        kv_cache_config.memory_cache_size_mb = 1;
        kv_cache_config.enable_disk_cache  = true;
        kv_cache_config.disk_cache_size_mb = 1;
        kv_cache_config.disk_cache_paths   = "";
        expectFactoryRejects(config, allocator, kv_cache_config);
    }
}

class BlockTreeCacheFactoryRatioTest: public BlockTreeCacheFactoryTest, public ::testing::WithParamInterface<double> {};

INSTANTIATE_TEST_SUITE_P(HostBlockRatios, BlockTreeCacheFactoryRatioTest, ::testing::Values(0.5, 1.0, 2.0));

TEST_P(BlockTreeCacheFactoryRatioTest, IndependentHostCapacitiesPreserveTransfersAndDiskBudget) {
    if (!block_tree_cache_test::cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    CacheConfig cache_config;
    cache_config.seq_size_per_block    = 1;

    std::vector<KVCacheSpecPtr> specs;
    for (size_t group_id = 0; group_id < 3; ++group_id) {
        specs.push_back(test::makeResolvedMhaSpec(
            DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/8, /*seq_size_per_block=*/1));
    }
    test::configureIndexedTestGroups(
        cache_config, /*layer_num=*/3, specs, {{0}, {1}, {2}}, {CacheGroupType::FULL, CacheGroupType::FULL, CacheGroupType::SWA});
    std::vector<CacheGroupPolicy> policies;
    for (const auto& group : cache_config.mainTopology().groups()) {
        policies.push_back(group.policy);
    }
    policies[2].enable_prefix_reuse = true;
    policies[2].sliding_window_size = 2;
    test::setTestGroupPolicies(cache_config, policies);

    test::setTestBlockNums(cache_config, {{"group0", 8}, {"group1", 8}, {"group2", 8}});
    ::rtp_llm::test::setTestModuleAttributes(cache_config, TYPE_FP16);

    auto allocator = std::make_shared<CoordinatorCacheManager>(cache_config);
    allocator->setUseDeviceMallocBlockPool(true);
    ASSERT_TRUE(allocator->init());
    ASSERT_EQ(allocator->allGroupBlockPools().size(), 3u);

    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_full_swa");
    KVCacheConfig                            kv_cache_config;
    kv_cache_config.enable_device_cache          = true;
    kv_cache_config.enable_memory_cache          = true;
    kv_cache_config.memory_cache_size_mb         = 1;
    kv_cache_config.memory_cache_swa_block_ratio = GetParam();
    kv_cache_config.enable_disk_cache            = true;
    kv_cache_config.disk_cache_size_mb           = 1;
    kv_cache_config.disk_cache_paths             = disk_dir.path;
    kv_cache_config.disk_cache_buffered_io       = true;

    BlockTreeCachePtr factory_cache =
        createBlockTreeCache(cache_config, kv_cache_config, allocator, ParallelismConfig{});
    ASSERT_NE(factory_cache, nullptr);
    ASSERT_TRUE(factory_cache->isInitialized());
    ASSERT_EQ(factory_cache->groupSets().size(), 2u);
    EXPECT_EQ(factory_cache->groupSets()[0]->groupTags(), tagsFor(cache_config, {0, 1}));
    EXPECT_EQ(factory_cache->groupSets()[1]->groupTags(), tagsFor(cache_config, {2}));
    ASSERT_NE(factory_cache->groupSets()[0]->hostPool(), nullptr);
    ASSERT_NE(factory_cache->groupSets()[0]->diskPool(), nullptr);
    ASSERT_NE(factory_cache->groupSets()[1]->hostPool(), nullptr);
    ASSERT_NE(factory_cache->groupSets()[1]->diskPool(), nullptr);
    EXPECT_EQ(factory_cache->groupSets()[0]->hostPool()->poolName(), "block_tree_host_full");
    EXPECT_EQ(factory_cache->groupSets()[0]->diskPool()->poolName(), "block_tree_disk_full");
    EXPECT_EQ(factory_cache->groupSets()[1]->hostPool()->poolName(), "block_tree_host_swa");
    EXPECT_EQ(factory_cache->groupSets()[1]->diskPool()->poolName(), "block_tree_disk_swa");

    const auto full_host = factory_cache->groupSets()[0]->hostPool();
    const auto swa_host  = factory_cache->groupSets()[1]->hostPool();
    EXPECT_EQ(swa_host->totalBlocksNum(),
              static_cast<size_t>(std::ceil(static_cast<long double>(full_host->totalBlocksNum()) * GetParam())));
    const size_t allocated_bytes = (full_host->totalBlocksNum() + 1) * full_host->strideBytes()
                                   + (swa_host->totalBlocksNum() + 1) * swa_host->strideBytes();
    EXPECT_LE(allocated_bytes, 1024u * 1024u);
    EXPECT_EQ(factory_cache->groupSets()[0]->diskPool()->totalBlocksNum(),
              factory_cache->groupSets()[1]->diskPool()->totalBlocksNum());
    // Each HOST pool can exhaust independently; freeing it must not affect the other.
    for (size_t exhausted = 0; exhausted < 2; ++exhausted) {
        const auto   pool       = factory_cache->groupSets()[exhausted]->hostPool();
        const auto   other      = factory_cache->groupSets()[1 - exhausted]->hostPool();
        const size_t other_free = other->availableBlocksNum();
        const auto   all        = pool->malloc(pool->totalBlocksNum());
        ASSERT_TRUE(all.has_value());
        pool->incTreeRef(*all, BlockTreeRefType::EVICT);
        EXPECT_FALSE(pool->malloc().has_value());
        EXPECT_EQ(other->availableBlocksNum(), other_free);
        pool->decTreeRef(*all, BlockTreeRefType::EVICT);
        EXPECT_EQ(pool->availableBlocksNum(), pool->totalBlocksNum());
    }

    const std::vector<CachePoolMetrics>             pool_metrics_list = factory_cache->poolMetrics();
    std::unordered_set<std::string>                 lower_pool_names;
    size_t                                          device_snapshot_count = 0;
    size_t                                          host_snapshot_count   = 0;
    size_t                                          disk_snapshot_count   = 0;
    for (const CachePoolMetrics& metrics_data : pool_metrics_list) {
        if (metrics_data.tier == Tier::DEVICE) {
            ++device_snapshot_count;
        } else if (metrics_data.tier == Tier::HOST) {
            ++host_snapshot_count;
            EXPECT_TRUE(lower_pool_names.insert(metrics_data.pool_name).second);
        } else if (metrics_data.tier == Tier::DISK) {
            ++disk_snapshot_count;
            EXPECT_TRUE(lower_pool_names.insert(metrics_data.pool_name).second);
        }
    }
    EXPECT_EQ(device_snapshot_count, 3u);
    EXPECT_EQ(host_snapshot_count, 2u);
    EXPECT_EQ(disk_snapshot_count, 2u);
    EXPECT_EQ(lower_pool_names,
              (std::unordered_set<std::string>{
                  "block_tree_host_full", "block_tree_disk_full", "block_tree_host_swa", "block_tree_disk_swa"}));

    auto swa_group = std::dynamic_pointer_cast<SWAGroupSet>(factory_cache->groupSets()[1]);
    ASSERT_NE(swa_group, nullptr);
    EXPECT_EQ(swa_group->slidingWindowSize(), 2u);
    EXPECT_EQ(swa_group->seqSizePerBlock(), 1u);

    for (const GroupSetPtr& group : factory_cache->groupSets()) {
        ASSERT_NE(group, nullptr);
        ASSERT_NE(group->hostPool(), nullptr);
        ASSERT_NE(group->diskPool(), nullptr);
        ASSERT_EQ(group->groupTags().size(), group->devicePools().size());
        EXPECT_EQ(group->groupTags().size(), group->devicePools().size());
        EXPECT_EQ(group->hostPool()->payloadBytes(), group->payloadBytes());
        EXPECT_EQ(group->diskPool()->payloadBytes(), group->payloadBytes());

        block_tree_cache_test::MultiNodeBlocks device_blocks =
            block_tree_cache_test::allocateDeviceBlocksForTest(*group, 1);
        ASSERT_EQ(device_blocks.size(), 1u);
        ASSERT_EQ(device_blocks[0].size(), group->devicePools().size());
        const auto host_block_result = group->hostPool()->malloc();
        const auto disk_block_result = group->diskPool()->malloc();
        ASSERT_TRUE(host_block_result.has_value());
        ASSERT_TRUE(disk_block_result.has_value());
        group->hostPool()->incTreeRef(*host_block_result, BlockTreeRefType::EVICT);
        group->diskPool()->incTreeRef(*disk_block_result, BlockTreeRefType::EVICT);
        const BlockIdxType host_block = *host_block_result;
        const BlockIdxType disk_block = *disk_block_result;

        const auto pattern       = static_cast<uint8_t>(0x31 + group->groupSetId());
        const auto visit_buffers = [&](uint8_t value, bool verify) {
            for (size_t member = 0; member < group->groupTags().size(); ++member) {
                const auto& tag = group->groupTags()[member];
                for (const int layer : cache_config.backedLayerIdsForGroup(tag)) {
                    for (const auto& buffer : allocator->convertIndexToBuffer(layer, tag, device_blocks[0][member])) {
                        if (verify) {
                            expectDevicePattern(buffer.addr, buffer.size_bytes, value);
                        } else {
                            writeDevicePattern(buffer.addr, buffer.size_bytes, value);
                        }
                    }
                }
            }
        };
        visit_buffers(pattern, false);
        EXPECT_TRUE(factory_cache
                        ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                            {TransferDescriptor::deviceToHost(group->groupSetId(), device_blocks[0], host_block)}))
                        .ok());
        visit_buffers(0, false);
        EXPECT_TRUE(factory_cache
                        ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                            {TransferDescriptor::hostToDevice(group->groupSetId(), host_block, device_blocks[0])}))
                        .ok());
        visit_buffers(pattern, true);
        EXPECT_TRUE(factory_cache
                        ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                            {TransferDescriptor::hostToDisk(group->groupSetId(), host_block, disk_block)}))
                        .ok());

        block_tree_cache_test::unreferenceDeviceBlocksForTest(*group, device_blocks);
        group->hostPool()->decTreeRef(host_block, BlockTreeRefType::EVICT);
        group->diskPool()->decTreeRef(disk_block, BlockTreeRefType::EVICT);
    }
}

void expectCrcServiceCreated(const BlockTreeCachePtr& cache, bool expected) {
    ASSERT_NE(cache->transfer_dispatcher_, nullptr);
    const auto& engine = cache->transfer_dispatcher_->per_rank_engine_;
    ASSERT_NE(engine, nullptr);
    const auto check = [&](const CrcCopyExecutor* load, const CrcCopyExecutor* evict, size_t slots) {
        EXPECT_EQ(load != nullptr, expected);
        EXPECT_EQ(evict != nullptr, expected);
        if (!expected)
            return;
        ASSERT_NE(load, nullptr);
        ASSERT_NE(evict, nullptr);
        EXPECT_NE(load, evict);
        for (const auto* service : {load, evict})
            for (const auto& [device, workspaces] : service->slots_)
                EXPECT_EQ(workspaces.size(), slots);
    };
    ASSERT_EQ(engine->load_loops_.size(), engine->transferWorkerCount());
    ASSERT_EQ(engine->evict_loops_.size(), engine->transferWorkerCount());
    for (size_t i = 0; i < engine->transferWorkerCount(); ++i) {
        check(engine->load_loops_[i]->crc_.get(), engine->evict_loops_[i]->crc_.get(), engine->crcSlotCount());
    }
}

TEST_F(BlockTreeCacheFactoryTest, LowerTiersRoundTripWithoutCrc) {
    const auto                               config    = makeSingleConfig();
    auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_plain_transfer");
    KVCacheConfig                            options;
    options.enable_memory_cache                             = true;
    options.memory_cache_size_mb                            = 1;
    options.enable_disk_cache                               = true;
    options.disk_cache_size_mb                              = 1;
    options.disk_cache_paths                                = disk_dir.path;
    options.disk_cache_buffered_io                          = true;
    options.memory_cache_max_descriptors_per_transfer_batch = 1;
    options.enable_crc                                      = false;

    auto cache = createBlockTreeCache(config, options, allocator);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    const auto& group = cache->groupSets().front();
    EXPECT_FALSE(group->crcEnabled());
    EXPECT_EQ(group->storageBytes(), group->payloadBytes());
    expectCrcServiceCreated(cache, false);
    auto blocks = block_tree_cache_test::allocateDeviceBlocksForTest(*group, 1);
    ASSERT_EQ(blocks.size(), 1u);
    const auto host = block_tree_cache_test::allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::EVICT);
    const auto disk = block_tree_cache_test::allocateBlockForTest(*group, Tier::DISK, BlockTreeRefType::EVICT);
    ASSERT_NE(host, NULL_BLOCK_IDX);
    ASSERT_NE(disk, NULL_BLOCK_IDX);

    const auto transfer = [&](TransferDescriptor descriptor) {
        const auto result =
            cache->executeTransfer(block_transfer_engine_test::makeTransferTask({std::move(descriptor)}));
        EXPECT_TRUE(result.buffer_safe);
        return result.ok();
    };
    std::vector<BlockInfo> buffers;
    const auto&            tag = group->groupTags().front();
    for (const int layer : config.backedLayerIdsForGroup(tag)) {
        const auto layer_buffers = allocator->convertIndexToBuffer(layer, tag, blocks.front().front());
        buffers.insert(buffers.end(), layer_buffers.begin(), layer_buffers.end());
    }
    ASSERT_FALSE(buffers.empty());
    const auto write = [&](uint8_t pattern) {
        for (const auto& buffer : buffers)
            writeDevicePattern(buffer.addr, buffer.size_bytes, pattern);
    };
    const auto verify = [&](uint8_t pattern) {
        for (const auto& buffer : buffers)
            expectDevicePattern(buffer.addr, buffer.size_bytes, pattern);
    };
    write(0x31);
    ASSERT_TRUE(transfer(TransferDescriptor::deviceToHost(0, blocks.front(), host)));
    write(0);
    ASSERT_TRUE(transfer(TransferDescriptor::hostToDevice(0, host, blocks.front())));
    verify(0x31);
    ASSERT_TRUE(transfer(TransferDescriptor::hostToDisk(0, host, disk)));
    write(0);
    ASSERT_TRUE(transfer(TransferDescriptor::diskToDevice(0, disk, blocks.front())));
    verify(0x31);
    group->unreferenceBlocks(Tier::DISK, {disk}, BlockTreeRefType::EVICT);
    group->unreferenceBlocks(Tier::HOST, {host}, BlockTreeRefType::EVICT);
    block_tree_cache_test::unreferenceDeviceBlocksForTest(*group, blocks);
}

TEST_F(BlockTreeCacheFactoryTest, LowerTiersRejectHostBackedDevicePool) {
    if (!CrcCopyWorkspace::available())
        GTEST_SKIP() << "CRC requires CUDA13";
    auto config                                  = makeHybridConfig();
    auto groups                                  = config.mainTopology().groups();
    groups.front().policy.memory_placement       = CacheMemoryPlacement::HOST_PINNED;
    groups.front().policy.charge_to_paged_budget = false;
    config.setTopology(0, std::move(groups), config.mainTopology().layers());
    KVCacheConfig options;
    options.enable_memory_cache  = true;
    options.memory_cache_size_mb = 1;
    EXPECT_THROW(planBlockTreeCacheLayout(config, options), std::invalid_argument);
    EXPECT_THROW(blockTreeTransferDeviceMemory(config, options), std::invalid_argument);
}

void verifyCrcLocalTierBudgets(int tokens_per_block = 64) {
    const auto   config        = test::makeSimpleMhaCacheConfig(2, 8, tokens_per_block, DataType::TYPE_FP16, 1, 8);
    const size_t payload_bytes = static_cast<size_t>(tokens_per_block) * 64;
    const size_t storage_bytes = CrcCopyWorkspace::encodedBytes(payload_bytes);
    for (const auto& [host_on, disk_on, buffered_io] :
         {std::array<bool, 3>{true, false, true}, {true, false, false}, {true, true, true}, {true, true, false}}) {
        SCOPED_TRACE("host=" + std::to_string(host_on) + " disk=" + std::to_string(disk_on)
                     + " buffered_io=" + std::to_string(buffered_io));
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_default_crc_budget");
        KVCacheConfig                            options;
        options.enable_memory_cache    = host_on;
        options.memory_cache_size_mb   = 1;
        options.enable_disk_cache      = disk_on;
        options.disk_cache_size_mb     = 1;
        options.disk_cache_paths       = disk_dir.path;
        options.disk_cache_buffered_io = buffered_io;
        auto cache                     = createBlockTreeCache(config, options, allocator);
        ASSERT_NE(cache, nullptr);
        ASSERT_EQ(cache->groupSets().size(), 1u);
        EXPECT_EQ(cache->transfer_dispatcher_->per_rank_engine_->crcSlotCount(), 8u);

        ASSERT_NO_FATAL_FAILURE(expectCrcServiceCreated(cache, true));
        const auto& group = cache->groupSets().front();
        ASSERT_EQ(group->payloadBytes(), payload_bytes);
        EXPECT_TRUE(group->crcEnabled());
        EXPECT_EQ(group->storageBytes(), storage_bytes);
        const auto& engine              = cache->transfer_dispatcher_->per_rank_engine_;
        size_t      actual_device_bytes = 0;
        for (const auto* owners : {&engine->load_loops_, &engine->evict_loops_}) {
            ASSERT_EQ(owners->size(), cache->config().transfer_worker_count);
            for (const auto& owner : *owners) {
                ASSERT_NE(owner, nullptr);
                ASSERT_NE(owner->crc_, nullptr);
                for (const auto& entry : owner->crc_->slots_) {
                    ASSERT_EQ(entry.second.size(), engine->crcSlotCount());
                    for (const auto& slot : entry.second) {
                        ASSERT_NE(slot.copy, nullptr);
                        actual_device_bytes += slot.copy->deviceMemoryBytes();
                    }
                }
            }
        }
        EXPECT_GT(actual_device_bytes, 0u);
        EXPECT_EQ(blockTreeCrcWorkspaceBytes(config, options), actual_device_bytes);
        const bool   direct_io       = disk_on && !buffered_io;
        const size_t expected_stride = direct_io ? ((storage_bytes + 4095) / 4096) * 4096 : storage_bytes;
        // Each lower tier has its own 1 MiB budget, including one reserved block.
        const size_t expected_usable = (1024u * 1024u) / expected_stride - 1;
        ASSERT_EQ(group->hostPool() != nullptr, host_on);
        ASSERT_EQ(group->diskPool() != nullptr, disk_on);
        if (host_on) {
            EXPECT_EQ(group->hostPool()->payloadBytes(), payload_bytes);
            EXPECT_EQ(group->hostPool()->strideBytes(), expected_stride);
            EXPECT_EQ(group->hostPool()->totalBlocksNum(), expected_usable);
            EXPECT_EQ(group->hostPool()->freeBlocksNum(), expected_usable);
        }
        if (disk_on) {
            EXPECT_EQ(group->diskPool()->payloadBytes(), payload_bytes);
            EXPECT_EQ(group->diskPool()->strideBytes(), expected_stride);
            EXPECT_EQ(group->diskPool()->totalBlocksNum(), expected_usable);
            EXPECT_EQ(group->diskPool()->freeBlocksNum(), expected_usable);
            const auto&  engine         = cache->transfer_dispatcher_->per_rank_engine_;
            const size_t staging_stride = ((storage_bytes + 4095) / 4096) * 4096;
            size_t       staging_bytes  = 0;
            ASSERT_EQ(engine->load_loops_.size(), cache->config().transfer_worker_count);
            ASSERT_EQ(engine->evict_loops_.size(), cache->config().transfer_worker_count);
            for (const auto& owner : engine->load_loops_) {
                ASSERT_NE(owner, nullptr);
                const auto& pool = owner->staging_.pools.at(CacheGroupType::FULL);
                ASSERT_NE(pool, nullptr);
                EXPECT_EQ(owner->staging_.pools.count(CacheGroupType::SWA), 0u);
                EXPECT_EQ(owner->staging_.pools.count(CacheGroupType::LINEAR), 0u);
                EXPECT_EQ(pool->stride_bytes_, staging_stride);
                staging_bytes += pool->block_count_ * pool->stride_bytes_;
            }
            EXPECT_EQ(staging_bytes, cache->config().device_disk_staging_block_count * staging_stride);
            for (const auto& owner : engine->evict_loops_) {
                EXPECT_TRUE(owner->staging_.pools.empty());
            }
        }

        // Two adjacent records catch footer writes that overlap the next compact slot.
        const auto device_blocks = block_tree_cache_test::allocateDeviceBlocksForTest(*group, 2);
        ASSERT_EQ(device_blocks.size(), 2u);
        std::vector<BlockIdxType>       host_blocks, disk_blocks;
        std::vector<TransferDescriptor> stores, loads, disk_stores, disk_loads;
        for (const auto& blocks : device_blocks) {
            ASSERT_EQ(blocks.size(), 1u);
            if (host_on) {
                host_blocks.push_back(
                    block_tree_cache_test::allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::EVICT));
                ASSERT_NE(host_blocks.back(), NULL_BLOCK_IDX);
                const auto buffer = group->hostPool()->blockBuffer(host_blocks.back());
                EXPECT_EQ(reinterpret_cast<uintptr_t>(buffer.addr) % (direct_io ? 4096u : 16u), 0u);
                std::memset(buffer.addr, 0xa5, buffer.stride_bytes);
                stores.push_back(TransferDescriptor::deviceToHost(0, blocks, host_blocks.back()));
                loads.push_back(TransferDescriptor::hostToDevice(0, host_blocks.back(), blocks));
            }
            if (disk_on) {
                disk_blocks.push_back(
                    block_tree_cache_test::allocateBlockForTest(*group, Tier::DISK, BlockTreeRefType::EVICT));
                ASSERT_NE(disk_blocks.back(), NULL_BLOCK_IDX);
                if (host_on) {
                    disk_stores.push_back(TransferDescriptor::hostToDisk(0, host_blocks.back(), disk_blocks.back()));
                    disk_loads.push_back(TransferDescriptor::diskToDevice(0, disk_blocks.back(), blocks));
                }
            }
        }
        if (host_on) {
            const auto first  = reinterpret_cast<uintptr_t>(group->hostPool()->blockBuffer(host_blocks[0]).addr);
            const auto second = reinterpret_cast<uintptr_t>(group->hostPool()->blockBuffer(host_blocks[1]).addr);
            EXPECT_EQ(std::max(first, second) - std::min(first, second), expected_stride);
        }
        const auto target_group = allocator->allCacheGroups().front();
        const auto visit        = [&](bool verify, bool clear = false) {
            for (size_t index = 0; index < device_blocks.size(); ++index) {
                for (int layer = 0; layer < 2; ++layer) {
                    auto*         addr  = target_group->convertIndexToAddr(layer, device_blocks[index].front()).kv_addr;
                    const size_t  bytes = target_group->config().kvBlockStrideBytes();
                    const uint8_t pattern = clear ? 0 : 0x31 + index * 0x20 + layer * 7;
                    if (verify) {
                        expectDevicePattern(addr, bytes, pattern);
                    } else {
                        writeDevicePattern(addr, bytes, pattern);
                    }
                }
            }
        };
        ASSERT_NO_FATAL_FAILURE(visit(false));
        // Device-to-disk admits one descriptor per transfer; both adjacent records remain allocated.
        for (const auto& store : stores) {
            ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask({store})).ok());
        }
        if (host_on && disk_on) {
            ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask(disk_stores)).ok());
        }
        ASSERT_NO_FATAL_FAILURE(visit(false, true));
        ASSERT_TRUE(
            cache->executeTransfer(block_transfer_engine_test::makeTransferTask(disk_on ? disk_loads : loads)).ok());
        ASSERT_NO_FATAL_FAILURE(visit(true));
        if (disk_on) {
            EXPECT_EQ(group->diskPool()->writeBytes(), 2 * expected_stride);
            EXPECT_EQ(group->diskPool()->readBytes(), 2 * expected_stride);
            if (expected_stride > storage_bytes) {
                AlignedHostMemory record(expected_stride, 4096, "crc_config_disk_padding_test");
                for (const auto block : disk_blocks) {
                    ASSERT_EQ(group->diskPool()->read(block, record.data(), expected_stride), BlockIOStatus::OK);
                    EXPECT_TRUE(std::all_of(record.data() + storage_bytes,
                                            record.data() + expected_stride,
                                            [](uint8_t byte) { return byte == 0xa5; }));
                }
            }
        }
        for (const auto block : host_blocks) {
            group->unreferenceBlocks(Tier::HOST, {block}, BlockTreeRefType::EVICT);
        }
        for (const auto block : disk_blocks) {
            group->unreferenceBlocks(Tier::DISK, {block}, BlockTreeRefType::EVICT);
        }
        block_tree_cache_test::unreferenceDeviceBlocksForTest(*group, device_blocks);
    }
}

TEST_F(BlockTreeCacheFactoryTest, DefaultCrcAtPageBoundaryUsesEncodedStrideInLocalTierBudgets) {
    ASSERT_TRUE(KVCacheConfig{}.enable_crc);
    if (!CrcCopyWorkspace::available())
        GTEST_SKIP() << "CRC requires CUDA13";
    ASSERT_NO_FATAL_FAILURE(verifyCrcLocalTierBudgets());
    ASSERT_NO_FATAL_FAILURE(verifyCrcLocalTierBudgets(4));
}

void verifyLocalTierIntegrityProtection() {
    const auto config = makeSingleConfig();
    for (const Tier tier : {Tier::HOST, Tier::DISK}) {
        SCOPED_TRACE(tier == Tier::HOST ? "host-only" : "host-and-disk");
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_default_crc_transfer");
        KVCacheConfig                            options;
        options.enable_memory_cache    = true;
        options.memory_cache_size_mb   = 1;
        options.enable_disk_cache      = tier == Tier::DISK;
        options.disk_cache_size_mb     = 1;
        options.disk_cache_paths       = disk_dir.path;
        options.disk_cache_buffered_io = true;
        auto cache                     = createBlockTreeCache(config, options, allocator);
        ASSERT_NE(cache, nullptr);
        ASSERT_EQ(cache->groupSets().size(), 1u);
        const auto& group = cache->groupSets().front();
        EXPECT_TRUE(group->crcEnabled());
        const auto device_blocks = block_tree_cache_test::allocateDeviceBlocksForTest(*group, 1);
        ASSERT_EQ(device_blocks.size(), 1u);
        ASSERT_EQ(device_blocks.front().size(), 1u);
        const BlockIdxType lower_block =
            block_tree_cache_test::allocateBlockForTest(*group, tier, BlockTreeRefType::EVICT);
        ASSERT_NE(lower_block, NULL_BLOCK_IDX);
        const BlockIdxType host_block =
            tier == Tier::HOST ?
                lower_block :
                block_tree_cache_test::allocateBlockForTest(*group, Tier::HOST, BlockTreeRefType::EVICT);
        ASSERT_NE(host_block, NULL_BLOCK_IDX);
        const auto   device_block = device_blocks.front().front();
        const auto   target_group = allocator->allCacheGroups().front();
        const size_t layer_bytes  = target_group->config().kvBlockStrideBytes();
        auto*        first_layer  = static_cast<uint8_t*>(target_group->convertIndexToAddr(0, device_block).kv_addr);
        auto*        second_layer = static_cast<uint8_t*>(target_group->convertIndexToAddr(1, device_block).kv_addr);
        writeDevicePattern(first_layer, layer_bytes, 0x35);
        writeDevicePattern(second_layer, layer_bytes, 0x79);
        const auto store = TransferDescriptor::deviceToHost(group->groupSetId(), device_blocks.front(), host_block);
        const auto load =
            tier == Tier::HOST ?
                TransferDescriptor::hostToDevice(group->groupSetId(), lower_block, device_blocks.front()) :
                TransferDescriptor::diskToDevice(group->groupSetId(), lower_block, device_blocks.front());
        ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask({store})).ok());
        if (tier == Tier::DISK) {
            const auto evict = TransferDescriptor::hostToDisk(group->groupSetId(), host_block, lower_block);
            ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask({evict})).ok());
        }

        std::vector<uint8_t> record(group->storageBytes());
        if (tier == Tier::HOST) {
            std::memcpy(record.data(), group->hostPool()->blockBuffer(lower_block).addr, record.size());
        } else {
            ASSERT_EQ(group->diskPool()->read(lower_block, record.data(), record.size()), BlockIOStatus::OK);
        }
        ASSERT_EQ(record.front(), 0x35);
        record.front() ^= 0xff;
        const auto writeRecord = [&] {
            if (tier == Tier::HOST) {
                std::memcpy(group->hostPool()->blockBuffer(lower_block).addr, record.data(), record.size());
            } else {
                ASSERT_EQ(group->diskPool()->write(lower_block, record.data(), record.size()), BlockIOStatus::OK);
            }
        };
        ASSERT_NO_FATAL_FAILURE(writeRecord());
        writeDevicePattern(first_layer, layer_bytes, 0);
        writeDevicePattern(second_layer, layer_bytes, 0);
        const auto result = cache->executeTransfer(block_transfer_engine_test::makeTransferTask({load}));
        EXPECT_FALSE(result.ok());
        EXPECT_EQ(result.copy_error, CacheCopyError::CRC_MISMATCH);
        record.front() ^= 0xff;
        ASSERT_NO_FATAL_FAILURE(writeRecord());
        ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask({load})).ok());
        expectDevicePattern(first_layer, layer_bytes, 0x35);
        expectDevicePattern(second_layer, layer_bytes, 0x79);
        group->unreferenceBlocks(tier, {lower_block}, BlockTreeRefType::EVICT);
        if (tier == Tier::DISK)
            group->unreferenceBlocks(Tier::HOST, {host_block}, BlockTreeRefType::EVICT);
        block_tree_cache_test::unreferenceDeviceBlocksForTest(*group, device_blocks);
    }
}

TEST_F(BlockTreeCacheFactoryTest, LocalTierTransfersRejectCorruptedRecords) {
    if (!CrcCopyWorkspace::available())
        GTEST_SKIP() << "CRC requires CUDA13";
    ASSERT_NO_FATAL_FAILURE(verifyLocalTierIntegrityProtection());
}

TEST_F(BlockTreeCacheFactoryTest, DeviceOnlyDoesNotCreateEncodedStorage) {
    const auto config    = makeSingleConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    for (bool enable_crc : {false, true}) {
        SCOPED_TRACE(enable_crc);
        KVCacheConfig options;
        options.enable_memory_cache = false;
        options.enable_disk_cache   = false;
        auto cache                  = createBlockTreeCache(config, options, allocator);
        ASSERT_NE(cache, nullptr);
        ASSERT_NO_FATAL_FAILURE(expectCrcServiceCreated(cache, false));
        for (const auto& group : cache->groupSets()) {
            EXPECT_FALSE(group->crcEnabled());
            EXPECT_EQ(group->storageBytes(), group->payloadBytes());
            EXPECT_EQ(group->hostPool(), nullptr);
            EXPECT_EQ(group->diskPool(), nullptr);
        }
    }
}

namespace {

size_t crcDeviceBytes(const BlockTreeCachePtr& cache) {
    const auto& engine = cache->transfer_dispatcher_->per_rank_engine_;
    size_t      bytes  = 0;
    const auto  append = [&](const CrcCopyExecutor* service) {
        if (service)
            for (const auto& [device, slots] : service->slots_)
                for (const auto& slot : slots)
                    bytes += slot.copy->deviceMemoryBytes();
    };
    for (const auto& loop : engine->load_loops_)
        append(loop->crc_.get());
    for (const auto& loop : engine->evict_loops_)
        append(loop->crc_.get());
    return bytes;
}

}  // namespace

TEST_F(BlockTreeCacheFactoryTest, TransferMemoryBudgetMatchesActualCrcServices) {
    if (!CrcCopyWorkspace::available())
        GTEST_SKIP() << "CRC requires CUDA13";
    for (const auto& config : {makeSingleConfig(),
                               makeHeterogeneousMtpConfig(),
                               makeCompatibleFullGroupsConfig(),
                               makeTierRatioConfig(),
                               test::makeSimpleMhaCacheConfig(2, 8, 4, DataType::TYPE_INT8, 1, 8)}) {
        for (const bool disk : {false, true}) {
            SCOPED_TRACE("groups=" + std::to_string(config.mainTopology().groups().size())
                         + " disk=" + std::to_string(disk));
            KVCacheConfig                            options;
            block_transfer_engine_test::TempDirGuard directory("crc_transfer_memory_budget");
            options.enable_memory_cache                             = true;
            options.memory_cache_size_mb                            = 1;
            options.enable_disk_cache                               = disk;
            options.disk_cache_size_mb                              = 1;
            options.disk_cache_paths                                = directory.path;
            options.block_tree_transfer_worker_count                = 2;
            options.memory_cache_max_descriptors_per_transfer_batch = 8;
            options.disk_cache_staging_block_count                  = 128;
            const auto estimate  = blockTreeTransferDeviceMemory(config, options);
            auto       allocator = initAllocator<CoordinatorCacheManager>(config);
            auto       cache     = createBlockTreeCache(config, options, allocator);
            ASSERT_NE(cache, nullptr);
            EXPECT_GT(estimate, 0u);
            EXPECT_EQ(estimate, crcDeviceBytes(cache));
        }
    }
}

TEST_F(BlockTreeCacheFactoryTest, CrcBatchFitsOneSlotAtExactBudget) {
    if (!CrcCopyWorkspace::available())
        GTEST_SKIP() << "CRC requires CUDA13";
    const auto    config = makeSingleConfig();
    KVCacheConfig options;
    options.enable_memory_cache                             = true;
    options.memory_cache_size_mb                            = 1;
    options.memory_cache_max_descriptors_per_transfer_batch = 32;
    auto layout                                             = planBlockTreeCacheLayout(config, options);
    ASSERT_NE(layout, nullptr);
    layout->crc_workspaces.batch_size     = 8;
    layout->crc_workspaces.slots_per_loop = 1;
    auto allocator                        = initAllocator<CoordinatorCacheManager>(config);
    auto cache = createBlockTreeCache(config, options, allocator, {}, nullptr, nullptr, nullptr, layout);
    ASSERT_NE(cache, nullptr);
    const auto budget = crcDeviceBytes(cache);
    ASSERT_GT(budget, 0u);
    const auto exact = planBlockTreeCrcWorkspaces(config, options, budget);
    EXPECT_EQ(exact.device_bytes, budget);
    EXPECT_EQ(exact.batch_size, 8u);
    EXPECT_EQ(exact.slots_per_loop, 1u);
    const auto smaller = planBlockTreeCrcWorkspaces(config, options, budget - 1);
    EXPECT_LT(smaller.batch_size, 8u);
    EXPECT_LT(smaller.device_bytes, budget);
}

TEST_F(BlockTreeCacheFactoryTest, AutomaticKvBudgetSubtractsCrcAlongsideRuntimeReservation) {
    if (!CrcCopyWorkspace::available())
        GTEST_SKIP() << "CRC requires CUDA13";
    const auto    config = makeSingleConfig();
    ModelConfig   model;
    RuntimeConfig runtime;
    KVCacheConfig options;
    options.enable_memory_cache    = true;
    options.memory_cache_size_mb   = 1;
    options.memory_cache_max_descriptors_per_transfer_batch = 1;
    const auto       crc_bytes     = blockTreeTransferDeviceMemory(config, options);
    const auto       runtime_bytes = MemoryEvaluationHelper::getDefaultRuntimeMemorySize(runtime, {}, model);
    constexpr size_t kv_bytes      = 128u << 20;
    ASSERT_GT(getGpuExecStatus().device_memory_status.available_bytes, runtime_bytes + crc_bytes + kv_bytes);
    const auto no_warmup_budget = MemoryEvaluationHelper::getKVCacheMemorySize(
        runtime, options, model, {}, std::nullopt, std::nullopt, crc_bytes);
    EXPECT_EQ(CacheConfigCreator::computeLocalBlockNum(config, model, runtime, options, {}),
              no_warmup_budget / config.totalAllModulesBlockSizeBytes());
    const WarmUpResult measured{runtime_bytes + crc_bytes + kv_bytes, 0};
    const auto         blocks = CacheConfigCreator::computeLocalBlockNum(config, model, runtime, options, {}, measured);
    EXPECT_EQ(blocks, kv_bytes / config.totalAllModulesBlockSizeBytes());
    options.enable_memory_cache = false;
    const auto without_crc = CacheConfigCreator::computeLocalBlockNum(config, model, runtime, options, {}, measured);
    EXPECT_GT(without_crc, blocks);
    options.enable_memory_cache = true;
    options.kv_cache_mem_mb = 64;
    EXPECT_EQ(CacheConfigCreator::computeLocalBlockNum(config, model, runtime, options, {}, measured),
              (64u << 20) / config.totalAllModulesBlockSizeBytes());
    options.kv_cache_mem_mb = 0;
    options.test_block_num  = 8;
    EXPECT_EQ(CacheConfigCreator::computeLocalBlockNum(config, model, runtime, options, {}, measured), 8u);
    options.test_block_num = 0;
    const WarmUpResult too_small{runtime_bytes + crc_bytes, 0};
    EXPECT_ANY_THROW(CacheConfigCreator::computeLocalBlockNum(config, model, runtime, options, {}, too_small));
}

TEST_F(BlockTreeCacheFactoryTest, Qwen7bBlock64FitsCrcToAutomaticAndExplicitKvBudgets) {
    if (!CrcCopyWorkspace::available())
        GTEST_SKIP() << "CRC requires CUDA13";
    // Qwen-7B TP1 BF16: 32 layers, 32 KV heads, head size 128, block 64.
    auto          config = test::makeSimpleMhaCacheConfig(32, 2, 64, DataType::TYPE_BF16, 32, 128);
    KVCacheConfig options;
    options.enable_memory_cache  = true;
    options.memory_cache_size_mb = 128;
    EXPECT_EQ(config.totalAllModulesBlockSizeBytes(), 32u << 20);
    const auto default_crc_bytes = blockTreeTransferDeviceMemory(config, options);
    EXPECT_GT(default_crc_bytes, size_t{16} << 30);
    const auto two_slot_budget = default_crc_bytes / kDefaultCrcSlotsPerWorkLoop * 2;
    const auto two_slot_plan   = planBlockTreeCrcWorkspaces(config, options, two_slot_budget);
    EXPECT_EQ(two_slot_plan.batch_size, 32u);
    EXPECT_EQ(two_slot_plan.slots_per_loop, 2u);
    EXPECT_EQ(two_slot_plan.device_bytes, two_slot_budget);

    const auto minimum_crc = planBlockTreeCrcWorkspaces(config, options, 0);
    ASSERT_GT(minimum_crc.device_bytes, 0u);
    EXPECT_EQ(minimum_crc.batch_size, 1u);
    EXPECT_EQ(minimum_crc.slots_per_loop, 1u);
    ModelConfig      model;
    RuntimeConfig    runtime;
    const auto       runtime_bytes = MemoryEvaluationHelper::getDefaultRuntimeMemorySize(runtime, {}, model);
    constexpr size_t kv_bytes      = 128u << 20;
    const WarmUpResult measured{runtime_bytes + minimum_crc.device_bytes + kv_bytes, 0};
    if (getGpuExecStatus().device_memory_status.available_bytes < measured.device_reserved_bytes)
        GTEST_SKIP() << "requires enough free GPU memory for minimum Qwen-7B CRC workspaces";
    auto layout = planBlockTreeCacheLayout(config, options);
    ASSERT_NE(layout, nullptr);
    const auto blocks = CacheConfigCreator::computeLocalBlockNum(
        config, model, runtime, options, {}, measured, std::nullopt, &layout->crc_workspaces);
    EXPECT_EQ(blocks, 4u);
    EXPECT_EQ(layout->crc_workspaces.device_bytes, minimum_crc.device_bytes);
    EXPECT_EQ(layout->crc_workspaces.batch_size, 1u);
    EXPECT_EQ(layout->crc_workspaces.slots_per_loop, 1u);

    options.kv_cache_mem_mb = 128;
    BlockTreeCrcWorkspacePlan explicit_plan;
    EXPECT_EQ(CacheConfigCreator::computeLocalBlockNum(
                  config, model, runtime, options, {}, measured, std::nullopt, &explicit_plan),
              4u);
    EXPECT_EQ(explicit_plan.device_bytes, minimum_crc.device_bytes);
    const WarmUpResult too_small{measured.device_reserved_bytes - 1, 0};
    EXPECT_ANY_THROW(CacheConfigCreator::computeLocalBlockNum(
        config, model, runtime, options, {}, too_small, std::nullopt, &explicit_plan));

    config.finalizeBlockNums(blocks, runtime);
    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    auto cache     = createBlockTreeCache(config, options, allocator, {}, nullptr, nullptr, nullptr, layout);
    ASSERT_NE(cache, nullptr);
    EXPECT_EQ(crcDeviceBytes(cache), layout->crc_workspaces.device_bytes);
    EXPECT_LE(blocks * config.totalAllModulesBlockSizeBytes() + crcDeviceBytes(cache),
              measured.device_reserved_bytes - runtime_bytes);
}

}  // namespace rtp_llm
