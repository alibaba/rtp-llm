#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheFactory.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/FullCacheManager.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/AlignedHostMemory.h"
#include "rtp_llm/cpp/cache/DeviceBlockPoolConfigHelper.h"
#include "rtp_llm/cpp/cache/LinearCacheManager.h"
#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/SWAGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/PerRankBlockTransferEngine.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/DeviceHostTransferExecutor.h"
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
    target.mtp_sub_configs.push_back(target.mergeMTPModule(draft, /*module_index=*/0, target.layer_num));
    target.mtp_sub_configs.push_back(target.mergeMTPModule(draft, /*module_index=*/1, target.layer_num));
    return target;
}

CacheConfig makeSwaConfig(int block_size = 4) {
    CacheConfig config;
    config.dtype              = DataType::TYPE_FP16;
    config.layer_num          = 2;
    config.seq_size_per_block = block_size;

    auto spec = test::makeResolvedMhaSpec(
        DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/8, /*seq_size_per_block=*/block_size);
    auto policy                = defaultCacheGroupPolicy(CacheGroupType::SWA);
    policy.enable_prefix_reuse = true;
    policy.sliding_window_size = 128;
    const size_t stride        = spec->block_size_bytes();
    test::configureIndexedTestGroups(config, {spec}, {{0, 1}}, {CacheGroupType::SWA}, {policy});
    config.setGroupBlockLayout({"group0"}, {8}, {stride}, {0});
    return config;
}

CacheConfig makeHybridConfig(bool disable_linear_reuse = false) {
    CacheConfig config;
    config.dtype              = DataType::TYPE_FP16;
    config.layer_num          = 4;
    config.seq_size_per_block = 4;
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
                                     {linear_spec, full_spec},
                                     {{1, 3}, {0, 2}},
                                     {CacheGroupType::LINEAR, CacheGroupType::FULL},
                                     {linear_policy, full_policy});

    const size_t linear_stride = linear_spec->block_size_bytes();
    const size_t full_stride   = full_spec->block_size_bytes();
    config.setGroupBlockLayout({"group0", "group1"}, {8, 8}, {linear_stride, full_stride}, {0, 0});
    return config;
}

CacheConfig makeIndependentWatermarkConfig() {
    CacheConfig config = makeHybridConfig();

    const std::shared_ptr<const KVCacheSpec>& linear_spec     = config.group("group0").spec;
    const std::shared_ptr<const KVCacheSpec>& full_spec       = config.group("group1").spec;
    const CacheGroupPolicy                    linear_policy   = config.group("group0").policy;
    const CacheGroupPolicy                    full_policy     = config.group("group1").policy;
    const size_t                              linear_stride   = config.group("group0").kvBlockStrideBytes();
    const size_t                              full_stride     = config.group("group1").kvBlockStrideBytes();
    std::vector<KVCacheSpecPtr>               reordered_specs = {
        full_spec->clone(),
        linear_spec->clone(),
    };

    // Put FULL before LINEAR to check watermark tracking for each group set.
    // Each group owns an independent device pool.
    test::configureIndexedTestGroups(config,
                                     reordered_specs,
                                     {{0, 2}, {1, 3}},
                                     {CacheGroupType::FULL, CacheGroupType::LINEAR},
                                     {full_policy, linear_policy});
    config.setGroupBlockLayout({"group0", "group1"}, {8, 8}, {full_stride, linear_stride}, {0, 0});
    return config;
}

CacheConfig makeTierRatioConfig() {
    CacheConfig config;
    config.dtype              = DataType::TYPE_FP16;
    config.layer_num          = 4;
    config.seq_size_per_block = 4;
    auto full_spec            = test::makeResolvedMhaSpec(DataType::TYPE_FP16, 1, 8, 4);
    auto swa_spec             = test::makeResolvedMhaSpec(DataType::TYPE_FP16, 1, 16, 4);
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
        {full_spec, swa_spec, swa_spec->clone(), linear_spec},
        {{0}, {1}, {2}, {3}},
        {CacheGroupType::FULL, CacheGroupType::SWA, CacheGroupType::FULL, CacheGroupType::LINEAR},
        {full_policy, swa_policy, full_policy, linear_policy});
    config.setGroupBlockLayout({"group0", "group1", "group2", "group3"},
                               {40, 10, 40, 100},
                               {full_spec->block_size_bytes(),
                                swa_spec->block_size_bytes(),
                                swa_spec->block_size_bytes(),
                                linear_spec->block_size_bytes()},
                               {0, 0, 0, 0});
    return config;
}

CacheConfig makeDifferentFullGroupsConfig(uint32_t second_seq_size_per_block, CpBlockSliceMode second_cp_slice) {
    CacheConfig config;
    config.dtype              = DataType::TYPE_FP16;
    config.layer_num          = 2;
    config.seq_size_per_block = 4;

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
                                     {first, second},
                                     {{0}, {1}},
                                     {CacheGroupType::FULL, CacheGroupType::FULL},
                                     {first_policy, second_policy});

    const size_t first_stride  = first->block_size_bytes();
    const size_t second_stride = second->block_size_bytes();
    config.setGroupBlockLayout({"group0", "group1"}, {9, 7}, {first_stride, second_stride}, {0, 0});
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
    config.dtype              = DataType::TYPE_FP16;
    config.layer_num          = 2;
    config.seq_size_per_block = 4;

    auto first = test::makeResolvedMhaSpec(
        DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/8, /*seq_size_per_block=*/4);
    auto second = test::makeResolvedMhaSpec(
        DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/8, /*seq_size_per_block=*/4);
    auto first_policy  = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto second_policy = defaultCacheGroupPolicy(CacheGroupType::FULL);
    test::configureIndexedTestGroups(config,
                                     {first, second},
                                     {{0}, {1}},
                                     {CacheGroupType::FULL, CacheGroupType::FULL},
                                     {first_policy, second_policy});

    const size_t stride = first->block_size_bytes();
    config.setGroupBlockLayout({"group0", "group1"}, {8, 8}, {stride, stride}, {0, 0});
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
    config.dtype              = DataType::TYPE_FP16;
    config.layer_num          = 2;
    config.seq_size_per_block = 4;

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
        config, {first, second}, {{0}, {1}}, {CacheGroupType::SWA, CacheGroupType::SWA}, {first_policy, second_policy});

    const size_t stride = first->block_size_bytes();
    config.setGroupBlockLayout({"group0", "group1"}, {8, 8}, {stride, stride}, {0, 0});
    return config;
}

CacheConfig makeCompatibleLinearGroupsConfig(uint32_t second_active_tail_blocks) {
    CacheConfig config;
    config.dtype              = DataType::TYPE_FP16;
    config.layer_num          = 2;
    config.seq_size_per_block = 4;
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
                                     {first, second},
                                     {{0}, {1}},
                                     {CacheGroupType::LINEAR, CacheGroupType::LINEAR},
                                     {first_policy, second_policy});

    const size_t stride = first->block_size_bytes();
    config.setGroupBlockLayout({"group0", "group1"}, {8, 8}, {stride, stride}, {0, 0});
    return config;
}

CacheConfig makeReusableGroupsAroundDisabledConfig() {
    CacheConfig config;
    config.dtype              = DataType::TYPE_FP16;
    config.layer_num          = 3;
    config.seq_size_per_block = 4;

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
        config, specs, {{0}, {1}, {2}}, {CacheGroupType::FULL, CacheGroupType::FULL, CacheGroupType::FULL}, policies);

    const size_t stride = config.group("group0").spec->block_size_bytes();
    config.setGroupBlockLayout({"group0", "group1", "group2"}, {8, 8, 8}, {stride, stride, stride}, {0, 0, 0});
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

    std::vector<SingleTypeCacheManagerPtr> cacheGroups() const override {
        return exposed_groups_.empty() ? CoordinatorCacheManager::cacheGroups() : exposed_groups_;
    }

    void reversePoolOrder() {
        exposed_pools_ = CoordinatorCacheManager::groupBlockPools();
        std::reverse(exposed_pools_.begin(), exposed_pools_.end());
    }
    const std::vector<DeviceBlockPoolPtr>& groupBlockPools() const override {
        return exposed_pools_.empty() ? CoordinatorCacheManager::groupBlockPools() : exposed_pools_;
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
        tags.push_back(config.topology().groupTags().at(group_id));
    }
    return tags;
}

void expectTargetGroupsBoundByTag(const BlockTreeCachePtr& cache, const CoordinatorCacheManagerPtr& allocator) {
    ASSERT_NE(cache, nullptr);
    const auto groups = allocator->cacheGroups();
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
    resource->initGroups(config.topologyPtr());
    resource->setBatchCacheKeys(0, CacheKeysType{key});

    std::vector<BlockIdxType> blocks(static_cast<size_t>(config.groupNums()), NULL_BLOCK_IDX);
    const auto                groups = allocator->cacheGroups();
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
    const auto groups = allocator->cacheGroups();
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
    bool submit(Task task) override {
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

TEST(BlockTreeCacheFactoryUtilityTest, HostTierBlockCountsRebalanceLinearCapForHostPrefixSource) {
    // Qwen4 hybrid layout: LINEAR (113 blks x 108 MiB) + FULL host_prefix_source (1188 blks x 3.2 MiB)
    // with 24 GiB Host RAM and enable_memory_cache=1.
    constexpr size_t kMiB           = 1024UL * 1024UL;
    constexpr size_t kBudgetBytes   = 24UL * 1024UL * kMiB;
    constexpr size_t kLinearStride  = 108UL * kMiB;
    constexpr size_t kFullStride    = 3276800UL;  // 3.125 MiB (~3.2 MiB)
    const std::vector<size_t>         device_blocks = {113, 1188};
    const std::vector<size_t>         pool_strides  = {kLinearStride, kFullStride};
    const std::vector<CacheGroupType> group_types   = {CacheGroupType::LINEAR, CacheGroupType::FULL};

    // With has_host_source=true: LINEAR capped at <= 20% (>= 2 blocks) and FULL gets >= 75% (actual ~80%).
    const auto rebalanced =
        computeHostTierBlockCounts(kBudgetBytes, device_blocks, pool_strides, group_types, /*has_host_source=*/true);
    ASSERT_EQ(rebalanced.size(), 2u);
    EXPECT_GE(rebalanced[0], 2u);
    EXPECT_GE(rebalanced[1], 2u);
    const size_t linear_bytes = rebalanced[0] * kLinearStride;
    const size_t full_bytes   = rebalanced[1] * kFullStride;
    EXPECT_LE(linear_bytes + full_bytes, kBudgetBytes);
    EXPECT_LE(linear_bytes * 100, kBudgetBytes * 20);
    EXPECT_GE(full_bytes * 100, kBudgetBytes * 75);

    // Without host_prefix_source: identical to legacy proportional computeTierBlockCounts.
    const auto legacy =
        computeHostTierBlockCounts(kBudgetBytes, device_blocks, pool_strides, group_types, /*has_host_source=*/false);
    EXPECT_EQ(legacy, computeTierBlockCounts(kBudgetBytes, device_blocks, pool_strides));

    // Small-budget floor: when 2 * linear_stride > 20%, LINEAR still keeps >= 2 blocks.
    const size_t small_budget = 4 * kLinearStride;  // 20% = 0.8 * stride < 2 * stride
    const auto   small_counts =
        computeHostTierBlockCounts(small_budget, device_blocks, pool_strides, group_types, /*has_host_source=*/true);
    EXPECT_EQ(small_counts[0], 2u);
    EXPECT_GE(small_counts[1], 2u);
    EXPECT_LE(small_counts[0] * kLinearStride + small_counts[1] * kFullStride, small_budget);

    // Already-small LINEAR share (< 20% proportional) must NOT be inflated above proportional.
    const auto small_linear = computeHostTierBlockCounts(
        kBudgetBytes, {20, 1000}, {kFullStride, kFullStride}, group_types, /*has_host_source=*/true);
    EXPECT_EQ(small_linear, computeTierBlockCounts(kBudgetBytes, {20, 1000}, {kFullStride, kFullStride}));
}

TEST_F(BlockTreeCacheFactoryTest, FactoryConsumesNegotiatedBlockCounts) {
    const auto    config = makeSingleConfig();
    block_transfer_engine_test::TempDirGuard disk_dir("negotiated_tier_counts");
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_memory_cache  = true;
    kv_cache_config.memory_cache_size_mb = 1;
    kv_cache_config.enable_disk_cache      = true;
    kv_cache_config.disk_cache_size_mb     = 1;
    kv_cache_config.disk_cache_paths       = disk_dir.path;
    kv_cache_config.disk_cache_buffered_io = true;
    auto layout                          = planBlockTreeCacheLayout(config, kv_cache_config);
    ASSERT_NE(layout, nullptr);
    ASSERT_EQ(layout->sizing.group_sets.size(), 1u);
    EXPECT_EQ(layout->sizing.group_sets[0].first_tag, config.groups().front().tag);
    EXPECT_EQ(layout->sizing.group_sets[0].pool_stride, layout->backing_layouts[0].pool_stride);
    EXPECT_EQ(layout->sizing.host_budget_bytes, 1024u * 1024u);
    layout->block_nums.emplace();
    layout->block_nums->host[blockTreeSetKey(CacheGroupType::FULL)] = 5;
    layout->block_nums->disk[blockTreeSetKey(CacheGroupType::FULL)] = 7;

    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    auto cache     = createBlockTreeCache(
        config, kv_cache_config, allocator, ParallelismConfig{}, nullptr, nullptr, nullptr, layout);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    ASSERT_NE(cache->groupSets().front()->hostPool(), nullptr);
    EXPECT_EQ(cache->groupSets().front()->hostPool()->totalBlocksNum(), 4u);
    ASSERT_NE(cache->groupSets().front()->diskPool(), nullptr);
    EXPECT_EQ(cache->groupSets().front()->diskPool()->totalBlocksNum(), 6u);
}

TEST_F(BlockTreeCacheFactoryTest, HostSourceAndOrdinaryFullSetsHaveSeparateDiskFiles) {
    auto config = makeCompatibleFullGroupsConfig();
    auto groups = config.topology().groups();
    groups.front().policy.host_prefix_source = true;
    config.setTopology(std::move(groups), config.topology().layers());

    block_transfer_engine_test::TempDirGuard disk_dir("split_full_group_sets");
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_disk_cache = true;
    kv_cache_config.disk_cache_size_mb = 1;
    kv_cache_config.disk_cache_paths = disk_dir.path;
    kv_cache_config.disk_cache_buffered_io = true;

    auto layout = planBlockTreeCacheLayout(config, kv_cache_config);
    ASSERT_NE(layout, nullptr);
    EXPECT_EQ(layout->group_members, (std::vector<std::vector<std::string>>{{"group0"}, {"group1"}}));

    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    auto cache = createBlockTreeCache(config, kv_cache_config, allocator);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 2u);
    const auto main = cache->groupSets()[0]->diskPool();
    const auto side = cache->groupSets()[1]->diskPool();
    ASSERT_NE(main, nullptr);
    ASSERT_NE(side, nullptr);
    EXPECT_NE(main->filePath(), side->filePath());
    EXPECT_EQ(main->poolName(), "block_tree_disk_full_host_source");
    EXPECT_EQ(side->poolName(), "block_tree_disk_full");
}

namespace {

std::shared_ptr<CoordinatorCacheManager> makeCpuContractCoordinator(const CacheConfig& config) {
    auto owner = std::make_shared<CoordinatorCacheManager>(config, AllocationType::HOST);
    for (const auto& group : config.groups()) {
        const int id = owner->group_block_pools_.size();
        auto pool = std::make_shared<DeviceBlockPool>(
            std::make_shared<DeviceBlockPoolConfig>(DeviceBlockPoolConfigHelper::createConfigForGroup(config, group)));
        pool->cache_aligned_buffer_ = torch::zeros({static_cast<int64_t>(pool->config().total_size_bytes)},
                                                  torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
        pool->cache_base_ptr_ = pool->cache_aligned_buffer_.data_ptr();
        pool->initializeLayerMappings();
        pool->initializeLayoutStrategies();
        pool->markInitialized();
        SingleTypeCacheManagerPtr manager;
        if (group.policy.group_type == CacheGroupType::LINEAR) {
            manager = std::make_shared<LinearCacheManager>(group, pool, id, config.reuse_cache_tail_blocks);
            owner->linear_group_ids_.push_back(id);
        } else {
            manager = std::make_shared<FullCacheManager>(group, pool, id);
            owner->full_group_ids_.push_back(id);
        }
        EXPECT_TRUE(manager->init(config.layerIdsForGroup(group.tag)));
        owner->group_block_pools_.push_back(pool);
        owner->kv_cache_groups_.push_back(manager);
    }
    return owner;
}

MallocInfo makeContractRequest(const CacheConfig& config, int tokens, const CacheKeysType& keys, int batch_size = 1) {
    auto ids = std::make_shared<CompleteTokenIds>(batch_size, batch_size, tokens + 8, config.seq_size_per_block);
    auto input = std::make_shared<GenerateInput>();
    input->input_ids = torch::ones({tokens}, torch::kInt32);
    input->generate_config = std::make_shared<GenerateConfig>();
    input->generate_config->num_return_sequences = batch_size;
    ids->init(input);
    auto resource = std::make_shared<BatchKVCacheResource>();
    resource->resetBatchSize(batch_size);
    resource->initGroups(config.topologyPtr());
    resource->cacheResource(0).cacheKeys() = keys;
    MallocInfo alloc;
    alloc.batch_kv_cache_resource = resource;
    alloc.complete_token_ids = ids;
    return alloc;
}

}  // namespace

TEST(HostSourceAdmissionTest, FactoryAndRequestMatchUseOneBackingWithEitherMemoryCacheSetting) {
    for (bool memory_cache : {false, true}) {
        SCOPED_TRACE(memory_cache);
        auto config = makeCompatibleFullGroupsConfig();
        auto groups = config.topology().groups();
        groups.front().policy.host_prefix_source = true;
        config.setTopology(std::move(groups), config.topology().layers());
        auto owner = makeCpuContractCoordinator(config);
        KVCacheConfig kv_config;
        kv_config.enable_memory_cache = memory_cache;
        kv_config.enable_crc = false;  // This CPU-only fixture never dispatches a device copy.
        kv_config.memory_cache_size_mb = 1;
        auto cache = createBlockTreeCache(config, kv_config, owner);
        ASSERT_TRUE(cache);
        owner->attachBlockTreeCache(cache);
        ASSERT_EQ(cache->groupSets().size(), 2u);
        const auto main = cache->groupSets()[0]->hostPool();
        ASSERT_TRUE(main);
        const auto side = cache->groupSets()[1]->hostPool();
        EXPECT_EQ(static_cast<bool>(side), memory_cache);
        size_t allocated_bytes = (main->totalBlocksNum() + 1) * main->strideBytes();
        if (side) {
            EXPECT_NE(main, side);
            allocated_bytes += (side->totalBlocksNum() + 1) * side->strideBytes();
        }
        EXPECT_LE(allocated_bytes, 1024u * 1024u);

        auto source = cache->reserveHostPages("group0", 2);
        ASSERT_TRUE(source);
        auto side_device = owner->groupBlockPools()[1];
        const auto side_pages = side_device->malloc(2);
        ASSERT_TRUE(side_pages);
        side_device->incRef(*side_pages);
        const CacheKeysType keys{991, 992};
        std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(2));
        for (size_t i = 0; i < keys.size(); ++i) {
            resources[i][0].host_block = (*source)[i].block();
            resources[i][1].device_blocks = {(*side_pages)[i]};
        }
        cache->insert(keys, resources, Tier::DEVICE);
        source.reset();
        side_device->decRef(*side_pages);

        auto alloc = makeContractRequest(config, 9, keys);
        const auto& request = alloc.batch_kv_cache_resource;
        auto result = owner->malloc(alloc);
        ASSERT_TRUE(result.success);
        EXPECT_EQ(result.reuse_len, 8);
        EXPECT_EQ(request->cacheResource(0).deviceReuseBlockNum(), 0u);
        EXPECT_FALSE(result.async_context);
        EXPECT_EQ(request->blocks(0, "group0").at(0), NULL_BLOCK_IDX);
        EXPECT_EQ(request->blocks(0, "group0").at(1), NULL_BLOCK_IDX);
        auto forward = request->servingPrefix();
        ASSERT_TRUE(forward);
        const auto block = forward->groups[0].host.back().block();
        owner->free({request, alloc.complete_token_ids});
        EXPECT_FALSE(request->servingPrefix());
        {
            std::lock_guard<std::mutex> lock(cache->mutex_);
            cache->evictor_.invalidateSources({{keys, 0, Tier::HOST}});
        }
        EXPECT_TRUE(main->isAllocated(block));
        forward.reset();
        EXPECT_FALSE(main->isAllocated(block));
    }
}

namespace {

class CpuHostSourceTest : public ::testing::Test {
protected:
    void SetUp() override {
        config = makeCompatibleFullGroupsConfig();
        auto groups = config.groups();
        groups.front().policy.host_prefix_source = true;
        config.setTopology(std::move(groups), config.topology().layers());
        owner = makeCpuContractCoordinator(config);
        KVCacheConfig kv_config;
        kv_config.enable_crc = false;
        kv_config.memory_cache_size_mb = 1;
        cache = createBlockTreeCache(config, kv_config, owner);
        ASSERT_TRUE(cache);
        owner->attachBlockTreeCache(cache);
    }

    void storeAndFree(const MallocInfo& request) {
        size_t resident = 0;
        owner->insertIntoCache({request.batch_kv_cache_resource, request.complete_token_ids, false, Tier::DEVICE},
                               resident);
        owner->free({request.batch_kv_cache_resource, request.complete_token_ids});
        block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    }

    CacheConfig config;
    std::shared_ptr<CoordinatorCacheManager> owner;
    BlockTreeCachePtr cache;
};

TEST_F(CpuHostSourceTest, HostSourceAdmissionTest_ThreeTurnsSealOnlyNewSuffix) {
    class CountingTransfer final : public PerRankBlockTransferEngine {
    public:
        explicit CountingTransfer(const std::vector<GroupSetPtr>& sets): PerRankBlockTransferEngine(sets, false) {}

        std::shared_ptr<TransferAsyncContext> execute(TransferTask task) override {
            for (const auto& descriptor : task.descriptors()) {
                EXPECT_EQ(descriptor.source_tier, Tier::DEVICE);
                EXPECT_EQ(descriptor.target_tier, Tier::HOST);
                paths.push_back(descriptor.path_index);
            }
            return PerRankBlockTransferEngine::execute(std::move(task));
        }

        std::vector<size_t> paths;
    };

    auto transfer = std::make_shared<CountingTransfer>(cache->groupSets());
    block_tree_cache_test::BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, transfer);
    auto first = makeContractRequest(config, 9, {1001, 1002});
    ASSERT_TRUE(owner->malloc(first).success);
    const auto main = owner->groupBlockPools().front();
    const auto first_block = first.batch_kv_cache_resource->blocks(0, "group0").at(0);
    *static_cast<uint8_t*>(main->convertIndexToAddr(0, first_block).kv_addr) = 0x5a;
    storeAndFree(first);
    EXPECT_EQ(transfer->paths, (std::vector<size_t>{0, 1}));

    auto second = makeContractRequest(config, 13, {1001, 1002, 1003});
    const auto second_result = owner->malloc(second);
    ASSERT_TRUE(second_result.success);
    EXPECT_EQ(second_result.reuse_len, 8);
    ASSERT_FALSE(second_result.async_context);
    const auto prefix = second.batch_kv_cache_resource->servingPrefix();
    ASSERT_TRUE(prefix);
    const auto first_page = prefix->groups.front().host.front().block();
    const auto second_page = prefix->groups.front().host.back().block();
    const auto suffix_block = second.batch_kv_cache_resource->blocks(0, "group0").at(2);
    *static_cast<uint8_t*>(main->convertIndexToAddr(0, suffix_block).kv_addr) = 0xa5;
    storeAndFree(second);
    EXPECT_EQ(transfer->paths, (std::vector<size_t>{0, 1, 2}));

    auto third = makeContractRequest(config, 13, {1001, 1002, 1003});
    const auto third_result = owner->malloc(third);
    ASSERT_TRUE(third_result.success);
    EXPECT_EQ(third_result.reuse_len, 12);
    EXPECT_FALSE(third_result.async_context);
    const auto extended = third.batch_kv_cache_resource->servingPrefix();
    ASSERT_TRUE(extended);
    const auto& pages = extended->groups.front().host;
    ASSERT_EQ(pages.size(), 3u);
    EXPECT_EQ(pages[0].block(), first_page);
    EXPECT_EQ(pages[1].block(), second_page);
    EXPECT_EQ(*static_cast<const uint8_t*>(pages.front().buffer().addr), 0x5a);
    EXPECT_EQ(*static_cast<const uint8_t*>(pages.back().buffer().addr), 0xa5);
    owner->free({third.batch_kv_cache_resource, third.complete_token_ids});
}

TEST_F(CpuHostSourceTest, HostSourceAdmissionTest_RollingGrantReturnsDevicePagesAndRetainsHostHistory) {
    auto request = makeContractRequest(config, 25, {});
    request.enable_cache_lookup = false;
    request.reuse_cache = false;
    request.rolling_host_prefill = true;
    auto& resource = request.batch_kv_cache_resource;
    const auto pool = owner->groupBlockPools().front();
    const auto host = cache->groupSets().front()->hostPool();
    const auto host_free_initial = host->freeBlocksNum();
    ASSERT_TRUE(owner->malloc(request).success);
    ASSERT_EQ(resource->blocks(0, "group0").size(), 1u);

    for (int end = 8; end <= 24; end += 8) {
        request.incr_seq_len_override = end;
        request.reserve_host_write = true;
        ASSERT_TRUE(owner->malloc(request).success);
        const auto& blocks = resource->blocks(0, "group0");
        const size_t written = end / 4;
        const auto live = std::count_if(blocks.begin(), blocks.end(), [](BlockIdxType id) { return id > 0; });
        ASSERT_EQ(live, 2);
        for (size_t i = written - 2; i < written; ++i) {
            ASSERT_GT(blocks[i], 0);
            *static_cast<uint8_t*>(pool->convertIndexToAddr(0, blocks[i]).kv_addr) = 0x30 + i;
        }
        EXPECT_FALSE(owner->sealHostWriteWindow(resource, end + 4));
        EXPECT_EQ(pool->referencedBlocksNum(), 2u);

        ASSERT_TRUE(owner->sealHostWriteWindow(resource, end));
        EXPECT_EQ(pool->referencedBlocksNum(), 0u);
        auto history = resource->servingPrefix(0);
        ASSERT_TRUE(history);
        ASSERT_EQ(history->groups.front().host.size(), written);
        for (size_t i = 0; i < written; ++i) {
            EXPECT_EQ(*static_cast<const uint8_t*>(history->groups.front().host[i].buffer().addr), 0x30 + i);
        }
    }
    auto in_flight = resource->servingPrefix(0);
    owner->free({resource, request.complete_token_ids});
    EXPECT_FALSE(resource->servingPrefix(0));
    EXPECT_EQ(host->freeBlocksNum(), host_free_initial - 6);
    in_flight.reset();
    EXPECT_EQ(host->freeBlocksNum(), host_free_initial);
}

TEST_F(CpuHostSourceTest, HostSourceAdmissionTest_StagedSealPublishesAfterTheReservationIsConsumed) {
    // A staged seal consumes the Host write reservation, so the committing
    // pass must settle from the saved stage. Re-deriving "did this request
    // stage?" from hasHostWriteReservation() finds none and never publishes:
    // Main stays behind and the Device page is never returned.
    auto request = makeContractRequest(config, 25, {});
    request.enable_cache_lookup = false;
    request.reuse_cache = false;
    request.rolling_host_prefill = true;
    auto& resource = request.batch_kv_cache_resource;
    const auto pool = owner->groupBlockPools().front();
    ASSERT_TRUE(owner->malloc(request).success);
    request.incr_seq_len_override = 8;
    request.reserve_host_write = true;
    ASSERT_TRUE(owner->malloc(request).success);
    ASSERT_TRUE(resource->hostWriteReservation());
    const auto referenced = pool->referencedBlocksNum();
    ASSERT_GT(referenced, 0u);

    auto stage = owner->stageHostWriteWindow(resource, 8);
    ASSERT_TRUE(stage);
    // Staging copied and validated but published nothing yet.
    EXPECT_FALSE(resource->hostWriteReservation());
    EXPECT_FALSE(resource->servingPrefix(0));
    EXPECT_EQ(pool->referencedBlocksNum(), referenced);
    EXPECT_EQ(resource->groupBlockIds(0, "group0")->hostPrefixBlocks(), 0u);

    ASSERT_TRUE(owner->commitStagedHostWriteWindow(stage));
    auto history = resource->servingPrefix(0);
    ASSERT_TRUE(history);
    EXPECT_EQ(history->groups.front().host.size(), 2u);
    EXPECT_EQ(resource->groupBlockIds(0, "group0")->hostPrefixBlocks(), 2u);
    // Commit drops the request's own references; the settled transfer hold is
    // the last owner and goes with the stage.
    EXPECT_EQ(pool->referencedBlocksNum(), referenced);
    stage.reset();
    EXPECT_EQ(pool->referencedBlocksNum(), 0u);
    owner->free({resource, request.complete_token_ids});
}

TEST_F(CpuHostSourceTest, HostSourceAdmissionTest_DroppedStageLeavesMainUnpublished) {
    // The executor fences before staging and publishes only after the
    // transaction agrees. Dropping the stage must roll the seal back whole.
    auto request = makeContractRequest(config, 25, {});
    request.enable_cache_lookup = false;
    request.reuse_cache = false;
    request.rolling_host_prefill = true;
    auto& resource = request.batch_kv_cache_resource;
    const auto pool = owner->groupBlockPools().front();
    const auto host = cache->groupSets().front()->hostPool();
    ASSERT_TRUE(owner->malloc(request).success);
    request.incr_seq_len_override = 8;
    request.reserve_host_write = true;
    ASSERT_TRUE(owner->malloc(request).success);
    const auto referenced = pool->referencedBlocksNum();
    const auto host_free = host->freeBlocksNum();

    auto stage = owner->stageHostWriteWindow(resource, 8);
    ASSERT_TRUE(stage);
    stage.reset();
    EXPECT_FALSE(resource->servingPrefix(0));
    EXPECT_EQ(resource->groupBlockIds(0, "group0")->hostPrefixBlocks(), 0u);
    EXPECT_EQ(pool->referencedBlocksNum(), referenced);
    EXPECT_EQ(host->freeBlocksNum(), host_free + 2);
    owner->free({resource, request.complete_token_ids});
}

TEST_F(CpuHostSourceTest, HostSourceAdmissionTest_GrantCreditsAreReservedBeforeDeviceAllocation) {
    auto request = makeContractRequest(config, 17, {});
    request.enable_cache_lookup = false;
    request.reuse_cache = false;
    request.rolling_host_prefill = true;
    ASSERT_TRUE(owner->malloc(request).success);

    const auto host = cache->groupSets().front()->hostPool();
    const auto total = host->totalBlocksNum();
    auto held = cache->reserveHostPages("group0", total - 1);
    ASSERT_TRUE(held);
    const auto resource = request.batch_kv_cache_resource;
    const auto device = owner->groupBlockPools().front();
    const auto before = device->freeBlocksNum();
    request.incr_seq_len_override = 8;
    request.reserve_host_write = true;
    const auto failed = owner->malloc(request);
    EXPECT_EQ(failed.status, MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED);
    EXPECT_FALSE(resource->hostWriteReservation());
    EXPECT_EQ(device->freeBlocksNum(), before);
    EXPECT_EQ(host->freeBlocksNum(), 1u);

    held.reset();
    request.incr_seq_len_override = (total + 1) * config.seq_size_per_block;
    EXPECT_EQ(owner->malloc(request).status, MallocStatus::PERMANENT_RESOURCE_EXHAUSTED);
    EXPECT_FALSE(resource->hostWriteReservation());
    EXPECT_EQ(device->freeBlocksNum(), before);
    EXPECT_EQ(host->freeBlocksNum(), total);

    request.incr_seq_len_override = 8;
    ASSERT_TRUE(owner->malloc(request).success);
    ASSERT_TRUE(resource->hostWriteReservation());
    EXPECT_EQ(host->freeBlocksNum(), total - 2);
    // Accept only one completed page. The unused credit is returned while
    // the accepted page stays live under its request's Host snapshot.
    ASSERT_TRUE(owner->sealHostWriteWindow(resource, 4));
    EXPECT_EQ(host->freeBlocksNum(), total - 1);
    EXPECT_FALSE(resource->hostWriteReservation());
    owner->free({resource, request.complete_token_ids});
    EXPECT_EQ(host->freeBlocksNum(), total);
}

TEST_F(CpuHostSourceTest, HostSourceAdmissionTest_CancelDuringActiveSealRetainsOnlyTheTransferSources) {
    auto barrier = std::make_shared<block_tree_cache_test::CallbackBarrier>();
    auto transfer = std::make_shared<block_tree_cache_test::ControlledPerRankBlockTransferEngine>(
        cache->groupSets(), block_tree_cache_test::TransferCopyAction::Succeed, barrier);
    block_tree_cache_test::BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, transfer);

    auto request = makeContractRequest(config, 9, {});
    request.enable_cache_lookup = false;
    request.reuse_cache = false;
    request.rolling_host_prefill = true;
    ASSERT_TRUE(owner->malloc(request).success);
    const auto& resource = request.batch_kv_cache_resource;
    const auto pool = owner->groupBlockPools().front();
    const auto host = cache->groupSets().front()->hostPool();
    const auto initial_free = host->freeBlocksNum();
    request.incr_seq_len_override = 4;
    request.reserve_host_write = true;
    ASSERT_TRUE(owner->malloc(request).success);
    EXPECT_EQ(host->freeBlocksNum(), initial_free - 1);
    const auto block = resource->blocks(0, "group0").at(0);
    auto result = std::async(std::launch::async, [&] { return owner->sealHostWriteWindow(resource, 4); });
    const auto submitted = barrier->waitUntilEnteredFor(1, std::chrono::seconds(5));
    EXPECT_TRUE(submitted);
    if (!submitted) {
        barrier->release();
        result.wait();
        owner->free({resource, request.complete_token_ids});
        return;
    }
    owner->free({resource, request.complete_token_ids});
    EXPECT_TRUE(pool->isAllocated(block));
    EXPECT_EQ(host->freeBlocksNum(), initial_free - 1);
    barrier->release();
    EXPECT_FALSE(result.get());
    EXPECT_FALSE(resource->servingPrefix(0));
    EXPECT_FALSE(pool->isAllocated(block));
    EXPECT_EQ(host->freeBlocksNum(), initial_free);
}

TEST_F(CpuHostSourceTest, HostSourceAdmissionTest_UnconfirmedStrategyFenceFreezesBothEnds) {
    class FailedFence : public DeviceHostCopyStrategy {
    public:
        StrategyResult tryExecute(const DeviceHostCopyPlan& plan,
                                  const DeviceHostCopyOptions&,
                                  const DeviceHostCopyExecutionContext&) override {
            EXPECT_TRUE(plan.device_to_host);
            EXPECT_FALSE(plan.copy_tiles.empty());
            destination = plan.host.base;
            requireDeviceHostCopyCompletion(false);
            return StrategyResult::done();
        }
        void* destination = nullptr;
    };

    auto failure = std::make_unique<FailedFence>();
    auto* fault = failure.get();
    auto& executor = cache->transfer_dispatcher_->per_rank_engine_->device_host_executor_;
    executor->strategies_.clear();
    executor->strategies_.push_back(std::move(failure));

    auto request = makeContractRequest(config, 5, {2001});
    ASSERT_TRUE(owner->malloc(request).success);
    const auto source = request.batch_kv_cache_resource->blocks(0, "group0").at(0);
    const auto& main = cache->groupSets().front()->hostPool();
    const size_t free_before = main->freeBlocksNum();
    storeAndFree(request);
    EXPECT_FALSE(cache->matchServingPrefix({2001}));
    ASSERT_NE(fault->destination, nullptr);
    EXPECT_EQ(main->freeBlocksNum(), free_before - 1);
    EXPECT_EQ(main->referencedBlocksNum(BlockTreeRefType::FROZEN), 1u);
    EXPECT_TRUE(owner->groupBlockPools().front()->isFrozen(source));
    EXPECT_EQ(owner->groupBlockPools().front()->referencedBlocksNum(BlockTreeRefType::STORE), 0u);
}

TEST_F(CpuHostSourceTest, HostSourceAdmissionTest_PublicationExceptionReleasesStoreReferences) {
    auto request = makeContractRequest(config, 5, {3001});
    ASSERT_TRUE(owner->malloc(request).success);
    std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(2));
    for (size_t i = 0; i < 2; ++i) {
        resources[0][i].device_blocks = {request.batch_kv_cache_resource->blocks(0, config.groupTags()[i]).at(0)};
    }
    // The transfer plan is valid. Tree publication rejects the side group's
    // malformed tier transition before accepting any of the resources.
    resources[0][1].transfer_state = GroupSetTransferState::LOADING;
    const auto& host = cache->groupSets()[0]->hostPool();
    const size_t free_before = host->freeBlocksNum();
    cache->insert({3001}, resources, Tier::DEVICE);
    owner->free({request.batch_kv_cache_resource, request.complete_token_ids});
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);

    EXPECT_TRUE(cache->tree()->findNode({3001}).empty());
    EXPECT_EQ(host->freeBlocksNum(), free_before);
    for (const auto& pool : owner->groupBlockPools()) {
        EXPECT_EQ(pool->referencedBlocksNum(BlockTreeRefType::STORE), 0u);
        EXPECT_EQ(pool->referencedBlocksNum(), 0u);
    }
}

}  // namespace

TEST(HostSourceAdmissionTest, RegisteredLinearProviderRollsBackAndSecondRequestRestoresCheckpoint) {
    constexpr size_t block_tokens = 128;
    auto config = test::makeSimpleHybridMhaCacheConfig(4, 64, block_tokens, DataType::TYPE_FP16);
    auto groups = config.groups();
    std::string tag;
    for (auto& group : groups) {
        if (group.policy.group_type == CacheGroupType::LINEAR) {
            group.policy.private_linear_chunk_state = true;
            tag = group.tag;
        }
    }
    ASSERT_FALSE(tag.empty());
    config.setTopology(std::move(groups), config.topology().layers());
    config.reuse_cache_tail_blocks = 2;
    auto owner = makeCpuContractCoordinator(config);
    auto cache = createBlockTreeCache(config, KVCacheConfig{}, owner);
    ASSERT_TRUE(cache);
    owner->attachBlockTreeCache(cache);

    const CacheKeysType keys{401, 402, 403, 404};
    auto first = makeContractRequest(config, 4 * block_tokens + 1, keys);
    first.max_chunk_tokens = block_tokens;
    first.private_linear_chunk_groups = {tag};
    ASSERT_TRUE(owner->malloc(first).success);
    auto writer = first.batch_kv_cache_resource->linearChunkStates().at(tag).front();
    std::map<BlockIdxType, size_t> payload;
    for (size_t end = block_tokens; end <= 4 * block_tokens; end += block_tokens) {
        if (end == 2 * block_tokens) {
            auto failed = writer->begin(end, true);
            ASSERT_TRUE(failed);
            payload[*failed->write] = 0;
            ASSERT_TRUE(writer->complete(failed->ticket, false, false));
            EXPECT_EQ(writer->committedTokens(), block_tokens);
            EXPECT_EQ(payload[*failed->read], block_tokens);
        }
        auto chunk = writer->begin(end, true);
        ASSERT_TRUE(chunk);
        ASSERT_TRUE(chunk->checkpoint);
        const auto previous = chunk->read ? payload[*chunk->read] : 0u;
        payload[*chunk->write] = previous + block_tokens;
        payload[*chunk->checkpoint] = payload[*chunk->write];
        ASSERT_TRUE(writer->complete(chunk->ticket, true, true));
        EXPECT_EQ(writer->checkpointAtOrBefore(end)->tokens, end);
    }
    size_t resident = 0;
    owner->insertIntoCache({first.batch_kv_cache_resource, first.complete_token_ids, false, Tier::DEVICE}, resident);
    owner->free({first.batch_kv_cache_resource, first.complete_token_ids});
    writer.reset();

    auto second = makeContractRequest(config, 4 * block_tokens + 1, keys);
    second.max_chunk_tokens = block_tokens;
    second.private_linear_chunk_groups = {tag};
    const auto match = owner->malloc(second);
    ASSERT_TRUE(match.success);
    EXPECT_EQ(match.reuse_len, 4 * block_tokens);
    auto resumed = second.batch_kv_cache_resource->linearChunkStates().at(tag).front();
    auto chunk = resumed->begin(4 * block_tokens + 1, false);
    ASSERT_TRUE(chunk);
    ASSERT_TRUE(chunk->read);
    EXPECT_EQ(payload[*chunk->read], 4 * block_tokens);
    payload[*chunk->write] = payload[*chunk->read] + 1;
    EXPECT_TRUE(resumed->complete(chunk->ticket, true, false));
    EXPECT_EQ(resumed->committedTokens(), 4 * block_tokens + 1);
    owner->free({second.batch_kv_cache_resource, second.complete_token_ids});
}

namespace {

std::pair<CacheConfig, std::string> privateLinearConfig(int blocks, size_t linear_page = 128) {
    auto config = test::makeSimpleHybridMhaCacheConfig(4, blocks, 128, DataType::TYPE_FP16);
    auto groups = config.groups();
    std::string tag;
    for (auto& group : groups) {
        if (group.policy.group_type == CacheGroupType::LINEAR) {
            group.policy.private_linear_chunk_state = true;
            auto spec = test::makeLinearSpec(group.tag, linear_page, DataType::TYPE_FP16, 1, 1);
            spec->cache_key_token_stride = config.seq_size_per_block;
            group.spec = std::move(spec);
            tag = group.tag;
        }
    }
    config.setTopology(std::move(groups), config.topology().layers());
    config.reuse_cache_tail_blocks = 2;
    return {config, tag};
}

}  // namespace

TEST(HostSourceAdmissionTest, PrivateLinearRejectsImpossibleCapacity) {
    auto [config, tag] = privateLinearConfig(5);
    auto owner = makeCpuContractCoordinator(config);
    ASSERT_EQ(owner->groupBlockPools()[owner->groupIdForTag(tag)]->totalBlocksNum(), 4u);
    auto request = makeContractRequest(config, 512, {});
    request.private_linear_chunk_groups = {tag};
    EXPECT_EQ(owner->malloc(request).status, MallocStatus::PERMANENT_RESOURCE_EXHAUSTED);
}

TEST(HostSourceAdmissionTest, PrivateLinearRetriesWhenPagesAreTemporarilyHeld) {
    auto [config, tag] = privateLinearConfig(64);
    auto owner = makeCpuContractCoordinator(config);
    auto linear_pool = owner->groupBlockPools()[owner->groupIdForTag(tag)];
    const size_t free_before = linear_pool->freeBlocksNum();
    // Temporarily hold enough pages to leave the two-row request one page short.
    ASSERT_GT(free_before, 11u);
    const auto pressure = linear_pool->malloc(free_before - 11);
    ASSERT_TRUE(pressure);
    linear_pool->incRef(*pressure);

    auto request = makeContractRequest(config, 513, {}, 2);
    request.max_chunk_tokens = 128;
    request.private_linear_chunk_groups = {tag};
    EXPECT_EQ(owner->malloc(request).status, MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED);
    for (const auto& group : config.groups()) {
        for (int row = 0; row < 2; ++row) {
            EXPECT_TRUE(request.batch_kv_cache_resource->blocks(row, group.tag).empty());
        }
        const auto& pool = owner->groupBlockPools()[owner->groupIdForTag(group.tag)];
        EXPECT_EQ(pool->referencedBlocksNum(), pool == linear_pool ? pressure->size() : 0u);
    }
    EXPECT_TRUE(request.batch_kv_cache_resource->linearChunkStates().empty());
    EXPECT_EQ(linear_pool->freeBlocksNum(), 11u);

    linear_pool->decRef(*pressure);
    ASSERT_TRUE(owner->malloc(request).success);
    EXPECT_EQ(request.batch_kv_cache_resource->linearChunkStates().at(tag).size(), 2u);
    for (const auto& group : config.groups()) {
        EXPECT_EQ(request.batch_kv_cache_resource->blocks(0, group.tag).size(),
                  request.batch_kv_cache_resource->blocks(1, group.tag).size());
    }
    owner->free({request.batch_kv_cache_resource, request.complete_token_ids});
    EXPECT_EQ(linear_pool->freeBlocksNum(), free_before);
}

TEST(HostSourceAdmissionTest, FailedHostTailLoadRebindsLinearSeedToDevicePrefix) {
    using namespace block_tree_cache_test;
    auto [config, tag] = privateLinearConfig(64);
    auto owner = makeCpuContractCoordinator(config);
    KVCacheConfig kv_config;
    kv_config.enable_memory_cache = true;
    kv_config.memory_cache_size_mb = 4;
    kv_config.enable_crc = false;
    auto cache = createBlockTreeCache(config, kv_config, owner);
    ASSERT_TRUE(cache);
    owner->attachBlockTreeCache(cache);
    auto transfer = std::make_shared<ControlledPerRankBlockTransferEngine>(cache->groupSets(), TransferCopyAction::Fail);
    BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*cache, transfer);

    const CacheKeysType keys{501, 502};
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(cache->groupSets().size()));
    for (const auto& set : cache->groupSets()) {
        for (const auto& pool : set->devicePools()) {
            auto block = pool->malloc(1);
            ASSERT_TRUE(block);
            pool->incRef(*block);
            resources[0][set->groupSetId()].device_blocks.push_back(block->front());
        }
        auto host_block = set->allocateSingleBlock(Tier::HOST, BlockTreeRefType::STORE);
        ASSERT_NE(host_block, NULL_BLOCK_IDX);
        resources[1][set->groupSetId()].host_block = host_block;
    }
    cache->insert(keys, resources, Tier::DEVICE);
    for (const auto& set : cache->groupSets()) {
        const auto id = set->groupSetId();
        set->unreferenceBlocks({id, Tier::DEVICE, {{nullptr, resources[0][id].device_blocks}}});
        set->hostPool()->decTreeRef(resources[1][id].host_block, BlockTreeRefType::STORE);
    }
    const auto linear_id = cache->tree()->reusableGroupLocation(tag)->group_set_id;
    const auto device_checkpoint = resources[0][linear_id].device_blocks.front();
    auto request = makeContractRequest(config, 385, keys);
    request.max_chunk_tokens = 128;
    request.private_linear_chunk_groups = {tag};
    const auto result = owner->malloc(request);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.reuse_len, 128);
    auto load = std::dynamic_pointer_cast<LoadAsyncContext>(result.async_context);
    ASSERT_TRUE(load);
    load->waitDone();
    EXPECT_FALSE(load->success());
    EXPECT_GT(transfer->submittedBatchCount(), 0u);
    auto state = request.batch_kv_cache_resource->linearChunkStates().at(tag).front();
    ASSERT_EQ(state->committedTokens(), 256u);

    // This is the recompute transition taken by the PREFILL load failure path.
    ASSERT_TRUE(owner->detachSharedBlocksForRecompute(request.batch_kv_cache_resource, result.reuse_len));
    auto chunk = state->begin(256, true);
    ASSERT_TRUE(chunk);
    EXPECT_EQ(chunk->begin, 128u);
    ASSERT_TRUE(chunk->read);
    EXPECT_EQ(*chunk->read, device_checkpoint);
    EXPECT_TRUE(state->complete(chunk->ticket, true, true));
    EXPECT_EQ(state->committedTokens(), 256u);
    owner->free({request.batch_kv_cache_resource, request.complete_token_ids});
}

TEST(HostSourceAdmissionTest, LastLargeGrantKeepsPreviousPageRecoveryPoint) {
    // Leave ordinary Device usage below its watermark so the only eviction
    // is the explicit removal of the final checkpoint.
    auto [config, tag] = privateLinearConfig(320, 64);
    auto owner = makeCpuContractCoordinator(config);
    auto cache = createBlockTreeCache(config, KVCacheConfig{}, owner);
    ASSERT_TRUE(cache);
    owner->attachBlockTreeCache(cache);
    constexpr size_t block = 128;
    constexpr size_t prompt = 32768;
    CacheKeysType keys;
    for (size_t i = 0; i < prompt / block; ++i) {
        keys.push_back(i + 601);
    }
    auto first = makeContractRequest(config, prompt, keys);
    first.max_chunk_tokens = 8192;
    first.private_linear_chunk_groups = {tag};
    ASSERT_TRUE(owner->malloc(first).success);
    auto writer = first.batch_kv_cache_resource->linearChunkStates().at(tag).front();
    std::vector<size_t> boundaries;
    for (size_t begin = 0; begin < prompt;) {
        const size_t end = LinearChunkState::limitChunkEnd(begin, std::min(prompt, begin + 8192), prompt, block, 2);
        const bool checkpoint = LinearChunkState::isCheckpointEnd(end, prompt, block, 2);
        auto chunk = writer->begin(end, checkpoint);
        ASSERT_TRUE(chunk);
        EXPECT_EQ(static_cast<bool>(chunk->checkpoint), end >= prompt - block);
        ASSERT_TRUE(writer->complete(chunk->ticket, true, true));
        boundaries.push_back(end);
        begin = end;
    }
    EXPECT_EQ(boundaries, (std::vector<size_t>{8192, 16384, 24576, 32640, 32768}));
    const auto previous = writer->checkpointAtOrBefore(32640);
    ASSERT_TRUE(previous);
    EXPECT_EQ(previous->tokens, 32640u);
    size_t resident = 0;
    owner->insertIntoCache({first.batch_kv_cache_resource, first.complete_token_ids, false, Tier::DEVICE}, resident);
    owner->free({first.batch_kv_cache_resource, first.complete_token_ids});
    writer.reset();

    const auto group_id = cache->tree()->reusableGroupLocation(tag)->group_set_id;
    const auto published = cache->tree()->findNode(keys);
    ASSERT_EQ(published.size(), keys.size());
    EXPECT_EQ(published[published.size() - 2]->group_set_resources[group_id].device_blocks.front(), *previous->block);
    ASSERT_TRUE(published.back()->group_set_resources[group_id].hasTier(Tier::DEVICE));
    {
        std::lock_guard<std::mutex> lock(cache->mutex_);
        cache->evictor_.invalidateSources({{keys, group_id, Tier::DEVICE}});
    }
    auto second = makeContractRequest(config, prompt + 1, keys);
    second.max_chunk_tokens = 8192;
    second.private_linear_chunk_groups = {tag};
    const auto match = owner->malloc(second);
    ASSERT_TRUE(match.success);
    EXPECT_EQ(match.reuse_len, 32640);
    auto state = second.batch_kv_cache_resource->linearChunkStates().at(tag).front();
    auto chunk = state->begin(prompt, true);
    ASSERT_TRUE(chunk);
    EXPECT_EQ(chunk->begin, 32640u);
    ASSERT_TRUE(chunk->read);
    EXPECT_EQ(*chunk->read, *previous->block);
    EXPECT_TRUE(state->complete(chunk->ticket, true, true));
    owner->free({second.batch_kv_cache_resource, second.complete_token_ids});
}

TEST(HostSourceAdmissionTest, DeviceKeepWatermarkEndToEndCoordinatorTransition) {
    auto config = makeCompatibleFullGroupsConfig();
    auto groups = config.groups();
    groups.front().policy.host_prefix_source = true;
    groups.front().policy.device_keep_watermark_pct = 25;
    config.setTopology(std::move(groups), config.topology().layers());
    auto owner = makeCpuContractCoordinator(config);
    KVCacheConfig kv_config;
    kv_config.enable_crc = false;
    kv_config.memory_cache_size_mb = 1;
    kv_config.block_tree_device_evict_low_watermark_ratio = 0.0;
    kv_config.block_tree_device_evict_high_watermark_ratio = 0.0;
    auto cache = createBlockTreeCache(config, kv_config, owner);
    ASSERT_TRUE(cache);
    owner->attachBlockTreeCache(cache);

    const auto device_pool = owner->groupBlockPools().front();
    const auto host_pool = cache->groupSets().front()->hostPool();
    const auto host_initial = host_pool->freeBlocksNum();

    // Turn 0 (above watermark): store stays on GPU with zero Host pages used.
    auto first = makeContractRequest(config, 9, {2001, 2002});
    ASSERT_TRUE(owner->malloc(first).success);
    EXPECT_TRUE(owner->shouldKeepHostPrefixOnDevice());
    const auto blk0 = first.batch_kv_cache_resource->blocks(0, "group0").at(0);
    const auto blk1 = first.batch_kv_cache_resource->blocks(0, "group0").at(1);
    *static_cast<uint8_t*>(device_pool->convertIndexToAddr(0, blk0).kv_addr) = 0x42;
    *static_cast<uint8_t*>(device_pool->convertIndexToAddr(0, blk1).kv_addr) = 0x43;
    size_t resident = 0;
    owner->insertIntoCache({first.batch_kv_cache_resource, first.complete_token_ids, false, Tier::DEVICE}, resident);
    owner->free({first.batch_kv_cache_resource, first.complete_token_ids});
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_EQ(host_pool->freeBlocksNum(), host_initial);

    // Turn 1 (still above watermark): matches all-Device, zero Host leases!
    auto second = makeContractRequest(config, 9, {2001, 2002});
    const auto second_res = owner->malloc(second);
    ASSERT_TRUE(second_res.success);
    EXPECT_EQ(second_res.reuse_len, 8);
    EXPECT_EQ(second.batch_kv_cache_resource->cacheResource(0).deviceReuseBlockNum(), 2u);
    ASSERT_TRUE(second.batch_kv_cache_resource->servingPrefix());
    EXPECT_FALSE(second.batch_kv_cache_resource->servingPrefix()->hasHostPages());
    EXPECT_GT(second.batch_kv_cache_resource->blocks(0, "group0").at(0), 0);
    EXPECT_GT(second.batch_kv_cache_resource->blocks(0, "group0").at(1), 0);
    EXPECT_EQ(second.batch_kv_cache_resource->groupBlockIds(0, "group0")->hostPrefixBlocks(), 0u);
    owner->free({second.batch_kv_cache_resource, second.complete_token_ids});

    // Apply HBM pressure below 25% free and trigger watermark demotion to Host.
    const size_t total = device_pool->totalBlocksNum();
    const size_t free_now = device_pool->freeBlocksNum();
    const size_t target_free = total / 5;  // 20% < 25%
    ASSERT_GT(free_now, target_free);
    auto pressure = device_pool->malloc(free_now - target_free);
    ASSERT_TRUE(pressure);
    device_pool->incRef(*pressure);
    EXPECT_FALSE(owner->shouldKeepHostPrefixOnDevice());
    cache->checkDeviceWatermark();
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    EXPECT_LT(host_pool->freeBlocksNum(), host_initial);

    // Release pressure and verify Turn 2 matches full 2-block prefix (Host or mixed Device+Host)
    // and can rolling-seal a new suffix block (block 2) cleanly without errors or leaks.
    device_pool->decRef(*pressure);
    auto third = makeContractRequest(config, 13, {2001, 2002, 2003});
    third.rolling_host_prefill = true;
    const auto third_res = owner->malloc(third);
    ASSERT_TRUE(third_res.success);
    EXPECT_EQ(third_res.reuse_len, 8);
    const auto prefix = third.batch_kv_cache_resource->servingPrefix();
    ASSERT_TRUE(prefix);
    EXPECT_TRUE(prefix->hasHostPages());
    EXPECT_EQ(third.batch_kv_cache_resource->groupBlockIds(0, "group0")->hostPrefixBlocks(), 2u);

    // Check payload byte preserved across Device->Host demotion.
    const auto& g0 = prefix->groups.front();
    for (size_t i = 0; i < g0.host.size(); ++i) {
        const size_t col = g0.hostColumn(i);
        const uint8_t expected = col == 0 ? 0x42 : 0x43;
        EXPECT_EQ(*static_cast<const uint8_t*>(g0.host[i].buffer().addr), expected);
    }

    // Seal new suffix block 2 via rolling write window.
    third.incr_seq_len_override = 12;
    third.reserve_host_write = true;
    ASSERT_TRUE(owner->malloc(third).success);
    const auto blk2 = third.batch_kv_cache_resource->blocks(0, "group0").at(2);
    ASSERT_GT(blk2, 0);
    *static_cast<uint8_t*>(device_pool->convertIndexToAddr(0, blk2).kv_addr) = 0x44;
    ASSERT_TRUE(owner->sealHostWriteWindow(third.batch_kv_cache_resource, 12));
    const auto updated = third.batch_kv_cache_resource->servingPrefix(0);
    ASSERT_TRUE(updated);
    EXPECT_EQ(*static_cast<const uint8_t*>(updated->groups.front().host.back().buffer().addr), 0x44);

    owner->free({third.batch_kv_cache_resource, third.complete_token_ids});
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

    ASSERT_EQ(allocator->cacheGroups().size(), 1u);
    expectTargetGroupsBoundByTag(cache, allocator);
}

TEST_F(BlockTreeCacheFactoryTest, RemoteResolverMatchesAllocatorForNonContiguousGlobalLayers) {
    {
        const auto    config    = makeHybridConfig();
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        auto          backend   = std::make_shared<CountingStorageBackend>();
        KVCacheConfig kv_cache_config;
        kv_cache_config.enable_remote_cache = true;
        auto cache = createBlockTreeCache(config, kv_cache_config, allocator, ParallelismConfig{}, backend);
        ASSERT_NE(cache, nullptr);
        for (const auto& manager : allocator->cacheGroups()) {
            const auto& group  = config.group(manager->tag());
            const auto& pool   = manager->blockPool();
            const auto  blocks = pool->malloc(1);
            ASSERT_TRUE(blocks.has_value());
            pool->incRef(*blocks);
            for (int layer_id : config.layerIdsForGroup(group.tag)) {
                const auto expected = allocator->convertIndexToBuffer(layer_id, group.tag, blocks->front());
                const auto actual   = backend->resolve(layer_id, group.tag, blocks->front());
                ASSERT_FALSE(expected.empty());
                ASSERT_FALSE(actual.empty());
                EXPECT_EQ(actual.front().addr, expected.front().addr) << layer_id;
                EXPECT_EQ(actual.front().size_bytes, group.kvBlockStrideBytes());
            }
            pool->decRef(*blocks);
        }
    }
}

TEST_F(BlockTreeCacheFactoryTest, HeterogeneousMtpPreservesExactGeometryAcrossCopyHostAndRemoteResolver) {
    const auto config = makeHeterogeneousMtpConfig();
    ASSERT_EQ(config.layerIdsForGroup("default"), (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(config.physicalGroupForLayer(0, "default").kvBlockStrideBytes(), 32u);
    EXPECT_EQ(config.physicalGroupForLayer(1, "default").kvBlockStrideBytes(), 64u);
    EXPECT_EQ(config.physicalGroupForLayer(2, "default").kvBlockStrideBytes(), 64u);
    EXPECT_EQ(config.blockSizeBytesForGroup(config.topology().groups().front().tag), 160u);
    EXPECT_EQ(config.totalGroupBlockSizeBytes(), 160u);

    auto        allocator = initAllocator<CoordinatorCacheManager>(config);
    const auto& pool      = allocator->groupBlockPools().front();
    const auto  blocks    = pool->malloc(2);
    ASSERT_TRUE(blocks.has_value());
    pool->incRef(*blocks);
    const BlockIdxType           src = blocks->at(0);
    const BlockIdxType           dst = blocks->at(1);
    const std::array<uint8_t, 3> patterns{0x21, 0x43, 0x65};
    const std::array<size_t, 3>  bytes{32, 64, 64};
    for (int layer = 0; layer < 3; ++layer) {
        writeDevicePattern(allocator->convertIndexToAddr(layer, "default", src).kv_addr,
                           bytes[static_cast<size_t>(layer)],
                           patterns[static_cast<size_t>(layer)]);
        writeDevicePattern(
            allocator->convertIndexToAddr(layer, "default", dst).kv_addr, bytes[static_cast<size_t>(layer)], 0);
    }
    allocator->blockBatchCopyByGroup({{"default", src, dst}});
    runtimeSyncAndCheck();
    for (int layer = 0; layer < 3; ++layer) {
        expectDevicePattern(allocator->convertIndexToAddr(layer, "default", dst).kv_addr,
                            bytes[static_cast<size_t>(layer)],
                            patterns[static_cast<size_t>(layer)]);
    }

    auto          backend = std::make_shared<CountingStorageBackend>();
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
    EXPECT_EQ(group_set->payloadBytes(), 160u);
    EXPECT_EQ(group_set->hostPool()->payloadBytes(), 160u);
    EXPECT_EQ(group_set->crcEnabled(), CrcBlockCopyBatch::available());
    EXPECT_EQ(group_set->storageBytes(), CrcBlockCopyBatch::available() ? 176u : 160u);

    for (int layer = 0; layer < 3; ++layer) {
        const auto resolved = backend->resolve(layer, "default", src);
        ASSERT_EQ(resolved.size(), 1u);
        EXPECT_EQ(resolved.front().addr, allocator->convertIndexToAddr(layer, "default", src).kv_addr);
        EXPECT_EQ(resolved.front().size_bytes, bytes[static_cast<size_t>(layer)]);
    }

    const auto host_block = group_set->hostPool()->malloc();
    ASSERT_TRUE(host_block.has_value());
    group_set->hostPool()->incTreeRef(*host_block, BlockTreeRefType::STORE);
    EXPECT_TRUE(cache
                    ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                        {TransferDescriptor::deviceToHost(group_set->groupSetId(), {src}, *host_block)}))
                    .ok());
    for (int layer = 0; layer < 3; ++layer) {
        writeDevicePattern(
            allocator->convertIndexToAddr(layer, "default", src).kv_addr, bytes[static_cast<size_t>(layer)], 0);
    }
    EXPECT_TRUE(cache
                    ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                        {TransferDescriptor::hostToDevice(group_set->groupSetId(), *host_block, {src})}))
                    .ok());
    for (int layer = 0; layer < 3; ++layer) {
        expectDevicePattern(allocator->convertIndexToAddr(layer, "default", src).kv_addr,
                            bytes[static_cast<size_t>(layer)],
                            patterns[static_cast<size_t>(layer)]);
    }

    if (CrcBlockCopyBatch::available()) {
        // This byte lies beyond the logical 32-byte stride of the target tag.
        // Its corruption must reject the entire MTP backing, even though scatter may already have completed.
        auto* host_data = static_cast<uint8_t*>(group_set->hostPool()->blockBuffer(*host_block).addr);
        host_data[159] ^= 1;
        for (int layer = 0; layer < 3; ++layer) {
            writeDevicePattern(
                allocator->convertIndexToAddr(layer, "default", src).kv_addr, bytes[static_cast<size_t>(layer)], 0xa5);
        }
        const auto status = cache->executeTransfer(block_transfer_engine_test::makeTransferTask(
            {TransferDescriptor::hostToDevice(group_set->groupSetId(), *host_block, {src})}));
        EXPECT_FALSE(status.ok());
        EXPECT_EQ(status.copy_error, CacheCopyError::CRC_MISMATCH);
        host_data[159] ^= 1;
        ASSERT_TRUE(cache
                        ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                            {TransferDescriptor::hostToDevice(group_set->groupSetId(), *host_block, {src})}))
                        .ok());
        for (int layer = 0; layer < 3; ++layer) {
            expectDevicePattern(allocator->convertIndexToAddr(layer, "default", src).kv_addr,
                                bytes[static_cast<size_t>(layer)],
                                patterns[static_cast<size_t>(layer)]);
        }
    }

    group_set->hostPool()->decTreeRef(*host_block, BlockTreeRefType::STORE);
    pool->decRef(*blocks);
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
    for (const auto& group : config.topology().groups()) {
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
    for (const auto& group : config.topology().groups()) {
        policies.push_back(group.policy);
    }
    ASSERT_EQ(policies.size(), 1u);
    policies[0].enable_prefix_reuse = false;
    test::setTestGroupPolicies(config, policies);

    auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_empty_l3");
    KVCacheConfig                            kv_cache_config;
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
    for (const auto& group : config.topology().groups()) {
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

    ASSERT_EQ(allocator->cacheGroups().size(), 2u);
    expectTargetGroupsBoundByTag(cache, allocator);
}

TEST_F(BlockTreeCacheFactoryTest, HybridPoolBindsIndependentPoolsAndNonContiguousLayerViews) {
    const auto config    = makeHybridConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    auto       cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);

    ASSERT_EQ(allocator->cacheGroups().size(), 2u);
    ASSERT_NE(allocator->cacheGroups()[0]->blockPool(), allocator->cacheGroups()[1]->blockPool());
    expectTargetGroupsBoundByTag(cache, allocator);

    for (const auto& group : allocator->cacheGroups()) {
        const auto& pool  = group->blockPool();
        const auto  block = pool->malloc(1);
        ASSERT_TRUE(block.has_value());
        ASSERT_EQ(block->size(), 1u);
        pool->incRef(*block);
        const auto layer_ids    = config.layerIdsForGroup(group->tag());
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
    EXPECT_DOUBLE_EQ(cache->config().watermark_host.low_ratio, 0.90);
    EXPECT_DOUBLE_EQ(cache->config().watermark_host.high_ratio, 0.94);

    const auto target_groups = allocator->cacheGroups();
    ASSERT_EQ(target_groups.size(), 2u);
    const auto& full_group = target_groups[1];
    ASSERT_NE(full_group, nullptr);
    ASSERT_EQ(config.layerIdsForGroup(full_group->tag()), (std::vector<int>{0, 2}));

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
    group_set->hostPool()->incTreeRef(*host_block_result, BlockTreeRefType::STORE);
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

    group_set->hostPool()->decTreeRef(host_block, BlockTreeRefType::STORE);
    full_group->blockPool()->decRef(*device_blocks);
}

TEST_F(BlockTreeCacheFactoryTest, ReorderedAllocatorGroupsAndPoolsBindByTag) {
    // Each case changes only one source of order; identities must still select the same buffers.
    for (const int reordered_source : {0, 1, 2}) {
        auto config = makeHybridConfig();
        if (reordered_source == 2) {
            auto topology_groups = config.groups();
            std::reverse(topology_groups.begin(), topology_groups.end());
            config.setTopology(std::move(topology_groups), config.topology().layers());
        }
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::cacheGroups();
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
            for (const int layer : config.layerIdsForGroup(manager->tag())) {
                const auto expected = manager->convertIndexToBuffer(layer, blocks->front());
                const auto actual   = backend->resolve(layer, manager->tag(), blocks->front());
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
    const auto groups    = allocator->CoordinatorCacheManager::cacheGroups();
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
        auto groups    = allocator->CoordinatorCacheManager::cacheGroups();
        allocator->overrideGroups({groups[0], groups[0]});
        expectFactoryRejects(config, allocator);
    }
    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::cacheGroups();
        allocator->overrideGroups({groups[0]});
        expectFactoryRejects(config, allocator);
    }
    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::cacheGroups();
        allocator->overrideGroups({groups[0], cloneGroupWithTag(groups[1], "unknown")});
        expectFactoryRejects(config, allocator);
    }
    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::cacheGroups();
        allocator->overrideGroups({groups[0], cloneGroupWithTag(groups[1], "")});
        expectFactoryRejects(config, allocator);
    }
    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::cacheGroups();
        allocator->overrideGroups({cloneGroupWithTag(groups[0], groups[1]->tag()), groups[1]});
        expectFactoryRejects(config, allocator);
    }
}

TEST_F(BlockTreeCacheFactoryTest, AllocatorConfigAndDirectPoolMismatchesFailClosed) {
    const auto config = makeHybridConfig();

    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::cacheGroups();
        ASSERT_EQ(groups.size(), 2u);
        allocator->overrideGroups({groups[0], cloneGroupWithBlockNum(groups[1], groups[1]->config().block_num + 1)});
        expectFactoryRejects(config, allocator);
    }
    {
        auto allocator = initViewAllocator(config);
        auto groups    = allocator->CoordinatorCacheManager::cacheGroups();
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
    ASSERT_EQ(allocator->cacheGroups().size(), 2u);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    EXPECT_EQ(cache->groupSets()[0]->groupTags(), tagsFor(config, {1}));
}

TEST_F(BlockTreeCacheFactoryTest, SparseMlaIndexerPoolsShareAtomicReuseAndPackedTransfer) {
    const auto config       = makeSparseMlaIndexerConfig();
    auto       allocator    = initAllocator<CoordinatorCacheManager>(config);
    const auto cache_groups = allocator->cacheGroups();
    ASSERT_EQ(cache_groups.size(), 2u);
    ASSERT_EQ(allocator->groupBlockPools().size(), 2u);
    EXPECT_NE(allocator->groupBlockPools()[0], allocator->groupBlockPools()[1]);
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
    EXPECT_EQ(cache->groupSets()[0]->devicePools()[0], allocator->groupBlockPools()[0]);
    EXPECT_EQ(cache->groupSets()[0]->devicePools()[1], allocator->groupBlockPools()[1]);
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
    group_set->hostPool()->incTreeRef(*host_block, BlockTreeRefType::STORE);

    for (size_t member = 0; member < cache_groups.size(); ++member) {
        const auto&  cache_group = cache_groups[member];
        const size_t layer_bytes =
            cache_group->config().kvBlockStrideBytes() + cache_group->config().kvScaleStrideBytes();
        const auto layer_ids = config.layerIdsForGroup(cache_group->tag());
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
        for (int global_layer : config.layerIdsForGroup(cache_group->tag())) {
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
        const auto layer_ids = config.layerIdsForGroup(cache_group->tag());
        for (size_t local_layer = 0; local_layer < layer_ids.size(); ++local_layer) {
            const int     global_layer = layer_ids[local_layer];
            const uint8_t pattern      = static_cast<uint8_t>(0x21 + member * 0x20 + local_layer);
            expectDevicePattern(
                cache_group->convertIndexToAddr(global_layer, device_blocks[0][member]).kv_addr, layer_bytes, pattern);
        }
    }
    block_tree_cache_test::unreferenceDeviceBlocksForTest(*group_set, device_blocks);
    group_set->hostPool()->decTreeRef(*host_block, BlockTreeRefType::STORE);

    allocator->attachBlockTreeCache(cache);
    EXPECT_EQ(allocator->blockTreeCache(), cache);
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
        {"memory", &KVCacheConfig::memory_eviction_policy},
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
    ASSERT_EQ(cache->matchedBlocksForGroup(config.topology().groupTags().at(0), match.matched_device_resources),
              (BlockIndicesType{blocks[0]}));
    ASSERT_EQ(cache->matchedBlocksForGroup(config.topology().groupTags().at(1), match.matched_device_resources),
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

    SingleTypeCacheManagerPtr group = allocator->cacheGroups().front();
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
        cache->matchedBlocksForGroup(config.topology().groupTags().at(1), match.matched_device_resources).empty());
    for (const size_t group_id : {0u, 2u}) {
        ASSERT_EQ(
            cache->matchedBlocksForGroup(config.topology().groupTags().at(group_id), match.matched_device_resources),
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

    const auto allocator_groups = allocator->cacheGroups();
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

    block_tree_cache_test::BlockTreeCacheTestPeer::reclaimBlocksForTest(*cache, /*num_blocks=*/100, Tier::DEVICE);
    block_tree_cache_test::BlockTreeCacheTestPeer::reclaimBlocksForTest(*cache, /*num_blocks=*/100, Tier::HOST);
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

    auto       backing = allocator->cacheGroups().front()->blockPool();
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

    block_tree_cache_test::BlockTreeCacheTestPeer::reclaimBlocksForTest(*cache, /*num_blocks=*/100, Tier::HOST);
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
    auto       backing = allocator->cacheGroups().front()->blockPool();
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
    EXPECT_EQ(cache->matchedBlocksForGroup(config.topology().groupTags().at(0), match.matched_device_resources),
              (BlockIndicesType{blocks[0]}));
    EXPECT_EQ(cache->matchedBlocksForGroup(config.topology().groupTags().at(1), match.matched_device_resources),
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

    const int    b_layer = config.layerIdsForGroup("group1").front();
    const size_t b_bytes = config.group("group1").kvBlockStrideBytes() + config.group("group1").kvScaleStrideBytes();
    ASSERT_GT(b_bytes, 0u);
    writeDevicePattern(
        allocator->cacheGroups()[1]->convertIndexToAddr(b_layer, original_blocks[1]).kv_addr, b_bytes, 0x5a);

    // Simulate a partial resource left by an interrupted workflow. Leaf eviction
    // now cascades to every group set and cannot create this state by itself.
    clear_group_set_a(original_blocks[0]);
    ASSERT_TRUE(node->group_set_resources[0].is_empty());
    ASSERT_EQ(node->group_set_resources[1].device_blocks, (BlockIndicesType{original_blocks[1]}));
    const size_t b_ref_before  = group_set_b->devicePools()[0]->refCount(original_blocks[1]);
    const auto   b_meta_before = node->group_set_resources[1].candidate_meta;
    const auto   before_refill = cache->getKeySnapshot();

    const auto refill_a = allocator->cacheGroups()[0]->blockPool()->malloc(1);
    ASSERT_TRUE(refill_a.has_value());
    ASSERT_EQ(refill_a->size(), 1u);
    allocator->cacheGroups()[0]->blockPool()->incRef(*refill_a);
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
        allocator->cacheGroups()[1]->convertIndexToAddr(b_layer, original_blocks[1]).kv_addr, b_bytes, 0x5a);

    EXPECT_EQ(cache->getStats().device_heap_total_size, 2u);
    block_tree_cache_test::releaseDeviceBlocks(*cache, allocator->cacheGroups()[0]->blockPool(), *refill_a);
    EXPECT_EQ(cache->getStats().device_heap_total_size, 2u);

    const size_t a_ref_before_duplicate = group_set_a->devicePools()[0]->refCount(refill_a->front());
    const auto   before_duplicate       = cache->getKeySnapshot();
    cache->insert(CacheKeysType{703}, refill_resources, Tier::DEVICE);
    const auto after_duplicate = cache->getKeySnapshot();
    EXPECT_EQ(after_duplicate.version, before_duplicate.version);
    EXPECT_EQ(group_set_a->devicePools()[0]->refCount(refill_a->front()), a_ref_before_duplicate);
    EXPECT_EQ(group_set_b->devicePools()[0]->refCount(original_blocks[1]), b_ref_before);
    EXPECT_EQ(cache->getStats().device_heap_total_size, 2u);

    const auto nonempty_replacement = allocator->cacheGroups()[0]->blockPool()->malloc(1);
    ASSERT_TRUE(nonempty_replacement.has_value());
    ASSERT_EQ(nonempty_replacement->size(), 1u);
    allocator->cacheGroups()[0]->blockPool()->incRef(*nonempty_replacement);
    GroupSetResource nonempty_incoming_a;
    nonempty_incoming_a.device_blocks = {nonempty_replacement->front()};
    const auto before_nonempty        = cache->getKeySnapshot();
    cache->insert(CacheKeysType{703}, {{nonempty_incoming_a, incoming_b}}, Tier::DEVICE);
    EXPECT_EQ(cache->getKeySnapshot().version, before_nonempty.version);
    EXPECT_EQ(node->group_set_resources[0].device_blocks, (BlockIndicesType{refill_a->front()}));
    EXPECT_EQ(group_set_a->devicePools()[0]->refCount(refill_a->front()), a_ref_before_duplicate);
    allocator->cacheGroups()[0]->blockPool()->decRef(*nonempty_replacement);

    clear_group_set_a(refill_a->front());
    ASSERT_TRUE(node->group_set_resources[0].is_empty());

    const BlockIdxType host_a = group_set_a->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
    ASSERT_NE(host_a, NULL_BLOCK_IDX);
    node->group_set_resources[0].host_block = host_a;
    const auto host_replacement             = allocator->cacheGroups()[0]->blockPool()->malloc(1);
    ASSERT_TRUE(host_replacement.has_value());
    ASSERT_EQ(host_replacement->size(), 1u);
    allocator->cacheGroups()[0]->blockPool()->incRef(*host_replacement);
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
    group_set_a->releaseSingleBlock(Tier::HOST, host_a, BlockTreeRefType::CACHE);
    for (const auto state : {GroupSetTransferState::DEMOTING, GroupSetTransferState::LOADING}) {
        SCOPED_TRACE(state == GroupSetTransferState::DEMOTING ? "demoting" : "loading");
        node->group_set_resources[0].transfer_state = state;
        const auto before_in_flight                 = cache->getKeySnapshot();
        cache->insert(CacheKeysType{703}, {{blocked_incoming_a, incoming_b}}, Tier::DEVICE);
        EXPECT_EQ(cache->getKeySnapshot().version, before_in_flight.version);
        EXPECT_TRUE(node->group_set_resources[0].is_empty());
        EXPECT_EQ(node->group_set_resources[0].transfer_state, state);
    }
    node->group_set_resources[0].transfer_state = GroupSetTransferState::IDLE;
    allocator->cacheGroups()[0]->blockPool()->decRef(*host_replacement);

    EXPECT_EQ(group_set_b->devicePools()[0]->refCount(original_blocks[1]), b_ref_before);
    expectDevicePattern(
        allocator->cacheGroups()[1]->convertIndexToAddr(b_layer, original_blocks[1]).kv_addr, b_bytes, 0x5a);
}

TEST_F(BlockTreeCacheFactoryTest, InsertRejectsWrongShapeAndFailsFastOnInvalidGroupPayloads) {
    const auto config    = makeCompatibleFullGroupsConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    auto       cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 1u);
    ASSERT_EQ(cache->groupSets()[0]->devicePools().size(), 2u);

    const auto groups = allocator->cacheGroups();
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

TEST_F(BlockTreeCacheFactoryTest, IndependentPoolGroupSetDependsOnlyOnPublishedTopology) {
    auto config    = makeHybridConfig();
    auto topology  = config.topologyPtr();
    auto allocator = initAllocator<CoordinatorCacheManager>(config);
    auto cache     = createBlockTreeCache(config, KVCacheConfig{}, allocator);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), 2u);
    for (const auto& group_set : cache->groupSets()) {
        EXPECT_EQ(test::publishedGroupTags(*group_set->topologyPtr()), test::publishedGroupTags(*topology));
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
              config.blockSizeBytesForGroup(config.topology().groupTags().at(0)));
}

TEST_F(BlockTreeCacheFactoryTest, CreatesDiskCacheWithoutHostCache) {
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
    ASSERT_NE(cache, nullptr);
    EXPECT_FALSE(cache->isHostCacheEnabled());
    EXPECT_TRUE(cache->isDiskCacheEnabled());
    EXPECT_EQ(cache->config().task_pool_size, 4);
    EXPECT_EQ(cache->config().transfer_worker_count, 4u);
    EXPECT_EQ(cache->config().device_disk_staging_block_count, 128u);
    EXPECT_EQ(cache->config().max_descriptors_per_transfer_batch, 8u);
    EXPECT_DOUBLE_EQ(cache->config().watermark_device.low_ratio, 0.82);
    EXPECT_DOUBLE_EQ(cache->config().watermark_device.high_ratio, 0.90);
    EXPECT_DOUBLE_EQ(cache->config().watermark_host.low_ratio, 0.0);
    EXPECT_DOUBLE_EQ(cache->config().watermark_host.high_ratio, 0.0);
    EXPECT_DOUBLE_EQ(cache->config().watermark_disk.low_ratio, 0.92);
    EXPECT_DOUBLE_EQ(cache->config().watermark_disk.high_ratio, 0.97);
    ASSERT_FALSE(cache->groupSets().empty());
    for (const auto& group_set : cache->groupSets()) {
        ASSERT_NE(group_set, nullptr);
        EXPECT_EQ(group_set->hostPool(), nullptr);
        EXPECT_NE(group_set->diskPool(), nullptr);
    }
}

TEST_F(BlockTreeCacheFactoryTest, RejectsDiskCacheForReusableLinearGroupSet) {
    const auto    config    = makeHybridConfig();
    auto          allocator = initAllocator<CoordinatorCacheManager>(config);
    KVCacheConfig kv_cache_config;
    kv_cache_config.enable_disk_cache  = true;
    kv_cache_config.disk_cache_size_mb = 1;
    kv_cache_config.disk_cache_paths   = "/unused/rejected-before-disk-init";

    expectFactoryRejects(config, allocator, kv_cache_config);
}

TEST_F(BlockTreeCacheFactoryTest, DiskCacheAllowsDisabledLinearReuse) {
    const auto                               config    = makeHybridConfig(/*disable_linear_reuse=*/true);
    auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_disabled_linear_l3");
    KVCacheConfig                            kv_cache_config;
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
    const auto config = makeTierRatioConfig();
    for (bool enable_crc : {false, true}) {
        for (const auto& [host_on, disk_on, buffered_io] : {std::array<bool, 3>{true, false, true},
                                                            {false, true, true},
                                                            {false, true, false},
                                                            {true, true, true},
                                                            {true, true, false}}) {
            SCOPED_TRACE("crc=" + std::to_string(enable_crc) + " host=" + std::to_string(host_on)
                         + " disk=" + std::to_string(disk_on) + " buffered=" + std::to_string(buffered_io));
            auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
            block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_tier_ratio");
            KVCacheConfig                            options;
            options.enable_crc             = enable_crc;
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
            const bool   crc            = enable_crc && CrcBlockCopyBatch::available();
            const size_t alignment      = disk_on && !buffered_io ? 4096 : 16;
            const auto   expectedStride = [&](const GroupSetPtr& group) {
                const size_t storage =
                    crc ? CrcBlockCopyBatch::encodedBytes(group->payloadBytes()) : group->payloadBytes();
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
}

TEST_F(BlockTreeCacheFactoryTest, DiskStagingBlockCountPropagatesAndValidates) {
    const auto config = makeSingleConfig();

    const auto makeDiskKvCacheConfig = [](const std::string& disk_path) {
        KVCacheConfig kv_cache_config;
        kv_cache_config.enable_memory_cache = false;
        kv_cache_config.enable_disk_cache   = true;
        kv_cache_config.disk_cache_size_mb  = 1;
        kv_cache_config.disk_cache_paths    = disk_path;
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

    for (const int64_t bad_block_count : {int64_t{0}, int64_t{-1}, int64_t{3}}) {
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_staging_bad_blocks");
        auto                                     kv_cache_config = makeDiskKvCacheConfig(disk_dir.path);
        kv_cache_config.disk_cache_staging_block_count           = bad_block_count;
        expectFactoryRejects(config, allocator, kv_cache_config);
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

TEST_F(BlockTreeCacheFactoryTest, TransferQueueConfigurationPropagatesAndValidates) {
    const auto config = makeSingleConfig();
    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.block_tree_transfer_worker_count   = 7;
        kv_cache_config.block_tree_business_queue_max_size = 211;
        kv_cache_config.block_tree_transfer_queue_max_size = 307;
        auto cache                                         = createBlockTreeCache(config, kv_cache_config, allocator);
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->config().transfer_worker_count, 7u);
        EXPECT_EQ(cache->config().business_queue_max_size, 211u);
        EXPECT_EQ(cache->config().transfer_queue_max_size, 307u);
    }
    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.block_tree_business_queue_max_size = 0;
        kv_cache_config.block_tree_transfer_queue_max_size = 0;
        auto cache                                         = createBlockTreeCache(config, kv_cache_config, allocator);
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->config().business_queue_max_size, 0u);
        EXPECT_EQ(cache->config().transfer_queue_max_size, 0u);
    }
    for (const auto invalid_field : {std::string("worker"), std::string("business"), std::string("transfer")}) {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        if (invalid_field == "worker") {
            kv_cache_config.block_tree_transfer_worker_count = 0;
        } else if (invalid_field == "business") {
            kv_cache_config.block_tree_business_queue_max_size = -1;
        } else {
            kv_cache_config.block_tree_transfer_queue_max_size = -1;
        }
        expectFactoryRejects(config, allocator, kv_cache_config);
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
    EXPECT_DOUBLE_EQ(cache->config().watermark_device.low_ratio, 0.61);
    EXPECT_DOUBLE_EQ(cache->config().watermark_device.high_ratio, 0.71);
    EXPECT_DOUBLE_EQ(cache->config().watermark_host.low_ratio, 0.62);
    EXPECT_DOUBLE_EQ(cache->config().watermark_host.high_ratio, 0.72);
    EXPECT_DOUBLE_EQ(cache->config().watermark_disk.low_ratio, 0.63);
    EXPECT_DOUBLE_EQ(cache->config().watermark_disk.high_ratio, 0.73);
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
    EXPECT_DOUBLE_EQ(cache->config().watermark_device.low_ratio, 0.61);
    EXPECT_DOUBLE_EQ(cache->config().watermark_device.high_ratio, 0.71);
    EXPECT_DOUBLE_EQ(cache->config().watermark_host.low_ratio, 0.62);
    EXPECT_DOUBLE_EQ(cache->config().watermark_host.high_ratio, 0.72);
    EXPECT_DOUBLE_EQ(cache->config().watermark_disk.low_ratio, 0.63);
    EXPECT_DOUBLE_EQ(cache->config().watermark_disk.high_ratio, 0.73);

    for (const auto& [low_ratio, high_ratio] : {std::pair<double, double>{0.8, 0.8},
                                                std::pair<double, double>{0.9, 0.8},
                                                std::pair<double, double>{-0.1, 0.8},
                                                std::pair<double, double>{0.1, 1.1},
                                                std::pair<double, double>{0.0, 0.8}}) {
        auto          invalid_allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig invalid_config;
        invalid_config.block_tree_device_evict_low_watermark_ratio  = low_ratio;
        invalid_config.block_tree_device_evict_high_watermark_ratio = high_ratio;
        expectFactoryRejects(config, invalid_allocator, invalid_config);
    }
}

TEST_F(BlockTreeCacheFactoryTest, FullPrefixScanConfigPropagatesAndValidates) {
    const auto config = makeSingleConfig();
    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        auto          cache = createBlockTreeCache(config, kv_cache_config, allocator);
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->config().full_prefix_scan_interval_ms, 0);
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
                ASSERT_NE(cache, nullptr);
                EXPECT_EQ(cache->isDeviceCacheEnabled(), device_on);
                EXPECT_EQ(cache->isHostCacheEnabled(), host_on);
                EXPECT_EQ(cache->isDiskCacheEnabled(), disk_on);
                ASSERT_FALSE(cache->groupSets().empty());
                for (const auto& group_set : cache->groupSets()) {
                    ASSERT_NE(group_set, nullptr);
                    EXPECT_EQ(group_set->hostPool() != nullptr, host_on);
                    EXPECT_EQ(group_set->diskPool() != nullptr, disk_on);
                    const bool expected_crc = CrcBlockCopyBatch::available() && (host_on || disk_on);
                    EXPECT_EQ(group_set->crcEnabled(), expected_crc);
                    EXPECT_EQ(group_set->storageBytes(),
                              expected_crc ? CrcBlockCopyBatch::encodedBytes(group_set->payloadBytes()) :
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
    for (bool memory : {true, false}) {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.enable_memory_cache  = memory;
        kv_cache_config.enable_disk_cache    = !memory;
        kv_cache_config.memory_cache_size_mb = overflowing_mb;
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
        kv_cache_config.enable_disk_cache  = true;
        kv_cache_config.disk_cache_size_mb = 0;
        kv_cache_config.disk_cache_paths   = disk_dir.path;
        expectFactoryRejects(config, allocator, kv_cache_config);
    }

    {
        auto          allocator = initAllocator<CoordinatorCacheManager>(config);
        KVCacheConfig kv_cache_config;
        kv_cache_config.enable_disk_cache  = true;
        kv_cache_config.disk_cache_size_mb = 1;
        kv_cache_config.disk_cache_paths   = "";
        expectFactoryRejects(config, allocator, kv_cache_config);
    }
}

TEST_F(BlockTreeCacheFactoryTest, Factory_CreatesExecutableFullSWAConfig) {
    if (!block_tree_cache_test::cudaAvailable()) {
        GTEST_SKIP() << "CUDA not available";
    }

    CacheConfig cache_config;
    cache_config.dtype              = TYPE_FP16;
    cache_config.layer_num          = 3;
    cache_config.seq_size_per_block = 1;

    std::vector<KVCacheSpecPtr> specs;
    for (size_t group_id = 0; group_id < 3; ++group_id) {
        specs.push_back(test::makeResolvedMhaSpec(
            DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/8, /*seq_size_per_block=*/1));
    }
    test::configureIndexedTestGroups(
        cache_config, specs, {{0}, {1}, {2}}, {CacheGroupType::FULL, CacheGroupType::FULL, CacheGroupType::SWA});
    std::vector<CacheGroupPolicy> policies;
    for (const auto& group : cache_config.topology().groups()) {
        policies.push_back(group.policy);
    }
    policies[2].enable_prefix_reuse = true;
    policies[2].sliding_window_size = 2;
    test::setTestGroupPolicies(cache_config, policies);

    const size_t stride = specs.front()->block_size_bytes();
    cache_config.setGroupBlockLayout({"group0", "group1", "group2"}, {8, 8, 8}, {stride, stride, stride}, {0, 0, 0});

    auto allocator = std::make_shared<CoordinatorCacheManager>(cache_config);
    allocator->setUseDeviceMallocBlockPool(true);
    ASSERT_TRUE(allocator->init());
    ASSERT_EQ(allocator->groupBlockPools().size(), 3u);

    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_factory_full_swa");
    KVCacheConfig                            kv_cache_config;
    kv_cache_config.enable_device_cache    = true;
    kv_cache_config.enable_memory_cache    = true;
    kv_cache_config.memory_cache_size_mb   = 1;
    kv_cache_config.enable_disk_cache      = true;
    kv_cache_config.disk_cache_size_mb     = 1;
    kv_cache_config.disk_cache_paths       = disk_dir.path;
    kv_cache_config.disk_cache_buffered_io = true;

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

    const std::vector<BlockTreePoolMetricsSnapshot> pool_snapshots = factory_cache->poolMetricsSnapshots();
    std::unordered_set<std::string>                 lower_pool_names;
    size_t                                          device_snapshot_count = 0;
    size_t                                          host_snapshot_count   = 0;
    size_t                                          disk_snapshot_count   = 0;
    for (const BlockTreePoolMetricsSnapshot& snapshot : pool_snapshots) {
        if (snapshot.tier == Tier::DEVICE) {
            ++device_snapshot_count;
        } else if (snapshot.tier == Tier::HOST) {
            ++host_snapshot_count;
            EXPECT_TRUE(lower_pool_names.insert(snapshot.pool_name).second);
        } else if (snapshot.tier == Tier::DISK) {
            ++disk_snapshot_count;
            EXPECT_TRUE(lower_pool_names.insert(snapshot.pool_name).second);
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
        group->hostPool()->incTreeRef(*host_block_result, BlockTreeRefType::STORE);
        group->diskPool()->incTreeRef(*disk_block_result, BlockTreeRefType::STORE);
        const BlockIdxType host_block = *host_block_result;
        const BlockIdxType disk_block = *disk_block_result;

        EXPECT_TRUE(factory_cache
                        ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                            {TransferDescriptor::deviceToHost(group->groupSetId(), device_blocks[0], host_block)}))
                        .ok());
        EXPECT_TRUE(factory_cache
                        ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                            {TransferDescriptor::hostToDisk(group->groupSetId(), host_block, disk_block)}))
                        .ok());

        block_tree_cache_test::unreferenceDeviceBlocksForTest(*group, device_blocks);
        group->hostPool()->decTreeRef(host_block, BlockTreeRefType::STORE);
        group->diskPool()->decTreeRef(disk_block, BlockTreeRefType::STORE);
    }
}

void expectCrcServiceCreated(const BlockTreeCachePtr& cache, bool expected) {
    ASSERT_NE(cache->transfer_dispatcher_, nullptr);
    const auto& engine = cache->transfer_dispatcher_->per_rank_engine_;
    ASSERT_NE(engine, nullptr);
    ASSERT_NE(engine->device_host_executor_, nullptr);
    EXPECT_EQ(engine->device_host_executor_->crc_service_ != nullptr, expected);
}

void verifyCrcResidencyRoundTrip(CacheConfig              config,
                                 const std::vector<bool>& expected_crc,
                                 bool                     with_disk  = false,
                                 bool                     enable_crc = true) {
    auto groups                                  = config.groups();
    groups.front().policy.memory_placement       = CacheMemoryPlacement::HOST_PINNED;
    groups.front().policy.charge_to_paged_budget = false;
    config.setTopology(std::move(groups), config.topology().layers());
    auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
    block_transfer_engine_test::TempDirGuard disk_dir("block_tree_residency");
    KVCacheConfig                            options;
    options.enable_crc             = enable_crc;
    options.enable_memory_cache    = true;
    options.memory_cache_size_mb   = 1;
    options.enable_disk_cache      = with_disk;
    options.disk_cache_size_mb     = 1;
    options.disk_cache_paths       = disk_dir.path;
    options.disk_cache_buffered_io = true;
    auto cache                     = createBlockTreeCache(config, options, allocator);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->groupSets().size(), expected_crc.size());
    ASSERT_NO_FATAL_FAILURE(expectCrcServiceCreated(
        cache, std::find(expected_crc.begin(), expected_crc.end(), true) != expected_crc.end()));
    std::vector<block_tree_cache_test::MultiNodeBlocks> blocks;
    std::vector<BlockIdxType>                           host_blocks;
    std::vector<TransferDescriptor>                     stores, loads;
    for (size_t index = 0; index < cache->groupSets().size(); ++index) {
        const auto& group = cache->groupSets()[index];
        EXPECT_EQ(group->crcEnabled(), expected_crc[index]);
        EXPECT_EQ(group->storageBytes(),
                  expected_crc[index] ? CrcBlockCopyBatch::encodedBytes(group->payloadBytes()) : group->payloadBytes());
        blocks.push_back(block_tree_cache_test::allocateDeviceBlocksForTest(*group, 1));
        ASSERT_EQ(blocks.back().size(), 1u);
        host_blocks.push_back(group->allocateSingleBlock(Tier::HOST, BlockTreeRefType::STORE));
        ASSERT_NE(host_blocks.back(), NULL_BLOCK_IDX);
        stores.push_back(TransferDescriptor::deviceToHost(index, blocks.back().front(), host_blocks.back()));
        loads.push_back(TransferDescriptor::hostToDevice(index, host_blocks.back(), blocks.back().front()));
    }
    const auto visit = [&](auto operation, int fill_pattern) {
        for (size_t index = 0; index < cache->groupSets().size(); ++index) {
            const auto& group = cache->groupSets()[index];
            for (size_t member = 0; member < group->devicePools().size(); ++member) {
                const auto& pool        = group->devicePools()[member];
                const auto  layer_count = group->topologyPtr()->layerIdsForGroup(group->groupTags()[member]).size();
                for (size_t layer = 0; layer < layer_count; ++layer) {
                    const auto buffers =
                        pool->convertIndexToBuffer(static_cast<int>(layer), blocks[index].front()[member]);
                    for (size_t kind = 0; kind < buffers.size(); ++kind) {
                        const uint8_t pattern =
                            fill_pattern >= 0 ? fill_pattern : 0x31 + index * 47 + member * 19 + layer * 7 + kind * 3;
                        operation(buffers[kind], pattern);
                    }
                }
            }
        }
    };
    const auto fill = [](const BlockInfo& buffer, uint8_t pattern) {
        if (buffer.is_cuda) {
            writeDevicePattern(buffer.addr, buffer.size_bytes, pattern);
        } else {
            std::memset(buffer.addr, pattern, buffer.size_bytes);
        }
    };
    const auto expect = [](const BlockInfo& buffer, uint8_t pattern) {
        if (buffer.is_cuda) {
            expectDevicePattern(buffer.addr, buffer.size_bytes, pattern);
        } else {
            const auto* data = static_cast<const uint8_t*>(buffer.addr);
            EXPECT_TRUE(
                std::all_of(data, data + buffer.size_bytes, [pattern](uint8_t byte) { return byte == pattern; }));
        }
    };
    ASSERT_NO_FATAL_FAILURE(visit(fill, -1));
    for (const auto& store : stores) {
        ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask({store})).ok());
    }
    ASSERT_NO_FATAL_FAILURE(visit(fill, 0));
    for (const auto& load : loads) {
        ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask({load})).ok());
    }
    ASSERT_NO_FATAL_FAILURE(visit(expect, -1));

    if (with_disk) {
        std::vector<BlockIdxType> disk_blocks;
        for (size_t index = 0; index < cache->groupSets().size(); ++index) {
            const auto& group = cache->groupSets()[index];
            disk_blocks.push_back(group->allocateSingleBlock(Tier::DISK, BlockTreeRefType::STORE));
            ASSERT_NE(disk_blocks.back(), NULL_BLOCK_IDX);
            ASSERT_TRUE(cache
                            ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                                {TransferDescriptor::hostToDisk(index, host_blocks[index], disk_blocks.back())}))
                            .ok());
        }
        ASSERT_NO_FATAL_FAILURE(visit(fill, 0));
        for (size_t index = 0; index < cache->groupSets().size(); ++index) {
            ASSERT_TRUE(cache
                            ->executeTransfer(block_transfer_engine_test::makeTransferTask(
                                {TransferDescriptor::diskToDevice(index, disk_blocks[index], blocks[index].front())}))
                            .ok());
            cache->groupSets()[index]->releaseSingleBlock(Tier::DISK, disk_blocks[index], BlockTreeRefType::STORE);
        }
        ASSERT_NO_FATAL_FAILURE(visit(expect, -1));
    }

    const auto protected_group = std::find(expected_crc.begin(), expected_crc.end(), true);
    if (protected_group != expected_crc.end()) {
        const size_t index = std::distance(expected_crc.begin(), protected_group);
        auto*        record =
            static_cast<uint8_t*>(cache->groupSets()[index]->hostPool()->blockBuffer(host_blocks[index]).addr);
        record[0] ^= 1;
        ASSERT_NO_FATAL_FAILURE(visit(fill, 0xa5));
        const auto error = cache->executeTransfer(block_transfer_engine_test::makeTransferTask({loads[index]}));
        EXPECT_FALSE(error.ok());
        EXPECT_EQ(error.copy_error, CacheCopyError::CRC_MISMATCH);
        // Failed loads can scatter before reporting CRC failure; restoring the source must allow reuse.
        record[0] ^= 1;
        for (const auto& load : loads) {
            ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask({load})).ok());
        }
        ASSERT_NO_FATAL_FAILURE(visit(expect, -1));
    }
    for (size_t index = 0; index < cache->groupSets().size(); ++index) {
        const auto& group = cache->groupSets()[index];
        group->releaseSingleBlock(Tier::HOST, host_blocks[index], BlockTreeRefType::STORE);
        block_tree_cache_test::unreferenceDeviceBlocksForTest(*group, blocks[index]);
    }
}

TEST_F(BlockTreeCacheFactoryTest, HostResidentBackingUsesOrdinaryCopiesWithCrcBackendAvailable) {
    for (bool enable_crc : {false, true}) {
        SCOPED_TRACE(enable_crc);
        ASSERT_NO_FATAL_FAILURE(verifyCrcResidencyRoundTrip(makeSingleConfig(), {false}, true, enable_crc));
    }
}

TEST_F(BlockTreeCacheFactoryTest, MixedResidencyBackingKeepsOneOrdinaryRecord) {
    for (bool enable_crc : {false, true}) {
        SCOPED_TRACE(enable_crc);
        ASSERT_NO_FATAL_FAILURE(
            verifyCrcResidencyRoundTrip(makeCompatibleFullGroupsConfig(), {false}, true, enable_crc));
    }
}

TEST_F(BlockTreeCacheFactoryTest, HostResidentGroupDoesNotDisableAnotherGroupsGpuCrc) {
    for (bool enable_crc : {false, true}) {
        SCOPED_TRACE(enable_crc);
        ASSERT_NO_FATAL_FAILURE(verifyCrcResidencyRoundTrip(
            makeHybridConfig(), {false, enable_crc && CrcBlockCopyBatch::available()}, false, enable_crc));
    }
}

TEST_F(BlockTreeCacheFactoryTest, ExplicitCrcConfigOverridesEnvironment) {
    for (bool enable_crc : {false, true}) {
        SCOPED_TRACE(enable_crc);
        ScopedEnvVar env("ENABLE_CRC", enable_crc ? "0" : "1");
        ASSERT_NO_FATAL_FAILURE(verifyCrcResidencyRoundTrip(
            makeHybridConfig(), {false, enable_crc && CrcBlockCopyBatch::available()}, false, enable_crc));
    }
}

void verifyCrcLocalTierBudgets(bool enable_crc, int tokens_per_block = 64) {
    const auto   config        = test::makeSimpleMhaCacheConfig(2, 8, tokens_per_block, DataType::TYPE_FP16, 1, 8);
    const bool   crc_available = enable_crc && CrcBlockCopyBatch::available();
    const size_t payload_bytes = static_cast<size_t>(tokens_per_block) * 64;
    const size_t storage_bytes = payload_bytes + (crc_available ? 16 : 0);
    for (const auto& [host_on, disk_on, buffered_io] : {std::array<bool, 3>{true, false, true},
                                                        {true, false, false},
                                                        {false, true, true},
                                                        {false, true, false},
                                                        {true, true, true},
                                                        {true, true, false}}) {
        SCOPED_TRACE("host=" + std::to_string(host_on) + " disk=" + std::to_string(disk_on)
                     + " buffered_io=" + std::to_string(buffered_io));
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_default_crc_budget");
        KVCacheConfig                            options;
        options.enable_crc             = enable_crc;
        options.enable_memory_cache    = host_on;
        options.memory_cache_size_mb   = 1;
        options.enable_disk_cache      = disk_on;
        options.disk_cache_size_mb     = 1;
        options.disk_cache_paths       = disk_dir.path;
        options.disk_cache_buffered_io = buffered_io;
        auto cache                     = createBlockTreeCache(config, options, allocator);
        ASSERT_NE(cache, nullptr);
        ASSERT_EQ(cache->groupSets().size(), 1u);
        ASSERT_NO_FATAL_FAILURE(expectCrcServiceCreated(cache, crc_available));
        const auto& group = cache->groupSets().front();
        ASSERT_EQ(group->payloadBytes(), payload_bytes);
        EXPECT_EQ(group->crcEnabled(), crc_available);
        EXPECT_EQ(group->storageBytes(), storage_bytes);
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
            const auto& executor = cache->transfer_dispatcher_->per_rank_engine_->device_disk_executor_;
            ASSERT_NE(executor, nullptr);
            const size_t staging_stride = ((storage_bytes + 4095) / 4096) * 4096;
            EXPECT_EQ(executor->full_staging_pool_->stride_bytes_, staging_stride);
            EXPECT_EQ(executor->swa_staging_pool_->stride_bytes_, staging_stride);
            if (!host_on) {
                auto& staging = *executor->full_staging_pool_;
                std::memset(staging.backing_.data(), 0xa5, staging.block_count_ * staging.stride_bytes_);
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
                host_blocks.push_back(group->allocateSingleBlock(Tier::HOST, BlockTreeRefType::STORE));
                ASSERT_NE(host_blocks.back(), NULL_BLOCK_IDX);
                const auto buffer = group->hostPool()->blockBuffer(host_blocks.back());
                EXPECT_EQ(reinterpret_cast<uintptr_t>(buffer.addr) % (direct_io ? 4096u : 16u), 0u);
                std::memset(buffer.addr, 0xa5, buffer.stride_bytes);
                stores.push_back(TransferDescriptor::deviceToHost(0, blocks, host_blocks.back()));
                loads.push_back(TransferDescriptor::hostToDevice(0, host_blocks.back(), blocks));
            }
            if (disk_on) {
                disk_blocks.push_back(group->allocateSingleBlock(Tier::DISK, BlockTreeRefType::STORE));
                ASSERT_NE(disk_blocks.back(), NULL_BLOCK_IDX);
                if (host_on) {
                    disk_stores.push_back(TransferDescriptor::hostToDisk(0, host_blocks.back(), disk_blocks.back()));
                    disk_loads.push_back(TransferDescriptor::diskToHost(0, disk_blocks.back(), host_blocks.back()));
                } else {
                    stores.push_back(TransferDescriptor::deviceToDisk(0, blocks, disk_blocks.back()));
                    loads.push_back(TransferDescriptor::diskToDevice(0, disk_blocks.back(), blocks));
                }
            }
        }
        if (host_on) {
            const auto first  = reinterpret_cast<uintptr_t>(group->hostPool()->blockBuffer(host_blocks[0]).addr);
            const auto second = reinterpret_cast<uintptr_t>(group->hostPool()->blockBuffer(host_blocks[1]).addr);
            EXPECT_EQ(std::max(first, second) - std::min(first, second), expected_stride);
        }
        const auto target_group = allocator->cacheGroups().front();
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
            for (const auto block : host_blocks) {
                std::memset(group->hostPool()->blockBuffer(block).addr, 0xa5, group->storageBytes());
            }
            ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask(disk_loads)).ok());
        }
        ASSERT_NO_FATAL_FAILURE(visit(false, true));
        ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask(loads)).ok());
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
                                            [](uint8_t byte) { return byte == 0; }));
                }
            }
        }
        for (const auto block : host_blocks) {
            group->releaseSingleBlock(Tier::HOST, block, BlockTreeRefType::STORE);
        }
        for (const auto block : disk_blocks) {
            group->releaseSingleBlock(Tier::DISK, block, BlockTreeRefType::STORE);
        }
        block_tree_cache_test::unreferenceDeviceBlocksForTest(*group, device_blocks);
    }
}

TEST_F(BlockTreeCacheFactoryTest, DefaultCrcAtPageBoundaryUsesEncodedStrideInLocalTierBudgets) {
    ASSERT_TRUE(KVCacheConfig{}.enable_crc);
    ASSERT_NO_FATAL_FAILURE(verifyCrcLocalTierBudgets(true));
}

TEST_F(BlockTreeCacheFactoryTest, DisabledCrcUsesOrdinaryStrideAndNoCrcWorkspace) {
    ASSERT_NO_FATAL_FAILURE(verifyCrcLocalTierBudgets(false));
}

TEST_F(BlockTreeCacheFactoryTest, DisabledCrcPreservesDirectIoAlignmentAndClearsPadding) {
    ASSERT_NO_FATAL_FAILURE(verifyCrcLocalTierBudgets(false, 4));
}

void verifyLocalTierIntegrityProtection(bool enable_crc) {
    const auto config        = makeSingleConfig();
    const bool crc_available = enable_crc && CrcBlockCopyBatch::available();
    for (const Tier tier : {Tier::HOST, Tier::DISK}) {
        SCOPED_TRACE(tier == Tier::HOST ? "host-only" : "disk-only");
        auto                                     allocator = initAllocator<CoordinatorCacheManager>(config);
        block_transfer_engine_test::TempDirGuard disk_dir("block_tree_cache_default_crc_transfer");
        KVCacheConfig                            options;
        options.enable_crc             = enable_crc;
        options.enable_memory_cache    = tier == Tier::HOST;
        options.memory_cache_size_mb   = 1;
        options.enable_disk_cache      = tier == Tier::DISK;
        options.disk_cache_size_mb     = 1;
        options.disk_cache_paths       = disk_dir.path;
        options.disk_cache_buffered_io = true;
        auto cache                     = createBlockTreeCache(config, options, allocator);
        ASSERT_NE(cache, nullptr);
        ASSERT_EQ(cache->groupSets().size(), 1u);
        const auto& group = cache->groupSets().front();
        EXPECT_EQ(group->crcEnabled(), crc_available);
        const auto device_blocks = block_tree_cache_test::allocateDeviceBlocksForTest(*group, 1);
        ASSERT_EQ(device_blocks.size(), 1u);
        ASSERT_EQ(device_blocks.front().size(), 1u);
        const BlockIdxType lower_block = group->allocateSingleBlock(tier, BlockTreeRefType::STORE);
        ASSERT_NE(lower_block, NULL_BLOCK_IDX);
        const auto   device_block = device_blocks.front().front();
        const auto   target_group = allocator->cacheGroups().front();
        const size_t layer_bytes  = target_group->config().kvBlockStrideBytes();
        auto*        first_layer  = static_cast<uint8_t*>(target_group->convertIndexToAddr(0, device_block).kv_addr);
        auto*        second_layer = static_cast<uint8_t*>(target_group->convertIndexToAddr(1, device_block).kv_addr);
        writeDevicePattern(first_layer, layer_bytes, 0x35);
        writeDevicePattern(second_layer, layer_bytes, 0x79);
        const auto store =
            tier == Tier::HOST ?
                TransferDescriptor::deviceToHost(group->groupSetId(), device_blocks.front(), lower_block) :
                TransferDescriptor::deviceToDisk(group->groupSetId(), device_blocks.front(), lower_block);
        const auto load =
            tier == Tier::HOST ?
                TransferDescriptor::hostToDevice(group->groupSetId(), lower_block, device_blocks.front()) :
                TransferDescriptor::diskToDevice(group->groupSetId(), lower_block, device_blocks.front());
        ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask({store})).ok());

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
        if (crc_available) {
            EXPECT_FALSE(result.ok());
            EXPECT_EQ(result.copy_error, CacheCopyError::CRC_MISMATCH);
        } else {
            // Disabled CRC and unsupported builds copy the payload without interpreting a footer.
            EXPECT_TRUE(result.ok());
            expectDevicePattern(first_layer, 1, 0xca);
            expectDevicePattern(first_layer + 1, layer_bytes - 1, 0x35);
            expectDevicePattern(second_layer, layer_bytes, 0x79);
        }
        record.front() ^= 0xff;
        ASSERT_NO_FATAL_FAILURE(writeRecord());
        ASSERT_TRUE(cache->executeTransfer(block_transfer_engine_test::makeTransferTask({load})).ok());
        expectDevicePattern(first_layer, layer_bytes, 0x35);
        expectDevicePattern(second_layer, layer_bytes, 0x79);
        group->releaseSingleBlock(tier, lower_block, BlockTreeRefType::STORE);
        block_tree_cache_test::unreferenceDeviceBlocksForTest(*group, device_blocks);
    }
}

TEST_F(BlockTreeCacheFactoryTest, DefaultLocalTierTransfersUseAvailableIntegrityProtection) {
    ASSERT_NO_FATAL_FAILURE(verifyLocalTierIntegrityProtection(true));
}

TEST_F(BlockTreeCacheFactoryTest, DisabledCrcCopiesCorruptedLocalTierPayloadWithoutIntegrityError) {
    ASSERT_NO_FATAL_FAILURE(verifyLocalTierIntegrityProtection(false));
}

TEST_F(BlockTreeCacheFactoryTest, DeviceOnlyDoesNotCreateEncodedStorage) {
    const auto config    = makeSingleConfig();
    auto       allocator = initAllocator<CoordinatorCacheManager>(config);
    for (bool enable_crc : {false, true}) {
        SCOPED_TRACE(enable_crc);
        KVCacheConfig options;
        options.enable_crc          = enable_crc;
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

}  // namespace rtp_llm
