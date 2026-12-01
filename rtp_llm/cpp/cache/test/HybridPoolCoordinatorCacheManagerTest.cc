#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/AsyncProfilingScope.h"

#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
#include "rtp_llm/cpp/cache/metrics/CachePoolMetrics.h"
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/StorageBackend.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockDeleteTestPublisher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/LinearKVCacheSpec.h"
#include "rtp_llm/cpp/cache/MHAKVCacheSpec.h"
#include "rtp_llm/cpp/cache/test/BlockPoolTestHelper.h"
#include "rtp_llm/cpp/cache/test/BlockTreeCacheAllocatorTestHelper.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/config/ModelConfig.h"
#include "rtp_llm/cpp/disaggregate/cache_store/CacheStore.h"
#include "rtp_llm/cpp/disaggregate/cache_store/MemoryUtil.h"
#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "rtp_llm/cpp/testing/TestLogCapture.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace test {
using block_tree_cache_test::allocateBlockForTest;
using block_tree_cache_test::BlockTreeCacheTestPeer;

using TestHybridPoolCoordinatorCacheManager = BlockTreeCacheTestAllocator<CoordinatorCacheManager>;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Build a tiny multi-pool config with LINEAR(layers 0,1) and FULL(layers 2,3).
// Topology assigns group IDs by tag; each group has its own per-group block budget,
// so TestHybridPoolCoordinatorCacheManager creates two independent BlockPools.
static CacheConfig makeTinyMultiPoolHybridConfig(uint32_t       linear_block_num = 6,
                                                 uint32_t       full_block_num   = 8,
                                                 CacheGroupType second_type      = CacheGroupType::FULL,
                                                 const std::string& linear_tag   = "linear",
                                                 const std::string& second_tag   = "") {
    CacheConfig config;
    config.dtype              = rtp_llm::DataType::TYPE_FP16;
    config.layer_num          = 4;
    config.seq_size_per_block = 4;
    config.reuse_cache_tail_blocks = 2;

    const auto resolved_second_tag = second_tag.empty() ? (second_type == CacheGroupType::SWA ? "swa" : "full") :
                                                         second_tag;
    auto linear_spec = makeResolvedLinearSpec(config.dtype,
                                              1,
                                              1,
                                              1,
                                              1,
                                              2,
                                              static_cast<uint32_t>(config.seq_size_per_block),
                                              config.dtype,
                                              config.dtype,
                                              linear_tag);
    auto full_spec = makeResolvedMhaSpec(
        config.dtype, 1, 1, static_cast<uint32_t>(config.seq_size_per_block), resolved_second_tag);

    config.fromGroupedSpecs({linear_spec, full_spec},
                            {{0, 1}, {2, 3}},
                            {CacheGroupType::LINEAR, second_type},
                            {linear_tag, resolved_second_tag});

    const auto linear_stride = linear_spec->block_size_bytes();
    const auto full_stride   = full_spec->block_size_bytes();
    config.setGroupBlockLayout({linear_tag, resolved_second_tag},
                               {linear_block_num, full_block_num},
                               {linear_stride, full_stride},
                               {0, 0});
    return config;
}

static CacheConfig makeTinySwaMultiPoolHybridConfig(uint32_t linear_block_num = 6, uint32_t swa_block_num = 8) {
    return makeTinyMultiPoolHybridConfig(linear_block_num, swa_block_num, CacheGroupType::SWA);
}

static CacheConfig makeTinyFullSwaMultiPoolHybridConfig(uint32_t full_block_num = 12, uint32_t swa_block_num = 12) {
    CacheConfig config;
    config.dtype              = DataType::TYPE_FP16;
    config.layer_num          = 4;
    config.seq_size_per_block = 4;
    config.reuse_cache_tail_blocks = 2;

    auto full_spec                 = makeResolvedMhaSpec(config.dtype, 1, 1, 4, "full");
    auto swa_spec                  = makeResolvedMhaSpec(config.dtype, 1, 1, 4, "swa");
    auto full_policy               = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto swa_policy                = defaultCacheGroupPolicy(CacheGroupType::SWA);
    swa_policy.enable_prefix_reuse = true;
    swa_policy.sliding_window_size = 8;
    config.fromGroupedSpecs({full_spec, swa_spec},
                            {{0, 1}, {2, 3}},
                            {CacheGroupType::FULL, CacheGroupType::SWA},
                            {"full", "swa"},
                            {full_policy, swa_policy});

    const size_t full_stride = full_spec->block_size_bytes();
    const size_t swa_stride  = swa_spec->block_size_bytes();
    config.setGroupBlockLayout({"full", "swa"}, {full_block_num, swa_block_num}, {full_stride, swa_stride}, {0, 0});
    return config;
}

struct MemoryStorageState {
    std::mutex                                                        mutex;
    std::unordered_map<CacheKeyType, std::unordered_set<std::string>> groups_by_key;
};

class InlineStorageBackendExecutor: public StorageBackendExecutor {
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

class ManualStorageBackendExecutor: public StorageBackendExecutor {
public:
    bool start() override {
        return true;
    }
    bool submit(Task task, BlockTreeTaskClass = BlockTreeTaskClass::BACKGROUND) override {
        std::lock_guard<std::mutex> lock(mutex_);
        tasks_.push_back(std::move(task));
        return true;
    }
    void shutdown() noexcept override {
        while (runOne()) {}
    }

    bool runOne() {
        Task task;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (tasks_.empty()) {
                return false;
            }
            task = std::move(tasks_.front());
            tasks_.pop_front();
        }
        task();
        return true;
    }

    size_t pendingCount() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return tasks_.size();
    }

private:
    mutable std::mutex mutex_;
    std::deque<Task>   tasks_;
};

class PolicyMemoryStorageBackend: public StorageBackend {
public:
    explicit PolicyMemoryStorageBackend(
        std::shared_ptr<MemoryStorageState>     state,
        std::shared_ptr<StorageBackendExecutor> executor = std::make_shared<InlineStorageBackendExecutor>()):
        StorageBackend(std::move(executor)), state_(std::move(state)) {}
    ~PolicyMemoryStorageBackend() override {
        shutdown();
    }

    size_t matchedKeys() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return matched_keys_;
    }
    std::vector<std::vector<std::string>> writeGroupTags() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return write_group_tags_;
    }
    std::vector<std::vector<std::string>> readGroupTags() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return read_group_tags_;
    }

protected:
    bool initImpl() override {
        return true;
    }
    StorageMatchResult matchImpl(const StorageRequest& request) override {
        size_t matched = request.local_matched_blocks_num;
        {
            std::lock_guard<std::mutex> storage_lock(state_->mutex);
            for (size_t candidate = request.local_matched_blocks_num + 1; candidate <= request.handles.size();
                 ++candidate) {
                bool found = true;
                for (size_t key_index = request.local_matched_blocks_num; found && key_index < candidate; ++key_index) {
                    const auto stored = state_->groups_by_key.find((*request.keys)[key_index]);
                    for (const auto& handle : request.handles[key_index]) {
                        const auto& tag = handle.tag;
                        if (isHandleRequired(key_index, candidate, handle.tag)
                            && (stored == state_->groups_by_key.end() || !stored->second.count(tag))) {
                            found = false;
                            break;
                        }
                    }
                }
                if (found) {
                    matched = candidate;
                }
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            matched_keys_ = matched;
        }
        return {matched, nullptr};
    }

    void readImpl(const StorageRequest& request, const std::shared_ptr<StorageBackendMatchMeta>&) override {
        std::vector<std::vector<std::string>> group_tags;
        for (const auto& handles : request.handles) {
            group_tags.emplace_back();
            for (const auto& handle : handles) {
                group_tags.back().push_back(handle.tag);
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            read_group_tags_ = std::move(group_tags);
        }
    }

    void writeImpl(const StorageRequest& request) override {
        std::vector<std::vector<std::string>> group_tags(request.handles.size());
        {
            std::lock_guard<std::mutex> storage_lock(state_->mutex);
            for (size_t key_index = 0; key_index < request.handles.size(); ++key_index) {
                auto& stored = state_->groups_by_key[(*request.keys)[key_index]];
                for (const auto& handle : request.handles[key_index]) {
                    const auto& tag = handle.tag;
                    stored.insert(tag);
                    group_tags[key_index].push_back(tag);
                }
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            write_group_tags_ = std::move(group_tags);
        }
    }

private:
    std::shared_ptr<MemoryStorageState>   state_;
    mutable std::mutex                    mutex_;
    size_t                                matched_keys_{0};
    std::vector<std::vector<std::string>> write_group_tags_;
    std::vector<std::vector<std::string>> read_group_tags_;
};

static ModelConfig makeTinyDSV4ModelConfig() {
    ModelConfig mc;
    mc.num_layers                                      = 5;
    mc.hidden_size                                     = 32;
    mc.attn_config.head_num                            = 4;
    mc.attn_config.kv_head_num                         = 1;
    mc.attn_config.size_per_head                       = 8;
    mc.attn_config.rope_head_dim                       = 4;
    mc.attn_config.sliding_window                      = 128;
    mc.attn_config.indexer_head_dim                    = 8;
    mc.attn_config.indexer_head_num                    = 2;
    mc.attn_config.indexer_topk                        = 16;
    mc.attn_config.o_groups                            = 2;
    mc.attn_config.o_lora_rank                         = 16;
    mc.attn_config.tokens_per_block                    = 128;
    mc.attn_config.layer_compress_ratios               = {4, 128, 4, 128, 0};
    mc.hybrid_attention_config.enable_hybrid_attention = true;
    setDsv4KvCacheSpecs(mc, mc.attn_config.layer_compress_ratios);
    return mc;
}

static ModelConfig makeProModelConfig() {
    ModelConfig mc;
    mc.num_layers                   = 61;
    mc.hidden_size                  = 7168;
    mc.attn_config.head_num         = 128;
    mc.attn_config.kv_head_num      = 1;
    mc.attn_config.size_per_head    = 512;
    mc.attn_config.rope_head_dim    = 64;
    mc.attn_config.sliding_window   = 128;
    mc.attn_config.indexer_head_dim = 128;
    mc.attn_config.indexer_head_num = 64;
    mc.attn_config.indexer_topk     = 1024;
    mc.attn_config.o_groups         = 16;
    mc.attn_config.o_lora_rank      = 1024;
    mc.attn_config.tokens_per_block = 128;
    std::vector<int> ratios;
    ratios.push_back(128);
    ratios.push_back(128);
    for (int i = 2; i < 61; i++) {
        ratios.push_back((i % 2 == 0) ? 4 : 128);
    }
    ratios.push_back(0);
    mc.attn_config.layer_compress_ratios = ratios;
    setDsv4KvCacheSpecs(mc, mc.attn_config.layer_compress_ratios);
    return mc;
}

// Build a DSV4 7-pool CacheConfig with independent groups.
static CacheConfig makeDSV4HybridPoolConfig(uint32_t block_num = 200, int cp_size = 1) {
    auto mc                                            = makeProModelConfig();
    mc.hybrid_attention_config.enable_hybrid_attention = true;
    ParallelismConfig pc;
    pc.role_type                          = RoleType::PREFILL;
    pc.tp_size                            = cp_size;
    pc.prefill_cp_config.kv_cache_sharded = cp_size > 1;
    auto              config = CacheConfigCreator::createWarmupConfig(mc, pc, 0);
    config.finalizeBlockNums(block_num, RuntimeConfig{});
    return config;
}

static CacheConfig makeTinyDSV4HybridPoolConfig(uint32_t block_num = 8) {
    auto              mc = makeTinyDSV4ModelConfig();
    ParallelismConfig pc;
    auto              config = CacheConfigCreator::createWarmupConfig(mc, pc, 0);
    config.finalizeBlockNums(block_num, RuntimeConfig{});
    return config;
}

static void setExplicitBlocksForGroup(CacheConfig& config, const std::string& tag, uint32_t block_num) {
    ASSERT_NO_THROW(config.group(tag));
    auto groups = config.groups();
    for (auto& group : groups) {
        if (group.tag == tag) {
            group.policy.explicit_block_num     = block_num;
            group.policy.charge_to_paged_budget = block_num > 0;
        }
    }
    config.setTopology(std::move(groups), config.topology().layers());
}

// Only explicitly sized pools opt into pinned host memory.
static std::vector<std::string> setPinnedHostPlacementForExplicitIndependentGroups(CacheConfig& config) {
    auto                     groups = config.groups();
    std::vector<std::string> pinned_tags;
    for (auto& group : groups) {
        if (group.policy.explicit_block_num > 0) {
            group.policy.memory_placement       = CacheMemoryPlacement::HOST_PINNED;
            group.policy.charge_to_paged_budget = false;
            pinned_tags.push_back(group.tag);
        }
    }
    config.setTopology(std::move(groups), config.topology().layers());
    return pinned_tags;
}

static void setGroupReservable(CacheConfig& config, const std::string& tag, bool reservable) {
    ASSERT_NO_THROW(config.group(tag));
    auto groups = config.groups();
    for (auto& group : groups) {
        if (group.tag == tag) {
            group.policy.reservable = reservable;
        }
    }
    config.setTopology(std::move(groups), config.topology().layers());
}

static std::string firstExplicitGroup(const CacheConfig& config) {
    for (const auto& group : config.groups()) {
        if (group.policy.explicit_block_num > 0) {
            return group.tag;
        }
    }
    ADD_FAILURE() << "missing explicit cache group";
    return {};
}

static DeviceBlockPoolPtr poolForTag(const CoordinatorCacheManager& allocator, const std::string& tag) {
    for (const auto& group : allocator.cacheGroups()) {
        if (group->tag() == tag) {
            return group->blockPool();
        }
    }
    throw std::runtime_error("missing test pool for tag " + tag);
}

static CompleteTokenIdsPtr makeCompleteTokenIds(int batch_size, int seq_length, int seq_size_per_block) {
    auto  cti        = std::make_shared<CompleteTokenIds>(batch_size, batch_size, seq_length + 64, seq_size_per_block);
    auto  input_ids  = torch::empty({(int64_t)seq_length}, torch::kInt32);
    auto* token_data = input_ids.data_ptr<int32_t>();
    for (int i = 0; i < seq_length; ++i) {
        token_data[i] = i + 1;
    }
    auto gi             = std::make_shared<GenerateInput>();
    gi->input_ids       = input_ids;
    gi->generate_config = std::make_shared<GenerateConfig>();
    cti->init(gi);
    return cti;
}

static BatchKVCacheResourcePtr makeBatchResource(int batch_size, const CacheConfig& config) {
    auto res = std::make_shared<BatchKVCacheResource>();
    res->resetBatchSize(batch_size);
    res->initGroups(config.topologyPtr());
    return res;
}

static size_t validBlockCount(const BlockIndicesType& blocks) {
    return static_cast<size_t>(
        std::count_if(blocks.begin(), blocks.end(), [](BlockIdxType block) { return !isNullBlockIdx(block); }));
}

static std::shared_ptr<TestHybridPoolCoordinatorCacheManager>
makeAllocator(const CacheConfig& config, RoleType role_type = RoleType::PDFUSION, int64_t reserve_block_ratio = 0) {
    return std::make_shared<TestHybridPoolCoordinatorCacheManager>(
        config, AllocationType::DEVICE, nullptr, reserve_block_ratio, role_type);
}

class RecordingMemoryUtil: public MemoryUtil {
public:
    bool regUserMr(void*, uint64_t, bool gpu, uint64_t) override {
        reg_gpu_flags.push_back(gpu);
        return true;
    }

    bool deregUserMr(void*, bool gpu) override {
        dereg_gpu_flags.push_back(gpu);
        return true;
    }

    bool isMemoryMr(void*, uint64_t, bool, bool) override {
        return false;
    }

    bool findMemoryMr(void*, void*, uint64_t, bool, bool) override {
        return false;
    }

    bool isRdmaMode() override {
        return true;
    }

    std::vector<bool> reg_gpu_flags;
    std::vector<bool> dereg_gpu_flags;
};

class RecordingCacheStore: public CacheStore {
public:
    explicit RecordingCacheStore(std::shared_ptr<MemoryUtil> memory_util): memory_util_(std::move(memory_util)) {}

    void store(const std::shared_ptr<RequestBlockBuffer>&, CacheStoreStoreDoneCallback callback) override {
        if (callback) {
            callback(false, CacheStoreErrorCode::InvalidParams);
        }
    }

    void load(const std::shared_ptr<RequestBlockBuffer>&,
              CacheStoreLoadDoneCallback callback,
              const std::string&,
              uint32_t,
              uint32_t,
              uint32_t,
              int,
              int) override {
        if (callback) {
            callback(false, CacheStoreErrorCode::InvalidParams);
        }
    }

    std::shared_ptr<LoadContext> loadBuffers(const std::vector<std::shared_ptr<RequestBlockBuffer>>&,
                                             const std::string&,
                                             uint32_t,
                                             uint32_t,
                                             int64_t,
                                             LoadContext::CheckCancelFunc,
                                             int,
                                             int) override {
        return nullptr;
    }

    std::shared_ptr<StoreContext> storeBuffers(const std::vector<std::shared_ptr<RequestBlockBuffer>>&,
                                               int64_t) override {
        return nullptr;
    }

    std::shared_ptr<RemoteStoreTask>
    submitRemoteStoreTask(const std::shared_ptr<RemoteStoreRequest>&,
                          const std::shared_ptr<CacheStoreRemoteStoreMetricsCollector>&,
                          RemoteStoreTask::CheckCancelFunc) override {
        return nullptr;
    }

    void releaseRemoteStoreTask(const std::shared_ptr<RemoteStoreTask>&) override {}

    bool regUserBuffers(const std::vector<std::shared_ptr<BlockBuffer>>&) override {
        return true;
    }

    std::shared_ptr<BlockBuffer> findUserBuffer(const std::string&) override {
        return nullptr;
    }

    const std::shared_ptr<MemoryUtil>& getMemoryUtil() const override {
        return memory_util_;
    }

    void debugInfo() override {}

private:
    std::shared_ptr<MemoryUtil> memory_util_;
};

struct PoolCounters {
    size_t free_blocks;
    size_t total_blocks;
};

static std::vector<PoolCounters> snapshotPoolCounters(const CoordinatorCacheManagerPtr& allocator) {
    std::vector<PoolCounters> counters;
    counters.reserve(allocator->groupBlockPools().size());
    for (const auto& pool : allocator->groupBlockPools()) {
        counters.push_back({pool->freeBlocksNum(), pool->totalBlocksNum()});
    }
    return counters;
}

static void expectPoolCountersEq(const CoordinatorCacheManagerPtr& allocator,
                                 const std::vector<PoolCounters>&  expected) {
    ASSERT_EQ(allocator->groupBlockPools().size(), expected.size());
    for (size_t group_id = 0; group_id < expected.size(); ++group_id) {
        const auto& pool = allocator->groupBlockPools()[group_id];
        EXPECT_EQ(pool->freeBlocksNum(), expected[group_id].free_blocks) << "group_id=" << group_id;
        EXPECT_EQ(pool->totalBlocksNum(), expected[group_id].total_blocks) << "group_id=" << group_id;
    }
}

class HybridPoolCoordinatorCacheManagerTest: public ::testing::Test {
protected:
    void SetUp() override {
        rtp_llm::initLogger();
        createDevice();
    }
};

TEST_F(HybridPoolCoordinatorCacheManagerTest, RecomputeDetachesPerPoolAndRollsBackOnShortfall) {
    const auto config    = makeTinyMultiPoolHybridConfig();
    auto       allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    auto        resource = makeBatchResource(2, config);
    const auto& pools    = allocator->groupBlockPools();
    ASSERT_EQ(pools.size(), 2u);
    BlockIndicesType old_blocks;
    for (int group = 0; group < 2; ++group) {
        auto block = pools[group]->malloc();
        ASSERT_TRUE(block.has_value());
        old_blocks.push_back(*block);
        pools[group]->incTreeRef(*block, BlockTreeRefType::CACHE);
        for (int batch = 0; batch < resource->batchSize(); ++batch) {
            pools[group]->incRef(*block);
            resource->mutableBlockIds(batch, config.groupTags()[group]).assign({*block});
        }
    }
    // Identical IDs in independent pools must be tracked separately.
    ASSERT_EQ(old_blocks[0], old_blocks[1]);
    const auto first_pool_free = pools[0]->freeBlocksNum();
    auto       held_blocks     = pools[1]->malloc(pools[1]->freeBlocksNum());
    ASSERT_TRUE(held_blocks.has_value());
    pools[1]->incRef(*held_blocks);
    EXPECT_FALSE(allocator->detachSharedBlocksForRecompute(resource, 0));
    EXPECT_EQ(pools[0]->freeBlocksNum(), first_pool_free);
    for (int group = 0; group < 2; ++group) {
        EXPECT_EQ(pools[group]->refCount(old_blocks[group]), 3u);
        for (int batch = 0; batch < resource->batchSize(); ++batch) {
            EXPECT_EQ(resource->blocks(batch, config.groupTags()[group])[0], old_blocks[group]);
        }
    }
    pools[1]->decRef(*held_blocks);

    ASSERT_TRUE(allocator->detachSharedBlocksForRecompute(resource, 0));
    for (int group = 0; group < 2; ++group) {
        const auto replacement = resource->blocks(0, config.groupTags()[group])[0];
        EXPECT_NE(replacement, old_blocks[group]);
        EXPECT_EQ(resource->blocks(1, config.groupTags()[group])[0], replacement);
        EXPECT_EQ(pools[group]->refCount(replacement), 2u);
        EXPECT_EQ(pools[group]->refCount(old_blocks[group]), 1u);
    }
    allocator->free({resource, makeCompleteTokenIds(2, 4, 4)});
    for (int group = 0; group < 2; ++group) {
        pools[group]->decTreeRef(old_blocks[group], BlockTreeRefType::CACHE);
        EXPECT_EQ(pools[group]->freeBlocksNum(), pools[group]->totalBlocksNum());
    }
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, RecomputeReplacesFrozenLoadTargetsAfterOrdinaryRelease) {
    const auto config    = makeTinyMultiPoolHybridConfig();
    auto       allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    auto             resource = makeBatchResource(1, config);
    const auto&      pools    = allocator->groupBlockPools();
    BlockIndicesType old_blocks;
    for (size_t group = 0; group < pools.size(); ++group) {
        auto block = pools[group]->malloc();
        ASSERT_TRUE(block.has_value());
        old_blocks.push_back(*block);
        pools[group]->incRef(*block);
        resource->mutableBlockIds(0, config.groupTags()[group]).assign({*block});
        pools[group]->incTreeRef(*block, BlockTreeRefType::LOAD);
        pools[group]->freezeBlock(*block);
        pools[group]->decTreeRef(*block, BlockTreeRefType::LOAD);
    }
    ASSERT_TRUE(allocator->detachSharedBlocksForRecompute(resource, 0));
    for (size_t group = 0; group < pools.size(); ++group) {
        EXPECT_NE(resource->blocks(0, config.groupTags()[group])[0], old_blocks[group]);
        EXPECT_EQ(pools[group]->refCount(old_blocks[group]), 1u);
        EXPECT_EQ(pools[group]->referencedBlocksNum(BlockTreeRefType::LOAD), 0u);
        EXPECT_EQ(pools[group]->referencedBlocksNum(BlockTreeRefType::FROZEN), 1u);
    }
    allocator->free({resource, makeCompleteTokenIds(1, 4, 4)});
    for (const auto& pool : pools) {
        EXPECT_EQ(pool->freeBlocksNum(), pool->totalBlocksNum() - 1);
        EXPECT_EQ(pool->availableBlocksNum(), pool->totalBlocksNum() - 1);
    }
    const auto metrics_list = allocator->poolMetrics();
    ASSERT_EQ(metrics_list.size(), pools.size());
    for (const auto& metrics_data : metrics_list) {
        SCOPED_TRACE(metrics_data.pool_name);
        EXPECT_EQ(metrics_data.frozen_ref_blocks, 1u);
        EXPECT_EQ(metrics_data.load_ref_blocks, 0u);
        EXPECT_EQ(metrics_data.request_ref_blocks, 0u);
    }
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, RecomputePreservesCompactCpReadyPrefix) {
    ParallelismConfig parallelism;
    parallelism.role_type                          = RoleType::PREFILL;
    parallelism.prefill_cp_config.kv_cache_sharded = true;
    SpecBuildContext context;
    context.dtype                   = DataType::TYPE_FP32;
    context.seq_size_per_block      = 128;
    context.kernel_tokens_per_block = 128;
    context.parallelism_config      = &parallelism;
    context.gen_num_per_cycle       = 1;

    for (const int cp_size : {2, 4}) {
        SCOPED_TRACE(cp_size);
        parallelism.tp_size                 = cp_size;
        const int device_ready_reuse_length = context.seq_size_per_block * cp_size;
        for (const std::string tag : {"swa_kv", "csa_state"}) {
            SCOPED_TRACE(tag);
            const auto  desc = makeDsv4Desc(tag, "state", 4, DataType::TYPE_FP32);
            const auto  spec = SpecBuilder::build(desc, context);
            CacheConfig config;
            config.dtype     = context.dtype;
            config.layer_num = 1;
            config.seq_size_per_block               = context.seq_size_per_block;
            config.fromGroupedSpecs({spec}, {{0}}, {CacheGroupType::SWA}, {tag}, {SpecBuilder::groupPolicy(desc)});
            config.setGroupBlockLayout({tag}, {8}, {spec->block_size_bytes()}, {0});
            ASSERT_EQ(config.group(tag).seqSizePerBlock(), device_ready_reuse_length);
            auto mapper = std::make_shared<CPSlotMapper>(0, cp_size, context.seq_size_per_block);
            ASSERT_TRUE(mapper->compactLastRankGroup(config, tag));
            auto allocator = makeAllocator(config, RoleType::PREFILL);
            ASSERT_TRUE(allocator->init());
            allocator->setCPSlotMapper(mapper);
            auto       resource = makeBatchResource(1, config);
            auto       tokens   = makeCompleteTokenIds(1, 2 * device_ready_reuse_length, context.seq_size_per_block);
            MallocInfo malloc_info{resource, tokens};
            malloc_info.enable_cache_lookup = false;
            ASSERT_TRUE(allocator->malloc(malloc_info).success);
            const auto original = resource->blocks(0, tag);
            ASSERT_EQ(original.size(), 2u);
            const auto pool = allocator->groupBlockPools()[0];
            pool->incTreeRef(original, BlockTreeRefType::CACHE);
            const auto block_tensor = [&](BlockIdxType block) {
                const auto buffer = pool->convertIndexToBuffer(0, block).front();
                return torch::from_blob(buffer.addr,
                                        {static_cast<int64_t>(buffer.size_bytes)},
                                        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
            };
            const auto prefix = block_tensor(original[0]).fill_(37).clone();

            ASSERT_TRUE(allocator->detachSharedBlocksForRecompute(resource, device_ready_reuse_length));
            const auto& ids = resource->mutableBlockIds(0, tag);
            EXPECT_EQ(ids.blocks()[0], original[0]);
            EXPECT_TRUE(torch::equal(block_tensor(ids.blocks()[0]), prefix));
            EXPECT_NE(ids.blocks()[1], original[1]);
            const auto kernel_blocks_per_kv = config.group(tag).kernelBlocksPerKvBlock();
            EXPECT_EQ(ids.kernelBlocks()[0], original[0] * kernel_blocks_per_kv);
            EXPECT_EQ(ids.kernelBlocks()[kernel_blocks_per_kv], ids.blocks()[1] * kernel_blocks_per_kv);
            EXPECT_EQ(pool->refCount(original[0]), 2u);
            EXPECT_EQ(pool->refCount(original[1]), 1u);
            EXPECT_EQ(pool->refCount(ids.blocks()[1]), 1u);
            allocator->free({resource, tokens});
            pool->decTreeRef(original, BlockTreeRefType::CACHE);
            EXPECT_EQ(pool->freeBlocksNum(), pool->totalBlocksNum());
        }
    }
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, LinearReplayReservesOnlyTheCurrentStateBlock) {
    // MTP Verify reconstructs the accepted LINEAR state in its replay log;
    // proposal slots are needed by FULL attention, not by the LINEAR pool.
    auto config = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/4, /*full_block_num=*/8);
    config.linear_replay.group_ids = {static_cast<int>(config.topology().groupIdForTag("linear"))};
    auto allocator = makeAllocator(config, RoleType::DECODE);
    ASSERT_TRUE(allocator->init());

    auto resource = makeBatchResource(1, config);
    auto tokens = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/3, /*seq_size_per_block=*/4);
    tokens->setReserveStep(4);
    MallocInfo info{resource, tokens};
    info.enable_cache_lookup = false;
    info.reuse_cache = false;

    // The three proposed tokens stay in the existing 4-token FULL page until
    // they cross its boundary; only one additional FULL page is needed here.
    EXPECT_EQ(allocator->getNeedBlocks(info), 3);
    ASSERT_TRUE(allocator->malloc(info).success);
    ASSERT_EQ(resource->blocksNum(0, "linear"), 1u);
    ASSERT_EQ(resource->blocksNum(0, "full"), 2u);
    EXPECT_EQ(validBlockCount(resource->blocks(0, "linear")), 1u);
    EXPECT_EQ(validBlockCount(resource->blocks(0, "full")), 2u);
    allocator->free(FreeInfo{resource, tokens});
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, OrdinaryLinearGroupReservesProposalSlotsOnDecode) {
    auto config = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/8);
    auto allocator = makeAllocator(config, RoleType::DECODE);
    ASSERT_TRUE(allocator->init());

    auto resource = makeBatchResource(1, config);
    auto tokens = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/3, /*seq_size_per_block=*/4);
    tokens->setReserveStep(4);
    MallocInfo info{resource, tokens};
    info.enable_cache_lookup = false;
    info.reuse_cache = false;

    // Initial Prefill allocates the prompt state. Incremental Decode adds
    // the three LINEAR proposal slots.
    EXPECT_EQ(allocator->getNeedBlocks(info), 3);
    ASSERT_TRUE(allocator->malloc(info).success);
    ASSERT_EQ(resource->blocksNum(0, "linear"), 1u);

    ASSERT_TRUE(allocator->malloc(info).success);
    EXPECT_EQ(resource->blocksNum(0, "linear"), 4u);
    EXPECT_EQ(validBlockCount(resource->blocks(0, "linear")), 4u);
    EXPECT_EQ(resource->blocksNum(0, "full"), 2u);
    allocator->free(FreeInfo{resource, tokens});
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, RequestWritebackRetentionPreservesAlignedSwaWindow) {
    for (int alignment : {0, 4, 8, 16}) {
        const auto config    = makeTinyFullSwaMultiPoolHybridConfig(128, 128);
        auto       allocator = makeAllocator(config, RoleType::DECODE);
        ASSERT_TRUE(allocator->init());
        auto resource = makeBatchResource(1, config);
        resource->setWritebackAlignmentTokens(alignment);
        const int generation_end = 65;
        const int estimated_peak =
            allocator->estimateBatchPeakNeedBlocks(resource, 1, 1, generation_end - 1, 0, false, 1);
        int observed_peak = 0;
        for (int seq = 1; seq <= generation_end; ++seq) {
            auto       tokens = makeCompleteTokenIds(1, seq, 4);
            MallocInfo info{resource, tokens};
            info.reuse_cache         = false;
            info.enable_cache_lookup = false;
            ASSERT_TRUE(allocator->malloc(info).success);
            int used = 0;
            for (const auto& pool : allocator->groupBlockPools()) {
                used += pool->totalBlocksNum() - pool->freeBlocksNum();
            }
            observed_peak = std::max(observed_peak, used);
            if (alignment > 0 && seq >= 2 * alignment) {
                const int   endpoint_slot = (seq / alignment * alignment) / 4;
                const auto& blocks        = resource->blocks(0, "swa");
                ASSERT_GT(endpoint_slot, 1);
                EXPECT_FALSE(isNullBlockIdx(blocks[endpoint_slot - 2]));
                EXPECT_FALSE(isNullBlockIdx(blocks[endpoint_slot - 1]));
            }
            if (alignment == 0 && seq == 9) {
                EXPECT_TRUE(isNullBlockIdx(resource->blocks(0, "swa")[0]));
            }
        }
        EXPECT_GE(estimated_peak, observed_peak);
        allocator->free({resource, makeCompleteTokenIds(1, generation_end, 4)});
        for (const auto& pool : allocator->groupBlockPools()) {
            EXPECT_EQ(pool->freeBlocksNum(), pool->totalBlocksNum());
        }
    }
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, ResidentInsertProtectsAllReusableGroups) {
    const CacheConfig                                            config = makeTinyFullSwaMultiPoolHybridConfig(12, 12);
    const std::shared_ptr<TestHybridPoolCoordinatorCacheManager> allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    const BatchKVCacheResourcePtr seed = makeBatchResource(1, config);
    seed->setBatchCacheKeys(0, CacheKeysType{100, 200});
    const std::shared_ptr<CompleteTokenIds> tokens = makeCompleteTokenIds(1, 8, 4);
    MallocInfo                              malloc_info{seed, tokens};
    malloc_info.enable_cache_lookup = false;
    ASSERT_TRUE(allocator->malloc(malloc_info).success);
    {
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{seed, tokens, /*is_resident=*/false}, resident_prefix_length);
    }
    const std::vector<TreeNode*> seeded_path = allocator->blockTreeCacheOwner()->tree()->findNode({100, 200});
    ASSERT_EQ(seeded_path.size(), 2u);
    seeded_path.back()->group_set_resources[0].transfer_state = GroupSetTransferState::LOAD_PENDING;
    {
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{seed, tokens, /*is_resident=*/true}, resident_prefix_length);
        EXPECT_EQ(resident_prefix_length, 1u);
    }
    EXPECT_TRUE(seeded_path.front()->is_resident);
    EXPECT_FALSE(seeded_path.back()->is_resident);
    seeded_path.back()->group_set_resources[0].transfer_state = GroupSetTransferState::IDLE;
    {
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(InsertInfo{seed, tokens, /*is_resident=*/true}, resident_prefix_length);
        EXPECT_EQ(resident_prefix_length, 2u);
    }
    allocator->free(FreeInfo{seed, tokens});

    const BlockTreeCachePtr&     cache = allocator->blockTreeCacheOwner();
    const std::vector<TreeNode*> path  = cache->tree()->findNode({100, 200});
    ASSERT_EQ(path.size(), 2u);
    for (const TreeNode* node : path) {
        EXPECT_TRUE(node->is_resident);
    }
    EXPECT_EQ(cache->getStats().device_heap_total_size, 0u);
    EXPECT_EQ(cache->evictForGroupSet({0, 0}, 12), 0);
    EXPECT_EQ(cache->evictForGroupSet({1, 0}, 12), 0);
    BlockTreeMatchResult match = cache->match({100, 200});
    EXPECT_EQ(match.matched_device_blocks, 2u);
    block_tree_cache_test::releaseRequestRefsForTest(*cache, match.matched_device_resources);
}

static void runStorageRoundTrip(const CacheConfig&                           config,
                                const CacheKeysType&                         writer_keys,
                                int                                          writer_seq_len,
                                const CacheKeysType&                         reader_keys,
                                int                                          reader_seq_len,
                                const std::shared_ptr<CPSlotMapper>&         cp_mapper,
                                const std::vector<std::vector<std::string>>& expected_write_groups,
                                const std::vector<std::vector<std::string>>& expected_read_groups) {
    auto          state          = std::make_shared<MemoryStorageState>();
    auto          writer_backend = std::make_shared<PolicyMemoryStorageBackend>(state);
    auto          writer         = makeAllocator(config);
    KVCacheConfig remote_config;
    remote_config.enable_remote_cache = true;
    writer->setBlockTreeCacheConfigForTest(remote_config);
    writer->setStorageBackendForTest(writer_backend);
    ASSERT_TRUE(writer->init());
    writer->setCPSlotMapper(cp_mapper);

    auto writer_resource = makeBatchResource(/*batch_size=*/1, config);
    writer_resource->setBatchCacheKeys(0, writer_keys);
    auto       writer_tokens = makeCompleteTokenIds(/*batch_size=*/1, writer_seq_len, config.seq_size_per_block);
    MallocInfo writer_malloc{writer_resource, writer_tokens};
    writer_malloc.enable_cache_lookup          = false;
    writer_malloc.reuse_cache                  = true;
    writer_malloc.enable_remove_skipped_blocks = false;
    ASSERT_TRUE(writer->malloc(writer_malloc).success);
    {
        size_t resident_prefix_length = 0;
        writer->insertIntoCache(InsertInfo{writer_resource, writer_tokens, /*is_resident=*/false},
                                resident_prefix_length);
    }
    const auto sorted_handles_by_key = [](std::vector<std::vector<std::string>> rows) {
        for (auto& row : rows) {
            std::sort(row.begin(), row.end());
        }
        return rows;
    };
    // The sparse keys and their member tags are the contract; handle order
    // within one key follows topology and does not change the stored payload.
    EXPECT_EQ(sorted_handles_by_key(writer_backend->writeGroupTags()), sorted_handles_by_key(expected_write_groups));

    auto reader_backend = std::make_shared<PolicyMemoryStorageBackend>(state);
    auto reader         = makeAllocator(config);
    reader->setBlockTreeCacheConfigForTest(remote_config);
    reader->setStorageBackendForTest(reader_backend);
    ASSERT_TRUE(reader->init());
    reader->setCPSlotMapper(cp_mapper);

    auto reader_resource = makeBatchResource(/*batch_size=*/1, config);
    reader_resource->setBatchCacheKeys(0, reader_keys);
    auto       reader_tokens = makeCompleteTokenIds(/*batch_size=*/1, reader_seq_len, config.seq_size_per_block);
    MallocInfo reader_malloc{reader_resource, reader_tokens};
    reader_malloc.enable_cache_lookup          = true;
    reader_malloc.reuse_cache                  = true;
    reader_malloc.enable_remove_skipped_blocks = false;
    auto result                                = reader->malloc(reader_malloc);
    ASSERT_TRUE(result.success);
    ASSERT_NE(result.async_context, nullptr);
    result.async_context->waitDone();
    EXPECT_TRUE(result.async_context->success());
    EXPECT_EQ(reader_backend->matchedKeys(), 4u);
    EXPECT_EQ(sorted_handles_by_key(reader_backend->readGroupTags()), sorted_handles_by_key(expected_read_groups));

    reader->free(FreeInfo{reader_resource, reader_tokens});
    writer->free(FreeInfo{writer_resource, writer_tokens});

    // A completed context may outlive its allocator, including while a
    // settlement worker still holds the context after publishing completion.
    std::weak_ptr<CoordinatorCacheManager> reader_owner = reader;
    reader.reset();
    EXPECT_TRUE(reader_owner.expired());
    EXPECT_TRUE(result.async_context->success());
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, StorageRoundTripUsesSparseFullLinearShape) {
    const auto          config = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/12, /*full_block_num=*/12);
    const CacheKeysType stored_keys{100, 101, 102, 103};
    const CacheKeysType request_keys{100, 101, 102, 103, 104, 105};
    runStorageRoundTrip(config,
                        stored_keys,
                        /*writer_seq_len=*/16,
                        request_keys,
                        /*reader_seq_len=*/21,
                        nullptr,
                        {{"full"}, {"full"}, {"linear", "full"}, {"linear", "full"}},
                        {{"full"}, {"full"}, {"full"}, {"linear", "full"}});
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, StorageRoundTripUsesFullSwaWindowShape) {
    const auto          config = makeTinyFullSwaMultiPoolHybridConfig();
    const CacheKeysType stored_keys{200, 201, 202, 203};
    const CacheKeysType request_keys{200, 201, 202, 203, 204, 205};
    runStorageRoundTrip(config,
                        stored_keys,
                        /*writer_seq_len=*/16,
                        request_keys,
                        /*reader_seq_len=*/21,
                        nullptr,
                        {{"full"}, {"full"}, {"full", "swa"}, {"full", "swa"}},
                        {{"full"}, {"full"}, {"full", "swa"}, {"full", "swa"}});
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, StorageRoundTripMapsCpCanonicalFullLinearTargets) {
    const auto          config = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/16, /*full_block_num=*/16);
    const CacheKeysType stored_keys{300, 301, 302, 303, 304, 305, 306, 307};
    const CacheKeysType request_keys{300, 301, 302, 303, 304, 305, 306, 307, 308, 309};
    auto                cp_mapper = std::make_shared<CPSlotMapper>(/*cp_rank=*/0, /*cp_size=*/2, /*block_size=*/4);
    runStorageRoundTrip(config,
                        stored_keys,
                        /*writer_seq_len=*/32,
                        request_keys,
                        /*reader_seq_len=*/41,
                        cp_mapper,
                        {{"full"}, {"full"}, {"full"}, {"linear", "full"}},
                        {{"full"}, {"full"}, {"full"}, {"linear", "full"}});
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DestroyingAllocatorAbortsDeferredBackendMatch) {
    const auto    config    = makeTinyFullSwaMultiPoolHybridConfig();
    auto          state     = std::make_shared<MemoryStorageState>();
    auto          executor  = std::make_shared<ManualStorageBackendExecutor>();
    auto          backend   = std::make_shared<PolicyMemoryStorageBackend>(state, executor);
    auto          allocator = makeAllocator(config);
    KVCacheConfig remote_config;
    remote_config.enable_remote_cache = true;
    allocator->setBlockTreeCacheConfigForTest(remote_config);
    allocator->setStorageBackendForTest(backend);
    ASSERT_TRUE(allocator->init());

    auto resource = makeBatchResource(/*batch_size=*/1, config);
    resource->setBatchCacheKeys(0, {7001});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/8, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{resource, token_ids};
    malloc_info.enable_cache_lookup = true;
    malloc_info.reuse_cache         = true;
    auto result                     = allocator->malloc(malloc_info);
    ASSERT_TRUE(result.success);
    ASSERT_NE(result.async_context, nullptr);
    ASSERT_FALSE(result.async_context->done());
    ASSERT_EQ(executor->pendingCount(), 1u);

    std::weak_ptr<CoordinatorCacheManager> owner = allocator;
    allocator.reset();
    EXPECT_TRUE(owner.expired());
    EXPECT_TRUE(result.async_context->done());
    EXPECT_FALSE(result.async_context->success());
    EXPECT_EQ(resource->curBlocksNum(), 0u);
    // Destruction drains the queued match after closing callback admission.
    EXPECT_EQ(executor->pendingCount(), 0u);
}

// ---------------------------------------------------------------------------
// Init / per-group pool creation
// ---------------------------------------------------------------------------

TEST_F(HybridPoolCoordinatorCacheManagerTest, InitCreatesIndependentBlockPoolPerGroup) {
    auto config    = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/8);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    ASSERT_EQ(allocator->groupBlockPools().size(), 2u);
    EXPECT_NE(poolForTag(*allocator, "linear"), poolForTag(*allocator, "full"));

    // Per-pool totalBlocksNum = group_block_nums[group_id] - 1 (block 0 reserved).
    EXPECT_EQ(poolForTag(*allocator, "linear")->totalBlocksNum(), 6u - 1u);
    EXPECT_EQ(poolForTag(*allocator, "full")->totalBlocksNum(), 8u - 1u);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, SwaDefaultRegionGroupPoolUsesGpuBacking) {
    auto config    = makeTinySwaMultiPoolHybridConfig(/*linear_block_num=*/6, /*swa_block_num=*/8);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    ASSERT_EQ(allocator->groupBlockPools().size(), 2u);
    EXPECT_EQ(allocator->groupBlockPools()[0]->where(), MemoryType::MEMORY_GPU);
    EXPECT_EQ(allocator->groupBlockPools()[1]->where(), MemoryType::MEMORY_GPU);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, ExposesAllIndependentPools) {
    // Every tag exposes its independent pool through the same API.
    auto config    = makeTinyMultiPoolHybridConfig();
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    ASSERT_EQ(allocator->groupBlockPools().size(), 2u);
    EXPECT_NE(allocator->groupBlockPools()[0], allocator->groupBlockPools()[1]);
}

// ---------------------------------------------------------------------------
// Aggregated counters
// ---------------------------------------------------------------------------

TEST_F(HybridPoolCoordinatorCacheManagerTest, TotalAndFreeBlocksAggregateAcrossGroups) {
    auto config    = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/8);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    const size_t expected_total = (6u - 1u) + (8u - 1u);
    EXPECT_EQ(allocator->totalBlocksNum(), expected_total);
    EXPECT_EQ(allocator->freeBlocksNum(), expected_total);
    EXPECT_EQ(allocator->availableBlocksNum(), expected_total);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, AvailableCapacityAggregatesCanonicalPerPoolCounts) {
    auto config    = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/8);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    const auto& pools = allocator->groupBlockPools();
    ASSERT_EQ(pools.size(), 2u);
    const auto full_pool = poolForTag(*allocator, "full");
    ASSERT_NE(full_pool, nullptr);

    const size_t total_available             = allocator->availableBlocksNum();
    const size_t tokens_before               = allocator->availableTokensNum();
    const auto   capacity_before             = allocator->tokenCapacity(config.seq_size_per_block);
    auto expected_available_capacity = [&]() {
        return full_pool->availableBlocksNum() * config.group("full").seqSizePerBlock();
    };

    const std::optional<BlockIdxType> block = full_pool->malloc();
    ASSERT_TRUE(block.has_value());
    EXPECT_EQ(allocator->availableBlocksNum(), total_available - 1);
    EXPECT_LT(allocator->availableTokensNum(), tokens_before);
    EXPECT_EQ(allocator->tokenCapacity(config.seq_size_per_block).available_tokens, expected_available_capacity());

    full_pool->incTreeRef(*block, BlockTreeRefType::CACHE);
    EXPECT_EQ(allocator->availableBlocksNum(), total_available);
    EXPECT_EQ(allocator->availableTokensNum(), tokens_before);
    EXPECT_EQ(allocator->tokenCapacity(config.seq_size_per_block).available_tokens, capacity_before.available_tokens);

    full_pool->incRef(*block);
    EXPECT_EQ(allocator->availableBlocksNum(), total_available - 1);
    EXPECT_LT(allocator->availableTokensNum(), tokens_before);
    full_pool->decRef(*block);
    EXPECT_EQ(allocator->availableBlocksNum(), total_available);
    EXPECT_EQ(allocator->availableTokensNum(), tokens_before);

    full_pool->decTreeRef(*block, BlockTreeRefType::CACHE);

    const auto                       linear_pool  = poolForTag(*allocator, "linear");
    const std::optional<BlockIdxType> linear_block = linear_pool->malloc();
    ASSERT_TRUE(linear_block.has_value());
    EXPECT_EQ(allocator->tokenCapacity(config.seq_size_per_block).available_tokens, capacity_before.available_tokens);
    EXPECT_EQ(allocator->tokenCapacity(config.seq_size_per_block).available_tokens, expected_available_capacity());
    linear_pool->incTreeRef(*linear_block, BlockTreeRefType::CACHE);
    EXPECT_EQ(allocator->tokenCapacity(config.seq_size_per_block).available_tokens, capacity_before.available_tokens);
    linear_pool->decTreeRef(*linear_block, BlockTreeRefType::CACHE);

    EXPECT_EQ(allocator->freeBlocksNum(), allocator->totalBlocksNum());
    EXPECT_EQ(allocator->availableBlocksNum(), total_available);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, TokenAggregatorsUseFullGroupCapacity) {
    auto config = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/8);
    // Token capacity aggregators use FULL groups first: 7 blocks * 4 tokens.
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    EXPECT_EQ(allocator->maxAvailableTokensNum(), 28u);
    EXPECT_EQ(allocator->availableTokensNum(), 28u);
    EXPECT_EQ(allocator->totalTokensNum(), 28u);
    EXPECT_EQ(allocator->tokenCapacity(config.seq_size_per_block).total_tokens, 28u);
    EXPECT_EQ(allocator->tokenCapacity(config.seq_size_per_block).available_tokens, 28u);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, TokenAggregatorsUseCPVirtualBlockSizeForFullGroups) {
    auto config    = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/8);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    EXPECT_EQ(allocator->maxAvailableTokensNum(), 7u * 4u);
    EXPECT_EQ(allocator->availableTokensNum(), 7u * 4u);

    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(/*cp_rank=*/0, /*cp_size=*/2, /*block_size=*/4));

    EXPECT_EQ(allocator->maxAvailableTokensNum(), 7u * 8u);
    EXPECT_EQ(allocator->availableTokensNum(), 7u * 8u);
    EXPECT_EQ(allocator->tokenCapacity(config.seq_size_per_block).total_tokens, 7u * 8u);
    EXPECT_EQ(allocator->tokenCapacity(config.seq_size_per_block).available_tokens, 7u * 8u);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, TokenAggregatorsFallBackToGlobalSeqSize) {
    auto config               = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/6);
    config.seq_size_per_block = 4;
    auto allocator            = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    EXPECT_EQ(allocator->maxAvailableTokensNum(), 5u * 4u);
    EXPECT_EQ(allocator->availableTokensNum(), 5u * 4u);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, IndependentPoolsUseOneBalancedReferenceCount) {
    auto config    = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/8);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    auto pool0 = allocator->groupBlockPools()[0];
    auto pool1 = allocator->groupBlockPools()[1];

    const size_t free_total_before = allocator->freeBlocksNum();
    auto         g0_blocks         = pool0->malloc(2).value();
    auto         g1_blocks         = pool1->malloc(3).value();
    ASSERT_EQ(g0_blocks.size(), 2u);
    ASSERT_EQ(g1_blocks.size(), 3u);
    pool0->incRef(g0_blocks);
    pool1->incRef(g1_blocks);

    EXPECT_EQ(allocator->freeBlocksNum(), free_total_before - 5u);
    for (const auto block : g0_blocks) {
        EXPECT_EQ(pool0->refCount(block), 1u);
    }
    for (const auto block : g1_blocks) {
        EXPECT_EQ(pool1->refCount(block), 1u);
    }

    // A second holder on the same numeric block id remains pool-local.
    pool0->incRef(g0_blocks[0]);
    pool1->incRef(g1_blocks[0]);
    EXPECT_EQ(pool0->refCount(g0_blocks[0]), 2u);
    EXPECT_EQ(pool1->refCount(g1_blocks[0]), 2u);

    pool0->decRef(g0_blocks);
    pool1->decRef(g1_blocks);
    EXPECT_EQ(allocator->freeBlocksNum(), free_total_before - 2u);

    pool0->decRef(g0_blocks[0]);
    pool1->decRef(g1_blocks[0]);
    EXPECT_EQ(allocator->freeBlocksNum(), free_total_before);
}

// ---------------------------------------------------------------------------
// Address / buffer lookups
// ---------------------------------------------------------------------------

TEST_F(HybridPoolCoordinatorCacheManagerTest, ConvertIndexToAddrAndBufferDefault) {
    auto config    = makeTinyMultiPoolHybridConfig();
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    // Layer in linear group.
    {
        auto addr = allocator->convertIndexToAddr(/*layer_id=*/0, /*block_id=*/1);
        EXPECT_NE(addr.kv_addr, nullptr);
        auto bufs = allocator->convertIndexToBuffer(/*layer_id=*/0, /*block_id=*/1);
        ASSERT_FALSE(bufs.empty());
        EXPECT_NE(bufs[0].addr, nullptr);
    }
    // Layer in full group.
    {
        auto addr = allocator->convertIndexToAddr(/*layer_id=*/3, /*block_id=*/1);
        EXPECT_NE(addr.kv_addr, nullptr);
        auto bufs = allocator->convertIndexToBuffer(/*layer_id=*/3, /*block_id=*/1);
        ASSERT_FALSE(bufs.empty());
        EXPECT_NE(bufs[0].addr, nullptr);
    }
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, ConvertIndexToBufferPartitionDefault) {
    auto config    = makeTinyMultiPoolHybridConfig();
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    auto bufs = allocator->convertIndexToBuffer(
        /*layer_id=*/3, /*block_id=*/1, /*partition_count=*/1, /*partition_id=*/0);
    ASSERT_FALSE(bufs.empty());
    EXPECT_NE(bufs[0].addr, nullptr);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, ConvertIndexToAddrAndBufferByGroup) {
    auto config    = makeTinyMultiPoolHybridConfig();
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    const auto& group_tag      = config.soleGroupForLayer(0).tag;
    auto        addr_default   = allocator->convertIndexToAddr(/*layer_id=*/0, group_tag, /*block_id=*/1);
    auto        addr_via_layer = allocator->convertIndexToAddr(/*layer_id=*/0, /*block_id=*/1);
    EXPECT_EQ(addr_default.kv_addr, addr_via_layer.kv_addr);

    auto bufs_default = allocator->convertIndexToBuffer(/*layer_id=*/0, group_tag, /*block_id=*/1);
    ASSERT_FALSE(bufs_default.empty());
    EXPECT_NE(bufs_default[0].addr, nullptr);

    auto bufs_partitioned = allocator->convertIndexToBuffer(
        /*layer_id=*/0, group_tag, /*block_id=*/1, /*partition_count=*/1, /*partition_id=*/0);
    ASSERT_FALSE(bufs_partitioned.empty());
    EXPECT_NE(bufs_partitioned[0].addr, nullptr);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, AllLayerCacheBaseExposesPerLayerAndPerGroupTensors) {
    auto config    = makeTinyMultiPoolHybridConfig();
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    auto layout = allocator->allLayerCacheBase();
    ASSERT_EQ(layout.topology().layers().size(), config.topology().layers().size());
    for (const auto& layer : config.topology().layers()) {
        EXPECT_EQ(layout.topology().layer(layer.layer_id).group_tags, layer.group_tags);
    }
    for (const auto& group : config.topology().groups()) {
        EXPECT_EQ(layout.topology().group(group.tag).policy.group_type, group.policy.group_type);
    }
    EXPECT_EQ(layout.groups().size(), static_cast<size_t>(config.groupNums()));
    for (size_t i = 0; i < static_cast<size_t>(config.layer_all_num()); ++i) {
        const auto& layer = layout.topology().layer(static_cast<int>(i));
        ASSERT_FALSE(layer.group_tags.empty());
        for (const auto& tag : layer.group_tags) {
            EXPECT_TRUE(layout.group(tag).hasLayer(i)) << "layer " << i << " tag=" << tag;
        }
    }
}

// ---------------------------------------------------------------------------
// regUserMr / getMrCostTimeMs
// ---------------------------------------------------------------------------

TEST_F(HybridPoolCoordinatorCacheManagerTest, RegUserMrWithoutCacheStoreIsNoOpAndZeroCost) {
    auto config    = makeTinyMultiPoolHybridConfig();
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    // No CacheStore is plumbed in: regUserMr should be a benign no-op for every
    // group pool, and the aggregated MR cost remains zero.
    EXPECT_NO_THROW(allocator->regUserMr(/*model_id=*/0, /*cache_store=*/nullptr));
    EXPECT_EQ(allocator->getMrCostTimeMs(), 0);
}

// ---------------------------------------------------------------------------
static CacheConfig makeTwoFullPoolConfig() {
    CacheConfig config;
    config.dtype              = DataType::TYPE_FP16;
    config.layer_num          = 2;
    config.seq_size_per_block = 4;
    auto a                    = makeResolvedMhaSpec(config.dtype, 1, 1, 4, "a");
    auto b                    = makeResolvedMhaSpec(config.dtype, 1, 1, 4, "b");
    config.fromGroupedSpecs({a, b}, {{0}, {1}}, {CacheGroupType::FULL, CacheGroupType::FULL}, {"a", "b"});
    config.setGroupBlockLayout({"a", "b"}, {12, 12}, {a->block_size_bytes(), b->block_size_bytes()}, {0, 0});
    return config;
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, MissingEvictCallbackWarnsOnlyForReusableGroups) {
    auto config                  = makeTwoFullPoolConfig();
    auto reusable                = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto disabled                = reusable;
    disabled.enable_prefix_reuse = false;
    setTestGroupPolicies(config, {disabled, reusable});
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    const auto  groups = allocator->cacheGroups();
    const auto& a      = groups.at(config.topology().groupIdForTag("a"));
    const auto& b      = groups.at(config.topology().groupIdForTag("b"));
    b->setEvictCallback({});

    TestLogCapture logs("missing_evict_callback");
    EXPECT_TRUE(a->ensureFreeBlocks(a->freeBlocksNum()));
    EXPECT_FALSE(a->ensureFreeBlocks(a->freeBlocksNum() + 1));
    EXPECT_FALSE(a->ensureFreeBlocks(a->freeBlocksNum() + 1));
    EXPECT_FALSE(b->ensureFreeBlocks(b->freeBlocksNum() + 1));
    const auto content = logs.content();
    EXPECT_EQ(content.find("no BlockTree eviction callback for tag=a,"), std::string::npos);
    EXPECT_NE(content.find("no BlockTree eviction callback for tag=b,"), std::string::npos);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, SecondMemberEvictionUsesItsOwnFreeBlockCount) {
    const auto config    = makeTwoFullPoolConfig();
    auto       allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    const auto& cache = allocator->blockTreeCacheOwner();
    ASSERT_EQ(cache->groupSets().size(), 1u);
    const auto& tags = cache->groupSets().front()->groupTags();
    ASSERT_EQ(tags.size(), 2u);
    ASSERT_TRUE(seedCompleteBlockTreePath(allocator, {10}).success);

    const auto  groups      = allocator->cacheGroups();
    const auto& first       = groups.at(config.topology().groupIdForTag(tags[0]))->blockPool();
    const auto& second      = groups.at(config.topology().groupIdForTag(tags[1]));
    const auto  first_free  = first->freeBlocksNum();
    const auto  second_free = second->freeBlocksNum();
    // A competing allocation consumes member 0's released block during the joint drop.
    std::optional<BlockIdxType> held;
    auto publisher = std::make_shared<block_tree_cache_test::BlockDeleteTestPublisher>([&](CacheKeyType) {
        held = first->malloc();
        ASSERT_TRUE(held.has_value());
        first->incRef(*held);
    });
    cache->setEventPublisher(publisher, {tags[0]});
    EXPECT_TRUE(second->ensureFreeBlocks(second_free + 1));
    cache->setEventPublisher(nullptr, {});
    ASSERT_TRUE(held.has_value());
    EXPECT_EQ(first->freeBlocksNum(), first_free);
    EXPECT_EQ(second->freeBlocksNum(), second_free + 1);
    first->decRef(*held);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, InitAllocationEvictsOnlyForRemainingMemberShortfalls) {
    const auto config = makeTwoFullPoolConfig();
    for (const size_t second_pool_free : {3u, 1u}) {
        SCOPED_TRACE(second_pool_free);
        auto allocator = makeAllocator(config, RoleType::PDFUSION, /*reserve_block_ratio=*/5);
        ASSERT_TRUE(allocator->init());
        ASSERT_EQ(allocator->reserveBlocksNum(), 1u);
        ASSERT_EQ(allocator->blockTreeCacheOwner()->groupSets().size(), 1u);
        ASSERT_TRUE(seedCompleteBlockTreePath(allocator, {10, 20, 30, 40, 50}).success);
        const auto&                   pools = allocator->groupBlockPools();
        std::vector<BlockIndicesType> held;
        for (size_t i = 0; i < pools.size(); ++i) {
            const size_t free = i == 0 ? 3 : second_pool_free;
            ASSERT_GT(pools[i]->freeBlocksNum(), free);
            auto blocks = pools[i]->malloc(pools[i]->freeBlocksNum() - free);
            ASSERT_TRUE(blocks.has_value());
            pools[i]->incRef(*blocks);
            held.push_back(std::move(*blocks));
        }

        MallocInfo info{makeBatchResource(1, config), makeCompleteTokenIds(1, 16, 4)};
        info.enable_cache_lookup = false;
        auto profile             = AsyncProfileSession::start(512);
        ASSERT_NE(profile, nullptr);
        const auto result = allocator->malloc(info);
        const auto events = profile->finish();
        const auto calls  = std::count_if(events.begin(), events.end(), [](const auto& event) {
            return event.record.operation == "force_drop" && event.record.stage == "lock_hold";
        });
        EXPECT_TRUE(result.success);
        EXPECT_EQ(calls, second_pool_free == 3 ? 1 : 2);
        EXPECT_EQ(pools[0]->freeBlocksNum(), 3 - second_pool_free);
        EXPECT_EQ(pools[1]->freeBlocksNum(), 0u);
        allocator->free({info.batch_kv_cache_resource, info.complete_token_ids});
        for (size_t i = 0; i < pools.size(); ++i) {
            pools[i]->decRef(held[i]);
        }
    }
}

// hasAvailableBlocksForReserve via reserve_block_ratio
// ---------------------------------------------------------------------------

TEST_F(HybridPoolCoordinatorCacheManagerTest, ReserveRatioIsAppliedToEachGroupPoolForInitMalloc) {
    auto config    = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/4);
    auto allocator = makeAllocator(config, RoleType::PDFUSION, /*reserve_block_ratio=*/50);
    ASSERT_TRUE(allocator->init());

    // seq_len=4 -> 1 block per group.
    auto batch_res = makeBatchResource(/*batch_size=*/1, config);
    batch_res->setBatchCacheKeys(0, CacheKeysType{100});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/4, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{batch_res, token_ids};
    malloc_info.enable_cache_lookup = false;
    malloc_info.reuse_cache         = false;
    auto result                     = allocator->malloc(malloc_info);
    EXPECT_TRUE(result.success);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, ReserveBlocksRejectsWhenGroupCannotMeetItsShare) {
    // Force a group whose free_blocks < need + group_reserve_blocks.
    auto config    = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/4);
    auto allocator = makeAllocator(config, RoleType::PDFUSION, /*reserve_block_ratio=*/100);
    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchResource(/*batch_size=*/1, config);
    batch_res->setBatchCacheKeys(0, CacheKeysType{100});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/4, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{batch_res, token_ids};
    malloc_info.enable_cache_lookup = false;
    malloc_info.reuse_cache         = false;
    malloc_info.verbose             = false;
    auto result                     = allocator->malloc(malloc_info);
    EXPECT_FALSE(result.success);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, PoolMetricsReportReserveBlocks) {
    auto              config        = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/8);
    constexpr int64_t reserve_ratio = 50;
    auto              allocator     = makeAllocator(config, RoleType::PDFUSION, reserve_ratio);
    ASSERT_TRUE(allocator->init());

    const auto metrics_list = allocator->poolMetrics();
    ASSERT_EQ(metrics_list.size(), 2u);
    const auto linear_gid = config.topology().groupIdForTag("linear");
    const auto full_gid   = config.topology().groupIdForTag("full");
    EXPECT_EQ("linear", metrics_list[linear_gid].pool_name);
    EXPECT_EQ("full", metrics_list[full_gid].pool_name);
    EXPECT_EQ(metrics_list[0].used_blocks, metrics_list[0].total_blocks - metrics_list[0].free_blocks);
    EXPECT_EQ(metrics_list[1].used_blocks, metrics_list[1].total_blocks - metrics_list[1].free_blocks);

    const size_t total_blocks = metrics_list[0].total_blocks + metrics_list[1].total_blocks;
    EXPECT_EQ(allocator->reserveBlocksNum() * metrics_list[0].total_blocks / total_blocks,
              metrics_list[0].reserve_blocks);
    EXPECT_EQ(allocator->reserveBlocksNum() * metrics_list[1].total_blocks / total_blocks,
              metrics_list[1].reserve_blocks);
}

static const CachePoolMetrics* findFinalPoolSnapshot(const std::vector<CachePoolMetrics>& metrics_list,
                                                     const std::string&                   pool_name) {
    const CachePoolMetrics* found = nullptr;
    for (const CachePoolMetrics& metrics_data : metrics_list) {
        if (metrics_data.pool_name != pool_name) {
            continue;
        }
        if (found != nullptr) {
            ADD_FAILURE() << "duplicate final pool metrics_data: " << pool_name;
            return nullptr;
        }
        found = &metrics_data;
    }
    if (found == nullptr) {
        ADD_FAILURE() << "missing final pool metrics_data: " << pool_name;
    }
    return found;
}

static size_t distinctValidBlockCount(const BlockIndicesType& blocks) {
    std::unordered_set<BlockIdxType> distinct;
    for (BlockIdxType block : blocks) {
        if (!isNullBlockIdx(block)) {
            distinct.insert(block);
        }
    }
    return distinct.size();
}

static void
expectSameFinalPoolMetrics(const CachePoolMetrics& expected, const CachePoolMetrics& actual, const std::string& stage) {
    const std::string context = "pool=" + actual.pool_name + " stage=" + stage;
    EXPECT_EQ(actual.tier, expected.tier) << context;
    EXPECT_EQ(actual.block_size_bytes, expected.block_size_bytes) << context;
    EXPECT_EQ(actual.total_blocks, expected.total_blocks) << context;
    EXPECT_EQ(actual.reserve_blocks, expected.reserve_blocks) << context;
    EXPECT_EQ(actual.free_blocks, expected.free_blocks) << context;
    EXPECT_EQ(actual.used_blocks, expected.used_blocks) << context;
    EXPECT_EQ(actual.available_blocks, expected.available_blocks) << context;
    EXPECT_EQ(actual.active_blocks, expected.active_blocks) << context;
    EXPECT_EQ(actual.request_ref_blocks, expected.request_ref_blocks) << context;
    EXPECT_EQ(actual.block_cache_ref_blocks, expected.block_cache_ref_blocks) << context;
    EXPECT_EQ(actual.load_ref_blocks, expected.load_ref_blocks) << context;
    EXPECT_EQ(actual.eviction_ref_blocks, expected.eviction_ref_blocks) << context;
    EXPECT_EQ(actual.frozen_ref_blocks, expected.frozen_ref_blocks) << context;
    EXPECT_FLOAT_EQ(actual.used_ratio, expected.used_ratio) << context;
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, AllPrefixReuseDisabledPoolMetricsFollowAllocatorLifecycle) {
    auto                          config = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/4);
    std::vector<CacheGroupPolicy> policies;
    for (const auto& group : config.topology().groups()) {
        policies.push_back(group.policy);
    }
    ASSERT_EQ(policies.size(), 2u);
    for (CacheGroupPolicy& policy : policies) {
        policy.enable_prefix_reuse = false;
    }
    setTestGroupPolicies(config, policies);

    auto allocator = makeAllocator(config, RoleType::PDFUSION, /*reserve_block_ratio=*/50);
    ASSERT_TRUE(allocator->init());
    const BlockTreeCachePtr& cache = allocator->blockTreeCacheOwner();
    ASSERT_NE(cache, nullptr);

    auto collect_final = [&]() {
        const std::vector<CachePoolMetrics> tree   = cache->poolMetrics();
        const std::vector<CachePoolMetrics> device = allocator->poolMetrics();
        return mergeCachePoolMetrics(device, tree);
    };
    auto expect_empty_tree_state = [&](const std::string& stage) {
        EXPECT_TRUE(cache->groupSets().empty()) << stage;
        EXPECT_TRUE(cache->poolMetrics().empty()) << stage;
        const CacheStats stats = cache->getStats();
        EXPECT_EQ(stats.tree_node_count, 0u) << stage;
        EXPECT_EQ(stats.device_heap_total_size, 0u) << stage;
        EXPECT_EQ(stats.host_heap_total_size, 0u) << stage;
        EXPECT_EQ(stats.disk_heap_total_size, 0u) << stage;
    };

    // State A: initialized, nothing allocated.
    expect_empty_tree_state("init");
    const std::vector<CachePoolMetrics> allocator_init = allocator->poolMetrics();
    ASSERT_EQ(allocator_init.size(), 2u);
    const std::vector<CachePoolMetrics> init_final = collect_final();
    ASSERT_EQ(init_final.size(), allocator_init.size());

    size_t init_reserve_blocks = 0;
    for (const CachePoolMetrics& source : allocator_init) {
        const CachePoolMetrics* metrics_data = findFinalPoolSnapshot(init_final, source.pool_name);
        ASSERT_NE(metrics_data, nullptr) << source.pool_name;
        EXPECT_EQ(metrics_data->tier, Tier::DEVICE) << source.pool_name;
        EXPECT_EQ(metrics_data->block_size_bytes, source.block_size_bytes) << source.pool_name;
        EXPECT_EQ(metrics_data->total_blocks, source.total_blocks) << source.pool_name;
        EXPECT_EQ(metrics_data->reserve_blocks, source.reserve_blocks) << source.pool_name;
        EXPECT_GT(metrics_data->total_blocks, 0u) << source.pool_name;
        EXPECT_EQ(metrics_data->free_blocks, metrics_data->total_blocks) << source.pool_name;
        EXPECT_EQ(metrics_data->used_blocks, 0u) << source.pool_name;
        EXPECT_EQ(metrics_data->available_blocks, metrics_data->free_blocks) << source.pool_name;
        EXPECT_EQ(metrics_data->active_blocks, 0u) << source.pool_name;
        EXPECT_EQ(metrics_data->request_ref_blocks, 0u) << source.pool_name;
        EXPECT_EQ(metrics_data->block_cache_ref_blocks, 0u) << source.pool_name;
        EXPECT_EQ(metrics_data->eviction_ref_blocks, 0u) << source.pool_name;
        EXPECT_EQ(metrics_data->frozen_ref_blocks, 0u) << source.pool_name;
        EXPECT_FLOAT_EQ(metrics_data->used_ratio, 0.0f) << source.pool_name;
        init_reserve_blocks += metrics_data->reserve_blocks;
    }
    // A zero quota would silently pass the reserve assertions below.
    EXPECT_GT(init_reserve_blocks, 0u);

    // State B: one real block per pool held by a REQUEST reference.
    auto batch_res = makeBatchResource(/*batch_size=*/1, config);
    batch_res->setBatchCacheKeys(0, CacheKeysType{100});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/4, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{batch_res, token_ids};
    malloc_info.enable_cache_lookup = false;
    malloc_info.reuse_cache         = false;
    ASSERT_TRUE(allocator->malloc(malloc_info).success);

    expect_empty_tree_state("after_malloc");
    const std::vector<CachePoolMetrics> allocator_malloc = allocator->poolMetrics();
    const std::vector<CachePoolMetrics> malloc_final     = collect_final();
    ASSERT_EQ(allocator_malloc.size(), allocator_init.size());
    ASSERT_EQ(malloc_final.size(), allocator_malloc.size());

    for (const CachePoolMetrics& source : allocator_malloc) {
        const CachePoolMetrics* metrics_data = findFinalPoolSnapshot(malloc_final, source.pool_name);
        ASSERT_NE(metrics_data, nullptr) << source.pool_name;
        const CachePoolMetrics* init_metrics = findFinalPoolSnapshot(init_final, source.pool_name);
        ASSERT_NE(init_metrics, nullptr) << source.pool_name;

        const size_t expected_request_blocks =
            distinctValidBlockCount(batch_res->blocks(0, config.groupTags()[source.pool_index]));
        ASSERT_EQ(expected_request_blocks, 1u) << source.pool_name;

        EXPECT_EQ(metrics_data->block_size_bytes, init_metrics->block_size_bytes) << source.pool_name;
        EXPECT_EQ(metrics_data->total_blocks, init_metrics->total_blocks) << source.pool_name;
        EXPECT_EQ(metrics_data->reserve_blocks, init_metrics->reserve_blocks) << source.pool_name;
        EXPECT_EQ(metrics_data->used_blocks, metrics_data->total_blocks - metrics_data->free_blocks)
            << source.pool_name;
        EXPECT_EQ(metrics_data->used_blocks, expected_request_blocks) << source.pool_name;
        EXPECT_EQ(metrics_data->request_ref_blocks, expected_request_blocks) << source.pool_name;
        EXPECT_EQ(metrics_data->available_blocks, metrics_data->total_blocks - expected_request_blocks)
            << source.pool_name;
        EXPECT_EQ(metrics_data->active_blocks, expected_request_blocks) << source.pool_name;
        EXPECT_EQ(metrics_data->block_cache_ref_blocks, 0u) << source.pool_name;
        EXPECT_EQ(metrics_data->eviction_ref_blocks, 0u) << source.pool_name;
        EXPECT_EQ(metrics_data->frozen_ref_blocks, 0u) << source.pool_name;
        EXPECT_FLOAT_EQ(
            metrics_data->used_ratio,
            static_cast<float>(100.0 * expected_request_blocks / static_cast<double>(metrics_data->total_blocks)))
            << source.pool_name;
    }

    // State C: freeing must restore every field of state A.
    FreeInfo free_info{batch_res, token_ids};
    allocator->free(free_info);

    expect_empty_tree_state("after_free");
    const std::vector<CachePoolMetrics> free_final = collect_final();
    ASSERT_EQ(free_final.size(), init_final.size());
    for (const CachePoolMetrics& expected : init_final) {
        const CachePoolMetrics* actual = findFinalPoolSnapshot(free_final, expected.pool_name);
        ASSERT_NE(actual, nullptr) << expected.pool_name;
        expectSameFinalPoolMetrics(expected, *actual, "after_free");
        EXPECT_EQ(actual->free_blocks, actual->total_blocks) << expected.pool_name;
        EXPECT_EQ(actual->available_blocks, actual->total_blocks) << expected.pool_name;
    }
}

// Distinct per-field values keep a wrong field source visible instead of coincidentally equal.
static CachePoolMetrics makeMergeAllocatorInput(
    const std::string& pool_name, size_t seed, size_t total_blocks, size_t free_blocks, size_t available_blocks) {
    CachePoolMetrics metrics_data;
    metrics_data.pool_index                 = seed;
    metrics_data.pool_name                  = pool_name;
    metrics_data.block_size_bytes           = 1000 + seed;
    metrics_data.total_blocks               = total_blocks;
    metrics_data.free_blocks                = free_blocks;
    metrics_data.used_blocks                = total_blocks - free_blocks;
    metrics_data.active_blocks              = 7 + seed;
    metrics_data.available_blocks           = available_blocks;
    metrics_data.reserve_blocks             = 5 + seed;
    metrics_data.request_ref_blocks         = 11 + seed;
    metrics_data.block_cache_ref_blocks     = 13 + seed;
    metrics_data.load_ref_blocks            = 14 + seed;
    metrics_data.eviction_ref_blocks = 15 + seed;
    metrics_data.frozen_ref_blocks          = 17 + seed;
    metrics_data.used_ratio = static_cast<float>(100.0 * (metrics_data.total_blocks - metrics_data.available_blocks)
                                                 / static_cast<double>(metrics_data.total_blocks));
    return metrics_data;
}

static CachePoolMetrics makeMergeTreeInput(Tier               tier,
                                           const std::string& pool_name,
                                           size_t             seed,
                                           size_t             total_blocks,
                                           size_t             free_blocks,
                                           size_t             available_blocks) {
    CachePoolMetrics metrics_data;
    metrics_data.tier                       = tier;
    metrics_data.pool_name                  = pool_name;
    metrics_data.block_size_bytes           = 2000 + seed;
    metrics_data.total_blocks               = total_blocks;
    metrics_data.free_blocks                = free_blocks;
    metrics_data.used_blocks                = total_blocks - free_blocks;
    metrics_data.available_blocks           = available_blocks;
    metrics_data.active_blocks              = total_blocks - available_blocks;
    metrics_data.request_ref_blocks         = 31 + seed;
    metrics_data.block_cache_ref_blocks     = 33 + seed;
    metrics_data.load_ref_blocks            = 34 + seed;
    metrics_data.eviction_ref_blocks = 35 + seed;
    metrics_data.frozen_ref_blocks          = 37 + seed;
    if (tier == Tier::DISK) {
        metrics_data.read_bytes                    = (int64_t{1} << 40) + seed;
        metrics_data.write_bytes                   = (int64_t{1} << 41) + seed;
        metrics_data.read_bandwidth_bytes_per_sec  = 1234.5 + seed;
        metrics_data.write_bandwidth_bytes_per_sec = 5678.25 + seed;
    }
    return metrics_data;
}

static void expectMergedRowFromAllocator(const CachePoolMetrics& source,
                                         size_t                  expected_available,
                                         const CachePoolMetrics& actual,
                                         const std::string&      context) {
    EXPECT_EQ(actual.tier, Tier::DEVICE) << context;
    EXPECT_EQ(actual.pool_name, source.pool_name) << context;
    EXPECT_EQ(actual.block_size_bytes, source.block_size_bytes) << context;
    EXPECT_EQ(actual.total_blocks, source.total_blocks) << context;
    EXPECT_EQ(actual.free_blocks, source.free_blocks) << context;
    EXPECT_EQ(actual.used_blocks, source.used_blocks) << context;
    EXPECT_EQ(actual.reserve_blocks, source.reserve_blocks) << context;
    EXPECT_EQ(actual.active_blocks, source.active_blocks) << context;
    EXPECT_EQ(actual.request_ref_blocks, source.request_ref_blocks) << context;
    EXPECT_EQ(actual.block_cache_ref_blocks, source.block_cache_ref_blocks) << context;
    EXPECT_EQ(actual.load_ref_blocks, source.load_ref_blocks) << context;
    EXPECT_EQ(actual.eviction_ref_blocks, source.eviction_ref_blocks) << context;
    EXPECT_EQ(actual.frozen_ref_blocks, source.frozen_ref_blocks) << context;
    EXPECT_FLOAT_EQ(actual.used_ratio, source.used_ratio) << context;
    EXPECT_EQ(actual.available_blocks, expected_available) << context;
    EXPECT_FALSE(actual.read_bytes.has_value()) << context;
    EXPECT_FALSE(actual.write_bytes.has_value()) << context;
    EXPECT_FALSE(actual.read_bandwidth_bytes_per_sec.has_value()) << context;
    EXPECT_FALSE(actual.write_bandwidth_bytes_per_sec.has_value()) << context;
}

static void expectMergedRowFromTree(const CachePoolMetrics& source,
                                    size_t                  expected_available,
                                    const CachePoolMetrics& actual,
                                    const std::string&      context) {
    EXPECT_EQ(actual.tier, source.tier) << context;
    EXPECT_EQ(actual.pool_name, source.pool_name) << context;
    EXPECT_EQ(actual.block_size_bytes, source.block_size_bytes) << context;
    EXPECT_EQ(actual.total_blocks, source.total_blocks) << context;
    EXPECT_EQ(actual.free_blocks, source.free_blocks) << context;
    EXPECT_EQ(actual.used_blocks, source.used_blocks) << context;
    // Reserve is an allocator quota, so tree-only pools keep the default.
    EXPECT_EQ(actual.reserve_blocks, 0u) << context;
    EXPECT_EQ(actual.active_blocks, source.active_blocks) << context;
    EXPECT_EQ(actual.request_ref_blocks, source.request_ref_blocks) << context;
    EXPECT_EQ(actual.block_cache_ref_blocks, source.block_cache_ref_blocks) << context;
    EXPECT_EQ(actual.load_ref_blocks, source.load_ref_blocks) << context;
    EXPECT_EQ(actual.eviction_ref_blocks, source.eviction_ref_blocks) << context;
    EXPECT_EQ(actual.frozen_ref_blocks, source.frozen_ref_blocks) << context;
    EXPECT_EQ(actual.available_blocks, expected_available) << context;
    EXPECT_EQ(actual.read_bytes, source.read_bytes) << context;
    EXPECT_EQ(actual.write_bytes, source.write_bytes) << context;
    EXPECT_EQ(actual.read_bandwidth_bytes_per_sec, source.read_bandwidth_bytes_per_sec) << context;
    EXPECT_EQ(actual.write_bandwidth_bytes_per_sec, source.write_bandwidth_bytes_per_sec) << context;
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, MergeCachePoolMetricsPreservesReportContract) {
    struct ExpectedRow {
        bool   from_allocator;
        size_t input_index;
        size_t available_blocks;
        float  used_ratio;
    };
    struct MergeCase {
        std::string                               name;
        std::vector<CachePoolMetrics>             allocator_metrics_list;
        std::vector<CachePoolMetrics>             tree_metrics_list;
        std::vector<ExpectedRow>                  expected_rows;
    };

    const std::vector<MergeCase> cases = {
        {"allocator_then_tree_only_append",
         {makeMergeAllocatorInput("linear", 1, /*total=*/100, /*free=*/40, /*available=*/73),
          makeMergeAllocatorInput("full", 2, /*total=*/80, /*free=*/80, /*available=*/80)},
         {makeMergeTreeInput(Tier::DEVICE, "linear", 3, /*total=*/111, /*free=*/44, /*available=*/70),
          makeMergeTreeInput(Tier::DEVICE, "tree_only_device", 4, /*total=*/50, /*free=*/20, /*available=*/35),
          makeMergeTreeInput(Tier::HOST, "host_pool", 5, /*total=*/200, /*free=*/150, /*available=*/180),
          makeMergeTreeInput(Tier::DISK, "disk_pool", 6, /*total=*/300, /*free=*/100, /*available=*/270)},
         {// Device rows come entirely from allocator metrics_list.
          {true, 0, 73, 27.0f},
          {true, 1, 80, 0.0f},
          // Tree-only pools follow every allocator pool, in tree input order.
          {false, 1, 35, 30.0f},
          {false, 2, 180, 10.0f},
          {false, 3, 270, 10.0f}}},
        {"allocator_duplicate_keeps_first_and_skips_rest",
         {makeMergeAllocatorInput("dup_pool", 1, /*total=*/100, /*free=*/40, /*available=*/73),
          makeMergeAllocatorInput("dup_pool", 9, /*total=*/500, /*free=*/5, /*available=*/9)},
         {},
         {{true, 0, 73, 27.0f}}},
        {"same_named_tree_does_not_override_allocator",
         {makeMergeAllocatorInput("dup_tree_pool", 1, /*total=*/100, /*free=*/40, /*available=*/73)},
         {makeMergeTreeInput(Tier::DEVICE, "dup_tree_pool", 3, /*total=*/100, /*free=*/40, /*available=*/70),
          makeMergeTreeInput(Tier::DEVICE, "dup_tree_pool", 4, /*total=*/100, /*free=*/40, /*available=*/25)},
         {{true, 0, 73, 27.0f}}},
        // Asymmetry with the allocator loop: tree-only duplicates are all emitted.
        {"tree_only_duplicates_are_not_deduplicated",
         {},
         {makeMergeTreeInput(Tier::DEVICE, "orphan_device", 3, /*total=*/100, /*free=*/40, /*available=*/70),
          makeMergeTreeInput(Tier::DEVICE, "orphan_device", 4, /*total=*/100, /*free=*/30, /*available=*/65),
          makeMergeTreeInput(Tier::HOST, "host_dup", 5, /*total=*/200, /*free=*/150, /*available=*/180),
          makeMergeTreeInput(Tier::HOST, "host_dup", 6, /*total=*/200, /*free=*/100, /*available=*/170)},
         {{false, 0, 70, 30.0f}, {false, 1, 65, 35.0f}, {false, 2, 180, 10.0f}, {false, 3, 170, 15.0f}}},
        {"empty_pool_has_zero_used_ratio",
         {},
         {makeMergeTreeInput(Tier::HOST, "empty_host", 0, /*total=*/0, /*free=*/0, /*available=*/0)},
         {{false, 0, 0, 0.0f}}},
    };

    for (const MergeCase& merge_case : cases) {
        const std::vector<CachePoolMetrics> merged =
            mergeCachePoolMetrics(merge_case.allocator_metrics_list, merge_case.tree_metrics_list);
        ASSERT_EQ(merged.size(), merge_case.expected_rows.size()) << "case=" << merge_case.name;
        for (size_t row = 0; row < merge_case.expected_rows.size(); ++row) {
            const ExpectedRow& expected = merge_case.expected_rows[row];
            const std::string  context  = "case=" + merge_case.name + " row=" + std::to_string(row);
            EXPECT_FLOAT_EQ(merged[row].used_ratio, expected.used_ratio) << context;
            if (expected.from_allocator) {
                ASSERT_LT(expected.input_index, merge_case.allocator_metrics_list.size()) << context;
                expectMergedRowFromAllocator(merge_case.allocator_metrics_list[expected.input_index],
                                             expected.available_blocks,
                                             merged[row],
                                             context);
            } else {
                ASSERT_LT(expected.input_index, merge_case.tree_metrics_list.size()) << context;
                expectMergedRowFromTree(merge_case.tree_metrics_list[expected.input_index],
                                        expected.available_blocks,
                                        merged[row],
                                        context);
            }
        }
    }
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, SchedulerReserveBlocksAreDistributedByPoolCapacity) {
    CacheConfig config = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/8);
    std::shared_ptr<TestHybridPoolCoordinatorCacheManager> allocator =
        makeAllocator(config, RoleType::PDFUSION, /*reserve_block_ratio=*/0);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(6);

    const std::vector<CachePoolMetrics> metrics_list = allocator->poolMetrics();
    ASSERT_EQ(metrics_list.size(), 2u);
    const size_t total_blocks = metrics_list[0].total_blocks + metrics_list[1].total_blocks;
    EXPECT_EQ(6u * metrics_list[0].total_blocks / total_blocks, metrics_list[0].reserve_blocks);
    EXPECT_EQ(6u * metrics_list[1].total_blocks / total_blocks, metrics_list[1].reserve_blocks);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, ReserveRatioAndSnapshotsExcludeNonReservablePool) {
    auto config = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/8);
    setGroupReservable(config, "linear", false);

    constexpr int64_t reserve_ratio = 50;
    auto              allocator     = makeAllocator(config, RoleType::PDFUSION, reserve_ratio);
    ASSERT_TRUE(allocator->init());
    ASSERT_EQ(allocator->groupBlockPools().size(), 2u);

    const size_t excluded_free      = poolForTag(*allocator, "linear")->freeBlocksNum();
    const size_t participating_free = poolForTag(*allocator, "full")->freeBlocksNum();
    ASSERT_GT(excluded_free, 0u);
    ASSERT_GT(participating_free, 0u);
    EXPECT_EQ(allocator->reserveBlocksNum(),
              static_cast<size_t>(reserve_ratio) * participating_free / static_cast<size_t>(100));
    EXPECT_NE(allocator->reserveBlocksNum(),
              static_cast<size_t>(reserve_ratio) * (excluded_free + participating_free) / static_cast<size_t>(100));

    const auto metrics_list = allocator->poolMetrics();
    ASSERT_EQ(metrics_list.size(), 2u);
    EXPECT_EQ(metrics_list[config.topology().groupIdForTag("linear")].reserve_blocks, 0u);
    EXPECT_EQ(metrics_list[config.topology().groupIdForTag("full")].reserve_blocks, allocator->reserveBlocksNum());
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, NonReservableOnlyPoolsHaveDivisionSafeZeroReserveShares) {
    auto config = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/6, /*full_block_num=*/8);
    setGroupReservable(config, "linear", false);
    setGroupReservable(config, "full", false);

    auto allocator = makeAllocator(config, RoleType::PDFUSION, /*reserve_block_ratio=*/50);
    ASSERT_TRUE(allocator->init());
    EXPECT_EQ(allocator->reserveBlocksNum(), 0u);

    // Non-reservable pools must report zero reserve.
    const auto metrics_list = allocator->poolMetrics();
    ASSERT_EQ(metrics_list.size(), 2u);
    EXPECT_EQ(metrics_list[0].reserve_blocks, 0u);
    EXPECT_EQ(metrics_list[1].reserve_blocks, 0u);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, ReserveBlocksUseCPShardedFullGroupNeed) {
    auto config    = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/20, /*full_block_num=*/6);
    auto allocator = makeAllocator(config, RoleType::PDFUSION, /*reserve_block_ratio=*/1);
    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchResource(/*batch_size=*/1, config);
    batch_res->setBatchCacheKeys(0, CacheKeysType{100, 101, 102, 103, 104, 105, 106, 107});
    auto token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/32, /*seq_size_per_block=*/4);
    allocator->setCPSlotMapper(std::make_shared<CPSlotMapper>(/*cp_rank=*/0, /*cp_size=*/2, /*block_size=*/4));

    MallocInfo malloc_info{batch_res, token_ids};
    malloc_info.enable_cache_lookup = false;
    malloc_info.reuse_cache         = false;

    auto result = allocator->malloc(malloc_info);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(validBlockCount(batch_res->blocks(0, "full")), 4u);

    FreeInfo free_info{batch_res, token_ids};
    allocator->free(free_info);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, SwaRetainsActiveWindowBeforePreviouslyReservedSlots) {
    auto config    = makeTinyFullSwaMultiPoolHybridConfig();
    auto allocator = makeAllocator(config, RoleType::DECODE);
    ASSERT_TRUE(allocator->init());

    auto resource = makeBatchResource(1, config);
    auto tokens   = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/16, /*seq_size_per_block=*/4);
    MallocInfo info{resource, tokens};
    info.reuse_cache = false;
    tokens->setReserveStep(8);
    ASSERT_TRUE(allocator->incrMalloc(info).success);
    const auto reserved = resource->blocks(0, "swa");
    ASSERT_EQ(reserved.size(), 6u);
    // The eight-token window [8, 16) spans slots 2 and 3; slots 4 and 5 are reserved.
    ASSERT_TRUE(isNullBlockIdx(reserved[0]));
    ASSERT_TRUE(isNullBlockIdx(reserved[1]));
    ASSERT_EQ(validBlockCount(reserved), 4u);

    tokens->setReserveStep(0);
    ASSERT_TRUE(allocator->incrMalloc(info).success);
    EXPECT_EQ(resource->blocks(0, "swa"), reserved);
    allocator->free(FreeInfo{resource, tokens});
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, SharedReuseTailConfigControlsOnlyReusablePrefill) {
    for (const bool group_reuse : {false, true}) {
        for (const bool request_reuse : {false, true}) {
            for (const int tail : {1, 3, std::numeric_limits<int>::max()}) {
                SCOPED_TRACE(::testing::Message() << group_reuse << "/" << request_reuse << " tail=" << tail);
                auto config                    = makeTinySwaMultiPoolHybridConfig(12, 12);
                config.reuse_cache_tail_blocks = tail;
                auto groups                    = config.groups();
                for (auto& group : groups) {
                    group.policy.enable_prefix_reuse = group_reuse;
                    if (group.tag == "swa") {
                        group.policy.sliding_window_size = 8;
                    }
                }
                config.setTopology(std::move(groups), config.topology().layers());
                auto allocator = makeAllocator(config);
                ASSERT_TRUE(allocator->init());
                auto       resource = makeBatchResource(1, config);
                auto       tokens   = makeCompleteTokenIds(1, 24, 4);
                MallocInfo info{resource, tokens};
                info.enable_cache_lookup          = false;
                info.reuse_cache                  = request_reuse;
                info.enable_remove_skipped_blocks = false;
                const int linear_count            = group_reuse && request_reuse ? std::min(tail, 6) : 1;
                const int swa_count               = group_reuse && request_reuse ? std::clamp(tail, 2, 6) : 2;
                EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(resource, 24, 24, 0, 0, request_reuse, 1),
                          linear_count + swa_count);
                ASSERT_TRUE(allocator->malloc(info).success);
                EXPECT_EQ(validBlockCount(resource->blocks(0, "linear")), linear_count);
                EXPECT_EQ(validBlockCount(resource->blocks(0, "swa")), swa_count);
                info.enable_remove_skipped_blocks = true;
                for (int seq_len : {25, 29, 33}) {
                    tokens->setSeqLength(seq_len);
                    ASSERT_TRUE(allocator->malloc(info).success);
                    EXPECT_EQ(validBlockCount(resource->blocks(0, "linear")), 2u);
                    EXPECT_EQ(validBlockCount(resource->blocks(0, "swa")), 2u);
                }
                allocator->free({resource, tokens});
                EXPECT_EQ(allocator->freeBlocksNum(), 22u);
            }
        }
    }
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, LinearAndSWAPeakFitEqualSmallPoolsForLongPrompt) {
    auto config    = makeTinySwaMultiPoolHybridConfig(/*linear_block_num=*/4, /*swa_block_num=*/4);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    auto resource  = makeBatchResource(1, config);
    auto token_ids = makeCompleteTokenIds(1, 160, 4);
    EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(resource, 160, 160, 0, 0, false, 1), 3);
    EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(resource, 160, 160, 32, 0, false, 1), 6);
    EXPECT_EQ(allocator->availableBlocksNum(), 6u);

    MallocInfo info{resource, token_ids};
    info.enable_cache_lookup          = false;
    info.reuse_cache                  = false;
    info.enable_remove_skipped_blocks = false;
    ASSERT_TRUE(allocator->malloc(info).success);
    EXPECT_EQ(allocator->freeBlocksNum(), 3u);
    EXPECT_EQ(allocator->estimateBatchPeakNeedBlocks(resource, 160, 160, 32, 0, false, 1), 3);

    info.enable_remove_skipped_blocks = true;
    for (int seq_len = 161; seq_len <= 192; ++seq_len) {
        token_ids->setSeqLength(seq_len);
        ASSERT_TRUE(allocator->malloc(info).success) << "seq_len=" << seq_len;
        EXPECT_EQ(validBlockCount(resource->blocks(0, "linear")), 2u);
        EXPECT_EQ(validBlockCount(resource->blocks(0, "swa")), 2u);
    }
    allocator->free({resource, token_ids});
    EXPECT_EQ(allocator->freeBlocksNum(), 6u);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, CompleteTokenIdsReserveStepReclaimsSwaRollingWindow) {
    auto spec      = makeResolvedMhaSpec(DataType::TYPE_FP16,
                                    /*local_head_num_kv=*/1,
                                    /*size_per_head=*/1,
                                    /*seq_size_per_block=*/4,
                                    "swa");
    auto config    = makeSingleGroupCacheConfig(spec, CacheGroupType::SWA, /*layer_num=*/1, /*block_num=*/16);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    const size_t free_before = allocator->freeBlocksNum();
    auto         batch_res   = makeBatchResource(/*batch_size=*/1, config);
    auto         token_ids   = makeCompleteTokenIds(
        /*batch_size=*/1, /*seq_length=*/32, /*seq_size_per_block=*/4);
    token_ids->setReserveStep(9);

    MallocInfo malloc_info{batch_res, token_ids};
    malloc_info.enable_cache_lookup = false;
    malloc_info.reuse_cache         = false;
    ASSERT_TRUE(allocator->malloc(malloc_info).success);

    // Prefill keeps only the two active tail blocks; reserve applies to decode allocation.
    ASSERT_EQ(validBlockCount(batch_res->blocks(0, "swa")), 2u);
    EXPECT_EQ(allocator->freeBlocksNum(), free_before - 2);
    for (int seq_len = 33; seq_len <= 45; ++seq_len) {
        SCOPED_TRACE(seq_len);
        ASSERT_GT(batch_res->curBlocksNum(), 0u);
        token_ids->setSeqLength(seq_len);

        MallocInfo incr_info{batch_res, token_ids};
        incr_info.enable_cache_lookup          = false;
        incr_info.reuse_cache                  = false;
        incr_info.enable_remove_skipped_blocks = true;
        ASSERT_TRUE(allocator->malloc(incr_info).success);
        EXPECT_EQ(validBlockCount(batch_res->blocks(0, "swa")), 5u);
        EXPECT_EQ(allocator->freeBlocksNum(), free_before - 5);
    }

    allocator->free(FreeInfo{batch_res, token_ids});
    EXPECT_EQ(allocator->freeBlocksNum(), free_before);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, PreparedSWALoadReserveRejectsPoolLocalShortfall) {
    auto config    = makeTinySwaMultiPoolHybridConfig(/*linear_block_num=*/8, /*swa_block_num=*/4);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(1);

    const auto pools = allocator->groupBlockPools();
    ASSERT_EQ(pools.size(), 2u);
    auto swa_holds = pools[1]->malloc(pools[1]->freeBlocksNum());
    ASSERT_TRUE(swa_holds.has_value());
    pools[1]->incRef(*swa_holds);
    ASSERT_EQ(pools[1]->freeBlocksNum(), 0u);

    auto batch_res = makeBatchResource(/*batch_size=*/1, config);
    batch_res->mutableBlockIds(0, "linear").assign({NULL_BLOCK_IDX});
    batch_res->mutableBlockIds(0, "swa").assign({NULL_BLOCK_IDX});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/4, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{batch_res, token_ids};
    malloc_info.reuse_cache = true;

    // The old aggregate predicate saw the free LINEAR pool and admitted this
    // load even though its required SWA target had no physical block.
    ASSERT_GE(allocator->freeBlocksNum(), allocator->reserveBlocksNum() + 1);
    EXPECT_EQ(allocator->preparedReserveStatusForTest(malloc_info, allocator->reserveBlocksNum(), {{}, {0}}),
              MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED);

    pools[1]->decRef(*swa_holds);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, PreparedSWALoadCountsHeldDeviceBlocksForPermanentCapacity) {
    auto config    = makeTinyFullSwaMultiPoolHybridConfig(/*full_block_num=*/8, /*swa_block_num=*/3);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(0);

    const auto pools = allocator->groupBlockPools();
    ASSERT_EQ(pools.size(), 2u);
    const size_t swa_total = pools[1]->totalBlocksNum();
    ASSERT_GT(swa_total, 0u);
    auto device_matches = pools[1]->malloc(swa_total);
    ASSERT_TRUE(device_matches.has_value());
    pools[1]->incRef(*device_matches);

    auto resource = makeBatchResource(/*batch_size=*/1, config);
    resource->mutableBlockIds(0, "swa").assign(*device_matches);
    resource->mutableBlockIds(0, "swa").add({NULL_BLOCK_IDX});
    const size_t remote_position = swa_total;
    auto         token_ids       = makeCompleteTokenIds(
        /*batch_size=*/1, /*seq_length=*/static_cast<int>((swa_total + 1) * 4), /*seq_size_per_block=*/4);
    MallocInfo malloc_info{resource, token_ids};
    malloc_info.reuse_cache = true;
    malloc_info.verbose     = false;

    // The request already owns every physical SWA block through DEVICE
    // matches. Its remote target is an additional block inside the same
    // logical prefix, so retrying can never make the full footprint fit.
    EXPECT_EQ(allocator->preparedReserveStatusForTest(
                  malloc_info, /*reserve_blocks=*/0, {{}, RequiredPositions{remote_position}}),
              MallocStatus::PERMANENT_RESOURCE_EXHAUSTED);

    allocator->free(FreeInfo{resource, token_ids});
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, PreparedSWALoadIgnoresNonPhysicalDummyInHeldFootprint) {
    auto config    = makeTinyFullSwaMultiPoolHybridConfig(/*full_block_num=*/8, /*swa_block_num=*/3);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(0);

    const auto pools = allocator->groupBlockPools();
    ASSERT_EQ(pools.size(), 2u);
    ASSERT_EQ(pools[1]->totalBlocksNum(), 2u);
    auto device_match = pools[1]->malloc();
    ASSERT_TRUE(device_match.has_value());
    pools[1]->incRef(*device_match);

    auto resource = makeBatchResource(/*batch_size=*/1, config);
    resource->mutableBlockIds(0, "swa").assign({*device_match, 0, NULL_BLOCK_IDX});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/12, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{resource, token_ids};
    malloc_info.reuse_cache = true;
    malloc_info.verbose     = false;

    // One held DEVICE block plus one remote target exactly fits this pool.
    // The dummy block 0 and the NULL target are not physical holds.
    EXPECT_EQ(allocator->preparedReserveStatusForTest(malloc_info, /*reserve_blocks=*/0, {{}, RequiredPositions{2}}),
              MallocStatus::NONE);

    resource->mutableBlockIds(0, "swa").assign({*device_match});
    allocator->free(FreeInfo{resource, token_ids});
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, PreparedNoReuseDoesNotDoubleCountPartialGroupAllocation) {
    auto config    = makeTinyFullSwaMultiPoolHybridConfig(/*full_block_num=*/2, /*swa_block_num=*/3);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(0);

    const auto pools = allocator->groupBlockPools();
    ASSERT_EQ(pools.size(), 2u);
    ASSERT_EQ(pools[0]->totalBlocksNum(), 1u);
    auto partial_full = pools[0]->malloc();
    ASSERT_TRUE(partial_full.has_value());
    pools[0]->incRef(*partial_full);
    auto swa_pins = pools[1]->malloc(pools[1]->freeBlocksNum());
    ASSERT_TRUE(swa_pins.has_value());
    pools[1]->incRef(*swa_pins);

    auto resource = makeBatchResource(/*batch_size=*/1, config);
    resource->mutableBlockIds(0, "full").assign({*partial_full});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/4, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{resource, token_ids};
    malloc_info.reuse_cache = false;
    malloc_info.verbose     = false;

    // With reuse disabled each planner already reports the full footprint.
    // The partial group-0 allocation must not be added a second time; group 1
    // is only temporarily unavailable and therefore remains RETRYABLE.
    EXPECT_EQ(allocator->preparedReserveStatusForTest(malloc_info, /*reserve_blocks=*/0, {{}, {}}),
              MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED);

    pools[1]->decRef(*swa_pins);
    allocator->free(FreeInfo{resource, token_ids});
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, PreparedNoReuseCountsRequiredSparseSWAHole) {
    auto config    = makeTinyFullSwaMultiPoolHybridConfig(/*full_block_num=*/8, /*swa_block_num=*/4);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(0);

    const auto pools = allocator->groupBlockPools();
    ASSERT_EQ(pools.size(), 2u);
    ASSERT_EQ(pools[1]->totalBlocksNum(), 3u);
    auto swa_pin = pools[1]->malloc();
    ASSERT_TRUE(swa_pin.has_value());
    pools[1]->incRef(*swa_pin);
    ASSERT_EQ(pools[1]->freeBlocksNum(), 2u);

    auto resource = makeBatchResource(/*batch_size=*/1, config);
    resource->mutableBlockIds(0, "swa").assign({NULL_BLOCK_IDX, NULL_BLOCK_IDX, NULL_BLOCK_IDX});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/12, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{resource, token_ids};
    malloc_info.reuse_cache = false;
    malloc_info.verbose     = false;

    // The no-reuse SWA policy normally materializes only the two active tail
    // blocks. Remote loading additionally requires sparse position 0, so the
    // two currently free blocks are insufficient for this prepared attempt.
    EXPECT_EQ(allocator->preparedReserveStatusForTest(malloc_info, /*reserve_blocks=*/0, {{}, RequiredPositions{0}}),
              MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED);

    pools[1]->decRef(*swa_pin);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DeferredBackendMatchReportsSWAPoolShortfallAsRetryable) {
    auto config    = makeTinyFullSwaMultiPoolHybridConfig(/*full_block_num=*/8, /*swa_block_num=*/4);
    auto state     = std::make_shared<MemoryStorageState>();
    auto executor  = std::make_shared<ManualStorageBackendExecutor>();
    auto backend   = std::make_shared<PolicyMemoryStorageBackend>(state, executor);
    auto allocator = makeAllocator(config);

    KVCacheConfig remote_config;
    remote_config.enable_remote_cache = true;
    allocator->setBlockTreeCacheConfigForTest(remote_config);
    allocator->setStorageBackendForTest(backend);
    ASSERT_TRUE(allocator->init());
    allocator->setReserveBlocksNum(0);

    constexpr CacheKeyType key = 7001;
    state->groups_by_key[key]  = {"full", "swa"};

    const auto pools = allocator->groupBlockPools();
    ASSERT_EQ(pools.size(), 2u);
    auto swa_holds = pools[1]->malloc(pools[1]->freeBlocksNum());
    ASSERT_TRUE(swa_holds.has_value());
    pools[1]->incRef(*swa_holds);
    ASSERT_EQ(pools[1]->freeBlocksNum(), 0u);
    ASSERT_GT(pools[0]->freeBlocksNum(), 0u);

    auto resource = makeBatchResource(/*batch_size=*/1, config);
    resource->setBatchCacheKeys(0, {key});
    // Keep one completed block reusable; the final block remains writable and
    // therefore is not eligible for backend matching.
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/8, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{resource, token_ids};
    malloc_info.enable_cache_lookup = true;
    malloc_info.reuse_cache         = true;
    malloc_info.verbose             = false;

    auto result = allocator->malloc(malloc_info);
    ASSERT_TRUE(result.success);
    auto load_context = std::dynamic_pointer_cast<LoadAsyncContext>(result.async_context);
    ASSERT_NE(load_context, nullptr);
    EXPECT_TRUE(load_context->needBackendMatch());
    EXPECT_FALSE(load_context->done());
    ASSERT_EQ(executor->pendingCount(), 1u);

    ASSERT_TRUE(executor->runOne());
    EXPECT_TRUE(load_context->done());
    EXPECT_FALSE(load_context->success());
    EXPECT_EQ(load_context->mallocStatus(), MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED);
    EXPECT_EQ(resource->curBlocksNum(), 0u);
    EXPECT_EQ(executor->pendingCount(), 0u);

    pools[1]->decRef(*swa_holds);
    load_context.reset();
    result.async_context.reset();

    auto retry_result = allocator->malloc(malloc_info);
    ASSERT_TRUE(retry_result.success);
    auto retry_context = std::dynamic_pointer_cast<LoadAsyncContext>(retry_result.async_context);
    ASSERT_NE(retry_context, nullptr);
    ASSERT_EQ(executor->pendingCount(), 1u);
    ASSERT_TRUE(executor->runOne());  // match and materialize
    ASSERT_EQ(executor->pendingCount(), 1u);
    ASSERT_TRUE(executor->runOne());  // read
    retry_context->waitDone();
    EXPECT_TRUE(retry_context->success());
    EXPECT_EQ(retry_context->mallocStatus(), MallocStatus::NONE);
    EXPECT_GT(resource->curBlocksNum(), 0u);
    allocator->free(FreeInfo{resource, token_ids});
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, ReserveCheckIsBypassedWhenMallocInfoLacksContext) {
    // hasAvailableBlocksForReserve returns true when info has no resource/tokens.
    auto config    = makeTinyMultiPoolHybridConfig();
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    MallocInfo info{};
    EXPECT_TRUE(allocator->hasAvailableBlocksForReserve(info, /*reserve_blocks=*/9999));
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, InitMallocRollbackFreesPartiallyAllocatedGroupBlocks) {
    // LINEAR allocates first; FULL then fails to fit the three prompt blocks.
    const std::string full_tag = "z_full";
    auto              config   = makeTinyMultiPoolHybridConfig(
        /*linear_block_num=*/3, /*full_block_num=*/3, CacheGroupType::FULL, "linear", full_tag);
    ASSERT_LT(config.topology().groupIdForTag("linear"), config.topology().groupIdForTag(full_tag));
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    const auto counters_before = snapshotPoolCounters(allocator);

    auto batch_res = makeBatchResource(/*batch_size=*/1, config);
    batch_res->setBatchCacheKeys(0, CacheKeysType{100, 101, 102});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/9, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{batch_res, token_ids};
    malloc_info.enable_cache_lookup = false;
    malloc_info.reuse_cache         = false;
    malloc_info.verbose             = false;

    auto result = allocator->malloc(malloc_info);
    EXPECT_FALSE(result.success);
    // A 3-block pool exposes 2 usable blocks (block 0 is the null sentinel), so 3 FULL blocks can
    // never fit: the per-group total-capacity test must report PERMANENT so the scheduler errors
    // the stream out instead of parking it in WAITING forever.
    EXPECT_EQ(result.status, MallocStatus::PERMANENT_RESOURCE_EXHAUSTED);

    EXPECT_EQ(batch_res->curBlocksNum(), 0u);
    EXPECT_EQ(batch_res->blocksNum(0, "linear"), 0u);
    EXPECT_EQ(batch_res->blocksNum(0, full_tag), 0u);
    expectPoolCountersEq(allocator, counters_before);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, InitMallocRollbackReleasesLowerTierBackfillsAndAppendedBlocks) {
    auto config    = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/4, /*full_block_num=*/3);
    auto allocator = makeAllocator(config);

    KVCacheConfig tiered_config;
    tiered_config.enable_memory_cache  = true;
    tiered_config.memory_cache_size_mb = 1;
    allocator->setBlockTreeCacheConfigForTest(std::move(tiered_config));
    ASSERT_TRUE(allocator->init());

    const auto& cache = allocator->blockTreeCacheOwner();
    ASSERT_NE(cache, nullptr);

    const CacheKeysType                               cached_keys{100, 101};
    std::vector<std::vector<GroupSetResource>>        slots(cached_keys.size(),
                                                     std::vector<GroupSetResource>(cache->groupSets().size()));
    std::vector<std::pair<GroupSetPtr, BlockIdxType>> host_sources;
    for (const GroupSetPtr& group_set : cache->groupSets()) {
        ASSERT_NE(group_set->hostPool(), nullptr);
        for (size_t path_index = 0; path_index < cached_keys.size(); ++path_index) {
            const BlockIdxType source_block = allocateBlockForTest(*group_set, Tier::HOST, BlockTreeRefType::CACHE);
            ASSERT_FALSE(isNullBlockIdx(source_block));
            slots[path_index][group_set->groupSetId()].host_block = source_block;
            host_sources.emplace_back(group_set, source_block);
        }
    }
    ASSERT_TRUE(block_tree_cache_test::insertGroupSetResources(*cache, cached_keys, slots));

    const auto counters_before = snapshotPoolCounters(allocator);
    for (const auto& [group_set, source_block] : host_sources) {
        EXPECT_EQ(group_set->hostPool()->treeRefCount(source_block), 1u);
    }

    auto batch_res = makeBatchResource(/*batch_size=*/1, config);
    batch_res->setBatchCacheKeys(0, CacheKeysType{100, 101, 102});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/9, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{batch_res, token_ids};
    malloc_info.enable_cache_lookup = true;
    malloc_info.reuse_cache         = true;
    malloc_info.verbose             = false;

    const auto result = allocator->malloc(malloc_info);
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.status, MallocStatus::PERMANENT_RESOURCE_EXHAUSTED);
    EXPECT_EQ(result.async_context, nullptr);
    EXPECT_EQ(batch_res->curBlocksNum(), 0u);
    EXPECT_EQ(batch_res->blocksNum(0, "linear"), 0u);
    EXPECT_EQ(batch_res->blocksNum(0, "full"), 0u);
    expectPoolCountersEq(allocator, counters_before);
    for (const auto& [group_set, source_block] : host_sources) {
        EXPECT_EQ(group_set->hostPool()->treeRefCount(source_block), 1u);
    }
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, InitMallocRollbackReleasesRequestRefsAndPreservesCachedTree) {
    auto config    = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/4, /*full_block_num=*/4);
    auto allocator = makeAllocator(config, RoleType::PDFUSION, /*reserve_block_ratio=*/100);
    ASSERT_TRUE(allocator->init());

    const auto seeded = seedCompleteBlockTreePath(allocator, CacheKeysType{100});
    ASSERT_TRUE(seeded.success);
    const auto linear_cached = seeded.blocks_by_tag.at("linear").front();
    const auto full_cached   = seeded.blocks_by_tag.at("full").front();
    ASSERT_FALSE(isNullBlockIdx(linear_cached));
    ASSERT_FALSE(isNullBlockIdx(full_cached));
    const auto pools = allocator->groupBlockPools();
    ASSERT_EQ(pools.size(), 2u);
    ASSERT_EQ(pools[0]->refCount(linear_cached), 1u);
    ASSERT_EQ(pools[1]->refCount(full_cached), 1u);

    const auto counters_before = snapshotPoolCounters(allocator);

    auto batch_res = makeBatchResource(/*batch_size=*/1, config);
    batch_res->setBatchCacheKeys(0, CacheKeysType{100, 101, 102});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/8, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{batch_res, token_ids};
    malloc_info.enable_cache_lookup = true;
    malloc_info.reuse_cache         = true;
    malloc_info.verbose             = false;

    auto result = allocator->malloc(malloc_info);
    EXPECT_FALSE(result.success);

    EXPECT_EQ(batch_res->curBlocksNum(), 0u);
    EXPECT_EQ(batch_res->blocksNum(0, "linear"), 0u);
    EXPECT_EQ(batch_res->blocksNum(0, "full"), 0u);
    expectPoolCountersEq(allocator, counters_before);
    EXPECT_TRUE(pools[0]->isAllocated(linear_cached));
    EXPECT_TRUE(pools[1]->isAllocated(full_cached));
    EXPECT_EQ(pools[0]->refCount(linear_cached), 1u);
    EXPECT_EQ(pools[1]->refCount(full_cached), 1u);
    EXPECT_FALSE(allocator->blockTreeCacheOwner()->tree()->findNode(CacheKeysType{100}).empty());
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, IncrMallocRollbackFreesPartiallyAllocatedGroupBlocks) {
    const std::string full_tag = "z_full";
    auto              config   = makeTinyMultiPoolHybridConfig(
        /*linear_block_num=*/4, /*full_block_num=*/2, CacheGroupType::FULL, "linear", full_tag);
    ASSERT_LT(config.topology().groupIdForTag("linear"), config.topology().groupIdForTag(full_tag));
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchResource(/*batch_size=*/1, config);
    batch_res->setBatchCacheKeys(0, CacheKeysType{100, 101, 102});

    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/4, /*seq_size_per_block=*/4);
    MallocInfo init_info{batch_res, token_ids};
    init_info.enable_cache_lookup = false;
    init_info.reuse_cache         = false;
    ASSERT_TRUE(allocator->malloc(init_info).success);

    ASSERT_EQ(batch_res->blocksNum(0, "linear"), 1u);
    ASSERT_EQ(batch_res->blocksNum(0, full_tag), 1u);
    const auto linear_block_before = batch_res->blocks(0, "linear")[0];
    const auto full_block_before   = batch_res->blocks(0, full_tag)[0];
    const auto counters_before     = snapshotPoolCounters(allocator);

    // LINEAR can append a tail block before the exhausted FULL pool fails.
    token_ids->setSeqLength(9);
    MallocInfo incr_info{batch_res, token_ids};
    incr_info.enable_cache_lookup = false;
    incr_info.reuse_cache         = false;
    auto incr_result              = allocator->malloc(incr_info);
    EXPECT_FALSE(incr_result.success);

    ASSERT_EQ(batch_res->blocksNum(0, "linear"), 1u);
    ASSERT_EQ(batch_res->blocksNum(0, full_tag), 1u);
    EXPECT_EQ(batch_res->blocks(0, "linear")[0], linear_block_before);
    EXPECT_EQ(batch_res->blocks(0, full_tag)[0], full_block_before);
    expectPoolCountersEq(allocator, counters_before);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, IncrMallocRollbackRestoresLinearBackfilledSlots) {
    // Block 0 is reserved by each pool, so FULL needs three configured blocks
    // to provide the two request blocks used by the initial allocation.
    // Keep LINEAR before FULL in canonical order so allocation really mutates
    // the sparse LINEAR row before the exhausted FULL pool forces rollback.
    const std::string linear_tag = "a_linear";
    const std::string full_tag   = "z_full";
    auto config    = makeTinyMultiPoolHybridConfig(
        /*linear_block_num=*/4, /*full_block_num=*/3, CacheGroupType::FULL, linear_tag, full_tag);
    ASSERT_LT(config.topology().groupIdForTag(linear_tag), config.topology().groupIdForTag(full_tag));
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    auto batch_res = makeBatchResource(/*batch_size=*/1, config);
    batch_res->setBatchCacheKeys(0, CacheKeysType{100, 101, 102});

    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/8, /*seq_size_per_block=*/4);
    MallocInfo init_info{batch_res, token_ids};
    init_info.enable_cache_lookup = false;
    init_info.reuse_cache         = false;
    ASSERT_TRUE(allocator->malloc(init_info).success);
    ASSERT_EQ(batch_res->blocksNum(0, linear_tag), 2u);
    ASSERT_EQ(batch_res->blocksNum(0, full_tag), 2u);

    auto& linear_ids       = batch_res->mutableBlockIds(0, linear_tag);
    auto  removed_block_id = linear_ids.blocks()[1];
    ASSERT_FALSE(isNullBlockIdx(removed_block_id));
    poolForTag(*allocator, linear_tag)->decRef(removed_block_id);
    linear_ids.setAt(1, NULL_BLOCK_IDX);
    const auto counters_before = snapshotPoolCounters(allocator);
    ASSERT_GE(poolForTag(*allocator, linear_tag)->freeBlocksNum(), 2u);
    ASSERT_EQ(poolForTag(*allocator, full_tag)->freeBlocksNum(), 0u);

    // LINEAR first backfills the old sparse tail and appends a new tail block.
    // FULL then fails because its independent pool is exhausted. Rollback must
    // restore both the historical NULL resource and the original logical length.
    token_ids->setSeqLength(9);
    MallocInfo incr_info{batch_res, token_ids};
    incr_info.enable_cache_lookup = false;
    incr_info.reuse_cache         = false;
    EXPECT_FALSE(allocator->malloc(incr_info).success);

    ASSERT_EQ(batch_res->blocksNum(0, linear_tag), 2u);
    ASSERT_EQ(batch_res->blocksNum(0, full_tag), 2u);
    EXPECT_TRUE(isNullBlockIdx(batch_res->blocks(0, linear_tag)[1]));
    expectPoolCountersEq(allocator, counters_before);
}

// ---------------------------------------------------------------------------
// Full malloc / free cycle
// ---------------------------------------------------------------------------

TEST_F(HybridPoolCoordinatorCacheManagerTest, MallocAndFreeCycleAcrossPerGroupPools) {
    auto config    = makeTinyMultiPoolHybridConfig(/*linear_block_num=*/8, /*full_block_num=*/8);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    const size_t free_before = allocator->freeBlocksNum();

    auto batch_res = makeBatchResource(/*batch_size=*/1, config);
    batch_res->setBatchCacheKeys(0, CacheKeysType{100, 101, 102});
    auto       token_ids = makeCompleteTokenIds(/*batch_size=*/1, /*seq_length=*/12, /*seq_size_per_block=*/4);
    MallocInfo malloc_info{batch_res, token_ids};
    malloc_info.enable_cache_lookup = false;
    malloc_info.reuse_cache         = false;
    auto result                     = allocator->malloc(malloc_info);
    ASSERT_TRUE(result.success);
    EXPECT_LT(allocator->freeBlocksNum(), free_before);

    FreeInfo free_info{batch_res, token_ids};
    allocator->free(free_info);
    EXPECT_EQ(allocator->freeBlocksNum(), free_before);
}

// ---------------------------------------------------------------------------
// DSV4 7-group HybridPool: covers per-tag addressing and SWA tail
// ---------------------------------------------------------------------------

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4InitAndAggregatedCounters) {
    auto config    = makeDSV4HybridPoolConfig(/*block_num=*/200);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    EXPECT_EQ(config.groupNums(), 7);
    ASSERT_EQ(allocator->groupBlockPools().size(), 7u);

    // Sum of per-pool totals must equal aggregated totalBlocksNum.
    size_t expected_total = 0;
    for (const auto& pool : allocator->groupBlockPools()) {
        expected_total += pool->totalBlocksNum();
    }
    EXPECT_EQ(allocator->totalBlocksNum(), expected_total);
    EXPECT_EQ(allocator->freeBlocksNum(), expected_total);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4FixedTagPoolsUseGpuBacking) {
    auto config    = makeDSV4HybridPoolConfig(/*block_num=*/200);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    ASSERT_EQ(allocator->groupBlockPools().size(), 7u);
    for (size_t group_id = 0; group_id < allocator->groupBlockPools().size(); ++group_id) {
        EXPECT_EQ(allocator->groupBlockPools()[group_id]->where(), MemoryType::MEMORY_GPU)
            << "group_id=" << group_id << " tag=" << config.groupTags()[group_id];
    }
}

// memory_placement=HOST_PINNED must move only the opted-in pools off HBM; every other pool of
// the same DSV4 config stays on the device.
TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4FixedTagPoolsUsePinnedHostBackingWhenPlacementIsHostPinned) {
    // This test validates residency routing, not production-size capacity.
    // Use the seven-pool tiny DSV4 topology so CI does not need to pin the
    // Pro model's multi-GiB HCA-state pool merely to inspect MemoryType.
    auto       config      = makeTinyDSV4HybridPoolConfig();
    const auto pinned_tags = setPinnedHostPlacementForExplicitIndependentGroups(config);
    ASSERT_FALSE(pinned_tags.empty());
    ASSERT_LT(pinned_tags.size(), static_cast<size_t>(config.groupNums()));

    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    ASSERT_EQ(allocator->groupBlockPools().size(), 7u);
    const std::unordered_set<std::string> pinned_set(pinned_tags.begin(), pinned_tags.end());
    for (size_t gid = 0; gid < allocator->groupBlockPools().size(); ++gid) {
        const bool expect_pinned = pinned_set.count(config.groupTags()[gid]) > 0;
        EXPECT_EQ(allocator->groupBlockPools()[gid]->where(),
                  expect_pinned ? MemoryType::MEMORY_CPU_PINNED : MemoryType::MEMORY_GPU)
            << "gid=" << gid << " tag=" << config.groupTags()[gid];
    }
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4HCAStateReuseEnabledAllocatesTailOnly) {
    auto config        = makeDSV4HybridPoolConfig(/*block_num=*/200);
    config.reuse_cache_tail_blocks = 4;
    auto allocator     = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    ASSERT_NE(poolForTag(*allocator, "hca_state"), nullptr);

    const size_t hca_free_before = poolForTag(*allocator, "hca_state")->freeBlocksNum();

    auto batch_res = makeBatchResource(/*batch_size=*/1, config);
    batch_res->setBatchCacheKeys(0, CacheKeysType{100, 101, 102, 103, 104, 105, 106, 107, 108, 109});
    auto token_ids = makeCompleteTokenIds(
        /*batch_size=*/1, /*seq_length=*/10 * static_cast<int>(config.seq_size_per_block), config.seq_size_per_block);

    MallocInfo malloc_info{batch_res, token_ids};
    malloc_info.enable_cache_lookup = false;
    malloc_info.reuse_cache         = true;
    auto result                     = allocator->malloc(malloc_info);
    ASSERT_TRUE(result.success);

    const auto& hca_blocks = batch_res->blocks(0, "hca_state");
    ASSERT_EQ(hca_blocks.size(), 10u);
    EXPECT_EQ(validBlockCount(hca_blocks), 1u);
    EXPECT_TRUE(isNullBlockIdx(hca_blocks[8]));
    EXPECT_FALSE(isNullBlockIdx(hca_blocks[9]));
    EXPECT_EQ(hca_free_before - poolForTag(*allocator, "hca_state")->freeBlocksNum(), 1u);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, TokenAggregatorsIgnoreSmallHCAStatePool) {
    auto config = makeDSV4HybridPoolConfig(/*block_num=*/50);

    auto groups = config.groups();
    for (auto& group : groups) {
        if (group.tag == "hca_state") {
            group.block_num = 2;
        }
    }
    config.setTopology(std::move(groups), config.topology().layers());

    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());
    ASSERT_NE(poolForTag(*allocator, "hca_state"), nullptr);

    const auto hca_state_tokens = poolForTag(*allocator, "hca_state")->totalBlocksNum() * config.seq_size_per_block;
    EXPECT_LT(hca_state_tokens, allocator->totalTokensNum());
    EXPECT_EQ(allocator->availableTokensNum(), allocator->maxAvailableTokensNum());
    EXPECT_EQ(allocator->totalTokensNum(), allocator->maxAvailableTokensNum());
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4ConfigUsesGroupOwnedBytesForPagedBlockSize) {
    auto              mc = makeTinyDSV4ModelConfig();
    ParallelismConfig pc;
    auto              config = CacheConfigCreator::createWarmupConfig(mc, pc, 0);

    ASSERT_EQ(config.groupNums(), 7);

    size_t expected_non_paged_bytes = 0;
    size_t expected_paged_bytes     = 0;
    for (const auto& group : config.groups()) {
        const auto type = group.policy.group_type;
        const auto expected_group_bytes =
            config.layerIdsForGroup(group.tag).size() * (group.kvBlockStrideBytes() + group.kvScaleStrideBytes());
        EXPECT_EQ(config.blockSizeBytesForGroup(group.tag), expected_group_bytes) << "group_id=" << group.tag;
        if (group.policy.explicit_block_num == 0 && (type == CacheGroupType::FULL || type == CacheGroupType::LINEAR)) {
            expected_paged_bytes += expected_group_bytes;
        } else {
            expected_non_paged_bytes += expected_group_bytes;
        }
    }

    EXPECT_GT(expected_non_paged_bytes, 0u);
    EXPECT_GT(expected_paged_bytes, 0u);

    EXPECT_EQ(config.totalGroupBlockSizeBytes(), expected_paged_bytes + expected_non_paged_bytes);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, ReserveRatioExcludesExplicitIndependentPools) {
    auto config = makeDSV4HybridPoolConfig(/*block_num=*/200);
    ASSERT_FALSE(firstExplicitGroup(config).empty());

    constexpr int64_t reserve_ratio = 10;
    auto              allocator     = makeAllocator(config, RoleType::PDFUSION, reserve_ratio);
    ASSERT_TRUE(allocator->init());

    size_t reservable_available = 0;
    size_t all_available        = 0;
    for (size_t group_id = 0; group_id < allocator->groupBlockPools().size(); ++group_id) {
        const size_t available = allocator->groupBlockPools()[group_id]->freeBlocksNum();
        all_available += available;
        if (config.topology().groups()[group_id].policy.explicit_block_num == 0) {
            reservable_available += available;
        }
    }
    ASSERT_GT(reservable_available, 0u);
    ASSERT_GT(all_available, reservable_available);
    EXPECT_EQ(allocator->reserveBlocksNum(),
              static_cast<size_t>(reserve_ratio) * reservable_available / static_cast<size_t>(100));
    EXPECT_NE(allocator->reserveBlocksNum(),
              static_cast<size_t>(reserve_ratio) * all_available / static_cast<size_t>(100));
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4FinalizeBlockNumsUsesHcaStatePoolBlocks) {
    auto       config             = makeDSV4HybridPoolConfig(/*block_num=*/50);
    const auto explicit_group_tag = firstExplicitGroup(config);
    setExplicitBlocksForGroup(config, explicit_group_tag, 50);

    RuntimeConfig rt;  // unused inside finalizeBlockNums today
    config.finalizeBlockNums(/*global_block_num=*/200, rt);

    for (const auto& group : config.groups()) {
        const uint32_t expected = group.policy.explicit_block_num > 0 ? 50u : 200u;
        EXPECT_EQ(group.block_num, expected) << "group_id=" << group.tag;
    }

    const size_t expected_reserve = 50u * config.blockSizeBytesForGroup(explicit_group_tag);
    EXPECT_EQ(explicitPoolReserveBytes(config), expected_reserve);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4FinalizeBlockNumsUsesGlobalBlocksWhenHcaStateBlocksDisabled) {
    auto config = makeDSV4HybridPoolConfig(/*block_num=*/123);
    setExplicitBlocksForGroup(config, firstExplicitGroup(config), 0);

    RuntimeConfig rt;
    config.finalizeBlockNums(/*global_block_num=*/123, rt);

    for (const auto& group : config.groups()) {
        EXPECT_EQ(group.block_num, 123u);
    }
    EXPECT_EQ(explicitPoolReserveBytes(config), 0u);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4GpuHcaStatePoolIncludesFixedReserve) {
    auto       config             = makeDSV4HybridPoolConfig(/*block_num=*/50);
    const auto explicit_group_tag = firstExplicitGroup(config);
    setExplicitBlocksForGroup(config, explicit_group_tag, 50);

    RuntimeConfig rt;
    config.finalizeBlockNums(/*global_block_num=*/200, rt);

    for (const auto& group : config.groups()) {
        const uint32_t expected = group.policy.explicit_block_num > 0 ? 50u : 200u;
        EXPECT_EQ(group.block_num, expected) << "group_id=" << group.tag;
    }
    const size_t expected_reserve = 50u * config.blockSizeBytesForGroup(explicit_group_tag);
    EXPECT_EQ(explicitPoolReserveBytes(config), expected_reserve);
}

// Mirror image of DSV4GpuHcaStatePoolIncludesFixedReserve: a pinned-host pool keeps its explicit
// block count but must NOT be deducted from the device paged budget, otherwise the KV cache
// silently shrinks by bytes that never live in HBM.
TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4PinnedHcaStatePoolExcludesFixedReserve) {
    auto       config       = makeDSV4HybridPoolConfig(/*block_num=*/50);
    const auto explicit_tag = firstExplicitGroup(config);
    setExplicitBlocksForGroup(config, explicit_tag, 50);
    const auto pinned_tags = setPinnedHostPlacementForExplicitIndependentGroups(config);
    ASSERT_EQ(pinned_tags.size(), 1u);
    ASSERT_EQ(pinned_tags.front(), explicit_tag);

    RuntimeConfig rt;
    config.finalizeBlockNums(/*global_block_num=*/200, rt);

    // Block counts are unaffected by residency: the explicit pool still gets its 50 blocks.
    for (const auto& group : config.groups()) {
        const uint32_t expected = group.policy.explicit_block_num > 0 ? 50u : 200u;
        EXPECT_EQ(group.block_num, expected) << "gid=" << group.tag;
    }
    EXPECT_GT(config.blockSizeBytesForGroup(explicit_tag), 0u);
    EXPECT_EQ(explicitPoolReserveBytes(config), 0u);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4StateSwaPoolsWithoutExplicitBlocksFollowBaseline) {
    auto mc                                            = makeProModelConfig();
    mc.hybrid_attention_config.enable_hybrid_attention = true;
    ParallelismConfig pc;
    setDsv4ExplicitPoolBlocks(mc, "hca_state", 0);
    auto config        = CacheConfigCreator::createWarmupConfig(mc, pc, 0);
    config.reuse_cache_tail_blocks = 4;

    RuntimeConfig rt;
    config.finalizeBlockNums(/*global_block_num=*/128, rt);

    for (const auto& group : config.groups()) {
        const uint32_t expected = 128u;
        EXPECT_EQ(group.block_num, expected) << "group_id=" << group.tag;
    }
    EXPECT_EQ(explicitPoolReserveBytes(config), 0u);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, FinalizeNonExplicitSwaBlocksFollowsBaseline) {
    auto config        = makeTinySwaMultiPoolHybridConfig();
    config.reuse_cache_tail_blocks = 4;
    RuntimeConfig rt;

    config.finalizeBlockNums(/*global_block_num=*/1, rt);
    EXPECT_EQ(config.group("linear").block_num, 1u);
    EXPECT_EQ(config.group("swa").block_num, 1u);

    config.finalizeBlockNums(/*global_block_num=*/8, rt);
    EXPECT_EQ(config.group("linear").block_num, 8u);
    EXPECT_EQ(config.group("swa").block_num, 8u);

    config.finalizeBlockNums(/*global_block_num=*/9, rt);
    EXPECT_EQ(config.group("linear").block_num, 9u);
    EXPECT_EQ(config.group("swa").block_num, 9u);

    config.reuse_cache_tail_blocks = std::numeric_limits<int>::max();
    config.finalizeBlockNums(/*global_block_num=*/9, rt);
    EXPECT_EQ(config.group("linear").block_num, 9u);
    EXPECT_EQ(config.group("swa").block_num, 9u);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4ConvertIndexToAddrByTagRoutesToCorrectPool) {
    auto config    = makeDSV4HybridPoolConfig();
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    // CSA layer (compress_ratio=4) -- pick the first one.
    int csa_layer = -1;
    for (size_t l = 0; l < config.layer_all_num(); ++l) {
        const auto& tags = config.topology().layer(static_cast<int>(l)).group_tags;
        if (std::find(tags.begin(), tags.end(), "csa_kv") != tags.end()) {
            csa_layer = static_cast<int>(l);
            break;
        }
    }
    ASSERT_GE(csa_layer, 0);

    // csa_kv tag routes to group_id=0; it must produce a non-null kv address that
    // matches the CSA group's pool.
    auto addr_csa = allocator->convertIndexToAddr(csa_layer, "csa_kv", 1);
    EXPECT_NE(addr_csa.kv_addr, nullptr);
    EXPECT_EQ(addr_csa.kv_addr, allocator->convertIndexToBuffer(csa_layer, "csa_kv", 1).front().addr);

    auto addr_swa = allocator->convertIndexToAddr(csa_layer, "swa_kv", 1);
    EXPECT_NE(addr_swa.kv_addr, nullptr);

    // The two tags live in different pools, so their addresses cannot alias.
    EXPECT_NE(addr_csa.kv_addr, addr_swa.kv_addr);
    EXPECT_THROW((void)allocator->convertIndexToAddr(csa_layer, "missing", 1), std::exception);
    EXPECT_THROW((void)allocator->convertIndexToAddr(csa_layer, "hca_kv", 1), std::exception);

    // Default single-group access is ambiguous for multi-tag layers.
    EXPECT_THROW((void)allocator->convertIndexToAddr(csa_layer, /*block_id=*/1), std::exception);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4ConvertIndexToBufferByTagAndPartition) {
    auto config    = makeDSV4HybridPoolConfig();
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    int csa_layer = -1;
    for (size_t l = 0; l < config.layer_all_num(); ++l) {
        const auto& tags = config.topology().layer(static_cast<int>(l)).group_tags;
        if (std::find(tags.begin(), tags.end(), "csa_kv") != tags.end()) {
            csa_layer = static_cast<int>(l);
            break;
        }
    }
    ASSERT_GE(csa_layer, 0);

    auto buf = allocator->convertIndexToBuffer(csa_layer, "csa_kv", /*block_id=*/1);
    ASSERT_FALSE(buf.empty());
    EXPECT_NE(buf[0].addr, nullptr);

    auto buf_part =
        allocator->convertIndexToBuffer(csa_layer, "csa_kv", /*block_id=*/1, /*partition_count=*/1, /*partition_id=*/0);
    ASSERT_FALSE(buf_part.empty());
    EXPECT_NE(buf_part[0].addr, nullptr);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4AllLayerCacheBaseHasPerGroupTensors) {
    auto config    = makeDSV4HybridPoolConfig();
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    auto layout = allocator->allLayerCacheBase();
    for (size_t l = 0; l < static_cast<size_t>(config.layer_all_num()); ++l) {
        EXPECT_TRUE(layout.group("swa_kv").hasLayer(l)) << "layer " << l << " missing SWA_KV tensor";
    }
    EXPECT_EQ(layout.groups().size(), 7u);
    EXPECT_EQ(layout.topology().groups().size(), 7u);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4CPShardedInsertThenReuseSamePrefix) {
    auto config    = makeDSV4HybridPoolConfig(/*block_num=*/64, /*cp_size=*/2);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    const int spb     = static_cast<int>(config.seq_size_per_block);
    const int seq_len = 10 * spb + 17;

    CacheKeysType full_keys;
    for (int i = 0; i < 10; ++i) {
        full_keys.push_back(1000 + i);
    }
    CacheKeysType request_keys = full_keys;
    request_keys.push_back(2000);  // partial tail key present on the incoming request.

    auto cp_mapper = std::make_shared<CPSlotMapper>(/*cp_rank=*/0, /*cp_size=*/2, spb);
    allocator->setCPSlotMapper(cp_mapper);

    auto seed_res = makeBatchResource(/*batch_size=*/1, config);
    seed_res->setBatchCacheKeys(0, full_keys);
    auto seed_tokens = makeCompleteTokenIds(/*batch_size=*/1, 10 * spb, spb);

    MallocInfo seed_malloc{seed_res, seed_tokens};
    seed_malloc.reuse_cache         = true;
    seed_malloc.enable_cache_lookup = false;
    allocator->setCPSlotMapper(cp_mapper);
    ASSERT_TRUE(allocator->malloc(seed_malloc).success);

    InsertInfo insert_info{seed_res, seed_tokens, /*is_resident=*/false};
    allocator->setCPSlotMapper(cp_mapper);
    {
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(insert_info, resident_prefix_length);
    }

    FreeInfo seed_free{seed_res, seed_tokens};
    allocator->free(seed_free);

    auto hit_res = makeBatchResource(/*batch_size=*/1, config);
    hit_res->setBatchCacheKeys(0, request_keys);
    auto hit_tokens = makeCompleteTokenIds(/*batch_size=*/1, seq_len, spb);

    MallocInfo hit_malloc{hit_res, hit_tokens};
    hit_malloc.reuse_cache         = true;
    hit_malloc.enable_cache_lookup = true;
    allocator->setCPSlotMapper(cp_mapper);
    auto result = allocator->malloc(hit_malloc);

    ASSERT_TRUE(result.success);
    // Ten full keys under cp_size=2 subsample to five canonical virtual blocks.
    // The 17-token tail keeps reuse strictly below the query length, so all
    // five complete virtual blocks are reusable.
    EXPECT_EQ(result.reuse_len, 5 * spb * 2);

    FreeInfo hit_free{hit_res, hit_tokens};
    allocator->free(hit_free);
}

TEST_F(HybridPoolCoordinatorCacheManagerTest, DSV4CPShardedEvictionCascadesFromFullToLowerPriorityGroups) {
    auto config    = makeDSV4HybridPoolConfig(/*block_num=*/64, /*cp_size=*/2);
    auto allocator = makeAllocator(config);
    ASSERT_TRUE(allocator->init());

    const int spb     = static_cast<int>(config.seq_size_per_block);
    const int seq_len = 10 * spb;

    CacheKeysType full_keys;
    for (int i = 0; i < 10; ++i) {
        full_keys.push_back(1000 + i);
    }

    auto cp_mapper = std::make_shared<CPSlotMapper>(/*cp_rank=*/0, /*cp_size=*/2, spb);
    allocator->setCPSlotMapper(cp_mapper);

    auto seed_res = makeBatchResource(/*batch_size=*/1, config);
    seed_res->setBatchCacheKeys(0, full_keys);
    auto seed_tokens = makeCompleteTokenIds(/*batch_size=*/1, seq_len, spb);

    MallocInfo seed_malloc{seed_res, seed_tokens};
    seed_malloc.reuse_cache         = true;
    seed_malloc.enable_cache_lookup = false;
    ASSERT_TRUE(allocator->malloc(seed_malloc).success);

    InsertInfo insert_info{seed_res, seed_tokens, /*is_resident=*/false};
    {
        size_t resident_prefix_length = 0;
        allocator->insertIntoCache(insert_info, resident_prefix_length);
    }

    const std::string target_tag = "csa_kv";
    ASSERT_NE(poolForTag(*allocator, target_tag), nullptr);

    FreeInfo seed_free{seed_res, seed_tokens};
    allocator->free(seed_free);

    KVCacheResource canonical_source;
    canonical_source.setCacheKeys(full_keys);
    const auto expected_canonical = canonical_source.localCacheKeys(cp_mapper->cpSize() - 1, cp_mapper->cpSize());
    const auto before             = allocator->blockTreeCacheOwner()->getKeySnapshot();
    EXPECT_EQ(before.keys, expected_canonical);

    const auto& group_sets      = allocator->blockTreeCacheOwner()->groupSets();
    const auto target_group_set = std::find_if(group_sets.begin(), group_sets.end(), [&](const GroupSetPtr& group_set) {
        return group_set != nullptr
               && std::find(group_set->groupTags().begin(), group_set->groupTags().end(), target_tag)
                      != group_set->groupTags().end();
    });
    ASSERT_NE(target_group_set, group_sets.end());

    std::vector<size_t> free_before;
    free_before.reserve(allocator->groupBlockPools().size());
    for (const auto& pool : allocator->groupBlockPools()) {
        free_before.push_back(pool->freeBlocksNum());
    }

    // Trigger reclamation through the production pressure entry: demanding more
    // free blocks than this CP rank's physical pool currently has forces
    // SingleTypeCacheManager::ensureFreeBlocks() to run the allocator-registered eviction
    // callback (group-id eviction + task-pool idle wait) and its free
    // recomputation loop, instead of test code calling the cache eviction API directly.
    SingleTypeCacheManagerPtr target_group;
    for (const auto& group : allocator->cacheGroups()) {
        if (group != nullptr && group->tag() == target_tag) {
            target_group = group;
        }
    }
    ASSERT_NE(target_group, nullptr);
    const size_t target_free_before = poolForTag(*allocator, target_tag)->freeBlocksNum();
    const size_t required_blocks    = target_free_before + expected_canonical.size();
    ASSERT_TRUE(target_group->ensureFreeBlocks(static_cast<int>(required_blocks)));

    const size_t target_free_after = poolForTag(*allocator, target_tag)->freeBlocksNum();
    ASSERT_GT(target_free_after, target_free_before);
    const size_t reclaimed = target_free_after - target_free_before;
    EXPECT_EQ(reclaimed, expected_canonical.size());

    std::unordered_set<std::string> reclaimed_group_tags((*target_group_set)->groupTags().begin(),
                                                         (*target_group_set)->groupTags().end());
    for (const auto& group_set : group_sets) {
        if (group_set->groupType() == CacheGroupType::SWA || group_set->groupType() == CacheGroupType::LINEAR) {
            reclaimed_group_tags.insert(group_set->groupTags().begin(), group_set->groupTags().end());
        }
    }
    for (size_t group_id = 0; group_id < allocator->groupBlockPools().size(); ++group_id) {
        const auto& pool = allocator->groupBlockPools()[group_id];
        if (reclaimed_group_tags.find(config.groupTags()[group_id]) != reclaimed_group_tags.end()) {
            // Sparse groups retain fewer blocks than the full canonical path.
            EXPECT_EQ(pool->freeBlocksNum(), config.groups()[group_id].block_num - 1) << "group_id=" << group_id;
        } else {
            // Other group types can still own resources below the dropped FULL
            // prefix. Those unreachable descendants are pruned as well.
            EXPECT_GE(pool->freeBlocksNum(), free_before[group_id]) << "group_id=" << group_id;
        }
    }
    EXPECT_EQ(poolForTag(*allocator, target_tag)->freeBlocksNum(), target_free_before + static_cast<size_t>(reclaimed));
    const auto after_target_reclaim = allocator->blockTreeCacheOwner()->getKeySnapshot();
    EXPECT_GT(after_target_reclaim.version, before.version);

    // Reverse cascading includes every group set on a tier leaf. The pressure
    // eviction above therefore prunes the complete cached path; there is
    // nothing left for a second explicit reclaim.
    EXPECT_TRUE(after_target_reclaim.keys.empty());
}

}  // namespace test
}  // namespace rtp_llm

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
