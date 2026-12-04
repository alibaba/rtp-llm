#if USING_CUDA
#include <ATen/cuda/CUDAGeneratorImpl.h>
#endif

#include "gtest/gtest.h"
#include "gmock/gmock.h"
#include <utility>
#include <tuple>

#include "kmonitor/client/MetricsReporter.h"
#include "kmonitor/client/core/MetricsData.h"

#define private public
#define protected public
#include "rtp_llm/cpp/metrics/ServiceStatus.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/KVCacheHashUtil.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/test/mock/MockCoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheFactory.h"
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/StorageBackend.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorAsyncContext.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnector.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorPrefill.h"
#include "rtp_llm/cpp/cache/connector/p2p/PrefillResultStore.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorResourceStore.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BoundedThreadTestUtils.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/engine_base/stream/StreamCacheResource.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/config/RoleTypes.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <limits>
#include <optional>
#include <stdexcept>
#include <thread>

using namespace std;

namespace rtp_llm {

class ImmediateAllocatorContext: public AsyncContext {
public:
    explicit ImmediateAllocatorContext(bool success, bool done = true): success_(success), done_(done) {}

    void waitDone() override {
        done_ = true;
    }

    void onDone(DoneCallback callback) override {
        if (done_ && callback) {
            callback(success_ ? ErrorInfo::OkStatus() : ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "allocator failed"));
        }
    }

    bool done() const override {
        return done_;
    }

    bool success() const override {
        return success_;
    }

    void setDone(bool done) {
        done_ = done;
    }

private:
    bool success_{false};
    bool done_{true};
};

class DestructionObserverContext: public AsyncContext {
public:
    explicit DestructionObserverContext(std::function<void()> observer): observer_(std::move(observer)) {}

    ~DestructionObserverContext() override {
        observer_();
    }

    void waitDone() override {}
    void onDone(DoneCallback) override {}
    bool done() const override {
        return false;
    }
    bool success() const override {
        return false;
    }

private:
    std::function<void()> observer_;
};

std::shared_ptr<LoadAsyncContext> makeAllocatorLoadContext(size_t                   local_matched_blocks,
                                                           const std::vector<Tier>& source_tiers,
                                                           bool                     commit                     = true,
                                                           size_t                   matched_device_blocks      = 0,
                                                           size_t                   matched_device_host_blocks = 0) {
    auto coordinator = std::make_shared<LoadContextCoordinator>(
        [](const std::shared_ptr<LoadAsyncContext>&) { return true; }, [](LoadAsyncContext&) {});
    std::vector<TransferDescriptor> descriptors;
    descriptors.reserve(source_tiers.size());
    for (size_t path_index = 0; path_index < source_tiers.size(); ++path_index) {
        descriptors.emplace_back(nullptr,
                                 /*group_set_id=*/0,
                                 path_index,
                                 source_tiers[path_index],
                                 Tier::DEVICE,
                                 BlockIndicesType{1},
                                 /*initial_owner=*/false);
    }
    auto context = coordinator->create(std::move(descriptors),
                                       std::vector<bool>(source_tiers.size(), false),
                                       {},
                                       local_matched_blocks,
                                       matched_device_blocks,
                                       matched_device_host_blocks);
    EXPECT_NE(context, nullptr);
    if (commit) {
        EXPECT_TRUE(context->commit());
    }
    return context;
}

class StreamReadStorageBackend: public StorageBackend {
public:
    explicit StreamReadStorageBackend(std::chrono::milliseconds timeout = std::chrono::seconds(10)):
        StorageBackend(nullptr, nullptr, -1, timeout) {}

    ~StreamReadStorageBackend() override {
        shutdown();
    }

    void blockMatches() {
        std::lock_guard<std::mutex> lock(mutex_);
        release_matches_ = false;
    }

    void releaseMatches() {
        std::lock_guard<std::mutex> lock(mutex_);
        release_matches_ = true;
        cv_.notify_all();
    }

    void blockReads() {
        std::lock_guard<std::mutex> lock(mutex_);
        release_reads_ = false;
    }

    void timeoutNextRead() {
        std::lock_guard<std::mutex> lock(mutex_);
        timeout_read_ = true;
    }

    void failNextRead() {
        std::lock_guard<std::mutex> lock(mutex_);
        fail_read_ = true;
    }

    void releaseReads() {
        std::lock_guard<std::mutex> lock(mutex_);
        release_reads_ = true;
        cv_.notify_all();
    }

    void waitForMatches(size_t count) {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return match_calls_ >= count; });
    }

    void waitForReads(size_t count) {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return read_calls_ >= count; });
    }

    bool waitForReadsFor(size_t count) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(5), [&] { return read_calls_ >= count; });
    }

    size_t writeCalls() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return write_calls_;
    }
    size_t writtenKeys() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return written_keys_;
    }

    CacheKeysType writtenKeyValues() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return written_key_values_;
    }

    size_t matchCalls() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return match_calls_;
    }

protected:
    bool initImpl() override {
        return true;
    }
    StorageMatchResult matchImpl(const StorageRequest& request) override {
        std::unique_lock<std::mutex> lock(mutex_);
        ++match_calls_;
        cv_.notify_all();
        cv_.wait(lock, [&] { return release_matches_; });
        return {request.handles.size(), nullptr};
    }

    void readImpl(const StorageRequest&, const std::shared_ptr<StorageBackendMatchMeta>&) override {
        std::unique_lock<std::mutex> lock(mutex_);
        ++read_calls_;
        cv_.notify_all();
        cv_.wait(lock, [&] { return release_reads_; });
        if (timeout_read_) {
            timeout_read_ = false;
            throw StorageOperationTimeout("injected remote read timeout", StorageQuarantineReason::RPC_TIMEOUT);
        }
        if (fail_read_) {
            fail_read_ = false;
            throw std::runtime_error("injected remote read failure");
        }
    }

    void writeImpl(const StorageRequest& request) override {
        std::lock_guard<std::mutex> lock(mutex_);
        ++write_calls_;
        written_keys_ += request.handles.size();
        written_key_values_.insert(written_key_values_.end(), request.keys->begin(), request.keys->end());
    }

private:
    mutable std::mutex      mutex_;
    std::condition_variable cv_;
    bool                    release_matches_{true};
    bool                    release_reads_{true};
    bool                    timeout_read_{false};
    bool                    fail_read_{false};
    size_t                  match_calls_{0};
    size_t                  read_calls_{0};
    size_t                  write_calls_{0};
    size_t                  written_keys_{0};
    CacheKeysType           written_key_values_;
};

std::shared_ptr<LoadAsyncContext> makeAllocatorLoadContext(size_t matched_blocks) {
    return makeAllocatorLoadContext(matched_blocks, {});
}

class StreamCacheResourceTest: public DeviceTestBase {
protected:
    StreamCacheResourceTest(): perf_scope("PERF_TEST", "1") {}

    CacheConfig init_config() {
        return test::makeSimpleMhaCacheConfig(/*layer_num=*/3,
                                              /*block_num=*/9,
                                              /*tokens_per_block=*/2,
                                              rtp_llm::DataType::TYPE_INT8);
    }

    void prepareResource(bool reuse_cache = false, RoleType role_type = RoleType::PDFUSION) {
        prepareResourceWithInputTokens(/*input_tokens=*/{1, 2, 3, 4, 5, 6}, reuse_cache, role_type);
    }

    void completeP2PSideChannel(P2PConnectorStartLoadResponsePB response) {
        auto result = std::make_shared<DecodeLoadHelper::Result>();
        result->response.Swap(&response);
        result->complete(true);
        ASSERT_TRUE(result->success());
        auto broadcast = std::make_shared<P2PBroadcastClient::Result>("speculative-handoff");
        auto context   = std::make_shared<P2PConnectorAsyncReadContext>(std::make_shared<KVCacheResource>(),
                                                                      broadcast,
                                                                      result,
                                                                      std::make_shared<P2PConnectorMetricsCollector>(),
                                                                      0,
                                                                      true);
        context->checkDone();
        ASSERT_TRUE(context->success());
        stream_->streamCacheResource().p2p_load_context_ = context;
        ASSERT_TRUE(stream_->streamCacheResource().loadCacheDone());
    }

    void prepareP2PRegistrationResource(bool query_pd, const std::string& key, bool hybrid = false) {
        PDSepConfig pd_config;
        pd_config.role_type             = RoleType::PREFILL;
        pd_config.cache_store_rdma_mode = false;
        const auto cache_config =
            hybrid ? test::makeSimpleHybridMhaCacheConfig(4, 9, 2, DataType::TYPE_FP16, 2) : init_config();
        ASSERT_NO_FATAL_FAILURE(prepareResourceWithCacheConfig(
            cache_config, {1, 2, 3, 4, 5, 6}, true, RoleType::PREFILL, {}, 2, std::nullopt, pd_config));
        stream_->generateConfig()->pd_separation      = query_pd;
        stream_->generateConfig()->unique_key         = key;
        stream_->generateInput()->request_deadline_ms = currentTimeMs() + 30000;
        P2PConnectorConfig config;
        config.role_type = RoleType::PREFILL;
        config.tp_rank   = 0;
        auto connector   = std::make_unique<P2PConnector>(config, nullptr, nullptr);
        // Replace transport with a registration-only connector for the assertions below.
        connector->prefill_                = std::make_unique<P2PConnectorPrefill>(config, nullptr, nullptr);
        connector->prefill_->stream_store_ = std::make_shared<P2PConnectorResourceStore>(nullptr);
        cache_manager_->p2p_connector_     = std::move(connector);
        ASSERT_TRUE(cache_manager_->hasP2PConnector());
        ASSERT_TRUE(stream_->streamCacheResource().initKVBlock().ok());
        ASSERT_FALSE(stream_->cacheKeys().empty());
    }

    void prepareHybridResource(bool reuse_cache = false, RoleType role_type = RoleType::PDFUSION) {
        prepareHybridResourceWithInputTokens(/*input_tokens=*/{1, 2, 3, 4, 5, 6}, reuse_cache, role_type);
    }

    void prepareResourceWithInputTokens(const std::vector<int>& input_tokens,
                                        bool                    reuse_cache = false,
                                        RoleType                role_type   = RoleType::PDFUSION) {
        prepareResourceWithCacheConfig(init_config(), input_tokens, reuse_cache, role_type);
    }

    void prepareHybridResourceWithInputTokens(const std::vector<int>& input_tokens,
                                              bool                    reuse_cache = false,
                                              RoleType                role_type   = RoleType::PDFUSION) {
        prepareResourceWithCacheConfig(test::makeSimpleHybridMhaCacheConfig(/*layer_num=*/4,
                                                                            /*block_num=*/9,
                                                                            /*tokens_per_block=*/2,
                                                                            rtp_llm::DataType::TYPE_FP16,
                                                                            /*group_layer_num=*/2),
                                       input_tokens,
                                       reuse_cache,
                                       role_type);
    }

    void prepareResourceWithCacheConfig(const CacheConfig&      cache_config,
                                        const std::vector<int>& input_tokens,
                                        bool                    reuse_cache,
                                        RoleType                role_type,
                                        const KVCacheConfig&    kv_cache_config      = {},
                                        int                     num_return_sequences = 2,
                                        std::optional<int>      max_new_tokens       = std::nullopt,
                                        PDSepConfig             pd_sep_config        = {}) {
        pd_sep_config.role_type = role_type;
        // This fixture exercises allocation and reuse, not RDMA admission. Role
        // configuration still reaches the real coordinator's reuse policy.
        pd_sep_config.cache_store_rdma_mode = false;
        RuntimeConfig cache_runtime_config;
        if (pd_sep_config.role_type == RoleType::PREFILL || pd_sep_config.role_type == RoleType::DECODE) {
            cache_runtime_config.worker_grpc_addrs = {"127.0.0.1:12345"};
        }
        cache_manager_ = std::make_shared<KVCacheManager>(cache_config,
                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          kv_cache_config,
                                                          ParallelismConfig{},
                                                          cache_runtime_config,
                                                          SpeculativeExecutionConfig{},
                                                          pd_sep_config);
        ASSERT_TRUE(cache_manager_->init());
        // Ordinary allocator tests must not initiate P2P handshakes with the
        // placeholder worker. Registration tests install their connector below.
        cache_manager_->p2p_connector_.reset();
        size_t expected_free_blocks = 0;
        for (const auto& group : cache_manager_->cacheConfig().topology().groups()) {
            expected_free_blocks += group.block_num - 1;
        }
        ASSERT_EQ(cache_manager_->freeBlocksNum(), expected_free_blocks);
        ResourceContext resource_context;
        resource_context.cache_manager = cache_manager_;
        resource_context.reuse_cache   = reuse_cache;
        resource_context.role_type     = role_type;

        std::shared_ptr<GenerateInput>  generate_input(new GenerateInput());
        std::shared_ptr<GenerateConfig> generate_config(new GenerateConfig());
        generate_config->num_return_sequences = num_return_sequences;
        if (max_new_tokens.has_value()) {
            generate_config->max_new_tokens = *max_new_tokens;
        }
        generate_input->input_ids =
            torch::tensor(std::vector<int32_t>(input_tokens.begin(), input_tokens.end()), torch::kInt32);
        generate_input->generate_config = generate_config;
        ModelConfig model_config;
        model_config.attn_config.tokens_per_block = 2;
        model_config.vocab_size                   = 1024;
        RuntimeConfig runtime_config;
        model_config.max_seq_len = 2048;
        stream_                  = std::make_shared<NormalGenerateStream>(
            generate_input, model_config, runtime_config, resource_context, nullptr);
        stream_->generate_status_->status = StreamState::RUNNING;
    }

    std::shared_ptr<StreamReadStorageBackend>
    prepareStorageBackendResource(bool                      block_matches,
                                  bool                      seed_host     = false,
                                  RoleType                  role_type     = RoleType::PDFUSION,
                                  bool                      seed_resident = false,
                                  std::chrono::milliseconds timeout       = std::chrono::seconds(10)) {
        KVCacheConfig kv_cache_config;
        kv_cache_config.enable_remote_cache   = true;
        kv_cache_config.enable_memory_cache   = seed_host;
        kv_cache_config.memory_cache_size_mb  = seed_host ? 1 : 0;
        KVCacheConfig manager_kv_cache_config = kv_cache_config;
        // The manager must not construct a real KVCM client before this test
        // replaces its BlockTreeCache with the controllable fake backend.
        manager_kv_cache_config.enable_remote_cache = false;
        prepareResourceWithCacheConfig(
            init_config(), {1, 2, 3, 4, 5, 6}, /*reuse_cache=*/true, role_type, manager_kv_cache_config);

        auto backend = std::make_shared<StreamReadStorageBackend>(timeout);
        if (block_matches) {
            backend->blockMatches();
        }
        cache_manager_->coordinator_manager_->block_tree_cache_.reset();
        cache_manager_->block_tree_cache_.reset();
        auto cache = createBlockTreeCache(cache_manager_->cacheConfig(),
                                          kv_cache_config,
                                          cache_manager_->coordinator_manager_,
                                          ParallelismConfig{},
                                          backend);
        EXPECT_NE(cache, nullptr);
        cache_manager_->block_tree_cache_ = cache;
        cache_manager_->coordinator_manager_->attachBlockTreeCache(cache);

        if (seed_host) {
            auto& resource = stream_->streamCacheResource();
            initCacheKeys(resource.batch_kv_cache_resource_, stream_->completeTokenIdsPtr(), 2);
            const GroupSetPtr& group = cache->groupSets().front();
            const BlockIdxType block = group->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
            RTP_LLM_CHECK(!isNullBlockIdx(block));
            // Seed through the production store so the record has the integrity
            // footer required by this build before it is published in the tree.
            BlockIndicesType device_blocks;
            for (const auto& pool : group->devicePools()) {
                const auto allocated = pool->malloc(1);
                RTP_LLM_CHECK(allocated.has_value());
                pool->incRef(*allocated);
                device_blocks.push_back(allocated->front());
            }
            const bool stored = cache
                                    ->executeTransfer(TransferTask(
                                        {TransferDescriptor::deviceToHost(group->groupSetId(), device_blocks, block)},
                                        std::chrono::seconds(30)))
                                    .ok();
            for (size_t member = 0; member < device_blocks.size(); ++member) {
                group->devicePools()[member]->decRef(device_blocks[member]);
            }
            RTP_LLM_CHECK(stored);
            std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
            resources[0][0].host_block = block;
            RTP_LLM_CHECK(
                cache->tree()
                    ->insertNode(
                        {resource.batch_kv_cache_resource_->cacheKeys(0).front()}, resources, false, seed_resident)
                    .accepted_resource_count
                == 1);
            group->unreferenceBlocks(Tier::HOST, {block}, BlockTreeRefType::CACHE);
        }

        auto& resource                                                 = stream_->streamCacheResource();
        resource.resource_context_.enable_remote_cache                 = true;
        stream_->generate_input_->generate_config->enable_remote_cache = true;
        resource.kvCacheMutable().setBatchCacheKeys(0, {100, 200, 300});
        return backend;
    }

    void checkBlockFunc(BatchKVCacheResource& batch_resource, int outter_size, int inner_size) {
        ASSERT_EQ(batch_resource.batchSize(), outter_size);
        for (int i = 0; i < outter_size; ++i) {
            ASSERT_EQ(batch_resource.blocks(i, "default").size(), inner_size);
        }
    };

    void prepareLinearHistoryResource(bool enable_reclaim = true) {
        auto config = test::makeSimpleHybridMhaCacheConfig(
            /*layer_num=*/4, /*block_num=*/32, /*tokens_per_block=*/2, DataType::TYPE_FP16);
        config.reuse_cache_tail_blocks     = std::numeric_limits<int>::max();
        config.enable_linear_cache_reclaim = enable_reclaim;
        prepareResourceWithCacheConfig(
            config, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, true, RoleType::PDFUSION, {}, 1, 32);
        // PERF_TEST emits zero tokens, which is also the model's default EOS.
        // These ownership tests need every accepted speculative token committed.
        stream_->generateConfig()->ignore_eos  = true;
        stream_->generateConfig()->reuse_cache = true;
        stream_->vocab_size_                   = 1024;
        ASSERT_TRUE(stream_->streamCacheResource().initKVBlock().ok());
    }

    void commitLinearHistoryToken() {
        stream_->update({torch::tensor({{13}}, torch::kInt32),
                         1,
                         torch::Tensor(),
                         torch::Tensor(),
                         torch::Tensor(),
                         torch::Tensor(),
                         torch::Tensor(),
                         torch::Tensor(),
                         torch::Tensor(),
                         torch::Tensor()});
        ASSERT_FALSE(stream_->hasError());
    }

#define CHECK_BLOCK(block_vec, outter_size, inner_size)                                                                \
    do {                                                                                                               \
        SCOPED_TRACE("checkBlockFunc");                                                                                \
        checkBlockFunc(block_vec, outter_size, inner_size);                                                            \
    } while (0)

protected:
    autil::EnvGuard                 perf_scope;
    GenerateStreamPtr               stream_;
    std::shared_ptr<KVCacheManager> cache_manager_;
};

TEST_F(StreamCacheResourceTest, LinearHistoryReclaimedAfterCommittedPrefillAndNotBackfilled) {
    prepareLinearHistoryResource();
    auto&      resource    = stream_->streamCacheResource();
    const auto before      = resource.kvCache().blocks(0, "linear");
    const auto full_before = resource.kvCache().blocks(0, "full1");
    ASSERT_EQ(before.size(), 6u);
    EXPECT_TRUE(std::all_of(before.begin(), before.end(), [](int block) { return !isNullBlockIdx(block); }));

    commitLinearHistoryToken();
    // Output commit publishes only a watermark. The scheduler owns block-table
    // mutation and drains it before allocating the next execution's blocks.
    EXPECT_EQ(resource.kvCache().blocks(0, "linear"), before);
    ASSERT_TRUE(resource.incrKVBlock().ok());

    const auto& after = resource.kvCache().blocks(0, "linear");
    ASSERT_EQ(after.size(), before.size() + 1);
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(after[i], NULL_BLOCK_IDX);
    }
    EXPECT_EQ(after[4], before[4]);
    EXPECT_EQ(after[5], before[5]);
    const auto& full_after = resource.kvCache().blocks(0, "full1");
    ASSERT_GE(full_after.size(), full_before.size());
    EXPECT_TRUE(std::equal(full_before.begin(), full_before.end(), full_after.begin()));
    auto prefix_keys = resource.cacheKeys(0);
    prefix_keys.resize(4);
    auto match = cache_manager_->block_tree_cache_->match(prefix_keys);
    EXPECT_EQ(match.matched_device_blocks, 4u);
    for (const auto& matched_resource : match.matched_device_resources) {
        cache_manager_->block_tree_cache_->groupSets()[matched_resource.group_set_id]->unreferenceBlocks(
            matched_resource);
    }

    ASSERT_TRUE(resource.incrKVBlock().ok());
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(resource.kvCache().blocks(0, "linear")[i], NULL_BLOCK_IDX);
    }
}

TEST_F(StreamCacheResourceTest, LinearHistoryReclaimDefersAsyncWorkerMutationUntilSchedulerAllocation) {
    prepareLinearHistoryResource();
    auto&      resource    = stream_->streamCacheResource();
    const auto before      = resource.kvCache().blocks(0, "linear");
    const auto keys_before = resource.cacheKeys(0);
    // The next normal async gather may read the host block table while its
    // predecessor commits. The worker must only publish the committed watermark.
    stream_->incPendingAsyncBookkeeping();
    commitLinearHistoryToken();
    EXPECT_EQ(resource.kvCache().blocks(0, "linear"), before);
    EXPECT_EQ(resource.cacheKeys(0), keys_before);
    stream_->decPendingAsyncBookkeepingAndMaybeRelease();

    // An allocation upper bound is not a committed-token watermark.
    ASSERT_TRUE(resource.incrKVBlock(/*seq_len_override=*/17).ok());
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(resource.kvCache().blocks(0, "linear")[i], NULL_BLOCK_IDX);
    }
    EXPECT_EQ(resource.kvCache().blocks(0, "linear")[4], before[4]);
    EXPECT_EQ(resource.kvCache().blocks(0, "linear")[5], before[5]);
}

TEST_F(StreamCacheResourceTest, LinearHistoryReclaimDisabledFoldsHistoryToDecodeTail) {
    prepareLinearHistoryResource(/*enable_reclaim=*/false);
    auto&      resource = stream_->streamCacheResource();
    const auto before   = resource.kvCache().blocks(0, "linear");
    commitLinearHistoryToken();
    ASSERT_TRUE(resource.incrKVBlock().ok());
    const auto& after = resource.kvCache().blocks(0, "linear");
    ASSERT_GE(after.size(), before.size());
    // Without the committed-watermark retirement the decode cleanup restores
    // the base folding semantics: history below the retained decode window is
    // released to the pool instead of staying pinned by request references for
    // the whole request lifetime.
    const size_t live = std::count_if(after.begin(), after.end(), [](int block) { return !isNullBlockIdx(block); });
    EXPECT_LE(live, 3u);
    EXPECT_EQ(after.front(), NULL_BLOCK_IDX);
}

TEST_F(StreamCacheResourceTest, LinearHistoryIneligibleTransfersAndTiersFoldToDecodeTail) {
    for (bool pd_transfer : {true, false}) {
        SCOPED_TRACE(pd_transfer ? "PD transfer" : "asynchronous lower tier publication");
        prepareLinearHistoryResource();
        auto&      resource                            = stream_->streamCacheResource();
        const auto before                              = resource.kvCache().blocks(0, "linear");
        stream_->generateConfig()->pd_separation       = pd_transfer;
        resource.resource_context_.enable_device_cache = pd_transfer;
        resource.resource_context_.enable_memory_cache = !pd_transfer;
        ASSERT_FALSE(resource.canReclaimLinearHistory(1));
        commitLinearHistoryToken();
        ASSERT_TRUE(resource.incrKVBlock().ok());
        const auto& after = resource.kvCache().blocks(0, "linear");
        ASSERT_GE(after.size(), before.size());
        // These streams never own the committed-watermark retirement, so they
        // keep the base folding semantics instead of pinning the whole
        // history without any release path.
        const size_t live = std::count_if(after.begin(), after.end(), [](int block) { return !isNullBlockIdx(block); });
        EXPECT_LE(live, 3u);
        EXPECT_EQ(after.front(), NULL_BLOCK_IDX);
        // Restore the configured storage tier before ordinary end-of-request cleanup.
        resource.resource_context_.enable_device_cache = true;
        resource.resource_context_.enable_memory_cache = false;
        stream_->releaseResource();
    }
}

TEST_F(StreamCacheResourceTest, LinearHistoryReclaimWaitsForP2PPhysicalRelease) {
    for (bool released_context : {false, true}) {
        SCOPED_TRACE(released_context);
        prepareLinearHistoryResource();
        auto& resource = stream_->streamCacheResource();
        auto  context  = std::make_shared<P2PConnectorAsyncReadContext>(
            std::make_shared<KVCacheResource>(), "linear-history-lease", nullptr, /*lease_query_timeout_ms=*/1000);
        context->cancel(nullptr);
        ASSERT_TRUE(context->done());
        context->lease_hold_pending_.store(true);
        if (released_context) {
            resource.released_p2p_load_context_ = context;
        } else {
            resource.p2p_load_context_ = context;
        }
        EXPECT_FALSE(resource.canReclaimLinearHistory(1));
        context->lease_hold_pending_.store(false);
        EXPECT_TRUE(resource.canReclaimLinearHistory(1));
        resource.p2p_load_context_.reset();
        resource.released_p2p_load_context_.reset();
        stream_->releaseResource();
    }
}

TEST_F(StreamCacheResourceTest, LinearHistoryReclaimUsesAcceptedSpecTokensAndPreservesSwappedTail) {
    prepareLinearHistoryResource();
    auto& resource = stream_->streamCacheResource();
    // Set up a completed prefill without invoking the normal-update reclaim hook.
    stream_->completeTokenIdsPtr()->data(0)[12] = 13;
    stream_->setSeqLength(13);
    stream_->setIsContextStream(false);
    stream_->setReserveStep(4);
    ASSERT_TRUE(resource.incrKVBlock().ok());
    const auto before = resource.kvCache().blocks(0, "linear");
    ASSERT_EQ(before.size(), 10u);
    auto output    = std::make_shared<SpeculativeExecutorStreamOutput>();
    output->tokens = torch::zeros({1, 2}, torch::kInt32);
    stream_->setSPOutputBuffer(output);

    StreamSpecUpdateInfo update_info{
        .new_tokens          = torch::tensor({{14, 15, 16}}, torch::kInt32),
        .num_new_tokens      = 3,
        .draft_tokens        = torch::Tensor(),
        .draft_hidden_states = torch::Tensor(),
        .draft_token_probs   = torch::Tensor(),
        .draft_token_gpu     = std::nullopt,
    };
    stream_->specUpdate(update_info);
    ASSERT_FALSE(stream_->hasError());
    ASSERT_EQ(stream_->seqLength(), 16);
    const auto committed = resource.kvCache().blocks(0, "linear");
    EXPECT_TRUE(std::equal(before.begin(), before.begin() + 6, committed.begin()));
    EXPECT_EQ(committed[6], before[7]);
    EXPECT_EQ(committed[7], before[8]);
    EXPECT_EQ(committed[8], before[6]);
    ASSERT_TRUE(resource.incrKVBlock().ok());
    const auto& after = resource.kvCache().blocks(0, "linear");
    ASSERT_EQ(after.size(), before.size() + 1);
    for (size_t i = 0; i < 5; ++i) {
        EXPECT_EQ(after[i], NULL_BLOCK_IDX);
    }
    EXPECT_EQ(after[5], before[5]);
    EXPECT_EQ(after[6], before[7]);
    EXPECT_EQ(after[7], before[8]);
    EXPECT_EQ(after[8], before[6]);
    EXPECT_EQ(after[9], before[9]);
}

TEST_F(StreamCacheResourceTest, LinearHistoryIneligibleGuardsFoldToDecodeTail) {
    for (int guard = 0; guard < 3; ++guard) {
        SCOPED_TRACE(guard);
        prepareLinearHistoryResource();
        auto&      resource = stream_->streamCacheResource();
        const auto before   = resource.kvCache().blocks(0, "linear");
        commitLinearHistoryToken();
        if (guard == 0) {
            stream_->setNeedReleaseResource(false);
        } else if (guard == 1) {
            resource.block_update_mapping_ = {{"linear", before.back(), before.back()}};
        } else {
            resource.p2p_load_context_ = std::make_shared<ImmediateAllocatorContext>(true, false);
        }
        ASSERT_FALSE(resource.canReclaimLinearHistory(1));
        ASSERT_TRUE(resource.incrKVBlock().ok());
        const auto& after = resource.kvCache().blocks(0, "linear");
        ASSERT_GE(after.size(), before.size());
        // None of these guards grants the committed-watermark retirement, so
        // the decode cleanup folds to the retained decode tail exactly like
        // base instead of pinning the whole history without a release path.
        const size_t live = std::count_if(after.begin(), after.end(), [](int block) { return !isNullBlockIdx(block); });
        EXPECT_LE(live, 3u);
        EXPECT_EQ(after.front(), NULL_BLOCK_IDX);
        stream_->setNeedReleaseResource(true);
        resource.clearKVBlockUpdateMapping();
        resource.p2p_load_context_.reset();
        stream_->releaseResource();
    }
}

TEST_F(StreamCacheResourceTest, LinearHistoryPeakForecastIncludesFutureDecodeForFreshContext) {
    auto config                        = test::makeSimpleLinearCacheConfig(1, 64, 2, DataType::TYPE_FP16);
    config.reuse_cache_tail_blocks     = std::numeric_limits<int>::max();
    config.enable_linear_cache_reclaim = true;
    prepareResourceWithCacheConfig(config, {1, 2}, true, RoleType::PDFUSION, {}, 1, 64);
    stream_->generateConfig()->reuse_cache = true;
    auto& resource                         = stream_->streamCacheResource();
    ASSERT_TRUE(stream_->isContextStream());
    ASSERT_EQ(resource.curBlocksNum(), 0);
    const int legacy = cache_manager_->estimatePeakNeedBlocks(
        resource.batch_kv_cache_resource_, 2, 2, 40, 0, true, 1, LinearCachePolicy::KEEP_HISTORY);
    // With the folding gate, the keep-history forecast bills the same retained
    // decode window, so the reclaim forecast matches it for this tiny prompt
    // instead of staying strictly below the retired full-accumulation model;
    // both still include the future decode growth beyond the initial prefill.
    EXPECT_LE(stream_->estimatePeakNeedBlocks(40), legacy);
    EXPECT_GT(stream_->estimatePeakNeedBlocks(40), stream_->estimateInitialNeedBlocks());
    EXPECT_EQ(stream_->estimateInitialNeedBlocks(), 1);
}

TEST_F(StreamCacheResourceTest, LinearHistoryPeakForecastPreservesUnsupportedOwnershipModes) {
    for (int guard = 0; guard < 12; ++guard) {
        SCOPED_TRACE(guard);
        prepareLinearHistoryResource();
        auto& resource = stream_->streamCacheResource();
        commitLinearHistoryToken();
        switch (guard) {
            case 0:
                stream_->generateConfig()->num_return_sequences = 2;
                break;
            case 1:
                stream_->generateConfig()->variable_num_beams = {1, 2};
                break;
            case 2:
                stream_->generateConfig()->pd_separation = true;
                break;
            case 3:
                stream_->setNeedReleaseResource(false);
                break;
            case 4:
                resource.fake_inited_ = true;
                break;
            case 5:
                resource.resource_released_ = true;
                break;
            case 6:
                resource.allocator_load_context_ = std::make_shared<ImmediateAllocatorContext>(true);
                break;
            case 7:
                resource.block_update_mapping_ = {{"linear", 1, 1}};
                break;
            case 8:
                resource.p2p_load_context_ = std::make_shared<ImmediateAllocatorContext>(true, false);
                break;
            case 9:
                resource.resource_context_.enable_device_cache = false;
                resource.resource_context_.enable_memory_cache = true;
                break;
            case 10:
                resource.resource_context_.role_type = RoleType::PREFILL;
                break;
            case 11:
                resource.resource_context_.role_type = RoleType::DECODE;
                break;
        }
        const int target = stream_->maxBatchSize();
        int       common = std::min(stream_->completeTokenIdsPtr()->commonSeqLength(), stream_->seqLength());
        if (target > 1) {
            common = common / 2 * 2;
        }
        const int legacy = cache_manager_->estimatePeakNeedBlocks(resource.batch_kv_cache_resource_,
                                                                  stream_->seqLength(),
                                                                  common,
                                                                  40,
                                                                  0,
                                                                  resource.reuseCache(),
                                                                  target,
                                                                  LinearCachePolicy::KEEP_HISTORY);
        EXPECT_EQ(stream_->estimatePeakNeedBlocks(40), legacy);
        stream_->generateConfig()->num_return_sequences = 1;
        stream_->generateConfig()->variable_num_beams.clear();
        stream_->setNeedReleaseResource(true);
        resource.fake_inited_       = false;
        resource.resource_released_ = false;
        resource.allocator_load_context_.reset();
        resource.clearKVBlockUpdateMapping();
        resource.p2p_load_context_.reset();
        resource.resource_context_.enable_device_cache = true;
        resource.resource_context_.enable_memory_cache = false;
        resource.resource_context_.role_type           = RoleType::PDFUSION;
        stream_->releaseResource();
    }
}

TEST_F(StreamCacheResourceTest, PDLinearTailHandoffKeepsInitialAdmissionEqualToAllocationWhenReclaimEnabled) {
    for (bool enable_reclaim : {false, true}) {
        SCOPED_TRACE(enable_reclaim);
        auto config                        = test::makeSimpleHybridMhaCacheConfig(4, 64, 2, DataType::TYPE_FP16);
        config.reuse_cache_tail_blocks     = std::numeric_limits<int>::max();
        config.enable_linear_cache_reclaim = enable_reclaim;
        prepareResourceWithCacheConfig(
            config, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, true, RoleType::PDFUSION, {}, 1, 32);
        auto& resource                                 = stream_->streamCacheResource();
        resource.resource_context_.enable_device_cache = true;
        stream_->generateConfig()->reuse_cache         = true;
        // The verified P->D handoff is authoritative even before the surrounding
        // role/context transition. Both switches must use the tail allocator's
        // demand, rather than charging a Fusion prefill that will never run.
        resource.setPDDecodeLinearTailOnly(true);
        ASSERT_TRUE(stream_->isContextStream());
        const int    predicted   = stream_->estimatePeakNeedBlocks(/*remaining_tokens=*/0);
        const size_t free_before = cache_manager_->freeBlocksNum();
        ASSERT_TRUE(resource.initKVBlock().ok());
        const int allocated = static_cast<int>(free_before - cache_manager_->freeBlocksNum());
        EXPECT_EQ(allocated, 7);  // Six Full blocks and one Linear handoff state.
        EXPECT_EQ(predicted, allocated);
        EXPECT_FALSE(resource.canReclaimLinearHistory(/*target_batch_size=*/1));
        const auto& linear = resource.kvCache().blocks(0, "linear");
        ASSERT_EQ(linear.size(), 6u);
        EXPECT_TRUE(std::all_of(linear.begin(), linear.end() - 1, isNullBlockIdx));
        EXPECT_FALSE(isNullBlockIdx(linear.back()));
    }
}

TEST_F(StreamCacheResourceTest, LinearCacheSwitchCombinationsPreserveRoleOwnershipAndRelease) {
    for (const auto role : {RoleType::PDFUSION, RoleType::PREFILL, RoleType::DECODE}) {
        for (bool enable_reclaim : {false, true}) {
            for (bool enable_tail_only : {false, true}) {
                SCOPED_TRACE(testing::Message() << "role=" << roleTypeToString(role) << " reclaim=" << enable_reclaim
                                                << " tail=" << enable_tail_only);
                auto config                    = test::makeSimpleHybridMhaCacheConfig(4, 64, 2, DataType::TYPE_FP16);
                config.reuse_cache_tail_blocks = std::numeric_limits<int>::max();
                config.enable_linear_cache_reclaim = enable_reclaim;
                prepareResourceWithCacheConfig(config, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, true, role, {}, 1, 64);
                auto& resource                                 = stream_->streamCacheResource();
                resource.resource_context_.enable_device_cache = true;
                stream_->generateConfig()->reuse_cache         = true;
                stream_->generateConfig()->ignore_eos          = true;
                stream_->vocab_size_                           = 1024;
                // Only DecodeRpcServer applies the global tail-only switch to a
                // verified handoff. Ordinary Fusion/P requests keep their policy.
                const bool handoff = role == RoleType::DECODE && enable_tail_only;
                resource.setPDDecodeLinearTailOnly(handoff);
                const int    peak_before = stream_->estimatePeakNeedBlocks(/*remaining_tokens=*/0);
                const size_t free_before = cache_manager_->freeBlocksNum();
                ASSERT_TRUE(resource.initKVBlock().ok());
                EXPECT_EQ(peak_before, static_cast<int>(free_before - cache_manager_->freeBlocksNum()));
                const auto original_full = resource.kvCache().blocks(0, "full1");
                for (int step = 0; step < 16; ++step) {
                    commitLinearHistoryToken();
                    ASSERT_TRUE(resource.incrKVBlock().ok());
                    const auto& linear = resource.kvCache().blocks(0, "linear");
                    const auto  live =
                        std::count_if(linear.begin(), linear.end(), [](int block) { return !isNullBlockIdx(block); });
                    // Reclaim retires committed history to NULL slots while the
                    // decode tail stays live; every other combination (reclaim
                    // off, or a role without the retirement path) folds the
                    // layout to the same retained tail window via the decode
                    // cleanup, exactly like base. Both keep the live tail
                    // bounded instead of pinning the whole history.
                    EXPECT_LE(live, 3);
                    EXPECT_TRUE(isNullBlockIdx(linear.front()));
                    const auto& full = resource.kvCache().blocks(0, "full1");
                    ASSERT_GE(full.size(), original_full.size());
                    EXPECT_TRUE(std::equal(original_full.begin(), original_full.end(), full.begin()));
                    EXPECT_EQ(resource.mallocFailedTimes(), 0);
                }
                // Cancellation must retire the active tail exactly once, also
                // when pending Fusion publication and the PD flag are both on.
                stream_->reportError(ErrorCode::CANCELLED, "test cancellation");
                stream_->releaseResource();
                EXPECT_EQ(resource.curBlocksNum(), 0);
                for (const auto& pool : cache_manager_->coordinator_manager_->groupBlockPools()) {
                    EXPECT_EQ(pool->referencedBlocksNum(), 0u);
                }
            }
        }
    }
}

TEST_F(StreamCacheResourceTest, LinearHistoryReclaimRequiresSingleFutureBatch) {
    prepareLinearHistoryResource();
    auto&      resource = stream_->streamCacheResource();
    const auto before   = resource.kvCache().blocks(0, "linear");
    // One physical row today does not authorize retirement for a future fork.
    stream_->generateConfig()->num_return_sequences = 2;
    ASSERT_EQ(resource.kvCache().batchSize(), 1);
    ASSERT_EQ(stream_->maxBatchSize(), 2);
    resource.reclaimLinearHistory(12);
    stream_->setIsContextStream(false);
    resource.drainLinearHistory();
    EXPECT_EQ(resource.kvCache().blocks(0, "linear"), before);
    stream_->generateConfig()->num_return_sequences = 1;
}

TEST_F(StreamCacheResourceTest, LinearHistoryAsyncReservationJoinsOnlyAtPhysicalGrowth) {
    for (bool enabled : {false, true}) {
        SCOPED_TRACE(enabled);
        prepareLinearHistoryResource(enabled);
        commitLinearHistoryToken();
        ASSERT_TRUE(stream_->streamCacheResource().incrKVBlock().ok());
        ASSERT_EQ(stream_->seqLength(), 13);
        auto& resource = stream_->streamCacheResource();
        ASSERT_EQ(resource.kvCache().blocks(0, "linear").size(), 7u);
        stream_->incPendingAsyncBookkeeping();
        // Missing publication must not silently allocate against an unknown
        // committed watermark. The stale-block-table guard applies with or
        // without the reclaim forecast policy.
        EXPECT_FALSE(stream_->prepareMtpCacheForNextStep());
        GenerateStream::NormalAsyncDeviceState state;
        state.next_real_seq_len = 14;
        stream_->setNormalAsyncDeviceState(state);
        EXPECT_EQ(resource.singleBatchNeedBlocks(14, 0), 0);
        EXPECT_TRUE(stream_->prepareMtpCacheForNextStep());
        state.next_real_seq_len = 15;
        stream_->setNormalAsyncDeviceState(state);
        EXPECT_GT(resource.singleBatchNeedBlocks(15, 0), 0);
        EXPECT_EQ(stream_->prepareMtpCacheForNextStep(), !enabled);
        stream_->decPendingAsyncBookkeepingAndMaybeRelease();
    }
}

TEST_F(StreamCacheResourceTest, LinearHistoryAsyncReservationKeepsBaseJoinGuardWithoutReclaimEligibility) {
    for (bool enabled : {false, true}) {
        SCOPED_TRACE(enabled);
        prepareLinearHistoryResource(enabled);
        // A PD decode stream never owns the committed-watermark retirement:
        // with reclaim enabled it must keep the base "join while no device
        // length is published" guard instead of allocating the KV reservation
        // against a length the async worker has not committed yet.
        stream_->streamCacheResource().resource_context_.role_type = RoleType::DECODE;
        ASSERT_FALSE(stream_->streamCacheResource().canReclaimLinearHistory(1));
        commitLinearHistoryToken();
        ASSERT_TRUE(stream_->streamCacheResource().incrKVBlock().ok());
        stream_->incPendingAsyncBookkeeping();
        EXPECT_FALSE(stream_->prepareMtpCacheForNextStep());
        GenerateStream::NormalAsyncDeviceState state;
        state.next_real_seq_len = 14;
        stream_->setNormalAsyncDeviceState(state);
        // Once published, the base policy allocates from the published length.
        EXPECT_TRUE(stream_->prepareMtpCacheForNextStep());
        stream_->decPendingAsyncBookkeepingAndMaybeRelease();
    }
}

TEST_F(StreamCacheResourceTest, LinearHistoryReclaimRequiresLegacyGroupWhenReplayIsEnabled) {
    for (const bool has_legacy_group : {false, true}) {
        SCOPED_TRACE(has_legacy_group);
        auto config                        = test::makeSimpleHybridMhaCacheConfig(4, 16, 2, DataType::TYPE_FP16, 2);
        config.enable_linear_cache_reclaim = true;
        if (has_legacy_group) {
            auto groups = config.groups();
            auto layers = config.topology().layers();
            auto legacy = config.group("linear");
            legacy.tag  = "legacy_linear";
            legacy.spec = test::makeLinearSpec(
                legacy.tag, config.seq_size_per_block, config.dtype, /*local_head_num_kv=*/1, /*size_per_head=*/1);
            const auto layer_ids = config.layerIdsForGroup("linear");
            ASSERT_GT(layer_ids.size(), 1u);
            layers.at(static_cast<size_t>(layer_ids.back())).group_tags = {legacy.tag};
            groups.push_back(std::move(legacy));
            config.setTopology(std::move(groups), std::move(layers));
        }
        const auto replay_group = static_cast<int>(config.topology().groupIdForTag("linear"));
        config.linear_replay =
            LinearReplayPlan::create({replay_group}, 1, 4, {1, 1}, {1, 1}, false, DataType::TYPE_FP16, 1);
        prepareResourceWithCacheConfig(config, {1, 2, 3, 4}, false, RoleType::PDFUSION, {}, 1);

        EXPECT_EQ(stream_->streamCacheResource().canReclaimLinearHistory(1), has_legacy_group);
    }
}

TEST_F(StreamCacheResourceTest, testResourceContextReadsIgnoreRequestCacheSwitchesEnv) {
    {
        autil::EnvGuard env_guard("RTP_LLM_IGNORE_REQUEST_CACHE_SWITCHES", "0");
        ResourceContext resource_context;
        KVCacheConfig   kv_cache_config;
        resource_context.initCacheConfig(kv_cache_config);
        EXPECT_FALSE(resource_context.ignore_request_cache_switches);
    }
    {
        autil::EnvGuard env_guard("RTP_LLM_IGNORE_REQUEST_CACHE_SWITCHES", "1");
        ResourceContext resource_context;
        KVCacheConfig   kv_cache_config;
        resource_context.initCacheConfig(kv_cache_config);
        EXPECT_TRUE(resource_context.ignore_request_cache_switches);
    }
}

TEST_F(StreamCacheResourceTest, testWarmUpFakeInitUsesTaggedTopology) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 2048;
    RuntimeConfig runtime_config;

    auto generate_input             = std::make_shared<GenerateInput>();
    generate_input->input_ids       = torch::tensor(std::vector<int32_t>{1, 2, 3}, torch::kInt32);
    generate_input->generate_config = std::make_shared<GenerateConfig>();
    stream_ =
        std::make_shared<NormalGenerateStream>(generate_input, model_config, runtime_config, resource_context, nullptr);

    auto& resource = stream_->streamCacheResource();
    ASSERT_EQ(resource.kvCache().groupNums(), 1);
    EXPECT_EQ(resource.kvCache().cacheResource().soleGroupTagForLayer(0), "__warmup__");
    EXPECT_EQ(resource.curBlocksNum(), 0);

    stream_->fakeInitKVBlock(2);
    EXPECT_EQ(resource.kvCache().blocks(0, "__warmup__").size(), 2);
}

TEST_F(StreamCacheResourceTest, LinearReplayLeaseFollowsExecutorConfigAcrossRequestFlags) {
    auto config = test::makeSimpleHybridMhaCacheConfig(4, 16, 2, DataType::TYPE_FP16, 2);
    const auto linear_group = static_cast<int>(config.topology().groupIdForTag("linear"));
    config.linear_replay =
        LinearReplayPlan::create({linear_group}, 2, 4, {1, 1}, {1, 1}, false, DataType::TYPE_FP16, 1);
    prepareResourceWithCacheConfig(config, {1, 2, 3, 4, 5, 6}, false, RoleType::DECODE);

    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    stream_->setSeqLength(7);
    stream_->setIsContextStream(false);
    stream_->generate_input_->generate_config->force_disable_sp_run = true;

    ASSERT_TRUE(resource.incrKVBlock().ok());
    ASSERT_NE(resource.linearReplayLease(), nullptr);
    EXPECT_TRUE(stream_->prepareLinearReplayRound().ok());
}

TEST_F(StreamCacheResourceTest, CancelledReplayRoundRetainsLeaseUntilBookkeepingFinishes) {
    auto       config       = test::makeSimpleHybridMhaCacheConfig(4, 16, 2, DataType::TYPE_FP16, 2);
    const auto linear_group = static_cast<int>(config.topology().groupIdForTag("linear"));
    config.linear_replay =
        LinearReplayPlan::create({linear_group}, 1, 4, {1, 1}, {1, 1}, false, DataType::TYPE_FP16, 1);
    prepareResourceWithCacheConfig(config, {1, 2, 3, 4, 5, 6}, false, RoleType::DECODE);

    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    EXPECT_FALSE(stream_->prepareLinearReplayRound().ok());
    stream_->setSeqLength(7);
    stream_->setIsContextStream(false);
    ASSERT_TRUE(resource.incrKVBlock().ok());

    stream_->incPendingAsyncBookkeeping();
    auto pending_guard = std::shared_ptr<void>(
        nullptr, [stream = stream_](void*) { stream->decPendingAsyncBookkeepingAndMaybeRelease(); });
    // Reproduce an RPC cancellation after scheduling but before replay gather.
    std::thread cancel([stream = stream_] { stream->reportError(ErrorCode::CANCELLED, "cancel after admission"); });
    cancel.join();
    ASSERT_FALSE(stream_->isActive());
    auto round = stream_->prepareLinearReplayRound();
    ASSERT_TRUE(round.ok()) << round.status();
    ASSERT_NE(round->state_block_hold, nullptr);
    const auto slot                                 = round->lease->slot_id;
    auto       late_window                          = std::make_shared<GenerateStream::LinearReplayWindow>();
    late_window->lease                              = round->lease;
    std::weak_ptr<LinearReplayLease> previous_lease = round->lease;

    ASSERT_TRUE(stream_->prepareMtpCacheForNextStep());
    EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
    EXPECT_FALSE(resource.isResourceReleased());
    EXPECT_TRUE(stream_->isDeferredReleasePending());
    pending_guard.reset();
    EXPECT_TRUE(resource.isResourceReleased());
    EXPECT_FALSE(stream_->prepareLinearReplayRound().ok());
    stream_->publishLinearReplayWindow(late_window);
    EXPECT_EQ(resource.linear_replay_.window, nullptr);
    EXPECT_EQ(cache_manager_->acquireLinearReplaySlot(), nullptr);

    round            = absl::FailedPreconditionError("round ownership released");
    EXPECT_EQ(cache_manager_->acquireLinearReplaySlot(), nullptr);
    late_window.reset();
    EXPECT_TRUE(previous_lease.expired());
    auto replacement = cache_manager_->acquireLinearReplaySlot();
    ASSERT_NE(replacement, nullptr);
    EXPECT_EQ(replacement->slot_id, slot);
}

TEST_F(StreamCacheResourceTest, ReplayWindowRequiresTheCurrentRequestLease) {
    auto       config       = test::makeSimpleHybridMhaCacheConfig(4, 16, 2, DataType::TYPE_FP16, 2);
    const auto linear_group = static_cast<int>(config.topology().groupIdForTag("linear"));
    config.linear_replay =
        LinearReplayPlan::create({linear_group}, 2, 4, {1, 1}, {1, 1}, false, DataType::TYPE_FP16, 1);
    prepareResourceWithCacheConfig(config, {1, 2, 3, 4, 5, 6}, false, RoleType::DECODE);
    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    stream_->setSeqLength(7);
    stream_->setIsContextStream(false);
    ASSERT_TRUE(resource.incrKVBlock().ok());

    auto other = cache_manager_->acquireLinearReplaySlot();
    ASSERT_NE(other, nullptr);
    auto window   = std::make_shared<GenerateStream::LinearReplayWindow>();
    window->lease = other;
    stream_->publishLinearReplayWindow(window);
    EXPECT_EQ(resource.linear_replay_.window, nullptr);

    window->lease = resource.linearReplayLease();
    stream_->publishLinearReplayWindow(window);
    EXPECT_EQ(resource.linear_replay_.window, window);
    auto round = stream_->prepareLinearReplayRound();
    ASSERT_TRUE(round.ok()) << round.status();
    EXPECT_EQ(round->previous_window, window);
}

TEST_F(StreamCacheResourceTest, ReplayBankAdvancesOnlyWithPublishedWindows) {
    auto       config       = test::makeSimpleHybridMhaCacheConfig(4, 16, 2, DataType::TYPE_FP16, 2);
    const auto linear_group = static_cast<int>(config.topology().groupIdForTag("linear"));
    config.linear_replay = LinearReplayPlan::create({linear_group}, 1, 4, {1, 1}, {1, 1}, true, DataType::TYPE_FP16, 1);
    prepareResourceWithCacheConfig(config, {1, 2, 3, 4, 5, 6}, false, RoleType::DECODE);
    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    stream_->setSeqLength(7);
    stream_->setIsContextStream(false);
    ASSERT_TRUE(resource.incrKVBlock().ok());

    auto first = stream_->prepareLinearReplayRound();
    ASSERT_TRUE(first.ok()) << first.status();
    EXPECT_EQ(first->historyLogBank(), 0);
    auto unpublished = stream_->prepareLinearReplayRound();
    ASSERT_TRUE(unpublished.ok()) << unpublished.status();
    EXPECT_EQ(unpublished->historyLogBank(), 0);

    auto window               = std::make_shared<GenerateStream::LinearReplayWindow>();
    window->lease             = first->lease;
    window->produced_log_bank = 1 - first->historyLogBank();
    stream_->publishLinearReplayWindow(std::move(window));
    auto second = stream_->prepareLinearReplayRound();
    ASSERT_TRUE(second.ok()) << second.status();
    EXPECT_EQ(second->historyLogBank(), 1);
    auto next_window               = std::make_shared<GenerateStream::LinearReplayWindow>();
    next_window->lease             = second->lease;
    next_window->produced_log_bank = 1 - second->historyLogBank();
    stream_->publishLinearReplayWindow(std::move(next_window));

    // An in-flight round retains its immutable window after a later publication.
    EXPECT_EQ(second->historyLogBank(), 1);
    auto third = stream_->prepareLinearReplayRound();
    ASSERT_TRUE(third.ok()) << third.status();
    EXPECT_EQ(third->historyLogBank(), 0);
}

TEST_F(StreamCacheResourceTest, PendingReplayBookkeepingRetainsFutureDestinationPages) {
    auto       config       = test::makeSimpleHybridMhaCacheConfig(4, 16, 2, DataType::TYPE_FP16, 2);
    const auto linear_group = static_cast<int>(config.topology().groupIdForTag("linear"));
    config.linear_replay =
        LinearReplayPlan::create({linear_group}, 2, 4, {1, 1}, {1, 1}, false, DataType::TYPE_FP16, 1);
    prepareResourceWithCacheConfig(config, {1, 2, 3, 4, 5, 6}, false, RoleType::DECODE);

    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    stream_->setSeqLength(7);
    stream_->setIsContextStream(false);
    ASSERT_TRUE(resource.incrKVBlock().ok());
    ASSERT_TRUE(resource.incrKVBlock(/*seq_len_override=*/9, /*preserve_inflight=*/true).ok());
    const auto&  group            = cache_manager_->cacheConfig().group("linear");
    const auto&  blocks           = resource.kvCache().blocks(0, group.tag);
    const size_t host_destination = 6 / group.seqSizePerBlock();
    ASSERT_GT(blocks.size(), host_destination + 1);
    ASSERT_FALSE(isNullBlockIdx(blocks[host_destination]));
    ASSERT_FALSE(isNullBlockIdx(blocks[host_destination + 1]));
    const auto& pool = cache_manager_->coordinator_manager_->groupBlockPools().at(static_cast<size_t>(linear_group));

    auto exact = resource.holdLinearReplayBlocks();
    EXPECT_TRUE(exact->contains(pool.get(), blocks[host_destination]));
    EXPECT_FALSE(exact->contains(pool.get(), blocks[host_destination + 1]));
    stream_->incPendingAsyncBookkeeping();
    auto pending = resource.holdLinearReplayBlocks();
    stream_->decPendingAsyncBookkeepingAndMaybeRelease();
    EXPECT_TRUE(pending->contains(pool.get(), blocks[host_destination]));
    EXPECT_TRUE(pending->contains(pool.get(), blocks[host_destination + 1]));
}

TEST_F(StreamCacheResourceTest, InflightReplayReservationPrunesAtCommittedSnapshot) {
    auto              config   = test::makeSimpleHybridMhaCacheConfig(4, 32, 2, DataType::TYPE_FP16, 2);
    const std::string tag      = "linear";
    const int         group_id = static_cast<int>(config.topology().groupIdForTag(tag));
    ASSERT_EQ(config.topology().group(tag).policy.group_type, CacheGroupType::LINEAR);
    config.linear_replay = LinearReplayPlan::create({group_id}, 2, 4, {1, 1}, {1, 1}, false, DataType::TYPE_FP16, 1);
    prepareResourceWithCacheConfig(config, {1, 2, 3, 4, 5, 6}, false, RoleType::DECODE);

    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    stream_->setSeqLength(7);
    stream_->setIsContextStream(false);
    ASSERT_TRUE(resource.incrKVBlock().ok());
    const auto lease    = resource.linearReplayLease();
    const auto original = resource.kvCache().blocks(0, tag);
    ASSERT_EQ(original.size(), 4u);

    // Keep the old destination alive as an in-flight consumer would. Growing
    // capacity must neither COW nor prune the committed tail or future pages.
    auto hold = resource.holdLinearReplayBlocks();
    ASSERT_NE(hold, nullptr);
    ASSERT_TRUE(resource.incrKVBlock(/*seq_len_override=*/15, /*preserve_inflight=*/true).ok());
    EXPECT_EQ(resource.linearReplayLease(), lease);
    const auto reserved = resource.kvCache().blocks(0, tag);
    ASSERT_EQ(reserved.size(), 8u);
    for (size_t position = 0; position < original.size(); ++position) {
        EXPECT_EQ(reserved[position], original[position]);
    }
    for (size_t position = original.size(); position < reserved.size(); ++position) {
        EXPECT_FALSE(isNullBlockIdx(reserved[position]));
    }

    // A later allocation sees the commit at token 9, but reserves through 17.
    // Its GC frontier follows the host snapshot rather than the new table end.
    stream_->setSeqLength(9);
    ASSERT_TRUE(resource.incrKVBlock(/*seq_len_override=*/17, /*preserve_inflight=*/true).ok());
    const auto partial = resource.kvCache().blocks(0, tag);
    ASSERT_EQ(partial.size(), 9u);
    for (size_t position = 0; position < 3; ++position) {
        EXPECT_TRUE(isNullBlockIdx(partial[position]));
    }
    for (size_t position = 3; position < reserved.size(); ++position) {
        EXPECT_EQ(partial[position], reserved[position]);
    }
    EXPECT_FALSE(isNullBlockIdx(partial[8]));
    EXPECT_EQ(resource.kvCache().cacheResource().linearReplayActiveBegin(tag, partial.size()), 3u);

    stream_->setSeqLength(15);
    EXPECT_EQ(resource.kvCache().blocks(0, tag), partial) << "host commit alone does not prune";
    ASSERT_TRUE(resource.incrKVBlock(/*seq_len_override=*/23, /*preserve_inflight=*/true).ok());
    const auto& finished = resource.kvCache().blocks(0, tag);
    ASSERT_EQ(finished.size(), 12u);
    for (size_t position = 0; position < 6; ++position) {
        EXPECT_TRUE(isNullBlockIdx(finished[position]));
    }
    EXPECT_EQ(finished[6], reserved[6]);
    EXPECT_EQ(finished[7], reserved[7]);
    for (size_t position = 8; position < finished.size(); ++position) {
        EXPECT_FALSE(isNullBlockIdx(finished[position]));
    }
}

TEST_F(StreamCacheResourceTest, SwapLinearBlocksUsesPolicyAndTagAfterGroupReordering) {
    for (const bool reversed : {false, true}) {
        auto            config = test::makeSimpleHybridMhaCacheConfig(4, 9, 2, DataType::TYPE_FP16, 2);
        ResourceContext context;
        context.cache_manager = std::make_shared<KVCacheManager>(config);
        StreamCacheResource resource(nullptr, context, /*need_release_resource=*/false);
        resource.init(1);
        if (reversed) {
            auto groups = config.topology().groups();
            std::reverse(groups.begin(), groups.end());
            config.setTopology(std::move(groups), config.topology().layers());
        }
        auto& batch = resource.kvCacheMutable();
        // Only the resource order changes; the manager keeps its original topology.
        batch.initGroups(config.topologyPtr());
        for (const auto& group : config.topology().groups()) {
            batch.mutableBlockIds(0, group.tag).assign({2, 5});
        }
        resource.swapLinearBlocks(0, 0, 1);
        for (const auto& group : config.topology().groups()) {
            EXPECT_EQ(batch.blocks(0, group.tag),
                      group.policy.group_type == CacheGroupType::LINEAR ? (BlockIndicesType{5, 2}) :
                                                                          (BlockIndicesType{2, 5}));
        }
    }
}

TEST_F(StreamCacheResourceTest, PrefillIncrementAfterHostLoadPreservesLinearReuseState) {
    for (const int tail_blocks : {2, 8}) {
        SCOPED_TRACE(tail_blocks);
        // Full-checkpoint materialization window (pre-#1574 linear_step=1).
        auto config                    = test::makeSimpleHybridMhaCacheConfig(4, 16, 2, DataType::TYPE_FP16, 2);
        config.reuse_cache_tail_blocks = tail_blocks;
        KVCacheConfig tiered_config;
        tiered_config.enable_device_cache  = true;
        tiered_config.enable_memory_cache  = true;
        tiered_config.memory_cache_size_mb = 1;
        prepareResourceWithCacheConfig(config, {1, 2, 3, 4, 5, 6, 7, 8, 9}, true, RoleType::PDFUSION, tiered_config);
        auto& resource                                         = stream_->streamCacheResource();
        resource.resource_context_.enable_device_cache         = false;
        resource.resource_context_.enable_memory_cache         = true;
        stream_->generate_input_->generate_config->reuse_cache = true;
        initCacheKeys(resource.batch_kv_cache_resource_, stream_->completeTokenIdsPtr(), 2);
        const auto&                                cache = cache_manager_->block_tree_cache_;
        std::vector<std::vector<GroupSetResource>> slots(1, std::vector<GroupSetResource>(cache->groupSets().size()));
        for (const auto& group : cache->groupSets()) {
            const auto host_block = group->allocateSingleBlock(Tier::HOST, BlockTreeRefType::CACHE);
            ASSERT_FALSE(isNullBlockIdx(host_block));
            BlockIndicesType device_blocks;
            for (const auto& pool : group->devicePools()) {
                const auto allocated = pool->malloc(1);
                ASSERT_TRUE(allocated.has_value());
                pool->incRef(*allocated);
                device_blocks.push_back(allocated->front());
            }
            ASSERT_TRUE(cache
                            ->executeTransfer(TransferTask(
                                {TransferDescriptor::deviceToHost(group->groupSetId(), device_blocks, host_block)},
                                std::chrono::seconds(30)))
                            .ok());
            for (size_t member = 0; member < device_blocks.size(); ++member) {
                group->devicePools()[member]->decRef(device_blocks[member]);
            }
            slots[0][group->groupSetId()].host_block = host_block;
        }
        ASSERT_EQ(cache->tree()
                      ->insertNode({resource.batch_kv_cache_resource_->cacheKeys(0).front()}, slots, false, false)
                      .accepted_resource_count,
                  cache->groupSets().size());
        for (const auto& group : cache->groupSets()) {
            group->unreferenceBlocks(Tier::HOST, {slots[0][group->groupSetId()].host_block}, BlockTreeRefType::CACHE);
        }

        ASSERT_TRUE(resource.initKVBlock().ok());
        ASSERT_NE(resource.allocator_load_context_, nullptr);
        resource.allocator_load_context_->waitDone();
        ASSERT_TRUE(resource.loadCacheDone());
        ASSERT_EQ(stream_->reuseLength(), 2);
        ASSERT_TRUE(stream_->isContextStream());
        ASSERT_FALSE(stream_->chunkedPrefillEnabled());
        const auto before = resource.kvCache().blocks(0, "linear");
        ASSERT_EQ(before.size(), 5u);
        ASSERT_GT(before[0], 0);
        ASSERT_TRUE(resource.incrKVBlock().ok());
        EXPECT_EQ(resource.kvCache().blocks(0, "linear"), before);
        EXPECT_EQ(resource.kvCache().cacheResource(0).kernelBlocks("linear"), before);

        stream_->setIsContextStream(false);
        ASSERT_TRUE(resource.incrKVBlock().ok());
        EXPECT_TRUE(isNullBlockIdx(resource.kvCache().blocks(0, "linear")[0]));
        resource.releaseResource();
    }
}

TEST_F(StreamCacheResourceTest, BeamForkCapturesWrittenKvLengthBeforeNextDecode) {
    auto cache     = test::makeSimpleMhaCacheConfig(1, 96, 16, DataType::TYPE_FP16, 2, 8);
    cache_manager_ = std::make_shared<KVCacheManager>(cache);
    ASSERT_TRUE(cache_manager_->init());
    ResourceContext resources;
    resources.cache_manager = cache_manager_;
    resources.reuse_cache   = false;
    ModelConfig model;
    model.max_seq_len = 1024;
    model.vocab_size = model.input_vocab_size  = 32;
    model.num_layers                           = 1;
    model.attn_config.tokens_per_block         = 16;
    auto query                                 = std::make_shared<GenerateInput>();
    query->input_ids                           = torch::ones({500}, torch::kInt32);
    query->generate_config                     = std::make_shared<GenerateConfig>();
    query->generate_config->variable_num_beams = {2, 4, 4};
    query->generate_config->max_new_tokens     = 20;
    auto stream = std::make_shared<NormalGenerateStream>(query, model, RuntimeConfig{}, resources, nullptr);
    ASSERT_FALSE(stream->hasError());
    stream->generate_status_->status = StreamState::RUNNING;
    ASSERT_TRUE(stream->initKVBlock().ok());
    auto&      resource      = stream->streamCacheResource();
    const auto original_tail = resource.kvCache().blocks(0, "default").back();

    // updateOutput has appended the first selected token. Its KV is not written
    // yet: a 501-token sequence owns exactly 500 cached tokens at this point.
    stream->setSeqLength(501);
    ASSERT_EQ(stream->seqLength() - 1, 500);
    ASSERT_EQ(stream->currentBatchSize(), 2);
    ASSERT_TRUE(stream->updateKvCacheBlocks(torch::tensor({0, 0}, torch::kInt32)));
    ASSERT_EQ(resource.getKVBlockUpdateMapping().size(), 1);
    EXPECT_EQ(resource.getKVBlockUpdateMapping()[0].src, original_tail);
    EXPECT_EQ(resource.getKVBlockUpdateMapping()[0].valid_tokens, 4);
    const auto parent0 = resource.kvCache().blocks(0, "default").back();
    const auto parent1 = resource.kvCache().blocks(1, "default").back();

    // Decode writes token 500, sampling appends token 501, then forks parents in
    // a different order. Each copy remains bound to its source's five live tokens.
    stream->setSeqLength(502);
    ASSERT_EQ(stream->seqLength() - 1, 501);
    ASSERT_EQ(stream->currentBatchSize(), 4);
    ASSERT_TRUE(stream->updateKvCacheBlocks(torch::tensor({1, 0, 1, 0}, torch::kInt32)));
    const auto& copies = resource.getKVBlockUpdateMapping();
    ASSERT_EQ(copies.size(), 2);
    EXPECT_EQ(copies[0].src, parent1);
    EXPECT_EQ(copies[1].src, parent0);
    EXPECT_EQ(copies[0].valid_tokens, 5);
    EXPECT_EQ(copies[1].valid_tokens, 5);
    EXPECT_EQ(copies[0].dst, resource.kvCache().blocks(0, "default").back());
    EXPECT_EQ(copies[1].dst, resource.kvCache().blocks(1, "default").back());
    auto frozen = copies;

    // At an exact page boundary the historical last page stays shared. The next
    // writable page is allocated separately; do not encode "zero live" as a copy.
    stream->setSeqLength(513);
    ASSERT_EQ(stream->seqLength() - 1, 512);
    ASSERT_TRUE(stream->updateKvCacheBlocks(torch::tensor({0, 0, 1, 1}, torch::kInt32)));
    EXPECT_TRUE(resource.getKVBlockUpdateMapping().empty());
    EXPECT_EQ(frozen[0].valid_tokens, 5);
    EXPECT_EQ(frozen[1].valid_tokens, 5);
}

TEST_F(StreamCacheResourceTest, SpeculativeLinearSwapSkipsReplayGroupsAcrossCheckpointBoundary) {
    auto config = test::makeSimpleHybridMhaCacheConfig(4, 9, 2, DataType::TYPE_FP16, 2);
    auto groups = config.topology().groups();
    const auto layers = config.topology().layers();
    for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
        auto& group = groups[group_id];
        if (group.policy.group_type == CacheGroupType::LINEAR) {
            auto spec = group.spec->clone();
            spec->seq_size_per_block = 32768;
            group.spec = std::move(spec);
            config.linear_replay.group_ids.push_back(static_cast<int>(group_id));
        }
    }
    ASSERT_EQ(config.linear_replay.group_ids.size(), 1);
    config.setTopology(std::move(groups), layers);
    ResourceContext context;
    context.cache_manager = std::make_shared<KVCacheManager>(config);
    StreamCacheResource resource(nullptr, context, /*need_release_resource=*/false);
    resource.init(1);
    auto& batch = resource.kvCacheMutable();
    for (const auto& group : config.topology().groups()) {
        batch.mutableBlockIds(0, group.tag).assign({0, 1, 2, 3, 4});
    }

    // Replay groups publish accepted state separately and skip legacy swaps.
    resource.swapLinearBlocks(0, 2, 3);
    for (const auto& group : config.topology().groups()) {
        EXPECT_EQ(batch.blocks(0, group.tag), (BlockIndicesType{0, 1, 2, 3, 4}));
    }
}

TEST_F(StreamCacheResourceTest, testAllocateResource) {
    for (const bool with_backend : {false, true}) {
        for (const bool ignore_request_switches : {false, true}) {
            for (const bool request_reuse : {false, true}) {
                for (const auto status : {StreamState::RUNNING, StreamState::FINISHED}) {
                    SCOPED_TRACE("backend=" + std::to_string(with_backend) + " ignore="
                                 + std::to_string(ignore_request_switches) + " reuse=" + std::to_string(request_reuse)
                                 + " status=" + StreamStateToString(status));
                    std::shared_ptr<StreamReadStorageBackend> backend;
                    if (with_backend) {
                        backend = prepareStorageBackendResource(/*block_matches=*/false);
                    } else {
                        prepareResource(/*reuse_cache=*/true);
                    }

                    auto& resource = stream_->streamCacheResource();

                    auto& request               = *stream_->generate_input_->generate_config;
                    request.enable_remote_cache = false;
                    // Allocate fresh blocks so the fake backend's match result does not seed the test.
                    resource.resource_context_.reuse_cache = false;
                    ASSERT_TRUE(resource.initKVBlock().ok());
                    ASSERT_EQ(cache_manager_->freeBlocksNum(), 5);
                    ASSERT_EQ(resource.curBlocksNum(), 3);
                    auto& blocks = resource.kvCacheMutable();
                    CHECK_BLOCK(blocks, 2, 3);

                    stream_->setSeqLength(7);
                    stream_->setIsContextStream(false);
                    ASSERT_TRUE(resource.incrKVBlock().ok());
                    ASSERT_EQ(cache_manager_->freeBlocksNum(), 3);

                    CHECK_BLOCK(blocks, 2, 4);

                    resource.resource_context_.reuse_cache                   = true;
                    resource.resource_context_.ignore_request_cache_switches = ignore_request_switches;
                    request.reuse_cache                                      = request_reuse;
                    stream_->generate_status_->status                        = status;
                    stream_->releaseResource();
                    if (backend) {
                        backend->shutdown();
                    }
                    const bool stored = status == StreamState::FINISHED && (request_reuse || ignore_request_switches);
                    EXPECT_EQ(cache_manager_->freeBlocksNum(), stored ? 5 : 8);
                    if (backend) {
                        EXPECT_EQ(backend->writeCalls(), stored ? 1u : 0u);
                        EXPECT_EQ(backend->writtenKeys(), stored ? 3u : 0u);
                    }

                    CHECK_BLOCK(blocks, 2, 0);
                }
            }
        }
    }
}

// TEST_F(StreamCacheResourceTest, testFallbackWithFastGen) {
//     prepareResource();
//     ASSERT_EQ(cache_manager_->freeBlocksNum(), 8);
//     auto& resource            = stream_->streamCacheResource();
//     stream_->enable_fast_gen_ = true;

//     // first chunk: 分块场景下 current_chunk_len 会被设置为 >0
//     ASSERT_TRUE(resource.initKVBlock().ok());
//     ASSERT_EQ(cache_manager_->freeBlocksNum(), 6);
//     ASSERT_GT(stream_->currentChunkLen(), 0);

//     int old_max_blocks = resource.maxBlockSize();
//     int released       = resource.tryReleaseKVBlock(old_max_blocks);
//     stream_->setPaused();

//     ASSERT_EQ(released, old_max_blocks);
//     ASSERT_EQ(cache_manager_->freeBlocksNum(), 8);
//     // fast_gen 模式下，fallback 之后 chunk 长度会被重置为 0
//     ASSERT_EQ(stream_->currentChunkLen(), 0);
// }

// TEST_F(StreamCacheResourceTest, testReleaseSequenceKVCache) {
//     prepareResource();
//     auto& resource = stream_->streamCacheResource();

//     ASSERT_TRUE(resource.initKVBlock().ok());
//     ASSERT_EQ(cache_manager_->freeBlocksNum(), 5);
//     ASSERT_EQ(resource.maxBlockSize(), 3);

//     stream_->setSeqLength(7);
//     stream_->setIsContextStream(false);
//     ASSERT_TRUE(resource.incrKVBlock().ok());
//     ASSERT_EQ(cache_manager_->freeBlocksNum(), 3);
//     ASSERT_EQ(resource.maxBlockSize(), 4);

//     auto status = resource.releaseSequenceKVCache(7, 7);
//     ASSERT_TRUE(status.ok());
//     ASSERT_EQ(cache_manager_->freeBlocksNum(), 8);
// }

// TEST_F(StreamCacheResourceTest, testQueryLevelReuseCacheControl) {
//     // Test query-level reuse_cache control when engine-level is enabled
//     prepareResource(true);  // Enable engine-level reuse_cache
//     auto& resource = stream_->streamCacheResource();

//     // Test with query-level reuse_cache = true
//     stream_->generate_input_->generate_config->reuse_cache = true;
//     ASSERT_TRUE(resource.initKVBlock().ok());
//     ASSERT_EQ(cache_manager_->freeBlocksNum(), 5);
//     ASSERT_EQ(resource.maxBlockSize(), 3);

//     // Test with query-level reuse_cache = false
//     stream_->releaseResource();
//     // Re-initialize batch resource after release
//     resource.init(stream_->currentBatchSize());
//     size_t baseline_free_blocks                            = cache_manager_->freeBlocksNum();
//     stream_->generate_input_->generate_config->reuse_cache = false;
//     ASSERT_TRUE(resource.initKVBlock().ok());
//     ASSERT_EQ(cache_manager_->freeBlocksNum(),
//               baseline_free_blocks >= 3 ? baseline_free_blocks - 3 : baseline_free_blocks);
//     ASSERT_EQ(resource.maxBlockSize(), 3);

//     stream_->releaseResource();
// }

// TEST_F(StreamCacheResourceTest, testQueryLevelReuseCacheMasterSwitch) {
//     // Test that query-level reuse_cache is ignored when engine-level is disabled
//     prepareResource(false);  // Disable engine-level reuse_cache
//     auto& resource = stream_->streamCacheResource();

//     // Test with query-level reuse_cache = true, but should be ignored
//     stream_->generate_input_->generate_config->reuse_cache = true;
//     ASSERT_TRUE(resource.initKVBlock().ok());
//     ASSERT_EQ(cache_manager_->freeBlocksNum(), 5);
//     ASSERT_EQ(resource.maxBlockSize(), 3);

//     // Test with query-level reuse_cache = false, should also be ignored
//     stream_->releaseResource();
//     // Re-initialize batch resource after release
//     resource.init(stream_->currentBatchSize());
//     stream_->generate_input_->generate_config->reuse_cache = false;
//     ASSERT_TRUE(resource.initKVBlock().ok());
//     ASSERT_EQ(cache_manager_->freeBlocksNum(), 5);
//     ASSERT_EQ(resource.maxBlockSize(), 3);

//     stream_->releaseResource();
// }

TEST_F(StreamCacheResourceTest, testStreamCacheResourceReuseCacheMethod) {
    // engine=true, query=true -> true
    prepareResource(true);
    auto& resource                                         = stream_->streamCacheResource();
    stream_->generate_input_->generate_config->reuse_cache = true;
    ASSERT_TRUE(resource.reuseCache());

    // prefill-only makes reuse ineffective without mutating the requested setting
    stream_->generate_input_->generate_config->max_new_tokens = 0;
    ASSERT_TRUE(stream_->generate_input_->generate_config->reuse_cache);
    ASSERT_FALSE(resource.reuseCache());
    stream_->generate_input_->generate_config->max_new_tokens = 1;
    ASSERT_TRUE(resource.reuseCache());

    // engine=true, query=false -> false
    stream_->generate_input_->generate_config->reuse_cache = false;
    ASSERT_FALSE(resource.reuseCache());

    // engine=false, query=true -> false
    resource.resource_context_.reuse_cache                 = false;
    stream_->generate_input_->generate_config->reuse_cache = true;
    ASSERT_FALSE(resource.reuseCache());

    // engine=false, query=false -> false
    stream_->generate_input_->generate_config->reuse_cache = false;
    ASSERT_FALSE(resource.reuseCache());
}

TEST_F(StreamCacheResourceTest, RequestWritebackIsIntersectedWithDeploymentCapability) {
    for (const bool deployment_enabled : {false, true}) {
        for (const int request_mode : {-1, 0, 1}) {
            SCOPED_TRACE("deployment=" + std::to_string(deployment_enabled)
                         + " request_mode=" + std::to_string(request_mode));
            const std::optional<bool> request_enabled =
                request_mode < 0 ? std::nullopt : std::optional<bool>(request_mode == 1);
            EXPECT_EQ(StreamCacheResource::resolveWritebackEnabled(deployment_enabled, request_enabled),
                      deployment_enabled && request_mode != 0);
        }
    }
}

TEST_F(StreamCacheResourceTest, testPrefillOnlyDisablesPrefixAndDeviceCacheReuseForAllocation) {
    for (const bool ignore_request_switches : {false, true}) {
        for (const int chunk_size : {0, 4}) {
            SCOPED_TRACE(testing::Message() << "ignore_request_switches=" << ignore_request_switches
                                           << ", chunk_size=" << chunk_size);
            prepareResource(/*reuse_cache=*/true);
            auto& resource = stream_->streamCacheResource();
            stream_->setChunkSize(chunk_size);

            stream_->generateConfig()->max_new_tokens                = 0;
            stream_->generateConfig()->num_return_sequences          = 1;
            stream_->generateConfig()->reuse_cache                   = true;
            resource.resource_context_.ignore_request_cache_switches = ignore_request_switches;
            resource.resource_context_.enable_device_cache           = true;
            resource.resource_context_.enable_memory_cache           = true;
            resource.resource_context_.enable_disk_cache             = true;
            resource.resource_context_.enable_remote_cache           = true;

            const auto real_allocator = cache_manager_->coordinator_manager_;
            auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
            cache_manager_->coordinator_manager_ = allocator;
            EXPECT_CALL(*allocator, initMallocForCommonLen(testing::_))
                .WillOnce(testing::Invoke([real_allocator](const MallocInfo& info) {
                    EXPECT_FALSE(info.reuse_cache);
                    EXPECT_FALSE(info.enable_cache_lookup);
                    return real_allocator->initMallocForCommonLen(info);
                }));
            EXPECT_CALL(*allocator, incrMalloc(testing::_))
                .Times(2)
                .WillRepeatedly(testing::Invoke([real_allocator](const MallocInfo& info) {
                    EXPECT_FALSE(info.reuse_cache);
                    EXPECT_FALSE(info.enable_cache_lookup);
                    return real_allocator->incrMalloc(info);
                }));

            const auto init_status = resource.initKVBlock();
            EXPECT_TRUE(init_status.ok()) << init_status;
            EXPECT_GT(resource.curBlocksNum(), 0);
            EXPECT_TRUE(resource.incrKVBlock().ok());
            EXPECT_FALSE(resource.asyncLoadCache());
            EXPECT_TRUE(resource.waitForAllocatorLoad().ok());
            EXPECT_EQ(resource.allocator_load_context_, nullptr);
            EXPECT_EQ(stream_->reuseLength(), 0);
            EXPECT_EQ(resource.insertTarget(), Tier::NONE);
            EXPECT_TRUE(stream_->generateConfig()->reuse_cache);
            cache_manager_->coordinator_manager_ = real_allocator;
            stream_->releaseResource();
            EXPECT_EQ(cache_manager_->freeBlocksNum(), 8u);
        }
    }
}

TEST_F(StreamCacheResourceTest, ReviewRegressionPrefillPublishesBeforeReplayPruning) {
    for (const bool speculative : {false, true}) {
        for (const int length : {5, 6}) {
            auto       config       = test::makeSimpleHybridMhaCacheConfig(4, 32, 2, DataType::TYPE_FP16, 2);
            const auto linear_group = static_cast<int>(config.topology().groupIdForTag("linear"));
            config.linear_replay =
                LinearReplayPlan::create({linear_group}, 2, 4, {1, 1}, {1, 1}, false, DataType::TYPE_FP16, 1);
            prepareResourceWithCacheConfig(config, {1, 2, 3, 4, 5, 6}, true, RoleType::PDFUSION);
            ModelConfig model;
            model.max_seq_len                  = 128;
            model.vocab_size                   = 1000;
            model.special_tokens.eos_token_id  = 999;
            model.attn_config.tokens_per_block = 2;
            const auto context                 = stream_->resourceContext();
            const auto make_stream             = [&](const std::vector<int>& tokens) {
                auto input             = std::make_shared<GenerateInput>();
                input->input_ids       = torch::tensor(tokens, torch::kInt32);
                input->generate_config = std::make_shared<GenerateConfig>();
                auto result = std::make_shared<NormalGenerateStream>(input, model, RuntimeConfig{}, context, nullptr);
                result->generate_status_->status = StreamState::RUNNING;
                return result;
            };
            std::vector<int> prompt{1, 2, 3, 4, 5, 6};
            prompt.resize(length);
            auto first = make_stream(prompt);
            ASSERT_TRUE(first->streamCacheResource().initKVBlock().ok());
            if (speculative) {
                auto buffer          = std::make_shared<SpeculativeExecutorStreamOutput>();
                buffer->propose_step = 0;
                buffer->tokens       = torch::zeros({1, 2}, torch::kInt32);
                first->setSPOutputBuffer(buffer);
            }
            const auto update_stream = [&](int token) {
                if (speculative) {
                    first->specUpdate(StreamSpecUpdateInfo{torch::tensor({{token}}, torch::kInt32), 1, {}, {}, {}});
                } else {
                    first->update(StreamUpdateInfo{torch::tensor({{token}}, torch::kInt32), 1});
                }
            };
            update_stream(7);
            ASSERT_FALSE(first->isContextStream());
            ASSERT_TRUE(first->streamCacheResource().incrKVBlock().ok());
            for (int token : {8, 9, 10}) {
                update_stream(token);
                ASSERT_TRUE(first->streamCacheResource().incrKVBlock().ok());
            }
            EXPECT_TRUE(isNullBlockIdx(first->kvCache().blocks(0, "linear")[length / 2 - 1]));
            prompt.push_back(42);
            auto next = make_stream(prompt);
            ASSERT_TRUE(next->streamCacheResource().initKVBlock().ok());
            EXPECT_EQ(next->reuseLength(), length / 2 * 2);
        }
    }
}

TEST_F(StreamCacheResourceTest, testLateChunkEnableKeepsFullPromptLinearMapping) {
    prepareHybridResource(/*reuse_cache=*/false);
    auto& resource = stream_->streamCacheResource();
    ASSERT_FALSE(stream_->chunkedPrefillEnabled());
    ASSERT_TRUE(resource.initKVBlock().ok());
    const auto ordinary = resource.kvCache().kernelBlocks(0, "linear");
    ASSERT_EQ(ordinary.size(), 3u);
    EXPECT_EQ(ordinary[0], NULL_BLOCK_IDX);
    EXPECT_EQ(ordinary[1], NULL_BLOCK_IDX);
    ASSERT_GT(ordinary[2], 0);

    // Scheduling can enable chunking after allocation for a prompt that fits in one round.
    stream_->setChunkSize(stream_->seqLength());
    ASSERT_TRUE(stream_->useChunkWindow());
    ASSERT_EQ(stream_->prefixLength(), 0);
    ASSERT_FALSE(stream_->isMiddleChunk());
    auto table = ordinary;
    EXPECT_FALSE(resource.copyChunkKernelBlocks(0, "linear", table.data()));
    EXPECT_EQ(table, ordinary);
    EXPECT_EQ(resource.kvCache().kernelBlocks(0, "linear"), ordinary);
}

TEST_F(StreamCacheResourceTest, testReuseCacheIgnoresPerRequestSwitchWhenConfigured) {
    prepareResource(true);
    auto& resource                                           = stream_->streamCacheResource();
    resource.resource_context_.ignore_request_cache_switches = true;

    stream_->generate_input_->generate_config->reuse_cache = false;
    ASSERT_TRUE(resource.reuseCache());

    resource.resource_context_.reuse_cache = false;
    ASSERT_FALSE(resource.reuseCache());
}

TEST_F(StreamCacheResourceTest, testCacheLookupIgnoresPerRequestTierSwitches) {
    prepareResource(true);
    auto& resource   = stream_->streamCacheResource();
    auto& request    = *stream_->generate_input_->generate_config;
    auto& deployment = resource.resource_context_;

    request.reuse_cache         = true;
    request.enable_device_cache = false;
    request.enable_memory_cache = false;
    request.enable_disk_cache   = false;
    request.enable_remote_cache = false;

    for (const bool device_on : {false, true}) {
        for (const bool host_on : {false, true}) {
            for (const bool disk_on : {false, true}) {
                for (const bool remote_on : {false, true}) {
                    SCOPED_TRACE("L1=" + std::to_string(device_on) + " L2=" + std::to_string(host_on)
                                 + " L3=" + std::to_string(disk_on) + " remote=" + std::to_string(remote_on));
                    deployment.enable_device_cache = device_on;
                    deployment.enable_memory_cache = host_on;
                    deployment.enable_disk_cache   = disk_on;
                    deployment.enable_remote_cache = remote_on;
                    EXPECT_EQ(resource.enableCacheLookup(), device_on || host_on || disk_on || remote_on);
                }
            }
        }
    }

    deployment.enable_device_cache = true;
    request.reuse_cache            = false;
    EXPECT_FALSE(resource.enableCacheLookup());

    deployment.ignore_request_cache_switches = true;
    EXPECT_TRUE(resource.enableCacheLookup());
}

TEST_F(StreamCacheResourceTest, testInsertTargetUsesDeploymentLocalTiers) {
    prepareResource(true);
    auto& resource   = stream_->streamCacheResource();
    auto& request    = *stream_->generate_input_->generate_config;
    auto& deployment = resource.resource_context_;

    struct DeploymentCase {
        bool device;
        bool host;
        bool disk;
        Tier target;
    };
    const DeploymentCase cases[] = {{false, false, false, Tier::NONE},
                                    {false, false, true, Tier::NONE},
                                    {false, true, false, Tier::NONE},
                                    {false, true, true, Tier::NONE},
                                    {true, false, false, Tier::DEVICE},
                                    {true, false, true, Tier::DEVICE},
                                    {true, true, false, Tier::DEVICE},
                                    {true, true, true, Tier::DEVICE}};
    deployment.reuse_cache       = true;
    for (const bool remote_on : {false, true}) {
        deployment.enable_remote_cache = remote_on;
        SCOPED_TRACE(remote_on);
        for (const auto& test_case : cases) {
            deployment.enable_device_cache = test_case.device;
            deployment.enable_memory_cache = test_case.host;
            deployment.enable_disk_cache   = test_case.disk;
            for (unsigned request_mask = 0; request_mask < 16; ++request_mask) {
                request.enable_device_cache = (request_mask & 1) != 0;
                request.enable_memory_cache = (request_mask & 2) != 0;
                request.enable_disk_cache   = (request_mask & 4) != 0;
                request.enable_remote_cache = (request_mask & 8) != 0;
                for (const bool ignore_request_switches : {false, true}) {
                    SCOPED_TRACE("request_mask=" + std::to_string(request_mask)
                                 + " ignore=" + std::to_string(ignore_request_switches)
                                 + " target=" + std::to_string(static_cast<int>(test_case.target)));
                    deployment.ignore_request_cache_switches = ignore_request_switches;
                    request.reuse_cache                      = true;
                    EXPECT_EQ(resource.insertTarget(), test_case.target);
                    EXPECT_EQ(resource.enableDeviceCache(), test_case.device);
                    EXPECT_EQ(resource.enableMemoryCache(), test_case.host);
                    EXPECT_EQ(resource.enableDiskCache(), test_case.disk);

                    request.reuse_cache = false;
                    EXPECT_EQ(resource.insertTarget(), ignore_request_switches ? test_case.target : Tier::NONE);
                }
            }
        }
    }
}

TEST_F(StreamCacheResourceTest, testInsertTargetPreservesReuseCacheOverride) {
    prepareResource(true);
    auto& resource   = stream_->streamCacheResource();
    auto& request    = *stream_->generate_input_->generate_config;
    auto& deployment = resource.resource_context_;

    deployment.ignore_request_cache_switches = true;
    request.reuse_cache                      = false;
    request.enable_device_cache              = false;
    request.enable_memory_cache              = false;
    request.enable_disk_cache                = false;
    deployment.enable_device_cache           = true;
    deployment.enable_memory_cache           = true;
    deployment.enable_disk_cache             = true;
    EXPECT_EQ(resource.insertTarget(), Tier::DEVICE);

    deployment.enable_device_cache = false;
    EXPECT_EQ(resource.insertTarget(), Tier::NONE);

    deployment.enable_memory_cache = false;
    EXPECT_EQ(resource.insertTarget(), Tier::NONE);

    deployment.enable_disk_cache   = false;
    deployment.enable_remote_cache = true;
    EXPECT_EQ(resource.insertTarget(), Tier::NONE);

    deployment.enable_remote_cache = false;
    EXPECT_EQ(resource.insertTarget(), Tier::NONE);
}

TEST_F(StreamCacheResourceTest, testDecodeInitKVBlock_DisablesDeviceCacheOnlyForFirstMalloc) {
    auto cache_config                                     = test::makeSimpleHybridMhaCacheConfig(/*layer_num=*/4,
                                                             /*block_num=*/9,
                                                             /*tokens_per_block=*/2,
                                                             rtp_llm::DataType::TYPE_FP16,
                                                             /*group_layer_num=*/2);
    cache_config.disable_decode_first_malloc_device_reuse = true;
    prepareResourceWithCacheConfig(cache_config, {1, 2, 3, 4, 5, 6}, /*reuse_cache=*/true, RoleType::DECODE);
    auto& resource = stream_->streamCacheResource();
    ASSERT_GT(cache_manager_->cacheConfig().groupNums(), 1);

    // Enable query-level reuse/device cache, but decode initKVBlock should still force device cache off.
    stream_->generate_input_->generate_config->reuse_cache         = true;
    stream_->generate_input_->generate_config->enable_device_cache = true;
    resource.resource_context_.enable_device_cache                 = true;

    auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
    cache_manager_->coordinator_manager_ = allocator;

    testing::InSequence seq;
    EXPECT_CALL(*allocator, initMallocForCommonLen(testing::_))
        .WillOnce(testing::Invoke([&](const MallocInfo& info) -> MallocResult {
            EXPECT_FALSE(info.reuse_cache);
            EXPECT_FALSE(info.enable_cache_lookup);
            return {true, 0};
        }));

    EXPECT_CALL(*allocator, incrMalloc(testing::_))
        .WillOnce(testing::Invoke([&](const MallocInfo& info) -> MallocResult {
            // initKVBlock should force-disable cache reuse on the first malloc for decode hybrid.
            EXPECT_FALSE(info.reuse_cache);
            EXPECT_FALSE(info.enable_cache_lookup);
            // Simulate a successful allocation so subsequent calls go through incrMalloc path.
            for (int b = 0; b < info.batch_kv_cache_resource->batchSize(); ++b) {
                auto& block_ids = info.batch_kv_cache_resource->mutableBlockIds(b, "linear");
                block_ids.assign(BlockIndicesType{/*block=*/1});
            }
            return {true, 0};
        }))
        .WillOnce(testing::Invoke([&](const MallocInfo& info) -> MallocResult {
            // incrKVBlock uses the runtime lookup policy.
            EXPECT_TRUE(info.enable_cache_lookup);
            return {true, 0};
        }));

    ASSERT_TRUE(resource.initKVBlock().ok());
    ASSERT_TRUE(resource.incrKVBlock().ok());
}

TEST_F(StreamCacheResourceTest, testPrefillOnlySkipsBlockTreeLoadsAndStores) {
    for (const bool ignore_request_switches : {false, true}) {
        for (const bool seed_host : {false, true}) {
            SCOPED_TRACE("ignore=" + std::to_string(ignore_request_switches) + " host=" + std::to_string(seed_host));
            auto  backend                = prepareStorageBackendResource(/*block_matches=*/false, seed_host);
            auto& resource               = stream_->streamCacheResource();
            auto  config                 = stream_->generateConfig();
            config->max_new_tokens       = 0;
            config->num_return_sequences = 1;
            config->reuse_cache          = true;
            resource.resource_context_.ignore_request_cache_switches = ignore_request_switches;
            resource.resource_context_.enable_memory_cache           = true;
            resource.resource_context_.enable_disk_cache             = true;

            ASSERT_TRUE(resource.initKVBlock().ok());
            ASSERT_GT(resource.curBlocksNum(), 0);
            EXPECT_FALSE(resource.asyncLoadCache());
            EXPECT_TRUE(resource.waitForAllocatorLoad().ok());
            EXPECT_EQ(resource.allocator_load_context_, nullptr);
            EXPECT_EQ(stream_->reuseLength(), 0);
            EXPECT_EQ(stream_->hostReuseLength(), 0);
            EXPECT_EQ(stream_->diskReuseLength(), 0);
            EXPECT_EQ(stream_->remoteReuseLength(), 0);
            EXPECT_EQ(backend->matchCalls(), 0u);

            const auto real_allocator = cache_manager_->coordinator_manager_;
            auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
            EXPECT_CALL(*allocator, insertIntoCache(testing::_, testing::_)).Times(0);
            EXPECT_CALL(*allocator, free(testing::_)).WillOnce(testing::Invoke([real_allocator](const FreeInfo& info) {
                real_allocator->free(info);
            }));
            cache_manager_->coordinator_manager_ = allocator;
            stream_->generate_status_->status    = StreamState::FINISHED;
            stream_->fillSubGenerateStatus(StreamState::FINISHED);
            stream_->releaseResource();
            cache_manager_->coordinator_manager_ = real_allocator;
            backend->shutdown();

            EXPECT_TRUE(resource.isResourceReleased());
            EXPECT_EQ(resource.curBlocksNum(), 0);
            EXPECT_EQ(cache_manager_->freeBlocksNum(), 8u);
            EXPECT_EQ(backend->writeCalls(), 0u);
            EXPECT_TRUE(config->reuse_cache);
        }
    }
}

TEST_F(StreamCacheResourceTest, testAsyncLoadCache_WithoutAllocatorContext_ReturnsFalse) {
    prepareResource(/*reuse_cache=*/false);
    auto& resource = stream_->streamCacheResource();

    // No allocator-owned load context is in flight.
    ASSERT_FALSE(resource.asyncLoadCache());
}

TEST_F(StreamCacheResourceTest, NonPDRequestSkipsRegistrationWithEmptyOrBusinessKey) {
    for (const std::string& key : {std::string{}, std::string{"business-key"}}) {
        SCOPED_TRACE(key);
        ASSERT_NO_FATAL_FAILURE(prepareP2PRegistrationResource(/*query_pd=*/false, key));
        auto& resource = stream_->streamCacheResource();
        ASSERT_FALSE(stream_->queryPdSep());
        EXPECT_FALSE(resource.asyncLoadCache());
        EXPECT_EQ(resource.p2p_load_context_, nullptr);
        EXPECT_TRUE(cache_manager_->p2p_connector_->streamStore()->resource_map_.empty());
        EXPECT_TRUE(resource.loadCacheDone());
        EXPECT_FALSE(stream_->hasError());
        resource.releaseResource();
    }
}

TEST_F(StreamCacheResourceTest, NonPDRequestStillWaitsForAllocatorLoadWithP2PConnector) {
    ASSERT_NO_FATAL_FAILURE(prepareP2PRegistrationResource(/*query_pd=*/false, "business-key"));
    auto& resource                   = stream_->streamCacheResource();
    auto  load_context               = makeAllocatorLoadContext(/*matched_blocks=*/1, {Tier::HOST});
    resource.allocator_load_context_ = load_context;
    EXPECT_TRUE(resource.asyncLoadCache());
    EXPECT_EQ(resource.p2p_load_context_, nullptr);
    EXPECT_FALSE(resource.loadCacheDone());
    EXPECT_EQ(resource.allocator_load_context_, load_context);
    EXPECT_TRUE(load_context->completeTransfers(1, true));
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
    EXPECT_TRUE(cache_manager_->p2p_connector_->streamStore()->resource_map_.empty());
    EXPECT_FALSE(stream_->hasError());
}

TEST_F(StreamCacheResourceTest, PDRequestStillRegistersPrefillResource) {
    ASSERT_NO_FATAL_FAILURE(prepareP2PRegistrationResource(/*query_pd=*/true, "handoff-key"));
    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.asyncLoadCache());
    ASSERT_NE(resource.p2p_load_context_, nullptr);
    EXPECT_TRUE(resource.p2p_load_context_->success());
    EXPECT_EQ(cache_manager_->p2p_connector_->streamStore()->resource_map_.count("handoff-key"), 1u);
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_FALSE(stream_->hasError());
}

TEST_F(StreamCacheResourceTest, P2PRegistrationWaitsForAllocatorMaterialization) {
    ASSERT_NO_FATAL_FAILURE(prepareP2PRegistrationResource(/*query_pd=*/true, "materialized-handoff"));
    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
    ASSERT_GT(resource.curBlocksNum(), 0u);
    const int batch_size = resource.batch_kv_cache_resource_->batchSize();
    ASSERT_GT(batch_size, 0);
    const auto                                 tags = resource.batch_kv_cache_resource_->cacheResource(0).groupTags();
    std::vector<std::vector<BlockIndicesType>> allocated_blocks(batch_size);
    for (int batch = 0; batch < batch_size; ++batch) {
        for (const auto& tag : tags) {
            allocated_blocks[batch].push_back(resource.batch_kv_cache_resource_->blocks(batch, tag));
        }
    }
    resource.batch_kv_cache_resource_->clearBlocks();
    auto context                     = makeAllocatorLoadContext(1, {Tier::HOST});
    resource.allocator_load_context_ = context;
    auto store                       = cache_manager_->p2p_connector_->streamStore();

    ASSERT_TRUE(resource.asyncLoadCache());
    EXPECT_EQ(resource.p2p_load_context_, nullptr);
    EXPECT_TRUE(store->resource_map_.empty());
    EXPECT_FALSE(resource.loadCacheDone());

    // Model the allocator callback publishing its physical targets before completion.
    // KVCacheResource copies share BlockIds; preserve the physical IDs by value.
    for (int batch = 0; batch < batch_size; ++batch) {
        for (size_t i = 0; i < tags.size(); ++i) {
            resource.batch_kv_cache_resource_->setBatchBlocks(batch, tags[i], allocated_blocks[batch][i]);
            EXPECT_EQ(resource.batch_kv_cache_resource_->blocks(batch, tags[i]), allocated_blocks[batch][i]);
        }
    }
    ASSERT_GT(resource.curBlocksNum(), 0u);
    ASSERT_TRUE(context->completeTransfers(1, true));
    ASSERT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(store->resource_map_.count("materialized-handoff"), 1u);
    EXPECT_EQ(resource.treeCoveredBlockNum(), 1u);
    EXPECT_EQ(stream_->hostReuseLength(), resource.reuseBlockTokens());
    EXPECT_FALSE(stream_->hasError());
    store->markTerminal(
        stream_->uniqueKey(), stream_->deadlineMs(), P2PConnectorResourceStore::TerminalReason::COMPLETED);
}

TEST_F(StreamCacheResourceTest, testTreeCoveredBlockNumFallsBackToDeviceReuseWithoutLoadContext) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();
    resource.batch_kv_cache_resource_->cacheResource(0).setDeviceReuseBlockNum(2);

    EXPECT_EQ(resource.treeCoveredBlockNum(), 2u);
}

TEST_F(StreamCacheResourceTest, testTreeCoveredBlockNumUsesAllocatorLogicalMatch) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();
    resource.batch_kv_cache_resource_->cacheResource(0).setDeviceReuseBlockNum(1);
    resource.allocator_load_context_ = makeAllocatorLoadContext(/*logical_matched_blocks=*/3);

    EXPECT_EQ(resource.treeCoveredBlockNum(), 3u);
}

TEST_F(StreamCacheResourceTest, PDLinearTailPolicyPersistsThroughAllocationAndRelease) {
    prepareHybridResource(/*reuse_cache=*/true, RoleType::DECODE);
    auto& resource                                 = stream_->streamCacheResource();
    resource.resource_context_.enable_device_cache = true;
    resource.setPDDecodeLinearTailOnly(true);
    // PD handoff allocation happens before the stream becomes a decode stream.
    ASSERT_TRUE(stream_->isContextStream());

    auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
    cache_manager_->coordinator_manager_ = allocator;
    EXPECT_CALL(*allocator, initMallocForCommonLen(testing::_))
        .WillOnce(testing::Invoke([](const MallocInfo& info) -> MallocResult {
            EXPECT_TRUE(info.pd_decode_linear_tail_only);
            EXPECT_TRUE(info.reuse_cache);
            EXPECT_TRUE(info.enable_cache_lookup);
            return {true, 0};
        }));
    EXPECT_CALL(*allocator, incrMalloc(testing::_))
        .Times(2)
        .WillRepeatedly(testing::Invoke([](const MallocInfo& info) -> MallocResult {
            EXPECT_TRUE(info.pd_decode_linear_tail_only);
            EXPECT_TRUE(info.reuse_cache);
            for (int b = 0; b < info.batch_kv_cache_resource->batchSize(); ++b) {
                info.batch_kv_cache_resource->mutableBlockIds(b, "linear").assign({NULL_BLOCK_IDX, 1});
            }
            return {true, 0};
        }));
    EXPECT_CALL(*allocator, insertIntoCache(testing::_, testing::_))
        .WillOnce(testing::Invoke([](const InsertInfo& info, size_t&) {
            EXPECT_TRUE(info.pd_decode_linear_tail_only);
            EXPECT_EQ(info.target_tier, Tier::DEVICE);
        }));

    ASSERT_TRUE(resource.initKVBlock().ok());
    stream_->setIsContextStream(false);
    ASSERT_TRUE(resource.incrKVBlock().ok());
    stream_->generate_status_->status = StreamState::FINISHED;
    resource.releaseResource();
}

TEST_F(StreamCacheResourceTest, DecodeRoleAloneDoesNotEnableLinearTailPolicy) {
    prepareHybridResource(/*reuse_cache=*/true, RoleType::DECODE);
    auto& resource  = stream_->streamCacheResource();
    auto  allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
    cache_manager_->coordinator_manager_ = allocator;
    EXPECT_CALL(*allocator, initMallocForCommonLen(testing::_))
        .WillOnce(testing::Invoke([](const MallocInfo& info) -> MallocResult {
            EXPECT_FALSE(info.pd_decode_linear_tail_only);
            return {true, 0};
        }));
    EXPECT_CALL(*allocator, incrMalloc(testing::_))
        .WillOnce(testing::Invoke([](const MallocInfo& info) -> MallocResult {
            EXPECT_FALSE(info.pd_decode_linear_tail_only);
            return {true, 0};
        }));
    ASSERT_TRUE(resource.initKVBlock().ok());
}

TEST_F(StreamCacheResourceTest, testLoadCacheDone_NoContext_ReturnsTrue) {
    prepareResource(/*reuse_cache=*/false);
    auto& resource = stream_->streamCacheResource();

    // No allocator load context means the load phase is immediately done.
    ASSERT_TRUE(resource.loadCacheDone());
}

TEST_F(StreamCacheResourceTest, CacheReuseMetricsSkipWarmupWithoutReporter) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();
    stream_->setMetricsReporter(nullptr);
    resource.resource_context_.cache_manager.reset();

    resource.reportCacheReuseMetrics();

    EXPECT_FALSE(resource.cache_reuse_metrics_.report_reuse_metrics);
}

TEST_F(StreamCacheResourceTest, CacheReuseMetricsReportWithoutCacheManager) {
    prepareResourceWithInputTokens(std::vector<int>(32, 1), /*reuse_cache=*/true);
    auto&                 resource = stream_->streamCacheResource();
    kmonitor::MetricsTags tags;
    stream_->setMetricsReporter(std::make_shared<kmonitor::MetricsReporter>("", "", tags));
    resource.resource_context_.cache_manager.reset();
    stream_->setInitialReuseLength(20);
    stream_->setLocalReuseLength(12);
    stream_->setHostReuseLength(4);
    stream_->setDiskReuseLength(6);
    stream_->setRemoteReuseLength(8);

    resource.reportCacheReuseMetrics();

    const auto& metrics = resource.cache_reuse_metrics_;
    EXPECT_TRUE(metrics.report_reuse_metrics);
    EXPECT_EQ(metrics.kv_cache_reuse_length, 20);
    EXPECT_EQ(metrics.stream_cache_device_reuse_length, 2);
    EXPECT_EQ(metrics.stream_cache_memory_reuse_length, 4);
    EXPECT_EQ(metrics.stream_cache_disk_reuse_length, 6);
    EXPECT_EQ(metrics.stream_cache_remote_reuse_length, 8);
}

TEST_F(StreamCacheResourceTest, CacheReuseMetricsReportWritebackBenefitBeforePrefillAccounting) {
    prepareResourceWithInputTokens(std::vector<int>(32, 1), true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    stream_->setMetricsReporter(std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags()));
    stream_->setInitialReuseLength(20);
    stream_->setWritebackFirstUseLength(8);
    resource.reportCacheReuseMetrics();
    EXPECT_EQ(resource.cache_reuse_metrics_.kv_cache_reuse_length, 20);
    EXPECT_EQ(resource.cache_reuse_metrics_.writeback_reuse_len, 8);
    stream_->setWritebackFirstUseLength(0);
    resource.reportCacheReuseMetrics();
    EXPECT_EQ(resource.cache_reuse_metrics_.writeback_reuse_len, 0);
    stream_->setWritebackFirstUseLength(40);
    resource.reportCacheReuseMetrics();
    EXPECT_EQ(resource.cache_reuse_metrics_.writeback_reuse_len, 20);
}

TEST_F(StreamCacheResourceTest, CacheReuseMetricsDecodeDoesNotDuplicateWritebackBenefit) {
    prepareResourceWithInputTokens(std::vector<int>(32, 1), true, RoleType::DECODE);
    auto& resource = stream_->streamCacheResource();
    stream_->setMetricsReporter(std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags()));
    stream_->setInitialReuseLength(28);
    stream_->setWritebackFirstUseLength(16);
    stream_->setPrefillReuseLength(20, 20, 0, 0, 0, false, 8);
    resource.reportCacheReuseMetrics();
    EXPECT_EQ(resource.cache_reuse_metrics_.writeback_reuse_len, -1);
    EXPECT_EQ(resource.cache_reuse_metrics_.kv_cache_reuse_length, 28);
}

TEST_F(StreamCacheResourceTest, CacheReuseMetricsReportZeroLengthsWhenCacheReuseIsDisabled) {
    prepareResourceWithInputTokens(std::vector<int>(32, 1), false, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    stream_->setMetricsReporter(std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags()));
    resource.reportCacheReuseMetrics();
    EXPECT_EQ(resource.cache_reuse_metrics_.writeback_reuse_len, 0);
    EXPECT_FALSE(resource.cache_reuse_metrics_.report_reuse_metrics);
}

TEST_F(StreamCacheResourceTest, AllocatorReuseRejectsInvalidCountsBeforePublishing) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();
    for (const size_t total : {size_t{0}, static_cast<size_t>(std::numeric_limits<int>::max())}) {
        auto context = makeAllocatorLoadContext(1, {Tier::DEVICE});
        ASSERT_TRUE(context->success());
        context->matched_blocks_         = total;
        resource.allocator_load_context_ = context;

        EXPECT_ANY_THROW((void)resource.finalizeAllocatorLoad());
        EXPECT_EQ(stream_->reuseLength(), 0);
        resource.allocator_load_context_.reset();
    }
}

TEST_F(StreamCacheResourceTest, testCacheReuseMetricsKeepBlockAlignedInputLength) {
    prepareResource(/*reuse_cache=*/true);
    StreamCacheResource& resource = stream_->streamCacheResource();

    ASSERT_TRUE(resource.initKVBlock().ok());
    EXPECT_EQ(resource.cache_reuse_metrics_.device_input_length, 6);
    EXPECT_FALSE(resource.cache_reuse_metrics_.report_load_metrics);
    EXPECT_FALSE(resource.cache_reuse_metrics_.load_attempted);
    EXPECT_TRUE(resource.cache_reuse_metrics_.report_match_to_ready_latency);
}

TEST_F(StreamCacheResourceTest, testCacheLoadLatencySegmentsCoverMatchToReady) {
    prepareResource(/*reuse_cache=*/true);
    StreamCacheResource& resource             = stream_->streamCacheResource();
    const int64_t        malloc_begin_time_us = currentTimeUs() - 400;
    MallocResult         result{true, 2};
    result.match_cost_time_us      = 100;
    result.match_end_time_us       = malloc_begin_time_us + 100;
    result.malloc_begin_time_us    = malloc_begin_time_us;
    result.load_prepare_latency_us = 300;
    result.load_attempted          = true;

    resource.cache_reuse_metrics_.load_success                  = false;
    resource.cache_reuse_metrics_.report_load_metrics           = true;
    resource.cache_reuse_metrics_.report_load_wait_latency      = true;
    resource.cache_reuse_metrics_.load_wait_latency_us          = 123;
    resource.cache_reuse_metrics_.report_match_to_ready_latency = true;
    resource.cache_reuse_metrics_.match_to_ready_latency_us     = 456;
    resource.recordCacheReuseMallocResult(result);
    EXPECT_FALSE(resource.cache_reuse_metrics_.report_load_metrics);
    EXPECT_FALSE(resource.cache_reuse_metrics_.report_load_wait_latency);
    EXPECT_FALSE(resource.cache_reuse_metrics_.report_match_to_ready_latency);
    EXPECT_EQ(resource.cache_reuse_metrics_.load_wait_latency_us, 0);
    EXPECT_EQ(resource.cache_reuse_metrics_.match_to_ready_latency_us, 0);
    resource.allocator_load_context_ = makeAllocatorLoadContext(1, {Tier::DEVICE});
    ASSERT_TRUE(resource.loadCacheDone());

    const RtpLLMCacheReuseMetricsCollector& metrics = resource.cache_reuse_metrics_;
    EXPECT_TRUE(metrics.report_match_cost_time);
    EXPECT_TRUE(metrics.report_load_metrics);
    EXPECT_TRUE(metrics.load_success);
    EXPECT_TRUE(metrics.load_attempted);
    EXPECT_TRUE(metrics.report_load_wait_latency);
    EXPECT_TRUE(metrics.report_match_to_ready_latency);
    EXPECT_EQ(metrics.load_prepare_latency_us, result.load_prepare_latency_us);
    EXPECT_GE(metrics.match_to_ready_latency_us,
              metrics.match_cost_time_us + metrics.load_prepare_latency_us + metrics.load_wait_latency_us);
}

TEST_F(StreamCacheResourceTest, testCacheLoadPrepareFailureHasNoWaitLatency) {
    prepareResource(/*reuse_cache=*/true);
    StreamCacheResource& resource             = stream_->streamCacheResource();
    const int64_t        malloc_begin_time_us = currentTimeUs() - 400;
    MallocResult         result{false, 0};
    result.match_cost_time_us      = 100;
    result.match_end_time_us       = malloc_begin_time_us + 100;
    result.malloc_begin_time_us    = malloc_begin_time_us;
    result.load_prepare_latency_us = 300;
    result.load_attempted          = true;

    resource.recordCacheReuseMallocResult(result);

    const RtpLLMCacheReuseMetricsCollector& metrics = resource.cache_reuse_metrics_;
    EXPECT_TRUE(metrics.report_load_metrics);
    EXPECT_FALSE(metrics.load_success);
    EXPECT_TRUE(metrics.load_attempted);
    EXPECT_FALSE(metrics.report_load_wait_latency);
    EXPECT_TRUE(metrics.report_match_to_ready_latency);
    EXPECT_EQ(metrics.load_prepare_latency_us, result.load_prepare_latency_us);
    EXPECT_GE(metrics.match_to_ready_latency_us, metrics.match_cost_time_us + metrics.load_prepare_latency_us);
}

TEST_F(StreamCacheResourceTest, CacheLoadRetryWithoutLoadClearsPrepareFailureMetrics) {
    prepareResource(/*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    for (bool matched : {false, true}) {
        SCOPED_TRACE(matched);
        MallocResult failed{false, 0, 100, MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED};
        failed.malloc_begin_time_us    = currentTimeUs() - 400;
        failed.match_end_time_us       = failed.malloc_begin_time_us + 100;
        failed.load_prepare_latency_us = 300;
        failed.load_attempted          = true;
        resource.recordCacheReuseMallocResult(failed);
        ASSERT_TRUE(resource.cache_reuse_metrics_.report_load_metrics);
        ASSERT_FALSE(resource.cache_reuse_metrics_.load_success);
        ASSERT_TRUE(resource.cache_reuse_metrics_.report_match_to_ready_latency);

        MallocResult retry{true, 0};
        retry.device_input_length  = 6;
        retry.malloc_begin_time_us = currentTimeUs() - 20;
        retry.match_end_time_us    = matched ? retry.malloc_begin_time_us + 10 : 0;
        retry.match_cost_time_us   = matched ? 10 : 0;
        resource.recordCacheReuseMallocResult(retry);

        const auto& metrics = resource.cache_reuse_metrics_;
        EXPECT_FALSE(metrics.load_attempted);
        EXPECT_FALSE(metrics.load_success);
        EXPECT_FALSE(metrics.report_load_metrics);
        EXPECT_FALSE(metrics.report_load_wait_latency);
        EXPECT_EQ(metrics.load_prepare_latency_us, 0);
        EXPECT_EQ(metrics.load_wait_latency_us, 0);
        EXPECT_EQ(metrics.device_input_length, retry.device_input_length);
        EXPECT_EQ(metrics.match_cost_time_us, retry.match_cost_time_us);
        EXPECT_EQ(metrics.report_match_cost_time, matched);
        EXPECT_EQ(metrics.report_match_to_ready_latency, matched);
        if (matched) {
            EXPECT_GE(metrics.match_to_ready_latency_us, retry.match_cost_time_us);
        } else {
            EXPECT_EQ(metrics.match_to_ready_latency_us, 0);
        }
    }
}

TEST_F(StreamCacheResourceTest, testCacheLoadFailureKeepsDeviceReuseMetrics) {
    prepareResource(/*reuse_cache=*/true, RoleType::PREFILL);
    StreamCacheResource&         resource = stream_->streamCacheResource();
    kmonitor::MetricsTags        kmon_tags;
    kmonitor::MetricsReporterPtr reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmon_tags);
    stream_->setMetricsReporter(reporter);

    stream_->setReuseLength(2);
    stream_->setMtpTokenIndex(2);
    stream_->setInitialReuseLength(2);
    stream_->setLocalReuseLength(2);
    stream_->setHostReuseLength(0);
    stream_->setDiskReuseLength(0);
    resource.cache_reuse_metrics_.device_input_length = 6;
    resource.load_wait_begin_time_us_                 = currentTimeUs();
    resource.malloc_begin_time_us_                    = resource.load_wait_begin_time_us_;

    auto load_context = makeAllocatorLoadContext(1, {Tier::HOST});
    stream_->recordLoadingCacheStartTime();
    const auto exposed_start_us = currentTimeUs();
    stream_->startCacheExposedWait(exposed_start_us);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ASSERT_TRUE(load_context->completeTransfers(1, false));
    ASSERT_EQ(load_context->mallocStatus(), MallocStatus::NONE);
    const auto completed_us = load_context->completionTimeUs();
    ASSERT_GT(completed_us, exposed_start_us);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    resource.allocator_load_context_ = load_context;
    ASSERT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(stream_->getTimeInfo().cache_exposed_wait_us, completed_us - exposed_start_us);

    EXPECT_EQ(stream_->reuseLength(), 2);
    EXPECT_EQ(stream_->initialReuseLength(), 2);
    EXPECT_EQ(stream_->localReuseLength(), 2);
    EXPECT_EQ(stream_->deviceReuseLength(), 2);
    EXPECT_EQ(stream_->hostReuseLength(), 0);
    EXPECT_EQ(stream_->diskReuseLength(), 0);

    resource.reportCacheReuseMetrics();

    const RtpLLMCacheReuseMetricsCollector& metrics = resource.cache_reuse_metrics_;
    EXPECT_EQ(metrics.device_input_length, 6);
    EXPECT_EQ(metrics.kv_cache_reuse_length, 2);
    EXPECT_EQ(metrics.stream_cache_device_reuse_length, 2);
    EXPECT_EQ(metrics.stream_cache_memory_reuse_length, 0);
    EXPECT_EQ(metrics.stream_cache_disk_reuse_length, 0);
    EXPECT_TRUE(metrics.report_reuse_metrics);
    EXPECT_TRUE(metrics.report_load_metrics);
    EXPECT_FALSE(metrics.load_success);
}

TEST_F(StreamCacheResourceTest, testReleasePendingAllocatorLoadDoesNotFinalizeMetrics) {
    prepareResource(/*reuse_cache=*/true);
    StreamCacheResource& resource             = stream_->streamCacheResource();
    const int64_t        malloc_begin_time_us = currentTimeUs();
    MallocResult         result{true, 0};
    result.match_end_time_us    = malloc_begin_time_us;
    result.malloc_begin_time_us = malloc_begin_time_us;
    result.load_attempted       = true;
    resource.recordCacheReuseMallocResult(result);
    resource.allocator_load_context_ = std::make_shared<ImmediateAllocatorContext>(false, false);

    resource.releaseResource();

    EXPECT_FALSE(resource.cache_reuse_metrics_.report_load_metrics);
    EXPECT_FALSE(resource.cache_reuse_metrics_.report_load_wait_latency);
    EXPECT_FALSE(resource.cache_reuse_metrics_.report_match_to_ready_latency);
}

TEST_F(StreamCacheResourceTest, testLoadCacheDone_PendingAllocatorLoad_ReturnsFalse) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();

    auto load_context                = std::make_shared<ImmediateAllocatorContext>(true, false);
    resource.allocator_load_context_ = load_context;

    EXPECT_TRUE(resource.asyncLoadCache());
    EXPECT_FALSE(resource.loadCacheDone());
    EXPECT_EQ(resource.allocator_load_context_, load_context);
}

TEST_F(StreamCacheResourceTest, StorageMatchDefersReusePublicationUntilReadCompletes) {
    auto  backend  = prepareStorageBackendResource(/*block_matches=*/false);
    auto& resource = stream_->streamCacheResource();
    backend->blockReads();

    ASSERT_TRUE(resource.initKVBlock().ok());
    backend->waitForReads(1);
    auto context = std::dynamic_pointer_cast<LoadAsyncContext>(resource.allocator_load_context_);
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(context->matchedBlocks(), 0u);
    EXPECT_EQ(stream_->reuseLength(), 0);
    EXPECT_EQ(resource.kvCache().cacheResource(0).deviceReuseBlockNum(), 0u);
    EXPECT_EQ(resource.kvCache().cacheResource(0).memoryReuseBlockNum(), 0u);
    EXPECT_EQ(resource.kvCache().cacheResource(0).diskReuseBlockNum(), 0u);
    EXPECT_EQ(resource.kvCache().cacheResource(0).storageBackendReuseBlockNum(), 0u);
    EXPECT_FALSE(resource.loadCacheDone());

    backend->releaseReads();
    context->waitDone();
    ASSERT_TRUE(context->success());
    ASSERT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(stream_->reuseLength(), 4);
    EXPECT_EQ(stream_->localReuseLength(), 0);
    EXPECT_EQ(stream_->remoteReuseLength(), 4);
    EXPECT_EQ(resource.kvCache().cacheResource(0).deviceReuseBlockNum(), 0u);
    EXPECT_EQ(resource.kvCache().cacheResource(0).memoryReuseBlockNum(), 0u);
    EXPECT_EQ(resource.kvCache().cacheResource(0).diskReuseBlockNum(), 0u);
    EXPECT_EQ(resource.kvCache().cacheResource(0).storageBackendReuseBlockNum(), 2u);
}

TEST_F(StreamCacheResourceTest, RequestFinishFiltersRemoteReuseOnlyForPrefill) {
    autil::EnvGuard feature("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "0");
    for (const auto role : {RoleType::PREFILL, RoleType::PDFUSION, RoleType::DECODE}) {
        SCOPED_TRACE(role);
        auto  backend  = prepareStorageBackendResource(false, false, role);
        auto& resource = stream_->streamCacheResource();
        ASSERT_TRUE(resource.initKVBlock().ok());
        ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
        auto& counts = resource.batch_kv_cache_resource_->cacheResource(0);
        counts.setDeviceReuseBlockNum(1);
        counts.setStorageBackendReuseBlockNum(1);
        auto expected = counts.cacheKeys();
        ASSERT_EQ(expected.size(), 3u);
        if (role == RoleType::PREFILL) {
            expected.erase(expected.begin() + 1);
        }
        stream_->generate_status_->status = StreamState::FINISHED;
        stream_->fillSubGenerateStatus(StreamState::FINISHED);
        stream_->releaseResource();
        backend->shutdown();
        EXPECT_EQ(backend->writtenKeyValues(), expected);
        EXPECT_TRUE(resource.isResourceReleased());
    }
}

TEST_F(StreamCacheResourceTest, AdoptedRemoteCountsControlRequestFinishWrites) {
    for (const int outcome : {0, 1, 2}) {
        SCOPED_TRACE(outcome);  // Success, read failure, read timeout.
        auto backend = prepareStorageBackendResource(false, true, RoleType::PREFILL);
        if (outcome == 1) {
            backend->failNextRead();
        } else if (outcome == 2) {
            backend->timeoutNextRead();
        }
        auto& resource = stream_->streamCacheResource();
        initCacheKeys(resource.batch_kv_cache_resource_, stream_->completeTokenIdsPtr(), 2);
        ASSERT_TRUE(resource.initKVBlock().ok());
        ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
        ASSERT_FALSE(stream_->hasError());
        const auto& counts = resource.kvCache().cacheResource(0);
        EXPECT_EQ(counts.memoryReuseBlockNum(), 1u);
        EXPECT_EQ(counts.storageBackendReuseBlockNum(), outcome == 0 ? 1u : 0u);
        auto expected = counts.cacheKeys();
        ASSERT_EQ(expected.size(), 3u);
        if (outcome == 0) {
            expected.erase(expected.begin() + 1);
        }
        stream_->generate_status_->status = StreamState::FINISHED;
        stream_->fillSubGenerateStatus(StreamState::FINISHED);
        stream_->releaseResource();
        backend->shutdown();
        EXPECT_EQ(backend->writtenKeyValues(), expected);
        EXPECT_TRUE(resource.isResourceReleased());
    }
}

TEST_F(StreamCacheResourceTest, OverallDeadlineReturnsBeforeReadAndLateCompletionCannotPublishReuse) {
    auto  backend  = prepareStorageBackendResource(false, false, RoleType::PREFILL, false, std::chrono::seconds(1));
    auto& resource = stream_->streamCacheResource();
    backend->blockReads();
    block_tree_cache_detail::ScopeRollback release_read([&] { backend->releaseReads(); });
    ASSERT_TRUE(resource.initKVBlock().ok());
    ASSERT_TRUE(backend->waitForReadsFor(1));
    auto context = std::dynamic_pointer_cast<LoadAsyncContext>(resource.allocator_load_context_);
    ASSERT_NE(context, nullptr);
    const auto original_resource = resource.batch_kv_cache_resource_;
    const auto original_blocks   = original_resource->blocks(0, "default");
    ASSERT_FALSE(original_blocks.empty());
    auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();
    block_tree_cache_test::BoundedThread<absl::Status> waiter(
        [stream = stream_] { return stream->streamCacheResource().waitForAllocatorLoad(); });
    ASSERT_EQ(waiter.waitFor(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(waiter.get().code(), absl::StatusCode::kDeadlineExceeded);
    EXPECT_NE(resource.batch_kv_cache_resource_, original_resource);
    EXPECT_EQ(resource.kvCache().curBlocksNum(), 0);
    EXPECT_FALSE(resource.allocator_load_context_);
    EXPECT_FALSE(resource.skip_remote_cache_);
    EXPECT_GE(pool->refCount(original_blocks.front()), 1u);
    EXPECT_EQ(stream_->reuseLength(), 0);
    EXPECT_FALSE(resource.cache_reuse_metrics_.load_success);
    EXPECT_TRUE(resource.cache_reuse_metrics_.report_match_to_ready_latency);

    release_read.run();
    backend->shutdown();
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_manager_->block_tree_cache_);
    EXPECT_FALSE(context->success());
    EXPECT_EQ(context->errorInfo().code(), ErrorCode::DEADLINE_EXCEEDED);
    EXPECT_EQ(stream_->reuseLength(), 0);
    EXPECT_EQ(resource.kvCache().curBlocksNum(), 0);
    EXPECT_FALSE(pool->isAllocated(original_blocks.front()));
    EXPECT_EQ(backend->writeCalls(), 0u);
}

TEST_F(StreamCacheResourceTest, AsyncPrefillOverallDeadlineRetriesWithLocalCacheOnly) {
    auto  backend  = prepareStorageBackendResource(false, true, RoleType::PREFILL, false, std::chrono::seconds(1));
    auto& resource = stream_->streamCacheResource();
    initCacheKeys(resource.batch_kv_cache_resource_, stream_->completeTokenIdsPtr(), 2);
    backend->blockReads();
    block_tree_cache_detail::ScopeRollback release_read([&] { backend->releaseReads(); });
    stream_->generate_status_->status = StreamState::WAITING;
    stream_->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(stream_->moveToNext(), StreamState::LOADING_CACHE);
    ASSERT_TRUE(backend->waitForReadsFor(1));
    auto context = std::dynamic_pointer_cast<LoadAsyncContext>(resource.allocator_load_context_);
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->localMatchedBlocks(), 1u);
    const auto original_resource = resource.batch_kv_cache_resource_;
    const auto original_blocks   = original_resource->blocks(0, "default");
    ASSERT_EQ(original_blocks.size(), 3u);
    auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();

    block_tree_cache_test::BoundedThread<void> waiter([context] { context->waitDone(); });
    ASSERT_EQ(waiter.waitFor(std::chrono::seconds(5)), std::future_status::ready);
    waiter.get();
    ASSERT_TRUE(context->deadlineExceeded());
    ASSERT_EQ(stream_->moveToNext(), StreamState::WAITING);
    EXPECT_FALSE(stream_->hasError());
    EXPECT_FALSE(stream_->hasEvent(StreamEvents::LoadInitiated));
    EXPECT_TRUE(resource.skip_remote_cache_);
    EXPECT_NE(resource.batch_kv_cache_resource_, original_resource);
    EXPECT_EQ(resource.curBlocksNum(), 0);
    EXPECT_TRUE(pool->isAllocated(original_blocks[1]));
    EXPECT_EQ(stream_->reuseLength(), 0);

    auto retry_state = stream_->moveToNext();
    if (retry_state == StreamState::LOADING_CACHE) {
        auto retry_context = resource.allocator_load_context_;
        ASSERT_NE(retry_context, nullptr);
        block_tree_cache_test::BoundedThread<void> local_waiter([retry_context] { retry_context->waitDone(); });
        ASSERT_EQ(local_waiter.waitFor(std::chrono::seconds(5)), std::future_status::ready);
        local_waiter.get();
        ASSERT_EQ(stream_->moveToNext(), StreamState::WAITING);
        retry_state = stream_->moveToNext();
    }
    ASSERT_EQ(retry_state, StreamState::RUNNING);
    EXPECT_FALSE(stream_->hasError());
    EXPECT_EQ(backend->matchCalls(), 1u);
    EXPECT_EQ(stream_->localReuseLength(), 2);
    EXPECT_EQ(stream_->remoteReuseLength(), 0);
    const auto retry_blocks = resource.kvCache().blocks(0, "default");
    ASSERT_EQ(retry_blocks.size(), original_blocks.size());
    EXPECT_NE(retry_blocks[1], original_blocks[1]);

    release_read.run();
    backend->shutdown();
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_manager_->block_tree_cache_);
    EXPECT_FALSE(pool->isAllocated(original_blocks[1]));
    EXPECT_EQ(resource.kvCache().blocks(0, "default"), retry_blocks);
    EXPECT_EQ(stream_->remoteReuseLength(), 0);
}

TEST_F(StreamCacheResourceTest, AsyncOverallDeadlineRemainsTerminalOutsidePrefillContext) {
    for (const auto role : {RoleType::DECODE, RoleType::PDFUSION, RoleType::PREFILL}) {
        SCOPED_TRACE(static_cast<int>(role));
        auto backend = prepareStorageBackendResource(false, false, role, false, std::chrono::milliseconds(0));
        // PREFILL can also carry a decode-phase stream after PD fallback.
        stream_->setIsContextStream(role != RoleType::PREFILL);
        auto& resource = stream_->streamCacheResource();
        ASSERT_TRUE(resource.initKVBlock().ok());
        auto context = std::dynamic_pointer_cast<LoadAsyncContext>(resource.allocator_load_context_);
        ASSERT_NE(context, nullptr);
        ASSERT_TRUE(context->deadlineExceeded());

        EXPECT_TRUE(resource.loadCacheDone());
        EXPECT_TRUE(stream_->hasError());
        EXPECT_EQ(stream_->statusInfo().code(), ErrorCode::LOAD_CACHE_TIMEOUT);
        EXPECT_FALSE(resource.skip_remote_cache_);
        EXPECT_FALSE(resource.allocator_load_context_);
        EXPECT_EQ(backend->matchCalls(), 0u);
        block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache_manager_->block_tree_cache_);
    }
}

TEST_F(StreamCacheResourceTest, RemoteTimeoutKeepsHostPrefixAndReplacesFrozenSuffix) {
    auto  backend  = prepareStorageBackendResource(false, true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    initCacheKeys(resource.batch_kv_cache_resource_, stream_->completeTokenIdsPtr(), 2);
    backend->blockReads();
    block_tree_cache_detail::ScopeRollback release_read([&] { backend->releaseReads(); });
    backend->timeoutNextRead();
    ASSERT_TRUE(resource.initKVBlock().ok());
    ASSERT_TRUE(backend->waitForReadsFor(1));
    auto context = std::dynamic_pointer_cast<LoadAsyncContext>(resource.allocator_load_context_);
    ASSERT_NE(context, nullptr);
    const auto original = resource.kvCache().blocks(0, "default");
    ASSERT_EQ(original.size(), 3u);
    ASSERT_EQ(context->localMatchedBlocks(), 1u);
    auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();
    backend->releaseReads();
    context->waitDone();
    ASSERT_FALSE(context->success());
    ASSERT_TRUE(context->localLoadSucceeded());
    ASSERT_TRUE(pool->isFrozen(original[1]));

    ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
    EXPECT_FALSE(stream_->hasError());
    EXPECT_EQ(stream_->reuseLength(), 2);
    EXPECT_EQ(stream_->initialReuseLength(), 2);
    EXPECT_EQ(stream_->getMtpTokenIndex(), 2u);
    EXPECT_EQ(stream_->localReuseLength(), 2);
    EXPECT_EQ(stream_->hostReuseLength(), 2);
    EXPECT_EQ(stream_->remoteReuseLength(), 0);
    EXPECT_EQ(resource.kvCache().cacheResource(0).memoryReuseBlockNum(), 1u);
    EXPECT_EQ(resource.kvCache().cacheResource(0).storageBackendReuseBlockNum(), 0u);
    const auto replacement = resource.kvCache().blocks(0, "default");
    EXPECT_EQ(replacement[0], original[0]);
    EXPECT_NE(replacement[1], original[1]);
    EXPECT_EQ(replacement[2], original[2]);
    EXPECT_FALSE(pool->isFrozen(replacement[1]));
    EXPECT_EQ(pool->refCount(original[1]), 1u);
    EXPECT_FALSE(resource.cache_reuse_metrics_.load_success);
    EXPECT_TRUE(resource.cache_reuse_metrics_.report_load_metrics);
    EXPECT_TRUE(resource.skip_remote_cache_);
}

TEST_F(StreamCacheResourceTest, RemoteReadFailureKeepsHostPrefixWithoutAllocationWhenPoolIsFull) {
    auto  backend  = prepareStorageBackendResource(false, true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.enableDeviceCache());
    initCacheKeys(resource.batch_kv_cache_resource_, stream_->completeTokenIdsPtr(), 2);
    backend->blockReads();
    block_tree_cache_detail::ScopeRollback release_read([&] { backend->releaseReads(); });
    backend->failNextRead();
    ASSERT_TRUE(resource.initKVBlock().ok());
    ASSERT_TRUE(backend->waitForReadsFor(1));
    auto context = std::dynamic_pointer_cast<LoadAsyncContext>(resource.allocator_load_context_);
    ASSERT_NE(context, nullptr);
    const auto original = resource.kvCache().blocks(0, "default");
    ASSERT_EQ(original.size(), 3u);
    ASSERT_EQ(context->localMatchedBlocks(), 1u);
    auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();
    backend->releaseReads();
    context->waitDone();
    ASSERT_FALSE(context->success());
    ASSERT_TRUE(context->localLoadSucceeded());
    ASSERT_FALSE(context->backendTimedOut());
    ASSERT_EQ(context->errorInfo().code(), ErrorCode::EXECUTION_EXCEPTION);
    ASSERT_GT(pool->refCount(original[0]), 1u);
    ASSERT_FALSE(pool->isFrozen(original[1]));

    auto held = pool->malloc(pool->freeBlocksNum());
    ASSERT_TRUE(held.has_value());
    pool->incRef(*held);
    block_tree_cache_detail::ScopeRollback release_held([&] { pool->decRef(*held); });
    ASSERT_EQ(pool->freeBlocksNum(), 0u);
    const auto status = resource.waitForAllocatorLoad();
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_FALSE(stream_->hasError());
    EXPECT_EQ(resource.kvCache().blocks(0, "default"), original);
    EXPECT_EQ(pool->freeBlocksNum(), 0u);
    EXPECT_GT(pool->refCount(original[0]), 1u);
    EXPECT_EQ(stream_->reuseLength(), 2);
    EXPECT_EQ(stream_->initialReuseLength(), 2);
    EXPECT_EQ(stream_->getMtpTokenIndex(), 2u);
    EXPECT_EQ(stream_->localReuseLength(), 2);
    EXPECT_EQ(stream_->hostReuseLength(), 2);
    EXPECT_EQ(stream_->remoteReuseLength(), 0);
    EXPECT_EQ(resource.kvCache().cacheResource(0).memoryReuseBlockNum(), 1u);
    EXPECT_EQ(resource.kvCache().cacheResource(0).storageBackendReuseBlockNum(), 0u);
    EXPECT_FALSE(resource.skip_remote_cache_);
    EXPECT_EQ(backend->matchCalls(), 1u);
    EXPECT_FALSE(resource.cache_reuse_metrics_.load_success);
    EXPECT_TRUE(resource.cache_reuse_metrics_.report_load_metrics);
}

TEST_F(StreamCacheResourceTest, RemoteTimeoutAllocationRetryKeepsLocalLookupAndSkipsBackend) {
    for (bool resident : {false, true}) {
        SCOPED_TRACE(resident);
        auto  backend  = prepareStorageBackendResource(false, true, RoleType::PREFILL, resident);
        auto& resource = stream_->streamCacheResource();
        initCacheKeys(resource.batch_kv_cache_resource_, stream_->completeTokenIdsPtr(), 2);
        backend->blockReads();
        block_tree_cache_detail::ScopeRollback release_read([&] { backend->releaseReads(); });
        backend->timeoutNextRead();
        ASSERT_TRUE(resource.initKVBlock().ok());
        ASSERT_TRUE(backend->waitForReadsFor(1));
        auto context = std::dynamic_pointer_cast<LoadAsyncContext>(resource.allocator_load_context_);
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(context->localMatchedBlocks(), 1u);
        auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();
        auto held = pool->malloc(pool->freeBlocksNum());
        ASSERT_TRUE(held.has_value());
        pool->incRef(*held);
        block_tree_cache_detail::ScopeRollback release_held([&] { pool->decRef(*held); });
        backend->releaseReads();
        context->waitDone();
        ASSERT_TRUE(context->localLoadSucceeded());

        EXPECT_TRUE(absl::IsUnavailable(resource.waitForAllocatorLoad()));
        ASSERT_TRUE(resource.cache_reuse_metrics_.report_load_metrics);
        ASSERT_FALSE(resource.cache_reuse_metrics_.load_success);
        ASSERT_TRUE(resource.cache_reuse_metrics_.report_load_wait_latency);
        EXPECT_EQ(resource.curBlocksNum(), 0);
        EXPECT_EQ(stream_->reuseLength(), 0);
        pool->decRef(*held);
        release_held.dismiss();
        ASSERT_TRUE(resource.initKVBlock().ok());
        ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
        EXPECT_EQ(backend->matchCalls(), 1u);
        // Atomic suffix replacement preserves the local prefix on allocation retry.
        EXPECT_EQ(stream_->reuseLength(), 2);
        EXPECT_EQ(stream_->deviceReuseLength(), 2);
        EXPECT_EQ(stream_->remoteReuseLength(), 0);
        EXPECT_FALSE(resource.cache_reuse_metrics_.load_attempted);
        EXPECT_FALSE(resource.cache_reuse_metrics_.report_load_metrics);
        EXPECT_FALSE(resource.cache_reuse_metrics_.report_load_wait_latency);
        EXPECT_EQ(resource.cache_reuse_metrics_.load_prepare_latency_us, 0);
        EXPECT_EQ(resource.cache_reuse_metrics_.load_wait_latency_us, 0);
        EXPECT_TRUE(resource.cache_reuse_metrics_.report_match_to_ready_latency);
    }
}

TEST_F(StreamCacheResourceTest, RemoteReadFailurePublishesOnlyReadyLocalTiersWithCpReuseUnit) {
    for (const auto error : {ErrorCode::DEADLINE_EXCEEDED, ErrorCode::EXECUTION_EXCEPTION}) {
        SCOPED_TRACE(static_cast<int>(error));
        for (bool local_success : {false, true}) {
            SCOPED_TRACE(local_success);
            prepareResourceWithInputTokens(std::vector<int>(16, 1), true, RoleType::PREFILL);
            auto& resource                  = stream_->streamCacheResource();
            cache_manager_->cp_slot_mapper_ = std::make_shared<CPSlotMapper>(0, 2, 2);
            const int reuse_unit            = resource.reuseBlockTokens();
            auto      context         = makeAllocatorLoadContext(3, {Tier::DEVICE, Tier::HOST, Tier::DISK}, false);
            context->backend_pending_ = true;
            ASSERT_TRUE(context->commit());
            stream_->setReuseLength(reuse_unit);
            stream_->setInitialReuseLength(reuse_unit);
            stream_->setLocalReuseLength(reuse_unit);
            resource.allocator_load_context_ = context;
            ASSERT_TRUE(context->completeTransfers(1, true));
            ASSERT_TRUE(context->completeTransfers(1, local_success));
            context->onBackendRead(ErrorInfo(error, "remote read failure"));
            ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
            EXPECT_EQ(stream_->reuseLength(), (local_success ? 3 : 1) * reuse_unit);
            EXPECT_EQ(stream_->hostReuseLength(), local_success ? reuse_unit : 0);
            EXPECT_EQ(stream_->diskReuseLength(), local_success ? reuse_unit : 0);
            EXPECT_EQ(stream_->deviceReuseLength(), reuse_unit);
            EXPECT_EQ(stream_->remoteReuseLength(), 0);
            EXPECT_FALSE(resource.cache_reuse_metrics_.load_success);
            EXPECT_EQ(resource.skip_remote_cache_, error == ErrorCode::DEADLINE_EXCEEDED);
        }
    }
}

TEST_F(StreamCacheResourceTest, StorageMatchDoesNotBlockIndependentAllocation) {
    auto  backend        = prepareStorageBackendResource(/*block_matches=*/true);
    auto& first_resource = stream_->streamCacheResource();
    ASSERT_TRUE(first_resource.initKVBlock().ok());
    backend->waitForMatches(1);

    ResourceContext second_context             = stream_->resourceContext();
    second_context.enable_remote_cache         = true;
    auto second_input                          = std::make_shared<GenerateInput>();
    second_input->input_ids                    = torch::tensor(std::vector<int32_t>{7, 8, 9, 10}, torch::kInt32);
    second_input->generate_config              = std::make_shared<GenerateConfig>();
    second_input->generate_config->reuse_cache = true;
    second_input->generate_config->enable_remote_cache = false;
    ModelConfig model_config;
    model_config.attn_config.tokens_per_block = 2;
    model_config.max_seq_len                  = 2048;
    auto second_stream =
        std::make_shared<NormalGenerateStream>(second_input, model_config, RuntimeConfig{}, second_context, nullptr);
    second_stream->generate_status_->status = StreamState::RUNNING;
    second_stream->streamCacheResource().kvCacheMutable().setBatchCacheKeys(0, {400, 500});

    ASSERT_TRUE(second_stream->streamCacheResource().initKVBlock().ok());
    EXPECT_TRUE(second_stream->streamCacheResource().asyncLoadCache());

    backend->releaseMatches();
    ASSERT_TRUE(first_resource.waitForAllocatorLoad().ok());
    ASSERT_TRUE(second_stream->streamCacheResource().waitForAllocatorLoad().ok());
    // Both requests use the deployment backend; check the count after asynchronous loads finish.
    EXPECT_EQ(backend->matchCalls(), 2u);
}

TEST_F(StreamCacheResourceTest, DeferredResultPublishesOnlyDeviceReadyReuseLength) {
    auto  backend  = prepareStorageBackendResource(/*block_matches=*/true, /*seed_host=*/true);
    auto& resource = stream_->streamCacheResource();

    MallocInfo info;
    info.batch_kv_cache_resource = resource.batch_kv_cache_resource_;
    info.complete_token_ids      = stream_->completeTokenIdsPtr();
    info.reuse_cache             = true;
    info.enable_cache_lookup     = true;
    MallocResult result          = cache_manager_->malloc(info);
    ASSERT_TRUE(result.success);
    backend->waitForMatches(1);
    ASSERT_NE(result.async_context, nullptr);
    EXPECT_EQ(result.reuse_len, 0);

    backend->releaseMatches();
    result.async_context->waitDone();
    ASSERT_TRUE(result.async_context->success());
    cache_manager_->free(FreeInfo{resource.batch_kv_cache_resource_, stream_->completeTokenIdsPtr()});
}

TEST_F(StreamCacheResourceTest, testLoadCacheDone_CompletedAllocatorLoad_ClearsContext) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();

    resource.allocator_load_context_ = makeAllocatorLoadContext(0, {});
    EXPECT_TRUE(resource.asyncLoadCache());
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
    EXPECT_TRUE(resource.loadCacheDone());
}

TEST_F(StreamCacheResourceTest, testAllocatorLoadContextGatesReadinessUntilDone) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();

    auto load_context                = makeAllocatorLoadContext(1, {Tier::HOST});
    resource.allocator_load_context_ = load_context;

    EXPECT_TRUE(resource.asyncLoadCache());
    EXPECT_FALSE(resource.loadCacheDone());
    stream_->recordLoadingCacheStartTime();
    const auto exposed_start_us = currentTimeUs();
    stream_->startCacheExposedWait(exposed_start_us);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT_TRUE(load_context->completeTransfers(1, true));
    const auto completed_us = load_context->completionTimeUs();
    ASSERT_GT(completed_us, exposed_start_us);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    stream_->reportEvent(StreamEvents::CanRun);
    stream_->reportEvent(StreamEvents::LoadInitiated);
    stream_->generate_status_->status = StreamState::LOADING_CACHE;
    EXPECT_EQ(stream_->moveToNext(), StreamState::WAITING);
    EXPECT_EQ(stream_->getTimeInfo().cache_exposed_wait_us, completed_us - exposed_start_us);
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
    EXPECT_FALSE(stream_->hasError());
}

TEST_F(StreamCacheResourceTest, WritebackAccountingWaitsForSuccessfulAllocationAndPersistsPerRequest) {
    prepareResource(true, RoleType::PREFILL);
    auto&        resource = stream_->streamCacheResource();
    MallocResult matched{true, 4};
    matched.reuse_accounting.unaccounted_blocks = {{1, 1}};
    auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
    cache_manager_->coordinator_manager_ = allocator;
    EXPECT_CALL(*allocator, initMallocForCommonLen(testing::_)).WillRepeatedly(testing::Return(matched));
    EXPECT_CALL(*allocator, incrMalloc(testing::_))
        .WillOnce(testing::Return(MallocResult{false, 0, 0, MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED}))
        .WillOnce(testing::Return(MallocResult{true, 0}));
    EXPECT_CALL(*allocator, free(testing::_)).Times(1);

    EXPECT_FALSE(resource.initKVBlock().ok());
    EXPECT_EQ(stream_->writebackFirstUseLength(), 0);
    ASSERT_TRUE(resource.initKVBlock().ok());
    EXPECT_EQ(stream_->initialReuseLength(), 4);
    EXPECT_EQ(stream_->reuseLength(), 4);
    EXPECT_EQ(stream_->writebackFirstUseLength(), 2);
    resource.finalizeReuseAccounting();
    EXPECT_EQ(stream_->writebackFirstUseLength(), 2);
    auto next_request = matched.reuse_accounting;
    EXPECT_EQ(next_request.unaccountedBlocks(2), 1u);
}

TEST_F(StreamCacheResourceTest, WritebackAccountingIsRecomputedAfterClearingAnAttempt) {
    prepareResource(true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    stream_->setInitialReuseLength(4);
    resource.reuse_accounting_.unaccounted_blocks = {{0, 0}, {1, 1}};
    resource.finalizeReuseAccounting();
    ASSERT_EQ(stream_->writebackFirstUseLength(), 4);

    resource.clearCacheReuseState();
    EXPECT_EQ(stream_->writebackFirstUseLength(), 0);
    stream_->setInitialReuseLength(4);
    resource.reuse_accounting_.unaccounted_blocks = {{1, 1}};
    resource.finalizeReuseAccounting();
    EXPECT_EQ(stream_->writebackFirstUseLength(), 2);
}

TEST_F(StreamCacheResourceTest, WritebackAccountingUsesCanonicalCpBlocks) {
    prepareResource(true, RoleType::PREFILL);
    auto& resource                  = stream_->streamCacheResource();
    cache_manager_->cp_slot_mapper_ = std::make_shared<CPSlotMapper>(0, 2, 2);
    ASSERT_EQ(resource.reuseBlockTokens(), 4);
    stream_->setInitialReuseLength(4);
    resource.reuse_accounting_.unaccounted_blocks = {{0, 0}};
    resource.finalizeReuseAccounting();
    EXPECT_EQ(stream_->writebackFirstUseLength(), 4);
    EXPECT_EQ(stream_->initialReuseLength(), 4);
}

TEST_F(StreamCacheResourceTest, SuccessfulReleaseCommitsCacheForPrefillAndDecode) {
    for (const auto role : {RoleType::PREFILL, RoleType::DECODE}) {
        prepareResource(true, role);
        auto& resource = stream_->streamCacheResource();
        ASSERT_TRUE(resource.initKVBlock().ok());
        const auto actual_allocator = cache_manager_->coordinator_manager_;
        auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
        EXPECT_CALL(*allocator, insertIntoCache(testing::_, testing::_))
            .WillOnce(testing::Invoke([&](const InsertInfo& info, size_t& resident_prefix_length) {
                actual_allocator->insertIntoCache(info, resident_prefix_length);
            }));
        EXPECT_CALL(*allocator, free(testing::_)).WillOnce(testing::Invoke([&](const FreeInfo& info) {
            actual_allocator->free(info);
        }));
        cache_manager_->coordinator_manager_ = allocator;
        stream_->generate_status_->status    = StreamState::FINISHED;
        resource.releaseResource();
        cache_manager_->coordinator_manager_ = actual_allocator;
    }
}

TEST_F(StreamCacheResourceTest, WritebackAccountingLoadFailureOnlyCountsSurvivingDevicePrefix) {
    prepareResource(true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    stream_->setInitialReuseLength(2);
    resource.reuse_accounting_.unaccounted_blocks = {{0, 0}, {1, 1}};
    auto context                                         = makeAllocatorLoadContext(2, {Tier::DEVICE, Tier::HOST});
    resource.allocator_load_context_                     = context;
    EXPECT_FALSE(resource.loadCacheDone());
    EXPECT_EQ(stream_->writebackFirstUseLength(), 0);
    ASSERT_TRUE(context->completeTransfers(1, false));
    ASSERT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(stream_->writebackFirstUseLength(), 2);
    EXPECT_EQ(resource.reuse_accounting_.unaccounted_blocks.size(), 1u);
}

TEST_F(StreamCacheResourceTest, testAllocatorLoadSuccessCommitsCompleteReuse) {
    prepareResource(/*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();

    auto load_context = makeAllocatorLoadContext(3, {Tier::DEVICE, Tier::HOST, Tier::DISK}, /*commit=*/false);
    auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
    cache_manager_->coordinator_manager_ = allocator;
    MallocResult matched{true, 2, 0, load_context};
    matched.reuse_accounting.unaccounted_blocks = {{1, 1}, {2, 2}};
    EXPECT_CALL(*allocator, initMallocForCommonLen(testing::_)).WillOnce(testing::Return(matched));
    EXPECT_CALL(*allocator, incrMalloc(testing::_)).WillOnce(testing::Return(MallocResult{true, 0}));

    ASSERT_TRUE(resource.initKVBlock().ok());
    EXPECT_EQ(stream_->reuseLength(), 2);
    EXPECT_EQ(stream_->hostReuseLength(), 0);
    EXPECT_EQ(stream_->diskReuseLength(), 0);

    EXPECT_EQ(stream_->writebackFirstUseLength(), 0);

    EXPECT_TRUE(load_context->completeTransfers(1, true));
    EXPECT_TRUE(load_context->completeTransfers(1, true));
    ASSERT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(stream_->reuseLength(), 6);
    EXPECT_EQ(stream_->initialReuseLength(), 6);
    EXPECT_EQ(stream_->localReuseLength(), 6);
    EXPECT_EQ(stream_->hostReuseLength(), 2);
    EXPECT_EQ(stream_->diskReuseLength(), 2);
    EXPECT_EQ(stream_->deviceReuseLength(), 2);
    EXPECT_EQ(stream_->writebackFirstUseLength(), 4);
    EXPECT_EQ(resource.reuse_accounting_.unaccounted_blocks.size(), 2u);
}

TEST_F(StreamCacheResourceTest, testInitRejectsSuccessfulNonLoadAllocatorContext) {
    prepareResource(/*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();

    auto context   = std::make_shared<CompletedAsyncContext>(ErrorInfo::OkStatus());
    auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
    cache_manager_->coordinator_manager_ = allocator;
    EXPECT_CALL(*allocator, initMallocForCommonLen(testing::_))
        .WillOnce(testing::Return(MallocResult{true, /*reuse_len=*/0, 0, context}));
    EXPECT_CALL(*allocator, incrMalloc(testing::_)).WillOnce(testing::Return(MallocResult{true, 0}));
    EXPECT_CALL(*allocator, free(testing::_)).Times(1);

    EXPECT_FALSE(resource.initKVBlock().ok());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
}

TEST_F(StreamCacheResourceTest, testAllocatorLoadSuccessUsesCpGroupPolicyReuseUnit) {
    auto                          cache_config = init_config();
    std::vector<CacheGroupPolicy> policies;
    for (const auto& group : cache_config.topology().groups()) {
        policies.push_back(group.policy);
    }
    ASSERT_EQ(policies.size(), 1u);
    policies.front().cp_mapping = CpBlockMappingMode::NONE;
    test::setTestGroupPolicies(cache_config, policies);
    prepareResourceWithCacheConfig(cache_config, {1, 2, 3, 4, 5, 6}, /*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();

    cache_manager_->cp_slot_mapper_ = std::make_shared<CPSlotMapper>(/*cp_rank=*/0, /*cp_size=*/2, /*block_size=*/2);
    auto load_context               = makeAllocatorLoadContext(2, {Tier::DEVICE, Tier::HOST}, /*commit=*/false);
    auto allocator    = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
    cache_manager_->coordinator_manager_ = allocator;
    EXPECT_CALL(*allocator, initMallocForCommonLen(testing::_))
        .WillOnce(testing::Return(MallocResult{true, /*reuse_len=*/2, 0, load_context}));
    EXPECT_CALL(*allocator, incrMalloc(testing::_)).WillOnce(testing::Return(MallocResult{true, 0}));

    ASSERT_TRUE(resource.initKVBlock().ok());
    EXPECT_EQ(stream_->reuseLength(), 2);
    EXPECT_TRUE(load_context->completeTransfers(1, true));
    ASSERT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(stream_->reuseLength(), 4);
    EXPECT_EQ(stream_->initialReuseLength(), 4);
    EXPECT_EQ(stream_->localReuseLength(), 4);
    EXPECT_EQ(stream_->hostReuseLength(), 2);
    EXPECT_EQ(stream_->deviceReuseLength(), 2);
}

TEST_F(StreamCacheResourceTest, PrefillPublicationKeepsAllCompletedLogicalKeysUnderCp) {
    auto                          config = test::makeSimpleHybridMhaCacheConfig(4, 9, 2, DataType::TYPE_FP16);
    std::vector<CacheGroupPolicy> policies;
    for (const auto& group : config.groups()) {
        auto policy = group.policy;
        if (policy.group_type == CacheGroupType::FULL) {
            policy.cp_mapping = CpBlockMappingMode::BLOCK_ROUND_ROBIN;
        }
        policies.push_back(policy);
    }
    test::setTestGroupPolicies(config, policies);
    prepareResourceWithCacheConfig(config, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, true, RoleType::PREFILL);
    const auto linear_group = static_cast<int>(config.topology().groupIdForTag("linear"));
    cache_manager_->config_.linear_replay =
        LinearReplayPlan::create({linear_group}, 1, 4, {1, 1}, {1, 1}, false, DataType::TYPE_FP16, 1);
    const auto mapper               = std::make_shared<CPSlotMapper>(0, 2, 2);
    cache_manager_->cp_slot_mapper_ = mapper;
    auto&               resource    = stream_->streamCacheResource();
    const CacheKeysType keys{101, 102, 103, 104, 105};
    resource.kvCacheMutable().setBatchCacheKeys(0, keys);
    auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
    cache_manager_->coordinator_manager_ = allocator;
    EXPECT_CALL(*allocator, insertIntoCache(testing::_, testing::_)).WillOnce([&](const InsertInfo& info, size_t&) {
        EXPECT_EQ(info.batch_kv_cache_resource->cacheKeys(0), (CacheKeysType{101, 102, 103, 104}));
        EXPECT_EQ(mapper->canonicalCacheKeys(info.batch_kv_cache_resource->cacheKeys(0)), (CacheKeysType{102, 104}));
    });

    resource.publishPrefillCache(9);
    EXPECT_EQ(resource.cacheKeys(0), keys);
}

TEST_F(StreamCacheResourceTest, testAllocatorLoadPendingPublishesZeroDeviceReadyReuse) {
    prepareResource(/*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    stream_->setReuseLength(2);
    stream_->setMtpTokenIndex(2);
    stream_->setInitialReuseLength(2);
    stream_->setLocalReuseLength(6);
    stream_->setHostReuseLength(2);
    stream_->setDiskReuseLength(2);

    auto load_context = makeAllocatorLoadContext(1, {Tier::HOST}, /*commit=*/false);
    auto allocator    = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
    cache_manager_->coordinator_manager_ = allocator;
    EXPECT_CALL(*allocator, initMallocForCommonLen(testing::_))
        .WillOnce(testing::Return(MallocResult{true, /*reuse_len=*/0, 0, load_context}));
    EXPECT_CALL(*allocator, incrMalloc(testing::_)).WillOnce(testing::Return(MallocResult{true, 0}));

    ASSERT_TRUE(resource.initKVBlock().ok());
    EXPECT_EQ(resource.allocator_load_context_, load_context);
    EXPECT_EQ(stream_->reuseLength(), 0);
    EXPECT_EQ(stream_->initialReuseLength(), 0);
    EXPECT_EQ(stream_->localReuseLength(), 0);
    EXPECT_EQ(stream_->deviceReuseLength(), 0);
    EXPECT_EQ(stream_->hostReuseLength(), 0);
    EXPECT_EQ(stream_->diskReuseLength(), 0);
}

TEST_F(StreamCacheResourceTest, testPrefillAllocatorLoadFailureKeepsDeviceReadyReuse) {
    prepareResource(/*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    stream_->setReuseLength(2);
    stream_->setMtpTokenIndex(2);
    stream_->setInitialReuseLength(2);
    stream_->setLocalReuseLength(2);
    resource.allocator_load_context_ = std::make_shared<ImmediateAllocatorContext>(false);

    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
    EXPECT_EQ(stream_->reuseLength(), 2);
    EXPECT_EQ(stream_->initialReuseLength(), 2);
    EXPECT_EQ(stream_->localReuseLength(), 2);
    EXPECT_EQ(stream_->deviceReuseLength(), 2);
    EXPECT_EQ(stream_->hostReuseLength(), 0);
    EXPECT_EQ(stream_->diskReuseLength(), 0);
    EXPECT_FALSE(stream_->hasError());
}

TEST_F(StreamCacheResourceTest, ChunkedPrefillLoadFailureRejectsOnlyForLinearSuffixHole) {
    auto config                    = test::makeSimpleHybridMhaCacheConfig(4, 16, 2, DataType::TYPE_FP16);
    config.reuse_cache_tail_blocks = 6;
    // The ready prefix ends at slot 1. Slot 0 can be sparse, but slot 2 is the next checkpoint.
    for (const size_t pos : {0u, 2u}) {
        SCOPED_TRACE(pos);
        prepareResourceWithCacheConfig(config, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, true, RoleType::PREFILL);
        auto& resource = stream_->streamCacheResource();
        stream_->setChunkSize(2);
        ASSERT_TRUE(resource.initKVBlock().ok());
        auto&       batch = resource.kvCacheMutable();
        const auto& pool =
            cache_manager_->coordinator_manager_->groupBlockPools()[config.topology().groupIdForTag("linear")];
        for (int row = 0; row < batch.batchSize(); ++row) {
            auto& ids = batch.mutableBlockIds(row, "linear");
            ASSERT_EQ(ids.blocks().size(), 6u);
            const auto block = ids.blocks()[pos];
            ASSERT_GT(block, 0);
            ids.setAt(pos, NULL_BLOCK_IDX);
            pool->decRef(block);
        }
        const auto original = batch.blocks(0, "linear");

        auto context = makeAllocatorLoadContext(4, {Tier::DEVICE, Tier::DEVICE, Tier::HOST, Tier::HOST}, false, 2, 4);
        ASSERT_TRUE(context->commit());
        ASSERT_TRUE(context->completeTransfers(2, false, Tier::HOST));
        resource.allocator_load_context_ = context;
        stream_->reportEvent(StreamEvents::CanRun);
        stream_->reportEvent(StreamEvents::LoadInitiated);
        stream_->generate_status_->status = StreamState::LOADING_CACHE;

        ASSERT_EQ(stream_->moveToNext(), StreamState::WAITING);
        EXPECT_TRUE(resource.reuseCache());
        EXPECT_TRUE(stream_->hasEvent(StreamEvents::LoadInitiated));
        if (pos == 0) {
            ASSERT_FALSE(stream_->hasError());
            EXPECT_EQ(stream_->reuseLength(), 4);
            EXPECT_EQ(batch.blocks(0, "linear"), original);
            EXPECT_EQ(stream_->moveToNext(), StreamState::RUNNING);
            stream_->releaseResource();
        } else {
            ASSERT_TRUE(stream_->hasError());
            EXPECT_EQ(stream_->statusInfo().code(), ErrorCode::MALLOC_FAILED);
            EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
            EXPECT_EQ(resource.curBlocksNum(), 0);
        }
    }
}

TEST_F(StreamCacheResourceTest, testPrefillLoadTimeoutDetachesFrozenSuffixAndRecomputes) {
    prepareResource(/*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    const auto original = resource.kvCache().blocks(0, "default");
    ASSERT_EQ(original.size(), 3u);
    const auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();
    pool->freezeBlock(original[1]);
    stream_->setReuseLength(2);
    stream_->setInitialReuseLength(2);
    stream_->setLocalReuseLength(2);
    resource.allocator_load_context_ =
        std::make_shared<CompletedAsyncContext>(ErrorInfo(ErrorCode::DEADLINE_EXCEEDED, "KVCM read timed out"));

    EXPECT_TRUE(resource.waitForAllocatorLoad().ok());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
    EXPECT_FALSE(stream_->hasError());
    EXPECT_EQ(stream_->reuseLength(), 2);
    EXPECT_EQ(stream_->deviceReuseLength(), 2);
    EXPECT_NE(resource.kvCache().blocks(0, "default")[1], original[1]);
    EXPECT_TRUE(pool->isFrozen(original[1]));
    EXPECT_TRUE(resource.cache_reuse_metrics_.report_load_metrics);
    EXPECT_FALSE(resource.cache_reuse_metrics_.load_success);
}

TEST_F(StreamCacheResourceTest, testPrefillLoadFailureDetachesSharedSuffix) {
    for (bool cache_owned : {false, true}) {
        SCOPED_TRACE(cache_owned);
        prepareResource(/*reuse_cache=*/true, RoleType::PREFILL);
        auto& resource = stream_->streamCacheResource();
        ASSERT_TRUE(resource.initKVBlock().ok());
        auto&      batch    = resource.kvCacheMutable();
        const auto original = batch.blocks(0, "default");
        ASSERT_EQ(original.size(), 3u);
        const auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();
        // Keep the device-ready prefix shared; only the writable suffix must detach.
        pool->incTreeRef(original[0], BlockTreeRefType::CACHE);
        if (cache_owned) {
            pool->incTreeRef(original[1], BlockTreeRefType::CACHE);
        } else {
            pool->incRef(original[1]);  // Another request joined the failed load.
        }
        stream_->setReuseLength(2);
        stream_->setInitialReuseLength(2);
        stream_->setLocalReuseLength(2);
        resource.allocator_load_context_ = std::make_shared<ImmediateAllocatorContext>(false);

        ASSERT_TRUE(resource.loadCacheDone());
        EXPECT_FALSE(stream_->hasError());
        EXPECT_EQ(stream_->reuseLength(), 2);
        const auto replacement = batch.blocks(0, "default")[1];
        EXPECT_NE(replacement, original[1]);
        for (int b = 0; b < batch.batchSize(); ++b) {
            EXPECT_EQ(batch.blocks(b, "default")[0], original[0]);
            EXPECT_EQ(batch.blocks(b, "default")[1], replacement);
            EXPECT_EQ(batch.blocks(b, "default")[2], original[2]);
            EXPECT_EQ(batch.mutableBlockIds(b, "default").kernelBlocks()[1], replacement);
        }
        EXPECT_EQ(pool->refCount(original[1]), 1u);
        EXPECT_EQ(pool->refCount(replacement), batch.batchSize());
        pool->decTreeRef(original[0], BlockTreeRefType::CACHE);
        if (cache_owned) {
            pool->decTreeRef(original[1], BlockTreeRefType::CACHE);
        } else {
            pool->decRef(original[1]);
        }
        stream_->releaseResource();
        EXPECT_EQ(cache_manager_->freeBlocksNum(), 8u);
    }
}

TEST_F(StreamCacheResourceTest, HostSuccessDiskFailureKeepsJointPrefixAndDetachesOnlySuffix) {
    prepareResourceWithInputTokens({1, 2, 3, 4, 5, 6, 7, 8}, true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    auto&      batch    = resource.kvCacheMutable();
    const auto original = batch.blocks(0, "default");
    ASSERT_EQ(original.size(), 4u);
    const auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();
    for (const auto block : original) {
        pool->incTreeRef(block, BlockTreeRefType::CACHE);
    }
    stream_->setReuseLength(2);
    stream_->setInitialReuseLength(2);
    stream_->setLocalReuseLength(2);
    auto context = makeAllocatorLoadContext(4, {Tier::DEVICE, Tier::HOST, Tier::DISK, Tier::HOST}, false, 1, 2);
    ASSERT_TRUE(context->commit());
    ASSERT_TRUE(context->completeTransfers(2, true, Tier::HOST));
    EXPECT_FALSE(context->done());
    ASSERT_TRUE(context->completeTransfers(1, false, Tier::DISK));
    ASSERT_EQ(context->deviceReadyBlocks(), 2u);
    resource.allocator_load_context_ = context;

    ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
    EXPECT_EQ(stream_->reuseLength(), 4);
    EXPECT_EQ(stream_->initialReuseLength(), 4);
    EXPECT_EQ(stream_->localReuseLength(), 4);
    EXPECT_EQ(stream_->deviceReuseLength(), 2);
    EXPECT_EQ(stream_->hostReuseLength(), 2);
    EXPECT_EQ(stream_->diskReuseLength(), 0);
    EXPECT_EQ(batch.cacheResource(0).deviceReuseBlockNum(), 1u);
    EXPECT_EQ(batch.cacheResource(0).memoryReuseBlockNum(), 1u);
    EXPECT_EQ(batch.cacheResource(0).diskReuseBlockNum(), 0u);
    EXPECT_FALSE(resource.cache_reuse_metrics_.load_success);
    for (size_t index = 0; index < original.size(); ++index) {
        EXPECT_EQ(batch.blocks(0, "default")[index] == original[index], index < 2);
        pool->decTreeRef(original[index], BlockTreeRefType::CACHE);
    }
    stream_->releaseResource();
    EXPECT_EQ(cache_manager_->freeBlocksNum(), 8u);
}

TEST_F(StreamCacheResourceTest, HostSuccessDiskFailureUsesJointPrefixWithCpReuseUnit) {
    prepareResourceWithInputTokens(std::vector<int>(16, 1), true, RoleType::PREFILL);
    cache_manager_->cp_slot_mapper_ = std::make_shared<CPSlotMapper>(0, 2, 2);
    auto&     resource              = stream_->streamCacheResource();
    const int unit                  = resource.reuseBlockTokens();
    stream_->setReuseLength(unit);
    auto context = makeAllocatorLoadContext(4, {Tier::DEVICE, Tier::HOST, Tier::DISK, Tier::HOST}, false, 1, 2);
    ASSERT_TRUE(context->commit());
    ASSERT_TRUE(context->completeTransfers(1, false, Tier::DISK));
    EXPECT_FALSE(context->done());
    ASSERT_TRUE(context->completeTransfers(2, true, Tier::HOST));
    resource.allocator_load_context_ = context;
    ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
    EXPECT_EQ(stream_->reuseLength(), 2 * unit);
    EXPECT_EQ(stream_->deviceReuseLength(), unit);
    EXPECT_EQ(stream_->hostReuseLength(), unit);
    EXPECT_EQ(stream_->diskReuseLength(), 0);
}

TEST_F(StreamCacheResourceTest, testPrefillLoadFailureDetachShortfallRearmsAllocation) {
    prepareResource(/*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    const auto blocks = resource.kvCache().blocks(0, "default");
    const auto pool   = cache_manager_->coordinator_manager_->groupBlockPools().front();
    pool->incTreeRef(blocks[1], BlockTreeRefType::CACHE);
    pool->incTreeRef(blocks[2], BlockTreeRefType::CACHE);
    // Leave room for only one of the two replacements; the batch cannot fit.
    auto held_blocks = pool->malloc(pool->freeBlocksNum() - 1);
    ASSERT_TRUE(held_blocks.has_value());
    pool->incRef(*held_blocks);
    stream_->setReuseLength(2);
    resource.allocator_load_context_ = std::make_shared<ImmediateAllocatorContext>(false);
    stream_->reportEvent(StreamEvents::CanRun);
    stream_->reportEvent(StreamEvents::LoadInitiated);
    stream_->generate_status_->status = StreamState::LOADING_CACHE;

    EXPECT_EQ(stream_->moveToNext(), StreamState::WAITING);
    EXPECT_FALSE(stream_->hasEvent(StreamEvents::LoadInitiated));
    EXPECT_FALSE(stream_->hasError());
    EXPECT_EQ(resource.curBlocksNum(), 0);
    EXPECT_EQ(stream_->reuseLength(), 0);
    EXPECT_EQ(resource.mallocFailedTimes(), 1);
    EXPECT_EQ(pool->refCount(blocks[1]), 1u);
    EXPECT_EQ(pool->refCount(blocks[2]), 1u);
    EXPECT_EQ(pool->freeBlocksNum(), 2u);  // Unused free block plus released prefix.
    pool->decRef(*held_blocks);
    pool->decTreeRef(blocks[1], BlockTreeRefType::CACHE);
    pool->decTreeRef(blocks[2], BlockTreeRefType::CACHE);
    EXPECT_EQ(cache_manager_->freeBlocksNum(), 8u);
    ASSERT_TRUE(resource.initKVBlock().ok());
}

TEST_F(StreamCacheResourceTest, testPrefillMaterializationShortfallRearmsAllocatorLoad) {
    startKmonServiceStatus(nullptr);
    setKmonServiceServing(true);
    struct StopTestMetrics {
        ~StopTestMetrics() {
            stopKmonServiceStatus();
        }
    } stop_test_metrics;

    auto backend  = prepareStorageBackendResource(/*block_matches=*/false, /*seed_host=*/false, RoleType::PREFILL);
    auto tags     = kmonTagsWithServiceStatus(nullptr);
    auto reporter = std::make_shared<kmonitor::MetricsReporter>("", "", tags);
    stream_->setMetricsReporter(reporter);
    auto* metrics = reporter->getMetricsGroup<RtpLLMCacheOperationMetrics>();
    ASSERT_NE(metrics, nullptr);
    ASSERT_NE(metrics->malloc_retry_qps_metric, nullptr);
    auto expect_retry_qps = [&](double expected) {
        auto* series = metrics->malloc_retry_qps_metric->DeclareMetric(&tags);
        ASSERT_NE(series, nullptr);
        kmonitor::MetricsRecord record(nullptr, nullptr, 0);
        series->Snapshot(&record, 1000);
        EXPECT_TRUE(metrics->malloc_retry_qps_metric->UndeclareMetric(series));
        ASSERT_EQ(record.Values().size(), 1u);
        EXPECT_DOUBLE_EQ(std::stod(record.Values().front()->Value()), expected);
    };
    auto& resource = stream_->streamCacheResource();
    ASSERT_EQ(resource.resourceContext().role_type, RoleType::PREFILL);

    struct LoadCounts {
        size_t commits = 0;
        size_t aborts  = 0;
    };
    auto counts      = std::make_shared<LoadCounts>();
    auto coordinator = std::make_shared<LoadContextCoordinator>(
        [counts](const std::shared_ptr<LoadAsyncContext>&) {
            ++counts->commits;
            return true;
        },
        [counts](LoadAsyncContext&) { ++counts->aborts; });
    StorageRequest request{std::make_shared<CacheKeysType>(CacheKeysType{1234}), {{{"default", NULL_BLOCK_IDX}}}};
    auto           context = coordinator->create({}, {}, {}, 0, 0, 0, {}, backend, std::move(request));
    ASSERT_NE(context, nullptr);
    context->setMatchCallback(
        [](LoadAsyncContext&, size_t) { return LoadMatchResult{false, MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED}; });

    resource.allocator_load_context_ = context;
    stream_->reportEvent(StreamEvents::CanRun);
    stream_->reportEvent(StreamEvents::LoadInitiated);
    stream_->generate_status_->status = StreamState::LOADING_CACHE;
    resource.malloc_failed_times_     = 9;
    EXPECT_FALSE(resource.loadCacheDone());
    EXPECT_FALSE(resource.loadCacheDone());
    ASSERT_NO_FATAL_FAILURE(expect_retry_qps(0));
    context->startBackendMatch();
    context->waitDone();
    ASSERT_FALSE(context->success());

    EXPECT_EQ(stream_->moveToNext(), StreamState::WAITING);
    // Admission ownership belongs to the scheduler: ordinary loading streams
    // clear CanRun when they move back to WAITING, while explicit groups keep
    // their admission and retry in the group lane.
    EXPECT_TRUE(stream_->hasEvent(StreamEvents::CanRun));
    EXPECT_FALSE(stream_->hasEvent(StreamEvents::LoadInitiated));
    EXPECT_FALSE(stream_->hasError());
    EXPECT_EQ(resource.mallocFailedTimes(), 10);
    ASSERT_NO_FATAL_FAILURE(expect_retry_qps(1));
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_TRUE(resource.loadCacheDone());
    ASSERT_NO_FATAL_FAILURE(expect_retry_qps(0));
    EXPECT_EQ(counts->commits, 0u);
    EXPECT_EQ(counts->aborts, 1u);

    auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
    cache_manager_->coordinator_manager_ = allocator;
    EXPECT_CALL(*allocator, initMallocForCommonLen(testing::_))
        .WillOnce(testing::Invoke([](const MallocInfo& info) -> MallocResult {
            EXPECT_FALSE(info.verbose);
            return {true, 0};
        }));
    EXPECT_CALL(*allocator, incrMalloc(testing::_))
        .WillOnce(testing::Invoke([](const MallocInfo& info) -> MallocResult {
            info.batch_kv_cache_resource->mutableBlockIds(0, "default").assign({1});
            return {true, 0};
        }));

    EXPECT_EQ(stream_->moveToNext(), StreamState::RUNNING);
    EXPECT_TRUE(stream_->hasEvent(StreamEvents::LoadInitiated));
    ASSERT_NO_FATAL_FAILURE(expect_retry_qps(0));
    EXPECT_EQ(resource.curBlocksNum(), 1);
    coordinator->shutdown();
}

TEST_F(StreamCacheResourceTest, testPrefillPermanentMaterializationOrCommitFailureTerminates) {
    for (bool commit_failure : {false, true}) {
        SCOPED_TRACE(commit_failure ? "coordinator commit failure" : "permanent materialization failure");
        auto  backend  = prepareStorageBackendResource(/*block_matches=*/false, /*seed_host=*/false, RoleType::PREFILL);
        auto& resource = stream_->streamCacheResource();
        ASSERT_EQ(resource.resourceContext().role_type, RoleType::PREFILL);

        auto coordinator = std::make_shared<LoadContextCoordinator>(
            [commit_failure](const std::shared_ptr<LoadAsyncContext>&) { return !commit_failure; },
            [](LoadAsyncContext&) {});
        StorageRequest request{std::make_shared<CacheKeysType>(CacheKeysType{5678}), {{{"default", NULL_BLOCK_IDX}}}};
        auto           context = coordinator->create({}, {}, {}, 0, 0, 0, {}, backend, std::move(request));
        ASSERT_NE(context, nullptr);
        if (commit_failure) {
            context->setMatchCallback([](LoadAsyncContext& current, size_t) { return current.commit(); });
        } else {
            context->setMatchCallback([](LoadAsyncContext&, size_t) {
                return LoadMatchResult{false, MallocStatus::PERMANENT_RESOURCE_EXHAUSTED};
            });
        }

        resource.allocator_load_context_ = context;
        stream_->reportEvent(StreamEvents::CanRun);
        stream_->reportEvent(StreamEvents::LoadInitiated);
        stream_->generate_status_->status = StreamState::LOADING_CACHE;
        context->startBackendMatch();
        context->waitDone();
        if (commit_failure) {
            ASSERT_EQ(context->mallocStatus(), MallocStatus::INTERNAL_ERROR);
        }

        EXPECT_EQ(stream_->moveToNext(), StreamState::WAITING);
        EXPECT_TRUE(stream_->hasError());
        EXPECT_EQ(resource.curBlocksNum(), 0);
        EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
        coordinator->shutdown();
    }
}

TEST_F(StreamCacheResourceTest, testPrefillWaitForAllocatorLoadFailureKeepsDeviceReadyReuse) {
    prepareResource(/*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    stream_->setReuseLength(2);
    stream_->setMtpTokenIndex(2);
    stream_->setInitialReuseLength(2);
    stream_->setLocalReuseLength(2);
    resource.allocator_load_context_ = std::make_shared<ImmediateAllocatorContext>(false);

    EXPECT_TRUE(resource.waitForAllocatorLoad().ok());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
    EXPECT_EQ(stream_->reuseLength(), 2);
    EXPECT_EQ(stream_->deviceReuseLength(), 2);
    EXPECT_FALSE(stream_->hasError());
}

TEST_F(StreamCacheResourceTest, testAllocatorLoadFailureIsTerminal) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();
    stream_->setReuseLength(2);
    stream_->setMtpTokenIndex(2);
    stream_->setInitialReuseLength(2);
    stream_->setLocalReuseLength(2);

    resource.allocator_load_context_ = std::make_shared<CompletedAsyncContext>(
        ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "original allocator failure"));
    EXPECT_TRUE(resource.asyncLoadCache());
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
    EXPECT_TRUE(stream_->hasError());
    EXPECT_EQ(stream_->statusInfo().code(), ErrorCode::MALLOC_FAILED);
    EXPECT_EQ(stream_->statusInfo().ToString(), "allocator load failed: original allocator failure");
    EXPECT_TRUE(resource.allocator_load_error_.ok());
    EXPECT_EQ(stream_->reuseLength(), 0);
    EXPECT_EQ(stream_->initialReuseLength(), 0);
    EXPECT_EQ(stream_->localReuseLength(), 0);
    EXPECT_EQ(stream_->deviceReuseLength(), 0);
}

TEST_F(StreamCacheResourceTest, testAllocatorLoadTimeoutPreservesDeadlineStatus) {
    for (const auto role : {RoleType::DECODE, RoleType::PDFUSION}) {
        SCOPED_TRACE(static_cast<int>(role));
        prepareResource(/*reuse_cache=*/true, role);
        auto& resource = stream_->streamCacheResource();
        resource.allocator_load_context_ =
            std::make_shared<CompletedAsyncContext>(ErrorInfo(ErrorCode::DEADLINE_EXCEEDED, "KVCM read timed out"));

        const auto status = resource.waitForAllocatorLoad();
        EXPECT_TRUE(absl::IsDeadlineExceeded(status));
        EXPECT_NE(std::string(status.message()).find("KVCM read timed out"), std::string::npos);
        EXPECT_EQ(resource.allocator_load_context_, nullptr);
        EXPECT_TRUE(resource.cache_reuse_metrics_.report_load_metrics);
        EXPECT_FALSE(resource.cache_reuse_metrics_.load_success);
    }
}

TEST_F(StreamCacheResourceTest, testLoadCacheDoneTimeoutReportsLoadCacheTimeout) {
    prepareResource(/*reuse_cache=*/true, RoleType::DECODE);
    auto& resource = stream_->streamCacheResource();
    resource.allocator_load_context_ =
        std::make_shared<CompletedAsyncContext>(ErrorInfo(ErrorCode::DEADLINE_EXCEEDED, "KVCM read timed out"));

    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_TRUE(stream_->hasError());
    EXPECT_EQ(stream_->statusInfo().code(), ErrorCode::LOAD_CACHE_TIMEOUT);
    EXPECT_NE(stream_->statusInfo().ToString().find("KVCM read timed out"), std::string::npos);
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
}

TEST_F(StreamCacheResourceTest, testAllocatorLoadFailureWaitsForP2PCancelBeforeTerminal) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();

    resource.allocator_load_context_ = std::make_shared<CompletedAsyncContext>(
        ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "original allocator failure"));
    auto matched_resource = std::make_shared<KVCacheResource>();
    auto p2p_context      = std::make_shared<P2PConnectorAsyncReadContext>(
        matched_resource, "tree-load-failure", nullptr, /*lease_query_timeout_ms=*/1000);
    resource.p2p_load_context_ = p2p_context;

    EXPECT_FALSE(resource.loadCacheDone());
    EXPECT_TRUE(resource.p2p_cancel_requested_);
    EXPECT_EQ(resource.p2p_load_context_, p2p_context);
    EXPECT_FALSE(stream_->hasError());

    // Cancellation completion alone is insufficient while the Decode target
    // lease still reports an in-flight transfer.
    p2p_context->cancel(nullptr);
    ASSERT_TRUE(p2p_context->done());
    p2p_context->lease_hold_pending_.store(true);
    EXPECT_FALSE(resource.loadCacheDone());
    EXPECT_FALSE(stream_->hasError());

    p2p_context->lease_hold_pending_.store(false);
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(resource.p2p_load_context_, nullptr);
    EXPECT_TRUE(stream_->hasError());
    EXPECT_EQ(stream_->statusInfo().code(), ErrorCode::MALLOC_FAILED);
    EXPECT_EQ(stream_->statusInfo().ToString(), "allocator load failed: original allocator failure");
    EXPECT_TRUE(resource.allocator_load_error_.ok());
}

TEST_F(StreamCacheResourceTest, testP2PLoadFailureIsTerminalWithOrWithoutTransfer) {
    for (bool needs_transfer : {false, true}) {
        SCOPED_TRACE(needs_transfer ? "transfer failure" : "no-transfer StartLoad failure");
        prepareResource(/*reuse_cache=*/true);
        auto& resource = stream_->streamCacheResource();

        auto       matched_resource     = std::make_shared<KVCacheResource>();
        const auto local_covered_blocks = resource.batch_kv_cache_resource_->cacheResource(0).deviceReuseBlockNum();
        matched_resource->cacheKeys().resize(local_covered_blocks + (needs_transfer ? 1 : 0), 1);
        auto load_context = std::make_shared<P2PConnectorAsyncReadContext>(
            matched_resource, "test-p2p-load-failure", nullptr, /*lease_query_timeout_ms=*/0);
        const auto error_code = needs_transfer ? ErrorCode::P2P_CONNECTOR_WORKER_READ_FAILED :
                                                 ErrorCode::P2P_CONNECTOR_LOAD_FROM_PREFILL_FAILED;
        load_context->markStartFailed(ErrorInfo(error_code, "injected P2P load failure"));
        resource.p2p_load_context_ = load_context;

        EXPECT_TRUE(resource.loadCacheDone());
        EXPECT_EQ(resource.p2p_load_context_, nullptr);
        EXPECT_TRUE(stream_->hasError());
        if (needs_transfer) {
            EXPECT_EQ(stream_->statusInfo().code(), error_code);
        }
    }
}

TEST_F(StreamCacheResourceTest, testP2PPrefillRegistrationFailureIsTerminal) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();

    resource.p2p_load_context_ = std::make_shared<CompletedAsyncContext>(
        ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED, "injected Prefill registration failure"));

    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(resource.p2p_load_context_, nullptr);
    EXPECT_TRUE(stream_->hasError());
}

TEST_F(StreamCacheResourceTest, testP2PFirstTokenEnqueuesDecodeDuplicateForSuppression) {
    for (bool variable_beams : {false, true}) {
        SCOPED_TRACE(variable_beams ? "variable beams starting at one" : "greedy");
        prepareResource(/*reuse_cache=*/true, RoleType::DECODE);
        stream_->generateConfig()->pd_separation = true;
        if (variable_beams) {
            stream_->generateConfig()->variable_num_beams = {1, 2};
            ASSERT_FALSE(stream_->usesBeamSearchTokenLayoutForCurrentStep());
        }

        auto& resource         = stream_->streamCacheResource();
        auto  matched_resource = std::make_shared<KVCacheResource>();
        matched_resource->cacheKeys().push_back(1);
        auto broadcast_result                        = std::make_shared<P2PBroadcastClient::Result>("first-token");
        auto server_result                           = std::make_shared<DecodeLoadHelper::Result>();
        server_result->done_                         = true;
        server_result->success_                      = true;
        server_result->side_channel_payload.has_data = true;
        server_result->side_channel_payload.has_first_token = true;
        server_result->side_channel_payload.first_token_id  = 7;
        auto context = std::make_shared<P2PConnectorAsyncReadContext>(matched_resource,
                                                                      broadcast_result,
                                                                      server_result,
                                                                      std::make_shared<P2PConnectorMetricsCollector>(),
                                                                      /*lease_query_timeout_ms=*/0,
                                                                      /*no_transfer=*/true);
        context->checkDone();
        ASSERT_TRUE(context->success());
        resource.p2p_load_context_  = context;
        const size_t old_seq_length = stream_->seqLength();
        const size_t old_output_pos = stream_->last_output_pos_;
        ASSERT_TRUE(resource.loadCacheDone());
        EXPECT_EQ(stream_->seqLength(), old_seq_length + 1);
        EXPECT_EQ(stream_->last_output_pos_, old_output_pos + 1);
        EXPECT_EQ(stream_->last_output_pos_, stream_->seqLength());
        EXPECT_TRUE(stream_->hasOutput());
        ASSERT_FALSE(stream_->completeTokenIdsVec(0).empty());
        EXPECT_EQ(stream_->completeTokenIdsVec(0).back(), 7);
    }
}

TEST_F(StreamCacheResourceTest, testP2PDsparkHandoffAcceptsAbsentAndZeroElementTensors) {
    for (int shape_case : {0, 1, 2}) {
        SCOPED_TRACE(shape_case);
        prepareResource(/*reuse_cache=*/true, RoleType::DECODE);
        stream_->generateConfig()->pd_separation = true;
        stream_->setSpEditRun(true);
        ASSERT_FALSE(stream_->disableSpRun());
        P2PConnectorStartLoadResponsePB response;
        auto*                           payload = response.mutable_payload();
        payload->set_has_first_generate_token(true);
        payload->set_first_generate_token_id(7);
        if (shape_case != 0) {
            for (const char* name : {"propose_probs", "propose_hidden"}) {
                auto* tensor = (*payload->mutable_tensors())[name].mutable_tensor();
                tensor->set_data_type(TensorPB::FP32);
                if (shape_case == 2) {
                    tensor->add_shape(2);
                }
                tensor->add_shape(0);
            }
        }
        completeP2PSideChannel(std::move(response));
        ASSERT_FALSE(stream_->hasError());
        EXPECT_EQ(stream_->seqLength(), stream_->inputLength() + 1);
        EXPECT_EQ(stream_->reuseLength(), stream_->seqLength() - 1);
        EXPECT_EQ(stream_->getMtpTokenIndex(), stream_->seqLength() - 1);
        EXPECT_FALSE(stream_->sp_edit_run_);
        EXPECT_FALSE(stream_->contain_propose_token_);
        EXPECT_TRUE(stream_->getProposeToken().empty());
        EXPECT_EQ(stream_->getSPOutputBuffer(), nullptr);
    }
}

TEST_F(StreamCacheResourceTest, testP2PHandoffRejectsIncompleteProposalAndMalformedTensor) {
    for (int invalid_case : {0, 1, 2, 3}) {
        SCOPED_TRACE(invalid_case);
        prepareResource(/*reuse_cache=*/true, RoleType::DECODE);
        stream_->generateConfig()->pd_separation = true;
        ASSERT_FALSE(stream_->disableSpRun());
        P2PConnectorStartLoadResponsePB response;
        auto*                           payload = response.mutable_payload();
        payload->set_has_first_generate_token(true);
        payload->set_first_generate_token_id(7);
        if (invalid_case == 0) {
            // Nonempty probabilities without a target/draft token pair are invalid.
            const float value  = 1.0f;
            auto*       tensor = (*payload->mutable_tensors())["propose_probs"].mutable_tensor();
            tensor->set_data_type(TensorPB::FP32);
            tensor->add_shape(1);
            tensor->set_fp32_data(&value, sizeof(value));
        } else if (invalid_case == 1) {
            // A positive shape with missing bytes is malformed, not an empty proposal.
            auto* tensor = (*payload->mutable_tensors())["propose_hidden"].mutable_tensor();
            tensor->set_data_type(TensorPB::FP16);
            tensor->add_shape(1);
        } else if (invalid_case == 2) {
            const int32_t token  = 7;
            auto*         tensor = (*payload->mutable_tensors())["propose_tokens"].mutable_tensor();
            tensor->set_data_type(TensorPB::INT32);
            tensor->add_shape(1);
            tensor->set_int32_data(&token, sizeof(token));
        } else {
            // First-token output decoding must fail this request, not the engine loop.
            auto* tensor = (*payload->mutable_tensors())["first_token_hidden_states"].mutable_tensor();
            tensor->set_data_type(TensorPB::FP16);
            tensor->add_shape(1);
        }
        completeP2PSideChannel(std::move(response));
        ASSERT_TRUE(stream_->hasError());
        EXPECT_EQ(stream_->statusInfo().code(), ErrorCode::P2P_CONNECTOR_LOAD_FROM_PREFILL_FAILED);
    }
}

#if USING_CUDA
TEST_F(StreamCacheResourceTest, testP2PHandoffRestoresNonemptyMtpProposal) {
    prepareResource(/*reuse_cache=*/true, RoleType::DECODE);
    stream_->generateConfig()->pd_separation = true;
    PrefillResultStore::SideChannelData data;
    data.has_first_token = true;
    data.first_token_id  = 7;
    data.propose_tokens  = {7, 8};
    data.propose_probs   = torch::ones({1, 4}, torch::kFloat32);
    data.propose_hidden  = torch::ones({1, 4}, torch::kFloat16);
    P2PConnectorStartLoadResponsePB response;
    ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(data, response).ok());
    completeP2PSideChannel(std::move(response));
    ASSERT_FALSE(stream_->hasError());
    EXPECT_EQ(stream_->getProposeToken(), (std::vector<int>{7, 8}));
    EXPECT_TRUE(stream_->contain_propose_token_);
    ASSERT_NE(stream_->getSPOutputBuffer(), nullptr);
    const auto output = stream_->getSPOutputBuffer();
    EXPECT_EQ(output->tokens.numel(), 2);
    EXPECT_EQ(output->tokens[0][1].item<int32_t>(), 8);
    EXPECT_TRUE(output->all_probs.is_cuda());
    EXPECT_TRUE(output->hidden_states.is_cuda());
    EXPECT_TRUE(torch::equal(output->all_probs.cpu(), data.propose_probs));
    EXPECT_TRUE(torch::equal(output->hidden_states.cpu(), data.propose_hidden));
}

TEST_F(StreamCacheResourceTest, testP2PRngHandoffContinuesPrefillRandomSequence) {
    for (bool advance : {false, true}) {
        prepareResource(/*reuse_cache=*/true, RoleType::DECODE);
        stream_->generateConfig()->pd_separation = true;
        stream_->generateConfig()->random_seed   = 42;
        stream_->sampling_state_.generator       = torch::make_generator<at::CUDAGeneratorImpl>();
        stream_->getGenerator().set_current_seed(42);
        auto prefill_generator = torch::make_generator<at::CUDAGeneratorImpl>();
        prefill_generator.set_current_seed(42);
        auto options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat);
        if (advance) {
            torch::rand({8}, prefill_generator, std::nullopt, options);
        }
        uint64_t offset;
        {
            std::lock_guard<std::mutex> lock(prefill_generator.mutex());
            offset = prefill_generator.get_offset();
        }
        if (advance) {
            ASSERT_GT(offset, 0u);
        } else {
            EXPECT_EQ(offset, 0u);
        }
        auto  expected = torch::rand({8}, prefill_generator, std::nullopt, options);
        auto& resource = stream_->streamCacheResource();

        auto matched_resource = std::make_shared<KVCacheResource>();
        matched_resource->cacheKeys().push_back(1);
        auto broadcast_result                        = std::make_shared<P2PBroadcastClient::Result>("first-token");
        auto server_result                           = std::make_shared<DecodeLoadHelper::Result>();
        server_result->done_                         = true;
        server_result->success_                      = true;
        server_result->side_channel_payload.has_data = true;
        server_result->side_channel_payload.has_first_token = true;
        server_result->side_channel_payload.first_token_id  = 7;
        server_result->side_channel_payload.has_rng_state   = true;
        server_result->side_channel_payload.rng_offset      = offset;
        auto collector                                      = std::make_shared<P2PConnectorMetricsCollector>();
        auto context = std::make_shared<P2PConnectorAsyncReadContext>(matched_resource,
                                                                      broadcast_result,
                                                                      server_result,
                                                                      collector,
                                                                      /*lease_query_timeout_ms=*/0,
                                                                      /*no_transfer=*/true);
        context->checkDone();
        ASSERT_TRUE(context->success());
        resource.p2p_load_context_ = context;

        const size_t old_seq_length = stream_->seqLength();
        const size_t old_output_pos = stream_->last_output_pos_;
        ASSERT_TRUE(resource.loadCacheDone());
        EXPECT_EQ(stream_->seqLength(), old_seq_length + 1);
        EXPECT_EQ(stream_->last_output_pos_, old_output_pos + 1);
        EXPECT_EQ(stream_->last_output_pos_, stream_->seqLength());
        EXPECT_TRUE(stream_->hasOutput());
        {
            auto                        generator = stream_->getGenerator();
            std::lock_guard<std::mutex> lock(generator.mutex());
            EXPECT_EQ(generator.get_offset(), offset);
        }
        auto actual = torch::rand({8}, stream_->getGenerator(), std::nullopt, options);
        EXPECT_TRUE(torch::equal(actual, expected));
        // A second load completion must not rewind the generator to the handoff offset.
        ASSERT_TRUE(resource.loadCacheDone());
        auto expected_next = torch::rand({8}, prefill_generator, std::nullopt, options);
        auto actual_next   = torch::rand({8}, stream_->getGenerator(), std::nullopt, options);
        EXPECT_TRUE(torch::equal(actual_next, expected_next));
    }
}

TEST_F(StreamCacheResourceTest, testP2PSeededHandoffRejectsMissingOrInvalidRngOffset) {
    for (bool has_state : {false, true}) {
        prepareResource(/*reuse_cache=*/true, RoleType::DECODE);
        stream_->generateConfig()->pd_separation = true;
        stream_->generateConfig()->random_seed   = 42;
        stream_->sampling_state_.generator       = torch::make_generator<at::CUDAGeneratorImpl>();
        stream_->getGenerator().set_current_seed(42);
        auto& resource = stream_->streamCacheResource();

        auto matched_resource = std::make_shared<KVCacheResource>();
        matched_resource->cacheKeys().push_back(1);
        auto broadcast_result                        = std::make_shared<P2PBroadcastClient::Result>("first-token");
        auto server_result                           = std::make_shared<DecodeLoadHelper::Result>();
        server_result->done_                         = true;
        server_result->success_                      = true;
        server_result->side_channel_payload.has_data = true;
        server_result->side_channel_payload.has_first_token = true;
        server_result->side_channel_payload.first_token_id  = 7;
        server_result->side_channel_payload.has_rng_state   = has_state;
        server_result->side_channel_payload.rng_offset      = 1;  // Invalid Philox alignment.
        auto collector                                      = std::make_shared<P2PConnectorMetricsCollector>();
        auto context = std::make_shared<P2PConnectorAsyncReadContext>(matched_resource,
                                                                      broadcast_result,
                                                                      server_result,
                                                                      collector,
                                                                      /*lease_query_timeout_ms=*/0,
                                                                      /*no_transfer=*/true);
        context->checkDone();
        ASSERT_TRUE(context->success());
        resource.p2p_load_context_ = context;

        const size_t old_seq_length = stream_->seqLength();
        ASSERT_TRUE(resource.loadCacheDone());
        EXPECT_TRUE(stream_->hasError());
        EXPECT_EQ(stream_->seqLength(), old_seq_length);
        EXPECT_EQ(resource.p2p_load_context_, nullptr);
    }
}

#endif

TEST_F(StreamCacheResourceTest, testP2PFirstTokenFinishesSingleTokenRequestAfterLoad) {
    prepareResource(/*reuse_cache=*/true, RoleType::DECODE);
    auto& resource = stream_->streamCacheResource();
    stream_->generateConfig()->pd_separation  = true;
    stream_->generateConfig()->max_new_tokens = 1;
    stream_->generateConfig()->reuse_cache    = true;
    ASSERT_TRUE(resource.initKVBlock().ok());
    ASSERT_GT(resource.curBlocksNum(), 0);
    const auto real_allocator = cache_manager_->coordinator_manager_;
    auto       allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
    EXPECT_CALL(*allocator, insertIntoCache(testing::_, testing::_)).Times(0);
    EXPECT_CALL(*allocator, free(testing::_)).WillOnce(testing::Invoke([real_allocator](const FreeInfo& info) {
        real_allocator->free(info);
    }));
    cache_manager_->coordinator_manager_ = allocator;
    stream_->generate_status_->status    = StreamState::LOADING_CACHE;

    auto matched_resource = std::make_shared<KVCacheResource>();
    matched_resource->cacheKeys().push_back(1);
    auto broadcast_result                               = std::make_shared<P2PBroadcastClient::Result>("single-token");
    auto server_result                                  = std::make_shared<DecodeLoadHelper::Result>();
    server_result->done_                                = true;
    server_result->success_                             = true;
    server_result->side_channel_payload.has_data        = true;
    server_result->side_channel_payload.has_first_token = true;
    server_result->side_channel_payload.first_token_id  = 7;
    auto collector                                      = std::make_shared<P2PConnectorMetricsCollector>();
    auto context = std::make_shared<P2PConnectorAsyncReadContext>(matched_resource,
                                                                  broadcast_result,
                                                                  server_result,
                                                                  collector,
                                                                  /*lease_query_timeout_ms=*/0,
                                                                  /*no_transfer=*/true);
    context->checkDone();
    ASSERT_TRUE(context->success());
    resource.p2p_load_context_ = context;

    EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
    EXPECT_TRUE(stream_->isFinished());
    EXPECT_EQ(stream_->seqLength(), stream_->inputLength() + 1);
    EXPECT_EQ(resource.curBlocksNum(), 0);
    cache_manager_->coordinator_manager_ = real_allocator;
}

TEST_F(StreamCacheResourceTest, testP2PHandoffReleasesOnlyTheBootstrapDeadline) {
    for (bool handoff_only : {false, true}) {
        prepareResource(/*reuse_cache=*/false, RoleType::DECODE);
        stream_->generateConfig()->pd_separation = true;
        auto input                               = stream_->generateInput();
        input->request_deadline_ms               = currentTimeMs() + 30000;
        input->request_deadline_is_handoff_only  = handoff_only;
        stream_->generate_status_->status        = StreamState::LOADING_CACHE;
        EXPECT_EQ(stream_->deadlineMs(), input->request_deadline_ms);

        PrefillResultStore::SideChannelData data;
        data.has_first_token = true;
        data.first_token_id  = 7;
        P2PConnectorStartLoadResponsePB response;
        ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(data, response).ok());
        completeP2PSideChannel(std::move(response));
        ASSERT_FALSE(stream_->hasError());
        EXPECT_EQ(stream_->deadlineMs(),
                  handoff_only ? std::numeric_limits<int64_t>::max() : input->request_deadline_ms);
    }
}

TEST_F(StreamCacheResourceTest, testP2PHandoffAtSequenceLimitPublishesEmptyTerminalOutput) {
    autil::EnvGuard real_outputs("PERF_TEST", "0");
    prepareResource(/*reuse_cache=*/false, RoleType::DECODE);
    stream_->generateConfig()->pd_separation  = true;
    stream_->generateConfig()->max_new_tokens = 2;
    stream_->max_seq_len_                     = stream_->inputLength();
    stream_->generate_status_->status         = StreamState::LOADING_CACHE;

    PrefillResultStore::SideChannelData data;
    data.has_first_token = true;
    data.first_token_id  = 7;
    P2PConnectorStartLoadResponsePB response;
    ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(data, response).ok());
    completeP2PSideChannel(std::move(response));
    EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
    ASSERT_FALSE(stream_->hasError());
    auto output = stream_->nextOutput();
    ASSERT_TRUE(output.ok());
    ASSERT_EQ(output.value().generate_outputs.size(), 2u);
    for (const auto& sequence : output.value().generate_outputs) {
        EXPECT_EQ(sequence.output_ids.numel(), 0);
        EXPECT_TRUE(sequence.finished);
    }
}

TEST_F(StreamCacheResourceTest, testP2PFirstTokenAllowsAbsentPromptScoresForEmptySlice) {
    autil::EnvGuard real_outputs("PERF_TEST", "0");
    prepareResource(/*reuse_cache=*/true, RoleType::DECODE);
    stream_->generateConfig()->pd_separation        = true;
    stream_->generateConfig()->return_prompt_logits = true;
    stream_->generateConfig()->prompt_logits_start  = 1;
    stream_->generateConfig()->prompt_logits_end    = 1;
    stream_->generateConfig()->max_new_tokens       = 1;
    stream_->generate_status_->status               = StreamState::LOADING_CACHE;
    auto result                                     = std::make_shared<DecodeLoadHelper::Result>();
    result->side_channel_payload.has_data           = true;
    result->side_channel_payload.has_first_token    = true;
    result->side_channel_payload.first_token_id     = 7;
    result->done_                                   = true;
    result->success_                                = true;
    auto context                                    = std::make_shared<P2PConnectorAsyncReadContext>(
        std::make_shared<KVCacheResource>(),
        std::make_shared<P2PBroadcastClient::Result>("empty-prompt-scores"),
        result,
        std::make_shared<P2PConnectorMetricsCollector>(),
        0,
        true);
    context->checkDone();
    ASSERT_TRUE(context->success());
    stream_->streamCacheResource().p2p_load_context_ = context;
    EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
    ASSERT_FALSE(stream_->hasError());
    auto output = stream_->nextOutput();
    ASSERT_TRUE(output.ok());
    ASSERT_FALSE(output.value().generate_outputs.empty());
    for (const auto& item : output.value().generate_outputs) {
        EXPECT_FALSE(item.prompt_logits.has_value());
    }
}

TEST_F(StreamCacheResourceTest, testP2PFirstTokenOutputsRoundTripThroughStartLoad) {
    autil::EnvGuard real_outputs("PERF_TEST", "0");
    for (const auto& [requested, hybrid, prompt_scores, speculative] : {std::tuple{false, false, false, false},
                                                                        std::tuple{true, false, false, false},
                                                                        std::tuple{false, true, false, false},
                                                                        std::tuple{false, true, false, true},
                                                                        std::tuple{true, true, false, false},
                                                                        std::tuple{true, false, true, false},
                                                                        std::tuple{true, true, true, false}}) {
        for (bool eos : {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << "requested=" << requested << ", hybrid=" << hybrid << ", eos=" << eos
                         << ", prompt_scores=" << prompt_scores << ", speculative=" << speculative);
            const bool compact = hybrid && !requested;
            const std::string key = "first-token-outputs";
            ASSERT_NO_FATAL_FAILURE(prepareP2PRegistrationResource(true, key, hybrid));
            auto&      prefill_connector = *cache_manager_->p2p_connector_->prefill_;
            const auto deadline_ms       = stream_->generateInput()->request_deadline_ms;
            const auto make_stream       = [&](RoleType role) {
                auto input                      = std::make_shared<GenerateInput>();
                input->input_ids                = torch::tensor({1, 2, 3, 4, 5, 6}, torch::kInt32);
                input->request_deadline_ms      = deadline_ms;
                input->generate_config          = std::make_shared<GenerateConfig>();
                auto& config                    = *input->generate_config;
                config.unique_key               = key;
                config.pd_separation            = true;
                config.max_new_tokens           = 2;
                config.is_streaming             = true;
                config.aux_info                 = requested;
                config.return_logits            = requested;
                config.select_tokens_id         = {2, 0};
                config.return_hidden_states     = requested;
                config.hidden_states_cut_dim    = 2;
                config.return_all_hidden_states = requested;
                config.return_softmax_probs     = requested;
                config.return_cum_log_probs     = requested;
                config.return_all_probs         = requested ? ReturnAllProbsMode::DEFAULT : ReturnAllProbsMode::NONE;
                config.calculate_loss           = requested ? 2 : 0;
                config.return_prompt_logits     = prompt_scores;
                config.return_logprobs          = compact;
                config.top_logprobs             = compact && !speculative ? 1 : 0;
                ModelConfig model;
                model.max_seq_len                  = 32;
                model.vocab_size                   = 16;
                model.attn_config.tokens_per_block = 2;
                model.special_tokens.eos_token_id  = eos ? 7 : 15;
                ResourceContext resources;
                resources.role_type     = role;
                resources.reuse_cache   = false;
                resources.cache_manager = cache_manager_;
                auto result = std::make_shared<NormalGenerateStream>(input, model, RuntimeConfig{}, resources, nullptr);
                result->generate_status_->status = StreamState::RUNNING;
                return result;
            };
            auto      prefill      = make_stream(RoleType::PREFILL);
            auto      decode       = make_stream(RoleType::DECODE);
            const int local_prefix = requested ? 2 : 0;
            decode->setInitialReuseLength(local_prefix);
            decode->setLocalReuseLength(local_prefix);
            prefill->generateInput()->multimodal_inputs =
                std::vector<MultimodalInput>{MultimodalInput("image", 1), MultimodalInput("video", 2)};
            prefill->generateInput()->multimodal_features =
                std::vector<torch::Tensor>{torch::zeros({4, 2}), torch::zeros({2, 2})};
            auto               logits     = torch::arange(16, torch::kFloat32).reshape({1, 16});
            auto               hidden     = torch::arange(4, torch::kFloat32).reshape({1, 4});
            auto               all_hidden = torch::arange(24, torch::kFloat32).reshape({6, 4});
            auto               probs      = torch::full({1, 16}, 0.0625f);
            auto               loss       = torch::arange(5, torch::kFloat32);
            PromptLogitsOutput scores;
            scores.topk_logprobs  = torch::arange(6, torch::kFloat32).reshape({3, 2});
            scores.topk_token_ids = torch::arange(6, torch::kInt32).reshape({3, 2});
            if (!eos)
                scores.target_logprobs = torch::arange(3, torch::kFloat32);
            scores.start_pos        = 1;
            scores.end_pos          = 4;
            const auto             graph_status = speculative ? GenerationPrefillCudaGraphStatus::NOT_REQUESTED :
                                                                (eos ? GenerationPrefillCudaGraphStatus::REPLAYED :
                                                                       GenerationPrefillCudaGraphStatus::CAPTURE_UNAVAILABLE);
            const auto             top_count    = prefill->generateConfig()->top_logprobs;
            const StreamUpdateInfo first_update{
                .new_tokens                           = torch::tensor({{7}}, torch::kInt32),
                .num_new_tokens                       = 1,
                .hidden_states                        = hidden,
                .logits                               = logits,
                .softmax_probs                        = torch::full({1, 1}, 0.75f),
                .cum_log_probs                        = torch::full({1}, -0.5f),
                .all_probs                            = probs,
                .loss                                 = requested ? loss : torch::Tensor{},
                .all_hidden_states                    = all_hidden,
                .prompt_logits                        = prompt_scores ? std::make_optional(scores) : std::nullopt,
                .generation_prefill_cuda_graph_status = graph_status,
                .token_logprobs                       = compact ? torch::full({1, 1}, -0.5f) : torch::Tensor{},
                .top_logprob_token_ids = compact ? torch::full({1, 1, top_count}, 7, torch::kInt32) : torch::Tensor{},
                .top_logprobs          = compact ? torch::full({1, 1, top_count}, -0.5f) : torch::Tensor{},
            };
            prefill->step();
            if (speculative) {
                auto buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
                buffer->tokens = torch::zeros({1, 2}, torch::kInt32);
                prefill->setSPOutputBuffer(buffer);
                prefill->specUpdate({.new_tokens            = first_update.new_tokens,
                                     .num_new_tokens        = first_update.num_new_tokens,
                                     .token_logprobs        = first_update.token_logprobs,
                                     .top_logprob_token_ids = first_update.top_logprob_token_ids,
                                     .top_logprobs          = first_update.top_logprobs});
            } else {
                prefill->update(first_update);
            }
            ASSERT_FALSE(prefill->hasError());
            PrefillResultStore::SideChannelData published;
            ASSERT_TRUE(prefill_connector.stream_store_->takePrefillPayload(key, published));
            EXPECT_EQ(published.first_token_tensors.size(), (requested ? 7u : 0u) + (compact ? 3u : 0u));
            EXPECT_EQ(published.multimodal_lengths, (std::map<int, int>{{1, 4}, {2, 2}}));
            EXPECT_EQ(published.prefill_use_independent_block_pools, hybrid);
            EXPECT_EQ(published.prompt_logits.has_value(), prompt_scores);
            EXPECT_EQ(published.generation_prefill_cuda_graph_status, static_cast<uint32_t>(graph_status));
            // Reusing executor buffers after publication must not change the payload.
            logits.fill_(-1);
            hidden.fill_(-1);
            all_hidden.fill_(-1);
            probs.fill_(-1);
            loss.fill_(-1);
            scores.topk_logprobs.fill_(-1);
            scores.topk_token_ids.fill_(-1);
            if (scores.target_logprobs.defined())
                scores.target_logprobs.fill_(-1);

            auto result = std::make_shared<DecodeLoadHelper::Result>();
            ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(published, result->response).ok());
            result->complete(true);
            ASSERT_TRUE(result->success());
            EXPECT_EQ(result->side_channel_payload.generation_prefill_cuda_graph_status,
                      static_cast<uint32_t>(graph_status));
            auto broadcast = std::make_shared<P2PBroadcastClient::Result>(key);
            auto context =
                std::make_shared<P2PConnectorAsyncReadContext>(std::make_shared<KVCacheResource>(),
                                                               broadcast,
                                                               result,
                                                               std::make_shared<P2PConnectorMetricsCollector>(),
                                                               0,
                                                               true);
            context->checkDone();
            ASSERT_TRUE(context->success());
            decode->streamCacheResource().p2p_load_context_ = context;
            ASSERT_TRUE(decode->streamCacheResource().loadCacheDone());
            ASSERT_FALSE(decode->hasError());
            ASSERT_TRUE(decode->hasOutput());
            auto output_result = decode->nextOutput();
            ASSERT_TRUE(output_result.ok());
            ASSERT_EQ(output_result.value().generate_outputs.size(), 1u);
            const auto& output = output_result.value().generate_outputs.front();
            EXPECT_EQ(output.output_ids.item<int32_t>(), 7);
            ASSERT_EQ(output.token_logprobs.has_value(), compact);
            ASSERT_EQ(output.top_logprob_token_ids.has_value(), compact);
            ASSERT_EQ(output.top_logprobs.has_value(), compact);
            if (compact) {
                EXPECT_FLOAT_EQ(output.token_logprobs->item<float>(), -0.5f);
                if (speculative) {
                    EXPECT_EQ(output.top_logprob_token_ids->numel(), 0);
                    EXPECT_EQ(output.top_logprobs->numel(), 0);
                } else {
                    EXPECT_EQ(output.top_logprob_token_ids->item<int32_t>(), 7);
                    EXPECT_FLOAT_EQ(output.top_logprobs->item<float>(), -0.5f);
                }
            }
            EXPECT_EQ(decode->generateInput()->multimodalLengths(), published.multimodal_lengths);
            // A handoff must retain existing cache hits without counting newly transferred KV.
            EXPECT_EQ(decode->initialReuseLength(), local_prefix);
            EXPECT_EQ(decode->remoteReuseLength(), 0);
            EXPECT_EQ(decode->localReuseLength(), local_prefix);
            EXPECT_EQ(decode->prefillTotalReuseLen(), published.total_reuse_len);
            if (requested) {
                EXPECT_EQ(output.aux_info.multimodal_lengths, published.multimodal_lengths);
            }
            EXPECT_EQ(output.finished, eos || prompt_scores);
            EXPECT_EQ(decode->prefillUsesIndependentBlockPools(), hybrid);
            EXPECT_EQ(decode->generationPrefillCudaGraphStatus(), graph_status);
            if (requested) {
                EXPECT_EQ(output.aux_info.generation_prefill_cuda_graph_status,
                          generationPrefillCudaGraphStatusString(graph_status));
            }
            EXPECT_FALSE(decode->hasOutput());
            // Rechecking completion must not enqueue the first token a second time.
            ASSERT_TRUE(decode->streamCacheResource().loadCacheDone());
            EXPECT_FALSE(decode->hasOutput());
            ASSERT_EQ(output.logits.has_value(), requested);
            ASSERT_EQ(output.hidden_states.has_value(), requested);
            ASSERT_EQ(output.all_hidden_states.has_value(), requested);
            ASSERT_EQ(output.loss.has_value(), requested);
            ASSERT_EQ(output.aux_info.softmax_probs.has_value(), requested);
            ASSERT_EQ(output.aux_info.cum_log_probs.has_value(), requested);
            ASSERT_EQ(output.aux_info.all_probs.has_value(), requested);
            ASSERT_EQ(output.prompt_logits.has_value(), prompt_scores);
            if (requested) {
                if (prompt_scores) {
                    const auto& restored = *output.prompt_logits;
                    EXPECT_EQ(restored.start_pos, 1);
                    EXPECT_EQ(restored.end_pos, 4);
                    EXPECT_TRUE(
                        torch::equal(restored.topk_logprobs, torch::arange(6, torch::kFloat32).reshape({3, 2})));
                    EXPECT_TRUE(torch::equal(restored.topk_token_ids, torch::arange(6, torch::kInt32).reshape({3, 2})));
                    EXPECT_EQ(restored.target_logprobs.defined(), !eos);
                    if (!eos) {
                        EXPECT_TRUE(torch::equal(restored.target_logprobs, torch::arange(3, torch::kFloat32)));
                    }
                }
                EXPECT_TRUE(torch::equal(*output.logits, torch::tensor({2.f, 0.f}).reshape({1, 2})));
                EXPECT_TRUE(torch::equal(*output.hidden_states,
                                         torch::arange((eos || prompt_scores) ? 2 : 4, torch::kFloat32)
                                             .reshape({1, (eos || prompt_scores) ? 2 : 4})));
                EXPECT_TRUE(
                    torch::equal(*output.all_hidden_states, torch::arange(24, torch::kFloat32).reshape({6, 4})));
                EXPECT_TRUE(torch::equal(*output.loss, torch::arange(5, torch::kFloat32)));
                EXPECT_FLOAT_EQ(output.aux_info.softmax_probs->item<float>(), 0.75f);
                EXPECT_FLOAT_EQ(output.aux_info.cum_log_probs->item<float>(), -0.5f);
                EXPECT_TRUE(torch::equal(*output.aux_info.all_probs, torch::full({1, 16}, 0.0625f)));
            }
            if (!eos && !prompt_scores) {
                // Later Decode updates default to NOT_REQUESTED and must retain Prefill's status.
                decode->step();
                decode->update({.new_tokens     = torch::tensor({8}, torch::kInt32).reshape({1, 1}),
                                .num_new_tokens = 1,
                                .softmax_probs  = torch::full({1, 1}, 0.75f),
                                .cum_log_probs  = torch::full({1}, -0.5f),
                                .all_probs      = torch::full({1, 16}, 0.0625f)});
                ASSERT_FALSE(decode->hasError());
                EXPECT_EQ(decode->generationPrefillCudaGraphStatus(), graph_status);
                auto next_result = decode->nextOutput();
                ASSERT_TRUE(next_result.ok());
                if (requested) {
                    EXPECT_EQ(
                        next_result.value().generate_outputs.front().aux_info.generation_prefill_cuda_graph_status,
                        generationPrefillCudaGraphStatusString(graph_status));
                }
            }
        }
    }
}

TEST_F(StreamCacheResourceTest, testReleaseResetsAllocatorContextBeforeFreeingRequestBlocks) {
    prepareResource(/*reuse_cache=*/false);
    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    ASSERT_GT(resource.curBlocksNum(), 0);
    ASSERT_LT(cache_manager_->freeBlocksNum(), 8u);

    // The observer may outlive this test body if releaseResource regresses.
    // Avoid references to stack state or fixture members in that failure path.
    struct ReleaseObservation {
        bool context_destroyed = false;
        bool blocks_present    = false;
    };
    auto                          observed    = std::make_shared<ReleaseObservation>();
    std::weak_ptr<GenerateStream> weak_stream = stream_;
    resource.allocator_load_context_ =
        std::make_shared<DestructionObserverContext>([observed, weak_stream, manager = cache_manager_] {
            observed->context_destroyed = true;
            const auto stream           = weak_stream.lock();
            observed->blocks_present =
                stream && stream->streamCacheResource().curBlocksNum() > 0 && manager->freeBlocksNum() < 8u;
        });
    std::weak_ptr<AsyncContext> weak_context = resource.allocator_load_context_;

    stream_->releaseResource();

    EXPECT_TRUE(observed->context_destroyed);
    EXPECT_TRUE(observed->blocks_present);
    EXPECT_TRUE(weak_context.expired());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
    EXPECT_EQ(resource.curBlocksNum(), 0);
    EXPECT_EQ(cache_manager_->freeBlocksNum(), 8u);
}

TEST_F(StreamCacheResourceTest, PollAllocatorLoadPreservesRetryableMaterializationStatus) {
    auto  backend     = prepareStorageBackendResource(false, false, RoleType::DECODE);
    auto& resource    = stream_->streamCacheResource();
    auto  coordinator = std::make_shared<LoadContextCoordinator>(
        [](const std::shared_ptr<LoadAsyncContext>&) { return true; }, [](LoadAsyncContext&) {});
    StorageRequest request{std::make_shared<CacheKeysType>(CacheKeysType{1234}), {{{"default", NULL_BLOCK_IDX}}}};
    auto           context = coordinator->create({}, {}, {}, 0, 0, 0, {}, backend, std::move(request));
    ASSERT_NE(context, nullptr);
    context->setMatchCallback(
        [](LoadAsyncContext&, size_t) { return LoadMatchResult{false, MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED}; });
    resource.allocator_load_context_ = context;
    EXPECT_FALSE(resource.pollAllocatorLoad().has_value());
    context->startBackendMatch();
    context->waitDone();
    const auto status = resource.pollAllocatorLoad();
    ASSERT_TRUE(status.has_value());
    EXPECT_TRUE(absl::IsUnavailable(*status));
    EXPECT_FALSE(stream_->hasEvent(StreamEvents::LoadInitiated));
    EXPECT_FALSE(stream_->hasError());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
}

TEST_F(StreamCacheResourceTest, PollAllocatorLoadCompletesOnlyAfterTransfersSettle) {
    prepareResource(true);
    auto& resource                   = stream_->streamCacheResource();
    auto  context                    = makeAllocatorLoadContext(1, {Tier::HOST});
    resource.allocator_load_context_ = context;
    EXPECT_FALSE(resource.pollAllocatorLoad().has_value());
    ASSERT_TRUE(context->completeTransfers(1, true));
    auto status = resource.pollAllocatorLoad();
    ASSERT_TRUE(status.has_value());
    EXPECT_TRUE(status->ok());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
}

}  // namespace rtp_llm

namespace rtp_llm {

TEST_F(StreamCacheResourceTest, testLocalCleanupWaitsForStreamWorkersAndP2PLease) {
    prepareResource(/*reuse_cache=*/false);
    auto context = std::make_shared<P2PConnectorAsyncReadContext>(
        std::make_shared<KVCacheResource>(), "cancel-cleanup-lease", nullptr, /*lease_query_timeout_ms=*/1000);
    context->cancel(nullptr);
    ASSERT_TRUE(context->done());
    context->lease_hold_pending_.store(true);
    auto& resource             = stream_->streamCacheResource();
    resource.p2p_load_context_ = context;
    EXPECT_TRUE(stream_->hasPendingLocalCleanup());
    EXPECT_EQ(resource.p2p_load_context_, context);

    stream_->incPendingAsyncBookkeeping();
    stream_->reportError(ErrorCode::CANCELLED, "test cancellation");
    EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
    EXPECT_TRUE(stream_->hasPendingLocalCleanup());
    EXPECT_FALSE(resource.isResourceReleased());
    EXPECT_EQ(resource.p2p_load_context_, context);

    stream_->decPendingAsyncBookkeepingAndMaybeRelease();
    EXPECT_TRUE(resource.isResourceReleased());
    EXPECT_EQ(resource.p2p_load_context_, nullptr);
    // Clearing the stream's load pointer must not turn an in-flight lease into a release proof.
    EXPECT_TRUE(stream_->hasPendingLocalCleanup());
    context->lease_hold_pending_.store(false);
    EXPECT_FALSE(stream_->hasPendingLocalCleanup());
}

TEST_F(StreamCacheResourceTest, testFailedP2PLoadRetainsPhysicalLeaseProof) {
    prepareResource(/*reuse_cache=*/false);
    auto context = std::make_shared<P2PConnectorAsyncReadContext>(
        std::make_shared<KVCacheResource>(), "cancel-cleanup-lease", nullptr, /*lease_query_timeout_ms=*/1000);
    context->cancel(nullptr);
    ASSERT_TRUE(context->done());
    context->lease_hold_pending_.store(true);
    stream_->streamCacheResource().p2p_load_context_ = context;
    EXPECT_TRUE(stream_->streamCacheResource().p2pReleasePending());
    EXPECT_TRUE(stream_->streamCacheResource().loadCacheDone());
    EXPECT_TRUE(stream_->hasError());
    EXPECT_EQ(stream_->streamCacheResource().p2p_load_context_, nullptr);
    // Clearing the stream's load pointer must not turn an in-flight lease into a release proof.
    EXPECT_TRUE(stream_->streamCacheResource().p2pReleasePending());
    context->lease_hold_pending_.store(false);
    EXPECT_FALSE(stream_->streamCacheResource().p2pReleasePending());
}

TEST_F(StreamCacheResourceTest, testExternalKvImportSkippedOnNoTransferAndEmptyBlocks) {
    prepareResource(/*reuse_cache=*/false);
    auto& resource                        = stream_->streamCacheResource();
    resource.resource_context_.role_type  = RoleType::DECODE;
    int import_calls                      = 0;
    resource.resource_context_.external_kv_import =
        [&import_calls](int64_t,
                        const std::map<std::string, std::set<int32_t>>&,
                        int64_t,
                        std::shared_ptr<void>) -> std::shared_ptr<AsyncContext> {
        ++import_calls;
        return std::make_shared<CompletedAsyncContext>(
            ErrorInfo(ErrorCode::LOAD_KV_CACHE_FAILED, "must not be invoked for empty blocks"));
    };

    // Case 1: explicit no_transfer=true (e.g. single-token result-only handoff)
    {
        auto context = std::make_shared<P2PConnectorAsyncReadContext>(
            std::make_shared<KVCacheResource>(),
            "no-transfer-key",
            nullptr,
            /*lease_query_timeout_ms=*/1000,
            /*no_transfer=*/true,
            /*request_deadline_ms=*/currentTimeMs() + 5000);
        context->done_    = true;
        context->success_ = true;
        resource.p2p_load_context_ = context;
        EXPECT_TRUE(resource.loadCacheDone());
        EXPECT_FALSE(stream_->hasError());
        EXPECT_EQ(import_calls, 0);
        EXPECT_EQ(resource.p2p_load_context_, nullptr);
    }

    // Case 2: empty block sets per tag
    {
        auto context = std::make_shared<P2PConnectorAsyncReadContext>(
            std::make_shared<KVCacheResource>(),
            "empty-blocks-key",
            nullptr,
            /*lease_query_timeout_ms=*/1000,
            /*no_transfer=*/false,
            /*request_deadline_ms=*/currentTimeMs() + 5000);
        context->setImportedBlocksByTag({{"full", {}}});
        context->done_    = true;
        context->success_ = true;
        resource.p2p_load_context_ = context;
        EXPECT_TRUE(resource.loadCacheDone());
        EXPECT_FALSE(stream_->hasError());
        EXPECT_EQ(import_calls, 0);
        EXPECT_EQ(resource.p2p_load_context_, nullptr);
    }
}

TEST_F(StreamCacheResourceTest, testExternalKvImportPollsAsyncCompletionAndFailure) {
    prepareResource(/*reuse_cache=*/false);
    auto& resource                       = stream_->streamCacheResource();
    resource.resource_context_.role_type = RoleType::DECODE;

    auto pending_import = std::make_shared<ImmediateAllocatorContext>(/*success=*/true, /*done=*/false);
    int  import_calls   = 0;
    std::shared_ptr<void> captured_pin;
    resource.resource_context_.external_kv_import =
        [&](int64_t,
            const std::map<std::string, std::set<int32_t>>& blocks,
            int64_t,
            std::shared_ptr<void> pin) -> std::shared_ptr<AsyncContext> {
        ++import_calls;
        EXPECT_EQ(blocks.at("full"), (std::set<int32_t>{1, 2}));
        captured_pin = std::move(pin);
        return pending_import;
    };

    auto context = std::make_shared<P2PConnectorAsyncReadContext>(
        std::make_shared<KVCacheResource>(),
        "async-import-key",
        nullptr,
        /*lease_query_timeout_ms=*/1000,
        /*no_transfer=*/false,
        /*request_deadline_ms=*/currentTimeMs() + 5000);
    context->setImportedBlocksByTag({{"full", {1, 2}}});
    context->done_             = true;
    context->success_          = true;
    resource.p2p_load_context_ = context;

    // First poll submits once and returns false without blocking.
    EXPECT_FALSE(resource.loadCacheDone());
    EXPECT_EQ(import_calls, 1);
    EXPECT_TRUE(resource.p2pReleasePending());
    EXPECT_EQ(captured_pin.get(), context.get());

    // Second poll while still pending does not re-submit.
    EXPECT_FALSE(resource.loadCacheDone());
    EXPECT_EQ(import_calls, 1);

    // Completing the async import lets loadCacheDone() finish cleanly.
    pending_import->setDone(true);
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_FALSE(stream_->hasError());
    EXPECT_FALSE(resource.p2pReleasePending());
    EXPECT_EQ(resource.p2p_load_context_, nullptr);

    // Failed async import reports error and clears contexts.
    auto failed_import = std::make_shared<ImmediateAllocatorContext>(/*success=*/false, /*done=*/true);
    resource.resource_context_.external_kv_import =
        [failed_import](int64_t,
                        const std::map<std::string, std::set<int32_t>>&,
                        int64_t,
                        std::shared_ptr<void>) -> std::shared_ptr<AsyncContext> { return failed_import; };
    auto context2 = std::make_shared<P2PConnectorAsyncReadContext>(
        std::make_shared<KVCacheResource>(),
        "async-import-fail",
        nullptr,
        /*lease_query_timeout_ms=*/1000,
        /*no_transfer=*/false,
        /*request_deadline_ms=*/currentTimeMs() + 5000);
    context2->setImportedBlocksByTag({{"full", {3}}});
    context2->done_            = true;
    context2->success_         = true;
    resource.p2p_load_context_ = context2;
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_TRUE(stream_->hasError());
    EXPECT_EQ(resource.p2p_load_context_, nullptr);
}

TEST_F(StreamCacheResourceTest, testExternalKvImportAfterMemoryAndDiskAllocatorLoad) {
    // 1. PREFILL: device_reuse=1, host_reuse=1, disk_reuse=1 -> import HOST/DISK target blocks from loadDescs().
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();
    resource.resource_context_.role_type = RoleType::PREFILL;
    ASSERT_TRUE(resource.initKVBlock().ok());
    const auto tag    = resource.batch_kv_cache_resource_->cacheResource(0).groupTags().at(0);
    const auto blocks = resource.batch_kv_cache_resource_->cacheResource(0).blocks(tag);
    ASSERT_GE(blocks.size(), 3u);

    auto pending_import = std::make_shared<ImmediateAllocatorContext>(/*success=*/true, /*done=*/false);
    int  import_calls   = 0;
    std::map<std::string, std::set<int32_t>> captured_blocks;
    std::shared_ptr<void>                    captured_pin;
    resource.resource_context_.external_kv_import =
        [&](int64_t,
            const std::map<std::string, std::set<int32_t>>& imported,
            int64_t,
            std::shared_ptr<void> pin) -> std::shared_ptr<AsyncContext> {
        ++import_calls;
        captured_blocks = imported;
        captured_pin    = std::move(pin);
        return pending_import;
    };

    auto alloc_ctx = makeAllocatorLoadContext(
        /*local_matched_blocks=*/3,
        {Tier::HOST, Tier::DISK},
        /*commit=*/true,
        /*matched_device_blocks=*/1,
        /*matched_device_host_blocks=*/2);
    alloc_ctx->setTargetBlocks(0, {blocks[1]});
    alloc_ctx->setTargetBlocks(1, {blocks[2]});
    ASSERT_TRUE(alloc_ctx->completeTransfers(2, true));
    resource.allocator_load_context_ = alloc_ctx;

    // First poll finalizes allocator load, submits ref-pinned external_kv_import for HOST+DISK blocks, stays pending.
    EXPECT_FALSE(resource.loadCacheDone());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
    EXPECT_EQ(import_calls, 1);
    EXPECT_EQ(captured_blocks.at(tag), (std::set<int32_t>{blocks[1], blocks[2]}));
    EXPECT_NE(captured_pin, nullptr);
    EXPECT_TRUE(resource.p2pReleasePending());

    // Second poll while import is in flight does not re-submit.
    EXPECT_FALSE(resource.loadCacheDone());
    EXPECT_EQ(import_calls, 1);

    // Completing the async import finishes loadCacheDone() cleanly.
    captured_pin.reset();
    pending_import->setDone(true);
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_FALSE(stream_->hasError());
    EXPECT_FALSE(resource.p2pReleasePending());

    // 2. Device-only reuse (no HOST/DISK descriptors) must NOT invoke external_kv_import.
    auto dev_only_ctx = makeAllocatorLoadContext(
        /*local_matched_blocks=*/2,
        {},
        /*commit=*/true,
        /*matched_device_blocks=*/2,
        /*matched_device_host_blocks=*/2);
    resource.allocator_load_context_ = dev_only_ctx;
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(import_calls, 1);
    EXPECT_FALSE(stream_->hasError());

    // 3. DECODE role with Memory restore also invokes external_kv_import and propagates failures.
    resource.resource_context_.role_type = RoleType::DECODE;
    auto failed_import = std::make_shared<ImmediateAllocatorContext>(/*success=*/false, /*done=*/true);
    resource.resource_context_.external_kv_import =
        [&](int64_t,
            const std::map<std::string, std::set<int32_t>>& imported,
            int64_t,
            std::shared_ptr<void>) -> std::shared_ptr<AsyncContext> {
        ++import_calls;
        captured_blocks = imported;
        return failed_import;
    };
    auto decode_alloc_ctx = makeAllocatorLoadContext(
        /*local_matched_blocks=*/2,
        {Tier::HOST},
        /*commit=*/true,
        /*matched_device_blocks=*/1,
        /*matched_device_host_blocks=*/2);
    decode_alloc_ctx->setTargetBlocks(0, {blocks[1]});
    ASSERT_TRUE(decode_alloc_ctx->completeTransfers(1, true));
    resource.allocator_load_context_ = decode_alloc_ctx;
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(import_calls, 2);
    EXPECT_EQ(captured_blocks.at(tag), (std::set<int32_t>{blocks[1]}));
    EXPECT_TRUE(stream_->hasError());
}

TEST_F(StreamCacheResourceTest, testExternalKvImportDefersP2PAndBlocksOnFailure) {
    // Success path: P2P asyncLoadCache() must stay deferred while external_kv_import_context_ is in flight,
    // and start immediately once local-tier import finishes.
    ASSERT_NO_FATAL_FAILURE(prepareP2PRegistrationResource(/*query_pd=*/true, "ext-import-p2p-ok"));
    auto&      resource = stream_->streamCacheResource();
    const auto tag      = resource.batch_kv_cache_resource_->cacheResource(0).groupTags().at(0);
    const auto blocks   = resource.batch_kv_cache_resource_->cacheResource(0).blocks(tag);
    ASSERT_FALSE(blocks.empty());
    auto store = cache_manager_->p2p_connector_->streamStore();

    auto pending_import = std::make_shared<ImmediateAllocatorContext>(/*success=*/true, /*done=*/false);
    int  import_calls   = 0;
    std::shared_ptr<void> captured_pin;
    resource.resource_context_.external_kv_import =
        [&](int64_t,
            const std::map<std::string, std::set<int32_t>>&,
            int64_t,
            std::shared_ptr<void> pin) -> std::shared_ptr<AsyncContext> {
        ++import_calls;
        captured_pin = std::move(pin);
        return pending_import;
    };

    auto alloc_ctx = makeAllocatorLoadContext(/*local_matched_blocks=*/1, {Tier::HOST});
    alloc_ctx->setTargetBlocks(0, {blocks[0]});
    ASSERT_TRUE(alloc_ctx->completeTransfers(1, true));
    resource.allocator_load_context_ = alloc_ctx;

    EXPECT_FALSE(resource.loadCacheDone());
    EXPECT_EQ(import_calls, 1);
    EXPECT_EQ(resource.p2p_load_context_, nullptr);
    EXPECT_TRUE(store->resource_map_.empty());

    // Calling asyncLoadCache() while external_kv_import_context_ is pending must keep P2P deferred (P1-5).
    EXPECT_TRUE(resource.asyncLoadCache());
    EXPECT_EQ(resource.p2p_load_context_, nullptr);
    EXPECT_TRUE(store->resource_map_.empty());

    // Completing local-tier import resumes deferred P2P registration cleanly.
    captured_pin.reset();
    pending_import->setDone(true);
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_FALSE(stream_->hasError());
    EXPECT_EQ(store->resource_map_.count("ext-import-p2p-ok"), 1u);
    resource.releaseResource();

    // Failure path: failed local-tier import reports error and must NOT start deferred P2P.
    ASSERT_NO_FATAL_FAILURE(prepareP2PRegistrationResource(/*query_pd=*/true, "ext-import-p2p-fail"));
    auto&      fail_resource = stream_->streamCacheResource();
    const auto fail_tag      = fail_resource.batch_kv_cache_resource_->cacheResource(0).groupTags().at(0);
    const auto fail_blocks   = fail_resource.batch_kv_cache_resource_->cacheResource(0).blocks(fail_tag);
    ASSERT_FALSE(fail_blocks.empty());
    auto fail_store = cache_manager_->p2p_connector_->streamStore();

    auto failed_import = std::make_shared<ImmediateAllocatorContext>(/*success=*/false, /*done=*/true);
    fail_resource.resource_context_.external_kv_import =
        [failed_import](int64_t,
                        const std::map<std::string, std::set<int32_t>>&,
                        int64_t,
                        std::shared_ptr<void>) -> std::shared_ptr<AsyncContext> { return failed_import; };
    auto fail_alloc_ctx = makeAllocatorLoadContext(/*local_matched_blocks=*/1, {Tier::DISK});
    fail_alloc_ctx->setTargetBlocks(0, {fail_blocks[0]});
    ASSERT_TRUE(fail_alloc_ctx->completeTransfers(1, true));
    fail_resource.allocator_load_context_ = fail_alloc_ctx;

    EXPECT_TRUE(fail_resource.loadCacheDone());
    EXPECT_TRUE(stream_->hasError());
    EXPECT_EQ(fail_resource.p2p_load_context_, nullptr);
    EXPECT_TRUE(fail_store->resource_map_.empty());
}

TEST_F(StreamCacheResourceTest, testExternalKvImportMidImportReleaseKeepsBlocksRefPinned) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();
    resource.resource_context_.role_type = RoleType::PREFILL;
    ASSERT_TRUE(resource.initKVBlock().ok());
    const auto tag    = resource.batch_kv_cache_resource_->cacheResource(0).groupTags().at(0);
    const auto blocks = resource.batch_kv_cache_resource_->cacheResource(0).blocks(tag);
    ASSERT_GE(blocks.size(), 2u);
    const auto pool = cache_manager_->blockTreeCache()->groupSets().front()->devicePools().front();
    ASSERT_NE(pool, nullptr);

    auto                  pending_import = std::make_shared<ImmediateAllocatorContext>(/*success=*/true, /*done=*/false);
    std::shared_ptr<void> captured_pin;
    resource.resource_context_.external_kv_import =
        [&](int64_t,
            const std::map<std::string, std::set<int32_t>>&,
            int64_t,
            std::shared_ptr<void> pin) -> std::shared_ptr<AsyncContext> {
        captured_pin = std::move(pin);
        return pending_import;
    };

    const BlockIdxType pinned_b0 = blocks[0];
    const BlockIdxType pinned_b1 = blocks[1];
    const uint32_t     ref_before = pool->refCount(pinned_b0);
    ASSERT_GE(ref_before, 1u);

    auto alloc_ctx = makeAllocatorLoadContext(/*local_matched_blocks=*/2, {Tier::HOST, Tier::DISK});
    alloc_ctx->setTargetBlocks(0, {pinned_b0});
    alloc_ctx->setTargetBlocks(1, {pinned_b1});
    ASSERT_TRUE(alloc_ctx->completeTransfers(2, true));
    resource.allocator_load_context_ = alloc_ctx;

    EXPECT_FALSE(resource.loadCacheDone());
    ASSERT_NE(captured_pin, nullptr);
    EXPECT_EQ(pool->refCount(pinned_b0), ref_before + 1);
    EXPECT_EQ(pool->refCount(pinned_b1), ref_before + 1);
    EXPECT_TRUE(resource.p2pReleasePending());

    // Mid-import releaseResource() frees the stream's request refs, but the KVCacheManager pin keeps
    // physical blocks referenced (no UAF / cross-request reuse while ExternalKvImportWorker runs).
    resource.releaseResource();
    EXPECT_TRUE(resource.p2pReleasePending());
    EXPECT_EQ(pool->refCount(pinned_b0), 1u);
    EXPECT_EQ(pool->refCount(pinned_b1), 1u);
    const size_t free_while_pinned = cache_manager_->freeBlocksNum();

    // Once the worker completes and drops the pin, both pinned blocks return to the free pool.
    captured_pin.reset();
    pending_import->setDone(true);
    EXPECT_FALSE(resource.p2pReleasePending());
    EXPECT_EQ(cache_manager_->freeBlocksNum(), free_while_pinned + 2);
}

TEST_F(StreamCacheResourceTest, testExternalKvImportMultiGroupNonMonotonicLoadDescs) {
    // Hybrid multi-group cache with 2 group sets: verify loadDescs() handles non-monotonic tiers
    // and sparse/CP-like path indices across independent group sets without assuming contiguous indices.
    prepareHybridResource(/*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    const auto& group_sets = cache_manager_->blockTreeCache()->groupSets();
    ASSERT_GE(group_sets.size(), 2u);
    const std::string tag0 = group_sets[0]->groupTags().front();
    const std::string tag1 = group_sets[1]->groupTags().front();
    const auto        b0   = resource.batch_kv_cache_resource_->cacheResource(0).blocks(tag0);
    const auto        b1   = resource.batch_kv_cache_resource_->cacheResource(0).blocks(tag1);
    ASSERT_GE(b0.size(), 3u);
    ASSERT_FALSE(b1.empty());
    // LINEAR group allocates its active tail block (earlier slots are NULL_BLOCK_IDX).
    const BlockIdxType linear_block = b1.back();
    ASSERT_GT(linear_block, 0);

    auto coordinator = std::make_shared<LoadContextCoordinator>(
        [](const std::shared_ptr<LoadAsyncContext>&) { return true; }, [](LoadAsyncContext&) {});
    // Non-monotonic tiers & CP-strided path indices:
    // - group_set 0: path 0=DEVICE (ignored), path 2=HOST -> b0[1], path 4=DISK -> b0[2]
    // - group_set 1: path 0=DISK -> linear_block, path 3=DEVICE (ignored)
    std::vector<TransferDescriptor> descs;
    descs.emplace_back(nullptr, 0, 0, Tier::DEVICE, Tier::DEVICE, BlockIndicesType{b0[0]}, false);
    descs.emplace_back(nullptr, 0, 2, Tier::HOST, Tier::DEVICE, BlockIndicesType{1}, false);
    descs.emplace_back(nullptr, 0, 4, Tier::DISK, Tier::DEVICE, BlockIndicesType{1}, false);
    descs.emplace_back(nullptr, 1, 0, Tier::DISK, Tier::DEVICE, BlockIndicesType{1}, false);
    descs.emplace_back(nullptr, 1, 3, Tier::DEVICE, Tier::DEVICE, BlockIndicesType{linear_block}, false);

    auto alloc_ctx = coordinator->create(std::move(descs),
                                         std::vector<bool>(5, false),
                                         {},
                                         /*local_matched_blocks=*/3,
                                         /*matched_device_blocks=*/1,
                                         /*matched_device_host_blocks=*/2);
    ASSERT_NE(alloc_ctx, nullptr);
    alloc_ctx->setTargetBlocks(0, {b0[0]});
    alloc_ctx->setTargetBlocks(1, {b0[1]});
    alloc_ctx->setTargetBlocks(2, {b0[2]});
    alloc_ctx->setTargetBlocks(3, {linear_block});
    alloc_ctx->setTargetBlocks(4, {linear_block});
    ASSERT_TRUE(alloc_ctx->commit());
    ASSERT_TRUE(alloc_ctx->completeTransfers(3, true));

    std::map<std::string, std::set<int32_t>> captured_blocks;
    int                                      import_calls = 0;
    resource.resource_context_.external_kv_import =
        [&](int64_t,
            const std::map<std::string, std::set<int32_t>>& imported,
            int64_t,
            std::shared_ptr<void> pin) -> std::shared_ptr<AsyncContext> {
        ++import_calls;
        captured_blocks = imported;
        EXPECT_NE(pin, nullptr);
        return std::make_shared<ImmediateAllocatorContext>(/*success=*/true, /*done=*/true);
    };

    resource.allocator_load_context_ = alloc_ctx;
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_FALSE(stream_->hasError());
    EXPECT_EQ(import_calls, 1);
    EXPECT_EQ(captured_blocks.size(), 2u);
    EXPECT_EQ(captured_blocks.at(tag0), (std::set<int32_t>{b0[1], b0[2]}));
    EXPECT_EQ(captured_blocks.at(tag1), (std::set<int32_t>{linear_block}));
}

TEST_F(StreamCacheResourceTest, testExternalKvImportFiltersNullBlocksAndEmptyTags) {
    prepareHybridResource(/*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    const auto& group_sets = cache_manager_->blockTreeCache()->groupSets();
    ASSERT_GE(group_sets.size(), 2u);
    const std::string tag0 = group_sets[0]->groupTags().front();
    const std::string tag1 = group_sets[1]->groupTags().front();
    const auto        b1   = resource.batch_kv_cache_resource_->cacheResource(0).blocks(tag1);
    ASSERT_FALSE(b1.empty());
    const BlockIdxType linear_block = b1.back();
    ASSERT_GT(linear_block, 0);

    int                                      import_calls = 0;
    std::map<std::string, std::set<int32_t>> captured_blocks;
    resource.resource_context_.external_kv_import =
        [&](int64_t,
            const std::map<std::string, std::set<int32_t>>& imported,
            int64_t,
            std::shared_ptr<void>) -> std::shared_ptr<AsyncContext> {
        ++import_calls;
        captured_blocks = imported;
        return std::make_shared<ImmediateAllocatorContext>(/*success=*/true, /*done=*/true);
    };

    // Case 1: Only null (-1) and reserved (0) block IDs -> empty tags erased, import skipped.
    auto null_only_ctx = makeAllocatorLoadContext(/*local_matched_blocks=*/2, {Tier::HOST, Tier::DISK});
    null_only_ctx->setTargetBlocks(0, {NULL_BLOCK_IDX});
    null_only_ctx->setTargetBlocks(1, {0});
    ASSERT_TRUE(null_only_ctx->completeTransfers(2, true));
    resource.allocator_load_context_ = null_only_ctx;
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(import_calls, 0);
    EXPECT_FALSE(stream_->hasError());

    // Case 2: group_set 0 has -1 (erased), group_set 1 has valid block -> only tag1 imported.
    auto coordinator = std::make_shared<LoadContextCoordinator>(
        [](const std::shared_ptr<LoadAsyncContext>&) { return true; }, [](LoadAsyncContext&) {});
    std::vector<TransferDescriptor> descs;
    descs.emplace_back(nullptr, 0, 0, Tier::HOST, Tier::DEVICE, BlockIndicesType{1}, false);
    descs.emplace_back(nullptr, 1, 0, Tier::DISK, Tier::DEVICE, BlockIndicesType{1}, false);
    auto mixed_ctx = coordinator->create(std::move(descs), std::vector<bool>(2, false), {}, 1, 0, 1);
    mixed_ctx->setTargetBlocks(0, {NULL_BLOCK_IDX});
    mixed_ctx->setTargetBlocks(1, {linear_block});
    ASSERT_TRUE(mixed_ctx->commit());
    ASSERT_TRUE(mixed_ctx->completeTransfers(2, true));
    resource.allocator_load_context_ = mixed_ctx;
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(import_calls, 1);
    EXPECT_EQ(captured_blocks.count(tag0), 0u);
    EXPECT_EQ(captured_blocks.at(tag1), (std::set<int32_t>{linear_block}));
}

TEST_F(StreamCacheResourceTest, testExternalKvImportPdfusionCudaNoopAndAsyncExport) {
    // 1. PDFUSION role with external_kv_import imports restored HOST/DISK blocks.
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();
    resource.resource_context_.role_type = RoleType::PDFUSION;
    ASSERT_TRUE(resource.initKVBlock().ok());
    const auto tag    = resource.batch_kv_cache_resource_->cacheResource(0).groupTags().at(0);
    const auto blocks = resource.batch_kv_cache_resource_->cacheResource(0).blocks(tag);
    ASSERT_FALSE(blocks.empty());

    int                                      import_calls = 0;
    std::map<std::string, std::set<int32_t>> captured_import;
    resource.resource_context_.external_kv_import =
        [&](int64_t,
            const std::map<std::string, std::set<int32_t>>& imported,
            int64_t,
            std::shared_ptr<void> pin) -> std::shared_ptr<AsyncContext> {
        ++import_calls;
        captured_import = imported;
        EXPECT_NE(pin, nullptr);
        return std::make_shared<ImmediateAllocatorContext>(/*success=*/true, /*done=*/true);
    };
    auto pdfusion_ctx = makeAllocatorLoadContext(/*local_matched_blocks=*/1, {Tier::DISK});
    pdfusion_ctx->setTargetBlocks(0, {blocks[0]});
    ASSERT_TRUE(pdfusion_ctx->completeTransfers(1, true));
    resource.allocator_load_context_ = pdfusion_ctx;
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(import_calls, 1);
    EXPECT_EQ(captured_import.at(tag), (std::set<int32_t>{blocks[0]}));
    EXPECT_FALSE(stream_->hasError());

    // 2. Null external_kv_import (CUDA/GPU path) is a clean no-op.
    resource.resource_context_.external_kv_import = nullptr;
    auto cuda_ctx = makeAllocatorLoadContext(/*local_matched_blocks=*/1, {Tier::HOST});
    cuda_ctx->setTargetBlocks(0, {blocks[0]});
    ASSERT_TRUE(cuda_ctx->completeTransfers(1, true));
    resource.allocator_load_context_ = cuda_ctx;
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_FALSE(stream_->hasError());

    // 3. Async external_kv_export on tryReleaseKVBlock() with memory cache pins blocks and defers
    // BlockTreeCache admission until export succeeds (fail-closed if on_exported is never called).
    resource.resource_context_.enable_memory_cache = true;
    const auto pool = cache_manager_->blockTreeCache()->groupSets().front()->devicePools().front();
    int                                      export_calls = 0;
    std::map<std::string, std::set<int32_t>> captured_export;
    std::shared_ptr<void>                    export_pin;
    std::function<void()>                    export_on_done;
    resource.resource_context_.external_kv_export =
        [&](int64_t,
            const std::map<std::string, std::set<int32_t>>& exported,
            int64_t,
            std::shared_ptr<void> pin,
            std::function<void()> on_exported) -> std::shared_ptr<AsyncContext> {
        ++export_calls;
        captured_export = exported;
        export_pin      = std::move(pin);
        export_on_done  = std::move(on_exported);
        return std::make_shared<ImmediateAllocatorContext>(/*success=*/true, /*done=*/false);
    };

    const size_t tree_nodes_before = cache_manager_->blockTreeCache()->getStats().tree_node_count;
    stream_->generate_status_->status = StreamState::FINISHED;
    resource.releaseResource();
    EXPECT_EQ(export_calls, 1);
    ASSERT_NE(export_pin, nullptr);
    ASSERT_TRUE(static_cast<bool>(export_on_done));
    EXPECT_EQ(captured_export.at(tag), (std::set<int32_t>(blocks.begin(), blocks.end())));
    // Physical blocks remain ref-pinned after stream free(), and cache tree has not admitted them yet.
    EXPECT_GE(pool->refCount(blocks[0]), 1u);
    EXPECT_EQ(cache_manager_->blockTreeCache()->getStats().tree_node_count, tree_nodes_before);

    // Invoking on_exported admits blocks into BlockTreeCache; releasing pin drops PD_CONNECTOR refcount.
    export_on_done();
    EXPECT_GT(cache_manager_->blockTreeCache()->getStats().tree_node_count, tree_nodes_before);
    export_pin.reset();
}

TEST_F(StreamCacheResourceTest, DpDeferredAllocatorLoadPinsRankAndRollbackResetsDpRank) {
    // block_num = 12, dp_size = 2 -> ppr = 6 -> rank 0 = 5 blocks, rank 1 = 6 blocks.
    auto cache_config = test::makeSimpleMhaCacheConfig(
        /*layer_num=*/1, /*block_num=*/12, /*tokens_per_block=*/2, DataType::TYPE_INT8);
    ParallelismConfig parallelism;
    parallelism.world_size = 1;
    parallelism.dp_size    = 2;
    auto dp_manager =
        std::make_shared<KVCacheManager>(cache_config, false, nullptr, KVCacheConfig{}, parallelism);
    ASSERT_TRUE(dp_manager->init());

    auto real_allocator = dp_manager->coordinator_manager_;
    auto pool           = real_allocator->groupBlockPools().front();
    ASSERT_EQ(pool->numDpRanks(), 2u);
    ASSERT_EQ(pool->totalBlocksNumForRank(0), 5u);
    ASSERT_EQ(pool->totalBlocksNumForRank(1), 6u);

    auto mock_allocator                = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(dp_manager->config_);
    mock_allocator->num_dp_ranks_      = real_allocator->num_dp_ranks_;
    mock_allocator->block_tree_cache_  = real_allocator->block_tree_cache_;
    mock_allocator->kv_cache_groups_   = real_allocator->kv_cache_groups_;
    mock_allocator->full_group_ids_    = real_allocator->full_group_ids_;
    mock_allocator->linear_group_ids_  = real_allocator->linear_group_ids_;
    mock_allocator->swa_group_ids_     = real_allocator->swa_group_ids_;
    mock_allocator->group_block_pools_ = real_allocator->group_block_pools_;
    mock_allocator->cp_slot_mapper_    = real_allocator->cp_slot_mapper_;
    mock_allocator->reserve_block_num_ = real_allocator->reserve_block_num_;
    std::shared_ptr<LoadAsyncContext> pending_ctx;
    int                               resolved_dp_rank_seen = -1;
    ON_CALL(*mock_allocator, initMallocForCommonLen(testing::_))
        .WillByDefault(testing::Invoke([&](const MallocInfo& info) {
            resolved_dp_rank_seen = info.dp_rank;
            auto result           = real_allocator->initMallocForCommonLen(info);
            if (result.success) {
                pending_ctx = makeAllocatorLoadContext(/*local_matched_blocks=*/1, {Tier::HOST}, /*commit=*/false);
                const auto& blocks = info.batch_kv_cache_resource->blocks(0, "default");
                if (!blocks.empty()) {
                    pending_ctx->setTargetBlocks(0, {blocks.front()});
                }
                result.async_context = pending_ctx;
            }
            return result;
        }));
    ON_CALL(*mock_allocator, incrMalloc(testing::_)).WillByDefault(testing::Invoke([&](const MallocInfo& info) {
        return real_allocator->incrMalloc(info);
    }));
    ON_CALL(*mock_allocator, free(testing::_)).WillByDefault(testing::Invoke([&](const FreeInfo& info) {
        real_allocator->free(info);
    }));
    ON_CALL(*mock_allocator, insertIntoCache(testing::_, testing::_))
        .WillByDefault(testing::Invoke([&](const InsertInfo& info, size_t& resident_prefix_length) {
            real_allocator->insertIntoCache(info, resident_prefix_length);
        }));
    ON_CALL(*mock_allocator, singleBatchNeedBlocks(testing::_, testing::_, testing::_))
        .WillByDefault(testing::Invoke([&](const BatchKVCacheResourcePtr& res, int seq_len, int reserve_step) {
            return real_allocator->singleBatchNeedBlocks(res, seq_len, reserve_step);
        }));
    ON_CALL(*mock_allocator, seqSizePerBlock()).WillByDefault(testing::Invoke([&]() {
        return real_allocator->seqSizePerBlock();
    }));
    ON_CALL(*mock_allocator, getNeedBlocks(testing::_)).WillByDefault(testing::Invoke([&](const MallocInfo& info) {
        return real_allocator->getNeedBlocks(info);
    }));
    ON_CALL(*mock_allocator, availableBlocksNum()).WillByDefault(testing::Invoke([&]() {
        return real_allocator->availableBlocksNum();
    }));
    ON_CALL(*mock_allocator, totalBlocksNum()).WillByDefault(testing::Invoke([&]() {
        return real_allocator->totalBlocksNum();
    }));
    ON_CALL(*mock_allocator, maxAvailableTokensNum()).WillByDefault(testing::Invoke([&]() {
        return real_allocator->maxAvailableTokensNum();
    }));
    dp_manager->coordinator_manager_ = mock_allocator;

    auto make_dp_stream = [&](const std::vector<int>& tokens, int64_t req_id) {
        ResourceContext rc;
        rc.cache_manager = dp_manager;
        rc.reuse_cache   = true;
        rc.role_type     = RoleType::PDFUSION;

        ModelConfig model_cfg;
        model_cfg.max_seq_len = 2048;
        RuntimeConfig runtime_cfg;

        auto gen_input                           = std::make_shared<GenerateInput>();
        auto gen_cfg                             = std::make_shared<GenerateConfig>();
        gen_input->request_id                    = req_id;
        gen_cfg->reuse_cache                     = true;
        gen_cfg->num_return_sequences            = 1;
        gen_input->input_ids                     = torch::tensor(tokens, torch::kInt32);
        gen_input->generate_config               = gen_cfg;
        return std::make_shared<NormalGenerateStream>(gen_input, model_cfg, runtime_cfg, rc, nullptr);
    };

    // 1. Deferred allocator load commits dpRank() BEFORE loadCacheDone() and materializes all blocks inside rank 1.
    auto s1 = make_dp_stream({1, 2, 3, 4}, /*req_id=*/101);
    s1->setEligibleDpRankMask(1ULL << 1);
    auto& res1 = s1->streamCacheResource();
    ASSERT_TRUE(res1.initKVBlock().ok());
    ASSERT_NE(res1.allocator_load_context_, nullptr);
    EXPECT_EQ(resolved_dp_rank_seen, 1);
    EXPECT_EQ(s1->dpRank(), 1);
    EXPECT_FALSE(res1.loadCacheDone());

    ASSERT_TRUE(pending_ctx->completeTransfers(1, true));
    EXPECT_TRUE(res1.loadCacheDone());
    EXPECT_FALSE(s1->hasError());
    EXPECT_EQ(s1->dpRank(), 1);
    for (const auto b : res1.kvCache().blocks(0, "default")) {
        EXPECT_EQ(pool->blockToRank(b), 1u);
    }

    // Incremental allocation stays in rank 1 while rank 0 stays untouched.
    ASSERT_TRUE(res1.incrKVBlock(/*seq_len_override=*/6).ok());
    for (const auto b : res1.kvCache().blocks(0, "default")) {
        EXPECT_EQ(pool->blockToRank(b), 1u);
    }
    EXPECT_EQ(pool->freeBlocksNumForRank(0), pool->totalBlocksNumForRank(0));

    res1.releaseResource();
    EXPECT_EQ(pool->freeBlocksNumForRank(1), pool->totalBlocksNumForRank(1));

    // 2. Async load failure resets dpRank() to -1 on finalizeAllocatorLoad() / releaseResource() rollback.
    auto s2 = make_dp_stream({10, 11, 12, 13}, /*req_id=*/102);
    s2->setEligibleDpRankMask(1ULL << 1);
    auto& res2 = s2->streamCacheResource();
    ASSERT_TRUE(res2.initKVBlock().ok());
    ASSERT_NE(res2.allocator_load_context_, nullptr);
    EXPECT_EQ(s2->dpRank(), 1);
    ASSERT_TRUE(pending_ctx->completeTransfers(1, false));
    EXPECT_TRUE(res2.loadCacheDone());
    res2.releaseResource();
    EXPECT_EQ(s2->dpRank(), -1);
    EXPECT_EQ(pool->freeBlocksNumForRank(1), pool->totalBlocksNumForRank(1));

    // 3. Deferred release on mid-LOAD cancel/timeout frees blocks and resets dpRank() to -1 cleanly.
    auto s3 = make_dp_stream({20, 21, 22, 23}, /*req_id=*/103);
    s3->setEligibleDpRankMask(1ULL << 0);
    auto& res3 = s3->streamCacheResource();
    ASSERT_TRUE(res3.initKVBlock().ok());
    ASSERT_NE(res3.allocator_load_context_, nullptr);
    EXPECT_EQ(s3->dpRank(), 0);
    // Defer release while load is in flight, then settle.
    res3.releaseResource();
    EXPECT_EQ(s3->dpRank(), -1);
    ASSERT_TRUE(pending_ctx->completeTransfers(1, false));
    EXPECT_EQ(pool->freeBlocksNumForRank(0), pool->totalBlocksNumForRank(0));
    EXPECT_EQ(pool->freeBlocksNumForRank(1), pool->totalBlocksNumForRank(1));

    dp_manager->coordinator_manager_ = real_allocator;
}

}  // namespace rtp_llm
