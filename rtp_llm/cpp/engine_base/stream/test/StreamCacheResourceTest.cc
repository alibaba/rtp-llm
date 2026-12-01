#include "rtp_llm/cpp/utils/DecodePublicationTest.h"

#include "gtest/gtest.h"
#include "gmock/gmock.h"

#include "kmonitor/client/MetricsReporter.h"
#include "kmonitor/client/core/MetricsData.h"

#define private public
#define protected public
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/distribute/context_parallel/CpManager.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/KVCacheHashUtil.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/test/mock/MockCoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheFactory.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DeviceBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BoundedThreadTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/StorageBackend.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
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
#include <map>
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

std::shared_ptr<LoadAsyncContext>
makeAllocatorLoadContext(size_t matched_blocks, const std::vector<Tier>& source_tiers, bool commit = true) {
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
    auto context =
        coordinator->create(std::move(descriptors), std::vector<bool>(source_tiers.size(), false), matched_blocks);
    EXPECT_TRUE(coordinator->registerContext(context));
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

    // Observe the existing call points without admitting a real publication.
    // Keeping admission untouched lets the same request reach both points.
    std::function<void(const BatchKVCacheResource&, size_t, bool)> observe_completed_decode;
    bool captureCompletedDecode(const BatchKVCacheResource& resource, size_t end, bool finished) override {
        if (observe_completed_decode) observe_completed_decode(resource, end, finished);
        return false;
    }

    bool is_decode_backend{false};
    StorageWriteTask prepareWrite(StorageRequest request) override {
        // Match KVCM's ordinary D write gate before the generic code takes pins.
        if (is_decode_backend && !request.decode_completion) return {};
        return StorageBackend::prepareWrite(std::move(request));
    }

    bool allow_decode_preparation{false};
    size_t decode_reservations{0};
    size_t last_reserved_bytes{0};
    std::shared_ptr<StorageCompletionAdmission> next_decode_admission;
    std::function<bool(const BatchKVCacheResource&, size_t, DecodePublicationPrepare)> on_enqueue_completed_decode;
    bool canStartDecodePublication(const BatchKVCacheResource&) const override {
        return allow_decode_preparation;
    }
    std::shared_ptr<StorageCompletionAdmission> reserveDecodePublication(size_t bytes) override {
        EXPECT_GT(bytes, 0u);
        ++decode_reservations;
        last_reserved_bytes = bytes;
        return next_decode_admission;
    }
    bool enqueueCompletedDecode(const BatchKVCacheResource& resource, size_t computed_end,
                                DecodePublicationPrepare prepare_source) override {
        if (on_enqueue_completed_decode) {
            return on_enqueue_completed_decode(resource, computed_end, std::move(prepare_source));
        }
        return StorageBackend::enqueueCompletedDecode(resource, computed_end, std::move(prepare_source));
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

    void prepareResourceWithCacheConfig(CacheConfig             cache_config,
                                        const std::vector<int>& input_tokens,
                                        bool                    reuse_cache,
                                        RoleType                role_type,
                                        const KVCacheConfig&    kv_cache_config = {},
                                        int                     return_sequences = 2,
                                        int                     cp_size = 1) {
        cache_config.local_kv_cache_sharded = cp_size > 1;
        PDSepConfig pd_sep_config;
        pd_sep_config.role_type = role_type;
        cache_manager_          = std::make_shared<KVCacheManager>(cache_config,
                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          kv_cache_config,
                                                          ParallelismConfig{},
                                                          RuntimeConfig{},
                                                          SpeculativeExecutionConfig{},
                                                          pd_sep_config,
                                                          CacheStoreConfig{},
                                                          false,
                                                          std::make_shared<const CpManager>(0, cp_size));
        ASSERT_TRUE(cache_manager_->init());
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
        generate_config->num_return_sequences = return_sequences;
        generate_input->input_ids =
            torch::tensor(std::vector<int32_t>(input_tokens.begin(), input_tokens.end()), torch::kInt32);
        generate_input->generate_config = generate_config;
        ModelConfig model_config;
        model_config.attn_config.tokens_per_block = 2;
        RuntimeConfig runtime_config;
        model_config.max_seq_len = 2048;
        stream_                  = std::make_shared<NormalGenerateStream>(
            generate_input, model_config, runtime_config, resource_context, nullptr);
        stream_->generate_status_->status = StreamState::RUNNING;
    }

    std::shared_ptr<StreamReadStorageBackend>
    prepareStorageBackendResource(bool                      block_matches,
                                  bool                      seed_host         = false,
                                  RoleType                  role_type         = RoleType::PDFUSION,
                                  bool                      seed_resident     = false,
                                  std::chrono::milliseconds timeout           = std::chrono::seconds(10),
                                  int                       min_replica_count = 0,
                                  int                       return_sequences  = 2,
                                  const std::vector<int>&    input_tokens      = {1, 2, 3, 4, 5, 6}) {
        KVCacheConfig kv_cache_config;
        kv_cache_config.enable_remote_cache    = true;
        kv_cache_config.kvcm_min_replica_count = min_replica_count;
        kv_cache_config.enable_memory_cache    = seed_host;
        kv_cache_config.memory_cache_size_mb   = seed_host ? 1 : 0;
        KVCacheConfig manager_kv_cache_config  = kv_cache_config;
        // The manager must not construct a real KVCM client before this test
        // replaces its BlockTreeCache with the controllable fake backend.
        manager_kv_cache_config.enable_remote_cache = false;
        prepareResourceWithCacheConfig(
            init_config(), input_tokens, /*reuse_cache=*/true, role_type, manager_kv_cache_config, return_sequences);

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
            group->releaseSingleBlock(Tier::HOST, block, BlockTreeRefType::CACHE);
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

#define CHECK_BLOCK(block_vec, outter_size, inner_size)                                                                \
    do {                                                                                                               \
        SCOPED_TRACE("checkBlockFunc");                                                                                \
        checkBlockFunc(block_vec, outter_size, inner_size);                                                            \
    } while (0)

protected:
    int reuseBlockTokens() const {
        return cache_manager_->cacheProjection().reuseBlockTokens();
    }

    autil::EnvGuard                 perf_scope;
    GenerateStreamPtr               stream_;
    std::shared_ptr<KVCacheManager> cache_manager_;
};

namespace {
// Call-point/owner coverage with a reduced native-policy layout (one target
// layer, no indexer/HCA). No model writer, executor event, SDK I/O or STATE/SWA
// byte proof. Weak observers must not extend the source lifetime.
struct PublicationGroupSnapshot {
    BlockIndicesType physical, kernel, endpoint_blocks, pinned;
    std::weak_ptr<BlockIds> owner;
    std::vector<std::weak_ptr<const DecodeEndpoint::PageHold>> holds;
    std::vector<uint32_t> refs;
};
struct PublicationCallSnapshot {
    std::string phase;
    size_t end{0};
    size_t endpoint_end{0};
    bool aligned{false};
    CacheKeysType keys;
    std::weak_ptr<const DecodeEndpoint> endpoint;
    std::map<std::string, PublicationGroupSnapshot> groups;
};
struct PublicationObservations {
    std::string phase;
    std::vector<PublicationCallSnapshot> calls;
};
} // namespace

class PublicationCallPointTest: public StreamCacheResourceTest {
protected:
    void prepare(bool dspark, RoleType role = RoleType::DECODE, bool retained = false, int input_length = 255) {
        ModelConfig model;
        model.model_type = "deepseek_v41";
        model.num_layers = 1;
        model.max_seq_len = 2048;
        model.vocab_size = 1000;
        model.special_tokens.eos_token_id = 999;
        model.data_type = DataType::TYPE_BF16;
        model.attn_config.head_num = model.attn_config.kv_head_num = 1;
        model.attn_config.size_per_head = 512;
        model.attn_config.use_mla = true;
        model.attn_config.tokens_per_block = 256;
        model.attn_config.kernel_tokens_per_block = 128;
        model.attn_config.sliding_window = 128;
        model.hybrid_attention_config.hybrid_attention_types.assign(1, HybridAttentionType::NONE);
        model.cache_min_replay_tokens = 1;
        model.cache_key_hash_seed = 0x4453563431494631LL;
        auto full = test::makeDsv4Desc("csa_kv", "compressed_kv", 288, DataType::TYPE_UINT8, 2);
        full.block_stride_bytes_alignment = 4608;
        auto state = test::makeDsv4Desc("csa_state", "fixed_state", 1024, DataType::TYPE_FP32);
        state.compression_ratio = 2;
        state.state_ring_overlap = 0;
        auto swa = test::makeDsv4Desc("swa_kv", "sliding_window_kv", 528, DataType::TYPE_UINT8);
        swa.block_stride_bytes_alignment = 16896;
        model.kv_cache_spec_descs = {{full, state, swa}};
        auto draft = model;
        draft.num_layers = 3;
        draft.hybrid_attention_config.hybrid_attention_types.assign(3, HybridAttentionType::NONE);
        draft.kv_cache_spec_descs.assign(3, {swa});
        SpeculativeExecutionConfig speculation;
        speculation.type = dspark ? SP_TYPE_DSPARK : SP_TYPE_NONE;
        speculation.gen_num_per_cycle = dspark ? 5 : 0;
        ParallelismConfig parallel;
        parallel.role_type = role;
        parallel.prefill_cp_config.prefill_cp_size = 1;
        PDSepConfig pd;
        pd.role_type = role;
        KVCacheConfig settings; // No real SDK or local cache insertion in this unit test.
        auto config = CacheConfigCreator::createConfig(model, parallel, settings, speculation,
                                                       dspark ? &draft : nullptr);
        config.finalizeBlockNums(8, RuntimeConfig{});
        cache_manager_ = std::make_shared<KVCacheManager>(config, false, nullptr, settings, parallel,
                                                         RuntimeConfig{}, speculation, pd);
        ASSERT_TRUE(cache_manager_->init());
        cache_manager_->stopFrozenTaskRecovery();
        cache_manager_->stopMissingCleanup();
        cache_manager_->stopMetricsReporter();
        backend_ = std::make_shared<StreamReadStorageBackend>();
        backend_->is_decode_backend = role == RoleType::DECODE;
        cache_manager_->coordinator_manager_->block_tree_cache_.reset();
        cache_manager_->block_tree_cache_.reset();
        settings.enable_remote_cache = true;
        auto cache = createBlockTreeCache(config, settings, cache_manager_->coordinator_manager_, parallel, backend_);
        ASSERT_NE(cache, nullptr);
        cache_manager_->block_tree_cache_ = cache;
        cache_manager_->coordinator_manager_->attachBlockTreeCache(cache);

        ResourceContext context;
        context.cache_manager = cache_manager_;
        context.role_type = role;
        context.reuse_cache = true;
        context.enable_device_cache = false; // Release frees pages instead of inserting local cache entries.
        auto input = std::make_shared<GenerateInput>();
        input->input_ids = torch::ones({input_length}, torch::kInt32);
        input->generate_config = std::make_shared<GenerateConfig>();
        input->generate_config->num_return_sequences = 1;
        input->generate_config->max_new_tokens = 3;
        input->need_release_resource = !retained;
        stream_ = std::make_shared<NormalGenerateStream>(input, model, RuntimeConfig{}, context, nullptr);
        stream_->generate_status_->status = StreamState::RUNNING;
        auto& resource = stream_->streamCacheResource();
        ASSERT_TRUE(resource.initKVBlock().ok());
        ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
        observations_ = std::make_shared<PublicationObservations>();
        std::weak_ptr<KVCacheManager> manager = cache_manager_;
        backend_->observe_completed_decode = [manager, observations = observations_](const auto& value, size_t end, bool done) {
            ASSERT_TRUE(done);
            ASSERT_EQ(value.batchSize(), 1);
            const auto live_manager = manager.lock();
            ASSERT_TRUE(live_manager);
            PublicationCallSnapshot snapshot;
            snapshot.phase = observations->phase;
            snapshot.end = end;
            snapshot.aligned = value.lastBlockAligned();
            ASSERT_TRUE(value.decode_publication_keys);
            snapshot.keys = *value.decode_publication_keys;
            snapshot.endpoint = value.decode_endpoint;
            if (value.decode_endpoint) snapshot.endpoint_end = value.decode_endpoint->end;
            const auto& tags = live_manager->cacheConfig().groupTags();
            const auto& pools = live_manager->coordinator_manager_->groupBlockPools();
            for (size_t i = 0; i < tags.size(); ++i) {
                auto& group = snapshot.groups[tags[i]];
                group.physical = value.blocks(0, tags[i]);
                group.kernel = value.kernelBlocks(0, tags[i]);
                group.owner = value.groupBlockIds(0, tags[i]);
                ASSERT_FALSE(group.owner.expired());
                ASSERT_FALSE(group.physical.empty());
                const size_t kernel_pages = tags[i] == "csa_kv" ? 2 : 1;
                EXPECT_EQ(live_manager->cacheConfig().topology().group(tags[i]).kernelBlocksPerKvBlock(), kernel_pages);
                EXPECT_EQ(group.kernel.size(), group.physical.size() * kernel_pages);
                for (auto block : group.physical) {
                    if (isNullBlockIdx(block)) continue;
                    ASSERT_TRUE(pools[i]->isAllocated(block));
                    group.refs.push_back(pools[i]->refCount(block));
                    EXPECT_GT(group.refs.back(), 0u);
                }
                if (value.decode_endpoint) {
                    const auto blocks = value.decode_endpoint->blocks.find(tags[i]);
                    if (blocks != value.decode_endpoint->blocks.end()) group.endpoint_blocks = blocks->second;
                    const auto found = value.decode_endpoint->pages.find(tags[i]);
                    if (found != value.decode_endpoint->pages.end()) {
                        for (const auto& hold : found->second) {
                            ASSERT_TRUE(hold);
                            ASSERT_TRUE(hold->pool->isAllocated(hold->block));
                            EXPECT_GT(hold->pool->refCount(hold->block), 0u);
                            ASSERT_TRUE(hold->pin);
                            EXPECT_EQ(hold->pin.get(), hold->pool.get());
                            EXPECT_EQ(hold->pin.get_deleter().block, hold->block);
                            EXPECT_NE(hold->pin.get_deleter().release, nullptr);
                            group.pinned.push_back(hold->block);
                            group.holds.push_back(hold);
                        }
                    }
                }
            }
            observations->calls.push_back(std::move(snapshot));
        };
    }

    void finish(bool dspark, bool expect_capture = true) {
        auto token = torch::ones({1, 1}, torch::kInt32);
        stream_->update({token, 1}); // Context result; no complete D endpoint yet.
        ASSERT_FALSE(stream_->hasError());
        ASSERT_EQ(stream_->seqLength(), 256);
        auto& resource = stream_->streamCacheResource();
        if (dspark) stream_->setReserveStep(2); // Two accepted tokens below; no real proposer is run.
        ASSERT_TRUE(resource.incrKVBlock().ok());
        if (dspark && expect_capture) {
            const auto& value = resource.kvCache();
            const auto& tags = cache_manager_->cacheConfig().groupTags();
            auto ids = torch::full({static_cast<int64_t>(tags.size()), 1, value.curBlocksNum()},
                                   NULL_BLOCK_IDX, torch::kInt32);
            for (size_t i = 0; i < tags.size(); ++i) {
                const auto& blocks = value.blocks(0, tags[i]);
                std::copy(blocks.begin(), blocks.end(), ids.data_ptr<int32_t>() + i * ids.size(2));
            }
            auto endpoint = cache_manager_->retainDecodeEndpoint(ids, tags, 0, 256);
            ASSERT_TRUE(endpoint);
            ASSERT_FALSE(endpoint->pages.empty());
            stream_->setDecodePublicationCandidates({endpoint});
            endpoint.reset(); // Only the real request resource owns it from here.
        }
        if (dspark) {
            auto buffer = std::make_shared<SpeculativeExecutorStreamOutput>();
            buffer->tokens = torch::zeros({1, 6}, torch::kInt32);
            stream_->setSPOutputBuffer(buffer);
            observations_->phase = "generate_done";
            StreamSpecUpdateInfo update{torch::ones({1, 2}, torch::kInt32), 2, -1, {}, {}};
            update.speculative_propose_step = 5;
            update.accepted_draft_tokens = update.verified_draft_tokens = 1;
            stream_->specUpdate(update);
        } else {
            stream_->update({token, 1});
            ASSERT_FALSE(stream_->hasError());
            ASSERT_TRUE(resource.incrKVBlock().ok());
            observations_->phase = "generate_done_before_remap";
            StreamUpdateInfo update{.new_tokens = token, .num_new_tokens = 1,
                                    .src_batch_indices = torch::zeros({1}, torch::kInt32)};
            stream_->update(update); // Real batch-one remap path with identity mapping; not a reordering test.
        }
        ASSERT_FALSE(stream_->hasError());
        ASSERT_EQ(stream_->seqLength(), 258);
        ASSERT_TRUE(stream_->hasEvent(StreamEvents::GenerateDone));
        ASSERT_EQ(observations_->calls.size(), expect_capture ? 1u : 0u);
        if (expect_capture) {
            EXPECT_EQ(observations_->calls[0].end, 257u);
        }
        if (!dspark) {
            EXPECT_EQ(static_cast<bool>(resource.kvCache().decode_endpoint), expect_capture);
        }
        EXPECT_FALSE(resource.isResourceReleased());
    }

    void compareCalls(bool dspark) {
        ASSERT_EQ(observations_->calls.size(), 2u);
        const auto& before = observations_->calls[0];
        const auto& after = observations_->calls[1];
        EXPECT_EQ(after.phase, "release");
        EXPECT_EQ(before.end, after.end);
        EXPECT_EQ(before.endpoint_end, after.endpoint_end);
        EXPECT_EQ(before.keys, after.keys);
        EXPECT_FALSE(before.keys.empty());
        EXPECT_EQ(before.aligned, after.aligned);
        ASSERT_EQ(before.groups.size(), after.groups.size());
        for (const auto& [tag, group] : before.groups) {
            SCOPED_TRACE(tag);
            const auto& released = after.groups.at(tag);
            EXPECT_EQ(group.physical, released.physical);
            EXPECT_EQ(group.kernel, released.kernel);
            EXPECT_EQ(group.endpoint_blocks, released.endpoint_blocks);
            EXPECT_EQ(group.refs, released.refs);
            EXPECT_FALSE(group.owner.owner_before(released.owner));
            EXPECT_FALSE(released.owner.owner_before(group.owner));
            EXPECT_EQ(group.pinned, released.pinned);
            ASSERT_EQ(group.holds.size(), released.holds.size());
            for (size_t i = 0; i < group.holds.size(); ++i) {
                EXPECT_FALSE(group.holds[i].owner_before(released.holds[i]));
                EXPECT_FALSE(released.holds[i].owner_before(group.holds[i]));
                EXPECT_TRUE(released.holds[i].expired());
            }
        }
        EXPECT_FALSE(before.endpoint.owner_before(after.endpoint));
        EXPECT_FALSE(after.endpoint.owner_before(before.endpoint));
        EXPECT_TRUE(after.endpoint.expired());
        if (dspark) {
            EXPECT_EQ(before.endpoint_end, 256u);
            EXPECT_FALSE(before.groups.at("csa_state").pinned.empty());
            EXPECT_FALSE(before.groups.at("swa_kv").pinned.empty());
            EXPECT_FALSE(before.groups.at("csa_kv").pinned.empty());
            EXPECT_EQ(cache_manager_->cacheConfig().mtp_sub_configs.size(), 1u);
            EXPECT_EQ(cache_manager_->cacheConfig().layerIdsForGroup("swa_kv").size(), 4u);
        } else {
            EXPECT_EQ(before.endpoint_end, 256u); // Ordinary Decode also retains its complete native endpoint.
            for (const auto& [tag, group] : before.groups) {
                SCOPED_TRACE(tag);
                EXPECT_FALSE(group.endpoint_blocks.empty());
                EXPECT_FALSE(group.pinned.empty());
                EXPECT_FALSE(group.holds.empty());
            }
        }
        for (const auto& pool : cache_manager_->coordinator_manager_->groupBlockPools())
            EXPECT_EQ(pool->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR), 0u);
    }

    void cleanup() {
        if (backend_) backend_->observe_completed_decode = {};
        if (stream_) {
            stream_->streamCacheResource().setNeedReleaseResource(true);
            stream_->releaseResource();
        }
        if (backend_) backend_->shutdown();
        stream_.reset();
        cache_manager_.reset();
        backend_.reset();
        observations_.reset();
    }
    std::shared_ptr<StreamReadStorageBackend> backend_;
    std::shared_ptr<PublicationObservations> observations_;
};

TEST_F(PublicationCallPointTest, CompletedDecodeKeepsMapsOwnersAndReleasePolicy) {
    autil::EnvGuard feature("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "1");
    test::withDecodePublicationStartup([&] {
        enum class Release { IMMEDIATE, DEFERRED, CANCELLED, LOCAL_TREE };
        for (bool dspark : {false, true}) {
            for (auto mode : {Release::IMMEDIATE, Release::DEFERRED, Release::CANCELLED, Release::LOCAL_TREE}) {
                SCOPED_TRACE(dspark);
                SCOPED_TRACE(static_cast<int>(mode));
                prepare(dspark);
                ASSERT_FALSE(HasFatalFailure());
                if (mode == Release::LOCAL_TREE) {
                    ASSERT_TRUE(cache_manager_->cacheConfig().use_opaque_kv_cache_store);
                    ASSERT_TRUE(cache_manager_->cacheConfig().disable_decode_first_malloc_device_reuse);
                    stream_->streamCacheResource().resource_context_.enable_device_cache = true;
                }
                finish(dspark);
                ASSERT_FALSE(HasFatalFailure());
                if (mode == Release::CANCELLED) stream_->reportError(ErrorCode::CANCELLED, "cancel after GenerateDone");
                observations_->phase = "release";
                if (mode == Release::DEFERRED) {
                    stream_->incPendingAsyncBookkeeping();
                    auto worker = std::shared_ptr<void>(nullptr, [stream = stream_](void*) {
                        stream->decPendingAsyncBookkeepingAndMaybeRelease();
                    });
                    EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
                    EXPECT_TRUE(stream_->isDeferredReleasePending());
                    EXPECT_EQ(observations_->calls.size(), 1u);
                    EXPECT_FALSE(stream_->streamCacheResource().isResourceReleased());
                    worker.reset();
                } else {
                    EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
                }
                ASSERT_FALSE(HasFatalFailure());
                EXPECT_TRUE(stream_->streamCacheResource().isResourceReleased());
                if (mode == Release::CANCELLED) {
                    EXPECT_EQ(observations_->calls.size(), 1u);
                } else {
                    compareCalls(dspark); // Physical maps, endpoint pages and weak owner/pin lifetimes.
                    ASSERT_FALSE(HasFatalFailure());
                }
                if (mode == Release::LOCAL_TREE) {
                    EXPECT_EQ(cache_manager_->blockTreeCache()->getKeySnapshot().keys, observations_->calls[0].keys);
                    const auto& pools = cache_manager_->coordinator_manager_->groupBlockPools();
                    EXPECT_GT(pools.front()->referencedBlocksNum(BlockTreeRefType::CACHE), 0u);
                    EXPECT_EQ(backend_->writeCalls(), 0u);
                    for (const auto& pool : pools) {
                        EXPECT_EQ(pool->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR), 0u);
                    }
                }
                stream_->releaseResource(); // Public release stays idempotent in every mode.
                EXPECT_EQ(observations_->calls.size(), mode == Release::CANCELLED ? 1u : 2u);
                cleanup();
            }
        }
    }, [&] { cleanup(); TearDown(); });
}

TEST_F(PublicationCallPointTest, DSparkRemoteRejectionKeepsOriginalOpaqueLocalInsert) {
    for (const char* enabled : {"0", "1"}) {
        autil::EnvGuard feature("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", enabled);
        test::withDecodePublicationStartup([&] {
            prepare(true);
            ASSERT_FALSE(HasFatalFailure());
            if (enabled[0] == '1') {
                cache_manager_->initDSparkPublicationHandoff();
            }
            auto& resource = stream_->streamCacheResource();
            resource.resource_context_.enable_device_cache = true;
            auto& kv = resource.kvCacheMutable();
            kv.dspark_decode_publication_unit = 256;
            finish(true, false);
            ASSERT_FALSE(HasFatalFailure());
            ASSERT_FALSE(resource.cacheKeys(0).empty());
            const auto original_key = resource.cacheKeys(0).front();
            kv.dspark_release_computed_end = 257;
            backend_->allow_decode_preparation = true; // Reject before detaching the request pages.
            EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
            EXPECT_EQ(backend_->decode_reservations, enabled[0] == '1' ? 1u : 0u);
            EXPECT_EQ(backend_->writeCalls(), 0u);
            EXPECT_TRUE(resource.isResourceReleased());
            EXPECT_TRUE(observations_->calls.empty());
            EXPECT_EQ(cache_manager_->blockTreeCache()->getKeySnapshot().keys, (CacheKeysType{original_key}));
            for (const auto& pool : cache_manager_->coordinator_manager_->groupBlockPools()) {
                EXPECT_EQ(pool->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR), 0u);
            }
        }, [&] { cleanup(); TearDown(); });
    }
}

TEST_F(PublicationCallPointTest, DSparkDeferSkipsNoNewCheckpointAndReleasesNonReusableImmediately) {
    autil::EnvGuard feature("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "1");
    test::withDecodePublicationStartup([&] {
        // 1) prefillComputedEnd() already covers aligned checkpoint -> skip before reserving.
        prepare(true);
        ASSERT_FALSE(HasFatalFailure());
        cache_manager_->initDSparkPublicationHandoff();
        {
            auto& resource = stream_->streamCacheResource();
            auto& kv = resource.kvCacheMutable();
            kv.dspark_decode_publication_unit = 256;
            finish(true, false);
            ASSERT_FALSE(HasFatalFailure());
            kv.recordPrefillComputedEnd(256);
            kv.dspark_release_computed_end = 257;
            backend_->allow_decode_preparation = true;
            EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
            EXPECT_EQ(backend_->decode_reservations, 0u);
            EXPECT_EQ(backend_->writeCalls(), 0u);
            EXPECT_TRUE(resource.isResourceReleased());
        }
        cleanup();

        // 2) Mixed reusable (csa_kv) and non-reusable (swa_kv with enable_prefix_reuse=false):
        // rollback on enqueue failure preserves free(), and enqueue success charges only reusable
        // bytes and releases non-reusable blocks immediately before prepare_source runs.
        ModelConfig model;
        model.model_type = "deepseek_v41";
        model.num_layers = 2;
        model.max_seq_len = 2048;
        model.vocab_size = 1000;
        model.special_tokens.eos_token_id = 999;
        model.data_type = DataType::TYPE_BF16;
        model.attn_config.head_num = model.attn_config.kv_head_num = 1;
        model.attn_config.size_per_head = 512;
        model.attn_config.use_mla = true;
        model.attn_config.tokens_per_block = 256;
        model.attn_config.kernel_tokens_per_block = 128;
        model.attn_config.sliding_window = 128;
        model.hybrid_attention_config.hybrid_attention_types.assign(2, HybridAttentionType::NONE);
        model.cache_key_hash_seed = 0x4453563431494631LL;
        auto full = test::makeDsv4Desc("csa_kv", "compressed_kv", 288, DataType::TYPE_UINT8, 2);
        full.block_stride_bytes_alignment = 4608;
        auto swa_nonreuse = test::makeDsv4Desc("swa_kv", "sliding_window_kv", 528, DataType::TYPE_UINT8);
        swa_nonreuse.block_stride_bytes_alignment = 16896;
        swa_nonreuse.reuse->enable_prefix_reuse = false;
        model.kv_cache_spec_descs = {{full}, {swa_nonreuse}};
        SpeculativeExecutionConfig speculation;
        speculation.type = SP_TYPE_DSPARK;
        speculation.gen_num_per_cycle = 5;
        ParallelismConfig parallel;
        parallel.role_type = RoleType::DECODE;
        parallel.prefill_cp_config.prefill_cp_size = 1;
        KVCacheConfig settings;
        auto config = CacheConfigCreator::createConfig(model, parallel, settings, speculation, nullptr);
        config.finalizeBlockNums(8, RuntimeConfig{});
        ASSERT_TRUE(config.topology().group("csa_kv").policy.enable_prefix_reuse);
        ASSERT_FALSE(config.topology().group("swa_kv").policy.enable_prefix_reuse);
        kmonitor::MetricsTags tags;
        auto reporter = std::make_shared<kmonitor::MetricsReporter>("", "", tags);
        auto* op_metrics = reporter->getMetricsGroup<RtpLLMCacheOperationMetrics>();
        ASSERT_NE(op_metrics, nullptr);
        ASSERT_NE(op_metrics->free_qps_metric, nullptr);
        auto expect_free_qps = [&](double expected) {
            auto* series = op_metrics->free_qps_metric->DeclareMetric(&tags);
            ASSERT_NE(series, nullptr);
            kmonitor::MetricsRecord record(nullptr, nullptr, 0);
            series->Snapshot(&record, 1000);
            EXPECT_TRUE(op_metrics->free_qps_metric->UndeclareMetric(series));
            ASSERT_EQ(record.Values().size(), 1u);
            EXPECT_DOUBLE_EQ(std::stod(record.Values().front()->Value()), expected);
        };
        cache_manager_ = std::make_shared<KVCacheManager>(config, false, reporter, settings, parallel,
                                                          RuntimeConfig{}, speculation, PDSepConfig{});
        ASSERT_TRUE(cache_manager_->init());
        cache_manager_->stopFrozenTaskRecovery();
        cache_manager_->stopMissingCleanup();
        cache_manager_->stopMetricsReporter();
        cache_manager_->initDSparkPublicationHandoff();
        backend_ = std::make_shared<StreamReadStorageBackend>();
        backend_->is_decode_backend = true;
        backend_->allow_decode_preparation = true;
        backend_->next_decode_admission = std::make_shared<StorageCompletionAdmission>();
        cache_manager_->coordinator_manager_->block_tree_cache_.reset();
        cache_manager_->block_tree_cache_.reset();
        settings.enable_remote_cache = true;
        auto cache = createBlockTreeCache(config, settings, cache_manager_->coordinator_manager_, parallel, backend_);
        ASSERT_NE(cache, nullptr);
        cache_manager_->block_tree_cache_ = cache;
        cache_manager_->coordinator_manager_->attachBlockTreeCache(cache);

        const auto& tags_list = cache_manager_->cacheConfig().groupTags();
        const auto& pools = cache_manager_->coordinator_manager_->groupBlockPools();
        const size_t full_idx = static_cast<size_t>(std::find(tags_list.begin(), tags_list.end(), "csa_kv") - tags_list.begin());
        const size_t swa_idx = static_cast<size_t>(std::find(tags_list.begin(), tags_list.end(), "swa_kv") - tags_list.begin());
        ASSERT_LT(full_idx, pools.size());
        ASSERT_LT(swa_idx, pools.size());

        enum class EnqueueMode {
            Reject,
            Throw,
            AcceptedThenDiscarded,
            DeferPrepare,
            PrepareBeforeImmediateRelease,
        };
        auto run_case = [&](EnqueueMode mode) {
            SCOPED_TRACE(static_cast<int>(mode));
            ASSERT_NO_FATAL_FAILURE(expect_free_qps(0.0));
            ResourceContext context;
            context.cache_manager = cache_manager_;
            context.role_type = RoleType::DECODE;
            context.reuse_cache = true;
            context.enable_device_cache = false;
            auto input = std::make_shared<GenerateInput>();
            input->input_ids = torch::ones({255}, torch::kInt32);
            input->generate_config = std::make_shared<GenerateConfig>();
            input->generate_config->num_return_sequences = 1;
            input->generate_config->max_new_tokens = 3;
            stream_ = std::make_shared<NormalGenerateStream>(input, model, RuntimeConfig{}, context, nullptr);
            stream_->generate_status_->status = StreamState::RUNNING;
            observations_ = std::make_shared<PublicationObservations>();
            auto& resource = stream_->streamCacheResource();
            ASSERT_TRUE(resource.initKVBlock().ok());
            ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
            finish(true, false);
            ASSERT_FALSE(HasFatalFailure());
            auto& kv = resource.kvCacheMutable();
            kv.dspark_decode_publication_unit = 256;
            kv.dspark_release_computed_end = 257;
            const size_t full_blocks = kv.blocks(0, "csa_kv").size();
            ASSERT_EQ(full_blocks, 2u);
            ASSERT_GT(kv.blocks(0, "swa_kv").size(), 0u);

            StorageBackend::DecodePublicationPrepare pending_prepare;
            std::shared_ptr<const BatchKVCacheResource> prepared_inline;
            backend_->on_enqueue_completed_decode = [&](const BatchKVCacheResource&, size_t,
                                                        StorageBackend::DecodePublicationPrepare prepare_fn) {
                switch (mode) {
                case EnqueueMode::Reject:
                    return false;
                case EnqueueMode::Throw:
                    throw std::runtime_error("simulated enqueue failure");
                case EnqueueMode::AcceptedThenDiscarded:
                    pending_prepare = std::move(prepare_fn);
                    return true;
                case EnqueueMode::DeferPrepare:
                    pending_prepare = std::move(prepare_fn);
                    return true;
                case EnqueueMode::PrepareBeforeImmediateRelease:
                    prepared_inline = prepare_fn();
                    expect_free_qps(0.0);
                    return true;
                }
                return false;
            };
            EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
            ASSERT_FALSE(HasFatalFailure());
            EXPECT_TRUE(resource.isResourceReleased());
            EXPECT_EQ(backend_->last_reserved_bytes, full_blocks * pools[full_idx]->blockSizeBytes());
            if (mode == EnqueueMode::Reject || mode == EnqueueMode::Throw) {
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REQUEST), 0u);
                EXPECT_EQ(pools[swa_idx]->referencedBlocksNum(DeviceBlockRefType::REQUEST), 0u);
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR), 0u);
                ASSERT_NO_FATAL_FAILURE(expect_free_qps(1.0));
            } else if (mode == EnqueueMode::AcceptedThenDiscarded) {
                // Non-reusable SWA blocks were released immediately; FULL blocks stay held until callback is discarded.
                EXPECT_EQ(pools[swa_idx]->referencedBlocksNum(DeviceBlockRefType::REQUEST), 0u);
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REQUEST), full_blocks);
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR), 0u);
                ASSERT_NO_FATAL_FAILURE(expect_free_qps(0.0));
                pending_prepare = {};
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REQUEST), 0u);
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR), 0u);
                ASSERT_NO_FATAL_FAILURE(expect_free_qps(1.0));
            } else if (mode == EnqueueMode::DeferPrepare) {
                // Non-reusable SWA blocks were released immediately; FULL blocks await prepare_source.
                EXPECT_EQ(pools[swa_idx]->referencedBlocksNum(DeviceBlockRefType::REQUEST), 0u);
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REQUEST), full_blocks);
                ASSERT_NO_FATAL_FAILURE(expect_free_qps(0.0));
                ASSERT_TRUE(pending_prepare);
                auto prepared = pending_prepare();
                ASSERT_NE(prepared, nullptr);
                ASSERT_NE(prepared->decode_endpoint, nullptr);
                EXPECT_EQ(prepared->decode_endpoint->end, 256u);
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REQUEST), 0u);
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR), 1u);
                ASSERT_NO_FATAL_FAILURE(expect_free_qps(1.0));
                prepared.reset();
                pending_prepare = {};
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR), 0u);
                ASSERT_NO_FATAL_FAILURE(expect_free_qps(0.0));
            } else {
                // Prepare completed synchronously before immediate SWA release; FREE still emits once.
                ASSERT_NE(prepared_inline, nullptr);
                ASSERT_NE(prepared_inline->decode_endpoint, nullptr);
                EXPECT_EQ(prepared_inline->decode_endpoint->end, 256u);
                EXPECT_EQ(pools[swa_idx]->referencedBlocksNum(DeviceBlockRefType::REQUEST), 0u);
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REQUEST), 0u);
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR), 1u);
                ASSERT_NO_FATAL_FAILURE(expect_free_qps(1.0));
                prepared_inline.reset();
                EXPECT_EQ(pools[full_idx]->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR), 0u);
                ASSERT_NO_FATAL_FAILURE(expect_free_qps(0.0));
            }
            backend_->on_enqueue_completed_decode = {};
            stream_.reset();
            observations_.reset();
        };

        run_case(EnqueueMode::Reject);
        run_case(EnqueueMode::Throw);
        run_case(EnqueueMode::AcceptedThenDiscarded);
        run_case(EnqueueMode::DeferPrepare);
        run_case(EnqueueMode::PrepareBeforeImmediateRelease);
    }, [&] { if (cache_manager_) cache_manager_->stopMetricsReporter(); cleanup(); TearDown(); });
}

TEST_F(PublicationCallPointTest, FinalSampledTokenDoesNotAddALocalCacheBlock) {
    for (const char* enabled : {"0", "1"}) {
        autil::EnvGuard feature("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", enabled);
        test::withDecodePublicationStartup([&] {
            prepare(false, RoleType::DECODE, false, 511);
            ASSERT_FALSE(HasFatalFailure());
            auto& resource = stream_->streamCacheResource();
            resource.resource_context_.enable_device_cache = true;
            ASSERT_EQ(resource.cacheKeys(0).size(), 2u);
            ASSERT_FALSE(resource.kvCache().lastBlockAligned());
            const auto original_key = resource.cacheKeys(0).front();

            stream_->generateConfig()->max_new_tokens = 1;
            stream_->update({torch::ones({1, 1}, torch::kInt32), 1});
            ASSERT_EQ(stream_->seqLength(), 512);
            ASSERT_TRUE(stream_->hasEvent(StreamEvents::GenerateDone));
            EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
            EXPECT_TRUE(resource.isResourceReleased());
            EXPECT_EQ(cache_manager_->blockTreeCache()->getKeySnapshot().keys, (CacheKeysType{original_key}));
            EXPECT_EQ(backend_->writeCalls(), 0u);
        }, [&] { cleanup(); TearDown(); });
    }
}

TEST_F(PublicationCallPointTest, PrefillRetainedPrefillAndToggleOffNeverCapture) {
    for (const char* enabled : {"0", "1"}) {
        autil::EnvGuard feature("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", enabled);
        test::withDecodePublicationStartup([&] {
            for (auto role : {RoleType::PREFILL, RoleType::DECODE}) for (bool retained : {false, true}) {
                if (role == RoleType::DECODE && (retained || enabled[0] == '1')) continue;
                for (bool dspark : {false, true}) {
                    if (role == RoleType::PREFILL && dspark) continue; // P normally uses the context update.
                    SCOPED_TRACE(enabled);
                    SCOPED_TRACE(dspark);
                    SCOPED_TRACE(retained);
                    prepare(dspark, role, retained);
                    ASSERT_FALSE(HasFatalFailure());
                    finish(dspark, false); // Drive the actual old update/specUpdate publication sites too.
                    ASSERT_FALSE(HasFatalFailure());
                    observations_->phase = "release";
                    EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
                    ASSERT_FALSE(HasFatalFailure());
                    EXPECT_TRUE(observations_->calls.empty());
                    EXPECT_EQ(stream_->streamCacheResource().isResourceReleased(), !retained);
                    cleanup();
                }
            }
        }, [&] { cleanup(); });
    }
}

TEST_F(StreamCacheResourceTest, PrefillEndpointMasksKeepCanonicalReuseAndFreezeOriginalIdentity) {
    const std::vector<int>                 source{0, 1, 2, 3, 4, 5, 60, 70, 80, 90, 100, 110};
    const std::vector<int>                 prompt{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const std::vector<std::vector<size_t>> ends{
        {}, {2, 7}, {6}, {6, 2, 7}, {11}, {11, 2, 7}, {11, 6}, {11, 6, 2, 7}, {11, 6, 2, 7}};
    for (size_t i = 0; i < ends.size(); ++i) {
        SCOPED_TRACE(i);
        const size_t  mask = i == 8 ? 7 : i;
        KVCacheConfig config;
        config.reuse_cache                           = true;
        config.enable_prefill_partial_tail_reuse     = mask & 4;
        config.enable_prefill_common_prefix_recovery = mask & 2;
        if (mask & 1) {
            config.prefill_segment_before = {{2}};
            config.prefill_segment_after  = {{6}};
            if (i == 8) {
                config.prefill_segment_after = {{10}, {5}, {6}, {6}};
            }
        }
        prepareResourceWithCacheConfig(
            test::makeSimpleMhaCacheConfig(1, 32, 4, DataType::TYPE_INT8), source, true, RoleType::PREFILL, config, 1);
        ASSERT_TRUE(stream_->streamCacheResource().initKVBlock().ok());
        const auto context                = stream_->streamCacheResource().resourceContext();
        stream_->generate_status_->status = StreamState::FINISHED;
        stream_->fillSubGenerateStatus(StreamState::FINISHED);
        stream_->releaseResource();

        auto input             = std::make_shared<GenerateInput>();
        input->input_ids       = torch::tensor(prompt, torch::kInt32);
        input->generate_config = std::make_shared<GenerateConfig>();
        ModelConfig model_config;
        model_config.max_seq_len                  = 32;
        model_config.attn_config.tokens_per_block = 4;
        stream_ = std::make_shared<NormalGenerateStream>(input, model_config, RuntimeConfig{}, context, nullptr);
        stream_->generate_status_->status = StreamState::RUNNING;
        auto&      resource               = stream_->streamCacheResource();
        const auto nodes                  = cache_manager_->blockTreeCache()->tree()->size();
        ASSERT_TRUE(resource.initKVBlock().ok());
        EXPECT_EQ(stream_->reuseLength(), 4);
        EXPECT_EQ(cache_manager_->blockTreeCache()->tree()->size(), nodes);
        const auto& candidates = resource.prefill_endpoint_candidates_;
        ASSERT_EQ(candidates.has_value(), mask != 0);
        if (candidates) {
            EXPECT_EQ(candidates->token_ends, ends[i]);
            const auto original_keys                    = resource.cacheKeys(0);
            stream_->completeTokenIdsPtr()->data(0)[11] = 99;
            stream_->setSeqLength(12);
            ASSERT_TRUE(resource.incrKVBlock().ok());
            EXPECT_EQ(candidates->original_tokens, prompt);
            EXPECT_EQ(candidates->original_keys, original_keys);
            EXPECT_EQ(candidates->token_ends, ends[i]);
        }
        stream_->releaseResource();
    }
}

TEST_F(StreamCacheResourceTest, PrefillSegmentEndsUseLogicalCpPageBoundaries) {
    auto cache_config      = test::makeSimpleMhaCacheConfig(1, 32, 4, DataType::TYPE_INT8);
    auto full_policy       = cache_config.topology().groups().front().policy;
    full_policy.cp_mapping = CpBlockMappingMode::BLOCK_ROUND_ROBIN;
    test::setTestGroupPolicies(cache_config, {full_policy});
    KVCacheConfig config;
    config.reuse_cache                       = true;
    config.enable_prefill_partial_tail_reuse = true;
    config.prefill_segment_before            = {{4}, {8}};
    prepareResourceWithCacheConfig(
        cache_config, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, true, RoleType::PREFILL, config, 1, 2);
    auto& resource = stream_->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    ASSERT_TRUE(resource.prefill_endpoint_candidates_);
    EXPECT_EQ(resource.prefill_endpoint_candidates_->token_ends, (std::vector<size_t>{12, 4}));
    stream_->releaseResource();
}

TEST_F(StreamCacheResourceTest, PrefillCandidatesRespectImageBoundariesRoleAndRequestCacheSwitch) {
    const std::vector<int> prompt{0, 1, 2, 3, 4, 5, 6};
    KVCacheConfig          config;
    config.reuse_cache                           = true;
    config.enable_prefill_partial_tail_reuse     = true;
    config.enable_prefill_common_prefix_recovery = true;
    config.prefill_segment_before                = {{2}, {3}, {4}, {5}};
    for (auto role : {RoleType::PREFILL, RoleType::DECODE, RoleType::PDFUSION}) {
        for (bool request_reuse : {false, true}) {
            SCOPED_TRACE(static_cast<int>(role));
            SCOPED_TRACE(request_reuse);
            prepareResourceWithCacheConfig(
                test::makeSimpleMhaCacheConfig(1, 32, 4, DataType::TYPE_INT8), prompt, true, role, config, 1);
            auto input                          = stream_->generateInput();
            input->generate_config->reuse_cache = request_reuse;
            input->multimodal_cache_spans =
                std::make_shared<MultimodalCacheSpans>(MultimodalCacheSpans{{2, {21, 22, 23}}});
            stream_->completeTokenIdsPtr()->init(input);
            auto& resource = stream_->streamCacheResource();
            ASSERT_TRUE(resource.initKVBlock().ok());
            const auto& candidates = resource.prefill_endpoint_candidates_;
            ASSERT_EQ(candidates.has_value(), role == RoleType::PREFILL && request_reuse);
            if (candidates) {
                EXPECT_EQ(candidates->token_ends, (std::vector<size_t>{7, 2, 5}));
            }
            stream_->releaseResource();
        }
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

TEST_F(StreamCacheResourceTest, testAllocateResourceIgnoresObsoleteBenchmarkSwitch) {
    autil::EnvGuard obsolete_benchmark("RTP_DTOP_BENCH_READ_ONLY_REQUESTS", "1");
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

TEST_F(StreamCacheResourceTest, testPrefillOnlyDisablesPrefixAndDeviceCacheReuseForAllocation) {
    for (const bool ignore_request_switches : {false, true}) {
        SCOPED_TRACE(ignore_request_switches);
        prepareResource(/*reuse_cache=*/true);
        auto& resource = stream_->streamCacheResource();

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

TEST_F(StreamCacheResourceTest, AllocatorReuseRejectsInvalidCountsBeforePublishing) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();
    for (const size_t total : {size_t{0}, static_cast<size_t>(std::numeric_limits<int>::max())}) {
        auto context = makeAllocatorLoadContext(/*matched_blocks=*/1, {Tier::DEVICE});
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
    stream_->generateConfig()->aux_info = false;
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
    resource.allocator_load_context_ = makeAllocatorLoadContext(/*matched_blocks=*/1, {Tier::DEVICE});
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
    const auto timing = resource.cacheTiming();
    EXPECT_EQ(timing.local_cache_match_us, result.match_cost_time_us);
    EXPECT_EQ(timing.cache_load_wait_us, metrics.load_wait_latency_us);
    EXPECT_EQ(timing.memory_cache_load_us, 0);
    EXPECT_EQ(timing.remote_cache_match_us, 0);
    EXPECT_EQ(timing.remote_cache_read_us, 0);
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
        const auto   previous_timing = resource.cacheTiming();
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
        EXPECT_EQ(resource.cacheTiming().local_cache_match_us,
                  previous_timing.local_cache_match_us + failed.match_cost_time_us + retry.match_cost_time_us);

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

    auto load_context = makeAllocatorLoadContext(/*matched_blocks=*/1, {Tier::HOST});
    stream_->recordLoadingCacheStartTime();
    stream_->generate_status_->status = StreamState::LOADING_CACHE;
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
    const auto stages = context->loadTiming();
    const auto timing = resource.cacheTiming();
    EXPECT_EQ(timing.remote_cache_match_us, stages.backend_match_us);
    EXPECT_EQ(timing.remote_cache_read_us, stages.backend_read_us);
    EXPECT_EQ(timing.memory_cache_load_us, 0);
    EXPECT_EQ(timing.cache_join_wait_us, 0);
    EXPECT_EQ(stream_->reuseLength(), 4);
    EXPECT_EQ(stream_->localReuseLength(), 0);
    EXPECT_EQ(stream_->remoteReuseLength(), 4);
    EXPECT_EQ(resource.kvCache().cacheResource(0).deviceReuseBlockNum(), 0u);
    EXPECT_EQ(resource.kvCache().cacheResource(0).memoryReuseBlockNum(), 0u);
    EXPECT_EQ(resource.kvCache().cacheResource(0).diskReuseBlockNum(), 0u);
    EXPECT_EQ(resource.kvCache().cacheResource(0).storageBackendReuseBlockNum(), 2u);
}

TEST_F(StreamCacheResourceTest, RequestFinishFiltersRemoteReuseOnlyForSingleReplicaPrefill) {
    autil::EnvGuard feature("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "0");
    ::rtp_llm::test::withDecodePublicationStartup([&] {
    for (const auto role : {RoleType::PREFILL, RoleType::PDFUSION, RoleType::DECODE}) {
        SCOPED_TRACE(role);
        for (const int replicas : {0, 1, 2}) {
            SCOPED_TRACE(replicas);
            auto backend = prepareStorageBackendResource(false, false, role, false, std::chrono::seconds(10), replicas);
            auto& resource = stream_->streamCacheResource();
            ASSERT_TRUE(resource.initKVBlock().ok());
            ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
            auto& counts = resource.batch_kv_cache_resource_->cacheResource(0);
            counts.setDeviceReuseBlockNum(1);
            counts.setStorageBackendReuseBlockNum(1);
            auto expected = counts.cacheKeys();
            ASSERT_EQ(expected.size(), 3u);
            if (role == RoleType::PREFILL && replicas <= 1) {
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
    }, [&] { TearDown(); stream_.reset(); cache_manager_.reset(); });
}

TEST_F(StreamCacheResourceTest, CompletedPublicationKeepsRemoteAndLocalKeysIndependent) {
    autil::EnvGuard feature("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "1");
    ::rtp_llm::test::withDecodePublicationStartup([&] {
        auto backend = prepareStorageBackendResource(false, false, RoleType::DECODE, false,
                                                       std::chrono::seconds(10), 0, 1, {1, 2, 3, 4, 5});
        auto& resource = stream_->streamCacheResource();
        ASSERT_TRUE(resource.initKVBlock().ok());
        ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
        const auto original_keys = resource.cacheKeys(0);
        ASSERT_EQ(original_keys.size(), 3u);
        EXPECT_FALSE(resource.kvCache().lastBlockAligned());

        std::shared_ptr<const CacheKeysType> remote_keys;
        int captures = 0;
        backend->observe_completed_decode = [&](const BatchKVCacheResource& cache, size_t end, bool finished) {
            EXPECT_EQ(end, 6u);
            EXPECT_TRUE(finished);
            EXPECT_EQ(cache.cacheKeys(0), original_keys);
            remote_keys = cache.decode_publication_keys;
            ++captures;
            cache.decodeCompletionSubmitted() = true;
        };
        stream_->vocab_size_ = 1000;
        stream_->reportEventWithoutLock(StreamEvents::GenerateDone);
        stream_->generate_status_->status = StreamState::FINISHED;
        stream_->fillSubGenerateStatus(StreamState::FINISHED);
        StreamUpdateInfo update{torch::tensor(std::vector<int32_t>{7, 8}, torch::kInt32).reshape({1, 2}), 2};
        update.force_update_info = true;
        stream_->update(update);
        ASSERT_EQ(stream_->seqLength(), 7);
        resource.publishCompletedDecode(6);
        ASSERT_TRUE(remote_keys);
        ASSERT_EQ(remote_keys->size(), 3u);
        EXPECT_EQ(captures, 1);
        EXPECT_EQ(resource.cacheKeys(0), original_keys);
        EXPECT_FALSE(resource.kvCache().lastBlockAligned());
        EXPECT_FALSE(resource.kvCache().decode_publication_keys);

        auto expected = std::make_shared<BatchKVCacheResource>();
        expected->resetBatchSize(1);
        initCacheKeys(expected, stream_->completeTokenIdsPtr(), 2, cache_manager_->cacheConfig().cache_key_hash_seed);
        EXPECT_EQ(*remote_keys, CacheKeysType(expected->cacheKeys().begin(), expected->cacheKeys().begin() + 3));
        EXPECT_NE(remote_keys->back(), original_keys.back());

        stream_->releaseResource();
        backend->shutdown();
        EXPECT_EQ(captures, 1);
        EXPECT_THAT(cache_manager_->blockTreeCache()->getKeySnapshot().keys,
                    ::testing::UnorderedElementsAre(original_keys[0], original_keys[1]));
        EXPECT_EQ(remote_keys->size(), 3u);
    }, [&] { TearDown(); stream_.reset(); cache_manager_.reset(); });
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
        auto cache = cache_manager_->block_tree_cache_;
        ASSERT_EQ(cache->groupSets().size(), 1u);
        const auto group_id   = cache->groupSets().front()->groupSetId();
        const auto prefix_key = resource.batch_kv_cache_resource_->cacheKeys(0).front();
        const auto prefix     = cache->tree()->findNode({prefix_key});
        ASSERT_EQ(prefix.size(), 1u);
        ASSERT_TRUE(prefix.back()->group_set_resources[group_id].hasTier(Tier::HOST));
        // The helper seeds the tree directly. Register its HOST candidate as
        // a production insertion would, rather than silently omitting the heap.
        block_tree_cache_test::BlockTreeCacheTestPeer::refreshCandidateForTest(*cache, prefix.back(), group_id);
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
        EXPECT_TRUE(resource.skip_remote_cache_);
        // Finished loads may still own source tickets through this inspection
        // reference. Release them before exercising production eviction.
        context.reset();
        block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
        for (const auto tier : {Tier::DEVICE, Tier::HOST}) {
            const bool dropped = block_tree_cache_test::BlockTreeCacheTestPeer::evictOneForGroupSetForTest(
                *cache, group_id, tier, /*force_drop=*/true);
            if (resident) {
                EXPECT_FALSE(dropped);
            }
        }
        const auto remaining              = cache->tree()->findNode({prefix_key});
        const bool local_prefix_available = !remaining.empty()
                                            && (remaining.back()->group_set_resources[group_id].hasTier(Tier::DEVICE)
                                                || remaining.back()->group_set_resources[group_id].hasTier(Tier::HOST)
                                                || remaining.back()->group_set_resources[group_id].hasTier(Tier::DISK));
        ASSERT_EQ(local_prefix_available, resident);
        pool->decRef(*held);
        release_held.dismiss();
        ASSERT_TRUE(resource.initKVBlock().ok());
        ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
        EXPECT_EQ(backend->matchCalls(), 1u);
        // Retry sees the explicitly evicted ordinary prefix or the preserved
        // resident prefix. DEVICE pressure alone need not remove the HOST copy.
        EXPECT_EQ(stream_->reuseLength(), resident ? 2 : 0);
        EXPECT_EQ(stream_->deviceReuseLength(), resident ? 2 : 0);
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
            prepareResourceWithCacheConfig(
                init_config(), std::vector<int>(16, 1), true, RoleType::PREFILL, {}, 2, 2);
            auto& resource                  = stream_->streamCacheResource();
            const int reuse_unit            = reuseBlockTokens();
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

    resource.allocator_load_context_ = makeAllocatorLoadContext(/*matched_blocks=*/0, {});
    EXPECT_TRUE(resource.asyncLoadCache());
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
    EXPECT_TRUE(resource.loadCacheDone());
}

TEST_F(StreamCacheResourceTest, testAllocatorLoadContextGatesReadinessUntilDone) {
    prepareResource(/*reuse_cache=*/true);
    auto& resource = stream_->streamCacheResource();

    auto load_context                = makeAllocatorLoadContext(/*matched_blocks=*/1, {Tier::HOST});
    resource.allocator_load_context_ = load_context;

    EXPECT_TRUE(resource.asyncLoadCache());
    EXPECT_FALSE(resource.loadCacheDone());
    stream_->recordLoadingCacheStartTime();
    stream_->generate_status_->status = StreamState::LOADING_CACHE;
    const auto exposed_start_us = currentTimeUs();
    stream_->startCacheExposedWait(exposed_start_us);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT_TRUE(load_context->completeTransfers(1, true));
    const auto completed_us = load_context->completionTimeUs();
    ASSERT_GT(completed_us, exposed_start_us);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    stream_->reportEvent(StreamEvents::CanRun);
    stream_->reportEvent(StreamEvents::LoadInitiated);
    EXPECT_EQ(stream_->moveToNext(), StreamState::WAITING);
    EXPECT_EQ(stream_->getTimeInfo().cache_exposed_wait_us, completed_us - exposed_start_us);
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
    EXPECT_FALSE(stream_->hasError());
}

TEST_F(StreamCacheResourceTest, testAllocatorLoadSuccessCommitsCompleteReuse) {
    prepareResource(/*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();

    auto load_context =
        makeAllocatorLoadContext(/*matched_blocks=*/3, {Tier::DEVICE, Tier::HOST, Tier::DISK}, /*commit=*/false);
    auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
    cache_manager_->coordinator_manager_ = allocator;
    EXPECT_CALL(*allocator, initMallocForCommonLen(testing::_))
        .WillOnce(testing::Return(MallocResult{true, /*reuse_len=*/2, 0, load_context}));
    EXPECT_CALL(*allocator, incrMalloc(testing::_)).WillOnce(testing::Return(MallocResult{true, 0}));

    ASSERT_TRUE(resource.initKVBlock().ok());
    EXPECT_EQ(stream_->reuseLength(), 2);
    EXPECT_EQ(stream_->hostReuseLength(), 0);
    EXPECT_EQ(stream_->diskReuseLength(), 0);

    EXPECT_TRUE(load_context->completeTransfers(1, true));
    EXPECT_TRUE(load_context->completeTransfers(1, true));
    ASSERT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(stream_->reuseLength(), 6);
    EXPECT_EQ(stream_->initialReuseLength(), 6);
    EXPECT_EQ(stream_->localReuseLength(), 6);
    EXPECT_EQ(stream_->hostReuseLength(), 2);
    EXPECT_EQ(stream_->diskReuseLength(), 2);
    EXPECT_EQ(stream_->deviceReuseLength(), 2);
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
    prepareResourceWithCacheConfig(
        cache_config, {1, 2, 3, 4, 5, 6}, /*reuse_cache=*/true, RoleType::PREFILL, {}, 2, 2);
    auto& resource = stream_->streamCacheResource();

    auto load_context = makeAllocatorLoadContext(/*matched_blocks=*/2, {Tier::DEVICE, Tier::HOST}, /*commit=*/false);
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

TEST_F(StreamCacheResourceTest, testAllocatorLoadPendingPublishesZeroDeviceReadyReuse) {
    prepareResource(/*reuse_cache=*/true, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    stream_->setReuseLength(2);
    stream_->setMtpTokenIndex(2);
    stream_->setInitialReuseLength(2);
    stream_->setLocalReuseLength(6);
    stream_->setHostReuseLength(2);
    stream_->setDiskReuseLength(2);

    auto load_context = makeAllocatorLoadContext(/*matched_blocks=*/1, {Tier::HOST}, /*commit=*/false);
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
    auto context = makeAllocatorLoadContext(4, {Tier::DEVICE, Tier::HOST, Tier::DISK, Tier::HOST}, false);
    context->setLocalMatchLengths(1, 2);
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
    for (const char* enabled : {"0", "1"}) {
    autil::EnvGuard feature("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", enabled);
    ::rtp_llm::test::withDecodePublicationStartup([&] {
    for (const bool host_first : {false, true}) {
        for (const bool host_success : {false, true}) {
            SCOPED_TRACE(host_first);
            SCOPED_TRACE(host_success);
            prepareResourceWithCacheConfig(init_config(), std::vector<int>(16, 1), true, RoleType::PREFILL, {}, 2, 2);
            auto&                 resource  = stream_->streamCacheResource();
            const int             unit      = reuseBlockTokens();
            if (host_first || !host_success) {
                kmonitor::MetricsTags tags;
                stream_->setMetricsReporter(std::make_shared<kmonitor::MetricsReporter>("", "", tags));
            } // Disk-first / host-success also retains the original no-reporter control.
            const std::vector<Tier> tiers{Tier::DEVICE, Tier::HOST, Tier::DISK, Tier::HOST};
            stream_->setReuseLength(unit);
            auto context = makeAllocatorLoadContext(4, tiers, false);
            context->setLocalMatchLengths(1, 2);
            ASSERT_TRUE(context->commit());
            const auto complete_host = [&] { ASSERT_TRUE(context->completeTransfers(2, host_success, Tier::HOST)); };
            const auto complete_disk = [&] { ASSERT_TRUE(context->completeTransfers(1, false, Tier::DISK)); };
            if (host_first) {
                complete_host();
                EXPECT_FALSE(context->done());
                complete_disk();
            } else {
                complete_disk();
                EXPECT_FALSE(context->done());
                complete_host();
            }
            EXPECT_FALSE(context->success());
            resource.allocator_load_context_ = context;
            ASSERT_TRUE(resource.waitForAllocatorLoad().ok());
            EXPECT_EQ(stream_->reuseLength(), (host_success ? 2 : 1) * unit);
            if (host_success) {
                EXPECT_EQ(stream_->deviceReuseLength(), unit);
            }
            EXPECT_EQ(stream_->hostReuseLength(), host_success ? unit : 0);
            EXPECT_EQ(stream_->diskReuseLength(), 0);
        }
    }
    }, [&] { TearDown(); stream_.reset(); cache_manager_.reset(); });
    }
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
    auto backend = prepareStorageBackendResource(/*block_matches=*/false, /*seed_host=*/false, RoleType::PREFILL);
    kmonitor::MetricsTags tags;
    auto                  reporter = std::make_shared<kmonitor::MetricsReporter>("", "", tags);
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
    auto           context = coordinator->create({}, {}, /*matched_blocks=*/0, backend, std::move(request));
    ASSERT_TRUE(coordinator->registerContext(context));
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

TEST_F(StreamCacheResourceTest, testPrefillPermanentMaterializationFailureTerminates) {
    auto  backend  = prepareStorageBackendResource(/*block_matches=*/false, /*seed_host=*/false, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    ASSERT_EQ(resource.resourceContext().role_type, RoleType::PREFILL);

    auto coordinator = std::make_shared<LoadContextCoordinator>(
        [](const std::shared_ptr<LoadAsyncContext>&) { return true; }, [](LoadAsyncContext&) {});
    StorageRequest request{std::make_shared<CacheKeysType>(CacheKeysType{5678}), {{{"default", NULL_BLOCK_IDX}}}};
    auto           context = coordinator->create({}, {}, /*matched_blocks=*/0, backend, std::move(request));
    ASSERT_TRUE(coordinator->registerContext(context));
    context->setMatchCallback(
        [](LoadAsyncContext&, size_t) { return LoadMatchResult{false, MallocStatus::PERMANENT_RESOURCE_EXHAUSTED}; });

    resource.allocator_load_context_ = context;
    stream_->reportEvent(StreamEvents::CanRun);
    stream_->reportEvent(StreamEvents::LoadInitiated);
    stream_->generate_status_->status = StreamState::LOADING_CACHE;
    context->startBackendMatch();
    context->waitDone();

    EXPECT_EQ(stream_->moveToNext(), StreamState::WAITING);
    EXPECT_TRUE(stream_->hasError());
    EXPECT_EQ(resource.curBlocksNum(), 0);
    EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
    coordinator->shutdown();
}

TEST_F(StreamCacheResourceTest, testPrefillCoordinatorCommitFailureTerminates) {
    auto  backend  = prepareStorageBackendResource(/*block_matches=*/false, /*seed_host=*/false, RoleType::PREFILL);
    auto& resource = stream_->streamCacheResource();
    ASSERT_EQ(resource.resourceContext().role_type, RoleType::PREFILL);

    auto coordinator = std::make_shared<LoadContextCoordinator>(
        [](const std::shared_ptr<LoadAsyncContext>&) { return false; }, [](LoadAsyncContext&) {});
    StorageRequest request{std::make_shared<CacheKeysType>(CacheKeysType{9012}), {{{"default", NULL_BLOCK_IDX}}}};
    auto           context = coordinator->create({}, {}, /*matched_blocks=*/0, backend, std::move(request));
    ASSERT_TRUE(coordinator->registerContext(context));
    context->setMatchCallback([](LoadAsyncContext& current, size_t) { return current.commit(); });

    resource.allocator_load_context_ = context;
    stream_->reportEvent(StreamEvents::CanRun);
    stream_->reportEvent(StreamEvents::LoadInitiated);
    stream_->generate_status_->status = StreamState::LOADING_CACHE;
    context->startBackendMatch();
    context->waitDone();
    ASSERT_EQ(context->mallocStatus(), MallocStatus::INTERNAL_ERROR);

    EXPECT_EQ(stream_->moveToNext(), StreamState::WAITING);
    EXPECT_TRUE(stream_->hasError());
    EXPECT_EQ(resource.curBlocksNum(), 0);
    EXPECT_EQ(stream_->moveToNext(), StreamState::FINISHED);
    coordinator->shutdown();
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

    resource.allocator_load_context_ = std::make_shared<ImmediateAllocatorContext>(false);
    EXPECT_TRUE(resource.asyncLoadCache());
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(resource.allocator_load_context_, nullptr);
    EXPECT_TRUE(stream_->hasError());
    EXPECT_EQ(stream_->reuseLength(), 0);
    EXPECT_EQ(stream_->initialReuseLength(), 0);
    EXPECT_EQ(stream_->localReuseLength(), 0);
    EXPECT_EQ(stream_->deviceReuseLength(), 0);
}

TEST_F(StreamCacheResourceTest, AllocatorLoadTimeoutPreservesDeadlineStatus) {
    prepareResource(/*reuse_cache=*/true, RoleType::DECODE);
    auto& resource                   = stream_->streamCacheResource();
    resource.allocator_load_context_ = std::make_shared<CompletedAsyncContext>(
        ErrorInfo(ErrorCode::DEADLINE_EXCEEDED, "remote cache transfer timed out"));

    const auto status = resource.waitForAllocatorLoad();

    EXPECT_TRUE(absl::IsDeadlineExceeded(status));
    EXPECT_EQ(resource.allocator_load_context_, nullptr);

    resource.allocator_load_context_ = std::make_shared<CompletedAsyncContext>(
        ErrorInfo(ErrorCode::DEADLINE_EXCEEDED, "remote cache transfer timed out"));
    EXPECT_TRUE(resource.loadCacheDone());
    EXPECT_EQ(stream_->statusInfo().code(), ErrorCode::LOAD_CACHE_TIMEOUT);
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
    auto           context = coordinator->create({}, {}, 0, backend, std::move(request));
    ASSERT_TRUE(coordinator->registerContext(context));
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
