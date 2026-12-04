#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include <c10/util/ScopeExit.h>
#include "torch/all.h"
#include "gmock/gmock-actions.h"
#include "gmock/gmock-function-mocker.h"
#include "gtest/gtest.h"

#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/BatchDecodeScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/PDFusionRatioScheduler.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/stream/StreamCacheResource.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/test/mock/MockCoordinatorCacheManager.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/models_py/bindings/core/Types.h"

using namespace std;

namespace rtp_llm {

std::shared_ptr<LoadAsyncContext> makeControlledAllocatorContext() {
    auto coordinator = std::make_shared<LoadContextCoordinator>(
        [](const std::shared_ptr<LoadAsyncContext>&) { return true; }, [](LoadAsyncContext&) {});
    std::vector<TransferDescriptor> descriptors{TransferDescriptor{nullptr,
                                                                   /*group_set_id=*/0,
                                                                   /*path_index=*/0,
                                                                   Tier::HOST,
                                                                   Tier::DEVICE,
                                                                   BlockIndicesType{1},
                                                                   /*initial_owner=*/false}};
    auto                            context = coordinator->create(std::move(descriptors), {false}, {}, 1);
    if (!context) {
        throw std::runtime_error("failed to create controlled allocator context");
    }
    return context;
}

class FIFOSchedulerAsyncCacheTest: public DeviceTestBase {
protected:
    using ContextSelector = std::function<std::shared_ptr<AsyncContext>(const MallocInfo&)>;

    FIFOSchedulerAsyncCacheTest(): perf_scope("PERF_TEST", "1") {}

    void SetUp() override {
        DeviceTestBase::SetUp();
        cache_config_ = test::makeSimpleMhaCacheConfig(
            /*layer_num=*/1, /*block_num=*/21, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);
        cache_manager_ = std::make_shared<KVCacheManager>(cache_config_);
        ASSERT_TRUE(cache_manager_->init());
    }

    void TearDown() override {
        if (real_allocator_) {
            cache_manager_->coordinator_manager_ = real_allocator_;
        }
        DeviceTestBase::TearDown();
    }

    std::shared_ptr<FIFOScheduler> createScheduler(size_t max_generate_batch_size        = 100,
                                                   size_t max_inited_kv_cache_streams    = 0,
                                                   size_t max_batch_tokens_without_cache = 0,
                                                   bool   prefill_async_scheduling       = false,
                                                   size_t max_batch_tokens_size          = 8192,
                                                   size_t max_seq_len                    = 8192) {
        ModelConfig model_config;
        model_config.max_seq_len = max_seq_len;
        RuntimeConfig runtime_config;
        runtime_config.max_generate_batch_size                              = max_generate_batch_size;
        runtime_config.fifo_scheduler_config.prefill_async_scheduling       = prefill_async_scheduling;
        runtime_config.fifo_scheduler_config.max_batch_tokens_size          = max_batch_tokens_size;
        runtime_config.fifo_scheduler_config.max_inited_kv_cache_streams    = max_inited_kv_cache_streams;
        runtime_config.fifo_scheduler_config.max_batch_tokens_without_cache = max_batch_tokens_without_cache;
        PDSepConfig pd_sep_config;
        if (prefill_async_scheduling) {
            pd_sep_config.role_type = RoleType::PREFILL;
        }
        ParallelismConfig parallelism_config;
        return std::make_shared<FIFOScheduler>(
            runtime_config, model_config, pd_sep_config, parallelism_config, cache_manager_);
    }

    std::shared_ptr<PDFusionRatioScheduler> createPDFusionRatioScheduler(size_t max_generate_batch_size = 100) {
        ModelConfig model_config;
        model_config.max_seq_len = 8192;
        RuntimeConfig runtime_config;
        runtime_config.max_generate_batch_size                     = max_generate_batch_size;
        runtime_config.fifo_scheduler_config.max_batch_tokens_size = 8192;
        PDSepConfig pd_sep_config;
        pd_sep_config.role_type = RoleType::PDFUSION;
        ParallelismConfig parallelism_config;
        return std::make_shared<PDFusionRatioScheduler>(
            runtime_config, model_config, pd_sep_config, parallelism_config, cache_manager_);
    }

    GenerateStreamPtr createStream(const std::vector<int>& input_tokens        = {1, 2, 3},
                                   bool                    reuse_cache         = false,
                                   bool                    enable_memory_cache = false,
                                   int                     max_new_tokens      = 1,
                                   const std::vector<int>& variable_num_beams  = {},
                                   RoleType                role_type           = RoleType::PDFUSION) {
        ResourceContext resource_context;
        resource_context.cache_manager       = cache_manager_;
        resource_context.reuse_cache         = reuse_cache;
        resource_context.enable_memory_cache = enable_memory_cache;
        resource_context.role_type           = role_type;

        ModelConfig model_config;
        model_config.max_seq_len = 8192;
        RuntimeConfig runtime_config;

        auto query                           = std::make_shared<GenerateInput>();
        auto generate_config                 = std::make_shared<GenerateConfig>();
        query->request_id                    = next_request_id_++;
        generate_config->reuse_cache         = reuse_cache;
        generate_config->enable_memory_cache = enable_memory_cache;
        generate_config->max_new_tokens      = max_new_tokens;
        generate_config->variable_num_beams  = variable_num_beams;
        query->input_ids                     = torch::tensor(input_tokens, torch::kInt32);
        query->generate_config               = generate_config;
        return std::make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    }

    void installReadinessAllocator(ContextSelector selector) {
        real_allocator_ = cache_manager_->coordinator_manager_;
        mock_allocator_ = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
        initial_malloc_calls_ = 0;
        free_calls_           = 0;
        insert_calls_         = 0;

        ON_CALL(*mock_allocator_, initMallocForCommonLen(testing::_))
            .WillByDefault(testing::Invoke([this, selector](const MallocInfo& info) {
                ++initial_malloc_calls_;
                auto result = real_allocator_->initMallocForCommonLen(info);
                if (result.success) {
                    result.async_context = selector(info);
                }
                return result;
            }));
        ON_CALL(*mock_allocator_, incrMalloc(testing::_)).WillByDefault(testing::Invoke([this](const MallocInfo& info) {
            return real_allocator_->incrMalloc(info);
        }));
        ON_CALL(*mock_allocator_, free(testing::_)).WillByDefault(testing::Invoke([this](const FreeInfo& info) {
            ++free_calls_;
            real_allocator_->free(info);
        }));
        ON_CALL(*mock_allocator_, insertIntoCache(testing::_, testing::_))
            .WillByDefault(testing::Invoke([this](const InsertInfo& info, size_t& resident_prefix_length) {
                ++insert_calls_;
                real_allocator_->insertIntoCache(info, resident_prefix_length);
            }));
        ON_CALL(*mock_allocator_, singleBatchNeedBlocks(testing::_, testing::_, testing::_))
            .WillByDefault(
                testing::Invoke([this](const BatchKVCacheResourcePtr& resource, int seq_len, int reserve_step) {
                    return real_allocator_->singleBatchNeedBlocks(resource, seq_len, reserve_step);
                }));
        ON_CALL(*mock_allocator_, seqSizePerBlock()).WillByDefault(testing::Invoke([this]() {
            return real_allocator_->seqSizePerBlock();
        }));
        ON_CALL(*mock_allocator_, maxAvailableTokensNum()).WillByDefault(testing::Invoke([this]() {
            return real_allocator_->maxAvailableTokensNum();
        }));

        cache_manager_->coordinator_manager_ = mock_allocator_;
    }

    void installRetryableAllocator() {
        real_allocator_ = cache_manager_->coordinator_manager_;
        mock_allocator_ = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
        initial_malloc_calls_ = 0;

        ON_CALL(*mock_allocator_, totalBlocksNum()).WillByDefault(testing::Return(64));
        ON_CALL(*mock_allocator_, getNeedBlocks(testing::_)).WillByDefault(testing::Return(1));
        ON_CALL(*mock_allocator_, initMallocForCommonLen(testing::_))
            .WillByDefault(testing::Invoke([this](const MallocInfo&) {
                ++initial_malloc_calls_;
                return MallocResult{false, 0, 0, MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED};
            }));

        cache_manager_->coordinator_manager_ = mock_allocator_;
    }

protected:
    autil::EnvGuard                                                 perf_scope;
    CacheConfig                                                     cache_config_;
    std::shared_ptr<KVCacheManager>                                 cache_manager_;
    int64_t                                                         next_request_id_{1};
    CoordinatorCacheManagerPtr                                      real_allocator_;
    std::shared_ptr<testing::NiceMock<MockCoordinatorCacheManager>> mock_allocator_;
    size_t                                                          initial_malloc_calls_{0};
    size_t                                                          free_calls_{0};
    size_t                                                          insert_calls_{0};
};

namespace {

struct RunningPrefillWorkers {
    explicit RunningPrefillWorkers(FIFOScheduler&            scheduler,
                                   std::chrono::milliseconds scheduling_poll = std::chrono::seconds(1),
                                   std::chrono::milliseconds capacity_poll   = std::chrono::milliseconds(100),
                                   std::chrono::milliseconds load_poll       = std::chrono::milliseconds(3)):
        scheduler(scheduler),
        scheduling([&scheduler, scheduling_poll, capacity_poll] {
            scheduler.runPrefillScheduling(scheduling_poll, capacity_poll);
        }),
        loading([&scheduler, load_poll] { scheduler.runPrefillLoad(load_poll); }) {}

    ~RunningPrefillWorkers() {
        EXPECT_TRUE(scheduler.stop().ok());
        scheduling.join();
        loading.join();
        EXPECT_TRUE(scheduler.finalizeStop().ok());
    }

    bool waitForCandidate() {
        std::unique_lock<std::mutex> lock(scheduler.prefill_queue_mutex_);
        return scheduler.prefill_queue_changed_.wait_for(
            lock, std::chrono::seconds(5), [&] { return !scheduler.prefill_queue_.empty(); });
    }

    FIFOScheduler& scheduler;
    std::thread    scheduling;
    std::thread    loading;
};

}  // namespace

namespace {

std::shared_ptr<LoadAsyncContext> makePendingBatchDecodeLoad() {
    auto coordinator = std::make_shared<LoadContextCoordinator>(
        [](const std::shared_ptr<LoadAsyncContext>&) { return true; }, [](LoadAsyncContext&) {});
    auto context = coordinator->create({}, {}, {}, /*local_matched_blocks=*/0);
    if (!context) {
        throw std::runtime_error("failed to create batch decode load");
    }
    context->setSettlementReadyCallback([](const std::shared_ptr<LoadAsyncContext>&) {});
    return context;
}

}  // namespace

TEST_F(FIFOSchedulerAsyncCacheTest, testBatchDecodeAllocationTimeoutDoesNotFailLoadingPeer) {
    // Keep one allocator reserve block: with two free blocks only the one-token peer fits.
    auto holder = createStream(std::vector<int>(36, 1), false, false, 0, {}, RoleType::PREFILL);
    holder->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(holder->moveToNext(), StreamState::RUNNING);
    ASSERT_EQ(cache_manager_->freeBlocksNum(), 2);

    auto blocked = createStream({2, 3, 4, 5, 6}, false, false, 0, {}, RoleType::PREFILL);
    auto loading = createStream({5}, false, false, 0, {}, RoleType::PREFILL);
    auto context = makePendingBatchDecodeLoad();
    installReadinessAllocator([&](const MallocInfo& info) -> std::shared_ptr<AsyncContext> {
        return info.request_id == loading->streamId() ? context : nullptr;
    });

    RuntimeConfig runtime_config;
    runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 2;
    auto                 now           = std::chrono::steady_clock::time_point{};
    int                  loading_polls = 0;
    BatchDecodeScheduler scheduler(runtime_config, cache_manager_, nullptr, 0, std::chrono::seconds(30), [&] {
        now += std::chrono::seconds(31);
        if (loading->getStatus() == StreamState::LOADING_CACHE && ++loading_polls == 3) {
            EXPECT_TRUE(context->settle(true));
        }
        return now;
    });
    ASSERT_TRUE(scheduler.enqueue(blocked).ok());
    ASSERT_TRUE(scheduler.enqueue(loading).ok());

    auto result = scheduler.schedule();
    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result->streams.size(), 1);
    EXPECT_EQ(result->streams.front(), loading);
    EXPECT_EQ(blocked->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(blocked->statusInfo().code(), ErrorCode::MALLOC_FAILED);
    EXPECT_EQ(blocked->curBlocksNum(), 0);
    EXPECT_EQ(loading->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(loading->hasError());
    EXPECT_EQ(loading->curBlocksNum(), 1);
    EXPECT_EQ(scheduler.onflightStreams(), 1);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testBatchDecodeGivesNextAllocationItsOwnRetryBudget) {
    auto holder = createStream(std::vector<int>(38, 1), false, false, 0, {}, RoleType::PREFILL);
    holder->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(holder->moveToNext(), StreamState::RUNNING);
    ASSERT_EQ(cache_manager_->freeBlocksNum(), 1);
    auto blocked = createStream({2, 3, 4}, false, false, 0, {}, RoleType::PREFILL);
    auto peer    = createStream({5, 6, 7}, false, false, 0, {}, RoleType::PREFILL);

    RuntimeConfig runtime_config;
    runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 2;
    auto                 now              = std::chrono::steady_clock::time_point{};
    int                  peer_clock_ticks = 0;
    BatchDecodeScheduler scheduler(runtime_config, cache_manager_, nullptr, 0, std::chrono::seconds(2), [&] {
        now += std::chrono::seconds(1);
        // The first read establishes the peer's deadline. Release external resources
        // after its first failed allocation, while its independent retry budget remains.
        if (peer->hasEvent(StreamEvents::CanRun) && ++peer_clock_ticks == 2) {
            holder->reportEvent(StreamEvents::GenerateDone);
            EXPECT_EQ(holder->moveToNext(), StreamState::FINISHED);
        }
        return now;
    });
    ASSERT_TRUE(scheduler.enqueue(blocked).ok());
    ASSERT_TRUE(scheduler.enqueue(peer).ok());
    auto result = scheduler.schedule();
    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result->streams.size(), 1);
    EXPECT_EQ(result->streams.front(), peer);
    EXPECT_EQ(blocked->statusInfo().code(), ErrorCode::MALLOC_FAILED);
    EXPECT_EQ(peer->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(peer->hasError());
    EXPECT_EQ(peer->curBlocksNum(), 2);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testBatchDecodeDoesNotChargeCacheIOToAllocationWait) {
    auto stream  = createStream({1, 2, 3}, false, false, 0, {}, RoleType::PREFILL);
    auto context = makePendingBatchDecodeLoad();
    installReadinessAllocator([&](const MallocInfo&) { return context; });

    RuntimeConfig runtime_config;
    runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 1;
    auto                 now           = std::chrono::steady_clock::time_point{};
    int                  loading_polls = 0;
    BatchDecodeScheduler scheduler(runtime_config, cache_manager_, nullptr, 0, std::chrono::seconds(30), [&] {
        now += std::chrono::seconds(31);
        if (stream->getStatus() == StreamState::LOADING_CACHE && ++loading_polls == 3) {
            EXPECT_TRUE(context->settle(true));
        }
        return now;
    });
    ASSERT_TRUE(scheduler.enqueue(stream).ok());
    auto result = scheduler.schedule();
    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result->streams.size(), 1);
    EXPECT_EQ(result->streams.front(), stream);
    EXPECT_EQ(stream->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(stream->hasError());
}

TEST_F(FIFOSchedulerAsyncCacheTest, testBatchDecodeKeepsRequestTimeoutDuringCacheLoad) {
    auto stream  = createStream({1, 2, 3}, false, false, 0, {}, RoleType::PREFILL);
    auto context = makePendingBatchDecodeLoad();
    installReadinessAllocator([&](const MallocInfo&) { return context; });

    RuntimeConfig runtime_config;
    runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 1;
    auto                 now = std::chrono::steady_clock::time_point{};
    BatchDecodeScheduler scheduler(runtime_config, cache_manager_, nullptr, 0, std::chrono::seconds(30), [&] {
        if (stream->getStatus() == StreamState::LOADING_CACHE) {
            stream->generateConfig()->timeout_ms = 1;
            stream->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds() - 100 * 1000);
        }
        return now;
    });
    ASSERT_TRUE(scheduler.enqueue(stream).ok());
    auto result = scheduler.schedule();
    ASSERT_TRUE(result.ok());
    EXPECT_TRUE(result->streams.empty());
    EXPECT_EQ(stream->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::GENERATE_TIMEOUT);
    EXPECT_EQ(stream->curBlocksNum(), 0);
    EXPECT_EQ(scheduler.onflightStreams(), 0);
}

TEST_F(FIFOSchedulerAsyncCacheTest, PipelineIneligibleSingletonDoesNotReserveLoadCredit) {
    auto scheduler = createScheduler(/*max_generate_batch_size=*/1,
                                     /*max_inited_kv_cache_streams=*/1,
                                     0,
                                     /*prefill_async_scheduling=*/true,
                                     /*max_batch_tokens_size=*/4,
                                     /*max_seq_len=*/8);
    auto oversized = createStream(std::vector<int>(9, 23), false, false, 0);
    auto small     = createStream({41});
    ASSERT_TRUE(scheduler->enqueue(oversized).ok());
    ASSERT_TRUE(scheduler->enqueue(small).ok());
    RunningPrefillWorkers workers(*scheduler);

    ASSERT_TRUE(workers.waitForCandidate());
    const auto before_claim_us = autil::TimeUtility::currentTimeInMicroSeconds();
    auto       batch           = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch);
    EXPECT_GE(batch->claim_time_us, before_claim_us);
    EXPECT_LE(batch->claim_time_us, autil::TimeUtility::currentTimeInMicroSeconds());
    EXPECT_EQ(batch->streams, (std::list<GenerateStreamPtr>{small}));
    EXPECT_FALSE(oversized->hasEvent(StreamEvents::CanRun));
    small->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*batch));
}

TEST_F(FIFOSchedulerAsyncCacheTest, PipelineExhaustedInitialAllocationDoesNotHoldOnlyCredit) {
    auto scheduler = createScheduler(
        /*max_generate_batch_size=*/1, /*max_inited_kv_cache_streams=*/1, 0, /*prefill_async_scheduling=*/true);
    scheduler->subscribePrefillCapacityChanges();
    auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();
    // Leave a usable data page and the pool's reserved page.
    auto held = pool->malloc(pool->freeBlocksNum() - 2);
    ASSERT_TRUE(held && !held->empty());
    pool->incRef(*held);
    auto release_held = c10::make_scope_exit([&] {
        if (!held->empty()) {
            pool->decRef(*held);
        }
    });
    auto large        = createStream({31, 32, 33});
    auto small        = createStream({41}, false, false, 1);
    ASSERT_TRUE(scheduler->enqueue(large).ok());
    ASSERT_TRUE(scheduler->enqueue(small).ok());
    RunningPrefillWorkers workers(*scheduler);

    ASSERT_TRUE(workers.waitForCandidate());
    auto batch = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch);
    EXPECT_EQ(batch->streams, (std::list<GenerateStreamPtr>{small}));
    EXPECT_EQ(large->curBlocksNum(), 0);
    small->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*batch));

    pool->decRef(*held);
    held->clear();
    scheduler->notifyPrefillCapacityChanged();
    ASSERT_TRUE(workers.waitForCandidate());
    batch = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch);
    EXPECT_EQ(batch->streams, (std::list<GenerateStreamPtr>{large}));
    large->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*batch));
}

TEST_F(FIFOSchedulerAsyncCacheTest, PipelineOversizedSingletonUsesLoadTokenBudgetAlone) {
    auto scheduler = createScheduler(4, 0, 0, true, /*max_batch_tokens_size=*/4);
    auto first     = createStream({1, 2, 3, 4, 5}, /*reuse_cache=*/true);
    auto next      = createStream({6, 7, 8});
    auto context   = makeControlledAllocatorContext();
    installReadinessAllocator(
        [context, first](const MallocInfo& info) { return info.request_id == first->streamId() ? context : nullptr; });
    ASSERT_TRUE(scheduler->enqueue(first).ok());
    ASSERT_TRUE(scheduler->enqueue(next).ok());
    RunningPrefillWorkers workers(*scheduler);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (first->getStatus() == StreamState::WAITING && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(first->getStatus(), StreamState::LOADING_CACHE);
    {
        std::lock_guard<std::mutex> lock(scheduler->lock_);
        EXPECT_EQ(scheduler->prefill_load_reserved_tokens_, 5);
        EXPECT_EQ(scheduler->waiting_streams_, (std::list<GenerateStreamPtr>{next}));
    }
    ASSERT_TRUE(context->completeTransfers(1, true));
    for (const auto& expected : {first, next}) {
        ASSERT_TRUE(workers.waitForCandidate());
        auto batch = scheduler->claimQueuedPrefill();
        ASSERT_TRUE(batch);
        EXPECT_EQ(batch->streams, (std::list<GenerateStreamPtr>{expected}));
        expected->reportEvent(StreamEvents::GenerateDone);
        scheduler->completeQueuedPrefill(std::move(*batch));
    }
    std::lock_guard<std::mutex> lock(scheduler->lock_);
    EXPECT_EQ(scheduler->prefill_load_reserved_tokens_, 0);
    EXPECT_TRUE(scheduler->prefill_load_token_charges_.empty());
}

TEST_F(FIFOSchedulerAsyncCacheTest, PipelineContinuationPreservesPageForNextLocalStep) {
    auto scheduler = createScheduler(
        /*max_generate_batch_size=*/1, /*max_inited_kv_cache_streams=*/2, 0, /*prefill_async_scheduling=*/true);
    auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();
    auto held = pool->malloc(pool->freeBlocksNum() - 3);
    ASSERT_TRUE(held && !held->empty());
    pool->incRef(*held);
    auto release_held = c10::make_scope_exit([&] { pool->decRef(*held); });

    auto local = createStream({31}, false, false, 4, {}, RoleType::PREFILL);
    auto later = createStream({41}, false, false, 1, {}, RoleType::PREFILL);
    ASSERT_TRUE(scheduler->enqueue(local).ok());
    ASSERT_TRUE(scheduler->enqueue(later).ok());
    RunningPrefillWorkers workers(*scheduler);

    ASSERT_TRUE(workers.waitForCandidate());
    auto batch = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch);
    EXPECT_TRUE(batch->serial);
    EXPECT_EQ(batch->streams, (std::list<GenerateStreamPtr>{local}));
    EXPECT_FALSE(later->hasEvent(StreamEvents::CanRun));

    local->setIsContextStream(false);
    local->setSeqLength(3);
    scheduler->completeQueuedPrefill(std::move(*batch));
    ASSERT_TRUE(workers.waitForCandidate());
    batch = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch);
    EXPECT_EQ(batch->streams, (std::list<GenerateStreamPtr>{local}));
    EXPECT_FALSE(local->hasError());
    EXPECT_GE(local->curBlocksNum(), 2);
    EXPECT_FALSE(later->hasEvent(StreamEvents::CanRun));
    local->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*batch));
    ASSERT_TRUE(workers.waitForCandidate());
    batch = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch);
    EXPECT_EQ(batch->streams, (std::list<GenerateStreamPtr>{later}));
    later->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*batch));
}

TEST_F(FIFOSchedulerAsyncCacheTest, PipelineLoadBudgetLetsOneFittingRequestPassTheBlockedHead) {
    auto scheduler = createScheduler(4, 0, 0, true, /*max_batch_tokens_size=*/10);
    auto pending   = createStream({1, 2, 3, 4, 5, 6});
    auto head      = createStream({7, 8, 9, 10, 11});
    auto fitting   = createStream({12, 13});
    auto later     = createStream({14, 15});
    ASSERT_TRUE(scheduler->enqueue(pending).ok());
    scheduler->dispatchPrefillLoads();
    ASSERT_TRUE(scheduler->enqueue(head).ok());
    ASSERT_TRUE(scheduler->enqueue(fitting).ok());
    ASSERT_TRUE(scheduler->enqueue(later).ok());
    scheduler->dispatchPrefillLoads();
    EXPECT_EQ(scheduler->prefill_load_jobs_, (std::list<GenerateStreamPtr>{pending, fitting}));
    EXPECT_EQ(scheduler->prefill_load_reserved_tokens_, 8);

    scheduler->dispatchPrefillLoads();
    EXPECT_EQ(scheduler->waiting_streams_, (std::list<GenerateStreamPtr>{head, later}));
    EXPECT_EQ(scheduler->prefill_load_reserved_tokens_, 8);
    RunningPrefillWorkers workers(*scheduler);
}

class FIFOSchedulerLoadBudgetTest: public FIFOSchedulerAsyncCacheTest {
protected:
    void SetUp() override {
        EngineBaseTest::SetUp();
    }
};

TEST_F(FIFOSchedulerLoadBudgetTest, ChunkedLoadBudgetCountsPendingLoadsAndUncomputedReadyQueries) {
    auto scheduler                 = createScheduler(4, 0, 0, true);
    scheduler->prefill_chunk_size_ = 4;
    auto ready   = createStream({1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto loading = createStream({10, 11, 12, 13});
    auto head    = createStream({14, 15});
    auto fitting = createStream({16});
    ready->setReuseLength(6);
    ready->setChunkSize(2);
    ready->enableWarmupChunkWindow();
    scheduler->cache_ready_streams_.push_back(ready);

    scheduler->waiting_streams_ = {loading, head, fitting};
    scheduler->dispatchPrefillLoads();
    // Three remaining ready queries plus five reserved by the two loads.
    EXPECT_EQ(scheduler->prefill_load_jobs_, (std::list<GenerateStreamPtr>{loading, fitting}));
    EXPECT_EQ(scheduler->prefill_load_reserved_tokens_, 5u);
    EXPECT_EQ(scheduler->waiting_streams_, (std::list<GenerateStreamPtr>{head}));

    scheduler->dispatchPrefillLoads();
    EXPECT_EQ(scheduler->waiting_streams_, (std::list<GenerateStreamPtr>{head}));

    scheduler->cache_ready_streams_.pop_front();
    scheduler->dispatchPrefillLoads();
    EXPECT_TRUE(scheduler->waiting_streams_.empty());
    EXPECT_EQ(scheduler->prefill_load_jobs_, (std::list<GenerateStreamPtr>{loading, fitting, head}));
}

TEST_F(FIFOSchedulerLoadBudgetTest, ChunkedLoadBudgetAllowsOneOversizedRequestWhenEmpty) {
    auto scheduler                 = createScheduler(4, 0, 0, true);
    scheduler->prefill_chunk_size_ = 4;
    auto oversized = createStream({1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto next      = createStream({10});

    scheduler->waiting_streams_ = {oversized, next};
    scheduler->dispatchPrefillLoads();
    EXPECT_EQ(scheduler->prefill_load_jobs_, (std::list<GenerateStreamPtr>{oversized}));
    EXPECT_EQ(scheduler->waiting_streams_, (std::list<GenerateStreamPtr>{next}));
}

TEST_F(FIFOSchedulerAsyncCacheTest, PipelinePendingGroupReservesCreditBeforePageMaterialization) {
    auto scheduler = createScheduler(2, /*max_inited_kv_cache_streams=*/1, 0, true);
    auto group     = createStream({1, 2, 3}, /*reuse_cache=*/true);
    auto ordinary  = createStream({4, 5, 6});
    auto context   = makeControlledAllocatorContext();
    installReadinessAllocator([](const MallocInfo&) { return nullptr; });
    EXPECT_CALL(*mock_allocator_, initMallocForCommonLen(testing::_))
        .WillOnce(testing::Return(MallocResult{true, 0, 0, context}));
    // This controlled context emulates an accepted initialization with no materialized pages.
    EXPECT_CALL(*mock_allocator_, incrMalloc(testing::_)).WillOnce(testing::Return(MallocResult{true, 0, 0}));
    ASSERT_EQ(scheduler->enqueueGroup({group}).first, std::vector<bool>({true}));
    scheduler->evaluateWaitingGroupQueue();
    ASSERT_EQ(group->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_EQ(group->curBlocksNum(), 0);
    EXPECT_EQ(scheduler->countInitedKVCacheStreams(), 1);
    ASSERT_TRUE(scheduler->enqueue(ordinary).ok());
    scheduler->dispatchPrefillLoads();
    EXPECT_TRUE(scheduler->prefill_load_jobs_.empty());
    EXPECT_EQ(scheduler->waiting_streams_, (std::list<GenerateStreamPtr>{ordinary}));
    EXPECT_TRUE(context->completeTransfers(1, true));
    EXPECT_TRUE(scheduler->stop().ok());
    EXPECT_TRUE(scheduler->finalizeStop().ok());
}

TEST_F(FIFOSchedulerAsyncCacheTest, PipelineSerialContinuationCompletesWithoutOtherArrivals) {
    auto scheduler = createScheduler(1, 0, 0, true);
    auto stream    = createStream({31}, false, false, 4, {}, RoleType::PREFILL);
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    RunningPrefillWorkers workers(*scheduler);

    for (int step = 0; step < 3; ++step) {
        ASSERT_TRUE(workers.waitForCandidate());
        auto batch = scheduler->claimQueuedPrefill();
        ASSERT_TRUE(batch);
        EXPECT_EQ(batch->streams, (std::list<GenerateStreamPtr>{stream}));
        EXPECT_TRUE(batch->serial);
        EXPECT_EQ(batch->leased, step == 0);
        stream->setIsContextStream(false);
        stream->setSeqLength(2 + step);
        if (step == 2) {
            stream->reportEvent(StreamEvents::GenerateDone);
        }
        scheduler->completeQueuedPrefill(std::move(*batch));
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!stream->isFinished() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(stream->isFinished());
}

TEST_F(FIFOSchedulerAsyncCacheTest, PipelineRetiresCancelledWaitersWhileLoadBudgetIsExhausted) {
    auto scheduler = createScheduler(
        /*max_generate_batch_size=*/1, /*max_inited_kv_cache_streams=*/1, 0, /*prefill_async_scheduling=*/true);
    auto reserved = createStream();
    ASSERT_TRUE(scheduler->enqueue(reserved).ok());
    scheduler->dispatchPrefillLoads();
    ASSERT_EQ(scheduler->prefill_load_reserved_, 1);

    auto waiting = createStream({4, 5, 6});
    auto grouped = createStream({7, 8, 9});
    ASSERT_TRUE(scheduler->enqueue(waiting).ok());
    ASSERT_EQ(scheduler->enqueueGroup({grouped}).first, std::vector<bool>({true}));
    waiting->reportError(ErrorCode::CANCELLED, "cancelled ordinary waiter");
    grouped->reportError(ErrorCode::CANCELLED, "cancelled group waiter");

    auto       worker   = std::thread([&] { scheduler->runPrefillScheduling(std::chrono::milliseconds(10)); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while ((waiting->getStatus() != StreamState::FINISHED || grouped->getStatus() != StreamState::FINISHED)
           && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(scheduler->stop().ok());
    worker.join();
    EXPECT_EQ(waiting->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(grouped->getStatus(), StreamState::FINISHED);
    EXPECT_TRUE(scheduler->waiting_streams_.empty());
    EXPECT_TRUE(scheduler->waiting_group_queue_.empty());
    EXPECT_EQ(scheduler->prefill_load_jobs_.size(), 1);
    EXPECT_TRUE(scheduler->finalizeStop().ok());
}

TEST_F(FIFOSchedulerAsyncCacheTest, PipelineCacheStallRequiresAnExecutorWaitingForWork) {
    auto scheduler = createScheduler(/*max_generate_batch_size=*/2, 0, 0, /*prefill_async_scheduling=*/true);
    auto loading   = createStream();
    {
        scheduler->prefill_load_reserved_ = 2;
        scheduler->prefill_loading_cache_streams_.insert(loading);
        RtpLLMSchedulerMetricsCollector collector;
        scheduler->fillExtraMetrics(collector);
        EXPECT_EQ(collector.loading_cache_stream_size, 1);
        EXPECT_EQ(collector.wait_stream_size, 1);

        scheduler->updateCacheExposedWait(/*pipeline=*/true);
        EXPECT_FALSE(scheduler->cache_exposed_wait_start_);
        scheduler->prefill_executor_waiting_ = true;
        scheduler->updateCacheExposedWait(/*pipeline=*/true);
        const auto start = scheduler->cache_exposed_wait_start_;
        ASSERT_TRUE(start);
        scheduler->updateCacheExposedWait(/*pipeline=*/true);
        EXPECT_EQ(scheduler->cache_exposed_wait_start_, start);

        scheduler->prefill_queue_.emplace_back();
        scheduler->updateCacheExposedWait(/*pipeline=*/true);
        EXPECT_FALSE(scheduler->cache_exposed_wait_start_);
        scheduler->prefill_queue_.clear();
        scheduler->prefill_loading_cache_streams_.clear();
        scheduler->updateCacheExposedWait(/*pipeline=*/true);
        EXPECT_FALSE(scheduler->cache_exposed_wait_start_);
    }
}

TEST_F(FIFOSchedulerAsyncCacheTest, testScheduleNew_NoReuseCache_DirectlyRunning) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2, 3}, /*reuse_cache=*/false);

    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    auto result = scheduler->schedule();

    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result.value().streams.size(), 1);
    EXPECT_EQ(result.value().streams.front(), stream);
    EXPECT_EQ(scheduler->loading_cache_streams_.size(), 0);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
    EXPECT_EQ(scheduler->runningStreamsSize(), 1);
    EXPECT_FALSE(scheduler->cache_exposed_wait_start_.has_value());
}

TEST_F(FIFOSchedulerAsyncCacheTest, testScheduleNew_WithAllocatorReadiness_EntersLoadingCache) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2, 3}, /*reuse_cache=*/true);
    auto context   = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    installReadinessAllocator([context](const MallocInfo&) { return context; });

    auto result = scheduler->schedule();

    ASSERT_TRUE(result.ok());
    EXPECT_TRUE(result.value().streams.empty());
    EXPECT_EQ(stream->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_EQ(stream->streamCacheResource().allocator_load_context_, context);
    EXPECT_EQ(scheduler->loading_cache_streams_.size(), 1);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
    EXPECT_EQ(scheduler->runningStreamsSize(), 0);
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillCacheCompletionReturnsWithinBoundedPoll) {
    autil::EnvGuard poll_interval("RTP_LLM_SCHEDULER_POLL_INTERVAL_MS", "1000");
    auto            scheduler = createScheduler(8, 0, 0, true);
    auto            stream    = createStream({1, 2, 3}, /*reuse_cache=*/true);
    auto            context   = makeControlledAllocatorContext();
    installReadinessAllocator([context](const MallocInfo&) { return context; });
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    ASSERT_TRUE(scheduler->schedule()->streams.empty());
    ASSERT_EQ(stream->getStatus(), StreamState::LOADING_CACHE);

    std::atomic<bool> give_up = false;
    auto              next    = std::async(std::launch::async, [&] {
        while (true) {
            auto batch = scheduler->schedule();
            if (!batch.ok() || !batch->streams.empty() || give_up.load()) {
                return batch;
            }
        }
    });
    EXPECT_EQ(next.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    bool completed        = false;
    bool callback_pending = false;
    {
        std::lock_guard<std::mutex> lock(scheduler->lock_);
        completed        = context->completeTransfers(1, true);
        callback_pending = scheduler->scheduler_load_wakeup_requested_.load(std::memory_order_acquire);
    }
    if (!completed) {
        give_up.store(true);
        scheduler->stop();
        FAIL() << "allocator completion failed";
    }
    EXPECT_TRUE(callback_pending);
    const auto status = next.wait_for(std::chrono::milliseconds(200));
    if (status != std::future_status::ready) {
        give_up.store(true);
        scheduler->stop();
    }
    ASSERT_EQ(status, std::future_status::ready);
    auto batch = next.get();
    ASSERT_TRUE(batch.ok());
    ASSERT_EQ(batch->streams.size(), 1);
    EXPECT_EQ(batch->streams.front(), stream);
    EXPECT_EQ(stream->getStatus(), StreamState::RUNNING);
    EXPECT_TRUE(scheduler->stop().ok());
    EXPECT_TRUE(scheduler->finalizeStop().ok());
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillGroupCacheCompletionReturnsWithinBoundedPoll) {
    autil::EnvGuard poll_interval("RTP_LLM_SCHEDULER_POLL_INTERVAL_MS", "1000");
    auto            scheduler      = createScheduler(8, 0, 0, true);
    auto            direct_stream  = createStream({1, 2}, /*reuse_cache=*/false);
    auto            loading_stream = createStream({3, 4}, /*reuse_cache=*/true);
    auto            context        = makeControlledAllocatorContext();
    installReadinessAllocator([context, loading_stream](const MallocInfo& info) {
        return info.request_id == loading_stream->streamId() ? context : nullptr;
    });
    ASSERT_EQ(scheduler->enqueueGroup({direct_stream, loading_stream}).first, std::vector<bool>({true, true}));
    ASSERT_TRUE(scheduler->schedule()->streams.empty());
    ASSERT_EQ(loading_stream->getStatus(), StreamState::LOADING_CACHE);

    std::atomic<bool> give_up = false;
    auto              next    = std::async(std::launch::async, [&] {
        while (true) {
            auto batch = scheduler->schedule();
            if (!batch.ok() || !batch->streams.empty() || give_up.load()) {
                return batch;
            }
        }
    });
    EXPECT_EQ(next.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    bool completed        = false;
    bool callback_pending = false;
    {
        std::lock_guard<std::mutex> lock(scheduler->lock_);
        completed        = context->completeTransfers(1, true);
        callback_pending = scheduler->scheduler_load_wakeup_requested_.load(std::memory_order_acquire);
    }
    if (!completed) {
        give_up.store(true);
        scheduler->stop();
        FAIL() << "allocator completion failed";
    }
    EXPECT_TRUE(callback_pending);
    const auto status = next.wait_for(std::chrono::milliseconds(200));
    if (status != std::future_status::ready) {
        give_up.store(true);
        scheduler->stop();
    }
    ASSERT_EQ(status, std::future_status::ready);
    auto batch = next.get();
    ASSERT_TRUE(batch.ok());
    ASSERT_EQ(batch->streams.size(), 2);
    EXPECT_EQ(direct_stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(loading_stream->getStatus(), StreamState::RUNNING);
    EXPECT_TRUE(scheduler->stop().ok());
    EXPECT_TRUE(scheduler->finalizeStop().ok());
}

TEST_F(FIFOSchedulerAsyncCacheTest, testEvaluateLoadingCache_AllocatorSuccess_MovesToRunning) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2, 3}, /*reuse_cache=*/true);
    auto context   = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    installReadinessAllocator([context](const MallocInfo&) { return context; });

    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(stream->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_TRUE(scheduler->cache_exposed_wait_start_.has_value());
    const auto wait_start = scheduler->cache_exposed_wait_start_;
    auto       pending    = scheduler->schedule();
    ASSERT_TRUE(pending.ok());
    EXPECT_TRUE(pending.value().streams.empty());
    EXPECT_EQ(scheduler->cache_exposed_wait_start_, wait_start);
    EXPECT_TRUE(context->completeTransfers(1, true));

    auto second = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    ASSERT_EQ(second.value().streams.size(), 1);
    EXPECT_EQ(second.value().streams.front(), stream);
    EXPECT_EQ(stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(stream->streamCacheResource().allocator_load_context_, nullptr);
    EXPECT_EQ(scheduler->loading_cache_streams_.size(), 0);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
    EXPECT_EQ(scheduler->runningStreamsSize(), 1);
    EXPECT_FALSE(stream->hasError());
    EXPECT_FALSE(scheduler->cache_exposed_wait_start_.has_value());
}

TEST_F(FIFOSchedulerAsyncCacheTest, testEvaluateLoadingCache_AllocatorFailure_Evicted) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2, 3}, /*reuse_cache=*/true);
    auto context   = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    installReadinessAllocator([context](const MallocInfo&) { return context; });

    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_GT(stream->curBlocksNum(), 0);
    EXPECT_TRUE(context->completeTransfers(1, false));

    auto second = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    EXPECT_TRUE(second.value().streams.empty());
    EXPECT_TRUE(stream->isFinished());
    EXPECT_TRUE(stream->hasError());
    EXPECT_TRUE(stream->streamCacheResource().isResourceReleased());
    EXPECT_EQ(stream->curBlocksNum(), 0);
    EXPECT_EQ(stream->streamCacheResource().allocator_load_context_, nullptr);
    EXPECT_EQ(scheduler->loading_cache_streams_.size(), 0);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
    EXPECT_EQ(scheduler->runningStreamsSize(), 0);
    EXPECT_EQ(insert_calls_, 0);
    EXPECT_EQ(free_calls_, 1);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testEvaluateLoadingCache_PrefillAllocatorFailure_MovesToRunning) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2, 3},
                               /*reuse_cache=*/true,
                               /*enable_memory_cache=*/false,
                               /*max_new_tokens=*/1,
                               /*variable_num_beams=*/{},
                               RoleType::PREFILL);
    auto context   = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    installReadinessAllocator([context](const MallocInfo&) { return context; });

    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(stream->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_TRUE(context->completeTransfers(1, false));

    auto second = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    ASSERT_EQ(second.value().streams.size(), 1);
    EXPECT_EQ(second.value().streams.front(), stream);
    EXPECT_EQ(stream->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(stream->hasError());
    EXPECT_FALSE(stream->streamCacheResource().isResourceReleased());
    EXPECT_GT(stream->curBlocksNum(), 0);
    EXPECT_EQ(stream->streamCacheResource().allocator_load_context_, nullptr);
    EXPECT_EQ(scheduler->loading_cache_streams_.size(), 0);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
    EXPECT_EQ(scheduler->runningStreamsSize(), 1);
    EXPECT_EQ(free_calls_, 0);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testPendingAllocatorLoads_RespectAdmissionBatchLimit) {
    auto scheduler = createScheduler(/*max_generate_batch_size=*/2);
    auto stream1   = createStream({1}, /*reuse_cache=*/true);
    auto stream2   = createStream({2}, /*reuse_cache=*/true);
    auto stream3   = createStream({3}, /*reuse_cache=*/true);
    auto context1  = makeControlledAllocatorContext();
    auto context2  = makeControlledAllocatorContext();
    auto context3  = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(stream1).ok());
    ASSERT_TRUE(scheduler->enqueue(stream2).ok());
    ASSERT_TRUE(scheduler->enqueue(stream3).ok());
    const std::unordered_map<int64_t, std::shared_ptr<AsyncContext>> contexts{
        {stream1->streamId(), context1}, {stream2->streamId(), context2}, {stream3->streamId(), context3}};
    installReadinessAllocator([contexts](const MallocInfo& info) { return contexts.at(info.request_id); });

    auto result = scheduler->schedule();

    ASSERT_TRUE(result.ok());
    EXPECT_TRUE(result.value().streams.empty());
    EXPECT_EQ(scheduler->loading_cache_streams_.size(), 2);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 1);
    EXPECT_EQ(scheduler->runningStreamsSize(), 0);
    EXPECT_EQ(stream1->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_EQ(stream2->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_EQ(stream3->getStatus(), StreamState::WAITING);
    EXPECT_EQ(initial_malloc_calls_, 2);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testScheduleNew_ReturningFromLoadingCache_SkipsDuplicateInitialReadiness) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2, 3}, /*reuse_cache=*/true);
    auto context   = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    installReadinessAllocator([context](const MallocInfo&) { return context; });

    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(stream->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_EQ(initial_malloc_calls_, 1);
    EXPECT_TRUE(context->completeTransfers(1, true));

    auto second = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    ASSERT_EQ(second.value().streams.size(), 1);
    EXPECT_EQ(second.value().streams.front(), stream);
    EXPECT_EQ(stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(initial_malloc_calls_, 1);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testLoadingCacheStreams_IncludedInEmptyAndOnflight) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2, 3}, /*reuse_cache=*/true);
    auto context   = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    installReadinessAllocator([context](const MallocInfo&) { return context; });

    auto result = scheduler->schedule();

    ASSERT_TRUE(result.ok());
    ASSERT_EQ(scheduler->loading_cache_streams_.size(), 1);
    EXPECT_FALSE(scheduler->empty());
    EXPECT_EQ(scheduler->onflightStreams(), 1);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
    EXPECT_EQ(scheduler->runningStreamsSize(), 0);
    EXPECT_EQ(stream->streamCacheResource().allocator_load_context_, context);
    EXPECT_FALSE(context->done());
}

TEST_F(FIFOSchedulerAsyncCacheTest, testWaitPredicate_DoesNotSpinForLoadingCacheStreams) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2, 3}, /*reuse_cache=*/true);
    auto context   = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    installReadinessAllocator([context](const MallocInfo&) { return context; });

    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(stream->getStatus(), StreamState::LOADING_CACHE);

    // Consume the admission-triggered round while the allocator context remains pending.
    auto second = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    ASSERT_EQ(stream->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_FALSE(scheduler->waitPredicate());
}

TEST_F(FIFOSchedulerAsyncCacheTest, testRetryableKVShortageDoesNotSpinAndIsPolled) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2, 3},
                               /*reuse_cache=*/true,
                               /*enable_memory_cache=*/false,
                               /*max_new_tokens=*/1,
                               /*variable_num_beams=*/{},
                               RoleType::PREFILL);
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    installRetryableAllocator();

    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    EXPECT_TRUE(first.value().streams.empty());
    EXPECT_EQ(stream->getStatus(), StreamState::WAITING);
    EXPECT_EQ(initial_malloc_calls_, 1u);
    EXPECT_FALSE(scheduler->waitPredicate());

    std::promise<absl::StatusOr<ScheduleOutput>> promise;
    auto                                         future = promise.get_future();
    std::thread                                  schedule_thread([&] { promise.set_value(scheduler->schedule()); });

    EXPECT_EQ(future.wait_for(std::chrono::milliseconds(2)), std::future_status::timeout);
    const auto wait_status = future.wait_for(std::chrono::milliseconds(250));
    if (wait_status != std::future_status::ready) {
        EXPECT_TRUE(scheduler->stop().ok());
    }
    schedule_thread.join();

    ASSERT_EQ(wait_status, std::future_status::ready);
    auto second = future.get();
    ASSERT_TRUE(second.ok());
    EXPECT_TRUE(second.value().streams.empty());
    EXPECT_EQ(stream->getStatus(), StreamState::WAITING);
    EXPECT_EQ(initial_malloc_calls_, 2u);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testEvictDoneStreams_HandlesExternalError) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2, 3});

    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(first.value().streams.size(), 1);

    stream->reportError(ErrorCode::CANCELLED, "cancelled by RPC");
    auto second = scheduler->schedule();

    ASSERT_TRUE(second.ok());
    EXPECT_TRUE(second.value().streams.empty());
    EXPECT_TRUE(stream->isFinished());
    EXPECT_EQ(scheduler->runningStreamsSize(), 0);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testMixedAllocatorReadinessAndDirectStreams) {
    auto scheduler      = createScheduler();
    auto loading_stream = createStream({1, 2}, /*reuse_cache=*/true);
    auto direct_stream  = createStream({3, 4}, /*reuse_cache=*/false);
    auto context        = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(loading_stream).ok());
    ASSERT_TRUE(scheduler->enqueue(direct_stream).ok());
    installReadinessAllocator([context, loading_stream](const MallocInfo& info) -> std::shared_ptr<AsyncContext> {
        return info.request_id == loading_stream->streamId() ? context : nullptr;
    });

    auto result = scheduler->schedule();

    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result.value().streams.size(), 1);
    EXPECT_EQ(result.value().streams.front(), direct_stream);
    EXPECT_EQ(loading_stream->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_EQ(direct_stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(scheduler->loading_cache_streams_.size(), 1);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
    EXPECT_EQ(scheduler->runningStreamsSize(), 1);
    EXPECT_EQ(scheduler->onflightStreams(), 2);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testEvaluateLoadingCache_AllocatorPending_StaysInQueue) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2, 3}, /*reuse_cache=*/true);
    auto context   = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    installReadinessAllocator([context](const MallocInfo&) { return context; });

    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(stream->getStatus(), StreamState::LOADING_CACHE);
    auto second = scheduler->schedule();

    ASSERT_TRUE(second.ok());
    EXPECT_TRUE(second.value().streams.empty());
    EXPECT_EQ(stream->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_EQ(stream->streamCacheResource().allocator_load_context_, context);
    EXPECT_EQ(scheduler->loading_cache_streams_.size(), 1);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
    EXPECT_EQ(scheduler->runningStreamsSize(), 0);
    EXPECT_FALSE(stream->hasError());
    EXPECT_EQ(free_calls_, 0);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testCacheReadyPrecedesWaiting) {
    auto scheduler        = createScheduler(1);
    auto earlier_waiter   = createStream({1, 2}, false);
    auto completed_stream = createStream({3, 4}, true);
    auto context          = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(earlier_waiter).ok());
    ASSERT_TRUE(scheduler->enqueue(completed_stream).ok());
    installReadinessAllocator([context, completed_stream](const MallocInfo& info) {
        return info.request_id == completed_stream->streamId() ? context : nullptr;
    });
    EXPECT_CALL(*mock_allocator_, initMallocForCommonLen(testing::_))
        .WillOnce(testing::Invoke([this, earlier_waiter](const MallocInfo& info) {
            EXPECT_EQ(info.request_id, earlier_waiter->streamId());
            ++initial_malloc_calls_;
            return MallocResult{false, 0, 0, MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED};
        }))
        .WillRepeatedly(testing::DoDefault());

    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_TRUE(first->streams.empty());
    ASSERT_EQ(earlier_waiter->getStatus(), StreamState::WAITING);
    ASSERT_EQ(completed_stream->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_TRUE(context->completeTransfers(1, true));

    auto second = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    ASSERT_EQ(second.value().streams.size(), 1);
    EXPECT_EQ(second.value().streams.front(), completed_stream);
    EXPECT_EQ(completed_stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(earlier_waiter->getStatus(), StreamState::WAITING);
    EXPECT_TRUE(scheduler->cache_ready_streams_.empty());
    EXPECT_EQ(scheduler->waitingStreamsSize(), 1);
    EXPECT_EQ(initial_malloc_calls_, 2);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testLoadingGroupDoesNotBlockOrdinaryWaitingStreams) {
    auto scheduler      = createScheduler();
    auto direct_stream  = createStream({1, 2}, /*reuse_cache=*/false);
    auto loading_stream = createStream({3, 4}, /*reuse_cache=*/true);
    auto waiting_stream = createStream({5, 6}, /*reuse_cache=*/false);
    auto context        = makeControlledAllocatorContext();

    auto [enqueue_successes, streams] = scheduler->enqueueGroup({direct_stream, loading_stream});
    ASSERT_EQ(enqueue_successes, std::vector<bool>({true, true}));
    ASSERT_EQ(streams.size(), 2);
    installReadinessAllocator([context, loading_stream](const MallocInfo& info) {
        return info.request_id == loading_stream->streamId() ? context : nullptr;
    });

    auto group_result = scheduler->schedule();
    ASSERT_TRUE(group_result.ok());
    EXPECT_TRUE(group_result.value().streams.empty());
    EXPECT_TRUE(scheduler->cache_exposed_wait_start_.has_value());
    EXPECT_EQ(direct_stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(loading_stream->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_EQ(scheduler->loading_cache_group_queue_.size(), 1);
    EXPECT_EQ(scheduler->loading_cache_group_queue_.front().size(), 2);

    ASSERT_TRUE(scheduler->enqueue(waiting_stream).ok());
    auto waiting_result = scheduler->schedule();
    ASSERT_TRUE(waiting_result.ok());
    ASSERT_EQ(waiting_result.value().streams.size(), 1);
    EXPECT_EQ(waiting_stream->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(scheduler->cache_exposed_wait_start_.has_value());
    ASSERT_EQ(scheduler->loading_cache_group_queue_.size(), 1);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testOrdinaryCacheLoadDoesNotStarveWaitingGroup) {
    auto scheduler      = createScheduler();
    auto loading_stream = createStream({1, 2}, /*reuse_cache=*/true);
    auto context        = makeControlledAllocatorContext();

    ASSERT_TRUE(scheduler->enqueue(loading_stream).ok());
    installReadinessAllocator([context, loading_stream](const MallocInfo& info) {
        return info.request_id == loading_stream->streamId() ? context : nullptr;
    });
    ASSERT_TRUE(scheduler->schedule().ok());
    ASSERT_EQ(scheduler->loading_cache_streams_.size(), 1);

    auto group_stream_1 = createStream({3, 4}, /*reuse_cache=*/false);
    auto group_stream_2 = createStream({5, 6}, /*reuse_cache=*/false);
    ASSERT_EQ(scheduler->enqueueGroup({group_stream_1, group_stream_2}).first, std::vector<bool>({true, true}));

    ASSERT_TRUE(context->completeTransfers(1, true));
    auto result = scheduler->schedule();
    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result.value().streams.size(), 1);
    EXPECT_EQ(result.value().streams.front(), loading_stream);
    EXPECT_EQ(scheduler->waiting_group_queue_.size(), 1);
    EXPECT_TRUE(scheduler->loading_cache_group_queue_.empty());
    EXPECT_EQ(group_stream_1->getStatus(), StreamState::WAITING);
    EXPECT_EQ(group_stream_2->getStatus(), StreamState::WAITING);
    EXPECT_EQ(loading_stream->getStatus(), StreamState::RUNNING);

    loading_stream->reportEvent(StreamEvents::GenerateDone);
    auto group_result = scheduler->schedule();
    ASSERT_TRUE(group_result.ok());
    ASSERT_EQ(group_result.value().streams.size(), 2);
    EXPECT_EQ(group_stream_1->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(group_stream_2->getStatus(), StreamState::RUNNING);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testPreparedGroupFinishesLoadingInOneRound) {
    auto scheduler      = createScheduler();
    auto direct_stream  = createStream({1, 2}, /*reuse_cache=*/false);
    auto loading_stream = createStream({3, 4}, /*reuse_cache=*/true);
    auto waiting_stream = createStream({5, 6}, /*reuse_cache=*/false);
    auto context        = makeControlledAllocatorContext();
    ASSERT_TRUE(context->completeTransfers(1, true));

    ASSERT_EQ(scheduler->enqueueGroup({direct_stream, loading_stream}).first, std::vector<bool>({true, true}));
    installReadinessAllocator([context, loading_stream](const MallocInfo& info) {
        return info.request_id == loading_stream->streamId() ? context : nullptr;
    });
    auto first_result = scheduler->schedule();
    ASSERT_TRUE(first_result.ok());
    EXPECT_TRUE(first_result.value().streams.empty());
    EXPECT_EQ(scheduler->loading_cache_group_queue_.size(), 1);

    ASSERT_TRUE(scheduler->enqueue(waiting_stream).ok());
    auto second_result = scheduler->schedule();
    ASSERT_TRUE(second_result.ok());
    EXPECT_EQ(second_result.value().streams.size(), 2);
    EXPECT_EQ(direct_stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(loading_stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(waiting_stream->getStatus(), StreamState::WAITING);
    EXPECT_TRUE(scheduler->loading_cache_group_queue_.empty());
    EXPECT_EQ(scheduler->waitingStreamsSize(), 1);

    direct_stream->reportEvent(StreamEvents::GenerateDone);
    loading_stream->reportEvent(StreamEvents::GenerateDone);
    auto third_result = scheduler->schedule();
    ASSERT_TRUE(third_result.ok());
    ASSERT_EQ(third_result.value().streams.size(), 1);
    EXPECT_EQ(waiting_stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testReadyLoadingGroupDrainsNormalLaneBeforeDispatch) {
    auto scheduler      = createScheduler();
    auto direct_stream  = createStream({1, 2}, /*reuse_cache=*/false);
    auto loading_stream = createStream({3, 4}, /*reuse_cache=*/true);
    auto normal_stream  = createStream({5, 6}, /*reuse_cache=*/false);
    auto normal_tail    = createStream({7, 8}, /*reuse_cache=*/false);
    auto context        = makeControlledAllocatorContext();

    ASSERT_EQ(scheduler->enqueueGroup({direct_stream, loading_stream}).first, std::vector<bool>({true, true}));
    installReadinessAllocator([context, loading_stream](const MallocInfo& info) {
        return info.request_id == loading_stream->streamId() ? context : nullptr;
    });
    ASSERT_TRUE(scheduler->schedule().ok());
    ASSERT_EQ(scheduler->loading_cache_group_queue_.size(), 1);

    ASSERT_TRUE(scheduler->enqueue(normal_stream).ok());
    auto normal_result = scheduler->schedule();
    ASSERT_TRUE(normal_result.ok());
    ASSERT_EQ(normal_result.value().streams.size(), 1);
    EXPECT_EQ(normal_stream->getStatus(), StreamState::RUNNING);

    ASSERT_TRUE(context->completeTransfers(1, true));
    ASSERT_TRUE(scheduler->enqueue(normal_tail).ok());
    auto drain_result = scheduler->schedule();
    ASSERT_TRUE(drain_result.ok());
    ASSERT_EQ(drain_result.value().streams.size(), 1);
    EXPECT_EQ(normal_tail->getStatus(), StreamState::WAITING);
    ASSERT_EQ(scheduler->loading_cache_group_queue_.size(), 1);

    normal_stream->reportEvent(StreamEvents::GenerateDone);
    auto group_result = scheduler->schedule();
    ASSERT_TRUE(group_result.ok());
    ASSERT_EQ(group_result.value().streams.size(), 2);
    EXPECT_EQ(direct_stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(loading_stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(normal_tail->getStatus(), StreamState::WAITING);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testOrdinaryCacheCompletionDoesNotMixIntoRunningGroup) {
    auto scheduler        = createScheduler();
    auto ordinary_loading = createStream({1, 2}, /*reuse_cache=*/true);
    auto context          = makeControlledAllocatorContext();

    ASSERT_TRUE(scheduler->enqueue(ordinary_loading).ok());
    installReadinessAllocator([context, ordinary_loading](const MallocInfo& info) {
        return info.request_id == ordinary_loading->streamId() ? context : nullptr;
    });
    ASSERT_TRUE(scheduler->schedule().ok());
    ASSERT_EQ(ordinary_loading->getStatus(), StreamState::LOADING_CACHE);

    auto group_stream_1 = createStream({3, 4}, /*reuse_cache=*/false);
    auto group_stream_2 = createStream({5, 6}, /*reuse_cache=*/false);
    ASSERT_EQ(scheduler->enqueueGroup({group_stream_1, group_stream_2}).first, std::vector<bool>({true, true}));
    auto group_result = scheduler->schedule();
    ASSERT_TRUE(group_result.ok());
    ASSERT_EQ(group_result.value().streams.size(), 2);

    ASSERT_TRUE(context->completeTransfers(1, true));
    auto isolated_result = scheduler->schedule();
    ASSERT_TRUE(isolated_result.ok());
    ASSERT_EQ(isolated_result.value().streams.size(), 2);
    // OFF preserves the original group boundary: an ordinary cache completion
    // is observed only after the running group finishes.
    EXPECT_EQ(ordinary_loading->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_EQ(scheduler->loading_cache_streams_.size(), 1);
    EXPECT_TRUE(scheduler->cache_ready_streams_.empty());

    group_stream_1->reportEvent(StreamEvents::GenerateDone);
    group_stream_2->reportEvent(StreamEvents::GenerateDone);
    auto ordinary_result = scheduler->schedule();
    ASSERT_TRUE(ordinary_result.ok());
    ASSERT_EQ(ordinary_result.value().streams.size(), 1);
    EXPECT_EQ(ordinary_loading->getStatus(), StreamState::RUNNING);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testOrdinaryLoadingReleasesInitedLimitBeforeWaitingGroup) {
    auto scheduler        = createScheduler(/*max_generate_batch_size=*/100, /*max_inited_kv_cache_streams=*/1);
    auto ordinary_loading = createStream({1, 2}, /*reuse_cache=*/true);
    auto context          = makeControlledAllocatorContext();

    ASSERT_TRUE(scheduler->enqueue(ordinary_loading).ok());
    installReadinessAllocator([context, ordinary_loading](const MallocInfo& info) {
        return info.request_id == ordinary_loading->streamId() ? context : nullptr;
    });
    ASSERT_TRUE(scheduler->schedule().ok());
    ASSERT_EQ(ordinary_loading->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_EQ(scheduler->countInitedKVCacheStreams(), 1);

    auto group_stream = createStream({3, 4}, /*reuse_cache=*/false);
    ASSERT_EQ(scheduler->enqueueGroup({group_stream}).first, std::vector<bool>({true}));

    ASSERT_TRUE(context->completeTransfers(1, true));
    auto ordinary_result = scheduler->schedule();
    ASSERT_TRUE(ordinary_result.ok());
    ASSERT_EQ(ordinary_result.value().streams.size(), 1);
    EXPECT_EQ(ordinary_loading->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(group_stream->getStatus(), StreamState::WAITING);

    ordinary_loading->reportEvent(StreamEvents::GenerateDone);
    auto group_result = scheduler->schedule();
    ASSERT_TRUE(group_result.ok());
    ASSERT_EQ(group_result.value().streams.size(), 1);
    EXPECT_EQ(group_stream->getStatus(), StreamState::RUNNING);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testGroupedSurvivorContinuesLoadingAfterPeerTimeout) {
    auto scheduler                              = createScheduler();
    auto direct_stream                          = createStream({1, 2}, /*reuse_cache=*/false);
    auto loading_stream                         = createStream({3, 4}, /*reuse_cache=*/true);
    auto context                                = makeControlledAllocatorContext();
    direct_stream->generateConfig()->timeout_ms = 1;
    direct_stream->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds());

    auto [enqueue_successes, streams] = scheduler->enqueueGroup({direct_stream, loading_stream});
    ASSERT_EQ(enqueue_successes, std::vector<bool>({true, true}));
    ASSERT_EQ(streams.size(), 2);
    installReadinessAllocator([context, loading_stream](const MallocInfo& info) {
        return info.request_id == loading_stream->streamId() ? context : nullptr;
    });

    auto first_result = scheduler->schedule();
    ASSERT_TRUE(first_result.ok());
    EXPECT_TRUE(first_result.value().streams.empty());
    ASSERT_EQ(direct_stream->getStatus(), StreamState::RUNNING);
    ASSERT_EQ(loading_stream->getStatus(), StreamState::LOADING_CACHE);

    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    auto second_result = scheduler->schedule();
    ASSERT_TRUE(second_result.ok());
    EXPECT_TRUE(second_result.value().streams.empty());
    ASSERT_EQ(direct_stream->getStatus(), StreamState::FINISHED);
    ASSERT_EQ(direct_stream->statusInfo().code(), ErrorCode::GENERATE_TIMEOUT);
    ASSERT_EQ(loading_stream->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_EQ(scheduler->loading_cache_group_queue_.size(), 1);
    ASSERT_EQ(scheduler->loading_cache_group_queue_.front().size(), 1);
    ASSERT_TRUE(scheduler->loading_cache_streams_.empty());
    ASSERT_EQ(scheduler->waitingStreamsSize(), 0);

    ASSERT_TRUE(context->completeTransfers(1, true));
    auto final_result = scheduler->schedule();
    ASSERT_TRUE(final_result.ok());
    ASSERT_EQ(final_result.value().streams.size(), 1);
    EXPECT_EQ(loading_stream->getStatus(), StreamState::RUNNING);
    EXPECT_TRUE(scheduler->loading_cache_group_queue_.empty());
}

TEST_F(FIFOSchedulerAsyncCacheTest, testLoadingGroupCompletionIsPolledWithoutExternalWakeup) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2}, /*reuse_cache=*/true);
    auto context   = makeControlledAllocatorContext();

    ASSERT_EQ(scheduler->enqueueGroup({stream}).first, std::vector<bool>({true}));
    installReadinessAllocator([context, stream](const MallocInfo& info) {
        return info.request_id == stream->streamId() ? context : nullptr;
    });
    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    EXPECT_TRUE(first.value().streams.empty());
    ASSERT_EQ(scheduler->loading_cache_group_queue_.size(), 1);
    EXPECT_TRUE(scheduler->loading_cache_streams_.empty());
    EXPECT_EQ(scheduler->runningStreamsSize(), 0);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
    EXPECT_FALSE(scheduler->waitPredicate());

    ASSERT_TRUE(context->completeTransfers(1, true));
    std::promise<absl::StatusOr<ScheduleOutput>> promise;
    auto                                         future = promise.get_future();
    std::thread                                  schedule_thread([&] { promise.set_value(scheduler->schedule()); });

    const auto wait_status = future.wait_for(std::chrono::milliseconds(250));
    if (wait_status != std::future_status::ready) {
        EXPECT_TRUE(scheduler->stop().ok());
    }
    schedule_thread.join();
    ASSERT_EQ(wait_status, std::future_status::ready);
    auto result = future.get();
    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result.value().streams.size(), 1);
    EXPECT_EQ(result.value().streams.front(), stream);
    EXPECT_EQ(stream->getStatus(), StreamState::RUNNING);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testPDFusionAllocatorLoadingLifecyclePromotesToDecode) {
    auto scheduler = createPDFusionRatioScheduler();
    auto stream    = createStream({1, 2, 3}, /*reuse_cache=*/true);
    auto context   = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    installReadinessAllocator([context](const MallocInfo&) { return context; });

    auto loading = scheduler->schedule();
    ASSERT_TRUE(loading.ok());
    ASSERT_TRUE(loading.value().streams.empty());
    ASSERT_EQ(stream->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_EQ(stream->streamCacheResource().allocator_load_context_, context);
    ASSERT_EQ(scheduler->loading_cache_streams_.size(), 1);
    ASSERT_EQ(scheduler->waitingStreamsSize(), 0);
    ASSERT_EQ(scheduler->pendingDecodeStreamsSize(), 0);
    ASSERT_EQ(initial_malloc_calls_, 1);

    EXPECT_TRUE(context->completeTransfers(1, true));
    auto prefill = scheduler->schedule();
    ASSERT_TRUE(prefill.ok());
    ASSERT_EQ(prefill.value().streams.size(), 1);
    ASSERT_EQ(prefill.value().streams.front(), stream);
    ASSERT_EQ(stream->getStatus(), StreamState::RUNNING);
    ASSERT_EQ(stream->streamCacheResource().allocator_load_context_, nullptr);
    ASSERT_EQ(scheduler->loading_cache_streams_.size(), 0);
    ASSERT_EQ(scheduler->waitingStreamsSize(), 0);
    ASSERT_EQ(scheduler->runningStreamsSize(), 0);
    ASSERT_EQ(scheduler->pendingDecodeStreamsSize(), 1);
    ASSERT_EQ(initial_malloc_calls_, 1);

    stream->setSeqLength(stream->seqLength() + 1);
    auto decode = scheduler->schedule();
    ASSERT_TRUE(decode.ok());
    ASSERT_EQ(decode.value().streams.size(), 1);
    ASSERT_EQ(decode.value().streams.front(), stream);
    ASSERT_EQ(scheduler->runningStreamsSize(), 1);
    ASSERT_EQ(scheduler->pendingDecodeStreamsSize(), 0);
    ASSERT_EQ(initial_malloc_calls_, 1);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testPDFusionPendingAllocatorLoadsCountTowardInflightLimit) {
    auto scheduler = createPDFusionRatioScheduler(/*max_generate_batch_size=*/2);
    auto stream1   = createStream({1}, /*reuse_cache=*/true);
    auto stream2   = createStream({2}, /*reuse_cache=*/true);
    auto stream3   = createStream({3}, /*reuse_cache=*/true);
    auto context1  = makeControlledAllocatorContext();
    auto context2  = makeControlledAllocatorContext();
    auto context3  = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(stream1).ok());
    ASSERT_TRUE(scheduler->enqueue(stream2).ok());
    ASSERT_TRUE(scheduler->enqueue(stream3).ok());
    const std::unordered_map<int64_t, std::shared_ptr<AsyncContext>> contexts{
        {stream1->streamId(), context1}, {stream2->streamId(), context2}, {stream3->streamId(), context3}};
    installReadinessAllocator([contexts](const MallocInfo& info) { return contexts.at(info.request_id); });

    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_TRUE(first.value().streams.empty());
    ASSERT_EQ(scheduler->loading_cache_streams_.size(), 2);
    ASSERT_EQ(scheduler->waitingStreamsSize(), 1);
    ASSERT_EQ(scheduler->pendingDecodeStreamsSize(), 0);
    ASSERT_EQ(initial_malloc_calls_, 2);
    EXPECT_EQ(stream1->streamCacheResource().allocator_load_context_, context1);
    EXPECT_EQ(stream2->streamCacheResource().allocator_load_context_, context2);
    EXPECT_EQ(stream3->streamCacheResource().allocator_load_context_, nullptr);

    auto second = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    ASSERT_TRUE(second.value().streams.empty());
    ASSERT_EQ(scheduler->loading_cache_streams_.size(), 2);
    ASSERT_EQ(scheduler->waitingStreamsSize(), 1);
    ASSERT_EQ(scheduler->pendingDecodeStreamsSize(), 0);
    ASSERT_EQ(initial_malloc_calls_, 2);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testPrefillQuotaExcludesPendingLoads) {
    auto scheduler = createScheduler(100, 0, /*max_batch_tokens_without_cache=*/2);
    auto loading   = createStream({1, 2, 3, 4, 5}, /*reuse_cache=*/true);
    auto direct    = createStream({6, 7});
    auto tail      = createStream({8});
    auto cancelled = createStream({9});
    auto context   = makeControlledAllocatorContext();
    for (const auto& stream : {loading, direct, tail, cancelled}) {
        ASSERT_TRUE(scheduler->enqueue(stream).ok());
    }
    cancelled->reportError(ErrorCode::CANCELLED, "cancelled behind quota");
    installReadinessAllocator([context, loading](const MallocInfo& info) {
        return info.request_id == loading->streamId() ? context : nullptr;
    });

    auto result = scheduler->schedule();
    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result->streams.size(), 1);
    EXPECT_EQ(result->streams.front(), direct);
    EXPECT_EQ(loading->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_EQ(tail->getStatus(), StreamState::WAITING);
    EXPECT_EQ(cancelled->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(initial_malloc_calls_, 2);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testPrefillQuotaUsesFinalReuseAfterSimultaneousLoads) {
    auto                           scheduler = createScheduler(100, 0, /*max_batch_tokens_without_cache=*/4);
    std::vector<GenerateStreamPtr> streams;
    std::vector<std::shared_ptr<LoadAsyncContext>>             contexts;
    std::unordered_map<int64_t, std::shared_ptr<AsyncContext>> by_id;
    for (int i = 0; i < 3; ++i) {
        auto stream  = createStream({i + 1, 2, 3, 4, 5}, /*reuse_cache=*/true);
        auto context = makeControlledAllocatorContext();
        streams.push_back(stream);
        contexts.push_back(context);
        by_id.emplace(stream->streamId(), context);
        ASSERT_TRUE(scheduler->enqueue(stream).ok());
    }
    installReadinessAllocator([by_id](const MallocInfo& info) { return by_id.at(info.request_id); });
    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    EXPECT_TRUE(first->streams.empty());
    ASSERT_EQ(scheduler->loading_cache_streams_.size(), 3);
    for (const auto& context : contexts) {
        ASSERT_TRUE(context->completeTransfers(1, true));
    }

    auto second = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    // Each input has five tokens, with two reused after the load. The soft
    // quota keeps the second stream that takes the actual sum from 3 to 6.
    ASSERT_EQ(second->streams.size(), 2);
    for (const auto& stream : second->streams) {
        EXPECT_EQ(stream->reuseLength(), 2);
        EXPECT_EQ(stream->contextLength(), 3);
        stream->reportEvent(StreamEvents::GenerateDone);
    }
    EXPECT_EQ(streams.back()->getStatus(), StreamState::WAITING);
    ASSERT_EQ(scheduler->cache_ready_streams_.size(), 1);
    EXPECT_EQ(scheduler->cache_ready_streams_.front(), streams.back());
    EXPECT_TRUE(scheduler->waiting_streams_.empty());
    auto third = scheduler->schedule();
    ASSERT_TRUE(third.ok());
    ASSERT_EQ(third->streams.size(), 1);
    EXPECT_EQ(third->streams.front(), streams.back());
    EXPECT_EQ(initial_malloc_calls_, 3);  // No repeated allocation/load.
}

TEST_F(FIFOSchedulerAsyncCacheTest, testReadyGroupPrefillQuotaPreservesResidualOrder) {
    auto scheduler = createScheduler(100, 0, /*max_batch_tokens_without_cache=*/2);
    auto first     = createStream({1});
    auto second    = createStream({2});
    auto residual  = createStream({3});
    auto next      = createStream({4});
    ASSERT_EQ(scheduler->enqueueGroup({first, second, residual}).first, std::vector<bool>({true, true, true}));
    ASSERT_EQ(scheduler->enqueueGroup({next}).first, std::vector<bool>({true}));
    auto round1 = scheduler->schedule();
    ASSERT_TRUE(round1.ok());
    ASSERT_EQ(round1->streams.size(), 2);
    EXPECT_EQ(round1->streams.front(), first);
    EXPECT_EQ(round1->streams.back(), second);
    ASSERT_EQ(scheduler->loading_cache_group_queue_.size(), 1);
    EXPECT_EQ(scheduler->loading_cache_group_queue_.front().front(), residual);
    first->reportEvent(StreamEvents::GenerateDone);
    second->reportEvent(StreamEvents::GenerateDone);
    auto round2 = scheduler->schedule();
    ASSERT_TRUE(round2.ok());
    ASSERT_EQ(round2->streams.size(), 1);
    EXPECT_EQ(round2->streams.front(), residual);
    EXPECT_EQ(next->getStatus(), StreamState::WAITING);
    residual->reportEvent(StreamEvents::GenerateDone);
    auto round3 = scheduler->schedule();
    ASSERT_TRUE(round3.ok());
    ASSERT_EQ(round3->streams.size(), 1);
    EXPECT_EQ(round3->streams.front(), next);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testLoadedGroupPrefillQuotaAndCancelledResidualReleaseResources) {
    auto                           scheduler = createScheduler(100, 0, /*max_batch_tokens_without_cache=*/4);
    std::vector<GenerateStreamPtr> streams;
    std::vector<std::shared_ptr<LoadAsyncContext>>             contexts;
    std::unordered_map<int64_t, std::shared_ptr<AsyncContext>> by_id;
    for (int i = 0; i < 3; ++i) {
        auto stream  = createStream({i + 1, 2, 3, 4, 5}, /*reuse_cache=*/true);
        auto context = makeControlledAllocatorContext();
        streams.push_back(stream);
        contexts.push_back(context);
        by_id.emplace(stream->streamId(), context);
    }
    ASSERT_EQ(scheduler->enqueueGroup(streams).first, std::vector<bool>({true, true, true}));
    installReadinessAllocator([by_id](const MallocInfo& info) { return by_id.at(info.request_id); });
    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    EXPECT_TRUE(first->streams.empty());
    for (const auto& context : contexts) {
        ASSERT_TRUE(context->completeTransfers(1, true));
    }
    auto second = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    ASSERT_EQ(second->streams.size(), 2);
    for (const auto& stream : second->streams) {
        EXPECT_EQ(stream->contextLength(), 3);
        stream->reportEvent(StreamEvents::GenerateDone);
    }
    ASSERT_EQ(scheduler->loading_cache_group_queue_.size(), 1);
    ASSERT_EQ(scheduler->loading_cache_group_queue_.front().size(), 1);
    streams.back()->reportError(ErrorCode::CANCELLED, "cancelled quota-deferred member");
    auto third = scheduler->schedule();
    ASSERT_TRUE(third.ok());
    EXPECT_TRUE(third->streams.empty());
    EXPECT_TRUE(scheduler->empty());
    EXPECT_EQ(scheduler->onflightStreams(), 0);
    EXPECT_EQ(initial_malloc_calls_, 3);
    EXPECT_EQ(free_calls_, 3);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testPrefillQuotaChargesRecomputeAfterLoadFailure) {
    auto scheduler      = createScheduler(100, 0, /*max_batch_tokens_without_cache=*/4);
    auto failed         = createStream({1, 2, 3, 4, 5}, true, false, 1, {}, RoleType::PREFILL);
    auto loaded         = createStream({6, 2, 3, 4, 5}, true, false, 1, {}, RoleType::PREFILL);
    auto failed_context = makeControlledAllocatorContext();
    auto loaded_context = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(failed).ok());
    ASSERT_TRUE(scheduler->enqueue(loaded).ok());
    installReadinessAllocator([failed, failed_context, loaded_context](const MallocInfo& info) {
        return info.request_id == failed->streamId() ? failed_context : loaded_context;
    });
    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    EXPECT_TRUE(first->streams.empty());
    ASSERT_EQ(scheduler->loading_cache_streams_.size(), 2);
    ASSERT_TRUE(failed_context->completeTransfers(1, false));
    ASSERT_TRUE(loaded_context->completeTransfers(1, true));

    auto second = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    ASSERT_EQ(second->streams.size(), 1);
    EXPECT_EQ(second->streams.front(), failed);
    EXPECT_EQ(failed->contextLength(), 5);
    EXPECT_EQ(failed->reuseLength(), 0);
    EXPECT_FALSE(failed->hasError());
    EXPECT_EQ(loaded->getStatus(), StreamState::WAITING);
    failed->reportEvent(StreamEvents::GenerateDone);
    auto third = scheduler->schedule();
    ASSERT_TRUE(third.ok());
    ASSERT_EQ(third->streams.size(), 1);
    EXPECT_EQ(third->streams.front(), loaded);
    EXPECT_EQ(loaded->contextLength(), 3);
    EXPECT_EQ(initial_malloc_calls_, 2);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testQuotaDeferredPDFusionPrefillPreservesSparsePrefix) {
    auto spec                  = test::makeMhaSpec("swa", 4, DataType::TYPE_INT8, 1, 1);
    cache_config_              = test::makeSingleGroupCacheConfig(spec, CacheGroupType::SWA, 1, 32);
    auto policy                = defaultCacheGroupPolicy(CacheGroupType::SWA);
    policy.enable_prefix_reuse = true;
    policy.active_tail_blocks  = 2;
    test::setTestGroupPolicies(cache_config_, {policy});
    cache_config_.reuse_cache_tail_blocks = 2;
    cache_manager_                        = std::make_shared<KVCacheManager>(cache_config_);
    ASSERT_TRUE(cache_manager_->init());

    // Publish an eight-token prefix through the real allocator/cache path.
    auto warm = createStream({1, 2, 3, 4, 5, 6, 7, 8}, true);
    warm->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(warm->moveToNext(), StreamState::RUNNING);
    warm->reportEvent(StreamEvents::GenerateDone);
    ASSERT_EQ(warm->moveToNext(), StreamState::FINISHED);

    std::vector<int> input(24);
    std::iota(input.begin(), input.end(), 1);
    auto first     = createStream(input, true);
    auto residual  = createStream(input, true);
    auto scheduler = createScheduler(100, 0, /*max_batch_tokens_without_cache=*/16);
    ASSERT_EQ(scheduler->enqueueGroup({first, residual}).first, std::vector<bool>({true, true}));
    auto round1 = scheduler->schedule();
    ASSERT_TRUE(round1.ok());
    ASSERT_EQ(round1->streams.size(), 1);
    EXPECT_EQ(round1->streams.front(), first);
    ASSERT_EQ(residual->getStatus(), StreamState::RUNNING);
    ASSERT_EQ(residual->reuseLength(), 8);
    ASSERT_EQ(residual->contextLength(), 16);
    const auto& resource = residual->streamCacheResource().batch_kv_cache_resource_;
    ASSERT_EQ(resource->blocks(0, "swa").size(), 6);
    const auto prefix_tail = resource->blocks(0, "swa")[1];
    ASSERT_FALSE(isNullBlockIdx(prefix_tail));

    first->reportEvent(StreamEvents::GenerateDone);
    auto round2 = scheduler->schedule();
    ASSERT_TRUE(round2.ok());
    ASSERT_EQ(round2->streams.size(), 1);
    EXPECT_EQ(round2->streams.front(), residual);
    // Decode-style compaction before this first prefill would clear slot 1.
    EXPECT_EQ(resource->blocks(0, "swa")[1], prefix_tail);
    EXPECT_EQ(residual->reuseLength(), 8);
    residual->reportEvent(StreamEvents::GenerateDone);
    auto round3 = scheduler->schedule();
    ASSERT_TRUE(round3.ok());
    EXPECT_TRUE(round3->streams.empty());
    EXPECT_TRUE(scheduler->empty());
}

TEST_F(FIFOSchedulerAsyncCacheTest, testQuotaDeferredContextTimeoutReleasesResources) {
    auto scheduler = createScheduler(100, 0, /*max_batch_tokens_without_cache=*/1);
    auto first     = createStream({1});
    auto residual  = createStream({2});
    ASSERT_EQ(scheduler->enqueueGroup({first, residual}).first, std::vector<bool>({true, true}));
    auto round1 = scheduler->schedule();
    ASSERT_TRUE(round1.ok());
    ASSERT_EQ(round1->streams.size(), 1);
    ASSERT_EQ(residual->getStatus(), StreamState::RUNNING);
    residual->generateInput()->generate_config->timeout_ms = 1;
    residual->begin_time_us_                               = autil::TimeUtility::currentTimeInMicroSeconds() - 10000;
    first->reportEvent(StreamEvents::GenerateDone);
    auto round2 = scheduler->schedule();
    ASSERT_TRUE(round2.ok());
    EXPECT_TRUE(round2->streams.empty());
    EXPECT_EQ(residual->getStatus(), StreamState::FINISHED);
    EXPECT_TRUE(residual->hasError());
    EXPECT_EQ(residual->statusInfo().code(), ErrorCode::GENERATE_TIMEOUT);
    EXPECT_EQ(residual->curBlocksNum(), 0);
    EXPECT_TRUE(residual->streamCacheResource().isResourceReleased());
    EXPECT_TRUE(scheduler->empty());
    EXPECT_EQ(scheduler->onflightStreams(), 0);
}

TEST_F(FIFOSchedulerAsyncCacheTest, OffGroupLaneDefersWaitingTimeoutUntilGroupFinishes) {
    auto scheduler = createScheduler(1, 0, 0, false);
    auto grouped   = createStream();
    auto waiting   = createStream();
    ASSERT_EQ(scheduler->enqueueGroup({grouped}).first, std::vector<bool>({true}));
    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(first->streams.size(), 1);
    ASSERT_EQ(first->streams.front(), grouped);

    ASSERT_TRUE(scheduler->enqueue(waiting).ok());
    waiting->generateInput()->generate_config->timeout_ms = 1;
    waiting->begin_time_us_                               = autil::TimeUtility::currentTimeInMicroSeconds() - 10000;
    auto second                                           = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    EXPECT_EQ(waiting->getStatus(), StreamState::WAITING);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 1);

    grouped->reportEvent(StreamEvents::GenerateDone);
    auto third = scheduler->schedule();
    ASSERT_TRUE(third.ok());
    EXPECT_TRUE(third->streams.empty());
    EXPECT_EQ(waiting->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(waiting->statusInfo().code(), ErrorCode::GENERATE_TIMEOUT);
    EXPECT_TRUE(scheduler->empty());
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillExecutionLeaseAllowsNextBatchWithoutReentry) {
    auto scheduler = createScheduler(1, 0, 0, true);
    auto a         = createStream();
    auto b         = createStream();
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_TRUE(scheduler->enqueue(b).ok());
    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(first->streams.size(), 1);
    ASSERT_EQ(first->streams.front(), a);
    scheduler->beginPrefillExecution();

    auto second = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    ASSERT_EQ(second->streams.size(), 1);
    EXPECT_EQ(second->streams.front(), b);
    EXPECT_TRUE(a->hasPendingAsyncBookkeeping());
    EXPECT_TRUE(b->hasPendingAsyncBookkeeping());
    EXPECT_EQ(scheduler->countInitedKVCacheStreams(), 2);
    EXPECT_EQ(scheduler->onflightStreams(), 2);
    EXPECT_FALSE(scheduler->empty());

    a->reportEvent(StreamEvents::GenerateDone);
    scheduler->completePrefillExecution();
    EXPECT_FALSE(a->hasPendingAsyncBookkeeping());
    scheduler->beginPrefillExecution();
    b->reportEvent(StreamEvents::GenerateDone);
    scheduler->completePrefillExecution();
    ASSERT_TRUE(scheduler->stop().ok());
    ASSERT_TRUE(scheduler->finalizeStop().ok());
    EXPECT_FALSE(b->hasPendingAsyncBookkeeping());
    EXPECT_TRUE(scheduler->empty());
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillExecutionStillCountsAgainstInitializedLimit) {
    auto scheduler = createScheduler(1, 1, 0, true);
    auto a         = createStream();
    auto b         = createStream();
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_TRUE(scheduler->enqueue(b).ok());
    ASSERT_EQ(scheduler->schedule()->streams.front(), a);
    scheduler->beginPrefillExecution();
    EXPECT_TRUE(scheduler->schedule()->streams.empty());
    EXPECT_EQ(b->curBlocksNum(), 0);
    a->reportEvent(StreamEvents::GenerateDone);
    scheduler->completePrefillExecution();
    auto next = scheduler->schedule();
    ASSERT_TRUE(next.ok());
    ASSERT_EQ(next->streams.size(), 1);
    EXPECT_EQ(next->streams.front(), b);
    EXPECT_FALSE(a->hasPendingAsyncBookkeeping());
    ASSERT_TRUE(scheduler->stop().ok());
    ASSERT_TRUE(scheduler->finalizeStop().ok());
    EXPECT_FALSE(b->hasPendingAsyncBookkeeping());
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillLookaheadCountsAndWakesCacheReadyStreams) {
    auto scheduler = createScheduler(2, 2, 0, true);
    auto a         = createStream();
    auto b         = createStream();
    auto c         = createStream();
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_EQ(scheduler->schedule()->streams.size(), 1);
    ASSERT_TRUE(b->initKVBlock().ok());
    scheduler->cache_ready_streams_.push_back(b);
    scheduler->schedule_trigger_ = false;
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    EXPECT_TRUE(scheduler->schedule_trigger_);
    EXPECT_EQ(scheduler->countInitedKVCacheStreams(), 2);
    ASSERT_TRUE(scheduler->enqueue(c).ok());
    auto next = scheduler->schedule();
    ASSERT_TRUE(next.ok());
    ASSERT_EQ(next->streams.size(), 1);
    EXPECT_EQ(next->streams.front(), b);
    EXPECT_EQ(c->curBlocksNum(), 0);
    ASSERT_TRUE(scheduler->stop().ok());
    ASSERT_TRUE(scheduler->finalizeStop().ok());
    EXPECT_FALSE(a->hasPendingAsyncBookkeeping());
    EXPECT_FALSE(b->hasPendingAsyncBookkeeping());
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillStopDefersReleaseUntilPrepareAndExecutionDrain) {
    auto scheduler = createScheduler(1, 0, 0, true);
    auto a         = createStream();
    auto b         = createStream();
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_TRUE(scheduler->enqueue(b).ok());
    ASSERT_EQ(scheduler->schedule()->streams.front(), a);
    scheduler->beginPrefillExecution();
    ASSERT_EQ(scheduler->schedule()->streams.front(), b);
    auto stopped = std::async(std::launch::async, [&] { return scheduler->stop(); });
    ASSERT_EQ(stopped.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    ASSERT_TRUE(stopped.get().ok());
    EXPECT_TRUE(a->hasPendingAsyncBookkeeping());
    EXPECT_TRUE(b->hasPendingAsyncBookkeeping());
    EXPECT_TRUE(scheduler->schedule()->streams.empty());
    ASSERT_TRUE(scheduler->finalizeStop().ok());
    EXPECT_FALSE(a->hasPendingAsyncBookkeeping());
    EXPECT_FALSE(b->hasPendingAsyncBookkeeping());
    EXPECT_TRUE(scheduler->empty());
}

TEST_F(FIFOSchedulerAsyncCacheTest, FailedPrefillPreparationReturnsItsLease) {
    auto scheduler = createScheduler(1, 0, 0, true);
    auto stream    = createStream();
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    ASSERT_EQ(scheduler->schedule()->streams.size(), 1);
    scheduler->discardPreparedPrefill("controlled preparation failure");
    EXPECT_FALSE(stream->hasPendingAsyncBookkeeping());
    EXPECT_TRUE(stream->hasError());
    EXPECT_TRUE(scheduler->empty());
}
TEST_F(FIFOSchedulerAsyncCacheTest, PrefillCannotAcquireReleasedOrCancelledResources) {
    auto stream = createStream();
    ASSERT_TRUE(stream->initKVBlock().ok());
    ASSERT_TRUE(stream->tryHoldPrefillResources());
    EXPECT_TRUE(stream->hasPendingAsyncBookkeeping());
    stream->decPendingAsyncBookkeepingAndMaybeRelease();
    stream->releaseResource();
    EXPECT_FALSE(stream->tryHoldPrefillResources());

    auto cancelled = createStream();
    ASSERT_TRUE(cancelled->initKVBlock().ok());
    cancelled->reportError(ErrorCode::CANCELLED, "controlled cancellation");
    EXPECT_FALSE(cancelled->tryHoldPrefillResources());
    cancelled->moveToNext();
}

TEST_F(FIFOSchedulerAsyncCacheTest, ContinuingDecodeRetainsSerialSchedulerOwnership) {
    auto scheduler = createScheduler(1, 0, 0, true);
    auto stream    = createStream({1, 2, 3}, false, false, 3);
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    ASSERT_EQ(scheduler->schedule()->streams.size(), 1);
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    stream->setIsContextStream(false);
    scheduler->completePrefillExecution();

    auto continuation = scheduler->schedule();
    ASSERT_TRUE(continuation.ok());
    ASSERT_EQ(continuation->streams.size(), 1);
    EXPECT_EQ(continuation->streams.front(), stream);
    EXPECT_FALSE(scheduler->beginPrefillExecution());
    EXPECT_FALSE(stream->hasPendingAsyncBookkeeping());
    EXPECT_TRUE(scheduler->executing_prefill_streams_.empty());
    EXPECT_EQ(scheduler->running_streams_.size(), 1);
    ASSERT_TRUE(scheduler->stop().ok());
    ASSERT_TRUE(scheduler->finalizeStop().ok());
}

TEST_F(FIFOSchedulerAsyncCacheTest, ContinuingDecodeMaintainsPendingStreams) {
    auto scheduler    = createScheduler(2, 0, 0, true);
    auto continuation = createStream({1, 2, 3}, false, false, 3);
    auto completed    = createStream();
    ASSERT_TRUE(scheduler->enqueue(continuation).ok());
    ASSERT_TRUE(scheduler->enqueue(completed).ok());
    ASSERT_EQ(scheduler->schedule()->streams.size(), 2);
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    continuation->setIsContextStream(false);
    completed->reportEvent(StreamEvents::GenerateDone);
    scheduler->completePrefillExecution();
    EXPECT_EQ(completed->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(completed->curBlocksNum(), 0);
    ASSERT_EQ(scheduler->schedule()->streams.front(), continuation);

    auto cancelled = createStream();
    ASSERT_TRUE(scheduler->enqueue(cancelled).ok());
    cancelled->reportError(ErrorCode::CANCELLED, "controlled cancellation");

    auto timed_out                          = createStream();
    timed_out->generateConfig()->timeout_ms = 1;
    timed_out->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds() - 1000000);
    ASSERT_TRUE(scheduler->enqueue(timed_out).ok());

    auto result = scheduler->schedule();
    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result->streams.size(), 1);
    EXPECT_EQ(result->streams.front(), continuation);
    EXPECT_EQ(cancelled->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(timed_out->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(timed_out->statusInfo().code(), ErrorCode::GENERATE_TIMEOUT);
    EXPECT_TRUE(scheduler->waiting_streams_.empty());
    EXPECT_FALSE(scheduler->beginPrefillExecution());
    ASSERT_TRUE(scheduler->stop().ok());
    ASSERT_TRUE(scheduler->finalizeStop().ok());
}

TEST_F(FIFOSchedulerAsyncCacheTest, OrdinaryReadyBatchDoesNotWaitForExecutionOrFullBudget) {
    auto scheduler = createScheduler(8, 0, 0, true);
    auto a         = createStream();
    auto b         = createStream();
    auto c         = createStream();
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_EQ(scheduler->schedule()->streams.size(), 1);
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    ASSERT_TRUE(scheduler->enqueue(b).ok());
    ASSERT_TRUE(scheduler->enqueue(c).ok());

    auto       next   = std::async(std::launch::async, [&] { return scheduler->schedule(); });
    const auto status = next.wait_for(std::chrono::seconds(2));
    if (status != std::future_status::ready) {
        scheduler->stop();
    }
    EXPECT_EQ(status, std::future_status::ready);
    auto batch = next.get();
    ASSERT_TRUE(batch.ok());
    ASSERT_EQ(batch->streams.size(), 2);
    EXPECT_EQ(batch->streams.front(), b);
    EXPECT_EQ(batch->streams.back(), c);
    EXPECT_TRUE(a->hasPendingAsyncBookkeeping());
    EXPECT_EQ(scheduler->executing_prefill_streams_.front(), a);
    EXPECT_TRUE(scheduler->stop().ok());
    EXPECT_TRUE(scheduler->finalizeStop().ok());
}

TEST_F(FIFOSchedulerAsyncCacheTest, OrdinaryLookaheadWakesForRequestBeforeExecutionCompletes) {
    auto scheduler = createScheduler(8, 0, 0, true);
    auto a         = createStream();
    auto b         = createStream();
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_EQ(scheduler->schedule()->streams.size(), 1);
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    auto next = std::async(std::launch::async, [&] { return scheduler->schedule(); });
    EXPECT_EQ(next.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    EXPECT_TRUE(scheduler->enqueue(b).ok());
    const auto status = next.wait_for(std::chrono::seconds(2));
    if (status != std::future_status::ready) {
        scheduler->stop();
    }
    EXPECT_EQ(status, std::future_status::ready);
    auto batch = next.get();
    ASSERT_TRUE(batch.ok());
    ASSERT_EQ(batch->streams.size(), 1);
    EXPECT_EQ(batch->streams.front(), b);
    EXPECT_TRUE(a->hasPendingAsyncBookkeeping());
    EXPECT_EQ(scheduler->executing_prefill_streams_.front(), a);
    EXPECT_TRUE(scheduler->stop().ok());
    EXPECT_TRUE(scheduler->finalizeStop().ok());
}

TEST_F(FIFOSchedulerAsyncCacheTest, CompletionKeepsCapacityVisibleUntilLeaseReleaseFinishes) {
    auto                  scheduler = createScheduler(1, 1, 0, true);
    auto                  a         = createStream();
    auto                  b         = createStream();
    RunningPrefillWorkers workers(*scheduler);
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_TRUE(workers.waitForCandidate());
    auto claimed = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(claimed);
    auto retire = c10::make_scope_exit([&] {
        a->reportEvent(StreamEvents::GenerateDone);
        scheduler->completeQueuedPrefill(std::move(*claimed));
    });
    ASSERT_EQ(claimed->streams, (std::list<GenerateStreamPtr>{a}));
    ASSERT_TRUE(scheduler->enqueue(b).ok());

    a->reportEvent(StreamEvents::GenerateDone);
    a->markDeferredRelease();
    std::unique_lock<std::mutex> stream_lock(*a->mutex_);
    auto completed = std::async(std::launch::async, [&] { scheduler->completeQueuedPrefill(std::move(*claimed)); });
    retire.release();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (a->hasPendingAsyncBookkeeping() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    EXPECT_FALSE(a->hasPendingAsyncBookkeeping());
    EXPECT_EQ(completed.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    {
        std::lock_guard<std::mutex> scheduler_lock(scheduler->lock_);
        EXPECT_EQ(scheduler->countInitedKVCacheStreams(), 1);
        EXPECT_EQ(scheduler->pipeline_streams_, 1);
    }
    EXPECT_EQ(scheduler->onflightStreams(), 2);
    EXPECT_EQ(b->curBlocksNum(), 0);

    stream_lock.unlock();
    EXPECT_EQ(completed.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    completed.get();
    ASSERT_TRUE(workers.waitForCandidate());
    auto following = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(following);
    EXPECT_EQ(following->streams, (std::list<GenerateStreamPtr>{b}));
    b->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*following));
}

TEST_F(FIFOSchedulerAsyncCacheTest, LookaheadSealsAtPaddedTokenCapacityBeforeExecutionCompletes) {
    auto scheduler = createScheduler(4, 0, 0, true, 9);
    auto a         = createStream({1, 2});
    auto b         = createStream({1, 2, 3, 4});
    auto c         = createStream({5, 6, 7, 8});
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_EQ(scheduler->schedule()->streams.size(), 1);
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    ASSERT_TRUE(scheduler->enqueue(b).ok());
    ASSERT_TRUE(scheduler->enqueue(c).ok());
    auto       prepared = std::async(std::launch::async, [&] { return scheduler->schedule(); });
    const auto status   = prepared.wait_for(std::chrono::seconds(2));
    if (status != std::future_status::ready) {
        scheduler->stop();
    }
    EXPECT_EQ(status, std::future_status::ready);
    auto batch = prepared.get();
    EXPECT_TRUE(batch.ok());
    if (batch.ok()) {
        EXPECT_EQ(batch->streams.size(), 2);
    }
    EXPECT_TRUE(a->hasPendingAsyncBookkeeping());
    a->reportEvent(StreamEvents::GenerateDone);
    scheduler->completePrefillExecution();
    EXPECT_TRUE(scheduler->stop().ok());
    EXPECT_TRUE(scheduler->finalizeStop().ok());
}

TEST_F(FIFOSchedulerAsyncCacheTest, LookaheadSealsAtFreshTokenQuota) {
    auto scheduler = createScheduler(4, 0, 6, true);
    auto a         = createStream();
    auto b         = createStream({1, 2, 3, 4});
    auto c         = createStream({5, 6, 7, 8});
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_EQ(scheduler->schedule()->streams.size(), 1);
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    EXPECT_TRUE(scheduler->enqueue(b).ok());
    EXPECT_TRUE(scheduler->enqueue(c).ok());
    auto       prepared = std::async(std::launch::async, [&] { return scheduler->schedule(); });
    const auto status   = prepared.wait_for(std::chrono::seconds(2));
    if (status != std::future_status::ready) {
        scheduler->stop();
    }
    EXPECT_EQ(status, std::future_status::ready);
    auto batch = prepared.get();
    EXPECT_TRUE(batch.ok());
    if (batch.ok()) {
        EXPECT_EQ(batch->streams.size(), 2);
    }
    a->reportEvent(StreamEvents::GenerateDone);
    scheduler->completePrefillExecution();
    EXPECT_TRUE(scheduler->stop().ok());
    EXPECT_TRUE(scheduler->finalizeStop().ok());
}

TEST_F(FIFOSchedulerAsyncCacheTest, LookaheadDoesNotReserveDecodeTokensForReadyContextRows) {
    auto scheduler = createScheduler(4, 0, 0, true, 8);
    auto a         = createStream({1, 2}, false, false, 0);
    auto b         = createStream({1, 2, 3, 4}, false, false, 0);
    auto c         = createStream({5, 6, 7, 8}, false, false, 0);
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_EQ(scheduler->schedule()->streams.size(), 1);
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    EXPECT_TRUE(scheduler->enqueue(b).ok());
    EXPECT_TRUE(scheduler->enqueue(c).ok());
    auto       prepared = std::async(std::launch::async, [&] { return scheduler->schedule(); });
    const auto status   = prepared.wait_for(std::chrono::seconds(2));
    if (status != std::future_status::ready) {
        scheduler->stop();
    }
    EXPECT_EQ(status, std::future_status::ready);
    auto batch = prepared.get();
    EXPECT_TRUE(batch.ok());
    if (batch.ok()) {
        EXPECT_EQ(batch->streams.size(), 2);
    }
    a->reportEvent(StreamEvents::GenerateDone);
    scheduler->completePrefillExecution();
    EXPECT_TRUE(scheduler->stop().ok());
    EXPECT_TRUE(scheduler->finalizeStop().ok());
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillExecutionBoundaryAdmitsLateReadyRequest) {
    auto scheduler = createScheduler(2, 0, 0, true);
    auto a         = createStream();
    auto b         = createStream();
    auto late      = createStream();
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_EQ(scheduler->schedule()->streams.front(), a);
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    ASSERT_TRUE(scheduler->enqueue(b).ok());
    auto prepared = scheduler->schedule();
    ASSERT_TRUE(prepared.ok());
    ASSERT_EQ(prepared->streams.size(), 1);
    ASSERT_EQ(prepared->streams.front(), b);
    b->recordPrefillEarlyPrepareDoneTime(autil::TimeUtility::currentTimeInMicroSeconds());
    ASSERT_TRUE(scheduler->enqueue(late).ok());
    a->reportEvent(StreamEvents::GenerateDone);
    scheduler->completePrefillExecution();

    EXPECT_TRUE(scheduler->refreshPreparedPrefill(prepared->streams));
    ASSERT_EQ(prepared->streams.size(), 2);
    EXPECT_EQ(prepared->streams.front(), b);
    EXPECT_EQ(prepared->streams.back(), late);
    EXPECT_GT(b->getTimeInfo().prefill_early_prepare_done_us, 0);
    EXPECT_EQ(late->getTimeInfo().prefill_early_prepare_done_us, 0);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    b->reportEvent(StreamEvents::GenerateDone);
    late->reportEvent(StreamEvents::GenerateDone);
    scheduler->completePrefillExecution();
    ASSERT_TRUE(scheduler->stop().ok());
    ASSERT_TRUE(scheduler->finalizeStop().ok());
    EXPECT_TRUE(scheduler->empty());
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillExecutionBoundaryRespectsBatchLimit) {
    auto scheduler = createScheduler(2, 0, 0, true);
    auto a         = createStream();
    auto b         = createStream();
    auto late      = createStream();
    auto deferred  = createStream();
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_EQ(scheduler->schedule()->streams.front(), a);
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    ASSERT_TRUE(scheduler->enqueue(b).ok());
    auto prepared = scheduler->schedule();
    ASSERT_TRUE(prepared.ok());
    ASSERT_EQ(prepared->streams.size(), 1);
    ASSERT_TRUE(scheduler->enqueue(late).ok());
    ASSERT_TRUE(scheduler->enqueue(deferred).ok());
    a->reportEvent(StreamEvents::GenerateDone);
    scheduler->completePrefillExecution();
    EXPECT_TRUE(scheduler->refreshPreparedPrefill(prepared->streams));
    ASSERT_EQ(prepared->streams.size(), 2);
    EXPECT_EQ(prepared->streams.back(), late);
    EXPECT_EQ(scheduler->waitingStreamsSize(), 1);
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    b->reportEvent(StreamEvents::GenerateDone);
    late->reportEvent(StreamEvents::GenerateDone);
    scheduler->completePrefillExecution();
    auto next = scheduler->schedule();
    ASSERT_TRUE(next.ok());
    ASSERT_EQ(next->streams.front(), deferred);
    ASSERT_TRUE(scheduler->beginPrefillExecution());
    deferred->reportEvent(StreamEvents::GenerateDone);
    scheduler->completePrefillExecution();
    ASSERT_TRUE(scheduler->stop().ok());
    ASSERT_TRUE(scheduler->finalizeStop().ok());
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillPipelineAdmitsOrdinaryBetweenFullGroups) {
    auto               scheduler = createScheduler(2, 2, 0, true);
    auto               first_a   = createStream({1, 2, 3});
    auto               first_b   = createStream({4, 5, 6});
    auto               ordinary  = createStream({7, 8, 9});
    auto               second_a  = createStream({10, 11, 12});
    auto               second_b  = createStream({13, 14, 15});
    auto               third_a   = createStream({16, 17, 18});
    auto               third_b   = createStream({19, 20, 21});
    std::promise<void> ordinary_started;
    auto               started = ordinary_started.get_future();
    installReadinessAllocator([&](const MallocInfo& info) -> std::shared_ptr<AsyncContext> {
        if (info.request_id == ordinary->streamId()) {
            ordinary_started.set_value();
        }
        return nullptr;
    });
    RunningPrefillWorkers workers(*scheduler);
    ASSERT_EQ(scheduler->enqueueGroup({first_a, first_b}).first, (std::vector<bool>{true, true}));
    ASSERT_TRUE(workers.waitForCandidate());
    auto first = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(first);
    auto complete_first = c10::make_scope_exit([&] {
        first_a->reportEvent(StreamEvents::GenerateDone);
        first_b->reportEvent(StreamEvents::GenerateDone);
        scheduler->completeQueuedPrefill(std::move(*first));
    });
    ASSERT_EQ(first->streams, (std::list<GenerateStreamPtr>{first_a, first_b}));
    ASSERT_TRUE(scheduler->enqueue(ordinary).ok());
    ASSERT_EQ(scheduler->enqueueGroup({second_a, second_b}).first, (std::vector<bool>{true, true}));
    ASSERT_EQ(scheduler->enqueueGroup({third_a, third_b}).first, (std::vector<bool>{true, true}));

    first_a->reportEvent(StreamEvents::GenerateDone);
    first_b->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*first));
    complete_first.release();

    ASSERT_EQ(started.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    for (size_t done = 0; done < 5;) {
        ASSERT_TRUE(workers.waitForCandidate());
        auto batch = scheduler->claimQueuedPrefill();
        ASSERT_TRUE(batch);
        for (const auto& stream : batch->streams) {
            EXPECT_EQ(stream != ordinary, batch->grouped);
            stream->reportEvent(StreamEvents::GenerateDone);
        }
        done += batch->streams.size();
        scheduler->completeQueuedPrefill(std::move(*batch));
    }
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillPipelineDrainsGroupsForOrdinaryLocalContinuation) {
    auto scheduler = createScheduler(2, 6, 0, true, 7, 8);
    auto first_a   = createStream({1, 2, 3});
    auto first_b   = createStream({4, 5, 6});
    auto oversized = createStream(std::vector<int>(9, 23), false, false, 0);
    auto ordinary  = createStream({7, 8, 9}, false, false, 2, {}, RoleType::PREFILL);
    auto second_a  = createStream({10, 11, 12});
    auto second_b  = createStream({13, 14, 15});
    installReadinessAllocator([](const MallocInfo&) { return nullptr; });
    RunningPrefillWorkers workers(*scheduler);

    ASSERT_EQ(scheduler->enqueueGroup({first_a, first_b}).first, (std::vector<bool>{true, true}));
    ASSERT_TRUE(workers.waitForCandidate());
    auto first = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(first);
    ASSERT_EQ(first->streams, (std::list<GenerateStreamPtr>{first_a, first_b}));
    ASSERT_TRUE(scheduler->enqueue(oversized).ok());
    ASSERT_TRUE(scheduler->enqueue(ordinary).ok());
    ASSERT_EQ(scheduler->enqueueGroup({second_a, second_b}).first, (std::vector<bool>{true, true}));
    EXPECT_FALSE(workers.waitForCandidate());

    first_a->reportEvent(StreamEvents::GenerateDone);
    first_b->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*first));
    ASSERT_TRUE(workers.waitForCandidate());
    auto next = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(next);
    EXPECT_EQ(next->streams, (std::list<GenerateStreamPtr>{ordinary}));
    EXPECT_TRUE(next->serial);
    for (const auto& stream : next->streams) {
        stream->reportEvent(StreamEvents::GenerateDone);
    }
    scheduler->completeQueuedPrefill(std::move(*next));

    ASSERT_TRUE(workers.waitForCandidate());
    auto last = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(last);
    EXPECT_EQ(last->streams, (std::list<GenerateStreamPtr>{second_a, second_b}));
    for (const auto& stream : last->streams) {
        stream->reportEvent(StreamEvents::GenerateDone);
    }
    scheduler->completeQueuedPrefill(std::move(*last));
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillPipelineDrainsOrdinaryLoadsForGroupedLocalContinuation) {
    auto scheduler = createScheduler(2, 6, 0, true);
    auto first     = createStream({1, 2, 3});
    auto grouped   = createStream({4, 5, 6}, false, false, 2, {}, RoleType::PREFILL);
    auto waiting   = createStream({7, 8, 9});
    installReadinessAllocator([](const MallocInfo&) { return nullptr; });
    ASSERT_TRUE(scheduler->enqueue(first).ok());
    ASSERT_EQ(scheduler->enqueueGroup({grouped}).first, (std::vector<bool>{true}));
    RunningPrefillWorkers workers(*scheduler);

    ASSERT_TRUE(workers.waitForCandidate());
    auto running = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(running);
    ASSERT_EQ(running->streams, (std::list<GenerateStreamPtr>{first}));
    ASSERT_TRUE(scheduler->enqueue(waiting).ok());
    EXPECT_FALSE(workers.waitForCandidate());

    first->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*running));
    ASSERT_TRUE(workers.waitForCandidate());
    auto next = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(next);
    EXPECT_EQ(next->streams, (std::list<GenerateStreamPtr>{grouped}));
    EXPECT_TRUE(next->serial);
    EXPECT_TRUE(next->grouped);
    for (const auto& stream : next->streams) {
        stream->reportEvent(StreamEvents::GenerateDone);
    }
    scheduler->completeQueuedPrefill(std::move(*next));

    ASSERT_TRUE(workers.waitForCandidate());
    auto last = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(last);
    EXPECT_EQ(last->streams, (std::list<GenerateStreamPtr>{waiting}));
    for (const auto& stream : last->streams) {
        stream->reportEvent(StreamEvents::GenerateDone);
    }
    scheduler->completeQueuedPrefill(std::move(*last));
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillPipelineLetsGroupProceedAfterOrdinaryAllocationRetry) {
    auto              scheduler = createScheduler(1, 1, 0, true);
    auto              first     = createStream({1, 2, 3}, false, false, 1, {}, RoleType::PREFILL);
    auto              waiting_a = createStream({4, 5, 6}, false, false, 1, {}, RoleType::PREFILL);
    auto              waiting_b = createStream({7, 8, 9}, false, false, 1, {}, RoleType::PREFILL);
    auto              group     = createStream({10, 11, 12}, false, false, 1, {}, RoleType::PREFILL);
    std::atomic<int>  ordinary_attempts{0};
    std::promise<int> attempts_before_group;
    auto              observed = attempts_before_group.get_future();
    installReadinessAllocator([](const MallocInfo&) { return nullptr; });
    ON_CALL(*mock_allocator_, initMallocForCommonLen(testing::_))
        .WillByDefault(testing::Invoke([&](const MallocInfo& info) {
            if (info.request_id == waiting_a->streamId() || info.request_id == waiting_b->streamId()) {
                ++ordinary_attempts;
                return MallocResult{false, 0, 0, MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED};
            }
            if (info.request_id == group->streamId()) {
                attempts_before_group.set_value(ordinary_attempts.load());
            }
            return real_allocator_->initMallocForCommonLen(info);
        }));
    RunningPrefillWorkers workers(*scheduler);
    ASSERT_EQ(scheduler->enqueueGroup({first}).first, (std::vector<bool>{true}));
    ASSERT_TRUE(workers.waitForCandidate());
    auto running = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(running);
    auto complete_first = c10::make_scope_exit([&] {
        first->reportEvent(StreamEvents::GenerateDone);
        scheduler->completeQueuedPrefill(std::move(*running));
    });
    ASSERT_EQ(running->streams, (std::list<GenerateStreamPtr>{first}));
    ASSERT_TRUE(scheduler->enqueue(waiting_a).ok());
    ASSERT_TRUE(scheduler->enqueue(waiting_b).ok());
    ASSERT_EQ(scheduler->enqueueGroup({group}).first, (std::vector<bool>{true}));
    first->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*running));
    complete_first.release();

    ASSERT_EQ(observed.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_EQ(observed.get(), 1);
    ASSERT_TRUE(workers.waitForCandidate());
    auto next = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(next);
    EXPECT_TRUE(next->grouped);
    EXPECT_EQ(next->streams, (std::list<GenerateStreamPtr>{group}));
    for (const auto& stream : next->streams) {
        stream->reportEvent(StreamEvents::GenerateDone);
    }
    scheduler->completeQueuedPrefill(std::move(*next));
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillPipelineAdmitsOrdinaryWhileGroupWaitsForCache) {
    auto               scheduler = createScheduler(2, 4, 0, true);
    auto               loading   = createStream({1, 2, 3}, /*reuse_cache=*/true);
    auto               following = createStream({4, 5, 6});
    auto               ordinary  = createStream({7, 8, 9});
    auto               context   = makeControlledAllocatorContext();
    std::promise<void> group_started;
    auto               started = group_started.get_future();
    installReadinessAllocator([&](const MallocInfo& info) -> std::shared_ptr<AsyncContext> {
        if (info.request_id == loading->streamId()) {
            group_started.set_value();
            return context;
        }
        return nullptr;
    });
    RunningPrefillWorkers workers(*scheduler);
    auto                  unblock_group = c10::make_scope_exit([&] { context->completeTransfers(1, true); });
    ASSERT_EQ(scheduler->enqueueGroup({loading}).first, (std::vector<bool>{true}));
    ASSERT_EQ(started.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    ASSERT_EQ(scheduler->enqueueGroup({following}).first, (std::vector<bool>{true}));
    ASSERT_TRUE(scheduler->enqueue(ordinary).ok());
    ASSERT_TRUE(workers.waitForCandidate());
    auto batch = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch);
    EXPECT_FALSE(batch->grouped);
    EXPECT_EQ(batch->streams, (std::list<GenerateStreamPtr>{ordinary}));
    EXPECT_EQ(loading->getStatus(), StreamState::LOADING_CACHE);
    for (const auto& stream : batch->streams) {
        stream->reportEvent(StreamEvents::GenerateDone);
    }
    scheduler->completeQueuedPrefill(std::move(*batch));
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillPipelineLoadsLateRequestWithFullCandidate) {
    auto scheduler = createScheduler(1, 0, 0, true);
    auto a         = createStream({1, 2, 3});
    auto b         = createStream({4, 5, 6});
    auto c         = createStream({7, 8, 9});
    auto late      = createStream({10, 11, 12}, /*reuse_cache=*/true);
    auto context   = makeControlledAllocatorContext();
    installReadinessAllocator(
        [context, late](const MallocInfo& info) { return info.request_id == late->streamId() ? context : nullptr; });

    struct Workers {
        FIFOScheduler& scheduler;
        std::thread    scheduling;
        std::thread    loading;
        ~Workers() {
            EXPECT_TRUE(scheduler.stop().ok());
            scheduling.join();
            loading.join();
            EXPECT_TRUE(scheduler.finalizeStop().ok());
        }
    } workers{*scheduler, std::thread([&] { scheduler->runPrefillScheduling(); }), std::thread([&] {
                  scheduler->runPrefillLoad();
              })};
    const auto wait_for_queued = [&](size_t depth) {
        std::unique_lock<std::mutex> lock(scheduler->prefill_queue_mutex_);
        return scheduler->prefill_queue_changed_.wait_for(
            lock, std::chrono::seconds(5), [&] { return scheduler->prefill_queue_.size() == depth; });
    };

    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_TRUE(wait_for_queued(1));
    auto executing = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(executing);
    EXPECT_EQ(executing->streams, (std::list<GenerateStreamPtr>{a}));
    EXPECT_TRUE(scheduler->enqueue(b).ok());
    ASSERT_TRUE(wait_for_queued(1));
    ASSERT_TRUE(scheduler->enqueue(c).ok());
    ASSERT_TRUE(scheduler->enqueue(late).ok());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (late->getStatus() == StreamState::WAITING && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(late->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_TRUE(a->hasPendingAsyncBookkeeping());
    a->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*executing));
    EXPECT_TRUE(context->completeTransfers(1, true));

    auto next = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(next);
    EXPECT_EQ(next->streams, (std::list<GenerateStreamPtr>{b}));
    ASSERT_TRUE(wait_for_queued(1));
    auto following = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(following);
    EXPECT_EQ(following->streams, (std::list<GenerateStreamPtr>{c}));
    ASSERT_TRUE(wait_for_queued(1));
    auto last = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(last);
    EXPECT_EQ(last->streams, (std::list<GenerateStreamPtr>{late}));
    for (const auto& stream : {b, c, late}) {
        stream->reportEvent(StreamEvents::GenerateDone);
    }
    scheduler->completeQueuedPrefill(std::move(*next));
    scheduler->completeQueuedPrefill(std::move(*following));
    scheduler->completeQueuedPrefill(std::move(*last));
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillPipelineCompletionWakesLoadWorkerBeforeFallbackPoll) {
    auto scheduler = createScheduler(2, 0, 0, true);
    auto a         = createStream({1, 2, 3});
    auto b         = createStream({4, 5, 6});
    auto late      = createStream({7, 8, 9}, /*reuse_cache=*/true);
    auto context   = makeControlledAllocatorContext();
    installReadinessAllocator(
        [context, late](const MallocInfo& info) { return info.request_id == late->streamId() ? context : nullptr; });

    struct Workers {
        FIFOScheduler& scheduler;
        std::thread    scheduling;
        std::thread    loading;
        ~Workers() {
            EXPECT_TRUE(scheduler.stop().ok());
            scheduling.join();
            loading.join();
            EXPECT_TRUE(scheduler.finalizeStop().ok());
        }
    } workers{*scheduler, std::thread([&] { scheduler->runPrefillScheduling(); }), std::thread([&] {
                  scheduler->runPrefillLoad(std::chrono::minutes(1));
              })};

    const auto wait_for_head = [&](const std::list<GenerateStreamPtr>& expected) {
        std::unique_lock<std::mutex> lock(scheduler->prefill_queue_mutex_);
        return scheduler->prefill_queue_changed_.wait_for(lock, std::chrono::seconds(5), [&] {
            return !scheduler->prefill_queue_.empty() && scheduler->prefill_queue_.front().streams == expected;
        });
    };
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_TRUE(wait_for_head({a}));
    auto executing = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(executing);
    ASSERT_TRUE(scheduler->enqueue(b).ok());
    ASSERT_TRUE(wait_for_head({b}));
    ASSERT_TRUE(scheduler->enqueue(late).ok());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (late->getStatus() == StreamState::WAITING && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(late->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_TRUE(context->completeTransfers(1, true));
    ASSERT_TRUE(wait_for_head({b, late}));
    EXPECT_TRUE(a->hasPendingAsyncBookkeeping());

    auto next = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(next);
    EXPECT_EQ(next->streams, (std::list<GenerateStreamPtr>{b, late}));
    for (const auto& stream : {a, b, late}) {
        stream->reportEvent(StreamEvents::GenerateDone);
    }
    scheduler->completeQueuedPrefill(std::move(*executing));
    scheduler->completeQueuedPrefill(std::move(*next));
}

TEST_F(FIFOSchedulerAsyncCacheTest, ReadyRequestJoinsCandidateWhileNextInitializationIsBlocked) {
    auto               scheduler = createScheduler(2, 0, 0, true);
    auto               a         = createStream({1, 2, 3});
    auto               b         = createStream({4, 5, 6});
    auto               ready     = createStream({7, 8, 9});
    auto               slow      = createStream({10, 11, 12});
    std::promise<void> slow_entered;
    std::promise<void> release_slow;
    auto               slow_gate = release_slow.get_future();
    installReadinessAllocator([&](const MallocInfo& info) -> std::shared_ptr<AsyncContext> {
        if (info.request_id == slow->streamId()) {
            slow_entered.set_value();
            slow_gate.wait();
        }
        return nullptr;
    });
    RunningPrefillWorkers workers(*scheduler, std::chrono::seconds(30));
    const auto            wait_for_head = [&](const std::list<GenerateStreamPtr>& expected) {
        std::unique_lock<std::mutex> lock(scheduler->prefill_queue_mutex_);
        return scheduler->prefill_queue_changed_.wait_for(lock, std::chrono::seconds(2), [&] {
            return !scheduler->prefill_queue_.empty() && scheduler->prefill_queue_.front().streams == expected;
        });
    };

    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_TRUE(wait_for_head({a}));
    auto executing = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(executing);
    auto complete_a = c10::make_scope_exit([&] {
        a->reportEvent(StreamEvents::GenerateDone);
        scheduler->completeQueuedPrefill(std::move(*executing));
    });
    ASSERT_TRUE(scheduler->enqueue(b).ok());
    ASSERT_TRUE(wait_for_head({b}));
    auto release_on_exit = c10::make_scope_exit([&] { release_slow.set_value(); });
    {
        // Put both rows in a single worker pass in a known order.
        std::lock_guard<std::mutex> lock(scheduler->lock_);
        scheduler->waiting_streams_.push_back(ready);
        scheduler->waiting_streams_.push_back(slow);
        scheduler->dispatchPrefillLoads();
    }
    ASSERT_EQ(slow_entered.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
    ASSERT_TRUE(wait_for_head({b, ready}));
    auto next = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(next);
    auto complete_b = c10::make_scope_exit([&] {
        b->reportEvent(StreamEvents::GenerateDone);
        ready->reportEvent(StreamEvents::GenerateDone);
        scheduler->completeQueuedPrefill(std::move(*next));
    });
    EXPECT_EQ(next->streams, (std::list<GenerateStreamPtr>{b, ready}));
    EXPECT_TRUE(a->hasPendingAsyncBookkeeping());

    release_slow.set_value();
    release_on_exit.release();
    ASSERT_TRUE(wait_for_head({slow}));
    auto following = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(following);
    slow->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*following));
}

TEST_F(FIFOSchedulerAsyncCacheTest, CompletedHostLoadJoinsCandidateBeforeStartingNewAllocation) {
    auto               scheduler  = createScheduler(2, 0, 0, true);
    auto               a          = createStream({1, 2, 3});
    auto               b          = createStream({4, 5, 6});
    auto               ready      = createStream({7, 8, 9}, /*reuse_cache=*/true);
    auto               gate_row   = createStream({13, 14, 15}, /*reuse_cache=*/true);
    auto               ready_load = makeControlledAllocatorContext();
    auto               gate_load  = makeControlledAllocatorContext();
    std::promise<void> gate_entered;
    std::promise<void> release_gate;
    auto               gate = release_gate.get_future();
    auto               slow = createStream({10, 11, 12});
    std::promise<void> slow_entered;
    std::promise<void> release_slow;
    auto               slow_gate = release_slow.get_future();
    installReadinessAllocator([&](const MallocInfo& info) -> std::shared_ptr<AsyncContext> {
        if (info.request_id == ready->streamId()) {
            return ready_load;
        }
        if (info.request_id == gate_row->streamId()) {
            gate_entered.set_value();
            gate.wait();
            return gate_load;
        }
        if (info.request_id == slow->streamId()) {
            slow_entered.set_value();
            slow_gate.wait();
        }
        return nullptr;
    });
    // Polling must not make the old completion ordering pass by accident.
    RunningPrefillWorkers workers(
        *scheduler, std::chrono::seconds(30), std::chrono::milliseconds(100), std::chrono::seconds(30));
    const auto wait_for_head = [&](const std::list<GenerateStreamPtr>& expected) {
        std::unique_lock<std::mutex> lock(scheduler->prefill_queue_mutex_);
        return scheduler->prefill_queue_changed_.wait_for(lock, std::chrono::seconds(2), [&] {
            return !scheduler->prefill_queue_.empty() && scheduler->prefill_queue_.front().streams == expected;
        });
    };

    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_TRUE(wait_for_head({a}));
    auto executing = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(executing);
    auto complete_a = c10::make_scope_exit([&] {
        a->reportEvent(StreamEvents::GenerateDone);
        scheduler->completeQueuedPrefill(std::move(*executing));
    });
    ASSERT_TRUE(scheduler->enqueue(b).ok());
    ASSERT_TRUE(wait_for_head({b}));
    bool gate_released   = false;
    auto release_on_exit = c10::make_scope_exit([&] {
        release_slow.set_value();
        if (!gate_released) {
            release_gate.set_value();
        }
        gate_load->completeTransfers(1, true);
    });
    {
        // Process the host load first so its callback is registered before the gate.
        std::lock_guard<std::mutex> lock(scheduler->lock_);
        scheduler->waiting_streams_.push_back(ready);
        scheduler->waiting_streams_.push_back(gate_row);
        scheduler->waiting_streams_.push_back(slow);
        scheduler->dispatchPrefillLoads();
    }
    ASSERT_EQ(gate_entered.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
    ASSERT_TRUE(ready_load->completeTransfers(1, true));
    release_gate.set_value();
    gate_released = true;
    ASSERT_EQ(slow_entered.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
    ASSERT_TRUE(wait_for_head({b, ready}));
    auto next = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(next);
    auto complete_b = c10::make_scope_exit([&] {
        b->reportEvent(StreamEvents::GenerateDone);
        ready->reportEvent(StreamEvents::GenerateDone);
        scheduler->completeQueuedPrefill(std::move(*next));
    });
    EXPECT_EQ(next->streams, (std::list<GenerateStreamPtr>{b, ready}));
    EXPECT_TRUE(a->hasPendingAsyncBookkeeping());

    release_slow.set_value();
    release_on_exit.release();
    ASSERT_TRUE(gate_load->completeTransfers(1, true));
    for (const auto& stream : {slow, gate_row}) {
        stream->reportError(ErrorCode::CANCELLED, "test complete");
    }
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillWaitsForCapacityWithoutRetryingOnCachePolls) {
    for (const bool with_notification : {false, true}) {
        SCOPED_TRACE(with_notification);
        auto scheduler = createScheduler(2, 0, 0, true);
        if (with_notification) {
            scheduler->subscribePrefillCapacityChanges();
        }
        auto candidate = createStream({31, 32, 33});
        auto pool      = cache_manager_->coordinator_manager_->groupBlockPools().front();
        auto blocks    = pool->malloc(pool->freeBlocksNum());
        ASSERT_TRUE(blocks);
        ASSERT_GT(blocks->size(), 3u);
        pool->incRef(*blocks);
        auto        unpin_request = c10::make_scope_exit([&] { pool->decRef(*blocks); });
        BlockIdList connector_pages(blocks->begin(), blocks->begin() + 3);
        auto        pd_pin = pool->pinReferences(connector_pages, DeviceBlockRefType::PD_CONNECTOR);

        installReadinessAllocator([](const MallocInfo&) -> std::shared_ptr<AsyncContext> { return {}; });
        auto restore_allocator = c10::make_scope_exit([&] { cache_manager_->coordinator_manager_ = real_allocator_; });
        std::atomic<int>   attempts{0};
        std::promise<void> retry;
        auto               retry_seen = retry.get_future();
        ON_CALL(*mock_allocator_, initMallocForCommonLen(testing::_)).WillByDefault([&](const MallocInfo& info) {
            if (attempts.fetch_add(1) == 1) {
                retry.set_value();
            }
            return real_allocator_->initMallocForCommonLen(info);
        });

        RunningPrefillWorkers workers(*scheduler,
                                      std::chrono::milliseconds(3),
                                      with_notification ? std::chrono::minutes(1) : std::chrono::milliseconds(100));
        ASSERT_TRUE(scheduler->enqueue(candidate).ok());
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        bool       parked   = false;
        while (!parked && std::chrono::steady_clock::now() < deadline) {
            {
                std::lock_guard<std::mutex> lock(scheduler->lock_);
                parked = !scheduler->prefill_kv_waiting_streams_.empty();
            }
            if (!parked) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        ASSERT_TRUE(parked);
        if (with_notification) {
            ASSERT_EQ(attempts.load(), 1);
            EXPECT_EQ(retry_seen.wait_for(std::chrono::milliseconds(25)), std::future_status::timeout);
        }

        pool->decRef(*blocks);
        unpin_request.release();
        pd_pin.reset();
        ASSERT_TRUE(workers.waitForCandidate());
        auto batch = scheduler->claimQueuedPrefill();
        ASSERT_TRUE(batch);
        EXPECT_EQ(batch->streams, (std::list<GenerateStreamPtr>{candidate}));
        EXPECT_GE(attempts.load(), 2);
        candidate->reportEvent(StreamEvents::GenerateDone);
        scheduler->completeQueuedPrefill(std::move(*batch));
    }
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillGroupEnqueueRejectedAfterStopWithPipelineOnOrOff) {
    for (bool enabled : {false, true}) {
        SCOPED_TRACE(enabled);
        ModelConfig model;
        model.max_seq_len = 8192;
        RuntimeConfig runtime;
        runtime.max_generate_batch_size                        = 1;
        runtime.fifo_scheduler_config.prefill_async_scheduling = enabled;
        PDSepConfig pd;
        pd.role_type = RoleType::PREFILL;
        FIFOScheduler scheduler(runtime, model, pd, ParallelismConfig{}, cache_manager_);
        ASSERT_TRUE(scheduler.stop().ok());
        auto single = createStream({1, 2, 3});
        EXPECT_TRUE(absl::IsCancelled(scheduler.enqueue(single)));
        EXPECT_TRUE(single->hasError());
        for (size_t count : {1, 2}) {
            std::vector<GenerateStreamPtr> group;
            for (size_t row = 0; row < count; ++row) {
                group.push_back(createStream({4, 5, 6}));
            }
            EXPECT_EQ(scheduler.enqueueGroup(group).first, std::vector<bool>(count, false));
            for (const auto& member : group) {
                EXPECT_TRUE(member->hasError());
                EXPECT_EQ(member->getStatus(), StreamState::FINISHED);
            }
        }
        EXPECT_TRUE(scheduler.empty());
        EXPECT_TRUE(scheduler.finalizeStop().ok());
    }
}

TEST_F(FIFOSchedulerAsyncCacheTest, LastPdReferenceWakesActualPrefillAllocationBeforePoll) {
    for (const bool grouped : {false, true}) {
        SCOPED_TRACE(grouped);
        auto scheduler = createScheduler(2, 0, 0, true);
        scheduler->subscribePrefillCapacityChanges();
        auto candidate    = createStream({31, 32, 33});
        auto other_waiter = grouped ? nullptr : createStream({1, 2, 3, 4, 5, 6, 7});
        auto pool         = cache_manager_->coordinator_manager_->groupBlockPools().front();
        auto allocated    = pool->malloc(pool->freeBlocksNum());
        // A three-token request consumes two pages; the pool retains one reserve page.
        constexpr size_t connector_pages = 3;
        ASSERT_TRUE(allocated && allocated->size() > connector_pages);
        pool->incRef(*allocated);
        BlockIdList held_by_connector(allocated->begin(), allocated->begin() + connector_pages);
        BlockIdList reserved(allocated->begin() + connector_pages, allocated->end());
        bool        request_released    = false;
        auto        release_allocations = c10::make_scope_exit([&] {
            if (!request_released) {
                pool->decRef(held_by_connector);
            }
            pool->decRef(reserved);
        });
        auto        connector           = pool->pinReferences(held_by_connector, DeviceBlockRefType::PD_CONNECTOR);

        installReadinessAllocator([](const MallocInfo&) -> std::shared_ptr<AsyncContext> { return {}; });
        std::promise<MallocStatus> first_attempt;
        auto                       initial_attempt = first_attempt.get_future();
        std::atomic<int>           attempts{0};
        std::promise<void>         return_initial_failure;
        auto                       return_gate = return_initial_failure.get_future();
        ON_CALL(*mock_allocator_, initMallocForCommonLen(testing::_)).WillByDefault([&](const MallocInfo& info) {
            auto result = real_allocator_->initMallocForCommonLen(info);
            if (info.request_id == candidate->streamId() && attempts.fetch_add(1) == 0) {
                first_attempt.set_value(result.status);
                // For ordinary loads, publish the release before the failed
                // allocator result can be handed back to the Scheduler.
                if (!grouped) {
                    EXPECT_EQ(return_gate.wait_for(std::chrono::seconds(5)), std::future_status::ready);
                }
            }
            return result;
        });

        struct Workers {
            FIFOScheduler& scheduler;
            std::thread    scheduling;
            std::thread    loading;
            ~Workers() {
                EXPECT_TRUE(scheduler.stop().ok());
                scheduling.join();
                loading.join();
                EXPECT_TRUE(scheduler.finalizeStop().ok());
            }
        };
        {
            Workers workers{*scheduler,
                            std::thread([&] { scheduler->runPrefillScheduling(std::chrono::minutes(1)); }),
                            std::thread([&] { scheduler->runPrefillLoad(std::chrono::minutes(1)); })};
            auto    release_on_exit = c10::make_scope_exit([&] { return_initial_failure.set_value(); });
            if (grouped) {
                ASSERT_EQ(scheduler->enqueueGroup({candidate}).first, (std::vector<bool>{true}));
            } else {
                ASSERT_TRUE(scheduler->enqueue(other_waiter).ok());
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                bool       parked   = false;
                while (!parked && std::chrono::steady_clock::now() < deadline) {
                    {
                        std::lock_guard<std::mutex> lock(scheduler->lock_);
                        parked = !scheduler->prefill_kv_waiting_streams_.empty()
                                 && scheduler->prefill_kv_waiting_streams_.front() == other_waiter;
                    }
                    if (!parked) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                ASSERT_TRUE(parked);
                ASSERT_TRUE(scheduler->enqueue(candidate).ok());
            }
            constexpr auto timeout = std::chrono::seconds(5);
            ASSERT_EQ(initial_attempt.wait_for(timeout), std::future_status::ready);
            ASSERT_EQ(initial_attempt.get(), MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED);
            if (grouped) {
                std::lock_guard<std::mutex> lock(scheduler->lock_);
                ASSERT_TRUE(scheduler->prefill_group_waiting_for_capacity_);
            }

            pool->decRef(held_by_connector);
            request_released = true;
            EXPECT_EQ(pool->freeBlocksNum(), 0u);
            EXPECT_EQ(attempts.load(), 1);
            EXPECT_EQ(candidate->getStatus(), StreamState::WAITING);

            connector.reset();
            if (other_waiter) {
                // The scheduler spends the wakeup on the existing waiter,
                // which needs more pages than were released. The smaller
                // request's failed allocation has not been published yet.
                const auto deadline = std::chrono::steady_clock::now() + timeout;
                bool       reissued = false;
                while (!reissued && std::chrono::steady_clock::now() < deadline) {
                    {
                        std::lock_guard<std::mutex> lock(scheduler->prefill_load_mutex_);
                        const auto&                 jobs = scheduler->prefill_load_jobs_;
                        reissued = std::find(jobs.begin(), jobs.end(), other_waiter) != jobs.end();
                    }
                    if (!reissued) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                ASSERT_TRUE(reissued);
            }
            return_initial_failure.set_value();
            release_on_exit.release();
            {
                std::unique_lock<std::mutex> lock(scheduler->prefill_queue_mutex_);
                ASSERT_TRUE(scheduler->prefill_queue_changed_.wait_for(lock, timeout, [&] {
                    return !scheduler->prefill_queue_.empty()
                           && scheduler->prefill_queue_.front().streams == std::list<GenerateStreamPtr>{candidate};
                }));
            }
            EXPECT_EQ(attempts.load(), 2);
            const auto& row    = candidate->kvCache().cacheResource(0);
            const auto& blocks = row.blocks(cache_config_.topology().groups().front().tag);
            EXPECT_EQ(blocks.size(), 2u);
            for (auto block : blocks) {
                EXPECT_THAT(held_by_connector, testing::Contains(block));
            }
            EXPECT_EQ(pool->freeBlocksNum(), 1u);
            auto ready = scheduler->claimQueuedPrefill();
            ASSERT_TRUE(ready);
            EXPECT_EQ(ready->grouped, grouped);
            candidate->reportEvent(StreamEvents::GenerateDone);
            scheduler->completeQueuedPrefill(std::move(*ready));
        }
        cache_manager_->coordinator_manager_ = real_allocator_;
    }
}

TEST_F(FIFOSchedulerAsyncCacheTest, CancelledUnclaimedReadyRequestWakesBlockedLoad) {
    auto scheduler = createScheduler(2, 0, 0, true);
    scheduler->subscribePrefillCapacityChanges();
    auto ready = createStream({11, 12, 13, 14, 15});
    ready->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(ready->moveToNext(), StreamState::RUNNING);
    ASSERT_TRUE(ready->tryHoldPrefillResources());
    scheduler->cache_ready_streams_.push_back(ready);

    auto pool     = cache_manager_->coordinator_manager_->groupBlockPools().front();
    auto reserved = pool->malloc(pool->freeBlocksNum());
    ASSERT_TRUE(reserved && !reserved->empty());
    pool->incRef(*reserved);
    auto release_reserved = c10::make_scope_exit([&] { pool->decRef(*reserved); });
    auto blocked          = createStream({31, 32, 33});
    installReadinessAllocator([](const MallocInfo&) -> std::shared_ptr<AsyncContext> { return {}; });
    std::promise<MallocStatus> first_attempt;
    auto                       initial_attempt = first_attempt.get_future();
    std::atomic<int>           attempts{0};
    ON_CALL(*mock_allocator_, initMallocForCommonLen(testing::_)).WillByDefault([&](const MallocInfo& info) {
        auto result = real_allocator_->initMallocForCommonLen(info);
        if (attempts.fetch_add(1) == 0) {
            first_attempt.set_value(result.status);
        }
        return result;
    });

    ASSERT_TRUE(scheduler->enqueue(blocked).ok());
    {
        std::lock_guard<std::mutex> lock(scheduler->lock_);
        scheduler->dispatchPrefillLoads();
    }
    struct Workers {
        FIFOScheduler& scheduler;
        std::thread    loading;
        std::thread    scheduling;
        ~Workers() {
            EXPECT_TRUE(scheduler.stop().ok());
            loading.join();
            if (scheduling.joinable()) {
                scheduling.join();
            }
            EXPECT_TRUE(scheduler.finalizeStop().ok());
        }
    } workers{*scheduler, std::thread([&] { scheduler->runPrefillLoad(std::chrono::minutes(1)); }), {}};

    constexpr auto timeout = std::chrono::seconds(5);
    ASSERT_EQ(initial_attempt.wait_for(timeout), std::future_status::ready);
    ASSERT_EQ(initial_attempt.get(), MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED);
    ASSERT_EQ(pool->freeBlocksNum(), 0u);
    ready->reportError(ErrorCode::CANCELLED, "cancel ready request");
    ASSERT_EQ(pool->freeBlocksNum(), 0u);
    workers.scheduling = std::thread([&] { scheduler->runPrefillScheduling(std::chrono::minutes(1)); });

    {
        std::unique_lock<std::mutex> lock(scheduler->prefill_queue_mutex_);
        ASSERT_TRUE(scheduler->prefill_queue_changed_.wait_for(lock, timeout, [&] {
            return !scheduler->prefill_queue_.empty()
                   && scheduler->prefill_queue_.front().streams == std::list<GenerateStreamPtr>{blocked};
        }));
    }
    EXPECT_EQ(ready->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(attempts.load(), 2);
    EXPECT_EQ(pool->freeBlocksNum(), 1u);
    auto batch = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch);
    blocked->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*batch));
}

TEST_F(FIFOSchedulerAsyncCacheTest, PrefillPipelineReplacesCancelledCandidateBeforeClaim) {
    std::atomic<bool> c3_waiting_for_pages{false};
    std::atomic<bool> c2_pages_released{false};
    auto              scheduler = createScheduler(/*max_generate_batch_size=*/2, 0, 0, true);
    auto              a         = createStream({1, 2, 3});
    auto              b1        = createStream({4, 5, 6});
    auto              c2        = createStream({13, 14, 15}, /*reuse_cache=*/true);
    auto              c3        = createStream({16, 17, 18});
    auto              context   = makeControlledAllocatorContext();
    installReadinessAllocator(
        [context, c2](const MallocInfo& info) { return info.request_id == c2->streamId() ? context : nullptr; });

    EXPECT_CALL(*mock_allocator_, free(testing::_)).Times(testing::AnyNumber());
    EXPECT_CALL(*mock_allocator_, initMallocForCommonLen(testing::_)).Times(testing::AnyNumber());
    EXPECT_CALL(*mock_allocator_, free(testing::Field(&FreeInfo::request_id, c2->streamId())))
        .WillOnce(testing::Invoke([&](const FreeInfo& info) {
            real_allocator_->free(info);
            c2_pages_released.store(true);
        }));
    EXPECT_CALL(*mock_allocator_, initMallocForCommonLen(testing::Field(&MallocInfo::request_id, c3->streamId())))
        .WillRepeatedly(testing::Invoke([&](const MallocInfo& info) {
            if (!c2_pages_released.load()) {
                c3_waiting_for_pages.store(true);
                return MallocResult{false, 0, 0, MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED};
            }
            return real_allocator_->initMallocForCommonLen(info);
        }));

    struct Workers {
        FIFOScheduler& scheduler;
        std::thread    scheduling;
        std::thread    loading;
        ~Workers() {
            EXPECT_TRUE(scheduler.stop().ok());
            scheduling.join();
            loading.join();
            EXPECT_TRUE(scheduler.finalizeStop().ok());
        }
    } workers{*scheduler, std::thread([&] { scheduler->runPrefillScheduling(); }), std::thread([&] {
                  scheduler->runPrefillLoad();
              })};
    const auto wait_for_candidate = [&](size_t depth, const std::list<GenerateStreamPtr>& members) {
        std::unique_lock<std::mutex> lock(scheduler->prefill_queue_mutex_);
        return scheduler->prefill_queue_changed_.wait_for(lock, std::chrono::seconds(5), [&] {
            return scheduler->prefill_queue_.size() == depth && scheduler->prefill_queue_.back().streams == members;
        });
    };

    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_TRUE(wait_for_candidate(1, {a}));
    auto executing = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(executing);
    ASSERT_EQ(executing->streams, (std::list<GenerateStreamPtr>{a}));

    ASSERT_TRUE(scheduler->enqueue(b1).ok());
    ASSERT_TRUE(wait_for_candidate(1, {b1}));

    EXPECT_TRUE(scheduler->enqueue(c2).ok());
    EXPECT_TRUE(context->completeTransfers(1, true));
    const bool candidate_refreshed_while_a_is_running = wait_for_candidate(1, {b1, c2});
    bool       replacement_ready                      = false;
    if (candidate_refreshed_while_a_is_running) {
        EXPECT_TRUE(scheduler->enqueue(c3).ok());
        {
            std::unique_lock<std::mutex> lock(scheduler->prefill_queue_mutex_);
            EXPECT_TRUE(scheduler->prefill_queue_changed_.wait_for(
                lock, std::chrono::seconds(5), [&] { return c3_waiting_for_pages.load(); }));
        }
        c2->reportError(ErrorCode::CANCELLED, "Cancel queued row");
        std::unique_lock<std::mutex> lock(scheduler->prefill_queue_mutex_);
        replacement_ready = scheduler->prefill_queue_changed_.wait_for(lock, std::chrono::seconds(5), [&] {
            return scheduler->prefill_queue_.size() == 1
                   && scheduler->prefill_queue_.back().streams == std::list<GenerateStreamPtr>{b1, c3}
                   && c2_pages_released.load() && !c2->hasPendingAsyncBookkeeping();
        });
    }
    EXPECT_TRUE(a->hasPendingAsyncBookkeeping());
    a->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*executing));
    ASSERT_TRUE(candidate_refreshed_while_a_is_running);
    ASSERT_TRUE(replacement_ready);

    auto b = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(b);
    EXPECT_EQ(b->streams, (std::list<GenerateStreamPtr>{b1, c3}));
    for (const auto& stream : {b1, c3}) {
        stream->reportEvent(StreamEvents::GenerateDone);
    }
    scheduler->completeQueuedPrefill(std::move(*b));
    std::lock_guard<std::mutex> lock(scheduler->lock_);
    EXPECT_EQ(scheduler->pipeline_streams_, 0);
    EXPECT_EQ(scheduler->pipeline_inited_streams_, 0);
}

TEST_F(FIFOSchedulerAsyncCacheTest, ChunkedPipelineOverlapsH2DLoadAndCoalescesNextBatch) {
    ModelConfig model_config;
    model_config.max_seq_len                  = 64;
    model_config.attn_config.tokens_per_block = 2;
    RuntimeConfig runtime_config;
    runtime_config.max_generate_batch_size                        = 4;
    runtime_config.fifo_scheduler_config.prefill_async_scheduling = true;
    runtime_config.fifo_scheduler_config.prefill_chunk_size       = 4;
    runtime_config.fifo_scheduler_config.max_batch_tokens_size    = 16;
    runtime_config.fifo_scheduler_config.max_batch_kv_len         = 32;
    PDSepConfig pd_sep_config;
    pd_sep_config.role_type = RoleType::PREFILL;

    auto scheduler = std::make_shared<FIFOScheduler>(
        runtime_config, model_config, pd_sep_config, ParallelismConfig{}, cache_manager_);

    const auto make_chunk_stream = [&](const std::vector<int>& tokens, bool reuse_cache) {
        ResourceContext resource_context;
        resource_context.cache_manager         = cache_manager_;
        resource_context.reuse_cache           = reuse_cache;
        resource_context.role_type             = RoleType::PREFILL;
        auto query                             = std::make_shared<GenerateInput>();
        query->request_id                      = next_request_id_++;
        query->input_ids                       = torch::tensor(tokens, torch::kInt32);
        query->generate_config                 = std::make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->pd_separation  = true;
        query->generate_config->reuse_cache    = reuse_cache;
        return std::make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    };

    auto a       = make_chunk_stream({1, 2, 3, 4, 5, 6}, /*reuse_cache=*/false);
    auto b       = make_chunk_stream({11, 12, 13, 14, 15, 16}, /*reuse_cache=*/true);
    auto context = makeControlledAllocatorContext();
    installReadinessAllocator(
        [context, b](const MallocInfo& info) { return info.request_id == b->streamId() ? context : nullptr; });

    RunningPrefillWorkers workers(*scheduler);
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_TRUE(workers.waitForCandidate());

    // Claim A's first 4-token chunk (middle chunk: 4 of 6 tokens).
    auto batch1 = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch1);
    EXPECT_TRUE(batch1->has_chunk_continuation);
    ASSERT_EQ(batch1->streams, (std::list<GenerateStreamPtr>{a}));
    EXPECT_EQ(a->currentChunkLen(), 4);

    // While A's Chunk 0 is executing on GPU, enqueue B and verify PrefillLoadWorker
    // allocates KV and runs H2D load into cache_ready_streams_ without prematurely
    // sealing Batch 2 before A's chunk cursor advances.
    ASSERT_TRUE(scheduler->enqueue(b).ok());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (b->getStatus() != StreamState::LOADING_CACHE && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(b->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_TRUE(context->completeTransfers(1, true));

    bool b_ready = false;
    while (!b_ready && std::chrono::steady_clock::now() < deadline) {
        {
            std::lock_guard<std::mutex> lock(scheduler->lock_);
            std::lock_guard<std::mutex> queue_lock(scheduler->prefill_queue_mutex_);
            b_ready =
                scheduler->cache_ready_streams_ == std::list<GenerateStreamPtr>{b} && scheduler->prefill_queue_.empty();
        }
        if (!b_ready) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    ASSERT_TRUE(b_ready);

    // Complete A's Chunk 0 -> cursor advances to 4 (2 tokens remaining).
    a->advanceChunk();
    scheduler->completeQueuedPrefill(std::move(*batch1));

    // Batch 2 coalesces A's final 2 tokens + B's first 2 tokens into one 4-token chunk!
    ASSERT_TRUE(workers.waitForCandidate());
    auto batch2 = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch2);
    EXPECT_TRUE(batch2->has_chunk_continuation);
    ASSERT_EQ(batch2->streams, (std::list<GenerateStreamPtr>{a, b}));
    EXPECT_EQ(a->currentChunkLen(), 2);
    EXPECT_EQ(b->currentChunkLen(), 2);

    a->setIsContextStream(false);
    a->reportEvent(StreamEvents::GenerateDone);
    b->advanceChunk();
    scheduler->completeQueuedPrefill(std::move(*batch2));

    // Batch 3 finishes B's remaining 2 tokens (2 H2D reused + 2 in Batch 2 + 2 in Batch 3 = 6).
    ASSERT_TRUE(workers.waitForCandidate());
    auto batch3 = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch3);
    EXPECT_FALSE(batch3->has_chunk_continuation);
    ASSERT_EQ(batch3->streams, (std::list<GenerateStreamPtr>{b}));
    EXPECT_EQ(b->reuseLength(), 4);
    EXPECT_EQ(b->currentChunkLen(), 2);

    b->setIsContextStream(false);
    b->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*batch3));
    EXPECT_TRUE(scheduler->empty());
}

TEST_F(FIFOSchedulerAsyncCacheTest, ChunkedPipelineFinalChunkQueuesNextBatchWhileExecuting) {
    ModelConfig model_config;
    model_config.max_seq_len                  = 64;
    model_config.attn_config.tokens_per_block = 2;
    RuntimeConfig runtime_config;
    runtime_config.max_generate_batch_size                        = 4;
    runtime_config.fifo_scheduler_config.prefill_async_scheduling = true;
    runtime_config.fifo_scheduler_config.prefill_chunk_size       = 4;
    runtime_config.fifo_scheduler_config.max_batch_tokens_size    = 16;
    runtime_config.fifo_scheduler_config.max_batch_kv_len         = 32;
    PDSepConfig pd_sep_config;
    pd_sep_config.role_type = RoleType::PREFILL;

    auto scheduler = std::make_shared<FIFOScheduler>(
        runtime_config, model_config, pd_sep_config, ParallelismConfig{}, cache_manager_);

    const auto make_chunk_stream = [&](const std::vector<int>& tokens) {
        ResourceContext resource_context;
        resource_context.cache_manager         = cache_manager_;
        resource_context.role_type             = RoleType::PREFILL;
        auto query                             = std::make_shared<GenerateInput>();
        query->request_id                      = next_request_id_++;
        query->input_ids                       = torch::tensor(tokens, torch::kInt32);
        query->generate_config                 = std::make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->pd_separation  = true;
        return std::make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    };

    auto a  = make_chunk_stream({1, 2, 3, 4});
    auto b1 = make_chunk_stream({5, 6});
    auto b2 = make_chunk_stream({7, 8});

    RunningPrefillWorkers workers(*scheduler);
    ASSERT_TRUE(scheduler->enqueue(a).ok());
    ASSERT_TRUE(workers.waitForCandidate());
    auto batch1 = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch1);
    EXPECT_FALSE(batch1->has_chunk_continuation);
    ASSERT_EQ(batch1->streams, (std::list<GenerateStreamPtr>{a}));

    // While Batch 1 (final chunk) is executing, Batch 2 ({b1, b2}) must be prepared
    // and queued in prefill_queue_ immediately without waiting for Batch 1 completion.
    ASSERT_TRUE(scheduler->enqueue(b1).ok());
    ASSERT_TRUE(scheduler->enqueue(b2).ok());
    {
        std::unique_lock<std::mutex> lock(scheduler->prefill_queue_mutex_);
        ASSERT_TRUE(scheduler->prefill_queue_changed_.wait_for(lock, std::chrono::seconds(5), [&] {
            return scheduler->prefill_queue_.size() == 1
                   && scheduler->prefill_queue_.front().streams == std::list<GenerateStreamPtr>{b1, b2};
        }));
    }

    a->setIsContextStream(false);
    a->reportEvent(StreamEvents::GenerateDone);
    scheduler->completeQueuedPrefill(std::move(*batch1));

    auto batch2 = scheduler->claimQueuedPrefill();
    ASSERT_TRUE(batch2);
    EXPECT_EQ(batch2->streams, (std::list<GenerateStreamPtr>{b1, b2}));
    for (const auto& s : {b1, b2}) {
        s->setIsContextStream(false);
        s->reportEvent(StreamEvents::GenerateDone);
    }
    scheduler->completeQueuedPrefill(std::move(*batch2));
    EXPECT_TRUE(scheduler->empty());
}

TEST_F(FIFOSchedulerAsyncCacheTest, ChunkedPipelineUsesMaxBatchKvLenForConcurrentLoadWave) {
    ModelConfig model_config;
    model_config.max_seq_len                  = 16;
    model_config.attn_config.tokens_per_block = 2;
    RuntimeConfig runtime_config;
    runtime_config.max_generate_batch_size                        = 4;
    runtime_config.fifo_scheduler_config.prefill_async_scheduling = true;
    runtime_config.fifo_scheduler_config.prefill_chunk_size       = 8;
    runtime_config.fifo_scheduler_config.max_batch_tokens_size    = 8;
    runtime_config.fifo_scheduler_config.max_batch_kv_len         = 20;
    PDSepConfig pd_sep_config;
    pd_sep_config.role_type = RoleType::PREFILL;

    auto scheduler = std::make_shared<FIFOScheduler>(
        runtime_config, model_config, pd_sep_config, ParallelismConfig{}, cache_manager_);

    const auto make_chunk_stream = [&](int len) {
        ResourceContext resource_context;
        resource_context.cache_manager         = cache_manager_;
        resource_context.reuse_cache           = true;
        resource_context.role_type             = RoleType::PREFILL;
        auto query                             = std::make_shared<GenerateInput>();
        query->request_id                      = next_request_id_++;
        query->input_ids                       = torch::tensor(std::vector<int>(len, 1), torch::kInt32);
        query->generate_config                 = std::make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->pd_separation  = true;
        query->generate_config->reuse_cache    = true;
        return std::make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    };

    // Both loads fit the 16-token query budget and max_batch_kv_len, even
    // though max_batch_tokens_size is 8.
    auto s1   = make_chunk_stream(8);
    auto s2   = make_chunk_stream(8);
    auto ctx1 = makeControlledAllocatorContext();
    auto ctx2 = makeControlledAllocatorContext();
    installReadinessAllocator([&](const MallocInfo& info) -> std::shared_ptr<AsyncContext> {
        return info.request_id == s1->streamId() ? ctx1 : ctx2;
    });

    RunningPrefillWorkers workers(*scheduler);
    ASSERT_TRUE(scheduler->enqueue(s1).ok());
    ASSERT_TRUE(scheduler->enqueue(s2).ok());

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while ((s1->getStatus() != StreamState::LOADING_CACHE || s2->getStatus() != StreamState::LOADING_CACHE)
           && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(s1->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_EQ(s2->getStatus(), StreamState::LOADING_CACHE);

    ASSERT_TRUE(ctx1->completeTransfers(1, true));
    ASSERT_TRUE(ctx2->completeTransfers(1, true));

    // Drain both 6-token streams with an 8-token chunk budget.
    for (int step = 0; step < 2; ++step) {
        ASSERT_TRUE(workers.waitForCandidate());
        auto batch = scheduler->claimQueuedPrefill();
        ASSERT_TRUE(batch);
        for (const auto& s : batch->streams) {
            if (s->isMiddleChunk()) {
                s->advanceChunk();
            } else {
                s->setIsContextStream(false);
                s->reportEvent(StreamEvents::GenerateDone);
            }
        }
        scheduler->completeQueuedPrefill(std::move(*batch));
    }
    EXPECT_TRUE(scheduler->empty());
}

}  // namespace rtp_llm
