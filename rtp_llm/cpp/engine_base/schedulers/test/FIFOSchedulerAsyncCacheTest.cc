#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "torch/all.h"
#include "gmock/gmock-actions.h"
#include "gmock/gmock-function-mocker.h"
#include "gtest/gtest.h"

#define private public
#define protected public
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
                                                   size_t max_batch_tokens_without_cache = 0) {
        ModelConfig model_config;
        model_config.max_seq_len = 8192;
        RuntimeConfig runtime_config;
        runtime_config.max_generate_batch_size                              = max_generate_batch_size;
        runtime_config.fifo_scheduler_config.max_batch_tokens_size          = 8192;
        runtime_config.fifo_scheduler_config.max_inited_kv_cache_streams    = max_inited_kv_cache_streams;
        runtime_config.fifo_scheduler_config.max_batch_tokens_without_cache = max_batch_tokens_without_cache;
        PDSepConfig         pd_sep_config;
        ParallelismConfig   parallelism_config;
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

TEST_F(FIFOSchedulerAsyncCacheTest, testEvaluateLoadingCache_AllocatorSuccess_MovesToRunning) {
    auto scheduler = createScheduler();
    auto stream    = createStream({1, 2, 3}, /*reuse_cache=*/true);
    auto context   = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(stream).ok());
    installReadinessAllocator([context](const MallocInfo&) { return context; });

    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(stream->getStatus(), StreamState::LOADING_CACHE);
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

TEST_F(FIFOSchedulerAsyncCacheTest, testScheduleOrdering_LoadDonePrioritizedAtWaitingHead) {
    auto scheduler        = createScheduler(/*max_generate_batch_size=*/1);
    auto completed_stream = createStream({1, 2}, /*reuse_cache=*/true);
    auto later_waiter     = createStream({3, 4}, /*reuse_cache=*/false);
    auto context          = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(completed_stream).ok());
    ASSERT_TRUE(scheduler->enqueue(later_waiter).ok());
    installReadinessAllocator([context, completed_stream](const MallocInfo& info) {
        return info.request_id == completed_stream->streamId() ? context : nullptr;
    });

    auto first = scheduler->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(completed_stream->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_TRUE(context->completeTransfers(1, true));

    auto second = scheduler->schedule();
    ASSERT_TRUE(second.ok());
    ASSERT_EQ(second.value().streams.size(), 1);
    EXPECT_EQ(second.value().streams.front(), completed_stream);
    EXPECT_EQ(completed_stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(later_waiter->getStatus(), StreamState::WAITING);
    EXPECT_EQ(completed_stream->streamCacheResource().allocator_load_context_, nullptr);
    ASSERT_EQ(scheduler->waiting_streams_.size(), 1);
    EXPECT_EQ(scheduler->waiting_streams_.front(), later_waiter);
    EXPECT_EQ(scheduler->loading_cache_streams_.size(), 0);
    EXPECT_EQ(scheduler->runningStreamsSize(), 1);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testScheduleOrdering_LoadDonePreservesCrossRoundFifoAheadOfWaiters) {
    auto scheduler      = createScheduler(/*max_generate_batch_size=*/3);
    auto running_stream = createStream({1, 2}, /*reuse_cache=*/false);
    auto first_loaded   = createStream({3, 4}, /*reuse_cache=*/true);
    auto second_loaded  = createStream({5, 6}, /*reuse_cache=*/true);
    auto later_waiter   = createStream({7, 8}, /*reuse_cache=*/false);
    auto first_ctx      = makeControlledAllocatorContext();
    auto second_ctx     = makeControlledAllocatorContext();

    ASSERT_TRUE(scheduler->enqueue(running_stream).ok());
    ASSERT_TRUE(scheduler->enqueue(first_loaded).ok());
    ASSERT_TRUE(scheduler->enqueue(second_loaded).ok());
    ASSERT_TRUE(scheduler->enqueue(later_waiter).ok());
    installReadinessAllocator(
        [first_ctx, second_ctx, first_loaded, second_loaded](const MallocInfo& info) -> std::shared_ptr<AsyncContext> {
            if (info.request_id == first_loaded->streamId()) {
                return first_ctx;
            }
            if (info.request_id == second_loaded->streamId()) {
                return second_ctx;
            }
            return nullptr;
        });

    // Round 1: running_stream enters RUNNING, both cache-hit streams enter LOADING_CACHE,
    // and later_waiter stays in waiting_streams_.
    auto round1 = scheduler->schedule();
    ASSERT_TRUE(round1.ok());
    ASSERT_EQ(round1.value().streams.size(), 1);
    EXPECT_EQ(round1.value().streams.front(), running_stream);
    ASSERT_EQ(first_loaded->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_EQ(second_loaded->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_EQ(scheduler->waiting_streams_.size(), 1);
    EXPECT_EQ(scheduler->waiting_streams_.front(), later_waiter);

    // Round 2: first_loaded completes while running_stream still occupies the running batch.
    ASSERT_TRUE(first_ctx->completeTransfers(1, true));
    auto round2 = scheduler->schedule();
    ASSERT_TRUE(round2.ok());
    ASSERT_EQ(round2.value().streams.size(), 1);
    EXPECT_EQ(round2.value().streams.front(), running_stream);
    ASSERT_EQ(scheduler->waiting_streams_.size(), 2);
    {
        std::vector<GenerateStreamPtr> order(scheduler->waiting_streams_.begin(), scheduler->waiting_streams_.end());
        EXPECT_EQ(order, (std::vector<GenerateStreamPtr>{first_loaded, later_waiter}));
    }

    // Round 3: second_loaded completes in a later round; it must stay behind first_loaded
    // (preserving cross-round FIFO among loaded streams) while still ahead of later_waiter.
    ASSERT_TRUE(second_ctx->completeTransfers(1, true));
    auto round3 = scheduler->schedule();
    ASSERT_TRUE(round3.ok());
    ASSERT_EQ(round3.value().streams.size(), 1);
    EXPECT_EQ(round3.value().streams.front(), running_stream);
    ASSERT_EQ(scheduler->waiting_streams_.size(), 3);
    {
        std::vector<GenerateStreamPtr> order(scheduler->waiting_streams_.begin(), scheduler->waiting_streams_.end());
        EXPECT_EQ(order, (std::vector<GenerateStreamPtr>{first_loaded, second_loaded, later_waiter}));
    }

    // Round 4: once running_stream finishes, admission consumes them in exact FIFO order.
    running_stream->reportEvent(StreamEvents::GenerateDone);
    auto round4 = scheduler->schedule();
    ASSERT_TRUE(round4.ok());
    std::vector<GenerateStreamPtr> scheduled(round4.value().streams.begin(), round4.value().streams.end());
    EXPECT_EQ(scheduled, (std::vector<GenerateStreamPtr>{first_loaded, second_loaded, later_waiter}));
    EXPECT_EQ(scheduler->waitingStreamsSize(), 0);
}

TEST_F(FIFOSchedulerAsyncCacheTest, testScheduleOrdering_OppositeModeWaiterNotStarvedByContinuousAsyncLoads) {
    auto scheduler = createScheduler(/*max_generate_batch_size=*/2);
    auto gen_a     = createStream({1, 2}, /*reuse_cache=*/true, /*enable_memory_cache=*/true, /*max_new_tokens=*/1);
    auto prefill_b = createStream({3, 4}, /*reuse_cache=*/false, /*enable_memory_cache=*/false, /*max_new_tokens=*/0);
    auto gen_c     = createStream({5, 6}, /*reuse_cache=*/true, /*enable_memory_cache=*/true, /*max_new_tokens=*/1);
    auto ctx_a     = makeControlledAllocatorContext();
    auto ctx_c     = makeControlledAllocatorContext();

    ASSERT_TRUE(scheduler->enqueue(gen_a).ok());
    ASSERT_TRUE(scheduler->enqueue(prefill_b).ok());
    installReadinessAllocator([ctx_a, ctx_c, gen_a, gen_c](const MallocInfo& info) -> std::shared_ptr<AsyncContext> {
        if (info.request_id == gen_a->streamId()) {
            return ctx_a;
        }
        if (info.request_id == gen_c->streamId()) {
            return ctx_c;
        }
        return nullptr;
    });

    // Round 1: gen_a starts loading and pins this round to generation; prefill_b waits.
    auto round1 = scheduler->schedule();
    ASSERT_TRUE(round1.ok());
    ASSERT_TRUE(round1.value().streams.empty());
    ASSERT_EQ(gen_a->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_EQ(prefill_b->getStatus(), StreamState::WAITING);

    // Enqueue a later same-mode generation request behind prefill_b, and finish gen_a's load.
    ASSERT_TRUE(scheduler->enqueue(gen_c).ok());
    ASSERT_TRUE(ctx_a->completeTransfers(1, true));

    // Round 2: gen_a requeues ahead of prefill_b and enters RUNNING. Even though a second
    // batch slot is available, gen_c behind prefill_b must not leapfrog prefill_b to start
    // an async cache load.
    auto round2 = scheduler->schedule();
    ASSERT_TRUE(round2.ok());
    ASSERT_EQ(round2.value().streams.size(), 1);
    EXPECT_EQ(round2.value().streams.front(), gen_a);
    EXPECT_EQ(gen_a->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(prefill_b->getStatus(), StreamState::WAITING);
    EXPECT_EQ(gen_c->getStatus(), StreamState::WAITING);
    EXPECT_FALSE(gen_c->hasEvent(StreamEvents::LoadInitiated));
    EXPECT_TRUE(scheduler->loading_cache_streams_.empty());

    // Round 3: once gen_a completes, prefill_b is at the queue head and gets scheduled
    // deterministically instead of being starved by gen_c.
    gen_a->reportEvent(StreamEvents::GenerateDone);
    auto round3 = scheduler->schedule();
    ASSERT_TRUE(round3.ok());
    ASSERT_EQ(round3.value().streams.size(), 1);
    EXPECT_EQ(round3.value().streams.front(), prefill_b);
    EXPECT_EQ(prefill_b->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(gen_c->getStatus(), StreamState::WAITING);
    EXPECT_FALSE(gen_c->hasEvent(StreamEvents::LoadInitiated));

    // Round 4: once prefill_b completes, gen_c proceeds to load and run normally.
    prefill_b->reportEvent(StreamEvents::GenerateDone);
    auto round4 = scheduler->schedule();
    ASSERT_TRUE(round4.ok());
    EXPECT_TRUE(round4.value().streams.empty());
    EXPECT_EQ(gen_c->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_TRUE(ctx_c->completeTransfers(1, true));
    auto round5 = scheduler->schedule();
    ASSERT_TRUE(round5.ok());
    ASSERT_EQ(round5.value().streams.size(), 1);
    EXPECT_EQ(round5.value().streams.front(), gen_c);
    EXPECT_EQ(gen_c->getStatus(), StreamState::RUNNING);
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
    EXPECT_EQ(direct_stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(loading_stream->getStatus(), StreamState::LOADING_CACHE);
    ASSERT_EQ(scheduler->loading_cache_group_queue_.size(), 1);
    EXPECT_EQ(scheduler->loading_cache_group_queue_.front().size(), 2);

    ASSERT_TRUE(scheduler->enqueue(waiting_stream).ok());
    auto waiting_result = scheduler->schedule();
    ASSERT_TRUE(waiting_result.ok());
    ASSERT_EQ(waiting_result.value().streams.size(), 1);
    EXPECT_EQ(waiting_stream->getStatus(), StreamState::RUNNING);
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
    EXPECT_EQ(ordinary_loading->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_EQ(scheduler->loading_cache_streams_.size(), 1);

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

}  // namespace rtp_llm
