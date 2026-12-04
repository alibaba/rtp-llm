#include <chrono>
#include <functional>
#include <future>
#include <memory>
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

    std::shared_ptr<FIFOScheduler> createScheduler(size_t max_generate_batch_size     = 100,
                                                   size_t max_inited_kv_cache_streams = 0) {
        ModelConfig model_config;
        model_config.max_seq_len = 8192;
        RuntimeConfig runtime_config;
        runtime_config.max_generate_batch_size                           = max_generate_batch_size;
        runtime_config.fifo_scheduler_config.max_batch_tokens_size       = 8192;
        runtime_config.fifo_scheduler_config.max_inited_kv_cache_streams = max_inited_kv_cache_streams;
        PDSepConfig       pd_sep_config;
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

    void syncMockAllocatorDpState() {
        mock_allocator_->num_dp_ranks_      = real_allocator_->num_dp_ranks_;
        mock_allocator_->block_tree_cache_  = real_allocator_->block_tree_cache_;
        mock_allocator_->kv_cache_groups_   = real_allocator_->kv_cache_groups_;
        mock_allocator_->full_group_ids_    = real_allocator_->full_group_ids_;
        mock_allocator_->linear_group_ids_  = real_allocator_->linear_group_ids_;
        mock_allocator_->swa_group_ids_     = real_allocator_->swa_group_ids_;
        mock_allocator_->group_block_pools_ = real_allocator_->group_block_pools_;
        mock_allocator_->cp_slot_mapper_    = real_allocator_->cp_slot_mapper_;
        mock_allocator_->reserve_block_num_ = real_allocator_->reserve_block_num_;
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

TEST_F(FIFOSchedulerAsyncCacheTest, testScheduleOrdering_LoadDoneRejoinsWaitingTail) {
    auto scheduler        = createScheduler(/*max_generate_batch_size=*/1);
    auto completed_stream = createStream({1, 2}, /*reuse_cache=*/true);
    auto older_waiter     = createStream({3, 4}, /*reuse_cache=*/false);
    auto context          = makeControlledAllocatorContext();
    ASSERT_TRUE(scheduler->enqueue(completed_stream).ok());
    ASSERT_TRUE(scheduler->enqueue(older_waiter).ok());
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
    EXPECT_EQ(second.value().streams.front(), older_waiter);
    EXPECT_EQ(older_waiter->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(completed_stream->getStatus(), StreamState::WAITING);
    EXPECT_EQ(completed_stream->streamCacheResource().allocator_load_context_, nullptr);
    ASSERT_EQ(scheduler->waiting_streams_.size(), 1);
    EXPECT_EQ(scheduler->waiting_streams_.front(), completed_stream);
    EXPECT_EQ(scheduler->loading_cache_streams_.size(), 0);
    EXPECT_EQ(scheduler->runningStreamsSize(), 1);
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

TEST_F(FIFOSchedulerAsyncCacheTest, DpRankCapacityCountsLoadingCacheStreamsAndGroupQueueBeforeDecodeEarlyReturn) {
    // 16 usable=15, dp_size=2 -> ppr=7 blocks per rank.
    auto dp_cache_config = test::makeSimpleMhaCacheConfig(
        /*layer_num=*/1, /*block_num=*/16, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);
    ParallelismConfig dp_parallelism;
    dp_parallelism.world_size = 1;
    dp_parallelism.dp_size    = 2;

    for (const RoleType role : {RoleType::PDFUSION, RoleType::DECODE}) {
        SCOPED_TRACE(::testing::Message() << "role=" << static_cast<int>(role));
        cache_config_  = dp_cache_config;
        cache_manager_ = std::make_shared<KVCacheManager>(cache_config_, false, nullptr, KVCacheConfig{}, dp_parallelism);
        ASSERT_TRUE(cache_manager_->init());
        real_allocator_.reset();

        std::shared_ptr<LoadAsyncContext> pending_ctx;
        installReadinessAllocator([&](const MallocInfo&) -> std::shared_ptr<AsyncContext> {
            return pending_ctx;
        });
        syncMockAllocatorDpState();

        ModelConfig model_config;
        model_config.max_seq_len = 8192;
        RuntimeConfig runtime_config;
        runtime_config.max_generate_batch_size                     = 2;  // dp_size = 2 -> s_loc = 1 per rank
        runtime_config.fifo_scheduler_config.max_batch_tokens_size = 8192;
        PDSepConfig pd_sep_config;
        pd_sep_config.role_type = role;
        auto scheduler = std::make_shared<FIFOScheduler>(
            runtime_config, model_config, pd_sep_config, dp_parallelism, cache_manager_);

        // Part 1: loading_cache_streams_ saturates the allocated rank (s_loc = 1) for both PDFUSION and DECODE.
        // Rank 1 has 8 free blocks vs rank 0's 7 free blocks, so unpinned s0 selects rank 1 first.
        pending_ctx = makeControlledAllocatorContext();
        auto s0     = createStream({1, 2, 3, 4}, /*reuse_cache=*/true, false, 1, {}, role);
        ASSERT_TRUE(scheduler->enqueue(s0).ok());
        auto sched0 = scheduler->schedule();
        ASSERT_TRUE(sched0.ok());
        EXPECT_TRUE(sched0->streams.empty());
        ASSERT_EQ(scheduler->loading_cache_streams_.size(), 1u);
        EXPECT_EQ(s0->getStatus(), StreamState::LOADING_CACHE);
        const int loaded_rank = s0->dpRank();
        EXPECT_EQ(loaded_rank, 1);
        const int other_rank = 1 - loaded_rank;

        // Waiter pinned to loaded_rank must stay WAITING even in RoleType::DECODE (check runs before DECODE early return).
        // Give w_unpinned a controlled context in DECODE mode (so DECODE without p2p_connector goes LOADING_CACHE -> RUNNING),
        // without setting LoadInitiated beforehand (so initKVBlock() runs and assigns dpRank() = other_rank).
        std::shared_ptr<LoadAsyncContext> ctx_unpinned =
            (role == RoleType::DECODE) ? makeControlledAllocatorContext() : nullptr;
        pending_ctx = ctx_unpinned;
        auto w_pinned = createStream({5, 6, 7, 8}, /*reuse_cache=*/true, false, 1, {}, role);
        w_pinned->setDpRank(loaded_rank);
        auto w_unpinned = createStream({9, 10, 11, 12}, /*reuse_cache=*/true, false, 1, {}, role);
        ASSERT_TRUE(scheduler->enqueue(w_pinned).ok());
        ASSERT_TRUE(scheduler->enqueue(w_unpinned).ok());

        auto sched1 = scheduler->schedule();
        ASSERT_TRUE(sched1.ok());
        EXPECT_EQ(w_pinned->getStatus(), StreamState::WAITING);
        EXPECT_EQ(w_unpinned->dpRank(), other_rank);
        EXPECT_EQ(w_unpinned->eligibleDpRankMask(), (1ULL << other_rank));
        if (role == RoleType::DECODE) {
            ASSERT_EQ(w_unpinned->getStatus(), StreamState::LOADING_CACHE);
            ctx_unpinned->setTargetBlocks(0, {w_unpinned->streamCacheResource().kvCache().blocks(0, "default").front()});
            ASSERT_TRUE(ctx_unpinned->completeTransfers(1, true));
            auto sched1b = scheduler->schedule();
            ASSERT_TRUE(sched1b.ok());
            ASSERT_EQ(sched1b->streams.size(), 1u);
            EXPECT_EQ(sched1b->streams.front(), w_unpinned);
        } else {
            ASSERT_EQ(sched1->streams.size(), 1u);
            EXPECT_EQ(sched1->streams.front(), w_unpinned);
        }

        // Drain w_unpinned, settle s0 (which rejoins waiting_streams_ tail behind w_pinned), then run both.
        w_unpinned->reportEvent(StreamEvents::GenerateDone);
        ASSERT_TRUE(scheduler->schedule().ok());

        auto ctx0 = std::dynamic_pointer_cast<LoadAsyncContext>(s0->streamCacheResource().allocator_load_context_);
        ASSERT_NE(ctx0, nullptr);
        ctx0->setTargetBlocks(0, {s0->streamCacheResource().kvCache().blocks(0, "default").front()});
        ASSERT_TRUE(ctx0->completeTransfers(1, true));
        pending_ctx = (role == RoleType::DECODE) ? makeControlledAllocatorContext() : nullptr;
        auto ctx_w_pinned = pending_ctx;
        auto sched2       = scheduler->schedule();
        ASSERT_TRUE(sched2.ok());
        if (role == RoleType::DECODE) {
            // w_pinned starts async allocator load on loaded_rank; settle it so it finishes LOADING_CACHE -> RUNNING.
            ASSERT_EQ(w_pinned->getStatus(), StreamState::LOADING_CACHE);
            ctx_w_pinned->setTargetBlocks(0, {w_pinned->streamCacheResource().kvCache().blocks(0, "default").front()});
            ASSERT_TRUE(ctx_w_pinned->completeTransfers(1, true));
            // s0 moved to waiting_streams_ tail before w_pinned; after w_pinned completes, schedule runs s0 & w_pinned.
            auto sched2b = scheduler->schedule();
            ASSERT_TRUE(sched2b.ok());
            for (auto& st : sched2b->streams) {
                st->reportEvent(StreamEvents::GenerateDone);
            }
            auto sched2c = scheduler->schedule();
            ASSERT_TRUE(sched2c.ok());
            for (auto& st : sched2c->streams) {
                st->reportEvent(StreamEvents::GenerateDone);
            }
            ASSERT_TRUE(scheduler->schedule().ok());
        } else {
            // s0 transitioned LOADING_CACHE -> WAITING tail; w_pinned was head of waiting_streams_.
            ASSERT_EQ(sched2->streams.size(), 1u);
            EXPECT_EQ(sched2->streams.front(), w_pinned);
            EXPECT_EQ(w_pinned->dpRank(), loaded_rank);
            w_pinned->reportEvent(StreamEvents::GenerateDone);
            auto sched3 = scheduler->schedule();
            ASSERT_TRUE(sched3.ok());
            ASSERT_EQ(sched3->streams.size(), 1u);
            EXPECT_EQ(sched3->streams.front(), s0);
            EXPECT_EQ(s0->dpRank(), loaded_rank);
            s0->reportEvent(StreamEvents::GenerateDone);
            ASSERT_TRUE(scheduler->schedule().ok());
        }

        // Part 2: loading_cache_group_queue_ also counts toward rank s_loc before DECODE early return.
        pending_ctx = makeControlledAllocatorContext();
        auto g0     = createStream({21, 22, 23, 24}, /*reuse_cache=*/true, false, 1, {}, role);
        auto [accepted, group_streams] = scheduler->enqueueGroup({g0});
        ASSERT_EQ(accepted.size(), 1u);
        EXPECT_TRUE(accepted[0]);
        ASSERT_EQ(group_streams.size(), 1u);

        auto gsched0 = scheduler->schedule();
        ASSERT_TRUE(gsched0.ok());
        EXPECT_TRUE(gsched0->streams.empty());
        ASSERT_EQ(scheduler->loading_cache_group_queue_.size(), 1u);
        EXPECT_EQ(g0->getStatus(), StreamState::LOADING_CACHE);
        const int group_rank       = g0->dpRank();
        const int group_other_rank = 1 - group_rank;
        EXPECT_GE(group_rank, 0);

        std::shared_ptr<LoadAsyncContext> ctx_gw_unpinned =
            (role == RoleType::DECODE) ? makeControlledAllocatorContext() : nullptr;
        pending_ctx    = ctx_gw_unpinned;
        auto gw_pinned = createStream({25, 26, 27, 28}, /*reuse_cache=*/true, false, 1, {}, role);
        gw_pinned->setDpRank(group_rank);
        auto gw_unpinned = createStream({29, 30, 31, 32}, /*reuse_cache=*/true, false, 1, {}, role);
        ASSERT_TRUE(scheduler->enqueue(gw_pinned).ok());
        ASSERT_TRUE(scheduler->enqueue(gw_unpinned).ok());

        auto gsched1 = scheduler->schedule();
        ASSERT_TRUE(gsched1.ok());
        EXPECT_EQ(gw_pinned->getStatus(), StreamState::WAITING);
        EXPECT_EQ(gw_unpinned->dpRank(), group_other_rank);
        EXPECT_EQ(gw_unpinned->eligibleDpRankMask(), (1ULL << group_other_rank));
        if (role == RoleType::DECODE) {
            ASSERT_EQ(gw_unpinned->getStatus(), StreamState::LOADING_CACHE);
            ctx_gw_unpinned->setTargetBlocks(
                0, {gw_unpinned->streamCacheResource().kvCache().blocks(0, "default").front()});
            ASSERT_TRUE(ctx_gw_unpinned->completeTransfers(1, true));
            auto gsched1b = scheduler->schedule();
            ASSERT_TRUE(gsched1b.ok());
            ASSERT_EQ(gsched1b->streams.size(), 1u);
            EXPECT_EQ(gsched1b->streams.front(), gw_unpinned);
        } else {
            ASSERT_EQ(gsched1->streams.size(), 1u);
            EXPECT_EQ(gsched1->streams.front(), gw_unpinned);
        }

        gw_unpinned->reportEvent(StreamEvents::GenerateDone);
        ASSERT_TRUE(scheduler->schedule().ok());
        auto gctx = std::dynamic_pointer_cast<LoadAsyncContext>(g0->streamCacheResource().allocator_load_context_);
        ASSERT_NE(gctx, nullptr);
        gctx->setTargetBlocks(0, {g0->streamCacheResource().kvCache().blocks(0, "default").front()});
        ASSERT_TRUE(gctx->completeTransfers(1, true));
        pending_ctx.reset();
        auto gsched2 = scheduler->schedule();
        ASSERT_TRUE(gsched2.ok());
        ASSERT_EQ(gsched2->streams.size(), 1u);
        EXPECT_EQ(gsched2->streams.front(), g0);
        g0->reportEvent(StreamEvents::GenerateDone);
        if (role == RoleType::DECODE) {
            pending_ctx = makeControlledAllocatorContext();
            auto ctx_gw_p = pending_ctx;
            auto gsched3  = scheduler->schedule();
            ASSERT_TRUE(gsched3.ok());
            ASSERT_EQ(gw_pinned->getStatus(), StreamState::LOADING_CACHE);
            EXPECT_EQ(gw_pinned->dpRank(), group_rank);
            ctx_gw_p->setTargetBlocks(0, {gw_pinned->streamCacheResource().kvCache().blocks(0, "default").front()});
            ASSERT_TRUE(ctx_gw_p->completeTransfers(1, true));
            auto gsched3b = scheduler->schedule();
            ASSERT_TRUE(gsched3b.ok());
            ASSERT_EQ(gsched3b->streams.size(), 1u);
            EXPECT_EQ(gsched3b->streams.front(), gw_pinned);
            gw_pinned->reportEvent(StreamEvents::GenerateDone);
            ASSERT_TRUE(scheduler->schedule().ok());
        } else {
            auto gsched3 = scheduler->schedule();
            ASSERT_TRUE(gsched3.ok());
            ASSERT_EQ(gsched3->streams.size(), 1u);
            EXPECT_EQ(gsched3->streams.front(), gw_pinned);
            EXPECT_EQ(gw_pinned->dpRank(), group_rank);
            gw_pinned->reportEvent(StreamEvents::GenerateDone);
            ASSERT_TRUE(scheduler->schedule().ok());
        }

        cache_manager_->coordinator_manager_ = real_allocator_;
        real_allocator_.reset();
    }
}

}  // namespace rtp_llm
