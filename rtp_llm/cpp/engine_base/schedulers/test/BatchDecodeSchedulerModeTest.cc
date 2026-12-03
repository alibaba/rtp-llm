#include <atomic>
#include <chrono>
#include <future>
#include <stdexcept>
#include <thread>
#include "autil/EnvUtil.h"
#include "gtest/gtest.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
#include "rtp_llm/cpp/engine_base/stream/StreamCacheResource.h"
#include "rtp_llm/cpp/normal_engine/NormalEngine.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/engine_base/schedulers/BatchDecodeScheduler.h"

namespace rtp_llm {

TEST(BatchDecodeSchedulerModeTest, LegacyConstructorDefaultsToDecode) {
    RuntimeConfig runtime;
    runtime.batch_decode_scheduler_config.batch_decode_scheduler_batch_size  = 1;
    runtime.batch_decode_scheduler_config.batch_decode_scheduler_warmup_type = 1;
    BatchDecodeScheduler scheduler(runtime, nullptr, nullptr);
    EXPECT_EQ(scheduler.scheduler_type_, BatchDecodeScheduler::kBatchDecode);
    EXPECT_EQ(scheduler.batch_size_, 1);
    EXPECT_TRUE(scheduler.force_perf_test_);
}

TEST(BatchDecodeSchedulerModeTest, PrefillRoleDoesNotDependOnSyntheticWarmupType) {
    for (int warmup_type : {0, 1}) {
        RuntimeConfig runtime;
        runtime.batch_decode_scheduler_config.batch_decode_scheduler_batch_size  = 1;
        runtime.batch_decode_scheduler_config.batch_decode_scheduler_warmup_type = warmup_type;
        BatchDecodeScheduler scheduler(runtime, nullptr, nullptr, 0, RoleType::PREFILL);
        EXPECT_EQ(scheduler.scheduler_type_, BatchDecodeScheduler::kBatchPrefill);
        EXPECT_EQ(scheduler.batch_size_, 1);
    }
}

TEST(BatchDecodeSchedulerModeTest, OtherRolesRetainDecodeMode) {
    for (RoleType role : {RoleType::DECODE, RoleType::PDFUSION}) {
        for (int warmup_type : {0, 1}) {
            RuntimeConfig runtime;
            runtime.batch_decode_scheduler_config.batch_decode_scheduler_warmup_type = warmup_type;
            BatchDecodeScheduler scheduler(runtime, nullptr, nullptr, 0, role);
            EXPECT_EQ(scheduler.scheduler_type_, BatchDecodeScheduler::kBatchDecode);
        }
    }
}

TEST(BatchDecodeSchedulerModeTest, RuntimeControlStillOverridesInitialModeAndBatchSize) {
    RuntimeConfig runtime;
    runtime.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 1;
    BatchDecodeScheduler scheduler(runtime, nullptr, nullptr, 3, RoleType::PREFILL);
    ASSERT_TRUE(scheduler.updateSchedulerInfo(R"({"batch_size":16,"mode":"decode"})").ok());
    EXPECT_EQ(scheduler.scheduler_type_, BatchDecodeScheduler::kBatchDecode);
    EXPECT_EQ(scheduler.batch_size_, 16);
    EXPECT_EQ(scheduler.dp_rank_, 3);
    ASSERT_TRUE(scheduler.updateSchedulerInfo(R"({"batch_size":32,"mode":"prefill"})").ok());
    EXPECT_EQ(scheduler.scheduler_type_, BatchDecodeScheduler::kBatchPrefill);
    EXPECT_EQ(scheduler.batch_size_, 32);
    EXPECT_EQ(scheduler.dp_rank_, 3);
}

TEST(BatchDecodeSchedulerModeTest, FractionalBudgetRejectsOversizedUpdateBeforeChangingState) {
    RuntimeConfig        runtime;
    BatchDecodeScheduler scheduler(runtime, nullptr, nullptr, 0, RoleType::DECODE, 4);
    ASSERT_TRUE(scheduler.updateSchedulerInfo(R"({"batch_size":4,"mode":"decode","force_perf_test":false})").ok());
    EXPECT_EQ(scheduler.batch_size_, 4);

    const auto status = scheduler.updateSchedulerInfo(R"({"batch_size":5,"mode":"prefill","force_perf_test":true})");
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_NE(std::string(status.message()).find("[1, 4]"), std::string::npos);
    EXPECT_EQ(scheduler.updateSchedulerInfo(R"({"batch_size":4294967296})").code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(scheduler.batch_size_, 4);
    EXPECT_EQ(scheduler.scheduler_type_, BatchDecodeScheduler::kBatchDecode);
    EXPECT_FALSE(scheduler.force_perf_test_);

    ASSERT_TRUE(scheduler.updateSchedulerInfo(R"({"batch_size":2,"mode":"prefill","force_perf_test":true})").ok());
    EXPECT_EQ(scheduler.batch_size_, 2);
    EXPECT_EQ(scheduler.scheduler_type_, BatchDecodeScheduler::kBatchPrefill);
    EXPECT_TRUE(scheduler.force_perf_test_);
}

TEST(BatchDecodeSchedulerModeTest, FractionalBudgetLimitUsesTheApplicableCaptureBuckets) {
    EngineInitParams params;
    auto&            runtime                                                = params.runtime_config;
    runtime.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 6;
    runtime.max_generate_batch_size                                         = 6;
    params.pd_sep_config.role_type                                          = RoleType::DECODE;
    params.sp_config.type                                                   = SP_TYPE_DSPARK;
    params.sp_config.sp_dspark_verify_mode                                  = "packed";
    params.sp_config.sp_dspark_draft_rows_by_batch                          = {0, 3, 5, 8, 10, 13, 15};
    params.concurrency_config.concurrency_limit                             = 4;
    const auto eager_limit = NormalEngine::fractionalDSparkBatchLimit(params);
    ASSERT_EQ(eager_limit, 6);
    EXPECT_NO_THROW(BatchDecodeScheduler(runtime, nullptr, nullptr, 0, RoleType::DECODE, eager_limit));

    runtime.max_generate_batch_size = 4;
    const auto model_limit          = NormalEngine::fractionalDSparkBatchLimit(params);
    ASSERT_EQ(model_limit, 4);
    EXPECT_ANY_THROW(BatchDecodeScheduler(runtime, nullptr, nullptr, 0, RoleType::DECODE, model_limit));

    runtime.max_generate_batch_size           = 6;
    params.hw_kernel_config.enable_cuda_graph = true;
    EXPECT_EQ(NormalEngine::fractionalDSparkBatchLimit(params), 4);
    params.hw_kernel_config.decode_capture_batch_sizes = {1, 3, 2};
    const auto captured_limit                          = NormalEngine::fractionalDSparkBatchLimit(params);
    ASSERT_EQ(captured_limit, 3);
    EXPECT_ANY_THROW(BatchDecodeScheduler(runtime, nullptr, nullptr, 0, RoleType::DECODE, captured_limit));

    params.sp_config.sp_dspark_verify_mode = "dense";
    EXPECT_EQ(NormalEngine::fractionalDSparkBatchLimit(params), 6);
    params.pd_sep_config.role_type = RoleType::PREFILL;
    EXPECT_FALSE(NormalEngine::fractionalDSparkBatchLimit(params));
    params.pd_sep_config.role_type = RoleType::DECODE;
    params.sp_config.sp_dspark_draft_rows_by_batch.clear();
    EXPECT_FALSE(NormalEngine::fractionalDSparkBatchLimit(params));
}

TEST(BatchDecodeSchedulerModeTest, RealTokenPolicySurvivesOrdinaryBatchSizeUpdates) {
    RuntimeConfig        runtime;
    BatchDecodeScheduler scheduler(runtime, nullptr, nullptr);
    ASSERT_TRUE(scheduler.updateSchedulerInfo(R"({"batch_size":4,"mode":"decode","force_perf_test":false})").ok());
    EXPECT_FALSE(scheduler.force_perf_test_);
    ASSERT_TRUE(scheduler.updateSchedulerInfo(R"({"batch_size":3,"mode":"decode"})").ok());
    EXPECT_EQ(scheduler.batch_size_, 3);
    EXPECT_FALSE(scheduler.force_perf_test_);
    ASSERT_TRUE(scheduler.updateSchedulerInfo(R"({"batch_size":1,"force_perf_test":true})").ok());
    EXPECT_TRUE(scheduler.force_perf_test_);
}

namespace {

template<class Stream = NormalGenerateStream>
std::shared_ptr<Stream> makeShutdownStream(StreamState state = StreamState::WAITING, bool perf_test = false) {
    ModelConfig model;
    model.max_seq_len                  = 64;
    model.vocab_size                   = 128;
    model.attn_config.tokens_per_block = 2;
    RuntimeConfig   runtime;
    ResourceContext resource;
    resource.role_type                     = RoleType::PREFILL;
    auto input                             = std::make_shared<GenerateInput>();
    input->input_ids                       = torch::tensor({1, 2}, torch::kInt32);
    input->generate_config                 = std::make_shared<GenerateConfig>();
    input->generate_config->max_new_tokens = 1;
    auto stream = std::make_shared<Stream>(input, model, runtime, resource, nullptr, 0, perf_test);
    stream->generate_status_->status.store(state);
    return stream;
}

TEST(BatchDecodeSchedulerModeTest, RealAdmissionPreservesTokensAndExplicitPerfStreams) {
    autil::EnvGuard perf_env("PERF_TEST", "0");
    for (const bool force_perf : {true, false}) {
        for (const bool explicit_perf : {true, false}) {
            SCOPED_TRACE(force_perf);
            SCOPED_TRACE(explicit_perf);
            RuntimeConfig        runtime;
            BatchDecodeScheduler scheduler(runtime, nullptr, nullptr, 0, RoleType::PREFILL);
            if (!force_perf) {
                ASSERT_TRUE(
                    scheduler.updateSchedulerInfo(R"({"batch_size":1,"mode":"prefill","force_perf_test":false})").ok());
            }
            auto stream                              = makeShutdownStream(StreamState::RUNNING, explicit_perf);
            stream->generateConfig()->max_new_tokens = 10;
            auto buffer                              = std::make_shared<SpeculativeExecutorStreamOutput>();
            buffer->tokens                           = torch::zeros({1, 1}, torch::kInt32);
            stream->setSPOutputBuffer(buffer);
            scheduler.running_streams_ = {stream};
            scheduler.initRunningStreams();
            EXPECT_EQ(stream->isPerfTest(), force_perf || explicit_perf);
            auto tokens = torch::tensor({{17}}, torch::kInt32);
            stream->specUpdate({tokens, 1, -1, torch::Tensor(), torch::Tensor()});
            ASSERT_FALSE(stream->hasError()) << stream->statusInfo().ToString();
            EXPECT_EQ(tokens.item<int>(), force_perf || explicit_perf ? 0 : 17);
            EXPECT_EQ(stream->completeTokenIdsVec().back(), force_perf || explicit_perf ? 0 : 17);
        }
    }
}

TEST(BatchDecodeSchedulerModeTest, RealCohortWaitsForFourAndControlsTheFinalThree) {
    autil::EnvGuard      poll_env("RTP_LLM_SCHEDULER_POLL_INTERVAL_MS", "1");
    autil::EnvGuard      perf_env("PERF_TEST", "0");
    RuntimeConfig        runtime;
    BatchDecodeScheduler scheduler(runtime, nullptr, nullptr, 0, RoleType::PREFILL);
    ASSERT_TRUE(scheduler.updateSchedulerInfo(R"({"batch_size":4,"mode":"prefill","force_perf_test":false})").ok());
    for (int index = 0; index < 3; ++index) {
        ASSERT_TRUE(scheduler.enqueue(makeShutdownStream(StreamState::RUNNING)).ok());
    }
    auto incomplete = scheduler.schedule();
    ASSERT_TRUE(incomplete.ok());
    EXPECT_TRUE(incomplete->empty());
    ASSERT_TRUE(scheduler.enqueue(makeShutdownStream(StreamState::RUNNING)).ok());
    auto full = scheduler.schedule();
    ASSERT_TRUE(full.ok());
    ASSERT_EQ(full->size(), 4);
    for (const auto& stream : *full) {
        EXPECT_FALSE(stream->isPerfTest());
        stream->reportEvent(StreamEvents::GenerateDone);
    }
    auto drained = scheduler.schedule();
    ASSERT_TRUE(drained.ok());
    EXPECT_TRUE(drained->empty());
    ASSERT_TRUE(scheduler.updateSchedulerInfo(R"({"batch_size":3,"mode":"prefill"})").ok());
    for (int index = 0; index < 3; ++index) {
        ASSERT_TRUE(scheduler.enqueue(makeShutdownStream(StreamState::RUNNING)).ok());
    }
    auto tail = scheduler.schedule();
    ASSERT_TRUE(tail.ok());
    ASSERT_EQ(tail->size(), 3);
    for (const auto& stream : *tail) {
        EXPECT_FALSE(stream->isPerfTest());
    }
}

// Pause the actual scheduler polling expression, with a genuinely pending load.
// This does not fake moveToNext(), loadCacheDone(), or the state-machine result.
class GatedLoadingStream: public NormalGenerateStream {
public:
    using NormalGenerateStream::NormalGenerateStream;
    StreamState getStatus() const override {
        if (armed.exchange(false)) {
            polling.set_value();
            release.wait();
        }
        return NormalGenerateStream::getStatus();
    }
    mutable std::atomic<bool>  armed{false};
    mutable std::promise<void> polling;
    std::shared_future<void>   release;
};

std::shared_ptr<LoadAsyncContext> makePendingShutdownLoad() {
    auto coordinator = std::make_shared<LoadContextCoordinator>(
        [](const std::shared_ptr<LoadAsyncContext>&) { return true; }, [](LoadAsyncContext&) {});
    std::vector<TransferDescriptor> descriptors{
        TransferDescriptor{nullptr, 0, 0, Tier::HOST, Tier::DEVICE, BlockIndicesType{1}, /*initial_owner=*/false}};
    auto context = coordinator->create(std::move(descriptors), {false}, 1);
    if (!coordinator->registerContext(context)) {
        throw std::runtime_error("cannot register controlled pending load");
    }
    return context;
}

TEST(BatchDecodeSchedulerStopTest, StopRetainsAllQueuesUntilFinalizeAndPreservesCompletedResults) {
    RuntimeConfig        runtime;
    BatchDecodeScheduler scheduler(runtime, nullptr, nullptr, 0, RoleType::PREFILL);
    auto                 waiting   = makeShutdownStream();
    auto                 loading   = makeShutdownStream(StreamState::LOADING_CACHE);
    auto                 running   = makeShutdownStream(StreamState::RUNNING);
    auto                 completed = makeShutdownStream(StreamState::RUNNING);
    auto                 failed    = makeShutdownStream(StreamState::RUNNING);
    auto                 finished  = makeShutdownStream(StreamState::FINISHED);
    completed->reportEvent(StreamEvents::GenerateDone);
    failed->reportError(ErrorCode::INVALID_PARAMS, "original request error");
    scheduler.waiting_streams_       = {waiting};
    scheduler.loading_cache_streams_ = {loading};
    scheduler.running_streams_       = {running, completed, failed, finished};
    scheduler.draining_mixed_modes_  = true;

    EXPECT_TRUE(absl::IsFailedPrecondition(scheduler.finalizeStop()));
    EXPECT_EQ(scheduler.onflightStreams(), 6);
    ASSERT_TRUE(scheduler.stop().ok());
    ASSERT_TRUE(scheduler.stop().ok());
    EXPECT_EQ(scheduler.onflightStreams(), 6);
    EXPECT_EQ(waiting->getStatus(), StreamState::WAITING);
    EXPECT_EQ(loading->getStatus(), StreamState::LOADING_CACHE);
    EXPECT_EQ(running->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(waiting->hasError());
    EXPECT_FALSE(loading->hasError());
    EXPECT_FALSE(running->hasError());
    EXPECT_FALSE(completed->hasError());
    EXPECT_EQ(failed->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    auto scheduled = scheduler.schedule();
    ASSERT_TRUE(scheduled.ok());
    EXPECT_TRUE(scheduled->empty());
    EXPECT_EQ(scheduler.onflightStreams(), 6);

    ASSERT_TRUE(scheduler.finalizeStop().ok());
    for (const auto& stream : {waiting, loading, running}) {
        EXPECT_EQ(stream->getStatus(), StreamState::FINISHED);
        EXPECT_EQ(stream->statusInfo().code(), ErrorCode::CANCELLED);
    }
    EXPECT_EQ(completed->getStatus(), StreamState::FINISHED);
    EXPECT_TRUE(completed->hasEvent(StreamEvents::GenerateDone));
    EXPECT_FALSE(completed->hasError());
    EXPECT_EQ(failed->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(failed->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_FALSE(finished->hasError());
    EXPECT_EQ(scheduler.onflightStreams(), 0);
    EXPECT_FALSE(scheduler.draining_mixed_modes_);
    EXPECT_TRUE(scheduler.finalizeStop().ok());
    EXPECT_EQ(failed->statusInfo().code(), ErrorCode::INVALID_PARAMS);
}

TEST(BatchDecodeSchedulerStopTest, RejectedEnqueueAndGroupAreAlreadyTerminal) {
    RuntimeConfig        runtime;
    BatchDecodeScheduler scheduler(runtime, nullptr, nullptr);
    ASSERT_TRUE(scheduler.stop().ok());
    auto single = makeShutdownStream();
    EXPECT_TRUE(absl::IsCancelled(scheduler.enqueue(single)));
    EXPECT_EQ(single->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(single->statusInfo().code(), ErrorCode::CANCELLED);
    std::vector<GenerateStreamPtr> group{makeShutdownStream(), makeShutdownStream()};
    const auto                     result = scheduler.enqueueGroup(group);
    EXPECT_EQ(result.first, (std::vector<bool>{false, false}));
    EXPECT_EQ(result.second, group);
    for (const auto& stream : group) {
        EXPECT_EQ(stream->getStatus(), StreamState::FINISHED);
        EXPECT_EQ(stream->statusInfo().code(), ErrorCode::CANCELLED);
    }
    EXPECT_EQ(scheduler.onflightStreams(), 0);
    EXPECT_TRUE(scheduler.finalizeStop().ok());
}

TEST(BatchDecodeSchedulerStopTest, IdleScheduleWakesOnStop) {
    autil::EnvGuard restore_env("RTP_LLM_SCHEDULER_POLL_INTERVAL_MS", "60000");
    RuntimeConfig   runtime;
    runtime.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 1;
    BatchDecodeScheduler scheduler(runtime, nullptr, nullptr);
    std::promise<void>   entering;
    auto                 entered   = entering.get_future();
    auto                 scheduled = std::async(std::launch::async, [&] {
        entering.set_value();
        return scheduler.schedule();
    });
    EXPECT_EQ(entered.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(scheduled.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
    EXPECT_TRUE(scheduler.stop().ok());
    EXPECT_EQ(scheduled.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    auto result = scheduled.get();
    ASSERT_TRUE(result.ok());
    EXPECT_TRUE(result->empty());
    EXPECT_TRUE(scheduler.finalizeStop().ok());
}

TEST(BatchDecodeSchedulerModeTest, IdlePollReturnsWithoutAdmittingAnIncompleteBatch) {
    autil::EnvGuard restore_env("RTP_LLM_SCHEDULER_POLL_INTERVAL_MS", "20");
    for (const int pending_count : {0, 1}) {
        SCOPED_TRACE(pending_count);
        RuntimeConfig runtime;
        runtime.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 2;
        BatchDecodeScheduler scheduler(runtime, nullptr, nullptr);
        GenerateStreamPtr    pending;
        if (pending_count > 0) {
            pending = makeShutdownStream();
            ASSERT_TRUE(scheduler.enqueue(pending).ok());
        }
        for (int round = 0; round < 2; ++round) {
            SCOPED_TRACE(round);
            auto       elapsed   = std::chrono::steady_clock::duration::zero();
            auto       scheduled = std::async(std::launch::async, [&] {
                const auto started = std::chrono::steady_clock::now();
                auto       result  = scheduler.schedule();
                elapsed            = std::chrono::steady_clock::now() - started;
                return result;
            });
            const bool returned  = scheduled.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
            EXPECT_TRUE(returned) << "idle schedule must return for engine collective alignment without stop";
            if (!returned) {
                // The old 30s wait must fail promptly without stranding a worker.
                EXPECT_TRUE(scheduler.stop().ok());
            }
            auto result = scheduled.get();
            ASSERT_TRUE(result.ok());
            EXPECT_TRUE(result->empty());
            EXPECT_TRUE(scheduler.running_streams_.empty());
            EXPECT_EQ(scheduler.waiting_streams_.size(), pending_count);
            if (!returned) {
                break;
            }
            EXPECT_GE(elapsed, std::chrono::milliseconds(15));
            EXPECT_FALSE(scheduler.stop_requested_.load());
            if (pending) {
                EXPECT_EQ(pending->getStatus(), StreamState::WAITING);
                EXPECT_FALSE(pending->hasEvent(StreamEvents::CanRun));
                EXPECT_FALSE(pending->hasError());
            }
        }
        EXPECT_TRUE(scheduler.stop().ok());
        EXPECT_TRUE(scheduler.finalizeStop().ok());
    }
}

TEST(BatchDecodeSchedulerStopTest, StopDuringLoadingKeepsEverySelectedStreamForFinalize) {
    // In particular, stopping at the middle selected item must not lose earlier
    // RUNNING items or later WAITING items from the scheduler's ownership lists.
    for (int gated_index : {0, 1}) {
        SCOPED_TRACE(gated_index);
        RuntimeConfig runtime;
        runtime.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 3;
        BatchDecodeScheduler           scheduler(runtime, nullptr, nullptr, 0, RoleType::PREFILL);
        std::vector<GenerateStreamPtr> streams;
        auto                           gated = makeShutdownStream<GatedLoadingStream>(StreamState::LOADING_CACHE);
        auto                           load  = makePendingShutdownLoad();
        ASSERT_FALSE(load->done());
        gated->stream_cache_resource_->allocator_load_context_ = load;
        std::promise<void> release;
        gated->release = release.get_future().share();
        auto polling   = gated->polling.get_future();
        for (int i = 0; i < 3; ++i) {
            streams.push_back(i == gated_index ?
                                  gated :
                                  makeShutdownStream(i < gated_index ? StreamState::RUNNING : StreamState::WAITING));
            ASSERT_TRUE(scheduler.enqueue(streams.back()).ok());
        }
        gated->armed   = true;
        auto scheduled = std::async(std::launch::async, [&] { return scheduler.schedule(); });
        EXPECT_EQ(polling.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        auto       stopped  = std::async(std::launch::async, [&] { return scheduler.stop(); });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!scheduler.stop_requested_.load() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        EXPECT_TRUE(scheduler.stop_requested_.load());
        // Never leave a worker blocked on a test gate, even if an EXPECT failed.
        release.set_value();
        EXPECT_EQ(scheduled.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_EQ(stopped.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_TRUE(stopped.get().ok());
        auto result = scheduled.get();
        ASSERT_TRUE(result.ok());
        EXPECT_TRUE(result->empty());
        EXPECT_EQ(scheduler.waiting_streams_.size(), 3);
        EXPECT_EQ(scheduler.onflightStreams(), 3);
        EXPECT_FALSE(load->done());
        for (const auto& stream : streams) {
            EXPECT_FALSE(stream->hasError());
        }
        ASSERT_TRUE(scheduler.finalizeStop().ok());
        EXPECT_EQ(scheduler.onflightStreams(), 0);
        for (const auto& stream : streams) {
            EXPECT_EQ(stream->getStatus(), StreamState::FINISHED);
            EXPECT_EQ(stream->statusInfo().code(), ErrorCode::CANCELLED);
        }
        // This CPU scheduler fixture has no KV manager. Real KV release/drain is
        // checked in EngineStopTest; retire its controlled load explicitly here.
        EXPECT_TRUE(load->abortPending());
    }
}

}  // namespace

}  // namespace rtp_llm
