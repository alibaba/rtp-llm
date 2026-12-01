#include "c10/util/intrusive_ptr.h"
#include "autil/TimeUtility.h"
#include "autil/EnvUtil.h"
#include "torch/all.h"
#include <algorithm>
#include <cstdlib>

#define private public
#include "rtp_llm/cpp/normal_engine/NormalEngine.h"
#undef private

#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/cpp/models/models_weight/W.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#define private public
#include "rtp_llm/cpp/engine_base/schedulers/PDFusionCoordinatedScheduler.h"
#undef private
#include "rtp_llm/cpp/engine_base/stream/StreamGroups.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/normal_engine/test/MockEngine.h"
#include "rtp_llm/cpp/telemetry/PhaseSpanSynthesizer.h"
#include "rtp_llm/cpp/telemetry/TelemetryRuntime.h"
#include "opentelemetry/exporters/memory/in_memory_span_exporter_factory.h"
#include "gmock/gmock-actions.h"
#include "gmock/gmock-function-mocker.h"
#include "gtest/gtest.h"
#include <limits>
#include <memory>
#include <pybind11/embed.h>
#include <set>
#include <sys/wait.h>
#include <unistd.h>

namespace py = pybind11;

using namespace std;
namespace W = rtp_llm::W;

namespace rtp_llm {

class NormalEngineTest: public DeviceTestBase {
public:
};

namespace {
class AdaptiveEnvScope {
public:
    AdaptiveEnvScope():
        present_(std::getenv("PDFUSION_CADENCE_ADAPTIVE") != nullptr),
        value_(present_ ? std::getenv("PDFUSION_CADENCE_ADAPTIVE") : "") {
        ::setenv("PDFUSION_CADENCE_ADAPTIVE", "0", 1);
    }
    ~AdaptiveEnvScope() {
        if (present_)
            ::setenv("PDFUSION_CADENCE_ADAPTIVE", value_.c_str(), 1);
        else
            ::unsetenv("PDFUSION_CADENCE_ADAPTIVE");
    }

private:
    bool        present_;
    std::string value_;
};
}  // namespace

TEST_F(NormalEngineTest, testAdaptiveAutomaticallySelectsCoordinatorWithoutLegacyConfiguration) {
    AdaptiveEnvScope scope;
    auto             engine = createMockEngine(CustomConfig{}, /*start_loop=*/false);
    ::setenv("PDFUSION_CADENCE_ADAPTIVE", "1", 1);
    engine->pd_sep_config.role_type = RoleType::PDFUSION;
    auto& parallel                  = engine->parallelism_config;
    parallel.tp_size                = 1;
    parallel.pp_size                = 1;
    auto& fifo                      = engine->runtime_config.fifo_scheduler_config;
    fifo.max_context_batch_size     = 1;
    fifo.pdfusion_schedule_trace    = false;
    fifo.pdfusion_coord_group_id    = "adaptive-selection-unit-test";
    fifo.pdfusion_coord_mode        = "off";
    fifo.pdfusion_scheduler_mode    = "";
    for (int ranks : {2, 4, 8}) {
        parallel.dp_size = parallel.ep_size = parallel.world_size = parallel.local_world_size = ranks;
        for (const auto& ratio : {"", "0", "7", "1/7", "invalid"}) {
            fifo.decode_prefill_ratio = ratio;
            engine->initScheduler();
            auto* coordinated = dynamic_cast<PDFusionCoordinatedScheduler*>(engine->scheduler_.get());
            ASSERT_NE(coordinated, nullptr);
            EXPECT_EQ(coordinated->cadenceConfig().adaptive, 1);
            EXPECT_EQ(coordinated->decode_steps_, 1);
            EXPECT_EQ(fifo.pdfusion_coord_mode, "off");
            EXPECT_EQ(fifo.pdfusion_scheduler_mode, "");
            EXPECT_EQ(fifo.decode_prefill_ratio, ratio);
        }
    }
}

TEST_F(NormalEngineTest, testDisabledAdaptivePreservesFifoRatioAndExplicitCadenceSelection) {
    AdaptiveEnvScope scope;
    auto             engine = createMockEngine(CustomConfig{}, /*start_loop=*/false);
    engine->pd_sep_config.role_type = RoleType::PDFUSION;
    auto& fifo                      = engine->runtime_config.fifo_scheduler_config;
    fifo.pdfusion_coord_mode        = "off";
    fifo.pdfusion_scheduler_mode    = "";
    engine->initScheduler();
    EXPECT_NE(dynamic_cast<FIFOScheduler*>(engine->scheduler_.get()), nullptr);
    fifo.pdfusion_scheduler_mode = "ratio";
    fifo.decode_prefill_ratio    = "7";
    engine->initScheduler();
    auto* ratio = dynamic_cast<PDFusionRatioScheduler*>(engine->scheduler_.get());
    ASSERT_NE(ratio, nullptr);
    EXPECT_EQ(dynamic_cast<PDFusionCoordinatedScheduler*>(ratio), nullptr);
    EXPECT_EQ(ratio->decode_prefill_step_, 7);
    auto& parallel   = engine->parallelism_config;
    parallel.tp_size = parallel.pp_size = 1;
    parallel.dp_size = parallel.ep_size = parallel.world_size = parallel.local_world_size = 4;
    fifo.max_context_batch_size                                                           = 1;
    fifo.pdfusion_schedule_trace                                                          = false;
    fifo.pdfusion_coord_group_id = "legacy-selection-unit-test";
    fifo.pdfusion_coord_mode     = "cadence";
    engine->initScheduler();
    auto* coordinated = dynamic_cast<PDFusionCoordinatedScheduler*>(engine->scheduler_.get());
    ASSERT_NE(coordinated, nullptr);
    EXPECT_EQ(coordinated->cadenceConfig().adaptive, 0);
    EXPECT_EQ(coordinated->decode_steps_, 7);
    parallel.dp_size = parallel.ep_size = parallel.world_size = parallel.local_world_size = 8;
    engine->initScheduler();
    EXPECT_NE(dynamic_cast<PDFusionCoordinatedScheduler*>(engine->scheduler_.get()), nullptr);
    for (int ranks : {6, 16}) {
        parallel.dp_size = parallel.ep_size = parallel.world_size = parallel.local_world_size = ranks;
        EXPECT_THROW(engine->initScheduler(), std::exception);
    }
}

TEST_F(NormalEngineTest, testCoordinatedDecodeAsyncOptIn) {
    if (const char* scenario = std::getenv("CADENCE_ASYNC_ENGINE_CHILD")) {
        AdaptiveEnvScope scope;
        auto engine = createMockEngine(CustomConfig{}, /*start_loop=*/false);
        auto& parallel = engine->parallelism_config;
        parallel.tp_size = parallel.pp_size = 1;
        parallel.dp_size = parallel.ep_size = parallel.world_size = parallel.local_world_size = 4;
        auto& fifo = engine->runtime_config.fifo_scheduler_config;
        fifo.max_context_batch_size = 1;
        fifo.pdfusion_coord_group_id = "async-gate-test";
        fifo.pdfusion_scheduler_mode = "ratio";
        fifo.pdfusion_coord_mode = "cadence";
        fifo.decode_prefill_ratio = "1";
        const bool allowed = std::string(scenario) == "allowed";
        if (allowed) {
            EXPECT_NO_THROW(engine->initScheduler());
            EXPECT_TRUE(engine->coordinated_decode_async_);
            fifo.prefill_async_scheduling = true;
            EXPECT_THROW(engine->initScheduler(), std::exception);
        } else {
            EXPECT_THROW(engine->initScheduler(), std::exception);
        }
        return;
    }
    for (const char* scenario : {"default", "invalid", "allowed"}) {
        SCOPED_TRACE(scenario);
        const auto pid = fork();
        ASSERT_GE(pid, 0);
        if (pid == 0) {
            setenv("CADENCE_ASYNC_ENGINE_CHILD", scenario, 1);
            setenv("PDFUSION_CADENCE_DECODE_ASYNC", std::string(scenario) == "default" ? "0" : "1", 1);
            setenv("RTP_LLM_STREAM_ASYNC", "1", 1);
            setenv("RTP_LLM_DROP_BROAD_SYNC", "1", 1);
            setenv("RTP_LLM_DEVICE_INPUT", std::string(scenario) == "allowed" ? "1" : "0", 1);
            execl("/proc/self/exe", "engine_test_bin",
                  "--gtest_filter=NormalEngineTest.testCoordinatedDecodeAsyncOptIn", nullptr);
            _exit(127);
        }
        int status = 0;
        ASSERT_EQ(waitpid(pid, &status, 0), pid);
        ASSERT_TRUE(WIFEXITED(status));
        EXPECT_EQ(WEXITSTATUS(status), 0);
    }
}

TEST_F(NormalEngineTest, testCoordinatedDecodeAsyncPhaseBoundaries) {
    class ScriptedScheduler: public PDFusionCoordinatedScheduler {
    public:
        using PDFusionCoordinatedScheduler::PDFusionCoordinatedScheduler;
        absl::StatusOr<std::list<GenerateStreamPtr>> schedule() override {
            plan_ = next_plan;
            final_real_count_ = plan_ == PDFusionPlan::IDLE ? 0 : 1;
            model_completed_ = false;
            return std::list<GenerateStreamPtr>{};
        }
        PDFusionPlan next_plan = PDFusionPlan::DECODE;
    };
    class CountingExecutor: public Executor {
    public:
        absl::Status process(const std::list<GenerateStreamPtr>&, int64_t) override {
            ++processes;
            if (throw_error) throw std::runtime_error("process error");
            return fail ? absl::InternalError("process error") : absl::OkStatus();
        }
        void drainAsyncBookkeeping() override { ++drains; }
        int processes = 0, drains = 0;
        bool fail = false, throw_error = false;
    };
    AdaptiveEnvScope scope;
    auto engine = createMockEngine(CustomConfig{}, /*start_loop=*/false);
    auto& parallel = engine->parallelism_config;
    parallel.tp_size = parallel.pp_size = 1;
    parallel.dp_size = parallel.ep_size = parallel.world_size = parallel.local_world_size = 4;
    auto& fifo = engine->runtime_config.fifo_scheduler_config;
    fifo.max_context_batch_size = 1;
    fifo.pdfusion_coord_group_id = "async-boundary-test";
    fifo.decode_prefill_ratio = "1";
    auto scheduler = std::make_unique<ScriptedScheduler>(engine->runtime_config, engine->model_config_,
        engine->pd_sep_config, parallel, engine->model_specific_config, engine->resource_context_.cache_manager);
    auto* scripted = scheduler.get();
    engine->scheduler_ = std::move(scheduler);
    auto executor = std::make_unique<CountingExecutor>();
    auto* counter = executor.get();
    engine->executor_ = std::move(executor);
    engine->coordinated_decode_async_ = true;
    ASSERT_TRUE(engine->step().ok());
    ASSERT_TRUE(engine->step().ok());
    EXPECT_EQ(counter->drains, 0);
    EXPECT_EQ(counter->processes, 2);
    scripted->next_plan = PDFusionPlan::PREFILL;
    ASSERT_TRUE(engine->step().ok());
    EXPECT_EQ(counter->drains, 1);
    scripted->next_plan = PDFusionPlan::DECODE;
    ASSERT_TRUE(engine->step().ok());
    scripted->next_plan = PDFusionPlan::IDLE;
    ASSERT_TRUE(engine->step().ok());
    EXPECT_EQ(counter->drains, 2);
    scripted->next_plan = PDFusionPlan::DECODE;
    counter->fail = true;
    EXPECT_FALSE(engine->step().ok());
    EXPECT_EQ(counter->drains, 3);
    EXPECT_FALSE(engine->coordinated_async_decode_in_flight_);
    counter->fail = false;
    counter->throw_error = true;
    EXPECT_THROW(engine->step(), std::runtime_error);
    EXPECT_EQ(counter->drains, 4);
    EXPECT_FALSE(engine->coordinated_async_decode_in_flight_);
}

TEST_F(NormalEngineTest, testFakePrefillParticipatesAsContextWhileDecodeRemainsDecode) {
    auto engine = createMockEngine(CustomConfig{}, /*start_loop=*/false);
    engine->pd_sep_config.role_type = RoleType::PDFUSION;

    std::list<GenerateStreamPtr> prefill;
    engine->mayAddFakeStream(prefill, /*global_prefill=*/true, /*coordinated=*/true);
    ASSERT_EQ(prefill.size(), 1u);
    EXPECT_TRUE(prefill.front()->isFakeStream());
    EXPECT_TRUE(prefill.front()->isContextStream());
    EXPECT_EQ(prefill.front()->currentExecuteTokenSize(), 1u);
    StreamGroups prefill_groups(prefill);
    EXPECT_EQ(prefill_groups.totalContextBatchSize(), 1u);
    EXPECT_EQ(prefill_groups.totalDecodeBatchSize(), 0u);

    std::list<GenerateStreamPtr> decode;
    engine->mayAddFakeStream(decode, /*global_prefill=*/false, /*coordinated=*/true);
    ASSERT_EQ(decode.size(), 1u);
    EXPECT_TRUE(decode.front()->isFakeStream());
    EXPECT_FALSE(decode.front()->isContextStream());
    StreamGroups decode_groups(decode);
    EXPECT_EQ(decode_groups.totalContextBatchSize(), 0u);
    EXPECT_EQ(decode_groups.totalDecodeBatchSize(), 1u);

    auto existing = prefill.front();
    engine->mayAddFakeStream(prefill, /*global_prefill=*/true, /*coordinated=*/true);
    ASSERT_EQ(prefill.size(), 1u);
    EXPECT_EQ(prefill.front(), existing);
}

TEST_F(NormalEngineTest, testDSparkCoordinatedSchedulerSelectionAndFakeStreamContract) {
    AdaptiveEnvScope scope;
    auto engine = createMockEngine(CustomConfig{}, /*start_loop=*/false);
    ModelConfig model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.pd_sep_config.role_type = params.parallelism_config.role_type = RoleType::PDFUSION;
    params.device_resource_config.enable_layer_micro_batch = 0;
    params.sp_config.type = SP_TYPE_DSPARK;
    params.sp_config.gen_num_per_cycle = 5;
    params.sp_config.sp_dspark_mask_token_id = 0;
    auto draft = std::make_unique<EngineInitParams>(params);
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    draft->gpt_weights.dspark_markov_w1 = torch::zeros({model_config.vocab_size, 1}, options);
    draft->gpt_weights.dspark_markov_w2 = torch::zeros({model_config.vocab_size, 1}, options);
    auto drafts = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
    drafts->push_back(std::move(draft));
    engine->propose_params_ = std::make_unique<ProposeModelEngineInitParams>(SP_TYPE_DSPARK, 5, std::move(drafts));
    auto mtp = std::make_unique<MtpExecutor>(params, engine->propose_params_, nullptr);
    auto* executor = mtp.get();
    engine->executor_ = std::move(mtp);
    engine->sp_config.gen_num_per_cycle = 5;
    engine->pd_sep_config.role_type = RoleType::PDFUSION;
    auto& parallel = engine->parallelism_config;
    parallel.tp_size = parallel.pp_size = 1;
    parallel.dp_size = parallel.ep_size = parallel.world_size = parallel.local_world_size = 4;
    auto& fifo = engine->runtime_config.fifo_scheduler_config;
    fifo.max_context_batch_size = 1;
    fifo.pdfusion_coord_group_id = "dspark-selection-unit-test";
    fifo.pdfusion_scheduler_mode = "ratio";
    fifo.pdfusion_coord_mode = "cadence";
    engine->initScheduler();
    ASSERT_NE(dynamic_cast<PDFusionCoordinatedScheduler*>(engine->scheduler_.get()), nullptr);
    ::setenv("PDFUSION_CADENCE_ADAPTIVE", "1", 1);
    fifo.pdfusion_coord_mode = "off";
    engine->initScheduler();
    ASSERT_NE(dynamic_cast<PDFusionCoordinatedScheduler*>(engine->scheduler_.get()), nullptr);
    std::list<GenerateStreamPtr> decode, prefill;
    engine->mayAddFakeStream(decode, false, true);
    ASSERT_EQ(decode.size(), 1u);
    ASSERT_TRUE(decode.front()->isFakeStream());
    EXPECT_FALSE(decode.front()->isContextStream());
    auto sp_buffer = decode.front()->getSPOutputBuffer();
    ASSERT_NE(sp_buffer, nullptr);
    EXPECT_EQ((std::vector<int64_t>{1, 1}), sp_buffer->tokens.sizes().vec());
    EXPECT_FALSE(sp_buffer->all_probs.defined());
    EXPECT_FALSE(sp_buffer->hidden_states.defined());
    EXPECT_FALSE(decode.front()->getProposeTokensGpu().defined());
    engine->mayAddFakeStream(prefill, true, true);
    ASSERT_EQ(prefill.size(), 1u);
    EXPECT_TRUE(prefill.front()->isFakeStream());
    EXPECT_TRUE(prefill.front()->isContextStream());
    executor->propose_step_ = 9;
    EXPECT_THROW(engine->initScheduler(), std::exception);
    executor->propose_step_ = 5;
    executor->dspark_packed_verify_ = true;
    EXPECT_THROW(engine->initScheduler(), std::exception);
    executor->dspark_packed_verify_ = false;
    executor->dspark_confidence_mode_ = "bounded";
    EXPECT_THROW(engine->initScheduler(), std::exception);
}

TEST_F(NormalEngineTest, testMtpFakeStreamsFollowOnlyTheCoordinatedPhase) {
    auto engine = createMockEngine(CustomConfig{}, /*start_loop=*/false);
    auto draft = std::make_unique<EngineInitParams>();
    draft->model_config_.vocab_size = engine->model_config_.vocab_size;
    auto drafts = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
    drafts->push_back(std::move(draft));
    engine->propose_params_ = std::make_unique<ProposeModelEngineInitParams>(SP_TYPE_MTP, 2, std::move(drafts));
    engine->sp_config.gen_num_per_cycle = 2;

    std::list<GenerateStreamPtr> prefill;
    engine->mayAddFakeStream(prefill, /*global_prefill=*/true, /*coordinated=*/true);
    ASSERT_EQ(prefill.size(), 1u);
    EXPECT_TRUE(prefill.front()->isFakeStream());
    EXPECT_TRUE(prefill.front()->isContextStream());
    EXPECT_ANY_THROW(engine->mayAddFakeStream(prefill, /*global_prefill=*/false, /*coordinated=*/true));

    std::list<GenerateStreamPtr> decode;
    engine->mayAddFakeStream(decode, /*global_prefill=*/false, /*coordinated=*/true);
    ASSERT_EQ(decode.size(), 1u);
    EXPECT_TRUE(decode.front()->isFakeStream());
    EXPECT_FALSE(decode.front()->isContextStream());
    EXPECT_ANY_THROW(engine->mayAddFakeStream(decode, /*global_prefill=*/true, /*coordinated=*/true));
}

TEST_F(NormalEngineTest, testExecuteStepPersistsAcrossProfilerWindows) {
    class NoopExecutor: public Executor {
    public:
        absl::Status process(const std::list<GenerateStreamPtr>&, int64_t) override {
            return absl::OkStatus();
        }
    };

    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());
    engine->executor_                  = std::make_unique<NoopExecutor>();
    engine->parallelism_config.tp_rank = 1;  // Enter process without waiting for the scheduler.
    // Twenty years at one step per millisecond; also verifies formatting beyond 32 bits.
    constexpr int64_t twenty_year_steps = 631152000000;
    engine->execute_step_               = twenty_year_steps;

    namespace tap = torch::autograd::profiler;
    for (int64_t window = 0; window < 2; ++window) {
        ASSERT_FALSE(at::hasCallbacks());
        ASSERT_TRUE(engine->step().ok());
        EXPECT_EQ(engine->execute_step_, twenty_year_steps + window * 2 + 1);

        tpi::ProfilerConfig               config(tpi::ProfilerState::KINETO, /*report_input_shapes=*/false);
        const std::set<tpi::ActivityType> activities{tpi::ActivityType::CPU};
        tap::prepareProfiler(config, activities);
        tap::enableProfiler(config, activities);
        EXPECT_TRUE(engine->step().ok());
        auto result = tap::disableProfiler();

        std::vector<std::string> execute_events;
        for (const auto& event : result->events()) {
            if (event.name().find("engine.normal.execute(") == 0) {
                execute_events.push_back(event.name());
            }
        }
        EXPECT_EQ(execute_events,
                  std::vector<std::string>{"engine.normal.execute(step="
                                           + std::to_string(twenty_year_steps + window * 2 + 2) + ",stream_size=0)"});
    }
}

TEST_F(NormalEngineTest, testPreparedPrefillTpsStartsAtConsumption) {
    class TimestampExecutor: public Executor {
    public:
        absl::Status process(const std::list<GenerateStreamPtr>&, int64_t schedule_time_us) override {
            observed_schedule_time_us = schedule_time_us;
            return absl::OkStatus();
        }
        int64_t observed_schedule_time_us = 0;
    };

    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());
    auto  executor    = std::make_unique<TimestampExecutor>();
    auto* observed    = executor.get();
    engine->executor_ = std::move(executor);
    // Empty TP batches still reach process(), without performing real collectives in this executor.
    engine->parallelism_config.tp_size = 2;
    engine->prefill_prepare_pool_ = std::make_unique<autil::LockFreeThreadPool>(1, 1, nullptr, "PrefillPrepareTest");
    ASSERT_TRUE(engine->prefill_prepare_pool_->start());
    engine->prepared_prefill_batch_.emplace(
        engine->prefill_prepare_pool_->async([&] { return engine->prepareNextPrefillBatch(); }));
    engine->prepared_prefill_batch_->wait();

    // Preparation happened before this consumer step, as it does while the previous batch runs.
    const auto consumer_start_us = autil::TimeUtility::currentTimeInMicroSeconds();
    ASSERT_TRUE(engine->step().ok());
    EXPECT_GE(observed->observed_schedule_time_us, consumer_start_us);
}

TEST_F(NormalEngineTest, testStepIdleTime) {
    auto engine = createMockEngine(CustomConfig{}, false);
    EXPECT_EQ(engine->recordExecutorTime(1, 10, /*empty_batch=*/true), -1);
    EXPECT_EQ(engine->recordExecutorTime(20, 100, false), -1);
    EXPECT_EQ(engine->recordExecutorTime(105, 205, true), -1);
    EXPECT_EQ(engine->recordExecutorTime(212, 300, false), 12);  // Gaps of 5 and 7 us.
    EXPECT_EQ(engine->recordExecutorTime(300, 400, false), 0);
}

namespace {

class EmptyThenReadyPrefillScheduler final: public SchedulerBase {
public:
    explicit EmptyThenReadyPrefillScheduler(GenerateStreamPtr stream): stream_(std::move(stream)) {}

    absl::Status enqueue(const GenerateStreamPtr&) override {
        return absl::OkStatus();
    }
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
    enqueueGroup(const std::vector<GenerateStreamPtr>& streams) override {
        return {std::vector<bool>(streams.size(), false), streams};
    }
    absl::StatusOr<std::list<GenerateStreamPtr>> schedule() override {
        if (calls.fetch_add(1) == 0) {
            first_poll.set_value();
            return std::list<GenerateStreamPtr>{};
        }
        retry_poll.set_value();
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&] { return runnable_ || stopped_; });
        return stopped_ ? std::list<GenerateStreamPtr>{} : std::list<GenerateStreamPtr>{stream_};
    }
    absl::Status stop() override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
        }
        ready_.notify_all();
        return absl::OkStatus();
    }
    void makeRunnable() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            runnable_ = true;
        }
        ready_.notify_all();
    }
    bool empty() override {
        return true;
    }
    int64_t lastScheduleTime() override {
        return 0;
    }
    int64_t onflightStreams() override {
        return 0;
    }

    std::promise<void> first_poll;
    std::promise<void> retry_poll;
    std::atomic<int>   calls{0};

private:
    GenerateStreamPtr       stream_;
    std::mutex              mutex_;
    std::condition_variable ready_;
    bool                    runnable_ = false;
    bool                    stopped_  = false;
};

}  // namespace

TEST_F(NormalEngineTest, testPrefillPrepareRetriesEmptyPollAndSealsReadyBatch) {
    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());
    auto input                             = std::make_shared<GenerateInput>();
    input->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
    input->generate_config                 = std::make_shared<GenerateConfig>();
    input->generate_config->max_new_tokens = 1;
    auto  stream                           = engine->makeStream(input);
    auto  scheduler                        = std::make_unique<EmptyThenReadyPrefillScheduler>(stream);
    auto* observed_scheduler               = scheduler.get();
    engine->scheduler_                     = std::move(scheduler);
    engine->running_                       = true;
    engine->prefill_prepare_pool_ = std::make_unique<autil::LockFreeThreadPool>(1, 1, nullptr, "PrefillRetryTest");
    ASSERT_TRUE(engine->prefill_prepare_pool_->start());

    telemetry::TelemetryRuntime::shutdown(5000);
    std::shared_ptr<opentelemetry::exporter::memory::InMemorySpanData> span_data;
    auto exporter = opentelemetry::exporter::memory::InMemorySpanExporterFactory::Create(span_data);
    telemetry::TelemetryConfig trace_config;
    trace_config.enabled = true;
    ASSERT_TRUE(telemetry::TelemetryRuntime::initWithExporter(std::move(exporter), trace_config));
    engine->startNextPrefillPrepare();
    ASSERT_EQ(observed_scheduler->first_poll.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    observed_scheduler->makeRunnable();
    // The preceding execution has not released its boundary. The worker must
    // prepare newly ready work after the first scheduler poll returned empty.
    ASSERT_TRUE(engine->prepared_prefill_batch_);
    EXPECT_EQ(engine->prepared_prefill_batch_->wait_for(std::chrono::seconds(5)), std::future_status::ready);
    auto batch = engine->prepared_prefill_batch_->get();
    EXPECT_EQ(batch.streams, std::list<GenerateStreamPtr>{stream});
    EXPECT_GT(stream->getTimeInfo().prefill_early_prepare_done_us, 0);
    EXPECT_EQ(observed_scheduler->calls.load(), 2);
    engine->prepared_prefill_batch_.reset();
    ASSERT_TRUE(engine->stop().ok());
    EXPECT_TRUE(telemetry::TelemetryRuntime::shutdown(5000));
}

TEST_F(NormalEngineTest, testPrefillPrepareStopWakesEmptyRetry) {
    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());
    auto scheduler                = std::make_unique<EmptyThenReadyPrefillScheduler>(nullptr);
    auto retry                    = scheduler->retry_poll.get_future();
    engine->scheduler_            = std::move(scheduler);
    engine->running_              = true;
    engine->prefill_prepare_pool_ = std::make_unique<autil::LockFreeThreadPool>(1, 1, nullptr, "PrefillRetryStopTest");
    ASSERT_TRUE(engine->prefill_prepare_pool_->start());
    engine->startNextPrefillPrepare();
    EXPECT_EQ(retry.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    ASSERT_TRUE(engine->stop().ok());
}

TEST_F(NormalEngineTest, testExecutorDecodesCopyRowsUsingPayloadTags) {
    class CopyPayloadProcessor: public NormalBatchStreamProcessor {
    public:
        CopyPayloadProcessor(const ModelConfig& model, const CacheConfig& config, torch::Tensor mapping):
            NormalBatchStreamProcessor(model, PDSepConfig{}, ProfilingDebugLoggingConfig{}, config, false),
            mapping_(std::move(mapping)) {}

        absl::StatusOr<GptModelInputs> gatherModelInput(const StreamGroups& groups,
                                                        TensorHolder&       holder) const override {
            auto result = NormalBatchStreamProcessor::gatherModelInput(groups, holder);
            if (!result.ok()) {
                return result.status();
            }
            auto& inputs = result.value();
            std::reverse(inputs.kv_cache_group_tags.begin(), inputs.kv_cache_group_tags.end());
            inputs.kv_cache_block_id        = inputs.kv_cache_block_id.flip({0});
            inputs.kv_cache_kernel_block_id = inputs.kv_cache_kernel_block_id.flip({0});
            inputs.kv_cache_group_types     = inputs.kv_cache_group_types.flip({0});
            inputs.kv_cache_update_mapping  = mapping_;
            return result;
        }

    private:
        torch::Tensor mapping_;
    };
    struct StopBeforeSampling {};

    ModelConfig model;
    model.num_layers                          = 2;
    model.max_seq_len                         = 128;
    model.vocab_size                          = 16;
    model.input_vocab_size                    = 16;
    model.hidden_size                         = 4;
    model.attn_config.head_num                = 1;
    model.attn_config.kv_head_num             = 1;
    model.attn_config.size_per_head           = 4;
    model.attn_config.tokens_per_block        = 2;
    model.attn_config.kernel_tokens_per_block = 2;
    CacheConfig config;
    config.layer_num          = 2;
    config.seq_size_per_block = 2;
    config.dtype              = DataType::TYPE_FP16;
    config.fromGroupedSpecs({test::makeResolvedMhaSpec(config.dtype, 1, 4, 2, "first"),
                             test::makeResolvedMhaSpec(config.dtype, 1, 4, 2, "second")},
                            {{0}, {1}},
                            {CacheGroupType::FULL, CacheGroupType::FULL});
    config.finalizeBlockNums(4, RuntimeConfig{});
    auto manager = std::make_shared<KVCacheManager>(config);
    ASSERT_TRUE(manager->init());

    auto blockBytes = [&](int layer, const std::string& tag, int block) {
        auto addr = manager->convertIndexToAddr(layer, tag, block);
        return torch::from_blob(addr.kv_addr,
                                {static_cast<int64_t>(config.group(tag).kvBlockStrideBytes())},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
    };
    auto first_src  = blockBytes(0, "first", 1);
    auto first_dst  = blockBytes(0, "first", 2);
    auto second_src = blockBytes(1, "second", 1);
    auto second_dst = blockBytes(1, "second", 2);
    first_src.fill_(11);
    second_src.fill_(22);

    EngineInitParams params;
    params.model_id      = 0;
    params.model_config_ = model;
    params.py_model      = py::none();
    NormalExecutor executor(params, manager, false);
    bool           reached_model = false;
    executor.setModel(std::make_unique<MockModel>(model.vocab_size, [&](const GptModelInputs& inputs) {
        reached_model = true;
        EXPECT_EQ(inputs.kv_cache_group_tags, (std::vector<std::string>{"second", "first"}));
        throw StopBeforeSampling{};
    }));

    for (const bool invalid_row : {false, true}) {
        SCOPED_TRACE(invalid_row);
        first_dst.fill_(33);
        second_dst.fill_(44);
        reached_model = false;
        auto mapping  = invalid_row ? torch::tensor({0, 1, 2, 2, 1, 2}, torch::kInt32).reshape({2, 3}) :
                                      torch::tensor({0, 1, 2}, torch::kInt32).reshape({1, 3});
        executor.setBatchProcessor(std::make_unique<CopyPayloadProcessor>(model, config, mapping));
        auto query                   = std::make_shared<GenerateInput>();
        query->input_ids             = torch::tensor({1, 2, 3}, torch::kInt32);
        query->generate_config       = std::make_shared<GenerateConfig>();
        query->need_release_resource = false;
        auto stream = std::make_shared<NormalGenerateStream>(query, model, RuntimeConfig{}, ResourceContext{}, nullptr);
        BatchKVCacheResource resource;
        resource.resetBatchSize(1);
        resource.initGroups(config.topologyPtr());
        resource.mutableBlockIds(0, "first").assign({1, 2});
        resource.mutableBlockIds(0, "second").assign({1, 2});
        stream->setKVCache(resource);
        if (invalid_row) {
            EXPECT_ANY_THROW((void)executor.process({stream}));
            EXPECT_FALSE(reached_model);
        } else {
            EXPECT_THROW((void)executor.process({stream}), StopBeforeSampling);
            EXPECT_TRUE(reached_model);
        }
        runtimeSyncAndCheck();
        EXPECT_TRUE(first_src.cpu().eq(11).all().item<bool>());
        EXPECT_TRUE(second_src.cpu().eq(22).all().item<bool>());
        EXPECT_TRUE(first_dst.cpu().eq(33).all().item<bool>());
        EXPECT_TRUE(second_dst.cpu().eq(invalid_row ? 44 : 22).all().item<bool>());
    }
}

TEST_F(NormalEngineTest, testDecodeWarmupReserveTokensAreConvertedToBlocksAfterAddition) {
    EXPECT_EQ(NormalEngine::warmUpReservedBlockCount(/*seq_len=*/7, /*reserve_tokens=*/1, /*tokens_per_block=*/8), 1u);
    EXPECT_EQ(NormalEngine::warmUpReservedBlockCount(/*seq_len=*/8, /*reserve_tokens=*/1, /*tokens_per_block=*/8), 2u);
    EXPECT_EQ(NormalEngine::warmUpReservedBlockCount(/*seq_len=*/7, /*reserve_tokens=*/9, /*tokens_per_block=*/8), 2u);
    EXPECT_EQ(NormalEngine::warmUpReservedBlockCount(/*seq_len=*/9, /*reserve_tokens=*/8, /*tokens_per_block=*/8), 3u);
    EXPECT_EQ(NormalEngine::warmUpReservedBlockCount(/*seq_len=*/0, /*reserve_tokens=*/0, /*tokens_per_block=*/8), 0u);
    EXPECT_EQ(NormalEngine::warmUpReservedBlockCount(/*seq_len=*/8, /*reserve_tokens=*/0, /*tokens_per_block=*/8), 1u);
    EXPECT_ANY_THROW(
        NormalEngine::warmUpReservedBlockCount(/*seq_len=*/1, /*reserve_tokens=*/1, /*tokens_per_block=*/0));
    EXPECT_ANY_THROW(NormalEngine::warmUpReservedBlockCount(
        std::numeric_limits<size_t>::max(), /*reserve_tokens=*/1, /*tokens_per_block=*/8));
}

TEST(NormalEnginePolicyTest, testBatchDecodeSchedulerCannotSuppressMultiDpMtpFakePrefill) {
    EXPECT_FALSE(NormalEngine::shouldAddMtpFakePrefill(
        /*has_prefill=*/true, /*use_batch_decode_scheduler=*/true, /*dp_size=*/2));
    EXPECT_FALSE(NormalEngine::shouldAddMtpFakePrefill(
        /*has_prefill=*/false, /*use_batch_decode_scheduler=*/true, /*dp_size=*/1));
    EXPECT_TRUE(NormalEngine::shouldAddMtpFakePrefill(
        /*has_prefill=*/false, /*use_batch_decode_scheduler=*/true, /*dp_size=*/2));
    EXPECT_TRUE(NormalEngine::shouldAddMtpFakePrefill(
        /*has_prefill=*/false, /*use_batch_decode_scheduler=*/false, /*dp_size=*/1));
}

TEST(NormalEnginePolicyTest, testPrefillOnlyStreamDoesNotReserveSpeculativeSteps) {
    EXPECT_EQ(NormalEngine::reserveStepForStream(/*configured_reserve_step=*/4, /*is_prefill_only=*/true), 0);
    EXPECT_EQ(NormalEngine::reserveStepForStream(/*configured_reserve_step=*/4, /*is_prefill_only=*/false), 4);
    EXPECT_EQ(NormalEngine::reserveStepForStream(/*configured_reserve_step=*/0, /*is_prefill_only=*/true), 0);
}

TEST_F(NormalEngineTest, testMakeStreamReservesKVBeforeEnqueue) {
    struct ReserveCase {
        const char* name;
        int         engine_reserve;
        int         prompt_length;
        bool        prefill_only;
        size_t      expected_blocks;
    };
    const ReserveCase cases[] = {
        {"none_boundary", 0, 8, false, 1},
        {"none_cross_boundary", 0, 9, false, 2},
        {"MTP_boundary", 5, 3, false, 1},
        {"MTP_cross_boundary", 5, 4, false, 2},
        {"DSpARK", 12, 7, false, 3},
        {"prefill_only_boundary", 12, 8, true, 1},
        {"prefill_only_cross_boundary", 12, 9, true, 2},
    };

    for (bool prefill_only : {false, true}) {
        SCOPED_TRACE(testing::Message() << "prefill_only=" << prefill_only);
        CustomConfig config;
        config.role_type        = prefill_only ? RoleType::PREFILL : RoleType::DECODE;
        config.tokens_per_block = 8;
        auto engine             = createMockEngine(config);
        ASSERT_TRUE(engine->stop().ok());
        ASSERT_EQ(engine->getCacheManager()->cacheConfig().seq_size_per_block, 8u);

        for (const auto& test_case : cases) {
            if (test_case.prefill_only != prefill_only) {
                continue;
            }
            SCOPED_TRACE(test_case.name);
            // Inject the constructor's reserve into the real engine after joining its loop;
            // no speculative executor is needed to exercise pre-enqueue KV allocation.
            engine->reserve_step_                  = test_case.engine_reserve;
            auto query                             = make_shared<GenerateInput>();
            query->input_ids                       = torch::arange(1, test_case.prompt_length + 1, torch::kInt32);
            query->generate_config                 = make_shared<GenerateConfig>();
            query->generate_config->max_new_tokens = prefill_only ? 0 : 1;

            auto stream = engine->makeStream(query);
            ASSERT_NE(stream, nullptr);
            ASSERT_FALSE(stream->hasError());
            ASSERT_EQ(stream->seqLength(), test_case.prompt_length);
            ASSERT_EQ(stream->curBlocksNum(), 0u);
            const size_t expected_reserve = prefill_only ? 0 : test_case.engine_reserve;
            EXPECT_EQ(stream->reserveStep(), expected_reserve);
            EXPECT_EQ(stream->completeTokenIdsPtr()->getReserveStep(), expected_reserve);
            EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);

            // Match DecodeRpcServer's allocation before P/D handoff and enqueue.
            const auto status = stream->streamCacheResource().initKVBlock();
            ASSERT_TRUE(status.ok()) << status.ToString();
            EXPECT_EQ(stream->curBlocksNum(), test_case.expected_blocks);
            EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
        }
    }
}

TEST(NormalEnginePolicyTest, testEmptyBatchEarlyReturnPreservesRequiredAlignment) {
    EXPECT_TRUE(NormalEngine::shouldEarlyReturnEmptyBatch(
        /*streams_empty=*/true, /*tp_size=*/1, /*enable_ffn_disaggregate=*/false));
    EXPECT_FALSE(NormalEngine::shouldEarlyReturnEmptyBatch(
        /*streams_empty=*/true, /*tp_size=*/1, /*enable_ffn_disaggregate=*/true));
    EXPECT_FALSE(NormalEngine::shouldEarlyReturnEmptyBatch(
        /*streams_empty=*/true, /*tp_size=*/2, /*enable_ffn_disaggregate=*/false));
    EXPECT_FALSE(NormalEngine::shouldEarlyReturnEmptyBatch(
        /*streams_empty=*/false, /*tp_size=*/1, /*enable_ffn_disaggregate=*/false));
}

TEST_F(NormalEngineTest, testWarmUpInputLengthAccountsForReserve) {
    EXPECT_EQ(warmUpInputLength(64, 0), 63u);
    EXPECT_EQ(warmUpInputLength(64, 17), 47u);
    EXPECT_ANY_THROW((void)warmUpInputLength(1, 0));
    EXPECT_ANY_THROW((void)warmUpInputLength(17, 17));
}

TEST_F(NormalEngineTest, testDecodeWarmupUsesWarmupCacheTopology) {
    CustomConfig config;

    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    runtime_config.warm_up         = true;
    auto params                    = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);
    params.pd_sep_config.role_type = RoleType::DECODE;

    bool saw_decode_warmup             = false;
    NormalExecutor::test_model_factory = [&](const GptModelInitParams&) {
        return std::make_unique<MockModel>(model_config.vocab_size, [&](const GptModelInputs& inputs) {
            if (!inputs.warmup) {
                return;
            }
            saw_decode_warmup = true;
            EXPECT_EQ(inputs.kv_cache_group_tags, (std::vector<std::string>{"full"}));
            ASSERT_TRUE(inputs.kv_cache_block_id.defined());
            ASSERT_TRUE(inputs.kv_cache_kernel_block_id.defined());
            EXPECT_EQ(inputs.kv_cache_block_id.size(0), 1);
            EXPECT_EQ(inputs.kv_cache_kernel_block_id.size(0), 1);
        });
    };
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    } factory_reset_guard;

    auto engine = std::make_shared<NormalEngine>(params, nullptr);

    EXPECT_TRUE(saw_decode_warmup);
}

TEST_F(NormalEngineTest, testCacheManagerInitFailureDoesNotPublishPartialState) {
    ModelConfig model;
    model.num_layers                          = 1;
    model.attn_config.head_num                = 1;
    model.attn_config.kv_head_num             = 1;
    model.attn_config.size_per_head           = 1;
    model.attn_config.tokens_per_block        = 1;
    model.attn_config.kernel_tokens_per_block = 1;
    model.kv_cache_spec_descs                 = {{{"default", KVCacheSpecType::MultiHeadAttention}}};
    const auto config                         = CacheConfigCreator::createWarmupConfig(model, {});

    auto            previous  = std::make_shared<KVCacheManager>(config, /*warmup=*/true);
    auto            candidate = std::make_shared<KVCacheManager>(config, /*warmup=*/true);
    ResourceContext resource_context;
    resource_context.cache_manager = previous;
    resource_context.role_type     = RoleType::PREFILL;
    int group_num                  = 17;

    EXPECT_ANY_THROW(NormalEngine::initializeAndPublishCacheManager(
        resource_context, group_num, RoleType::DECODE, candidate, [](KVCacheManager&) { return false; }));
    EXPECT_EQ(resource_context.cache_manager, previous);
    EXPECT_EQ(resource_context.role_type, RoleType::PREFILL);
    EXPECT_EQ(group_num, 17);
}

TEST_F(NormalEngineTest, testRejectGenerationPrefillWithSpeculativeBeforeRunnerCreation) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.hw_kernel_config.enable_cuda_graph                        = true;
    params.hw_kernel_config.generation_prefill_capture_token_buckets = {8, 16};
    params.parallelism_config.role_type                              = RoleType::PDFUSION;
    params.pd_sep_config.role_type                                   = RoleType::PDFUSION;

    // Exercise the real constructor, not just the wrapper ownership predicate.
    // Both the configured execution mode and a supplied propose model must
    // reject the combination before warmup, KV allocation or runner creation.
    for (const auto speculative_type : {SP_TYPE_MTP, SP_TYPE_DSPARK, SP_TYPE_NONE}) {
        for (const bool has_propose_model : {false, true}) {
            if (speculative_type == SP_TYPE_NONE && !has_propose_model) {
                continue;
            }
            SCOPED_TRACE(::testing::Message() << "speculative_type=" << static_cast<int>(speculative_type)
                                              << " has_propose_model=" << has_propose_model);
            params.sp_config.type = speculative_type;
            auto propose_params =
                has_propose_model ? std::make_unique<ProposeModelEngineInitParams>(SP_TYPE_MTP, 2) : nullptr;
            try {
                NormalEngine engine(params, std::move(propose_params));
                FAIL() << "explicit generation-prefill/speculative combination must fail initialization";
            } catch (const std::exception& error) {
                EXPECT_NE(std::string(error.what())
                              .find("GENERATION_PREFILL_CAPTURE_CONFIG does not support speculative execution"),
                          std::string::npos)
                    << error.what();
            }
        }
    }
}

TEST_F(NormalEngineTest, testRejectUnsupportedPrefillAsyncBeforeWarmup) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          base = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    base.runtime_config.fifo_scheduler_config.prefill_async_scheduling = true;
    base.parallelism_config.role_type                                  = RoleType::PREFILL;
    base.pd_sep_config.role_type                                       = RoleType::PREFILL;
    base.runtime_config.warm_up                                        = true;

    // A rejected constructor must never reach even the warmup model factory.
    int factory_calls                  = 0;
    NormalExecutor::test_model_factory = [&](const GptModelInitParams&) {
        ++factory_calls;
        return std::make_unique<MockModel>(model_config.vocab_size);
    };
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    } factory_reset_guard;

    const auto check = [&](const EngineInitParams&                       params,
                           const char*                                   expected,
                           std::unique_ptr<ProposeModelEngineInitParams> proposer = nullptr) {
        try {
            NormalEngine engine(params, std::move(proposer), false);
            FAIL() << "unsupported Prefill async combination must fail initialization";
        } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find(expected), std::string::npos) << error.what();
        }
        EXPECT_EQ(factory_calls, 0);
    };
    for (int variant = 0; variant < 5; ++variant) {
        auto params = base;
        switch (variant) {
            case 0:
                params.pd_sep_config.role_type = RoleType::DECODE;
                break;
            case 1:
                params.parallelism_config.dp_size = 2;
                break;
            case 2:
                params.parallelism_config.pp_size = 2;
                break;
            case 3:
                params.ffn_disaggregate_config.enable_ffn_disaggregate = true;
                break;
            case 4:
                params.runtime_config.use_batch_decode_scheduler = true;
                break;
        }
        SCOPED_TRACE(variant);
        check(params, "Prefill async scheduling requires");
    }
    auto wrong_proposer           = base;
    wrong_proposer.sp_config.type = SP_TYPE_DSPARK;
    check(wrong_proposer,
          "Prefill async scheduling requires",
          std::make_unique<ProposeModelEngineInitParams>(SP_TYPE_MTP, 1));
    auto graph                                      = base;
    graph.hw_kernel_config.enable_cuda_graph        = true;
    graph.hw_kernel_config.prefill_capture_seq_lens = {8};
    check(graph, "does not support Prefill CUDA graph");
    graph.hw_kernel_config.prefill_capture_seq_lens.clear();
    graph.hw_kernel_config.generation_prefill_capture_token_buckets = {8};
    graph.runtime_config.warm_up                                    = false;
    { NormalEngine engine(graph, nullptr, false); }
    EXPECT_GT(factory_calls, 0);
    factory_calls = 0;
    for (const char* name :
         {"RTP_LLM_MTP_ASYNC_PREPARE", "RTP_LLM_MTP_ASYNC_DEVICE_STATE", "RTP_LLM_DROP_BROAD_SYNC"}) {
        autil::EnvGuard flag(name, "1");
        check(base, name);
    }
}

TEST_F(NormalEngineTest, testPrefillAsyncIsolationLeavesOffConstructorUnchanged) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    ASSERT_FALSE(params.runtime_config.fifo_scheduler_config.prefill_async_scheduling);
    params.runtime_config.warm_up                                    = false;
    params.hw_kernel_config.enable_cuda_graph                        = true;
    params.hw_kernel_config.prefill_capture_seq_lens                 = {8};
    params.hw_kernel_config.generation_prefill_capture_token_buckets = {8};
    autil::EnvGuard async_prepare("RTP_LLM_MTP_ASYNC_PREPARE", "1");
    autil::EnvGuard device_state("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1");
    autil::EnvGuard drop_sync("RTP_LLM_DROP_BROAD_SYNC", "1");
    NormalExecutor::test_model_factory = [vocab = model_config.vocab_size](const GptModelInitParams&) {
        return std::make_unique<MockModel>(vocab);
    };
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    } factory_reset_guard;
    NormalEngine engine(params, nullptr, false);
    EXPECT_FALSE(engine.prefill_prepare_pool_);
    EXPECT_TRUE(engine.stop().ok());
}

TEST_F(NormalEngineTest, testPrefillAsyncStopDrainsPreparedCancelledRequest) {
    CustomConfig config;
    config.role_type = RoleType::PREFILL;
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params          = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);
    params.runtime_config.warm_up = false;
    params.runtime_config.fifo_scheduler_config.prefill_async_scheduling = true;
    params.runtime_config.max_generate_batch_size                        = 1;

    std::promise<void> entered_forward;
    std::promise<void> release_forward;
    auto               released = release_forward.get_future().share();
    std::atomic<int>   forwards{0};
    NormalExecutor::test_model_factory = [&](const GptModelInitParams&) {
        return std::make_unique<MockModel>(model_config.vocab_size, [&](const GptModelInputs&) {
            if (forwards.fetch_add(1) == 0) {
                entered_forward.set_value();
                // Bound failure cleanup too: an assertion cannot strand the engine loop.
                EXPECT_EQ(released.wait_for(std::chrono::seconds(10)), std::future_status::ready);
            }
        });
    };
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    } factory_reset_guard;
    NormalEngine engine(params, nullptr);
    const auto   request = [] {
        auto input                             = std::make_shared<GenerateInput>();
        input->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
        input->generate_config                 = std::make_shared<GenerateConfig>();
        input->generate_config->max_new_tokens = 1;
        return input;
    };
    auto a = engine.enqueue(request());
    ASSERT_EQ(entered_forward.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    auto       b        = engine.enqueue(request());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!b->hasPendingAsyncBookkeeping() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(b->hasPendingAsyncBookkeeping());
    b->reportError(ErrorCode::CANCELLED, "cancel prepared request");
    auto stopping = std::async(std::launch::async, [&] { return engine.stop(); });
    EXPECT_EQ(stopping.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    EXPECT_TRUE(a->hasPendingAsyncBookkeeping());
    EXPECT_TRUE(b->hasPendingAsyncBookkeeping());
    release_forward.set_value();
    ASSERT_EQ(stopping.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_TRUE(stopping.get().ok());
    EXPECT_FALSE(a->hasPendingAsyncBookkeeping());
    EXPECT_FALSE(b->hasPendingAsyncBookkeeping());
    EXPECT_TRUE(b->hasError());
    EXPECT_EQ(a->curBlocksNum(), 0);
    EXPECT_EQ(b->curBlocksNum(), 0);
    EXPECT_TRUE(engine.getScheduler().empty());
}

TEST_F(NormalEngineTest, testPrefillAsyncRechecksPreparedCancellationAndTimeout) {
    // Block A after lookahead starts, then wait for B's complete host preparation.
    // The engine keeps running after cancellation, so shutdown cannot hide a forward.
    for (int variant = 0; variant < 3; ++variant) {
        SCOPED_TRACE(variant);
        CustomConfig config;
        config.role_type = RoleType::PREFILL;
        ModelConfig   model_config;
        RuntimeConfig runtime_config;
        KVCacheConfig kv_cache_config;
        auto          params          = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);
        params.runtime_config.warm_up = false;
        params.runtime_config.fifo_scheduler_config.prefill_async_scheduling = true;
        params.runtime_config.max_generate_batch_size                        = 2;

        std::promise<void>                entered_a;
        std::promise<void>                release_a;
        std::promise<void>                entered_b;
        std::promise<void>                release_b;
        std::promise<void>                entered_c;
        auto                              released   = release_a.get_future().share();
        auto                              released_b = release_b.get_future().share();
        std::vector<std::vector<int32_t>> forwarded;
        NormalExecutor::test_model_factory = [&](const GptModelInitParams&) {
            return std::make_unique<MockModel>(model_config.vocab_size, [&](const GptModelInputs& inputs) {
                auto tokens = inputs.combo_tokens.cpu().contiguous();
                forwarded.emplace_back(tokens.data_ptr<int32_t>(), tokens.data_ptr<int32_t>() + tokens.numel());
                if (forwarded.size() == 1) {
                    entered_a.set_value();
                    EXPECT_EQ(released.wait_for(std::chrono::seconds(10)), std::future_status::ready);
                } else if (variant == 1 && forwarded.back().front() == 31) {
                    entered_b.set_value();
                    EXPECT_EQ(released_b.wait_for(std::chrono::seconds(10)), std::future_status::ready);
                } else if (forwarded.back().front() == 41) {
                    entered_c.set_value();
                }
            });
        };
        struct FactoryResetGuard {
            ~FactoryResetGuard() {
                NormalExecutor::test_model_factory = nullptr;
            }
        } factory_reset_guard;
        NormalEngine engine(params, nullptr);
        const auto   request = [](std::vector<int32_t> tokens) {
            auto input                             = std::make_shared<GenerateInput>();
            input->input_ids                       = torch::tensor(tokens, torch::kInt32);
            input->generate_config                 = std::make_shared<GenerateConfig>();
            input->generate_config->max_new_tokens = 1;
            return input;
        };
        auto a = engine.enqueue(request({1, 2, 3, 4}));
        ASSERT_EQ(entered_a.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
        auto [accepted, b] = engine.enqueueMultiple({request({21, 22, 23}), request({31, 32, 33, 34, 35})});
        ASSERT_EQ(accepted, (std::vector<bool>{true, true}));
        ASSERT_TRUE(engine.prepared_prefill_batch_);
        ASSERT_EQ(engine.prepared_prefill_batch_->wait_for(std::chrono::seconds(5)), std::future_status::ready);
        if (variant == 2) {
            // Set an already expired deadline only after preparation, with no sleep race.
            for (const auto& stream : b) {
                stream->generateInput()->generate_config->timeout_ms = 1;
                stream->begin_time_us_ = autil::TimeUtility::currentTimeInMicroSeconds() - 1000000;
            }
        } else {
            b[0]->reportError(ErrorCode::CANCELLED, "cancel prepared row");
            if (variant == 0) {
                b[1]->reportError(ErrorCode::CANCELLED, "cancel entire prepared batch");
            }
        }
        auto c = engine.enqueue(request({41, 42}));
        release_a.set_value();
        if (variant == 1) {
            const auto entered_b_status = entered_b.get_future().wait_for(std::chrono::seconds(5));
            EXPECT_EQ(entered_b_status, std::future_status::ready);
            if (entered_b_status == std::future_status::ready) {
                EXPECT_TRUE(engine.prepared_prefill_batch_);
                if (engine.prepared_prefill_batch_) {
                    EXPECT_EQ(engine.prepared_prefill_batch_->wait_for(std::chrono::seconds(5)),
                              std::future_status::ready);
                }
            }
            release_b.set_value();
        }
        EXPECT_EQ(entered_c.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_TRUE(engine.stop().ok());
        std::vector<std::vector<int32_t>> expected{{1, 2, 3, 4}};
        if (variant == 1) {
            expected.push_back({31, 32, 33, 34, 35});
        }
        expected.push_back({41, 42});
        EXPECT_EQ(forwarded, expected);
        EXPECT_TRUE(b[0]->hasError());
        EXPECT_EQ(b[1]->hasError(), variant != 1);
        for (const auto& stream : b) {
            EXPECT_FALSE(stream->hasPendingAsyncBookkeeping());
            EXPECT_EQ(stream->curBlocksNum(), 0);
        }
        EXPECT_FALSE(c->hasPendingAsyncBookkeeping());
        EXPECT_TRUE(engine.getScheduler().empty());
    }
}

TEST_F(NormalEngineTest, testRejectMismatchedSpeculativeProposalBeforeWarmup) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.runtime_config.warm_up = false;

    const auto check_error = [&](SpeculativeType config_type,
                                 int64_t         config_gamma,
                                 SpeculativeType proposal_type,
                                 size_t          proposal_gamma,
                                 const char*     expected) {
        params.sp_config.type              = config_type;
        params.sp_config.gen_num_per_cycle = config_gamma;
        try {
            NormalEngine engine(params, std::make_unique<ProposeModelEngineInitParams>(proposal_type, proposal_gamma));
            FAIL() << "mismatched speculative parameters must fail initialization";
        } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find(expected), std::string::npos) << error.what();
        }
    };
    check_error(SP_TYPE_MTP, 2, SP_TYPE_EAGLE, 2, "speculative type mismatch");
    check_error(SP_TYPE_MTP, 2, SP_TYPE_MTP, 3, "speculative gamma mismatch");
    check_error(SP_TYPE_MTP, -1, SP_TYPE_MTP, 2, "speculative gen_num_per_cycle must be non-negative");
}

TEST_F(NormalEngineTest, testPdRolesIgnoreGenerationPrefillWithOrWithoutSpeculativeConfig) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.hw_kernel_config.enable_cuda_graph                        = true;
    params.hw_kernel_config.generation_prefill_capture_token_buckets = {8, 16};
    params.runtime_config.warm_up                                    = false;

    // Keep the real NormalEngine constructor and its configuration checks.
    // Only model execution is mocked; no draft model is needed to exercise the
    // retained speculative configuration that previously failed at startup.
    NormalExecutor::test_model_factory = [vocab = model_config.vocab_size](const GptModelInitParams&) {
        return std::make_unique<MockModel>(vocab);
    };
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    } factory_reset_guard;

    for (const auto role_type : {RoleType::PREFILL, RoleType::DECODE}) {
        for (const auto speculative_type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_DSPARK}) {
            SCOPED_TRACE(::testing::Message() << "role_type=" << static_cast<int>(role_type)
                                              << " speculative_type=" << static_cast<int>(speculative_type));
            params.parallelism_config.role_type = role_type;
            params.pd_sep_config.role_type      = role_type;
            params.sp_config.type               = speculative_type;
            EXPECT_NO_THROW({ NormalEngine engine(params, nullptr); });
        }
    }
}

TEST_F(NormalEngineTest, testPrefillWarmUpUsesCachelessSingleInput) {
    CustomConfig config;

    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    runtime_config.warm_up = true;
    auto params            = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);

    const KVCacheSpecDesc default_desc{"default", KVCacheSpecType::MultiHeadAttention};
    KVCacheSpecDesc       indexer_desc{"indexer_kv", KVCacheSpecType::OpaqueKV};
    indexer_desc.entry_dtype       = DataType::TYPE_UINT8;
    indexer_desc.entry_elems       = 132;  // 128 indexer bytes and one FP32 scale per token.
    indexer_desc.entry_count_mode  = OpaqueBlockEntryCountMode::KERNEL_BLOCK_COMPRESSED;
    indexer_desc.compression_ratio = 1;
    params.model_config_.kv_cache_spec_descs.assign(static_cast<size_t>(params.model_config_.num_layers),
                                                    {default_desc, indexer_desc});

    bool saw_cacheless_warmup          = false;
    NormalExecutor::test_model_factory = [&](const GptModelInitParams& init_params) {
        if (init_params.cache_manager == nullptr) {
            EXPECT_FALSE(init_params.kv_cache_layer_layout.has_value());
            return std::make_unique<MockModel>(model_config.vocab_size, [&](const GptModelInputs& inputs) {
                EXPECT_FALSE(saw_cacheless_warmup);
                saw_cacheless_warmup = true;
                EXPECT_TRUE(inputs.warmup);
                EXPECT_TRUE(inputs.kv_cache_group_tags.empty());
                EXPECT_FALSE(inputs.kv_cache_block_id.defined());
                EXPECT_FALSE(inputs.kv_cache_kernel_block_id.defined());
            });
        }
        return std::make_unique<MockModel>(model_config.vocab_size);
    };
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    } factory_reset_guard;

    auto engine = std::make_shared<NormalEngine>(params, nullptr);

    EXPECT_TRUE(saw_cacheless_warmup);
}

TEST_F(NormalEngineTest, testFp8KVCache) {
    CustomConfig config;
    config.kv_cache_data_type = DataType::TYPE_FP8_E4M3;
    auto engine               = createMockEngine(config);

    std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
    query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
    query->generate_config                 = make_shared<GenerateConfig>();
    query->generate_config->max_new_tokens = 5;
    query->generate_config->is_streaming   = false;

    shared_ptr<GenerateStream> stream = engine->enqueue(query);

    ASSERT_TRUE(stream != nullptr);
    auto output = stream->nextOutput();
    ASSERT_TRUE(output.ok());
    ASSERT_EQ(output.value().generate_outputs[0].aux_info.output_len, 5);
    ASSERT_EQ(output.value().generate_outputs[0].aux_info.input_len, 7);
    ASSERT_EQ(output.value().generate_outputs[0].aux_info.iter_count, 5);

    ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
    auto output2 = stream->nextOutput();
    ASSERT_TRUE(!output2.ok());
}

TEST_F(NormalEngineTest, testPrefillOnlyReturnsOneEmptyOutput) {
    CustomConfig config;
    auto         engine = createMockEngine(config);

    auto query                             = make_shared<GenerateInput>();
    query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
    query->generate_config                 = make_shared<GenerateConfig>();
    query->generate_config->max_new_tokens = 0;

    auto       stream       = engine->enqueue(query);
    const auto input_length = stream->seqLength();
    auto       output       = stream->nextOutput();

    ASSERT_TRUE(output.ok());
    ASSERT_EQ(output.value().generate_outputs.size(), 1);
    EXPECT_TRUE(output.value().generate_outputs[0].finished);
    EXPECT_EQ(output.value().generate_outputs[0].output_ids.sizes(), (torch::IntArrayRef{1, 0}));
    EXPECT_EQ(stream->seqLength(), input_length);
    EXPECT_EQ(stream->outputTokenLen(), 0);
    EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
}

TEST_F(NormalEngineTest, testPrefillTimelineFromActualForward) {
    namespace memory_exporter = opentelemetry::exporter::memory;
    telemetry::TelemetryRuntime::shutdown(5000);
    std::shared_ptr<memory_exporter::InMemorySpanData> span_data;
    auto                       exporter = memory_exporter::InMemorySpanExporterFactory::Create(span_data);
    telemetry::TelemetryConfig trace_config;
    trace_config.enabled = true;
    trace_config.role    = "prefill";
    ASSERT_TRUE(telemetry::TelemetryRuntime::initWithExporter(std::move(exporter), trace_config));

    GenerateStream::TimeInfo times;
    bool                     request_ok = false;
    {
        CustomConfig config;
        config.role_type                       = RoleType::PREFILL;
        auto engine                            = createMockEngine(config);
        auto query                             = std::make_shared<GenerateInput>();
        query->begin_time_us                   = autil::TimeUtility::currentTimeInMicroSeconds();
        query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
        query->generate_config                 = std::make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 0;
        auto stream                            = engine->enqueue(query);
        auto output                            = stream->nextOutput();
        request_ok =
            output.ok() && output.value().generate_outputs.size() == 1 && output.value().generate_outputs[0].finished;
        const auto first_times = stream->getTimeInfo();
        ASSERT_EQ(first_times.prefill_previous_release_us, 0);
        stream->recordPrefillPreviousReleaseTime(first_times.prefill_forward_time_us + 1);
        times = stream->getTimeInfo();
        EXPECT_EQ(times.prefill_previous_release_us, 0);
    }

    EXPECT_TRUE(request_ok);
    EXPECT_EQ(times.prefill_early_prepare_done_us, 0);
    EXPECT_GT(times.begin_time_us, 0);
    EXPECT_TRUE(times.running_started);
    EXPECT_GE(times.scheduler_enqueue_time_us, times.begin_time_us);
    EXPECT_LE(times.scheduler_enqueue_time_us, times.can_run_time_us);
    EXPECT_LE(times.can_run_time_us, times.kv_ready_time_us);
    EXPECT_LE(times.kv_ready_time_us, times.prefill_dispatch_time_us);
    EXPECT_LE(times.prefill_dispatch_time_us, times.prefill_forward_time_us);
    EXPECT_GT(times.prefill_forward_time_us, 0);
    EXPECT_LE(times.prefill_previous_release_us, times.prefill_dispatch_time_us);

    auto                   parent = telemetry::TelemetryRuntime::tracer()->StartSpan("prefill_actual_forward");
    telemetry::PhaseTiming timing;
    timing.begin_time_us               = times.begin_time_us;
    timing.running_started             = times.running_started;
    timing.running_started_time_us     = times.running_started_time_us;
    timing.generation_done             = times.generation_done;
    timing.generation_done_time_us     = times.generation_done_time_us;
    timing.synthesis_end_time_us       = autil::TimeUtility::currentTimeInMicroSeconds();
    timing.scheduler_enqueue_time_us   = times.scheduler_enqueue_time_us;
    timing.can_run_time_us             = times.can_run_time_us;
    timing.kv_ready_time_us              = times.kv_ready_time_us;
    timing.prefill_early_prepare_done_us = times.prefill_early_prepare_done_us;
    timing.prefill_previous_release_us   = times.prefill_previous_release_us;
    timing.prefill_dispatch_time_us    = times.prefill_dispatch_time_us;
    timing.prefill_forward_time_us     = times.prefill_forward_time_us;
    EXPECT_LE(times.prefill_forward_time_us, timing.synthesis_end_time_us);
    EXPECT_TRUE(telemetry::TelemetryRuntime::isActive());
    telemetry::synthesizePhaseSpans(parent, timing, telemetry::PhaseRole::Prefill, request_ok);
    parent->End();
    EXPECT_TRUE(telemetry::TelemetryRuntime::shutdown(5000));

    const auto                                 spans           = span_data->GetSpans();
    const opentelemetry::sdk::trace::SpanData* exported_parent = nullptr;
    for (const auto& span : spans) {
        if (span->GetName() == "prefill_actual_forward") {
            exported_parent = span.get();
        }
    }
    ASSERT_NE(exported_parent, nullptr);
    const auto& attrs = exported_parent->GetAttributes();
    const auto  value = [&](const char* key) {
        auto it = attrs.find(key);
        return it == attrs.end() ? int64_t{-1} : opentelemetry::nostd::get<int64_t>(it->second);
    };
    const int64_t admission = value(telemetry::kAttrRtpLlmPrefillAdmissionQueueWaitUs);
    const int64_t acquire   = value(telemetry::kAttrRtpLlmPrefillKvCacheAcquireWallUs);
    const int64_t early     = value(telemetry::kAttrRtpLlmPrefillEarlyBatchPrepareWallUs);
    const int64_t previous  = value(telemetry::kAttrRtpLlmPrefillPreviousBatchWaitUs);
    const int64_t final     = value(telemetry::kAttrRtpLlmPrefillFinalPrepareWallUs);
    EXPECT_GE(admission, 0);
    EXPECT_GE(acquire, 0);
    EXPECT_EQ(early, 0);
    EXPECT_GE(previous, 0);
    EXPECT_GE(final, 0);
    EXPECT_EQ(admission + acquire + early + previous + final,
              times.prefill_forward_time_us - times.scheduler_enqueue_time_us);
}

TEST_F(NormalEngineTest, testDecodeRoleRejectsPrefillOnlyBeforeScheduling) {
    CustomConfig config;
    config.role_type = RoleType::DECODE;
    auto engine      = createMockEngine(config);

    auto zero_query                             = make_shared<GenerateInput>();
    zero_query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
    zero_query->generate_config                 = make_shared<GenerateConfig>();
    zero_query->generate_config->max_new_tokens = 0;

    auto zero_stream = engine->enqueue(zero_query);
    ASSERT_NE(zero_stream, nullptr);
    EXPECT_TRUE(zero_stream->hasError());
    EXPECT_EQ(zero_stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(zero_stream->curBlocksNum(), 0);
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);

    auto positive_query                             = make_shared<GenerateInput>();
    positive_query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
    positive_query->generate_config                 = make_shared<GenerateConfig>();
    positive_query->generate_config->max_new_tokens = 1;

    auto positive_stream = engine->makeStream(positive_query);
    ASSERT_NE(positive_stream, nullptr);
    EXPECT_FALSE(positive_stream->hasError());
    EXPECT_EQ(positive_stream->curBlocksNum(), 0);
}

TEST_F(NormalEngineTest, testDirectEngineEntriesConvertPrefillValidationErrorsToStreamErrors) {
    CustomConfig config;
    auto         engine = createMockEngine(config);

    auto make_invalid_query = [] {
        auto query                             = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 0;
        query->generate_config->min_new_tokens = 1;
        return query;
    };

    std::shared_ptr<GenerateStream> stream;
    EXPECT_NO_THROW(stream = engine->enqueue(make_invalid_query()));
    ASSERT_NE(stream, nullptr);
    EXPECT_TRUE(stream->hasError());
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);

    auto make_stream_query = make_invalid_query();
    EXPECT_NO_THROW(stream = engine->makeStream(make_stream_query));
    ASSERT_NE(stream, nullptr);
    EXPECT_TRUE(stream->hasError());
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);

    std::vector<std::shared_ptr<GenerateInput>>                  inputs{make_invalid_query(), make_invalid_query()};
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>> result;
    EXPECT_NO_THROW(result = engine->enqueueMultiple(inputs));
    EXPECT_EQ(result.first, std::vector<bool>({false, false}));
    ASSERT_EQ(result.second.size(), 2);
    for (const auto& invalid_stream : result.second) {
        ASSERT_NE(invalid_stream, nullptr);
        EXPECT_TRUE(invalid_stream->hasError());
        EXPECT_EQ(invalid_stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    }
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
}

TEST_F(NormalEngineTest, testEnqueueMultipleRejectsMixedModesBeforeRoleFiltering) {
    CustomConfig config;
    config.role_type = RoleType::DECODE;
    auto engine      = createMockEngine(config);

    auto make_query = [](int64_t request_id, int64_t group_id, int max_new_tokens) {
        auto query                             = make_shared<GenerateInput>();
        query->request_id                      = request_id;
        query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = max_new_tokens;
        query->group_id                        = group_id;
        query->group_size                      = 2;
        return query;
    };

    for (bool generation_first : {false, true}) {
        const int64_t group_id = 100 + generation_first;
        auto          prefill  = make_query(10 + generation_first, group_id, 0);
        auto          generate = make_query(20 + generation_first, group_id, 1);
        auto          inputs   = generation_first ? std::vector<std::shared_ptr<GenerateInput>>{generate, prefill} :
                                                    std::vector<std::shared_ptr<GenerateInput>>{prefill, generate};

        auto [enqueue_successes, streams] = engine->enqueueMultiple(inputs);

        EXPECT_EQ(enqueue_successes, std::vector<bool>({false, false}));
        ASSERT_EQ(streams.size(), 2);
        for (const auto& stream : streams) {
            EXPECT_TRUE(stream->hasError());
            EXPECT_FALSE(stream->hasEvent(StreamEvents::CanRun));
            EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_EQ(stream->stopReason(), kMixedForceBatchGroupError);
        }
        EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
    }
}

TEST_F(NormalEngineTest, testEnqueueMultipleIgnoresInvalidStreamForModeCheck) {
    CustomConfig config;
    // Inspect enqueue state before any background step can finish the valid request.
    auto engine = createMockEngine(config, false);

    auto make_query = [](int max_new_tokens, int min_new_tokens) {
        auto query                             = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = max_new_tokens;
        query->generate_config->min_new_tokens = min_new_tokens;
        return query;
    };

    auto [enqueue_successes, streams] = engine->enqueueMultiple({make_query(0, 1), make_query(1, 0)});

    ASSERT_EQ(streams.size(), 2);
    EXPECT_EQ(enqueue_successes, std::vector<bool>({false, true}));
    EXPECT_TRUE(streams[0]->hasError());
    EXPECT_EQ(streams[0]->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_FALSE(streams[1]->hasError());
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 1);
}

class NormalEngineCustomOutputTest: public NormalEngineTest {
protected:
    static void SetUpTestSuite() {
        interpreter_ = std::make_unique<py::scoped_interpreter>();
        // Observed on the CI ut-sm8x lane: without these two lines the process
        // segfaults during "import torch" (deepest frame: hashlib.py
        // __get_openssl_constructor) or aborts at teardown with glibc heap
        // corruption (corrupted size vs. prev_size) after the tests pass.
        // The binary links 3rdparty/3fs's libcrypto.so.1.1 and the sandbox puts
        // nvidia pip repos on sys.path; blocking the _hashlib import (hashlib
        // falls back to builtin digests) and dropping those sys.path entries
        // before importing torch makes the suite run to a clean exit. Exact
        // in-library corruption mechanics were not traced further.
        py::exec(R"(
import os, sys
sys.path = [p for p in sys.path if not os.path.isdir(os.path.join(p, "nvidia"))]
sys.modules['_hashlib'] = None
import torch)");
    }

    static void TearDownTestSuite() {
        interpreter_.reset();
    }

    static std::shared_ptr<GenerateInput> makeQuery(int max_new_tokens, int first_token = 1) {
        auto query                             = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({first_token, 2, 3, 4}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = max_new_tokens;
        return query;
    }

    // Keep torch and pybind interpreter state alive across all selector cases.
    inline static std::unique_ptr<py::scoped_interpreter> interpreter_;
};

TEST_F(NormalEngineCustomOutputTest, testCustomOutputSelectedOnceBeforeSystemPrefix) {
    CustomConfig config;
    config.multi_task_prompt_tokens = {{"1", {8, 9, 10}}};
    auto engine                     = createMockEngine(config);
    // Join the loop to inspect entry/scheduler state without executing the mock model's logits-only output.
    ASSERT_TRUE(engine->stop().ok());
    engine->reserve_step_           = 4;
    int calls                       = 0;
    engine->custom_output_selector_ = py::cpp_function([&](const torch::Tensor& ids, py::object mask) {
        ++calls;
        EXPECT_EQ(ids.numel(), 4);
        EXPECT_EQ(ids[0].item<int>(), 1);
        EXPECT_TRUE(mask.is_none());
        return 2;
    });
    py::gil_scoped_release release;
    auto                   make_query = [&] {
        auto query                      = makeQuery(2);
        query->generate_config->task_id = "1";
        return query;
    };

    auto stream = engine->makeStream(make_query());
    EXPECT_EQ(calls, 1);
    engine->enqueue(stream);
    EXPECT_EQ(calls, 1);
    auto single = engine->enqueue(make_query());
    EXPECT_EQ(calls, 2);
    auto [successes, batch] = engine->enqueueMultiple({make_query(), make_query()});
    EXPECT_EQ(successes, std::vector<bool>({true, true}));
    ASSERT_EQ(batch.size(), 2);
    EXPECT_EQ(calls, 4);
    for (const auto& selected : {stream, single, batch[0], batch[1]}) {
        ASSERT_FALSE(selected->hasError());
        EXPECT_EQ(selected->reserveStep(), 4u);
        EXPECT_EQ(selected->inputLength(), 7);
        EXPECT_EQ(selected->generateInput()->custom_output_token_position, 5);
        EXPECT_EQ(selected->generateInput()->input_ids[5].item<int>(), 3);
    }
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 4);

    auto fake        = make_query();
    fake->fake_query = true;
    EXPECT_FALSE(engine->makeStream(fake)->hasError());
    EXPECT_EQ(fake->custom_output_token_position, -1);
    EXPECT_EQ(calls, 4);
}

TEST_F(NormalEngineCustomOutputTest, testPrefillOnlySkipsCustomSelectorAndCompletes) {
    auto engine                     = createMockEngine(CustomConfig{});
    int  calls                      = 0;
    engine->custom_output_selector_ = py::cpp_function([&](const torch::Tensor& ids, py::object) {
        ++calls;
        if (ids[0].item<int>() != 7) {
            throw py::value_error("generation prompt requires scoring token");
        }
        return 0;
    });
    py::gil_scoped_release release;

    auto generation = engine->makeStream(makeQuery(1, 7));
    ASSERT_FALSE(generation->hasError());
    EXPECT_EQ(generation->generateInput()->custom_output_token_position, 0);
    auto rejected = engine->enqueue(makeQuery(1));
    ASSERT_TRUE(rejected->hasError());
    EXPECT_EQ(rejected->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
    EXPECT_EQ(calls, 2);

    auto expect_finished = [&](const GenerateStreamPtr& stream) {
        auto output = stream->nextOutput(5000);
        ASSERT_TRUE(output.ok()) << output.status().ToString();
        ASSERT_EQ(output.value().generate_outputs.size(), 1);
        const auto& result = output.value().generate_outputs[0];
        EXPECT_TRUE(result.finished);
        EXPECT_EQ(result.output_ids.sizes(), (torch::IntArrayRef{1, 0}));
        EXPECT_FALSE(result.custom_output.has_value());
        EXPECT_FALSE(stream->hasError());
        EXPECT_EQ(stream->generateInput()->custom_output_token_position, -1);
        EXPECT_EQ(stream->reserveStep(), 0u);
        EXPECT_EQ(stream->seqLength(), 4);
        EXPECT_EQ(stream->outputTokenLen(), 0);
        EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        EXPECT_FALSE(stream->nextOutput(100).ok());
    };
    expect_finished(engine->enqueue(makeQuery(0)));
    // Failed generation must be filtered before the mixed-mode check, without reordering results.
    const std::vector<std::shared_ptr<GenerateInput>> inputs{makeQuery(0), makeQuery(1), makeQuery(0)};
    auto [successes, batch] = engine->enqueueMultiple(inputs);
    EXPECT_EQ(successes, std::vector<bool>({true, false, true}));
    ASSERT_EQ(batch.size(), inputs.size());
    for (size_t i = 0; i < batch.size(); ++i) {
        EXPECT_EQ(batch[i]->generateInput(), inputs[i]);
        if (i == 1) {
            EXPECT_TRUE(batch[i]->hasError());
            EXPECT_EQ(batch[i]->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_EQ(batch[i]->curBlocksNum(), 0);
        } else {
            expect_finished(batch[i]);
        }
    }
    auto invalid                             = makeQuery(0);
    invalid->generate_config->min_new_tokens = 1;
    auto invalid_stream                      = engine->enqueue(invalid);
    EXPECT_TRUE(invalid_stream->hasError());
    EXPECT_EQ(invalid_stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(calls, 3);
}

TEST_F(NormalEngineTest, testSimple) {
    CustomConfig config;
    auto         engine = createMockEngine(config);

    ASSERT_TRUE(engine->resourceContext().cache_manager);
    ASSERT_FALSE(engine->resourceContext().system_prompt);
    ASSERT_FALSE(engine->resourceContext().reuse_cache);

    // test streaming query
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 3;
        query->generate_config->is_streaming   = true;
        query->generate_config->gen_timeline   = true;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.iter_count, 1);

        auto output2 = stream->nextOutput();
        ASSERT_TRUE(output2.ok());
        ASSERT_EQ(output2.value().generate_outputs[0].aux_info.output_len, 2);
        ASSERT_EQ(output2.value().generate_outputs[0].aux_info.input_len, 7);
        ASSERT_EQ(output2.value().generate_outputs[0].aux_info.iter_count, 2);

        auto output3 = stream->nextOutput();
        ASSERT_TRUE(output3.ok());
        ASSERT_EQ(output3.value().generate_outputs[0].aux_info.output_len, 3);
        ASSERT_EQ(output3.value().generate_outputs[0].aux_info.input_len, 7);
        ASSERT_EQ(output3.value().generate_outputs[0].aux_info.iter_count, 3);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output4 = stream->nextOutput();
        ASSERT_TRUE(!output4.ok());
    }

    // test non-streaming query
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 5;
        query->generate_config->is_streaming   = false;

        shared_ptr<GenerateStream> stream = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output = stream->nextOutput();
        ASSERT_TRUE(output.ok());
        ASSERT_EQ(output.value().generate_outputs[0].aux_info.output_len, 5);
        ASSERT_EQ(output.value().generate_outputs[0].aux_info.input_len, 7);
        ASSERT_EQ(output.value().generate_outputs[0].aux_info.iter_count, 5);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
}

TEST_F(NormalEngineTest, testParallelDispatchMultipleRequests) {
    CustomConfig config;
    config.output_dispatcher_worker_count = 2;
    auto engine                           = createMockEngine(config);

    auto make_query = [](int input_token) {
        auto query                             = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({input_token}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 2;
        query->generate_config->is_streaming   = false;
        return query;
    };

    auto [enqueue_successes, streams] = engine->enqueueMultiple({make_query(1), make_query(2)});
    ASSERT_EQ(enqueue_successes, (std::vector<bool>{true, true}));
    ASSERT_EQ(streams.size(), 2u);
    for (auto& stream : streams) {
        ASSERT_NE(stream, nullptr);
        auto output = stream->nextOutput();
        ASSERT_TRUE(output.ok());
        ASSERT_EQ(output.value().generate_outputs.size(), 1u);
        EXPECT_EQ(output.value().generate_outputs[0].aux_info.input_len, 1);
        EXPECT_EQ(output.value().generate_outputs[0].aux_info.output_len, 2);
        EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
    }

    engine.reset();
}

TEST_F(NormalEngineTest, testSystemPrompt) {
    CustomConfig config;
    vector<int>  prompt_1           = {1, 2, 3};
    vector<int>  prompt_2           = {4, 5, 6, 7, 8, 9};
    config.multi_task_prompt_tokens = {{"1", prompt_1}, {"2", prompt_2}};
    config.reuse_cache              = false;
    config.enable_device_cache      = false;
    auto engine                     = createMockEngine(config);
    ASSERT_TRUE(engine->resourceContext().cache_manager);
    ASSERT_TRUE(engine->resourceContext().system_prompt);
    ASSERT_TRUE(engine->resourceContext().reuse_cache);
    ASSERT_TRUE(engine->resourceContext().enable_device_cache);
    const auto block_tree_cache = engine->resourceContext().cache_manager->blockTreeCache();
    ASSERT_NE(block_tree_cache, nullptr);
    ASSERT_TRUE(block_tree_cache->config().enable_device_cache);

    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 2);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({10, 20, 30, 40, 50, 60, 70}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({10, 20, 30, 40, 50, 60, 70}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->task_id        = "2";
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 6);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 6);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
}

TEST_F(NormalEngineTest, testReuseCacheOption) {
    CustomConfig config;
    config.reuse_cache = true;
    auto engine        = createMockEngine(config);
    ASSERT_TRUE(engine->resourceContext().reuse_cache);

    config.reuse_cache = false;
    auto engine2       = createMockEngine(config);
    ASSERT_FALSE(engine2->resourceContext().reuse_cache);
}

TEST_F(NormalEngineTest, testReuseCache) {
    CustomConfig config;
    config.reuse_cache = true;
    auto engine        = createMockEngine(config);
    ASSERT_TRUE(engine->resourceContext().reuse_cache);
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }

    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 50, 60, 70}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 4);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
}

TEST_F(NormalEngineTest, testQueryReuseCacheWhenSwitchIsOn) {
    CustomConfig config;
    config.reuse_cache = true;
    auto engine        = createMockEngine(config);
    ASSERT_TRUE(engine->resourceContext().reuse_cache);

    // First query with reuse_cache = true
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->reuse_cache    = true;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }

    // Second query with reuse_cache = false (should not reuse cache)
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 50, 60, 70}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->reuse_cache    = false;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len,
                  0);  // Should be 0 because reuse_cache = false
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }

    // Third query with reuse_cache = true (should reuse cache)
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 50, 60, 70}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->reuse_cache    = true;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 4);  // Should be 4 because reuse_cache = true
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
}

TEST_F(NormalEngineTest, testQueryReuseCacheWhenSwitchIsOff) {
    // Test with engine-level reuse_cache = false (master switch off)
    CustomConfig config;
    config.reuse_cache = false;
    auto engine        = createMockEngine(config);
    ASSERT_FALSE(engine->resourceContext().reuse_cache);

    // Query with reuse_cache = true, but should be ignored because engine-level is false
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->reuse_cache    = true;  // This should be ignored
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len,
                  0);  // Should be 0 because engine-level reuse_cache = false
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }

    // Query with reuse_cache = false, should also result in no cache reuse
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 50, 60, 70}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->reuse_cache    = false;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len,
                  0);  // Should be 0 because engine-level reuse_cache = false
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
}

TEST_F(NormalEngineTest, testRejectOutputVocabWithPrefillCP) {
    CustomConfig config;
    config.output_vocab_ids   = {0, 2, 7};
    config.prefill_cp_enabled = true;
    EXPECT_THROW(createMockEngine(config), std::exception);
}

TEST_F(NormalEngineTest, testRejectOutputVocabWithDeviceInput) {
    CustomConfig config;
    config.output_vocab_ids = {0, 2, 7};
    setenv("RTP_LLM_DEVICE_INPUT", "1", 1);
    EXPECT_THROW(createMockEngine(config), std::exception);
    unsetenv("RTP_LLM_DEVICE_INPUT");
}

TEST_F(NormalEngineTest, testRejectOutputVocabWithSpeculative) {
    CustomConfig config;
    config.output_vocab_ids    = {0, 2, 7};
    config.speculative_enabled = true;
    EXPECT_THROW(createMockEngine(config), std::exception);
}

TEST_F(NormalEngineTest, testRejectOutputVocabWithWarmUpWithLoss) {
    CustomConfig config;
    config.output_vocab_ids  = {0, 2, 7};
    config.warm_up_with_loss = true;
    EXPECT_THROW(createMockEngine(config), std::exception);
}

TEST_F(NormalEngineTest, testRejectInvalidOutputVocabIds) {
    CustomConfig unsorted;
    unsorted.output_vocab_ids = {7, 2, 0};
    EXPECT_THROW(createMockEngine(unsorted), std::exception);

    CustomConfig duplicated;
    duplicated.output_vocab_ids = {0, 2, 2, 7};
    EXPECT_THROW(createMockEngine(duplicated), std::exception);

    CustomConfig out_of_range;
    out_of_range.output_vocab_ids = {0, 2, 100};  // vocab_size is 100
    EXPECT_THROW(createMockEngine(out_of_range), std::exception);
}

TEST_F(NormalEngineTest, testAllowsUnsupportedCombosWithoutOutputVocab) {
    CustomConfig config;
    config.prefill_cp_enabled  = true;
    config.speculative_enabled = true;
    config.warm_up_with_loss   = true;
    EXPECT_NO_THROW(createMockEngine(config));
}

}  // namespace rtp_llm
