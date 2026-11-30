#include <ATen/record_function.h>
#include <functional>
#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "autil/Scope.h"
#include "opentelemetry/exporters/memory/in_memory_span_data.h"
#include "opentelemetry/exporters/memory/in_memory_span_exporter_factory.h"
#include "opentelemetry/sdk/trace/span_data.h"
#include "rtp_llm/cpp/telemetry/TelemetryRuntime.h"

#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/model_rpc/LocalRpcServer.h"
#include "rtp_llm/cpp/model_rpc/QueryConverter.h"
#include "rtp_llm/cpp/model_rpc/RpcErrorCode.h"
#include "rtp_llm/cpp/model_rpc/RpcServerRuntimeMeta.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"

using namespace ::testing;

namespace rtp_llm {

class MockGenerateStream: public GenerateStream {
public:
    MockGenerateStream(const std::shared_ptr<GenerateInput>& input,
                       const ModelConfig&                    model_config,
                       const RuntimeConfig&                  runtime_config):
        GenerateStream(input, model_config, runtime_config, ResourceContext{}, nullptr) {}

    MOCK_METHOD((ErrorResult<GenerateOutputs>), nextOutput, (int64_t), (override));
    MOCK_METHOD(void, updateOutput, (const StreamUpdateInfo&), (override));

    void setPhaseTimingForTest(int64_t request_id, bool running) {
        generate_input_->request_id = request_id;
        begin_time_us_              = autil::TimeUtility::currentTimeInMicroSeconds() - 2000;
        running_started_            = running;
        running_started_time_us_    = running ? begin_time_us_ + 1000 : 0;
    }
};

class TestLocalRpcServer: public LocalRpcServer {
public:
    grpc::Status poll(std::shared_ptr<GenerateStream>& stream) {
        return pollStreamOutput(nullptr, "request", nullptr, stream);
    }

    grpc::Status poll(WriterInterface*                             writer,
                      std::shared_ptr<GenerateStream>&             stream,
                      const std::function<FirstError::Snapshot()>& check_remote = {}) {
        return pollStreamOutput(nullptr, "request", writer, stream, check_remote);
    }

    void setModelType(const std::string& model_type) {
        maga_init_params_.model_config_.model_type = model_type;
    }

    ErrorInfo prepare(const GenerateInputPB& input, std::shared_ptr<GenerateInput>& output) {
        return prepareInput(input, output);
    }

    ErrorInfo collect(std::shared_ptr<GenerateStream>& stream) {
        GenerateOutputs last_outputs;
        return collectStreamOutput(nullptr, stream, nullptr, last_outputs);
    }

    ErrorInfo collect(std::shared_ptr<GenerateStream>& stream, GenerateOutputs& last_outputs) {
        return collectStreamOutput(nullptr, stream, nullptr, last_outputs);
    }

    void configureAllocatorDump(bool enabled, std::string auth_token, double cooldown_seconds = 0.0) {
        torch_allocator_dump_enabled_                = enabled;
        torch_allocator_dump_auth_token_             = std::move(auth_token);
        torch_allocator_dump_cooldown_seconds_       = cooldown_seconds;
        maga_init_params_.parallelism_config.tp_rank = 0;
        maga_init_params_.parallelism_config.tp_size = 1;
        maga_init_params_.parallelism_config.pp_size = 1;
    }

    void configureInternalAllocatorDumpPeer(bool allowed, int tp_size = 2, int pp_size = 1) {
        internal_allocator_dump_peer_allowed_        = allowed;
        maga_init_params_.parallelism_config.tp_size = tp_size;
        maga_init_params_.parallelism_config.pp_size = pp_size;
    }

    bool initAllocatorDumpBroadcaster(const std::vector<std::string>& worker_addrs) {
        tp_broadcaster_ = std::make_shared<BroadcastManager>(worker_addrs);
        return tp_broadcaster_->init();
    }

    grpc::Status authorizeAllocatorDump(const TorchAllocatorDumpRequestPB& request) const {
        return authorizeTorchAllocatorDump(request);
    }

    grpc::Status beginAllocatorDump(const std::string& dump_id) {
        return beginTorchAllocatorDump(dump_id);
    }

    void finishAllocatorDump() {
        finishTorchAllocatorDump();
    }

    size_t allocatorDumpReplayHistorySize() const {
        return torch_allocator_dump_ids_.size();
    }

    grpc::Status aggregateAllocatorDumpResults(const std::string&                             dump_id,
                                               const std::vector<TorchAllocatorDumpResultPB>& results,
                                               TorchAllocatorDumpResponsePB*                  response) const {
        return aggregateTorchAllocatorDumpResults(dump_id, results, response);
    }

    void setAllocatorDumpCallback(std::function<TorchAllocatorDumpResultPB(const std::string&)> callback) {
        allocator_dump_callback_ = std::move(callback);
    }

    std::future<void> cancellationChecked() {
        return cancellation_checked_.get_future();
    }

    void setEngineForTest(const std::shared_ptr<EngineBase>& engine) {
        engine_ = engine;
    }

    std::atomic<bool> cancelled{false};

protected:
    bool isCancelled(grpc::ServerContext*) const override {
        std::call_once(cancellation_check_once_, [this] { cancellation_checked_.set_value(); });
        return cancelled.load();
    }

    bool isTorchAllocatorDumpInternalPeer(grpc::ServerContext*) const override {
        return internal_allocator_dump_peer_allowed_;
    }

    TorchAllocatorDumpResultPB dumpTorchAllocatorOnCurrentProcess(const std::string& dump_id) override {
        if (allocator_dump_callback_) {
            return allocator_dump_callback_(dump_id);
        }
        TorchAllocatorDumpResultPB result;
        result.set_dump_id(dump_id);
        result.set_success(true);
        return result;
    }

private:
    std::function<TorchAllocatorDumpResultPB(const std::string&)> allocator_dump_callback_;
    bool                                                          internal_allocator_dump_peer_allowed_{false};
    mutable std::once_flag                                        cancellation_check_once_;
    mutable std::promise<void>                                    cancellation_checked_;
};

enum class EngineFailureMode {
    THROW_STD_EXCEPTION,
    THROW_UNKNOWN_EXCEPTION,
    BATCH_SIZE_MISMATCH,
    REJECT_ALL,
    REJECT_ALL_WITH_STREAM_ERROR,
};

class FailingEngine: public EngineBase {
public:
    explicit FailingEngine(EngineFailureMode mode): EngineBase(EngineInitParams()), mode_(mode) {}

    std::shared_ptr<GenerateStream> enqueue(const std::shared_ptr<GenerateInput>&) override {
        if (mode_ == EngineFailureMode::THROW_STD_EXCEPTION) {
            throw std::runtime_error("injected engine enqueue failure");
        }
        if (mode_ == EngineFailureMode::THROW_UNKNOWN_EXCEPTION) {
            throw 42;
        }
        return streams.empty() ? nullptr : streams.front();
    }

    void enqueue(std::shared_ptr<GenerateStream>&) override {}

    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
    enqueueMultiple(const std::vector<std::shared_ptr<GenerateInput>>& inputs) override {
        if (mode_ == EngineFailureMode::THROW_STD_EXCEPTION) {
            throw std::runtime_error("injected engine enqueue failure");
        }
        if (mode_ == EngineFailureMode::THROW_UNKNOWN_EXCEPTION) {
            throw 42;
        }
        if (mode_ == EngineFailureMode::REJECT_ALL || mode_ == EngineFailureMode::REJECT_ALL_WITH_STREAM_ERROR) {
            if (streams.size() != inputs.size()) {
                throw std::runtime_error("reject-all engine requires one stream per input");
            }
            if (mode_ == EngineFailureMode::REJECT_ALL_WITH_STREAM_ERROR) {
                for (const auto& stream : streams) {
                    stream->reportError(ErrorCode::INVALID_PARAMS, "injected invalid batch parameters");
                }
            }
            return {std::vector<bool>(inputs.size(), false), streams};
        }
        if (streams.size() != inputs.size() + 1) {
            throw std::runtime_error("batch-size mismatch engine requires one extra prebuilt stream");
        }
        return {std::vector<bool>(streams.size(), true), streams};
    }

    absl::Status stop() override {
        return absl::OkStatus();
    }

    absl::StatusOr<GenerateStreamPtr> preRun(const std::shared_ptr<GenerateInput>&, preRunMode) override {
        return absl::UnimplementedError("unused in LocalRpcServerTest");
    }

    KVCacheInfo getCacheStatusInfo(int64_t, bool) override {
        return cache_status;
    }

    std::vector<GenerateStreamPtr> streams;
    KVCacheInfo                    cache_status;

private:
    EngineFailureMode mode_;
};

class WorkerStatusRpcTest: public ::testing::Test {
protected:
    void SetUp() override {
        engine_                                  = std::make_shared<FailingEngine>(EngineFailureMode::REJECT_ALL);
        engine_->cache_status.available_kv_cache = 80000;
        engine_->cache_status.total_kv_cache     = 100000;
        server_.setEngineForTest(engine_);
        server_.meta_                                        = std::make_shared<RpcServerRuntimeMeta>();
        server_.maga_init_params_.parallelism_config.pp_size = 1;
        server_.maga_init_params_.pd_sep_config.role_type    = RoleType::PREFILL;
    }

    WorkerStatusPB workerStatus() {
        grpc::ServerContext context;
        StatusVersionPB     request;
        WorkerStatusPB      response;
        EXPECT_TRUE(server_.GetWorkerStatus(&context, &request, &response).ok());
        return response;
    }

    TestLocalRpcServer             server_;
    std::shared_ptr<FailingEngine> engine_;
};

TEST_F(WorkerStatusRpcTest, ReportsBothFifoBudgetsWithoutClampingPhysicalKv) {
    struct Budgets {
        int64_t query;
        int64_t kv;
        int64_t reported;
    };
    for (const auto& budgets : std::vector<Budgets>{{262144, 16384, 16384},
                                                    {8192, 16384, 8192},
                                                    {262144, 0, 262144},
                                                    {262144, -1, 262144},
                                                    {0, 16384, 1},
                                                    {-1, 16384, 16384},
                                                    {0, 0, 0},
                                                    {1, 16384, 1},
                                                    {262144, 1, 1}}) {
        SCOPED_TRACE(::testing::Message() << "query=" << budgets.query << " kv=" << budgets.kv);
        auto& config                 = server_.maga_init_params_.runtime_config.fifo_scheduler_config;
        config.max_batch_tokens_size = budgets.query;
        config.max_batch_kv_len      = budgets.kv;
        const auto response          = workerStatus();
        EXPECT_EQ(response.max_batch_tokens_size(), budgets.reported);
        EXPECT_EQ(response.available_kv_cache(), 80000);
        EXPECT_EQ(response.total_kv_cache(), 100000);
    }
}

TEST_F(WorkerStatusRpcTest, AppliesKvBudgetOnlyToSelectedFifoScheduler) {
    struct SchedulerConfig {
        int         pp_size;
        bool        batch_decode;
        RoleType    role;
        std::string mode;
        int64_t     reported;
    };
    for (const auto& scheduler : std::vector<SchedulerConfig>{{1, false, RoleType::PREFILL, "", 16384},
                                                              {2, false, RoleType::PREFILL, "", 262144},
                                                              {1, true, RoleType::PREFILL, "", 262144},
                                                              {1, false, RoleType::PDFUSION, "ratio", 262144},
                                                              {1, false, RoleType::PREFILL, "ratio", 16384},
                                                              {1, false, RoleType::PDFUSION, "unknown", 16384}}) {
        SCOPED_TRACE(::testing::Message() << "pp=" << scheduler.pp_size << " batch=" << scheduler.batch_decode
                                          << " role=" << scheduler.role << " mode=" << scheduler.mode);
        auto& params                                     = server_.maga_init_params_;
        params.parallelism_config.pp_size                = scheduler.pp_size;
        params.pd_sep_config.role_type                   = scheduler.role;
        params.runtime_config.use_batch_decode_scheduler = scheduler.batch_decode;
        auto& config                                     = params.runtime_config.fifo_scheduler_config;
        config.pdfusion_scheduler_mode                   = scheduler.mode;
        config.max_batch_tokens_size                     = 262144;
        config.max_batch_kv_len                          = 16384;
        EXPECT_EQ(workerStatus().max_batch_tokens_size(), scheduler.reported);
    }
}

class RecordingWriter: public LocalRpcServer::WriterInterface {
public:
    bool Write(const GenerateOutputsPB& outputs, grpc::WriteOptions) override {
        outputs_.push_back(outputs);
        return true;
    }

    std::vector<GenerateOutputsPB> outputs_;
};

class FailingWriter: public LocalRpcServer::WriterInterface {
public:
    bool Write(const GenerateOutputsPB&, grpc::WriteOptions) override {
        ++write_count_;
        return false;
    }

    size_t write_count_{0};
};

enum class WakeReason {
    OUTPUT,
    FINISHED,
    STREAM_ERROR,
    TIMEOUT
};

std::shared_ptr<MockGenerateStream> createMockStream() {
    auto input             = std::make_shared<GenerateInput>();
    input->generate_config = std::make_shared<GenerateConfig>();
    input->input_ids       = torch::tensor({1, 2, 3}, torch::kInt32);

    ModelConfig model_config;
    model_config.max_seq_len = 3;
    return std::make_shared<MockGenerateStream>(input, model_config, RuntimeConfig{});
}

std::shared_ptr<NormalGenerateStream> createNormalStream(RoleType role = RoleType::PDFUSION) {
    auto input             = std::make_shared<GenerateInput>();
    input->generate_config = std::make_shared<GenerateConfig>();
    input->begin_time_us   = autil::TimeUtility::currentTimeInMicroSeconds();
    input->input_ids       = torch::tensor({1, 2, 3}, torch::kInt32);

    ModelConfig model_config;
    model_config.max_seq_len = 3;
    ResourceContext resources;
    resources.role_type = role;
    return std::make_shared<NormalGenerateStream>(input, model_config, RuntimeConfig{}, resources, nullptr);
}

ErrorResult<GenerateOutputs> wakeResult(WakeReason reason) {
    switch (reason) {
        case WakeReason::OUTPUT: {
            GenerateOutputs outputs;
            return ErrorResult<GenerateOutputs>(std::move(outputs));
        }
        case WakeReason::FINISHED:
            return ErrorResult<GenerateOutputs>(ErrorCode::FINISHED, "finished");
        case WakeReason::STREAM_ERROR:
            return ErrorResult<GenerateOutputs>(ErrorCode::EXECUTION_EXCEPTION, "failed");
        case WakeReason::TIMEOUT:
            return ErrorResult<GenerateOutputs>(ErrorCode::GENERATE_TIMEOUT, "timeout");
    }
    return ErrorResult<GenerateOutputs>(ErrorCode::UNKNOWN_ERROR, "unknown wake reason");
}

void publishWakeError(MockGenerateStream* stream, WakeReason reason) {
    if (reason == WakeReason::STREAM_ERROR) {
        stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "failed");
    } else if (reason == WakeReason::TIMEOUT) {
        stream->reportError(ErrorCode::GENERATE_TIMEOUT, "timeout");
    }
}

ErrorCode expectedStreamError(WakeReason reason) {
    if (reason == WakeReason::STREAM_ERROR) {
        return ErrorCode::EXECUTION_EXCEPTION;
    }
    if (reason == WakeReason::TIMEOUT) {
        return ErrorCode::GENERATE_TIMEOUT;
    }
    return ErrorCode::CANCELLED;
}

class BatchTraceEngine: public EngineBase {
public:
    BatchTraceEngine(): EngineBase(EngineInitParams{}) {}
    std::shared_ptr<GenerateStream> enqueue(const std::shared_ptr<GenerateInput>&) override {
        return {};
    }
    void enqueue(std::shared_ptr<GenerateStream>&) override {}
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
    enqueueMultiple(const std::vector<std::shared_ptr<GenerateInput>>& inputs) override {
        ++calls;
        request_ids.clear();
        for (const auto& input : inputs) {
            request_ids.push_back(input->request_id);
        }
        return {{true, true}, streams};
    }
    absl::Status stop() override {
        return absl::OkStatus();
    }
    absl::StatusOr<GenerateStreamPtr> preRun(const std::shared_ptr<GenerateInput>&, preRunMode) override {
        return absl::UnimplementedError("unused");
    }
    KVCacheInfo getCacheStatusInfo(int64_t, bool) override {
        return {};
    }
    int                            calls = 0;
    std::vector<int64_t>           request_ids;
    std::vector<GenerateStreamPtr> streams;
};

class BatchTraceService: public RpcService::Service {
public:
    explicit BatchTraceService(LocalRpcServer& server): server_(server) {}
    grpc::Status BatchGenerateCall(grpc::ServerContext*        context,
                                   const BatchGenerateInputPB* request,
                                   BatchGenerateOutputsPB*     response) override {
        return server_.BatchGenerateCall(context, request, response);
    }

private:
    LocalRpcServer& server_;
};

TEST(LocalRpcServerTest, BatchTraceKeepsPerItemParentsErrorsAndTransportOk) {
    namespace memory = opentelemetry::exporter::memory;
    for (const bool enabled : {false, true}) {
        for (const bool cancelled : {false, true}) {
            telemetry::TelemetryRuntime::shutdown(5000);
            auto data = std::make_shared<memory::InMemorySpanData>(128);
            if (enabled) {
                telemetry::TelemetryConfig config;
                config.enabled = true;
                config.role    = "test";
                ASSERT_TRUE(telemetry::TelemetryRuntime::initWithExporter(
                    memory::InMemorySpanExporterFactory::Create(data), config));
            }
            TestLocalRpcServer server;
            server.cancelled = cancelled;
            auto engine      = std::make_shared<BatchTraceEngine>();
            auto first       = createMockStream();
            auto second      = createMockStream();
            first->setPhaseTimingForTest(801, true);
            second->setPhaseTimingForTest(802, false);
            EXPECT_CALL(*first, nextOutput(_)).WillOnce(Return(wakeResult(WakeReason::STREAM_ERROR)));
            EXPECT_CALL(*second, nextOutput(_)).WillOnce(Return(wakeResult(WakeReason::FINISHED)));
            engine->streams = {first, second};
            server.setEngineForTest(engine);
            BatchGenerateInputPB request;
            for (int i = 0; i < 2; ++i) {
                auto* input = request.add_inputs();
                input->set_request_id(801 + i);
                input->add_token_ids(1);
                input->mutable_generate_config()->set_max_new_tokens(1);
                input->mutable_request_info()->mutable_trace_context()->set_traceparent(
                    i == 0 ? "00-11111111111111111111111111111111-2222222222222222-01" :
                             "00-11111111111111111111111111111111-3333333333333333-01");
            }
            grpc::ServerBuilder builder;
            BatchTraceService   service(server);
            int                 rpc_port = 0;
            builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &rpc_port);
            builder.RegisterService(&service);
            auto rpc_server = builder.BuildAndStart();
            ASSERT_NE(rpc_server, nullptr);
            auto stub = RpcService::NewStub(
                grpc::CreateChannel("127.0.0.1:" + std::to_string(rpc_port), grpc::InsecureChannelCredentials()));
            grpc::ClientContext context;
            context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
            const std::string batch_id = "batch-0123456789abcdef0123456789abcdef";
            // The cancelled case also exercises an old caller without batch metadata.
            if (!cancelled) {
                context.AddMetadata("x-rtp-llm-batch-request-id", batch_id);
                context.AddMetadata("x-rtp-llm-external-request-id", "upstream-batch");
            }
            context.AddMetadata("traceparent", "00-11111111111111111111111111111111-4444444444444444-01");
            BatchGenerateOutputsPB response;
            EXPECT_TRUE(stub->BatchGenerateCall(&context, request, &response).ok());
            rpc_server->Shutdown();
            ASSERT_EQ(response.results_size(), 2);
            EXPECT_TRUE(response.results(0).has_error_info());
            EXPECT_EQ(response.results(1).has_error_info(), cancelled);
            EXPECT_EQ(engine->calls, 1);
            EXPECT_EQ(engine->request_ids, (std::vector<int64_t>{801, 802}));
            EXPECT_TRUE(telemetry::TelemetryRuntime::shutdown(5000));
            auto   spans = data->GetSpans();
            size_t items = 0;
            size_t rpcs  = 0;
            for (const auto& span : spans) {
                if (span->GetName() == "rtp_llm.batch_generate_call") {
                    ++rpcs;
                    EXPECT_EQ(span->GetStatus(), opentelemetry::trace::StatusCode::kOk);
                    const auto& attrs = span->GetAttributes();
                    EXPECT_EQ(attrs.count("request_id"), cancelled ? 0u : 1u);
                    if (!cancelled) {
                        EXPECT_EQ(opentelemetry::nostd::get<std::string>(attrs.at("request_id")), batch_id);
                        EXPECT_EQ(opentelemetry::nostd::get<std::string>(attrs.at("rtp_llm.external_request_id")),
                                  "upstream-batch");
                    }
                    EXPECT_EQ(attrs.count("gen_ai.usage.total_tokens"), 0u);
                }
                if (span->GetName() != "rtp_llm.batch_generate_request") {
                    continue;
                }
                ++items;
                char parent[16];
                span->GetParentSpanId().ToLowerBase16(parent);
                const bool is_first = std::string(parent, 16) == "2222222222222222";
                EXPECT_EQ(std::string(parent, 16), is_first ? "2222222222222222" : "3333333333333333");
                EXPECT_EQ(span->GetStatus(),
                          (is_first || cancelled) ? opentelemetry::trace::StatusCode::kError :
                                                    opentelemetry::trace::StatusCode::kOk);
                const auto& attrs = span->GetAttributes();
                EXPECT_EQ(opentelemetry::nostd::get<std::string>(attrs.at("request_id")), is_first ? "801" : "802");
                EXPECT_EQ(attrs.count("rtp_llm.request_id"), 0u);
                EXPECT_EQ(attrs.count("rpc.response.status_code"), 0u);
                if (is_first || cancelled) {
                    EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attrs.at("rtp_llm.error.code")),
                              static_cast<int64_t>(cancelled ? ErrorCode::CANCELLED : ErrorCode::EXECUTION_EXCEPTION));
                    EXPECT_EQ(opentelemetry::nostd::get<std::string>(attrs.at("error.type")),
                              cancelled ? "Cancelled" : "BusinessError");
                } else {
                    EXPECT_EQ(attrs.count("rtp_llm.error.code"), 0u);
                    EXPECT_EQ(attrs.count("error.type"), 0u);
                }
                if (!cancelled) {
                    EXPECT_EQ(opentelemetry::nostd::get<std::string>(attrs.at("rtp_llm.external_request_id")),
                              "upstream-batch");
                }
                size_t phases = 0;
                for (const auto& phase : spans) {
                    if (phase->GetParentSpanId() != span->GetSpanId()) {
                        continue;
                    }
                    ++phases;
                    const auto& phase_attrs = phase->GetAttributes();
                    EXPECT_EQ(phase->GetTraceId(), span->GetTraceId());
                    EXPECT_EQ(opentelemetry::nostd::get<std::string>(phase_attrs.at("request_id")),
                              is_first ? "801" : "802");
                    if (is_first && phase->GetName() == "wait") {
                        EXPECT_EQ(phase->GetStatus(), opentelemetry::trace::StatusCode::kOk);
                        EXPECT_EQ(phase_attrs.count("error.type"), 0u);
                    } else {
                        EXPECT_EQ(phase->GetName(), is_first ? "prefill" : "wait");
                        EXPECT_EQ(phase->GetStatus(), opentelemetry::trace::StatusCode::kError);
                        EXPECT_EQ(opentelemetry::nostd::get<std::string>(phase_attrs.at("error.type")),
                                  cancelled ? "Cancelled" : "BusinessError");
                        EXPECT_EQ(phase->GetDescription(),
                                  cancelled ?
                                      (is_first ? "Prefill was cancelled" :
                                                  "Request processing was cancelled while waiting for execution") :
                                      "Prefill failed");
                    }
                }
                EXPECT_EQ(phases, is_first ? 2u : (cancelled ? 1u : 0u));
            }
            EXPECT_EQ(items, enabled ? 2u : 0u);
            EXPECT_EQ(rpcs, enabled ? 1u : 0u);
        }
    }
}

TEST(LocalRpcServerTest, BatchTracePreservesRpcOkForRejectedEnqueueAndCaughtExceptions) {
    namespace memory = opentelemetry::exporter::memory;
    for (const auto mode : {EngineFailureMode::REJECT_ALL_WITH_STREAM_ERROR,
                            EngineFailureMode::THROW_STD_EXCEPTION,
                            EngineFailureMode::THROW_UNKNOWN_EXCEPTION}) {
        telemetry::TelemetryRuntime::shutdown(5000);
        auto                       data = std::make_shared<memory::InMemorySpanData>(128);
        telemetry::TelemetryConfig config;
        config.enabled = true;
        config.role    = "test";
        ASSERT_TRUE(
            telemetry::TelemetryRuntime::initWithExporter(memory::InMemorySpanExporterFactory::Create(data), config));
        TestLocalRpcServer server;
        auto               engine = std::make_shared<FailingEngine>(mode);
        engine->streams           = {createMockStream(), createMockStream()};
        server.setEngineForTest(engine);
        BatchGenerateInputPB request;
        for (int i = 0; i < 2; ++i) {
            auto* input = request.add_inputs();
            input->set_request_id(901 + i);
            input->add_token_ids(1);
            input->mutable_generate_config()->set_max_new_tokens(1);
        }
        grpc::ServerContext    context;
        BatchGenerateOutputsPB response;
        EXPECT_TRUE(server.BatchGenerateCall(&context, &request, &response).ok());
        ASSERT_EQ(response.results_size(), 2);
        EXPECT_TRUE(response.results(0).has_error_info());
        EXPECT_TRUE(response.results(1).has_error_info());
        EXPECT_TRUE(telemetry::TelemetryRuntime::shutdown(5000));
        auto   spans = data->GetSpans();
        size_t items = 0;
        size_t rpcs  = 0;
        for (const auto& span : spans) {
            if (span->GetName() == "rtp_llm.batch_generate_call") {
                ++rpcs;
                EXPECT_EQ(span->GetStatus(), opentelemetry::trace::StatusCode::kOk);
            } else if (span->GetName() == "rtp_llm.batch_generate_request") {
                ++items;
                EXPECT_EQ(span->GetStatus(), opentelemetry::trace::StatusCode::kError);
                EXPECT_FALSE(span->GetDescription().empty());
            }
        }
        EXPECT_EQ(items, 2u);
        EXPECT_EQ(rpcs, 1u);
    }
}

TEST(LocalRpcServerTest, AllocatorDumpAuthorizationRequiresEnablementAndSecret) {
    TestLocalRpcServer          server;
    TorchAllocatorDumpRequestPB request;
    request.set_auth_token("secret");
    request.set_dump_id("dump-123");

    EXPECT_EQ(server.authorizeAllocatorDump(request).error_code(), grpc::StatusCode::PERMISSION_DENIED);

    server.configureAllocatorDump(true, "expected-secret");
    EXPECT_EQ(server.authorizeAllocatorDump(request).error_code(), grpc::StatusCode::UNAUTHENTICATED);

    request.set_auth_token("expected-secret");
    EXPECT_TRUE(server.authorizeAllocatorDump(request).ok());
}

TEST(LocalRpcServerTest, AllocatorDumpAuthorizationRejectsUnsafeCorrelationId) {
    TestLocalRpcServer server;
    server.configureAllocatorDump(true, "secret");
    TorchAllocatorDumpRequestPB request;
    request.set_auth_token("secret");
    request.set_dump_id("../leak-path");

    EXPECT_EQ(server.authorizeAllocatorDump(request).error_code(), grpc::StatusCode::INVALID_ARGUMENT);
}

TEST(LocalRpcServerTest, RejectedAllocatorDumpRpcReturnsNoBackendDetails) {
    TestLocalRpcServer server;
    server.configureAllocatorDump(true, "expected-secret");
    grpc::ServerContext          context;
    TorchAllocatorDumpRequestPB  request;
    TorchAllocatorDumpResponsePB response;
    TorchAllocatorDumpResultPB   internal_response;
    request.set_auth_token("wrong-secret");
    request.set_dump_id("dump-123");
    response.add_results()->set_file_path("/stale/private/path");
    internal_response.set_file_path("/stale/private/path");
    internal_response.set_pid(1234);

    const auto status          = server.DumpTorchAllocator(&context, &request, &response);
    const auto internal_status = server.DumpTorchAllocatorInternal(&context, &request, &internal_response);

    EXPECT_EQ(status.error_code(), grpc::StatusCode::UNAUTHENTICATED);
    EXPECT_EQ(internal_status.error_code(), grpc::StatusCode::UNAUTHENTICATED);
    EXPECT_EQ(response.results_size(), 0);
    EXPECT_TRUE(internal_response.file_path().empty());
    EXPECT_EQ(internal_response.pid(), 0);
}

TEST(LocalRpcServerTest, DirectAllocatorDumpRpcRejectsReplayAndCooldown) {
    TestLocalRpcServer server;
    server.configureAllocatorDump(true, "secret", 60.0);
    grpc::ServerContext          context;
    TorchAllocatorDumpRequestPB  request;
    TorchAllocatorDumpResponsePB response;
    request.set_auth_token("secret");
    request.set_dump_id("dump-first");

    EXPECT_TRUE(server.DumpTorchAllocator(&context, &request, &response).ok());
    ASSERT_EQ(response.results_size(), 1);
    EXPECT_EQ(response.results(0).dump_id(), "dump-first");

    EXPECT_EQ(server.DumpTorchAllocator(&context, &request, &response).error_code(), grpc::StatusCode::ALREADY_EXISTS);
    EXPECT_EQ(response.results_size(), 0);

    request.set_dump_id("dump-second");
    EXPECT_EQ(server.DumpTorchAllocator(&context, &request, &response).error_code(),
              grpc::StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(response.results_size(), 0);
}

TEST(LocalRpcServerTest, DirectAllocatorDumpRpcIsSingleFlight) {
    TestLocalRpcServer server;
    server.configureAllocatorDump(true, "secret");
    std::promise<void> dump_started;
    std::promise<void> release_dump;
    auto               release_future = release_dump.get_future().share();
    std::atomic<int>   dump_calls{0};
    server.setAllocatorDumpCallback([&](const std::string& dump_id) {
        if (dump_calls.fetch_add(1) == 0) {
            dump_started.set_value();
            release_future.wait();
        }
        TorchAllocatorDumpResultPB result;
        result.set_dump_id(dump_id);
        result.set_success(true);
        return result;
    });

    TorchAllocatorDumpRequestPB first_request;
    first_request.set_auth_token("secret");
    first_request.set_dump_id("dump-in-flight");
    grpc::ServerContext          first_context;
    TorchAllocatorDumpResponsePB first_response;
    auto                         first_call = std::async(
        std::launch::async, [&] { return server.DumpTorchAllocator(&first_context, &first_request, &first_response); });
    const auto dump_started_status = dump_started.get_future().wait_for(std::chrono::seconds(5));
    if (dump_started_status != std::future_status::ready) {
        release_dump.set_value();
        first_call.wait();
        ADD_FAILURE() << "first allocator dump did not start";
        return;
    }

    TorchAllocatorDumpRequestPB second_request;
    second_request.set_auth_token("secret");
    second_request.set_dump_id("dump-concurrent");
    grpc::ServerContext          second_context;
    TorchAllocatorDumpResponsePB second_response;
    EXPECT_EQ(server.DumpTorchAllocator(&second_context, &second_request, &second_response).error_code(),
              grpc::StatusCode::ABORTED);

    release_dump.set_value();
    ASSERT_EQ(first_call.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_TRUE(first_call.get().ok());
    EXPECT_EQ(dump_calls.load(), 1);
}

class AllocatorDumpRpcService: public RpcService::Service {
public:
    explicit AllocatorDumpRpcService(LocalRpcServer& server): server_(server) {}

    grpc::Status DumpTorchAllocatorInternal(grpc::ServerContext*               context,
                                            const TorchAllocatorDumpRequestPB* request,
                                            TorchAllocatorDumpResultPB*        response) override {
        return server_.DumpTorchAllocatorInternal(context, request, response);
    }

private:
    LocalRpcServer& server_;
};

TEST(LocalRpcServerTest, AllocatorDumpBroadcastReachesAllTpOrPpRanks) {
    for (const auto& [tp_size, pp_size] : {std::pair{2, 1}, std::pair{1, 2}}) {
        SCOPED_TRACE(::testing::Message() << "tp_size=" << tp_size << " pp_size=" << pp_size);
        std::array<TestLocalRpcServer, 2>                       workers;
        std::array<std::atomic<int>, 2>                         dump_calls{0, 0};
        std::array<std::unique_ptr<AllocatorDumpRpcService>, 2> services;
        std::array<std::unique_ptr<grpc::Server>, 2>            rpc_servers;
        autil::ScopeGuard shutdown_servers([&] {
            for (auto& server : rpc_servers) {
                if (server) {
                    server->Shutdown();
                    server->Wait();
                }
            }
        });
        std::vector<std::string> worker_addrs;
        for (int rank = 0; rank < 2; ++rank) {
            auto& worker = workers[rank];
            worker.configureAllocatorDump(true, "secret");
            worker.configureInternalAllocatorDumpPeer(true, tp_size, pp_size);
            worker.setAllocatorDumpCallback([&, rank](const std::string& dump_id) {
                ++dump_calls[rank];
                TorchAllocatorDumpResultPB result;
                result.set_dump_id(dump_id);
                result.set_world_rank(rank);
                result.set_success(true);
                return result;
            });
            services[rank] = std::make_unique<AllocatorDumpRpcService>(worker);
            int                 port = 0;
            grpc::ServerBuilder builder;
            builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
            builder.RegisterService(services[rank].get());
            rpc_servers[rank] = builder.BuildAndStart();
            ASSERT_NE(rpc_servers[rank], nullptr);
            ASSERT_GT(port, 0);
            worker_addrs.push_back("127.0.0.1:" + std::to_string(port));
        }
        ASSERT_TRUE(workers[0].initAllocatorDumpBroadcaster(worker_addrs));

        TorchAllocatorDumpRequestPB request;
        request.set_auth_token("secret");
        request.set_dump_id("dump-parallel");
        grpc::ServerContext          context;
        TorchAllocatorDumpResponsePB response;
        const auto                   status = workers[0].DumpTorchAllocator(&context, &request, &response);

        ASSERT_TRUE(status.ok()) << status.error_message();
        ASSERT_EQ(response.results_size(), 2);
        for (int rank = 0; rank < 2; ++rank) {
            EXPECT_EQ(dump_calls[rank].load(), 1);
            EXPECT_EQ(response.results(rank).world_rank(), rank);
            EXPECT_EQ(response.results(rank).dump_id(), request.dump_id());
            EXPECT_TRUE(response.results(rank).success());
        }
    }
}

TEST(LocalRpcServerTest, InternalAllocatorDumpRequiresTrustedParallelPeer) {
    for (const auto& [tp_size, pp_size] : {std::pair{2, 1}, std::pair{1, 2}}) {
        SCOPED_TRACE(::testing::Message() << "tp_size=" << tp_size << " pp_size=" << pp_size);
        TestLocalRpcServer server;
        server.configureAllocatorDump(true, "secret");
        server.configureInternalAllocatorDumpPeer(false, tp_size, pp_size);
        TorchAllocatorDumpRequestPB request;
        request.set_auth_token("secret");
        request.set_dump_id("dump-internal");
        grpc::ServerContext        context;
        TorchAllocatorDumpResultPB response;

        EXPECT_EQ(server.DumpTorchAllocatorInternal(&context, &request, &response).error_code(),
                  grpc::StatusCode::PERMISSION_DENIED);
        EXPECT_TRUE(response.dump_id().empty());

        server.configureInternalAllocatorDumpPeer(true, tp_size, pp_size);
        request.set_auth_token("wrong-secret");
        EXPECT_EQ(server.DumpTorchAllocatorInternal(&context, &request, &response).error_code(),
                  grpc::StatusCode::UNAUTHENTICATED);
        EXPECT_TRUE(response.dump_id().empty());
    }
}

TEST(LocalRpcServerTest, SingleRankAllocatorDumpRejectsInternalFanout) {
    TestLocalRpcServer server;
    server.configureAllocatorDump(true, "secret");
    server.configureInternalAllocatorDumpPeer(true, 1, 1);
    TorchAllocatorDumpRequestPB request;
    request.set_auth_token("secret");
    request.set_dump_id("dump-internal");
    grpc::ServerContext        context;
    TorchAllocatorDumpResultPB response;

    const auto status = server.DumpTorchAllocatorInternal(&context, &request, &response);

    EXPECT_EQ(status.error_code(), grpc::StatusCode::PERMISSION_DENIED);
    EXPECT_TRUE(response.dump_id().empty());
}

TEST(LocalRpcServerTest, InternalAllocatorDumpEnforcesAdmissionAndReplayProtection) {
    TestLocalRpcServer server;
    server.configureAllocatorDump(true, "secret");
    server.configureInternalAllocatorDumpPeer(true);
    std::promise<void> dump_started;
    std::promise<void> release_dump;
    auto               release_future = release_dump.get_future().share();
    server.setAllocatorDumpCallback([&](const std::string& dump_id) {
        dump_started.set_value();
        release_future.wait();
        TorchAllocatorDumpResultPB result;
        result.set_dump_id(dump_id);
        result.set_success(true);
        return result;
    });

    TorchAllocatorDumpRequestPB first_request;
    first_request.set_auth_token("secret");
    first_request.set_dump_id("dump-internal-first");
    grpc::ServerContext        first_context;
    TorchAllocatorDumpResultPB first_response;
    auto                       first_call          = std::async(std::launch::async, [&] {
        return server.DumpTorchAllocatorInternal(&first_context, &first_request, &first_response);
    });
    const auto                 dump_started_status = dump_started.get_future().wait_for(std::chrono::seconds(5));
    if (dump_started_status != std::future_status::ready) {
        release_dump.set_value();
        first_call.wait();
        ADD_FAILURE() << "internal allocator dump did not start";
        return;
    }

    TorchAllocatorDumpRequestPB second_request;
    second_request.set_auth_token("secret");
    second_request.set_dump_id("dump-internal-second");
    grpc::ServerContext        second_context;
    TorchAllocatorDumpResultPB second_response;
    EXPECT_EQ(server.DumpTorchAllocatorInternal(&second_context, &second_request, &second_response).error_code(),
              grpc::StatusCode::ABORTED);

    release_dump.set_value();
    ASSERT_EQ(first_call.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_TRUE(first_call.get().ok());
    EXPECT_EQ(first_response.dump_id(), first_request.dump_id());

    grpc::ServerContext        replay_context;
    TorchAllocatorDumpResultPB replay_response;
    EXPECT_EQ(server.DumpTorchAllocatorInternal(&replay_context, &first_request, &replay_response).error_code(),
              grpc::StatusCode::ALREADY_EXISTS);
}

TEST(LocalRpcServerTest, InternalAllocatorDumpEnforcesCooldownOnEachRank) {
    TestLocalRpcServer server;
    server.configureAllocatorDump(true, "secret", 60.0);
    server.configureInternalAllocatorDumpPeer(true);
    TorchAllocatorDumpRequestPB request;
    request.set_auth_token("secret");
    request.set_dump_id("dump-internal-first");
    grpc::ServerContext        first_context;
    TorchAllocatorDumpResultPB first_response;
    ASSERT_TRUE(server.DumpTorchAllocatorInternal(&first_context, &request, &first_response).ok());

    request.set_dump_id("dump-internal-second");
    grpc::ServerContext        second_context;
    TorchAllocatorDumpResultPB second_response;
    EXPECT_EQ(server.DumpTorchAllocatorInternal(&second_context, &request, &second_response).error_code(),
              grpc::StatusCode::RESOURCE_EXHAUSTED);
}

TEST(LocalRpcServerTest, LeaderAdmissionAllowsExactlyOneMatchingInternalFanout) {
    TestLocalRpcServer server;
    server.configureAllocatorDump(true, "secret");
    server.configureInternalAllocatorDumpPeer(true);
    ASSERT_TRUE(server.beginAllocatorDump("dump-fanout").ok());

    TorchAllocatorDumpRequestPB request;
    request.set_auth_token("secret");
    request.set_dump_id("dump-fanout");
    grpc::ServerContext        context;
    TorchAllocatorDumpResultPB response;
    EXPECT_TRUE(server.DumpTorchAllocatorInternal(&context, &request, &response).ok());
    EXPECT_EQ(response.dump_id(), request.dump_id());

    grpc::ServerContext        replay_context;
    TorchAllocatorDumpResultPB replay_response;
    EXPECT_EQ(server.DumpTorchAllocatorInternal(&replay_context, &request, &replay_response).error_code(),
              grpc::StatusCode::ALREADY_EXISTS);

    EXPECT_EQ(server.beginAllocatorDump("dump-other").error_code(), grpc::StatusCode::ABORTED);
    server.finishAllocatorDump();
}

TEST(LocalRpcServerTest, AllocatorDumpReplayHistoryIsBounded) {
    TestLocalRpcServer server;
    server.configureAllocatorDump(true, "secret");
    for (int index = 0; index <= 1024; ++index) {
        ASSERT_TRUE(server.beginAllocatorDump("dump-" + std::to_string(index)).ok());
        server.finishAllocatorDump();
    }

    EXPECT_EQ(server.allocatorDumpReplayHistorySize(), 1024);
    EXPECT_TRUE(server.beginAllocatorDump("dump-0").ok());
    server.finishAllocatorDump();
    EXPECT_EQ(server.allocatorDumpReplayHistorySize(), 1024);
}

TEST(LocalRpcServerTest, AllocatorDumpAggregationRejectsMismatchedIds) {
    TestLocalRpcServer         server;
    TorchAllocatorDumpResultPB matching;
    matching.set_dump_id("expected-id");
    matching.set_world_rank(0);
    TorchAllocatorDumpResultPB mismatched;
    mismatched.set_dump_id("other-id");
    mismatched.set_world_rank(1);
    TorchAllocatorDumpResponsePB response;
    response.add_results()->set_dump_id("stale-id");

    const auto status = server.aggregateAllocatorDumpResults("expected-id", {matching, mismatched}, &response);

    EXPECT_EQ(status.error_code(), grpc::StatusCode::DATA_LOSS);
    EXPECT_EQ(response.results_size(), 0);
}

TEST(LocalRpcServerTest, AllowsQwen4MediaPastAdmission) {
    for (const auto& model_type : {"qwen4_exp", "qwen4_exp_mtp"}) {
        TestLocalRpcServer server;
        server.setModelType(model_type);
        GenerateInputPB input;
        input.add_token_ids(1);
        input.mutable_generate_config()->set_max_new_tokens(1);
        input.add_multimodal_inputs();
        std::shared_ptr<GenerateInput> output;
        const auto                     result = server.prepare(input, output);
        ASSERT_TRUE(result.ok()) << result.ToString();
        ASSERT_NE(output, nullptr);
        ASSERT_TRUE(output->multimodal_inputs.has_value());
        EXPECT_EQ(output->multimodal_inputs->size(), 1);
    }
}

TEST(LocalRpcServerTest, PrepareInputReturnsInvalidParamsMappedToInvalidArgument) {
    TestLocalRpcServer server;
    GenerateInputPB    input;
    input.add_token_ids(0);
    input.mutable_generate_config()->set_max_new_tokens(-1);
    auto output = std::make_shared<GenerateInput>();

    ErrorInfo result;
    EXPECT_NO_THROW(result = server.prepare(input, output));

    EXPECT_EQ(result.code(), ErrorCode::INVALID_PARAMS);
    EXPECT_THAT(result.ToString(), HasSubstr("max_new_tokens"));
    EXPECT_EQ(output, nullptr);
    EXPECT_EQ(transErrorCodeToGrpc(result.code()), grpc::StatusCode::INVALID_ARGUMENT);
}

TEST(LocalRpcServerTest, GenerateStreamCallQueryConversionFailureUsesInvalidArgumentWithDetails) {
    TestLocalRpcServer server;
    GenerateInputPB    input;
    input.add_token_ids(0);
    input.mutable_generate_config()->set_max_new_tokens(-1);
    grpc::ServerContext context;

    const auto status = server.GenerateStreamCall(&context, &input, nullptr);

    EXPECT_EQ(status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
    ErrorDetailsPB error_details;
    ASSERT_TRUE(error_details.ParseFromString(status.error_details()));
    EXPECT_EQ(error_details.error_code(), static_cast<int>(ErrorCode::INVALID_PARAMS));
    EXPECT_THAT(error_details.error_message(), HasSubstr("max_new_tokens"));
}

TEST(LocalRpcServerTest, BatchGenerateCallSerializesUnexpectedEngineExceptions) {
    for (const auto mode : {EngineFailureMode::THROW_STD_EXCEPTION, EngineFailureMode::THROW_UNKNOWN_EXCEPTION}) {
        TestLocalRpcServer server;
        server.setEngineForTest(std::make_shared<FailingEngine>(mode));
        BatchGenerateInputPB request;
        for (int i = 0; i < 3; ++i) {
            auto* input = request.add_inputs();
            input->set_request_id(123 + i);
            input->add_token_ids(i);
        }
        grpc::ServerContext    context;
        BatchGenerateOutputsPB response;

        grpc::Status status;
        EXPECT_NO_THROW(status = server.BatchGenerateCall(&context, &request, &response));
        EXPECT_TRUE(status.ok());
        ASSERT_EQ(response.results_size(), request.inputs_size());
        for (const auto& result : response.results()) {
            ASSERT_TRUE(result.has_error_info());
            EXPECT_EQ(result.error_info().error_code(), ErrorCodePB::EXECUTION_EXCEPTION);
            EXPECT_THAT(result.error_info().error_message(),
                        HasSubstr(mode == EngineFailureMode::THROW_STD_EXCEPTION ? "injected engine enqueue failure" :
                                                                                   "unknown exception"));
        }
    }
}

TEST(LocalRpcServerTest, GenerateHandlersRejectNullRpcArgumentsWithoutDereferencingThem) {
    TestLocalRpcServer  server;
    grpc::ServerContext context;

    auto stream_status = server.GenerateStreamCall(&context, nullptr, nullptr);
    EXPECT_EQ(stream_status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
    ErrorDetailsPB stream_details;
    ASSERT_TRUE(stream_details.ParseFromString(stream_status.error_details()));
    EXPECT_EQ(stream_details.error_code(), static_cast<int>(ErrorCode::INVALID_PARAMS));
    EXPECT_THAT(stream_details.error_message(), HasSubstr("must not be null"));

    BatchGenerateOutputsPB response;
    auto                   batch_status = server.BatchGenerateCall(&context, nullptr, &response);
    EXPECT_EQ(batch_status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);

    BatchGenerateInputPB request;
    batch_status = server.BatchGenerateCall(&context, &request, nullptr);
    EXPECT_EQ(batch_status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
}

TEST(LocalRpcServerTest, EmptyBatchPreservesLegacyNoOp) {
    TestLocalRpcServer     server;
    BatchGenerateInputPB   request;
    BatchGenerateOutputsPB response;
    response.add_results();
    grpc::ServerContext context;

    const auto status = server.BatchGenerateCall(&context, &request, &response);

    EXPECT_TRUE(status.ok());
    EXPECT_EQ(response.results_size(), 1);
}

TEST(LocalRpcServerTest, GenerateStreamCallRejectsNullWriterBeforeEngineAccess) {
    TestLocalRpcServer server;
    GenerateInputPB    input;
    input.set_request_id(123);
    input.add_token_ids(1);
    grpc::ServerContext context;

    const auto status = server.GenerateStreamCall(&context, &input, nullptr);

    EXPECT_EQ(status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
    ErrorDetailsPB details;
    ASSERT_TRUE(details.ParseFromString(status.error_details()));
    EXPECT_EQ(details.error_code(), static_cast<int>(ErrorCode::INVALID_PARAMS));
    EXPECT_THAT(details.error_message(), HasSubstr("writer must not be null"));
}

TEST(RpcErrorCodeTest, InvalidParamsUsesDeclaredRpcEnum) {
    EXPECT_EQ(transErrorCodeToRPC(ErrorCode::INVALID_PARAMS), ErrorCodePB::INVALID_PARAMS);
    EXPECT_EQ(transRPCErrorCode(ErrorCodePB::INVALID_PARAMS), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(static_cast<int>(ErrorCodePB::INVALID_PARAMS), 26);
    EXPECT_EQ(static_cast<int>(ErrorCode::INVALID_PARAMS), 605);
    EXPECT_EQ(transErrorCodeToRPC(ErrorCode::EXECUTION_EXCEPTION), ErrorCodePB::EXECUTION_EXCEPTION);
    EXPECT_EQ(transRPCErrorCode(ErrorCodePB::EXECUTION_EXCEPTION), ErrorCode::EXECUTION_EXCEPTION);
    EXPECT_EQ(static_cast<int>(ErrorCodePB::EXECUTION_EXCEPTION), 27);
    EXPECT_EQ(static_cast<int>(ErrorCode::EXECUTION_EXCEPTION), 606);
}

TEST(LocalRpcServerTest, UninitializedServerRejectsValidBatchRequests) {
    TestLocalRpcServer  server;
    grpc::ServerContext context;

    BatchGenerateInputPB batch_input;
    batch_input.add_inputs()->add_token_ids(1);
    batch_input.add_inputs()->add_token_ids(2);
    BatchGenerateOutputsPB batch_output;
    const auto             batch_status = server.BatchGenerateCall(&context, &batch_input, &batch_output);
    EXPECT_TRUE(batch_status.ok());
    ASSERT_EQ(batch_output.results_size(), batch_input.inputs_size());
    for (const auto& result : batch_output.results()) {
        ASSERT_TRUE(result.has_error_info());
        EXPECT_EQ(result.error_info().error_code(), ErrorCodePB::EXECUTION_EXCEPTION);
        EXPECT_THAT(result.error_info().error_message(), HasSubstr("engine is not initialized"));
    }
}

TEST(LocalRpcServerTest, BatchPrepareInputFailurePreservesCardinalityAndInvalidParams) {
    TestLocalRpcServer   server;
    BatchGenerateInputPB request;
    for (int i = 0; i < 3; ++i) {
        auto* input = request.add_inputs();
        input->add_token_ids(i);
        input->mutable_generate_config()->set_max_new_tokens(1);
    }
    auto* invalid_config = request.mutable_inputs(1)->mutable_generate_config();
    invalid_config->set_max_new_tokens(0);
    invalid_config->set_prefill_only(true);
    invalid_config->set_min_new_tokens(1);

    grpc::ServerContext    context;
    BatchGenerateOutputsPB response;
    const auto             status = server.BatchGenerateCall(&context, &request, &response);

    EXPECT_TRUE(status.ok());
    ASSERT_EQ(response.results_size(), request.inputs_size());
    for (int i = 0; i < response.results_size(); ++i) {
        SCOPED_TRACE(i);
        const auto& result = response.results(i);
        ASSERT_TRUE(result.has_error_info());
        EXPECT_EQ(result.error_info().error_code(), ErrorCodePB::INVALID_PARAMS);
        EXPECT_EQ(transRPCErrorCode(result.error_info().error_code()), ErrorCode::INVALID_PARAMS);
        EXPECT_THAT(result.error_info().error_message(), Not(HasSubstr("multimodal")));
        if (i == 1) {
            EXPECT_THAT(result.error_info().error_message(), HasSubstr("min_new_tokens"));
        } else {
            EXPECT_THAT(result.error_info().error_message(), HasSubstr("invalid parameters at index 1"));
        }
    }
}

TEST(LocalRpcServerTest, BatchGenerateCallReturnsTerminalErrorForRejectedEnqueue) {
    TestLocalRpcServer server;
    auto               engine  = std::make_shared<FailingEngine>(EngineFailureMode::REJECT_ALL);
    auto               stream0 = createMockStream();
    auto               stream1 = createMockStream();
    auto               stream2 = createMockStream();
    engine->streams            = {stream0, stream1, stream2};
    EXPECT_CALL(*stream0, nextOutput(_)).Times(0);
    EXPECT_CALL(*stream1, nextOutput(_)).Times(0);
    EXPECT_CALL(*stream2, nextOutput(_)).Times(0);
    server.setEngineForTest(engine);

    BatchGenerateInputPB request;
    for (int i = 0; i < 3; ++i) {
        request.add_inputs()->add_token_ids(i);
    }
    BatchGenerateOutputsPB response;
    grpc::ServerContext    context;

    const auto status = server.BatchGenerateCall(&context, &request, &response);

    EXPECT_TRUE(status.ok());
    ASSERT_EQ(response.results_size(), request.inputs_size());
    for (int i = 0; i < response.results_size(); ++i) {
        SCOPED_TRACE(i);
        const auto& result = response.results(i);
        ASSERT_TRUE(result.has_error_info());
        EXPECT_EQ(result.error_info().error_code(), ErrorCodePB::EXECUTION_EXCEPTION);
        EXPECT_THAT(result.error_info().error_message(), HasSubstr("rejected input at index " + std::to_string(i)));
    }
}

TEST(LocalRpcServerTest, BatchGenerateCallPassesThroughRejectedStreamError) {
    TestLocalRpcServer server;
    auto               engine  = std::make_shared<FailingEngine>(EngineFailureMode::REJECT_ALL_WITH_STREAM_ERROR);
    auto               stream0 = createMockStream();
    auto               stream1 = createMockStream();
    engine->streams            = {stream0, stream1};
    EXPECT_CALL(*stream0, nextOutput(_)).Times(0);
    EXPECT_CALL(*stream1, nextOutput(_)).Times(0);
    server.setEngineForTest(engine);

    BatchGenerateInputPB request;
    request.add_inputs()->add_token_ids(1);
    request.add_inputs()->add_token_ids(2);
    BatchGenerateOutputsPB response;
    grpc::ServerContext    context;

    const auto status = server.BatchGenerateCall(&context, &request, &response);

    EXPECT_TRUE(status.ok());
    ASSERT_EQ(response.results_size(), request.inputs_size());
    for (const auto& result : response.results()) {
        ASSERT_TRUE(result.has_error_info());
        EXPECT_EQ(result.error_info().error_code(), ErrorCodePB::INVALID_PARAMS);
        EXPECT_THAT(result.error_info().error_message(), HasSubstr("injected invalid batch parameters"));
    }
}

TEST(LocalRpcServerTest, BatchGenerateCallCancelsEnqueuedStreamsOnOuterExceptionAndPreservesCardinality) {
    TestLocalRpcServer server;
    auto               engine = std::make_shared<FailingEngine>(EngineFailureMode::BATCH_SIZE_MISMATCH);
    for (int i = 0; i < 4; ++i) {
        engine->streams.push_back(createMockStream());
    }
    engine->streams.front()->reportEvent(StreamEvents::GenerateDone);
    server.setEngineForTest(engine);

    BatchGenerateInputPB request;
    for (int i = 0; i < 3; ++i) {
        auto* input = request.add_inputs();
        input->set_request_id(100 + i);
        input->add_token_ids(i);
    }
    BatchGenerateOutputsPB response;
    response.add_results();
    grpc::ServerContext context;

    grpc::Status status;
    EXPECT_NO_THROW(status = server.BatchGenerateCall(&context, &request, &response));
    EXPECT_TRUE(status.ok());
    ASSERT_EQ(response.results_size(), request.inputs_size());
    for (const auto& result : response.results()) {
        ASSERT_TRUE(result.has_error_info());
        EXPECT_EQ(result.error_info().error_code(), ErrorCodePB::EXECUTION_EXCEPTION);
        EXPECT_THAT(result.error_info().error_message(), HasSubstr("enqueueMultiple result size mismatch"));
    }
    ASSERT_EQ(engine->streams.size(), request.inputs_size() + 1);
    ASSERT_NE(engine->streams.front(), nullptr);
    EXPECT_FALSE(engine->streams.front()->hasError());
    EXPECT_TRUE(engine->streams.front()->hasEvent(StreamEvents::GenerateDone));
    for (size_t i = 1; i < engine->streams.size(); ++i) {
        ASSERT_NE(engine->streams[i], nullptr);
        EXPECT_TRUE(engine->streams[i]->hasError());
        EXPECT_EQ(engine->streams[i]->statusInfo().code(), ErrorCode::CANCELLED);
    }
}

TEST(LocalRpcServerTest, PollChecksCancellationBeforeHandlingEveryWakeReason) {
    for (const auto reason :
         std::array{WakeReason::OUTPUT, WakeReason::FINISHED, WakeReason::STREAM_ERROR, WakeReason::TIMEOUT}) {
        TestLocalRpcServer server;
        auto               mock_stream     = createMockStream();
        auto*              mock_stream_ptr = mock_stream.get();
        EXPECT_CALL(*mock_stream, nextOutput(_)).WillOnce(InvokeWithoutArgs([&server, mock_stream_ptr, reason] {
            publishWakeError(mock_stream_ptr, reason);
            server.cancelled = true;
            return wakeResult(reason);
        }));
        std::shared_ptr<GenerateStream> stream = mock_stream;

        const auto status = server.poll(stream);

        EXPECT_EQ(status.error_code(), grpc::StatusCode::CANCELLED);
        EXPECT_EQ(stream->statusInfo().code(), expectedStreamError(reason));
    }
}

TEST(LocalRpcServerTest, PollDrainsPrefillTokenAfterMetricOnlyHandoffMarker) {
    TestLocalRpcServer server;
    auto               mock_stream = createMockStream();
    mock_stream->reportEvent(StreamEvents::PrefillHandoffReady);
    GenerateOutputs metric;
    metric.request_id           = 1;
    metric.frontend_metric_only = true;
    GenerateOutputs token;
    token.request_id = 1;
    token.generate_outputs.emplace_back();
    token.generate_outputs.back().output_ids = torch::tensor({{7}}, torch::kInt32);
    EXPECT_CALL(*mock_stream, nextOutput(_))
        .WillOnce(Return(ErrorResult<GenerateOutputs>(std::move(metric))))
        .WillOnce(Return(ErrorResult<GenerateOutputs>(std::move(token))));
    std::shared_ptr<GenerateStream> stream = mock_stream;
    RecordingWriter                 writer;
    EXPECT_TRUE(server.poll(&writer, stream).ok());
    ASSERT_EQ(writer.outputs_.size(), 2);
    EXPECT_TRUE(writer.outputs_[0].frontend_metric_only());
    EXPECT_FALSE(writer.outputs_[1].frontend_metric_only());
    EXPECT_TRUE(writer.outputs_[1].flatten_output().has_output_ids());
}

TEST(LocalRpcServerTest, CollectPreservesMetricOnlySamplesInBatchTerminalResponse) {
    TestLocalRpcServer server;
    auto               mock_stream = createMockStream();
    GenerateOutputs    metric;
    metric.frontend_metric_only     = true;
    metric.frontend_sp_tpot_samples = {{1, 50.0}};
    GenerateOutputs terminal;
    terminal.generate_outputs.emplace_back();
    terminal.generate_outputs.back().finished = true;
    terminal.frontend_generate_token_num      = 9;
    terminal.frontend_sp_tpot_samples         = {{2, 75.0}};
    EXPECT_CALL(*mock_stream, nextOutput(_))
        .WillOnce(Return(ErrorResult<GenerateOutputs>(std::move(metric))))
        .WillOnce(Return(ErrorResult<GenerateOutputs>(std::move(terminal))))
        .WillOnce(Return(ErrorResult<GenerateOutputs>(ErrorCode::FINISHED, "finished")));
    std::shared_ptr<GenerateStream> stream = mock_stream;
    GenerateOutputs                 result;
    EXPECT_TRUE(server.collect(stream, result).ok());
    ASSERT_EQ(result.generate_outputs.size(), 1);
    EXPECT_TRUE(result.generate_outputs[0].finished);
    EXPECT_FALSE(result.frontend_metric_only);
    EXPECT_EQ(result.frontend_generate_token_num, 9);
    ASSERT_EQ(result.frontend_sp_tpot_samples.size(), 2);
    EXPECT_EQ(result.frontend_sp_tpot_samples[0].first, 1);
    EXPECT_EQ(result.frontend_sp_tpot_samples[1].first, 2);
}

TEST(LocalRpcServerTest, CollectChecksCancellationBeforeHandlingEveryWakeReason) {
    for (const auto reason :
         std::array{WakeReason::OUTPUT, WakeReason::FINISHED, WakeReason::STREAM_ERROR, WakeReason::TIMEOUT}) {
        TestLocalRpcServer server;
        auto               mock_stream     = createMockStream();
        auto*              mock_stream_ptr = mock_stream.get();
        EXPECT_CALL(*mock_stream, nextOutput(_)).WillOnce(InvokeWithoutArgs([&server, mock_stream_ptr, reason] {
            publishWakeError(mock_stream_ptr, reason);
            server.cancelled = true;
            return wakeResult(reason);
        }));
        std::shared_ptr<GenerateStream> stream = mock_stream;

        const auto status = server.collect(stream);

        EXPECT_EQ(status.code(), ErrorCode::CANCELLED);
        EXPECT_EQ(stream->statusInfo().code(), expectedStreamError(reason));
    }
}

TEST(LocalRpcServerTest, PollInterruptsBlockedNextOutputAfterClientCancellation) {
    TestLocalRpcServer              server;
    auto                            cancellation_checked = server.cancellationChecked();
    std::shared_ptr<GenerateStream> stream               = createNormalStream();
    auto poll_result = std::async(std::launch::async, [&server, &stream] { return server.poll(stream); });

    EXPECT_EQ(cancellation_checked.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    server.cancelled = true;

    const auto wait_status = poll_result.wait_for(std::chrono::seconds(5));
    if (wait_status != std::future_status::ready) {
        stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "test poll cancellation timed out");
    }
    EXPECT_EQ(wait_status, std::future_status::ready);
    EXPECT_EQ(poll_result.get().error_code(), grpc::StatusCode::CANCELLED);
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::CANCELLED);
}

TEST(LocalRpcServerTest, PollClassifiesClosedResponseStreamAsCancelled) {
    TestLocalRpcServer server;
    FailingWriter      writer;
    auto               mock_stream = createMockStream();
    EXPECT_CALL(*mock_stream, nextOutput(_)).WillOnce(InvokeWithoutArgs([] {
        GenerateOutputs outputs;
        outputs.request_id = 1;
        return ErrorResult<GenerateOutputs>(std::move(outputs));
    }));
    std::shared_ptr<GenerateStream> stream = mock_stream;

    const auto status = server.poll(&writer, stream);

    EXPECT_EQ(status.error_code(), grpc::StatusCode::CANCELLED);
    EXPECT_EQ(status.error_message(), "request output consumer closed");
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::CANCELLED);
    EXPECT_EQ(writer.write_count_, 1);
}

TEST(LocalRpcServerTest, CollectInterruptsBlockedNextOutputAfterClientCancellation) {
    TestLocalRpcServer              server;
    auto                            cancellation_checked = server.cancellationChecked();
    std::shared_ptr<GenerateStream> stream               = createNormalStream();
    auto collect_result = std::async(std::launch::async, [&server, &stream] { return server.collect(stream); });

    EXPECT_EQ(cancellation_checked.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    server.cancelled = true;

    const auto wait_status = collect_result.wait_for(std::chrono::seconds(5));
    if (wait_status != std::future_status::ready) {
        stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "test collect cancellation timed out");
    }
    EXPECT_EQ(wait_status, std::future_status::ready);
    EXPECT_EQ(collect_result.get().code(), ErrorCode::CANCELLED);
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::CANCELLED);
}

TEST(LocalRpcServerTest, DecodeTerminalResponseStopsPollingCompanionPrefillRpc) {
    TestLocalRpcServer server;
    RecordingWriter    writer;
    auto               normal               = createNormalStream(RoleType::DECODE);
    normal->generateConfig()->pd_separation = true;
    GenerateOutputs outputs;
    GenerateOutput  output;
    output.finished   = true;
    output.output_ids = torch::tensor({{42}}, torch::kInt32);
    outputs.generate_outputs.push_back(std::move(output));
    normal->enqueueGenerateOutput(std::move(outputs));
    normal->generate_status_->status.store(StreamState::FINISHED);
    std::shared_ptr<GenerateStream> stream = normal;

    FirstError late_failure;
    late_failure.record(ErrorInfo(ErrorCode::CANCELLED, "late Prefill error"));
    int  polls = 0;
    auto status =
        server.poll(&writer, stream, [&] { return ++polls == 1 ? FirstError::Snapshot{} : late_failure.snapshot(); });

    EXPECT_TRUE(status.ok()) << status.error_message();
    EXPECT_EQ(polls, 1);
    ASSERT_EQ(writer.outputs_.size(), 1u);
}

TEST(LocalRpcServerTest, PrefillCompletionWaitHonorsHandoffDeadline) {
    TestLocalRpcServer server;
    RecordingWriter    writer;
    auto               normal                    = createNormalStream(RoleType::PREFILL);
    normal->generateConfig()->pd_separation      = true;
    normal->generateInput()->request_deadline_ms = currentTimeMs() - 1;
    normal->generate_status_->status.store(StreamState::RUNNING);
    GenerateOutputs outputs;
    GenerateOutput  output;
    output.finished   = true;
    output.output_ids = torch::tensor({{42}}, torch::kInt32);
    outputs.generate_outputs.push_back(std::move(output));
    normal->enqueueGenerateOutput(std::move(outputs));
    normal->reportEvent(StreamEvents::PrefillHandoffReady);
    std::shared_ptr<GenerateStream> stream = normal;

    const auto status = server.poll(&writer, stream);

    EXPECT_EQ(status.error_code(), grpc::StatusCode::DEADLINE_EXCEEDED);
    EXPECT_EQ(normal->statusInfo().code(), ErrorCode::GENERATE_TIMEOUT);
    ASSERT_EQ(writer.outputs_.size(), 1u);
}

TEST(LocalRpcServerTest, PollCollectsOnlyNonStreamingDecodeHandoffBlocks) {
    for (const auto role : {RoleType::PDFUSION, RoleType::DECODE}) {
        for (bool streaming : {false, true}) {
            SCOPED_TRACE(static_cast<int>(role));
            SCOPED_TRACE(streaming);
            TestLocalRpcServer server;
            RecordingWriter    writer;
            auto               normal               = createNormalStream(role);
            normal->generateConfig()->pd_separation = role == RoleType::DECODE;
            normal->generateConfig()->is_streaming  = streaming;
            normal->generateConfig()->aux_info      = true;
            for (int block = 0; block < 2; ++block) {
                GenerateOutputs outputs;
                outputs.request_id = 123;
                GenerateOutput output;
                output.finished = block == 1;
                output.output_ids =
                    block == 0 ? torch::tensor({{7}}, torch::kInt32) : torch::tensor({{8, 9}}, torch::kInt32);
                output.aux_info.output_len      = block == 0 ? 1 : 3;
                output.aux_info.step_output_len = block == 0 ? 1 : 2;
                output.aux_info.reuse_len       = 96;
                if (block == 0) {
                    output.logits = torch::ones({1, 4});
                }
                outputs.generate_outputs.push_back(std::move(output));
                normal->enqueueGenerateOutput(std::move(outputs));
            }
            normal->generate_status_->status.store(StreamState::FINISHED);
            std::shared_ptr<GenerateStream> stream = normal;
            ASSERT_TRUE(server.poll(&writer, stream).ok());
            const bool collected = role == RoleType::DECODE && !streaming;
            ASSERT_EQ(writer.outputs_.size(), collected ? 1u : 2u);
            const auto& final = writer.outputs_.back().flatten_output();
            ASSERT_EQ(final.aux_info_size(), 1);
            EXPECT_EQ(final.aux_info(0).step_output_len(), collected ? 3 : 2);
            EXPECT_EQ(final.aux_info(0).total_reuse_len(), 96);
            EXPECT_EQ(final.output_ids().shape(2), collected ? 3 : 2);
            EXPECT_EQ(final.logits().shape_size(), 0);
        }
    }
}

TEST(LocalRpcServerTest, PollKeepsTerminalLogitsWhenSelectionCannotMatch) {
    for (const bool aux_info : {false, true}) {
        SCOPED_TRACE(aux_info);
        auto input                               = std::make_shared<GenerateInput>();
        input->generate_config                   = std::make_shared<GenerateConfig>();
        input->begin_time_us                     = autil::TimeUtility::currentTimeInMicroSeconds();
        input->input_ids                         = torch::tensor({1, 2, 3}, torch::kInt32);
        input->generate_config->pd_separation    = true;
        input->generate_config->is_streaming     = false;
        input->generate_config->max_new_tokens   = 3;
        input->generate_config->ignore_eos       = true;
        input->generate_config->return_logits    = true;
        input->generate_config->logits_index     = 4;
        input->generate_config->aux_info         = aux_info;
        input->generate_config->select_tokens_id = {3, 1};

        ModelConfig model;
        model.max_seq_len = 16;
        model.vocab_size  = 16;
        ResourceContext resources;
        resources.role_type = RoleType::DECODE;
        auto normal = std::make_shared<NormalGenerateStream>(input, model, RuntimeConfig{}, resources, nullptr);
        normal->generate_status_->status.store(StreamState::RUNNING);

        const auto logits = torch::zeros({1, 16});
        for (int step = 1; step <= 3; ++step) {
            logits.copy_(torch::arange(16, logits.options()) + step * 10);
            normal->step();
            normal->update(StreamUpdateInfo{.new_tokens             = torch::tensor({{step + 6}}, torch::kInt32),
                                            .num_new_tokens         = 1,
                                            .logits                 = logits,
                                            .update_remote_generate = step > 1});
        }

        ASSERT_TRUE(normal->hasEvent(StreamEvents::GenerateDone));
        TestLocalRpcServer             server;
        RecordingWriter                writer;
        std::shared_ptr<GenerateStream> stream = normal;
        ASSERT_TRUE(server.poll(&writer, stream).ok());
        ASSERT_EQ(writer.outputs_.size(), 1u);
        const auto& output = writer.outputs_.front().flatten_output();
        ASSERT_EQ(output.finished_size(), 1);
        EXPECT_TRUE(output.finished(0));
        ASSERT_EQ(output.aux_info_size(), aux_info ? 1 : 0);
        if (aux_info) {
            EXPECT_EQ(output.aux_info(0).output_len(), 3);
        }
        const auto expected_tokens = torch::tensor({7, 8, 9}, torch::kInt32);
        EXPECT_EQ(output.output_ids().int32_data(),
                  std::string(static_cast<const char*>(expected_tokens.data_ptr()), expected_tokens.nbytes()));
        ASSERT_TRUE(output.has_logits());
        const auto expected_logits = torch::tensor({33.0f, 31.0f});
        EXPECT_EQ(output.logits().fp32_data(),
                  std::string(static_cast<const char*>(expected_logits.data_ptr()), expected_logits.nbytes()));
    }
}

TEST(LocalRpcServerTest, PollWritesFinalLocalOutputBeforeRemoteHandoff) {
    TestLocalRpcServer              server;
    RecordingWriter                 writer;
    auto                            normal_stream = createNormalStream();
    std::shared_ptr<GenerateStream> stream        = normal_stream;
    normal_stream->setNeedReleaseResource(true);
    normal_stream->generate_status_->status.store(StreamState::RUNNING);

    {
        std::lock_guard<std::mutex> lock(*normal_stream->mutex_);
        GenerateOutputs             outputs;
        outputs.request_id = 123;
        normal_stream->enqueueGenerateOutput(std::move(outputs));
        normal_stream->reportEventWithoutLock(StreamEvents::PrefillHandoffReady);
    }

    const auto status = server.poll(&writer, stream);

    EXPECT_TRUE(status.ok());
    ASSERT_EQ(writer.outputs_.size(), 1);
    EXPECT_EQ(writer.outputs_[0].request_id(), 123);
    EXPECT_TRUE(stream->hasEvent(StreamEvents::PrefillHandoffReady));
    EXPECT_EQ(stream->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(normal_stream->stream_cache_resource_->isResourceReleased());
    EXPECT_FALSE(normal_stream->hasOutput());
}

namespace {
thread_local std::function<void()>   rpc_terminal_pack_hook;
std::unique_ptr<at::ObserverContext> observeRpcTerminalPack(const at::RecordFunction& fn) {
    if (std::string(fn.name()).find("rpc.pack_terminal_result(") == 0 && rpc_terminal_pack_hook) {
        rpc_terminal_pack_hook();
    }
    return nullptr;
}
}  // namespace

TEST(LocalRpcServerTest, TerminalRpcPackingIsOutsideStreamLockAndCancellationStopsWrite) {
    for (bool cancel_during_pack : {false, true}) {
        TestLocalRpcServer server;
        auto               input = std::make_shared<GenerateInput>();
        input->generate_config   = std::make_shared<GenerateConfig>();
        input->input_ids         = torch::tensor({1, 2, 3}, torch::kInt32);
        input->begin_time_us     = autil::TimeUtility::currentTimeInMicroSeconds();
        ModelConfig model;
        model.max_seq_len = 8;
        model.vocab_size  = 32;
        auto normal = std::make_shared<NormalGenerateStream>(input, model, RuntimeConfig{}, ResourceContext{}, nullptr);
        normal->generateConfig()->max_new_tokens = 1;
        normal->generateConfig()->min_new_tokens = 1;
        normal->generateConfig()->ignore_eos     = true;
        normal->generateConfig()->is_streaming   = false;
        normal->generate_status_->status.store(StreamState::RUNNING);
        normal->step();
        normal->update(StreamUpdateInfo{.new_tokens     = torch::tensor({7}, torch::kInt32).reshape({1, 1}),
                                        .num_new_tokens = 1,
                                        .cum_log_probs  = torch::tensor({-0.5f})});
        ASSERT_TRUE(normal->hasOutput());
        ASSERT_TRUE(normal->generate_outputs_.front().batched_output);
        std::shared_ptr<GenerateStream> stream = normal;
        RecordingWriter                 writer;
        std::promise<void>              pack_started, resume;
        auto                            entered = pack_started.get_future();
        auto                            proceed = resume.get_future().share();
        auto                            rpc     = std::async(std::launch::async, [&] {
            rpc_terminal_pack_hook = [&] {
                pack_started.set_value();
                proceed.wait();
            };
            const auto cb = at::addThreadLocalCallback(at::RecordFunctionCallback(observeRpcTerminalPack));
            auto       status = server.poll(&writer, stream);
            at::removeCallback(cb);
            rpc_terminal_pack_hook = {};
            return status;
        });
        const bool started = entered.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        EXPECT_TRUE(started);
        if (started) {
            const bool unlocked = normal->mutex_->try_lock();
            EXPECT_TRUE(unlocked);
            if (unlocked) {
                normal->mutex_->unlock();
                EXPECT_EQ(normal->moveToNext(), StreamState::FINISHED);
                EXPECT_FALSE(normal->hasPendingAsyncBookkeeping());
            }
            server.cancelled = cancel_during_pack;
        }
        resume.set_value();
        if (rpc.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
            normal->reportError(ErrorCode::EXECUTION_EXCEPTION, "test timed out");
        }
        const auto status = rpc.get();
        if (cancel_during_pack) {
            EXPECT_EQ(status.error_code(), grpc::StatusCode::CANCELLED);
            EXPECT_TRUE(writer.outputs_.empty());
        } else {
            EXPECT_TRUE(status.ok());
            ASSERT_EQ(writer.outputs_.size(), 1);
            const auto& output = writer.outputs_[0].flatten_output();
            EXPECT_EQ(output.finished_size(), 1);
            EXPECT_TRUE(output.finished(0));
            EXPECT_EQ(output.output_ids().shape_size(), 3);
            EXPECT_EQ(output.output_ids().int32_data(), std::string("\x07\0\0\0", 4));
        }
    }
}

namespace {

class WorkerStatusTestScheduler final: public SchedulerBase {
public:
    absl::Status enqueue(const GenerateStreamPtr&) override {
        return absl::OkStatus();
    }
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
    enqueueGroup(const std::vector<GenerateStreamPtr>& streams) override {
        return {std::vector<bool>(streams.size(), true), streams};
    }
    absl::StatusOr<ScheduleOutput> schedule() override {
        return ScheduleOutput{};
    }
    absl::Status stop() override {
        return absl::OkStatus();
    }
    bool empty() override {
        return tasks.empty();
    }
    int64_t lastScheduleTime() override {
        return 0;
    }
    int64_t onflightStreams() override {
        return static_cast<int64_t>(tasks.size());
    }
    std::vector<EngineScheduleInfo::TaskInfo> runningTaskList() override {
        return tasks;
    }

    std::vector<EngineScheduleInfo::TaskInfo> tasks;
};

class WorkerStatusTestEngine final: public EngineBase {
public:
    explicit WorkerStatusTestEngine(const EngineInitParams& params = EngineInitParams{}): EngineBase(params) {
        auto scheduler = std::make_unique<WorkerStatusTestScheduler>();
        scheduler_raw_ = scheduler.get();
        scheduler_     = std::move(scheduler);
    }

    GenerateStreamPtr enqueue(const std::shared_ptr<GenerateInput>&) override {
        return nullptr;
    }
    void enqueue(GenerateStreamPtr&) override {}
    absl::Status stop() override {
        return absl::OkStatus();
    }
    absl::StatusOr<GenerateStreamPtr> preRun(const std::shared_ptr<GenerateInput>&, preRunMode) override {
        return absl::UnimplementedError("unused in worker status test");
    }
    KVCacheInfo getCacheStatusInfo(int64_t, bool) override {
        return {};
    }

    WorkerStatusTestScheduler& testScheduler() {
        return *scheduler_raw_;
    }

private:
    WorkerStatusTestScheduler* scheduler_raw_{nullptr};
};

GenerateStreamPtr createWorkerStatusStream(int64_t request_id, int64_t batch_id = -1) {
    auto input             = std::make_shared<GenerateInput>();
    input->request_id      = request_id;
    input->group_id        = batch_id;
    input->begin_time_us   = autil::TimeUtility::currentTimeInMicroSeconds();
    input->input_ids       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
    input->generate_config = std::make_shared<GenerateConfig>();
    ModelConfig model_config;
    model_config.max_seq_len = 16;
    model_config.vocab_size  = 32;
    return std::make_shared<NormalGenerateStream>(input, model_config, RuntimeConfig{}, ResourceContext{}, nullptr);
}

}  // namespace

TEST(LocalRpcServerTest, GetWorkerStatusExposesWaitingLoadingAndLiveDecodeIterateCount) {
    TestLocalRpcServer server;
    server.meta_                                 = std::make_shared<RpcServerRuntimeMeta>();
    server.maga_init_params_.model_config_.max_seq_len = 128;
    auto engine                                  = std::make_shared<WorkerStatusTestEngine>();
    server.setEngineForTest(engine);

    // Enqueue decode task into meta_ (where iterate_count starts frozen at 0 as under stream=False)
    // and publish live scheduler task info with iterate_count=3 and RUNNING phase.
    auto decode_stream = createWorkerStatusStream(/*request_id=*/201, /*batch_id=*/5);
    server.meta_->enqueue(201, decode_stream);

    EngineScheduleInfo::TaskInfo decode_sched{};
    decode_sched.request_id      = 201;
    decode_sched.batch_id        = 5;
    decode_sched.prefix_length   = 8;
    decode_sched.input_length    = 16;
    decode_sched.waiting_time_ms = 12;
    decode_sched.iterate_count   = 3;
    decode_sched.phase           = TaskPhase::RUNNING;

    // Waiting and loading tasks present in scheduler (e.g., queued prefills / BatchGenerateCall).
    EngineScheduleInfo::TaskInfo loading_sched{};
    loading_sched.request_id      = 202;
    loading_sched.batch_id        = -1;
    loading_sched.prefix_length   = 12;
    loading_sched.input_length    = 20;
    loading_sched.waiting_time_ms = 27;
    loading_sched.iterate_count   = 0;
    loading_sched.phase           = TaskPhase::KV_ALLOCATED;

    EngineScheduleInfo::TaskInfo waiting_sched{};
    waiting_sched.request_id      = 203;
    waiting_sched.batch_id        = 9;
    waiting_sched.prefix_length   = 0;
    waiting_sched.input_length    = 24;
    waiting_sched.waiting_time_ms = 42;
    waiting_sched.iterate_count   = 0;
    waiting_sched.phase           = TaskPhase::RECEIVED;

    engine->testScheduler().tasks = {decode_sched, loading_sched, waiting_sched};

    grpc::ServerContext context;
    StatusVersionPB     request;
    request.set_latest_finished_version(-1);
    WorkerStatusPB response;
    ASSERT_TRUE(server.GetWorkerStatus(&context, &request, &response).ok());

    ASSERT_EQ(response.running_task_info_size(), 3);
    const auto find_pb = [&](int64_t req_id) -> const TaskInfoPB* {
        for (const auto& t : response.running_task_info()) {
            if (t.request_id() == req_id) {
                return &t;
            }
        }
        return nullptr;
    };

    const auto* pb_decode = find_pb(201);
    ASSERT_NE(pb_decode, nullptr);
    EXPECT_EQ(pb_decode->phase(), ::TASK_PHASE_RUNNING);
    EXPECT_FALSE(pb_decode->is_waiting());
    EXPECT_EQ(pb_decode->iterate_count(), 3);
    EXPECT_EQ(pb_decode->waiting_time_ms(), 12);
    EXPECT_EQ(pb_decode->prefix_length(), 8);
    EXPECT_EQ(pb_decode->input_length(), 16);
    EXPECT_EQ(pb_decode->batch_id(), 5);

    const auto* pb_loading = find_pb(202);
    ASSERT_NE(pb_loading, nullptr);
    EXPECT_EQ(pb_loading->phase(), ::TASK_PHASE_KV_ALLOCATED);
    EXPECT_TRUE(pb_loading->is_waiting());
    EXPECT_EQ(pb_loading->iterate_count(), 0);
    EXPECT_EQ(pb_loading->waiting_time_ms(), 27);
    EXPECT_EQ(pb_loading->prefix_length(), 12);

    const auto* pb_waiting = find_pb(203);
    ASSERT_NE(pb_waiting, nullptr);
    EXPECT_EQ(pb_waiting->phase(), ::TASK_PHASE_RECEIVED);
    EXPECT_TRUE(pb_waiting->is_waiting());
    EXPECT_EQ(pb_waiting->iterate_count(), 0);
    EXPECT_EQ(pb_waiting->waiting_time_ms(), 42);
    EXPECT_EQ(pb_waiting->batch_id(), 9);
}

TEST(LocalRpcServerTest, GetWorkerStatusPreservesPreemptionOverlayAndDeduplicatesFinishedTasks) {
    TestLocalRpcServer server;
    server.meta_ = std::make_shared<RpcServerRuntimeMeta>();
    auto engine  = std::make_shared<WorkerStatusTestEngine>();
    server.setEngineForTest(engine);

    auto preempted_stream = createWorkerStatusStream(/*request_id=*/301, /*batch_id=*/2);
    server.meta_->enqueue(301, preempted_stream);
    server.meta_->markPriorityPreemptionCanceling(TaskIdentity{301, 2});

    auto finished_stream = createWorkerStatusStream(/*request_id=*/302, /*batch_id=*/3);
    server.meta_->enqueue(302, finished_stream);
    server.meta_->dequeue(302, finished_stream);

    EngineScheduleInfo::TaskInfo preempted_sched{};
    preempted_sched.request_id      = 301;
    preempted_sched.batch_id        = 2;
    preempted_sched.input_length    = 10;
    preempted_sched.waiting_time_ms = 5;
    preempted_sched.iterate_count   = 2;
    preempted_sched.phase           = TaskPhase::RUNNING;

    EngineScheduleInfo::TaskInfo stale_finished_sched{};
    stale_finished_sched.request_id    = 302;
    stale_finished_sched.batch_id      = 3;
    stale_finished_sched.input_length  = 10;
    stale_finished_sched.iterate_count = 4;
    stale_finished_sched.phase         = TaskPhase::RUNNING;

    engine->testScheduler().tasks = {preempted_sched, stale_finished_sched};

    grpc::ServerContext context;
    StatusVersionPB     request;
    request.set_latest_finished_version(-1);
    WorkerStatusPB response;
    ASSERT_TRUE(server.GetWorkerStatus(&context, &request, &response).ok());

    ASSERT_EQ(response.running_task_info_size(), 1);
    EXPECT_EQ(response.running_task_info(0).request_id(), 301);
    EXPECT_EQ(response.running_task_info(0).iterate_count(), 2);
    EXPECT_EQ(response.running_task_info(0).priority_preemption_progress(), ::PRIORITY_PREEMPTION_CANCELING);

    ASSERT_EQ(response.finished_task_list_size(), 1);
    EXPECT_EQ(response.finished_task_list(0).request_id(), 302);
}

namespace {

class PrefetchTestEngine: public EngineBase {
public:
    PrefetchTestEngine(): EngineBase(EngineInitParams()) {}

    std::shared_ptr<GenerateStream> enqueue(const std::shared_ptr<GenerateInput>&) override {
        return nullptr;
    }
    void enqueue(std::shared_ptr<GenerateStream>&) override {}
    absl::Status stop() override {
        return absl::OkStatus();
    }
    absl::StatusOr<GenerateStreamPtr> preRun(const std::shared_ptr<GenerateInput>&, preRunMode) override {
        return absl::UnimplementedError("unused");
    }
    KVCacheInfo getCacheStatusInfo(int64_t, bool) override {
        return {};
    }

    CachePrefetchResult prefetchCache(const int32_t*         token_ids,
                                      size_t                 num_tokens,
                                      int64_t                ttl_ms,
                                      std::optional<int64_t> request_id,
                                      const std::string&     lora_id) override {
        last_tokens.assign(token_ids, token_ids + num_tokens);
        last_ttl_ms     = ttl_ms;
        last_request_id = request_id;
        last_lora_id    = lora_id;
        return next_result;
    }

    std::vector<int32_t>   last_tokens;
    int64_t                last_ttl_ms{0};
    std::optional<int64_t> last_request_id;
    std::string            last_lora_id;
    CachePrefetchResult    next_result{true, false, "", 3, 1, 8, 2500};
};

}  // namespace

TEST(LocalRpcServerTest, PrefetchCacheValidatesAndForwardsToEngine) {
    TestLocalRpcServer server;
    auto               engine = std::make_shared<PrefetchTestEngine>();
    server.setEngineForTest(engine);

    grpc::ServerContext   context;
    PrefetchCacheRequestPB req;
    req.set_request_id(77);
    req.set_ttl_ms(2500);
    req.set_lora_id("adapter-a");
    std::vector<int32_t> big_tokens(2048);
    for (size_t i = 0; i < big_tokens.size(); ++i) {
        big_tokens[i] = static_cast<int32_t>(i + 10);
    }
    QueryConverter::encodeTokenIds(
        big_tokens.data(), big_tokens.size(), req.mutable_token_ids(), req.mutable_token_ids_bytes());
    ASSERT_TRUE(req.token_ids().empty());
    ASSERT_FALSE(req.token_ids_bytes().empty());

    PrefetchCacheResponsePB resp;
    ASSERT_TRUE(server.PrefetchCache(&context, &req, &resp).ok());
    EXPECT_EQ(resp.status(), PrefetchCacheStatusPB::PREFETCH_STATUS_OK);
    EXPECT_EQ(resp.matched_blocks(), 3);
    EXPECT_EQ(resp.loading_blocks(), 1);
    EXPECT_EQ(resp.total_blocks(), 8);
    EXPECT_EQ(resp.applied_ttl_ms(), 2500);
    EXPECT_EQ(engine->last_tokens, big_tokens);
    EXPECT_EQ(engine->last_ttl_ms, 2500);
    EXPECT_EQ(engine->last_request_id, std::optional<int64_t>(77));
    EXPECT_EQ(engine->last_lora_id, "adapter-a");

    // Negative ttl_ms rejected with INVALID_ARGUMENT
    PrefetchCacheRequestPB bad_ttl;
    bad_ttl.set_ttl_ms(-1);
    PrefetchCacheResponsePB bad_ttl_resp;
    auto                    status = server.PrefetchCache(&context, &bad_ttl, &bad_ttl_resp);
    EXPECT_EQ(status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(bad_ttl_resp.status(), PrefetchCacheStatusPB::PREFETCH_STATUS_INVALID_ARGUMENT);

    // Malformed token_ids_bytes rejected with INVALID_ARGUMENT
    PrefetchCacheRequestPB malformed;
    malformed.set_token_ids_bytes("abc");
    PrefetchCacheResponsePB malformed_resp;
    status = server.PrefetchCache(&context, &malformed, &malformed_resp);
    EXPECT_EQ(status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(malformed_resp.status(), PrefetchCacheStatusPB::PREFETCH_STATUS_INVALID_ARGUMENT);

    // Unsupported engine returns PREFETCH_STATUS_UNSUPPORTED
    auto unsupported_engine = std::make_shared<WorkerStatusTestEngine>();
    server.setEngineForTest(unsupported_engine);
    PrefetchCacheRequestPB simple_req;
    simple_req.add_token_ids(1);
    simple_req.add_token_ids(2);
    PrefetchCacheResponsePB unsupported_resp;
    ASSERT_TRUE(server.PrefetchCache(&context, &simple_req, &unsupported_resp).ok());
    EXPECT_EQ(unsupported_resp.status(), PrefetchCacheStatusPB::PREFETCH_STATUS_UNSUPPORTED);
}

}  // namespace rtp_llm
