#include <ATen/record_function.h>
#include <functional>
#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <thread>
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
    using LocalRpcServer::serializeErrorMsg;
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

    void configureProfile(int tp_size, int world_size, int world_rank, const std::vector<std::string>& worker_addrs) {
        auto& parallelism                                        = maga_init_params_.parallelism_config;
        parallelism.tp_size                                      = tp_size;
        parallelism.dp_size                                      = world_size / tp_size;
        parallelism.world_size                                   = world_size;
        parallelism.world_rank                                   = world_rank;
        parallelism.tp_rank                                      = world_rank % tp_size;
        parallelism.dp_rank                                      = world_rank / tp_size;
        maga_init_params_.runtime_config.shutdown_worker_grpc_addrs = worker_addrs;
    }

    const BroadcastManager* worldBroadcaster() const {
        return world_broadcaster_.get();
    }

    std::atomic<bool> cancelled{false};

protected:
    bool isCancelled(grpc::ServerContext*) const override {
        std::call_once(cancellation_check_once_, [this] { cancellation_checked_.set_value(); });
        return cancelled.load();
    }

    bool isConfiguredWorkerPeer(grpc::ServerContext*) const override {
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

    absl::Status startLoop() override {
        return absl::OkStatus();
    }

    absl::Status stop() override {
        return absl::OkStatus();
    }

    absl::StatusOr<GenerateStreamPtr> preRun(const std::shared_ptr<GenerateInput>&, preRunMode) override {
        return absl::UnimplementedError("unused in LocalRpcServerTest");
    }

    KVCacheInfo getCacheStatusInfo(int64_t, bool) override {
        ++cache_reads;
        return cache_status;
    }

    ErrorInfo checkHealth() const override {
        return health;
    }

    absl::StatusOr<InsertKVCacheResult> insertKVCache(const std::vector<int32_t>& token_ids,
                                                      const std::string&          auth_token) override {
        last_inserted_token_ids  = token_ids;
        last_inserted_auth_token = auth_token;
        if (!insert_kv_cache_status.ok()) {
            return insert_kv_cache_status;
        }
        return insert_kv_cache_result;
    }

    ErrorInfo                      health;
    int                            cache_reads{0};
    std::vector<GenerateStreamPtr> streams;
    KVCacheInfo                    cache_status;
    std::vector<int32_t>           last_inserted_token_ids;
    std::string                    last_inserted_auth_token;
    absl::Status                   insert_kv_cache_status = absl::OkStatus();
    InsertKVCacheResult            insert_kv_cache_result;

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

class RecordingProfileEngine: public FailingEngine {
public:
    RecordingProfileEngine(): FailingEngine(EngineFailureMode::REJECT_ALL) {}

    MOCK_METHOD(void, startTimelineProfiling, (const std::string&, int, int, bool), (override));
};

class RecordingProfileService: public RpcService::Service {
public:
    grpc::Status
    StartProfileInternal(grpc::ServerContext*, const StartProfileInternalRequestPB* request, EmptyPB*) override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            requests_.push_back(*request);
        }
        std::this_thread::sleep_for(delay);
        return status;
    }

    std::vector<StartProfileInternalRequestPB> requests() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return requests_;
    }

    grpc::Status              status;
    std::chrono::milliseconds delay{0};

private:
    mutable std::mutex                         mutex_;
    std::vector<StartProfileInternalRequestPB> requests_;
};

class StartProfileFanoutTest: public ::testing::Test {
protected:
    void SetUp() override {
        for (size_t rank = 0; rank < services_.size(); ++rank) {
            grpc::ServerBuilder builder;
            int                 port = 0;
            builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
            builder.RegisterService(&services_[rank]);
            servers_[rank] = builder.BuildAndStart();
            ASSERT_NE(servers_[rank], nullptr);
            ASSERT_GT(port, 0);
            addresses_.push_back("127.0.0.1:" + std::to_string(port));
        }
        request_.set_enable_all_rank(true);
        request_.set_trace_name("world_profile");
        request_.set_start_step(7);
        request_.set_num_steps(20);
        request_.set_profile_light(true);
    }

    void TearDown() override {
        for (auto& server : servers_) {
            if (server) {
                server->Shutdown();
                server->Wait();
            }
        }
    }

    void expectAllWorkersConfigured() const {
        for (size_t rank = 0; rank < services_.size(); ++rank) {
            SCOPED_TRACE(rank);
            const auto requests = services_[rank].requests();
            ASSERT_EQ(requests.size(), 1);
            EXPECT_EQ(requests[0].trace_name(), request_.trace_name());
            EXPECT_EQ(requests[0].start_step(), request_.start_step());
            EXPECT_EQ(requests[0].num_steps(), request_.num_steps());
            EXPECT_EQ(requests[0].profile_light(), request_.profile_light());
        }
    }

    std::array<RecordingProfileService, 4>       services_;
    std::array<std::unique_ptr<grpc::Server>, 4> servers_;
    std::vector<std::string>                     addresses_;
    TestLocalRpcServer                           server_;
    grpc::ServerContext                          context_;
    StartProfileRequestPB                        request_;
    EmptyPB                                      response_;
};

TEST_F(StartProfileFanoutTest, TpOneReachesEveryDpRankFromNonzeroLeader) {
    server_.configureProfile(/*tp_size=*/1, /*world_size=*/4, /*world_rank=*/2, addresses_);
    ASSERT_TRUE(server_.StartProfile(&context_, &request_, &response_).ok());
    expectAllWorkersConfigured();
}

TEST_F(StartProfileFanoutTest, ReachesAllTpAndDpRanksFromNonzeroLeader) {
    server_.configureProfile(/*tp_size=*/2, /*world_size=*/4, /*world_rank=*/2, addresses_);
    ASSERT_TRUE(server_.StartProfile(&context_, &request_, &response_).ok());
    expectAllWorkersConfigured();
}

TEST_F(StartProfileFanoutTest, RepeatedRequestsReuseBroadcaster) {
    server_.configureProfile(/*tp_size=*/2, /*world_size=*/4, /*world_rank=*/2, addresses_);
    EXPECT_EQ(server_.worldBroadcaster(), nullptr);
    ASSERT_TRUE(server_.StartProfile(&context_, &request_, &response_).ok());
    const auto* broadcaster = server_.worldBroadcaster();
    ASSERT_NE(broadcaster, nullptr);

    request_.set_trace_name("second_profile");
    request_.clear_profile_light();
    ASSERT_TRUE(server_.StartProfile(&context_, &request_, &response_).ok());
    EXPECT_EQ(server_.worldBroadcaster(), broadcaster);
    for (const auto& service : services_) {
        const auto requests = service.requests();
        ASSERT_EQ(requests.size(), 2);
        EXPECT_EQ(requests[0].trace_name(), "world_profile");
        EXPECT_EQ(requests[1].trace_name(), "second_profile");
        EXPECT_TRUE(requests[0].profile_light());
        EXPECT_FALSE(requests[1].profile_light());
    }
}

TEST_F(StartProfileFanoutTest, ConcurrentFirstRequestsReachEveryWorker) {
    server_.configureProfile(/*tp_size=*/2, /*world_size=*/4, /*world_rank=*/2, addresses_);
    std::promise<void>                       start;
    const auto                               ready = start.get_future().share();
    std::array<std::future<grpc::Status>, 4> calls;
    for (auto& call : calls) {
        call = std::async(std::launch::async, [&] {
            ready.wait();
            grpc::ServerContext context;
            EmptyPB             response;
            return server_.StartProfile(&context, &request_, &response);
        });
    }
    start.set_value();
    for (auto& call : calls) {
        EXPECT_TRUE(call.get().ok());
    }
    ASSERT_NE(server_.worldBroadcaster(), nullptr);
    for (const auto& service : services_) {
        const auto requests = service.requests();
        ASSERT_EQ(requests.size(), calls.size());
        for (const auto& request : requests) {
            EXPECT_EQ(request.trace_name(), request_.trace_name());
            EXPECT_EQ(request.start_step(), request_.start_step());
            EXPECT_EQ(request.num_steps(), request_.num_steps());
        }
    }
}

TEST_F(StartProfileFanoutTest, MissingOrPartialWorldAddressesAreRejectedBeforeFanout) {
    for (const auto& addresses : {std::vector<std::string>{}, std::vector<std::string>{addresses_[2]}}) {
        server_.configureProfile(/*tp_size=*/1, /*world_size=*/4, /*world_rank=*/2, addresses);
        const auto status = server_.StartProfile(&context_, &request_, &response_);
        EXPECT_EQ(status.error_code(), grpc::StatusCode::FAILED_PRECONDITION);
    }
    for (const auto& service : services_) {
        EXPECT_TRUE(service.requests().empty());
    }
}

TEST_F(StartProfileFanoutTest, NonTpLeaderIsRejected) {
    server_.configureProfile(/*tp_size=*/2, /*world_size=*/4, /*world_rank=*/3, addresses_);
    EXPECT_EQ(server_.StartProfile(&context_, &request_, &response_).error_code(), grpc::StatusCode::INVALID_ARGUMENT);
    for (const auto& service : services_) {
        EXPECT_TRUE(service.requests().empty());
    }
}

TEST_F(StartProfileFanoutTest, WorkerFailureIsReturnedWithAddress) {
    services_[3].status = grpc::Status(grpc::StatusCode::UNAVAILABLE, "injected profiler failure");
    server_.configureProfile(/*tp_size=*/1, /*world_size=*/4, /*world_rank=*/0, addresses_);
    const auto status = server_.StartProfile(&context_, &request_, &response_);
    EXPECT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
    EXPECT_THAT(status.error_message(), HasSubstr(addresses_[3]));
    EXPECT_THAT(status.error_message(), HasSubstr("injected profiler failure"));
    expectAllWorkersConfigured();
    const auto* broadcaster = server_.worldBroadcaster();
    services_[3].status     = grpc::Status::OK;
    ASSERT_TRUE(server_.StartProfile(&context_, &request_, &response_).ok());
    EXPECT_EQ(server_.worldBroadcaster(), broadcaster);
    for (const auto& service : services_) {
        EXPECT_EQ(service.requests().size(), 2);
    }
}

TEST_F(StartProfileFanoutTest, WorkerDeadlineIsReturnedWithoutThrowing) {
    services_[3].status = grpc::Status(grpc::StatusCode::DEADLINE_EXCEEDED, "injected profiler timeout");
    server_.configureProfile(/*tp_size=*/1, /*world_size=*/4, /*world_rank=*/0, addresses_);
    const auto status = server_.StartProfile(&context_, &request_, &response_);
    EXPECT_EQ(status.error_code(), grpc::StatusCode::DEADLINE_EXCEEDED);
    EXPECT_THAT(status.error_message(), HasSubstr(addresses_[3]));
    expectAllWorkersConfigured();
}

TEST_F(StartProfileFanoutTest, UnresponsiveWorkerHasBoundedDeadline) {
    services_[3].delay = std::chrono::milliseconds(3500);
    server_.configureProfile(/*tp_size=*/1, /*world_size=*/4, /*world_rank=*/0, addresses_);
    const auto start   = std::chrono::steady_clock::now();
    const auto status  = server_.StartProfile(&context_, &request_, &response_);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_EQ(status.error_code(), grpc::StatusCode::DEADLINE_EXCEEDED);
    EXPECT_THAT(status.error_message(), HasSubstr(addresses_[3]));
    EXPECT_GE(elapsed, std::chrono::milliseconds(2800));
    EXPECT_LT(elapsed, std::chrono::seconds(5));
    expectAllWorkersConfigured();
}

TEST_F(StartProfileFanoutTest, DisabledFanoutOnlyConfiguresLocalEngine) {
    auto engine = std::make_shared<RecordingProfileEngine>();
    server_.setEngineForTest(engine);
    server_.configureProfile(/*tp_size=*/2, /*world_size=*/4, /*world_rank=*/3, addresses_);
    request_.set_enable_all_rank(false);
    EXPECT_CALL(*engine, startTimelineProfiling("world_profile", 7, 20, true)).Times(1);
    ASSERT_TRUE(server_.StartProfile(&context_, &request_, &response_).ok());
    EXPECT_EQ(server_.worldBroadcaster(), nullptr);
    for (const auto& service : services_) {
        EXPECT_TRUE(service.requests().empty());
    }
}

TEST(StartProfileTest, StandaloneWithoutWorldAddressesConfiguresLocalEngine) {
    TestLocalRpcServer server;
    auto               engine = std::make_shared<RecordingProfileEngine>();
    server.setEngineForTest(engine);
    server.configureProfile(/*tp_size=*/1, /*world_size=*/1, /*world_rank=*/0, {});
    grpc::ServerContext   context;
    StartProfileRequestPB request;
    request.set_enable_all_rank(true);
    request.set_trace_name("standalone");
    request.set_num_steps(3);
    EmptyPB response;
    EXPECT_CALL(*engine, startTimelineProfiling("standalone", 0, 3, false)).Times(1);
    EXPECT_TRUE(server.StartProfile(&context, &request, &response).ok());
}

TEST(StartProfileTest, InternalRequestConfiguresLocalEngine) {
    TestLocalRpcServer server;
    auto               engine = std::make_shared<RecordingProfileEngine>();
    server.setEngineForTest(engine);
    grpc::ServerContext           context;
    StartProfileInternalRequestPB request;
    request.set_trace_name("world_profile");
    request.set_start_step(7);
    request.set_num_steps(20);
    request.set_profile_light(true);
    EmptyPB response;
    EXPECT_CALL(*engine, startTimelineProfiling("world_profile", 7, 20, true)).Times(1);
    EXPECT_TRUE(server.StartProfileInternal(&context, &request, &response).ok());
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
    absl::Status startLoop() override {
        return absl::OkStatus();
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

TEST(LocalRpcServerTest, StopBeforeEngineInitializationIsSafe) {
    LocalRpcServer server;
    ASSERT_EQ(server.getEngine(), nullptr);
    EXPECT_NO_THROW(server.stop());
}

TEST(LocalRpcServerTest, DeviceHealthReachesHealthWorkerAndCacheProbes) {
    class HealthStatusServer: public TestLocalRpcServer {
    public:
        EngineScheduleInfo getEngineScheduleInfo(int64_t) override {
            return {};
        }
    };
    for (const bool healthy : {true, false}) {
        SCOPED_TRACE(healthy);
        HealthStatusServer server;
        auto               engine = std::make_shared<FailingEngine>(EngineFailureMode::REJECT_ALL);
        if (!healthy) {
            engine->health = ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "device unavailable");
        }
        server.setEngineForTest(engine);
        grpc::ServerContext   context;
        EmptyPB               empty;
        CheckHealthResponsePB health_response;
        auto                  health_status = server.CheckHealth(&context, &empty, &health_response);
        EXPECT_EQ(health_status.ok(), healthy);
        EXPECT_EQ(health_response.health(), healthy ? "OK" : "UNHEALTHY");
        if (!healthy) {
            EXPECT_EQ(health_status.error_code(), grpc::StatusCode::UNAVAILABLE);
        }
        StatusVersionPB version;
        WorkerStatusPB  worker;
        EXPECT_TRUE(server.GetWorkerStatus(&context, &version, &worker).ok());
        EXPECT_EQ(worker.alive(), healthy);
        CacheVersionPB cache_version;
        CacheStatusPB  cache;
        auto           cache_status = server.GetCacheStatus(&context, &cache_version, &cache);
        EXPECT_EQ(cache_status.ok(), healthy);
        if (!healthy) {
            EXPECT_EQ(cache_status.error_code(), grpc::StatusCode::UNAVAILABLE);
        }
        EXPECT_EQ(engine->cache_reads, healthy ? 2 : 0);
    }
}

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
        autil::ScopeGuard                                       shutdown_servers([&] {
            for (auto& server : rpc_servers) {
                if (server) {
                    server->Shutdown();
                    server->Wait();
                }
            }
        });
        std::vector<std::string>                                worker_addrs;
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
            services[rank]           = std::make_unique<AllocatorDumpRpcService>(worker);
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

TEST(RpcErrorCodeTest, CaptureBackpressureRoundTripsDeclaredRpcEnum) {
    const auto code = ErrorCode::HIDDEN_STATE_CAPTURE_BACKPRESSURE;
    EXPECT_EQ(static_cast<int>(code), 8107);
    EXPECT_EQ(static_cast<int>(ErrorCodePB::HIDDEN_STATE_CAPTURE_BACKPRESSURE), 28);
    EXPECT_EQ(ErrorCodeToString(code), "HIDDEN_STATE_CAPTURE_BACKPRESSURE");
    EXPECT_EQ(transErrorCodeToRPC(code), ErrorCodePB::HIDDEN_STATE_CAPTURE_BACKPRESSURE);
    EXPECT_EQ(transRPCErrorCode(transErrorCodeToRPC(code)), code);
    EXPECT_EQ(transErrorCodeToGrpc(code), grpc::StatusCode::RESOURCE_EXHAUSTED);
}

TEST(LocalRpcServerTest, CaptureBackpressureSingleGrpcDetailsPreserveNativeCode) {
    TestLocalRpcServer server;
    const auto         status = server.serializeErrorMsg(
        "capture", ErrorInfo(ErrorCode::HIDDEN_STATE_CAPTURE_BACKPRESSURE, "capture admission full"));

    EXPECT_EQ(status.error_code(), grpc::StatusCode::RESOURCE_EXHAUSTED);
    ErrorDetailsPB details;
    ASSERT_TRUE(details.ParseFromString(status.error_details()));
    EXPECT_EQ(details.error_code(), 8107);
    EXPECT_EQ(details.error_message(), "capture admission full");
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
        auto normal         = std::make_shared<NormalGenerateStream>(input, model, RuntimeConfig{}, resources, nullptr);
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
        TestLocalRpcServer              server;
        RecordingWriter                 writer;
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

TEST_F(WorkerStatusRpcTest, InsertKVCacheRespectsGateAuthAndForwardsTokens) {
    grpc::ServerContext    context;
    InsertKVCacheRequestPB request;
    request.add_token_ids(11);
    request.add_token_ids(22);
    request.add_token_ids(33);
    request.add_token_ids(44);
    InsertKVCacheResponsePB response;

    // Default disabled switch must reject with PERMISSION_DENIED.
    server_.maga_init_params_.kv_cache_config.enable_synthetic_kv_cache = false;
    auto gated_status = server_.InsertKVCache(&context, &request, &response);
    EXPECT_EQ(gated_status.error_code(), grpc::StatusCode::PERMISSION_DENIED);
    EXPECT_TRUE(engine_->last_inserted_token_ids.empty());

    // Enabled switch with missing or wrong token must reject with UNAUTHENTICATED.
    server_.maga_init_params_.kv_cache_config.enable_synthetic_kv_cache     = true;
    server_.maga_init_params_.kv_cache_config.synthetic_kv_cache_auth_token = "rpc-secret";
    auto missing_auth_status = server_.InsertKVCache(&context, &request, &response);
    EXPECT_EQ(missing_auth_status.error_code(), grpc::StatusCode::UNAUTHENTICATED);
    EXPECT_TRUE(engine_->last_inserted_token_ids.empty());

    request.set_auth_token("wrong-secret");
    auto wrong_auth_status = server_.InsertKVCache(&context, &request, &response);
    EXPECT_EQ(wrong_auth_status.error_code(), grpc::StatusCode::UNAUTHENTICATED);
    EXPECT_TRUE(engine_->last_inserted_token_ids.empty());

    // Valid token forwards both token_ids and auth_token.
    request.set_auth_token("rpc-secret");
    engine_->insert_kv_cache_result = InsertKVCacheResult{4, 1, 0};
    auto ok_status                  = server_.InsertKVCache(&context, &request, &response);
    ASSERT_TRUE(ok_status.ok()) << ok_status.error_message();
    EXPECT_EQ(engine_->last_inserted_token_ids, (std::vector<int32_t>{11, 22, 33, 44}));
    EXPECT_EQ(engine_->last_inserted_auth_token, "rpc-secret");
    EXPECT_EQ(response.inserted_tokens(), 4);
    EXPECT_EQ(response.inserted_blocks(), 1);
    EXPECT_EQ(response.already_cached_tokens(), 0);

    engine_->insert_kv_cache_status = absl::ResourceExhaustedError("out of blocks");
    auto oom_status                 = server_.InsertKVCache(&context, &request, &response);
    EXPECT_EQ(oom_status.error_code(), grpc::StatusCode::RESOURCE_EXHAUSTED);
}

}  // namespace rtp_llm
