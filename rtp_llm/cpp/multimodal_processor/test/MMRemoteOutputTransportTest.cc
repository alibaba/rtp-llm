#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "grpcpp/grpcpp.h"
#include "gtest/gtest.h"
#include "kmonitor/client/core/MetricsCollector.h"
#include "rtp_llm/cpp/metrics/ServiceStatus.h"

#include "rtp_llm/cpp/model_rpc/TensorPbConvert.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.grpc.pb.h"
#include "rtp_llm/cpp/multimodal_processor/transport/MMRemoteOutputTransport.h"
#include "rtp_llm/cpp/multimodal_processor/transport/grpc/MMGrpcTransport.h"
#include "rtp_llm/cpp/multimodal_processor/transport/rdma/MMRdmaReader.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.grpc.pb.h"
#include "rtp_llm/cpp/telemetry/RpcTraceHelper.h"
#include "opentelemetry/exporters/memory/in_memory_span_exporter_factory.h"
#include "opentelemetry/exporters/memory/in_memory_span_data.h"
#include "opentelemetry/sdk/trace/span_data.h"
#include "opentelemetry/trace/scope.h"

// Orchestration of the LLM-side output transport: which reader gets a receipt and what happens
// when the encoder answers with a data plane that does not match the configured mode. The data
// plane itself (slot planning, manifest reassembly) is covered by MMRdmaTransportTest.cc; here
// both the control plane and the RDMA transport are fakes, so nothing needs hardware or a server.
namespace rtp_llm {

namespace {

TEST(MMTransportMetricsTest, HonorsWarmupAndDrainingWithRealSdkReports) {
    startKmonServiceStatus(nullptr);
    auto check = [](bool enabled, const std::string& serving) {
        auto monitor = std::make_shared<kmonitor::KMonitor>("mm_transport_metric_paths");
        monitor->SetServiceName("");
        auto reporter = std::make_shared<kmonitor::MetricsReporter>(monitor, "", kmonitor::MetricsTags("dp_rank", "0"));
        MMTransportMetrics metrics(reporter);
        metrics.reportRpcClientError("vit:1234", "rpc_error", "14");
        metrics.reportRpcMetrics("vit:1234", 17, 23, 31);
        kmonitor::MetricsCollector snapshot;
        monitor->GetMetrics(&snapshot, {kmonitor::NORMAL}, 10000);
        std::set<std::string> names;
        for (const auto* record : snapshot.GetRecords().getRecords()) {
            EXPECT_EQ(record->Tags()->FindTag(KMON_SERVICE_STATUS_TAG), serving);
            EXPECT_EQ(record->Tags()->FindTag("dp_rank"), "0");
            EXPECT_EQ(record->Tags()->FindTag("target"), "vit:1234");
            EXPECT_EQ(record->Tags()->FindTag("source"), kMetricSourceInferenceClient);
            for (const auto* value : record->Values()) {
                names.insert(value->Name());
                if (value->Name() == "rtp_llm_vit_rpc_client_error_qps") {
                    EXPECT_EQ(record->Tags()->FindTag("reason"), "rpc_error");
                    EXPECT_EQ(record->Tags()->FindTag("grpc_code"), "14");
                }
            }
        }
        if (enabled) {
            EXPECT_EQ(names,
                      (std::set<std::string>{"rtp_llm_vit_rpc_client_error_qps",
                                             "rtp_llm_vit_rpc_client_rt_us",
                                             "rtp_llm_vit_rpc_request_bytes",
                                             "rtp_llm_vit_rpc_response_bytes"}));
        } else {
            EXPECT_TRUE(names.empty());
        }
    };
    check(false, "false");
    setKmonServiceServing(true);
    check(true, "true");
    {
        ScopedKmonMetricsSuppression warmup;
        check(false, "false");
    }
    setKmonServiceServing(false);
    check(true, "false");
    stopKmonServiceStatus();
}

std::string uniqueEndpoint(const char* name) {
    return std::string("127.0.0.1:") + name;
}

torch::Tensor rows(int64_t n, int64_t cols = 4) {
    return torch::arange(0, n * cols, torch::kFloat32).reshape({n, cols});
}

// A receipt with one descriptor per handle, each declaring a single EMBEDDING chunk of `chunk_rows`
// rows. split_size describes the un-chunked per-image row counts, as the encoder sends it.
MultimodalOutputPB
rdmaReceipt(const std::vector<std::string>& handles, int64_t chunk_rows, const std::vector<int64_t>& split_size) {
    MultimodalOutputPB receipt;
    for (const auto& handle : handles) {
        auto* slot = receipt.add_output_rdma_slots();
        auto* desc = slot->mutable_rdma_descriptor();
        desc->set_lease_id(handle);
        desc->set_host("127.0.0.1");
        desc->set_port(1);
        desc->set_remote_addr(0x1000);
        auto* nic_key = desc->add_nic_keys();
        nic_key->set_nic_id(0);
        nic_key->set_rkey(1);
        auto* tensor = desc->add_tensors();
        tensor->add_shape(chunk_rows);
        tensor->add_shape(4);
        tensor->set_data_type(::RDMA_TENSOR_FLOAT32);
        tensor->set_nbytes(chunk_rows * 4 * 4);
        desc->set_payload_bytes(tensor->nbytes());
        slot->add_roles(MMRdmaSlotPB::EMBEDDING);
    }
    for (auto size : split_size) {
        receipt.add_split_size(size);
    }
    return receipt;
}

MultimodalOutputPB inlineReceipt(int64_t total_rows) {
    MultimodalOutputPB receipt;
    receipt.add_split_size(total_rows);
    return receipt;
}

// Returns a canned receipt per round and records what was advertised each time, so a test can
// assert both the number of ViT round trips and the capabilities each one carried.
class FakeControlClient: public MMControlClient {
public:
    std::vector<MultimodalOutputPB>       responses;
    std::vector<bool>                     advertised_rdma;
    std::vector<std::vector<std::string>> released;
    std::vector<std::string>*             log           = nullptr;
    size_t                                requests      = 0;
    size_t                                failure_round = std::numeric_limits<size_t>::max();
    ErrorInfo                             failure       = ErrorInfo::OkStatus();

    ErrorResult<MultimodalOutputPB>
    request(const std::string&, MultimodalInputsPB& request_pb, DeadlineBudget&) override {
        advertised_rdma.push_back(request_pb.support_rdma());
        if (log) {
            log->push_back("request");
        }
        const size_t round = requests++;
        if (round == failure_round) {
            return failure;
        }
        if (round >= responses.size()) {
            // Surfaces "the transport asked for more ViT forwards than the test allowed" as a
            // failure instead of undefined behaviour.
            return ErrorInfo(ErrorCode::UNKNOWN_ERROR, "unexpected extra vit round trip");
        }
        // ErrorResult only takes T by rvalue, and a vector element is an lvalue.
        MultimodalOutputPB receipt = responses[round];
        return receipt;
    }

    void release(const std::string&, const std::vector<std::string>& handles, DeadlineBudget&) override {
        released.push_back(handles);
        if (log) {
            log->push_back("release");
        }
    }

    void releaseAsync(std::string, std::vector<std::string> handles) override {
        released.push_back(std::move(handles));
        if (log) {
            log->push_back("release");
        }
    }
};

// Only the LLM half matters here; the encoder half is never called.
class FakeRdmaTransport: public rdma_transport::RdmaRead {
public:
    bool                      read_ok    = true;
    std::vector<std::string>* log        = nullptr;
    size_t                    reads      = 0;
    bool                      block_read = false;

    bool waitUntilReadEntered(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(block_mutex_);
        return block_cv_.wait_for(lock, timeout, [this] { return read_entered_; });
    }

    void unblockRead() {
        {
            std::lock_guard<std::mutex> lock(block_mutex_);
            read_unblocked_ = true;
        }
        block_cv_.notify_all();
    }

    rdma_transport::RdmaReadResult read(const std::vector<rdma_transport::RdmaDescriptor>& descriptors,
                                        int64_t) override {
        ++reads;
        if (block_read) {
            std::unique_lock<std::mutex> lock(block_mutex_);
            read_entered_ = true;
            block_cv_.notify_all();
            block_cv_.wait(lock, [this] { return read_unblocked_; });
        }
        rdma_transport::RdmaReadResult result;
        if (log) {
            log->push_back("read");
        }
        if (!read_ok) {
            result.status = ErrorInfo(ErrorCode::REMOTE_ALLOCATE_RESOURCE_READ_FAILED, "fake read failed");
            return result;
        }
        for (const auto& desc : descriptors) {
            for (const auto& tensor : desc.tensors) {
                result.tensors.push_back(rows(tensor.shape.at(0)));
            }
        }
        result.status = ErrorInfo::OkStatus();
        return result;
    }

private:
    std::mutex              block_mutex_;
    std::condition_variable block_cv_;
    bool                    read_entered_   = false;
    bool                    read_unblocked_ = false;
};

// Stands in for InlineReceiptReader so the orchestration tests can observe *whether* the terminal
// was reached without depending on the decode. The real InlineReceiptReader is covered separately
// below.
class FakeTerminalReader: public MMTerminalReceiptReader {
public:
    size_t                    consumed = 0;
    std::vector<std::string>* log      = nullptr;

    const char* name() const override {
        return "inline";
    }

    ErrorResult<MultimodalOutput> consumeTerminal(const MultimodalOutputPB& receipt, DeliveryContext&) override {
        ++consumed;
        if (log) {
            log->push_back("terminal");
        }
        MultimodalOutput output;
        int64_t          total_rows = 0;
        for (auto size : receipt.split_size()) {
            total_rows += size;
        }
        output.mm_features = {rows(total_rows > 0 ? total_rows : 1)};
        return output;
    }
};

struct Harness {
    FakeControlClient*                       control   = nullptr;
    FakeRdmaTransport*                       transport = nullptr;
    FakeTerminalReader*                      terminal  = nullptr;
    std::unique_ptr<MMRemoteOutputTransport> under_test;
    std::vector<std::string>                 log;

    // `with_transport == false` models a build that links no RDMA implementation: the reader is
    // still registered (only it can recognise a descriptor receipt) but advertises nothing, which
    // is exactly what createMMRemoteOutputTransport() sets up.
    explicit Harness(bool with_transport = true, std::optional<RdmaConfig> validated_config = std::nullopt) {
        auto control_up  = std::make_unique<FakeControlClient>();
        control          = control_up.get();
        control->log     = &log;
        auto terminal_up = std::make_unique<FakeTerminalReader>();
        terminal         = terminal_up.get();
        terminal->log    = &log;

        std::shared_ptr<FakeRdmaTransport> transport_sp;
        if (with_transport) {
            transport_sp   = std::make_shared<FakeRdmaTransport>();
            transport      = transport_sp.get();
            transport->log = &log;
        }
        std::vector<std::unique_ptr<MMReceiptReader>> readers;
        if (validated_config.has_value()) {
            readers.push_back(std::make_unique<MMRdmaReader>(transport_sp, *validated_config));
        } else {
            readers.push_back(std::make_unique<MMRdmaReader>(transport_sp));
        }
        under_test = std::make_unique<MMRemoteOutputTransport>(
            std::move(readers), std::move(terminal_up), std::move(control_up));
    }

    ErrorResult<MultimodalOutput> fetch(const std::string& endpoint) {
        MultimodalInputsPB request_pb;
        request_pb.add_multimodal_inputs();
        return under_test->fetch(endpoint, request_pb);
    }
};

}  // namespace

TEST(MMRemoteOutputTransportTest, mixedExplicitAndDefaultTimeoutKeepsDefaultBudget) {
    MultimodalInputsPB request;
    request.add_multimodal_inputs()->mutable_mm_preprocess_config()->set_mm_timeout_ms(2000);
    request.add_multimodal_inputs()->mutable_mm_preprocess_config()->set_mm_timeout_ms(-1);

    EXPECT_EQ(resolveRpcTimeoutMs(request), kDefaultVitRpcTimeoutMs);
}

TEST(MMRemoteOutputTransportTest, rdmaReceiptIsReadAndSlotsAreReleasedOnce) {
    Harness h;
    h.control->responses = {rdmaReceipt({"h0", "h1"}, /*chunk_rows=*/2, /*split_size=*/{2, 2})};

    auto result = h.fetch(uniqueEndpoint("rdma-hit"));

    ASSERT_TRUE(result.ok());
    EXPECT_EQ(h.transport->reads, 1u);
    // One release RPC carrying every handle, not one per slot.
    ASSERT_EQ(h.control->released.size(), 1u);
    EXPECT_EQ(h.control->released[0], std::vector<std::string>({"h0", "h1"}));
    EXPECT_EQ(result.value().mm_features.size(), 2u);
    EXPECT_TRUE(h.control->advertised_rdma[0]);
}

TEST(MMRemoteOutputTransportTest, invalidDescriptorsAreRejectedBeforeProviderRead) {
    using MutateReceipt = std::function<void(MultimodalOutputPB*)>;
    const std::vector<std::pair<std::string, MutateReceipt>> cases{
        {"zero address",
         [](auto* receipt) { receipt->mutable_output_rdma_slots(0)->mutable_rdma_descriptor()->set_remote_addr(0); }},
        {"tensor outside payload",
         [](auto* receipt) {
             receipt->mutable_output_rdma_slots(0)->mutable_rdma_descriptor()->mutable_tensors(0)->set_offset(256);
         }},
        {"overlapping tensors",
         [](auto* receipt) {
             auto* slot   = receipt->mutable_output_rdma_slots(0);
             auto* tensor = slot->mutable_rdma_descriptor()->add_tensors();
             tensor->add_shape(1);
             tensor->add_shape(4);
             tensor->set_data_type(::RDMA_TENSOR_FLOAT32);
             tensor->set_offset(0);
             tensor->set_nbytes(16);
             slot->add_roles(MMRdmaSlotPB::EMBEDDING);
         }},
        {"oversized payload",
         [](auto* receipt) {
             receipt->mutable_output_rdma_slots(0)->mutable_rdma_descriptor()->set_payload_bytes(65);
         }},
        {"duplicate NIC key",
         [](auto* receipt) {
             auto* key = receipt->mutable_output_rdma_slots(0)->mutable_rdma_descriptor()->add_nic_keys();
             key->set_nic_id(0);
             key->set_rkey(2);
         }},
        {"invalid dtype",
         [](auto* receipt) {
             receipt->mutable_output_rdma_slots(0)->mutable_rdma_descriptor()->mutable_tensors(0)->set_data_type(
                 static_cast<::TensorDataTypePB>(99));
         }},
    };

    RdmaConfig config;
    config.max_slot_bytes    = 64;
    config.max_receipt_bytes = 128;
    for (const auto& [name, mutate] : cases) {
        SCOPED_TRACE(name);
        Harness h(/*with_transport=*/true, config);
        auto    invalid = rdmaReceipt({"lease"}, /*chunk_rows=*/1, /*split_size=*/{1});
        mutate(&invalid);
        h.control->responses = {std::move(invalid)};

        auto result = h.fetch(uniqueEndpoint("invalid-descriptor"));

        ASSERT_FALSE(result.ok());
        EXPECT_EQ(h.control->requests, 1u);
        EXPECT_EQ(h.transport->reads, 0u);
        EXPECT_EQ(h.terminal->consumed, 0u);
        ASSERT_EQ(h.control->released.size(), 1u);
        EXPECT_EQ(h.control->released[0], std::vector<std::string>({"lease"}));
    }
}

TEST(MMRemoteOutputTransportTest, readerLockWaitHonorsDeadlineAndReleasesLeaseAsync) {
    auto transport        = std::make_shared<FakeRdmaTransport>();
    transport->block_read = true;
    MMRdmaReader      reader(transport);
    FakeControlClient control;
    const std::string endpoint        = uniqueEndpoint("reader-lock-deadline");
    auto              first_receipt   = rdmaReceipt({"first"}, /*chunk_rows=*/1, /*split_size=*/{1});
    auto              second_receipt  = rdmaReceipt({"second"}, /*chunk_rows=*/1, /*split_size=*/{1});
    bool              first_succeeded = false;

    std::thread first([&] {
        DeadlineBudget  budget(1000);
        DeliveryContext context{endpoint, budget, control};
        first_succeeded = reader.consume(first_receipt, context).succeeded();
    });
    const bool  read_entered = transport->waitUntilReadEntered(std::chrono::milliseconds(500));
    if (!read_entered) {
        transport->unblockRead();
        first.join();
    }
    ASSERT_TRUE(read_entered);

    DeadlineBudget  short_budget(20);
    DeliveryContext short_context{endpoint, short_budget, control};
    const auto      begin         = std::chrono::steady_clock::now();
    auto            second_result = reader.consume(second_receipt, short_context);
    const auto      elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begin);
    const auto reads_before_unblock    = transport->reads;
    const auto released_before_unblock = control.released;

    transport->unblockRead();
    first.join();

    EXPECT_FALSE(second_result.succeeded());
    EXPECT_EQ(second_result.error().code(), ErrorCode::MM_PROCESS_ERROR);
    EXPECT_LT(elapsed.count(), 500);
    EXPECT_EQ(reads_before_unblock, 1u);
    ASSERT_EQ(released_before_unblock.size(), 1u);
    EXPECT_EQ(released_before_unblock[0], std::vector<std::string>({"second"}));
    EXPECT_TRUE(first_succeeded);
}

TEST(MMRemoteOutputTransportTest, readFailureReturnsErrorWithoutAnotherVitRequest) {
    Harness h;
    h.control->responses = {rdmaReceipt({"h0"}, 2, {2})};
    h.transport->read_ok = false;

    auto result = h.fetch(uniqueEndpoint("read-error"));

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), ErrorCode::MM_PROCESS_ERROR);
    EXPECT_EQ(h.control->requests, 1u);
    ASSERT_EQ(h.control->advertised_rdma.size(), 1u);
    EXPECT_TRUE(h.control->advertised_rdma[0]);
    EXPECT_EQ(h.terminal->consumed, 0u);
    ASSERT_EQ(h.control->released.size(), 1u);
    EXPECT_EQ(h.control->released[0], std::vector<std::string>({"h0"}));
    const std::vector<std::string> expected{"request", "read", "release"};
    EXPECT_EQ(h.log, expected);
}

TEST(MMRemoteOutputTransportTest, inlineReceiptIsRejectedWhenRdmaWasAdvertised) {
    Harness h;
    h.control->responses = {inlineReceipt(2)};

    auto result = h.fetch(uniqueEndpoint("inline-in-rdma-mode"));

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), ErrorCode::MM_PROCESS_ERROR);
    EXPECT_EQ(h.control->requests, 1u);
    EXPECT_EQ(h.terminal->consumed, 0u);
}

TEST(MMRemoteOutputTransportTest, receiptForANeverAdvertisedPlaneIsAProtocolErrorNotADegrade) {
    // No transport linked, so nothing was advertised -- yet the encoder answered with descriptors
    // (version skew, or an encoder bug). Degrading here would be silent corruption: an RDMA
    // receipt has EMPTY inline tensor fields, so the terminal would decode it into a valid-looking
    // but wrong MultimodalOutput. It must fail loudly, and must not spend another ViT forward.
    Harness h(/*with_transport=*/false);
    h.control->responses = {rdmaReceipt({"h0"}, 2, {2})};

    auto result = h.fetch(uniqueEndpoint("never-advertised"));

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(h.control->requests, 1u);
    EXPECT_EQ(h.terminal->consumed, 0u);
    // The slots are real even though the receipt is illegal, so they go back over the control
    // plane instead of waiting out the encoder's 60s GC.
    ASSERT_EQ(h.control->released.size(), 1u);
    EXPECT_EQ(h.control->released[0], std::vector<std::string>({"h0"}));
}

// The real terminal, not the fake: a malformed inline response must come back as an error rather
// than tripping an RTP_LLM_CHECK, which throws. This is
// the same reasoning the RDMA manifest path already had; the inline path used to lack it.
TEST(MMRemoteOutputTransportTest, realInlineTerminalDecodesAndRejectsInconsistentResponses) {
    auto              terminal = createGrpcInlineReceiptReader();
    DeadlineBudget    budget(kDefaultVitRpcTimeoutMs);
    FakeControlClient control;
    const std::string endpoint = uniqueEndpoint("inline-real");
    DeliveryContext   context{endpoint, budget, control};

    {  // split_size agrees with the embedding: decoded and split per image
        MultimodalOutputPB receipt;
        receipt.add_split_size(2);
        receipt.add_split_size(3);
        TensorPbConvert::torchToPb(receipt.mutable_multimodal_embedding(), rows(5));

        auto result = terminal->consumeTerminal(receipt, context);
        ASSERT_TRUE(result.ok());
        ASSERT_EQ(result.value().mm_features.size(), 2u);
        EXPECT_EQ(result.value().mm_features[0].size(0), 2);
        EXPECT_EQ(result.value().mm_features[1].size(0), 3);
    }
    {  // split_size sums to 4 but only 5 rows arrived -> error, not a CHECK abort
        MultimodalOutputPB receipt;
        receipt.add_split_size(4);
        TensorPbConvert::torchToPb(receipt.mutable_multimodal_embedding(), rows(5));

        EXPECT_FALSE(terminal->consumeTerminal(receipt, context).ok());
    }
    {  // an RDMA receipt reaching the terminal has EMPTY inline fields: must not decode to garbage
        EXPECT_FALSE(terminal->consumeTerminal(rdmaReceipt({"h0"}, 2, {2}), context).ok());
    }
}

TEST(MMRemoteOutputTransportTest, strictRdmaRejectsInlineAndReleasesMalformedMixedReceipt) {
    Harness inline_client(/*with_transport=*/false);
    inline_client.control->responses = {inlineReceipt(2)};
    EXPECT_TRUE(inline_client.fetch(uniqueEndpoint("inline-without-rdma")).ok());
    EXPECT_EQ(inline_client.terminal->consumed, 1u);

    Harness strict_client;
    auto    mixed = inlineReceipt(2);
    TensorPbConvert::torchToPb(mixed.mutable_multimodal_embedding(), rows(2));
    mixed.add_output_rdma_slots()->mutable_rdma_descriptor()->set_lease_id("unread-slot");
    strict_client.control->responses = {inlineReceipt(2), mixed};
    EXPECT_FALSE(strict_client.fetch(uniqueEndpoint("strict-inline")).ok());
    EXPECT_TRUE(strict_client.control->released.empty());
    EXPECT_FALSE(strict_client.fetch(uniqueEndpoint("strict-malformed-mixed")).ok());
    EXPECT_EQ(strict_client.terminal->consumed, 0u);
    EXPECT_EQ(strict_client.transport->reads, 0u);
    ASSERT_EQ(strict_client.control->released.size(), 1u);
    EXPECT_EQ(strict_client.control->released.front(), std::vector<std::string>({"unread-slot"}));
}

TEST(MMRemoteOutputTransportTest, grpcControlPreservesWorkerErrorsAndTransportFallbacks) {
    auto app_error = [](int64_t code, const std::string& message) {
        ErrorDetailsPB details;
        details.set_error_code(code);
        details.set_error_message(message);
        return details.SerializeAsString();
    };
    const auto future_code = static_cast<ErrorCode>(98765);
    struct ErrorCase {
        grpc::Status status;
        ErrorCode    code;
        std::string  message;
    };
    const std::vector<ErrorCase> cases = {
        {{grpc::StatusCode::RESOURCE_EXHAUSTED,
          "[MM_PROCESS_ERROR] busy",
          app_error(static_cast<int>(ErrorCode::CONCURRENCY_LIMIT_ERROR), "queue full")},
         ErrorCode::CONCURRENCY_LIMIT_ERROR,
         "queue full"},
        {{grpc::StatusCode::DEADLINE_EXCEEDED,
          "scheduler timeout",
          app_error(static_cast<int>(ErrorCode::GENERATE_TIMEOUT), "expired")},
         ErrorCode::GENERATE_TIMEOUT,
         "expired"},
        {{grpc::StatusCode::CANCELLED, "legacy cancelled", app_error(499, "caller cancelled")},
         ErrorCode::CANCELLED,
         "caller cancelled"},
        {{grpc::StatusCode::INTERNAL, "fallback", app_error(98765, "")}, future_code, "fallback"},
        {{grpc::StatusCode::INVALID_ARGUMENT, "[MM_WRONG_FORMAT_ERROR] bad input", "malformed"},
         ErrorCode::MM_WRONG_FORMAT_ERROR,
         "bad input"},
        {{grpc::StatusCode::RESOURCE_EXHAUSTED, "busy"}, ErrorCode::CONCURRENCY_LIMIT_ERROR, "busy"},
        {{grpc::StatusCode::UNAVAILABLE, "offline"}, ErrorCode::MM_REMOTE_RPC_FAILED, "offline"},
        {{grpc::StatusCode::DEADLINE_EXCEEDED, "connection wait"}, ErrorCode::MM_REMOTE_RPC_FAILED, "connection wait"},
    };

    class ErrorWorker: public MultimodalRpcService::Service {
    public:
        explicit ErrorWorker(const std::vector<ErrorCase>& cases): cases_(cases) {}

        grpc::Status RemoteMultimodalEmbedding(grpc::ServerContext*,
                                               const MultimodalInputsPB* request,
                                               MultimodalOutputPB*) override {
            return cases_.at(request->request_id()).status;
        }

    private:
        const std::vector<ErrorCase>& cases_;
    };
    ErrorWorker         worker(cases);
    grpc::ServerBuilder server_builder;
    int                 port = 0;
    server_builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    server_builder.RegisterService(&worker);
    auto server = server_builder.BuildAndStart();
    ASSERT_NE(server, nullptr);
    const std::string endpoint = "127.0.0.1:" + std::to_string(port);
    auto              control  = createGrpcMMControlClient(std::make_shared<MMTransportMetrics>(nullptr), 5000);

    MultimodalInputsPB request;
    for (size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(i);
        request.set_request_id(i);
        DeadlineBudget budget(5000);
        auto           result = control->request(endpoint, request, budget);
        ASSERT_FALSE(result.ok());
        EXPECT_EQ(result.status().code(), cases[i].code);
        EXPECT_EQ(result.status().ToString(), cases[i].message);
    }
    DeadlineBudget expired(0);
    EXPECT_EQ(control->request(endpoint, request, expired).status().code(), ErrorCode::GENERATE_TIMEOUT);
}

TEST(MMRemoteOutputTransportTest, expiredGrpcBudgetReturnsTimeoutBeforeConnecting) {
    auto metrics = std::make_shared<MMTransportMetrics>(nullptr);
    auto client  = createGrpcMMControlClient(metrics, 1000);
    for (const int64_t timeout_ms : {0, -1}) {
        DeadlineBudget     budget(timeout_ms);
        MultimodalInputsPB request;
        auto               result = client->request("127.0.0.1:1", request, budget);
        ASSERT_FALSE(result.ok());
        EXPECT_EQ(result.status().code(), ErrorCode::GENERATE_TIMEOUT);
        EXPECT_EQ(result.status().ToString(), "vit rpc budget exhausted before the call");
    }
}

TEST(MMRemoteOutputTransportTest, typedRequestBudgetDoesNotExtendConfiguredRpcBudget) {
    MultimodalInputsPB request;
    request.set_timeout_ms(8000);
    EXPECT_EQ(resolveRpcTimeoutMs(request, 5000), 5000);
    EXPECT_EQ(resolveRpcTimeoutMs(request, 10000), 8000);
}

class MMGrpcTraceTest: public ::testing::Test {
protected:
    class Service: public MultimodalRpcService::Service {
    public:
        std::atomic<int>      claims{0};
        std::atomic<int>      releases{0};
        std::mutex            release_mutex;
        std::set<std::string> acknowledged;
        grpc::Status          ClaimRdmaLease(grpc::ServerContext*, const ReleaseLeasePB* request, EmptyPB*) override {
            ++claims;
            return request->lease_id_size() == 1 && request->lease_id(0) == "offered" ?
                                grpc::Status::OK :
                                grpc::Status(grpc::StatusCode::NOT_FOUND, "expired offer");
        }
        grpc::Status ReleaseRdmaLease(grpc::ServerContext*, const ReleaseLeasePB* request, EmptyPB*) override {
            if (++releases == 1) {
                return grpc::Status(grpc::StatusCode::UNAVAILABLE, "retry release");
            }
            std::lock_guard<std::mutex> lock(release_mutex);
            acknowledged.insert(request->lease_id().begin(), request->lease_id().end());
            return grpc::Status::OK;
        }
        grpc::Status RemoteMultimodalEmbedding(grpc::ServerContext*      context,
                                               const MultimodalInputsPB* request,
                                               MultimodalOutputPB*       receipt) override {
            if (request->support_rdma() && context->client_metadata().count("x-rtp-rdma-claim")) {
                receipt->set_rdma_claim_required(true);
                auto* slot = receipt->add_output_rdma_slots()->mutable_rdma_descriptor();
                slot->set_lease_id(request->request_id() == 1 ? "offered" : "expired");
            }
            grpc::Status                   status = request->request_id() == 43 ?
                                                        grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "private error") :
                                                        grpc::Status::OK;
            telemetry::GrpcStatusSpanGuard guard(telemetry::startRpcServerSpan("test_vit_worker", context), &status);
            return status;
        }
    } service_;
    std::shared_ptr<opentelemetry::exporter::memory::InMemorySpanData> data_;
    std::unique_ptr<grpc::Server>                                      server_;
    int                                                                port_ = 0;

    void SetUp() override {
        telemetry::TelemetryRuntime::shutdown(5000);
        auto exporter = opentelemetry::exporter::memory::InMemorySpanExporterFactory::Create(data_);
        telemetry::TelemetryConfig config;
        config.enabled = true;
        config.role    = "test";
        ASSERT_TRUE(telemetry::TelemetryRuntime::initWithExporter(std::move(exporter), config));
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port_);
        builder.RegisterService(&service_);
        server_ = builder.BuildAndStart();
        ASSERT_NE(server_, nullptr);
    }

    void TearDown() override {
        if (server_) {
            server_->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(3));
        }
        telemetry::TelemetryRuntime::shutdown(5000);
    }
};

TEST_F(MMGrpcTraceTest, ClaimBeforeReadAndRetryFailedReleaseIndependentlyOfRequestBudget) {
    {
        auto               client   = createGrpcMMControlClient(std::make_shared<MMTransportMetrics>(nullptr), 1000);
        const auto         endpoint = "127.0.0.1:" + std::to_string(port_);
        MultimodalInputsPB request;
        request.set_support_rdma(true);
        DeadlineBudget budget(3000);
        request.set_request_id(1);
        EXPECT_TRUE(client->request(endpoint, request, budget).ok());
        DeadlineBudget expired(0);
        client->release(endpoint, {"offered"}, expired);
        request.set_request_id(2);
        EXPECT_FALSE(client->request(endpoint, request, budget).ok());
    }
    EXPECT_EQ(service_.claims.load(), 2);
    EXPECT_GE(service_.releases.load(), 2);
    std::lock_guard<std::mutex> lock(service_.release_mutex);
    EXPECT_EQ(service_.acknowledged, (std::set<std::string>{"expired", "offered"}));
}

TEST_F(MMGrpcTraceTest, ScopedVitParentCrossesRealTransportAndPreservesFailures) {
    namespace trace = opentelemetry::trace;
    auto client     = createGrpcMMControlClient(std::make_shared<MMTransportMetrics>(nullptr), 1000);
    auto parent     = telemetry::TelemetryRuntime::tracer()->StartSpan("rtp_llm.vit");
    {
        trace::Scope scope(parent);
        for (int id : {42, 43}) {
            MultimodalInputsPB request;
            request.set_request_id(id);
            DeadlineBudget budget(3000);
            auto           result = client->request("127.0.0.1:" + std::to_string(port_), request, budget);
            EXPECT_EQ(result.ok(), id == 42);
            if (!result.ok()) {
                EXPECT_EQ(result.status().code(), ErrorCode::CONCURRENCY_LIMIT_ERROR);
            }
        }
    }
    EXPECT_FALSE(trace::Tracer::GetCurrentSpan()->GetContext().IsValid());
    parent->End();
    ASSERT_TRUE(telemetry::TelemetryRuntime::shutdown(5000));
    auto spans = data_->GetSpans();
    ASSERT_EQ(spans.size(), 5u);
    int clients = 0;
    int errors  = 0;
    for (const auto& span : spans) {
        EXPECT_EQ(span->GetTraceId(), parent->GetContext().trace_id());
        if (span->GetStatus() == trace::StatusCode::kError) {
            ++errors;
        }
        if (span->GetSpanKind() == trace::SpanKind::kClient) {
            ++clients;
            EXPECT_EQ(span->GetParentSpanId(), parent->GetContext().span_id());
        }
        if (span->GetName() == "test_vit_worker") {
            bool found_parent = false;
            for (const auto& candidate : spans) {
                found_parent |= candidate->GetSpanKind() == trace::SpanKind::kClient
                                && candidate->GetSpanId() == span->GetParentSpanId();
            }
            EXPECT_TRUE(found_parent);
        }
    }
    EXPECT_EQ(clients, 2);
    EXPECT_EQ(errors, 2);
}
}  // namespace rtp_llm
