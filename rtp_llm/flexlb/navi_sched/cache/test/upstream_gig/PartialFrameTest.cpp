#include <chrono>
#include <thread>
#include "unittest/unittest.h"
#include "google/protobuf/wrappers.pb.h"
#include "aios/network/gig/multi_call/grpc/server/GrpcServerStreamHandler.h"
#include "aios/network/gig/multi_call/stream/GigServerStream.h"
#include "autil/Scope.h"
#include "autil/EnvUtil.h"
#include "kmonitor/client/KMonitorFactory.h"
#include "kmonitor/client/core/MetricsConfig.h"
#include "graph/Runtime.h"

namespace multi_call {
// Reuses the production gRPC decoder; only transport scheduling is disabled.
class CountingStream : public GigServerStream {
public:
    CountingStream() { setAsyncMode(false); }
    google::protobuf::Message *newReceiveMessage(google::protobuf::Arena *arena) const override {
        return google::protobuf::Arena::CreateMessage<google::protobuf::BytesValue>(arena);
    }
    bool receive(const GigStreamMessage &) override {
        ++received; return true;
    }
    void receiveCancel(const GigStreamMessage &, MultiCallErrorCode) override { ++cancelled; }
    size_t received = 0, cancelled = 0;
};
class DecoderHandler : public GigStreamHandlerBase {
public:
    explicit DecoderHandler(const std::shared_ptr<CountingStream> &stream)
        : GigStreamHandlerBase(0, stream) { _streamRpc = true; _asyncIo = false; }
    bool init() override { return true; }
    void initCallback(bool) override {}
    GigStreamClosureBase *doSend(bool, grpc::ByteBuffer *, GigStreamClosureBase *, bool &) override { return nullptr; }
    GigStreamClosureBase *receiveNext() override { return nullptr; }
    bool ignoreReceiveError() override { return false; }
    GigStreamClosureBase *finish() override { return nullptr; }
    void clean() override {}
};
TEST(PartialFrameTest, TruncatedByteBufferNeverDeliversAnOperation) {
    using navi_sched::cache::OperationData;
    OperationData operation;
    operation.bytes.assign(65536, 'x');
    google::protobuf::BytesValue envelope;
    envelope.set_value(operation.encode());
    auto stream = std::make_shared<CountingStream>();
    auto positive = std::make_shared<DecoderHandler>(stream);
    std::unique_ptr<grpc::ByteBuffer> complete(new grpc::ByteBuffer());
    positive->serializeSendMessage(positive->createSendBufferMessage(false, false, &envelope), complete.get());
    std::vector<grpc::Slice> slices;
    ASSERT_TRUE(complete->Dump(&slices).ok());
    std::string wire;
    for (const auto &slice : slices) { wire.append(reinterpret_cast<const char *>(slice.begin()), slice.size()); }
    ASSERT_GT(wire.size(), 65536);
    positive->_receiveBuffer = *complete;
    positive->receiveCallback(true);
    ASSERT_EQ(1, stream->received);
    positive->notifyFinish();
    EXPECT_EQ(0, stream->cancelled);
    for (size_t size : {size_t(0), size_t(1), size_t(4), wire.size()/2, wire.size()-1}) {
        auto rejected = std::make_shared<CountingStream>();
        auto handler = std::make_shared<DecoderHandler>(rejected);
        grpc::Slice fragment(wire.data(), size);
        handler->_receiveBuffer = grpc::ByteBuffer(&fragment, 1);
        handler->receiveCallback(true);
        EXPECT_EQ(0, rejected->received) << size;
        EXPECT_TRUE(handler->_streamState.hasError()) << size;
        handler->notifyFinish();
        EXPECT_EQ(1, rejected->cancelled) << size;
        handler->notifyFinish();
        EXPECT_EQ(1, rejected->cancelled);
    }
    auto interrupted = std::make_shared<CountingStream>();
    auto handler = std::make_shared<DecoderHandler>(interrupted);
    grpc::Slice fragment(wire.data(), wire.size()/2);
    handler->_receiveBuffer = grpc::ByteBuffer(&fragment, 1);
    handler->receiveCallback(false); // Actual gRPC Read failure callback.
    EXPECT_EQ(0, interrupted->received);
    handler->notifyFinish();
    EXPECT_EQ(1, interrupted->cancelled);
}
} // namespace multi_call

namespace navi_sched { namespace cache {
TEST(PartialFrameTest, ClosingRealNaviStreamReleasesQuotaAndPreservesCommittedPrefix) {
    kmonitor::KMonitorFactory::Shutdown();
    kmonitor::MetricsConfig metricsConfig;
    metricsConfig.set_tenant_name("default"); metricsConfig.set_service_name("partial_frame_test");
    metricsConfig.set_sink_address("127.0.0.1:4141"); metricsConfig.set_manually_mode(true); metricsConfig.set_inited(true);
    ASSERT_TRUE(kmonitor::KMonitorFactory::Init(metricsConfig)); kmonitor::KMonitorFactory::Start();
    autil::ScopeGuard metricsStop([] { kmonitor::KMonitorFactory::Shutdown(); });
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    autil::EnvGuard service("NAVI_SCHED_CACHE_KMON_SERVICE", "partial_frame_test");
    const std::string serverConfig = R"({"version":0,"config_path":".","engine_config":{"disable_perf":true,"disable_symbol_table":true},"biz_config":{"partial_server":{"part_count":1,"part_ids":[0],"kernel_list":["navi_sched.cache.stream_k"],"resource_list":["navi_sched.cache.store_r"],"resource_config":[{"name":"navi_sched.cache.store_r","config":{"container_bytes":1048576,"execution_reserve_bytes":4096,"ttl_us":60000000}}]}},"resource_config":[{"name":"navi.buildin.gig_client","config":{"init_config":{"subscribe_config":{"local":[]}}}}]})";
    const std::string clientConfig = R"({"version":0,"config_path":".","engine_config":{"disable_perf":true,"disable_symbol_table":true},"biz_config":{"navi_sched.cache.client":{"part_count":1,"part_ids":[0],"kernel_list":["navi_sched.cache.channel_manager_k","navi_sched.cache.channel_dispatch_k","navi_sched.cache.channel_source_k","navi_sched.cache.channel_sink_k"]}},"resource_config":[{"name":"navi.buildin.gig_client","config":{"init_config":{"subscribe_config":{"local":[]}}}}]})";
    Runtime server, writer, reader;
    server.start("partial_server", "partial_server", serverConfig, 0);
    writer.start("partial_writer", "navi_sched.cache.client", clientConfig, 0);
    reader.start("partial_reader", "navi_sched.cache.client", clientConfig, 0);
    autil::ScopeGuard stop([&] { writer.stop(); reader.stop(); server.stop(); });
    Node node{"127.0.0.1", server.port(), "partial_server"};
    const auto call = [&](Runtime &runtime, const std::shared_ptr<OperationData> &op) {
        auto result = runtime.call({node}, {op}, 5000);
        if (result.size() != 1 || !result[0]) {
            std::string detail = "missing test reply action=" + std::to_string(static_cast<uint32_t>(op->action));
            for (const auto &stat : runtime.connectionStats()) { detail += " " + stat.first + "=" + std::to_string(stat.second); }
            throw std::runtime_error(detail);
        }
        return result[0];
    };
    auto chunk = std::make_shared<OperationData>();
    chunk->keyHash = sha256("partial-frame-isolated-key"); chunk->generation = "generation";
    chunk->chunk.keyHash = chunk->keyHash; chunk->chunk.generation = chunk->generation;
    chunk->chunk.attemptId = "attempt"; chunk->chunk.previousHash = prefixRoot(chunk->keyHash, chunk->generation);
    chunk->bytes.assign(4096, 'p'); chunk->chunk.length = chunk->bytes.size();
    chunk->chunk.contentHash = sha256(chunk->bytes); chunk->chunk.chainHash = chunk->chunk.calculateHash();
    chunk->recordId = chunk->chunk.chainHash;
    chunk->action = Action::RESERVE; ASSERT_EQ(0, call(writer, chunk)->status);
    chunk->action = Action::PUT; ASSERT_EQ(0, call(writer, chunk)->status);
    // CAPACITY is a push-only control event consumed by ChannelR. A normal
    // LIST reply carries the same fresh availableBytes without changing storage.
    auto capacity = std::make_shared<OperationData>(); capacity->action = Action::LIST;
    capacity->keyHash = sha256("isolated-capacity-observation");
    const auto before = call(reader, capacity)->availableBytes;
    auto pending = OperationData::decode(chunk->encode());
    pending->bytes.clear(); pending->chunk.index = 1; pending->chunk.offset = 4096;
    pending->chunk.previousHash = chunk->chunk.chainHash; pending->chunk.length = 65536;
    pending->chunk.contentHash = sha256(std::string(65536, 'q'));
    pending->chunk.chainHash = pending->chunk.calculateHash(); pending->recordId = pending->chunk.chainHash;
    pending->action = Action::RESERVE; ASSERT_EQ(0, call(writer, pending)->status);
    EXPECT_LT(call(reader, capacity)->availableBytes, before - 60000);
    writer.stop(); // Cancels the real remote graph; no direct StoreR/session calls.
    int64_t after = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    do {
        after = call(reader, capacity)->availableBytes;
        if (after >= before) { break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (std::chrono::steady_clock::now() < deadline);
    EXPECT_EQ(before, after) << "quota must release before its 30-second expiry";
    pending->action = Action::GET; EXPECT_NE(0, call(reader, pending)->status);
    pending->action = Action::LIST; auto listed = call(reader, pending);
    ASSERT_EQ(1, listed->chunks.size()); EXPECT_EQ(chunk->chunk.chainHash, listed->chunks[0].chainHash);
    chunk->action = Action::GET; const auto recovered = call(reader, chunk);
    ASSERT_EQ(0, recovered->status); EXPECT_EQ(std::string(4096, 'p'), recovered->bytes);
    EXPECT_EQ(chunk->chunk.contentHash, sha256(recovered->bytes));
}
}} // namespace navi_sched::cache
