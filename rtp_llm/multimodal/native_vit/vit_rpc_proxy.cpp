#include "model_rpc_service.pb.h"

#include <grpcpp/grpcpp.h>
#include <grpcpp/impl/proto_utils.h>
#include <grpcpp/generic/callback_generic_service.h>
#include <grpcpp/generic/generic_stub.h>
#include <grpcpp/support/byte_buffer.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <csignal>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::system_clock;
using namespace std::chrono_literals;

constexpr int message_limit = 1024 * 1024 * 1024;
constexpr char worker_status[] = "/MultimodalRpcService/GetWorkerStatus";
constexpr std::array<std::string_view, 7> methods{
    worker_status,
    "/MultimodalRpcService/GetCacheStatus",
    "/MultimodalRpcService/RemoteMultimodalEmbedding",
    "/MultimodalRpcService/ReleaseRdmaLease",
    "/MultimodalRpcService/GetMultimodalHashes",
    "/MultimodalRpcService/AsyncSubmitEmbedding",
    "/MultimodalRpcService/WaitGreenNetVerdict",
};

template <typename Metadata, typename Append>
void forward_metadata(const Metadata& metadata, Append append) {
    for (const auto& [key, value] : metadata) {
        std::string_view name(key.data(), key.size());
        // The downstream channel provides transport-level metadata. gRPC
        // forwards status and rich error details via its Status object.
        if (name.substr(0, 5) == "grpc-" || name.empty() || name[0] == ':') {
            continue;
        }
        append(std::string(name), std::string(value.data(), value.size()));
    }
}

struct Backend {
    explicit Backend(std::string target)
        : address(std::move(target)), channel(create_channel(address)), stub(channel), status(channel) {}

    static std::shared_ptr<grpc::Channel> create_channel(const std::string& address) {
        grpc::ChannelArguments settings;
        settings.SetMaxSendMessageSize(message_limit);
        settings.SetMaxReceiveMessageSize(message_limit);
        return grpc::CreateCustomChannel(address, grpc::InsecureChannelCredentials(), settings);
    }

    std::string address;
    const std::shared_ptr<grpc::Channel> channel;
    grpc::GenericStub stub;
    grpc::TemplatedGenericStub<StatusVersionPB, WorkerStatusPB> status;
    // Accessed under the pool mutex. A value is the latest successful probe.
    std::optional<grpc::ByteBuffer> healthy_status;
    std::atomic<uint64_t> active{0}, forwarded{0}, embeddings{0}, errors{0};
};

struct Route {
    Backend* backend = nullptr;
    std::optional<grpc::ByteBuffer> local_reply;
};

class ForwardCall final : public grpc::ServerGenericBidiReactor {
public:
    ForwardCall(grpc::GenericCallbackServerContext* server, Route route)
        : server_(server), backend_(route.backend), local_reply_(std::move(route.local_reply)) {
        const std::string& method = server_->method();
        if (std::find(methods.begin(), methods.end(), method) == methods.end()) {
            Finish(grpc::Status(grpc::StatusCode::UNIMPLEMENTED, "unknown ViT RPC"));
            return;
        }
        if (!backend_ && !local_reply_) {
            Finish(grpc::Status(grpc::StatusCode::UNAVAILABLE, "insufficient healthy ViT workers"));
            return;
        }
        StartRead(&request_);
    }

    void OnReadDone(bool ok) override {
        if (!ok) {
            Finish(grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "missing unary ViT RPC message"));
            return;
        }
        if (local_reply_) {
            StartWriteAndFinish(&*local_reply_, grpc::WriteOptions{}, grpc::Status::OK);
            return;
        }
        client_.set_deadline(server_->deadline());
        forward_metadata(server_->client_metadata(), [this](auto key, auto value) {
            client_.AddMetadata(key, value);
        });
        ++backend_->forwarded;
        if (server_->method() == "/MultimodalRpcService/RemoteMultimodalEmbedding") ++backend_->embeddings;
        backend_->stub.UnaryCall(&client_, server_->method(), grpc::StubOptions{}, &request_, &reply_,
                          [this](grpc::Status status) { on_reply(std::move(status)); });
    }

    void OnCancel() override { client_.TryCancel(); }
    void OnDone() override {
        if (backend_) --backend_->active;
        delete this;
    }

private:
    void on_reply(grpc::Status status) {
        forward_metadata(client_.GetServerInitialMetadata(), [this](auto key, auto value) {
            server_->AddInitialMetadata(key, value);
        });
        forward_metadata(client_.GetServerTrailingMetadata(), [this](auto key, auto value) {
            server_->AddTrailingMetadata(key, value);
        });
        if (status.ok()) {
            StartWriteAndFinish(&reply_, grpc::WriteOptions{}, std::move(status));
        } else {
            ++backend_->errors;
            Finish(std::move(status));
        }
    }

    grpc::GenericCallbackServerContext* server_;
    Backend* backend_;
    std::optional<grpc::ByteBuffer> local_reply_;
    grpc::ClientContext client_;
    grpc::ByteBuffer request_, reply_;
};

class VitProxy final : public grpc::CallbackGenericService {
public:
    VitProxy(char** first, char** last, size_t minimum, bool least_connections)
        : minimum_(minimum), least_connections_(least_connections) {
        for (; first != last; ++first) workers_.push_back(std::make_unique<Backend>(*first));
    }

    void start() {
        for (auto& worker : workers_) probes_.emplace_back(&VitProxy::probe_loop, this, std::ref(*worker));
    }

    ~VitProxy() override {
        {
            std::lock_guard lock(mutex_);
            stopped_ = true;
        }
        wake_.notify_all();
        for (auto& probe : probes_) probe.join();
        for (const auto& worker : workers_)
            std::cerr << worker->address << " forwarded=" << worker->forwarded << " embeddings=" << worker->embeddings
                      << " errors=" << worker->errors << '\n';
    }

    grpc::ServerGenericBidiReactor* CreateReactor(grpc::GenericCallbackServerContext* context) override {
        const auto& method = context->method();
        const bool cache = method == "/MultimodalRpcService/GetCacheStatus";
        const bool status = method == worker_status || cache;
        return new ForwardCall(context, select(status, cache));
    }

private:
    Route select(bool status, bool cache) {
        std::lock_guard lock(mutex_);
        size_t healthy = 0;
        size_t best = workers_.size();
        for (size_t i = 0; i < workers_.size(); ++i) {
            size_t index = (cursor_ + i) % workers_.size();
            const auto& worker = workers_[index];
            if (!worker->healthy_status) continue;
            ++healthy;
            if (best == workers_.size() || (least_connections_ && worker->active < workers_[best]->active))
                best = index;
        }
        if (!healthy || (status && healthy < minimum_)) return {};
        if (status && workers_.size() > 1) {
            // Report the same snapshot used to compute quorum. A second RPC
            // to a just-stalled worker can otherwise time out a healthy zone.
            if (!cache) return {nullptr, workers_[best]->healthy_status};
            // A worker-local cache directory cannot represent the whole zone.
            grpc::Slice empty("", 0);
            return {nullptr, grpc::ByteBuffer(&empty, 1)};
        }
        if (!status) cursor_ = (best + 1) % workers_.size();
        ++workers_[best]->active;
        return {workers_[best].get(), std::nullopt};
    }

    void probe_loop(Backend& worker) {
        std::unique_lock lock(mutex_);
        while (!stopped_) {
            lock.unlock();
            grpc::ClientContext context;
            context.set_deadline(Clock::now() + 1s);
            grpc::CompletionQueue completion;
            StatusVersionPB request;
            WorkerStatusPB reply;
            grpc::Status status;
            auto rpc = worker.status.PrepareUnaryCall(&context, worker_status, request, &completion);
            rpc->StartCall();
            int finished = 0;
            rpc->Finish(&reply, &status, &finished);
            void* tag = nullptr;
            bool ok = false;
            const bool healthy = completion.Next(&tag, &ok) && tag == &finished && ok && status.ok() && reply.alive();
            completion.Shutdown();
            while (completion.Next(&tag, &ok)) {}
            lock.lock();
            if (worker.healthy_status.has_value() != healthy)
                std::cerr << "ViT worker " << worker.address << (healthy ? " ready" : " unavailable") << '\n';
            if (healthy) {
                grpc::Slice message(reply.SerializeAsString());
                worker.healthy_status.emplace(&message, 1);
            } else {
                worker.healthy_status.reset();
            }
            wake_.wait_for(lock, 1s, [this] { return stopped_; });
        }
    }

    const size_t minimum_;
    const bool least_connections_;
    size_t cursor_ = 0;
    std::vector<std::unique_ptr<Backend>> workers_;
    std::vector<std::thread> probes_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stopped_ = false;
};
}  // namespace

int main(int argc, char** argv) {
    int first = 2;
    size_t minimum = 1;
    bool least_connections = false;
    if (argc > 4 && std::string_view(argv[2]) == "--pool") {
        const std::string_view count(argv[3]), strategy(argv[4]);
        auto parsed = std::from_chars(count.begin(), count.end(), minimum);
        if (parsed.ec != std::errc{} || parsed.ptr != count.end() || !minimum ||
            (strategy != "round_robin" && strategy != "least_connections")) return 2;
        least_connections = strategy == "least_connections";
        first = 5;
    }
    if (argc <= first || minimum > static_cast<size_t>(argc - first)) {
        std::cerr << "usage: vit_rpc_proxy LISTEN [--pool MIN_HEALTHY STRATEGY] WORKER...\n";
        return 2;
    }

    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    if (pthread_sigmask(SIG_BLOCK, &signals, nullptr) != 0) {
        std::cerr << "failed to configure shutdown signals\n";
        return 1;
    }
    VitProxy proxy(argv + first, argv + argc, minimum, least_connections);
    proxy.start();
    grpc::ServerBuilder builder;
    builder.SetMaxSendMessageSize(message_limit);
    builder.SetMaxReceiveMessageSize(message_limit);
    builder.AddChannelArgument("grpc.so_reuseport", 0);
    builder.AddListeningPort(argv[1], grpc::InsecureServerCredentials());
    builder.RegisterCallbackGenericService(&proxy);
    auto server = builder.BuildAndStart();
    if (!server) {
        std::cerr << "could not start ViT proxy\n";
        return 1;
    }
    std::cerr << "ViT proxy " << argv[1] << " workers=" << argc - first << '\n';
    int signal = 0;
    sigwait(&signals, &signal);
    server->Shutdown(Clock::now() + 5s);
    server->Wait();
}
