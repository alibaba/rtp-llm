#include <grpcpp/grpcpp.h>
#include <grpcpp/generic/callback_generic_service.h>
#include <grpcpp/generic/generic_stub.h>
#include <grpcpp/support/byte_buffer.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <csignal>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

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

class ForwardCall final : public grpc::ServerGenericBidiReactor {
public:
    ForwardCall(grpc::GenericCallbackServerContext* server, grpc::GenericStub& worker,
                bool healthy, std::atomic<uint64_t>& forwarded, std::atomic<uint64_t>& errors)
        : server_(server), worker_(worker), forwarded_(forwarded), errors_(errors) {
        std::string_view method(server_->method());
        if (std::find(methods.begin(), methods.end(), method) == methods.end()) {
            Finish(grpc::Status(grpc::StatusCode::UNIMPLEMENTED, "unknown ViT RPC"));
            return;
        }
        if (!healthy && method != worker_status) {
            Finish(grpc::Status(grpc::StatusCode::UNAVAILABLE, "ViT worker health check is not ready"));
            return;
        }
        StartRead(&request_);
    }

    void OnReadDone(bool ok) override {
        if (!ok) {
            Finish(grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "missing unary ViT RPC message"));
            return;
        }
        client_.set_deadline(server_->deadline());
        forward_metadata(server_->client_metadata(), [this](auto key, auto value) {
            client_.AddMetadata(key, value);
        });
        ++forwarded_;
        worker_.UnaryCall(&client_, server_->method(), grpc::StubOptions{}, &request_, &reply_,
                          [this](grpc::Status status) { on_reply(std::move(status)); });
    }

    void OnCancel() override { client_.TryCancel(); }
    void OnDone() override { delete this; }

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
            ++errors_;
            Finish(std::move(status));
        }
    }

    grpc::GenericCallbackServerContext* server_;
    grpc::GenericStub& worker_;
    std::atomic<uint64_t>& forwarded_;
    std::atomic<uint64_t>& errors_;
    grpc::ClientContext client_;
    grpc::ByteBuffer request_, reply_;
};

class VitProxy final : public grpc::CallbackGenericService {
public:
    explicit VitProxy(const std::string& worker_address)
        : worker_(create_channel(worker_address)), probe_(&VitProxy::probe_loop, this) {}

    ~VitProxy() override {
        {
            std::lock_guard lock(mutex_);
            stopped_ = true;
        }
        wake_.notify_all();
        probe_.join();
        std::cerr << "forwarded=" << forwarded_.load() << " worker_errors=" << errors_.load() << '\n';
    }

    grpc::ServerGenericBidiReactor* CreateReactor(grpc::GenericCallbackServerContext* context) override {
        return new ForwardCall(context, worker_, healthy_.load(), forwarded_, errors_);
    }

private:
    static std::shared_ptr<grpc::Channel> create_channel(const std::string& address) {
        grpc::ChannelArguments settings;
        settings.SetMaxSendMessageSize(message_limit);
        settings.SetMaxReceiveMessageSize(message_limit);
        return grpc::CreateCustomChannel(address, grpc::InsecureChannelCredentials(), settings);
    }

    void probe_loop() {
        grpc::Slice empty("", 0);
        grpc::ByteBuffer request(&empty, 1);
        std::unique_lock lock(mutex_);
        while (!stopped_) {
            lock.unlock();
            grpc::ClientContext context;
            context.set_deadline(Clock::now() + 1s);
            grpc::CompletionQueue completion;
            grpc::ByteBuffer reply;
            grpc::Status status;
            auto rpc = worker_.PrepareUnaryCall(&context, worker_status, request, &completion);
            rpc->StartCall();
            int finished = 0;
            rpc->Finish(&reply, &status, &finished);
            void* tag = nullptr;
            bool ok = false;
            const bool healthy = completion.Next(&tag, &ok) && tag == &finished && ok && status.ok();
            completion.Shutdown();
            while (completion.Next(&tag, &ok)) {
            }
            if (healthy_.exchange(healthy) != healthy) {
                std::cerr << "ViT worker " << (healthy ? "ready" : "unavailable") << '\n';
            }
            lock.lock();
            wake_.wait_for(lock, 1s, [this] { return stopped_; });
        }
    }

    grpc::GenericStub worker_;
    std::atomic<bool> healthy_{false};
    std::atomic<uint64_t> forwarded_{0}, errors_{0};
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stopped_ = false;
    std::thread probe_;
};
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: vit_rpc_proxy LISTEN_ADDRESS WORKER_ADDRESS\n";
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
    VitProxy proxy(argv[2]);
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
    std::cerr << "ViT proxy " << argv[1] << " -> " << argv[2] << '\n';
    int signal = 0;
    sigwait(&signals, &signal);
    server->Shutdown(Clock::now() + 5s);
    server->Wait();
}
