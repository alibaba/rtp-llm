#include "image_shards.h"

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
#include <functional>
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
        : address(std::move(target)), channel(create_channel(address)), stub(channel), status(channel), image_stub(channel) {}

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
    grpc::TemplatedGenericStub<MultimodalInputsPB, MultimodalOutputPB> image_stub;
    // Accessed under the pool mutex. A value is the latest successful probe.
    std::optional<grpc::ByteBuffer> healthy_status;
    std::atomic<uint64_t> active{0}, forwarded{0}, embeddings{0}, errors{0};
};

struct Route {
    Backend* backend = nullptr;
    std::optional<grpc::ByteBuffer> local_reply;
    std::function<Backend*()> reserve_peer;
};

class ForwardCall final : public grpc::ServerGenericBidiReactor {
public:
    ForwardCall(grpc::GenericCallbackServerContext* server, Route route)
        : server_(server), backend_(route.backend), local_reply_(std::move(route.local_reply)),
          reserve_peer_(std::move(route.reserve_peer)) {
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
        if (reserve_peer_ && start_split()) return;
        configure(client_);
        ++backend_->forwarded;
        if (server_->method() == "/MultimodalRpcService/RemoteMultimodalEmbedding") ++backend_->embeddings;
        backend_->stub.UnaryCall(&client_, server_->method(), grpc::StubOptions{}, &request_, &reply_,
                          [this](grpc::Status status) { on_reply(std::move(status)); });
    }

    void OnCancel() override { client_.TryCancel(); peer_client_.TryCancel(); }
    void OnDone() override {
        if (backend_) --backend_->active;
        if (peer_) --peer_->active;
        delete this;
    }

private:
    void configure(grpc::ClientContext& client) {
        client.set_deadline(server_->deadline());
        forward_metadata(server_->client_metadata(), [&client](auto key, auto value) {
            client.AddMetadata(key, value);
        });
    }

    struct Shard {
        MultimodalInputsPB request;
        MultimodalOutputPB output;
        grpc::Status status;
    };

    bool start_split() {
        // Deserialize a reference-counted copy so the ordinary route can
        // still forward the original bytes when another request wins the race.
        grpc::ByteBuffer copy(request_);
        MultimodalInputsPB input;
        if (!grpc::SerializationTraits<MultimodalInputsPB>::Deserialize(&copy, &input).ok() ||
            !image_shards::eligible(input)) return false;
        peer_ = reserve_peer_();
        if (!peer_) return false;

        shards_ = std::make_unique<std::array<Shard, 2>>();
        auto& first = (*shards_)[0].request;
        auto& second = (*shards_)[1].request;
        first.Swap(&input);
        second.set_request_id(first.request_id());
        second.set_timeout_ms(first.timeout_ms());
        const int cut = (first.multimodal_inputs_size() + 1) / 2;
        for (int i = cut; i < first.multimodal_inputs_size(); ++i)
            second.add_multimodal_inputs()->Swap(first.mutable_multimodal_inputs(i));
        first.mutable_multimodal_inputs()->DeleteSubrange(cut, second.multimodal_inputs_size());
        dispatch(0, *backend_, client_);
        dispatch(1, *peer_, peer_client_);
        return true;
    }

    void dispatch(int index, Backend& worker, grpc::ClientContext& client) {
        configure(client);
        ++worker.forwarded;
        ++worker.embeddings;
        auto& shard = (*shards_)[index];
        worker.image_stub.UnaryCall(&client, server_->method(), grpc::StubOptions{}, &shard.request, &shard.output,
            [this, index, &worker](grpc::Status status) {
                (*shards_)[index].status = std::move(status);
                if (!(*shards_)[index].status.ok()) {
                    ++worker.errors;
                    (index == 0 ? peer_client_ : client_).TryCancel();
                }
                if (remaining_.fetch_sub(1) == 1) finish_split();
            });
    }

    void finish_split() {
        auto& a = (*shards_)[0];
        auto& b = (*shards_)[1];
        if (!a.status.ok() || !b.status.ok()) {
            const bool use_second = a.status.ok() ||
                (a.status.error_code() == grpc::StatusCode::CANCELLED && !b.status.ok());
            finish_from(use_second ? peer_client_ : client_, use_second ? b.status : a.status);
            return;
        }
        if (!image_shards::merge(a.output, b.output, a.request.multimodal_inputs_size(),
                                 b.request.multimodal_inputs_size())) {
            Finish(grpc::Status(grpc::StatusCode::INTERNAL, "incompatible ViT image shard outputs"));
            return;
        }
        bool owned = false;
        if (a.output.ByteSizeLong() > message_limit) {
            Finish(grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "merged ViT response exceeds message limit"));
            return;
        }
        auto status = grpc::SerializationTraits<MultimodalOutputPB>::Serialize(a.output, &reply_, &owned);
        shards_.reset();
        finish_from(client_, std::move(status));
    }

    void on_reply(grpc::Status status) {
        if (!status.ok()) ++backend_->errors;
        finish_from(client_, std::move(status));
    }

    void finish_from(grpc::ClientContext& client, grpc::Status status) {
        forward_metadata(client.GetServerInitialMetadata(), [this](auto key, auto value) {
            server_->AddInitialMetadata(key, value);
        });
        forward_metadata(client.GetServerTrailingMetadata(), [this](auto key, auto value) {
            server_->AddTrailingMetadata(key, value);
        });
        if (status.ok()) {
            StartWriteAndFinish(&reply_, grpc::WriteOptions{}, std::move(status));
        } else {
            Finish(std::move(status));
        }
    }

    grpc::GenericCallbackServerContext* server_;
    Backend* backend_;
    std::optional<grpc::ByteBuffer> local_reply_;
    std::function<Backend*()> reserve_peer_;
    Backend* peer_ = nullptr;
    std::unique_ptr<std::array<Shard, 2>> shards_;
    std::atomic<int> remaining_{2};
    grpc::ClientContext client_, peer_client_;
    grpc::ByteBuffer request_, reply_;
};

class VitProxy final : public grpc::CallbackGenericService {
public:
    VitProxy(char** first, char** last, size_t minimum, bool least_connections, bool split_idle)
        : minimum_(minimum), least_connections_(least_connections), split_idle_(split_idle) {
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
        if (split_idle_) std::cerr << "split_requests=" << split_requests_ << '\n';
        for (const auto& worker : workers_)
            std::cerr << worker->address << " forwarded=" << worker->forwarded << " embeddings=" << worker->embeddings
                      << " errors=" << worker->errors << '\n';
    }

    grpc::ServerGenericBidiReactor* CreateReactor(grpc::GenericCallbackServerContext* context) override {
        const auto& method = context->method();
        const bool cache = method == "/MultimodalRpcService/GetCacheStatus";
        const bool status = method == worker_status || cache;
        std::optional<uint64_t> hash_affinity;
        if (method == "/MultimodalRpcService/GetMultimodalHashes") {
            hash_affinity = 0;
            const auto& metadata = context->client_metadata();
            auto hint = metadata.find("x-rtp-vit-hash-affinity");
            if (hint != metadata.end()) {
                uint64_t id = 0;
                const auto* begin = hint->second.data();
                const auto* end = begin + hint->second.size();
                auto parsed = std::from_chars(begin, end, id);
                if (parsed.ec == std::errc{} && parsed.ptr == end) hash_affinity = id;
            }
        }
        return new ForwardCall(context, select(status, cache, method == methods[2], hash_affinity));
    }

private:
    Route select(bool status, bool cache, bool embedding, std::optional<uint64_t> hash_affinity) {
        std::lock_guard lock(mutex_);
        size_t healthy = 0;
        size_t best = workers_.size();
        // Cache probe and miss submission must address the same worker instance.
        const size_t first = hash_affinity ? *hash_affinity % workers_.size() : cursor_;
        for (size_t i = 0; i < workers_.size(); ++i) {
            size_t index = (first + i) % workers_.size();
            const auto& worker = workers_[index];
            if (!worker->healthy_status) continue;
            ++healthy;
            if (best == workers_.size() || (!hash_affinity && least_connections_ && worker->active < workers_[best]->active))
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
        if (!status && !hash_affinity) cursor_ = (best + 1) % workers_.size();
        auto* primary = workers_[best].get();
        Route route{primary, std::nullopt};
        if (embedding && split_idle_ && workers_.size() == 2 && primary->active == 0) {
            auto* peer = workers_[1 - best].get();
            if (peer->healthy_status && peer->active == 0) {
                route.reserve_peer = [this, primary, peer]() -> Backend* {
                    std::lock_guard lock(mutex_);
                    if (!primary->healthy_status || primary->active != 1 || !peer->healthy_status || peer->active != 0)
                        return nullptr;
                    ++peer->active;
                    ++split_requests_;
                    return peer;
                };
            }
        }
        ++primary->active;
        return route;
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
    const bool least_connections_, split_idle_;
    uint64_t split_requests_ = 0;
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
    bool least_connections = false, split_idle = false;
    if (argc > 4 && std::string_view(argv[2]) == "--pool") {
        const std::string_view count(argv[3]), strategy(argv[4]);
        auto parsed = std::from_chars(count.begin(), count.end(), minimum);
        if (parsed.ec != std::errc{} || parsed.ptr != count.end() || !minimum ||
            (strategy != "round_robin" && strategy != "least_connections" && strategy != "split_idle")) return 2;
        split_idle = strategy == "split_idle";
        least_connections = split_idle || strategy == "least_connections";
        if (split_idle && argc - 5 != 2) return 2;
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
    VitProxy proxy(argv + first, argv + argc, minimum, least_connections, split_idle);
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
