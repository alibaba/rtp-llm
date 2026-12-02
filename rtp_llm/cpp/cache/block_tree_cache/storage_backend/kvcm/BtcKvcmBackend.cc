#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <curl/curl.h>
#include <nlohmann/json.hpp>
#define XXH_INLINE_ALL
#include <xxhash.h>

#include "ReplicaProof.h"
#include "SdkBufferSafety.h"
#include "SdkClient.h"
#include "KVCMWriteTransaction.h"
#include "../StorageBackendExecutor.h"

namespace {
namespace sdk                        = kv_cache_manager;
namespace kvcm                       = rtp_llm::kvcm;
using Json                           = nlohmann::json;
using Clock                          = std::chrono::steady_clock;
using Ms                             = std::chrono::milliseconds;
constexpr size_t      kQueryBatch    = 256;
constexpr size_t      kTransferBatch = 16;
constexpr size_t      kMaxResponse   = 16 * 1024 * 1024;
constexpr size_t      kSampleStride  = 16 * 1024;
constexpr size_t      kSampleBytes   = 64;
constexpr const char* kTair          = "ST_TAIRMEMPOOL";
using PayloadCallback                = int (*)(const char*, const char**);

class BufferOwnershipUnknown final: public std::runtime_error {
    using std::runtime_error::runtime_error;
};

size_t receive(char* bytes, size_t size, size_t count, void* target) noexcept {
    auto& output = *static_cast<std::string*>(target);
    if (size == 0 || count > (kMaxResponse - output.size()) / size) {
        return 0;
    }
    try {
        output.append(bytes, size * count);
        return size * count;
    } catch (...) {
        return 0;
    }
}

void checkCurl(CURLcode code) {
    if (code != CURLE_OK) {
        throw std::runtime_error(std::string("KVCM HTTP request failed: ") + curl_easy_strerror(code));
    }
}

std::string traceId() {
    static const uint64_t process_id = [] {
        std::random_device random;
        return (static_cast<uint64_t>(random()) << 32) | random();
    }();
    static std::atomic<uint64_t> sequence{0};
    return "btc-kvcm-" + std::to_string(process_id) + "-" + std::to_string(sequence.fetch_add(1));
}

bool validDigests(const Json& digests, size_t rank_count) {
    if (!digests.is_object() || digests.size() != rank_count) {
        return false;
    }
    for (size_t rank = 0; rank < rank_count; ++rank) {
        const auto it = digests.find("ch3:" + std::to_string(rank));
        if (it == digests.end() || !it->is_string()) {
            return false;
        }
        const auto& digest = it->get_ref<const std::string&>();
        if (digest.size() != 16 || digest.find_first_not_of("0123456789abcdef") != std::string::npos) {
            return false;
        }
    }
    return true;
}

class Metadata {
public:
    explicit Metadata(Json config):
        url_(config.at("url").get<std::string>()),
        rpc_address_(config.value("rpc_address", std::string{})),
        instance_(config.at("registration").at("instance_id").get<std::string>()),
        request_timeout_(config.at("request_timeout_ms").get<long>()),
        commit_timeout_(config.at("commit_timeout_ms").get<Ms::rep>()),
        write_timeout_(config.at("write_timeout_seconds").get<int64_t>()),
        replicas_(config.at("min_replica_count").get<int32_t>()),
        model_deployment_(std::move(config.at("registration").at("model_deployment"))),
        options_(std::move(config.at("options"))),
        groups_(Json::object()) {
        registerLayout(config.at("groups"));
    }

    Json connect() {
        if (!client_) {
            auto sdk_options = options_;
            sdk_options["address"] = {rpcAddress()};
            sdk_options["default_query_type"] = static_cast<int>(sdk::QueryType::QT_PREFIX_MATCH_WITH_MAMBA);
            sdk_options["model_deployment"] = model_deployment_;
            sdk_options["location_spec_groups"] = sdk_spec_groups_;
            sdk_options["meta_channel_config"] = {{"retry_time", 1},
                                                   {"connection_timeout", request_timeout_},
                                                   {"call_timeout", request_timeout_}};
            sdk::InitParams params;
            params.role_type = sdk::RoleType::SCHEDULER;
            auto client = kvcm::registerSdkMetadata(sdk_options.dump(), params);
            if (!client) {
                throw std::runtime_error("KVCM SDK metadata registration failed");
            }
            const auto& storage = client->GetStorageConfig();
            const auto backends = Json::parse(storage);
            if (!std::any_of(backends.begin(), backends.end(), [](const auto& backend) {
                    return backend.value("is_available", false);
                })) {
                throw std::runtime_error("KVCM did not return an available storage backend");
            }
            storage_ = storage;
            client_ = std::move(client);
        }
        return Json::array({storage_, options_});
    }

    Json proofs(const Json& items) {
        Json proofs = Json::array();
        if (items.empty()) {
            return proofs;
        }
        connect();
        for (size_t start = 0; start < items.size(); start += kQueryBatch) {
            const size_t end   = std::min(start + kQueryBatch, items.size());
            Json         keys  = Json::array();
            Json         names = Json::array();
            for (size_t index = start; index < end; ++index) {
                keys.push_back(items.at(index).at(1));
                names.push_back(items.at(index).at(2));
            }
            const auto reply =
                rpc("getCacheLocationsByBackend",
                    {{"query_type", "QT_BATCH_GET"},
                     {"block_keys", std::move(keys)},
                     {"block_mask", {{"bool_masks", {{"values", std::vector<bool>(end - start)}}}}},
                     {"location_spec_names", std::move(names)},
                     {"backend_selectors", {{{"backend_type", kTair}, {"strategy", "LSS_WEIGHTED_RANDOM"}}}},
                     {"include_checksums", true}});
            const auto& rows = reply.at("key_locations");
            if (!rows.is_array() || rows.size() != end - start) {
                throw std::runtime_error("KVCM response omitted location rows");
            }
            for (size_t index = start; index < end; ++index) {
                const auto& item           = items.at(index);
                const auto& name           = item.at(2).get_ref<const std::string&>();
                const auto& specs          = group(item.at(0).get<int64_t>()).at("specs");
                const auto  expected_ranks = specs.at(name).get<size_t>();
                const auto  proof          = findProof(rows.at(index - start), name, expected_ranks);
                if (!proof.is_null()) {
                    proofs.push_back(Json::array({index, proof.at(0), proof.at(1)}));
                }
            }
        }
        return proofs;
    }

    Json describe(const Json& rows) {
        Json                items = Json::array();
        std::vector<size_t> owners;
        for (size_t row = 0; row < rows.size(); ++row) {
            const auto& identity = rows.at(row);
            for (const auto& [name, count] : group(identity.at(0).get<int64_t>()).at("specs").items()) {
                (void)count;
                items.push_back(Json::array({identity.at(0), identity.at(1), name}));
                owners.push_back(row);
            }
        }
        std::vector<Json> found(rows.size(), Json::object());
        for (const auto& proof : proofs(items)) {
            const auto item_index = proof.at(0).get<size_t>();
            const auto& name = items.at(item_index).at(2).get_ref<const std::string&>();
            found.at(owners.at(item_index))[name] = Json::array({proof.at(1), proof.at(2)});
        }
        Json result = Json::array();
        for (size_t row = 0; row < rows.size(); ++row) {
            const auto& identity = rows.at(row);
            const auto selected = completeGroup(group(identity.at(0).get<int64_t>()).at("specs"), found[row]);
            if (!selected.empty()) {
                result.push_back(Json::array({row, Json::array({identity.at(0), identity.at(2), selected}).dump()}));
            }
        }
        return result;
    }

    using Payload     = std::function<Json(const Json&)>;
    using Publication = std::function<bool(bool publish)>;
    bool prepareGroup(int64_t                   group_id,
                      int64_t                   key,
                      bool                      verify_existing,
                      const Payload&            payload,
                      std::vector<Publication>& publications) {
        const auto& descriptor = group(group_id);
        const auto  existing   = replica(group_id, key);
        if (existing.size() == descriptor.at("specs").size()) {
            return !verify_existing || digestsOf(existing) == payload({{"op", "digest"}});
        }
        using Proof      = kvcm::WorkerPayloadProof::Result;
        auto transaction = std::make_shared<kvcm::KVCMWriteTransaction>();
        auto allocate    = [&] {
            auto [code, location] = kvcm::startSdkWrite(
                *client_, traceId(), {key}, {}, {descriptor.at("name").get<std::string>()}, write_timeout_, replicas_);
            checkSdk(code, "StartWrite");
            return std::move(location);
        };
        auto reuse = [&] {
            auto expected = verify_existing ? payload({{"op", "digest"}}) : Json::object();
            if (verify_existing && (!expected.is_object() || expected.size() != descriptor.at("specs").size()))
                return kvcm::PayloadPreparation::FAILED;
            return confirm(group_id, key, expected) ? kvcm::PayloadPreparation::READY :
                                                      kvcm::PayloadPreparation::FAILED;
        };
        auto dispatch = [&](const auto&, const sdk::Locations& locations) {
            const auto& specs   = descriptor.at("specs");
            const auto  uris    = writeUris(locations.front(), specs);
            auto        written = payload({{"op", "write"}, {"uris", uris}});
            Json        actual  = uris;
            for (auto& [name, value] : written.items()) {
                // The original callback returns only digests. The worker
                // command also carries the URI returned by the SDK.
                if (value.is_array()) {
                    if (value.size() != 2 || !value.at(0).is_string()
                        || value.at(0).get_ref<const std::string&>().rfind("pace://", 0) != 0) {
                        throw std::runtime_error("KVCM worker returned invalid write evidence");
                    }
                    actual.at(name) = value.at(0);
                    Json checksums  = value.at(1);
                    value           = std::move(checksums);
                }
            }
            // The checksum-capable Host metadata service publishes its allocated URIs.
            // Its deprecated locations field is ignored, even on a successful FinishWrite.
            const auto proof = actual == uris ? writeProof(uris, specs, written) : Proof::BUFFER_SAFE_FAILURE;
            publications.push_back([this,
                                    transaction,
                                    group_id,
                                    key,
                                    proof,
                                    uris,
                                    written = std::move(written)](bool publish) {
                const auto visible = [&] { return confirm(group_id, key, written, uris); };
                return transaction->session().finish(
                    publish ? proof : Proof::BUFFER_SAFE_FAILURE,
                    [] {},
                    [&](const std::string& id, bool complete) {
                        if (complete)
                            finishWithChecksums(id, written);
                        else
                            finishWithoutPayload(id);
                    },
                    visible,
                    visible);
            });
            return proof == Proof::SUCCESS ? kvcm::PayloadPreparation::READY : kvcm::PayloadPreparation::FAILED;
        };
        auto abort = [&](kvcm::SdkWriteSession& session, const std::exception_ptr& error) {
            try {
                std::rethrow_exception(error);
            } catch (const BufferOwnershipUnknown&) {
                // An unconfirmed Host transfer retains its registration and lease.
                return;
            } catch (...) {
                try {
                    session.abort(Proof::BUFFER_SAFE_FAILURE, [&](const std::string& id) {
                        finishWithoutPayload(id);
                    });
                } catch (...) {
                    // Preserve the original transfer error.
                }
            }
        };
        return transaction->run(
                   1,
                   allocate,
                   [](const auto&) {},
                   [] {},
                   [&](const auto& id) { finishWithoutPayload(id); },
                   reuse,
                   dispatch,
                   abort)
               == kvcm::PayloadPreparation::READY;
    }

    static bool finishPublications(std::vector<Publication>& publications, bool publish) {
        bool               success = publish;
        std::exception_ptr failure;
        for (auto& settle : publications) {
            try {
                success = settle(publish && !failure) && success;
            } catch (...) {
                if (!failure)
                    failure = std::current_exception();
            }
        }
        publications.clear();
        if (failure)
            std::rethrow_exception(failure);
        return success;
    }

private:
    void registerLayout(const Json& layout) {
        std::map<std::string, int64_t> sizes;
        std::map<std::string, std::vector<std::string>> spec_groups;
        for (const auto& spec_group : layout) {
            const auto id = spec_group.at("id").get<std::string>();
            const auto& specs = spec_group.at("specs");
            if (!specs.is_array() || specs.empty()) {
                throw std::invalid_argument("KVCM page group has no location specs: " + id);
            }
            const auto group_name = specs.size() > 1 ? "BTC_" + id : specs.at(0).at("name").get<std::string>();
            auto [group, new_group] = spec_groups.try_emplace(group_name);
            if (!new_group) {
                throw std::invalid_argument("duplicate KVCM location group: " + group_name);
            }
            auto counts = Json::object();
            for (const auto& spec : specs) {
                const auto name = spec.at("name").get<std::string>();
                const auto ranks = spec.at("ranks").get<size_t>();
                const auto size = spec.at("size").get<int64_t>();
                if (!ranks || !sizes.emplace(name, size).second) {
                    throw std::invalid_argument("invalid or duplicate KVCM location spec: " + name);
                }
                group->second.push_back(name);
                counts[name] = ranks;
            }
            groups_[id] = {{"name", group_name}, {"specs", std::move(counts)}};
        }
        if (sizes.empty()) {
            throw std::invalid_argument("KVCM needs at least one local page spec");
        }
        kvcm::validateReplicaRegistration(sizes, spec_groups);
        sdk_spec_groups_ = std::move(spec_groups);
        options_["location_spec_infos"] = sizes;
    }

    std::string rpcAddress() {
        if (!rpc_address_.empty()) {
            return rpc_address_;
        }
        const auto cluster = rpc("getClusterInfo", Json::object());
        const auto& leader = cluster.at("leader_endpoint");
        auto host = leader.at("host").get<std::string>();
        const auto port = leader.at("meta_rpc_port").get<int>();
        if (host.empty() || port <= 0 || port > 65535) {
            throw std::runtime_error("KVCM cluster discovery did not return a usable metadata RPC endpoint");
        }
        if (host.find(':') != std::string::npos) {
            host = "[" + host + "]";
        }
        return host + ":" + std::to_string(port);
    }

public:
    static Json invokePayload(PayloadCallback payload, const Json& request) {
        if (!payload)
            throw std::invalid_argument("KVCM requires a payload executor");
        const char* response = nullptr;
        if (payload(request.dump().c_str(), &response) != 0 || response == nullptr) {
            // The executor may still be using the lease. Leave it to the server.
            throw BufferOwnershipUnknown("KVCM payload executor did not return a completion receipt");
        }
        auto result = Json::parse(response, nullptr, /*allow_exceptions=*/false);
        if (result.is_discarded()) {
            throw BufferOwnershipUnknown("KVCM payload executor returned an invalid completion receipt");
        }
        return result;
    }

private:
    static Json completeGroup(const Json& required_specs, const Json& found) {
        std::vector<kvcm::ReplicaMember> required;
        std::vector<kvcm::ReplicaLocation> locations;
        for (const auto& [name, count] : required_specs.items()) {
            (void)count;
            required.push_back({name, 0});
        }
        for (const auto& [name, proof] : found.items()) {
            locations.push_back({name, proof.at(0).get<std::string>(), {{name, 0}}});
        }
        Json result = Json::object();
        for (const auto* selected : kvcm::coverReplicaMembers(locations, required)) {
            result[selected->name] = found.at(selected->name);
        }
        return result;
    }

    static void checkSdk(sdk::ClientErrorCode code, const char* operation) {
        if (code != sdk::ClientErrorCode::ER_OK) {
            throw std::runtime_error(std::string("KVCM SDK ") + operation + " failed, code " + std::to_string(code));
        }
    }

    static Json writeUris(const sdk::Location& locations, const Json& specs) {
        Json uris = Json::object();
        for (const auto& location : locations) {
            if (location.uri.rfind("pace://", 0) != 0 || !specs.contains(location.spec_name)
                || uris.contains(location.spec_name)) {
                throw std::runtime_error("KVCM SDK returned an invalid PACE write spec");
            }
            uris[location.spec_name] = location.uri;
        }
        if (uris.empty()) {
            throw std::runtime_error("KVCM SDK returned an empty PACE write location");
        }
        return uris;
    }

    static kvcm::WorkerPayloadProof::Result writeProof(const Json& uris, const Json& specs, const Json& written) {
        kvcm::WorkerPayloadProof proof;
        const bool shape = written.is_object() && written.size() == uris.size();
        proof.observe(true, shape, !shape);
        for (const auto& [name, uri] : uris.items()) {
            (void)uri;
            const bool success = written.contains(name) && validDigests(written.at(name), specs.at(name).get<size_t>());
            proof.observe(true, success, !success);
        }
        return proof.result();
    }

    bool confirm(int64_t group_id, int64_t key, const Json& expected, const Json& uris = Json::object()) {
        const auto& specs    = group(group_id).at("specs");
        const auto  deadline = Clock::now() + commit_timeout_;
        for (;;) {
            const auto found = replica(group_id, key);
            if (found.size() == specs.size()) {
                for (const auto& [name, digest] : expected.items()) {
                    if (!found.contains(name) || found.at(name).at(1) != digest
                        || (uris.contains(name) && found.at(name).at(0) != uris.at(name))) {
                        return false;
                    }
                }
                return true;
            }
            const auto now = Clock::now();
            if (now >= deadline) {
                return false;
            }
            std::this_thread::sleep_until(std::min(deadline, now + Ms(50)));
        }
    }

    Json rpc(const std::string& method, Json fields) {
        static const CURLcode initialized = curl_global_init(CURL_GLOBAL_DEFAULT);
        checkCurl(initialized);
        std::unique_ptr<CURL, decltype(&curl_easy_cleanup)>         request(curl_easy_init(), &curl_easy_cleanup);
        std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(
            curl_slist_append(nullptr, "Content-Type: application/json"), &curl_slist_free_all);
        if (!request || !headers) {
            throw std::runtime_error("unable to create KVCM HTTP client");
        }
        fields["instance_id"] = instance_;
        fields["trace_id"]    = traceId();
        const auto  body      = fields.dump();
        const auto  address   = url_ + "/api/" + method;
        std::string output;
        auto*       handle = request.get();
        checkCurl(curl_easy_setopt(handle, CURLOPT_URL, address.c_str()));
        checkCurl(curl_easy_setopt(handle, CURLOPT_NOPROXY, "*"));
        checkCurl(curl_easy_setopt(handle, CURLOPT_NOSIGNAL, 1L));
        checkCurl(curl_easy_setopt(handle, CURLOPT_TIMEOUT_MS, request_timeout_));
        checkCurl(curl_easy_setopt(handle, CURLOPT_HTTPHEADER, headers.get()));
        checkCurl(curl_easy_setopt(handle, CURLOPT_POSTFIELDS, body.c_str()));
        checkCurl(curl_easy_setopt(handle, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body.size())));
        checkCurl(curl_easy_setopt(handle, CURLOPT_WRITEFUNCTION, receive));
        checkCurl(curl_easy_setopt(handle, CURLOPT_WRITEDATA, &output));
        checkCurl(curl_easy_perform(handle));
        long status = 0;
        checkCurl(curl_easy_getinfo(handle, CURLINFO_RESPONSE_CODE, &status));
        if (status / 100 != 2) {
            throw std::runtime_error("KVCM " + method + " HTTP status " + std::to_string(status));
        }
        auto       reply  = Json::parse(output);
        const auto header = reply.value("header", Json::object()).value("status", Json::object());
        if (header.value("code", "") != std::string_view("OK")) {
            throw std::runtime_error("KVCM " + method + " failed: " + header.dump());
        }
        return reply;
    }

    static Json findProof(const Json& row, const std::string& name, size_t rank_count) {
        for (const auto& location : row.value("locations", Json::array())) {
            if (location.value("type", "") != std::string_view(kTair)) {
                continue;
            }
            for (const auto& spec : location.value("location_specs", Json::array())) {
                const auto uri = spec.value("uri", std::string{});
                if (spec.value("name", "") != name || uri.empty()) {
                    continue;
                }
                const auto checksum = spec.find("checksum");
                if (checksum == spec.end() || !checksum->is_string()) {
                    continue;
                }
                const auto digest = Json::parse(checksum->get_ref<const std::string&>(),
                                                nullptr,
                                                /*allow_exceptions=*/false);
                if (validDigests(digest, rank_count)) {
                    return Json::array({uri, digest});
                }
            }
        }
        return nullptr;
    }

    const Json& group(int64_t id) const {
        return groups_.at(std::to_string(id));
    }

    Json replica(int64_t group_id, int64_t key) {
        Json items = Json::array();
        const auto& specs = group(group_id).at("specs");
        for (const auto& [name, count] : specs.items()) {
            (void)count;
            items.push_back(Json::array({group_id, key, name}));
        }
        Json found = Json::object();
        for (const auto& proof : proofs(items)) {
            found[items.at(proof.at(0).get<size_t>()).at(2).get_ref<const std::string&>()] =
                Json::array({proof.at(1), proof.at(2)});
        }
        return completeGroup(specs, found);
    }

    static Json digestsOf(const Json& locations) {
        Json result = Json::object();
        for (const auto& [name, proof] : locations.items()) {
            result[name] = proof.at(1);
        }
        return result;
    }

    void finishWithoutPayload(const std::string& session) {
        checkSdk(kvcm::finishSdkWrite(*client_, traceId(), session, sdk::BlockMaskOffset{0}, {}), "FinishWrite");
    }

    void finishWithChecksums(const std::string& session, const Json& digests) {
        // The deployed SDK has no checksum_batches argument.
        Json batches = Json::array();
        for (const auto& [name, value] : digests.items()) {
            batches.push_back({{"location_spec_name", name}, {"checksums", {value.dump()}}});
        }
        Json fields = {{"write_session_id", session},
                       {"success_blocks", {{"bool_masks", {{"values", {true}}}}}},
                       {"checksum_batches", std::move(batches)}};
        rpc("finishWriteCache", std::move(fields));
    }

    std::string url_;
    std::string rpc_address_;
    std::string instance_;
    long        request_timeout_;
    Ms          commit_timeout_;
    int64_t     write_timeout_;
    int32_t     replicas_;
    Json        model_deployment_;
    Json        sdk_spec_groups_;
    Json        options_;
    Json        groups_;
    std::string storage_;
    std::unique_ptr<sdk::MetaClient> client_;
};

std::string digest(const uint8_t* data, size_t size) {
    XXH3_state_t state;
    XXH3_64bits_reset(&state);
    std::array<uint8_t, sizeof(uint64_t)> length{};
    for (size_t i = 0; i < length.size(); ++i) {
        length[i] = static_cast<uint64_t>(size) >> (8 * i);
    }
    XXH3_64bits_update(&state, length.data(), length.size());
    for (size_t offset = 0; offset < size;) {
        const size_t remaining = size - offset;
        XXH3_64bits_update(&state, data + offset, std::min(remaining, kSampleBytes));
        offset += std::min(remaining, kSampleStride);
    }
    uint64_t    bits = XXH3_64bits_digest(&state);
    std::string hex(16, '0');
    for (auto it = hex.rbegin(); it != hex.rend(); ++it) {
        *it = "0123456789abcdef"[bits & 15];
        bits >>= 4;
    }
    return hex;
}

class HostTransfer {
public:
    HostTransfer(void* base, size_t size, int fd): base_(static_cast<uint8_t*>(base)), size_(size), fd_(fd) {
        if (!base || !size || fd < 0) {
            throw std::invalid_argument("BTC requires a writable fd-backed Host mapping");
        }
    }

    void connect(const Json& registration) {
        if (client_) {
            return;
        }
        sdk::RegistSpan span{base_, size_};
        sdk::InitParams params;
        params.role_type               = sdk::RoleType::WORKER;
        params.regist_span             = &span;
        params.self_location_spec_name = registration.at("name").get<std::string>();
        params.storage_configs         = registration.at("storage").get<std::string>();
        const sdk::ClientMemoryRegistrations memory{{base_, size_, fd_}, {}};
        client_ = kvcm::SdkTransferClient(
            kvcm::SdkTransferClient::registerClient(registration.at("options").dump(), params, &memory));
        if (!client_) {
            throw std::runtime_error("PACE TransferClient failed to register the BTC Host mmap");
        }
    }

    Json digests(size_t offset, const std::vector<size_t>& rank_sizes) const {
        Json result = Json::object();
        for (size_t rank = 0; rank < rank_sizes.size(); ++rank) {
            const size_t size                     = rank_sizes[rank];
            result["ch3:" + std::to_string(rank)] = digest(address(offset, size), size);
            offset += size;
        }
        return result;
    }

    bool read(const Json& entries) {
        ensureConnected();
        // Validate every destination before submitting the first SDK call.
        sdk::BlockBuffers buffers;
        sdk::UriStrVec    uris;
        buffers.reserve(entries.size());
        uris.reserve(entries.size());
        for (const auto& entry : entries) {
            const auto sizes  = entry.at(2).get<std::vector<size_t>>();
            const auto offset = entry.at(1).get<size_t>();
            if (!validDigests(entry.at(3), sizes.size())) {
                throw std::invalid_argument("BTC read proof does not match the registered Host layout");
            }
            uris.push_back(entry.at(0).get<std::string>());
            buffers.push_back(makeBuffer(offset, sizes));
        }
        for (size_t start = 0; start < entries.size(); start += kTransferBatch) {
            const size_t            end = std::min(start + kTransferBatch, entries.size());
            const sdk::BlockBuffers batch_buffers(buffers.begin() + start, buffers.begin() + end);
            const sdk::UriStrVec    batch_uris(uris.begin() + start, uris.begin() + end);
            if (!check([&] { return client_.load(batch_uris, batch_buffers); })) {
                return false;
            }
            for (size_t index = start; index < end; ++index) {
                const auto& entry = entries.at(index);
                if (digests(entry.at(1).get<size_t>(), entry.at(2).get<std::vector<size_t>>()) != entry.at(3)) {
                    return false;
                }
            }
        }
        return true;
    }

    Json write(const std::string& uri, size_t offset, const std::vector<size_t>& rank_sizes, bool with_location) {
        ensureConnected();
        const sdk::BlockBuffers buffers{makeBuffer(offset, rank_sizes)};
        const auto              checksums = digests(offset, rank_sizes);
        const sdk::UriStrVec    uris{uri};
        sdk::UriStrVec          actual;
        if (!check([&] {
                auto [code, locations] = client_.save(uris, buffers);
                actual                 = std::move(locations);
                return code;
            })) {
            return nullptr;
        }
        if (actual.size() > 1) {
            throw std::runtime_error("PACE returned multiple locations for one Host segment");
        }
        const auto& saved = actual.empty() || actual.front().empty() ? uri : actual.front();
        if (with_location)
            return Json::array({saved, checksums});
        return saved == uri ? checksums : Json(nullptr);
    }

private:
    uint8_t* address(size_t offset, size_t count) const {
        if (!count || offset > size_ || count > size_ - offset) {
            throw std::invalid_argument("BTC PACE span lies outside the registered Host mmap");
        }
        return base_ + offset;
    }

    sdk::BlockBuffer makeBuffer(size_t offset, const std::vector<size_t>& rank_sizes) const {
        const size_t begin = offset;
        for (size_t size : rank_sizes) {
            address(offset, size);
            offset += size;
        }
        const size_t     bytes = offset - begin;
        sdk::BlockBuffer result;
        result.iovs.push_back({sdk::MemoryType::CPU, address(begin, bytes), bytes, false});
        return result;
    }

    void ensureConnected() const {
        if (!client_) {
            throw std::logic_error("BTC PACE transfer is not connected");
        }
    }

    template<typename Operation>
    static bool check(Operation&& perform) {
        sdk::ClientErrorCode code;
        try {
            code = perform();
        } catch (...) {
            throw BufferOwnershipUnknown("PACE threw while registered Host memory was in use");
        }
        if (code == sdk::ClientErrorCode::ER_OK) {
            return true;
        }
        if (!kvcm::sdkCodeProvesBufferSafety(code)) {
            throw BufferOwnershipUnknown("PACE returned status " + std::to_string(static_cast<int>(code))
                                         + " with unconfirmed Host buffer lifetime");
        }
        return false;
    }

    uint8_t*                             base_;
    size_t                               size_;
    int                                  fd_;
    kvcm::SdkTransferClient client_;
};

// Python supplies only the rank command channel. Metadata calls and write
// leases stay on the native backend's I/O queue.
class HostRankChannel final: public rtp_llm::StorageTransferChannel {
public:
    HostRankChannel(PayloadCallback callback, btc_operation parent): callback_(callback), parent_(parent) {}

    bool dispatch(const rtp_llm::StorageTransfer& work, rtp_llm::StorageBackendExecutor::OnReceipt receive) override {
        Json       commands = Json::array();
        const bool read     = work.direction == BTC_WORK_REMOTE_TO_HOST;
        for (const auto& rank : work.ranks) {
            Json entries = Json::array();
            for (const auto& segment : rank.segments) {
                const auto& ref = segment.pages.at(0);
                entries.push_back({ref.position.group,
                                   {ref.page.pool, ref.page.slot, ref.page.generation, ref.page.hold},
                                   segment.spec,
                                   segment.location,
                                   read ? Json::parse(segment.verification) : Json(nullptr)});
            }
            commands.push_back({rank.participant, std::move(entries)});
        }
        const Json id        = {work.id.instance, work.id.operation};
        const auto remaining = std::chrono::duration_cast<Ms>(work.deadline - Clock::now()).count();
        if (remaining <= 0)
            return false;
        const auto replies = Metadata::invokePayload(callback_,
                                                     {{"op", read ? "read" : "write"},
                                                      {"id", id},
                                                      {"parent", {parent_.instance, parent_.operation}},
                                                      {"budget_ms", remaining},
                                                      {"ranks", std::move(commands)}});
        if (!replies.is_array() || replies.size() != work.ranks.size())
            throw BufferOwnershipUnknown("Missing KVCM rank receipts");
        for (size_t index = 0; index < work.ranks.size(); ++index) {
            const auto& rank  = work.ranks[index];
            const auto& reply = replies.at(index);
            if (reply.at("id") != id || reply.at("rank") != rank.participant)
                throw BufferOwnershipUnknown("KVCM rank receipt belongs to another operation");
            const bool                     safe   = reply.at("safe").get<bool>();
            const bool                     failed = reply.at("failed").get<bool>();
            rtp_llm::StoragePayloadReceipt receipt{
                work.id, rank.participant, failed ? BTC_FAILED : BTC_SUCCESS, safe, {}};
            if (!read && safe && !failed) {
                try {
                    const auto& written = reply.at("written");
                    for (const auto& segment : rank.segments) {
                        const auto& value = written.at(segment.spec);
                        receipt.written.push_back({value.at(0).get<std::string>(), value.at(1).dump()});
                    }
                } catch (const Json::exception&) {
                    receipt.result = BTC_FAILED;
                    receipt.written.clear();
                }
            }
            receive(std::move(receipt));
        }
        return true;
    }
    void shutdown() noexcept override {}

private:
    PayloadCallback callback_;
    btc_operation   parent_;
};

class HostStorageDriver {
public:
    HostStorageDriver(Metadata& metadata, Json layout, PayloadCallback payload):
        meta_(metadata),
        payload_(payload),
        verify_existing_(layout.at("verify_existing").get<bool>()),
        transfer_budget_(layout.at("budget_ms").get<int64_t>()),
        write_budget_(layout.at("write_budget_ms").get<int64_t>()) {
        for (const auto& item : layout.at("specs"))
            specs_[item.at(0).get<uint32_t>()].emplace_back(item.at(1).get<uint32_t>(), item.at(2).get<std::string>());
    }

    void execute(const btc_work& work, btc_storage_reply_fn reply, void* sink) {
        if (work.kind == BTC_WORK_REMOTE_QUERY) {
            Json rows = Json::array();
            for (size_t i = 0; i < work.page_count; ++i) {
                const auto& p = work.pages[i];
                rows.push_back({p.position.group, sdkKey(p.key), hexKey(p.key)});
            }
            const auto                     found = meta_.describe(rows);
            std::vector<btc_remote_object> objects;
            for (const auto& entry : found) {
                const auto& proof = entry.at(1).get_ref<const std::string&>();
                objects.push_back({work.pages[entry.at(0).get<size_t>()].position, {proof.data(), proof.size()}});
            }
            reply(sink, BTC_SUCCESS, 1, objects.data(), objects.size());
            return;
        }
        if (work.kind == BTC_WORK_REMOTE_TO_HOST) {
            std::map<uint32_t, rtp_llm::RankStorageTransfer> ranks;
            for (size_t i = 0; i < work.page_count; ++i) {
                const auto& p     = work.pages[i];
                const auto* begin = static_cast<const char*>(p.remote.data);
                const auto  proof = Json::parse(begin, begin + p.remote.size);
                if (proof.at(0) != p.position.group || proof.at(1) != hexKey(p.key) || p.target_count != 1)
                    throw std::invalid_argument("KVCM read descriptor does not identify the bound Host page");
                addSegments(ranks, p.position, p.target[0], proof.at(2), true);
            }
            auto result = dispatch(work, ranks, Clock::now() + transfer_budget_);
            reply(sink, result.is_null() ? BTC_FAILED : BTC_SUCCESS, 1, nullptr, 0);
            return;
        }
        throw std::invalid_argument("Unsupported KVCM Host query/read work");
    }

    void prepareWrite(const btc_work&             work,
                      btc_storage_reply_fn        reply,
                      void*                       sink,
                      btc_storage_publication_v1& publication) {
        auto  batch   = std::make_unique<std::vector<Metadata::Publication>>();
        auto* records = batch.get();
        publication   = {batch.release(),
                         [](void* ctx, uint32_t publish) -> btc_result {
                           try {
                               return Metadata::finishPublications(
                                          *static_cast<std::vector<Metadata::Publication>*>(ctx), publish) ?
                                            BTC_SUCCESS :
                                            BTC_FAILED;
                           } catch (...) {
                               return BTC_FAILED;
                           }
                       },
                         [](void* ctx) { delete static_cast<std::vector<Metadata::Publication>*>(ctx); }};
        bool success  = true;
        for (size_t i = 0; i < work.page_count; ++i) {
            const auto& p = work.pages[i];
            if (p.source_count != 1)
                throw std::invalid_argument("KVCM write requires one Host page");
            const auto deadline = Clock::now() + write_budget_;
            const bool prepared = meta_.prepareGroup(
                p.position.group,
                sdkKey(p.key),
                verify_existing_,
                [&](const Json& command) {
                    if (command.at("op") == "digest")
                        return sourceDigests(work.id, p);
                    std::map<uint32_t, rtp_llm::RankStorageTransfer> ranks;
                    addSegments(ranks, p.position, p.source[0], command.at("uris"), false);
                    return dispatch(work, ranks, deadline);
                },
                *records);
            success = success && prepared;
        }
        reply(sink, success ? BTC_SUCCESS : BTC_FAILED, 1, nullptr, 0);
    }

private:
    static std::string hexKey(btc_bytes key) {
        static constexpr char digits[] = "0123456789abcdef";
        const auto*           bytes    = static_cast<const uint8_t*>(key.data);
        std::string           output;
        output.reserve(key.size * 2);
        for (size_t i = 0; i < key.size; ++i) {
            output.push_back(digits[bytes[i] >> 4]);
            output.push_back(digits[bytes[i] & 15]);
        }
        return output;
    }
    static int64_t sdkKey(btc_bytes key) {
        const auto* bytes = static_cast<const uint8_t*>(key.data);
        uint64_t    bits  = 0;
        for (size_t i = key.size > 8 ? key.size - 8 : 0; i < key.size; ++i)
            bits = (bits << 8) | bytes[i];
        int64_t index;
        std::memcpy(&index, &bits, sizeof(index));
        return index;
    }

    void addSegments(std::map<uint32_t, rtp_llm::RankStorageTransfer>& ranks,
                     btc_position                                      position,
                     btc_page                                          page,
                     const Json&                                       locations,
                     bool                                              read) {
        for (const auto& [rank, name] : specs_.at(position.group)) {
            if (!read && !locations.contains(name))
                continue;  // StartWrite only allocated a subset.
            std::string uri, verification;
            if (read) {
                uri          = locations.at(name).at(0).get<std::string>();
                verification = locations.at(name).at(1).dump();
            } else {
                uri = locations.at(name).get<std::string>();
            }
            auto& command       = ranks[rank];
            command.participant = rank;
            command.segments.push_back({std::move(uri), name, {{name, position, page}}, std::move(verification)});
        }
    }

    Json sourceDigests(btc_operation parent, const btc_work_page& item) {
        const auto&              p = item.source[0];
        std::map<uint32_t, Json> by_rank;
        for (const auto& [rank, spec] : specs_.at(item.position.group))
            by_rank[rank].push_back({item.position.group, {p.pool, p.slot, p.generation, p.hold}, spec});
        Json ranks = Json::array();
        for (const auto& [rank, entries] : by_rank)
            ranks.push_back({rank, entries});
        const Json id      = {parent.instance, ++transfer_sequence_};
        const auto replies = Metadata::invokePayload(payload_,
                                                     {{"op", "source_digest"},
                                                      {"id", id},
                                                      {"parent", {parent.instance, parent.operation}},
                                                      {"budget_ms", transfer_budget_.count()},
                                                      {"ranks", std::move(ranks)}});
        if (replies.size() != by_rank.size())
            throw BufferOwnershipUnknown("Missing KVCM source checksum receipt");
        Json   digests  = Json::object();
        size_t i        = 0;
        bool   complete = true;
        for (const auto& [rank, entries] : by_rank) {
            const auto& reply = replies.at(i++);
            if (reply.at("id") != id || reply.at("rank") != rank || !reply.at("safe").get<bool>())
                throw BufferOwnershipUnknown("KVCM source checksum has no matching safe receipt");
            if (reply.at("failed").get<bool>()) {
                complete = false;
            } else {
                for (const auto& entry : entries) {
                    const auto name = entry.at(2).get<std::string>();
                    digests[name]   = reply.at("digests").at(name);
                }
            }
        }
        return complete ? digests : Json(nullptr);
    }

    Json dispatch(const btc_work&                                   work,
                  std::map<uint32_t, rtp_llm::RankStorageTransfer>& ranks,
                  Clock::time_point                                 deadline) {
        rtp_llm::StorageTransfer transfer{{work.id.instance, ++transfer_sequence_}, work.kind, deadline, {}};
        std::map<uint32_t, std::vector<std::string>> names;
        for (auto& [id, rank] : ranks) {
            for (const auto& segment : rank.segments)
                names[id].push_back(segment.spec);
            transfer.ranks.push_back(std::move(rank));
        }
        kvcm::WorkerPayloadProof proof;
        Json                     written = Json::object();
        size_t                   replies = 0;
        auto executor   = rtp_llm::makeStorageTransferExecutor(std::make_shared<HostRankChannel>(payload_, work.id));
        const bool sent = executor->submit(std::move(transfer), [&](rtp_llm::StoragePayloadReceipt receipt) {
            ++replies;
            proof.observe(receipt.safe, receipt.result == BTC_SUCCESS, receipt.result != BTC_SUCCESS);
            for (size_t i = 0; i < receipt.written.size(); ++i) {
                const auto& item                             = receipt.written[i];
                const auto  digests                          = Json::parse(item.verification);
                written[names.at(receipt.participant).at(i)] = Json::array({item.location, digests});
            }
        });
        if (!sent)
            return nullptr;
        if (replies != ranks.size() || proof.result() == kvcm::WorkerPayloadProof::Result::UNKNOWN)
            throw BufferOwnershipUnknown("KVCM Host transfer has unconfirmed participants");
        return proof.result() == kvcm::WorkerPayloadProof::Result::SUCCESS ? written : Json(nullptr);
    }

    Metadata&                                                         meta_;
    PayloadCallback                                                   payload_;
    std::map<uint32_t, std::vector<std::pair<uint32_t, std::string>>> specs_;
    bool                                                              verify_existing_;
    Ms                                                                transfer_budget_, write_budget_;
    uint64_t                                                          transfer_sequence_ = 0;
};

thread_local std::string last_error;

template<typename Result, typename Function>
Result ffi(Function&& function, Result failure, Result unknown) noexcept {
    try {
        last_error.clear();
        return function();
    } catch (const BufferOwnershipUnknown& error) {
        last_error = error.what();
        return unknown;
    } catch (const std::exception& error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown native BTC KVCM failure";
    }
    return failure;
}

void reply(char** output, const Json& value) {
    const auto text  = value.dump();
    auto*      bytes = static_cast<char*>(std::malloc(text.size() + 1));
    if (!bytes) {
        throw std::bad_alloc();
    }
    std::memcpy(bytes, text.c_str(), text.size() + 1);
    *output = bytes;
}
}  // namespace

#define BTC_KVCM_API extern "C" __attribute__((visibility("default")))

BTC_KVCM_API const char* btc_kvcm_last_error() noexcept {
    return last_error.c_str();
}

BTC_KVCM_API void btc_kvcm_free(void* result) noexcept {
    std::free(result);
}

BTC_KVCM_API void* btc_kvcm_create_metadata(const char* config) noexcept {
    return ffi<void*>([&] { return new Metadata(Json::parse(config)); }, nullptr, nullptr);
}

BTC_KVCM_API void btc_kvcm_destroy_metadata(void* handle) noexcept {
    delete static_cast<Metadata*>(handle);
}

BTC_KVCM_API int btc_kvcm_metadata(void* handle, const char* input, char** output) noexcept {
    return ffi<int>(
        [&] {
            auto&      metadata  = *static_cast<Metadata*>(handle);
            const auto query     = Json::parse(input);
            const auto operation = query.at("op").get<std::string>();
            if (operation == "connect") {
                reply(output, metadata.connect());
            } else if (operation == "proofs") {
                reply(output, metadata.proofs(query.at("items")));
            } else if (operation == "describe") {
                reply(output, metadata.describe(query.at("rows")));
            } else {
                throw std::invalid_argument("unknown BTC KVCM metadata operation");
            }
            return 0;
        },
        -1,
        -2);
}

BTC_KVCM_API int btc_kvcm_write_group(
    void* handle, int64_t group, int64_t key, int verify_existing, PayloadCallback payload) noexcept {
    return ffi<int>(
        [&] {
            std::vector<Metadata::Publication> publications;
            bool                               ready = static_cast<Metadata*>(handle)->prepareGroup(
                group,
                key,
                verify_existing != 0,
                [&](const Json& request) { return Metadata::invokePayload(payload, request); },
                publications);
            return Metadata::finishPublications(publications, ready) ? 1 : 0;
        },
        -1,
        -2);
}

BTC_KVCM_API void* btc_kvcm_create_transfer(void* base, size_t bytes, int fd) noexcept {
    return ffi<void*>([&] { return new HostTransfer(base, bytes, fd); }, nullptr, nullptr);
}

BTC_KVCM_API void* btc_kvcm_bind_driver(void*                  metadata,
                                        const char*            layout,
                                        PayloadCallback        payload,
                                        btc_storage_driver_v1* driver) noexcept {
    return ffi<void*>(
        [&] {
            auto config = Json::parse(layout);
            auto owner  = std::make_unique<HostStorageDriver>(*static_cast<Metadata*>(metadata), config, payload);
            *driver     = {1,
                           owner.get(),
                           [](void* context, const btc_work* work, btc_storage_reply_fn reply, void* sink) {
                           try {
                               static_cast<HostStorageDriver*>(context)->execute(*work, reply, sink);
                           } catch (const BufferOwnershipUnknown&) {
                               reply(sink, BTC_FAILED, 0, nullptr, 0);
                           } catch (const std::exception&) {
                               reply(sink, BTC_FAILED, 1, nullptr, 0);
                           }
                       },
                           config.at("lookup_timeout_ms").get<uint64_t>(),
                           [](void*                       context,
                          const btc_work*             work,
                          btc_storage_reply_fn        reply,
                          void*                       sink,
                          btc_storage_publication_v1* out) {
                           try {
                               static_cast<HostStorageDriver*>(context)->prepareWrite(*work, reply, sink, *out);
                           } catch (const BufferOwnershipUnknown&) {
                               reply(sink, BTC_FAILED, 0, nullptr, 0);
                           } catch (...) {
                               reply(sink, BTC_FAILED, 1, nullptr, 0);
                           }
                       }};
            return owner.release();
        },
        nullptr,
        nullptr);
}

BTC_KVCM_API void btc_kvcm_destroy_driver(void* driver) noexcept {
    delete static_cast<HostStorageDriver*>(driver);
}

BTC_KVCM_API void btc_kvcm_destroy_transfer(void* handle) noexcept {
    delete static_cast<HostTransfer*>(handle);
}

BTC_KVCM_API int btc_kvcm_transfer(void* handle, const char* input, char** output) noexcept {
    return ffi<int>(
        [&] {
            auto&      transfer  = *static_cast<HostTransfer*>(handle);
            const auto command   = Json::parse(input);
            const auto operation = command.at("op").get<std::string>();
            if (operation == "connect") {
                transfer.connect(command);
                reply(output, nullptr);
            } else if (operation == "read") {
                reply(output, transfer.read(command.at("entries")));
            } else if (operation == "digest") {
                reply(output,
                      transfer.digests(command.at("offset").get<size_t>(),
                                       command.at("rank_bytes").get<std::vector<size_t>>()));
            } else if (operation == "write" || operation == "write_receipt") {
                reply(output,
                      transfer.write(command.at("uri").get<std::string>(),
                                     command.at("offset").get<size_t>(),
                                     command.at("rank_bytes").get<std::vector<size_t>>(),
                                     operation == "write_receipt"));
            } else {
                throw std::invalid_argument("unknown BTC PACE transfer operation");
            }
            return 0;
        },
        -1,
        -2);
}
