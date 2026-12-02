#include "CStorageLayout.h"
#include "KVCMStorageBackend.h"
#include "PolledStorage.h"

namespace rtp_llm::c_api {
namespace {

struct DriverReply {
    btc_result             result   = BTC_FAILED;
    bool                   safe     = false;
    bool                   received = false;
    PolledOutcome::Objects objects;
    std::exception_ptr     error;
};

void receive(void* sink, btc_result result, uint32_t safe, const btc_remote_object* objects, size_t count) noexcept {
    auto& reply = *static_cast<DriverReply*>(sink);
    try {
        if (reply.received || result < BTC_SUCCESS || result > BTC_REJECTED || safe > 1 || (count && !objects))
            throw std::invalid_argument("Invalid storage driver reply");
        reply.received = true;
        reply.result   = result;
        reply.safe     = safe;
        for (size_t i = 0; i < count; ++i) {
            const auto& item = objects[i];
            if (!item.descriptor.size
                || !reply.objects
                        .emplace(Position{item.position.group, item.position.end_token}, copyBytes(item.descriptor))
                        .second)
                throw std::invalid_argument("Invalid storage object descriptor");
        }
    } catch (...) {
        reply.error = std::current_exception();
    }
}

struct DriverPublication {
    explicit DriverPublication(CacheMetricsSnapshot& observer): metrics(observer) {}
    CacheMetricsSnapshot& metrics;
    btc_storage_publication_v1 value{};
    bool                       attempted = false;
    ~DriverPublication() {
        if (value.context)
            value.destroy(value.context);
    }
    void finish(bool publish) {
        if (attempted)
            return;
        if (!value.context) {
            if (publish)
                throw StorageOperationBufferSafeFailure("KVCM write omitted its publication handle");
            return;
        }
        attempted   = true;
        const auto begin = CacheMetricsSnapshot::nowUs();
        auto status = value.finish(value.context, publish);
        if (publish)
            metrics.recordStorage(CacheMetricsSnapshot::StoragePhase::PUBLISH, begin, status == BTC_SUCCESS, 0);
        if (publish && status != BTC_SUCCESS)
            throw StorageOperationBufferSafeFailure("KVCM could not confirm the written replica");
    }
};

class DriverStorage final: public KVCMStorageBackend {
public:
    DriverStorage(btc_cache& cache, const btc_storage_driver_v1& driver):
        KVCMStorageBackend(makeStorageTaskQueue(1, 0), nullptr, -1, std::nullopt),
        cache_(cache),
        driver_(driver),
        layout_(cache) {
        if (!init(layout_.bind()))
            throw std::runtime_error("Could not start storage driver queue");
    }
    bool supportsWriteTier(Tier tier) const noexcept override {
        return tier == Tier::HOST;
    }

    void released(uint64_t id) {
        std::function<void()> settle;
        {
            std::lock_guard lock(mutex_);
            auto            found = payloads_.find(id);
            if (found == payloads_.end())
                return;
            found->second.safe = true;
            if (found->second.unknown) {
                settle = std::move(found->second.settle);
                payloads_.erase(found);
            }
        }
        if (settle)
            settle();
    }

private:
    bool initImpl() override {
        return true;
    }

    DriverReply execute(uint64_t                 id,
                        const StorageRequest&    request,
                        btc_work_kind            kind,
                        const PositionMatchMeta* meta        = nullptr,
                        DriverPublication*       publication = nullptr) {
        auto                       pages = layout_.snapshot(request, kind, meta);
        std::vector<btc_work_page> views;
        views.reserve(pages.size());
        for (const auto& page : pages)
            views.push_back({page.position,
                             {page.key.data(), page.key.size()},
                             page.source.data(),
                             page.source.size(),
                             page.target.data(),
                             page.target.size(),
                             {page.remote.data(), page.remote.size()}});
        const btc_work work{{cache_.instance, id},
                            kind,
                            static_cast<uint64_t>(request.request_id.value_or(0)),
                            {cache_.name_space.data(), cache_.name_space.size()},
                            nullptr,
                            0,
                            views.data(),
                            views.size()};
        DriverReply    reply;
        const auto begin = CacheMetricsSnapshot::nowUs();
        if (publication)
            driver_.prepare_write(driver_.context, &work, receive, &reply, &publication->value);
        else
            driver_.execute(driver_.context, &work, receive, &reply);
        const bool lookup = kind == BTC_WORK_REMOTE_QUERY;
        const bool safe = lookup || reply.safe;
        const auto phase = lookup ? CacheMetricsSnapshot::StoragePhase::LOOKUP :
                           publication ? CacheMetricsSnapshot::StoragePhase::PREPARE_WRITE :
                                         CacheMetricsSnapshot::StoragePhase::READ;
        cache_.metrics->recordStorage(phase, begin, reply.received && !reply.error && reply.result == BTC_SUCCESS && safe,
                                      views.size(), safe);
        return reply;
    }

    static void check(const DriverReply& reply) {
        if (reply.error)
            std::rethrow_exception(reply.error);
        if (reply.result == BTC_TIMEOUT)
            throw StorageDeadlineExceeded("Storage driver deadline exceeded");
        if (reply.result != BTC_SUCCESS)
            throw StorageOperationBufferSafeFailure("Storage transaction failed");
    }

    StorageMatchResult lookup(const StorageRequest& request) override {
        auto reply = execute(cache_.transfers->nextOperation(), request, BTC_WORK_REMOTE_QUERY);
        check(reply);
        PositionMatchMeta::Positions positions(request.handles.size());
        for (size_t row = request.local_matched_blocks_num; row < positions.size(); ++row) {
            for (const auto& handle : request.handles[row])
                positions[row].emplace(handle.tag, layout_.position(row, handle));
        }
        auto meta    = std::make_shared<PositionMatchMeta>(std::move(positions), std::move(reply.objects));
        auto matched = coveredPrefix(request, [&](size_t row, const StorageBlockHandle& handle) {
            return meta->descriptor(layout_.position(row, handle)) != nullptr;
        });
        return {matched, std::move(meta)};
    }

    using Finish = std::function<void(Task)>;
    void payload(const StorageRequest&    request,
                 btc_work_kind            kind,
                 const PositionMatchMeta* meta,
                 Finish                   finish,
                 DriverPublication*       publication = nullptr) {
        const uint64_t id = cache_.transfers->nextOperation();
        {
            std::lock_guard lock(mutex_);
            payloads_.emplace(id, Pending{false, false, [finish] {
                                              finish([] {
                                                  throw StorageOperationBufferSafeFailure(
                                                      "Late safe receipt after a failed transfer");
                                              });
                                          }});
        }
        DriverReply reply;
        try {
            reply = execute(id, request, kind, meta, publication);
        } catch (...) {
            std::lock_guard lock(mutex_);
            payloads_.erase(id);
            throw;
        }
        if (reply.safe) {
            {
                std::lock_guard lock(mutex_);
                payloads_.erase(id);
            }
            finish([reply = std::move(reply)] { check(reply); });
            return;
        }
        if (kind == BTC_WORK_REMOTE_TO_HOST && request.prefetch_notice) {
            request.prefetch_notice(true);
        } else if (kind == BTC_WORK_HOST_TO_REMOTE && cache_.native) {
            for (const auto& row : request.handles) {
                if (!row.empty()) {
                    const auto group = layout_.position(0, row.front()).first;
                    cache_.native->notifyRemoteHostPressureFailure(
                        *cache_.groups.at(cache_.groupIndex(group)).set->hostPool());
                    break;
                }
            }
        }
        // The scheduler can fall back now. Both the pages and the native
        // operation are kept alive until the late receipt settles the pin.
        std::function<void()> settle;
        {
            std::lock_guard lock(mutex_);
            auto&           pending = payloads_.at(id);
            pending.unknown         = true;
            if (pending.safe) {
                settle = std::move(pending.settle);
                payloads_.erase(id);
            }
        }
        if (settle)
            settle();
    }
    bool submitRead(const StorageRequest&                           request,
                    const std::shared_ptr<StorageBackendMatchMeta>& meta,
                    ReadReady                                       done) override {
        payload(request,
                BTC_WORK_REMOTE_TO_HOST,
                dynamic_cast<const PositionMatchMeta*>(meta.get()),
                [done = std::move(done)](Task collect) { done({std::move(collect), {}, {}, {}}); });
        return true;
    }
    bool submitWrite(const StorageRequest& request, WriteReady done, WritePinFilter) override {
        auto publication = std::make_shared<DriverPublication>(*cache_.metrics);
        payload(
            request,
            BTC_WORK_HOST_TO_REMOTE,
            nullptr,
            [publication, done = std::move(done)](Task collect) {
                done({std::move(collect),
                      [publication] { publication->finish(true); },
                      [publication] { publication->finish(false); },
                      {},
                      {}});
            },
            publication.get());
        return true;
    }

    struct Pending {
        bool                  safe, unknown;
        std::function<void()> settle;
    };
    std::mutex                  mutex_;
    std::map<uint64_t, Pending> payloads_;
    btc_cache&                  cache_;
    const btc_storage_driver_v1 driver_;
    CStorageLayout              layout_;
};
}  // namespace

std::shared_ptr<StorageBackend> makeDriverStorage(btc_cache& cache, const btc_storage_driver_v1& driver) {
    return std::make_shared<DriverStorage>(cache, driver);
}
void releaseDriverBuffers(StorageBackend& storage, btc_operation operation) {
    static_cast<DriverStorage&>(storage).released(operation.operation);
}
}  // namespace rtp_llm::c_api
