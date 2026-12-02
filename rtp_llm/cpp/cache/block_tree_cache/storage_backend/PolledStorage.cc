#include "PolledStorage.h"

#include "../BlockTreeCacheCInternal.h"
#include "CStorageLayout.h"

#include <algorithm>
#include <atomic>
#include <map>
#include <stdexcept>

namespace rtp_llm::c_api {
namespace {

// Polled operations enqueue value snapshots and do not do I/O on this thread.
// The common backend accounts for admitted work until its last safety receipt.
class PollExecutor final: public StorageTaskQueue {
public:
    bool start() override {
        return true;
    }
    bool submit(Task task, BlockTreeTaskClass) override {
        if (!accepting_.load()) {
            return false;
        }
        task();
        return true;
    }
    bool submitCompletion(Task task) override {
        task();
        return true;
    }
    void shutdown() noexcept override {
        accepting_.store(false);
    }

private:
    std::atomic<bool> accepting_{true};
};

void checkPayload(const PolledOutcome& outcome, bool require_commit) {
    if (outcome.result == BTC_TIMEOUT) {
        throw StorageDeadlineExceeded("remote payload timed out before confirmed completion");
    }
    if (outcome.result != BTC_SUCCESS || (require_commit && !outcome.committed)) {
        throw StorageOperationBufferSafeFailure("remote payload was rejected or failed");
    }
}

class PolledStorage final: public StorageBackend {
public:
    explicit PolledStorage(btc_cache& cache):
        // The external executor supplies both deadline and buffer-safety receipts.
        StorageBackend(std::make_shared<PollExecutor>(), nullptr, -1, std::nullopt), cache_(cache), layout_(cache) {
        if (!StorageBackend::init(layout_.bind())) {
            throw std::runtime_error("could not initialize polled remote storage");
        }
    }

    bool supportsPositionalReplicas() const noexcept override {
        return true;
    }
    bool supportsWriteTier(Tier tier) const noexcept override {
        if (tier != Tier::DEVICE && tier != Tier::HOST) {
            return false;
        }
        return cache_.transfers->supports(tier == Tier::HOST ? BTC_WORK_HOST_TO_REMOTE : BTC_WORK_DEVICE_TO_REMOTE);
    }

protected:
    bool initImpl() override {
        return true;
    }
    StorageMatchResult matchImpl(const StorageRequest& request) override {
        return {request.local_matched_blocks_num, nullptr};
    }

    bool usesAsyncMatch(const StorageRequest&) const noexcept override {
        return cache_.transfers->supports(BTC_WORK_REMOTE_QUERY);
    }

    bool matchAsyncImpl(const StorageRequest& request, MatchCompletion done) override {
        if (!cache_.transfers->supports(BTC_WORK_REMOTE_QUERY)) {
            return false;
        }
        auto pages = layout_.snapshot(request, BTC_WORK_REMOTE_QUERY);
        if (pages.empty()) {
            return false;
        }
        const auto request_id = request.request_id.value_or(0);
        // MatchCompletion retains the original StorageRequest through settlement.
        cache_.transfers->submit(
            BTC_WORK_REMOTE_QUERY,
            request_id,
            std::move(pages),
            [this, &request, request_id, done = std::move(done), reported = std::make_shared<std::atomic<bool>>(false)](
                PolledOutcome outcome) {
                if (reported->exchange(true)) {
                    return;
                }
                if (request.prefetch_notice) {
                    request.prefetch_notice(false);
                } else {
                    cache_.event(request_id, BTC_EVENT_PROGRESS);
                }
                done([this, &request, outcome = std::move(outcome)]() mutable {
                    checkPayload(outcome, false);
                    PositionMatchMeta::Positions positions(request.handles.size());
                    for (size_t row = request.local_matched_blocks_num; row < request.handles.size(); ++row) {
                        for (const auto& handle : request.handles[row]) {
                            positions[row].emplace(handle.tag, layout_.position(row, handle));
                        }
                    }
                    auto match   = std::make_shared<PositionMatchMeta>(std::move(positions), std::move(outcome.objects));
                    auto matched = coveredPrefix(request, [&](size_t row, const StorageBlockHandle& handle) {
                        return match->descriptor(layout_.position(row, handle)) != nullptr;
                    });
                    return StorageMatchResult{matched, std::move(match)};
                });
            });
        return true;
    }

    bool usesAsyncPayload(const StorageRequest&, bool) const noexcept override {
        return true;
    }
    void readImpl(const StorageRequest&, const std::shared_ptr<StorageBackendMatchMeta>&) override {
        throw std::logic_error("polled reads require asynchronous execution");
    }
    bool readAsyncImpl(const StorageRequest&                           request,
                       const std::shared_ptr<StorageBackendMatchMeta>& meta,
                       ReadCompletion                                  done) override {
        const auto kind  = CStorageLayout::payloadTier(request) == Tier::HOST ? BTC_WORK_REMOTE_TO_HOST : BTC_WORK_REMOTE_TO_DEVICE;
        auto       pages = layout_.snapshot(request, kind, dynamic_cast<const PositionMatchMeta*>(meta.get()));
        const auto request_id = request.request_id.value_or(0);
        cache_.transfers->submit(kind,
                                 request_id,
                                 std::move(pages),
                                 [this, kind, request_id, notice = request.prefetch_notice,
                                  done = std::move(done)](PolledOutcome outcome) {
                                     if (!outcome.safe) {
                                         if (kind == BTC_WORK_REMOTE_TO_HOST && notice) {
                                             notice(true);
                                         } else {
                                             cache_.event(request_id, BTC_EVENT_RECOMPUTE);
                                         }
                                         return;
                                     }
                                     done([outcome = std::move(outcome)] { checkPayload(outcome, false); });
                                 });
        return true;
    }

    void writeImpl(const StorageRequest&) override {
        throw std::logic_error("polled writes require asynchronous execution");
    }
    bool startWriteImpl(const StorageRequest& request, WriteCompletion done, WritePinFilter) override {
        const auto kind  = CStorageLayout::payloadTier(request) == Tier::HOST ? BTC_WORK_HOST_TO_REMOTE : BTC_WORK_DEVICE_TO_REMOTE;
        auto       pages = layout_.snapshot(request, kind);
        // Host writeback batches address one physical pool. An unsafe failure
        // wakes cold reads waiting on it, while storage retains the DMA pins.
        const auto pool = kind == BTC_WORK_HOST_TO_REMOTE
                              ? cache_.groups.at(cache_.groupIndex(pages.front().position.group)).set->hostPool()
                              : nullptr;
        cache_.transfers->submit(kind, request.request_id.value_or(0), std::move(pages),
                                 [this, pool, done = std::move(done)](PolledOutcome outcome) {
                                     if (outcome.safe) {
                                         done([outcome = std::move(outcome)](bool) { checkPayload(outcome, true); });
                                     } else if (pool && cache_.native) {
                                         cache_.native->notifyRemoteHostPressureFailure(*pool);
                                     }
                                 });
        return true;
    }

private:
    btc_cache& cache_;
    CStorageLayout layout_;
};

}  // namespace

std::shared_ptr<StorageBackend> makeHostStorage(btc_cache& cache, const btc_config&) {
    const auto& routes = *cache.transfers;
    if (routes.supports(BTC_WORK_REMOTE_QUERY) || routes.supports(BTC_WORK_HOST_TO_REMOTE)
        || routes.supports(BTC_WORK_DEVICE_TO_REMOTE)) {
        return std::make_shared<PolledStorage>(cache);
    }
    return nullptr;
}

}  // namespace rtp_llm::c_api
