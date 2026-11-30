#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorResourceStore.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include <algorithm>
#include <limits>

namespace {

bool validDeadline(int64_t deadline_ms) {
    return deadline_ms > 0 && deadline_ms != std::numeric_limits<int64_t>::max();
}

// Cancellation may enter the registry and stream. Never call it under a store lock.
template<typename Lock>
bool cancellationOutsideLock(Lock& lock, const std::function<bool()>& is_cancelled) {
    if (!is_cancelled) {
        return false;
    }
    lock.unlock();
    bool cancelled;
    try {
        cancelled = is_cancelled();
    } catch (...) {
        lock.lock();
        throw;
    }
    lock.lock();
    return cancelled;
}

// Generic backoff wait: polls `predicate` under `lock`, using `cv` with exponential backoff (capped at 8ms).
//
// Returns true if either `predicate()` or `is_cancelled()` became true before timeout.
// IMPORTANT: Caller must re-check `is_cancelled()` when this function returns true to distinguish
// between "predicate satisfied" vs "operation cancelled". Return value `false` always means timeout.
template<typename Lock>
bool waitWithBackoff(Lock&                                 lock,
                     std::condition_variable&              cv,
                     std::chrono::system_clock::time_point timeout_tp,
                     const std::function<bool()>&          predicate,
                     const std::function<bool()>&          is_cancelled) {
    int           sleep_ms    = 1;
    constexpr int kBackoffCap = 8;
    while (true) {
        if (cancellationOutsideLock(lock, is_cancelled)) {
            return true;
        }
        if (predicate()) {
            return true;
        }
        const auto now = std::chrono::system_clock::now();
        if (now >= timeout_tp) {
            return false;
        }
        auto next_wake = now + std::chrono::milliseconds(std::min(sleep_ms, kBackoffCap));
        if (next_wake > timeout_tp) {
            next_wake = timeout_tp;
        }
        cv.wait_until(lock, next_wake);
        sleep_ms = std::min(sleep_ms * 2, kBackoffCap);
    }
}

}  // namespace

namespace rtp_llm {

P2PConnectorResourceStore::P2PConnectorResourceStore(const kmonitor::MetricsReporterPtr& metrics_reporter):
    metrics_reporter_(metrics_reporter) {}

P2PConnectorResourceStore::~P2PConnectorResourceStore() {
    {
        std::lock_guard<std::mutex> lock(resource_map_mutex_);
        stopping_ = true;
        result_store_.stop();
        ++deadline_generation_;
    }
    deadline_cv_.notify_one();
    if (deadline_thread_.joinable()) {
        deadline_thread_.join();
    }
}

bool P2PConnectorResourceStore::init() {
    if (!deadline_thread_.joinable()) {
        deadline_thread_ = std::thread(&P2PConnectorResourceStore::runDeadlineLoop, this);
    }
    return true;
}

P2PConnectorResourceStore::RequestStates::iterator
P2PConnectorResourceStore::findOrCreateRequestLocked(const std::string& unique_key, int64_t deadline_ms) {
    auto it = request_states_.lower_bound(unique_key);
    if (it != request_states_.end() && it->first == unique_key) {
        return it;
    }
    if (request_states_.size() >= request_state_capacity_) {
        return request_states_.end();
    }
    return request_states_.emplace_hint(it, unique_key, RequestState{deadline_ms});
}

int64_t
P2PConnectorResourceStore::requestDeadline(const std::string& unique_key, int64_t timeout_ms, ErrorInfo* error) {
    if (error) {
        *error = ErrorInfo::OkStatus();
    }
    const int64_t now = currentTimeMs();
    if (unique_key.empty() || timeout_ms <= 0 || timeout_ms > std::numeric_limits<int32_t>::max()) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(resource_map_mutex_);
    auto                        it = findOrCreateRequestLocked(unique_key, now + timeout_ms);
    if (it == request_states_.end()) {
        if (error) {
            *error = {ErrorCode::CONCURRENCY_LIMIT_ERROR, "Prefill handoff record capacity exhausted"};
        }
        return 0;
    }
    if (it->second.terminal) {
        return 0;
    }
    it->second.request_registered = true;
    scheduleDeadlineCheckLocked(unique_key, it->second);
    resource_cv_.notify_all();
    return it->second.request_deadline_ms;
}

bool P2PConnectorResourceStore::markRequestRegistered(const std::string& unique_key, int64_t deadline_ms) {
    if (unique_key.empty() || !validDeadline(deadline_ms) || currentTimeMs() >= deadline_ms) {
        return false;
    }
    std::lock_guard<std::mutex> lock(resource_map_mutex_);
    auto                        it = findOrCreateRequestLocked(unique_key, deadline_ms);
    if (it == request_states_.end() || it->second.terminal || currentTimeMs() >= it->second.deadlineMs()
        || it->second.request_deadline_ms != deadline_ms) {
        return false;
    }
    it->second.request_registered = true;
    scheduleDeadlineCheckLocked(unique_key, it->second);
    resource_cv_.notify_all();
    return true;
}

int64_t P2PConnectorResourceStore::waitForRequestDeadline(const std::string&    unique_key,
                                                          int64_t               load_deadline_ms,
                                                          std::function<bool()> is_cancelled) {
    if (unique_key.empty() || !validDeadline(load_deadline_ms)) {
        return 0;
    }
    std::unique_lock<std::mutex> lock(resource_map_mutex_);
    const bool                   ready = waitWithBackoff(
        lock,
        resource_cv_,
        std::chrono::system_clock::time_point(std::chrono::milliseconds(load_deadline_ms)),
        [&]() {
            const auto it = request_states_.find(unique_key);
            return stopping_ || (it != request_states_.end() && (it->second.request_registered || it->second.terminal));
        },
        is_cancelled);
    const bool cancelled = cancellationOutsideLock(lock, is_cancelled);
    if (!ready || cancelled || stopping_ || currentTimeMs() >= load_deadline_ms) {
        return 0;
    }
    const auto it = request_states_.find(unique_key);
    return it != request_states_.end() && it->second.request_registered && !it->second.terminal ?
               it->second.request_deadline_ms :
               0;
}

void P2PConnectorResourceStore::setOnRequestReleased(std::function<void(int64_t, int64_t)> callback) {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    on_request_released_ = std::move(callback);
}

void P2PConnectorResourceStore::notifyRequestReleased(int64_t request_id, int64_t deadline_ms) {
    std::function<void(int64_t, int64_t)> callback;
    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        callback = on_request_released_;
    }
    // Call outside the lock: release hooks may reenter the store.
    if (callback) {
        callback(request_id, deadline_ms);
    }
}

bool P2PConnectorResourceStore::isMarkedCancelled(const std::string& unique_key) const {
    std::lock_guard<std::mutex> lock(resource_map_mutex_);
    auto it = request_states_.find(unique_key);
    return it != request_states_.end() && (it->second.terminal || currentTimeMs() >= it->second.deadlineMs());
}

int64_t P2PConnectorResourceStore::storedRequestDeadlineMs(const std::string& unique_key) const {
    std::lock_guard<std::mutex> lock(resource_map_mutex_);
    auto it = request_states_.find(unique_key);
    return it == request_states_.end() ? -1 : it->second.request_deadline_ms;
}

bool P2PConnectorResourceStore::addResource(const std::shared_ptr<Meta>& meta,
                                          const KVCacheResourcePtr& resource) {
    const auto routing = meta ? meta->p2pRouting() : std::nullopt;
    if (!routing || routing->unique_key.empty() || !validDeadline(routing->deadline_ms) || !resource) {
        RTP_LLM_LOG_WARNING("P2P resource registration rejected, stage=validate request_id=%ld unique_key=%s "
                            "has_routing=%d has_resource=%d deadline_ms=%ld error_code=%d",
                            routing ? routing->request_id : -1, routing ? routing->unique_key.c_str() : "<missing>",
                            static_cast<int>(routing.has_value()), static_cast<int>(resource != nullptr),
                            routing ? routing->deadline_ms : 0,
                            static_cast<int>(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED));
        return false;
    }
    bool accepted = false;
    bool release_layers = false;
    {
        std::lock_guard<std::mutex> lock(resource_map_mutex_);
        if (currentTimeMs() >= routing->deadline_ms) {
            RTP_LLM_LOG_WARNING("P2P resource registration rejected, stage=late_resource request_id=%ld "
                                "unique_key=%s deadline_ms=%ld error_code=%d",
                                routing->request_id, routing->unique_key.c_str(), routing->deadline_ms,
                                static_cast<int>(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED));
            // Late callbacks carry the original deadline. Reject them without
            // recreating state after its terminal record has been collected.
            release_layers = true;
        } else if (auto it = findOrCreateRequestLocked(routing->unique_key, routing->deadline_ms);
                   it != request_states_.end()) {
            auto& state = it->second;
            release_layers = state.terminal || currentTimeMs() >= state.deadlineMs();
            if (!state.terminal && !state.consumed && currentTimeMs() < state.deadlineMs()
                && state.request_deadline_ms == routing->deadline_ms && !resource_map_.count(routing->unique_key)) {
                auto entry = std::make_shared<P2PConnectorResourceEntry>();
                entry->request_id = routing->request_id;
                entry->unique_key = routing->unique_key;
                entry->kv_cache_resource = resource;
                entry->request_deadline_ms = state.request_deadline_ms;
                entry->deadline_ms = state.deadlineMs();
                entry->add_time_us = currentTimeUs();
                resource_map_.emplace(routing->unique_key, std::move(entry));
                accepted = true;
            }
            if (!accepted) {
                RTP_LLM_LOG_WARNING("P2P resource registration rejected, stage=state request_id=%ld unique_key=%s "
                                    "terminal=%d consumed=%d state_deadline_ms=%ld request_deadline_ms=%ld "
                                    "registered_deadline_ms=%ld duplicate_resource=%d error_code=%d",
                                    routing->request_id, routing->unique_key.c_str(), static_cast<int>(state.terminal),
                                    static_cast<int>(state.consumed), state.deadlineMs(), routing->deadline_ms,
                                    state.request_deadline_ms, static_cast<int>(resource_map_.count(routing->unique_key)),
                                    static_cast<int>(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED));
            }
            scheduleDeadlineCheckLocked(routing->unique_key, state);
        } else {
            release_layers = true;
        }
    }
    if (release_layers) {
        notifyRequestReleased(routing->request_id, routing->deadline_ms);
    }
    resource_cv_.notify_all();
    return accepted;
}

void P2PConnectorResourceStore::markCancelled(const std::string& unique_key, int64_t request_deadline_ms) {
    markTerminal(unique_key, request_deadline_ms, TerminalReason::CANCELLED);
}

void P2PConnectorResourceStore::markTerminal(const std::string& unique_key,
                                             int64_t request_deadline_ms,
                                             TerminalReason reason) {
    std::optional<int64_t>                                    request_id;
    std::optional<PrefillResultStore::SideChannelData> retired;
    {
        std::lock_guard<std::mutex> lock(resource_map_mutex_);
        auto it = request_states_.find(unique_key);
        if (it == request_states_.end()) {
            // StartLoad may fail, time out or be cancelled before any matching
            // GenerateStream arrives. An unregistered caller has no deadline
            // assigned by Prefill and must not allocate a terminal record.
            if (reason != TerminalReason::COMPLETED && !validDeadline(request_deadline_ms)) {
                return;
            }
            // StartLoad may end before GenerateStream registers its deadline.
            it = findOrCreateRequestLocked(unique_key, request_deadline_ms);
            if (it == request_states_.end()) {
                return;
            }
        }
        if (!it->second.terminal) {
            it->second.terminal = true;
            it->second.terminal_expire_at_ms = currentTimeMs() + kTombstoneRetentionMs;
        }
        // request_states_ owns the replay fence; retire the payload row now.
        retired             = result_store_.eraseRequest(unique_key);
        request_deadline_ms = it->second.request_deadline_ms;
        auto resource = resource_map_.find(unique_key);
        if (resource != resource_map_.end()) {
            request_id = resource->second->request_id;
            reportMetrics(reason == TerminalReason::TIMED_OUT,
                          reason == TerminalReason::CANCELLED,
                          resource->second->add_time_us);
            resource_map_.erase(resource);
        }
        scheduleDeadlineCheckLocked(unique_key, it->second);
    }
    retired.reset();
    resource_cv_.notify_all();
    if (request_id.has_value()) {
        notifyRequestReleased(*request_id, request_deadline_ms);
    }
}

std::shared_ptr<P2PConnectorResourceEntry> P2PConnectorResourceStore::waitAndStealResource(
    const std::string& unique_key, int64_t deadline_ms, int64_t request_deadline_ms,
    std::function<bool()> is_cancelled) {
    if (!validDeadline(request_deadline_ms) || !validDeadline(deadline_ms)
        || deadline_ms > request_deadline_ms || currentTimeMs() >= deadline_ms) {
        return nullptr;
    }
    const auto start_time_us = currentTimeUs();
    std::unique_lock<std::mutex> lock(resource_map_mutex_);
    auto                         it = findOrCreateRequestLocked(unique_key, request_deadline_ms);
    if (it == request_states_.end()) {
        return nullptr;
    }
    auto& state = it->second;
    if (state.terminal || state.consumed || state.request_deadline_ms != request_deadline_ms) {
        return nullptr;
    }
    state.load_deadline_ms = state.load_deadline_ms > 0 ? std::min(state.load_deadline_ms, deadline_ms) : deadline_ms;
    auto resource = resource_map_.find(unique_key);
    if (resource != resource_map_.end()) {
        resource->second->deadline_ms = state.deadlineMs();
    }
    scheduleDeadlineCheckLocked(unique_key, state);
    resource_cv_.notify_all();
    // Re-find state on each wake: the scanner may remove an expired request.
    const auto stopped = [&]() {
        auto current = request_states_.find(unique_key);
        return current == request_states_.end() || current->second.terminal || current->second.consumed
               || currentTimeMs() >= current->second.deadlineMs();
    };
    const auto ready = waitWithBackoff(lock, resource_cv_,
        std::chrono::system_clock::time_point(std::chrono::milliseconds(deadline_ms)),
        [&]() { return stopped() || resource_map_.count(unique_key); }, is_cancelled);
    const bool cancelled = cancellationOutsideLock(lock, is_cancelled);
    if (!ready || cancelled || stopped() || !resource_map_.count(unique_key)) {
        reportMetrics(!ready, cancelled, start_time_us);
        return nullptr;
    }
    auto entry = resource_map_.at(unique_key);
    auto& current = request_states_.at(unique_key);
    current.consumed = true;
    entry->deadline_ms = current.deadlineMs();
    resource_map_.erase(unique_key);
    reportMetrics(false, false, entry->add_time_us);
    resource_cv_.notify_all();
    return entry;
}

void P2PConnectorResourceStore::checkTimeout(int64_t now_ms) {
    std::vector<std::pair<int64_t, int64_t>>                released;
    std::vector<PrefillResultStore::SideChannelData> retired;
    {
        std::lock_guard<std::mutex> lock(resource_map_mutex_);
        while (!deadline_index_.empty() && deadline_index_.begin()->first <= now_ms) {
            const auto it = request_states_.find(deadline_index_.begin()->second);
            deadline_index_.erase(deadline_index_.begin());
            if (it == request_states_.end()) {
                continue;
            }
            auto& state = it->second;
            state.scheduled_deadline_ms = 0;
            if (!state.terminal) {
                state.terminal = true;
                state.terminal_expire_at_ms = now_ms + kTombstoneRetentionMs;
                if (auto data = result_store_.eraseRequest(it->first)) {
                    retired.push_back(std::move(*data));
                }
                auto resource = resource_map_.find(it->first);
                if (resource != resource_map_.end()) {
                    released.emplace_back(resource->second->request_id, state.request_deadline_ms);
                    reportMetrics(true, false, resource->second->add_time_us);
                    resource_map_.erase(resource);
                }
            }
            if (now_ms >= state.terminal_expire_at_ms) {
                request_states_.erase(it);
            } else {
                // Resources still expire at the original phase deadline. Only
                // the lightweight terminal record receives the extra hour.
                scheduleDeadlineCheckLocked(it->first, state);
            }
        }
        if (metrics_reporter_) {
            auto collector                       = std::make_shared<P2PConnectorMetricsCollector>();
            collector->stream_store_stream_count = resource_map_.size();
            metrics_reporter_->report<P2PConnectorMetrics, P2PConnectorMetricsCollector>(nullptr, collector.get());
        }
    }
    retired.clear();
    resource_cv_.notify_all();
    for (const auto& [request_id, request_deadline_ms] : released) {
        notifyRequestReleased(request_id, request_deadline_ms);
    }
}

void P2PConnectorResourceStore::scheduleDeadlineCheckLocked(const std::string& unique_key, RequestState& state) {
    if (!state.terminal) {
        result_store_.updateDeadline(unique_key, state.deadlineMs());
    }
    const int64_t deadline_ms = state.terminal ? state.terminal_expire_at_ms : state.deadlineMs();
    if (state.scheduled_deadline_ms == deadline_ms) {
        return;
    }
    const auto previous_deadline = nextDeadlineMsLocked();
    if (state.scheduled_deadline_ms > 0) {
        deadline_index_.erase({state.scheduled_deadline_ms, unique_key});
    }
    deadline_index_.emplace(deadline_ms, unique_key);
    state.scheduled_deadline_ms = deadline_ms;
    if (previous_deadline != nextDeadlineMsLocked()) {
        ++deadline_generation_;
        deadline_cv_.notify_one();
    }
}

std::optional<int64_t> P2PConnectorResourceStore::nextDeadlineMsLocked() const {
    if (deadline_index_.empty()) {
        return std::nullopt;
    }
    return deadline_index_.begin()->first;
}

void P2PConnectorResourceStore::runDeadlineLoop() {
    while (true) {
        checkTimeout(currentTimeMs());

        std::unique_lock<std::mutex> lock(resource_map_mutex_);
        if (stopping_) {
            return;
        }
        const uint64_t observed_generation = deadline_generation_;
        const auto     next_deadline_ms    = nextDeadlineMsLocked();
        if (!next_deadline_ms) {
            deadline_cv_.wait(lock, [this, observed_generation]() {
                return stopping_ || deadline_generation_ != observed_generation;
            });
        } else {
            deadline_cv_.wait_until(
                lock,
                std::chrono::system_clock::time_point(std::chrono::milliseconds(*next_deadline_ms)),
                [this, observed_generation]() { return stopping_ || deadline_generation_ != observed_generation; });
        }
    }
}

void P2PConnectorResourceStore::publishPrefillPayload(const std::string&                           unique_key,
                                                       int64_t                                      request_deadline_ms,
                                                       PrefillResultStore::SideChannelData&& data) {
    if (!validDeadline(request_deadline_ms) || currentTimeMs() >= request_deadline_ms) {
        return;
    }
    std::optional<PrefillResultStore::SideChannelData> retired;
    {
        std::lock_guard<std::mutex> lock(resource_map_mutex_);
        if (currentTimeMs() >= request_deadline_ms) {
            return;
        }
        auto it = findOrCreateRequestLocked(unique_key, request_deadline_ms);
        if (it == request_states_.end()) {
            return;
        }
        auto& state = it->second;
        scheduleDeadlineCheckLocked(unique_key, state);
        if (state.terminal || currentTimeMs() >= state.deadlineMs()
            || state.request_deadline_ms != request_deadline_ms) {
            return;
        }
        retired = result_store_.publishPrefillPayload(unique_key, std::move(data));
    }
    resource_cv_.notify_all();
}

bool P2PConnectorResourceStore::takePrefillPayload(
    const std::string& unique_key, PrefillResultStore::SideChannelData& out_data) {
    std::optional<PrefillResultStore::SideChannelData> consumed;
    {
        std::lock_guard<std::mutex> lock(resource_map_mutex_);
        auto                        it = request_states_.find(unique_key);
        if (it == request_states_.end() || it->second.terminal || currentTimeMs() >= it->second.deadlineMs()) {
            return false;
        }
        consumed = result_store_.takePrefillPayload(unique_key);
        if (!consumed) {
            return false;
        }
    }
    // Replacing an existing output may free its tensors; do that outside the store lock.
    out_data = std::move(*consumed);
    return true;
}

void P2PConnectorResourceStore::clearPrefillPayload(const std::string& unique_key) {
    std::optional<PrefillResultStore::SideChannelData> retired;
    {
        std::lock_guard<std::mutex> lock(resource_map_mutex_);
        auto                        it = request_states_.find(unique_key);
        if (it != request_states_.end()) {
            retired = result_store_.clearPrefillPayload(unique_key);
        }
    }
}

bool P2PConnectorResourceStore::waitPrefillPayloadReady(const std::string& unique_key, int64_t deadline_ms,
                                                   std::function<bool()> is_cancelled) {
    return result_store_.waitPrefillPayloadReady(unique_key, deadline_ms, std::move(is_cancelled));
}

void P2PConnectorResourceStore::reportMetrics(bool timeout, bool cancelled, int64_t wait_start_time_us) {
    if (metrics_reporter_) {
        auto collector                              = std::make_shared<P2PConnectorMetricsCollector>();
        collector->stream_store_timeout             = timeout;
        collector->stream_store_cancelled           = cancelled;
        collector->stream_store_stream_wait_time_us = currentTimeUs() - wait_start_time_us;
        metrics_reporter_->report<P2PConnectorMetrics, P2PConnectorMetricsCollector>(nullptr, collector.get());
    }
}

void P2PConnectorResourceStore::setLocalIpcPoolHandles(std::vector<P2PCudaIpcPoolHandle> handles) {
    std::lock_guard<std::mutex> lock(ipc_handles_mutex_);
    local_ipc_pool_handles_ = std::move(handles);
}

std::vector<P2PCudaIpcPoolHandle> P2PConnectorResourceStore::getLocalIpcPoolHandles() const {
    std::lock_guard<std::mutex> lock(ipc_handles_mutex_);
    return local_ipc_pool_handles_;
}

void P2PConnectorResourceStore::registerPeerIpcPoolHandles(const std::string&                 peer_id,
                                                           std::vector<P2PCudaIpcPoolHandle> handles) {
    if (peer_id.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(ipc_handles_mutex_);
    peer_ipc_pool_handles_[peer_id] = std::move(handles);
}

std::vector<P2PCudaIpcPoolHandle>
P2PConnectorResourceStore::getPeerIpcPoolHandles(const std::string& peer_id) const {
    std::lock_guard<std::mutex> lock(ipc_handles_mutex_);
    auto                        it = peer_ipc_pool_handles_.find(peer_id);
    if (it == peer_ipc_pool_handles_.end()) {
        return {};
    }
    return it->second;
}

}  // namespace rtp_llm
