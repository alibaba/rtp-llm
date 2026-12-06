#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace rtp_llm::transfer::barex_rdma {

// Bounds outstanding ARPC control RPCs per Decode endpoint. A permit does
// not track or grant ownership of the underlying RDMA buffers.
class RdmaControlRpcWindow {
public:
    using Clock = std::chrono::steady_clock;
    enum class Status { ACQUIRED, CANCELLED, CANCEL_CHECK_FAILED, EXPIRED, QUEUE_FULL, STOPPED };

    class Permit;
    using Callback = std::function<void(Status, std::optional<Permit>)>;

private:
    struct Pending {
        Clock::time_point     deadline;
        std::function<bool()> is_cancelled;
        Callback              callback;
    };

    struct Peer {
        size_t              in_flight = 0;
        std::deque<Pending> pending;
    };

    struct State {
        std::mutex                                                    mutex;
        std::condition_variable                                      ready;
        std::map<std::pair<std::string, uint32_t>, std::shared_ptr<Peer>> peers;
        size_t                                                        pending_count = 0;
        size_t                                                        submits_since_sweep = 0;
        bool                                                          stopping = false;
    };

public:
    class Permit {
    public:
        Permit(Permit&&) noexcept = default;
        ~Permit() { release(); }

        void release() noexcept {
            if (auto state = std::move(state_)) {
                bool has_pending;
                {
                    std::lock_guard<std::mutex> lock(state->mutex);
                    --peer_->in_flight;
                    has_pending = !peer_->pending.empty();
                }
                if (has_pending) {
                    state->ready.notify_one();
                }
            }
        }

    private:
        friend class RdmaControlRpcWindow;
        Permit(std::shared_ptr<State> state, std::shared_ptr<Peer> peer):
            state_(std::move(state)), peer_(std::move(peer)) {}
        std::shared_ptr<State> state_;
        std::shared_ptr<Peer>  peer_;
    };

    explicit RdmaControlRpcWindow(size_t limit, size_t pending_limit):
        limit_(limit), pending_limit_(pending_limit) {}

    ~RdmaControlRpcWindow() { stop(); }

    // Uncongested peers submit on the caller. Congested peers are deferred to
    // the dispatcher so no sender-pool thread waits for a remote callback.
    void submit(const std::string& ip,
                uint32_t port,
                Clock::time_point deadline,
                std::function<bool()> is_cancelled,
                Callback callback) {
        Status status = Status::ACQUIRED;
        std::shared_ptr<Peer> admitted;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            if (state_->stopping) {
                status = Status::STOPPED;
            } else if (const auto failure = cancellationFailure(is_cancelled)) {
                status = *failure;
            } else if (Clock::now() >= deadline) {
                status = Status::EXPIRED;
            } else {
                sweepIdlePeers();
                auto& peer = state_->peers[{ip, port}];
                if (!peer) {
                    peer = std::make_shared<Peer>();
                }
                if (peer->pending.empty() && peer->in_flight < limit_) {
                    ++peer->in_flight;
                    admitted = peer;
                } else if (peer->pending.size() >= pending_limit_) {
                    status = Status::QUEUE_FULL;
                } else {
                    if (!dispatcher_.joinable()) {
                        dispatcher_ = std::thread([this] { dispatch(); });
                    }
                    peer->pending.push_back({deadline, std::move(is_cancelled), std::move(callback)});
                    ++state_->pending_count;
                    state_->ready.notify_one();
                    return;
                }
            }
        }
        invoke(callback, status, std::move(admitted));
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            state_->stopping = true;
        }
        state_->ready.notify_one();
        std::call_once(join_once_, [this] {
            if (dispatcher_.joinable()) {
                dispatcher_.join();
            }
        });
    }

private:
    static std::optional<Status> cancellationFailure(const std::function<bool()>& is_cancelled) noexcept {
        try {
            if (is_cancelled && is_cancelled()) {
                return Status::CANCELLED;
            }
        } catch (...) {
            return Status::CANCEL_CHECK_FAILED;
        }
        return std::nullopt;
    }

    void invoke(const Callback& callback, Status status, std::shared_ptr<Peer> peer) const noexcept {
        try {
            callback(status, peer ? std::optional<Permit>(Permit(state_, std::move(peer))) : std::nullopt);
        } catch (...) {
            // The callback may already have delivered the completion before
            // throwing. Keep dispatching without invoking it again.
            std::fputs("RDMA control RPC callback threw\n", stderr);
        }
    }

    void sweepIdlePeers() {
        if (++state_->submits_since_sweep != 512) {
            return;
        }
        state_->submits_since_sweep = 0;
        for (auto it = state_->peers.begin(); it != state_->peers.end();) {
            if (it->second->in_flight == 0 && it->second->pending.empty()) {
                it = state_->peers.erase(it);
            } else {
                ++it;
            }
        }
    }

    void dispatch() {
        struct Ready {
            Callback              callback;
            Status                status;
            std::shared_ptr<Peer> peer;
        };
        constexpr auto kCancelCheckInterval = std::chrono::milliseconds(1);
        std::vector<Ready> ready;
        auto next_cancel_check = Clock::now();
        std::unique_lock<std::mutex> lock(state_->mutex);
        for (;;) {
            state_->ready.wait(lock, [&] { return state_->stopping || state_->pending_count != 0; });
            if (state_->stopping && state_->pending_count == 0) {
                return;
            }

            const auto now = Clock::now();
            const bool check_deferred = state_->stopping || now >= next_cancel_check;
            if (check_deferred) {
                next_cancel_check = now + kCancelCheckInterval;
            }
            const auto deferredFailure = [&](const Pending& pending) -> std::optional<Status> {
                if (state_->stopping) {
                    return Status::STOPPED;
                }
                if (const auto failure = cancellationFailure(pending.is_cancelled)) {
                    return failure;
                }
                if (now >= pending.deadline) {
                    return Status::EXPIRED;
                }
                return std::nullopt;
            };
            for (auto& [_, peer] : state_->peers) {
                auto& queue = peer->pending;
                if (check_deferred) {
                    const auto expired = std::remove_if(queue.begin(), queue.end(), [&](Pending& pending) {
                        const auto failure = deferredFailure(pending);
                        if (!failure) {
                            return false;
                        }
                        ready.push_back({std::move(pending.callback), *failure, nullptr});
                        --state_->pending_count;
                        return true;
                    });
                    queue.erase(expired, queue.end());
                }
                // Take one FIFO entry per peer so a busy endpoint cannot
                // monopolize the dispatcher.
                if (!queue.empty() && peer->in_flight < limit_) {
                    auto& pending = queue.front();
                    const auto failure = deferredFailure(pending);
                    if (failure) {
                        ready.push_back({std::move(pending.callback), *failure, nullptr});
                    } else {
                        ++peer->in_flight;
                        ready.push_back({std::move(pending.callback), Status::ACQUIRED, peer});
                    }
                    queue.pop_front();
                    --state_->pending_count;
                }
            }
            if (ready.empty()) {
                // Cancellation flags do not signal the dispatcher. This wait
                // only applies when there are deferred submissions.
                state_->ready.wait_until(lock, next_cancel_check);
                continue;
            }
            lock.unlock();
            for (auto& entry : ready) {
                invoke(entry.callback, entry.status, std::move(entry.peer));
            }
            ready.clear();
            lock.lock();
        }
    }

    const size_t           limit_;
    const size_t           pending_limit_;
    std::shared_ptr<State> state_ = std::make_shared<State>();
    std::thread            dispatcher_;
    std::once_flag         join_once_;
};

}  // namespace rtp_llm::transfer::barex_rdma
