#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

namespace rtp_llm::transfer::barex_rdma {

// Bounds outstanding ARPC control RPCs per Decode endpoint. A permit does
// not track or grant ownership of the underlying RDMA buffers.
class RdmaControlRpcWindow {
    struct Peer {
        std::atomic<size_t>     in_flight{0};
        std::mutex              wait_mutex;
        std::condition_variable returned;
    };

public:
    using Clock = std::chrono::steady_clock;
    enum class Status { ACQUIRED, CANCELLED, EXPIRED };

    class Permit {
    public:
        Permit(Permit&&) noexcept = default;
        ~Permit() { release(); }

        void release() noexcept {
            if (auto peer = std::move(peer_)) {
                peer->in_flight.fetch_sub(1, std::memory_order_relaxed);
                // The RPC callback never needs the sender's wait mutex.
                peer->returned.notify_one();
            }
        }

    private:
        friend class RdmaControlRpcWindow;
        explicit Permit(std::shared_ptr<Peer> peer): peer_(std::move(peer)) {}
        std::shared_ptr<Peer> peer_;
    };

    struct Acquisition {
        std::optional<Permit> permit;
        Status                status;
    };

    explicit RdmaControlRpcWindow(size_t limit): limit_(limit) {}

    Acquisition acquire(const std::string&           ip,
                        uint32_t                     port,
                        Clock::time_point            deadline,
                        const std::function<bool()>& is_cancelled) {
        std::shared_ptr<Peer> peer;
        {
            std::lock_guard<std::mutex> lock(peers_mutex_);
            if (++acquisitions_since_sweep_ == 512) {
                acquisitions_since_sweep_ = 0;
                for (auto it = peers_.begin(); it != peers_.end();) {
                    // Unused peers have no permit or waiting sender holding
                    // their state. Keep one window for every active peer.
                    if (it->second.use_count() == 1) {
                        it = peers_.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            auto& entry = peers_[{ip, port}];
            if (!entry) {
                entry = std::make_shared<Peer>();
            }
            peer = entry;
        }
        for (;;) {
            if (is_cancelled && is_cancelled()) {
                return {std::nullopt, Status::CANCELLED};
            }
            std::unique_lock<std::mutex> lock(peer->wait_mutex);
            const auto                   now = Clock::now();
            if (now >= deadline) {
                return {std::nullopt, Status::EXPIRED};
            }
            if (peer->in_flight.load(std::memory_order_relaxed) < limit_) {
                // Only acquisition increments the counter, under wait_mutex.
                peer->in_flight.fetch_add(1, std::memory_order_relaxed);
                return {Permit(std::move(peer)), Status::ACQUIRED};
            }
            // Cancellation does not signal this CV. A bounded wait also
            // covers a permit notification that races with entering the wait.
            peer->returned.wait_until(lock, std::min(deadline, now + std::chrono::milliseconds(5)));
        }
    }

private:
    const size_t                                                    limit_;
    std::mutex                                                      peers_mutex_;
    size_t                                                          acquisitions_since_sweep_ = 0;
    std::map<std::pair<std::string, uint32_t>, std::shared_ptr<Peer>> peers_;
};

}  // namespace rtp_llm::transfer::barex_rdma
