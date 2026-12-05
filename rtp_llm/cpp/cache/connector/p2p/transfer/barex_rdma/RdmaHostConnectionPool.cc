#include "rtp_llm/cpp/cache/connector/p2p/transfer/barex_rdma/RdmaHostConnectionPool.h"

#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace transfer {
namespace barex_rdma {

RdmaHostConnectionPool::RdmaHostConnectionPool(const std::string& ip, uint32_t port, uint32_t pool_size):
    ip_(ip), port_(port), pool_size_(pool_size), connections_(pool_size) {}

ConnectionSelection RdmaHostConnectionPool::selectConnection(
    const std::shared_ptr<IRdmaMemoryManager>&        memory_manager,
    const std::shared_ptr<kmonitor::MetricsReporter>& metrics_reporter) {
    // A retired connection can invoke pending read callbacks in its destructor.
    std::shared_ptr<RdmaConnection> retired;
    std::lock_guard<std::mutex> lock(mutex_);
    if (connections_.empty()) {
        return {};
    }

    const size_t first = round_robin_idx_++ % connections_.size();
    const auto&  preferred = connections_[first];
    if (preferred && preferred->getState() == RdmaConnectionState::CONNECTED) {
        return {preferred, nullptr};
    }

    std::shared_ptr<RdmaConnection> ready;
    std::shared_ptr<RdmaConnection> connecting;
    size_t vacant = connections_.size();
    for (size_t offset = 0; offset < connections_.size(); ++offset) {
        const size_t index = (first + offset) % connections_.size();
        const auto&  connection = connections_[index];
        const auto   state = connection ? connection->getState() : RdmaConnectionState::FAILED;
        if (state == RdmaConnectionState::CONNECTED && !ready) {
            ready = connection;
        } else if (state == RdmaConnectionState::CONNECTING) {
            connecting = connection;
        } else if (state == RdmaConnectionState::FAILED && vacant == connections_.size()) {
            vacant = index;
        }
    }
    if (connecting || vacant == connections_.size()) {
        return {ready ? ready : connecting, nullptr};
    }

    // Reserving under the same lock as selection prevents two callers from
    // opening different empty slots while the peer has no working connection.
    auto candidate = std::make_shared<RdmaConnection>(memory_manager, ip_, port_, metrics_reporter);
    retired = std::move(connections_[vacant]);
    connections_[vacant] = candidate;
    RTP_LLM_LOG_DEBUG("rdma host connection pool reserved connection[%zu] to %s:%u", vacant, ip_.c_str(), port_);
    return {ready ? ready : candidate, candidate};
}

void RdmaHostConnectionPool::closeConnecting() {
    std::vector<std::shared_ptr<RdmaConnection>> snapshot;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        snapshot = connections_;
    }
    for (const auto& connection : snapshot) {
        if (connection && connection->getState() == RdmaConnectionState::CONNECTING) {
            connection->close();
        }
    }
}

void RdmaHostConnectionPool::sweepAllConnections() {
    std::vector<std::shared_ptr<RdmaConnection>> snapshot;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& conn : connections_) {
            if (conn) {
                snapshot.push_back(conn);
            }
        }
    }
    for (auto& conn : snapshot) {
        conn->sweepExpiredPendingRequests();
    }
}

}  // namespace barex_rdma
}  // namespace transfer
}  // namespace rtp_llm
