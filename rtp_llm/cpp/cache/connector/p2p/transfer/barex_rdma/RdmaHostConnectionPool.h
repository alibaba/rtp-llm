#pragma once

#include <memory>
#include <string>
#include <mutex>
#include "rtp_llm/cpp/cache/connector/p2p/transfer/barex_rdma/RdmaConnection.h"

namespace rtp_llm {
namespace transfer {
namespace barex_rdma {

struct ConnectionSelection {
    std::shared_ptr<RdmaConnection> connection;
    // Only the caller that reserved this slot may start the transport connection.
    std::shared_ptr<RdmaConnection> to_start;
};

/// @brief 管理特定 host:port 的固定大小 RDMA 连接池（Round-Robin 复用，懒创建）
class RdmaHostConnectionPool {
public:
    RdmaHostConnectionPool(const std::string& ip, uint32_t port, uint32_t pool_size);

    // Prefer a ready connection. Cold readers share one handshake, and an
    // established pool grows by at most one connection at a time.
    ConnectionSelection selectConnection(const std::shared_ptr<IRdmaMemoryManager>&        memory_manager,
                                         const std::shared_ptr<kmonitor::MetricsReporter>& metrics_reporter);

    uint32_t getPoolSize() const { return pool_size_; }

    /// @brief Sweep expired pending requests on all connections in this pool.
    void sweepAllConnections();

    // A queued re-dial may be dropped when the client shuts down.
    void closeConnecting();

    const std::string& getIp() const { return ip_; }

    uint32_t getPort() const { return port_; }

private:
    std::string  ip_;
    uint32_t     port_;
    uint32_t     pool_size_;

    size_t                                       round_robin_idx_{0};
    mutable std::mutex                           mutex_;
    std::vector<std::shared_ptr<RdmaConnection>> connections_;
};

}  // namespace barex_rdma
}  // namespace transfer
}  // namespace rtp_llm
