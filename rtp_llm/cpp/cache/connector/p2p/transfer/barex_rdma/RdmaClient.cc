#include "rtp_llm/cpp/cache/connector/p2p/transfer/barex_rdma/RdmaClient.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/barex_rdma/RdmaConnection.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/barex_rdma/RdmaHostConnectionPool.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/barex_rdma/RdmaMemoryManager.h"

#include "aios/network/accl-barex/include/accl/barex/highlevel/xtransport_config.h"
#include "aios/network/accl-barex/include/accl/barex/highlevel/xconnection_callback.h"
#include "aios/network/accl-barex/include/accl/barex/highlevel/xclient_transport.h"

#include "aios/network/accl-barex/metric/KMonitorAcclMetricReporter.h"

#include "rtp_llm/cpp/utils/Logger.h"

#include <atomic>
#include <functional>
#include <utility>
#include <unistd.h>

namespace rtp_llm {
namespace transfer {
namespace barex_rdma {

// 连接回调类，用于处理连接建立成功/失败
class RdmaClientConnectionCallback: public ::accl::barex::XConnectionCallback {
public:
    RdmaClientConnectionCallback(const std::shared_ptr<RdmaConnection>& rdma_connection,
                                 std::function<bool()>                  retry = {}):
        rdma_connection_(rdma_connection), retry_(std::move(retry)) {}

    void OnRecvCall(const std::shared_ptr<::accl::barex::XConnection>& conn,
                    const ::accl::barex::XMessage&                     msgs) override {
        RTP_LLM_LOG_ERROR("recv call, should not happen, request from %s", conn->GetPeerAddrAndPort().first.c_str());
    }

    void OnConnectSuccess(const std::shared_ptr<::accl::barex::XConnection>& conn) override {
        auto expected = AttemptState::PENDING;
        if (state_.compare_exchange_strong(expected, AttemptState::CONNECTED)) {
            if (auto rdma_conn = rdma_connection_.lock()) {
                rdma_conn->onConnectSuccess(conn);
                return;
            }
            expected = AttemptState::FAILED;
        }
        if (expected == AttemptState::FAILED && conn) {
            // Close can invoke OnConnectFailed inline. The attempt is already terminal.
            conn->Close();
        }
    }

    void OnConnectFailed(const std::shared_ptr<::accl::barex::XConnection>& conn) override {
        const auto previous = state_.exchange(AttemptState::FAILED);
        if (previous == AttemptState::FAILED) {
            return;
        }
        if (auto rdma_conn = rdma_connection_.lock()) {
            if (previous == AttemptState::PENDING && conn && retry_
                && rdma_conn->getState() == RdmaConnectionState::CONNECTING && retry_()) {
                return;
            }
            rdma_conn->onConnectFailed(conn);
        }
    }

private:
    enum class AttemptState { PENDING, CONNECTED, FAILED };
    std::atomic<AttemptState>     state_{AttemptState::PENDING};
    std::weak_ptr<RdmaConnection> rdma_connection_;
    std::function<bool()>        retry_;
};

RdmaClient::RdmaClient(const std::shared_ptr<IRdmaMemoryManager>&        memory_manager,
                       uint32_t                                          rdma_connections_per_host,
                       const std::shared_ptr<kmonitor::MetricsReporter>& metrics_reporter):
    rdma_connections_per_host_(rdma_connections_per_host),
    metrics_reporter_(metrics_reporter),
    memory_manager_(memory_manager) {}

RdmaClient::~RdmaClient() {
    if (connect_retry_pool_) {
        connect_retry_pool_->stop(autil::ThreadPoolBase::STOP_AND_CLEAR_QUEUE_IGNORE_EXCEPTION);
    }
    stopMetricsReporter();
    if (deadline_sweep_thread_) {
        deadline_sweep_thread_->stop();
    }
    decltype(host_connection_pools_) pools;
    {
        std::unique_lock<std::shared_mutex> lock(host_connections_mutex_);
        pools.swap(host_connection_pools_);
    }
    for (auto& entry : pools) {
        entry.second->closeConnecting();
    }
    // RdmaMempoolFactory 的 Shutdown 会在全局析构时调用，这里不需要手动调用
}

void RdmaClient::stopMetricsReporter() {
    if (auto reporter = barex_metrics_reporter_.lock()) {
        reporter->release();
    }
}

bool RdmaClient::init(int io_thread_count, int worker_thread_count) {
    if (initialized_) {
        RTP_LLM_LOG_WARNING("rdma client already initialized");
        return true;
    }

    if (!memory_manager_) {
        RTP_LLM_LOG_ERROR("rdma client init failed, memory manager is nullptr");
        return false;
    }

    auto concrete_mm = std::dynamic_pointer_cast<RdmaMemoryManager>(memory_manager_);
    if (!concrete_mm) {
        RTP_LLM_LOG_ERROR("rdma client init failed, memory manager is not RdmaMemoryManager");
        return false;
    }

    auto xmempool = concrete_mm->getXMempool();
    if (!xmempool) {
        RTP_LLM_LOG_ERROR("rdma client init failed, get xmempool failed");
        return false;
    }

    // 创建 metrics reporter
    auto metrics_reporter = std::make_shared<::accl::barex::KMonitorAcclMetricReporter>(true, kmonitor::FATAL);
    if (!metrics_reporter->init()) {
        RTP_LLM_LOG_ERROR("rdma client init failed, metrics reporter init failed");
        return false;
    }
    barex_metrics_reporter_ = metrics_reporter;

    // 创建 XClientTransport
    ::accl::barex::XClientTransportConfig config(io_thread_count, worker_thread_count, xmempool, metrics_reporter);
    client_ = ::accl::barex::XClientTransport::NewInstance(config);
    if (!client_) {
        RTP_LLM_LOG_ERROR("rdma client init failed, accl client init failed");
        return false;
    }

    connect_retry_pool_ = std::make_shared<autil::ThreadPool>(1, 32, nullptr, "RdmaConnectRetry");
    if (!connect_retry_pool_->start()) {
        RTP_LLM_LOG_WARNING("rdma client failed to start connect retry worker");
        connect_retry_pool_.reset();
    }

    initialized_ = true;
    RTP_LLM_LOG_INFO(
        "rdma client init success, io thread count %d, worker thread count %d",
        io_thread_count,
        worker_thread_count);

    deadline_sweep_thread_ =
        autil::LoopThread::createLoopThread(std::bind(&RdmaClient::sweepExpiredPendingRequests, this),
                                            1000000,  // 1 second
                                            "RdmaClientDeadlineSweep");
    if (!deadline_sweep_thread_) {
        RTP_LLM_LOG_WARNING("rdma client failed to create deadline sweep thread");
    }

    return true;
}

std::shared_ptr<IRdmaConnection> RdmaClient::getConnection(const std::string& ip, uint32_t port) {
    if (!initialized_) {
        RTP_LLM_LOG_ERROR("rdma client not initialized");
        return nullptr;
    }

    const auto pool = getOrCreateConnectionPool(ip, port);
    auto [connection, to_start] = pool->selectConnection(memory_manager_, metrics_reporter_);
    if (to_start) {
        startConnection(to_start, ip, port, connection == to_start);
    }
    return connection;
}

void RdmaClient::startConnection(const std::shared_ptr<RdmaConnection>& connection,
                                 const std::string&                     ip,
                                 uint32_t                               port,
                                 bool                                   cold) {
    std::function<bool()> retry;
    if (cold && connect_retry_pool_) {
        retry = [pool = std::weak_ptr<autil::ThreadPool>(connect_retry_pool_),
                 transport = std::weak_ptr<::accl::barex::XClientTransport>(client_),
                 pending = std::weak_ptr<RdmaConnection>(connection),
                 ip,
                 port]() {
            const auto worker = pool.lock();
            if (!worker) {
                return false;
            }
            // Connect can call back inline and may block on TCP. Never call it
            // on Barex's callback thread or wait for queue space there.
            auto redial = [transport, pending, ip, port]() {
                auto connection = pending.lock();
                if (!connection || connection->getState() != RdmaConnectionState::CONNECTING) {
                    return;
                }
                if (const auto client = transport.lock()) {
                    RTP_LLM_LOG_INFO("redialing cold rdma connection to %s:%u", ip.c_str(), port);
                    client->Connect(::accl::barex::TCP_V4,
                                    ip,
                                    port,
                                    std::make_shared<RdmaClientConnectionCallback>(connection));
                } else {
                    connection->onConnectFailed(nullptr);
                }
            };
            return worker->pushTask(std::move(redial), /*isBlocked=*/false) == autil::ThreadPoolBase::ERROR_NONE;
        };
    }
    client_->Connect(::accl::barex::TCP_V4,
                     ip,
                     port,
                     std::make_shared<RdmaClientConnectionCallback>(connection, std::move(retry)));
}

std::shared_ptr<RdmaHostConnectionPool> RdmaClient::getOrCreateConnectionPool(const std::string& ip, uint32_t port) {
    std::string spec = ip + ":" + std::to_string(port);

    {
        std::shared_lock<std::shared_mutex> lock(host_connections_mutex_);
        auto                                it = host_connection_pools_.find(spec);
        if (it != host_connection_pools_.end()) {
            return it->second;
        }
    }

    std::unique_lock<std::shared_mutex> lock(host_connections_mutex_);
    auto                                it = host_connection_pools_.find(spec);
    if (it != host_connection_pools_.end()) {
        return it->second;
    }

    auto pool = std::make_shared<RdmaHostConnectionPool>(ip, port, rdma_connections_per_host_);
    host_connection_pools_.insert(std::make_pair(spec, pool));
    RTP_LLM_LOG_INFO("rdma client created connection pool to %s:%u, pool size: %u",
                     ip.c_str(), port, rdma_connections_per_host_);
    return pool;
}

void RdmaClient::sweepExpiredPendingRequests() {
    std::vector<std::shared_ptr<RdmaHostConnectionPool>> pools;
    {
        std::shared_lock<std::shared_mutex> lock(host_connections_mutex_);
        pools.reserve(host_connection_pools_.size());
        for (auto& [_, pool] : host_connection_pools_) {
            pools.push_back(pool);
        }
    }
    for (auto& pool : pools) {
        pool->sweepAllConnections();
    }
}

}  // namespace barex_rdma
}  // namespace transfer
}  // namespace rtp_llm
