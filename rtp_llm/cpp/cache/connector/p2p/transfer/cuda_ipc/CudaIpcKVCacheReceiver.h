#pragma once

#include "rtp_llm/cpp/cache/connector/p2p/transfer/IKVCacheReceiver.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TcpServer.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferTask.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcRegionManager.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcTransferService.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/tcp/TcpTransferService.h"

#include <cstdint>
#include <memory>

namespace rtp_llm {
namespace transfer {
namespace cuda_ipc {

/// Receiver-side CUDA IPC backend: listens for CUDA IPC transfer RPCs on the shared
/// ARPC port, maps peer handles once per region, copies over NVLink/P2P on
/// non-blocking CUDA streams, and coexists with TcpTransferService or
/// RdmaTransferService on the same `TransferTaskStore` for cross-host / non-P2P fallback.
class CudaIpcKVCacheReceiver: public transfer::IKVCacheReceiver {
public:
    explicit CudaIpcKVCacheReceiver(const kmonitor::MetricsReporterPtr& metrics_reporter = nullptr);
    ~CudaIpcKVCacheReceiver() override;

    /// Standalone init: owns `TcpServer`, registers `CudaIpcTransferService` and
    /// optionally `tcp::TcpTransferService` on the same port and `TransferTaskStore`.
    bool init(uint32_t listen_port,
              int      io_thread_count,
              int      worker_thread_count,
              uint32_t anet_rpc_thread_num      = 3,
              uint32_t anet_rpc_queue_num       = 100,
              int64_t  wait_check_interval_us   = 1000,
              uint32_t worker_queue_size        = 500,
              int      streams_per_device       = 4,
              bool     enable_tcp_fallback      = true);

    /// Shared-server init: attaches `CudaIpcTransferService` to an existing
    /// `TransferTaskStore` and fallback `IKVCacheReceiver` (e.g., `RdmaKVCacheReceiver`),
    /// leaving `tcp_server_` ownership with the fallback receiver.
    bool initWithSharedTaskStore(const std::shared_ptr<TransferTaskStore>& shared_task_store,
                                 const IKVCacheReceiverPtr&                fallback_receiver,
                                 int64_t                                   wait_check_interval_us = 1000,
                                 int                                       worker_thread_count    = 4,
                                 uint32_t                                  worker_queue_size      = 500,
                                 int                                       streams_per_device     = 4);

    bool regMem(const BlockInfo& block_info, uint64_t aligned_size = 0) override;

    transfer::IKVCacheRecvTaskPtr recv(const transfer::RecvRequest& request) override;
    void                          stealTask(const std::string& unique_key) override;
    transfer::IKVCacheRecvTaskPtr getTask(const std::string& unique_key) override;

    const std::shared_ptr<TransferTaskStore>& getTransferTaskStore() const {
        return task_store_;
    }

    const std::shared_ptr<CudaIpcRegionManager>& regionManager() const {
        return region_manager_;
    }

    const std::shared_ptr<CudaIpcTransferService>& ipcService() const {
        return ipc_service_;
    }

    std::vector<CudaIpcPoolHandle> exportPoolHandles() const {
        return region_manager_ ? region_manager_->exportAllRegions() : std::vector<CudaIpcPoolHandle>{};
    }

    void setFallbackReceiver(const IKVCacheReceiverPtr& fallback_receiver) {
        fallback_receiver_ = fallback_receiver;
    }

private:
    std::shared_ptr<TransferTaskStore>       task_store_;
    std::shared_ptr<CudaIpcRegionManager>    region_manager_;
    std::shared_ptr<transfer::TcpServer>     tcp_server_;
    std::shared_ptr<CudaIpcTransferService>  ipc_service_;
    std::shared_ptr<tcp::TcpTransferService> tcp_fallback_service_;
    IKVCacheReceiverPtr                      fallback_receiver_;
    kmonitor::MetricsReporterPtr             metrics_reporter_;
};

}  // namespace cuda_ipc
}  // namespace transfer
}  // namespace rtp_llm
