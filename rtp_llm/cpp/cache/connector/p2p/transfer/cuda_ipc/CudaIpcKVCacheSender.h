#pragma once

#include "rtp_llm/cpp/cache/connector/p2p/transfer/IKVCacheSender.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TcpClient.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferMetric.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcRegionManager.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/proto/cuda_ipc_service.pb.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>

namespace rtp_llm {
namespace transfer {
namespace cuda_ipc {

/// Sender-side CUDA IPC backend: registers local GPU base memory pools once via
/// `cudaIpcGetMemHandle`, transfers compact region+offset descriptors over ARPC to
/// intra-node peers, and cleanly falls back to RDMA/TCP when cross-host or P2P
/// is unsupported.
class CudaIpcKVCacheSender: public transfer::IKVCacheSender {
public:
    CudaIpcKVCacheSender(const kmonitor::MetricsReporterPtr& metrics_reporter = nullptr,
                         IKVCacheSenderPtr                   fallback_sender  = nullptr);
    ~CudaIpcKVCacheSender() override = default;

    bool init(int                       io_thread_count,
              std::chrono::milliseconds channel_idle_ttl     = std::chrono::milliseconds::zero(),
              std::uint64_t             sweep_interval_calls = 0);

    bool regMem(const BlockInfo& block_info, uint64_t aligned_size = 0) override;

    void send(const transfer::SendRequest&                               request,
              std::function<void(TransferErrorCode, const std::string&)> callback) override;

    const std::shared_ptr<CudaIpcRegionManager>& regionManager() const {
        return region_manager_;
    }

    std::vector<CudaIpcPoolHandle> exportPoolHandles() const {
        return region_manager_ ? region_manager_->exportAllRegions() : std::vector<CudaIpcPoolHandle>{};
    }

    /// Test hook: mark a peer `ip:port` as requiring RDMA/TCP fallback.
    void markPeerRequiresFallback(const std::string& ip, uint32_t port);

    struct PeerCapabilityCache {
        mutable std::mutex              mutex;
        std::unordered_set<std::string> fallback_peers;
        std::unordered_set<std::string> verified_ipc_peers;
    };

private:
    bool buildTransferRequest(const transfer::SendRequest&                                        request,
                              const std::shared_ptr<::cuda_ipc_transfer::CudaIpcLayerBlockTransferRequest>& out_req,
                              int64_t*                                                            out_block_count,
                              int64_t*                                                            out_total_bytes);

    void sendViaFallback(const transfer::SendRequest&                               request,
                         std::function<void(TransferErrorCode, const std::string&)> callback,
                         const std::string&                                         reason);

    std::shared_ptr<CudaIpcRegionManager> region_manager_;
    std::shared_ptr<transfer::TcpClient>  tcp_client_;
    kmonitor::MetricsReporterPtr          metrics_reporter_;
    IKVCacheSenderPtr                     fallback_sender_;
    std::shared_ptr<PeerCapabilityCache>  peer_cache_;
};

}  // namespace cuda_ipc
}  // namespace transfer
}  // namespace rtp_llm
