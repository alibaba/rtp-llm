#pragma once

#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferTask.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcRegionManager.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcTaskContext.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/proto/cuda_ipc_service.pb.h"
#include "autil/LockFreeThreadPool.h"
#include "autil/LoopThread.h"

#include <atomic>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace rtp_llm {
namespace transfer {
namespace cuda_ipc {

/// Receiver-side ARPC handler executing batched NVLink/P2P copies from peer CUDA IPC
/// handles onto dedicated non-blocking CUDA streams with `cudaEventRecord` completion.
class CudaIpcTransferService: public ::cuda_ipc_transfer::CudaIpcTransferService {
public:
    CudaIpcTransferService(const std::shared_ptr<TransferTaskStore>&    task_store,
                           const std::shared_ptr<CudaIpcRegionManager>& region_manager,
                           const kmonitor::MetricsReporterPtr&          metrics_reporter     = nullptr,
                           int                                          streams_per_device   = 4);
    ~CudaIpcTransferService() override;

    bool init(int64_t  wait_check_interval_us = 1000,
              int      worker_thread_count    = 4,
              uint32_t worker_queue_size      = 500);

    void transfer(::google::protobuf::RpcController*                           controller,
                  const ::cuda_ipc_transfer::CudaIpcLayerBlockTransferRequest* request,
                  ::cuda_ipc_transfer::CudaIpcLayerBlockTransferResponse*      response,
                  ::google::protobuf::Closure*                                 done) override;

    /// Execute a vector of coalesced peer copy spans on a non-blocking CUDA stream
    /// for `dst_dev` and synchronize with `cudaEventRecord`.
    bool executePeerCopy(const std::vector<PeerCopySpan>& spans, std::string* error_message);

    size_t waitTaskCount() const;

private:
    void transferViaCudaIpc(const std::shared_ptr<CudaIpcTaskContext>& ctx);
    void waitCheckProc();
    void stopService();

    struct DeviceCudaResources;
    std::shared_ptr<DeviceCudaResources> getOrCreateDeviceResources(int device_index);

    std::shared_ptr<TransferTaskStore>    task_store_;
    std::shared_ptr<CudaIpcRegionManager> region_manager_;
    kmonitor::MetricsReporterPtr          metrics_reporter_;
    int                                   streams_per_device_ = 4;

    mutable std::mutex                             wait_tasks_mutex_;
    std::list<std::shared_ptr<CudaIpcTaskContext>> wait_tasks_;
    autil::LoopThreadPtr                           wait_check_loop_thread_;
    std::shared_ptr<autil::LockFreeThreadPool>     worker_thread_pool_;
    std::atomic<bool>                              stopping_{false};

    std::mutex                                         cuda_res_mutex_;
    std::map<int, std::shared_ptr<DeviceCudaResources>> device_resources_;
};

}  // namespace cuda_ipc
}  // namespace transfer
}  // namespace rtp_llm
