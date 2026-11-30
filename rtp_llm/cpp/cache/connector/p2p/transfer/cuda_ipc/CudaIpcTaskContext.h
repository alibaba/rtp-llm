#pragma once

#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferErrorCode.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferMetric.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferTask.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcRegionManager.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/proto/cuda_ipc_service.pb.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rtp_llm {
namespace transfer {
namespace cuda_ipc {

struct PeerCopySpan {
    void*       dst           = nullptr;
    const void* src           = nullptr;
    size_t      len           = 0;
    int         dst_dev       = 0;
    int         src_dev       = 0;
    uint64_t    src_region_id = 0;
    uint64_t    dst_region_id = 0;
};

using PeerCopyFn = std::function<bool(const std::vector<PeerCopySpan>& spans, std::string* error_msg)>;

class CudaIpcTaskContext {
public:
    CudaIpcTaskContext(::google::protobuf::RpcController*                            controller,
                       const ::cuda_ipc_transfer::CudaIpcLayerBlockTransferRequest*  request,
                       ::cuda_ipc_transfer::CudaIpcLayerBlockTransferResponse*       response,
                       ::google::protobuf::Closure*                                  done,
                       const kmonitor::MetricsReporterPtr&                           metrics_reporter);
    ~CudaIpcTaskContext();

    void               setTask(const std::shared_ptr<TransferTask>& task);
    const std::string& getUniqueKey() const;
    bool               isTimeout() const;
    uint64_t           getDeadlineMs() const;

    bool startTransfer();

    enum class CopyOutcome {
        kOk = 0,
        kPeerUnsupportedFallback,  // Leave TransferTask untouched so fallback backend runs.
        kBufferMismatch,
        kCopyFailed,
        kCancelled,
    };

    /// Validate spans against `task->getBlockInfos()`, resolve remote IPC handles once,
    /// coalesce adjacent spans, start the TransferTask, and execute batched GPU copy.
    CopyOutcome executeCopy(CudaIpcRegionManager& region_manager, const PeerCopyFn& copy_fn);

    const std::string& lastErrorMessage() const {
        return last_error_message_;
    }

    /// Complete the RPC response without touching `task_` (used for cross-host / non-P2P fallback).
    void finishFallback(::cuda_ipc_transfer::CudaIpcTransferErrorCodePB pb_code, const std::string& error_message);

    /// Complete both the RPC response and the TransferTask.
    void run(bool               success,
             TransferErrorCode  error_code    = TransferErrorCode::OK,
             const std::string& error_message = "");

    static void coalesceSpans(std::vector<PeerCopySpan>& spans);

private:
    ::google::protobuf::RpcController*                           controller_;
    const ::cuda_ipc_transfer::CudaIpcLayerBlockTransferRequest* request_;
    ::cuda_ipc_transfer::CudaIpcLayerBlockTransferResponse*      response_;
    ::google::protobuf::Closure*                                 done_;
    kmonitor::MetricsReporterPtr                                 metrics_reporter_;

    std::string                                     unique_key_;
    std::shared_ptr<TransferServerMetricsCollector> collector_;
    int64_t                                         start_time_us_    = 0;
    int64_t                                         deadline_ms_      = 0;
    std::shared_ptr<TransferTask>                   task_;
    bool                                            transfer_started_ = false;
    std::vector<int64_t>                            batch_keys_;
    std::string                                     last_error_message_;
};

}  // namespace cuda_ipc
}  // namespace transfer
}  // namespace rtp_llm
