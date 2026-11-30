#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcKVCacheReceiver.h"

#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace transfer {
namespace cuda_ipc {

CudaIpcKVCacheReceiver::CudaIpcKVCacheReceiver(const kmonitor::MetricsReporterPtr& metrics_reporter):
    region_manager_(std::make_shared<CudaIpcRegionManager>()), metrics_reporter_(metrics_reporter) {}

CudaIpcKVCacheReceiver::~CudaIpcKVCacheReceiver() {
    // Stop ARPC server first so no new RPCs arrive, then stop services & drain CUDA streams,
    // then clear fallback receiver, and finally close mapped peer IPC handles.
    tcp_server_.reset();
    tcp_fallback_service_.reset();
    ipc_service_.reset();
    fallback_receiver_.reset();
    task_store_.reset();
    region_manager_.reset();
}

bool CudaIpcKVCacheReceiver::initWithSharedTaskStore(const std::shared_ptr<TransferTaskStore>& shared_task_store,
                                                     const IKVCacheReceiverPtr&                fallback_receiver,
                                                     int64_t                                   wait_check_interval_us,
                                                     int                                       worker_thread_count,
                                                     uint32_t                                  worker_queue_size,
                                                     int                                       streams_per_device) {
    if (!shared_task_store) {
        RTP_LLM_LOG_ERROR("CudaIpcKVCacheReceiver initWithSharedTaskStore: shared_task_store is null");
        return false;
    }
    task_store_        = shared_task_store;
    fallback_receiver_ = fallback_receiver;
    ipc_service_       = std::make_shared<CudaIpcTransferService>(
        task_store_, region_manager_, metrics_reporter_, streams_per_device);
    if (!ipc_service_->init(wait_check_interval_us, worker_thread_count, worker_queue_size)) {
        RTP_LLM_LOG_ERROR("CudaIpcKVCacheReceiver initWithSharedTaskStore: CudaIpcTransferService init failed");
        ipc_service_.reset();
        return false;
    }
    return true;
}

bool CudaIpcKVCacheReceiver::init(uint32_t listen_port,
                                  int      io_thread_count,
                                  int      worker_thread_count,
                                  uint32_t anet_rpc_thread_num,
                                  uint32_t anet_rpc_queue_num,
                                  int64_t  wait_check_interval_us,
                                  uint32_t worker_queue_size,
                                  int      streams_per_device,
                                  bool     enable_tcp_fallback) {
    task_store_  = std::make_shared<TransferTaskStore>();
    ipc_service_ = std::make_shared<CudaIpcTransferService>(
        task_store_, region_manager_, metrics_reporter_, streams_per_device);
    if (!ipc_service_->init(wait_check_interval_us, worker_thread_count, worker_queue_size)) {
        RTP_LLM_LOG_ERROR("CudaIpcKVCacheReceiver init failed: CudaIpcTransferService init failed");
        ipc_service_.reset();
        return false;
    }

    if (enable_tcp_fallback) {
        tcp_fallback_service_ = std::make_shared<tcp::TcpTransferService>(task_store_, metrics_reporter_);
        if (!tcp_fallback_service_->init(wait_check_interval_us, worker_thread_count)) {
            RTP_LLM_LOG_ERROR("CudaIpcKVCacheReceiver init failed: TcpTransferService init failed");
            tcp_fallback_service_.reset();
            ipc_service_.reset();
            return false;
        }
    }

    tcp_server_ = std::make_shared<transfer::TcpServer>();
    if (!tcp_server_->init(io_thread_count,
                           worker_thread_count,
                           listen_port,
                           true,
                           anet_rpc_thread_num,
                           anet_rpc_queue_num,
                           worker_queue_size)) {
        RTP_LLM_LOG_ERROR("CudaIpcKVCacheReceiver init failed: TcpServer init failed");
        tcp_server_.reset();
        tcp_fallback_service_.reset();
        ipc_service_.reset();
        return false;
    }

    if (!tcp_server_->registerService(ipc_service_.get())) {
        RTP_LLM_LOG_ERROR("CudaIpcKVCacheReceiver init failed: register CudaIpcTransferService failed");
        tcp_server_.reset();
        tcp_fallback_service_.reset();
        ipc_service_.reset();
        return false;
    }

    if (tcp_fallback_service_ && !tcp_server_->registerService(tcp_fallback_service_.get())) {
        RTP_LLM_LOG_ERROR("CudaIpcKVCacheReceiver init failed: register TcpTransferService fallback failed");
        tcp_server_.reset();
        tcp_fallback_service_.reset();
        ipc_service_.reset();
        return false;
    }

    if (!tcp_server_->start()) {
        RTP_LLM_LOG_ERROR("CudaIpcKVCacheReceiver init failed: TcpServer start failed on port %u", listen_port);
        tcp_server_.reset();
        tcp_fallback_service_.reset();
        ipc_service_.reset();
        return false;
    }

    RTP_LLM_LOG_INFO("CudaIpcKVCacheReceiver init success, listen_port=%u tcp_fallback=%d",
                     listen_port,
                     enable_tcp_fallback ? 1 : 0);
    return true;
}

bool CudaIpcKVCacheReceiver::regMem(const BlockInfo& block_info, uint64_t aligned_size) {
    bool fallback_ok = true;
    if (fallback_receiver_) {
        fallback_ok = fallback_receiver_->regMem(block_info, aligned_size);
    }
    if (block_info.is_cuda && block_info.addr != nullptr && block_info.size_bytes > 0) {
        (void)region_manager_->registerBuffer(
            block_info.addr, block_info.size_bytes, block_info.device_index, block_info.is_cuda);
    }
    return fallback_ok;
}

transfer::IKVCacheRecvTaskPtr CudaIpcKVCacheReceiver::recv(const transfer::RecvRequest& request) {
    auto task = fallback_receiver_
                    ? fallback_receiver_->recv(request)
                    : task_store_->addTask(
                          request.unique_key, request.block_info, request.deadline_ms, request.on_batch_copied);
    if (!request.on_batch_copied && request.block_info.size() > 64) {
        if (auto* raw_task = dynamic_cast<TransferTask*>(task.get())) {
            raw_task->preindexCudaIpcRuns();
        }
    }
    return task;
}

void CudaIpcKVCacheReceiver::stealTask(const std::string& unique_key) {
    if (fallback_receiver_) {
        fallback_receiver_->stealTask(unique_key);
        return;
    }
    task_store_->stealTask(unique_key);
}

transfer::IKVCacheRecvTaskPtr CudaIpcKVCacheReceiver::getTask(const std::string& unique_key) {
    if (fallback_receiver_) {
        return fallback_receiver_->getTask(unique_key);
    }
    return task_store_->getTask(unique_key);
}

}  // namespace cuda_ipc
}  // namespace transfer
}  // namespace rtp_llm
