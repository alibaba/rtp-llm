#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcTransferService.h"

#include "rtp_llm/cpp/utils/Logger.h"

#include <algorithm>
#include <chrono>

#if USING_CUDA
#include <cuda_runtime_api.h>
#endif

namespace rtp_llm {
namespace transfer {
namespace cuda_ipc {

#if USING_CUDA
namespace {

class ScopedCudaDevice {
public:
    explicit ScopedCudaDevice(int target_device): target_device_(target_device) {
        if (target_device_ < 0) {
            return;
        }
        if (cudaGetDevice(&prev_device_) == cudaSuccess) {
            has_prev_ = true;
            if (prev_device_ != target_device_) {
                if (cudaSetDevice(target_device_) == cudaSuccess) {
                    switched_ = true;
                } else {
                    (void)cudaGetLastError();
                }
            }
        } else {
            (void)cudaGetLastError();
            if (cudaSetDevice(target_device_) == cudaSuccess) {
                switched_ = true;
            } else {
                (void)cudaGetLastError();
            }
        }
    }

    ~ScopedCudaDevice() {
        if (switched_ && has_prev_ && prev_device_ >= 0) {
            if (cudaSetDevice(prev_device_) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

private:
    int  target_device_ = -1;
    int  prev_device_   = -1;
    bool has_prev_      = false;
    bool switched_      = false;
};

}  // namespace
#endif

struct CudaIpcTransferService::DeviceCudaResources {
    int                   device_index = 0;
    std::atomic<uint64_t> cursor{0};
#if USING_CUDA
    std::vector<cudaStream_t> streams;
    std::mutex                event_mutex;
    std::vector<cudaEvent_t>  free_events;
#endif

    explicit DeviceCudaResources(int dev): device_index(dev) {}

    ~DeviceCudaResources() {
#if USING_CUDA
        ScopedCudaDevice guard(device_index);
        for (cudaStream_t stream : streams) {
            if (stream != nullptr) {
                (void)cudaStreamSynchronize(stream);
                (void)cudaStreamDestroy(stream);
            }
        }
        streams.clear();
        std::lock_guard<std::mutex> lock(event_mutex);
        for (cudaEvent_t ev : free_events) {
            if (ev != nullptr) {
                (void)cudaEventDestroy(ev);
            }
        }
        free_events.clear();
#endif
    }

    bool init(int stream_count) {
#if USING_CUDA
        ScopedCudaDevice guard(device_index);
        const int        count = std::max(1, std::min(stream_count, 16));
        streams.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            cudaStream_t stream = nullptr;
            cudaError_t  err    = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                RTP_LLM_LOG_ERROR("CudaIpcTransferService cudaStreamCreateWithFlags(dev=%d) failed: %s",
                                  device_index,
                                  cudaGetErrorString(err));
                return false;
            }
            streams.push_back(stream);
        }
        return true;
#else
        (void)stream_count;
        return false;
#endif
    }

#if USING_CUDA
    cudaStream_t nextStream() {
        const size_t idx = static_cast<size_t>(cursor.fetch_add(1, std::memory_order_relaxed)) % streams.size();
        return streams[idx];
    }

    cudaEvent_t acquireEvent() {
        {
            std::lock_guard<std::mutex> lock(event_mutex);
            if (!free_events.empty()) {
                cudaEvent_t ev = free_events.back();
                free_events.pop_back();
                return ev;
            }
        }
        ScopedCudaDevice guard(device_index);
        cudaEvent_t      ev  = nullptr;
        cudaError_t      err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        return ev;
    }

    void releaseEvent(cudaEvent_t ev) {
        if (ev == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(event_mutex);
        if (free_events.size() < 64) {
            free_events.push_back(ev);
        } else {
            ScopedCudaDevice guard(device_index);
            if (cudaEventDestroy(ev) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
#endif
};

CudaIpcTransferService::CudaIpcTransferService(const std::shared_ptr<TransferTaskStore>&    task_store,
                                               const std::shared_ptr<CudaIpcRegionManager>& region_manager,
                                               const kmonitor::MetricsReporterPtr&          metrics_reporter,
                                               int                                          streams_per_device):
    task_store_(task_store),
    region_manager_(region_manager),
    metrics_reporter_(metrics_reporter),
    streams_per_device_(std::max(1, std::min(streams_per_device, 16))) {}

CudaIpcTransferService::~CudaIpcTransferService() {
    stopService();
}

void CudaIpcTransferService::stopService() {
    bool expected = false;
    if (!stopping_.compare_exchange_strong(expected, true)) {
        return;
    }

    if (task_store_) {
        task_store_->setTaskAddedCallback({});
    }

    if (wait_check_loop_thread_) {
        wait_check_loop_thread_->stop();
        wait_check_loop_thread_.reset();
    }

    std::list<std::shared_ptr<CudaIpcTaskContext>> pending_wait_tasks;
    {
        std::lock_guard<std::mutex> lock(wait_tasks_mutex_);
        pending_wait_tasks.swap(wait_tasks_);
    }
    for (const auto& ctx : pending_wait_tasks) {
        ctx->run(false, TransferErrorCode::CANCELLED, "CudaIpcTransferService stopped while task pending");
    }

    if (worker_thread_pool_) {
        worker_thread_pool_->stop(autil::ThreadPool::STOP_AFTER_QUEUE_EMPTY);
        worker_thread_pool_->join();
        worker_thread_pool_.reset();
    }

    // Drain and destroy all CUDA streams & events cleanly before region mappings close.
    std::lock_guard<std::mutex> lock(cuda_res_mutex_);
    device_resources_.clear();
}

bool CudaIpcTransferService::init(int64_t wait_check_interval_us, int worker_thread_count, uint32_t worker_queue_size) {
    if (!task_store_ || !region_manager_) {
        RTP_LLM_LOG_ERROR("CudaIpcTransferService init failed: task_store or region_manager is null");
        return false;
    }

    const size_t threads    = static_cast<size_t>(std::max(1, worker_thread_count));
    const size_t queue_size = static_cast<size_t>(std::max<uint32_t>(1, worker_queue_size));
    worker_thread_pool_ =
        std::make_shared<autil::LockFreeThreadPool>(threads, queue_size, nullptr, "cuda_ipc_transfer_worker");
    if (!worker_thread_pool_->start()) {
        RTP_LLM_LOG_ERROR("CudaIpcTransferService init failed: start worker thread pool failed");
        worker_thread_pool_.reset();
        return false;
    }

    const int64_t interval_us = wait_check_interval_us > 0 ? wait_check_interval_us : int64_t{1000};
    wait_check_loop_thread_   = autil::LoopThread::createLoopThread(
        std::bind(&CudaIpcTransferService::waitCheckProc, this), interval_us, "cuda_ipc_transfer_wait_check");
    if (!wait_check_loop_thread_) {
        RTP_LLM_LOG_ERROR("CudaIpcTransferService init failed: create wait_check_loop_thread failed");
        worker_thread_pool_->stop();
        worker_thread_pool_.reset();
        return false;
    }

    task_store_->setTaskAddedCallback([this]() {
        if (!stopping_.load(std::memory_order_acquire)) {
            waitCheckProc();
        }
    });

    RTP_LLM_LOG_INFO("CudaIpcTransferService init success, threads=%zu streams_per_device=%d",
                     threads,
                     streams_per_device_);
    return true;
}

std::shared_ptr<CudaIpcTransferService::DeviceCudaResources>
CudaIpcTransferService::getOrCreateDeviceResources(int device_index) {
    std::lock_guard<std::mutex> lock(cuda_res_mutex_);
    auto                        it = device_resources_.find(device_index);
    if (it != device_resources_.end()) {
        return it->second;
    }
    auto res = std::make_shared<DeviceCudaResources>(device_index);
    if (!res->init(streams_per_device_)) {
        return nullptr;
    }
    device_resources_[device_index] = res;
    return res;
}

bool CudaIpcTransferService::executePeerCopy(const std::vector<PeerCopySpan>& spans, std::string* error_message) {
    if (spans.empty()) {
        return true;
    }
#if USING_CUDA
    // Partition spans by dst_dev (almost always 1 dst_dev per worker rank).
    std::map<int, std::vector<const PeerCopySpan*>> by_dst_dev;
    for (const auto& s : spans) {
        by_dst_dev[s.dst_dev].push_back(&s);
    }

    struct PendingSync {
        std::shared_ptr<DeviceCudaResources> res;
        cudaEvent_t                          event = nullptr;
    };
    std::vector<PendingSync> pending_syncs;
    pending_syncs.reserve(by_dst_dev.size());

    auto cleanup_events = [&pending_syncs]() {
        for (auto& p : pending_syncs) {
            if (p.event != nullptr && p.res) {
                p.res->releaseEvent(p.event);
            }
        }
    };

    for (const auto& [dst_dev, dev_spans] : by_dst_dev) {
        auto res = getOrCreateDeviceResources(dst_dev);
        if (!res) {
            if (error_message) {
                *error_message = "failed to create CUDA IPC streams for device " + std::to_string(dst_dev);
            }
            cleanup_events();
            return false;
        }
        ScopedCudaDevice guard(dst_dev);
        cudaStream_t     stream = res->nextStream();

        bool batch_submitted = false;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        if (dev_spans.size() > 1) {
            const int first_src_dev = dev_spans.front()->src_dev;
            bool      uniform_src   = first_src_dev >= 0;
            if (uniform_src) {
                for (const auto* sp : dev_spans) {
                    if (sp->src_dev != first_src_dev) {
                        uniform_src = false;
                        break;
                    }
                }
            }
            if (uniform_src) {
                std::vector<void*>       dsts;
                std::vector<const void*> srcs;
                std::vector<size_t>      sizes;
                dsts.reserve(dev_spans.size());
                srcs.reserve(dev_spans.size());
                sizes.reserve(dev_spans.size());
                for (const auto* sp : dev_spans) {
                    dsts.push_back(sp->dst);
                    srcs.push_back(sp->src);
                    sizes.push_back(sp->len);
                }
                cudaMemcpyAttributes attr{};
                attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
                attr.srcLocHint     = {cudaMemLocationTypeDevice, first_src_dev};
                attr.dstLocHint     = {cudaMemLocationTypeDevice, dst_dev};
                attr.flags          = cudaMemcpyFlagDefault;
                size_t      attr_idx = 0;
                cudaError_t batch_err = cudaMemcpyBatchAsync(
                    dsts.data(), srcs.data(), sizes.data(), dev_spans.size(), &attr, &attr_idx, 1, stream);
                if (batch_err == cudaSuccess) {
                    batch_submitted = true;
                } else {
                    (void)cudaGetLastError();
                    RTP_LLM_LOG_WARNING(
                        "cudaMemcpyBatchAsync(count=%zu src_dev=%d dst_dev=%d stream=%p) failed (%s); "
                        "falling back to per-span copy",
                        dev_spans.size(),
                        first_src_dev,
                        dst_dev,
                        static_cast<void*>(stream),
                        cudaGetErrorString(batch_err));
                }
            }
        }
#endif

        if (!batch_submitted) {
            for (const auto* sp : dev_spans) {
                cudaError_t err = cudaSuccess;
                if (sp->src_dev >= 0 && sp->src_dev != sp->dst_dev) {
                    err = cudaMemcpyPeerAsync(sp->dst, sp->dst_dev, sp->src, sp->src_dev, sp->len, stream);
                } else {
                    err = cudaMemcpyAsync(sp->dst, sp->src, sp->len, cudaMemcpyDeviceToDevice, stream);
                }
                if (err != cudaSuccess) {
                    (void)cudaGetLastError();
                    cudaPointerAttributes dst_attr{};
                    cudaPointerAttributes src_attr{};
                    const cudaError_t     da_err = cudaPointerGetAttributes(&dst_attr, sp->dst);
                    if (da_err != cudaSuccess) {
                        (void)cudaGetLastError();
                    }
                    const cudaError_t sa_err = cudaPointerGetAttributes(&src_attr, sp->src);
                    if (sa_err != cudaSuccess) {
                        (void)cudaGetLastError();
                    }
                    char buf[512];
                    snprintf(buf,
                             sizeof(buf),
                             "cudaMemcpyPeerAsync/cudaMemcpyAsync failed: %s "
                             "(dst=%p dst_dev=%d attr_type=%d attr_dev=%d, "
                             "src=%p src_dev=%d attr_type=%d attr_dev=%d, len=%zu stream=%p)",
                             cudaGetErrorString(err),
                             sp->dst,
                             sp->dst_dev,
                             static_cast<int>(dst_attr.type),
                             dst_attr.device,
                             sp->src,
                             sp->src_dev,
                             static_cast<int>(src_attr.type),
                             src_attr.device,
                             sp->len,
                             static_cast<void*>(stream));
                    RTP_LLM_LOG_ERROR("%s", buf);
                    if (error_message) {
                        *error_message = buf;
                    }
                    cleanup_events();
                    return false;
                }
            }
        }

        cudaEvent_t event = res->acquireEvent();
        if (event == nullptr) {
            cudaError_t sync_err = cudaStreamSynchronize(stream);
            if (sync_err != cudaSuccess) {
                (void)cudaGetLastError();
                if (error_message) {
                    *error_message = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(sync_err);
                }
                cleanup_events();
                return false;
            }
        } else {
            cudaError_t rec_err = cudaEventRecord(event, stream);
            if (rec_err != cudaSuccess) {
                (void)cudaGetLastError();
                res->releaseEvent(event);
                if (error_message) {
                    *error_message = std::string("cudaEventRecord failed: ") + cudaGetErrorString(rec_err);
                }
                cleanup_events();
                return false;
            }
            pending_syncs.push_back(PendingSync{res, event});
        }
    }

    bool        all_ok = true;
    std::string sync_err_msg;
    for (auto& p : pending_syncs) {
        ScopedCudaDevice guard(p.res->device_index);
        cudaError_t      err = cudaEventSynchronize(p.event);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            if (all_ok) {
                all_ok       = false;
                sync_err_msg = std::string("cudaEventSynchronize failed: ") + cudaGetErrorString(err);
            }
        }
        p.res->releaseEvent(p.event);
        p.event = nullptr;
    }
    if (!all_ok) {
        if (error_message) {
            *error_message = sync_err_msg;
        }
        return false;
    }
    return true;
#else
    (void)spans;
    if (error_message) {
        *error_message = "CUDA support disabled at compile time";
    }
    return false;
#endif
}

void CudaIpcTransferService::transfer(::google::protobuf::RpcController*                           controller,
                                      const ::cuda_ipc_transfer::CudaIpcLayerBlockTransferRequest* request,
                                      ::cuda_ipc_transfer::CudaIpcLayerBlockTransferResponse*      response,
                                      ::google::protobuf::Closure*                                 done) {
    if (stopping_.load(std::memory_order_acquire) || !wait_check_loop_thread_ || !worker_thread_pool_) {
        if (response) {
            response->set_error_code(::cuda_ipc_transfer::CUDA_IPC_TRANSFER_NOT_INITIALIZED);
            response->set_error_message("CudaIpcTransferService not initialized");
        }
        if (done) {
            done->Run();
        }
        return;
    }

    if (!request || request->sender_host_id() != region_manager_->localHostId()) {
        if (response) {
            response->set_error_code(::cuda_ipc_transfer::CUDA_IPC_TRANSFER_PEER_NOT_LOCAL);
            response->set_error_message("peer host_id mismatch or missing; use RDMA/TCP fallback");
        }
        if (done) {
            done->Run();
        }
        return;
    }

    auto ctx = std::make_shared<CudaIpcTaskContext>(controller, request, response, done, metrics_reporter_);
    if (auto task = task_store_->getTask(ctx->getUniqueKey())) {
        ctx->setTask(task);
        auto err = worker_thread_pool_->pushTask([this, ctx]() { transferViaCudaIpc(ctx); });
        if (err != autil::ThreadPool::ERROR_NONE) {
            ctx->run(false, TransferErrorCode::QUEUE_REJECTED, "CudaIpcTransferService worker queue rejected");
        }
        return;
    }

    {
        std::lock_guard<std::mutex> lock(wait_tasks_mutex_);
        wait_tasks_.push_back(ctx);
    }
    waitCheckProc();
}

void CudaIpcTransferService::waitCheckProc() {
    if (stopping_.load(std::memory_order_acquire)) {
        return;
    }

    std::list<std::shared_ptr<CudaIpcTaskContext>> matched;
    std::list<std::shared_ptr<CudaIpcTaskContext>> timed_out;

    {
        std::lock_guard<std::mutex> lock(wait_tasks_mutex_);
        for (auto it = wait_tasks_.begin(); it != wait_tasks_.end();) {
            const auto& ctx = *it;
            if (auto task = task_store_->getTask(ctx->getUniqueKey())) {
                ctx->setTask(task);
                matched.push_back(ctx);
                it = wait_tasks_.erase(it);
            } else if (ctx->isTimeout()) {
                timed_out.push_back(ctx);
                it = wait_tasks_.erase(it);
            } else {
                ++it;
            }
        }
    }

    for (const auto& ctx : timed_out) {
        ctx->run(false, TransferErrorCode::TIMEOUT, "CudaIpcTransferService waited too long for matching recv task");
    }

    for (const auto& ctx : matched) {
        if (!worker_thread_pool_) {
            ctx->run(false, TransferErrorCode::NOT_INITIALIZED, "worker thread pool stopped");
            continue;
        }
        auto err = worker_thread_pool_->pushTask([this, ctx]() { transferViaCudaIpc(ctx); });
        if (err != autil::ThreadPool::ERROR_NONE) {
            ctx->run(false, TransferErrorCode::QUEUE_REJECTED, "CudaIpcTransferService worker queue rejected");
        }
    }
}

void CudaIpcTransferService::transferViaCudaIpc(const std::shared_ptr<CudaIpcTaskContext>& ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->isTimeout()) {
        ctx->run(false, TransferErrorCode::TIMEOUT, "CudaIpc task expired before copy");
        return;
    }

    const auto outcome = ctx->executeCopy(
        *region_manager_,
        [this](const std::vector<PeerCopySpan>& spans, std::string* err) { return executePeerCopy(spans, err); });
    switch (outcome) {
        case CudaIpcTaskContext::CopyOutcome::kOk:
            ctx->run(true);
            break;
        case CudaIpcTaskContext::CopyOutcome::kPeerUnsupportedFallback:
            ctx->finishFallback(::cuda_ipc_transfer::CUDA_IPC_TRANSFER_PEER_UNSUPPORTED, ctx->lastErrorMessage());
            break;
        case CudaIpcTaskContext::CopyOutcome::kBufferMismatch:
            ctx->run(false, TransferErrorCode::BUFFER_MISMATCH, ctx->lastErrorMessage());
            break;
        case CudaIpcTaskContext::CopyOutcome::kCancelled:
            ctx->run(false, TransferErrorCode::CANCELLED, ctx->lastErrorMessage());
            break;
        case CudaIpcTaskContext::CopyOutcome::kCopyFailed:
            ctx->run(false, TransferErrorCode::COPY_FAILED, ctx->lastErrorMessage());
            break;
    }
}

size_t CudaIpcTransferService::waitTaskCount() const {
    std::lock_guard<std::mutex> lock(wait_tasks_mutex_);
    return wait_tasks_.size();
}

}  // namespace cuda_ipc
}  // namespace transfer
}  // namespace rtp_llm
