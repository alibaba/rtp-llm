#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcKVCacheSender.h"

#include "aios/network/arpc/arpc/ANetRPCController.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"

#include <algorithm>
#include <limits>
#include <unordered_map>

namespace rtp_llm {
namespace transfer {
namespace cuda_ipc {

namespace {

std::string peerKey(const std::string& ip, uint32_t port) {
    return ip + ":" + std::to_string(port);
}

TransferErrorCode fromPbErrorCode(::cuda_ipc_transfer::CudaIpcTransferErrorCodePB pb_code) {
    switch (pb_code) {
        case ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_NONE_ERROR:
            return TransferErrorCode::OK;
        case ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_BUFFER_MISMATCH:
            return TransferErrorCode::BUFFER_MISMATCH;
        case ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_CONTEXT_TIMEOUT:
            return TransferErrorCode::TIMEOUT;
        case ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_CONTEXT_DESTROYED:
            return TransferErrorCode::CONTEXT_DESTROYED;
        case ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_TASK_CANCELLED:
            return TransferErrorCode::CANCELLED;
        case ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_PEER_NOT_LOCAL:
        case ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_PEER_UNSUPPORTED:
            return TransferErrorCode::BUILD_REQUEST_FAILED;
        case ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_NOT_INITIALIZED:
            return TransferErrorCode::NOT_INITIALIZED;
        case ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_QUEUE_REJECTED:
            return TransferErrorCode::QUEUE_REJECTED;
        case ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_COPY_FAILED:
            return TransferErrorCode::COPY_FAILED;
        default:
            return TransferErrorCode::UNKNOWN;
    }
}

class CudaIpcTransferClosure: public ::google::protobuf::Closure {
public:
    CudaIpcTransferClosure(
        std::string                                                             peer_key,
        std::shared_ptr<CudaIpcKVCacheSender::PeerCapabilityCache>              peer_cache,
        std::shared_ptr<transfer::SendRequest>                                  fallback_request,
        std::shared_ptr<::cuda_ipc_transfer::CudaIpcLayerBlockTransferRequest>  rpc_request,
        std::shared_ptr<::cuda_ipc_transfer::CudaIpcLayerBlockTransferResponse> rpc_response,
        arpc::ANetRPCController*                                                controller,
        std::shared_ptr<TransferClientMetricsCollector>                         collector,
        kmonitor::MetricsReporterPtr                                            metrics_reporter,
        IKVCacheSenderPtr                                                       fallback_sender,
        std::function<void(TransferErrorCode, const std::string&)>              callback):
        peer_key_(std::move(peer_key)),
        peer_cache_(std::move(peer_cache)),
        fallback_request_(std::move(fallback_request)),
        rpc_request_(std::move(rpc_request)),
        rpc_response_(std::move(rpc_response)),
        controller_(controller),
        collector_(std::move(collector)),
        metrics_reporter_(std::move(metrics_reporter)),
        fallback_sender_(std::move(fallback_sender)),
        callback_(std::move(callback)),
        start_time_us_(currentTimeUs()) {}

    ~CudaIpcTransferClosure() override {
        delete controller_;
    }

    void Run() override {
        bool              ok         = true;
        TransferErrorCode error_code = TransferErrorCode::OK;
        std::string       error_msg;

        if (controller_->Failed()) {
            ok         = false;
            error_code = TransferErrorCode::RPC_FAILED;
            error_msg  = "CUDA IPC RPC failed, peer=" + peer_key_ + " err=" + controller_->ErrorText();
        } else if (rpc_response_->error_code() != ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_NONE_ERROR) {
            const auto pb_code = rpc_response_->error_code();
            if (pb_code == ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_PEER_NOT_LOCAL
                || pb_code == ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_PEER_UNSUPPORTED) {
                if (peer_cache_) {
                    std::lock_guard<std::mutex> lock(peer_cache_->mutex);
                    peer_cache_->fallback_peers.insert(peer_key_);
                    peer_cache_->verified_ipc_peers.erase(peer_key_);
                }
                if (fallback_sender_ && fallback_request_) {
                    RTP_LLM_LOG_INFO("CUDA IPC falling back to RDMA/TCP for peer=%s reason=%s",
                                     peer_key_.c_str(),
                                     rpc_response_->error_message().c_str());
                    auto cb      = std::move(callback_);
                    auto fb      = std::move(fallback_sender_);
                    auto req_ptr = std::move(fallback_request_);
                    delete this;
                    fb->send(*req_ptr, std::move(cb));
                    return;
                }
            }
            ok         = false;
            error_code = fromPbErrorCode(pb_code);
            error_msg  = rpc_response_->error_message();
        } else if (peer_cache_ && fallback_request_) {
            // Peer confirmed working over CUDA IPC; subsequent sends avoid copying SendRequest.
            std::lock_guard<std::mutex> lock(peer_cache_->mutex);
            peer_cache_->verified_ipc_peers.insert(peer_key_);
        }

        if (collector_) {
            collector_->success    = ok;
            collector_->latency_us = currentTimeUs() - start_time_us_;
            if (metrics_reporter_) {
                metrics_reporter_->report<TransferMetric, TransferClientMetricsCollector>(nullptr, collector_.get());
            }
        }
        if (callback_) {
            callback_(error_code, error_msg);
        }
        delete this;
    }

private:
    std::string                                                             peer_key_;
    std::shared_ptr<CudaIpcKVCacheSender::PeerCapabilityCache>              peer_cache_;
    std::shared_ptr<transfer::SendRequest>                                  fallback_request_;
    std::shared_ptr<::cuda_ipc_transfer::CudaIpcLayerBlockTransferRequest>  rpc_request_;
    std::shared_ptr<::cuda_ipc_transfer::CudaIpcLayerBlockTransferResponse> rpc_response_;
    arpc::ANetRPCController*                                                controller_;
    std::shared_ptr<TransferClientMetricsCollector>                         collector_;
    kmonitor::MetricsReporterPtr                                            metrics_reporter_;
    IKVCacheSenderPtr                                                       fallback_sender_;
    std::function<void(TransferErrorCode, const std::string&)>              callback_;
    int64_t                                                                 start_time_us_ = 0;
};

}  // namespace

CudaIpcKVCacheSender::CudaIpcKVCacheSender(const kmonitor::MetricsReporterPtr& metrics_reporter,
                                           IKVCacheSenderPtr                   fallback_sender):
    region_manager_(std::make_shared<CudaIpcRegionManager>()),
    metrics_reporter_(metrics_reporter),
    fallback_sender_(std::move(fallback_sender)),
    peer_cache_(std::make_shared<PeerCapabilityCache>()) {}

bool CudaIpcKVCacheSender::init(int                       io_thread_count,
                                std::chrono::milliseconds channel_idle_ttl,
                                std::uint64_t             sweep_interval_calls) {
    tcp_client_ = std::make_shared<transfer::TcpClient>();
    if (!tcp_client_->init(io_thread_count, channel_idle_ttl, sweep_interval_calls)) {
        RTP_LLM_LOG_ERROR("CudaIpcKVCacheSender init failed: TcpClient init failed");
        tcp_client_.reset();
        return false;
    }
    return true;
}

bool CudaIpcKVCacheSender::regMem(const BlockInfo& block_info, uint64_t aligned_size) {
    bool fallback_ok = true;
    if (fallback_sender_) {
        fallback_ok = fallback_sender_->regMem(block_info, aligned_size);
    }
    if (block_info.is_cuda && block_info.addr != nullptr && block_info.size_bytes > 0) {
        (void)region_manager_->registerBuffer(
            block_info.addr, block_info.size_bytes, block_info.device_index, block_info.is_cuda);
    }
    return fallback_ok;
}

void CudaIpcKVCacheSender::markPeerRequiresFallback(const std::string& ip, uint32_t port) {
    std::lock_guard<std::mutex> lock(peer_cache_->mutex);
    const std::string           key = peerKey(ip, port);
    peer_cache_->fallback_peers.insert(key);
    peer_cache_->verified_ipc_peers.erase(key);
}

bool CudaIpcKVCacheSender::buildTransferRequest(
    const transfer::SendRequest&                                                  request,
    const std::shared_ptr<::cuda_ipc_transfer::CudaIpcLayerBlockTransferRequest>& out_req,
    int64_t*                                                                      out_block_count,
    int64_t*                                                                      out_total_bytes) {
    out_req->set_unique_key(request.unique_key);
    out_req->set_sender_host_id(region_manager_->localHostId());
    out_req->set_sender_pid(region_manager_->localPid());
    out_req->set_sender_instance_id(region_manager_->localInstanceId());

    auto                   exported = region_manager_->exportAllRegions();
    CudaIpcPoolHandle      cached_region{};
    std::vector<uint64_t>  added_region_ids;
    int64_t                block_count = 0;
    int64_t                total_bytes = 0;

    auto resolve_local_region = [&](const BlockInfo& info, CudaIpcPoolHandle* out_region) -> bool {
        const uintptr_t addr_uptr = reinterpret_cast<uintptr_t>(info.addr);
        if (cached_region.base_addr != 0 && addr_uptr >= cached_region.base_addr) {
            const uint64_t rel = static_cast<uint64_t>(addr_uptr) - cached_region.base_addr;
            if (rel <= cached_region.region_size && info.size_bytes <= cached_region.region_size - rel) {
                *out_region = cached_region;
                return true;
            }
        }
        auto it = std::upper_bound(exported.begin(),
                                   exported.end(),
                                   static_cast<uint64_t>(addr_uptr),
                                   [](uint64_t addr, const CudaIpcPoolHandle& h) { return addr < h.base_addr; });
        if (it != exported.begin()) {
            --it;
            if (addr_uptr >= it->base_addr) {
                const uint64_t rel = static_cast<uint64_t>(addr_uptr) - it->base_addr;
                if (rel <= it->region_size && info.size_bytes <= it->region_size - rel) {
                    cached_region = *it;
                    *out_region   = cached_region;
                    return true;
                }
            }
        }
        if (!region_manager_->getOrRegisterRegion(
                info.addr, info.size_bytes, info.device_index, info.is_cuda, out_region)) {
            return false;
        }
        cached_region = *out_region;
        exported      = region_manager_->exportAllRegions();
        return true;
    };

    auto ensure_region_added = [&](const CudaIpcPoolHandle& region) {
        if (std::find(added_region_ids.begin(), added_region_ids.end(), region.region_id) != added_region_ids.end()) {
            return;
        }
        added_region_ids.push_back(region.region_id);
        auto* reg_pb = out_req->add_regions();
        reg_pb->set_region_id(region.region_id);
        reg_pb->set_device_index(region.device_index);
        reg_pb->set_region_size(region.region_size);
        if (region.has_ipc_handle) {
            reg_pb->set_ipc_handle(region.ipc_handle.data(), region.ipc_handle.size());
        }
    };

    bool use_flat = !request.block_info.empty();
    if (use_flat) {
        for (const auto& [cache_key, kbi_ptr] : request.block_info) {
            (void)cache_key;
            if (!kbi_ptr || kbi_ptr->blocks.size() != 1) {
                use_flat = false;
                break;
            }
        }
    }

    if (use_flat) {
        auto safe_diff_i64 = [](__int128 a, __int128 b, int64_t* out) -> bool {
            const __int128 d = b - a;
            if (d < std::numeric_limits<int64_t>::min() || d > std::numeric_limits<int64_t>::max()) {
                return false;
            }
            *out = static_cast<int64_t>(d);
            return true;
        };

        struct FlatRun {
            int64_t  start_key;
            uint64_t count;
            int64_t  key_step;
            uint64_t region_id;
            uint64_t start_offset;
            int64_t  offset_step;
            uint32_t len;
            int32_t  dev;
            int64_t  last_key;
            uint64_t last_offset;
        };

        auto append_run = [&](std::vector<FlatRun>& runs,
                              int64_t               key,
                              uint64_t              region_id,
                              uint64_t              offset,
                              uint32_t              len,
                              int32_t               dev) {
            if (!runs.empty()) {
                auto&   r      = runs.back();
                int64_t k_step = 0;
                int64_t o_step = 0;
                if (r.region_id == region_id && r.len == len && r.dev == dev
                    && safe_diff_i64(static_cast<__int128>(r.last_key), static_cast<__int128>(key), &k_step)
                    && safe_diff_i64(static_cast<__int128>(r.last_offset), static_cast<__int128>(offset), &o_step)) {
                    if (r.count == 1) {
                        r.key_step    = k_step;
                        r.offset_step = o_step;
                        r.count       = 2;
                        r.last_key    = key;
                        r.last_offset = offset;
                        return;
                    }
                    if (k_step == r.key_step && o_step == r.offset_step) {
                        ++r.count;
                        r.last_key    = key;
                        r.last_offset = offset;
                        return;
                    }
                }
            }
            runs.push_back(FlatRun{key, 1, 0, region_id, offset, 0, len, dev, key, offset});
        };

        // Fast streaming path: pack directly into runs without sorting when the input
        // already forms <= 64 constant-stride runs (zero extra allocation / O(N log N) sort).
        constexpr size_t     kMaxStreamRuns = 64;
        std::vector<FlatRun> runs;
        runs.reserve(16);
        bool stream_overflow = false;

        for (const auto& [cache_key, kbi_ptr] : request.block_info) {
            const auto& info = kbi_ptr->blocks.front();
            if (info.addr == nullptr || info.size_bytes == 0) {
                append_run(runs, cache_key, 0, 0, 0, info.device_index);
                ++block_count;
            } else {
                if (!info.is_cuda) {
                    return false;
                }
                CudaIpcPoolHandle region;
                if (!resolve_local_region(info, &region)) {
                    return false;
                }
                const uintptr_t addr_uptr = reinterpret_cast<uintptr_t>(info.addr);
                const uint64_t  offset    = static_cast<uint64_t>(addr_uptr) - region.base_addr;
                append_run(runs,
                           cache_key,
                           region.region_id,
                           offset,
                           static_cast<uint32_t>(info.size_bytes),
                           region.device_index);
                ensure_region_added(region);
                ++block_count;
                total_bytes += static_cast<int64_t>(info.size_bytes);
            }
            if (runs.size() > kMaxStreamRuns) {
                stream_overflow = true;
                break;
            }
        }

        if (stream_overflow) {
            struct FlatEntry {
                uint64_t region_id;
                uint64_t offset;
                uint32_t len;
                int32_t  dev;
                int64_t  key;
            };
            std::vector<FlatEntry> entries;
            entries.reserve(request.block_info.size());
            block_count = 0;
            total_bytes = 0;

            for (const auto& [cache_key, kbi_ptr] : request.block_info) {
                const auto& info = kbi_ptr->blocks.front();
                if (info.addr == nullptr || info.size_bytes == 0) {
                    entries.push_back(FlatEntry{0, 0, 0, info.device_index, cache_key});
                    ++block_count;
                    continue;
                }
                if (!info.is_cuda) {
                    return false;
                }
                CudaIpcPoolHandle region;
                if (!resolve_local_region(info, &region)) {
                    return false;
                }
                const uintptr_t addr_uptr = reinterpret_cast<uintptr_t>(info.addr);
                const uint64_t  offset    = static_cast<uint64_t>(addr_uptr) - region.base_addr;
                entries.push_back(FlatEntry{
                    region.region_id, offset, static_cast<uint32_t>(info.size_bytes), region.device_index, cache_key});
                ensure_region_added(region);
                ++block_count;
                total_bytes += static_cast<int64_t>(info.size_bytes);
            }

            std::sort(entries.begin(), entries.end(), [](const FlatEntry& a, const FlatEntry& b) {
                if (a.region_id != b.region_id) {
                    return a.region_id < b.region_id;
                }
                if (a.offset != b.offset) {
                    return a.offset < b.offset;
                }
                return a.key < b.key;
            });

            runs.clear();
            runs.reserve(std::min<size_t>(entries.size(), 64));
            for (const auto& e : entries) {
                append_run(runs, e.key, e.region_id, e.offset, e.len, e.dev);
            }
        }

        // Canonicalize descending key runs into ascending order and sort runs by start_key
        // so Receiver can match runs in O(1) without touching per-key hash maps.
        for (auto& r : runs) {
            if (r.count > 1 && r.key_step < 0) {
                const __int128 end_key = static_cast<__int128>(r.start_key)
                                         + static_cast<__int128>(r.count - 1) * static_cast<__int128>(r.key_step);
                const __int128 end_off = static_cast<__int128>(r.start_offset)
                                         + static_cast<__int128>(r.count - 1) * static_cast<__int128>(r.offset_step);
                if (end_key >= std::numeric_limits<int64_t>::min() && end_key <= std::numeric_limits<int64_t>::max()
                    && end_off >= 0) {
                    r.start_key    = static_cast<int64_t>(end_key);
                    r.start_offset = static_cast<uint64_t>(end_off);
                    r.key_step     = -r.key_step;
                    r.offset_step  = -r.offset_step;
                }
            }
        }
        if (runs.size() > 1) {
            std::sort(runs.begin(), runs.end(), [](const FlatRun& a, const FlatRun& b) {
                if (a.start_key != b.start_key) {
                    return a.start_key < b.start_key;
                }
                return a.count < b.count;
            });
        }

        const int nr = static_cast<int>(runs.size());
        out_req->mutable_flat_run_start_keys()->Reserve(nr);
        out_req->mutable_flat_run_counts()->Reserve(nr);
        out_req->mutable_flat_run_key_steps()->Reserve(nr);
        out_req->mutable_flat_run_region_ids()->Reserve(nr);
        out_req->mutable_flat_run_start_offsets()->Reserve(nr);
        out_req->mutable_flat_run_offset_steps()->Reserve(nr);
        out_req->mutable_flat_run_lens()->Reserve(nr);
        out_req->mutable_flat_run_device_indices()->Reserve(nr);
        for (const auto& r : runs) {
            out_req->add_flat_run_start_keys(r.start_key);
            out_req->add_flat_run_counts(r.count);
            out_req->add_flat_run_key_steps(r.key_step);
            out_req->add_flat_run_region_ids(r.region_id);
            out_req->add_flat_run_start_offsets(r.start_offset);
            out_req->add_flat_run_offset_steps(r.offset_step);
            out_req->add_flat_run_lens(r.len);
            out_req->add_flat_run_device_indices(r.dev);
        }
    } else {
        for (const auto& [cache_key, kbi_ptr] : request.block_info) {
            auto* key_pb = out_req->add_blocks();
            key_pb->set_key(cache_key);
            if (!kbi_ptr) {
                continue;
            }
            for (const auto& info : kbi_ptr->blocks) {
                auto* span_pb = key_pb->add_blocks();
                if (info.addr == nullptr || info.size_bytes == 0) {
                    span_pb->set_region_id(0);
                    span_pb->set_offset_bytes(0);
                    span_pb->set_len(0);
                    span_pb->set_device_index(info.device_index);
                    continue;
                }
                if (!info.is_cuda) {
                    return false;
                }
                CudaIpcPoolHandle region;
                if (!resolve_local_region(info, &region)) {
                    return false;
                }
                const uintptr_t addr_uptr = reinterpret_cast<uintptr_t>(info.addr);
                const uint64_t  offset    = static_cast<uint64_t>(addr_uptr) - region.base_addr;

                span_pb->set_region_id(region.region_id);
                span_pb->set_offset_bytes(offset);
                span_pb->set_len(static_cast<uint32_t>(info.size_bytes));
                span_pb->set_device_index(region.device_index);

                ensure_region_added(region);
                ++block_count;
                total_bytes += static_cast<int64_t>(info.size_bytes);
            }
        }
    }

    if (out_block_count) {
        *out_block_count = block_count;
    }
    if (out_total_bytes) {
        *out_total_bytes = total_bytes;
    }
    return true;
}

void CudaIpcKVCacheSender::sendViaFallback(const transfer::SendRequest&                               request,
                                           std::function<void(TransferErrorCode, const std::string&)> callback,
                                           const std::string&                                         reason) {
    if (fallback_sender_) {
        RTP_LLM_LOG_DEBUG("CudaIpcKVCacheSender delegating to fallback sender, peer=%s:%u reason=%s",
                          request.ip.c_str(),
                          request.port,
                          reason.c_str());
        fallback_sender_->send(request, std::move(callback));
        return;
    }
    if (callback) {
        callback(TransferErrorCode::BUILD_REQUEST_FAILED, "CUDA IPC unavailable and fallback disabled: " + reason);
    }
}

void CudaIpcKVCacheSender::send(const transfer::SendRequest&                               request,
                                std::function<void(TransferErrorCode, const std::string&)> callback) {
    if (!tcp_client_) {
        if (callback) {
            callback(TransferErrorCode::NOT_INITIALIZED, "CudaIpcKVCacheSender not initialized");
        }
        return;
    }

    const std::string key                  = peerKey(request.ip, request.port);
    bool              peer_cached_fallback = false;
    {
        std::lock_guard<std::mutex> lock(peer_cache_->mutex);
        peer_cached_fallback = peer_cache_->fallback_peers.find(key) != peer_cache_->fallback_peers.end();
    }
    if (peer_cached_fallback || !region_manager_->isLocalHostIp(request.ip)
        || !CudaIpcRegionManager::isCudaAvailable()) {
        sendViaFallback(request,
                        std::move(callback),
                        peer_cached_fallback ? "cached fallback peer" : "non-local peer or no CUDA");
        return;
    }

    auto rpc_request = std::make_shared<::cuda_ipc_transfer::CudaIpcLayerBlockTransferRequest>();
    int64_t block_count = 0;
    int64_t total_bytes = 0;
    if (!buildTransferRequest(request, rpc_request, &block_count, &total_bytes)) {
        sendViaFallback(request, std::move(callback), "non-CUDA or non-IPC source buffer");
        return;
    }

    const int64_t now_ms       = currentTimeMs();
    const int64_t remaining_ms = request.deadline_ms - now_ms;
    if (remaining_ms <= 0) {
        if (callback) {
            callback(TransferErrorCode::TIMEOUT, "transfer deadline already exceeded");
        }
        return;
    }
    const int64_t timeout_ms = std::min<int64_t>(remaining_ms, std::numeric_limits<int32_t>::max());
    rpc_request->set_timeout_ms(timeout_ms);

    auto channel = tcp_client_->getChannel(request.ip, request.port);
    if (!channel) {
        if (callback) {
            callback(TransferErrorCode::CONNECTION_FAILED, "failed to get ARPC channel to " + key);
        }
        return;
    }

    auto collector              = std::make_shared<TransferClientMetricsCollector>();
    collector->block_count      = block_count;
    collector->total_block_size = total_bytes;

    auto rpc_response = std::make_shared<::cuda_ipc_transfer::CudaIpcLayerBlockTransferResponse>();
    auto* controller  = new arpc::ANetRPCController();
    controller->SetExpireTime(timeout_ms);

    std::shared_ptr<transfer::SendRequest> fallback_request;
    if (fallback_sender_) {
        fallback_request = std::make_shared<transfer::SendRequest>(request);
    }

    auto* closure = new CudaIpcTransferClosure(
        key,
        peer_cache_,
        std::move(fallback_request),
        rpc_request,
        rpc_response,
        controller,
        collector,
        metrics_reporter_,
        fallback_sender_,
        std::move(callback));

    ::cuda_ipc_transfer::CudaIpcTransferService_Stub stub(
        reinterpret_cast<::google::protobuf::RpcChannel*>(channel.get()),
        ::google::protobuf::Service::STUB_DOESNT_OWN_CHANNEL);
    stub.transfer(controller, rpc_request.get(), rpc_response.get(), closure);
}

}  // namespace cuda_ipc
}  // namespace transfer
}  // namespace rtp_llm
