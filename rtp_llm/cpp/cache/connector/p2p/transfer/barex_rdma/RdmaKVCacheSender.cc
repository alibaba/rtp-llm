#include "rtp_llm/cpp/cache/connector/p2p/transfer/barex_rdma/RdmaKVCacheSender.h"

#include <atomic>
#include <exception>

#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "aios/network/arpc/arpc/ANetRPCController.h"
#include "autil/NetUtil.h"
#include <algorithm>
#include <limits>
#include <memory>

namespace rtp_llm {
namespace transfer {
namespace barex_rdma {

namespace {

inline TransferErrorCode transRdmaErrorCode(::rdma_transfer::RdmaTransferErrorCodePB error_code) {
    switch (error_code) {
        case ::rdma_transfer::RDMA_TRANSFER_NONE_ERROR:
            return TransferErrorCode::OK;
        case ::rdma_transfer::RDMA_TRANSFER_BUFFER_MISMATCH:
            return TransferErrorCode::BUFFER_MISMATCH;
        case ::rdma_transfer::RDMA_TRANSFER_RDMA_FAILED:
            return TransferErrorCode::RDMA_FAILED;
        case ::rdma_transfer::RDMA_TRANSFER_CONTEXT_TIMEOUT:
            return TransferErrorCode::TIMEOUT;
        case ::rdma_transfer::RDMA_TRANSFER_TASK_CANCELLED:
            return TransferErrorCode::CANCELLED;
        case ::rdma_transfer::RDMA_TRANSFER_CONNECTION_FAILED:
            return TransferErrorCode::CONNECTION_FAILED;
        case ::rdma_transfer::RDMA_TRANSFER_NOT_INITIALIZED:
            return TransferErrorCode::NOT_INITIALIZED;
        case ::rdma_transfer::RDMA_TRANSFER_QUEUE_REJECTED:
            return TransferErrorCode::QUEUE_REJECTED;
        case ::rdma_transfer::RDMA_TRANSFER_COPY_FAILED:
            return TransferErrorCode::COPY_FAILED;
        case ::rdma_transfer::RDMA_TRANSFER_CONTEXT_DESTROYED:
            return TransferErrorCode::CONTEXT_DESTROYED;
        default:
            return TransferErrorCode::UNKNOWN;
    }
}

using TransferCompletion = std::function<void(TransferErrorCode, const std::string&)>;

const std::string kSubmissionException = "exception preparing or submitting RDMA control RPC";
const std::string kResponseException = "exception handling RDMA control RPC response";

void invokeTransferCompletion(const TransferCompletion& callback,
                              TransferErrorCode code,
                              const std::string& message) noexcept {
    try {
        callback(code, message);
    } catch (const std::exception& error) {
        RTP_LLM_LOG_ERROR("RDMA transfer completion callback threw: %s", error.what());
    } catch (...) {
        RTP_LLM_LOG_ERROR("RDMA transfer completion callback threw an unknown exception");
    }
}

class RdmaTransferClosure: public ::google::protobuf::Closure {
public:
    RdmaTransferClosure(const std::string&                                                      peer_ip,
                        uint32_t                                                                peer_port,
                        const std::shared_ptr<::rdma_transfer::RdmaLayerBlockTransferRequest>&  request,
                        const std::shared_ptr<::rdma_transfer::RdmaLayerBlockTransferResponse>& response,
                        std::unique_ptr<arpc::ANetRPCController>                                controller,
                        std::function<void(TransferErrorCode, const std::string&)>              callback,
                        RdmaControlRpcWindow::Permit                                           permit):
        peer_ip_(peer_ip),
        peer_port_(peer_port),
        request_(request),
        response_(response),
        controller_(std::move(controller)),
        callback_(std::move(callback)),
        permit_(std::move(permit)) {}

    void retainForRpc(const std::shared_ptr<RdmaTransferClosure>& self) noexcept {
        rpc_reference_ = self;
    }

    void failSubmission() noexcept {
        if (auto self = takeRpcReference()) {
            invokeTransferCompletion(callback_, TransferErrorCode::UNKNOWN, kSubmissionException);
        }
    }

    void Run() noexcept override {
        auto self = takeRpcReference();
        if (!self) {
            return;
        }
        try {
            TransferErrorCode error_code = TransferErrorCode::OK;
            std::string       error_msg;

            if (controller_->Failed()) {
                error_code = TransferErrorCode::RPC_FAILED;
                error_msg  = "rdma transfer failed: rpc_code=" + std::to_string(controller_->GetErrorCode())
                            + " " + controller_->ErrorText() + " peer [" + peer_ip_ + ":"
                            + std::to_string(peer_port_) + "]";
            } else if (response_->has_error_code()
                       && response_->error_code() != ::rdma_transfer::RDMA_TRANSFER_NONE_ERROR) {
                error_code = transRdmaErrorCode(response_->error_code());
                error_msg  = "wire_code=" + std::to_string(static_cast<int>(response_->error_code())) + ": "
                             + (response_->has_error_message() ? response_->error_message() : "");
            }

            if (error_code != TransferErrorCode::OK) {
                error_msg += " [received_at location=RDMATransferClosure::Run peer=" + peer_ip_ + ":"
                             + std::to_string(peer_port_) + " partition_layer_key=" + request_->unique_key() + "]";
                RTP_LLM_LOG_WARNING("P2P RDMA send RPC failed, partition_layer_key=%s peer=%s:%u "
                                    "transfer_code=%d transfer_name=%s rpc_code=%d wire_code=%d error=%s",
                                    request_->unique_key().c_str(),
                                    peer_ip_.c_str(),
                                    peer_port_,
                                    static_cast<int>(error_code),
                                    transferErrorCodeToString(error_code),
                                    controller_->GetErrorCode(),
                                    response_->has_error_code() ? static_cast<int>(response_->error_code()) : -1,
                                    error_msg.c_str());
            }
            invokeTransferCompletion(callback_, error_code, error_msg);
        } catch (const std::exception& error) {
            RTP_LLM_LOG_ERROR("RDMA transfer response handling threw: %s", error.what());
            invokeTransferCompletion(callback_, TransferErrorCode::UNKNOWN, kResponseException);
        } catch (...) {
            RTP_LLM_LOG_ERROR("RDMA transfer response handling threw an unknown exception");
            invokeTransferCompletion(callback_, TransferErrorCode::UNKNOWN, kResponseException);
        }
    }

private:
    std::shared_ptr<RdmaTransferClosure> takeRpcReference() noexcept {
        if (completed_.test_and_set(std::memory_order_acq_rel)) {
            return {};
        }
        permit_.release();
        return std::move(rpc_reference_);
    }

    std::string                                                      peer_ip_;
    uint32_t                                                         peer_port_;
    std::shared_ptr<::rdma_transfer::RdmaLayerBlockTransferRequest>  request_;
    std::shared_ptr<::rdma_transfer::RdmaLayerBlockTransferResponse> response_;
    std::unique_ptr<arpc::ANetRPCController>                           controller_;
    std::function<void(TransferErrorCode, const std::string&)>       callback_;
    RdmaControlRpcWindow::Permit                                     permit_;
    std::shared_ptr<RdmaTransferClosure>                              rpc_reference_;
    std::atomic_flag                                                 completed_ = ATOMIC_FLAG_INIT;
};

}  // anonymous namespace

RdmaKVCacheSender::RdmaKVCacheSender(const std::shared_ptr<IRdmaMemoryManager>& rdma_memory_manager,
                                     const kmonitor::MetricsReporterPtr&        metrics_reporter):
    rdma_memory_manager_(rdma_memory_manager), metrics_reporter_(metrics_reporter) {}

RdmaKVCacheSender::~RdmaKVCacheSender() {
    control_rpc_window_.stop();
}

void RdmaKVCacheSender::stop() {
    control_rpc_window_.stop();
    if (rdma_server_) {
        rdma_server_->stop();
    }
}

bool RdmaKVCacheSender::init(int64_t rdma_listen_port,
                             int tcp_io_thread_count,
                             int rdma_io_thread_count,
                             int rdma_worker_thread_count) {
    if (rdma_listen_port <= 0 || rdma_listen_port > std::numeric_limits<uint16_t>::max()) {
        RTP_LLM_LOG_ERROR("invalid Prefill RDMA listen port %ld", rdma_listen_port);
        return false;
    }
    if (!rdma_memory_manager_) {
        RTP_LLM_LOG_WARNING("rdma memory manager is null");
        return false;
    }

    tcp_client_ = std::make_shared<transfer::TcpClient>();
    if (!tcp_client_->init(tcp_io_thread_count)) {
        RTP_LLM_LOG_WARNING("create tcp client failed");
        return false;
    }

    // The rank-reserved port keeps each rank's advertised rkeys tied to its own listener.
    rdma_server_ = createRdmaServer(rdma_memory_manager_,
                                    static_cast<uint32_t>(rdma_listen_port),
                                    rdma_io_thread_count,
                                    rdma_worker_thread_count);
    if (!rdma_server_) {
        RTP_LLM_LOG_WARNING("create rdma server failed");
        return false;
    }
    return true;
}

bool RdmaKVCacheSender::regMem(const BlockInfo& block_info, uint64_t aligned_size) {
    if (!rdma_memory_manager_) {
        RTP_LLM_LOG_WARNING("rdma memory manager is null, regMem failed");
        return false;
    }
    return rdma_memory_manager_->regUserMr(block_info, aligned_size);
}

bool RdmaKVCacheSender::setBlockBufferInfo(::rdma_transfer::RdmaBlockBufferInfo* block_buffer_info,
                                           int64_t cache_key,
                                           const BlockInfo& block_info) {
    auto remote_buffer = rdma_memory_manager_->findMemoryMr(block_info);
    if (!remote_buffer || !remote_buffer->nic_rkeys || remote_buffer->nic_rkeys->empty()) {
        RTP_LLM_LOG_ERROR("RDMA send MR/rkey lookup failed, cache_key=%ld addr=%p size=%lu cuda=%d",
                          cache_key,
                          block_info.addr,
                          block_info.size_bytes,
                          block_info.is_cuda);
        return false;
    }

    block_buffer_info->set_len(static_cast<uint32_t>(block_info.size_bytes));
    auto* rdma_info = block_buffer_info->mutable_rdma_info();
    rdma_info->set_addr(remote_buffer->addr);
    for (const auto& [nicid, rkey] : *remote_buffer->nic_rkeys) {
        auto nic_rkey = rdma_info->add_nic_rkeys();
        nic_rkey->set_nicid(nicid);
        nic_rkey->set_rkey(rkey);
    }
    return true;
}

std::shared_ptr<::rdma_transfer::RdmaLayerBlockTransferRequest>
RdmaKVCacheSender::makeTransferRequest(const transfer::SendRequest&                           request,
                                       const std::shared_ptr<TransferClientMetricsCollector>& collector) {
    auto transfer_request = std::make_shared<::rdma_transfer::RdmaLayerBlockTransferRequest>();
    transfer_request->set_unique_key(request.unique_key);

    transfer_request->set_server_rdma_ip(autil::NetUtil::getBindIp());
    transfer_request->set_server_rdma_port(rdma_server_->getListenPort());

    if (request.block_info.empty()) {
        return nullptr;
    }

    for (const auto& [cache_key, kbi_ptr] : request.block_info) {
        if (!kbi_ptr) {
            continue;
        }
        const auto& kbi                  = *kbi_ptr;
        auto        cache_key_block_info = transfer_request->add_blocks();
        cache_key_block_info->set_key(kbi.cache_key);

        for (const auto& block : kbi.blocks) {
            if (block.addr == nullptr || block.size_bytes == 0) {
                continue;
            }
            auto block_buffer_info = cache_key_block_info->add_blocks();
            if (!setBlockBufferInfo(block_buffer_info, kbi.cache_key, block)) {
                return nullptr;
            }
            collector->block_count++;
            collector->total_block_size += block.size_bytes;
        }
    }
    return transfer_request;
}

void RdmaKVCacheSender::loadToRemote(
    const SendRequest&                                                     request,
    const std::shared_ptr<::rdma_transfer::RdmaLayerBlockTransferRequest>& transfer_request,
    const TransferCompletion&                                             callback,
    RdmaControlRpcWindow::Permit                                           permit) {
    std::shared_ptr<RdmaTransferClosure> closure;
    const auto fail = [&](TransferErrorCode code, const std::string& error) noexcept {
        permit.release();
        invokeTransferCompletion(callback, code, error);
    };
    try {
        if (request.deadline_ms <= currentTimeMs()) {
            fail(TransferErrorCode::TIMEOUT, "transfer deadline expired before RDMA submission");
            return;
        }
        auto channel = tcp_client_->getChannel(request.ip, request.port);
        if (!channel) {
            fail(TransferErrorCode::CONNECTION_FAILED, "get channel failed");
            return;
        }

        const auto remaining_ms = request.deadline_ms - currentTimeMs();
        if (request.is_cancelled && request.is_cancelled()) {
            fail(TransferErrorCode::CANCELLED, "transfer cancelled before RDMA submission");
            return;
        }
        if (remaining_ms <= 0) {
            fail(TransferErrorCode::TIMEOUT, "transfer deadline expired during RDMA preparation");
            return;
        }
        const auto timeout_ms = std::min<int64_t>(remaining_ms, std::numeric_limits<int32_t>::max());
        transfer_request->set_timeout_ms(timeout_ms);
        auto transfer_response = std::make_shared<::rdma_transfer::RdmaLayerBlockTransferResponse>();
        auto controller = std::make_unique<arpc::ANetRPCController>();
        controller->SetExpireTime(timeout_ms);

        ::rdma_transfer::RdmaTransferService_Stub stub((::google::protobuf::RpcChannel*)(channel.get()),
                                                       ::google::protobuf::Service::STUB_DOESNT_OWN_CHANNEL);
        auto* rpc_controller = controller.get();
        closure = std::make_shared<RdmaTransferClosure>(request.ip, request.port, transfer_request, transfer_response,
                                                        std::move(controller), callback, std::move(permit));
        closure->retainForRpc(closure);
        // ANet's nonblocking CallMethod may run a rejection inline. Keep the
        // caller's reference until it returns. The paired ANet implementation
        // has no throwing operation after PostPacket accepts the request.
        stub.transfer(rpc_controller, transfer_request.get(), transfer_response.get(), closure.get());
        return;
    } catch (const std::exception& error) {
        RTP_LLM_LOG_ERROR("RDMA control RPC submission threw for %s:%u: %s",
                          request.ip.c_str(), request.port, error.what());
    } catch (...) {
        RTP_LLM_LOG_ERROR("RDMA control RPC submission threw for %s:%u", request.ip.c_str(), request.port);
    }
    if (closure) {
        closure->failSubmission();
    } else {
        fail(TransferErrorCode::UNKNOWN, kSubmissionException);
    }
}

void RdmaKVCacheSender::send(const transfer::SendRequest&                               request,
                             std::function<void(TransferErrorCode, const std::string&)> callback) {
    if (!callback) {
        RTP_LLM_LOG_ERROR("send callback is null");
        return;
    }

    auto collector     = std::make_shared<TransferClientMetricsCollector>();
    auto start_time_us = currentTimeUs();
    TransferCompletion callback2 =
        [callback = std::move(callback), collector, start_time_us, metrics_reporter = metrics_reporter_](
            TransferErrorCode error_code, const std::string& error_msg) noexcept {
            collector->success    = (error_code == TransferErrorCode::OK);
            collector->latency_us = currentTimeUs() - start_time_us;
            try {
                if (metrics_reporter) {
                    metrics_reporter->report<TransferMetric, TransferClientMetricsCollector>(nullptr, collector.get());
                }
            } catch (...) {
                RTP_LLM_LOG_ERROR("RDMA transfer completion metrics threw");
            }
            invokeTransferCompletion(callback, error_code, error_msg);
        };

    if (request.is_cancelled && request.is_cancelled()) {
        callback2(TransferErrorCode::CANCELLED, "transfer cancelled before RDMA preparation");
        return;
    }
    if (request.deadline_ms <= currentTimeMs()) {
        callback2(TransferErrorCode::TIMEOUT, "transfer deadline expired before RDMA preparation");
        return;
    }
    auto transfer_request = makeTransferRequest(request, collector);
    if (!transfer_request) {
        callback2(TransferErrorCode::BUILD_REQUEST_FAILED, "make rdma transfer request failed");
        return;
    }

    const auto credit_begin = RdmaControlRpcWindow::Clock::now();
    const auto remaining_ms = request.deadline_ms - currentTimeMs();
    if (remaining_ms <= 0) {
        callback2(TransferErrorCode::TIMEOUT, "transfer deadline expired during RDMA preparation");
        return;
    }
    const auto credit_deadline =
        credit_begin + std::chrono::milliseconds(std::min<int64_t>(remaining_ms, std::numeric_limits<int32_t>::max()));

    // The protobuf owns all metadata needed by the RPC. The completion
    // callback retains the caller's source buffer lease through deferral.
    SendRequest route;
    route.ip = request.ip;
    route.port = request.port;
    route.deadline_ms = request.deadline_ms;
    route.is_cancelled = request.is_cancelled;
    using Status = RdmaControlRpcWindow::Status;
    control_rpc_window_.submit(
        request.ip,
        request.port,
        credit_deadline,
        request.is_cancelled,
        [this, route = std::move(route), transfer_request = std::move(transfer_request),
         callback = std::move(callback2), collector, credit_begin](
            Status status, std::optional<RdmaControlRpcWindow::Permit> permit) {
            collector->control_credit_wait_us = std::chrono::duration_cast<std::chrono::microseconds>(
                RdmaControlRpcWindow::Clock::now() - credit_begin).count();
            switch (status) {
                case Status::ACQUIRED:
                    loadToRemote(route, transfer_request, callback, std::move(*permit));
                    return;
                case Status::CANCELLED:
                    callback(TransferErrorCode::CANCELLED, "transfer cancelled while waiting for RDMA control RPC credit");
                    return;
                case Status::CANCEL_CHECK_FAILED:
                    callback(TransferErrorCode::UNKNOWN, "cancellation check threw while waiting for RDMA control RPC credit");
                    return;
                case Status::EXPIRED:
                    callback(TransferErrorCode::TIMEOUT, "transfer deadline expired waiting for RDMA control RPC credit");
                    return;
                case Status::QUEUE_FULL:
                    callback(TransferErrorCode::QUEUE_REJECTED, "RDMA control RPC credit wait queue is full");
                    return;
                case Status::STOPPED:
                    callback(TransferErrorCode::CONTEXT_DESTROYED, "RDMA control RPC credit window stopped");
                    return;
            }
        });
}

}  // namespace barex_rdma
}  // namespace transfer
}  // namespace rtp_llm
