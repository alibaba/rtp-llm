#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcBackendFactory.h"

#include "rtp_llm/cpp/cache/connector/p2p/transfer/TcpBackendFactory.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcKVCacheReceiver.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcKVCacheSender.h"
#include "rtp_llm/cpp/utils/Logger.h"

#include <chrono>
#include <cstdint>
#include <utility>

namespace rtp_llm::transfer {

TransferBackendPair createCudaIpcBackend(const TransferBackendConfig&        config,
                                         TransferBackendRole                 role,
                                         const kmonitor::MetricsReporterPtr& metrics_reporter,
                                         const IKVCacheSenderPtr&            explicit_fallback_sender) {
    TransferBackendPair result;
    if (role == TransferBackendRole::kSender) {
        IKVCacheSenderPtr fallback = explicit_fallback_sender;
        if (!fallback) {
            fallback = createTcpBackend(config, TransferBackendRole::kSender, metrics_reporter).sender;
            if (!fallback) {
                RTP_LLM_LOG_ERROR("createCudaIpcBackend: failed to create TCP fallback sender");
                return {};
            }
        }
        auto       sender  = std::make_shared<cuda_ipc::CudaIpcKVCacheSender>(metrics_reporter, std::move(fallback));
        const auto idle_ms = config.tcp_channel_idle_ttl_ms > 0 ? config.tcp_channel_idle_ttl_ms : int64_t{0};
        const auto sweep_n = config.tcp_channel_sweep_interval_calls > 0 ?
                                 static_cast<std::uint64_t>(config.tcp_channel_sweep_interval_calls) :
                                 std::uint64_t{0};
        if (!sender->init(config.messager_io_thread_count, std::chrono::milliseconds(idle_ms), sweep_n)) {
            RTP_LLM_LOG_ERROR("createCudaIpcBackend: CudaIpcKVCacheSender init failed");
            return {};
        }
        result.sender = std::move(sender);
    } else {
        auto receiver = std::make_shared<cuda_ipc::CudaIpcKVCacheReceiver>(metrics_reporter);
        if (!receiver->init(static_cast<uint32_t>(config.cache_store_listen_port),
                            config.messager_io_thread_count,
                            config.messager_worker_thread_count,
                            static_cast<uint32_t>(config.cache_store_tcp_anet_rpc_thread_num),
                            static_cast<uint32_t>(config.cache_store_tcp_anet_rpc_queue_num),
                            config.transfer_wait_check_interval_us,
                            static_cast<uint32_t>(config.cache_store_tcp_worker_queue_size),
                            /*streams_per_device=*/4,
                            /*enable_tcp_fallback=*/true)) {
            RTP_LLM_LOG_ERROR("createCudaIpcBackend: CudaIpcKVCacheReceiver init failed");
            return {};
        }
        result.receiver = std::move(receiver);
    }
    return result;
}

}  // namespace rtp_llm::transfer
