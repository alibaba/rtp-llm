#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorBackend.h"

#include "rtp_llm/cpp/utils/Logger.h"
#include <exception>

namespace rtp_llm::p2p_internal {

transfer::TransferBackendPair createAndRegisterTransferBackend(
    const P2PConnectorWorkerConfig&             config,
    const std::shared_ptr<LayerBlockConverter>& layer_block_converter,
    transfer::TransferBackendRole               role,
    const kmonitor::MetricsReporterPtr&         metrics_reporter) {
    if (!layer_block_converter) {
        RTP_LLM_LOG_ERROR("init failed: layer_block_converter is null");
        return {};
    }

    const bool cuda_ipc_mode = config.transfer_backend_config.cache_store_cuda_ipc_mode;
    const bool rdma_mode     = config.transfer_backend_config.cache_store_rdma_mode;
    auto       backend       = cuda_ipc_mode ? transfer::TransferBackend::kCudaIpc :
                               (rdma_mode ? transfer::TransferBackend::kBarexRdma : transfer::TransferBackend::kTcp);
    const char* backend_name = cuda_ipc_mode ? "kCudaIpc" : (rdma_mode ? "kBarexRdma" : "kTcp");
    RTP_LLM_LOG_INFO(
        "P2PConnectorWorker init: effective_cache_store_rdma_mode=%d cuda_ipc_mode=%d -> TransferBackend=%s",
        rdma_mode ? 1 : 0,
        cuda_ipc_mode ? 1 : 0,
        backend_name);

    transfer::TransferBackendPair backend_pair;
    try {
        backend_pair = transfer::createTransferBackend(backend, config.transfer_backend_config, role, metrics_reporter);
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("init failed: createTransferBackend threw for backend=%s, error=%s",
                          backend_name,
                          e.what());
        return {};
    } catch (...) {
        RTP_LLM_LOG_ERROR("init failed: createTransferBackend threw unknown exception for backend=%s",
                          backend_name);
        return {};
    }

    auto& [sender, receiver] = backend_pair;
    if ((role == transfer::TransferBackendRole::kSender && !sender)
        || (role == transfer::TransferBackendRole::kReceiver && !receiver)) {
        RTP_LLM_LOG_ERROR("init failed: createTransferBackend failed for backend=%s",
                          backend_name);
        return {};
    }

    auto buffers = layer_block_converter->getAllBuffers();
    for (auto& [block_info, size] : buffers) {
        if (sender && !sender->regMem(block_info, size)) {
            RTP_LLM_LOG_ERROR("init failed: sender regMem failed, addr: %p, size: %ld", block_info.addr, size);
            return {};
        }
        if (receiver && !receiver->regMem(block_info, size)) {
            if (rdma_mode) {
                RTP_LLM_LOG_ERROR("init failed: receiver regMem failed in RDMA mode, addr: %p, size: %ld",
                                  block_info.addr,
                                  size);
                return {};
            }
            RTP_LLM_LOG_WARNING(
                "receiver regMem failed, addr: %p, size: %ld (non-fatal for TCP/CUDA-IPC mode)",
                block_info.addr,
                size);
        }
    }
    return backend_pair;
}

}  // namespace rtp_llm::p2p_internal
