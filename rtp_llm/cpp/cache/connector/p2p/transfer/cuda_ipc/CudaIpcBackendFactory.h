#pragma once

#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferBackendFactory.h"

namespace rtp_llm::transfer {

TransferBackendPair createCudaIpcBackend(const TransferBackendConfig&        config,
                                         TransferBackendRole                 role,
                                         const kmonitor::MetricsReporterPtr& metrics_reporter = nullptr,
                                         const IKVCacheSenderPtr&            fallback_sender  = nullptr);

}  // namespace rtp_llm::transfer
