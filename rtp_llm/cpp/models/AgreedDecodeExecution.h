#pragma once

#include <cstdint>
#include "rtp_llm/cpp/cuda_graph/decode_execution.h"

namespace rtp_llm {

// Engine callback for models that execute under a rank-agreed decode plan
// without issuing per-phase collectives.
class AgreedDecodeExecution {
public:
    virtual ~AgreedDecodeExecution() = default;

    // Exchange and verify the startup captured graph catalog digest across all ranks.
    virtual void verifyCapturedCatalog(uint64_t catalog_digest) {
        (void)catalog_digest;
    }

    // Resolve the agreed DecodeExecution deterministically from the current ROUND
    // vote (0 collectives).
    virtual DecodeExecution resolveExecution(DecodeExecutionPhase phase, int token_width, int64_t local_requests) = 0;

    // Exchange local speculative sampling readiness across all ranks in the agreed round.
    virtual bool agreeSpeculativeStatus(bool local_ok) = 0;
};

}  // namespace rtp_llm
