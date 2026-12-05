#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace rtp_llm {

enum class DecodeExecutionMode : uint8_t {
    EAGER = 0,
    GRAPH = 1,
};

enum class DecodeExecutionPhase : uint8_t {
    TARGET,
    TARGET_VERIFY,
    MTP_DRAFT,
    MTP_COMMIT,
    DSPARK_PROPOSAL,
    DSPARK_COMMIT,
};

struct DecodeExecution {
    DecodeExecutionMode  mode;
    DecodeExecutionPhase phase;
    int                  bucket;
    int                  token_width;
};

// A decode runner owns one phase and token width, keyed per bucket; unset
// execution decisions select the smallest bucket >= local_requests directly.
inline std::optional<int> selectDecodeGraphBucket(const std::vector<int>&               buckets,
                                                  std::optional<DecodeExecutionPhase>   phase,
                                                  int                                   token_width,
                                                  int64_t                               local_requests,
                                                  const std::optional<DecodeExecution>& execution) {
    if (phase.has_value() != execution.has_value()) {
        return std::nullopt;
    }
    if (execution) {
        if (execution->mode != DecodeExecutionMode::GRAPH || execution->phase != *phase
            || execution->token_width != token_width || local_requests <= 0 || execution->bucket < local_requests
            || !std::binary_search(buckets.begin(), buckets.end(), execution->bucket)) {
            return std::nullopt;
        }
        return execution->bucket;
    }
    const auto it = std::lower_bound(buckets.begin(), buckets.end(), local_requests);
    return it != buckets.end() ? std::optional<int>(*it) : std::nullopt;
}

inline bool decodePhaseRequiresInputHiddens(DecodeExecutionPhase phase) {
    return phase == DecodeExecutionPhase::MTP_DRAFT || phase == DecodeExecutionPhase::MTP_COMMIT
           || phase == DecodeExecutionPhase::DSPARK_COMMIT;
}

inline constexpr uint64_t kAgreedDecodeDigestBasis = 14695981039346656037ULL;
inline constexpr uint64_t kAgreedDecodeDigestPrime = 1099511628211ULL;

inline uint64_t foldAgreedDecodeDigest(uint64_t digest, uint64_t field) noexcept {
    return (digest ^ field) * kAgreedDecodeDigestPrime;
}

}  // namespace rtp_llm
