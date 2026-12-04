#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>
#include "rtp_llm/cpp/config/RoleTypes.h"
#include "rtp_llm/cpp/models/AgreedDecodeExecution.h"

namespace rtp_llm {

struct EngineInitParams;

inline constexpr int kAgreedDecodeMaxBuckets = 32;

inline bool hasSingleSequenceRequest(int num_beams, int num_sequences, bool has_variable_beams) {
    // The RPC converter supplies a fixed beam width of one for an unset beam field.
    // Decode streams already interpret an unset return count as one sequence.
    return !has_variable_beams && num_beams == 1 && (num_sequences == 0 || num_sequences == 1);
}

inline bool isPpPrefillCpRequestSupported(int  num_beams,
                                          int  num_sequences,
                                          bool has_variable_beams,
                                          bool worker_uses_speculation,
                                          bool force_disable_speculation) {
    // The prefill RPC sets force_disable_speculation on ordinary workers.
    return hasSingleSequenceRequest(num_beams, num_sequences, has_variable_beams)
           && !(worker_uses_speculation && force_disable_speculation);
}

enum class DecodeReplicaRound {
    IDLE,
    EXECUTE,
    PAUSED,
    STOP,
    INVALID,
};

struct DecodeReplicaRequest {
    bool fake;
    bool context;
    bool cache_ready;
    bool pd_handoff;
    int  beams;
    int  sequences;
    bool worker_uses_speculation;
    bool force_disable_speculation;
    bool has_variable_beams;
};

inline bool isAgreedDedicatedDecodeTopology(
    RoleType role, int pp, int tp, int dp, int ep, int world, int local_world, bool local_cp) {
    return role == RoleType::DECODE && pp == 1 && tp == 1 && dp > 1 && ep == dp && world == dp && local_world == world
           && !local_cp;
}

inline bool isAgreedDecodeRequestSupported(const DecodeReplicaRequest& request) {
    if (request.fake) {
        return true;
    }
    const bool handoff_ready   = request.pd_handoff || (!request.context && request.cache_ready);
    const bool spec_compatible = !(request.worker_uses_speculation && request.force_disable_speculation);
    return handoff_ready && spec_compatible
           && hasSingleSequenceRequest(request.beams, request.sequences, request.has_variable_beams);
}

inline bool validAgreedDecodeCaptureBuckets(const std::vector<int>& buckets, int world, int width) {
    return !buckets.empty() && buckets.size() <= kAgreedDecodeMaxBuckets && world > 0 && width > 0
           && std::is_sorted(buckets.begin(), buckets.end())
           && std::adjacent_find(buckets.begin(), buckets.end()) == buckets.end() && buckets.front() > 0
           && buckets.back() <= std::numeric_limits<int>::max() / world / width;
}

enum class AgreedDecodeControlVote : int64_t {
    RUN,
    PAUSE,
    STOP,
};

enum class AgreedDecodeControl : int64_t {
    CAPTURE_CATALOG,
    ROUND_CONTROL,
    ROUND,
    SPECULATIVE_STATUS,
};

struct AgreedDecodeRecord {
    int64_t             sequence;
    AgreedDecodeControl control;
    int64_t             value;
};

inline bool matchingAgreedDecodeInvocation(const AgreedDecodeRecord& left, const AgreedDecodeRecord& right) {
    return left.sequence == right.sequence && left.control == right.control;
}

inline DecodeReplicaRound classifyAgreedDecodeControl(const std::vector<int64_t>& records) {
    if (std::find(records.begin(), records.end(), static_cast<int64_t>(AgreedDecodeControlVote::STOP))
        != records.end()) {
        return DecodeReplicaRound::STOP;
    }
    return std::find(records.begin(), records.end(), static_cast<int64_t>(AgreedDecodeControlVote::PAUSE))
                   != records.end() ?
               DecodeReplicaRound::PAUSED :
               DecodeReplicaRound::EXECUTE;
}

inline DecodeReplicaRound classifyAgreedDecodeRound(const std::vector<int64_t>& records) {
    if (records.empty() || *std::min_element(records.begin(), records.end()) < 0) {
        return DecodeReplicaRound::INVALID;
    }
    return *std::max_element(records.begin(), records.end()) > 0 ? DecodeReplicaRound::EXECUTE :
                                                                   DecodeReplicaRound::IDLE;
}

inline int agreedDecodeRequestBucket(int64_t max_local_requests, const std::vector<int>& buckets) {
    const auto bucket = std::lower_bound(buckets.begin(), buckets.end(), max_local_requests);
    return max_local_requests > 0 && bucket != buckets.end() ? *bucket : 0;
}

inline DecodeExecution agreedDecodeCandidate(DecodeExecutionPhase    phase,
                                             int                     token_width,
                                             int64_t                 max_local_requests,
                                             const std::vector<int>& buckets) {
    const auto bucket = agreedDecodeRequestBucket(max_local_requests, buckets);
    return {bucket ? DecodeExecutionMode::GRAPH : DecodeExecutionMode::EAGER, phase, bucket, token_width};
}

// Drops invalid streams via on_invalid and removes placeholder fake streams when
// live decode requests exist so real batches remain compact.
template<typename Streams, typename OnInvalid>
int64_t normalizeAndCountScheduledDecodeRequests(Streams& streams, OnInvalid&& on_invalid) {
    int64_t requests = 0;
    for (auto it = streams.begin(); it != streams.end();) {
        const auto& stream = *it;
        if (stream->isFakeStream()) {
            ++it;
            continue;
        }
        if (stream->isContextStream() || stream->nextBatchSize() != 1) {
            on_invalid(stream);
            it = streams.erase(it);
            continue;
        }
        ++requests;
        ++it;
    }
    if (requests > 0) {
        streams.remove_if([](const auto& stream) { return stream->isFakeStream(); });
    }
    return requests;
}

template<typename Streams>
int64_t normalizeAndCountScheduledDecodeRequests(Streams& streams) {
    return normalizeAndCountScheduledDecodeRequests(streams, [](const auto&) {});
}

// Control-plane all-gather transport (e.g., CPU Gloo or POSIX shm).
class DpControlTransport {
public:
    virtual ~DpControlTransport() = default;
    // All-gathers `count` int64_t values from every rank; returns world_size * count values in rank order.
    virtual std::vector<int64_t> allGatherI64(const int64_t* send, size_t count) = 0;
};

std::unique_ptr<DpControlTransport> createGlooDpControlTransport(int world_size, int timeout_seconds = 0);

// Coordinator owning the lockstep DP decode round protocol and phase execution resolver.
class DecodeReplicaCoordinator: public AgreedDecodeExecution {
public:
    virtual const char*        admissionError(const DecodeReplicaRequest& request) const = 0;
    virtual DecodeReplicaRound beginRound(bool paused, bool stopping)                    = 0;
    virtual DecodeReplicaRound agreeScheduledRequests(int64_t local_requests)            = 0;
    virtual bool               hasAgreedFailure() const {
        return false;
    }
};

class AgreedDpDecodeCoordinator final: public DecodeReplicaCoordinator {
public:
    AgreedDpDecodeCoordinator(int world_size, std::vector<int> capture_buckets, int timeout_seconds = 0);
    AgreedDpDecodeCoordinator(int                                 world_size,
                              std::vector<int>                    capture_buckets,
                              std::unique_ptr<DpControlTransport> transport);
    ~AgreedDpDecodeCoordinator() override;

    const char*        admissionError(const DecodeReplicaRequest& request) const override;
    void               verifyCapturedCatalog(uint64_t catalog_digest) override;
    DecodeReplicaRound beginRound(bool paused, bool stopping) override;
    DecodeReplicaRound agreeScheduledRequests(int64_t local_requests) override;
    DecodeExecution    resolveExecution(DecodeExecutionPhase phase, int token_width, int64_t local_requests) override;
    bool               agreeSpeculativeStatus(bool local_ok) override;
    bool               hasAgreedFailure() const override;

private:
    std::vector<int64_t> exchange(AgreedDecodeControl control, int64_t value);

    struct ScheduledRequests {
        int64_t local;
        int64_t max;
    };

    std::unique_ptr<DpControlTransport> transport_;
    const int                           world_size_;
    const std::vector<int>              capture_buckets_;
    int64_t                             sequence_       = 0;
    bool                                agreed_failure_ = false;
    std::optional<ScheduledRequests>    scheduled_requests_;
};

}  // namespace rtp_llm
