#include "rtp_llm/cpp/normal_engine/AgreedDpDecodeCoordinator.h"

#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <pybind11/embed.h>
#include <torch/torch.h>
#include <torch/csrc/utils/pybind.h>

namespace rtp_llm {

namespace py = pybind11;

namespace {

constexpr size_t kAgreedDecodeHeaderFields    = 3;
constexpr int    kDefaultDecodeGlooTimeoutSec = 120;

int resolveDecodeGlooTimeoutSeconds(int explicit_timeout_seconds) {
    RTP_LLM_CHECK_WITH_INFO(explicit_timeout_seconds >= 0,
                            "agreed DP decode Gloo timeout must be non-negative, got %d",
                            explicit_timeout_seconds);
    return explicit_timeout_seconds > 0 ? explicit_timeout_seconds : kDefaultDecodeGlooTimeoutSec;
}

py::list buildPeerRowViews(const torch::Tensor& buffer, int world_size) {
    py::list peers;
    for (int rank = 0; rank < world_size; ++rank) {
        peers.append(buffer[rank]);
    }
    return peers;
}

class GlooDpControlTransport final: public DpControlTransport {
public:
    GlooDpControlTransport(int world_size, int timeout_seconds): world_size_(world_size) {
        RTP_LLM_CHECK_WITH_INFO(
            world_size_ > 0, "agreed DP decode control world size must be positive, got %d", world_size_);
        const int              timeout_sec = resolveDecodeGlooTimeoutSeconds(timeout_seconds);
        py::gil_scoped_acquire gil;
        try {
            auto distributed = py::module_::import("torch.distributed");
            auto timeout     = py::module_::import("datetime").attr("timedelta")(py::arg("seconds") = timeout_sec);
            // CPU-only Gloo group bounds control hangs independently of model CUDA streams.
            all_gather_     = distributed.attr("all_gather");
            destroy_        = distributed.attr("destroy_process_group");
            is_initialized_ = distributed.attr("is_initialized");
            group_          = distributed.attr("new_group")(py::arg("backend") = "gloo", py::arg("timeout") = timeout);
            RTP_LLM_CHECK_WITH_INFO(group_.attr("size")().cast<int>() == world_size_,
                                    "agreed DP decode control group size must match the dedicated decode world");
            resizeBuffers(kAgreedDecodeHeaderFields);
        } catch (...) {
            teardownLocked();
            throw;
        }
    }

    ~GlooDpControlTransport() noexcept override {
        if (!Py_IsInitialized()) {
            header_peers_.release();
            all_gather_.release();
            destroy_.release();
            is_initialized_.release();
            group_.release();
            header_send_ = torch::Tensor();
            header_recv_ = torch::Tensor();
            return;
        }
        py::gil_scoped_acquire gil;
        teardownLocked();
    }

    std::vector<int64_t> allGatherI64(const int64_t* send, size_t count) override {
        RTP_LLM_CHECK_WITH_INFO(count > 0 && count <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                                "agreed DP decode control payload count must be positive, got %zu",
                                count);
        RTP_LLM_CHECK_WITH_INFO(send != nullptr, "agreed DP decode control send buffer must not be null");
        if (header_send_.size(0) != static_cast<int64_t>(count)) {
            py::gil_scoped_acquire gil;
            resizeBuffers(count);
        }
        std::memcpy(header_send_.data_ptr<int64_t>(), send, count * sizeof(int64_t));
        {
            py::gil_scoped_acquire gil;
            all_gather_(header_peers_, header_send_, py::arg("group") = group_);
        }
        const size_t         total = static_cast<size_t>(world_size_) * count;
        std::vector<int64_t> gathered(total);
        std::memcpy(gathered.data(), header_recv_.data_ptr<int64_t>(), total * sizeof(int64_t));
        return gathered;
    }

private:
    // Requires the caller to hold the Python GIL.
    void teardownLocked() noexcept {
        try {
            if (group_ && destroy_ && is_initialized_ && is_initialized_().cast<bool>()) {
                destroy_(group_);
            }
        } catch (const std::exception& e) {
            RTP_LLM_LOG_WARNING("agreed DP decode control group teardown failed: %s", e.what());
        }
        header_peers_   = py::object();
        all_gather_     = py::object();
        destroy_        = py::object();
        is_initialized_ = py::object();
        group_          = py::object();
        header_send_    = torch::Tensor();
        header_recv_    = torch::Tensor();
    }

    void resizeBuffers(size_t count) {
        const auto scount = static_cast<int64_t>(count);
        header_send_      = torch::zeros({scount}, torch::kInt64);
        header_recv_      = torch::zeros({world_size_, scount}, torch::kInt64);
        header_peers_     = buildPeerRowViews(header_recv_, world_size_);
    }

    const int     world_size_;
    py::object    all_gather_;
    py::object    destroy_;
    py::object    is_initialized_;
    py::object    group_;
    torch::Tensor header_send_;
    torch::Tensor header_recv_;
    py::object    header_peers_;
};

}  // namespace

std::unique_ptr<DpControlTransport> createGlooDpControlTransport(int world_size, int timeout_seconds) {
    RTP_LLM_CHECK_WITH_INFO(Py_IsInitialized(),
                            "agreed DP decode graphs require an initialized Python runtime for Gloo control transport");
    // Hold the GIL across member initialization and any constructor stack unwind.
    py::gil_scoped_acquire gil;
    return std::make_unique<GlooDpControlTransport>(world_size, timeout_seconds);
}

AgreedDpDecodeCoordinator::AgreedDpDecodeCoordinator(int              world_size,
                                                     std::vector<int> capture_buckets,
                                                     int              timeout_seconds):
    AgreedDpDecodeCoordinator(
        world_size, std::move(capture_buckets), createGlooDpControlTransport(world_size, timeout_seconds)) {}

AgreedDpDecodeCoordinator::AgreedDpDecodeCoordinator(int                                 world_size,
                                                     std::vector<int>                    capture_buckets,
                                                     std::unique_ptr<DpControlTransport> transport):
    transport_(std::move(transport)), world_size_(world_size), capture_buckets_(std::move(capture_buckets)) {
    RTP_LLM_CHECK_WITH_INFO(world_size_ > 0, "agreed DP decode world size must be positive, got %d", world_size_);
    RTP_LLM_CHECK_WITH_INFO(transport_ != nullptr, "agreed DP decode control transport must not be null");
    RTP_LLM_CHECK_WITH_INFO(std::is_sorted(capture_buckets_.begin(), capture_buckets_.end()),
                            "agreed DP decode capture buckets must be sorted");
}

AgreedDpDecodeCoordinator::~AgreedDpDecodeCoordinator() = default;

std::vector<int64_t> AgreedDpDecodeCoordinator::exchange(AgreedDecodeControl control, int64_t value) {
    RTP_LLM_PROFILE_SCOPE("engine.agreed_decode.control_exchange");
    const AgreedDecodeRecord record{++sequence_, control, value};
    const int64_t            send[kAgreedDecodeHeaderFields] = {record.sequence, static_cast<int64_t>(control), value};
    const auto               gathered      = transport_->allGatherI64(send, kAgreedDecodeHeaderFields);
    const size_t             expected_size = static_cast<size_t>(world_size_) * kAgreedDecodeHeaderFields;
    RTP_LLM_CHECK_WITH_INFO(gathered.size() == expected_size,
                            "agreed DP decode control gather size mismatch: expected %zu, got %zu",
                            expected_size,
                            gathered.size());

    std::vector<int64_t> values;
    values.reserve(world_size_);
    for (int rank = 0; rank < world_size_; ++rank) {
        const size_t             base = static_cast<size_t>(rank) * kAgreedDecodeHeaderFields;
        const AgreedDecodeRecord peer{
            gathered[base], static_cast<AgreedDecodeControl>(gathered[base + 1]), gathered[base + 2]};
        RTP_LLM_CHECK_WITH_INFO(matchingAgreedDecodeInvocation(record, peer),
                                "agreed DP decode control mismatch from rank %d (seq %ld/%ld, op %ld/%ld)",
                                rank,
                                record.sequence,
                                peer.sequence,
                                send[1],
                                gathered[base + 1]);
        values.push_back(peer.value);
    }
    return values;
}

const char* AgreedDpDecodeCoordinator::admissionError(const DecodeReplicaRequest& request) const {
    if (isAgreedDecodeRequestSupported(request)) {
        return nullptr;
    }
    return "agreed DP decode graphs require a PD handoff, a single sequence, and uniform speculation";
}

void AgreedDpDecodeCoordinator::verifyCapturedCatalog(uint64_t catalog_digest) {
    const int64_t local_digest = static_cast<int64_t>(catalog_digest);
    const auto    digests      = exchange(AgreedDecodeControl::CAPTURE_CATALOG, local_digest);
    RTP_LLM_CHECK_WITH_INFO(
        std::all_of(digests.begin(), digests.end(), [local_digest](int64_t peer) { return peer == local_digest; }),
        "agreed DP decode captured CUDA graph catalog mismatch across ranks");
}

DecodeReplicaRound AgreedDpDecodeCoordinator::beginRound(bool paused, bool stopping) {
    scheduled_requests_.reset();
    agreed_failure_ = false;
    const auto vote = stopping ? AgreedDecodeControlVote::STOP :
                                 (paused ? AgreedDecodeControlVote::PAUSE : AgreedDecodeControlVote::RUN);
    return classifyAgreedDecodeControl(exchange(AgreedDecodeControl::ROUND_CONTROL, static_cast<int64_t>(vote)));
}

DecodeReplicaRound AgreedDpDecodeCoordinator::agreeScheduledRequests(int64_t local_requests) {
    const auto records = exchange(AgreedDecodeControl::ROUND, local_requests);
    const auto round   = classifyAgreedDecodeRound(records);
    if (round == DecodeReplicaRound::EXECUTE) {
        const int64_t max_requests = *std::max_element(records.begin(), records.end());
        scheduled_requests_        = {local_requests, max_requests};
    } else if (round == DecodeReplicaRound::INVALID) {
        agreed_failure_ = true;
    }
    return round;
}

DecodeExecution
AgreedDpDecodeCoordinator::resolveExecution(DecodeExecutionPhase phase, int token_width, int64_t local_requests) {
    RTP_LLM_CHECK_WITH_INFO(scheduled_requests_.has_value(),
                            "agreed DP decode resolveExecution called outside an active agreed round (phase=%d)",
                            static_cast<int>(phase));
    RTP_LLM_CHECK_WITH_INFO(token_width > 0, "agreed DP decode token_width must be positive, got %d", token_width);
    RTP_LLM_CHECK_WITH_INFO(local_requests == scheduled_requests_->local,
                            "agreed DP decode local request count %ld diverged from frozen round count %ld (phase=%d)",
                            local_requests,
                            scheduled_requests_->local,
                            static_cast<int>(phase));
    return agreedDecodeCandidate(phase, token_width, scheduled_requests_->max, capture_buckets_);
}

bool AgreedDpDecodeCoordinator::agreeSpeculativeStatus(bool local_ok) {
    const auto statuses = exchange(AgreedDecodeControl::SPECULATIVE_STATUS, local_ok ? 1 : 0);
    const bool ok       = std::all_of(statuses.begin(), statuses.end(), [](int64_t status) { return status == 1; });
    if (!ok) {
        agreed_failure_ = true;
    }
    return ok;
}

bool AgreedDpDecodeCoordinator::hasAgreedFailure() const {
    return agreed_failure_;
}

}  // namespace rtp_llm
