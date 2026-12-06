#pragma once

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/metrics/ServiceStatus.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/utils/ServingDeviceHealth.h"

namespace rtp_llm {

namespace test {
struct PyWrappedModelTestPeer;
}

struct HiddenStateCaptureStats {
    uint64_t failure_count{0};
    uint64_t broken_rejection_count{0};
};

// Per-owner quota lasts until local completion AND confirmed source-key removal.
// Bytes include retained packed source, IDs, request metadata and store tensors.
// Allocator/container overhead, transient
// quantization workspace and store-internal staging require extra headroom.
struct HiddenStateCaptureLimits {
    int64_t max_inflight_samples{64};
    int64_t max_inflight_bytes{1073741824};
    int64_t max_inflight_tokens{131072};
    int64_t max_pending_batches{8};
    int64_t poll_interval_ms{1000};
};

// TODO: Once the current contract is published as an immutable wheel, pin its
// URL and SHA using RTP's Bazel requirements/lock workflow.
class HiddenStateCapturePublisher final {
public:
    HiddenStateCapturePublisher(int64_t                      layer_count,
                                int64_t                      hidden_size,
                                HiddenStateCaptureDtype      capture_dtype,
                                c10::ScalarType              model_dtype,
                                bool                         owner,
                                int                          local_rank,
                                kmonitor::MetricsReporterPtr metrics_reporter,
                                HiddenStateCaptureLimits     limits               = {},
                                std::vector<int64_t>         layer_ids            = {});
    ~HiddenStateCapturePublisher();

    HiddenStateCapturePublisher(const HiddenStateCapturePublisher&)            = delete;
    HiddenStateCapturePublisher& operator=(const HiddenStateCapturePublisher&) = delete;

    HiddenStateCaptureAdmissionResult tryReserve(int64_t request_id, int64_t valid_tokens);
    int64_t                          inflightSamples() const;
    int64_t                          inflightBytes() const;
    // Only the current synchronous model forward may discard by request ID.
    // Stream cancellation must use its generation-bound reservation token.
    void discardReserved(int64_t request_id);

    bool                       shouldPublish();
    int64_t                    packedWidth() const;
    std::string                validatePackedLayout(const torch::Tensor& tensor,
                                                    int64_t              expected_rows,
                                                    const c10::Device&   expected_device,
                                                    const std::string&   context) const;
    HiddenStateCaptureStats    stats() const;
    // Worker failures belong to this owner, never to a later serving batch.
    HiddenStateCaptureFatalState fatalState() const;
    ServingDeviceHealthPtr servingDeviceHealth() const {
        return serving_device_health_;
    }
    std::string                  diagnostic() const;
    bool                         rejectRequest(std::string error, bool classified_operational = false);
    bool                         rejectDuplicateRequest(int64_t request_id);
    bool rejectLayout(std::string layout_error);

    // Every request needs a live, unsubmitted reservation, including TP1/direct
    // callers. A stale reservation drops submission, not the synchronized model
    // capture bit or canonical response.
    // On refusal before handoff, reservations remain cancellable by the caller.
    // A queue drop also returns false, but transfers ownership to the worker
    // for fencing; cancellation cannot release those submitted reservations.
    // CPU IDs are snapshotted. Device tensors and pinned lengths are strongly
    // retained, not cloned; callers must not mutate/reuse them while pending.
    // If pinned lengths are a pending D2H destination, the submitter's current
    // stream on the packed device must be ordered after that copy. For a CPU
    // payload, make the D2H source device current and order its current stream
    // after the copy. Only the worker waits on the event and reads the lengths;
    // submission does not wait for Python or the store.
    bool trySubmit(torch::Tensor        packed_hidden_states,
                   const torch::Tensor& input_ids,
                   const torch::Tensor& input_lengths,
                   const torch::Tensor& request_ids,
                   int64_t              expected_rows,
                   const std::string&   layout_context);

    // Only a delivery-owner <key>_abandoned marker permits producer reclamation,
    // after local completion and native PUT drain. Normal live data is never deleted.
    // Interpreter must remain alive until this completes. Stops admission,
    // drains local work; unconsumed source keys retain store ownership.
    void flushAndClose() noexcept;

private:
    friend struct test::PyWrappedModelTestPeer;

    enum class FailureStage {
        INITIALIZATION,
        LAYOUT,
        PREPARE,
        QUANTIZE,
        STORE,
        SHUTDOWN,
    };

    enum class FailureDisposition {
        HARD_CONTRACT,
        REQUEST_ERROR,
        OPERATIONAL,
        FATAL,
    };

    class CaptureFailure;
    struct PublishTask;
    struct ReservationLifetime {
        std::mutex                   mutex;
        HiddenStateCapturePublisher* publisher{nullptr};
    };
    struct PutAttempt {
        bool foreign_source_seen{false};  // Worker-owned until join, shared only within one store chunk.
    };
    struct Reservation {
        uint64_t                     generation{0};
        int64_t                      tokens{0};
        int64_t                      bytes{0};
        bool                         submitted{false};
        std::shared_ptr<PublishTask> task;
        std::string                  base_key;
        std::vector<std::string>     keys;
        std::shared_ptr<PutAttempt>  put_attempted;
    };

    struct LifetimeQuarantine {
        std::unordered_map<int64_t, Reservation> reservations;
    };

    template<typename Operation>
    static decltype(auto) perform(FailureStage       failure_stage,
                                  FailureDisposition failure_disposition,
                                  const char*        context,
                                  Operation&&        operation);

    template<typename Operation>
    void checkDeviceOperation(int resource_device, DeviceRuntimeOperation operation, Operation&& invoke);

    struct PublishMetrics {
        int64_t publish_latency_us{0};
        int64_t quantize_latency_us{0};
        int64_t store_put_latency_us{0};
        int64_t request_count{0};
        int64_t token_count{0};
        int64_t payload_bytes{0};
        int64_t input_ids_bytes{0};
        int64_t auxiliary_hidden_bytes{0};
        int64_t last_hidden_bytes{0};
        int64_t scale_bytes{0};
        bool    has_quantize_latency{false};
        bool    has_store_put_latency{false};
    };

    void cancelReserved(int64_t request_id, std::optional<uint64_t> generation);
    bool rejectFailure(std::string error_message, FailureStage failure_stage, FailureDisposition failure_disposition);
    void initialize(int local_rank);
    void workerLoop() noexcept;
    void processTask(const std::shared_ptr<PublishTask>& task);
    bool payloadBytes(int64_t tokens, int64_t& bytes, int64_t* store_bytes = nullptr) const;
    bool retainedBytes(const PublishTask& task, int64_t& bytes) const;
    bool flushStore(FailureStage stage = FailureStage::STORE);
    void          releaseLocalPayloads(PublishTask& task);
    void          releaseReservation(std::unordered_map<int64_t, Reservation>::iterator entry);
    pybind11::dict querySourceKeys(const std::vector<std::string>& keys);
    bool          pollSourceKeys(void (*before_first_key_copy)() = nullptr);  // False on local snapshot allocation failure.
    void quarantineResources() noexcept;
    void publishOnWorker(PublishTask& task);
    std::string makeRequestKey(int64_t request_id) const;
    std::string makeBatchId(uint64_t batch_sequence, int64_t first_request_id, int64_t last_request_id) const;
    bool        completeFailure(const std::string& error_message,
                                FailureStage       failure_stage,
                                FailureDisposition failure_disposition,
                                const char*        phase,
                                bool               message_classified = false);
    bool        completeFailure(const pybind11::error_already_set& error, FailureStage failure_stage, const char* phase,
                                bool allow_allocation = false);
    void        latchFatal(const char* error_message) noexcept;
    void        reportMetrics(RtpLLMHiddenStateCaptureMetricsCollector& collector);
    void        recordBatch();
    void        recordFailure(FailureStage failure_stage, FailureDisposition failure_disposition);
    void        recordBrokenRejection();
    void        recordDuplicateRequestId(int64_t request_id, const std::string& key, const char* source);
    void        recordCaptureStatus();
    void        recordQuota(bool force = false);
    void        recordPublish(bool success, const PublishMetrics& metrics);
    bool        observeAsyncErrors(FailureStage failure_stage, const char* phase);

private:
    const int64_t                 layer_count_;
    const std::vector<int64_t>     layer_ids_;
    const int64_t                 hidden_size_;
    const int                      local_rank_;
    const HiddenStateCaptureLimits limits_;
    const HiddenStateCaptureDtype capture_dtype_;
    const c10::ScalarType         model_dtype_;
    const bool                    owner_;
    std::string                   store_key_namespace_;
    kmonitor::MetricsReporterPtr  metrics_reporter_;
    KmonStatusMetricPtr           capture_enabled_metric_;
    KmonStatusMetricPtr           capture_broken_metric_;

    // Separate from owner fatal: OOM, Python/store errors and diagnostics cannot
    // poison the serving device. The engine retains this state across teardown.
    const ServingDeviceHealthPtr serving_device_health_ = std::make_shared<ServingDeviceHealth>();
    std::atomic<bool>     capture_enabled_{true};
    std::atomic<uint64_t> failure_count_{0};
    std::atomic<uint64_t> broken_rejection_count_{0};
    std::atomic<uint64_t> batch_sequence_{0};

    mutable std::mutex           error_mutex_;
    // Construct before worker startup; only snapshot readers copy this fallback.
    const std::string            fatal_fallback_{"capture failed"};
    std::string                  fatal_message_;
    // Sticky hard stop: unknown tasks/store stay owned until post-join quarantine;
    // fatal is never evidence of a completed PUT, drain, or local fence.
    std::atomic<bool>            fatal_failed_{false};
    std::string                  diagnostic_;
    std::optional<std::string> broken_reason_;

    // Tokens retain only this cancellation gate, not the publisher or Executor.
    const std::shared_ptr<ReservationLifetime> reservation_lifetime_ = std::make_shared<ReservationLifetime>();
    mutable std::mutex                         state_mutex_;
    std::mutex                                 close_mutex_;
    std::condition_variable                    state_changed_;
    std::unordered_map<int64_t, Reservation>   reservations_;
    std::deque<std::shared_ptr<PublishTask>>   pending_;
    int64_t                                    reserved_bytes_{0};
    int64_t                                    reserved_tokens_{0};
    // Retained resource snapshot, separate from the active reservation ledger.
    int64_t quarantined_samples_{0}, quarantined_bytes_{0}, quarantined_tokens_{0};
    uint64_t                                   reservation_generation_{0};
    bool                                       stopping_{false};
    bool                                       initialization_complete_{false};
    bool                                       worker_active_{false};
    bool                                       worker_finished_{false};
    bool                                       cleanup_requested_{false};

    // Worker-owned until join, then close_mutex_-serialized; admission uses its own locked snapshot.
    bool put_completion_pending_{false};
    int64_t last_quota_samples_{-1}, last_quota_bytes_{-1}, last_quota_tokens_{-1};
    std::chrono::steady_clock::time_point next_quota_report_{};
    std::thread                         worker_;
    std::unique_ptr<LifetimeQuarantine> quarantine_;

    // Setup creates exactly async_put_pool_size host leases. Zero is used only
    // for the synchronous GPU Direct send path, which needs no host lease limit.
    int64_t          put_batch_capacity_{0};
    pybind11::object mooncake_config_;
    pybind11::object store_;
    pybind11::object quantize_fn_;
    pybind11::object host_buffer_too_small_type_;
};

}  // namespace rtp_llm
