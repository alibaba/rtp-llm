#pragma once

#include "rtp_llm/cpp/model_rpc/RpcServerRuntimeMeta.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.pb.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include <algorithm>
#include <cstddef>
#include "absl/status/statusor.h"
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <map>
#include <set>
#include <mutex>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

namespace rtp_llm {

// Decode publishes its terminal after local physical cleanup, retaining the
// control record separately until Prefill cleanup is confirmed or its retention expires.
// Admission and the cancel latch share a lock, including cancel-before-enqueue.
class PDCancelRegistry: public std::enable_shared_from_this<PDCancelRegistry> {
public:
    struct Entry {
        explicit Entry(TaskIdentity task): identity(task) {}
        TaskIdentity      identity;
        std::string       unique_key;
        std::string       downstream_address;
        int64_t           deadline_ms = 0;
        bool              control_only = false;
        ErrorInfo         cancel_reason;
        std::atomic<bool> canceled{false};
        GenerateStreamPtr stream;
        std::atomic<bool> local_done{false};
        bool              downstream_done = false;
        std::atomic<bool> terminal{false};
        int64_t              retain_until_ms = 0;
        std::atomic<int64_t> cancel_retry_delay_ms{50};
        std::atomic<bool>    local_event_queued{false};

        // Protected by the registry mutex.
        bool unqueued_failure_reported = false;
    };
    using Handle = std::shared_ptr<Entry>;

    struct UnqueuedFailure {
        int64_t   request_id   = 0;
        int64_t   batch_id     = -1;
        int64_t   input_length = 0;
        Handle    handle;
        ErrorInfo error;

        static UnqueuedFailure
        fromRequest(const GenerateInputPB& request, const Handle& handle, const ErrorInfo& error) {
            return UnqueuedFailure{request.request_id(),
                                   request.has_group_id() ? request.group_id().value() : -1,
                                   request.token_ids_size(),
                                   handle,
                                   error};
        }
    };

    explicit PDCancelRegistry(std::shared_ptr<RpcServerRuntimeMeta> meta): meta_(std::move(meta)) {}
    ~PDCancelRegistry();
    void setCancelStarted(std::function<void(const Handle&)> callback) {
        cancel_started_ = std::move(callback);
    }

    ErrorInfo           admit(const GenerateInputPB& request,
                              const std::string&     key,
                              const std::string&     downstream_address,
                              int64_t                deadline_ms,
                              Handle&                handle,
                              bool                   control_only = false);
    ErrorInfo           admitPrefill(const GenerateInputPB& request,
                                     const std::string&     key,
                                     int64_t                deadline_ms,
                                     Handle&                handle);
    Handle              find(int64_t request_id);
    void                attach(const Handle& handle, const GenerateStreamPtr& stream);
    void                finishLocal(const Handle& handle);
    void reportPrefillFailure(const UnqueuedFailure& failure) noexcept;
    void reportPrefillFailure(const GenerateInputPB& request, const Handle& handle, const ErrorInfo& error) noexcept;
    void reportPrefillFailures(const std::vector<UnqueuedFailure>& failures) noexcept;
    absl::StatusOr<CancelStatusPB> cancel(int64_t                                   request_id,
                                          const ErrorInfo&                          reason,
                                          const std::function<void(const Handle&)>& fence_local_prefill = {});
    bool                           isCanceled(const std::string& unique_key);
    void                finishDownstream(const Handle& handle);
    bool                           needsDownstreamCancel(const Handle& handle);
    bool                complete(const Handle& handle);

    void beginRead(const std::string& key);
    void endRead(const std::string& key);
    class ReadGuard {
    public:
        ReadGuard(PDCancelRegistry& registry, std::string key): registry_(registry), key_(std::move(key)) {
            registry_.beginRead(key_);
        }
        ~ReadGuard() {
            registry_.endRead(key_);
        }

    private:
        PDCancelRegistry& registry_;
        std::string       key_;
    };

    // Declare before GenerateContext so local completion is observed only after
    // context cleanup, including Prefill RPC joins and P2P load cancellation.
    class CallGuard {
    public:
        CallGuard(PDCancelRegistry& registry, Handle handle): registry_(registry), handle_(std::move(handle)) {}
        ~CallGuard() {
            registry_.finishLocal(handle_);
        }

    private:
        PDCancelRegistry& registry_;
        Handle            handle_;
    };

private:
    struct CancelFence {
        int64_t   expires_at_ms;
        ErrorInfo reason;
    };

    ErrorInfo admitLocked(const GenerateInputPB& request,
                          const std::string&     key,
                          const std::string&     downstream_address,
                          int64_t                deadline_ms,
                          Handle&                handle,
                          bool                   control_only,
                          bool                   report_capacity_rejection);
    void      reportPrefillFailures(const UnqueuedFailure* failures, size_t count) noexcept;
    void      reportUnqueuedFailureLocked(const Handle& handle, int64_t input_length, const ErrorInfo& error);
    void      reportPrefillRejectionLocked(const TaskIdentity& identity, int64_t input_length, const ErrorInfo& error);
    void      rememberFenceLocked(int64_t                                   request_id,
                                  const ErrorInfo&                          reason,
                                  std::unordered_map<int64_t, CancelFence>& fences,
                                  std::multimap<int64_t, int64_t>&          expirations);
    void      trimFenceMapLocked(int64_t                                   now_ms,
                                 std::unordered_map<int64_t, CancelFence>& fences,
                                 std::multimap<int64_t, int64_t>&          expirations);
    size_t    controlRecordCountLocked() const {
        return control_record_count_ + absent_fences_.size();
    }

    void                     scheduleLocalProgress(const Handle& handle);
    void                     releaseFinishedStream(const Handle& handle);
    void                     armExpirationLocked();
    void                     trimLocked(int64_t now_ms);
    void                     scheduleExpirationLocked(const Handle& handle, int64_t expires_at_ms);
    void                     reportPressureLocked();
    void                     retryOverdueCancelsLocked(int64_t now_ms);
    static constexpr int64_t kRetentionMs             = 10 * 60 * 1000;
    static constexpr int64_t kActiveReadExpiryRetryMs = 1000;
    // Cancel-before-admission and Prefill-rejection fences use separate maps,
    // expiration queues, and budgets so rejection spikes cannot starve or block
    // early cancellations. Existing request IDs remain cancellable when any budget is full.
    size_t                                             record_capacity_       = 1u << 20;
    size_t                                             control_capacity_      = 1u << 20;
    size_t                                             rejection_capacity_    = 1u << 20;
    size_t                                             control_record_count_  = 0;
    size_t                                             request_rejections_    = 0;
    size_t                                             control_rejections_    = 0;
    size_t                                             rejection_fence_drops_ = 0;
    int64_t                                            last_pressure_log_ms_  = 0;
    static constexpr size_t                            kMaxExpirationsPerPass = 128;
    std::mutex                                         mutex_;
    std::unordered_map<int64_t, Handle>                entries_;
    std::unordered_map<int64_t, CancelFence>           absent_fences_;
    std::multimap<int64_t, int64_t>                    fence_expirations_;
    std::unordered_map<int64_t, CancelFence>           rejection_fences_;
    std::multimap<int64_t, int64_t>                    rejection_expirations_;
    std::set<std::pair<int64_t, int64_t>>              entry_expirations_;
    std::set<std::pair<int64_t, int64_t>>              overdue_cancels_;
    std::pair<int64_t, int64_t>                        last_overdue_retry_key_{};
    int64_t                                            next_overdue_retry_ms_{0};
    std::unordered_map<std::string, size_t> canceled_keys_;
    std::unordered_map<std::string, size_t> active_reads_;
    std::unordered_map<std::string, std::set<int64_t>> waiting_on_reads_;
    std::shared_ptr<RpcServerRuntimeMeta>   meta_;
    std::function<void(const Handle&)>                 cancel_started_;
    std::function<void()>                              cancel_expiration_;
    int64_t                                            expiration_ms_{0};
    uint64_t                                           expiration_generation_{0};
};

}  // namespace rtp_llm
