#include "rtp_llm/cpp/model_rpc/PrefillBatchRpcServer.h"

#include "autil/Scope.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/normal_engine/NormalEngine.h"
#include "rtp_llm/cpp/telemetry/PhaseSpanSynthesizer.h"
#include "rtp_llm/cpp/utils/AtomicUtil.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace std;
namespace rtp_llm {

// Dedicated managed executor for idle priority-cancel cleanup. Tasks submitted
// here never wait for a prepare/Fetch operation to exit; operation owners only
// submit after they have exited. This prevents Cancel storms from consuming
// the finite prepare pool with waiters.
class PriorityCancelExecutor {
public:
    explicit PriorityCancelExecutor(size_t worker_count) {
        worker_count = std::max<size_t>(worker_count, 1);
        workers_.reserve(worker_count);
        for (size_t i = 0; i < worker_count; ++i) {
            workers_.emplace_back([this] { run(); });
        }
    }

    ~PriorityCancelExecutor() {
        stop();
    }

    bool submit(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopping_) {
                return false;
            }
            tasks_.push_back(std::move(task));
        }
        cv_.notify_one();
        return true;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopping_) {
                return;
            }
            stopping_ = true;
        }
        cv_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        workers_.clear();
    }

private:
    void run() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
                if (stopping_ && tasks_.empty()) {
                    return;
                }
                task = std::move(tasks_.front());
                tasks_.pop_front();
            }
            try {
                task();
            } catch (const std::exception& e) {
                RTP_LLM_LOG_ERROR("priority-cancel finalizer failed: %s", e.what());
            } catch (...) {
                RTP_LLM_LOG_ERROR("priority-cancel finalizer failed with unknown exception");
            }
        }
    }

    std::mutex                        mu_;
    std::condition_variable           cv_;
    std::deque<std::function<void()>> tasks_;
    std::vector<std::thread>          workers_;
    bool                              stopping_{false};
};

namespace {

grpc::Status statusFromErrorInfo(const ErrorInfo& error_info) {
    if (!error_info.hasError()) {
        return grpc::Status::OK;
    }
    const auto     error_msg       = error_info.ToString();
    auto           grpc_error_code = transErrorCodeToGrpc(error_info.code());
    ErrorDetailsPB error_details;
    error_details.set_error_code(static_cast<int>(error_info.code()));
    error_details.set_error_message(error_msg);
    std::string error_details_serialized;
    if (error_details.SerializeToString(&error_details_serialized)) {
        return grpc::Status(grpc_error_code, error_msg, error_details_serialized);
    }
    RTP_LLM_LOG_WARNING(
        "statusFromErrorInfo error details serialize to string failed, error code [%s], error message [%s]",
        ErrorCodeToString(error_info.code()).c_str(),
        error_msg.c_str());
    return grpc::Status(grpc_error_code, error_msg);
}

void addBatchSuccess(EnqueueBatchResponsePB* response, int64_t request_id) {
    auto* success = response->add_successes();
    success->set_request_id(request_id);
}

void addBatchError(EnqueueBatchResponsePB* response, int64_t request_id, int64_t code, const std::string& msg) {
    auto* error = response->add_errors();
    error->set_request_id(request_id);
    auto* error_info = error->mutable_error_info();
    error_info->set_error_code(code);
    error_info->set_error_message(msg);
}

int64_t batchErrorCode(const grpc::Status& status) {
    ErrorDetailsPB details;
    if (!status.error_details().empty() && details.ParseFromString(status.error_details())
        && details.error_code() != 0) {
        return details.error_code();
    }
    return status.error_code();
}

// Both cancel-before-register fences and recently completed request ids only
// need to cover the rolling dispatch/reconciliation window. Keeping the two
// registries on the same bounded lifetime also prevents unbounded id history.
constexpr int64_t kPriorityCancelRegistryTtlMs = 10 * 60 * 1000;

constexpr auto kPrefillRefillPoll    = std::chrono::seconds(4);
constexpr auto kPrefillRefillWait    = std::chrono::seconds(5);
constexpr auto kPrefillRefillRecheck = std::chrono::milliseconds(20);

uint64_t firstRefillGrantId() {
    // Leave 10 low bits for local grants while keeping restart IDs ordered in wall time.
    const auto epoch =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch())
            .count();
    return static_cast<uint64_t>(epoch) << 10;
}

bool rpcCancelled(grpc::ServerContext* context) {
    return context != nullptr && (context->IsCancelled() || std::chrono::system_clock::now() >= context->deadline());
}

constexpr size_t kMaxTraceparentLength = 512;
constexpr size_t kMaxTracestateLength  = 512;

class ProtoTraceContextCarrier: public opentelemetry::context::propagation::TextMapCarrier {
public:
    ProtoTraceContextCarrier(const std::string& traceparent, const std::string& tracestate):
        traceparent_(traceparent), tracestate_(tracestate) {}

    opentelemetry::nostd::string_view Get(opentelemetry::nostd::string_view key) const noexcept override {
        if (key.size() == 11 && std::memcmp(key.data(), "traceparent", 11) == 0) {
            return traceparent_;
        }
        if (key.size() == 10 && std::memcmp(key.data(), "tracestate", 10) == 0) {
            return tracestate_;
        }
        return "";
    }

    void Set(opentelemetry::nostd::string_view, opentelemetry::nostd::string_view) noexcept override {}

private:
    const std::string& traceparent_;
    const std::string& tracestate_;
};

opentelemetry::context::Context extractRequestTraceContext(const RequestInfoPB& request_info) {
    opentelemetry::context::Context empty_context;
    if (!request_info.has_trace_context()) {
        return empty_context;
    }
    const auto& trace_context = request_info.trace_context();
    if (trace_context.traceparent().empty() || trace_context.traceparent().size() > kMaxTraceparentLength) {
        return empty_context;
    }
    // `tracestate` is an optional extension. A malformed or oversized value
    // must not discard an otherwise valid traceparent; pass an empty state to
    // the propagator while retaining the parent context.
    static const std::string kEmptyTracestate;
    const auto&              tracestate =
        trace_context.tracestate().size() <= kMaxTracestateLength ? trace_context.tracestate() : kEmptyTracestate;
    try {
        ProtoTraceContextCarrier carrier(trace_context.traceparent(), tracestate);
        auto propagator = opentelemetry::context::propagation::GlobalTextMapPropagator::GetGlobalPropagator();
        auto extracted  = propagator->Extract(carrier, empty_context);
        auto parent     = opentelemetry::trace::GetSpan(extracted);
        if (parent == nullptr || !parent->GetContext().IsValid() || !parent->GetContext().IsRemote()) {
            return empty_context;
        }
        return extracted;
    } catch (...) {
        return empty_context;
    }
}

opentelemetry::nostd::shared_ptr<opentelemetry::trace::Span> startBatchLogicalSpan(const GenerateInputPB& input) {
    if (!telemetry::TelemetryRuntime::isActive()) {
        return {};
    }
    try {
        auto parent_context = extractRequestTraceContext(input.request_info());
        auto parent         = opentelemetry::trace::GetSpan(parent_context);
        if (parent == nullptr || !parent->GetContext().IsValid() || !parent->GetContext().IsRemote()) {
            return {};
        }

        opentelemetry::trace::StartSpanOptions options;
        options.parent = parent_context;
        options.kind   = opentelemetry::trace::SpanKind::kInternal;

        using SpanAttribute = std::pair<opentelemetry::nostd::string_view, opentelemetry::common::AttributeValue>;
        std::string                request_id = std::to_string(input.request_id());
        std::vector<SpanAttribute> attributes;
        attributes.reserve(4);
        attributes.emplace_back(telemetry::kAttrRequestId, opentelemetry::nostd::string_view(request_id));
        attributes.emplace_back(telemetry::kAttrRtpLlmPdSep, true);
        // The coalescing wait that precedes this span is otherwise unreadable:
        // master_route contains it but also contains the whole EnqueueGroup
        // handling, and this span only starts once the request is already here.
        // start_time is the frontend's wall clock, stamped by trans_input() for
        // every request, so the unset guard only covers callers that build the PB
        // directly. The clock belongs to another machine, so drop a negative
        // delta as well -- a wrong value misleads more than an absent one.
        if (input.start_time() > 0) {
            const int64_t handoff_delay_us = currentTimeUs() - input.start_time();
            if (handoff_delay_us >= 0) {
                attributes.emplace_back(telemetry::kAttrRtpLlmPrefillHandoffDelayUs, handoff_delay_us);
            }
        }
        return telemetry::TelemetryRuntime::tracer()->StartSpan("rtp_llm.prefill_batch_request", attributes, options);
    } catch (...) {
        return {};
    }
}

}  // namespace

DeferredPrefillContext::~DeferredPrefillContext() {
    finishLogicalTrace();
    // Batch contexts span multiple handlers. The last owner marks completion
    // only after a terminal outcome has been published and operations have ended.
    if (context && context->terminalCause() != PrefillTerminalCause::ACTIVE) {
        if (!logical_status.ok()) {
            context->error_status = logical_status;
        }
        context->markRpcHandlingCompleted();
    }
}

void DeferredPrefillContext::commitTerminalStatus(const grpc::Status& status) {
    if (status.ok()) {
        return;
    }
    std::lock_guard<std::mutex> lock(trace_mu_);
    if (trace_finished_) {
        return;
    }
    const bool priority_status = batchErrorCode(status) == static_cast<int64_t>(ErrorCode::PRIORITY_PREEMPTED);
    if (logical_status.ok() || priority_status) {
        logical_status = status;
    }
}

bool DeferredPrefillContext::requestLogicalFinalization() {
    std::lock_guard<std::mutex> lock(operation_mu_);
    // A priority terminal cause has a distinct finalizer which must own stream
    // teardown and the final timing snapshot. Only ordinary terminal work may
    // claim the logical finalizer here.
    if (!context || context->terminalCause() != PrefillTerminalCause::OTHER || operation_active_
        || priority_finalize_requested_ || priority_finalize_claimed_ || logical_finalize_claimed_) {
        return false;
    }
    logical_finalize_claimed_ = true;
    return true;
}

void DeferredPrefillContext::finishLogicalTrace(const GenerateStream::TimeInfo* time_info_override) noexcept {
    try {
        std::shared_ptr<GenerateStream> stream;
        GenerateStream::TimeInfo        time_info;
        bool                            has_stream    = false;
        int64_t                         input_tokens  = 0;
        int64_t                         output_tokens = 0;
        bool                            request_ok    = true;
        {
            std::lock_guard<std::mutex> lock(trace_mu_);
            if (trace_finished_) {
                return;
            }
            trace_finished_ = true;
            if (!context || !context->trace_span_guard || !context->trace_span_guard->valid()) {
                return;
            }
            if (context->isPriorityPreempted() && logical_status.ok()) {
                logical_status = statusFromErrorInfo(
                    ErrorInfo(ErrorCode::PRIORITY_PREEMPTED, "preempted by a higher-priority request"));
            }
            request_ok = logical_status.ok();
            const bool priority_preempted =
                batchErrorCode(logical_status) == static_cast<int64_t>(ErrorCode::PRIORITY_PREEMPTED);
            if (priority_preempted) {
                context->trace_span_guard->setLogicalErrorType("PRIORITY_PREEMPTED");
                context->trace_span_guard->setAttribute(telemetry::kAttrRtpLlmErrorCode,
                                                        static_cast<int64_t>(ErrorCode::PRIORITY_PREEMPTED));
                context->trace_span_guard->setAttribute(telemetry::kAttrRtpLlmErrorReason, "PRIORITY_PREEMPTED");
            }
            if (time_info_override) {
                time_info  = *time_info_override;
                has_stream = true;
            } else {
                stream = context->getStream();
                if (stream) {
                    time_info  = stream->getTimeInfo();
                    has_stream = true;
                    if (request_ok && time_info.generation_done) {
                        input_tokens  = stream->inputLength();
                        output_tokens = stream->outputTokenLen();
                    }
                }
            }
        }

        context->closeGrpcStream();
        if (has_stream) {
            telemetry::PhaseTiming phase_timing;
            phase_timing.begin_time_us               = time_info.begin_time_us;
            phase_timing.running_started             = time_info.running_started;
            phase_timing.running_started_time_us     = time_info.running_started_time_us;
            phase_timing.first_token_committed       = time_info.first_token_committed;
            phase_timing.first_token_time_us         = time_info.first_token_time_us;
            phase_timing.generation_done             = time_info.generation_done;
            phase_timing.generation_done_time_us     = time_info.generation_done_time_us;
            phase_timing.synthesis_end_time_us       = currentTimeUs();
            phase_timing.request_id                  = context->request_id;
            phase_timing.scheduler_enqueue_time_us   = time_info.scheduler_enqueue_time_us;
            phase_timing.can_run_time_us             = time_info.can_run_time_us;
            phase_timing.kv_ready_time_us            = time_info.kv_ready_time_us;
            phase_timing.prefill_previous_release_us = time_info.prefill_previous_release_us;
            phase_timing.prefill_dispatch_time_us    = time_info.prefill_dispatch_time_us;
            phase_timing.prefill_forward_time_us     = time_info.prefill_forward_time_us;
            phase_timing.cache_exposed_wait_us       = time_info.cache_exposed_wait_us;
            phase_timing.error_type =
                request_ok ? nullptr :
                             (batchErrorCode(logical_status) == static_cast<int64_t>(ErrorCode::PRIORITY_PREEMPTED) ?
                                  "PRIORITY_PREEMPTED" :
                                  telemetry::grpcStatusCodeName(logical_status.error_code()));
            telemetry::synthesizePhaseSpans(
                context->trace_span_guard->sharedSpan(), phase_timing, telemetry::PhaseRole::Prefill, request_ok);
            if (request_ok && time_info.generation_done) {
                telemetry::setUsageTokenAttributes(*context->trace_span_guard, input_tokens, output_tokens);
            }
        }
        context->trace_span_guard->finish();
        context->trace_span_guard.reset();
    } catch (...) {
        try {
            if (context && context->trace_span_guard) {
                context->trace_span_guard->finish();
                context->trace_span_guard.reset();
            }
        } catch (...) {}
    }
}

void DeferredPrefillContext::cancel(const grpc::Status& status) {
    if (!context) {
        return;
    }
    // Commit before publishing the OTHER terminal cause. tryMarkOtherTerminal()
    // also returns true when the cause is already OTHER, so it fences nothing:
    // the moment the cause becomes OTHER, requestLogicalFinalization() starts
    // succeeding on other threads (finishSlotOperation, cancelAll) and one of
    // them can close the logical span while logical_status is still OK, which
    // reports a failed request as a success and drops this status at the
    // trace_finished_ check. A priority terminal still wins after this point:
    // commitTerminalStatus() always lets a PRIORITY_PREEMPTED status overwrite,
    // and finalizePriorityPreemption() commits one explicitly.
    commitTerminalStatus(status);
    if (!context->tryMarkOtherTerminal()) {
        return;
    }
    context->error_status = status;
    context->cancel_state->store(true);
    context->tryCancelDownstream();
    auto stream = context->getStream();
    if (stream && !stream->hasError() && stream->getStatus() != StreamState::FINISHED) {
        stream->reportError(status.error_code() == grpc::StatusCode::CANCELLED ? ErrorCode::CANCELLED :
                                                                                 ErrorCode::UNKNOWN_ERROR,
                            status.error_message());
    }
    if (requestLogicalFinalization()) {
        finishLogicalTrace();
    }
}

bool DeferredPrefillContext::finishOperation() {
    std::lock_guard<std::mutex> lock(operation_mu_);
    if (!operation_active_) {
        return false;
    }
    operation_active_ = false;
    if (priority_finalize_requested_ && !priority_finalize_claimed_) {
        priority_finalize_claimed_ = true;
        return true;
    }
    return false;
}

DeferredPrefillContext::StartOperationResult DeferredPrefillContext::tryStartOperation() {
    std::lock_guard<std::mutex> lock(operation_mu_);
    if (operation_active_) {
        return {};
    }
    if (priority_finalize_requested_) {
        if (!priority_finalize_claimed_) {
            priority_finalize_claimed_ = true;
            return {/*started=*/false, /*priority_finalizer_claimed=*/true};
        }
        return {};
    }
    if (!context || context->terminalCause() != PrefillTerminalCause::ACTIVE || priority_finalize_claimed_) {
        return {};
    }
    operation_active_ = true;
    return {/*started=*/true, /*priority_finalizer_claimed=*/false};
}

bool DeferredPrefillContext::requestPriorityFinalization() {
    std::lock_guard<std::mutex> lock(operation_mu_);
    priority_finalize_requested_ = true;
    if (!operation_active_ && !priority_finalize_claimed_) {
        priority_finalize_claimed_ = true;
        return true;
    }
    return false;
}

grpc::Status DeferredPrefillContextMap::registerActive(int64_t                                        request_id,
                                                       const std::shared_ptr<DeferredPrefillContext>& deferred) {
    if (!deferred || !deferred->context) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "active prefill context is missing");
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (stopping_) {
        return grpc::Status(grpc::StatusCode::UNAVAILABLE, "Prefill batch server is shutting down");
    }
    const int64_t now_ms = autil::TimeUtility::currentTimeInMilliSeconds();
    sweepPriorityPreemptionTombstones(now_ms);
    sweepRecentlySeenRequests(now_ms);
    if (priority_preemption_tombstones_.find(request_id) != priority_preemption_tombstones_.end()) {
        return statusFromErrorInfo(ErrorInfo(ErrorCode::PRIORITY_PREEMPTED, "preempted by a higher-priority request"));
    }
    auto active = active_contexts_.find(request_id);
    if (active != active_contexts_.end()) {
        auto current = active->second.lock();
        if (current) {
            return grpc::Status(grpc::StatusCode::ALREADY_EXISTS, "request already exists in active context map");
        }
        active_contexts_.erase(active);
    }
    active_contexts_[request_id] = deferred;
    rememberRecentlySeenRequest(request_id, now_ms);
    return grpc::Status::OK;
}

grpc::Status DeferredPrefillContextMap::store(int64_t                                        request_id,
                                              const std::shared_ptr<DeferredPrefillContext>& deferred) {
    std::lock_guard<std::mutex> lock(mu_);
    if (stopping_) {
        return grpc::Status(grpc::StatusCode::UNAVAILABLE, "Prefill batch server is shutting down");
    }
    if (!contexts_.emplace(request_id, deferred).second) {
        return grpc::Status(grpc::StatusCode::ALREADY_EXISTS, "request already exists in deferred context map");
    }
    return grpc::Status::OK;
}

grpc::Status DeferredPrefillContextMap::armTtl(int64_t                                        request_id,
                                               const std::shared_ptr<DeferredPrefillContext>& deferred,
                                               std::chrono::milliseconds                      ttl) {
    auto alarm = std::make_shared<grpc::Alarm>();
    auto weak  = weak_from_this();
    ttl        = std::max(ttl, std::chrono::milliseconds(1));
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (stopping_) {
            return grpc::Status(grpc::StatusCode::UNAVAILABLE, "Prefill batch server is shutting down");
        }
        auto it = contexts_.find(request_id);
        if (it == contexts_.end() || it->second.get() != deferred.get()) {
            return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION,
                                "request context is missing from deferred context map");
        }
        deferred->ttl_alarm = alarm;
        // Arm before returning success. cancelAll() cannot remove this context
        // until Set() has completed, so Cancel() never races an unset Alarm.
        alarm->experimental().Set(std::chrono::system_clock::now() + ttl,
                                  [weak, request_id, expected = deferred.get()](bool ok) {
                                      if (ok) {
                                          if (auto contexts = weak.lock()) {
                                              contexts->expire(request_id, expected);
                                          }
                                      }
                                  });
    }
    return grpc::Status::OK;
}

grpc::Status DeferredPrefillContextMap::take(int64_t request_id, std::shared_ptr<DeferredPrefillContext>& deferred) {
    deferred.reset();
    {
        std::lock_guard<std::mutex> lock(mu_);
        sweepPriorityPreemptionTombstones(autil::TimeUtility::currentTimeInMilliSeconds());
        if (priority_preemption_tombstones_.find(request_id) != priority_preemption_tombstones_.end()) {
            return statusFromErrorInfo(
                ErrorInfo(ErrorCode::PRIORITY_PREEMPTED, "preempted by a higher-priority request"));
        }
        auto it = contexts_.find(request_id);
        if (it == contexts_.end()) {
            return grpc::Status(grpc::StatusCode::NOT_FOUND,
                                "request [" + std::to_string(request_id) + "] not found in deferred context map");
        }
        auto start_result = it->second->tryStartOperation();
        if (!start_result.started) {
            return it->second->context && it->second->context->isPriorityPreempted() ?
                       statusFromErrorInfo(
                           ErrorInfo(ErrorCode::PRIORITY_PREEMPTED, "preempted by a higher-priority request")) :
                       grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, "request context is already terminal");
        }
        deferred = std::move(it->second);
        contexts_.erase(it);
    }
    if (deferred->ttl_alarm) {
        deferred->ttl_alarm->Cancel();
    }
    return grpc::Status::OK;
}

std::shared_ptr<DeferredPrefillContext> DeferredPrefillContextMap::remove(int64_t                       request_id,
                                                                          const DeferredPrefillContext* expected) {
    std::shared_ptr<DeferredPrefillContext> deferred;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto                        it = contexts_.find(request_id);
        if (it == contexts_.end() || it->second.get() != expected) {
            return nullptr;
        }
        deferred = std::move(it->second);
        contexts_.erase(it);
        if (deferred->context) {
            deferred->context->tryMarkOtherTerminal();
        }
        auto active = active_contexts_.find(request_id);
        if (active != active_contexts_.end()) {
            auto current = active->second.lock();
            if (!current || current.get() == expected) {
                active_contexts_.erase(active);
            }
        }
        rememberRecentlySeenRequest(request_id, autil::TimeUtility::currentTimeInMilliSeconds());
    }
    if (deferred->ttl_alarm) {
        deferred->ttl_alarm->Cancel();
    }
    return deferred;
}

PriorityCancelResult DeferredPrefillContextMap::cancelByPriorityPreemption(
    int64_t request_id, std::shared_ptr<DeferredPrefillContext>& deferred, bool* newly_installed) {
    if (newly_installed) {
        *newly_installed = false;
    }
    std::shared_ptr<grpc::Alarm> alarm;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (stopping_) {
            return PriorityCancelResult::NOT_FOUND;
        }
        const int64_t now_ms = autil::TimeUtility::currentTimeInMilliSeconds();
        sweepPriorityPreemptionTombstones(now_ms);
        sweepRecentlySeenRequests(now_ms);
        auto tombstone = priority_preemption_tombstones_.find(request_id);
        if (tombstone != priority_preemption_tombstones_.end()) {
            deferred.reset();
            return tombstone->second.kind == PriorityPreemptionTombstoneKind::ACTIVE_CANCEL ?
                       PriorityCancelResult::ACCEPTED :
                       PriorityCancelResult::TOMBSTONED;
        }
        auto it = active_contexts_.find(request_id);
        if (it == active_contexts_.end()) {
            if (recently_seen_requests_.find(request_id) != recently_seen_requests_.end()) {
                deferred.reset();
                return PriorityCancelResult::NOT_FOUND;
            }
            installPriorityPreemptionTombstone(request_id, now_ms, PriorityPreemptionTombstoneKind::ABSENT_FENCE);
            deferred.reset();
            return PriorityCancelResult::TOMBSTONED;
        }
        deferred = it->second.lock();
        if (!deferred) {
            active_contexts_.erase(it);
            // The active entry itself proves registerActive previously won,
            // even if its weak owner disappeared after the seen TTL elapsed.
            // Refresh that evidence instead of misclassifying it as an
            // enqueue that never reached this Engine.
            rememberRecentlySeenRequest(request_id, now_ms);
            return PriorityCancelResult::NOT_FOUND;
        }

        // The terminal-cause CAS below is the first-cause linearization point.
        // Holding the registry lock also prevents Fetch/finish from moving the
        // context while the priority latch and tombstone are installed.
        const auto preempt_result = deferred->context->requestPriorityPreempt();
        if (preempt_result == PriorityPreemptionRequestResult::REJECTED) {
            deferred.reset();
            return PriorityCancelResult::NOT_FOUND;
        }
        if (newly_installed) {
            *newly_installed = preempt_result == PriorityPreemptionRequestResult::INSTALLED;
        }
        installPriorityPreemptionTombstone(request_id, now_ms, PriorityPreemptionTombstoneKind::ACTIVE_CANCEL);
        auto fetchable = contexts_.find(request_id);
        if (fetchable != contexts_.end() && fetchable->second.get() == deferred.get()) {
            contexts_.erase(fetchable);
            alarm = deferred->ttl_alarm;
        }
    }
    if (alarm) {
        alarm->Cancel();
    }
    return PriorityCancelResult::ACCEPTED;
}

void DeferredPrefillContextMap::installPriorityPreemptionTombstone(int64_t                         request_id,
                                                                   int64_t                         now_ms,
                                                                   PriorityPreemptionTombstoneKind kind) {
    const int64_t expires_at_ms                 = now_ms + kPriorityCancelRegistryTtlMs;
    priority_preemption_tombstones_[request_id] = PriorityPreemptionTombstone{expires_at_ms, kind};
    priority_preemption_tombstone_expiries_.emplace_back(expires_at_ms, request_id);
}

void DeferredPrefillContextMap::sweepPriorityPreemptionTombstones(int64_t now_ms) {
    while (!priority_preemption_tombstone_expiries_.empty()
           && priority_preemption_tombstone_expiries_.front().first <= now_ms) {
        const auto [expires_at_ms, request_id] = priority_preemption_tombstone_expiries_.front();
        priority_preemption_tombstone_expiries_.pop_front();
        auto tombstone = priority_preemption_tombstones_.find(request_id);
        if (tombstone != priority_preemption_tombstones_.end() && tombstone->second.expires_at_ms == expires_at_ms) {
            priority_preemption_tombstones_.erase(tombstone);
        }
    }
}

void DeferredPrefillContextMap::rememberRecentlySeenRequest(int64_t request_id, int64_t now_ms) {
    const int64_t expires_at_ms         = now_ms + kPriorityCancelRegistryTtlMs;
    recently_seen_requests_[request_id] = expires_at_ms;
    recently_seen_request_expiries_.emplace_back(expires_at_ms, request_id);
}

void DeferredPrefillContextMap::sweepRecentlySeenRequests(int64_t now_ms) {
    while (!recently_seen_request_expiries_.empty() && recently_seen_request_expiries_.front().first <= now_ms) {
        const auto [expires_at_ms, request_id] = recently_seen_request_expiries_.front();
        recently_seen_request_expiries_.pop_front();
        auto seen = recently_seen_requests_.find(request_id);
        if (seen != recently_seen_requests_.end() && seen->second == expires_at_ms) {
            recently_seen_requests_.erase(seen);
        }
    }
}

void DeferredPrefillContextMap::publishPriorityPreemptionCanceled(int64_t                       request_id,
                                                                  const DeferredPrefillContext* expected) {
    std::lock_guard<std::mutex> lock(mu_);
    auto                        tombstone = priority_preemption_tombstones_.find(request_id);
    if (tombstone != priority_preemption_tombstones_.end()
        && tombstone->second.kind == PriorityPreemptionTombstoneKind::ACTIVE_CANCEL) {
        // Typed CANCELED is now observable in WorkerStatus. Retain the same
        // expiry but downgrade the weak active ACK to an absent-request fence.
        tombstone->second.kind = PriorityPreemptionTombstoneKind::ABSENT_FENCE;
    }
    auto active = active_contexts_.find(request_id);
    if (active == active_contexts_.end()) {
        return;
    }
    auto current = active->second.lock();
    if (!current || current.get() == expected) {
        active_contexts_.erase(active);
    }
}

void DeferredPrefillContextMap::finish(int64_t request_id, const DeferredPrefillContext* expected) {
    std::lock_guard<std::mutex> lock(mu_);
    auto                        it = active_contexts_.find(request_id);
    if (it == active_contexts_.end()) {
        return;
    }
    auto current = it->second.lock();
    if (!current || current.get() == expected) {
        if (current && current->context) {
            current->context->tryMarkOtherTerminal();
        }
        active_contexts_.erase(it);
        rememberRecentlySeenRequest(request_id, autil::TimeUtility::currentTimeInMilliSeconds());
    }
}

void DeferredPrefillContextMap::expire(int64_t request_id, const DeferredPrefillContext* expected) {
    const grpc::Status expired_status(grpc::StatusCode::DEADLINE_EXCEEDED, "FetchResponse context TTL expired");
    std::shared_ptr<DeferredPrefillContext> deferred;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto                        it = contexts_.find(request_id);
        if (it == contexts_.end() || it->second.get() != expected) {
            return;
        }
        deferred = std::move(it->second);
        contexts_.erase(it);
        if (deferred->context) {
            // Commit before publishing the terminal cause. The publication is
            // what lets any other thread claim the logical finalizer, and the
            // cancel() below is only reached after mu_ is released, so a slot
            // operation completing in between would otherwise close the span
            // while logical_status is still OK.
            deferred->commitTerminalStatus(expired_status);
            deferred->context->tryMarkOtherTerminal();
        }
        active_contexts_.erase(request_id);
        rememberRecentlySeenRequest(request_id, autil::TimeUtility::currentTimeInMilliSeconds());
    }
    deferred->cancel(expired_status);
}

void DeferredPrefillContextMap::stopAccepting() {
    std::lock_guard<std::mutex> lock(mu_);
    stopping_ = true;
}

void DeferredPrefillContextMap::cancelAll(const grpc::Status& status) {
    std::vector<std::shared_ptr<DeferredPrefillContext>> deferred_contexts;
    std::vector<std::shared_ptr<DeferredPrefillContext>> active_only_contexts;
    {
        std::lock_guard<std::mutex> lock(mu_);
        stopping_ = true;
        deferred_contexts.reserve(contexts_.size());
        std::unordered_set<DeferredPrefillContext*> stored_contexts;
        for (auto& entry : contexts_) {
            if (entry.second && entry.second->context) {
                // Commit before publishing the terminal cause: cancel() for these
                // contexts only runs after mu_ is released below, so publishing
                // first would let a concurrent close-only finalizer report the
                // shutdown as a success.
                entry.second->commitTerminalStatus(status);
                entry.second->context->tryMarkOtherTerminal();
                stored_contexts.insert(entry.second.get());
            }
            deferred_contexts.push_back(std::move(entry.second));
        }
        for (auto& entry : active_contexts_) {
            if (auto active = entry.second.lock(); active && active->context) {
                const bool already_stored = stored_contexts.find(active.get()) != stored_contexts.end();
                if (!already_stored) {
                    active->commitTerminalStatus(status);
                }
                active->context->tryMarkOtherTerminal();
                if (!already_stored) {
                    active_only_contexts.push_back(std::move(active));
                }
            }
        }
        contexts_.clear();
        active_contexts_.clear();
    }
    for (auto& deferred : deferred_contexts) {
        if (deferred->ttl_alarm) {
            deferred->ttl_alarm->Cancel();
        }
        deferred->cancel(status);
    }
    for (auto& deferred : active_only_contexts) {
        if (deferred->requestLogicalFinalization()) {
            deferred->finishLogicalTrace();
        }
    }
}

PriorityCancelResult PrefillBatchRpcServer::onCancelRequest(int64_t request_id) {
    std::shared_ptr<DeferredPrefillContext> deferred;
    const auto result = deferred_contexts_->cancelByPriorityPreemption(request_id, deferred);
    // Active Stage 2/4 operations own their exit and submit finalization only
    // after quiescing. An idle Stage 3 context is submitted immediately. No
    // waiter is ever placed on the prepare pool.
    if (result == PriorityCancelResult::ACCEPTED && deferred && deferred->requestPriorityFinalization()) {
        schedulePriorityFinalization(request_id, deferred);
    }
    return result;
}

void PrefillBatchRpcServer::finishSlotOperation(int64_t                                        request_id,
                                                const std::shared_ptr<DeferredPrefillContext>& deferred) {
    if (!deferred) {
        return;
    }
    if (deferred->finishOperation()) {
        schedulePriorityFinalization(request_id, deferred);
        return;
    }
    if (deferred->context && deferred->context->terminalCause() != PrefillTerminalCause::ACTIVE
        && deferred->requestLogicalFinalization()) {
        deferred->finishLogicalTrace();
    }
}

void PrefillBatchRpcServer::finalizePriorityPreemption(int64_t                                 request_id,
                                                       std::shared_ptr<DeferredPrefillContext> deferred) {
    auto                     stream = deferred->context->getStream();
    GenerateStream::TimeInfo time_info;
    const bool               has_stream = static_cast<bool>(stream);
    if (has_stream) {
        time_info = stream->getTimeInfo();
    }
    if (!deferred->context->finalizePriorityPreemption()) {
        // The scheduler still owns the local stream. Retry in a later executor
        // turn rather than occupying a worker in an unbounded polling loop.
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        schedulePriorityFinalization(request_id, std::move(deferred));
        return;
    }
    deferred->commitTerminalStatus(deferred->context->error_status);
    deferred->finishLogicalTrace(has_stream ? &time_info : nullptr);
    deferred_contexts_->publishPriorityPreemptionCanceled(request_id, deferred.get());
}

void PrefillBatchRpcServer::schedulePriorityFinalization(int64_t                                 request_id,
                                                         std::shared_ptr<DeferredPrefillContext> deferred) {
    if (!priority_cancel_executor_ || !priority_cancel_executor_->submit([this, request_id, deferred] {
            finalizePriorityPreemption(request_id, deferred);
        })) {
        RTP_LLM_LOG_WARNING("request [%ld] priority-preemption finalizer executor is stopping", request_id);
    }
}

size_t DeferredPrefillContextMap::size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return contexts_.size();
}

PrefillBatchRpcServer::PrefillBatchRpcServer(): next_refill_grant_id_(firstRefillGrantId()) {}

PrefillBatchRpcServer::~PrefillBatchRpcServer() {
    beginShutdown();
    deferred_contexts_->cancelAll(grpc::Status(grpc::StatusCode::UNAVAILABLE, "Prefill batch server is shutting down"));
    if (prepare_resource_worker_pool_) {
        prepare_resource_worker_pool_->stop();
        prepare_resource_worker_pool_.reset();
    }
    if (priority_cancel_executor_) {
        priority_cancel_executor_->stop();
        priority_cancel_executor_.reset();
    }
}

grpc::Status PrefillBatchRpcServer::init(const EngineInitParams&                                maga_init_params,
                                         std::unique_ptr<rtp_llm::ProposeModelEngineInitParams> propose_params,
                                         py::object                                             mm_process_engine) {
    auto ret = PrefillRpcServer::init(maga_init_params, std::move(propose_params), mm_process_engine);
    if (!ret.ok()) {
        return ret;
    }
    initThreadPools();
    return grpc::Status::OK;
}

// ---------------------------------------------------------------------------
// Batch infrastructure: short-lived resource preparation only
// ---------------------------------------------------------------------------

void PrefillBatchRpcServer::beginShutdown() {
    if (!stopping_.exchange(true)) {
        deferred_contexts_->stopAccepting();
        std::lock_guard<std::mutex> lock(refill_mutex_);
        refill_grant_.reset();
        direct_refill_claims_.clear();
    }
}

void PrefillBatchRpcServer::initThreadPools() {
    const auto&   pd_sep_config     = maga_init_params_.pd_sep_config;
    const int64_t concurrency_limit = std::max<int64_t>(1, maga_init_params_.concurrency_config.concurrency_limit);
    const int64_t configured_prepare_size       = pd_sep_config.prefill_prepare_resource_pool_size > 0 ?
                                                      pd_sep_config.prefill_prepare_resource_pool_size :
                                                      concurrency_limit * 2;
    const int64_t prepare_resource_threads      = std::max<int64_t>(128, configured_prepare_size);
    const int64_t prepare_resource_queue        = prepare_resource_threads;
    const size_t  prepare_resource_thread_count = static_cast<size_t>(prepare_resource_threads);
    const size_t  prepare_resource_queue_size   = static_cast<size_t>(prepare_resource_queue);

    prepare_resource_worker_pool_ = std::make_shared<autil::LockFreeThreadPool>(
        prepare_resource_thread_count, prepare_resource_queue_size, nullptr, "PrefillPrepareResource");
    RTP_LLM_CHECK_WITH_INFO(prepare_resource_worker_pool_->start(),
                            "PrefillRpcServer prepare-resource thread pool start failed");
    RTP_LLM_LOG_INFO("PrefillRpcServer prepare-resource pool started: threads=%ld queue=%ld "
                     "(configured=%ld concurrency_limit=%ld)",
                     prepare_resource_threads,
                     prepare_resource_queue,
                     pd_sep_config.prefill_prepare_resource_pool_size,
                     concurrency_limit);

    const size_t cancel_workers = static_cast<size_t>(std::min<int64_t>(16, std::max<int64_t>(2, concurrency_limit)));
    priority_cancel_executor_   = std::make_unique<PriorityCancelExecutor>(cancel_workers);
}

// ---------------------------------------------------------------------------
// EnqueueBatch — single-DP adapter for EnqueueGroup
// ---------------------------------------------------------------------------

grpc::Status PrefillBatchRpcServer::AwaitPrefillRefill(grpc::ServerContext*          context,
                                                       const PrefillRefillRequestPB* request,
                                                       PrefillRefillGrantPB*         response) {
    auto* normal_engine = dynamic_cast<NormalEngine*>(engine_.get());
    auto* scheduler     = normal_engine == nullptr ? nullptr : normal_engine->prefillRefillScheduler();
    if (scheduler == nullptr || maga_init_params_.parallelism_config.dp_size != 1) {
        return grpc::Status(grpc::StatusCode::UNIMPLEMENTED, "Prefill refill requires single-DP Prefill");
    }
    const int max_waiting_streams = request->max_waiting_streams();
    const int max_streams         = request->max_streams();
    if (max_waiting_streams < -1 || max_waiting_streams == 0 || max_streams < -1 || max_streams == 0) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "Prefill refill stream limits must be positive or -1");
    }
    // Capability is echoed even when the watch ends without a grant.
    response->set_direct_delivery(request->direct_delivery());
    refill_requested_.store(true, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(refill_mutex_);
        if (refill_waiter_) {
            return grpc::Status(grpc::StatusCode::ALREADY_EXISTS, "Prefill refill already has a waiter");
        }
        refill_waiter_ = true;
    }
    autil::ScopeGuard release_waiter([this] {
        std::lock_guard<std::mutex> lock(refill_mutex_);
        refill_waiter_ = false;
    });
    const auto        deadline = RefillClock::now() + kPrefillRefillPoll;
    while (!stopping_.load() && !rpcCancelled(context)) {
        const auto now = RefillClock::now();
        if (now >= deadline) {
            return grpc::Status::OK;
        }
        const auto forward = normal_engine->prefillForwardTiming();
        const auto capacity =
            scheduler->prefillRefillCapacity(max_waiting_streams, max_streams, forward.releasing_streams);
        auto wait_time = kPrefillRefillRecheck;
        {
            std::lock_guard<std::mutex> lock(refill_mutex_);
            if (refill_grant_ && refill_grant_->expires_at <= now) {
                refill_grant_.reset();
                direct_refill_claims_.clear();
            }
            if (!refill_staging_ && direct_refill_staging_ == 0 && !refill_grant_ && !stopping_.load()
                && !rpcCancelled(context)) {
                size_t  available      = capacity.available;
                int64_t compute_tokens = capacity.compute_tokens;
                if (refill_lead_ && forward.expected_end != RefillClock::time_point{}) {
                    const auto remaining = forward.expected_end - now;
                    if (remaining <= *refill_lead_) {
                        available      = capacity.after_forward;
                        compute_tokens = capacity.compute_tokens_after_forward;
                    } else {
                        available = 0;
                        wait_time =
                            std::min(wait_time,
                                     std::max(std::chrono::milliseconds(1),
                                              std::chrono::ceil<std::chrono::milliseconds>(remaining - *refill_lead_)));
                    }
                }
                if (available > 0 && compute_tokens >= 0) {
                    available     = std::min(available, static_cast<size_t>(std::numeric_limits<int32_t>::max()));
                    refill_grant_ = RefillGrant{next_refill_grant_id_++,
                                                available,
                                                max_waiting_streams,
                                                max_streams,
                                                now,
                                                now + kPrefillRefillWait,
                                                request->direct_delivery()};
                    response->set_grant_id(refill_grant_->id);
                    response->set_max_requests(static_cast<int32_t>(available));
                    response->set_compute_tokens(compute_tokens);
                    return grpc::Status::OK;
                }
            }
        }
        normal_engine->waitForPrefillForwardChange(forward.version, wait_time);
    }
    return stopping_.load() ? grpc::Status(grpc::StatusCode::UNAVAILABLE, "Prefill batch server is shutting down") :
                              grpc::Status(grpc::StatusCode::CANCELLED, "Prefill refill wait cancelled");
}

std::optional<PrefillBatchRpcServer::RefillGrant>
PrefillBatchRpcServer::claimDirectRefill(const GenerateInputPB& request) {
    std::lock_guard<std::mutex> lock(refill_mutex_);
    const size_t                request_count = request.prefill_refill_request_count();
    if (stopping_.load() || !refill_grant_ || !refill_grant_->direct_delivery
        || refill_grant_->id != request.prefill_refill_grant_id() || refill_grant_->expires_at <= RefillClock::now()
        || request_count == 0 || request_count > refill_grant_->max_requests
        || (refill_grant_->direct_request_count != 0 && refill_grant_->direct_request_count != request_count)
        || !direct_refill_claims_.insert(request.request_id()).second) {
        return std::nullopt;
    }
    refill_grant_->direct_request_count = request_count;
    auto grant                          = *refill_grant_;
    ++direct_refill_staging_;
    if (direct_refill_claims_.size() == request_count) {
        // The advertised allowance is spent, but staged calls still count
        // until each request completes the scheduler handoff or aborts.
        refill_grant_.reset();
        direct_refill_claims_.clear();
    }
    return grant;
}

grpc::Status PrefillBatchRpcServer::syncPrefixWithRefill(PrefillGenerateContext& prefill_context) {
    CHECK_REQUEST_STOP(prefill_context)
    auto grant = claimDirectRefill(*prefill_context.rpc_context.request);
    if (!grant) {
        setContextError(prefill_context,
                        ErrorInfo(ErrorCode::CONCURRENCY_LIMIT_ERROR, "Prefill refill grant unavailable"));
        return prefill_context.error_status;
    }
    autil::ScopeGuard release_stage([this] {
        std::lock_guard<std::mutex> lock(refill_mutex_);
        --direct_refill_staging_;
    });
    auto              status = preparePrefix(prefill_context);
    if (!status.ok()) {
        return status;
    }

    auto&      normal_engine = static_cast<NormalEngine&>(*engine_);
    auto&      scheduler     = *normal_engine.prefillRefillScheduler();
    auto       stream        = normal_engine.makeStream(prefill_context.generate_input);
    const auto ready         = RefillClock::now();
    if (ready < grant->expires_at && !stream->hasError()) {
        observeRefillPreparation(ready - grant->issued_at, true);
    }
    prefill_context.stat_info.nextStage();
    autil::ScopeGuard           finish_stage([&prefill_context] { prefill_context.stat_info.finishStage(); });
    const std::function<bool()> can_commit = [&] {
        return !stopping_.load() && !prefill_context.requestDeadlineExceeded() && !prefill_context.isRequestCancelled()
               && RefillClock::now() < grant->expires_at;
    };
    while (!stream->hasError()) {
        CHECK_REQUEST_STOP(prefill_context)
        if (stopping_.load()) {
            setContextError(prefill_context,
                            ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "Prefill server is shutting down"),
                            grpc::Status(grpc::StatusCode::UNAVAILABLE, "Prefill server is shutting down"));
            return prefill_context.error_status;
        }
        if (RefillClock::now() >= grant->expires_at) {
            setContextError(
                prefill_context,
                ErrorInfo(ErrorCode::CONCURRENCY_LIMIT_ERROR, "Prefill refill did not acquire scheduler room"));
            return prefill_context.error_status;
        }
        const auto forward = normal_engine.prefillForwardTiming();
        // Admission checks the limits while inserting under the FIFO lock.
        // Other pending or newly arrived requests can win a vacant slot.
        const auto enqueue =
            scheduler.enqueuePrefillRefillStream(stream, grant->max_waiting_streams, grant->max_streams, can_commit);
        if (enqueue.ok()) {
            prefill_context.setStream(stream);
            const auto ready_wait = RefillClock::now() - ready;
            reportRefillReadyWait(ready_wait);
            RTP_LLM_LOG_DEBUG(
                "Prefill direct refill grant=%llu request_id=%ld ready_to_admission_us=%lld",
                static_cast<unsigned long long>(grant->id),
                prefill_context.request_id,
                static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(ready_wait).count()));
            return grpc::Status::OK;
        }
        if (absl::IsCancelled(enqueue)) {
            // Re-read the actual cancelling condition at the top of the loop.
            continue;
        }
        if (!absl::IsResourceExhausted(enqueue)) {
            setContextError(prefill_context,
                            stream->hasError() ?
                                stream->statusInfo() :
                                ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, std::string(enqueue.message())));
            return prefill_context.error_status;
        }
        normal_engine.waitForPrefillForwardChange(forward.version, kPrefillRefillRecheck);
    }
    setContextError(prefill_context, stream->statusInfo());
    return prefill_context.error_status;
}

grpc::Status PrefillBatchRpcServer::EnqueueBatch(grpc::ServerContext*         context,
                                                 const EnqueueBatchRequestPB* request,
                                                 EnqueueBatchResponsePB*      response) {
    RTP_LLM_PROFILE_FUNCTION();
    const auto& parallelism_config = maga_init_params_.parallelism_config;
    RTP_LLM_CHECK_WITH_INFO(parallelism_config.dp_size == 1,
                            "EnqueueBatch only supports single-DP mode, dp_size=%ld",
                            parallelism_config.dp_size);

    const int             local_dp_rank = static_cast<int>(parallelism_config.dp_rank);
    EnqueueGroupRequestPB group_request;
    group_request.set_batch_id(request->batch_id());
    group_request.set_dp_rank(local_dp_rank);
    group_request.set_fetch_attach_timeout_ms(request->fetch_attach_timeout_ms());
    group_request.set_prefill_refill_grant_id(request->prefill_refill_grant_id());
    response->set_batch_id(request->batch_id());

    int                         input_count          = 0;
    bool                        duplicate_request_id = false;
    std::unordered_set<int64_t> seen_request_ids;
    for (const auto& dp_slot : request->dp_slots()) {
        for (const auto& external_input : dp_slot.requests()) {
            ++input_count;
            if (external_input.has_input() && !seen_request_ids.insert(external_input.input().request_id()).second) {
                duplicate_request_id = true;
            }
        }
    }
    if (duplicate_request_id) {
        for (const auto& dp_slot : request->dp_slots()) {
            for (const auto& external_input : dp_slot.requests()) {
                if (external_input.has_input()) {
                    addBatchError(response,
                                  external_input.input().request_id(),
                                  grpc::StatusCode::ALREADY_EXISTS,
                                  "duplicate request_id in EnqueueBatch");
                } else {
                    addBatchError(response,
                                  /*request_id=*/0,
                                  grpc::StatusCode::INVALID_ARGUMENT,
                                  "EnqueueBatch external request missing input");
                }
            }
        }
        return grpc::Status::OK;
    }

    for (const auto& dp_slot : request->dp_slots()) {
        for (const auto& external_input : dp_slot.requests()) {
            if (dp_slot.dp_rank() != local_dp_rank) {
                addBatchError(response,
                              external_input.has_input() ? external_input.input().request_id() : 0,
                              grpc::StatusCode::INVALID_ARGUMENT,
                              "EnqueueBatch dp_rank mismatch, request dp_rank " + std::to_string(dp_slot.dp_rank())
                                  + ", local dp_rank " + std::to_string(local_dp_rank));
                continue;
            }
            auto* group_input = group_request.add_requests();
            if (external_input.has_input()) {
                group_input->mutable_input()->CopyFrom(external_input.input());
            }
        }
    }

    EnqueueBatchResponsePB group_response;
    auto                   status = EnqueueGroup(context, &group_request, &group_response);
    response->mutable_successes()->MergeFrom(group_response.successes());
    response->mutable_errors()->MergeFrom(group_response.errors());
    RTP_LLM_CHECK_WITH_INFO(response->successes_size() + response->errors_size() == input_count,
                            "EnqueueBatch result size mismatch: request=%d response=%d",
                            input_count,
                            response->successes_size() + response->errors_size());
    return status;
}

// ---------------------------------------------------------------------------
// EnqueueGroup — mirrors GenerateStreamCall: linear top level over named phases
// ---------------------------------------------------------------------------

grpc::Status PrefillBatchRpcServer::EnqueueGroup(grpc::ServerContext*         context,
                                                 const EnqueueGroupRequestPB* request,
                                                 EnqueueBatchResponsePB*      response) {
    RTP_LLM_PROFILE_FUNCTION();
    if (request_logger_) {
        for (const auto& item : request->requests()) {
            if (item.has_input()) {
                request_logger_->log(item.input());
            }
        }
    }
    response->set_batch_id(request->batch_id());
    if (stopping_.load()) {
        for (const auto& item : request->requests()) {
            addBatchError(response,
                          item.has_input() ? item.input().request_id() : 0,
                          grpc::StatusCode::UNAVAILABLE,
                          "Prefill batch server is shutting down");
        }
        return grpc::Status::OK;
    }

    std::vector<BatchSlot> slots;
    auto                   status = admitGroup(request, response, slots);
    if (status.ok() && !slots.empty()) {
        std::optional<RefillGrant> grant;
        autil::ScopeGuard          release_stage([this, &grant] {
            if (grant) {
                std::lock_guard<std::mutex> lock(refill_mutex_);
                refill_staging_ = false;
            }
        });
        if (request->prefill_refill_grant_id() != 0) {
            std::lock_guard<std::mutex> lock(refill_mutex_);
            if (!stopping_.load() && !rpcCancelled(context) && refill_grant_ && !refill_grant_->direct_delivery
                && refill_grant_->id == request->prefill_refill_grant_id() && !refill_staging_) {
                if (refill_grant_->expires_at > RefillClock::now() && slots.size() <= refill_grant_->max_requests) {
                    grant           = *refill_grant_;
                    refill_staging_ = true;
                }
                refill_grant_.reset();
            }
        }
        if (request->prefill_refill_grant_id() == 0 || grant) {
            status = acceptGroup(std::move(slots), response, context, grant ? &*grant : nullptr);
        } else {
            for (const auto& slot : slots) {
                addBatchError(response,
                              slot.input->request_id(),
                              grpc::StatusCode::RESOURCE_EXHAUSTED,
                              "Prefill refill grant expired, unavailable, or too small");
            }
        }
    }
    const int response_size = response->successes_size() + response->errors_size();
    RTP_LLM_CHECK_WITH_INFO(response_size == request->requests_size(),
                            "EnqueueGroup result size mismatch: request=%d response=%d",
                            request->requests_size(),
                            response_size);
    return status;
}

grpc::Status PrefillBatchRpcServer::admitGroup(const EnqueueGroupRequestPB* request,
                                               EnqueueBatchResponsePB*      response,
                                               std::vector<BatchSlot>&      slots) {
    std::vector<const GenerateInputPB*> all_inputs;
    all_inputs.reserve(request->requests_size());
    std::unordered_set<int64_t> seen_request_ids;
    bool                        duplicate_request_id = false;
    for (const auto& dp_input : request->requests()) {
        if (!dp_input.has_input()) {
            addBatchError(response,
                          /*request_id=*/0,
                          grpc::StatusCode::INVALID_ARGUMENT,
                          "EnqueueGroup request missing input");
            continue;
        }
        all_inputs.push_back(&dp_input.input());
        if (!seen_request_ids.insert(dp_input.input().request_id()).second) {
            duplicate_request_id = true;
        }
    }

    response->mutable_successes()->Reserve(static_cast<int>(all_inputs.size()));
    response->mutable_errors()->Reserve(static_cast<int>(all_inputs.size()));

    auto add_error_for_all = [&](int64_t code, const std::string& message) {
        for (const auto* input : all_inputs) {
            addBatchError(response, input->request_id(), code, message);
        }
    };

    const int local_dp_rank = static_cast<int>(maga_init_params_.parallelism_config.dp_rank);
    if (request->dp_rank() != local_dp_rank) {
        add_error_for_all(grpc::StatusCode::INVALID_ARGUMENT,
                          "EnqueueGroup dp_rank mismatch, request dp_rank " + std::to_string(request->dp_rank())
                              + ", local dp_rank " + std::to_string(local_dp_rank));
        return grpc::Status::OK;
    }
    if (duplicate_request_id) {
        add_error_for_all(grpc::StatusCode::ALREADY_EXISTS, "duplicate request_id in EnqueueGroup");
        return grpc::Status::OK;
    }

    slots.reserve(all_inputs.size());
    const int group_size = static_cast<int>(all_inputs.size());
    for (const auto* input : all_inputs) {
        auto input_copy = std::make_shared<GenerateInputPB>(*input);
        // Worker status derives batch_id from stream metadata; the batch RPC envelope is authoritative.
        input_copy->set_group_size(group_size);
        input_copy->mutable_group_id()->set_value(request->batch_id());

        BatchSlot slot;
        slot.input                   = std::move(input_copy);
        slot.fetch_attach_timeout_ms = request->fetch_attach_timeout_ms();
        slots.push_back(std::move(slot));
    }

    return grpc::Status::OK;
}

grpc::Status PrefillBatchRpcServer::acceptGroup(std::vector<BatchSlot>  slots,
                                                EnqueueBatchResponsePB* response,
                                                grpc::ServerContext*    context,
                                                const RefillGrant*      grant) {
    const auto preparation_started = RefillClock::now();
    buildSlotContexts(slots);
    auto prepare_results = prepareGroup(slots);

    std::vector<ReadySlot> ready_slots;
    ready_slots.reserve(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        auto& slot            = slots[i];
        auto& result          = prepare_results[i];
        auto  request_id      = slot.input->request_id();
        auto& prefill_context = *slot.deferred->context;
        if (!result.prepared) {
            if (result.stage_status.ok()) {
                result.stage_status = grpc::Status(grpc::StatusCode::INTERNAL, "prepareAllocateResource failed");
            }
            // Finish under the same mutex used by Cancel, then select the
            // terminal status. If Cancel won, its 8429 latch must override
            // every prepare error/exception; if finish won, Cancel returns
            // NOT_FOUND.
            deferred_contexts_->finish(request_id, slot.deferred.get());
            result.stage_status = preferPriorityPreemption(prefill_context, result.stage_status);
            slot.deferred->commitTerminalStatus(result.stage_status);
            addBatchError(
                response, request_id, batchErrorCode(result.stage_status), result.stage_status.error_message());
            continue;
        }

        // PREPARE ownership ended in its own future. Claim a new group-phase
        // operation before touching the context again. A priority finalizer
        // that won the gap owns the context and this slot must not continue.
        const auto start_result = slot.deferred->tryStartOperation();
        if (start_result.priority_finalizer_claimed) {
            schedulePriorityFinalization(request_id, slot.deferred);
        }
        if (!start_result.started) {
            deferred_contexts_->finish(request_id, slot.deferred.get());
            auto terminal_status =
                prefill_context.isPriorityPreempted() ?
                    preferPriorityPreemption(prefill_context, grpc::Status::OK) :
                    grpc::Status(grpc::StatusCode::UNAVAILABLE, "request became terminal before group admission");
            slot.deferred->commitTerminalStatus(terminal_status);
            if (slot.deferred->requestLogicalFinalization()) {
                slot.deferred->finishLogicalTrace();
            }
            addBatchError(response, request_id, batchErrorCode(terminal_status), terminal_status.error_message());
            continue;
        }

        // Frontend sends FetchResponse only after the master has received this
        // request's success ACK and set enqueued_by_master. The supported
        // frontend therefore cannot Fetch in this interval. Storing first
        // atomically prevents concurrent batches from enqueueing the same ID.
        auto deferred = storeSlot(slot, response);
        if (deferred) {
            ready_slots.push_back(ReadySlot{&slot, std::move(deferred)});
        }
    }

    const auto preparation_finished = RefillClock::now();
    if (!ready_slots.empty() && refill_requested_.load(std::memory_order_relaxed)) {
        observeRefillPreparation(preparation_finished - (grant ? grant->issued_at : preparation_started),
                                 grant != nullptr);
    }
    auto enqueue_status =
        grant ?
            waitForRefillAdmission(ready_slots, response, context, *grant, preparation_started + kPrefillRefillWait) :
            grpc::Status::OK;
    if (enqueue_status.ok()) {
        if (grant) {
            enqueue_status = enqueueGroupStreams(ready_slots, response, grant, [this, context, preparation_started] {
                return !stopping_.load() && !rpcCancelled(context)
                       && RefillClock::now() < preparation_started + kPrefillRefillWait;
            });
        } else {
            enqueue_status = enqueueGroupStreams(ready_slots, response, nullptr, {});
        }
    }
    if (grant) {
        const auto ready_wait = RefillClock::now() - preparation_finished;
        if (enqueue_status.ok() && !ready_slots.empty()) {
            reportRefillReadyWait(ready_wait);
        }
        RTP_LLM_LOG_DEBUG(
            "Prefill refill grant=%llu grant_to_ready_us=%lld ready_to_admission_us=%lld admitted=%zu",
            static_cast<unsigned long long>(grant->id),
            static_cast<long long>(
                std::chrono::duration_cast<std::chrono::microseconds>(preparation_finished - grant->issued_at).count()),
            static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(ready_wait).count()),
            enqueue_status.ok() ? ready_slots.size() : size_t{0});
    }
    if (!enqueue_status.ok()) {
        for (auto& ready_slot : ready_slots) {
            rejectSlot(ready_slot, enqueue_status, response);
        }
        return grpc::Status::OK;
    }

    for (auto& ready_slot : ready_slots) {
        publishSlot(ready_slot, response);
    }
    return grpc::Status::OK;
}

void PrefillBatchRpcServer::observeRefillPreparation(RefillClock::duration duration, bool granted) {
    std::lock_guard<std::mutex> lock(refill_mutex_);
    if (!refill_lead_) {
        refill_lead_ = duration;
    } else if (granted) {
        // Blend only full grant-to-ready samples after bootstrap, including Master and wire latency.
        *refill_lead_ += (duration - *refill_lead_) / 4;
    }
}

void PrefillBatchRpcServer::reportRefillReadyWait(RefillClock::duration duration) {
    if (metrics_reporter_) {
        try {
            RtpLLMEngineMetricsCollector collector;
            collector.prefill_refill_ready_wait_us =
                std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
            metrics_reporter_->report<RtpLLMEngineMetrics, RtpLLMEngineMetricsCollector>(nullptr, &collector);
        } catch (...) {
            RTP_LLM_LOG_DEBUG("Failed to report Prefill refill ready wait");
        }
    }
}

grpc::Status PrefillBatchRpcServer::waitForRefillAdmission(std::vector<ReadySlot>& ready_slots,
                                                           EnqueueBatchResponsePB* response,
                                                           grpc::ServerContext*    context,
                                                           const RefillGrant&      grant,
                                                           RefillClock::time_point deadline) {
    auto& normal_engine = static_cast<NormalEngine&>(*engine_);
    auto& scheduler     = *normal_engine.prefillRefillScheduler();
    while (!ready_slots.empty()) {
        if (stopping_.load()) {
            return grpc::Status(grpc::StatusCode::UNAVAILABLE, "Prefill batch server is shutting down");
        }
        if (rpcCancelled(context)) {
            return grpc::Status(grpc::StatusCode::CANCELLED, "Prefill refill enqueue cancelled");
        }
        if (RefillClock::now() >= deadline) {
            return grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "Prefill refill did not acquire scheduler room");
        }

        const int64_t now_us = currentTimeUs();
        ready_slots.erase(
            std::remove_if(ready_slots.begin(),
                           ready_slots.end(),
                           [&](ReadySlot& slot) {
                               auto& prefill = *slot.deferred->context;
                               if (prefill.isPriorityPreempted()) {
                                   rejectSlot(slot, preferPriorityPreemption(prefill, grpc::Status::OK), response);
                                   return true;
                               }
                               if (prefill.request_timeout_ms > 0
                                   && (now_us - prefill.request_begin_time_us) / 1000 >= prefill.request_timeout_ms) {
                                   rejectSlot(slot,
                                              grpc::Status(grpc::StatusCode::DEADLINE_EXCEEDED,
                                                           "Request expired while waiting for Prefill refill"),
                                              response);
                                   return true;
                               }
                               return false;
                           }),
            ready_slots.end());
        const auto forward  = normal_engine.prefillForwardTiming();
        const auto capacity = scheduler.prefillRefillCapacity(grant.max_waiting_streams, grant.max_streams);
        if (ready_slots.size() <= capacity.available) {
            break;
        }
        normal_engine.waitForPrefillForwardChange(forward.version, kPrefillRefillRecheck);
    }
    return grpc::Status::OK;
}

void PrefillBatchRpcServer::buildSlotContexts(std::vector<BatchSlot>& slots) {
    for (auto& slot : slots) {
        RPCContext rpc_ctx{slot.input.get(), nullptr};
        auto       pfx_ctx = std::make_unique<PrefillGenerateContext>(
            &this->resource(),
            rpc_ctx,
            slot.input->generate_config().timeout_ms(),
            /*server_context=*/nullptr,
            metrics_reporter_,
            meta_,
            maga_init_params_.pd_sep_config.prefill_stop_stream_wait_timeout_ms);
        pfx_ctx->onflight_requests      = &onflight_requests_;
        pfx_ctx->loading_cache_requests = &loading_cache_requests_;
        auto guard                      = std::make_shared<AtomicGuard>(onflight_requests_);
        auto deferred                   = std::make_shared<DeferredPrefillContext>();
        deferred->context               = std::move(pfx_ctx);
        deferred->input                 = slot.input;
        deferred->request_guard         = std::move(guard);
        if (auto span = startBatchLogicalSpan(*slot.input); span != nullptr) {
            deferred->context->trace_span_guard = std::make_unique<telemetry::GrpcStatusSpanGuard>(
                span, &deferred->logical_status, telemetry::SpanStatusSemantics::Logical);
        }
        slot.deferred            = std::move(deferred);
        slot.registration_status = deferred_contexts_->registerActive(slot.input->request_id(), slot.deferred);
    }
}

PrefillBatchRpcServer::PrepareResult
PrefillBatchRpcServer::prepareSlotWithRetry(PrefillGenerateContext& prefill_context,
                                            int64_t                 max_retry_times,
                                            int64_t                 max_retry_timeout_ms,
                                            int64_t                 retry_interval_ms) {
    PrepareResult result;
    const auto    begin_time_us  = currentTimeUs();
    const int64_t retry_attempts = std::max<int64_t>(max_retry_times, 0);
    prefill_context.setRetryTimeoutMs(max_retry_timeout_ms);
    const auto stage = prefill_context.stat_info.saveStage();
    for (int64_t attempt = 0; attempt <= retry_attempts; ++attempt) {
        if (prefill_context.isPriorityPreempted()) {
            result.stage_status = preferPriorityPreemption(prefill_context, grpc::Status::OK);
            break;
        }
        if (prefill_context.isRequestCancelled()) {
            if (prefill_context.error_status.ok()) {
                setContextError(prefill_context, ErrorInfo(ErrorCode::CANCELLED, "request is cancelled"));
            }
            break;
        }
        if (prefill_context.requestDeadlineExceeded()) {
            setContextError(prefill_context, ErrorInfo(ErrorCode::GENERATE_TIMEOUT, "request deadline exhausted"));
            break;
        }
        if (attempt > 0 && prefill_context.retryDeadlineExceeded()) {
            break;
        }
        prefill_context.reset();
        prefill_context.stat_info.restoreStage(stage);
        prefill_context.retry_times++;
        prepareAllocateResource(prefill_context);
        if (prefill_context.isPriorityPreempted()) {
            result.stage_status = preferPriorityPreemption(prefill_context, prefill_context.error_status);
            break;
        }
        if (prefill_context.ok()) {
            result.prepared = true;
            break;
        }
        if (prefill_context.isRequestCancelled()) {
            break;
        }
        if (prefill_context.requestDeadlineExceeded()) {
            setContextError(prefill_context, ErrorInfo(ErrorCode::GENERATE_TIMEOUT, "request deadline exhausted"));
            break;
        }
        auto cost_time_us                  = currentTimeUs() - begin_time_us;
        prefill_context.retry_cost_time_ms = cost_time_us / 1000;
        if (!prefill_context.shouldRetry() || prefill_context.retryDeadlineExceeded() || attempt == retry_attempts) {
            break;
        }
        const int64_t retry_sleep_us = prefill_context.cappedRetrySleepUs(retry_interval_ms);
        if (retry_sleep_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(retry_sleep_us));
        }
    }
    if (!result.prepared && result.stage_status.ok()) {
        result.stage_status = prefill_context.error_status.ok() ? statusFromErrorInfo(prefill_context.error_info) :
                                                                  prefill_context.error_status;
        if (result.stage_status.ok()) {
            result.stage_status = grpc::Status(grpc::StatusCode::INTERNAL, "prepareAllocateResource failed");
        }
    }
    return result;
}

std::vector<PrefillBatchRpcServer::PrepareResult> PrefillBatchRpcServer::prepareGroup(std::vector<BatchSlot>& slots) {
    const auto max_retry_times      = maga_init_params_.pd_sep_config.prefill_retry_times;
    const auto max_retry_timeout_ms = maga_init_params_.pd_sep_config.prefill_retry_timeout_ms;

    std::vector<PrepareResult>                       results(slots.size());
    std::vector<autil::ThreadPoolBase::Future<void>> prepare_futures;
    prepare_futures.reserve(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        auto* slot   = &slots[i];
        auto* result = &results[i];
        if (!slot->registration_status.ok()) {
            result->stage_status = slot->registration_status;
            // Commit before publishing the terminal cause: tryMarkOtherTerminal()
            // lets another thread claim the logical finalizer, and once that
            // thread has run, commitTerminalStatus() is dropped at the
            // trace_finished_ check and this failure is reported as a success.
            // Same ordering rule as finishSlotFailure().
            slot->deferred->commitTerminalStatus(result->stage_status);
            slot->deferred->context->tryMarkOtherTerminal();
            finishSlotOperation(slot->input->request_id(), slot->deferred);
            continue;
        }
        try {
            auto future =
                prepare_resource_worker_pool_->async([this, slot, result, max_retry_times, max_retry_timeout_ms] {
                    auto& prefill_context = *slot->deferred->context;
                    try {
                        *result = prepareSlotWithRetry(prefill_context, max_retry_times, max_retry_timeout_ms);
                    } catch (const std::exception& e) {
                        result->stage_status = grpc::Status(
                            grpc::StatusCode::INTERNAL, "prepareAllocateResource exception: " + std::string(e.what()));
                    } catch (...) {
                        result->stage_status =
                            grpc::Status(grpc::StatusCode::INTERNAL, "prepareAllocateResource unknown exception");
                    }
                    if (!result->prepared) {
                        // Commit the concrete prepare failure BEFORE publishing the
                        // terminal cause, so a concurrent finalizer cannot drop it.
                        slot->deferred->commitTerminalStatus(result->stage_status);
                    }
                    if (!result->prepared && !prefill_context.tryMarkOtherTerminal()) {
                        // A priority terminal cause was already published, so it
                        // owns the outcome. commitTerminalStatus() lets a
                        // PRIORITY_PREEMPTED status overwrite the one committed
                        // above, which is why the mark's result can still be
                        // honoured after the fact.
                        result->stage_status = preferPriorityPreemption(prefill_context, result->stage_status);
                        slot->deferred->commitTerminalStatus(result->stage_status);
                    }
                    // PREPARE is owned per slot. A canceled slot can now hand
                    // itself to the finalizer without waiting for sibling
                    // futures or the remaining group phases.
                    finishSlotOperation(slot->input->request_id(), slot->deferred);
                });
            prepare_futures.emplace_back(std::move(future));
        } catch (const std::exception& e) {
            result->stage_status =
                grpc::Status(grpc::StatusCode::INTERNAL, "submit prepare task exception: " + std::string(e.what()));
            slot->deferred->commitTerminalStatus(result->stage_status);
            slot->deferred->context->tryMarkOtherTerminal();
            finishSlotOperation(slot->input->request_id(), slot->deferred);
        } catch (...) {
            result->stage_status = grpc::Status(grpc::StatusCode::INTERNAL, "submit prepare task unknown exception");
            slot->deferred->commitTerminalStatus(result->stage_status);
            slot->deferred->context->tryMarkOtherTerminal();
            finishSlotOperation(slot->input->request_id(), slot->deferred);
        }
    }
    for (auto& future : prepare_futures) {
        future.get();
    }
    return results;
}

grpc::Status PrefillBatchRpcServer::enqueueGroupStreams(std::vector<ReadySlot>&      ready_slots,
                                                        EnqueueBatchResponsePB*      response,
                                                        const RefillGrant*           grant,
                                                        const std::function<bool()>& can_commit) {
    if (ready_slots.empty()) {
        return grpc::Status::OK;
    }
    // Context-local R1 checkpoint. Active registration precedes prepare, so
    // an accepted priority Cancel is already latched here; no global
    // scheduler intent or full-stream scan is needed.
    std::vector<ReadySlot> live_slots;
    live_slots.reserve(ready_slots.size());
    for (auto& ready_slot : ready_slots) {
        auto& prefill_context = *ready_slot.deferred->context;
        if (prefill_context.isPriorityPreempted()) {
            rejectSlot(ready_slot, preferPriorityPreemption(prefill_context, grpc::Status::OK), response);
            continue;
        }
        live_slots.push_back(std::move(ready_slot));
    }
    ready_slots = std::move(live_slots);
    if (ready_slots.empty()) {
        return grpc::Status::OK;
    }
    std::vector<std::shared_ptr<GenerateInput>> generate_inputs;
    generate_inputs.reserve(ready_slots.size());
    for (auto& ready_slot : ready_slots) {
        auto& prefill_context = *ready_slot.deferred->context;
        prefill_context.stat_info.nextStage();
        generate_inputs.push_back(prefill_context.generate_input);
    }

    std::vector<bool>              enqueue_successes;
    std::vector<GenerateStreamPtr> streams;
    const auto                     mark_all_other_terminal = [&ready_slots] {
        for (auto& ready_slot : ready_slots) {
            if (ready_slot.deferred && ready_slot.deferred->context) {
                ready_slot.deferred->context->tryMarkOtherTerminal();
            }
        }
    };
    try {
        if (grant) {
            auto& normal_engine = static_cast<NormalEngine&>(*engine_);
            auto  result        = normal_engine.enqueuePrefillRefill(
                generate_inputs, grant->max_waiting_streams, grant->max_streams, can_commit);
            if (!result.ok()) {
                mark_all_other_terminal();
                const auto code = absl::IsCancelled(result.status()) ? grpc::StatusCode::CANCELLED :
                                                                       grpc::StatusCode::RESOURCE_EXHAUSTED;
                return grpc::Status(code, result.status().ToString());
            }
            std::tie(enqueue_successes, streams) = std::move(result).value();
        } else {
            std::tie(enqueue_successes, streams) = engine_->enqueueMultiple(generate_inputs);
        }
    } catch (const std::exception& e) {
        mark_all_other_terminal();
        return grpc::Status(grpc::StatusCode::INTERNAL, "enqueueMultiple exception: " + std::string(e.what()));
    } catch (...) {
        mark_all_other_terminal();
        return grpc::Status(grpc::StatusCode::INTERNAL, "enqueueMultiple unknown exception");
    }

    if (enqueue_successes.size() != generate_inputs.size() || streams.size() != generate_inputs.size()) {
        mark_all_other_terminal();
        return grpc::Status(grpc::StatusCode::INTERNAL,
                            "enqueueMultiple result size mismatch: input=" + std::to_string(generate_inputs.size())
                                + " status=" + std::to_string(enqueue_successes.size())
                                + " stream=" + std::to_string(streams.size()));
    }

    std::vector<ReadySlot> admitted_slots;
    admitted_slots.reserve(ready_slots.size());
    for (size_t i = 0; i < ready_slots.size(); ++i) {
        auto& stream     = streams[i];
        auto& ready_slot = ready_slots[i];
        if (!stream) {
            mark_all_other_terminal();
            return grpc::Status(grpc::StatusCode::INTERNAL, "enqueueMultiple returned null stream");
        }
        if (stream->streamId() != ready_slot.slot->input->request_id()) {
            mark_all_other_terminal();
            return grpc::Status(grpc::StatusCode::INTERNAL,
                                "enqueueMultiple result order mismatch: expected request_id="
                                    + std::to_string(ready_slot.slot->input->request_id())
                                    + " actual=" + std::to_string(stream->streamId()));
        }
        ready_slot.deferred->context->setStream(stream);
        ready_slot.deferred->context->setLocalStreamSchedulerOwned(enqueue_successes[i]);
        if (!enqueue_successes[i]) {
            // The scheduler rejection and priority Cancel arbitrate through
            // the same terminal-cause CAS. Whichever wins determines the
            // outward error; processing order below cannot rewrite it.
            ready_slot.deferred->context->tryMarkOtherTerminal();
            auto status = statusFromErrorInfo(stream->statusInfo());
            if (status.ok()) {
                status = grpc::Status(grpc::StatusCode::INTERNAL, "scheduler rejected request");
            }
            rejectSlot(ready_slot, status, response);
            continue;
        }
        if (ready_slot.deferred->context->isPriorityPreempted()) {
            rejectSlot(ready_slot, preferPriorityPreemption(*ready_slot.deferred->context, grpc::Status::OK), response);
            continue;
        }
        admitted_slots.push_back(std::move(ready_slot));
    }
    ready_slots = std::move(admitted_slots);
    return grpc::Status::OK;
}

std::shared_ptr<DeferredPrefillContext> PrefillBatchRpcServer::storeSlot(BatchSlot&              slot,
                                                                         EnqueueBatchResponsePB* response) {
    const auto request_id = slot.input->request_id();
    auto       deferred   = slot.deferred;

    const auto store_status = deferred_contexts_->store(request_id, deferred);
    if (!store_status.ok()) {
        deferred_contexts_->finish(request_id, deferred.get());
        const auto outward_status = preferPriorityPreemption(*deferred->context, store_status);
        if (!deferred->context->isPriorityPreempted()) {
            deferred->cancel(store_status);
        }
        addBatchError(response, request_id, batchErrorCode(outward_status), outward_status.error_message());
        finishSlotOperation(request_id, deferred);
        return nullptr;
    }
    return deferred;
}

void PrefillBatchRpcServer::publishSlot(ReadySlot& ready_slot, EnqueueBatchResponsePB* response) {
    auto&       slot       = *ready_slot.slot;
    const auto  request_id = slot.input->request_id();
    const auto& deferred   = ready_slot.deferred;
    if (deferred->context->isPriorityPreempted()) {
        rejectSlot(ready_slot, preferPriorityPreemption(*deferred->context, grpc::Status::OK), response);
        return;
    }
    constexpr int64_t kDefaultContextTtlMs = 10 * 60 * 1000;
    int64_t           ttl_ms = slot.fetch_attach_timeout_ms > 0 ? slot.fetch_attach_timeout_ms : kDefaultContextTtlMs;
    if (deferred->context->request_timeout_ms > 0) {
        const int64_t elapsed_ms   = (currentTimeUs() - deferred->context->request_begin_time_us) / 1000;
        const int64_t remaining_ms = deferred->context->request_timeout_ms - elapsed_ms;
        if (remaining_ms <= 0) {
            rejectSlot(ready_slot,
                       grpc::Status(grpc::StatusCode::DEADLINE_EXCEEDED,
                                    "request deadline expired before FetchResponse became available"),
                       response);
            return;
        }
        ttl_ms = std::min(ttl_ms, remaining_ms);
    }
    auto publish_status = deferred_contexts_->armTtl(request_id, deferred, std::chrono::milliseconds(ttl_ms));
    if (!publish_status.ok()) {
        rejectSlot(ready_slot, publish_status, response);
        return;
    }
    addBatchSuccess(response, request_id);
    finishSlotOperation(request_id, deferred);
}

void PrefillBatchRpcServer::rejectSlot(ReadySlot&              ready_slot,
                                       const grpc::Status&     status,
                                       EnqueueBatchResponsePB* response) {
    auto&   slot       = *ready_slot.slot;
    int64_t request_id = slot.input->request_id();
    auto    deferred   = deferred_contexts_->remove(request_id, ready_slot.deferred.get());
    if (!deferred) {
        deferred = ready_slot.deferred;
    }
    const auto outward_status =
        deferred && deferred->context ? preferPriorityPreemption(*deferred->context, status) : status;
    if (deferred && deferred->context && !deferred->context->isPriorityPreempted()
        && !deferred->context->cancel_state->load()) {
        deferred->cancel(outward_status);
    }
    addBatchError(response, request_id, batchErrorCode(outward_status), outward_status.error_message());
    ready_slot.deferred.reset();
    slot.deferred.reset();
    finishSlotOperation(request_id, deferred);
}

// ---------------------------------------------------------------------------
// FetchResponse — atomically take the stored context and continue its Decode stream
// ---------------------------------------------------------------------------

grpc::Status PrefillBatchRpcServer::FetchResponse(grpc::ServerContext*                   context,
                                                  const FetchRequestPB*                  request,
                                                  grpc::ServerWriter<GenerateOutputsPB>* writer) {
    RTP_LLM_PROFILE_FUNCTION();
    grpc::Status status = grpc::Status::OK;
    auto         span   = telemetry::startRpcServerSpan(
        "rtp_llm.fetch_response", context, /*pd_separation=*/true, "RpcService/FetchResponse");
    telemetry::GrpcStatusSpanGuard fetch_span_guard(span, &status);
    const int64_t                  request_id = request->request_id();
    fetch_span_guard.setAttribute(telemetry::kAttrRequestId, std::to_string(request_id));

    std::shared_ptr<DeferredPrefillContext> deferred;
    const auto                              take_status = deferred_contexts_->take(request_id, deferred);
    if (!take_status.ok()) {
        status = take_status;
        return status;
    }

    auto& prefill_context = *deferred->context;
    {
        // These pointers belong to this handler, not to the deferred request.
        // Detach while we still own the operation, before finishSlotOperation
        // can hand it to the asynchronous priority finalizer, including on exceptions.
        autil::ScopeGuard rpc_context_guard([&prefill_context, context] {
            if (context && context->IsCancelled()) {
                prefill_context.cancel_state->store(true);
            }
            prefill_context.server_context     = nullptr;
            prefill_context.rpc_context.writer = nullptr;
        });
        prefill_context.server_context     = context;
        prefill_context.rpc_context.writer = writer;
        try {
            status = finishStream(prefill_context);
        } catch (const std::exception& e) {
            status =
                grpc::Status(grpc::StatusCode::INTERNAL,
                             "request [" + prefill_context.request_key + "] finishStream exception [" + e.what() + "]");
        } catch (...) {
            status = grpc::Status(grpc::StatusCode::INTERNAL, "finishStream unknown exception");
        }
        // Linearize completion against Cancel: a Cancel that wins this map lock
        // has already latched its reason; a later Cancel no longer targets a
        // completed FetchResponse.
        deferred_contexts_->finish(request_id, deferred.get());
        status = preferPriorityPreemption(prefill_context, status);
        deferred->commitTerminalStatus(status);
        if (!status.ok()) {
            prefill_context.error_status = status;
        }
    }
    finishSlotOperation(request_id, deferred);
    return status;
}

}  // namespace rtp_llm
