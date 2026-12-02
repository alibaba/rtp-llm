#include "rtp_llm/cpp/model_rpc/PrefillServerCallerContext.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/model_rpc/RpcErrorCode.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.pb.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include "rtp_llm/cpp/utils/DeferredCompletionQueueDrainer.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "autil/Scope.h"
#include <chrono>
#include <thread>

namespace rtp_llm {

namespace {

constexpr int64_t kPrefillWaitBudgetMs  = 100;
constexpr int64_t kPrefillDrainBudgetMs = 100;

struct PrefillServerCallerAsyncStateDrainTraits {
    static std::shared_ptr<grpc::CompletionQueue>
    completionQueue(const std::shared_ptr<PrefillServerCallerAsyncState>& async_state) {
        return async_state ? async_state->completion_queue : nullptr;
    }

    static void markDrained(const std::shared_ptr<PrefillServerCallerAsyncState>& async_state) {
        if (async_state) {
            async_state->completion_queue_shutdown_drained_ = true;
            if (async_state->trace_guard) async_state->trace_guard->finish();
        }
    }
};

using PrefillServerCallerCqDrainer =
    DeferredCompletionQueueDrainer<PrefillServerCallerAsyncState, PrefillServerCallerAsyncStateDrainTraits>;

}  // namespace

PrefillServerCallerContext::PrefillServerCallerContext(const std::string& prefill_addr, const std::string& unique_key):
    prefill_addr_(prefill_addr), unique_key_(unique_key), drain_entry_(1), request_begin_time_us_(currentTimeUs()) {
    // Ensure a drain worker is available before posting any gRPC operations.
    (void)PrefillServerCallerCqDrainer::instance();
    async_state_                   = std::make_shared<PrefillServerCallerAsyncState>();
    async_state_->client_context   = std::make_shared<grpc::ClientContext>();
    async_state_->completion_queue = std::make_shared<grpc::CompletionQueue>();
}

PrefillServerCallerContext::~PrefillServerCallerContext() {
    try {
        std::unique_lock<std::shared_mutex> lock(state_mutex_);
        if (!rpc_started_ || !async_state_ || !async_state_->reader) {
            finished_ = true;
        }
    } catch (...) {
        // Continue to cancel any outstanding operation before draining.
    }
    try {
        cancel();
    } catch (...) {
        // Continue to wait and drain if cancellation setup failed.
    }
    try {
        wait();
    } catch (...) {
        // Completion queue shutdown still owns outstanding tags.
    }
    try {
        std::unique_lock<std::shared_mutex> lock(state_mutex_);
        if (async_state_ && async_state_->trace_status.ok()) {
            async_state_->trace_status = error_info_.hasError() ? grpcStatusFromErrorInfo(error_info_) :
                !finished_ ? grpc::Status(grpc::StatusCode::CANCELLED, "RPC owner released before completion") :
                             async_state_->status;
        }
    } catch (...) {
        // Telemetry must not interrupt CQ cleanup.
    }
    try {
        shutdownAndDrainCompletionQueue();
    } catch (...) {
        // Destruction must not propagate completion-queue or telemetry failures.
    }
}

void PrefillServerCallerContext::cancel() {
    bool need_cancel = false;
    auto async_state = async_state_;
    {
        std::unique_lock<std::shared_mutex> lock(state_mutex_);
        if (!finished_ && !cancel_requested_) {
            cancel_requested_ = true;
            need_cancel       = true;
        }
    }
    if (need_cancel && async_state && async_state->client_context) {
        async_state->client_context->TryCancel();
        RTP_LLM_LOG_DEBUG("PrefillServerCallerContext::cancel: cancelled grpc request, prefill_addr: %s",
                          prefill_addr_.c_str());
    }
}

void PrefillServerCallerContext::wait() {
    if (!waitWithTimeoutMs(kPrefillWaitBudgetMs)) {
        RTP_LLM_LOG_WARNING("[PD-DIAG] PrefillServerCallerContext::wait timed out, unique_key: %s, prefill_addr: %s, "
                            "budget_ms: %ld",
                            unique_key_.c_str(),
                            prefill_addr_.c_str(),
                            kPrefillWaitBudgetMs);
    }
}

void PrefillServerCallerContext::startPolling() {
    checkDone();
}

std::optional<PrefillMultimodalPromptPB> PrefillServerCallerContext::takeMultimodalPrompt() {
    std::unique_lock<std::shared_mutex> lock(state_mutex_);
    auto                                prompt = std::move(multimodal_prompt_);
    multimodal_prompt_.reset();
    return prompt;
}

void PrefillServerCallerContext::handleReadChunkLocked(const GenerateOutputsPB& response) {
    auto async_state = async_state_;
    if (response.has_error_info() && response.error_info().error_code() != ErrorCodePB::NONE_ERROR) {
        error_info_ = ErrorInfo(
            transRPCErrorCode(response.error_info().error_code()),
            response.error_info().error_message()
                + " [received_at location=PrefillServerCallerContext observer_role=DECODE operation=GenerateStreamCall peer="
                + prefill_addr_
                + " request_id=" + (async_state ? std::to_string(async_state->request.request_id()) : "unavailable")
                + " key=" + unique_key_
                + " wire_code=" + std::to_string(static_cast<int>(response.error_info().error_code())) + "]");
    } else if (response.has_prefill_multimodal_prompt()) {
        if (async_state->request.return_prefill_multimodal_prompt() && !multimodal_prompt_received_
            && !response_received_ && !response.has_flatten_output()
            && response.request_id() == async_state->request.request_id()) {
            multimodal_prompt_          = response.prefill_multimodal_prompt();
            multimodal_prompt_received_ = true;
            return;
        }
        error_info_ = {ErrorCode::MM_WRONG_FORMAT_ERROR, "unexpected Prefill multimodal prompt frame"};
    } else if (async_state->request.return_prefill_multimodal_prompt() && !multimodal_prompt_received_) {
        error_info_ = {ErrorCode::MM_WRONG_FORMAT_ERROR, "Prefill output preceded the multimodal prompt"};
    } else {
        response_received_ = true;
        return;
    }
    first_error_.record(error_info_);
    async_state->status = grpc::Status(grpc::StatusCode::INTERNAL, error_info_.ToString());
    cancel_requested_   = true;
    if (async_state->client_context) {
        async_state->client_context->TryCancel();
    }
    if (!finish_started_ && async_state->reader) {
        async_state->reader->Finish(&async_state->status, reinterpret_cast<void*>(2));
        finish_started_ = true;
    }
    RTP_LLM_LOG_WARNING(
        "Prefill response error, unique_key: %s, error: %s", unique_key_.c_str(), error_info_.ToString().c_str());
}

void PrefillServerCallerContext::checkDone() {
    autil::ScopeGuard finish_trace([this] {
        try {
            std::unique_lock<std::shared_mutex> lock(state_mutex_);
            if (finished_ && async_state_ && async_state_->trace_guard) {
                if (async_state_->trace_status.ok()) {
                    async_state_->trace_status = error_info_.hasError() ? grpcStatusFromErrorInfo(error_info_) :
                        cancel_requested_ && async_state_->status.ok() ?
                            grpc::Status(grpc::StatusCode::CANCELLED, "prefill request cancelled") :
                            async_state_->status;
                }
                async_state_->trace_guard->finish();
            }
        } catch (...) {
            // Observability does not change polling or terminal outcomes.
        }
    });
    std::shared_ptr<PrefillServerCallerAsyncState> async_state;
    {
        std::unique_lock<std::shared_mutex> lock(state_mutex_);
        async_state = async_state_;
        if (finished_) {
            return;
        }

        if (!rpc_started_ || !async_state || !async_state->reader) {
            finished_ = true;
            return;
        }

        if (!async_state->completion_queue) {
            RTP_LLM_LOG_WARNING("PrefillServerCallerContext::checkDone: completion_queue is null");
            finished_  = true;
            error_info_ = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "completion_queue is null");
            first_error_.record(error_info_);
            return;
        }
    }

    std::unique_lock<std::mutex> poll_lock(completion_queue_poll_mutex_, std::try_to_lock);
    if (!poll_lock.owns_lock()) {
        return;
    }

    void* got_tag = nullptr;
    bool  ok      = false;

    auto once_deadline = std::chrono::system_clock::now() + std::chrono::milliseconds(1);
    auto next_status   = async_state->completion_queue->AsyncNext(&got_tag, &ok, once_deadline);
    if (next_status == grpc::CompletionQueue::NextStatus::TIMEOUT) {
        // not finish yet
        return;
    }

    std::unique_lock<std::shared_mutex> lock(state_mutex_);
    if (finished_) {
        return;
    }

    if (next_status == grpc::CompletionQueue::NextStatus::SHUTDOWN) {
        finished_ = true;
        if (!finish_started_ && !cancel_requested_) {
            async_state->status = grpc::Status(grpc::StatusCode::CANCELLED, "completion queue shutdown");
        }
        return;
    }

    if (got_tag == reinterpret_cast<void*>(0)) {
        if (!ok) {
            if (!finish_started_ && async_state->reader) {
                async_state->reader->Finish(&async_state->status, reinterpret_cast<void*>(2));
                finish_started_ = true;
            }
            return;
        }
        if (async_state->reader) {
            async_state->read_response.Clear();
            async_state->reader->Read(&async_state->read_response, reinterpret_cast<void*>(1));
        }
        return;
    }

    if (got_tag == reinterpret_cast<void*>(1)) {
        if (ok) {
            handleReadChunkLocked(async_state->read_response);
            if (!finished_ && !finish_started_ && async_state->reader) {
                async_state->read_response.Clear();
                async_state->reader->Read(&async_state->read_response, reinterpret_cast<void*>(1));
            }
            return;
        }

        if (!finish_started_ && async_state->reader) {
            async_state->reader->Finish(&async_state->status, reinterpret_cast<void*>(2));
            finish_started_ = true;
        }
        return;
    }

    if (got_tag == reinterpret_cast<void*>(2)) {
        finished_ = true;
        if (!ok && async_state->status.ok()) {
            async_state->status = grpc::Status(grpc::StatusCode::INTERNAL, "prefill stream finish event failed");
        }
        if (error_info_.hasError()) {
            return;
        }
        if (async_state->status.ok() && !response_received_ && !cancel_requested_) {
            error_info_ = ErrorInfo(ErrorCode::P2P_CONNECTOR_CALL_PREFILL_FAILED,
                                    "Prefill GenerateStreamCall completed without output peer=" + prefill_addr_
                                        + " key=" + unique_key_);
            first_error_.record(error_info_);
        }
        if (cancel_requested_ && async_state->status.ok()) {
            async_state->status = grpc::Status(grpc::StatusCode::CANCELLED, "prefill request cancelled");
        }
        if (!async_state->status.ok()) {
            error_info_ = errorInfoFromGrpcStatus(
                async_state->status,
                "location=PrefillServerCallerContext observer_role=DECODE operation=GenerateStreamCall peer="
                    + prefill_addr_ + " request_id=" + std::to_string(async_state_->request.request_id())
                    + " key=" + unique_key_);
            first_error_.record(error_info_);
        }
        if (!async_state->status.ok()) {
            RTP_LLM_LOG_WARNING(
                "PrefillServerCallerContext::checkDone: prefill rpc failed, unique_key: %s, prefill_addr: %s, grpc_status: %d(%s)",
                unique_key_.c_str(),
                prefill_addr_.c_str(),
                async_state->status.error_code(),
                async_state->status.error_message().c_str());
        }
        return;
    }

    if (!ok) {
        finished_ = true;
        RTP_LLM_LOG_WARNING("PrefillServerCallerContext::checkDone: async next failed, unique_key: %s",
                            unique_key_.c_str());
        async_state->status =
            grpc::Status(grpc::StatusCode::INTERNAL, "async get next event from grpc completion queue failed");
        return;
    }

    finished_ = true;
    async_state->status = grpc::Status(grpc::StatusCode::INTERNAL, "unexpected grpc completion tag");
}

bool PrefillServerCallerContext::waitWithTimeoutMs(int64_t timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (done()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return done();
}

void PrefillServerCallerContext::shutdownAndDrainCompletionQueue() {
    std::unique_lock<std::mutex> poll_lock(completion_queue_poll_mutex_);
    auto async_state = async_state_;
    if (!async_state || !async_state->completion_queue || async_state->completion_queue_shutdown_drained_) {
        return;
    }
    // The owner has cancelled the call. Drain only operations already posted:
    // Finish retrieves the final status and may not overlap a pending Read.
    async_state->completion_queue->Shutdown();

    void*      drain_tag = nullptr;
    bool       drain_ok  = false;
    const auto deadline  = std::chrono::system_clock::now() + std::chrono::milliseconds(kPrefillDrainBudgetMs);
    while (true) {
        auto next_status = async_state->completion_queue->AsyncNext(&drain_tag, &drain_ok, deadline);
        if (next_status == grpc::CompletionQueue::NextStatus::SHUTDOWN) {
            async_state->completion_queue_shutdown_drained_ = true;
            return;
        }
        if (next_status == grpc::CompletionQueue::NextStatus::TIMEOUT) {
            RTP_LLM_LOG_WARNING("[PD-DIAG] PrefillServerCallerContext deferred CQ drain, unique_key: %s, "
                                "prefill_addr: %s, budget_ms: %ld",
                                unique_key_.c_str(),
                                prefill_addr_.c_str(),
                                kPrefillDrainBudgetMs);
            async_state->completion_queue_shutdown_drained_ = true;
            drain_entry_.front()                            = std::move(async_state_);
            PrefillServerCallerCqDrainer::instance().enqueue(drain_entry_);
            return;
        }
    }
}

}  // namespace rtp_llm
