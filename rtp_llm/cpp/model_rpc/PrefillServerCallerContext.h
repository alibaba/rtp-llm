#pragma once

#include <list>

#include "grpc++/grpc++.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include "rtp_llm/cpp/model_rpc/RpcErrorCode.h"
#include "rtp_llm/cpp/telemetry/RpcTraceHelper.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.grpc.pb.h"
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>

namespace rtp_llm {

class PrefillServerCaller;

struct PrefillServerCallerAsyncState {
    std::shared_ptr<grpc::ClientContext>                        client_context;
    std::shared_ptr<grpc::CompletionQueue>                      completion_queue;
    std::shared_ptr<RpcService::Stub>                           stub;
    std::unique_ptr<grpc::ClientAsyncReader<GenerateOutputsPB>> reader;
    GenerateInputPB                                             request;
    GenerateOutputsPB                                           read_response;
    grpc::Status                                                status;
    grpc::Status                                                trace_status;
    // Travels with the CQ state when shutdown must be drained asynchronously.
    std::unique_ptr<telemetry::GrpcStatusSpanGuard>               trace_guard;
    bool                                                        completion_queue_shutdown_drained_{false};
};

class PrefillServerCallerContext {
public:
    ~PrefillServerCallerContext();

    // Constructor (only friends can create instances)
    PrefillServerCallerContext(const std::string& prefill_addr, const std::string& unique_key);

    // Non-blocking check if Prefill is complete
    void checkDone();

    // Kick off an initial CQ poll without creating a per-request background thread.
    void startPolling();

    std::optional<PrefillMultimodalPromptPB> takeMultimodalPrompt();

    // Check if complete
    bool done() {
        checkDone();
        std::shared_lock<std::shared_mutex> lock(state_mutex_);
        return finished_;
    }

    // Check if successful
    bool success() {
        checkDone();
        std::shared_lock<std::shared_mutex> lock(state_mutex_);
        return finished_ && async_state_ && async_state_->status.ok() && response_received_;
    }

    bool failed() {
        checkDone();
        std::shared_lock<std::shared_mutex> lock(state_mutex_);
        return error_info_.hasError()
               || (finished_ && async_state_ && !async_state_->status.ok()
                   && async_state_->status.error_code() != grpc::StatusCode::CANCELLED);
    }

    FirstError::Snapshot firstError() {
        first_error_.record(errorInfo());
        return first_error_.snapshot();
    }

    ErrorInfo errorInfo() {
        checkDone();
        std::unique_lock<std::shared_mutex> lock(state_mutex_);
        if (error_info_.ok() && finished_ && async_state_ && !async_state_->status.ok()) {
            error_info_ = errorInfoFromGrpcStatus(
                async_state_->status,
                "location=PrefillServerCallerContext observer_role=DECODE operation=GenerateStreamCall peer="
                    + prefill_addr_ + " request_id=" + std::to_string(async_state_->request.request_id())
                    + " key=" + unique_key_);
            first_error_.record(error_info_);
        }
        return error_info_;
    }

    // Cancel the ongoing RPC call
    void cancel();

    // Wait until the async RPC reaches a terminal state.
    void wait();

private:
    friend class PrefillServerCaller;
    void handleReadChunkLocked(const GenerateOutputsPB& response);
    bool waitWithTimeoutMs(int64_t timeout_ms);
    void shutdownAndDrainCompletionQueue();

    // Metadata
    std::string prefill_addr_;
    std::string unique_key_;

    // gRPC infrastructure
    std::shared_ptr<PrefillServerCallerAsyncState> async_state_;
    // Allocate the handoff node before starting the RPC so teardown can splice it.
    std::list<std::shared_ptr<PrefillServerCallerAsyncState>> drain_entry_;

    // Request/Response
    ErrorInfo         error_info_;
    FirstError        first_error_;
    std::optional<PrefillMultimodalPromptPB> multimodal_prompt_;
    bool                                     multimodal_prompt_received_ = false;

    // State
    bool              finished_          = false;
    bool              response_received_ = false;
    bool              finish_started_    = false;
    bool              rpc_started_       = false;
    bool              cancel_requested_      = false;

    mutable std::shared_mutex state_mutex_;
    std::mutex                completion_queue_poll_mutex_;
    int64_t                   request_begin_time_us_;
};

}  // namespace rtp_llm
