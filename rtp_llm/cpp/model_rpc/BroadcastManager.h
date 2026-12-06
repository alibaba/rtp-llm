#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "rtp_llm/cpp/model_rpc/RPCPool.h"
#include "rtp_llm/cpp/model_rpc/RpcErrorCode.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {

enum class BroadcastDispatchState {
    NOT_SUBMITTED,
    POSSIBLY_SUBMITTED,
    SUBMITTED
};

inline bool isGrpcConnectFailure(const grpc::Status& status) {
    if (status.error_code() != grpc::StatusCode::UNAVAILABLE) {
        return false;
    }
    auto message = status.error_message();
    std::transform(message.begin(), message.end(), message.begin(), [](unsigned char c) { return std::tolower(c); });
    return message.find("connect failed") != std::string::npos
           || message.find("failed to connect to all addresses") != std::string::npos
           || message.find("failed to connect to remote host") != std::string::npos;
}

template<typename RequestPB, typename ResponsePB>
class BroadcastResult {
public:
    using DoneCallback = std::function<void()>;

    struct WorkerRpcContext {
        std::shared_ptr<RpcService::Stub>    stub;
        std::shared_ptr<grpc::ClientContext> client_context;
        RequestPB                            request;
        ResponsePB                           response;
        grpc::Status                         status;
        std::string                          server_addr;
        int                                  timeout_ms{0};
    };

    struct RankSnapshot {
        size_t                    rank{0};
        std::string               server_address;
        BroadcastDispatchState    dispatch_state{BroadcastDispatchState::NOT_SUBMITTED};
        std::string               dispatch_error;
        bool                      cq_received{false};
        bool                      cq_ok{false};
        std::optional<int>        grpc_code;
        std::string               grpc_message;
        std::optional<ResponsePB> response;
    };

public:
    explicit BroadcastResult(const std::vector<std::shared_ptr<WorkerRpcContext>>& worker_rpc_contexts,
                             std::optional<int64_t>                                request_id = std::nullopt,
                             std::string                                           direction  = "unknown",
                             std::function<void(const std::string&)>               connect_failure_reporter = {}):
        worker_contexts_(worker_rpc_contexts),
        finished_(worker_rpc_contexts.size(), false),
        rpc_succeeded_(worker_rpc_contexts.size(), false),
        dispatch_states_(worker_rpc_contexts.size(), BroadcastDispatchState::NOT_SUBMITTED),
        dispatch_errors_(worker_rpc_contexts.size()),
        cq_received_(worker_rpc_contexts.size(), false),
        cq_ok_(worker_rpc_contexts.size(), false),
        completion_times_us_(worker_rpc_contexts.size(), 0),
        completion_wall_times_us_(worker_rpc_contexts.size(), 0),
        direction_(std::move(direction)),
        rpc_tag_("request_id=" + (request_id ? std::to_string(*request_id) : "none") + " direction=" + direction_),
        connect_failure_reporter_(std::move(connect_failure_reporter)) {}
    ~BroadcastResult() = default;

public:
    bool done() const {
        return already_done_.load(std::memory_order_acquire);
    }

    bool waitDone(int timeout_ms, bool fatal_on_error = true) {
        std::unique_lock<std::mutex> lock(wait_done_mutex_);
        const auto                   completed = [this] { return already_done_.load(std::memory_order_acquire); };
        if (timeout_ms > 0) {
            if (!wait_done_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), completed)) {
                return false;
            }
        } else {
            wait_done_cv_.wait(lock, completed);
        }
        const std::string fatal_error = fatal_on_error && fatal_failure_seen_ ? failureSummaryNoLock() : std::string{};
        lock.unlock();
        if (!fatal_error.empty()) {
            RTP_LLM_FAIL("%s", errorForLog(fatal_error).c_str());
        }
        return true;
    }

    void waitDone() {
        (void)waitDone(/*timeout_ms=*/0);
    }

    bool success() const {
        return all_request_success_.load(std::memory_order_acquire);
    }

    bool rpcSucceeded(size_t rank) const {
        std::lock_guard<std::mutex> lock(wait_done_mutex_);
        return rank < rpc_succeeded_.size() && rpc_succeeded_[rank];
    }

    std::optional<ResponsePB> responseIfSucceeded(size_t index, std::chrono::steady_clock::time_point deadline) const {
        const auto deadline_us = std::chrono::duration_cast<std::chrono::microseconds>(deadline.time_since_epoch()).count();
        std::lock_guard<std::mutex> lock(wait_done_mutex_);
        if (index >= rpc_succeeded_.size() || !rpc_succeeded_[index] || completion_times_us_[index] > deadline_us)
            return std::nullopt;
        return worker_contexts_[index]->response;
    }

    bool deadlineExceeded() const {
        std::lock_guard<std::mutex> lock(wait_done_mutex_);
        for (size_t rank = 0; rank < worker_contexts_.size(); ++rank) {
            // Read status only after its CQ event has published the result.
            if (cq_received_[rank] && cq_ok_[rank] && worker_contexts_[rank]
                && worker_contexts_[rank]->status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED) {
                return true;
            }
        }
        return false;
    }

    std::string failureSummary() const {
        std::lock_guard<std::mutex> lock(wait_done_mutex_);
        return failureSummaryNoLock();
    }

    grpc::StatusCode rpcStatusCode(size_t rank) const {
        std::lock_guard<std::mutex> lock(wait_done_mutex_);
        return done() && rank < worker_contexts_.size() && worker_contexts_[rank] ?
                   worker_contexts_[rank]->status.error_code() :
                   grpc::StatusCode::UNKNOWN;
    }

    void onDone(DoneCallback callback) {
        if (!callback) {
            return;
        }
        bool run_now = false;
        {
            std::lock_guard<std::mutex> lock(wait_done_mutex_);
            if (already_done_.load(std::memory_order_acquire)) {
                run_now = true;
            } else {
                callbacks_.push_back(std::move(callback));
            }
        }
        if (run_now) {
            invokeCallback(callback, "late completion");
        }
    }

    FirstError::Snapshot firstError() const {
        return first_error_.snapshot();
    }

    void setProgressCallback(DoneCallback callback) {
        // Allocate/capture at registration. Completion only copies shared ownership.
        auto progress = callback ? std::make_shared<DoneCallback>(std::move(callback)) : nullptr;
        {
            std::lock_guard<std::mutex> lock(wait_done_mutex_);
            progress_callback_ = progress;
        }
        if (progress) {
            invokeCallback(*progress, "progress registration");
        }
    }

    std::vector<ResponsePB> responses() const {
        std::unique_lock<std::mutex> lock(wait_done_mutex_);
        // gRPC may still be writing response buffers before Finish.
        if (!already_done_.load(std::memory_order_acquire)) {
            return {};
        }
        std::vector<ResponsePB> responses;
        responses.reserve(worker_contexts_.size());
        for (size_t rank = 0; rank < worker_contexts_.size(); ++rank) {
            // A locally failed dispatch is not a CQ event. gRPC may still be
            // writing its response, including after aggregate completion.
            if (cq_received_[rank]) {
                responses.push_back(worker_contexts_[rank]->response);
            } else {
                responses.emplace_back();
            }
        }
        return responses;
    }

    template<typename Visitor>
    void visitCompletedWorkers(const Visitor& visitor) const {
        if (!done()) {
            return;
        }
        for (const auto& worker : worker_contexts_) {
            visitor(*worker);
        }
    }

    std::vector<RankSnapshot> rankSnapshots() const {
        std::lock_guard<std::mutex> lock(wait_done_mutex_);
        std::vector<RankSnapshot>   snapshots;
        snapshots.reserve(worker_contexts_.size());
        for (size_t rank = 0; rank < worker_contexts_.size(); ++rank) {
            RankSnapshot snapshot;
            snapshot.rank           = rank;
            snapshot.server_address = worker_contexts_[rank]->server_addr;
            snapshot.dispatch_state = dispatch_states_[rank];
            snapshot.dispatch_error = dispatch_errors_[rank];
            snapshot.cq_received    = cq_received_[rank];
            snapshot.cq_ok          = cq_ok_[rank];
            // A CQ event ends gRPC's writes. An unsuccessful CQ event does not
            // provide a valid RPC status or application response.
            if (snapshot.cq_received && snapshot.cq_ok) {
                snapshot.grpc_code    = worker_contexts_[rank]->status.error_code();
                snapshot.grpc_message = worker_contexts_[rank]->status.error_message();
                snapshot.response     = worker_contexts_[rank]->response;
            }
            snapshots.push_back(std::move(snapshot));
        }
        return snapshots;
    }

    void markDispatchStarted(size_t rank) {
        std::lock_guard<std::mutex> lock(wait_done_mutex_);
        dispatch_states_.at(rank) = BroadcastDispatchState::POSSIBLY_SUBMITTED;
        logTransferRpcEvent("rpc_dispatch_begin", rank);
    }

    void markSubmitted(size_t rank) {
        std::lock_guard<std::mutex> lock(wait_done_mutex_);
        dispatch_states_.at(rank) = BroadcastDispatchState::SUBMITTED;
        logTransferRpcEvent("rpc_submitted", rank);
    }

    // Coordinator-local monotonic timestamps; no cross-host clock subtraction.
    std::vector<int64_t> completionTimesUs() const {
        std::lock_guard<std::mutex> lock(wait_done_mutex_);
        return completion_times_us_;
    }

    std::vector<int64_t> completionWallTimesUs() const {
        std::lock_guard<std::mutex> lock(wait_done_mutex_);
        return completion_wall_times_us_;
    }

    bool rpcSuccess() const {
        std::lock_guard<std::mutex> lock(wait_done_mutex_);
        return already_done_.load(std::memory_order_acquire)
               && std::all_of(rpc_succeeded_.begin(), rpc_succeeded_.end(), [](bool ok) { return ok; });
    }

    void finishRank(size_t rank, bool cq_event_ok) {
        completeRank(rank, /*cq_received=*/true, cq_event_ok, nullptr);
    }

    void finishDispatchFailure(size_t rank, const char* error) {
        completeRank(rank, /*cq_received=*/false, /*cq_event_ok=*/false, error);
    }

private:
    // Peer-supplied text is untrusted. Format only the log copy, leaving RPC status intact.
    static std::string errorForLog(std::string_view message) {
        constexpr size_t           max_size = 4096;
        constexpr std::string_view redacted = "<redacted>";
        std::string                text(message.substr(0, max_size));
        for (std::string_view prefix : {"OSS_ACCESS_ID=", "OSS_ACCESS_KEY=", "Bearer ", "bearer ", "sk-"}) {
            size_t pos = 0;
            while ((pos = text.find(prefix, pos)) != std::string::npos) {
                const size_t begin = pos + prefix.size();
                const size_t end   = text.find_first_of("& \t\r\n\"'\\,;}", begin);
                text.replace(begin, end == std::string::npos ? end : end - begin, redacted);
                pos = begin + redacted.size();
            }
        }
        if (text.size() > max_size) {
            text.resize(max_size);
        }
        for (char& c : text) {
            if (static_cast<unsigned char>(c) < 32 || c == 127) {
                c = ' ';
            }
        }
        return text;
    }

    // Called under wait_done_mutex_. Only local-cache transfer RPCs are logged;
    // completion-query polling must not generate one line per poll. These are
    // client observations, not proof that the worker admitted or finished I/O.
    void logTransferRpcEvent(const char* event,
                             size_t      rank,
                             bool        cq_received    = false,
                             bool        cq_ok          = false,
                             const char* dispatch_error = nullptr) const noexcept {
        if constexpr (std::is_same_v<RequestPB, FunctionRequestPB>) {
            try {
                if (rank >= worker_contexts_.size() || !worker_contexts_[rank]
                    || !worker_contexts_[rank]->request.has_mem_request()
                    || !Logger::getEngineLogger().isLevelEnabled(alog::LOG_LEVEL_INFO)) {
                    return;
                }
                const auto& ctx         = worker_contexts_[rank];
                const auto& request     = ctx->request.mem_request();
                const auto  observed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                             std::chrono::steady_clock::now().time_since_epoch())
                                             .count();
                const auto deadline_us = ctx->client_context ? std::chrono::duration_cast<std::chrono::microseconds>(
                                                                   ctx->client_context->deadline().time_since_epoch())
                                                                   .count() :
                                                               0;
                // Do not read gRPC-owned status until a successful CQ event.
                const bool  have_status = cq_received && cq_ok;
                const int   grpc_code   = have_status ? static_cast<int>(ctx->status.error_code()) : -1;
                std::string grpc_message;
                std::string failure_details;
                if (have_status && !ctx->status.ok()) {
                    grpc_message    = errorForLog(ctx->status.error_message());
                    failure_details = " " + rpc_tag_;
                    if (ctx->client_context) {
                        const auto debug = ctx->client_context->debug_error_string();
                        if (!debug.empty()) {
                            failure_details += " grpc_debug=[" + errorForLog(debug) + "]";
                        }
                    }
                }
                RTP_LLM_LOG_INFO(
                    "transfer_lifecycle event=%s trace=%llu request=%lld rank=%zu addr=%s "
                    "mono_us=%lld deadline_wall_us=%lld cq_received=%d cq_ok=%d grpc_code=%d "
                    "grpc_message=\"%s\" dispatch_error=\"%s\"%s",
                    event,
                    static_cast<unsigned long long>(request.transfer_trace_id()),
                    static_cast<long long>(request.has_transfer_request_id() ? request.transfer_request_id() : -1),
                    rank,
                    ctx->server_addr.c_str(),
                    static_cast<long long>(observed_us),
                    static_cast<long long>(deadline_us),
                    cq_received,
                    cq_ok,
                    grpc_code,
                    grpc_message.c_str(),
                    dispatch_error ? errorForLog(dispatch_error).c_str() : "",
                    failure_details.c_str());
            } catch (...) {
                // Diagnostics cannot change RPC dispatch or completion.
            }
        }
    }

    void completeRank(size_t rank, bool cq_received, bool cq_event_ok, const char* dispatch_error) {
        std::vector<DoneCallback>     callbacks;
        std::shared_ptr<DoneCallback> progress;
        bool                          report_connect_failure = false;
        {
            std::lock_guard<std::mutex> lock(wait_done_mutex_);
            if (rank < worker_contexts_.size() && cq_received && !cq_received_[rank]) {
                cq_received_[rank]     = true;
                cq_ok_[rank]           = cq_event_ok;
                dispatch_states_[rank] = BroadcastDispatchState::SUBMITTED;
                // Log even a late CQ event after aggregate dispatch failure.
                logTransferRpcEvent("rpc_cq_received", rank, true, cq_event_ok);
            }
            if (rank < worker_contexts_.size() && !cq_received && dispatch_error) {
                logTransferRpcEvent("rpc_dispatch_failed", rank, false, false, dispatch_error);
                try {
                    dispatch_errors_[rank] = dispatch_error;
                } catch (...) {
                    // The failure flags below do not depend on this string.
                }
            }
            if (already_done_.load(std::memory_order_relaxed)) {
                return;
            }
            if (rank >= worker_contexts_.size()) {
                fatal_failure_seen_ = true;
                try {
                    fatal_error_ =
                        "broadcast rpc cq tag rank out of range: rank=" + std::to_string(rank) + " " + rpc_tag_;
                } catch (...) {
                    // Failure flags, not diagnostics, decide terminal settlement.
                }
                finishLocked(callbacks);
            } else if (finished_[rank]) {
                return;
            } else {
                finished_[rank]            = true;
                completion_times_us_[rank] = std::chrono::duration_cast<std::chrono::microseconds>(
                                                 std::chrono::steady_clock::now().time_since_epoch())
                                                 .count();
                completion_wall_times_us_[rank] = std::chrono::duration_cast<std::chrono::microseconds>(
                                                      std::chrono::system_clock::now().time_since_epoch())
                                                      .count();
                ++finished_count_;
                const auto& ctx      = worker_contexts_[rank];
                rpc_succeeded_[rank] = cq_received && cq_event_ok && ctx && ctx->status.ok();
                fatal_failure_seen_  = fatal_failure_seen_ || !cq_event_ok;
                if (cq_received && cq_event_ok && ctx && !ctx->status.ok()) {
                    grpc_status_failure_seen_ = true;
                }
                ErrorInfo error;
                if (!cq_received || !cq_event_ok || !ctx) {
                    error.setErrorCode(ErrorCode::RPC_FINISH_FAILED);
                } else if (!ctx->status.ok()) {
                    error.setErrorCode(ErrorCode::UNKNOWN_ERROR);
                } else if constexpr (std::is_same_v<RequestPB, FunctionRequestPB>
                                     && std::is_same_v<ResponsePB, FunctionResponsePB>) {
                    if (ctx->request.has_p2p_request() || ctx->response.has_p2p_response()) {
                        if (!ctx->response.has_p2p_response()) {
                            error.setErrorCode(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED);
                        } else if (ctx->response.p2p_response().error_code() != ErrorCodePB::NONE_ERROR) {
                            error.setErrorCode(ErrorCode::UNKNOWN_ERROR);
                        }
                    }
                } else if constexpr (std::is_same_v<RequestPB, P2PConnectorStartWriteBackRequestPB>
                                     && std::is_same_v<ResponsePB, P2PConnectorStartWriteBackResponsePB>) {
                    if (ctx->response.error_code() != ErrorCodePB::NONE_ERROR) {
                        error = ErrorInfo(transRPCErrorCode(static_cast<ErrorCodePB>(ctx->response.error_code())),
                                          "StartWriteBack peer=" + ctx->server_addr + " key="
                                              + ctx->request.unique_key() + ": " + ctx->response.error_message());
                    }
                }
                grpc_status_failure_seen_ = grpc_status_failure_seen_ || !error.ok();
                const bool first_deadline = cq_received && cq_event_ok && ctx
                                            && ctx->status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED
                                            && !deadline_exceeded_.exchange(true, std::memory_order_acq_rel);
                fatal_failure_seen_ = fatal_failure_seen_ || first_deadline;
                // Diagnostic allocation must not strand an already submitted
                // broadcast. The flags above retain its failure semantics.
                try {
                    // These mappings may initialize allocating lookup tables.
                    // Publish a conservative failure above before attempting them.
                    if (cq_received && cq_event_ok && ctx && !ctx->status.ok()) {
                        error.setErrorCode(transGrpcStatusToErrorCode(ctx->status.error_code()));
                    } else if constexpr (std::is_same_v<RequestPB, FunctionRequestPB>
                                         && std::is_same_v<ResponsePB, FunctionResponsePB>) {
                        if (cq_received && cq_event_ok && ctx && ctx->status.ok() && ctx->response.has_p2p_response()) {
                            error.setErrorCode(transRPCErrorCode(ctx->response.p2p_response().error_code()));
                        }
                    }
                    if (!rpc_succeeded_[rank]) {
                        const auto summary =
                            rpc_tag_ + " target_rank=" + std::to_string(rank)
                            + " addr=" + (ctx ? ctx->server_addr : "<null>")
                            + (cq_received && cq_event_ok && ctx ?
                                   " grpc_code=" + std::to_string(ctx->status.error_code())
                                       + " error=" + ctx->status.error_message() :
                                   " error=" + (cq_received ? std::string("CQ event failed") : dispatch_errors_[rank]));
                        if (rpc_failure_summary_.empty()) {
                            rpc_failure_summary_ = summary;
                        }
                        report_connect_failure = cq_received && cq_event_ok && ctx && isGrpcConnectFailure(ctx->status);
                        if (report_connect_failure && connect_failure_summary_.empty()) {
                            connect_failure_summary_ = summary;
                        }
                    }
                    if (!cq_event_ok) {
                        // A deadline reported by any rank is the aggregate error.
                        // Do not let a later CQ failure replace its message while
                        // deadlineExceeded() continues to report true.
                        if (!deadline_exceeded_.load(std::memory_order_acquire) && fatal_error_.empty()) {
                            fatal_error_ = std::string(cq_received ? "broadcast rpc cq event failed, rank=" :
                                                                     "broadcast rpc dispatch failed, rank=")
                                           + std::to_string(rank) + " addr=" + (ctx ? ctx->server_addr : "<null>") + " "
                                           + rpc_tag_;
                        }
                    } else if (cq_received && ctx && ctx->status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED) {
                        if (first_deadline) {
                            fatal_error_ =
                                "broadcast rpc timeout, timeout_ms=" + std::to_string(ctx->timeout_ms)
                                + " rank=" + std::to_string(rank) + " err=" + std::to_string(ctx->status.error_code())
                                + "(" + ctx->status.error_message() + ") addr=" + ctx->server_addr + " " + rpc_tag_;
                        }
                    } else if (cq_received && ctx && !ctx->status.ok()) {
                        RTP_LLM_LOG_WARNING("broadcast rpc failed, rank=%zu err=%d(%s) addr=%s %s",
                                            rank,
                                            ctx->status.error_code(),
                                            errorForLog(ctx->status.error_message()).c_str(),
                                            ctx->server_addr.c_str(),
                                            rpc_tag_.c_str());
                        grpc_status_failure_seen_ = true;
                    }
                    std::string location =
                        "ExecuteFunction rank=" + std::to_string(rank) + " peer=" + (ctx ? ctx->server_addr : "<null>");
                    if constexpr (std::is_same_v<RequestPB, FunctionRequestPB>) {
                        if (ctx && ctx->request.has_p2p_request()) {
                            location += " request_id=" + std::to_string(ctx->request.p2p_request().request_id())
                                        + " key=" + ctx->request.p2p_request().unique_key() + " type="
                                        + std::to_string(static_cast<int>(ctx->request.p2p_request().type()));
                        }
                    }
                    if (cq_received && cq_event_ok && ctx && !ctx->status.ok()) {
                        error = errorInfoFromGrpcStatus(ctx->status, location);
                    } else if (!cq_received || !cq_event_ok || !ctx) {
                        const auto cause = !cq_received && !dispatch_errors_[rank].empty() ?
                                               dispatch_errors_[rank] :
                                               std::string("Finish event failed");
                        error            = ErrorInfo(ErrorCode::RPC_FINISH_FAILED, location + ": " + cause);
                    } else if constexpr (std::is_same_v<RequestPB, FunctionRequestPB>
                                         && std::is_same_v<ResponsePB, FunctionResponsePB>) {
                        if (ctx->request.has_p2p_request() || ctx->response.has_p2p_response()) {
                            if (!ctx->response.has_p2p_response()) {
                                error = ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED,
                                                  location + ": missing p2p_response");
                            } else if (ctx->response.p2p_response().error_code() != ErrorCodePB::NONE_ERROR) {
                                const auto& response = ctx->response.p2p_response();
                                error                = ErrorInfo(transRPCErrorCode(response.error_code()),
                                                  location + ": " + response.error_message());
                            }
                        }
                    }
                    if constexpr (std::is_same_v<RequestPB, FunctionRequestPB>) {
                        if (!error.ok() && cq_received && cq_event_ok && ctx && ctx->request.has_p2p_request()) {
                            RTP_LLM_LOG_WARNING("P2P ExecuteFunction failed, request_id=%ld unique_key=%s type=%d "
                                                "rank=%zu peer=%s grpc_code=%d error_code=%d error_name=%s error=%s",
                                                ctx->request.p2p_request().request_id(),
                                                ctx->request.p2p_request().unique_key().c_str(),
                                                static_cast<int>(ctx->request.p2p_request().type()),
                                                rank,
                                                ctx->server_addr.c_str(),
                                                static_cast<int>(ctx->status.error_code()),
                                                static_cast<int>(error.code()),
                                                ErrorCodeToString(error.code()).c_str(),
                                                errorForLog(error.ToString()).c_str());
                        }
                    }
                } catch (...) {
                    // Error strings are best effort; completion is mandatory.
                }
                first_error_.record(error);
                if (finished_count_ == static_cast<int>(worker_contexts_.size())) {
                    finishLocked(callbacks);
                }
            }
            progress = progress_callback_;
        }
        if (report_connect_failure && connect_failure_reporter_) {
            try {
                connect_failure_reporter_(direction_);
            } catch (...) {
                try {
                    RTP_LLM_LOG_WARNING("connect failure reporter threw: %s", rpc_tag_.c_str());
                } catch (...) {}
            }
        }
        wait_done_cv_.notify_all();
        if (progress) {
            invokeCallback(*progress, "progress");
        }
        for (const auto& callback : callbacks) {
            invokeCallback(callback, "completion");
        }
    }

private:
    friend class BroadcastManager;

    static void invokeCallback(const DoneCallback& callback, const char* phase) noexcept {
        if (!callback) {
            return;
        }
        try {
            callback();
        } catch (const std::exception& error) {
            try {
                RTP_LLM_LOG_ERROR("BroadcastResult %s callback failed: %s", phase, error.what());
            } catch (...) {}
        } catch (...) {
            try {
                RTP_LLM_LOG_ERROR("BroadcastResult %s callback failed with unknown exception", phase);
            } catch (...) {}
        }
    }

    std::string failureSummaryNoLock() const {
        const auto& rpc_error = connect_failure_summary_.empty() ? rpc_failure_summary_ : connect_failure_summary_;
        if (fatal_error_.empty() && rpc_error.empty() && fatal_failure_seen_) {
            return "broadcast RPC completion failed";
        }
        return fatal_error_.empty() ? rpc_error : fatal_error_ + (rpc_error.empty() ? "" : "; " + rpc_error);
    }

    void finishLocked(std::vector<DoneCallback>& callbacks) {
        finished_count_ = static_cast<int>(worker_contexts_.size());
        all_request_success_.store(!fatal_failure_seen_ && !grpc_status_failure_seen_, std::memory_order_release);
        already_done_.store(true, std::memory_order_release);
        callbacks.swap(callbacks_);
    }

    std::vector<std::shared_ptr<WorkerRpcContext>> worker_contexts_;
    std::vector<bool>                              finished_;
    std::vector<bool>                              rpc_succeeded_;
    std::vector<BroadcastDispatchState>            dispatch_states_;
    std::vector<std::string>                       dispatch_errors_;
    std::vector<bool>                              cq_received_;
    std::vector<bool>                              cq_ok_;
    std::vector<int64_t>                           completion_times_us_;
    std::vector<int64_t>                           completion_wall_times_us_;
    const std::string                              direction_;
    const std::string                              rpc_tag_;
    const std::function<void(const std::string&)>  connect_failure_reporter_;
    std::string                                    rpc_failure_summary_;
    std::string                                    connect_failure_summary_;
    int                                            finished_count_{0};
    std::atomic<bool>                              already_done_{false};
    std::atomic<bool>                              all_request_success_{false};
    std::atomic<bool>                              deadline_exceeded_{false};
    bool                                           grpc_status_failure_seen_{false};
    bool                                           fatal_failure_seen_{false};
    std::string                                    fatal_error_;
    mutable std::mutex                             wait_done_mutex_;
    std::condition_variable                        wait_done_cv_;
    std::vector<DoneCallback>                      callbacks_;
    std::shared_ptr<DoneCallback>                  progress_callback_;
    FirstError                                     first_error_;
};

class BroadcastManager {
public:
    explicit BroadcastManager(const std::vector<std::string>&         worker_addrs,
                              std::function<void(const std::string&)> connect_failure_reporter = {}):
        worker_addrs_(worker_addrs), connect_failure_reporter_(std::move(connect_failure_reporter)) {}
    ~BroadcastManager() {
        if (completion_queue_) {
            completion_queue_->Shutdown();
        }
        if (completion_thread_.joinable()) {
            completion_thread_.join();
        }
        rpc_pool_.reset();
    }

public:
    bool init() {
        if (worker_addrs_.empty()) {
            RTP_LLM_LOG_WARNING("init failed, worker_addrs is empty");
            return false;
        }

        rpc_pool_          = std::make_shared<RPCPool>();
        completion_queue_  = std::make_unique<grpc::CompletionQueue>();
        completion_thread_ = std::thread([this] { pollCompletions(); });
        return true;
    }

    enum class DispatchFailurePolicy {
        kThrow,
        kContinue,
        kStop
    };

    template<typename RequestPB, typename ResponsePB, typename RpcCall>
    std::shared_ptr<BroadcastResult<RequestPB, ResponsePB>>
    broadcast(const std::vector<RequestPB>&                  requests,
              int                                            timeout_ms,
              const RpcCall&                                 rpc_call,
              const std::function<grpc::Status(RequestPB&)>& before_dispatch,
              DispatchFailurePolicy                          failure_policy = DispatchFailurePolicy::kThrow,
              std::optional<int64_t>                         request_id     = std::nullopt,
              std::string                                    direction      = "unknown") const {
        if (requests.size() != worker_addrs_.size()) {
            return nullptr;
        }
        return broadcastImpl<RequestPB, ResponsePB>(
            [&requests](size_t rank) -> const RequestPB& { return requests.at(rank); },
            timeout_ms,
            rpc_call,
            request_id,
            std::move(direction),
            failure_policy == DispatchFailurePolicy::kThrow,
            before_dispatch,
            failure_policy);
    }

    template<typename RequestPB, typename ResponsePB, typename RpcCall>
    std::shared_ptr<BroadcastResult<RequestPB, ResponsePB>> broadcast(const std::vector<RequestPB>& requests,
                                                                      int                           timeout_ms,
                                                                      const RpcCall&                rpc_call,
                                                                      std::optional<int64_t> request_id = std::nullopt,
                                                                      std::string            direction  = "unknown",
                                                                      bool fatal_on_error               = true) const {
        const auto worker_size = worker_addrs_.size();
        if (requests.size() != worker_size) {
            RTP_LLM_LOG_WARNING(
                "broadcast failed, requests size mismatch, req: %zu, worker size: %zu", requests.size(), worker_size);
            return nullptr;
        }
        return broadcastImpl<RequestPB, ResponsePB>(
            [&requests](size_t rank) -> const RequestPB& { return requests.at(rank); },
            timeout_ms,
            rpc_call,
            request_id,
            std::move(direction),
            fatal_on_error);
    }

    // All ranks receive the same payload. Each RPC context still owns its copy
    // until its CQ event; callers need not build a temporary vector of copies.
    template<typename RequestPB, typename ResponsePB, typename RpcCall>
    std::shared_ptr<BroadcastResult<RequestPB, ResponsePB>> broadcast(const RequestPB&       request,
                                                                      int                    timeout_ms,
                                                                      const RpcCall&         rpc_call,
                                                                      std::optional<int64_t> request_id = std::nullopt,
                                                                      std::string            direction  = "unknown",
                                                                      bool fatal_on_error               = true) const {
        return broadcastImpl<RequestPB, ResponsePB>([&request](size_t) -> const RequestPB& { return request; },
                                                    timeout_ms,
                                                    rpc_call,
                                                    request_id,
                                                    std::move(direction),
                                                    fatal_on_error);
    }

    template<typename RequestPB, typename ResponsePB, typename RpcCall>
    std::shared_ptr<BroadcastResult<RequestPB, ResponsePB>> broadcastToRanks(
        const std::vector<size_t>& ranks, const RequestPB& request, int timeout_ms, const RpcCall& rpc_call,
        std::optional<int64_t> request_id, std::string direction) const {
        if (ranks.empty() || std::any_of(ranks.begin(), ranks.end(), [this](size_t rank) { return rank >= workerNum(); }))
            return nullptr;
        return broadcastImpl<RequestPB, ResponsePB>([&request](size_t) -> const RequestPB& { return request; },
                                                    timeout_ms, rpc_call, request_id, std::move(direction), false, {}, DispatchFailurePolicy::kContinue, &ranks);
    }

private:
    template<typename RequestPB, typename ResponsePB, typename RequestAt, typename RpcCall>
    std::shared_ptr<BroadcastResult<RequestPB, ResponsePB>>
    broadcastImpl(const RequestAt&                               request_at,
                  int                                            timeout_ms,
                  const RpcCall&                                 rpc_call,
                  std::optional<int64_t>                         request_id,
                  std::string                                    direction,
                  bool                                           fatal_on_error,
                  const std::function<grpc::Status(RequestPB&)>& before_dispatch = {},
                  DispatchFailurePolicy                          failure_policy  = DispatchFailurePolicy::kStop,
                  const std::vector<size_t>* ranks = nullptr) const {
        const auto rpc_tag =
            "request_id=" + (request_id ? std::to_string(*request_id) : "none") + " direction=" + direction;
        const auto worker_size = ranks ? ranks->size() : worker_addrs_.size();
        if (!rpc_pool_ || !completion_queue_) {
            RTP_LLM_LOG_WARNING("broadcast failed, manager is not initialized");
            return nullptr;
        }

        using CtxT    = typename BroadcastResult<RequestPB, ResponsePB>::WorkerRpcContext;
        using ResultT = BroadcastResult<RequestPB, ResponsePB>;
        std::vector<std::shared_ptr<CtxT>> contexts(worker_size);
        const auto deadline = std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms);

        for (int rank = 0; rank < worker_size; ++rank) {
            const auto& addr        = worker_addrs_[ranks ? ranks->at(rank) : rank];
            auto        conn_status = rpc_pool_->getConnection(addr);
            if (!conn_status.ok() && failure_policy != DispatchFailurePolicy::kContinue) {
                RTP_LLM_LOG_WARNING("broadcast: getConnection failed rank=%d addr=%s error=%s %s",
                                    rank,
                                    addr.c_str(),
                                    conn_status.status().ToString().c_str(),
                                    rpc_tag.c_str());
                return nullptr;
            }

            contexts[rank]      = std::make_shared<CtxT>();
            auto& ctx           = contexts.at(rank);
            ctx->request        = request_at(rank);
            ctx->server_addr    = addr;
            ctx->timeout_ms     = timeout_ms;
            ctx->client_context = std::make_shared<grpc::ClientContext>();
            ctx->client_context->set_deadline(deadline);
            if (conn_status.ok()) {
                ctx->stub = conn_status.value().stub;
            } else {
                ctx->status = grpc::Status(grpc::StatusCode::UNAVAILABLE, "broadcast connection unavailable");
            }
        }

        auto result = std::make_shared<ResultT>(contexts, request_id, std::move(direction), connect_failure_reporter_);
        // Allocate every CQ tag before the first RPC. A tag allocation failure
        // must not abandon a call which has already started.
        std::vector<std::unique_ptr<CompletionTag<ResultT>>> tags;
        tags.reserve(worker_size);
        for (size_t rank = 0; rank < worker_size; ++rank) {
            tags.push_back(std::make_unique<CompletionTag<ResultT>>(result, rank));
        }
        for (int rank = 0; rank < worker_size; ++rank) {
            auto& ctx = result->worker_contexts_.at(rank);
            if (!ctx->stub) {
                result->finishRank(static_cast<size_t>(rank), true);
                continue;
            }
            try {
                if (failure_policy == DispatchFailurePolicy::kStop && result->firstError().error.hasError()) {
                    result->finishDispatchFailure(rank, "earlier rank failed");
                    continue;
                }
                if (before_dispatch) {
                    auto status = before_dispatch(ctx->request);
                    if (!status.ok()) {
                        ctx->status = std::move(status);
                        result->finishRank(static_cast<size_t>(rank), true);
                        continue;
                    }
                }
                result->markDispatchStarted(rank);
                auto reader = rpc_call(ctx->stub, ctx->client_context, ctx->request, completion_queue_.get());
                if (!reader) {
                    throw std::runtime_error("broadcast rpc call returned null reader");
                }
                reader->Finish(&ctx->response, &ctx->status, tags[rank].get());
                (void)tags[rank].release();
                result->markSubmitted(rank);
            } catch (const std::exception& error) {
                if (fatal_on_error) {
                    RTP_LLM_FAIL("broadcast rpc dispatch failed, rank=%d err=%s %s",
                                 rank,
                                 ResultT::errorForLog(error.what()).c_str(),
                                 rpc_tag.c_str());
                }
                if (failure_policy == DispatchFailurePolicy::kContinue) {
                    result->finishDispatchFailure(rank, "broadcast RPC dispatch failed");
                    continue;
                }
                for (size_t pending = rank; pending < worker_size; ++pending) {
                    result->finishDispatchFailure(
                        pending, pending == rank ? error.what() : "not submitted after an earlier dispatch failure");
                }
                break;
            } catch (...) {
                if (fatal_on_error) {
                    RTP_LLM_FAIL("broadcast rpc dispatch failed, rank=%d unknown error %s", rank, rpc_tag.c_str());
                }
                if (failure_policy == DispatchFailurePolicy::kContinue) {
                    result->finishDispatchFailure(rank, "broadcast RPC dispatch failed");
                    continue;
                }
                for (size_t pending = rank; pending < worker_size; ++pending) {
                    result->finishDispatchFailure(pending,
                                                  pending == rank ? "unknown RPC dispatch exception" :
                                                                    "not submitted after an earlier dispatch failure");
                }
                break;
            }
        }

        return result;
    }

public:
    size_t workerNum() const {
        return worker_addrs_.size();
    }

    const std::vector<std::string>& workerAddresses() const {
        return worker_addrs_;
    }

private:
    struct CompletionTagBase {
        virtual ~CompletionTagBase()   = default;
        virtual void complete(bool ok) = 0;
    };

    template<typename ResultT>
    struct CompletionTag final: CompletionTagBase {
        CompletionTag(std::shared_ptr<ResultT> result, size_t rank): result(std::move(result)), rank(rank) {}

        void complete(bool ok) override {
            result->finishRank(rank, ok);
        }

        std::shared_ptr<ResultT> result;
        size_t                   rank;
    };

    void pollCompletions() {
        void* raw_tag = nullptr;
        bool  ok      = false;
        while (completion_queue_->Next(&raw_tag, &ok)) {
            std::unique_ptr<CompletionTagBase> tag(static_cast<CompletionTagBase*>(raw_tag));
            try {
                tag->complete(ok);
            } catch (const std::exception& error) {
                RTP_LLM_LOG_ERROR("broadcast completion callback failed: %s", error.what());
            } catch (...) {
                RTP_LLM_LOG_ERROR("broadcast completion callback failed: unknown error");
            }
        }
    }

    std::vector<std::string>                      worker_addrs_;
    const std::function<void(const std::string&)> connect_failure_reporter_;
    std::shared_ptr<RPCPool>                      rpc_pool_;
    std::unique_ptr<grpc::CompletionQueue>        completion_queue_;
    std::thread                                   completion_thread_;
};

}  // namespace rtp_llm
