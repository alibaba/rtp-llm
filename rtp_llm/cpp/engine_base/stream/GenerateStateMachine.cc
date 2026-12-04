#include "rtp_llm/cpp/engine_base/stream/GenerateStateMachine.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/stream/StreamCacheResource.h"
#include "rtp_llm/cpp/config/RoleTypes.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include <cstdlib>
#include <string>

using namespace std;

namespace rtp_llm {
namespace {

bool asyncDebugEnabled() {
    const char* env = std::getenv("RTP_LLM_ASYNC_DEBUG");
    return env != nullptr && std::string(env) == "1";
}

}  // namespace
// ============================================================================
// GenerateStateMachine method implementations
// ============================================================================

StreamState GenerateStateMachine::moveToNext() {
    // Error 最高优先级，任何状态下直接终止
    if (events_.has(StreamEvents::Error)) {
        status.store(StreamState::FINISHED, std::memory_order_release);
        releaseResource();
        return StreamState::FINISHED;
    }

    switch (status.load(std::memory_order_acquire)) {
        case StreamState::WAITING:
            handleWaiting();
            break;
        case StreamState::LOADING_CACHE:
            handleLoading();
            break;
        case StreamState::RUNNING:
            handleRunning();
            break;
        case StreamState::FINISHED:
            break;
        default:
            RTP_LLM_LOG_ERROR("Error: Unrecognized Generate State");
            if (error_info.ok()) {
                error_info = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "Error: Unrecognized Generate State");
            }
            status.store(StreamState::FINISHED, std::memory_order_release);
            releaseResource();
            break;
    }
    return status.load(std::memory_order_acquire);
}

void GenerateStateMachine::handleWaiting() {
    if (!events_.has(StreamEvents::CanRun)) {
        return;
    }
    const auto role_type = stream_cache_resource_->resourceContext().role_type;
    auto*      stream    = stream_cache_resource_->stream();
    // LoadInitiated 未设置时，必须先执行 initKVBlock 和 asyncLoadCache
    if (!events_.has(StreamEvents::LoadInitiated)) {
        if (stream != nullptr) {
            stream->recordWaitLatency();
        }
        const auto allocation_start_us = currentTimeUs();
        auto       result              = stream_cache_resource_->initKVBlock();
        initial_kv_allocation_rt_us    = currentTimeUs() - allocation_start_us;
        if (!result.ok()) {
            const bool retryable_context_init = (role_type == RoleType::PDFUSION || role_type == RoleType::PREFILL)
                                                && stream_cache_resource_->isContextStream();
            const bool retryable_handoff_init = role_type == RoleType::DECODE && stream && stream->queryPdSep();
            if (retryable_handoff_init && currentTimeMs() >= stream->deadlineMs()) {
                reportEvent(StreamEvents::Error, ErrorCode::GENERATE_TIMEOUT, "decode KV allocation deadline expired");
                status.store(StreamState::FINISHED, std::memory_order_release);
                releaseResource();
                return;
            }
            if (absl::IsUnavailable(result) && (retryable_context_init || retryable_handoff_init)) {
                stream_cache_resource_->reportMallocRetry();
                return;
            }
            reportEvent(StreamEvents::Error, ErrorCode::MALLOC_FAILED, "LACK MEM");
            status.store(StreamState::FINISHED, std::memory_order_release);
            releaseResource();
            return;
        }
        bool ret = stream_cache_resource_->asyncLoadCache();
        // 设置 LoadInitiated 标志，表示已尝试asyncLoadCache. 当前实现即便asyncLoadCache失败也不再重试
        reportEvent(StreamEvents::LoadInitiated);
        if (ret) {
            if (stream != nullptr) {
                stream->recordLoadingCacheStartTime();
            }
            status.store(StreamState::LOADING_CACHE, std::memory_order_release);
        } else if (role_type != RoleType::DECODE) {
            // Prefill can compute locally when there is no asynchronous load.
            transitionToRunning();
        }
        return;
    }

    if (role_type == RoleType::DECODE && stream && stream->queryPdSep() && stream->isContextStream()) {
        reportEvent(StreamEvents::Error,
                    ErrorCode::P2P_CONNECTOR_LOAD_FROM_PREFILL_FAILED,
                    "Decode handoff did not provide a first token");
        status.store(StreamState::FINISHED, std::memory_order_release);
        releaseResource();
        return;
    }

    // A PREFILL role normally runs only the context pass, so it must not call
    // incrKVBlock while the stream is still a context stream. With PD fallback,
    // the same role can continue into decode after GenerateStream::update()
    // flips isContextStream() to false; from that point block tables must grow
    // exactly like a decode stream.
    if (role_type == RoleType::PREFILL && stream_cache_resource_->isContextStream()) {
        transitionToRunning();
        return;
    }

    // Decode streams, including PREFILL-role streams after fallback, must keep
    // cache block tables aligned with the growing sequence length.
    auto result = stream_cache_resource_->incrKVBlock();
    if (!result.ok()) {
        reportEvent(StreamEvents::Error, ErrorCode::MALLOC_FAILED, "LACK MEM");
        status.store(StreamState::FINISHED, std::memory_order_release);
        releaseResource();
        return;
    }
    transitionToRunning();
}

void GenerateStateMachine::handleLoading() {
    if (waiting_for_media_) {
        if (pollPrefillMedia()) {
            waiting_for_media_ = false;
            status.store(StreamState::WAITING, std::memory_order_release);
        }
        return;
    }
    if (stream_cache_resource_->loadCacheDone()) {
        auto stream = stream_cache_resource_->stream();
        if (stream != nullptr) {
            stream->recordLoadingCacheDoneTime();
        }
        if (events_.has(StreamEvents::GenerateDone)) {
            status.store(StreamState::FINISHED, std::memory_order_release);
            releaseResource();
        } else {
            status.store(StreamState::WAITING, std::memory_order_release);
        }
    }
}

bool GenerateStateMachine::pollPrefillMedia() {
    auto* stream = stream_cache_resource_->stream();
    if (!stream)
        return true;
    const auto owned = stream->generateInput();
    if (!owned || !owned->prepare_prefill_media)
        return true;
    auto& input = *owned;
    try {
        auto ready = input.prepare_prefill_media(input, stream->reuseLength());
        if (ready.ok()) {
            if (ready.value())
                input.prepare_prefill_media = {};
            return ready.value();
        }
        reportEvent(StreamEvents::Error, ready.status().code(), ready.status().ToString());
    } catch (const std::exception& error) {
        reportEvent(StreamEvents::Error, ErrorCode::MM_PROCESS_ERROR, error.what());
    }
    status.store(StreamState::FINISHED, std::memory_order_release);
    releaseResource();
    return false;
}

void GenerateStateMachine::transitionToRunning() {
    auto* stream = stream_cache_resource_->stream();
    if (stream)
        stream->recordKvReadyTime(currentTimeUs());
    if (!pollPrefillMedia()) {
        if (!events_.has(StreamEvents::Error)) {
            waiting_for_media_ = true;
            status.store(StreamState::LOADING_CACHE, std::memory_order_release);
        }
        return;
    }
    if (stream)
        stream->recordRunningTime();
    status.store(StreamState::RUNNING, std::memory_order_release);
}

void GenerateStateMachine::handleRunning() {
    // in pd sep case，kvcache could be released after remote load done.
    if (events_.has(StreamEvents::GenerateDone)) {
        status.store(StreamState::FINISHED, std::memory_order_release);
        releaseResource();
        return;
    }
    if (stream_cache_resource_->resourceContext().role_type == RoleType::PREFILL
        && stream_cache_resource_->isContextStream()) {
        return;
    }
    // A pending MTP round may already own a complete device page-table
    // snapshot for the next execution.  If the existing allocation also has
    // enough reserved slots, do not touch the mutable host table: the worker
    // will commit the identical swaps before a later capacity boundary.
    int             seq_len_override = -1;
    GenerateStream* stream           = stream_cache_resource_->stream();
    if (stream != nullptr) {
        const bool pending   = stream->hasPendingAsyncBookkeeping();
        const auto mtp_state = stream->getMtpAsyncDeviceState();
        if (pending && stream->canReserveMtpCacheWithoutBookkeepingJoin(mtp_state)) {
            if (stream_cache_resource_->singleBatchNeedBlocks(mtp_state.next_seq_len_upper_bound,
                                                              static_cast<int>(reserve_step_))
                > 0) {
                auto result = stream->reserveMtpCacheFromUpperBound(mtp_state);
                if (!result.ok()) {
                    reportEvent(StreamEvents::Error, ErrorCode::MALLOC_FAILED, "async MTP KV reservation failed");
                    status.store(StreamState::FINISHED, std::memory_order_release);
                    releaseResource();
                }
            }
            return;
        }
        if (pending && GenerateStream::hasMtpCacheSnapshot(mtp_state) && mtp_state.next_seq_len_upper_bound > 0
            && stream_cache_resource_->singleBatchNeedBlocks(mtp_state.next_seq_len_upper_bound,
                                                             static_cast<int>(reserve_step_))
                   == 0) {
            return;
        }

        // Only use publish-time overrides while the host commit is still in
        // flight.  Once it finishes, complete_token_ids is authoritative and
        // avoids carrying a conservative upper bound into later rounds.
        if (pending) {
            const int normal_override = stream->getNormalAsyncDeviceState().next_real_seq_len;
            if (normal_override > 0) {
                seq_len_override = normal_override;
            } else if (mtp_state.next_seq_len_upper_bound > 0) {
                seq_len_override = mtp_state.next_seq_len_upper_bound;
            }
        }
        if (asyncDebugEnabled() && stream->hasPendingAsyncBookkeeping()) {
            RTP_LLM_LOG_WARNING("[async-debug] handleRunning while async bookkeeping pending: stream=%ld pd_sep=%d "
                                "status=%s published_seq_upper=%d normal_last_real=%d normal_next_real=%d "
                                "mtp_next_real=%d override=%d",
                                stream->streamId(),
                                stream->queryPdSep(),
                                StreamStateToString(status.load(std::memory_order_acquire)).c_str(),
                                mtp_state.next_seq_len_upper_bound,
                                stream->getNormalAsyncDeviceState().last_real_seq_len,
                                stream->getNormalAsyncDeviceState().next_real_seq_len,
                                mtp_state.next_seq_len_upper_bound,
                                seq_len_override);
        }
    }
    // incrKVBlock may append or compact host block slots even when no new
    // physical allocation is ultimately needed.  Invalidate the old device
    // snapshot before entering that mutation path; the gatherer will use the
    // now-authoritative host table for this round.
    if (stream != nullptr) {
        stream->clearMtpCacheSnapshot();
    }
    auto result = stream_cache_resource_->incrKVBlock(seq_len_override);
    if (!result.ok()) {
        // Report Error event so moveToNext() won't be called again on this stream
        reportEvent(StreamEvents::Error, ErrorCode::MALLOC_FAILED, "incrKVBlock failed: LACK MEM");
        status.store(StreamState::FINISHED, std::memory_order_release);
        releaseResource();
    }
}

void GenerateStateMachine::releaseResource() {
    if (auto* stream = stream_cache_resource_->stream(); stream && stream->generateInput()) {
        stream->generateInput()->prepare_prefill_media = {};
    }
    if (stream_cache_resource_->isResourceReleased()) {
        return;
    }
    // releaseResource runs under GenerateStream::mutex_; do not wait here.
    // If a worker still owns KV blocks, mark deferred and let its dec path
    // perform the release after the pending count drains.
    GenerateStream* stream = stream_cache_resource_->stream();
    if (stream != nullptr && stream->deferResourceReleaseIfBusy()) {
        return;
    }
    stream_cache_resource_->releaseResource();
}
}  // namespace rtp_llm
