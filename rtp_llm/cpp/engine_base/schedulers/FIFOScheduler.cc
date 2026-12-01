#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/models/context_parallel/ZigzagTokenLayout.h"
#include "rtp_llm/cpp/telemetry/TelemetryRuntime.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <unordered_set>

using namespace std;
namespace rtp_llm {

namespace {

bool earlierEnqueueTime(const GenerateStreamPtr& lhs, const GenerateStreamPtr& rhs) {
    return lhs->schedulerEnqueueTimeUs() < rhs->schedulerEnqueueTimeUs();
}

bool isLoadedChunkContext(const GenerateStreamPtr& stream) {
    return stream->hasEvent(StreamEvents::LoadInitiated) && stream->chunkedPrefillEnabled()
           && stream->isContextStream();
}

bool reservesExecution(const GenerateStreamPtr& stream) {
    return stream && !stream->isFakeStream() && !stream->hasError() && !stream->isFinished()
           && !stream->hasEvent(StreamEvents::GenerateDone);
}

size_t paddedPrefillTokens(int tokens, size_t cp_size) {
    const auto rows = static_cast<size_t>(std::max(tokens, 0));
    return cp_size > 1 ? makeZigzagTokenLayout(rows, cp_size).padded_token_count : rows;
}

size_t paddedChunkQueryLimit(size_t chunk_tokens, size_t cp_size, int64_t context_batch_size) {
    const auto max_padding = makeZigzagTokenLayout(1, cp_size).padding_token_count;
    const auto sequences   = std::min(chunk_tokens, static_cast<size_t>(std::max<int64_t>(context_batch_size, 0)));
    const auto rows        = chunk_tokens + sequences * max_padding;
    return (rows + cp_size - 1) / cp_size * cp_size;
}

}  // namespace

FIFOScheduler::FIFOScheduler(const RuntimeConfig&                   runtime_config,
                             const ModelConfig&                     model_config,
                             const PDSepConfig&                     pd_sep_config,
                             const ParallelismConfig&               parallelism_config,
                             const std::shared_ptr<KVCacheManager>& cache_manager,
                             const kmonitor::MetricsReporterPtr     metrics_reporter,
                             const int                              max_score_len):
    FIFOSchedulerBase(runtime_config,
                      model_config,
                      pd_sep_config,
                      parallelism_config,
                      cache_manager,
                      metrics_reporter),
    max_batch_kv_len_(static_cast<size_t>(std::max<int64_t>(runtime_config.fifo_scheduler_config.max_batch_kv_len, 0))),
    max_batch_tokens_without_cache_(static_cast<size_t>(
        std::max<int64_t>(runtime_config.fifo_scheduler_config.max_batch_tokens_without_cache, 0))),
    prefill_cp_size_(parallelism_config.prefill_cp_config.is_enabled() ?
                         static_cast<size_t>(std::max<int64_t>(parallelism_config.tp_size, 1)) :
                         1),
    prefill_chunk_query_limit_(
        pd_sep_config.role_type == RoleType::PREFILL && prefill_chunk_size_ > 0 && prefill_cp_size_ > 1
                && parallelism_config.dp_size == 1 && parallelism_config.prefill_cp_config.preserve_tp_layout ?
            paddedChunkQueryLimit(prefill_chunk_size_, prefill_cp_size_,
                                  runtime_config.fifo_scheduler_config.max_context_batch_size) :
            static_cast<size_t>(std::max<int64_t>(prefill_chunk_size_, 0))) {
    RTP_LLM_LOG_INFO("max_generate_batch_size is [%zu], max_batch_tokens_size is [%zu], "
                     "max_batch_tokens_without_cache is [%zu], cp_force_single_prefill is [%d], "
                     "prefill_cp_size is [%zu], max_inited_kv_cache_streams is [%zu]",
                     max_generate_batch_size_,
                     max_batch_tokens_size_,
                     max_batch_tokens_without_cache_,
                     force_single_prefill_,
                     prefill_cp_size_,
                     max_inited_kv_cache_streams_);
}

FIFOScheduler::~FIFOScheduler() {
    (void)stop();
    RTP_LLM_LOG_INFO("destory FIFOScheduler");
}

void FIFOScheduler::cancelGroups(StreamGroupQueue& group_queue) {
    for (auto& group : group_queue) {
        cancelStreams(group);
    }
    group_queue.clear();
}

void FIFOScheduler::cancelExtraStreams() {
    cancelGroups(waiting_group_queue_);
    cancelGroups(loading_cache_group_queue_);
    cancelStreams(pending_decode_streams_);
}

int64_t FIFOScheduler::extraOnflightStreams() const {
    return groupQueueStreamsSize(waiting_group_queue_) + groupQueueStreamsSize(loading_cache_group_queue_)
           + pending_decode_streams_.size();
}

void FIFOScheduler::fillExtraMetrics(RtpLLMSchedulerMetricsCollector& collector) const {
    collector.wait_stream_size += groupQueueStreamsSize(waiting_group_queue_);
    collector.loading_cache_stream_size += groupQueueStreamsSize(loading_cache_group_queue_);
    collector.pending_decode_stream_size = pending_decode_streams_.size();
    collector.group_fallback_count       = pending_group_fallback_count_.exchange(0, std::memory_order_relaxed);
}

void FIFOScheduler::appendExtraRunningTaskList(std::vector<EngineScheduleInfo::TaskInfo>& task_list) const {
    appendTaskInfos(task_list, pending_decode_streams_);
}

std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
FIFOScheduler::enqueueGroup(const vector<GenerateStreamPtr>& streams) {
    RTP_LLM_PROFILE_FUNCTION();
    if (hasMixedExecutionModes(streams)) {
        for (const auto& stream : streams) {
            if (!stream->hasError()) {
                stream->reportError(ErrorCode::INVALID_PARAMS, kMixedForceBatchGroupError);
            }
        }
        return {std::vector<bool>(streams.size(), false), streams};
    }

    std::vector<bool> enqueue_successes;
    enqueue_successes.reserve(streams.size());
    std::vector<GenerateStreamPtr> valid_streams;
    valid_streams.reserve(streams.size());
    for (const auto& stream : streams) {
        const bool success = checkInputLength(stream) && checkChunkedPrefillRequest(stream).ok();
        enqueue_successes.push_back(success);
        if (success) {
            valid_streams.push_back(stream);
        }
    }

    if (valid_streams.empty()) {
        return {std::move(enqueue_successes), streams};
    }

    const bool exceeds_inited_kv_limit =
        max_inited_kv_cache_streams_ > 0 && valid_streams.size() > max_inited_kv_cache_streams_;
    const bool exceeds_batch_limit            = valid_streams.size() > max_generate_batch_size_;
    const bool fallback_to_individual_streams = exceeds_inited_kv_limit || exceeds_batch_limit;
    if (fallback_to_individual_streams) {
        RTP_LLM_LOG_DEBUG("enqueue group exceeds scheduler limits; fallback to individual streams: "
                          "group_size=%zu max_generate_batch_size=%zu max_inited_kv_cache_streams=%zu",
                          valid_streams.size(),
                          max_generate_batch_size_,
                          max_inited_kv_cache_streams_);
    }
    {
        std::lock_guard<std::mutex> lock(lock_);
        const auto                  enqueue_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        for (auto& stream : valid_streams) {
            stream->recordSchedulerEnqueueTime(enqueue_time_us);
        }
        if (fallback_to_individual_streams) {
            waiting_streams_.insert(waiting_streams_.end(), valid_streams.begin(), valid_streams.end());
            pending_group_fallback_count_.fetch_add(1, std::memory_order_relaxed);
        } else {
            waiting_group_queue_.emplace_back(valid_streams.begin(), valid_streams.end());
        }
        schedule_trigger_ = true;
    }
    cond_.notify_all();
    return {std::move(enqueue_successes), streams};
}

bool FIFOScheduler::usesChunkedPrefillAdmission() const {
    return pd_sep_config_.role_type == RoleType::PREFILL && prefill_chunk_size_ > 0
           && active_admission_lane_ != AdmissionLane::GROUP;
}

bool FIFOScheduler::hasPendingLocalDecode() const {
    return std::any_of(pending_decode_streams_.begin(), pending_decode_streams_.end(), [](const auto& stream) {
        return stream && !stream->isContextStream() && !stream->queryPdSep() && stream->isActive()
               && !stream->hasEvent(StreamEvents::GenerateDone);
    });
}

bool FIFOScheduler::evaluateRunningBatch(const ScheduleRuntime&   schedule_runtime,
                                         const GenerateStreamPtr& new_stream) const {
    RTP_LLM_PROFILE_FUNCTION();
    const auto admitted_stream_count = schedule_runtime.admitted_stream_count;
    if (pd_sep_config_.role_type == RoleType::DECODE) {
        // Decode-only scheduling can top up an existing running decode batch.
        // max_generate_batch_size_ is an inclusive cap; only requests above it
        // should be rejected.
        if (running_streams_.size() + admitted_stream_count + 1 <= max_generate_batch_size_) {
            return true;
        }
    }
    // Active decode rows cannot mix with prefill; parked decode rows may coexist with a chunked context round
    // because pending_decode_streams_ is excluded from the returned prefill batch.
    if (!running_streams_.empty()
        || (!pending_decode_streams_.empty()
            && !(new_stream->chunkedPrefillEnabled() && new_stream->isContextStream()))) {
        return false;
    }
    // Conservative CP prefill mode: cap at one stream per round unless
    // runtime config explicitly allows CP prefill batching.
    if (force_single_prefill_ && admitted_stream_count > 0) {
        return false;
    }
    if (running_streams_.size() + pending_decode_streams_.size() + admitted_stream_count + 1
        > max_generate_batch_size_) {
        return false;
    }

    return fitsPrefillTokenLimits(schedule_runtime, new_stream);
}

// Overload for group-queue admission: the admitted streams are tracked as a list
// because ScheduleRuntime is not built in the group-queue path.
bool FIFOScheduler::evaluateRunningBatch(const std::list<GenerateStreamPtr>& streams,
                                         const GenerateStreamPtr&            new_stream) const {
    RTP_LLM_PROFILE_FUNCTION();
    const auto admitted_count = streams.size();
    if (pd_sep_config_.role_type == RoleType::DECODE) {
        if (running_streams_.size() + admitted_count + 1 <= max_generate_batch_size_) {
            return true;
        }
    }
    if (!running_streams_.empty()) {
        return false;
    }
    if (force_single_prefill_ && admitted_count > 0) {
        return false;
    }
    if (running_streams_.size() + admitted_count + 1 > max_generate_batch_size_) {
        return false;
    }
    size_t admitted_tokens               = 0;
    size_t admitted_tokens_without_cache = 0;
    size_t admitted_max_seq_len          = 0;
    size_t admitted_sequence_count       = 0;
    for (const auto& stream : streams) {
        admitted_tokens += prefillTokenCostWithCache(stream);
        admitted_tokens_without_cache += prefillTokenCostWithoutCache(stream);
        admitted_max_seq_len = std::max(admitted_max_seq_len, prefillSeqLenWithCache(stream));
        admitted_sequence_count += static_cast<size_t>(stream->currentBatchSize());
    }
    return fitsPrefillTokenLimits(admitted_count,
                                  admitted_tokens,
                                  admitted_tokens_without_cache,
                                  admitted_max_seq_len,
                                  admitted_sequence_count,
                                  new_stream);
}

bool FIFOScheduler::evaluateRunningMemory(const list<GenerateStreamPtr>& streams,
                                          const GenerateStreamPtr&       new_stream) {
    // FIFOScheduler's own scheduling loop uses the counter-based evaluateRunningBatch();
    // this list-based FIFOSchedulerBase entry point delegates to the list overload so
    // both paths agree.
    return evaluateRunningBatch(streams, new_stream);
}

bool FIFOScheduler::fitsPrefillTokenLimits(size_t                   admitted_stream_count,
                                           size_t                   admitted_tokens,
                                           size_t                   admitted_tokens_without_cache,
                                           size_t                   admitted_max_seq_len,
                                           size_t                   admitted_sequence_count,
                                           const GenerateStreamPtr& candidate) const {
    ScheduleRuntime runtime;
    runtime.admitted_stream_count                     = admitted_stream_count;
    runtime.admitted_prefill_token_size_with_cache    = admitted_tokens;
    runtime.admitted_prefill_token_size_without_cache = admitted_tokens_without_cache;
    runtime.admitted_prefill_max_seq_len_with_cache    = admitted_max_seq_len;
    runtime.admitted_prefill_sequence_count           = admitted_sequence_count;
    return fitsPrefillTokenLimits(runtime, candidate);
}

bool FIFOScheduler::fitsPrefillTokenLimits(const ScheduleRuntime&   runtime,
                                           const GenerateStreamPtr& candidate,
                                           bool                     continuous_prefill,
                                           bool                     already_accounted) const {
    const auto running_token_reserve = continuous_prefill ? 0 : running_streams_.size();
    const auto prefill_only          = isPrefillOnly(candidate);
    const auto candidate_length      = prefillAdmissionSeqLen(candidate, continuous_prefill);
    // A lone request can exceed either batching budget. Prefill-only requests
    // can also reach the model sequence limit because they need no decode token.
    const auto singleton_tokens =
        (continuous_prefill ? candidate_length : candidate->contextLength()) + running_token_reserve;
    if (runtime.admitted_stream_count == 0
        && (singleton_tokens < max_seq_len_ || (prefill_only && singleton_tokens == max_seq_len_))) {
        return true;
    }

    const auto fits = [running_token_reserve, prefill_only](size_t admitted, size_t candidate_tokens, size_t limit) {
        if (running_token_reserve >= limit) {
            return false;
        }
        const auto available_tokens = limit - running_token_reserve - (prefill_only ? 0 : 1);
        return admitted <= available_tokens && candidate_tokens <= available_tokens - admitted;
    };
    const auto candidate_rows = already_accounted ? 0 : static_cast<size_t>(
        continuous_prefill ? candidate->maxBatchSize() : candidate->currentBatchSize());
    const auto candidate_kv_tokens = candidate_length * candidate_rows;
    const auto admitted_kv_tokens  = runtime.admitted_prefill_token_size_with_cache;
    if (max_batch_kv_len_ > 0) {
        // A restored cache load already owns its KV reservation. Count the queries
        // it can add to the current chunk, including per-sequence CP padding.
        auto admitted_queries  = runtime.admitted_prefill_token_size_without_cache;
        auto candidate_queries = prefillQueryTokens(candidate, continuous_prefill);
        if (continuous_prefill) {
            const auto chunk_limit = prefill_chunk_query_limit_;
            admitted_queries       = std::min(admitted_queries, chunk_limit);
            candidate_queries      = std::min(candidate_queries, chunk_limit - admitted_queries);
        }
        return fits(admitted_kv_tokens, candidate_kv_tokens, max_batch_kv_len_)
               && fits(admitted_queries, candidate_queries, max_batch_tokens_size_);
    }

    if (!fits(admitted_kv_tokens, candidate_kv_tokens, max_batch_tokens_size_)) {
        return false;
    }

    // The legacy path also bounds the padded rectangle using logical KV lengths
    // and expanded sequence width. Division avoids overflow in length * width.
    const auto max_seq_len = std::max(runtime.admitted_prefill_max_seq_len_with_cache, candidate_length);
    if (max_seq_len == 0) {
        return true;
    }
    const auto available_tokens   = max_batch_tokens_size_ - running_token_reserve - (prefill_only ? 0 : 1);
    const auto max_sequence_count = available_tokens / max_seq_len;
    const auto admitted_rows      = runtime.admitted_prefill_sequence_count;
    return admitted_rows <= max_sequence_count && candidate_rows <= max_sequence_count - admitted_rows;
}

size_t FIFOScheduler::prefillAdmissionSeqLen(const GenerateStreamPtr& stream, bool continuous_prefill) const {
    if (continuous_prefill && stream->chunkedPrefillEnabled() && stream->isContextStream()) {
        return static_cast<size_t>(std::max(stream->seqLength(), 0));
    }
    return prefillSeqLenWithCache(stream);
}

size_t FIFOScheduler::prefillQueryTokens(const GenerateStreamPtr& stream, bool continuous_prefill) const {
    if (!continuous_prefill || !stream->chunkedPrefillEnabled() || !stream->isContextStream()) {
        return prefillTokenCostWithoutCache(stream);
    }
    // The previous grant does not determine the width of a continuation's next grant.
    const auto remaining = stream->seqLength() - stream->reuseLength();
    const auto queries = paddedPrefillTokens(remaining, prefill_cp_size_) * static_cast<size_t>(stream->currentBatchSize());
    return std::min(queries, prefill_chunk_query_limit_);
}

size_t FIFOScheduler::prefillTokenCostWithoutCache(const GenerateStreamPtr& stream) const {
    return paddedPrefillTokens(stream->contextLength(), prefill_cp_size_) * static_cast<size_t>(stream->currentBatchSize());
}

size_t FIFOScheduler::prefillSeqLenWithCache(const GenerateStreamPtr& stream) const {
    // max_batch_tokens_size bounds the full logical sequence. Unlike the compute-only
    // quota, this count includes the reused prefix and therefore does not apply CP padding.
    const auto input_length  = static_cast<size_t>(std::max(stream->contextLength(), 0));
    const auto prefix_length = static_cast<size_t>(std::max(stream->prefixLength(), 0));
    return input_length + prefix_length;
}

size_t FIFOScheduler::prefillTokenCostWithCache(const GenerateStreamPtr& stream) const {
    return prefillSeqLenWithCache(stream) * static_cast<size_t>(stream->currentBatchSize());
}

size_t FIFOScheduler::countInitedKVCacheStreams() const {
    const auto count_inited = [](const list<GenerateStreamPtr>& streams) {
        size_t count = 0;
        for (const auto& stream : streams) {
            if (stream && stream->curBlocksNum() > 0) {
                ++count;
            }
        }
        return count;
    };

    size_t count = count_inited(waiting_streams_) + count_inited(loading_cache_streams_)
                   + count_inited(running_streams_) + count_inited(new_streams_)
                   + count_inited(pending_decode_streams_);
    for (const auto& group : waiting_group_queue_) {
        count += count_inited(group);
    }
    for (const auto& group : loading_cache_group_queue_) {
        count += count_inited(group);
    }
    return count;
}

size_t FIFOScheduler::groupQueueStreamsSize(const StreamGroupQueue& group_queue) const {
    size_t count = 0;
    for (const auto& group : group_queue) {
        count += group.size();
    }
    return count;
}

void FIFOScheduler::accountBatchMetrics(const GenerateStreamPtr& new_stream) {
    for (auto& stream : running_streams_) {
        stream->incBatchWithPrefillTimes(1);
        stream->incBatchWithPrefillLen(new_stream->currentExecuteTokenSize());
    }
}

void FIFOScheduler::onRunningStream(const GenerateStreamPtr& stream) {
    accountBatchMetrics(stream);
}

bool FIFOScheduler::waitPredicate() {
    // Check streams directly without calling empty() which acquires lock_ (already held by schedule())
    // Pending loads and capacity-blocked waiters are polled by the timed wait below. They are not
    // wakeup events themselves, otherwise a retryable KV shortage spins the scheduler.
    const bool runnable_decode =
        usesChunkedPrefillAdmission() ? hasPendingLocalDecode() : !pending_decode_streams_.empty();
    return stop_ || schedule_trigger_ || !running_streams_.empty() || runnable_decode;
}

void FIFOScheduler::admitWaitingStreams(list<GenerateStreamPtr>&       waiting_streams,
                                        const list<GenerateStreamPtr>& already_admitted_streams,
                                        bool                           prepared_only) {
    RTP_LLM_PROFILE_FUNCTION();
    const bool continuous_prefill = usesChunkedPrefillAdmission();
    if (continuous_prefill) {
        // Drain already-owned Prefill work so a parked local Decode can resume.
        // Fresh admissions could otherwise keep context work alive indefinitely.
        prepared_only = prepared_only || hasPendingLocalDecode();
        // A completed cache load rejoins WAITING, but keeps its original FIFO
        // position instead of falling behind requests that arrived during I/O.
        waiting_streams.sort(earlierEnqueueTime);
    }
    last_admitted_context_batch_size_ = 0;
    last_admitted_context_token_size_ = 0;
    last_waiting_oldest_age_us_       = 0;
    if (!waiting_streams.empty()) {
        const auto oldest_enqueue_time_us =
            (*std::min_element(waiting_streams.begin(), waiting_streams.end(), earlierEnqueueTime))
                ->schedulerEnqueueTimeUs();
        last_waiting_oldest_age_us_ =
            std::max<int64_t>(0, autil::TimeUtility::currentTimeInMicroSeconds() - oldest_enqueue_time_us);
    }
    const size_t inited_kv_streams = max_inited_kv_cache_streams_ > 0 ? countInitedKVCacheStreams() : 0;

    // Explicit groups are scheduled through enqueueGroup() and the dedicated group
    // queues. group_id/group_size on a stream in waiting_streams are status metadata;
    // they must not delay or isolate ordinary FIFO admission.

    const bool can_top_up =
        continuous_prefill && std::all_of(running_streams_.begin(), running_streams_.end(), [](const auto& stream) {
            return stream->chunkedPrefillEnabled() && stream->isContextStream();
        });
    GenerateStreamPtr execution_mode_stream;
    const auto        capture_execution_mode = [&](const list<GenerateStreamPtr>& streams) {
        if (execution_mode_stream) {
            return;
        }
        const auto it = std::find_if(streams.begin(), streams.end(), [continuous_prefill](const auto& stream) {
            return stream && !stream->hasError()
                   && (stream->getStatus() == StreamState::RUNNING
                       || (continuous_prefill
                           && (stream->getStatus() == StreamState::LOADING_CACHE
                               || (stream->hasEvent(StreamEvents::LoadInitiated) && stream->curBlocksNum() > 0))));
        });
        if (it != streams.end()) {
            execution_mode_stream = *it;
        }
    };
    capture_execution_mode(running_streams_);
    capture_execution_mode(already_admitted_streams);

    ScheduleRuntime schedule_runtime;
    std::unordered_set<const GenerateStream*> reserved_requests;
    const auto reserve_request = [&](const GenerateStreamPtr& stream) {
        if (continuous_prefill && reservesExecution(stream)) {
            reserved_requests.insert(stream.get());
        }
    };
    const auto has_reservation = [continuous_prefill](const GenerateStreamPtr& stream) {
        return continuous_prefill && reservesExecution(stream) && isLoadedChunkContext(stream)
               && stream->curBlocksNum() > 0;
    };
    const auto account_prompt = [&](const GenerateStreamPtr& stream) {
        const auto seq_len = prefillAdmissionSeqLen(stream, continuous_prefill);
        const auto rows    = static_cast<size_t>(continuous_prefill ? stream->maxBatchSize() : stream->currentBatchSize());
        schedule_runtime.admitted_prefill_token_size_with_cache += seq_len * rows;
        schedule_runtime.admitted_prefill_max_seq_len_with_cache =
            std::max(schedule_runtime.admitted_prefill_max_seq_len_with_cache, seq_len);
        schedule_runtime.admitted_prefill_sequence_count += rows;
    };
    bool       has_running_context = false;
    const auto account_progress    = [&](const GenerateStreamPtr& stream, bool continuation = false) {
        ++schedule_runtime.admitted_stream_count;
        if (!continuous_prefill) {
            account_prompt(stream);
        }
        if (stream->isContextStream()) {
            schedule_runtime.admitted_prefill_token_size_without_cache += prefillQueryTokens(stream, continuous_prefill);
            has_running_context |= stream->getStatus() == StreamState::RUNNING;
        }
        if (stream->isContextStream() && !continuation) {
            ++last_admitted_context_batch_size_;
            last_admitted_context_token_size_ += stream->contextLength();
        }
    };
    if (continuous_prefill) {
        // Prepared loads hold their prompt KV and request reservations across rounds.
        for (const auto& stream : running_streams_) {
            reserve_request(stream);
            if (stream->isContextStream() && reservesExecution(stream)) {
                account_prompt(stream);
                account_progress(stream, /*continuation=*/true);
            }
        }
        for (const auto& stream : loading_cache_streams_) {
            reserve_request(stream);
            if (stream->isContextStream() && reservesExecution(stream)) {
                account_prompt(stream);
            }
        }
        auto& compute_tokens = schedule_runtime.admitted_prefill_token_size_without_cache;
        compute_tokens       = std::min(compute_tokens, prefill_chunk_query_limit_);
        for (const auto& stream : pending_decode_streams_) {
            reserve_request(stream);
        }
        for (const auto& group : loading_cache_group_queue_) {
            for (const auto& stream : group) {
                reserve_request(stream);
            }
        }
        for (const auto& group : waiting_group_queue_) {
            for (const auto& stream : group) {
                if (stream->hasEvent(StreamEvents::CanRun)
                    && (stream->hasEvent(StreamEvents::LoadInitiated) || stream->curBlocksNum() > 0)) {
                    reserve_request(stream);
                }
            }
        }
        for (const auto& stream : waiting_streams) {
            if (has_reservation(stream)) {
                account_prompt(stream);
                // Cache completion clears CanRun before the request rejoins WAITING.
                reserve_request(stream);
            }
        }
        capture_execution_mode(loading_cache_streams_);
        capture_execution_mode(waiting_streams);
    }
    for (const auto& stream : already_admitted_streams) {
        if (stream && stream->getStatus() == StreamState::RUNNING) {
            reserve_request(stream);
            if (continuous_prefill) {
                account_prompt(stream);
            }
            account_progress(stream);
        }
    }

    const auto update_waiting_queue = [&](auto waiter, StreamState state, StreamState new_state) {
        if (new_state != state) {
            const auto& stream = *waiter;
            addStreamToNewState(stream, new_state);
            if (!reservesExecution(stream)) {
                reserved_requests.erase(stream.get());
            }
            waiting_streams.erase(waiter);
        }
    };
    for (auto it = waiting_streams.begin(); it != waiting_streams.end();) {
        auto  current = it++;
        auto& stream  = *current;

        if (continuous_prefill ? stream->checkTimeoutAndHasError() : stream->hasError()) {
            reserved_requests.erase(stream.get());
            const auto state = stream->getStatus();
            update_waiting_queue(current, state, stream->moveToNext());
            continue;
        }

        // Once an older waiter is blocked, drain existing reservations before admitting newer work.
        const bool already_reserved = has_reservation(stream);
        if (prepared_only && !already_reserved) {
            continue;
        }
        if (continuous_prefill && !already_reserved && stream->isContextStream()
            && !fitsPrefillTokenLimits(ScheduleRuntime{}, stream, true)) {
            const auto state     = stream->getStatus();
            const auto kv_tokens = prefillAdmissionSeqLen(stream, true) * stream->maxBatchSize();
            auto       limits    = "max_batch_tokens_size=" + std::to_string(max_batch_tokens_size_);
            if (max_batch_kv_len_ > 0) {
                limits += ", max_batch_kv_len=" + std::to_string(max_batch_kv_len_);
            }
            stream->reportError(ErrorCode::INVALID_PARAMS,
                                "input len " + std::to_string(stream->inputLength()) + " with batch token cost "
                                    + std::to_string(kv_tokens) + " cannot fit " + limits
                                    + " in an empty prefill batch");
            update_waiting_queue(current, state, stream->moveToNext());
            continue;
        }

        const bool mode_mismatch =
            execution_mode_stream && isPrefillOnly(execution_mode_stream) != isPrefillOnly(stream);
        const bool compute_quota_reached =
            max_batch_tokens_without_cache_ > 0
            && schedule_runtime.admitted_prefill_token_size_without_cache >= max_batch_tokens_without_cache_;
        const bool already_inited_kv = stream->curBlocksNum() > 0;
        const bool kv_stream_limit_reached =
            max_inited_kv_cache_streams_ > 0 && !already_inited_kv
            && inited_kv_streams + schedule_runtime.newly_inited_kv_streams >= max_inited_kv_cache_streams_;
        if (mode_mismatch || compute_quota_reached || kv_stream_limit_reached) {
            prepared_only = prepared_only || continuous_prefill;
            continue;
        }

        bool fits_batch;
        if (can_top_up && stream->chunkedPrefillEnabled() && stream->isContextStream()) {
            // Reserve KV and workspace for loads, but count only runnable contexts
            // against single-prefill execution.
            const auto requested = reserved_requests.count(stream.get()) == 0 ? 1u : 0u;
            fits_batch = reserved_requests.size() + requested <= max_generate_batch_size_
                         && (!force_single_prefill_ || !has_running_context)
                         && fitsPrefillTokenLimits(schedule_runtime, stream, true, already_reserved);
        } else {
            fits_batch = evaluateRunningBatch(schedule_runtime, stream);
        }
        bool newly_reserved = false;
        if (!fits_batch || !stream->streamCacheResource().reserveLinearReplaySlot(&newly_reserved)) {
            prepared_only = prepared_only || continuous_prefill;
            continue;
        }

        const auto state                 = stream->getStatus();
        const bool load_initiated_before = stream->hasEvent(StreamEvents::LoadInitiated);
        // CanRun can predate FIFO admission on PD Decode streams. Advance only after this round's checks.
        if (!stream->hasEvent(StreamEvents::CanRun)) {
            stream->reportEvent(StreamEvents::CanRun);
        }

        const auto new_state           = stream->moveToNext();
        const bool kv_initialized      = !already_inited_kv && stream->curBlocksNum() > 0;
        const bool load_initiated      = !load_initiated_before && stream->hasEvent(StreamEvents::LoadInitiated);
        const bool scheduling_progress = new_state == StreamState::RUNNING || new_state == StreamState::LOADING_CACHE
                                         || (new_state == StreamState::WAITING && (kv_initialized || load_initiated));

        if (newly_reserved && !scheduling_progress) {
            stream->streamCacheResource().releaseUnusedLinearReplaySlot();
        }
        if (scheduling_progress) {
            reserve_request(stream);
            // A failed KV allocation must not pin the execution mode.
            if (!execution_mode_stream) {
                execution_mode_stream = stream;
            }
            if (continuous_prefill && !already_reserved) {
                account_prompt(stream);
            }
            account_progress(stream);
            schedule_runtime.newly_inited_kv_streams += kv_initialized;
        } else if (continuous_prefill && new_state == StreamState::WAITING && !stream->hasError()) {
            prepared_only = true;
        }

        update_waiting_queue(current, state, new_state);
    }
}

void FIFOScheduler::advanceLoadingGroup(StreamGroup& group) {
    for (auto it = group.begin(); it != group.end();) {
        auto state = (*it)->moveToNext();
        // Cache completion returns to WAITING, but this group already owns its admission.
        // Resume it immediately so a ready group does not consume another scheduling round.
        if (state == StreamState::WAITING) {
            state = (*it)->moveToNext();
        }
        if (state == StreamState::FINISHED) {
            it = group.erase(it);
            continue;
        }
        ++it;
    }
}

void FIFOScheduler::moveGroupToNewStreams(StreamGroup& group) {
    for (auto it = group.begin(); it != group.end();) {
        accountBatchMetrics(*it);
        new_streams_.splice(new_streams_.end(), group, it++);
    }
}

void FIFOScheduler::moveGroupToAllocatingGroup(StreamGroup& group) {
    loading_cache_group_queue_.push_back(std::move(group));
}

void FIFOScheduler::dispatchPreparedGroup(StreamGroup& group) {
    const bool all_running = std::all_of(
        group.begin(), group.end(), [](const auto& stream) { return stream->getStatus() == StreamState::RUNNING; });
    if (all_running) {
        moveGroupToNewStreams(group);
    } else {
        moveGroupToAllocatingGroup(group);
    }
}

void FIFOScheduler::evaluateLoadingCacheGroupQueue() {
    if (loading_cache_group_queue_.empty()) {
        return;
    }

    auto& group = loading_cache_group_queue_.front();
    advanceLoadingGroup(group);
    if (group.empty()) {
        loading_cache_group_queue_.pop_front();
        return;
    }
    if (std::any_of(group.begin(), group.end(), [](const auto& stream) {
            return stream->getStatus() != StreamState::RUNNING;
        })) {
        return;
    }
    if (!running_streams_.empty() || !new_streams_.empty()) {
        return;
    }

    moveGroupToNewStreams(group);
    loading_cache_group_queue_.pop_front();
}

bool FIFOScheduler::loadingGroupReady() const {
    return !loading_cache_group_queue_.empty() && !loading_cache_group_queue_.front().empty()
           && std::all_of(loading_cache_group_queue_.front().begin(),
                          loading_cache_group_queue_.front().end(),
                          [](const auto& stream) { return stream->getStatus() == StreamState::RUNNING; });
}

void FIFOScheduler::evaluateWaitingGroupQueue() {
    if (!running_streams_.empty() || !new_streams_.empty() || !loading_cache_group_queue_.empty()
        || waiting_group_queue_.empty()) {
        return;
    }

    // Evaluate at most one waiting group per scheduling round.
    auto&        group         = waiting_group_queue_.front();
    const size_t original_size = group.size();
    for (auto it = group.begin(); it != group.end();) {
        if ((*it)->hasError()) {
            (*it)->moveToNext();
            it = group.erase(it);
        } else {
            ++it;
        }
    }
    if (group.empty()) {
        waiting_group_queue_.pop_front();
        return;
    }

    StreamGroup  admitted_streams;
    const size_t inited_kv_streams       = max_inited_kv_cache_streams_ > 0 ? countInitedKVCacheStreams() : 0;
    size_t       newly_inited_kv_streams = 0;
    for (auto it = group.begin(); it != group.end();) {
        auto       current           = it++;
        auto&      stream            = *current;
        const bool already_inited_kv = stream->curBlocksNum() > 0;
        if (max_inited_kv_cache_streams_ > 0 && !already_inited_kv
            && inited_kv_streams + newly_inited_kv_streams >= max_inited_kv_cache_streams_) {
            continue;
        }
        bool newly_reserved = false;
        if (!evaluateRunningBatch(admitted_streams, stream)
            || !stream->streamCacheResource().reserveLinearReplaySlot(&newly_reserved)) {
            continue;
        }

        if (!stream->hasEvent(StreamEvents::CanRun)) {
            stream->reportEvent(StreamEvents::CanRun);
        }
        const auto state = stream->moveToNext();
        if (newly_reserved && state == StreamState::WAITING) {
            stream->streamCacheResource().releaseUnusedLinearReplaySlot();
        }
        if (!already_inited_kv && stream->curBlocksNum() > 0) {
            ++newly_inited_kv_streams;
        }
        if (state == StreamState::FINISHED) {
            group.erase(current);
            continue;
        }
        if (state == StreamState::WAITING) {
            // Keep unresolved members in the residual group and continue the
            // stable scan. This is normally a retryable KV shortage; a DECODE
            // stream can also need one more state-machine transition after its
            // first successful allocation.
            continue;
        }
        RTP_LLM_CHECK_WITH_INFO(state == StreamState::RUNNING || state == StreamState::LOADING_CACHE,
                                "group stream must be RUNNING or LOADING_CACHE after scheduler admission");
        admitted_streams.splice(admitted_streams.end(), group, current);
    }

    if (group.empty()) {
        waiting_group_queue_.pop_front();
        if (admitted_streams.empty()) {
            return;
        }
        dispatchPreparedGroup(admitted_streams);
        return;
    }

    if (!admitted_streams.empty()) {
        RTP_LLM_LOG_DEBUG("group partially admitted; keeping residual group at queue head: "
                          "original=%zu admitted=%zu deferred=%zu",
                          original_size,
                          admitted_streams.size(),
                          group.size());
        dispatchPreparedGroup(admitted_streams);
        pending_group_fallback_count_.fetch_add(1, std::memory_order_relaxed);
    }
}

bool FIFOScheduler::partitionChunkContinuations(bool has_waiting_prefill) {
    refreshAndReapTerminalStreams(running_streams_);
    const bool has_context =
        has_waiting_prefill || std::any_of(running_streams_.begin(), running_streams_.end(), [](const auto& stream) {
            return stream->isContextStream();
        });

    const bool park_pd_handoffs = usesChunkedPrefillAdmission();
    for (auto it = running_streams_.begin(); it != running_streams_.end();) {
        auto current = it++;
        if (!(*current)->isContextStream() && (has_context || (park_pd_handoffs && (*current)->queryPdSep()))) {
            pending_decode_streams_.splice(pending_decode_streams_.end(), running_streams_, current);
        }
    }
    if (has_context) {
        return false;
    }

    // A remote handoff retains its KV and request reservations until GenerateDone.
    // Only local fallback streams have decode work to return to the executor.
    bool       restored        = false;
    const auto insertion_point = running_streams_.begin();
    for (auto it = pending_decode_streams_.begin(); it != pending_decode_streams_.end();) {
        auto current = it++;
        if (!park_pd_handoffs || !(*current)->queryPdSep()) {
            running_streams_.splice(insertion_point, pending_decode_streams_, current);
            restored = true;
        }
    }
    return restored;
}

bool FIFOScheduler::canCoalescePendingChunkLoad() const {
    if (stop_ || active_admission_lane_ != AdmissionLane::NORMAL || !usesChunkedPrefillAdmission()
        || running_streams_.empty() || loading_cache_streams_.empty() || force_single_prefill_) {
        return false;
    }

    // Mirror selectPrefillPrefix without assigning grants or advancing streams.
    int64_t budget_left   = prefill_chunk_size_;
    size_t  valid_running = 0;
    for (const auto& stream : running_streams_) {
        if (!stream || stream->hasError() || stream->hasEvent(StreamEvents::GenerateDone)) {
            continue;
        }
        if (!stream->chunkedPrefillEnabled() || !stream->isContextStream()) {
            return false;
        }
        const int64_t rows       = stream->currentBatchSize();
        const int64_t reuse      = stream->reuseLength();
        const int64_t remaining  = static_cast<int64_t>(stream->seqLength()) - reuse;
        const int64_t block_size = stream->seqSizePerBlock();
        if (rows <= 0 || remaining <= 0 || block_size <= 0 || reuse < 0 || reuse % block_size != 0) {
            continue;
        }
        const int64_t grant = computeChunkGrant(budget_left, rows, remaining, block_size);
        if (grant <= 0 || grant < remaining) {
            return false;
        }
        ++valid_running;
        budget_left -= grant * rows;
    }
    if (valid_running == 0 || budget_left <= 0) {
        return false;
    }

    ScheduleRuntime                           runtime;
    std::unordered_set<const GenerateStream*> reserved_requests;
    const auto                                reserve_request = [&](const GenerateStreamPtr& stream) {
        if (stream && reservesExecution(stream)) {
            reserved_requests.insert(stream.get());
        }
    };
    const auto account_prompt = [&](const GenerateStreamPtr& stream) {
        const auto seq_len = prefillAdmissionSeqLen(stream, true);
        const auto rows    = static_cast<size_t>(stream->maxBatchSize());
        runtime.admitted_prefill_token_size_with_cache += seq_len * rows;
        runtime.admitted_prefill_max_seq_len_with_cache =
            std::max(runtime.admitted_prefill_max_seq_len_with_cache, seq_len);
        runtime.admitted_prefill_sequence_count += rows;
    };
    for (const auto& stream : running_streams_) {
        reserve_request(stream);
        if (stream && stream->isContextStream() && reservesExecution(stream)) {
            account_prompt(stream);
            ++runtime.admitted_stream_count;
            runtime.admitted_prefill_token_size_without_cache += prefillQueryTokens(stream, true);
        }
    }
    runtime.admitted_prefill_token_size_without_cache =
        std::min(runtime.admitted_prefill_token_size_without_cache, prefill_chunk_query_limit_);
    for (const auto& stream : loading_cache_streams_) {
        reserve_request(stream);
        if (stream && stream->isContextStream() && reservesExecution(stream)) {
            account_prompt(stream);
        }
    }
    for (const auto& stream : pending_decode_streams_) {
        reserve_request(stream);
    }
    for (const auto& group : loading_cache_group_queue_) {
        for (const auto& stream : group) {
            reserve_request(stream);
        }
    }
    for (const auto& group : waiting_group_queue_) {
        for (const auto& stream : group) {
            if (stream->hasEvent(StreamEvents::CanRun)
                && (stream->hasEvent(StreamEvents::LoadInitiated) || stream->curBlocksNum() > 0)) {
                reserve_request(stream);
            }
        }
    }
    for (const auto& stream : waiting_streams_) {
        if (stream && reservesExecution(stream) && isLoadedChunkContext(stream) && stream->curBlocksNum() > 0) {
            reserve_request(stream);
            account_prompt(stream);
        }
    }
    if (reserved_requests.size() > max_generate_batch_size_
        || (max_batch_tokens_without_cache_ > 0
            && runtime.admitted_prefill_token_size_without_cache >= max_batch_tokens_without_cache_)) {
        return false;
    }

    for (const auto& stream : loading_cache_streams_) {
        if (!stream || stream->hasError() || !reservesExecution(stream) || !stream->chunkedPrefillEnabled()
            || !stream->isContextStream() || isPrefillOnly(running_streams_.front()) != isPrefillOnly(stream)) {
            continue;
        }
        // Its prompt KV and request slot are already reserved, just as they are
        // when admitWaitingStreams restores a completed cache load.
        if (fitsPrefillTokenLimits(runtime, stream, true, /*already_accounted=*/true)) {
            return true;
        }
    }
    return false;
}

void FIFOScheduler::waitForPendingChunkLoad(unique_lock<mutex>& lock, bool group_barrier, bool& admitted_from_waiting) {
    if (chunked_prefill_load_wait_timeout_ <= std::chrono::milliseconds::zero() || !usesChunkedPrefillAdmission()
        || running_streams_.empty() || !running_streams_.front()->isContextStream() || loading_cache_streams_.empty()) {
        return;
    }
    running_streams_.sort(earlierEnqueueTime);
    if (!canCoalescePendingChunkLoad()) {
        return;
    }

    RTP_LLM_PROFILE_SCOPE("scheduler.fifo.wait_pending_chunk_load");
    const auto deadline = std::chrono::steady_clock::now() + chunked_prefill_load_wait_timeout_;
    while (!stop_ && std::chrono::steady_clock::now() < deadline) {
        if (!schedule_trigger_) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                break;
            }
            const auto wait_slice =
                std::min<std::chrono::nanoseconds>(chunked_prefill_load_poll_interval_, deadline - now);
            cond_.wait_for(lock, wait_slice, [this] { return stop_.load() || schedule_trigger_; });
            if (stop_) {
                break;
            }
        }

        const bool triggered = schedule_trigger_;
        schedule_trigger_    = false;

        group_barrier = group_barrier || loadingGroupReady() || !waiting_group_queue_.empty();
        if (group_barrier) {
            prefer_group_next_ = true;
        }

        const size_t moved_loads = evaluateAndUpdateStreams(loading_cache_streams_);
        refreshAndReapTerminalStreams(pending_decode_streams_);
        const bool has_requeued =
            moved_loads > 0 && std::any_of(waiting_streams_.begin(), waiting_streams_.end(), [](const auto& stream) {
                return stream && !stream->hasError() && isLoadedChunkContext(stream);
            });
        partitionChunkContinuations(/*has_waiting_prefill=*/has_requeued || !loading_cache_streams_.empty());

        if (moved_loads > 0 || (triggered && !group_barrier && !waiting_streams_.empty())) {
            const size_t  waiting_before   = waiting_streams_.size();
            const int64_t saved_batch_size = last_admitted_context_batch_size_;
            const int64_t saved_token_size = last_admitted_context_token_size_;
            admitWaitingStreams(waiting_streams_, new_streams_, /*prepared_only=*/group_barrier);
            last_admitted_context_batch_size_ += saved_batch_size;
            last_admitted_context_token_size_ += saved_token_size;
            if (waiting_streams_.size() < waiting_before) {
                admitted_from_waiting = true;
            }
            if (!new_streams_.empty()) {
                running_streams_.insert(running_streams_.end(), new_streams_.begin(), new_streams_.end());
                new_streams_.clear();
            }
            if (has_requeued) {
                partitionChunkContinuations();
            }
        }

        if (!running_streams_.empty() && running_streams_.front()->isContextStream()) {
            running_streams_.sort(earlierEnqueueTime);
        }
        if (!canCoalescePendingChunkLoad()) {
            break;
        }
    }

    if (running_streams_.empty() || !running_streams_.front()->isContextStream()) {
        if (partitionChunkContinuations()) {
            evaluateAndUpdateStreams(running_streams_);
        }
    }
}

absl::StatusOr<ScheduleOutput> FIFOScheduler::schedule() {
    unique_lock<mutex> lock(lock_);
    const bool         pending_handoff = usesChunkedPrefillAdmission() && !pending_decode_streams_.empty();
    if (need_fill_fake_stream_ || !loading_cache_streams_.empty() || !loading_cache_group_queue_.empty()
        || !waiting_group_queue_.empty() || pending_handoff) {
        cond_.wait_for(lock, std::chrono::milliseconds(10), [this] { return waitPredicate(); });
    } else if (!waiting_streams_.empty()) {
        // No running work can release capacity. Poll PD-held block releases without turning a
        // large retryable queue into a tight malloc/eviction loop.
        cond_.wait_for(lock, std::chrono::milliseconds(100), [this] { return waitPredicate(); });
    } else {
        cond_.wait(lock, [this] { return waitPredicate(); });
    }

    schedule_trigger_                 = false;
    last_admitted_context_batch_size_ = 0;
    last_admitted_context_token_size_ = 0;
    last_waiting_oldest_age_us_       = 0;

    const auto has_waiting_chunk = [this](bool waiting_queue_grew) {
        if (active_admission_lane_ == AdmissionLane::GROUP) {
            return false;
        }
        const bool continuous_prefill = usesChunkedPrefillAdmission();
        if (!continuous_prefill && !waiting_queue_grew) {
            return false;
        }
        return std::any_of(waiting_streams_.begin(), waiting_streams_.end(), [&](const auto& stream) {
            return isLoadedChunkContext(stream)
                   && (continuous_prefill ? reservesExecution(stream) : stream->hasEvent(StreamEvents::CanRun));
        });
    };

    // A running explicit group owns the execution boundary. Leave ordinary loads queued until it drains.
    const size_t waiting_size_before_cache_update = waiting_streams_.size();
    if (running_streams_.empty() || active_admission_lane_ != AdmissionLane::GROUP) {
        evaluateAndUpdateStreams(loading_cache_streams_);
    }
    bool has_requeued_prefill_stream = has_waiting_chunk(waiting_streams_.size() > waiting_size_before_cache_update);
    // Park Decode before growing KV when a loaded context needs to rejoin this round.
    refreshAndReapTerminalStreams(pending_decode_streams_);
    if (prefill_chunk_size_ > 0 || has_requeued_prefill_stream) {
        partitionChunkContinuations(has_requeued_prefill_stream);
    }
    if (!has_requeued_prefill_stream) {
        evaluateAndUpdateStreams(running_streams_);
    }

    const size_t waiting_size_before_admission = waiting_streams_.size();

    if (running_streams_.empty()) {
        active_admission_lane_ = AdmissionLane::NONE;
    }

    // Advance the group-loading lane first. It can publish to new_streams_ only
    // when the current execution batch is empty, so a ready explicit group
    // owns that boundary without being mixed with ordinary work.
    evaluateLoadingCacheGroupQueue();
    if (!new_streams_.empty()) {
        active_admission_lane_ = AdmissionLane::GROUP;
        prefer_group_next_     = false;
    } else if (!running_streams_.empty()) {
        if (active_admission_lane_ == AdmissionLane::NONE) {
            // Defensive fallback for schedulers restored with an already
            // populated running list.
            active_admission_lane_ = AdmissionLane::NORMAL;
        }
        const bool group_barrier = loadingGroupReady() || !waiting_group_queue_.empty();
        if (active_admission_lane_ == AdmissionLane::NORMAL) {
            // Ordinary streams already loading cache belong to the active
            // NORMAL lane. Always advance them; a group arriving later is the
            // barrier for new waiting streams, not for already-owned work.
            evaluateAndUpdateStreams(loading_cache_streams_);
            if (has_waiting_chunk(/*waiting_queue_grew=*/false)) {
                partitionChunkContinuations(/*has_waiting_prefill=*/true);
                has_requeued_prefill_stream = true;
            }
            if (group_barrier) {
                prefer_group_next_ = true;
            }
            if (!group_barrier || usesChunkedPrefillAdmission()) {
                admitWaitingStreams(waiting_streams_, new_streams_, /*prepared_only=*/group_barrier);
            }
        }
    } else {
        // Poll cache loads that were admitted by the NORMAL lane before choosing
        // the next empty-batch owner. A completed load must take this boundary by
        // itself; otherwise dispatching a group below would mix the two lanes in
        // one scheduler result. A still-pending load does not block an executable
        // group, so cache I/O cannot starve group traffic.
        evaluateAndUpdateStreams(loading_cache_streams_);
        const bool has_waiting_group = !waiting_group_queue_.empty();
        if (!new_streams_.empty()) {
            active_admission_lane_ = AdmissionLane::NORMAL;
            prefer_group_next_     = has_waiting_group;
            if (!has_waiting_group) {
                // With no group boundary to protect, ordinary cache completions
                // and ordinary waiters are the same lane and may batch together.
                admitWaitingStreams(waiting_streams_, new_streams_);
            }
        }

        const bool has_normal_waiting = !waiting_streams_.empty();

        if (!new_streams_.empty()) {
            // The completed ordinary loads above own this execution boundary.
        } else if (has_waiting_group && (prefer_group_next_ || !has_normal_waiting)) {
            evaluateWaitingGroupQueue();
            if (!new_streams_.empty()) {
                active_admission_lane_ = AdmissionLane::GROUP;
                prefer_group_next_     = false;
            } else {
                // The attempted group produced no executable work. Ordinary
                // loads were already polled above; admit an ordinary waiter so
                // it can release any inited-KV slot blocking the group.
                admitWaitingStreams(waiting_streams_, new_streams_);
                if (!new_streams_.empty()) {
                    active_admission_lane_ = AdmissionLane::NORMAL;
                    prefer_group_next_     = true;
                }
            }
        } else {
            // This round has explicitly selected the NORMAL lane. Advance its
            // waiters after polling cache completions above; a queued group is
            // the barrier for the *next* execution boundary.
            admitWaitingStreams(waiting_streams_, new_streams_);
            if (!new_streams_.empty()) {
                active_admission_lane_ = AdmissionLane::NORMAL;
                prefer_group_next_     = has_waiting_group;
            } else if (has_waiting_group) {
                // Normal streams may all be blocked on KV or cache loading. No
                // normal stream entered the execution batch, so trying one
                // explicit group here preserves isolation while avoiding
                // head-of-line deadlock between the two lanes.
                evaluateWaitingGroupQueue();
                if (!new_streams_.empty()) {
                    active_admission_lane_ = AdmissionLane::GROUP;
                    prefer_group_next_     = false;
                }
            }
        }
    }
    running_streams_.insert(running_streams_.end(), new_streams_.begin(), new_streams_.end());
    new_streams_.clear();
    bool admitted_from_waiting = waiting_streams_.size() < waiting_size_before_admission;
    if (active_admission_lane_ == AdmissionLane::NORMAL) {
        waitForPendingChunkLoad(lock, loadingGroupReady() || !waiting_group_queue_.empty(), admitted_from_waiting);
    }
    updateCacheExposedWait();

    // If streams were scheduled, trigger next scheduling round
    if (admitted_from_waiting) {
        schedule_trigger_ = true;
    }

    if (has_requeued_prefill_stream) {
        // Partition after load-done streams rejoin so final-prefill streams cannot grow decode KV
        // or hide context streams behind a decode row.
        partitionChunkContinuations();
        if (!running_streams_.empty() && !running_streams_.front()->isContextStream()) {
            evaluateAndUpdateStreams(running_streams_);
        }
    }

    if (prefill_chunk_size_ > 0 && !running_streams_.empty() && running_streams_.front()->isContextStream()) {
        if (usesChunkedPrefillAdmission()) {
            // A newer request may have become ready while an older one loaded its cache.
            running_streams_.sort(earlierEnqueueTime);
        }
        auto prefill_batch = selectPrefillPrefix(running_streams_);
        if (!prefill_batch.empty()) {
            reportMetrics();
            last_schedule_time_ = autil::TimeUtility::currentTimeInMilliSeconds();
            return ScheduleOutput{std::move(prefill_batch)};
        }
        // All context candidates were terminal/invalid. Restore any deferred decode work now.
        if (partitionChunkContinuations()) {
            evaluateAndUpdateStreams(running_streams_);
        }
    }

    reportMetrics();
    last_schedule_time_ = autil::TimeUtility::currentTimeInMilliSeconds();
    return ScheduleOutput{running_streams_};
}

void FIFOScheduler::updateCacheExposedWait() {
    // Measure scheduler-observed stalls between batches, after both lanes had
    // a chance to provide runnable work. A group parked here may already be ready.
    const bool waiting_for_cache =
        running_streams_.empty()
        && (!loading_cache_streams_.empty()
            || (!loading_cache_group_queue_.empty()
                && std::any_of(loading_cache_group_queue_.front().begin(),
                               loading_cache_group_queue_.front().end(),
                               [](const auto& stream) { return stream->getStatus() == StreamState::LOADING_CACHE; })));
    if (telemetry::TelemetryRuntime::isActive()) {
        const auto observation_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        // When ordinary or group waiters also remain, an empty batch has more
        // than one possible blocker; do not attribute that interval to cache.
        const bool cache_only_stall =
            waiting_for_cache && waiting_streams_.empty() && waiting_group_queue_.empty() && !need_fill_fake_stream_;
        const auto observe_stream = [cache_only_stall, observation_time_us](const GenerateStreamPtr& stream) {
            if (!stream->isContextStream() || stream->getStatus() != StreamState::LOADING_CACHE) {
                return;
            }
            if (cache_only_stall) {
                stream->startCacheExposedWait(observation_time_us);
            } else {
                stream->endCacheExposedWait(observation_time_us);
            }
        };
        for (const auto& stream : loading_cache_streams_) {
            observe_stream(stream);
        }
        if (!loading_cache_group_queue_.empty()) {
            for (const auto& stream : loading_cache_group_queue_.front()) {
                observe_stream(stream);
            }
        }
    }
}

int64_t FIFOScheduler::waitingStreamsSize() {
    std::lock_guard<mutex> lock(lock_);
    return waiting_streams_.size() + groupQueueStreamsSize(waiting_group_queue_);
}

std::vector<EngineScheduleInfo::TaskInfo> FIFOScheduler::waitingTaskList() {
    std::lock_guard<mutex> lock(lock_);
    waiting_task_list_.clear();
    waiting_task_list_.reserve(waiting_streams_.size() + groupQueueStreamsSize(waiting_group_queue_));
    appendTaskInfos(waiting_task_list_, waiting_streams_);
    for (const auto& group : waiting_group_queue_) {
        appendTaskInfos(waiting_task_list_, group);
    }
    return waiting_task_list_;
}

}  // namespace rtp_llm
