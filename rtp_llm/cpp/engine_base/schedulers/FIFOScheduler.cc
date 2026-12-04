#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/models/context_parallel/ZigzagTokenLayout.h"
#include "rtp_llm/cpp/telemetry/TelemetryRuntime.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

#include <algorithm>
#include <chrono>
#include <iterator>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>

using namespace std;
namespace rtp_llm {

namespace {

constexpr size_t kDefaultPrefillLoadBudgetBatches = 4;
constexpr size_t kPrefillLoadQueryBudgetChunks    = 2;
// A transfer may need short polling without retrying a full allocator on every poll.
constexpr auto kPrefillCapacityRetryInterval = std::chrono::milliseconds(100);
constexpr auto kPrefillMetricsInterval       = std::chrono::milliseconds(20);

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

bool needsLocalContinuation(const GenerateStreamPtr& stream) {
    return !stream->queryPdSep() && stream->generateConfig()->max_new_tokens > 1;
}

bool waitingForPrefillKv(const GenerateStreamPtr& stream, StreamState state) {
    return state == StreamState::WAITING && stream->isContextStream() && stream->hasEvent(StreamEvents::CanRun)
           && !stream->hasEvent(StreamEvents::LoadInitiated);
}

}  // namespace

FIFOScheduler::FIFOScheduler(const RuntimeConfig&                   runtime_config,
                             const ModelConfig&                     model_config,
                             const PDSepConfig&                     pd_sep_config,
                             const ParallelismConfig&               parallelism_config,
                             const std::shared_ptr<KVCacheManager>& cache_manager,
                             const kmonitor::MetricsReporterPtr     metrics_reporter,
                             const int                              max_score_len):
    FIFOSchedulerBase(runtime_config, model_config, pd_sep_config, parallelism_config, cache_manager, metrics_reporter),
    prefill_async_scheduling_(pd_sep_config.role_type == RoleType::PREFILL
                              && runtime_config.fifo_scheduler_config.prefill_async_scheduling),
    max_batch_kv_len_(static_cast<size_t>(std::max<int64_t>(runtime_config.fifo_scheduler_config.max_batch_kv_len, 0))),
    max_batch_tokens_without_cache_(
        static_cast<size_t>(std::max<int64_t>(runtime_config.fifo_scheduler_config.max_batch_tokens_without_cache, 0))),
    prefill_cp_size_(parallelism_config.prefill_cp_config.is_enabled() ?
                         static_cast<size_t>(std::max<int64_t>(parallelism_config.tp_size, 1)) :
                         1),
    prefill_chunk_query_limit_(
        pd_sep_config.role_type == RoleType::PREFILL && prefill_chunk_size_ > 0 && prefill_cp_size_ > 1
                && parallelism_config.dp_size == 1 && parallelism_config.prefill_cp_config.preserve_tp_layout ?
            paddedChunkQueryLimit(
                prefill_chunk_size_, prefill_cp_size_, runtime_config.fifo_scheduler_config.max_context_batch_size) :
            static_cast<size_t>(std::max<int64_t>(prefill_chunk_size_, 0))) {
    cache_load_wakeup_->owner = this;
    if (prefill_async_scheduling_) {
        RTP_LLM_LOG_INFO("Prefill pipeline load residency limit: %zu streams", prefillLoadStreamLimit());
    }
    RTP_LLM_LOG_INFO("max_generate_batch_size is [%zu], max_batch_tokens_size is [%zu], "
                     "max_batch_tokens_without_cache is [%zu], cp_force_single_prefill is [%d], "
                     "prefill_cp_size is [%zu], max_inited_kv_cache_streams is [%zu], "
                     "prefill_async_scheduling is [%d]",
                     max_generate_batch_size_,
                     max_batch_tokens_size_,
                     max_batch_tokens_without_cache_,
                     force_single_prefill_,
                     prefill_cp_size_,
                     max_inited_kv_cache_streams_,
                     prefill_async_scheduling_);
}

FIFOScheduler::~FIFOScheduler() {
    (void)stop();
    (void)finalizeStop();
    {
        std::lock_guard<std::mutex> lock(cache_load_wakeup_->mutex);
        cache_load_wakeup_->owner = nullptr;
    }
    RTP_LLM_LOG_INFO("destory FIFOScheduler");
}

void FIFOScheduler::notifyCacheLoadCompleted() {
    // A cache completion can run while cancellation is waiting for that cache
    // under lock_. Never block its completion thread on the scheduler lock.
    std::unique_lock<std::mutex> lock(lock_, std::try_to_lock);
    if (lock.owns_lock()) {
        if (stop_) {
            return;
        }
        schedule_trigger_ = true;
    } else {
        scheduler_load_wakeup_requested_.store(true, std::memory_order_release);
    }
    cond_.notify_all();
}

void FIFOScheduler::cancelGroups(StreamGroupQueue& group_queue) {
    for (auto& group : group_queue) {
        cancelStreams(group);
    }
    group_queue.clear();
}

void FIFOScheduler::cancelExtraStreams() {
    cache_exposed_wait_start_.reset();
    cancelStreams(prefill_kv_waiting_streams_);
    cancelGroups(waiting_group_queue_);
    cancelGroups(loading_cache_group_queue_);
    cancelStreams(pending_decode_streams_);
}

bool FIFOScheduler::hasExtraStreams() const {
    return !waiting_group_queue_.empty() || !loading_cache_group_queue_.empty() || !pending_decode_streams_.empty()
           || !executing_prefill_streams_.empty() || pipeline_streams_ != 0 || prefill_load_reserved_ != 0
           || !prefill_kv_waiting_streams_.empty();
}

int64_t FIFOScheduler::extraOnflightStreams() const {
    return groupQueueStreamsSize(waiting_group_queue_) + groupQueueStreamsSize(loading_cache_group_queue_)
           + pending_decode_streams_.size() + executing_prefill_streams_.size() + pipeline_streams_
           + prefill_load_reserved_ + prefill_kv_waiting_streams_.size();
}

void FIFOScheduler::fillExtraMetrics(RtpLLMSchedulerMetricsCollector& collector) const {
    collector.running_stream_size += executing_prefill_streams_.size() + pipeline_streams_;
    collector.loading_cache_stream_size += prefill_loading_cache_streams_.size();
    const auto loading_reservations = std::min(prefill_load_reserved_, prefill_loading_cache_streams_.size());
    collector.wait_stream_size += prefill_load_reserved_ - loading_reservations;
    collector.wait_stream_size += groupQueueStreamsSize(waiting_group_queue_) + prefill_kv_waiting_streams_.size();
    collector.loading_cache_stream_size += groupQueueStreamsSize(loading_cache_group_queue_);
    collector.pending_decode_stream_size = pending_decode_streams_.size();
    collector.group_fallback_count       = pending_group_fallback_count_.exchange(0, std::memory_order_relaxed);
}

void FIFOScheduler::appendExtraRunningTaskList(std::vector<EngineScheduleInfo::TaskInfo>& task_list) const {
    appendTaskInfos(task_list, pending_decode_streams_);
    appendTaskInfos(task_list, executing_prefill_streams_);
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
        std::unique_lock<std::mutex> lock(lock_);
        if (pd_sep_config_.role_type == RoleType::PREFILL && stop_) {
            lock.unlock();
            for (const auto& stream : valid_streams) {
                stream->reportError(ErrorCode::CANCELLED, "scheduler stopped");
                stream->moveToNext();
            }
            return {std::vector<bool>(streams.size(), false), streams};
        }
        const auto enqueue_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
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
    const auto candidate_rows =
        already_accounted ?
            0 :
            static_cast<size_t>(continuous_prefill ? candidate->maxBatchSize() : candidate->currentBatchSize());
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
    const auto queries =
        paddedPrefillTokens(remaining, prefill_cp_size_) * static_cast<size_t>(stream->currentBatchSize());
    return std::min(queries, prefill_chunk_query_limit_);
}

size_t FIFOScheduler::prefillTokenCostWithoutCache(const GenerateStreamPtr& stream) const {
    return paddedPrefillTokens(stream->contextLength(), prefill_cp_size_)
           * static_cast<size_t>(stream->currentBatchSize());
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
    const auto count_inited = [this](const list<GenerateStreamPtr>& streams) {
        size_t count = 0;
        for (const auto& stream : streams) {
            // A deferred storage match may still be materializing the page table.
            if (stream
                && ((prefill_async_scheduling_ && stream->getStatus() == StreamState::LOADING_CACHE)
                    || stream->curBlocksNum() > 0)) {
                ++count;
            }
        }
        return count;
    };

    size_t count = count_inited(waiting_streams_) + count_inited(loading_cache_streams_)
                   + count_inited(cache_ready_streams_) + count_inited(running_streams_) + count_inited(new_streams_)
                   + count_inited(pending_decode_streams_) + executing_inited_kv_streams_ + pipeline_inited_streams_
                   + prefill_load_reserved_;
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
    const bool cache_load_completed = scheduler_load_wakeup_requested_.exchange(false, std::memory_order_acq_rel);
    const bool runnable_decode =
        usesChunkedPrefillAdmission() ? hasPendingLocalDecode() : !pending_decode_streams_.empty();
    return stop_ || schedule_trigger_ || !running_streams_.empty() || runnable_decode || cache_load_completed;
}

void FIFOScheduler::admitWaitingStreams(list<GenerateStreamPtr>&       waiting_streams,
                                        const list<GenerateStreamPtr>& already_admitted_streams,
                                        bool                           prepared_only,
                                        bool                           allow_admission) {
    RTP_LLM_PROFILE_FUNCTION();
    const bool continuous_prefill = usesChunkedPrefillAdmission();
    if (continuous_prefill) {
        // Drain already-owned Prefill work so a parked local Decode can resume.
        // Fresh admissions could otherwise keep context work alive indefinitely.
        prepared_only = prepared_only || hasPendingLocalDecode();
        // A completed cache load rejoins WAITING, but keeps its original FIFO
        // position instead of falling behind requests that arrived during I/O.
        if (&waiting_streams == &waiting_streams_ && !cache_ready_streams_.empty()) {
            waiting_streams.splice(waiting_streams.begin(), cache_ready_streams_);
        }
        waiting_streams.sort(earlierEnqueueTime);
    }

    last_admitted_context_batch_size_ = 0;
    last_admitted_context_token_size_ = 0;
    last_waiting_oldest_age_us_       = 0;
    const auto   now_us               = autil::TimeUtility::currentTimeInMicroSeconds();
    const size_t inited_kv_streams    = max_inited_kv_cache_streams_ > 0 ? countInitedKVCacheStreams() : 0;

    if (!continuous_prefill) {
        bool       has_execution_mode      = false;
        bool       scheduling_prefill_only = false;
        const auto capture_execution_mode  = [&](const list<GenerateStreamPtr>& streams) {
            if (has_execution_mode) {
                return;
            }
            const auto it = std::find_if(streams.begin(), streams.end(), [](const auto& stream) {
                return stream && stream->getStatus() == StreamState::RUNNING;
            });
            if (it != streams.end()) {
                has_execution_mode      = true;
                scheduling_prefill_only = isPrefillOnly(*it);
            }
        };
        capture_execution_mode(running_streams_);
        capture_execution_mode(already_admitted_streams);

        ScheduleRuntime schedule_runtime;
        for (const auto& stream : already_admitted_streams) {
            if (!stream || stream->getStatus() != StreamState::RUNNING) {
                continue;
            }
            ++schedule_runtime.admitted_stream_count;
            schedule_runtime.admitted_prefill_token_size_with_cache += prefillTokenCostWithCache(stream);
            schedule_runtime.admitted_prefill_max_seq_len_with_cache =
                std::max(schedule_runtime.admitted_prefill_max_seq_len_with_cache, prefillSeqLenWithCache(stream));
            schedule_runtime.admitted_prefill_sequence_count += static_cast<size_t>(stream->currentBatchSize());
            if (stream->isContextStream()) {
                ++last_admitted_context_batch_size_;
                last_admitted_context_token_size_ += stream->contextLength();
                const auto fresh = prefillTokenCostWithoutCache(stream);
                schedule_runtime.admitted_prefill_token_size_without_cache += fresh;
                schedule_runtime.forward_prefill_token_size_without_cache += fresh;
            }
        }

        for (auto* candidates : {&cache_ready_streams_, &waiting_streams}) {
            for (auto it = candidates->begin(); it != candidates->end();) {
                auto  current = it++;
                auto& stream  = *current;
                last_waiting_oldest_age_us_ =
                    std::max<int64_t>(last_waiting_oldest_age_us_, now_us - stream->schedulerEnqueueTimeUs());

                if (prefill_async_scheduling_ ? stream->checkTimeoutAndHasError() : stream->hasError()) {
                    auto state     = stream->getStatus();
                    auto new_state = stream->moveToNext();
                    if (new_state != state) {
                        addStreamToNewState(stream, new_state);
                        candidates->erase(current);
                    }
                    continue;
                }

                if (!allow_admission) {
                    continue;
                }

                const bool prefill_only = isPrefillOnly(stream);
                if (has_execution_mode && scheduling_prefill_only != prefill_only) {
                    continue;
                }

                // Stop admitting new work once the executable prefill batch reaches the uncached
                // token quota. Pending cache loads and waiters do not consume this quota.
                // Keep scanning so errored streams behind it can still be finalized.
                if (max_batch_tokens_without_cache_ > 0
                    && schedule_runtime.forward_prefill_token_size_without_cache >= max_batch_tokens_without_cache_) {
                    continue;
                }

                const bool already_inited_kv = stream->curBlocksNum() > 0;
                if (max_inited_kv_cache_streams_ > 0 && !already_inited_kv
                    && inited_kv_streams + schedule_runtime.newly_inited_kv_streams >= max_inited_kv_cache_streams_) {
                    continue;
                }

                bool newly_reserved = false;
                if (!evaluateRunningBatch(schedule_runtime, stream)
                    || !stream->streamCacheResource().reserveLinearReplaySlot(&newly_reserved)) {
                    continue;
                }

                const auto state                 = stream->getStatus();
                const bool load_initiated_before = stream->hasEvent(StreamEvents::LoadInitiated);
                if (!stream->hasEvent(StreamEvents::CanRun)) {
                    stream->reportEvent(StreamEvents::CanRun);
                }

                const auto new_state      = stream->moveToNext();
                const bool kv_initialized = !already_inited_kv && stream->curBlocksNum() > 0;
                const bool load_initiated = !load_initiated_before && stream->hasEvent(StreamEvents::LoadInitiated);
                const bool scheduling_progress =
                    new_state == StreamState::RUNNING || new_state == StreamState::LOADING_CACHE
                    || (new_state == StreamState::WAITING && (kv_initialized || load_initiated));

                if (newly_reserved && !scheduling_progress) {
                    stream->streamCacheResource().releaseUnusedLinearReplaySlot();
                }

                if (scheduling_progress) {
                    if (!has_execution_mode) {
                        has_execution_mode      = true;
                        scheduling_prefill_only = prefill_only;
                    }
                    ++schedule_runtime.admitted_stream_count;
                    schedule_runtime.admitted_prefill_token_size_with_cache += prefillTokenCostWithCache(stream);
                    schedule_runtime.admitted_prefill_max_seq_len_with_cache = std::max(
                        schedule_runtime.admitted_prefill_max_seq_len_with_cache, prefillSeqLenWithCache(stream));
                    schedule_runtime.admitted_prefill_sequence_count += static_cast<size_t>(stream->currentBatchSize());
                    if (kv_initialized) {
                        ++schedule_runtime.newly_inited_kv_streams;
                    }
                    if (stream->isContextStream()) {
                        ++last_admitted_context_batch_size_;
                        last_admitted_context_token_size_ += stream->contextLength();
                        const auto fresh = prefillTokenCostWithoutCache(stream);
                        schedule_runtime.admitted_prefill_token_size_without_cache += fresh;
                        if (new_state == StreamState::RUNNING) {
                            schedule_runtime.forward_prefill_token_size_without_cache += fresh;
                        }
                    }
                }

                if (new_state != state) {
                    addStreamToNewState(stream, new_state);
                    candidates->erase(current);
                }
            }
        }
        return;
    }

    if (!waiting_streams.empty()) {
        const auto oldest_enqueue_time_us =
            (*std::min_element(waiting_streams.begin(), waiting_streams.end(), earlierEnqueueTime))
                ->schedulerEnqueueTimeUs();
        last_waiting_oldest_age_us_ = std::max<int64_t>(0, now_us - oldest_enqueue_time_us);
    }

    const bool can_top_up = std::all_of(running_streams_.begin(), running_streams_.end(), [](const auto& stream) {
        return stream->chunkedPrefillEnabled() && stream->isContextStream();
    });
    GenerateStreamPtr execution_mode_stream;
    const auto        capture_execution_mode = [&](const list<GenerateStreamPtr>& streams) {
        if (execution_mode_stream) {
            return;
        }
        const auto it = std::find_if(streams.begin(), streams.end(), [](const auto& stream) {
            return stream && !stream->hasError()
                   && (stream->getStatus() == StreamState::RUNNING || stream->getStatus() == StreamState::LOADING_CACHE
                       || (stream->hasEvent(StreamEvents::LoadInitiated) && stream->curBlocksNum() > 0));
        });
        if (it != streams.end()) {
            execution_mode_stream = *it;
        }
    };
    capture_execution_mode(running_streams_);
    capture_execution_mode(already_admitted_streams);

    ScheduleRuntime                           schedule_runtime;
    std::unordered_set<const GenerateStream*> reserved_requests;
    const auto                                reserve_request = [&](const GenerateStreamPtr& stream) {
        if (reservesExecution(stream)) {
            reserved_requests.insert(stream.get());
        }
    };
    const auto has_reservation = [](const GenerateStreamPtr& stream) {
        return reservesExecution(stream) && isLoadedChunkContext(stream) && stream->curBlocksNum() > 0;
    };
    const auto account_prompt = [&](const GenerateStreamPtr& stream) {
        const auto seq_len = prefillAdmissionSeqLen(stream, true);
        const auto rows    = static_cast<size_t>(stream->maxBatchSize());
        schedule_runtime.admitted_prefill_token_size_with_cache += seq_len * rows;
        schedule_runtime.admitted_prefill_max_seq_len_with_cache =
            std::max(schedule_runtime.admitted_prefill_max_seq_len_with_cache, seq_len);
        schedule_runtime.admitted_prefill_sequence_count += rows;
    };
    bool       has_running_context = false;
    const auto account_progress    = [&](const GenerateStreamPtr& stream, bool continuation = false) {
        ++schedule_runtime.admitted_stream_count;
        if (stream->isContextStream()) {
            const auto queries = prefillQueryTokens(stream, true);
            schedule_runtime.admitted_prefill_token_size_without_cache += queries;
            if (stream->getStatus() == StreamState::RUNNING) {
                schedule_runtime.forward_prefill_token_size_without_cache += queries;
                has_running_context = true;
            }
        }
        if (stream->isContextStream() && !continuation) {
            ++last_admitted_context_batch_size_;
            last_admitted_context_token_size_ += stream->contextLength();
        }
    };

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
    schedule_runtime.admitted_prefill_token_size_without_cache =
        std::min(schedule_runtime.admitted_prefill_token_size_without_cache, prefill_chunk_query_limit_);
    schedule_runtime.forward_prefill_token_size_without_cache =
        std::min(schedule_runtime.forward_prefill_token_size_without_cache, prefill_chunk_query_limit_);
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
            reserve_request(stream);
        }
    }
    capture_execution_mode(loading_cache_streams_);
    capture_execution_mode(waiting_streams);

    for (const auto& stream : already_admitted_streams) {
        if (stream && stream->getStatus() == StreamState::RUNNING) {
            reserve_request(stream);
            account_prompt(stream);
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

        if (stream->checkTimeoutAndHasError()) {
            reserved_requests.erase(stream.get());
            const auto state = stream->getStatus();
            update_waiting_queue(current, state, stream->moveToNext());
            continue;
        }

        if (!allow_admission) {
            continue;
        }

        // Once an older waiter is blocked, drain existing reservations before admitting newer work.
        const bool already_reserved = has_reservation(stream);
        if (prepared_only && !already_reserved) {
            continue;
        }
        if (!already_reserved && stream->isContextStream()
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
            && schedule_runtime.forward_prefill_token_size_without_cache >= max_batch_tokens_without_cache_;
        const bool already_inited_kv = stream->curBlocksNum() > 0;
        const bool kv_stream_limit_reached =
            max_inited_kv_cache_streams_ > 0 && !already_inited_kv
            && inited_kv_streams + schedule_runtime.newly_inited_kv_streams >= max_inited_kv_cache_streams_;
        if (mode_mismatch || compute_quota_reached || kv_stream_limit_reached) {
            prepared_only = true;
            continue;
        }

        bool fits_batch;
        if (can_top_up && stream->chunkedPrefillEnabled() && stream->isContextStream()) {
            const auto requested = reserved_requests.count(stream.get()) == 0 ? 1u : 0u;
            fits_batch           = reserved_requests.size() + requested <= max_generate_batch_size_
                         && (!force_single_prefill_ || !has_running_context)
                         && fitsPrefillTokenLimits(schedule_runtime, stream, true, already_reserved);
        } else {
            fits_batch = evaluateRunningBatch(schedule_runtime, stream);
        }
        bool newly_reserved = false;
        if (!fits_batch || !stream->streamCacheResource().reserveLinearReplaySlot(&newly_reserved)) {
            prepared_only = true;
            continue;
        }

        const auto state                 = stream->getStatus();
        const bool load_initiated_before = stream->hasEvent(StreamEvents::LoadInitiated);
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
            if (!execution_mode_stream) {
                execution_mode_stream = stream;
            }
            if (!already_reserved) {
                account_prompt(stream);
            }
            account_progress(stream);
            schedule_runtime.newly_inited_kv_streams += kv_initialized;
        } else if (new_state == StreamState::WAITING && !stream->hasError()) {
            prepared_only = true;
        }

        update_waiting_queue(current, state, new_state);
    }
}

void FIFOScheduler::advanceLoadingGroup(StreamGroup& group, bool retry_capacity) {
    for (auto it = group.begin(); it != group.end();) {
        // Ready context members have not executed yet. Advancing RUNNING would
        // perform decode KV maintenance in PDFUSION and can prune prefix pages
        // still needed by their first prefill. Continue polling terminal events.
        if ((*it)->getStatus() == StreamState::RUNNING && (*it)->isContextStream() && !(*it)->checkTimeoutAndHasError()
            && !(*it)->hasEvent(StreamEvents::GenerateDone)) {
            ++it;
            continue;
        }
        if (!retry_capacity && waitingForPrefillKv(*it, (*it)->getStatus())) {
            prefill_group_waiting_for_capacity_ = true;
            ++it;
            continue;
        }
        const auto state_before = (*it)->getStatus();
        auto       state        = (*it)->moveToNext();
        // Cache completion returns to WAITING, but this group already owns its admission.
        // Resume it immediately so a ready group does not consume another scheduling round.
        if (state_before == StreamState::LOADING_CACHE && state == StreamState::WAITING
            && (retry_capacity || !waitingForPrefillKv(*it, state))) {
            state = (*it)->moveToNext();
        }
        if (prefill_async_scheduling_ && waitingForPrefillKv(*it, state)) {
            prefill_group_waiting_for_capacity_ = true;
        }
        if (state == StreamState::FINISHED) {
            it = group.erase(it);
            continue;
        }
        ++it;
    }
}

void FIFOScheduler::moveGroupToNewStreams(StreamGroup& group) {
    size_t forward_prefill_tokens = 0;
    for (const auto& stream : new_streams_) {
        if (stream->isContextStream()) {
            forward_prefill_tokens += prefillTokenCostWithoutCache(stream);
        }
    }
    for (auto it = group.begin(); it != group.end();) {
        // A prepared group may contain RUNNING members while another member is
        // still loading. Only charge tokens when a member actually joins this
        // execution batch, using its final cache reuse length.
        if ((*it)->isContextStream()) {
            if (max_batch_tokens_without_cache_ > 0 && forward_prefill_tokens >= max_batch_tokens_without_cache_) {
                break;
            }
            // Preserve the soft limit: keep the stream that crosses the quota.
            forward_prefill_tokens += prefillTokenCostWithoutCache(*it);
        }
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
    }
    if (!group.empty()) {
        // Keep both pending loads and quota-deferred ready members in their
        // original group, ahead of later groups.
        moveGroupToAllocatingGroup(group);
    }
}

void FIFOScheduler::evaluateLoadingCacheGroupQueue(bool retry_capacity) {
    if (loading_cache_group_queue_.empty()) {
        return;
    }

    auto& group = loading_cache_group_queue_.front();
    advanceLoadingGroup(group, retry_capacity);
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
    if (group.empty()) {
        loading_cache_group_queue_.pop_front();
    }
}

bool FIFOScheduler::loadingGroupReady() const {
    return !loading_cache_group_queue_.empty() && !loading_cache_group_queue_.front().empty()
           && std::all_of(loading_cache_group_queue_.front().begin(),
                          loading_cache_group_queue_.front().end(),
                          [](const auto& stream) { return stream->getStatus() == StreamState::RUNNING; });
}

void FIFOScheduler::evaluateWaitingGroupQueue(bool retry_capacity) {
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
        auto  current = it++;
        auto& stream  = *current;
        if (!retry_capacity && waitingForPrefillKv(stream, stream->getStatus())) {
            prefill_group_waiting_for_capacity_ = true;
            continue;
        }
        const bool already_inited_kv = stream->curBlocksNum() > 0;
        if (max_inited_kv_cache_streams_ > 0 && !already_inited_kv
            && inited_kv_streams + newly_inited_kv_streams >= max_inited_kv_cache_streams_) {
            continue;
        }
        if (!evaluateRunningBatch(admitted_streams, stream)) {
            continue;
        }
        bool newly_reserved = false;
        if (!stream->streamCacheResource().reserveLinearReplaySlot(&newly_reserved)) {
            if (prefill_async_scheduling_) {
                prefill_group_waiting_for_capacity_ = true;
            }
            continue;
        }

        if (!stream->hasEvent(StreamEvents::CanRun)) {
            stream->reportEvent(StreamEvents::CanRun);
        }
        const auto state = stream->moveToNext();
        if (newly_reserved && state == StreamState::WAITING) {
            stream->streamCacheResource().releaseUnusedLinearReplaySlot();
        }
        if (!already_inited_kv
            && ((prefill_async_scheduling_ && state == StreamState::LOADING_CACHE) || stream->curBlocksNum() > 0)) {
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
            if (prefill_async_scheduling_ && waitingForPrefillKv(stream, state)) {
                prefill_group_waiting_for_capacity_ = true;
            }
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

absl::StatusOr<ScheduleOutput> FIFOScheduler::schedule() {
    unique_lock<mutex> lock(lock_);
    const bool         pending_handoff = usesChunkedPrefillAdmission() && !pending_decode_streams_.empty();
    if (need_fill_fake_stream_ || !loading_cache_streams_.empty() || !loading_cache_group_queue_.empty()
        || !waiting_group_queue_.empty() || pending_handoff) {
        const bool loading_group_cache =
            !loading_cache_group_queue_.empty()
            && std::any_of(loading_cache_group_queue_.front().begin(),
                           loading_cache_group_queue_.front().end(),
                           [](const auto& stream) { return stream->getStatus() == StreamState::LOADING_CACHE; });
        const bool loading_cache =
            prefill_async_scheduling_ && (!loading_cache_streams_.empty() || loading_group_cache);
        const auto wait_interval = loading_cache ? std::chrono::milliseconds(3) : std::chrono::milliseconds(10);
        cond_.wait_for(lock, wait_interval, [this] { return waitPredicate(); });
    } else if (!waiting_streams_.empty() || !cache_ready_streams_.empty()) {
        // No running work can release capacity. Poll PD-held block releases without turning a
        // large retryable queue into a tight malloc/eviction loop.
        cond_.wait_for(lock, std::chrono::milliseconds(100), [this] { return waitPredicate(); });
    } else {
        cond_.wait(lock, [this] { return waitPredicate(); });
    }

    if (prefill_async_scheduling_ && stop_) {
        return ScheduleOutput{};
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
        const auto matches = [&](const auto& stream) {
            return isLoadedChunkContext(stream)
                   && (continuous_prefill ? reservesExecution(stream) : stream->hasEvent(StreamEvents::CanRun));
        };
        return std::any_of(cache_ready_streams_.begin(), cache_ready_streams_.end(), matches)
               || std::any_of(waiting_streams_.begin(), waiting_streams_.end(), matches);
    };

    // A running explicit group owns the execution boundary. Leave ordinary loads queued until it drains.
    const size_t waiting_size_before_cache_update = cache_ready_streams_.size() + waiting_streams_.size();
    if (running_streams_.empty() || active_admission_lane_ != AdmissionLane::GROUP) {
        evaluateAndUpdateStreams(loading_cache_streams_);
    }
    bool has_requeued_prefill_stream =
        has_waiting_chunk(cache_ready_streams_.size() + waiting_streams_.size() > waiting_size_before_cache_update);
    // Park Decode before growing KV when a loaded context needs to rejoin this round.
    refreshAndReapTerminalStreams(pending_decode_streams_);
    if (prefill_chunk_size_ > 0 || has_requeued_prefill_stream) {
        partitionChunkContinuations(has_requeued_prefill_stream);
    }
    if (!has_requeued_prefill_stream) {
        evaluateAndUpdateStreams(running_streams_);
    }

    const size_t waiting_size_before_admission = cache_ready_streams_.size() + waiting_streams_.size();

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
            active_admission_lane_ = AdmissionLane::NORMAL;
        }
        const bool group_barrier = loadingGroupReady() || !waiting_group_queue_.empty();
        if (active_admission_lane_ == AdmissionLane::NORMAL) {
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
            } else if (prefill_async_scheduling_) {
                admitWaitingStreams(waiting_streams_, new_streams_, /*prepared_only=*/false, /*allow_admission=*/false);
            }
        } else if (prefill_async_scheduling_) {
            evaluateAndUpdateStreams(loading_cache_streams_);
            admitWaitingStreams(waiting_streams_, new_streams_, /*prepared_only=*/false, /*allow_admission=*/false);
        }
    } else {
        evaluateAndUpdateStreams(loading_cache_streams_);
        const bool has_waiting_group = !waiting_group_queue_.empty();
        if (!new_streams_.empty()) {
            active_admission_lane_ = AdmissionLane::NORMAL;
            prefer_group_next_     = has_waiting_group;
            if (!has_waiting_group) {
                admitWaitingStreams(waiting_streams_, new_streams_);
            }
        }

        const bool has_normal_waiting = !cache_ready_streams_.empty() || !waiting_streams_.empty();

        if (!new_streams_.empty()) {
            // The completed ordinary loads above own this execution boundary.
        } else if (has_waiting_group && (prefer_group_next_ || !has_normal_waiting)) {
            evaluateWaitingGroupQueue();
            if (!new_streams_.empty()) {
                active_admission_lane_ = AdmissionLane::GROUP;
                prefer_group_next_     = false;
            } else {
                admitWaitingStreams(waiting_streams_, new_streams_);
                if (!new_streams_.empty()) {
                    active_admission_lane_ = AdmissionLane::NORMAL;
                    prefer_group_next_     = true;
                }
            }
        } else {
            admitWaitingStreams(waiting_streams_, new_streams_);
            if (!new_streams_.empty()) {
                active_admission_lane_ = AdmissionLane::NORMAL;
                prefer_group_next_     = has_waiting_group;
            } else if (has_waiting_group) {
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

    if (prefill_async_scheduling_ && stop_) {
        return ScheduleOutput{};
    }

    if (auto stall = updateCacheExposedWait(); stall && metrics_reporter_) {
        metrics_reporter_->report<RtpLLMSchedulerMetrics, RtpLLMSchedulerCacheStallMetricsCollector>(nullptr, &*stall);
    }

    if (!prefill_async_scheduling_
        && cache_ready_streams_.size() + waiting_streams_.size() < waiting_size_before_admission) {
        schedule_trigger_ = true;
    }

    if (has_requeued_prefill_stream) {
        partitionChunkContinuations();
        if (!running_streams_.empty() && !running_streams_.front()->isContextStream()) {
            evaluateAndUpdateStreams(running_streams_);
        }
    }

    auto register_load_wakeups = [this](std::unique_lock<std::mutex>& held_lock) {
        std::vector<std::shared_ptr<AsyncContext>> loads;
        if (prefill_async_scheduling_) {
            loads = takePrefillGroupLoadContexts();
        }
        held_lock.unlock();
        if (!loads.empty()) {
            watchPrefillGroupLoads(loads);
        }
    };

    if (prefill_chunk_size_ > 0 && !running_streams_.empty() && running_streams_.front()->isContextStream()) {
        if (usesChunkedPrefillAdmission()) {
            running_streams_.sort(earlierEnqueueTime);
        }
        auto prefill_batch = selectPrefillPrefix(running_streams_);
        if (!prefill_batch.empty()) {
            if (prefill_async_scheduling_) {
                RTP_LLM_CHECK_WITH_INFO(!prepared_prefill_reserved_, "prepared Prefill batch scheduled twice");
                for (auto it = prefill_batch.begin(); it != prefill_batch.end();) {
                    if ((*it)->tryHoldPrefillResources()) {
                        ++it;
                    } else {
                        if (!(*it)->hasError()) {
                            (*it)->reportError(ErrorCode::CANCELLED, "Prefill cancelled before preparation");
                        }
                        (*it)->moveToNext();
                        running_streams_.remove(*it);
                        it = prefill_batch.erase(it);
                    }
                }
                prepared_prefill_reserved_ = !prefill_batch.empty();
            }
            reportMetrics();
            last_schedule_time_ = autil::TimeUtility::currentTimeInMilliSeconds();
            register_load_wakeups(lock);
            return ScheduleOutput{std::move(prefill_batch)};
        }
        if (partitionChunkContinuations()) {
            evaluateAndUpdateStreams(running_streams_);
        }
    }

    reportMetrics();
    last_schedule_time_ = autil::TimeUtility::currentTimeInMilliSeconds();
    if (prefill_async_scheduling_ && !running_streams_.empty()
        && std::all_of(running_streams_.begin(), running_streams_.end(), [](const auto& stream) {
               return stream->isContextStream();
           })) {
        RTP_LLM_CHECK_WITH_INFO(!prepared_prefill_reserved_, "prepared Prefill batch scheduled twice");
        for (auto it = running_streams_.begin(); it != running_streams_.end();) {
            if ((*it)->tryHoldPrefillResources()) {
                ++it;
            } else {
                if (!(*it)->hasError()) {
                    (*it)->reportError(ErrorCode::CANCELLED, "Prefill cancelled before preparation");
                }
                (*it)->moveToNext();
                it = running_streams_.erase(it);
            }
        }
        prepared_prefill_reserved_ = !running_streams_.empty();
    }

    auto prepared = running_streams_;
    register_load_wakeups(lock);
    return ScheduleOutput{std::move(prepared)};
}

size_t FIFOScheduler::prefillLoadStreamLimit() const {
    return max_inited_kv_cache_streams_ ? max_inited_kv_cache_streams_ :
                                          kDefaultPrefillLoadBudgetBatches * max_generate_batch_size_;
}

bool FIFOScheduler::dispatchPrefillLoads() {
    if (waiting_streams_.empty() || prefill_serial_load_pending_
        || (!loading_cache_group_queue_.empty()
            && std::any_of(loading_cache_group_queue_.front().begin(),
                           loading_cache_group_queue_.front().end(),
                           needsLocalContinuation))) {
        return false;
    }
    // A selected group that needs local continuation must drain the active pipeline.
    if (prefer_group_next_ && pipeline_streams_ != 0 && !waiting_group_queue_.empty()
        && std::any_of(
            waiting_group_queue_.front().begin(), waiting_group_queue_.front().end(), needsLocalContinuation)) {
        return false;
    }
    // Keep one ordinary load wave while group traffic is queued. A group
    // already waiting for I/O leaves spare load capacity available to that wave.
    if (!waiting_group_queue_.empty() && (!cache_ready_streams_.empty() || prefill_load_reserved_ != 0)) {
        return false;
    }
    if (usesChunkedPrefillAdmission() && hasPendingLocalDecode()) {
        return false;
    }

    const bool   chunked_prefill = usesChunkedPrefillAdmission();
    const size_t wave_token_limit =
        chunked_prefill && max_batch_kv_len_ > 0 ? max_batch_kv_len_ : max_batch_tokens_size_;
    const size_t query_token_limit =
        chunked_prefill ? kPrefillLoadQueryBudgetChunks * static_cast<size_t>(prefill_chunk_size_) : 0;
    size_t query_tokens_after_ready = query_token_limit;
    for (const auto& ready : cache_ready_streams_) {
        if (query_tokens_after_ready == 0) {
            break;
        }
        if (reservesExecution(ready) && ready->isContextStream()) {
            const auto remaining = static_cast<size_t>(std::max(ready->seqLength() - ready->reuseLength(), 0));
            const auto queries   = remaining * static_cast<size_t>(ready->currentBatchSize());
            query_tokens_after_ready -= std::min(query_tokens_after_ready, queries);
        }
    }
    const size_t      limit  = prefillLoadStreamLimit();
    size_t            inited = countInitedKVCacheStreams();
    StreamGroup       admitted;
    const auto        bypassed_head = prefill_load_bypassed_head_.lock();
    GenerateStreamPtr blocked_head;
    size_t            lookahead = max_generate_batch_size_;
    for (auto it = waiting_streams_.begin(); it != waiting_streams_.end() && inited < limit;) {
        if (blocked_head) {
            if (lookahead == 0) {
                break;
            }
            --lookahead;
        }
        auto        current = it++;
        const auto& stream  = *current;
        if (chunked_prefill) {
            if (!fitsPrefillTokenLimits(ScheduleRuntime{}, stream, /*continuous_prefill=*/true)) {
                const auto kv_tokens = prefillAdmissionSeqLen(stream, true) * stream->maxBatchSize();
                auto       limits    = "max_batch_tokens_size=" + std::to_string(max_batch_tokens_size_);
                if (max_batch_kv_len_ > 0) {
                    limits += ", max_batch_kv_len=" + std::to_string(max_batch_kv_len_);
                }
                stream->reportError(ErrorCode::INVALID_PARAMS,
                                    "input len " + std::to_string(stream->inputLength()) + " with batch token cost "
                                        + std::to_string(kv_tokens) + " cannot fit " + limits
                                        + " in an empty prefill batch");
                if (stream->moveToNext() == StreamState::FINISHED) {
                    waiting_streams_.erase(current);
                }
                continue;
            }
        } else if (!fitsPrefillTokenLimits(0, 0, 0, 0, 0, stream)) {
            continue;
        }
        const bool serial = needsLocalContinuation(stream);
        if (serial
            && (prefill_load_reserved_ != 0 || pipeline_streams_ != 0 || !cache_ready_streams_.empty()
                || !running_streams_.empty() || !loading_cache_group_queue_.empty())) {
            if (admitted.empty()) {
                return pipeline_streams_ != 0 || !running_streams_.empty();
            }
            break;
        }
        // Bound the outstanding ordinary load wave by one batch's logical token
        // budget (or max_batch_kv_len_ under chunked prefill). Keep the singleton escape hatch.
        const auto load_tokens =
            chunked_prefill ? prefillAdmissionSeqLen(stream, true) * static_cast<size_t>(stream->maxBatchSize()) :
                              prefillTokenCostWithCache(stream);
        size_t remaining = std::numeric_limits<size_t>::max();
        if (wave_token_limit > 0 && prefill_load_reserved_ > 0) {
            remaining = wave_token_limit - std::min(wave_token_limit, prefill_load_reserved_tokens_);
        }
        // Reuse is finalized when the load is published, so charge pending loads
        // at their reserved size. One long request can still enter an empty queue.
        if (query_token_limit > 0 && (query_tokens_after_ready < query_token_limit || prefill_load_reserved_ > 0)) {
            const auto query_remaining =
                query_tokens_after_ready - std::min(query_tokens_after_ready, prefill_load_reserved_tokens_);
            remaining = std::min(remaining, query_remaining);
        }
        if (load_tokens > remaining) {
            if (remaining == 0 || stream == bypassed_head) {
                break;
            }
            if (!blocked_head) {
                blocked_head = stream;
            }
            continue;
        }
        if (telemetry::TelemetryRuntime::isActive()) {
            stream->recordPrefillLoadAdmissionTime(autil::TimeUtility::currentTimeInMicroSeconds());
        }
        ++inited;
        ++prefill_load_reserved_;
        prefill_load_token_charges_.emplace(stream.get(), load_tokens);
        prefill_load_reserved_tokens_ += load_tokens;
        admitted.splice(admitted.end(), waiting_streams_, current);
        if (serial) {
            prefill_serial_load_pending_ = true;
            break;
        }
        if (stream == bypassed_head) {
            prefill_load_bypassed_head_.reset();
        }
        if (blocked_head) {
            // Permit one fitting row past the head, then let capacity accumulate for it.
            prefill_load_bypassed_head_ = blocked_head;
            break;
        }
    }
    if (!admitted.empty()) {
        {
            std::lock_guard<std::mutex> load_lock(prefill_load_mutex_);
            prefill_load_jobs_.splice(prefill_load_jobs_.end(), admitted);
        }
        prefill_load_changed_.notify_one();
    }
    return false;
}

void FIFOScheduler::subscribePrefillCapacityChanges() {
    std::weak_ptr<CacheLoadWakeup> wakeup = cache_load_wakeup_;
    prefill_capacity_subscription_        = std::make_shared<const std::function<void()>>([wakeup] {
        if (auto state = wakeup.lock()) {
            std::lock_guard<std::mutex> lock(state->mutex);
            if (state->owner) {
                state->owner->notifyPrefillCapacityChanged();
            }
        }
    });
    cache_manager_->setPdCapacityChangeCallback(prefill_capacity_subscription_);
}

void FIFOScheduler::notifyPrefillCapacityChanged() {
    if (!prefill_capacity_subscription_ || stop_) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(prefill_load_mutex_);
        prefill_load_capacity_changed_ = true;
    }
    prefill_load_changed_.notify_one();
    prefill_capacity_generation_.fetch_add(1, std::memory_order_release);
    prefill_group_capacity_changed_.store(true, std::memory_order_release);
    cond_.notify_all();
}

void FIFOScheduler::notifyPrefillLoadCompleted(const std::weak_ptr<GenerateStream>& stream) {
    {
        std::lock_guard<std::mutex> lock(prefill_load_mutex_);
        prefill_load_completions_.push_back(stream);
    }
    prefill_load_changed_.notify_one();
}

struct FIFOScheduler::PrefillLoadUpdate {
    StreamGroup                                     ready;
    StreamGroup                                     blocked;
    StreamGroup                                     finished;
    std::optional<uint64_t>                         first_blocked_generation;
    std::vector<std::pair<GenerateStreamPtr, bool>> loading_changes;
    int64_t                                         admitted_rows             = 0;
    int64_t                                         admitted_tokens           = 0;
    int64_t                                         oldest_waiting_enqueue_us = 0;

    void recordLoading(const GenerateStreamPtr& stream, bool loading, bool enabled) {
        if (enabled) {
            loading_changes.emplace_back(stream, loading);
        }
    }
};

void FIFOScheduler::publishPrefillLoadUpdate(PrefillLoadUpdate& update) {
    const size_t resolved = update.ready.size() + update.blocked.size() + update.finished.size();
    if (resolved == 0 && update.loading_changes.empty() && update.admitted_rows == 0
        && update.oldest_waiting_enqueue_us == prefill_oldest_load_wait_enqueue_us_) {
        return;
    }
    bool schedule;
    {
        std::lock_guard<std::mutex> lock(lock_);
        bool                        loading_changed = false;
        for (const auto& [stream, loading] : update.loading_changes) {
            loading_changed |= loading ? prefill_loading_cache_streams_.insert(stream).second :
                                         prefill_loading_cache_streams_.erase(stream) != 0;
        }
        schedule = resolved || loading_changed || update.admitted_rows
                   || update.oldest_waiting_enqueue_us != prefill_oldest_load_wait_enqueue_us_;
        last_admitted_context_batch_size_ += update.admitted_rows;
        last_admitted_context_token_size_ += update.admitted_tokens;
        prefill_oldest_load_wait_enqueue_us_ = update.oldest_waiting_enqueue_us;
        for (const auto* resolved_streams : {&update.ready, &update.blocked, &update.finished}) {
            for (const auto& stream : *resolved_streams) {
                const auto charge = prefill_load_token_charges_.find(stream.get());
                RTP_LLM_CHECK(charge != prefill_load_token_charges_.end());
                prefill_load_reserved_tokens_ -= charge->second;
                prefill_load_token_charges_.erase(charge);
            }
        }
        prefill_load_reserved_ -= resolved;
        if (resolved && prefill_load_reserved_ == 0) {
            prefill_serial_load_pending_ = false;
        }
        cache_ready_streams_.splice(cache_ready_streams_.end(), update.ready);
        prefill_kv_waiting_streams_.splice(prefill_kv_waiting_streams_.end(), update.blocked);
        if (update.first_blocked_generation
            && *update.first_blocked_generation != prefill_capacity_generation_.load(std::memory_order_acquire)) {
            prefill_group_capacity_changed_.store(true, std::memory_order_release);
        }
        schedule_trigger_ |= schedule;
    }
    if (schedule) {
        cond_.notify_all();
    }
    update.finished.clear();
    update.loading_changes.clear();
    update.first_blocked_generation.reset();
    update.admitted_rows   = 0;
    update.admitted_tokens = 0;
}

StreamState
FIFOScheduler::advancePrefillLoad(const GenerateStreamPtr& stream, PrefillLoadUpdate& update, bool* capacity_blocked) {
    if (capacity_blocked != nullptr) {
        *capacity_blocked = false;
    }
    if (stop_ && !stream->hasError()) {
        stream->reportError(ErrorCode::CANCELLED, "Prefill load stopped");
    }
    const bool error          = stream->checkTimeoutAndHasError();
    auto       state          = stream->getStatus();
    bool       newly_reserved = false;
    if (state == StreamState::WAITING && !error && !stream->hasEvent(StreamEvents::LoadInitiated)) {
        if (!stream->streamCacheResource().reserveLinearReplaySlot(&newly_reserved)) {
            if (capacity_blocked != nullptr) {
                *capacity_blocked = true;
            }
            return state;
        }
    }
    const bool observe_initial_load =
        metrics_reporter_ && state == StreamState::WAITING && !stream->hasEvent(StreamEvents::LoadInitiated);
    if (state == StreamState::WAITING && !error && !stream->hasEvent(StreamEvents::CanRun)) {
        stream->reportEvent(StreamEvents::CanRun);
    }
    state = stream->moveToNext();
    if (newly_reserved && state == StreamState::WAITING && !stream->hasEvent(StreamEvents::LoadInitiated)
        && stream->curBlocksNum() == 0) {
        stream->streamCacheResource().releaseUnusedLinearReplaySlot();
    }
    if (observe_initial_load && stream->hasEvent(StreamEvents::LoadInitiated)) {
        ++update.admitted_rows;
        update.admitted_tokens += stream->contextLength();
    }
    if (state == StreamState::WAITING && stream->hasEvent(StreamEvents::LoadInitiated)) {
        state = stream->moveToNext();
    }
    if (capacity_blocked != nullptr && waitingForPrefillKv(stream, state)) {
        *capacity_blocked = true;
    }
    if (state != StreamState::RUNNING || stream->tryHoldPrefillResources()) {
        return state;
    }
    if (!stream->hasError()) {
        stream->reportError(ErrorCode::CANCELLED, "Prefill request released before Ready");
    }
    return stream->moveToNext();
}

void FIFOScheduler::watchPrefillLoad(const GenerateStreamPtr& stream) {
    if (auto context = stream->takeLoadCompletionContext()) {
        const std::weak_ptr<CacheLoadWakeup> wakeup = cache_load_wakeup_;
        try {
            // Registration can call back inline if the transfer already settled.
            context->onDone([wakeup, request = std::weak_ptr<GenerateStream>(stream)](ErrorInfo) {
                if (auto state = wakeup.lock()) {
                    std::lock_guard<std::mutex> guard(state->mutex);
                    if (state->owner) {
                        try {
                            state->owner->notifyPrefillLoadCompleted(request);
                        } catch (const std::bad_alloc&) {
                            // The fallback poll still owns this request.
                        }
                    }
                }
            });
        } catch (...) {
            // The bounded poll handles completion if this wakeup hint could not be registered.
        }
    }
}

// Only the Load Worker accesses this state. The scheduler sends jobs and
// completion hints through its mailbox, then consumes the published updates.
struct FIFOScheduler::PrefillLoadWorker {
    using Clock = std::chrono::steady_clock;

    explicit PrefillLoadWorker(std::chrono::milliseconds fallback_interval):
        fallback_interval(fallback_interval),
        capacity_interval(std::max(fallback_interval, kPrefillCapacityRetryInterval)),
        fallback_at(Clock::now() + fallback_interval),
        capacity_retry_at(Clock::now() + capacity_interval) {}

    StreamGroup waitForWork(FIFOScheduler& scheduler);
    void        prioritizeCompletions(StreamGroup& active);
    void        resume(StreamGroup& active, GenerateStream* stream, StreamGroup::iterator before);

    StreamGroup                                                parked;
    std::unordered_map<GenerateStream*, StreamGroup::iterator> parked_index;
    std::unordered_set<GenerateStream*>                        capacity_waiters;
    std::unordered_map<GenerateStream*, int64_t>               waiting_enqueue_times;
    std::vector<std::weak_ptr<GenerateStream>>                 completions;
    const std::chrono::milliseconds                            fallback_interval;
    const std::chrono::milliseconds                            capacity_interval;
    Clock::time_point                                          fallback_at;
    Clock::time_point                                          capacity_retry_at;
};

void FIFOScheduler::PrefillLoadWorker::resume(StreamGroup&          active,
                                              GenerateStream*       stream,
                                              StreamGroup::iterator before) {
    const auto it = parked_index.find(stream);
    if (it != parked_index.end()) {
        active.splice(before, parked, it->second);
        parked_index.erase(it);
    }
}

void FIFOScheduler::PrefillLoadWorker::prioritizeCompletions(StreamGroup& active) {
    const auto first_pending = active.begin();
    for (const auto& completion : completions) {
        if (auto stream = completion.lock()) {
            resume(active, stream.get(), first_pending);
        }
    }
    completions.clear();
}

FIFOScheduler::StreamGroup FIFOScheduler::PrefillLoadWorker::waitForWork(FIFOScheduler& scheduler) {
    StreamGroup active;
    bool        capacity_changed;
    {
        std::unique_lock<std::mutex> lock(scheduler.prefill_load_mutex_);
        const auto                   has_work = [&] {
            return scheduler.stop_ || !scheduler.prefill_load_completions_.empty()
                   || !scheduler.prefill_load_jobs_.empty()
                   || (!capacity_waiters.empty() && scheduler.prefill_load_capacity_changed_);
        };
        if (parked.empty()) {
            scheduler.prefill_load_changed_.wait(lock, has_work);
        } else {
            scheduler.prefill_load_changed_.wait_until(lock, fallback_at, has_work);
        }
        capacity_changed = !capacity_waiters.empty() && std::exchange(scheduler.prefill_load_capacity_changed_, false);
        completions.swap(scheduler.prefill_load_completions_);
        active.splice(active.end(), scheduler.prefill_load_jobs_);
    }
    const auto now            = Clock::now();
    const bool retry_capacity = capacity_changed || now >= capacity_retry_at;
    if (retry_capacity) {
        capacity_retry_at = now + capacity_interval;
    }
    if (scheduler.stop_) {
        active.splice(active.begin(), parked);
        parked_index.clear();
        capacity_waiters.clear();
        return active;
    }
    const auto first_new_job = active.begin();
    prioritizeCompletions(active);
    if (now >= fallback_at) {
        for (auto it = parked.begin(); it != parked.end();) {
            const auto& stream = *it++;
            if (retry_capacity || capacity_waiters.count(stream.get()) == 0 || stream->checkTimeoutAndHasError()) {
                resume(active, stream.get(), first_new_job);
            }
        }
        fallback_at = now + fallback_interval;
    }
    if (retry_capacity) {
        for (auto* stream : capacity_waiters) {
            resume(active, stream, active.end());
        }
        capacity_waiters.clear();
    }
    return active;
}

void FIFOScheduler::runPrefillLoad(std::chrono::milliseconds fallback_poll_interval) {
    PrefillLoadWorker worker(fallback_poll_interval);
    PrefillLoadUpdate update;
    while (true) {
        auto       active          = worker.waitForWork(*this);
        const bool observe_loading = metrics_reporter_ || telemetry::TelemetryRuntime::isActive();
        while (!active.empty()) {
            if (!worker.parked.empty()) {
                {
                    std::lock_guard<std::mutex> lock(prefill_load_mutex_);
                    worker.completions.swap(prefill_load_completions_);
                }
                worker.prioritizeCompletions(active);
            }
            auto        current = active.begin();
            const auto& stream  = *current;
            worker.capacity_waiters.erase(stream.get());
            worker.waiting_enqueue_times.erase(stream.get());
            const auto generation       = prefill_capacity_generation_.load(std::memory_order_acquire);
            bool       capacity_blocked = false;
            const auto state            = advancePrefillLoad(stream, update, &capacity_blocked);
            if (state == StreamState::RUNNING) {
                update.recordLoading(stream, false, observe_loading);
                update.ready.splice(update.ready.end(), active, current);
                // Expose Ready before the next row can block in KV initialization.
                publishPrefillLoadUpdate(update);
                continue;
            }
            if (state == StreamState::FINISHED) {
                update.recordLoading(stream, false, observe_loading);
                update.finished.splice(update.finished.end(), active, current);
                continue;
            }
            if (capacity_blocked) {
                if (stream->curBlocksNum() == 0) {
                    // Return admission credit for requests that hold no KV pages.
                    update.recordLoading(stream, false, observe_loading);
                    if (!update.first_blocked_generation) {
                        update.first_blocked_generation = generation;
                    }
                    update.blocked.splice(update.blocked.end(), active, current);
                    continue;
                }
                worker.capacity_waiters.insert(stream.get());
            }
            watchPrefillLoad(stream);
            const bool loading = state == StreamState::LOADING_CACHE;
            update.recordLoading(stream, loading, observe_loading);
            if (!loading && metrics_reporter_) {
                worker.waiting_enqueue_times.emplace(stream.get(), stream->schedulerEnqueueTimeUs());
            }
            worker.parked_index.emplace(stream.get(), current);
            worker.parked.splice(worker.parked.end(), active, current);
        }
        update.oldest_waiting_enqueue_us = 0;
        for (const auto& [_, enqueue_us] : worker.waiting_enqueue_times) {
            if (update.oldest_waiting_enqueue_us == 0 || enqueue_us < update.oldest_waiting_enqueue_us) {
                update.oldest_waiting_enqueue_us = enqueue_us;
            }
        }
        publishPrefillLoadUpdate(update);
        if (stop_ && worker.parked.empty()) {
            std::lock_guard<std::mutex> lock(prefill_load_mutex_);
            if (prefill_load_jobs_.empty()) {
                return;
            }
        }
    }
}

void FIFOScheduler::appendChunkedReadyPrefill(QueuedPrefillBatch& batch) {
    if (batch.has_chunk_continuation || batch.streams.size() >= max_generate_batch_size_) {
        return;
    }

    int64_t         budget_left = prefill_chunk_size_;
    ScheduleRuntime budget;
    const auto      account_chunked = [&](const GenerateStreamPtr& stream) {
        ++budget.admitted_stream_count;
        const auto seq_len = prefillAdmissionSeqLen(stream, /*continuous_prefill=*/true);
        const auto rows    = static_cast<size_t>(stream->maxBatchSize());
        budget.admitted_prefill_token_size_with_cache += seq_len * rows;
        budget.admitted_prefill_max_seq_len_with_cache =
            std::max(budget.admitted_prefill_max_seq_len_with_cache, seq_len);
        budget.admitted_prefill_sequence_count += rows;
        const auto queries = prefillQueryTokens(stream, /*continuous_prefill=*/true);
        budget.admitted_prefill_token_size_without_cache =
            std::min(budget.admitted_prefill_token_size_without_cache + queries, prefill_chunk_query_limit_);
        budget.forward_prefill_token_size_without_cache =
            std::min(budget.forward_prefill_token_size_without_cache + queries, prefill_chunk_query_limit_);
    };

    for (const auto& stream : batch.streams) {
        account_chunked(stream);
        budget_left -= static_cast<int64_t>(stream->currentChunkLen()) * stream->currentBatchSize();
    }

    const auto at_capacity = [&] {
        return budget_left <= 0 || (force_single_prefill_ && budget.admitted_stream_count > 0)
               || pending_decode_streams_.size() + budget.admitted_stream_count >= max_generate_batch_size_
               || (max_batch_tokens_without_cache_ > 0
                   && budget.forward_prefill_token_size_without_cache >= max_batch_tokens_without_cache_);
    };
    if (at_capacity()) {
        return;
    }

    const auto try_grant_chunk =
        [&](const GenerateStreamPtr& stream, int64_t& out_grant, int64_t& out_remaining) -> bool {
        const int64_t rows       = stream->currentBatchSize();
        const int64_t reuse      = stream->reuseLength();
        const int64_t remaining  = static_cast<int64_t>(stream->seqLength()) - reuse;
        const int64_t block_size = stream->seqSizePerBlock();
        out_remaining            = remaining;
        if (remaining <= 0 || block_size <= 0 || reuse < 0 || reuse % block_size != 0) {
            const auto error_msg = "[chunked_prefill] scheduler rejects stream[" + std::to_string(stream->streamId())
                                   + "]: invalid chunk window (rows=" + std::to_string(rows)
                                   + ", reuse=" + std::to_string(reuse) + ", remaining=" + std::to_string(remaining)
                                   + ", block_size=" + std::to_string(block_size) + ")";
            stream->reportError(ErrorCode::EXECUTION_EXCEPTION, error_msg);
            schedule_trigger_ = true;
            return false;
        }
        out_grant = computeChunkGrant(budget_left, rows, remaining, block_size);
        if (out_grant <= 0) {
            if (batch.streams.empty()) {
                const auto error_msg =
                    "[chunked_prefill] scheduler rejects stream[" + std::to_string(stream->streamId())
                    + "]: full prefill budget cannot produce a positive aligned grant (budget="
                    + std::to_string(prefill_chunk_size_) + ", rows=" + std::to_string(rows)
                    + ", block_size=" + std::to_string(block_size) + ", remaining=" + std::to_string(remaining)
                    + "); increase prefill_chunk_size or reduce num_return_sequences";
                stream->reportError(ErrorCode::INVALID_PARAMS, error_msg);
                schedule_trigger_ = true;
            }
            return false;
        }
        return true;
    };

    // First grant any in-progress context continuations so active multi-chunk
    // requests finish and release KV before new cache-ready requests preempt them.
    if (batch.streams.empty() && !running_streams_.empty()) {
        running_streams_.sort(earlierEnqueueTime);
        for (auto it = running_streams_.begin(); it != running_streams_.end();) {
            auto        current = it++;
            const auto& stream  = *current;
            if (!stream->isContextStream() || stream->hasError() || stream->hasEvent(StreamEvents::GenerateDone)) {
                continue;
            }
            if ((!batch.streams.empty() && isPrefillOnly(batch.streams.front()) != isPrefillOnly(stream))
                || pending_decode_streams_.size() + budget.admitted_stream_count + 1 > max_generate_batch_size_
                || (force_single_prefill_ && budget.admitted_stream_count > 0)
                || !fitsPrefillTokenLimits(budget, stream, /*continuous_prefill=*/true, /*already_accounted=*/false)) {
                continue;
            }
            int64_t grant     = 0;
            int64_t remaining = 0;
            if (!try_grant_chunk(stream, grant, remaining)) {
                if (!stream->hasError()) {
                    break;
                }
                continue;
            }
            if (!stream->tryHoldPrefillResources()) {
                if (!stream->hasError()) {
                    stream->reportError(ErrorCode::CANCELLED, "Prefill cancelled before chunk continuation");
                }
                schedule_trigger_ = true;
                continue;
            }
            stream->setChunkSize(static_cast<int>(grant));
            budget_left -= grant * stream->currentBatchSize();
            account_chunked(stream);
            const bool blocks_initialized = stream->curBlocksNum() > 0;
            batch.inited_streams += blocks_initialized;
            pipeline_inited_streams_ += blocks_initialized;
            ++pipeline_streams_;
            batch.leased = true;
            batch.serial |= needsLocalContinuation(stream);
            batch.streams.splice(batch.streams.end(), running_streams_, current);
            if (grant < remaining) {
                batch.has_chunk_continuation = true;
                return;
            }
            if (at_capacity()) {
                return;
            }
        }
    }

    if (cache_ready_streams_.empty() || hasPendingLocalDecode()) {
        return;
    }

    cache_ready_streams_.sort(earlierEnqueueTime);
    for (auto it = cache_ready_streams_.begin(); it != cache_ready_streams_.end();) {
        auto        current = it++;
        const auto& stream  = *current;
        if (stream->hasError() || stream->hasEvent(StreamEvents::GenerateDone)) {
            schedule_trigger_ = true;
            continue;
        }
        if ((!batch.streams.empty() && isPrefillOnly(batch.streams.front()) != isPrefillOnly(stream))
            || pending_decode_streams_.size() + budget.admitted_stream_count + 1 > max_generate_batch_size_
            || (force_single_prefill_ && budget.admitted_stream_count > 0)
            || (max_batch_tokens_without_cache_ > 0
                && budget.forward_prefill_token_size_without_cache >= max_batch_tokens_without_cache_)
            || !fitsPrefillTokenLimits(budget, stream, /*continuous_prefill=*/true, /*already_accounted=*/false)) {
            continue;
        }
        int64_t grant     = 0;
        int64_t remaining = 0;
        if (!try_grant_chunk(stream, grant, remaining)) {
            if (!stream->hasError()) {
                break;
            }
            continue;
        }
        if (telemetry::TelemetryRuntime::isActive()) {
            stream->recordPrefillEarlyPrepareDoneTime(autil::TimeUtility::currentTimeInMicroSeconds());
        }
        stream->setChunkSize(static_cast<int>(grant));
        budget_left -= grant * stream->currentBatchSize();
        account_chunked(stream);
        accountBatchMetrics(stream);
        const bool blocks_initialized = stream->curBlocksNum() > 0;
        batch.inited_streams += blocks_initialized;
        pipeline_inited_streams_ += blocks_initialized;
        ++pipeline_streams_;
        batch.leased = true;
        batch.serial |= needsLocalContinuation(stream);
        batch.streams.splice(batch.streams.end(), cache_ready_streams_, current);
        if (grant < remaining) {
            batch.has_chunk_continuation = true;
            break;
        }
        if (at_capacity()) {
            break;
        }
    }
}

void FIFOScheduler::appendReadyPrefill(QueuedPrefillBatch& batch) {
    if (prefill_chunk_size_ > 0 && !batch.grouped) {
        appendChunkedReadyPrefill(batch);
        return;
    }
    if (cache_ready_streams_.empty() || batch.streams.size() >= max_generate_batch_size_) {
        return;
    }

    ScheduleRuntime budget;
    const auto      account = [&](const GenerateStreamPtr& stream) {
        ++budget.admitted_stream_count;
        budget.admitted_prefill_token_size_with_cache += prefillTokenCostWithCache(stream);
        budget.admitted_prefill_max_seq_len_with_cache =
            std::max(budget.admitted_prefill_max_seq_len_with_cache, prefillSeqLenWithCache(stream));
        budget.admitted_prefill_sequence_count += stream->currentBatchSize();
        const auto fresh = prefillTokenCostWithoutCache(stream);
        budget.admitted_prefill_token_size_without_cache += fresh;
        budget.forward_prefill_token_size_without_cache += fresh;
    };
    for (const auto& stream : batch.streams) {
        account(stream);
    }

    const auto at_capacity = [&] {
        const auto padded_length = budget.admitted_prefill_max_seq_len_with_cache;
        return (force_single_prefill_ && budget.admitted_stream_count > 0)
               || budget.admitted_stream_count >= max_generate_batch_size_
               || (max_batch_kv_len_ == 0 && padded_length != 0
                   && budget.admitted_prefill_sequence_count >= max_batch_tokens_size_ / padded_length)
               || (max_batch_tokens_without_cache_ > 0
                   && budget.forward_prefill_token_size_without_cache >= max_batch_tokens_without_cache_);
    };
    if (at_capacity()) {
        return;
    }

    for (auto it = cache_ready_streams_.begin(); it != cache_ready_streams_.end();) {
        auto        current = it++;
        const auto& stream  = *current;
        const bool  serial  = needsLocalContinuation(stream);
        if ((!batch.streams.empty() && isPrefillOnly(batch.streams.front()) != isPrefillOnly(stream))
            || !evaluateRunningBatch(budget, stream)) {
            continue;
        }
        if (telemetry::TelemetryRuntime::isActive()) {
            stream->recordPrefillEarlyPrepareDoneTime(autil::TimeUtility::currentTimeInMicroSeconds());
        }
        account(stream);
        const bool blocks_initialized = stream->curBlocksNum() > 0;
        batch.inited_streams += blocks_initialized;
        pipeline_inited_streams_ += blocks_initialized;
        ++pipeline_streams_;
        batch.leased = true;
        batch.serial |= serial;
        batch.streams.splice(batch.streams.end(), cache_ready_streams_, current);
        if (at_capacity()) {
            break;
        }
    }
}

void FIFOScheduler::refreshQueuedPrefill() {
    if (prefill_serial_batch_ || prefill_has_chunk_continuation_ || prefill_queue_.empty()
        || cache_ready_streams_.empty() || !waiting_group_queue_.empty() || loadingGroupReady()) {
        return;
    }
    auto& batch = prefill_queue_.front();
    if (!batch.grouped && !batch.has_chunk_continuation) {
        appendReadyPrefill(batch);
        prefill_serial_batch_           = batch.serial;
        prefill_has_chunk_continuation_ = batch.has_chunk_continuation;
    }
}

void FIFOScheduler::pruneInvalidQueuedPrefill(QueuedPrefillBatch& discarded) {
    for (auto batch = prefill_queue_.begin(); batch != prefill_queue_.end();) {
        if (!batch->leased) {
            ++batch;
            continue;
        }
        for (auto it = batch->streams.begin(); it != batch->streams.end();) {
            auto row = it++;
            if ((*row)->checkTimeoutAndHasError()) {
                const bool blocks_initialized = (*row)->curBlocksNum() > 0;
                batch->inited_streams -= blocks_initialized;
                discarded.inited_streams += blocks_initialized;
                discarded.streams.splice(discarded.streams.end(), batch->streams, row);
            }
        }
        if (batch->has_chunk_continuation
            && std::none_of(
                batch->streams.begin(), batch->streams.end(), [](const auto& s) { return s->isMiddleChunk(); })) {
            batch->has_chunk_continuation   = false;
            prefill_has_chunk_continuation_ = false;
        }
        if (batch->streams.empty()) {
            if (batch->serial) {
                prefill_serial_batch_ = false;
            }
            if (batch->has_chunk_continuation) {
                prefill_has_chunk_continuation_ = false;
            }
            batch = prefill_queue_.erase(batch);
        } else {
            ++batch;
        }
    }
}

bool FIFOScheduler::retireInvalidPrefill() {
    bool       ready_retired = refreshAndReapTerminalStreams(pending_decode_streams_);
    const auto retire_error  = [](const GenerateStreamPtr& stream) {
        return stream->checkTimeoutAndHasError() && stream->moveToNext() == StreamState::FINISHED;
    };
    waiting_streams_.remove_if(retire_error);
    prefill_kv_waiting_streams_.remove_if(retire_error);
    if (usesChunkedPrefillAdmission()) {
        ready_retired |= refreshAndReapTerminalStreams(running_streams_);
    }
    for (auto* groups : {&waiting_group_queue_, &loading_cache_group_queue_}) {
        for (auto it = groups->begin(); it != groups->end();) {
            it->remove_if(retire_error);
            if (it->empty()) {
                it = groups->erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto it = cache_ready_streams_.begin(); it != cache_ready_streams_.end();) {
        if ((*it)->checkTimeoutAndHasError() || (*it)->hasEvent(StreamEvents::GenerateDone)) {
            (*it)->decPendingAsyncBookkeepingAndMaybeRelease();
            (*it)->moveToNext();
            ready_retired = true;
            it            = cache_ready_streams_.erase(it);
        } else {
            ++it;
        }
    }
    if (waiting_group_queue_.empty() && loading_cache_group_queue_.empty()) {
        prefill_group_waiting_for_capacity_ = false;
    }
    return ready_retired;
}

void FIFOScheduler::preparePrefillGroup(bool retry_capacity) {
    evaluateLoadingCacheGroupQueue(retry_capacity);
    if (new_streams_.empty() && !prefer_group_next_ && cache_ready_streams_.empty() && !waiting_group_queue_.empty()
        && !waiting_streams_.empty()) {
        // Give ordinary work first access to the credits returned by a full group.
        const auto reserved_before = prefill_load_reserved_;
        if (dispatchPrefillLoads()) {
            return;
        }
        prefer_group_next_ = prefill_load_reserved_ > reserved_before;
    }
    if (new_streams_.empty() && (prefer_group_next_ || cache_ready_streams_.empty()) && !waiting_group_queue_.empty()
        && !prefill_serial_load_pending_
        && !std::any_of(cache_ready_streams_.begin(), cache_ready_streams_.end(), needsLocalContinuation)) {
        const auto& next_group = waiting_group_queue_.front();
        if (!std::any_of(next_group.begin(), next_group.end(), needsLocalContinuation)
            || (pipeline_streams_ == 0 && cache_ready_streams_.empty() && prefill_load_reserved_ == 0)) {
            evaluateWaitingGroupQueue(retry_capacity);
        }
    }
    if (new_streams_.empty()) {
        return;
    }

    QueuedPrefillBatch group;
    group.grouped = true;
    group.leased  = true;
    for (auto it = new_streams_.begin(); it != new_streams_.end();) {
        auto        current = it++;
        const auto& stream  = *current;
        if (!stream->tryHoldPrefillResources()) {
            stream->moveToNext();
            new_streams_.erase(current);
            continue;
        }
        group.inited_streams += stream->curBlocksNum() > 0;
        group.serial |= needsLocalContinuation(stream);
        group.streams.splice(group.streams.end(), new_streams_, current);
    }
    prefer_group_next_ = false;
    if (group.streams.empty()) {
        return;
    }
    pipeline_inited_streams_ += group.inited_streams;
    pipeline_streams_ += group.streams.size();
    std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
    prefill_serial_batch_ = group.serial;
    prefill_queue_.push_back(std::move(group));
}

bool FIFOScheduler::prepareQueuedPrefill(QueuedPrefillBatch& discarded, bool retry_capacity) {
    {
        std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
        pruneInvalidQueuedPrefill(discarded);
        if (prefill_serial_batch_) {
            return false;
        }
        if (prefill_has_chunk_continuation_) {
            // Keep background KV loading overlapped while the in-flight middle
            // chunk executes and advances its cursor on GPU completion.
            return true;
        }
    }

    const bool chunked_prefill = usesChunkedPrefillAdmission();
    if (chunked_prefill) {
        if (running_streams_.empty() && hasPendingLocalDecode() && pipeline_streams_ == 0) {
            partitionChunkContinuations(/*has_waiting_prefill=*/false);
        }
        if (!running_streams_.empty()
            && std::any_of(running_streams_.begin(), running_streams_.end(), [](const auto& s) {
                   return !s->isContextStream();
               })) {
            evaluateAndUpdateStreams(running_streams_);
            if (!running_streams_.empty()) {
                QueuedPrefillBatch          continuation{running_streams_, 0, false, true, false, false};
                std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
                prefill_queue_.push_back(std::move(continuation));
                prefill_serial_batch_ = true;
                prefill_queue_changed_.notify_one();
                return false;
            }
        }
    } else {
        evaluateAndUpdateStreams(running_streams_);
        if (!running_streams_.empty()) {
            QueuedPrefillBatch          continuation{running_streams_, 0, false, true, false, false};
            std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
            prefill_queue_.push_back(std::move(continuation));
            prefill_serial_batch_ = true;
            prefill_queue_changed_.notify_one();
            return false;
        }
    }

    bool queue_has_room;
    {
        std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
        queue_has_room = prefill_queue_.empty();
    }
    if (queue_has_room && running_streams_.empty()) {
        preparePrefillGroup(retry_capacity);
    }

    bool can_dispatch_loads;
    {
        std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
        refreshQueuedPrefill();
        if (!prefill_serial_batch_ && !prefill_has_chunk_continuation_ && prefill_queue_.empty()
            && (!cache_ready_streams_.empty() || (chunked_prefill && !running_streams_.empty()))) {
            QueuedPrefillBatch batch;
            appendReadyPrefill(batch);
            if (!batch.streams.empty()) {
                prefill_serial_batch_           = batch.serial;
                prefill_has_chunk_continuation_ = batch.has_chunk_continuation;
                prefill_queue_.push_back(std::move(batch));
                prefer_group_next_ = !waiting_group_queue_.empty();
                schedule_trigger_ |= prefer_group_next_;
            }
        }
        can_dispatch_loads = !prefill_serial_batch_;
    }
    // Publish the candidate before scanning for additional load admissions.
    prefill_queue_changed_.notify_one();
    return can_dispatch_loads;
}

void FIFOScheduler::waitForPrefillScheduling(std::unique_lock<std::mutex>&                        lock,
                                             std::chrono::steady_clock::time_point                next_fallback,
                                             std::optional<std::chrono::steady_clock::time_point> next_metrics) {
    // A producer does not take the scheduler mutex during capacity
    // notification. Bound a missed wake and poll timeouts independently.
    const auto wake = [this] {
        const bool load_completed = scheduler_load_wakeup_requested_.exchange(false, std::memory_order_acq_rel);
        return stop_ || schedule_trigger_ || load_completed
               || ((prefill_group_waiting_for_capacity_ || !prefill_kv_waiting_streams_.empty())
                   && prefill_group_capacity_changed_.load(std::memory_order_acquire));
    };
    bool has_candidate;
    {
        std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
        has_candidate = !prefill_queue_.empty();
    }
    const bool idle = !has_candidate && waiting_streams_.empty() && cache_ready_streams_.empty()
                      && running_streams_.empty() && pending_decode_streams_.empty() && waiting_group_queue_.empty()
                      && loading_cache_group_queue_.empty() && prefill_load_reserved_ == 0
                      && prefill_kv_waiting_streams_.empty();
    if (!idle) {
        cond_.wait_until(lock, next_metrics ? std::min(next_fallback, *next_metrics) : next_fallback, wake);
    } else if (next_metrics) {
        cond_.wait_until(lock, *next_metrics, wake);
    } else {
        cond_.wait(lock, wake);
    }
}

std::vector<std::shared_ptr<AsyncContext>> FIFOScheduler::takePrefillGroupLoadContexts() {
    std::vector<std::shared_ptr<AsyncContext>> loads;
    const auto                                 collect = [&loads](const StreamGroup& streams) {
        for (const auto& stream : streams) {
            if (auto context = stream->takeLoadCompletionContext()) {
                loads.push_back(std::move(context));
            }
        }
    };
    collect(loading_cache_streams_);
    for (const auto& group : loading_cache_group_queue_) {
        collect(group);
    }
    return loads;
}

void FIFOScheduler::watchPrefillGroupLoads(const std::vector<std::shared_ptr<AsyncContext>>& loads) {
    std::weak_ptr<CacheLoadWakeup> wakeup = cache_load_wakeup_;
    for (const auto& context : loads) {
        try {
            context->onDone([wakeup](ErrorInfo) {
                if (auto state = wakeup.lock()) {
                    std::lock_guard<std::mutex> guard(state->mutex);
                    if (state->owner) {
                        state->owner->notifyCacheLoadCompleted();
                    }
                }
            });
        } catch (...) {
            // Pending group loads are also checked by the bounded scheduler poll.
        }
    }
}

struct FIFOScheduler::PrefillScheduleMetrics {
    using Clock = std::chrono::steady_clock;

    std::optional<Clock::time_point> pendingDeadline() const {
        return pending ? std::optional(next_snapshot) : std::nullopt;
    }

    void collect(FIFOScheduler& scheduler, bool stopping);
    void report(const kmonitor::MetricsReporterPtr& reporter);

    Clock::time_point                                        next_snapshot           = Clock::time_point::min();
    bool                                                     pending                 = false;
    bool                                                     admitted_since_snapshot = false;
    RtpLLMSchedulerMetricsCollector                          admission;
    std::optional<RtpLLMSchedulerMetricsCollector>           queues;
    std::optional<RtpLLMSchedulerCacheStallMetricsCollector> cache_stall;
};

void FIFOScheduler::PrefillScheduleMetrics::collect(FIFOScheduler& scheduler, bool stopping) {
    if (!scheduler.metrics_reporter_) {
        return;
    }
    admission.admitted_context_batch_size = std::exchange(scheduler.last_admitted_context_batch_size_, 0);
    admission.admitted_context_token_size = std::exchange(scheduler.last_admitted_context_token_size_, 0);
    admitted_since_snapshot |= admission.admitted_context_batch_size > 0;
    if (stopping) {
        if (pending) {
            scheduler.collectPrefillPipelineMetrics(queues.emplace());
        }
        return;
    }
    pending        = true;
    const auto now = Clock::now();
    if (now < next_snapshot) {
        return;
    }
    scheduler.collectPrefillPipelineMetrics(queues.emplace());
    // Admission events have their own samples. Publish zero after they drain.
    queues->report_admission = !admitted_since_snapshot;
    pending                  = admitted_since_snapshot;
    admitted_since_snapshot  = false;
    next_snapshot            = now + kPrefillMetricsInterval;
}

void FIFOScheduler::PrefillScheduleMetrics::report(const kmonitor::MetricsReporterPtr& reporter) {
    if (!reporter) {
        return;
    }
    if (queues) {
        reporter->report<RtpLLMSchedulerMetrics, RtpLLMSchedulerMetricsCollector>(nullptr, &*queues);
        queues.reset();
    }
    if (admission.admitted_context_batch_size > 0) {
        admission.report_queues = false;
        reporter->report<RtpLLMSchedulerMetrics, RtpLLMSchedulerMetricsCollector>(nullptr, &admission);
    }
    if (cache_stall) {
        reporter->report<RtpLLMSchedulerMetrics, RtpLLMSchedulerCacheStallMetricsCollector>(nullptr, &*cache_stall);
        cache_stall.reset();
    }
}

void FIFOScheduler::runPrefillScheduling(std::chrono::milliseconds fallback_poll_interval,
                                         std::chrono::milliseconds capacity_retry_interval) {
    using Clock                                = std::chrono::steady_clock;
    const auto             capacity_interval   = std::max(fallback_poll_interval, capacity_retry_interval);
    auto                   next_fallback       = Clock::now() + fallback_poll_interval;
    auto                   next_capacity_retry = Clock::now() + capacity_interval;
    PrefillScheduleMetrics metrics;
    while (true) {
        std::vector<std::shared_ptr<AsyncContext>> loads;
        QueuedPrefillBatch                         discarded;
        discarded.leased = true;
        bool ready_retired;
        {
            std::unique_lock<std::mutex> lock(lock_);
            waitForPrefillScheduling(lock, next_fallback, metrics.pendingDeadline());
            if (stop_) {
                metrics.collect(*this, /*stopping=*/true);
                lock.unlock();
                metrics.report(metrics_reporter_);
                return;
            }
            const auto now = Clock::now();
            if (now >= next_fallback) {
                next_fallback = now + fallback_poll_interval;
            }
            const bool capacity_changed = (prefill_group_waiting_for_capacity_ || !prefill_kv_waiting_streams_.empty())
                                          && prefill_group_capacity_changed_.exchange(false, std::memory_order_acq_rel);
            const bool retry_capacity = capacity_changed || now >= next_capacity_retry;
            if (retry_capacity) {
                next_capacity_retry                 = now + capacity_interval;
                prefill_group_waiting_for_capacity_ = false;
                waiting_streams_.splice(waiting_streams_.begin(), prefill_kv_waiting_streams_);
            }
            schedule_trigger_ = false;
            ready_retired     = retireInvalidPrefill();
            if (prepareQueuedPrefill(discarded, retry_capacity)) {
                dispatchPrefillLoads();
            }
            loads               = takePrefillGroupLoadContexts();
            metrics.cache_stall = updateCacheExposedWait(/*pipeline=*/true);
            metrics.collect(*this, /*stopping=*/false);
            last_schedule_time_ = autil::TimeUtility::currentTimeInMilliSeconds();
        }
        if (ready_retired) {
            notifyPrefillCapacityChanged();
        }
        if (!discarded.streams.empty()) {
            completeQueuedPrefill(std::move(discarded));
        }
        watchPrefillGroupLoads(loads);
        metrics.report(metrics_reporter_);
    }
}

std::optional<FIFOScheduler::QueuedPrefillBatch> FIFOScheduler::claimQueuedPrefill() {
    std::unique_lock<std::mutex> lock(prefill_queue_mutex_);
    const auto                   can_claim = [this] { return stop_ || !prefill_queue_.empty(); };
    if (!can_claim()) {
        prefill_executor_waiting_ = true;
        prefill_queue_changed_.wait(lock, can_claim);
        prefill_executor_waiting_ = false;
    }
    if (stop_) {
        return std::nullopt;
    }
    {
        // Scheduler normally refreshes B. If Ready publication won the race with
        // claim, apply the same policy here without waiting on the scheduler.
        // This reverses the scheduler's lock order. A blocking acquire would deadlock.
        std::unique_lock<std::mutex> scheduler_lock(lock_, std::try_to_lock);
        if (scheduler_lock.owns_lock()) {
            refreshQueuedPrefill();
        }
    }
    auto batch = std::move(prefill_queue_.front());
    prefill_queue_.pop_front();
    batch.claim_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
    lock.unlock();
    notifyCacheLoadCompleted();
    return batch;
}

int64_t FIFOScheduler::completeQueuedPrefill(QueuedPrefillBatch batch) {
    bool retired = false;
    if (batch.leased) {
        const size_t stream_count = batch.streams.size();
        for (auto it = batch.streams.begin(); it != batch.streams.end();) {
            auto& stream = *it;
            stream->decPendingAsyncBookkeepingAndMaybeRelease();
            if (stream->checkTimeoutAndHasError() || stream->hasEvent(StreamEvents::GenerateDone)) {
                stream->moveToNext();
                retired = true;
                it      = batch.streams.erase(it);
            } else {
                ++it;
            }
        }
        std::lock_guard<std::mutex> lock(lock_);
        pipeline_inited_streams_ -= batch.inited_streams;
        pipeline_streams_ -= stream_count;
        const bool park_pd_handoffs = usesChunkedPrefillAdmission();
        for (auto it = batch.streams.begin(); it != batch.streams.end();) {
            auto        current = it++;
            const auto& stream  = *current;
            if (!stream->isContextStream() && park_pd_handoffs && stream->queryPdSep()) {
                pending_decode_streams_.splice(pending_decode_streams_.end(), batch.streams, current);
            }
        }
        if (!batch.streams.empty()) {
            const bool all_chunk_context = std::all_of(batch.streams.begin(), batch.streams.end(), [](const auto& s) {
                return s->chunkedPrefillEnabled() && s->isContextStream();
            });
            RTP_LLM_CHECK_WITH_INFO(all_chunk_context || (batch.serial && running_streams_.empty()),
                                    "Prefill continuation overlaps queued work");
            running_streams_.splice(running_streams_.end(), batch.streams);
            if (all_chunk_context) {
                running_streams_.sort(earlierEnqueueTime);
            }
            active_admission_lane_ = AdmissionLane::NORMAL;
        }
        schedule_trigger_ = true;
    }
    if (batch.serial || batch.has_chunk_continuation) {
        {
            std::lock_guard<std::mutex> lock(lock_);
            std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
            if (batch.serial) {
                prefill_serial_batch_ = false;
            }
            if (batch.has_chunk_continuation) {
                prefill_has_chunk_continuation_ = false;
            }
            schedule_trigger_ = true;
        }
        prefill_queue_changed_.notify_all();
    }
    if (retired) {
        notifyPrefillCapacityChanged();
    }
    cond_.notify_all();
    return autil::TimeUtility::currentTimeInMicroSeconds();
}

bool FIFOScheduler::pruneInvalidPreparedPrefill(std::list<GenerateStreamPtr>& streams) {
    std::list<GenerateStreamPtr> discarded;
    {
        std::lock_guard<std::mutex> lock(lock_);
        if (!prepared_prefill_reserved_) {
            return false;
        }
        for (auto it = running_streams_.begin(); it != running_streams_.end();) {
            if ((*it)->checkTimeoutAndHasError()) {
                auto invalid = it++;
                discarded.splice(discarded.end(), running_streams_, invalid);
            } else {
                ++it;
            }
        }
        if (discarded.empty()) {
            return false;
        }
        streams                    = running_streams_;
        prepared_prefill_reserved_ = !running_streams_.empty();
        if (running_streams_.empty()) {
            active_admission_lane_ = AdmissionLane::NONE;
        }
        schedule_trigger_ = true;
    }
    // Releasing a cancelled stream may wait for cache workers; never hold lock_.
    for (const auto& stream : discarded) {
        stream->decPendingAsyncBookkeepingAndMaybeRelease();
        stream->moveToNext();
    }
    cond_.notify_all();
    return true;
}

bool FIFOScheduler::refreshPreparedPrefill(std::list<GenerateStreamPtr>& streams) {
    std::unique_lock<std::mutex> lock(lock_);
    if (stop_ || !prepared_prefill_reserved_ || active_admission_lane_ != AdmissionLane::NORMAL
        || running_streams_.empty()) {
        return false;
    }
    RTP_LLM_CHECK(new_streams_.empty());
    evaluateAndUpdateStreams(loading_cache_streams_);
    const auto has_joinable_load = [&] {
        if (loadingGroupReady() || !waiting_group_queue_.empty() || loading_cache_streams_.empty()
            || running_streams_.size() + cache_ready_streams_.size() + loading_cache_streams_.size()
                   > max_generate_batch_size_
            || force_single_prefill_) {
            return false;
        }
        size_t admitted_tokens         = 0;
        size_t admitted_max_seq_len    = 0;
        size_t admitted_sequence_count = 0;
        size_t fresh_tokens            = 0;
        for (const auto* rows : {&running_streams_, &cache_ready_streams_}) {
            for (const auto& stream : *rows) {
                admitted_tokens += prefillTokenCostWithCache(stream);
                admitted_max_seq_len = std::max(admitted_max_seq_len, prefillSeqLenWithCache(stream));
                admitted_sequence_count += static_cast<size_t>(stream->currentBatchSize());
                fresh_tokens += prefillTokenCostWithoutCache(stream);
            }
        }
        if (max_batch_tokens_without_cache_ > 0 && fresh_tokens >= max_batch_tokens_without_cache_) {
            return false;
        }
        const bool prefill_only = isPrefillOnly(running_streams_.front());
        return std::any_of(loading_cache_streams_.begin(), loading_cache_streams_.end(), [&](const auto& stream) {
            return isPrefillOnly(stream) == prefill_only
                   && fitsPrefillTokenLimits(running_streams_.size() + cache_ready_streams_.size(),
                                             admitted_tokens,
                                             fresh_tokens,
                                             admitted_max_seq_len,
                                             admitted_sequence_count,
                                             stream);
        });
    };
    if (has_joinable_load()) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(10);
        while (has_joinable_load() && std::chrono::steady_clock::now() < deadline) {
            cond_.wait_until(lock, deadline);
            if (stop_ || !prepared_prefill_reserved_ || active_admission_lane_ != AdmissionLane::NORMAL
                || running_streams_.empty()) {
                return false;
            }
            evaluateAndUpdateStreams(loading_cache_streams_);
        }
    }
    new_streams_.splice(new_streams_.end(), running_streams_);
    auto last_prepared = std::prev(new_streams_.end());
    evaluateAndUpdateStreams(loading_cache_streams_);
    std::list<GenerateStreamPtr> no_waiters;
    const bool                   group_barrier = loadingGroupReady() || !waiting_group_queue_.empty();
    admitWaitingStreams(group_barrier ? no_waiters : waiting_streams_, new_streams_);
    bool changed = false;
    for (auto it = std::next(last_prepared); it != new_streams_.end();) {
        changed = true;
        if ((*it)->tryHoldPrefillResources()) {
            ++it;
        } else {
            if (!(*it)->hasError()) {
                (*it)->reportError(ErrorCode::CANCELLED, "Prefill cancelled before execution");
            }
            (*it)->moveToNext();
            it = new_streams_.erase(it);
        }
    }
    running_streams_.splice(running_streams_.end(), new_streams_);
    if (changed) {
        streams = running_streams_;
    }
    return changed;
}

bool FIFOScheduler::beginPrefillExecution() {
    std::lock_guard<std::mutex> lock(lock_);
    RTP_LLM_CHECK(prefill_async_scheduling_ && executing_prefill_streams_.empty());
    if (!prepared_prefill_reserved_) {
        return false;
    }
    executing_inited_kv_streams_ = 0;
    for (const auto& stream : running_streams_) {
        executing_inited_kv_streams_ += stream->curBlocksNum() > 0;
    }
    executing_prefill_streams_.splice(executing_prefill_streams_.end(), running_streams_);
    prepared_prefill_reserved_ = false;
    active_admission_lane_     = AdmissionLane::NONE;
    schedule_trigger_          = schedule_trigger_ || !cache_ready_streams_.empty() || !waiting_streams_.empty()
                        || !loading_cache_streams_.empty() || !waiting_group_queue_.empty()
                        || !loading_cache_group_queue_.empty();
    return true;
}

int64_t FIFOScheduler::completePrefillExecution() {
    for (const auto& stream : executing_prefill_streams_) {
        stream->decPendingAsyncBookkeepingAndMaybeRelease();
    }
    int64_t released_us;
    {
        std::lock_guard<std::mutex> lock(lock_);
        for (auto it = executing_prefill_streams_.begin(); it != executing_prefill_streams_.end();) {
            auto& stream = *it;
            if (stream->checkTimeoutAndHasError() || stream->hasEvent(StreamEvents::GenerateDone)) {
                stream->moveToNext();
                it = executing_prefill_streams_.erase(it);
            } else {
                ++it;
            }
        }
        if (!executing_prefill_streams_.empty()) {
            RTP_LLM_CHECK_WITH_INFO(running_streams_.empty(), "local Prefill continuation overlaps a prepared batch");
            running_streams_.splice(running_streams_.end(), executing_prefill_streams_);
            active_admission_lane_ = AdmissionLane::NORMAL;
        }
        executing_inited_kv_streams_ = 0;
        released_us                  = autil::TimeUtility::currentTimeInMicroSeconds();
        schedule_trigger_            = true;
    }
    cond_.notify_all();
    return released_us;
}

void FIFOScheduler::discardPreparedPrefill(const std::string& error) {
    std::list<GenerateStreamPtr> discarded;
    {
        std::lock_guard<std::mutex> lock(lock_);
        discarded.splice(discarded.end(), running_streams_);
        if (prepared_prefill_reserved_) {
            prepared_prefill_reserved_ = false;
        } else {
            RTP_LLM_CHECK(discarded.empty());
        }
    }
    for (const auto& stream : discarded) {
        stream->reportError(ErrorCode::EXECUTION_EXCEPTION, error);
        stream->decPendingAsyncBookkeepingAndMaybeRelease();
        stream->moveToNext();
    }
}

absl::Status FIFOScheduler::requestStop() {
    if (prefill_async_scheduling_) {
        return stop();
    }
    return FIFOSchedulerBase::requestStop();
}

absl::Status FIFOScheduler::stop() {
    if (!prefill_async_scheduling_) {
        return FIFOSchedulerBase::stop();
    }
    // The engine drains preparation/execution before finalizeStop releases pages.
    {
        std::lock_guard<std::mutex> lock(lock_);
        stop_ = true;
    }
    cond_.notify_all();
    { std::lock_guard<std::mutex> lock(prefill_queue_mutex_); }
    prefill_queue_changed_.notify_all();
    { std::lock_guard<std::mutex> lock(prefill_load_mutex_); }
    prefill_load_changed_.notify_all();
    return absl::OkStatus();
}

absl::Status FIFOScheduler::finalizeStop() {
    if (prefill_async_scheduling_) {
        // Called only after the engine, prepare task and executor workers exited.
        for (auto& batch : prefill_queue_) {
            if (batch.leased) {
                for (const auto& stream : batch.streams) {
                    stream->reportError(ErrorCode::CANCELLED, "scheduler stopped");
                    stream->decPendingAsyncBookkeepingAndMaybeRelease();
                    stream->moveToNext();
                }
            }
        }
        prefill_queue_.clear();
        prefill_serial_batch_           = false;
        prefill_has_chunk_continuation_ = false;
        pipeline_inited_streams_        = 0;
        pipeline_streams_               = 0;
        for (const auto& stream : cache_ready_streams_) {
            // Only the persistent pipeline leases a ready row before publication.
            if (stream->hasPendingAsyncBookkeeping()) {
                stream->decPendingAsyncBookkeepingAndMaybeRelease();
            }
        }
        for (const auto& stream : executing_prefill_streams_) {
            stream->decPendingAsyncBookkeepingAndMaybeRelease();
        }
        cancelStreams(executing_prefill_streams_);
        executing_inited_kv_streams_ = 0;
        if (prepared_prefill_reserved_) {
            for (const auto& stream : running_streams_) {
                stream->decPendingAsyncBookkeepingAndMaybeRelease();
            }
            prepared_prefill_reserved_ = false;
        }
        return FIFOSchedulerBase::stop();
    }
    return absl::OkStatus();
}

void FIFOScheduler::collectPrefillPipelineMetrics(RtpLLMSchedulerMetricsCollector& collector) {
    const auto now_us           = autil::TimeUtility::currentTimeInMicroSeconds();
    last_waiting_oldest_age_us_ = 0;
    const auto observe_oldest   = [&](const StreamGroup& streams) {
        for (const auto& stream : streams) {
            last_waiting_oldest_age_us_ =
                std::max<int64_t>(last_waiting_oldest_age_us_, now_us - stream->schedulerEnqueueTimeUs());
        }
    };
    observe_oldest(waiting_streams_);
    observe_oldest(prefill_kv_waiting_streams_);
    observe_oldest(cache_ready_streams_);
    {
        std::lock_guard<std::mutex> load_lock(prefill_load_mutex_);
        observe_oldest(prefill_load_jobs_);
    }
    if (prefill_oldest_load_wait_enqueue_us_ > 0) {
        last_waiting_oldest_age_us_ =
            std::max<int64_t>(last_waiting_oldest_age_us_, now_us - prefill_oldest_load_wait_enqueue_us_);
    }
    for (const auto& group : waiting_group_queue_) {
        observe_oldest(group);
    }
    collectMetrics(collector);
    collector.report_admission = false;
}

std::optional<RtpLLMSchedulerCacheStallMetricsCollector> FIFOScheduler::updateCacheExposedWait(bool pipeline) {
    bool executor_waiting = running_streams_.empty() && executing_prefill_streams_.empty();
    if (pipeline) {
        std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
        executor_waiting = prefill_executor_waiting_ && prefill_queue_.empty();
    }
    const bool waiting_for_cache =
        executor_waiting
        && (!loading_cache_streams_.empty() || !prefill_loading_cache_streams_.empty()
            || (!loading_cache_group_queue_.empty()
                && std::any_of(loading_cache_group_queue_.front().begin(),
                               loading_cache_group_queue_.front().end(),
                               [](const auto& stream) { return stream->getStatus() == StreamState::LOADING_CACHE; })));
    if (telemetry::TelemetryRuntime::isActive()) {
        const auto observation_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        const bool cache_only_stall    = waiting_for_cache && cache_ready_streams_.empty() && waiting_streams_.empty()
                                      && waiting_group_queue_.empty() && prefill_kv_waiting_streams_.empty()
                                      && !need_fill_fake_stream_
                                      && prefill_load_reserved_ == prefill_loading_cache_streams_.size();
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
        for (const auto& stream : prefill_loading_cache_streams_) {
            observe_stream(stream);
        }
        if (!loading_cache_group_queue_.empty()) {
            for (const auto& stream : loading_cache_group_queue_.front()) {
                observe_stream(stream);
            }
        }
    }
    if (waiting_for_cache) {
        if (!cache_exposed_wait_start_) {
            cache_exposed_wait_start_ = std::chrono::steady_clock::now();
        }
        return std::nullopt;
    }
    if (!cache_exposed_wait_start_) {
        return std::nullopt;
    }

    RtpLLMSchedulerCacheStallMetricsCollector collector;
    collector.cache_exposed_wait_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                          std::chrono::steady_clock::now() - *cache_exposed_wait_start_)
                                          .count();
    cache_exposed_wait_start_.reset();
    return collector;
}

int64_t FIFOScheduler::waitingStreamsSize() {
    std::lock_guard<mutex> lock(lock_);
    return cache_ready_streams_.size() + waiting_streams_.size() + prefill_kv_waiting_streams_.size()
           + groupQueueStreamsSize(waiting_group_queue_);
}

std::vector<EngineScheduleInfo::TaskInfo> FIFOScheduler::waitingTaskList() {
    std::lock_guard<mutex> lock(lock_);
    waiting_task_list_.clear();
    waiting_task_list_.reserve(cache_ready_streams_.size() + waiting_streams_.size()
                               + prefill_kv_waiting_streams_.size() + groupQueueStreamsSize(waiting_group_queue_));
    appendTaskInfos(waiting_task_list_, cache_ready_streams_);
    appendTaskInfos(waiting_task_list_, waiting_streams_);
    appendTaskInfos(waiting_task_list_, prefill_kv_waiting_streams_);
    for (const auto& group : waiting_group_queue_) {
        appendTaskInfos(waiting_task_list_, group);
    }
    return waiting_task_list_;
}

}  // namespace rtp_llm
