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
#include <mutex>
#include <unordered_map>
#include <utility>

using namespace std;
namespace rtp_llm {

namespace {
constexpr size_t kDefaultPrefillLoadBudgetBatches = 4;
}  // namespace

FIFOScheduler::FIFOScheduler(const RuntimeConfig&                   runtime_config,
                             const ModelConfig&                     model_config,
                             const PDSepConfig&                     pd_sep_config,
                             const ParallelismConfig&               parallelism_config,
                             const ModelSpecificConfig&             model_specific_config,
                             const std::shared_ptr<KVCacheManager>& cache_manager,
                             const kmonitor::MetricsReporterPtr     metrics_reporter,
                             const int                              max_score_len):
    FIFOSchedulerBase(runtime_config,
                      model_config,
                      pd_sep_config,
                      parallelism_config,
                      model_specific_config,
                      cache_manager,
                      metrics_reporter),
    prefill_async_scheduling_(pd_sep_config.role_type == RoleType::PREFILL
                              && runtime_config.fifo_scheduler_config.prefill_async_scheduling),
    cp_force_single_prefill_(parallelism_config.prefill_cp_config.is_enabled()
                             && runtime_config.fifo_scheduler_config.cp_force_single_prefill),
    max_batch_tokens_without_cache_(
        static_cast<size_t>(std::max<int64_t>(runtime_config.fifo_scheduler_config.max_batch_tokens_without_cache, 0))),
    prefill_cp_size_(parallelism_config.prefill_cp_config.is_enabled() ?
                         static_cast<size_t>(std::max<int64_t>(parallelism_config.tp_size, 1)) :
                         1) {
    cache_load_wakeup_->owner = this;
    if (prefill_async_scheduling_) {
        RTP_LLM_LOG_INFO("Prefill pipeline load residency limit: %zu streams", prefillLoadStreamLimit());
    }
    RTP_LLM_LOG_INFO("max_generate_batch_size is [%zu], max_batch_tokens_size is [%zu], "
                     "max_batch_tokens_without_cache is [%zu], cp_force_single_prefill is [%d], "
                     "prefill_cp_size is [%zu], max_inited_kv_cache_streams is [%zu], "
                     "scheduler_poll_interval_ms is [%lld]",
                     max_generate_batch_size_,
                     max_batch_tokens_size_,
                     max_batch_tokens_without_cache_,
                     cp_force_single_prefill_,
                     prefill_cp_size_,
                     max_inited_kv_cache_streams_,
                     static_cast<long long>(poll_interval_.count()));
}

FIFOScheduler::~FIFOScheduler() {
    (void)stop();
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
}

bool FIFOScheduler::hasExtraStreams() const {
    return !waiting_group_queue_.empty() || !loading_cache_group_queue_.empty() || !executing_prefill_streams_.empty()
           || pipeline_streams_ != 0 || prefill_load_reserved_ != 0 || !prefill_kv_waiting_streams_.empty();
}

int64_t FIFOScheduler::extraOnflightStreams() const {
    return groupQueueStreamsSize(waiting_group_queue_) + groupQueueStreamsSize(loading_cache_group_queue_)
           + executing_prefill_streams_.size() + pipeline_streams_ + prefill_load_reserved_
           + prefill_kv_waiting_streams_.size();
}

void FIFOScheduler::fillExtraMetrics(RtpLLMSchedulerMetricsCollector& collector) const {
    collector.running_stream_size += executing_prefill_streams_.size();
    collector.wait_stream_size += groupQueueStreamsSize(waiting_group_queue_) + prefill_kv_waiting_streams_.size();
    collector.loading_cache_stream_size += groupQueueStreamsSize(loading_cache_group_queue_);
    collector.group_fallback_count = pending_group_fallback_count_.exchange(0, std::memory_order_relaxed);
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
        const bool success = checkInputLength(stream);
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
    if (!running_streams_.empty()) {
        return false;
    }
    // Conservative CP prefill mode: cap at one stream per round unless
    // runtime config explicitly allows CP prefill batching.
    if (cp_force_single_prefill_ && admitted_stream_count > 0) {
        return false;
    }
    if (running_streams_.size() + admitted_stream_count + 1 > max_generate_batch_size_) {
        return false;
    }

    return fitsPrefillTokenLimits(admitted_stream_count,
                                  schedule_runtime.admitted_prefill_token_size_with_cache,
                                  schedule_runtime.admitted_prefill_max_seq_len_with_cache,
                                  schedule_runtime.admitted_prefill_sequence_count,
                                  new_stream,
                                  running_streams_.size());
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
    if (cp_force_single_prefill_ && admitted_count > 0) {
        return false;
    }
    if (running_streams_.size() + admitted_count + 1 > max_generate_batch_size_) {
        return false;
    }
    size_t admitted_tokens         = 0;
    size_t admitted_max_seq_len    = 0;
    size_t admitted_sequence_count = 0;
    for (const auto& stream : streams) {
        admitted_tokens += prefillTokenCostWithCache(stream);
        admitted_max_seq_len = std::max(admitted_max_seq_len, prefillSeqLenWithCache(stream));
        admitted_sequence_count += static_cast<size_t>(stream->currentBatchSize());
    }
    return fitsPrefillTokenLimits(admitted_count,
                                  admitted_tokens,
                                  admitted_max_seq_len,
                                  admitted_sequence_count,
                                  new_stream,
                                  running_streams_.size());
}

bool FIFOScheduler::evaluateRunningMemory(const list<GenerateStreamPtr>& streams, const GenerateStreamPtr& new_stream) {
    // FIFOScheduler's own scheduling loop uses the counter-based evaluateRunningBatch();
    // this list-based FIFOSchedulerBase entry point delegates to the list overload so
    // both paths agree.
    return evaluateRunningBatch(streams, new_stream);
}

bool FIFOScheduler::fitsPrefillTokenLimits(size_t                   admitted_stream_count,
                                           size_t                   admitted_tokens,
                                           size_t                   admitted_max_seq_len,
                                           size_t                   admitted_sequence_count,
                                           const GenerateStreamPtr& candidate,
                                           size_t                   running_token_reserve) const {
    // Preserve the historical singleton fast path for all execution modes,
    // including when the batch token budget is smaller than the prompt or zero.
    if (admitted_stream_count == 0 && candidate->contextLength() + running_token_reserve < int(max_seq_len_)) {
        return true;
    }

    // Preserve the existing one-token reserve for each already-running stream.
    // Prefill is not mixed with a running batch, so this is normally zero, but
    // keeping it here makes both callers retain the original boundary semantics.
    if (running_token_reserve >= max_batch_tokens_size_) {
        return false;
    }
    // Admission partitions execution modes before reaching this helper. On this
    // budget path, only prefill-only batches may fill the cap; generation retains its strict reserve.
    const bool prefill_only     = isPrefillOnly(candidate);
    const auto available_tokens = max_batch_tokens_size_ - running_token_reserve - (prefill_only ? 0 : 1);

    // Include reused prefixes. Subtraction avoids overflow in the token sum.
    if (admitted_tokens > available_tokens) {
        return false;
    }
    const auto candidate_tokens = prefillTokenCostWithCache(candidate);
    if (candidate_tokens > available_tokens - admitted_tokens) {
        return false;
    }

    // The model executes prefill as a padded rectangle. Use the full logical
    // sequence length (prefix included) and the real sequence width represented
    // by currentBatchSize(). Division and subtraction avoid overflow in both
    // max_seq_len * width and the combined sequence count.
    const auto candidate_sequence_count = static_cast<size_t>(candidate->currentBatchSize());
    const auto max_seq_len              = std::max(admitted_max_seq_len, prefillSeqLenWithCache(candidate));
    if (max_seq_len == 0) {
        return true;
    }
    const auto max_sequence_count = available_tokens / max_seq_len;
    return admitted_sequence_count <= max_sequence_count
           && candidate_sequence_count <= max_sequence_count - admitted_sequence_count;
}

size_t FIFOScheduler::prefillTokenCostWithoutCache(const GenerateStreamPtr& stream) const {
    // Match the token count that CP presents to the model after per-sequence padding.
    auto token_count = static_cast<size_t>(std::max(stream->contextLength(), 0));
    if (prefill_cp_size_ > 1) {
        token_count = makeZigzagTokenLayout(token_count, prefill_cp_size_).padded_token_count;
    }
    return token_count * static_cast<size_t>(stream->currentBatchSize());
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
                   + count_inited(prefill_kv_waiting_streams_) + executing_inited_kv_streams_ + pipeline_inited_streams_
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
    return stop_ || schedule_trigger_ || !running_streams_.empty() || cache_load_completed;
}

void FIFOScheduler::admitWaitingStreams(list<GenerateStreamPtr>&       waiting_streams,
                                        const list<GenerateStreamPtr>& already_admitted_streams,
                                        bool                           allow_admission) {
    RTP_LLM_PROFILE_FUNCTION();
    last_admitted_context_batch_size_ = 0;
    last_admitted_context_token_size_ = 0;
    last_waiting_oldest_age_us_       = 0;
    const auto   now_us               = autil::TimeUtility::currentTimeInMicroSeconds();
    const size_t inited_kv_streams    = max_inited_kv_cache_streams_ > 0 ? countInitedKVCacheStreams() : 0;

    // Explicit groups are scheduled through enqueueGroup() and the dedicated group
    // queues. group_id/group_size on a stream in waiting_streams are status metadata;
    // they must not delay or isolate ordinary FIFO admission.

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
            schedule_runtime.forward_prefill_token_size_without_cache += prefillTokenCostWithoutCache(stream);
        }
    }

    for (auto* candidates : {&cache_ready_streams_, &waiting_streams}) {
        for (auto it = candidates->begin(); it != candidates->end();) {
            auto  current = it++;
            auto& stream  = *current;
            last_waiting_oldest_age_us_ =
                std::max(last_waiting_oldest_age_us_, now_us - stream->schedulerEnqueueTimeUs());

            if (stream->checkTimeoutAndHasError()) {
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

            // Check admission capacity and memory constraints.
            //
            // Some PD decode streams already carry CanRun before entering FIFO: DecodeRpcServer uses
            // CanRun to drive the pre-enqueue KV allocation path. CanRun is a permanent event, so it
            // cannot be used as proof that FIFO has admitted this stream in the current scheduling
            // round. Always run FIFO capacity checks and only advance streams admitted here.
            const bool already_inited_kv = stream->curBlocksNum() > 0;
            if (max_inited_kv_cache_streams_ > 0 && !already_inited_kv
                && inited_kv_streams + schedule_runtime.newly_inited_kv_streams >= max_inited_kv_cache_streams_) {
                continue;
            }

            if (!evaluateRunningBatch(schedule_runtime, stream)) {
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

            if (scheduling_progress) {
                // A failed KV allocation owns no work this round and must not pin its execution mode.
                if (!has_execution_mode) {
                    has_execution_mode      = true;
                    scheduling_prefill_only = prefill_only;
                }
                // Admission limits cover every stream that made progress in this
                // round, including an async cache load. Otherwise multiple pending
                // loads can oversubscribe max_generate_batch_size before any one of
                // them reaches RUNNING.
                ++schedule_runtime.admitted_stream_count;
                schedule_runtime.admitted_prefill_token_size_with_cache += prefillTokenCostWithCache(stream);
                schedule_runtime.admitted_prefill_max_seq_len_with_cache =
                    std::max(schedule_runtime.admitted_prefill_max_seq_len_with_cache, prefillSeqLenWithCache(stream));
                schedule_runtime.admitted_prefill_sequence_count += static_cast<size_t>(stream->currentBatchSize());
                if (kv_initialized) {
                    ++schedule_runtime.newly_inited_kv_streams;
                }
                if (stream->isContextStream()) {
                    ++last_admitted_context_batch_size_;
                    last_admitted_context_token_size_ += stream->contextLength();
                    if (new_state == StreamState::RUNNING) {
                        schedule_runtime.forward_prefill_token_size_without_cache +=
                            prefillTokenCostWithoutCache(stream);
                    }
                }
            }

            if (new_state != state) {
                addStreamToNewState(stream, new_state);
                candidates->erase(current);
            }
        }
    }
}

namespace {

constexpr auto kPrefillMetricsInterval = std::chrono::milliseconds(20);

bool needsLocalContinuation(const GenerateStreamPtr& stream) {
    return !stream->queryPdSep() && stream->generateConfig()->max_new_tokens > 1;
}

void rejectIneligiblePrefill(const GenerateStreamPtr& stream) {
    stream->reportError(ErrorCode::LONG_PROMPT_ERROR, "request exceeds singleton Prefill batch limits");
    stream->moveToNext();
}

bool waitingForPrefillKv(const GenerateStreamPtr& stream, StreamState state) {
    return state == StreamState::WAITING && stream->isContextStream()
           && (stream->hasEvent(StreamEvents::PrefillPreparationStarted) || stream->hasEvent(StreamEvents::CanRun))
           && !stream->hasEvent(StreamEvents::LoadInitiated);
}

}  // namespace

void FIFOScheduler::advanceLoadingGroup(StreamGroup& group, bool retry_capacity, bool pipeline) {
    bool earlier_member_waits_for_kv = false;
    for (auto it = group.begin(); it != group.end();) {
        // Ready context members have not executed yet. Advancing RUNNING would
        // perform decode KV maintenance in PDFUSION and can prune prefix pages
        // still needed by their first prefill. Continue polling terminal events.
        if ((*it)->getStatus() == StreamState::RUNNING && (*it)->isContextStream() && !(*it)->checkTimeoutAndHasError()
            && !(*it)->hasEvent(StreamEvents::GenerateDone)) {
            ++it;
            continue;
        }
        if ((!retry_capacity || (pipeline && earlier_member_waits_for_kv))
            && waitingForPrefillKv(*it, (*it)->getStatus())) {
            prefill_group_waiting_for_capacity_ = true;
            earlier_member_waits_for_kv         = true;
            ++it;
            continue;
        }
        const auto state_before = (*it)->getStatus();
        auto       state        = pipeline ? (*it)->preparePrefill() : (*it)->moveToNext();
        // Legacy cache completion returns to WAITING, but this group already owns its admission.
        // Resume it immediately so a ready group does not consume another scheduling round.
        if (!pipeline && state_before == StreamState::LOADING_CACHE && state == StreamState::WAITING
            && (retry_capacity || !waitingForPrefillKv(*it, state))) {
            state = (*it)->moveToNext();
        }
        if (prefill_async_scheduling_ && waitingForPrefillKv(*it, state)) {
            prefill_group_waiting_for_capacity_ = true;
            earlier_member_waits_for_kv         = true;
        }
        if (state == StreamState::FINISHED) {
            if (state_before == StreamState::READY) {
                (*it)->decPendingAsyncBookkeepingAndMaybeRelease();
            }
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

void FIFOScheduler::dispatchPreparedGroup(StreamGroup& group, bool pipeline) {
    const auto prepared = pipeline ? StreamState::READY : StreamState::RUNNING;
    if (std::all_of(
            group.begin(), group.end(), [prepared](const auto& stream) { return stream->getStatus() == prepared; })) {
        moveGroupToNewStreams(group);
    }
    if (!group.empty()) {
        // Keep both pending loads and quota-deferred ready members in their
        // original group, ahead of later groups.
        moveGroupToAllocatingGroup(group);
    }
}

void FIFOScheduler::evaluateLoadingCacheGroupQueue(bool retry_capacity, bool pipeline) {
    if (loading_cache_group_queue_.empty()) {
        return;
    }

    auto& group = loading_cache_group_queue_.front();
    advanceLoadingGroup(group, retry_capacity, pipeline);
    if (group.empty()) {
        loading_cache_group_queue_.pop_front();
        return;
    }
    if (!loadingGroupReady(pipeline)) {
        return;
    }
    if (!running_streams_.empty()) {
        return;
    }

    moveGroupToNewStreams(group);
    if (group.empty()) {
        loading_cache_group_queue_.pop_front();
    }
}

bool FIFOScheduler::loadingGroupReady(bool pipeline) const {
    const auto prepared = pipeline ? StreamState::READY : StreamState::RUNNING;
    return !loading_cache_group_queue_.empty() && !loading_cache_group_queue_.front().empty()
           && std::all_of(loading_cache_group_queue_.front().begin(),
                          loading_cache_group_queue_.front().end(),
                          [prepared](const auto& stream) { return stream->getStatus() == prepared; });
}

void FIFOScheduler::evaluateWaitingGroupQueue(bool retry_capacity, bool pipeline) {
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
        if (pipeline && !fitsPrefillTokenLimits(0, 0, 0, 0, stream, 0)) {
            rejectIneligiblePrefill(stream);
            group.erase(current);
            continue;
        }
        if (!retry_capacity && waitingForPrefillKv(stream, stream->getStatus())) {
            prefill_group_waiting_for_capacity_ = true;
            if (pipeline) {
                break;
            }
            continue;
        }
        const bool already_inited_kv = stream->curBlocksNum() > 0;
        if (max_inited_kv_cache_streams_ > 0 && !already_inited_kv
            && inited_kv_streams + newly_inited_kv_streams >= max_inited_kv_cache_streams_) {
            if (pipeline) {
                break;
            }
            continue;
        }
        if (!evaluateRunningBatch(admitted_streams, stream)) {
            if (pipeline) {
                break;
            }
            continue;
        }

        if (!pipeline && !stream->hasEvent(StreamEvents::CanRun)) {
            stream->reportEvent(StreamEvents::CanRun);
        }
        const auto state = pipeline ? stream->preparePrefill() : stream->moveToNext();
        if (!already_inited_kv
            && ((prefill_async_scheduling_ && state == StreamState::LOADING_CACHE) || stream->curBlocksNum() > 0)) {
            ++newly_inited_kv_streams;
        }
        if (state == StreamState::FINISHED) {
            group.erase(current);
            continue;
        }
        if (state == StreamState::WAITING) {
            // In the Prefill pipeline the residual group keeps its blocked head.
            // The legacy scan can also see DECODE rows that still need one transition.
            if (prefill_async_scheduling_ && waitingForPrefillKv(stream, state)) {
                prefill_group_waiting_for_capacity_ = true;
            }
            if (pipeline) {
                break;
            }
            continue;
        }
        RTP_LLM_CHECK_WITH_INFO(state == (pipeline ? StreamState::READY : StreamState::RUNNING)
                                    || state == StreamState::LOADING_CACHE,
                                "group stream must be prepared or loading after scheduler admission");
        admitted_streams.splice(admitted_streams.end(), group, current);
    }

    if (group.empty()) {
        waiting_group_queue_.pop_front();
        if (admitted_streams.empty()) {
            return;
        }
        dispatchPreparedGroup(admitted_streams, pipeline);
        return;
    }

    if (!admitted_streams.empty()) {
        RTP_LLM_LOG_DEBUG("group partially admitted; keeping residual group at queue head: "
                          "original=%zu admitted=%zu deferred=%zu",
                          original_size,
                          admitted_streams.size(),
                          group.size());
        dispatchPreparedGroup(admitted_streams, pipeline);
        pending_group_fallback_count_.fetch_add(1, std::memory_order_relaxed);
    }
}

absl::StatusOr<list<GenerateStreamPtr>> FIFOScheduler::schedule() {
    unique_lock<mutex> lock(lock_);
    if (need_fill_fake_stream_ || !loading_cache_streams_.empty() || !loading_cache_group_queue_.empty()
        || !waiting_group_queue_.empty()) {
        // A cache callback can notify between the wait predicate and the atomic
        // unlock-and-sleep. Keep a bounded poll for that missed-notification case.
        const bool loading_group_cache =
            !loading_cache_group_queue_.empty()
            && std::any_of(loading_cache_group_queue_.front().begin(),
                           loading_cache_group_queue_.front().end(),
                           [](const auto& stream) { return stream->getStatus() == StreamState::LOADING_CACHE; });
        const bool loading_cache =
            prefill_async_scheduling_ && (!loading_cache_streams_.empty() || loading_group_cache);
        const auto wait_interval =
            loading_cache ? std::min(poll_interval_, std::chrono::milliseconds(3)) : poll_interval_;
        cond_.wait_for(lock, wait_interval, [this] { return waitPredicate(); });
    } else if (!waiting_streams_.empty() || !cache_ready_streams_.empty()) {
        // No running work can release capacity. Poll PD-held block releases without turning a
        // large retryable queue into a tight malloc/eviction loop.
        cond_.wait_for(lock, std::chrono::milliseconds(100), [this] { return waitPredicate(); });
    } else {
        cond_.wait(lock, [this] { return waitPredicate(); });
    }

    if (prefill_async_scheduling_ && stop_) {
        return list<GenerateStreamPtr>{};
    }

    schedule_trigger_                 = false;
    last_admitted_context_batch_size_ = 0;
    last_admitted_context_token_size_ = 0;
    last_waiting_oldest_age_us_       = 0;

    evaluateAndUpdateStreams(running_streams_);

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
            if (!group_barrier) {
                admitWaitingStreams(waiting_streams_, new_streams_);
            } else {
                // Do not admit another waiting stream after a group arrives.
                // The current normal lane (including completed cache loads)
                // drains to an isolated group boundary.
                prefer_group_next_ = true;
                if (prefill_async_scheduling_) {
                    admitWaitingStreams(waiting_streams_, new_streams_, false);
                }
            }
        } else if (prefill_async_scheduling_) {
            // The async worker may prepare another batch while a group executes.
            // Keep cache completion and cancellation moving without mixing lanes.
            evaluateAndUpdateStreams(loading_cache_streams_);
            admitWaitingStreams(waiting_streams_, new_streams_, false);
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

        const bool has_normal_waiting = !cache_ready_streams_.empty() || !waiting_streams_.empty();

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

    // Prepare the currently runnable batch immediately. Requests arriving after
    // this snapshot belong to the next batch; token budgets remain upper bounds.
    if (prefill_async_scheduling_ && stop_) {
        return list<GenerateStreamPtr>{};
    }

    if (auto stall = updateCacheExposedWait(); stall && metrics_reporter_) {
        metrics_reporter_->report<RtpLLMSchedulerMetrics, RtpLLMSchedulerCacheStallMetricsCollector>(nullptr, &*stall);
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

    auto                                       prepared = running_streams_;
    std::vector<std::shared_ptr<AsyncContext>> loads;
    if (prefill_async_scheduling_) {
        const auto collect = [&loads](const StreamGroup& streams) {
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
    }
    // onDone may invoke its callback inline for an already-completed load.
    // Register only after releasing lock_ so the wakeup never recursively locks it.
    lock.unlock();
    std::weak_ptr<CacheLoadWakeup> wakeup = cache_load_wakeup_;
    for (const auto& context : loads) {
        context->onDone([wakeup](ErrorInfo) {
            if (auto state = wakeup.lock()) {
                std::lock_guard<std::mutex> guard(state->mutex);
                if (state->owner) {
                    state->owner->notifyCacheLoadCompleted();
                }
            }
        });
    }
    return prepared;
}

size_t FIFOScheduler::prefillLoadStreamLimit() const {
    return max_inited_kv_cache_streams_ ? max_inited_kv_cache_streams_ :
                                          kDefaultPrefillLoadBudgetBatches * max_generate_batch_size_;
}

bool FIFOScheduler::dispatchPrefillLoads(bool retry_capacity) {
    if (prefill_serial_load_pending_ || (!retry_capacity && !prefill_kv_waiting_streams_.empty())
        || (!loading_cache_group_queue_.empty()
            && std::any_of(loading_cache_group_queue_.front().begin(),
                           loading_cache_group_queue_.front().end(),
                           needsLocalContinuation))) {
        return false;
    }
    const auto retry_head = prefill_kv_head_.lock();
    if (retry_head && retry_head->getStatus() != StreamState::FINISHED
        && (prefill_kv_waiting_streams_.empty() || retry_head != prefill_kv_waiting_streams_.front())) {
        // The previous capacity head still owns the only retry in flight.
        return false;
    }
    const auto group_waits_for_kv = [](const StreamGroupQueue& groups) {
        return !groups.empty() && std::any_of(groups.front().begin(), groups.front().end(), [](const auto& stream) {
            return waitingForPrefillKv(stream, stream->getStatus());
        });
    };
    const bool group_blocked =
        group_waits_for_kv(waiting_group_queue_) || group_waits_for_kv(loading_cache_group_queue_);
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
    // Cache residency has its own budget and can cover requests beyond the queued batch.
    const size_t limit  = prefillLoadStreamLimit();
    size_t       inited = countInitedKVCacheStreams();
    StreamGroup  admitted;
    // When both lanes are blocked, retry the ordinary capacity queue so a
    // waiting group cannot prevent that queue from draining. Hold fresh jobs.
    while (!prefill_kv_waiting_streams_.empty() || (!group_blocked && !waiting_streams_.empty())) {
        // A retry remains parked until it has credit, then runs alone. A
        // concurrent completion can return its mailbox entry without splitting
        // or reordering a prefix of retries.
        const bool  retrying = !prefill_kv_waiting_streams_.empty();
        auto&       waiters  = retrying ? prefill_kv_waiting_streams_ : waiting_streams_;
        auto        current  = waiters.begin();
        const auto& stream   = *current;
        if (!fitsPrefillTokenLimits(0, 0, 0, 0, stream, 0)) {
            rejectIneligiblePrefill(stream);
            waiters.erase(current);
            continue;
        }
        const bool already_inited = stream->curBlocksNum() > 0;
        if (!already_inited && inited >= limit) {
            break;
        }
        const bool serial = needsLocalContinuation(stream);
        if (serial
            && (prefill_load_reserved_ != 0 || pipeline_streams_ != 0 || !cache_ready_streams_.empty()
                || !loading_cache_group_queue_.empty())) {
            if (admitted.empty()) {
                return pipeline_streams_ != 0;
            }
            break;
        }
        if (telemetry::TelemetryRuntime::isActive()) {
            stream->recordPrefillLoadAdmissionTime(autil::TimeUtility::currentTimeInMicroSeconds());
        }
        inited += !already_inited;
        ++prefill_load_reserved_;
        RTP_LLM_CHECK(prefill_load_reserved_streams_.insert(stream.get()).second);
        if (retrying) {
            prefill_kv_head_ = stream;
        }
        admitted.splice(admitted.end(), waiters, current);
        prefill_serial_load_pending_ = serial;
        if (retrying || serial) {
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
    StreamGroup                                     deferred_jobs;
    StreamGroup                                     finished;
    std::optional<uint64_t>                         first_blocked_generation;
    std::vector<std::pair<GenerateStreamPtr, bool>> loading_changes;
    int64_t                                         admitted_rows   = 0;
    int64_t                                         admitted_tokens = 0;

    void recordLoading(const GenerateStreamPtr& stream, bool loading, bool enabled) {
        if (enabled) {
            loading_changes.emplace_back(stream, loading);
        }
    }
};

void FIFOScheduler::publishPrefillLoadUpdate(PrefillLoadUpdate& update) {
    if (update.ready.empty() && update.blocked.empty() && update.finished.empty() && update.loading_changes.empty()
        && update.admitted_rows == 0) {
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
        if (!update.blocked.empty()) {
            // Unattempted jobs return to the scheduler behind the blocked head.
            // Include mailbox submissions that raced with the failed allocation.
            std::lock_guard<std::mutex> load_lock(prefill_load_mutex_);
            update.deferred_jobs.splice(update.deferred_jobs.end(), prefill_load_jobs_);
            prefer_group_next_ = false;
        }
        const size_t resolved =
            update.ready.size() + update.blocked.size() + update.finished.size() + update.deferred_jobs.size();
        schedule = resolved || loading_changed || update.admitted_rows;
        last_admitted_context_batch_size_ += update.admitted_rows;
        last_admitted_context_token_size_ += update.admitted_tokens;
        for (const auto* resolved_streams : {&update.ready, &update.blocked, &update.finished, &update.deferred_jobs}) {
            for (const auto& stream : *resolved_streams) {
                RTP_LLM_CHECK(prefill_load_reserved_streams_.erase(stream.get()) == 1);
                if (resolved_streams != &update.blocked && resolved_streams != &update.deferred_jobs
                    && prefill_kv_head_.lock() == stream) {
                    prefill_kv_head_.reset();
                }
            }
        }
        prefill_load_reserved_ -= resolved;
        if (resolved && prefill_load_reserved_ == 0) {
            prefill_serial_load_pending_ = false;
        }
        cache_ready_streams_.splice(cache_ready_streams_.end(), update.ready);
        if (!update.blocked.empty()) {
            const auto head = prefill_kv_head_.lock();
            if (head == update.blocked.front()) {
                prefill_kv_waiting_streams_.splice(prefill_kv_waiting_streams_.begin(), update.blocked);
            } else {
                if (!head || head->getStatus() == StreamState::FINISHED) {
                    prefill_kv_head_ = update.blocked.front();
                }
                prefill_kv_waiting_streams_.splice(prefill_kv_waiting_streams_.end(), update.blocked);
                // Another in-flight load can fail before the current head's retry is attempted.
                if (!update.deferred_jobs.empty() && head == update.deferred_jobs.front()) {
                    prefill_kv_waiting_streams_.splice(
                        prefill_kv_waiting_streams_.begin(), update.deferred_jobs, update.deferred_jobs.begin());
                }
            }
            waiting_streams_.splice(waiting_streams_.begin(), update.deferred_jobs);
        }
        // Another waiter may have consumed a capacity notification while
        // this failed allocation was still on the Load Worker.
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

StreamState FIFOScheduler::advancePrefillLoad(const GenerateStreamPtr& stream, PrefillLoadUpdate& update) {
    if (stop_ && !stream->hasError()) {
        stream->reportError(ErrorCode::CANCELLED, "Prefill load stopped");
    }
    const bool observe_initial_load = metrics_reporter_ && stream->getStatus() == StreamState::WAITING
                                      && !stream->hasEvent(StreamEvents::LoadInitiated);
    const auto state = stream->preparePrefill();
    if (observe_initial_load && stream->hasEvent(StreamEvents::LoadInitiated)) {
        ++update.admitted_rows;
        update.admitted_tokens += stream->contextLength();
    }
    return state;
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
        fallback_interval(fallback_interval), fallback_at(Clock::now() + fallback_interval) {}

    StreamGroup waitForWork(FIFOScheduler& scheduler, StreamGroup& jobs);
    void        prioritizeCompletions(StreamGroup& active);
    void        resume(StreamGroup& active, GenerateStream* stream, StreamGroup::iterator before);

    StreamGroup                                                parked;
    std::unordered_map<GenerateStream*, StreamGroup::iterator> parked_index;
    std::vector<std::weak_ptr<GenerateStream>>                 completions;
    const std::chrono::milliseconds                            fallback_interval;
    Clock::time_point                                          fallback_at;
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

FIFOScheduler::StreamGroup FIFOScheduler::PrefillLoadWorker::waitForWork(FIFOScheduler& scheduler, StreamGroup& jobs) {
    StreamGroup active;
    {
        std::unique_lock<std::mutex> lock(scheduler.prefill_load_mutex_);
        const auto                   has_work = [&] {
            return scheduler.stop_ || !scheduler.prefill_load_completions_.empty()
                   || !scheduler.prefill_load_jobs_.empty();
        };
        if (parked.empty()) {
            scheduler.prefill_load_changed_.wait(lock, has_work);
        } else {
            scheduler.prefill_load_changed_.wait_until(lock, fallback_at, has_work);
        }
        completions.swap(scheduler.prefill_load_completions_);
        jobs.splice(jobs.end(), scheduler.prefill_load_jobs_);
    }
    if (scheduler.stop_) {
        active.splice(active.end(), parked);
        parked_index.clear();
        return active;
    }
    const auto now = Clock::now();
    prioritizeCompletions(active);
    if (now >= fallback_at) {
        // Bound cancellation, media polling and missed completion notices.
        active.splice(active.end(), parked);
        parked_index.clear();
        fallback_at = now + fallback_interval;
    }
    return active;
}

void FIFOScheduler::runPrefillLoad(std::chrono::milliseconds fallback_poll_interval) {
    PrefillLoadWorker worker(fallback_poll_interval);
    PrefillLoadUpdate update;
    while (true) {
        StreamGroup jobs;
        auto        active          = worker.waitForWork(*this, jobs);
        const bool  observe_loading = metrics_reporter_ || telemetry::TelemetryRuntime::isActive();
        while (!active.empty() || !jobs.empty()) {
            if (!worker.parked.empty()) {
                // A transfer may settle while this worker initializes a preceding row.
                {
                    std::lock_guard<std::mutex> lock(prefill_load_mutex_);
                    worker.completions.swap(prefill_load_completions_);
                }
                worker.prioritizeCompletions(active);
            }
            auto&       work       = active.empty() ? jobs : active;
            auto        current    = work.begin();
            const auto& stream     = *current;
            const auto  generation = prefill_capacity_generation_.load(std::memory_order_acquire);
            const auto  state      = advancePrefillLoad(stream, update);
            if (state == StreamState::READY) {
                update.recordLoading(stream, false, observe_loading);
                update.ready.splice(update.ready.end(), work, current);
                // Expose Ready before the next row can block in KV initialization.
                publishPrefillLoadUpdate(update);
                continue;
            }
            if (state == StreamState::FINISHED) {
                update.recordLoading(stream, false, observe_loading);
                update.finished.splice(update.finished.end(), work, current);
                continue;
            }
            if (waitingForPrefillKv(stream, state)) {
                update.recordLoading(stream, false, observe_loading);
                update.first_blocked_generation = generation;
                update.blocked.splice(update.blocked.end(), work, current);
                update.deferred_jobs.splice(update.deferred_jobs.end(), jobs);
                publishPrefillLoadUpdate(update);
                continue;
            }
            watchPrefillLoad(stream);
            const bool loading = state == StreamState::LOADING_CACHE;
            update.recordLoading(stream, loading, observe_loading);
            worker.parked_index.emplace(stream.get(), current);
            worker.parked.splice(worker.parked.end(), work, current);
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

void FIFOScheduler::appendReadyPrefill(QueuedPrefillBatch& batch) {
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
        budget.forward_prefill_token_size_without_cache += prefillTokenCostWithoutCache(stream);
    };
    for (const auto& stream : batch.streams) {
        account(stream);
    }

    const auto at_capacity = [&] {
        // Adding a request cannot reduce the padded length, and every Ready request needs a row.
        const auto padded_length = budget.admitted_prefill_max_seq_len_with_cache;
        return (cp_force_single_prefill_ && budget.admitted_stream_count > 0)
               || budget.admitted_stream_count >= max_generate_batch_size_
               || (padded_length != 0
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
        if (!fitsPrefillTokenLimits(0, 0, 0, 0, stream, 0)) {
            rejectIneligiblePrefill(stream);
            stream->decPendingAsyncBookkeepingAndMaybeRelease();
            cache_ready_streams_.erase(current);
            continue;
        }
        const bool serial = needsLocalContinuation(stream);
        if ((!batch.streams.empty() && isPrefillOnly(batch.streams.front()) != isPrefillOnly(stream))
            || !evaluateRunningBatch(budget, stream)) {
            break;
        }
        if (metrics_reporter_ || telemetry::TelemetryRuntime::isActive()) {
            stream->recordPrefillCandidateJoinTime(autil::TimeUtility::currentTimeInMicroSeconds(), /*ordinary=*/true);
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
    if (prefill_serial_batch_ || prefill_queue_.empty() || cache_ready_streams_.empty() || !waiting_group_queue_.empty()
        || loadingGroupReady(/*pipeline=*/true)) {
        return;
    }
    auto& batch = prefill_queue_.front();
    if (!batch.grouped) {
        appendReadyPrefill(batch);
        prefill_serial_batch_ = batch.serial;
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
        if (batch->streams.empty()) {
            if (batch->serial) {
                prefill_serial_batch_ = false;
            }
            batch = prefill_queue_.erase(batch);
        } else {
            ++batch;
        }
    }
}

bool FIFOScheduler::retireInvalidPrefill() {
    bool       ready_retired = false;
    const auto retire_error  = [](const GenerateStreamPtr& stream) {
        return stream->checkTimeoutAndHasError() && stream->moveToNext() == StreamState::FINISHED;
    };
    waiting_streams_.remove_if(retire_error);
    prefill_kv_waiting_streams_.remove_if(retire_error);
    for (auto* groups : {&waiting_group_queue_, &loading_cache_group_queue_}) {
        for (auto it = groups->begin(); it != groups->end();) {
            it->remove_if([&](const GenerateStreamPtr& stream) {
                const bool ready = stream->getStatus() == StreamState::READY;
                if (!retire_error(stream)) {
                    return false;
                }
                if (ready) {
                    stream->decPendingAsyncBookkeepingAndMaybeRelease();
                    ready_retired = true;
                }
                return true;
            });
            if (it->empty()) {
                it = groups->erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto it = cache_ready_streams_.begin(); it != cache_ready_streams_.end();) {
        if ((*it)->checkTimeoutAndHasError()) {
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
    // Drain groups admitted before the ordinary head. They can hold the pages
    // it needs until all members finish preparing and execute together.
    evaluateLoadingCacheGroupQueue(retry_capacity, /*pipeline=*/true);
    const auto kv_head = prefill_kv_head_.lock();
    const bool waiting_for_kv =
        !prefill_kv_waiting_streams_.empty() || (kv_head && kv_head->getStatus() != StreamState::FINISHED);
    if (!waiting_for_kv && new_streams_.empty() && !prefer_group_next_ && cache_ready_streams_.empty()
        && !waiting_group_queue_.empty() && !waiting_streams_.empty()) {
        // Give ordinary work first access to the credits returned by a full group.
        const auto reserved_before = prefill_load_reserved_;
        if (dispatchPrefillLoads()) {
            return;
        }
        prefer_group_next_ = prefill_load_reserved_ > reserved_before;
    }
    if (!waiting_for_kv && new_streams_.empty() && (prefer_group_next_ || cache_ready_streams_.empty())
        && prefill_load_reserved_ == 0 && !waiting_group_queue_.empty() && !prefill_serial_load_pending_
        && !std::any_of(cache_ready_streams_.begin(), cache_ready_streams_.end(), needsLocalContinuation)) {
        const auto& next_group = waiting_group_queue_.front();
        if (!std::any_of(next_group.begin(), next_group.end(), needsLocalContinuation)
            || (pipeline_streams_ == 0 && cache_ready_streams_.empty() && prefill_load_reserved_ == 0)) {
            evaluateWaitingGroupQueue(retry_capacity, /*pipeline=*/true);
        }
    }
    if (new_streams_.empty()) {
        return;
    }

    QueuedPrefillBatch group;
    group.grouped = true;
    group.leased  = true;
    for (auto it = new_streams_.begin(); it != new_streams_.end();) {
        auto        current   = it++;
        const auto& stream    = *current;
        const auto  state     = stream->getStatus();
        const bool  has_lease = stream->hasPendingAsyncBookkeeping();
        RTP_LLM_CHECK_WITH_INFO(state == StreamState::READY && has_lease,
                                "Prefill group cannot queue request=%ld state=%s has_lease=%d",
                                stream->streamId(),
                                StreamStateToString(state).c_str(),
                                has_lease);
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
    if (metrics_reporter_ || telemetry::TelemetryRuntime::isActive()) {
        const auto join_us = autil::TimeUtility::currentTimeInMicroSeconds();
        for (const auto& stream : group.streams) {
            stream->recordPrefillCandidateJoinTime(join_us, /*ordinary=*/false);
        }
    }
    prefill_queue_.push_back(std::move(group));
}

bool FIFOScheduler::prepareQueuedPrefill(QueuedPrefillBatch& discarded, bool retry_capacity) {
    {
        std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
        pruneInvalidQueuedPrefill(discarded);
        if (prefill_serial_batch_) {
            return false;
        }
    }

    evaluateAndUpdateStreams(running_streams_);
    if (!running_streams_.empty()) {
        QueuedPrefillBatch          continuation{running_streams_, 0, false, true, false};
        std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
        prefill_queue_.push_back(std::move(continuation));
        prefill_serial_batch_ = true;
        prefill_queue_changed_.notify_one();
        return false;
    }
    bool queue_has_room;
    {
        std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
        queue_has_room = prefill_queue_.empty();
    }
    if (queue_has_room) {
        preparePrefillGroup(retry_capacity);
    }

    bool can_dispatch_loads;
    {
        std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
        refreshQueuedPrefill();
        if (!prefill_serial_batch_ && prefill_queue_.empty() && !cache_ready_streams_.empty()) {
            QueuedPrefillBatch batch;
            appendReadyPrefill(batch);
            if (!batch.streams.empty()) {
                prefill_serial_batch_ = batch.serial;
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
                      && waiting_group_queue_.empty() && loading_cache_group_queue_.empty()
                      && prefill_load_reserved_ == 0 && prefill_kv_waiting_streams_.empty();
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
            // Leave a capacity notification pending until there is a waiter to consume it.
            // The Load Worker may still be publishing a failed allocation.
            const bool capacity_changed = (prefill_group_waiting_for_capacity_ || !prefill_kv_waiting_streams_.empty())
                                          && prefill_group_capacity_changed_.exchange(false, std::memory_order_acq_rel);
            const bool retry_capacity = capacity_changed || now >= next_capacity_retry;
            if (retry_capacity) {
                next_capacity_retry                 = now + capacity_interval;
                prefill_group_waiting_for_capacity_ = false;
            }
            schedule_trigger_ = false;
            ready_retired     = retireInvalidPrefill();
            if (prepareQueuedPrefill(discarded, retry_capacity)) {
                dispatchPrefillLoads(retry_capacity);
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
            reportFilteredPrefillClaims(discarded.streams, "prune");
            completeQueuedPrefill(std::move(discarded));
        }
        watchPrefillGroupLoads(loads);
        metrics.report(metrics_reporter_);
    }
}

void FIFOScheduler::reportFilteredPrefillClaims(const StreamGroup& streams, const char* stage) {
    if (!metrics_reporter_) {
        return;
    }
    for (const auto& stream : streams) {
        kmonitor::MetricsTags tags("stage", stage);
        const auto            code   = stream->statusInfo().code();
        const char*           reason = code == ErrorCode::CANCELLED        ? "cancelled" :
                                       code == ErrorCode::GENERATE_TIMEOUT ? "timeout" :
                                                                             "error";
        tags.AddTag("reason", reason);
        RtpLLMPrefillClaimFilteredMetricsCollector sample;
        metrics_reporter_->report<RtpLLMSchedulerMetrics, RtpLLMPrefillClaimFilteredMetricsCollector>(&tags, &sample);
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
    QueuedPrefillBatch discarded;
    discarded.leased = true;
    if (batch.leased) {
        for (auto it = batch.streams.begin(); it != batch.streams.end();) {
            auto        current = it++;
            const auto& stream  = *current;
            if (stream->claimForExecution(batch.claim_time_us)) {
                continue;
            }
            const bool inited = stream->curBlocksNum() > 0;
            batch.inited_streams -= inited;
            discarded.inited_streams += inited;
            discarded.streams.splice(discarded.streams.end(), batch.streams, current);
        }
        prefill_claimed_streams_ += batch.streams.size();
    }
    lock.unlock();
    notifyCacheLoadCompleted();
    if (!discarded.streams.empty()) {
        reportFilteredPrefillClaims(discarded.streams, "claim");
        completeQueuedPrefill(std::move(discarded));
    }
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
        if (batch.claim_time_us > 0) {
            std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
            RTP_LLM_CHECK_WITH_INFO(prefill_claimed_streams_ >= stream_count,
                                    "Prefill completion count mismatch: claim_time_us=%ld claimed=%zu completing=%zu",
                                    batch.claim_time_us,
                                    prefill_claimed_streams_,
                                    stream_count);
            prefill_claimed_streams_ -= stream_count;
        }
        if (!batch.streams.empty()) {
            RTP_LLM_CHECK_WITH_INFO(batch.serial && running_streams_.empty(),
                                    "Prefill continuation overlaps queued work");
            running_streams_.splice(running_streams_.end(), batch.streams);
            active_admission_lane_ = AdmissionLane::NORMAL;
        }
        schedule_trigger_ = true;
    }
    if (batch.serial) {
        {
            std::lock_guard<std::mutex> lock(lock_);
            std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
            prefill_serial_batch_ = false;
            schedule_trigger_     = true;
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
    // A nearly complete cache load can be cheaper to join than to run as a
    // separate Prefill step. Stop waiting once no pending row can join the
    // prepared and already-ready rows.
    const auto has_joinable_load = [&] {
        if (loadingGroupReady() || !waiting_group_queue_.empty() || loading_cache_streams_.empty()
            || running_streams_.size() + cache_ready_streams_.size() + loading_cache_streams_.size()
                   > max_generate_batch_size_
            || cp_force_single_prefill_) {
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
                                             admitted_max_seq_len,
                                             admitted_sequence_count,
                                             stream,
                                             0);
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
    // The prepared rows are the already-admitted portion of this execution
    // batch. Reuse the normal FIFO admission rules at the actual step boundary.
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
        // Continuing Decode fallback retains the existing serial running list.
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
    // Keep the executing batch visible to admission until its leases and
    // terminal state transitions have finished.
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
                reportFilteredPrefillClaims(batch.streams, "shutdown");
            }
        }
        prefill_queue_.clear();
        pipeline_inited_streams_ = 0;
        pipeline_streams_        = 0;
        prefill_claimed_streams_ = 0;
        for (const auto& stream : cache_ready_streams_) {
            // Only the persistent pipeline leases a ready row before publication.
            if (stream->hasPendingAsyncBookkeeping()) {
                stream->decPendingAsyncBookkeepingAndMaybeRelease();
            }
        }
        for (const auto& group : loading_cache_group_queue_) {
            for (const auto& stream : group) {
                if (stream->getStatus() == StreamState::READY) {
                    stream->decPendingAsyncBookkeepingAndMaybeRelease();
                }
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
    const auto observe_wait     = [&](const GenerateStream& stream) {
        last_waiting_oldest_age_us_ = std::max(last_waiting_oldest_age_us_, now_us - stream.schedulerEnqueueTimeUs());
    };
    const auto observe_oldest = [&](const StreamGroup& streams) {
        for (const auto& stream : streams) {
            observe_wait(*stream);
        }
    };
    observe_oldest(waiting_streams_);
    observe_oldest(prefill_kv_waiting_streams_);
    observe_oldest(cache_ready_streams_);

    for (const auto& group : waiting_group_queue_) {
        observe_oldest(group);
    }
    collectMetrics(collector);
    collector.prefill_pipeline          = true;
    collector.prefill_ready_stream_size = cache_ready_streams_.size();
    // The Load Worker owns each stream until it removes the reservation under lock_.
    for (const auto* stream : prefill_load_reserved_streams_) {
        const auto state = stream->getStatus();
        if (state == StreamState::LOADING_CACHE) {
            ++collector.loading_cache_stream_size;
        } else if (state != StreamState::FINISHED) {
            ++collector.wait_stream_size;
            collector.prefill_ready_stream_size += state == StreamState::READY;
            observe_wait(*stream);
        }
    }
    for (const auto& group : loading_cache_group_queue_) {
        for (const auto& stream : group) {
            const auto state = stream->getStatus();
            if (state == StreamState::READY || state == StreamState::WAITING) {
                --collector.loading_cache_stream_size;
                ++collector.wait_stream_size;
                collector.prefill_ready_stream_size += state == StreamState::READY;
                observe_wait(*stream);
            }
        }
    }
    // Scheduler holds lock_. The reverse claim path only tries that lock.
    {
        std::lock_guard<std::mutex> queue_lock(prefill_queue_mutex_);
        for (const auto& batch : prefill_queue_) {
            if (batch.leased) {
                collector.prefill_queued_stream_size += batch.streams.size();
                observe_oldest(batch.streams);
            }
        }
        collector.running_stream_size += prefill_claimed_streams_;
    }
    collector.wait_stream_size += collector.prefill_queued_stream_size;
    collector.waiting_oldest_age_us = last_waiting_oldest_age_us_;
    collector.report_admission      = false;
}

std::optional<RtpLLMSchedulerCacheStallMetricsCollector> FIFOScheduler::updateCacheExposedWait(bool pipeline) {
    // Measure scheduler-observed stalls after both lanes had an opportunity
    // to publish work. The pipeline executor also runs outside the scheduler lock.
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
        // When ordinary or group waiters also remain, an empty batch has more
        // than one possible blocker; do not attribute that interval to cache.
        const bool cache_only_stall = waiting_for_cache && cache_ready_streams_.empty() && waiting_streams_.empty()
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
    for (const auto* candidates : {&cache_ready_streams_, &waiting_streams_, &prefill_kv_waiting_streams_}) {
        for (const auto& stream : *candidates) {
            EngineScheduleInfo::TaskInfo task_info;
            task_info.request_id    = stream->streamId();
            task_info.prefix_length = stream->prefixLength();
            task_info.input_length  = stream->inputLength();
            task_info.batch_id      = stream->groupId();
            waiting_task_list_.push_back(task_info);
        }
    }
    for (const auto& group : waiting_group_queue_) {
        for (const auto& stream : group) {
            EngineScheduleInfo::TaskInfo task_info;
            task_info.request_id    = stream->streamId();
            task_info.prefix_length = stream->prefixLength();
            task_info.input_length  = stream->inputLength();
            task_info.batch_id      = stream->groupId();
            waiting_task_list_.push_back(task_info);
        }
    }
    return waiting_task_list_;
}

}  // namespace rtp_llm
