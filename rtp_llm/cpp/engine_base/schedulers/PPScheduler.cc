#include "rtp_llm/cpp/engine_base/schedulers/PPScheduler.h"

#include <algorithm>
#include <chrono>

#include "autil/EnvUtil.h"
#include "autil/TimeUtility.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/models/context_parallel/ZigzagTokenLayout.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

using namespace std;

namespace rtp_llm {

namespace {

/** Fastgen chunks allowed in flight per context stream. pp_size fills the
 * pipeline; 1 serializes, one chunk per pipeline round-trip. Overridable so
 * overlap depth can be bisected without a rebuild.
 */
int64_t resolvePPChunkOverlapCap(int64_t pp_size) {
    const auto override_cap = autil::EnvUtil::getEnv<int64_t>("RTP_LLM_PP_CHUNK_OVERLAP", static_cast<int64_t>(0));
    return override_cap > 0 ? override_cap : std::max<int64_t>(pp_size, 1);
}

}  // namespace

bool PPScheduler::supportsChunkedPrefill(const RuntimeConfig&              runtime_config,
                                         const PDSepConfig&                pd_sep_config,
                                         const ParallelismConfig&          parallelism_config,
                                         const SpeculativeExecutionConfig& sp_config) {
    if (parallelism_config.pp_size <= 1) {
        return false;
    }
    if (sp_config.type == SP_TYPE_NONE) {
        return true;
    }
    // MTP fastgen: each request carries its own chunk phase. Admission and
    // ready-stream scheduling remain bounded by max_context_batch_size.
    if (sp_config.type == SP_TYPE_MTP && pd_sep_config.role_type == RoleType::PREFILL
        && autil::EnvUtil::getEnv<int64_t>("RTP_LLM_MTP_CHUNKED_PREFILL", 0) == 1) {
        return true;
    }
    // DSpARK commits unshifted target features. Limit the experiment to the
    // singleton CP prefill schedule so a round has one unambiguous chunk phase.
    return sp_config.type == SP_TYPE_DSPARK && pd_sep_config.role_type == RoleType::PREFILL
           && parallelism_config.local_cp_enabled() && runtime_config.fifo_scheduler_config.cp_force_single_prefill
           && autil::EnvUtil::getEnv<int64_t>("RTP_LLM_DSPARK_CHUNKED_PREFILL", 0) == 1;
}

PPScheduler::PPScheduler(const RuntimeConfig&                   runtime_config,
                         const ModelConfig&                     model_config,
                         const PDSepConfig&                     pd_sep_config,
                         const ParallelismConfig&               parallelism_config,
                         const ModelSpecificConfig&             model_specific_config,
                         const SpeculativeExecutionConfig&      sp_config,
                         const std::shared_ptr<KVCacheManager>& cache_manager,
                         const kmonitor::MetricsReporterPtr     metrics_reporter):
    FIFOSchedulerBase(runtime_config,
                      model_config,
                      pd_sep_config,
                      parallelism_config,
                      model_specific_config,
                      cache_manager,
                      metrics_reporter),
    max_batch_tokens_without_cache_(
        static_cast<size_t>(std::max<int64_t>(runtime_config.fifo_scheduler_config.max_batch_tokens_without_cache, 0))),
    cp_force_single_prefill_(parallelism_config.local_cp_enabled()
                             && runtime_config.fifo_scheduler_config.cp_force_single_prefill),
    prefill_cp_size_(parallelism_config.local_cp_enabled() ?
                         static_cast<size_t>(std::max<int64_t>(parallelism_config.tp_size, 1)) :
                         1),
    max_context_batch_size_(pd_sep_config.role_type == RoleType::PREFILL ?
                                static_cast<size_t>(std::max<int64_t>(
                                    runtime_config.fifo_scheduler_config.max_context_batch_size, 0)) :
                                0),
    sp_config_(sp_config),
    chunked_prefill_enabled_(supportsChunkedPrefill(runtime_config, pd_sep_config, parallelism_config, sp_config)),
    pp_overlap_cap_(resolvePPChunkOverlapCap(parallelism_config.pp_size)) {
    RTP_LLM_LOG_INFO("PPScheduler max context streams per pass=%zu (0=unlimited)", max_context_batch_size_);
    RTP_LLM_LOG_INFO("PPScheduler fastgen chunk overlap cap=%ld (pp_size=%ld)",
                     static_cast<long>(pp_overlap_cap_),
                     static_cast<long>(parallelism_config.pp_size));
}

PPScheduler::~PPScheduler() {
    (void)stop();
    RTP_LLM_LOG_INFO("destroy PPScheduler");
}

/** PP separates prefill and decode batches, so legacy batch_with_prefill_* metrics are not updated. */
void PPScheduler::onRunningStream(const GenerateStreamPtr& stream) {
    if (pd_sep_config_.role_type != RoleType::DECODE || sp_config_.type == SP_TYPE_NONE) {
        return;
    }
    if (stream->isContextStream() || stream->isFakeStream() || stream->isPerfTest()) {
        return;
    }

    /** This hook runs on entry to RUNNING; later decode rounds retain the last stage's proposals. */
    initializeDecodeCandidates(stream);
}

void PPScheduler::initializeDecodeCandidates(const GenerateStreamPtr& stream) const {
    /**
     * MTP/EAGLE hands off [anchor, d1]; DSpARK hands off no proposals.
     * The anchor is already in the real history. Only the verify candidates are padded here.
     */
    auto candidates = stream->getProposeToken();
    candidates.resize(sp_config_.gen_num_per_cycle + 1, 0);
    candidates[0] = stream->currentExecuteTokens()[0];

    auto buffer = stream->getSPOutputBuffer();
    if (!buffer) {
        buffer = std::make_shared<SpeculativeExecutorStreamOutput>();
    }
    buffer->propose_step = sp_config_.gen_num_per_cycle;
    buffer->tokens       = torch::empty({1, static_cast<int64_t>(candidates.size())},
                                  torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
    std::copy(candidates.begin(), candidates.end(), buffer->tokens.data_ptr<int32_t>());
    stream->setSPOutputBuffer(buffer);
    stream->setProposeToken(candidates);
    stream->setContainProposeToken(true);
}

void PPScheduler::addStreamToNewState(const GenerateStreamPtr& stream, StreamState new_state) {
    if (new_state == StreamState::FINISHED) {
        finished_request_ids_.push_back(stream->streamId());
    }
    FIFOSchedulerBase::addStreamToNewState(stream, new_state);
}

list<GenerateStreamPtr> PPScheduler::evaluateRunningStreams() {
    list<GenerateStreamPtr> scheduled_streams;
    for (auto it = running_streams_.begin(); it != running_streams_.end();) {
        auto stream = *it;
        if (stream->isPPInflight()) {
            ++it;
            continue;
        }
        if (chunked_prefill_enabled_ && stream->enableFastGen() && stream->isContextStream()
            && !stream->isFakeStream()) {
            // Bound outstanding chunks and never redispatch an already-issued final window.
            const auto outstanding = stream->ppOutstandingResults();
            // Cancellation/error must not release KV while earlier chunks still use it.
            if ((outstanding > 0 && stream->hasError())
                || (stream->isChunkStream() ? outstanding >= pp_overlap_cap_ : outstanding > 0)) {
                ++it;
                continue;
            }
        }

        const auto new_state = stream->moveToNext();
        if (new_state == StreamState::RUNNING) {
            // Overlapped chunks can leave several admitted streams ready again.
            // Keep the same singleton CP batch contract used for new admission.
            const bool context_batch_full =
                max_context_batch_size_ > 0 && scheduled_streams.size() >= max_context_batch_size_;
            if ((!cp_force_single_prefill_ || pd_sep_config_.role_type == RoleType::DECODE
                 || scheduled_streams.empty())
                && !context_batch_full) {
                scheduled_streams.push_back(stream);
            }
            ++it;
        } else {
            addStreamToNewState(stream, new_state);
            it = running_streams_.erase(it);
        }
    }
    return scheduled_streams;
}

void PPScheduler::admitWaitingStreams(list<GenerateStreamPtr>& scheduled_streams) {
    last_admitted_context_batch_size_ = 0;
    last_admitted_context_token_size_ = 0;
    last_waiting_oldest_age_us_       = 0;

    if (!waiting_streams_.empty()) {
        auto oldest_enqueue_time_us = waiting_streams_.front()->schedulerEnqueueTimeUs();
        for (const auto& stream : waiting_streams_) {
            oldest_enqueue_time_us = std::min(oldest_enqueue_time_us, stream->schedulerEnqueueTimeUs());
        }
        last_waiting_oldest_age_us_ =
            std::max<int64_t>(0, autil::TimeUtility::currentTimeInMicroSeconds() - oldest_enqueue_time_us);
    }

    ScheduleRuntime schedule_runtime;
    initScheduleRuntime(scheduled_streams, schedule_runtime);

    for (auto it = waiting_streams_.begin(); it != waiting_streams_.end();) {
        auto current = it++;
        auto stream  = *current;

        /** Errored streams bypass admission and advance directly to their terminal state. */
        const auto state = stream->getStatus();
        if (stream->hasError()) {
            const auto new_state = stream->moveToNext();
            if (new_state != state) {
                addStreamToNewState(stream, new_state);
                waiting_streams_.erase(current);
            }
            continue;
        }

        /** CanRun is persistent and not proof of admission: the initialized-KV limit and
         * current batch limits must both be checked; a stream already owning KV may
         * continue even when the initialized-stream limit is full.
         */
        const bool already_inited_kv   = stream->curBlocksNum() > 0;
        const bool already_load_inited = stream->hasEvent(StreamEvents::LoadInitiated);

        if (max_inited_kv_cache_streams_ > 0 && !already_inited_kv
            && schedule_runtime.inited_kv_stream_count >= max_inited_kv_cache_streams_) {
            continue;
        }

        if (!fitsCurrentBatch(schedule_runtime, stream)) {
            continue;
        }

        if (!stream->hasEvent(StreamEvents::CanRun)) {
            stream->reportEvent(StreamEvents::CanRun);
        }

        const auto new_state            = stream->moveToNext();
        const bool new_inited_kv        = !already_inited_kv && stream->curBlocksNum() > 0;
        const bool new_load_inited      = !already_load_inited && stream->hasEvent(StreamEvents::LoadInitiated);
        const bool admission_progressed = new_state == StreamState::RUNNING || new_state == StreamState::LOADING_CACHE
                                          || (new_state == StreamState::WAITING && (new_inited_kv || new_load_inited));

        /** Admission progresses when the stream enters RUNNING/LOADING_CACHE,
         * or initializes KV/cache loading while remaining in WAITING. */
        if (admission_progressed) {
            updateScheduleRuntime(schedule_runtime, stream, new_inited_kv);

            if (stream->isContextStream()) {
                ++last_admitted_context_batch_size_;
                last_admitted_context_token_size_ += stream->contextLength();
            }
            if (new_state == StreamState::RUNNING) {
                scheduled_streams.push_back(stream);
            }
        }

        if (new_state != state) {
            addStreamToNewState(stream, new_state);
            waiting_streams_.erase(current);
        }
    }
}

bool PPScheduler::evaluateRunningMemory(const list<GenerateStreamPtr>& streams, const GenerateStreamPtr& new_stream) {
    ScheduleRuntime schedule_runtime;
    initScheduleRuntime(streams, schedule_runtime);
    return fitsCurrentBatch(schedule_runtime, new_stream);
}

void PPScheduler::initScheduleRuntime(const std::list<GenerateStreamPtr>& scheduled_streams,
                                      ScheduleRuntime&                    schedule_runtime) const {

    schedule_runtime.inited_kv_stream_count = max_inited_kv_cache_streams_ > 0 ? countInitedKVCacheStreams() : 0;
    for (const auto& stream : scheduled_streams) {
        updateScheduleRuntime(schedule_runtime, stream);
    }
}

void PPScheduler::updateScheduleRuntime(ScheduleRuntime&         schedule_runtime,
                                        const GenerateStreamPtr& stream,
                                        bool                     new_inited_kv) const {
    if (stream->getStatus() == StreamState::RUNNING) {
        ++schedule_runtime.scheduled_stream_count;
        schedule_runtime.scheduled_prefill_token_size_with_cache += prefillTokenCostWithCache(stream);
        schedule_runtime.scheduled_prefill_max_seq_len_with_cache =
            std::max(schedule_runtime.scheduled_prefill_max_seq_len_with_cache, prefillSeqLenWithCache(stream));
        schedule_runtime.scheduled_prefill_sequence_count += static_cast<size_t>(stream->currentBatchSize());
    }

    if (new_inited_kv) {
        schedule_runtime.inited_kv_stream_count++;
    }

    if (stream->isContextStream()) {
        schedule_runtime.admitted_prefill_token_size_without_cache += prefillTokenCostWithoutCache(stream);
    }
}

bool PPScheduler::fitsCurrentBatch(const ScheduleRuntime& schedule_runtime, const GenerateStreamPtr& candidate) const {
    if (schedule_runtime.scheduled_stream_count + 1 > max_generate_batch_size_) {
        return false;
    }

    if (pd_sep_config_.role_type == RoleType::DECODE) {
        return true;
    }

    if (cp_force_single_prefill_ && schedule_runtime.scheduled_stream_count > 0) {
        return false;
    }

    if (max_context_batch_size_ > 0 && schedule_runtime.scheduled_stream_count >= max_context_batch_size_) {
        return false;
    }

    if (max_batch_tokens_without_cache_ > 0
        && schedule_runtime.admitted_prefill_token_size_without_cache >= max_batch_tokens_without_cache_) {
        return false;
    }

    return fitsPrefillTokenLimits(schedule_runtime, candidate);
}

bool PPScheduler::fitsPrefillTokenLimits(const ScheduleRuntime&   schedule_runtime,
                                         const GenerateStreamPtr& candidate) const {
    if (schedule_runtime.scheduled_stream_count == 0 && candidate->contextLength() < static_cast<int>(max_seq_len_)) {
        return true;
    }

    if (schedule_runtime.scheduled_prefill_token_size_with_cache >= max_batch_tokens_size_) {
        return false;
    }
    const auto candidate_tokens = prefillTokenCostWithCache(candidate);
    if (candidate_tokens >= max_batch_tokens_size_ - schedule_runtime.scheduled_prefill_token_size_with_cache) {
        return false;
    }

    const auto sequence_count =
        schedule_runtime.scheduled_prefill_sequence_count + static_cast<size_t>(candidate->currentBatchSize());
    const auto max_seq_len =
        std::max(schedule_runtime.scheduled_prefill_max_seq_len_with_cache, prefillSeqLenWithCache(candidate));
    return max_seq_len == 0 || sequence_count <= (max_batch_tokens_size_ - 1) / max_seq_len;
}

size_t PPScheduler::prefillSeqLenWithCache(const GenerateStreamPtr& stream) const {
    return static_cast<size_t>(std::max(stream->contextLength(), 0))
           + static_cast<size_t>(std::max(stream->prefixLength(), 0));
}

size_t PPScheduler::prefillTokenCostWithCache(const GenerateStreamPtr& stream) const {
    return prefillSeqLenWithCache(stream) * static_cast<size_t>(stream->currentBatchSize());
}

size_t PPScheduler::prefillTokenCostWithoutCache(const GenerateStreamPtr& stream) const {
    auto token_count = static_cast<size_t>(std::max(stream->contextLength(), 0));
    if (prefill_cp_size_ > 1) {
        token_count = makeZigzagTokenLayout(token_count, prefill_cp_size_).padded_token_count;
    }
    return token_count * static_cast<size_t>(stream->currentBatchSize());
}

bool PPScheduler::waitPredicate() {
    return stop_ || schedule_trigger_ || !waiting_streams_.empty() || !loading_cache_streams_.empty()
           || !running_streams_.empty();
}

absl::StatusOr<ScheduleOutput> PPScheduler::schedule() {
    RTP_LLM_PROFILE_FUNCTION();
    unique_lock<mutex> lock(lock_);
    if (need_fill_fake_stream_) {
        cond_.wait_for(lock, std::chrono::milliseconds(10), [this] { return waitPredicate(); });
    } else {
        cond_.wait(lock, [this] { return waitPredicate(); });
    }

    schedule_trigger_ = false;
    finished_request_ids_.clear();

    /** 1. Handle all running streams, skip the in-flight streams. */
    auto scheduled_streams = evaluateRunningStreams();

    /** 2. Handle all loading cache streams. All of loaded-done streams are put in waiting_streams_  */
    evaluateAndUpdateStreams(loading_cache_streams_);

    /** 3. Handle the waiting_streams_ based on the role. */
    switch (pd_sep_config_.role_type) {
        case RoleType::PDFUSION:
            /** Ready decode streams take priority over waiting prefill streams. */
            if (scheduled_streams.empty()) {
                admitWaitingStreams(scheduled_streams);
            }
            break;
        case RoleType::PREFILL:
            // Existing chunks count towards the same batch and CP limits as fresh admissions.
            if (scheduled_streams.empty()
                || (chunked_prefill_enabled_
                    && std::all_of(scheduled_streams.begin(), scheduled_streams.end(), [](const auto& stream) {
                           return stream->enableFastGen() && stream->isContextStream() && !stream->isFakeStream();
                       }))) {
                admitWaitingStreams(scheduled_streams);
            }
            break;
        case RoleType::DECODE:
            /** Waiting decode streams may top up the ready decode batch. */
            admitWaitingStreams(scheduled_streams);
            break;
        default:
            RTP_LLM_LOG_ERROR("Unsupported role type %d in PPScheduler", static_cast<int>(pd_sep_config_.role_type));
            break;
    }
    /** 4. update the running_streams. */
    running_streams_.splice(running_streams_.end(), new_streams_);

    for (auto it = scheduled_streams.begin(); it != scheduled_streams.end();) {
        const auto& stream = *it;
        // fastgen: advance the three-cursor window once per scheduled round so
        // gatherModelInput presents this round's chunk. The final chunk needs
        // no acquire (cursor already at max; isChunkStream() false).
        if (chunked_prefill_enabled_ && stream->enableFastGen() && stream->isContextStream()
            && !stream->isFakeStream()) {
            if (stream->isChunkStream()) {
                const auto acquired = stream->acquireNextChunk();
                if (!acquired.ok()) {
                    RTP_LLM_LOG_ERROR("stream [%ld] acquireNextChunk failed: %s",
                                      stream->streamId(),
                                      acquired.status().ToString().c_str());
                    stream->reportEvent(StreamEvents::Error, ErrorCode::UNKNOWN_ERROR, "acquireNextChunk failed");
                    it = scheduled_streams.erase(it);
                    continue;
                }
            }
            const auto cache_status = stream->prepareChunkKV();
            if (!cache_status.ok()) {
                stream->reportEvent(
                    StreamEvents::Error, ErrorCode::MALLOC_FAILED, "prefill chunk KV allocation failed");
                it = scheduled_streams.erase(it);
                continue;
            }
            stream->ppChunkDispatched();
        }
        stream->setPPInflight();
        ++it;
    }

    reportMetrics();
    last_schedule_time_ = autil::TimeUtility::currentTimeInMilliSeconds();
    return ScheduleOutput{std::move(scheduled_streams), std::move(finished_request_ids_)};
}

}  // namespace rtp_llm
