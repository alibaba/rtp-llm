#include "rtp_llm/cpp/engine_base/schedulers/PDFusionRatioScheduler.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_set>

#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

using namespace std;
namespace rtp_llm {

namespace {
constexpr auto kNoProgressScheduleGap = std::chrono::milliseconds(1);

bool currentKVAdmissionFromEnv() {
    const auto* mode = std::getenv("PDFUSION_KV_ADMISSION_MODE");
    if (!mode || std::string(mode) == "lifetime") {
        return false;
    }
    if (std::string(mode) == "current") {
        return true;
    }
    throw std::invalid_argument("PDFUSION_KV_ADMISSION_MODE must be lifetime or current");
}

int remainingKVAllocationSteps(const GenerateStreamPtr& stream) {
    /** Estimate until scheduling stops; the final generated token needs no subsequent KV allocation. */
    return std::max(0, static_cast<int>(stream->nextStepSeqLengthLimit()) - stream->seqLength() - 1);
}

int64_t estimateNeedBlocks(const GenerateStreamPtr& stream, int decode_step) {
    return std::max(stream->estimatePeakNeedBlocks(decode_step), 0);
}

int64_t estimateInitialNeedBlocks(const GenerateStreamPtr& stream) {
    return std::max(stream->estimateInitialNeedBlocks(), 0);
}

bool isAdmittedWaitingStream(const GenerateStreamPtr& stream) {
    // Cache completion clears CanRun for fresh admission, not the existing KV ownership.
    return stream->hasEvent(StreamEvents::LoadInitiated);
}

// Parse the decode_prefill_ratio string into the internal signed cadence step.
//   "0"   (prefill-first) -> 0
//   "N"   (N>=1) -> N    (1 prefill : N decode)
//   "1/X" (X>=1) -> -X   (X prefill : 1 decode)
//   invalid      -> 1    (alternation), with a warning
int64_t parseDecodePrefillRatio(const std::string& ratio) {
    try {
        auto slash = ratio.find('/');
        if (slash == std::string::npos) {
            size_t  pos = 0;
            int64_t n   = std::stoll(ratio, &pos);
            if (pos == ratio.size() && n >= 0) {
                return n;
            }
        } else if (ratio.substr(0, slash) == "1") {
            const std::string den = ratio.substr(slash + 1);
            size_t            pos = 0;
            int64_t           x   = std::stoll(den, &pos);
            if (pos == den.size() && x >= 1) {
                return -x;
            }
        }
    } catch (const std::exception&) {
        // fall through to warning + default
    }
    RTP_LLM_LOG_WARNING("invalid decode_prefill_ratio '%s', falling back to '1' (alternation)", ratio.c_str());
    return 1;
}
}  // namespace

namespace {

struct AdmissionStreamInfo {
    GenerateStreamPtr stream;
    int               remaining_kv_steps;
};

struct AdmissionPeak {
    int     decode_step = 0;
    int64_t need_blocks = 0;
};

bool longerLifetimeFirst(const AdmissionStreamInfo& lhs, const AdmissionStreamInfo& rhs) {
    return lhs.remaining_kv_steps > rhs.remaining_kv_steps;
}

AdmissionPeak estimateApproximatePeak(const std::vector<AdmissionStreamInfo>& streams,
                                      const std::string&                      pool_tag = {}) {
    AdmissionPeak peak;
    int64_t       peak_tokens        = -1;
    int64_t       active_base_tokens = 0;
    int64_t       active_batch_size  = 0;

    // Streams are ordered by lifetime. At each distinct lifetime, the prefix visited so far is exactly
    // the set still alive at that decode step, so the aggregate logical-token peak is found in one sweep.
    for (size_t begin = 0; begin < streams.size();) {
        const int decode_step = streams[begin].remaining_kv_steps;
        size_t    end         = begin;
        while (end < streams.size() && streams[end].remaining_kv_steps == decode_step) {
            const auto&   stream     = streams[end].stream;
            const int64_t batch_size = std::max(stream->maxBatchSize(), 1);
            active_base_tokens += batch_size * stream->seqLength();
            active_batch_size += batch_size;
            ++end;
        }
        const int64_t active_tokens = active_base_tokens + active_batch_size * decode_step;
        if (active_tokens > peak_tokens) {
            peak_tokens      = active_tokens;
            peak.decode_step = decode_step;
        }
        begin = end;
    }

    // This is deliberately a best-effort KV admission filter, not a lifecycle capacity guarantee. Before this
    // optimization, PDFusion admitted every candidate that passed the existing batch/token limits, and an
    // allocator-side MALLOC_FAILED was an allowed product outcome. This heuristic only rejects a subset of those
    // candidates, reducing allocation failures without changing the existing failure semantics; it may still
    // underestimate the actual physical-block peak and over-admit work.
    //
    // Summing each stream's independent peak is O(N) to compute, but treats non-coincident peaks as simultaneous and
    // substantially under-admits work, reducing batching concurrency and throughput. Tracking every stream lifetime
    // and KV-group allocation/release boundary would avoid that conservatism, but adds disproportionate implementation
    // complexity and scheduler-lock latency. This performance-oriented scheduler therefore evaluates physical blocks
    // only at the logical-token peak.
    for (const auto& stream : streams) {
        if (stream.remaining_kv_steps < peak.decode_step) {
            break;
        }
        peak.need_blocks += pool_tag.empty() ?
                                estimateNeedBlocks(stream.stream, peak.decode_step) :
                                std::max(stream.stream->estimatePeakNeedBlocks(peak.decode_step, pool_tag), 0);
    }
    return peak;
}

}  // namespace

struct PDFusionRatioScheduler::AdmissionPeakState {
    std::vector<AdmissionStreamInfo> streams;
    AdmissionPeak                    peak;
    int64_t                          initial_need_blocks = 0;
};

PDFusionRatioScheduler::PDFusionRatioScheduler(const RuntimeConfig&                   runtime_config,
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
    current_kv_admission_(currentKVAdmissionFromEnv()),
    trace_enabled_(runtime_config.fifo_scheduler_config.pdfusion_schedule_trace),
    late_multimodal_batch_limit_(std::max<int64_t>(1, runtime_config.fifo_scheduler_config.max_context_batch_size)),
    decode_prefill_step_(parseDecodePrefillRatio(runtime_config.fifo_scheduler_config.decode_prefill_ratio)),
    decode_since_prefill_(0),
    prefill_since_decode_(0),
    explicit_force_single_prefill_(runtime_config.fifo_scheduler_config.force_single_prefill) {
    RTP_LLM_LOG_INFO("PDFUSION_KV_ADMISSION mode=%s", current_kv_admission_ ? "current" : "lifetime");
    RTP_LLM_LOG_INFO("max_generate_batch_size is [%zu], max_batch_tokens_size is [%zu]",
                     max_generate_batch_size_,
                     max_batch_tokens_size_);
    RTP_LLM_LOG_INFO("pdfusion ratio scheduler role_type [%d], decode_prefill_ratio [%s], parsed step [%ld]",
                     static_cast<int>(pd_sep_config_.role_type),
                     runtime_config.fifo_scheduler_config.decode_prefill_ratio.c_str(),
                     decode_prefill_step_);
}

PDFusionRatioScheduler::~PDFusionRatioScheduler() {
    (void)stop();
    RTP_LLM_LOG_INFO("destory PDFusionRatioScheduler");
}

bool PDFusionRatioScheduler::evaluateRunningMemory(const list<GenerateStreamPtr>& streams,
                                                   const GenerateStreamPtr&       new_stream) {
    return evaluatePrefillMemory(streams, new_stream, false);
}

bool PDFusionRatioScheduler::evaluatePrefillMemory(const list<GenerateStreamPtr>& streams,
                                                   const GenerateStreamPtr&       new_stream,
                                                   bool                           packed_tokens) {
    RTP_LLM_PROFILE_FUNCTION();
    if (!new_stream->isContextStream()) {
        return false;
    }
    // Deterministic batched mode (force_single_prefill): admit at most one
    // stream per prefill round so the batch-total M always equals the admitted
    // request's own context length, keeping cuBLASLt heuristics traffic-
    // independent. Only the explicit flag applies here — unlike the FIFO
    // path, main's PDFusion scheduler had no prefill-CP single-prefill gate,
    // and cp_force_single_prefill (default true) must not silently change
    // PDFUSION+prefill-CP batching.
    if (explicit_force_single_prefill_ && !streams.empty()) {
        return false;
    }
    // The peak state is built once per prefill round and updated after every successful admission,
    // so its stream count covers both existing in-flight work and candidates admitted in this round.
    if (!admission_peak_state_) {
        buildAdmissionPeakState();
    }
    // Completed loads are already in the peak snapshot. They still need this round's mode/token
    // admission, but counting their batch/KV cost again can prevent them from ever releasing KV.
    const bool already_in_peak   = isAdmittedWaitingStream(new_stream);
    const auto in_flight_streams = admission_peak_state_->streams.size();
    if (!already_in_peak && in_flight_streams + 1 > max_generate_batch_size_) {
        if (trace_enabled_) {
            ++observation_.rejected_batch;
        }
        return false;
    }

    size_t max_token_size = static_cast<size_t>(new_stream->contextLength());
    if (streams.empty() && max_token_size < max_seq_len_) {
        return already_in_peak || tryAdmitKVForPrefill(new_stream);
    }
    if (packed_tokens) {
        // Match StreamGroups::modelExecuteTokenSize without materializing token vectors.
        // Already loaded/loading reservations are supplied by the coordinated scheduler.
        // Preserve the legacy exclusive boundary and standalone-request exception.
        size_t used = 0;
        auto   fits = [&](const GenerateStreamPtr& stream) {
            const auto tokens = static_cast<size_t>(std::max(stream->contextLength(), 0))
                                * static_cast<size_t>(std::max(stream->currentBatchSize(), 1));
            if (used >= max_batch_tokens_size_ || tokens >= max_batch_tokens_size_ - used) {
                return false;
            }
            used += tokens;
            return true;
        };
        bool within_budget = fits(new_stream);
        for (const auto& stream : streams) {
            if (!within_budget) {
                break;
            }
            within_budget = fits(stream);
        }
        if (!within_budget) {
            if (trace_enabled_) {
                ++observation_.rejected_tokens;
            }
            return false;
        }
        return already_in_peak || tryAdmitKVForPrefill(new_stream);
    }
    for (auto& stream : streams) {
        max_token_size = std::max(max_token_size, static_cast<size_t>(stream->contextLength()));
    }
    if (max_token_size * (streams.size() + 1) >= max_batch_tokens_size_) {
        if (trace_enabled_) {
            ++observation_.rejected_tokens;
        }
        return false;
    }
    return already_in_peak || tryAdmitKVForPrefill(new_stream);
}

bool PDFusionRatioScheduler::waitPredicate() {
    return stop_ || schedule_trigger_ || !waiting_streams_.empty() || !loading_cache_streams_.empty()
           || !running_streams_.empty() || !pending_decode_streams_.empty() || !new_streams_.empty() || late_multimodal_future_.valid();
}

void PDFusionRatioScheduler::advanceLateMultimodal(std::unique_lock<std::mutex>& lock, bool allow_prepare) {
    if (late_multimodal_future_.valid()) {
        if (late_multimodal_future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            return;
        }
        // Only the scheduling thread publishes prepared tensors/identities. The
        // worker never mutates live inputs while admission reads their metadata.
        auto completed = std::move(late_multimodal_future_);
        lock.unlock();
        try {
            completed.get()();
        } catch (const std::exception& error) {
            for (const auto& stream : late_multimodal_streams_) {
                stream->reportError(ErrorCode::MM_PROCESS_ERROR, error.what());
            }
        }
        lock.lock();
        late_multimodal_streams_.clear();
    }
    if (stop_ || !allow_prepare || !new_streams_.empty() || !loading_cache_streams_.empty()) {
        return;
    }
    for (const auto& stream : waiting_streams_) {
        if (!stream->hasError() && stream->generateInput()->multimodal_prepared_late) {
            return;  // KV shortage must not grow a second prepared cohort.
        }
    }
    size_t tokens = 0, sequences = 0;
    const size_t inited = countInitedKVCacheStreams() + pending_decode_streams_.size();
    for (const auto& stream : waiting_streams_) {
        if (stream->hasError() || !stream->hasPendingMultimodal()) {
            continue;
        }
        if (late_multimodal_streams_.size() >= late_multimodal_batch_limit_
            || (max_inited_kv_cache_streams_ > 0
                && inited + late_multimodal_streams_.size() >= max_inited_kv_cache_streams_)) {
            break;
        }
        const auto width = static_cast<size_t>(std::max(stream->currentBatchSize(), 1));
        const auto length = static_cast<size_t>(std::max(stream->contextLength(), 0));
        if (width > max_generate_batch_size_ - sequences || tokens >= max_batch_tokens_size_
            || length > (max_batch_tokens_size_ - tokens - 1) / width) {
            // Preserve the non-GDN standalone context exception.
            if (late_multimodal_streams_.empty()) {
                late_multimodal_streams_.push_back(stream);
            }
            break;
        }
        tokens += length * width;
        sequences += width;
        late_multimodal_streams_.push_back(stream);
    }
    if (!late_multimodal_streams_.empty()) {
        try {
            RTP_LLM_LOG_INFO("LOCAL_MM_LATE_PREFILL prepare batch=%zu tokens=%zu",
                             late_multimodal_streams_.size(), tokens);
            late_multimodal_future_ = std::async(std::launch::async, [streams = late_multimodal_streams_] {
                return GenerateStream::prepareLateMultimodalBatchDeferred(streams);
            });
        } catch (const std::exception& error) {
            for (const auto& stream : late_multimodal_streams_) {
                stream->reportError(ErrorCode::MM_PROCESS_ERROR, error.what());
            }
            late_multimodal_streams_.clear();
        }
    }
}

absl::StatusOr<ScheduleOutput> PDFusionRatioScheduler::schedule() {
    unique_lock<mutex> lock(lock_);
    if (need_fill_fake_stream_) {
        cond_.wait_for(lock, std::chrono::milliseconds(10), [this] { return waitPredicate(); });
    } else {
        cond_.wait(lock, [this] { return waitPredicate(); });
    }

    schedule_trigger_ = false;

    bool made_progress = false;
    made_progress |= evaluateAndUpdateStreams(loading_cache_streams_) > 0;
    made_progress |= refreshAndReapTerminalStreams(waiting_streams_);
    if (has_unclassified_prefill_batch_) {
        made_progress |= classifyActivePrefillBatch();
    } else {
        made_progress |= refreshAndReapTerminalStreams(new_streams_);
    }
    made_progress |= refreshAndReapTerminalStreams(running_streams_);
    made_progress |= refreshAndReapTerminalStreams(pending_decode_streams_);

    const RoundType round = chooseRound();
    advanceLateMultimodal(lock, round == RoundType::PREFILL);
    if (trace_enabled_) {
        observation_                = {};
        observation_.valid          = true;
        observation_.intent_prefill = round == RoundType::PREFILL;
        observation_.waiting        = waiting_streams_.size();
        observation_.loading        = loading_cache_streams_.size();
        observation_.running        = running_streams_.size();
        observation_.pending        = pending_decode_streams_.size();
        if (cache_manager_) {
            observation_.kv_available = cache_manager_->availableBlocksNum();
            observation_.kv_reserved  = cache_manager_->reserveBlocksNum();
        }
        const auto now = autil::TimeUtility::currentTimeInMicroSeconds();
        for (const auto& stream : waiting_streams_) {
            observation_.oldest_waiting_us =
                std::max(observation_.oldest_waiting_us, std::max<int64_t>(0, now - stream->schedulerEnqueueTimeUs()));
        }
    }

    if (round == RoundType::PREFILL) {
        // Make committed history genuinely available before building the
        // forecast and reading capacity; never admit against estimated credit.
        for (const auto& stream : running_streams_) {
            stream->drainLinearHistoryForAdmission();
        }
        for (const auto& stream : pending_decode_streams_) {
            stream->drainLinearHistoryForAdmission();
        }
        if (new_streams_.empty()) {
            const size_t prev_waiting_size = waiting_streams_.size();
            // Deterministic single-prefill rounds starve without this: see
            // prioritizeBlockHoldingWaitingStreams.
            if (explicit_force_single_prefill_) {
                prioritizeBlockHoldingWaitingStreams();
            }
            // Build once for this in-flight snapshot, then update for accepted candidates.
            admission_peak_state_.reset();
            const auto admitted_streams = evaluateWaitingStreams(waiting_streams_, /*include_running_mode=*/false);
            admission_peak_state_.reset();
            made_progress |= evaluateAndUpdateStreams(waiting_streams_, &admitted_streams) > 0;
            if (waiting_streams_.size() < prev_waiting_size) {
                schedule_trigger_ = true;
            }
        }
        if (!new_streams_.empty()) {
            const size_t active_size_before = new_streams_.size();
            auto         prefill_batch      = selectPrefillPrefix(new_streams_);
            made_progress |= new_streams_.size() < active_size_before;
            if (!prefill_batch.empty()) {
                has_unclassified_prefill_batch_ = true;
                decode_since_prefill_          = 0;
                prefill_since_decode_ += 1;
                reportMetrics();
                last_schedule_time_ = autil::TimeUtility::currentTimeInMilliSeconds();
                if (trace_enabled_) {
                    observeCommitted(prefill_batch, true);
                }
                return ScheduleOutput{std::move(prefill_batch)};
            }
        }
    }

    made_progress |= evaluateAndUpdateStreams(running_streams_) > 0;
    made_progress |= promotePendingDecodeStreams();
    if (!running_streams_.empty()) {
        decode_since_prefill_ += 1;
        prefill_since_decode_ = 0;
    }
    if (!new_streams_.empty() || (made_progress && (!pending_decode_streams_.empty() || !waiting_streams_.empty()))) {
        schedule_trigger_ = true;
    }
    if (running_streams_.empty() && !made_progress && (!waiting_streams_.empty() || !pending_decode_streams_.empty())) {
        cond_.wait_for(lock, kNoProgressScheduleGap, [this] {
            return stop_ || schedule_trigger_ || !loading_cache_streams_.empty() || !running_streams_.empty()
                   || !new_streams_.empty();
        });
    }

    reportMetrics();
    last_schedule_time_ = autil::TimeUtility::currentTimeInMilliSeconds();
    if (trace_enabled_) {
        observeCommitted(running_streams_, false);
    }
    return ScheduleOutput{running_streams_};
}

void PDFusionRatioScheduler::prioritizeBlockHoldingWaitingStreams() {
    // Under force_single_prefill the waiting queue is scanned in FIFO order and the
    // gate admits at most one candidate per prefill round. A fresh candidate whose
    // per-group KV malloc fails retryably stays at the queue head: it re-passes the
    // gate every round and re-occupies the single slot, while a block-holding
    // candidate behind it (load initiated, KV owned) is rejected by the same gate
    // forever — it never runs and never releases exactly the blocks the fresh
    // candidate is waiting for, so prefill admission stalls. Evaluating block-holding
    // candidates first gives the slot to the stream that can actually release KV;
    // the unchanged gate then ends the round's admission after that single stream,
    // preserving the one-prefill-per-round batching the flag asks for.
    std::list<GenerateStreamPtr> block_holding;
    for (auto it = waiting_streams_.begin(); it != waiting_streams_.end();) {
        if (isAdmittedWaitingStream(*it)) {
            block_holding.splice(block_holding.end(), waiting_streams_, it++);
        } else {
            ++it;
        }
    }
    waiting_streams_.splice(waiting_streams_.begin(), block_holding);
}

PDFusionRatioScheduler::RoundType PDFusionRatioScheduler::chooseRound() {
    if (new_streams_.empty() && waiting_streams_.empty()) {
        return RoundType::DECODE;
    }
    if (running_streams_.empty() && pending_decode_streams_.empty()) {
        return RoundType::PREFILL;
    }
    if (decode_prefill_step_ == 0) {
        return RoundType::PREFILL;
    }
    if (decode_prefill_step_ >= 1) {
        return decode_since_prefill_ >= decode_prefill_step_ ? RoundType::PREFILL : RoundType::DECODE;
    }
    const int64_t m = -decode_prefill_step_;
    return prefill_since_decode_ < m ? RoundType::PREFILL : RoundType::DECODE;
}

void PDFusionRatioScheduler::buildAdmissionPeakState(const std::list<GenerateStreamPtr>& ready_reservations) {
    auto state = std::make_unique<AdmissionPeakState>();
    state->streams.reserve(loading_cache_streams_.size() + running_streams_.size() + pending_decode_streams_.size()
                           + waiting_streams_.size() + ready_reservations.size());
    std::unordered_set<GenerateStream*> included;
    auto                                append_stream = [&](const GenerateStreamPtr& s) {
        if (!included.insert(s.get()).second) {
            return;
        }
        state->streams.push_back({s, current_kv_admission_ ? 0 : remainingKVAllocationSteps(s)});
        state->initial_need_blocks += estimateInitialNeedBlocks(s);
    };
    for (const auto& s : loading_cache_streams_) {
        append_stream(s);
    }
    for (const auto& s : running_streams_) {
        append_stream(s);
    }
    for (const auto& s : pending_decode_streams_) {
        append_stream(s);
    }
    for (const auto& s : ready_reservations) {
        append_stream(s);
    }
    for (const auto& s : waiting_streams_) {
        if (isAdmittedWaitingStream(s)) {
            append_stream(s);
        }
    }
    if (!current_kv_admission_) {
        std::sort(state->streams.begin(), state->streams.end(), longerLifetimeFirst);
        state->peak = estimateApproximatePeak(state->streams);
    }
    admission_peak_state_ = std::move(state);
}

bool PDFusionRatioScheduler::tryAddToAdmissionPeakState(const GenerateStreamPtr& new_stream,
                                                        int64_t                  initial_capacity,
                                                        int64_t                  lifecycle_capacity) {
    auto&     state              = *admission_peak_state_;
    const int remaining_kv_steps = current_kv_admission_ ? 0 : remainingKVAllocationSteps(new_stream);
    // Preserve the idle fast path, where the allocator reports an impossible standalone request.
    const bool enforce_capacity = !state.streams.empty();
    // Device KV-cache matching happens later in the allocator. At scheduler admission time the actual prefix hit is
    // unknown, so use the conservative no-hit estimate here.
    const int64_t initial_delta = estimateInitialNeedBlocks(new_stream);

    if (enforce_capacity
        && (state.initial_need_blocks + initial_delta > initial_capacity
            || (!current_kv_admission_ && state.peak.need_blocks > lifecycle_capacity))) {
        return false;
    }

    if (current_kv_admission_) {
        // Retain current allocation/reserve checks and in-flight accounting, but do not
        // budget to max_new_tokens. Decode grows KV through the existing allocator;
        // incremental allocation failure retains its existing MALLOC_FAILED behavior.
        state.streams.push_back({new_stream, 0});
        state.initial_need_blocks += initial_delta;
        return true;
    }

    const auto insert_it      = std::lower_bound(state.streams.begin(),
                                            state.streams.end(),
                                            AdmissionStreamInfo{new_stream, remaining_kv_steps},
                                            longerLifetimeFirst);
    const auto candidate_it   = state.streams.insert(insert_it, {new_stream, remaining_kv_steps});
    auto       candidate_peak = estimateApproximatePeak(state.streams);
    // Adding work cannot invalidate a block requirement already sampled before this candidate.
    candidate_peak.need_blocks = std::max(candidate_peak.need_blocks, state.peak.need_blocks);
    if (enforce_capacity && candidate_peak.need_blocks > lifecycle_capacity) {
        state.streams.erase(candidate_it);
        return false;
    }

    state.initial_need_blocks += initial_delta;
    state.peak = candidate_peak;
    return true;
}

bool PDFusionRatioScheduler::tryAddToWeightedAdmissionPeakState(const GenerateStreamPtr& new_stream) {
    auto&                state            = *admission_peak_state_;
    const bool           enforce_capacity = !state.streams.empty();
    const auto           capacities       = cache_manager_->poolCapacities();
    std::vector<int64_t> previous_peaks;
    previous_peaks.reserve(capacities.size());
    for (const auto& capacity : capacities) {
        // Re-read current ownership: earlier admissions in this round may
        // already own blocks, which have also left available_blocks.
        int64_t initial = std::max(new_stream->estimateInitialNeedBlocks(capacity.tag), 0);
        for (const auto& stream : state.streams) {
            initial += std::max(stream.stream->estimateInitialNeedBlocks(capacity.tag), 0);
        }
        const size_t initial_capacity = capacity.available_blocks > capacity.reserve_blocks ?
                                            capacity.available_blocks - capacity.reserve_blocks :
                                            0;
        const auto   previous         = estimateApproximatePeak(state.streams, capacity.tag).need_blocks;
        if (enforce_capacity
            && (initial > static_cast<int64_t>(initial_capacity)
                || previous > static_cast<int64_t>(capacity.available_blocks))) {
            return false;
        }
        previous_peaks.push_back(previous);
    }
    const AdmissionStreamInfo candidate{new_stream, remainingKVAllocationSteps(new_stream)};
    const auto                it = state.streams.insert(
        std::lower_bound(state.streams.begin(), state.streams.end(), candidate, longerLifetimeFirst), candidate);
    for (size_t id = 0; id < capacities.size(); ++id) {
        const auto peak = estimateApproximatePeak(state.streams, capacities[id].tag).need_blocks;
        if (enforce_capacity
            && std::max(previous_peaks[id], peak) > static_cast<int64_t>(capacities[id].available_blocks)) {
            state.streams.erase(it);
            return false;
        }
    }
    return true;
}

bool PDFusionRatioScheduler::tryAdmitKVForPrefill(const GenerateStreamPtr& new_stream) {
    if (!cache_manager_) {
        return false;
    }

    if (!admission_peak_state_) {
        buildAdmissionPeakState();
    }

    const auto& weights = cache_manager_->cacheConfig().pool_block_weights;
    if (std::any_of(weights.begin(), weights.end(), [](const auto& item) { return item.second != 1; })) {
        return tryAddToWeightedAdmissionPeakState(new_stream);
    }

    const size_t available        = cache_manager_->availableBlocksNum();
    const size_t reserved         = cache_manager_->reserveBlocksNum();
    const size_t initial_capacity = (available > reserved) ? (available - reserved) : 0;
    // Grouped requests are best-effort grouping, not all-or-nothing admission. Members are
    // checked individually against batch-size and prefill-token limits before KV admission;
    // KV gating intentionally preserves that behavior.
    const bool admitted =
        tryAddToAdmissionPeakState(new_stream, static_cast<int64_t>(initial_capacity), static_cast<int64_t>(available));
    if (trace_enabled_ && !admitted) {
        ++observation_.rejected_kv;
    }
    return admitted;
}

bool PDFusionRatioScheduler::classifyActivePrefillBatch() {
    const bool classified = !new_streams_.empty();
    for (auto it = new_streams_.begin(); it != new_streams_.end();) {
        const auto& stream = *it;
        stream->checkTimeoutAndHasError();

        const auto state    = stream->getStatus();
        const bool terminal = stream->hasError() || stream->hasEvent(StreamEvents::GenerateDone);
        if (state != StreamState::RUNNING || terminal) {
            if (state != StreamState::RUNNING && state != StreamState::FINISHED && !stream->hasError()) {
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "invalid active-prefill stream state");
            }
            stream->moveToNext();
            it = new_streams_.erase(it);
        } else if (stream->chunkedPrefillEnabled() && stream->isContextStream()) {
            ++it;
        } else {
            // A completed non-chunk/final prefill is decode-ready, but must not grow decode KV
            // until a DECODE round actually promotes it. Production dispatch already flips this
            // flag; setting it here also keeps fake/test prefills out of later context batches.
            stream->setIsContextStream(false);
            auto current = it++;
            pending_decode_streams_.splice(pending_decode_streams_.end(), new_streams_, current);
        }
    }
    has_unclassified_prefill_batch_ = false;
    return classified;
}

bool PDFusionRatioScheduler::promotePendingDecodeStreams() {
    bool processed = false;
    for (auto it = pending_decode_streams_.begin(); it != pending_decode_streams_.end();) {
        const auto& stream = *it;
        const auto state = stream->getStatus();
        if ((state != StreamState::RUNNING || stream->isContextStream()) && state != StreamState::FINISHED
            && !stream->hasError()) {
            stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "invalid pending-decode stream state");
        }

        if (state == StreamState::RUNNING && !stream->hasError() && !stream->hasEvent(StreamEvents::GenerateDone)
            && !stream->streamCacheResource().reserveLinearReplaySlot()) {
            ++it;
            continue;
        }
        processed            = true;
        const auto new_state = stream->moveToNext();
        if (new_state == StreamState::RUNNING) {
            auto current = it++;
            running_streams_.splice(running_streams_.end(), pending_decode_streams_, current);
        } else {
            if (new_state != StreamState::FINISHED) {
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "unexpected pending-decode promotion state");
                stream->moveToNext();
            }
            it = pending_decode_streams_.erase(it);
        }
    }
    return processed;
}

void PDFusionRatioScheduler::admitWaitingForCoordination(const std::list<GenerateStreamPtr>& ready_reservations) {
    admission_peak_state_.reset();
    if (!ready_reservations.empty()) {
        buildAdmissionPeakState(ready_reservations);
    }
    evaluateWaitingStreams(waiting_streams_, /*include_running_mode=*/false);
    admission_peak_state_.reset();
}

void PDFusionRatioScheduler::observeCommitted(const std::list<GenerateStreamPtr>& streams, bool prefill) {
    // Called under lock after the existing state machine has made the batch executable.
    observation_.committed_prefill = prefill ? streams.size() : 0;
    observation_.committed_decode  = prefill ? 0 : streams.size();
    for (const auto& stream : streams) {
        if (prefill) {
            observation_.committed_input_tokens += stream->contextLength();
        }
    }
    observation_.waiting_after = waiting_streams_.size();
    observation_.loading_after = loading_cache_streams_.size();
}

ScheduleObservation PDFusionRatioScheduler::lastScheduleObservation() {
    std::lock_guard<mutex> lock(lock_);
    return observation_;
}

int64_t PDFusionRatioScheduler::pendingDecodeStreamsSize() {
    std::lock_guard<mutex> lock(lock_);
    // Preserve the historical test/diagnostic meaning: streams returned by a prefill round but
    // not yet part of running decode, regardless of which classification stage they are in.
    return pending_decode_streams_.size() + new_streams_.size();
}

int64_t PDFusionRatioScheduler::decodeSincePrefillForTest() {
    std::lock_guard<mutex> lock(lock_);
    return decode_since_prefill_;
}

void PDFusionRatioScheduler::cancelExtraStreams() {
    cancelStreams(pending_decode_streams_);
    has_unclassified_prefill_batch_ = false;
    cancelStreams(new_streams_);
}

int64_t PDFusionRatioScheduler::extraOnflightStreams() const {
    return pending_decode_streams_.size() + new_streams_.size();
}

void PDFusionRatioScheduler::fillExtraMetrics(RtpLLMSchedulerMetricsCollector& collector) const {
    collector.pending_decode_stream_size = pending_decode_streams_.size();
    collector.decode_since_prefill       = decode_since_prefill_;
}

void PDFusionRatioScheduler::appendExtraRunningTaskList(std::vector<EngineScheduleInfo::TaskInfo>& task_list) const {
    appendTaskInfos(task_list, pending_decode_streams_);
    appendTaskInfos(task_list, new_streams_);
}

}  // namespace rtp_llm
