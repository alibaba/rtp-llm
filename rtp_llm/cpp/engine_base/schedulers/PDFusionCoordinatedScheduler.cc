#include "rtp_llm/cpp/engine_base/schedulers/PDFusionCoordinatedScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "autil/TimeUtility.h"
#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>
#include <unistd.h>
#if __has_include(<torch/csrc/distributed/c10d/GroupRegistry.hpp>)
#include <ATen/ops/from_blob.h>
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#endif
namespace rtp_llm {
namespace {
int64_t nowUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
RuntimeConfig schedulerRuntime(const RuntimeConfig& runtime, const PDFusionCadenceConfig& cadence_config) {
    auto effective = runtime;
    if (cadence_config.adaptive) {
        // The inherited admission machinery must not parse an unused legacy ratio.
        effective.fifo_scheduler_config.decode_prefill_ratio = "1";
    }
    return effective;
}
#if __has_include(<torch/csrc/distributed/c10d/GroupRegistry.hpp>)
PDFusionScheduleCoordinator::AllGather cadenceAllGather(const std::string& group_id, int rank, int rank_count) {
    auto group = c10d::resolve_process_group(group_id);
    if (group->getRank() != rank || group->getSize() != rank_count) {
        throw std::invalid_argument("cadence control group does not match DP ranks");
    }
    return [group = std::move(group), rank_count](void* input, void* output, size_t bytes, int timeout_ms) {
        const auto             count   = static_cast<int64_t>(bytes);
        const auto             options = at::TensorOptions().dtype(at::kByte).device(at::kCPU);
        auto                   send    = at::from_blob(input, {count}, options);
        auto                   recv    = at::from_blob(output, {rank_count * count}, options);
        c10d::AllgatherOptions gather_options;
        gather_options.timeout = std::chrono::milliseconds(timeout_ms);
        group->_allgather_base(recv, send, gather_options)->wait();
    };
}
#endif
}  // namespace
PDFusionCoordinatedScheduler::PDFusionCoordinatedScheduler(const RuntimeConfig&                   runtime,
                                                           const ModelConfig&                     model,
                                                           const PDSepConfig&                     pd,
                                                           const ParallelismConfig&               parallel,
                                                           const std::shared_ptr<KVCacheManager>& cache,
                                                           const kmonitor::MetricsReporterPtr     reporter,
                                                           int                                    mtp_tokens,
                                                           PDFusionCadenceConfig                  cadence_config):
    PDFusionRatioScheduler(schedulerRuntime(runtime, cadence_config), model, pd, parallel, cache, reporter),
    group_id_(runtime.fifo_scheduler_config.pdfusion_coord_group_id),
    rank_(parallel.dp_rank),
    rank_count_(parallel.dp_size),
    mtp_tokens_(mtp_tokens),
    timeout_ms_(runtime.fifo_scheduler_config.pdfusion_coord_timeout_ms),
    decode_steps_(cadence_config.decodeSteps(runtime.fifo_scheduler_config.decode_prefill_ratio)),
    cadence_config_(cadence_config),
    cadence_(decode_steps_, rank_count_, cadence_config_),
    max_context_batch_size_(runtime.fifo_scheduler_config.max_context_batch_size) {
    if (runtime.fifo_scheduler_config.pdfusion_coord_timeout_ms < 1
        || runtime.fifo_scheduler_config.pdfusion_coord_timeout_ms > 600000) {
        throw std::invalid_argument("global control timeout outside [1,600000] ms");
    }
    if (group_id_.empty()) {
        throw std::invalid_argument("global cadence requires an initialized control group");
    }
    if (parallel.local_world_size < parallel.world_size) {
#if __has_include(<torch/csrc/distributed/c10d/GroupRegistry.hpp>)
        all_gather_ = cadenceAllGather(group_id_, rank_, rank_count_);
#else
        throw std::invalid_argument("multi-host cadence requires PyTorch process group registration support");
#endif
    }
    if (max_context_batch_size_ < 1 || (!cadence_config_.adaptive && max_context_batch_size_ != 1)) {
        throw std::invalid_argument("adaptive cadence requires context batch limit >=1; legacy cadence requires 1");
    }
    if (cadence_config_.adaptive) {
        const auto* path = std::getenv("PDFUSION_CADENCE_DRAIN_FILE");
        if (path && *path) {
            drain_file_ = path;
            if (drain_file_.front() != '/') {
                throw std::invalid_argument("cadence drain marker path must be absolute");
            }
        }
    }
    RTP_LLM_LOG_INFO("PDFUSION_CADENCE adaptive=%ld decode_window=%ld low_water_pct=%ld prefill_max_wait_ms=%ld "
                     "min_decode_share_pct=%ld max_context_batch_size=%ld sync_mm_prefill=%ld sync_mm_max_batch=%ld",
                     cadence_config_.adaptive,
                     cadence_config_.decode_window,
                     cadence_config_.low_water_pct,
                     cadence_config_.prefill_max_wait_ms,
                     cadence_config_.min_decode_share_pct,
                     max_context_batch_size_,
                     cadence_config_.sync_mm_prefill,
                     cadence_config_.sync_mm_max_batch);
}
bool PDFusionCoordinatedScheduler::observeDrainMarker() {
    if (draining_ || drain_file_.empty()) {
        return draining_;
    }
    if (::access(drain_file_.c_str(), F_OK) != 0) {
        if (errno == ENOENT) {
            return false;
        }
        throw std::runtime_error("cannot inspect cadence drain marker");
    }
    // The producer publishes by atomic rename after stopping new submissions.
    // Bind the marker to this control group, so a stale/foreign run cannot drain it.
    std::ifstream marker(drain_file_);
    std::string   token;
    if (!std::getline(marker, token) || token != group_id_ || marker.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("invalid cadence drain marker group identity");
    }
    draining_ = true;
    return true;
}
bool PDFusionCoordinatedScheduler::evaluateRunningMemory(const std::list<GenerateStreamPtr>& streams,
                                                         const GenerateStreamPtr&            candidate) {
    if (cadence_config_.adaptive) {
        // Async loads returning to WAITING already own a slot and initial KV.
        // Advance them even while admission is throttled; never count them twice.
        if (std::find(prefill_reservations_.begin(), prefill_reservations_.end(), candidate)
            != prefill_reservations_.end()) {
            return true;
        }
        if (!prefill_admit_allowed_) {
            return false;
        }
        auto batch = prefill_reservations_;
        for (const auto& stream : streams) {
            if (std::find(batch.begin(), batch.end(), stream) == batch.end()) {
                batch.push_back(stream);
            }
        }
        // Adaptive Prefill has no independent request-count cap. Charge the
        // packed work of every reservation; the inherited concurrency and KV
        // checks still cover active Decode and all in-flight Prefill requests.
        return evaluatePrefillMemory(batch, candidate, true);
    }
    if (!streams.empty()) {
        ++observation_.rejected_batch;
        return false;
    }
    // A cache-loading reservation already passed admission and owns its initial KV.
    // Re-admitting it would count itself twice in the inherited peak snapshot.
    if (candidate->hasEvent(StreamEvents::CanRun) && candidate->hasEvent(StreamEvents::LoadInitiated)
        && candidate->curBlocksNum() > 0 && candidate->isContextStream()) {
        return true;
    }
    if (!prefill_admit_allowed_) {
        return false;
    }
    return PDFusionRatioScheduler::evaluateRunningMemory(streams, candidate);
}
int64_t PDFusionCoordinatedScheduler::extraOnflightStreams() const {
    return pending_decode_streams_.size() + new_streams_.size();
}
void PDFusionCoordinatedScheduler::cancelExtraStreams() {
    PDFusionRatioScheduler::cancelExtraStreams();
    prepared_decode_.clear();
    committed_.clear();
    decode_last_served_us_.clear();
    prefill_ready_since_us_.clear();
    prefill_reservations_.clear();
    prepared_sync_mm_prefill_.clear();
}
void PDFusionCoordinatedScheduler::selectSyncMultimodalCandidates() {
    prepared_sync_mm_prefill_.clear();
    if (!prefill_admit_allowed_) {
        return;
    }
    if (!cadence_config_.adaptive && (!new_streams_.empty() || !loading_cache_streams_.empty())) {
        return;
    }
    for (const auto& stream : waiting_streams_) {
        if (!stream->hasError() && stream->generateInput()->multimodal_prepared_late) {
            return;  // KV shortage must not grow a second prepared cohort.
        }
    }
    const size_t mm_limit = cadence_config_.adaptive ?
                                (cadence_config_.sync_mm_max_batch > 0 ?
                                     static_cast<size_t>(cadence_config_.sync_mm_max_batch) :
                                     std::max<size_t>(1, static_cast<size_t>(max_context_batch_size_))) :
                                size_t{1};

    std::list<GenerateStreamPtr>        dry_batch;
    std::unordered_set<GenerateStream*> included;
    for (const auto* queue : {&new_streams_, &loading_cache_streams_, &waiting_streams_}) {
        for (const auto& stream : *queue) {
            if (stream->isContextStream() && stream->hasEvent(StreamEvents::CanRun)
                && stream->hasEvent(StreamEvents::LoadInitiated) && !stream->hasError()
                && included.insert(stream.get()).second) {
                dry_batch.push_back(stream);
            }
        }
    }

    bool has_scheduling_type     = !new_streams_.empty();
    bool scheduling_prefill_only = has_scheduling_type ? isPrefillOnly(new_streams_.front()) : false;

    const size_t inited_kv_streams =
        max_inited_kv_cache_streams_ > 0 ? (countInitedKVCacheStreams() + pending_decode_streams_.size()) : 0;
    size_t admitted_new_init = 0;

    resetAdmissionPeakState();
    buildAdmissionPeakState(new_streams_);
    for (const auto& stream : waiting_streams_) {
        if (prepared_sync_mm_prefill_.size() >= mm_limit) {
            break;
        }
        if (stream->hasError() || !stream->hasPendingMultimodal()) {
            continue;
        }
        const bool prefill_only = isPrefillOnly(stream);
        if (has_scheduling_type && scheduling_prefill_only != prefill_only) {
            continue;
        }
        const bool already_inited_kv = stream->curBlocksNum() > 0;
        if (max_inited_kv_cache_streams_ > 0 && !already_inited_kv
            && inited_kv_streams + admitted_new_init >= max_inited_kv_cache_streams_) {
            break;
        }
        if (!evaluatePrefillMemory(dry_batch, stream, /*packed_tokens=*/cadence_config_.adaptive != 0)) {
            continue;
        }
        dry_batch.push_back(stream);
        prepared_sync_mm_prefill_.push_back(stream);
        if (!has_scheduling_type) {
            has_scheduling_type     = true;
            scheduling_prefill_only = prefill_only;
        }
        if (max_inited_kv_cache_streams_ > 0 && !already_inited_kv) {
            ++admitted_new_init;
        }
        if (!cadence_config_.adaptive) {
            break;
        }
    }
    resetAdmissionPeakState();
}
void PDFusionCoordinatedScheduler::admitPreparedSyncMultimodal(const std::vector<GenerateStreamPtr>& batch) {
    if (batch.empty()) {
        return;
    }
    std::unordered_set<GenerateStream*> targets;
    targets.reserve(batch.size());
    for (const auto& stream : batch) {
        if (stream) {
            targets.insert(stream.get());
        }
    }
    std::list<GenerateStreamPtr> cohort_waiting;
    for (auto it = waiting_streams_.begin(); it != waiting_streams_.end();) {
        if (targets.count(it->get())) {
            auto current = it++;
            cohort_waiting.splice(cohort_waiting.end(), waiting_streams_, current);
        } else {
            ++it;
        }
    }
    if (cohort_waiting.empty()) {
        return;
    }
    if (cadence_config_.adaptive) {
        prefill_reservations_.clear();
        std::unordered_set<GenerateStream*> included;
        for (const auto* queue : {&new_streams_, &loading_cache_streams_, &waiting_streams_}) {
            for (const auto& stream : *queue) {
                if (stream->isContextStream() && stream->hasEvent(StreamEvents::CanRun)
                    && stream->hasEvent(StreamEvents::LoadInitiated) && !stream->hasError()
                    && included.insert(stream.get()).second) {
                    prefill_reservations_.push_back(stream);
                }
            }
        }
    }
    resetAdmissionPeakState();
    buildAdmissionPeakState(new_streams_);
    evaluateWaitingStreams(cohort_waiting, /*include_running_mode=*/false);
    resetAdmissionPeakState();
    prefill_reservations_.clear();
    if (!cohort_waiting.empty()) {
        waiting_streams_.splice(waiting_streams_.begin(), cohort_waiting);
    }
}
PDFusionPreparedState PDFusionCoordinatedScheduler::prepareLocal(int64_t epoch) {
    std::unique_lock<std::mutex> guard(lock_);
    if (epoch != prepared_epoch_ + 1 || committed_epoch_ != prepared_epoch_ || !model_completed_) {
        throw std::logic_error("prepareLocal duplicate or unfinished epoch");
    }
    prepared_epoch_ = epoch;
    PDFusionPreparedState state;
    state.last_model_us = last_model_us_;
    if (stop_) {
        state.stopped = 1;
        return state;
    }
    state.draining     = observeDrainMarker();
    observation_       = {};
    observation_.valid = true;
    evaluateAndUpdateStreams(loading_cache_streams_);
    refreshAndReapTerminalStreams(waiting_streams_);
    refreshAndReapTerminalStreams(running_streams_);
    refreshAndReapTerminalStreams(pending_decode_streams_);
    refreshAndReapTerminalStreams(new_streams_);
    evaluateAndUpdateStreams(running_streams_);
    promotePendingDecodeStreams();
    observation_.waiting = waiting_streams_.size();
    observation_.loading = loading_cache_streams_.size();
    observation_.running = running_streams_.size();
    observation_.pending = pending_decode_streams_.size();
    // The global time budget throttles only fresh admission, never revokes an
    // already admitted async load or ready reservation. An empty local Decode
    // batch can always refill, including after cancellation and at the tail.
    prefill_admit_allowed_ = cadence_.prefillAdmissionAllowed() || running_streams_.empty();
    // Never wait for media/ViT in the global PREPARE/COMMIT exchange.
    // When sync_mm_prefill is enabled, defer ViT to the synchronized PREFILL phase
    // so Decode runs without ViT GPU contention and ViT runs serially before Prefill.
    prepared_sync_mm_prefill_.clear();
    if (!cadence_config_.sync_mm_prefill) {
        advanceLateMultimodal(guard, prefill_admit_allowed_);
    }
    if (cadence_config_.adaptive) {
        // Snapshot all existing reservations before evaluating fresh candidates.
        // evaluateWaitingStreams owns the CanRun/initKVBlock/LoadInitiated transitions.
        prefill_reservations_.clear();
        std::unordered_set<GenerateStream*> included;
        for (const auto* queue : {&new_streams_, &loading_cache_streams_, &waiting_streams_}) {
            for (const auto& stream : *queue) {
                if (stream->isContextStream() && stream->hasEvent(StreamEvents::CanRun)
                    && stream->hasEvent(StreamEvents::LoadInitiated) && !stream->hasError()
                    && included.insert(stream.get()).second) {
                    prefill_reservations_.push_back(stream);
                }
            }
        }
        admitWaitingForCoordination(new_streams_);
        prefill_reservations_.clear();
    } else if (new_streams_.empty() && loading_cache_streams_.empty()) {
        admitWaitingForCoordination();
    }
    if (cadence_config_.sync_mm_prefill) {
        selectSyncMultimodalCandidates();
    }
    const auto                          now = nowUs();
    std::unordered_set<GenerateStream*> ready_streams;
    for (const auto& stream : new_streams_) {
        if (stream->getStatus() != StreamState::RUNNING || !stream->isContextStream()
            || !stream->hasEvent(StreamEvents::LoadInitiated)) {
            throw std::logic_error("prefill reservation is not executable");
        }
        ++state.ready_prefill;
        state.input_tokens += stream->contextLength();
        ready_streams.insert(stream.get());
        const auto since      = prefill_ready_since_us_.emplace(stream.get(), now).first->second;
        state.oldest_ready_us = std::max(state.oldest_ready_us, now - since);
    }
    for (const auto& stream : prepared_sync_mm_prefill_) {
        ++state.ready_prefill;
        state.input_tokens += stream->contextLength();
        ready_streams.insert(stream.get());
        const auto since      = prefill_ready_since_us_.emplace(stream.get(), now).first->second;
        state.oldest_ready_us = std::max(state.oldest_ready_us, now - since);
    }
    for (auto it = prefill_ready_since_us_.begin(); it != prefill_ready_since_us_.end();) {
        if (!ready_streams.count(it->first)) {
            it = prefill_ready_since_us_.erase(it);
        } else {
            ++it;
        }
    }
    prepared_decode_ = running_streams_;
    std::unordered_set<int64_t> active;
    for (const auto& stream : prepared_decode_) {
        if (stream->isContextStream() || stream->getStatus() != StreamState::RUNNING) {
            throw std::logic_error("decode reservation is not executable");
        }
        active.insert(stream->streamId());
        const auto entry         = decode_last_served_us_.emplace(stream->streamId(), now).first;
        state.decode_unserved_us = std::max(state.decode_unserved_us, now - entry->second);
        ++state.ready_decode;
    }
    for (auto it = decode_last_served_us_.begin(); it != decode_last_served_us_.end();) {
        if (!active.count(it->first)) {
            it = decode_last_served_us_.erase(it);
        } else {
            ++it;
        }
    }
    state.waiting             = waiting_streams_.size();
    state.loading             = loading_cache_streams_.size();
    state.kv_available        = cache_manager_->availableBlocksNum();
    observation_.kv_available = state.kv_available;
    observation_.kv_reserved  = cache_manager_->reserveBlocksNum();
    for (const auto& stream : waiting_streams_) {
        observation_.oldest_waiting_us = std::max(
            observation_.oldest_waiting_us,
            std::max<int64_t>(0, autil::TimeUtility::currentTimeInMicroSeconds() - stream->schedulerEnqueueTimeUs()));
    }
    return state;
}
std::list<GenerateStreamPtr> PDFusionCoordinatedScheduler::commitLocal(int64_t epoch, PDFusionPlan plan) {
    std::unique_lock<std::mutex> guard(lock_);
    if (epoch != prepared_epoch_ || committed_epoch_ == epoch || stop_) {
        throw std::logic_error("commitLocal duplicate, stale epoch or stop");
    }
    auto sync_mm_batch = std::move(prepared_sync_mm_prefill_);
    prepared_sync_mm_prefill_.clear();
    if (plan == PDFusionPlan::PREFILL && !sync_mm_batch.empty()) {
        guard.unlock();
        auto complete = GenerateStream::prepareLateMultimodalBatchDeferred(sync_mm_batch);
        guard.lock();
        if (stop_) {
            throw std::logic_error("commitLocal duplicate, stale epoch or stop");
        }
        complete();
        admitPreparedSyncMultimodal(sync_mm_batch);
    }
    committed_epoch_ = epoch;
    plan_            = plan;
    refreshAndReapTerminalStreams(new_streams_);
    refreshAndReapTerminalStreams(running_streams_);
    committed_.clear();
    if (plan == PDFusionPlan::PREFILL) {
        // No enqueue or admission here: only the prepared, resource-owning handles.
        committed_.splice(committed_.end(), new_streams_);
        pending_decode_streams_.insert(pending_decode_streams_.end(), committed_.begin(), committed_.end());
        prefill_ready_since_us_.clear();
    } else if (plan == PDFusionPlan::DECODE) {
        for (const auto& stream : prepared_decode_) {
            if (!stream->hasError() && !stream->hasEvent(StreamEvents::GenerateDone)
                && stream->getStatus() == StreamState::RUNNING) {
                committed_.push_back(stream);
            }
        }
    } else if (plan != PDFusionPlan::IDLE) {
        throw std::logic_error("invalid global plan");
    }
    prepared_decode_.clear();
    observation_.intent_prefill = plan == PDFusionPlan::PREFILL;
    observeCommitted(committed_, plan == PDFusionPlan::PREFILL);
    model_completed_ = false;
    reportMetrics();
    last_schedule_time_ = autil::TimeUtility::currentTimeInMilliSeconds();
    return committed_;
}
absl::Status PDFusionCoordinatedScheduler::stop() {
    std::lock_guard<std::mutex> guard(lock_);
    stop_ = true;
    prepared_sync_mm_prefill_.clear();
    // Do not release reserved KV while the engine may be executing or waiting
    // for commit acknowledgements. Resource release follows engine-loop join.
    for (const auto* streams :
         {&waiting_streams_, &loading_cache_streams_, &running_streams_, &pending_decode_streams_, &new_streams_}) {
        for (const auto& stream : *streams) {
            stream->reportError(ErrorCode::CANCELLED, "coordinated scheduler stopped");
        }
    }
    cond_.notify_all();
    return absl::OkStatus();
}
void PDFusionCoordinatedScheduler::releaseStoppedStreams() {
    if (coordinator_) {
        coordinator_->abort();
    }
    (void)FIFOSchedulerBase::stop();
}
void PDFusionCoordinatedScheduler::completeModelStep(int64_t model_elapsed_us) {
    std::lock_guard<std::mutex> guard(lock_);
    if (model_completed_) {
        throw std::logic_error("duplicate model completion");
    }
    const auto now = nowUs();
    for (const auto& stream : committed_) {
        decode_last_served_us_[stream->streamId()] = now;
    }
    committed_.clear();
    last_model_us_    = model_elapsed_us >= 0 ? model_elapsed_us : (model_started_us_ ? now - model_started_us_ : 0);
    model_started_us_ = 0;
    cadence_.finish(plan_, final_commits_);
    model_completed_ = true;
}
absl::StatusOr<ScheduleOutput> PDFusionCoordinatedScheduler::schedule() {
    try {
        // First connection happens on the engine loop, after normal warmup/capture.
        if (!coordinator_) {
            coordinator_ = std::make_unique<PDFusionScheduleCoordinator>(group_id_,
                                                                         rank_,
                                                                         decode_steps_,
                                                                         timeout_ms_,
                                                                         300000,
                                                                         rank_count_,
                                                                         mtp_tokens_,
                                                                         cadence_config_,
                                                                         std::move(all_gather_));
        }
        ++epoch_;
        const auto begin    = nowUs();
        const auto local    = prepareLocal(epoch_);
        last_prepared_      = local;
        const auto prepared = nowUs();
        const auto states   = coordinator_->exchange(epoch_, PDFusionScheduleCoordinator::Phase::PREPARE, local);
        plan_               = cadence_.choose(states);
        const auto            planned      = nowUs();
        auto                  streams      = commitLocal(epoch_, plan_);
        const auto            committed_at = nowUs();
        PDFusionPreparedState status;
        if (plan_ == PDFusionPlan::PREFILL) {
            status.ready_prefill = streams.size();
        }
        if (plan_ == PDFusionPlan::DECODE) {
            status.ready_decode = streams.size();
        }
        const auto commits    = coordinator_->exchange(epoch_, PDFusionScheduleCoordinator::Phase::COMMIT, status);
        final_commits_        = commits;
        const auto reconciled = nowUs();
        final_real_count_     = 0;
        ready_mask_           = 0;
        commit_mask_          = 0;
        for (int rank = 0; rank < rank_count_; ++rank) {
            if (states[rank].ready_prefill) {
                ready_mask_ |= int64_t{1} << rank;
            }
            const auto count = commits[rank].ready_prefill + commits[rank].ready_decode;
            if (commits[rank].ready_prefill > states[rank].ready_prefill
                || commits[rank].ready_decode > states[rank].ready_decode
                || (plan_ != PDFusionPlan::PREFILL && commits[rank].ready_prefill)
                || (plan_ != PDFusionPlan::DECODE && commits[rank].ready_decode)) {
                throw std::logic_error("commit exceeds prepared plan");
            }
            if (count) {
                commit_mask_ |= int64_t{1} << rank;
            }
            final_real_count_ += count;
        }
        prepare_us_       = prepared - begin;
        control_us_       = planned - prepared + reconciled - committed_at;
        commit_us_        = committed_at - planned;
        model_started_us_ = final_real_count_ ? nowUs() : 0;
        if (!final_real_count_) {
            completeModelStep();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return ScheduleOutput{std::move(streams), {}, true};
    } catch (const std::exception& error) {
        if (coordinator_) {
            coordinator_->abort();
        }
        return absl::InternalError(error.what());
    }
}
}  // namespace rtp_llm
