#pragma once

#include "autil/legacy/jsonizable.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerBase.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/Types.h"
#include <atomic>
#include <chrono>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <thread>
#include <list>
#include <exception>
#include <limits>

namespace rtp_llm {

struct BatchDecodeSchedulerConfigLocal: public autil::legacy::Jsonizable {
    void Jsonize(autil::legacy::Jsonizable::JsonWrapper& json) override {
        json.Jsonize("batch_size", batch_size_);
        json.Jsonize("mode", mode_, "decode");
    }
    int64_t     batch_size_ = 0;
    std::string mode_;
};
// Test-only scheduler that preserves explicitly requested batches.
class BatchDecodeScheduler: public SchedulerBase {
public:
    enum SchedulerType : std::uint8_t {
        kBatchDecode  = 0,
        kBatchPrefill = 1
    };
    BatchDecodeScheduler(const RuntimeConfig&                   runtime_config,
                         const std::shared_ptr<KVCacheManager>& cache_manager,
                         const kmonitor::MetricsReporterPtr     metrics_reporter,
                         int                                    dp_rank                 = 0,
                         std::chrono::milliseconds              allocation_wait_timeout = std::chrono::seconds(30),
                         std::function<std::chrono::steady_clock::time_point()> now = std::chrono::steady_clock::now,
                         int dp_size = 1, bool decode_only_perf = false):
        allocation_wait_timeout_(allocation_wait_timeout), now_(std::move(now)), dp_size_(dp_size),
        decode_only_perf_(decode_only_perf) {
        cache_manager_    = cache_manager;
        metrics_reporter_ = metrics_reporter;
        batch_size_       = runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_batch_size;
        scheduler_type_   = SchedulerType::kBatchDecode;
        dp_rank_          = dp_rank;
    }
    virtual ~BatchDecodeScheduler() = default;

    // Reject inputs longer than the KV cache can hold; mark the stream errored so the caller
    // sees the failure via collectStreamOutput / pollStreamOutput. Mirrors FIFOScheduler.
    bool checkInputLength(const GenerateStreamPtr& stream) {
        if (decode_only_perf_ && isPrefillOnly(stream)) {
            stream->reportError(ErrorCode::INVALID_PARAMS, "decode-only perf rejects prefill-only requests");
            return false;
        }
        if (cache_manager_ && stream->inputLength() > cache_manager_->maxAvailableTokensNum()) {
            stream->reportError(ErrorCode::EXCEEDS_KV_CACHE_MAX_LEN,
                                "input len " + std::to_string(stream->inputLength())
                                    + " is greater than kv cache max available tokens num "
                                    + std::to_string(cache_manager_->maxAvailableTokensNum()));
            return false;
        }
        return true;
    }

    absl::Status enqueue(const GenerateStreamPtr& stream) override {
        if (!checkInputLength(stream)) {
            return absl::InvalidArgumentError("Check input length failed");
        }
        {
            std::lock_guard<std::mutex> lock(lock_);
            if (stop_requested_.load()) {
                stream->reportError(ErrorCode::CANCELLED, "scheduler stopped");
                // Never admitted to the engine; no execution can own its KV.
                stream->moveToNext();
                return absl::CancelledError("scheduler stopped");
            }
            stream->recordSchedulerEnqueueTime(autil::TimeUtility::currentTimeInMicroSeconds());
            waiting_streams_.emplace_back(stream);
            if (waiting_streams_.size() % 16 == 0) {
                RTP_LLM_LOG_DEBUG("BatchDecodeScheduler::enqueue: waiting_streams_.size() = %d",
                                  waiting_streams_.size());
            }
        }
        cond_.notify_all();
        return absl::OkStatus();
    }

    // Returns the input vector unchanged so callers can index 1:1 with their original list.
    // Streams that fail checkInputLength are NOT added to the waiting queue; their success flag
    // is false and their error is already reported via reportError(). No group co-scheduling:
    // valid streams are admitted as ordinary individual streams.
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
    enqueueGroup(const std::vector<GenerateStreamPtr>& streams) override {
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
        std::vector<GenerateStreamPtr> stream_enqueued;
        stream_enqueued.reserve(streams.size());
        for (const auto& stream : streams) {
            const bool success = checkInputLength(stream);
            enqueue_successes.push_back(success);
            if (success) {
                stream_enqueued.emplace_back(stream);
            }
        }
        if (!stream_enqueued.empty()) {
            // One timestamp per group, mirroring FIFOSchedulerBase::enqueueGroup: publishes the
            // recorded request identity before the streams become visible to the scheduler loop.
            const auto enqueue_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
            for (auto& stream : stream_enqueued) {
                stream->recordSchedulerEnqueueTime(enqueue_time_us);
            }
        }
        {
            std::lock_guard<std::mutex> lock(lock_);
            if (stop_requested_.load()) {
                for (const auto& stream : stream_enqueued) {
                    stream->reportError(ErrorCode::CANCELLED, "scheduler stopped");
                    stream->moveToNext();
                }
                return {std::vector<bool>(streams.size(), false), streams};
            }
            waiting_streams_.insert(waiting_streams_.end(), stream_enqueued.begin(), stream_enqueued.end());
        }
        cond_.notify_all();
        return {std::move(enqueue_successes), streams};
    }

    absl::Status updateSchedulerInfo(const std::string& scheduler_info) override {
        BatchDecodeSchedulerConfigLocal config;
        try {
            autil::legacy::FromJsonString(config, scheduler_info);
        } catch (const std::exception& e) {
            return absl::InvalidArgumentError(e.what());
        }
        if (config.batch_size_ <= 0 || config.batch_size_ > std::numeric_limits<uint32_t>::max()) {
            return absl::InvalidArgumentError("BatchDecodeScheduler requires a positive batch_size fitting uint32");
        }
        if (config.mode_ != "decode" && config.mode_ != "prefill") {
            return absl::InvalidArgumentError("BatchDecodeScheduler mode must be decode or prefill");
        }
        if (decode_only_perf_ && config.mode_ != "decode") {
            return absl::InvalidArgumentError("decode-only perf cannot switch to prefill mode");
        }
        if (cache_manager_) {
            const auto& cache  = cache_manager_->cacheConfig();
            const auto& replay = cache.linear_replay;
            if (replay.enabled() && config.batch_size_ > replay.slotCount()) {
                return absl::InvalidArgumentError(
                    "BatchDecodeScheduler batch_size " + std::to_string(config.batch_size_)
                    + " exceeds LINEAR replay slot capacity " + std::to_string(replay.slotCount()));
            }
            const auto& mla = cache.mla_host_cache;
            // Prefill-mode benchmarks can continue with decode steps for the same batch.
            if (mla.pinnedDecode() && config.batch_size_ > mla.decode_batch_capacity) {
                return absl::InvalidArgumentError(
                    "BatchDecodeScheduler batch_size " + std::to_string(config.batch_size_)
                    + " exceeds pinned MLA working-set batch capacity " + std::to_string(mla.decode_batch_capacity));
            }
        }
        const auto batch_size = static_cast<uint32_t>(config.batch_size_);
        const auto mode       = config.mode_ == "decode" ? SchedulerType::kBatchDecode : SchedulerType::kBatchPrefill;
        {
            std::lock_guard<std::mutex> lock(lock_);
            batch_size_     = batch_size;
            scheduler_type_ = mode;
        }
        cond_.notify_all();
        RTP_LLM_LOG_INFO("BatchDecodeScheduler update batch size to %u, mode to %d", batch_size, int(mode));
        return absl::OkStatus();
    }

    // 根据状态机转移后的目标状态，将 stream 路由到对应的队列
    void addStreamToNewState(const GenerateStreamPtr& stream, StreamState new_state) {
        switch (new_state) {
            case StreamState::WAITING:
                waiting_streams_.push_back(stream);
                break;
            case StreamState::LOADING_CACHE:
                loading_cache_streams_.push_back(stream);
                break;
            case StreamState::RUNNING:
                running_streams_.push_back(stream);
                break;
            case StreamState::FINISHED:
                break;
            default:
                RTP_LLM_LOG_ERROR(
                    "Unknown state: %d for stream [%ld]", static_cast<int>(new_state), stream->streamId());
                break;
        }
    }

    // 通过 GenerateStateMachine 驱动每个 stream 的状态转移，状态变化的 stream 移入对应队列
    void evaluateAndUpdateStreams(std::list<GenerateStreamPtr>& streams) {
        for (auto it = streams.begin(); it != streams.end();) {
            auto state     = (*it)->getStatus();
            auto new_state = (*it)->moveToNext();
            if (new_state != state) {
                addStreamToNewState(*it, new_state);
                it = streams.erase(it);
            } else {
                it++;
            }
        }
    }

    void evaluateWaitingStreams() {
        // Finalize errored streams before selecting a batch so they cannot count toward its size.
        for (auto it = waiting_streams_.begin(); it != waiting_streams_.end();) {
            if (!(*it)->isFinished() && !(*it)->hasError()) {
                ++it;
                continue;
            }
            (*it)->moveToNext();
            it = waiting_streams_.erase(it);
        }

        // The outer gate counted entries that may just have been removed. Only an already-draining
        // mixed-mode tail may bypass the batch-size gate after errors are reaped.
        if (waiting_streams_.size() < batch_size_ && !draining_mixed_modes_) {
            return;
        }

        // Homogeneous queues run exactly batch_size_ streams; a mixed queue may yield a smaller
        // mode-homogeneous batch and drain its remaining tail in subsequent rounds.
        std::list<GenerateStreamPtr> selected_streams;
        bool                         has_execution_mode = false;
        bool                         prefill_only       = false;
        bool                         has_other_mode     = false;
        for (const auto& stream : waiting_streams_) {
            const bool stream_prefill_only = isPrefillOnly(stream);
            if (!has_execution_mode) {
                has_execution_mode = true;
                prefill_only       = stream_prefill_only;
            }
            if (stream_prefill_only != prefill_only) {
                has_other_mode = true;
                continue;
            }
            if (selected_streams.size() < batch_size_) {
                selected_streams.push_back(stream);
            }
        }

        if (auto blocked = tryReserveBatchReplaySlots(selected_streams)) {
            if (stop_requested_.load()) {
                return;
            }
            if (blocked->isFinished() || blocked->hasError()) {
                blocked->moveToNext();
                waiting_streams_.remove(blocked);
            } else {
                // The wait predicate still sees a full batch. Back off before the next scheduling pass.
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return;
        }
        // Refresh the drain state after selecting a batch. Later homogeneous arrivals go through the batch-size gate.
        draining_mixed_modes_ = has_other_mode;
        for (auto& stream : selected_streams) {
            if (stop_requested_.load()) {
                return;
            }
            if (scheduler_type_ == SchedulerType::kBatchDecode && !prefill_only
                && cache_manager_->cacheConfig().linear_replay.enabled()) {
                // Direct Decode starts from the prompt's final token, with its
                // already-processed prefix initialized before the first grow.
                stream->setPerfTest(true);
                stream->setIsContextStream(false);
            }
            stream->reportEvent(StreamEvents::CanRun);
            // This synchronous benchmark scheduler cannot execute the selected streams to
            // reclaim KV while admitting the batch. Bound consecutive allocation retries, but
            // leave actual cache I/O to the stream/request and connector timeout policies.
            auto allocation_deadline = now_() + allocation_wait_timeout_;
            while (!stop_requested_.load() && stream->getStatus() != StreamState::FINISHED) {
                const auto previous_state = stream->getStatus();
                const auto state          = stream->moveToNext();
                if (state == StreamState::RUNNING || state == StreamState::FINISHED) {
                    break;
                }
                if (state == StreamState::LOADING_CACHE || previous_state == StreamState::LOADING_CACHE) {
                    // Loading may return to WAITING for materialization/reallocation. Give
                    // that allocation its own budget, independent of time spent doing I/O.
                    allocation_deadline = now_() + allocation_wait_timeout_;
                } else if (state == StreamState::WAITING && now_() >= allocation_deadline) {
                    stream->reportError(ErrorCode::MALLOC_FAILED,
                                        "BatchDecodeScheduler: KV allocation reached the "
                                            + std::to_string(allocation_wait_timeout_.count()) + " ms wait limit");
                    stream->moveToNext();
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            // Keep selected streams in waiting_streams_ for finalizeStop().
            if (stop_requested_.load()) {
                return;
            }
        }
        for (const auto& stream : selected_streams) {
            waiting_streams_.remove(stream);
            if (stream->getStatus() == StreamState::RUNNING) {
                running_streams_.push_back(stream);
            }
        }
    }

    void initRunningStreams() {
        // set kvcache block
        for (auto it = running_streams_.begin(); it != running_streams_.end(); it++) {
            (*it)->setPerfTest(true);
            // reset start time，to get more accurate avg token time
            (*it)->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds());
            // only set gen_timeline = True for first rank
            if (dp_rank_ != 0) {
                (*it)->setGenTimeline(false);
            }
            if (scheduler_type_ == SchedulerType::kBatchDecode && !isPrefillOnly(*it)) {
                (*it)->setIsContextStream(false);
                // for linear attn, incrKVBlock to clear unused linear block
                (*it)->moveToNext();
            }
        }
    }

    absl::StatusOr<ScheduleOutput> schedule() override {
        std::unique_lock<std::mutex> lock(lock_);
        // NormalEngine adds DP placeholder streams after schedule() returns.
        // A locally finished rank must keep participating while peers still
        // decode (unforced MTP can finish in different iteration counts).
        // Match FIFOScheduler's DP polling bound without changing admission.
        const auto idle_wait = dp_size_ > 1 ? std::chrono::milliseconds(10) : std::chrono::milliseconds(30000);
        cond_.wait_for(lock, idle_wait, [this] {
            return stop_requested_.load() || waiting_streams_.size() >= batch_size_ || running_streams_.size() > 0
                   || !loading_cache_streams_.empty() || (draining_mixed_modes_ && !waiting_streams_.empty());
        });

        if (stop_requested_.load()) {
            return ScheduleOutput{{}, {}};
        }

        // 统一通过状态机驱动各队列中 stream 的状态转移
        // LOADING_CACHE -> DONE/WAITING: error / load cache done
        evaluateAndUpdateStreams(loading_cache_streams_);
        evaluateAndUpdateStreams(running_streams_);

        if (waiting_streams_.empty()) {
            draining_mixed_modes_ = false;
        }

        if (running_streams_.empty()
            && (waiting_streams_.size() >= batch_size_ || (draining_mixed_modes_ && !waiting_streams_.empty()))) {
            evaluateWaitingStreams();
            if (stop_requested_.load()) {
                return ScheduleOutput{{}, {}};
            }
            if (!running_streams_.empty()) {
                initRunningStreams();
                RTP_LLM_LOG_INFO("BatchDecodeScheduler::schedule: running_streams_.size() = %d, start run",
                                 running_streams_.size());
            }
        }

        return ScheduleOutput{running_streams_};
    }

    absl::Status stop() override {
        // Cache-load polling holds lock_, so publish the stop request first.
        stop_requested_.store(true);
        {
            // Pair with schedule's predicate check to avoid a lost wakeup.
            std::lock_guard<std::mutex> lock(lock_);
        }
        cond_.notify_all();
        // The engine can still be executing. Keep every stream and its KV alive.
        return absl::OkStatus();
    }

    absl::Status finalizeStop() override {
        std::lock_guard<std::mutex> lock(lock_);
        if (!stop_requested_.load()) {
            return absl::FailedPreconditionError("finalizeStop requires stop first");
        }
        // Called only after the engine loop joins and executor dispatch drains.
        for (auto* streams : {&waiting_streams_, &loading_cache_streams_, &running_streams_}) {
            for (const auto& stream : *streams) {
                if (!stream->isFinished() && !stream->hasEvent(StreamEvents::GenerateDone) && !stream->hasError()) {
                    stream->reportError(ErrorCode::CANCELLED, "scheduler stopped");
                }
                stream->moveToNext();
            }
            streams->clear();
        }
        draining_mixed_modes_ = false;
        return absl::OkStatus();
    }

    bool empty() override {
        // Not implemented
        return true;  // 默认返回值
    }

    int64_t lastScheduleTime() override {
        return 0;  // 默认返回值
    }

    int64_t onflightStreams() override {
        std::lock_guard<std::mutex> lock(lock_);
        return waiting_streams_.size() + loading_cache_streams_.size() + running_streams_.size();
    }

private:
    GenerateStreamPtr tryReserveBatchReplaySlots(const std::list<GenerateStreamPtr>& streams) {
        std::vector<StreamCacheResource*> reservations;
        for (const auto& stream : streams) {
            auto& resource       = stream->streamCacheResource();
            bool  newly_reserved = false;
            if (!resource.reserveLinearReplaySlot(&newly_reserved)) {
                for (auto* reserved : reservations) {
                    reserved->releaseUnusedLinearReplaySlot();
                }
                return stream;
            }
            if (newly_reserved) {
                reservations.push_back(&resource);
            }
        }
        return nullptr;
    }

    std::atomic<bool>            stop_requested_{false};
    std::mutex                   lock_;
    std::condition_variable      cond_;
    std::list<GenerateStreamPtr> waiting_streams_;
    std::list<GenerateStreamPtr> loading_cache_streams_;
    std::list<GenerateStreamPtr> running_streams_;
    uint32_t                     batch_size_;
    bool                         reorder_request_;
    uint32_t                     current_step_         = 0;
    bool                         draining_mixed_modes_ = false;

    std::shared_ptr<KVCacheManager>                              cache_manager_;
    kmonitor::MetricsReporterPtr                                 metrics_reporter_;
    SchedulerType                                                scheduler_type_;
    int                                                          dp_rank_ = 0;
    const std::chrono::milliseconds                              allocation_wait_timeout_;
    const std::function<std::chrono::steady_clock::time_point()> now_;
    const int                                                   dp_size_;
    const bool                                                  decode_only_perf_;
};

}  // namespace rtp_llm
