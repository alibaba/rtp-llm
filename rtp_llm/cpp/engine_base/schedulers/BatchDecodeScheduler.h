#pragma once

#include "autil/legacy/jsonizable.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerBase.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <list>
#include <optional>

namespace rtp_llm {

struct BatchDecodeSchedulerConfigLocal: public autil::legacy::Jsonizable {
    void Jsonize(autil::legacy::Jsonizable::JsonWrapper& json) override {
        json.Jsonize("batch_size", batch_size_);
        json.Jsonize("mode", mode_, "decode");
        json.Jsonize("force_perf_test", force_perf_test_, force_perf_test_);
    }
    uint32_t    batch_size_;
    std::string mode_;
    bool        force_perf_test_ = true;
};
class BatchDecodeScheduler: public SchedulerBase {
public:
    enum SchedulerType : std::uint8_t {
        kBatchDecode  = 0,
        kBatchPrefill = 1
    };
    BatchDecodeScheduler(const RuntimeConfig&                   runtime_config,
                         const std::shared_ptr<KVCacheManager>& cache_manager,
                         const kmonitor::MetricsReporterPtr     metrics_reporter,
                         int                                    dp_rank        = 0,
                         RoleType                               role_type      = RoleType::DECODE,
                         std::optional<int64_t>                 max_batch_size = std::nullopt):
        max_batch_size_(max_batch_size) {
        const auto initial_batch_size = runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_batch_size;
        const auto status             = validateBatchSize(initial_batch_size);
        RTP_LLM_CHECK_WITH_INFO(status.ok(), "%s", status.ToString().c_str());
        cache_manager_    = cache_manager;
        metrics_reporter_ = metrics_reporter;
        batch_size_       = initial_batch_size;
        // Real startup requests arrive before external scheduler controls. The
        // deployment role, not the synthetic warmup strategy, determines their mode.
        scheduler_type_ = role_type == RoleType::PREFILL ? SchedulerType::kBatchPrefill : SchedulerType::kBatchDecode;
        dp_rank_        = dp_rank;
    }
    virtual ~BatchDecodeScheduler() = default;

    // Reject inputs longer than the KV cache can hold; mark the stream errored so the caller
    // sees the failure via collectStreamOutput / pollStreamOutput. Mirrors FIFOScheduler.
    bool checkInputLength(const GenerateStreamPtr& stream) {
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
        {
            std::lock_guard<std::mutex>     lock(lock_);
            BatchDecodeSchedulerConfigLocal config;
            // Ordinary batch-size updates preserve a previously selected real-token policy.
            config.force_perf_test_ = force_perf_test_;
            try {
                autil::legacy::FromJsonString(config, scheduler_info);
            } catch (const autil::legacy::ExceptionBase& e) {
                return absl::InvalidArgumentError(e.what());
            }
            const auto status = validateBatchSize(config.batch_size_);
            if (!status.ok()) {
                return status;
            }
            batch_size_      = config.batch_size_;
            force_perf_test_ = config.force_perf_test_;
            if (config.mode_ == "decode") {
                scheduler_type_ = SchedulerType::kBatchDecode;
            } else if (config.mode_ == "prefill") {
                scheduler_type_ = SchedulerType::kBatchPrefill;
            }
            RTP_LLM_LOG_INFO("BatchDecodeScheduler update batch size to %d, mode to %d, force_perf_test=%d",
                             batch_size_,
                             int(scheduler_type_),
                             int(force_perf_test_));
        }
        cond_.notify_all();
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
            case StreamState::READY:
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "Unexpected Prefill READY in legacy scheduler");
                stream->moveToNext();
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
            if (!(*it)->hasError()) {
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

        // Refresh the drain state from the current queue. This batch may drain a mixed-mode tail,
        // but later homogeneous arrivals must go through the normal batch-size gate.
        draining_mixed_modes_ = has_other_mode;
        for (auto& stream : selected_streams) {
            if (stop_requested_.load()) {
                return;
            }
            stream->reportEvent(StreamEvents::CanRun);
            // 忙等stream load cache done, 和原有SyncLoadCache逻辑等效
            while (!stop_requested_.load() && stream->getStatus() != StreamState::FINISHED
                   && stream->moveToNext() != StreamState::RUNNING) {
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
            if (force_perf_test_) {
                (*it)->setPerfTest(true);
            }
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

    absl::StatusOr<std::list<GenerateStreamPtr>> schedule() override {
        std::unique_lock<std::mutex> lock(lock_);
        // An idle DP rank must return to the engine to run alignment work even
        // while another rank still owns a full batch. Keep admission unchanged.
        cond_.wait_for(lock, poll_interval_, [this] {
            return stop_requested_.load() || waiting_streams_.size() >= batch_size_ || running_streams_.size() > 0
                   || !loading_cache_streams_.empty() || (draining_mixed_modes_ && !waiting_streams_.empty());
        });

        if (stop_requested_.load()) {
            return std::list<GenerateStreamPtr>{};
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
                return std::list<GenerateStreamPtr>{};
            }
            if (!running_streams_.empty()) {
                initRunningStreams();
                RTP_LLM_LOG_INFO("BatchDecodeScheduler::schedule: running_streams_.size() = %d, start run",
                                 running_streams_.size());
            }
        }

        return running_streams_;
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
    absl::Status validateBatchSize(int64_t batch_size) const {
        if (max_batch_size_ && (batch_size <= 0 || batch_size > *max_batch_size_)) {
            return absl::InvalidArgumentError("batch_size " + std::to_string(batch_size)
                                              + " is outside the supported fixed fractional DSpARK batch range [1, "
                                              + std::to_string(*max_batch_size_)
                                              + "]; configure CONCURRENCY_LIMIT (max_generate_batch_size) and any "
                                                "packed decode capture buckets for the largest required batch");
        }
        return absl::OkStatus();
    }

    const std::optional<int64_t> max_batch_size_;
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
    bool                         force_perf_test_      = true;

    std::shared_ptr<KVCacheManager> cache_manager_;
    kmonitor::MetricsReporterPtr    metrics_reporter_;
    SchedulerType                   scheduler_type_;
    int                             dp_rank_ = 0;
};

}  // namespace rtp_llm
