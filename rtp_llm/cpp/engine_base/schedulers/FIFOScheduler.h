#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <deque>
#include <list>
#include <optional>
#include <unordered_map>
#include <unordered_set>

#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOSchedulerBase.h"
#include "kmonitor/client/MetricsReporter.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/engine_base/schedulers/EngineScheduleInfo.h"
namespace rtp_llm {

class FIFOScheduler: public FIFOSchedulerBase {
public:
    explicit FIFOScheduler(const RuntimeConfig&                   runtime_config,
                           const ModelConfig&                     model_config,
                           const PDSepConfig&                     pd_sep_config,
                           const ParallelismConfig&               parallelism_config,
                           const std::shared_ptr<KVCacheManager>& cache_manager,
                           const kmonitor::MetricsReporterPtr     metrics_reporter = nullptr,
                           const int                              max_score_len    = 1);

    ~FIFOScheduler() override;

    // Group-aware enqueue: streams enter the dedicated group queues and are
    // co-scheduled at an isolated execution boundary. Falls back to individual
    // FIFO admission when the group exceeds scheduler-wide limits.
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
    enqueueGroup(const std::vector<GenerateStreamPtr>& streams) override;

    absl::StatusOr<ScheduleOutput> schedule() override;
    struct QueuedPrefillBatch {
        std::list<GenerateStreamPtr> streams;
        size_t                       inited_streams         = 0;
        bool                         leased                 = false;
        bool                         serial                 = false;
        bool                         grouped                = false;
        bool                         has_chunk_continuation = false;
        int64_t                      claim_time_us          = 0;
    };
    void subscribePrefillCapacityChanges();
    void runPrefillScheduling(std::chrono::milliseconds fallback_poll_interval  = std::chrono::milliseconds(3),
                              std::chrono::milliseconds capacity_retry_interval = std::chrono::milliseconds(100));
    void runPrefillLoad(std::chrono::milliseconds fallback_poll_interval = std::chrono::milliseconds(3));
    std::optional<QueuedPrefillBatch> claimQueuedPrefill();
    int64_t                           completeQueuedPrefill(QueuedPrefillBatch batch);
    // Legacy prepare APIs still exercised by historical scheduler tests.
    bool         pruneInvalidPreparedPrefill(std::list<GenerateStreamPtr>& streams);
    bool         refreshPreparedPrefill(std::list<GenerateStreamPtr>& streams);
    bool         beginPrefillExecution();
    int64_t      completePrefillExecution();
    void         discardPreparedPrefill(const std::string& error);
    absl::Status requestStop() override;
    absl::Status stop() override;
    absl::Status finalizeStop() override;

public:
    // for test. Group-aware shadow of the FIFOSchedulerBase helper so that
    // streams parked in the group queues stay observable.
    int64_t waitingStreamsSize();
    using FIFOSchedulerBase::runningStreamsSize;
    std::vector<EngineScheduleInfo::TaskInfo> waitingTaskList() override;

private:
    using StreamGroup      = std::list<GenerateStreamPtr>;
    using StreamGroupQueue = std::list<StreamGroup>;

    // Which lane owns the currently running execution batch. Group batches are
    // isolated: ordinary streams must not join a group's boundary and vice versa.
    enum class AdmissionLane {
        NONE,
        NORMAL,
        GROUP,
    };

    // Resource admission counts streams that made progress, including cache loads.
    // The uncached prefill quota separately counts only this round's executable streams.
    struct ScheduleRuntime {
        size_t admitted_stream_count                     = 0;
        size_t admitted_prefill_token_size_with_cache    = 0;
        size_t admitted_prefill_max_seq_len_with_cache   = 0;
        size_t admitted_prefill_sequence_count           = 0;
        size_t admitted_prefill_token_size_without_cache = 0;
        size_t forward_prefill_token_size_without_cache  = 0;
        size_t newly_inited_kv_streams                   = 0;
    };

    const char* schedulerName() const override {
        return "FIFOScheduler";
    }
    bool evaluateRunningMemory(const std::list<GenerateStreamPtr>& streams,
                               const GenerateStreamPtr&            new_stream) override;
    // Counter-based admission check used by admitWaitingStreams(). evaluateRunningMemory()
    // is the list-based FIFOSchedulerBase entry point and delegates here.
    bool   evaluateRunningBatch(const ScheduleRuntime& schedule_runtime, const GenerateStreamPtr& new_stream) const;
    // Overload for group-queue admission: the admitted streams are tracked as a list
    // because ScheduleRuntime is not built in the group-queue path.
    bool   evaluateRunningBatch(const std::list<GenerateStreamPtr>& streams, const GenerateStreamPtr& new_stream) const;
    bool   usesChunkedPrefillAdmission() const;
    bool   hasPendingLocalDecode() const;
    bool   fitsPrefillTokenLimits(size_t                   admitted_stream_count,
                                  size_t                   admitted_tokens,
                                  size_t                   admitted_tokens_without_cache,
                                  size_t                   admitted_max_seq_len,
                                  size_t                   admitted_sequence_count,
                                  const GenerateStreamPtr& candidate) const;
    bool   fitsPrefillTokenLimits(const ScheduleRuntime&   runtime,
                                  const GenerateStreamPtr& candidate,
                                  bool                     continuous_prefill = false,
                                  bool                     already_accounted  = false) const;
    size_t prefillAdmissionSeqLen(const GenerateStreamPtr& stream, bool continuous_prefill) const;
    size_t prefillQueryTokens(const GenerateStreamPtr& stream, bool continuous_prefill) const;
    size_t prefillTokenCostWithoutCache(const GenerateStreamPtr& stream) const;
    size_t prefillSeqLenWithCache(const GenerateStreamPtr& stream) const;
    size_t prefillTokenCostWithCache(const GenerateStreamPtr& stream) const;
    // Group-aware shadow of FIFOSchedulerBase::countInitedKVCacheStreams(): streams parked
    // in the group queues also hold inited KV blocks and must count against the limit.
    size_t countInitedKVCacheStreams() const;
    size_t groupQueueStreamsSize(const StreamGroupQueue& group_queue) const;
    void   accountBatchMetrics(const GenerateStreamPtr& new_stream);
    bool   waitPredicate() override;
    void   onRunningStream(const GenerateStreamPtr& stream) override;
    // FIFO-specific replacement for FIFOSchedulerBase::evaluateWaitingStreams(): admission and
    // state transition happen in a single pass so that per-round token budgets only account for
    // streams that really advanced, and errored streams behind a saturated budget are still
    // finalized. FIFOSchedulerBase::evaluateWaitingStreams() is left untouched for the other
    // FIFOSchedulerBase subclasses.
    void admitWaitingStreams(std::list<GenerateStreamPtr>&       waiting_streams,
                             const std::list<GenerateStreamPtr>& already_admitted_streams,
                             bool                                prepared_only   = false,
                             bool                                allow_admission = true);

    struct PrefillScheduleMetrics;
    struct PrefillLoadWorker;
    struct PrefillLoadUpdate;
    void publishPrefillLoadUpdate(PrefillLoadUpdate& update);
    StreamState
    advancePrefillLoad(const GenerateStreamPtr& stream, PrefillLoadUpdate& update, bool* capacity_blocked = nullptr);
    void watchPrefillLoad(const GenerateStreamPtr& stream);

    // Scheduler thread, with lock_ held.
    void                                       waitForPrefillScheduling(std::unique_lock<std::mutex>&                        lock,
                                                                        std::chrono::steady_clock::time_point                next_fallback,
                                                                        std::optional<std::chrono::steady_clock::time_point> next_metrics);
    bool                                       retireInvalidPrefill();
    bool                                       prepareQueuedPrefill(QueuedPrefillBatch& discarded, bool retry_capacity);
    void                                       preparePrefillGroup(bool retry_capacity);
    std::vector<std::shared_ptr<AsyncContext>> takePrefillGroupLoadContexts();
    void watchPrefillGroupLoads(const std::vector<std::shared_ptr<AsyncContext>>& loads);

    size_t prefillLoadStreamLimit() const;
    // True when an eligible local continuation needs the active pipeline to drain.
    bool dispatchPrefillLoads();
    void appendReadyPrefill(QueuedPrefillBatch& batch);
    void appendChunkedReadyPrefill(QueuedPrefillBatch& batch);
    void pruneInvalidQueuedPrefill(QueuedPrefillBatch& discarded);
    void refreshQueuedPrefill();
    void cancelGroups(StreamGroupQueue& group_queue);
    void evaluateWaitingGroupQueue(bool retry_capacity = true);
    void evaluateLoadingCacheGroupQueue(bool retry_capacity = true);
    bool loadingGroupReady() const;
    void advanceLoadingGroup(StreamGroup& group, bool retry_capacity = true);
    void moveGroupToNewStreams(StreamGroup& group);
    void moveGroupToAllocatingGroup(StreamGroup& group);
    void dispatchPreparedGroup(StreamGroup& group);

    std::optional<RtpLLMSchedulerCacheStallMetricsCollector> updateCacheExposedWait(bool pipeline = false);
    void    collectPrefillPipelineMetrics(RtpLLMSchedulerMetricsCollector& collector);
    void    notifyCacheLoadCompleted();
    void    notifyPrefillLoadCompleted(const std::weak_ptr<GenerateStream>& stream);
    void    notifyPrefillCapacityChanged();
    void    cancelExtraStreams() override;
    bool    hasExtraStreams() const override;
    int64_t extraOnflightStreams() const override;
    void    fillExtraMetrics(RtpLLMSchedulerMetricsCollector& collector) const override;
    void    appendExtraRunningTaskList(std::vector<EngineScheduleInfo::TaskInfo>& task_list) const override;
    bool    partitionChunkContinuations(bool has_waiting_prefill = false);

    struct CacheLoadWakeup {
        std::mutex     mutex;
        FIFOScheduler* owner = nullptr;
    };

    const bool                                        prefill_async_scheduling_;
    std::shared_ptr<CacheLoadWakeup>                  cache_load_wakeup_ = std::make_shared<CacheLoadWakeup>();
    std::atomic<bool>                                 scheduler_load_wakeup_requested_ = false;
    std::shared_ptr<const std::function<void()>>      prefill_capacity_subscription_;
    std::atomic<bool>                                 prefill_group_capacity_changed_{false};
    std::atomic<uint64_t>                             prefill_capacity_generation_{0};
    bool                                              prefill_group_waiting_for_capacity_ = false;
    StreamGroup                                       executing_prefill_streams_;
    size_t                                            executing_inited_kv_streams_ = 0;
    bool                                              prepared_prefill_reserved_   = false;
    std::mutex                                        prefill_queue_mutex_;
    std::condition_variable                           prefill_queue_changed_;
    std::deque<QueuedPrefillBatch>                    prefill_queue_;
    bool                                              prefill_serial_batch_           = false;
    bool                                              prefill_has_chunk_continuation_ = false;
    bool                                              prefill_executor_waiting_       = false;
    size_t                                            pipeline_inited_streams_        = 0;
    size_t                                            pipeline_streams_               = 0;
    std::mutex                                        prefill_load_mutex_;
    std::condition_variable                           prefill_load_changed_;
    std::vector<std::weak_ptr<GenerateStream>>        prefill_load_completions_;
    bool                                              prefill_load_capacity_changed_ = false;
    StreamGroup                                       prefill_load_jobs_;
    StreamGroup                                       prefill_kv_waiting_streams_;
    size_t                                            prefill_load_reserved_        = 0;
    size_t                                            prefill_load_reserved_tokens_ = 0;
    std::unordered_map<const GenerateStream*, size_t> prefill_load_token_charges_;
    std::weak_ptr<GenerateStream>                     prefill_load_bypassed_head_;
    bool                                              prefill_serial_load_pending_ = false;
    // Load Worker publishes under lock_ alongside the reservation count.
    std::unordered_set<GenerateStreamPtr> prefill_loading_cache_streams_;
    int64_t                               prefill_oldest_load_wait_enqueue_us_ = 0;

    // Explicit request groups (enqueueGroup). Each group is admitted as a whole
    // to an isolated execution boundary; a partially admitted group keeps its
    // residual members at the queue head.
    StreamGroupQueue waiting_group_queue_;
    StreamGroupQueue loading_cache_group_queue_;

    const size_t max_batch_kv_len_ = 0;
    // Soft per-forward prefill quota, excluding reused prefixes and pending
    // cache loads/waiters. CP padding is included. 0 disables it.
    const size_t max_batch_tokens_without_cache_ = 0;
    const size_t prefill_cp_size_                = 1;
    const size_t prefill_chunk_query_limit_;

    // Consumed (exchanged to 0) from the const fillExtraMetrics() reporting hook.
    mutable std::atomic<int64_t> pending_group_fallback_count_ = 0;
    AdmissionLane                active_admission_lane_        = AdmissionLane::NONE;
    bool                         prefer_group_next_            = false;

    std::optional<std::chrono::steady_clock::time_point> cache_exposed_wait_start_;

    // TODO @wangyin support different beams run togather
    std::list<GenerateStreamPtr> pending_decode_streams_;
};

}  // namespace rtp_llm
