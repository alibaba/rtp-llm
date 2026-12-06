#pragma once

#include <atomic>
#include <cstddef>
#include <list>
#include <set>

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

    absl::Status enqueue(const GenerateStreamPtr& stream) override;

    // Group-aware enqueue: streams enter the dedicated group queues and are
    // co-scheduled at an isolated execution boundary. Falls back to individual
    // FIFO admission when the group exceeds scheduler-wide limits.
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
    enqueueGroup(const std::vector<GenerateStreamPtr>& streams) override;

    absl::StatusOr<ScheduleOutput> schedule() override;
    void                           reportDpStepActivity(bool has_local_real_work, bool any_dp_active) override;

public:
    // for test. Group-aware shadow of the FIFOSchedulerBase helper so that
    // streams parked in the group queues stay observable.
    int64_t waitingStreamsSize();
    using FIFOSchedulerBase::runningStreamsSize;
    std::vector<EngineScheduleInfo::TaskInfo> waitingTaskList() override;

private:
    using StreamGroup      = std::list<GenerateStreamPtr>;
    using StreamGroupQueue = std::list<StreamGroup>;
    using CaptureSet       = std::set<GenerateStreamPtr>;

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
    bool evaluateRunningBatch(const ScheduleRuntime& schedule_runtime, const GenerateStreamPtr& new_stream) const;
    // Overload for group-queue admission: the admitted streams are tracked as a list
    // because ScheduleRuntime is not built in the group-queue path.
    bool   evaluateRunningBatch(const std::list<GenerateStreamPtr>& streams, const GenerateStreamPtr& new_stream) const;
    bool   fitsPrefillTokenLimits(size_t                   admitted_stream_count,
                                  size_t                   admitted_tokens,
                                  size_t                   admitted_tokens_without_cache,
                                  size_t                   admitted_max_seq_len,
                                  size_t                   admitted_sequence_count,
                                  const GenerateStreamPtr& candidate) const;
    size_t prefillTokenCostWithoutCache(const GenerateStreamPtr& stream) const;
    size_t prefillSeqLenWithCache(const GenerateStreamPtr& stream) const;
    size_t prefillTokenCostWithCache(const GenerateStreamPtr& stream) const;
    // Group-aware shadow of FIFOSchedulerBase::countInitedKVCacheStreams(): streams parked
    // in the group queues also hold inited KV blocks and must count against the limit.
    size_t countInitedKVCacheStreams() const;
    size_t groupQueueStreamsSize(const StreamGroupQueue& group_queue) const;
    void   accountBatchMetrics(const GenerateStreamPtr& new_stream);
    bool   waitPredicate() override;
    bool   shouldSkipDpFakeIdleWait() const;
    void   recordScheduleEmptyState(bool has_scheduled_work);
    void   onRunningStream(const GenerateStreamPtr& stream) override;
    // FIFO-specific replacement for FIFOSchedulerBase::evaluateWaitingStreams(): admission and
    // state transition happen in a single pass so that per-round token budgets only account for
    // streams that really advanced, and errored streams behind a saturated budget are still
    // finalized. FIFOSchedulerBase::evaluateWaitingStreams() is left untouched for the other
    // FIFOSchedulerBase subclasses.
    void admitWaitingStreams(std::list<GenerateStreamPtr>&       waiting_streams,
                             const std::list<GenerateStreamPtr>& already_admitted_streams);

    void retireQueuedCaptures();
    void cancelGroups(StreamGroupQueue& group_queue);
    void evaluateWaitingGroupQueue();
    void evaluateLoadingCacheGroupQueue();
    bool loadingGroupReady() const;
    void updateCacheExposedWait();
    void advanceLoadingGroup(StreamGroup& group);
    void moveGroupToNewStreams(StreamGroup& group);
    void moveGroupToAllocatingGroup(StreamGroup& group);
    void dispatchPreparedGroup(StreamGroup& group);

    void    cancelExtraStreams() override;
    int64_t extraOnflightStreams() const override;
    void    fillExtraMetrics(RtpLLMSchedulerMetricsCollector& collector) const override;
    void    appendExtraRunningTaskList(std::vector<EngineScheduleInfo::TaskInfo>& task_list) const override;
    bool    partitionChunkContinuations();

    // Explicit request groups (enqueueGroup). Each group is admitted as a whole
    // to an isolated execution boundary; a partially admitted group keeps its
    // residual members at the queue head.
    StreamGroupQueue waiting_group_queue_;
    StreamGroupQueue loading_cache_group_queue_;

    // Protected by lock_; includes prepared group members until their group is actually dispatched.
    CaptureSet queued_captures_;

    const size_t max_batch_kv_len_ = 0;
    // Context-parallel prefill can opt into single-request admission until
    // the model-side path supports per-request layouts.
    const bool cp_force_single_prefill_ = false;
    // Soft per-forward prefill quota, excluding reused prefixes and pending
    // cache loads/waiters. CP padding is included. 0 disables it.
    const size_t max_batch_tokens_without_cache_ = 0;
    const size_t prefill_cp_size_                = 1;

    // Consumed (exchanged to 0) from the const fillExtraMetrics() reporting hook.
    mutable std::atomic<int64_t> pending_group_fallback_count_   = 0;
    AdmissionLane                active_admission_lane_          = AdmissionLane::NONE;
    bool                         prefer_group_next_              = false;
    static constexpr uint32_t    kDpIdleHysteresisSteps          = 8;
    static constexpr uint32_t    kDpPeerActiveMaxFakeSteps       = 32;
    bool                         dp_peer_active_                 = false;
    uint32_t                     dp_consecutive_idle_steps_      = kDpIdleHysteresisSteps;
    uint32_t                     dp_consecutive_peer_fake_steps_ = 0;

    // TODO @wangyin support different beams run togather
    std::list<GenerateStreamPtr> pending_decode_streams_;
};

}  // namespace rtp_llm
