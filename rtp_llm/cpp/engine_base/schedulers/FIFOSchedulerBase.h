#pragma once

#include <atomic>
#include <condition_variable>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "kmonitor/client/MetricsReporter.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/engine_base/schedulers/EngineScheduleInfo.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerBase.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"

namespace rtp_llm {

int64_t computeChunkGrant(int64_t budget, int64_t rows, int64_t remaining, int64_t block_size);

class FIFOSchedulerBase: public SchedulerBase {
public:
    explicit FIFOSchedulerBase(const RuntimeConfig&                   runtime_config,
                               const ModelConfig&                     model_config,
                               const PDSepConfig&                     pd_sep_config,
                               const ParallelismConfig&               parallelism_config,
                               const std::shared_ptr<KVCacheManager>& cache_manager,
                               const kmonitor::MetricsReporterPtr     metrics_reporter = nullptr);

    ~FIFOSchedulerBase() override = default;

    absl::Status enqueue(const GenerateStreamPtr& stream) override;
    // Default group enqueue: validates each stream and admits the valid ones as
    // ordinary individual streams (no co-scheduling). FIFOScheduler overrides this
    // with real group-queue semantics.
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
                 enqueueGroup(const std::vector<GenerateStreamPtr>& streams) override;
    absl::Status requestStop() override;
    absl::Status stop() override;
    bool         empty() override;
    int64_t      lastScheduleTime() override;
    int64_t      onflightStreams() override;

    std::vector<EngineScheduleInfo::TaskInfo> waitingTaskList() override;
    std::vector<EngineScheduleInfo::TaskInfo> runningTaskList() override;

    void reportMetrics();

    // for test
    int64_t waitingStreamsSize();
    int64_t runningStreamsSize();

protected:
    virtual const char* schedulerName() const                                            = 0;
    virtual bool        evaluateRunningMemory(const std::list<GenerateStreamPtr>& streams,
                                              const GenerateStreamPtr&            new_stream) = 0;
    virtual bool        waitPredicate()                                                  = 0;
    virtual void        onRunningStream(const GenerateStreamPtr& stream) {}
    virtual void        cancelExtraStreams() {}
    virtual int64_t extraOnflightStreams() const {
        return 0;
    }
    virtual size_t extraInitedKVCacheStreams() const {
        return 0;
    }
    virtual void fillExtraMetrics(RtpLLMSchedulerMetricsCollector& collector) const {}
    virtual void appendExtraRunningTaskList(std::vector<EngineScheduleInfo::TaskInfo>& task_list) const {}
    virtual int64_t effectivePrefillChunkSize() const {
        return prefill_chunk_size_;
    }

    bool   checkInputLength(const GenerateStreamPtr& stream);
    absl::Status checkChunkedPrefillRequest(const GenerateStreamPtr& stream);
    std::list<GenerateStreamPtr> selectPrefillPrefix(std::list<GenerateStreamPtr>& active_streams);
    virtual void cancelStreams(std::list<GenerateStreamPtr>& streams);
    virtual bool refreshAndReapTerminalStreams(std::list<GenerateStreamPtr>& streams);
    size_t                              evaluateAndUpdateStreams(std::list<GenerateStreamPtr>&              streams,
                                                                 const std::unordered_set<GenerateStream*>* admitted_streams = nullptr);
    std::unordered_set<GenerateStream*> evaluateWaitingStreams(std::list<GenerateStreamPtr>& waiting_streams,
                                                               bool include_running_mode = true);
    virtual void   addStreamToNewState(const GenerateStreamPtr& stream, StreamState new_state);
    size_t countInitedKVCacheStreams() const;
    void   appendTaskInfos(std::vector<EngineScheduleInfo::TaskInfo>& task_list,
                           const std::list<GenerateStreamPtr>&         streams) const;

protected:
    PDSepConfig                     pd_sep_config_;
    std::list<GenerateStreamPtr>    waiting_streams_;
    std::list<GenerateStreamPtr>    loading_cache_streams_;
    std::list<GenerateStreamPtr>    running_streams_;
    std::list<GenerateStreamPtr>    new_streams_;
    std::shared_ptr<KVCacheManager> cache_manager_;
    std::atomic<int64_t>            last_schedule_time_      = autil::TimeUtility::currentTimeInMilliSeconds();
    size_t                          max_seq_len_             = 0;
    size_t                          max_batch_tokens_size_   = 0;
    size_t                          max_generate_batch_size_ = 1;
    // Force at most one stream per prefill round. The CP conservative prefill
    // path and the --force_single_prefill option use it to pin the prefill
    // batch-total M to the admitted request's own length.
    bool                            force_single_prefill_    = false;
    size_t                          max_inited_kv_cache_streams_ = 0;
    int64_t                         prefill_chunk_size_      = 0;
    bool                            need_fill_fake_stream_   = false;
    std::atomic<bool>               stop_                    = false;
    bool                            schedule_trigger_        = false;
    std::mutex                      lock_;
    std::condition_variable         cond_;
    kmonitor::MetricsReporterPtr    metrics_reporter_ = nullptr;
    int64_t                         last_admitted_context_batch_size_ = 0;
    int64_t                         last_admitted_context_token_size_ = 0;
    int64_t                         last_waiting_oldest_age_us_       = 0;

    std::vector<EngineScheduleInfo::TaskInfo> waiting_task_list_;
    std::vector<EngineScheduleInfo::TaskInfo> running_task_list_;

private:
    int64_t computeMaterializedChunkGrant(const GenerateStreamPtr& stream,
                                          int64_t                  budget,
                                          int64_t                  rows,
                                          int64_t                  reuse,
                                          int64_t                  remaining,
                                          int64_t                  block_size,
                                          bool                     allow_exceed_budget) const;
};

}  // namespace rtp_llm
