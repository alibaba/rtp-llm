#pragma once

#include <cstdint>
#include <limits>
#include <list>
#include <memory>
#include <string>
#include <unordered_set>

#include "kmonitor/client/MetricsReporter.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/engine_base/schedulers/EngineScheduleInfo.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOSchedulerBase.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"

namespace rtp_llm {

class PDFusionRatioScheduler: public FIFOSchedulerBase {
public:
    explicit PDFusionRatioScheduler(const RuntimeConfig&                   runtime_config,
                                    const ModelConfig&                     model_config,
                                    const PDSepConfig&                     pd_sep_config,
                                    const ParallelismConfig&               parallelism_config,
                                    const std::shared_ptr<KVCacheManager>& cache_manager,
                                    const kmonitor::MetricsReporterPtr     metrics_reporter = nullptr,
                                    const int                              max_score_len    = 1);

    ~PDFusionRatioScheduler() override;

    absl::StatusOr<ScheduleOutput> schedule() override;

    // for test
    using FIFOSchedulerBase::runningStreamsSize;
    using FIFOSchedulerBase::waitingStreamsSize;
    int64_t pendingDecodeStreamsSize();
    int64_t decodeSincePrefillForTest();
    int64_t effectivePrefillChunkSizeForTest() const {
        return effectivePrefillChunkSize();
    }
    int64_t effectiveDecodePrefillStepForTest() const {
        return effectiveDecodePrefillStep();
    }

private:
    enum class RoundType {
        PREFILL,
        DECODE
    };

    const char* schedulerName() const override {
        return "PDFusionRatioScheduler";
    }
    int64_t   effectivePrefillChunkSize() const override;
    int64_t   effectiveDecodePrefillStep() const;
    bool      evaluateRunningMemory(const std::list<GenerateStreamPtr>& streams,
                                    const GenerateStreamPtr&            new_stream) override;
    bool      waitPredicate() override;
    void      cancelExtraStreams() override;
    int64_t   extraOnflightStreams() const override;
    size_t    extraInitedKVCacheStreams() const override;
    void      fillExtraMetrics(RtpLLMSchedulerMetricsCollector& collector) const override;
    void      appendExtraRunningTaskList(std::vector<EngineScheduleInfo::TaskInfo>& task_list) const override;
    bool      classifyActivePrefillBatch();
    bool      promotePendingDecodeStreams();
    RoundType chooseRound();
    bool      tryAdmitKVForPrefill(const GenerateStreamPtr& new_stream);
    // force_single_prefill admits at most one waiting candidate per prefill
    // round; this keeps the single slot reachable by the block-holding
    // candidates instead of a retry-failing fresh one.
    void      prioritizeBlockHoldingWaitingStreams();

    struct AdmissionPeakState;
    void buildAdmissionPeakState();
    bool tryAddToWeightedAdmissionPeakState(const GenerateStreamPtr& new_stream);
    bool tryAddToAdmissionPeakState(const GenerateStreamPtr& new_stream,
                                    int64_t                  initial_capacity,
                                    int64_t                  lifecycle_capacity);

private:
    // new_streams_ keeps the admitted prefill cohort across chunks. The flag marks that the cohort
    // returned by the previous schedule round must be classified before it can be scheduled again.
    bool                                         has_unclassified_prefill_batch_ = false;
    std::unordered_set<const GenerateStream*>    last_dispatched_prefill_streams_;
    std::list<GenerateStreamPtr>                 pending_decode_streams_;
    // Per-prefill-round scratch state, guarded by the scheduler lock.
    std::unique_ptr<AdmissionPeakState> admission_peak_state_;
    int64_t                             max_context_batch_size_      = 1;
    int64_t                             decode_prefill_step_         = 1;
    bool                                adaptive_prefill_chunk_size_ = true;
    int64_t                             decode_since_prefill_        = 0;
    int64_t                             prefill_since_decode_        = 0;
    // Only the explicit force_single_prefill flag gates this scheduler. The
    // FIFO path additionally gates on prefill-CP's cp_force_single_prefill
    // (default true), but main's PDFusion path had no such gate; inheriting
    // it through FIFOSchedulerBase would silently change PDFUSION+prefill-CP
    // batching, so the CP component is intentionally left out here.
    bool                                explicit_force_single_prefill_ = false;
    int64_t                             cached_key_version_            = std::numeric_limits<int64_t>::min();
    std::unordered_set<CacheKeyType>    cached_keys_set_;
};

}  // namespace rtp_llm
