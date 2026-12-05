#pragma once

#include <cstdint>
#include <initializer_list>
#include <list>
#include <memory>

#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"

namespace rtp_llm {

// Priority-aware scheduler extending FIFOScheduler.
//
// - Unset or out-of-range GenerateInput::priority (e.g. 0) is treated as default 50
//   inside PriorityScheduler while preserving raw priority=0 on GenerateStream for metrics.
// - Waiting streams are ordered by descending effective priority (1..100, FIFO on ties).
// - Resource-shortage preemption uses Cancel-style victim marking (ErrorCode::PRIORITY_PREEMPTED)
//   driven purely by real allocation failures with no cross-round scheduler state.
class PriorityScheduler: public FIFOScheduler {
public:
    PriorityScheduler(const RuntimeConfig&                   runtime_config,
                      const ModelConfig&                     model_config,
                      const PDSepConfig&                     pd_sep_config,
                      const ParallelismConfig&               parallelism_config,
                      const std::shared_ptr<KVCacheManager>& cache_manager,
                      const kmonitor::MetricsReporterPtr     metrics_reporter = nullptr,
                      int                                    max_score_len    = 1);

protected:
    const char* schedulerName() const override {
        return "PriorityScheduler";
    }

    void pushWaitingStream(const GenerateStreamPtr& stream) override;
    void updateRunningStreams(std::list<GenerateStreamPtr>& running_streams) override;
    bool shouldSkipWaitingAfterKvBlock(const GenerateStreamPtr& waiter,
                                       const GenerateStreamPtr& kv_blocked_waiter) const override;
    void onWaitingAdmissionBlocked(const GenerateStreamPtr& blocked_waiter, WaitingBlockReason reason) override;

private:
    static constexpr int32_t kMinQoSPriority     = 1;
    static constexpr int32_t kMaxQoSPriority     = 100;
    static constexpr int32_t kDefaultQoSPriority = 50;

    static int32_t effectivePriority(const GenerateStream& stream);
    static int32_t effectivePriority(const GenerateStreamPtr& stream);
    static bool    isPreemptibleCandidate(const GenerateStreamPtr& candidate,
                                          bool                     need_kv_blocks,
                                          bool                     require_sync_release);

    using StreamList = std::list<GenerateStreamPtr>;
    static GenerateStream* abortLowestPriorityVictim(std::initializer_list<const StreamList*> pools,
                                                      const GenerateStream&                    requester,
                                                      bool                                     need_kv_blocks,
                                                      bool                                     require_sync_release);
};

}  // namespace rtp_llm
