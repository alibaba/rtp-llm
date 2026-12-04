#include "rtp_llm/cpp/engine_base/schedulers/PriorityScheduler.h"

#include <algorithm>
#include <string>
#include <unordered_set>
#include <vector>

#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

namespace rtp_llm {

PriorityScheduler::PriorityScheduler(const RuntimeConfig&                   runtime_config,
                                     const ModelConfig&                     model_config,
                                     const PDSepConfig&                     pd_sep_config,
                                     const ParallelismConfig&               parallelism_config,
                                     const std::shared_ptr<KVCacheManager>& cache_manager,
                                     const kmonitor::MetricsReporterPtr     metrics_reporter,
                                     int                                    max_score_len):
    FIFOScheduler(
        runtime_config, model_config, pd_sep_config, parallelism_config, cache_manager, metrics_reporter, max_score_len) {}

int32_t PriorityScheduler::effectivePriority(const GenerateStream& stream) {
    const int32_t prio = stream.priority();
    return (prio >= kMinQoSPriority && prio <= kMaxQoSPriority) ? prio : kDefaultQoSPriority;
}

int32_t PriorityScheduler::effectivePriority(const GenerateStreamPtr& stream) {
    return stream != nullptr ? effectivePriority(*stream) : kDefaultQoSPriority;
}

bool PriorityScheduler::isPreemptibleCandidate(const GenerateStreamPtr& candidate,
                                               bool                     need_kv_blocks,
                                               bool                     require_sync_release) {
    if (!candidate || candidate->getStatus() != StreamState::RUNNING || candidate->hasError()
        || candidate->hasEvent(StreamEvents::GenerateDone) || candidate->isPPInflight()) {
        return false;
    }
    if (require_sync_release && candidate->hasPendingAsyncBookkeeping()) {
        return false;
    }
    return !need_kv_blocks || candidate->curBlocksNum() > 0;
}

void PriorityScheduler::pushWaitingStream(const GenerateStreamPtr& stream) {
    const int32_t prio = effectivePriority(stream);
    if (waiting_streams_.empty() || effectivePriority(waiting_streams_.back()) >= prio) {
        waiting_streams_.push_back(stream);
        return;
    }
    auto it = waiting_streams_.end();
    while (it != waiting_streams_.begin() && effectivePriority(*std::prev(it)) < prio) {
        --it;
    }
    waiting_streams_.insert(it, stream);
}

GenerateStream* PriorityScheduler::abortLowestPriorityVictim(std::initializer_list<const StreamList*> pools,
                                                             const GenerateStream&                    requester,
                                                             bool                                     need_kv_blocks,
                                                             bool                                     require_sync_release) {
    const int32_t                       requester_prio = effectivePriority(requester);
    std::unordered_set<GenerateStream*> skipped;
    for (;;) {
        GenerateStream* victim    = nullptr;
        int32_t         best_prio = requester_prio;
        for (auto* pool : pools) {
            for (const auto& candidate : *pool) {
                const auto prio = effectivePriority(candidate);
                if (prio >= requester_prio || prio > best_prio || skipped.count(candidate.get())
                    || !isPreemptibleCandidate(candidate, need_kv_blocks, require_sync_release)) {
                    continue;
                }
                victim    = candidate.get();
                best_prio = prio;
            }
        }
        if (!victim) {
            return nullptr;
        }

        const std::string msg = std::string(need_kv_blocks ? "KV cache" : "concurrency slot")
                                + " preempted by higher priority request " + std::to_string(requester.streamId());
        if (!victim->tryAbortRunning(ErrorCode::PRIORITY_PREEMPTED, msg)) {
            skipped.insert(victim);
            continue;
        }
        RTP_LLM_LOG_INFO("PriorityScheduler marked victim stream [%ld] (eff_prio=%d, raw_prio=%d, blocks=%zu) for "
                         "requester [%ld] (eff_prio=%d, raw_prio=%d, need_kv=%d, code=%d)",
                         victim->streamId(),
                         best_prio,
                         victim->priority(),
                         victim->curBlocksNum(),
                         requester.streamId(),
                         requester_prio,
                         requester.priority(),
                         static_cast<int>(need_kv_blocks),
                         static_cast<int>(ErrorCode::PRIORITY_PREEMPTED));
        return victim;
    }
}

void PriorityScheduler::updateRunningStreams(std::list<GenerateStreamPtr>& running_streams) {
    RTP_LLM_PROFILE_FUNCTION();

    if (running_streams.empty()) {
        return;
    }
    const auto first_prio = effectivePriority(running_streams.front());
    if (std::all_of(running_streams.begin(), running_streams.end(), [first_prio](const auto& stream) {
            return effectivePriority(stream) == first_prio;
        })) {
        FIFOSchedulerBase::updateRunningStreams(running_streams);
        return;
    }

    refreshAndReapTerminalStreams(running_streams);
    struct RunningEntry {
        StreamList::iterator it;
        int32_t              priority;
    };
    std::vector<RunningEntry> entries;
    entries.reserve(running_streams.size());
    for (auto it = running_streams.begin(); it != running_streams.end(); ++it) {
        entries.push_back({it, effectivePriority(*it)});
    }
    std::stable_sort(entries.begin(), entries.end(), [](const RunningEntry& lhs, const RunningEntry& rhs) {
        return lhs.priority > rhs.priority;
    });

    for (const auto& entry : entries) {
        const auto& stream = *entry.it;
        const auto  state  = stream->getStatus();
        if (state == StreamState::FINISHED) {
            // A higher-priority requester already committed this victim's release.
            running_streams.erase(entry.it);
            continue;
        }
        auto step = stream->tryAdvanceRunning();

        while (step.kv_shortage) {
            auto* victim = abortLowestPriorityVictim(
                {&running_streams}, *stream, /*need_kv_blocks=*/true, /*require_sync_release=*/true);
            if (!victim) {
                stream->reportError(ErrorCode::MALLOC_FAILED, "incrKVBlock failed: LACK MEM");
                step = {stream->moveToNext(), false};
                break;
            }
            // Release KV now. The strictly lower-priority victim unlinks on its own turn.
            victim->moveToNext();
            step = stream->tryAdvanceRunning();
        }

        if (step.state != state) {
            addStreamToNewState(stream, step.state);
            running_streams.erase(entry.it);
        }
    }
}

bool PriorityScheduler::shouldSkipWaitingAfterKvBlock(const GenerateStreamPtr& waiter,
                                                      const GenerateStreamPtr& kv_blocked_waiter) const {
    return kv_blocked_waiter != nullptr && effectivePriority(waiter) < effectivePriority(kv_blocked_waiter);
}

void PriorityScheduler::onWaitingAdmissionBlocked(const GenerateStreamPtr& blocked_waiter, WaitingBlockReason reason) {
    if (!blocked_waiter || reason == WaitingBlockReason::NONE || blocked_waiter->hasError()
        || blocked_waiter->getStatus() != StreamState::WAITING) {
        return;
    }
    if (abortLowestPriorityVictim({&running_streams_, &pending_decode_streams_},
                                  *blocked_waiter,
                                  /*need_kv_blocks=*/reason != WaitingBlockReason::CONCURRENCY_SLOT,
                                  /*require_sync_release=*/false)) {
        schedule_trigger_ = true;
    }
}

}  // namespace rtp_llm
