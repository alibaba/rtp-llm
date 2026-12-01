#include "aios/navi_sched/scheduler/ScheduleContext.h"
#include "aios/navi_sched/scheduler/ScheduleContextInternal.h"
#include "aios/navi_sched/common/NaviSchedPrefillCompletionScope.h"
#include "aios/navi_sched/resource/NonLinearPrefillModelR.h"
#include "autil/TimeUtility.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace navi_sched {
namespace {
bool unissued(NativePPRequestPhase phase)
{
    return phase == NativePPRequestPhase::NOT_REGISTERED ||
           phase == NativePPRequestPhase::QUERY_NOT_STARTED ||
           phase == NativePPRequestPhase::CACHE_UNKNOWN ||
           phase == NativePPRequestPhase::PREEMPTED || phase == NativePPRequestPhase::UNKNOWN;
}
void require(bool condition, const char *reason)
{
    if (!condition) throw std::invalid_argument(reason);
}
double duration(double value)
{
    require(std::isfinite(value) && value >= 0.0, "invalid_completion_duration");
    return value;
}
double preparationService(const NaviSchedCompletionForecastConfig &config,
                          int64_t readTokens, double precedingReadTokens)
{
    require(readTokens >= 0 && std::isfinite(precedingReadTokens) && precedingReadTokens >= 0.,
            "unknown_preparation_volume");
    return duration(config.preparationParameters[0] +
                    config.preparationParameters[1] * (readTokens / 4096.) +
                    config.preparationParameters[2] * (precedingReadTokens / 4096.));
}
} // namespace

NaviSchedCompletionForecastPreparation
NaviSchedScheduleContext::prepareUnifiedCompletionForecastInputs(
    const NaviSchedCompletionForecastConfig &config)
{
    NaviSchedCompletionForecastPreparation result;
    if (!config.enabled()) return result;
    require(config.valid(), "invalid_completion_configuration");
    const auto begin = autil::TimeUtility::monotonicTimeUs();
    // Admission may subsequently create a view. Freeze against storage indices
    // while all potential incoming requests still have their original identity.
    require(!_scheduleViewActive && !_resultPrepared, "completion_preparation_too_late");
    std::vector<size_t> indexes;
    for (size_t i=0;i<_requests.size();++i) indexes.push_back(i);
    for (size_t nodeIndex=0;nodeIndex<_scheduleNodes.size();++nodeIndex) {
        auto &node=_scheduleNodes[nodeIndex];
        if (node.getNativeStepTokenBudget() <= 0 || !node.usesUnifiedLatencyPrediction() ||
            node.getLatencyModelFingerprint() != config.modelFingerprint) continue;
        ++result.eligible;
        NaviSchedCompletionForecastPreparation::NodeAudit audit{
            nodeIndex,node._agentStartTimeUs,
            node._workload.nativePPState ? node._workload.nativePPState->observationId : 0,
            0,0,{}};
        try {
            require(_prepared && !indexes.empty() && node.hasValidLatencyModel(),
                    "completion_model_not_ready");
            require(node._agentStartTimeUs > 0 && node._prefillExecutionPolicy &&
                    node._workload.nativePPState && node._workload.valid(),
                    "missing_native_workload");
            require(!node._unifiedCompletionForecast,"completion_already_installed");
            const auto &native=*node._workload.nativePPState;
            const auto &policy=*node._prefillExecutionPolicy;
            require(native.valid(),"invalid_native_snapshot");
            audit.observedRequests=native.requests.size();
            const double ageMs=node.getNativePrefillObservationAgeUs() / 1000.0;
            std::unordered_map<uint64_t,const MasterBatchReservation::UnfinishedRequest *> metadata;
            for (const auto &entry:node._nativePrefillReservations)
                require(metadata.emplace(entry.request.requestId,&entry).second,
                        "duplicate_reserved_request");
            std::unordered_map<uint64_t,const NaviSchedKVPreparation *> loads;
            for (const auto &q:node._workload.executionLoadRequests)
                require(loads.emplace(q.requestId,&q).second,"duplicate_execution_request");
            std::unordered_map<uint64_t,const NaviSchedNativeCacheQuery *> queries;
            for (const auto &q:node._workload.nativeCacheQueries)
                require(queries.emplace(q.requestId,&q).second,"duplicate_cache_query");
            std::unordered_set<uint64_t> nativeReady;
            for (const auto &q:native.requests) {
                const auto at=queries.find(q.requestId);
                if (q.queue==NativePPQueue::RUNNING ||
                    (q.phase==NativePPRequestPhase::KV_LOADING && at!=queries.end() &&
                     at->second->receiveState==NativeCacheReceiveState::RECEIVED &&
                     at->second->loadState!=NativeCacheLoadState::FAILED))
                    nativeReady.insert(q.requestId);
            }
            std::unordered_map<uint64_t,const MasterKVPreparationForecasts::Estimate *> estimates;
            double precedingRead=0.;
            for (const auto &estimate:node._kvPreparationEstimates) {
                require(estimates.emplace(estimate.requestId,&estimate).second,
                        "duplicate_preparation_estimate");
                if (nativeReady.count(estimate.requestId)) continue;
                require(bool(estimate.startWorkload),"unknown_preceding_read_volume");
                precedingRead+=estimate.startWorkload->readTokens;
            }
            duration(precedingRead);
            const auto querySize=[&](const NaviSchedNativePPRequest &q) {
                if (!TPUPrefillExecutionPolicy::hasAsyncLookupOpportunity(q.promptTokens,policy) &&
                    q.phase != NativePPRequestPhase::QUERY_PENDING) return int64_t(0);
                int64_t prompt=q.promptTokens;
                if (q.queue==NativePPQueue::PREPARED) {
                    const auto m=metadata.find(q.requestId);
                    require(m!=metadata.end() && m->second->request.totalTokenCount>0 &&
                            m->second->request.totalTokenCount<=prompt,"unknown_normalized_query_prompt");
                    prompt=m->second->request.totalTokenCount;
                }
                const auto at=queries.find(q.requestId);
                int64_t local=at==queries.end() ? -1 : at->second->localPrefixTokenCount;
                bool estimated=false;
                if (local < 0) {
                    const auto load=loads.find(q.requestId);
                    const auto estimate=estimates.find(q.requestId);
                    if (load!=loads.end() && estimate!=estimates.end() &&
                        load->second->state==NativeKVExecutionState::PREPARING &&
                        load->second->loadGeneration==estimate->second->generation &&
                        estimate->second->startWorkload)
                        local=load->second->contextTokens-
                              estimate->second->startWorkload->readTokens;
                    estimated=local>=0;
                }
                if (local<0) {
                    // A causal estimate, not an observed Native query argument.
                    // Preserve the physical HBM/total-cache distinction.
                    const auto m=metadata.find(q.requestId);
                    if (m!=metadata.end()) {
                        const auto &r=m->second->request;
                        if (r.totalTokenCount==prompt && r.predictedExternalReadTokens>=0 &&
                            r.predictedCacheHitTokenCount>=r.predictedExternalReadTokens &&
                            r.predictedCacheHitTokenCount<=prompt) {
                            local=r.predictedCacheHitTokenCount-r.predictedExternalReadTokens;
                            estimated=true;
                        }
                    }
                }
                require(local>=0 && local<=prompt &&
                        policy.asyncKVLookupHashBlockSize>0,"unknown_physical_query_prefix");
                if (estimated) ++audit.estimatedQueryPrefixes;
                return prompt / policy.asyncKVLookupHashBlockSize -
                       local / policy.asyncKVLookupHashBlockSize;
            };
            TPUPrefillPP4ObservationPredictions predictions;
            std::array<double,5> queryParameters;
            std::copy(config.queryParameters.begin(),config.queryParameters.end(),queryParameters.begin());
            predictions.queryServiceParameters=queryParameters;
            // The output is already decided. Current time is only its earliest
            // dispatch; the forecaster still enforces Native FIFO capacity.
            if (native.pendingDecision)
                predictions.pendingDispatchAfterObservationMs=ageMs;
            std::vector<const NaviSchedNativePPRequest *> pending;
            std::unordered_map<uint64_t,int64_t> blocks;
            for (const auto &q:native.requests) {
                if (unissued(q.phase) || q.phase==NativePPRequestPhase::QUERY_PENDING)
                    blocks.emplace(q.requestId,querySize(q));
                if (q.phase==NativePPRequestPhase::QUERY_PENDING) {
                    require(q.queryAgeUs>=0,"missing_query_age");
                    const auto at=queries.find(q.requestId);
                    require(at==queries.end() || at->second->futureState!=NativeCacheQueryFutureState::FAILED,
                            "failed_query_future");
                    if (at==queries.end() || at->second->futureState!=NativeCacheQueryFutureState::READY)
                        pending.push_back(&q);
                }
            }
            audit.pendingQueries=pending.size();
            for (const auto &q:native.requests) {
                auto &p=predictions.requests[q.requestId];
                const auto load=loads.find(q.requestId);
                const auto reserved=metadata.find(q.requestId);
                if (q.cacheHitTokens>=0) p.cacheHitTokens=q.cacheHitTokens;
                else if (load!=loads.end()) p.cacheHitTokens=load->second->contextTokens;
                else if (reserved!=metadata.end())
                    p.cacheHitTokens=reserved->second->request.predictedCacheHitTokenCount;
                p.readyAfterObservationMs=ageMs;
                // No lookup order is observed before the first poll. Keep work
                // already admitted to compute in FIFO order instead of reordering
                // it by small differences between predicted lookup durations.
                const bool computeReadyWithoutLoad = load!=loads.end() &&
                    load->second->state!=NativeKVExecutionState::PREPARING &&
                    load->second->state!=NativeKVExecutionState::FAILED &&
                    load->second->loadGeneration==0 &&
                    load->second->preparationElapsedMs<0.;
                p.needsFirstQuery=unissued(q.phase) && blocks.at(q.requestId)>0 &&
                                  !computeReadyWithoutLoad;
                if (unissued(q.phase) || q.phase==NativePPRequestPhase::QUERY_PENDING)
                    p.queryBlockCount=blocks.at(q.requestId);
                if (q.phase==NativePPRequestPhase::QUERY_PENDING) {
                    double count=0.,sumBlocks=0.,sumAge=0.;
                    for (const auto *other:pending) if (other->requestId!=q.requestId) {
                        ++count;sumBlocks+=blocks.at(other->requestId);
                        sumAge+=other->queryAgeUs/1000.;
                    }
                    const auto at=queries.find(q.requestId);
                    const double service=duration(queryParameters[0]+
                        queryParameters[1]*std::log1p(double(blocks.at(q.requestId)))+
                        queryParameters[2]*count+queryParameters[3]*std::log1p(sumBlocks)+
                        queryParameters[4]*std::log1p(sumAge));
                    p.queryReadyAfterObservationMs=
                        at!=queries.end() && at->second->futureState==NativeCacheQueryFutureState::READY
                            ? 0. : std::max(0.,service-q.queryAgeUs/1000.);
                    if (load==loads.end() || load->second->state!=NativeKVExecutionState::PREPARING)
                        p.readyAfterObservationMs=p.queryReadyAfterObservationMs;
                }
                if (load!=loads.end() && load->second->state==NativeKVExecutionState::PREPARING &&
                    !nativeReady.count(q.requestId)) {
                    const auto at=estimates.find(q.requestId);
                    require(at!=estimates.end() && at->second->generation==load->second->loadGeneration &&
                            at->second->startWorkload,"missing_frozen_preparation_identity");
                    const auto &e=*at->second;
                    require(node._kvPreparationSnapshotMonoUs>0 && e.receivedMonoUs>0 &&
                            e.receivedMonoUs<=node._kvPreparationSnapshotMonoUs,"invalid_preparation_clock");
                    const auto &start=*e.startWorkload;
                    const double post=preparationService(config,start.readTokens,start.precedingReadTokens);
                    if (e.totalMs) {
                        const double elapsed=duration(e.observedPreparationMs+
                            (node._kvPreparationSnapshotMonoUs-e.receivedMonoUs)/1000.);
                        p.readyAfterObservationMs=ageMs+std::max(0.,duration(*e.totalMs)-elapsed);
                    } else if (q.queryAgeUs>=0) {
                        p.readyAfterObservationMs=std::max(0.,post-q.queryAgeUs/1000.);
                    } else require(*p.needsFirstQuery,"unknown_preparation_remaining_time");
                    if (*p.needsFirstQuery)
                        p.queryPreparationAfterObservation.emplace(0.,post);
                }
            }
            std::vector<NativePrefillStepRequest> scope;
            std::unordered_set<uint64_t> reported;
            for (const auto &q:node._workload.executionLoadRequests) {
                reported.insert(q.requestId);
                if (q.state==NativeKVExecutionState::FAILED || q.computeTokens==0) continue;
                require(q.contextTokens<=std::numeric_limits<int64_t>::max()-q.computeTokens,
                        "execution_prompt_overflow");
                const auto m=metadata.find(q.requestId);
                const auto checkpoint=m==metadata.end() ? 0 : m->second->request.predictedSharedPrefixBoundary;
                require(checkpoint>=0,"unknown_execution_checkpoint");
                scope.push_back({q.requestId,{q.contextTokens+q.computeTokens,q.contextTokens,checkpoint},
                                 q.state==NativeKVExecutionState::EXECUTING,true});
            }
            for (const auto &entry:node._nativePrefillReservations) {
                const auto &r=entry.request;
                if (reported.count(r.requestId) || entry.state!=MasterBatchReservation::RequestState::WAITING)
                    continue;
                require(r.totalTokenCount>0 && r.predictedCacheHitTokenCount>=0 &&
                        r.predictedCacheHitTokenCount<=r.totalTokenCount && r.predictedSharedPrefixBoundary>=0,
                        "unknown_unreported_cache_input");
                const int64_t context=std::min(r.totalTokenCount-1,r.predictedCacheHitTokenCount);
                auto &p=predictions.requests[r.requestId];
                p.cacheHitTokens=r.predictedCacheHitTokenCount;
                p.readyAfterObservationMs=ageMs;
                bool needs=false;
                if (TPUPrefillExecutionPolicy::hasAsyncLookupOpportunity(r.totalTokenCount,policy)) {
                    require(r.predictedExternalReadTokens>=0 && r.predictedExternalReadTokens<=r.predictedCacheHitTokenCount,
                            "unknown_unreported_physical_prefix");
                    const auto local=r.predictedCacheHitTokenCount-r.predictedExternalReadTokens;
                    p.queryBlockCount=r.totalTokenCount/policy.asyncKVLookupHashBlockSize-
                                      local/policy.asyncKVLookupHashBlockSize;
                    needs=*p.queryBlockCount>0;
                } else p.queryBlockCount=0;
                p.needsFirstQuery=needs;
                if (needs && r.executionLoadIncluded==std::optional<bool>(false))
                    p.queryPreparationAfterObservation.emplace(ageMs,
                        preparationService(config,r.predictedExternalReadTokens,precedingRead));
                scope.push_back({r.requestId,{r.totalTokenCount,context,r.predictedSharedPrefixBoundary},false,false});
            }
            auto observation=node.prepareNativePrefillObservation(std::move(predictions));
            const auto cache=getExecutionCacheInputs(nodeIndex);
            const auto capture=std::atomic_load(&node._executionCacheInputs);
            require(cache && cache->size()==_requests.size() && capture &&
                    capture->observation.readyOnlyHbmBlockCounts &&
                    capture->observation.readyOnlyHbmBlockCounts->size()==cache->size(),
                    "missing_incoming_physical_cache_snapshot");
            NaviSchedLatencyPrediction legacy;
            const double legacyLatency=estimateBatchExecutionLatencyMs(nodeIndex,indexes,&legacy);
            require(std::isfinite(legacyLatency) && legacy.recomputable,"invalid_reference_queue_prediction");
            const double initialQueue=std::max(0.,legacyLatency-node.predictFrozenLatency(legacy.floorFeatures));
            std::vector<TPUPrefillPP4Request> incoming;
            for (size_t i=0;i<_requests.size();++i) {
                const auto &r=_requests[i].request;const auto &known=(*cache)[i];
                const auto hbm=(*capture->observation.readyOnlyHbmBlockCounts)[i];
                require(r.blockSize>0 && hbm>=0 && hbm<=known.promptTokens/r.blockSize &&
                        known.promptTokens>0 && known.computedTokens>=0 &&
                        known.computedTokens<=known.promptTokens && known.externalReadTokens>=0,
                        "invalid_incoming_cache_boundary");
                require(r.nativePrefillSlotRelease!=NativePPPrefillSlotRelease::UNKNOWN &&
                        validNativePrefillSlotRelease(r.nativePrefillSlotRelease),"unknown_incoming_completion_condition");
                TPUPrefillPP4Request value;
                value.requestId=r.requestId;value.contextTokens=std::min(known.promptTokens-1,known.computedTokens);
                value.remainingTokens=known.promptTokens-value.contextTokens;
                value.sharedPrefixBoundary=known.sharedPrefixBoundary;value.owned=true;
                value.releaseSlotAfterPrefill=r.nativePrefillSlotRelease==NativePPPrefillSlotRelease::AFTER_PREFILL_RESULT;
                value.readyTimeMs=observation.state.nowMs;
                value.queryBlockCount=TPUPrefillExecutionPolicy::hasAsyncLookupOpportunity(known.promptTokens,policy)
                    ? known.promptTokens/policy.asyncKVLookupHashBlockSize-
                      (hbm*r.blockSize)/policy.asyncKVLookupHashBlockSize : 0;
                value.needsFirstQuery=*value.queryBlockCount>0 && known.externalReadTokens>0;
                if (known.externalReadTokens>0) {
                    require(value.needsFirstQuery,"external_read_without_native_query");
                    const double post=preparationService(config,known.externalReadTokens,precedingRead);
                    value.queryPreparation.emplace(observation.state.nowMs,post);
                    if (node._kvPreparationModel) {
                        const auto bound=node._kvPreparationModel->predict({1.,known.externalReadTokens/4096.,
                                                                           precedingRead/4096.,initialQueue/1000.});
                        if (bound) value.readyTimeMs+=*bound;
                    }
                }
                incoming.push_back(std::move(value));
            }
            std::sort(incoming.begin(),incoming.end(),[](const auto &a,const auto &b){return a.requestId<b.requestId;});
            TPUPrefillPP4Timing::Parameters clock;
            std::copy(config.timingParameters.begin(),config.timingParameters.end(),clock.begin());
            NaviSchedUnifiedCompletionForecastInputs frozen(
                _scheduleTimeUs,node._agentStartTimeUs,native.observationId,
                std::move(observation),std::move(scope),std::move(incoming),clock,initialQueue);
            // A partial report must not turn a cache-query failure into a failed
            // client request. Qualify this node's complete reference before use.
            require(setUnifiedCompletionForecastInputs(nodeIndex,frozen),"completion_identity_rejected");
            try {
                auto features=node._workloadFeatures;
                prepareUnifiedCompletionFeatures(nodeIndex,indexes,nullptr,0,features);
            } catch (...) { node._unifiedCompletionForecast.reset();throw; }
            ++result.installed;
            result.estimatedQueryPrefixes+=audit.estimatedQueryPrefixes;
            audit.reason="installed";
        } catch (const std::exception &error) {
            ++result.unavailable;audit.reason=error.what();
        }
        result.nodes.push_back(std::move(audit));
    }
    result.elapsedUs=autil::TimeUtility::monotonicTimeUs()-begin;
    return result;
}
} // namespace navi_sched
