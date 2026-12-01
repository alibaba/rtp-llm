#pragma once

#include "aios/navi_sched/common/NaviSchedScheduleData.h"
#include "aios/navi_sched/common/TPUPrefillExecutionPolicy.h"
#include "aios/navi_sched/common/TPUPrefillPP4Observation.h"
#include "aios/navi_sched/scheduler/CompletionForecastConfig.h"
#include "aios/navi_sched/data/LatencyModelGlobalData.h"
#include "aios/navi_sched/data/MasterDispatchHandle.h"
#include "aios/navi_sched/data/NaviSchedLatencySample.h"
#include "aios/navi_sched/resource/LatencyResidualModel.h"
#include "aios/navi_sched/resource/MasterBatchReservation.h"
#include "aios/navi_sched/resource/MasterKVPreparationForecasts.h"
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace navi_sched {

class MasterResponseToClientData;
class MasterScheduleRequestData;
class MasterScheduleResultKernel;
class MasterStateR;
class MasterLatencyModelR;
class CostSchedulerGraphState;

// Continuous optimization coordinates only. Exact batch prediction still uses
// TPUPrefillExecutionPolicy and integer geometry at the selected assignment.
struct NaviSchedGeometryOptimizationInput {
    double linearCost = 0.0;
    double sharedTokens = 0.0;
    double fixedChunkCount = 0.0;
    double fixedAttentionPairs = 0.0;
    bool shared = false;
    bool cacheHit = false;
    double externalReadTokens = 0.0;
};
class CostSchedulerPrepareKernel;
class CostSchedulerKernel;
class CostSchedulerColdStartStrategy;
class NaviSchedNode;
class SchedulerBaseKernel;
struct NaviSchedLatencyModel;
struct NaviSchedPeerCacheSuffixLookup;
struct NaviSchedExternalCacheReadyBlocks;

// Optimization coordinates for one shared Native reference schedule. This is
// never an engine dispatch plan; final integer assignments are simulated again.
struct NaviSchedNativeContinuousSpan {
    size_t requestIndex = std::numeric_limits<size_t>::max();
    double linearCostMs = 0.0;
    double contextKTokens = 0.0;
};
struct NaviSchedNativeContinuousSlot {
    double fixedCostMs = 0.0;
    double sharedStepCostMs = 0.0;
    bool fixed = false;
    bool hasFixedRequest = false;
    std::vector<NaviSchedNativeContinuousSpan> spans;
};
struct NaviSchedNativeContinuousInput {
    TPUPrefillPP4State state;
    std::vector<TPUPrefillPipelineSlot> slots;
    std::vector<NaviSchedNativeContinuousSlot> costs;
    TPUPrefillPP4Timing::Parameters parameters{};
    int64_t targetOrdinal = -1;
    double referenceTotalMs = 0.0;
    double zeroReadyMs = 0.0;
    double fixedLatencyMs = 0.0;
};
// Frozen for one node and scheduling round after cache preparation. The caller
// supplies query/preparation predictions explicitly; this is not a wire payload.
struct NaviSchedUnifiedCompletionForecastInputs {
    NaviSchedUnifiedCompletionForecastInputs(
        int64_t scheduleTime, int64_t agentSession, uint64_t observationId,
        TPUPrefillPP4ObservationInput prepared,
        std::vector<NativePrefillStepRequest> earlier,
        std::vector<TPUPrefillPP4Request> candidates,
        TPUPrefillPP4Timing::Parameters clock,
        std::optional<double> initialPreparationQueue)
        : scheduleTimeUs(scheduleTime), agentStartTimeUs(agentSession),
          nativeObservationId(observationId),
          observation(std::move(prepared)), earlierRequests(std::move(earlier)),
          incoming(std::move(candidates)), timingParameters(clock),
          initialPreparationQueueMs(initialPreparationQueue) {}
    int64_t scheduleTimeUs;
    int64_t agentStartTimeUs;
    uint64_t nativeObservationId;
    TPUPrefillPP4ObservationInput observation;
    std::vector<NativePrefillStepRequest> earlierRequests;
    std::vector<TPUPrefillPP4Request> incoming;
    TPUPrefillPP4Timing::Parameters timingParameters;
    // Same causal reference used by the duration forecast and later NNLS sample.
    // Unknown is explicit for diagnostic callers; runtime preparation supplies it.
    std::optional<double> initialPreparationQueueMs;
};

// One final result's immutable Master-local inputs. This is not a wire payload
// or a Native engine plan; audit reuses the already evaluated result.
struct NaviSchedNativeFinalPrediction {
    TPUPrefillPP4ObservationInput input;
    TPUPrefillExecutionPolicyConfig policy;
    TPUPrefillPP4Timing::Parameters parameters{};
    size_t maxTransitions = 0;
    int64_t predictionTimeUs = 0;
    double arrivalDelayMs = 0.0;
    double baseExecutionMs = 0.0;
    double finalExecutionMs = 0.0;

    double recomputeBaseLatencyMs(const TPUPrefillPP4Timing::Parameters &weights) const;
};
struct NaviSchedColdStartRoutingStats {
    struct TargetRandomDecision {
        size_t nodeIndex = 0;
        double targetInflight = 0.0;
        double admittedTargetInflight = 0.0;
        uint64_t sample = 0;
        double probability = 0.0;
        bool roundedUp = false;
    };
    struct RandomDecision {
        size_t requestIndex = 0;
        uint64_t sample = 0;
        double probability = 0.0;
        bool selected = false;
    };

    double targetInflight = 0.0;
    size_t trustedNodeCount = 0;
    size_t untrustedNodeCount = 0;
    size_t trustedRequestCount = 0;
    size_t untrustedRequestCount = 0;
    size_t rejectedRequestCount = 0;
    size_t untrustedCapacity = 0;
    size_t rampingNodeCount = 0;
    size_t unsafeWaitingMarginalNodeCount = 0;
    double minimumRampProgress = 1.0;
    double minimumRampedTargetInflight = 0.0;
    std::vector<RandomDecision> randomDecisions;
    std::vector<TargetRandomDecision> targetRandomDecisions;
    bool evaluated = false;
};

struct NaviSchedQueueOverloadRandomDecision {
    size_t requestIndex = 0;
    uint64_t sample = 0;
    double probability = 0.0;
    bool accepted = false;
};
struct NaviSchedNodeSnapshot;
using MasterScheduleRequestDataPtr = std::shared_ptr<MasterScheduleRequestData>;
using NaviSchedNodeConstPtr = std::shared_ptr<const NaviSchedNode>;

struct NaviSchedExecutionCacheInputCapture {
    std::vector<TPUPrefillRequestInput> inputs;
    TPUPrefillCacheObservationBatch observation;
    // Runtime memo only: a local observation may precede peer preparation.
    bool peerCacheMerged = false;
};

// Frozen inputs actually used to weight one PREPARING request in this round.
// Master-local diagnostics only; replay snapshots do not reconstruct these inputs.
struct NaviSchedKVPreparationProbabilityAudit {
    uint64_t requestId = 0;
    uint64_t generation = 0;
    int64_t snapshotMonoUs = 0;
    int64_t reportReceiveMonoUs = 0;
    double observedPreparationMs = 0.0;
    double elapsedAtSnapshotMs = 0.0;
    double queueHorizonMs = 0.0;
    std::optional<double> frozenTotalMs;
    double probability = 0.0;
};

class NaviSchedScheduleNode {
public:
    const std::vector<NaviSchedKVPreparationProbabilityAudit> &
    getKVPreparationProbabilityAudits() const
    {
        return _kvPreparationProbabilityAudits;
    }
    double getExecutionUtilization() const;
    double getExecutionBusyUtilization() const;
    int32_t getExecutionRunningRequests() const {
        return _workload.admissionRunningRequestCount >= 0
            ? _workload.admissionRunningRequestCount : _workload.runningRequestCount;
    }
    int32_t getExecutionWaitingRequests() const;
    uint64_t getAgentIdHash() const;
    const std::string &getAgentId() const;
    std::shared_ptr<const NaviSchedTairKvcmConfig> getTairKvcmConfig() const;
    bool getReadyExternalCacheKeyStates(const NaviSchedBlockHashes &keys,
        std::vector<uint8_t> &states, NaviSchedCachePolicy &policy) const;
    bool isPeerCacheReadAvailable() const;

    int64_t getTotalBlocks() const;
    int32_t getInflightRequests() const;
    double getInflightPredictedLatencySumMs() const;
    int32_t getBatchWaitingRequests() const;
    int32_t getQueuedBatchRequests() const;
    int32_t getRunningRequests() const;
    uint64_t getBatchTimeoutCount() const;
    uint64_t getAbnormalBatchFinishCount() const;
    double getEstimatedQueueWaitMs(double hitMemberWeight = 0.0, double batchWeight = 0.0,
                                   double lookupMemberWeight = 0.0,
                                   double *hitDerivative = nullptr,
                                   double *batchDerivative = nullptr,
                                   double *lookupDerivative = nullptr) const;
    double getEstimatedQueueWaitMsAt(int64_t predictionTimeUs,
                                     double hitMemberWeight = 0.0,
                                     double batchWeight = 0.0,
                                     double lookupMemberWeight = 0.0) const;
    bool hasQueueLookupOpportunity(int64_t promptTokens) const
    {
        return promptTokens > _queueLookupPromptBoundary;
    }
    double getEstimatedQueueBaseMsAt(int64_t predictionTimeUs) const;
    bool usesCacheMemberQueuePrediction() const
    {
        return !usesUnifiedLatencyPrediction() && _queueModel.cacheMemberWeightMs != 0.0;
    }
    double getEstimatedBacklogLatencyMs() const;
    double getInitialKVPreparationQueueMs(const NaviSchedDecision &decision) const;
    bool hasLatencyModel() const;
    bool hasValidLatencyModel() const;
    int32_t getLatencyFormula() const;
    int64_t getLatencyBinaryVersion() const;
    int64_t getLatencyModelRevision() const;
    uint64_t getLatencySessionSampleCount() const;
    int32_t getLatencyResidualVersion() const;
    int64_t getLatencyResidualLastUpdateTimeUs() const;
    const std::string &getLatencyModelFingerprint() const;
    bool isLatencyModelTrusted() const;
    bool isBacklogPredictionTrusted() const;
    const std::vector<double> &getLatencyParameters() const;
    double applyLatencyResidual(double basePredictionMs,
                                double *derivativeFactor = nullptr) const;
    double predictBaseLatency(const NaviSchedLatencyFeatures &features) const;
    bool prepareLatencyPredictionFeatures(NaviSchedLatencyFeatures &features) const;
    int64_t getNativeStepTokenBudget() const { return _nativeStepTokenBudget; }
    // Use the step count already frozen into a completed scheduling prediction.
    double predictFrozenBaseLatency(const NaviSchedLatencyFeatures &features) const;
    double predictFrozenLatency(const NaviSchedLatencyFeatures &features) const;
    double getExistingDiscreteUnifiedLatencyMs() const;
    bool classifiesNewRequestKVLoad() const {
        // Native model/policy metadata is stable capability. A temporary gap
        // in observed workload coverage must not create more unmarked requests.
        return _workload.executionLoadTracked || _nativeStepTokenBudget > 0;
    }
    double predictLatency(const NaviSchedLatencyFeatures &features) const;
    bool usesUnifiedLatencyPrediction() const;
    const std::optional<TPUPrefillExecutionPolicyConfig> &getPrefillExecutionPolicy()
        const;
    const NaviSchedLatencyFeatures &getWorkloadFeatures() const;
    const std::vector<MasterBatchReservation::UnfinishedRequest> &
    getNativePrefillReservations() const
    {
        return _nativePrefillReservations;
    }
    const NaviSchedLatencyFeatures &getReportedWorkloadFeatures() const;
    TPUPrefillPP4ObservationInput prepareNativePrefillObservation(
        TPUPrefillPP4ObservationPredictions predictions) const;
    std::shared_ptr<const TPUPrefillPP4ObservationInput> getNativePrefillObservation()
        const;
    const NaviSchedLatencyFeatures &getReservedWorkloadFeatures() const;
    bool getUnifiedDecayFloorFeatures(NaviSchedLatencyFeatures &features) const;
    int32_t getMaxRunningRequestCount() const;
    int32_t getWorkloadRunningCapacitySlotCount() const;
    int32_t getReservedRunningCapacitySlotCount() const;
    double getExistingUnifiedLatencyMs() const;
    int64_t getAgentStartTimeUs() const;
    double getReportedRunningElapsedTimeMs() const;
    int32_t getRunningCapacityPrefillRequestCount() const;
    uint64_t getWorkloadRevision() const;
    int64_t getWorkloadEventTimeUs() const;
    int64_t getWorkloadReportReceiveTimeUs() const;
    double getWorkloadReportAgeMs() const;
    bool usesRunningElapsedProgress() const;
    const LatencyResidualModel::RuntimeConfig &getLatencyResidualRuntimeConfig() const;
    double decayUnifiedLatency(double latencyWithReportedWorkloadMs,
                               double latencyWithoutReportedWorkloadMs,
                               bool *usesReportedWorkload = nullptr) const;

private:
    friend class NaviSchedScheduleContext;
    friend class MasterStateR;
    friend class MasterScheduleResultKernel;
    int64_t getNativePrefillObservationAgeUs() const;
    NaviSchedScheduleNode(NaviSchedNodeConstPtr node, NaviSchedNodeSnapshot snapshot,
                          int64_t scheduleTimeUs, double timeCompression = 1.0);
    void refreshExistingUnifiedLatency();
    void initializeNativeStepPackingRequests();

private:
    NaviSchedNodeConstPtr _node;
    std::optional<TPUPrefillExecutionPolicyConfig> _prefillExecutionPolicy;
    int64_t _queueLookupPromptBoundary = std::numeric_limits<int64_t>::max();
    mutable std::shared_ptr<const NaviSchedExecutionCacheInputCapture>
        _executionCacheInputs;
    mutable std::shared_ptr<const std::vector<int64_t>> _localCacheBlockCounts;
    std::shared_ptr<const NaviSchedPeerCacheSuffixLookup> _peerCacheSuffixLookup;
    std::shared_ptr<const NaviSchedExternalCacheReadyBlocks> _remoteCacheReadyBlocks;
    bool _peerCacheReadAvailable = false;
    uint64_t _peerCacheReadRevision = 0;
    mutable std::shared_ptr<const std::vector<int64_t>> _matchedBlockCounts;
    mutable std::shared_ptr<const std::vector<NaviSchedGeometryOptimizationInput>>
        _geometryOptimizationInputs;
    std::shared_ptr<const NaviSchedNodeInfo> _info;
    std::shared_ptr<const NaviSchedLatencyModel> _latencyModel;
    std::vector<double> _legacyLatencyParameters;
    LatencyResidualModel::RuntimeConfig _residualRuntimeConfig;
    int64_t _totalBlocks = 0;
    int32_t _inflightRequests = 0;
    double _inflightPredictedLatencySumMs = 0.0;
    int32_t _batchWaitingRequests = 0;
    int32_t _queuedBatchRequests = 0;
    int32_t _runningRequests = 0;
    uint64_t _batchTimeoutCount = 0;
    uint64_t _abnormalBatchFinishCount = 0;
    double _queueTotalPredictedLatencyMs = 0.0;
    double _queueDecayHeadRemainingMs = 0.0;
    NaviSchedQueueModelState _queueModel;
    int64_t _queueReportReceiveTimeUs = 0;
    int64_t _scheduleTimeUs = 0;
    double _timeCompression = 1.0;
    bool _unifiedLatencyPrediction = false;
    // Nonzero only when the reported model declares Native positive prefill steps.
    int64_t _nativeStepTokenBudget = 0;
    std::optional<std::vector<NativePrefillStepRequest>> _nativeStepPackingRequests;
    NaviSchedWorkloadSnapshot _workload;
    std::vector<MasterBatchReservation::UnfinishedRequest> _nativePrefillReservations;
    mutable std::shared_ptr<const TPUPrefillPP4ObservationInput>
        _nativePrefillObservation;
    mutable std::shared_ptr<const NaviSchedNativeContinuousInput> _nativeContinuousInput;
    mutable std::shared_ptr<const NaviSchedNativeFinalPrediction> _nativeFinalPrediction;
    std::shared_ptr<const NaviSchedUnifiedCompletionForecastInputs>
        _unifiedCompletionForecast;
    NaviSchedLatencyFeatures _workloadFeatures;
    NaviSchedLatencyFeatures _reportedWorkloadFeatures;
    NaviSchedLatencyFeatures _reservedWorkloadFeatures;
    std::vector<NaviSchedKVPreparationProbabilityAudit> _kvPreparationProbabilityAudits;
    int32_t _maxRunningRequestCount = 0;
    int32_t _workloadRunningCapacitySlotCount = 0;
    int32_t _reservedRunningCapacitySlotCount = 0;
    int64_t _workloadReportReceiveTimeUs = 0;
    bool _runningElapsedProgressApplied = false;
    double _existingUnifiedLatencyMs = 0.0;
    int64_t _agentStartTimeUs = 0;
    int64_t _kvPreparationSnapshotMonoUs = 0;
    std::vector<MasterKVPreparationForecasts::Estimate> _kvPreparationEstimates;
    std::optional<MasterKVPreparationModel> _kvPreparationModel;
};

struct NaviSchedCompletionForecastPreparation {
    struct NodeAudit {
        size_t nodeIndex;
        int64_t agentStartTimeUs;
        uint64_t observationId;
        size_t observedRequests;
        size_t pendingQueries;
        std::string reason;
        size_t estimatedQueryPrefixes = 0;
    };
    size_t eligible = 0, installed = 0, unavailable = 0;
    size_t estimatedQueryPrefixes = 0;
    int64_t elapsedUs = 0;
    std::vector<NodeAudit> nodes;
};

class NaviSchedScheduleContext {
private:
    struct DeferredResponse {
        MasterScheduleRequestDataPtr request;
        NaviSchedDecision decision;
    };

public:
    NaviSchedScheduleContext() = default;
    NaviSchedScheduleContext(const NaviSchedScheduleContext &) = delete;
    NaviSchedScheduleContext &operator=(const NaviSchedScheduleContext &) = delete;
    NaviSchedScheduleContext(NaviSchedScheduleContext &&) = default;
    NaviSchedScheduleContext &operator=(NaviSchedScheduleContext &&) = default;

public:
    int64_t getScheduleTimeUs() const;
    int64_t getScheduleBeginTimeUs() const { return _scheduleBeginTimeUs; }
    int64_t getScheduleDeadlineUs() const { return _scheduleDeadlineUs; }
    int64_t getReplayCollectionTimeUs() const { return _replayCollectionTimeUs; }
    void addReplayCollectionTimeUs(int64_t elapsedUs) const
    {
        if (elapsedUs > 0) {
            _replayCollectionTimeUs += elapsedUs;
        }
    }
    size_t requestCount() const;
    size_t nodeCount() const;
    const NaviSchedScheduleItem &getRequest(size_t requestIndex) const;
    const NaviSchedScheduleNode &getNode(size_t nodeIndex) const;
    int64_t getCacheHitBlockCount(size_t requestIndex, size_t nodeIndex) const;
    std::shared_ptr<const std::vector<int64_t>> getCacheHitBlockCountsSnapshot(
        size_t nodeIndex) const;
    int64_t getCacheHitBlockCount(const std::vector<int64_t> &counts,
                                  size_t requestIndex) const
    {
        const auto index = _scheduleViewActive ? _scheduleViewRequestIndexes[requestIndex]
                                               : requestIndex;
        return counts[index];
    }
    bool getCacheHitBlockCounts(size_t nodeIndex,
                                std::vector<int64_t> &matchedBlockCounts) const;
    void prepareCacheMatchPrefixes();
    bool isCollectingReplay() const;
    void setSchedulerInfo(autil::legacy::json::JsonMap schedulerInfo);
    bool setScheduleLoss(double loss);
    void recordDiscreteSearchLosses(double initialLoss, double finalLoss) const;
    void recordCostOptimizerProgress(size_t loops, size_t maxLoops,
                                     bool timeBudgetExhausted) const
    {
        _costOptimizerLoopCount = static_cast<int64_t>(loops);
        _costOptimizerMaxLoopCount = static_cast<int64_t>(maxLoops);
        _costOptimizerTimeBudgetExhausted = timeBudgetExhausted;
    }
    std::optional<double> discreteSearchImprovementPct() const;
    void recordCostGradientIteration(int64_t elapsedUs) const
    {
        ++_costGradientIterationCount;
        _costGradientIterationTotalUs += elapsedUs;
        if (elapsedUs > _costGradientIterationMaxUs) {
            _costGradientIterationMaxUs = elapsedUs;
        }
    }
    void recordDiscreteSearch(int64_t elapsedUs, size_t evaluations, size_t moves) const
    {
        _discreteSearchElapsedUs = elapsedUs;
        _discreteSearchEvaluations = evaluations;
        _discreteSearchMoves = moves;
    }
    // Complete ordered batch only; no per-request padding sum is equivalent.
    bool buildExecutionGeometryFeatures(size_t nodeIndex,
                                        const std::vector<size_t> &requestIndexes,
                                        NaviSchedLatencyFeatures &features) const;
    double estimateBatchExecutionLatencyMs(
        size_t nodeIndex, const std::vector<size_t> &requestIndexes,
        NaviSchedLatencyPrediction *latencyPrediction = nullptr) const;
    // Install once during preparation, before cost workers read this round.
    // A copy freezes caller-owned vectors and guards against late mutation.
    NaviSchedCompletionForecastPreparation prepareUnifiedCompletionForecastInputs(
        const NaviSchedCompletionForecastConfig &config);
    bool setUnifiedCompletionForecastInputs(
        size_t nodeIndex, const NaviSchedUnifiedCompletionForecastInputs &inputs);
    // Whole-work completion is the cost marginal's quantity, distinct from
    // the incoming batch's completion when Native chunks interleave.
    double estimateBatchWorkCompletionLatencyMs(
        size_t nodeIndex, const std::vector<size_t> &requestIndexes) const;
    std::shared_ptr<const NaviSchedNativeContinuousInput> getNativeContinuousInput(
        size_t nodeIndex) const;
    const NaviSchedGeometryOptimizationInput *getGeometryOptimizationInput(
        size_t nodeIndex, size_t requestIndex) const;
    std::shared_ptr<const std::vector<NaviSchedGeometryOptimizationInput>>
    getGeometryOptimizationInputs(size_t nodeIndex) const;
    const NaviSchedGeometryOptimizationInput *getGeometryOptimizationInput(
        const std::vector<NaviSchedGeometryOptimizationInput> &inputs,
        size_t requestIndex) const;
    bool selectNode(size_t requestIndex, size_t nodeIndex, const std::string &reason,
                    NaviSchedLatencyTrainingPhase latencyTrainingPhase =
                        NaviSchedLatencyTrainingPhase::NORMAL);
    bool reject(size_t requestIndex, const std::string &reason);

private:
    void prepareUnifiedCompletionFeatures(
        size_t nodeIndex, const std::vector<size_t> &requestIndexes,
        const std::vector<int64_t> *matchedBlockCounts, int64_t predictionTimeUs,
        NaviSchedLatencyFeatures &features) const;
    TPUPrefillPP4ObservationInput prepareNativeForecastInput(
        size_t nodeIndex, const std::vector<size_t> &requestIndexes,
        double arrivalDelayMs = 0.0) const;
    double estimateBatchExecutionLatencyMs(size_t nodeIndex,
                                           const std::vector<size_t> &requestIndexes,
                                           NaviSchedLatencyPrediction *latencyPrediction,
                                           const std::vector<int64_t> *matchedBlockCounts,
                                           int64_t predictionTimeUs = 0,
                                           bool targetCompletionScope = true) const;

    // Install before replay/cache preparation freezes this round's inputs.
    bool setRemoteCacheReadyBlocks(
        size_t nodeIndex, std::shared_ptr<const NaviSchedExternalCacheReadyBlocks> blocks);
    std::shared_ptr<const std::vector<TPUPrefillRequestInput>> getExecutionCacheInputs(
        size_t storageNodeIndex) const;
    friend class MasterScheduleContextKernel;
    friend class MasterSchedulePrepareKernel;
    friend class MasterTairQueryKernel;
    friend class MasterScheduleResultKernel;
    friend class MasterScheduleResultPrepareKernel;
    friend class MasterScheduleResultState;
    friend class MasterScheduleResultBarrierKernel;
    friend class MasterStateR;
    friend class SchedulerBaseKernel;
    friend class CostSchedulerGraphState;
    friend class CostSchedulerPrepareKernel;
    friend class CostSchedulerKernel;
    friend class CostSchedulerColdStartStrategy;
    static constexpr size_t INVALID_NODE_INDEX = std::numeric_limits<size_t>::max();
    bool valid() const;
    void addRequest(const MasterScheduleRequestDataPtr &request);
    void setNodes(std::vector<NaviSchedNodeConstPtr> nodes,
                  std::vector<NaviSchedNodeSnapshot> nodeSnapshots);
    void setReplay(const std::shared_ptr<NaviSchedScheduleReplay> &replay);
    void retainNativeCacheInputs(const std::vector<size_t> &requestIndexes);
    bool prepare();
    void preparePeerCacheCounts();
    bool finishNativePeerCacheInputs();
    std::vector<NaviSchedTarget> getCacheTouchTargets(size_t requestIndex,
                                                    int64_t hitTokenCount) const;
    bool activateScheduleView(const std::vector<size_t> &requestIndexes,
                              const std::vector<size_t> &nodeIndexes);
    void clearScheduleView();
    size_t resolveRequestIndex(size_t requestIndex) const;
    size_t resolveNodeIndex(size_t nodeIndex) const;
    bool getReplayMatch(size_t storageRequestIndex, size_t storageNodeIndex,
                        int64_t &matchedBlockCount) const;
    bool prepareResult(int64_t queuePredictionTimeUs);
    bool beginResultPreparation(int64_t queuePredictionTimeUs);
    bool prepareResultNode(size_t nodeIndex, bool reuseAssignedCache = true);
    bool completeResultPreparation();
    bool finish();
    void fail(const std::string &reason);
    void attachLatencyModelGlobals(const MasterLatencyModelR &latencyModels);
    static int64_t makeBatchId(uint64_t hash);
    std::shared_ptr<MasterResponseToClientData> makeResponse(
        const NaviSchedDecision &decision,
        size_t requestIndex = INVALID_NODE_INDEX) const;

private:
    struct NodeBatchState {
        bool prepared = false;
        size_t requestCount = 0;
        uint64_t batchHash = 0;
        int64_t batchId = 0;
        std::vector<size_t> requestIndexes;
        double predictedQueueLatencyMs = 0.0;
        double predictedExecutionLatencyMs = 0.0;
        NaviSchedLatencyPredictionConstPtr latencyPrediction;
        std::shared_ptr<const NaviSchedExecutionCacheInputCapture> cacheCapture;
    };
    struct ResultPreparation {
        std::vector<NodeBatchState> nodes;
        std::vector<int64_t> matchedBlockCounts;
    };
    std::shared_ptr<ResultPreparation> _resultPreparation;
    std::vector<int64_t> _resultMatchedBlockCounts;
    int64_t _scheduleTimeUs = 0;
    int64_t _scheduleBeginTimeUs = 0;
    int64_t _scheduleDeadlineUs = 0;
    int64_t _queuePredictionTimeUs = 0;
    std::shared_ptr<void> _scheduleRoundCompletion;
    std::shared_ptr<void> _scheduleRequestCompletion;
    uint64_t _scheduleId = 0;
    double _timeCompression = 1.0;
    bool _peerCacheEnabled = false;
    bool _cacheTouchEnabled = true;
    // Supplier observations are frozen with the cache counts used by this decision.
    std::vector<std::string> _peerCacheSupplierGroups;
    std::vector<std::vector<uint8_t>> _peerCacheSupplierStates;
    std::vector<std::vector<size_t>> _peerCacheRequestKeyIndexes;
    std::shared_ptr<const std::unordered_set<std::string>> _peerCacheReadyAgents;
    double _scheduleLoss = 0.0;
    int64_t _scheduleLatencyUs = 0;
    int64_t _masterPrepareUs = -1;
    int64_t _snapshotPrepareUs = -1;
    int64_t _snapshotRuntimeLockWaitUs = -1;
    int64_t _snapshotRuntimeLockHoldUs = -1;
    int64_t _replayPrepareUs = -1;
    mutable int64_t _replayCollectionTimeUs = 0;
    int64_t _admissionPrepareUs = -1;
    int64_t _contextPrepareUs = -1;
    int64_t _costPrepareUs = -1;
    int64_t _resultPrepareUs = -1;
    size_t _resultWorkerCount = 1;
    size_t _resultDeliveryWorkerCount = 1;
    int64_t _resultAuditUs = -1;
    int64_t _resultReserveUs = -1;
    int64_t _resultReportReplayUs = -1;
    int64_t _resultDeliveryUs = -1;
    int64_t _resultReplayLogUs = -1;
    int64_t _resultFailureCleanupUs = -1;
    int64_t _resultPartitionUs = -1;
    int64_t _resultFailureCollectUs = -1;
    int64_t _resultMergeUs = -1;
    int64_t _resultPredictionReportUs = -1;
    int64_t _resultReserveStageUs = -1;
    int64_t _resultDeliveryStageUs = -1;
    int64_t _resultCleanupStageUs = -1;
    int64_t _resultReserveDispatchDelayUs = -1;
    int64_t _resultDeliveryDispatchDelayUs = -1;
    int64_t _resultCleanupDispatchDelayUs = -1;
    int64_t _resultFinishUs = -1;
    int64_t _roundTotalUs = -1;
    mutable std::optional<std::pair<double, double>> _discreteSearchLosses;
    mutable int64_t _discreteSearchElapsedUs = -1;
    mutable size_t _discreteSearchEvaluations = 0;
    mutable size_t _discreteSearchMoves = 0;
    mutable int64_t _costOptimizerLoopCount = -1;
    mutable int64_t _costOptimizerMaxLoopCount = 0;
    mutable bool _costOptimizerTimeBudgetExhausted = false;
    mutable size_t _costGradientIterationCount = 0;
    mutable int64_t _costGradientIterationTotalUs = 0;
    mutable int64_t _costGradientIterationMaxUs = 0;
    std::vector<NaviSchedScheduleItem> _requests;
    std::vector<NaviSchedScheduleNode> _scheduleNodes;
    std::vector<std::string> _tairKvcmQueryStatuses;
    std::vector<MasterScheduleRequestDataPtr> _responseRequests;
    std::shared_ptr<NaviSchedScheduleReplay> _replay;
    // Preserve the consumed input before admission compacts live request arrays.
    // These are context-local references, not model or wire fields.
    std::vector<std::shared_ptr<const NaviSchedExecutionCacheInputCapture>>
        _replayNativeCacheInputs;
    std::vector<std::shared_ptr<const std::vector<int64_t>>>
        _replayNativeLocalCacheCounts;
    std::unordered_map<uint64_t, size_t> _replayMatchRequestIndexes;
    std::vector<NaviSchedDecision> _decisions;
    std::vector<MasterDispatchHandle> _dispatchHandles;
    std::vector<size_t> _selectedNodeIndexes;
    std::vector<size_t> _responseDeliveryFailedIndexes;
    std::vector<NaviSchedQueueOverloadRandomDecision> _queueOverloadRandomDecisions;
    bool _queueOverloadEvaluated = false;
    bool _queueOverloadAfterCost = false;
    bool _allColdUtilizationAdmission = false;
    bool _executionUtilizationAdmission = false;
    double _queueOverloadAveragePredictedLatencyMs = 0.0;
    double _queueOverloadAdmissionPredictedLatencyMs = 0.0;
    double _queueOverloadDropProbability = 0.0;
    int64_t _queueOverloadScheduleCycleMs = 0;
    int64_t _queueOverloadStartCycleMultiplier = 0;
    int64_t _queueOverloadFullCycleMultiplier = 0;
    size_t _queueOverloadRequestCount = 0;
    size_t _queueOverloadRejectedRequestCount = 0;
    std::vector<DeferredResponse> _deferredResponses;
    std::unordered_map<std::string, LatencyModelGlobalData> _latencyModelGlobals;
    std::vector<size_t> _scheduleViewRequestIndexes;
    std::vector<size_t> _scheduleViewNodeIndexes;
    std::vector<NaviSchedScheduleItem> _scheduleViewRequests;
    std::vector<size_t> _cacheMatchCommonPrefixes;
    bool _scheduleViewUsesAllRequests = false;
    NaviSchedColdStartRoutingStats _coldStartRoutingStats;
    bool _scheduleViewActive = false;
    bool _prepared = false;
    bool _resultPrepared = false;
};

using NaviSchedScheduleContextPtr = std::shared_ptr<NaviSchedScheduleContext>;

}
