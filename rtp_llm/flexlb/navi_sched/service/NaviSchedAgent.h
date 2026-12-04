#pragma once
#include <optional>
#include <utility>

#include "navi_sched/NaviSchedCommon.h"
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace navi_sched {

struct TPUPrefillPP4TimingObservation;

class NaviSchedAgentImpl;
class NaviSchedCacheSnapshotSource;
class NaviSchedLatencyFeatures;

class NAVI_SCHED_API NaviSchedBatchFinishReporter {
public:
    ~NaviSchedBatchFinishReporter();

public:
    bool beginExecution();
    bool startBatch(const std::vector<uint64_t> &requestIds);
    bool startBatch(const std::vector<uint64_t> &requestIds,
                    int64_t executionStartTimeUs);
    bool resolveExecutionCache(const std::vector<NaviSchedRequestStats> &requests);
    bool finishBatch(const std::vector<NaviSchedRequestStats> &requests);
    bool finishBatch(const std::vector<NaviSchedRequestStats> &requests,
                     double wallTimeMs, double executeModelTimeMs,
                     int64_t executionStepCount, int64_t prefillTokenCount,
                     int64_t decodeRequestStepCount, int64_t decodeTokenCount);
    bool finishBatch(const std::vector<NaviSchedRequestStats> &requests,
                     double wallTimeMs, double executeModelTimeMs,
                     int64_t executionStepCount, int64_t prefillTokenCount,
                     int64_t decodeRequestStepCount, int64_t decodeTokenCount,
                     double admissionToFirstExecutionMs,
                     int64_t executionFinishTimeUs = 0);
    bool finishBatchWithExecutionGeometry(
        const std::vector<NaviSchedRequestStats> &requests, double wallTimeMs,
        double executeModelTimeMs, int64_t executionStepCount, int64_t prefillTokenCount,
        int64_t decodeRequestStepCount, int64_t decodeTokenCount,
        double admissionToFirstExecutionMs, int64_t globalPaddedTokens,
        int64_t executionFinishTimeUs = 0, double nativePreparationMs = 0.0);
    bool finishBatchWithProjectedExecutionGeometry(
        const std::vector<NaviSchedRequestStats> &requests, double wallTimeMs,
        double executeModelTimeMs, int64_t executionStepCount, int64_t prefillTokenCount,
        int64_t decodeRequestStepCount, int64_t decodeTokenCount,
        double admissionToFirstExecutionMs, int64_t globalPaddedTokens,
        int64_t projectedExecutionStepCount, int64_t projectedGlobalPaddedTokens,
        int64_t executionFinishTimeUs = 0, double nativePreparationMs = 0.0);
    bool finishBatch(const std::vector<NaviSchedRequestStats> &requests,
                     double wallTimeMs, double executeModelTimeMs,
                     int64_t executionStepCount, int64_t prefillTokenCount,
                     int64_t decodeRequestStepCount, int64_t decodeTokenCount,
                     double admissionToFirstExecutionMs, double nativePreparationMs,
                     int64_t executionFinishTimeUs = 0,
                     const NaviSchedLatencyFeatures *completedCapacityFeatures = nullptr,
                     bool completedFeaturesValid = true);
    bool finishBatchWithUnifiedLatency(
        const std::vector<NaviSchedRequestStats> &requests, double wallTimeMs,
        double executeModelTimeMs, int64_t executionStepCount, int64_t prefillTokenCount,
        int64_t decodeRequestStepCount, int64_t decodeTokenCount,
        const NaviSchedLatencyFeatures &precedingFeatures, double unifiedLatencyMs,
        double admissionToFirstExecutionMs = -1.0);
    bool finishBatchWithUnifiedLatency(
        const std::vector<NaviSchedRequestStats> &requests, double wallTimeMs,
        double executeModelTimeMs, int64_t executionStepCount, int64_t prefillTokenCount,
        int64_t decodeRequestStepCount, int64_t decodeTokenCount,
        const NaviSchedLatencyFeatures &precedingFeatures, double unifiedLatencyMs,
        double admissionToFirstExecutionMs, double nativePreparationMs);
    bool abortRequests(const std::vector<uint64_t> &requestIds);
    bool reportCachePublicationFailed(NaviSchedCacheKeyType type,
                                      const std::vector<uint64_t> &full,
                                      const std::vector<uint64_t> &tail);
    std::function<bool(NaviSchedCacheKeyType, const std::vector<uint64_t> &,
                       const std::vector<uint64_t> &)>
    makeCachePublicationFailureCallback() const;

private:
    friend class NaviSchedAgentImpl;
    struct State;
    explicit NaviSchedBatchFinishReporter(const std::shared_ptr<State> &state);

private:
    std::shared_ptr<State> _state;
};

class NAVI_SCHED_API NaviSchedAgent final {
public:
    NaviSchedAgent(const NaviSchedAgentConfig &agentConfig, int32_t serverPort = 0,
                   const std::string &serverIp = "", int64_t totalBlocks = 0);
    ~NaviSchedAgent();

public:
    bool init();
    bool addBatchRequest(const NaviSchedBatchRequest &request, int64_t batchId,
                         int64_t expectedBatchSize,
                         const NaviSchedReadyBatchCallback &callback);
    bool abortPendingBatch(int64_t scheduleBatchId);
    bool setForwardBatchHandler(
        const NaviSchedForwardBatchHandler &handler, bool streamResponse = true,
        const NaviSchedForwardRequestAcceptedHandler &requestAcceptedHandler = {});
    bool publishForwardResponse(uint64_t requestId, std::vector<std::string> frames,
                                bool terminal);
    bool failForwardResponse(uint64_t requestId, const std::string &errorMessage);
    void setForwardCancelHandler(const std::function<void(uint64_t)> &handler);
    bool recordAbortEvent(const std::string &stage, uint64_t count) const;
    void setV6dCacheTouchHandler(const std::function<bool(uint64_t, const NaviSchedBlockHashes &)> &handler);
    bool enableObservedExecutionWindowTraining() const;
    bool recordNativePP4TimingSample(
        std::shared_ptr<const TPUPrefillPP4TimingObservation> observation,
        double latencyMs, int64_t eventTimeUs) const;
    bool recordObservedExecutionSample(const std::vector<NaviSchedRequestStats> &requests,
                                       double latencyMs, int64_t executionStepCount,
                                       int64_t globalPaddedTokens,
                                       int64_t eventTimeUs) const;
    bool recordObservedBatch(
        const std::vector<NaviSchedRequestStats> &requests, double latencyMs,
        int64_t eventTimeUs,
        const std::vector<NaviSchedBatchFinishReporterPtr> &finishReporters = {}) const;
    bool reportObservedExecutionLoad(int32_t queuedBatchRequests, int32_t runningRequests,
                                     int64_t eventTimeUs) const;
    bool reportPeerCacheReadAvailable(bool available) const;
    bool reportObservedWorkload(const NaviSchedWorkloadSnapshot &snapshot) const;
    bool reportObservedWorkload(const NaviSchedWorkloadSnapshot &snapshot,
                                const std::vector<int64_t> &coveredNativeBatchIds) const;
    bool reportObservedWorkload(const NaviSchedWorkloadSnapshot &snapshot,
                                const std::vector<int64_t> &coveredNativeBatchIds,
                                const std::vector<uint64_t> &waitingRequestIds) const;
    bool setBackendExecutionPipelineStages(size_t stages) const;
    bool beginObservedBackendExecution(int64_t eventTimeUs = 0, int32_t requestCount = 0) const;
    bool endObservedBackendExecution(int64_t eventTimeUs = 0) const;
    bool reportObservedExecutionStep(double elapsedMs, int64_t prefillTokens,
                                     int64_t decodeTokens, int64_t firstStartOvertakeCount = 0) const;
    bool reportObservedCoreStep(double elapsedMs, bool futureWait) const;
    void reportCacheInserted(
        const NaviSchedBlockHashesConstPtr &blockHashes,
        NaviSchedCacheKeyType cacheKeyType = NaviSchedCacheKeyType::BLOCK_POOL) const;
    void reportCacheRemoved(
        const NaviSchedBlockHashesConstPtr &blockHashes,
        NaviSchedCacheKeyType cacheKeyType = NaviSchedCacheKeyType::BLOCK_POOL) const;
    void reportCacheUpdated(
        int64_t totalBlocks, int64_t blockSize, int64_t linearStep,
        const NaviSchedBlockHashesConstPtr &addedBlockHashes,
        const NaviSchedBlockHashesConstPtr &removedBlockHashes,
        const NaviSchedBlockHashesConstPtr &addedFullReadyBlockHashes,
        const NaviSchedBlockHashesConstPtr &removedFullReadyBlockHashes,
        const NaviSchedBlockHashesConstPtr &addedTailReadyBlockHashes,
        const NaviSchedBlockHashesConstPtr &removedTailReadyBlockHashes,
        int8_t hybridTailRequired, int64_t eventTimeUs, int64_t rtpCachedBlockCount = -1,
        NaviSchedCacheKeyType cacheKeyType = NaviSchedCacheKeyType::BLOCK_POOL,
        const NaviSchedCachePolicy *typedPolicy = nullptr) const;
    void stop();
    // In-process EngineCore observations only; no shard communication.
    std::optional<std::pair<uint64_t, uint64_t>> beginKVPreparation(
        uint64_t requestId, int64_t preparingStartMonoNs = 0) const;
    bool completeKVPreparation(uint64_t session, uint64_t requestId, uint64_t generation,
                               bool success, int64_t observedMonoNs = 0) const;
    bool cancelKVPreparation(uint64_t session, uint64_t requestId, uint64_t generation) const;
    bool retireKVPreparation(uint64_t session, uint64_t requestId, uint64_t generation) const;
    std::shared_ptr<NaviSchedCacheSnapshotSource> createCacheSnapshotSource(
        const std::vector<std::pair<std::string, std::string>> &nodes,
        int64_t timeoutMs, size_t maxBodyBytes) const;
    int32_t getGrpcPort() const;

private:
    friend class NaviSchedAgentImpl;

private:
    std::unique_ptr<NaviSchedAgentImpl> _impl;
};

}
