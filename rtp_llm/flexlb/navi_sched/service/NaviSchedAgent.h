#pragma once

#include "navi_sched/NaviSchedCommon.h"
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace navi_sched {

class NaviSchedAgentImpl;
class NaviSchedLatencyFeatures;

class NAVI_SCHED_API NaviSchedObservedPrefillStep {
public:
    ~NaviSchedObservedPrefillStep();
    bool finish();
    void abort();
    bool publicationFailed(NaviSchedCacheKeyType type,
                           const NaviSchedBlockHashes &full, const NaviSchedBlockHashes &tail);

private:
    friend class NaviSchedAgentImpl;
    struct State;
    explicit NaviSchedObservedPrefillStep(std::shared_ptr<State> state);
    std::shared_ptr<State> _state;
};

class NAVI_SCHED_API NaviSchedBatchFinishReporter {
public:
    ~NaviSchedBatchFinishReporter();

public:
    bool beginExecution();
    bool usePhysicalExecutionLatency();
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
                     int64_t executionFinishTimeUs = 0);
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
    bool enableObservedExecutionWindowTraining() const;
    bool recordObservedExecutionSample(const std::vector<NaviSchedRequestStats> &requests,
                                       double latencyMs, int64_t executionStepCount,
                                       int64_t globalPaddedTokens,
                                       int64_t eventTimeUs) const;
    std::shared_ptr<NaviSchedObservedPrefillStep> startObservedPrefillStep(
        const std::vector<NaviSchedBatchRequest> &requests,
        const std::vector<int64_t> &computedTokens);
    bool recordObservedPrefillStep(const std::vector<NaviSchedRequestStats> &physical,
                                   const std::vector<NaviSchedRequestStats> &completed,
                                   double latencyMs, int64_t eventTimeUs) const;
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
    bool enablePhysicalAdmissionSource();
    bool reportPhysicalAdmissionLoad(
        int32_t running, int32_t waiting, int32_t managedRunning, int32_t managedWaiting,
        const std::vector<uint64_t> &managedWaitingIds) const;
    bool setBackendExecutionPipelineStages(size_t stages) const;
    bool beginObservedBackendExecution(int64_t eventTimeUs = 0, int32_t requestCount = 0) const;
    bool endObservedBackendExecution(int64_t eventTimeUs = 0) const;
    bool reportObservedExecutionStep(double elapsedMs, int64_t prefillTokens,
                                     int64_t decodeTokens) const;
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
    int32_t getGrpcPort() const;

private:
    friend class NaviSchedAgentImpl;

private:
    std::unique_ptr<NaviSchedAgentImpl> _impl;
};

}
