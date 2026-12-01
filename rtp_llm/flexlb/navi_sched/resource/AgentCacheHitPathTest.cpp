#include "aios/navi_sched/resource/AgentBatchR.h"
#include "aios/navi_sched/service/NaviSchedAgent.h"
#include "aios/navi_sched/service/NaviSchedAgentImpl.h"
#include "autil/TimeUtility.h"
#include "unittest/unittest.h"

namespace navi_sched {
class AgentCacheHitPathTest : public TESTBASE {};

TEST_F(AgentCacheHitPathTest, localStepWithoutMasterPredictionDoesNotInventZeroPrediction)
{
    AgentBatchR batches;
    NaviSchedRequestStats predicted;
    predicted.requestId = 7;
    predicted.totalTokenCount = 128;
    predicted.blockSize = 64;
    predicted.cacheHitTokenCount = 0;
    predicted.predictedCacheHitTokenCount = 0;
    AgentBatchR::CacheKeyAudit audit;
    audit.hasMasterPrediction = false;
    NaviSchedBatchPtr ready;
    ASSERT_TRUE(batches.addRequest(predicted, 123, 1,
        [&](const NaviSchedBatchPtr &batch) { ready = batch; }, {}, audit));
    ASSERT_TRUE(ready);
    AgentBatchR::ExecutionState state;
    ASSERT_TRUE(batches.startBatch(ready->batchId, {7}, state));
    auto actual = predicted;
    actual.cacheHitTokenCount = 64;
    ASSERT_TRUE(batches.finishBatch(ready->batchId, {actual}, state));
    EXPECT_EQ(64, state.actualCacheHitTokenCount);
    EXPECT_TRUE(state.cacheHitPathSamples.empty());
    EXPECT_EQ(1, state.cacheHitPathWithoutMasterRequestCount);
    EXPECT_EQ(0, state.cacheHitMismatchRequestCount);
    EXPECT_EQ(0, state.cacheHitAbsoluteErrorTokenCount);
}

TEST_F(AgentCacheHitPathTest, validMasterZeroUnderAndOverPredictionsRemainVisible)
{
    for (const auto values : {std::pair<int64_t, int64_t>{0, 64}, {64, 0}, {64, 64}, {0, 0}}) {
        AgentBatchR batches;
        NaviSchedRequestStats predicted;
        predicted.requestId = 7;
        predicted.totalTokenCount = 128;
        predicted.blockSize = 64;
        predicted.predictedCacheHitTokenCount = values.first;
        AgentBatchR::CacheKeyAudit audit;
        audit.hasMasterPrediction = true;
        NaviSchedBatchPtr ready;
        ASSERT_TRUE(batches.addRequest(predicted, 123, 1,
            [&](const NaviSchedBatchPtr &batch) { ready = batch; }, {}, audit));
        ASSERT_TRUE(ready);
        AgentBatchR::ExecutionState state;
        ASSERT_TRUE(batches.startBatch(ready->batchId, {7}, state));
        auto actual = predicted;
        actual.cacheHitTokenCount = values.second;
        ASSERT_TRUE(batches.finishBatch(ready->batchId, {actual}, state));
        ASSERT_EQ(1u, state.cacheHitPathSamples.size());
        EXPECT_EQ(values.first, state.cacheHitPathSamples.front().masterPredictedTokens);
        EXPECT_EQ(values.second, state.cacheHitPathSamples.front().rtpActualTokens);
        EXPECT_EQ(values.first - values.second,
                  state.cacheHitPathSamples.front().masterToRtpErrorTokens);
        EXPECT_EQ(0, state.cacheHitPathWithoutMasterRequestCount);
        EXPECT_EQ(values.first != values.second ? 1 : 0, state.cacheHitMismatchRequestCount);
        EXPECT_EQ(std::abs(values.first - values.second), state.cacheHitAbsoluteErrorTokenCount);
    }
}

TEST_F(AgentCacheHitPathTest, mixedBatchRetainsExecutionAccountingAndOnlyKnownPredictionErrors)
{
    AgentBatchR batches;
    NaviSchedBatchPtr ready;
    std::vector<NaviSchedRequestStats> requests;
    for (uint64_t id : {7u, 8u}) {
        NaviSchedRequestStats request;
        request.requestId = id;
        request.totalTokenCount = 128;
        request.blockSize = 64;
        AgentBatchR::CacheKeyAudit audit;
        audit.hasMasterPrediction = id == 7;
        ASSERT_TRUE(batches.addRequest(request, 123, 2,
            [&](const NaviSchedBatchPtr &batch) { ready = batch; }, {}, audit));
        request.cacheHitTokenCount = 64;
        requests.push_back(request);
    }
    ASSERT_TRUE(ready);
    AgentBatchR::ExecutionState state;
    ASSERT_TRUE(batches.startBatch(ready->batchId, {7, 8}, state));
    ASSERT_TRUE(batches.finishBatch(ready->batchId, requests, state));
    EXPECT_EQ(128, state.actualCacheHitTokenCount);
    EXPECT_EQ(2, state.batchRequestCount);
    ASSERT_EQ(1u, state.cacheHitPathSamples.size());
    EXPECT_EQ(7u, state.cacheHitPathSamples.front().requestId);
    EXPECT_EQ(-64, state.cacheHitPathSamples.front().masterToRtpErrorTokens);
    EXPECT_EQ(1, state.cacheHitPathWithoutMasterRequestCount);
    EXPECT_EQ(1, state.cacheHitMismatchRequestCount);
    EXPECT_EQ(64, state.cacheHitAbsoluteErrorTokenCount);
}

TEST_F(AgentCacheHitPathTest, agentSubmissionCarriesPredictionPresenceThroughCompletion)
{
    for (bool hasMasterPrediction : {false, true}) {
        SCOPED_TRACE(hasMasterPrediction);
        NaviSchedAgentConfig config;
        config.runtime.bizName = "cache_prediction_scope_biz";
        config.runtime.threadNum = 2;
        config.service.name = "cache_prediction_scope_test";
        config.service.enableKmon = false;
        config.service.enableSnapshot = false;
        config.service.waitNoQuery = false;
        config.service.gig.grpcPort = 0;
        NaviSchedAgent agent(config);
        ASSERT_TRUE(agent.init());
        agent.reportCacheUpdated(-1, 64, 1, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, 0, autil::TimeUtility::currentTime());
        NaviSchedBatchRequest request;
        request.requestId = 7;
        request.totalTokenCount = 128;
        request.blockSize = 64;
        request.hasMasterCachePrediction = hasMasterPrediction;
        request.predictedCacheHitTokenCount = 0;
        NaviSchedBatchPtr ready;
        ASSERT_TRUE(agent.addBatchRequest(request, 123, 1,
            [&](const NaviSchedBatchPtr &batch) { ready = batch; }));
        ASSERT_TRUE(ready);
        ASSERT_TRUE(ready->finishReporter);
        ASSERT_TRUE(ready->finishReporter->startBatch({7}));
        NaviSchedRequestStats actual;
        actual.requestId = 7;
        actual.totalTokenCount = 128;
        actual.blockSize = 64;
        actual.cacheHitTokenCount = 64;
        ASSERT_TRUE(ready->finishReporter->finishBatch({actual}));
        const auto stats = agent._impl->_agentBatchR->getCacheHitPathStats();
        EXPECT_EQ(hasMasterPrediction ? 1u : 0u, stats.requestCount);
        EXPECT_EQ(hasMasterPrediction ? 0u : 1u, stats.withoutMasterPredictionRequestCount);
        EXPECT_EQ(hasMasterPrediction ? 64u : 0u, stats.masterToRtpAbsoluteErrorTokens);
        EXPECT_EQ(0, agent._impl->getInflightRequestCount());
        agent.stop();
    }
}
} // namespace navi_sched
