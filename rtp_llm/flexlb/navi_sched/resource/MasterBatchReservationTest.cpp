#include "aios/navi_sched/resource/MasterBatchReservation.h"
#include "unittest/unittest.h"
#include <limits>
namespace navi_sched {
namespace {
NaviSchedBlockHashesConstPtr hashes(std::initializer_list<uint64_t> values)
{ return std::make_shared<const NaviSchedBlockHashes>(values); }
MasterBatchReservation::Request makeRequest(uint64_t requestId, int64_t tokenCount,
    int64_t blockSize, int64_t hitTokens, NaviSchedBlockHashesConstPtr blockHashes,
    double predictedLatencyMs=0.0)
{ return {requestId,tokenCount,blockSize,hitTokens,std::move(blockHashes),predictedLatencyMs}; }
class MasterBatchReservationTest : public TESTBASE {};
TEST_F(MasterBatchReservationTest, testRejectsInvalidInitialization)
{
    const NaviSchedCachePolicy policy{2, 1, false};
    const auto valid = makeRequest(1, 4, 2, 2, hashes({11, 12}));
    MasterBatchReservation reservation;
    EXPECT_FALSE(reservation.init(0, 100, 1.0, {valid}, &policy));
    EXPECT_FALSE(reservation.init(1, 0, 1.0, {valid}, &policy));
    EXPECT_FALSE(reservation.init(1, 100, -1.0, {valid}, &policy));
    EXPECT_FALSE(reservation.init(1, 100, 1.0, {}, &policy));

    auto duplicate = valid;
    EXPECT_FALSE(reservation.init(1, 100, 1.0, {valid, duplicate}, &policy));
    EXPECT_FALSE(reservation.init(1, 100, 1.0,
                                  {makeRequest(2, 4, 2, 5, hashes({11, 12}))}, &policy));
    EXPECT_FALSE(
        reservation.init(1, 100, 1.0, {makeRequest(2, 4, 2, 2, hashes({11}))}, &policy));
    EXPECT_FALSE(
        reservation.init(1, 100, 1.0, {makeRequest(2, 4, 2, 2, hashes({}))}, &policy));
}
TEST_F(MasterBatchReservationTest, testFailedInitializationIsAtomicAndCanBeRetried)
{
    MasterBatchReservation reservation;
    const auto maxLatency = std::numeric_limits<double>::max();
    EXPECT_FALSE(reservation.init(1, 100, 1.0,
                                  {makeRequest(1, 1, 1, 0, nullptr, maxLatency),
                                   makeRequest(2, 1, 1, 0, nullptr, maxLatency)},
                                  nullptr));
    EXPECT_EQ(0, reservation.getBatchId());
    EXPECT_EQ(0, reservation.getRequestCount());
    EXPECT_EQ(0, reservation.getWaitingRequestCount());
    const auto failedInflight = reservation.getUnreportedInflightStats();
    EXPECT_EQ(0, failedInflight.requestCount);
    EXPECT_DOUBLE_EQ(0.0, failedInflight.totalPredictedLatencyMs);

    ASSERT_TRUE(
        reservation.init(2, 200, 3.0, {makeRequest(3, 1, 1, 0, nullptr, 3.0)}, nullptr));
    EXPECT_EQ(2, reservation.getBatchId());
    EXPECT_EQ(1, reservation.getRequestCount());
    EXPECT_EQ(1, reservation.getWaitingRequestCount());
    const auto committedInflight = reservation.getUnreportedInflightStats();
    EXPECT_EQ(1, committedInflight.requestCount);
    EXPECT_DOUBLE_EQ(3.0, committedInflight.totalPredictedLatencyMs);

    MasterBatchReservation capacityBoundary;
    std::vector<MasterBatchReservation::Request> requests;
    for (uint64_t id = 1; id <= RequestLatencyTracker::MAX_REQUEST_COUNT + 1; ++id) {
        requests.push_back(makeRequest(id, 1, 1, 0, nullptr, 1.0));
    }
    EXPECT_FALSE(capacityBoundary.init(3, 300, 1.0, requests, nullptr));
    EXPECT_EQ(0u, capacityBoundary.getRequestCount());
    EXPECT_EQ(0, capacityBoundary.getUnreportedInflightStats().requestCount);
    requests.pop_back();
    ASSERT_TRUE(capacityBoundary.init(4, 400, 1.0, std::move(requests), nullptr));
    EXPECT_EQ(RequestLatencyTracker::MAX_REQUEST_COUNT,
              capacityBoundary.getUnreportedInflightStats().requestCount);
    EXPECT_DOUBLE_EQ(
        RequestLatencyTracker::MAX_REQUEST_COUNT,
        capacityBoundary.getUnreportedInflightStats().totalPredictedLatencyMs);
}
TEST_F(MasterBatchReservationTest, testDefinitionEqualityIsExact)
{
    const NaviSchedCachePolicy policy{2, 1, false};
    const auto requests = std::vector<MasterBatchReservation::Request>{
        makeRequest(1, 4, 2, 2, hashes({11, 12})),
        makeRequest(2, 4, 2, 0, hashes({11, 13})),
    };
    auto makeReservation = [&](int64_t scheduleTimeUs, double predictedLatencyMs,
                               const std::vector<MasterBatchReservation::Request> &values,
                               const NaviSchedCachePolicy &cachePolicy) {
        MasterBatchReservation reservation;
        EXPECT_TRUE(reservation.init(7, scheduleTimeUs, predictedLatencyMs, values,
                                     &cachePolicy));
        return reservation;
    };

    auto original = makeReservation(100, 9.5, requests, policy);
    auto same = makeReservation(100, 9.5, requests, policy);
    EXPECT_TRUE(original.sameDefinition(same));

    auto nullHashes = std::vector<MasterBatchReservation::Request>{
        makeRequest(1, 1, 2, 0, nullptr),
    };
    auto emptyHashes = nullHashes;
    emptyHashes.front().blockHashes = hashes({});
    auto nullHashReservation = makeReservation(100, 9.5, nullHashes, policy);
    auto emptyHashReservation = makeReservation(100, 9.5, emptyHashes, policy);
    EXPECT_TRUE(nullHashReservation.sameDefinition(emptyHashReservation));

    auto changedTime = makeReservation(101, 9.5, requests, policy);
    EXPECT_FALSE(original.sameDefinition(changedTime));
    auto changedLatency = makeReservation(100, 9.6, requests, policy);
    EXPECT_FALSE(original.sameDefinition(changedLatency));
    auto changedRequests = requests;
    changedRequests[1].blockHashes = hashes({11, 14});
    auto changedHash = makeReservation(100, 9.5, changedRequests, policy);
    EXPECT_FALSE(original.sameDefinition(changedHash));
    const NaviSchedCachePolicy changedPolicy{2, 2, false};
    auto differentPolicy = makeReservation(100, 9.5, requests, changedPolicy);
    EXPECT_FALSE(original.sameDefinition(differentPolicy));
}
TEST_F(MasterBatchReservationTest, testAcceptedWorkloadDoesNotAcknowledgeBatchReady)
{
    MasterBatchReservation reservation;
    ASSERT_TRUE(reservation.init(101, 1, 10.0,
                                 {makeRequest(1, 32, 16, 0, hashes({11, 12}), 10.0),
                                  makeRequest(2, 32, 16, 0, hashes({11, 12}), 10.0)},
                                 nullptr));
    ASSERT_TRUE(reservation.markAcceptedWorkloadReported(1));
    EXPECT_TRUE(reservation.isAwaitingBatchReady(1));
    EXPECT_FALSE(reservation.isDispatchAcknowledged(1));
    EXPECT_EQ(1u, reservation.getWaitingRequestCount());
    EXPECT_EQ(1u, reservation.getDispatchedRequestCount());
    EXPECT_EQ(1, reservation.getWaitingFeatures().getBatchSize());
    EXPECT_EQ(32, reservation.getWaitingFeatures().getCacheMissTokenCount());
    ASSERT_TRUE(reservation.markAcceptedWorkloadReported(1));
    EXPECT_EQ(1, reservation.getWaitingFeatures().getBatchSize());
    MasterBatchReservation restored;
    ASSERT_TRUE(restored.restoreReplayState(reservation.makeReplayState()));
    EXPECT_TRUE(restored.isAwaitingBatchReady(1));
    EXPECT_EQ(1, restored.getWaitingFeatures().getBatchSize());
    NaviSchedLocalBatchInfo ready;
    ready.scheduleBatchId = 101;
    ready.localBatchId = 7;
    ready.requestCount = 1;
    ready.requestIds = {1};
    std::vector<uint64_t> acknowledged;
    ASSERT_TRUE(restored.acknowledgeDispatch(ready, acknowledged));
    EXPECT_EQ(std::vector<uint64_t>({1}), acknowledged);
    EXPECT_FALSE(restored.isAwaitingBatchReady(1));
    ASSERT_TRUE(restored.acknowledgeDispatch(ready, acknowledged));
    EXPECT_TRUE(acknowledged.empty());
    MasterBatchReservation::Transition transition;
    ASSERT_TRUE(reservation.markFailed(1, transition));
    EXPECT_FALSE(reservation.isAwaitingBatchReady(1));
    EXPECT_EQ(1u, reservation.getFailedRequestCount());
    EXPECT_EQ(1u, reservation.getWaitingRequestCount());
}

} // namespace
} // namespace navi_sched
