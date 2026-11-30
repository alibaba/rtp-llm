#include "aios/navi_sched/common/NaviSchedPrefillCompletionScope.h"
#include "unittest/unittest.h"

#include <limits>
#include <chrono>
#include <iostream>

namespace navi_sched {
namespace {
NativePrefillStepRequest member(uint64_t id, int64_t h, int64_t n, bool reported = false)
{
    return {id, {h + n, h, 0}, false, reported};
}
NaviSchedLatencyFeatures original()
{
    NaviSchedLatencyFeatures f;
    EXPECT_TRUE(f.appendCapacitySplitAggregate(200, 4, 2000, 4000, 8000000, 2000000,
                                               3, 3000, 5000, 9000000, 3000000));
    EXPECT_TRUE(f.appendRunningElapsedTimeMs(12.0));
    EXPECT_TRUE(f.appendPrecedingRequestCount(6));
    NaviSchedExpectedKVWorkload expected;
    expected.running[0] = 0.5;
    EXPECT_TRUE(f.setExpectedKVWorkload(expected));
    return f;
}
TPUPrefillPP4ForecastDispatch step(int64_t ordinal,
                                 std::vector<TPUPrefillPP4ForecastSpan> spans)
{
    return {ordinal, 0.0, true, std::move(spans), {}, {}};
}
} // namespace

TEST(NaviSchedPrefillCompletionScopeTest, RealForecastKeepsBothTargetsAndDropsLaterWork)
{
    TPUPrefillExecutionPolicyConfig policy;
    policy.pcpSize = 8; policy.interleaveSize = 256;
    policy.compileSizes = {256, 512, 1024};
    policy.maxScheduledTokens = 8192;
    policy.hashBlockSize = policy.schedulerBlockSize = 4096;
    TPUPrefillPP4State state;
    state.maxRunningRequestCount = 64; state.measuredForwardMs = 10.0;
    TPUPrefillPP4Request a, b, later;
    a.requestId = 1; a.contextTokens = 4096; a.remainingTokens = 1;
    a.owned = true; a.releaseSlotAfterPrefill = true;
    b = a; b.requestId = 2;
    later.requestId = 3; later.remainingTokens = 32768;
    later.readyTimeMs = 1.0; later.releaseSlotAfterPrefill = true;
    const TPUPrefillPP4Timing::Parameters weights{0, 10, 0, 0, 0, 0, 0, 0, 0};
    const auto forecast = TPUPrefillPP4Forecast::predict(
        state, {a, b, later}, policy, weights, 1000, true);
    ASSERT_GT(forecast.scheduledTokens.at(3), 0);
    auto f = original();
    ASSERT_TRUE(NaviSchedPrefillCompletionScope::replaceFeatures(
        f, {member(1, 4096, 1), member(2, 4096, 1), member(3, 0, 32768)},
        {}, forecast, {1, 2}));
    EXPECT_EQ(1, f.getBatchCount());
    EXPECT_EQ(2, f.getBatchSize());
    EXPECT_EQ(8192, f.getCacheHitTokenCount());
    EXPECT_EQ(2, f.getCacheMissTokenCount());
    EXPECT_EQ(0, f.getPrecedingRequestCount());
    EXPECT_EQ(0, f.getWaitingBatchSize());
    EXPECT_DOUBLE_EQ(12.0, f.getRunningElapsedTimeMs());
    EXPECT_FALSE(f.getExpectedKVWorkload());
}

TEST(NaviSchedPrefillCompletionScopeTest, IncludesObservedResultsAndPendingDispatch)
{
    NaviSchedNativePPState observation;
    NaviSchedNativePPSlot slot;
    slot.ordinal = 0; slot.spans = {{1, 100, 20}};
    observation.slots.push_back(slot);
    NaviSchedNativePPResult result; result.slotOrdinal = 0;
    observation.results.push_back(result);
    NaviSchedNativePPDecision pending; pending.spans = {{1, 120, 10}};
    observation.pendingDecision = pending;
    TPUPrefillPP4ForecastOutput forecast;
    forecast.consumedResults = {{0, 0}, {1, 10}, {2, 100}};
    forecast.dispatches = {step(2, {{1, 130, 20}, {2, 1000, 10}})};
    auto f = original();
    ASSERT_TRUE(NaviSchedPrefillCompletionScope::replaceFeatures(
        f, {member(1, 100, 50, true), member(2, 1000, 10)}, observation, forecast, {2}));
    EXPECT_EQ(3, f.getBatchCount());
    EXPECT_EQ(2, f.getBatchSize());
    EXPECT_EQ(1100, f.getCacheHitTokenCount());
    EXPECT_EQ(60, f.getCacheMissTokenCount());
    EXPECT_DOUBLE_EQ(2600, f.getCacheMissTokenSquareSum());
    EXPECT_DOUBLE_EQ(15000, f.getCacheHitMissTokenProductSum());
    EXPECT_EQ(1, f.getPrecedingRequestCount());
}

TEST(NaviSchedPrefillCompletionScopeTest, UnionsClippedIntervalsBeforeSquaringPerRequest)
{
    NaviSchedNativePPState observation;
    NaviSchedNativePPSlot slot; slot.ordinal = 0; slot.spans = {{1, 90, 15}};
    observation.slots.push_back(slot);
    NaviSchedNativePPResult result; result.slotOrdinal = 0;
    observation.results.push_back(result);
    TPUPrefillPP4ForecastOutput forecast;
    forecast.consumedResults = {{0, 0}, {1, 10}, {2, 20}};
    forecast.dispatches = {step(1, {{1, 103, 7}}), step(2, {{2, 200, 1}})};
    auto f = original();
    ASSERT_TRUE(NaviSchedPrefillCompletionScope::replaceFeatures(
        f, {member(1, 100, 10, true), member(2, 200, 1)}, observation, forecast, {2}));
    EXPECT_EQ(11, f.getCacheMissTokenCount());
    EXPECT_DOUBLE_EQ(101, f.getCacheMissTokenSquareSum());
    EXPECT_DOUBLE_EQ(1200, f.getCacheHitMissTokenProductSum());
}

TEST(NaviSchedPrefillCompletionScopeTest, IncompleteOrContradictoryInputsDoNotChangeFeatures)
{
    const auto checkRejected = [](const NaviSchedNativePPState &observation,
                                  const TPUPrefillPP4ForecastOutput &forecast,
                                  const std::vector<uint64_t> &targets) {
        auto f = original();
        const auto expected = f.getExpectedKVWorkload();
        EXPECT_FALSE(NaviSchedPrefillCompletionScope::replaceFeatures(
            f, {member(1, 100, 10)}, observation, forecast, targets));
        EXPECT_EQ(200, f.getBatchCount());
        EXPECT_EQ(7, f.getBatchSize());
        EXPECT_EQ(9000, f.getCacheMissTokenCount());
        EXPECT_EQ(6, f.getPrecedingRequestCount());
        EXPECT_EQ(expected, f.getExpectedKVWorkload());
    };
    TPUPrefillPP4ForecastOutput forecast;
    forecast.consumedResults = {{0, 10}};
    forecast.dispatches = {step(0, {{1, 100, 5}})};
    checkRejected({}, forecast, {1}); // Only half of the target completed.
    forecast.dispatches = {step(0, {{1, 100, 10}})};
    checkRejected({}, forecast, {1, 1});
    checkRejected({}, forecast, {2});
    forecast.consumedResults.push_back({0, 20});
    checkRejected({}, forecast, {1});
    forecast.consumedResults = {{0, 10}, {1, 20}}; // Unaccounted result.
    checkRejected({}, forecast, {1});
    forecast.consumedResults = {{0, 10}};
    forecast.dispatches = {step(0, {{2, 100, 10}})};
    checkRejected({}, forecast, {1});
    forecast.dispatches = {step(0, {{1, std::numeric_limits<int64_t>::max(), 1}})};
    checkRejected({}, forecast, {1});
    forecast.dispatches = {step(0, {{1, 100, 10}})};
    NaviSchedNativePPState observation;
    NaviSchedNativePPRequest request; request.requestId = 1;
    observation.requests.push_back(request);
    checkRejected(observation, forecast, {1});
}

TEST(NaviSchedPrefillCompletionScopeTest, OtherExecutionModelsKeepTheirFeatures)
{
    auto f = original();
    ASSERT_TRUE(f.appendRunningDecodeProgress(1, 20, 30));
    TPUPrefillPP4ForecastOutput forecast;
    forecast.consumedResults = {{0, 10}};
    forecast.dispatches = {step(0, {{1, 100, 10}})};
    EXPECT_FALSE(NaviSchedPrefillCompletionScope::replaceFeatures(
        f, {member(1, 100, 10)}, {}, forecast, {1}));
    EXPECT_EQ(1, f.getRunningDecodeRequestCount());
    EXPECT_EQ(20, f.getRunningDecodeGeneratedTokenCount());
    EXPECT_EQ(200, f.getBatchCount());
}

TEST(NaviSchedPrefillCompletionScopeTest, MeasuresConversionCostForQueuedPrefillWork)
{
    for (const int count : {4, 16, 64, 128}) {
        std::vector<NativePrefillStepRequest> requests;
        TPUPrefillPP4ForecastOutput forecast;
        int64_t ordinal = 0;
        for (int i = 1; i <= count; ++i) {
            requests.push_back(member(i, 4096, 16384, i != count));
            for (int chunk = 0; chunk < 4; ++chunk) {
                forecast.consumedResults.push_back({ordinal, double(ordinal)});
                forecast.dispatches.push_back(step(ordinal++,
                    {{uint64_t(i), 4096 + chunk * 4096, 4096}}));
            }
        }
        const auto base = original();
        std::vector<double> us;
        for (int rep = 0; rep < 9; ++rep) {
            const auto started = std::chrono::steady_clock::now();
            for (int iteration = 0; iteration < 200; ++iteration) {
                auto features = base;
                ASSERT_TRUE(NaviSchedPrefillCompletionScope::replaceFeatures(
                    features, requests, {}, forecast, {uint64_t(count)}));
                ASSERT_EQ(int64_t(count) * 16384, features.getCacheMissTokenCount());
                ASSERT_EQ(count - 1, features.getPrecedingRequestCount());
            }
            us.push_back(std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - started).count() / 200);
        }
        std::cout << "COMPLETED_WORK_SCOPE_BENCH {\"requests\":" << count
                  << ",\"steps\":" << ordinal << ",\"us\":[";
        for (size_t i = 0; i < us.size(); ++i) std::cout << (i ? "," : "") << us[i];
        std::cout << "]}" << std::endl;
    }
}

} // namespace navi_sched
