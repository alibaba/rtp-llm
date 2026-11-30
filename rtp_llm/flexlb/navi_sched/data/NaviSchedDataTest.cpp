#include "aios/navi_sched/data/AgentResponseToClientData.h"
#include "aios/navi_sched/data/AgentUpdateToMasterData.h"
#include "aios/navi_sched/data/ClientRequestToMasterData.h"
#include "autil/TimeUtility.h"
#include "unittest/unittest.h"
#include <limits>
using namespace navi_sched;
class NaviSchedDataTest : public TESTBASE {};
TEST_F(NaviSchedDataTest, testAgentUpdateReceiveTimingIsLocalAndMonotonic)
{
    AgentUpdateToMasterData input;
    input.event = NaviSchedAgentEvent::WORKLOAD_UPDATED;
    input.eventTimeUs = 123;
    input.workload = std::make_shared<NaviSchedWorkloadSnapshot>();
    input.workload->revision = 7;
    autil::DataBuffer original;
    input.serialize(original);
    input.deserializeBeginMonoUs = std::numeric_limits<int64_t>::max();
    input.deserializeEndMonoUs = std::numeric_limits<int64_t>::max();
    autil::DataBuffer traced;
    input.serialize(traced);
    ASSERT_EQ(std::string(original.getData(), original.getDataLen()),
              std::string(traced.getData(), traced.getDataLen()));

    AgentUpdateToMasterData output;
    const auto before = autil::TimeUtility::monotonicTimeUs();
    output.deserialize(traced);
    const auto after = autil::TimeUtility::monotonicTimeUs();
    EXPECT_LE(before, output.deserializeBeginMonoUs);
    EXPECT_LE(output.deserializeBeginMonoUs, output.deserializeEndMonoUs);
    EXPECT_LE(output.deserializeEndMonoUs, after);
    EXPECT_EQ(123, output.eventTimeUs);
    ASSERT_TRUE(output.workload);
    EXPECT_EQ(7, output.workload->revision);
}
TEST_F(NaviSchedDataTest, testAgentResponseBatchSerialize)
{
    AgentResponseToClientData input;
    input.requestId = 17;
    input.kind = AgentResponseKind::OUTPUT;
    input.frames = {std::string("frame\0one", 9), "frame-two"};
    input.terminal = true;
    input.requestTiming.batchWaitMs = 1.25;
    input.requestTiming.queueWaitMs = 2.5;
    input.requestTiming.executionLatencyMs = 3.75;

    autil::DataBuffer buffer;
    input.serialize(buffer);
    AgentResponseToClientData output;
    output.deserialize(buffer);

    ASSERT_EQ(17, output.requestId);
    ASSERT_EQ(AgentResponseKind::OUTPUT, output.kind);
    ASSERT_EQ(input.frames, output.frames);
    ASSERT_TRUE(output.terminal);
    ASSERT_TRUE(output.errorMessage.empty());
    ASSERT_DOUBLE_EQ(0.0, output.requestTiming.batchWaitMs);
    ASSERT_DOUBLE_EQ(0.0, output.requestTiming.queueWaitMs);
    ASSERT_DOUBLE_EQ(0.0, output.requestTiming.executionLatencyMs);
    ASSERT_TRUE(output.valid());
}
TEST_F(NaviSchedDataTest, testClientRequestKeepsBlockHashStorage)
{
    auto blockHashes = std::make_shared<const NaviSchedBlockHashes>(
        NaviSchedBlockHashes{11, UINT64_MAX});
    ClientRequestToMasterData request;
    request.requestId = 1;
    request.bizName = "biz";
    request.promptTokenCount = 32;
    request.blockHashes = blockHashes;
    ASSERT_EQ(blockHashes.get(), request.blockHashes.get());
    ASSERT_EQ(blockHashes->data(), request.blockHashes->data());
}
