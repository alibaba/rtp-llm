#include "aios/navi_sched/graph/ClientGraphRunner.h"
#include "autil/DataBuffer.h"
#include "unittest/unittest.h"

namespace navi_sched {

TEST(ClientGraphRunnerTest, ForwardRequestRetainsCompletionAndRoutingMetadata)
{
    for (auto release : {NativePPPrefillSlotRelease::UNKNOWN,
                         NativePPPrefillSlotRelease::AFTER_PREFILL_RESULT,
                         NativePPPrefillSlotRelease::RETAINS_SLOT}) {
        auto request = std::make_shared<ClientRequestToMasterData>();
        request->bizName = "prefill";
        request->timeoutMs = 1234;
        request->promptTokenCount = 8193;
        request->explicitCacheCheckpointPosition = 4096;
        request->nativePrefillSlotRelease = release;
        request->blockSize = 4096;
        request->requestId = 42;
        request->collectReplay = true;
        request->routeOnly = false;
        request->blockHashes = std::make_shared<NaviSchedBlockHashes>();
        request->forwardPayload = std::string("data\0wire", 9);
        const auto master = ClientGraphRunner::withoutForwardPayload(request);
        ASSERT_TRUE(master);
        EXPECT_NE(request.get(), master.get());
        EXPECT_EQ(release, master->nativePrefillSlotRelease);
        EXPECT_EQ(request->version, master->version);
        EXPECT_EQ(request->bizName, master->bizName);
        EXPECT_EQ(request->timeoutMs, master->timeoutMs);
        EXPECT_EQ(request->promptTokenCount, master->promptTokenCount);
        EXPECT_EQ(request->explicitCacheCheckpointPosition,
                  master->explicitCacheCheckpointPosition);
        EXPECT_EQ(request->blockSize, master->blockSize);
        EXPECT_EQ(request->requestId, master->requestId);
        EXPECT_EQ(request->collectReplay, master->collectReplay);
        EXPECT_EQ(request->routeOnly, master->routeOnly);
        EXPECT_EQ(request->blockHashes, master->blockHashes);
        EXPECT_TRUE(master->forwardPayload.empty());
        EXPECT_EQ(std::string("data\0wire", 9), request->forwardPayload);
        EXPECT_EQ(release, request->nativePrefillSlotRelease);
        autil::DataBuffer output;
        master->serialize(output);
        autil::DataBuffer input(output.getData(), output.getDataLen());
        ClientRequestToMasterData restored;
        restored.deserialize(input);
        EXPECT_EQ(release, restored.nativePrefillSlotRelease);
        EXPECT_EQ(master->requestId, restored.requestId);
        EXPECT_TRUE(restored.forwardPayload.empty());
    }
}

TEST(ClientGraphRunnerTest, EmptyBodyAndNullKeepOriginalIdentity)
{
    EXPECT_FALSE(ClientGraphRunner::withoutForwardPayload(nullptr));
    auto request = std::make_shared<ClientRequestToMasterData>();
    request->nativePrefillSlotRelease = NativePPPrefillSlotRelease::AFTER_PREFILL_RESULT;
    EXPECT_EQ(request.get(), ClientGraphRunner::withoutForwardPayload(request).get());
}

} // namespace navi_sched
