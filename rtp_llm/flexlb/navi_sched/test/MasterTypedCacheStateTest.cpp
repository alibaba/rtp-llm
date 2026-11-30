#include "aios/navi_sched/resource/MasterStateR.h"
#include "aios/navi_sched/resource/MasterLatencyModelR.h"
#include "aios/navi_sched/data/AgentCacheToMasterData.h"
#include "aios/navi_sched/data/AgentUpdateToMasterData.h"
#include "aios/navi_sched/data/NaviSchedAgentEvent.h"
#include "aios/navi_sched/scheduler/ScheduleContextInternal.h"
#include "unittest/unittest.h"
#include <algorithm>
using namespace navi_sched;
class MasterTypedCacheStateTest : public TESTBASE {};
namespace {
using Type = NaviSchedCacheKeyType;
class Master : public MasterStateR {
public:
    Master()
    {
        _pendingCacheR__ = &pending;
        _masterLatencyModelR__ = &models;
    }
    MasterPendingCacheR pending;
    MasterLatencyModelR models;
};
AgentUpdateToMasterDataPtr snapshot(Type type, uint64_t hash, uint64_t revision = 1)
{
    auto report = std::make_shared<AgentUpdateToMasterData>();
    report->event = NaviSchedAgentEvent::CACHE_UPDATED;
    report->eventTimeUs = 1;
    auto &cache = report->cache;
    cache = std::make_shared<AgentCacheToMasterData>();
    cache->cacheKeyType = type;
    cache->fullSnapshot = true;
    cache->blockSize = 256;
    cache->linearStep = 1;
    cache->hybridTailRequired = 0;
    cache->addedBlockHashes =
        std::make_shared<const NaviSchedBlockHashes>(NaviSchedBlockHashes{hash});
    cache->revision = revision;
    cache->cachedBlockCount = 1;
    cache->hashChecksum = hash;
    cache->fullReadyBlockCount = 0;
    cache->tailReadyBlockCount = 0;
    return report;
}
NaviSchedScheduleRequest request(uint64_t first)
{
    NaviSchedScheduleRequest q;
    q.blockSize = 256;
    q.promptTokenCount = 512;
    q.blockHashes =
        std::make_shared<const NaviSchedBlockHashes>(NaviSchedBlockHashes{first, 99});
    return q;
}
}
TEST_F(MasterTypedCacheStateTest, identicalRevisionDifferentTypesDoNotConflict)
{
    Master master;
    auto node = master.createAgent("node", "biz", "", 100);
    ASSERT_TRUE(master.reportAgent(node, snapshot(Type::BLOCK_POOL, 11)));
    auto external = snapshot(Type::V6D, 22);
    external->cache->totalBlocks = 900;
    ASSERT_TRUE(master.reportAgent(node, external));
    EXPECT_EQ(1, node->getCachedBlockCount());
    EXPECT_EQ(1, node->getCachedBlockCount(Type::V6D));
    EXPECT_EQ(11, node->getCacheSyncStats().masterHashChecksum);
    EXPECT_EQ(22, node->getCacheSyncStats(Type::V6D).masterHashChecksum);
    EXPECT_EQ(100, node->getInfo().totalBlocks);
    // The typed view stays independent; the request view includes its external suffix.
    EXPECT_EQ(1, node->getCacheMatchBreakdown(request(22), Type::V6D).matchedBlockCount);
    EXPECT_EQ(1, node->getCacheMatchBreakdown(request(22)).matchedBlockCount);
}
TEST_F(MasterTypedCacheStateTest, conflictAndResyncCannotInvalidateOtherType)
{
    Master master;
    auto node = master.createAgent("node", "biz", "", 100);
    ASSERT_TRUE(master.reportAgent(node, snapshot(Type::BLOCK_POOL, 11)));
    ASSERT_TRUE(master.reportAgent(node, snapshot(Type::V6D, 22)));
    bool resync = false;
    EXPECT_FALSE(master.reportAgent(node, snapshot(Type::V6D, 33), &resync));
    EXPECT_TRUE(resync);
    EXPECT_FALSE(node->getCacheSyncStats(Type::V6D).cacheStateReady);
    EXPECT_TRUE(node->getCacheSyncStats().cacheStateReady);
    EXPECT_EQ(1, node->getCacheSyncStats(Type::V6D).stateMismatchCount);
    EXPECT_EQ(0, node->getCacheSyncStats().stateMismatchCount);
    ASSERT_TRUE(master.reportAgent(node, snapshot(Type::V6D, 33, 2)));
    EXPECT_EQ(33, node->getCacheSyncStats(Type::V6D).masterHashChecksum);
    EXPECT_EQ(11, node->getCacheSyncStats().masterHashChecksum);
}
TEST_F(MasterTypedCacheStateTest, resetClearsBothPhysicalAndPendingStates)
{
    Master master;
    auto node = master.createAgent("node", "biz", "", 100);
    ASSERT_TRUE(master.reportAgent(node, snapshot(Type::BLOCK_POOL, 11)));
    ASSERT_TRUE(master.reportAgent(node, snapshot(Type::V6D, 22)));
    NaviSchedPendingCacheReservation r;
    r.batchId = 7;
    r.scheduleBatchId = 7;
    r.fullReadyBlockHashes = {11};
    auto id = node->getInfo().agentIdHash;
    ASSERT_TRUE(master.pending.updateScheduled(id, r));
    ASSERT_TRUE(master.pending.updateScheduled(id, r, Type::V6D));
    ASSERT_TRUE(master.resetAgentInstance("node"));
    EXPECT_EQ(0, node->getCachedBlockCount());
    EXPECT_EQ(0, node->getCachedBlockCount(Type::V6D));
    EXPECT_EQ(0, master.pending.getStats(id).batchCount);
    EXPECT_EQ(0, master.pending.getStats(id, Type::V6D).batchCount);
    EXPECT_FALSE(node->getCacheSyncStats().cacheStateReady);
    EXPECT_FALSE(node->getCacheSyncStats(Type::V6D).cacheStateReady);
}
TEST_F(MasterTypedCacheStateTest, invalidTypeNeverAliasesBlockPool)
{
    Master master;
    auto node = master.createAgent("node", "biz", "", 100);
    ASSERT_TRUE(master.reportAgent(node, snapshot(Type::BLOCK_POOL, 11)));
    const auto invalid = static_cast<Type>(99);
    auto update = snapshot(invalid, 33);
    EXPECT_FALSE(master.reportAgent(node, update));
    EXPECT_EQ(0, node->getCachedBlockCount(invalid));
    EXPECT_EQ(0, node->getCacheSyncStats(invalid).masterCachedBlockCount);
    NaviSchedCachePolicy policy;
    EXPECT_FALSE(node->getCachePolicy(policy, invalid));
    EXPECT_FALSE(node->getCacheMatchBreakdown(request(11), invalid).valid);
    EXPECT_EQ(11, node->getCacheSyncStats().masterHashChecksum);
}
