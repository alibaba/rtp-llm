#include "aios/navi_sched/resource/AgentInstanceR.h"
#include "aios/navi_sched/resource/MasterStateR.h"
#include "aios/navi_sched/service/NaviSchedAgent.h"
#include "aios/navi_sched/service/NaviSchedClient.h"
#include "aios/navi_sched/service/NaviSchedMaster.h"
#include "autil/NetUtil.h"
#include "unittest/unittest.h"
#include <chrono>
#include <thread>

namespace navi_sched {
namespace {
template <typename Predicate>
bool waitFor(Predicate predicate)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
}

NaviSchedConfig makeServiceConfig()
{
    NaviSchedConfig config;
    config.enableKmon = false;
    config.enableSnapshot = false;
    config.waitNoQuery = false;
    config.gig.grpcIoThreadNum = 2;
    return config;
}
}

TEST(NaviSchedMasterDiscoveryTest, KeepsAddressesOnlyForLiveCollectorsOfTheSameBiz)
{
    const std::string biz = "discovery_lifetime_master";
    EXPECT_TRUE(AgentInstanceR::getMasterAddress(biz).empty());
    EXPECT_FALSE(AgentInstanceR::registerMasterAddress("", "127.0.0.1:1"));
    EXPECT_FALSE(AgentInstanceR::registerMasterAddress(biz, ""));
    auto oldCollector = AgentInstanceR::registerMasterAddress(biz, "127.0.0.1:1");
    auto newCollector = AgentInstanceR::registerMasterAddress(biz, "127.0.0.1:2");
    EXPECT_EQ("127.0.0.1:2", AgentInstanceR::getMasterAddress(biz));
    EXPECT_TRUE(AgentInstanceR::getMasterAddress("another_master").empty());
    oldCollector.reset();
    EXPECT_EQ("127.0.0.1:2", AgentInstanceR::getMasterAddress(biz));
    newCollector.reset();
    EXPECT_TRUE(AgentInstanceR::getMasterAddress(biz).empty());
    oldCollector = AgentInstanceR::registerMasterAddress(biz, "127.0.0.1:1");
    newCollector = AgentInstanceR::registerMasterAddress(biz, "127.0.0.1:2");
    newCollector.reset();
    EXPECT_EQ("127.0.0.1:1", AgentInstanceR::getMasterAddress(biz));
}

TEST(NaviSchedMasterDiscoveryTest, SchedulesThroughAgentWithoutMasterDiscovery)
{
    NaviSchedAgentConfig agentConfig;
    agentConfig.service = makeServiceConfig();
    agentConfig.runtime.bizName = "address_fallback_agent";
    agentConfig.runtime.threadNum = 4;
    NaviSchedAgent agent(agentConfig, 18000, "127.0.0.1", 1024);
    ASSERT_TRUE(agent.init());

    NaviSchedMasterConfig masterConfig;
    masterConfig.service = makeServiceConfig();
    masterConfig.runtime.bizName = "address_fallback_master";
    masterConfig.runtime.threadNum = 4;
    NaviSchedLocalNode agentNode;
    agentNode.bizName = agentConfig.runtime.bizName;
    agentNode.ip = autil::NetUtil::getBindIp();
    agentNode.grpcPort = agent.getGrpcPort();
    agentNode.supportHeartbeat = true;
    masterConfig.runtime.localNodes.emplace_back(agentNode);

    NaviSchedClientConfig clientConfig;
    clientConfig.service = makeServiceConfig();
    clientConfig.runtime.bizName = "address_fallback_client";
    clientConfig.runtime.threadNum = 4;
    clientConfig.masterBizName = masterConfig.runtime.bizName;
    clientConfig.enableSampleCollection = false;
    NaviSchedClient client(clientConfig);
    ASSERT_TRUE(client.init());
    EXPECT_FALSE(client.hasMasterBiz());

    NaviSchedMaster master(masterConfig);
    ASSERT_TRUE(master.init());
    ASSERT_TRUE(waitFor([&]() { return client.hasMasterBiz(); }));
    EXPECT_FALSE(client.hasDiscoveredMasterBiz(clientConfig.masterBizName));
    EXPECT_FALSE(client.hasMasterBiz("unrelated_master"));
    EXPECT_EQ(autil::NetUtil::getBindIp() + ":" + std::to_string(master.getGrpcPort()),
              AgentInstanceR::getMasterAddress(clientConfig.masterBizName));

    NaviSchedScheduleRequest request;
    request.requestId = 931;
    request.bizName = agentConfig.runtime.bizName;
    request.promptTokenCount = 1;
    request.timeoutMs = 2000;
    request.routeOnly = true;
    const auto invalidDirect = client.schedule(request, "", false, "invalid-address");
    EXPECT_EQ(navi::EC_ABORT, invalidDirect.errorCode);
    EXPECT_EQ(0u, master._masterStateR->getClientRequestCount());
    const auto result = client.schedule(request, "", false);
    EXPECT_EQ(navi::EC_NONE, result.errorCode) << result.errorMessage;
    EXPECT_EQ(1u, master._masterStateR->getClientRequestCount());

    // A discovered provider remains primary even when an Agent address exists.
    clientConfig.runtime.bizName = "discovered_master_client";
    NaviSchedLocalNode masterNode;
    masterNode.bizName = masterConfig.runtime.bizName;
    masterNode.ip = autil::NetUtil::getBindIp();
    masterNode.grpcPort = master.getGrpcPort();
    clientConfig.runtime.localNodes.emplace_back(masterNode);
    NaviSchedClient discoveredClient(clientConfig);
    ASSERT_TRUE(discoveredClient.init());
    ASSERT_TRUE(waitFor([&]() {
        return discoveredClient.hasDiscoveredMasterBiz(clientConfig.masterBizName);
    }));
    auto unusableFallback = AgentInstanceR::registerMasterAddress(
        clientConfig.masterBizName, "invalid-address");
    request.requestId = 932;
    const auto discoveredResult = discoveredClient.schedule(request, "", false);
    EXPECT_EQ(navi::EC_NONE, discoveredResult.errorCode) << discoveredResult.errorMessage;
    EXPECT_EQ(2u, master._masterStateR->getClientRequestCount());
    unusableFallback.reset();
    discoveredClient.stop();

    master.stop();
    ASSERT_TRUE(waitFor([&]() { return !client.hasMasterBiz(); }));
    EXPECT_TRUE(AgentInstanceR::getMasterAddress(clientConfig.masterBizName).empty());
    client.stop();
    agent.stop();
}
}
