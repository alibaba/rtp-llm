#include "aios/navi_sched/resource/AgentInstanceR.h"
#include "aios/navi_sched/data/ClientRequestToMasterData.h"
#include "aios/navi_sched/resource/ClientMasterAddressR.h"
#include "aios/navi_sched/graph/ClientMasterAddressGraph.h"
#include "aios/navi_sched/resource/MasterStateR.h"
#include "aios/navi_sched/resource/ReplayControlR.h"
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
    AgentInstanceR addresses;
    const std::string biz = "discovery_lifetime_master";
    EXPECT_TRUE(addresses.getMasterAddress(biz).empty());
    EXPECT_FALSE(addresses.registerMasterAddress("", "127.0.0.1:1"));
    EXPECT_FALSE(addresses.registerMasterAddress(biz, ""));
    auto oldCollector = addresses.registerMasterAddress(biz, "127.0.0.1:1");
    auto newCollector = addresses.registerMasterAddress(biz, "127.0.0.1:2");
    EXPECT_EQ("127.0.0.1:2", addresses.getMasterAddress(biz));
    EXPECT_TRUE(addresses.getMasterAddress("another_master").empty());
    oldCollector.reset();
    EXPECT_EQ("127.0.0.1:2", addresses.getMasterAddress(biz));
    newCollector.reset();
    EXPECT_TRUE(addresses.getMasterAddress(biz).empty());
    oldCollector = addresses.registerMasterAddress(biz, "127.0.0.1:1");
    newCollector = addresses.registerMasterAddress(biz, "127.0.0.1:2");
    newCollector.reset();
    EXPECT_EQ("127.0.0.1:1", addresses.getMasterAddress(biz));
}

TEST(NaviSchedMasterDiscoveryTest, IgnoresStaleAddressUpdatesAndOldStreamCleanup)
{
    ClientMasterAddressR address;
    auto oldGeneration = address.beginStream();
    MasterAddressData data;
    data.version = 2;
    data.address = "127.0.0.1:2";
    EXPECT_TRUE(address.update(oldGeneration, data));
    data.version = 1;
    data.address = "127.0.0.1:1";
    EXPECT_FALSE(address.update(oldGeneration, data));
    EXPECT_EQ("127.0.0.1:2", address.getAddress());
    auto newGeneration = address.beginStream();
    EXPECT_TRUE(address.update(newGeneration, data));
    address.clear(oldGeneration);
    EXPECT_EQ("127.0.0.1:1", address.getAddress());
    data.version = 3;
    EXPECT_FALSE(address.update(oldGeneration, data));
    data.version = 2;
    data.address.clear();
    EXPECT_TRUE(address.update(newGeneration, data));
    EXPECT_TRUE(address.getAddress().empty());
    address.clear(newGeneration);
    data.version = 3;
    data.address = "127.0.0.1:3";
    EXPECT_FALSE(address.update(newGeneration, data));
    EXPECT_TRUE(address.getAddress().empty());
}

TEST(NaviSchedMasterDiscoveryTest, ReplayDoesNotLaunchAnUnaddressedMasterGraph)
{
    NaviSchedClientConfig config;
    config.service = makeServiceConfig();
    config.masterBizName = "absent_replay_master";
    NaviSchedClient client(config);
    auto request = std::make_shared<ClientRequestToMasterData>();
    request->requestId = 1;
    request->bizName = "agent";
    client.scheduleReplayRequest(request, config.masterBizName, 100);
    EXPECT_EQ(1u, client._stoppedRequestCount.load());
    EXPECT_EQ(0u, client._scheduleCount.load());
    EXPECT_TRUE(client._activeReplayRequestIds.empty());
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
    clientConfig.localAgentBizName = agentConfig.runtime.bizName;
    clientConfig.localAgentAddress = "127.0.0.1:" + std::to_string(agent.getGrpcPort());
    clientConfig.enableSampleCollection = false;
    NaviSchedClient client(clientConfig);
    ASSERT_TRUE(client.init());
    EXPECT_FALSE(client.hasMasterBiz());

    NaviSchedMaster master(masterConfig);
    ASSERT_TRUE(master.init());
    ASSERT_TRUE(waitFor([&]() { return client.hasMasterBiz(); }));
    ASSERT_TRUE(waitFor([&]() { return !master._replayControlR->getHistory().empty(); }));
    EXPECT_FALSE(client.hasDiscoveredMasterBiz(clientConfig.masterBizName));
    EXPECT_FALSE(client.hasMasterBiz("unrelated_master"));
    EXPECT_EQ(autil::NetUtil::getBindIp() + ":" + std::to_string(master.getGrpcPort()),
              client.getAgentMasterAddress(clientConfig.masterBizName));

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
    MasterAddressData unusableAddress;
    unusableAddress.version = 1000000;
    unusableAddress.address = "invalid-address";
    discoveredClient._masterAddressGraph->stop();
    auto generation = discoveredClient._masterAddressR->beginStream();
    discoveredClient._masterAddressR->update(generation, unusableAddress);
    request.requestId = 932;
    const auto discoveredResult = discoveredClient.schedule(request, "", false);
    EXPECT_EQ(navi::EC_NONE, discoveredResult.errorCode) << discoveredResult.errorMessage;
    EXPECT_EQ(2u, master._masterStateR->getClientRequestCount());

    discoveredClient.stop();

    master.stop();
    ASSERT_TRUE(waitFor([&]() { return !client.hasMasterBiz(); }));
    EXPECT_TRUE(client.getAgentMasterAddress(clientConfig.masterBizName).empty());
    NaviSchedMaster replacement(masterConfig);
    ASSERT_TRUE(replacement.init());
    ASSERT_TRUE(waitFor([&]() { return client.hasMasterBiz(); }));
    ASSERT_TRUE(waitFor([&]() { return !replacement._replayControlR->getHistory().empty(); }));
    request.requestId = 933;
    EXPECT_EQ(navi::EC_NONE, client.schedule(request, "", false).errorCode);
    EXPECT_EQ(1u, replacement._masterStateR->getClientRequestCount());
    replacement.stop();
    ASSERT_TRUE(waitFor([&]() { return !client.hasMasterBiz(); }));
    client.stop();
    agent.stop();
}
}
