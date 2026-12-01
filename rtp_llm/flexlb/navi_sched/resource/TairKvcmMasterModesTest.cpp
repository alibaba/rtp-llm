#include "aios/navi_sched/test/TairKvcmGrpcTestServer.h"
#include "aios/navi_sched/scheduler/TairKvcmGrpcProtocol.h"
#include "aios/navi_sched/graph/MasterScheduleGraph.h"
#include "aios/navi_sched/service/NaviSchedMaster.h"
#include "aios/navi_sched/kernel/MasterTairQueryKernel.h"
#include "aios/navi_sched/resource/MasterStateR.h"
#include "aios/navi_sched/resource/MasterScheduleR.h"
#include "aios/network/gig/multi_call/service/GrpcConnectionPool.h"
#include "aios/network/gig/multi_call/service/SearchServiceManager.h"
#include "aios/navi_sched/data/MasterResponseToClientData.h"
#include "navi/engine/NaviSnapshot.h"
#include "navi/engine/Biz.h"
#include "unittest/unittest.h"
#include "autil/EnvUtil.h"
#include <algorithm>
#include <condition_variable>

namespace navi_sched {
namespace {
class ReplyPipe : public navi::AsyncPipe {
public:
    ReplyPipe() : navi::AsyncPipe(nullptr, navi::AS_INDEPENDENT) {}
    navi::ErrorCode setData(const navi::DataPtr &data) override {
        std::lock_guard<std::mutex> lock(mutex);
        reply = std::dynamic_pointer_cast<MasterResponseToClientData>(data);
        condition.notify_all(); return navi::EC_NONE;
    }
    navi::ErrorCode setEof() override { return navi::EC_NONE; }
    MasterResponseToClientDataPtr wait() {
        std::unique_lock<std::mutex> lock(mutex);
        if (!condition.wait_for(lock, std::chrono::seconds(5), [&] { return bool(reply); })) return {};
        return reply;
    }
    std::mutex mutex; std::condition_variable condition; MasterResponseToClientDataPtr reply;
};
bool addNode(MasterStateR &state)
{
    if (!state.registerAgent("agent_mode_test", "model_biz", "127.0.0.1:19000", 100)) return false;
    auto handshake = std::make_shared<AgentUpdateToMasterData>();
    handshake->event = NaviSchedAgentEvent::AGENT_HANDSHAKE;
    handshake->control = std::make_shared<AgentControlToMasterData>();
    handshake->control->agentStartTimeUs = 100;
    handshake->control->serverInfo.ip = "127.0.0.1"; handshake->control->serverInfo.port = 18000;
    handshake->requestEvent = std::make_shared<AgentRequestEventToMasterData>();
    if (!state.reportAgent("agent_mode_test", handshake)) return false;
    auto cache = std::make_shared<AgentUpdateToMasterData>(); cache->event = NaviSchedAgentEvent::CACHE_UPDATED;
    cache->cache = std::make_shared<AgentCacheToMasterData>();
    cache->cache->blockSize = 256; cache->cache->linearStep = 1; cache->cache->hybridTailRequired = 0;
    cache->cache->revision = 1; cache->cache->fullSnapshot = true;
    cache->cache->cachedBlockCount = 0; cache->cache->fullReadyBlockCount = 0; cache->cache->tailReadyBlockCount = 0;
    cache->cache->addedBlockHashes = std::make_shared<const NaviSchedBlockHashes>();
    cache->cache->addedFullReadyBlockHashes = std::make_shared<const NaviSchedBlockHashes>();
    cache->cache->addedTailReadyBlockHashes = std::make_shared<const NaviSchedBlockHashes>();
    if (!state.reportAgent("agent_mode_test", cache)) return false;
    auto pending = std::make_shared<AgentUpdateToMasterData>(); pending->event = NaviSchedAgentEvent::PENDING_CACHE_UPDATED;
    pending->pendingCache = std::make_shared<AgentPendingCacheToMasterData>(); pending->pendingCache->fullSnapshot = true;
    return state.reportAgent("agent_mode_test", pending);
}
}
class TairKvcmMasterModesTest : public TESTBASE {};

TEST_F(TairKvcmMasterModesTest, graphIncludesQueryOnlyWhenEnabledAndUsesCommonPrepare)
{
    for (bool enabled : {false, true}) {
        auto graph = MasterScheduleGraph::buildGraph("master_biz", "{}", "navi_sched.cost_scheduler_k", "{}", 1, enabled);
        ASSERT_TRUE(graph); size_t queries = 0, prepares = 0, contexts = 0;
        for (const auto &subgraph : graph->sub_graphs()) for (const auto &node : subgraph.nodes()) {
            queries += node.kernel_name() == MasterTairQueryKernel::KERNEL_ID;
            prepares += node.kernel_name() == "navi_sched.master_schedule_prepare_k";
            contexts += node.kernel_name() == "navi_sched.master_schedule_context_k";
        }
        EXPECT_EQ(enabled ? 1u : 0u, queries); EXPECT_EQ(1u, prepares); EXPECT_EQ(1u, contexts);
    }
}

TEST_F(TairKvcmMasterModesTest, actualMasterSchedulesWhenQueryIsDisabledOrHasNoNativeCapability)
{
    for (size_t unaryThreads : {size_t(0), size_t(2), size_t(4)}) {
        const bool enabled = unaryThreads != 0;
        SCOPED_TRACE(unaryThreads);
        NaviSchedMasterConfig config;
        config.service.name = enabled ? "master_tair_enabled_mode" : "master_tair_disabled_mode";
        config.service.enableKmon = false; config.service.enableSnapshot = false;
        config.service.waitNoQuery = false; config.service.gig.grpcPort = 0;
        config.runtime.bizName = "master_biz"; config.runtime.threadNum = 2; config.runtime.queueSize = 100;
        config.maxWaitScheduleCount = 1; config.maxWaitScheduleTimeMs = 1000;
        config.schedulerName = "cost";
        config.tairKvcmConfig = !enabled ? "{}" : unaryThreads == 2
            ? R"({"address":"127.0.0.1","port":1,"discovery":{"type":"direct"},"thread_num":2})"
            : R"({"address":"127.0.0.1","port":1,"discovery":{"type":"direct"}})";
        NaviSchedMaster master(config); ASSERT_TRUE(master.init());
        EXPECT_EQ(enabled, master._tairQueryEnabled);
        ASSERT_TRUE(master._masterStateR); ASSERT_TRUE(addNode(*master._masterStateR));
        for (uint64_t id : {1, 2}) {
            auto request = std::make_shared<ClientRequestToMasterData>(); request->requestId = id;
            request->bizName = "model_biz"; request->promptTokenCount = 512; request->blockSize = 256;
            request->blockHashes = std::make_shared<const NaviSchedBlockHashes>(NaviSchedBlockHashes{11, 22});
            request->timeoutMs = 5000; request->routeOnly = true;
            auto pipe = std::make_shared<ReplyPipe>(); ASSERT_TRUE(master._masterScheduleR->submit(request, pipe));
            auto reply = pipe->wait(); ASSERT_TRUE(reply);
            EXPECT_EQ("127.0.0.1:18000", reply->target.address);
            EXPECT_EQ("127.0.0.1:19000", reply->target.agentAddress);
            EXPECT_EQ(0, reply->predictedCacheHitTokenCount); EXPECT_NE("master_restarting", reply->reason);
        }
        {
            // createResource/runGraph delegate through Navi's configuration wrapper.
            // Inspect the actual runtime, not the wrapper's bootstrap-only snapshot.
            auto runtime = master.getNavi();
            while (auto real = runtime->getRealNavi()) runtime = std::move(real);
            auto snapshot = runtime->getSnapshot(); ASSERT_TRUE(snapshot);
            const auto bizNames = snapshot->getBizList();
            ASSERT_NE(bizNames.end(), std::find(bizNames.begin(), bizNames.end(), master._masterBizName));
            auto biz = snapshot->_bizManager->getBiz(nullptr, master._masterBizName);
            ASSERT_TRUE(biz);
            navi::ResourceMapPtr resources; ASSERT_TRUE(biz->getResourceMap(1, 0, resources)); ASSERT_TRUE(resources);
            EXPECT_EQ(enabled ? 1u : 0u, resources->getMap().count(MasterTairQueryR::RESOURCE_ID));
            EXPECT_EQ(enabled ? 1u : 0u, resources->getMap().count(TairKvcmGrpcClientR::RESOURCE_ID));
            const auto gigIt = resources->getMap().find(navi::GigClientR::RESOURCE_ID);
            ASSERT_NE(resources->getMap().end(), gigIt);
            const auto gig = std::dynamic_pointer_cast<navi::GigClientR>(gigIt->second); ASSERT_TRUE(gig);
            const auto unary = gig->getSearchService()->getSearchServiceManager()
                ->getConnectionManager()->getConnectionPool(multi_call::MC_PROTOCOL_GRPC);
            EXPECT_EQ(enabled, bool(unary));
            if (enabled) {
                auto resource = std::dynamic_pointer_cast<TairKvcmGrpcClientR>(resources->getMap().at(TairKvcmGrpcClientR::RESOURCE_ID));
                ASSERT_TRUE(resource); EXPECT_TRUE(resource->_transportReady);
                const auto pool = std::dynamic_pointer_cast<multi_call::GrpcConnectionPool>(
                    resource->_gigClientR->getSearchService()->getSearchServiceManager()
                        ->getConnectionManager()->getConnectionPool(multi_call::MC_PROTOCOL_GRPC));
                ASSERT_TRUE(pool); EXPECT_EQ(unaryThreads, pool->_worker->_completionQueues.size());
                EXPECT_TRUE(pool->_connectionMap.empty()); // No V6D capability, no RPC.
            }
        } // Release the inspected snapshot before stop waits for its readers.
        master.stop();
    }
}

TEST_F(TairKvcmMasterModesTest, unifiedTairCheckpointHitReachesActualClientReply)
{
    for (bool audit : {false, true}) {
        SCOPED_TRACE(audit);
        namespace wire = kv_cache_manager::proto::meta;
        test::KvcmGrpcMock *serverPtr = nullptr;
        std::atomic<size_t> lookups{0};
        test::KvcmGrpcMock server([&](const std::string &method, const std::string &payload) {
            if (method == TAIR_KVCM_GRPC_GET_CLUSTER_INFO) {
                wire::GetClusterInfoResponse reply;
                reply.mutable_header()->mutable_status()->set_code(wire::OK);
                reply.mutable_leader_endpoint()->set_host("127.0.0.1");
                reply.mutable_leader_endpoint()->set_meta_rpc_port(serverPtr->port);
                return test::KvcmGrpcMock::Reply{reply.SerializeAsString(), grpc::Status::OK};
            }
            wire::GetCacheLocationsByBackendRequest query;
            if (!query.ParseFromString(payload)) throw std::runtime_error("bad lookup");
            wire::GetCacheLocationsByBackendResponse reply;
            reply.mutable_header()->mutable_status()->set_code(wire::OK);
            for (int i = 0; i < query.block_keys_size(); ++i) {
                auto location = reply.add_key_locations()->add_locations();
                location->set_type(wire::ST_TAIRMEMPOOL);
                auto spec = location->add_location_specs();
                spec->set_name(query.location_spec_names(i));
                spec->set_uri("pace://loopback/remote");
            }
            ++lookups;
            return test::KvcmGrpcMock::Reply{reply.SerializeAsString(), grpc::Status::OK};
        });
        serverPtr = &server;
        NaviSchedMasterConfig config;
        config.service.name = audit ? "unified_tair_checkpoint_on" : "unified_tair_checkpoint_off";
        config.service.logFileName = autil::EnvUtil::getEnv("TEST_UNDECLARED_OUTPUTS_DIR", std::string(".")) + (audit ? "/unified_tair_checkpoint_on.log" : "/unified_tair_checkpoint_off.log");
        config.service.enableKmon = config.service.enableSnapshot = config.service.waitNoQuery = false;
        config.service.gig.grpcPort = 0;
        config.runtime.bizName = "master_biz"; config.runtime.threadNum = 2; config.runtime.queueSize = 100;
        config.maxWaitScheduleCount = 1; config.maxWaitScheduleTimeMs = 1000; config.schedulerName = "cost";
        config.tairKvcmConfig = "{\"address\":\"127.0.0.1\",\"port\":" + std::to_string(server.port) +
            ",\"discovery\":{\"type\":\"direct\"}}";
        config.schedulerConfig = audit ? R"({"tair_query_audit_enabled":true})" : "{}";
        NaviSchedMaster master(config); ASSERT_TRUE(master.init());
        auto &state = *master._masterStateR;
        ASSERT_TRUE(state.registerAgent("unified_tair_agent", "model_biz", "127.0.0.1:19000", 100));
        auto sent = std::make_shared<AgentUpdateToMasterData>();
        sent->event = NaviSchedAgentEvent::AGENT_HANDSHAKE;
        sent->control = std::make_shared<AgentControlToMasterData>();
        auto &control = *sent->control;
        control.agentStartTimeUs = 100;
        control.serverInfo.ip = "127.0.0.1"; control.serverInfo.port = 18000;
        control.pdSeparated = control.unifiedLatencyPrediction = true;
        sent->workload = std::make_shared<NaviSchedWorkloadSnapshot>();
        sent->workload->revision = 1; sent->workload->eventTimeUs = 100;
        sent->workload->prefillCapacitySplit = true; sent->workload->maxRunningRequestCount = 256;
        ASSERT_TRUE(sent->workload->valid());
        control.tairKvcmConfig.managerEndpoint = "http://127.0.0.1:1";
        control.tairKvcmConfig.instanceId = "unified_checkpoint_64";
        control.tairKvcmConfig.hashBlockSize = 64; control.tairKvcmConfig.nodeCount = 1;
        for (int groupId = 0; groupId < 2; ++groupId) {
            NaviSchedTairKvcmGroupConfig group;
            group.groupId = groupId; group.hashBlockScale = 2; group.tail = groupId == 1;
            group.objectSizeBytes = 4096; group.locationSpecNames = {"group" + std::to_string(groupId)};
            control.tairKvcmConfig.groups.push_back(group);
        }
        sent->requestEvent = std::make_shared<AgentRequestEventToMasterData>();
        sent->requestEvent->inflightStatsRevision = 1;
        ASSERT_TRUE(sent->valid());
        // Exercise the real typed handshake codec, with geometry and Native9 both OFF.
        autil::DataBuffer buffer; sent->serialize(buffer);
        auto received = std::make_shared<AgentUpdateToMasterData>(); received->deserialize(buffer);
        ASSERT_TRUE(received->valid());
        EXPECT_EQ(0, received->control->prefillExecutionPolicy.schedulerBlockSize);
        EXPECT_FALSE(received->control->executionGeometryEnabled);
        EXPECT_EQ(0, received->control->nativePrefillPipelineStages);
        ASSERT_TRUE(state.reportAgent("unified_tair_agent", received));
        auto cache = std::make_shared<AgentUpdateToMasterData>(); cache->event = NaviSchedAgentEvent::CACHE_UPDATED;
        cache->cache = std::make_shared<AgentCacheToMasterData>();
        cache->cache->blockSize = 64; cache->cache->linearStep = 1; cache->cache->hybridTailRequired = 0;
        cache->cache->revision = 1; cache->cache->fullSnapshot = true;
        cache->cache->cachedBlockCount = cache->cache->fullReadyBlockCount = cache->cache->tailReadyBlockCount = 0;
        cache->cache->addedBlockHashes = std::make_shared<const NaviSchedBlockHashes>();
        cache->cache->addedFullReadyBlockHashes = std::make_shared<const NaviSchedBlockHashes>();
        cache->cache->addedTailReadyBlockHashes = std::make_shared<const NaviSchedBlockHashes>();
        ASSERT_TRUE(state.reportAgent("unified_tair_agent", cache));
        auto v6dCache = std::make_shared<AgentUpdateToMasterData>();
        v6dCache->event = NaviSchedAgentEvent::CACHE_UPDATED;
        v6dCache->cache = std::make_shared<AgentCacheToMasterData>(*cache->cache);
        cache = std::move(v6dCache);
        cache->cache->cacheKeyType = NaviSchedCacheKeyType::V6D;
        cache->cache->linearStep = 2; cache->cache->hybridTailRequired = 1;
        ASSERT_TRUE(state.reportAgent("unified_tair_agent", cache));
        auto pending = std::make_shared<AgentUpdateToMasterData>(); pending->event = NaviSchedAgentEvent::PENDING_CACHE_UPDATED;
        pending->pendingCache = std::make_shared<AgentPendingCacheToMasterData>(); pending->pendingCache->fullSnapshot = true;
        ASSERT_TRUE(state.reportAgent("unified_tair_agent", pending));
        auto request = std::make_shared<ClientRequestToMasterData>();
        request->requestId = 101; request->bizName = "model_biz"; request->promptTokenCount = 192;
        request->blockSize = 64; request->explicitCacheCheckpointPosition = 130;
        request->blockHashes = std::make_shared<const NaviSchedBlockHashes>(NaviSchedBlockHashes{11, 22});
        request->timeoutMs = 5000; request->routeOnly = true;
        const auto nodes = state.getNodeStates();
        ASSERT_EQ(1u, nodes.size());
        NaviSchedCachePolicy policy;
        ASSERT_TRUE(nodes.front()->getCachePolicy(policy, NaviSchedCacheKeyType::V6D));
        EXPECT_EQ(64, policy.blockSize);
        EXPECT_EQ(2, policy.linearStep);
        NaviSchedExternalCacheReadyBlocks ready;
        ready.full = {11, 22}; ready.tail = {22};
        NaviSchedScheduleItem item; item.request = MasterStateR::makeScheduleRequest(*request);
        std::vector<TPUPrefillRequestInput> directInputs;
        ASSERT_TRUE(nodes.front()->getExecutionCacheInputs({item}, directInputs, nullptr, nullptr, &ready, false));
        ASSERT_EQ(1u, directInputs.size());
        EXPECT_EQ(128, directInputs.front().computedTokens);
        auto pipe = std::make_shared<ReplyPipe>(); ASSERT_TRUE(master._masterScheduleR->submit(request, pipe));
        auto reply = pipe->wait();
        EXPECT_EQ(1u, lookups.load());
        ASSERT_TRUE(reply);
        EXPECT_EQ("127.0.0.1:18000", reply->target.address);
        EXPECT_EQ(128, reply->predictedCacheHitTokenCount);
        EXPECT_NE("master_restarting", reply->reason);
        master.stop();
    }
}


TEST_F(TairKvcmMasterModesTest, queryAuditDefaultsOffAndUpdatesWithoutChangingAgentConfig)
{
    SchedulerConfigR::Config initial, enabled, disabled;
    EXPECT_FALSE(initial.tairQueryAuditEnabled);
    std::string error;
    ASSERT_TRUE(SchedulerConfigR::applyPatch(initial, R"({"tair_query_audit_enabled":true})", enabled, error)) << error;
    EXPECT_TRUE(enabled.tairQueryAuditEnabled);
    EXPECT_EQ(SchedulerConfigR::toAgentJson(initial), SchedulerConfigR::toAgentJson(enabled));
    SchedulerConfigR::Config restored;
    autil::legacy::FromJsonString(restored, SchedulerConfigR::toJson(enabled));
    EXPECT_TRUE(restored.tairQueryAuditEnabled);
    ASSERT_TRUE(SchedulerConfigR::applyPatch(enabled, R"({"tair_query_audit_enabled":false})", disabled, error)) << error;
    EXPECT_FALSE(disabled.tairQueryAuditEnabled);
    EXPECT_EQ(SchedulerConfigR::toJson(initial), SchedulerConfigR::toJson(disabled));
}

TEST_F(TairKvcmMasterModesTest, localResidentTouchWorksWhenPeerReadsAreDisabled)
{
    // Only resident objects actually needed by the external prefix need a touch.
    for (const std::string scenario : {"local_full", "local_tail", "pure_tair", "hbm_only", "no_v6d", "local_only"}) {
      for (bool touch : {false, true}) {
        SCOPED_TRACE(scenario);
        SCOPED_TRACE(touch);
        const bool localFull = scenario == "local_full" || scenario == "hbm_only";
        const bool localTail = scenario == "local_tail";
        const bool hbmOnly = scenario == "hbm_only";
        const bool localOnly = scenario == "local_only";
        const bool hasV6d = scenario != "no_v6d";
        const bool expectTouch = touch && (scenario == "local_full" || localTail || localOnly);
        namespace wire = kv_cache_manager::proto::meta;
        test::KvcmGrpcMock *serverPtr = nullptr;
        std::atomic<size_t> lookups{0};
        test::KvcmGrpcMock server([&](const std::string &method, const std::string &payload) {
            if (method == TAIR_KVCM_GRPC_GET_CLUSTER_INFO) {
                wire::GetClusterInfoResponse reply;
                reply.mutable_header()->mutable_status()->set_code(wire::OK);
                reply.mutable_leader_endpoint()->set_host("127.0.0.1");
                reply.mutable_leader_endpoint()->set_meta_rpc_port(serverPtr->port);
                return test::KvcmGrpcMock::Reply{reply.SerializeAsString(), grpc::Status::OK};
            }
            wire::GetCacheLocationsByBackendRequest query;
            if (!query.ParseFromString(payload)) throw std::runtime_error("bad lookup");
            wire::GetCacheLocationsByBackendResponse reply;
            reply.mutable_header()->mutable_status()->set_code(wire::OK);
            for (int i = 0; i < query.block_keys_size(); ++i) {
                if ((localFull && query.block_keys(i) == 11 && query.location_spec_names(i) == "group0") ||
                    (localTail && query.block_keys(i) == 22 && query.location_spec_names(i) == "group1")) {
                    reply.add_key_locations();
                    continue; // This object must come from local V6D, not Tair.
                }
                auto location = reply.add_key_locations()->add_locations();
                location->set_type(wire::ST_TAIRMEMPOOL);
                auto spec = location->add_location_specs();
                spec->set_name(query.location_spec_names(i));
                spec->set_uri("pace://loopback/remote");
            }
            ++lookups;
            return test::KvcmGrpcMock::Reply{reply.SerializeAsString(), grpc::Status::OK};
        });
        serverPtr = &server;
        NaviSchedMasterConfig config;
        config.service.name = "local_v6d_touch_" + scenario + (touch ? "_on" : "_off");
        config.service.logFileName = autil::EnvUtil::getEnv("TEST_UNDECLARED_OUTPUTS_DIR", std::string(".")) + "/" + config.service.name + ".log";
        config.service.enableKmon = config.service.enableSnapshot = config.service.waitNoQuery = false;
        config.service.gig.grpcPort = 0;
        config.runtime.bizName = "master_biz"; config.runtime.threadNum = 2; config.runtime.queueSize = 100;
        config.maxWaitScheduleCount = 1; config.maxWaitScheduleTimeMs = 1000; config.schedulerName = "cost";
        config.tairKvcmConfig = "{\"address\":\"127.0.0.1\",\"port\":" + std::to_string(server.port) +
            ",\"discovery\":{\"type\":\"direct\"}}";
        config.schedulerConfig = touch ? R"({"cache_touch_enabled":true,"peer_cache_enabled":false})" : R"({"cache_touch_enabled":false,"peer_cache_enabled":false})";
        NaviSchedMaster master(config); ASSERT_TRUE(master.init());
        auto &state = *master._masterStateR;
        ASSERT_TRUE(state.registerAgent("unified_tair_agent", "model_biz", "127.0.0.1:19000", 100));
        auto sent = std::make_shared<AgentUpdateToMasterData>();
        sent->event = NaviSchedAgentEvent::AGENT_HANDSHAKE;
        sent->control = std::make_shared<AgentControlToMasterData>();
        auto &control = *sent->control;
        control.agentStartTimeUs = 100;
        control.serverInfo.ip = "127.0.0.1"; control.serverInfo.port = 18000;
        control.pdSeparated = control.unifiedLatencyPrediction = true;
        sent->workload = std::make_shared<NaviSchedWorkloadSnapshot>();
        sent->workload->revision = 1; sent->workload->eventTimeUs = 100;
        sent->workload->prefillCapacitySplit = true; sent->workload->maxRunningRequestCount = 256;
        ASSERT_TRUE(sent->workload->valid());
        control.tairKvcmConfig.managerEndpoint = "http://127.0.0.1:1";
        control.tairKvcmConfig.instanceId = "unified_checkpoint_64";
        control.tairKvcmConfig.hashBlockSize = 64; control.tairKvcmConfig.nodeCount = 1;
        for (int groupId = 0; groupId < 2; ++groupId) {
            NaviSchedTairKvcmGroupConfig group;
            group.groupId = groupId; group.hashBlockScale = 1; group.tail = groupId == 1;
            group.objectSizeBytes = 4096; group.locationSpecNames = {"group" + std::to_string(groupId)};
            control.tairKvcmConfig.groups.push_back(group);
        }
        if (!hasV6d || localOnly) control.tairKvcmConfig = {};
        sent->requestEvent = std::make_shared<AgentRequestEventToMasterData>();
        sent->requestEvent->inflightStatsRevision = 1;
        ASSERT_TRUE(sent->valid());
        // Exercise the real typed handshake codec, with geometry and Native9 both OFF.
        autil::DataBuffer buffer; sent->serialize(buffer);
        auto received = std::make_shared<AgentUpdateToMasterData>(); received->deserialize(buffer);
        ASSERT_TRUE(received->valid());
        EXPECT_EQ(0, received->control->prefillExecutionPolicy.schedulerBlockSize);
        EXPECT_FALSE(received->control->executionGeometryEnabled);
        EXPECT_EQ(0, received->control->nativePrefillPipelineStages);
        ASSERT_TRUE(state.reportAgent("unified_tair_agent", received));
        auto cache = std::make_shared<AgentUpdateToMasterData>(); cache->event = NaviSchedAgentEvent::CACHE_UPDATED;
        cache->cache = std::make_shared<AgentCacheToMasterData>();
        cache->cache->blockSize = 64; cache->cache->linearStep = 1; cache->cache->hybridTailRequired = 0;
        cache->cache->revision = 1; cache->cache->fullSnapshot = true;
        cache->cache->cachedBlockCount = cache->cache->fullReadyBlockCount = cache->cache->tailReadyBlockCount = 0;
        cache->cache->addedBlockHashes = std::make_shared<const NaviSchedBlockHashes>();
        cache->cache->addedFullReadyBlockHashes = std::make_shared<const NaviSchedBlockHashes>();
        cache->cache->addedTailReadyBlockHashes = std::make_shared<const NaviSchedBlockHashes>();
        if (hbmOnly) {
            cache->cache->addedBlockHashes = std::make_shared<const NaviSchedBlockHashes>(NaviSchedBlockHashes{11, 22});
            cache->cache->cachedBlockCount = 2;
            cache->cache->hashChecksum = 11 ^ 22;
        }
        ASSERT_TRUE(state.reportAgent("unified_tair_agent", cache));
        auto v6dCache = std::make_shared<AgentUpdateToMasterData>();
        v6dCache->event = NaviSchedAgentEvent::CACHE_UPDATED;
        v6dCache->cache = std::make_shared<AgentCacheToMasterData>(*cache->cache);
        cache = std::move(v6dCache);
        cache->cache->cacheKeyType = NaviSchedCacheKeyType::V6D;
        cache->cache->linearStep = 1; cache->cache->hybridTailRequired = 1;
        if (localFull) {
            cache->cache->addedFullReadyBlockHashes = std::make_shared<const NaviSchedBlockHashes>(NaviSchedBlockHashes{11});
            cache->cache->fullReadyBlockCount = 1;
            cache->cache->fullReadyHashChecksum = 11;
        }
        if (localTail) {
            cache->cache->addedTailReadyBlockHashes = std::make_shared<const NaviSchedBlockHashes>(NaviSchedBlockHashes{22});
            cache->cache->tailReadyBlockCount = 1;
            cache->cache->tailReadyHashChecksum = 22;
        }
        if (localOnly) {
            cache->cache->addedFullReadyBlockHashes = std::make_shared<const NaviSchedBlockHashes>(NaviSchedBlockHashes{11, 22});
            cache->cache->fullReadyBlockCount = 2;
            cache->cache->fullReadyHashChecksum = 11 ^ 22;
            cache->cache->addedTailReadyBlockHashes = std::make_shared<const NaviSchedBlockHashes>(NaviSchedBlockHashes{22});
            cache->cache->tailReadyBlockCount = 1;
            cache->cache->tailReadyHashChecksum = 22;
        }
        if (hasV6d) ASSERT_TRUE(state.reportAgent("unified_tair_agent", cache));
        auto pending = std::make_shared<AgentUpdateToMasterData>(); pending->event = NaviSchedAgentEvent::PENDING_CACHE_UPDATED;
        pending->pendingCache = std::make_shared<AgentPendingCacheToMasterData>(); pending->pendingCache->fullSnapshot = true;
        ASSERT_TRUE(state.reportAgent("unified_tair_agent", pending));
        auto request = std::make_shared<ClientRequestToMasterData>();
        request->requestId = 101; request->bizName = "model_biz"; request->promptTokenCount = 192;
        request->blockSize = 64; request->explicitCacheCheckpointPosition = 130;
        request->blockHashes = std::make_shared<const NaviSchedBlockHashes>(NaviSchedBlockHashes{11, 22});
        request->timeoutMs = 5000; request->routeOnly = true;
        const auto nodes = state.getNodeStates();
        ASSERT_EQ(1u, nodes.size());
        if (hasV6d) {
        NaviSchedCachePolicy policy;
        ASSERT_TRUE(nodes.front()->getCachePolicy(policy, NaviSchedCacheKeyType::V6D));
        EXPECT_EQ(64, policy.blockSize);
        EXPECT_EQ(1, policy.linearStep);
        NaviSchedExternalCacheReadyBlocks ready;
        ready.full = {11, 22}; ready.tail = {22};
        NaviSchedScheduleItem item; item.request = MasterStateR::makeScheduleRequest(*request);
        std::vector<TPUPrefillRequestInput> directInputs;
        ASSERT_TRUE(nodes.front()->getExecutionCacheInputs({item}, directInputs, nullptr, nullptr, &ready, false));
        ASSERT_EQ(1u, directInputs.size());
        EXPECT_EQ(128, directInputs.front().computedTokens);
        }
        auto pipe = std::make_shared<ReplyPipe>(); ASSERT_TRUE(master._masterScheduleR->submit(request, pipe));
        auto reply = pipe->wait();
        EXPECT_EQ(hasV6d && !localOnly ? 1u : 0u, lookups.load());
        ASSERT_TRUE(reply);
        EXPECT_EQ("127.0.0.1:18000", reply->target.address);
        EXPECT_EQ(hasV6d ? 128 : 0, reply->predictedCacheHitTokenCount);
        EXPECT_NE("master_restarting", reply->reason);
        ASSERT_EQ(expectTouch ? 1u : 0u, reply->cacheTouchTargets.size());
        if (expectTouch) {
            EXPECT_EQ("model_biz", reply->cacheTouchTargets.front().bizName);
            EXPECT_EQ("127.0.0.1:19000", reply->cacheTouchTargets.front().agentAddress);
            autil::DataBuffer buffer;
            reply->serialize(buffer);
            MasterResponseToClientData roundtrip;
            roundtrip.deserialize(buffer);
            ASSERT_EQ(1u, roundtrip.cacheTouchTargets.size());
            EXPECT_EQ(reply->cacheTouchTargets.front().agentAddress,
                      roundtrip.cacheTouchTargets.front().agentAddress);
        }
        if (touch && scenario == "local_full") {
            // Measure the complete target-building path, including the resident
            // mirror lock/lookup and target allocation, without network traffic.
            for (size_t keyCount : {size_t(32), size_t(256), size_t(2048)}) {
                auto keys = std::make_shared<NaviSchedBlockHashes>();
                uint64_t checksum = 0;
                for (size_t k = 0; k < keyCount; ++k) {
                    keys->push_back(1000 + k);
                    checksum ^= 1000 + k;
                }
                auto resident = std::make_shared<AgentUpdateToMasterData>();
                resident->event = NaviSchedAgentEvent::CACHE_UPDATED;
                resident->cache = std::make_shared<AgentCacheToMasterData>(*cache->cache);
                resident->cache->revision = 1 + keyCount;
                resident->cache->addedFullReadyBlockHashes = keys;
                resident->cache->fullReadyBlockCount = keyCount;
                resident->cache->fullReadyHashChecksum = checksum;
                ASSERT_TRUE(state.reportAgent("unified_tair_agent", resident));
                NaviSchedNodeSnapshot snapshot;
                ASSERT_TRUE(nodes.front()->getScheduleSnapshot("model_biz", snapshot));
                NaviSchedScheduleContext context;
                context.setNodes({nodes.front()}, {snapshot});
                NaviSchedScheduleItem measured;
                measured.request = MasterStateR::makeScheduleRequest(*request);
                measured.request.blockHashes = keys;
                context._requests = {measured};
                context._selectedNodeIndexes = {0};
                auto capture = std::make_shared<NaviSchedExecutionCacheInputCapture>();
                capture->inputs.resize(1);
                capture->inputs.front().computedTokens = keyCount * 64;
                capture->inputs.front().externalReadTokens = keyCount * 64;
                context._scheduleNodes.front()._executionCacheInputs = capture;
                constexpr size_t repeats = 1000;
                const auto start = std::chrono::steady_clock::now();
                size_t targetCount = 0;
                for (size_t repeat = 0; repeat < repeats; ++repeat)
                    targetCount += context.getCacheTouchTargets(0, keyCount * 64).size();
                const auto elapsed = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - start).count();
                EXPECT_EQ(repeats, targetCount);
                printf("[navi-local-touch-cost] keys=%zu repeats=%zu mean_us=%.3f\n",
                       keyCount, repeats, elapsed / repeats);
            }
        }
        master.stop();
      }
    }
}



} // namespace navi_sched
