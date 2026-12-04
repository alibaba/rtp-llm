#include <stdexcept>
#include <set>
#include <iphost.h>
#include <vipclient.h>

#include "graph/Runtime.h"
#include "data/BlockingCall.h"
#include "autil/Scope.h"
#include "autil/TimeUtility.h"
#include "kmonitor/client/MetricsReporterR.h"
#include "multi_call/rpc/GigRpcServer.h"
#include "multi_call/subscribe/VIPSubscribeService.h"
#include "navi/builder/GraphBuilder.h"
#include "navi/config/NaviConfig.h"
#include "navi/engine/Navi.h"
#include "navi/engine/NaviUserResult.h"
#include "navi/resource/GigClientR.h"
#include "resource/ChannelR.h"
#include "resource/StoreR.h"

namespace navi_sched {
namespace cache {

Runtime::Runtime() = default;
Runtime::~Runtime() { stop(); }
void Runtime::configureMigration(const MigrationOptions &options) {
    if (_navi || _server || !options.valid()) { throw std::invalid_argument("invalid migration configuration or runtime already started"); }
    _migrationOptions = options;
}

std::map<std::string, int64_t> Runtime::drain() {
    std::shared_ptr<MigrationR> migration;
    { autil::ScopedLock lock(_stateLock); migration = _migration; }
    return migration ? migration->drain() : std::map<std::string, int64_t>{{"enabled", 0}, {"complete", 0}};
}

void Runtime::start(const std::string &name, const std::string &biz, const std::string &config,
                    int32_t port, int32_t httpPort) {
    if (_navi || _server) { throw std::logic_error("cache runtime already started"); }
    try {
        _biz = biz;
        _server = std::make_shared<multi_call::GigRpcServer>();
        multi_call::GigRpcServerConfig serverConfig;
        serverConfig.logPrefix = name;
        if (!_server->init(serverConfig)) { throw std::runtime_error("GIG initialization failed"); }
        multi_call::GrpcServerDescription grpc;
        grpc.port = std::to_string(port);
        grpc.ioThreadNum = 2;
        if (!_server->startGrpcServer(grpc)) { throw std::runtime_error("GIG listen failed"); }
        // Navi's built-in state service requires the existing ARPC transport.
        multi_call::ArpcServerDescription arpc;
        arpc.name = name + "Arpc";
        arpc.port = "0";
        if (!_server->startArpcServer(arpc)) { throw std::runtime_error("Navi ARPC listen failed"); }
        multi_call::HttpArpcServerDescription http;
        http.name = name + "Http";
        http.port = std::to_string(httpPort);
        if (!_server->startHttpArpcServer(http)) { throw std::runtime_error("Navi HTTP listen failed"); }
        _navi = std::make_shared<navi::Navi>(name);
        _metrics = createMetrics(biz == "navi_sched.cache.client" ? "cache_client" : "cache_server");
        if (_metrics.live) { _navi->initMetrics(*_metrics.live); }
        // Cache shutdown closes streams and drains bounded operation graphs;
        // it does not need the scheduler's additional idle-traffic wait.
        _navi->setWaitNoQuery(false);
        if (!_navi->initWithGigRpcServer("", _server)) { throw std::runtime_error("Navi initialization failed"); }
        navi::NaviConfig naviConfig;
        navi::ResourceMap root;
        if (_metrics.live) {
            // MetricsReporterR is RS_EXTERNAL: kernels resolve the root resource,
            // not the per-run map. Client idle refresh must use the same PID-tagged
            // factory source as real events; Navi builtin metrics still use live.
            root.addResource(std::make_shared<kmonitor::MetricsReporterR>(_metrics.events ? _metrics.events : _metrics.live));
        }
        if (biz != "navi_sched.cache.client") {
            _migration = std::make_shared<MigrationR>(_migrationOptions);
            root.addResource(_migration);
        }
        if (biz == "navi_sched.cache.client" || _migrationOptions.enabled) {
            _channels = std::make_shared<ChannelR>();
            root.addResource(_channels);
        }
        if (!naviConfig.loadConfig(config)) {
            throw std::runtime_error("Navi cache configuration failed");
        }
        const bool server = biz != "navi_sched.cache.client";
        auto bizConfig = naviConfig.bizMap.find(biz);
        if (bizConfig != naviConfig.bizMap.end()) {
            if (_metrics.live) { bizConfig->second.kernels.insert("navi_sched.cache.metrics_refresh_k"); }
            if (server) { bizConfig->second.kernels.insert("navi_sched.cache.store_maintenance_k"); }
            if (server && _migrationOptions.enabled) {
                for (const auto *kernel : {"navi_sched.cache.channel_manager_k", "navi_sched.cache.channel_dispatch_k",
                     "navi_sched.cache.channel_source_k", "navi_sched.cache.channel_sink_k",
                     "navi_sched.cache.migration_k"}) { bizConfig->second.kernels.insert(kernel); }
            }
        }
        if (!_navi->update(naviConfig, root)) {
            throw std::runtime_error("Navi cache configuration failed");
        }
        if (_metrics.live || server) {
            auto graph = std::make_unique<navi::GraphDef>();
            navi::GraphBuilder builder(graph.get());
            auto local = builder.newSubGraph(biz);
            builder.subGraph(local).location(biz, 1, 0);
            if (_metrics.live) {
                builder.node(local, "metrics").kernel("navi_sched.cache.metrics_refresh_k")
                    .out("closed").asGraphOutput("metrics_closed");
            }
            if (server) {
                builder.node(local, "maintenance").kernel("navi_sched.cache.store_maintenance_k")
                    .out("closed").asGraphOutput("maintenance_closed");
            }
            navi::GraphBuilder::fillHashKey(graph.get());
            navi::RunGraphParams params;
            params.setTimeoutMs(int64_t(10) * 365 * 24 * 60 * 60 * 1000);
            navi::ResourceMap resources;
            if (_metrics.events) { resources.addResource(std::make_shared<kmonitor::MetricsReporterR>(_metrics.events)); }
            _metricsGraph = _navi->runLocalGraphAsync(graph.release(), params, resources, nullptr);
        }
        navi::ResourceMap resources;
        if (!_navi->createResource(biz, 1, 0, {navi::GigClientR::RESOURCE_ID}, resources)) {
            throw std::runtime_error("Navi GIG resource unavailable");
        }
        const auto it = resources.getMap().find(navi::GigClientR::RESOURCE_ID);
        auto gig = it == resources.getMap().end() ? nullptr : std::dynamic_pointer_cast<navi::GigClientR>(it->second);
        _search = gig ? gig->getSearchService() : nullptr;
        if (!_search) { throw std::runtime_error("GIG discovery unavailable"); }
        if (server) {
            navi::ResourceMap storeResources;
            if (!_navi->createResource(biz, 1, 0, {StoreR::RESOURCE_ID}, storeResources)) {
                throw std::runtime_error("cache store resource unavailable");
            }
            const auto store = storeResources.getMap().find(StoreR::RESOURCE_ID);
            _store = store == storeResources.getMap().end() ? nullptr : std::dynamic_pointer_cast<StoreR>(store->second);
            if (!_store) { throw std::runtime_error("cache store resource unavailable"); }
        }
        if (_channels) {
            auto channelNavi = _navi;
            auto channelBiz = biz;
            if (server && _migrationOptions.enabled) {
                // Use the same client-only graph configuration as the SDK.
                // No local store biz participates in its endpoint selection.
                // Navi supports a client instance with no RPC server/listener.
                _clientNavi = std::make_shared<navi::Navi>(name + "_client");
                if (_metrics.live) { _clientNavi->initMetrics(*_metrics.live); }
                _clientNavi->setWaitNoQuery(false);
                if (!_clientNavi->init("", nullptr)) { throw std::runtime_error("cache migration client initialization failed"); }
                const std::string clientConfig = R"({"version":0,"config_path":".",
                  "engine_config":{"disable_perf":true,"disable_symbol_table":true,
                    "builtin_task_queue":{"thread_num":4,"queue_size":1024,"processing_size":1024}},
                  "biz_config":{"navi_sched.cache.client":{"part_count":1,"part_ids":[0],
                    "kernel_list":["navi_sched.cache.channel_manager_k","navi_sched.cache.channel_dispatch_k",
                                   "navi_sched.cache.channel_source_k","navi_sched.cache.channel_sink_k"]}},
                  "resource_config":[{"name":"navi.buildin.gig_client","config":{"init_config":{
                    "subscribe_config":{"local":[]}}}}]})";
                navi::ResourceMap clientResources;
                clientResources.addResource(_channels);
                if (_metrics.events) {
                    clientResources.addResource(std::make_shared<kmonitor::MetricsReporterR>(_metrics.events));
                }
                if (!_clientNavi->update(clientConfig, clientResources)) {
                    throw std::runtime_error("cache migration client configuration failed");
                }
                channelNavi = _clientNavi;
                channelBiz = "navi_sched.cache.client";
            }
            if (!_channels->start(channelNavi, channelBiz)) {
                throw std::runtime_error("cache channel manager failed");
            }
        }
        if (server && _migrationOptions.enabled) {
            _channels->watch(_search, biz);
            auto graph = std::make_unique<navi::GraphDef>();
            navi::GraphBuilder builder(graph.get());
            auto local = builder.newSubGraph(biz);
            builder.subGraph(local).location(biz, 1, 0);
            builder.node(local, "migration").kernel("navi_sched.cache.migration_k")
                .attr("target_biz", biz)
                .out("closed").asGraphOutput("closed");
            navi::GraphBuilder::fillHashKey(graph.get());
            navi::RunGraphParams params;
            params.setTimeoutMs(int64_t(10) * 365 * 24 * 60 * 60 * 1000);
            navi::ResourceMap resources;
            _migrationGraph = _navi->runLocalGraphAsync(graph.release(), params, resources, nullptr);
            if (!_migrationGraph) { throw std::runtime_error("cache migration graph failed"); }
            if (!_migration->waitReady(5000)) { throw std::runtime_error("cache migration graph not ready"); }
        }
    } catch (...) { stop(); throw; }
}

void Runtime::stop() {
    std::shared_ptr<navi::Navi> navi;
    std::shared_ptr<navi::Navi> clientNavi;
    std::shared_ptr<multi_call::GigRpcServer> server;
    std::shared_ptr<ChannelR> channels;
    std::shared_ptr<StoreR> store;
    std::shared_ptr<navi::NaviUserResult> metricsGraph;
    std::shared_ptr<navi::NaviUserResult> migrationGraph;
    std::shared_ptr<MigrationR> migration;
    {
        autil::ScopedLock lock(_stateLock);
        metricsGraph.swap(_metricsGraph);
        migrationGraph.swap(_migrationGraph);
        migration.swap(_migration);
        _search.reset();
        channels.swap(_channels);
        store.swap(_store);
        navi.swap(_navi);
        clientNavi.swap(_clientNavi);
        server.swap(_server);
    }
    releaseClientInventory(_metrics);
    if (migration) { migration->cancel(); }
    if (migrationGraph) { migrationGraph->abort(navi::EC_ABORT); }
    if (metricsGraph) { metricsGraph->abort(navi::EC_ABORT); }
    if (channels) { channels->stop(); }
    if (clientNavi) { clientNavi->stop(); }
    // Abort our incoming stream graphs before Navi waits for snapshot owners.
    if (store) { store->closeSessions(); }
    if (navi) { navi->stop(); }
    if (server) { server->release(); }
}

int32_t Runtime::port() const {
    autil::ScopedLock lock(_stateLock);
    return _server ? _server->getGrpcPort() : 0;
}

std::vector<Node> Runtime::nodes(const std::string &biz) const {
    std::vector<Node> result;
    std::shared_ptr<multi_call::SearchService> search;
    std::shared_ptr<ChannelR> channels;
    { autil::ScopedLock lock(_stateLock); search = _search; channels = _channels; }
    if (!search) { return result; }
    for (const auto &node : search->getBizNodeInfos(biz)) {
        const auto port = node.spec.ports[multi_call::MC_PROTOCOL_GRPC_STREAM];
        if (port > 0) { result.push_back(Node{node.spec.ip, port, biz}); }
    }
    if (channels) {
        channels->watch(search, biz);
        channels->ensure(result);
        for (auto &node : result) { node.availableBytes = channels->capacity(node); }
    }
    return result;
}

std::vector<Node> Runtime::waitNodes(const std::string &biz, int64_t timeoutMs) const {
    std::shared_ptr<multi_call::SearchService> search;
    { autil::ScopedLock lock(_stateLock); search = _search; }
    if (!search || timeoutMs <= 0) { return nodes(biz); }

    const auto deadline = autil::TimeUtility::monotonicTimeUs() + timeoutMs * 1000;
    autil::ThreadCond changed;
    bool dirty = true;
    // GIG synchronizes listener removal with callbacks. Only the SDK caller
    // waits, and it checks the snapshot outside the callback/condition locks.
    const auto listener = search->addSnapshotChangeListener([&] {
        autil::ScopedLock lock(changed);
        dirty = true;
        changed.signal();
    });
    autil::ScopeGuard remove([&] { search->removeSnapshotChangeListener(listener); });
    while (autil::TimeUtility::monotonicTimeUs() < deadline) {
        {
            autil::ScopedLock lock(changed);
            while (!dirty) {
                const auto left = deadline - autil::TimeUtility::monotonicTimeUs();
                if (left <= 0) { break; }
                changed.wait(left);
            }
            dirty = false;
        }
        auto snapshot = nodes(biz);
        if (!snapshot.empty()) { return snapshot; }
    }
    return {};
}

std::map<std::string, uint64_t> Runtime::connectionStats() const {
    std::shared_ptr<ChannelR> channels;
    { autil::ScopedLock lock(_stateLock); channels = _channels; }
    return channels ? channels->connectionStats() : std::map<std::string, uint64_t>();
}

std::map<std::string, int64_t> Runtime::discoveryStats(const std::string &domain,
                                                    const std::string &jmenvDomain) const {
    std::shared_ptr<multi_call::SearchService> search;
    { autil::ScopedLock lock(_stateLock); search = _search; }
    if (!search || domain.empty() || jmenvDomain.empty()) {
        throw std::invalid_argument("discovery diagnostics require a running VIP client");
    }
    multi_call::VipConfig config;
    config.jmenvDom = jmenvDomain;
    config.queryFullApi = true;
    multi_call::VIPSubscribeService service(config);
    std::map<std::string, int64_t> stats{{"registry_ok", 0}, {"registry_error", -1},
                                       {"registry_nodes", 0}, {"registry_valid", 0},
                                       {"gig_nodes", static_cast<int64_t>(search->getBizNodeInfos(domain).size())}};
    if (!service.init()) { return stats; }
    middleware::vipclient::IPHostArray hosts;
    using middleware::vipclient::VipClientApi;
    const bool ok = VipClientApi::QueryAllIp(domain.c_str(), &hosts, 1000);
    stats["registry_ok"] = ok;
    stats["registry_error"] = ok ? 0 : VipClientApi::Errno();
    stats["registry_nodes"] = hosts.size();
    for (unsigned int index = 0; index < hosts.size(); ++index) {
        stats["registry_valid"] += hosts.get(index).valid() ? 1 : 0;
    }
    return stats;
}

void Runtime::reportClientOperation(uint32_t action, uint32_t status, size_t bytes, double latencyMs) {
    cache::reportClientOperation(_metrics.events, action, status, bytes, latencyMs);
}

void Runtime::reportClientReadSuccess(size_t chunks, size_t bytes) {
    cache::reportClientReadSuccess(_metrics.events, chunks, bytes);
}

void Runtime::reportClientKeys(size_t keys, size_t bytes, size_t keyBytes, bool firstWrite) {
    cache::reportClientKeys(_metrics, keys, bytes, keyBytes, firstWrite);
}

std::vector<std::shared_ptr<OperationData>> Runtime::call(
    const std::vector<Node> &nodes, const std::vector<std::shared_ptr<OperationData>> &requests, int64_t timeoutMs) {
    std::shared_ptr<ChannelR> channels;
    { autil::ScopedLock lock(_stateLock); channels = _channels; }
    if (!channels || nodes.size() != requests.size() || timeoutMs <= 0) {
        throw std::invalid_argument("invalid cache channel request");
    }
    const auto deadline = autil::TimeUtility::monotonicTimeUs() + timeoutMs * 1000;
    const auto begin = autil::TimeUtility::monotonicTimeUs();
    auto closure = std::make_shared<BlockingCall>(nodes.size());
    const auto tickets = channels->submit(nodes, requests, closure);
    auto outcome = closure->wait(deadline);
    auto &replies = outcome.replies;
    const auto latencyMs = (autil::TimeUtility::monotonicTimeUs() - begin) / 1000.0;
    for (size_t index = 0; index < replies.size(); ++index) {
        const auto &reply = replies[index];
        reportOperation(_metrics.events, static_cast<uint32_t>(requests[index]->action),
                        reply ? reply->status : 100,
                        reply && reply->status == 0 ? requests[index]->bytes.size() + reply->bytes.size() : 0,
                        latencyMs);
        if (!reply) {
            reportCallFailure(_metrics.events, static_cast<uint32_t>(requests[index]->action),
                              outcome.failures[index]);
        }
    }
    channels->cancel(tickets);
    return std::move(outcome.replies);
}

} // namespace cache
} // namespace navi_sched
