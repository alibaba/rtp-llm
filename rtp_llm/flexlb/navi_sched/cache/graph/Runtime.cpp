#include <stdexcept>
#include <set>
#include <iphost.h>
#include <vipclient.h>

#include "graph/Runtime.h"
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

namespace navi_sched {
namespace cache {
namespace {
// Application-owned closure. Waiting is confined to Runtime::call's caller;
// Resources only route DataPtrs and kernels only invoke run().
class BlockingCall : public CallClosure {
public:
    explicit BlockingCall(size_t count) : replies(count), remaining(count) {}
    void run(size_t index, const std::shared_ptr<OperationData> &reply) override {
        autil::ScopedLock lock(condition);
        if (retired || index >= replies.size() || delivered.count(index)) { return; }
        delivered.insert(index);
        replies[index] = reply;
        --remaining;
        condition.broadcast();
    }
    std::vector<std::shared_ptr<OperationData>> wait(int64_t deadline) {
        autil::ScopedLock lock(condition);
        while (remaining) {
            const auto duration = deadline - autil::TimeUtility::monotonicTimeUs();
            if (duration <= 0) { break; }
            condition.wait(duration);
        }
        retired = true;
        return std::move(replies);
    }
private:
    autil::ThreadCond condition;
    std::vector<std::shared_ptr<OperationData>> replies;
    std::set<size_t> delivered;
    size_t remaining;
    bool retired = false;
};
} // namespace
Runtime::Runtime() = default;
Runtime::~Runtime() { stop(); }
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
        if (_metrics.live) { root.addResource(std::make_shared<kmonitor::MetricsReporterR>(_metrics.live)); }
        if (biz == "navi_sched.cache.client") {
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
        if (_channels) {
            if (!_channels->start(_navi, biz)) { throw std::runtime_error("cache channel manager failed"); }
        }
    } catch (...) { stop(); throw; }
}

void Runtime::stop() {
    std::shared_ptr<navi::Navi> navi;
    std::shared_ptr<multi_call::GigRpcServer> server;
    std::shared_ptr<ChannelR> channels;
    std::shared_ptr<navi::NaviUserResult> metricsGraph;
    {
        autil::ScopedLock lock(_stateLock);
        metricsGraph.swap(_metricsGraph);
        _search.reset();
        channels.swap(_channels);
        navi.swap(_navi);
        server.swap(_server);
    }
    if (metricsGraph) { metricsGraph->abort(navi::EC_ABORT); }
    if (channels) { channels->stop(); }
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
    auto replies = closure->wait(deadline);
    const auto latencyMs = (autil::TimeUtility::monotonicTimeUs() - begin) / 1000.0;
    for (size_t index = 0; index < replies.size(); ++index) {
        const auto &reply = replies[index];
        reportOperation(_metrics.events, static_cast<uint32_t>(requests[index]->action),
                        reply ? reply->status : 100,
                        reply && reply->status == 0 ? requests[index]->bytes.size() + reply->bytes.size() : 0,
                        latencyMs);
    }
    channels->cancel(tickets);
    return replies;
}

} // namespace cache
} // namespace navi_sched
