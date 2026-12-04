#pragma once

#include <cstdint>
#include <memory>
#include <map>
#include <string>
#include <vector>

#include "autil/Lock.h"
#include "common/Metrics.h"
#include "data/OperationData.h"
#include "resource/MigrationR.h"

namespace multi_call { class GigRpcServer; class SearchService; }
namespace navi { class Navi; class NaviUserResult; }
namespace navi_sched {
namespace cache {
struct Node {
    std::string host;
    int32_t port = 0;
    std::string biz;
    int64_t availableBytes = -1;
};

class ChannelR;
class StoreR;

class Runtime {
public:
    Runtime();
    ~Runtime();
    void start(const std::string &name, const std::string &biz, const std::string &config,
               int32_t port, int32_t httpPort = 0);
    void stop();
    void configureMigration(const MigrationOptions &options);
    std::map<std::string, int64_t> drain();
    int32_t port() const;
    std::vector<Node> nodes(const std::string &biz) const;
    std::vector<Node> waitNodes(const std::string &biz, int64_t timeoutMs) const;
    // Called on the Python/application caller thread, never from a Kernel or callback.
    std::vector<std::shared_ptr<OperationData>> call(
        const std::vector<Node> &nodes, const std::vector<std::shared_ptr<OperationData>> &requests,
        int64_t timeoutMs);
    void reportClientOperation(uint32_t action, uint32_t status, size_t bytes, double latencyMs);
    void reportClientReadSuccess(size_t chunks, size_t bytes);
    void reportClientKeys(size_t keys, size_t bytes, size_t keyBytes, bool firstWrite);
    std::map<std::string, uint64_t> connectionStats() const;
    std::map<std::string, int64_t> discoveryStats(const std::string &domain,
                                                const std::string &jmenvDomain) const;

private:
    mutable autil::ThreadMutex _stateLock;
    std::string _biz;
    std::shared_ptr<navi::Navi> _navi;
    std::shared_ptr<navi::Navi> _clientNavi;
    std::shared_ptr<multi_call::GigRpcServer> _server;
    std::shared_ptr<multi_call::SearchService> _search;
    std::shared_ptr<ChannelR> _channels;
    std::shared_ptr<StoreR> _store;
    MigrationOptions _migrationOptions;
    std::shared_ptr<MigrationR> _migration;
    std::shared_ptr<navi::NaviUserResult> _migrationGraph;
    CacheMetrics _metrics;
    std::shared_ptr<navi::NaviUserResult> _metricsGraph;
};
} // namespace cache
} // namespace navi_sched
