#pragma once

#include <cstddef>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "data/OperationData.h"
#include "kmonitor/client/MetricsReporterR.h"
#include "navi/engine/AsyncPipe.h"
#include "navi/engine/Resource.h"
#include "storage/MemoryStore.h"
#include "navi/rpc_server/NaviRpcServerR.h"

namespace navi_sched {
namespace cache {
class StoreR : public navi::Resource {
public:
    static const std::string RESOURCE_ID;
    static const std::string HEALTH_REQUEST_NAME;
    bool healthy() const;
    void maintain();
    void def(navi::ResourceDefBuilder &builder) const override;
    bool config(navi::ResourceConfigContext &ctx) override;
    navi::ErrorCode init(navi::ResourceInitContext &) override;
    std::shared_ptr<OperationData> execute(const OperationData &request, uint64_t session = 0);
    void endSession(uint64_t session, const navi::AsyncPipePtr &pipe);
    void subscribeCapacity(const navi::AsyncPipePtr &pipe);
    void unsubscribeCapacity(const navi::AsyncPipePtr &pipe);
    void closeSessions();
    bool closing() const { return _closing.load(std::memory_order_acquire); }
    void beginDraining();
    bool draining() const { return _draining.load(std::memory_order_acquire); }
    const std::string &instanceId() const { return _instanceId; }
    MemoryStore::ChunkPage migrationPage(const std::string &afterId, size_t maxItems, size_t maxScanned);
    StoreResult readMigrationChunk(const StoredChunk &descriptor, std::string &bytes);
    bool hasMigrationChunk(const StoredChunk &descriptor) const;
    bool completeMigration(const StoredChunk &descriptor);
    size_t pendingMigrationOperations() const;
    kmonitor::MetricsReporterPtr reporter() const {
        return _metricsReporterR ? _metricsReporterR->getReporter() : nullptr;
    }

private:
    std::shared_ptr<OperationData> executeImpl(const OperationData &request, uint64_t session);
    std::shared_ptr<OperationData> capacityEvent() const;
    void publishCapacity(bool force = false);
    void expireMigrationAdmissions(int64_t nowUs);
    void releaseMigrationAdmission(const std::string &id, uint64_t session);
    void eraseMigrationAdmissions(const std::string &keyHash, const std::string &parentHash,
                                  const std::string &generation);
    navi::NaviRpcServerR *_rpcServer = nullptr;
    size_t _containerBytes = 0;
    size_t _executionReserveBytes = 0;
    int64_t _ttlUs = 86400000000LL;
    std::atomic<bool> _draining{false};
    std::atomic<bool> _closing{false};
    std::atomic<size_t> _activeWrites{0};
    std::string _instanceId;
    struct MigrationAdmission {
        uint64_t session; size_t bytes; int64_t expiresAtUs;
        std::string keyHash, generation, parentHash;
    };
    size_t _migrationReceiveChunks = 8;
    size_t _migrationReceiveBytes = 64 * 1024 * 1024;
    size_t _migrationAdmittedBytes = 0;
    std::map<std::string, MigrationAdmission> _migrationAdmissions;
    std::unique_ptr<MemoryStore> _store;
    autil::ThreadMutex _catalogLock;
    autil::ThreadMutex _capacityLock;
    std::vector<std::weak_ptr<navi::AsyncPipe>> _subscribers;
    int64_t _lastCapacity = -1;
    kmonitor::MetricsReporterR *_metricsReporterR = nullptr;
};
} // namespace cache
} // namespace navi_sched
