#pragma once

#include <cstddef>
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

private:
    std::shared_ptr<OperationData> executeImpl(const OperationData &request, uint64_t session);
    std::shared_ptr<OperationData> capacityEvent() const;
    void publishCapacity(bool force = false);
    navi::NaviRpcServerR *_rpcServer = nullptr;
    size_t _containerBytes = 0;
    size_t _executionReserveBytes = 0;
    int64_t _ttlUs = 86400000000LL;
    std::unique_ptr<MemoryStore> _store;
    autil::ThreadMutex _catalogLock;
    autil::ThreadMutex _capacityLock;
    std::vector<std::weak_ptr<navi::AsyncPipe>> _subscribers;
    int64_t _lastCapacity = -1;
    kmonitor::MetricsReporterR *_metricsReporterR = nullptr;
};
} // namespace cache
} // namespace navi_sched
