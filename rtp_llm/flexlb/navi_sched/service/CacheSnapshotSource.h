#pragma once

#include "aios/navi_sched/kernel/CacheSnapshotKernel.h"
#include "autil/Lock.h"
#include "navi/engine/Navi.h"

namespace navi_sched {
class SnapshotQueryState;

class NaviSchedCacheSnapshotQuery {
public:
    bool done() const;
    bool cancel();
    // Never waits. Throws if not done or if any physical node failed.
    std::vector<std::pair<bool, std::string>> result() const;
private:
    friend class NaviSchedCacheSnapshotSource;
    explicit NaviSchedCacheSnapshotQuery(std::shared_ptr<SnapshotQueryState> state);
    std::shared_ptr<SnapshotQueryState> _state;
};

class NaviSchedCacheSnapshotSource {
public:
    NaviSchedCacheSnapshotSource(const navi::NaviPtr &runtime, const std::string &biz,
                                std::vector<CacheSnapshotBatch::Node> nodes,
                                int64_t timeoutMs, size_t maxBodyBytes);
    // One outstanding snapshot batch, matching the connector's existing future.
    std::shared_ptr<NaviSchedCacheSnapshotQuery> submit();
private:
    std::weak_ptr<navi::Navi> _runtime;
    std::string _biz;
    std::vector<CacheSnapshotBatch::Node> _nodes;
    int64_t _timeoutMs;
    size_t _maxBodyBytes;
    autil::ThreadMutex _mutex;
    uint64_t _nextGeneration = 0;
    std::weak_ptr<SnapshotQueryState> _pending;
};
} // namespace navi_sched
