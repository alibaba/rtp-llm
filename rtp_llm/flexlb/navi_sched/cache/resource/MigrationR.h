#pragma once

#include <atomic>
#include <map>
#include "autil/Lock.h"
#include "data/OperationData.h"
#include "navi/engine/AsyncPipe.h"
#include "navi/engine/Resource.h"

namespace navi_sched { namespace cache {

struct MigrationOptions {
    bool enabled = false;
    int64_t rpcTimeoutMs = 3000;
    size_t maxChunks = 8;
    size_t maxBytes = 64 * 1024 * 1024;
    size_t perTargetChunks = 2;
    size_t perTargetBytes = 16 * 1024 * 1024;
    size_t maxTargets = 4096;
    size_t maxPendingDeletes = 32;
    size_t maxDeleteBytes = 16 * 1024 * 1024;
    bool valid() const;
};

inline const std::string MIGRATION_EVENT_TYPE = "navi_sched.cache.migration_event";
class MigrationEvent : public navi::Data {
public:
    enum Kind { WAKE, DELETE_REQUEST, REPLY };
    explicit MigrationEvent(Kind value = WAKE) : navi::Data(MIGRATION_EVENT_TYPE), kind(value) {}
    Kind kind;
    uint64_t token = 0;
    std::shared_ptr<OperationData> operation;
    std::weak_ptr<navi::AsyncPipe> output;
};

// Lifecycle callers only enqueue commands and may wait here. All discovery,
// transfers, retries and delete barriers execute in the resident Navi graph.
class MigrationR : public navi::ExternalResource {
public:
    static const std::string RESOURCE_ID;
    explicit MigrationR(MigrationOptions options = {});
    void install(const navi::AsyncPipePtr &pipe);
    void uninstall(const navi::AsyncPipePtr &pipe);
    bool waitReady(int64_t timeoutMs);
    bool active() const { return _active.load(std::memory_order_acquire); }
    const MigrationOptions &options() const { return _options; }
    bool deferDelete(const std::shared_ptr<OperationData> &request, const navi::AsyncPipePtr &output);
    void deleteConsumed(size_t bytes);
    std::map<std::string, int64_t> drain();
    void finish(const std::map<std::string, int64_t> &result);
    void cancel();
private:
    MigrationOptions _options;
    std::atomic<bool> _active{false};
    mutable autil::ThreadCond _changed;
    navi::AsyncPipePtr _pipe;
    bool _done = false;
    size_t _pendingDeletes = 0;
    size_t _deleteBytes = 0;
    std::map<std::string, int64_t> _result;
};
}} // namespace navi_sched::cache
