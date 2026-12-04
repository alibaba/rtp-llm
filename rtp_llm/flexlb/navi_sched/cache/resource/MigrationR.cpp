#include <algorithm>
#include "autil/TimeUtility.h"
#include "resource/MigrationR.h"

namespace navi_sched { namespace cache {
const std::string MigrationR::RESOURCE_ID = "navi_sched.cache.migration_r";

bool MigrationOptions::valid() const {
    return rpcTimeoutMs > 0 && rpcTimeoutMs <= 25000
        && maxChunks > 0 && maxChunks <= 1024 && maxBytes >= 8 * 1024 * 1024
        && maxBytes <= 256ULL * 1024 * 1024 && perTargetChunks > 0 && perTargetChunks <= maxChunks
        && perTargetBytes >= 8 * 1024 * 1024 && perTargetBytes <= maxBytes
        && maxTargets > 0 && maxTargets <= 65536 && maxPendingDeletes > 0 && maxPendingDeletes <= 1024
        && maxDeleteBytes >= 4 * 1024 * 1024 && maxDeleteBytes <= 256 * 1024 * 1024;
}

MigrationR::MigrationR(MigrationOptions options)
    : navi::ExternalResource(RESOURCE_ID, navi::RS_EXTERNAL), _options(options) {}

void MigrationR::install(const navi::AsyncPipePtr &pipe) {
    bool wake;
    { autil::ScopedLock lock(_changed); _pipe = pipe; wake = active(); _changed.broadcast(); }
    if (wake && pipe->setData(std::make_shared<MigrationEvent>()) != navi::EC_NONE) { cancel(); }
}

bool MigrationR::waitReady(int64_t timeoutMs) {
    const auto deadline = autil::TimeUtility::monotonicTimeUs() + timeoutMs * 1000;
    autil::ScopedLock lock(_changed);
    while (!_pipe && !_done) {
        const auto left = deadline - autil::TimeUtility::monotonicTimeUs();
        if (left <= 0) { return false; }
        _changed.wait(left);
    }
    return bool(_pipe) && !_done;
}

void MigrationR::uninstall(const navi::AsyncPipePtr &pipe) {
    autil::ScopedLock lock(_changed);
    if (_pipe == pipe) { _pipe.reset(); }
}

bool MigrationR::deferDelete(const std::shared_ptr<OperationData> &request, const navi::AsyncPipePtr &output) {
    if (!active()) { return false; }
    navi::AsyncPipePtr pipe;
    bool accepted = false;
    {
        autil::ScopedLock lock(_changed);
        pipe = _pipe;
        if (pipe && _pendingDeletes < _options.maxPendingDeletes
            && request->bytes.size() <= _options.maxDeleteBytes - _deleteBytes) {
            ++_pendingDeletes; _deleteBytes += request->bytes.size(); accepted = true;
        }
    }
    auto event = std::make_shared<MigrationEvent>(MigrationEvent::DELETE_REQUEST);
    event->operation = request; event->output = output;
    if (accepted && pipe->setData(event) == navi::EC_NONE) { return true; }
    if (accepted) { deleteConsumed(request->bytes.size()); }
    auto reply = std::make_shared<OperationData>();
    reply->version = request->version; reply->action = request->action;
    reply->requestId = request->requestId;
    reply->status = 4; // FULL: no successful delete ACK without its barriers.
    output->setData(reply);
    return true;
}

void MigrationR::deleteConsumed(size_t bytes) {
    autil::ScopedLock lock(_changed);
    if (_pendingDeletes) { --_pendingDeletes; }
    _deleteBytes -= std::min(_deleteBytes, bytes);
}

std::map<std::string, int64_t> MigrationR::drain() {
    if (!_options.enabled) { return {{"enabled", 0}, {"complete", 0}}; }
    navi::AsyncPipePtr pipe;
    {
        autil::ScopedLock lock(_changed);
        if (!active()) {
            _active.store(true, std::memory_order_release);
            pipe = _pipe;
        }
    }
    if (pipe && pipe->setData(std::make_shared<MigrationEvent>()) != navi::EC_NONE) { cancel(); }
    autil::ScopedLock lock(_changed);
    while (!_done) {
        _changed.wait();
    }
    return _result;
}

void MigrationR::finish(const std::map<std::string, int64_t> &result) {
    autil::ScopedLock lock(_changed);
    if (_done) { return; }
    _result = result; _result["enabled"] = 1; _done = true;
    _changed.broadcast();
}

void MigrationR::cancel() {
    navi::AsyncPipePtr pipe;
    { autil::ScopedLock lock(_changed); pipe.swap(_pipe); }
    // finish() may already have returned the drain result. Runtime shutdown
    // must still close the external input before waiting for graph teardown.
    if (pipe) { pipe->setEof(); }
    finish({{"complete", 0}, {"cancelled", 1}});
}
REGISTER_RESOURCE(MigrationR);
}} // namespace navi_sched::cache
