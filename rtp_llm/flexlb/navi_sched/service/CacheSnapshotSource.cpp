#include "aios/navi_sched/service/CacheSnapshotSource.h"
#include "autil/TimeUtility.h"
#include "navi/builder/GraphBuilder.h"
#include "navi/engine/NaviUserResult.h"
#include <stdexcept>

namespace navi_sched {
class SnapshotQueryState {
public:
    mutable autil::ThreadMutex mutex;
    bool done = false;
    bool ok = false;
    std::string error = "cache snapshot query failed";
    std::vector<std::pair<bool, std::string>> responses;
    navi::NaviUserResultPtr graph;
};
namespace {
class SnapshotResultClosure final : public navi::NaviUserResultClosure {
public:
    explicit SnapshotResultClosure(std::shared_ptr<SnapshotQueryState> state)
        : _state(std::move(state)) {}
    void run(navi::NaviUserResultPtr result, const std::shared_ptr<navi::ComputeScope> &) override {
        std::unique_ptr<SnapshotResultClosure> destroy(this);
        std::shared_ptr<CacheSnapshotBatch> batch;
        if (result) {
            navi::NaviUserData output;
            bool eof = false;
            while (!eof) {
                if (result->nextData(output, eof)) {
                    if (batch) { batch.reset(); break; }
                    batch = std::dynamic_pointer_cast<CacheSnapshotBatch>(output.data);
                }
            }
        }
        const auto naviResult = result ? result->getNaviResult() : nullptr;
        const bool ok = naviResult && naviResult->getErrorCode() == navi::EC_NONE &&
                        batch && batch->complete && batch->ok &&
                        batch->replies.size() == batch->nodes.size();
        std::string error;
        if (!naviResult) error = "Agent Navi result unavailable";
        else if (naviResult->getErrorCode() != navi::EC_NONE)
            error = "cache snapshot Navi error " + std::to_string(naviResult->getErrorCode()) +
                    ": " + naviResult->getErrorMessage();
        else if (!batch) error = "cache snapshot graph returned no batch";
        else if (!ok) error = "cache snapshot inventory incomplete or a physical node failed";
        std::vector<std::pair<bool, std::string>> responses;
        if (ok) {
            responses.reserve(batch->replies.size());
            for (auto &reply : batch->replies) responses.emplace_back(reply->compact, std::move(reply->body));
        }
        autil::ScopedLock lock(_state->mutex);
        if (_state->done) return; // Cancel won the race.
        _state->ok = ok;
        _state->error = std::move(error);
        _state->responses = std::move(responses);
        _state->done = true;
        _state->graph.reset();
    }
private:
    std::shared_ptr<SnapshotQueryState> _state;
};
} // namespace

NaviSchedCacheSnapshotQuery::NaviSchedCacheSnapshotQuery(std::shared_ptr<SnapshotQueryState> state)
    : _state(std::move(state)) {}
bool NaviSchedCacheSnapshotQuery::done() const {
    autil::ScopedLock lock(_state->mutex);
    return _state->done;
}
bool NaviSchedCacheSnapshotQuery::cancel() {
    navi::NaviUserResultPtr graph;
    {
        autil::ScopedLock lock(_state->mutex);
        if (_state->done) return false;
        _state->done = true;
        _state->ok = false;
        graph = std::move(_state->graph);
    }
    if (graph) graph->abort(navi::EC_ABORT);
    return true;
}
std::vector<std::pair<bool, std::string>> NaviSchedCacheSnapshotQuery::result() const {
    autil::ScopedLock lock(_state->mutex);
    if (!_state->done) throw std::runtime_error("cache snapshot query is not complete");
    if (!_state->ok) throw std::runtime_error(_state->error);
    return _state->responses;
}
NaviSchedCacheSnapshotSource::NaviSchedCacheSnapshotSource(
    const navi::NaviPtr &runtime, const std::string &biz,
    std::vector<CacheSnapshotBatch::Node> nodes, int64_t timeoutMs, size_t maxBodyBytes)
    : _runtime(runtime), _biz(biz), _nodes(std::move(nodes)), _timeoutMs(timeoutMs),
      _maxBodyBytes(maxBodyBytes) {
    if (!runtime || biz.empty() || _nodes.empty() || timeoutMs <= 0 ||
        timeoutMs > INT32_MAX || !maxBodyBytes || maxBodyBytes > 64 * 1024 * 1024)
        throw std::invalid_argument("invalid cache snapshot source configuration");
    for (const auto &node : _nodes) {
        if (!CacheSnapshotHttpR::validTarget(node.target) ||
            node.sessionId.find_first_of("\r\n") != std::string::npos ||
            node.sessionId.find('\0') != std::string::npos)
            throw std::invalid_argument("invalid cache snapshot source endpoint");
    }
}
std::shared_ptr<NaviSchedCacheSnapshotQuery> NaviSchedCacheSnapshotSource::submit() {
    autil::ScopedLock sourceLock(_mutex);
    const auto pending = _pending.lock();
    if (pending) {
        autil::ScopedLock lock(pending->mutex);
        if (!pending->done) return nullptr;
    }
    const auto runtime = _runtime.lock();
    auto state = std::make_shared<SnapshotQueryState>();
    auto query = std::shared_ptr<NaviSchedCacheSnapshotQuery>(new NaviSchedCacheSnapshotQuery(state));
    _pending = state;
    if (!runtime) {
        state->done = true;
        return query;
    }
    auto batch = std::make_shared<CacheSnapshotBatch>();
    batch->generation = ++_nextGeneration;
    batch->deadlineUs = autil::TimeUtility::monotonicTimeUs() + _timeoutMs * 1000;
    batch->maxBodyBytes = _maxBodyBytes;
    batch->nodes = _nodes;
    auto graph = std::make_unique<navi::GraphDef>();
    navi::GraphBuilder builder(graph.get());
    const auto graphId = builder.newSubGraph(_biz);
    builder.subGraph(graphId).location(_biz, 1, 0);
    builder.node("snapshot").kernel(CacheSnapshotKernel::KERNEL_ID)
        .out("snapshot").asGraphOutput("snapshot");
    navi::GraphBuilder::fillHashKey(graph.get());
    navi::NamedData input;
    input.graphId = graphId;
    input.name = CACHE_SNAPSHOT_BATCH_TYPE;
    input.data = batch;
    navi::RunGraphParams params;
    params.setTimeoutMs(_timeoutMs);
    if (!builder.ok() || !params.addNamedData(input)) {
        state->done = true;
        return query;
    }
    navi::ResourceMap resources;
    // Navi invokes the closure on both startup failures and normal completion.
    auto result = runtime->runLocalGraphAsync(graph.release(), params, resources,
                                              new SnapshotResultClosure(state));
    {
        autil::ScopedLock lock(state->mutex);
        if (!state->done) state->graph = result;
    }
    return query;
}
} // namespace navi_sched
