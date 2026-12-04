#include "aios/navi_sched/kernel/CacheSnapshotKernel.h"
#include "autil/TimeUtility.h"
#include "navi/engine/Type.h"

namespace navi_sched {
const std::string CACHE_SNAPSHOT_BATCH_TYPE = "navi_sched.cache_snapshot_batch";
const std::string CacheSnapshotKernel::KERNEL_ID = "navi_sched.agent_cache_snapshot_k";
CacheSnapshotBatch::CacheSnapshotBatch() : navi::Data(CACHE_SNAPSHOT_BATCH_TYPE) {}

// Contains connector session state; this type must remain in-process.
class CacheSnapshotBatchType : public navi::Type {
public:
    CacheSnapshotBatchType() : navi::Type(NAVI_TYPE_PARAM, CACHE_SNAPSHOT_BATCH_TYPE) {}
    navi::TypeErrorCode serialize(navi::TypeContext &, const navi::DataPtr &) const override {
        return navi::TEC_TYPE_MISMATCH;
    }
    navi::TypeErrorCode deserialize(navi::TypeContext &, navi::DataPtr &) const override {
        return navi::TEC_TYPE_MISMATCH;
    }
};
REGISTER_TYPE(CacheSnapshotBatchType);

void CacheSnapshotKernel::def(navi::KernelDefBuilder &builder) const {
    builder.name(KERNEL_ID)
        .output("snapshot", CACHE_SNAPSHOT_BATCH_TYPE);
}
navi::ErrorCode CacheSnapshotKernel::init(navi::KernelInitContext &ctx) {
    _pipe = ctx.createAsyncPipe(navi::AS_INDEPENDENT);
    if (!_pipe || !_input) return navi::EC_INIT_SUB_GRAPH;
    start(_input->shared_from_this());
    // A source with only an asynchronous pipe has no input event to start it.
    // Failed/empty batches also need one wakeup to publish their failure.
    if (!_pending && _pipe->setData(nullptr) != navi::EC_NONE) return navi::EC_INIT_SUB_GRAPH;
    return navi::EC_NONE;
}
void CacheSnapshotKernel::start(const std::shared_ptr<CacheSnapshotBatch> &batch) {
    _started = true;
    _batch = batch;
    _batch->complete = false;
    _batch->ok = false;
    _batch->replies.assign(batch->nodes.size(), nullptr);
    _received.assign(batch->nodes.size(), 0);
    _pending = batch->nodes.size();
    // An absent/disabled source must not generate any network traffic.
    if (!batch->generation || !batch->maxBodyBytes ||
        batch->deadlineUs <= autil::TimeUtility::monotonicTimeUs()) {
        _pending = 0;
        return;
    }
    for (size_t i = 0; i < batch->nodes.size(); ++i) {
        const auto &node = batch->nodes[i];
        if (!_httpR->query(node.target, node.sessionId, batch->deadlineUs,
                          batch->maxBodyBytes, _pipe, batch->generation, i)) {
            _received[i] = 1;
            --_pending;
        }
    }
}
void CacheSnapshotKernel::completed(const std::shared_ptr<CacheSnapshotReply> &reply) {
    if (!_batch || !reply || reply->generation != _batch->generation ||
        reply->nodeIndex >= _received.size() || _received[reply->nodeIndex])
        return;
    reply->unpack();
    _received[reply->nodeIndex] = 1;
    _batch->replies[reply->nodeIndex] = reply;
    --_pending;
}
navi::ErrorCode CacheSnapshotKernel::compute(navi::KernelComputeContext &ctx) {
    navi::DataPtr raw;
    bool eof = false;
    if (!_started) {
        if (!_input) return navi::EC_ABORT;
        start(_input->shared_from_this());
    }
    while (_pipe->getData(raw, eof)) {
        const auto reply = std::dynamic_pointer_cast<CacheSnapshotReply>(raw);
        if (raw && !reply) return navi::EC_ABORT;
        completed(reply);
    }
    if (_batch && !_pending) {
        _batch->complete = true;
        _batch->ok = !_batch->nodes.empty();
        for (const auto &reply : _batch->replies) {
            if (!reply || !reply->ok) _batch->ok = false;
        }
        auto output = std::move(_batch);
        return ctx.setOutput(navi::PortIndex(0, navi::INVALID_INDEX), output, true)
            ? navi::EC_NONE : navi::EC_ABORT;
    }
    return navi::EC_NONE;
}
REGISTER_KERNEL(CacheSnapshotKernel);
} // namespace navi_sched
