#pragma once

#include "aios/navi_sched/resource/CacheSnapshotHttpR.h"
#include "navi/engine/Kernel.h"

namespace navi_sched {

extern const std::string CACHE_SNAPSHOT_BATCH_TYPE;

class CacheSnapshotBatch : public navi::Data, public std::enable_shared_from_this<CacheSnapshotBatch> {
public:
    struct Node {
        std::string target;
        std::string sessionId;
    };
    CacheSnapshotBatch();
    uint64_t generation = 0;
    int64_t deadlineUs = 0;
    size_t maxBodyBytes = 0;
    std::vector<Node> nodes;
    std::vector<std::shared_ptr<CacheSnapshotReply>> replies;
    bool complete = false;
    bool ok = false;
};

// One input batch per graph. The caller retains the previous authoritative
// snapshot unless every physical node in this batch succeeds.
class CacheSnapshotKernel : public navi::Kernel {
public:
    static const std::string KERNEL_ID;
    void def(navi::KernelDefBuilder &builder) const override;
    navi::ErrorCode init(navi::KernelInitContext &ctx) override;
    navi::ErrorCode compute(navi::KernelComputeContext &ctx) override;
private:
    void start(const std::shared_ptr<CacheSnapshotBatch> &batch);
    void completed(const std::shared_ptr<CacheSnapshotReply> &reply);
    KERNEL_DEPEND_DECLARE();
    KERNEL_DEPEND_ON(CacheSnapshotHttpR, _httpR);
    KERNEL_NAMED_DATA(CacheSnapshotBatch, _input, CACHE_SNAPSHOT_BATCH_TYPE);
    navi::AsyncPipePtr _pipe;
    std::shared_ptr<CacheSnapshotBatch> _batch;
    std::vector<uint8_t> _received;
    size_t _pending = 0;
    bool _started = false;
};

} // namespace navi_sched
