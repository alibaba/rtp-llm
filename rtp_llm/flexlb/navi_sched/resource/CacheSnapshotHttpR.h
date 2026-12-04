#pragma once

#include "navi/engine/AsyncPipe.h"
#include "navi/engine/Data.h"
#include "navi/engine/Resource.h"
#include "navi/resource/GigClientR.h"

namespace navi_sched {

class CacheSnapshotReply : public navi::Data {
public:
    CacheSnapshotReply();
    uint64_t generation = 0;
    size_t nodeIndex = 0;
    int64_t startedUs = 0;
    int64_t completedUs = 0;
    int64_t deadlineUs = 0;
    size_t maxBodyBytes = 0;
    multi_call::ReplyPtr reply;
    bool ok = false;
    bool compact = false;
    std::string body;
    // Response validation and copying run on Navi compute, not the callback.
    void unpack();
private:
    bool _unpacked = false;
};

class CacheSnapshotHttpR : public navi::Resource {
public:
    static const std::string RESOURCE_ID;
    void def(navi::ResourceDefBuilder &builder) const override;
    navi::ErrorCode init(navi::ResourceInitContext &ctx) override;
    // Only the existing connector's node endpoint and session are accepted.
    // False means no call started and no completion will arrive.
    bool query(const std::string &target, const std::string &sessionId,
               int64_t deadlineUs, size_t maxBodyBytes,
               const navi::AsyncPipePtr &pipe, uint64_t generation, size_t nodeIndex);
    static bool validTarget(const std::string &target);
private:
    navi::GigClientR *_gigClientR = nullptr;
};

} // namespace navi_sched
