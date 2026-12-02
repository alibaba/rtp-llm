#pragma once

#include "data/OperationData.h"

namespace navi_sched {
namespace cache {
inline const std::string COMMAND_DATA_TYPE = "navi_sched.cache.local_command";
inline const std::string REPLY_DATA_TYPE = "navi_sched.cache.local_reply";
class CallClosure {
public:
    virtual ~CallClosure() = default;
    // Called by the local Navi dispatch kernel; implementations must not wait.
    virtual void run(size_t index, const std::shared_ptr<OperationData> &reply) = 0;
};

// Local AsyncPipe envelopes. Only OperationData crosses the network boundary;
// closures and their ownership never enter wire serialization.
class CommandData : public navi::Data {
public:
    CommandData() : navi::Data(COMMAND_DATA_TYPE) {}
    std::shared_ptr<OperationData> request;
    std::shared_ptr<CallClosure> closure;
    size_t index = 0;
};
class ReplyData : public navi::Data {
public:
    ReplyData() : navi::Data(REPLY_DATA_TYPE) {}
    std::shared_ptr<OperationData> reply;
    std::shared_ptr<CallClosure> closure;
    size_t index = 0;
};
} // namespace cache
} // namespace navi_sched
