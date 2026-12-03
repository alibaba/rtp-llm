#pragma once

#include <memory>
#include <string>
#include <vector>

#include "graph/Runtime.h"
#include "data/CallData.h"
#include "navi/engine/AsyncPipe.h"
#include "navi/engine/Resource.h"

namespace navi_sched {
namespace cache {

class ChannelR : public navi::ExternalResource {
public:
    static const std::string RESOURCE_ID;
    ChannelR();
    ~ChannelR() override;
    bool start(const std::shared_ptr<navi::Navi> &navi, const std::string &biz);
    void stop();
    void ensure(const std::vector<Node> &nodes);
    void watch(const std::shared_ptr<multi_call::SearchService> &search, const std::string &biz);
    std::map<std::string, uint64_t> connectionStats() const;
    int64_t capacity(const Node &node) const;
    using Tickets = std::vector<std::pair<std::string, uint64_t>>;
    Tickets submit(
        const std::vector<Node> &nodes, const std::vector<std::shared_ptr<OperationData>> &requests,
        const std::shared_ptr<CallClosure> &closure);
    void cancel(const Tickets &tickets);
    bool isPending(const std::string &id, uint64_t generation, uint64_t requestId) const;
    void installManager(const navi::AsyncPipePtr &pipe);
    void installDispatch(const navi::AsyncPipePtr &pipe);
    bool refresh();
    bool install(const std::string &id, uint64_t generation, const navi::AsyncPipePtr &pipe);
    void receive(const std::string &id, uint64_t generation, const std::shared_ptr<OperationData> &reply);
    void closed(const std::string &id, uint64_t generation, int32_t naviError = 0);

private:
    std::shared_ptr<ChannelR> self();
    class Impl;
    std::unique_ptr<Impl> _impl;
};

} // namespace cache
} // namespace navi_sched
