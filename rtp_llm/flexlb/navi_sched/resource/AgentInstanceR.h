#pragma once

#include "navi/engine/Resource.h"
#include <string>
#include <memory>
#include "navi/engine/AsyncPipe.h"

namespace navi_sched { struct AgentMasterAddressState; }

namespace navi_sched {

class AgentInstanceR : public navi::Resource {
public:
    AgentInstanceR();
    void def(navi::ResourceDefBuilder &builder) const override;
    navi::ErrorCode init(navi::ResourceInitContext &ctx) override;
    bool getMeta(std::string &meta) const override;

public:
    static const std::string RESOURCE_ID;

    // The collector keeps this registration alive while its Agent stream is open.
    std::shared_ptr<const std::string> registerMasterAddress(
        const std::string &masterBizName, const std::string &address);
    std::string getMasterAddress(const std::string &masterBizName) const;
    bool subscribeMasterAddress(const std::string &masterBizName,
                                const navi::AsyncPipePtr &pipe);
    void finishMasterAddressStreams();
    void unsubscribeMasterAddress(const std::string &masterBizName,
                                   const navi::AsyncPipePtr &pipe);

private:
    std::string _meta;
    std::shared_ptr<AgentMasterAddressState> _masterAddresses;
};

}
