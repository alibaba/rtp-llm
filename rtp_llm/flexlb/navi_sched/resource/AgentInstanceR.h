#pragma once

#include "navi/engine/Resource.h"
#include <string>
#include <memory>

namespace navi_sched {

class AgentInstanceR : public navi::Resource {
public:
    void def(navi::ResourceDefBuilder &builder) const override;
    navi::ErrorCode init(navi::ResourceInitContext &ctx) override;
    bool getMeta(std::string &meta) const override;

public:
    static const std::string RESOURCE_ID;

    // The collector keeps this registration alive while its Agent stream is open.
    static std::shared_ptr<const std::string> registerMasterAddress(
        const std::string &masterBizName, const std::string &address);
    static std::string getMasterAddress(const std::string &masterBizName);

private:
    std::string _meta;
};

}
