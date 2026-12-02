#include "aios/navi_sched/resource/AgentInstanceR.h"
#include <autil/TimeUtility.h>
#include <atomic>
#include <map>
#include <iterator>
#include <mutex>
#include <vector>

namespace navi_sched {
static std::atomic<uint64_t> AGENT_INSTANCE_SEQUENCE{0};
namespace {
std::mutex MASTER_ADDRESSES_MUTEX;
std::map<std::string, std::vector<std::weak_ptr<const std::string>>> MASTER_ADDRESSES;
}

std::shared_ptr<const std::string> AgentInstanceR::registerMasterAddress(
    const std::string &masterBizName, const std::string &address)
{
    if (masterBizName.empty() || address.empty()) {
        return nullptr;
    }
    auto registration = std::make_shared<const std::string>(address);
    std::lock_guard<std::mutex> lock(MASTER_ADDRESSES_MUTEX);
    auto &addresses = MASTER_ADDRESSES[masterBizName];
    for (auto it = addresses.begin(); it != addresses.end();) {
        it = it->expired() ? addresses.erase(it) : std::next(it);
    }
    addresses.emplace_back(registration);
    return registration;
}

std::string AgentInstanceR::getMasterAddress(const std::string &masterBizName)
{
    std::lock_guard<std::mutex> lock(MASTER_ADDRESSES_MUTEX);
    auto it = MASTER_ADDRESSES.find(masterBizName);
    if (it == MASTER_ADDRESSES.end()) {
        return {};
    }
    auto &addresses = it->second;
    while (!addresses.empty()) {
        auto address = addresses.back().lock();
        if (address) {
            return *address;
        }
        addresses.pop_back();
    }
    MASTER_ADDRESSES.erase(it);
    return {};
}

const std::string AgentInstanceR::RESOURCE_ID = "navi_sched.agent_instance_r";

void AgentInstanceR::def(navi::ResourceDefBuilder &builder) const
{
    builder.name(RESOURCE_ID, navi::RS_BIZ);
}

navi::ErrorCode AgentInstanceR::init(navi::ResourceInitContext &)
{
    _meta = std::to_string(autil::TimeUtility::currentTime()) + "_" +
            std::to_string(AGENT_INSTANCE_SEQUENCE.fetch_add(1));
    return navi::EC_NONE;
}

bool AgentInstanceR::getMeta(std::string &meta) const
{
    meta = _meta;
    return !meta.empty();
}

REGISTER_RESOURCE(AgentInstanceR);

}
