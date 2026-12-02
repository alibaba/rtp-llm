#include "aios/navi_sched/resource/AgentInstanceR.h"
#include <autil/TimeUtility.h>
#include <atomic>
#include <algorithm>
#include "aios/navi_sched/data/MasterAddressData.h"
#include <map>
#include <iterator>
#include <mutex>
#include <vector>

namespace navi_sched {
static std::atomic<uint64_t> AGENT_INSTANCE_SEQUENCE{0};
struct AgentMasterAddressState {
    struct Biz {
        uint64_t version = 1;
        std::string address;
        std::vector<std::weak_ptr<const std::string>> registrations;
        std::vector<std::weak_ptr<navi::AsyncPipe>> subscribers;
    };
    std::mutex mutex;
    bool stopping = false;
    std::map<std::string, Biz> bizs;

    static std::shared_ptr<const std::string> latest(Biz &biz)
    {
        while (!biz.registrations.empty()) {
            auto registration = biz.registrations.back().lock();
            if (registration) {
                return registration;
            }
            biz.registrations.pop_back();
        }
        return {};
    }

    void publish(const std::string &name)
    {
        std::vector<navi::AsyncPipePtr> pipes;
        auto data = std::make_shared<MasterAddressData>();
        std::shared_ptr<const std::string> current;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto &biz = bizs[name];
            current = latest(biz);
            const auto address = current ? *current : std::string();
            if (address == biz.address) {
                return;
            }
            biz.address = address;
            data->address = address;
            data->version = ++biz.version;
            for (auto it = biz.subscribers.begin(); it != biz.subscribers.end();) {
                auto pipe = it->lock();
                if (!pipe) {
                    it = biz.subscribers.erase(it);
                } else {
                    pipes.emplace_back(std::move(pipe));
                    ++it;
                }
            }
        }
        for (const auto &pipe : pipes) {
            pipe->setData(data);
        }
    }
};

AgentInstanceR::AgentInstanceR()
    : _masterAddresses(std::make_shared<AgentMasterAddressState>())
{
}

std::shared_ptr<const std::string> AgentInstanceR::registerMasterAddress(
    const std::string &masterBizName, const std::string &address)
{
    if (masterBizName.empty() || address.empty()) {
        return nullptr;
    }
    auto state = _masterAddresses;
    std::weak_ptr<AgentMasterAddressState> weakState = state;
    auto registration = std::shared_ptr<const std::string>(
        new std::string(address), [weakState, masterBizName](const std::string *value) {
            delete value;
            if (auto state = weakState.lock()) {
                state->publish(masterBizName);
            }
        });
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        auto &registrations = state->bizs[masterBizName].registrations;
        registrations.erase(std::remove_if(registrations.begin(), registrations.end(),
                                           [](const auto &item) { return item.expired(); }),
                            registrations.end());
        registrations.emplace_back(registration);
    }
    state->publish(masterBizName);
    return registration;
}

std::string AgentInstanceR::getMasterAddress(const std::string &masterBizName) const
{
    std::lock_guard<std::mutex> lock(_masterAddresses->mutex);
    auto it = _masterAddresses->bizs.find(masterBizName);
    return it == _masterAddresses->bizs.end() ? std::string() : it->second.address;
}

bool AgentInstanceR::subscribeMasterAddress(const std::string &masterBizName,
                                            const navi::AsyncPipePtr &pipe)
{
    if (masterBizName.empty() || !pipe) {
        return false;
    }
    auto data = std::make_shared<MasterAddressData>();
    {
        std::lock_guard<std::mutex> lock(_masterAddresses->mutex);
        if (!_masterAddresses->stopping) {
            auto &biz = _masterAddresses->bizs[masterBizName];
            biz.subscribers.emplace_back(pipe);
            data->version = biz.version;
            data->address = biz.address;
        }
    }
    if (!data->version) {
        return pipe->setEof() == navi::EC_NONE;
    }
    return pipe->setData(data) == navi::EC_NONE;
}

void AgentInstanceR::unsubscribeMasterAddress(const std::string &masterBizName,
                                               const navi::AsyncPipePtr &pipe)
{
    std::lock_guard<std::mutex> lock(_masterAddresses->mutex);
    auto it = _masterAddresses->bizs.find(masterBizName);
    if (it == _masterAddresses->bizs.end()) {
        return;
    }
    auto &subscribers = it->second.subscribers;
    subscribers.erase(std::remove_if(subscribers.begin(), subscribers.end(),
                                     [&](const auto &item) {
                                         auto subscriber = item.lock();
                                         return !subscriber || subscriber == pipe;
                                     }), subscribers.end());
}

void AgentInstanceR::finishMasterAddressStreams()
{
    std::vector<navi::AsyncPipePtr> pipes;
    {
        std::lock_guard<std::mutex> lock(_masterAddresses->mutex);
        _masterAddresses->stopping = true;
        for (auto &entry : _masterAddresses->bizs) {
            for (const auto &subscriber : entry.second.subscribers) {
                if (auto pipe = subscriber.lock()) {
                    pipes.emplace_back(std::move(pipe));
                }
            }
            entry.second.subscribers.clear();
        }
    }
    for (const auto &pipe : pipes) {
        pipe->setEof();
    }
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
