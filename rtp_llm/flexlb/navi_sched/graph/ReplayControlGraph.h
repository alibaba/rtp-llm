#pragma once

#include "aios/navi_sched/resource/ReplayClientR.h"
#include "autil/Log.h"
#include "navi/engine/Navi.h"

#include <atomic>
#include <functional>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace navi_sched {

class ReplayControlGraph {
public:
    ReplayControlGraph(const navi::NaviPtr &navi,
                       const ReplayClientRPtr &clientResource,
                       const std::string &clientBizName,
                       const std::string &masterBizName,
                       std::function<bool(std::string &)> masterAddressResolver = {});
    ~ReplayControlGraph();

    bool start();
    void stop();
    bool running() const;
    void reconnect();

private:
    static std::unique_ptr<navi::GraphDef> buildGraph(
        const std::string &clientBizName, const std::string &masterBizName,
        const std::string &masterAddress = {});
    void supervise();

private:
    struct State {
        std::atomic<bool> running{false};
        std::atomic<bool> stopping{false};
        std::atomic<uint64_t> addressRevision{0};
        std::mutex mutex;
        std::condition_variable condition;
    };

    navi::NaviPtr _navi;
    ReplayClientRPtr _clientResource;
    std::string _clientBizName;
    std::string _masterBizName;
    std::function<bool(std::string &)> _masterAddressResolver;
    navi::NaviUserResultPtr _userResult;
    std::shared_ptr<State> _state;
    std::thread _supervisorThread;

private:
    AUTIL_LOG_DECLARE();
};

}
