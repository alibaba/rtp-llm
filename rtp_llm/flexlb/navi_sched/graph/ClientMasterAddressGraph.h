#pragma once

#include "aios/navi_sched/resource/ClientMasterAddressR.h"
#include "navi/engine/Navi.h"
#include "navi/engine/NaviUserResult.h"
#include "autil/Lock.h"

namespace navi_sched {

class ClientMasterAddressGraph {
public:
    ClientMasterAddressGraph(const navi::NaviPtr &navi,
                             const std::shared_ptr<ClientMasterAddressR> &address,
                             const std::string &clientBizName,
                             const std::string &masterBizName,
                             const std::string &agentBizName,
                             const std::string &agentAddress);
    ~ClientMasterAddressGraph();
    bool valid() const { return !_agentHost.empty(); }
    void ensureStarted();
    void stop();

private:
    class ResultClosure;
    navi::NaviPtr _navi;
    std::shared_ptr<ClientMasterAddressR> _address;
    std::string _clientBizName;
    std::string _masterBizName;
    std::string _agentBizName;
    std::string _agentHost;
    int32_t _agentPort = 0;
    autil::ThreadMutex _mutex;
    bool _stopped = false;
    navi::NaviUserResultPtr _result;
    std::shared_ptr<ResultClosure> _closure;
};

}
