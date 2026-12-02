#include "aios/navi_sched/graph/ClientMasterAddressGraph.h"
#include "autil/StringUtil.h"
#include "navi/builder/GraphBuilder.h"

namespace navi_sched {

class ClientMasterAddressGraph::ResultClosure : public navi::NaviUserResultClosure {
public:
    ResultClosure(const std::shared_ptr<ClientMasterAddressR> &address, uint64_t generation)
        : _address(address), _generation(generation)
    {
        waitDestruct = true;
    }
    void run(navi::NaviUserResultPtr result,
             const std::shared_ptr<navi::ComputeScope> &) override
    {
        if (result) {
            bool eof = false;
            while (!eof) {
                navi::NaviUserData data;
                result->nextData(data, eof);
            }
        }
        _address->clear(_generation);
        autil::ScopedLock lock(_condition);
        _completed = true;
        _condition.broadcast();
    }
    bool completed() const
    {
        autil::ScopedLock lock(_condition);
        return _completed;
    }
    void wait() const
    {
        autil::ScopedLock lock(_condition);
        while (!_completed) {
            _condition.wait();
        }
    }
private:
    std::shared_ptr<ClientMasterAddressR> _address;
    uint64_t _generation;
    mutable autil::ThreadCond _condition;
    bool _completed = false;
};

ClientMasterAddressGraph::ClientMasterAddressGraph(
    const navi::NaviPtr &navi, const std::shared_ptr<ClientMasterAddressR> &address,
    const std::string &clientBizName, const std::string &masterBizName,
    const std::string &agentBizName, const std::string &agentAddress)
    : _navi(navi), _address(address), _clientBizName(clientBizName),
      _masterBizName(masterBizName), _agentBizName(agentBizName)
{
    auto separator = agentAddress.rfind(':');
    if (separator != std::string::npos && separator > 0 &&
        agentAddress.find(':') == separator &&
        autil::StringUtil::fromString(agentAddress.substr(separator + 1), _agentPort) &&
        _agentPort > 0 && _agentPort <= 65535) {
        _agentHost = agentAddress.substr(0, separator);
    }
}

ClientMasterAddressGraph::~ClientMasterAddressGraph() { stop(); }

void ClientMasterAddressGraph::ensureStarted()
{
    autil::ScopedLock lock(_mutex);
    if (_stopped || _agentHost.empty() || _agentBizName.empty() ||
        (_closure && !_closure->completed())) {
        return;
    }
    auto generation = _address->beginStream();
    auto graph = std::make_unique<navi::GraphDef>();
    navi::GraphBuilder builder(graph.get());
    auto agentGraph = builder.newSubGraph(_agentBizName);
    builder.subGraph(agentGraph).directLocation(_agentBizName, _agentHost, _agentPort);
    builder.subGraph(agentGraph).gigProbe(false);
    auto source = builder.node(agentGraph, "master_address_source")
                      .kernel("navi_sched.agent_master_address_source_k")
                      .attr("master_biz_name", _masterBizName);
    auto clientGraph = builder.newSubGraph(_clientBizName);
    builder.subGraph(clientGraph).location(_clientBizName, 1, 0);
    auto store = builder.node(clientGraph, "client_master_address")
                     .kernel("navi_sched.client_master_address_k")
                     .integerAttr("stream_generation", generation);
    source.out("address").to(store.in("address"));
    store.out("done").asGraphOutput("done");
    navi::GraphBuilder::fillHashKey(graph.get());
    navi::ResourceMap resources;
    if (!builder.ok() || !resources.addResource(_address)) {
        return;
    }
    navi::RunGraphParams params;
    params.setResourceBuildMode(navi::RBM_PARALLEL);
    params.setTimeoutMs(int64_t(10) * 365 * 24 * 60 * 60 * 1000);
    params.setTraceLevel("INFO");
    _closure = std::make_shared<ResultClosure>(_address, generation);
    _result = _navi->runLocalGraphAsync(graph.release(), params, resources, _closure.get());
}

void ClientMasterAddressGraph::stop()
{
    navi::NaviUserResultPtr result;
    std::shared_ptr<ResultClosure> closure;
    {
        autil::ScopedLock lock(_mutex);
        _stopped = true;
        result = _result;
        closure = _closure;
    }
    if (result) {
        result->abort(navi::EC_ABORT);
    }
    if (closure) {
        closure->wait();
    }
}

}
