#include "aios/navi_sched/data/MasterAddressData.h"
#include "aios/navi_sched/resource/AgentInstanceR.h"
#include "navi/engine/Kernel.h"

namespace navi_sched {

class AgentMasterAddressSourceKernel : public navi::Kernel {
public:
    ~AgentMasterAddressSourceKernel() override
    {
        if (_pipe) {
            _agent->unsubscribeMasterAddress(_masterBizName, _pipe);
        }
    }
    void def(navi::KernelDefBuilder &builder) const override
    {
        builder.name("navi_sched.agent_master_address_source_k")
            .output("address", MasterAddressData::TYPE_ID);
    }
    bool config(navi::KernelConfigContext &ctx) override
    {
        NAVI_JSONIZE(ctx, "master_biz_name", _masterBizName);
        return !_masterBizName.empty();
    }
    navi::ErrorCode init(navi::KernelInitContext &ctx) override
    {
        _pipe = ctx.createAsyncPipe();
        return _agent->subscribeMasterAddress(_masterBizName, _pipe)
                   ? navi::EC_NONE : navi::EC_INIT_SUB_GRAPH;
    }
    navi::ErrorCode compute(navi::KernelComputeContext &ctx) override
    {
        navi::DataPtr data;
        bool eof = false;
        if (!_pipe->getData(data, eof)) {
            return navi::EC_NONE;
        }
        return ctx.setOutput(navi::PortIndex(0, navi::INVALID_INDEX), data, eof)
                   ? navi::EC_NONE : navi::EC_ABORT;
    }
private:
    KERNEL_DEPEND_DECLARE();
    KERNEL_DEPEND_ON(AgentInstanceR, _agent);
    std::string _masterBizName;
    navi::AsyncPipePtr _pipe;
};

REGISTER_KERNEL(AgentMasterAddressSourceKernel);

}
