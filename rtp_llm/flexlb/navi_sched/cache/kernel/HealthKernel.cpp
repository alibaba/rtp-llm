#include "resource/StoreR.h"
#include "aios/navi_sched/cache/proto/Health.pb.h"
#include "navi/engine/Kernel.h"
#include "navi/rpc_server/NaviArpcRequestData.h"
#include "navi/rpc_server/NaviArpcResponseData.h"

namespace navi_sched {
namespace cache {
class HealthKernel : public navi::Kernel {
public:
    void def(navi::KernelDefBuilder &builder) const override {
        builder.name("navi_sched.cache.health_k").output("out", "");
    }
    navi::ErrorCode compute(navi::KernelComputeContext &ctx) override {
        if (!_request || _request->isStopping() || !_store->healthy()) { return navi::EC_ABORT; }
        auto response = new HealthResponse();
        response->set_accepted(true);
        return ctx.setOutput(0, std::make_shared<navi::NaviArpcResponseData>(response), true)
            ? navi::EC_NONE : navi::EC_ABORT;
    }
private:
    KERNEL_DEPEND_DECLARE();
    KERNEL_DEPEND_ON(StoreR, _store);
    KERNEL_NAMED_DATA(navi::NaviArpcRequestData, _request, StoreR::HEALTH_REQUEST_NAME);
};
REGISTER_KERNEL(HealthKernel);
} // namespace cache
} // namespace navi_sched
