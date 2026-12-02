#include "aios/navi_sched/resource/ClientMasterAddressR.h"
#include "navi/engine/Kernel.h"

namespace navi_sched {

class ClientMasterAddressKernel : public navi::Kernel {
public:
    void def(navi::KernelDefBuilder &builder) const override
    {
        builder.name("navi_sched.client_master_address_k")
            .input("address", MasterAddressData::TYPE_ID)
            .output("done", MasterAddressData::TYPE_ID);
    }
    bool config(navi::KernelConfigContext &ctx) override
    {
        NAVI_JSONIZE(ctx, "stream_generation", _generation);
        return _generation > 0;
    }
    navi::ErrorCode compute(navi::KernelComputeContext &ctx) override
    {
        navi::DataPtr data;
        bool eof = false;
        if (!ctx.getInput(navi::PortIndex(0, navi::INVALID_INDEX), data, eof)) {
            return navi::EC_NONE;
        }
        if (data) {
            auto address = std::dynamic_pointer_cast<MasterAddressData>(data);
            if (!address) {
                return navi::EC_ABORT;
            }
            _address->update(_generation, *address);
        }
        if (eof) {
            _address->clear(_generation);
            return ctx.setOutput(navi::PortIndex(0, navi::INVALID_INDEX), nullptr, true)
                       ? navi::EC_NONE : navi::EC_ABORT;
        }
        return navi::EC_NONE;
    }
private:
    KERNEL_DEPEND_DECLARE();
    KERNEL_DEPEND_ON(ClientMasterAddressR, _address);
    int64_t _generation = 0;
};

REGISTER_KERNEL(ClientMasterAddressKernel);

}
