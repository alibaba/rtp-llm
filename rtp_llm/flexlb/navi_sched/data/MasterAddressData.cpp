#include "aios/navi_sched/data/MasterAddressData.h"
#include "navi/engine/Type.h"

namespace navi_sched {

const std::string MasterAddressData::TYPE_ID = "NaviSchedMasterAddressType";

void MasterAddressData::serialize(autil::DataBuffer &buffer) const
{
    buffer.write(version);
    buffer.write(address);
}

void MasterAddressData::deserialize(autil::DataBuffer &buffer)
{
    buffer.read(version);
    buffer.read(address);
}

class MasterAddressType : public navi::Type {
public:
    MasterAddressType() : navi::Type(NAVI_TYPE_PARAM, MasterAddressData::TYPE_ID) {}
    navi::TypeErrorCode serialize(navi::TypeContext &ctx,
                                  const navi::DataPtr &data) const override
    {
        auto value = dynamic_cast<MasterAddressData *>(data.get());
        if (!value) {
            return navi::TEC_TYPE_MISMATCH;
        }
        ctx.getDataBuffer().write(value);
        return navi::TEC_NONE;
    }
    navi::TypeErrorCode deserialize(navi::TypeContext &ctx,
                                    navi::DataPtr &data) const override
    {
        MasterAddressData *value = nullptr;
        ctx.getDataBuffer().read(value);
        data.reset(value);
        return value ? navi::TEC_NONE : navi::TEC_NULL_DATA;
    }
};

REGISTER_TYPE(MasterAddressType);

}
