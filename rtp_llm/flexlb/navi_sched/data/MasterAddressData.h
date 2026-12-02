#pragma once

#include "autil/DataBuffer.h"
#include "navi/engine/Data.h"

namespace navi_sched {

class MasterAddressData : public navi::Data {
public:
    MasterAddressData() : navi::Data(TYPE_ID) {}
    void serialize(autil::DataBuffer &buffer) const;
    void deserialize(autil::DataBuffer &buffer);
    static const std::string TYPE_ID;
    uint64_t version = 0;
    std::string address;
};

}
