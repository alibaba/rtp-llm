#pragma once

#include "aios/navi_sched/data/MasterAddressData.h"
#include "navi/engine/Resource.h"
#include "autil/Lock.h"
#include <functional>

namespace navi_sched {

class ClientMasterAddressR : public navi::ExternalResource {
public:
    ClientMasterAddressR();
    uint64_t beginStream();
    void setOnAddressChanged(std::function<void()> callback);
    bool update(uint64_t generation, const MasterAddressData &data);
    void clear(uint64_t generation);
    std::string getAddress() const;
    static const std::string RESOURCE_ID;

private:
    mutable autil::ThreadMutex _mutex;
    uint64_t _generation = 0;
    uint64_t _version = 0;
    std::string _address;
    std::function<void()> _onAddressChanged;
};

}
