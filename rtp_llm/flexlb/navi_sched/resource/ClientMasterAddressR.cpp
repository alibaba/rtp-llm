#include "aios/navi_sched/resource/ClientMasterAddressR.h"

namespace navi_sched {

const std::string ClientMasterAddressR::RESOURCE_ID = "navi_sched.client_master_address_r";

ClientMasterAddressR::ClientMasterAddressR() : navi::ExternalResource(RESOURCE_ID, navi::RS_EXTERNAL) {}

void ClientMasterAddressR::setOnAddressChanged(std::function<void()> callback)
{
    autil::ScopedLock lock(_mutex);
    _onAddressChanged = std::move(callback);
}

uint64_t ClientMasterAddressR::beginStream()
{
    autil::ScopedLock lock(_mutex);
    _version = 0;
    _address.clear();
    return ++_generation;
}

bool ClientMasterAddressR::update(uint64_t generation, const MasterAddressData &data)
{
    std::function<void()> changed;
    {
        autil::ScopedLock lock(_mutex);
        if (generation != _generation || data.version <= _version) {
            return false;
        }
        _version = data.version;
        if (_address != data.address) {
            changed = _onAddressChanged;
            _address = data.address;
        }
    }
    if (changed) {
        changed();
    }
    return true;
}

void ClientMasterAddressR::clear(uint64_t generation)
{
    std::function<void()> changed;
    {
        autil::ScopedLock lock(_mutex);
        if (generation == _generation) {
            ++_generation;
            if (!_address.empty()) {
                _address.clear();
                changed = _onAddressChanged;
            }
        }
    }
    if (changed) {
        changed();
    }
}

std::string ClientMasterAddressR::getAddress() const
{
    autil::ScopedLock lock(_mutex);
    return _address;
}

REGISTER_RESOURCE(ClientMasterAddressR);

}
