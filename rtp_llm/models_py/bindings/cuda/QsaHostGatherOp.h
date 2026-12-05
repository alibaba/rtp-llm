#pragma once

#include "rtp_llm/models_py/bindings/RegisterOps.h"

namespace rtp_llm {

void registerPyQsaHostGather(pybind11::module& module);

}  // namespace rtp_llm
