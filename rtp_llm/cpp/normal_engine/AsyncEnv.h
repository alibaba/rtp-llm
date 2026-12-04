#pragma once

#include <torch/all.h>

namespace rtp_llm {

inline bool isDeviceInputSupported() {
#if USING_CUDA || USING_ROCM
    return torch::cuda::is_available();
#else
    return false;
#endif
}

}  // namespace rtp_llm
