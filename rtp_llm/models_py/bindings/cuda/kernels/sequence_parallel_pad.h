#pragma once

#include <cstdint>
#if USING_ROCM
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime_api.h>
#endif

namespace rtp_llm {

#if USING_ROCM
using SequenceParallelPadStream = hipStream_t;
#else
using SequenceParallelPadStream = cudaStream_t;
#endif

constexpr int kMaxSequenceParallelPadRegions = 32;

struct SequenceParallelPadRegion {
    const uint8_t* source                  = nullptr;
    uint8_t*       destination             = nullptr;
    int64_t        source_group_bytes      = 0;
    int64_t        destination_group_bytes = 0;
    int64_t        groups                  = 1;
    uint64_t       fill_bits               = 0;
    int32_t        element_bytes           = 0;
};

struct SequenceParallelPadParams {
    int32_t                   region_count = 0;
    SequenceParallelPadRegion regions[kMaxSequenceParallelPadRegions];
};

void invokeSequenceParallelPad(SequenceParallelPadParams params, SequenceParallelPadStream stream);

}  // namespace rtp_llm
