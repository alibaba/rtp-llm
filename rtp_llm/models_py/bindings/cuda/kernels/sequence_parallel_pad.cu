#include "rtp_llm/models_py/bindings/cuda/kernels/sequence_parallel_pad.h"

#include <algorithm>
#include <c10/util/Exception.h>
#if USING_ROCM
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace rtp_llm {

namespace {

__global__ void sequenceParallelPadKernel(SequenceParallelPadParams params) {
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int32_t region_idx = 0; region_idx < params.region_count; ++region_idx) {
        const auto    region      = params.regions[region_idx];
        const int64_t bytes       = region.groups * region.destination_group_bytes;
        const bool    dst_aligned = reinterpret_cast<uintptr_t>(region.destination) % 4 == 0;
        for (int64_t word = tid; word < (bytes + 3) / 4; word += stride) {
            const int64_t offset = word * 4;
            const int64_t group  = region.groups == 1 ? 0 : offset / region.destination_group_bytes;
            const int64_t local  = region.groups == 1 ? offset : offset % region.destination_group_bytes;
            const auto*   source = region.source + group * region.source_group_bytes + local;
            if (dst_aligned && local + 4 <= region.source_group_bytes && offset + 4 <= bytes
                && reinterpret_cast<uintptr_t>(source) % 4 == 0) {
                reinterpret_cast<uint32_t*>(region.destination)[word] = *reinterpret_cast<const uint32_t*>(source);
            } else if (dst_aligned && local >= region.source_group_bytes && local + 4 <= region.destination_group_bytes
                       && offset + 4 <= bytes && local % region.element_bytes == 0
                       && (region.fill_bits == 0 || region.fill_bits == uint64_t(-1) || region.element_bytes <= 4)) {
                uint32_t fill = static_cast<uint32_t>(region.fill_bits);
                if (region.element_bytes == 1)
                    fill = (fill & 255u) * 0x01010101u;
                else if (region.element_bytes == 2)
                    fill = (fill & 65535u) * 0x00010001u;
                reinterpret_cast<uint32_t*>(region.destination)[word] = fill;
            } else {
                // Handle partial words, unaligned destinations, and group boundaries byte-wise,
                // including bool/BF16 rows and the upper word of an int64 Replay field.
                for (int j = 0; j < 4 && offset + j < bytes; ++j) {
                    const int64_t byte     = offset + j;
                    const int64_t g        = byte / region.destination_group_bytes;
                    const int64_t in_group = byte % region.destination_group_bytes;
                    region.destination[byte] =
                        in_group < region.source_group_bytes ?
                            region.source[g * region.source_group_bytes + in_group] :
                            static_cast<uint8_t>(region.fill_bits >> (8 * (in_group % region.element_bytes)));
                }
            }
        }
    }
}

}  // namespace

void invokeSequenceParallelPad(SequenceParallelPadParams params, SequenceParallelPadStream stream) {
    TORCH_CHECK(params.region_count >= 0 && params.region_count <= kMaxSequenceParallelPadRegions,
                "invalid SP padding region count");
    int64_t words = 0;
    for (int i = 0; i < params.region_count; ++i) {
        const auto& region = params.regions[i];
        TORCH_CHECK(region.source && region.destination && region.groups > 0 && region.source_group_bytes > 0
                        && region.destination_group_bytes >= region.source_group_bytes
                        && (region.element_bytes == 1 || region.element_bytes == 2 || region.element_bytes == 4
                            || region.element_bytes == 8),
                    "invalid SP padding region");
        words += (region.groups * region.destination_group_bytes + 3) / 4;
    }
    if (!words)
        return;
    constexpr int threads = 256;
    const int     blocks  = static_cast<int>(std::min<int64_t>((words + threads - 1) / threads, 1024));
    sequenceParallelPadKernel<<<blocks, threads, 0, stream>>>(params);
#if USING_ROCM
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "SP padding kernel failed: ", hipGetErrorString(error));
#else
    const auto error = cudaGetLastError();
    TORCH_CHECK(error == cudaSuccess, "SP padding kernel failed: ", cudaGetErrorString(error));
#endif
}

}  // namespace rtp_llm
