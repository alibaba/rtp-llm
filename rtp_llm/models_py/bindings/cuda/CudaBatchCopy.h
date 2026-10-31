#pragma once

#include <cuda_runtime.h>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace rtp_llm {

// The CUDA batch APIs share per-device submission serialization; the lock
// covers submission only. Each caller owns its stream and completion fence.
inline std::mutex& cudaBatchSubmitMutex(int device_index) {
    static std::mutex registry_mutex;
    static std::unordered_map<int, std::unique_ptr<std::mutex>> mutexes;
    std::lock_guard<std::mutex> registry_lock(registry_mutex);
    auto& mutex = mutexes[device_index];
    if (!mutex)
        mutex = std::make_unique<std::mutex>();
    return *mutex;
}

#if CUDART_VERSION >= 13000 && CUDART_VERSION < 14000
inline cudaMemcpy3DBatchOp makeDeviceHost3DOp(void* host, void* device, size_t width, size_t pitch,
                                              size_t layers, bool d2h) {
    cudaMemcpy3DBatchOp op{};
    op.src.type               = cudaMemcpyOperandTypePointer;
    op.dst.type               = cudaMemcpyOperandTypePointer;
    op.src.op.ptr.ptr         = d2h ? device : host;
    op.dst.op.ptr.ptr         = d2h ? host : device;
    op.src.op.ptr.rowLength   = d2h ? pitch : width;
    op.dst.op.ptr.rowLength   = d2h ? width : pitch;
    op.src.op.ptr.layerHeight = layers;
    op.dst.op.ptr.layerHeight = layers;
    op.extent                 = {width, layers, 1};
    op.srcAccessOrder         = cudaMemcpySrcAccessOrderStream;
    return op;
}
#endif

}  // namespace rtp_llm
