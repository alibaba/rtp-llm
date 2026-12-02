#pragma once

#include <chrono>
#include <thread>
#include <torch/torch.h>
#include <torch/version.h>

namespace rtp_llm {

#if USING_CUDA || USING_ROCM
inline constexpr bool              kHasDeviceBackend = true;
inline constexpr torch::DeviceType kPreferredDevice  = torch::kCUDA;
#else
inline constexpr bool              kHasDeviceBackend = false;
inline constexpr torch::DeviceType kPreferredDevice  = torch::kCPU;
#endif

/** TensorOptions targeting the active compute device (CUDA/HIP or CPU fallback). */
inline torch::TensorOptions preferredDeviceOptions(c10::ScalarType dtype) {
    return torch::TensorOptions().dtype(dtype).device(kPreferredDevice);
}

inline torch::TensorOptions preferredDeviceOptions(caffe2::TypeMeta dtype) {
    return torch::TensorOptions().dtype(dtype).device(kPreferredDevice);
}

/** TensorOptions for CPU host buffers pinned only when a device backend exists. */
inline torch::TensorOptions maybePinnedHostOptions(c10::ScalarType dtype) {
    return torch::TensorOptions().dtype(dtype).device(torch::kCPU).pinned_memory(kHasDeviceBackend);
}

inline torch::TensorOptions maybePinnedHostOptions(caffe2::TypeMeta dtype) {
    return torch::TensorOptions().dtype(dtype).device(torch::kCPU).pinned_memory(kHasDeviceBackend);
}

/** Pin a CPU tensor when the build supports CUDA/HIP pinned host memory. */
inline torch::Tensor maybePinHost(const torch::Tensor& tensor) {
#if USING_CUDA || USING_ROCM
    if (tensor.defined() && tensor.is_cpu() && !tensor.is_pinned()) {
        return tensor.pin_memory();
    }
#endif
    return tensor;
}

/** Return whether a tensor is defined and resident on the active backend device. */
inline bool tensorOnPreferredDevice(const torch::Tensor& tensor) {
#if USING_CUDA || USING_ROCM
    return tensor.defined() && tensor.is_cuda();
#else
    return tensor.defined();
#endif
}

/** Convert/upload a tensor to int32 on the preferred device (keeping CPU in CPU/TPU builds). */
inline torch::Tensor toPreferredInt32(const torch::Tensor& tensor, bool non_blocking = true) {
    if (!tensor.defined()) {
        return tensor;
    }
#if USING_CUDA || USING_ROCM
    if (tensor.is_cuda() && tensor.scalar_type() == torch::kInt32) {
        return tensor;
    }
    return tensor.to(preferredDeviceOptions(torch::kInt32), non_blocking);
#else
    (void)non_blocking;
    return tensor.scalar_type() == torch::kInt32 ? tensor : tensor.to(torch::kInt32);
#endif
}

/** Upload tensor to the active device when CUDA/HIP is built, or keep as-is on CPU/TPU. */
inline torch::Tensor toPreferredDevice(const torch::Tensor& tensor, bool non_blocking = true) {
#if USING_CUDA || USING_ROCM
    if (!tensor.defined() || tensor.is_cuda()) {
        return tensor;
    }
    return tensor.to(torch::kCUDA, non_blocking);
#else
    (void)non_blocking;
    return tensor;
#endif
}

/** Synchronize a torch::Event across both torch >= 2.9 and older CPU-only wheels. */
inline void synchronizeTorchEvent(const torch::Event& event) {
#if TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9)
    event.synchronize();
#else
    while (!event.query()) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
#endif
}

}  // namespace rtp_llm
