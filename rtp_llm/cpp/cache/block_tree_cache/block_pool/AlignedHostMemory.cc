#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/AlignedHostMemory.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#if __has_include(<linux/memfd.h>)
#include <linux/memfd.h>
#endif

#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostMemoryRegistration.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

#if USING_CUDA
#include <ATen/Context.h>
#include <cuda_runtime.h>
#endif

namespace rtp_llm {
namespace {

enum class HostPinMode {
#if USING_CUDA
    CUDA_ALLOCATOR,
#endif
    ALLOCATOR,
    REGISTER,
    MEMFD_REGISTER
};

HostPinMode hostPinMode() {
    const char* value = std::getenv("RTP_LLM_HOST_BLOCK_POOL_PIN_MODE");
    if (value == nullptr) {
#if USING_CUDA
        return HostPinMode::CUDA_ALLOCATOR;
#else
        return HostPinMode::ALLOCATOR;
#endif
    }
    if (std::string(value) == "allocator") {
        return HostPinMode::ALLOCATOR;
    }
    if (std::string(value) == "register") {
        return HostPinMode::REGISTER;
    }
    if (std::string(value) == "memfd_register") {
        return HostPinMode::MEMFD_REGISTER;
    }
    throw std::invalid_argument(std::string("invalid RTP_LLM_HOST_BLOCK_POOL_PIN_MODE='") + value
                                + "', expected 'register', 'memfd_register', or 'allocator'");
}

size_t systemPageSize() {
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    return page_sz > 0 ? static_cast<size_t>(page_sz) : 4096ULL;
}

void releaseRegisteredCpuMapping(void* ptr,
                                 size_t size_bytes,
                                 const std::vector<void*>& registered_ptrs) noexcept {
    if (ptr == nullptr) {
        return;
    }
    std::string error_message;
    bool all_unregistered = true;
    for (void* reg_ptr : registered_ptrs) {
        if (!unregisterHostMemory(reg_ptr, error_message)) {
            all_unregistered = false;
        }
    }
    if (all_unregistered) {
        (void)munmap(ptr, size_bytes);
    }
}

torch::Tensor allocateRegisteredCpuTensor(size_t size_bytes,
                                           bool use_memfd,
                                           size_t effective_alignment,
                                           size_t block_stride_bytes,
                                           size_t max_register_chunk_bytes,
                                           int* shared_memory_fd) {
    RTP_LLM_CHECK(shared_memory_fd != nullptr);
    *shared_memory_fd    = -1;
    const size_t page_sz = systemPageSize();
    RTP_LLM_CHECK_WITH_INFO(max_register_chunk_bytes > 0 && max_register_chunk_bytes % page_sz == 0,
                            "max_register_chunk_bytes must be a positive multiple of page size");
    size_t chunk_step = max_register_chunk_bytes;
    if (block_stride_bytes > 0) {
        const size_t unit_bytes = std::lcm(page_sz, block_stride_bytes);
        RTP_LLM_CHECK_WITH_INFO(unit_bytes <= max_register_chunk_bytes,
                                "lcm(page_size, block_stride_bytes)=%zu exceeds max_register_chunk_bytes=%zu",
                                unit_bytes,
                                max_register_chunk_bytes);
        chunk_step = (max_register_chunk_bytes / unit_bytes) * unit_bytes;
    }
    int fd = -1;
    if (use_memfd) {
#if defined(SYS_memfd_create) && defined(MFD_CLOEXEC)
        fd = static_cast<int>(::syscall(SYS_memfd_create, "rtp_llm_block_tree_host_pool", MFD_CLOEXEC));
        if (fd < 0) {
            throw std::runtime_error(std::string("memfd_create failed: ") + std::strerror(errno));
        }
        if (::ftruncate(fd, static_cast<off_t>(size_bytes)) != 0) {
            const int saved_errno = errno;
            (void)::close(fd);
            throw std::runtime_error(std::string("memfd ftruncate failed: ") + std::strerror(saved_errno));
        }
#else
        throw std::runtime_error("memfd host block pool is not supported by this platform's headers");
#endif
    }
    void* ptr = mmap(
        nullptr, size_bytes, PROT_READ | PROT_WRITE, use_memfd ? MAP_SHARED : (MAP_PRIVATE | MAP_ANONYMOUS), fd, 0);
    if (ptr == MAP_FAILED) {
        if (fd >= 0) {
            (void)::close(fd);
        }
        throw std::runtime_error(std::string("host pool mmap failed: ") + std::strerror(errno));
    }

    const auto raw_base = reinterpret_cast<uintptr_t>(ptr);
    const auto aligned_base =
        (raw_base + effective_alignment - 1) / effective_alignment * effective_alignment;
    const size_t prefix_bytes = static_cast<size_t>(aligned_base - raw_base);
    std::vector<std::pair<size_t, size_t>> slices;
    size_t offset = 0;
    if (block_stride_bytes > 0 && prefix_bytes > 0 && prefix_bytes < size_bytes) {
        slices.emplace_back(0, prefix_bytes);
        offset = prefix_bytes;
    }
    for (; offset < size_bytes; offset += chunk_step) {
        slices.emplace_back(offset, std::min(chunk_step, size_bytes - offset));
    }

    auto reg_ptrs = std::make_shared<std::vector<void*>>();
    reg_ptrs->reserve(slices.size());
    std::string error_message;
    for (const auto& [slice_offset, slice_bytes] : slices) {
        void* slice_ptr = static_cast<uint8_t*>(ptr) + slice_offset;
        if (!registerHostMemory(slice_ptr, slice_bytes, error_message)) {
            for (void* prev_ptr : *reg_ptrs) {
                std::string ignored_err;
                (void)unregisterHostMemory(prev_ptr, ignored_err);
            }
            (void)munmap(ptr, size_bytes);
            if (fd >= 0) {
                (void)::close(fd);
            }
            throw std::runtime_error("host memory registration failed at offset " + std::to_string(slice_offset) + ": "
                                     + error_message);
        }
        reg_ptrs->push_back(slice_ptr);
    }

    try {
        auto tensor = torch::from_blob(
            ptr,
            {static_cast<int64_t>(size_bytes)},
            [size_bytes, reg_ptrs](void* registered_ptr) {
                releaseRegisteredCpuMapping(registered_ptr, size_bytes, *reg_ptrs);
            },
            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
        *shared_memory_fd = fd;
        return tensor;
    } catch (...) {
        releaseRegisteredCpuMapping(ptr, size_bytes, *reg_ptrs);
        if (fd >= 0) {
            (void)::close(fd);
        }
        throw;
    }
}

}  // namespace

AlignedHostMemory::AlignedHostMemory(size_t             usable_bytes,
                                     size_t             alignment,
                                     const std::string& allocation_name,
                                     size_t             block_stride_bytes,
                                     size_t             max_register_chunk_bytes) {
    if (alignment == 0) {
        throw std::invalid_argument("host memory alignment must be positive");
    }
    const size_t effective_alignment =
        (block_stride_bytes > 0) ? std::lcm(alignment, systemPageSize()) : alignment;
    if (usable_bytes > std::numeric_limits<size_t>::max() - effective_alignment
        || usable_bytes + effective_alignment > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        throw std::overflow_error("aligned host memory backing size overflow");
    }
    backing_bytes_ = usable_bytes + effective_alignment;
    try {
        const auto mode = hostPinMode();
#if USING_CUDA
        // ATen recognizes externally pinned pointers only after CUDA initialization.
        at::globalContext().lazyInitDevice(at::kCUDA);
        if (mode == HostPinMode::CUDA_ALLOCATOR) {
            // Preserve the exact-size default instead of rounding long-lived
            // pools up through PyTorch's caching host allocator.
            void*      allocation = nullptr;
            const auto status     = cudaHostAlloc(&allocation, backing_bytes_, cudaHostAllocDefault);
            if (status != cudaSuccess) {
                throw std::runtime_error(cudaGetErrorString(status));
            }
            pinned_allocation_.reset(allocation, [](void* ptr) { cudaFreeHost(ptr); });
        } else
#endif
            if (mode == HostPinMode::ALLOCATOR) {
            backing_ =
                torch::empty({static_cast<int64_t>(backing_bytes_)},
                             torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU).pinned_memory(true));
        } else {
            if (!hostMemoryRegistrationSupported()) {
                throw std::runtime_error("registered host block pool is not supported by this device backend");
            }
            backing_ = allocateRegisteredCpuTensor(backing_bytes_,
                                                   mode == HostPinMode::MEMFD_REGISTER,
                                                   effective_alignment,
                                                   block_stride_bytes,
                                                   max_register_chunk_bytes,
                                                   &shared_memory_fd_);
            registered_ = true;
        }
    } catch (const std::exception& e) {
        RTP_LLM_FAIL("allocate pinned host memory failed, allocation=%s usable_bytes=%zu error=%s",
                     allocation_name.c_str(),
                     usable_bytes,
                     e.what());
    }
    RTP_LLM_CHECK_WITH_INFO(pinned_allocation_ || registered_ || backing_.is_pinned(),
                            "host allocation [%s] must use pinned CPU memory",
                            allocation_name.c_str());

#if USING_ROCM
    // Host/staging blocks may later be copied to GPU caches consumed by Gluon
    // PA. Keep unused lanes finite, matching device-pool initialization.
    backing_.zero_();
#endif

    const auto raw_base =
        reinterpret_cast<uintptr_t>(pinned_allocation_ ? pinned_allocation_.get() : backing_.data_ptr<uint8_t>());
    data_ = reinterpret_cast<uint8_t*>(
        (raw_base + effective_alignment - 1) / effective_alignment * effective_alignment);
}

AlignedHostMemory::~AlignedHostMemory() {
    backing_ = torch::Tensor();
    if (shared_memory_fd_ >= 0) {
        (void)::close(shared_memory_fd_);
    }
}

uint8_t* AlignedHostMemory::data() const {
    return data_;
}

bool AlignedHostMemory::isRegistered() const {
    return registered_;
}

size_t AlignedHostMemory::backingBytes() const {
    return backing_bytes_;
}

}  // namespace rtp_llm
