#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/AlignedHostMemory.h"

#include <cerrno>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>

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

// Excluding pinned cache pages from core dumps is best-effort.
void markHostBlockPoolDontDump(const char* pool_name, void* ptr, size_t size) {
#ifdef MADV_DONTDUMP
    if (ptr == nullptr || size == 0) {
        return;
    }

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        page_size = 4096;
    }

    const auto begin         = reinterpret_cast<uintptr_t>(ptr);
    const auto page_mask     = static_cast<uintptr_t>(page_size - 1);
    const auto aligned_begin = begin & ~page_mask;
    const auto aligned_end   = (begin + size + page_mask) & ~page_mask;
    const auto aligned_size  = static_cast<size_t>(aligned_end - aligned_begin);

    if (madvise(reinterpret_cast<void*>(aligned_begin), aligned_size, MADV_DONTDUMP) != 0) {
        RTP_LLM_LOG_WARNING("madvise MADV_DONTDUMP failed for host block pool, pool_name=%s ptr=%p, size=%zu, "
                            "error=%s",
                            pool_name,
                            ptr,
                            size,
                            std::strerror(errno));
    } else {
        RTP_LLM_LOG_INFO("madvise MADV_DONTDUMP success for host block pool, pool_name=%s ptr=%p, size=%zu, "
                         "aligned_ptr=%p, aligned_size=%zu",
                         pool_name,
                         ptr,
                         size,
                         reinterpret_cast<void*>(aligned_begin),
                         aligned_size);
    }
#else
    RTP_LLM_LOG_WARNING(
        "MADV_DONTDUMP is not defined, host block pool may be included in coredump, pool_name=%s ptr=%p, size=%zu",
        pool_name,
        ptr,
        size);
#endif
}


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

void releaseRegisteredCpuMapping(void* ptr, size_t size_bytes) noexcept {
    if (ptr == nullptr) {
        return;
    }
    std::string error_message;
    if (!unregisterHostMemory(ptr, error_message)) {
        return;
    }
    (void)munmap(ptr, size_bytes);
}

torch::Tensor allocateRegisteredCpuTensor(size_t size_bytes, bool use_memfd, int* shared_memory_fd) {
    RTP_LLM_CHECK(shared_memory_fd != nullptr);
    *shared_memory_fd = -1;
    int fd            = -1;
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
    std::string error_message;
    if (!registerHostMemory(ptr, size_bytes, error_message)) {
        (void)munmap(ptr, size_bytes);
        if (fd >= 0) {
            (void)::close(fd);
        }
        throw std::runtime_error("host memory registration failed: " + error_message);
    }
    try {
        auto tensor = torch::from_blob(
            ptr,
            {static_cast<int64_t>(size_bytes)},
            [size_bytes](void* registered_ptr) { releaseRegisteredCpuMapping(registered_ptr, size_bytes); },
            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
        *shared_memory_fd = fd;
        return tensor;
    } catch (...) {
        releaseRegisteredCpuMapping(ptr, size_bytes);
        if (fd >= 0) {
            (void)::close(fd);
        }
        throw;
    }
}

}  // namespace

AlignedHostMemory::AlignedHostMemory(size_t usable_bytes, size_t alignment, const std::string& allocation_name) {
    if (alignment == 0) {
        throw std::invalid_argument("host memory alignment must be positive");
    }
    if (usable_bytes > std::numeric_limits<size_t>::max() - alignment
        || usable_bytes + alignment > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        throw std::overflow_error("aligned host memory backing size overflow");
    }
    backing_bytes_ = usable_bytes + alignment;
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
            backing_ =
                allocateRegisteredCpuTensor(backing_bytes_, mode == HostPinMode::MEMFD_REGISTER, &shared_memory_fd_);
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
    data_ = reinterpret_cast<uint8_t*>((raw_base + alignment - 1) / alignment * alignment);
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

std::shared_ptr<HostBlockRows> allocatePinnedHostRows(const HostBlockPoolConfig& cfg) {
    // RTP reserves the first physical row in its pinned allocation.
    const size_t total_bytes = HostBlockRows::requiredBytes(cfg, cfg.stride_bytes);
    auto         backing     = std::make_shared<AlignedHostMemory>(total_bytes, cfg.alignment, cfg.pool_name);
    void* const  data        = backing->data();
    markHostBlockPoolDontDump(cfg.pool_name.c_str(), data, total_bytes);
    static constexpr double kBytesPerMB = 1024.0 * 1024.0;
    RTP_LLM_LOG_INFO("backing selected: pool_name=%s payload_bytes=%zu stride_bytes=%zu "
                     "physical_block_count=%zu total_size=%zu bytes total_size_mb=%.2f ptr=%p",
                     cfg.pool_name.c_str(),
                     cfg.payload_bytes,
                     cfg.stride_bytes,
                     cfg.physical_block_count,
                     total_bytes,
                     static_cast<double>(total_bytes) / kBytesPerMB,
                     data);
    return std::make_shared<HostBlockRows>(cfg, data, total_bytes, cfg.stride_bytes, std::move(backing));
}


}  // namespace rtp_llm
