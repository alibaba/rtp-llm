#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcRegionManager.h"

#include "rtp_llm/cpp/utils/Logger.h"

#include <arpa/inet.h>
#include <cstring>
#include <fstream>
#include <ifaddrs.h>
#include <netdb.h>
#include <random>
#include <sys/socket.h>
#include <unistd.h>

#if USING_CUDA
#include <cuda.h>
#include <cuda_runtime_api.h>
#endif

namespace rtp_llm {
namespace transfer {
namespace cuda_ipc {

namespace {

std::string readTrimmedFirstLine(const char* path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        return "";
    }
    std::string line;
    if (!std::getline(in, line)) {
        return "";
    }
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ')) {
        line.pop_back();
    }
    return line;
}

std::string normalizeIpLiteral(const std::string& raw) {
    if (raw.size() >= 2 && raw.front() == '[' && raw.back() == ']') {
        return raw.substr(1, raw.size() - 2);
    }
    return raw;
}

uint64_t processInstanceId(uint64_t pid) {
    static std::mutex           mu;
    static uint64_t             cached_pid = 0;
    static uint64_t             cached_id  = 0;
    std::lock_guard<std::mutex> lock(mu);
    if (cached_id == 0 || cached_pid != pid) {
        std::random_device rd;
        uint64_t           id = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        while (id == 0) {
            id = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        }
        cached_pid = pid;
        cached_id  = id;
    }
    return cached_id;
}

#if USING_CUDA
class ScopedCudaDevice {
public:
    explicit ScopedCudaDevice(int target_device): target_device_(target_device) {
        if (target_device_ < 0) {
            return;
        }
        if (cudaGetDevice(&prev_device_) == cudaSuccess) {
            has_prev_ = true;
            if (prev_device_ != target_device_) {
                if (cudaSetDevice(target_device_) == cudaSuccess) {
                    switched_ = true;
                } else {
                    (void)cudaGetLastError();
                }
            }
        } else {
            (void)cudaGetLastError();
            if (cudaSetDevice(target_device_) == cudaSuccess) {
                switched_ = true;
            } else {
                (void)cudaGetLastError();
            }
        }
    }

    ~ScopedCudaDevice() {
        if (switched_ && has_prev_ && prev_device_ >= 0) {
            if (cudaSetDevice(prev_device_) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

private:
    int  target_device_ = -1;
    int  prev_device_   = -1;
    bool has_prev_      = false;
    bool switched_      = false;
};
#endif

}  // namespace

std::string CudaIpcRegionManager::computeLocalHostId() {
    std::string machine_id = readTrimmedFirstLine("/etc/machine-id");
    std::string boot_id    = readTrimmedFirstLine("/proc/sys/kernel/random/boot_id");
    char        hostname_buf[256] = {};
    std::string hostname;
    if (gethostname(hostname_buf, sizeof(hostname_buf) - 1) == 0) {
        hostname = hostname_buf;
    }
    if (!boot_id.empty() || !machine_id.empty()) {
        return boot_id + ":" + machine_id + ":" + hostname;
    }
    return hostname;
}

std::unordered_set<std::string> CudaIpcRegionManager::collectLocalIps() {
    std::unordered_set<std::string> ips{"127.0.0.1", "::1", "localhost", "0.0.0.0"};
    struct ifaddrs*                 ifaddr = nullptr;
    if (getifaddrs(&ifaddr) == 0) {
        for (struct ifaddrs* ifa = ifaddr; ifa != nullptr; ifa = ifa->ifa_next) {
            if (ifa->ifa_addr == nullptr) {
                continue;
            }
            const int family = ifa->ifa_addr->sa_family;
            if (family != AF_INET && family != AF_INET6) {
                continue;
            }
            char host[NI_MAXHOST] = {};
            const socklen_t len =
                (family == AF_INET) ? sizeof(struct sockaddr_in) : sizeof(struct sockaddr_in6);
            if (getnameinfo(ifa->ifa_addr, len, host, sizeof(host), nullptr, 0, NI_NUMERICHOST) == 0) {
                std::string ip_str(host);
                const auto  zone_pos = ip_str.find('%');
                if (zone_pos != std::string::npos) {
                    ip_str.resize(zone_pos);
                }
                ips.insert(std::move(ip_str));
            }
        }
        freeifaddrs(ifaddr);
    }

    char hostname_buf[256] = {};
    if (gethostname(hostname_buf, sizeof(hostname_buf) - 1) == 0 && hostname_buf[0] != '\0') {
        ips.insert(std::string(hostname_buf));
        struct addrinfo hints{};
        hints.ai_family            = AF_UNSPEC;
        hints.ai_socktype          = SOCK_STREAM;
        struct addrinfo* res       = nullptr;
        if (getaddrinfo(hostname_buf, nullptr, &hints, &res) == 0) {
            for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
                char ip_buf[INET6_ADDRSTRLEN] = {};
                if (p->ai_family == AF_INET) {
                    auto* addr = reinterpret_cast<struct sockaddr_in*>(p->ai_addr);
                    if (inet_ntop(AF_INET, &addr->sin_addr, ip_buf, sizeof(ip_buf)) != nullptr) {
                        ips.insert(std::string(ip_buf));
                    }
                } else if (p->ai_family == AF_INET6) {
                    auto* addr = reinterpret_cast<struct sockaddr_in6*>(p->ai_addr);
                    if (inet_ntop(AF_INET6, &addr->sin6_addr, ip_buf, sizeof(ip_buf)) != nullptr) {
                        ips.insert(std::string(ip_buf));
                    }
                }
            }
            freeaddrinfo(res);
        }
    }
    return ips;
}

CudaIpcRegionManager::CudaIpcRegionManager():
    local_host_id_(computeLocalHostId()),
    local_pid_(static_cast<uint64_t>(getpid())),
    local_instance_id_(processInstanceId(local_pid_)),
    local_ips_(collectLocalIps()) {}

CudaIpcRegionManager::~CudaIpcRegionManager() {
    closeAllPeerMappings();
}

bool CudaIpcRegionManager::isLocalHostIp(const std::string& ip) const {
    return local_ips_.find(normalizeIpLiteral(ip)) != local_ips_.end();
}

bool CudaIpcRegionManager::isCudaAvailable() {
#if USING_CUDA
    int         count = 0;
    cudaError_t err   = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return count > 0;
#else
    return false;
#endif
}

bool CudaIpcRegionManager::registerBuffer(const void* addr, size_t size, int device_index, bool is_cuda) {
    if (addr == nullptr || size == 0 || !is_cuda) {
        return false;
    }
#if USING_CUDA
    cudaPointerAttributes attrs{};
    cudaError_t           attr_err = cudaPointerGetAttributes(&attrs, addr);
    if (attr_err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (attrs.type != cudaMemoryTypeDevice) {
        return false;
    }
    const int        resolved_dev = attrs.device >= 0 ? attrs.device : device_index;
    ScopedCudaDevice guard(resolved_dev);

    // Ensure runtime/primary CUDA context is initialized before cuMemGetAddressRange.
    CUdeviceptr base_dptr = 0;
    size_t      base_size = 0;
    CUresult    cu_err    = cuMemGetAddressRange(&base_dptr, &base_size, reinterpret_cast<CUdeviceptr>(addr));
    if (cu_err == CUDA_ERROR_NOT_INITIALIZED) {
        (void)cudaFree(nullptr);
        cu_err = cuMemGetAddressRange(&base_dptr, &base_size, reinterpret_cast<CUdeviceptr>(addr));
    }
    if (cu_err != CUDA_SUCCESS || base_dptr == 0 || base_size == 0) {
        base_dptr = reinterpret_cast<CUdeviceptr>(addr);
        base_size = size;
    }

    const uintptr_t base_uptr = static_cast<uintptr_t>(base_dptr);
    const uintptr_t addr_uptr = reinterpret_cast<uintptr_t>(addr);
    if (addr_uptr < base_uptr || addr_uptr - base_uptr > base_size
        || size > base_size - (addr_uptr - base_uptr)) {
        base_dptr = reinterpret_cast<CUdeviceptr>(addr);
        base_size = size;
    }

    const uintptr_t final_base = static_cast<uintptr_t>(base_dptr);
    {
        std::lock_guard<std::mutex> lock(local_mutex_);
        auto                        it = local_regions_.find(final_base);
        if (it != local_regions_.end() && addr_uptr >= it->first
            && addr_uptr - it->first <= it->second.region_size
            && size <= it->second.region_size - (addr_uptr - it->first)) {
            return true;
        }
    }

    CudaIpcPoolHandle region;
    region.region_id    = static_cast<uint64_t>(final_base);
    region.base_addr    = static_cast<uint64_t>(final_base);
    region.region_size  = static_cast<uint64_t>(base_size);
    region.device_index = static_cast<int32_t>(resolved_dev);
    region.host_id      = local_host_id_;
    region.pid          = local_pid_;
    region.instance_id  = local_instance_id_;

    cudaIpcMemHandle_t handle{};
    cudaError_t        ipc_err = cudaIpcGetMemHandle(&handle, reinterpret_cast<void*>(final_base));
    if (ipc_err == cudaSuccess) {
        static_assert(sizeof(cudaIpcMemHandle_t) == 64, "cudaIpcMemHandle_t size mismatch");
        std::memcpy(region.ipc_handle.data(), &handle, sizeof(handle));
        region.has_ipc_handle = true;
    } else {
        (void)cudaGetLastError();
        region.has_ipc_handle = false;
        RTP_LLM_LOG_WARNING(
            "cudaIpcGetMemHandle failed for base=%p size=%zu dev=%d err=%s; falling back to same-proc or TCP/RDMA",
            reinterpret_cast<void*>(final_base),
            base_size,
            resolved_dev,
            cudaGetErrorString(ipc_err));
    }

    std::lock_guard<std::mutex> lock(local_mutex_);
    auto [it, inserted] = local_regions_.emplace(final_base, region);
    if (!inserted && region.region_size > it->second.region_size) {
        it->second = std::move(region);
    }
    return true;
#else
    (void)device_index;
    return false;
#endif
}

bool CudaIpcRegionManager::getOrRegisterRegion(
    const void* addr, size_t size, int device_index, bool is_cuda, CudaIpcPoolHandle* out) {
    if (addr == nullptr || size == 0 || !is_cuda || out == nullptr) {
        return false;
    }
    const uintptr_t addr_uptr = reinterpret_cast<uintptr_t>(addr);
    {
        std::lock_guard<std::mutex> lock(local_mutex_);
        auto                        it = local_regions_.upper_bound(addr_uptr);
        if (it != local_regions_.begin()) {
            --it;
            if (addr_uptr >= it->first && addr_uptr - it->first <= it->second.region_size
                && size <= it->second.region_size - (addr_uptr - it->first)) {
                *out = it->second;
                return true;
            }
        }
    }
    if (!registerBuffer(addr, size, device_index, is_cuda)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(local_mutex_);
    auto                        it = local_regions_.upper_bound(addr_uptr);
    if (it != local_regions_.begin()) {
        --it;
        if (addr_uptr >= it->first && addr_uptr - it->first <= it->second.region_size
            && size <= it->second.region_size - (addr_uptr - it->first)) {
            *out = it->second;
            return true;
        }
    }
    return false;
}

std::vector<CudaIpcPoolHandle> CudaIpcRegionManager::exportAllRegions() const {
    std::lock_guard<std::mutex>   lock(local_mutex_);
    std::vector<CudaIpcPoolHandle> out;
    out.reserve(local_regions_.size());
    for (const auto& [addr, region] : local_regions_) {
        (void)addr;
        out.push_back(region);
    }
    return out;
}

bool CudaIpcRegionManager::queryLocalDevice(const void* ptr, int fallback_device, int* out_device) const {
    if (out_device == nullptr) {
        return false;
    }
#if USING_CUDA
    cudaPointerAttributes attrs{};
    cudaError_t           err = cudaPointerGetAttributes(&attrs, ptr);
    if (err == cudaSuccess && attrs.type == cudaMemoryTypeDevice && attrs.device >= 0) {
        *out_device = attrs.device;
        return true;
    }
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    *out_device = fallback_device;
    return false;
#else
    (void)ptr;
    *out_device = fallback_device;
    return false;
#endif
}

bool CudaIpcRegionManager::ensurePeerAccess(int dst_dev, int src_dev, std::string* error_message) {
    if (dst_dev == src_dev) {
        return true;
    }
#if USING_CUDA
    const auto pair = std::make_pair(dst_dev, src_dev);
    {
        std::lock_guard<std::mutex> lock(peer_access_mutex_);
        auto                        it = peer_access_cache_.find(pair);
        if (it != peer_access_cache_.end()) {
            if (!it->second && error_message) {
                *error_message = "cudaDeviceCanAccessPeer disabled for dst_dev=" + std::to_string(dst_dev)
                                 + " src_dev=" + std::to_string(src_dev);
            }
            return it->second;
        }
    }

    int         can_access = 0;
    cudaError_t err        = cudaDeviceCanAccessPeer(&can_access, dst_dev, src_dev);
    if (err != cudaSuccess || can_access == 0) {
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
        }
        if (error_message) {
            *error_message = "cudaDeviceCanAccessPeer returned " + std::to_string(can_access) + " (dst_dev="
                             + std::to_string(dst_dev) + ", src_dev=" + std::to_string(src_dev) + ")";
        }
        std::lock_guard<std::mutex> lock(peer_access_mutex_);
        peer_access_cache_[pair] = false;
        return false;
    }

    ScopedCudaDevice guard(dst_dev);
    err = cudaDeviceEnablePeerAccess(src_dev, 0);
    if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
        if (error_message) {
            *error_message = std::string("cudaDeviceEnablePeerAccess failed: ") + cudaGetErrorString(err);
        }
        std::lock_guard<std::mutex> lock(peer_access_mutex_);
        peer_access_cache_[pair] = false;
        return false;
    }
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
    }
    std::lock_guard<std::mutex> lock(peer_access_mutex_);
    peer_access_cache_[pair] = true;
    return true;
#else
    if (error_message) {
        *error_message = "CUDA support disabled at compile time";
    }
    return false;
#endif
}

PeerResolveStatus CudaIpcRegionManager::resolvePeerRegionPointer(uint64_t                      sender_instance_id,
                                                                 uint64_t                      sender_pid,
                                                                 int                           local_dst_dev,
                                                                 const RemoteRegionDescriptor& remote_region,
                                                                 void**                        out_base_ptr,
                                                                 int*                          out_src_dev,
                                                                 std::string*                  error_message) {
    if (out_base_ptr == nullptr || out_src_dev == nullptr || remote_region.region_id == 0) {
        if (error_message) {
            *error_message = "invalid arguments to resolvePeerRegionPointer";
        }
        return PeerResolveStatus::kError;
    }
#if USING_CUDA
    if (sender_instance_id != 0 && sender_instance_id == local_instance_id_ && sender_pid == local_pid_) {
        void* base_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(remote_region.region_id));
        int   src_dev  = remote_region.device_index;
        (void)queryLocalDevice(base_ptr, remote_region.device_index, &src_dev);
        if (!ensurePeerAccess(local_dst_dev, src_dev, error_message)) {
            return PeerResolveStatus::kPeerUnsupported;
        }
        *out_base_ptr = base_ptr;
        *out_src_dev  = src_dev;
        return PeerResolveStatus::kOk;
    }

    if (!remote_region.has_ipc_handle) {
        if (error_message) {
            *error_message = "remote peer region does not have an exported CUDA IPC handle";
        }
        return PeerResolveStatus::kPeerUnsupported;
    }

    const MappedPeerKey key{local_dst_dev, sender_instance_id, sender_pid, remote_region.region_id};
    {
        std::lock_guard<std::mutex> lock(mapped_mutex_);
        auto                        it = mapped_regions_.find(key);
        if (it != mapped_regions_.end() && it->second.ipc_handle == remote_region.ipc_handle
            && it->second.region_size == remote_region.region_size) {
            *out_base_ptr = it->second.mapped_ptr;
            *out_src_dev  = it->second.src_device;
            return PeerResolveStatus::kOk;
        }
    }

    // Serialize cudaIpcOpenMemHandle per process/context: concurrent opens of the same
    // handle from worker pool threads fail with cudaErrorAlreadyMapped.
    std::lock_guard<std::mutex> open_lock(peer_open_mutex_);
    {
        std::lock_guard<std::mutex> lock(mapped_mutex_);
        auto                        it = mapped_regions_.find(key);
        if (it != mapped_regions_.end()) {
            if (it->second.ipc_handle == remote_region.ipc_handle
                && it->second.region_size == remote_region.region_size) {
                *out_base_ptr = it->second.mapped_ptr;
                *out_src_dev  = it->second.src_device;
                return PeerResolveStatus::kOk;
            }
            // Stale mapping (PID reuse or reallocated base pointer): close before reopening.
            ScopedCudaDevice guard(local_dst_dev);
            if (cudaIpcCloseMemHandle(it->second.mapped_ptr) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            mapped_regions_.erase(it);
        }
    }

    ScopedCudaDevice guard(local_dst_dev);
    // Ensure context on local_dst_dev is active before opening peer IPC handle.
    (void)cudaFree(nullptr);

    cudaIpcMemHandle_t handle{};
    std::memcpy(&handle, remote_region.ipc_handle.data(), sizeof(handle));
    void*       mapped_ptr = nullptr;
    cudaError_t open_err   = cudaIpcOpenMemHandle(&mapped_ptr, handle, cudaIpcMemLazyEnablePeerAccess);
    if (open_err != cudaSuccess || mapped_ptr == nullptr) {
        (void)cudaGetLastError();
        if (error_message) {
            *error_message = std::string("cudaIpcOpenMemHandle failed: ") + cudaGetErrorString(open_err);
        }
        return PeerResolveStatus::kPeerUnsupported;
    }

    int        device_count = 0;
    cudaError_t cnt_err     = cudaGetDeviceCount(&device_count);
    if (cnt_err != cudaSuccess) {
        (void)cudaGetLastError();
        device_count = 0;
    }

    int  src_dev     = -1;
    bool has_src_dev = queryLocalDevice(mapped_ptr, -1, &src_dev);
    if (has_src_dev && src_dev >= 0 && src_dev < device_count) {
        if (!ensurePeerAccess(local_dst_dev, src_dev, error_message)) {
            if (cudaIpcCloseMemHandle(mapped_ptr) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            return PeerResolveStatus::kPeerUnsupported;
        }
    } else {
        // Remote device mapped into UVA (e.g., invisible due to distinct CUDA_VISIBLE_DEVICES);
        // cudaIpcMemLazyEnablePeerAccess already enables access if topology permits,
        // and D2D cudaMemcpyAsync routes through UVA.
        src_dev = -1;
    }

    MappedPeerEntry entry;
    entry.mapped_ptr  = mapped_ptr;
    entry.region_size = remote_region.region_size;
    entry.src_device  = src_dev;
    entry.ipc_handle  = remote_region.ipc_handle;

    {
        std::lock_guard<std::mutex> lock(mapped_mutex_);
        auto [it, inserted] = mapped_regions_.emplace(key, entry);
        if (!inserted) {
            if (cudaIpcCloseMemHandle(mapped_ptr) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            *out_base_ptr = it->second.mapped_ptr;
            *out_src_dev  = it->second.src_device;
            return PeerResolveStatus::kOk;
        }
    }
    *out_base_ptr = mapped_ptr;
    *out_src_dev  = src_dev;
    return PeerResolveStatus::kOk;
#else
    (void)sender_instance_id;
    (void)sender_pid;
    (void)local_dst_dev;
    (void)remote_region;
    (void)out_base_ptr;
    (void)out_src_dev;
    if (error_message) {
        *error_message = "CUDA support disabled at compile time";
    }
    return PeerResolveStatus::kPeerUnsupported;
#endif
}

void CudaIpcRegionManager::closeAllPeerMappings() {
#if USING_CUDA
    std::lock_guard<std::mutex> open_lock(peer_open_mutex_);
    std::lock_guard<std::mutex> lock(mapped_mutex_);
    for (auto& [key, entry] : mapped_regions_) {
        if (entry.mapped_ptr != nullptr) {
            ScopedCudaDevice guard(key.local_dst_dev);
            if (cudaIpcCloseMemHandle(entry.mapped_ptr) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            entry.mapped_ptr = nullptr;
        }
    }
    mapped_regions_.clear();
#endif
}

size_t CudaIpcRegionManager::localRegionCount() const {
    std::lock_guard<std::mutex> lock(local_mutex_);
    return local_regions_.size();
}

size_t CudaIpcRegionManager::openedPeerMappingCount() const {
    std::lock_guard<std::mutex> lock(mapped_mutex_);
    return mapped_regions_.size();
}

std::vector<LocalAllocRange> CudaIpcRegionManager::snapshotLocalAllocRanges() const {
    std::lock_guard<std::mutex>  lock(local_mutex_);
    std::vector<LocalAllocRange> ranges;
    ranges.reserve(local_regions_.size());
    for (const auto& [base_addr, region] : local_regions_) {
        const uintptr_t end_addr = base_addr + static_cast<uintptr_t>(region.region_size);
        ranges.push_back(LocalAllocRange{base_addr, end_addr, region.region_id, region.device_index});
    }
    return ranges;
}

LocalAllocRange CudaIpcRegionManager::queryLocalAllocRange(const void* addr, size_t size, int device_index) const {
    const uintptr_t addr_uptr = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t end_uptr  = addr_uptr + static_cast<uintptr_t>(size);
    if (addr == nullptr || size == 0) {
        return LocalAllocRange{
            addr_uptr, end_uptr, static_cast<uint64_t>(addr_uptr), static_cast<int32_t>(device_index)};
    }
    {
        std::lock_guard<std::mutex> lock(local_mutex_);
        auto                        it = local_regions_.upper_bound(addr_uptr);
        if (it != local_regions_.begin()) {
            --it;
            const uintptr_t reg_base = it->first;
            const uintptr_t reg_end  = reg_base + static_cast<uintptr_t>(it->second.region_size);
            if (addr_uptr >= reg_base && addr_uptr <= reg_end && size <= reg_end - addr_uptr) {
                return LocalAllocRange{reg_base, reg_end, it->second.region_id, it->second.device_index};
            }
        }
    }
#if USING_CUDA
    int resolved_dev = device_index;
    (void)queryLocalDevice(addr, device_index, &resolved_dev);
    ScopedCudaDevice guard(resolved_dev);
    CUdeviceptr      base_dptr = 0;
    size_t           base_size = 0;
    CUresult         cu_err    = cuMemGetAddressRange(&base_dptr, &base_size, reinterpret_cast<CUdeviceptr>(addr));
    if (cu_err == CUDA_SUCCESS && base_dptr != 0 && base_size > 0) {
        const uintptr_t base_uptr = static_cast<uintptr_t>(base_dptr);
        if (addr_uptr >= base_uptr && addr_uptr - base_uptr <= base_size
            && size <= base_size - (addr_uptr - base_uptr)) {
            return LocalAllocRange{
                base_uptr, base_uptr + base_size, static_cast<uint64_t>(base_uptr), static_cast<int32_t>(resolved_dev)};
        }
    }
    return LocalAllocRange{
        addr_uptr, end_uptr, static_cast<uint64_t>(addr_uptr), static_cast<int32_t>(resolved_dev)};
#else
    return LocalAllocRange{addr_uptr, end_uptr, static_cast<uint64_t>(addr_uptr), static_cast<int32_t>(device_index)};
#endif
}

}  // namespace cuda_ipc
}  // namespace transfer
}  // namespace rtp_llm
