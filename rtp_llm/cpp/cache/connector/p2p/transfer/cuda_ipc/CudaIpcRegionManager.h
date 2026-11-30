#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace rtp_llm {
namespace transfer {
namespace cuda_ipc {

/// Exported metadata for a contiguous CUDA pool / buffer allocation.
struct CudaIpcPoolHandle {
    uint64_t                region_id      = 0;  // Raw base address in exporting process
    uint64_t                base_addr      = 0;
    uint64_t                region_size    = 0;
    int32_t                 device_index   = 0;
    std::array<uint8_t, 64> ipc_handle{};
    bool                    has_ipc_handle = false;
    std::string             host_id;
    uint64_t                pid            = 0;
    uint64_t                instance_id    = 0;
};

struct RemoteRegionDescriptor {
    uint64_t                region_id      = 0;
    int32_t                 device_index   = 0;
    uint64_t                region_size    = 0;
    std::array<uint8_t, 64> ipc_handle{};
    bool                    has_ipc_handle = false;
};

struct LocalAllocRange {
    uintptr_t base_addr    = 0;
    uintptr_t end_addr     = 0;
    uint64_t  region_id    = 0;
    int32_t   device_index = 0;
};

enum class PeerResolveStatus {
    kOk = 0,
    kPeerUnsupported,
    kError,
};

/**
 * Manages CUDA IPC handle export for local GPU memory pools and deduplicated
 * peer IPC memory handle mapping (`cudaIpcOpenMemHandle` once per region and
 * `cudaIpcCloseMemHandle` on close/teardown). Also supports same-process
 * peer device access without IPC handle open/close.
 */
class CudaIpcRegionManager {
public:
    CudaIpcRegionManager();
    ~CudaIpcRegionManager();

    CudaIpcRegionManager(const CudaIpcRegionManager&)            = delete;
    CudaIpcRegionManager& operator=(const CudaIpcRegionManager&) = delete;

    /// Returns a stable host identifier shared by processes on the same OS kernel.
    static std::string computeLocalHostId();

    const std::string& localHostId() const {
        return local_host_id_;
    }

    uint64_t localPid() const {
        return local_pid_;
    }

    uint64_t localInstanceId() const {
        return local_instance_id_;
    }

    /// True if `ip` resolves to this host (127.0.0.1, ::1, localhost, local NIC IPs).
    bool isLocalHostIp(const std::string& ip) const;

    /// Register a local buffer pointer and export its underlying base allocation's
    /// CUDA IPC handle once per distinct allocation range.
    bool registerBuffer(const void* addr, size_t size, int device_index, bool is_cuda);

    /// Find an already-registered base region covering [addr, addr + size), or
    /// lazily register if possible. Returns false if addr is not a CUDA device ptr.
    bool getOrRegisterRegion(const void* addr, size_t size, int device_index, bool is_cuda, CudaIpcPoolHandle* out);

    /// Snapshot all currently exported local base pool handles.
    std::vector<CudaIpcPoolHandle> exportAllRegions() const;

    /// Snapshot sorted local allocation intervals `[base_addr, end_addr)` for span coalescing.
    std::vector<LocalAllocRange> snapshotLocalAllocRanges() const;

    /// Query the underlying CUDA allocation range covering `[addr, addr + size)` without exporting IPC handles.
    LocalAllocRange queryLocalAllocRange(const void* addr, size_t size, int device_index) const;

    /// Resolve a peer buffer base pointer in the local context for `local_dst_dev`.
    /// Cross-process handles are opened once with `cudaIpcOpenMemHandle` and cached.
    PeerResolveStatus resolvePeerRegionPointer(uint64_t                      sender_instance_id,
                                               uint64_t                      sender_pid,
                                               int                           local_dst_dev,
                                               const RemoteRegionDescriptor& remote_region,
                                               void**                        out_base_ptr,
                                               int*                          out_src_dev,
                                               std::string*                  error_message);

    /// Resolve the CUDA device ordinal owning a local device pointer.
    bool queryLocalDevice(const void* ptr, int fallback_device, int* out_device) const;

    /// Check `cudaDeviceCanAccessPeer` (or `src_dev == dst_dev`) and enable peer access cleanly.
    bool ensurePeerAccess(int dst_dev, int src_dev, std::string* error_message);

    /// Close all cached `cudaIpcOpenMemHandle` mappings cleanly.
    void closeAllPeerMappings();

    size_t localRegionCount() const;
    size_t openedPeerMappingCount() const;

    /// Runtime helper returning whether this build & GPU host support CUDA IPC.
    static bool isCudaAvailable();

private:
    struct MappedPeerKey {
        int      local_dst_dev      = 0;
        uint64_t sender_instance_id = 0;
        uint64_t sender_pid         = 0;
        uint64_t region_id          = 0;

        bool operator<(const MappedPeerKey& other) const {
            return std::tie(local_dst_dev, sender_instance_id, sender_pid, region_id)
                   < std::tie(other.local_dst_dev, other.sender_instance_id, other.sender_pid, other.region_id);
        }
    };

    struct MappedPeerEntry {
        void*                   mapped_ptr  = nullptr;
        uint64_t                region_size = 0;
        int                     src_device  = 0;
        std::array<uint8_t, 64> ipc_handle{};
    };

    static std::unordered_set<std::string> collectLocalIps();

    const std::string                    local_host_id_;
    const uint64_t                       local_pid_;
    const uint64_t                        local_instance_id_;
    const std::unordered_set<std::string> local_ips_;

    mutable std::mutex             local_mutex_;
    std::map<uintptr_t, CudaIpcPoolHandle> local_regions_;

    mutable std::mutex                     peer_open_mutex_;
    mutable std::mutex                     mapped_mutex_;
    std::map<MappedPeerKey, MappedPeerEntry> mapped_regions_;

    mutable std::mutex               peer_access_mutex_;
    std::map<std::pair<int, int>, bool> peer_access_cache_;
};

}  // namespace cuda_ipc
}  // namespace transfer
}  // namespace rtp_llm
