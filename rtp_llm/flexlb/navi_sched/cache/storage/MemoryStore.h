#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>

#include "autil/Lock.h"
#include "autil/cache/cache.h"

namespace navi_sched {
namespace cache {

enum class StoreResult { OK, MISS, CORRUPT, CONFLICT, FULL };

// All record categories share one budget, including blocks and manifests.
class MemoryStore {
public:
    // Reasons are bounded: eviction, delete, replace, quota_commit, quota_expired, session_failed.
    using RemovalCallback = std::function<void(const std::string &, size_t, bool)>;
    explicit MemoryStore(size_t capacityBytes, RemovalCallback onRemoval = {});
    ~MemoryStore();
    StoreResult reserve(const std::string &reservationId, const std::string &dataId,
                        const std::string &expectedHash, size_t bytes,
                        int64_t nowUs, int64_t expiresAtUs, uint64_t session = 0);
    void releaseSession(uint64_t session);
    StoreResult put(const std::string &id, const std::string &bytes,
                    const std::string &expectedHash, int64_t expiresAtUs, bool replace = false,
                    const std::string &reservationId = "", int64_t nowUs = 0);
    StoreResult get(const std::string &id, const std::string &expectedHash,
                    int64_t nowUs, std::string &bytes);
    void erase(const std::string &id);
    void setCapacity(size_t capacityBytes);
    size_t usedBytes() const;
    size_t remainingBytes() const;

private:
    struct RemovalObserver {
        RemovalCallback callback;
        std::atomic<bool> enabled{true};
    };
    struct Entry {
        std::shared_ptr<RemovalObserver> observer;
        std::string removalReason = "eviction";
        bool chunk = false;
        std::string bytes;
        std::string hash;
        int64_t expiresAtUs = 0;
    };
    static void destroy(const autil::StringView &, void *value, const autil::CacheAllocatorPtr &);
    using Deadlines = std::multimap<int64_t, std::string>;
    struct Lease {
        autil::CacheBase::Handle *handle;
        std::string dataId;
        std::string hash;
        size_t bytes;
        Deadlines::iterator expiry;
        uint64_t session;
    };
    using Leases = std::map<std::string, Lease>;
    void releaseLease(Leases::iterator lease, const std::string &reason = "quota_commit");
    void eraseEntry(const std::string &id, const std::string &reason);
    void expireLeases(int64_t nowUs);

    autil::ThreadMutex _writeLock;
    std::shared_ptr<autil::CacheBase> _cache;
    std::shared_ptr<RemovalObserver> _removals;
    Leases _leases;
    Deadlines _deadlines;
    std::map<uint64_t, std::set<std::string>> _sessionLeases;
};
} // namespace cache
} // namespace navi_sched
