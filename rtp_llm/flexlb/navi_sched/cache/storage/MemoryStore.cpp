#include <algorithm>
#include <stdexcept>
#include <vector>

#include "common/NaviSchedCacheKey.h"
#include "storage/MemoryStore.h"

namespace navi_sched {
namespace cache {

MemoryStore::MemoryStore(size_t capacityBytes, RemovalCallback onRemoval)
    : _cache(autil::NewLRUCache(capacityBytes, 0, true)), _removals(std::make_shared<RemovalObserver>()) {
    _removals->callback = std::move(onRemoval);
}

MemoryStore::~MemoryStore() {
    _removals->enabled = false;
    while (!_leases.empty()) { releaseLease(_leases.begin()); }
    _cache.reset();
}

void MemoryStore::releaseLease(Leases::iterator lease, const std::string &reason) {
    auto owner = _sessionLeases.find(lease->second.session);
    if (owner != _sessionLeases.end()) {
        owner->second.erase(lease->first);
        if (owner->second.empty()) { _sessionLeases.erase(owner); }
    }
    eraseEntry(lease->first, reason);
    _cache->Release(lease->second.handle);
    _deadlines.erase(lease->second.expiry);
    _leases.erase(lease);
}

void MemoryStore::releaseSession(uint64_t session) {
    autil::ScopedLock lock(_writeLock);
    auto owner = _sessionLeases.find(session);
    while (owner != _sessionLeases.end()) {
        releaseLease(_leases.find(*owner->second.begin()), "session_failed");
        owner = _sessionLeases.find(session);
    }
}

size_t MemoryStore::expireLeases(int64_t nowUs, size_t maxEntries) {
    size_t removed = 0;
    while (removed < maxEntries && !_deadlines.empty() && _deadlines.begin()->first <= nowUs) {
        releaseLease(_leases.find(_deadlines.begin()->second), "quota_expired");
        ++removed;
    }
    return removed;
}

StoreResult MemoryStore::reserve(const std::string &reservationId, const std::string &dataId,
                                 const std::string &expectedHash, size_t bytes,
                                 int64_t nowUs, int64_t expiresAtUs, uint64_t session,
                                 const std::string &parentHash, const std::string &generation) {
    if (reservationId.empty() || dataId.empty() || expectedHash.size() != 64 ||
        bytes == 0 || expiresAtUs <= nowUs) { return StoreResult::CORRUPT; }
    autil::ScopedLock lock(_writeLock);
    expireLeases(nowUs);
    auto found = _leases.find(reservationId);
    if (found != _leases.end()) {
        const auto &lease = found->second;
        return lease.dataId == dataId && lease.hash == expectedHash && lease.bytes == bytes && lease.session == session
                   && lease.parentHash == parentHash && lease.generation == generation
                   ? StoreResult::OK : StoreResult::CONFLICT;
    }
    auto *existing = _cache->Lookup(dataId);
    if (existing) {
        const auto *value = static_cast<const Entry *>(_cache->Value(existing));
        const bool same = value->expiresAtUs > nowUs && value->hash == expectedHash && value->bytes.size() == bytes;
        _cache->Release(existing);
        if (same) { return StoreResult::OK; }
    }
    // Include both bounded lease indexes and catalog growth in the reservation
    // charge. Pinned handles keep accepted capacity until commit or expiry.
    const size_t overhead = 4096 + reservationId.size() * 3 + dataId.size() + expectedHash.size() + parentHash.size() + generation.size();
    if (bytes > _cache->GetCapacity() || overhead > _cache->GetCapacity() - bytes) {
        return StoreResult::FULL;
    }
    auto entry = std::make_unique<Entry>();
    entry->expiresAtUs = expiresAtUs;
    entry->observer = _removals;
    entry->removalReason = "quota_commit";
    autil::CacheBase::Handle *handle = nullptr;
    if (!_cache->Insert(reservationId, entry.get(), bytes + overhead, &MemoryStore::destroy, &handle)) {
        return StoreResult::FULL;
    }
    entry.release();
    auto expiry = _deadlines.end();
    try {
        expiry = _deadlines.emplace(expiresAtUs, reservationId);
        _sessionLeases[session].insert(reservationId);
        _leases.emplace(reservationId, Lease{handle, dataId, expectedHash, bytes, expiry, session, parentHash, generation});
    } catch (...) {
        auto owner = _sessionLeases.find(session);
        if (owner != _sessionLeases.end()) {
            owner->second.erase(reservationId);
            if (owner->second.empty()) { _sessionLeases.erase(owner); }
        }
        if (expiry != _deadlines.end()) { _deadlines.erase(expiry); }
        _cache->Erase(reservationId);
        _cache->Release(handle);
        throw;
    }
    return StoreResult::OK;
}

void MemoryStore::destroy(const autil::StringView &, void *value, const autil::CacheAllocatorPtr &) {
    auto *entry = static_cast<Entry *>(value);
    const auto observer = entry->observer;
    if (observer && !entry->id.empty()) {
        autil::ScopedLock directoryLock(observer->directoryLock);
        auto found = observer->entries.find(entry->id);
        if (found != observer->entries.end() && found->second == entry) { observer->entries.erase(found); }
        if (entry->indexedExpiry) { observer->expirations.erase(entry->expiry); }
        if (!entry->parentHash.empty()) {
            auto owner = observer->files.find(entry->parentHash);
            if (owner != observer->files.end()) {
                owner->second.erase(entry);
                if (owner->second.empty()) { observer->files.erase(owner); }
            }
        }
    }
    if (observer && observer->enabled && observer->callback && entry->removalReason != "replace"
        && entry->removalReason != "quota_commit") {
        observer->callback(entry->removalReason, entry->bytes.size(), entry->chunk);
    }
    delete entry;
}

StoreResult MemoryStore::put(const std::string &id, const std::string &bytes,
                             const std::string &expectedHash, int64_t expiresAtUs, bool replace,
                             const std::string &reservationId, int64_t nowUs, const std::string &generation,
                             const std::string &parentHash, const std::string &filePath, uint64_t fileEndOffset, uint64_t fileChunkCount,
                             const StoredChunk *descriptor) {
    if (id.empty() || expiresAtUs <= 0 || sha256(bytes) != expectedHash) {
        return StoreResult::CORRUPT;
    }
    // Stage the value outside the publication lock. These bounded in-flight
    // allocations belong to execution reserve until the cache accepts them.
    if (bytes.size() > _cache->GetCapacity()) { return StoreResult::FULL; }
    auto entry = std::make_unique<Entry>();
    entry->observer = _removals;
    entry->chunk = id.compare(0, 6, "chunk:") == 0;
    entry->id = id;
    entry->generation = generation;
    entry->parentHash = parentHash;
    entry->filePath = filePath;
    entry->fileEndOffset = fileEndOffset;
    entry->fileChunkCount = fileChunkCount;
    entry->bytes = bytes;
    entry->hash = expectedHash;
    entry->expiresAtUs = expiresAtUs;
    size_t descriptorCharge = 0;
    if (descriptor) {
        entry->descriptor = std::make_unique<StoredChunk>(*descriptor);
        if (!descriptorMatches(*entry, id, descriptor->chunk.chainHash)) { return StoreResult::CORRUPT; }
        const auto &saved = *entry->descriptor;
        const auto &chunk = saved.chunk;
        descriptorCharge = sizeof(StoredChunk) + saved.parentHash.capacity() + saved.filePath.capacity()
            + saved.groupGeneration.capacity() + chunk.keyHash.capacity() + chunk.generation.capacity()
            + chunk.attemptId.capacity() + chunk.previousHash.capacity() + chunk.contentHash.capacity()
            + chunk.chainHash.capacity();
    }
    const size_t charge = descriptorCharge + sizeof(Entry) + entry->bytes.capacity() + entry->hash.capacity()
        + entry->id.capacity() + entry->generation.capacity() + id.size()
        + entry->parentHash.capacity() + entry->filePath.capacity()
        + (parentHash.empty() ? 0 : parentHash.size() + 24 * sizeof(void *))
        + 2 * (sizeof(std::string) + sizeof(int64_t) + 5 * sizeof(void *)) + 2;
    // Serialize immutable publication with erase, never across network calls.
    autil::ScopedLock lock(_writeLock);
    expireLeases(nowUs);
    auto *existing = _cache->Lookup(id);
    if (existing) {
        const auto *entry = static_cast<const Entry *>(_cache->Value(existing));
        const bool same = entry->hash == expectedHash && entry->bytes == bytes;
        const bool expired = nowUs > 0 && entry->expiresAtUs <= nowUs;
        bool existingDescriptorMatches = true;
        try {
            existingDescriptorMatches = !descriptor || descriptorMatches(*entry, id, descriptor->chunk.chainHash);
        } catch (...) { _cache->Release(existing); throw; }
        _cache->Release(existing);
        if (!expired && (same || !replace)) {
            // A retry cannot attach uncharged metadata to an older entry.
            if (same && !existingDescriptorMatches) {
                return StoreResult::CONFLICT;
            }
            if (same) {
                auto lease = _leases.find(reservationId);
                if (lease != _leases.end()) { releaseLease(lease); }
            }
            return same ? StoreResult::OK : StoreResult::CONFLICT;
        }
        eraseEntry(id, "replace");
    }
    if (!reservationId.empty()) {
        auto lease = _leases.find(reservationId);
        if (lease == _leases.end()) { return StoreResult::FULL; }
        if (lease->second.dataId != id || lease->second.hash != expectedHash || lease->second.bytes != bytes.size()) {
            return StoreResult::CONFLICT;
        }
        releaseLease(lease);
    }
    // With no output handle autil may immediately discard an oversized entry
    // and still return true. Request a handle so strict admission failure is
    // observable; on that failure ownership remains with this unique_ptr.
    autil::CacheBase::Handle *handle = nullptr;
    if (!_cache->Insert(id, entry.get(), charge, &MemoryStore::destroy, &handle)) {
        return StoreResult::FULL;
    }
    auto *published = entry.release();
    try {
        autil::ScopedLock directoryLock(_removals->directoryLock);
        _removals->entries[id] = published;
        published->expiry = _removals->expirations.emplace(expiresAtUs, published);
        published->indexedExpiry = true;
        if (!parentHash.empty()) { _removals->files[parentHash].insert(published); }
    } catch (...) {
        _cache->Erase(id);
        _cache->Release(handle);
        throw;
    }
    _cache->Release(handle);
    return StoreResult::OK;
}

bool MemoryStore::descriptorMatches(const Entry &entry, const std::string &id,
                                     const std::string &chainHash) {
    if (!entry.chunk || !entry.descriptor) { return false; }
    const auto &saved = *entry.descriptor;
    const auto &chunk = saved.chunk;
    return (saved.wireVersion == 2 || saved.wireVersion == 3)
        && chunk.chainHash == chainHash && chunk.chainHash == chunk.calculateHash()
        && id == "chunk:" + chunk.keyHash + ":" + chunk.chainHash
        && entry.id == id && entry.generation == chunk.generation
        && entry.parentHash == saved.parentHash && entry.filePath == saved.filePath
        && entry.expiresAtUs == saved.expiresAtUs && chunk.contentHash == entry.hash
        && chunk.length == entry.bytes.size();
}

bool MemoryStore::markChunkCommitted(const std::string &id, const std::string &chainHash) {
    autil::ScopedLock lock(_writeLock);
    auto *handle = _cache->Lookup(id);
    if (!handle) { return false; }
    auto *entry = static_cast<Entry *>(_cache->Value(handle));
    bool valid = false;
    try {
        valid = descriptorMatches(*entry, id, chainHash);
        if (valid) { entry->committed = true; }
    } catch (...) { _cache->Release(handle); throw; }
    _cache->Release(handle);
    return valid;
}

bool MemoryStore::markChunkMigrated(const std::string &id, const std::string &chainHash, int64_t nowUs) {
    autil::ScopedLock lock(_writeLock);
    auto *handle = _cache->Lookup(id);
    if (!handle) { return false; }
    auto *entry = static_cast<Entry *>(_cache->Value(handle));
    bool valid = false;
    try {
        valid = entry->committed && entry->expiresAtUs > nowUs && descriptorMatches(*entry, id, chainHash);
        if (valid) { entry->migrationComplete = true; }
    } catch (...) { _cache->Release(handle); throw; }
    _cache->Release(handle);
    return valid;
}

bool MemoryStore::containsCommittedChunk(const std::string &id, const std::string &chainHash,
                                        int64_t nowUs) const {
    autil::ScopedLock lock(_writeLock);
    auto *handle = _cache->Lookup(id);
    if (!handle) { return false; }
    const auto *entry = static_cast<const Entry *>(_cache->Value(handle));
    bool present = false;
    try {
        present = entry->committed && entry->expiresAtUs > nowUs && descriptorMatches(*entry, id, chainHash);
    } catch (...) { _cache->Release(handle); throw; }
    _cache->Release(handle);
    return present;
}

size_t MemoryStore::pendingReservations() const {
    autil::ScopedLock lock(_writeLock);
    return _leases.size();
}

MemoryStore::ChunkPage MemoryStore::listCommittedChunks(
        const std::string &afterId, size_t maxItems, size_t maxScanned, int64_t nowUs) {
    if (maxItems == 0 || maxScanned == 0) { throw std::invalid_argument("chunk page limits must be positive"); }
    ChunkPage page;
    page.nextId = afterId;
    autil::ScopedLock lock(_writeLock);
    size_t scanned = 0;
    while (scanned < maxScanned && page.chunks.size() < maxItems) {
        std::string id;
        {
            autil::ScopedLock directoryLock(_removals->directoryLock);
            auto next = page.nextId < "chunk:" ? _removals->entries.lower_bound("chunk:")
                                               : _removals->entries.upper_bound(page.nextId);
            if (next == _removals->entries.end() || next->first.compare(0, 6, "chunk:") != 0) {
                page.done = true; break;
            }
            id = next->first;
        }
        page.nextId = id;
        ++scanned;
        auto *handle = _cache->Lookup(id);
        if (!handle) { continue; }
        const auto *entry = static_cast<const Entry *>(_cache->Value(handle));
        try {
            if (entry->committed && !entry->migrationComplete && entry->descriptor && entry->expiresAtUs > nowUs
                && descriptorMatches(*entry, id, entry->descriptor->chunk.chainHash)) {
                page.chunks.push_back(*entry->descriptor);
            }
        } catch (...) { _cache->Release(handle); throw; }
        _cache->Release(handle);
    }
    if (!page.done) {
        autil::ScopedLock directoryLock(_removals->directoryLock);
        auto next = page.nextId < "chunk:" ? _removals->entries.lower_bound("chunk:")
                                           : _removals->entries.upper_bound(page.nextId);
        page.done = next == _removals->entries.end() || next->first.compare(0, 6, "chunk:") != 0;
    }
    return page;
}

StoreResult MemoryStore::readCommittedChunk(const std::string &id, const std::string &chainHash,
                                           int64_t nowUs, StoredChunk &descriptor, std::string &bytes) {
    descriptor = StoredChunk(); bytes.clear();
    autil::CacheBase::Handle *handle = nullptr;
    const Entry *entry = nullptr;
    StoredChunk saved;
    {
        autil::ScopedLock lock(_writeLock);
        handle = _cache->Lookup(id);
        if (!handle) { return StoreResult::MISS; }
        entry = static_cast<const Entry *>(_cache->Value(handle));
        if (!entry->committed || entry->expiresAtUs <= nowUs) {
            _cache->Release(handle); return StoreResult::MISS;
        }
        try {
            if (!descriptorMatches(*entry, id, chainHash)) {
                _cache->Release(handle); return StoreResult::CORRUPT;
            }
            saved = *entry->descriptor; saved.migrationComplete = entry->migrationComplete;
        } catch (...) { _cache->Release(handle); throw; }
    }
    // Hash and copy at most one immutable payload outside the write lock.
    try {
        if (sha256(entry->bytes) != saved.chunk.contentHash) {
            _cache->Release(handle); return StoreResult::CORRUPT;
        }
        std::string copied = entry->bytes;
        bool live = false;
        {
            autil::ScopedLock lock(_writeLock);
            auto *current = _cache->Lookup(id);
            live = current && _cache->Value(current) == entry && entry->committed && entry->expiresAtUs > nowUs;
            if (current) { _cache->Release(current); }
        }
        if (!live) { _cache->Release(handle); return StoreResult::MISS; }
        descriptor = std::move(saved); bytes.swap(copied);
    } catch (...) { _cache->Release(handle); throw; }
    _cache->Release(handle);
    return StoreResult::OK;
}

bool MemoryStore::contains(const std::string &id, const std::string &expectedHash,
                           size_t expectedBytes, int64_t nowUs) const {
    // Lookup is authoritative even when an evicted entry remains pinned by a concurrent GET.
    auto *handle = _cache->Lookup(id);
    if (!handle) { return false; }
    const auto *entry = static_cast<const Entry *>(_cache->Value(handle));
    const bool present = entry->expiresAtUs > nowUs && entry->bytes.size() == expectedBytes
        && entry->hash == expectedHash;
    _cache->Release(handle);
    return present;
}

StoreResult MemoryStore::get(const std::string &id, const std::string &expectedHash,
                             int64_t nowUs, std::string &bytes) {
    bytes.clear();
    auto *handle = _cache->Lookup(id);
    if (!handle) {
        return StoreResult::MISS;
    }
    const auto *entry = static_cast<const Entry *>(_cache->Value(handle));
    StoreResult result = StoreResult::MISS;
    try {
        if (entry->expiresAtUs > nowUs) {
            if ((!expectedHash.empty() && entry->hash != expectedHash) || sha256(entry->bytes) != entry->hash) {
                result = StoreResult::CORRUPT;
            } else {
                bytes = entry->bytes;
                result = StoreResult::OK;
            }
        }
    } catch (...) {
        _cache->Release(handle);
        throw;
    }
    // An entry remains charged while its handle is pinned, even after erase.
    const bool expired = entry->expiresAtUs <= nowUs;
    _cache->Release(handle);
    if (expired) { expire(nowUs, 64); }
    return result;
}

size_t MemoryStore::expire(int64_t nowUs, size_t maxEntries) {
    autil::ScopedLock lock(_writeLock);
    size_t removed = expireLeases(nowUs, maxEntries);
    while (removed < maxEntries) {
        std::string id;
        Entry *expected = nullptr;
        {
            autil::ScopedLock directoryLock(_removals->directoryLock);
            const auto first = _removals->expirations.begin();
            if (first == _removals->expirations.end() || first->first > nowUs) { break; }
            expected = first->second;
            id = expected->id;
            expected->indexedExpiry = false;
            _removals->expirations.erase(first);
        }
        auto *handle = _cache->Lookup(id);
        if (handle) {
            if (_cache->Value(handle) == expected) { eraseEntry(id, "expired"); }
            _cache->Release(handle);
        }
        ++removed;
    }
    return removed;
}

size_t MemoryStore::erasePrefix(const std::string &prefix, const std::string &generation) {
    autil::ScopedLock lock(_writeLock);
    for (auto it = _leases.begin(); it != _leases.end();) {
        auto lease = it++;
        if (lease->second.dataId.compare(0, prefix.size(), prefix) == 0
            && (lease->second.generation.empty() || lease->second.generation == generation)) {
            releaseLease(lease, "delete");
        }
    }
    std::vector<std::string> ids;
    {
        autil::ScopedLock directoryLock(_removals->directoryLock);
        for (auto it = _removals->entries.lower_bound(prefix);
             it != _removals->entries.end() && it->first.compare(0, prefix.size(), prefix) == 0; ++it) {
            if (it->second->generation == generation) { ids.push_back(it->first); }
        }
    }
    for (const auto &id : ids) { eraseEntry(id, "delete"); }
    return ids.size();
}

std::vector<MemoryStore::StoredFile> MemoryStore::listFiles(
        const std::string &parentHash, const std::string &generation, int64_t nowUs) {
    autil::ScopedLock lock(_writeLock);
    struct Candidate { std::string id, hash, path, generation; size_t bytes; uint64_t end, count; };
    std::vector<Candidate> candidates;
    {
        autil::ScopedLock directoryLock(_removals->directoryLock);
        auto owner = _removals->files.find(parentHash);
        if (owner == _removals->files.end()) { return {}; }
        for (const auto *entry : owner->second) {
            if (entry->chunk && (generation.empty() || entry->generation == generation)) {
                candidates.push_back({entry->id, entry->hash, entry->filePath, entry->generation,
                                      entry->bytes.size(), entry->fileEndOffset, entry->fileChunkCount});
            }
        }
    }
    std::map<std::pair<std::string, std::string>, StoredFile> files;
    for (const auto &entry : candidates) {
        if (contains(entry.id, entry.hash, entry.bytes, nowUs)) {
            auto &file = files[{entry.path, entry.generation}];
            file.filePath = entry.path;
            file.generation = entry.generation;
            file.chunkCount = std::max(file.chunkCount, entry.count);
            file.totalBytes = std::max(file.totalBytes, entry.end);
        }
    }
    std::vector<StoredFile> result;
    for (const auto &file : files) { result.push_back(file.second); }
    return result;
}

size_t MemoryStore::eraseFiles(const std::string &parentHash, const std::string &generation) {
    autil::ScopedLock lock(_writeLock);
    for (auto it = _leases.begin(); it != _leases.end();) {
        auto lease = it++;
        if (lease->second.parentHash == parentHash && lease->second.generation == generation) {
            releaseLease(lease, "delete");
        }
    }
    std::vector<std::string> ids;
    {
        autil::ScopedLock directoryLock(_removals->directoryLock);
        const auto owner = _removals->files.find(parentHash);
        if (owner == _removals->files.end()) { return 0; }
        for (const auto *entry : owner->second) {
            if (entry->generation == generation) { ids.push_back(entry->id); }
        }
    }
    for (const auto &id : ids) { eraseEntry(id, "delete"); }
    return ids.size();
}

void MemoryStore::eraseEntry(const std::string &id, const std::string &reason) {
    auto *handle = _cache->Lookup(id);
    if (!handle) { return; }
    static_cast<Entry *>(_cache->Value(handle))->removalReason = reason;
    _cache->Erase(id);
    _cache->Release(handle);
}

void MemoryStore::erase(const std::string &id) {
    autil::ScopedLock lock(_writeLock);
    eraseEntry(id, "delete");
}

void MemoryStore::setCapacity(size_t capacityBytes) {
    autil::ScopedLock lock(_writeLock);
    while (!_leases.empty()) { releaseLease(_leases.begin()); }
    _cache->SetCapacity(capacityBytes);
}

size_t MemoryStore::usedBytes() const { return _cache->GetUsage(); }
size_t MemoryStore::remainingBytes() const {
    const auto capacity = _cache->GetCapacity();
    const auto usage = _cache->GetUsage();
    return usage < capacity ? capacity - usage : 0;
}
} // namespace cache
} // namespace navi_sched
