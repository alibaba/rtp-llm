#include <algorithm>
#include <limits>
#include <cstdlib>
#include <stdexcept>
#include <openssl/rand.h>

#include "autil/TimeUtility.h"
#include "autil/Scope.h"
#include "autil/legacy/jsonizable.h"
#include "common/Metrics.h"
#include "resource/StoreR.h"
#include "aios/navi_sched/cache/proto/Health.pb.h"
#include "navi/builder/GraphBuilder.h"

namespace navi_sched {
namespace cache {
const std::string StoreR::RESOURCE_ID = "navi_sched.cache.store_r";
const std::string StoreR::HEALTH_REQUEST_NAME = "navi_sched.cache.health_request";

bool StoreR::healthy() const {
    return _store && _containerBytes > _executionReserveBytes && _executionReserveBytes > 0
        && _store->remainingBytes() <= _containerBytes - _executionReserveBytes;
}

void StoreR::def(navi::ResourceDefBuilder &builder) const {
    builder.name(RESOURCE_ID, navi::RS_BIZ)
        .dependOn(navi::NaviRpcServerR::RESOURCE_ID, true, BIND_RESOURCE_TO(_rpcServer))
        .dependOn(kmonitor::MetricsReporterR::RESOURCE_ID, false, BIND_RESOURCE_TO(_metricsReporterR));
}
bool StoreR::config(navi::ResourceConfigContext &ctx) {
    NAVI_JSONIZE(ctx, "container_bytes", _containerBytes, _containerBytes);
    NAVI_JSONIZE(ctx, "execution_reserve_bytes", _executionReserveBytes, _executionReserveBytes);
    NAVI_JSONIZE(ctx, "ttl_us", _ttlUs, _ttlUs);
    NAVI_JSONIZE(ctx, "migration_receive_chunks", _migrationReceiveChunks, _migrationReceiveChunks);
    NAVI_JSONIZE(ctx, "migration_receive_bytes", _migrationReceiveBytes, _migrationReceiveBytes);
    return _containerBytes > _executionReserveBytes && _executionReserveBytes > 0 && _ttlUs > 0
        && _migrationReceiveChunks > 0 && _migrationReceiveChunks <= 1024
        && _migrationReceiveBytes >= 8 * 1024 * 1024 && _migrationReceiveBytes <= 256 * 1024 * 1024;
}
navi::ErrorCode StoreR::init(navi::ResourceInitContext &ctx) {
    unsigned char identity[32];
    if (RAND_bytes(identity, sizeof(identity)) != 1) { return navi::EC_ABORT; }
    _instanceId = sha256(std::string(reinterpret_cast<const char *>(identity), sizeof(identity)));
    const auto reporter = _metricsReporterR ? _metricsReporterR->getReporter() : nullptr;
    _store = std::make_unique<MemoryStore>(_containerBytes - _executionReserveBytes,
        [reporter](const std::string &reason, size_t bytes, bool chunk) {
            reportRemoval(reporter, reason, bytes, chunk);
        });
    navi::ArpcRegistryParam param;
    param.arpcParam.method = "health";
    param.arpcParam.httpAliasVec.emplace_back("/health");
    param.graphParam.requestDataName = HEALTH_REQUEST_NAME;
    navi::GraphBuilder builder(&param.graphParam.graph);
    auto local = builder.newSubGraph(ctx.getBizName());
    builder.subGraph(local).location(ctx.getBizName(), 1, 0);
    builder.node("health").kernel("navi_sched.cache.health_k")
        .out("out").asGraphOutput("out");
    if (!builder.ok()) { return navi::EC_ABORT; }
    navi::GraphBuilder::fillHashKey(&param.graphParam.graph);
    if (!_rpcServer->registerArpcService<HealthService>(param, this)) { return navi::EC_ABORT; }

    reportCapacity(_metricsReporterR ? _metricsReporterR->getReporter() : nullptr,
                   _containerBytes - _executionReserveBytes, _store->remainingBytes());
    reportMigrationState(reporter, false, 0, 0);
    return navi::EC_NONE;
}

std::shared_ptr<OperationData> StoreR::execute(const OperationData &request, uint64_t session) {
    const bool write = request.action == Action::PUT || request.action == Action::RESERVE;
    if (write) { _activeWrites.fetch_add(1, std::memory_order_acq_rel); }
    autil::ScopeGuard completed([&] {
        if (request.version == 4 && request.action == Action::PUT) {
            releaseMigrationAdmission("reserve:" + std::to_string(session) + ":" + request.keyHash + ":" + request.recordId, session);
        }
        if (write) { _activeWrites.fetch_sub(1, std::memory_order_acq_rel); }
    });
    const auto begin = autil::TimeUtility::monotonicTimeUs();
    auto reply = executeImpl(request, session);
    reply->requestId = request.requestId;
    reply->sourceVersion = request.sourceVersion;
    reply->nodeId = _instanceId;
    reply->availableBytes = !draining() && _store ? static_cast<int64_t>(_store->remainingBytes()) : 0;
    const auto reporter = _metricsReporterR ? _metricsReporterR->getReporter() : nullptr;
    reportOperation(reporter, static_cast<uint32_t>(request.action), reply->status,
                    reply->status == 0 ? request.bytes.size() + reply->bytes.size() : 0,
                    (autil::TimeUtility::monotonicTimeUs() - begin) / 1000.0);
    reportCapacity(reporter, _containerBytes - _executionReserveBytes, _store ? _store->remainingBytes() : 0);
    if (request.action == Action::PUT || request.action == Action::RESERVE || request.action == Action::DELETE_GENERATION || request.action == Action::DELETE_FILES) {
        publishCapacity();
    }
    return reply;
}

std::shared_ptr<OperationData> StoreR::capacityEvent() const {
    auto event = std::make_shared<OperationData>();
    event->action = Action::CAPACITY;
    event->availableBytes = !draining() && _store ? static_cast<int64_t>(_store->remainingBytes()) : 0;
    return event;
}

void StoreR::beginDraining() {
    {
        autil::ScopedLock lock(_catalogLock);
        _draining.store(true, std::memory_order_release);
    }
    // Advertising zero only changes admission. Resource utilization continues
    // to report actual occupancy, and reads/deletions remain available.
    publishCapacity(true);
}

MemoryStore::ChunkPage StoreR::migrationPage(const std::string &afterId, size_t maxItems, size_t maxScanned) {
    return _store->listCommittedChunks(afterId, maxItems, maxScanned, autil::TimeUtility::monotonicTimeUs());
}

StoreResult StoreR::readMigrationChunk(const StoredChunk &descriptor, std::string &bytes) {
    const auto &chunk = descriptor.chunk;
    const auto now = autil::TimeUtility::monotonicTimeUs();
    StoredChunk current;
    return _store->readCommittedChunk("chunk:" + chunk.keyHash + ":" + chunk.chainHash,
                                      chunk.chainHash, now, current, bytes);
}

bool StoreR::hasMigrationChunk(const StoredChunk &descriptor) const {
    const auto &chunk = descriptor.chunk;
    return _store->containsCommittedChunk("chunk:" + chunk.keyHash + ":" + chunk.chainHash,
                                          chunk.chainHash, autil::TimeUtility::monotonicTimeUs());
}

bool StoreR::completeMigration(const StoredChunk &descriptor) {
    const auto &chunk = descriptor.chunk;
    return _store->markChunkMigrated("chunk:" + chunk.keyHash + ":" + chunk.chainHash,
                                     chunk.chainHash, autil::TimeUtility::monotonicTimeUs());
}

size_t StoreR::pendingMigrationOperations() const {
    return _activeWrites.load(std::memory_order_acquire) + _store->pendingReservations();
}

void StoreR::subscribeCapacity(const navi::AsyncPipePtr &pipe) {
    bool closed;
    {
        autil::ScopedLock lock(_capacityLock);
        closed = closing();
        if (!closed) { _subscribers.push_back(pipe); }
    }
    if (closed) { pipe->setEof(); return; }
    pipe->setDataOverride(capacityEvent(), true);
}

void StoreR::closeSessions() {
    std::vector<navi::AsyncPipePtr> pipes;
    {
        autil::ScopedLock lock(_capacityLock);
        _closing.store(true, std::memory_order_release);
        for (const auto &weak : _subscribers) {
            if (auto pipe = weak.lock()) { pipes.push_back(std::move(pipe)); }
        }
        _subscribers.clear();
    }
    // Wake each application stream through its existing Navi input pipe.
    // The kernel aborts its graph and releases session-owned quota normally.
    for (const auto &pipe : pipes) { pipe->setEof(); }
}

void StoreR::unsubscribeCapacity(const navi::AsyncPipePtr &pipe) {
    autil::ScopedLock lock(_capacityLock);
    _subscribers.erase(std::remove_if(_subscribers.begin(), _subscribers.end(), [&](const auto &weak) {
        auto current = weak.lock();
        return !current || current == pipe;
    }), _subscribers.end());
}

void StoreR::endSession(uint64_t session, const navi::AsyncPipePtr &pipe) {
    unsubscribeCapacity(pipe);
    if (_store) { _store->releaseSession(session); }
    {
        autil::ScopedLock lock(_catalogLock);
        for (auto it = _migrationAdmissions.begin(); it != _migrationAdmissions.end();) {
            if (it->second.session == session) { _migrationAdmittedBytes -= it->second.bytes; it = _migrationAdmissions.erase(it); }
            else { ++it; }
        }
    }
    reportCapacity(_metricsReporterR ? _metricsReporterR->getReporter() : nullptr,
                   _containerBytes - _executionReserveBytes, _store ? _store->remainingBytes() : 0);
    publishCapacity(true);
}

void StoreR::maintain() {
    if (!_store) { return; }
    _store->expire(autil::TimeUtility::monotonicTimeUs(), 4096);
    { autil::ScopedLock lock(_catalogLock); expireMigrationAdmissions(autil::TimeUtility::monotonicTimeUs()); }
    const auto reporter = _metricsReporterR ? _metricsReporterR->getReporter() : nullptr;
    reportCapacity(reporter, _containerBytes - _executionReserveBytes, _store->remainingBytes());
    publishCapacity();
}

void StoreR::expireMigrationAdmissions(int64_t nowUs) {
    for (auto it = _migrationAdmissions.begin(); it != _migrationAdmissions.end();) {
        if (it->second.expiresAtUs <= nowUs) { _migrationAdmittedBytes -= it->second.bytes; it = _migrationAdmissions.erase(it); }
        else { ++it; }
    }
}

void StoreR::releaseMigrationAdmission(const std::string &id, uint64_t session) {
    autil::ScopedLock lock(_catalogLock);
    auto found = _migrationAdmissions.find(id);
    if (found != _migrationAdmissions.end() && found->second.session == session) {
        _migrationAdmittedBytes -= found->second.bytes; _migrationAdmissions.erase(found);
    }
}

void StoreR::eraseMigrationAdmissions(const std::string &keyHash, const std::string &parentHash,
                                      const std::string &generation) {
    // Caller holds the same catalog lock as tombstone publication.
    for (auto it = _migrationAdmissions.begin(); it != _migrationAdmissions.end();) {
        const auto &admission = it->second;
        if (admission.generation == generation && ((!keyHash.empty() && admission.keyHash == keyHash)
            || (!parentHash.empty() && admission.parentHash == parentHash))) {
            _migrationAdmittedBytes -= admission.bytes; it = _migrationAdmissions.erase(it);
        } else { ++it; }
    }
}

void StoreR::publishCapacity(bool force) {
    const auto event = capacityEvent();
    std::vector<navi::AsyncPipePtr> pipes;
    {
        autil::ScopedLock lock(_capacityLock);
        const int64_t threshold = std::max<int64_t>(1048576, static_cast<int64_t>(_containerBytes / 100));
        if (event->availableBytes == _lastCapacity || (!force && _lastCapacity > 0 && event->availableBytes > 0 &&
            std::abs(event->availableBytes - _lastCapacity) < threshold)) { return; }
        _lastCapacity = event->availableBytes;
        for (auto it = _subscribers.begin(); it != _subscribers.end();) {
            if (auto pipe = it->lock()) { pipes.push_back(pipe); ++it; }
            else { it = _subscribers.erase(it); }
        }
    }
    for (const auto &pipe : pipes) { pipe->setDataOverride(event, true); }
}

std::shared_ptr<OperationData> StoreR::executeImpl(const OperationData &request, uint64_t session) {
    if (request.action == Action::CAPACITY) { return capacityEvent(); }
    auto reply = std::make_shared<OperationData>();
    reply->version = request.version;
    reply->parentHash = request.parentHash;
    reply->filePath = request.filePath;
    reply->groupGeneration = request.groupGeneration;
    reply->action = request.action;
    reply->keyHash = request.keyHash;
    reply->generation = request.generation;
    reply->recordId = request.recordId;
    const int64_t now = autil::TimeUtility::monotonicTimeUs();
    reply->status = static_cast<uint32_t>(StoreResult::MISS);
    if (!_store || (request.version != 2 && request.version != 3 && request.version != 4)
        || request.keyHash.size() != 64) { return reply; }
    const bool migration = request.version == 4;
    const auto sourceVersion = migration ? request.sourceVersion : request.version;
    if (sourceVersion != 2 && sourceVersion != 3) { return reply; }
    const bool fileRequest = sourceVersion == 3;
    const bool migrationWrite = migration && (request.action == Action::PUT || request.action == Action::RESERVE);
    if (migrationWrite && request.remainingTtlUs <= 0) { return reply; }
    const int64_t ttlUs = migrationWrite ? std::min(_ttlUs, request.remainingTtlUs) : _ttlUs;
    const bool parentRequest = request.action == Action::LIST_FILES || request.action == Action::DELETE_FILES;
    if (fileRequest) {
        if (request.parentHash.size() != 64 || request.groupGeneration.size() > 256) { return reply; }
        if (parentRequest) {
            if (request.keyHash != request.parentHash || !request.filePath.empty()) { return reply; }
        } else {
            try {
                if (request.keyHash != fileKeyHash(request.parentHash, request.filePath)) { return reply; }
            } catch (const std::invalid_argument &) { return reply; }
            if (request.action != Action::LIST && (request.groupGeneration.empty()
                || request.generation != request.groupGeneration)) { return reply; }
        }
    } else if (parentRequest) { return reply; }
    const std::string parentMarkerPrefix = "parent_deleted:" + request.parentHash + ":";
    const std::string parentLatestId = "parent_last_deleted:" + request.parentHash;
    const auto parentDeleted = [&](const std::string &generation) {
        std::string marker;
        return fileRequest && _store->get(parentMarkerPrefix + generation, "", now, marker) == StoreResult::OK;
    };
    if (parentRequest) {
        autil::ScopedLock lock(_catalogLock);
        if (request.action == Action::LIST_FILES) {
            if (request.recordId == "check_generation") {
                if (request.groupGeneration.empty()) { return reply; }
                reply->generation = request.groupGeneration;
                reply->recordId = parentDeleted(request.groupGeneration) ? "deleted" : "not_deleted";
            } else {
                _store->get(parentLatestId, "", now, reply->generation);
                for (const auto &file : _store->listFiles(request.parentHash, request.groupGeneration, now)) {
                    if (!parentDeleted(file.generation)) {
                        reply->files.push_back({file.filePath, fileKeyHash(request.parentHash, file.filePath),
                                                file.generation, file.chunkCount, file.totalBytes});
                    }
                }
                if (reply->files.size() > 16384) {
                    reply->files.clear(); reply->status = static_cast<uint32_t>(StoreResult::FULL); return reply;
                }
            }
            reply->status = static_cast<uint32_t>(StoreResult::OK);
            return reply;
        }
        std::vector<std::string> groups;
        if (!request.groupGeneration.empty()) { groups.push_back(request.groupGeneration); }
        else {
            if (request.bytes.empty() || request.bytes.size() > 4 * 1024 * 1024) { return reply; }
            try { autil::legacy::FromJsonString(groups, request.bytes); }
            catch (...) { return reply; }
        }
        if (groups.empty() || groups.size() > 16384 || std::any_of(groups.begin(), groups.end(), [](const auto &group) {
                return group.empty() || group.size() > 256;
            })) { return reply; }
        std::sort(groups.begin(), groups.end());
        groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
        auto result = StoreResult::OK;
        for (const auto &group : groups) {
            result = _store->put(parentLatestId, group, sha256(group), now + _ttlUs, true, "", now);
            if (result == StoreResult::OK) {
                result = _store->put(parentMarkerPrefix + group, "deleted", sha256("deleted"),
                                     now + _ttlUs, false, "", now);
            }
            if (result != StoreResult::OK) { break; }
            _store->eraseFiles(request.parentHash, group);
            eraseMigrationAdmissions("", request.parentHash, group);
        }
        reply->status = static_cast<uint32_t>(result);
        return reply;
    }
    const std::string chunkPrefix = "chunk:" + request.keyHash + ":";
    const std::string reservationId = "reserve:" + std::to_string(session) + ":" + request.keyHash + ":" + request.recordId;
    if (request.action == Action::HAS_CHUNK) {
        if (!migration) { return reply; }
        const auto &chunk = request.chunk;
        if (chunk.keyHash != request.keyHash || chunk.generation != request.generation
            || chunk.chainHash != request.recordId || chunk.chainHash != chunk.calculateHash()) {
            reply->status = static_cast<uint32_t>(StoreResult::CORRUPT);
        } else if (draining()) {
            reply->status = static_cast<uint32_t>(StoreResult::FULL);
        } else if (_store->containsCommittedChunk(chunkPrefix + chunk.chainHash, chunk.chainHash, now)) {
            reply->chunk = chunk;
            reply->status = static_cast<uint32_t>(StoreResult::OK);
        }
        return reply;
    }
    if (request.action == Action::RESERVE) {
        const auto &chunk = request.chunk;
        if ((fileRequest && chunk.index == std::numeric_limits<uint64_t>::max())
            || request.recordId != chunk.chainHash || chunk.keyHash != request.keyHash ||
            chunk.generation != request.generation || chunk.length > 8 * 1024 * 1024 ||
            chunk.chainHash != chunk.calculateHash()) {
            reply->status = static_cast<uint32_t>(StoreResult::CORRUPT);
            return reply;
        }
        autil::ScopedLock lock(_catalogLock);
        if (draining()) { reply->status = static_cast<uint32_t>(StoreResult::FULL); return reply; }
        if (parentDeleted(request.groupGeneration)) { return reply; }
        std::string deleted;
        if (_store->get("deleted:" + request.keyHash + ":" + request.generation, "", now, deleted) == StoreResult::OK) {
            return reply;
        }
        expireMigrationAdmissions(now);
        if (migration && !_migrationAdmissions.count(reservationId)
            && (_migrationAdmissions.size() >= _migrationReceiveChunks
                || chunk.length > _migrationReceiveBytes - _migrationAdmittedBytes)) {
            reply->status = static_cast<uint32_t>(StoreResult::FULL);
            return reply;
        }
        reply->status = static_cast<uint32_t>(_store->reserve(
            reservationId, chunkPrefix + chunk.chainHash, chunk.contentHash, chunk.length,
            now, now + std::min<int64_t>(ttlUs, 30000000LL), session,
            request.parentHash, request.generation));
        if (migration && reply->status == 0 && !_migrationAdmissions.count(reservationId)) {
            _migrationAdmissions.emplace(reservationId, MigrationAdmission{
                session, static_cast<size_t>(chunk.length), now + std::min<int64_t>(ttlUs, 30000000LL),
                request.keyHash, request.generation, request.parentHash});
            _migrationAdmittedBytes += chunk.length;
        }
        return reply;
    }
    if (request.action == Action::GET) {
        if (parentDeleted(request.groupGeneration)) { return reply; }
        const auto &chunk = request.chunk;
        if (chunk.keyHash != request.keyHash || chunk.generation != request.generation ||
            chunk.chainHash != request.recordId || chunk.chainHash != chunk.calculateHash()) {
            reply->status = static_cast<uint32_t>(StoreResult::CORRUPT);
            return reply;
        }
        if (!_store->containsCommittedChunk(chunkPrefix + request.recordId, chunk.chainHash, now)) { return reply; }
        auto result = _store->get(chunkPrefix + request.recordId, chunk.contentHash, now, reply->bytes);
        if (result == StoreResult::OK) { reply->chunk = chunk; }
        reply->status = static_cast<uint32_t>(result);
        return reply;
    }
    if (request.action == Action::PUT) {
        const auto &chunk = request.chunk;
        if ((fileRequest && chunk.index == std::numeric_limits<uint64_t>::max())
            || request.recordId != chunk.chainHash || request.bytes.size() > 8 * 1024 * 1024 || chunk.keyHash != request.keyHash ||
            chunk.generation != request.generation || chunk.length != request.bytes.size() ||
            chunk.chainHash != chunk.calculateHash()) {
            reply->status = static_cast<uint32_t>(StoreResult::CORRUPT);
            return reply;
        }
        if (migration) {
            autil::ScopedLock lock(_catalogLock);
            const auto admitted = _migrationAdmissions.find(reservationId);
            if (admitted == _migrationAdmissions.end() || admitted->second.session != session
                || admitted->second.bytes != chunk.length || admitted->second.expiresAtUs <= now) {
                reply->status = static_cast<uint32_t>(StoreResult::FULL);
                return reply;
            }
        }
        // Data hashing and copying do not hold the directory lock. A racing
        // deletion is checked again before the new chunk becomes discoverable.
        if (migration && draining()) { reply->status = static_cast<uint32_t>(StoreResult::FULL); return reply; }
        StoredChunk descriptor;
        descriptor.wireVersion = sourceVersion;
        descriptor.chunk = chunk;
        descriptor.parentHash = request.parentHash;
        descriptor.filePath = request.filePath;
        descriptor.groupGeneration = request.groupGeneration;
        descriptor.expiresAtUs = now + ttlUs;
        const auto result = _store->put(chunkPrefix + chunk.chainHash, request.bytes,
                                        chunk.contentHash, now + ttlUs, false, reservationId, now, request.generation,
                                        request.parentHash, request.filePath, chunk.offset + chunk.length, chunk.index + 1,
                                        &descriptor);
        if (result != StoreResult::OK) { reply->status = static_cast<uint32_t>(result); return reply; }
    }
    constexpr size_t BUCKET_COUNT = 64;
    constexpr size_t HEADERS_PER_BUCKET = 256;
    const auto catalogId = [&](size_t bucket) {
        return "catalog:" + request.keyHash + ":" + std::to_string(bucket);
    };
    const auto readCatalog = [&](size_t bucket, OperationData &catalog) {
        std::string encoded;
        if (_store->get(catalogId(bucket), "", now, encoded) == StoreResult::OK) {
            catalog.chunks = OperationData::decode(encoded)->chunks;
        }
    };
    const auto writeCatalog = [&](size_t bucket, const OperationData &catalog) {
        if (catalog.chunks.empty()) {
            _store->erase(catalogId(bucket));
            return StoreResult::OK;
        }
        const auto encoded = catalog.encode();
        return _store->put(catalogId(bucket), encoded, sha256(encoded), now + _ttlUs, true, "", now,
                           request.generation, request.parentHash, request.filePath);
    };
    autil::ScopedLock lock(_catalogLock);
    if (migration && request.action == Action::PUT && draining()) {
        if (!_store->containsCommittedChunk(chunkPrefix + request.chunk.chainHash, request.chunk.chainHash, now)) {
            _store->erase(chunkPrefix + request.chunk.chainHash);
        }
        reply->status = static_cast<uint32_t>(StoreResult::FULL);
        return reply;
    }
    const std::string deletedId = "deleted:" + request.keyHash + ":" + request.generation;
    const std::string latestDeletionId = "last_deleted:" + request.keyHash;
    if (request.action == Action::LIST) {
        if (request.recordId == "check_generation") {
            if (request.generation.empty()) { return reply; }
            std::string marker;
            const auto result = _store->get(deletedId, "", now, marker);
            if (result == StoreResult::OK || result == StoreResult::MISS) {
                reply->recordId = result == StoreResult::OK || parentDeleted(request.generation)
                    ? "deleted" : "not_deleted";
                reply->status = static_cast<uint32_t>(StoreResult::OK);
            }
            return reply;
        }
        // An empty catalog on this node can still veto stale chunks on a rejoined node.
        const auto marker = _store->get(latestDeletionId, "", now, reply->generation);
        if (marker != StoreResult::MISS && marker != StoreResult::OK) { return reply; }
        if (fileRequest) {
            std::string parentGeneration;
            if (_store->get(parentLatestId, "", now, parentGeneration) == StoreResult::OK) {
                reply->generation = parentGeneration;
            }
        }
        for (size_t bucket = 0; bucket < BUCKET_COUNT; ++bucket) {
            OperationData catalog;
            readCatalog(bucket, catalog);
            for (const auto &chunk : catalog.chunks) {
                if ((!fileRequest || request.groupGeneration.empty() || chunk.generation == request.groupGeneration)
                    && !parentDeleted(chunk.generation)
                    && _store->contains(chunkPrefix + chunk.chainHash, chunk.contentHash, chunk.length, now)) {
                    reply->chunks.push_back(chunk);
                }
            }
        }
        reply->status = static_cast<uint32_t>(StoreResult::OK);
        return reply;
    }
    if (request.action == Action::DELETE_GENERATION) {
        if (request.generation.empty()) { return reply; }
        auto result = _store->put(latestDeletionId, request.generation, sha256(request.generation),
                                  now + _ttlUs, true, "", now);
        if (result != StoreResult::OK) { reply->status = static_cast<uint32_t>(result); return reply; }
        result = _store->put(deletedId, "deleted", sha256("deleted"), now + _ttlUs, false, "", now);
        if (result != StoreResult::OK) { reply->status = static_cast<uint32_t>(result); return reply; }
        // The ownership directory survives catalog eviction and bounded header truncation.
        _store->erasePrefix(chunkPrefix, request.generation);
        eraseMigrationAdmissions(request.keyHash, "", request.generation);
        for (size_t bucket = 0; bucket < BUCKET_COUNT; ++bucket) {
            OperationData catalog;
            readCatalog(bucket, catalog);
            for (const auto &chunk : catalog.chunks) {
                if (chunk.generation == request.generation) { _store->erase(chunkPrefix + chunk.chainHash); }
            }
            const auto before = catalog.chunks.size();
            catalog.chunks.erase(std::remove_if(catalog.chunks.begin(), catalog.chunks.end(), [&](const Chunk &chunk) {
                return chunk.generation == request.generation;
            }), catalog.chunks.end());
            if (catalog.chunks.size() != before) {
                const auto written = writeCatalog(bucket, catalog);
                if (written != StoreResult::OK) { result = written; }
            }
        }
        reply->status = static_cast<uint32_t>(result);
        return reply;
    }
    if (request.action != Action::PUT) { return reply; }
    std::string deleted;
    if (parentDeleted(request.groupGeneration) || _store->get(deletedId, "", now, deleted) == StoreResult::OK) {
        _store->erase(chunkPrefix + request.chunk.chainHash);
        return reply;
    }
    // Hash buckets must not correlate with the SDK's index-based node striping.
    const size_t bucket = std::stoul(request.chunk.chainHash.substr(0, 2), nullptr, 16) % BUCKET_COUNT;
    OperationData catalog;
    readCatalog(bucket, catalog);
    if (std::none_of(catalog.chunks.begin(), catalog.chunks.end(), [&](const Chunk &old) {
            return old.chainHash == request.chunk.chainHash;
        })) {
        if (catalog.chunks.size() >= HEADERS_PER_BUCKET) { catalog.chunks.erase(catalog.chunks.begin()); }
        catalog.chunks.push_back(request.chunk);
    }
    reply->status = static_cast<uint32_t>(writeCatalog(bucket, catalog));
    if (reply->status != 0 && !_store->containsCommittedChunk(chunkPrefix + request.chunk.chainHash,
                                                            request.chunk.chainHash, now)) {
        _store->erase(chunkPrefix + request.chunk.chainHash);
    }
    if (reply->status == 0 && !_store->markChunkCommitted(chunkPrefix + request.chunk.chainHash,
                                                       request.chunk.chainHash)) {
        reply->status = static_cast<uint32_t>(StoreResult::MISS);
    }
    return reply;
}
REGISTER_RESOURCE(StoreR);
} // namespace cache
} // namespace navi_sched
