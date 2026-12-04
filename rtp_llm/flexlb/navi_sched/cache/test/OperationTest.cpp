#include "data/OperationData.h"
#include "resource/StoreR.h"
#include "unittest/unittest.h"

namespace navi_sched {
namespace cache {
TEST(OperationTest, MigrationEnvelopePreservesSourceIdentityAndRemainingLifetime) {
    OperationData request;
    request.version = 4;
    request.sourceVersion = 3;
    request.action = Action::HAS_CHUNK;
    request.parentHash = sha256("tenant-request");
    request.filePath = "step/state.tensor";
    request.groupGeneration = "attempt-3";
    request.remainingTtlUs = 1234567;
    request.nodeId = sha256("source-instance");
    request.keyHash = fileKeyHash(request.parentHash, request.filePath);
    auto decoded = OperationData::decode(request.encode());
    EXPECT_EQ(4, decoded->version);
    EXPECT_EQ(3, decoded->sourceVersion);
    EXPECT_EQ(Action::HAS_CHUNK, decoded->action);
    EXPECT_EQ(request.parentHash, decoded->parentHash);
    EXPECT_EQ(request.filePath, decoded->filePath);
    EXPECT_EQ(request.groupGeneration, decoded->groupGeneration);
    EXPECT_EQ(request.remainingTtlUs, decoded->remainingTtlUs);
    EXPECT_EQ(request.nodeId, decoded->nodeId);
    request.sourceVersion = 4;
    EXPECT_THROW(OperationData::decode(request.encode()), std::invalid_argument);
    request.sourceVersion = 2;
    request.remainingTtlUs = -1;
    EXPECT_THROW(OperationData::decode(request.encode()), std::invalid_argument);
}

TEST(OperationTest, HealthChecksStorageWithoutRequiringFreeCapacity) {
    StoreR resource;
    EXPECT_FALSE(resource.healthy());
    resource._containerBytes = 8192;
    resource._executionReserveBytes = 4096;
    resource._store = std::make_unique<MemoryStore>(4096);
    EXPECT_TRUE(resource.healthy());
    resource._executionReserveBytes = 8192;
    EXPECT_FALSE(resource.healthy());
    resource._executionReserveBytes = 4096;
    EXPECT_TRUE(resource.healthy());
    // Exhausted storage is still a functioning server; admission can reject writes.
    resource._store->setCapacity(0);
    EXPECT_EQ(0, resource._store->remainingBytes());
    EXPECT_TRUE(resource.healthy());
}

TEST(OperationTest, NonDefaultRoundTrip) {
    OperationData input;
    input.action = Action::PUT;
    input.status = 7;
    input.requestId = 123456;
    input.availableBytes = 987654321;
    input.keyHash = sha256("key");
    input.generation = "generation";
    input.recordId = "record";
    input.bytes = std::string("a\0b", 3);
    input.chunk.keyHash = input.keyHash;
    input.chunk.generation = input.generation;
    input.chunk.attemptId = "attempt";
    input.chunk.index = 42;
    input.chunk.offset = 77;
    input.chunk.length = 3;
    input.chunk.previousHash = sha256("previous");
    input.chunk.contentHash = sha256(input.bytes);
    input.chunk.chainHash = input.chunk.calculateHash();
    input.chunks.push_back(input.chunk);
    auto output = OperationData::decode(input.encode());
    EXPECT_EQ(input.action, output->action);
    EXPECT_EQ(7, output->status);
    EXPECT_EQ(123456, output->requestId);
    EXPECT_EQ(987654321, output->availableBytes);
    EXPECT_EQ(input.keyHash, output->keyHash);
    EXPECT_EQ("generation", output->generation);
    EXPECT_EQ("record", output->recordId);
    EXPECT_EQ(input.bytes, output->bytes);
    ASSERT_EQ(1, output->chunks.size());
    EXPECT_EQ(42, output->chunks[0].index);
    EXPECT_EQ(77, output->chunks[0].offset);
    EXPECT_EQ(input.chunk.chainHash, output->chunks[0].calculateHash());
    input.action = Action::RESERVE;
    input.bytes.clear();
    auto reservation = OperationData::decode(input.encode());
    EXPECT_EQ(Action::RESERVE, reservation->action);
    EXPECT_EQ(input.chunk.chainHash, reservation->chunk.chainHash);
    EXPECT_TRUE(reservation->bytes.empty());
}
TEST(OperationTest, GenerationDeleteReclaimsChunkWithoutItsCatalog) {
    StoreR resource;
    resource._store = std::make_unique<MemoryStore>(1024 * 1024);
    OperationData request;
    request.keyHash = sha256("orphan-test");
    request.generation = "deleted-generation";
    request.chunk.keyHash = request.keyHash;
    request.chunk.generation = request.generation;
    request.chunk.attemptId = "test-attempt";
    request.chunk.previousHash = prefixRoot(request.keyHash, request.generation);
    const std::string value(1024, 'x');
    request.chunk.length = value.size();
    request.chunk.contentHash = sha256(value);
    request.chunk.chainHash = request.chunk.calculateHash();
    request.recordId = request.chunk.chainHash;
    request.action = Action::RESERVE;
    ASSERT_EQ(0, resource.execute(request, 7)->status);
    request.action = Action::PUT;
    request.bytes = value;
    ASSERT_EQ(0, resource.execute(request, 7)->status);
    const size_t bucket = std::stoul(request.chunk.chainHash.substr(0, 2), nullptr, 16) % 64;
    resource._store->erase("catalog:" + request.keyHash + ":" + std::to_string(bucket));
    request.bytes.clear();
    request.action = Action::GET;
    ASSERT_EQ(value, resource.execute(request)->bytes);
    request.action = Action::DELETE_GENERATION;
    EXPECT_EQ(0, resource.execute(request)->status);
    request.action = Action::GET;
    EXPECT_EQ(static_cast<uint32_t>(StoreResult::MISS), resource.execute(request)->status);
}

TEST(OperationTest, ListOmitsPayloadRemovedWhileCatalogSurvives) {
    StoreR resource;
    resource._store = std::make_unique<MemoryStore>(1024 * 1024);
    OperationData request;
    request.keyHash = sha256("stale-catalog-test");
    request.generation = "generation";
    request.chunk.keyHash = request.keyHash;
    request.chunk.generation = request.generation;
    request.chunk.attemptId = "test-attempt";
    request.chunk.previousHash = prefixRoot(request.keyHash, request.generation);
    const std::string value(1024, 'x');
    request.chunk.length = value.size();
    request.chunk.contentHash = sha256(value);
    request.chunk.chainHash = request.chunk.calculateHash();
    request.recordId = request.chunk.chainHash;
    request.action = Action::RESERVE;
    ASSERT_EQ(0, resource.execute(request, 7)->status);
    request.action = Action::PUT;
    request.bytes = value;
    ASSERT_EQ(0, resource.execute(request, 7)->status);
    request.action = Action::LIST;
    request.bytes.clear();
    ASSERT_EQ(1, resource.execute(request)->chunks.size());
    const size_t bucket = std::stoul(request.chunk.chainHash.substr(0, 2), nullptr, 16) % 64;
    const auto catalogId = "catalog:" + request.keyHash + ":" + std::to_string(bucket);
    const auto payloadId = "chunk:" + request.keyHash + ":" + request.chunk.chainHash;
    auto *pinnedCatalog = resource._store->_cache->Lookup(catalogId);
    ASSERT_TRUE(pinnedCatalog);
    const std::string pressure(32768, 'p');
    for (int i = 0; i < 100; ++i) {
        ASSERT_EQ(StoreResult::OK, resource._store->put("pressure:" + std::to_string(i), pressure,
                                                      sha256(pressure), INT64_MAX));
    }
    ASSERT_FALSE(resource._store->contains(payloadId, request.chunk.contentHash, value.size(), 1));
    std::string catalog;
    ASSERT_EQ(StoreResult::OK, resource._store->get(catalogId, "", 1, catalog));
    ASSERT_EQ(1, OperationData::decode(catalog)->chunks.size());
    EXPECT_TRUE(resource.execute(request)->chunks.empty());
    resource._store->_cache->Release(pinnedCatalog);
}

TEST(OperationTest, FileProtocolRoundTripPreservesV2AndV3Fields) {
    OperationData legacy;
    legacy.keyHash = sha256("legacy");
    const auto oldBytes = legacy.encode();
    auto old = OperationData::decode(oldBytes);
    EXPECT_EQ(2, old->version);
    EXPECT_TRUE(old->parentHash.empty());
    OperationData file;
    file.version = 3;
    file.action = Action::LIST_FILES;
    file.parentHash = file.keyHash = sha256("parent");
    file.groupGeneration = "group";
    file.files.push_back({"state/a.bin", fileKeyHash(file.parentHash, "state/a.bin"), "group", 2, 123});
    auto roundTrip = OperationData::decode(file.encode());
    ASSERT_EQ(1, roundTrip->files.size());
    EXPECT_EQ(3, roundTrip->version);
    EXPECT_EQ("state/a.bin", roundTrip->files[0].filePath);
    EXPECT_EQ(123, roundTrip->files[0].totalBytes);
    EXPECT_EQ(file.parentHash, roundTrip->parentHash);
    EXPECT_EQ(oldBytes, old->encode());
}

TEST(OperationTest, ParentDeletionReclaimsAllFilesOrphansAndPendingQuota) {
    StoreR resource;
    resource._store = std::make_unique<MemoryStore>(4 * 1024 * 1024);
    const auto parent = sha256("parent");
    const auto make = [&](OperationData &op, const std::string &path, const std::string &generation,
                          const std::string &value, uint64_t index, uint64_t offset,
                          const std::string &previous) {
        op.version = 3;
        op.parentHash = parent;
        op.filePath = path;
        op.groupGeneration = op.generation = generation;
        op.keyHash = fileKeyHash(parent, path);
        op.chunk.keyHash = op.keyHash;
        op.chunk.generation = generation;
        op.chunk.attemptId = "attempt";
        op.chunk.index = index;
        op.chunk.offset = offset;
        op.chunk.previousHash = previous.empty() ? prefixRoot(op.keyHash, generation) : previous;
        op.chunk.length = value.size();
        op.chunk.contentHash = sha256(value);
        op.chunk.chainHash = op.chunk.calculateHash();
        op.recordId = op.chunk.chainHash;
    };
    const auto write = [&](OperationData &op, const std::string &bytes) {
        op.action = Action::RESERVE;
        EXPECT_EQ(0, resource.execute(op, 7)->status);
        op.action = Action::PUT;
        op.bytes = bytes;
        EXPECT_EQ(0, resource.execute(op, 7)->status);
    };
    OperationData first;
    make(first, "a.bin", "g1", "abc", 0, 0, "");
    write(first, "abc");
    const std::string large(65536, 'x');
    OperationData second;
    make(second, "state/b.bin", "g1", large, 0, 0, "");
    write(second, large);
    OperationData tail;
    make(tail, "state/b.bin", "g1", "tail", 1, large.size(), second.chunk.chainHash);
    write(tail, "tail");
    OperationData kept;
    make(kept, "kept.bin", "g2", "kept", 0, 0, "");
    write(kept, "kept");
    OperationData pending;
    make(pending, "pending.bin", "g1", large, 0, 0, "");
    pending.action = Action::RESERVE;
    ASSERT_EQ(0, resource.execute(pending, 7)->status);
    const auto before = resource._store->usedBytes();
    OperationData directory;
    directory.version = 3;
    directory.action = Action::LIST_FILES;
    directory.keyHash = directory.parentHash = parent;
    const auto listing = resource.execute(directory);
    ASSERT_EQ(3, listing->files.size());
    for (const auto &file : listing->files) {
        if (file.filePath == "state/b.bin") {
            EXPECT_EQ(2, file.chunkCount);
            EXPECT_EQ(large.size() + 4, file.totalBytes);
        }
    }
    resource._store->erasePrefix("catalog:" + second.keyHash + ":", "g1");
    ASSERT_EQ(3, resource.execute(directory)->files.size());
    directory.action = Action::DELETE_FILES;
    directory.groupGeneration = "g1";
    ASSERT_EQ(0, resource.execute(directory)->status);
    EXPECT_LT(resource._store->usedBytes() + large.size(), before);
    directory.action = Action::LIST_FILES;
    directory.groupGeneration.clear();
    const auto remaining = resource.execute(directory);
    ASSERT_EQ(1, remaining->files.size());
    EXPECT_EQ("kept.bin", remaining->files[0].filePath);
    EXPECT_EQ("g1", remaining->generation);
    first.action = Action::GET;
    EXPECT_NE(0, resource.execute(first)->status);
    second.action = Action::GET;
    EXPECT_NE(0, resource.execute(second)->status);
    kept.action = Action::GET;
    EXPECT_EQ("kept", resource.execute(kept)->bytes);
    pending.action = Action::PUT;
    pending.bytes = large;
    EXPECT_NE(0, resource.execute(pending, 7)->status);
    pending.action = Action::RESERVE;
    pending.bytes.clear();
    EXPECT_NE(0, resource.execute(pending, 7)->status);
    directory.recordId = "check_generation";
    directory.groupGeneration = "g1";
    EXPECT_EQ("deleted", resource.execute(directory)->recordId);
    directory.groupGeneration = "g2";
    EXPECT_EQ("not_deleted", resource.execute(directory)->recordId);
    directory.action = Action::DELETE_FILES;
    directory.recordId.clear();
    directory.groupGeneration.clear();
    directory.bytes = "[]";
    EXPECT_NE(0, resource.execute(directory)->status);
    directory.bytes = "[123]";
    EXPECT_NE(0, resource.execute(directory)->status);
    directory.bytes = "[\"g1\",\"g2\"]";
    EXPECT_EQ(0, resource.execute(directory)->status);
    directory.action = Action::LIST_FILES;
    directory.bytes.clear();
    EXPECT_TRUE(resource.execute(directory)->files.empty());
    kept.action = Action::RESERVE;
    EXPECT_NE(0, resource.execute(kept, 7)->status);
    resource.endSession(7, nullptr);
}

TEST(OperationTest, FailedCatalogPublicationReclaimsOnlyUncommittedPayload) {
    const auto run = [&](bool retryCommittedChunk) {
        SCOPED_TRACE(retryCommittedChunk ? "repair previously committed chunk" : "publish new uncommitted chunk");
        StoreR resource;
        resource._store = std::make_unique<MemoryStore>(65536);
        const auto prepare = [&](OperationData &op, const std::string &value, uint64_t index,
                                 const std::string &previous) {
            op.keyHash = sha256("catalog-admission-failure");
            op.generation = "generation";
            op.chunk.keyHash = op.keyHash; op.chunk.generation = op.generation;
            op.chunk.attemptId = "attempt"; op.chunk.index = index;
            op.chunk.offset = index * 1024; op.chunk.length = value.size();
            op.chunk.previousHash = previous.empty() ? prefixRoot(op.keyHash, op.generation) : previous;
            op.chunk.contentHash = sha256(value); op.chunk.chainHash = op.chunk.calculateHash();
            op.recordId = op.chunk.chainHash;
        };
        OperationData prefix;
        const std::string prefixBytes(1024, 'p');
        prepare(prefix, prefixBytes, 0, "");
        prefix.action = Action::RESERVE;
        ASSERT_EQ(0, resource.execute(prefix, 7)->status);
        prefix.action = Action::PUT; prefix.bytes = prefixBytes;
        ASSERT_EQ(0, resource.execute(prefix, 7)->status);
        const auto prefixId = "chunk:" + prefix.keyHash + ":" + prefix.chunk.chainHash;
        const size_t prefixBucket = std::stoul(prefix.chunk.chainHash.substr(0, 2), nullptr, 16) % 64;
        const auto prefixCatalog = "catalog:" + prefix.keyHash + ":" + std::to_string(prefixBucket);
        const auto pin = [&](const std::string &id) {
            auto *handle = resource._store->_cache->Lookup(id);
            return std::shared_ptr<autil::CacheBase::Handle>(handle, [&](autil::CacheBase::Handle *value) {
                if (value) { resource._store->_cache->Release(value); }
            });
        };
        auto prefixPin = pin(prefixId);
        auto catalogPin = pin(prefixCatalog);
        ASSERT_TRUE(prefixPin); ASSERT_TRUE(catalogPin);
        OperationData attempted;
        std::shared_ptr<autil::CacheBase::Handle> attemptedPin;
        std::string attemptedId;
        const std::string nextBytes(1024, 'n');
        if (retryCommittedChunk) {
            // An absent catalog forces actual repair instead of an identical no-op retry.
            resource._store->erase(prefixCatalog);
            prepare(attempted, prefixBytes, 0, "");
            attempted.bytes = prefixBytes;
            attemptedId = prefixId;
        } else {
            prepare(attempted, nextBytes, 1, prefix.chunk.chainHash);
            attempted.action = Action::RESERVE;
            ASSERT_EQ(0, resource.execute(attempted, 7)->status);
            attemptedId = "chunk:" + attempted.keyHash + ":" + attempted.chunk.chainHash;
            StoredChunk descriptor;
            descriptor.chunk = attempted.chunk;
            descriptor.expiresAtUs = INT64_MAX;
            const auto reservation = "reserve:7:" + attempted.keyHash + ":" + attempted.recordId;
            // Materialize the same complete, hash-checked PUT stage so its handle
            // can be pinned before forcing the following catalog admission to fail.
            ASSERT_EQ(StoreResult::OK, resource._store->put(attemptedId, nextBytes,
                attempted.chunk.contentHash, descriptor.expiresAtUs, false, reservation, 1,
                attempted.generation, "", "", 2048, 2, &descriptor));
            ASSERT_FALSE(resource._store->containsCommittedChunk(attemptedId, attempted.chunk.chainHash, 1));
            attemptedPin = pin(attemptedId);
            ASSERT_TRUE(attemptedPin);
            attempted.bytes = nextBytes;
        }
        ASSERT_EQ(0, resource._store->pendingReservations());
        // All current charges are pinned. Replacing/repairing the catalog now
        // requires additional capacity and cannot evict the tested payloads.
        resource._store->setCapacity(resource._store->usedBytes());
        attempted.action = Action::PUT;
        EXPECT_EQ(static_cast<uint32_t>(StoreResult::FULL), resource.execute(attempted, 7)->status);
        EXPECT_EQ(0, resource._store->pendingReservations());
        attempted.action = Action::GET;
        const auto result = resource.execute(attempted);
        if (retryCommittedChunk) {
            EXPECT_EQ(0, result->status); EXPECT_EQ(prefixBytes, result->bytes);
            EXPECT_TRUE(resource._store->containsCommittedChunk(attemptedId, attempted.chunk.chainHash, 1));
        } else {
            EXPECT_EQ(static_cast<uint32_t>(StoreResult::MISS), result->status);
            EXPECT_TRUE(result->bytes.empty());
            std::string removed;
            EXPECT_EQ(StoreResult::MISS, resource._store->get(attemptedId, attempted.chunk.contentHash, 1, removed));
        }
        prefix.action = Action::GET;
        EXPECT_EQ(prefixBytes, resource.execute(prefix)->bytes);
    };
    run(false);
    run(true);
}

} // namespace cache
} // namespace navi_sched
