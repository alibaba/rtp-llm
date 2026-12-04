#include <vector>
#include <atomic>
#include <thread>
#include <stdexcept>
#include "common/NaviSchedCacheKey.h"
#include "storage/MemoryStore.h"
#include "unittest/unittest.h"

namespace navi_sched {
namespace cache {
TEST(MemoryStoreTest, RemovalReasonsExcludeReplacementRetriesAndShutdown) {
    std::vector<std::string> reasons;
    std::vector<size_t> sizes;
    const std::string value(1000, 'x');
    {
        MemoryStore store(2048, [&](const std::string &reason, size_t bytes, bool chunk) {
            EXPECT_TRUE(chunk);
            reasons.push_back(reason);
            sizes.push_back(bytes);
        });
        ASSERT_EQ(StoreResult::OK, store.put("chunk:a", value, sha256(value), 100));
        ASSERT_EQ(StoreResult::OK, store.put("chunk:a", value, sha256(value), 100));
        EXPECT_TRUE(reasons.empty());
        ASSERT_EQ(StoreResult::OK, store.put("chunk:b", value, sha256(value), 100));
        EXPECT_EQ(std::vector<std::string>({"eviction"}), reasons);
        std::string output;
        EXPECT_EQ(StoreResult::MISS, store.get("chunk:a", sha256(value), 1, output));
        EXPECT_EQ(StoreResult::OK, store.get("chunk:b", sha256(value), 1, output));
        store.erase("chunk:b");
        store.erase("chunk:b");
        EXPECT_EQ(std::vector<std::string>({"eviction", "delete"}), reasons);
        EXPECT_EQ(std::vector<size_t>({1000, 1000}), sizes);
        ASSERT_EQ(StoreResult::OK, store.put("chunk:c", "a", sha256("a"), 100));
        ASSERT_EQ(StoreResult::OK, store.put("chunk:c", "b", sha256("b"), 100, true));
        EXPECT_EQ(2, reasons.size());
    }
    EXPECT_EQ(2, reasons.size());
}

TEST(MemoryStoreTest, SessionFailureIsNotCapacityEvictionOrSuccessfulCommit) {
    std::vector<std::string> reasons;
    MemoryStore store(32768, [&](const std::string &reason, size_t, bool chunk) {
        EXPECT_FALSE(chunk);
        reasons.push_back(reason);
    });
    const std::string value(1000, 'x');
    ASSERT_EQ(StoreResult::OK, store.reserve("a", "data:a", sha256(value), 1000, 1, 100, 9));
    store.releaseSession(9);
    EXPECT_EQ(std::vector<std::string>({"session_failed"}), reasons);
    ASSERT_EQ(StoreResult::OK, store.reserve("b", "data:b", sha256(value), 1000, 1, 100, 10));
    ASSERT_EQ(StoreResult::OK, store.put("data:b", value, sha256(value), 100, false, "b", 2));
    EXPECT_EQ(1, reasons.size());
}

TEST(MemoryStoreTest, ImmutableCheckedRecords) {
    MemoryStore store(16384);
    std::string output;
    EXPECT_EQ(StoreResult::CORRUPT, store.put("a", "abc", sha256("abd"), 100));
    EXPECT_EQ(StoreResult::MISS, store.get("a", sha256("abc"), 1, output));
    ASSERT_EQ(StoreResult::OK, store.put("a", "abc", sha256("abc"), 100));
    EXPECT_GT(store.usedBytes(), 3);
    EXPECT_EQ(StoreResult::OK, store.put("a", "abc", sha256("abc"), 100));
    EXPECT_EQ(StoreResult::CONFLICT, store.put("a", "abd", sha256("abd"), 100));
    EXPECT_EQ(StoreResult::OK, store.get("a", sha256("abc"), 1, output));
    EXPECT_EQ("abc", output);
    EXPECT_EQ(StoreResult::CORRUPT, store.get("a", sha256("abd"), 1, output));
    EXPECT_TRUE(output.empty());
    EXPECT_EQ(StoreResult::MISS, store.get("a", sha256("abc"), 100, output));
    EXPECT_TRUE(output.empty());
    store.erase("a");
    EXPECT_EQ(0, store.usedBytes());
}

TEST(MemoryStoreTest, EvictionAndShrink) {
    MemoryStore store(2048);
    const std::string value(1000, 'x');
    const auto hash = sha256(value);
    ASSERT_EQ(StoreResult::OK, store.put("a", value, hash, 100));
    ASSERT_EQ(StoreResult::OK, store.put("b", value, hash, 100));
    EXPECT_LE(store.usedBytes(), 2048);
    std::string output;
    EXPECT_EQ(StoreResult::MISS, store.get("a", hash, 1, output));
    EXPECT_EQ(StoreResult::OK, store.get("b", hash, 1, output));
    store.setCapacity(0);
    EXPECT_EQ(0, store.usedBytes());
    EXPECT_EQ(StoreResult::MISS, store.get("b", hash, 1, output));
    EXPECT_EQ(StoreResult::FULL, store.put("c", value, hash, 100));
}

TEST(MemoryStoreTest, AdmissionIncludesMetadataAndRecoversAfterRejection) {
    MemoryStore store(4096);
    // Payload alone fits exactly, but entry/key/LRU metadata must fit too.
    const std::string value(4096, 'x');
    EXPECT_EQ(StoreResult::FULL, store.put("large", value, sha256(value), 100));
    EXPECT_EQ(0, store.usedBytes());
    std::string output;
    EXPECT_EQ(StoreResult::MISS, store.get("large", sha256(value), 1, output));
    EXPECT_TRUE(output.empty());
    ASSERT_EQ(StoreResult::OK, store.put("small", "small", sha256("small"), 100));
    EXPECT_EQ(StoreResult::OK, store.get("small", sha256("small"), 1, output));
    EXPECT_EQ("small", output);
    EXPECT_LE(store.usedBytes(), 4096);
}

TEST(MemoryStoreTest, ReservationPinsCapacityAndCommitConsumesIt) {
    MemoryStore store(16384);
    const std::string value(8000, 'v');
    const auto hash = sha256(value);
    ASSERT_EQ(StoreResult::OK, store.reserve("lease-1", "data-1", hash, value.size(), 1, 100));
    const auto reserved = store.usedBytes();
    EXPECT_GT(reserved, value.size());
    EXPECT_EQ(StoreResult::OK, store.reserve("lease-1", "data-1", hash, value.size(), 2, 100));
    EXPECT_EQ(reserved, store.usedBytes());
    EXPECT_EQ(StoreResult::CONFLICT, store.reserve("lease-1", "other", hash, value.size(), 2, 100));
    EXPECT_EQ(StoreResult::FULL, store.reserve("lease-2", "data-2", hash, value.size(), 2, 100));
    ASSERT_EQ(StoreResult::OK, store.put("data-1", value, hash, 200, false, "lease-1", 3));
    EXPECT_LT(store.usedBytes(), reserved);
    std::string output;
    EXPECT_EQ(StoreResult::OK, store.get("data-1", hash, 4, output));
    EXPECT_EQ(value, output);
    EXPECT_EQ(StoreResult::OK, store.put("data-1", value, hash, 200, false, "lease-1", 5));
    EXPECT_EQ(StoreResult::FULL, store.put("data-2", value, hash, 200, false, "unknown-lease", 5));
}

TEST(MemoryStoreTest, ReservationExpiryAndShrinkReleasePinnedCapacity) {
    MemoryStore store(16384);
    const std::string value(8000, 'v');
    const auto hash = sha256(value);
    ASSERT_EQ(StoreResult::OK, store.reserve("expired", "data", hash, value.size(), 1, 10));
    EXPECT_EQ(StoreResult::FULL, store.put("data", value, hash, 100, false, "expired", 10));
    EXPECT_EQ(0, store.usedBytes());
    ASSERT_EQ(StoreResult::OK, store.reserve("live", "data", hash, value.size(), 11, 100));
    store.setCapacity(0);
    EXPECT_EQ(0, store.usedBytes());
    EXPECT_EQ(StoreResult::FULL, store.reserve("live", "data", hash, value.size(), 11, 100));
}

TEST(MemoryStoreTest, FailedSessionReleasesOnlyItsUncommittedReservations) {
    MemoryStore store(65536);
    const std::string value(8000, 'v');
    const auto hash = sha256(value);
    ASSERT_EQ(StoreResult::OK, store.reserve("done", "committed", hash, value.size(), 1, 100, 1));
    ASSERT_EQ(StoreResult::OK, store.put("committed", value, hash, 200, false, "done", 2));
    const auto committed = store.usedBytes();
    ASSERT_EQ(StoreResult::OK, store.reserve("half", "partial", hash, value.size(), 3, 100, 1));
    ASSERT_EQ(StoreResult::OK, store.reserve("other", "other-data", hash, value.size(), 3, 100, 2));
    EXPECT_EQ(StoreResult::CONFLICT, store.reserve("half", "partial", hash, value.size(), 3, 100, 2));
    store.releaseSession(1);
    EXPECT_GT(store.usedBytes(), committed);
    EXPECT_EQ(StoreResult::FULL, store.put("partial", value, hash, 200, false, "half", 4));
    std::string output;
    ASSERT_EQ(StoreResult::OK, store.get("committed", hash, 4, output));
    EXPECT_EQ(value, output);
    ASSERT_EQ(StoreResult::OK, store.put("other-data", value, hash, 200, false, "other", 4));
    const auto both = store.usedBytes();
    store.releaseSession(1);
    store.releaseSession(2);
    EXPECT_EQ(both, store.usedBytes());
    EXPECT_EQ(StoreResult::OK, store.reserve("remaining", "new", hash, value.size(), 5, 100, 3));
    store.releaseSession(3);
    EXPECT_EQ(both, store.usedBytes());
}
TEST(MemoryStoreTest, IdleExpiryReleasesChargedMemoryInBoundedBatches) {
    MemoryStore store(1024 * 1024);
    const std::string value(1024, 'x');
    for (int i = 0; i < 20; ++i) {
        ASSERT_EQ(StoreResult::OK, store.put("chunk:" + std::to_string(i), value, sha256(value), 100));
    }
    EXPECT_GT(store.usedBytes(), 20 * 1024);
    EXPECT_EQ(0, store.expire(99, 3));
    EXPECT_EQ(3, store.expire(100, 3));
    EXPECT_GT(store.usedBytes(), 0);
    EXPECT_EQ(17, store.expire(100, 100));
    EXPECT_EQ(0, store.usedBytes());
    EXPECT_EQ(0, store.expire(100, 100));
}

TEST(MemoryStoreTest, ExpirationNeverRemovesReplacedOrEvictedEntries) {
    MemoryStore store(32768);
    const std::string oldValue(1024, 'a'), newValue(1024, 'b');
    ASSERT_EQ(StoreResult::OK, store.put("chunk:key", oldValue, sha256(oldValue), 100));
    ASSERT_EQ(StoreResult::OK, store.put("chunk:key", newValue, sha256(newValue), 200, true));
    store.expire(100);
    std::string output;
    ASSERT_EQ(StoreResult::OK, store.get("chunk:key", sha256(newValue), 101, output));
    EXPECT_EQ(newValue, output);
    for (int i = 0; i < 100; ++i) {
        ASSERT_EQ(StoreResult::OK, store.put("chunk:" + std::to_string(i), oldValue, sha256(oldValue), 150));
    }
    EXPECT_LE(store.expire(150), 32);
    store.expire(200);
    EXPECT_EQ(0, store.usedBytes());
}

TEST(MemoryStoreTest, PrefixDeletionReclaimsOrphansAndPreservesOtherGenerations) {
    MemoryStore store(32768);
    const std::string value(1024, 'x');
    ASSERT_EQ(StoreResult::OK, store.put("chunk:key:lost", value, sha256(value), 200, false, "", 1, "old"));
    ASSERT_EQ(StoreResult::OK, store.put("chunk:key:current", value, sha256(value), 200, false, "", 1, "new"));
    ASSERT_EQ(StoreResult::OK, store.put("chunk:other:lost", value, sha256(value), 200, false, "", 1, "old"));
    EXPECT_EQ(1, store.erasePrefix("chunk:key:", "old"));
    std::string output;
    EXPECT_EQ(StoreResult::MISS, store.get("chunk:key:lost", sha256(value), 2, output));
    EXPECT_EQ(StoreResult::OK, store.get("chunk:key:current", sha256(value), 2, output));
    EXPECT_EQ(StoreResult::OK, store.get("chunk:other:lost", sha256(value), 2, output));
    EXPECT_EQ(2, store.expire(200));
    EXPECT_EQ(0, store.usedBytes());
}

TEST(MemoryStoreTest, ContainsChecksMetadataWithoutReadingPayload) {
    MemoryStore store(2 * 1024 * 1024);
    const std::string value(1024 * 1024, 'x');
    const auto hash = sha256(value);
    ASSERT_EQ(StoreResult::OK, store.put("chunk:key", value, hash, 100));
    EXPECT_TRUE(store.contains("chunk:key", hash, value.size(), 1));
    EXPECT_FALSE(store.contains("chunk:key", sha256("wrong"), value.size(), 1));
    EXPECT_FALSE(store.contains("chunk:key", hash, value.size() + 1, 1));
    EXPECT_FALSE(store.contains("chunk:key", hash, value.size(), 100));
    EXPECT_FALSE(store.contains("absent", hash, value.size(), 1));
    store.erase("chunk:key");
    EXPECT_FALSE(store.contains("chunk:key", hash, value.size(), 1));
}

TEST(MemoryStoreTest, FailedFileSessionReleasesItsQuotaWithoutDeletingCommittedFile) {
    MemoryStore store(1024 * 1024);
    const std::string value(1024, 'x');
    ASSERT_EQ(StoreResult::OK, store.put("chunk:committed", value, sha256(value), 1000,
                                       false, "", 1, "g", "parent", "a.bin", 1024));
    const auto before = store.usedBytes();
    ASSERT_EQ(StoreResult::OK, store.reserve("quota", "chunk:partial", sha256(value), 1024,
                                           1, 100, 7, "parent", "g"));
    EXPECT_GT(store.usedBytes(), before);
    store.releaseSession(7);
    EXPECT_EQ(before, store.usedBytes());
    const auto files = store.listFiles("parent", "g", 2);
    ASSERT_EQ(1, files.size());
    EXPECT_EQ("a.bin", files[0].filePath);
    EXPECT_EQ(1024, files[0].totalBytes);
}

namespace {
StoredChunk storedChunk(const std::string &label, const std::string &bytes, int64_t expiry = 100) {
    StoredChunk saved;
    saved.wireVersion = 3;
    saved.parentHash = sha256("migration-parent");
    saved.filePath = label + ".bin";
    saved.groupGeneration = "group";
    saved.expiresAtUs = expiry;
    auto &chunk = saved.chunk;
    chunk.keyHash = fileKeyHash(saved.parentHash, saved.filePath);
    chunk.generation = saved.groupGeneration;
    chunk.attemptId = "attempt";
    chunk.previousHash = prefixRoot(chunk.keyHash, chunk.generation);
    chunk.length = bytes.size();
    chunk.contentHash = sha256(bytes);
    chunk.chainHash = chunk.calculateHash();
    return saved;
}
std::string storedChunkId(const StoredChunk &saved) {
    return "chunk:" + saved.chunk.keyHash + ":" + saved.chunk.chainHash;
}
StoreResult putStoredChunk(MemoryStore &store, const StoredChunk &saved, const std::string &bytes) {
    return store.put(storedChunkId(saved), bytes, saved.chunk.contentHash, saved.expiresAtUs,
                     false, "", 1, saved.chunk.generation, saved.parentHash, saved.filePath,
                     saved.chunk.offset + saved.chunk.length, saved.chunk.index + 1, &saved);
}
} // namespace

TEST(MemoryStoreTest, MigrationExportsOnlyCommittedPayloadDescriptors) {
    MemoryStore store(1024 * 1024);
    const std::string bytes(1024, 'c');
    const auto saved = storedChunk("state", bytes);
    const auto id = storedChunkId(saved);
    ASSERT_EQ(StoreResult::OK, store.reserve("migration-quota", "chunk:pending", sha256(bytes),
                                           bytes.size(), 1, 50, 7));
    ASSERT_EQ(StoreResult::OK, store.put("catalog:unrelated", "catalog", sha256("catalog"), 100));
    ASSERT_EQ(StoreResult::OK, store.put("chunk:no-descriptor", bytes, sha256(bytes), 100));
    ASSERT_EQ(StoreResult::OK, putStoredChunk(store, saved, bytes));
    auto page = store.listCommittedChunks("", 10, 10, 2);
    EXPECT_TRUE(page.done); EXPECT_TRUE(page.chunks.empty());
    EXPECT_FALSE(store.markChunkCommitted(id, sha256("wrong-chain")));
    ASSERT_TRUE(store.markChunkCommitted(id, saved.chunk.chainHash));
    store.erase("catalog:unrelated"); // Descriptor survives independent catalog removal.
    page = store.listCommittedChunks("", 10, 10, 2);
    ASSERT_EQ(1, page.chunks.size());
    EXPECT_TRUE(page.done);
    EXPECT_EQ(saved.parentHash, page.chunks[0].parentHash);
    EXPECT_EQ(saved.filePath, page.chunks[0].filePath);
    EXPECT_EQ(saved.groupGeneration, page.chunks[0].groupGeneration);
    EXPECT_EQ(saved.expiresAtUs, page.chunks[0].expiresAtUs);
    StoredChunk output;
    std::string payload;
    ASSERT_EQ(StoreResult::OK, store.readCommittedChunk(id, saved.chunk.chainHash, 2, output, payload));
    EXPECT_EQ(bytes, payload); EXPECT_EQ(saved.chunk.chainHash, output.chunk.chainHash);
}

TEST(MemoryStoreTest, MigrationDescriptorCopiesAndChargesAllDynamicMetadata) {
    MemoryStore plain(1024 * 1024), described(1024 * 1024);
    const std::string bytes(1024, 'd');
    auto saved = storedChunk("large-header", bytes);
    saved.chunk.attemptId.assign(8192, 'a'); saved.chunk.chainHash = saved.chunk.calculateHash();
    const auto originalChain = saved.chunk.chainHash;
    const auto id = storedChunkId(saved);
    ASSERT_EQ(StoreResult::OK, plain.put(id, bytes, saved.chunk.contentHash, saved.expiresAtUs,
                                       false, "", 1, saved.chunk.generation, saved.parentHash, saved.filePath,
                                       saved.chunk.length, 1));
    ASSERT_EQ(StoreResult::OK, putStoredChunk(described, saved, bytes));
    EXPECT_GE(described.usedBytes() - plain.usedBytes(), 8192 + sizeof(StoredChunk));
    ASSERT_TRUE(described.markChunkCommitted(id, saved.chunk.chainHash));
    saved.filePath = "mutated"; saved.chunk.attemptId.clear();
    auto page = described.listCommittedChunks("", 1, 1, 2);
    ASSERT_EQ(1, page.chunks.size());
    EXPECT_EQ(8192, page.chunks[0].chunk.attemptId.size());
    EXPECT_EQ(originalChain, page.chunks[0].chunk.chainHash);
    EXPECT_EQ("large-header.bin", page.chunks[0].filePath);
    described.erase(id); EXPECT_EQ(0, described.usedBytes());
}

TEST(MemoryStoreTest, MigrationEnumerationAdvancesAcrossBoundedUncommittedPages) {
    MemoryStore store(1024 * 1024);
    const std::string bytes(100, 'p');
    std::vector<StoredChunk> descriptors;
    for (size_t i = 0; i < 7; ++i) {
        auto saved = storedChunk(std::to_string(i), bytes);
        ASSERT_EQ(StoreResult::OK, putStoredChunk(store, saved, bytes));
        if (i % 2 == 0) { ASSERT_TRUE(store.markChunkCommitted(storedChunkId(saved), saved.chunk.chainHash)); }
        descriptors.push_back(saved);
    }
    std::string cursor;
    std::set<std::string> delivered;
    bool done = false;
    for (size_t pages = 0; !done && pages < 8; ++pages) {
        const auto page = store.listCommittedChunks(cursor, 1, 1, 2);
        EXPECT_LE(page.chunks.size(), 1);
        EXPECT_GT(page.nextId, cursor);
        for (const auto &saved : page.chunks) { EXPECT_TRUE(delivered.insert(saved.chunk.chainHash).second); }
        cursor = page.nextId; done = page.done;
    }
    EXPECT_TRUE(done); EXPECT_EQ(4, delivered.size());
    EXPECT_THROW(store.listCommittedChunks("", 0, 1, 2), std::invalid_argument);
    EXPECT_THROW(store.listCommittedChunks("", 1, 0, 2), std::invalid_argument);
}

TEST(MemoryStoreTest, MigrationReadRejectsWrongIdentityUncommittedExpiredAndDeletedData) {
    MemoryStore store(1024 * 1024);
    const std::string bytes(1024, 'r');
    const auto saved = storedChunk("read", bytes);
    const auto id = storedChunkId(saved);
    ASSERT_EQ(StoreResult::OK, putStoredChunk(store, saved, bytes));
    StoredChunk output; std::string payload = "stale";
    EXPECT_EQ(StoreResult::MISS, store.readCommittedChunk(id, saved.chunk.chainHash, 2, output, payload));
    EXPECT_TRUE(payload.empty());
    ASSERT_TRUE(store.markChunkCommitted(id, saved.chunk.chainHash));
    EXPECT_EQ(StoreResult::CORRUPT, store.readCommittedChunk(id, sha256("wrong"), 2, output, payload));
    EXPECT_TRUE(payload.empty());
    EXPECT_EQ(StoreResult::MISS, store.readCommittedChunk(id, saved.chunk.chainHash, 100, output, payload));
    EXPECT_TRUE(store.listCommittedChunks("", 10, 10, 100).chunks.empty());
    store.eraseFiles(saved.parentHash, saved.groupGeneration);
    EXPECT_EQ(StoreResult::MISS, store.readCommittedChunk(id, saved.chunk.chainHash, 2, output, payload));
    EXPECT_TRUE(payload.empty()); EXPECT_TRUE(output.chunk.chainHash.empty());
    EXPECT_TRUE(store.listCommittedChunks("", 10, 10, 2).chunks.empty());
}

TEST(MemoryStoreTest, MigrationReadAndConcurrentDeleteReturnOnlyCorrectDataOrMiss) {
    MemoryStore store(8 * 1024 * 1024);
    const std::string bytes(1024 * 1024, 'x');
    const auto saved = storedChunk("concurrent", bytes);
    const auto id = storedChunkId(saved);
    for (size_t i = 0; i < 16; ++i) {
        ASSERT_EQ(StoreResult::OK, putStoredChunk(store, saved, bytes));
        ASSERT_TRUE(store.markChunkCommitted(id, saved.chunk.chainHash));
        std::atomic<bool> begin{false};
        std::thread reader([&] {
            while (!begin.load(std::memory_order_acquire)) { std::this_thread::yield(); }
            StoredChunk output; std::string payload;
            const auto result = store.readCommittedChunk(id, saved.chunk.chainHash, 2, output, payload);
            EXPECT_TRUE(result == StoreResult::OK || result == StoreResult::MISS);
            if (result == StoreResult::OK) { EXPECT_EQ(bytes, payload); EXPECT_EQ(saved.chunk.chainHash, output.chunk.chainHash); }
            else { EXPECT_TRUE(payload.empty()); }
        });
        begin.store(true, std::memory_order_release);
        store.erasePrefix("chunk:" + saved.chunk.keyHash + ":", saved.chunk.generation);
        reader.join();
        StoredChunk output; std::string payload;
        EXPECT_EQ(StoreResult::MISS, store.readCommittedChunk(id, saved.chunk.chainHash, 2, output, payload));
        EXPECT_TRUE(payload.empty());
    }
}

TEST(MemoryStoreTest, MigrationCompletionSkipsFutureScansWithoutDeletingSource) {
    MemoryStore store(1024 * 1024);
    const std::string bytes(1024, 'm');
    const auto saved = storedChunk("migrated", bytes);
    const auto id = storedChunkId(saved);
    ASSERT_EQ(StoreResult::OK, putStoredChunk(store, saved, bytes));
    EXPECT_FALSE(store.containsCommittedChunk(id, saved.chunk.chainHash, 2));
    EXPECT_FALSE(store.markChunkMigrated(id, saved.chunk.chainHash, 2));
    ASSERT_TRUE(store.markChunkCommitted(id, saved.chunk.chainHash));
    EXPECT_TRUE(store.containsCommittedChunk(id, saved.chunk.chainHash, 2));
    EXPECT_FALSE(store.containsCommittedChunk(id, sha256("wrong"), 2));
    EXPECT_FALSE(store.containsCommittedChunk(id, saved.chunk.chainHash, 100));
    EXPECT_FALSE(store.markChunkMigrated(id, saved.chunk.chainHash, 100));
    ASSERT_TRUE(store.markChunkMigrated(id, saved.chunk.chainHash, 2));
    ASSERT_TRUE(store.markChunkMigrated(id, saved.chunk.chainHash, 2));
    EXPECT_TRUE(store.listCommittedChunks("", 10, 10, 2).chunks.empty());
    EXPECT_TRUE(store.containsCommittedChunk(id, saved.chunk.chainHash, 2));
    StoredChunk output; std::string payload;
    ASSERT_EQ(StoreResult::OK, store.readCommittedChunk(id, saved.chunk.chainHash, 2, output, payload));
    EXPECT_TRUE(output.migrationComplete); EXPECT_EQ(bytes, payload);
    ASSERT_EQ(StoreResult::OK, putStoredChunk(store, saved, bytes));
    EXPECT_TRUE(store.listCommittedChunks("", 10, 10, 2).chunks.empty());
    store.erase(id); EXPECT_FALSE(store.markChunkMigrated(id, saved.chunk.chainHash, 2));
}

TEST(MemoryStoreTest, PendingReservationCountTracksSessionCommitExpiryAndDelete) {
    MemoryStore store(1024 * 1024);
    const std::string bytes(1024, 'q');
    EXPECT_EQ(0, store.pendingReservations());
    ASSERT_EQ(StoreResult::OK, store.reserve("a", "a-data", sha256(bytes), bytes.size(), 1, 10, 1));
    ASSERT_EQ(StoreResult::OK, store.reserve("b", "b-data", sha256(bytes), bytes.size(), 1, 20, 2));
    EXPECT_EQ(2, store.pendingReservations());
    store.releaseSession(1); EXPECT_EQ(1, store.pendingReservations());
    ASSERT_EQ(StoreResult::OK, store.put("b-data", bytes, sha256(bytes), 100, false, "b", 2));
    EXPECT_EQ(0, store.pendingReservations());
    ASSERT_EQ(StoreResult::OK, store.reserve("expired", "c-data", sha256(bytes), bytes.size(), 3, 10, 3));
    store.expire(10); EXPECT_EQ(0, store.pendingReservations());
}

TEST(MemoryStoreTest, MigrationDescriptorMustMatchStoredIdentityAndPayload) {
    MemoryStore store(1024 * 1024);
    const std::string bytes(1024, 'v');
    const auto saved = storedChunk("identity", bytes);
    auto wrong = saved; wrong.expiresAtUs = 101;
    EXPECT_EQ(StoreResult::CORRUPT, store.put(storedChunkId(saved), bytes, saved.chunk.contentHash, 100,
              false, "", 1, saved.chunk.generation, saved.parentHash, saved.filePath, 1024, 1, &wrong));
    wrong = saved; wrong.chunk.offset = 1;
    EXPECT_EQ(StoreResult::CORRUPT, putStoredChunk(store, wrong, bytes));
    EXPECT_EQ(0, store.usedBytes());
    ASSERT_EQ(StoreResult::OK, putStoredChunk(store, saved, bytes));
    ASSERT_TRUE(store.markChunkCommitted(storedChunkId(saved), saved.chunk.chainHash));
    auto page = store.listCommittedChunks("", 10, 10, 2);
    ASSERT_EQ(1, page.chunks.size());
    EXPECT_EQ(0, page.chunks[0].chunk.index); EXPECT_EQ(0, page.chunks[0].chunk.offset);
}

} // namespace cache
} // namespace navi_sched
