#include "data/OperationData.h"
#include "resource/StoreR.h"
#include "unittest/unittest.h"

namespace navi_sched {
namespace cache {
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

} // namespace cache
} // namespace navi_sched
