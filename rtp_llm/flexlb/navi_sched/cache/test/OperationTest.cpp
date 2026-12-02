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
} // namespace cache
} // namespace navi_sched
