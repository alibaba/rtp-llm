#include "common/Prefix.h"
#include "unittest/unittest.h"

namespace navi_sched {
namespace cache {
namespace {
NaviSchedCacheKey makeKey() {
    NaviSchedCacheKey key;
    key.tenantId = "tenant";
    key.namespaceName = "video";
    key.key = "input";
    return key;
}
ChunkData makeChunk(const NaviSchedCacheKey &key, const std::string &bytes, const Chunk *previous = nullptr) {
    ChunkData data;
    data.bytes = bytes;
    data.chunk.keyHash = key.hash();
    data.chunk.generation = "generation";
    data.chunk.attemptId = "attempt";
    data.chunk.index = previous ? previous->index + 1 : 0;
    data.chunk.offset = previous ? previous->offset + previous->length : 0;
    data.chunk.length = bytes.size();
    data.chunk.previousHash = previous ? previous->chainHash : prefixRoot(key.hash(), "generation");
    data.chunk.contentHash = sha256(bytes);
    data.chunk.chainHash = data.chunk.calculateHash();
    return data;
}
} // namespace

TEST(PrefixTest, LongestVerifiedPrefixFromAllReplicas) {
    auto key = makeKey();
    auto a = makeChunk(key, "abc");
    auto b = makeChunk(key, "de", &a.chunk);
    auto c = makeChunk(key, "fg", &b.chunk);
    auto prefix = assemblePrefix(key, {c, a, b, a});
    EXPECT_EQ("abcdefg", prefix.bytes);
    EXPECT_EQ(3, prefix.chunkCount);
    EXPECT_EQ(c.chunk.chainHash, prefix.lastHash);
    c.bytes = "xx";
    prefix = assemblePrefix(key, {c, b, a});
    EXPECT_EQ("abcde", prefix.bytes);
    EXPECT_EQ(b.chunk.chainHash, prefix.lastHash);
    EXPECT_EQ("abc", assemblePrefix(key, {a, c}).bytes);
    EXPECT_TRUE(assemblePrefix(key, {b, c}).bytes.empty());
    key.tenantId = "other";
    EXPECT_TRUE(assemblePrefix(key, {a, b}).bytes.empty());
}

TEST(PrefixTest, CollectorVerifiesOnceAndOwnsImmutableSnapshots) {
    auto key = makeKey();
    auto first = makeChunk(key, "abc");
    auto second = makeChunk(key, "def", &first.chunk);
    PrefixCollector collector(key);
    EXPECT_FALSE(collector.add(second.chunk, "bad"));
    ASSERT_TRUE(collector.add(first.chunk, first.bytes));
    first.bytes = "changed";
    first.chunk.previousHash = sha256("changed");
    key.tenantId = "changed";
    EXPECT_EQ("abc", collector.finish().bytes);
    ASSERT_TRUE(collector.add(second.chunk, second.bytes));
    second.bytes = "changed again";
    EXPECT_EQ("abcdef", collector.finish().bytes);
    EXPECT_EQ(2, collector.finish().chunkCount);
}

TEST(PrefixTest, RejectUnlinkedAndReorderedChunks) {
    auto key = makeKey();
    auto a = makeChunk(key, "abc");
    auto b = makeChunk(key, "de", &a.chunk);
    b.chunk.previousHash = sha256("wrong");
    b.chunk.chainHash = b.chunk.calculateHash();
    EXPECT_EQ("abc", assemblePrefix(key, {a, b}).bytes);
    b = makeChunk(key, "de", &a.chunk);
    b.chunk.offset = 99;
    b.chunk.chainHash = b.chunk.calculateHash();
    EXPECT_EQ("abc", assemblePrefix(key, {a, b}).bytes);
    a.chunk.index = 1;
    a.chunk.chainHash = a.chunk.calculateHash();
    EXPECT_TRUE(assemblePrefix(key, {a}).bytes.empty());
}

TEST(PrefixTest, PreviousHashCannotBeRewrittenToSpliceBranches) {
    auto key = makeKey();
    auto first = makeChunk(key, "abc");
    auto tail = makeChunk(key, "def", &first.chunk);
    auto other = makeChunk(key, "xyz");
    tail.chunk.previousHash = other.chunk.chainHash;
    // Keep the original tail hash: changing its predecessor must invalidate it.
    EXPECT_FALSE(tail.chunk.validFor(key, tail.bytes));
    EXPECT_EQ("xyz", assemblePrefix(key, {other, tail}).bytes);
    tail = makeChunk(key, "def", &first.chunk);
    tail.chunk.length = 2;
    EXPECT_FALSE(tail.chunk.validFor(key, tail.bytes));
    tail = makeChunk(key, "def", &first.chunk);
    tail.chunk.attemptId = "different-attempt";
    EXPECT_FALSE(tail.chunk.validFor(key, tail.bytes));
    tail = makeChunk(key, "def", &first.chunk);
    tail.chunk.version = 2;
    EXPECT_FALSE(tail.chunk.validFor(key, tail.bytes));
}
} // namespace cache
} // namespace navi_sched
