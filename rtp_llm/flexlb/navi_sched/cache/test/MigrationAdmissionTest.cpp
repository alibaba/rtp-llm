// StoreR + real MemoryStore unit tests. endSession is invoked explicitly here
// to test its unit contract; real stream-closure coverage is in MigrationTest.
#include <chrono>
#include <thread>

#include "unittest/unittest.h"
#include "autil/TimeUtility.h"
#include "common/Prefix.h"
#include "resource/StoreR.h"

namespace navi_sched { namespace cache {
namespace {
constexpr size_t MIB = 1024 * 1024;

void setupAdmissionStore(StoreR &store, size_t chunks = 2, size_t bytes = 8 * MIB) {
    store._containerBytes = 64 * MIB + 4096;
    store._executionReserveBytes = 4096;
    store._store = std::make_unique<MemoryStore>(64 * MIB);
    store._migrationReceiveChunks = chunks;
    store._migrationReceiveBytes = bytes;
    store._instanceId = sha256("admission-unit-store");
}

std::shared_ptr<OperationData> admittedChunk(const std::string &name, size_t bytes = 4096,
                                             bool file = false,
                                             const std::string &generation = "admission-generation",
                                             const std::string &parent = "admission-root") {
    auto request = std::make_shared<OperationData>();
    request->version = 4;
    request->sourceVersion = file ? 3 : 2;
    request->remainingTtlUs = 60000000;
    request->nodeId = "admission-source";
    request->generation = generation;
    if (file) {
        request->parentHash = sha256(parent);
        request->filePath = "state/" + name;
        request->groupGeneration = generation;
        request->keyHash = fileKeyHash(request->parentHash, request->filePath);
    } else {
        request->keyHash = sha256(name);
    }
    request->bytes = std::string(bytes, 'a');
    auto &chunk = request->chunk;
    chunk.keyHash = request->keyHash;
    chunk.generation = generation;
    chunk.attemptId = "admission-attempt";
    chunk.length = bytes;
    chunk.previousHash = prefixRoot(chunk.keyHash, generation);
    chunk.contentHash = sha256(request->bytes);
    chunk.chainHash = chunk.calculateHash();
    request->recordId = chunk.chainHash;
    request->action = Action::PUT;
    return request;
}

std::shared_ptr<OperationData> admissionOperation(const OperationData &base, Action action) {
    auto request = OperationData::decode(base.encode());
    request->action = action;
    if (action != Action::PUT) { request->bytes.clear(); }
    return request;
}

void expectNoPublishedChunk(StoreR &store, const OperationData &base) {
    const auto get = store.execute(*admissionOperation(base, Action::GET));
    ASSERT_TRUE(get);
    EXPECT_EQ(static_cast<uint32_t>(StoreResult::MISS), get->status);
    EXPECT_TRUE(get->bytes.empty());
    const auto list = store.execute(*admissionOperation(base, Action::LIST));
    ASSERT_TRUE(list);
    EXPECT_TRUE(list->chunks.empty());
}
} // namespace

TEST(MigrationAdmissionTest, GlobalChunkLimitSpansSessionsAndDoesNotThrottleOrdinaryClients) {
    StoreR store;
    setupAdmissionStore(store);
    const auto first = admittedChunk("count-first");
    const auto second = admittedChunk("count-second");
    const auto third = admittedChunk("count-third");
    const auto one = admissionOperation(*first, Action::RESERVE);
    const auto two = admissionOperation(*second, Action::RESERVE);
    const auto three = admissionOperation(*third, Action::RESERVE);
    ASSERT_EQ(0, store.execute(*one, 11)->status);
    ASSERT_EQ(0, store.execute(*two, 22)->status);
    EXPECT_EQ(2, store._migrationAdmissions.size());
    EXPECT_EQ(8192, store._migrationAdmittedBytes);
    EXPECT_EQ(2, store._store->pendingReservations());
    // Retrying an identical reservation cannot consume a second global slot.
    EXPECT_EQ(0, store.execute(*one, 11)->status);
    EXPECT_EQ(2, store._migrationAdmissions.size());
    EXPECT_EQ(8192, store._migrationAdmittedBytes);
    EXPECT_EQ(static_cast<uint32_t>(StoreResult::FULL), store.execute(*three, 33)->status);
    EXPECT_EQ(2, store._store->pendingReservations());

    auto ordinary = admittedChunk("ordinary-client", 4096, true);
    ordinary->version = 3;
    const auto normalReserve = admissionOperation(*ordinary, Action::RESERVE);
    EXPECT_EQ(0, store.execute(*normalReserve, 44)->status);
    EXPECT_EQ(2, store._migrationAdmissions.size());
    EXPECT_EQ(8192, store._migrationAdmittedBytes);
    EXPECT_EQ(3, store._store->pendingReservations());

    store.endSession(11, nullptr);
    EXPECT_EQ(1, store._migrationAdmissions.size());
    EXPECT_EQ(4096, store._migrationAdmittedBytes);
    EXPECT_EQ(2, store._store->pendingReservations());
    EXPECT_EQ(0, store.execute(*three, 33)->status);
    EXPECT_EQ(2, store._migrationAdmissions.size());
    EXPECT_EQ(8192, store._migrationAdmittedBytes);
    for (const auto session : {22, 33, 44}) { store.endSession(session, nullptr); }
    EXPECT_TRUE(store._migrationAdmissions.empty());
    EXPECT_EQ(0, store._migrationAdmittedBytes);
    EXPECT_EQ(0, store._store->pendingReservations());
}

TEST(MigrationAdmissionTest, DirectGetCannotExposeACompleteButUncommittedPayload) {
    StoreR store;
    setupAdmissionStore(store);
    const auto request = admittedChunk("not-published");
    const auto now = autil::TimeUtility::monotonicTimeUs();
    StoredChunk descriptor;
    descriptor.wireVersion = 2;
    descriptor.chunk = request->chunk;
    descriptor.expiresAtUs = now + 60000000;
    const auto id = "chunk:" + request->keyHash + ":" + request->chunk.chainHash;
    ASSERT_EQ(StoreResult::OK, store._store->put(id, request->bytes, request->chunk.contentHash,
        descriptor.expiresAtUs, false, "", now, request->generation, "", "", 0, 0, &descriptor));
    const auto hidden = store.execute(*admissionOperation(*request, Action::GET));
    ASSERT_TRUE(hidden);
    EXPECT_EQ(static_cast<uint32_t>(StoreResult::MISS), hidden->status);
    EXPECT_TRUE(hidden->bytes.empty());
    // Unit-level publication marker: only the post-catalog commit makes this
    // same immutable, hash-checked payload visible to the direct GET path.
    ASSERT_TRUE(store._store->markChunkCommitted(id, request->chunk.chainHash));
    const auto visible = store.execute(*admissionOperation(*request, Action::GET));
    ASSERT_TRUE(visible);
    EXPECT_EQ(0, visible->status);
    EXPECT_EQ(request->bytes, visible->bytes);
}

TEST(MigrationAdmissionTest, GlobalByteLimitRejectsBeforeChunkLimitAndReleasesPerSession) {
    StoreR store;
    setupAdmissionStore(store, 8, 8 * MIB);
    const auto first = admittedChunk("bytes-first", 4 * MIB);
    const auto second = admittedChunk("bytes-second", 4 * MIB);
    const auto third = admittedChunk("bytes-third", 4 * MIB);
    ASSERT_EQ(0, store.execute(*admissionOperation(*first, Action::RESERVE), 101)->status);
    ASSERT_EQ(0, store.execute(*admissionOperation(*second, Action::RESERVE), 102)->status);
    EXPECT_EQ(2, store._migrationAdmissions.size());
    EXPECT_EQ(8 * MIB, store._migrationAdmittedBytes);
    EXPECT_EQ(static_cast<uint32_t>(StoreResult::FULL),
              store.execute(*admissionOperation(*third, Action::RESERVE), 103)->status);
    EXPECT_EQ(2, store._store->pendingReservations());
    store.endSession(101, nullptr);
    EXPECT_EQ(4 * MIB, store._migrationAdmittedBytes);
    EXPECT_EQ(0, store.execute(*admissionOperation(*third, Action::RESERVE), 103)->status);
    EXPECT_EQ(8 * MIB, store._migrationAdmittedBytes);
    store.endSession(102, nullptr);
    store.endSession(103, nullptr);
    EXPECT_EQ(0, store._migrationAdmittedBytes);
    EXPECT_EQ(0, store._store->pendingReservations());
}

TEST(MigrationAdmissionTest, CorruptPutNeverPublishesAndReleasesAdmissionBeforeSessionCleanup) {
    StoreR store;
    setupAdmissionStore(store, 1);
    const auto bad = admittedChunk("corrupt-migration");
    ASSERT_EQ(0, store.execute(*admissionOperation(*bad, Action::RESERVE), 71)->status);
    ASSERT_EQ(1, store._migrationAdmissions.size());
    auto corrupt = admissionOperation(*bad, Action::PUT);
    corrupt->bytes[0] ^= 1;
    EXPECT_EQ(static_cast<uint32_t>(StoreResult::CORRUPT), store.execute(*corrupt, 71)->status);
    EXPECT_TRUE(store._migrationAdmissions.empty());
    EXPECT_EQ(0, store._migrationAdmittedBytes);
    ASSERT_NO_FATAL_FAILURE(expectNoPublishedChunk(store, *bad));
    const auto next = admittedChunk("after-corrupt");
    ASSERT_EQ(0, store.execute(*admissionOperation(*next, Action::RESERVE), 72)->status);
    store.endSession(71, nullptr);
    store.endSession(72, nullptr);
    EXPECT_EQ(0, store._store->pendingReservations());
    EXPECT_EQ(0, store._store->usedBytes());
    EXPECT_TRUE(store._migrationAdmissions.empty());
}

TEST(MigrationAdmissionTest, MigrationPutWithoutOwnedAdmissionCannotCreateData) {
    StoreR store;
    setupAdmissionStore(store);
    const auto data = admittedChunk("without-reservation");
    EXPECT_EQ(static_cast<uint32_t>(StoreResult::FULL), store.execute(*data, 81)->status);
    ASSERT_NO_FATAL_FAILURE(expectNoPublishedChunk(store, *data));
    ASSERT_EQ(0, store.execute(*admissionOperation(*data, Action::RESERVE), 81)->status);
    // A different session cannot consume the first writer's admission.
    EXPECT_EQ(static_cast<uint32_t>(StoreResult::FULL), store.execute(*data, 82)->status);
    EXPECT_EQ(1, store._migrationAdmissions.size());
    EXPECT_EQ(4096, store._migrationAdmittedBytes);
    store.endSession(81, nullptr);
    EXPECT_TRUE(store._migrationAdmissions.empty());
    EXPECT_EQ(0, store._store->pendingReservations());
}

TEST(MigrationAdmissionTest, GenerationDeleteClearsOnlyMatchingAdmissionsAndLeases) {
    StoreR store;
    setupAdmissionStore(store);
    const auto first = admittedChunk("same-key", 4096, false, "old-generation");
    const auto second = admittedChunk("same-key", 4096, false, "other-generation");
    ASSERT_EQ(0, store.execute(*admissionOperation(*first, Action::RESERVE), 91)->status);
    ASSERT_EQ(0, store.execute(*admissionOperation(*second, Action::RESERVE), 92)->status);
    auto erase = admissionOperation(*first, Action::DELETE_GENERATION);
    erase->version = 2;
    EXPECT_EQ(0, store.execute(*erase)->status);
    EXPECT_EQ(1, store._migrationAdmissions.size());
    EXPECT_EQ(4096, store._migrationAdmittedBytes);
    EXPECT_EQ(1, store._store->pendingReservations());
    EXPECT_EQ(static_cast<uint32_t>(StoreResult::MISS),
              store.execute(*admissionOperation(*first, Action::RESERVE), 93)->status);
    const auto third = admittedChunk("after-generation-delete");
    EXPECT_EQ(0, store.execute(*admissionOperation(*third, Action::RESERVE), 93)->status);
    store.endSession(92, nullptr);
    store.endSession(93, nullptr);
    EXPECT_TRUE(store._migrationAdmissions.empty());
    EXPECT_EQ(0, store._migrationAdmittedBytes);
    EXPECT_EQ(0, store._store->pendingReservations());
}

TEST(MigrationAdmissionTest, ParentDeleteClearsAllMatchingFilesButKeepsOtherRoots) {
    StoreR store;
    setupAdmissionStore(store, 4);
    const auto first = admittedChunk("first-file", 4096, true);
    const auto second = admittedChunk("second-file", 4096, true);
    const auto other = admittedChunk("other-root-file", 4096, true, "admission-generation", "other-root");
    ASSERT_EQ(0, store.execute(*admissionOperation(*first, Action::RESERVE), 201)->status);
    ASSERT_EQ(0, store.execute(*admissionOperation(*second, Action::RESERVE), 202)->status);
    ASSERT_EQ(0, store.execute(*admissionOperation(*other, Action::RESERVE), 203)->status);
    auto erase = admissionOperation(*first, Action::DELETE_FILES);
    erase->version = 3;
    erase->keyHash = erase->parentHash;
    erase->filePath.clear();
    erase->recordId.clear();
    EXPECT_EQ(0, store.execute(*erase)->status);
    ASSERT_EQ(1, store._migrationAdmissions.size());
    EXPECT_EQ(other->parentHash, store._migrationAdmissions.begin()->second.parentHash);
    EXPECT_EQ(4096, store._migrationAdmittedBytes);
    EXPECT_EQ(1, store._store->pendingReservations());
    EXPECT_EQ(static_cast<uint32_t>(StoreResult::MISS),
              store.execute(*admissionOperation(*second, Action::RESERVE), 204)->status);
    store.endSession(203, nullptr);
    EXPECT_TRUE(store._migrationAdmissions.empty());
    EXPECT_EQ(0, store._migrationAdmittedBytes);
    EXPECT_EQ(0, store._store->pendingReservations());
}

TEST(MigrationAdmissionTest, MaintainExpiresBothAdmissionAndItsRealQuotaLease) {
    StoreR store;
    setupAdmissionStore(store, 1);
    const auto first = admittedChunk("expired-admission");
    auto shortLease = admissionOperation(*first, Action::RESERVE);
    shortLease->remainingTtlUs = 2000;
    ASSERT_EQ(0, store.execute(*shortLease, 301)->status);
    ASSERT_EQ(1, store._migrationAdmissions.size());
    EXPECT_EQ(4096, store._migrationAdmittedBytes);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    store.maintain();
    EXPECT_TRUE(store._migrationAdmissions.empty());
    EXPECT_EQ(0, store._migrationAdmittedBytes);
    EXPECT_EQ(0, store._store->pendingReservations());
    const auto next = admittedChunk("after-expiration");
    EXPECT_EQ(0, store.execute(*admissionOperation(*next, Action::RESERVE), 302)->status);
    EXPECT_EQ(1, store._migrationAdmissions.size());
    store.endSession(302, nullptr);
    EXPECT_EQ(0, store._migrationAdmittedBytes);
}
}} // namespace navi_sched::cache
