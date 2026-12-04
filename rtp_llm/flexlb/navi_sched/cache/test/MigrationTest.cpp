#include <algorithm>
#include <chrono>
#include <memory>
#include <sstream>
#include <thread>

#include "unittest/unittest.h"
#include "autil/EnvUtil.h"
#include "autil/TimeUtility.h"
#include "common/Prefix.h"
#include "graph/Runtime.h"
#include "kmonitor/client/KMonitorFactory.h"
#include "kmonitor/client/core/MetricsConfig.h"
#include "storage/MemoryStore.h"

namespace navi_sched { namespace cache {
namespace {
constexpr const char *SERVER_BIZ = "cache_migration_integration";
constexpr size_t RESERVE_BYTES = 4096;

std::string localSubscriptions(const std::vector<Node> &nodes) {
    std::ostringstream out;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (i) { out << ','; }
        out << R"({"biz_name":")" << nodes[i].biz
            << R"(","part_count":1,"part_id":0,"version":0,"weight":100,"ip":")" << nodes[i].host
            << R"(","grpc_port":)" << nodes[i].port << R"(,"support_heartbeat":true})";
    }
    return out.str();
}

std::string serverConfig(size_t budget, const std::vector<Node> &peers) {
    std::ostringstream out;
    out << R"({"version":0,"config_path":".","engine_config":{"disable_perf":true,"disable_symbol_table":true,"builtin_task_queue":{"thread_num":4,"queue_size":8192,"processing_size":8192}},"biz_config":{")"
        << SERVER_BIZ
        << R"(":{"part_count":1,"part_ids":[0],"kernel_list":["navi_sched.cache.stream_k"],"resource_list":["navi_sched.cache.store_r"],"resource_config":[{"name":"navi_sched.cache.store_r","config":{"container_bytes":)"
        << budget + RESERVE_BYTES
        << R"(,"execution_reserve_bytes":4096,"ttl_us":300000000}}]}},"resource_config":[{"name":"navi.buildin.gig_client","config":{"init_config":{"subscribe_config":{"local":[)"
        << localSubscriptions(peers) << R"(]}}}}]})";
    return out.str();
}

const std::string CLIENT_CONFIG = R"({"version":0,"config_path":".",
 "engine_config":{"disable_perf":true,"disable_symbol_table":true,
 "builtin_task_queue":{"thread_num":4,"queue_size":1024,"processing_size":1024}},
 "biz_config":{"navi_sched.cache.client":{"part_count":1,"part_ids":[0],
 "kernel_list":["navi_sched.cache.channel_manager_k","navi_sched.cache.channel_dispatch_k",
 "navi_sched.cache.channel_source_k","navi_sched.cache.channel_sink_k"]}},
 "resource_config":[{"name":"navi.buildin.gig_client","config":{"init_config":{"subscribe_config":{"local":[]}}}}]})";

std::shared_ptr<OperationData> chunkRequest(const std::string &name, const std::string &bytes,
                                            bool file = false) {
    auto op = std::make_shared<OperationData>();
    op->version = file ? 3 : 2;
    op->action = Action::PUT;
    op->generation = "generation-" + name;
    if (file) {
        op->parentHash = sha256("root-" + name);
        op->filePath = "state/latents";
        op->groupGeneration = op->generation;
        op->keyHash = fileKeyHash(op->parentHash, op->filePath);
    } else {
        op->keyHash = sha256("key-" + name);
    }
    auto &chunk = op->chunk;
    chunk.keyHash = op->keyHash;
    chunk.generation = op->generation;
    chunk.attemptId = "writer-" + name;
    chunk.index = 0;
    chunk.offset = 0;
    chunk.length = bytes.size();
    chunk.previousHash = prefixRoot(chunk.keyHash, chunk.generation);
    chunk.contentHash = sha256(bytes);
    chunk.chainHash = chunk.calculateHash();
    op->recordId = chunk.chainHash;
    op->bytes = bytes;
    return op;
}

std::shared_ptr<OperationData> operation(const OperationData &base, Action action,
                                        bool migration = false) {
    // Navi Data deliberately has no public copy implementation. Clone through
    // the real wire codec instead of instantiating its undefined copy ctor.
    auto op = OperationData::decode(base.encode());
    op->action = action;
    if (action != Action::PUT) { op->bytes.clear(); }
    if (migration) {
        op->sourceVersion = base.version;
        op->version = 4;
        op->remainingTtlUs = 60000000;
        op->nodeId = "integration-source-node";
    }
    return op;
}
} // namespace

class MigrationTest : public TESTBASE {
public:
    void setUp() override {
        kmonitor::KMonitorFactory::Shutdown();
        kmonitor::MetricsConfig config;
        config.set_tenant_name("default");
        config.set_service_name("migration_integration");
        config.set_sink_address("127.0.0.1:4141");
        config.set_manually_mode(true);
        config.set_inited(true);
        ASSERT_TRUE(kmonitor::KMonitorFactory::Init(config));
        kmonitor::KMonitorFactory::Start();
        _enabled = std::make_unique<autil::EnvGuard>("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
        _service = std::make_unique<autil::EnvGuard>("NAVI_SCHED_CACHE_KMON_SERVICE", "migration_integration");
    }
    void tearDown() override {
        for (auto it = _runtimes.rbegin(); it != _runtimes.rend(); ++it) { (*it)->stop(); }
        _runtimes.clear();
        _service.reset();
        _enabled.reset();
        kmonitor::KMonitorFactory::Shutdown();
    }
protected:
    Runtime &server(const std::string &name, size_t budget, const std::vector<Node> &peers = {},
                    bool migration = false) {
        auto runtime = std::make_unique<Runtime>();
        MigrationOptions options;
        options.enabled = migration;
        options.rpcTimeoutMs = 1000;
        runtime->configureMigration(options);
        runtime->start(name, SERVER_BIZ, serverConfig(budget, peers), 0);
        _runtimes.push_back(std::move(runtime));
        return *_runtimes.back();
    }
    Runtime &client(const std::string &name) {
        auto runtime = std::make_unique<Runtime>();
        runtime->start(name, "navi_sched.cache.client", CLIENT_CONFIG, 0);
        _runtimes.push_back(std::move(runtime));
        return *_runtimes.back();
    }
    static Node endpoint(Runtime &runtime) { return Node{"127.0.0.1", runtime.port(), SERVER_BIZ}; }
    static std::shared_ptr<OperationData> call(Runtime &client, const Node &node,
                                              const std::shared_ptr<OperationData> &request) {
        const auto replies = client.call({node}, {request}, 5000);
        return replies.size() == 1 ? replies[0] : nullptr;
    }
    static void write(Runtime &client, const Node &node, const OperationData &chunk) {
        auto reserved = call(client, node, operation(chunk, Action::RESERVE));
        ASSERT_TRUE(reserved);
        ASSERT_EQ(static_cast<uint32_t>(StoreResult::OK), reserved->status);
        auto ack = call(client, node, operation(chunk, Action::PUT));
        ASSERT_TRUE(ack);
        ASSERT_EQ(static_cast<uint32_t>(StoreResult::OK), ack->status);
    }
    static int64_t capacity(Runtime &client, const Node &node) {
        auto request = std::make_shared<OperationData>();
        // CAPACITY is consumed as an unsolicited channel-control event. LIST
        // returns an ordinary matched reply carrying fresh availableBytes.
        request->action = Action::LIST;
        request->keyHash = sha256("migration-capacity-probe");
        const auto reply = call(client, node, request);
        return reply ? reply->availableBytes : -1;
    }
    static void readAndVerify(Runtime &client, const Node &node, const OperationData &chunk) {
        const auto reply = call(client, node, operation(chunk, Action::GET));
        ASSERT_TRUE(reply);
        ASSERT_EQ(static_cast<uint32_t>(StoreResult::OK), reply->status);
        EXPECT_EQ(chunk.bytes, reply->bytes);
        EXPECT_EQ(chunk.chunk.contentHash, sha256(reply->bytes));
        EXPECT_EQ(chunk.chunk.chainHash, reply->chunk.calculateHash());
        const auto listed = call(client, node, operation(chunk, Action::LIST));
        ASSERT_TRUE(listed);
        ASSERT_EQ(static_cast<uint32_t>(StoreResult::OK), listed->status);
        ASSERT_EQ(1, listed->chunks.size());
        EXPECT_EQ(chunk.chunk.chainHash, listed->chunks[0].chainHash);
    }
    static void missing(Runtime &client, const Node &node, const OperationData &chunk) {
        const auto reply = call(client, node, operation(chunk, Action::GET));
        ASSERT_TRUE(reply);
        EXPECT_EQ(static_cast<uint32_t>(StoreResult::MISS), reply->status);
        const auto listed = call(client, node, operation(chunk, Action::LIST));
        ASSERT_TRUE(listed);
        EXPECT_TRUE(listed->chunks.empty());
    }
    std::vector<std::unique_ptr<Runtime>> _runtimes;
    std::unique_ptr<autil::EnvGuard> _enabled, _service;
};

TEST_F(MigrationTest, ExistingLargeReplicaIsSkippedAndNewFileReplicaSurvivesSourceStop) {
    auto &large = server("migration_large", 2 * 1024 * 1024);
    auto &small = server("migration_small", 128 * 1024);
    auto &writer = client("migration_writer");
    auto data = chunkRequest("file-copy", std::string(4096, 'v'), true);
    ASSERT_NO_FATAL_FAILURE(write(writer, endpoint(large), *data));
    const auto largeBefore = capacity(writer, endpoint(large));
    ASSERT_GT(largeBefore, 128 * 1024);
    auto &source = server("migration_source", 1024 * 1024,
                          {endpoint(large), endpoint(small)}, true);
    ASSERT_EQ(2, source.waitNodes(SERVER_BIZ, 5000).size());
    ASSERT_NO_FATAL_FAILURE(write(writer, endpoint(source), *data));
    const auto stats = source.drain();
    EXPECT_EQ(1, stats.at("finished"));
    EXPECT_EQ(1, stats.at("complete"));
    EXPECT_EQ(1, stats.at("migrated_chunks"));
    EXPECT_EQ(4096, stats.at("migrated_bytes"));
    EXPECT_GE(stats.at("already_present_attempts"), 1);
    EXPECT_EQ(largeBefore, capacity(writer, endpoint(large)));
    // Charge equality alone cannot count idempotent PUT RPCs. The explicit
    // already-present branch and one new migration ACK prove this selection.
    source.stop();
    auto &cold = client("migration_cold_reader");
    ASSERT_NO_FATAL_FAILURE(readAndVerify(cold, endpoint(small), *data));
    auto directory = operation(*data, Action::LIST_FILES);
    directory->keyHash = directory->parentHash;
    directory->filePath.clear();
    const auto files = call(cold, endpoint(small), directory);
    ASSERT_TRUE(files);
    ASSERT_EQ(static_cast<uint32_t>(StoreResult::OK), files->status);
    ASSERT_EQ(1, files->files.size());
    EXPECT_EQ(data->filePath, files->files[0].filePath);
    EXPECT_EQ(data->generation, files->files[0].generation);
}

TEST_F(MigrationTest, NoPeersFinishesWithoutWaitingAndDoesNotEraseSource) {
    auto &source = server("migration_no_peers", 128 * 1024, {}, true);
    auto &writer = client("migration_no_peers_writer");
    const auto data = chunkRequest("no-peers", std::string(4096, 'p'));
    ASSERT_NO_FATAL_FAILURE(write(writer, endpoint(source), *data));
    const auto begin = autil::TimeUtility::monotonicTimeUs();
    const auto stats = source.drain();
    EXPECT_LT(autil::TimeUtility::monotonicTimeUs() - begin, 3000000);
    EXPECT_EQ(1, stats.at("finished"));
    EXPECT_EQ(1, stats.at("no_peers"));
    EXPECT_EQ(0, stats.at("migrated_chunks"));
    ASSERT_NO_FATAL_FAILURE(readAndVerify(writer, endpoint(source), *data));
    EXPECT_EQ(stats, source.drain());
}

TEST_F(MigrationTest, FullDestinationDoesNotPreventCopyToAvailableDestination) {
    auto &full = server("migration_full", 4096);
    auto &fit = server("migration_fit", 128 * 1024);
    auto &writer = client("migration_capacity_writer");
    const auto data = chunkRequest("capacity-fit", std::string(4096, 'c'));
    const auto rejected = call(writer, endpoint(full), operation(*data, Action::RESERVE, true));
    ASSERT_TRUE(rejected);
    ASSERT_EQ(static_cast<uint32_t>(StoreResult::FULL), rejected->status);
    auto &source = server("migration_capacity_source", 128 * 1024,
                          {endpoint(full), endpoint(fit)}, true);
    ASSERT_EQ(2, source.waitNodes(SERVER_BIZ, 5000).size());
    ASSERT_NO_FATAL_FAILURE(write(writer, endpoint(source), *data));
    const auto stats = source.drain();
    EXPECT_EQ(1, stats.at("migrated_chunks"));
    source.stop();
    ASSERT_NO_FATAL_FAILURE(readAndVerify(writer, endpoint(fit), *data));
    ASSERT_NO_FATAL_FAILURE(missing(writer, endpoint(full), *data));
    // Candidate order is capacity-based, so this does not pretend the full
    // candidate must be attempted before the healthy candidate.
}

TEST_F(MigrationTest, AllDestinationsFullMaySkipButNeverInventsAnAckOrDeletesSource) {
    auto &fullA = server("migration_all_full_a", 2048);
    auto &fullB = server("migration_all_full_b", 4096);
    auto &source = server("migration_all_full_source", 128 * 1024,
                          {endpoint(fullA), endpoint(fullB)}, true);
    ASSERT_EQ(2, source.waitNodes(SERVER_BIZ, 5000).size());
    auto &writer = client("migration_all_full_writer");
    const auto data = chunkRequest("all-full", std::string(4096, 'f'));
    ASSERT_NO_FATAL_FAILURE(write(writer, endpoint(source), *data));
    const auto stats = source.drain();
    EXPECT_EQ(1, stats.at("finished"));
    EXPECT_EQ(0, stats.at("migrated_chunks"));
    EXPECT_GE(stats.at("skip_attempts"), 1);
    ASSERT_NO_FATAL_FAILURE(readAndVerify(writer, endpoint(source), *data));
    ASSERT_NO_FATAL_FAILURE(missing(writer, endpoint(fullA), *data));
    ASSERT_NO_FATAL_FAILURE(missing(writer, endpoint(fullB), *data));
}

TEST_F(MigrationTest, HasChunkIsMetadataOnlyAndCorruptMigrationPutNeverPublishes) {
    auto &target = server("migration_protocol_target", 128 * 1024);
    auto &writer = client("migration_protocol_writer");
    const auto good = chunkRequest("probe", std::string(4096, 'h'));
    ASSERT_NO_FATAL_FAILURE(write(writer, endpoint(target), *good));
    const auto probe = call(writer, endpoint(target), operation(*good, Action::HAS_CHUNK, true));
    ASSERT_TRUE(probe);
    ASSERT_EQ(static_cast<uint32_t>(StoreResult::OK), probe->status);
    EXPECT_TRUE(probe->bytes.empty());
    EXPECT_TRUE(probe->chunks.empty());
    EXPECT_EQ(good->chunk.chainHash, probe->chunk.chainHash);
    EXPECT_FALSE(probe->nodeId.empty());
    const auto bad = chunkRequest("corrupt", std::string(4096, 'x'));
    auto reserve = call(writer, endpoint(target), operation(*bad, Action::RESERVE, true));
    ASSERT_TRUE(reserve);
    ASSERT_EQ(static_cast<uint32_t>(StoreResult::OK), reserve->status);
    auto corrupt = operation(*bad, Action::PUT, true);
    corrupt->bytes[0] ^= 1;
    const auto rejected = call(writer, endpoint(target), corrupt);
    ASSERT_TRUE(rejected);
    EXPECT_EQ(static_cast<uint32_t>(StoreResult::CORRUPT), rejected->status);
    ASSERT_NO_FATAL_FAILURE(missing(writer, endpoint(target), *bad));
}

TEST_F(MigrationTest, PendingMigrationQuotaIsFreedByRealStreamClosure) {
    auto &target = server("migration_quota_target", 128 * 1024);
    auto &observer = client("migration_quota_observer");
    auto &writer = client("migration_quota_writer");
    const auto before = capacity(observer, endpoint(target));
    ASSERT_GT(before, 0);
    const auto data = chunkRequest("quota-close", std::string(4096, 'q'));
    const auto reserved = call(writer, endpoint(target), operation(*data, Action::RESERVE, true));
    ASSERT_TRUE(reserved);
    ASSERT_EQ(static_cast<uint32_t>(StoreResult::OK), reserved->status);
    ASSERT_LT(capacity(observer, endpoint(target)), before);
    writer.stop(); // Real graph/Kernel destruction owns releaseSession.
    int64_t after = -1;
    const auto deadline = autil::TimeUtility::monotonicTimeUs() + 3000000;
    do {
        after = capacity(observer, endpoint(target));
        if (after == before) { break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (autil::TimeUtility::monotonicTimeUs() < deadline);
    EXPECT_EQ(before, after);
    ASSERT_NO_FATAL_FAILURE(missing(observer, endpoint(target), *data));
}

TEST_F(MigrationTest, DeleteAfterCompletedDrainWaitsForAllRegisteredMigrationHops) {
    // A finished migration is still a live recipient barrier until Runtime
    // stop. Build the topology first, then migrate in order without timing or
    // scheduler races: A -> B -> C.
    auto &third = server("migration_delete_c", 128 * 1024);
    auto &second = server("migration_delete_b", 128 * 1024, {endpoint(third)}, true);
    auto &first = server("migration_delete_a", 128 * 1024, {endpoint(second)}, true);
    ASSERT_EQ(1, first.waitNodes(SERVER_BIZ, 5000).size());
    ASSERT_EQ(1, second.waitNodes(SERVER_BIZ, 5000).size());
    auto &writer = client("migration_delete_writer");
    const auto data = chunkRequest("delete-three-hops", std::string(4096, 'd'), true);
    ASSERT_NO_FATAL_FAILURE(write(writer, endpoint(first), *data));

    const auto firstMigration = first.drain();
    ASSERT_EQ(1, firstMigration.at("finished"));
    ASSERT_EQ(1, firstMigration.at("migrated_chunks"));
    ASSERT_NO_FATAL_FAILURE(readAndVerify(writer, endpoint(second), *data));
    const auto secondMigration = second.drain();
    ASSERT_EQ(1, secondMigration.at("finished"));
    ASSERT_EQ(1, secondMigration.at("migrated_chunks"));
    ASSERT_NO_FATAL_FAILURE(readAndVerify(writer, endpoint(third), *data));

    // Both sources remain open but draining. They must not accept fresh quota
    // merely because their initial data migration is finished.
    const auto another = chunkRequest("delete-three-hops-new", std::string(4096, 'n'), true);
    for (const auto &node : {endpoint(first), endpoint(second)}) {
        const auto rejected = call(writer, node, operation(*another, Action::RESERVE));
        ASSERT_TRUE(rejected);
        EXPECT_EQ(static_cast<uint32_t>(StoreResult::FULL), rejected->status);
    }

    auto erase = operation(*data, Action::DELETE_FILES);
    erase->keyHash = erase->parentHash;
    erase->filePath.clear();
    erase->recordId.clear();
    const auto ack = call(writer, endpoint(first), erase);
    ASSERT_TRUE(ack);
    ASSERT_EQ(static_cast<uint32_t>(StoreResult::OK), ack->status);

    // No sleep/retry follows the delete ACK: it must already include B's
    // downstream C acknowledgement, including the v4 forwarded DELETE path.
    for (const auto &node : {endpoint(third), endpoint(second), endpoint(first)}) {
        ASSERT_NO_FATAL_FAILURE(missing(writer, node, *data));
        auto directory = operation(*erase, Action::LIST_FILES);
        const auto files = call(writer, node, directory);
        ASSERT_TRUE(files);
        ASSERT_EQ(static_cast<uint32_t>(StoreResult::OK), files->status);
        EXPECT_TRUE(files->files.empty());
        directory->recordId = "check_generation";
        const auto marker = call(writer, node, directory);
        ASSERT_TRUE(marker);
        ASSERT_EQ(static_cast<uint32_t>(StoreResult::OK), marker->status);
        EXPECT_EQ(data->groupGeneration, marker->generation);
        EXPECT_EQ("deleted", marker->recordId);
    }
}
}} // namespace navi_sched::cache
