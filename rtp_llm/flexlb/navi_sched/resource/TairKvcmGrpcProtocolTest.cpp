#include "aios/navi_sched/scheduler/TairKvcmGrpcProtocol.h"
#include "autil/TimeUtility.h"
#include "autil/legacy/jsonizable.h"
#include "unittest/unittest.h"
#include <limits>

namespace navi_sched {
namespace proto = kv_cache_manager::proto::meta;
class TairKvcmGrpcProtocolTest : public TESTBASE {};
namespace {
TairKvcmQueryInput input()
{
    TairKvcmQueryInput result;
    auto config = std::make_shared<NaviSchedTairKvcmConfig>();
    config->instanceId = "registered_native_instance";
    result.policy = config;
    result.traceId = "grpc-contract-test";
    result.objects = {{std::numeric_limits<int64_t>::min(), "full_pp0"},
                      {-1, "mamba_pp0"}, {19, "mamba_pp1"}};
    return result;
}
proto::GetCacheLocationsByBackendResponse response()
{
    proto::GetCacheLocationsByBackendResponse result;
    result.mutable_header()->mutable_status()->set_code(proto::OK);
    for (const auto &object : input().objects) {
        auto location = result.add_key_locations()->add_locations();
        location->set_type(proto::ST_TAIRMEMPOOL);
        auto spec = location->add_location_specs();
        spec->set_name(object.locationSpecName);
        spec->set_uri("pace://isolated/key");
    }
    return result;
}
}

TEST_F(TairKvcmGrpcProtocolTest, leaderDiscoveryOmitsInstanceIdAndUsesRpcPort)
{
    proto::GetClusterInfoRequest request;
    ASSERT_TRUE(request.ParseFromString(makeTairKvcmGrpcLeaderRequest("trace")));
    EXPECT_EQ("trace", request.trace_id());
    EXPECT_TRUE(request.instance_id().empty());
    proto::GetClusterInfoResponse reply;
    reply.mutable_header()->mutable_status()->set_code(proto::OK);
    auto leader = reply.mutable_leader_endpoint();
    leader->set_host("127.0.0.2");
    leader->set_meta_rpc_port(6381);
    leader->set_meta_http_port(6382);
    TairKvcmGrpcEndpoint endpoint;
    ASSERT_TRUE(readTairKvcmGrpcLeader(reply.SerializeAsString(), endpoint));
    EXPECT_EQ("127.0.0.2:6381", endpoint.target());
    leader->set_meta_rpc_port(0);
    EXPECT_FALSE(readTairKvcmGrpcLeader(reply.SerializeAsString(), endpoint));
    EXPECT_FALSE(endpoint.valid());
    leader->set_meta_rpc_port(6381);
    reply.mutable_header()->mutable_status()->set_code(proto::INTERNAL_ERROR);
    EXPECT_FALSE(readTairKvcmGrpcLeader(reply.SerializeAsString(), endpoint));
}

TEST_F(TairKvcmGrpcProtocolTest, exactV6dRemoteOnlyQueryWithSignedKeysAndMasks)
{
    const auto query = input();
    std::string payload;
    ASSERT_TRUE(makeTairKvcmGrpcQueryRequest(query, payload, 4096));
    proto::GetCacheLocationsByBackendRequest request;
    ASSERT_TRUE(request.ParseFromString(payload));
    EXPECT_EQ(query.traceId, request.trace_id());
    EXPECT_EQ(query.policy->instanceId, request.instance_id());
    EXPECT_EQ(proto::QT_BATCH_GET, request.query_type());
    ASSERT_EQ(3, request.block_keys_size());
    EXPECT_EQ(std::numeric_limits<int64_t>::min(), request.block_keys(0));
    EXPECT_EQ(-1, request.block_keys(1));
    ASSERT_EQ(3, request.location_spec_names_size());
    ASSERT_EQ(3, request.block_mask().bool_masks().values_size());
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(query.objects[i].locationSpecName, request.location_spec_names(i));
        EXPECT_FALSE(request.block_mask().bool_masks().values(i));
    }
    ASSERT_EQ(2, request.backend_selectors_size());
    EXPECT_EQ(proto::ST_TAIRMEMPOOL, request.backend_selectors(0).backend_type());
    EXPECT_EQ(proto::ST_NFS, request.backend_selectors(1).backend_type());
    for (const auto &selector : request.backend_selectors())
        EXPECT_EQ(proto::LSS_WEIGHTED_RANDOM, selector.strategy());
    EXPECT_TRUE(request.token_ids().empty());
    EXPECT_EQ(0, request.sw_size());
}

TEST_F(TairKvcmGrpcProtocolTest, malformedOrOversizedRequestIsNotSerialized)
{
    auto query = input();
    std::string payload;
    EXPECT_FALSE(makeTairKvcmGrpcQueryRequest(query, payload, 1));
    EXPECT_TRUE(payload.empty());
    query.objects[1].locationSpecName.clear();
    EXPECT_FALSE(makeTairKvcmGrpcQueryRequest(query, payload, 4096));
    query.policy.reset();
    EXPECT_FALSE(makeTairKvcmGrpcQueryRequest(query, payload, 4096));
}

TEST_F(TairKvcmGrpcProtocolTest, onlyExactRemoteSpecWithNonemptyUriCounts)
{
    auto reply = response();
    reply.mutable_key_locations(0)->mutable_locations(0)->set_type(proto::ST_EVENT_REPORT_L2);
    reply.mutable_key_locations(1)->mutable_locations(0)->mutable_location_specs(0)->set_uri("");
    auto parsed = readTairKvcmGrpcQueryResponse(input(), reply.SerializeAsString());
    EXPECT_EQ(TairKvcmQueryStatus::OK, parsed.status);
    EXPECT_EQ((std::vector<uint8_t>{0, 0, 1}), parsed.remoteHits);
    reply.mutable_key_locations(2)->mutable_locations(0)->mutable_location_specs(0)->set_name("other_spec");
    parsed = readTairKvcmGrpcQueryResponse(input(), reply.SerializeAsString());
    EXPECT_EQ((std::vector<uint8_t>{0, 0, 0}), parsed.remoteHits);
}

TEST_F(TairKvcmGrpcProtocolTest, malformedOrBusinessErrorCannotPublishPartialHits)
{
    auto reply = response();
    reply.mutable_key_locations()->RemoveLast();
    auto parsed = readTairKvcmGrpcQueryResponse(input(), reply.SerializeAsString());
    EXPECT_EQ(TairKvcmQueryStatus::INVALID_RESPONSE, parsed.status);
    EXPECT_EQ((std::vector<uint8_t>{0, 0, 0}), parsed.remoteHits);
    reply = response();
    reply.mutable_header()->mutable_status()->set_code(proto::SERVER_NOT_LEADER);
    parsed = readTairKvcmGrpcQueryResponse(input(), reply.SerializeAsString());
    EXPECT_EQ(TairKvcmQueryStatus::BUSINESS_ERROR, parsed.status);
    EXPECT_EQ((std::vector<uint8_t>{0, 0, 0}), parsed.remoteHits);
    parsed = readTairKvcmGrpcQueryResponse(input(), std::string(1, '\xff'));
    EXPECT_EQ(TairKvcmQueryStatus::INVALID_RESPONSE, parsed.status);
    EXPECT_EQ((std::vector<uint8_t>{0, 0, 0}), parsed.remoteHits);
}

TEST_F(TairKvcmGrpcProtocolTest, representativeProtobufPreparationCost)
{
    auto query = input();
    query.objects.clear();
    for (size_t count : {size_t(4096), size_t(16384), size_t(32768)}) {
        query.objects.resize(count);
        for (size_t i = 0; i < count; ++i)
            query.objects[i] = {static_cast<int64_t>(i / 32), "group0_pp" + std::to_string(i % 32)};
        std::string payload;
        const auto begin = autil::TimeUtility::monotonicTimeUs();
        ASSERT_TRUE(makeTairKvcmGrpcQueryRequest(query, payload, 4 * 1024 * 1024));
        const auto elapsed = autil::TimeUtility::monotonicTimeUs() - begin;
        std::cout << "[tair-grpc-protobuf-cost] objects=" << count << " serialize_us=" << elapsed
                  << " bytes=" << payload.size() << std::endl;
    }
}

TEST_F(TairKvcmGrpcProtocolTest, queryAuditPreservesSignedKeysAndPerShardHitsAcrossChunks)
{
    auto query = input();
    auto response = TairKvcmQueryResult();
    response.status = TairKvcmQueryStatus::OK;
    query.objects.clear();
    for (size_t i = 0; i < TAIR_KVCM_AUDIT_OBJECTS_PER_CHUNK + 3; ++i) {
        query.objects.push_back({i % 2 ? int64_t(-1) : std::numeric_limits<int64_t>::min(),
                                 i % 2 ? "L0_N1" : "F3_N0,quoted\"\n"});
        response.remoteHits.push_back(i % 3 == 0);
    }
    size_t decoded = 0;
    for (size_t offset = 0; offset < query.objects.size();
         offset += TAIR_KVCM_AUDIT_OBJECTS_PER_CHUNK) {
        const auto encoded = formatTairKvcmQueryAuditChunk(query, response, offset);
        EXPECT_EQ(std::string::npos, encoded.find('\n'));
        EXPECT_LT(encoded.size(), 4096u);
        autil::legacy::json::JsonMap chunk;
        autil::legacy::FromJsonString(chunk, encoded);
        EXPECT_EQ(query.policy->instanceId,
                  autil::legacy::AnyCast<std::string>(chunk.at("instance_id")));
        EXPECT_TRUE(autil::legacy::AnyCast<bool>(chunk.at("response_valid")));
        const auto &keys = autil::legacy::AnyCast<autil::legacy::json::JsonArray>(chunk.at("block_keys"));
        const auto &specs = autil::legacy::AnyCast<autil::legacy::json::JsonArray>(chunk.at("spec_names"));
        const auto &hits = autil::legacy::AnyCast<std::string>(chunk.at("hit_bits"));
        EXPECT_LE(keys.size(), TAIR_KVCM_AUDIT_OBJECTS_PER_CHUNK);
        ASSERT_EQ(keys.size(), specs.size()); ASSERT_EQ(keys.size(), hits.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            int64_t key = 0; autil::legacy::FromJson(key, keys[i]);
            EXPECT_EQ(query.objects[decoded].blockKey, key);
            EXPECT_EQ(query.objects[decoded].locationSpecName,
                      autil::legacy::AnyCast<std::string>(specs[i]));
            EXPECT_EQ(response.remoteHits[decoded] ? '1' : '0', hits[i]);
            ++decoded;
        }
    }
    EXPECT_EQ(query.objects.size(), decoded);
    EXPECT_TRUE(formatTairKvcmQueryAuditChunk(query, response, decoded).empty());
    EXPECT_EQ(TAIR_KVCM_AUDIT_OBJECTS_PER_CHUNK + 3, query.objects.size());
    EXPECT_EQ(query.objects.size(), response.remoteHits.size());
}

TEST_F(TairKvcmGrpcProtocolTest, queryAuditDoesNotPresentMissingOrFailedRepliesAsCacheMisses)
{
    const auto query = input();
    for (const auto status : {TairKvcmQueryStatus::OK, TairKvcmQueryStatus::RPC_ERROR}) {
        TairKvcmQueryResult response;
        response.status = status;
        if (status != TairKvcmQueryStatus::OK) response.remoteHits.assign(query.objects.size(), 0);
        autil::legacy::json::JsonMap chunk;
        autil::legacy::FromJsonString(chunk, formatTairKvcmQueryAuditChunk(query, response, 0));
        EXPECT_FALSE(autil::legacy::AnyCast<bool>(chunk.at("response_valid")));
        const auto &hits = autil::legacy::AnyCast<std::string>(chunk.at("hit_bits"));
        EXPECT_EQ(query.objects.size(), hits.size());
        EXPECT_EQ(std::string(query.objects.size(), '?'), hits);
    }
}


TEST_F(TairKvcmGrpcProtocolTest, queryAuditFormattingCostForTypicalAndMaximumQueries)
{
    for (size_t count : {size_t(400), size_t(4096), size_t(32768)}) {
        auto query = input(); query.objects.assign(count, {int64_t(-1234567890123456789), "F3_N0"});
        TairKvcmQueryResult response; response.status = TairKvcmQueryStatus::OK;
        response.remoteHits.assign(count, 1);
        const size_t rounds = count == 400 ? 100 : 5;
        size_t bytes = 0;
        const auto begin = autil::TimeUtility::monotonicTimeUs();
        for (size_t round = 0; round < rounds; ++round)
            for (size_t offset = 0; offset < count; offset += TAIR_KVCM_AUDIT_OBJECTS_PER_CHUNK)
                bytes += formatTairKvcmQueryAuditChunk(query, response, offset).size();
        const auto elapsedUs = autil::TimeUtility::monotonicTimeUs() - begin;
        RecordProperty("audit_format_" + std::to_string(count) + "_us_per_query",
                       std::to_string(double(elapsedUs) / rounds));
        RecordProperty("audit_format_" + std::to_string(count) + "_bytes_per_query",
                       std::to_string(bytes / rounds));
        EXPECT_GT(bytes, count);
    }
}

TEST_F(TairKvcmGrpcProtocolTest, residentAuditPreservesFullTailAndUnsignedHashes)
{
    const NaviSchedBlockHashes keys{0, 11, 22, std::numeric_limits<uint64_t>::max()};
    autil::legacy::json::JsonMap chunk;
    autil::legacy::FastFromJsonString(chunk, formatTairKvcmResidentAuditChunk(keys, {0, 1, 2, 3}, true, 0));
    EXPECT_TRUE(autil::legacy::AnyCast<bool>(chunk.at("state_valid")));
    EXPECT_EQ("0123", autil::legacy::AnyCast<std::string>(chunk.at("ready_bits")));
    const auto &hashes = autil::legacy::AnyCast<autil::legacy::json::JsonArray>(chunk.at("block_hashes"));
    ASSERT_EQ(4u, hashes.size());
    EXPECT_EQ(std::numeric_limits<uint64_t>::max(), autil::legacy::AnyNumberCast<uint64_t>(hashes.back()));
}

TEST_F(TairKvcmGrpcProtocolTest, residentAuditUnknownIsNeverTreatedAsAbsent)
{
    const NaviSchedBlockHashes keys{11, 22};
    for (const auto &states : {std::vector<uint8_t>{}, std::vector<uint8_t>{1}, std::vector<uint8_t>{0, 4}}) {
        autil::legacy::json::JsonMap chunk;
        autil::legacy::FastFromJsonString(chunk, formatTairKvcmResidentAuditChunk(keys, states, true, 0));
        EXPECT_FALSE(autil::legacy::AnyCast<bool>(chunk.at("state_valid")));
        EXPECT_EQ("??", autil::legacy::AnyCast<std::string>(chunk.at("ready_bits")));
    }
    autil::legacy::json::JsonMap chunk;
    autil::legacy::FastFromJsonString(chunk, formatTairKvcmResidentAuditChunk(keys, {1, 3}, false, 0));
    EXPECT_FALSE(autil::legacy::AnyCast<bool>(chunk.at("state_valid")));
    EXPECT_EQ("??", autil::legacy::AnyCast<std::string>(chunk.at("ready_bits")));
}

TEST_F(TairKvcmGrpcProtocolTest, residentAuditChunksHaveExactBoundaries)
{
    NaviSchedBlockHashes keys(65, 11); std::vector<uint8_t> states(65, 1); states.back() = 3;
    autil::legacy::json::JsonMap first, last;
    autil::legacy::FastFromJsonString(first, formatTairKvcmResidentAuditChunk(keys, states, true, 0));
    autil::legacy::FastFromJsonString(last, formatTairKvcmResidentAuditChunk(keys, states, true, 64));
    EXPECT_EQ(std::string(64, '1'), autil::legacy::AnyCast<std::string>(first.at("ready_bits")));
    EXPECT_EQ("3", autil::legacy::AnyCast<std::string>(last.at("ready_bits")));
    EXPECT_EQ(64u, autil::legacy::AnyNumberCast<uint64_t>(last.at("logical_offset")));
    EXPECT_TRUE(formatTairKvcmResidentAuditChunk(keys, states, true, 65).empty());
    EXPECT_TRUE(formatTairKvcmResidentAuditChunk({}, {}, true, 0).empty());
}

TEST_F(TairKvcmGrpcProtocolTest, residentAuditFormattingCostIsMeasuredSeparately)
{
    for (const size_t count : {size_t(32), size_t(256), size_t(2048)}) {
        NaviSchedBlockHashes keys(count); std::vector<uint8_t> states(count, 3);
        for (size_t i = 0; i < count; ++i) keys[i] = uint64_t(i) * 11400714819323198485ull;
        size_t bytes = 0;
        const auto begin = autil::TimeUtility::monotonicTimeUs();
        for (size_t repeat = 0; repeat < 20; ++repeat)
            for (size_t node = 0; node < 3; ++node)
                for (size_t offset = 0; offset < count; offset += TAIR_KVCM_AUDIT_OBJECTS_PER_CHUNK)
                    bytes += formatTairKvcmResidentAuditChunk(keys, states, true, offset).size();
        const auto elapsed = autil::TimeUtility::monotonicTimeUs() - begin;
        EXPECT_GT(bytes, 0u);
        printf("resident_audit_format logical_keys=%lu nodes=3 mean_us=%.3f mean_bytes=%lu excludes_log_io=1\n",
               count, double(elapsed) / 20.0, bytes / 20);
    }
}

} // namespace navi_sched
