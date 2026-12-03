#include "rtp_llm/cpp/cache/CacheCapacityNegotiator.h"

#include "gtest/gtest.h"

namespace rtp_llm {

TEST(CachePoolCapacityTest, PoolNamesResolveAgainstEachTiersGroupTags) {
    const std::map<std::string, std::vector<std::string>> device = {
        {"full", {"full"}}, {"linear0", {"linear0"}}, {"linear1", {"linear1"}}, {"linear2", {"linear2"}}};
    const std::map<std::string, std::vector<std::string>> host = {
        {"full", {"full"}}, {"linear_pack0", {"linear_pack0"}}, {"linear_pack1", {"linear_pack1"}}};
    const auto device_json  = R"({"kv":{"group_tags":["full","linear0","linear1","linear2"],"weight":1}})";
    const auto host_json    = R"({"kv":{"group_tags":["full","linear_pack0"],"weight":2},"linear_pack1":1})";
    const auto device_pool_configs = CacheConfig::parseTierPools(Tier::DEVICE, device_json, device);
    EXPECT_EQ(device_pool_configs.front().group_tags.size(), 4u);
    EXPECT_THROW(
        CacheConfig::parseTierPools(Tier::DEVICE, R"({"kv":{"group_tags":["full","linear0"],"weight":1}})", device),
        std::exception);
    const auto host_pool_configs = CacheConfig::parseTierPools(Tier::HOST, host_json, host);
    EXPECT_EQ(host_pool_configs.front().pool_name, "kv");
    EXPECT_EQ(host_pool_configs.back().pool_name, "linear_pack1");
    EXPECT_EQ(host_pool_configs.front().group_tags, (std::vector<std::string>{"full", "linear_pack0"}));
    EXPECT_EQ(host_pool_configs.front().weight, 2u);
    EXPECT_EQ(host_pool_configs.back().weight, 1u);
    EXPECT_THROW(CacheConfig::parseTierPools(Tier::HOST, device_json, host), std::exception);
    for (const auto* invalid : {"{}",
                                R"({"full":1})",
                                R"({"full":0,"linear_pack0":1,"linear_pack1":1})",
                                R"({"kv":{"group_tags":["full","linear_pack0","linear_pack0"],"weight":1}})",
                                R"({"full":{"group_tags":["full","linear_pack0","linear_pack1"],"weight":1}})",
                                R"({"kv":{"group_tags":["full","linear_pack0","linear_pack1"]}})"}) {
        EXPECT_THROW(CacheConfig::parseTierPools(Tier::DISK, invalid, host), std::exception);
    }
}

TEST(CachePoolCapacityTest, NamedPoolsUsePerTierUsableBlockWeights) {
    BlockTreeCacheSizing sizing;
    sizing.host_budget_bytes      = 57 * 1024;
    sizing.disk_budget_bytes      = 70 * 1024;
    const std::map<std::string, std::vector<std::string>> members = {{"full", {"full"}}, {"swa", {"swa"}}};
    for (const auto tier : {Tier::HOST, Tier::DISK}) {
        sizing.tier_pools[tier] = CacheConfig::parseTierPools(tier, "", members);
    }
    const std::vector<GroupSetPoolSizing> groups   = {{"full", 100, 1024}, {"swa", 1, 4096}};
    const auto                            defaults = computeHostDiskBlockCounts(groups, sizing);
    ASSERT_TRUE(defaults.ok()) << defaults.status();
    EXPECT_EQ(defaults->host.at("full"), 11u);
    EXPECT_EQ(defaults->host.at("swa"), 11u);
    EXPECT_EQ(defaults->disk.at("full"), 14u);
    EXPECT_EQ(defaults->disk.at("swa"), 14u);

    sizing.tier_pools[Tier::HOST] = {{"full", {"full"}, 2}, {"swa", {"swa"}, 1}};
    sizing.tier_pools[Tier::DISK] = {{"full", {"full"}, 1}, {"swa", {"swa"}, 3}};
    const auto counts             = computeHostDiskBlockCounts(groups, sizing);
    ASSERT_TRUE(counts.ok()) << counts.status();
    EXPECT_EQ(counts->host.at("full"), 18u);
    EXPECT_EQ(counts->host.at("swa"), 9u);
    EXPECT_EQ(counts->disk.at("full"), 6u);
    EXPECT_EQ(counts->disk.at("swa"), 16u);
}

TEST(CachePoolCapacityTest, SharedMembersConsumeOneReservationAndOneWeight) {
    BlockTreeCacheSizing sizing;
    sizing.host_budget_bytes                     = 64 * 1024;
    sizing.tier_pools[Tier::HOST]                = {{"shared", {"full", "swa"}, 2}, {"linear", {"linear"}, 1}};
    const std::vector<GroupSetPoolSizing> groups = {
        {"full", 20, 4096},
        {"swa", 10, 1024},
        {"linear", 5, 4096},
    };
    const auto counts = computeHostDiskBlockCounts(groups, sizing);
    ASSERT_TRUE(counts.ok()) << counts.status();
    ASSERT_EQ(counts->host.size(), 2u);
    EXPECT_EQ(counts->host.at("shared"), 10u);
    EXPECT_EQ(counts->host.at("linear"), 5u);

    sizing.host_budget_bytes = 8192;
    EXPECT_FALSE(computeHostDiskBlockCounts(groups, sizing).ok());
}

}  // namespace rtp_llm
