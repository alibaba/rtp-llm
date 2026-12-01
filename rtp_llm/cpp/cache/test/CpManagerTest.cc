#include <gtest/gtest.h>
#include <stdexcept>
#include <limits>
#include "rtp_llm/cpp/distribute/context_parallel/CpTransferPage.h"
#include "rtp_llm/cpp/distribute/context_parallel/CpManager.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/LinearKVCacheSpec.h"
#include "rtp_llm/cpp/cache/MHAKVCacheSpec.h"
#include "rtp_llm/cpp/cache/OpaqueKVCacheSpec.h"

namespace rtp_llm {
namespace test {

namespace {

CacheConfig singleFullPageConfig(int page_tokens = 4) {
    CacheConfig config;
    config.seq_size_per_block = page_tokens;
    config.layer_num          = 1;
    GroupBase full;
    full.tag    = "full";
    full.policy = defaultCacheGroupPolicy(CacheGroupType::FULL);
    full.spec   = std::make_shared<MHAKVCacheSpec>(full.tag, page_tokens, page_tokens);
    config.setTopology({full}, {{0, {full.tag}}});
    return config;
}

}  // namespace

TEST(CpManagerLifecycleTest, ChecksCpRankAndSizeForShardedCache) {
    auto cache = singleFullPageConfig(4);
    ParallelismConfig topology;
    topology.tp_size = 2;
    topology.tp_rank = 2;
    CpManager manager(topology);

    const auto identity = manager.projectCache(cache);
    EXPECT_EQ(identity.cpSize(), 1);
    cache.local_kv_cache_sharded = true;
    EXPECT_THROW(manager.projectCache(cache), std::invalid_argument);

    topology.tp_size = 0;
    EXPECT_TRUE(CpManager(topology).projectCache(cache).isIdentity());

    topology.tp_rank = 0;
    topology.tp_size = int64_t{std::numeric_limits<int>::max()} + 1;
    EXPECT_THROW(CpManager(topology).projectCache(cache), std::invalid_argument);
}

TEST(CpStorageGeometryTest, PhysicalPayloadUsesResolvedPrefillWidthOnBothRoles) {
    KVCacheSpecDesc desc;
    desc.tag                      = "payload";
    desc.cache_type               = KVCacheSpecType::OpaqueState;
    desc.entry_dtype              = DataType::TYPE_UINT8;
    desc.entry_elems              = 16;
    desc.explicit_entry_count     = 5;
    desc.cp                       = CacheCpPolicyDesc{};
    desc.cp->prefill_slice_layout = CpPrefillSliceLayout::PAYLOAD;
    ParallelismConfig config;
    config.tp_size                            = 2;
    config.role_type                          = RoleType::PREFILL;
    config.prefill_cp_config.kv_cache_sharded = true;
    SpecBuildContext context;
    context.seq_size_per_block = 4;
    context.parallelism_config = &config;
    EXPECT_EQ(SpecBuilder::build(desc, context)->block_size_bytes(), 48u);
    config.role_type                         = RoleType::DECODE;
    config.tp_size                           = 4;
    config.prefill_cp_config.method          = CPRotateMethod::PREFILL_CP;
    config.prefill_cp_config.prefill_cp_size = 2;
    EXPECT_EQ(SpecBuilder::build(desc, context)->block_size_bytes(), 96u);
    EXPECT_FALSE(CpStorageGeometry::localPageRoundRobin(config, false));
    EXPECT_TRUE(CpStorageGeometry::localPageRoundRobin(config, true));
    config.prefill_cp_config.prefill_cp_size = 8;
    EXPECT_EQ(SpecBuilder::build(desc, context)->block_size_bytes(), 128u);
    config.prefill_cp_config.prefill_cp_size = 0;
    EXPECT_THROW(SpecBuilder::build(desc, context), std::runtime_error);
}

TEST(CacheProjectionTest, PoolUsesItsConfiguredPageSizeAndOwnership) {
    ParallelismConfig parallelism;
    parallelism.tp_size = 2;
    parallelism.tp_rank = 1;
    CpManager manager(parallelism);

    auto serving                   = singleFullPageConfig(4);
    serving.local_kv_cache_sharded = true;
    auto draft                     = singleFullPageConfig(8);
    draft.local_kv_cache_sharded   = true;
    EXPECT_EQ(manager.projectCache(serving).canonicalTokenStride(), 8);
    EXPECT_EQ(manager.projectCache(draft).canonicalTokenStride(), 16);
    const auto unsharded = singleFullPageConfig(4);
    EXPECT_EQ(manager.projectCache(unsharded).canonicalTokenStride(), 4);
}

TEST(CacheProjectionTest, RejectsInvalidGeometry) {
    CacheConfig config;
    config.seq_size_per_block = 32;
    config.local_kv_cache_sharded = true;
    EXPECT_EQ(CpManager(0, 0).projectCache(config).cpSize(), 1);
    EXPECT_THROW(CpManager(-1, 2).projectCache(config), std::invalid_argument);
    EXPECT_THROW(CpManager(2, 2).projectCache(config), std::invalid_argument);
    config.seq_size_per_block = 0;
    EXPECT_THROW(CpManager(0, 1).projectCache(config), std::invalid_argument);
    config.seq_size_per_block = std::numeric_limits<int>::max();
    EXPECT_THROW(CpManager(0, 2).projectCache(config), std::invalid_argument);
    EXPECT_EQ(CpManager(0, 1).projectCache(config).reuseBlockTokens(), std::numeric_limits<int>::max());
    config.seq_size_per_block += 1;
    EXPECT_THROW(CpManager(0, 1).projectCache(config), std::invalid_argument);
}

TEST(CacheProjectionTest, ReuseWithoutFullGroupUsesCanonicalStride) {
    for (const auto type : {CacheGroupType::LINEAR, CacheGroupType::SWA}) {
        CacheConfig config;
        config.seq_size_per_block = 256;
        config.local_kv_cache_sharded = true;
        config.layer_num          = 1;
        GroupBase group;
        group.tag    = type == CacheGroupType::LINEAR ? "linear" : "swa";
        group.policy = defaultCacheGroupPolicy(type);
        if (type == CacheGroupType::LINEAR) {
            group.spec = std::make_shared<LinearKVCacheSpec>(group.tag, 256, 256);
        } else {
            group.spec = std::make_shared<MHAKVCacheSpec>(group.tag, 256, 256);
        }
        config.setTopology({group}, {{0, {group.tag}}});

        EXPECT_EQ(CpManager(0, 8).projectCache(config).reuseBlockTokens(), 2048);
        EXPECT_EQ(CpManager(0, 1).projectCache(config).reuseBlockTokens(), 256);
    }
}

TEST(CacheProjectionTest, BindingKeepsPhysicalPagesAndCanonicalReuseUnitsIndependent) {
    CacheConfig config;
    config.layer_num              = 1;
    config.seq_size_per_block     = 4;
    config.local_kv_cache_sharded = true;
    GroupBase full;
    full.tag               = "full";
    full.spec              = std::make_shared<MHAKVCacheSpec>(full.tag, 4, 4);
    full.policy            = defaultCacheGroupPolicy(CacheGroupType::FULL);
    full.policy.cp_mapping = CpBlockMappingMode::NONE;
    full.block_num         = 11;
    GroupBase linear;
    linear.tag    = "linear";
    linear.spec   = std::make_shared<LinearKVCacheSpec>(linear.tag, 4, 4);
    linear.policy = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    config.setTopology({full, linear}, {{0, {full.tag, linear.tag}}});

    const auto cp = CpManager(1, 2).projectCache(config);
    EXPECT_FALSE(cp.isIdentity());
    EXPECT_EQ(cp.canonicalTokenStride(), 8);
    EXPECT_EQ(cp.reuseBlockTokens(), 4);
    EXPECT_EQ(cp.routeCacheKeys({1, 2, 3, 4, 5}), (std::vector<int64_t>{2, 4}));
    EXPECT_TRUE(cp.routeCacheKeys({1}).empty());
    EXPECT_EQ(cp.routeCacheKeys({1, 2, 3, 4, 5, 6}), (std::vector<int64_t>{2, 4, 6}));
    EXPECT_EQ(config.group("full").block_num, 11u);
    EXPECT_EQ(cp.groupLogicalPageTokens("full"), 4u);
    EXPECT_EQ(cp.groupSlot("full", 16), 1u);
    EXPECT_EQ(cp.groupSlot("linear", 16), 3u);
    EXPECT_THROW(cp.groupSlot("linear", 7), std::invalid_argument);
    EXPECT_EQ(cp.localAllocationTokens("full", 20), 20);

    EXPECT_EQ(cp.coveredEnd(2), 16);
    EXPECT_EQ(cp.reuseTokens(2), 8);
    EXPECT_EQ(cp.reusableKeyCount(7), 1u);
    EXPECT_EQ(cp.prefixKeys({1, 2, 3, 4, 5}, 7), (std::vector<int64_t>{2}));
}

TEST(CacheProjectionTest, RoundRobinCapacityIsRankIndependent) {
    auto config                   = singleFullPageConfig();
    config.local_kv_cache_sharded = true;
    for (int rank : {0, 1}) {
        const auto mapper = CpManager(rank, 2).projectCache(config);
        EXPECT_TRUE(mapper.usesRoundRobin("full"));
        EXPECT_THROW(mapper.localAllocationTokens("full", -1), std::invalid_argument);
        EXPECT_EQ(mapper.localAllocationTokens("full", 0), 0);
        EXPECT_EQ(mapper.localAllocationTokens("full", 4), 4);
        EXPECT_EQ(mapper.localAllocationTokens("full", 5), 4);
        EXPECT_EQ(mapper.localAllocationTokens("full", 8), 4);
        EXPECT_EQ(mapper.localAllocationTokens("full", 12), 8);
        EXPECT_EQ(mapper.localAllocationTokens("full", 16), 8);
    }
    for (int rank = 0; rank < 4; ++rank) {
        auto config                   = singleFullPageConfig(8);
        config.local_kv_cache_sharded = true;
        const auto mapper             = CpManager(rank, 4).projectCache(config);
        EXPECT_EQ(mapper.localAllocationTokens("full", 55), 16);
    }
    const auto identity = CpManager(0, 1).projectCache(config);
    EXPECT_TRUE(identity.isIdentity());
    EXPECT_EQ(identity.routeCacheKeys({10, 11}), (std::vector<int64_t>{10, 11}));
    EXPECT_FALSE(identity.usesRoundRobin("full"));
    EXPECT_EQ(identity.localAllocationTokens("full", 10), 10);
}

TEST(CacheProjectionTest, PhysicalBlockPositionProjectsRoundRobinOwner) {
    const auto policy = defaultCacheGroupPolicy(CacheGroupType::FULL);
    const auto rank0  = CpTransferPage::forEndpoint(policy, 4, 4, 0, 2);
    const auto rank1  = CpTransferPage::forEndpoint(policy, 4, 4, 1, 2);
    EXPECT_EQ(rank0.slot(0, 5), std::make_optional<size_t>(0));
    EXPECT_EQ(rank0.slot(1, 5), std::nullopt);
    EXPECT_EQ(rank0.slot(2, 5), std::make_optional<size_t>(1));
    EXPECT_EQ(rank1.slot(0, 5), std::nullopt);
    EXPECT_EQ(rank1.slot(1, 5), std::make_optional<size_t>(0));
    EXPECT_EQ(rank1.slot(3, 5), std::make_optional<size_t>(1));
    EXPECT_THROW(CpTransferPage::forEndpoint(policy, 4, 4, 0, 0), std::invalid_argument);
    EXPECT_THROW(CpTransferPage::forEndpoint(policy, 4, 4, 2, 2), std::invalid_argument);
}

TEST(CacheProjectionTest, CompactSlotsIncludeFinalShortStripe) {
    const auto page = CpTransferPage::forEndpoint(defaultCacheGroupPolicy(CacheGroupType::SWA), 8, 4, 0, 2);
    EXPECT_EQ(page.slot(0, 5), std::nullopt);
    EXPECT_EQ(page.slot(1, 5), std::make_optional<size_t>(0));
    EXPECT_EQ(page.slot(3, 5), std::make_optional<size_t>(1));
    EXPECT_EQ(page.slot(4, 5), std::make_optional<size_t>(2));
}

TEST(CacheProjectionTest, BuildStorePlanUsesPolicyActiveTailBlocks) {
    auto config                   = singleFullPageConfig();
    config.local_kv_cache_sharded = true;
    const auto       projection   = CpManager(0, 2).projectCache(config);
    CacheGroupPolicy policy      = defaultCacheGroupPolicy(CacheGroupType::SWA);
    auto             default_swa  = projection.storePlan(policy, 5, 2, true, 0);
    ASSERT_EQ(default_swa.size(), 2);
    EXPECT_EQ(default_swa[0].key_index, 3);
    EXPECT_EQ(default_swa[0].offset_index, 1);
    EXPECT_EQ(default_swa[1].key_index, 4);
    EXPECT_EQ(default_swa[1].offset_index, 2);

    policy.active_tail_blocks = 1;
    auto custom_swa           = projection.storePlan(policy, 5, 2, true, 0);
    ASSERT_EQ(custom_swa.size(), 1);
    EXPECT_EQ(custom_swa[0].key_index, 4);
    EXPECT_EQ(custom_swa[0].offset_index, 2);
    const auto unscaled = projection.storePlan(policy, 5, 1, true, 0);
    ASSERT_EQ(unscaled.size(), 1u);
    EXPECT_EQ(unscaled[0].key_index, 4);
    EXPECT_EQ(unscaled[0].offset_index, 4);
    EXPECT_THROW(projection.storePlan(policy, 5, 3, true, 0), std::runtime_error);
}

}  // namespace test
}  // namespace rtp_llm
