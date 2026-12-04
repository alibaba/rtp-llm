#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/CacheTopology.h"
#include "rtp_llm/cpp/cache/MHAKVCacheSpec.h"
#include "rtp_llm/cpp/cache/LinearKVCacheSpec.h"
#include "rtp_llm/cpp/cache/test/TestLayoutSpec.h"

namespace rtp_llm {
namespace {

GroupBase makeGroup(std::string tag, CacheGroupType type = CacheGroupType::FULL) {
    auto spec                       = std::make_shared<MHAKVCacheSpec>();
    spec->tag                       = tag;
    spec->seq_size_per_block        = 8;
    spec->kernel_seq_size_per_block = type == CacheGroupType::FULL ? 2 : 8;

    GroupBase group;
    group.tag       = std::move(tag);
    group.spec      = std::move(spec);
    group.policy    = defaultCacheGroupPolicy(type);
    group.block_num = 16;
    return group;
}

GroupBase makeLayoutGroup(const std::string& tag, int head_dim) {
    AttentionConfigs attention;
    attention.kv_head_num   = 1;
    attention.size_per_head = head_dim;
    ParallelismConfig parallelism;
    KVCacheSpecDesc   desc;
    desc.tag        = tag;
    desc.dtype      = DataType::TYPE_INT8;
    desc.cache_type = KVCacheSpecType::MultiHeadAttention;
    SpecBuildContext context;
    context.attn_config             = &attention;
    context.parallelism_config      = &parallelism;
    context.seq_size_per_block      = 8;
    context.kernel_tokens_per_block = 2;
    auto group                      = makeGroup(tag);
    group.spec                      = MHAKVCacheSpec::build(desc, context);
    return group;
}

TEST(CacheTopologyTest, SupportsSingleGlobalGroupAsNEqualsOne) {
    auto topology = CacheTopology::create({makeGroup("full")}, {{0, {"full"}}, {1, {"full"}}});

    EXPECT_TRUE(topology->hasSingleGlobalGroup());
    EXPECT_TRUE(topology->hasOneGroupPerLayer());
    EXPECT_EQ(topology->soleGroupForLayer(0).tag, "full");
    EXPECT_EQ(topology->groupsForLayer(1).front().get().tag, "full");
}

TEST(CacheTopologyTest, SpecConstructorValidatesGeometryAndHeadCount) {
    MHAKVCacheSpec spec("full", 8, 2, 4);
    EXPECT_EQ(spec.tag, "full");
    EXPECT_EQ(spec.seq_size_per_block, 8u);         // tokens/physical block
    EXPECT_EQ(spec.kernel_seq_size_per_block, 2u);  // tokens/kernel page
    EXPECT_EQ(spec.local_kv_head_num, 4u);          // heads/rank
    EXPECT_ANY_THROW(MHAKVCacheSpec("full", 0, 2, 4));
    EXPECT_ANY_THROW(MHAKVCacheSpec("full", 8, 0, 4));
    EXPECT_ANY_THROW(MHAKVCacheSpec("full", 8, 3, 4));
    EXPECT_ANY_THROW(MHAKVCacheSpec("full", 8, 2, 0));
}

TEST(CacheTopologyTest, ResolvesLinearTransferFromLocalGeometryAndPreservesItOnClone) {
    ParallelismConfig parallelism;
    parallelism.tp_size = 2;
    LinearAttentionConfig linear;
    linear.linear_num_key_heads   = 4;
    linear.linear_num_value_heads = 8;
    linear.linear_key_head_dim    = 16;
    linear.linear_value_head_dim  = 16;
    linear.linear_conv_kernel_dim = 4;
    linear.ssm_state_dtype        = DataType::TYPE_FP32;
    linear.conv_state_dtype       = DataType::TYPE_BF16;
    SpecBuildContext context;
    context.parallelism_config      = &parallelism;
    context.linear_attention_config = &linear;
    KVCacheSpecDesc desc;
    desc.tag              = "arbitrary_state_tag";
    desc.cache_type       = KVCacheSpecType::LinearAttention;
    desc.dtype            = DataType::TYPE_BF16;
    desc.tp_transfer_mode = TpCacheTransferMode::LINEAR_QKV;
    const auto  spec      = SpecBuilder::build(desc, context);
    const auto& layout    = spec->tp_transfer;
    EXPECT_EQ(layout.key_heads, 2u);
    EXPECT_EQ(layout.value_heads, 4u);
    EXPECT_EQ(layout.q_row_bytes, 64u);
    EXPECT_EQ(layout.k_row_bytes, 64u);
    EXPECT_EQ(layout.v_row_bytes, 128u);
    EXPECT_EQ(layout.history_rows, 3u);
    EXPECT_EQ(spec->k_block_size_bytes(), 4096u);
    EXPECT_EQ(spec->v_block_size_bytes(), 768u);
    auto plan = layout.plan(spec->k_block_size_bytes(), spec->v_block_size_bytes(), 4, {2, 2, 1, 1}, 1);
    plan.validateSlices();
    EXPECT_EQ(plan.source_bytes, 2432u);
    EXPECT_EQ(plan.destination_bytes, 4864u);
    const auto clone = spec->clone();
    EXPECT_EQ(clone->tp_transfer.mode, TpCacheTransferMode::LINEAR_QKV);
    EXPECT_EQ(clone->fingerprint(), spec->fingerprint());
    clone->tp_transfer.mode = TpCacheTransferMode::LEGACY;
    EXPECT_NE(clone->fingerprint(), spec->fingerprint());
    desc.tp_transfer_mode = TpCacheTransferMode::LEGACY;
    const auto legacy     = SpecBuilder::build(desc, context);
    EXPECT_EQ(legacy->tp_transfer.q_row_bytes, 0u);
    desc.tp_transfer_mode = TpCacheTransferMode::MHA_HEADS;
    EXPECT_ANY_THROW(SpecBuilder::build(desc, context));
    desc.tp_transfer_mode = TpCacheTransferMode::REPLICATED;
    EXPECT_ANY_THROW(SpecBuilder::build(desc, context));
}

TEST(CacheTopologyTest, MaximumKernelExpansionDoesNotDependOnGroupOrder) {
    auto full     = makeGroup("full");
    auto swa      = makeGroup("swa", CacheGroupType::SWA);
    auto topology = CacheTopology::create({swa, full}, {{0, {"swa"}}, {1, {"full"}}});
    EXPECT_EQ(topology->group("swa").kernelBlocksPerKvBlock(), 1u);
    EXPECT_EQ(topology->maxKernelBlocksPerKvBlock(), 4u);
    auto reversed = CacheTopology::create({full, swa}, {{0, {"swa"}}, {1, {"full"}}});
    EXPECT_EQ(reversed->maxKernelBlocksPerKvBlock(), 4u);
}

TEST(CacheTopologyTest, SupportsDistinctOneToOneGroupsAndOneToManyLayers) {
    auto topology = CacheTopology::create({makeGroup("full"), makeGroup("linear", CacheGroupType::LINEAR)},
                                          {{0, {"full"}}, {1, {"linear"}}, {2, {"full", "linear"}}});

    EXPECT_FALSE(topology->hasSingleGlobalGroup());
    EXPECT_FALSE(topology->hasOneGroupPerLayer());
    EXPECT_EQ(topology->groupForLayer(2, "linear").policy.group_type, CacheGroupType::LINEAR);
    ASSERT_EQ(topology->groupsForLayer(2).size(), 2u);
    EXPECT_ANY_THROW(topology->soleGroupForLayer(2));
}

TEST(CacheTopologyTest, GroupPropertiesAndLayerMembershipUseCanonicalIdentity) {
    auto topology = CacheTopology::create({makeGroup("full"), makeGroup("linear", CacheGroupType::LINEAR)},
                                          {{0, {"full", "linear"}}});

    ASSERT_EQ(topology->groups().size(), 2u);
    EXPECT_EQ(topology->groups()[0].tag, "full");
    EXPECT_EQ(topology->groups()[1].tag, "linear");
    EXPECT_EQ(topology->group("full").policy.group_type, CacheGroupType::FULL);
    EXPECT_EQ(topology->group("linear").policy.group_type, CacheGroupType::LINEAR);
    EXPECT_EQ(topology->layer(0).group_tags, (std::vector<std::string>{"full", "linear"}));
    EXPECT_EQ(topology->groupForLayer(0, "full").tag, "full");
    EXPECT_EQ(topology->groupForLayer(0, "linear").tag, "linear");
}

TEST(CacheTopologyTest, GroupOrderIsCanonicalRegardlessOfConstructionOrder) {
    auto first    = CacheTopology::create({makeGroup("full"), makeGroup("linear", CacheGroupType::LINEAR)},
                                          {{0, {"full", "linear"}}});
    auto reversed = CacheTopology::create({makeGroup("linear", CacheGroupType::LINEAR), makeGroup("full")},
                                          {{0, {"full", "linear"}}});

    EXPECT_EQ(first->groupTags(), (std::vector<std::string>{"full", "linear"}));
    EXPECT_EQ(reversed->groupTags(), first->groupTags());
    EXPECT_ANY_THROW(first->group("missing"));
    EXPECT_EQ(first->group("full").policy.group_type, reversed->group("full").policy.group_type);
    EXPECT_EQ(first->group("linear").policy.group_type, reversed->group("linear").policy.group_type);
    EXPECT_EQ(first->groupForLayer(0, "full").tag, reversed->groupForLayer(0, "full").tag);
    EXPECT_EQ(first->groupForLayer(0, "linear").tag, reversed->groupForLayer(0, "linear").tag);
}

TEST(CacheTopologyTest, SameTagInTwoDraftModulesResolvesDistinctPools) {
    CacheConfig config;
    config.layer_num = 1;
    config.setTopology({makeGroup("full")}, {{0, {"full"}}});

    config.addDraftTopology({makeGroup("full")}, {{0, {"full"}}});
    config.addDraftTopology({makeGroup("full")}, {{0, {"full"}}, {1, {"full"}}});

    EXPECT_EQ(config.layerIdsForGroup("full"), (std::vector<int>{0}));
    EXPECT_FALSE(config.hasGroup("mtp.3.full"));
    for (size_t module_id = 1; module_id <= 2; ++module_id) {
        const auto& module = config.moduleTopology(module_id);
        const auto  tag    = "mtp." + std::to_string(module_id) + ".full";
        EXPECT_EQ(module.groupForLayer(0, tag).spec->tag, "full");
        EXPECT_EQ(module.groupForSpec("full").tag, tag);
        const auto expected_layers = module_id == 1 ? std::vector<int>{0} : std::vector<int>{0, 1};
        EXPECT_EQ(config.layerIdsForGroup(tag), expected_layers);
        EXPECT_TRUE(config.hasGroup(tag));
        EXPECT_EQ(config.groupForLayer(0, tag).module_id, module_id);
        EXPECT_ANY_THROW((void)config.groupForLayer(-1, tag));
        EXPECT_ANY_THROW((void)config.groupForLayer(static_cast<int>(module.layers().size()), tag));
        EXPECT_ANY_THROW((void)module.groupForLayer(0, "full"));
    }
}

TEST(CacheTopologyTest, GroupTagsUseCanonicalOrder) {
    auto        topology = CacheTopology::create({makeGroup("zeta"), makeGroup("alpha")}, {{0, {"zeta", "alpha"}}});
    const auto& tags     = topology->groupTags();
    EXPECT_EQ(tags, (std::vector<std::string>{"alpha", "zeta"}));
    EXPECT_EQ(topology->layer(0).group_tags, (std::vector<std::string>{"zeta", "alpha"}));
    for (size_t row = 0; row < tags.size(); ++row) {
        EXPECT_EQ(tags[row], topology->groups()[row].tag);
    }
    EXPECT_ANY_THROW(CacheTopology::create({makeGroup("alpha"), makeGroup("alpha")}, {{0, {"alpha"}}}));
}

TEST(CacheTopologyTest, GroupedSpecsKeepGeometryPoliciesAndMembershipWithCanonicalTags) {
    const auto  zeta  = makeLayoutGroup("zeta", 2);
    const auto  alpha = makeLayoutGroup("alpha", 3);
    CacheConfig config;
    config.layer_num = 2;
    config.fromGroupedSpecs({zeta.spec->clone(), alpha.spec->clone()},
                            {{1}, {0}},
                            {CacheGroupType::SWA, CacheGroupType::FULL},
                            {"zeta", "alpha"});

    EXPECT_EQ(config.groupTags(), (std::vector<std::string>{"alpha", "zeta"}));
    EXPECT_EQ(config.requestRow("alpha"), 0u);
    EXPECT_EQ(config.requestRow("zeta"), 1u);
    EXPECT_EQ(config.group("alpha").policy.group_type, CacheGroupType::FULL);
    EXPECT_EQ(config.group("zeta").policy.group_type, CacheGroupType::SWA);
    EXPECT_EQ(config.group("alpha").kvBlockStrideBytes(), alpha.kvBlockStrideBytes());
    EXPECT_EQ(config.group("zeta").kvBlockStrideBytes(), zeta.kvBlockStrideBytes());
    EXPECT_EQ(config.groupForLayer(0, "alpha").tag, "alpha");
    EXPECT_EQ(config.groupForLayer(1, "zeta").tag, "zeta");
}

TEST(CacheTopologyTest, RejectsCollidingDraftNameWithoutReplacingTarget) {
    CacheConfig config;
    config.setTopology({makeGroup("mtp.1.full")}, {{0, {"mtp.1.full"}}});
    EXPECT_ANY_THROW(config.addDraftTopology({makeGroup("full")}, {{0, {"full"}}}));
    EXPECT_EQ(config.moduleCount(), 1u);
    EXPECT_EQ(config.group("mtp.1.full").module_id, 0u);
}

TEST(CacheTopologyTest, RequestRowsFollowModuleThenLocalTagOrder) {
    CacheConfig config;
    config.layer_num = 1;
    config.setTopology({makeLayoutGroup("zeta", 2)}, {{0, {"zeta"}}});
    auto draft =
        CacheTopology::create({makeLayoutGroup("zeta", 2), makeLayoutGroup("alpha", 3)}, {{0, {"zeta", "alpha"}}});
    for (int i = 0; i < 10; ++i) {
        config.addDraftTopology(draft->groups(), draft->layers());
    }

    EXPECT_EQ(config.groupTags()[0], "zeta");
    EXPECT_EQ(config.groupTags()[1], "mtp.1.alpha");
    EXPECT_EQ(config.layer_all_num(), 11u);
    EXPECT_EQ(config.groupTags()[19], "mtp.10.alpha");
    EXPECT_EQ(config.groupTags()[20], "mtp.10.zeta");
    const std::string draft_group = "mtp.10.alpha";
    EXPECT_EQ(config.requestRow(draft_group), 19u);
    EXPECT_EQ(config.group(draft_group).spec, config.moduleTopology(10).group(draft_group).spec);
    EXPECT_EQ(config.groups()[19].get().tag, draft_group);
    EXPECT_EQ(config.requestRowsForPayload({"mtp.10.zeta", "zeta", "mtp.1.zeta"}), (std::vector<size_t>{20, 0, 2}));
    EXPECT_ANY_THROW(config.requestRowsForPayload({"zeta", "zeta"}));
    EXPECT_ANY_THROW(config.requestRowsForPayload({"mtp.11.zeta"}));
}

TEST(CacheTopologyTest, TaggedLayoutPreservesOrder) {
    auto        first  = makeLayoutGroup("zeta", 2);
    auto        second = makeLayoutGroup("alpha", 3);
    CacheConfig config;
    config.layer_num = 1;
    config.setTopology({first, second}, {{0, {"zeta", "alpha"}}});
    test::applyGroupBlockLayout(config,
                                {"zeta", "alpha"},
                                {31, 23},
                                {first.kvBlockStrideBytes(), second.kvBlockStrideBytes()},
                                {first.kvScaleStrideBytes(), second.kvScaleStrideBytes()});
    EXPECT_EQ(config.groupTags(), (std::vector<std::string>{"alpha", "zeta"}));
    EXPECT_EQ(config.group("alpha").block_num, 23u);
    EXPECT_EQ(config.group("zeta").block_num, 31u);
    EXPECT_EQ(config.group("alpha").kvBlockStrideBytes(), second.kvBlockStrideBytes());
    EXPECT_EQ(config.moduleTopology(0).group("alpha").block_num, 23u);
    EXPECT_EQ(config.moduleTopology(0).group("zeta").block_num, 31u);
}

TEST(CacheTopologyTest, SizingRejectsSharedTargetOrDraftBeforeWritingAnyGroup) {
    CacheConfig config;
    config.layer_num = 1;
    config.setTopology({makeLayoutGroup("full", 2)}, {{0, {"full"}}});
    config.addDraftTopology(config.moduleTopology(0).groups(), config.moduleTopology(0).layers());
    {
        const auto copy = config;
        EXPECT_ANY_THROW(config.finalizeBlockNums(23, {}));
        EXPECT_EQ(copy.group("full").block_num, 16u);
        EXPECT_EQ(copy.group("mtp.1.full").block_num, 16u);
    }
    {
        const auto draft = config.moduleTopologyPtr(1);
        EXPECT_ANY_THROW(config.finalizeBlockNums(23, {}));
        EXPECT_EQ(config.moduleTopology(0).group("full").block_num, 16u);
        EXPECT_EQ(draft->group("mtp.1.full").block_num, 16u);
    }
    PPBlockNumOverrides incomplete{{"full", 23}};
    EXPECT_ANY_THROW(config.finalizeBlockNums(23, {}, &incomplete));
    EXPECT_EQ(config.group("full").block_num, 16u);
    EXPECT_EQ(config.group("mtp.1.full").block_num, 16u);
    config.finalizeBlockNums(23, {});
    EXPECT_EQ(config.group("full").block_num, 23u);
    EXPECT_EQ(config.group("mtp.1.full").block_num, 23u);
}

TEST(CacheTopologyTest, SameTagKeepsIndependentMtpCapacityAndGeometry) {
    CacheConfig config;
    config.layer_num = 1;
    config.setTopology({makeLayoutGroup("full", 2)}, {{0, {"full"}}});
    CacheConfig draft;
    draft.layer_num = 1;
    draft.setTopology({makeLayoutGroup("full", 5)}, {{0, {"full"}}});
    config.addDraftTopology(draft.moduleTopology(0).groups(), draft.moduleTopology(0).layers());

    const auto          draft_pool_tag = "mtp.1.full";
    PPBlockNumOverrides overrides{{"full", 23}, {draft_pool_tag, 31}};
    config.finalizeBlockNums(23, RuntimeConfig{}, &overrides);
    EXPECT_EQ(config.group("full").block_num, 23u);
    EXPECT_EQ(config.group(draft_pool_tag).block_num, 31u);
    EXPECT_EQ(config.groups().back().get().tag, draft_pool_tag);
    EXPECT_EQ(config.groups().back().get().module_id, 1u);
    EXPECT_EQ(config.groups().back().get().spec->tag, "full");
    EXPECT_EQ(config.group(draft_pool_tag).module_id, 1u);
    EXPECT_EQ(config.group(draft_pool_tag).spec, config.groups().back().get().spec);
    EXPECT_EQ(config.groups().back().get().block_num, 31u);
    EXPECT_EQ(config.moduleTopology(0).group("full").block_num, 23u);
    EXPECT_EQ(config.moduleTopology(1).group(draft_pool_tag).block_num, 31u);
    EXPECT_EQ(config.blockSizeBytesForGroup(draft_pool_tag), draft.blockSizeBytesForGroup("full"));
    EXPECT_NE(config.blockSizeBytesForGroup("full"), config.blockSizeBytesForGroup(draft_pool_tag));
}

TEST(CacheTopologyTest, InvalidTaggedLayoutsNeverPublishPartialUpdates) {
    CacheConfig config;
    config.layer_num = 1;
    config.setTopology({makeLayoutGroup("first", 2), makeLayoutGroup("second", 2)}, {{0, {"first", "second"}}});
    const auto kv      = config.group("first").kvBlockStrideBytes();
    const auto scale   = config.group("first").kvScaleStrideBytes();
    const auto rejects = [&](const std::vector<std::string>& tags,
                             const std::vector<uint32_t>&    blocks,
                             const std::vector<size_t>&      strides,
                             const std::vector<size_t>&      scales) {
        EXPECT_ANY_THROW(test::applyGroupBlockLayout(config, tags, blocks, strides, scales));
        EXPECT_EQ(config.group("first").block_num, 16u);
        EXPECT_EQ(config.group("second").block_num, 16u);
    };
    rejects({"first"}, {21}, {kv}, {scale});
    rejects({"first", "second"}, {21}, {kv, kv}, {scale, scale});
    rejects({"first", "second"}, {21, 22}, {kv}, {scale, scale});
    rejects({"first", "second"}, {21, 22}, {kv, kv}, {scale});
    rejects({"first", "first"}, {21, 22}, {kv, kv}, {scale, scale});
    rejects({"first", "unknown"}, {21, 22}, {kv, kv}, {scale, scale});
    rejects({"first", ""}, {21, 22}, {kv, kv}, {scale, scale});
    rejects({"first", "second"}, {21, 22}, {kv, kv + 1}, {scale, scale});
    rejects({"first", "second"}, {21, 22}, {kv, kv}, {scale, scale + 1});
}

TEST(CacheTopologyTest, DerivesReverseMembershipFromLayers) {
    auto topology = CacheTopology::create({makeGroup("full")}, {{0, {"full"}}, {1, {"full"}}});
    EXPECT_EQ(topology->layerIdsForGroup("full"), (std::vector<int>{0, 1}));
    EXPECT_ANY_THROW(topology->layerIdsForGroup("missing"));
    EXPECT_ANY_THROW(topology->blockSizeBytesForGroup("missing"));
    EXPECT_ANY_THROW(CacheTopology::create({makeGroup("full")}, {{0, {"missing"}}}));
    EXPECT_ANY_THROW(CacheTopology::create({makeGroup("full")}, {{0, {"full", "full"}}}));
    EXPECT_ANY_THROW(CacheTopology::create({makeGroup("full"), makeGroup("full")}, {{0, {"full"}}}));
}

TEST(CacheTopologyTest, ActiveModelTopologyWithoutDraftPreservesAllocation) {
    CacheConfig config;
    config.layer_num = 2;
    config.setTopology({makeGroup("full")}, {{0, {"full"}}, {1, {"full"}}});
    EXPECT_EQ(config.layerIdsForGroup("full"), config.moduleTopology(0).layerIdsForGroup("full"));
}

TEST(CacheTopologyTest, BindsSharedDraftTopologiesByModuleSlot) {
    CacheConfig config;
    config.layer_num          = 2;
    auto full_group           = makeGroup("full");
    auto swa_group            = makeGroup("swa", CacheGroupType::SWA);
    swa_group.policy.cp_slice = CpBlockSliceMode::EQUAL_BYTES;
    config.setTopology({full_group, swa_group}, {{0, {"full", "swa"}}, {1, {"full", "swa"}}});
    for (int i = 0; i < 3; ++i) {
        config.addDraftTopology({swa_group}, {{0, {"swa"}}});
    }

    const std::string draft_pool  = "mtp.1.swa";
    const std::string unused_pool = "mtp.2.swa";
    EXPECT_EQ(config.layerIdsForGroup("swa"), (std::vector<int>{0, 1}));
    EXPECT_EQ(config.layerIdsForGroup(draft_pool), (std::vector<int>{0}));
    EXPECT_EQ(config.group(draft_pool).module_id, 1u);
    EXPECT_EQ(config.group(unused_pool).module_id, 2u);
    EXPECT_EQ(config.group(unused_pool).spec->tag, "swa");
    EXPECT_EQ(config.moduleTopology(1).group(draft_pool).spec, config.moduleTopology(2).group(unused_pool).spec);
    EXPECT_EQ(config.layerIdsForGroup(unused_pool), (std::vector<int>{0}));
}

TEST(CacheTopologyTest, ActiveModelTopologyPreservesMultiLayerDraftModule) {
    CacheConfig config;
    config.layer_num = 2;
    config.setTopology({makeGroup("full")}, {{0, {"full"}}, {1, {"full"}}});
    config.addDraftTopology({makeGroup("full")}, {{0, {"full"}}, {1, {"full"}}, {2, {"full"}}});
    EXPECT_EQ(config.layer_all_num(), 5u);
}

}  // namespace
}  // namespace rtp_llm
