#include <vector>

#include "gtest/gtest.h"
#include "rtp_llm/cpp/config/MTPModelConfigHelper.h"

namespace rtp_llm {
namespace {

ModelConfig makeTestMtpConfig(int64_t num_layers) {
    ModelConfig cfg;
    cfg.num_layers = num_layers;
    for (int64_t layer = 0; layer < num_layers; ++layer) {
        KVCacheSpecDesc desc;
        desc.tag = "layer_" + std::to_string(layer);
        cfg.kv_cache_spec_descs.push_back({desc});
    }
    return cfg;
}

TEST(MTPModelConfigHelperTest, ResolveOptionsFromSpeculativeType) {
    const auto dspark = resolveMTPModulePlanOptions(SP_TYPE_DSPARK);
    EXPECT_TRUE(dspark.keep_full_model_config);
    EXPECT_FALSE(dspark.single_module_only);
    EXPECT_EQ(dspark.active_source_layer, 0u);

    const auto dflash = resolveMTPModulePlanOptions(SP_TYPE_DFLASH);
    EXPECT_TRUE(dflash.keep_full_model_config);
    EXPECT_FALSE(dflash.single_module_only);

    const auto eagle = resolveMTPModulePlanOptions(SP_TYPE_EAGLE);
    EXPECT_FALSE(eagle.keep_full_model_config);
    EXPECT_TRUE(eagle.single_module_only);

    const auto eagle3 = resolveMTPModulePlanOptions(SP_TYPE_EAGLE3);
    EXPECT_FALSE(eagle3.keep_full_model_config);
    EXPECT_TRUE(eagle3.single_module_only);

    const auto mtp = resolveMTPModulePlanOptions(SP_TYPE_MTP);
    EXPECT_FALSE(mtp.keep_full_model_config);
    EXPECT_FALSE(mtp.single_module_only);
}

TEST(MTPModelConfigHelperTest, KeepFullModelConfigPreservesAllLayers) {
    const auto           cfg = makeTestMtpConfig(5);
    MTPModulePlanOptions options;
    options.keep_full_model_config = true;

    const auto plan = buildMTPModuleConfigPlan(cfg, /*weight_count=*/5, /*gen_num_per_cycle=*/4, options);
    ASSERT_EQ(plan.source_layer_indices, (std::vector<size_t>{0}));
    ASSERT_EQ(plan.module_configs.size(), 1u);
    EXPECT_EQ(plan.module_configs[0].num_layers, 5);
    EXPECT_EQ(plan.module_configs[0].kv_cache_spec_descs.size(), 5u);
}

TEST(MTPModelConfigHelperTest, SingleWeightReusesSourceZeroAcrossCycle) {
    const auto cfg  = makeTestMtpConfig(1);
    const auto plan = buildMTPModuleConfigPlan(cfg, /*weight_count=*/1, /*gen_num_per_cycle=*/3, SP_TYPE_MTP);
    EXPECT_EQ(plan.source_layer_indices, (std::vector<size_t>{0, 0, 0}));
    ASSERT_EQ(plan.module_configs.size(), 3u);
    for (const auto& mod_cfg : plan.module_configs) {
        EXPECT_EQ(mod_cfg.num_layers, 1);
        ASSERT_EQ(mod_cfg.kv_cache_spec_descs.size(), 1u);
        EXPECT_EQ(mod_cfg.kv_cache_spec_descs[0][0].tag, "layer_0");
    }
}

TEST(MTPModelConfigHelperTest, MultiWeightCapsByGenNumPerCycleAndSharesActiveLayout) {
    const auto cfg  = makeTestMtpConfig(4);
    const auto plan = buildMTPModuleConfigPlan(cfg, /*weight_count=*/4, /*gen_num_per_cycle=*/2, SP_TYPE_MTP);
    EXPECT_EQ(plan.source_layer_indices, (std::vector<size_t>{0, 1}));
    ASSERT_EQ(plan.module_configs.size(), 2u);
    for (const auto& mod_cfg : plan.module_configs) {
        EXPECT_EQ(mod_cfg.num_layers, 1);
        ASSERT_EQ(mod_cfg.kv_cache_spec_descs.size(), 1u);
        EXPECT_EQ(mod_cfg.kv_cache_spec_descs[0][0].tag, "layer_0");
    }
}

TEST(MTPModelConfigHelperTest, SingleModuleOnlyHonorsActiveSourceLayer) {
    const auto           cfg = makeTestMtpConfig(3);
    MTPModulePlanOptions options;
    options.single_module_only  = true;
    options.active_source_layer = 2;

    const auto plan = buildMTPModuleConfigPlan(cfg, /*weight_count=*/3, /*gen_num_per_cycle=*/3, options);
    EXPECT_EQ(plan.source_layer_indices, (std::vector<size_t>{2}));
    ASSERT_EQ(plan.module_configs.size(), 1u);
    EXPECT_EQ(plan.module_configs[0].num_layers, 1);
    EXPECT_EQ(plan.module_configs[0].kv_cache_spec_descs[0][0].tag, "layer_2");
}

TEST(MTPModelConfigHelperTest, HybridAttentionTypesAreSlicedToActiveLayer) {
    auto cfg                                          = makeTestMtpConfig(2);
    cfg.hybrid_attention_config.hybrid_attention_types = {
        HybridAttentionType::NONE,
        HybridAttentionType::LINEAR,
    };
    MTPModulePlanOptions options;
    options.single_module_only  = true;
    options.active_source_layer = 1;

    const auto plan = buildMTPModuleConfigPlan(cfg, /*weight_count=*/2, /*gen_num_per_cycle=*/1, options);
    ASSERT_EQ(plan.module_configs.size(), 1u);
    EXPECT_EQ(plan.module_configs[0].hybrid_attention_config.hybrid_attention_types,
              (std::vector<HybridAttentionType>{HybridAttentionType::LINEAR}));
}

TEST(MTPModelConfigHelperTest, RejectsInvalidWeightCountAndOutOfRangeActiveLayer) {
    const auto cfg = makeTestMtpConfig(2);
    EXPECT_THROW(buildMTPModuleConfigPlan(cfg, /*weight_count=*/0, /*gen_num_per_cycle=*/1, SP_TYPE_MTP),
                 std::exception);

    MTPModulePlanOptions options;
    options.active_source_layer = 2;
    EXPECT_THROW(buildMTPModuleConfigPlan(cfg, /*weight_count=*/2, /*gen_num_per_cycle=*/1, options), std::exception);
}

}  // namespace
}  // namespace rtp_llm
