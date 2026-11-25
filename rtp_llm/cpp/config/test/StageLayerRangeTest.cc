#include "gtest/gtest.h"

#include "rtp_llm/cpp/config/StageLayerRange.h"

namespace rtp_llm {

TEST(StageLayerRangeTest, UsesConfiguredCountsAndGlobalLayerIds) {
    ParallelismConfig config;
    config.pp_size               = 3;
    config.pp_stage_layer_counts = {2, 3, 3};

    const StageLayerRange expected[] = {{0, 2}, {2, 3}, {5, 3}};
    for (int64_t stage = 0; stage < 3; ++stage) {
        const auto range = stageLayerRange(config, stage, 8);
        EXPECT_EQ(range.begin, expected[stage].begin);
        EXPECT_EQ(range.size, expected[stage].size);
        EXPECT_EQ(range.end(), expected[stage].end());
    }
}

TEST(StageLayerRangeTest, SingleStageIgnoresPartitionCounts) {
    ParallelismConfig config;
    config.pp_stage_layer_counts = {2, 5};

    const auto range = stageLayerRange(config, 0, 8);
    EXPECT_EQ(range.begin, 0u);
    EXPECT_EQ(range.size, 8u);
    EXPECT_EQ(range.end(), 8u);
}

TEST(StageLayerRangeTest, DraftHasLocalLayersOnlyOnLastStage) {
    ParallelismConfig config;
    config.pp_size               = 3;
    config.pp_stage_layer_counts = {2, 3, 2};

    for (int64_t rank = 0; rank < config.pp_size; ++rank) {
        config.pp_rank    = rank;
        const auto main   = stageLayerRange(config, rank, 7);
        const auto ranges = ppStageModuleLayerRanges(config, 7, 3);
        ASSERT_EQ(ranges.size(), 2u);
        EXPECT_EQ(ranges[0].begin, main.begin);
        EXPECT_EQ(ranges[0].size, main.size);
        EXPECT_EQ(ranges[1].begin, 0u);
        EXPECT_EQ(ranges[1].size, rank == 2 ? 3u : 0u);
    }
}

TEST(StageLayerRangeTest, SingleStageDistinguishesAbsentAndLocalDraft) {
    const ParallelismConfig config;
    EXPECT_EQ(ppStageModuleLayerRanges(config, 7).size(), 1u);
    const auto ranges = ppStageModuleLayerRanges(config, 7, 3);
    ASSERT_EQ(ranges.size(), 2u);
    EXPECT_EQ(ranges[0].size, 7u);
    EXPECT_EQ(ranges[1].size, 3u);
    EXPECT_ANY_THROW(ppStageModuleLayerRanges(config, 7, -1));
}

}  // namespace rtp_llm
