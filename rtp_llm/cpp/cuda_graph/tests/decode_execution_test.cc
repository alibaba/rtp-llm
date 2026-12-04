#include "rtp_llm/cpp/cuda_graph/decode_execution.h"

#include <gtest/gtest.h>

namespace rtp_llm {
namespace {

const std::vector<int> kBuckets{1, 2, 4, 8};

TEST(DecodeExecutionTest, AbsentDecisionPreservesLegacyBucketSelection) {
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, std::nullopt, 1, 3, std::nullopt), 4);
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, std::nullopt, 1, 8, std::nullopt), 8);
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, std::nullopt, 1, 9, std::nullopt), std::nullopt);
}

TEST(DecodeExecutionTest, ExplicitGraphUsesTheAgreedBucketOnly) {
    const auto            phase = DecodeExecutionPhase::TARGET_VERIFY;
    const DecodeExecution execution{DecodeExecutionMode::GRAPH, phase, 8, 4};
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, phase, 4, 1, execution), 8);
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, phase, 4, 8, execution), 8);
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, phase, 4, 9, execution), std::nullopt);
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, phase, 4, 0, execution), std::nullopt);

    const DecodeExecution missing_bucket{DecodeExecutionMode::GRAPH, phase, 3, 4};
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, phase, 4, 1, missing_bucket), std::nullopt);
}

TEST(DecodeExecutionTest, ExplicitGraphRequiresMatchingPhaseAndWidth) {
    const auto            phase = DecodeExecutionPhase::DSPARK_PROPOSAL;
    const DecodeExecution execution{DecodeExecutionMode::GRAPH, phase, 4, 3};
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, phase, 3, 1, execution), 4);
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, DecodeExecutionPhase::DSPARK_COMMIT, 3, 1, execution), std::nullopt);
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, phase, 4, 1, execution), std::nullopt);
}

TEST(DecodeExecutionTest, ExplicitModeAndRunnerOptInAreRequiredTogether) {
    const auto            phase = DecodeExecutionPhase::TARGET;
    const DecodeExecution execution{DecodeExecutionMode::EAGER, phase, 1, 1};
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, phase, 1, 1, execution), std::nullopt);
    const DecodeExecution graph_execution{DecodeExecutionMode::GRAPH, phase, 1, 1};
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, std::nullopt, 1, 1, graph_execution), std::nullopt);
    EXPECT_EQ(selectDecodeGraphBucket(kBuckets, phase, 1, 1, std::nullopt), std::nullopt);
}

TEST(DecodeExecutionTest, DecodePhaseInputHiddensRequirement) {
    EXPECT_TRUE(decodePhaseRequiresInputHiddens(DecodeExecutionPhase::MTP_DRAFT));
    EXPECT_TRUE(decodePhaseRequiresInputHiddens(DecodeExecutionPhase::MTP_COMMIT));
    EXPECT_FALSE(decodePhaseRequiresInputHiddens(DecodeExecutionPhase::TARGET));
    EXPECT_FALSE(decodePhaseRequiresInputHiddens(DecodeExecutionPhase::TARGET_VERIFY));
    EXPECT_FALSE(decodePhaseRequiresInputHiddens(DecodeExecutionPhase::DSPARK_PROPOSAL));
    EXPECT_TRUE(decodePhaseRequiresInputHiddens(DecodeExecutionPhase::DSPARK_COMMIT));
}

}  // namespace
}  // namespace rtp_llm
