#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "gtest/gtest.h"

namespace rtp_llm {
std::shared_ptr<GenerateInput> tokenTestInput() {
    auto input             = std::make_shared<GenerateInput>();
    input->input_ids       = torch::tensor({1, 2}, torch::kInt32);
    input->generate_config = std::make_shared<GenerateConfig>();
    return input;
}
TEST(CompleteTokenIdsTest, ClampedSpeculativeRowsKeepOriginalStride) {
    CompleteTokenIds tokens(2, 2, 16, 1);
    tokens.init(tokenTestInput());
    int invalid = -1;
    ASSERT_TRUE(
        tokens.update(torch::tensor({{10, 11, 12}, {20, 21, 22}}, torch::kInt32), 0, 3, 2, 4, 100, false, 0, invalid));
    EXPECT_EQ(tokens.completeTokenIdsVec(0), std::vector<int>({1, 2, 10, 11}));
    EXPECT_EQ(tokens.completeTokenIdsVec(1), std::vector<int>({1, 2, 20, 21}));
    const auto time = tokens.firstTokenTimeUs();
    ASSERT_TRUE(tokens.update(torch::tensor({{13}, {23}}, torch::kInt32), 0, 1, 2, 4, 100, false, 0, invalid));
    EXPECT_EQ(tokens.seqLength(), 4);
    EXPECT_EQ(tokens.firstTokenTimeUs(), time);
}
TEST(CompleteTokenIdsTest, CompactBeamHistoryPreservesPromptOnExpansionAndReordering) {
    CompleteTokenIds tokens(1, 4, 16, 1);
    tokens.init(tokenTestInput());
    int invalid = -1;
    // A shorter prompt in the batch prevents the last input token being skipped.
    const auto first = torch::tensor({{2, 10}, {2, 11}}, torch::kInt32);
    ASSERT_TRUE(tokens.update(first, 0, 1, 2, 16, 100, true, 0, invalid, 1));
    // Next batch has equal prompt lengths. The two new rows inherit the prompt
    // while the selected parent order changes. Extra columns belong to longer streams.
    const auto second = torch::tensor({{11, 20, -1}, {10, 21, -1}, {11, 22, -1}, {10, 23, -1}}, torch::kInt32);
    ASSERT_TRUE(tokens.update(second, 0, 1, 2, 16, 100, true, 0, invalid, 2));
    for (int row = 0; row < 4; ++row) {
        EXPECT_EQ(tokens.completeTokenIdsVec(row), std::vector<int>({1, 2, row % 2 == 0 ? 11 : 10, 20 + row}));
    }
}
}  // namespace rtp_llm
