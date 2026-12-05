#include <gtest/gtest.h>

#include <numeric>
#include <vector>

#include "rtp_llm/cpp/cuda_graph/mtp_draft_prefill_padding_offset.h"

namespace rtp_llm {
namespace {

// Exact index equations from prefill_fused_rope_kvcache.cu.
void verifyPrefillKernelMapping(const std::vector<int32_t>& input_lengths,
                                const std::vector<int32_t>& padding_offset,
                                int                         tokens_per_bs,
                                int                         graph_token_capacity,
                                int                         expected_tail_batch,
                                int                         expected_tail_seq) {
    int token_idx = 0;
    for (int batch_idx = 0; batch_idx < static_cast<int>(input_lengths.size()); ++batch_idx) {
        for (int seq_idx = 0; seq_idx < input_lengths[batch_idx]; ++seq_idx) {
            const int tgt = token_idx + padding_offset[token_idx];
            EXPECT_GE(tgt, 0);
            EXPECT_EQ(tgt / tokens_per_bs, batch_idx) << "live token_idx=" << token_idx;
            EXPECT_EQ(tgt % tokens_per_bs, seq_idx) << "live token_idx=" << token_idx;
            ++token_idx;
        }
    }
    for (; token_idx < graph_token_capacity; ++token_idx) {
        const int tgt = token_idx + padding_offset[token_idx];
        EXPECT_GE(tgt, 0);
        EXPECT_EQ(tgt / tokens_per_bs, expected_tail_batch) << "tail token_idx=" << token_idx;
        EXPECT_EQ(tgt % tokens_per_bs, expected_tail_seq) << "tail token_idx=" << token_idx;
    }
}

TEST(MtpDraftPrefillPaddingOffsetTest, RequestLaneSentinelMapsLiveAndTailForBucket8) {
    constexpr int kTokensPerBs = 4;
    constexpr int kBucket      = 8;
    constexpr int kGraphBatch  = 2;

    // Reproduce the exact wm226 failure sequence:
    // 1. A larger bucket (bucket=16, rows=4) populates high offsets into the
    //    shared buffer (slots 3..6 = 9).
    // 2. bucket=8, rows=2 runs with tokens=5 ([4, 1], [3, 2], [2, 3], [1, 4]).
    // 3. bucket=8, rows=2 shrinks to tokens=3 ([2, 1], [1, 2]) and tokens=2 ([1, 1]).
    std::vector<int32_t> shared_padding(16, -1);

    const std::vector<int32_t> large_lengths{1, 1, 1, 4};
    ASSERT_TRUE(prepareMtpDraftPrefillPaddingOffset(large_lengths.data(),
                                                    large_lengths.size(),
                                                    shared_padding.data(),
                                                    shared_padding.size(),
                                                    4,
                                                    4,
                                                    kTokensPerBs,
                                                    7,
                                                    16));
    verifyPrefillKernelMapping(large_lengths, shared_padding, kTokensPerBs, 16, 4, 0);
    EXPECT_EQ(shared_padding[3], 9);

    for (const std::vector<int32_t>& lengths : {
             std::vector<int32_t>{4, 1},
             std::vector<int32_t>{3, 2},
             std::vector<int32_t>{2, 3},
             std::vector<int32_t>{1, 4},
             std::vector<int32_t>{2, 1},
             std::vector<int32_t>{1, 2},
             std::vector<int32_t>{1, 1},
             std::vector<int32_t>{4, 4},
         }) {
        const int live_tokens = std::accumulate(lengths.begin(), lengths.end(), 0);
        ASSERT_TRUE(prepareMtpDraftPrefillPaddingOffset(lengths.data(),
                                                        lengths.size(),
                                                        shared_padding.data(),
                                                        kBucket,
                                                        static_cast<int>(lengths.size()),
                                                        kGraphBatch,
                                                        kTokensPerBs,
                                                        live_tokens,
                                                        kBucket));
        verifyPrefillKernelMapping(lengths, shared_padding, kTokensPerBs, kBucket, kGraphBatch, 0);
    }
}

TEST(MtpDraftPrefillPaddingOffsetTest, RejectsInvalidMetadata) {
    std::vector<int32_t> lengths{2, 1};
    std::vector<int32_t> padding(8, -1);

    EXPECT_FALSE(prepareMtpDraftPrefillPaddingOffset(lengths.data(), 2, padding.data(), 8, 0, 2, 4, 3, 8));
    EXPECT_FALSE(prepareMtpDraftPrefillPaddingOffset(lengths.data(), 2, padding.data(), 8, 3, 2, 4, 3, 8));
    EXPECT_FALSE(prepareMtpDraftPrefillPaddingOffset(lengths.data(), 2, padding.data(), 8, 2, 2, 4, 4, 8));
    EXPECT_FALSE(prepareMtpDraftPrefillPaddingOffset(lengths.data(), 2, padding.data(), 7, 2, 2, 4, 3, 8));
    EXPECT_FALSE(prepareMtpDraftPrefillPaddingOffset(lengths.data(), 1, padding.data(), 8, 2, 2, 4, 3, 8));

    lengths = {5, 1};
    EXPECT_FALSE(prepareMtpDraftPrefillPaddingOffset(lengths.data(), 2, padding.data(), 8, 2, 2, 4, 6, 8));

    lengths = {-1, 2};
    EXPECT_FALSE(prepareMtpDraftPrefillPaddingOffset(lengths.data(), 2, padding.data(), 8, 2, 2, 4, 1, 8));
}

TEST(MtpDraftPrefillPaddingOffsetTest, PackedGuardFallsBackOnTailOrStrideMismatch) {
    // Regression case: lengths [1, 4], stride 4, bucket 8 would otherwise route
    // tail tokens 5..7 into request 1's live Q/KV positions 1..3.
    const std::vector<int32_t> tail_case{1, 4};
    EXPECT_FALSE(canRunPackedMtpDraftPrefillWithCapturedStride(tail_case.data(), tail_case.size(), 2, 4, 5, 8));

    // Zero tail, but live stride 2 != captured stride 4.
    const std::vector<int32_t> stride_mismatch{2, 2};
    EXPECT_FALSE(
        canRunPackedMtpDraftPrefillWithCapturedStride(stride_mismatch.data(), stride_mismatch.size(), 2, 4, 4, 4));

    // Sum matches batch * stride, but individual lengths violate captured stride.
    const std::vector<int32_t> uneven_lengths{5, 3};
    EXPECT_FALSE(
        canRunPackedMtpDraftPrefillWithCapturedStride(uneven_lengths.data(), uneven_lengths.size(), 2, 4, 8, 8));

    // Exact full-stride batches with zero tail are safe to replay in-graph.
    const std::vector<int32_t> full_two{4, 4};
    EXPECT_TRUE(canRunPackedMtpDraftPrefillWithCapturedStride(full_two.data(), full_two.size(), 2, 4, 8, 8));

    const std::vector<int32_t> full_one{4};
    EXPECT_TRUE(canRunPackedMtpDraftPrefillWithCapturedStride(full_one.data(), full_one.size(), 1, 4, 4, 4));

    // Device-resident input_lengths (nullptr host pointer) still rejects tails and batch*stride mismatches.
    EXPECT_FALSE(canRunPackedMtpDraftPrefillWithCapturedStride(nullptr, 0, 2, 4, 5, 8));
    EXPECT_FALSE(canRunPackedMtpDraftPrefillWithCapturedStride(nullptr, 0, 2, 4, 4, 4));
    EXPECT_TRUE(canRunPackedMtpDraftPrefillWithCapturedStride(nullptr, 0, 2, 4, 8, 8));
}

}  // namespace
}  // namespace rtp_llm
