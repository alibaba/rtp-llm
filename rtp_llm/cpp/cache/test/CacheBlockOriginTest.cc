#include "rtp_llm/cpp/cache/CacheBlockOrigin.h"
#include <gtest/gtest.h>

namespace rtp_llm {
TEST(CacheBlockOriginTest, AttributesCrossingBlockToDecode) {
    EXPECT_EQ(blockComputeOrigin(0, 4, 6), CacheBlockOrigin::Prefill);
    EXPECT_EQ(blockComputeOrigin(1, 4, 6), CacheBlockOrigin::Decode);
    EXPECT_EQ(blockComputeOrigin(1, 4, 8), CacheBlockOrigin::Prefill);
    EXPECT_EQ(blockComputeOrigin(1, 4, -1), CacheBlockOrigin::Unknown);
}

TEST(CacheBlockOriginTest, CountsOnlyAdoptedBlocksAndPreservesUnknown) {
    using Origin = CacheBlockOrigin;
    const std::vector<Origin> origins{Origin::Prefill, Origin::Decode, Origin::Unknown, Origin::Decode};
    const auto prefix = countBlockOrigins(origins, 4, 8);
    EXPECT_EQ(prefix.prefill, 4);
    EXPECT_EQ(prefix.decode, 4);
    EXPECT_EQ(prefix.unknown, 0);
    const auto all = countBlockOrigins(origins, 4, 20);
    EXPECT_EQ(all.prefill, 4);
    EXPECT_EQ(all.decode, 8);
    EXPECT_EQ(all.unknown, 8);
}
}  // namespace rtp_llm
