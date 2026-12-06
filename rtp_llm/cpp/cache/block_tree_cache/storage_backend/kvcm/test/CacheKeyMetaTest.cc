#include <gtest/gtest.h>

#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm/CacheKeyMeta.h"

namespace rtp_llm::kvcm {

TEST(CacheKeyMetaTest, ReturnsOnlyTheAdoptedSuffixAndPreservesUnknown) {
    using O = CacheBlockOrigin;
    const std::vector<O> origins{O::Prefill, O::Decode, O::Unknown, O::Prefill};
    const auto wire = encodeCacheKeyMetas(origins, 3);
    EXPECT_EQ(wire, (std::vector<std::string>{"P", "D", ""}));
    EXPECT_EQ(decodeCacheKeyMetas(wire, 1, 2), (std::vector<O>{O::Decode, O::Unknown}));
    EXPECT_TRUE(decodeCacheKeyMetas(wire, 2, 3).empty());
    EXPECT_EQ(decodeCacheKeyMetas({"future", "PD", "P"}, 0, 3),
              (std::vector<O>{O::Unknown, O::Unknown, O::Prefill}));
}

TEST(CacheKeyMetaTest, DecodeRepublishKeepsPriorOriginsAndOwnsTheBlockItCompletes) {
    using O = CacheBlockOrigin;
    // The first four tokens came from an earlier Decode. Prefill computed
    // through token count ten. Decode finished the third four-token block.
    CacheHandoffOrigins handoff{10, CacheReuseOriginPrefix{4, 4, std::string(1, char(O::Decode))}, {}};
    std::vector<O> origins;
    for (size_t i = 0; i < 3; ++i) origins.push_back(handoff.origin(i, 4));
    const auto wire = encodeCacheKeyMetas(origins, 3);
    EXPECT_EQ(wire, (std::vector<std::string>{"D", "P", "D"}));
    const auto counts = countBlockOrigins(decodeCacheKeyMetas(wire, 0, 3), 4, 12);
    EXPECT_EQ(counts.prefill, 4);
    EXPECT_EQ(counts.decode, 8);
    EXPECT_EQ(counts.unknown, 0);
}

}  // namespace rtp_llm::kvcm
