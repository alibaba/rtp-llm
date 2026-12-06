#include "gtest/gtest.h"

#include "rtp_llm/cpp/cache/CacheGroupType.h"

namespace rtp_llm::test {
namespace {

CacheGroupPolicy policyOf(CacheGroupType type, bool reuse = true) {
    auto policy                = defaultCacheGroupPolicy(type);
    policy.enable_prefix_reuse = reuse;
    return policy;
}

}  // namespace

TEST(CacheGroupPublicationTest, PublishesReusableFullAndSwaGroups) {
    EXPECT_TRUE(cacheGroupPublishesEvents(policyOf(CacheGroupType::FULL)));
    EXPECT_FALSE(cacheGroupPublishesEvents(policyOf(CacheGroupType::FULL, false)));
    EXPECT_TRUE(cacheGroupPublishesEvents(policyOf(CacheGroupType::LINEAR)));
    EXPECT_TRUE(cacheGroupPublishesEvents(policyOf(CacheGroupType::SWA)));
    EXPECT_FALSE(cacheGroupPublishesEvents(policyOf(CacheGroupType::LINEAR, false)));
    EXPECT_FALSE(cacheGroupPublishesEvents(policyOf(CacheGroupType::SWA, false)));
}

TEST(CacheGroupPublicationTest, MutableChunkStateIsPublishedOnlyAtConclusion) {
    auto       packed_state = policyOf(CacheGroupType::SWA);
    const auto compressed   = policyOf(CacheGroupType::FULL);

    for (const auto slice : {CpBlockSliceMode::EQUAL_BYTES, CpBlockSliceMode::PAYLOAD_BYTES}) {
        packed_state.cp_slice = slice;
        EXPECT_TRUE(deferCacheStorePublicationForChunk(packed_state, true, false, true));
        EXPECT_TRUE(deferCacheStorePublicationForChunk(packed_state, true, true, true));
        EXPECT_FALSE(deferCacheStorePublicationForChunk(packed_state, true, false, false));
        EXPECT_FALSE(deferCacheStorePublicationForChunk(packed_state, false, true, true));
        EXPECT_FALSE(deferCacheStorePublicationForChunk(packed_state, false, false, true));
    }
    EXPECT_FALSE(deferCacheStorePublicationForChunk(compressed, true, false, true));
    EXPECT_TRUE(deferCacheStorePublicationForChunk(policyOf(CacheGroupType::LINEAR), true, true));
    EXPECT_FALSE(deferCacheStorePublicationForChunk(policyOf(CacheGroupType::LINEAR), false, true));
}

TEST(CacheGroupPublicationTest, SelectsEveryEligibleGroupInOrder) {
    const std::vector<CacheGroupPolicy> policies({
        policyOf(CacheGroupType::FULL),
        policyOf(CacheGroupType::SWA),
        policyOf(CacheGroupType::FULL, false),
        policyOf(CacheGroupType::FULL),
        policyOf(CacheGroupType::LINEAR),
    });
    std::vector<size_t>                 selected;
    for (size_t gid = 0; gid < policies.size(); ++gid) {
        if (cacheGroupPublishesEvents(policies[gid])) {
            selected.push_back(gid);
        }
    }
    EXPECT_EQ((std::vector<size_t>{0, 1, 3, 4}), selected);
}

}  // namespace rtp_llm::test
