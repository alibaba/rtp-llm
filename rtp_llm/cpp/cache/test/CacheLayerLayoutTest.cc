#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <torch/extension.h>

#include "rtp_llm/cpp/cache/BufferTypes.h"
#include "rtp_llm/cpp/cache/MHAKVCacheSpec.h"

namespace rtp_llm {
namespace {

GroupBase makeLayoutGroup(std::string tag) {
    auto spec                       = std::make_shared<MHAKVCacheSpec>();
    spec->tag                       = tag;
    spec->seq_size_per_block        = 512;
    spec->kernel_seq_size_per_block = 128;

    GroupBase group;
    group.tag    = std::move(tag);
    group.spec   = std::move(spec);
    group.policy = defaultCacheGroupPolicy(CacheGroupType::FULL);
    return group;
}

CacheLayerLayout makeLayerLayout(size_t layer_count, const std::vector<int>& active_layers, int value) {
    std::vector<BlockBufferPtrInfo> layers(layer_count);
    for (int layer_id : active_layers) {
        layers[static_cast<size_t>(layer_id)].kv_addr = torch::full({2, 8}, value, torch::kInt32);
    }
    return CacheLayerLayout(std::move(layers));
}

TEST(CacheLayerLayoutTest, SingleGroupCoversAllLayersAndTagMatchesLayerApi) {
    auto topology = CacheTopology::create({makeLayoutGroup("full")}, {{0, {"full"}}, {1, {"full"}}, {2, {"full"}}});
    GroupedCacheLayerLayout::GroupLayouts groups;
    groups.emplace("full", makeLayerLayout(3, {0, 1, 2}, 7));
    GroupedCacheLayerLayout layout(topology, std::move(groups));

    EXPECT_FALSE(layout.group("full").empty());
    ASSERT_EQ(layout.group("full").size(), 3u);
    for (size_t i = 0; i < layout.group("full").size(); ++i) {
        EXPECT_TRUE(layout.group("full").hasLayer(i));
    }
    EXPECT_EQ(layout.at("full", 1).kv_addr[0][0].item<int>(), 7);
    EXPECT_EQ(layout.at(1).kv_addr.data_ptr(), layout.at("full", 1).kv_addr.data_ptr());
}

TEST(CacheLayerLayoutTest, SupportsOneGroupPerLayerAndOneToManyTopology) {
    auto topology =
        CacheTopology::create({makeLayoutGroup("a"), makeLayoutGroup("b")}, {{0, {"a"}}, {1, {"b"}}, {2, {"a", "b"}}});
    GroupedCacheLayerLayout::GroupLayouts groups;
    groups.emplace("a", makeLayerLayout(3, {0, 2}, 1));
    groups.emplace("b", makeLayerLayout(3, {1, 2}, 2));
    GroupedCacheLayerLayout layout(topology, std::move(groups));

    EXPECT_TRUE(layout.group("a").hasLayer(0));
    EXPECT_FALSE(layout.group("a").hasLayer(1));
    EXPECT_TRUE(layout.group("a").hasLayer(2));
    EXPECT_FALSE(layout.group("b").hasLayer(0));
    EXPECT_TRUE(layout.group("b").hasLayer(1));
    EXPECT_TRUE(layout.group("b").hasLayer(2));
    EXPECT_EQ(layout.at(0).kv_addr.data_ptr(), layout.at("a", 0).kv_addr.data_ptr());
    EXPECT_EQ(layout.at(1).kv_addr.data_ptr(), layout.at("b", 1).kv_addr.data_ptr());
    EXPECT_ANY_THROW(layout.at(2));
}

TEST(CacheLayerLayoutTest, GroupIdentitySelectsSameBuffersAcrossTopologyOrders) {
    GroupedCacheLayerLayout::GroupLayouts groups;
    groups.emplace("a", makeLayerLayout(3, {0, 2}, 11));
    groups.emplace("b", makeLayerLayout(3, {1, 2}, 22));
    const std::vector<LayerBase> layers{{0, {"a"}}, {1, {"b"}}, {2, {"a", "b"}}};
    auto                         first    = CacheTopology::create({makeLayoutGroup("a"), makeLayoutGroup("b")}, layers);
    auto                         reversed = CacheTopology::create({makeLayoutGroup("b"), makeLayoutGroup("a")}, layers);
    GroupedCacheLayerLayout      first_layout(first, groups);
    GroupedCacheLayerLayout      reversed_layout(reversed, groups);

    EXPECT_EQ(first_layout.at("a", 2).kv_addr.data_ptr(), reversed_layout.at("a", 2).kv_addr.data_ptr());
    EXPECT_EQ(first_layout.at("b", 2).kv_addr.data_ptr(), reversed_layout.at("b", 2).kv_addr.data_ptr());
    EXPECT_NE(reversed_layout.at("a", 2).kv_addr.data_ptr(), reversed_layout.at("b", 2).kv_addr.data_ptr());
    EXPECT_EQ(reversed_layout.at("a", 2).kv_addr[0][0].item<int>(), 11);
    EXPECT_EQ(reversed_layout.at("b", 2).kv_addr[0][0].item<int>(), 22);
    EXPECT_FALSE(reversed_layout.at("a", 1).kv_addr.defined());
    EXPECT_FALSE(reversed_layout.at("b", 0).kv_addr.defined());
    EXPECT_ANY_THROW(reversed_layout.at("missing", 2));
    EXPECT_ANY_THROW(reversed_layout.at(2));
}

TEST(CacheLayerLayoutTest, EmptyPlaceholderAndActiveProjection) {
    auto topology =
        CacheTopology::create({makeLayoutGroup("active"), makeLayoutGroup("mtp")}, {{0, {"active"}}, {1, {"active"}}});
    GroupedCacheLayerLayout::GroupLayouts groups;
    groups.emplace("active", makeLayerLayout(2, {0, 1}, 1));
    groups.emplace("mtp", makeLayerLayout(2, {}, 0));
    GroupedCacheLayerLayout layout(topology, std::move(groups));

    EXPECT_TRUE(layout.group("mtp").empty());
    EXPECT_FALSE(layout.group("mtp").hasLayer(0));
    EXPECT_FALSE(layout.group("mtp").hasLayer(1));

    std::vector<BlockBufferPtrInfo> projected_layers(1);
    projected_layers[0] = layout.at("active", 1);
    CacheLayerLayout projected(std::move(projected_layers));
    EXPECT_FALSE(projected.empty());
    ASSERT_EQ(projected.size(), 1u);
    EXPECT_TRUE(projected.hasLayer(0));
}

TEST(CacheLayerLayoutTest, InvalidTagAndLayerFailFast) {
    auto                                  topology = CacheTopology::create({makeLayoutGroup("full")}, {{0, {"full"}}});
    GroupedCacheLayerLayout::GroupLayouts groups;
    groups.emplace("full", makeLayerLayout(1, {0}, 1));
    GroupedCacheLayerLayout layout(topology, std::move(groups));

    EXPECT_ANY_THROW(layout.group("missing"));
    EXPECT_ANY_THROW(layout.at("missing", 0));
    EXPECT_ANY_THROW(layout.group("full").at(1));
    EXPECT_ANY_THROW(layout.group("full").hasLayer(1));
}

}  // namespace
}  // namespace rtp_llm
