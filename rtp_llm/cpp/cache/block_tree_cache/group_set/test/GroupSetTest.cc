#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/DeviceHostCopyGeometry.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/test/PerRankBlockTransferEngineTestUtils.h"

namespace rtp_llm {
namespace {

using block_transfer_engine_test::makeTestDevicePool;
using block_transfer_engine_test::makeTestGroupBase;
using block_transfer_engine_test::makeTestGroupSet;
using block_transfer_engine_test::makeTestTopology;
using block_transfer_engine_test::makeHostPool;

block_transfer_engine_test::TestGroupConfig makeGroupBase(std::vector<int> layer_ids, bool reusable = true) {
    auto policy                = defaultCacheGroupPolicy(CacheGroupType::FULL);
    policy.enable_prefix_reuse = reusable;
    return makeTestGroupBase(std::move(policy), std::move(layer_ids), 64, 16);
}

MultiNodeResource makeTwoNodeDeviceResource(BlockIdxType first, BlockIdxType second) {
    return MultiNodeResource{0, Tier::DEVICE, {{nullptr, {first}}, {nullptr, {second}}}};
}

TEST(GroupSetTest, StoresOrderedTagMembershipAndLogicalPayload) {
    const auto topology = makeTestTopology({makeGroupBase({0, 1}), makeGroupBase({0})});
    const auto pool_a   = makeTestDevicePool({{80, 16}, {96, 24}}, 4, "group_set_a");
    const auto pool_b   = makeTestDevicePool({{128, 32}}, 4, "group_set_b");

    const auto group_set = makeTestGroupSet(3, topology, {"group1", "group0"}, {pool_b, pool_a});

    EXPECT_EQ(group_set->groupSetId(), 3u);
    EXPECT_EQ(group_set->groupTags(), (std::vector<std::string>{"group1", "group0"}));
    for (const auto& [group, layers] : group_set->members()) {
        EXPECT_EQ(group.spec, topology->group(group.tag).spec);
        EXPECT_EQ(layers, topology->layerIdsForGroup(group.tag));
    }
    EXPECT_EQ(group_set->devicePools(), (std::vector<DeviceBlockPoolPtr>{pool_b, pool_a}));
    EXPECT_EQ(group_set->payloadBytes(), 3u * (64u + 16u));
    EXPECT_EQ(group_set->groupType(), CacheGroupType::FULL);
}

TEST(GroupSetTest, UsesPlannedBackingLayoutWithoutRecomputingStorage) {
    const auto topology = makeTestTopology({makeGroupBase({0, 1})});
    auto       group    = std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{}, nullptr, nullptr);
    group->initialize(0,
                      block_transfer_engine_test::makeTestMembers(*topology, {"group0"}),
                      BackingLayout{4096, 4112, 8192, true},
                      0);
    EXPECT_TRUE(group->usesPhysicalPayloadGeometry());
    EXPECT_TRUE(group->crcEnabled());
    EXPECT_EQ(group->payloadBytes(), 4096u);
    EXPECT_EQ(group->storageBytes(), 4112u);
    EXPECT_EQ(group->evictionBlockBytes(), 0u);

    group->initialize(
        0, block_transfer_engine_test::makeTestMembers(*topology, {"group0"}), BackingLayout{0, 176, 4096, true}, 8192);
    EXPECT_FALSE(group->usesPhysicalPayloadGeometry());
    EXPECT_TRUE(group->crcEnabled());
    EXPECT_EQ(group->payloadBytes(), 160u);
    EXPECT_EQ(group->storageBytes(), 176u);
    EXPECT_EQ(group->evictionBlockBytes(), 8192u);

    group->initialize(0, block_transfer_engine_test::makeTestMembers(*topology, {"group0"}), {}, 0);
    EXPECT_FALSE(group->usesPhysicalPayloadGeometry());
    EXPECT_FALSE(group->crcEnabled());
    EXPECT_EQ(group->payloadBytes(), 160u);
    EXPECT_EQ(group->storageBytes(), 160u);

    group->initialize(0,
                      block_transfer_engine_test::makeTestMembers(*topology, {"group0"}),
                      BackingLayout{4096, 4096, 4096, false},
                      0);
    EXPECT_TRUE(group->usesPhysicalPayloadGeometry());
    EXPECT_FALSE(group->crcEnabled());
    EXPECT_EQ(group->storageBytes(), 4096u);
}

TEST(GroupSetTest, DeviceIndexSkipsPoolsWithoutLocalLayers) {
    const auto model_topology = makeTestTopology({makeGroupBase({1}), makeGroupBase({0})});
    const auto stage_topology = CacheTopology::create(model_topology->groups(), {model_topology->layer(0)});

    auto config                  = std::make_shared<DeviceBlockPoolConfig>();
    config->physical_block_count = stage_topology->group("group0").block_num;
    config->allocate_storage     = false;
    const auto unbacked_pool     = std::make_shared<DeviceBlockPool>(config);
    ASSERT_TRUE(unbacked_pool->init());
    const auto unbacked_group = makeTestGroupSet(0, stage_topology, {"group0"}, {unbacked_pool});
    EXPECT_EQ(getLocalDeviceIndex(*unbacked_group), -1);

    const auto local_pool  = makeTestDevicePool({{64, 16}}, stage_topology->group("group1").block_num - 1, "local");
    const auto mixed_group = makeTestGroupSet(0, stage_topology, {"group0", "group1"}, {unbacked_pool, local_pool});
    EXPECT_EQ(getLocalDeviceIndex(*mixed_group), local_pool->deviceIndex());
    EXPECT_TRUE(isPlainDeviceTransferGroup(*mixed_group));
}

TEST(GroupSetTest, CopyGeometryPreservesFullLogicalBlocksAndPhysicalLayers) {
    const auto topology      = makeTestTopology({makeGroupBase({0, 2}), makeGroupBase({1})});
    const auto pool          = makeTestDevicePool({{64, 16}, {64, 16}}, 4, "group_set_copy_geometry");
    auto       group         = makeTestGroupSet(0, topology, {"group0"}, {pool});
    const auto logical_tiles = getDeviceHostCopyTiles(*group, {1});
    ASSERT_EQ(logical_tiles.size(), 4u);
    const std::vector<size_t> logical_sizes{64, 16, 64, 16};
    const std::vector<size_t> logical_offsets{0, 64, 80, 144};
    for (size_t i = 0; i < logical_tiles.size(); ++i) {
        const auto& tile = logical_tiles[i];
        EXPECT_EQ(tile.buffer.size_bytes, logical_sizes[i]);
        EXPECT_EQ(tile.host_offset, logical_offsets[i]);
        EXPECT_EQ(tile.member_group_id, 0u);
        EXPECT_EQ(tile.local_layer_index, i / 2);
        EXPECT_EQ(tile.buffer.addr, pool->convertIndexToBuffer(i / 2, 1)[i % 2].addr);
    }

    const auto physical_pool  = makeTestDevicePool({{80, 16}, {96, 24}}, 4, "group_set_physical_copy_geometry");
    const auto physical_group = makeTestGroupSet(0, topology, {"group0"}, {physical_pool}, nullptr, nullptr, true, 216);
    const auto physical_tiles = getDeviceHostCopyTiles(*physical_group, {1});
    ASSERT_EQ(physical_tiles.size(), 4u);
    const std::vector<size_t> physical_sizes{80, 16, 96, 24};
    const std::vector<size_t> physical_offsets{0, 80, 96, 192};
    for (size_t i = 0; i < physical_tiles.size(); ++i) {
        const auto& tile = physical_tiles[i];
        EXPECT_EQ(tile.buffer.size_bytes, physical_sizes[i]);
        EXPECT_EQ(tile.host_offset, physical_offsets[i]);
        EXPECT_EQ(tile.member_group_id, 0u);
        EXPECT_EQ(tile.local_layer_index, i / 2);
        EXPECT_EQ(tile.buffer.addr, physical_pool->convertIndexToBuffer(i / 2, 1)[i % 2].addr);
    }
}

TEST(GroupSetTest, OwnsMemberGeometryAfterTopologyIsReleased) {
    auto                               topology      = makeTestTopology({makeGroupBase({0})});
    std::weak_ptr<const CacheTopology> weak_topology = topology;
    const auto                         pool          = makeTestDevicePool({{64, 16}}, 4, "group_set_topology_lifetime");
    auto                               group         = makeTestGroupSet(0, topology, {"group0"}, {pool});
    const auto                         spec          = topology->group("group0").spec;

    topology.reset();

    EXPECT_TRUE(weak_topology.expired());
    EXPECT_EQ(group->members().front().first.spec, spec);
    EXPECT_EQ(group->members().front().second, (std::vector<int>{0}));
}

TEST(GroupSetTest, ForwardsTreeReferencesToDevicePools) {
    const auto topology = makeTestTopology({makeGroupBase({0}), makeGroupBase({1})});
    const auto pool_a   = makeTestDevicePool({{64, 16}}, 4, "group_set_tree_ref_a");
    const auto pool_b   = makeTestDevicePool({{64, 16}}, 4, "group_set_tree_ref_b");
    const auto group    = makeTestGroupSet(0, topology, {"group0", "group1"}, {pool_a, pool_b});
    const auto block_a  = pool_a->malloc();
    const auto block_b  = pool_b->malloc();
    ASSERT_TRUE(block_a.has_value());
    ASSERT_TRUE(block_b.has_value());

    MultiNodeResource resource;
    resource.tier = Tier::DEVICE;
    resource.node_blocks.push_back({nullptr, {*block_a, *block_b}});

    group->referenceBlocks(resource, BlockTreeRefType::LOAD);
    EXPECT_EQ(pool_a->refCount(*block_a), 1u);
    EXPECT_EQ(pool_b->refCount(*block_b), 1u);
    EXPECT_EQ(pool_a->treeRefCount(*block_a), 1u);
    EXPECT_EQ(pool_b->treeRefCount(*block_b), 1u);

    group->unreferenceBlocks(resource, BlockTreeRefType::LOAD);
    EXPECT_FALSE(pool_a->isAllocated(*block_a));
    EXPECT_FALSE(pool_b->isAllocated(*block_b));
}

TEST(GroupSetTest, BatchTreeReferencesGroupResourcesAndNotifyEachPoolOnce) {
    using namespace block_transfer_engine_test;
    const auto                               topology = makeTestTopology({makeGroupBase({0}), makeGroupBase({1})});
    std::vector<GroupSetPtr>                 groups;
    std::vector<std::shared_ptr<IBlockPool>> pools;
    std::vector<MultiNodeResource>           resources;
    for (size_t group_id = 0; group_id < 2; ++group_id) {
        auto first  = makeTestDevicePool({{64, 16}}, 3, "batch_first");
        auto second = makeTestDevicePool({{64, 16}}, 3, "batch_second");
        auto host   = makeHostPool(160, 3);
        auto disk   = makeDiskPool(160, 3, "/tmp", std::make_unique<StatusDiskBlockIO>(DiskBlockIOStatus::OK));
        groups.push_back(makeTestGroupSet(group_id, topology, {"group0", "group1"}, {first, second}, host, disk));
        pools.insert(pools.end(), {first, second, host, disk});
        const auto first_blocks  = first->malloc(3).value();
        const auto second_blocks = second->malloc(3).value();
        const auto host_blocks   = host->malloc(3).value();
        const auto disk_blocks   = disk->malloc(3).value();
        for (size_t i = 0; i < 3; ++i) {
            appendBlocks(resources, group_id, Tier::HOST, {host_blocks[i]});
            appendBlocks(resources, group_id, Tier::DEVICE, {first_blocks[i], second_blocks[i]});
            appendBlocks(resources, group_id, Tier::DISK, {disk_blocks[i]});
        }
    }
    referenceBlocks(groups, resources, BlockTreeRefType::LOAD);
    std::vector<size_t> notifications(pools.size(), 0);
    for (size_t i = 0; i < pools.size(); ++i) {
        EXPECT_EQ(pools[i]->referencedBlocksNum(BlockTreeRefType::LOAD), 3u);
        pools[i]->setCapacityChangeCallback([&, i] { ++notifications[i]; });
    }
    unreferenceBlocks(groups, resources, BlockTreeRefType::LOAD);
    for (size_t i = 0; i < pools.size(); ++i) {
        EXPECT_EQ(pools[i]->referencedBlocksNum(BlockTreeRefType::LOAD), 0u);
        EXPECT_EQ(notifications[i], 1u);
        pools[i]->setCapacityChangeCallback({});
    }
}

TEST(GroupSetTest, BatchReferencesPreserveRepeatedBlocksInEachPool) {
    for (bool tree_refs : {false, true}) {
        const auto topology = makeTestTopology({makeGroupBase({0}), makeGroupBase({1})});
        auto       first    = makeTestDevicePool({{64, 16}}, 2, "repeated_first");
        auto       second   = makeTestDevicePool({{64, 16}}, 3, "repeated_second");
        auto       host     = makeHostPool(160, 2);
        auto       group    = makeTestGroupSet(0, topology, {"group0", "group1"}, {first, second}, host);
        const auto a        = first->malloc(2).value();
        const auto b        = second->malloc(3).value();
        const auto h        = tree_refs ? host->malloc(2).value() : BlockIdList{};
        std::vector<MultiNodeResource> resources;
        appendBlocks(resources, 0, Tier::DEVICE, {a[0], b[0]});
        appendBlocks(resources, 0, Tier::DEVICE, {a[1], b[1]});
        appendBlocks(resources, 0, Tier::DEVICE, {a[0], b[2]});
        if (tree_refs) {
            appendBlocks(resources, 0, Tier::HOST, {h[0]});
            appendBlocks(resources, 0, Tier::HOST, {h[1]});
            appendBlocks(resources, 0, Tier::HOST, {h[0]});
            referenceBlocks({group}, resources, BlockTreeRefType::LOAD);
            EXPECT_EQ(first->treeRefCount(a[0]), 2u);
            EXPECT_EQ(first->treeRefCount(a[1]), 1u);
            EXPECT_EQ(host->treeRefCount(h[0]), 2u);
            EXPECT_EQ(host->treeRefCount(h[1]), 1u);
            unreferenceBlocks({group}, resources, BlockTreeRefType::LOAD);
            EXPECT_FALSE(host->isAllocated(h[0]));
            EXPECT_FALSE(host->isAllocated(h[1]));
        } else {
            referenceBlocks({group}, resources);
            EXPECT_EQ(first->refCount(a[0]), 2u);
            EXPECT_EQ(first->refCount(a[1]), 1u);
            unreferenceBlocks({group}, resources);
        }
        for (auto block : a)
            EXPECT_FALSE(first->isAllocated(block));
        for (auto block : b)
            EXPECT_FALSE(second->isAllocated(block));
    }
}

TEST(GroupSetTest, RejectsEmptyDuplicateAndMisalignedMembership) {
    const auto topology = makeTestTopology({makeGroupBase({0}), makeGroupBase({1})});
    const auto pool_a   = makeTestDevicePool({{64, 16}}, 4, "group_set_validate_a");
    const auto pool_b   = makeTestDevicePool({{64, 16}}, 4, "group_set_validate_b");

    EXPECT_ANY_THROW(std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pool_a}, nullptr, nullptr)
                         ->initialize(0, {}, {}, 0));
    EXPECT_ANY_THROW(
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pool_a, pool_b}, nullptr, nullptr)
            ->initialize(0, block_transfer_engine_test::makeTestMembers(*topology, {"group0", "group0"}), {}, 0));
    EXPECT_ANY_THROW(
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{pool_a}, nullptr, nullptr)
            ->initialize(0, block_transfer_engine_test::makeTestMembers(*topology, topology->groupTags()), {}, 0));
}

TEST(GroupSetTest, ReleasesLowerTierTreeReferencesInBatch) {
    const auto topology    = makeTestTopology({makeGroupBase({0})});
    const auto device_pool = makeTestDevicePool({{64, 16}}, 2, "group_set_batch_release_device");
    const auto host_pool   = makeHostPool(/*payload_bytes=*/80, /*usable_count=*/2);
    const auto group       = makeTestGroupSet(0, topology, {"group0"}, {device_pool}, host_pool);
    const auto blocks      = host_pool->malloc(2);
    ASSERT_TRUE(blocks.has_value());
    ASSERT_EQ(blocks->size(), 2u);
    host_pool->incTreeRef(*blocks, BlockTreeRefType::EVICT);
    ASSERT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 2u);

    group->unreferenceBlocks(Tier::HOST, *blocks, BlockTreeRefType::EVICT);

    EXPECT_EQ(host_pool->freeBlocksNum(), 2u);
    EXPECT_EQ(host_pool->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
}

TEST(GroupSetTest, BatchOuterReferenceRejectsInvalidTailWithoutMutatingPrefix) {
    const auto topology = makeTestTopology({makeGroupBase({0})});
    const auto pool     = makeTestDevicePool({{64, 16}}, 4, "group_set_batch_outer_inc");
    const auto group    = makeTestGroupSet(0, topology, {"group0"}, {pool});
    const auto blocks   = pool->malloc(2);
    ASSERT_TRUE(blocks.has_value());
    pool->incRef(blocks->back());
    pool->decRef(blocks->back());

    EXPECT_ANY_THROW(group->referenceBlocks(makeTwoNodeDeviceResource(blocks->front(), blocks->back())));

    EXPECT_EQ(pool->refCount(blocks->front()), 0u);
    EXPECT_EQ(pool->referencedBlocksNum(), 0u);
    if (pool->refCount(blocks->front()) == 0) {
        pool->incRef(blocks->front());
        pool->decRef(blocks->front());
    } else {
        pool->decRef(blocks->front());
    }
}

TEST(GroupSetTest, BatchOuterUnreferenceRejectsInvalidTailWithoutMutatingPrefix) {
    const auto topology = makeTestTopology({makeGroupBase({0})});
    const auto pool     = makeTestDevicePool({{64, 16}}, 4, "group_set_batch_outer_dec");
    const auto group    = makeTestGroupSet(0, topology, {"group0"}, {pool});
    const auto blocks   = pool->malloc(2);
    ASSERT_TRUE(blocks.has_value());
    pool->incRef(blocks->front());

    EXPECT_ANY_THROW(group->unreferenceBlocks(makeTwoNodeDeviceResource(blocks->front(), blocks->back())));

    EXPECT_TRUE(pool->isAllocated(blocks->front()));
    if (pool->isAllocated(blocks->front())) {
        EXPECT_EQ(pool->refCount(blocks->front()), 1u);
        pool->decRef(blocks->front());
    }
    pool->incRef(blocks->back());
    pool->decRef(blocks->back());
}

TEST(GroupSetTest, BatchTreeReferenceRejectsInvalidTailWithoutMutatingPrefix) {
    const auto topology = makeTestTopology({makeGroupBase({0})});
    const auto pool     = makeTestDevicePool({{64, 16}}, 4, "group_set_batch_tree_inc");
    const auto group    = makeTestGroupSet(0, topology, {"group0"}, {pool});
    const auto blocks   = pool->malloc(2);
    ASSERT_TRUE(blocks.has_value());
    pool->incRef(blocks->back());
    pool->decRef(blocks->back());

    EXPECT_ANY_THROW(
        group->referenceBlocks(makeTwoNodeDeviceResource(blocks->front(), blocks->back()), BlockTreeRefType::CACHE));

    EXPECT_EQ(pool->refCount(blocks->front()), 0u);
    EXPECT_EQ(pool->treeRefCount(blocks->front()), 0u);
    if (pool->treeRefCount(blocks->front()) == 0) {
        pool->incRef(blocks->front());
        pool->decRef(blocks->front());
    } else {
        pool->decTreeRef(blocks->front(), BlockTreeRefType::CACHE);
    }
}

TEST(GroupSetTest, BatchTreeUnreferenceRejectsInvalidTailWithoutMutatingPrefix) {
    const auto topology = makeTestTopology({makeGroupBase({0})});
    const auto pool     = makeTestDevicePool({{64, 16}}, 4, "group_set_batch_tree_dec");
    const auto group    = makeTestGroupSet(0, topology, {"group0"}, {pool});
    const auto blocks   = pool->malloc(2);
    ASSERT_TRUE(blocks.has_value());
    pool->incTreeRef(blocks->front(), BlockTreeRefType::CACHE);
    pool->incTreeRef(blocks->back(), BlockTreeRefType::LOAD);

    EXPECT_ANY_THROW(
        group->unreferenceBlocks(makeTwoNodeDeviceResource(blocks->front(), blocks->back()), BlockTreeRefType::CACHE));

    EXPECT_TRUE(pool->isAllocated(blocks->front()));
    if (pool->isAllocated(blocks->front())) {
        EXPECT_EQ(pool->treeRefCount(blocks->front()), 1u);
        pool->decTreeRef(blocks->front(), BlockTreeRefType::CACHE);
    }
    pool->decTreeRef(blocks->back(), BlockTreeRefType::LOAD);
}

}  // namespace
}  // namespace rtp_llm
