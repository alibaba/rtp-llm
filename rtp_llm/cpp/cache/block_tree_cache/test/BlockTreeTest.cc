#include <gtest/gtest.h>

#include <array>

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTree.h"
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadOperation.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/LinearGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/SWAGroupSet.h"

namespace rtp_llm {
namespace {

std::vector<GroupSetPtr> makeGroupSets(size_t count) {
    std::vector<GroupSetPtr> group_sets;
    group_sets.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        group_sets.push_back(std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr));
    }
    block_tree_cache_test::prepareGroupSetsForTest(group_sets);
    return group_sets;
}

std::vector<GroupSetPtr> makeFullSwaGroupSets() {
    std::vector<GroupSetPtr> group_sets{
        std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr),
        std::make_shared<SWAGroupSet>(
            128,
            64,
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(1)},
            nullptr,
            nullptr),
    };
    block_tree_cache_test::prepareGroupSetsForTest(group_sets);
    return group_sets;
}

// Helper: create complete Device resources for every GroupSet on every node.
std::vector<std::vector<GroupSetResource>> make2DResources(int group_count, int path_len, BlockIdxType start_block) {
    std::vector<std::vector<GroupSetResource>> resources(static_cast<size_t>(path_len));
    for (int i = 0; i < path_len; ++i) {
        resources[i].resize(static_cast<size_t>(group_count));
        for (int group_set_id = 0; group_set_id < group_count; ++group_set_id) {
            resources[i][group_set_id].device_blocks = {static_cast<BlockIdxType>(start_block + i)};
        }
    }
    return resources;
}

// Helper: create 2D resources with one empty GroupSetResource per node.
std::vector<std::vector<GroupSetResource>> makeEmpty2DResources(int path_len) {
    return std::vector<std::vector<GroupSetResource>>(static_cast<size_t>(path_len), std::vector<GroupSetResource>(1));
}

TreeNode* insertAndGetNode(BlockTree&                                        tree,
                           const CacheKeysType&                              cache_keys,
                           const std::vector<std::vector<GroupSetResource>>& resources) {
    BlockTreeInsertResult result =
        tree.insertNode(cache_keys, resources, /*collect_path=*/false, /*is_resident=*/false);
    return result.inserted_nodes.back();
}

std::vector<GroupSetPtr> makeLowerTierFullGroupSets(size_t count) {
    std::vector<GroupSetPtr> groups;
    for (size_t index = 0; index < count; ++index) {
        groups.push_back(std::make_shared<FullGroupSet>(
            std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(index)},
            block_tree_cache_test::makeHostPool(1, 8),
            block_tree_cache_test::makeDiskPool(1, 8, std::make_unique<block_tree_cache_test::MemoryDiskBlockIO>())));
    }
    block_tree_cache_test::prepareGroupSetsForTest(groups);
    return groups;
}

BlockTreeInsertResult insertLowerTierPrefix(BlockTree& tree, const CacheKeysType& keys, Tier tier) {
    std::vector<std::vector<GroupSetResource>> resources(keys.size(),
                                                         std::vector<GroupSetResource>(tree.groupSets().size()));
    for (size_t group_id = 0; group_id < tree.groupSets().size(); ++group_id) {
        const auto blocks = tree.groupSets()[group_id]->allocateBlocks(keys.size(), tier, BlockTreeRefType::EVICT);
        RTP_LLM_CHECK(blocks.has_value());
        for (size_t index = 0; index < keys.size(); ++index) {
            resources[index][group_id].setBlocks(tier, {(*blocks)[index]});
        }
    }
    auto result = tree.insertNode(keys, resources, true, false);
    for (size_t index = 0; index < keys.size(); ++index) {
        for (size_t group_id = 0; group_id < tree.groupSets().size(); ++group_id) {
            tree.groupSets()[group_id]->unreferenceBlocks(
                tier, resources[index][group_id].getBlocks(tier), BlockTreeRefType::EVICT);
        }
    }
    return result;
}

class ResidentBlockTreeTest: public ::testing::Test {
protected:
    void SetUp() override {
        std::vector<GroupSetPtr> groups{
            std::make_shared<FullGroupSet>(
                std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(0)}, nullptr, nullptr),
            std::make_shared<SWAGroupSet>(
                128,
                64,
                std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(1)},
                nullptr,
                nullptr),
            std::make_shared<LinearGroupSet>(
                std::vector<DeviceBlockPoolPtr>{block_tree_cache_test::makeStructuralDevicePool(2)}, nullptr, nullptr),
        };
        block_tree_cache_test::prepareGroupSetsForTest(groups);
        tree_ = std::make_unique<BlockTree>(std::move(groups));
    }

    std::unique_ptr<BlockTree> tree_;
};

TEST_F(ResidentBlockTreeTest, NewResidentPrefixIsContinuousAndOrdinaryInsertCannotClearIt) {
    const BlockTreeInsertResult resident =
        tree_->insertNode({100, 200}, make2DResources(3, 2, 10), /*collect_path=*/true, /*is_resident=*/true);
    ASSERT_EQ(resident.path.size(), 2u);
    EXPECT_EQ(resident.newly_resident_nodes, resident.path);
    EXPECT_EQ(resident.accepted_resource_count, 6u);
    EXPECT_EQ(resident.resident_prefix_length, 2u);
    for (TreeNode* node : resident.path) {
        EXPECT_TRUE(node->is_resident);
        EXPECT_FALSE(tree_->isRemovable(node));
    }

    const BlockTreeInsertResult ordinary =
        tree_->insertNode({100, 200, 300}, make2DResources(3, 3, 20), /*collect_path=*/true, /*is_resident=*/false);
    ASSERT_EQ(ordinary.path.size(), 3u);
    EXPECT_TRUE(ordinary.newly_resident_nodes.empty());
    EXPECT_TRUE(ordinary.path[0]->is_resident);
    EXPECT_TRUE(ordinary.path[1]->is_resident);
    EXPECT_FALSE(ordinary.path[2]->is_resident);
    EXPECT_EQ(ordinary.path[0]->group_set_resources[0].device_blocks, (BlockIndicesType{10}));
}

TEST_F(ResidentBlockTreeTest, RepeatedResidentInsertCountsAlreadyResidentPrefix) {
    const BlockTreeInsertResult first = tree_->insertNode({100, 200}, make2DResources(3, 2, 10), false, true);
    ASSERT_EQ(first.resident_prefix_length, 2u);
    const BlockTreeInsertResult repeated = tree_->insertNode({100, 200}, make2DResources(3, 2, 20), false, true);
    EXPECT_EQ(repeated.resident_prefix_length, 2u);
    EXPECT_TRUE(repeated.newly_resident_nodes.empty());
}

TEST_F(ResidentBlockTreeTest, BusyGroupStopsResidentRegistrationBeforeThatNode) {
    for (size_t group_set_id = 0; group_set_id < 3; ++group_set_id) {
        for (GroupSetTransferState state :
             {GroupSetTransferState::LOAD_PENDING, GroupSetTransferState::LOADING, GroupSetTransferState::EVICTING}) {
            const CacheKeyType root_key =
                100 + static_cast<CacheKeyType>(group_set_id) * 10 + static_cast<CacheKeyType>(state);
            const CacheKeysType         keys{root_key, 200, 300};
            const BlockTreeInsertResult seed =
                tree_->insertNode(keys, make2DResources(3, 3, 10), /*collect_path=*/true, /*is_resident=*/false);
            ASSERT_EQ(seed.path.size(), 3u);
            GroupSetResource& busy = seed.path[1]->group_set_resources[group_set_id];
            busy.transfer_state    = state;
            block_tree_cache_detail::ScopeRollback restore(
                [&busy]() { busy.transfer_state = GroupSetTransferState::IDLE; });
            const BlockTreeInsertResult resident =
                tree_->insertNode(keys, make2DResources(3, 3, 20), /*collect_path=*/true, /*is_resident=*/true);
            EXPECT_EQ(resident.newly_resident_nodes.size(), 1u);
            EXPECT_EQ(resident.resident_prefix_length, 1u);
            EXPECT_EQ(resident.path.size(), 1u);
            EXPECT_TRUE(seed.path[0]->is_resident);
            EXPECT_FALSE(seed.path[1]->is_resident);
            EXPECT_FALSE(seed.path[2]->is_resident);
        }
    }
}

TEST_F(ResidentBlockTreeTest, DetachedPrefixCannotBecomeResident) {
    const BlockTreeInsertResult seed =
        tree_->insertNode({100, 200}, make2DResources(3, 2, 10), /*collect_path=*/true, /*is_resident=*/false);
    ASSERT_EQ(seed.path.size(), 2u);
    GroupSetResource& detached = seed.path.front()->group_set_resources[1];
    detached.transfer_detached = true;
    block_tree_cache_detail::ScopeRollback restore([&detached]() { detached.transfer_detached = false; });
    const BlockTreeInsertResult            resident =
        tree_->insertNode({100, 200}, make2DResources(3, 2, 20), /*collect_path=*/false, /*is_resident=*/true);
    EXPECT_TRUE(resident.newly_resident_nodes.empty());
    EXPECT_EQ(resident.resident_prefix_length, 0u);
    EXPECT_FALSE(seed.path[0]->is_resident);
    EXPECT_FALSE(seed.path[1]->is_resident);
}

TEST(BlockTreeTest, EmptyTreeFindReturnsEmpty) {
    BlockTree tree(makeGroupSets(1));
    auto      result = tree.findNode({100, 200, 300});
    EXPECT_TRUE(result.empty());
}

TEST(BlockTreeTest, OwnsReusableGroupLocations) {
    auto topology = block_transfer_engine_test::makeTestTopology({block_transfer_engine_test::makeTestGroupBase(),
                                                                  block_transfer_engine_test::makeTestGroupBase(),
                                                                  block_transfer_engine_test::makeTestGroupBase()});
    std::vector<GroupSetPtr> group_sets{
        block_transfer_engine_test::makeTestGroupSet(0, topology, {"group0", "group2"}, {}),
        block_transfer_engine_test::makeTestGroupSet(1, topology, {"group1"}, {}),
    };

    BlockTree tree(std::move(group_sets));

    EXPECT_EQ(tree.reusableGroupCount(), 3u);

    const auto* group_0 = tree.reusableGroupLocation("group0");
    ASSERT_NE(group_0, nullptr);
    EXPECT_EQ(group_0->group_set_id, 0u);
    EXPECT_EQ(group_0->member_group_id, 0u);

    const auto* group_2 = tree.reusableGroupLocation("group2");
    ASSERT_NE(group_2, nullptr);
    EXPECT_EQ(group_2->group_set_id, 0u);
    EXPECT_EQ(group_2->member_group_id, 1u);

    const auto* group_1 = tree.reusableGroupLocation("group1");
    ASSERT_NE(group_1, nullptr);
    EXPECT_EQ(group_1->group_set_id, 1u);
    EXPECT_EQ(group_1->member_group_id, 0u);

    EXPECT_EQ(tree.reusableGroupLocation("missing"), nullptr);
}

TEST(BlockTreeTest, InsertSinglePath) {
    BlockTree     tree(makeGroupSets(1));
    CacheKeysType keys      = {100, 200, 300};
    auto          resources = make2DResources(1, 3, 42);

    TreeNode* leaf = insertAndGetNode(tree, keys, resources);
    ASSERT_NE(leaf, nullptr);
    EXPECT_EQ(leaf->cache_key, 300);
    EXPECT_EQ(leaf->group_set_resources[0].device_blocks[0], 44);  // start_block + 2
    EXPECT_EQ(tree.size(), 3u);                                    // 3 nodes created (not counting root)

    // Verify tree structure and per-node resources
    auto* root = tree.root();
    EXPECT_EQ(root->children.size(), 1u);
    auto* a = root->children.at(100);
    EXPECT_EQ(a->cache_key, 100);
    EXPECT_EQ(a->group_set_resources[0].device_blocks[0], 42);  // start_block + 0
    auto* b = a->children.at(200);
    EXPECT_EQ(b->cache_key, 200);
    EXPECT_EQ(b->group_set_resources[0].device_blocks[0], 43);  // start_block + 1
    auto* c = b->children.at(300);
    EXPECT_EQ(c->cache_key, 300);
    EXPECT_EQ(c, leaf);
}

TEST(BlockTreeTest, NewNodeImportsBlocksWithoutRuntimeState) {
    for (const Tier tier : {Tier::NONE, Tier::DEVICE, Tier::HOST, Tier::DISK}) {
        SCOPED_TRACE(tierName(tier));
        BlockTree                                  tree(makeLowerTierFullGroupSets(1));
        std::vector<std::vector<GroupSetResource>> resources(1, std::vector<GroupSetResource>(1));
        auto&                                      incoming = resources[0][0];
        incoming.device_blocks                              = {NULL_BLOCK_IDX};
        if (tier == Tier::DEVICE) {
            incoming.device_blocks = {10};
        } else if (tier != Tier::NONE) {
            const auto block = tree.groupSets()[0]->allocateSingleBlock(tier, BlockTreeRefType::EVICT);
            ASSERT_NE(block, NULL_BLOCK_IDX);
            incoming.setBlocks(tier, {block});
        }
        incoming.transfer_detached        = true;
        incoming.generation               = 7;
        incoming.eviction_access_seq      = 11;
        incoming.candidate_meta.hit_count = 13;
        incoming.load_operation           = block_tree_cache_test::makeLoadOperationForTest(Tier::HOST, 17);

        const auto result = tree.insertNode({100}, resources, false, false);
        ASSERT_EQ(result.inserted_nodes.size(), 1u);
        const auto& resource = result.inserted_nodes[0]->group_set_resources[0];
        EXPECT_EQ(resource.getTopTier(), tier);
        EXPECT_EQ(resource.getBlocks(tier), incoming.getBlocks(tier));
        EXPECT_EQ(resource.device_blocks, incoming.device_blocks);
        EXPECT_EQ(resource.host_block, incoming.host_block);
        EXPECT_EQ(resource.disk_block, incoming.disk_block);
        EXPECT_EQ(resource.transfer_state, GroupSetTransferState::IDLE);
        EXPECT_FALSE(resource.transfer_detached);
        EXPECT_EQ(resource.generation, 0u);
        EXPECT_EQ(resource.eviction_access_seq, 0u);
        EXPECT_EQ(resource.candidate_meta.hit_count, 0u);
        EXPECT_EQ(resource.load_operation, nullptr);
        EXPECT_TRUE(incoming.transfer_detached);
        EXPECT_NE(incoming.load_operation, nullptr);
        if (tier == Tier::HOST || tier == Tier::DISK) {
            tree.groupSets()[0]->unreferenceBlocks(tier, incoming.getBlocks(tier), BlockTreeRefType::EVICT);
        }
    }
}

TEST(BlockTreeTest, InsertForkPath) {
    BlockTree tree(makeGroupSets(1));

    // Insert root → 100 → 200 → 300
    tree.insertNode({100, 200, 300}, make2DResources(1, 3, 1), /*collect_path=*/false, /*is_resident=*/false);
    // Insert root → 100 → 200 → 400 (fork at 200)
    tree.insertNode({100, 200, 400}, make2DResources(1, 3, 10), /*collect_path=*/false, /*is_resident=*/false);
    // Insert root → 100 → 500 (fork at 100)
    tree.insertNode({100, 500}, make2DResources(1, 2, 20), /*collect_path=*/false, /*is_resident=*/false);

    EXPECT_EQ(tree.size(), 5u);  // 100, 200, 300, 400, 500

    auto* root = tree.root();
    auto* n100 = root->children.at(100);
    EXPECT_EQ(n100->children.size(), 2u);  // 200, 500
    auto* n200 = n100->children.at(200);
    EXPECT_EQ(n200->children.size(), 2u);  // 300, 400
}

TEST(BlockTreeTest, FindExistingPath) {
    BlockTree tree(makeGroupSets(1));
    tree.insertNode({100, 200, 300}, make2DResources(1, 3, 42), /*collect_path=*/false, /*is_resident=*/false);

    auto result = tree.findNode({100, 200, 300});
    ASSERT_EQ(result.size(), 3u);
    EXPECT_EQ(result.back()->cache_key, 300);
}

TEST(BlockTreeTest, FindPartialMatch) {
    BlockTree tree(makeGroupSets(1));
    tree.insertNode({100, 200, 300}, make2DResources(1, 3, 42), /*collect_path=*/false, /*is_resident=*/false);

    // Search for a longer path — only first 2 match
    auto result = tree.findNode({100, 200, 999});
    EXPECT_EQ(result.size(), 2u);
    ASSERT_FALSE(result.empty());
    EXPECT_EQ(result.back()->cache_key, 200);
}

TEST(BlockTreeTest, FindAllowsLoadingNode) {
    BlockTree tree(makeGroupSets(2));
    insertAndGetNode(tree, {100, 200, 300}, make2DResources(2, 3, 42));

    TreeNode* loading_node                              = tree.root()->children.at(100)->children.at(200);
    loading_node->group_set_resources[1].transfer_state = GroupSetTransferState::LOADING;

    const auto result = tree.findNode({100, 200, 300});
    ASSERT_EQ(result.size(), 3u);
    EXPECT_EQ(result.back(), tree.root()->children.at(100)->children.at(200)->children.at(300));
}

TEST(BlockTreeTest, FindTraversesBusyNodeAndItsDescendants) {
    // Transfer-state gating moved to the per-group MatchValidators: the tree
    // walk is purely topological and must not truncate at busy resources.
    for (GroupSetTransferState state : {GroupSetTransferState::EVICTING, GroupSetTransferState::LOAD_PENDING}) {
        BlockTree tree(makeGroupSets(1));
        tree.insertNode({100, 200, 300}, make2DResources(1, 3, 42), /*collect_path=*/false, /*is_resident=*/false);

        TreeNode* busy_node                              = tree.root()->children.at(100)->children.at(200);
        busy_node->group_set_resources[0].transfer_state = state;

        const auto result = tree.findNode({100, 200, 300});
        ASSERT_EQ(result.size(), 3u);
        EXPECT_EQ(result[1], busy_node);
        EXPECT_EQ(result.back(), busy_node->children.at(300));
    }
}

TEST(BlockTreeTest, FindEmptyKeys) {
    BlockTree tree(makeGroupSets(1));
    tree.insertNode({100}, make2DResources(1, 1, 1), /*collect_path=*/false, /*is_resident=*/false);

    auto result = tree.findNode({});
    EXPECT_TRUE(result.empty());
}

TEST(BlockTreeTest, RemoveLeafNode) {
    BlockTree tree(makeGroupSets(1));
    auto      resources = make2DResources(1, 3, 42);
    resources.back()[0].device_blocks.clear();
    tree.insertNode({100, 200, 300}, resources, /*collect_path=*/false, /*is_resident=*/false);
    EXPECT_EQ(tree.size(), 3u);

    auto result = tree.findNode({100, 200, 300});
    ASSERT_FALSE(result.empty());
    TreeNode* surviving_ancestor = tree.removeNodeAndEmptyAncestors(result.back());
    EXPECT_EQ(surviving_ancestor->cache_key, 200);
    EXPECT_EQ(tree.size(), 2u);

    auto result2 = tree.findNode({100, 200, 300});
    EXPECT_EQ(result2.size(), 2u);
    EXPECT_EQ(result2.back()->cache_key, 200);
}

TEST(BlockTreeTest, IsRemovableRequiresLeafWithRemovableGroupResources) {
    BlockTree                                  tree(makeGroupSets(2));
    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(2));
    TreeNode*                                  leaf = insertAndGetNode(tree, {100, 200}, resources);
    ASSERT_NE(leaf, nullptr);

    EXPECT_FALSE(tree.isRemovable(leaf->parent));
    EXPECT_TRUE(tree.isRemovable(leaf));

    leaf->group_set_resources[1].transfer_state = GroupSetTransferState::LOAD_PENDING;
    EXPECT_FALSE(tree.isRemovable(leaf));
}

TEST(BlockTreeTest, RemoveNodeAndEmptyAncestors) {
    BlockTree tree(makeGroupSets(1));
    TreeNode* leaf = insertAndGetNode(tree, {100, 200, 300}, makeEmpty2DResources(3));
    EXPECT_EQ(tree.size(), 3u);

    TreeNode* surviving_ancestor = tree.removeNodeAndEmptyAncestors(leaf);
    EXPECT_EQ(surviving_ancestor, tree.root());
    EXPECT_EQ(tree.size(), 0u);
}

TEST(BlockTreeTest, RemovePendingNodesReleasesAggregatedNonOwnerReferences) {
    BlockTree tree(makeGroupSets(1));
    TreeNode* node = insertAndGetNode(tree, {100}, makeEmpty2DResources(1));
    for (size_t i = 0; i < 3; ++i) {
        tree.referenceNodeForNonOwnerTransfer(node);
    }
    EXPECT_EQ(tree.removeNodeAndEmptyAncestors(node), tree.root());
    EXPECT_TRUE(tree.findNode({100}).empty());

    tree.removePendingNodes({{node, 2}});
    tree.removePendingNodes({{node, 0}});
    EXPECT_EQ(node->non_owner_transfer_ref_count, 1u);
    const auto blocked = tree.insertNode({100, 200}, makeEmpty2DResources(2), false, false);
    EXPECT_TRUE(blocked.inserted_nodes.empty());
    ASSERT_TRUE(blocked.hard_stop);

    tree.removePendingNodes({{node, 1}});
    EXPECT_EQ(tree.insertNode({100}, makeEmpty2DResources(1), false, false).inserted_nodes.size(), 1u);
}

TEST(BlockTreeTest, RemovingNonTailNodeUpdatesMovedNodeIndex) {
    BlockTree tree(makeGroupSets(1));
    TreeNode* node200 = insertAndGetNode(tree, {100, 200}, makeEmpty2DResources(2));
    TreeNode* node300 = insertAndGetNode(tree, {100, 300}, makeEmpty2DResources(2));
    TreeNode* node100 = node200->parent;

    ASSERT_NE(node100, nullptr);
    ASSERT_EQ(node100, node300->parent);
    EXPECT_EQ(node100->index, 0u);
    EXPECT_EQ(node200->index, 1u);
    EXPECT_EQ(node300->index, 2u);
    const auto before = tree.cacheKeys();
    EXPECT_EQ(before, (CacheKeysType{100, 200, 300}));

    EXPECT_EQ(tree.removeNodeAndEmptyAncestors(node200), node100);

    EXPECT_EQ(tree.size(), 2u);
    EXPECT_EQ(node300->index, 1u);
    EXPECT_EQ(node100->children.at(300), node300);
    EXPECT_EQ(tree.cacheKeys(), (CacheKeysType{100, 300}));
    EXPECT_EQ(before, (CacheKeysType{100, 200, 300}));

    TreeNode* reinserted = insertAndGetNode(tree, {100, 200}, makeEmpty2DResources(2));
    EXPECT_EQ(tree.cacheKeys(), (CacheKeysType{100, 300, 200}));
    EXPECT_EQ(tree.removeNodeAndEmptyAncestors(node300), node100);
    EXPECT_EQ(tree.cacheKeys(), (CacheKeysType{100, 200}));
    EXPECT_EQ(tree.removeNodeAndEmptyAncestors(reinserted), tree.root());
    EXPECT_TRUE(tree.cacheKeys().empty());
}

TEST(BlockTreeTest, RemoveNodeAndEmptyAncestorsStopsAtData) {
    BlockTree tree(makeGroupSets(1));
    tree.insertNode({100}, make2DResources(1, 1, 10), /*collect_path=*/false, /*is_resident=*/false);
    auto resources = make2DResources(1, 2, 20);
    resources[1][0].device_blocks.clear();
    TreeNode* leaf = insertAndGetNode(tree, {100, 200}, resources);

    TreeNode* surviving_ancestor = tree.removeNodeAndEmptyAncestors(leaf);

    auto result = tree.findNode({100});
    ASSERT_FALSE(result.empty());
    EXPECT_EQ(surviving_ancestor, result.back());
    EXPECT_EQ(tree.size(), 1u);
    auto check = tree.findNode({100});
    EXPECT_EQ(check.size(), 1u);
}

TEST(BlockTreeTest, RemoveNodeAndEmptyAncestorsReturnsFirstSurvivorAfterPruning) {
    BlockTree tree(makeGroupSets(1));
    tree.insertNode({100}, make2DResources(1, 1, 10), /*collect_path=*/false, /*is_resident=*/false);
    TreeNode* leaf = insertAndGetNode(tree, {100, 200, 300}, makeEmpty2DResources(3));
    ASSERT_NE(leaf, nullptr);

    TreeNode* surviving_ancestor = tree.removeNodeAndEmptyAncestors(leaf);

    auto node100 = tree.findNode({100});
    ASSERT_FALSE(node100.empty());
    EXPECT_EQ(surviving_ancestor, node100.back());
    EXPECT_EQ(surviving_ancestor->cache_key, 100);
    EXPECT_EQ(tree.size(), 1u);
}

TEST(BlockTreeTest, RepeatedInsertDoesNotDuplicate) {
    BlockTree tree(makeGroupSets(1));
    tree.insertNode({100, 200}, make2DResources(1, 2, 1), /*collect_path=*/false, /*is_resident=*/false);
    EXPECT_EQ(tree.size(), 2u);

    // Insert same path again — should reuse existing nodes
    tree.insertNode({100, 200}, make2DResources(1, 2, 50), /*collect_path=*/false, /*is_resident=*/false);
    EXPECT_EQ(tree.size(), 2u);

    // After Bug 3 fix: existing nodes are NOT overwritten.
    // Only newly created nodes get group_set_resources assigned.
    auto result = tree.findNode({100, 200});
    ASSERT_FALSE(result.empty());
    EXPECT_EQ(result.back()->group_set_resources[0].device_blocks[0], 2);  // original value (1+1)
}

TEST(BlockTreeTest, InsertEmptyKeys) {
    BlockTree                   tree(makeGroupSets(1));
    const BlockTreeInsertResult result = tree.insertNode({}, {}, /*collect_path=*/false, /*is_resident=*/false);
    EXPECT_TRUE(result.inserted_nodes.empty());
    EXPECT_TRUE(result.adopted_nodes.empty());
    EXPECT_EQ(result.accepted_resource_count, 0u);
    EXPECT_EQ(tree.size(), 0u);
}

TEST(BlockTreeTest, MultipleGroupSets) {
    BlockTree tree(makeGroupSets(3));  // 3 group sets

    // Create 2D resources for a single node with 3 group sets.
    std::vector<std::vector<GroupSetResource>> resources(1);
    resources[0].resize(3);
    resources[0][0].device_blocks = {10};
    resources[0][1].device_blocks = {20};
    resources[0][2].device_blocks = {30};

    TreeNode* leaf = insertAndGetNode(tree, {100}, resources);
    ASSERT_NE(leaf, nullptr);
    EXPECT_EQ(leaf->group_set_resources.size(), 3u);
    EXPECT_EQ(leaf->group_set_resources[0].device_blocks[0], 10);
    EXPECT_EQ(leaf->group_set_resources[1].device_blocks.size(), 1u);
    EXPECT_EQ(leaf->group_set_resources[2].device_blocks[0], 30);
}

// UT-1: Verify insertNode does not overwrite existing node's group_set_resources (Bug 3 fix)
TEST(BlockTreeTest, InsertDoesNotOverwriteExistingNodeResources) {
    BlockTree tree(makeGroupSets(1));

    // First insert: 100 -> 200, with device_blocks={42, 43}
    tree.insertNode({100, 200}, make2DResources(1, 2, 42), /*collect_path=*/false, /*is_resident=*/false);

    // Second insert: 100 -> 200 -> 300, with device_blocks={99, 100, 101}
    tree.insertNode({100, 200, 300}, make2DResources(1, 3, 99), /*collect_path=*/false, /*is_resident=*/false);

    // Verify: nodes 100 and 200 retain original values, only 300 gets new value
    auto result = tree.findNode({100, 200, 300});
    ASSERT_EQ(result.size(), 3u);
    EXPECT_EQ(result[0]->group_set_resources[0].device_blocks[0], 42);   // 100 unchanged
    EXPECT_EQ(result[1]->group_set_resources[0].device_blocks[0], 43);   // 200 unchanged
    EXPECT_EQ(result[2]->group_set_resources[0].device_blocks[0], 101);  // 300 new (99+2)
}

TEST(BlockTreeTest, InsertResultContainsCompletePathForDuplicateInsert) {
    BlockTree tree(makeGroupSets(1));
    tree.insertNode({100, 200}, make2DResources(1, 2, 10), /*collect_path=*/false, /*is_resident=*/false);
    const std::vector<TreeNode*> existing_path = tree.findNode({100, 200});

    const BlockTreeInsertResult result =
        tree.insertNode({100, 200}, make2DResources(1, 2, 20), /*collect_path=*/true, /*is_resident=*/false);

    EXPECT_TRUE(result.inserted_nodes.empty());
    EXPECT_TRUE(result.adopted_nodes.empty());
    ASSERT_EQ(result.path.size(), 2u);
    EXPECT_EQ(result.path[0], existing_path[0]);
    EXPECT_EQ(result.path[1], existing_path[1]);
}

TEST(BlockTreeTest, InsertDoesNotCollectPathWhenDisabled) {
    BlockTree tree(makeGroupSets(1));

    const BlockTreeInsertResult result =
        tree.insertNode({100, 200}, make2DResources(1, 2, 10), /*collect_path=*/false, /*is_resident=*/false);

    EXPECT_TRUE(result.path.empty());
}

TEST(BlockTreeTest, InsertFillsOnlyCompleteEmptyIdleGroupsOnExistingNode) {
    BlockTree                                  tree(makeGroupSets(2));
    std::vector<std::vector<GroupSetResource>> original(1, std::vector<GroupSetResource>(2));
    original[0][0].device_blocks = {10};
    original[0][1].device_blocks = {NULL_BLOCK_IDX};
    TreeNode* node               = insertAndGetNode(tree, {100}, original);
    ASSERT_NE(node, nullptr);

    std::vector<std::vector<GroupSetResource>> replacement(1, std::vector<GroupSetResource>(2));
    replacement[0][0].device_blocks = {20};
    replacement[0][1].device_blocks = {30};

    const BlockTreeInsertResult result =
        tree.insertNode({100}, replacement, /*collect_path=*/false, /*is_resident=*/false);
    EXPECT_TRUE(result.inserted_nodes.empty());
    ASSERT_EQ(result.adopted_nodes.size(), 1u);
    EXPECT_EQ(result.adopted_nodes[0].first, node);
    EXPECT_EQ(result.adopted_nodes[0].second, (std::vector<size_t>{1}));
    EXPECT_EQ(result.accepted_resource_count, 1u);
    EXPECT_EQ(node->group_set_resources[0].device_blocks, (BlockIndicesType{10}));
    EXPECT_EQ(node->group_set_resources[1].device_blocks, (BlockIndicesType{30}));
}

TEST(BlockTreeTest, InsertAggregatesAdoptedGroupSetsPerNode) {
    BlockTree                                  tree(makeGroupSets(2));
    std::vector<std::vector<GroupSetResource>> original(1, std::vector<GroupSetResource>(2));
    original[0][0].device_blocks = {NULL_BLOCK_IDX};
    original[0][1].device_blocks = {NULL_BLOCK_IDX};
    TreeNode* node               = insertAndGetNode(tree, {100}, original);

    std::vector<std::vector<GroupSetResource>> replacement(1, std::vector<GroupSetResource>(2));
    replacement[0][0].device_blocks = {20};
    replacement[0][1].device_blocks = {30};
    const BlockTreeInsertResult result =
        tree.insertNode({100}, replacement, /*collect_path=*/false, /*is_resident=*/false);

    ASSERT_EQ(result.adopted_nodes.size(), 1u);
    EXPECT_EQ(result.adopted_nodes[0].first, node);
    EXPECT_EQ(result.adopted_nodes[0].second, (std::vector<size_t>{0, 1}));
    EXPECT_EQ(result.accepted_resource_count, 2u);
}

TEST(BlockTreeTest, InsertReplacesIdleLowerTierFullResourcesAndKeepsSuffix) {
    for (Tier tier : {Tier::HOST, Tier::DISK}) {
        SCOPED_TRACE(tierName(tier));
        BlockTree  tree(makeLowerTierFullGroupSets(1));
        const auto original = insertLowerTierPrefix(tree, {100, 200}, tier);
        ASSERT_EQ(original.path.size(), 2u);
        IBlockPool* pool        = tier == Tier::HOST ? static_cast<IBlockPool*>(tree.groupSets()[0]->hostPool().get()) :
                                                       static_cast<IBlockPool*>(tree.groupSets()[0]->diskPool().get());
        const auto  first_block = original.path[0]->group_set_resources[0].getBlocks(tier).front();
        const auto  second_block = original.path[1]->group_set_resources[0].getBlocks(tier).front();
        ASSERT_TRUE(pool->canReclaimCacheBlock(first_block));
        ASSERT_TRUE(pool->canReclaimCacheBlock(second_block));

        const auto result = tree.insertNode({100, 200, 300}, make2DResources(1, 3, 20), true, false);

        EXPECT_FALSE(result.hard_stop);
        ASSERT_EQ(result.path.size(), 3u);
        EXPECT_EQ(result.path[0], original.path[0]);
        EXPECT_EQ(result.path[1], original.path[1]);
        EXPECT_EQ(result.path[1]->parent, original.path[0]);
        EXPECT_EQ(result.adopted_nodes.size(), 2u);
        ASSERT_EQ(result.inserted_nodes.size(), 1u);
        EXPECT_EQ(result.inserted_nodes[0]->cache_key, 300);
        EXPECT_EQ(result.accepted_resource_count, 3u);
        EXPECT_FALSE(pool->isAllocated(first_block));
        EXPECT_FALSE(pool->isAllocated(second_block));
        for (size_t index = 0; index < result.path.size(); ++index) {
            const auto& resource = result.path[index]->group_set_resources[0];
            EXPECT_TRUE(resource.isValidSteadyState());
            EXPECT_FALSE(resource.hasTier(tier));
            EXPECT_EQ(resource.device_blocks, (BlockIndicesType{static_cast<BlockIdxType>(20 + index)}));
            EXPECT_EQ(tree.groupSets()[0]->devicePools()[0]->treeRefCount(resource.device_blocks[0]), 1u);
        }
    }
}

TEST(BlockTreeTest, InsertReplacesIdleFrozenLowerTierWithoutReclaimingBacking) {
    for (Tier tier : {Tier::HOST, Tier::DISK}) {
        SCOPED_TRACE(tierName(tier));
        BlockTree   tree(makeLowerTierFullGroupSets(1));
        auto*       node  = insertLowerTierPrefix(tree, {100}, tier).path.front();
        const auto  block = node->group_set_resources[0].getBlocks(tier).front();
        IBlockPool* pool  = tier == Tier::HOST ? static_cast<IBlockPool*>(tree.groupSets()[0]->hostPool().get()) :
                                                 static_cast<IBlockPool*>(tree.groupSets()[0]->diskPool().get());
        pool->freezeBlock(block);
        // Main keeps FROZEN backing for the pool's lifetime, including after replacement.

        const auto result = tree.insertNode({100, 200}, make2DResources(1, 2, 20), true, false);

        EXPECT_FALSE(result.hard_stop);
        ASSERT_EQ(result.path.size(), 2u);
        EXPECT_EQ(result.accepted_resource_count, 2u);
        EXPECT_EQ(node->group_set_resources[0].device_blocks, (BlockIndicesType{20}));
        EXPECT_TRUE(pool->isAllocated(block));
        EXPECT_TRUE(pool->isFrozen(block));
        EXPECT_EQ(pool->treeRefCount(block), 1u);
        EXPECT_EQ(pool->referencedBlocksNum(BlockTreeRefType::CACHE), 0u);
        EXPECT_EQ(tree.groupSets()[0]->devicePools()[0]->treeRefCount(20), 1u);
    }
}

TEST(BlockTreeTest, ReplacedEvictionSourcesStayReferencedAcrossInsertExitPaths) {
    for (bool pending_suffix : {false, true}) {
        SCOPED_TRACE(pending_suffix);
        BlockTree                                  tree(makeLowerTierFullGroupSets(2));
        std::vector<std::vector<GroupSetResource>> resources(3, std::vector<GroupSetResource>(2));
        std::array<BlockIdList, 2>                 source_blocks;
        for (size_t group_id = 0; group_id < 2; ++group_id) {
            const auto blocks = tree.groupSets()[group_id]->allocateBlocks(2, Tier::HOST, BlockTreeRefType::EVICT);
            ASSERT_TRUE(blocks.has_value());
            source_blocks[group_id] = *blocks;
            resources[0][group_id].host_block = source_blocks[group_id][0];
            resources[1][group_id].host_block = source_blocks[group_id][1];
        }
        const auto original = tree.insertNode({100, 200, 300}, resources, true, false);
        ASSERT_EQ(original.path.size(), 3u);
        for (size_t group_id = 0; group_id < 2; ++group_id) {
            tree.groupSets()[group_id]->unreferenceBlocks(Tier::HOST, source_blocks[group_id], BlockTreeRefType::EVICT);
            for (size_t index = 0; index < 2; ++index) {
                original.path[index]->group_set_resources[group_id].transfer_state = GroupSetTransferState::EVICTING;
            }
        }
        TreeNode* last = original.path.back();
        if (pending_suffix) {
            tree.referenceNodeForNonOwnerTransfer(last);
            tree.removeNode(last);
        }

        const auto result = tree.insertNode({100, 200, 300}, make2DResources(2, 3, 20), false, false);
        EXPECT_EQ(result.revoked_evictions.size(), 4u);
        EXPECT_EQ(result.hard_stop, pending_suffix);

        for (size_t group_id = 0; group_id < 2; ++group_id) {
            const auto& group = tree.groupSets()[group_id];
            auto*       pool  = group->hostPool().get();
            EXPECT_EQ(pool->referencedBlocksNum(BlockTreeRefType::CACHE), 0u);
            EXPECT_EQ(pool->referencedBlocksNum(BlockTreeRefType::EVICT), 2u);
            for (size_t index = 0; index < 2; ++index) {
                const auto block = source_blocks[group_id][index];
                EXPECT_TRUE(pool->isAllocated(block));
                EXPECT_EQ(pool->treeRefCount(block), 1u);
                EXPECT_EQ(original.path[index]->group_set_resources[group_id].getTopTier(), Tier::DEVICE);
                group->unreferenceBlocks(Tier::HOST, {block}, BlockTreeRefType::EVICT);
                EXPECT_FALSE(pool->isAllocated(block));
            }
        }
        tree.removePendingNodes({{original.path[0], 2}, {original.path[1], 2}});
        if (pending_suffix) {
            tree.removePendingNodes({{last, 1}});
        }
    }
}

TEST(BlockTreeTest, InsertReplacesPendingLowerTierPrefixAndKeepsSourceLoadReference) {
    for (Tier tier : {Tier::HOST, Tier::DISK}) {
        BlockTree  tree(makeLowerTierFullGroupSets(1));
        const auto original    = insertLowerTierPrefix(tree, {100, 200}, tier);
        const auto first_block = original.path[0]->group_set_resources[0].getBlocks(tier).front();
        const auto block    = original.path[1]->group_set_resources[0].getBlocks(tier).front();
        tree.groupSets()[0]->referenceBlocks({0, tier, {{original.path[1], {block}}}}, BlockTreeRefType::LOAD);
        original.path[1]->group_set_resources[0].transfer_state = GroupSetTransferState::LOAD_PENDING;

        const auto result = tree.insertNode({100, 200, 300}, make2DResources(1, 3, 20), true, false);

        EXPECT_FALSE(result.hard_stop);
        EXPECT_EQ(result.accepted_resource_count, 3u);
        ASSERT_EQ(result.adopted_nodes.size(), 2u);
        EXPECT_EQ(result.adopted_nodes[0].first, original.path[0]);
        EXPECT_EQ(original.path[0]->group_set_resources[0].device_blocks, (BlockIndicesType{20}));
        EXPECT_EQ(original.path[1]->group_set_resources[0].getTopTier(), Tier::DEVICE);
        EXPECT_EQ(original.path[1]->group_set_resources[0].transfer_state, GroupSetTransferState::IDLE);
        EXPECT_EQ(original.path[1]->children.size(), 1u);
        IBlockPool* pool = tier == Tier::HOST ? static_cast<IBlockPool*>(tree.groupSets()[0]->hostPool().get()) :
                                                static_cast<IBlockPool*>(tree.groupSets()[0]->diskPool().get());
        EXPECT_FALSE(pool->isAllocated(first_block));
        EXPECT_EQ(pool->treeRefCount(block), 1u);
        tree.groupSets()[0]->unreferenceBlocks({0, tier, {{original.path[1], {block}}}}, BlockTreeRefType::LOAD);
    }
}

TEST(BlockTreeTest, InsertBatchesReplacedReferencesByGroupAndTier) {
    BlockTree                                  tree(makeLowerTierFullGroupSets(2));
    std::vector<std::vector<GroupSetResource>> original(4, std::vector<GroupSetResource>(2));
    for (size_t group_id = 0; group_id < 2; ++group_id) {
        for (Tier tier : {Tier::HOST, Tier::DISK}) {
            const auto blocks = tree.groupSets()[group_id]->allocateBlocks(2, tier, BlockTreeRefType::EVICT);
            ASSERT_TRUE(blocks.has_value());
            const size_t begin = tier == Tier::HOST ? 0 : 2;
            for (size_t index = 0; index < 2; ++index) {
                original[begin + index][group_id].setBlocks(tier, {(*blocks)[index]});
            }
        }
    }
    tree.insertNode({100, 200, 300, 400}, original, false, false);
    for (const auto& per_node : original) {
        for (size_t group_id = 0; group_id < 2; ++group_id) {
            const Tier tier = per_node[group_id].getTopTier();
            tree.groupSets()[group_id]->unreferenceBlocks(
                tier, per_node[group_id].getBlocks(tier), BlockTreeRefType::EVICT);
        }
    }
    std::array<std::array<size_t, 2>, 2>   capacity_notifications{};
    block_tree_cache_detail::ScopeRollback clear_callbacks([&]() {
        for (const auto& group : tree.groupSets()) {
            group->hostPool()->setCapacityChangeCallback({});
            group->diskPool()->setCapacityChangeCallback({});
        }
    });
    for (size_t group_id = 0; group_id < 2; ++group_id) {
        tree.groupSets()[group_id]->hostPool()->setCapacityChangeCallback(
            [&, group_id]() { ++capacity_notifications[group_id][0]; });
        tree.groupSets()[group_id]->diskPool()->setCapacityChangeCallback(
            [&, group_id]() { ++capacity_notifications[group_id][1]; });
    }

    const auto result = tree.insertNode({100, 200, 300, 400, 500}, make2DResources(2, 5, 20), true, false);

    EXPECT_FALSE(result.hard_stop);
    ASSERT_EQ(result.path.size(), 5u);
    EXPECT_EQ(result.accepted_resource_count, 10u);
    for (size_t group_id = 0; group_id < 2; ++group_id) {
        EXPECT_EQ(capacity_notifications[group_id][0], 1u);
        EXPECT_EQ(capacity_notifications[group_id][1], 1u);
        EXPECT_EQ(tree.groupSets()[group_id]->hostPool()->freeBlocksNum(), 8u);
        EXPECT_EQ(tree.groupSets()[group_id]->diskPool()->freeBlocksNum(), 8u);
    }
}

TEST(BlockTreeTest, InsertAdoptsIdleEmptyFullNodeBeforeAddingSuffix) {
    BlockTree tree(makeGroupSets(1));
    TreeNode* empty_node = insertAndGetNode(tree, {100, 200}, make2DResources(1, 2, 10));
    ASSERT_NE(empty_node, nullptr);

    GroupSetResource&       empty_resource = empty_node->group_set_resources[0];
    const MultiNodeResource device_resource{0, Tier::DEVICE, {{empty_node, empty_resource.device_blocks}}};
    tree.groupSets()[0]->unreferenceBlocks(device_resource, BlockTreeRefType::CACHE);
    empty_resource.evictFromTier(Tier::DEVICE);

    const BlockTreeInsertResult result =
        tree.insertNode({100, 200, 300}, make2DResources(1, 3, 20), /*collect_path=*/false, /*is_resident=*/false);

    ASSERT_EQ(result.adopted_nodes.size(), 1u);
    EXPECT_EQ(result.adopted_nodes[0].first, empty_node);
    EXPECT_EQ(result.adopted_nodes[0].second, (std::vector<size_t>{0}));
    ASSERT_EQ(result.inserted_nodes.size(), 1u);
    EXPECT_EQ(result.inserted_nodes[0]->cache_key, 300);
    EXPECT_FALSE(result.hard_stop);
    EXPECT_EQ(empty_resource.device_blocks, (BlockIndicesType{21}));
}

TEST(BlockTreeTest, InsertAcceptsHostAndDiskIncomingResources) {
    for (Tier tier : {Tier::HOST, Tier::DISK}) {
        BlockTree        tree(makeGroupSets(1));
        GroupSetResource resource;
        if (tier == Tier::HOST) {
            resource.host_block = 7;
        } else {
            resource.disk_block = 8;
        }

        const BlockTreeInsertResult result =
            tree.insertNode({100}, {{resource}}, /*collect_path=*/false, /*is_resident=*/false);
        ASSERT_EQ(result.inserted_nodes.size(), 1u);
        EXPECT_EQ(result.inserted_nodes[0]->group_set_resources[0].getTopTier(), tier);
        EXPECT_EQ(result.accepted_resource_count, 1u);
    }
}

TEST(BlockTreeTest, LowerTierInsertDoesNotUseDeviceHardStop) {
    BlockTree        tree(makeGroupSets(1));
    GroupSetResource existing_host;
    existing_host.host_block = 7;
    TreeNode* node           = insertAndGetNode(tree, {100}, {{existing_host}});
    ASSERT_NE(node, nullptr);
    node->group_set_resources[0].transfer_state = GroupSetTransferState::LOADING;

    GroupSetResource incoming_parent;
    incoming_parent.host_block = 8;
    GroupSetResource incoming_child;
    incoming_child.host_block          = 9;
    const BlockTreeInsertResult result = tree.insertNode(
        {100, 200}, {{incoming_parent}, {incoming_child}}, /*collect_path=*/false, /*is_resident=*/false);

    ASSERT_EQ(result.inserted_nodes.size(), 1u);
    EXPECT_EQ(result.inserted_nodes[0]->cache_key, 200);
    EXPECT_EQ(result.inserted_nodes[0]->group_set_resources[0].getTopTier(), Tier::HOST);
    EXPECT_EQ(node->group_set_resources[0].transfer_state, GroupSetTransferState::LOADING);
    EXPECT_FALSE(result.hard_stop);
}

TEST(BlockTreeTest, InsertReusesExistingDeviceFullNodeWithoutOverwritingIt) {
    BlockTree tree(makeGroupSets(1));
    tree.insertNode({100}, make2DResources(1, 1, 10), /*collect_path=*/false, /*is_resident=*/false);

    std::vector<std::vector<GroupSetResource>> resources(2, std::vector<GroupSetResource>(1));
    resources[0][0].device_blocks = {30};
    resources[1][0].device_blocks = {20};

    const BlockTreeInsertResult result =
        tree.insertNode({100, 200}, resources, /*collect_path=*/false, /*is_resident=*/false);

    ASSERT_EQ(result.inserted_nodes.size(), 1u);
    EXPECT_EQ(result.inserted_nodes[0]->cache_key, 200);
    EXPECT_EQ(result.accepted_resource_count, 1u);
    EXPECT_FALSE(result.hard_stop);
    const auto path = tree.findNode({100, 200});
    ASSERT_EQ(path.size(), 2u);
    EXPECT_EQ(path[0]->group_set_resources[0].device_blocks, (BlockIndicesType{10}));
}

TEST(BlockTreeTest, BusySwaResourceDoesNotGateFullSuffixInsertion) {
    BlockTree                                  tree(makeFullSwaGroupSets());
    std::vector<std::vector<GroupSetResource>> original(1, std::vector<GroupSetResource>(2));
    original[0][0].device_blocks = {10};
    original[0][1].device_blocks = {20};
    TreeNode* node               = insertAndGetNode(tree, {100}, original);
    ASSERT_NE(node, nullptr);
    node->group_set_resources[1].transfer_state = GroupSetTransferState::EVICTING;

    std::vector<std::vector<GroupSetResource>> replacement(2, std::vector<GroupSetResource>(2));
    replacement[0][0].device_blocks = {30};
    replacement[0][1].device_blocks = {40};
    replacement[1][0].device_blocks = {31};
    replacement[1][1].device_blocks = {41};

    const BlockTreeInsertResult result =
        tree.insertNode({100, 200}, replacement, /*collect_path=*/false, /*is_resident=*/false);

    ASSERT_EQ(result.inserted_nodes.size(), 1u);
    EXPECT_EQ(result.inserted_nodes[0]->cache_key, 200);
    EXPECT_EQ(node->group_set_resources[1].transfer_state, GroupSetTransferState::EVICTING);
    EXPECT_FALSE(result.hard_stop);
}

TEST(BlockTreeTest, RemoveNodeAndEmptyAncestorsStopsAtBusyEmptyNode) {
    BlockTree tree(makeGroupSets(1));
    TreeNode* node = insertAndGetNode(tree, {100}, makeEmpty2DResources(1));
    ASSERT_NE(node, nullptr);
    node->group_set_resources[0].transfer_state = GroupSetTransferState::LOAD_PENDING;

    EXPECT_EQ(tree.removeNodeAndEmptyAncestors(node), node);
    EXPECT_EQ(tree.size(), 1u);
    EXPECT_EQ(node->parent, tree.root());
}

TEST(BlockTreeTest, VisitNodeRangeLockedStopsAtMaxNodes) {
    BlockTree tree(makeGroupSets(1));
    tree.insertNode({100, 200, 300}, make2DResources(1, 3, 10), /*collect_path=*/false, /*is_resident=*/false);
    ASSERT_EQ(tree.size(), 3u);

    size_t     visited = 0;
    const auto first   = tree.visitNodeRangeLocked(0, tree.size(), 2, [&](const TreeNode&) { ++visited; });
    EXPECT_EQ(first.visited, 2u);
    EXPECT_EQ(first.next_cursor, 2u);
    EXPECT_EQ(first.tree_size, 3u);
    EXPECT_FALSE(first.cycle_complete);

    const auto second =
        tree.visitNodeRangeLocked(first.next_cursor, tree.size(), 2, [&](const TreeNode&) { ++visited; });
    EXPECT_EQ(second.visited, 1u);
    EXPECT_TRUE(second.cycle_complete);
    EXPECT_EQ(visited, 3u);
}

DeviceBlockPoolPtr makeCpuTestDevicePool(size_t physical_block_count, const std::string& name) {
    MemoryLayoutConfig layout;
    layout.layer_num                  = 1;
    layout.block_num                  = static_cast<uint32_t>(physical_block_count);
    layout.dtype                      = TYPE_INT8;
    layout.kv_cache_offset_bytes      = 0;
    layout.kv_block_stride_bytes      = 1;
    layout.kv_block_pool_size_bytes   = physical_block_count;
    layout.block_stride_bytes         = 1;
    layout.total_size_bytes           = layout.kv_block_pool_size_bytes;
    layout.local_head_num_kv          = 1;
    layout.seq_size_per_block         = 1;
    layout.kernel_blocks_per_kv_block = 1;

    auto config                       = std::make_shared<DeviceBlockPoolConfig>();
    config->pool_type                 = BlockPoolType::DEVICE;
    config->pool_name                 = name;
    config->physical_block_count      = physical_block_count;
    config->total_size_bytes          = layout.total_size_bytes;
    config->memory_layouts            = {layout};
    config->use_device_malloc_backing = true;

    auto pool = std::make_shared<DeviceBlockPool>(config);
    pool->markInitialized();
    return pool;
}

TEST(BlockTreeTest, PrunesUnbranchedNonStrideLinearAncestorsWhilePreservingStrideAndFull) {
    auto full_pool   = makeCpuTestDevicePool(32, "e5_full");
    auto linear_pool = makeCpuTestDevicePool(16, "e5_linear");
    auto host_linear = block_tree_cache_test::makeHostPool(1, 16);

    std::vector<GroupSetPtr> group_sets{
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{full_pool}, nullptr, nullptr),
        std::make_shared<LinearGroupSet>(std::vector<DeviceBlockPoolPtr>{linear_pool}, host_linear, nullptr),
    };
    block_tree_cache_test::prepareGroupSetsForTest(group_sets);

    BlockTree tree(group_sets);
    tree.configureLinearAncestorPruning(/*linear_checkpoint_stride=*/4);

    auto make_step_resources = [&](size_t len, const std::vector<size_t>& linear_positions) {
        std::vector<std::vector<GroupSetResource>> res(len, std::vector<GroupSetResource>(2));
        auto                                       full_blocks = full_pool->malloc(len).value();
        full_pool->incRef(full_blocks);
        for (size_t i = 0; i < len; ++i) {
            res[i][0].device_blocks = {full_blocks[i]};
        }
        if (!linear_positions.empty()) {
            auto lin_blocks = linear_pool->malloc(linear_positions.size()).value();
            linear_pool->incRef(lin_blocks);
            for (size_t k = 0; k < linear_positions.size(); ++k) {
                res[linear_positions[k]][1].device_blocks = {lin_blocks[k]};
            }
        }
        return res;
    };

    const size_t initial_free_linear = linear_pool->freeBlocksNum();

    // Turn 1: tip at non-stride depth 2 (idx=1, key=101). Release REQUEST ref before Turn 2 commits.
    {
        auto res1 = make_step_resources(3, {1});
        tree.insertNode({100, 101, 102}, res1, /*collect_path=*/false, /*is_resident=*/false);
        for (size_t i = 0; i < res1.size(); ++i) {
            full_pool->decRef(res1[i][0].device_blocks);
            if (!res1[i][1].device_blocks.empty()) {
                linear_pool->decRef(res1[i][1].device_blocks);
            }
        }
        EXPECT_EQ(linear_pool->freeBlocksNum(), initial_free_linear - 1u);
    }

    // Turn 2: commits linear at stride depth 4 (idx=3) and non-stride depth 6 (idx=5).
    // Turn 1's unbranched non-stride idx=1 must be pruned while FULL KV at idx=1 remains intact.
    {
        std::vector<std::vector<GroupSetResource>> res2(6, std::vector<GroupSetResource>(2));
        auto                                       full_ext = full_pool->malloc(3).value();
        full_pool->incRef(full_ext);
        for (size_t i = 0; i < 3; ++i) {
            res2[3 + i][0].device_blocks = {full_ext[i]};
        }
        auto lin_ext = linear_pool->malloc(2).value();
        linear_pool->incRef(lin_ext);
        res2[3][1].device_blocks = {lin_ext[0]};
        res2[5][1].device_blocks = {lin_ext[1]};

        const auto insert_res = tree.insertNode(
            {100, 101, 102, 103, 104, 105}, res2, /*collect_path=*/false, /*is_resident=*/false);
        full_pool->decRef(full_ext);
        linear_pool->decRef(lin_ext);

        ASSERT_EQ(insert_res.replaced_candidates.size(), 1u);
        EXPECT_EQ(insert_res.replaced_candidates[0].node->cache_key, 101);
        EXPECT_EQ(insert_res.replaced_candidates[0].group_set_id, 1u);
        EXPECT_EQ(insert_res.replaced_candidates[0].source_tier, Tier::DEVICE);

        const auto path = tree.findNode({100, 101, 102, 103, 104, 105});
        ASSERT_EQ(path.size(), 6u);
        EXPECT_FALSE(path[1]->group_set_resources[0].is_empty());  // FULL preserved!
        EXPECT_TRUE(path[1]->group_set_resources[1].is_empty());   // Non-stride LINEAR pruned!
        EXPECT_FALSE(path[3]->group_set_resources[1].is_empty());  // Stride idx=3 preserved!
        EXPECT_FALSE(path[5]->group_set_resources[1].is_empty());  // Tip idx=5 preserved!
        EXPECT_EQ(linear_pool->freeBlocksNum(), initial_free_linear - 2u);
    }

    // Turn 3: commits stride depth 8 (idx=7); non-stride idx=5 is pruned while idx=3 and idx=7 stay.
    {
        std::vector<std::vector<GroupSetResource>> res3(8, std::vector<GroupSetResource>(2));
        auto                                       full_ext = full_pool->malloc(2).value();
        full_pool->incRef(full_ext);
        res3[6][0].device_blocks = {full_ext[0]};
        res3[7][0].device_blocks = {full_ext[1]};
        auto lin_ext             = linear_pool->malloc(1).value();
        linear_pool->incRef(lin_ext);
        res3[7][1].device_blocks = {lin_ext[0]};

        tree.insertNode(
            {100, 101, 102, 103, 104, 105, 106, 107}, res3, /*collect_path=*/false, /*is_resident=*/false);
        full_pool->decRef(full_ext);
        linear_pool->decRef(lin_ext);

        const auto path = tree.findNode({100, 101, 102, 103, 104, 105, 106, 107});
        ASSERT_EQ(path.size(), 8u);
        EXPECT_FALSE(path[3]->group_set_resources[1].is_empty());
        EXPECT_TRUE(path[5]->group_set_resources[1].is_empty());
        EXPECT_FALSE(path[7]->group_set_resources[1].is_empty());
        EXPECT_EQ(linear_pool->freeBlocksNum(), initial_free_linear - 2u);
    }
}

TEST(BlockTreeTest, StopsPruningAtBranchPointAndPreservesProtectedOrStrideDisabledAncestors) {
    auto full_pool   = makeCpuTestDevicePool(64, "e5_branch_full");
    auto linear_pool = makeCpuTestDevicePool(32, "e5_branch_linear");
    auto host_linear = block_tree_cache_test::makeHostPool(1, 16);

    std::vector<GroupSetPtr> group_sets{
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{full_pool}, nullptr, nullptr),
        std::make_shared<LinearGroupSet>(std::vector<DeviceBlockPoolPtr>{linear_pool}, host_linear, nullptr),
    };
    block_tree_cache_test::prepareGroupSetsForTest(group_sets);

    // Part A: Branching at non-stride node 101 (idx=1) stops upward walk and preserves 100 & 101.
    {
        BlockTree tree(group_sets);
        tree.configureLinearAncestorPruning(/*linear_checkpoint_stride=*/4);

        auto f0 = full_pool->malloc(2).value();
        auto l0 = linear_pool->malloc(2).value();
        full_pool->incRef(f0);
        linear_pool->incRef(l0);
        std::vector<std::vector<GroupSetResource>> base(2, std::vector<GroupSetResource>(2));
        base[0][0].device_blocks = {f0[0]};
        base[1][0].device_blocks = {f0[1]};
        base[0][1].device_blocks = {l0[0]};
        base[1][1].device_blocks = {l0[1]};
        tree.insertNode({100, 101}, base, false, false);

        // Two sibling branches diverging from 101 while base request holds 101:
        // once both 200 and 300 exist under 101, 101->children.size() == 2.
        for (CacheKeyType fork_key : {200, 300}) {
            auto f = full_pool->malloc(1).value();
            auto l = linear_pool->malloc(1).value();
            full_pool->incRef(f);
            linear_pool->incRef(l);
            std::vector<std::vector<GroupSetResource>> branch(3, std::vector<GroupSetResource>(2));
            branch[2][0].device_blocks = {f[0]};
            branch[2][1].device_blocks = {l[0]};
            tree.insertNode({100, 101, fork_key}, branch, false, false);
            full_pool->decRef(f);
            linear_pool->decRef(l);
        }
        full_pool->decRef(f0);
        linear_pool->decRef(l0);

        // Now extend branch {100, 101, 200} to 201 and commit linear checkpoint at 201:
        // upward walk must stop at branch point 101 (children.size() == 2), preserving 101 AND 100!
        auto f_ext = full_pool->malloc(1).value();
        auto l_ext = linear_pool->malloc(1).value();
        full_pool->incRef(f_ext);
        linear_pool->incRef(l_ext);
        std::vector<std::vector<GroupSetResource>> ext(4, std::vector<GroupSetResource>(2));
        ext[3][0].device_blocks = {f_ext[0]};
        ext[3][1].device_blocks = {l_ext[0]};
        tree.insertNode({100, 101, 200, 201}, ext, false, false);
        full_pool->decRef(f_ext);
        linear_pool->decRef(l_ext);

        const auto branch_path = tree.findNode({100, 101, 200, 201});
        ASSERT_EQ(branch_path.size(), 4u);
        EXPECT_EQ(branch_path[1]->children.size(), 2u);
        EXPECT_FALSE(branch_path[0]->group_set_resources[1].is_empty());
        EXPECT_FALSE(branch_path[1]->group_set_resources[1].is_empty());
        EXPECT_FALSE(branch_path[3]->group_set_resources[1].is_empty());
    }

    // Part B: Protected blocks (REQUEST ref, REMOTE_CONNECTOR ref, transfer_state, non_owner_ref, stride <= 1
    // disabled).
    {
        BlockTree tree(group_sets);
        tree.configureLinearAncestorPruning(/*linear_checkpoint_stride=*/4);

        auto f = full_pool->malloc(6).value();
        auto l = linear_pool->malloc(5).value();
        full_pool->incRef(f);
        linear_pool->incRef(l);
        std::vector<std::vector<GroupSetResource>> seed(5, std::vector<GroupSetResource>(2));
        for (size_t i = 0; i < 5; ++i) {
            seed[i][0].device_blocks = {f[i]};
            seed[i][1].device_blocks = {l[i]};
        }
        tree.insertNode({10, 11, 12, 13, 14}, seed, false, false);
        const auto seeded = tree.findNode({10, 11, 12, 13, 14});
        ASSERT_EQ(seeded.size(), 5u);

        // 10 (idx=0): retains REQUEST ref;
        // 11 (idx=1): drops REQUEST ref, holds REMOTE_CONNECTOR ref;
        // 12 (idx=2): drops REQUEST ref, holds non_owner_transfer_ref_count > 0;
        // 13 (idx=3): drops REQUEST ref, stride-aligned;
        // 14 (idx=4): drops REQUEST ref, unprotected non-stride.
        linear_pool->decRef(l[1]);
        linear_pool->incRef(l[1], DeviceBlockRefType::REMOTE_CONNECTOR);
        linear_pool->decRef(l[2]);
        tree.referenceNodeForNonOwnerTransfer(seeded[2]);
        linear_pool->decRef(l[3]);
        linear_pool->decRef(l[4]);

        std::vector<std::vector<GroupSetResource>> commit(6, std::vector<GroupSetResource>(2));
        auto l_tip = linear_pool->malloc(1).value();
        linear_pool->incRef(l_tip);
        commit[5][0].device_blocks = {f[5]};
        commit[5][1].device_blocks = {l_tip[0]};
        tree.insertNode({10, 11, 12, 13, 14, 15}, commit, false, false);
        full_pool->decRef(f);
        linear_pool->decRef(l_tip);

        const auto after = tree.findNode({10, 11, 12, 13, 14, 15});
        ASSERT_EQ(after.size(), 6u);
        EXPECT_FALSE(after[0]->group_set_resources[1].is_empty());  // REQUEST ref kept
        EXPECT_FALSE(after[1]->group_set_resources[1].is_empty());  // REMOTE_CONNECTOR kept
        EXPECT_FALSE(after[2]->group_set_resources[1].is_empty());  // non_owner_transfer_ref kept
        EXPECT_FALSE(after[3]->group_set_resources[1].is_empty());  // stride kept
        EXPECT_TRUE(after[4]->group_set_resources[1].is_empty());   // unprotected non-stride pruned

        linear_pool->decRef(l[0]);
        linear_pool->decRef(l[1], DeviceBlockRefType::REMOTE_CONNECTOR);
        tree.removePendingNodes({{after[2], 1}});

        // Stride <= 1 disables pruning: commits do not prune even newly unprotected nodes 10, 11, 12.
        tree.configureLinearAncestorPruning(/*linear_checkpoint_stride=*/1);
        auto f2 = full_pool->malloc(1).value();
        auto l2 = linear_pool->malloc(1).value();
        full_pool->incRef(f2);
        linear_pool->incRef(l2);
        std::vector<std::vector<GroupSetResource>> commit_disabled(7, std::vector<GroupSetResource>(2));
        commit_disabled[6][0].device_blocks = {f2[0]};
        commit_disabled[6][1].device_blocks = {l2[0]};
        tree.insertNode({10, 11, 12, 13, 14, 15, 16}, commit_disabled, false, false);
        full_pool->decRef(f2);
        linear_pool->decRef(l2);
        EXPECT_FALSE(after[0]->group_set_resources[1].is_empty());
        EXPECT_FALSE(after[1]->group_set_resources[1].is_empty());
        EXPECT_FALSE(after[2]->group_set_resources[1].is_empty());
    }
}

TEST(BlockTreeTest, PrunesHostTierLinearAncestorWhileRespectingHostLocks) {
    auto full_pool   = makeCpuTestDevicePool(32, "e5_host_full");
    auto linear_pool = makeCpuTestDevicePool(16, "e5_host_linear");
    auto host_linear = block_tree_cache_test::makeHostPool(1, 8);

    std::vector<GroupSetPtr> group_sets{
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{full_pool}, nullptr, nullptr),
        std::make_shared<LinearGroupSet>(std::vector<DeviceBlockPoolPtr>{linear_pool}, host_linear, nullptr),
    };
    block_tree_cache_test::prepareGroupSetsForTest(group_sets);

    BlockTree tree(group_sets);
    tree.configureLinearAncestorPruning(/*linear_checkpoint_stride=*/4);

    const size_t initial_host_free = host_linear->freeBlocksNum();
    const auto   host_blocks       = group_sets[1]->allocateBlocks(2, Tier::HOST, BlockTreeRefType::EVICT);
    ASSERT_TRUE(host_blocks.has_value());
    auto full_blocks = full_pool->malloc(2).value();

    std::vector<std::vector<GroupSetResource>> seed(2, std::vector<GroupSetResource>(2));
    seed[0][0].device_blocks = {full_blocks[0]};
    seed[1][0].device_blocks = {full_blocks[1]};
    seed[0][1].host_block    = (*host_blocks)[0];  // depth=1 non-stride, will freeze
    seed[1][1].host_block    = (*host_blocks)[1];  // depth=2 non-stride, unprotected
    tree.insertNode({500, 501}, seed, false, false);
    host_linear->decTreeRef(*host_blocks, BlockTreeRefType::EVICT);
    EXPECT_EQ(host_linear->freeBlocksNum(), initial_host_free - 2u);

    const auto seed_path = tree.findNode({500, 501});
    ASSERT_EQ(seed_path.size(), 2u);
    auto release_frozen = host_linear->prepareFrozenReferenceRelease({(*host_blocks)[0]});
    host_linear->freezeBlock((*host_blocks)[0]);

    auto f2 = full_pool->malloc(2).value();
    auto l2 = linear_pool->malloc(1).value();
    std::vector<std::vector<GroupSetResource>> commit(4, std::vector<GroupSetResource>(2));
    commit[2][0].device_blocks = {f2[0]};
    commit[3][0].device_blocks = {f2[1]};
    commit[3][1].device_blocks = {l2[0]};
    const auto res = tree.insertNode({500, 501, 502, 503}, commit, false, false);

    // 501 (HOST, unprotected) is pruned and returned to host pool; 500 (FROZEN HOST) is kept.
    EXPECT_FALSE(seed_path[0]->group_set_resources[1].is_empty());
    EXPECT_EQ(seed_path[0]->group_set_resources[1].getTopTier(), Tier::HOST);
    EXPECT_TRUE(seed_path[1]->group_set_resources[1].is_empty());
    EXPECT_FALSE(seed_path[1]->group_set_resources[0].is_empty());
    EXPECT_EQ(host_linear->freeBlocksNum(), initial_host_free - 1u);
    ASSERT_EQ(res.replaced_candidates.size(), 1u);
    EXPECT_EQ(res.replaced_candidates[0].node, seed_path[1]);
    EXPECT_EQ(res.replaced_candidates[0].source_tier, Tier::HOST);

    release_frozen();
}

}  // namespace
}  // namespace rtp_llm
