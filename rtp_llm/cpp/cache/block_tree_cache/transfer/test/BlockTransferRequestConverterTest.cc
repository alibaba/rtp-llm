#include <gtest/gtest.h>

#include <chrono>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferRequestConverter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/test/PerRankBlockTransferEngineTestUtils.h"
#include "rtp_llm/cpp/cache/test/TestLayoutSpec.h"

namespace rtp_llm {
namespace {

TransferDescriptor removedDiskToHost(size_t group, BlockIdxType disk, BlockIdxType host) {
    auto desc = TransferDescriptor::hostToDisk(group, host, disk);
    std::swap(desc.source_tier, desc.target_tier);
    std::swap(desc.source_blocks, desc.target_blocks);
    return desc;
}

TransferDescriptor removedDeviceToDisk(size_t group, std::vector<BlockIdxType> device, BlockIdxType disk) {
    auto desc        = TransferDescriptor::deviceToHost(group, std::move(device), disk);
    desc.target_tier = Tier::DISK;
    return desc;
}

using block_transfer_engine_test::makeTestGroupBase;
using block_transfer_engine_test::makeTestGroupSet;
using block_transfer_engine_test::makeTestTopology;
using block_transfer_engine_test::TestGroupConfig;

std::vector<GroupSetPtr> makeGroupSets(bool with_host = true, bool with_disk = true) {
    MemoryLayoutConfig memory_layout;
    memory_layout.layer_num                = 1;
    memory_layout.block_num                = 128;
    memory_layout.kv_block_pool_size_bytes = 128;

    auto device_config                  = std::make_shared<DeviceBlockPoolConfig>();
    device_config->pool_type            = BlockPoolType::DEVICE;
    device_config->pool_name            = "converter_device";
    device_config->physical_block_count = 128;
    device_config->memory_layouts       = {memory_layout};
    DeviceBlockPoolPtr device_pool      = std::make_shared<DeviceBlockPool>(device_config);

    auto host_config                  = std::make_shared<HostBlockPoolConfig>();
    host_config->pool_type            = BlockPoolType::HOST;
    host_config->pool_name            = "converter_host";
    host_config->physical_block_count = 128;
    auto host_pool                    = std::make_shared<HostBlockPool>(host_config);

    auto disk_config             = std::make_shared<DiskBlockPoolConfig>();
    disk_config->pool_type       = BlockPoolType::DISK;
    disk_config->pool_name       = "converter_disk";
    disk_config->stride_bytes    = 4096;
    disk_config->disk_size_bytes = 128 * disk_config->stride_bytes;
    auto disk_pool               = std::make_shared<DiskBlockPool>(disk_config);

    std::vector<TestGroupConfig> groups(7, makeTestGroupBase());
    for (auto& group : groups) {
        test::setGroupLayout(group.group, 128, 0);
    }
    const auto topology = makeTestTopology(std::move(groups));

    const std::vector<std::vector<std::string>> memberships = {
        {"group0"}, {"group1", "group2"}, {"group3", "group4"}, {"group5"}, {"group6"}};
    std::vector<GroupSetPtr> group_sets;
    for (size_t group_set_id = 0; group_set_id < memberships.size(); ++group_set_id) {
        const auto& membership = memberships[group_set_id];
        auto        group_set  = makeTestGroupSet(group_set_id,
                                          topology,
                                          membership,
                                          std::vector<DeviceBlockPoolPtr>(membership.size(), device_pool),
                                          with_host ? host_pool : nullptr,
                                          with_disk ? disk_pool : nullptr);
        group_sets.push_back(std::move(group_set));
    }
    return group_sets;
}

const std::vector<GroupSetPtr>& groupSets() {
    static const std::vector<GroupSetPtr> group_sets = makeGroupSets();
    return group_sets;
}

std::vector<GroupSetPtr> protectedGroupSets() {
    auto groups = makeGroupSets();
    for (const auto& group : groups) {
        group->initialize(group->groupSetId(),
                          group->topologyPtr(),
                          group->groupTags(),
                          block_transfer_engine_test::makeTestBackingLayout(group->payloadBytes(), true),
                          0);
    }
    return groups;
}

TransferTask makeTransferTask(std::vector<TransferDescriptor> descriptors) {
    return TransferTask(std::move(descriptors), std::chrono::seconds(30));
}

std::unordered_map<std::string, BlockIdxType> wireBlocks(const MemoryOperationRequestPB::CopyItem& item) {
    std::unordered_map<std::string, BlockIdxType> blocks;
    for (const auto& group_block : item.group_blocks()) {
        blocks.emplace(group_block.tag(), group_block.block_id());
    }
    return blocks;
}

std::vector<std::string> wireGroupTags(const MemoryOperationRequestPB::CopyItem& item) {
    return {item.group_tags().begin(), item.group_tags().end()};
}

void appendDeviceToHostItem(MemoryOperationRequestPB& request, const std::string& tag) {
    request.set_copy_direction(MemoryOperationRequestPB::D2H);
    auto* item = request.add_copy_items();
    item->add_group_tags(tag);
    item->set_mem_block(2);
    auto* group_block = item->add_group_blocks();
    group_block->set_tag(tag);
    group_block->set_block_id(3);
}

void expectDecodeFailure(const MemoryOperationRequestPB& request) {
    std::vector<TransferDescriptor> descriptors;
    EXPECT_FALSE(BlockTransferRequestConverter::decodeTransfer(request, descriptors, groupSets()));
    EXPECT_TRUE(descriptors.empty());
}

TransferDescriptor decodeSingleTransfer(const MemoryOperationRequestPB& request) {
    std::vector<TransferDescriptor> descriptors;
    if (!BlockTransferRequestConverter::decodeTransfer(request, descriptors, groupSets()) || descriptors.size() != 1) {
        return {};
    }
    return descriptors.front();
}

TEST(TransferDescriptorTest, IsExecutableRequiresResolvedEndpointsPerDirection) {
    EXPECT_TRUE(TransferDescriptor::deviceToHost(0, {1, 2}, 3).isExecutable());
    EXPECT_TRUE(TransferDescriptor::hostToDevice(0, 3, {1, 2}).isExecutable());
    EXPECT_TRUE(TransferDescriptor::hostToDisk(0, 1, 2).isExecutable());
    EXPECT_FALSE(removedDiskToHost(0, 1, 2).isExecutable());
    EXPECT_FALSE(removedDeviceToDisk(0, {1}, 2).isExecutable());
    EXPECT_TRUE(TransferDescriptor::diskToDevice(0, 2, {1}).isExecutable());

    EXPECT_FALSE(TransferDescriptor{}.isExecutable());
    EXPECT_FALSE(TransferDescriptor::deviceToHost(0, {1, NULL_BLOCK_IDX, 2}, 3).isExecutable());
    EXPECT_FALSE(TransferDescriptor::hostToDevice(0, 3, {}).isExecutable());
    EXPECT_FALSE(TransferDescriptor::deviceToHost(0, {1}, NULL_BLOCK_IDX).isExecutable());
    EXPECT_FALSE(TransferDescriptor::hostToDisk(0, NULL_BLOCK_IDX, 2).isExecutable());
    EXPECT_FALSE(removedDeviceToDisk(0, {1}, NULL_BLOCK_IDX).isExecutable());
    EXPECT_FALSE(TransferDescriptor::diskToDevice(0, 2, {NULL_BLOCK_IDX}).isExecutable());

    // Host-to-disk must not carry device blocks.
    TransferDescriptor host_to_disk = TransferDescriptor::hostToDisk(0, 1, 2);
    host_to_disk.source_blocks      = {1, 3};
    EXPECT_FALSE(host_to_disk.isExecutable());
    TransferDescriptor disk_to_host = removedDiskToHost(0, 1, 2);
    disk_to_host.target_blocks      = {2, 3};
    EXPECT_FALSE(disk_to_host.isExecutable());
}

TEST(BlockTransferRequestConverterTest, ConvertsDeviceToHost) {
    const TransferDescriptor input = TransferDescriptor::deviceToHost(2, {11, 12}, 21);
    MemoryOperationRequestPB request;

    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(request, makeTransferTask({input}), groupSets()));
    ASSERT_EQ(request.copy_items_size(), 1);
    EXPECT_EQ(request.copy_direction(), MemoryOperationRequestPB::D2H);
    const auto& item = request.copy_items(0);
    EXPECT_EQ(wireGroupTags(item), (std::vector<std::string>{"group3", "group4"}));
    EXPECT_EQ(item.deprecated_group_set_id(), 0u);
    EXPECT_EQ(item.mem_block(), 21);
    EXPECT_EQ(wireBlocks(item), (std::unordered_map<std::string, BlockIdxType>{{"group3", 11}, {"group4", 12}}));

    const auto output = decodeSingleTransfer(request);
    ASSERT_TRUE(output.isExecutable());
    EXPECT_EQ(output.group_set_id, 2);
    EXPECT_EQ(output.source_tier, Tier::DEVICE);
    EXPECT_EQ(output.target_tier, Tier::HOST);
    EXPECT_EQ(output.singleBlockAt(Tier::HOST), 21);
    EXPECT_EQ(output.blocksAt(Tier::DEVICE), (std::vector<BlockIdxType>{11, 12}));
}

TEST(BlockTransferRequestConverterTest, LoopSwaCheckpointWireCarriesEveryPageAndChecksGeometry) {
    const std::string tag             = "loop_swa_kv";
    auto              make_loop_group = [&](int cp) {
        auto policy                  = defaultCacheGroupPolicy(CacheGroupType::SWA);
        policy.cp_mapping            = CpBlockMappingMode::NONE;
        policy.enable_prefix_reuse   = true;
        policy.sliding_window_size   = 128;
        auto config                  = makeTestGroupBase(policy, {0}, 128, 0, 128, 64);
        config.group.tag             = tag;
        auto spec                    = config.group.spec->clone();
        spec->tag                    = tag;
        spec->cache_key_token_stride = 64 * cp;
        config.group.spec            = std::move(spec);
        auto        topology         = CacheTopology::create({config.group}, {{0, {tag}}});
        const auto& base             = groupSets().front();
        auto group = makeTestGroupSet(0, topology, {tag}, {base->devicePools().front()}, base->hostPool(), nullptr);
        group->initialize(0, std::move(topology), {tag}, {}, 0, 2);
        return group;
    };

    const std::vector<GroupSetPtr> groups{make_loop_group(4)};
    const auto&                    group = *groups.front();
    ASSERT_EQ(group.deviceMemberCount(), 2u);
    EXPECT_EQ(group.deviceMemberGroupTag(0), tag);
    EXPECT_EQ(group.deviceMemberGroupTag(1), tag);
    EXPECT_EQ(group.deviceMemberPageOffset(0), 1u);
    EXPECT_EQ(group.deviceMemberPageOffset(1), 0u);
    EXPECT_EQ(group.devicePools()[0], group.devicePools()[1]);

    const auto               task = makeTransferTask({TransferDescriptor::deviceToHost(0, {11, 12}, 21)});
    MemoryOperationRequestPB request;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(request, task, groups));
    ASSERT_EQ(request.copy_items_size(), 1);
    EXPECT_EQ(wireGroupTags(request.copy_items(0)), group.transferMemberTags());
    std::vector<TransferDescriptor> decoded;
    ASSERT_TRUE(BlockTransferRequestConverter::decodeTransfer(request, decoded, groups));
    ASSERT_EQ(decoded.size(), 1u);
    EXPECT_EQ(decoded[0].source_blocks, (std::vector<BlockIdxType>{11, 12}));

    const std::vector<GroupSetPtr> different_layout{make_loop_group(8)};
    decoded.clear();
    EXPECT_FALSE(BlockTransferRequestConverter::decodeTransfer(request, decoded, different_layout));
    EXPECT_TRUE(decoded.empty());

    request.mutable_copy_items(0)->mutable_group_blocks()->RemoveLast();
    EXPECT_FALSE(BlockTransferRequestConverter::decodeTransfer(request, decoded, groups));
    EXPECT_TRUE(decoded.empty());
}

TEST(BlockTransferRequestConverterTest, DiagnosticIdentitySurvivesSubtasksAndWireEncoding) {
    auto         descriptor = TransferDescriptor::diskToDevice(0, 1, {2});
    TransferTask task({descriptor}, std::chrono::seconds(10), 0);
    auto         child = task.subtask({descriptor});
    EXPECT_EQ(child.traceId(), task.traceId());
    EXPECT_NE(child.traceId(), 0u);
    MemoryOperationRequestPB request;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(request, child, groupSets()));
    MemoryOperationRequestPB parsed;
    ASSERT_TRUE(parsed.ParseFromString(request.SerializeAsString()));
    EXPECT_EQ(parsed.transfer_trace_id(), task.traceId());
    EXPECT_EQ(parsed.transfer_workflow_id(), task.workflowId());
    EXPECT_EQ(parsed.transfer_parent_id(), task.parentTraceId());
    EXPECT_TRUE(parsed.has_transfer_request_id());
    EXPECT_EQ(parsed.transfer_request_id(), 0);
    std::vector<TransferDescriptor> decoded;
    EXPECT_TRUE(BlockTransferRequestConverter::decodeTransfer(parsed, decoded, groupSets()));
    parsed.clear_transfer_workflow_id();
    parsed.clear_transfer_parent_id();
    parsed.clear_transfer_trace_id();
    parsed.clear_transfer_request_id();
    parsed.clear_has_transfer_request_id();
    EXPECT_TRUE(BlockTransferRequestConverter::decodeTransfer(parsed, decoded, groupSets()));
}

TEST(BlockTransferRequestConverterTest, EncodeRejectsExpiredTask) {
    const auto               descriptor = TransferDescriptor::deviceToHost(0, {1}, 2);
    MemoryOperationRequestPB request;
    EXPECT_FALSE(BlockTransferRequestConverter::encodeTransfer(
        request, TransferTask({descriptor}, std::chrono::milliseconds(0)), groupSets()));
}

TEST(BlockTransferRequestConverterTest, EncodesRemainingTaskTimeoutForRemoteAdmission) {
    MemoryOperationRequestPB request;
    TransferTask             task({TransferDescriptor::deviceToHost(0, {11}, 21)}, std::chrono::milliseconds(100));

    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(request, task, groupSets()));

    EXPECT_GT(request.timeout_ms(), 0);
    EXPECT_LE(request.timeout_ms(), 100);
}

TEST(BlockTransferRequestConverterTest, ConvertsHostToDevice) {
    const TransferDescriptor input = TransferDescriptor::hostToDevice(1, 31, {41, 42});
    MemoryOperationRequestPB request;

    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(request, makeTransferTask({input}), groupSets()));
    EXPECT_EQ(request.copy_direction(), MemoryOperationRequestPB::H2D);
    EXPECT_EQ(wireGroupTags(request.copy_items(0)), (std::vector<std::string>{"group1", "group2"}));
    EXPECT_EQ(wireBlocks(request.copy_items(0)),
              (std::unordered_map<std::string, BlockIdxType>{{"group1", 41}, {"group2", 42}}));

    const auto output = decodeSingleTransfer(request);
    ASSERT_TRUE(output.isExecutable());
    EXPECT_EQ(output.group_set_id, 1);
    EXPECT_EQ(output.source_tier, Tier::HOST);
    EXPECT_EQ(output.target_tier, Tier::DEVICE);
    EXPECT_EQ(output.singleBlockAt(Tier::HOST), 31);
    EXPECT_EQ(output.blocksAt(Tier::DEVICE), (std::vector<BlockIdxType>{41, 42}));
}

TEST(BlockTransferRequestConverterTest, ConvertsHostToDisk) {
    const TransferDescriptor input = TransferDescriptor::hostToDisk(3, 51, 61);
    MemoryOperationRequestPB request;

    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(request, makeTransferTask({input}), groupSets()));
    const auto& item = request.copy_items(0);
    EXPECT_EQ(request.copy_direction(), MemoryOperationRequestPB::H2DISK);
    EXPECT_EQ(wireGroupTags(item), (std::vector<std::string>{"group5"}));
    EXPECT_EQ(item.mem_block(), 51);
    EXPECT_EQ(item.disk_block(), 61);
    EXPECT_EQ(item.group_blocks_size(), 0);

    const auto output = decodeSingleTransfer(request);
    ASSERT_TRUE(output.isExecutable());
    EXPECT_EQ(output.group_set_id, 3);
    EXPECT_EQ(output.source_tier, Tier::HOST);
    EXPECT_EQ(output.target_tier, Tier::DISK);
    EXPECT_EQ(output.singleBlockAt(Tier::HOST), 51);
    EXPECT_EQ(output.singleBlockAt(Tier::DISK), 61);
}

TEST(BlockTransferRequestConverterTest, DecodesHostToDiskUsingTierSpecificFields) {
    MemoryOperationRequestPB request;
    request.set_copy_direction(MemoryOperationRequestPB::H2DISK);
    auto* item = request.add_copy_items();
    item->add_group_tags("group5");
    item->set_mem_block(51);
    item->set_disk_block(61);

    const auto output = decodeSingleTransfer(request);
    ASSERT_TRUE(output.isExecutable());
    EXPECT_EQ(output.source_tier, Tier::HOST);
    EXPECT_EQ(output.target_tier, Tier::DISK);
}

TEST(BlockTransferRequestConverterTest, RejectsRemovedDirectionsOnEncodeAndDecode) {
    const std::vector<std::pair<TransferDescriptor, MemoryOperationRequestPB::CopyDirection>> removed{
        {removedDiskToHost(4, 71, 81), MemoryOperationRequestPB::DISK2H},
        {removedDeviceToDisk(3, {51}, 61), MemoryOperationRequestPB::D2DISK},
    };
    for (const auto& [descriptor, direction] : removed) {
        MemoryOperationRequestPB request;
        EXPECT_FALSE(
            BlockTransferRequestConverter::encodeTransfer(request, makeTransferTask({descriptor}), groupSets()));
        request.Clear();
        request.set_copy_direction(direction);
        auto* item = request.add_copy_items();
        item->add_group_tags("group5");
        item->set_mem_block(51);
        item->set_disk_block(61);
        expectDecodeFailure(request);
    }
}

TEST(BlockTransferRequestConverterTest, ConvertsDiskToDevice) {
    const TransferDescriptor input = TransferDescriptor::diskToDevice(4, 71, {81});
    MemoryOperationRequestPB request;

    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(request, makeTransferTask({input}), groupSets()));
    const MemoryOperationRequestPB::CopyItem& item = request.copy_items(0);
    EXPECT_EQ(request.copy_direction(), MemoryOperationRequestPB::DISK2D);
    EXPECT_EQ(wireGroupTags(item), (std::vector<std::string>{"group6"}));
    EXPECT_EQ(item.disk_block(), 71);
    EXPECT_EQ(wireBlocks(item), (std::unordered_map<std::string, BlockIdxType>{{"group6", 81}}));

    const auto output = decodeSingleTransfer(request);
    ASSERT_TRUE(output.isExecutable());
    EXPECT_EQ(output.group_set_id, 4);
    EXPECT_EQ(output.source_tier, Tier::DISK);
    EXPECT_EQ(output.target_tier, Tier::DEVICE);
    EXPECT_EQ(output.singleBlockAt(Tier::DISK), 71);
    EXPECT_EQ(output.blocksAt(Tier::DEVICE), (std::vector<BlockIdxType>{81}));
}

TEST(BlockTransferRequestConverterTest, EncodesBatchAcrossGroupSets) {
    MemoryOperationRequestPB request;
    const TransferDescriptor first  = TransferDescriptor::deviceToHost(0, {7}, 8);
    const TransferDescriptor second = TransferDescriptor::deviceToHost(2, {7, 9}, 8);

    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(request, makeTransferTask({first, second}), groupSets()));
    ASSERT_EQ(request.copy_items_size(), 2);
    EXPECT_EQ(request.copy_direction(), MemoryOperationRequestPB::D2H);
    EXPECT_EQ(wireGroupTags(request.copy_items(0)), (std::vector<std::string>{"group0"}));
    EXPECT_EQ(wireGroupTags(request.copy_items(1)), (std::vector<std::string>{"group3", "group4"}));

    std::vector<TransferDescriptor> descriptors;
    ASSERT_TRUE(BlockTransferRequestConverter::decodeTransfer(request, descriptors, groupSets()));
    ASSERT_EQ(descriptors.size(), 2u);
    EXPECT_EQ(descriptors[0].group_set_id, 0);
    EXPECT_EQ(descriptors[1].group_set_id, 2);
}

TEST(BlockTransferRequestConverterTest, DecodeRequiresOnlyPoolsUsedByTheDirection) {
    const std::vector<TransferDescriptor> inputs{
        TransferDescriptor::deviceToHost(0, {1}, 2),
        TransferDescriptor::hostToDevice(0, 2, {1}),
        TransferDescriptor::hostToDisk(0, 2, 3),
        TransferDescriptor::diskToDevice(0, 3, {1}),
    };
    for (const bool with_host : {false, true}) {
        for (const bool with_disk : {false, true}) {
            const auto group_sets = makeGroupSets(with_host, with_disk);
            for (const auto& input : inputs) {
                MemoryOperationRequestPB request;
                ASSERT_TRUE(
                    BlockTransferRequestConverter::encodeTransfer(request, makeTransferTask({input}), groupSets()));
                SCOPED_TRACE(::testing::Message() << "direction=" << request.copy_direction() << " host=" << with_host
                                                  << " disk=" << with_disk);
                const bool requires_host = input.source_tier == Tier::HOST || input.target_tier == Tier::HOST;
                const bool requires_disk = input.source_tier == Tier::DISK || input.target_tier == Tier::DISK;
                const bool expected      = (!requires_host || with_host) && (!requires_disk || with_disk);
                std::vector<TransferDescriptor> descriptors;
                EXPECT_EQ(BlockTransferRequestConverter::decodeTransfer(request, descriptors, group_sets), expected);
                if (expected) {
                    ASSERT_EQ(descriptors.size(), 1u);
                    EXPECT_TRUE(descriptors.front().isExecutable());
                } else {
                    EXPECT_TRUE(descriptors.empty());
                }
            }
        }
    }
}

TEST(BlockTransferRequestConverterTest, DecodeRejectsEmptyRequest) {
    MemoryOperationRequestPB        request;
    std::vector<TransferDescriptor> descriptors;

    EXPECT_FALSE(BlockTransferRequestConverter::decodeTransfer(request, descriptors, groupSets()));
    EXPECT_TRUE(descriptors.empty());
}

TEST(BlockTransferRequestConverterTest, DecodeRejectsUnknownGroupSet) {
    MemoryOperationRequestPB request;
    appendDeviceToHostItem(request, "missing");

    std::vector<TransferDescriptor> descriptors;
    EXPECT_FALSE(BlockTransferRequestConverter::decodeTransfer(request, descriptors, groupSets()));
    EXPECT_TRUE(descriptors.empty());
}

TEST(BlockTransferRequestConverterTest, DecodeRejectsPartialGroupSetMembership) {
    MemoryOperationRequestPB request;
    appendDeviceToHostItem(request, "group1");

    std::vector<TransferDescriptor> descriptors;
    EXPECT_FALSE(BlockTransferRequestConverter::decodeTransfer(request, descriptors, groupSets()));
    EXPECT_TRUE(descriptors.empty());
}

TEST(BlockTransferRequestConverterTest, DecodeContinuesPastPartialOverlapToUniqueExactMatch) {
    MemoryOperationRequestPB request;
    appendDeviceToHostItem(request, "group1");
    const auto& source  = groupSets()[1];
    auto        partial = makeTestGroupSet(
        0, source->topologyPtr(), source->groupTags(), source->devicePools(), source->hostPool(), source->diskPool());
    auto exact = makeTestGroupSet(
        1, source->topologyPtr(), {"group1"}, {source->devicePools()[0]}, source->hostPool(), source->diskPool());

    std::vector<TransferDescriptor> descriptors;
    ASSERT_TRUE(BlockTransferRequestConverter::decodeTransfer(request, descriptors, {partial, exact}));
    ASSERT_EQ(descriptors.size(), 1u);
    EXPECT_EQ(descriptors.front().group_set_id, 1u);
}

TEST(BlockTransferRequestConverterTest, DecodeRejectsMultipleExactGroupSetMatches) {
    MemoryOperationRequestPB request;
    appendDeviceToHostItem(request, "group1");
    const auto& source = groupSets()[1];
    auto        first  = makeTestGroupSet(
        0, source->topologyPtr(), {"group1"}, {source->devicePools()[0]}, source->hostPool(), source->diskPool());
    auto second = makeTestGroupSet(
        1, source->topologyPtr(), {"group1"}, {source->devicePools()[0]}, source->hostPool(), source->diskPool());

    std::vector<TransferDescriptor> descriptors;
    EXPECT_FALSE(BlockTransferRequestConverter::decodeTransfer(request, descriptors, {first, second}));
    EXPECT_TRUE(descriptors.empty());
}

TEST(BlockTransferRequestConverterTest, DecodeRejectsBatchContainingUnknownGroupSet) {
    MemoryOperationRequestPB request;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(
        request, makeTransferTask({TransferDescriptor::deviceToHost(0, {1}, 2)}), groupSets()));
    appendDeviceToHostItem(request, "missing");

    std::vector<TransferDescriptor> descriptors;
    EXPECT_FALSE(BlockTransferRequestConverter::decodeTransfer(request, descriptors, groupSets()));
    EXPECT_TRUE(descriptors.empty());
}

TEST(BlockTransferRequestConverterTest, DecodePreservesOriginalItemIndicesWhenSkippingEmptyGroupSets) {
    auto        groups = makeGroupSets();
    const auto& empty  = groups.back();
    const auto  stage  = CacheTopology::create(empty->topologyPtr()->groups(), {{0, {"group0", "group5"}}});
    empty->initialize(empty->groupSetId(), stage, empty->groupTags(), {}, 0);
    MemoryOperationRequestPB request;
    appendDeviceToHostItem(request, "group6");
    appendDeviceToHostItem(request, "group0");
    appendDeviceToHostItem(request, "group6");
    appendDeviceToHostItem(request, "group5");

    std::vector<TransferDescriptor> descriptors;
    std::vector<size_t>             item_indices;
    ASSERT_TRUE(BlockTransferRequestConverter::decodeTransfer(request, descriptors, groups, &item_indices));
    ASSERT_EQ(descriptors.size(), 2u);
    EXPECT_EQ(item_indices, (std::vector<size_t>{1, 3}));
    EXPECT_EQ(descriptors[0].group_set_id, 0u);
    EXPECT_EQ(descriptors[1].group_set_id, 3u);
}

TEST(BlockTransferRequestConverterTest, DecodeFailureDoesNotAppendDescriptorsOrItemIndices) {
    MemoryOperationRequestPB request;
    appendDeviceToHostItem(request, "group0");
    appendDeviceToHostItem(request, "group1");  // Partial overlap with {group1, group2}.
    std::vector<TransferDescriptor> descriptors{TransferDescriptor::deviceToHost(0, {1}, 2)};
    std::vector<size_t>             item_indices{9};

    EXPECT_FALSE(BlockTransferRequestConverter::decodeTransfer(request, descriptors, groupSets(), &item_indices));
    ASSERT_EQ(descriptors.size(), 1u);
    EXPECT_EQ(descriptors.front().source_blocks, (BlockIndicesType{1}));
    EXPECT_EQ(item_indices, (std::vector<size_t>{9}));
}

TEST(BlockTransferRequestConverterTest, DecodeRejectsBlocksInvalidForBlockPools) {
    const std::vector<TransferDescriptor> invalid_descriptors{
        TransferDescriptor::deviceToHost(0, {128}, 1),
        TransferDescriptor::deviceToHost(0, {1}, 0),
        TransferDescriptor::hostToDisk(0, 1, 128),
    };

    for (const TransferDescriptor& descriptor : invalid_descriptors) {
        MemoryOperationRequestPB request;
        ASSERT_TRUE(
            BlockTransferRequestConverter::encodeTransfer(request, makeTransferTask({descriptor}), groupSets()));
        expectDecodeFailure(request);
    }
}

TEST(BlockTransferRequestConverterTest, DecodeRejectsMissingDiskBlock) {
    MemoryOperationRequestPB request;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(
        request, makeTransferTask({TransferDescriptor::hostToDisk(0, 1, 2)}), groupSets()));
    request.mutable_copy_items(0)->clear_disk_block();

    expectDecodeFailure(request);
}

TEST(BlockTransferRequestConverterTest, DecodeIgnoresDiskBlockForDeviceHostDirection) {
    MemoryOperationRequestPB request;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(
        request, makeTransferTask({TransferDescriptor::deviceToHost(0, {1}, 2)}), groupSets()));
    request.mutable_copy_items(0)->set_disk_block(3);

    EXPECT_TRUE(decodeSingleTransfer(request).isExecutable());
}

TEST(BlockTransferRequestConverterTest, DecodeIgnoresDeviceBlocksForHostDiskDirection) {
    MemoryOperationRequestPB request;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(
        request, makeTransferTask({TransferDescriptor::hostToDisk(0, 1, 2)}), groupSets()));
    auto* group_block = request.mutable_copy_items(0)->add_group_blocks();
    group_block->set_tag("missing");
    group_block->set_block_id(0);

    EXPECT_TRUE(decodeSingleTransfer(request).isExecutable());
}

TEST(BlockTransferRequestConverterTest, DecodeIgnoresMemoryBlockForDiskToDeviceDirection) {
    MemoryOperationRequestPB request;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(
        request, makeTransferTask({TransferDescriptor::diskToDevice(0, 2, {1})}), groupSets()));
    request.mutable_copy_items(0)->set_mem_block(3);

    EXPECT_TRUE(decodeSingleTransfer(request).isExecutable());
}

TEST(BlockTransferRequestConverterTest, RestoresCanonicalPoolOrderFromMemberTags) {
    MemoryOperationRequestPB request;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(
        request, makeTransferTask({TransferDescriptor::hostToDevice(2, 21, {11, 12})}), groupSets()));
    request.mutable_copy_items(0)->mutable_group_blocks()->SwapElements(0, 1);

    const auto output = decodeSingleTransfer(request);
    ASSERT_TRUE(output.isExecutable());
    EXPECT_EQ(output.blocksAt(Tier::DEVICE), (std::vector<BlockIdxType>{11, 12}));
}

TEST(BlockTransferRequestConverterTest, ResolvesReorderedLocalGroupSetAndPoolSlotsByTag) {
    MemoryOperationRequestPB request;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(
        request, makeTransferTask({TransferDescriptor::hostToDevice(2, 21, {11, 12})}), groupSets()));

    const auto&                     source   = groupSets()[2];
    auto                            receiver = makeTestGroupSet(0,
                                     source->topologyPtr(),
                                                                {"group4", "group3"},
                                                                {source->devicePools()[1], source->devicePools()[0]},
                                     source->hostPool(),
                                     source->diskPool());
    std::vector<TransferDescriptor> descriptors;
    ASSERT_TRUE(BlockTransferRequestConverter::decodeTransfer(request, descriptors, {receiver}));
    ASSERT_EQ(descriptors.size(), 1u);
    EXPECT_EQ(descriptors.front().group_set_id, 0u);
    EXPECT_EQ(receiver->groupTags(), (std::vector<std::string>{"group4", "group3"}));
    EXPECT_EQ(descriptors.front().blocksAt(Tier::DEVICE), (BlockIndicesType{12, 11}));
}

TEST(BlockTransferRequestConverterTest, NewTagWireRoundTripsAndLegacyOnlyPayloadIsRejected) {
    MemoryOperationRequestPB encoded;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(
        encoded, makeTransferTask({TransferDescriptor::deviceToHost(2, {11, 12}, 21)}), groupSets()));
    ASSERT_EQ(encoded.copy_items_size(), 1);
    EXPECT_EQ(encoded.copy_items(0).deprecated_group_set_id(), 0u);
    for (const auto& block : encoded.copy_items(0).group_blocks()) {
        EXPECT_EQ(block.deprecated_group_id(), 0);
        EXPECT_FALSE(block.tag().empty());
    }

    std::string serialized;
    ASSERT_TRUE(encoded.SerializeToString(&serialized));
    MemoryOperationRequestPB parsed;
    ASSERT_TRUE(parsed.ParseFromString(serialized));
    EXPECT_TRUE(decodeSingleTransfer(parsed).isExecutable());

    MemoryOperationRequestPB legacy;
    legacy.set_copy_direction(MemoryOperationRequestPB::D2H);
    auto* legacy_item = legacy.add_copy_items();
    legacy_item->set_deprecated_group_set_id(2);
    legacy_item->set_mem_block(21);
    auto* legacy_block = legacy_item->add_group_blocks();
    legacy_block->set_deprecated_group_id(3);
    legacy_block->set_block_id(11);
    ASSERT_TRUE(legacy.SerializeToString(&serialized));
    ASSERT_TRUE(parsed.ParseFromString(serialized));
    expectDecodeFailure(parsed);
}

TEST(BlockTransferRequestConverterTest, RejectsMemberTagMismatch) {
    MemoryOperationRequestPB valid;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(
        valid, makeTransferTask({TransferDescriptor::hostToDevice(2, 21, {11, 12})}), groupSets()));

    MemoryOperationRequestPB unknown = valid;
    unknown.mutable_copy_items(0)->mutable_group_blocks(0)->set_tag("missing");
    expectDecodeFailure(unknown);

    MemoryOperationRequestPB duplicate = valid;
    duplicate.mutable_copy_items(0)->mutable_group_blocks(1)->set_tag(duplicate.copy_items(0).group_blocks(0).tag());
    expectDecodeFailure(duplicate);

    MemoryOperationRequestPB incomplete = valid;
    incomplete.mutable_copy_items(0)->mutable_group_blocks()->RemoveLast();
    expectDecodeFailure(incomplete);

    MemoryOperationRequestPB wrong_set = valid;
    wrong_set.mutable_copy_items(0)->set_group_tags(0, "group1");
    expectDecodeFailure(wrong_set);

    MemoryOperationRequestPB duplicate_set = valid;
    duplicate_set.mutable_copy_items(0)->set_group_tags(1, duplicate_set.copy_items(0).group_tags(0));
    expectDecodeFailure(duplicate_set);
}

TEST(BlockTransferRequestConverterTest, RejectsMixedDirections) {
    MemoryOperationRequestPB              request;
    const std::vector<TransferDescriptor> descriptors{
        TransferDescriptor::deviceToHost(0, {1}, 2),
        TransferDescriptor::hostToDevice(0, 2, {1}),
    };

    EXPECT_FALSE(BlockTransferRequestConverter::encodeTransfer(request, makeTransferTask(descriptors), groupSets()));
}

TEST(BlockTransferRequestConverterTest, CrcTransfersUseOrdinaryDirections) {
    auto                                  protected_groups = protectedGroupSets();
    const std::vector<TransferDescriptor> inputs{
        TransferDescriptor::hostToDevice(0, 2, {1}),
        TransferDescriptor::deviceToHost(0, {1}, 2),
        TransferDescriptor::hostToDisk(0, 1, 2),
        TransferDescriptor::diskToDevice(0, 2, {1}),
    };
    for (size_t index = 0; index < inputs.size(); ++index) {
        MemoryOperationRequestPB request;
        ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(
            request, makeTransferTask({inputs[index]}), protected_groups));
        std::vector<TransferDescriptor> decoded;
        ASSERT_TRUE(BlockTransferRequestConverter::decodeTransfer(request, decoded, protected_groups));
        ASSERT_EQ(decoded.size(), 1);
        EXPECT_EQ(decoded.front().source_tier, inputs[index].source_tier);
        EXPECT_EQ(decoded.front().target_tier, inputs[index].target_tier);
        MemoryOperationRequestPB ordinary_request;
        ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(
            ordinary_request, makeTransferTask({inputs[index]}), groupSets()));
        EXPECT_EQ(request.copy_direction(), ordinary_request.copy_direction());
        EXPECT_EQ(request.copy_items(0).SerializeAsString(), ordinary_request.copy_items(0).SerializeAsString());
    }
}

TEST(BlockTransferRequestConverterTest, CrcRoutesReorderedGroupSetsAndMembersByTag) {
    auto        sender_groups = protectedGroupSets();
    const auto& source        = sender_groups[2];
    auto        receiver      = makeTestGroupSet(0,
                                     source->topologyPtr(),
                                                 {"group4", "group3"},
                                                 {source->devicePools()[1], source->devicePools()[0]},
                                     source->hostPool(),
                                     source->diskPool());
    receiver->initialize(0,
                         receiver->topologyPtr(),
                         receiver->groupTags(),
                         block_transfer_engine_test::makeTestBackingLayout(receiver->payloadBytes(), true),
                         0);
    const std::vector<TransferDescriptor> inputs{
        TransferDescriptor::deviceToHost(2, {11, 12}, 21),
        TransferDescriptor::hostToDevice(2, 21, {11, 12}),
        TransferDescriptor::diskToDevice(2, 21, {11, 12}),
    };
    for (const auto& input : inputs) {
        MemoryOperationRequestPB request;
        ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(request, makeTransferTask({input}), sender_groups));
        EXPECT_EQ(request.copy_items(0).deprecated_group_set_id(), 0u);
        request.mutable_copy_items(0)->mutable_group_tags()->SwapElements(0, 1);
        request.mutable_copy_items(0)->mutable_group_blocks()->SwapElements(0, 1);
        std::string serialized;
        ASSERT_TRUE(request.SerializeToString(&serialized));
        MemoryOperationRequestPB parsed;
        ASSERT_TRUE(parsed.ParseFromString(serialized));

        std::vector<TransferDescriptor> decoded;
        ASSERT_TRUE(BlockTransferRequestConverter::decodeTransfer(parsed, decoded, {receiver}));
        ASSERT_EQ(decoded.size(), 1u);
        EXPECT_EQ(decoded.front().group_set_id, 0u);
        EXPECT_EQ(decoded.front().source_tier, input.source_tier);
        EXPECT_EQ(decoded.front().target_tier, input.target_tier);
        EXPECT_EQ(decoded.front().blocksAt(Tier::DEVICE), (BlockIndicesType{12, 11}));
    }
}

TEST(BlockTransferRequestConverterTest, CrcRejectsMalformedSecondItemWithoutPublishingFirstItem) {
    auto                     protected_groups = protectedGroupSets();
    MemoryOperationRequestPB valid;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(
        valid,
        makeTransferTask(
            {TransferDescriptor::hostToDevice(0, 21, {11}), TransferDescriptor::hostToDevice(2, 22, {12, 13})}),
        protected_groups));
    const auto sentinel = TransferDescriptor::hostToDisk(4, 41, 51);
    for (int corruption = 0; corruption < 4; ++corruption) {
        SCOPED_TRACE(corruption);
        MemoryOperationRequestPB malformed = valid;
        auto*                    item      = malformed.mutable_copy_items(1);
        switch (corruption) {
            case 0:
                item->set_group_tags(0, "unknown");
                break;
            case 1:
                item->mutable_group_blocks(1)->set_tag(item->group_blocks(0).tag());
                break;
            case 2:
                item->mutable_group_blocks()->RemoveLast();
                break;
            case 3:
                item->mutable_group_blocks(0)->set_block_id(128);
                break;
        }
        std::vector<TransferDescriptor> decoded{sentinel};
        EXPECT_FALSE(BlockTransferRequestConverter::decodeTransfer(malformed, decoded, protected_groups));
        ASSERT_EQ(decoded.size(), 1u);
        EXPECT_EQ(decoded.front().group_set_id, sentinel.group_set_id);
        EXPECT_EQ(decoded.front().source_blocks, sentinel.source_blocks);
        EXPECT_EQ(decoded.front().target_blocks, sentinel.target_blocks);
    }
}

TEST(BlockTransferRequestConverterTest, MixedGroupLayoutsRoundTripWithLocalCrcConfiguration) {
    auto        groups   = protectedGroupSets();
    const auto& ordinary = groups[2];
    ordinary->initialize(2, ordinary->topologyPtr(), ordinary->groupTags(), {}, 0);
    const auto               first  = TransferDescriptor::hostToDevice(0, 21, {11});
    const auto               second = TransferDescriptor::hostToDevice(2, 22, {12, 13});
    MemoryOperationRequestPB request;
    ASSERT_TRUE(BlockTransferRequestConverter::encodeTransfer(request, makeTransferTask({first, second}), groups));
    EXPECT_EQ(request.copy_direction(), MemoryOperationRequestPB::H2D);
    std::vector<TransferDescriptor> decoded;
    ASSERT_TRUE(BlockTransferRequestConverter::decodeTransfer(request, decoded, groups));
    ASSERT_EQ(decoded.size(), 2u);
    EXPECT_EQ(decoded[0].group_set_id, 0u);
    EXPECT_EQ(decoded[1].group_set_id, 2u);
    EXPECT_EQ(decoded[0].source_blocks, first.source_blocks);
    EXPECT_EQ(decoded[0].target_blocks, first.target_blocks);
    EXPECT_EQ(decoded[1].source_blocks, second.source_blocks);
    EXPECT_EQ(decoded[1].target_blocks, second.target_blocks);
    EXPECT_TRUE(groups[decoded[0].group_set_id]->crcEnabled());
    EXPECT_FALSE(groups[decoded[1].group_set_id]->crcEnabled());
}

TEST(BlockTransferRequestConverterTest, ResponseDefaultCodeMeansSuccess) {
    MemoryOperationResponsePB response;
    response.add_block_errors(MemoryOperationResponsePB::OK);
    MemoryOperationResponsePB received;
    ASSERT_TRUE(received.ParseFromString(response.SerializeAsString()));
    EXPECT_EQ(received.code(), MemoryOperationResponsePB::OK);
    const auto result = BlockTransferRequestConverter::decodeTransferResult(received, 1);
    EXPECT_TRUE(result.ok());
    // Legacy responses omit the safety field; success alone supplies no proof.
    EXPECT_FALSE(result.buffer_safe);
    EXPECT_EQ(result.copy_error, CacheCopyError::NONE);
    EXPECT_EQ(result.block_errors, std::vector<CacheCopyError>{CacheCopyError::NONE});
}

TEST(BlockTransferRequestConverterTest, ResponseCodePreservesEveryCopyFailure) {
    for (auto error : {CacheCopyError::NOT_EXECUTED,
                       CacheCopyError::COPY_FAILED,
                       CacheCopyError::INVALID_REQUEST,
                       CacheCopyError::IO_FAILED,
                       CacheCopyError::CRC_MISMATCH}) {
        SCOPED_TRACE(cacheCopyErrorName(error));
        TransferResult expected(ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "injected transfer failure"), error);
        expected.expandBlockErrors(1);
        MemoryOperationResponsePB response;
        BlockTransferRequestConverter::encodeTransferResult(response, expected);
        MemoryOperationResponsePB received;
        ASSERT_TRUE(received.ParseFromString(response.SerializeAsString()));
        const auto result = BlockTransferRequestConverter::decodeTransferResult(received, 1);
        EXPECT_FALSE(result.ok());
        EXPECT_EQ(result.copy_error, error);
        EXPECT_EQ(result.status.code(), expected.status.code());
        EXPECT_EQ(result.status.ToString(), expected.status.ToString());
        EXPECT_EQ(result.block_errors, expected.block_errors);
    }
}

TEST(BlockTransferRequestConverterTest, ResponseReportsHighestCopyErrorForEntireBatch) {
    const ErrorInfo failure(ErrorCode::EXECUTION_EXCEPTION, "batch failed");
    EXPECT_EQ(BlockTransferRequestConverter::encodeCode(CacheCopyError::NONE), MemoryOperationResponsePB::OK);
    EXPECT_EQ(BlockTransferRequestConverter::encodeCode(CacheCopyError::COPY_FAILED),
              MemoryOperationResponsePB::COPY_FAILED);
    TransferResult result(failure, CacheCopyError::IO_FAILED);
    result.merge({failure, CacheCopyError::CRC_MISMATCH});
    MemoryOperationResponsePB response;
    BlockTransferRequestConverter::encodeTransferResult(response, result);
    MemoryOperationResponsePB received;
    ASSERT_TRUE(received.ParseFromString(response.SerializeAsString()));
    EXPECT_EQ(received.code(), MemoryOperationResponsePB::CRC_MISMATCH);
    EXPECT_EQ(BlockTransferRequestConverter::decodeCode(received.code()), CacheCopyError::CRC_MISMATCH);
}

TEST(BlockTransferRequestConverterTest, ResponseRoundTripPreservesMixedBlockOutcomes) {
    TransferResult result(TransferStatus::CRC_MISMATCH);
    result.buffer_safe  = true;
    result.block_errors = {
        CacheCopyError::NONE, CacheCopyError::NOT_EXECUTED, CacheCopyError::CRC_MISMATCH, CacheCopyError::IO_FAILED};
    MemoryOperationResponsePB response;
    BlockTransferRequestConverter::encodeTransferResult(response, result);
    MemoryOperationResponsePB received;
    ASSERT_TRUE(received.ParseFromString(response.SerializeAsString()));
    const auto decoded = BlockTransferRequestConverter::decodeTransferResult(received, 4);
    EXPECT_FALSE(decoded.ok());
    EXPECT_TRUE(decoded.buffer_safe);
    EXPECT_EQ(decoded.copy_error, CacheCopyError::CRC_MISMATCH);
    EXPECT_EQ(decoded.block_errors, result.block_errors);
    EXPECT_EQ(decoded.status.ToString(), result.status.ToString());

    const auto incomplete = BlockTransferRequestConverter::decodeTransferResult(received, 5);
    EXPECT_FALSE(incomplete.ok());
    EXPECT_FALSE(incomplete.buffer_safe);
    EXPECT_EQ(incomplete.status.code(), ErrorCode::TRANSFER_COMPLETION_UNKNOWN);
    EXPECT_EQ(incomplete.copy_error, CacheCopyError::RPC_FAILED);
    EXPECT_EQ(incomplete.block_errors, std::vector<CacheCopyError>(5, CacheCopyError::RPC_FAILED));
}

TEST(BlockTransferRequestConverterTest, ResponsePreservesMergedMessagesAndOriginalErrorCode) {
    TransferResult result(ErrorInfo(ErrorCode::DEADLINE_EXCEEDED, "batch 0 timed out"));
    result.merge(ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "batch 1 copy failed"));
    result.expandBlockErrors(2);
    MemoryOperationResponsePB response;
    BlockTransferRequestConverter::encodeTransferResult(response, result);
    MemoryOperationResponsePB received;
    ASSERT_TRUE(received.ParseFromString(response.SerializeAsString()));
    const auto decoded = BlockTransferRequestConverter::decodeTransferResult(received, 2);
    EXPECT_EQ(decoded.status.code(), ErrorCode::DEADLINE_EXCEEDED);
    EXPECT_EQ(decoded.status.ToString(), "batch 0 timed out; batch 1 copy failed");
    EXPECT_EQ(decoded.block_errors, result.block_errors);

    TransferResult success;
    success.expandBlockErrors(2);
    BlockTransferRequestConverter::encodeTransferResult(response, success);
    const auto completed = BlockTransferRequestConverter::decodeTransferResult(response, 2);
    EXPECT_TRUE(completed.ok());
    EXPECT_TRUE(completed.status.ToString().empty());
    EXPECT_EQ(completed.block_errors, success.block_errors);
}

TEST(BlockTransferRequestConverterTest, EncodeRejectsEmptyTaskAndNullGroupSets) {
    MemoryOperationRequestPB empty;
    EXPECT_FALSE(BlockTransferRequestConverter::encodeTransfer(empty, makeTransferTask({}), groupSets()));
    auto groups = makeGroupSets();
    groups[0].reset();
    MemoryOperationRequestPB first_null;
    EXPECT_FALSE(BlockTransferRequestConverter::encodeTransfer(
        first_null, makeTransferTask({TransferDescriptor::deviceToHost(0, {11}, 21)}), groups));
    MemoryOperationRequestPB second_null;
    EXPECT_FALSE(BlockTransferRequestConverter::encodeTransfer(
        second_null,
        makeTransferTask(
            {TransferDescriptor::deviceToHost(2, {12, 13}, 22), TransferDescriptor::deviceToHost(0, {11}, 21)}),
        groups));
}

}  // namespace
}  // namespace rtp_llm
