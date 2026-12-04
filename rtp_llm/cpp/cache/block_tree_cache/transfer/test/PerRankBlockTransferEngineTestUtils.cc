#include "rtp_llm/cpp/cache/block_tree_cache/transfer/test/PerRankBlockTransferEngineTestUtils.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include <dirent.h>
#include <unistd.h>

#include "rtp_llm/cpp/cache/MHAKVCacheSpec.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/LinearGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/SWAGroupSet.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/models_py/bindings/CrcBlockCopy.h"

namespace rtp_llm::block_transfer_engine_test {
namespace {

class TransferDiagnosticsEnvironment final: public ::testing::Environment {
public:
    void SetUp() override {
        // Native workers need an appender to emit lifecycle evidence.
        // Initialize before any worker/registry is created.
        ASSERT_TRUE(initLogger());
    }
};

[[maybe_unused]] const auto* diagnostics_environment =
    ::testing::AddGlobalTestEnvironment(new TransferDiagnosticsEnvironment());

std::string makeTempDir(const char* name) {
    std::string       path = std::string("/tmp/") + name + "_XXXXXX";
    std::vector<char> writable(path.begin(), path.end());
    writable.push_back('\0');
    char* result = ::mkdtemp(writable.data());
    RTP_LLM_CHECK(result != nullptr);
    return result;
}

void removeTempDir(const std::string& path) {
    DIR* dir = ::opendir(path.c_str());
    if (dir != nullptr) {
        while (auto* entry = ::readdir(dir)) {
            const std::string name = entry->d_name;
            if (name != "." && name != "..") {
                std::remove((path + "/" + name).c_str());
            }
        }
        ::closedir(dir);
    }
    ::rmdir(path.c_str());
}

}  // namespace

TestGroupConfig makeTestGroupBase(CacheGroupPolicy policy,
                                  std::vector<int> layer_ids,
                                  size_t           kv_block_stride_bytes,
                                  size_t           kv_scale_stride_bytes,
                                  uint32_t         block_num,
                                  size_t           seq_size_per_block) {
    GroupBase group;
    auto      spec  = test::makeResolvedMhaSpec(DataType::TYPE_UINT8, 1, 1, seq_size_per_block, "test");
    group.spec      = std::make_shared<test::TestLayoutSpec>(*spec, kv_block_stride_bytes, kv_scale_stride_bytes);
    group.policy    = policy;
    group.block_num = block_num;
    return {std::move(group), std::move(layer_ids)};
}

std::shared_ptr<const CacheTopology> makeTestTopology(std::vector<TestGroupConfig> group_configs) {
    std::vector<GroupBase>        groups;
    std::vector<std::vector<int>> layers_by_group;
    groups.reserve(group_configs.size());
    layers_by_group.reserve(group_configs.size());
    for (auto& config : group_configs) {
        groups.push_back(std::move(config.group));
        layers_by_group.push_back(std::move(config.layer_ids));
    }
    RTP_LLM_CHECK(!groups.empty());
    for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
        RTP_LLM_CHECK(groups[group_id].spec != nullptr);
        RTP_LLM_CHECK(!layers_by_group[group_id].empty());
        for (int layer_id : layers_by_group[group_id]) {
            RTP_LLM_CHECK(layer_id >= 0);
        }
    }
    return test::makeIndexedTestTopology(std::move(groups), layers_by_group);
}

void encodeTestRecord(void* data, size_t payload_bytes) {
    auto*      bytes   = static_cast<uint8_t*>(data);
    const auto encoded = CrcCopyWorkspace::encodedBytes(payload_bytes);
    std::memset(bytes + payload_bytes, 0, encoded - payload_bytes);
    uint32_t crc = ~uint32_t{0};
    for (size_t i = 0; i < payload_bytes; ++i) {
        crc ^= bytes[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1) ? 0x82f63b78u : 0u);
    }
    crc = ~crc;
    std::memcpy(bytes + encoded - sizeof(crc), &crc, sizeof(crc));
}

BackingLayout makeTestBackingLayout(size_t payload_bytes, bool enable_crc, bool physical_geometry) {
    const size_t storage_bytes = enable_crc ? CrcCopyWorkspace::encodedBytes(payload_bytes) : payload_bytes;
    return {physical_geometry ? payload_bytes : 0, storage_bytes, ((storage_bytes + 4095) / 4096) * 4096, enable_crc};
}

GroupSet::Members makeTestMembers(const CacheTopology& topology, const std::vector<std::string>& tags) {
    GroupSet::Members members;
    for (const auto& tag : tags) {
        members.emplace_back(topology.group(tag), topology.layerIdsForGroup(tag));
    }
    return members;
}

GroupSetPtr makeTestGroupSet(size_t                               group_set_id,
                             std::shared_ptr<const CacheTopology> topology,
                             std::vector<std::string>             group_tags,
                             std::vector<DeviceBlockPoolPtr>      device_pools,
                             std::shared_ptr<HostBlockPool>       host_pool,
                             DiskBlockPoolPtr                     disk_pool,
                             bool                                 enable_crc,
                             size_t                               physical_payload_bytes) {
    RTP_LLM_CHECK(topology != nullptr);
    const auto members = makeTestMembers(*topology, group_tags);
    return makeTestGroupSet(group_set_id,
                            members,
                            std::move(group_tags),
                            std::move(device_pools),
                            std::move(host_pool),
                            std::move(disk_pool),
                            enable_crc,
                            physical_payload_bytes);
}

GroupSetPtr makeTestGroupSet(size_t                          group_set_id,
                             const GroupSet::Members&        available_members,
                             std::vector<std::string>        group_tags,
                             std::vector<DeviceBlockPoolPtr> device_pools,
                             std::shared_ptr<HostBlockPool>  host_pool,
                             DiskBlockPoolPtr                disk_pool,
                             bool                            enable_crc,
                             size_t                          physical_payload_bytes) {
    RTP_LLM_CHECK(!group_tags.empty());
    GroupSet::Members members;
    for (const auto& tag : group_tags) {
        const auto match = std::find_if(available_members.begin(), available_members.end(), [&](const auto& member) {
            return member.first.tag == tag;
        });
        RTP_LLM_CHECK(match != available_members.end());
        members.push_back(*match);
    }
    const auto& first = members.front().first;

    GroupSetPtr group_set;
    switch (first.policy.group_type) {
        case CacheGroupType::FULL:
            group_set = std::make_shared<FullGroupSet>(device_pools, host_pool, disk_pool);
            break;
        case CacheGroupType::SWA:
            group_set = std::make_shared<SWAGroupSet>(static_cast<size_t>(first.policy.sliding_window_size),
                                                      first.seqSizePerBlock(),
                                                      device_pools,
                                                      host_pool,
                                                      disk_pool);
            break;
        case CacheGroupType::LINEAR:
            group_set = std::make_shared<LinearGroupSet>(device_pools, host_pool, disk_pool);
            break;
    }
    RTP_LLM_CHECK(group_set != nullptr);
    size_t payload_bytes = physical_payload_bytes;
    if (payload_bytes == 0) {
        for (const auto& [group, layers] : members) {
            payload_bytes += (group.kvBlockStrideBytes() + group.kvScaleStrideBytes()) * layers.size();
        }
    }
    group_set->initialize(group_set_id,
                          std::move(members),
                          makeTestBackingLayout(payload_bytes, enable_crc, physical_payload_bytes > 0),
                          0);
    return group_set;
}

DeviceBlockPoolPtr makeTestDevicePool(const std::vector<std::pair<size_t, size_t>>& layer_bytes,
                                      size_t                                        usable_count,
                                      const std::string&                            pool_name) {
    RTP_LLM_CHECK(!layer_bytes.empty());
    const size_t physical_block_count = usable_count + 1;
    auto         config               = std::make_shared<DeviceBlockPoolConfig>();
    config->pool_type                 = BlockPoolType::DEVICE;
    config->pool_name                 = pool_name;
    config->physical_block_count      = physical_block_count;
    config->use_device_malloc_backing = true;

    size_t offset = 0;
    for (const auto& [kv_bytes, scale_bytes] : layer_bytes) {
        MemoryLayoutConfig layout;
        layout.layer_num                = 1;
        layout.block_num                = static_cast<uint32_t>(physical_block_count);
        layout.dtype                    = TYPE_INT8;
        layout.kv_cache_offset_bytes    = offset;
        layout.kv_block_stride_bytes    = kv_bytes;
        layout.kv_block_pool_size_bytes = physical_block_count * kv_bytes;
        layout.block_stride_bytes       = kv_bytes + scale_bytes;
        layout.total_size_bytes         = layout.kv_block_pool_size_bytes;
        offset += layout.kv_block_pool_size_bytes;
        if (scale_bytes > 0) {
            layout.enable_kv_scale          = true;
            layout.kv_scale_offset_bytes    = offset;
            layout.kv_scale_stride_bytes    = scale_bytes;
            layout.kv_scale_pool_size_bytes = physical_block_count * scale_bytes;
            layout.total_size_bytes += layout.kv_scale_pool_size_bytes;
            offset += layout.kv_scale_pool_size_bytes;
        }
        layout.local_head_num_kv          = 1;
        layout.seq_size_per_block         = 1;
        layout.kernel_blocks_per_kv_block = 1;
        config->memory_layouts.push_back(layout);
    }
    config->total_size_bytes = offset;

    auto pool = std::make_shared<DeviceBlockPool>(std::move(config));
    RTP_LLM_CHECK(pool->init());
    return pool;
}

std::shared_ptr<HostBlockPool> makeHostPool(size_t payload_bytes, size_t usable_count, bool enable_crc) {
    auto config                  = std::make_shared<HostBlockPoolConfig>();
    config->pool_type            = BlockPoolType::HOST;
    config->pool_name            = "per_rank_transfer_engine_host";
    config->physical_block_count = usable_count + 1;
    config->payload_bytes                  = payload_bytes;
    const size_t storage_bytes             = enable_crc ? ((payload_bytes + 4 + 15) / 16) * 16 : payload_bytes;
    config->stride_bytes                   = ((storage_bytes + 4095) / 4096) * 4096;
    config->alignment                      = 4096;

    auto pool = std::make_shared<HostBlockPool>(config);
    RTP_LLM_CHECK(pool->init());
    return pool;
}

TempDirGuard::TempDirGuard(const char* name): path(makeTempDir(name)) {}

TempDirGuard::~TempDirGuard() {
    removeTempDir(path);
}

std::shared_ptr<DiskBlockPool> makeDiskPool(size_t                       payload_bytes,
                                            size_t                       usable_count,
                                            const std::string&           work_dir,
                                            std::unique_ptr<DiskBlockIO> io,
                                            const std::string&           pool_name,
                                            bool                         buffered_io,
                                            bool                         enable_crc) {
    const size_t storage_bytes = enable_crc ? ((payload_bytes + 4 + 15) / 16) * 16 : payload_bytes;
    const size_t stride_bytes  = ((storage_bytes + 4095) / 4096) * 4096;

    auto config                            = std::make_shared<DiskBlockPoolConfig>();
    config->pool_type                      = BlockPoolType::DISK;
    config->pool_name                      = pool_name;
    config->work_dir                       = work_dir;
    config->local_rank                     = 0;
    config->world_rank                     = 0;
    config->disk_size_bytes                = stride_bytes * (usable_count + 1);
    config->payload_bytes                  = payload_bytes;
    config->stride_bytes                   = stride_bytes;
    config->buffered_io                    = buffered_io;

    auto pool = std::make_shared<DiskBlockPool>(config, std::move(io));
    RTP_LLM_CHECK(pool->init());
    return pool;
}

StatusDiskBlockIO::StatusDiskBlockIO(DiskBlockIOStatus status): status_(status) {}

DiskBlockIOStatus StatusDiskBlockIO::openAndPreallocate(const std::string&, size_t, bool) {
    return DiskBlockIOStatus::OK;
}

DiskBlockIOStatus StatusDiskBlockIO::read(uint64_t, void*, size_t) {
    return status_;
}

DiskBlockIOStatus StatusDiskBlockIO::write(uint64_t, const void*, size_t) {
    return status_;
}

DiskBlockIOStatus StatusDiskBlockIO::read(const std::vector<DiskRead>&) {
    return status_;
}

DiskBlockIOStatus StatusDiskBlockIO::write(const std::vector<DiskWrite>&) {
    return status_;
}

void StatusDiskBlockIO::close() {}

std::string StatusDiskBlockIO::debugString() const {
    return "StatusDiskBlockIO";
}

void StatusDiskBlockIO::setStatus(DiskBlockIOStatus status) {
    status_ = status;
}

DiskBlockIOStatus DirectAlignmentDiskBlockIO::openAndPreallocate(const std::string&, size_t bytes, bool buffered_io) {
    data_.assign(bytes, 0);
    buffered_io_ = buffered_io;
    return DiskBlockIOStatus::OK;
}

DiskBlockIOStatus DirectAlignmentDiskBlockIO::read(uint64_t offset, void* dst, size_t bytes) {
    if (!aligned(offset, dst, bytes) || offset + bytes > data_.size()) {
        return DiskBlockIOStatus::ALIGNMENT_ERROR;
    }
    std::memcpy(dst, data_.data() + offset, bytes);
    last_read_bytes_ = bytes;
    return DiskBlockIOStatus::OK;
}

DiskBlockIOStatus DirectAlignmentDiskBlockIO::write(uint64_t offset, const void* src, size_t bytes) {
    if (!aligned(offset, src, bytes) || offset + bytes > data_.size()) {
        return DiskBlockIOStatus::ALIGNMENT_ERROR;
    }
    std::memcpy(data_.data() + offset, src, bytes);
    last_write_bytes_ = bytes;
    return DiskBlockIOStatus::OK;
}

DiskBlockIOStatus DirectAlignmentDiskBlockIO::read(const std::vector<DiskRead>& reads) {
    for (const DiskRead& item : reads) {
        const DiskBlockIOStatus status = read(item.offset, item.buffer, item.bytes);
        if (status != DiskBlockIOStatus::OK) {
            return status;
        }
    }
    return DiskBlockIOStatus::OK;
}

DiskBlockIOStatus DirectAlignmentDiskBlockIO::write(const std::vector<DiskWrite>& writes) {
    for (const DiskWrite& item : writes) {
        const DiskBlockIOStatus status = write(item.offset, item.buffer, item.bytes);
        if (status != DiskBlockIOStatus::OK) {
            return status;
        }
    }
    return DiskBlockIOStatus::OK;
}

void DirectAlignmentDiskBlockIO::close() {}

std::string DirectAlignmentDiskBlockIO::debugString() const {
    return "DirectAlignmentDiskBlockIO";
}

size_t DirectAlignmentDiskBlockIO::lastReadBytes() const {
    return last_read_bytes_;
}

size_t DirectAlignmentDiskBlockIO::lastWriteBytes() const {
    return last_write_bytes_;
}

bool DirectAlignmentDiskBlockIO::bufferedIo() const {
    return buffered_io_;
}

bool DirectAlignmentDiskBlockIO::aligned(uint64_t offset, const void* buffer, size_t bytes) {
    const auto addr = reinterpret_cast<uintptr_t>(buffer);
    return offset % kAlignment == 0 && addr % kAlignment == 0 && bytes % kAlignment == 0;
}

BlockIdxType poolMalloc(IBlockPool& pool) {
    auto block = pool.malloc();
    return block.has_value() ? *block : NULL_BLOCK_IDX;
}

void releasePoolBlock(IBlockPool& pool, BlockIdxType block) {
    pool.incTreeRef(block, BlockTreeRefType::EVICT);
    pool.decTreeRef(block, BlockTreeRefType::EVICT);
}

TransferDescriptor makeDescriptor(Tier                             source_tier,
                                  Tier                             target_tier,
                                  const std::vector<BlockIdxType>& device_blocks,
                                  BlockIdxType                     host_block,
                                  BlockIdxType                     disk_block,
                                  size_t                           group_set_id) {
    TransferDescriptor desc;
    desc.group_set_id = group_set_id;
    desc.source_tier  = source_tier;
    desc.target_tier  = target_tier;

    if (source_tier == Tier::DEVICE || (source_tier != Tier::HOST && source_tier != Tier::DISK)) {
        desc.source_blocks = device_blocks;
    } else {
        desc.source_blocks = {source_tier == Tier::HOST ? host_block : disk_block};
    }
    if (target_tier == Tier::DEVICE || (target_tier != Tier::HOST && target_tier != Tier::DISK)) {
        desc.target_blocks = device_blocks;
    } else {
        desc.target_blocks = {target_tier == Tier::HOST ? host_block : disk_block};
    }
    return desc;
}

bool executeSucceeded(const std::shared_ptr<PerRankBlockTransferEngine>& engine, const TransferDescriptor& desc) {
    auto context = engine->execute(makeTransferTask({desc}));
    context->waitDone();
    return context->success();
}

void expectStatus(const std::shared_ptr<PerRankBlockTransferEngine>& engine,
                  const TransferDescriptor&                          desc,
                  TransferStatus                                     expected) {
    auto context = engine->execute(makeTransferTask({desc}));
    ASSERT_NE(context, nullptr);
    context->waitDone();
    EXPECT_EQ(context->success(), expected == TransferStatus::OK);

    const ErrorInfo error_info = context->errorInfo();
    if (expected == TransferStatus::OK) {
        EXPECT_TRUE(error_info.ok());
    } else {
        EXPECT_FALSE(error_info.ok());
        EXPECT_FALSE(error_info.ToString().empty());
        if (expected == TransferStatus::INVALID_ARGS) {
            EXPECT_EQ(error_info.code(), ErrorCode::INVALID_PARAMS);
        } else {
            EXPECT_EQ(error_info.code(), ErrorCode::EXECUTION_EXCEPTION);
        }
    }
}

}  // namespace rtp_llm::block_transfer_engine_test
