#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "rtp_llm/cpp/cache/connector/remote_connector/RemoteConnector.h"
#include "rtp_llm/cpp/cache/KVCacheAllocator.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "autil/EnvUtil.h"

using namespace rtp_llm;
using namespace rtp_llm::remote_connector;

namespace rtp_llm {

namespace remote_connector {
bool operator==(const GroupPolicy::SpecInfo& lhs, const GroupPolicy::SpecInfo& rhs) {
    return lhs.group_id == rhs.group_id && lhs.tp_rank == rhs.tp_rank;
}
}  // namespace remote_connector

namespace test {

class FakeKVCacheAllocator: public KVCacheAllocator {
public:
    FakeKVCacheAllocator(const CacheConfig&          config,
                         const std::vector<int32_t>& full_group_ids,
                         const std::vector<int32_t>& other_group_ids,
                         size_t                      per_group_layer_num):
        KVCacheAllocator(config) {
        for (int32_t full_group_id : full_group_ids) {
            for (int i = 0; i < per_group_layer_num; i++) {
                fake_layout_.layer_to_groups.push_back(full_group_id);
            }
        }
        for (int32_t other_group_id : other_group_ids) {
            for (int i = 0; i < per_group_layer_num; i++) {
                fake_layout_.layer_to_groups.push_back(other_group_id);
            }
        }
    }
    void free(const FreeInfo& free_info) override {
        return;
    }
    void insertIntoCache(const InsertInfo& insert_info) override {
        return;
    }
    BlockAddrInfo convertIndexToAddr(int layer_id, int block_id) const override {
        return {};
    }
    std::vector<BlockInfo> convertIndexToBuffer(int layer_id, int block_id) const override {
        return {};
    }
    std::vector<BlockInfo>
    convertIndexToBuffer(int layer_id, int block_id, int partition_count, int partition_id) const override {
        return {};
    }
    CacheLayerLayout allLayerCacheBase() const override {
        return fake_layout_;
    }
    int singleBatchNeedBlocks(const BatchKVCacheResourcePtr& batch_kv_cache_resource,
                              int                            seq_len,
                              int                            reserve_step) const override {
        return 0;
    }
    int getNeedBlocks(const MallocInfo& malloc_info) const override {
        return 0;
    }
    std::shared_ptr<KVCacheResource> incrKVCacheRef(const KVCacheResource& kvcache_resource,
                                                    const CacheKeysType&   cache_keys,
                                                    bool                   is_connector = false) override {
        return {};
    }
    void decrKVCacheRef(const KVCacheResource& kvcache_resource, bool is_connector = false) override {
        return;
    }
    bool updateKVBlock(const BatchKVCacheResourcePtr& batch_kv_cache_resource,
                       const std::vector<int>&        block_src_batch,
                       bool                           copy_last_block,
                       std::vector<BlockIdPair>&      block_update_mapping) override {
        return false;
    }
    int seqSizePerBlock() const override {
        return 0;
    }

    bool doInit() override {
        return true;
    }

    void regUserMr(size_t model_id) {
        return;
    }
    size_t freeBlocksNum() const {
        return 0;
    }
    size_t availableBlocksNum() const {
        return 0;
    }
    size_t availableTokensNum() const {
        return 0;
    }
    size_t totalBlocksNum() const {
        return 0;
    }

    KVCacheBuffer kvCacheBuffer() const {
        return {};
    }

    void clearCache() {
        return;
    }

protected:
    MallocResult incrMalloc(const MallocInfo& malloc_info) override {
        return {};
    }
    MallocResult initMallocForCommonLen(const MallocInfo& malloc_info) override {
        return {};
    }

private:
    CacheLayerLayout fake_layout_;
};

class RemoteConnectorInternalTest: public ::testing::Test {
public:
    void SetUp() override {
        rtp_llm::initLogger();
        auto mha_spec                = std::make_shared<MHAKVCacheSpec>();
        mha_spec->layer_num          = layer_num_;
        mha_spec->local_head_num_kv  = 8;
        mha_spec->size_per_head      = 128;
        mha_spec->seq_size_per_block = 8;
        mha_spec->dtype              = rtp_llm::DataType::TYPE_FP16;
        mha_spec->type               = KVCacheSpecType::MultiHeadAttention;
        cache_config_.block_num      = 8;
        cache_config_.cache_specs.push_back(mha_spec);
        byte_size_per_block_           = static_cast<size_t>(mha_spec->block_size_bytes() * mha_spec->layer_num);
        cache_config_.block_size_bytes = byte_size_per_block_;
        cache_config_.dtype            = rtp_llm::DataType::TYPE_FP16;
        cache_config_.group_types.push_back(CacheGroupType::FULL);
        cache_config_.group_types.push_back(CacheGroupType::LINEAR);
        cache_config_.group_types.push_back(CacheGroupType::LINEAR);
        cache_config_.full_group_num   = 1;
        cache_config_.linear_group_num = 2;
    }

    void TearDown() override {}

private:
    std::shared_ptr<RemoteConnector> getFullLinearPolicyConnector() const {
        std::vector<int32_t> full_group_ids({0});
        std::vector<int32_t> linear_group_ids({1, 2});
        auto                 allocator =
            std::make_shared<FakeKVCacheAllocator>(cache_config_, full_group_ids, linear_group_ids, layer_num_);
        return std::shared_ptr<RemoteConnector>(new RemoteConnector(
            cache_config_, kv_cache_config_, runtime_config_, parallelism_config_, sp_config_, nullptr, 0, allocator));
    }

    CacheConfig                cache_config_;
    KVCacheConfig              kv_cache_config_;
    RuntimeConfig              runtime_config_;
    ParallelismConfig          parallelism_config_;
    SpeculativeExecutionConfig sp_config_;
    size_t                     byte_size_per_block_ = 0;
    constexpr static int       layer_num_           = 10;
};

TEST_F(RemoteConnectorInternalTest, test_genClientConfig) {
    {
        auto connector = getFullLinearPolicyConnector();
        ASSERT_TRUE(connector->group_policy_->init());
        auto config_map = connector->genClientConfig();
        ASSERT_EQ(1, config_map.size());
    }
    {
        auto connector = getFullLinearPolicyConnector();
        ASSERT_TRUE(connector->group_policy_->init());

        auto config_map_1 = connector->genClientConfig();
        autil::EnvUtil::setEnv("BIZ_NAME", "test_biz");
        auto config_map_2 = connector->genClientConfig();
        autil::EnvUtil::unsetEnv("BIZ_NAME");
    }
}

TEST_F(RemoteConnectorInternalTest, test_genClientConfig_kvLayoutIsolation) {
    auto make_layout_and_id = [&](KvCacheDataType      kv_dtype,
                                  IndexerKvCacheFormat idx_fmt) -> std::pair<std::string, std::string> {
        AttentionConfigs attn;
        attn.use_mla                 = true;
        attn.is_sparse               = true;
        attn.kv_lora_rank            = 512;
        attn.rope_head_dim           = 64;
        attn.indexer_head_dim        = 128;
        attn.tokens_per_block        = 64;
        attn.kv_cache_dtype          = kv_dtype;
        attn.indexer_kv_cache_format = idx_fmt;

        auto spec        = std::make_shared<MLAKVCacheSpec>(attn, parallelism_config_);
        spec->layer_num  = layer_num_;
        spec->dtype      = (kv_dtype == KvCacheDataType::NVFP4) ? DataType::TYPE_UINT8 : DataType::TYPE_FP8_E4M3;

        CacheConfig cfg;
        cfg.layer_num             = layer_num_;
        cfg.layer_all_num         = layer_num_;
        cfg.block_num             = 8;
        cfg.seq_size_per_block    = 64;
        cfg.use_mla               = true;
        cfg.is_sparse             = true;
        cfg.dtype                 = spec->dtype;
        cfg.kv_block_stride_bytes = spec->block_size_bytes();
        cfg.kv_scale_stride_bytes = spec->scale_block_size_bytes();
        cfg.kv_block_size_bytes   = static_cast<size_t>(layer_num_) * cfg.kv_block_stride_bytes;
        cfg.kv_scale_size_bytes   = static_cast<size_t>(layer_num_) * cfg.kv_scale_stride_bytes;
        cfg.block_size_bytes      = cfg.kv_block_size_bytes + cfg.kv_scale_size_bytes;
        cfg.cache_specs.push_back(spec);
        cfg.group_types.push_back(CacheGroupType::FULL);
        cfg.full_group_num   = 1;
        cfg.linear_group_num = 0;

        auto allocator =
            std::make_shared<FakeKVCacheAllocator>(cfg, std::vector<int32_t>{0}, std::vector<int32_t>{}, layer_num_);
        KVCacheConfig kv_cfg;
        kv_cfg.fp8_kv_cache   = (kv_dtype == KvCacheDataType::FP8) ? 1 : 0;
        kv_cfg.nvfp4_kv_cache = (kv_dtype == KvCacheDataType::NVFP4) ? 1 : 0;
        auto connector        = std::make_shared<RemoteConnector>(
            cfg, kv_cfg, runtime_config_, parallelism_config_, sp_config_, nullptr, 0, allocator);
        EXPECT_TRUE(connector->group_policy_->init());
        auto config_map = connector->genClientConfig();
        EXPECT_EQ(1u, config_map.size());
        return {cfg.cacheLayoutTag(), config_map.at("")->instance_id_};
    };

    const auto [fp8_legacy_tag, fp8_legacy_id]   = make_layout_and_id(KvCacheDataType::FP8, IndexerKvCacheFormat::FP8);
    const auto [fp8_mxfp8_tag, fp8_mxfp8_id]     = make_layout_and_id(KvCacheDataType::FP8, IndexerKvCacheFormat::MXFP8);
    const auto [nvfp4_fp8_tag, nvfp4_fp8_id]     = make_layout_and_id(KvCacheDataType::NVFP4, IndexerKvCacheFormat::FP8);
    const auto [nvfp4_mxfp8_tag, nvfp4_mxfp8_id] =
        make_layout_and_id(KvCacheDataType::NVFP4, IndexerKvCacheFormat::MXFP8);

    EXPECT_EQ(fp8_legacy_tag, "");
    EXPECT_EQ(fp8_mxfp8_tag, "fp8_indexer_mxfp8");
    EXPECT_EQ(nvfp4_fp8_tag, "nvfp4_indexer_fp8");
    EXPECT_EQ(nvfp4_mxfp8_tag, "nvfp4_indexer_mxfp8");

    // Identical 132B indexer rows with FP8 vs MXFP8 scales must not share keys.
    EXPECT_NE(fp8_legacy_id, fp8_mxfp8_id);
    EXPECT_NE(nvfp4_fp8_id, nvfp4_mxfp8_id);
    EXPECT_NE(fp8_mxfp8_id, nvfp4_mxfp8_id);
    EXPECT_NE(fp8_legacy_id, nvfp4_fp8_id);
}

TEST_F(RemoteConnectorInternalTest, test_genLocationSpecInfoMapAndGroups) {
    auto connector = getFullLinearPolicyConnector();
    ASSERT_TRUE(connector->group_policy_->init());

    auto [spec_info_map, spec_groups] = connector->genLocationSpecInfoMapAndGroups(2);
    ASSERT_EQ((std::map<std::string, int64_t>({{"tp0_F0", byte_size_per_block_},
                                               {"tp0_L1", byte_size_per_block_},
                                               {"tp0_L2", byte_size_per_block_},
                                               {"tp1_F0", byte_size_per_block_},
                                               {"tp1_L1", byte_size_per_block_},
                                               {"tp1_L2", byte_size_per_block_}})),
              *spec_info_map);
    EXPECT_EQ((std::map<std::string, std::vector<std::string>>(
                  {{"F0", {"tp0_F0", "tp1_F0"}},
                   {"F0L1", {"tp0_F0", "tp1_F0", "tp0_L1", "tp1_L1"}},
                   {"F0L1L2", {"tp0_F0", "tp1_F0", "tp0_L1", "tp1_L1", "tp0_L2", "tp1_L2"}},
                   {"F0L2", {"tp0_F0", "tp1_F0", "tp0_L2", "tp1_L2"}},
                   {"L1", {"tp0_L1", "tp1_L1"}},
                   {"L1L2", {"tp0_L1", "tp1_L1", "tp0_L2", "tp1_L2"}},
                   {"L2", {"tp0_L2", "tp1_L2"}}})),
              *spec_groups);
    EXPECT_EQ((std::unordered_map<uint64_t, std::string>({{0b111, "F0L1L2"},
                                                          {0b110, "L1L2"},
                                                          {0b101, "F0L2"},
                                                          {0b011, "F0L1"},
                                                          {0b100, "L2"},
                                                          {0b010, "L1"},
                                                          {0b001, "F0"}})),
              connector->group_policy_->location_spec_group_map_);
    EXPECT_EQ((GroupPolicy::SpecInfoMap({{"tp0_F0", GroupPolicy::SpecInfo({0, 0})},
                                         {"tp0_L1", GroupPolicy::SpecInfo({1, 0})},
                                         {"tp0_L2", GroupPolicy::SpecInfo({2, 0})},
                                         {"tp1_F0", GroupPolicy::SpecInfo({0, 1})},
                                         {"tp1_L1", GroupPolicy::SpecInfo({1, 1})},
                                         {"tp1_L2", GroupPolicy::SpecInfo({2, 1})}})),
              connector->group_policy_->spec_name_to_info_);
}

}  // namespace test
}  // namespace rtp_llm

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
