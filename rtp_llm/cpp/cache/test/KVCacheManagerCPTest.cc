#include <gtest/gtest.h>
#include <memory>
#include <algorithm>
#include <vector>

#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/distribute/context_parallel/CpManager.h"
#include "rtp_llm/cpp/cache/test/BlockPoolTestHelper.h"
#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/PrefillCacheHitMetricsReporter.h"
#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace test {

static CacheConfig makeTestConfig(int block_num = 20, int seq_size_per_block = 4, bool local_sharding = false) {
    auto config = makeSimpleMhaCacheConfig(
        /*layer_num=*/2,
        block_num,
        /*tokens_per_block=*/static_cast<size_t>(seq_size_per_block),
        rtp_llm::DataType::TYPE_FP16,
        /*local_head_num_kv=*/1,
        /*size_per_head=*/16);
    config.local_kv_cache_sharded = local_sharding;
    return config;
}

static ModelConfig makePageRrModelConfig() {
    ModelConfig model;
    model.num_layers                          = 1;
    model.data_type                           = DataType::TYPE_BF16;
    model.attn_config.use_mla                  = true;
    model.attn_config.kv_lora_rank             = 16;
    model.attn_config.rope_head_dim            = 8;
    model.attn_config.tokens_per_block        = 4096;
    model.attn_config.kernel_tokens_per_block = 128;
    KVCacheSpecDesc desc;
    desc.tag                = "full";
    desc.cache_type         = KVCacheSpecType::MultiHeadLatentAttention;
    model.kv_cache_spec_descs = {{desc}};
    return model;
}

TEST(CacheConfigLocalShardingTest, PageRrShardsWithoutQueryCpAndPreservesLegacyDefaults) {
    struct Case {
        RoleType       role;
        CPRotateMethod method;
        size_t         tp_size;
        bool           upstream_sharded;
        bool           page_rr;
        bool           expected;
    };
    const std::vector<Case> cases = {
        {RoleType::PREFILL, CPRotateMethod::ALL_GATHER, 8, true, false, true},
        {RoleType::PREFILL, CPRotateMethod::ALL_GATHER_WITH_OVERLAP, 8, true, false, true},
        {RoleType::PDFUSION, CPRotateMethod::ALLTOALL, 8, true, false, true},
        {RoleType::PREFILL, CPRotateMethod::DISABLED, 8, true, false, false},
        {RoleType::PREFILL, CPRotateMethod::UNKNOWN, 8, true, false, false},
        {RoleType::DECODE, CPRotateMethod::ALL_GATHER, 4, true, false, false},
        {RoleType::PREFILL, CPRotateMethod::PREFILL_CP, 4, true, false, true},
        {RoleType::DECODE, CPRotateMethod::PREFILL_CP, 4, true, false, false},
        {RoleType::PREFILL, CPRotateMethod::ALL_GATHER, 8, false, false, false},
        {RoleType::PREFILL, CPRotateMethod::DISABLED, 8, true, true, true},
        {RoleType::DECODE, CPRotateMethod::DISABLED, 4, true, true, true},
        {RoleType::PREFILL, CPRotateMethod::DISABLED, 1, true, true, false},
        {RoleType::PREFILL, CPRotateMethod::ALL_GATHER, 1, true, false, false},
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(i);
        const auto& c     = cases[i];
        auto        model = makePageRrModelConfig();
        model.use_page_rr_kv_cache = c.page_rr;
        ParallelismConfig par;
        par.role_type                         = c.role;
        par.tp_size                           = c.tp_size;
        par.prefill_cp_config.method          = c.method;
        par.prefill_cp_config.kv_cache_sharded = c.upstream_sharded;
        par.prefill_cp_config.prefill_cp_size  = 8;
        const auto config = CacheConfigCreator::createWarmupConfig(model, par, 0);
        EXPECT_EQ(config.local_kv_cache_sharded, c.expected);
    }
}

TEST(CacheConfigLocalShardingTest, ExplicitPageRrRequiresTransportMetadata) {
    auto model = makePageRrModelConfig();
    model.use_page_rr_kv_cache = true;
    ParallelismConfig par;
    par.tp_size   = 4;
    par.role_type = RoleType::DECODE;
    ASSERT_FALSE(par.prefill_cp_config.kv_cache_sharded);
    EXPECT_ANY_THROW(CacheConfigCreator::createConfig(model, par, {}));
}

TEST(CacheConfigLocalShardingTest, TargetAndDraftShareOneLocalLayout) {
    auto target = makePageRrModelConfig();
    target.use_page_rr_kv_cache = true;
    auto draft = target;
    ParallelismConfig par;
    par.role_type                         = RoleType::DECODE;
    par.tp_size                           = 4;
    par.prefill_cp_config.kv_cache_sharded = true;
    par.prefill_cp_config.prefill_cp_size  = 8;
    SpeculativeExecutionConfig sp;
    sp.gen_num_per_cycle = 3;
    const auto config = CacheConfigCreator::createConfig(target, par, {}, sp, &draft);
    ASSERT_EQ(config.mtp_sub_configs.size(), 1u);
    EXPECT_TRUE(config.local_kv_cache_sharded);
    EXPECT_TRUE(config.mtp_sub_configs[0]->local_kv_cache_sharded);

    draft.use_page_rr_kv_cache = false;
    EXPECT_ANY_THROW(CacheConfigCreator::createConfig(target, par, {}, sp, &draft));
}

static CompleteTokenIdsPtr makeTokenIds(int batch_size, int seq_len, int block_size) {
    auto  ids       = std::make_shared<CompleteTokenIds>(batch_size, batch_size, seq_len + 100, block_size);
    auto  input_ids = torch::empty({(int64_t)seq_len}, torch::kInt32);
    auto* ptr       = input_ids.data_ptr<int32_t>();
    for (int i = 0; i < seq_len; ++i)
        ptr[i] = i + 1;
    auto gi             = std::make_shared<GenerateInput>();
    gi->input_ids       = input_ids;
    gi->generate_config = std::make_shared<GenerateConfig>();
    ids->init(gi);
    return ids;
}

static BatchKVCacheResourcePtr makeResource(int batch_size, const CacheConfig& config) {
    auto res = std::make_shared<BatchKVCacheResource>();
    res->resetBatchSize(batch_size);
    res->initGroups(config.topologyPtr());
    return res;
}

TEST(PrefillCacheHitMetricsTest, CountsOnlyCompleteCanonicalKeysAcrossBatches) {
    const auto config   = makeTestConfig(20, 4, /*local_sharding=*/true);
    auto resource = makeResource(3, config);
    resource->setBatchCacheKeys(0, {1, 2, 3, 4});
    resource->setBatchCacheKeys(1, {5, 6, 7});
    resource->setBatchCacheKeys(2, {});
    const auto identity = CpManager(0, 1).projectCache(config);
    const auto sharded  = CpManager(0, 2).projectCache(config);

    resource->setLastBlockAligned(true);
    EXPECT_EQ(buildPrefillTheoryWindowKeys(*resource, identity), (CacheKeysType{1, 2, 3, 4, 5, 6, 7}));
    EXPECT_EQ(buildPrefillTheoryWindowKeys(*resource, sharded), (CacheKeysType{2, 4, 6}));
    resource->setLastBlockAligned(false);
    EXPECT_EQ(buildPrefillTheoryWindowKeys(*resource, identity), (CacheKeysType{1, 2, 3, 5, 6}));
    EXPECT_EQ(buildPrefillTheoryWindowKeys(*resource, sharded), (CacheKeysType{2, 6}));
}

class KVCacheManagerCPTest: public ::testing::Test {
protected:
    void SetUp() override {
        rtp_llm::initLogger();
        createDevice();
    }
};

TEST_F(KVCacheManagerCPTest, ExplicitCompactPrefillTp8AndDecodeTp4AllocateOwnedPages) {
    for (const auto role : {RoleType::PREFILL, RoleType::DECODE}) {
        const size_t tp_size = role == RoleType::PREFILL ? 8 : 4;
        RuntimeConfig runtime;
        for (size_t lane = 0; lane < tp_size; ++lane) {
            const auto grpc_port = std::to_string(12345 + lane);
            runtime.worker_grpc_addrs.push_back("127.0.0.1:" + grpc_port);
            runtime.worker_addrs.push_back("127.0.0.1:" + std::to_string(13000 + lane) + ":" + grpc_port);
        }
        for (size_t rank = 0; rank < tp_size; ++rank) {
            SCOPED_TRACE(rank);
            auto model = makePageRrModelConfig();
            model.use_page_rr_kv_cache = true;
            ParallelismConfig par;
            par.role_type                         = role;
            par.tp_size                           = tp_size;
            par.tp_rank                           = rank;
            par.prefill_cp_config.method          = CPRotateMethod::DISABLED;
            par.prefill_cp_config.kv_cache_sharded = true;
            par.prefill_cp_config.prefill_cp_size  = 8;
            auto config = finalizeCacheConfig(CacheConfigCreator::createConfig(model, par, {}), 20);
            PDSepConfig pd;
            pd.role_type             = role;
            pd.cache_store_rdma_mode = false;
            pd.cache_store_listen_port = 0;
            const auto cp_manager      = std::make_shared<const CpManager>(par);
            auto       manager         = std::make_shared<KVCacheManager>(config,
                                                            false,
                                                            nullptr,
                                                            KVCacheConfig{},
                                                            par,
                                                            runtime,
                                                            SpeculativeExecutionConfig{},
                                                            pd,
                                                            CacheStoreConfig{},
                                                            false,
                                                            nullptr,
                                                            cp_manager);
            ASSERT_TRUE(manager->init());
            EXPECT_EQ(manager->cacheProjection().cpSize(), tp_size);
            // Thirteen global pages, including a partial last page. The cache projection
            // reserves uniform compact capacity, including safe tail padding.
            auto resource = makeResource(1, config);
            auto tokens   = makeTokenIds(1, 13 * 4096 - 17, 4096);
            ASSERT_TRUE(manager->malloc(MallocInfo{resource, tokens}).success);
            EXPECT_EQ(resource->blocksNum(0, "full"), role == RoleType::PREFILL ? 2u : 4u);
            manager->free(FreeInfo{resource, tokens});
        }
    }
}

TEST_F(KVCacheManagerCPTest, DecodeTpReplicatesFullPagesWhilePrefillCpShardsThem) {
    ModelConfig model;
    model.num_layers                          = 1;
    model.attn_config.tokens_per_block        = 256;
    model.attn_config.kernel_tokens_per_block = 128;
    model.attn_config.sliding_window          = 128;
    KVCacheSpecDesc full;
    full.tag               = "csa_kv";
    full.cache_type        = KVCacheSpecType::OpaqueKV;
    full.entry_dtype       = DataType::TYPE_UINT8;
    full.entry_elems       = 288;
    full.compression_ratio = 2;
    full.entry_count_mode  = OpaqueBlockEntryCountMode::KERNEL_BLOCK_COMPRESSED;
    KVCacheSpecDesc swa;
    swa.tag                          = "swa_kv";
    swa.cache_type                   = KVCacheSpecType::OpaqueState;
    swa.is_state_cache               = true;
    swa.entry_dtype                  = DataType::TYPE_UINT8;
    swa.entry_elems                  = 528;
    swa.explicit_entry_count         = 128;
    swa.block_stride_bytes_alignment = 16896;
    swa.cp                           = CacheCpPolicyDesc{};
    swa.cp->scale_seq_size           = true;
    swa.cp->align_payload            = true;
    swa.cp->prefill_slice_layout     = CpPrefillSliceLayout::BLOCK_STRIDE;
    swa.cp->slice                    = CpBlockSliceMode::EQUAL_BYTES;
    model.kv_cache_spec_descs        = {{full, swa}};

    for (const auto role : {RoleType::PREFILL, RoleType::DECODE}) {
        for (const size_t rank : {0u, 1u}) {
            ParallelismConfig par;
            par.role_type = role;
            par.tp_size   = 2;
            par.tp_rank   = rank;
            par.prefill_cp_config.method =
                role == RoleType::PREFILL ? CPRotateMethod::ALL_GATHER : CPRotateMethod::PREFILL_CP;
            par.prefill_cp_config.kv_cache_sharded = true;
            par.prefill_cp_config.prefill_cp_size  = 2;
            PDSepConfig pd;
            pd.role_type = role;
            pd.cache_store_rdma_mode = false;
            pd.cache_store_listen_port = 0;
            auto config  = finalizeCacheConfig(CacheConfigCreator::createConfig(model, par, {}), 20);
            EXPECT_EQ(config.group(full.tag).seqSizePerBlock(), 256u);
            EXPECT_EQ(config.group(swa.tag).seqSizePerBlock(), 512u);
            RuntimeConfig runtime;
            runtime.worker_grpc_addrs = {"127.0.0.1:12345", "127.0.0.1:12346"};
            runtime.worker_addrs = {"127.0.0.1:13000:12345", "127.0.0.1:13001:12346"};
            const auto cp             = std::make_shared<const CpManager>(par);
            auto       manager        = std::make_shared<KVCacheManager>(config,
                                                            false,
                                                            nullptr,
                                                            KVCacheConfig{},
                                                            par,
                                                            runtime,
                                                            SpeculativeExecutionConfig{},
                                                            pd,
                                                            CacheStoreConfig{},
                                                            false,
                                                            nullptr,
                                                            cp);
            ASSERT_TRUE(manager->init());
            EXPECT_EQ(manager->cacheProjection().cpSize(), role == RoleType::PREFILL ? 2 : 1);
            auto       resource = makeResource(1, config);
            auto       tokens   = makeTokenIds(1, 783, 256);
            const auto result   = manager->malloc(MallocInfo{resource, tokens});
            ASSERT_TRUE(result.success);
            const size_t full_blocks = role == RoleType::PREFILL ? 2 : 4;
            EXPECT_EQ(resource->blocksNum(0, full.tag), full_blocks);
            EXPECT_EQ(resource->kernelBlocks(0, full.tag).size(), full_blocks * 2);
            EXPECT_TRUE(std::all_of(resource->kernelBlocks(0, full.tag).begin(),
                                    resource->kernelBlocks(0, full.tag).end(),
                                    [](int id) { return id > 0; }));
            EXPECT_EQ(resource->blocksNum(0, swa.tag), 2u);
            EXPECT_EQ(resource->kernelBlocks(0, swa.tag).size(), 2u);
            manager->free(FreeInfo{resource, tokens});
        }
    }
}

TEST_F(KVCacheManagerCPTest, SharedCpManagerProjectsShardedAndReplicatedPoolsWhileWarmupUsesCp1) {
    auto model                 = makePageRrModelConfig();
    model.use_page_rr_kv_cache = true;
    ParallelismConfig parallelism;
    parallelism.tp_rank                            = 1;
    parallelism.tp_size                            = 2;
    parallelism.prefill_cp_config.kv_cache_sharded = true;
    auto config                              = CacheConfigCreator::createWarmupConfig(model, parallelism, 0);
    ASSERT_TRUE(config.local_kv_cache_sharded);

    const auto     cp_manager = std::make_shared<const CpManager>(parallelism);
    KVCacheManager temporary_pool(config, /*cp_manager=*/nullptr, /*warmup=*/true);
    KVCacheManager rank_pool(config, cp_manager);
    auto           replicated_config         = config;
    replicated_config.local_kv_cache_sharded = false;
    KVCacheManager replicated_pool(replicated_config, cp_manager);
    EXPECT_EQ(temporary_pool.cacheProjection().cpSize(), 1);
    EXPECT_EQ(rank_pool.cacheProjection().cpSize(), 2);
    EXPECT_EQ(replicated_pool.cacheProjection().cpSize(), 1);
    ASSERT_TRUE(temporary_pool.init());
    ASSERT_TRUE(rank_pool.init());
    ASSERT_TRUE(replicated_pool.init());
    EXPECT_EQ(temporary_pool.getKVCacheInfo(-1, false).block_size, config.seq_size_per_block);
    EXPECT_EQ(rank_pool.getKVCacheInfo(-1, false).block_size, config.seq_size_per_block * 2);
    EXPECT_EQ(replicated_pool.getKVCacheInfo(-1, false).block_size, config.seq_size_per_block);
    for (const auto& group : config.groups()) {
        EXPECT_EQ(temporary_pool.cacheConfig().group(group.tag).seqSizePerBlock(), group.seqSizePerBlock());
        EXPECT_EQ(temporary_pool.cacheConfig().group(group.tag).kvBlockStrideBytes(), group.kvBlockStrideBytes());
        if (group.policy.cp_mapping == CpBlockMappingMode::BLOCK_ROUND_ROBIN) {
            EXPECT_FALSE(temporary_pool.cacheProjection().usesRoundRobin(group.tag));
            EXPECT_TRUE(rank_pool.cacheProjection().usesRoundRobin(group.tag));
            EXPECT_FALSE(replicated_pool.cacheProjection().usesRoundRobin(group.tag));
        }
    }
}

TEST_F(KVCacheManagerCPTest, DisabledCpUsesSingleLocalRank) {
    auto              config = makeTestConfig();
    ParallelismConfig par;
    par.role_type                          = RoleType::PREFILL;
    par.prefill_cp_config.method           = CPRotateMethod::ALL_GATHER;
    par.tp_rank                            = 0;
    par.tp_size                            = 2;
    par.prefill_cp_config.kv_cache_sharded = false;

    const auto cp         = std::make_shared<const CpManager>(par);
    const auto projection = cp->projectCache(config);
    auto       mgr        = std::make_shared<KVCacheManager>(config,
                                                /*warmup=*/true,
                                                nullptr,
                                                KVCacheConfig{},
                                                par,
                                                RuntimeConfig{},
                                                SpeculativeExecutionConfig{},
                                                PDSepConfig{},
                                                CacheStoreConfig{},
                                                false,
                                                nullptr,
                                                cp);
    ASSERT_TRUE(mgr->init());

    EXPECT_TRUE(projection.isIdentity());
}

TEST_F(KVCacheManagerCPTest, SingleRankUsesUnshardedGeometry) {
    auto              config = makeTestConfig();
    ParallelismConfig par;
    par.role_type                          = RoleType::PREFILL;
    par.prefill_cp_config.method           = CPRotateMethod::ALL_GATHER;
    par.tp_rank                            = 0;
    par.tp_size                            = 1;
    par.prefill_cp_config.kv_cache_sharded = true;

    const auto cp         = std::make_shared<const CpManager>(par);
    const auto projection = cp->projectCache(config);
    auto       mgr        = std::make_shared<KVCacheManager>(config,
                                                /*warmup=*/true,
                                                nullptr,
                                                KVCacheConfig{},
                                                par,
                                                RuntimeConfig{},
                                                SpeculativeExecutionConfig{},
                                                PDSepConfig{},
                                                CacheStoreConfig{},
                                                false,
                                                nullptr,
                                                cp);
    ASSERT_TRUE(mgr->init());

    EXPECT_TRUE(projection.isIdentity());
}

TEST_F(KVCacheManagerCPTest, CPShardingEnabled_UsesShardedGeometry) {
    const int seq_size_per_block = 4;
    auto      config             = makeTestConfig(/*block_num=*/20, seq_size_per_block, /*local_sharding=*/true);

    ParallelismConfig par;
    par.role_type                          = RoleType::PREFILL;
    par.prefill_cp_config.method           = CPRotateMethod::ALL_GATHER;
    par.tp_rank                            = 1;
    par.tp_size                            = 2;
    par.prefill_cp_config.kv_cache_sharded = true;

    const auto cp         = std::make_shared<const CpManager>(par);
    const auto projection = cp->projectCache(config);
    auto       mgr        = std::make_shared<KVCacheManager>(config,
                                                /*warmup=*/true,
                                                nullptr,
                                                KVCacheConfig{},
                                                par,
                                                RuntimeConfig{},
                                                SpeculativeExecutionConfig{},
                                                PDSepConfig{},
                                                CacheStoreConfig{},
                                                false,
                                                nullptr,
                                                cp);
    ASSERT_TRUE(mgr->init());

    EXPECT_FALSE(projection.isIdentity());
    EXPECT_EQ(mgr->cacheProjection().cpSize(), 2);
    EXPECT_EQ(projection.canonicalTokenStride(), seq_size_per_block * 2);
}

TEST_F(KVCacheManagerCPTest, PrefillCPShardingEnabled_UsesShardedGeometry) {
    auto config = makeTestConfig(/*block_num=*/20, /*seq_size_per_block=*/4, /*local_sharding=*/true);

    ParallelismConfig par;
    par.role_type                          = RoleType::PREFILL;
    par.prefill_cp_config.method           = CPRotateMethod::PREFILL_CP;
    par.prefill_cp_config.kv_cache_sharded = true;
    par.prefill_cp_config.prefill_cp_size  = 2;
    par.tp_rank                            = 1;
    par.tp_size                            = 2;

    const auto cp_manager = std::make_shared<const CpManager>(par);

    auto mgr = std::make_shared<KVCacheManager>(config,
                                                /*warmup=*/true,
                                                nullptr,
                                                KVCacheConfig{},
                                                par,
                                                RuntimeConfig{},
                                                SpeculativeExecutionConfig{},
                                                PDSepConfig{},
                                                CacheStoreConfig{},
                                                false,
                                                nullptr,
                                                cp_manager);
    ASSERT_TRUE(mgr->init());
    EXPECT_EQ(mgr->cacheProjection().cpSize(), 2);
}

TEST_F(KVCacheManagerCPTest, CPShardingEnabled_CacheInfoReportsVirtualBlockSize) {
    const int seq_size_per_block = 4;
    auto      config             = makeTestConfig(/*block_num=*/20, seq_size_per_block, /*local_sharding=*/true);

    ParallelismConfig par;
    par.role_type                          = RoleType::PREFILL;
    par.prefill_cp_config.method           = CPRotateMethod::ALL_GATHER;
    par.tp_rank                            = 0;
    par.tp_size                            = 4;
    par.prefill_cp_config.kv_cache_sharded = true;

    const auto cp_manager = std::make_shared<const CpManager>(par);

    auto mgr = std::make_shared<KVCacheManager>(config,
                                                /*warmup=*/true,
                                                nullptr,
                                                KVCacheConfig{},
                                                par,
                                                RuntimeConfig{},
                                                SpeculativeExecutionConfig{},
                                                PDSepConfig{},
                                                CacheStoreConfig{},
                                                false,
                                                nullptr,
                                                cp_manager);
    ASSERT_TRUE(mgr->init());

    auto info = mgr->getKVCacheInfo(/*latest_version=*/-1, /*need_cache_keys=*/false);
    EXPECT_EQ(info.block_size, static_cast<size_t>(seq_size_per_block * par.tp_size));
}

// Partial tails may be allocated as live KV blocks before they become cacheable
// full blocks. CP invariants must therefore be based on logical sequence length,
// not cacheKeys().size().
TEST_F(KVCacheManagerCPTest, CPShardedMallocAllowsPartialTailWithoutCacheKey) {
    const int seq_size_per_block = 4;
    auto      config             = makeTestConfig(/*block_num=*/20, seq_size_per_block, /*local_sharding=*/true);

    ParallelismConfig par;
    par.tp_size                            = 2;
    par.prefill_cp_config.kv_cache_sharded = true;
    par.role_type                = RoleType::PREFILL;
    par.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;

    const auto cp_manager = std::make_shared<const CpManager>(par);

    auto mgr = std::make_shared<KVCacheManager>(config,
                                                /*warmup=*/false,
                                                nullptr,
                                                KVCacheConfig{},
                                                par,
                                                RuntimeConfig{},
                                                SpeculativeExecutionConfig{},
                                                PDSepConfig{},
                                                CacheStoreConfig{},
                                                false,
                                                nullptr,
                                                cp_manager);
    ASSERT_TRUE(mgr->init());

    auto resource  = makeResource(1, config);
    auto token_ids = makeTokenIds(1, /*seq_len=*/1, seq_size_per_block);

    MallocInfo info{resource, token_ids};

    auto result = mgr->malloc(info);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(resource->blocksNum(0, "default"), 1);

    token_ids->setSeqLength(2);
    result = mgr->malloc(info);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(resource->blocksNum(0, "default"), 1);
    EXPECT_EQ(resource->cacheKeys(0).size(), 0);
}

TEST_F(KVCacheManagerCPTest, FiveGlobalPagesReserveThreeLocalPagesOnBothRanks) {
    for (const int rank : {0, 1}) {
        SCOPED_TRACE(rank);
        auto              config = makeTestConfig(20, 4, /*local_sharding=*/true);
        ParallelismConfig parallelism;
        parallelism.tp_size                            = 2;
        parallelism.tp_rank                            = rank;
        parallelism.prefill_cp_config.kv_cache_sharded = true;
        const auto    cp                               = std::make_shared<const CpManager>(parallelism);
        const auto    projection                       = cp->projectCache(config);
        KVCacheConfig storage;
        storage.reuse_cache = true;
        storage.enable_device_cache = true;
        auto manager                = std::make_shared<KVCacheManager>(config,
                                                        /*warmup=*/true,
                                                        nullptr,
                                                        storage,
                                                        parallelism,
                                                        RuntimeConfig{},
                                                        SpeculativeExecutionConfig{},
                                                        PDSepConfig{},
                                                        CacheStoreConfig{},
                                                        false,
                                                        nullptr,
                                                        cp);
        ASSERT_TRUE(manager->init());
        ASSERT_EQ(manager->cacheProjection().cpSize(), projection.canonicalTokenStride() / config.seq_size_per_block);

        auto       resource = makeResource(1, config);
        auto       tokens   = makeTokenIds(1, 24, 4);
        tokens->setSeqLength(20);
        MallocInfo request{resource, tokens};
        request.enable_cache_lookup = false;
        request.reuse_cache         = false;
        ASSERT_TRUE(manager->malloc(request).success);
        const auto pages = resource->blocks(0, "default");
        ASSERT_EQ(pages.size(), 3u);
        EXPECT_EQ(manager->estimatePeakNeedBlocks(
                      resource, 20, 20, 4, 0, false, 1, LinearCachePolicy::KEEP_HISTORY, "default"),
                  0);
        auto publishAndRead = [&](int expected_reuse) {
            size_t resident = 0;
            manager->insertIntoCache({resource, tokens, false}, resident);
            auto reader = makeResource(1, config);
            auto query = makeTokenIds(1, 25, 4);
            auto hit = manager->malloc(MallocInfo{reader, query});
            ASSERT_TRUE(hit.success);
            EXPECT_EQ(hit.reuse_len, expected_reuse);
            ASSERT_EQ(reader->blocksNum(0, "default"), 4u);
            const auto& blocks = reader->blocks(0, "default");
            EXPECT_TRUE(std::equal(pages.begin(), pages.begin() + expected_reuse / 8, blocks.begin()));
            manager->free({reader, query});
        };
        publishAndRead(16);
        const auto free_before = manager->freeBlocksNum();
        tokens->setSeqLength(24);
        ASSERT_TRUE(manager->malloc(request).success);
        EXPECT_EQ(resource->blocks(0, "default"), pages);
        EXPECT_EQ(manager->freeBlocksNum(), free_before);
        publishAndRead(24);
        manager->free(FreeInfo{resource, tokens});
    }
}

TEST_F(KVCacheManagerCPTest, WeightedPoolAdmissionCountsCpBeamTailCopiesFromLogicalSequenceLength) {
    constexpr int block_size = 4;
    for (const int rank : {0, 1}) {
        for (const int seq_len : {5, 8}) {
            SCOPED_TRACE(::testing::Message() << "rank=" << rank << " seq_len=" << seq_len);
            auto config               = makeTestConfig(/*block_num=*/20, block_size, /*local_sharding=*/true);
            config.pool_block_weights = {{"default", 2}};
            config.finalizeBlockNums(20, RuntimeConfig{});
            ParallelismConfig par;
            par.role_type                          = RoleType::PREFILL;
            par.tp_size                            = 2;
            par.tp_rank                            = rank;
            par.prefill_cp_config.method           = CPRotateMethod::ALL_GATHER;
            par.prefill_cp_config.kv_cache_sharded = true;
            const auto cp                          = std::make_shared<const CpManager>(par);
            const auto projection                  = cp->projectCache(config);
            auto       manager                     = std::make_shared<KVCacheManager>(config,
                                                            /*warmup=*/true,
                                                            nullptr,
                                                            KVCacheConfig{},
                                                            par,
                                                            RuntimeConfig{},
                                                            SpeculativeExecutionConfig{},
                                                            PDSepConfig{},
                                                            CacheStoreConfig{},
                                                            false,
                                                            nullptr,
                                                            cp);
            ASSERT_TRUE(manager->init());
            auto       resource = makeResource(1, config);
            auto       tokens   = makeTokenIds(1, seq_len, block_size);
            MallocInfo allocation{resource, tokens};
            allocation.reuse_cache         = false;
            allocation.enable_cache_lookup = false;
            ASSERT_TRUE(manager->malloc(allocation).success);
            ASSERT_EQ(resource->blocksNum(0, "default"), 1u);
            ASSERT_EQ(projection.localAllocationTokens(config.groups().front().tag, seq_len), block_size);

            // CP allocation rounds the local token count to a whole block,
            // but beam forking uses the original logical tail alignment.
            const int  predicted       = manager->estimatePeakNeedBlocks(resource,
                                                                  seq_len,
                                                                  seq_len,
                                                                  /*remaining_tokens=*/0,
                                                                  /*reserve_step=*/0,
                                                                  /*enable_reuse_cache=*/false,
                                                                  /*target_batch_size=*/2,
                                                                  LinearCachePolicy::KEEP_HISTORY,
                                                                  "default");
            const bool copy_last_block = seq_len % block_size != 0;
            EXPECT_EQ(predicted, copy_last_block ? 1 : 0);
            const auto                     available_before = manager->poolCapacities().front().available_blocks;
            std::vector<TaggedBlockIdPair> copies;
            ASSERT_TRUE(manager->updateKVBlock(resource, {0, 0}, copy_last_block, copies));
            const auto available_after = manager->poolCapacities().front().available_blocks;
            EXPECT_EQ(available_before - available_after, copy_last_block ? 1u : 0u);
            EXPECT_EQ(predicted, static_cast<int>(available_before - available_after));
            EXPECT_EQ(copies.size(), copy_last_block ? 1u : 0u);
            manager->free(FreeInfo{resource, tokens});
            EXPECT_EQ(manager->poolCapacities().front().available_blocks, config.group("default").block_num - 1);
        }
    }
}

// malloc() should use the manager-level CP geometry.
// With CP sharding (cp_size=2, block_size=4), virtual_block_size=8.
// A sequence of 16 tokens needs ceil(16/8)=2 physical blocks per batch (not 4).
// Keep this pre-existing multi-rank case disabled pending its dedicated harness.
TEST_F(KVCacheManagerCPTest, DISABLED_MallocAutoInjectReducesBlockCount) {
    const int seq_size_per_block = 4;
    auto      config             = makeTestConfig(/*block_num=*/20, seq_size_per_block, /*local_sharding=*/true);

    ParallelismConfig par;
    par.role_type                          = RoleType::PREFILL;
    par.prefill_cp_config.method           = CPRotateMethod::ALL_GATHER;
    par.tp_rank                            = 0;
    par.tp_size                            = 2;
    par.prefill_cp_config.kv_cache_sharded = true;

    const auto cp_manager = std::make_shared<const CpManager>(par);
    auto       mgr        = std::make_shared<KVCacheManager>(config,
                                                /*warmup=*/true,
                                                nullptr,
                                                KVCacheConfig{},
                                                par,
                                                RuntimeConfig{},
                                                SpeculativeExecutionConfig{},
                                                PDSepConfig{},
                                                CacheStoreConfig{},
                                                false,
                                                nullptr,
                                                cp_manager);
    ASSERT_TRUE(mgr->init());

    const int seq_len   = 16;
    auto      resource  = makeResource(1, config);
    auto      token_ids = makeTokenIds(1, seq_len, seq_size_per_block);

    MallocInfo info{resource, token_ids};
    auto       result = mgr->malloc(info);
    ASSERT_TRUE(result.success);

    // virtual_block_size = 4 * 2 = 8
    // effectiveSeqLenForAlloc(16) = ceil(16/8) * 4 = 8 tokens worth => ceil(8/4) = 2 blocks
    EXPECT_EQ(resource->blocksNum(0, "default"), 2);
}

// Without CP sharding, the same seq_len should allocate more blocks.
// Keep this pre-existing multi-rank case disabled pending its dedicated harness.
TEST_F(KVCacheManagerCPTest, DISABLED_MallocWithoutCPAllocatesFullBlocks) {
    const int seq_size_per_block = 4;
    auto      config             = makeTestConfig(/*block_num=*/20, seq_size_per_block);

    ParallelismConfig par;
    par.role_type                          = RoleType::PREFILL;
    par.prefill_cp_config.method           = CPRotateMethod::ALL_GATHER;
    par.tp_rank                            = 0;
    par.tp_size                            = 2;
    par.prefill_cp_config.kv_cache_sharded = false;

    const auto cp_manager = std::make_shared<const CpManager>(par);
    auto       mgr        = std::make_shared<KVCacheManager>(config,
                                                /*warmup=*/true,
                                                nullptr,
                                                KVCacheConfig{},
                                                par,
                                                RuntimeConfig{},
                                                SpeculativeExecutionConfig{},
                                                PDSepConfig{},
                                                CacheStoreConfig{},
                                                false,
                                                nullptr,
                                                cp_manager);
    ASSERT_TRUE(mgr->init());

    const int seq_len   = 16;
    auto      resource  = makeResource(1, config);
    auto      token_ids = makeTokenIds(1, seq_len, seq_size_per_block);

    MallocInfo info{resource, token_ids};
    auto       result = mgr->malloc(info);
    ASSERT_TRUE(result.success);

    // Without CP: ceil(16/4) = 4 blocks
    EXPECT_EQ(resource->blocksNum(0, "default"), 4);
}

// The allocator uses its local CP configuration for malloc sharding.
// Keep this pre-existing multi-rank case disabled pending its dedicated harness.
TEST_F(KVCacheManagerCPTest, DISABLED_AllocatorMapperControlsMalloc) {
    const int seq_size_per_block = 4;
    auto      config             = makeTestConfig(/*block_num=*/30, seq_size_per_block, /*local_sharding=*/true);

    ParallelismConfig par;
    par.role_type                          = RoleType::PREFILL;
    par.prefill_cp_config.method           = CPRotateMethod::ALL_GATHER;
    par.tp_rank                            = 0;
    par.tp_size                            = 4;
    par.prefill_cp_config.kv_cache_sharded = true;

    const auto cp_manager = std::make_shared<const CpManager>(par);
    auto       mgr        = std::make_shared<KVCacheManager>(config,
                                                /*warmup=*/true,
                                                nullptr,
                                                KVCacheConfig{},
                                                par,
                                                RuntimeConfig{},
                                                SpeculativeExecutionConfig{},
                                                PDSepConfig{},
                                                CacheStoreConfig{},
                                                false,
                                                nullptr,
                                                cp_manager);
    ASSERT_TRUE(mgr->init());

    const int seq_len   = 64;
    auto      resource  = makeResource(1, config);
    auto      token_ids = makeTokenIds(1, seq_len, seq_size_per_block);


    // virtual_block_size = 4 * 4 = 16
    // effectiveSeqLenForAlloc(64) = ceil(64/16)*4 = 16 tokens => ceil(16/4) = 4 blocks

    MallocInfo info{resource, token_ids};
    auto result = mgr->malloc(info);
    ASSERT_TRUE(result.success);

    EXPECT_EQ(resource->blocksNum(0, "default"), 4);
}

// insertIntoCache() should also use the local CP geometry.
// DISABLED: same reason as above (multi-rank harness needed).
TEST_F(KVCacheManagerCPTest, DISABLED_InsertAutoInjectsMapper) {
    const int seq_size_per_block = 4;
    auto      config             = makeTestConfig(/*block_num=*/20, seq_size_per_block, /*local_sharding=*/true);

    ParallelismConfig par;
    par.role_type                          = RoleType::PREFILL;
    par.prefill_cp_config.method           = CPRotateMethod::ALL_GATHER;
    par.tp_rank                            = 0;
    par.tp_size                            = 2;
    par.prefill_cp_config.kv_cache_sharded = true;

    KVCacheConfig kv_cfg;
    kv_cfg.reuse_cache         = true;
    kv_cfg.enable_device_cache = true;

    const auto cp_manager = std::make_shared<const CpManager>(par);

    auto mgr = std::make_shared<KVCacheManager>(config,
                                                false,
                                                nullptr,
                                                kv_cfg,
                                                par,
                                                RuntimeConfig{},
                                                SpeculativeExecutionConfig{},
                                                PDSepConfig{},
                                                CacheStoreConfig{},
                                                false,
                                                nullptr,
                                                cp_manager);
    ASSERT_TRUE(mgr->init());
    // virtual_block_size = 4 * 2 = 8
    // effectiveSeqLenForAlloc(16) = ceil(16/8) * 4 = 8 tokens worth => ceil(8/4) = 2 blocks

    const int seq_len   = 16;
    auto      resource  = makeResource(1, config);
    auto      token_ids = makeTokenIds(1, seq_len, seq_size_per_block);

    MallocInfo malloc_info{resource, token_ids};
    malloc_info.reuse_cache         = true;
    malloc_info.enable_cache_lookup = true;
    auto result                     = mgr->malloc(malloc_info);
    ASSERT_TRUE(result.success);

    // Insert into cache using the allocator's local CP configuration.
    // This should not crash and should use sharded insert logic.
    InsertInfo insert_info{resource, token_ids, /*is_resident=*/false};
    {
        size_t resident_prefix_length = 0;
        EXPECT_NO_THROW(mgr->insertIntoCache(insert_info, resident_prefix_length));
    }

    // Now try to malloc again with the same token_ids -- should get reuse hit.
    auto       resource2 = makeResource(1, config);
    MallocInfo malloc_info2{resource2, token_ids};
    malloc_info2.reuse_cache         = true;
    malloc_info2.enable_cache_lookup = true;
    auto result2                     = mgr->malloc(malloc_info2);
    ASSERT_TRUE(result2.success);
    // With CP sharding (cp_size=2, block_size=4), virtual_block_size=8.
    // seq_len=16 produces 2 cache keys (each covering 8 tokens).
    // match drops the last key → 1 matched key → reuse_len = 1 * virtual_block_size = 8.
    // The sharded reuse_length adjustment ensures this is 1 * virtual_block_size = 8, not 1 * seq_size_per_block = 4.
    EXPECT_EQ(result2.reuse_len, seq_size_per_block * par.tp_size);  // = 4 * 2 = 8
}

}  // namespace test
}  // namespace rtp_llm
