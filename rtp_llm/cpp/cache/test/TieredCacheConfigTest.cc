#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/MLAKVCacheSpec.h"
#include "rtp_llm/cpp/cache/OpaqueKVCacheSpec.h"
#include <stdexcept>
#include "gtest/gtest.h"

namespace rtp_llm {
namespace {

TieredCacheBudget budget() {
    TieredCacheBudget b;
    b.gpu_bytes              = 2000;
    b.host_bytes             = 1000;
    b.fixed_gpu_bytes        = 80;
    b.offload_block_bytes    = 100;
    b.common_gpu_block_bytes = 12;
    return b;
}

TEST(TieredCacheConfigTest, HostBudgetIsAnUpperBound) {
    const auto [hbm, host] = solveTieredCacheCapacity(budget());
    EXPECT_EQ(hbm, 16u);
    EXPECT_EQ(host, 10u);
}

TEST(TieredCacheConfigTest, CommonGpuBlocksCanLimitHostCapacity) {
    auto b                   = budget();
    b.common_gpu_block_bytes = 502;
    const auto [hbm, host]   = solveTieredCacheCapacity(b);
    EXPECT_EQ(hbm, 2u);
    EXPECT_EQ(host, 1u);
}

TEST(TieredCacheConfigTest, NoHostBlocksWhenBudgetIsTooSmall) {
    auto b = budget();
    for (size_t host_bytes : {0u, 99u}) {
        b.host_bytes           = host_bytes;
        const auto [hbm, host] = solveTieredCacheCapacity(b);
        EXPECT_EQ(hbm, 17u);
        EXPECT_EQ(host, 0u);
    }
}

TEST(TieredCacheConfigTest, ResidentCapacityIsDerivedFromSelection) {
    TieredCacheConfig config{0, 0, 8};
    EXPECT_EQ(config.residentRows(4), 8u);
    config.max_selected_rows = 9;
    EXPECT_EQ(config.residentRows(4), 12u);
    config.max_selected_rows = std::numeric_limits<uint32_t>::max();
    EXPECT_EQ(config.residentRows(4), uint64_t{1} << 32);

    auto b                = budget();
    b.offload_block_bytes = 0;
    EXPECT_THROW(solveTieredCacheCapacity(b), std::invalid_argument);
}

TEST(TieredCacheConfigTest, TwoHbmBlocksIncludeSentinel) {
    auto b            = budget();
    b.test_hbm_blocks = 1;
    EXPECT_THROW(solveTieredCacheCapacity(b), std::invalid_argument);
    b.test_hbm_blocks = 0;
    b.gpu_bytes       = 303;
    EXPECT_THROW(solveTieredCacheCapacity(b), std::invalid_argument);
    b.gpu_bytes            = 304;
    const auto [hbm, host] = solveTieredCacheCapacity(b);
    EXPECT_EQ(hbm, 2u);
    EXPECT_EQ(host, 0u);
}

TEST(TieredCacheConfigTest, TestHbmOverrideIsExact) {
    auto b                 = budget();
    b.test_hbm_blocks      = 3;
    const auto [hbm, host] = solveTieredCacheCapacity(b);
    EXPECT_EQ(hbm, 3u);
    EXPECT_EQ(host, 10u);
}

TEST(TieredCacheConfigTest, CountsAndProductsDoNotOverflow) {
    auto b      = budget();
    b.gpu_bytes = b.host_bytes = std::numeric_limits<size_t>::max();
    b.offload_block_bytes      = b.gpu_bytes / 2 + 1;
    EXPECT_THROW(solveTieredCacheCapacity(b), std::invalid_argument);
    b.offload_block_bytes  = 1;
    b.max_blocks           = 25;
    const auto [hbm, host] = solveTieredCacheCapacity(b);
    EXPECT_EQ(hbm, 2u);
    EXPECT_EQ(host, 23u);
}

TEST(TieredCacheConfigTest, HostMetadataChargesOnlyHostBlocks) {
    auto b                    = budget();
    b.gpu_bytes               = 404;  // 80 fixed + 2 * 112 HBM = 304, leaving 100 GPU bytes for Host blocks.
    b.host_gpu_metadata_bytes = 13;   // 12 common + 13 host_meta = 25 B/host block -> 4 host blocks.
    const auto [hbm, host]    = solveTieredCacheCapacity(b);
    EXPECT_EQ(hbm, 2u);
    EXPECT_EQ(host, 4u);
}

TEST(TieredCacheConfigTest, OffloadPolicyParticipatesInGroupIdentity) {
    CacheGroupPolicy baseline;
    EXPECT_FALSE(baseline.offload.enabled);
    auto changed            = baseline;
    changed.offload.enabled = true;
    EXPECT_FALSE(CacheConfig::samePolicy(baseline, changed));
    changed                           = baseline;
    changed.offload.max_selected_rows = 8;
    EXPECT_FALSE(CacheConfig::samePolicy(baseline, changed));
    changed                      = baseline;
    changed.offload.max_requests = 8;
    EXPECT_FALSE(CacheConfig::samePolicy(baseline, changed));
}

TEST(TieredCacheConfigTest, MlaAndCsaExposeNativeEntriesWithoutPaddingAsPayload) {
    AttentionConfigs attention;
    attention.kv_lora_rank  = 512;
    attention.rope_head_dim = 64;
    SpecBuildContext context;
    context.attn_config             = &attention;
    context.seq_size_per_block      = 256;
    context.kernel_tokens_per_block = 128;
    KVCacheSpecDesc desc;
    desc.dtype            = TYPE_FP8_E4M3;
    const auto mla        = MLAKVCacheSpec::build(desc, context);
    const auto mla_layout = mla->entryLayout();
    EXPECT_NO_THROW(mla_layout.validate(mla->block_size_bytes() / 2));
    EXPECT_EQ(mla_layout.rows_per_page, 128u);
    EXPECT_EQ(mla_layout.planes[0].width, 656);

    desc.tag                          = "csa_kv";
    desc.entry_dtype                  = TYPE_UINT8;
    desc.entry_elems                  = 584;
    desc.entry_count_mode             = OpaqueBlockEntryCountMode::KERNEL_BLOCK_COMPRESSED;
    desc.compression_ratio            = 4;
    desc.block_stride_bytes_alignment = 576;
    const auto csa                    = CompressedKVCacheSpec::build(desc, context);
    const auto csa_layout             = csa->entryLayout();
    EXPECT_NO_THROW(csa_layout.validate(csa->block_size_bytes() / 2));
    EXPECT_EQ(csa_layout.rows_per_page, 32u);
    ASSERT_EQ(csa_layout.planes.size(), 2u);
    EXPECT_EQ(csa->block_size_bytes() / 2, 19008u);
    EXPECT_EQ(csa_layout.planes[0].width, 576);
    EXPECT_EQ(csa_layout.planes[1].width, 8);
    EXPECT_EQ(csa_layout.planes[1].offset_bytes, 32u * 576);
}

TEST(TieredCacheConfigTest, EntryLayoutsRejectMissingViewsAndOutOfBoundsPlanes) {
    EXPECT_ANY_THROW(CacheEntryLayout{}.validate(128));
    CacheEntryLayout layout{8, {{TYPE_UINT8, 0, 16}}};
    EXPECT_NO_THROW(layout.validate(128));
    EXPECT_ANY_THROW(layout.validate(127));
    layout.planes[0].offset_bytes = 128;
    EXPECT_ANY_THROW(layout.validate(128));
    layout.planes[0].offset_bytes = 0;
    layout.planes[0].width        = 0;
    EXPECT_ANY_THROW(layout.validate(128));
}

}  // namespace
}  // namespace rtp_llm
