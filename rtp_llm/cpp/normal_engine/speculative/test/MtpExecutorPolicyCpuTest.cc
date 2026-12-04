#include "gtest/gtest.h"

#define private public
#define protected public
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#undef protected
#undef private

namespace rtp_llm {
namespace {

TEST(MtpExecutorPolicyCpuTest, SpeculativePrefillCPRoleValidation) {
    PrefillCPConfig prefill_cp_config;
    prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    EXPECT_TRUE(MtpExecutor::speculativePrefillCPRoleIsValid(prefill_cp_config, RoleType::PREFILL));
    EXPECT_FALSE(MtpExecutor::speculativePrefillCPRoleIsValid(prefill_cp_config, RoleType::DECODE));
    EXPECT_FALSE(MtpExecutor::speculativePrefillCPRoleIsValid(prefill_cp_config, RoleType::PDFUSION));

    PrefillCPConfig decode_cp_config;
    decode_cp_config.method = CPRotateMethod::PREFILL_CP;
    EXPECT_TRUE(MtpExecutor::speculativePrefillCPRoleIsValid(decode_cp_config, RoleType::DECODE));
    EXPECT_TRUE(MtpExecutor::speculativePrefillCPRoleIsValid(decode_cp_config, RoleType::PDFUSION));
}

TEST(MtpExecutorPolicyCpuTest, RequiresPrefillRoleForSpeculativeCPUsesCapabilities) {
    PySpeculativeCapabilities caps;
    EXPECT_FALSE(MtpExecutor::requiresPrefillRoleForSpeculativeCP(/*is_block_draft=*/false, caps));
    EXPECT_TRUE(MtpExecutor::requiresPrefillRoleForSpeculativeCP(/*is_block_draft=*/true, caps));

    caps.requires_prefill_role_for_speculative_cp = true;
    EXPECT_TRUE(MtpExecutor::requiresPrefillRoleForSpeculativeCP(/*is_block_draft=*/false, caps));
}

TEST(MtpExecutorPolicyCpuTest, ResolveMtpIndexerShareEnabledUsesCapabilitiesInsteadOfModelName) {
    PySpeculativeCapabilities draft_caps;
    draft_caps.supports_mtp_indexer_share = true;
    draft_caps.mtp_indexer_topk           = 64;

    HWKernelConfig hw_kernel_config;
    hw_kernel_config.enable_cuda_graph = true;

    ParallelismConfig target_parallel;
    ParallelismConfig draft_parallel;

    ModelConfig draft_config;
    draft_config.attn_config.is_sparse    = true;
    draft_config.num_layers               = 1;
    draft_config.attn_config.indexer_topk = 0;

    EXPECT_TRUE(MtpExecutor::resolveMtpIndexerShareEnabled(
        /*is_block_draft=*/false, draft_caps, hw_kernel_config, target_parallel, draft_parallel, draft_config, 3));

    // Capability topk=0 falls back to draft_config.attn_config.indexer_topk.
    draft_caps.mtp_indexer_topk           = 0;
    draft_config.attn_config.indexer_topk = 32;
    EXPECT_TRUE(MtpExecutor::resolveMtpIndexerShareEnabled(
        /*is_block_draft=*/false, draft_caps, hw_kernel_config, target_parallel, draft_parallel, draft_config, 3));

    // Negative gates:
    draft_caps.supports_mtp_indexer_share = false;
    EXPECT_FALSE(MtpExecutor::resolveMtpIndexerShareEnabled(
        /*is_block_draft=*/false, draft_caps, hw_kernel_config, target_parallel, draft_parallel, draft_config, 3));
    draft_caps.supports_mtp_indexer_share = true;

    EXPECT_FALSE(MtpExecutor::resolveMtpIndexerShareEnabled(
        /*is_block_draft=*/true, draft_caps, hw_kernel_config, target_parallel, draft_parallel, draft_config, 3));

    hw_kernel_config.enable_cuda_graph = false;
    EXPECT_FALSE(MtpExecutor::resolveMtpIndexerShareEnabled(
        /*is_block_draft=*/false, draft_caps, hw_kernel_config, target_parallel, draft_parallel, draft_config, 3));
    hw_kernel_config.enable_cuda_graph = true;

    target_parallel.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    EXPECT_FALSE(MtpExecutor::resolveMtpIndexerShareEnabled(
        /*is_block_draft=*/false, draft_caps, hw_kernel_config, target_parallel, draft_parallel, draft_config, 3));
    target_parallel.prefill_cp_config.method = CPRotateMethod::DISABLED;

    draft_parallel.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    EXPECT_FALSE(MtpExecutor::resolveMtpIndexerShareEnabled(
        /*is_block_draft=*/false, draft_caps, hw_kernel_config, target_parallel, draft_parallel, draft_config, 3));
    draft_parallel.prefill_cp_config.method = CPRotateMethod::DISABLED;

    draft_config.attn_config.is_sparse = false;
    EXPECT_FALSE(MtpExecutor::resolveMtpIndexerShareEnabled(
        /*is_block_draft=*/false, draft_caps, hw_kernel_config, target_parallel, draft_parallel, draft_config, 3));
    draft_config.attn_config.is_sparse = true;

    draft_config.num_layers = 2;
    EXPECT_FALSE(MtpExecutor::resolveMtpIndexerShareEnabled(
        /*is_block_draft=*/false, draft_caps, hw_kernel_config, target_parallel, draft_parallel, draft_config, 3));
    draft_config.num_layers = 1;

    EXPECT_FALSE(MtpExecutor::resolveMtpIndexerShareEnabled(
        /*is_block_draft=*/false, draft_caps, hw_kernel_config, target_parallel, draft_parallel, draft_config, 2));

    draft_config.attn_config.indexer_topk = 0;
    EXPECT_FALSE(MtpExecutor::resolveMtpIndexerShareEnabled(
        /*is_block_draft=*/false, draft_caps, hw_kernel_config, target_parallel, draft_parallel, draft_config, 3));
}

TEST(MtpExecutorPolicyCpuTest, DSparkDraftGraphAllowedAndPreviousSeqLenSelection) {
    EXPECT_FALSE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/true, RoleType::PREFILL));
    EXPECT_TRUE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/true, RoleType::DECODE));
    EXPECT_TRUE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/true, RoleType::PDFUSION));
    EXPECT_TRUE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/false, RoleType::PREFILL));

    EXPECT_EQ(MtpExecutor::selectMtpPreviousSeqLenUpperBound(true, 17, 12), 17);
    EXPECT_EQ(MtpExecutor::selectMtpPreviousSeqLenUpperBound(false, 17, 12), 12);
    EXPECT_EQ(MtpExecutor::selectMtpPreviousSeqLenUpperBound(true, -1, 12), 12);

    EXPECT_TRUE(MtpExecutor::canEarlyReturnTargetOnlyPrefill(1));
    EXPECT_FALSE(MtpExecutor::canEarlyReturnTargetOnlyPrefill(2));
}

}  // namespace
}  // namespace rtp_llm
