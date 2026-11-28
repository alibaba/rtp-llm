#include "rtp_llm/cpp/normal_engine/MoeStrategyPolicy.h"

#include <initializer_list>
#include <string>

#include "gtest/gtest.h"

namespace rtp_llm {
namespace {

TEST(MoeStrategyPolicyTest, NormalizeMoeStrategyTrimsAndDefaultsEmptyToAuto) {
    EXPECT_EQ(normalizeMoeStrategy("fp8_fp4_a2a_decode"), "fp8_fp4_a2a_decode");
    EXPECT_EQ(normalizeMoeStrategy("\tfp8_fp4_ep_gather_reduce "), "fp8_fp4_ep_gather_reduce");
    EXPECT_EQ(normalizeMoeStrategy(""), "auto");
    EXPECT_EQ(normalizeMoeStrategy(" \n\t"), "auto");
    EXPECT_EQ(normalizeMoeStrategy("auto"), "auto");
}

TEST(MoeStrategyPolicyTest, ExplicitA2aDecodePdfusionRequiresPhasePadding) {
    // Reject non-speculative explicit fp8_fp4_a2a_decode PDFUSION with PP1/TP1 and DP=EP=world>1.
    for (int world : {2, 4, 8}) {
        SCOPED_TRACE(testing::Message() << "world=" << world);
        EXPECT_TRUE(a2aDecodeNonMtpFusedProfileUnsupported(
            "fp8_fp4_a2a_decode", RoleType::PDFUSION, 1, 1, world, world, world, false, false));
        for (RoleType role : {RoleType::PREFILL, RoleType::DECODE}) {
            SCOPED_TRACE(testing::Message() << "role=" << role);
            EXPECT_FALSE(a2aDecodeNonMtpFusedProfileUnsupported(
                "fp8_fp4_a2a_decode", role, 1, 1, world, world, world, false, false));
        }
    }
    auto unsupported = [](const char* strategy,
                          int         pp,
                          int         tp,
                          int         dp,
                          int         ep,
                          int         world,
                          bool        pads_missing_phases = false,
                          bool        cp                  = false) {
        return a2aDecodeNonMtpFusedProfileUnsupported(
            strategy, RoleType::PDFUSION, pp, tp, dp, ep, world, pads_missing_phases, cp);
    };
    EXPECT_FALSE(unsupported(nullptr, 1, 1, 4, 4, 4));
    EXPECT_FALSE(unsupported("other", 1, 1, 4, 4, 4));
    EXPECT_FALSE(unsupported("auto", 1, 1, 4, 4, 4));
    EXPECT_FALSE(unsupported("fp8_fp4_a2a_decode", 2, 2, 1, 2, 4));
    EXPECT_FALSE(unsupported("fp8_fp4_a2a_decode", 2, 4, 1, 4, 8));
    EXPECT_FALSE(unsupported("fp8_fp4_a2a_decode", 1, 2, 2, 4, 4));
    EXPECT_FALSE(unsupported("fp8_fp4_a2a_decode", 1, 1, 1, 1, 1));
    EXPECT_FALSE(unsupported("fp8_fp4_a2a_decode", 1, 1, 4, 2, 4));
    EXPECT_FALSE(unsupported("fp8_fp4_a2a_decode", 1, 1, 4, 4, 8));
    EXPECT_FALSE(unsupported("fp8_fp4_a2a_decode", 1, 1, 4, 4, 4, true));
    EXPECT_FALSE(unsupported("fp8_fp4_a2a_decode", 1, 1, 4, 4, 4, false, true));
}

TEST(MoeStrategyPolicyTest, ExplicitA2aDecodeRejectsReplicatedAndMixedTp) {
    EXPECT_FALSE(a2aDecodeReplicatedTpUnsupported("fp8_fp4_a2a_decode", 1));
    for (int tp : {2, 4, 8}) {
        SCOPED_TRACE(testing::Message() << "tp=" << tp);
        EXPECT_TRUE(a2aDecodeReplicatedTpUnsupported("fp8_fp4_a2a_decode", tp));
        EXPECT_FALSE(a2aDecodeReplicatedTpUnsupported("auto", tp));
        EXPECT_FALSE(a2aDecodeReplicatedTpUnsupported("fp8_fp4_ep_gather_reduce", tp));
        EXPECT_FALSE(a2aDecodeReplicatedTpUnsupported(nullptr, tp));
    }
}

TEST(MoeStrategyPolicyTest, A2aDecodeCudaGraphRequiresEagerExecution) {
    // The canonical decode backend is eager-only: a resolved fp8_fp4_a2a_decode
    // profile rejects CUDA graphs at construction, before warmup.
    EXPECT_TRUE(a2aDecodeRequiresEagerExecution("fp8_fp4_a2a_decode", true));
    EXPECT_FALSE(a2aDecodeRequiresEagerExecution("fp8_fp4_a2a_decode", false));
    // Unrelated strategies and an unresolved "auto" keep their graph policy.
    EXPECT_FALSE(a2aDecodeRequiresEagerExecution("fp8_fp4_ep_gather_reduce", true));
    EXPECT_FALSE(a2aDecodeRequiresEagerExecution("auto", true));
    EXPECT_FALSE(a2aDecodeRequiresEagerExecution(nullptr, true));
}

TEST(MoeStrategyPolicyTest, EpGatherReduceDpDecodeGuardAcceptsSupportedProfiles) {
    // Single-DP engines keep every rank in the same phase on every role.
    EXPECT_FALSE(epGatherReduceDpDecodeMisaligned("fp8_fp4_ep_gather_reduce", 1));
    // Other strategies, including unresolved "auto", are unaffected here.
    EXPECT_FALSE(epGatherReduceDpDecodeMisaligned("fp8_fp4_a2a_decode", 4));
    EXPECT_FALSE(epGatherReduceDpDecodeMisaligned("auto", 4));
    EXPECT_FALSE(epGatherReduceDpDecodeMisaligned(nullptr, 4));
}

TEST(MoeStrategyPolicyTest, EpGatherReduceDpDecodeGuardRejectsDpAcrossBackendsAndRoles) {
    // Every role and model backend decodes: DP>1 with fp8_fp4_ep_gather_reduce would
    // issue WORLD collectives out of phase across ranks.
    for (int dp : {2, 4, 8}) {
        SCOPED_TRACE(testing::Message() << "dp=" << dp);
        EXPECT_TRUE(epGatherReduceDpDecodeMisaligned("fp8_fp4_ep_gather_reduce", dp));
        EXPECT_FALSE(epGatherReduceDpDecodeMisaligned("auto", dp));
    }
}

TEST(MoeStrategyPolicyTest, PureCpGatherReduceCudaGraphRequiresEagerExecution) {
    auto requires_eager =
        [](const char* strategy, RoleType role, int64_t pp, int64_t tp, int64_t ep, bool cp, bool cg) {
            return pureCpGatherReduceRequiresEagerExecution(strategy, "", role, pp, tp, ep, cp, cg, false);
        };
    // CP4 PREFILL with pure-CP fp8_fp4_ep_gather_reduce rejects CUDA graphs before
    // warmup; the same profile without graphs stays admitted.
    EXPECT_TRUE(requires_eager("fp8_fp4_ep_gather_reduce", RoleType::PREFILL, 1, 4, 4, true, true));
    EXPECT_FALSE(requires_eager("fp8_fp4_ep_gather_reduce", RoleType::PREFILL, 1, 4, 4, true, false));
    // Every pure-CP shape (CP == TP == EP > 1) on a role that keeps MoE CP
    // reaches the same eager-only executor path.
    for (int cp : {2, 8}) {
        SCOPED_TRACE(testing::Message() << "cp=" << cp);
        EXPECT_TRUE(requires_eager("fp8_fp4_ep_gather_reduce", RoleType::PREFILL, 1, cp, cp, true, true));
    }
    EXPECT_TRUE(requires_eager("fp8_fp4_ep_gather_reduce", RoleType::PDFUSION, 1, 4, 4, true, true));
    // Direct C++ callers leaving strategy="auto" on SM120 registered models keep eager enforcement.
    EXPECT_TRUE(modelUsesSm120PureCpGatherReduce("deepseek_v4"));
    EXPECT_FALSE(modelUsesSm120PureCpGatherReduce("qwen3"));
    EXPECT_TRUE(
        pureCpGatherReduceRequiresEagerExecution("auto", "deepseek_v4", RoleType::PREFILL, 1, 4, 4, true, true, true));
    EXPECT_FALSE(
        pureCpGatherReduceRequiresEagerExecution("auto", "deepseek_v4", RoleType::PREFILL, 1, 4, 4, true, true, false));
    EXPECT_FALSE(
        pureCpGatherReduceRequiresEagerExecution("auto", "qwen3", RoleType::PREFILL, 1, 4, 4, true, true, true));
}

TEST(MoeStrategyPolicyTest, PureCpGatherReduceCudaGraphGuardKeepsOtherProfiles) {
    auto requires_eager =
        [](const char* strategy, RoleType role, int64_t pp, int64_t tp, int64_t ep, bool cp, bool cg) {
            return pureCpGatherReduceRequiresEagerExecution(strategy, "", role, pp, tp, ep, cp, cg, false);
        };
    // DECODE roles never enable MoE CP.
    EXPECT_FALSE(requires_eager("fp8_fp4_ep_gather_reduce", RoleType::DECODE, 1, 4, 4, true, true));
    // Without prefill CP fp8_fp4_ep_gather_reduce uses its WORLD path, including
    // single-worker PDFUSION with MTP.
    EXPECT_FALSE(requires_eager("fp8_fp4_ep_gather_reduce", RoleType::PDFUSION, 1, 1, 1, false, true));
    EXPECT_FALSE(requires_eager("fp8_fp4_ep_gather_reduce", RoleType::PREFILL, 1, 4, 4, false, true));
    // CP that does not span the EP group, or a single rank, is not pure CP.
    EXPECT_FALSE(requires_eager("fp8_fp4_ep_gather_reduce", RoleType::PREFILL, 1, 4, 8, true, true));
    EXPECT_FALSE(requires_eager("fp8_fp4_ep_gather_reduce", RoleType::PREFILL, 1, 1, 1, true, true));
    // PP>1 engines never capture graphs, so CEP4PP2 keeps its behavior.
    EXPECT_FALSE(requires_eager("fp8_fp4_ep_gather_reduce", RoleType::PREFILL, 2, 4, 4, true, true));
    // Other strategies, including non-SM120 defaults and unresolved "auto", keep their graph policy.
    for (const char* strategy :
         std::initializer_list<const char*>{"fp8_fp4_a2a_decode", "auto", "fp8_per_block_pure_cp", nullptr}) {
        SCOPED_TRACE(testing::Message() << "strategy=" << (strategy ? strategy : "<null>"));
        EXPECT_FALSE(requires_eager(strategy, RoleType::PREFILL, 1, 4, 4, true, true));
    }
}

}  // namespace
}  // namespace rtp_llm
