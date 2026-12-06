#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <dlpack/dlpack.h>
#include <xgrammar/compiler.h>
#include <xgrammar/matcher.h>

#include "rtp_llm/cpp/utils/ErrorCode.h"

namespace rtp_llm {

// Per-stream xgrammar::GrammarMatcher adapter.
class RtpGrammarMatcher final {
public:
    static constexpr int kDefaultMaxRollbackTokens = 200;

    static bool detectTokenBudgetRules(const xgrammar::CompiledGrammar& compiled);

    RtpGrammarMatcher(std::shared_ptr<xgrammar::CompiledGrammar> compiled,
                      bool                                       terminate_without_stop_token = false,
                      int                                        max_rollback_tokens    = kDefaultMaxRollbackTokens,
                      std::optional<bool>                        has_token_budget_rules = std::nullopt);

    RtpGrammarMatcher(const RtpGrammarMatcher&)            = delete;
    RtpGrammarMatcher& operator=(const RtpGrammarMatcher&) = delete;
    RtpGrammarMatcher(RtpGrammarMatcher&&)                 = delete;
    RtpGrammarMatcher& operator=(RtpGrammarMatcher&&)      = delete;

    [[nodiscard]] ErrorResult<bool> acceptToken(int32_t token_id);

    [[nodiscard]] ErrorResult<bool> fillBitmask(DLTensor* bitmask, int32_t idx);

    [[nodiscard]] ErrorResult<bool> isTerminated() const;
    [[nodiscard]] ErrorInfo         rollback(int n);

    int64_t numAcceptedTokens() const {
        return num_accepted_;
    }
    [[nodiscard]] ErrorResult<int32_t> vocabSize() const;

    void markFinished() {
        finished_ = true;
    }
    bool finished() const {
        return finished_;
    }
    bool hasTokenBudgetRules() const {
        return has_token_budget_rules_;
    }

    // Test seams for verifying lazy scratch bitmask allocation and on-demand refreshes.
    size_t scratchBitmaskCapacityForTest() const {
        return scratch_bitmask_.capacity();
    }
    int64_t budgetBitmaskRefreshCountForTest() const {
        return budget_bitmask_refresh_count_;
    }

private:
    void prepareBitmaskForBudget();

    std::shared_ptr<xgrammar::CompiledGrammar> compiled_;
    std::unique_ptr<xgrammar::GrammarMatcher>  matcher_;
    bool                                       terminate_without_stop_token_ = false;
    int                                        max_rollback_tokens_          = kDefaultMaxRollbackTokens;

    int64_t              num_accepted_                 = 0;
    bool                 finished_                     = false;
    bool                 has_token_budget_rules_       = false;
    bool                 bitmask_prepared_             = false;
    int64_t              budget_bitmask_refresh_count_ = 0;
    std::vector<int32_t> scratch_bitmask_;
};

}  // namespace rtp_llm
