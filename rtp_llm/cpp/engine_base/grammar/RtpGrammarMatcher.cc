#include "rtp_llm/cpp/engine_base/grammar/RtpGrammarMatcher.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <xgrammar/grammar.h>

#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace {

ErrorInfo matcherError(const char* op, const char* detail) {
    return ErrorInfo(ErrorCode::GRAMMAR_VERIFY_EXCEPTION,
                     std::string("grammar matcher ") + op + " exception: " + detail);
}

template<typename Fn>
using MatcherCallResult = std::conditional_t<std::is_void_v<std::invoke_result_t<Fn>>,
                                             ErrorInfo,
                                             ErrorResult<std::decay_t<std::invoke_result_t<Fn>>>>;

template<typename Fn>
auto matcherCall(const char* op, Fn&& fn) -> MatcherCallResult<Fn> {
    using ValueType = std::invoke_result_t<Fn>;

    try {
        if constexpr (std::is_void_v<ValueType>) {
            std::forward<Fn>(fn)();
            return ErrorInfo::OkStatus();
        } else {
            return std::forward<Fn>(fn)();
        }
    } catch (const std::exception& e) {
        return matcherError(op, e.what());
    } catch (...) {
        return matcherError(op, "unknown");
    }
}

bool hasMaxTokensAttr(std::string_view attrs) {
    constexpr std::string_view kKey = "max_tokens=";
    size_t                     pos  = 0;
    while ((pos = attrs.find(kKey, pos)) != std::string_view::npos) {
        if (pos == 0 || (pos >= 2 && attrs[pos - 2] == ',' && attrs[pos - 1] == ' ')) {
            return true;
        }
        pos += kKey.size();
    }
    return false;
}

}  // namespace

bool RtpGrammarMatcher::detectTokenBudgetRules(const xgrammar::CompiledGrammar& compiled) {
    // GrammarPrinter prints rule attributes inside `[...]` right before ` ::= `,
    // e.g. `rule[max_tokens=10] ::= ...`. Check only the header so string literals
    // inside rule bodies never match.
    const std::string      printed = compiled.GetGrammar().ToString();
    const std::string_view view(printed);
    size_t                 line_start = 0;
    while (line_start < view.size()) {
        const size_t           line_end = view.find('\n', line_start);
        const size_t           end      = line_end == std::string_view::npos ? view.size() : line_end;
        const std::string_view line     = view.substr(line_start, end - line_start);
        const size_t           assign   = line.find(" ::= ");
        if (assign != std::string_view::npos && assign > 0 && line[assign - 1] == ']') {
            const size_t lbrack = line.find('[');
            if (lbrack != std::string_view::npos && lbrack < assign - 1) {
                const std::string_view attrs = line.substr(lbrack + 1, assign - 1 - (lbrack + 1));
                if (hasMaxTokensAttr(attrs)) {
                    return true;
                }
            }
        }
        if (line_end == std::string_view::npos) {
            break;
        }
        line_start = line_end + 1;
    }
    return false;
}

RtpGrammarMatcher::RtpGrammarMatcher(std::shared_ptr<xgrammar::CompiledGrammar> compiled,
                                     bool                                       terminate_without_stop_token,
                                     int                                        max_rollback_tokens,
                                     std::optional<bool>                        has_token_budget_rules):
    compiled_(std::move(compiled)),
    terminate_without_stop_token_(terminate_without_stop_token),
    max_rollback_tokens_(max_rollback_tokens) {
    if (!compiled_) {
        throw std::invalid_argument("RtpGrammarMatcher requires a non-null CompiledGrammar");
    }

    has_token_budget_rules_ =
        has_token_budget_rules.has_value() ? *has_token_budget_rules : detectTokenBudgetRules(*compiled_);
    matcher_ = std::make_unique<xgrammar::GrammarMatcher>(
        *compiled_, std::nullopt, terminate_without_stop_token_, max_rollback_tokens_);
}

void RtpGrammarMatcher::prepareBitmaskForBudget() {
    const int32_t vocab_size = compiled_->GetTokenizerInfo().GetVocabSize();
    if (vocab_size <= 0) {
        throw std::invalid_argument("RtpGrammarMatcher: invalid grammar vocab size " + std::to_string(vocab_size));
    }
    const size_t words = static_cast<size_t>(xgrammar::GetBitmaskSize(vocab_size));
    if (scratch_bitmask_.size() < words) {
        scratch_bitmask_.resize(words);
    }
    std::fill_n(scratch_bitmask_.data(), words, static_cast<int32_t>(-1));
    int64_t  shape[2] = {1, static_cast<int64_t>(words)};
    DLTensor dl{};
    dl.data        = scratch_bitmask_.data();
    dl.device      = DLDevice{kDLCPU, 0};
    dl.ndim        = 2;
    dl.dtype       = xgrammar::GetBitmaskDLType();
    dl.shape       = shape;
    dl.strides     = nullptr;
    dl.byte_offset = 0;
    (void)matcher_->FillNextTokenBitmask(&dl, 0);
    ++budget_bitmask_refresh_count_;
    bitmask_prepared_ = true;
}

ErrorResult<bool> RtpGrammarMatcher::acceptToken(int32_t token_id) {
    return matcherCall("acceptToken", [&] {
        // XGrammar computes budget enforcement only in FillNextTokenBitmask() and
        // clears it inside AcceptToken() and Rollback(). Refresh on demand for live
        // token-budget matchers when the caller bypassed fillBitmask() (e.g. after
        // rollback or multi-token commit).
        if (has_token_budget_rules_ && !bitmask_prepared_ && !matcher_->IsTerminated()) {
            prepareBitmaskForBudget();
        }
        bitmask_prepared_ = false;
        const bool ok     = matcher_->AcceptToken(token_id);
        if (!ok) {
            // Spec-verify DFS reacts on the bool; keep at DEBUG to avoid log floods.
            RTP_LLM_LOG_DEBUG("RtpGrammarMatcher::acceptToken REJECTED token=%d, num_accepted=%ld, terminated=%d",
                              token_id,
                              num_accepted_,
                              static_cast<int>(matcher_->IsTerminated()));
            return false;
        }
        ++num_accepted_;
        return true;
    });
}

ErrorResult<bool> RtpGrammarMatcher::fillBitmask(DLTensor* bitmask, int32_t idx) {
    return matcherCall("fillBitmask", [&] {
        const bool need_mask = matcher_->FillNextTokenBitmask(bitmask, idx);
        bitmask_prepared_    = true;
        return need_mask;
    });
}

ErrorResult<bool> RtpGrammarMatcher::isTerminated() const {
    return matcherCall("isTerminated", [&] { return matcher_->IsTerminated(); });
}

ErrorInfo RtpGrammarMatcher::rollback(int n) {
    if (n <= 0) {
        return ErrorInfo::OkStatus();
    }
    return matcherCall("rollback", [&] {
        bitmask_prepared_ = false;
        matcher_->Rollback(n);
        num_accepted_ = std::max<int64_t>(0, num_accepted_ - n);
    });
}

ErrorResult<int32_t> RtpGrammarMatcher::vocabSize() const {
    return matcherCall("vocabSize", [&] { return compiled_->GetTokenizerInfo().GetVocabSize(); });
}

}  // namespace rtp_llm
